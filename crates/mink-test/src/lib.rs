//! Test discovery, harness synthesis, and in-process JIT execution for Mink (`*_test.mink`).
//!
//! Discovers `*_test.mink` files across single files, package directories, or entire
//! `mink.toml` projects, groups white-box (`package foo`) and black-box (`package foo_test`)
//! suites, synthesizes a `std/testing`-backed harness, compiles each package once via
//! Cranelift JIT, and runs every matching test with stdout capture and panic isolation.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use mink_ast::{Ast, DeclKind, PackageUnit};
use mink_diagnostics::DiagnosticBag;
use mink_driver::{CodegenOptions, OptLevel, collect_mink_files, is_test_mink_file};
use mink_span::{Interner, PkgId, SourceMap, Span};
use mink_status::{StatusKind, StatusObserver};

/// Options controlling test discovery and execution.
#[derive(Debug, Clone)]
pub struct TestOptions {
    /// Only run tests whose name contains this substring (if set).
    pub filter: Option<String>,
    /// Optimization level used when JIT-compiling test packages.
    pub opt_level: OptLevel,
    /// Emit captured test output even for passing tests.
    pub nocapture: bool,
    /// Native libraries to load for `extern "C"` JIT calls.
    pub link_libs: Vec<String>,
    /// Native library search paths for JIT calls.
    pub link_search_dirs: Vec<PathBuf>,
}

impl Default for TestOptions {
    fn default() -> Self {
        Self {
            filter: None,
            opt_level: OptLevel::O0,
            nocapture: false,
            link_libs: Vec::new(),
            link_search_dirs: Vec::new(),
        }
    }
}

/// Calling convention of a discovered Mink test function.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TestSignature {
    /// `fn TestFoo(t *testing.T)` (or `#[test] fn Foo(t *testing.T)`).
    WithT,
    /// `fn TestFoo()` (or `#[test] fn Foo()`).
    ZeroArg,
}

/// A single discovered test function in a `*_test.mink` file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DiscoveredTest {
    pub name: String,
    pub sig: TestSignature,
    pub file: PathBuf,
}

/// A compilable test package unit (directory + package name + files + tests).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TestPackage {
    pub dir: PathBuf,
    pub package_name: String,
    pub source_files: Vec<PathBuf>,
    pub tests: Vec<DiscoveredTest>,
}

/// Execution outcome for a single test function.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TestOutcome {
    Passed,
    Failed,
    Skipped,
}

/// Detailed result for one executed test.
#[derive(Debug, Clone)]
pub struct TestCaseResult {
    pub name: String,
    pub outcome: TestOutcome,
    pub duration: Duration,
    pub output: String,
}

/// Results for all tests in a single package (or compile failure diagnostics).
#[derive(Debug)]
pub struct PackageTestResult {
    pub dir: PathBuf,
    pub package_name: String,
    pub cases: Vec<TestCaseResult>,
    pub compile_error: Option<(SourceMap, DiagnosticBag)>,
    pub runtime_error: Option<String>,
    pub duration: Duration,
}

impl PackageTestResult {
    pub fn passed_count(&self) -> usize {
        self.cases
            .iter()
            .filter(|c| c.outcome == TestOutcome::Passed)
            .count()
    }

    pub fn failed_count(&self) -> usize {
        self.cases
            .iter()
            .filter(|c| c.outcome == TestOutcome::Failed)
            .count()
    }

    pub fn skipped_count(&self) -> usize {
        self.cases
            .iter()
            .filter(|c| c.outcome == TestOutcome::Skipped)
            .count()
    }

    pub fn is_ok(&self) -> bool {
        self.compile_error.is_none() && self.runtime_error.is_none() && self.failed_count() == 0
    }
}

/// Aggregated report across all discovered test packages.
#[derive(Debug)]
pub struct TestSuiteReport {
    pub packages: Vec<PackageTestResult>,
    pub duration: Duration,
}

impl TestSuiteReport {
    pub fn total_passed(&self) -> usize {
        self.packages.iter().map(|p| p.passed_count()).sum()
    }

    pub fn total_failed(&self) -> usize {
        self.packages.iter().map(|p| p.failed_count()).sum()
    }

    pub fn total_skipped(&self) -> usize {
        self.packages.iter().map(|p| p.skipped_count()).sum()
    }

    pub fn total_compile_errors(&self) -> usize {
        self.packages
            .iter()
            .filter(|p| p.compile_error.is_some() || p.runtime_error.is_some())
            .count()
    }

    pub fn is_ok(&self) -> bool {
        self.packages.iter().all(|p| p.is_ok())
    }
}

/// Discovers all test packages under `target` (a single `*_test.mink` file or a directory tree).
pub fn discover_test_packages(target: &Path) -> std::io::Result<Vec<TestPackage>> {
    if target.is_file() {
        let dir = target
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."))
            .to_path_buf();
        return discover_in_dir(&dir, Some(target));
    }

    let mut dirs = Vec::new();
    collect_dirs_with_tests(target, &mut dirs)?;
    dirs.sort();
    let mut pkgs = Vec::new();
    for dir in dirs {
        pkgs.extend(discover_in_dir(&dir, None)?);
    }
    Ok(pkgs)
}

fn collect_dirs_with_tests(dir: &Path, out: &mut Vec<PathBuf>) -> std::io::Result<()> {
    let mut has_test = false;
    let mut subdirs = Vec::new();
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let p = entry.path();
        if p.is_dir() {
            let skip = p
                .file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with('.') || n == "target" || n == "node_modules");
            if !skip {
                subdirs.push(p);
            }
        } else if p.is_file() && is_test_mink_file(&p) {
            has_test = true;
        }
    }
    if has_test {
        out.push(dir.to_path_buf());
    }
    subdirs.sort();
    for sub in subdirs {
        collect_dirs_with_tests(&sub, out)?;
    }
    Ok(())
}

fn discover_in_dir(dir: &Path, only_test_file: Option<&Path>) -> std::io::Result<Vec<TestPackage>> {
    let non_test_files = collect_mink_files(dir, false).unwrap_or_default();
    let test_files: Vec<PathBuf> = match only_test_file {
        Some(f) => vec![f.to_path_buf()],
        None => collect_mink_files(dir, true)?
            .into_iter()
            .filter(|p| is_test_mink_file(p))
            .collect(),
    };
    if test_files.is_empty() {
        return Ok(Vec::new());
    }

    // Detect the package name of non-test files in `dir` (if any).
    let base_pkg_name = non_test_files
        .first()
        .and_then(|p| inspect_file(p).ok())
        .and_then(|info| info.package_name);

    // Group `*_test.mink` files by declared package name (white-box vs black-box `foo_test`).
    let mut grouped: BTreeMap<String, (Vec<PathBuf>, Vec<DiscoveredTest>)> = BTreeMap::new();
    for tf in test_files {
        let info = inspect_file(&tf)?;
        let pkg_name = info
            .package_name
            .or_else(|| base_pkg_name.clone())
            .unwrap_or_else(|| "main".to_owned());
        let entry = grouped.entry(pkg_name).or_default();
        entry.0.push(tf);
        entry.1.extend(info.tests);
    }

    let mut out = Vec::new();
    for (pkg_name, (tfiles, mut tests)) in grouped {
        tests.sort_by(|a, b| a.name.cmp(&b.name));
        let mut source_files = Vec::new();
        if base_pkg_name.as_deref() == Some(pkg_name.as_str()) {
            source_files.extend(non_test_files.iter().cloned());
        }
        source_files.extend(tfiles);
        out.push(TestPackage {
            dir: dir.to_path_buf(),
            package_name: pkg_name,
            source_files,
            tests,
        });
    }
    Ok(out)
}

struct FileInspection {
    package_name: Option<String>,
    tests: Vec<DiscoveredTest>,
}

fn inspect_file(path: &Path) -> std::io::Result<FileInspection> {
    let src = fs::read_to_string(path)?;
    let mut sources = SourceMap::new();
    let file_id = sources.add_file(path.display().to_string(), &src);
    let mut interner = Interner::new();
    let mut diagnostics = DiagnosticBag::new();
    let mut ast = Ast::new();
    ast.packages.push(PackageUnit {
        id: PkgId::ROOT,
        name: None,
        name_span: Span::DUMMY,
        import_path: String::new(),
        imports: Vec::new(),
        decls: Vec::new(),
    });
    mink_parser::parse_file_into_package(
        file_id,
        &src,
        PkgId::ROOT,
        &mut ast,
        &mut interner,
        &mut diagnostics,
    );

    let package_name = ast.packages[0].name.map(|s| interner.resolve(s).to_owned());
    let mut tests = Vec::new();
    for &did in &ast.packages[0].decls {
        if let DeclKind::Func {
            name,
            type_params,
            receiver,
            params,
            return_type,
            ..
        } = ast.decl_kind(did)
        {
            if receiver != mink_ast::ReceiverKind::None
                || !type_params.is_empty()
                || return_type.is_some()
            {
                continue;
            }
            let fn_name = interner.resolve(name);
            let has_test_attr = ast.attr_slice(ast.decl_attrs(did)).iter().any(|&aid| {
                ast.attrs.pkg()[aid.index()].is_none()
                    && interner.resolve(ast.attrs.name()[aid.index()]) == "test"
            });
            let is_test_name = fn_name.starts_with("Test")
                && fn_name.len() > 4
                && fn_name
                    .as_bytes()
                    .get(4)
                    .is_some_and(|b| !b.is_ascii_lowercase());
            if !has_test_attr && !is_test_name {
                continue;
            }
            let sig = match params.len() {
                0 => TestSignature::ZeroArg,
                1 => TestSignature::WithT,
                _ => continue,
            };
            tests.push(DiscoveredTest {
                name: fn_name.to_owned(),
                sig,
                file: path.to_path_buf(),
            });
        }
    }

    Ok(FileInspection {
        package_name,
        tests,
    })
}

/// Discovers and executes all matching tests under `target`, reporting progress to `status`.
pub fn run_tests(
    target: &Path,
    opts: &TestOptions,
    status: &mut dyn StatusObserver,
) -> std::io::Result<TestSuiteReport> {
    let suite_started = Instant::now();
    let discovered = discover_test_packages(target)?;
    let mut results = Vec::with_capacity(discovered.len());

    for pkg in discovered {
        let selected: Vec<DiscoveredTest> = pkg
            .tests
            .iter()
            .filter(|t| match &opts.filter {
                Some(pat) => t.name.contains(pat.as_str()),
                None => true,
            })
            .cloned()
            .collect();
        if selected.is_empty() {
            continue;
        }
        let pkg_res = run_test_package(&pkg, &selected, opts, status);
        results.push(pkg_res);
    }

    Ok(TestSuiteReport {
        packages: results,
        duration: suite_started.elapsed(),
    })
}

fn run_test_package(
    pkg: &TestPackage,
    selected: &[DiscoveredTest],
    opts: &TestOptions,
    status: &mut dyn StatusObserver,
) -> PackageTestResult {
    let pkg_started = Instant::now();
    let harness_src = build_harness_source(&pkg.package_name, selected);

    status.on_status(
        StatusKind::Active,
        "Testing",
        &pkg.package_name,
        Some(&format!("({} tests)", selected.len())),
    );

    let mut noop = mink_status::NullObserver;
    let mut compiled = mink_driver::check_root_files_with_extra_sources_and_status(
        &pkg.dir,
        &pkg.source_files,
        &[("__mink_test_harness.mink", &harness_src)],
        opts.opt_level,
        &mut noop,
    );
    if compiled.has_errors() {
        return PackageTestResult {
            dir: pkg.dir.clone(),
            package_name: pkg.package_name.clone(),
            cases: Vec::new(),
            compile_error: Some((compiled.sources, compiled.diagnostics)),
            runtime_error: None,
            duration: pkg_started.elapsed(),
        };
    }

    let cg_opts = CodegenOptions {
        opt_level: opts.opt_level,
        target: None,
        debug_info: true,
        link_libs: opts.link_libs.clone(),
        link_search_dirs: opts.link_search_dirs.clone(),
        cache_dir: None,
    };
    let Some(jit) = compiled.compile_jit_with_options(&cg_opts) else {
        return PackageTestResult {
            dir: pkg.dir.clone(),
            package_name: pkg.package_name.clone(),
            cases: Vec::new(),
            compile_error: Some((compiled.sources, compiled.diagnostics)),
            runtime_error: None,
            duration: pkg_started.elapsed(),
        };
    };

    let mut cases = Vec::with_capacity(selected.len());
    for (idx, test) in selected.iter().enumerate() {
        let runner_fn = format!("MinkTestRun_{idx}");
        let case_started = Instant::now();
        let (code, captured) = mink_rt::capture_stdout_during(|| jit.call_i64(&runner_fn));
        let duration = case_started.elapsed();
        let outcome = match code {
            0 => TestOutcome::Passed,
            2 => TestOutcome::Skipped,
            _ => TestOutcome::Failed,
        };
        let detail = format!("in {:.2}ms", duration.as_secs_f64() * 1000.0);
        match outcome {
            TestOutcome::Passed => {
                status.on_status(StatusKind::Success, "ok", &test.name, Some(&detail));
            }
            TestOutcome::Skipped => {
                status.on_status(StatusKind::Warning, "skip", &test.name, Some(&detail));
            }
            TestOutcome::Failed => {
                status.on_status(StatusKind::Error, "FAIL", &test.name, Some(&detail));
            }
        }
        cases.push(TestCaseResult {
            name: test.name.clone(),
            outcome,
            duration,
            output: captured,
        });
    }

    PackageTestResult {
        dir: pkg.dir.clone(),
        package_name: pkg.package_name.clone(),
        cases,
        compile_error: None,
        runtime_error: None,
        duration: pkg_started.elapsed(),
    }
}

fn build_harness_source(pkg_name: &str, tests: &[DiscoveredTest]) -> String {
    let mut out = String::new();
    out.push_str(&format!("package {pkg_name}\n\n"));
    out.push_str("import __mink_tr_fmt \"std/fmt\"\n");
    out.push_str("import __mink_tr_testing \"std/testing\"\n\n");

    for (idx, test) in tests.iter().enumerate() {
        out.push_str(&format!("fn MinkTestRun_{idx}() int {{\n"));
        match test.sig {
            TestSignature::WithT => {
                out.push_str(&format!(
                    "    t := __mink_tr_testing.Execute(\"{}\", {})\n",
                    test.name, test.name
                ));
            }
            TestSignature::ZeroArg => {
                out.push_str(&format!(
                    "    t := __mink_tr_testing.Execute(\"{}\", fn(_t *__mink_tr_testing.T) {{ {}() }})\n",
                    test.name, test.name
                ));
            }
        }
        out.push_str("    for _, line := range t.Logs() {\n");
        out.push_str("        __mink_tr_fmt.Println(line)\n");
        out.push_str("    }\n");
        out.push_str("    if t.Failed() {\n");
        out.push_str("        return 1\n");
        out.push_str("    }\n");
        out.push_str("    if t.Skipped() {\n");
        out.push_str("        return 2\n");
        out.push_str("    }\n");
        out.push_str("    return 0\n");
        out.push_str("}\n\n");
    }

    out
}
