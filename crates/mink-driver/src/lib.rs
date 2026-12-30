use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use mink_ast::{Ast, PackageUnit};
use mink_codegen::JitProgram;
pub use mink_codegen::{
    CacheStats, CguArtifact, CodegenOptions, LinkOptions, OptLevel, Triple, parse_target_triple,
    validate_target_triple,
};
use mink_diagnostics::{Diagnostic, DiagnosticBag, Severity};
use mink_mir::MirPackage;
use mink_sema::TypedPackage;
use mink_span::{Interner, PkgId, SourceMap, Span};
use mink_status::{NullObserver, StatusKind, StatusObserver};

struct ProgramArgsGuard;

impl Drop for ProgramArgsGuard {
    fn drop(&mut self) {
        mink_rt::clear_program_args();
    }
}

fn format_codegen_detail(opts: &CodegenOptions) -> String {
    match &opts.target {
        Some(triple) => format!("(cranelift, -O{}, {triple})", opts.opt_level.as_flag_str()),
        None => format!("(cranelift, -O{})", opts.opt_level.as_flag_str()),
    }
}

/// Artifacts produced by running the Mink compiler frontend & middle-end.
pub struct CompileOutput {
    pub sources: SourceMap,
    pub interner: Interner,
    pub ast: Ast,
    pub typed: Option<TypedPackage>,
    pub mir: Option<MirPackage>,
    unoptimized_mir: Option<MirPackage>,
    mir_opt_level: OptLevel,
    pub diagnostics: DiagnosticBag,
}

impl CompileOutput {
    pub fn has_errors(&self) -> bool {
        self.diagnostics.has_errors()
    }

    pub fn error_count(&self) -> usize {
        self.diagnostics
            .iter()
            .filter(|d| d.severity == Severity::Error)
            .count()
    }

    pub fn package_name(&self) -> &str {
        self.ast
            .package_name
            .map(|sym| self.interner.resolve(sym))
            .unwrap_or("<unnamed>")
    }

    pub fn render_diagnostics_plain(&self) -> String {
        self.diagnostics.render_plain(&self.sources)
    }

    pub fn render_diagnostics_fancy(&self) -> String {
        self.diagnostics.render_fancy(&self.sources)
    }

    pub fn format_ast(&self) -> String {
        self.ast.format(&self.interner)
    }

    pub fn format_mir(&self) -> Option<String> {
        self.mir.as_ref().map(mink_mir::format_package)
    }

    /// Returns a fresh [`MirPackage`] prepared for `opt_level` without mutating `self.mir`.
    ///
    /// - `O0`: raw lowered MIR (no MIR optimization passes).
    /// - `O1`: constant folding, copy propagation, and DCE (no inlining).
    /// - `O2`: full intra-package MIR optimization.
    /// - `Os`: size-oriented MIR optimization (tiny 1-block/<=4-stmt intra-package inlining).
    pub fn mir_for_opt_level(&self, opt_level: OptLevel) -> Option<MirPackage> {
        let cur_mir = self.mir.as_ref()?;
        if opt_level == self.mir_opt_level {
            return Some(cur_mir.clone());
        }
        let base = self.unoptimized_mir.as_ref().unwrap_or(cur_mir);
        let mut mir = base.clone();
        if opt_level != OptLevel::O0 {
            let _ = mink_mir::optimize_package_with_level(&mut mir, opt_level);
        }
        Some(mir)
    }

    /// Formats the package MIR at the requested [`OptLevel`] (returns `None` if frontend failed).
    pub fn emit_mir_text(&self, opt_level: OptLevel) -> Option<String> {
        let mir = self.mir_for_opt_level(opt_level)?;
        Some(mink_mir::format_package(&mir))
    }

    pub fn emit_clif_text(&mut self) -> Option<String> {
        let mir = self.mir.as_mut()?;
        mink_codegen::emit_clif_text(mir, &mut self.diagnostics)
    }

    /// Lowers and optionally Cranelift-optimizes CLIF IR text using `opts`.
    pub fn emit_clif_with_options(&mut self, opts: &CodegenOptions) -> Option<String> {
        let mut mir = self.mir_for_opt_level(opts.opt_level)?;
        mink_codegen::emit_clif_text_with_options(&mut mir, opts, &mut self.diagnostics)
    }

    pub fn compile_to_object(&mut self) -> Option<Vec<u8>> {
        self.compile_to_object_with_status(&mut NullObserver)
    }

    pub fn compile_to_object_with_status(
        &mut self,
        status: &mut dyn StatusObserver,
    ) -> Option<Vec<u8>> {
        let pkg = self.package_name().to_owned();
        let mir = self.mir.as_mut()?;
        status.on_status(StatusKind::Active, "Codegen", &pkg, Some("(cranelift)"));
        let bytes = mink_codegen::compile_to_object_with_sources(
            mir,
            Some(&self.sources),
            &mut self.diagnostics,
        )?;
        let size_detail = format!("{} bytes (.o)", bytes.len());
        status.on_status(StatusKind::Detail, "Object", &pkg, Some(&size_detail));
        Some(bytes)
    }

    /// Compiles to a single relocatable `.o` using `opts` (`opt_level`, `target`, `debug_info`).
    pub fn compile_to_object_with_options(&mut self, opts: &CodegenOptions) -> Option<Vec<u8>> {
        self.compile_to_object_with_options_and_status(opts, &mut NullObserver)
    }

    /// Status-reporting variant of [`Self::compile_to_object_with_options`].
    pub fn compile_to_object_with_options_and_status(
        &mut self,
        opts: &CodegenOptions,
        status: &mut dyn StatusObserver,
    ) -> Option<Vec<u8>> {
        let pkg = self.package_name().to_owned();
        let mut mir = self.mir_for_opt_level(opts.opt_level)?;
        let detail = format_codegen_detail(opts);
        status.on_status(StatusKind::Active, "Codegen", &pkg, Some(&detail));
        let bytes = mink_codegen::compile_to_object_with_options(
            &mut mir,
            Some(&self.sources),
            opts,
            &mut self.diagnostics,
        )?;
        let size_detail = format!("{} bytes (.o)", bytes.len());
        status.on_status(StatusKind::Detail, "Object", &pkg, Some(&size_detail));
        Some(bytes)
    }

    /// Compiles per-package CGUs incrementally into `opts.cache_dir`, reusing cached `.o` files
    /// on content-hash hits. Emits `E0320` if `opts.cache_dir` is `None`.
    pub fn compile_cached_objects(&mut self, opts: &CodegenOptions) -> Option<CacheStats> {
        self.compile_cached_objects_with_status(opts, &mut NullObserver)
    }

    /// Status-reporting variant of [`Self::compile_cached_objects`].
    pub fn compile_cached_objects_with_status(
        &mut self,
        opts: &CodegenOptions,
        status: &mut dyn StatusObserver,
    ) -> Option<CacheStats> {
        let pkg = self.package_name().to_owned();
        let mut mir = self.mir_for_opt_level(opts.opt_level)?;
        let detail = format_codegen_detail(opts);
        status.on_status(StatusKind::Active, "Codegen", &pkg, Some(&detail));
        let stats = mink_codegen::compile_cached_objects(
            &mut mir,
            Some(&self.sources),
            opts,
            &mut self.diagnostics,
        )?;
        let cache_detail = format!(
            "{} hit(s), {} miss(es) ({} CGUs)",
            stats.hits, stats.misses, stats.cgu_count
        );
        status.on_status(StatusKind::Detail, "Cache", &pkg, Some(&cache_detail));
        Some(stats)
    }

    pub fn compile_jit(&mut self) -> Option<JitProgram> {
        let mir = self.mir.as_mut()?;
        JitProgram::compile_with_sources(mir, &self.sources, &mut self.diagnostics)
    }

    /// JIT-compiles the package using `opts` (`opt_level`, `debug_info`, extra `link_libs`/`link_search_dirs`).
    pub fn compile_jit_with_options(&mut self, opts: &CodegenOptions) -> Option<JitProgram> {
        let mut mir = self.mir_for_opt_level(opts.opt_level)?;
        JitProgram::compile_with_options(
            &mut mir,
            &[],
            Some(&self.sources),
            opts,
            &mut self.diagnostics,
        )
    }

    /// Returns deduplicated native library names requested via `#[link(name = "...")]`.
    pub fn link_libs(&self) -> &[String] {
        self.mir.as_ref().map_or(&[], |m| m.link_libs.as_slice())
    }

    /// Builds [`LinkOptions`] containing all `#[link(name = "...")]`
    /// libraries collected from the compiled MIR package.
    pub fn link_options(&self) -> LinkOptions {
        LinkOptions {
            libs: self.link_libs().to_vec(),
            search_dirs: Vec::new(),
        }
    }

    /// Builds [`LinkOptions`] merging `#[link(name = "...")]` attributes from MIR with
    /// `opts.link_libs` and `opts.link_search_dirs` (deduplicated, preserving order).
    pub fn link_options_with_codegen(&self, opts: &CodegenOptions) -> LinkOptions {
        let mut libs = Vec::new();
        let mut seen_libs = HashSet::new();
        for lib in self.link_libs().iter().chain(opts.link_libs.iter()) {
            if seen_libs.insert(lib.as_str()) {
                libs.push(lib.clone());
            }
        }
        let mut search_dirs = Vec::new();
        let mut seen_dirs = HashSet::new();
        for dir in &opts.link_search_dirs {
            if seen_dirs.insert(dir.as_path()) {
                search_dirs.push(dir.clone());
            }
        }
        LinkOptions { libs, search_dirs }
    }

    /// JIT-compiles the package and runs its 0-arg `main` entry point with `program_args`.
    pub fn run_main(&mut self, program_args: Vec<String>) -> Result<i32, String> {
        self.run_main_with_status(program_args, &mut NullObserver)
    }

    /// JIT-compiles the package and runs its 0-arg `main` entry point, reporting progress.
    pub fn run_main_with_status(
        &mut self,
        program_args: Vec<String>,
        status: &mut dyn StatusObserver,
    ) -> Result<i32, String> {
        let pkg = self.package_name().to_owned();
        let ret_kind = self.validate_main_entry(&pkg)?;

        status.on_status(StatusKind::Active, "Codegen", &pkg, Some("(jit)"));
        let jit = self
            .compile_jit()
            .ok_or_else(|| "Cranelift JIT compilation failed".to_owned())?;

        Self::invoke_jit_main(&jit, &pkg, ret_kind, program_args, status)
    }

    /// JIT-compiles the package with `opts` and runs its 0-arg `main` entry point.
    pub fn run_main_with_options(
        &mut self,
        program_args: Vec<String>,
        opts: &CodegenOptions,
    ) -> Result<i32, String> {
        self.run_main_with_options_and_status(program_args, opts, &mut NullObserver)
    }

    /// Status-reporting variant of [`Self::run_main_with_options`].
    pub fn run_main_with_options_and_status(
        &mut self,
        program_args: Vec<String>,
        opts: &CodegenOptions,
        status: &mut dyn StatusObserver,
    ) -> Result<i32, String> {
        let pkg = self.package_name().to_owned();
        let ret_kind = self.validate_main_entry(&pkg)?;

        let detail = format!("(jit, -O{})", opts.opt_level.as_flag_str());
        status.on_status(StatusKind::Active, "Codegen", &pkg, Some(&detail));
        let jit = self
            .compile_jit_with_options(opts)
            .ok_or_else(|| "Cranelift JIT compilation failed".to_owned())?;

        Self::invoke_jit_main(&jit, &pkg, ret_kind, program_args, status)
    }

    fn validate_main_entry(&self, pkg: &str) -> Result<mink_sema::TyKind, String> {
        let mir = self
            .mir
            .as_ref()
            .ok_or_else(|| "cannot run program with compilation errors".to_owned())?;
        let main_fn = mir
            .functions
            .iter()
            .find(|f| f.name == "main")
            .ok_or_else(|| format!("package `{pkg}` has no `main` function"))?;
        if !main_fn.params.is_empty() {
            return Err("`main` must take no parameters".to_owned());
        }
        if mir.types.is_aggregate(main_fn.return_ty) {
            return Err(
                "`main` must return unit or an integer exit code, not an aggregate type".to_owned(),
            );
        }
        Ok(mir.types.underlying_kind(main_fn.return_ty).clone())
    }

    fn invoke_jit_main(
        jit: &JitProgram,
        pkg: &str,
        ret_kind: mink_sema::TyKind,
        program_args: Vec<String>,
        status: &mut dyn StatusObserver,
    ) -> Result<i32, String> {
        status.on_status(StatusKind::Active, "Running", pkg, None);
        mink_rt::set_program_args(program_args);
        let _args_guard = ProgramArgsGuard;
        let exit_code = match ret_kind {
            mink_sema::TyKind::Unit => {
                jit.call_void("main");
                0
            }
            mink_sema::TyKind::I32 | mink_sema::TyKind::U32 => jit.call_i32("main"),
            mink_sema::TyKind::Int
            | mink_sema::TyKind::Uint
            | mink_sema::TyKind::I64
            | mink_sema::TyKind::U64 => jit.call_i64("main") as i32,
            _ => return Err("`main` must return unit or an integer exit code".to_owned()),
        };
        mink_rt::mink_rt_flush_stdio();
        Ok(exit_code)
    }
}

/// Parses a single source file (lex + parse only).
pub fn parse_source(filename: &str, source: &str) -> CompileOutput {
    let mut sources = SourceMap::new();
    let file_id = sources.add_file(filename, source);
    let mut interner = Interner::new();
    let mut diagnostics = DiagnosticBag::new();
    let ast = mink_parser::parse_file(file_id, source, &mut interner, &mut diagnostics);

    CompileOutput {
        sources,
        interner,
        ast,
        typed: None,
        mir: None,
        unoptimized_mir: None,
        mir_opt_level: OptLevel::O0,
        diagnostics,
    }
}

/// Parses an in-memory set of `(relative_path, source)` files grouped by parent directory
/// into directory-based Mink packages (`""` becomes [`PkgId::ROOT`]).
pub fn parse_packages(files: &[(&str, &str)]) -> CompileOutput {
    let mut sources = SourceMap::new();
    let mut interner = Interner::new();
    let mut diagnostics = DiagnosticBag::new();
    let mut ast = Ast::new();

    let mut by_dir: BTreeMap<String, Vec<(&str, &str)>> = BTreeMap::new();
    for &(path, src) in files {
        let dir = match path.rsplit_once('/') {
            Some((parent, _)) => parent.trim_start_matches("./").to_owned(),
            None => String::new(),
        };
        by_dir.entry(dir).or_default().push((path, src));
    }

    // Ensure root directory `""` always gets `PkgId::ROOT` (0).
    let mut ordered_dirs: Vec<String> = Vec::with_capacity(by_dir.len());
    if by_dir.contains_key("") {
        ordered_dirs.push(String::new());
    }
    for dir in by_dir.keys() {
        if !dir.is_empty() {
            ordered_dirs.push(dir.clone());
        }
    }

    for dir in ordered_dirs {
        let pkg_id = PkgId(ast.packages.len() as u32);
        ast.packages.push(PackageUnit {
            id: pkg_id,
            name: None,
            name_span: Span::DUMMY,
            import_path: dir.clone(),
            imports: Vec::new(),
            decls: Vec::new(),
        });
        if let Some(entries) = by_dir.get(&dir) {
            for &(path, src) in entries {
                let file_id = sources.add_file(path, src);
                mink_parser::parse_file_into_package(
                    file_id,
                    src,
                    pkg_id,
                    &mut ast,
                    &mut interner,
                    &mut diagnostics,
                );
            }
        }
    }

    sync_root_metadata(&mut ast);

    CompileOutput {
        sources,
        interner,
        ast,
        typed: None,
        mir: None,
        unoptimized_mir: None,
        mir_opt_level: OptLevel::O0,
        diagnostics,
    }
}

fn sync_root_metadata(ast: &mut Ast) {
    if let Some(root) = ast.packages.first() {
        ast.package_name = root.name;
        ast.package_span = root.name_span;
        ast.top_level = root.decls.clone();
    }
}

/// Runs the full frontend + middle-end pipeline: lex -> parse -> sema -> mono -> MIR.
pub fn check_source(filename: &str, source: &str) -> CompileOutput {
    check_source_with_status(filename, source, &mut NullObserver)
}

/// Runs the full frontend + middle-end pipeline while reporting each phase to
/// `status`.
pub fn check_source_with_status(
    filename: &str,
    source: &str,
    status: &mut dyn StatusObserver,
) -> CompileOutput {
    check_source_with_opt_and_status(filename, source, OptLevel::O2, status)
}

/// Runs the full frontend + middle-end pipeline preparing `out.mir` at `opt_level`.
pub fn check_source_with_opt(filename: &str, source: &str, opt_level: OptLevel) -> CompileOutput {
    check_source_with_opt_and_status(filename, source, opt_level, &mut NullObserver)
}

/// Status-reporting variant of [`check_source_with_opt`].
pub fn check_source_with_opt_and_status(
    filename: &str,
    source: &str,
    opt_level: OptLevel,
    status: &mut dyn StatusObserver,
) -> CompileOutput {
    let started = Instant::now();
    status.on_status(StatusKind::Active, "Parsing", filename, None);
    let out = parse_source(filename, source);
    finish_pipeline(out, started, status, opt_level)
}

/// Compiles an in-memory multi-file / multi-package project through MIR.
pub fn check_packages(files: &[(&str, &str)]) -> CompileOutput {
    check_packages_with_status(files, &mut NullObserver)
}

/// Compiles an in-memory multi-file / multi-package project while reporting status.
pub fn check_packages_with_status(
    files: &[(&str, &str)],
    status: &mut dyn StatusObserver,
) -> CompileOutput {
    check_packages_with_opt_and_status(files, OptLevel::O2, status)
}

/// Compiles an in-memory multi-file / multi-package project preparing `out.mir` at `opt_level`.
pub fn check_packages_with_opt(files: &[(&str, &str)], opt_level: OptLevel) -> CompileOutput {
    check_packages_with_opt_and_status(files, opt_level, &mut NullObserver)
}

/// Status-reporting variant of [`check_packages_with_opt`].
pub fn check_packages_with_opt_and_status(
    files: &[(&str, &str)],
    opt_level: OptLevel,
    status: &mut dyn StatusObserver,
) -> CompileOutput {
    let started = Instant::now();
    status.on_status(StatusKind::Active, "Parsing", "workspace", None);
    let out = parse_packages(files);
    finish_pipeline(out, started, status, opt_level)
}

/// Loads a Mink file or package directory from disk, excluding `*_test.mink` files when
/// loading directories, transitively resolves local imports, and compiles to MIR.
pub fn check_path(path: &Path) -> CompileOutput {
    check_path_with_status(path, &mut NullObserver)
}

/// Loads a Mink file or package directory from disk, transitively resolves local
/// `import "<dir>"` subdirectories relative to the root directory, and compiles to MIR.
pub fn check_path_with_status(path: &Path, status: &mut dyn StatusObserver) -> CompileOutput {
    check_path_with_opt_and_status(path, OptLevel::O2, status)
}

/// Loads a Mink file or package directory from disk and compiles to MIR at `opt_level`.
pub fn check_path_with_opt(path: &Path, opt_level: OptLevel) -> CompileOutput {
    check_path_with_opt_and_status(path, opt_level, &mut NullObserver)
}

/// Status-reporting variant of [`check_path_with_opt`].
pub fn check_path_with_opt_and_status(
    path: &Path,
    opt_level: OptLevel,
    status: &mut dyn StatusObserver,
) -> CompileOutput {
    let started = Instant::now();
    let label = path.display().to_string();
    status.on_status(StatusKind::Active, "Parsing", &label, None);

    let mut sources = SourceMap::new();
    let mut interner = Interner::new();
    let mut diagnostics = DiagnosticBag::new();
    let mut ast = Ast::new();

    // If the user passed a `mink.toml` file directly or a project directory, discover the
    // enclosing `mink.toml` manifest (if any) for entry directory and dependency resolution.
    let mut active_project: Option<mink_manifest::Project> = None;
    let effective_path: PathBuf = if path.is_file()
        && path
            .file_name()
            .is_some_and(|n| n == mink_manifest::MANIFEST_FILE)
    {
        match mink_manifest::Project::load(path) {
            Ok(proj) => {
                let entry = proj.entry_dir();
                active_project = Some(proj);
                entry
            }
            Err((proj_sources, proj_diags)) => {
                status.on_failed(&label, started.elapsed(), proj_diags.len().max(1));
                return CompileOutput {
                    sources: proj_sources,
                    interner,
                    ast,
                    typed: None,
                    mir: None,
                    unoptimized_mir: None,
                    mir_opt_level: OptLevel::O0,
                    diagnostics: proj_diags,
                };
            }
        }
    } else {
        if let Some(proj_res) = mink_manifest::Project::discover_and_load(path) {
            match proj_res {
                Ok(proj) => active_project = Some(proj),
                Err((proj_sources, proj_diags)) => {
                    status.on_failed(&label, started.elapsed(), proj_diags.len().max(1));
                    return CompileOutput {
                        sources: proj_sources,
                        interner,
                        ast,
                        typed: None,
                        mir: None,
                        unoptimized_mir: None,
                        mir_opt_level: OptLevel::O0,
                        diagnostics: proj_diags,
                    };
                }
            }
        }
        if path.is_dir()
            && let Some(proj) = &active_project
            && path == proj.root_dir
            && collect_mink_files(path, false).is_ok_and(|f| f.is_empty())
        {
            proj.entry_dir()
        } else {
            path.to_path_buf()
        }
    };

    let (root_dir, root_files) = if effective_path.is_dir() {
        match collect_mink_files(&effective_path, false) {
            Ok(files) if !files.is_empty() => (effective_path.clone(), files),
            Ok(_) => {
                let diag = if collect_mink_files(&effective_path, true)
                    .is_ok_and(|all| !all.is_empty())
                {
                    Diagnostic::error(format!(
                        "directory `{}` contains no non-test `.mink` source files (only `*_test.mink` files were found)",
                        effective_path.display()
                    ))
                    .with_code("E0001")
                    .with_help(
                        "pass a specific `*_test.mink` file directly, or run tests with `mink test`",
                    )
                } else {
                    Diagnostic::error(format!(
                        "directory `{}` contains no `.mink` source files",
                        effective_path.display()
                    ))
                    .with_code("E0001")
                };
                diagnostics.push(diag);
                status.on_failed(&label, started.elapsed(), 1);
                return CompileOutput {
                    sources,
                    interner,
                    ast,
                    typed: None,
                    mir: None,
                    unoptimized_mir: None,
                    mir_opt_level: OptLevel::O0,
                    diagnostics,
                };
            }
            Err(err) => {
                diagnostics.push(
                    Diagnostic::error(format!(
                        "failed to read `{}`: {err}",
                        effective_path.display()
                    ))
                    .with_code("E0001"),
                );
                status.on_failed(&label, started.elapsed(), 1);
                return CompileOutput {
                    sources,
                    interner,
                    ast,
                    typed: None,
                    mir: None,
                    unoptimized_mir: None,
                    mir_opt_level: OptLevel::O0,
                    diagnostics,
                };
            }
        }
    } else {
        let dir = effective_path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."))
            .to_path_buf();
        (dir, vec![effective_path])
    };

    ast.packages.push(PackageUnit {
        id: PkgId::ROOT,
        name: None,
        name_span: Span::DUMMY,
        import_path: String::new(),
        imports: Vec::new(),
        decls: Vec::new(),
    });

    for file_path in root_files {
        parse_disk_file(
            &file_path,
            PkgId::ROOT,
            &mut sources,
            &mut ast,
            &mut interner,
            &mut diagnostics,
        );
    }

    load_transitive_disk_imports(
        &root_dir,
        active_project,
        &mut sources,
        &mut ast,
        &mut interner,
        &mut diagnostics,
    );

    sync_root_metadata(&mut ast);

    let out = CompileOutput {
        sources,
        interner,
        ast,
        typed: None,
        mir: None,
        unoptimized_mir: None,
        mir_opt_level: OptLevel::O0,
        diagnostics,
    };
    finish_pipeline(out, started, status, opt_level)
}

/// Compiles a root set of disk `.mink` files plus additional in-memory `(virtual_name, source)`
/// files in the same root package, with full local and `mink.toml` dependency resolution.
/// Used by `mink-test` to compile a package together with its `*_test.mink` files and
/// synthesized test harness.
pub fn check_root_files_with_extra_sources_and_status(
    root_dir: &Path,
    disk_files: &[PathBuf],
    extra_sources: &[(&str, &str)],
    opt_level: OptLevel,
    status: &mut dyn StatusObserver,
) -> CompileOutput {
    let started = Instant::now();
    let label = root_dir.display().to_string();
    status.on_status(StatusKind::Active, "Parsing", &label, None);

    let mut sources = SourceMap::new();
    let mut interner = Interner::new();
    let mut diagnostics = DiagnosticBag::new();
    let mut ast = Ast::new();

    let active_project = match mink_manifest::Project::discover_and_load(root_dir) {
        Some(Ok(proj)) => Some(proj),
        Some(Err((proj_sources, proj_diags))) => {
            status.on_failed(&label, started.elapsed(), proj_diags.len().max(1));
            return CompileOutput {
                sources: proj_sources,
                interner,
                ast,
                typed: None,
                mir: None,
                unoptimized_mir: None,
                mir_opt_level: OptLevel::O0,
                diagnostics: proj_diags,
            };
        }
        None => None,
    };

    ast.packages.push(PackageUnit {
        id: PkgId::ROOT,
        name: None,
        name_span: Span::DUMMY,
        import_path: String::new(),
        imports: Vec::new(),
        decls: Vec::new(),
    });

    for file_path in disk_files {
        parse_disk_file(
            file_path,
            PkgId::ROOT,
            &mut sources,
            &mut ast,
            &mut interner,
            &mut diagnostics,
        );
    }

    for &(filename, source) in extra_sources {
        let file_id = sources.add_file(filename, source);
        mink_parser::parse_file_into_package(
            file_id,
            source,
            PkgId::ROOT,
            &mut ast,
            &mut interner,
            &mut diagnostics,
        );
    }

    load_transitive_disk_imports(
        root_dir,
        active_project,
        &mut sources,
        &mut ast,
        &mut interner,
        &mut diagnostics,
    );

    sync_root_metadata(&mut ast);

    let out = CompileOutput {
        sources,
        interner,
        ast,
        typed: None,
        mir: None,
        unoptimized_mir: None,
        mir_opt_level: OptLevel::O0,
        diagnostics,
    };
    finish_pipeline(out, started, status, opt_level)
}

/// Runs the frontend pipeline (parse → `std/*` + `mink.toml` imports → macro expansion →
/// semantic analysis) for a directory with optional in-memory file overlays (`path -> text`),
/// stopping immediately after typechecking (skipping mono/MIR/codegen for fast IDE latency).
pub fn analyze_frontend_with_overlays(
    root_dir: &Path,
    disk_files: &[PathBuf],
    overlays: &[(PathBuf, String)],
) -> CompileOutput {
    let mut sources = SourceMap::new();
    let mut interner = Interner::new();
    let mut diagnostics = DiagnosticBag::new();
    let mut ast = Ast::new();

    let active_project = match mink_manifest::Project::discover_and_load(root_dir) {
        Some(Ok(proj)) => Some(proj),
        Some(Err((proj_sources, proj_diags))) => {
            return CompileOutput {
                sources: proj_sources,
                interner,
                ast,
                typed: None,
                mir: None,
                unoptimized_mir: None,
                mir_opt_level: OptLevel::O0,
                diagnostics: proj_diags,
            };
        }
        None => None,
    };

    ast.packages.push(PackageUnit {
        id: PkgId::ROOT,
        name: None,
        name_span: Span::DUMMY,
        import_path: String::new(),
        imports: Vec::new(),
        decls: Vec::new(),
    });

    let overlay_map: std::collections::HashMap<&Path, &str> = overlays
        .iter()
        .map(|(p, s)| (p.as_path(), s.as_str()))
        .collect();
    let mut parsed_paths: HashSet<PathBuf> = HashSet::new();

    for file_path in disk_files {
        parsed_paths.insert(file_path.clone());
        if let Some(&src) = overlay_map.get(file_path.as_path()) {
            let file_id = sources.add_file(file_path.display().to_string(), src);
            mink_parser::parse_file_into_package(
                file_id,
                src,
                PkgId::ROOT,
                &mut ast,
                &mut interner,
                &mut diagnostics,
            );
        } else {
            parse_disk_file(
                file_path,
                PkgId::ROOT,
                &mut sources,
                &mut ast,
                &mut interner,
                &mut diagnostics,
            );
        }
    }

    for (path, src) in overlays {
        if parsed_paths.insert(path.clone()) {
            let file_id = sources.add_file(path.display().to_string(), src);
            mink_parser::parse_file_into_package(
                file_id,
                src,
                PkgId::ROOT,
                &mut ast,
                &mut interner,
                &mut diagnostics,
            );
        }
    }

    load_transitive_disk_imports(
        root_dir,
        active_project,
        &mut sources,
        &mut ast,
        &mut interner,
        &mut diagnostics,
    );
    sync_root_metadata(&mut ast);

    load_std_packages(&mut ast, &mut sources, &mut interner, &mut diagnostics);
    detect_import_cycles(&ast, &interner, &mut diagnostics);

    if !diagnostics.has_errors() {
        let _ = mink_macro::expand_macros(&mut ast, &mut sources, &mut interner, &mut diagnostics);
    }

    let typed = mink_sema::check_package(&ast, &mut interner, &mut diagnostics);
    CompileOutput {
        sources,
        interner,
        ast,
        typed: Some(typed),
        mir: None,
        unoptimized_mir: None,
        mir_opt_level: OptLevel::O0,
        diagnostics,
    }
}

fn load_transitive_disk_imports(
    root_dir: &Path,
    root_project: Option<mink_manifest::Project>,
    sources: &mut SourceMap,
    ast: &mut Ast,
    interner: &mut Interner,
    diagnostics: &mut DiagnosticBag,
) {
    let mut loaded_paths: HashSet<String> = HashSet::new();
    loaded_paths.insert(String::new());
    let mut pkg_projects: Vec<Option<mink_manifest::Project>> = vec![root_project];
    let mut pkg_dirs: Vec<PathBuf> = vec![root_dir.to_path_buf()];
    let mut pkg_cursor = 0usize;

    while pkg_cursor < ast.packages.len() {
        let import_ids = ast.packages[pkg_cursor].imports.clone();
        let cur_dir = pkg_dirs[pkg_cursor].clone();
        let cur_proj = pkg_projects[pkg_cursor].clone();
        pkg_cursor += 1;

        for imp_id in import_ids {
            let imp_path = interner
                .resolve(ast.imports.path()[imp_id.index()])
                .to_owned();
            if loaded_paths.contains(&imp_path) || imp_path.starts_with("std/") {
                continue;
            }
            let dir = {
                let direct = cur_dir.join(&imp_path);
                if direct.is_dir()
                    && collect_mink_files(&direct, false).is_ok_and(|f| !f.is_empty())
                {
                    direct
                } else if let Some(proj) = &cur_proj
                    && let Some(resolved) = proj.resolve_import(&imp_path)
                {
                    resolved
                } else if let Some(root_proj) = &pkg_projects[0]
                    && let Some(resolved) = root_proj.resolve_import(&imp_path)
                {
                    resolved
                } else {
                    root_dir.join(&imp_path)
                }
            };
            let Ok(files) = collect_mink_files(&dir, false) else {
                continue;
            };
            if files.is_empty() {
                continue;
            }
            loaded_paths.insert(imp_path.clone());
            let pkg_id = PkgId(ast.packages.len() as u32);
            ast.packages.push(PackageUnit {
                id: pkg_id,
                name: None,
                name_span: Span::DUMMY,
                import_path: imp_path,
                imports: Vec::new(),
                decls: Vec::new(),
            });
            let dep_proj = mink_manifest::Project::discover_and_load(&dir)
                .and_then(|r| r.ok())
                .or_else(|| cur_proj.clone());
            pkg_projects.push(dep_proj);
            pkg_dirs.push(dir);
            for file_path in files {
                parse_disk_file(&file_path, pkg_id, sources, ast, interner, diagnostics);
            }
        }
    }
}

/// Returns `true` if `path`'s file name ends with `_test.mink`
/// (matching Go's `*_test.go` convention, including `_test.mink` and `foo_test.mink`,
/// while NOT matching `test.mink` or parent directory names).
pub fn is_test_mink_file(path: &Path) -> bool {
    path.file_name()
        .is_some_and(|name| name.as_encoded_bytes().ends_with(b"_test.mink"))
}

/// Collects all `.mink` files directly inside `dir`, sorted deterministically by path.
///
/// When `include_tests` is `false`, test files matching [`is_test_mink_file`] (`*_test.mink`)
/// are excluded.
pub fn collect_mink_files(dir: &Path, include_tests: bool) -> std::io::Result<Vec<PathBuf>> {
    let mut files = Vec::new();
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let p = entry.path();
        if p.is_file()
            && p.extension().is_some_and(|e| e == "mink")
            && (include_tests || !is_test_mink_file(&p))
        {
            files.push(p);
        }
    }
    files.sort();
    Ok(files)
}

fn parse_disk_file(
    path: &Path,
    pkg_id: PkgId,
    sources: &mut SourceMap,
    ast: &mut Ast,
    interner: &mut Interner,
    diagnostics: &mut DiagnosticBag,
) {
    match fs::read_to_string(path) {
        Ok(src) => {
            let name = path.display().to_string();
            let file_id = sources.add_file(&name, &src);
            mink_parser::parse_file_into_package(file_id, &src, pkg_id, ast, interner, diagnostics);
        }
        Err(err) => {
            diagnostics.push(
                Diagnostic::error(format!("failed to read `{}`: {err}", path.display()))
                    .with_code("E0001"),
            );
        }
    }
}

fn finish_pipeline(
    mut out: CompileOutput,
    started: Instant,
    status: &mut dyn StatusObserver,
    mir_opt: OptLevel,
) -> CompileOutput {
    let pkg = out.package_name().to_owned();
    let ast_stats = format!(
        "{} decls, {} stmts, {} exprs",
        out.ast.decls.len(),
        out.ast.stmts.len(),
        out.ast.exprs.len()
    );
    status.on_status(StatusKind::Detail, "AST", &pkg, Some(&ast_stats));

    if out.diagnostics.has_errors() {
        status.on_failed(&pkg, started.elapsed(), out.error_count());
        return out;
    }

    load_std_packages(
        &mut out.ast,
        &mut out.sources,
        &mut out.interner,
        &mut out.diagnostics,
    );
    if out.diagnostics.has_errors() {
        status.on_failed(&pkg, started.elapsed(), out.error_count());
        return out;
    }

    detect_import_cycles(&out.ast, &out.interner, &mut out.diagnostics);
    if out.diagnostics.has_errors() {
        status.on_failed(&pkg, started.elapsed(), out.error_count());
        return out;
    }

    let stats = mink_macro::expand_macros(
        &mut out.ast,
        &mut out.sources,
        &mut out.interner,
        &mut out.diagnostics,
    );
    if stats.expansions > 0 {
        let detail = format!(
            "({} expansion{})",
            stats.expansions,
            if stats.expansions == 1 { "" } else { "s" }
        );
        status.on_status(StatusKind::Active, "Expanding", &pkg, Some(&detail));
    }
    if out.diagnostics.has_errors() {
        status.on_failed(&pkg, started.elapsed(), out.error_count());
        return out;
    }

    status.on_status(StatusKind::Active, "Checking", &pkg, None);
    let mut typed = mink_sema::check_package(&out.ast, &mut out.interner, &mut out.diagnostics);
    if out.diagnostics.has_errors() {
        out.typed = Some(typed);
        status.on_failed(&pkg, started.elapsed(), out.error_count());
        return out;
    }

    let plan = mink_mono::monomorphize(&out.ast, &mut typed, &out.interner);
    if !plan.assoc_overflows.is_empty() {
        for &span in &plan.assoc_overflows {
            out.diagnostics.push(
                Diagnostic::error(
                    "associated type exceeded substitution limit during monomorphization",
                )
                .with_code("E0257")
                .with_label(span, "cyclic or excessively deep associated type"),
            );
        }
        out.typed = Some(typed);
        out.mir = None;
        status.on_failed(&pkg, started.elapsed(), out.error_count());
        return out;
    }
    if !plan.inst_overflows.is_empty() {
        for (name, span) in &plan.inst_overflows {
            out.diagnostics.push(
                Diagnostic::error(format!(
                    "monomorphization instantiation limit exceeded for `{name}`"
                ))
                .with_code("E0417")
                .with_label(*span, "polymorphic recursion or excessive generic nesting"),
            );
        }
        out.typed = Some(typed);
        out.mir = None;
        status.on_failed(&pkg, started.elapsed(), out.error_count());
        return out;
    }
    let fn_count = plan.functions.len();
    let fn_noun = if fn_count == 1 { "fn" } else { "fns" };
    let fn_detail = format!("({fn_count} {fn_noun})");
    status.on_status(StatusKind::Active, "Lowering", &pkg, Some(&fn_detail));

    let unopt_mir = mink_mir::lower_package(&out.ast, &typed, &plan, &out.interner);
    if !unopt_mir.assoc_overflows.is_empty() {
        for &span in &unopt_mir.assoc_overflows {
            out.diagnostics.push(
                Diagnostic::error("associated type exceeded substitution limit during lowering")
                    .with_code("E0257")
                    .with_label(span, "cyclic or excessively deep associated type"),
            );
        }
        out.typed = Some(typed);
        out.mir = None;
        status.on_failed(&pkg, started.elapsed(), out.error_count());
        return out;
    }
    if !unopt_mir.array_size_overflows.is_empty() {
        for ov in &unopt_mir.array_size_overflows {
            let (msg, label) = if ov.layout_aborted {
                match ov.kind {
                    mink_mir::LayoutOverflowKind::GoPack => (
                        format!(
                            "goroutine argument pack `{}` exceeds maximum layout recursion depth",
                            ov.ty_name
                        ),
                        "layout recursion limit exceeded",
                    ),
                    mink_mir::LayoutOverflowKind::Array | mink_mir::LayoutOverflowKind::Type => (
                        format!(
                            "type `{}` exceeds maximum layout recursion depth",
                            ov.ty_name
                        ),
                        "layout recursion limit exceeded",
                    ),
                }
            } else {
                match (ov.kind, ov.gc_limit) {
                    (mink_mir::LayoutOverflowKind::Array, true) => (
                        format!(
                            "pointer-bearing array type `{}` exceeds maximum GC-traceable size ({} bytes)",
                            ov.ty_name,
                            mink_mir::MAX_GC_TRACEABLE_BYTES
                        ),
                        "exceeds maximum GC bitmap coverage",
                    ),
                    (mink_mir::LayoutOverflowKind::Array, false) => (
                        format!(
                            "array type `{}` exceeds maximum supported size ({} bytes)",
                            ov.ty_name,
                            i32::MAX
                        ),
                        "array byte size overflow",
                    ),
                    (mink_mir::LayoutOverflowKind::Type, true) => (
                        format!(
                            "pointer-bearing type `{}` exceeds maximum GC-traceable size ({} bytes)",
                            ov.ty_name,
                            mink_mir::MAX_GC_TRACEABLE_BYTES
                        ),
                        "exceeds maximum GC bitmap coverage",
                    ),
                    (mink_mir::LayoutOverflowKind::Type, false) => (
                        format!(
                            "type `{}` exceeds maximum supported size ({} bytes)",
                            ov.ty_name,
                            i32::MAX
                        ),
                        "type byte size overflow",
                    ),
                    (mink_mir::LayoutOverflowKind::GoPack, true) => (
                        format!(
                            "pointer-bearing goroutine argument pack `{}` exceeds maximum GC-traceable size ({} bytes)",
                            ov.ty_name,
                            mink_mir::MAX_GC_TRACEABLE_BYTES
                        ),
                        "exceeds maximum GC bitmap coverage",
                    ),
                    (mink_mir::LayoutOverflowKind::GoPack, false) => (
                        format!(
                            "goroutine argument pack `{}` exceeds maximum supported size ({} bytes)",
                            ov.ty_name,
                            i32::MAX
                        ),
                        "goroutine argument pack byte size overflow",
                    ),
                }
            };
            out.diagnostics.push(
                Diagnostic::error(msg)
                    .with_code("E0403")
                    .with_label(ov.span, label),
            );
        }
        out.typed = Some(typed);
        out.mir = None;
        status.on_failed(&pkg, started.elapsed(), out.error_count());
        return out;
    }
    let mut opt_mir = unopt_mir.clone();
    let _opt_stats = mink_mir::optimize_package_with_level(&mut opt_mir, mir_opt);
    let bb_count: usize = opt_mir.functions.iter().map(|f| f.blocks.len()).sum();
    let mir_stats = format!("{bb_count} basic blocks");
    status.on_status(StatusKind::Detail, "MIR", &pkg, Some(&mir_stats));

    out.typed = Some(typed);
    out.mir = Some(opt_mir);
    out.unoptimized_mir = Some(unopt_mir);
    out.mir_opt_level = mir_opt;
    out
}

fn load_std_packages(
    ast: &mut Ast,
    sources: &mut SourceMap,
    interner: &mut Interner,
    diagnostics: &mut DiagnosticBag,
) {
    load_std_packages_with_lookup(
        ast,
        sources,
        interner,
        diagnostics,
        mink_std::lookup_std_package,
    );
}

fn load_std_packages_with_lookup(
    ast: &mut Ast,
    sources: &mut SourceMap,
    interner: &mut Interner,
    diagnostics: &mut DiagnosticBag,
    lookup: impl Fn(&str) -> Option<&'static [(&'static str, &'static str)]>,
) {
    let mut loaded: HashSet<String> = ast.packages.iter().map(|p| p.import_path.clone()).collect();
    let mut pending: Vec<String> = Vec::new();

    // Auto-load standard packages that provide well-known unqualified derives
    // (e.g. `#[derive(Debug)]` -> `"std/fmt"`).
    for p in &ast.packages {
        for &did in &p.decls {
            for &aid in ast.attr_slice(ast.decl_attrs(did)) {
                if ast.attrs.pkg()[aid.index()].is_none()
                    && interner.resolve(ast.attrs.name()[aid.index()]) == "derive"
                    && let mink_ast::AttrKind::List(arg_range) = ast.attrs.kind()[aid.index()]
                {
                    for &arg_id in ast.attr_arg_slice(arg_range) {
                        if let Some((None, dname_sym, _)) = ast.attr_arg_as_path(arg_id) {
                            match interner.resolve(dname_sym) {
                                "Debug" => pending.push("std/fmt".to_owned()),
                                "Serialize" | "Deserialize" => {
                                    pending.push("std/encoding/json".to_owned())
                                }
                                _ => {}
                            }
                        }
                    }
                }
            }
        }
    }

    let mut cursor = 0usize;
    loop {
        while cursor < ast.packages.len() {
            let import_ids = ast.packages[cursor].imports.clone();
            cursor += 1;
            for imp_id in import_ids {
                let imp_path = interner
                    .resolve(ast.imports.path()[imp_id.index()])
                    .to_owned();
                pending.push(imp_path);
            }
        }

        let mut loaded_any = false;
        for imp_path in std::mem::take(&mut pending) {
            if loaded.contains(&imp_path) {
                continue;
            }
            let Some(files) = lookup(&imp_path) else {
                continue;
            };
            if files.is_empty() {
                continue;
            }
            loaded.insert(imp_path.clone());
            loaded_any = true;
            let pkg_id = PkgId(ast.packages.len() as u32);
            ast.packages.push(PackageUnit {
                id: pkg_id,
                name: None,
                name_span: Span::DUMMY,
                import_path: imp_path,
                imports: Vec::new(),
                decls: Vec::new(),
            });
            for &(filename, src) in files {
                let file_id = sources.add_file(filename, src);
                mink_parser::parse_file_into_package(
                    file_id,
                    src,
                    pkg_id,
                    ast,
                    interner,
                    diagnostics,
                );
            }
        }

        if !loaded_any {
            break;
        }
    }
}

fn detect_import_cycles(ast: &Ast, interner: &Interner, diagnostics: &mut DiagnosticBag) {
    if ast.packages.len() <= 1 {
        return;
    }
    let mut path_to_pkg: HashMap<&str, PkgId> = HashMap::new();
    for p in &ast.packages {
        if !p.import_path.is_empty() {
            path_to_pkg.insert(p.import_path.as_str(), p.id);
        }
    }

    // 0 = unvisited, 1 = visiting, 2 = visited
    let mut state = vec![0u8; ast.packages.len()];
    let mut stack: Vec<PkgId> = Vec::new();

    #[allow(clippy::too_many_arguments)]
    fn dfs(
        cur: PkgId,
        ast: &Ast,
        interner: &Interner,
        path_to_pkg: &HashMap<&str, PkgId>,
        state: &mut [u8],
        stack: &mut Vec<PkgId>,
        diagnostics: &mut DiagnosticBag,
    ) {
        state[cur.index()] = 1;
        stack.push(cur);
        for &imp_id in &ast.packages[cur.index()].imports {
            let imp_path = interner.resolve(ast.imports.path()[imp_id.index()]);
            let Some(&target) = path_to_pkg.get(imp_path) else {
                continue;
            };
            if state[target.index()] == 1 {
                let pos = stack.iter().position(|&p| p == target).unwrap_or(0);
                let mut chain: Vec<String> = stack[pos..]
                    .iter()
                    .map(|p| pkg_display(ast, *p, interner))
                    .collect();
                chain.push(pkg_display(ast, target, interner));
                let span = ast.imports.path_span()[imp_id.index()];
                diagnostics.push(
                    Diagnostic::error(format!("import cycle detected: {}", chain.join(" -> ")))
                        .with_code("E0265")
                        .with_label(span, "this import creates a dependency cycle"),
                );
            } else if state[target.index()] == 0 {
                dfs(
                    target,
                    ast,
                    interner,
                    path_to_pkg,
                    state,
                    stack,
                    diagnostics,
                );
            }
        }
        stack.pop();
        state[cur.index()] = 2;
    }

    for p in &ast.packages {
        if state[p.id.index()] == 0 {
            dfs(
                p.id,
                ast,
                interner,
                &path_to_pkg,
                &mut state,
                &mut stack,
                diagnostics,
            );
        }
    }
}

fn pkg_display(ast: &Ast, pkg: PkgId, interner: &Interner) -> String {
    let unit = &ast.packages[pkg.index()];
    if !unit.import_path.is_empty() {
        unit.import_path.clone()
    } else if let Some(sym) = unit.name {
        interner.resolve(sym).to_owned()
    } else {
        "main".to_owned()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn is_test_mink_file_matches_go_convention() {
        assert!(is_test_mink_file(Path::new("foo_test.mink")));
        assert!(is_test_mink_file(Path::new("_test.mink")));
        assert!(is_test_mink_file(Path::new("sub/dir/a_test.mink")));

        assert!(!is_test_mink_file(Path::new("test.mink")));
        assert!(!is_test_mink_file(Path::new("main.mink")));
        assert!(!is_test_mink_file(Path::new("foo_tests.mink")));
        assert!(!is_test_mink_file(Path::new("foo_test.mink.bak")));
        assert!(!is_test_mink_file(Path::new("dir_test.mink/main.mink")));
    }

    #[test]
    fn multi_file_std_package_loads_transitively_and_executes() {
        static MULTI_FILES: &[(&str, &str)] = &[
            (
                "std/multi/part1.mink",
                "package multi\nimport \"std/strings\"\nfn helper(s string) int {\n    parts := strings.Split(s, \",\")\n    return len(parts)\n}\n",
            ),
            (
                "std/multi/part2.mink",
                "package multi\nimport \"std/strings\"\nimport \"std/time\"\nfn Run(s string) int {\n    joined := strings.Join(strings.Split(s, \",\"), \":\")\n    return time.Second + helper(s) * 100 + len(joined)\n}\n",
            ),
        ];

        let mut out = parse_source(
            "main.mink",
            "package main\nimport \"std/multi\"\nfn Eval() int {\n    return multi.Run(\"aa,bb,cc\")\n}\n",
        );
        load_std_packages_with_lookup(
            &mut out.ast,
            &mut out.sources,
            &mut out.interner,
            &mut out.diagnostics,
            |path| match path {
                "std/multi" => Some(MULTI_FILES),
                other => mink_std::lookup_std_package(other),
            },
        );
        assert!(
            !out.has_errors(),
            "unexpected parse errors:\n{}",
            out.render_diagnostics_plain()
        );

        // Distinct FileIds registered for part1, part2, and transitive std/strings + part2-only std/time
        let names: Vec<&str> = out
            .sources
            .files()
            .iter()
            .map(|f| f.name.as_str())
            .collect();
        assert!(names.contains(&"std/multi/part1.mink"));
        assert!(names.contains(&"std/multi/part2.mink"));
        assert!(names.contains(&"std/strings/strings.mink"));
        assert!(names.contains(&"std/time/time.mink"));

        // Run sema + mono + MIR + JIT end-to-end
        let mut typed = mink_sema::check_package(&out.ast, &mut out.interner, &mut out.diagnostics);
        assert!(
            !out.has_errors(),
            "unexpected sema errors:\n{}",
            out.render_diagnostics_plain()
        );
        let plan = mink_mono::monomorphize(&out.ast, &mut typed, &out.interner);
        let mut mir = mink_mir::lower_package(&out.ast, &typed, &plan, &out.interner);
        let _ = mink_mir::optimize_package(&mut mir);
        let jit = mink_codegen::JitProgram::compile(&mut mir, &mut out.diagnostics)
            .expect("JIT compile should succeed");
        // time.Second (1000) + 3 parts * 100 + len("aa:bb:cc") (8) = 1308
        assert_eq!(jit.call_i64("Eval"), 1308);
    }

    #[test]
    fn multi_file_std_package_mismatched_package_name_emits_e0115() {
        static BAD_FILES: &[(&str, &str)] = &[
            ("std/bad/a.mink", "package bad\nfn A() int { return 1 }\n"),
            ("std/bad/b.mink", "package other\nfn B() int { return 2 }\n"),
        ];

        let mut out = parse_source(
            "main.mink",
            "package main\nimport \"std/bad\"\nfn main() {}\n",
        );
        load_std_packages_with_lookup(
            &mut out.ast,
            &mut out.sources,
            &mut out.interner,
            &mut out.diagnostics,
            |path| {
                if path == "std/bad" {
                    Some(BAD_FILES)
                } else {
                    None
                }
            },
        );
        assert!(out.has_errors());
        assert!(
            out.diagnostics
                .iter()
                .any(|d| d.code.as_deref() == Some("E0115")),
            "expected E0115, got:\n{}",
            out.render_diagnostics_plain()
        );
    }

    #[test]
    fn multi_file_std_package_empty_slice_is_skipped() {
        static EMPTY_FILES: &[(&str, &str)] = &[];

        let mut out = parse_source(
            "main.mink",
            "package main\nimport \"std/empty\"\nfn main() {}\n",
        );
        load_std_packages_with_lookup(
            &mut out.ast,
            &mut out.sources,
            &mut out.interner,
            &mut out.diagnostics,
            |path| {
                if path == "std/empty" {
                    Some(EMPTY_FILES)
                } else {
                    None
                }
            },
        );
        // Empty slice must not register a broken empty PackageUnit
        assert_eq!(out.ast.packages.len(), 1);
    }
}
