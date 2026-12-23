use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::path::Path;
use std::time::Instant;

use mink_ast::{Ast, PackageUnit};
use mink_codegen::JitProgram;
use mink_diagnostics::{Diagnostic, DiagnosticBag, Severity};
use mink_mir::MirPackage;
use mink_sema::TypedPackage;
use mink_span::{Interner, PkgId, SourceMap, Span};
use mink_status::{NullObserver, StatusKind, StatusObserver};

/// Artifacts produced by running the Mink compiler frontend & middle-end.
pub struct CompileOutput {
    pub sources: SourceMap,
    pub interner: Interner,
    pub ast: Ast,
    pub typed: Option<TypedPackage>,
    pub mir: Option<MirPackage>,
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

    pub fn emit_clif_text(&mut self) -> Option<String> {
        let mir = self.mir.as_mut()?;
        mink_codegen::emit_clif_text(mir, &mut self.diagnostics)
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
        let bytes = mink_codegen::compile_to_object(mir, &mut self.diagnostics)?;
        let size_detail = format!("{} bytes (.o)", bytes.len());
        status.on_status(StatusKind::Detail, "Object", &pkg, Some(&size_detail));
        Some(bytes)
    }

    pub fn compile_jit(&mut self) -> Option<JitProgram> {
        let mir = self.mir.as_mut()?;
        JitProgram::compile(mir, &mut self.diagnostics)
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
        let ret_kind = {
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
                    "`main` must return unit or an integer exit code, not an aggregate type"
                        .to_owned(),
                );
            }
            mir.types.kind(main_fn.return_ty).clone()
        };

        status.on_status(StatusKind::Active, "Codegen", &pkg, Some("(jit)"));
        let jit = self
            .compile_jit()
            .ok_or_else(|| "Cranelift JIT compilation failed".to_owned())?;

        status.on_status(StatusKind::Active, "Running", &pkg, None);
        mink_rt::set_program_args(program_args);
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
            _ => {
                mink_rt::clear_program_args();
                return Err("`main` must return unit or an integer exit code".to_owned());
            }
        };
        mink_rt::mink_rt_flush_stdio();
        mink_rt::clear_program_args();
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
    let started = Instant::now();
    status.on_status(StatusKind::Active, "Parsing", filename, None);
    let out = parse_source(filename, source);
    finish_pipeline(out, started, status)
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
    let started = Instant::now();
    status.on_status(StatusKind::Active, "Parsing", "workspace", None);
    let out = parse_packages(files);
    finish_pipeline(out, started, status)
}

/// Loads a Mink file or package directory from disk, transitively resolves local
/// `import "<dir>"` subdirectories relative to the root directory, and compiles to MIR.
pub fn check_path_with_status(path: &Path, status: &mut dyn StatusObserver) -> CompileOutput {
    let started = Instant::now();
    let label = path.display().to_string();
    status.on_status(StatusKind::Active, "Parsing", &label, None);

    let mut sources = SourceMap::new();
    let mut interner = Interner::new();
    let mut diagnostics = DiagnosticBag::new();
    let mut ast = Ast::new();

    let (root_dir, root_files) = if path.is_dir() {
        match collect_mink_files(path) {
            Ok(files) if !files.is_empty() => (path.to_path_buf(), files),
            Ok(_) => {
                diagnostics.push(
                    Diagnostic::error(format!(
                        "directory `{}` contains no `.mink` source files",
                        path.display()
                    ))
                    .with_code("E0001"),
                );
                return CompileOutput {
                    sources,
                    interner,
                    ast,
                    typed: None,
                    mir: None,
                    diagnostics,
                };
            }
            Err(err) => {
                diagnostics.push(
                    Diagnostic::error(format!("failed to read `{}`: {err}", path.display()))
                        .with_code("E0001"),
                );
                return CompileOutput {
                    sources,
                    interner,
                    ast,
                    typed: None,
                    mir: None,
                    diagnostics,
                };
            }
        }
    } else {
        let dir = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."))
            .to_path_buf();
        (dir, vec![path.to_path_buf()])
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

    // Transitively load imported local package directories relative to `root_dir`.
    let mut loaded_paths: HashSet<String> = HashSet::new();
    loaded_paths.insert(String::new());
    let mut pkg_cursor = 0usize;
    while pkg_cursor < ast.packages.len() {
        let import_ids = ast.packages[pkg_cursor].imports.clone();
        pkg_cursor += 1;
        for imp_id in import_ids {
            let imp_path = interner
                .resolve(ast.imports.path()[imp_id.index()])
                .to_owned();
            if loaded_paths.contains(&imp_path) {
                continue;
            }
            let dir = root_dir.join(&imp_path);
            let Ok(files) = collect_mink_files(&dir) else {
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
            for file_path in files {
                parse_disk_file(
                    &file_path,
                    pkg_id,
                    &mut sources,
                    &mut ast,
                    &mut interner,
                    &mut diagnostics,
                );
            }
        }
    }

    sync_root_metadata(&mut ast);

    let out = CompileOutput {
        sources,
        interner,
        ast,
        typed: None,
        mir: None,
        diagnostics,
    };
    finish_pipeline(out, started, status)
}

fn collect_mink_files(dir: &Path) -> std::io::Result<Vec<std::path::PathBuf>> {
    let mut files = Vec::new();
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let p = entry.path();
        if p.is_file() && p.extension().is_some_and(|e| e == "mink") {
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
    let fn_count = plan.functions.len();
    let fn_noun = if fn_count == 1 { "fn" } else { "fns" };
    let fn_detail = format!("({fn_count} {fn_noun})");
    status.on_status(StatusKind::Active, "Lowering", &pkg, Some(&fn_detail));

    let mut mir = mink_mir::lower_package(&out.ast, &typed, &plan, &out.interner);
    let _opt_stats = mink_mir::optimize_package(&mut mir);
    let bb_count: usize = mir.functions.iter().map(|f| f.blocks.len()).sum();
    let mir_stats = format!("{bb_count} basic blocks");
    status.on_status(StatusKind::Detail, "MIR", &pkg, Some(&mir_stats));

    out.typed = Some(typed);
    out.mir = Some(mir);
    out
}

fn load_std_packages(
    ast: &mut Ast,
    sources: &mut SourceMap,
    interner: &mut Interner,
    diagnostics: &mut DiagnosticBag,
) {
    let mut loaded: HashSet<String> = ast.packages.iter().map(|p| p.import_path.clone()).collect();
    let mut cursor = 0usize;
    while cursor < ast.packages.len() {
        let import_ids = ast.packages[cursor].imports.clone();
        cursor += 1;
        for imp_id in import_ids {
            let imp_path = interner
                .resolve(ast.imports.path()[imp_id.index()])
                .to_owned();
            if loaded.contains(&imp_path) {
                continue;
            }
            let Some((filename, src)) = mink_std::lookup_std_package(&imp_path) else {
                continue;
            };
            loaded.insert(imp_path.clone());
            let pkg_id = PkgId(ast.packages.len() as u32);
            ast.packages.push(PackageUnit {
                id: pkg_id,
                name: None,
                name_span: Span::DUMMY,
                import_path: imp_path,
                imports: Vec::new(),
                decls: Vec::new(),
            });
            let file_id = sources.add_file(filename, src);
            mink_parser::parse_file_into_package(file_id, src, pkg_id, ast, interner, diagnostics);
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
