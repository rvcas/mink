use std::time::Instant;

use mink_ast::Ast;
use mink_codegen::JitProgram;
use mink_diagnostics::{DiagnosticBag, Severity};
use mink_mir::MirPackage;
use mink_sema::TypedPackage;
use mink_span::{Interner, SourceMap};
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

    let mut out = parse_source(filename, source);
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

    let mir = mink_mir::lower_package(&out.ast, &typed, &plan, &out.interner);
    let bb_count: usize = mir.functions.iter().map(|f| f.blocks.len()).sum();
    let mir_stats = format!("{bb_count} basic blocks");
    status.on_status(StatusKind::Detail, "MIR", &pkg, Some(&mir_stats));

    out.typed = Some(typed);
    out.mir = Some(mir);
    out
}
