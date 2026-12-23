use mink_ast::Ast;
use mink_codegen::JitProgram;
use mink_diagnostics::DiagnosticBag;
use mink_mir::MirPackage;
use mink_sema::TypedPackage;
use mink_span::{Interner, SourceMap};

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
        let mir = self.mir.as_ref()?;
        mink_codegen::emit_clif_text(mir, &mut self.diagnostics)
    }

    pub fn compile_to_object(&mut self) -> Option<Vec<u8>> {
        let mir = self.mir.as_ref()?;
        mink_codegen::compile_to_object(mir, &mut self.diagnostics)
    }

    pub fn compile_jit(&mut self) -> Option<JitProgram> {
        let mir = self.mir.as_ref()?;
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

/// Runs the full frontend + middle-end pipeline: lex -> parse -> sema -> MIR.
pub fn check_source(filename: &str, source: &str) -> CompileOutput {
    let mut out = parse_source(filename, source);
    if out.diagnostics.has_errors() {
        return out;
    }

    let typed = mink_sema::check_package(&out.ast, &out.interner, &mut out.diagnostics);
    if out.diagnostics.has_errors() {
        out.typed = Some(typed);
        return out;
    }

    let mir = mink_mir::lower_package(&out.ast, &typed, &out.interner);
    out.typed = Some(typed);
    out.mir = Some(mir);
    out
}
