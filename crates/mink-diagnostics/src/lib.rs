use std::fmt;

use miette::{GraphicalReportHandler, GraphicalTheme, LabeledSpan, NamedSource, SourceSpan};
use mink_span::{FileId, SourceMap, Span};

/// Severity of a compiler diagnostic.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Severity {
    Error,
    Warning,
    Advice,
}

impl From<Severity> for miette::Severity {
    fn from(value: Severity) -> Self {
        match value {
            Severity::Error => Self::Error,
            Severity::Warning => Self::Warning,
            Severity::Advice => Self::Advice,
        }
    }
}

/// Source-anchored label attached to a [`Diagnostic`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Label {
    pub span: Span,
    pub message: String,
    pub primary: bool,
}

/// Unified compiler diagnostic emitted directly by all compiler passes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Diagnostic {
    pub severity: Severity,
    pub code: Option<String>,
    pub message: String,
    pub labels: Vec<Label>,
    pub help: Option<String>,
    pub notes: Vec<String>,
}

impl Diagnostic {
    pub fn error(message: impl Into<String>) -> Self {
        Self {
            severity: Severity::Error,
            code: None,
            message: message.into(),
            labels: Vec::new(),
            help: None,
            notes: Vec::new(),
        }
    }

    pub fn warning(message: impl Into<String>) -> Self {
        Self {
            severity: Severity::Warning,
            code: None,
            message: message.into(),
            labels: Vec::new(),
            help: None,
            notes: Vec::new(),
        }
    }

    pub fn with_code(mut self, code: impl Into<String>) -> Self {
        self.code = Some(code.into());
        self
    }

    pub fn with_label(mut self, span: Span, message: impl Into<String>) -> Self {
        self.labels.push(Label {
            span,
            message: message.into(),
            primary: true,
        });
        self
    }

    pub fn with_secondary_label(mut self, span: Span, message: impl Into<String>) -> Self {
        self.labels.push(Label {
            span,
            message: message.into(),
            primary: false,
        });
        self
    }

    pub fn with_help(mut self, help: impl Into<String>) -> Self {
        self.help = Some(help.into());
        self
    }

    pub fn with_note(mut self, note: impl Into<String>) -> Self {
        self.notes.push(note.into());
        self
    }

    fn primary_file(&self) -> Option<FileId> {
        self.labels
            .iter()
            .find(|l| l.primary && l.span.file != FileId::DUMMY)
            .or_else(|| self.labels.iter().find(|l| l.span.file != FileId::DUMMY))
            .map(|l| l.span.file)
    }

    /// Materializes a [`miette::Diagnostic`]-implementing report bound to `sources`.
    pub fn to_report(&self, sources: &SourceMap) -> DiagnosticReport {
        let file = self.primary_file();
        let source_code = file
            .and_then(|id| sources.get(id))
            .map(|f| NamedSource::new(f.name.clone(), f.source.clone()));

        let labels = self
            .labels
            .iter()
            .filter(|l| Some(l.span.file) == file)
            .map(|l| {
                let span = SourceSpan::new((l.span.start as usize).into(), l.span.len() as usize);
                if l.primary {
                    LabeledSpan::new_primary_with_span(Some(l.message.clone()), span)
                } else {
                    LabeledSpan::new_with_span(Some(l.message.clone()), span)
                }
            })
            .collect();

        let help = match (&self.help, self.notes.is_empty()) {
            (Some(h), true) => Some(h.clone()),
            (Some(h), false) => Some(format!("{h}\n{}", self.notes.join("\n"))),
            (None, false) => Some(self.notes.join("\n")),
            (None, true) => None,
        };

        DiagnosticReport {
            severity: self.severity.into(),
            code: self.code.clone(),
            message: self.message.clone(),
            help,
            source_code,
            labels,
        }
    }
}

/// Owned [`miette::Diagnostic`] adapter produced from a [`Diagnostic`] and [`SourceMap`].
#[derive(Debug)]
pub struct DiagnosticReport {
    severity: miette::Severity,
    code: Option<String>,
    message: String,
    help: Option<String>,
    source_code: Option<NamedSource<String>>,
    labels: Vec<LabeledSpan>,
}

impl fmt::Display for DiagnosticReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for DiagnosticReport {}

impl miette::Diagnostic for DiagnosticReport {
    fn code<'a>(&'a self) -> Option<Box<dyn fmt::Display + 'a>> {
        self.code
            .as_ref()
            .map(|c| Box::new(c.as_str()) as Box<dyn fmt::Display + 'a>)
    }

    fn severity(&self) -> Option<miette::Severity> {
        Some(self.severity)
    }

    fn help<'a>(&'a self) -> Option<Box<dyn fmt::Display + 'a>> {
        self.help
            .as_ref()
            .map(|h| Box::new(h.as_str()) as Box<dyn fmt::Display + 'a>)
    }

    fn source_code(&self) -> Option<&dyn miette::SourceCode> {
        self.source_code
            .as_ref()
            .map(|s| s as &dyn miette::SourceCode)
    }

    fn labels(&self) -> Option<Box<dyn Iterator<Item = LabeledSpan> + '_>> {
        if self.labels.is_empty() {
            None
        } else {
            Some(Box::new(self.labels.iter().cloned()))
        }
    }
}

/// Collection of diagnostics accumulated across compilation phases.
#[derive(Debug, Default, Clone)]
pub struct DiagnosticBag {
    diagnostics: Vec<Diagnostic>,
}

impl DiagnosticBag {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push(&mut self, diagnostic: Diagnostic) {
        self.diagnostics.push(diagnostic);
    }

    pub fn insert(&mut self, index: usize, diagnostic: Diagnostic) {
        self.diagnostics.insert(index, diagnostic);
    }

    pub fn drain_from(&mut self, index: usize) -> Vec<Diagnostic> {
        let idx = index.min(self.diagnostics.len());
        self.diagnostics.drain(idx..).collect()
    }

    pub fn extend(&mut self, other: Self) {
        self.diagnostics.extend(other.diagnostics);
    }

    pub fn is_empty(&self) -> bool {
        self.diagnostics.is_empty()
    }

    pub fn len(&self) -> usize {
        self.diagnostics.len()
    }

    pub fn has_errors(&self) -> bool {
        self.diagnostics
            .iter()
            .any(|d| d.severity == Severity::Error)
    }

    pub fn iter(&self) -> impl Iterator<Item = &Diagnostic> {
        self.diagnostics.iter()
    }

    pub fn diagnostics(&self) -> &[Diagnostic] {
        &self.diagnostics
    }

    pub fn into_diagnostics(self) -> Vec<Diagnostic> {
        self.diagnostics
    }

    /// Renders all diagnostics using miette's deterministic, colorless Unicode theme
    /// (ideal for snapshot testing and non-TTY output).
    pub fn render_plain(&self, sources: &SourceMap) -> String {
        let handler = GraphicalReportHandler::new_themed(GraphicalTheme::unicode_nocolor());
        self.render_with_handler(sources, &handler)
    }

    /// Renders all diagnostics with ANSI colors for terminal output.
    pub fn render_fancy(&self, sources: &SourceMap) -> String {
        let handler = GraphicalReportHandler::new();
        self.render_with_handler(sources, &handler)
    }

    fn render_with_handler(&self, sources: &SourceMap, handler: &GraphicalReportHandler) -> String {
        let mut out = String::new();
        for diag in &self.diagnostics {
            let report = diag.to_report(sources);
            let _ = handler.render_report(&mut out, &report);
        }
        out
    }
}
