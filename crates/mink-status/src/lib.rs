//! Cargo-inspired terminal status reporter for the Mink compiler.
//!
//! Mink's signature gutter pairs a phase glyph, a right-aligned verb, and a
//! hairline vertical rail (`│`) with dimmed metadata and timings:
//!
//! ```text
//!   ◆  Parsing │ main (main.mink)
//!   ◆ Checking │ main
//!   ◆ Lowering │ main (3 fns)
//!   ◆  Codegen │ main (object)
//!   ◆  Linking │ main -> ./main
//!   ✓ Finished │ main in 14.2ms
//! ```

use std::env;
use std::fmt;
use std::io::{self, IsTerminal, Stderr, Write};
use std::time::Duration;

const VERB_WIDTH: usize = 8;

/// Controls how much status output is emitted.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Verbosity {
    /// Suppresses progress and detail lines; still emits warnings and failures.
    Quiet,
    /// Emits standard compilation phase and summary lines.
    #[default]
    Normal,
    /// Emits standard lines plus sub-phase detail lines.
    Verbose,
}

/// Controls ANSI color styling in emitted status lines.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ColorMode {
    /// Enables color when stderr is a TTY and `NO_COLOR` is unset (or `CLICOLOR_FORCE` is set).
    #[default]
    Auto,
    Always,
    Never,
}

impl ColorMode {
    pub fn resolve(self, is_tty: bool) -> bool {
        match self {
            Self::Always => true,
            Self::Never => false,
            Self::Auto => {
                if env::var_os("NO_COLOR").is_some() {
                    return false;
                }
                if env::var_os("CLICOLOR_FORCE").is_some_and(|v| v != "0" && !v.is_empty()) {
                    return true;
                }
                is_tty
            }
        }
    }
}

/// Visual category for a status line.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StatusKind {
    /// Active compilation phase (`◆`, bold cyan).
    Active,
    /// Successful completion (`✓`, bold green).
    Success,
    /// Non-fatal warning (`▲`, bold yellow).
    Warning,
    /// Fatal compilation or link failure (`✕`, bold red).
    Error,
    /// Verbose sub-step detail (`·`, dimmed).
    Detail,
}

impl StatusKind {
    const fn glyph(self) -> &'static str {
        match self {
            Self::Active => "◆",
            Self::Success => "✓",
            Self::Warning => "▲",
            Self::Error => "✕",
            Self::Detail => "·",
        }
    }

    const fn ansi_style(self) -> &'static str {
        match self {
            Self::Active => "\x1b[1;36m",  // bold cyan
            Self::Success => "\x1b[1;32m", // bold green
            Self::Warning => "\x1b[1;33m", // bold yellow
            Self::Error => "\x1b[1;31m",   // bold red
            Self::Detail => "\x1b[2m",     // dim
        }
    }
}

const ANSI_RESET: &str = "\x1b[0m";
const ANSI_BOLD: &str = "\x1b[1m";
const ANSI_DIM: &str = "\x1b[2m";

/// Sink interface consumed by compiler passes (`mink-driver`, `mink-cli`) to
/// report progress without coupling directly to terminal I/O.
pub trait StatusObserver {
    fn on_status(&mut self, kind: StatusKind, verb: &str, subject: &str, detail: Option<&str>);

    fn on_finished(&mut self, subject: &str, elapsed: Duration) {
        let timing = format!("in {}", format_duration(elapsed));
        self.on_status(StatusKind::Success, "Finished", subject, Some(&timing));
    }

    fn on_failed(&mut self, subject: &str, elapsed: Duration, error_count: usize) {
        let noun = if error_count == 1 { "error" } else { "errors" };
        let detail = format!(
            "after {} ({error_count} {noun})",
            format_duration(elapsed)
        );
        self.on_status(StatusKind::Error, "Failed", subject, Some(&detail));
    }
}

/// No-op observer used when callers do not need status output.
#[derive(Debug, Default, Clone, Copy)]
pub struct NullObserver;

impl StatusObserver for NullObserver {
    fn on_status(&mut self, _kind: StatusKind, _verb: &str, _subject: &str, _detail: Option<&str>) {}
}

/// Cargo-inspired, Mink-styled status reporter writing to any [`Write`] sink.
pub struct Reporter<W: Write> {
    writer: W,
    verbosity: Verbosity,
    styled: bool,
    fixed_elapsed: Option<Duration>,
}

impl Reporter<Stderr> {
    /// Creates a reporter writing to `stderr`, resolving ANSI colors from `color`
    /// and terminal capabilities.
    pub fn stderr(verbosity: Verbosity, color: ColorMode) -> Self {
        let stderr = io::stderr();
        let styled = color.resolve(stderr.is_terminal());
        Self::new(stderr, verbosity, styled)
    }
}

impl<W: Write> Reporter<W> {
    pub fn new(writer: W, verbosity: Verbosity, styled: bool) -> Self {
        Self {
            writer,
            verbosity,
            styled,
            fixed_elapsed: None,
        }
    }

    /// Overrides reported durations with a deterministic value (useful for
    /// snapshot tests).
    pub fn with_fixed_elapsed(mut self, elapsed: Duration) -> Self {
        self.fixed_elapsed = Some(elapsed);
        self
    }

    pub fn verbosity(&self) -> Verbosity {
        self.verbosity
    }

    pub fn is_styled(&self) -> bool {
        self.styled
    }

    pub fn into_inner(self) -> W {
        self.writer
    }

    pub fn parsing(&mut self, pkg: &str, source_name: &str) {
        let detail = format!("({source_name})");
        self.status(StatusKind::Active, "Parsing", pkg, Some(&detail));
    }

    pub fn checking(&mut self, pkg: &str, detail: Option<&str>) {
        self.status(StatusKind::Active, "Checking", pkg, detail);
    }

    pub fn lowering(&mut self, pkg: &str, fn_count: usize) {
        let noun = if fn_count == 1 { "fn" } else { "fns" };
        let detail = format!("({fn_count} {noun})");
        self.status(StatusKind::Active, "Lowering", pkg, Some(&detail));
    }

    pub fn codegen(&mut self, pkg: &str, target_label: &str) {
        let detail = format!("({target_label})");
        self.status(StatusKind::Active, "Codegen", pkg, Some(&detail));
    }

    pub fn linking(&mut self, pkg: &str, output_path: &str) {
        let detail = format!("-> {output_path}");
        self.status(StatusKind::Active, "Linking", pkg, Some(&detail));
    }

    pub fn running(&mut self, pkg: &str, detail: Option<&str>) {
        self.status(StatusKind::Active, "Running", pkg, detail);
    }

    pub fn detail(&mut self, verb: &str, subject: &str, detail: Option<&str>) {
        self.status(StatusKind::Detail, verb, subject, detail);
    }

    pub fn warning(&mut self, subject: &str, detail: Option<&str>) {
        self.status(StatusKind::Warning, "Warning", subject, detail);
    }

    pub fn error(&mut self, subject: &str, detail: Option<&str>) {
        self.status(StatusKind::Error, "Error", subject, detail);
    }

    pub fn finished(&mut self, subject: &str, elapsed: Duration) {
        let effective = self.fixed_elapsed.unwrap_or(elapsed);
        let timing = format!("in {}", format_duration(effective));
        self.status(StatusKind::Success, "Finished", subject, Some(&timing));
    }

    pub fn failed(&mut self, subject: &str, elapsed: Duration, error_count: usize) {
        let effective = self.fixed_elapsed.unwrap_or(elapsed);
        let noun = if error_count == 1 { "error" } else { "errors" };
        let detail = format!(
            "after {} ({error_count} {noun})",
            format_duration(effective)
        );
        self.status(StatusKind::Error, "Failed", subject, Some(&detail));
    }

    pub fn status(&mut self, kind: StatusKind, verb: &str, subject: &str, detail: Option<&str>) {
        if !self.should_emit(kind) {
            return;
        }
        let _ = self.write_line(kind, verb, subject, detail);
    }

    fn should_emit(&self, kind: StatusKind) -> bool {
        match self.verbosity {
            Verbosity::Quiet => matches!(kind, StatusKind::Warning | StatusKind::Error),
            Verbosity::Normal => !matches!(kind, StatusKind::Detail),
            Verbosity::Verbose => true,
        }
    }

    fn write_line(
        &mut self,
        kind: StatusKind,
        verb: &str,
        subject: &str,
        detail: Option<&str>,
    ) -> io::Result<()> {
        let glyph = kind.glyph();
        if self.styled {
            let style = kind.ansi_style();
            write!(
                self.writer,
                "  {style}{glyph} {verb:>VERB_WIDTH$}{ANSI_RESET} {ANSI_DIM}│{ANSI_RESET} "
            )?;
            match kind {
                StatusKind::Detail => {
                    write!(self.writer, "{ANSI_DIM}{subject}{ANSI_RESET}")?;
                }
                StatusKind::Success | StatusKind::Error => {
                    write!(self.writer, "{ANSI_BOLD}{subject}{ANSI_RESET}")?;
                }
                _ => {
                    write!(self.writer, "{subject}")?;
                }
            }
            if let Some(d) = detail {
                write!(self.writer, " {ANSI_DIM}{d}{ANSI_RESET}")?;
            }
            writeln!(self.writer)
        } else {
            write!(self.writer, "  {glyph} {verb:>VERB_WIDTH$} │ {subject}")?;
            if let Some(d) = detail {
                write!(self.writer, " {d}")?;
            }
            writeln!(self.writer)
        }
    }
}

impl<W: Write> StatusObserver for Reporter<W> {
    fn on_status(&mut self, kind: StatusKind, verb: &str, subject: &str, detail: Option<&str>) {
        self.status(kind, verb, subject, detail);
    }

    fn on_finished(&mut self, subject: &str, elapsed: Duration) {
        self.finished(subject, elapsed);
    }

    fn on_failed(&mut self, subject: &str, elapsed: Duration, error_count: usize) {
        self.failed(subject, elapsed, error_count);
    }
}

/// Formats a compilation duration compactly (`420µs`, `14.2ms`, `1.42s`).
pub fn format_duration(duration: Duration) -> FormattedDuration {
    FormattedDuration(duration)
}

#[derive(Debug, Clone, Copy)]
pub struct FormattedDuration(Duration);

impl fmt::Display for FormattedDuration {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let nanos = self.0.as_nanos();
        if nanos < 1_000 {
            write!(f, "{nanos}ns")
        } else if nanos < 1_000_000 {
            write!(f, "{}µs", nanos / 1_000)
        } else if nanos < 1_000_000_000 {
            let ms = self.0.as_secs_f64() * 1_000.0;
            write!(f, "{ms:.1}ms")
        } else {
            let s = self.0.as_secs_f64();
            write!(f, "{s:.2}s")
        }
    }
}
