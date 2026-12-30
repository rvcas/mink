pub mod cmd;

use std::fs;
use std::io::{Stderr, Write};
use std::path::Path;
use std::process::ExitCode;
use std::time::Instant;

use clap::{Parser, Subcommand, ValueEnum};
use mink_diagnostics::DiagnosticBag;
use mink_driver::{CompileOutput, OptLevel};
use mink_span::SourceMap;
use mink_status::{ColorMode, Reporter, Verbosity};

/// Color output preference for Mink CLI diagnostics and status reporting.
#[derive(ValueEnum, Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ColorChoice {
    #[default]
    Auto,
    Always,
    Never,
}

impl From<ColorChoice> for ColorMode {
    fn from(value: ColorChoice) -> Self {
        match value {
            ColorChoice::Auto => Self::Auto,
            ColorChoice::Always => Self::Always,
            ColorChoice::Never => Self::Never,
        }
    }
}

/// CLI optimization level argument (`-O 0|1|2|s`).
#[derive(ValueEnum, Debug, Clone, Copy, PartialEq, Eq)]
pub enum OptLevelArg {
    #[value(name = "0")]
    O0,
    #[value(name = "1")]
    O1,
    #[value(name = "2")]
    O2,
    #[value(name = "s")]
    Os,
}

impl From<OptLevelArg> for OptLevel {
    fn from(value: OptLevelArg) -> Self {
        match value {
            OptLevelArg::O0 => Self::O0,
            OptLevelArg::O1 => Self::O1,
            OptLevelArg::O2 => Self::O2,
            OptLevelArg::Os => Self::Os,
        }
    }
}

/// Resolves `--release` and `-O <level>` flags into the effective [`OptLevel`].
pub fn resolve_opt_level(release: bool, opt_level: Option<OptLevelArg>) -> OptLevel {
    if release {
        OptLevel::O2
    } else {
        opt_level.map_or(OptLevel::O0, OptLevel::from)
    }
}

/// Artifact kind emitted by `mink build --emit <kind>`.
#[derive(ValueEnum, Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum EmitKind {
    #[default]
    Exe,
    Obj,
    Clif,
    Mir,
}

/// The Mink programming language compiler CLI.
#[derive(Parser, Debug)]
#[command(
    name = "mink",
    version,
    about = "The Mink programming language compiler"
)]
pub struct Cli {
    /// Suppress progress output; still prints warnings and errors.
    #[arg(short, long, global = true, conflicts_with = "verbose")]
    pub quiet: bool,

    /// Print detailed sub-phase compiler metrics.
    #[arg(short, long, global = true, conflicts_with = "quiet")]
    pub verbose: bool,

    /// Control colored terminal output.
    #[arg(long, global = true, value_enum, default_value_t = ColorChoice::Auto)]
    pub color: ColorChoice,

    #[command(subcommand)]
    pub command: Command,
}

impl Default for Cli {
    fn default() -> Self {
        Self::parse()
    }
}

#[derive(Subcommand, Debug)]
pub enum Command {
    /// Typecheck a Mink source file, package directory, or project.
    Check(cmd::check::Args),
    /// Compile and link a Mink source file, package directory, or project into a native binary.
    Build(cmd::build::Args),
    /// Compile and run a Mink source file, package directory, or project immediately.
    Run(cmd::run::Args),
    /// Discover and run `*_test.mink` tests.
    Test(cmd::test::Args),
    /// Format Mink source files canonically.
    Fmt(cmd::fmt::Args),
    /// Initialize a new Mink project (`mink.toml` + starter files).
    Init(cmd::init::Args),
    /// Start the Mink Language Server (LSP) over stdio.
    Lsp(cmd::lsp::Args),
}

/// Shared execution context passed to every CLI subcommand.
pub struct Context<W: Write = Stderr> {
    pub reporter: Reporter<W>,
    pub started: Instant,
    diag_capture: Option<String>,
}

impl Context<Stderr> {
    pub fn stderr(verbosity: Verbosity, color: ColorMode) -> Self {
        Self {
            reporter: Reporter::stderr(verbosity, color),
            started: Instant::now(),
            diag_capture: None,
        }
    }
}

impl Context<Vec<u8>> {
    /// Creates an in-memory CLI execution context capturing both status lines
    /// and rendered `miette` diagnostics for zero-spawn in-process tests.
    pub fn captured(verbosity: Verbosity) -> Self {
        Self {
            reporter: Reporter::new(Vec::new(), verbosity, false),
            started: Instant::now(),
            diag_capture: Some(String::new()),
        }
    }

    pub fn captured_diagnostics(&self) -> &str {
        self.diag_capture.as_deref().unwrap_or("")
    }

    pub fn into_status_string(self) -> String {
        String::from_utf8(self.reporter.into_inner()).unwrap_or_default()
    }
}

impl<W: Write> Context<W> {
    pub fn read_source(&mut self, path: &Path) -> Option<String> {
        match fs::read_to_string(path) {
            Ok(src) => Some(src),
            Err(err) => {
                self.reporter
                    .error(&path.display().to_string(), Some(&err.to_string()));
                None
            }
        }
    }

    pub fn print_diagnostic_bag(&mut self, bag: &DiagnosticBag, sources: &SourceMap) {
        let rendered = if self.reporter.is_styled() {
            bag.render_fancy(sources)
        } else {
            bag.render_plain(sources)
        };
        if let Some(buf) = &mut self.diag_capture {
            buf.push_str(&rendered);
        } else {
            eprint!("{rendered}");
        }
    }

    pub fn print_diagnostics(&mut self, out: &CompileOutput) {
        self.print_diagnostic_bag(&out.diagnostics, &out.sources);
    }
}

impl Cli {
    pub fn exec(self) -> ExitCode {
        let verbosity = if self.quiet {
            Verbosity::Quiet
        } else if self.verbose {
            Verbosity::Verbose
        } else {
            Verbosity::Normal
        };
        let mut ctx = Context::stderr(verbosity, self.color.into());
        self.exec_with_context(&mut ctx)
    }

    pub fn exec_with_context<W: Write>(self, ctx: &mut Context<W>) -> ExitCode {
        match self.command {
            Command::Check(args) => args.exec(ctx),
            Command::Build(args) => args.exec(ctx),
            Command::Run(args) => args.exec(ctx),
            Command::Test(args) => args.exec(ctx),
            Command::Fmt(args) => args.exec(ctx),
            Command::Init(args) => args.exec(ctx),
            Command::Lsp(args) => args.exec(ctx),
        }
    }
}
