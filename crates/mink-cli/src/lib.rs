pub mod cmd;

use std::fs;
use std::io::Stderr;
use std::path::Path;
use std::process::ExitCode;
use std::time::Instant;

use clap::{Parser, Subcommand, ValueEnum};
use mink_driver::CompileOutput;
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
    /// Typecheck a Mink source file.
    Check(cmd::check::Args),
    /// Compile and link a Mink source file into a native binary.
    Build(cmd::build::Args),
    /// Compile and run a Mink source file or package immediately.
    Run(cmd::run::Args),
}

/// Shared execution context passed to every CLI subcommand.
pub struct Context {
    pub reporter: Reporter<Stderr>,
    pub started: Instant,
}

impl Context {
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

    pub fn print_diagnostics(&self, out: &CompileOutput) {
        if self.reporter.is_styled() {
            eprint!("{}", out.render_diagnostics_fancy());
        } else {
            eprint!("{}", out.render_diagnostics_plain());
        }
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
        let mut ctx = Context {
            reporter: Reporter::stderr(verbosity, self.color.into()),
            started: Instant::now(),
        };

        match self.command {
            Command::Check(args) => args.exec(&mut ctx),
            Command::Build(args) => args.exec(&mut ctx),
            Command::Run(args) => args.exec(&mut ctx),
        }
    }
}
