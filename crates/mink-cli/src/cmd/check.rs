use std::io::Write;
use std::path::PathBuf;
use std::process::ExitCode;

use crate::Context;

/// Typecheck a Mink source file or package directory without emitting a binary.
#[derive(clap::Args, Debug)]
pub struct Args {
    /// Input `.mink` source file, package directory, or project root (defaults to `.`).
    #[arg(default_value = ".")]
    pub file: PathBuf,
}

impl Args {
    pub fn exec<W: Write>(self, ctx: &mut Context<W>) -> ExitCode {
        let out = mink_driver::check_path_with_status(&self.file, &mut ctx.reporter);
        if out.has_errors() {
            ctx.print_diagnostics(&out);
            return ExitCode::FAILURE;
        }
        ctx.reporter
            .finished(out.package_name(), ctx.started.elapsed());
        ExitCode::SUCCESS
    }
}
