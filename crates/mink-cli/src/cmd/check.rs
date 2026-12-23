use std::path::PathBuf;
use std::process::ExitCode;

use crate::Context;

/// Typecheck a Mink source file without emitting a binary.
#[derive(clap::Args, Debug)]
pub struct Args {
    /// Input `.mink` source file.
    pub file: PathBuf,
}

impl Args {
    pub fn exec(self, ctx: &mut Context) -> ExitCode {
        let Some(source) = ctx.read_source(&self.file) else {
            return ExitCode::FAILURE;
        };
        let out = mink_driver::check_source_with_status(
            &self.file.display().to_string(),
            &source,
            &mut ctx.reporter,
        );
        if out.has_errors() {
            ctx.print_diagnostics(&out);
            return ExitCode::FAILURE;
        }
        ctx.reporter
            .finished(out.package_name(), ctx.started.elapsed());
        ExitCode::SUCCESS
    }
}
