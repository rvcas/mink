use std::io::Write;
use std::process::ExitCode;

use crate::Context;

/// Start the Mink Language Server (`mink-lsp`) over stdio.
#[derive(clap::Args, Debug)]
pub struct Args {}

impl Args {
    pub fn exec<W: Write>(self, ctx: &mut Context<W>) -> ExitCode {
        match mink_lsp::run_stdio() {
            Ok(()) => ExitCode::SUCCESS,
            Err(err) => {
                ctx.reporter.error("lsp", Some(&err.to_string()));
                ExitCode::FAILURE
            }
        }
    }
}
