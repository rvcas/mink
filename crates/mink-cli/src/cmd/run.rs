use std::path::PathBuf;
use std::process::ExitCode;

use crate::Context;

/// Compile and immediately execute a Mink source file or package directory.
#[derive(clap::Args, Debug)]
pub struct Args {
    /// Input `.mink` source file or package directory.
    pub file: PathBuf,

    /// Arguments forwarded to the Mink program (`os.Args()`).
    #[arg(last = true)]
    pub args: Vec<String>,
}

impl Args {
    pub fn exec(self, ctx: &mut Context) -> ExitCode {
        let mut out = mink_driver::check_path_with_status(&self.file, &mut ctx.reporter);
        if out.has_errors() {
            ctx.print_diagnostics(&out);
            return ExitCode::FAILURE;
        }

        let pkg = out.package_name().to_owned();
        let mut program_args = Vec::with_capacity(self.args.len() + 1);
        program_args.push(self.file.display().to_string());
        program_args.extend(self.args);

        match out.run_main_with_status(program_args, &mut ctx.reporter) {
            Ok(code) => ExitCode::from((code & 0xff) as u8),
            Err(err) => {
                ctx.reporter.error(&pkg, Some(&err));
                if out.has_errors() {
                    ctx.print_diagnostics(&out);
                }
                ctx.reporter.failed(&pkg, ctx.started.elapsed(), 1);
                ExitCode::FAILURE
            }
        }
    }
}
