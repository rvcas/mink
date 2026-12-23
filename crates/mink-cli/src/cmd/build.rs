use std::env;
use std::path::PathBuf;
use std::process::ExitCode;

use crate::Context;

/// Compile and link a Mink source file into a native executable.
#[derive(clap::Args, Debug)]
pub struct Args {
    /// Input `.mink` source file.
    pub file: PathBuf,

    /// Output binary path (defaults to the input filename without extension).
    #[arg(short, long)]
    pub output: Option<PathBuf>,
}

impl Args {
    pub fn exec(self, ctx: &mut Context) -> ExitCode {
        let Some(source) = ctx.read_source(&self.file) else {
            return ExitCode::FAILURE;
        };
        let output_path = self.output.unwrap_or_else(|| self.file.with_extension(""));

        let mut out = mink_driver::check_source_with_status(
            &self.file.display().to_string(),
            &source,
            &mut ctx.reporter,
        );
        if out.has_errors() {
            ctx.print_diagnostics(&out);
            return ExitCode::FAILURE;
        }

        let Some(obj_bytes) = out.compile_to_object_with_status(&mut ctx.reporter) else {
            ctx.reporter.failed(
                out.package_name(),
                ctx.started.elapsed(),
                out.error_count(),
            );
            ctx.print_diagnostics(&out);
            return ExitCode::FAILURE;
        };

        let pkg = out.package_name().to_owned();
        ctx.reporter
            .linking(&pkg, &output_path.display().to_string());
        let rt_lib = locate_runtime_lib();
        if let Err(err) = mink_codegen::link_executable(&obj_bytes, &output_path, &rt_lib) {
            ctx.reporter.error(&pkg, Some(&err));
            ctx.reporter.failed(&pkg, ctx.started.elapsed(), 1);
            return ExitCode::FAILURE;
        }

        ctx.reporter.finished(&pkg, ctx.started.elapsed());
        ExitCode::SUCCESS
    }
}

fn locate_runtime_lib() -> PathBuf {
    if let Ok(exe) = env::current_exe()
        && let Some(dir) = exe.parent()
    {
        let candidate = dir.join("libmink_rt.a");
        if candidate.exists() {
            return candidate;
        }
    }
    PathBuf::from("target/debug/libmink_rt.a")
}
