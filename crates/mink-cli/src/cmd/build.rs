use std::path::PathBuf;
use std::process::ExitCode;

use crate::Context;

/// Compile and link a Mink source file or package directory into a native executable.
#[derive(clap::Args, Debug)]
pub struct Args {
    /// Input `.mink` source file or package directory.
    pub file: PathBuf,

    /// Output binary path (defaults to the input filename or package name).
    #[arg(short, long)]
    pub output: Option<PathBuf>,
}

impl Args {
    pub fn exec(self, ctx: &mut Context) -> ExitCode {
        let mut out = mink_driver::check_path_with_status(&self.file, &mut ctx.reporter);
        if out.has_errors() {
            ctx.print_diagnostics(&out);
            return ExitCode::FAILURE;
        }

        let output_path = self.output.unwrap_or_else(|| {
            if self.file.is_dir() {
                self.file.join(out.package_name())
            } else {
                self.file.with_extension("")
            }
        });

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
        let Some(rt_lib) = mink_codegen::find_runtime_staticlib() else {
            ctx.reporter.error(
                &pkg,
                Some("could not locate `libmink_rt.a`; build it with `cargo build -p mink-rt` or set `MINK_RT_LIB`"),
            );
            ctx.reporter.failed(&pkg, ctx.started.elapsed(), 1);
            return ExitCode::FAILURE;
        };
        if let Err(err) = mink_codegen::link_executable(&obj_bytes, &output_path, &rt_lib) {
            ctx.reporter.error(&pkg, Some(&err));
            ctx.reporter.failed(&pkg, ctx.started.elapsed(), 1);
            return ExitCode::FAILURE;
        }

        ctx.reporter.finished(&pkg, ctx.started.elapsed());
        ExitCode::SUCCESS
    }
}
