use std::io::Write;
use std::path::PathBuf;
use std::process::ExitCode;

use mink_driver::CodegenOptions;

use crate::{Context, OptLevelArg, resolve_opt_level};

/// Compile and immediately execute a Mink source file or package directory.
#[derive(clap::Args, Debug)]
pub struct Args {
    /// Input `.mink` source file, package directory, or project root (defaults to `.`).
    #[arg(default_value = ".")]
    pub file: PathBuf,

    /// Run with release optimizations (`-O 2`).
    #[arg(long, conflicts_with = "opt_level")]
    pub release: bool,

    /// Optimization level (`0`, `1`, `2`, or `s`).
    #[arg(
        short = 'O',
        long = "opt-level",
        value_enum,
        value_name = "LEVEL",
        conflicts_with = "release"
    )]
    pub opt_level: Option<OptLevelArg>,

    /// Native library to load for `extern "C"` JIT execution (`-l <lib>`, repeatable).
    #[arg(short = 'l', long = "link-lib", value_name = "LIB")]
    pub link_libs: Vec<String>,

    /// Native library search directory for JIT execution (`-L <dir>`, repeatable).
    #[arg(short = 'L', long = "link-search", value_name = "DIR")]
    pub link_search_dirs: Vec<PathBuf>,

    /// Arguments forwarded to the Mink program (`os.Args()`).
    #[arg(last = true)]
    pub args: Vec<String>,
}

impl Args {
    pub fn exec<W: Write>(self, ctx: &mut Context<W>) -> ExitCode {
        let opt_level = resolve_opt_level(self.release, self.opt_level);
        let opts = CodegenOptions {
            opt_level,
            target: None,
            debug_info: true,
            link_libs: self.link_libs,
            link_search_dirs: self.link_search_dirs,
            cache_dir: None,
        };

        let mut out =
            mink_driver::check_path_with_opt_and_status(&self.file, opt_level, &mut ctx.reporter);
        if out.has_errors() {
            ctx.print_diagnostics(&out);
            return ExitCode::FAILURE;
        }

        let pkg = out.package_name().to_owned();
        let mut program_args = Vec::with_capacity(self.args.len() + 1);
        program_args.push(self.file.display().to_string());
        program_args.extend(self.args);

        match out.run_main_with_options_and_status(program_args, &opts, &mut ctx.reporter) {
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
