use std::io::Write;
use std::path::PathBuf;
use std::process::ExitCode;

use mink_status::StatusKind;
use mink_test::{TestOptions, TestOutcome};

use crate::{Context, OptLevelArg, resolve_opt_level};

/// Discover and run `*_test.mink` tests in a file, package directory, or project.
#[derive(clap::Args, Debug)]
pub struct Args {
    /// Target `*_test.mink` file or directory to test (defaults to `.`).
    #[arg(default_value = ".")]
    pub path: PathBuf,

    /// Only run tests whose name contains this substring.
    #[arg(short = 'f', long = "filter", value_name = "PATTERN")]
    pub filter: Option<String>,

    /// Print captured stdout/logs even for passing tests.
    #[arg(long)]
    pub nocapture: bool,

    /// Run tests with release optimizations (`-O 2`).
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
}

impl Args {
    pub fn exec<W: Write>(self, ctx: &mut Context<W>) -> ExitCode {
        let opt_level = resolve_opt_level(self.release, self.opt_level);
        let opts = TestOptions {
            filter: self.filter,
            opt_level,
            nocapture: self.nocapture,
            link_libs: self.link_libs,
            link_search_dirs: self.link_search_dirs,
        };

        let report = match mink_test::run_tests(&self.path, &opts, &mut ctx.reporter) {
            Ok(r) => r,
            Err(err) => {
                ctx.reporter
                    .error(&self.path.display().to_string(), Some(&err.to_string()));
                return ExitCode::FAILURE;
            }
        };

        for pkg in &report.packages {
            if let Some((sources, diags)) = &pkg.compile_error {
                ctx.print_diagnostic_bag(diags, sources);
            }
            if let Some(err) = &pkg.runtime_error {
                ctx.reporter.error(&pkg.package_name, Some(err));
            }
            for case in &pkg.cases {
                let show_output = !case.output.is_empty()
                    && (opts.nocapture || case.outcome == TestOutcome::Failed);
                if show_output {
                    for line in case.output.lines() {
                        ctx.reporter
                            .status(StatusKind::Detail, &case.name, line, None);
                    }
                }
            }
        }

        let passed = report.total_passed();
        let failed = report.total_failed();
        let skipped = report.total_skipped();
        let compile_errs = report.total_compile_errors();
        let summary = format!("{passed} passed, {failed} failed, {skipped} skipped");

        if report.is_ok() {
            ctx.reporter.finished(&summary, ctx.started.elapsed());
            ExitCode::SUCCESS
        } else {
            ctx.reporter
                .failed(&summary, ctx.started.elapsed(), failed + compile_errs);
            ExitCode::FAILURE
        }
    }
}
