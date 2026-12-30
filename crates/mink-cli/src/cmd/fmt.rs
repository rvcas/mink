use std::io::Write;
use std::path::PathBuf;
use std::process::ExitCode;

use mink_fmt::{FormatError, FormatFileOutcome, FormatOptions};
use mink_status::StatusKind;

use crate::Context;

/// Format Mink source files in place (or verify formatting with `--check`).
#[derive(clap::Args, Debug)]
pub struct Args {
    /// Files or directories to format (defaults to current directory `.`).
    pub paths: Vec<PathBuf>,

    /// Check if files are formatted without modifying them; exits non-zero if any differ.
    #[arg(long)]
    pub check: bool,
}

impl Args {
    pub fn exec<W: Write>(self, ctx: &mut Context<W>) -> ExitCode {
        let roots = if self.paths.is_empty() {
            vec![PathBuf::from(".")]
        } else {
            self.paths
        };

        let files = match mink_fmt::collect_format_targets(&roots) {
            Ok(f) => f,
            Err(err) => {
                ctx.reporter.error("fmt", Some(&err.to_string()));
                return ExitCode::FAILURE;
            }
        };

        if files.is_empty() {
            ctx.reporter
                .finished("0 files formatted", ctx.started.elapsed());
            return ExitCode::SUCCESS;
        }

        let opts = FormatOptions::default();
        let mut changed = 0usize;
        let mut errors = 0usize;

        for file in &files {
            let label = file.display().to_string();
            match mink_fmt::format_file(file, self.check, &opts) {
                Ok(FormatFileOutcome::Unchanged) => {}
                Ok(FormatFileOutcome::Changed) => {
                    changed += 1;
                    if self.check {
                        ctx.reporter.status(
                            StatusKind::Warning,
                            "Unfmt",
                            &label,
                            Some("needs formatting"),
                        );
                    } else {
                        ctx.reporter
                            .status(StatusKind::Active, "Formatted", &label, None);
                    }
                }
                Err(FormatError::Syntax {
                    sources,
                    diagnostics,
                }) => {
                    errors += 1;
                    ctx.print_diagnostic_bag(&diagnostics, &sources);
                }
                Err(FormatError::Io { path, source }) => {
                    errors += 1;
                    ctx.reporter
                        .error(&path.display().to_string(), Some(&source.to_string()));
                }
            }
        }

        if errors > 0 {
            ctx.reporter.failed("fmt", ctx.started.elapsed(), errors);
            return ExitCode::FAILURE;
        }
        if self.check && changed > 0 {
            ctx.reporter
                .failed("fmt --check", ctx.started.elapsed(), changed);
            return ExitCode::FAILURE;
        }
        let summary = if self.check {
            format!("{} file(s) formatted cleanly", files.len())
        } else {
            format!("{} file(s) checked, {} reformatted", files.len(), changed)
        };
        ctx.reporter.finished(&summary, ctx.started.elapsed());
        ExitCode::SUCCESS
    }
}
