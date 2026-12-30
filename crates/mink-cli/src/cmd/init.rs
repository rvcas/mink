use std::io::Write;
use std::path::PathBuf;
use std::process::ExitCode;

use mink_status::StatusKind;

use crate::Context;

/// Initialize a new Mink project (`mink.toml` and starter `.mink` files).
#[derive(clap::Args, Debug)]
pub struct Args {
    /// Target directory to initialize (defaults to current directory `.`).
    #[arg(default_value = ".")]
    pub path: PathBuf,

    /// Package name (defaults to target directory name).
    #[arg(long, value_name = "NAME")]
    pub name: Option<String>,

    /// Create a library package instead of a `main` executable package.
    #[arg(long)]
    pub lib: bool,
}

impl Args {
    pub fn exec<W: Write>(self, ctx: &mut Context<W>) -> ExitCode {
        let pkg_name = match self.name {
            Some(n) => n,
            None => self
                .path
                .file_name()
                .and_then(|n| n.to_str())
                .filter(|n| !n.is_empty() && *n != ".")
                .map(ToOwned::to_owned)
                .or_else(|| {
                    std::env::current_dir()
                        .ok()
                        .and_then(|d| d.file_name().map(|n| n.to_string_lossy().into_owned()))
                })
                .unwrap_or_else(|| "mink_app".to_owned()),
        };

        let kind = if self.lib { "library" } else { "binary" };
        ctx.reporter.status(
            StatusKind::Active,
            "Creating",
            &pkg_name,
            Some(&format!("{kind} package in {}", self.path.display())),
        );

        match mink_manifest::Project::scaffold(&self.path, &pkg_name, self.lib) {
            Ok(proj) => {
                ctx.reporter.finished(
                    &format!(
                        "{} ({})",
                        proj.manifest.package.name,
                        proj.manifest_path.display()
                    ),
                    ctx.started.elapsed(),
                );
                ExitCode::SUCCESS
            }
            Err(err) => {
                ctx.reporter
                    .error(&self.path.display().to_string(), Some(&err.to_string()));
                ExitCode::FAILURE
            }
        }
    }
}
