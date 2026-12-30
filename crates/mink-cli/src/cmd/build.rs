use std::ffi::OsString;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use mink_codegen::Triple;
use mink_diagnostics::DiagnosticBag;
use mink_driver::{CodegenOptions, OptLevel};
use mink_span::SourceMap;
use mink_status::StatusKind;

use crate::{Context, EmitKind, OptLevelArg, resolve_opt_level};

/// Compile and link a Mink source file or package directory into a native executable or artifact.
#[derive(clap::Args, Debug)]
pub struct Args {
    /// Input `.mink` source file, package directory, or project root (defaults to `.`).
    #[arg(default_value = ".")]
    pub file: PathBuf,

    /// Output path (defaults based on input name, `--emit`, and `--target`).
    #[arg(short, long)]
    pub output: Option<PathBuf>,

    /// Enable release optimizations (`-O 2`; disables debug info unless `-g` is passed).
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

    /// Target triple for cross-compilation (e.g. `aarch64-unknown-linux-gnu`).
    #[arg(long, value_name = "TRIPLE")]
    pub target: Option<String>,

    /// Emit DWARF debug info and panic stack trace metadata.
    #[arg(short = 'g', long = "debug-info", conflicts_with = "no_debug_info")]
    pub debug_info: bool,

    /// Omit DWARF debug info and panic stack trace metadata.
    #[arg(long = "no-debug-info", conflicts_with = "debug_info")]
    pub no_debug_info: bool,

    /// Artifact kind to emit (`exe`, `obj`, `clif`, or `mir`).
    #[arg(long, value_enum, default_value_t = EmitKind::Exe)]
    pub emit: EmitKind,

    /// Native library to link (`-l <lib>`, repeatable; merged with `#[link(name = "...")]`).
    #[arg(short = 'l', long = "link-lib", value_name = "LIB")]
    pub link_libs: Vec<String>,

    /// Native library search directory (`-L <dir>`, repeatable).
    #[arg(short = 'L', long = "link-search", value_name = "DIR")]
    pub link_search_dirs: Vec<PathBuf>,

    /// Disable incremental per-package `.o` object caching.
    #[arg(long = "no-cache", conflicts_with = "cache_dir")]
    pub no_cache: bool,

    /// Override directory for incremental per-package `.o` object cache.
    #[arg(long = "cache-dir", value_name = "DIR", conflicts_with = "no_cache")]
    pub cache_dir: Option<PathBuf>,
}

fn append_suffix(base: PathBuf, suffix: &str) -> PathBuf {
    let mut os: OsString = base.into_os_string();
    os.push(suffix);
    PathBuf::from(os)
}

fn default_output_path(file: &Path, pkg: &str, emit: EmitKind, target: &Triple) -> PathBuf {
    let base = if file.is_dir() {
        file.join(pkg)
    } else {
        file.with_extension("")
    };
    let suffix = match emit {
        EmitKind::Exe => mink_codegen::options::default_exe_extension(target),
        EmitKind::Obj => mink_codegen::options::default_obj_extension(target),
        EmitKind::Clif => ".clif",
        EmitKind::Mir => ".mir",
    };
    if suffix.is_empty() {
        base
    } else {
        append_suffix(base, suffix)
    }
}

fn default_cache_dir(output_path: &Path) -> PathBuf {
    output_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."))
        .join(".mink-cache")
}

impl Args {
    /// Resolves effective debug-info flag (`-g` / `--no-debug-info` override opt-level defaults).
    pub fn effective_debug_info(&self, opt_level: OptLevel) -> bool {
        if self.debug_info {
            true
        } else if self.no_debug_info {
            false
        } else {
            opt_level.default_debug_info()
        }
    }

    pub fn exec<W: Write>(self, ctx: &mut Context<W>) -> ExitCode {
        let opt_level = resolve_opt_level(self.release, self.opt_level);
        let debug_info = self.effective_debug_info(opt_level);

        // Validate `--target` up front before parsing/typechecking so invalid triples fail fast.
        let parsed_target = if let Some(ref raw_target) = self.target {
            let mut pre_diags = DiagnosticBag::new();
            let Some(triple) = mink_driver::parse_target_triple(raw_target, &mut pre_diags) else {
                ctx.print_diagnostic_bag(&pre_diags, &SourceMap::new());
                ctx.reporter.failed(
                    &self.file.display().to_string(),
                    ctx.started.elapsed(),
                    pre_diags.len().max(1),
                );
                return ExitCode::FAILURE;
            };
            Some(triple)
        } else {
            None
        };

        let mut out =
            mink_driver::check_path_with_opt_and_status(&self.file, opt_level, &mut ctx.reporter);
        if out.has_errors() {
            ctx.print_diagnostics(&out);
            return ExitCode::FAILURE;
        }

        let pkg = out.package_name().to_owned();
        let effective_triple = parsed_target.clone().unwrap_or_else(Triple::host);
        let output_path = self
            .output
            .unwrap_or_else(|| default_output_path(&self.file, &pkg, self.emit, &effective_triple));

        let cache_dir = if self.emit == EmitKind::Exe && !self.no_cache {
            Some(
                self.cache_dir
                    .unwrap_or_else(|| default_cache_dir(&output_path)),
            )
        } else {
            None
        };

        let opts = CodegenOptions {
            opt_level,
            target: parsed_target,
            debug_info,
            link_libs: self.link_libs,
            link_search_dirs: self.link_search_dirs,
            cache_dir,
        };

        match self.emit {
            EmitKind::Mir => {
                let Some(mir_text) = out.emit_mir_text(opt_level) else {
                    ctx.reporter
                        .failed(&pkg, ctx.started.elapsed(), out.error_count().max(1));
                    ctx.print_diagnostics(&out);
                    return ExitCode::FAILURE;
                };
                let detail = format!("-> {} (mir)", output_path.display());
                ctx.reporter
                    .status(StatusKind::Active, "Emitting", &pkg, Some(&detail));
                if let Err(err) = fs::write(&output_path, mir_text) {
                    ctx.reporter.error(
                        &pkg,
                        Some(&format!(
                            "failed to write `{}`: {err}",
                            output_path.display()
                        )),
                    );
                    ctx.reporter.failed(&pkg, ctx.started.elapsed(), 1);
                    return ExitCode::FAILURE;
                }
                ctx.reporter.finished(&pkg, ctx.started.elapsed());
                ExitCode::SUCCESS
            }
            EmitKind::Clif => {
                let Some(clif_text) = out.emit_clif_with_options(&opts) else {
                    ctx.reporter
                        .failed(&pkg, ctx.started.elapsed(), out.error_count().max(1));
                    ctx.print_diagnostics(&out);
                    return ExitCode::FAILURE;
                };
                let detail = format!("-> {} (clif)", output_path.display());
                ctx.reporter
                    .status(StatusKind::Active, "Emitting", &pkg, Some(&detail));
                if let Err(err) = fs::write(&output_path, clif_text) {
                    ctx.reporter.error(
                        &pkg,
                        Some(&format!(
                            "failed to write `{}`: {err}",
                            output_path.display()
                        )),
                    );
                    ctx.reporter.failed(&pkg, ctx.started.elapsed(), 1);
                    return ExitCode::FAILURE;
                }
                ctx.reporter.finished(&pkg, ctx.started.elapsed());
                ExitCode::SUCCESS
            }
            EmitKind::Obj => {
                let Some(obj_bytes) =
                    out.compile_to_object_with_options_and_status(&opts, &mut ctx.reporter)
                else {
                    ctx.reporter
                        .failed(&pkg, ctx.started.elapsed(), out.error_count().max(1));
                    ctx.print_diagnostics(&out);
                    return ExitCode::FAILURE;
                };
                let detail = format!("-> {} (obj)", output_path.display());
                ctx.reporter
                    .status(StatusKind::Active, "Emitting", &pkg, Some(&detail));
                if let Err(err) = fs::write(&output_path, &obj_bytes) {
                    ctx.reporter.error(
                        &pkg,
                        Some(&format!(
                            "failed to write `{}`: {err}",
                            output_path.display()
                        )),
                    );
                    ctx.reporter.failed(&pkg, ctx.started.elapsed(), 1);
                    return ExitCode::FAILURE;
                }
                ctx.reporter.finished(&pkg, ctx.started.elapsed());
                ExitCode::SUCCESS
            }
            EmitKind::Exe => {
                let link_opts = out.link_options_with_codegen(&opts);
                let target_ref = opts.target.as_ref();

                if opts.cache_dir.is_some() {
                    let Some(stats) =
                        out.compile_cached_objects_with_status(&opts, &mut ctx.reporter)
                    else {
                        ctx.reporter
                            .failed(&pkg, ctx.started.elapsed(), out.error_count().max(1));
                        ctx.print_diagnostics(&out);
                        return ExitCode::FAILURE;
                    };

                    ctx.reporter
                        .linking(&pkg, &output_path.display().to_string());
                    let Some(rt_lib) = mink_codegen::find_runtime_staticlib_for_target(target_ref)
                    else {
                        let msg = missing_rt_staticlib_msg(&effective_triple, target_ref);
                        ctx.reporter.error(&pkg, Some(&msg));
                        ctx.reporter.failed(&pkg, ctx.started.elapsed(), 1);
                        return ExitCode::FAILURE;
                    };

                    if let Err(err) = mink_codegen::link_objects_for_target(
                        &stats.object_paths,
                        &output_path,
                        &rt_lib,
                        &link_opts,
                        target_ref,
                    ) {
                        ctx.reporter.error(&pkg, Some(&err));
                        ctx.reporter.failed(&pkg, ctx.started.elapsed(), 1);
                        return ExitCode::FAILURE;
                    }
                } else {
                    let Some(obj_bytes) =
                        out.compile_to_object_with_options_and_status(&opts, &mut ctx.reporter)
                    else {
                        ctx.reporter
                            .failed(&pkg, ctx.started.elapsed(), out.error_count().max(1));
                        ctx.print_diagnostics(&out);
                        return ExitCode::FAILURE;
                    };

                    ctx.reporter
                        .linking(&pkg, &output_path.display().to_string());
                    let Some(rt_lib) = mink_codegen::find_runtime_staticlib_for_target(target_ref)
                    else {
                        let msg = missing_rt_staticlib_msg(&effective_triple, target_ref);
                        ctx.reporter.error(&pkg, Some(&msg));
                        ctx.reporter.failed(&pkg, ctx.started.elapsed(), 1);
                        return ExitCode::FAILURE;
                    };

                    if let Err(err) = mink_codegen::link_executable_for_target(
                        &obj_bytes,
                        &output_path,
                        &rt_lib,
                        &link_opts,
                        target_ref,
                    ) {
                        ctx.reporter.error(&pkg, Some(&err));
                        ctx.reporter.failed(&pkg, ctx.started.elapsed(), 1);
                        return ExitCode::FAILURE;
                    }
                }

                ctx.reporter.finished(&pkg, ctx.started.elapsed());
                ExitCode::SUCCESS
            }
        }
    }
}

fn missing_rt_staticlib_msg(
    effective_triple: &mink_codegen::Triple,
    target: Option<&mink_codegen::Triple>,
) -> String {
    let is_cross = target.is_some_and(|t| *t != mink_codegen::Triple::host());
    let build_hint = if is_cross {
        format!("cargo build -p mink-rt --target {effective_triple}")
    } else {
        "cargo build -p mink-rt".to_owned()
    };
    format!(
        "could not locate `mink-rt` staticlib for target `{effective_triple}`; build it with `{build_hint}` or set `MINK_RT_LIB`"
    )
}
