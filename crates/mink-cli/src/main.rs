use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process;
use std::time::Instant;

use mink_status::{ColorMode, Reporter, Verbosity};

struct CliOptions {
    verbosity: Verbosity,
    color: ColorMode,
    positional: Vec<String>,
}

fn parse_args() -> CliOptions {
    let mut verbosity = Verbosity::Normal;
    let mut color = ColorMode::Auto;
    let mut positional = Vec::new();
    let mut iter = env::args().skip(1);

    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "-q" | "--quiet" => verbosity = Verbosity::Quiet,
            "-v" | "--verbose" => verbosity = Verbosity::Verbose,
            "--color=always" => color = ColorMode::Always,
            "--color=never" => color = ColorMode::Never,
            "--color=auto" => color = ColorMode::Auto,
            "--color" => match iter.next().as_deref() {
                Some("always") => color = ColorMode::Always,
                Some("never") => color = ColorMode::Never,
                Some("auto") => color = ColorMode::Auto,
                other => {
                    eprintln!(
                        "error: invalid value for `--color`: {}",
                        other.unwrap_or("<missing>")
                    );
                    process::exit(2);
                }
            },
            _ => positional.push(arg),
        }
    }

    CliOptions {
        verbosity,
        color,
        positional,
    }
}

fn main() {
    let opts = parse_args();
    let mut reporter = Reporter::stderr(opts.verbosity, opts.color);
    let started = Instant::now();

    match opts.positional.first().map(String::as_str) {
        Some("check") => {
            let path = require_path(&opts.positional, 1);
            let source = read_source(&path, &mut reporter);
            let out = mink_driver::check_source_with_status(
                &path.display().to_string(),
                &source,
                &mut reporter,
            );
            if out.has_errors() {
                eprint!("{}", render_diagnostics(&out, reporter.is_styled()));
                process::exit(1);
            }
            reporter.finished(out.package_name(), started.elapsed());
        }
        Some("build") => {
            let path = require_path(&opts.positional, 1);
            let output_path = opts
                .positional
                .get(2)
                .map(PathBuf::from)
                .unwrap_or_else(|| path.with_extension(""));
            let source = read_source(&path, &mut reporter);
            let mut out = mink_driver::check_source_with_status(
                &path.display().to_string(),
                &source,
                &mut reporter,
            );
            if out.has_errors() {
                eprint!("{}", render_diagnostics(&out, reporter.is_styled()));
                process::exit(1);
            }
            let Some(obj_bytes) = out.compile_to_object_with_status(&mut reporter) else {
                reporter.failed(out.package_name(), started.elapsed(), out.error_count());
                eprint!("{}", render_diagnostics(&out, reporter.is_styled()));
                process::exit(1);
            };
            let pkg = out.package_name().to_owned();
            reporter.linking(&pkg, &output_path.display().to_string());
            let rt_lib = locate_runtime_lib();
            if let Err(err) = mink_codegen::link_executable(&obj_bytes, &output_path, &rt_lib) {
                reporter.error(&pkg, Some(&err));
                reporter.failed(&pkg, started.elapsed(), 1);
                process::exit(1);
            }
            reporter.finished(&pkg, started.elapsed());
        }
        _ => {
            eprintln!(
                "usage: mink [-q|--quiet] [-v|--verbose] [--color=auto|always|never] <check|build> <file.mink> [output]"
            );
            process::exit(2);
        }
    }
}

fn render_diagnostics(out: &mink_driver::CompileOutput, styled: bool) -> String {
    if styled {
        out.render_diagnostics_fancy()
    } else {
        out.render_diagnostics_plain()
    }
}

fn require_path(args: &[String], idx: usize) -> PathBuf {
    match args.get(idx) {
        Some(p) => PathBuf::from(p),
        None => {
            eprintln!("error: missing input `.mink` file");
            process::exit(2);
        }
    }
}

fn read_source(path: &Path, reporter: &mut Reporter<std::io::Stderr>) -> String {
    fs::read_to_string(path).unwrap_or_else(|e| {
        reporter.error(&path.display().to_string(), Some(&e.to_string()));
        process::exit(1);
    })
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
