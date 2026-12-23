use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process;

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("check") => {
            let path = require_path(&args, 1);
            let source = read_source(&path);
            let out = mink_driver::check_source(&path.display().to_string(), &source);
            if out.has_errors() {
                eprint!("{}", out.render_diagnostics_fancy());
                process::exit(1);
            }
        }
        Some("build") => {
            let path = require_path(&args, 1);
            let output_path = args
                .get(2)
                .map(PathBuf::from)
                .unwrap_or_else(|| path.with_extension(""));
            let source = read_source(&path);
            let mut out = mink_driver::check_source(&path.display().to_string(), &source);
            if out.has_errors() {
                eprint!("{}", out.render_diagnostics_fancy());
                process::exit(1);
            }
            let Some(obj_bytes) = out.compile_to_object() else {
                eprint!("{}", out.render_diagnostics_fancy());
                process::exit(1);
            };
            let rt_lib = locate_runtime_lib();
            if let Err(err) = mink_codegen::link_executable(&obj_bytes, &output_path, &rt_lib) {
                eprintln!("mink link error: {err}");
                process::exit(1);
            }
        }
        _ => {
            eprintln!("usage: mink <check|build> <file.mink> [output]");
            process::exit(2);
        }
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

fn read_source(path: &Path) -> String {
    fs::read_to_string(path).unwrap_or_else(|e| {
        eprintln!("error: failed to read `{}`: {e}", path.display());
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
