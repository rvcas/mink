use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use clap::Parser;
use mink_cli::{Cli, Command, Context, EmitKind, OptLevelArg, resolve_opt_level};
use mink_driver::OptLevel;
use mink_status::Verbosity;
use object::{Architecture, BinaryFormat, Object};

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);
static RUN_ARGS_LOCK: Mutex<()> = Mutex::new(());

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(label: &str) -> Self {
        let id = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "mink_cli_m3d_{}_{}_{}",
            std::process::id(),
            label,
            id
        ));
        fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn run_cli(args: &[&str], verbosity: Verbosity) -> (ExitCode, String, String) {
    let cli = Cli::try_parse_from(args)
        .unwrap_or_else(|e| panic!("failed to parse CLI args {args:?}: {e}"));
    let mut ctx = Context::captured(verbosity);
    let code = cli.exec_with_context(&mut ctx);
    let diags = ctx.captured_diagnostics().to_owned();
    let status = ctx.into_status_string();
    (code, status, diags)
}

#[test]
fn cli_flags_parse_defaults_and_conflicts() {
    // Defaults on `build`
    let cli = Cli::try_parse_from(["mink", "build", "app.mink"]).unwrap();
    let Command::Build(args) = cli.command else {
        panic!("expected build command");
    };
    assert_eq!(args.file, PathBuf::from("app.mink"));
    assert!(!args.release);
    assert_eq!(args.opt_level, None);
    assert_eq!(args.target, None);
    assert!(!args.debug_info);
    assert!(!args.no_debug_info);
    assert_eq!(args.emit, EmitKind::Exe);
    assert!(args.link_libs.is_empty());
    assert!(args.link_search_dirs.is_empty());
    assert!(!args.no_cache);
    assert_eq!(args.cache_dir, None);
    assert_eq!(
        resolve_opt_level(args.release, args.opt_level),
        OptLevel::O0
    );
    assert!(args.effective_debug_info(OptLevel::O0));
    assert!(args.effective_debug_info(OptLevel::O1));
    assert!(!args.effective_debug_info(OptLevel::O2));
    assert!(!args.effective_debug_info(OptLevel::Os));

    // Full flag set with `--release -g`, repeatable `-l`/`-L`, `--cache-dir`, `--target`, `--emit`
    let cli = Cli::try_parse_from([
        "mink",
        "build",
        "app.mink",
        "--release",
        "-g",
        "--target",
        "aarch64-unknown-linux-gnu",
        "--emit",
        "obj",
        "-l",
        "m",
        "-l",
        "z",
        "-L",
        "/opt/a",
        "-L",
        "/opt/b",
        "--cache-dir",
        "/tmp/custom-cache",
        "-o",
        "out.o",
    ])
    .unwrap();
    let Command::Build(args) = cli.command else {
        panic!("expected build command");
    };
    let opt = resolve_opt_level(args.release, args.opt_level);
    assert_eq!(opt, OptLevel::O2);
    assert!(args.effective_debug_info(opt)); // `-g` overrides `--release`
    assert_eq!(args.target.as_deref(), Some("aarch64-unknown-linux-gnu"));
    assert_eq!(args.emit, EmitKind::Obj);
    assert_eq!(args.link_libs, vec!["m", "z"]);
    assert_eq!(
        args.link_search_dirs,
        vec![PathBuf::from("/opt/a"), PathBuf::from("/opt/b")]
    );
    assert_eq!(args.cache_dir, Some(PathBuf::from("/tmp/custom-cache")));
    assert_eq!(args.output, Some(PathBuf::from("out.o")));

    // `-O 0/1/2/s` + `--no-debug-info` + `--no-cache`
    for (flag, arg_enum, level) in [
        ("0", OptLevelArg::O0, OptLevel::O0),
        ("1", OptLevelArg::O1, OptLevel::O1),
        ("2", OptLevelArg::O2, OptLevel::O2),
        ("s", OptLevelArg::Os, OptLevel::Os),
    ] {
        let cli = Cli::try_parse_from([
            "mink",
            "build",
            "app.mink",
            "-O",
            flag,
            "--no-debug-info",
            "--no-cache",
        ])
        .unwrap();
        let Command::Build(args) = cli.command else {
            panic!("expected build command");
        };
        assert_eq!(args.opt_level, Some(arg_enum));
        assert_eq!(resolve_opt_level(args.release, args.opt_level), level);
        assert!(!args.effective_debug_info(level));
        assert!(args.no_cache);
    }

    // `run` flags + forwarded args
    let cli = Cli::try_parse_from([
        "mink", "run", "-O", "s", "-l", "m", "-L", "/usr/lib", "app.mink", "--", "hello", "world",
    ])
    .unwrap();
    let Command::Run(rargs) = cli.command else {
        panic!("expected run command");
    };
    assert_eq!(
        resolve_opt_level(rargs.release, rargs.opt_level),
        OptLevel::Os
    );
    assert_eq!(rargs.link_libs, vec!["m"]);
    assert_eq!(rargs.link_search_dirs, vec![PathBuf::from("/usr/lib")]);
    assert_eq!(rargs.args, vec!["hello", "world"]);

    // Mutual conflict rejections
    for conflicting in [
        vec!["mink", "build", "a.mink", "--release", "-O", "2"],
        vec!["mink", "build", "a.mink", "-g", "--no-debug-info"],
        vec![
            "mink",
            "build",
            "a.mink",
            "--no-cache",
            "--cache-dir",
            "/tmp/c",
        ],
        vec!["mink", "run", "a.mink", "--release", "-O", "1"],
    ] {
        assert!(
            Cli::try_parse_from(&conflicting).is_err(),
            "expected conflict for {conflicting:?}"
        );
    }
}

#[test]
fn cli_build_emit_mir_clif_and_cross_obj_in_process() {
    let dir = TempDir::new("emit_artifacts");
    let src_path = dir.path().join("sample.mink");
    fs::write(
        &src_path,
        r#"
package main

fn Double(x int) int {
    return x + x
}

fn main() int {
    dead := 999 * 777
    a := Double(21)
    if true && (10 > 3) {
        return a
    }
    return 0
}
"#,
    )
    .unwrap();
    let src_str = src_path.to_str().unwrap();

    // --emit mir at -O 0 vs -O 2
    let mir0_path = dir.path().join("out_o0.mir");
    let mir2_path = dir.path().join("out_o2.mir");
    let (c0, _, d0) = run_cli(
        &[
            "mink",
            "build",
            src_str,
            "--emit",
            "mir",
            "-O",
            "0",
            "-o",
            mir0_path.to_str().unwrap(),
        ],
        Verbosity::Normal,
    );
    assert_eq!(c0, ExitCode::SUCCESS, "diags: {d0}");
    let (c2, _, d2) = run_cli(
        &[
            "mink",
            "build",
            src_str,
            "--emit",
            "mir",
            "-O",
            "2",
            "-o",
            mir2_path.to_str().unwrap(),
        ],
        Verbosity::Normal,
    );
    assert_eq!(c2, ExitCode::SUCCESS, "diags: {d2}");
    let mir0 = fs::read_to_string(&mir0_path).unwrap();
    let mir2 = fs::read_to_string(&mir2_path).unwrap();
    assert_ne!(mir0, mir2, "O0 and O2 MIR must differ");
    assert!(
        mir0.contains("call Double"),
        "O0 MIR should preserve call to Double:\n{mir0}"
    );
    assert!(
        !mir2.contains("call Double"),
        "O2 MIR should inline Double:\n{mir2}"
    );

    // --emit clif at -O 0 vs --release
    let clif0_path = dir.path().join("out_o0.clif");
    let clif2_path = dir.path().join("out_rel.clif");
    let (c0, _, d0) = run_cli(
        &[
            "mink",
            "build",
            src_str,
            "--emit",
            "clif",
            "-O",
            "0",
            "-o",
            clif0_path.to_str().unwrap(),
        ],
        Verbosity::Normal,
    );
    assert_eq!(c0, ExitCode::SUCCESS, "diags: {d0}");
    let (c2, _, d2) = run_cli(
        &[
            "mink",
            "build",
            src_str,
            "--emit",
            "clif",
            "--release",
            "-o",
            clif2_path.to_str().unwrap(),
        ],
        Verbosity::Normal,
    );
    assert_eq!(c2, ExitCode::SUCCESS, "diags: {d2}");
    let clif0 = fs::read_to_string(&clif0_path).unwrap();
    let clif2 = fs::read_to_string(&clif2_path).unwrap();
    assert_ne!(clif0, clif2, "O0 and --release CLIF must differ");
    assert!(clif0.contains("; fn main"));
    assert!(clif2.contains("; fn main"));

    // --emit obj omitting `-o` -> creates `sample.o` (host ELF)
    let (code, _, diags) = run_cli(
        &["mink", "build", src_str, "--emit", "obj"],
        Verbosity::Normal,
    );
    assert_eq!(code, ExitCode::SUCCESS, "diags: {diags}");
    let default_obj = dir.path().join("sample.o");
    let host_bytes = fs::read(&default_obj).expect("sample.o written");
    let host_obj = object::File::parse(host_bytes.as_slice()).expect("valid host object");
    assert!(host_obj.section_by_name(".debug_info").is_some());

    // --emit obj --target aarch64-unknown-linux-gnu --release -g (zero cross-linker needed!)
    let arm_path = dir.path().join("arm64.o");
    let (code, _, diags) = run_cli(
        &[
            "mink",
            "build",
            src_str,
            "--emit",
            "obj",
            "--target",
            "aarch64-unknown-linux-gnu",
            "--release",
            "-g",
            "-o",
            arm_path.to_str().unwrap(),
        ],
        Verbosity::Normal,
    );
    assert_eq!(code, ExitCode::SUCCESS, "diags: {diags}");
    let arm_bytes = fs::read(&arm_path).unwrap();
    let arm_obj = object::File::parse(arm_bytes.as_slice()).unwrap();
    assert_eq!(arm_obj.format(), BinaryFormat::Elf);
    assert_eq!(arm_obj.architecture(), Architecture::Aarch64);
    assert!(
        arm_obj.section_by_name(".debug_info").is_some(),
        "-g overrides --release"
    );
    assert!(arm_obj.section_by_name(".eh_frame").is_some());

    // --emit obj --target aarch64-apple-darwin --release (no debug info, Mach-O)
    let mac_path = dir.path().join("mac_arm64.o");
    let (code, _, diags) = run_cli(
        &[
            "mink",
            "build",
            src_str,
            "--emit",
            "obj",
            "--target",
            "aarch64-apple-darwin",
            "--release",
            "-o",
            mac_path.to_str().unwrap(),
        ],
        Verbosity::Normal,
    );
    assert_eq!(code, ExitCode::SUCCESS, "diags: {diags}");
    let mac_bytes = fs::read(&mac_path).unwrap();
    let mac_obj = object::File::parse(mac_bytes.as_slice()).unwrap();
    assert_eq!(mac_obj.format(), BinaryFormat::MachO);
    assert_eq!(mac_obj.architecture(), Architecture::Aarch64);
    assert!(mac_obj.section_by_name("__debug_info").is_none());

    // --emit obj --target x86_64-pc-windows-msvc --release omitting `-o` -> creates `sample.obj` (COFF)
    let (code, _, diags) = run_cli(
        &[
            "mink",
            "build",
            src_str,
            "--emit",
            "obj",
            "--target",
            "x86_64-pc-windows-msvc",
            "--release",
        ],
        Verbosity::Normal,
    );
    assert_eq!(code, ExitCode::SUCCESS, "diags: {diags}");
    let win_default_obj = dir.path().join("sample.obj");
    let win_bytes = fs::read(&win_default_obj).expect("sample.obj written");
    let win_obj = object::File::parse(win_bytes.as_slice()).unwrap();
    assert_eq!(win_obj.format(), BinaryFormat::Coff);
    assert_eq!(win_obj.architecture(), Architecture::X86_64);
    assert!(win_obj.section_by_name(".debug_info").is_none());
}

#[test]
fn cli_build_emit_exe_cached_and_no_cache_in_process() {
    let dir = TempDir::new("build_exe_cached");
    let proj_dir = dir.path().join("proj");
    let util_dir = proj_dir.join("util");
    fs::create_dir_all(&util_dir).unwrap();
    fs::write(
        util_dir.join("util.mink"),
        r#"
package util

#[link(name = "m")]
extern "C" fn sqrt(x f64) f64

fn Hypot(x f64) int {
    return int(sqrt(x))
}
"#,
    )
    .unwrap();
    fs::write(
        proj_dir.join("main.mink"),
        r#"
package main

import "util"

fn main() int {
    return util.Hypot(16.0)
}
"#,
    )
    .unwrap();

    let cache_dir = dir.path().join("my-cache");
    let exe_path = dir.path().join("app_cached");
    let proj_str = proj_dir.to_str().unwrap();
    let cache_str = cache_dir.to_str().unwrap();
    let exe_str = exe_path.to_str().unwrap();

    // Cold cached build
    let (c1, status1, d1) = run_cli(
        &[
            "mink",
            "-v",
            "build",
            proj_str,
            "-o",
            exe_str,
            "--cache-dir",
            cache_str,
            "-l",
            "m",
        ],
        Verbosity::Verbose,
    );
    assert_eq!(c1, ExitCode::SUCCESS, "cold build failed:\n{status1}\n{d1}");
    assert!(
        status1.contains("0 hit(s)"),
        "expected cold misses in:\n{status1}"
    );
    let exe_bytes = fs::read(&exe_path).unwrap();
    assert!(
        exe_bytes.starts_with(b"\x7fELF"),
        "expected ELF binary header"
    );

    // Warm cached build (all CGUs hit!)
    let (c2, status2, d2) = run_cli(
        &[
            "mink",
            "-v",
            "build",
            proj_str,
            "-o",
            exe_str,
            "--cache-dir",
            cache_str,
            "-l",
            "m",
        ],
        Verbosity::Verbose,
    );
    assert_eq!(c2, ExitCode::SUCCESS, "warm build failed:\n{status2}\n{d2}");
    assert!(
        status2.contains("0 miss(es)"),
        "expected warm cache hits in:\n{status2}"
    );

    // Uncached `--no-cache --release` build into separate dir with no cache created
    let nocache_out_dir = dir.path().join("nocache_out");
    fs::create_dir_all(&nocache_out_dir).unwrap();
    let exe2_path = nocache_out_dir.join("app_rel");
    let (c3, status3, d3) = run_cli(
        &[
            "mink",
            "build",
            proj_str,
            "-o",
            exe2_path.to_str().unwrap(),
            "--no-cache",
            "--release",
        ],
        Verbosity::Normal,
    );
    assert_eq!(
        c3,
        ExitCode::SUCCESS,
        "nocache build failed:\n{status3}\n{d3}"
    );
    assert!(fs::read(&exe2_path).unwrap().starts_with(b"\x7fELF"));
    assert!(!nocache_out_dir.join(".mink-cache").exists());
}

#[test]
fn cli_build_invalid_and_unsupported_target_diagnostics() {
    let dir = TempDir::new("bad_targets");
    let src_path = dir.path().join("ok.mink");
    fs::write(&src_path, "package main\nfn main() int { return 0 }\n").unwrap();
    let src_str = src_path.to_str().unwrap();

    let (c1, _, d1) = run_cli(
        &[
            "mink",
            "build",
            src_str,
            "--target",
            "bogus-triple",
            "--emit",
            "obj",
        ],
        Verbosity::Normal,
    );
    assert_eq!(c1, ExitCode::FAILURE);
    assert!(d1.contains("E0317"), "expected E0317 in:\n{d1}");

    for unsupported in [
        "wasm32-unknown-unknown",
        "aarch64-pc-windows-msvc",
        "s390x-ibm-zos",
    ] {
        let (c, _, d) = run_cli(
            &[
                "mink",
                "build",
                src_str,
                "--target",
                unsupported,
                "--emit",
                "obj",
            ],
            Verbosity::Normal,
        );
        assert_eq!(c, ExitCode::FAILURE, "expected failure for {unsupported}");
        assert!(
            d.contains("E0318"),
            "expected E0318 for {unsupported} in:\n{d}"
        );
    }
}

#[test]
fn cli_run_opt_levels_and_program_args_in_process() {
    let _guard = RUN_ARGS_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dir = TempDir::new("run_opt_args");
    let src_path = dir.path().join("runner.mink");
    fs::write(
        &src_path,
        r#"
package main

import "std/os"

fn Helper(n int) int {
    return n * 3 + 1
}

fn main() int {
    args := os.Args()
    return Helper(len(args))
}
"#,
    )
    .unwrap();
    let src_str = src_path.to_str().unwrap();

    // Without extra args: args = [src_str] -> len == 1 -> Helper(1) == 4
    for extra_flags in [
        vec!["mink", "run", src_str],
        vec!["mink", "run", "-O", "1", src_str],
        vec!["mink", "run", "--release", src_str],
        vec!["mink", "run", "-O", "s", src_str],
    ] {
        let (code, status, diags) = run_cli(&extra_flags, Verbosity::Normal);
        assert_eq!(
            code,
            ExitCode::from(4),
            "flags {extra_flags:?}: {status}\n{diags}"
        );
    }

    // With 2 extra args: args = [src_str, "alpha", "beta"] -> len == 3 -> Helper(3) == 10
    let (code, status, diags) = run_cli(
        &["mink", "run", "--release", src_str, "--", "alpha", "beta"],
        Verbosity::Normal,
    );
    assert_eq!(code, ExitCode::from(10), "{status}\n{diags}");
}

#[test]
fn cli_build_no_cache_preserves_sibling_and_target_dot_o_files() {
    let dir = TempDir::new("no_cache_tmp_obj_safety");
    let simple_src = "package main\nfn main() int { return 0 }\n";

    let assert_no_link_tmps = |root: &Path| {
        for entry in fs::read_dir(root).expect("read temp dir") {
            let name = entry.unwrap().file_name().to_string_lossy().into_owned();
            assert!(
                !name.contains(".mink_link_tmp_"),
                "unexpected leftover temp object file `{name}` in {}",
                root.display()
            );
        }
    };

    // 1. `foo.bar.mink --emit exe --no-cache` MUST preserve unrelated sibling `foo.o`.
    let d1 = dir.path().join("dotted");
    fs::create_dir_all(&d1).unwrap();
    let foo_bar_src = d1.join("foo.bar.mink");
    let sibling_foo_o = d1.join("foo.o");
    fs::write(&foo_bar_src, simple_src).unwrap();
    fs::write(&sibling_foo_o, b"KEEP_FOO_O_SENTINEL").unwrap();
    let (c1, s1, diag1) = run_cli(
        &[
            "mink",
            "build",
            foo_bar_src.to_str().unwrap(),
            "--emit",
            "exe",
            "--no-cache",
        ],
        Verbosity::Normal,
    );
    assert_eq!(
        c1,
        ExitCode::SUCCESS,
        "foo.bar build failed:\n{s1}\n{diag1}"
    );
    assert_eq!(
        fs::read(&sibling_foo_o).expect("sibling foo.o must still exist"),
        b"KEEP_FOO_O_SENTINEL"
    );
    assert!(
        fs::read(d1.join("foo.bar"))
            .expect("foo.bar exe created")
            .starts_with(b"\x7fELF")
    );
    assert_no_link_tmps(&d1);

    // 2. `hello.mink --emit obj` followed by `hello.mink --emit exe --no-cache` preserves `hello.o`.
    let d2 = dir.path().join("obj_then_exe");
    fs::create_dir_all(&d2).unwrap();
    let hello_src = d2.join("hello.mink");
    fs::write(&hello_src, simple_src).unwrap();
    let (c2a, s2a, diag2a) = run_cli(
        &[
            "mink",
            "build",
            hello_src.to_str().unwrap(),
            "--emit",
            "obj",
        ],
        Verbosity::Normal,
    );
    assert_eq!(c2a, ExitCode::SUCCESS, "emit obj failed:\n{s2a}\n{diag2a}");
    let hello_o = d2.join("hello.o");
    let orig_hello_o = fs::read(&hello_o).expect("hello.o written");
    let (c2b, s2b, diag2b) = run_cli(
        &[
            "mink",
            "build",
            hello_src.to_str().unwrap(),
            "--emit",
            "exe",
            "--no-cache",
        ],
        Verbosity::Normal,
    );
    assert_eq!(
        c2b,
        ExitCode::SUCCESS,
        "emit exe --no-cache failed:\n{s2b}\n{diag2b}"
    );
    assert_eq!(
        fs::read(&hello_o).expect("hello.o must remain intact"),
        orig_hello_o
    );
    assert!(
        fs::read(d2.join("hello"))
            .expect("hello exe created")
            .starts_with(b"\x7fELF")
    );
    assert_no_link_tmps(&d2);

    // 3. `app.o.mink --emit exe --no-cache` and `-o explicit.o --no-cache` succeed cleanly.
    let d3 = dir.path().join("dot_o_output");
    fs::create_dir_all(&d3).unwrap();
    let app_o_src = d3.join("app.o.mink");
    fs::write(&app_o_src, simple_src).unwrap();
    let (c3a, s3a, diag3a) = run_cli(
        &[
            "mink",
            "build",
            app_o_src.to_str().unwrap(),
            "--emit",
            "exe",
            "--no-cache",
        ],
        Verbosity::Normal,
    );
    assert_eq!(
        c3a,
        ExitCode::SUCCESS,
        "app.o.mink build failed:\n{s3a}\n{diag3a}"
    );
    let app_o_exe = fs::read(d3.join("app.o")).expect("app.o exe written");
    assert!(app_o_exe.starts_with(b"\x7fELF"));
    assert!(object::File::parse(app_o_exe.as_slice()).is_ok());

    let explicit_o = d3.join("explicit.o");
    let (c3b, s3b, diag3b) = run_cli(
        &[
            "mink",
            "build",
            app_o_src.to_str().unwrap(),
            "--emit",
            "exe",
            "--no-cache",
            "-o",
            explicit_o.to_str().unwrap(),
        ],
        Verbosity::Normal,
    );
    assert_eq!(
        c3b,
        ExitCode::SUCCESS,
        "-o explicit.o build failed:\n{s3b}\n{diag3b}"
    );
    let explicit_bytes = fs::read(&explicit_o).expect("explicit.o exe written");
    assert!(explicit_bytes.starts_with(b"\x7fELF"));
    assert_no_link_tmps(&d3);
}

#[test]
fn cli_build_cross_target_missing_rt_hint_includes_target_flag() {
    if std::env::var_os("MINK_RT_LIB").is_some() {
        return;
    }
    let dir = TempDir::new("cross_missing_rt_hint");
    let src_path = dir.path().join("ok.mink");
    fs::write(&src_path, "package main\nfn main() int { return 0 }\n").unwrap();
    let src_str = src_path.to_str().unwrap();
    let cache_dir = dir.path().join("cache");
    let out_cached = dir.path().join("cross_cached");
    let out_nocache = dir.path().join("cross_nocache");

    let target = "aarch64-apple-darwin";
    let expected_hint = format!("cargo build -p mink-rt --target {target}");

    let (c1, s1, _) = run_cli(
        &[
            "mink",
            "build",
            src_str,
            "--emit",
            "exe",
            "--target",
            target,
            "--cache-dir",
            cache_dir.to_str().unwrap(),
            "-o",
            out_cached.to_str().unwrap(),
        ],
        Verbosity::Normal,
    );
    assert_eq!(c1, ExitCode::FAILURE);
    assert!(
        s1.contains(&expected_hint) && s1.contains("MINK_RT_LIB"),
        "expected `{expected_hint}` and `MINK_RT_LIB` in cached cross hint:\n{s1}"
    );

    let (c2, s2, _) = run_cli(
        &[
            "mink",
            "build",
            src_str,
            "--emit",
            "exe",
            "--target",
            target,
            "--no-cache",
            "-o",
            out_nocache.to_str().unwrap(),
        ],
        Verbosity::Normal,
    );
    assert_eq!(c2, ExitCode::FAILURE);
    assert!(
        s2.contains(&expected_hint) && s2.contains("MINK_RT_LIB"),
        "expected `{expected_hint}` and `MINK_RT_LIB` in --no-cache cross hint:\n{s2}"
    );
}
