//! Slice 14 end-to-end integration tests (in-process, zero binary spawning):
//! - `mink-manifest`: `mink.toml` parsing, project discovery, `src/` entry resolution,
//!   and cross-project `[dependencies]` path resolution via `mink-driver`
//! - `mink-fmt` + `mink fmt [--check]` CLI command
//! - `mink-test` + `mink test [--filter]` CLI command (white-box, `#[test]`, zero-arg,
//!   pass/fail/skip/panic isolation, stdout capture)
//! - `mink init` project scaffolding + immediate check & test

use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::atomic::{AtomicU64, Ordering};

use mink_cli::{Cli, Command, Context, cmd};
use mink_status::Verbosity;
use mink_test::{TestOptions, TestOutcome};

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn fresh_temp_dir(tag: &str) -> PathBuf {
    let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir =
        std::env::temp_dir().join(format!("mink_slice14_{tag}_{}_{}", std::process::id(), seq));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

#[test]
fn manifest_project_resolves_path_dependencies_and_src_entry() {
    let root = fresh_temp_dir("deps");
    let lib_dir = root.join("greeter");
    let app_dir = root.join("myapp");
    fs::create_dir_all(lib_dir.join("src")).unwrap();
    fs::create_dir_all(app_dir.join("src")).unwrap();

    fs::write(
        lib_dir.join("mink.toml"),
        "[package]\nname = \"greeter\"\nversion = \"0.1.0\"\n",
    )
    .unwrap();
    fs::write(
        lib_dir.join("src/greeter.mink"),
        "package greeter\n\nfn Answer() int {\n    return 42\n}\n",
    )
    .unwrap();

    fs::write(
        app_dir.join("mink.toml"),
        "[package]\nname = \"myapp\"\nversion = \"0.1.0\"\n\n[dependencies]\ngreeter = { path = \"../greeter\" }\n",
    )
    .unwrap();
    fs::write(
        app_dir.join("src/main.mink"),
        "package main\n\nimport \"greeter\"\n\nfn Check() int {\n    return greeter.Answer()\n}\n",
    )
    .unwrap();

    // Passing project root (with `.mink` files inside `src/`) compiles and resolves `greeter`.
    let mut out = mink_driver::check_path(&app_dir);
    assert!(
        !out.has_errors(),
        "unexpected errors:\n{}",
        out.diagnostics.render_plain(&out.sources)
    );
    let jit = out.compile_jit().expect("jit compile");
    assert_eq!(jit.call_i64("Check"), 42);

    // Passing `mink.toml` directly also resolves `entry_dir` and compiles cleanly.
    let out_manifest = mink_driver::check_path(&app_dir.join("mink.toml"));
    assert!(!out_manifest.has_errors());

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn test_runner_executes_whitebox_attr_zeroarg_fail_skip_panic_and_filter() {
    let root = fresh_temp_dir("runner");
    fs::write(
        root.join("mink.toml"),
        "[package]\nname = \"calc\"\nversion = \"0.1.0\"\n",
    )
    .unwrap();
    fs::write(
        root.join("calc.mink"),
        "package calc\n\nfn double(x int) int {\n    return x * 2\n}\n\nfn Add(a int, b int) int {\n    return a + b\n}\n",
    )
    .unwrap();
    fs::write(
        root.join("calc_test.mink"),
        r#"package calc

import "std/testing"

fn TestWhiteboxPrivate(t *testing.T) {
    t.AssertEq(double(21), 42)
}

#[test]
fn attr_tagged_check(t *testing.T) {
    t.AssertEq(Add(10, 5), 15)
}

fn TestZeroArg() {
    if Add(2, 2) != 4 {
        panic("math broke")
    }
}

fn TestSkipped(t *testing.T) {
    t.Skip("not enabled")
    t.Error("unreachable")
}

fn TestExpectedFail(t *testing.T) {
    t.Log("about to fail")
    t.AssertEq(Add(1, 1), 3)
}

fn TestRecoveredPanic(t *testing.T) {
    _ = t
    panic("kaboom")
}
"#,
    )
    .unwrap();

    // 1. Run full suite
    let mut noop = mink_status::NullObserver;
    let report = mink_test::run_tests(&root, &TestOptions::default(), &mut noop).unwrap();
    assert_eq!(report.packages.len(), 1);
    let pkg = &report.packages[0];
    assert!(pkg.compile_error.is_none());
    assert_eq!(report.total_passed(), 3);
    assert_eq!(report.total_skipped(), 1);
    assert_eq!(report.total_failed(), 2);
    assert!(!report.is_ok());

    let by_name = |name: &str| {
        pkg.cases
            .iter()
            .find(|c| c.name == name)
            .unwrap_or_else(|| panic!("missing test `{name}`"))
    };
    assert_eq!(by_name("TestWhiteboxPrivate").outcome, TestOutcome::Passed);
    assert_eq!(by_name("attr_tagged_check").outcome, TestOutcome::Passed);
    assert_eq!(by_name("TestZeroArg").outcome, TestOutcome::Passed);
    assert_eq!(by_name("TestSkipped").outcome, TestOutcome::Skipped);
    assert_eq!(by_name("TestExpectedFail").outcome, TestOutcome::Failed);
    assert!(by_name("TestExpectedFail").output.contains("about to fail"));
    assert_eq!(by_name("TestRecoveredPanic").outcome, TestOutcome::Failed);
    assert!(
        by_name("TestRecoveredPanic")
            .output
            .contains("panic: kaboom")
    );

    // 2. Filter to only passing tests -> suite passes!
    let filtered_opts = TestOptions {
        filter: Some("Whitebox".to_owned()),
        ..TestOptions::default()
    };
    let filtered = mink_test::run_tests(&root, &filtered_opts, &mut noop).unwrap();
    assert!(filtered.is_ok());
    assert_eq!(filtered.total_passed(), 1);
    assert_eq!(filtered.total_failed(), 0);

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn cli_init_fmt_check_and_test_end_to_end() {
    let root = fresh_temp_dir("cli_e2e");
    let proj_dir = root.join("hello_mink");

    // 1. `mink init <dir> --lib`
    let mut ctx = Context::captured(Verbosity::Normal);
    let code = Cli {
        quiet: false,
        verbose: false,
        color: mink_cli::ColorChoice::Never,
        command: Command::Init(cmd::init::Args {
            path: proj_dir.clone(),
            name: None,
            lib: true,
        }),
    }
    .exec_with_context(&mut ctx);
    assert_eq!(code, ExitCode::SUCCESS);
    assert!(proj_dir.join("mink.toml").is_file());
    assert!(proj_dir.join("hello_mink.mink").is_file());
    assert!(proj_dir.join("hello_mink_test.mink").is_file());

    // 2. Mess up formatting of generated file -> `mink fmt --check` fails, then `mink fmt` fixes it
    let lib_file = proj_dir.join("hello_mink.mink");
    fs::write(
        &lib_file,
        "package hello_mink\nfn Add(a int,b int) int{\nreturn a+b\n}\n",
    )
    .unwrap();

    let mut ctx_chk = Context::captured(Verbosity::Normal);
    let chk_code = Cli {
        quiet: false,
        verbose: false,
        color: mink_cli::ColorChoice::Never,
        command: Command::Fmt(cmd::fmt::Args {
            paths: vec![proj_dir.clone()],
            check: true,
        }),
    }
    .exec_with_context(&mut ctx_chk);
    assert_eq!(chk_code, ExitCode::FAILURE);

    let mut ctx_fmt = Context::captured(Verbosity::Normal);
    let fmt_code = Cli {
        quiet: false,
        verbose: false,
        color: mink_cli::ColorChoice::Never,
        command: Command::Fmt(cmd::fmt::Args {
            paths: vec![proj_dir.clone()],
            check: false,
        }),
    }
    .exec_with_context(&mut ctx_fmt);
    assert_eq!(fmt_code, ExitCode::SUCCESS);

    let mut ctx_chk2 = Context::captured(Verbosity::Normal);
    let chk_code2 = Cli {
        quiet: false,
        verbose: false,
        color: mink_cli::ColorChoice::Never,
        command: Command::Fmt(cmd::fmt::Args {
            paths: vec![proj_dir.clone()],
            check: true,
        }),
    }
    .exec_with_context(&mut ctx_chk2);
    assert_eq!(chk_code2, ExitCode::SUCCESS);

    // 3. `mink test <dir>` passes on the freshly scaffolded & formatted project!
    let mut ctx_test = Context::captured(Verbosity::Normal);
    let test_code = Cli {
        quiet: false,
        verbose: false,
        color: mink_cli::ColorChoice::Never,
        command: Command::Test(cmd::test::Args {
            path: proj_dir.clone(),
            filter: None,
            nocapture: false,
            release: false,
            opt_level: None,
            link_libs: Vec::new(),
            link_search_dirs: Vec::new(),
        }),
    }
    .exec_with_context(&mut ctx_test);
    let diags = ctx_test.captured_diagnostics().to_owned();
    let status = ctx_test.into_status_string();
    assert_eq!(
        test_code,
        ExitCode::SUCCESS,
        "status:\n{status}\ndiags:\n{diags}"
    );

    let _ = fs::remove_dir_all(&root);
}
