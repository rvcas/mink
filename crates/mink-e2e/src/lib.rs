//! Independent, opaque-box, 100% in-process E2E test harness for the Mink compiler.
//!
//! All compilation, JIT execution, AOT object inspection (`object` + `gimli`), AOT linking
//! verification (never spawning linked binaries), runtime stats observation, and declarative
//! fixture parsing live here and run strictly inside the Rust test process.

use std::any::Any;
use std::borrow::Cow;
use std::collections::BTreeSet;
use std::num::NonZeroU64;
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::path::Path;
use std::sync::Mutex;
use std::thread;
use std::time::{Duration, Instant};

use gimli::{
    BaseAddresses, CieOrFde, DW_AT_name, DW_TAG_compile_unit, DW_TAG_subprogram, DwarfSections,
    EhFrame, EndianSlice, RunTimeEndian, SectionId, UnwindSection,
};
use mink_status::NullObserver;
use object::{
    File, Object, ObjectSection, ObjectSymbol, Relocation, RelocationEncoding, RelocationKind,
    RelocationTarget, Section, SectionKind,
};

pub use indoc::indoc;
pub use mink_codegen::JitProgram;
pub use mink_diagnostics::{Diagnostic, DiagnosticBag, Severity};
pub use mink_driver::CompileOutput;
pub use mink_rt::{
    AllocStats, GcStats, SchedStats, TimerStats, gc_stats, sched_stats, thread_alloc_stats,
    timer_stats,
};
pub use mink_span::{FileId, PkgId, SourceMap, Span};
pub use mink_test_support::format_package_sources;
pub use object::{Architecture, BinaryFormat, ObjectKind};
pub use target_lexicon::Triple;
pub use tempfile::TempDir;

const DEFAULT_GC_PERCENT: usize = 100;
const DEFAULT_MIN_GC_THRESHOLD: usize = 512 * 1024;

static GC_TUNING_LOCK: Mutex<()> = Mutex::new(());

struct ProgramArgsGuard;

impl Drop for ProgramArgsGuard {
    fn drop(&mut self) {
        mink_rt::clear_program_args();
    }
}

struct GcTuningGuard;

impl Drop for GcTuningGuard {
    fn drop(&mut self) {
        mink_rt::set_gc_percent(DEFAULT_GC_PERCENT);
        mink_rt::set_min_gc_threshold(DEFAULT_MIN_GC_THRESHOLD);
    }
}

/// Runs `f` while capturing Mink runtime stdout in a panic-safe manner.
///
/// `catch_unwind` runs *inside* `mink_rt::capture_stdout_during` and `resume_unwind`
/// runs *outside* so an inner panic can never leave `STDOUT_CAPTURE` installed or
/// poison `mink-rt`'s stdout-capture mutex for subsequent tests.
///
/// # Parallel Stdout Isolation
///
/// `mink_rt::capture_stdout_during` installs a **process-wide** capture buffer guarded by
/// `CAPTURE_SERIALIZE`, and `std/fmt.Print*` routes into that buffer from every OS thread
/// in the process. Consequently:
/// - Every test whose Mink program calls `fmt.Print`, `fmt.Println`, or `fmt.Printf` MUST
///   execute through `run_with_stdout`, `run_main`, `run_packages_main`, `run_path_main`,
///   `run_fn_stdout_*`, or `run_fn_with_args_stdout_i64` (never bare `run_i64` / `run_void`).
/// - Any goroutines spawned inside `f` that call `fmt.Print*` must finish before `f` returns.
pub fn run_with_stdout<F, R>(f: F) -> (R, String)
where
    F: FnOnce() -> R,
{
    let (result, stdout) = mink_rt::capture_stdout_during(|| catch_unwind(AssertUnwindSafe(f)));
    match result {
        Ok(value) => (value, stdout),
        Err(payload) => resume_unwind(payload),
    }
}

/// Runs `f` under a process-wide mutex with custom GC tuning parameters,
/// unconditionally restoring default `(100, 512 * 1024)` on return or panic.
pub fn with_gc_tuning<F, R>(gc_percent: usize, min_threshold_bytes: usize, f: F) -> R
where
    F: FnOnce() -> R,
{
    let _lock = GC_TUNING_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let _restore = GcTuningGuard;
    mink_rt::set_gc_percent(gc_percent);
    mink_rt::set_min_gc_threshold(min_threshold_bytes);
    f()
}

const STATS_POLL_INTERVAL: Duration = Duration::from_millis(1);
const STATS_INITIAL_YIELDS: u8 = 8;

/// Polls [`sched_stats`] until `total_completed >= min_completed` or `timeout` elapses,
/// returning the latest [`SchedStats`] snapshot.
///
/// Use this after a Mink function returns via a buffered channel or `WaitGroup` to
/// synchronize with the worker `M` epilogue (`crates/mink-rt/src/sched.rs`) that
/// increments `TOTAL_COMPLETED` after context-switching off the finished goroutine stack.
pub fn wait_for_sched_completed(min_completed: u64, timeout: Duration) -> SchedStats {
    let deadline = Instant::now() + timeout;
    let mut yields = 0u8;
    loop {
        let stats = sched_stats();
        if stats.total_completed >= min_completed {
            return stats;
        }
        let now = Instant::now();
        if now >= deadline {
            return stats;
        }
        if yields < STATS_INITIAL_YIELDS {
            yields += 1;
            thread::yield_now();
        } else {
            thread::sleep(STATS_POLL_INTERVAL.min(deadline.saturating_duration_since(now)));
        }
    }
}

/// Polls [`timer_stats`] until `total_fired >= min_fired` or `timeout` elapses,
/// returning the latest [`TimerStats`] snapshot.
///
/// Use this after a Mink function wakes from `std/time.After` or `std/time.Sleep` to
/// synchronize with the timer-wheel thread (`crates/mink-rt/src/timer.rs`) that
/// increments `TOTAL_FIRED` after delivering channel sends for the expired batch.
pub fn wait_for_timers_fired(min_fired: u64, timeout: Duration) -> TimerStats {
    let deadline = Instant::now() + timeout;
    let mut yields = 0u8;
    loop {
        let stats = timer_stats();
        if stats.total_fired >= min_fired {
            return stats;
        }
        let now = Instant::now();
        if now >= deadline {
            return stats;
        }
        if yields < STATS_INITIAL_YIELDS {
            yields += 1;
            thread::yield_now();
        } else {
            thread::sleep(STATS_POLL_INTERVAL.min(deadline.saturating_duration_since(now)));
        }
    }
}

/// Summary of compiler diagnostics emitted for a negative or exploratory test case.
#[derive(Debug, Clone)]
pub struct DiagSummary {
    pub codes: Vec<String>,
    pub messages: Vec<String>,
    pub plain: String,
    pub error_count: usize,
}

impl DiagSummary {
    /// Extracts a structured summary from a [`CompileOutput`].
    pub fn from_output(out: &CompileOutput) -> Self {
        let mut codes = Vec::new();
        let mut messages = Vec::new();
        for diag in out.diagnostics.iter() {
            if let Some(code) = &diag.code {
                codes.push(code.clone());
            }
            messages.push(diag.message.clone());
            if let Some(help) = &diag.help {
                messages.push(help.clone());
            }
            for note in &diag.notes {
                messages.push(note.clone());
            }
            for label in &diag.labels {
                if !label.message.is_empty() {
                    messages.push(label.message.clone());
                }
            }
        }
        Self {
            codes,
            messages,
            plain: out.render_diagnostics_plain(),
            error_count: out.error_count(),
        }
    }

    /// Returns true if any emitted diagnostic carries exact error code `code`.
    pub fn has_code(&self, code: &str) -> bool {
        self.codes.iter().any(|c| c == code)
    }

    /// Returns true if any emitted diagnostic code starts with `prefix`.
    pub fn has_code_prefix(&self, prefix: &str) -> bool {
        self.codes.iter().any(|c| c.starts_with(prefix))
    }

    /// Case-insensitive substring search across rendered plain diagnostics and message/help/note text.
    ///
    /// Returns `false` for empty needles so callers cannot accidentally write vacuous checks.
    pub fn contains(&self, needle: &str) -> bool {
        if needle.is_empty() {
            return false;
        }
        let needle_lower = needle.to_ascii_lowercase();
        if self.plain.to_ascii_lowercase().contains(&needle_lower) {
            return true;
        }
        self.messages
            .iter()
            .any(|msg| msg.to_ascii_lowercase().contains(&needle_lower))
    }
}

/// Runs the full frontend + middle-end pipeline on single-file source named `"main.mink"`.
pub fn check_source(source: &str) -> CompileOutput {
    mink_driver::check_source("main.mink", source)
}

/// Runs the full frontend + middle-end pipeline on single-file source with an explicit filename.
pub fn check_source_named(filename: &str, source: &str) -> CompileOutput {
    mink_driver::check_source(filename, source)
}

/// Compiles an in-memory multi-file / multi-package project through MIR.
pub fn check_packages(files: &[(&str, &str)]) -> CompileOutput {
    mink_driver::check_packages(files)
}

/// Compiles a Mink file or package directory from disk through MIR.
pub fn check_path(path: &Path) -> CompileOutput {
    mink_driver::check_path_with_status(path, &mut NullObserver)
}

/// Runs lex + parse only on single-file source named `"main.mink"`.
pub fn parse_source(source: &str) -> CompileOutput {
    mink_driver::parse_source("main.mink", source)
}

/// Compiles single-file source and asserts zero errors.
pub fn assert_compile_ok(source: &str) -> CompileOutput {
    let out = check_source(source);
    assert!(
        !out.has_errors(),
        "expected compilation to succeed, got diagnostics:\n{}",
        out.render_diagnostics_plain()
    );
    out
}

/// Compiles multi-package source and asserts zero errors.
pub fn assert_packages_ok(files: &[(&str, &str)]) -> CompileOutput {
    let out = check_packages(files);
    assert!(
        !out.has_errors(),
        "expected multi-package compilation to succeed, got diagnostics:\n{}",
        out.render_diagnostics_plain()
    );
    out
}

fn panic_payload_message(payload: Box<dyn Any + Send>) -> String {
    match payload.downcast::<&'static str>() {
        Ok(s) => (*s).to_owned(),
        Err(payload) => match payload.downcast::<String>() {
            Ok(s) => *s,
            Err(_) => "<non-string panic payload>".to_owned(),
        },
    }
}

/// Compiles single-file source guarded against compiler panics (ICEs) and asserts at least one error.
pub fn assert_compile_err(source: &str) -> DiagSummary {
    let out = assert_no_ice(source);
    assert!(
        out.has_errors(),
        "expected compilation error, but source compiled cleanly"
    );
    DiagSummary::from_output(&out)
}

/// Compiles multi-package source guarded against compiler panics (ICEs) and asserts at least one error.
pub fn assert_packages_err(files: &[(&str, &str)]) -> DiagSummary {
    let out = catch_unwind(AssertUnwindSafe(|| check_packages(files))).unwrap_or_else(|payload| {
        let msg = panic_payload_message(payload);
        panic!("compiler ICE (Rust panic) while compiling negative multi-package input: {msg}")
    });
    assert!(
        out.has_errors(),
        "expected multi-package compilation error, but packages compiled cleanly"
    );
    DiagSummary::from_output(&out)
}

/// Asserts that compiling `source` fails gracefully (no ICE) with diagnostic code `code`.
pub fn assert_diag_code(source: &str, code: &str) -> DiagSummary {
    assert!(
        !code.trim().is_empty(),
        "assert_diag_code requires a non-empty diagnostic code"
    );
    let summary = assert_compile_err(source);
    assert!(
        summary.has_code(code),
        "expected diagnostic code `{code}`, got codes {:?}\nrendered:\n{}",
        summary.codes,
        summary.plain
    );
    summary
}

/// Asserts that compiling `source` fails gracefully (no ICE) and its diagnostics contain `needle`.
pub fn assert_diag_contains(source: &str, needle: &str) -> DiagSummary {
    assert!(
        !needle.trim().is_empty(),
        "assert_diag_contains requires a non-empty diagnostic needle"
    );
    let summary = assert_compile_err(source);
    assert!(
        summary.contains(needle),
        "expected diagnostics to contain `{needle}`, got:\n{}",
        summary.plain
    );
    summary
}

/// Asserts that compiling multi-package `files` fails gracefully (no ICE) and contains `needle`.
pub fn assert_packages_diag_contains(files: &[(&str, &str)], needle: &str) -> DiagSummary {
    assert!(
        !needle.trim().is_empty(),
        "assert_packages_diag_contains requires a non-empty diagnostic needle"
    );
    let summary = assert_packages_err(files);
    assert!(
        summary.contains(needle),
        "expected multi-package diagnostics to contain `{needle}`, got:\n{}",
        summary.plain
    );
    summary
}

/// Runs the compiler on `source` inside `catch_unwind`, failing loudly on any internal compiler panic (ICE).
pub fn assert_no_ice(source: &str) -> CompileOutput {
    catch_unwind(AssertUnwindSafe(|| check_source(source))).unwrap_or_else(|payload| {
        let msg = panic_payload_message(payload);
        panic!("compiler ICE (Rust panic): {msg}\nwhile checking source:\n{source}")
    })
}

/// Compiles single-file source to an in-process Cranelift JIT program.
pub fn compile_jit(source: &str) -> JitProgram {
    let mut out = assert_compile_ok(source);
    out.compile_jit().unwrap_or_else(|| {
        panic!(
            "Cranelift JIT compilation failed:\n{}",
            out.render_diagnostics_plain()
        )
    })
}

/// Compiles a multi-package in-memory project to an in-process Cranelift JIT program.
pub fn compile_jit_packages(files: &[(&str, &str)]) -> JitProgram {
    let mut out = assert_packages_ok(files);
    out.compile_jit().unwrap_or_else(|| {
        panic!(
            "multi-package Cranelift JIT compilation failed:\n{}",
            out.render_diagnostics_plain()
        )
    })
}

/// Compiles a disk path (file or package directory) to an in-process Cranelift JIT program.
pub fn compile_jit_path(path: &Path) -> JitProgram {
    let mut out = check_path(path);
    assert!(
        !out.has_errors(),
        "expected compilation of `{}` to succeed, got diagnostics:\n{}",
        path.display(),
        out.render_diagnostics_plain()
    );
    out.compile_jit().unwrap_or_else(|| {
        panic!(
            "Cranelift JIT compilation failed for `{}`:\n{}",
            path.display(),
            out.render_diagnostics_plain()
        )
    })
}

/// JIT-compiles `source` and invokes 0-arg `fn_name() -> int`.
///
/// # Parallel Stdout Isolation
///
/// This helper (and sibling uncaptured `run_i64_*`, `run_i32`, `run_bool*`, `run_f64`,
/// `run_f32`, `run_void`, `run_packages_*`, and `run_path_i64` helpers) does **not**
/// acquire `mink-rt`'s stdout-capture serialization lock. Any Mink program that calls
/// `std/fmt.Print*` MUST use [`run_main`], [`run_packages_main`], [`run_path_main`],
/// [`run_fn_stdout_i64`], [`run_fn_stdout_void`], [`run_packages_fn_stdout_i64`], or
/// [`run_with_stdout`] to avoid leaking output into concurrent test threads' captured stdout.
pub fn run_i64(source: &str, fn_name: &str) -> i64 {
    compile_jit(source).call_i64(fn_name)
}

/// JIT-compiles `source` and invokes 1-arg `fn_name(int) -> int`.
pub fn run_i64_1(source: &str, fn_name: &str, a: i64) -> i64 {
    compile_jit(source).call_i64_1(fn_name, a)
}

/// JIT-compiles `source` and invokes 2-arg `fn_name(int, int) -> int`.
pub fn run_i64_2(source: &str, fn_name: &str, a: i64, b: i64) -> i64 {
    compile_jit(source).call_i64_2(fn_name, a, b)
}

/// JIT-compiles `source` and invokes N-arg (`0..=8`) `fn_name(...int) -> int`.
pub fn run_i64_args(source: &str, fn_name: &str, args: &[i64]) -> i64 {
    compile_jit(source).call_i64_args(fn_name, args)
}

/// JIT-compiles `source` and invokes 0-arg `fn_name() -> i32`.
pub fn run_i32(source: &str, fn_name: &str) -> i32 {
    compile_jit(source).call_i32(fn_name)
}

/// JIT-compiles `source` and invokes 0-arg `fn_name() -> bool`.
pub fn run_bool(source: &str, fn_name: &str) -> bool {
    compile_jit(source).call_bool(fn_name)
}

/// JIT-compiles `source` and invokes 1-arg `fn_name(int) -> bool`.
pub fn run_bool_1(source: &str, fn_name: &str, a: i64) -> bool {
    compile_jit(source).call_bool_1(fn_name, a)
}

/// JIT-compiles `source` and invokes 0-arg `fn_name() -> f64`.
pub fn run_f64(source: &str, fn_name: &str) -> f64 {
    compile_jit(source).call_f64(fn_name)
}

/// JIT-compiles `source` and invokes 0-arg `fn_name() -> f32`.
pub fn run_f32(source: &str, fn_name: &str) -> f32 {
    compile_jit(source).call_f32(fn_name)
}

/// JIT-compiles `source` and invokes 0-arg `fn_name()`.
///
/// See [`run_i64`] for parallel stdout isolation requirements (do not call `fmt.Print*` here).
pub fn run_void(source: &str, fn_name: &str) {
    compile_jit(source).call_void(fn_name);
}

/// JIT-compiles multi-package `files` and invokes 0-arg `fn_name() -> int`.
///
/// See [`run_i64`] for parallel stdout isolation requirements (do not call `fmt.Print*` here).
pub fn run_packages_i64(files: &[(&str, &str)], fn_name: &str) -> i64 {
    compile_jit_packages(files).call_i64(fn_name)
}

/// JIT-compiles multi-package `files` and invokes 0-arg `fn_name() -> bool`.
pub fn run_packages_bool(files: &[(&str, &str)], fn_name: &str) -> bool {
    compile_jit_packages(files).call_bool(fn_name)
}

/// JIT-compiles multi-package `files` and invokes 0-arg `fn_name() -> f64`.
pub fn run_packages_f64(files: &[(&str, &str)], fn_name: &str) -> f64 {
    compile_jit_packages(files).call_f64(fn_name)
}

/// JIT-compiles multi-package `files` and invokes 0-arg `fn_name()`.
pub fn run_packages_void(files: &[(&str, &str)], fn_name: &str) {
    compile_jit_packages(files).call_void(fn_name);
}

/// JIT-compiles a disk path and invokes 0-arg `fn_name() -> int`.
pub fn run_path_i64(path: &Path, fn_name: &str) -> i64 {
    compile_jit_path(path).call_i64(fn_name)
}

/// Result of running a Mink program's `main` entry point in-process via JIT.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MainRunResult {
    pub exit_code: i32,
    pub stdout: String,
}

fn execute_main_captured(mut out: CompileOutput, args: &[&str]) -> MainRunResult {
    let owned_args: Vec<String> = args.iter().map(|s| (*s).to_owned()).collect();
    let (res, stdout) = run_with_stdout(|| {
        let _args_guard = ProgramArgsGuard;
        out.run_main(owned_args)
    });
    let exit_code = res.unwrap_or_else(|err| panic!("failed to run `main` in-process: {err}"));
    MainRunResult { exit_code, stdout }
}

/// Compiles single-file `source` and runs `main` in-process with `args`, capturing stdout safely.
pub fn run_main(source: &str, args: &[&str]) -> MainRunResult {
    let out = assert_compile_ok(source);
    execute_main_captured(out, args)
}

/// Compiles multi-package `files` and runs `main` in-process with `args`, capturing stdout safely.
pub fn run_packages_main(files: &[(&str, &str)], args: &[&str]) -> MainRunResult {
    let out = assert_packages_ok(files);
    execute_main_captured(out, args)
}

/// Compiles a disk path and runs `main` in-process with `args`, capturing stdout safely.
pub fn run_path_main(path: &Path, args: &[&str]) -> MainRunResult {
    let out = check_path(path);
    assert!(
        !out.has_errors(),
        "expected compilation of `{}` to succeed, got diagnostics:\n{}",
        path.display(),
        out.render_diagnostics_plain()
    );
    execute_main_captured(out, args)
}

/// JIT-compiles `source`, invokes `fn_name() -> int` while capturing stdout safely, and returns `(ret, stdout)`.
pub fn run_fn_stdout_i64(source: &str, fn_name: &str) -> (i64, String) {
    let jit = compile_jit(source);
    run_with_stdout(|| {
        let ret = jit.call_i64(fn_name);
        mink_rt::mink_rt_flush_stdio();
        ret
    })
}

/// JIT-compiles `source`, invokes `fn_name()` while capturing stdout safely, and returns captured stdout.
pub fn run_fn_stdout_void(source: &str, fn_name: &str) -> String {
    let jit = compile_jit(source);
    let ((), stdout) = run_with_stdout(|| {
        jit.call_void(fn_name);
        mink_rt::mink_rt_flush_stdio();
    });
    stdout
}

/// JIT-compiles multi-package `files`, invokes `fn_name() -> int`, and returns `(ret, stdout)`.
pub fn run_packages_fn_stdout_i64(files: &[(&str, &str)], fn_name: &str) -> (i64, String) {
    let jit = compile_jit_packages(files);
    run_with_stdout(|| {
        let ret = jit.call_i64(fn_name);
        mink_rt::mink_rt_flush_stdio();
        ret
    })
}

/// JIT-compiles `source`, sets process-isolated Mink program args, invokes `fn_name() -> int`, and captures stdout.
pub fn run_fn_with_args_stdout_i64(source: &str, fn_name: &str, args: &[&str]) -> (i64, String) {
    let jit = compile_jit(source);
    let owned_args: Vec<String> = args.iter().map(|s| (*s).to_owned()).collect();
    run_with_stdout(|| {
        let _args_guard = ProgramArgsGuard;
        mink_rt::set_program_args(owned_args);
        let ret = jit.call_i64(fn_name);
        mink_rt::mink_rt_flush_stdio();
        ret
    })
}

/// Writes an in-memory `(relative_path, content)` project into a fresh [`TempDir`].
pub fn write_temp_project(files: &[(&str, &str)]) -> TempDir {
    let dir = TempDir::new().expect("create temp project directory");
    for &(rel_path, content) in files {
        let full = dir.path().join(rel_path);
        if let Some(parent) = full.parent() {
            std::fs::create_dir_all(parent).unwrap_or_else(|e| {
                panic!("failed to create directory `{}`: {e}", parent.display())
            });
        }
        std::fs::write(&full, content)
            .unwrap_or_else(|e| panic!("failed to write `{}`: {e}", full.display()));
    }
    dir
}

/// Parsed metadata, sections, symbols, DWARF debug info, and `.eh_frame` entries of an object/binary.
#[derive(Debug, Clone)]
pub struct ObjectInspection {
    pub kind: ObjectKind,
    pub format: BinaryFormat,
    pub architecture: Architecture,
    pub is_64: bool,
    pub is_little_endian: bool,
    pub text_size: u64,
    pub section_names: Vec<String>,
    pub defined_symbols: Vec<String>,
    pub undefined_symbols: Vec<String>,
    pub has_dwarf_info: bool,
    pub has_dwarf_line: bool,
    pub has_dwarf_abbrev: bool,
    pub has_eh_frame: bool,
    pub dwarf_unit_count: usize,
    pub dwarf_cu_names: Vec<String>,
    pub dwarf_subprograms: Vec<String>,
    pub dwarf_source_files: Vec<String>,
    pub dwarf_line_entries: Vec<(Option<String>, u64)>,
    pub eh_frame_cie_count: usize,
    pub eh_frame_fde_count: usize,
}

impl ObjectInspection {
    /// Returns true if a section with exact name `name` is present.
    pub fn has_section(&self, name: &str) -> bool {
        self.section_names.iter().any(|s| s == name)
    }

    /// Returns true if symbol `name` is defined (exported or local definition) in the object.
    pub fn has_defined_symbol(&self, name: &str) -> bool {
        self.defined_symbols.iter().any(|s| s == name)
    }

    /// Returns true if symbol `name` is referenced as undefined (imported) in the object.
    pub fn has_undefined_symbol(&self, name: &str) -> bool {
        self.undefined_symbols.iter().any(|s| s == name)
    }
}

/// Inspection result of an AOT-linked native binary (inspected in-process, NEVER spawned).
#[derive(Debug, Clone)]
pub struct LinkedBinaryInspection {
    pub size_bytes: usize,
    pub is_executable_mode: bool,
    pub object_info: ObjectInspection,
}

/// Compiles single-file source (`"main.mink"`) to AOT object bytes in-process.
pub fn compile_aot_object(source: &str) -> Vec<u8> {
    compile_aot_object_named("main.mink", source)
}

/// Compiles single-file source with explicit filename to AOT object bytes in-process.
pub fn compile_aot_object_named(filename: &str, source: &str) -> Vec<u8> {
    let mut out = check_source_named(filename, source);
    assert!(
        !out.has_errors(),
        "expected AOT compilation of `{filename}` to succeed, got diagnostics:\n{}",
        out.render_diagnostics_plain()
    );
    out.compile_to_object().unwrap_or_else(|| {
        panic!(
            "AOT object emission failed for `{filename}`:\n{}",
            out.render_diagnostics_plain()
        )
    })
}

/// Compiles a multi-package in-memory project to AOT object bytes in-process.
pub fn compile_aot_object_packages(files: &[(&str, &str)]) -> Vec<u8> {
    let mut out = assert_packages_ok(files);
    out.compile_to_object().unwrap_or_else(|| {
        panic!(
            "multi-package AOT object emission failed:\n{}",
            out.render_diagnostics_plain()
        )
    })
}

/// Looks up a DWARF or unwind section by its canonical ELF name (e.g. `".debug_info"`,
/// `".eh_frame"`), also matching Mach-O `"__*"` naming (including 16-byte truncated Mach-O
/// section names such as `"__debug_str_offs"`).
fn find_dwarf_section<'data, 'file>(
    obj: &'file File<'data>,
    name: &str,
) -> Option<Section<'data, 'file>> {
    obj.section_by_name(name).or_else(|| {
        let rest = name.strip_prefix('.')?;
        let macho_name = format!("__{rest}");
        obj.section_by_name(&macho_name).or_else(|| {
            if macho_name.len() > 16 && macho_name.is_char_boundary(16) {
                obj.section_by_name(&macho_name[..16])
            } else {
                None
            }
        })
    })
}

fn is_dwarf_debug_section(sec: &Section<'_, '_>) -> bool {
    sec.kind() == SectionKind::Debug
        || sec.name().is_ok_and(|name| {
            name.starts_with(".debug_")
                || name.starts_with("__debug_")
                || name.starts_with(".zdebug_")
                || name.starts_with("__zdebug_")
        })
}

fn relocation_target_value(
    obj: &File<'_>,
    reloc: &Relocation,
    section_relative: bool,
) -> Option<u64> {
    let base = match reloc.target() {
        RelocationTarget::Symbol(sym_idx) => {
            let sym = obj.symbol_by_index(sym_idx).ok()?;
            if section_relative {
                // COFF SECREL (`RelocationKind::SectionOffset`) computes `S - Section + A`.
                let sec_addr = sym
                    .section_index()
                    .and_then(|idx| obj.section_by_index(idx).ok())
                    .map_or(0, |sec| sec.address());
                sym.address().wrapping_sub(sec_addr)
            } else if let Some(sec) = sym
                .section_index()
                .and_then(|idx| obj.section_by_index(idx).ok())
                && is_dwarf_debug_section(&sec)
            {
                // DWARF section-to-section references expect offsets within the target
                // DWARF section rather than flat Mach-O segment virtual addresses.
                sym.address().wrapping_sub(sec.address())
            } else {
                sym.address()
            }
        }
        RelocationTarget::Section(sec_idx) => {
            let sec = obj.section_by_index(sec_idx).ok()?;
            if section_relative || is_dwarf_debug_section(&sec) {
                0
            } else {
                sec.address()
            }
        }
        RelocationTarget::Absolute => 0,
        _ => return None,
    };

    if let Some(sub_idx) = reloc.subtractor() {
        let sub_sym = obj.symbol_by_index(sub_idx).ok()?;
        Some(base.wrapping_sub(sub_sym.address()))
    } else {
        Some(base)
    }
}

fn read_reloc_slot(bytes: &[u8], is_little_endian: bool) -> u64 {
    match bytes.len() {
        1 => u64::from(bytes[0]),
        2 => {
            let arr: [u8; 2] = bytes.try_into().expect("2-byte relocation slot");
            u64::from(if is_little_endian {
                u16::from_le_bytes(arr)
            } else {
                u16::from_be_bytes(arr)
            })
        }
        4 => {
            let arr: [u8; 4] = bytes.try_into().expect("4-byte relocation slot");
            u64::from(if is_little_endian {
                u32::from_le_bytes(arr)
            } else {
                u32::from_be_bytes(arr)
            })
        }
        8 => {
            let arr: [u8; 8] = bytes.try_into().expect("8-byte relocation slot");
            if is_little_endian {
                u64::from_le_bytes(arr)
            } else {
                u64::from_be_bytes(arr)
            }
        }
        _ => unreachable!("relocation slot size already validated as 1/2/4/8"),
    }
}

fn write_reloc_slot(bytes: &mut [u8], value: u64, is_little_endian: bool) {
    match bytes.len() {
        1 => bytes[0] = value as u8,
        2 => {
            let v = value as u16;
            bytes.copy_from_slice(&if is_little_endian {
                v.to_le_bytes()
            } else {
                v.to_be_bytes()
            });
        }
        4 => {
            let v = value as u32;
            bytes.copy_from_slice(&if is_little_endian {
                v.to_le_bytes()
            } else {
                v.to_be_bytes()
            });
        }
        8 => {
            bytes.copy_from_slice(&if is_little_endian {
                value.to_le_bytes()
            } else {
                value.to_be_bytes()
            });
        }
        _ => unreachable!("relocation slot size already validated as 1/2/4/8"),
    }
}

/// Loads a DWARF section's bytes, applying section relocations into an owned buffer when
/// inspecting a relocatable object (`ObjectKind::Relocatable`).
fn load_dwarf_section_bytes<'data>(
    obj: &File<'data>,
    name: &str,
    is_little_endian: bool,
) -> Result<Cow<'data, [u8]>, object::Error> {
    let Some(sec) = find_dwarf_section(obj, name) else {
        return Ok(Cow::Borrowed(&[]));
    };
    let raw = sec.data()?;
    if obj.kind() != ObjectKind::Relocatable {
        return Ok(Cow::Borrowed(raw));
    }

    let mut patched: Option<Vec<u8>> = None;
    for (offset, reloc) in sec.relocations() {
        let (section_relative, is_pc_relative) = match reloc.kind() {
            RelocationKind::Absolute | RelocationKind::ImageOffset => (false, false),
            RelocationKind::SectionOffset => (true, false),
            RelocationKind::Relative => (false, true),
            _ => continue,
        };
        if !matches!(
            reloc.encoding(),
            RelocationEncoding::Generic
                | RelocationEncoding::X86Signed
                | RelocationEncoding::X86RipRelative
        ) {
            continue;
        }
        let byte_len = match reloc.size() {
            8 => 1,
            16 => 2,
            32 => 4,
            64 => 8,
            _ => continue,
        };
        let Ok(start) = usize::try_from(offset) else {
            continue;
        };
        let Some(end) = start.checked_add(byte_len) else {
            continue;
        };
        if end > raw.len() {
            continue;
        }
        let Some(target_val) = relocation_target_value(obj, &reloc, section_relative) else {
            continue;
        };

        let addend = reloc.addend().cast_unsigned();
        let mut value = if reloc.has_implicit_addend() {
            let existing = read_reloc_slot(&raw[start..end], is_little_endian);
            target_val.wrapping_add(existing).wrapping_add(addend)
        } else {
            target_val.wrapping_add(addend)
        };
        if is_pc_relative {
            let place = sec.address().wrapping_add(offset);
            value = value.wrapping_sub(place);
        }

        let buf = patched.get_or_insert_with(|| raw.to_vec());
        write_reloc_slot(&mut buf[start..end], value, is_little_endian);
    }

    Ok(patched.map_or(Cow::Borrowed(raw), Cow::Owned))
}

/// Inspects an ELF / Mach-O / COFF object or linked binary in-process using `object` + `gimli`.
pub fn inspect_object(bytes: &[u8]) -> ObjectInspection {
    let obj = File::parse(bytes).expect("valid native object/binary bytes");
    let kind = obj.kind();
    let format = obj.format();
    let architecture = obj.architecture();
    let is_64 = obj.is_64();
    let is_little_endian = obj.is_little_endian();

    let text_size = obj
        .section_by_name(".text")
        .or_else(|| obj.section_by_name("__text"))
        .map_or(0, |sec| sec.size());

    let section_names: Vec<String> = obj
        .sections()
        .filter_map(|sec| sec.name().ok().map(str::to_owned))
        .filter(|name| !name.is_empty())
        .collect();

    let defined_symbols: Vec<String> = obj
        .symbols()
        .filter(|sym| sym.is_definition())
        .filter_map(|sym| sym.name().ok().map(str::to_owned))
        .filter(|name| !name.is_empty())
        .collect();

    let undefined_symbols: Vec<String> = obj
        .symbols()
        .filter(|sym| sym.is_undefined())
        .filter_map(|sym| sym.name().ok().map(str::to_owned))
        .filter(|name| !name.is_empty())
        .collect();

    let has_dwarf_info = find_dwarf_section(&obj, ".debug_info").is_some_and(|sec| sec.size() > 0);
    let has_dwarf_line = find_dwarf_section(&obj, ".debug_line").is_some_and(|sec| sec.size() > 0);
    let has_dwarf_abbrev =
        find_dwarf_section(&obj, ".debug_abbrev").is_some_and(|sec| sec.size() > 0);
    let has_eh_frame = find_dwarf_section(&obj, ".eh_frame").is_some_and(|sec| sec.size() > 0);

    let endian = if is_little_endian {
        RunTimeEndian::Little
    } else {
        RunTimeEndian::Big
    };

    let mut dwarf_unit_count = 0usize;
    let mut dwarf_cu_names = Vec::new();
    let mut dwarf_subprograms = Vec::new();
    let mut source_file_set = BTreeSet::new();
    let mut dwarf_line_entries = Vec::new();

    if has_dwarf_info {
        let dwarf_sections = DwarfSections::load(|id: SectionId| {
            load_dwarf_section_bytes(&obj, id.name(), is_little_endian)
        })
        .expect("load DWARF sections");
        let dwarf = dwarf_sections.borrow(|section| EndianSlice::new(section, endian));

        let mut units = dwarf.units();
        while let Some(header) = units.next().expect("parse DWARF CU header") {
            let unit = dwarf.unit(header).expect("parse DWARF CU");
            dwarf_unit_count += 1;

            let mut entries = unit.entries();
            while let Some(entry) = entries.next_dfs().expect("walk DWARF DIEs") {
                let tag = entry.tag();
                if tag == DW_TAG_compile_unit {
                    if let Some(attr_val) = entry.attr_value(DW_AT_name)
                        && let Ok(raw) = dwarf.attr_string(&unit, attr_val)
                    {
                        dwarf_cu_names.push(raw.to_string_lossy().into_owned());
                    }
                } else if tag == DW_TAG_subprogram
                    && let Some(attr_val) = entry.attr_value(DW_AT_name)
                    && let Ok(raw) = dwarf.attr_string(&unit, attr_val)
                {
                    dwarf_subprograms.push(raw.to_string_lossy().into_owned());
                }
            }

            if let Some(program) = unit.line_program.clone() {
                for file_entry in program.header().file_names() {
                    if let Ok(raw) = dwarf.attr_string(&unit, file_entry.path_name()) {
                        source_file_set.insert(raw.to_string_lossy().into_owned());
                    }
                }
                let mut rows = program.rows();
                while let Some((line_header, row)) = rows.next_row().expect("walk DWARF line rows")
                {
                    if row.end_sequence() {
                        continue;
                    }
                    if let Some(line) = row.line().map(NonZeroU64::get) {
                        let file_name = line_header
                            .file(row.file_index())
                            .and_then(|f| dwarf.attr_string(&unit, f.path_name()).ok())
                            .map(|raw| raw.to_string_lossy().into_owned());
                        if let Some(ref name) = file_name {
                            source_file_set.insert(name.clone());
                        }
                        dwarf_line_entries.push((file_name, line));
                    }
                }
            }
        }
    }

    let mut eh_frame_cie_count = 0usize;
    let mut eh_frame_fde_count = 0usize;
    if has_eh_frame && let Some(sec) = find_dwarf_section(&obj, ".eh_frame") {
        let eh_data = sec.data().expect("read .eh_frame section data");
        let eh_frame = EhFrame::new(eh_data, endian);
        let mut bases = BaseAddresses::default().set_eh_frame(sec.address());
        if let Some(text_sec) = obj
            .section_by_name(".text")
            .or_else(|| obj.section_by_name("__text"))
        {
            bases = bases.set_text(text_sec.address());
        }
        if let Some(got_sec) = obj
            .section_by_name(".got")
            .or_else(|| obj.section_by_name(".got.plt"))
            .or_else(|| obj.section_by_name("__got"))
        {
            bases = bases.set_got(got_sec.address());
        }
        let mut cfi_entries = eh_frame.entries(&bases);
        while let Some(entry) = cfi_entries.next().expect("parse .eh_frame CFI entry") {
            match entry {
                CieOrFde::Cie(_) => eh_frame_cie_count += 1,
                CieOrFde::Fde(_) => eh_frame_fde_count += 1,
            }
        }
    }

    ObjectInspection {
        kind,
        format,
        architecture,
        is_64,
        is_little_endian,
        text_size,
        section_names,
        defined_symbols,
        undefined_symbols,
        has_dwarf_info,
        has_dwarf_line,
        has_dwarf_abbrev,
        has_eh_frame,
        dwarf_unit_count,
        dwarf_cu_names,
        dwarf_subprograms,
        dwarf_source_files: source_file_set.into_iter().collect(),
        dwarf_line_entries,
        eh_frame_cie_count,
        eh_frame_fde_count,
    }
}

/// Links AOT object bytes with `libmink_rt.a` into a `TempDir` and inspects the resulting
/// native binary in-process without ever executing it.
pub fn link_aot_object_and_inspect(obj_bytes: &[u8]) -> LinkedBinaryInspection {
    let rt_lib = mink_codegen::find_runtime_staticlib().unwrap_or_else(|| {
        panic!(
            "libmink_rt.a not found; build `cargo build -p mink-rt` before running AOT link tests"
        )
    });
    let dir = TempDir::new().expect("create temp dir for AOT link");
    let exe_path = dir.path().join("mink_aot_out");
    mink_codegen::link_executable(obj_bytes, &exe_path, &rt_lib)
        .unwrap_or_else(|err| panic!("failed to link AOT executable: {err}"));

    #[cfg(unix)]
    let is_executable_mode = {
        use std::os::unix::fs::PermissionsExt;
        std::fs::metadata(&exe_path)
            .expect("read linked binary metadata")
            .permissions()
            .mode()
            & 0o111
            != 0
    };
    #[cfg(not(unix))]
    let is_executable_mode = exe_path.exists();

    let exe_bytes = std::fs::read(&exe_path).expect("read linked executable bytes");
    let size_bytes = exe_bytes.len();
    let object_info = inspect_object(&exe_bytes);
    LinkedBinaryInspection {
        size_bytes,
        is_executable_mode,
        object_info,
    }
}

/// Compiles `source` to an AOT object, links it with `libmink_rt.a`, and inspects the binary.
pub fn assert_aot_links(source: &str) -> LinkedBinaryInspection {
    let obj_bytes = compile_aot_object(source);
    link_aot_object_and_inspect(&obj_bytes)
}

/// Compiles multi-package `files` to an AOT object, links with `libmink_rt.a`, and inspects the binary.
pub fn assert_aot_packages_links(files: &[(&str, &str)]) -> LinkedBinaryInspection {
    let obj_bytes = compile_aot_object_packages(files);
    link_aot_object_and_inspect(&obj_bytes)
}

/// Zero-dependency parser and materializer for declarative `*.fixture` test specifications.
pub mod fixture {
    use std::collections::{BTreeMap, BTreeSet};
    use std::path::{Component, Path, PathBuf};

    use tempfile::TempDir;

    const FILE_PREFIX: &str = "--- file: ";
    const FILE_SUFFIX: &str = " ---";

    /// Validates that `rel` is a safe, canonical forward-slash relative file path
    /// and returns its canonical normalized string.
    ///
    /// Rejects empty paths, leading/trailing `/`, empty segments (`//`), `.` (`CurDir`),
    /// `..` (`ParentDir`), backslashes (`\`), colons (`:`), NUL/control bytes, and any
    /// non-`Normal` OS path component (`Prefix(_)`, `RootDir`, `CurDir`, `ParentDir`).
    fn normalize_rel_path(rel: &str) -> Result<String, &'static str> {
        if rel.is_empty() {
            return Err("empty path");
        }
        if rel.starts_with('/') || rel.ends_with('/') {
            return Err("path must be relative and must not start or end with `/`");
        }
        if rel.contains(['\\', '\0', ':']) {
            return Err("path contains forbidden character (`\\`, NUL, or `:`)");
        }
        if rel.chars().any(char::is_control) {
            return Err("path contains control character");
        }

        let mut segments = Vec::new();
        for seg in rel.split('/') {
            if seg.is_empty() {
                return Err("path contains empty component (`//`)");
            }
            if seg == "." || seg == ".." {
                return Err("path must not contain `.` or `..` components");
            }
            segments.push(seg);
        }

        // Cross-check with `std::path::Path::components` as belt-and-suspenders
        // protection across all host OS path parsers.
        let mut normal_count = 0usize;
        for comp in Path::new(rel).components() {
            match comp {
                Component::Normal(_) => normal_count += 1,
                Component::CurDir
                | Component::ParentDir
                | Component::RootDir
                | Component::Prefix(_) => {
                    return Err("path contains non-normal OS path component");
                }
            }
        }
        if normal_count == 0 || normal_count != segments.len() {
            return Err("path component count mismatch");
        }

        Ok(segments.join("/"))
    }

    /// A parsed declarative fixture consisting of key/value metadata and verbatim named files.
    #[derive(Debug, Clone, PartialEq, Eq)]
    pub struct Fixture {
        pub path: PathBuf,
        pub meta: BTreeMap<String, Vec<String>>,
        pub files: Vec<(String, String)>,
    }

    impl Fixture {
        /// Parses a declarative fixture document from text.
        pub fn parse(path: impl Into<PathBuf>, text: &str) -> Result<Self, String> {
            let path = path.into();
            let mut meta: BTreeMap<String, Vec<String>> = BTreeMap::new();
            let mut files: Vec<(String, String)> = Vec::new();
            let mut seen_files: BTreeSet<String> = BTreeSet::new();
            let mut seen_dirs: BTreeSet<String> = BTreeSet::new();

            let mut current_file: Option<(String, String)> = None;

            for (idx, raw_line) in text.split_inclusive('\n').enumerate() {
                let line_no = idx + 1;
                let trimmed_nl = raw_line.trim_end_matches(['\r', '\n']);

                let file_header = trimmed_nl.strip_prefix(FILE_PREFIX).and_then(|rest| {
                    rest.strip_suffix(FILE_SUFFIX)
                        .or_else(|| (rest.trim() == "---").then_some(""))
                });

                if let Some(inner) = file_header {
                    let rel = inner.trim();
                    if rel.is_empty() {
                        return Err(format!(
                            "{}:{line_no}: empty filename in file section header",
                            path.display()
                        ));
                    }
                    let canonical = normalize_rel_path(rel).map_err(|reason| {
                        format!(
                            "{}:{line_no}: unsafe relative file path `{rel}` ({reason})",
                            path.display()
                        )
                    })?;
                    if !seen_files.insert(canonical.clone()) {
                        return Err(format!(
                            "{}:{line_no}: duplicate file section `{canonical}`",
                            path.display()
                        ));
                    }
                    if seen_dirs.contains(&canonical) {
                        return Err(format!(
                            "{}:{line_no}: file path `{canonical}` conflicts with existing directory prefix",
                            path.display()
                        ));
                    }
                    for (slash_idx, _) in canonical.match_indices('/') {
                        let dir_prefix = &canonical[..slash_idx];
                        if seen_files.contains(dir_prefix) {
                            return Err(format!(
                                "{}:{line_no}: directory prefix `{dir_prefix}` of `{canonical}` conflicts with existing file",
                                path.display()
                            ));
                        }
                        seen_dirs.insert(dir_prefix.to_owned());
                    }
                    if let Some(prev) = current_file.take() {
                        files.push(prev);
                    }
                    current_file = Some((canonical, String::new()));
                    continue;
                }

                if let Some((_, ref mut buf)) = current_file {
                    buf.push_str(raw_line);
                    continue;
                }

                let header = trimmed_nl.trim();
                if header.is_empty() || header.starts_with('#') {
                    continue;
                }
                let Some((key, val)) = header.split_once(':') else {
                    return Err(format!(
                        "{}:{line_no}: malformed metadata header `{header}` (expected `key: value`)",
                        path.display()
                    ));
                };
                let key = key.trim();
                if key.is_empty() {
                    return Err(format!(
                        "{}:{line_no}: empty metadata key in `{header}`",
                        path.display()
                    ));
                }
                meta.entry(key.to_owned())
                    .or_default()
                    .push(val.trim().to_owned());
            }

            if let Some(last) = current_file {
                files.push(last);
            }

            Ok(Self { path, meta, files })
        }

        /// Loads and parses a single fixture file from disk.
        pub fn load(path: &Path) -> Result<Self, String> {
            let text = std::fs::read_to_string(path)
                .map_err(|e| format!("failed to read fixture `{}`: {e}", path.display()))?;
            Self::parse(path, &text)
        }

        /// Loads all `*.fixture` files under `crates/mink-e2e/fixtures/<subdir>`, sorted by filename.
        pub fn load_dir(subdir: &str) -> Result<Vec<Self>, String> {
            let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("fixtures")
                .join(subdir);
            let entries = std::fs::read_dir(&dir).map_err(|e| {
                format!("failed to read fixture directory `{}`: {e}", dir.display())
            })?;
            let mut paths = Vec::new();
            for entry in entries {
                let entry = entry.map_err(|e| format!("failed to read dir entry: {e}"))?;
                let path = entry.path();
                if path.extension().and_then(|e| e.to_str()) == Some("fixture") {
                    paths.push(path);
                }
            }
            paths.sort();
            paths.into_iter().map(|p| Self::load(&p)).collect()
        }

        /// Returns the first metadata value for `key`, if present.
        pub fn meta_one(&self, key: &str) -> Option<&str> {
            self.meta.get(key)?.first().map(String::as_str)
        }

        /// Returns all metadata values for `key` (empty slice if absent).
        pub fn meta_all(&self, key: &str) -> &[String] {
            self.meta.get(key).map_or(&[], Vec::as_slice)
        }

        /// Looks up a verbatim file payload by relative path.
        pub fn file(&self, name: &str) -> Option<&str> {
            self.files
                .iter()
                .find(|(k, _)| k == name)
                .map(|(_, v)| v.as_str())
        }

        /// Validates that every key in `keys` is present with at least one non-empty value.
        pub fn validate_required_keys(&self, keys: &[&str]) -> Result<(), String> {
            for &key in keys {
                match self.meta_one(key) {
                    Some(v) if !v.is_empty() => {}
                    _ => {
                        return Err(format!(
                            "fixture `{}` is missing required metadata key `{key}`",
                            self.path.display()
                        ));
                    }
                }
            }
            Ok(())
        }

        /// Writes all fixture files into a fresh [`TempDir`], creating nested parent directories.
        pub fn materialize(&self) -> TempDir {
            let dir = TempDir::new().expect("create temp directory for fixture");
            for (rel_path, content) in &self.files {
                let full = rel_path
                    .split('/')
                    .fold(dir.path().to_path_buf(), |acc, seg| acc.join(seg));
                if let Some(parent) = full.parent() {
                    std::fs::create_dir_all(parent).unwrap_or_else(|e| {
                        panic!("failed to create directory `{}`: {e}", parent.display())
                    });
                }
                std::fs::write(&full, content)
                    .unwrap_or_else(|e| panic!("failed to write `{}`: {e}", full.display()));
            }
            dir
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixture::Fixture;

    #[test]
    fn harness_runs_scalar_and_void_functions() {
        let src = indoc! {r#"
            package main

            fn ConstI64() int { return 42 }
            fn AddOne(x int) int { return x + 1 }
            fn AddTwo(a int, b int) int { return a + b }
            fn SumFour(a int, b int, c int, d int) int { return a + b + c + d }
            fn ConstI32() i32 { return 7 }
            fn IsPositive() bool { return true }
            fn IsEven(n int) bool { return n % 2 == 0 }
            fn Half() f64 { return 2.5 }
            fn Quarter() f32 { return 0.25 }
            fn Noop() { AddOne(1) }
        "#};

        assert_eq!(run_i64(src, "ConstI64"), 42);
        assert_eq!(run_i64_1(src, "AddOne", 41), 42);
        assert_eq!(run_i64_2(src, "AddTwo", 19, 23), 42);
        assert_eq!(run_i64_args(src, "SumFour", &[1, 2, 3, 4]), 10);
        assert_eq!(run_i32(src, "ConstI32"), 7);
        assert!(run_bool(src, "IsPositive"));
        assert!(run_bool_1(src, "IsEven", 8));
        assert!(!run_bool_1(src, "IsEven", 9));
        assert!((run_f64(src, "Half") - 2.5).abs() < 1e-12);
        assert!((run_f32(src, "Quarter") - 0.25).abs() < 1e-6);
        run_void(src, "Noop");
    }

    #[test]
    fn harness_runs_multi_package_memory_and_disk() {
        let files = [
            (
                "mathx/mathx.mink",
                indoc! {r#"
                    package mathx

                    fn Double(n int) int { return n * 2 }
                "#},
            ),
            (
                "main.mink",
                indoc! {r#"
                    package main

                    import "mathx"

                    fn Run() int {
                        return mathx.Double(21)
                    }
                "#},
            ),
        ];

        assert_eq!(run_packages_i64(&files, "Run"), 42);

        let dir = write_temp_project(&files);
        let out = check_path(dir.path());
        assert!(
            !out.has_errors(),
            "disk package check failed:\n{}",
            out.render_diagnostics_plain()
        );
        let jit = compile_jit_path(dir.path());
        assert_eq!(jit.call_i64("Run"), 42);
        assert_eq!(run_path_i64(dir.path(), "Run"), 42);
    }

    #[test]
    fn harness_runs_main_with_stdout_and_args() {
        let src = indoc! {r#"
            package main

            import (
                "std/fmt"
                "std/os"
                "std/strings"
            )

            fn main() int {
                args := os.Args()
                joined := strings.Join(args, ",")
                fmt.Println("args=" + joined)
                return len(args)
            }
        "#};

        let result = run_main(src, &["mink-prog", "alpha", "beta"]);
        assert_eq!(result.exit_code, 3);
        assert_eq!(result.stdout, "args=mink-prog,alpha,beta\n");
    }

    #[test]
    fn harness_stdout_capture_is_panic_safe() {
        let panicked = catch_unwind(|| {
            let _ = run_with_stdout(|| {
                panic!("intentional inner panic");
            });
        });
        assert!(panicked.is_err(), "outer catch_unwind must observe panic");

        // Subsequent stdout capture must still succeed cleanly without mutex poisoning.
        let src = indoc! {r#"
            package main

            import "std/fmt"

            fn Emit() int {
                fmt.Println("recovered-ok")
                return 7
            }
        "#};
        let (ret, stdout) = run_fn_stdout_i64(src, "Emit");
        assert_eq!(ret, 7);
        assert_eq!(stdout, "recovered-ok\n");
    }

    #[test]
    fn harness_negative_diagnostics_and_no_ice() {
        let type_err = indoc! {r#"
            package main

            fn Bad() int {
                return "not-an-int"
            }
        "#};
        let summary = assert_compile_err(type_err);
        assert!(summary.error_count >= 1);
        assert!(summary.has_code_prefix("E02"));

        let uninit_var = indoc! {r#"
            package main

            fn Bad() int {
                var x int
                return x
            }
        "#};
        assert_diag_code(uninit_var, "E0290");

        let parse_err = indoc! {r#"
            package main

            fn Add(a, b int) int {
                return a + b
            }
        "#};
        assert_diag_contains(parse_err, "E0105");
        let _ = assert_no_ice(parse_err);

        let pkg_err = [
            (
                "secret/secret.mink",
                indoc! {r#"
                    package secret

                    fn hidden() int { return 1 }
                "#},
            ),
            (
                "main.mink",
                indoc! {r#"
                    package main

                    import "secret"

                    fn Run() int { return secret.hidden() }
                "#},
            ),
        ];
        let pkg_summary = assert_packages_err(&pkg_err);
        assert!(pkg_summary.has_code("E0261"));

        assert!(!summary.contains(""));
        assert!(
            catch_unwind(|| {
                let _ = assert_diag_code(uninit_var, "");
            })
            .is_err(),
            "assert_diag_code must reject empty codes"
        );
        assert!(
            catch_unwind(|| {
                let _ = assert_diag_contains(parse_err, "");
            })
            .is_err(),
            "assert_diag_contains must reject empty needles"
        );
        assert!(
            catch_unwind(|| {
                let _ = assert_diag_contains(parse_err, "   ");
            })
            .is_err(),
            "assert_diag_contains must reject whitespace-only needles"
        );
        assert!(
            catch_unwind(|| {
                let _ = assert_packages_diag_contains(&pkg_err, "");
            })
            .is_err(),
            "assert_packages_diag_contains must reject empty needles"
        );

        assert_eq!(panic_payload_message(Box::new("static ice")), "static ice");
        assert_eq!(
            panic_payload_message(Box::new(String::from("formatted ice"))),
            "formatted ice"
        );
        assert_eq!(
            panic_payload_message(Box::new(42usize)),
            "<non-string panic payload>"
        );
    }

    #[test]
    fn harness_aot_object_inspection_with_object_and_gimli() {
        let src = indoc! {r#"
            package main

            fn Helper(x int) int { return x + 1 }

            fn main() int {
                return Helper(41) - 42
            }
        "#};
        let obj_bytes = compile_aot_object(src);
        let info = inspect_object(&obj_bytes);

        assert!(info.is_64);
        assert_eq!(info.kind, ObjectKind::Relocatable);
        assert!(info.text_size > 0);
        assert!(info.has_section(".text") || info.has_section("__text"));
        assert!(info.has_defined_symbol("main"));
        assert!(info.has_defined_symbol("mink_fn_main"));
        assert!(info.has_defined_symbol("mink_fn_Helper"));
        assert!(info.has_undefined_symbol("mink_rt_init_args"));
    }

    #[test]
    fn harness_aot_links_executable_without_spawning() {
        let src = indoc! {r#"
            package main

            import "std/fmt"

            fn main() int {
                fmt.Println("linked-ok")
                return 0
            }
        "#};
        let linked = assert_aot_links(src);
        assert!(linked.size_bytes > 0);
        assert!(linked.is_executable_mode);
        assert!(linked.object_info.is_64);
        assert!(linked.object_info.text_size > 0);
        assert!(matches!(
            linked.object_info.kind,
            ObjectKind::Executable | ObjectKind::Dynamic
        ));
    }

    #[test]
    fn harness_runtime_stats_and_gc_tuning() {
        let src = indoc! {r#"
            package main

            import "std/time"

            fn Work() int {
                ch := make(chan int, 1)
                local := []int{10, 20}
                tag := "mi" + "nk"
                go fn() {
                    t := time.After(5)
                    <-t
                    xs := []int{1, 2, 3, 4}
                    ch <- len(xs)
                }()
                gc()
                match <-ch {
                    Some(v) => { return v + local[0] + len(tag) }
                    None => { return -1 }
                }
            }
        "#};

        let before_sched = sched_stats();
        let before_gc = gc_stats();
        let before_timer = timer_stats();

        let (ret, before_alloc, alloc_after) = with_gc_tuning(50, 16 * 1024, || {
            let before_alloc = thread_alloc_stats();
            let r = run_i64(src, "Work");
            (r, before_alloc, thread_alloc_stats())
        });

        let after_sched =
            wait_for_sched_completed(before_sched.total_completed + 1, Duration::from_millis(500));
        let after_gc = gc_stats();
        let after_timer =
            wait_for_timers_fired(before_timer.total_fired + 1, Duration::from_millis(500));

        // v=4, local[0]=10, len(tag)=4 => 18
        assert_eq!(ret, 18);
        assert!(
            alloc_after.alloc_count > before_alloc.alloc_count,
            "expected calling-thread heap alloc_count to increase, before={before_alloc:?} after={alloc_after:?}"
        );
        assert!(
            alloc_after.bytes_allocated > before_alloc.bytes_allocated,
            "expected calling-thread heap bytes_allocated to increase, before={before_alloc:?} after={alloc_after:?}"
        );
        assert!(
            after_sched.total_spawned > before_sched.total_spawned,
            "expected total_spawned to increase, before={before_sched:?} after={after_sched:?}"
        );
        assert!(
            after_sched.total_completed > before_sched.total_completed,
            "expected total_completed to increase, before={before_sched:?} after={after_sched:?}"
        );
        assert!(
            after_gc.collections > before_gc.collections,
            "expected GC collections to increase, before={before_gc:?} after={after_gc:?}"
        );
        assert!(
            after_timer.total_fired > before_timer.total_fired,
            "expected fired timers to increase, before={before_timer:?} after={after_timer:?}"
        );

        // Verify bounded polling helpers return immediately when timeout is zero and target is unreachable.
        let instant_sched = wait_for_sched_completed(u64::MAX, Duration::ZERO);
        assert!(instant_sched.total_completed >= after_sched.total_completed);
        let instant_timer = wait_for_timers_fired(u64::MAX, Duration::ZERO);
        assert!(instant_timer.total_fired >= after_timer.total_fired);
    }

    #[test]
    fn harness_fixture_parser_and_materialize() {
        let raw = indoc! {r#"
            # Leading comment
            id: sample_fixture
            feature: F21
            tier: 1
            tag: alpha
            tag: beta

            --- file: sub/input.mink ---
            package main

            // Keep comments and backticks `raw`
            fn main() {}
            --- file: expected.mink ---
            package main

            fn main() {}
        "#};

        let fx = Fixture::parse("sample.fixture", raw).expect("parse valid fixture");
        fx.validate_required_keys(&["id", "feature", "tier"])
            .expect("required keys present");
        assert_eq!(fx.meta_one("id"), Some("sample_fixture"));
        assert_eq!(fx.meta_all("tag"), &["alpha", "beta"]);
        assert!(
            fx.file("sub/input.mink")
                .expect("input file")
                .contains("`raw`")
        );
        assert!(fx.file("expected.mink").is_some());

        let tmp = fx.materialize();
        let on_disk = std::fs::read_to_string(tmp.path().join("sub/input.mink"))
            .expect("materialized nested file exists");
        assert_eq!(on_disk, fx.file("sub/input.mink").unwrap());

        // Positive edge-case sanity: valid dot-prefixed filenames, `..` inside a filename,
        // and non-header `--- file: ...` body lines must NOT be over-rejected.
        let edge_ok = Fixture::parse(
            "edge_ok.fixture",
            "id: ok\n--- file: .keep ---\n--- file: not a closed header\n--- file: sub/foo..bar.mink ---\npackage sub\n",
        )
        .expect("valid dotfile and non-header body line should parse");
        assert_eq!(
            edge_ok.file(".keep"),
            Some("--- file: not a closed header\n")
        );
        assert_eq!(edge_ok.file("sub/foo..bar.mink"), Some("package sub\n"));
        let edge_tmp = edge_ok.materialize();
        assert!(edge_tmp.path().join(".keep").is_file());
        assert!(edge_tmp.path().join("sub").join("foo..bar.mink").is_file());

        // Negative cases: malformed headers, overlapping empty delimiters, duplicates,
        // path traversal, Windows separators/prefixes/ADS, NUL/control bytes, and
        // file-vs-directory prefix collisions must ALL return `Err(...)` without panicking.
        let invalid_cases = [
            ("missing_colon", "no_colon_here\n"),
            ("empty_key", ": value\n"),
            ("overlap_delim_top", "--- file: ---\n"),
            ("overlap_delim_eof", "--- file: ---"),
            ("overlap_delim_crlf", "--- file: ---\r\n"),
            ("overlap_delim_trailing_ws", "--- file: --- \n"),
            (
                "overlap_delim_in_body",
                "id: x\n--- file: a.mink ---\nok\n--- file: ---\n",
            ),
            ("empty_filename_two_spaces", "id: x\n--- file:  ---\n"),
            ("empty_filename_spaces", "id: x\n--- file:    ---\n"),
            ("empty_filename_tab", "id: x\n--- file: \t ---\n"),
            (
                "dup_exact",
                "id: x\n--- file: a.mink ---\na\n--- file: a.mink ---\nb\n",
            ),
            (
                "dup_trimmed_ws",
                "id: x\n--- file: a.mink ---\na\n--- file:  a.mink  ---\nb\n",
            ),
            ("curdir_dot", "id: x\n--- file: . ---\na\n"),
            ("curdir_prefix", "id: x\n--- file: ./a.mink ---\na\n"),
            ("curdir_mid", "id: x\n--- file: sub/./a.mink ---\na\n"),
            ("curdir_trailing", "id: x\n--- file: sub/. ---\na\n"),
            (
                "curdir_dup_bypass",
                "id: x\n--- file: ./a.mink ---\nfirst\n--- file: a.mink ---\nsecond\n",
            ),
            ("parentdir_bare", "id: x\n--- file: .. ---\na\n"),
            ("parentdir_escape", "id: x\n--- file: ../evil.mink ---\na\n"),
            (
                "parentdir_mid",
                "id: x\n--- file: sub/../evil.mink ---\na\n",
            ),
            ("parentdir_trailing", "id: x\n--- file: sub/.. ---\na\n"),
            ("leading_slash", "id: x\n--- file: /abs.mink ---\na\n"),
            ("root_slash", "id: x\n--- file: / ---\na\n"),
            ("trailing_slash", "id: x\n--- file: sub/ ---\na\n"),
            (
                "empty_segment_double_slash",
                "id: x\n--- file: sub//a.mink ---\na\n",
            ),
            (
                "double_slash_dup_bypass",
                "id: x\n--- file: sub//a.mink ---\nfirst\n--- file: sub/a.mink ---\nsecond\n",
            ),
            (
                "backslash_escape",
                "id: x\n--- file: ..\\escape.mink ---\na\n",
            ),
            (
                "backslash_nested_escape",
                "id: x\n--- file: sub\\..\\..\\escape.mink ---\na\n",
            ),
            ("backslash_subdir", "id: x\n--- file: sub\\a.mink ---\na\n"),
            ("backslash_leading", "id: x\n--- file: \\abs.mink ---\na\n"),
            (
                "windows_drive_backslash",
                "id: x\n--- file: C:\\evil.mink ---\na\n",
            ),
            (
                "windows_drive_slash",
                "id: x\n--- file: C:/evil.mink ---\na\n",
            ),
            ("windows_drive_rel", "id: x\n--- file: C:evil.mink ---\na\n"),
            ("colon_ads", "id: x\n--- file: a.mink:stream ---\na\n"),
            ("nul_byte", "id: x\n--- file: a\0b.mink ---\na\n"),
            ("embedded_cr", "id: x\n--- file: a\rb.mink ---\na\n"),
            (
                "file_dir_conflict_file_first",
                "id: x\n--- file: sub ---\na\n--- file: sub/a.mink ---\nb\n",
            ),
            (
                "file_dir_conflict_dir_first",
                "id: x\n--- file: sub/a.mink ---\nb\n--- file: sub ---\na\n",
            ),
        ];

        for (case_name, input) in invalid_cases {
            assert!(
                Fixture::parse(format!("{case_name}.fixture"), input).is_err(),
                "expected Fixture::parse to reject malformed fixture case `{case_name}`"
            );
        }
    }

    fn build_synthetic_elf64_dwarf5_rela_object() -> (Vec<u8>, usize) {
        use object::elf;

        fn pad8(buf: &mut Vec<u8>) {
            while !buf.len().is_multiple_of(8) {
                buf.push(0);
            }
        }
        struct Shdr {
            name: u32,
            sh_type: u32,
            flags: u64,
            offset: u64,
            size: u64,
            link: u32,
            info: u32,
            align: u64,
            entsize: u64,
        }
        fn push_shdr(out: &mut Vec<u8>, s: Shdr) {
            out.extend_from_slice(&s.name.to_le_bytes());
            out.extend_from_slice(&s.sh_type.to_le_bytes());
            out.extend_from_slice(&s.flags.to_le_bytes());
            out.extend_from_slice(&0u64.to_le_bytes()); // sh_addr
            out.extend_from_slice(&s.offset.to_le_bytes());
            out.extend_from_slice(&s.size.to_le_bytes());
            out.extend_from_slice(&s.link.to_le_bytes());
            out.extend_from_slice(&s.info.to_le_bytes());
            out.extend_from_slice(&s.align.to_le_bytes());
            out.extend_from_slice(&s.entsize.to_le_bytes());
        }
        fn push_sym(
            out: &mut Vec<u8>,
            name: u32,
            bind: u8,
            sym_type: u8,
            shndx: u16,
            value: u64,
            size: u64,
        ) {
            out.extend_from_slice(&name.to_le_bytes());
            out.push((bind << 4) | (sym_type & 0x0f));
            out.push(0); // STV_DEFAULT
            out.extend_from_slice(&shndx.to_le_bytes());
            out.extend_from_slice(&value.to_le_bytes());
            out.extend_from_slice(&size.to_le_bytes());
        }
        fn push_rela(out: &mut Vec<u8>, offset: u64, sym: u32, r_type: u32, addend: i64) {
            let r_info = (u64::from(sym) << 32) | u64::from(r_type);
            out.extend_from_slice(&offset.to_le_bytes());
            out.extend_from_slice(&r_info.to_le_bytes());
            out.extend_from_slice(&addend.to_le_bytes());
        }

        // String tables with decoy strings at offset 0 so unrelocated reads fail loudly.
        let debug_str = b"decoy_str\0reloc_cu.mink\0RelocFn\0".to_vec();
        let cu_name_off: i64 = 10;
        let fn_name_off: i64 = 24;

        let debug_line_str = b"decoy_dir\0reloc_line.mink\0".to_vec();
        let line_file_off: i64 = 10;

        // .debug_abbrev padded by 4 bytes to verify non-zero debug_abbrev_offset relocation.
        let abbrev_off: i64 = 4;
        let debug_abbrev = vec![
            0,
            0,
            0,
            0, // padding
            // Abbrev 1: DW_TAG_compile_unit (children = yes)
            1,
            gimli::DW_TAG_compile_unit.0 as u8,
            gimli::DW_CHILDREN_yes.0,
            gimli::DW_AT_name.0 as u8,
            gimli::DW_FORM_strp.0 as u8,
            gimli::DW_AT_stmt_list.0 as u8,
            gimli::DW_FORM_sec_offset.0 as u8,
            0,
            0,
            // Abbrev 2: DW_TAG_subprogram (children = no)
            2,
            gimli::DW_TAG_subprogram.0 as u8,
            gimli::DW_CHILDREN_no.0,
            gimli::DW_AT_name.0 as u8,
            gimli::DW_FORM_strp.0 as u8,
            gimli::DW_AT_low_pc.0 as u8,
            gimli::DW_FORM_addr.0 as u8,
            0,
            0,
            0, // end of abbrev table
        ];

        // .debug_line (DWARF v5) padded by 8 bytes to verify non-zero DW_AT_stmt_list relocation.
        let stmt_list_off: i64 = 8;
        let mut debug_line = vec![0u8; stmt_list_off as usize];
        let line_unit_len_pos = debug_line.len();
        debug_line.extend_from_slice(&0u32.to_le_bytes()); // unit_length placeholder
        debug_line.extend_from_slice(&5u16.to_le_bytes()); // DWARF v5
        debug_line.push(8); // address_size
        debug_line.push(0); // segment_selector_size
        let line_hdr_len_pos = debug_line.len();
        debug_line.extend_from_slice(&0u32.to_le_bytes()); // header_length placeholder
        let line_hdr_body_start = debug_line.len();
        debug_line.extend_from_slice(&[
            1,            // minimum_instruction_length
            1,            // maximum_operations_per_instruction
            1,            // default_is_stmt
            (-5i8) as u8, // line_base
            14,           // line_range
            13,           // opcode_base
            0,
            1,
            1,
            1,
            1,
            0,
            0,
            0,
            1,
            0,
            0,
            1, // standard_opcode_lengths
            // directory_entry_format (1 entry: DW_LNCT_path / DW_FORM_line_strp)
            1,
            gimli::DW_LNCT_path.0 as u8,
            gimli::DW_FORM_line_strp.0 as u8,
            1, // directories_count = 1
        ]);
        debug_line.extend_from_slice(&0u32.to_le_bytes()); // dir[0] = "decoy_dir"
        debug_line.extend_from_slice(&[
            // file_name_entry_format (1 entry: DW_LNCT_path / DW_FORM_line_strp)
            1,
            gimli::DW_LNCT_path.0 as u8,
            gimli::DW_FORM_line_strp.0 as u8,
            1, // file_names_count = 1
        ]);
        let line_file_reloc_off = debug_line.len() as u64;
        debug_line.extend_from_slice(&0u32.to_le_bytes()); // raw 0 -> relocated to line_file_off
        let line_hdr_len = (debug_line.len() - line_hdr_body_start) as u32;
        debug_line[line_hdr_len_pos..line_hdr_len_pos + 4]
            .copy_from_slice(&line_hdr_len.to_le_bytes());
        // Line program opcodes: set_address, set_file(0), line 12 (copy), line 62 (end_sequence)
        debug_line.extend_from_slice(&[0x00, 0x09, gimli::DW_LNE_set_address.0]);
        let line_addr_reloc_off = debug_line.len() as u64;
        debug_line.extend_from_slice(&0u64.to_le_bytes()); // raw 0 -> relocated to mink_fn_Reloc+4
        debug_line.extend_from_slice(&[
            gimli::DW_LNS_set_file.0,
            0, // DWARF v5 0-based file_names[0]
            gimli::DW_LNS_advance_line.0,
            11, // initial line 1 + 11 = 12 (1-byte positive SLEB128)
            gimli::DW_LNS_copy.0,
            gimli::DW_LNS_advance_line.0,
            50, // 12 + 50 = 62 (must be filtered out as end_sequence!)
            0x00,
            0x01,
            gimli::DW_LNE_end_sequence.0,
        ]);
        let line_unit_len = (debug_line.len() - line_unit_len_pos - 4) as u32;
        debug_line[line_unit_len_pos..line_unit_len_pos + 4]
            .copy_from_slice(&line_unit_len.to_le_bytes());

        // .debug_info (DWARF v5) with all relocatable slots zeroed in raw bytes.
        let mut debug_info = Vec::new();
        debug_info.extend_from_slice(&0u32.to_le_bytes()); // unit_length placeholder
        debug_info.extend_from_slice(&5u16.to_le_bytes()); // DWARF v5
        debug_info.push(gimli::DW_UT_compile.0);
        debug_info.push(8); // address_size
        let info_abbrev_reloc_off = debug_info.len() as u64;
        debug_info.extend_from_slice(&0u32.to_le_bytes()); // raw 0 -> abbrev_off
        debug_info.push(1); // CU abbrev code
        let info_cu_name_reloc_off = debug_info.len() as u64;
        debug_info.extend_from_slice(&0u32.to_le_bytes()); // raw 0 -> cu_name_off
        let info_stmt_list_reloc_off = debug_info.len() as u64;
        debug_info.extend_from_slice(&0u32.to_le_bytes()); // raw 0 -> stmt_list_off
        debug_info.push(2); // Subprogram abbrev code
        let info_fn_name_reloc_off = debug_info.len() as u64;
        debug_info.extend_from_slice(&0u32.to_le_bytes()); // raw 0 -> fn_name_off
        let info_fn_low_pc_reloc_off = debug_info.len();
        debug_info.extend_from_slice(&0u64.to_le_bytes()); // raw 0 -> mink_fn_Reloc (0x40) + 4
        debug_info.push(0); // end of CU children
        let info_unit_len = (debug_info.len() - 4) as u32;
        debug_info[0..4].copy_from_slice(&info_unit_len.to_le_bytes());

        // Section indices:
        // 0: NULL, 1: .text, 2: .debug_abbrev, 3: .debug_str, 4: .debug_line_str,
        // 5: .debug_line, 6: .debug_info, 7: .symtab, 8: .strtab,
        // 9: .rela.debug_info, 10: .rela.debug_line, 11: .shstrtab
        let text_data = vec![0x90u8; 80];
        let strtab = b"\0mink_fn_Reloc\0".to_vec();
        let mut symtab = Vec::new();
        push_sym(&mut symtab, 0, 0, 0, 0, 0, 0); // 0: NULL
        push_sym(
            &mut symtab,
            0,
            elf::STB_LOCAL.0,
            elf::STT_SECTION.0,
            1,
            0,
            0,
        ); // 1: .text
        push_sym(
            &mut symtab,
            0,
            elf::STB_LOCAL.0,
            elf::STT_SECTION.0,
            2,
            0,
            0,
        ); // 2: .debug_abbrev
        push_sym(
            &mut symtab,
            0,
            elf::STB_LOCAL.0,
            elf::STT_SECTION.0,
            3,
            0,
            0,
        ); // 3: .debug_str
        push_sym(
            &mut symtab,
            0,
            elf::STB_LOCAL.0,
            elf::STT_SECTION.0,
            4,
            0,
            0,
        ); // 4: .debug_line_str
        push_sym(
            &mut symtab,
            0,
            elf::STB_LOCAL.0,
            elf::STT_SECTION.0,
            5,
            0,
            0,
        ); // 5: .debug_line
        push_sym(
            &mut symtab,
            1,
            elf::STB_GLOBAL.0,
            elf::STT_FUNC.0,
            1,
            0x40,
            16,
        ); // 6: mink_fn_Reloc

        let mut rela_info = Vec::new();
        push_rela(
            &mut rela_info,
            info_abbrev_reloc_off,
            2,
            elf::R_X86_64_32.0,
            abbrev_off,
        );
        push_rela(
            &mut rela_info,
            info_cu_name_reloc_off,
            3,
            elf::R_X86_64_32.0,
            cu_name_off,
        );
        push_rela(
            &mut rela_info,
            info_stmt_list_reloc_off,
            5,
            elf::R_X86_64_32.0,
            stmt_list_off,
        );
        push_rela(
            &mut rela_info,
            info_fn_name_reloc_off,
            3,
            elf::R_X86_64_32.0,
            fn_name_off,
        );
        push_rela(
            &mut rela_info,
            info_fn_low_pc_reloc_off as u64,
            6,
            elf::R_X86_64_64.0,
            4,
        );

        let mut rela_line = Vec::new();
        push_rela(
            &mut rela_line,
            line_file_reloc_off,
            4,
            elf::R_X86_64_32.0,
            line_file_off,
        );
        push_rela(
            &mut rela_line,
            line_addr_reloc_off,
            6,
            elf::R_X86_64_64.0,
            4,
        );

        let mut shstrtab = vec![0u8];
        let mut add_shname = |s: &str| -> u32 {
            let off = shstrtab.len() as u32;
            shstrtab.extend_from_slice(s.as_bytes());
            shstrtab.push(0);
            off
        };
        let n_text = add_shname(".text");
        let n_abbrev = add_shname(".debug_abbrev");
        let n_str = add_shname(".debug_str");
        let n_line_str = add_shname(".debug_line_str");
        let n_line = add_shname(".debug_line");
        let n_info = add_shname(".debug_info");
        let n_symtab = add_shname(".symtab");
        let n_strtab = add_shname(".strtab");
        let n_rela_info = add_shname(".rela.debug_info");
        let n_rela_line = add_shname(".rela.debug_line");
        let n_shstrtab = add_shname(".shstrtab");

        let mut out = vec![0u8; 64]; // reserve ELF64 header
        let mut append_sec = |data: &[u8]| -> (u64, u64) {
            pad8(&mut out);
            let off = out.len() as u64;
            out.extend_from_slice(data);
            (off, data.len() as u64)
        };
        let (off_text, sz_text) = append_sec(&text_data);
        let (off_abbrev, sz_abbrev) = append_sec(&debug_abbrev);
        let (off_str, sz_str) = append_sec(&debug_str);
        let (off_line_str, sz_line_str) = append_sec(&debug_line_str);
        let (off_line, sz_line) = append_sec(&debug_line);
        let (off_info, sz_info) = append_sec(&debug_info);
        let (off_symtab, sz_symtab) = append_sec(&symtab);
        let (off_strtab, sz_strtab) = append_sec(&strtab);
        let (off_rela_info, sz_rela_info) = append_sec(&rela_info);
        let (off_rela_line, sz_rela_line) = append_sec(&rela_line);
        let (off_shstrtab, sz_shstrtab) = append_sec(&shstrtab);

        pad8(&mut out);
        let shoff = out.len() as u64;
        push_shdr(
            &mut out,
            Shdr {
                name: 0,
                sh_type: elf::SHT_NULL.0,
                flags: 0,
                offset: 0,
                size: 0,
                link: 0,
                info: 0,
                align: 0,
                entsize: 0,
            },
        );
        push_shdr(
            &mut out,
            Shdr {
                name: n_text,
                sh_type: elf::SHT_PROGBITS.0,
                flags: elf::SHF_ALLOC.0 | elf::SHF_EXECINSTR.0,
                offset: off_text,
                size: sz_text,
                link: 0,
                info: 0,
                align: 16,
                entsize: 0,
            },
        );
        push_shdr(
            &mut out,
            Shdr {
                name: n_abbrev,
                sh_type: elf::SHT_PROGBITS.0,
                flags: 0,
                offset: off_abbrev,
                size: sz_abbrev,
                link: 0,
                info: 0,
                align: 1,
                entsize: 0,
            },
        );
        push_shdr(
            &mut out,
            Shdr {
                name: n_str,
                sh_type: elf::SHT_PROGBITS.0,
                flags: elf::SHF_STRINGS.0,
                offset: off_str,
                size: sz_str,
                link: 0,
                info: 0,
                align: 1,
                entsize: 1,
            },
        );
        push_shdr(
            &mut out,
            Shdr {
                name: n_line_str,
                sh_type: elf::SHT_PROGBITS.0,
                flags: elf::SHF_STRINGS.0,
                offset: off_line_str,
                size: sz_line_str,
                link: 0,
                info: 0,
                align: 1,
                entsize: 1,
            },
        );
        push_shdr(
            &mut out,
            Shdr {
                name: n_line,
                sh_type: elf::SHT_PROGBITS.0,
                flags: 0,
                offset: off_line,
                size: sz_line,
                link: 0,
                info: 0,
                align: 1,
                entsize: 0,
            },
        );
        push_shdr(
            &mut out,
            Shdr {
                name: n_info,
                sh_type: elf::SHT_PROGBITS.0,
                flags: 0,
                offset: off_info,
                size: sz_info,
                link: 0,
                info: 0,
                align: 1,
                entsize: 0,
            },
        );
        push_shdr(
            &mut out,
            Shdr {
                name: n_symtab,
                sh_type: elf::SHT_SYMTAB.0,
                flags: 0,
                offset: off_symtab,
                size: sz_symtab,
                link: 8, // .strtab
                info: 6, // first global symbol index
                align: 8,
                entsize: 24,
            },
        );
        push_shdr(
            &mut out,
            Shdr {
                name: n_strtab,
                sh_type: elf::SHT_STRTAB.0,
                flags: 0,
                offset: off_strtab,
                size: sz_strtab,
                link: 0,
                info: 0,
                align: 1,
                entsize: 0,
            },
        );
        push_shdr(
            &mut out,
            Shdr {
                name: n_rela_info,
                sh_type: elf::SHT_RELA.0,
                flags: 0,
                offset: off_rela_info,
                size: sz_rela_info,
                link: 7, // .symtab
                info: 6, // target: .debug_info
                align: 8,
                entsize: 24,
            },
        );
        push_shdr(
            &mut out,
            Shdr {
                name: n_rela_line,
                sh_type: elf::SHT_RELA.0,
                flags: 0,
                offset: off_rela_line,
                size: sz_rela_line,
                link: 7, // .symtab
                info: 5, // target: .debug_line
                align: 8,
                entsize: 24,
            },
        );
        push_shdr(
            &mut out,
            Shdr {
                name: n_shstrtab,
                sh_type: elf::SHT_STRTAB.0,
                flags: 0,
                offset: off_shstrtab,
                size: sz_shstrtab,
                link: 0,
                info: 0,
                align: 1,
                entsize: 0,
            },
        );

        // Fill ELF64 file header (64 bytes).
        let mut ehdr = Vec::with_capacity(64);
        ehdr.extend_from_slice(&elf::ELFMAG);
        ehdr.extend_from_slice(&[elf::ELFCLASS64.0, elf::ELFDATA2LSB.0, 1, 0]);
        ehdr.extend_from_slice(&[0u8; 8]);
        ehdr.extend_from_slice(&elf::ET_REL.0.to_le_bytes());
        ehdr.extend_from_slice(&elf::EM_X86_64.0.to_le_bytes());
        ehdr.extend_from_slice(&1u32.to_le_bytes()); // EV_CURRENT
        ehdr.extend_from_slice(&0u64.to_le_bytes()); // e_entry
        ehdr.extend_from_slice(&0u64.to_le_bytes()); // e_phoff
        ehdr.extend_from_slice(&shoff.to_le_bytes()); // e_shoff
        ehdr.extend_from_slice(&0u32.to_le_bytes()); // e_flags
        ehdr.extend_from_slice(&64u16.to_le_bytes()); // e_ehsize
        ehdr.extend_from_slice(&0u16.to_le_bytes()); // e_phentsize
        ehdr.extend_from_slice(&0u16.to_le_bytes()); // e_phnum
        ehdr.extend_from_slice(&64u16.to_le_bytes()); // e_shentsize
        ehdr.extend_from_slice(&12u16.to_le_bytes()); // e_shnum
        ehdr.extend_from_slice(&11u16.to_le_bytes()); // e_shstrndx (.shstrtab)
        out[0..64].copy_from_slice(&ehdr);

        (out, info_fn_low_pc_reloc_off)
    }

    fn build_synthetic_macho64_dwarf4_object() -> Vec<u8> {
        use object::macho;

        fn fixed_name(s: &str) -> [u8; 16] {
            let mut buf = [0u8; 16];
            let b = s.as_bytes();
            buf[..b.len()].copy_from_slice(b);
            buf
        }
        fn push_macho_sec_reloc(out: &mut Vec<u8>, r_address: u32, sec_ordinal: u32, r_length: u8) {
            let r_word1 = (sec_ordinal & 0x00ff_ffff)
                | (u32::from(r_length & 0x3) << 25)
                | (u32::from(macho::X86_64_RELOC_UNSIGNED.0) << 28);
            out.extend_from_slice(&r_address.to_le_bytes());
            out.extend_from_slice(&r_word1.to_le_bytes());
        }

        let text_data = vec![0x90u8; 16];
        let debug_abbrev = vec![
            // Abbrev 1: DW_TAG_compile_unit (children = yes)
            1,
            gimli::DW_TAG_compile_unit.0 as u8,
            gimli::DW_CHILDREN_yes.0,
            gimli::DW_AT_name.0 as u8,
            gimli::DW_FORM_strp.0 as u8,
            gimli::DW_AT_stmt_list.0 as u8,
            gimli::DW_FORM_sec_offset.0 as u8,
            0,
            0,
            // Abbrev 2: DW_TAG_subprogram (children = no)
            2,
            gimli::DW_TAG_subprogram.0 as u8,
            gimli::DW_CHILDREN_no.0,
            gimli::DW_AT_name.0 as u8,
            gimli::DW_FORM_strp.0 as u8,
            0,
            0,
            0,
        ];
        let debug_str = b"decoy_macho\0macho_cu.mink\0MachoSubprog\0".to_vec();
        let cu_str_off: u32 = 12;
        let fn_str_off: u32 = 26;

        // DWARF v4 __debug_line with line 7 (real) and line 57 (end_sequence, must be filtered).
        let mut debug_line = Vec::new();
        debug_line.extend_from_slice(&0u32.to_le_bytes()); // unit_length placeholder
        debug_line.extend_from_slice(&4u16.to_le_bytes()); // DWARF v4
        let hdr_len_pos = debug_line.len();
        debug_line.extend_from_slice(&0u32.to_le_bytes()); // header_length placeholder
        let hdr_start = debug_line.len();
        debug_line.extend_from_slice(&[
            1,            // minimum_instruction_length
            1,            // maximum_operations_per_instruction
            1,            // default_is_stmt
            (-5i8) as u8, // line_base
            14,           // line_range
            13,           // opcode_base
            0,
            1,
            1,
            1,
            1,
            0,
            0,
            0,
            1,
            0,
            0,
            1, // standard_opcode_lengths
            0, // empty include_directories
        ]);
        debug_line.extend_from_slice(b"macho_src.mink\0");
        debug_line.extend_from_slice(&[0, 0, 0, 0]); // dir_idx=0, mtime=0, size=0, end of files
        let hdr_len = (debug_line.len() - hdr_start) as u32;
        debug_line[hdr_len_pos..hdr_len_pos + 4].copy_from_slice(&hdr_len.to_le_bytes());
        debug_line.extend_from_slice(&[
            gimli::DW_LNS_advance_line.0,
            6, // initial line 1 + 6 = 7
            gimli::DW_LNS_copy.0,
            gimli::DW_LNS_advance_line.0,
            50, // 7 + 50 = 57 (end_sequence -> filtered out)
            0x00,
            0x01,
            gimli::DW_LNE_end_sequence.0,
        ]);
        let unit_len = (debug_line.len() - 4) as u32;
        debug_line[0..4].copy_from_slice(&unit_len.to_le_bytes());

        // DWARF v4 __debug_info with implicit-addend offsets + Mach-O section-relative relocations
        // targeting __debug_str (ordinal 3) and __debug_line (ordinal 4) which have NON-ZERO addr!
        let mut debug_info = Vec::new();
        debug_info.extend_from_slice(&0u32.to_le_bytes()); // unit_length placeholder
        debug_info.extend_from_slice(&4u16.to_le_bytes()); // DWARF v4
        debug_info.extend_from_slice(&0u32.to_le_bytes()); // debug_abbrev_offset = 0
        debug_info.push(8); // address_size
        debug_info.push(1); // CU abbrev code
        let cu_name_reloc_off = debug_info.len() as u32;
        debug_info.extend_from_slice(&cu_str_off.to_le_bytes()); // implicit addend = 12
        let stmt_list_reloc_off = debug_info.len() as u32;
        debug_info.extend_from_slice(&0u32.to_le_bytes()); // implicit addend = 0
        debug_info.push(2); // Subprogram abbrev code
        let fn_name_reloc_off = debug_info.len() as u32;
        debug_info.extend_from_slice(&fn_str_off.to_le_bytes()); // implicit addend = 26
        debug_info.push(0); // end of CU children
        let info_len = (debug_info.len() - 4) as u32;
        debug_info[0..4].copy_from_slice(&info_len.to_le_bytes());

        let mut info_relocs = Vec::new();
        push_macho_sec_reloc(&mut info_relocs, cu_name_reloc_off, 3, 2); // -> __debug_str (32-bit)
        push_macho_sec_reloc(&mut info_relocs, stmt_list_reloc_off, 4, 2); // -> __debug_line (32-bit)
        push_macho_sec_reloc(&mut info_relocs, fn_name_reloc_off, 3, 2); // -> __debug_str (32-bit)

        // Minimal valid 20-byte __eh_frame CIE (version 1) + zero-length terminator.
        let eh_frame: Vec<u8> = vec![
            12, 0, 0, 0, // length = 12
            0, 0, 0, 0,    // CIE_id = 0
            1,    // version = 1
            0,    // augmentation = ""
            1,    // code_alignment_factor = 1
            0x78, // data_alignment_factor = -8
            16,   // return_address_register = 16
            0, 0, 0, // 3x DW_CFA_nop
            0, 0, 0, 0, // terminator
        ];

        struct MachoSec<'a> {
            sectname: &'a str,
            segname: &'a str,
            data: &'a [u8],
            flags: u32,
            relocs: &'a [u8],
        }

        // Sections (1-based ordinals 1..=6):
        let sections = [
            MachoSec {
                sectname: "__text",
                segname: "__TEXT",
                data: &text_data,
                flags: 0x8000_0000,
                relocs: &[],
            },
            MachoSec {
                sectname: "__debug_abbrev",
                segname: "__DWARF",
                data: &debug_abbrev,
                flags: macho::S_ATTR_DEBUG.0,
                relocs: &[],
            },
            MachoSec {
                sectname: "__debug_str",
                segname: "__DWARF",
                data: &debug_str,
                flags: macho::S_ATTR_DEBUG.0,
                relocs: &[],
            },
            MachoSec {
                sectname: "__debug_line",
                segname: "__DWARF",
                data: &debug_line,
                flags: macho::S_ATTR_DEBUG.0,
                relocs: &[],
            },
            MachoSec {
                sectname: "__debug_info",
                segname: "__DWARF",
                data: &debug_info,
                flags: macho::S_ATTR_DEBUG.0,
                relocs: &info_relocs,
            },
            MachoSec {
                sectname: "__eh_frame",
                segname: "__TEXT",
                data: &eh_frame,
                flags: 0,
                relocs: &[],
            },
        ];

        let nsects = sections.len() as u32;
        let sizeofcmds = 72u32 + 80u32 * nsects;
        let seg_fileoff = 32u64 + u64::from(sizeofcmds);

        let mut sec_addrs = Vec::with_capacity(sections.len());
        let mut cursor = 0u64;
        for sec in &sections {
            sec_addrs.push(cursor);
            cursor += sec.data.len() as u64;
        }
        let seg_size = cursor;
        let reloc_base = (seg_fileoff + seg_size) as u32;

        let mut out = Vec::new();
        // MachHeader64 (32 bytes, little-endian magic 0xfeed_facf -> [cf, fa, ed, fe])
        out.extend_from_slice(&macho::MH_MAGIC_64.to_le_bytes());
        out.extend_from_slice(&macho::CPU_TYPE_X86_64.0.to_le_bytes());
        out.extend_from_slice(&macho::CPU_SUBTYPE_X86_64_ALL.0.to_le_bytes());
        out.extend_from_slice(&macho::MH_OBJECT.0.to_le_bytes());
        out.extend_from_slice(&1u32.to_le_bytes()); // ncmds
        out.extend_from_slice(&sizeofcmds.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes()); // flags
        out.extend_from_slice(&0u32.to_le_bytes()); // reserved

        // SegmentCommand64 (72 bytes)
        out.extend_from_slice(&macho::LC_SEGMENT_64.0.to_le_bytes());
        out.extend_from_slice(&sizeofcmds.to_le_bytes());
        out.extend_from_slice(&[0u8; 16]); // segname = ""
        out.extend_from_slice(&0u64.to_le_bytes()); // vmaddr
        out.extend_from_slice(&seg_size.to_le_bytes()); // vmsize
        out.extend_from_slice(&seg_fileoff.to_le_bytes()); // fileoff
        out.extend_from_slice(&seg_size.to_le_bytes()); // filesize
        out.extend_from_slice(&7u32.to_le_bytes()); // maxprot
        out.extend_from_slice(&7u32.to_le_bytes()); // initprot
        out.extend_from_slice(&nsects.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes()); // flags

        // Section64 headers (80 bytes each)
        let mut reloc_cursor = reloc_base;
        for (i, sec) in sections.iter().enumerate() {
            let nreloc = (sec.relocs.len() / 8) as u32;
            let reloff = if nreloc > 0 { reloc_cursor } else { 0 };
            reloc_cursor += sec.relocs.len() as u32;
            out.extend_from_slice(&fixed_name(sec.sectname));
            out.extend_from_slice(&fixed_name(sec.segname));
            out.extend_from_slice(&sec_addrs[i].to_le_bytes());
            out.extend_from_slice(&(sec.data.len() as u64).to_le_bytes());
            out.extend_from_slice(&((seg_fileoff + sec_addrs[i]) as u32).to_le_bytes());
            out.extend_from_slice(&0u32.to_le_bytes()); // align
            out.extend_from_slice(&reloff.to_le_bytes());
            out.extend_from_slice(&nreloc.to_le_bytes());
            out.extend_from_slice(&sec.flags.to_le_bytes());
            out.extend_from_slice(&0u32.to_le_bytes()); // reserved1
            out.extend_from_slice(&0u32.to_le_bytes()); // reserved2
            out.extend_from_slice(&0u32.to_le_bytes()); // reserved3
        }

        // Section payloads followed by relocation entries
        for sec in &sections {
            out.extend_from_slice(sec.data);
        }
        for sec in &sections {
            out.extend_from_slice(sec.relocs);
        }
        out
    }

    #[test]
    fn harness_inspect_object_applies_dwarf_relocations_and_handles_macho() {
        // 1. ELF64 relocatable DWARF v5 with SHT_RELA explicit addends + end_sequence filtering
        let (elf_bytes, low_pc_off) = build_synthetic_elf64_dwarf5_rela_object();
        let elf_info = inspect_object(&elf_bytes);
        assert_eq!(elf_info.kind, ObjectKind::Relocatable);
        assert_eq!(elf_info.format, BinaryFormat::Elf);
        assert!(elf_info.has_dwarf_info);
        assert!(elf_info.has_dwarf_line);
        assert!(elf_info.has_dwarf_abbrev);
        assert_eq!(elf_info.dwarf_unit_count, 1);
        assert_eq!(elf_info.dwarf_cu_names, vec!["reloc_cu.mink"]);
        assert_eq!(elf_info.dwarf_subprograms, vec!["RelocFn"]);
        assert_eq!(elf_info.dwarf_source_files, vec!["reloc_line.mink"]);
        assert_eq!(
            elf_info.dwarf_line_entries,
            vec![(Some("reloc_line.mink".to_owned()), 12)]
        );

        // Verify symbol+addend 64-bit code address relocation (mink_fn_Reloc=0x40 + addend=4)
        let elf_file = File::parse(&elf_bytes[..]).expect("parse synthetic ELF");
        let relocated_info =
            load_dwarf_section_bytes(&elf_file, ".debug_info", true).expect("relocate .debug_info");
        let patched_low_pc = u64::from_le_bytes(
            relocated_info[low_pc_off..low_pc_off + 8]
                .try_into()
                .expect("8-byte low_pc"),
        );
        assert_eq!(patched_low_pc, 0x44);

        // 2. Mach-O 64-bit relocatable DWARF v4 with __debug_*, __eh_frame, section-relative
        //    implicit-addend relocations targeting non-zero Mach-O section addresses
        let macho_bytes = build_synthetic_macho64_dwarf4_object();
        let macho_info = inspect_object(&macho_bytes);
        assert_eq!(macho_info.kind, ObjectKind::Relocatable);
        assert_eq!(macho_info.format, BinaryFormat::MachO);
        assert_eq!(macho_info.text_size, 16);
        assert!(macho_info.has_dwarf_info);
        assert!(macho_info.has_dwarf_line);
        assert!(macho_info.has_dwarf_abbrev);
        assert!(macho_info.has_eh_frame);
        assert_eq!(macho_info.eh_frame_cie_count, 1);
        assert_eq!(macho_info.eh_frame_fde_count, 0);
        assert_eq!(macho_info.dwarf_unit_count, 1);
        assert_eq!(macho_info.dwarf_cu_names, vec!["macho_cu.mink"]);
        assert_eq!(macho_info.dwarf_subprograms, vec!["MachoSubprog"]);
        assert_eq!(macho_info.dwarf_source_files, vec!["macho_src.mink"]);
        assert_eq!(
            macho_info.dwarf_line_entries,
            vec![(Some("macho_src.mink".to_owned()), 7)]
        );
    }
}
