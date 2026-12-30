//! Runtime backing hooks for Mink's built-in `std/*` standard library packages:
//! - `std/fmt`: stdout printing, formatting primitives, and `Sprintf`
//! - `std/time`: Unix epoch millisecond clock and channel-backed timers (`After`)
//! - `std/os`: CLI arguments (`argc`/`argv`), `Exit`, env vars, and file I/O
//! - `std/strings`: UTF-8 case conversion helpers

use std::env;
use std::ffi::CStr;
use std::fs;
use std::io::{self, Write};
use std::os::raw::c_char;
use std::ptr;
use std::sync::{Mutex, OnceLock};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::gc::mink_rt_write_barrier;
use crate::heap::{alloc_array_bytes, mink_rt_alloc};
use crate::mink_rt_init;
use crate::sched::SyscallGuard;
use crate::slice::MinkSlice;
use crate::string::MinkString;

static PROGRAM_ARGS: OnceLock<Mutex<Option<Vec<String>>>> = OnceLock::new();
static STDOUT_CAPTURE: OnceLock<Mutex<Option<String>>> = OnceLock::new();
static CAPTURE_SERIALIZE: OnceLock<Mutex<()>> = OnceLock::new();

fn program_args_cell() -> &'static Mutex<Option<Vec<String>>> {
    PROGRAM_ARGS.get_or_init(|| Mutex::new(None))
}

fn stdout_capture_cell() -> &'static Mutex<Option<String>> {
    STDOUT_CAPTURE.get_or_init(|| Mutex::new(None))
}

/// Overrides the arguments returned by `std/os.Args()` (used by `mink run` and tests).
pub fn set_program_args(args: Vec<String>) {
    let mut guard = program_args_cell().lock().expect("args lock poisoned");
    *guard = Some(args);
}

/// Clears any overridden program arguments so `std/os.Args()` falls back to OS `std::env::args()`.
pub fn clear_program_args() {
    let mut guard = program_args_cell().lock().expect("args lock poisoned");
    *guard = None;
}

/// Runs `f` while capturing all output written via `std/fmt.Print` / `std/fmt.Println`.
/// Serializes concurrent callers so tests capturing stdout never interfere with one another.
pub fn capture_stdout_during<F, R>(f: F) -> (R, String)
where
    F: FnOnce() -> R,
{
    let _serial = CAPTURE_SERIALIZE
        .get_or_init(|| Mutex::new(()))
        .lock()
        .expect("stdout capture lock poisoned");
    {
        let mut cap = stdout_capture_cell()
            .lock()
            .expect("stdout capture lock poisoned");
        *cap = Some(String::new());
    }
    let result = f();
    let captured = {
        let mut cap = stdout_capture_cell()
            .lock()
            .expect("stdout capture lock poisoned");
        cap.take().unwrap_or_default()
    };
    (result, captured)
}

/// Allocates a GC-managed [`MinkString`] from a Rust `&str`.
pub(crate) fn alloc_mink_string(text: &str) -> MinkString {
    let bytes = text.as_bytes();
    if bytes.is_empty() {
        return MinkString {
            ptr: ptr::null(),
            len: 0,
        };
    }
    let buf = mink_rt_alloc(bytes.len(), 1, ptr::null());
    // SAFETY: `buf` was freshly allocated with at least `bytes.len()` writable bytes.
    unsafe {
        ptr::copy_nonoverlapping(bytes.as_ptr(), buf, bytes.len());
    }
    MinkString {
        ptr: buf,
        len: bytes.len() as i64,
    }
}

/// Stores a newly allocated [`MinkString`] into `*out` with write-barrier protection.
///
/// # Safety
/// `out` must be a valid writable pointer to a [`MinkString`].
pub(crate) unsafe fn write_mink_string(out: *mut MinkString, s: MinkString) {
    if out.is_null() {
        return;
    }
    // SAFETY: `out` points to a valid `MinkString` whose first word is `ptr`.
    unsafe {
        mink_rt_write_barrier(out as *mut *mut u8, s.ptr as *mut u8);
        *out = s;
    }
}

/// Initializes the Mink runtime and records C `main(argc, argv)` arguments for `std/os.Args()`.
///
/// # Safety
/// When `argc > 0`, `argv` must point to `argc` valid NUL-terminated C strings.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mink_rt_init_args(argc: i32, argv: *const *const c_char) {
    mink_rt_init();
    if argc <= 0 || argv.is_null() {
        return;
    }
    let mut args = Vec::with_capacity(argc as usize);
    for i in 0..(argc as usize) {
        // SAFETY: Caller guarantees `argv[0..argc]` are valid C string pointers.
        let ptr = unsafe { *argv.add(i) };
        if !ptr.is_null() {
            let s = unsafe { CStr::from_ptr(ptr) }
                .to_string_lossy()
                .into_owned();
            args.push(s);
        }
    }
    set_program_args(args);
}

/// Non-migrating leaf flushing Rust `stdout`/`stderr` so Fat-LTO never inlines
/// `ReentrantLock` `%fs:` TLS or `readnone` `__errno_location()` into migrating callers.
#[inline(never)]
fn std_flush_stdio() {
    let _ = io::stdout().flush();
    let _ = io::stderr().flush();
}

/// Non-migrating leaf writing and flushing `bytes` to `stdout` under `StdoutLock`.
/// Ensures `StdoutLock` acquires and releases its `ReentrantLock` strictly on one OS thread
/// before `SyscallGuard::drop()` can migrate the goroutine.
#[inline(never)]
fn std_write_stdout(bytes: &[u8], newline: bool) {
    let mut out = io::stdout().lock();
    let _ = out.write_all(bytes);
    if newline {
        let _ = out.write_all(b"\n");
    }
    let _ = out.flush();
}

/// Flushes buffered stdout and stderr prior to process exit.
#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn mink_rt_flush_stdio() {
    let _guard = SyscallGuard::enter();
    std_flush_stdio();
}

#[inline(never)]
fn write_stdout_text(text: &str, newline: bool) {
    let mut cap = stdout_capture_cell()
        .lock()
        .expect("stdout capture lock poisoned");
    if let Some(buf) = cap.as_mut() {
        buf.push_str(text);
        if newline {
            buf.push('\n');
        }
        return;
    }
    drop(cap);
    // Phase A (mutator active): copy bytes out of GC heap before entering `SyscallGuard`.
    let owned: Vec<u8> = text.as_bytes().to_vec();
    // Phase B (outside GC mutator & P): perform blocking OS stdout write in a non-migrating leaf.
    {
        let _guard = SyscallGuard::enter();
        std_write_stdout(&owned, newline);
    }
}

/// Prints a Mink string to stdout without a trailing newline (`std/fmt.Print`).
///
/// # Safety
/// `s` must point to a valid [`MinkString`].
#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn mink_rt_fmt_print(s: *const MinkString) {
    // SAFETY: Caller passes a valid `MinkString` pointer.
    let bytes = unsafe { (*s).as_bytes() };
    let text = String::from_utf8_lossy(bytes);
    write_stdout_text(&text, false);
}

/// Prints a Mink string to stdout followed by a newline (`std/fmt.Println`).
///
/// # Safety
/// `s` must point to a valid [`MinkString`].
#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn mink_rt_fmt_println(s: *const MinkString) {
    // SAFETY: Caller passes a valid `MinkString` pointer.
    let bytes = unsafe { (*s).as_bytes() };
    let text = String::from_utf8_lossy(bytes);
    write_stdout_text(&text, true);
}

/// Formats a signed 64-bit integer as a GC-managed [`MinkString`].
///
/// # Safety
/// `out` must be a valid writable pointer to a [`MinkString`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mink_rt_fmt_int(v: i64, out: *mut MinkString) {
    let _mutator = crate::gc::ActiveMutatorGuard::enter();
    let s = alloc_mink_string(&v.to_string());
    // SAFETY: Caller provides a valid writable `out`.
    unsafe { write_mink_string(out, s) };
}

/// Formats an unsigned 64-bit integer as a GC-managed [`MinkString`].
///
/// # Safety
/// `out` must be a valid writable pointer to a [`MinkString`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mink_rt_fmt_uint(v: u64, out: *mut MinkString) {
    let _mutator = crate::gc::ActiveMutatorGuard::enter();
    let s = alloc_mink_string(&v.to_string());
    // SAFETY: Caller provides a valid writable `out`.
    unsafe { write_mink_string(out, s) };
}

/// Formats a 64-bit floating-point number as a GC-managed [`MinkString`].
///
/// # Safety
/// `out` must be a valid writable pointer to a [`MinkString`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mink_rt_fmt_float(v: f64, out: *mut MinkString) {
    let _mutator = crate::gc::ActiveMutatorGuard::enter();
    let s = alloc_mink_string(&format!("{v}"));
    // SAFETY: Caller provides a valid writable `out`.
    unsafe { write_mink_string(out, s) };
}

/// Formats a `fmt.Sprintf`-style format string using pre-stringified arguments in `args`.
/// Supports `%v`, `%s`, `%d`, `%f`, `%t`, and `%%` escapes.
///
/// # Safety
/// `fmt_str` must point to a valid [`MinkString`], `args` must point to a valid [`MinkSlice`] of
/// [`MinkString`] elements, and `out` must be a valid writable [`MinkString`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mink_rt_fmt_sprintf(
    fmt_str: *const MinkString,
    args: *const MinkSlice,
    out: *mut MinkString,
) {
    let _mutator = crate::gc::ActiveMutatorGuard::enter();
    // SAFETY: Caller passes valid string and slice headers.
    let fmt_bytes = unsafe { (*fmt_str).as_bytes() };
    let fmt_text = String::from_utf8_lossy(fmt_bytes);
    let slice = unsafe { *args };
    let arg_count = slice.len.max(0) as usize;
    let arg_ptr = slice.ptr as *const MinkString;

    let mut result = String::with_capacity(fmt_text.len() + arg_count * 8);
    let mut chars = fmt_text.chars().peekable();
    let mut arg_idx = 0usize;

    while let Some(ch) = chars.next() {
        if ch == '%' {
            match chars.peek().copied() {
                Some('%') => {
                    chars.next();
                    result.push('%');
                }
                Some(verb @ ('v' | 's' | 'd' | 'f' | 't')) => {
                    chars.next();
                    if arg_idx < arg_count && !arg_ptr.is_null() {
                        // SAFETY: `arg_idx < arg_count` is within the `[]string` slice buffer.
                        let elem = unsafe { &*arg_ptr.add(arg_idx) };
                        let eb = unsafe { elem.as_bytes() };
                        result.push_str(&String::from_utf8_lossy(eb));
                        arg_idx += 1;
                    } else {
                        result.push_str("%!");
                        result.push(verb);
                        result.push_str("(MISSING)");
                    }
                }
                _ => result.push('%'),
            }
        } else {
            result.push(ch);
        }
    }

    let s = alloc_mink_string(&result);
    // SAFETY: Caller provides a valid writable `out`.
    unsafe { write_mink_string(out, s) };
}

/// Returns the current Unix epoch time in milliseconds (`std/time.Now`).
#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn mink_rt_time_now() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as i64
}

/// Returns a buffered `chan int` (cap 1) that receives `Now()` after `ms` milliseconds
/// (`std/time.After`), scheduled on Mink's centralized goroutine timer wheel.
#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn mink_rt_time_after(ms: i64) -> *mut u8 {
    crate::timer::schedule_after(ms)
}

/// Returns process command-line arguments as a GC-managed `[]string` (`std/os.Args`).
///
/// # Safety
/// `out` must be a valid writable pointer to a [`MinkSlice`].
#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn mink_rt_os_args(out: *mut MinkSlice) {
    let args: Vec<String> = {
        let guard = program_args_cell().lock().expect("args lock poisoned");
        match guard.as_ref() {
            Some(v) => v.clone(),
            None => env::args().collect(),
        }
    };
    let _mutator = crate::gc::ActiveMutatorGuard::enter();
    let n = args.len();
    if n == 0 {
        if !out.is_null() {
            // SAFETY: `out` is a valid writable `MinkSlice` whose first word is `ptr`.
            unsafe {
                mink_rt_write_barrier(out as *mut *mut u8, ptr::null_mut());
                *out = MinkSlice {
                    ptr: ptr::null_mut(),
                    len: 0,
                    cap: 0,
                };
            }
        }
        return;
    }
    let elem_size = std::mem::size_of::<MinkString>();
    let buf = alloc_array_bytes(
        n * elem_size,
        8,
        elem_size,
        crate::heap::PtrBitmap::Inline(1),
    );
    let slot_ptr = buf as *mut MinkString;
    for (i, arg) in args.iter().enumerate() {
        let s = alloc_mink_string(arg);
        // SAFETY: `i < n`, so `slot_ptr.add(i)` is inside the freshly allocated array.
        unsafe {
            write_mink_string(slot_ptr.add(i), s);
        }
    }
    if !out.is_null() {
        // SAFETY: `out` is a valid writable `MinkSlice`.
        unsafe {
            mink_rt_write_barrier(out as *mut *mut u8, buf);
            *out = MinkSlice {
                ptr: buf,
                len: n as i64,
                cap: n as i64,
            };
        }
    }
}

#[inline(never)]
fn std_process_exit(code: i32) -> ! {
    std::process::exit(code);
}

/// Immediately terminates the process with exit status `code` (`std/os.Exit`).
#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn mink_rt_os_exit(code: i64) -> ! {
    mink_rt_flush_stdio();
    std_process_exit(code as i32);
}

/// Looks up environment variable `key`. Returns `1` and writes its value to `*out_val` if set,
/// or returns `0` if unset.
///
/// # Safety
/// `key` and `out_val` must be valid [`MinkString`] pointers.
#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn mink_rt_os_getenv(key: *const MinkString, out_val: *mut MinkString) -> u8 {
    let _mutator = crate::gc::ActiveMutatorGuard::enter();
    // SAFETY: Caller passes a valid `MinkString`.
    let kb = unsafe { (*key).as_bytes() };
    let Ok(key_str) = std::str::from_utf8(kb) else {
        return 0;
    };
    match env::var(key_str) {
        Ok(val) => {
            let s = alloc_mink_string(&val);
            // SAFETY: Caller provides a valid writable `out_val`.
            unsafe { write_mink_string(out_val, s) };
            1
        }
        Err(_) => 0,
    }
}

/// Non-migrating leaf for `fs::read_to_string` + error stringification (`strerror_r` / `FormatMessageW`)
/// so Fat-LTO never inlines `readnone` `__errno_location()` or TLS into `mink_rt_os_read_file`.
#[inline(never)]
fn std_fs_read_to_string(path: &str) -> Result<String, String> {
    fs::read_to_string(path).map_err(|err| err.to_string())
}

/// Non-migrating leaf for `fs::write` + error stringification.
#[inline(never)]
fn std_fs_write(path: &str, content: &[u8]) -> Result<(), String> {
    fs::write(path, content).map_err(|err| err.to_string())
}

/// Non-migrating leaf for `fs::remove_file` + error stringification.
#[inline(never)]
fn std_fs_remove_file(path: &str) -> Result<(), String> {
    fs::remove_file(path).map_err(|err| err.to_string())
}

/// Reads the entire UTF-8 contents of the file at `path`.
/// Returns `1` on success (contents in `*out_str`) or `0` on failure (error message in `*out_str`).
///
/// # Safety
/// `path` and `out_str` must be valid [`MinkString`] pointers.
#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn mink_rt_os_read_file(
    path: *const MinkString,
    out_str: *mut MinkString,
) -> u8 {
    let _mutator = crate::gc::ActiveMutatorGuard::enter();
    // Phase A (mutator active): copy GC string path into owned Rust memory.
    // SAFETY: Caller passes a valid `MinkString`.
    let path_owned = String::from_utf8_lossy(unsafe { (*path).as_bytes() }).into_owned();
    // Phase B (outside GC mutator & P): blocking OS file read in a non-migrating leaf.
    let res = {
        let _guard = SyscallGuard::enter();
        std_fs_read_to_string(&path_owned)
    };
    // Phase C (mutator active again): allocate GC string result & apply write barrier.
    match res {
        Ok(contents) => {
            let s = alloc_mink_string(&contents);
            // SAFETY: Caller provides a valid writable `out_str`.
            unsafe { write_mink_string(out_str, s) };
            1
        }
        Err(err_msg) => {
            let s = alloc_mink_string(&err_msg);
            // SAFETY: Caller provides a valid writable `out_str`.
            unsafe { write_mink_string(out_str, s) };
            0
        }
    }
}

/// Writes `content` to the file at `path`.
/// Returns the number of bytes written (`>= 0`) on success, or `-1` on failure (error in `*out_err`).
///
/// # Safety
/// `path`, `content`, and `out_err` must be valid [`MinkString`] pointers.
#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn mink_rt_os_write_file(
    path: *const MinkString,
    content: *const MinkString,
    out_err: *mut MinkString,
) -> i64 {
    let _mutator = crate::gc::ActiveMutatorGuard::enter();
    // Phase A (mutator active): copy both path and content bytes out of GC heap.
    // SAFETY: Caller passes valid `MinkString` pointers.
    let path_owned = String::from_utf8_lossy(unsafe { (*path).as_bytes() }).into_owned();
    let content_owned = unsafe { (*content).as_bytes() }.to_vec();
    // Phase B (outside GC mutator & P): blocking OS file write in a non-migrating leaf.
    let res = {
        let _guard = SyscallGuard::enter();
        std_fs_write(&path_owned, &content_owned)
    };
    // Phase C (mutator active again): return count or allocate GC error string.
    match res {
        Ok(()) => content_owned.len() as i64,
        Err(err_msg) => {
            let s = alloc_mink_string(&err_msg);
            // SAFETY: Caller provides a valid writable `out_err`.
            unsafe { write_mink_string(out_err, s) };
            -1
        }
    }
}

/// Removes the file at `path`.
/// Returns `1` on success, or `0` on failure (error message in `*out_err`).
///
/// # Safety
/// `path` and `out_err` must be valid [`MinkString`] pointers.
#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn mink_rt_os_remove(
    path: *const MinkString,
    out_err: *mut MinkString,
) -> u8 {
    let _mutator = crate::gc::ActiveMutatorGuard::enter();
    // Phase A (mutator active): copy GC string path into owned Rust memory.
    // SAFETY: Caller passes a valid `MinkString`.
    let path_owned = String::from_utf8_lossy(unsafe { (*path).as_bytes() }).into_owned();
    // Phase B (outside GC mutator & P): blocking OS unlink in a non-migrating leaf.
    let res = {
        let _guard = SyscallGuard::enter();
        std_fs_remove_file(&path_owned)
    };
    // Phase C (mutator active again): return status or allocate GC error string.
    match res {
        Ok(()) => 1,
        Err(err_msg) => {
            let s = alloc_mink_string(&err_msg);
            // SAFETY: Caller provides a valid writable `out_err`.
            unsafe { write_mink_string(out_err, s) };
            0
        }
    }
}

/// Returns an uppercased copy of `s` (`std/strings.ToUpper`).
///
/// # Safety
/// `s` and `out` must be valid [`MinkString`] pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mink_rt_str_to_upper(s: *const MinkString, out: *mut MinkString) {
    let _mutator = crate::gc::ActiveMutatorGuard::enter();
    // SAFETY: Caller passes a valid `MinkString`.
    let bytes = unsafe { (*s).as_bytes() };
    let upper = String::from_utf8_lossy(bytes).to_uppercase();
    let ms = alloc_mink_string(&upper);
    // SAFETY: Caller provides a valid writable `out`.
    unsafe { write_mink_string(out, ms) };
}

/// Returns a lowercased copy of `s` (`std/strings.ToLower`).
///
/// # Safety
/// `s` and `out` must be valid [`MinkString`] pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mink_rt_str_to_lower(s: *const MinkString, out: *mut MinkString) {
    let _mutator = crate::gc::ActiveMutatorGuard::enter();
    // SAFETY: Caller passes a valid `MinkString`.
    let bytes = unsafe { (*s).as_bytes() };
    let lower = String::from_utf8_lossy(bytes).to_lowercase();
    let ms = alloc_mink_string(&lower);
    // SAFETY: Caller provides a valid writable `out`.
    unsafe { write_mink_string(out, ms) };
}

#[inline(never)]
fn std_env_current_dir() -> Result<String, String> {
    env::current_dir()
        .map(|p| p.to_string_lossy().into_owned())
        .map_err(|e| e.to_string())
}

#[inline(never)]
fn std_fs_create_dir(path: &str) -> Result<(), String> {
    fs::create_dir(path).map_err(|e| e.to_string())
}

#[inline(never)]
fn std_fs_create_dir_all(path: &str) -> Result<(), String> {
    fs::create_dir_all(path).map_err(|e| e.to_string())
}

#[inline(never)]
fn std_fs_remove_dir_all(path: &str) -> Result<(), String> {
    let meta = fs::symlink_metadata(path).map_err(|e| e.to_string())?;
    if meta.is_dir() {
        fs::remove_dir_all(path).map_err(|e| e.to_string())
    } else {
        fs::remove_file(path).map_err(|e| e.to_string())
    }
}

#[inline(never)]
fn std_fs_read_dir_names(path: &str) -> Result<Vec<String>, String> {
    let rd = fs::read_dir(path).map_err(|e| e.to_string())?;
    let mut names = Vec::new();
    for entry in rd {
        let entry = entry.map_err(|e| e.to_string())?;
        names.push(entry.file_name().to_string_lossy().into_owned());
    }
    names.sort();
    Ok(names)
}

#[inline(never)]
fn std_fs_stat_meta(path: &str) -> Result<(i64, bool, i64), String> {
    let meta = fs::metadata(path).map_err(|e| e.to_string())?;
    let size = meta.len() as i64;
    let is_dir = meta.is_dir();
    let mod_ms = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0);
    Ok((size, is_dir, mod_ms))
}

/// Returns current working directory (`std/os.Getwd`).
///
/// # Safety
/// `out_str` must be a valid writable [`MinkString`] pointer.
#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn mink_rt_os_getwd(out_str: *mut MinkString) -> u8 {
    let _mutator = crate::gc::ActiveMutatorGuard::enter();
    let res = {
        let _guard = SyscallGuard::enter();
        std_env_current_dir()
    };
    match res {
        Ok(dir) => {
            let s = alloc_mink_string(&dir);
            unsafe { write_mink_string(out_str, s) };
            1
        }
        Err(err) => {
            let s = alloc_mink_string(&err);
            unsafe { write_mink_string(out_str, s) };
            0
        }
    }
}

/// Creates a single directory (`std/os.Mkdir`).
///
/// # Safety
/// `path` and `out_err` must be valid [`MinkString`] pointers.
#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn mink_rt_os_mkdir(path: *const MinkString, out_err: *mut MinkString) -> u8 {
    let _mutator = crate::gc::ActiveMutatorGuard::enter();
    let path_owned = String::from_utf8_lossy(unsafe { (*path).as_bytes() }).into_owned();
    let res = {
        let _guard = SyscallGuard::enter();
        std_fs_create_dir(&path_owned)
    };
    match res {
        Ok(()) => 1,
        Err(err) => {
            let s = alloc_mink_string(&err);
            unsafe { write_mink_string(out_err, s) };
            0
        }
    }
}

/// Creates a directory and all missing parents (`std/os.MkdirAll`).
///
/// # Safety
/// `path` and `out_err` must be valid [`MinkString`] pointers.
#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn mink_rt_os_mkdir_all(
    path: *const MinkString,
    out_err: *mut MinkString,
) -> u8 {
    let _mutator = crate::gc::ActiveMutatorGuard::enter();
    let path_owned = String::from_utf8_lossy(unsafe { (*path).as_bytes() }).into_owned();
    let res = {
        let _guard = SyscallGuard::enter();
        std_fs_create_dir_all(&path_owned)
    };
    match res {
        Ok(()) => 1,
        Err(err) => {
            let s = alloc_mink_string(&err);
            unsafe { write_mink_string(out_err, s) };
            0
        }
    }
}

/// Removes a file or directory tree (`std/os.RemoveAll`).
///
/// # Safety
/// `path` and `out_err` must be valid [`MinkString`] pointers.
#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn mink_rt_os_remove_all(
    path: *const MinkString,
    out_err: *mut MinkString,
) -> u8 {
    let _mutator = crate::gc::ActiveMutatorGuard::enter();
    let path_owned = String::from_utf8_lossy(unsafe { (*path).as_bytes() }).into_owned();
    let res = {
        let _guard = SyscallGuard::enter();
        std_fs_remove_dir_all(&path_owned)
    };
    match res {
        Ok(()) => 1,
        Err(err) => {
            let s = alloc_mink_string(&err);
            unsafe { write_mink_string(out_err, s) };
            0
        }
    }
}

/// Reads sorted entry names from directory `path` (`std/os.ReadDir`).
/// On failure, writes a non-empty error string into `*out_err` and writes an empty slice to `*out`.
///
/// # Safety
/// `path`, `out_err`, and `out` must be valid pointers.
#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn mink_rt_os_read_dir(
    path: *const MinkString,
    out_err: *mut MinkString,
    out: *mut MinkSlice,
) {
    let _mutator = crate::gc::ActiveMutatorGuard::enter();
    let path_owned = String::from_utf8_lossy(unsafe { (*path).as_bytes() }).into_owned();
    let res = {
        let _guard = SyscallGuard::enter();
        std_fs_read_dir_names(&path_owned)
    };
    let names = match res {
        Ok(names) => names,
        Err(err) => {
            let s = alloc_mink_string(&err);
            unsafe { write_mink_string(out_err, s) };
            if !out.is_null() {
                unsafe {
                    mink_rt_write_barrier(out as *mut *mut u8, ptr::null_mut());
                    *out = MinkSlice {
                        ptr: ptr::null_mut(),
                        len: 0,
                        cap: 0,
                    };
                }
            }
            return;
        }
    };

    let n = names.len();
    if n == 0 {
        if !out.is_null() {
            unsafe {
                mink_rt_write_barrier(out as *mut *mut u8, ptr::null_mut());
                *out = MinkSlice {
                    ptr: ptr::null_mut(),
                    len: 0,
                    cap: 0,
                };
            }
        }
        return;
    }
    let elem_size = std::mem::size_of::<MinkString>();
    let buf = alloc_array_bytes(
        n * elem_size,
        8,
        elem_size,
        crate::heap::PtrBitmap::Inline(1),
    );
    let slot_ptr = buf as *mut MinkString;
    for (i, name) in names.iter().enumerate() {
        let s = alloc_mink_string(name);
        unsafe { write_mink_string(slot_ptr.add(i), s) };
    }
    if !out.is_null() {
        unsafe {
            mink_rt_write_barrier(out as *mut *mut u8, buf);
            *out = MinkSlice {
                ptr: buf,
                len: n as i64,
                cap: n as i64,
            };
        }
    }
}

/// Queries file metadata for `path` (`std/os.Stat`, `Exists`, `IsDir`).
///
/// # Safety
/// All pointers must be valid.
#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn mink_rt_os_stat(
    path: *const MinkString,
    out_size: *mut i64,
    out_is_dir: *mut u8,
    out_mod_ms: *mut i64,
    out_err: *mut MinkString,
) -> u8 {
    let _mutator = crate::gc::ActiveMutatorGuard::enter();
    let path_owned = String::from_utf8_lossy(unsafe { (*path).as_bytes() }).into_owned();
    let res = {
        let _guard = SyscallGuard::enter();
        std_fs_stat_meta(&path_owned)
    };
    match res {
        Ok((size, is_dir, mod_ms)) => {
            if !out_size.is_null() {
                unsafe { *out_size = size };
            }
            if !out_is_dir.is_null() {
                unsafe { *out_is_dir = u8::from(is_dir) };
            }
            if !out_mod_ms.is_null() {
                unsafe { *out_mod_ms = mod_ms };
            }
            1
        }
        Err(err) => {
            let s = alloc_mink_string(&err);
            unsafe { write_mink_string(out_err, s) };
            0
        }
    }
}

/// Returns the OS temporary directory path (`std/os.TempDir`).
///
/// # Safety
/// `out` must be a valid writable [`MinkString`] pointer.
#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn mink_rt_os_temp_dir(out: *mut MinkString) {
    let _mutator = crate::gc::ActiveMutatorGuard::enter();
    let dir = env::temp_dir().to_string_lossy().into_owned();
    let s = alloc_mink_string(&dir);
    unsafe { write_mink_string(out, s) };
}

/// Sets environment variable `key=val` (`std/os.Setenv`).
///
/// # Safety
/// `key` and `val` must be valid [`MinkString`] pointers.
#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn mink_rt_os_setenv(key: *const MinkString, val: *const MinkString) -> u8 {
    let _mutator = crate::gc::ActiveMutatorGuard::enter();
    let Ok(k) = std::str::from_utf8(unsafe { (*key).as_bytes() }) else {
        return 0;
    };
    let Ok(v) = std::str::from_utf8(unsafe { (*val).as_bytes() }) else {
        return 0;
    };
    if k.is_empty() || k.contains('=') || k.contains('\0') || v.contains('\0') {
        return 0;
    }
    // SAFETY: Mink `os.Setenv` exposes process environment mutation explicitly to the caller.
    unsafe { env::set_var(k, v) };
    1
}

/// Removes environment variable `key` (`std/os.Unsetenv`).
///
/// # Safety
/// `key` must be a valid [`MinkString`] pointer.
#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn mink_rt_os_unsetenv(key: *const MinkString) -> u8 {
    let _mutator = crate::gc::ActiveMutatorGuard::enter();
    let Ok(k) = std::str::from_utf8(unsafe { (*key).as_bytes() }) else {
        return 0;
    };
    if k.is_empty() || k.contains('=') || k.contains('\0') {
        return 0;
    }
    // SAFETY: Mink `os.Unsetenv` exposes process environment mutation explicitly to the caller.
    unsafe { env::remove_var(k) };
    1
}

/// Parses an IEEE-754 `f64` from UTF-8 string `s` (`std/strconv.ParseFloat`).
///
/// # Safety
/// `s` and `out_val` must be valid pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mink_rt_strconv_parse_float(
    s: *const MinkString,
    out_val: *mut f64,
) -> u8 {
    let Ok(text) = std::str::from_utf8(unsafe { (*s).as_bytes() }) else {
        return 0;
    };
    let trimmed = text.trim();
    if trimmed != text || text.is_empty() {
        return 0;
    }
    match text.parse::<f64>() {
        Ok(v) => {
            if !out_val.is_null() {
                unsafe { *out_val = v };
            }
            1
        }
        Err(_) => 0,
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::Ordering;

    use super::*;
    use crate::gc;
    use crate::heap::{GC_MARK_ACTIVE, GC_WB_SHADES, SCALAR_PTR_DESC, global_heap};

    #[test]
    fn mink_rt_os_args_empty_branch_yuasa_shades_previous_slice_as_non_mutator() {
        struct RestoreGuard;
        impl Drop for RestoreGuard {
            fn drop(&mut self) {
                GC_MARK_ACTIVE.store(false, Ordering::SeqCst);
                clear_program_args();
            }
        }

        // Hold `GC_CYCLE_LOCK` as a non-mutator thread so no real GC cycle interferes.
        let _gc_guard = gc::gc_cycle_lock().lock().expect("gc cycle lock poisoned");
        let _restore = RestoreGuard;
        set_program_args(Vec::new());

        let old_buf = mink_rt_alloc(16, 8, &SCALAR_PTR_DESC);
        let control_buf = mink_rt_alloc(16, 8, &SCALAR_PTR_DESC);
        assert!(!old_buf.is_null() && !control_buf.is_null());
        {
            let mut heap = global_heap().lock().expect("heap lock poisoned");
            heap.clear_all_marks();
        }

        let mut out = MinkSlice {
            ptr: old_buf,
            len: 1,
            cap: 1,
        };
        let before = GC_WB_SHADES.load(Ordering::Relaxed);
        GC_MARK_ACTIVE.store(true, Ordering::SeqCst);

        assert!(!gc::is_mutator_active());
        unsafe { mink_rt_os_args(&mut out) };
        assert!(!gc::is_mutator_active());
        GC_MARK_ACTIVE.store(false, Ordering::SeqCst);

        assert!(out.ptr.is_null());
        assert_eq!(out.len, 0);
        assert_eq!(out.cap, 0);
        assert!(
            GC_WB_SHADES.load(Ordering::Relaxed) > before,
            "mink_rt_os_args n == 0 must fire Yuasa write barrier on previous *out pointer"
        );
        let (already_marked, control_was_unmarked) = {
            let mut heap = global_heap().lock().expect("heap lock poisoned");
            (
                heap.shade_addr(old_buf as usize).is_none(),
                heap.shade_addr(control_buf as usize).is_some(),
            )
        };
        assert!(
            already_marked,
            "previous slice buffer pointer must be shaded by Yuasa barrier"
        );
        assert!(
            control_was_unmarked,
            "untouched control buffer should still be unmarked before manual shading"
        );
    }
}
