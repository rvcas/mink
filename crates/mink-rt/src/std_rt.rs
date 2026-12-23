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
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use crate::chan::{mink_rt_chan_new, mink_rt_chan_send};
use crate::gc::{self, mink_rt_write_barrier};
use crate::heap::{alloc_array_bytes, mink_rt_alloc};
use crate::mink_rt_init;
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
unsafe fn write_mink_string(out: *mut MinkString, s: MinkString) {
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

/// Flushes buffered stdout and stderr prior to process exit.
#[unsafe(no_mangle)]
pub extern "C" fn mink_rt_flush_stdio() {
    let _ = io::stdout().flush();
    let _ = io::stderr().flush();
}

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
    let mut out = io::stdout().lock();
    let _ = out.write_all(text.as_bytes());
    if newline {
        let _ = out.write_all(b"\n");
    }
    let _ = out.flush();
}

/// Prints a Mink string to stdout without a trailing newline (`std/fmt.Print`).
///
/// # Safety
/// `s` must point to a valid [`MinkString`].
#[unsafe(no_mangle)]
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
pub extern "C" fn mink_rt_time_now() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as i64
}

/// Returns a buffered `chan int` (cap 1) that receives `Now()` after `ms` milliseconds
/// (`std/time.After`). Never blocks M:N scheduler worker threads.
#[unsafe(no_mangle)]
pub extern "C" fn mink_rt_time_after(ms: i64) -> *mut u8 {
    let ch = mink_rt_chan_new(8, 1, 0);
    if ms <= 0 {
        let now = mink_rt_time_now();
        // SAFETY: `ch` is a valid cap-1 `chan int`, and `&now` points to 8 readable bytes.
        unsafe {
            mink_rt_chan_send(ch, &now as *const i64 as *const u8);
        }
        return ch;
    }

    let ch_addr = ch as usize;
    gc::pin_external_root(ch_addr);
    let dur = Duration::from_millis(ms as u64);
    thread::spawn(move || {
        thread::sleep(dur);
        let now = mink_rt_time_now();
        let ch_ptr = ch_addr as *mut u8;
        // SAFETY: `ch_ptr` remained pinned as an external GC root for the sleep duration.
        unsafe {
            mink_rt_chan_send(ch_ptr, &now as *const i64 as *const u8);
        }
        gc::unpin_external_root(ch_addr);
    });
    ch
}

/// Returns process command-line arguments as a GC-managed `[]string` (`std/os.Args`).
///
/// # Safety
/// `out` must be a valid writable pointer to a [`MinkSlice`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mink_rt_os_args(out: *mut MinkSlice) {
    let args: Vec<String> = {
        let guard = program_args_cell().lock().expect("args lock poisoned");
        match guard.as_ref() {
            Some(v) => v.clone(),
            None => env::args().collect(),
        }
    };
    let n = args.len();
    if n == 0 {
        // SAFETY: `out` is a valid writable `MinkSlice`.
        unsafe {
            *out = MinkSlice {
                ptr: ptr::null_mut(),
                len: 0,
                cap: 0,
            };
        }
        return;
    }
    let elem_size = std::mem::size_of::<MinkString>();
    let buf = alloc_array_bytes(n * elem_size, 8, elem_size, 1);
    let slot_ptr = buf as *mut MinkString;
    for (i, arg) in args.iter().enumerate() {
        let s = alloc_mink_string(arg);
        // SAFETY: `i < n`, so `slot_ptr.add(i)` is inside the freshly allocated array.
        unsafe {
            write_mink_string(slot_ptr.add(i), s);
        }
    }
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

/// Immediately terminates the process with exit status `code` (`std/os.Exit`).
#[unsafe(no_mangle)]
pub extern "C" fn mink_rt_os_exit(code: i64) -> ! {
    mink_rt_flush_stdio();
    std::process::exit(code as i32);
}

/// Looks up environment variable `key`. Returns `1` and writes its value to `*out_val` if set,
/// or returns `0` if unset.
///
/// # Safety
/// `key` and `out_val` must be valid [`MinkString`] pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mink_rt_os_getenv(
    key: *const MinkString,
    out_val: *mut MinkString,
) -> u8 {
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

/// Reads the entire UTF-8 contents of the file at `path`.
/// Returns `1` on success (contents in `*out_str`) or `0` on failure (error message in `*out_str`).
///
/// # Safety
/// `path` and `out_str` must be valid [`MinkString`] pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mink_rt_os_read_file(
    path: *const MinkString,
    out_str: *mut MinkString,
) -> u8 {
    // SAFETY: Caller passes a valid `MinkString`.
    let pb = unsafe { (*path).as_bytes() };
    let path_str = String::from_utf8_lossy(pb);
    match fs::read_to_string(path_str.as_ref()) {
        Ok(contents) => {
            let s = alloc_mink_string(&contents);
            // SAFETY: Caller provides a valid writable `out_str`.
            unsafe { write_mink_string(out_str, s) };
            1
        }
        Err(err) => {
            let s = alloc_mink_string(&err.to_string());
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
pub unsafe extern "C" fn mink_rt_os_write_file(
    path: *const MinkString,
    content: *const MinkString,
    out_err: *mut MinkString,
) -> i64 {
    // SAFETY: Caller passes valid `MinkString` pointers.
    let pb = unsafe { (*path).as_bytes() };
    let cb = unsafe { (*content).as_bytes() };
    let path_str = String::from_utf8_lossy(pb);
    match fs::write(path_str.as_ref(), cb) {
        Ok(()) => cb.len() as i64,
        Err(err) => {
            let s = alloc_mink_string(&err.to_string());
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
pub unsafe extern "C" fn mink_rt_os_remove(
    path: *const MinkString,
    out_err: *mut MinkString,
) -> u8 {
    // SAFETY: Caller passes a valid `MinkString`.
    let pb = unsafe { (*path).as_bytes() };
    let path_str = String::from_utf8_lossy(pb);
    match fs::remove_file(path_str.as_ref()) {
        Ok(()) => 1,
        Err(err) => {
            let s = alloc_mink_string(&err.to_string());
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
    // SAFETY: Caller passes a valid `MinkString`.
    let bytes = unsafe { (*s).as_bytes() };
    let lower = String::from_utf8_lossy(bytes).to_lowercase();
    let ms = alloc_mink_string(&lower);
    // SAFETY: Caller provides a valid writable `out`.
    unsafe { write_mink_string(out, ms) };
}
