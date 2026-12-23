//! Mink runtime library.
//!
//! Linked statically into AOT binaries and registered by symbol into the
//! in-process Cranelift JIT runner. Houses the Go-style segregated size-class
//! span heap allocator foundation (`mink_rt_alloc`) and runtime entry/panic ABI.

pub mod heap;
pub mod map;
pub mod slice;
pub mod string;

use std::io::Write;
use std::process;
use std::slice as std_slice;
use std::sync::atomic::{AtomicBool, Ordering};

pub use heap::{AllocStats, MinkTypeDesc, mink_rt_alloc, thread_alloc_stats};
pub use map::{
    KEY_KIND_BYTES, KEY_KIND_STRING, mink_rt_map_delete, mink_rt_map_get, mink_rt_map_len,
    mink_rt_map_new, mink_rt_map_set,
};
pub use slice::{
    MinkSlice, mink_rt_bounds_check, mink_rt_slice_alloc, mink_rt_slice_append,
    mink_rt_slice_bounds_check,
};
pub use string::{MinkString, mink_rt_str_concat, mink_rt_str_eq};

static INITIALIZED: AtomicBool = AtomicBool::new(false);

/// Initializes the Mink runtime once per process.
#[unsafe(no_mangle)]
pub extern "C" fn mink_rt_init() {
    INITIALIZED.store(true, Ordering::Release);
}

/// Aborts the process with a formatted Mink panic message.
///
/// # Safety
/// `msg_ptr` must be valid for reads of `msg_len` bytes when `msg_len > 0`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mink_rt_panic(msg_ptr: *const u8, msg_len: usize) -> ! {
    let message = if msg_ptr.is_null() || msg_len == 0 {
        "runtime panic"
    } else {
        // SAFETY: Caller guarantees `msg_ptr` points to `msg_len` readable bytes.
        let bytes = unsafe { std_slice::from_raw_parts(msg_ptr, msg_len) };
        std::str::from_utf8(bytes).unwrap_or("runtime panic (invalid utf-8)")
    };
    let _ = writeln!(std::io::stderr(), "mink panic: {message}");
    process::abort();
}

/// Returns the `(symbol_name, pointer)` table for registering runtime symbols
/// with Cranelift JIT modules.
pub fn jit_symbols() -> Vec<(&'static str, *const u8)> {
    vec![
        ("mink_rt_init", mink_rt_init as *const u8),
        ("mink_rt_panic", mink_rt_panic as *const u8),
        ("mink_rt_alloc", mink_rt_alloc as *const u8),
        ("mink_rt_str_eq", mink_rt_str_eq as *const u8),
        ("mink_rt_str_concat", mink_rt_str_concat as *const u8),
        ("mink_rt_slice_alloc", mink_rt_slice_alloc as *const u8),
        ("mink_rt_slice_append", mink_rt_slice_append as *const u8),
        ("mink_rt_bounds_check", mink_rt_bounds_check as *const u8),
        (
            "mink_rt_slice_bounds_check",
            mink_rt_slice_bounds_check as *const u8,
        ),
        ("mink_rt_map_new", mink_rt_map_new as *const u8),
        ("mink_rt_map_len", mink_rt_map_len as *const u8),
        ("mink_rt_map_set", mink_rt_map_set as *const u8),
        ("mink_rt_map_get", mink_rt_map_get as *const u8),
        ("mink_rt_map_delete", mink_rt_map_delete as *const u8),
    ]
}
