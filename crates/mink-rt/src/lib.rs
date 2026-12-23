//! Mink runtime library.
//!
//! Linked statically into AOT binaries and registered by symbol into the
//! in-process Cranelift JIT runner. Houses the Go-style segregated size-class
//! span heap allocator foundation (`mink_rt_alloc`) and runtime entry/panic ABI.

pub mod heap;

use std::io::Write;
use std::process;
use std::slice;
use std::sync::atomic::{AtomicBool, Ordering};

pub use heap::{AllocStats, MinkTypeDesc, mink_rt_alloc, thread_alloc_stats};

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
        let bytes = unsafe { slice::from_raw_parts(msg_ptr, msg_len) };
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
    ]
}
