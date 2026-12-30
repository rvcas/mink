//! Hardware atomic operations backing `std/sync/atomic`.
//!
//! All operations use `Ordering::SeqCst` to match Go's `sync/atomic` memory model.

use std::sync::atomic::{AtomicBool, AtomicI32, AtomicI64, AtomicU64, Ordering};

/// # Safety
/// `ptr` must be a valid, 8-byte aligned pointer to an `i64`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mink_rt_atomic_load_i64(ptr: *const i64) -> i64 {
    // SAFETY: Caller guarantees valid aligned pointer to i64.
    unsafe { (&*(ptr as *const AtomicI64)).load(Ordering::SeqCst) }
}

/// # Safety
/// `ptr` must be a valid, 8-byte aligned pointer to an `i64`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mink_rt_atomic_store_i64(ptr: *mut i64, val: i64) {
    // SAFETY: Caller guarantees valid aligned pointer to i64.
    unsafe { (&*(ptr as *const AtomicI64)).store(val, Ordering::SeqCst) };
}

/// Atomically adds `delta` to `*ptr` and returns the **new** value (matching Go `atomic.Int64.Add`).
///
/// # Safety
/// `ptr` must be a valid, 8-byte aligned pointer to an `i64`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mink_rt_atomic_add_i64(ptr: *mut i64, delta: i64) -> i64 {
    // SAFETY: Caller guarantees valid aligned pointer to i64.
    let old = unsafe { (&*(ptr as *const AtomicI64)).fetch_add(delta, Ordering::SeqCst) };
    old.wrapping_add(delta)
}

/// Atomically swaps `*ptr` with `new` and returns the **old** value.
///
/// # Safety
/// `ptr` must be a valid, 8-byte aligned pointer to an `i64`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mink_rt_atomic_swap_i64(ptr: *mut i64, new: i64) -> i64 {
    // SAFETY: Caller guarantees valid aligned pointer to i64.
    unsafe { (&*(ptr as *const AtomicI64)).swap(new, Ordering::SeqCst) }
}

/// Atomically compares `*ptr == old` and, if equal, stores `new`. Returns `1` on swap, `0` otherwise.
///
/// # Safety
/// `ptr` must be a valid, 8-byte aligned pointer to an `i64`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mink_rt_atomic_cas_i64(ptr: *mut i64, old: i64, new: i64) -> u8 {
    // SAFETY: Caller guarantees valid aligned pointer to i64.
    let ok = unsafe {
        (&*(ptr as *const AtomicI64))
            .compare_exchange(old, new, Ordering::SeqCst, Ordering::SeqCst)
            .is_ok()
    };
    u8::from(ok)
}

/// # Safety
/// `ptr` must be a valid, 8-byte aligned pointer to a `u64`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mink_rt_atomic_load_u64(ptr: *const u64) -> u64 {
    // SAFETY: Caller guarantees valid aligned pointer to u64.
    unsafe { (&*(ptr as *const AtomicU64)).load(Ordering::SeqCst) }
}

/// # Safety
/// `ptr` must be a valid, 8-byte aligned pointer to a `u64`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mink_rt_atomic_store_u64(ptr: *mut u64, val: u64) {
    // SAFETY: Caller guarantees valid aligned pointer to u64.
    unsafe { (&*(ptr as *const AtomicU64)).store(val, Ordering::SeqCst) };
}

/// Atomically adds `delta` to `*ptr` and returns the **new** value.
///
/// # Safety
/// `ptr` must be a valid, 8-byte aligned pointer to a `u64`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mink_rt_atomic_add_u64(ptr: *mut u64, delta: u64) -> u64 {
    // SAFETY: Caller guarantees valid aligned pointer to u64.
    let old = unsafe { (&*(ptr as *const AtomicU64)).fetch_add(delta, Ordering::SeqCst) };
    old.wrapping_add(delta)
}

/// Atomically swaps `*ptr` with `new` and returns the **old** value.
///
/// # Safety
/// `ptr` must be a valid, 8-byte aligned pointer to a `u64`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mink_rt_atomic_swap_u64(ptr: *mut u64, new: u64) -> u64 {
    // SAFETY: Caller guarantees valid aligned pointer to u64.
    unsafe { (&*(ptr as *const AtomicU64)).swap(new, Ordering::SeqCst) }
}

/// # Safety
/// `ptr` must be a valid, 8-byte aligned pointer to a `u64`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mink_rt_atomic_cas_u64(ptr: *mut u64, old: u64, new: u64) -> u8 {
    // SAFETY: Caller guarantees valid aligned pointer to u64.
    let ok = unsafe {
        (&*(ptr as *const AtomicU64))
            .compare_exchange(old, new, Ordering::SeqCst, Ordering::SeqCst)
            .is_ok()
    };
    u8::from(ok)
}

/// # Safety
/// `ptr` must be a valid, 4-byte aligned pointer to an `i32`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mink_rt_atomic_load_i32(ptr: *const i32) -> i32 {
    // SAFETY: Caller guarantees valid aligned pointer to i32.
    unsafe { (&*(ptr as *const AtomicI32)).load(Ordering::SeqCst) }
}

/// # Safety
/// `ptr` must be a valid, 4-byte aligned pointer to an `i32`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mink_rt_atomic_store_i32(ptr: *mut i32, val: i32) {
    // SAFETY: Caller guarantees valid aligned pointer to i32.
    unsafe { (&*(ptr as *const AtomicI32)).store(val, Ordering::SeqCst) };
}

/// Atomically adds `delta` to `*ptr` and returns the **new** value.
///
/// # Safety
/// `ptr` must be a valid, 4-byte aligned pointer to an `i32`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mink_rt_atomic_add_i32(ptr: *mut i32, delta: i32) -> i32 {
    // SAFETY: Caller guarantees valid aligned pointer to i32.
    let old = unsafe { (&*(ptr as *const AtomicI32)).fetch_add(delta, Ordering::SeqCst) };
    old.wrapping_add(delta)
}

/// # Safety
/// `ptr` must be a valid, 4-byte aligned pointer to an `i32`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mink_rt_atomic_swap_i32(ptr: *mut i32, new: i32) -> i32 {
    // SAFETY: Caller guarantees valid aligned pointer to i32.
    unsafe { (&*(ptr as *const AtomicI32)).swap(new, Ordering::SeqCst) }
}

/// # Safety
/// `ptr` must be a valid, 4-byte aligned pointer to an `i32`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mink_rt_atomic_cas_i32(ptr: *mut i32, old: i32, new: i32) -> u8 {
    // SAFETY: Caller guarantees valid aligned pointer to i32.
    let ok = unsafe {
        (&*(ptr as *const AtomicI32))
            .compare_exchange(old, new, Ordering::SeqCst, Ordering::SeqCst)
            .is_ok()
    };
    u8::from(ok)
}

/// # Safety
/// `ptr` must be a valid pointer to a Mink `bool` (`u8`, 0 or 1).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mink_rt_atomic_load_bool(ptr: *const u8) -> u8 {
    // SAFETY: Caller guarantees valid pointer to bool/u8.
    u8::from(unsafe { (&*(ptr as *const AtomicBool)).load(Ordering::SeqCst) })
}

/// # Safety
/// `ptr` must be a valid pointer to a Mink `bool` (`u8`, 0 or 1).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mink_rt_atomic_store_bool(ptr: *mut u8, val: u8) {
    // SAFETY: Caller guarantees valid pointer to bool/u8.
    unsafe { (&*(ptr as *const AtomicBool)).store(val != 0, Ordering::SeqCst) };
}

/// # Safety
/// `ptr` must be a valid pointer to a Mink `bool` (`u8`, 0 or 1).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mink_rt_atomic_swap_bool(ptr: *mut u8, new: u8) -> u8 {
    // SAFETY: Caller guarantees valid pointer to bool/u8.
    u8::from(unsafe { (&*(ptr as *const AtomicBool)).swap(new != 0, Ordering::SeqCst) })
}

/// # Safety
/// `ptr` must be a valid pointer to a Mink `bool` (`u8`, 0 or 1).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mink_rt_atomic_cas_bool(ptr: *mut u8, old: u8, new: u8) -> u8 {
    // SAFETY: Caller guarantees valid pointer to bool/u8.
    let ok = unsafe {
        (&*(ptr as *const AtomicBool))
            .compare_exchange(old != 0, new != 0, Ordering::SeqCst, Ordering::SeqCst)
            .is_ok()
    };
    u8::from(ok)
}
