//! Runtime helpers for Mink `string` values (`{ ptr: *const u8, len: i64 }`).

use std::ptr;
use std::slice;

use crate::heap::mink_rt_alloc;

/// C-ABI layout matching Mink's 16-byte immutable `string` fat value.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct MinkString {
    pub ptr: *const u8,
    pub len: i64,
}

impl MinkString {
    /// Returns the string's byte slice.
    ///
    /// # Safety
    /// `self.ptr` must be valid for reads of `self.len` bytes when `self.len > 0`.
    pub unsafe fn as_bytes(&self) -> &[u8] {
        if self.len <= 0 || self.ptr.is_null() {
            &[]
        } else {
            // SAFETY: Caller upholds validity of `(self.ptr, self.len)`.
            unsafe { slice::from_raw_parts(self.ptr, self.len as usize) }
        }
    }
}

/// Compares two Mink strings for byte equality. Returns `1` if equal, `0` otherwise.
///
/// # Safety
/// `a` and `b` must be valid pointers to initialized [`MinkString`] headers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mink_rt_str_eq(a: *const MinkString, b: *const MinkString) -> u8 {
    // SAFETY: Caller guarantees valid string headers.
    let sa = unsafe { (*a).as_bytes() };
    let sb = unsafe { (*b).as_bytes() };
    u8::from(sa == sb)
}

/// Concatenates two Mink strings into a newly heap-allocated string written to `*out`.
///
/// # Safety
/// `a`, `b`, and `out` must be valid pointers to [`MinkString`] headers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mink_rt_str_concat(
    a: *const MinkString,
    b: *const MinkString,
    out: *mut MinkString,
) {
    // SAFETY: Caller guarantees valid string headers.
    let sa = unsafe { (*a).as_bytes() };
    let sb = unsafe { (*b).as_bytes() };
    let total = sa.len() + sb.len();
    if total == 0 {
        unsafe {
            *out = MinkString {
                ptr: ptr::null(),
                len: 0,
            };
        }
        return;
    }
    let buf = mink_rt_alloc(total, 1, ptr::null());
    unsafe {
        if !sa.is_empty() {
            ptr::copy_nonoverlapping(sa.as_ptr(), buf, sa.len());
        }
        if !sb.is_empty() {
            ptr::copy_nonoverlapping(sb.as_ptr(), buf.add(sa.len()), sb.len());
        }
        *out = MinkString {
            ptr: buf,
            len: total as i64,
        };
    }
}
