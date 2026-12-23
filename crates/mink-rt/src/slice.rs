//! Runtime helpers for Mink `[]T` slices (`{ ptr: *mut u8, len: i64, cap: i64 }`).
//!
//! Backing buffers are allocated on Mink's GC heap with exact element `ptr_bitmap`
//! metadata so GC traces pointer-bearing slice elements, and `append` fires the
//! hybrid write barrier when mutating in place during concurrent marking.

use std::ptr;

use crate::gc::mink_rt_write_barrier_range;
use crate::heap::alloc_array_bytes;
use crate::mink_rt_panic;

/// C-ABI layout matching Mink's 24-byte slice header.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct MinkSlice {
    pub ptr: *mut u8,
    pub len: i64,
    pub cap: i64,
}

/// Allocates a GC-traced slice backing buffer of `cap` elements with `len = 0`
/// (no zero-initialized elements exposed).
///
/// # Safety
/// `out` must be a valid writable pointer to a [`MinkSlice`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mink_rt_slice_alloc(
    elem_size: i64,
    elem_align: i64,
    cap: i64,
    elem_ptr_bitmap: u64,
    out: *mut MinkSlice,
) {
    if cap < 0 {
        let msg = b"negative slice capacity in make";
        unsafe { mink_rt_panic(msg.as_ptr(), msg.len()) };
    }
    if cap == 0 || elem_size <= 0 {
        unsafe {
            *out = MinkSlice {
                ptr: ptr::null_mut(),
                len: 0,
                cap,
            };
        }
        return;
    }
    let esize = elem_size as usize;
    let bytes = (cap as usize)
        .checked_mul(esize)
        .expect("slice allocation size overflow");
    let align = (elem_align as usize).max(1);
    let buf = alloc_array_bytes(bytes, align, esize, elem_ptr_bitmap);
    unsafe {
        *out = MinkSlice {
            ptr: buf,
            len: 0,
            cap,
        };
    }
}

/// Appends one element (at `elem_ptr`, `elem_size` bytes) to `*slice`, growing capacity
/// exponentially on Mink's GC span heap when `len == cap`, and writes the updated header to `*out`.
///
/// # Safety
/// `slice`, `elem_ptr`, and `out` must be valid pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mink_rt_slice_append(
    slice: *const MinkSlice,
    elem_ptr: *const u8,
    elem_size: i64,
    elem_align: i64,
    elem_ptr_bitmap: u64,
    out: *mut MinkSlice,
) {
    let old = unsafe { *slice };
    let esize = (elem_size as usize).max(1);
    let ealign = (elem_align as usize).max(1);

    if old.len < old.cap && !old.ptr.is_null() {
        unsafe {
            let dst = old.ptr.add((old.len as usize) * esize);
            if elem_size > 0 {
                mink_rt_write_barrier_range(dst, elem_ptr, elem_size as usize, elem_ptr_bitmap);
                ptr::copy_nonoverlapping(elem_ptr, dst, elem_size as usize);
            }
            *out = MinkSlice {
                ptr: old.ptr,
                len: old.len + 1,
                cap: old.cap,
            };
        }
        return;
    }

    let new_cap = if old.cap <= 0 { 4 } else { old.cap * 2 };
    let new_bytes = (new_cap as usize)
        .checked_mul(esize)
        .expect("slice grow overflow");
    let new_ptr = alloc_array_bytes(new_bytes, ealign, esize, elem_ptr_bitmap);
    unsafe {
        if old.len > 0 && !old.ptr.is_null() && elem_size > 0 {
            ptr::copy_nonoverlapping(old.ptr, new_ptr, (old.len as usize) * (elem_size as usize));
        }
        if elem_size > 0 {
            let dst = new_ptr.add((old.len as usize) * esize);
            // Shade incoming element pointers if allocated during concurrent mark.
            mink_rt_write_barrier_range(ptr::null(), elem_ptr, elem_size as usize, elem_ptr_bitmap);
            ptr::copy_nonoverlapping(elem_ptr, dst, elem_size as usize);
        }
        *out = MinkSlice {
            ptr: new_ptr,
            len: old.len + 1,
            cap: new_cap,
        };
    }
}

/// Panics if `idx < 0 || idx >= len`.
#[unsafe(no_mangle)]
pub extern "C" fn mink_rt_bounds_check(idx: i64, len: i64) {
    if idx < 0 || idx >= len {
        let msg = b"index out of bounds";
        unsafe { mink_rt_panic(msg.as_ptr(), msg.len()) };
    }
}

/// Panics if `lo < 0 || hi < lo || hi > cap`.
#[unsafe(no_mangle)]
pub extern "C" fn mink_rt_slice_bounds_check(lo: i64, hi: i64, cap: i64) {
    if lo < 0 || hi < lo || hi > cap {
        let msg = b"slice bounds out of range";
        unsafe { mink_rt_panic(msg.as_ptr(), msg.len()) };
    }
}
