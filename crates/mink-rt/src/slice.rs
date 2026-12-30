//! Runtime helpers for Mink `[]T` slices (`{ ptr: *mut u8, len: i64, cap: i64 }`).
//!
//! Backing buffers are allocated on Mink's GC heap with exact element `ptr_bitmap`
//! metadata so GC traces pointer-bearing slice elements, and `append` fires the
//! hybrid write barrier when mutating in place during concurrent marking.

use std::ptr;

use crate::gc::{
    ActiveMutatorGuard, mink_rt_write_barrier, mink_rt_write_barrier_desc,
    mink_rt_write_barrier_range,
};
use crate::heap::{MinkTypeDesc, PtrBitmap, alloc_array_bytes};

/// C-ABI layout matching Mink's 24-byte slice header.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct MinkSlice {
    pub ptr: *mut u8,
    pub len: i64,
    pub cap: i64,
}

#[inline]
unsafe fn write_mink_slice(out: *mut MinkSlice, slice: MinkSlice) {
    if out.is_null() {
        return;
    }
    // SAFETY: `out` points to a valid `MinkSlice` whose first word is `ptr`.
    unsafe {
        mink_rt_write_barrier(out as *mut *mut u8, slice.ptr);
        *out = slice;
    }
}

unsafe extern "C" {
    /// Allocates a GC-traced slice backing buffer of `cap` elements with `len = 0`
    /// (no zero-initialized elements exposed). Panics via `mink_rt_panic_raise` if `cap < 0`.
    ///
    /// # Safety
    /// `out` must be a valid writable pointer to a [`MinkSlice`].
    pub fn mink_rt_slice_alloc(
        elem_size: i64,
        elem_align: i64,
        cap: i64,
        elem_ptr_bitmap: u64,
        out: *mut MinkSlice,
    );

    /// Allocates a GC-traced slice backing buffer for `> 512B` pointer-bearing elements described
    /// by `elem_desc`. Panics via `mink_rt_panic_raise` if `cap < 0`.
    ///
    /// # Safety
    /// `elem_desc` and `out` must be valid pointers.
    pub fn mink_rt_slice_alloc_desc(cap: i64, elem_desc: *const MinkTypeDesc, out: *mut MinkSlice);

    /// Panics via `mink_rt_panic_raise` if `idx < 0 || idx >= len`.
    pub safe fn mink_rt_bounds_check(idx: i64, len: i64);

    /// Panics via `mink_rt_panic_raise` if `lo < 0 || hi < lo || hi > cap`.
    pub safe fn mink_rt_slice_bounds_check(lo: i64, hi: i64, cap: i64);
}

/// Implementation body tail-called by the `mink_rt_slice_alloc` assembly shim after checking `cap >= 0`.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mink_rt_slice_alloc_impl(
    elem_size: i64,
    elem_align: i64,
    cap: i64,
    elem_ptr_bitmap: u64,
    out: *mut MinkSlice,
) {
    debug_assert!(cap >= 0);
    let _mutator = ActiveMutatorGuard::enter();
    if cap == 0 || elem_size <= 0 {
        unsafe {
            write_mink_slice(
                out,
                MinkSlice {
                    ptr: ptr::null_mut(),
                    len: 0,
                    cap,
                },
            );
        }
        return;
    }
    let esize = elem_size as usize;
    let bytes = (cap as usize)
        .checked_mul(esize)
        .expect("slice allocation size overflow");
    let align = (elem_align as usize).max(1);
    let buf = alloc_array_bytes(bytes, align, esize, PtrBitmap::from_inline(elem_ptr_bitmap));
    unsafe {
        write_mink_slice(
            out,
            MinkSlice {
                ptr: buf,
                len: 0,
                cap,
            },
        );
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
    let _mutator = ActiveMutatorGuard::enter();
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
            write_mink_slice(
                out,
                MinkSlice {
                    ptr: old.ptr,
                    len: old.len + 1,
                    cap: old.cap,
                },
            );
        }
        return;
    }

    let new_cap = if old.cap <= 0 { 4 } else { old.cap * 2 };
    let new_bytes = (new_cap as usize)
        .checked_mul(esize)
        .expect("slice grow overflow");
    let new_ptr = alloc_array_bytes(
        new_bytes,
        ealign,
        esize,
        PtrBitmap::from_inline(elem_ptr_bitmap),
    );
    unsafe {
        if old.len > 0 && !old.ptr.is_null() && elem_size > 0 {
            // Shade `old.ptr` during concurrent mark so any unmarked pointers copied into a
            // newly allocated Black backing array remain traced via `old.ptr`.
            if elem_ptr_bitmap != 0 {
                mink_rt_write_barrier(ptr::null_mut(), old.ptr);
            }
            ptr::copy_nonoverlapping(old.ptr, new_ptr, (old.len as usize) * (elem_size as usize));
        }
        if elem_size > 0 {
            let dst = new_ptr.add((old.len as usize) * esize);
            // Shade incoming element pointers if allocated during concurrent mark.
            mink_rt_write_barrier_range(ptr::null(), elem_ptr, elem_size as usize, elem_ptr_bitmap);
            ptr::copy_nonoverlapping(elem_ptr, dst, elem_size as usize);
        }
        write_mink_slice(
            out,
            MinkSlice {
                ptr: new_ptr,
                len: old.len + 1,
                cap: new_cap,
            },
        );
    }
}

/// Implementation body tail-called by the `mink_rt_slice_alloc_desc` assembly shim after checking `cap >= 0`.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mink_rt_slice_alloc_desc_impl(
    cap: i64,
    elem_desc: *const MinkTypeDesc,
    out: *mut MinkSlice,
) {
    debug_assert!(cap >= 0);
    let _mutator = ActiveMutatorGuard::enter();
    let desc = if elem_desc.is_null() {
        MinkTypeDesc {
            size: 0,
            align: 1,
            ptr_bitmap: 0,
            ext_bitmap_ptr: ptr::null(),
            ext_bitmap_words: 0,
        }
    } else {
        unsafe { ptr::read_unaligned(elem_desc) }
    };
    if cap == 0 || desc.size == 0 {
        unsafe {
            write_mink_slice(
                out,
                MinkSlice {
                    ptr: ptr::null_mut(),
                    len: 0,
                    cap,
                },
            );
        }
        return;
    }
    let bytes = (cap as usize)
        .checked_mul(desc.size)
        .expect("slice allocation size overflow");
    let align = desc.align.max(1);
    let bitmap = unsafe { PtrBitmap::from_desc(elem_desc) };
    let buf = alloc_array_bytes(bytes, align, desc.size, bitmap);
    unsafe {
        write_mink_slice(
            out,
            MinkSlice {
                ptr: buf,
                len: 0,
                cap,
            },
        );
    }
}

/// Appends one `> 512B` element described by `elem_desc` to `*slice`, growing capacity
/// exponentially on Mink's GC heap when `len == cap`.
///
/// # Safety
/// `slice`, `elem_ptr`, `elem_desc`, and `out` must be valid pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mink_rt_slice_append_desc(
    slice: *const MinkSlice,
    elem_ptr: *const u8,
    elem_desc: *const MinkTypeDesc,
    out: *mut MinkSlice,
) {
    let _mutator = ActiveMutatorGuard::enter();
    let old = unsafe { *slice };
    let desc = if elem_desc.is_null() {
        MinkTypeDesc {
            size: 0,
            align: 1,
            ptr_bitmap: 0,
            ext_bitmap_ptr: ptr::null(),
            ext_bitmap_words: 0,
        }
    } else {
        unsafe { ptr::read_unaligned(elem_desc) }
    };
    let esize = desc.size.max(1);
    let ealign = desc.align.max(1);

    if old.len < old.cap && !old.ptr.is_null() {
        unsafe {
            let dst = old.ptr.add((old.len as usize) * esize);
            if desc.size > 0 {
                mink_rt_write_barrier_desc(dst, elem_ptr, elem_desc);
                ptr::copy_nonoverlapping(elem_ptr, dst, desc.size);
            }
            write_mink_slice(
                out,
                MinkSlice {
                    ptr: old.ptr,
                    len: old.len + 1,
                    cap: old.cap,
                },
            );
        }
        return;
    }

    let new_cap = if old.cap <= 0 { 4 } else { old.cap * 2 };
    let new_bytes = (new_cap as usize)
        .checked_mul(esize)
        .expect("slice grow overflow");
    let bitmap = unsafe { PtrBitmap::from_desc(elem_desc) };
    let has_ptrs = bitmap.has_pointers();
    let new_ptr = alloc_array_bytes(new_bytes, ealign, esize, bitmap);
    unsafe {
        if old.len > 0 && !old.ptr.is_null() && desc.size > 0 {
            if has_ptrs {
                mink_rt_write_barrier(ptr::null_mut(), old.ptr);
            }
            ptr::copy_nonoverlapping(old.ptr, new_ptr, (old.len as usize) * desc.size);
        }
        if desc.size > 0 {
            let dst = new_ptr.add((old.len as usize) * esize);
            mink_rt_write_barrier_desc(ptr::null(), elem_ptr, elem_desc);
            ptr::copy_nonoverlapping(elem_ptr, dst, desc.size);
        }
        write_mink_slice(
            out,
            MinkSlice {
                ptr: new_ptr,
                len: old.len + 1,
                cap: new_cap,
            },
        );
    }
}
