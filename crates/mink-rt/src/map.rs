//! GC-managed hash map backing Mink's `map[K]V` (8-byte reference handle).
//!
//! Supports arbitrary value layouts (`val_size` bytes), both fixed-width byte keys
//! (`KEY_KIND_BYTES = 0`: ints, uints, bool) and UTF-8 string keys (`KEY_KIND_STRING = 1`),
//! exact GC tracing of string keys & pointer-bearing values, hybrid write barriers,
//! and automatic reclamation when unreachable.

use std::ptr;
use std::slice;

use crate::gc::{maybe_trigger_gc_on_alloc, mink_rt_write_barrier_range};
use crate::heap::{CustomGcObj, global_heap, trace_bitmap};
use crate::string::MinkString;

pub const KEY_KIND_BYTES: i64 = 0;
pub const KEY_KIND_STRING: i64 = 1;

#[derive(Clone, Copy, PartialEq, Eq)]
enum SlotState {
    Empty,
    Occupied,
    Tombstone,
}

struct MinkMap {
    key_size: usize,
    val_size: usize,
    key_kind: i64,
    val_ptr_bitmap: u64,
    len: usize,
    used: usize, // occupied + tombstones
    cap: usize,
    states: Vec<SlotState>,
    keys: Vec<u8>,
    vals: Vec<u8>,
}

impl MinkMap {
    fn new(key_size: usize, val_size: usize, key_kind: i64, val_ptr_bitmap: u64) -> Self {
        let cap = 8usize;
        Self {
            key_size,
            val_size,
            key_kind,
            val_ptr_bitmap,
            len: 0,
            used: 0,
            cap,
            states: vec![SlotState::Empty; cap],
            keys: vec![0u8; cap * key_size.max(1)],
            vals: vec![0u8; cap * val_size.max(1)],
        }
    }

    fn key_ptr_bitmap(&self) -> u64 {
        if self.key_kind == KEY_KIND_STRING {
            1
        } else {
            0
        }
    }

    unsafe fn key_bytes<'a>(&self, key_ptr: *const u8) -> &'a [u8] {
        if self.key_kind == KEY_KIND_STRING {
            let s = unsafe { &*(key_ptr as *const MinkString) };
            unsafe { s.as_bytes() }
        } else if self.key_size == 0 {
            &[]
        } else {
            unsafe { slice::from_raw_parts(key_ptr, self.key_size) }
        }
    }

    fn slot_key_ptr(&self, slot: usize) -> *const u8 {
        unsafe { self.keys.as_ptr().add(slot * self.key_size.max(1)) }
    }

    fn slot_key_mut_ptr(&mut self, slot: usize) -> *mut u8 {
        unsafe { self.keys.as_mut_ptr().add(slot * self.key_size.max(1)) }
    }

    fn slot_val_ptr(&self, slot: usize) -> *const u8 {
        unsafe { self.vals.as_ptr().add(slot * self.val_size.max(1)) }
    }

    fn slot_val_mut_ptr(&mut self, slot: usize) -> *mut u8 {
        unsafe { self.vals.as_mut_ptr().add(slot * self.val_size.max(1)) }
    }

    unsafe fn hash_key(&self, key_ptr: *const u8) -> u64 {
        let bytes = unsafe { self.key_bytes(key_ptr) };
        fnv1a(bytes)
    }

    unsafe fn keys_equal(&self, a: *const u8, b: *const u8) -> bool {
        let ba = unsafe { self.key_bytes(a) };
        let bb = unsafe { self.key_bytes(b) };
        ba == bb
    }

    unsafe fn find_slot(&self, key_ptr: *const u8) -> Option<usize> {
        let mask = self.cap - 1;
        let mut idx = (unsafe { self.hash_key(key_ptr) } as usize) & mask;
        for _ in 0..self.cap {
            match self.states[idx] {
                SlotState::Empty => return None,
                SlotState::Occupied => {
                    if unsafe { self.keys_equal(self.slot_key_ptr(idx), key_ptr) } {
                        return Some(idx);
                    }
                }
                SlotState::Tombstone => {}
            }
            idx = (idx + 1) & mask;
        }
        None
    }

    unsafe fn grow(&mut self) {
        let new_cap = self.cap * 2;
        let old_states = std::mem::replace(&mut self.states, vec![SlotState::Empty; new_cap]);
        let old_keys = std::mem::replace(&mut self.keys, vec![0u8; new_cap * self.key_size.max(1)]);
        let old_vals = std::mem::replace(&mut self.vals, vec![0u8; new_cap * self.val_size.max(1)]);
        self.cap = new_cap;
        self.len = 0;
        self.used = 0;

        for (i, &state) in old_states.iter().enumerate() {
            if state == SlotState::Occupied {
                let kp = unsafe { old_keys.as_ptr().add(i * self.key_size.max(1)) };
                let vp = unsafe { old_vals.as_ptr().add(i * self.val_size.max(1)) };
                unsafe { self.set(kp, vp) };
            }
        }
    }

    unsafe fn set(&mut self, key_ptr: *const u8, val_ptr: *const u8) {
        if (self.used + 1) * 10 >= self.cap * 7 {
            unsafe { self.grow() };
        }
        let k_bitmap = self.key_ptr_bitmap();
        let v_bitmap = self.val_ptr_bitmap;
        let mask = self.cap - 1;
        let mut idx = (unsafe { self.hash_key(key_ptr) } as usize) & mask;
        let mut first_tombstone: Option<usize> = None;
        for _ in 0..self.cap {
            match self.states[idx] {
                SlotState::Empty => {
                    let target = first_tombstone.unwrap_or(idx);
                    if first_tombstone.is_none() {
                        self.used += 1;
                    }
                    self.states[target] = SlotState::Occupied;
                    self.len += 1;
                    unsafe {
                        if self.key_size > 0 {
                            let dst_k = self.slot_key_mut_ptr(target);
                            mink_rt_write_barrier_range(
                                ptr::null(),
                                key_ptr,
                                self.key_size,
                                k_bitmap,
                            );
                            ptr::copy_nonoverlapping(key_ptr, dst_k, self.key_size);
                        }
                        if self.val_size > 0 {
                            let dst_v = self.slot_val_mut_ptr(target);
                            mink_rt_write_barrier_range(
                                ptr::null(),
                                val_ptr,
                                self.val_size,
                                v_bitmap,
                            );
                            ptr::copy_nonoverlapping(val_ptr, dst_v, self.val_size);
                        }
                    }
                    return;
                }
                SlotState::Occupied => {
                    if unsafe { self.keys_equal(self.slot_key_ptr(idx), key_ptr) } {
                        unsafe {
                            if self.val_size > 0 {
                                let dst_v = self.slot_val_mut_ptr(idx);
                                mink_rt_write_barrier_range(
                                    dst_v,
                                    val_ptr,
                                    self.val_size,
                                    v_bitmap,
                                );
                                ptr::copy_nonoverlapping(val_ptr, dst_v, self.val_size);
                            }
                        }
                        return;
                    }
                }
                SlotState::Tombstone => {
                    if first_tombstone.is_none() {
                        first_tombstone = Some(idx);
                    }
                }
            }
            idx = (idx + 1) & mask;
        }
    }

    unsafe fn get(&self, key_ptr: *const u8, out_val_ptr: *mut u8) -> u8 {
        if let Some(slot) = unsafe { self.find_slot(key_ptr) } {
            if self.val_size > 0 {
                unsafe {
                    ptr::copy_nonoverlapping(self.slot_val_ptr(slot), out_val_ptr, self.val_size);
                }
            }
            1
        } else {
            0
        }
    }

    unsafe fn delete(&mut self, key_ptr: *const u8) {
        if let Some(slot) = unsafe { self.find_slot(key_ptr) } {
            // Yuasa snapshot barrier before clearing deleted key/value pointers.
            let k_bitmap = self.key_ptr_bitmap();
            let v_bitmap = self.val_ptr_bitmap;
            unsafe {
                if k_bitmap != 0 {
                    mink_rt_write_barrier_range(
                        self.slot_key_ptr(slot),
                        ptr::null(),
                        self.key_size,
                        k_bitmap,
                    );
                }
                if v_bitmap != 0 {
                    mink_rt_write_barrier_range(
                        self.slot_val_ptr(slot),
                        ptr::null(),
                        self.val_size,
                        v_bitmap,
                    );
                }
            }
            self.states[slot] = SlotState::Tombstone;
            self.len -= 1;
        }
    }

    fn trace(&self, out_ptrs: &mut Vec<usize>) {
        let k_bitmap = self.key_ptr_bitmap();
        let v_bitmap = self.val_ptr_bitmap;
        if k_bitmap == 0 && v_bitmap == 0 {
            return;
        }
        for (i, &state) in self.states.iter().enumerate() {
            if state != SlotState::Occupied {
                continue;
            }
            if k_bitmap != 0 {
                trace_bitmap(
                    self.slot_key_ptr(i) as usize,
                    self.key_size,
                    k_bitmap,
                    out_ptrs,
                );
            }
            if v_bitmap != 0 {
                trace_bitmap(
                    self.slot_val_ptr(i) as usize,
                    self.val_size,
                    v_bitmap,
                    out_ptrs,
                );
            }
        }
    }
}

unsafe fn trace_mink_map(ptr: *mut u8, out_ptrs: &mut Vec<usize>) {
    let m = unsafe { &*(ptr as *const MinkMap) };
    m.trace(out_ptrs);
}

unsafe fn drop_mink_map(ptr: *mut u8) {
    let _ = unsafe { Box::from_raw(ptr as *mut MinkMap) };
}

fn fnv1a(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

/// Allocates a new empty GC-managed Mink map handle.
#[unsafe(no_mangle)]
pub extern "C" fn mink_rt_map_new(
    key_size: i64,
    val_size: i64,
    key_kind: i64,
    val_ptr_bitmap: u64,
) -> *mut u8 {
    maybe_trigger_gc_on_alloc();
    let ksize = key_size.max(0) as usize;
    let vsize = val_size.max(0) as usize;
    let map = Box::new(MinkMap::new(ksize, vsize, key_kind, val_ptr_bitmap));
    let raw = Box::into_raw(map) as *mut u8;
    let approx = std::mem::size_of::<MinkMap>() + 8 * (ksize.max(1) + vsize.max(1) + 1);
    {
        let mut heap = global_heap().lock().expect("mink heap lock poisoned");
        heap.register_custom(CustomGcObj {
            ptr: raw,
            approx_bytes: approx,
            marked: false,
            trace_fn: trace_mink_map,
            drop_fn: drop_mink_map,
        });
    }
    raw
}

/// Returns the number of live entries in `map`.
///
/// # Safety
/// `map` must be a valid pointer returned by [`mink_rt_map_new`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mink_rt_map_len(map: *const u8) -> i64 {
    if map.is_null() {
        return 0;
    }
    let m = unsafe { &*(map as *const MinkMap) };
    m.len as i64
}

/// Inserts or updates `(key, val)` in `map`.
///
/// # Safety
/// `map`, `key_ptr`, and `val_ptr` must be valid pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mink_rt_map_set(map: *mut u8, key_ptr: *const u8, val_ptr: *const u8) {
    let m = unsafe { &mut *(map as *mut MinkMap) };
    unsafe { m.set(key_ptr, val_ptr) };
}

/// Looks up `key_ptr` in `map`. If found, copies the value into `out_val_ptr` and returns `1`;
/// otherwise returns `0`.
///
/// # Safety
/// `map`, `key_ptr`, and `out_val_ptr` must be valid pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mink_rt_map_get(
    map: *const u8,
    key_ptr: *const u8,
    out_val_ptr: *mut u8,
) -> u8 {
    if map.is_null() {
        return 0;
    }
    let m = unsafe { &*(map as *const MinkMap) };
    unsafe { m.get(key_ptr, out_val_ptr) }
}

/// Deletes `key_ptr` from `map` if present.
///
/// # Safety
/// `map` and `key_ptr` must be valid pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mink_rt_map_delete(map: *mut u8, key_ptr: *const u8) {
    if map.is_null() {
        return;
    }
    let m = unsafe { &mut *(map as *mut MinkMap) };
    unsafe { m.delete(key_ptr) };
}
