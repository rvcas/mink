//! GC-managed hash map backing Mink's `map[K]V` (8-byte reference handle).
//!
//! Supports arbitrary value layouts (`val_size` bytes), both fixed-width byte keys
//! (`KEY_KIND_BYTES = 0`: ints, uints, bool) and UTF-8 string keys (`KEY_KIND_STRING = 1`),
//! exact GC tracing of string keys & pointer-bearing values, concurrent-GC-safe resizing
//! via a strict-leaf `RwLock<MapTable>`, hybrid write barriers executed strictly outside
//! `table` locks, and automatic reclamation when unreachable.

use std::cell::UnsafeCell;
use std::ops::{Deref, DerefMut};
use std::ptr;
use std::slice;
use std::sync::atomic::{AtomicU32, Ordering};
use std::thread;

use crate::gc::{
    self, maybe_trigger_gc_on_alloc, mink_rt_write_barrier_range, write_barrier_ptr_bitmap,
};
use crate::heap::{
    CustomGcObj, GC_MARK_ACTIVE, MinkTypeDesc, PtrBitmap, global_heap, trace_bitmap,
};
use crate::string::MinkString;

pub const KEY_KIND_BYTES: i64 = 0;
pub const KEY_KIND_STRING: i64 = 1;

const CTRL_EMPTY: u8 = 0x80;
const CTRL_TOMB: u8 = 0xFE;

#[inline(always)]
fn h2_tag(hash: u64) -> u8 {
    (hash >> 57) as u8 // 0x00..=0x7F (never collides with CTRL_EMPTY / CTRL_TOMB)
}

#[inline(always)]
fn hash_u64(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[inline]
fn hash_bytes(bytes: &[u8]) -> u64 {
    let mut h = 0x9e37_79b9_7f4a_7c15u64 ^ (bytes.len() as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    let mut i = 0usize;
    let len = bytes.len();
    while i + 8 <= len {
        // SAFETY: `i + 8 <= len`.
        let word = unsafe { ptr::read_unaligned(bytes.as_ptr().add(i) as *const u64) };
        h = (h ^ word).wrapping_mul(0x517c_c1b7_2722_0a95);
        h = h.rotate_left(27);
        i += 8;
    }
    if i + 4 <= len {
        let word = unsafe { ptr::read_unaligned(bytes.as_ptr().add(i) as *const u32) };
        h = (h ^ u64::from(word)).wrapping_mul(0x517c_c1b7_2722_0a95);
        i += 4;
    }
    while i < len {
        h = (h ^ u64::from(bytes[i])).wrapping_mul(0x517c_c1b7_2722_0a95);
        i += 1;
    }
    h ^ (h >> 31)
}

/// Lightweight strict-leaf reader-writer spinlock (4 bytes, zero futex/poison overhead).
///
/// INVARIANT: Never held across blocking operations, syscalls, GC allocations, or safepoints.
struct SpinRwLock<T> {
    state: AtomicU32,
    data: UnsafeCell<T>,
}

const RW_WRITER: u32 = 1 << 31;

unsafe impl<T: Send + Sync> Sync for SpinRwLock<T> {}
unsafe impl<T: Send> Send for SpinRwLock<T> {}

struct SpinReadGuard<'a, T>(&'a SpinRwLock<T>);
struct SpinWriteGuard<'a, T>(&'a SpinRwLock<T>);

impl<T> Deref for SpinReadGuard<'_, T> {
    type Target = T;
    #[inline(always)]
    fn deref(&self) -> &T {
        unsafe { &*self.0.data.get() }
    }
}

impl<T> Drop for SpinReadGuard<'_, T> {
    #[inline(always)]
    fn drop(&mut self) {
        self.0.state.fetch_sub(1, Ordering::Release);
    }
}

impl<T> Deref for SpinWriteGuard<'_, T> {
    type Target = T;
    #[inline(always)]
    fn deref(&self) -> &T {
        unsafe { &*self.0.data.get() }
    }
}

impl<T> DerefMut for SpinWriteGuard<'_, T> {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut T {
        unsafe { &mut *self.0.data.get() }
    }
}

impl<T> Drop for SpinWriteGuard<'_, T> {
    #[inline(always)]
    fn drop(&mut self) {
        // Clear only `RW_WRITER` (never `store(0)`) so a concurrent `read()` that transiently
        // incremented the low reader bits before observing `RW_WRITER` never underflows `state`
        // to `u32::MAX` when backing out its `fetch_add(1)`.
        self.0.state.fetch_sub(RW_WRITER, Ordering::Release);
    }
}

impl<T> SpinRwLock<T> {
    #[inline]
    fn new(val: T) -> Self {
        Self {
            state: AtomicU32::new(0),
            data: UnsafeCell::new(val),
        }
    }

    #[inline(always)]
    fn read(&self) -> SpinReadGuard<'_, T> {
        let prev = self.state.fetch_add(1, Ordering::Acquire);
        if prev & RW_WRITER == 0 {
            return SpinReadGuard(self);
        }
        self.state.fetch_sub(1, Ordering::Relaxed);
        self.read_slow()
    }

    #[cold]
    #[inline(never)]
    fn read_slow(&self) -> SpinReadGuard<'_, T> {
        let mut spins = 0u32;
        loop {
            let s = self.state.load(Ordering::Relaxed);
            if s & RW_WRITER == 0
                && self
                    .state
                    .compare_exchange_weak(s, s + 1, Ordering::Acquire, Ordering::Relaxed)
                    .is_ok()
            {
                return SpinReadGuard(self);
            }
            spins += 1;
            if spins <= 32 {
                std::hint::spin_loop();
            } else {
                thread::yield_now();
                spins = 0;
            }
        }
    }

    #[inline(always)]
    fn write(&self) -> SpinWriteGuard<'_, T> {
        if self
            .state
            .compare_exchange(0, RW_WRITER, Ordering::Acquire, Ordering::Relaxed)
            .is_ok()
        {
            return SpinWriteGuard(self);
        }
        self.write_slow()
    }

    #[cold]
    #[inline(never)]
    fn write_slow(&self) -> SpinWriteGuard<'_, T> {
        let mut spins = 0u32;
        loop {
            if self.state.load(Ordering::Relaxed) == 0
                && self
                    .state
                    .compare_exchange_weak(0, RW_WRITER, Ordering::Acquire, Ordering::Relaxed)
                    .is_ok()
            {
                return SpinWriteGuard(self);
            }
            spins += 1;
            if spins <= 32 {
                std::hint::spin_loop();
            } else {
                thread::yield_now();
                spins = 0;
            }
        }
    }
}

/// Immutable type metadata for a `MinkMap` (read lock-free without touching `table`).
struct MapMeta {
    key_size: usize,
    val_size: usize,
    key_kind: i64,
    val_bitmap: PtrBitmap,
    has_ptrs: bool,
    is_fast_u64: bool,
}

impl MapMeta {
    #[inline(always)]
    fn key_ptr_bitmap(&self) -> u64 {
        if self.key_kind == KEY_KIND_STRING {
            1
        } else {
            0
        }
    }

    #[inline(always)]
    fn has_any_pointers(&self) -> bool {
        self.has_ptrs
    }

    #[inline(always)]
    fn key_stride(&self) -> usize {
        self.key_size.max(1)
    }

    #[inline(always)]
    fn val_stride(&self) -> usize {
        self.val_size.max(1)
    }

    #[inline(always)]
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

    #[inline(always)]
    unsafe fn hash_key(&self, key_ptr: *const u8) -> u64 {
        if self.key_kind == KEY_KIND_BYTES && self.key_size == 8 {
            return hash_u64(unsafe { ptr::read_unaligned(key_ptr as *const u64) });
        }
        let bytes = unsafe { self.key_bytes(key_ptr) };
        hash_bytes(bytes)
    }

    #[inline(always)]
    unsafe fn keys_equal(&self, a: *const u8, b: *const u8) -> bool {
        if self.key_kind == KEY_KIND_BYTES && self.key_size == 8 {
            return unsafe {
                ptr::read_unaligned(a as *const u64) == ptr::read_unaligned(b as *const u64)
            };
        }
        let ba = unsafe { self.key_bytes(a) };
        let bb = unsafe { self.key_bytes(b) };
        ba == bb
    }
}

/// Backing entry storage: interleaved `(u64, u64)` for 8B-key/8B-val maps (4 entries per cache
/// line), or generic byte arrays for arbitrary key/value layouts.
enum MapStorage {
    FastU64(Vec<(u64, u64)>),
    Generic { keys: Vec<u8>, vals: Vec<u8> },
}

/// Mutable backing table synchronized by a strict-leaf `SpinRwLock`.
///
/// INVARIANT: Methods on `MapTable` NEVER allocate from the Mink GC heap, NEVER poll GC
/// safepoints, and NEVER invoke write barriers or acquire `HEAP` / `GRAY_QUEUE`. All
/// backing vectors use the Rust system allocator and all GC barriers execute strictly
/// after releasing `MinkMap::table`.
struct MapTable {
    len: usize,
    used: usize, // occupied + tombstones
    cap: usize,
    ctrl: Vec<u8>,
    storage: MapStorage,
}

impl MapTable {
    fn new(meta: &MapMeta) -> Self {
        let cap = 8usize;
        let storage = if meta.is_fast_u64 {
            MapStorage::FastU64(vec![(0u64, 0u64); cap])
        } else {
            MapStorage::Generic {
                keys: vec![0u8; cap * meta.key_stride()],
                vals: vec![0u8; cap * meta.val_stride()],
            }
        };
        Self {
            len: 0,
            used: 0,
            cap,
            ctrl: vec![CTRL_EMPTY; cap],
            storage,
        }
    }

    #[inline(always)]
    fn slot_key_ptr(&self, meta: &MapMeta, slot: usize) -> *const u8 {
        match &self.storage {
            MapStorage::FastU64(entries) => (&entries[slot].0 as *const u64).cast::<u8>(),
            MapStorage::Generic { keys, .. } => unsafe {
                keys.as_ptr().add(slot * meta.key_stride())
            },
        }
    }

    #[inline(always)]
    fn slot_key_mut_ptr(&mut self, meta: &MapMeta, slot: usize) -> *mut u8 {
        match &mut self.storage {
            MapStorage::FastU64(entries) => (&mut entries[slot].0 as *mut u64).cast::<u8>(),
            MapStorage::Generic { keys, .. } => unsafe {
                keys.as_mut_ptr().add(slot * meta.key_stride())
            },
        }
    }

    #[inline(always)]
    fn slot_val_ptr(&self, meta: &MapMeta, slot: usize) -> *const u8 {
        match &self.storage {
            MapStorage::FastU64(entries) => (&entries[slot].1 as *const u64).cast::<u8>(),
            MapStorage::Generic { vals, .. } => unsafe {
                vals.as_ptr().add(slot * meta.val_stride())
            },
        }
    }

    #[inline(always)]
    fn slot_val_mut_ptr(&mut self, meta: &MapMeta, slot: usize) -> *mut u8 {
        match &mut self.storage {
            MapStorage::FastU64(entries) => (&mut entries[slot].1 as *mut u64).cast::<u8>(),
            MapStorage::Generic { vals, .. } => unsafe {
                vals.as_mut_ptr().add(slot * meta.val_stride())
            },
        }
    }

    #[inline]
    fn get_u64(&self, key: u64) -> Option<u64> {
        let MapStorage::FastU64(entries) = &self.storage else {
            return None;
        };
        let hash = hash_u64(key);
        let tag = h2_tag(hash);
        let mask = self.cap - 1;
        let mut idx = (hash as usize) & mask;
        let ctrl = self.ctrl.as_ptr();
        let ent = entries.as_ptr();
        loop {
            // SAFETY: `idx < self.cap == self.ctrl.len() == entries.len()`.
            let c = unsafe { *ctrl.add(idx) };
            if c == tag {
                let pair = unsafe { *ent.add(idx) };
                if pair.0 == key {
                    return Some(pair.1);
                }
            } else if c == CTRL_EMPTY {
                return None;
            }
            idx = (idx + 1) & mask;
        }
    }

    #[inline]
    fn set_u64(&mut self, key: u64, val: u64) {
        if (self.used + 1) * 10 >= self.cap * 7 {
            self.grow_u64();
        }
        let MapStorage::FastU64(entries) = &mut self.storage else {
            return;
        };
        let hash = hash_u64(key);
        let tag = h2_tag(hash);
        let mask = self.cap - 1;
        let mut idx = (hash as usize) & mask;
        let mut first_tombstone: Option<usize> = None;
        let ctrl = self.ctrl.as_mut_ptr();
        let ent = entries.as_mut_ptr();
        loop {
            // SAFETY: `idx < self.cap`.
            let c = unsafe { *ctrl.add(idx) };
            if c == tag {
                let pair = unsafe { &mut *ent.add(idx) };
                if pair.0 == key {
                    pair.1 = val;
                    return;
                }
            } else if c == CTRL_EMPTY {
                let target = first_tombstone.unwrap_or(idx);
                if first_tombstone.is_none() {
                    self.used += 1;
                }
                unsafe {
                    *ctrl.add(target) = tag;
                    *ent.add(target) = (key, val);
                }
                self.len += 1;
                return;
            } else if c == CTRL_TOMB && first_tombstone.is_none() {
                first_tombstone = Some(idx);
            }
            idx = (idx + 1) & mask;
        }
    }

    #[cold]
    #[inline(never)]
    fn grow_u64(&mut self) {
        let new_cap = if self.len * 4 < self.cap && self.cap > 8 {
            self.cap
        } else {
            self.cap * 2
        };
        let old_ctrl = std::mem::replace(&mut self.ctrl, vec![CTRL_EMPTY; new_cap]);
        let old_entries = match &mut self.storage {
            MapStorage::FastU64(e) => std::mem::replace(e, vec![(0u64, 0u64); new_cap]),
            MapStorage::Generic { .. } => return,
        };
        self.cap = new_cap;
        self.len = 0;
        self.used = 0;
        let mask = new_cap - 1;
        let MapStorage::FastU64(entries) = &mut self.storage else {
            return;
        };
        for (i, &c) in old_ctrl.iter().enumerate() {
            if c < 0x80 {
                let (k, v) = old_entries[i];
                let hash = hash_u64(k);
                let tag = h2_tag(hash);
                let mut idx = (hash as usize) & mask;
                while self.ctrl[idx] != CTRL_EMPTY {
                    idx = (idx + 1) & mask;
                }
                self.ctrl[idx] = tag;
                entries[idx] = (k, v);
                self.len += 1;
                self.used += 1;
            }
        }
    }

    unsafe fn find_slot(&self, meta: &MapMeta, key_ptr: *const u8) -> Option<usize> {
        let hash = unsafe { meta.hash_key(key_ptr) };
        let tag = h2_tag(hash);
        let mask = self.cap - 1;
        let mut idx = (hash as usize) & mask;
        for _ in 0..self.cap {
            let c = self.ctrl[idx];
            if c == tag {
                if unsafe { meta.keys_equal(self.slot_key_ptr(meta, idx), key_ptr) } {
                    return Some(idx);
                }
            } else if c == CTRL_EMPTY {
                return None;
            }
            idx = (idx + 1) & mask;
        }
        None
    }

    /// Reinserts an existing occupied `(key, val)` pair during `grow()` without invoking
    /// any write barriers (safe because `MinkMap::table` write lock excludes `trace_mink_map`).
    unsafe fn reinsert_no_barrier(
        &mut self,
        meta: &MapMeta,
        key_ptr: *const u8,
        val_ptr: *const u8,
    ) {
        let hash = unsafe { meta.hash_key(key_ptr) };
        let tag = h2_tag(hash);
        let mask = self.cap - 1;
        let mut idx = (hash as usize) & mask;
        loop {
            if self.ctrl[idx] == CTRL_EMPTY {
                self.ctrl[idx] = tag;
                self.len += 1;
                self.used += 1;
                unsafe {
                    if meta.key_size > 0 {
                        let dst_k = self.slot_key_mut_ptr(meta, idx);
                        ptr::copy_nonoverlapping(key_ptr, dst_k, meta.key_size);
                    }
                    if meta.val_size > 0 {
                        let dst_v = self.slot_val_mut_ptr(meta, idx);
                        ptr::copy_nonoverlapping(val_ptr, dst_v, meta.val_size);
                    }
                }
                return;
            }
            idx = (idx + 1) & mask;
        }
    }

    #[cold]
    #[inline(never)]
    unsafe fn grow(&mut self, meta: &MapMeta) {
        if meta.is_fast_u64 {
            self.grow_u64();
            return;
        }
        // If most slots are tombstones from deletions, rehash at the same capacity to reclaim them.
        let new_cap = if self.len * 4 < self.cap && self.cap > 8 {
            self.cap
        } else {
            self.cap * 2
        };
        let old_ctrl = std::mem::replace(&mut self.ctrl, vec![CTRL_EMPTY; new_cap]);
        let (old_keys, old_vals) = match &mut self.storage {
            MapStorage::Generic { keys, vals } => (
                std::mem::replace(keys, vec![0u8; new_cap * meta.key_stride()]),
                std::mem::replace(vals, vec![0u8; new_cap * meta.val_stride()]),
            ),
            MapStorage::FastU64(_) => return,
        };
        self.cap = new_cap;
        self.len = 0;
        self.used = 0;

        for (i, &c) in old_ctrl.iter().enumerate() {
            if c < 0x80 {
                let kp = unsafe { old_keys.as_ptr().add(i * meta.key_stride()) };
                let vp = unsafe { old_vals.as_ptr().add(i * meta.val_stride()) };
                unsafe { self.reinsert_no_barrier(meta, kp, vp) };
            }
        }
    }

    unsafe fn set(
        &mut self,
        meta: &MapMeta,
        key_ptr: *const u8,
        val_ptr: *const u8,
        capture_old: bool,
        old_ptrs: &mut Vec<usize>,
    ) {
        if meta.is_fast_u64 && !capture_old {
            let k = unsafe { ptr::read_unaligned(key_ptr as *const u64) };
            let v = unsafe { ptr::read_unaligned(val_ptr as *const u64) };
            self.set_u64(k, v);
            return;
        }
        if (self.used + 1) * 10 >= self.cap * 7 {
            unsafe { self.grow(meta) };
        }
        let hash = unsafe { meta.hash_key(key_ptr) };
        let tag = h2_tag(hash);
        let mask = self.cap - 1;
        let mut idx = (hash as usize) & mask;
        let mut first_tombstone: Option<usize> = None;
        for _ in 0..self.cap {
            let c = self.ctrl[idx];
            if c == CTRL_EMPTY {
                let target = first_tombstone.unwrap_or(idx);
                if first_tombstone.is_none() {
                    self.used += 1;
                }
                self.ctrl[target] = tag;
                self.len += 1;
                unsafe {
                    if meta.key_size > 0 {
                        let dst_k = self.slot_key_mut_ptr(meta, target);
                        ptr::copy_nonoverlapping(key_ptr, dst_k, meta.key_size);
                    }
                    if meta.val_size > 0 {
                        let dst_v = self.slot_val_mut_ptr(meta, target);
                        ptr::copy_nonoverlapping(val_ptr, dst_v, meta.val_size);
                    }
                }
                return;
            } else if c == tag {
                if unsafe { meta.keys_equal(self.slot_key_ptr(meta, idx), key_ptr) } {
                    if meta.val_size > 0 {
                        if capture_old && meta.val_bitmap.has_pointers() {
                            meta.val_bitmap.trace(
                                self.slot_val_ptr(meta, idx) as usize,
                                meta.val_size,
                                old_ptrs,
                            );
                        }
                        let dst_v = self.slot_val_mut_ptr(meta, idx);
                        unsafe {
                            ptr::copy_nonoverlapping(val_ptr, dst_v, meta.val_size);
                        }
                    }
                    return;
                }
            } else if c == CTRL_TOMB && first_tombstone.is_none() {
                first_tombstone = Some(idx);
            }
            idx = (idx + 1) & mask;
        }
    }

    unsafe fn get(&self, meta: &MapMeta, key_ptr: *const u8, out_val_ptr: *mut u8) -> u8 {
        if meta.is_fast_u64 {
            let k = unsafe { ptr::read_unaligned(key_ptr as *const u64) };
            return if let Some(v) = self.get_u64(k) {
                if !out_val_ptr.is_null() {
                    unsafe { ptr::write_unaligned(out_val_ptr as *mut u64, v) };
                }
                1
            } else {
                if !out_val_ptr.is_null() {
                    unsafe { ptr::write_unaligned(out_val_ptr as *mut u64, 0) };
                }
                0
            };
        }
        if let Some(slot) = unsafe { self.find_slot(meta, key_ptr) } {
            if meta.val_size > 0 && !out_val_ptr.is_null() {
                unsafe {
                    ptr::copy_nonoverlapping(
                        self.slot_val_ptr(meta, slot),
                        out_val_ptr,
                        meta.val_size,
                    );
                }
            }
            1
        } else {
            if meta.val_size > 0 && !out_val_ptr.is_null() {
                unsafe {
                    ptr::write_bytes(out_val_ptr, 0, meta.val_size);
                }
            }
            0
        }
    }

    unsafe fn delete(
        &mut self,
        meta: &MapMeta,
        key_ptr: *const u8,
        capture_old: bool,
        old_ptrs: &mut Vec<usize>,
    ) {
        if let Some(slot) = unsafe { self.find_slot(meta, key_ptr) } {
            if capture_old {
                let k_bitmap = meta.key_ptr_bitmap();
                if k_bitmap != 0 && meta.key_size > 0 {
                    trace_bitmap(
                        self.slot_key_ptr(meta, slot) as usize,
                        meta.key_size,
                        k_bitmap,
                        old_ptrs,
                    );
                }
                if meta.val_bitmap.has_pointers() && meta.val_size > 0 {
                    meta.val_bitmap.trace(
                        self.slot_val_ptr(meta, slot) as usize,
                        meta.val_size,
                        old_ptrs,
                    );
                }
            }
            self.ctrl[slot] = CTRL_TOMB;
            self.len -= 1;
        }
    }

    #[inline]
    fn delete_u64(&mut self, key: u64) {
        if self.cap == 0 {
            return;
        }
        let h = hash_u64(key);
        let tag = h2_tag(h);
        let mask = self.cap - 1;
        let mut idx = (h as usize) & mask;
        let ctrl_ptr = self.ctrl.as_mut_ptr();
        let MapStorage::FastU64(ref entries) = self.storage else {
            return;
        };
        let ent_ptr = entries.as_ptr();
        loop {
            let c = unsafe { *ctrl_ptr.add(idx) };
            if c == CTRL_EMPTY {
                return;
            }
            if c == tag && unsafe { (*ent_ptr.add(idx)).0 } == key {
                unsafe { *ctrl_ptr.add(idx) = CTRL_TOMB };
                self.len -= 1;
                return;
            }
            idx = (idx + 1) & mask;
        }
    }

    fn trace(&self, meta: &MapMeta, out_ptrs: &mut Vec<usize>) {
        let k_bitmap = meta.key_ptr_bitmap();
        let val_has_ptrs = meta.val_bitmap.has_pointers();
        if k_bitmap == 0 && !val_has_ptrs {
            return;
        }
        for (i, &c) in self.ctrl.iter().enumerate() {
            if c >= 0x80 {
                continue;
            }
            if k_bitmap != 0 && meta.key_size > 0 {
                trace_bitmap(
                    self.slot_key_ptr(meta, i) as usize,
                    meta.key_size,
                    k_bitmap,
                    out_ptrs,
                );
            }
            if val_has_ptrs && meta.val_size > 0 {
                meta.val_bitmap
                    .trace(self.slot_val_ptr(meta, i) as usize, meta.val_size, out_ptrs);
            }
        }
    }
}

struct MinkMap {
    meta: MapMeta,
    table: SpinRwLock<MapTable>,
}

impl MinkMap {
    fn new(key_size: usize, val_size: usize, key_kind: i64, val_bitmap: PtrBitmap) -> Self {
        let has_ptrs = key_kind == KEY_KIND_STRING || val_bitmap.has_pointers();
        let is_fast_u64 = key_kind == KEY_KIND_BYTES && key_size == 8 && val_size == 8;
        let meta = MapMeta {
            key_size,
            val_size,
            key_kind,
            val_bitmap,
            has_ptrs,
            is_fast_u64,
        };
        let table = MapTable::new(&meta);
        Self {
            meta,
            table: SpinRwLock::new(table),
        }
    }
}

unsafe fn trace_mink_map(ptr: *mut u8, out_ptrs: &mut Vec<usize>) {
    let m = unsafe { &*(ptr as *const MinkMap) };
    if !m.meta.has_any_pointers() {
        return;
    }
    // Safe to take blocking `.read()` lock: `gc.rs` invokes `trace_fn` strictly outside
    // `HEAP`, and `MinkMap::table` is a strict leaf lock (never held across barriers or STW).
    let table = m.table.read();
    table.trace(&m.meta, out_ptrs);
}

unsafe fn drop_mink_map(ptr: *mut u8) {
    let _ = unsafe { Box::from_raw(ptr as *mut MinkMap) };
}

fn alloc_map_with_bitmap(
    ksize: usize,
    vsize: usize,
    key_kind: i64,
    val_bitmap: PtrBitmap,
) -> *mut u8 {
    maybe_trigger_gc_on_alloc();
    let map = Box::new(MinkMap::new(ksize, vsize, key_kind, val_bitmap));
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

/// Allocates a new empty GC-managed Mink map handle.
#[unsafe(no_mangle)]
pub extern "C" fn mink_rt_map_new(
    key_size: i64,
    val_size: i64,
    key_kind: i64,
    val_ptr_bitmap: u64,
) -> *mut u8 {
    let ksize = key_size.max(0) as usize;
    let vsize = val_size.max(0) as usize;
    alloc_map_with_bitmap(
        ksize,
        vsize,
        key_kind,
        PtrBitmap::from_inline(val_ptr_bitmap),
    )
}

/// Allocates a new empty GC-managed Mink map handle for `> 512B` value types described by
/// `val_desc`.
///
/// # Safety
/// `val_desc` must be null or point to a valid [`MinkTypeDesc`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mink_rt_map_new_desc(
    key_size: i64,
    key_kind: i64,
    val_desc: *const MinkTypeDesc,
) -> *mut u8 {
    let ksize = key_size.max(0) as usize;
    let vsize = if val_desc.is_null() {
        0
    } else {
        unsafe { ptr::read_unaligned(val_desc).size }
    };
    let val_bitmap = unsafe { PtrBitmap::from_desc(val_desc) };
    alloc_map_with_bitmap(ksize, vsize, key_kind, val_bitmap)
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
    let table = m.table.read();
    table.len as i64
}

/// Specialized fast-path insert/update for 8-byte non-pointer `map[int]int` (and `u64`/`i64`).
///
/// # Safety
/// `map` must be a valid pointer returned by [`mink_rt_map_new`] with 8-byte byte keys & values.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mink_rt_map_set_i64(map: *mut u8, key: u64, val: u64) {
    if map.is_null() {
        return;
    }
    let m = unsafe { &*(map as *const MinkMap) };
    let mut table = m.table.write();
    table.set_u64(key, val);
}

/// Specialized fast-path lookup for 8-byte non-pointer `map[int]int` (and `u64`/`i64`).
///
/// # Safety
/// `map` must be a valid pointer returned by [`mink_rt_map_new`] and `out_val` must be writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mink_rt_map_get_i64(map: *const u8, key: u64, out_val: *mut u64) -> u8 {
    if map.is_null() {
        return 0;
    }
    let m = unsafe { &*(map as *const MinkMap) };
    let table = m.table.read();
    if let Some(v) = table.get_u64(key) {
        if !out_val.is_null() {
            unsafe { ptr::write_unaligned(out_val, v) };
        }
        1
    } else {
        if !out_val.is_null() {
            unsafe { ptr::write_unaligned(out_val, 0) };
        }
        0
    }
}

/// Specialized fast-path delete for 8-byte non-pointer `map[int]V` (and `u64`/`i64` keys)
/// whose values also contain no pointers (no write barriers or stack staging).
///
/// # Safety
/// `map` must be a valid pointer returned by [`mink_rt_map_new`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mink_rt_map_delete_i64(map: *mut u8, key: u64) {
    if map.is_null() {
        return;
    }
    let m = unsafe { &*(map as *const MinkMap) };
    if m.meta.is_fast_u64 {
        let mut table = m.table.write();
        table.delete_u64(key);
        return;
    }
    let key_bytes = key.to_ne_bytes();
    unsafe { mink_rt_map_delete(map, key_bytes.as_ptr()) };
}

/// Inserts or updates `(key, val)` in `map`.
///
/// # Safety
/// `map`, `key_ptr`, and `val_ptr` must be valid pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mink_rt_map_set(map: *mut u8, key_ptr: *const u8, val_ptr: *const u8) {
    if map.is_null() {
        return;
    }
    let m = unsafe { &*(map as *const MinkMap) };
    if !m.meta.has_any_pointers() {
        let mut table = m.table.write();
        let mut empty = Vec::new();
        unsafe { table.set(&m.meta, key_ptr, val_ptr, false, &mut empty) };
        return;
    }
    let _mutator = gc::ActiveMutatorGuard::enter();
    let mut old_ptrs = Vec::new();
    let mark_active;
    {
        let mut table = m.table.write();
        mark_active = GC_MARK_ACTIVE.load(Ordering::Relaxed);
        unsafe { table.set(&m.meta, key_ptr, val_ptr, mark_active, &mut old_ptrs) };
    }
    // Hybrid Yuasa + Dijkstra write barriers run strictly OUTSIDE `m.table` (never nesting
    // `m.table` -> `HEAP`). Because `_mutator` keeps this thread active throughout, Phase 3 STW
    // cannot terminate marking until all shaded pointers have been pushed to `GRAY_QUEUE`.
    if mark_active || GC_MARK_ACTIVE.load(Ordering::Relaxed) {
        if !old_ptrs.is_empty() {
            gc::shade_addrs(&old_ptrs);
        }
        let k_bitmap = m.meta.key_ptr_bitmap();
        if k_bitmap != 0 && m.meta.key_size > 0 && !key_ptr.is_null() {
            unsafe {
                mink_rt_write_barrier_range(ptr::null(), key_ptr, m.meta.key_size, k_bitmap);
            }
        }
        if m.meta.val_bitmap.has_pointers() && m.meta.val_size > 0 && !val_ptr.is_null() {
            unsafe {
                write_barrier_ptr_bitmap(ptr::null(), val_ptr, m.meta.val_size, &m.meta.val_bitmap);
            }
        }
    }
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
    if !m.meta.has_any_pointers() {
        let table = m.table.read();
        return unsafe { table.get(&m.meta, key_ptr, out_val_ptr) };
    }
    let _mutator = gc::ActiveMutatorGuard::enter();
    let mut old_ptrs = Vec::new();
    let mark_active;
    let found;
    {
        let table = m.table.read();
        mark_active = GC_MARK_ACTIVE.load(Ordering::Relaxed);
        if mark_active
            && !out_val_ptr.is_null()
            && m.meta.val_size > 0
            && m.meta.val_bitmap.has_pointers()
        {
            // Yuasa deletion barrier: capture any pointers previously in `out_val_ptr` before
            // overwriting or zeroing so concurrent mark cannot lose them.
            m.meta
                .val_bitmap
                .trace(out_val_ptr as usize, m.meta.val_size, &mut old_ptrs);
        }
        found = unsafe { table.get(&m.meta, key_ptr, out_val_ptr) };
    }
    // Run hybrid Yuasa + Dijkstra barriers strictly OUTSIDE `m.table` (keeping `m.table` a
    // strict leaf lock) while `_mutator` prevents Phase 3 STW from terminating marking early.
    if mark_active || GC_MARK_ACTIVE.load(Ordering::Relaxed) {
        if !old_ptrs.is_empty() {
            gc::shade_addrs(&old_ptrs);
        }
        if found != 0
            && !out_val_ptr.is_null()
            && m.meta.val_size > 0
            && m.meta.val_bitmap.has_pointers()
        {
            unsafe {
                write_barrier_ptr_bitmap(
                    ptr::null(),
                    out_val_ptr,
                    m.meta.val_size,
                    &m.meta.val_bitmap,
                );
            }
        }
    }
    found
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
    let m = unsafe { &*(map as *const MinkMap) };
    if !m.meta.has_any_pointers() {
        let mut table = m.table.write();
        let mut empty = Vec::new();
        unsafe { table.delete(&m.meta, key_ptr, false, &mut empty) };
        return;
    }
    let _mutator = gc::ActiveMutatorGuard::enter();
    let mut old_ptrs = Vec::new();
    {
        let mut table = m.table.write();
        let mark_active = GC_MARK_ACTIVE.load(Ordering::Relaxed);
        unsafe { table.delete(&m.meta, key_ptr, mark_active, &mut old_ptrs) };
    }
    if !old_ptrs.is_empty() {
        gc::shade_addrs(&old_ptrs);
    }
}

/// Snapshots all occupied entries of `map` into freshly allocated GC-managed key and (optional)
/// value [`crate::slice::MinkSlice`]s for `for k, v := range m`.
///
/// # Safety
/// `out_keys` must be a valid writable pointer to a `MinkSlice`. `out_vals`, if non-null, must
/// also be a valid writable pointer to a `MinkSlice`.
#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn mink_rt_map_entries(
    map: *const u8,
    out_keys: *mut crate::slice::MinkSlice,
    out_vals: *mut crate::slice::MinkSlice,
) {
    let _mutator = gc::ActiveMutatorGuard::enter();
    let empty_slice = crate::slice::MinkSlice {
        ptr: ptr::null_mut(),
        len: 0,
        cap: 0,
    };
    if map.is_null() {
        if !out_keys.is_null() {
            unsafe {
                gc::mink_rt_write_barrier(out_keys as *mut *mut u8, ptr::null_mut());
                *out_keys = empty_slice;
            }
        }
        if !out_vals.is_null() {
            unsafe {
                gc::mink_rt_write_barrier(out_vals as *mut *mut u8, ptr::null_mut());
                *out_vals = empty_slice;
            }
        }
        return;
    }

    let m = unsafe { &*(map as *const MinkMap) };
    let key_size = m.meta.key_size;
    let val_size = m.meta.val_size;
    let key_bitmap = PtrBitmap::Inline(m.meta.key_ptr_bitmap());
    let val_bitmap = m.meta.val_bitmap.clone();
    let want_vals = !out_vals.is_null();

    // Phase A (strict leaf lock): copy raw occupied key/value bytes out of the table.
    let (count, key_bytes, val_bytes) = {
        let table = m.table.read();
        let n = table.len;
        let mut kb = Vec::with_capacity(n * key_size);
        let mut vb = if want_vals {
            Vec::with_capacity(n * val_size)
        } else {
            Vec::new()
        };
        for slot in 0..table.cap {
            if table.ctrl[slot] < 0x80 {
                if key_size > 0 {
                    let kp = table.slot_key_ptr(&m.meta, slot);
                    kb.extend_from_slice(unsafe { slice::from_raw_parts(kp, key_size) });
                }
                if want_vals && val_size > 0 {
                    let vp = table.slot_val_ptr(&m.meta, slot);
                    vb.extend_from_slice(unsafe { slice::from_raw_parts(vp, val_size) });
                }
            }
        }
        (n, kb, vb)
    };

    // Phase B (lock dropped): allocate GC-managed backing arrays and populate slices.
    if !out_keys.is_null() {
        let kbuf = if count == 0 || key_size == 0 {
            ptr::null_mut()
        } else {
            let align = key_size.min(8).next_power_of_two().max(1);
            let buf = crate::heap::alloc_array_bytes(key_bytes.len(), align, key_size, key_bitmap);
            unsafe {
                ptr::copy_nonoverlapping(key_bytes.as_ptr(), buf, key_bytes.len());
            }
            buf
        };
        unsafe {
            gc::mink_rt_write_barrier(out_keys as *mut *mut u8, kbuf);
            *out_keys = crate::slice::MinkSlice {
                ptr: kbuf,
                len: count as i64,
                cap: count as i64,
            };
        }
    }

    if want_vals {
        let vbuf = if count == 0 || val_size == 0 {
            ptr::null_mut()
        } else {
            let align = val_size.min(8).next_power_of_two().max(1);
            let buf = crate::heap::alloc_array_bytes(val_bytes.len(), align, val_size, val_bitmap);
            unsafe {
                ptr::copy_nonoverlapping(val_bytes.as_ptr(), buf, val_bytes.len());
            }
            buf
        };
        unsafe {
            gc::mink_rt_write_barrier(out_vals as *mut *mut u8, vbuf);
            *out_vals = crate::slice::MinkSlice {
                ptr: vbuf,
                len: count as i64,
                cap: count as i64,
            };
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicBool;
    use std::sync::{Arc, Barrier};
    use std::thread;

    use super::*;
    use crate::gc::{
        mink_rt_gc_collect, mink_rt_gc_register_global, mink_rt_gc_safepoint,
        mink_rt_gc_unregister_globals,
    };
    use crate::heap::SCALAR_PTR_DESC;
    use crate::std_rt::alloc_mink_string;

    struct GlobalRootGuard(u64);
    impl Drop for GlobalRootGuard {
        fn drop(&mut self) {
            mink_rt_gc_unregister_globals(self.0);
        }
    }

    #[test]
    fn mink_map_concurrent_resize_and_gc_stress() {
        // Hold active mutator state across allocation -> root registration so a concurrent GC
        // running in a sibling test cannot sweep `map_ptr` before `root_slot` is registered.
        gc::enter_mutator();
        let map_ptr = mink_rt_map_new(
            std::mem::size_of::<MinkString>() as i64,
            std::mem::size_of::<MinkString>() as i64,
            KEY_KIND_STRING,
            1,
        );
        let mut root_slot: *mut u8 = map_ptr;
        let owner_tag: u64 = 0x5152_5354_0000_0042;
        unsafe {
            mink_rt_gc_register_global(
                (&mut root_slot as *mut *mut u8).cast::<u8>(),
                &SCALAR_PTR_DESC,
                owner_tag,
            );
        }
        gc::leave_mutator();
        let _guard = GlobalRootGuard(owner_tag);

        let stop = Arc::new(AtomicBool::new(false));
        let stop_gc = Arc::clone(&stop);
        // Synchronize start before workers enter mutator state (zero active mutators at barrier).
        let start = Arc::new(Barrier::new(4));
        let start_gc = Arc::clone(&start);
        let gc_thread = thread::spawn(move || {
            start_gc.wait();
            let mut cycles = 0usize;
            while cycles == 0 || !stop_gc.load(Ordering::Acquire) {
                mink_rt_gc_collect();
                cycles += 1;
            }
            assert!(cycles > 0);
        });

        let map_addr = map_ptr as usize;
        let workers: Vec<_> = (0..3)
            .map(|tid| {
                let start_w = Arc::clone(&start);
                thread::spawn(move || {
                    start_w.wait();
                    gc::enter_mutator();
                    let m = map_addr as *mut u8;
                    for i in 0..800usize {
                        let k_text = format!("t{tid}_k{i}");
                        let v_text = format!("t{tid}_v{i}");
                        let k = alloc_mink_string(&k_text);
                        let v = alloc_mink_string(&v_text);
                        unsafe {
                            mink_rt_map_set(
                                m,
                                (&k as *const MinkString).cast::<u8>(),
                                (&v as *const MinkString).cast::<u8>(),
                            );
                        }
                        if i % 3 == 0 {
                            // Overwrite with updated value.
                            let v2_text = format!("t{tid}_v2_{i}");
                            let v2 = alloc_mink_string(&v2_text);
                            unsafe {
                                mink_rt_map_set(
                                    m,
                                    (&k as *const MinkString).cast::<u8>(),
                                    (&v2 as *const MinkString).cast::<u8>(),
                                );
                            }
                        }
                        if i % 5 == 0 {
                            unsafe {
                                mink_rt_map_delete(m, (&k as *const MinkString).cast::<u8>());
                            }
                        }
                        if i % 16 == 0 {
                            mink_rt_gc_safepoint();
                        }
                    }
                    gc::leave_mutator();
                })
            })
            .collect();

        for w in workers {
            w.join().expect("map stress mutator thread panicked");
        }
        stop.store(true, Ordering::Release);
        gc_thread.join().expect("map stress GC thread panicked");

        // Run two full collections after stress, then verify every surviving key/value is intact!
        mink_rt_gc_collect();
        mink_rt_gc_collect();

        let mut expected_survivors = 0i64;
        for tid in 0..3usize {
            for i in 0..800usize {
                let k_text = format!("t{tid}_k{i}");
                let k = MinkString {
                    ptr: k_text.as_ptr(),
                    len: k_text.len() as i64,
                };
                let mut out = MinkString {
                    ptr: ptr::null(),
                    len: 0,
                };
                let found = unsafe {
                    mink_rt_map_get(
                        map_ptr,
                        (&k as *const MinkString).cast::<u8>(),
                        (&mut out as *mut MinkString).cast::<u8>(),
                    )
                };
                if i % 5 == 0 {
                    assert_eq!(found, 0, "deleted key {k_text} must remain absent");
                } else {
                    expected_survivors += 1;
                    assert_eq!(
                        found, 1,
                        "surviving key {k_text} lost during concurrent GC/resize"
                    );
                    let got = unsafe { std::str::from_utf8(out.as_bytes()).expect("valid utf8") };
                    let expected = if i % 3 == 0 {
                        format!("t{tid}_v2_{i}")
                    } else {
                        format!("t{tid}_v{i}")
                    };
                    assert_eq!(got, expected, "corrupted value for {k_text}");
                }
            }
        }
        assert_eq!(unsafe { mink_rt_map_len(map_ptr) }, expected_survivors);
    }

    #[test]
    fn mink_map_tombstone_churn_8_to_8192_with_concurrent_gc() {
        gc::enter_mutator();
        let map_ptr = mink_rt_map_new(
            std::mem::size_of::<MinkString>() as i64,
            std::mem::size_of::<MinkString>() as i64,
            KEY_KIND_STRING,
            1,
        );
        let mut root_slot: *mut u8 = map_ptr;
        let owner_tag: u64 = 0x5152_5354_0000_8192;
        unsafe {
            mink_rt_gc_register_global(
                (&mut root_slot as *mut *mut u8).cast::<u8>(),
                &SCALAR_PTR_DESC,
                owner_tag,
            );
        }
        gc::leave_mutator();
        let _guard = GlobalRootGuard(owner_tag);

        let stop = Arc::new(AtomicBool::new(false));
        let stop_gc1 = Arc::clone(&stop);
        let stop_gc2 = Arc::clone(&stop);

        // External non-mutator GC thread.
        let gc_ext = thread::spawn(move || {
            while !stop_gc1.load(Ordering::Acquire) {
                mink_rt_gc_collect();
            }
        });
        // Active mutator GC thread exercising leave/re-enter around concurrent collections.
        let gc_mut = thread::spawn(move || {
            gc::enter_mutator();
            while !stop_gc2.load(Ordering::Acquire) {
                mink_rt_gc_collect();
            }
            gc::leave_mutator();
        });

        // 4 worker threads grow the map from cap = 8 -> 8192 (4 * 900 = 3600 simultaneously live
        // entries > 0.7 * 4096), then delete 80% (heavy tombstone churn) and insert/delete fresh
        // transient keys to trigger same-capacity tombstone rehashes under continuous concurrent GC.
        const THREADS: usize = 4;
        const KEYS_PER_THREAD: usize = 900;
        let map_addr = map_ptr as usize;

        // Phase 1: Grow map from cap 8 -> >= 8192 (all 3600 keys live simultaneously).
        let phase1_workers: Vec<_> = (0..THREADS)
            .map(|tid| {
                thread::spawn(move || {
                    gc::enter_mutator();
                    let m = map_addr as *mut u8;
                    for i in 0..KEYS_PER_THREAD {
                        let k = alloc_mink_string(&format!("c{tid}_k{i}"));
                        let v = alloc_mink_string(&format!("c{tid}_v{i}"));
                        unsafe {
                            mink_rt_map_set(
                                m,
                                (&k as *const MinkString).cast::<u8>(),
                                (&v as *const MinkString).cast::<u8>(),
                            );
                        }
                        if i % 32 == 0 {
                            mink_rt_gc_safepoint();
                        }
                    }
                    gc::leave_mutator();
                })
            })
            .collect();
        for w in phase1_workers {
            w.join().expect("phase 1 grow worker panicked");
        }

        let cap_after_grow = {
            let m = unsafe { &*(map_ptr as *const MinkMap) };
            m.table.read().cap
        };
        assert!(
            cap_after_grow >= 8192,
            "expected map capacity to reach at least 8192 after 3600 inserts, got {cap_after_grow}"
        );

        // Phase 2 & 3: Delete 80% of entries (flooding with tombstones), then churn transient
        // insert+delete keys to force same-capacity tombstone-reclaim rehashes.
        let phase2_workers: Vec<_> = (0..THREADS)
            .map(|tid| {
                thread::spawn(move || {
                    gc::enter_mutator();
                    let m = map_addr as *mut u8;

                    for i in 0..KEYS_PER_THREAD {
                        if i % 5 != 0 {
                            let k = alloc_mink_string(&format!("c{tid}_k{i}"));
                            unsafe {
                                mink_rt_map_delete(m, (&k as *const MinkString).cast::<u8>());
                            }
                            if i % 32 == 0 {
                                mink_rt_gc_safepoint();
                            }
                        }
                    }

                    for j in 0..600usize {
                        let k = alloc_mink_string(&format!("c{tid}_tmp{j}"));
                        let v = alloc_mink_string(&format!("c{tid}_tmpv{j}"));
                        unsafe {
                            mink_rt_map_set(
                                m,
                                (&k as *const MinkString).cast::<u8>(),
                                (&v as *const MinkString).cast::<u8>(),
                            );
                            mink_rt_map_delete(m, (&k as *const MinkString).cast::<u8>());
                        }
                        if j % 32 == 0 {
                            mink_rt_gc_safepoint();
                        }
                    }

                    gc::leave_mutator();
                })
            })
            .collect();

        for w in phase2_workers {
            w.join().expect("phase 2 tombstone churn worker panicked");
        }
        stop.store(true, Ordering::Release);
        gc_ext.join().expect("external GC thread panicked");
        gc_mut.join().expect("mutator GC thread panicked");

        mink_rt_gc_collect();
        mink_rt_gc_collect();

        let cap = {
            let m = unsafe { &*(map_ptr as *const MinkMap) };
            m.table.read().cap
        };
        assert!(
            cap >= 8192,
            "expected map capacity to remain at least 8192, got {cap}"
        );

        let mut expected_survivors = 0i64;
        for tid in 0..THREADS {
            for i in 0..KEYS_PER_THREAD {
                let k_text = format!("c{tid}_k{i}");
                let k = MinkString {
                    ptr: k_text.as_ptr(),
                    len: k_text.len() as i64,
                };
                let mut out = MinkString {
                    ptr: ptr::null(),
                    len: 0,
                };
                let found = unsafe {
                    mink_rt_map_get(
                        map_ptr,
                        (&k as *const MinkString).cast::<u8>(),
                        (&mut out as *mut MinkString).cast::<u8>(),
                    )
                };
                if i % 5 == 0 {
                    expected_survivors += 1;
                    assert_eq!(found, 1, "survivor {k_text} lost during tombstone churn");
                    let got = unsafe { std::str::from_utf8(out.as_bytes()).expect("valid utf8") };
                    assert_eq!(got, format!("c{tid}_v{i}"));
                } else {
                    assert_eq!(found, 0, "deleted key {k_text} reappeared");
                }
            }
        }
        assert_eq!(unsafe { mink_rt_map_len(map_ptr) }, expected_survivors);
    }

    #[test]
    fn mink_map_external_non_mutator_set_get_delete_survives_concurrent_gc_spam() {
        use crate::slice::MinkSlice;
        use crate::string::mink_rt_bytes_to_str;

        static STRING_DESC: MinkTypeDesc = MinkTypeDesc {
            size: std::mem::size_of::<MinkString>(),
            align: std::mem::align_of::<MinkString>(),
            ptr_bitmap: 1,
            ext_bitmap_ptr: ptr::null(),
            ext_bitmap_words: 0,
        };

        let owner_tag: u64 = 0x5152_5354_0000_6A01;
        let mut map_slot = Box::new(ptr::null_mut::<u8>());
        let mut key_slot = Box::new(MinkString {
            ptr: ptr::null(),
            len: 0,
        });
        let mut val_slot = Box::new(MinkString {
            ptr: ptr::null(),
            len: 0,
        });
        let mut out_slot = Box::new(MinkString {
            ptr: ptr::null(),
            len: 0,
        });

        // Register all 4 slots BEFORE allocating so `GlobalRootGuard` unregisters before drop.
        {
            let _m = gc::MutatorGuard::enter();
            *map_slot = mink_rt_map_new(
                std::mem::size_of::<MinkString>() as i64,
                std::mem::size_of::<MinkString>() as i64,
                KEY_KIND_STRING,
                1,
            );
            unsafe {
                mink_rt_gc_register_global(
                    (&mut *map_slot as *mut *mut u8).cast::<u8>(),
                    &SCALAR_PTR_DESC,
                    owner_tag,
                );
                mink_rt_gc_register_global(
                    (&mut *key_slot as *mut MinkString).cast::<u8>(),
                    &STRING_DESC,
                    owner_tag,
                );
                mink_rt_gc_register_global(
                    (&mut *val_slot as *mut MinkString).cast::<u8>(),
                    &STRING_DESC,
                    owner_tag,
                );
                mink_rt_gc_register_global(
                    (&mut *out_slot as *mut MinkString).cast::<u8>(),
                    &STRING_DESC,
                    owner_tag,
                );
            }
        }
        let _root_guard = GlobalRootGuard(owner_tag);

        let stop = Arc::new(AtomicBool::new(false));
        let stop_gc = Arc::clone(&stop);
        let gc_thread = thread::spawn(move || {
            while !stop_gc.load(Ordering::Acquire) {
                mink_rt_gc_collect();
            }
        });

        let map_addr = (*map_slot) as usize;
        let key_addr = (&mut *key_slot as *mut MinkString) as usize;
        let val_addr = (&mut *val_slot as *mut MinkString) as usize;
        let out_addr = (&mut *out_slot as *mut MinkString) as usize;

        // Run strictly on an external non-mutator OS thread (never calling `enter_mutator`).
        let ext_worker = thread::spawn(move || {
            assert!(!gc::is_mutator_active());
            let map_ptr = map_addr as *mut u8;
            let key_ptr = key_addr as *mut MinkString;
            let val_ptr = val_addr as *mut MinkString;
            let out_ptr = out_addr as *mut MinkString;
            let empty_slice = MinkSlice {
                ptr: ptr::null_mut(),
                len: 0,
                cap: 0,
            };

            for i in 0..400usize {
                let k_text = format!("map-ext-k-{i:04}");
                let v_text = format!("map-ext-payload-{i:04}-0123456789abcdef");
                let k_slice = MinkSlice {
                    ptr: k_text.as_ptr() as *mut u8,
                    len: k_text.len() as i64,
                    cap: k_text.len() as i64,
                };
                let v_slice = MinkSlice {
                    ptr: v_text.as_ptr() as *mut u8,
                    len: v_text.len() as i64,
                    cap: v_text.len() as i64,
                };

                unsafe {
                    mink_rt_bytes_to_str(&k_slice, key_ptr);
                    mink_rt_bytes_to_str(&v_slice, val_ptr);
                    assert!(!gc::is_mutator_active());

                    // Insert into map, then immediately clear `val_ptr` so the map holds the
                    // sole GC reference to `v_text`'s backing buffer.
                    mink_rt_map_set(map_ptr, key_ptr.cast::<u8>(), val_ptr.cast::<u8>());
                    assert!(!gc::is_mutator_active());
                    mink_rt_bytes_to_str(&empty_slice, val_ptr);

                    // Move pointer from map -> GLOBAL_ROOTS `out_ptr`, then immediately delete
                    // from map while the GC thread spams concurrent mark/sweep cycles.
                    let found =
                        mink_rt_map_get(map_ptr, key_ptr.cast::<u8>(), out_ptr.cast::<u8>());
                    assert_eq!(found, 1, "round {i}: map_get missed freshly inserted key");
                    assert!(!gc::is_mutator_active());

                    mink_rt_map_delete(map_ptr, key_ptr.cast::<u8>());
                    assert!(!gc::is_mutator_active());
                }

                if i % 8 == 0 {
                    mink_rt_gc_collect();
                }

                let got_bytes = unsafe { (*out_ptr).as_bytes() };
                assert_eq!(
                    got_bytes,
                    v_text.as_bytes(),
                    "round {i}: GC corrupted live MinkString moved out of map by non-mutator thread"
                );

                // Verify miss path zeroes `out_ptr` safely while running Yuasa barrier.
                let found_after_del =
                    unsafe { mink_rt_map_get(map_ptr, key_ptr.cast::<u8>(), out_ptr.cast::<u8>()) };
                assert_eq!(found_after_del, 0);
                assert!(unsafe { (*out_ptr).ptr.is_null() });
                assert!(!gc::is_mutator_active());
            }
        });

        ext_worker.join().expect("external map worker panicked");
        stop.store(true, Ordering::Release);
        gc_thread.join().expect("map GC spam thread panicked");
        assert_eq!(unsafe { mink_rt_map_len(*map_slot) }, 0);
    }
}
