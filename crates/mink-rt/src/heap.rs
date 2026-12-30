//! Go-inspired segregated size-class span allocator with tri-color mark-sweep GC support.
//!
//! Small objects (<= 2048 bytes) are carved out of 16 KiB size-class spans with
//! per-slot allocation bitmaps, mark bitmaps, free lists for reclaimed slots,
//! and type descriptors (`ptr_bitmap`) recording exact GC pointer offsets.
//! Objects larger than 2048 bytes receive dedicated large spans that are returned
//! directly to the system allocator when swept.

use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use crate::gc;

const SPAN_BYTES: usize = 64 * 1024;

/// Initial heap growth trigger before automatic concurrent GC kicks in (4 MiB, matching Go's GOGC floor).
const MIN_GC_THRESHOLD: usize = 4 * 1024 * 1024;

/// Size classes (in bytes) for small segregated spans.
const SIZE_CLASSES: &[usize] = &[
    8, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 1024, 2048,
];

/// Runtime type descriptor emitted by the compiler for GC-managed allocations.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct MinkTypeDesc {
    pub size: usize,
    pub align: usize,
    /// Bit `i` (0..64) is set when the 8-byte word at byte offset `i * 8` holds a GC pointer
    /// (covering bytes `0..512`).
    pub ptr_bitmap: u64,
    /// Pointer to overflow bitmap words covering bytes `>= 512` (null when `ext_bitmap_words == 0`).
    pub ext_bitmap_ptr: *const u64,
    /// Number of 64-bit words at `ext_bitmap_ptr`.
    pub ext_bitmap_words: usize,
}

// SAFETY: Compiler-emitted descriptors point to immutable static `.rodata` bitmap words.
unsafe impl Sync for MinkTypeDesc {}

/// Static descriptor for a single 8-byte GC pointer slot (`*T`, `map[K]V`, `chan T`).
pub static SCALAR_PTR_DESC: MinkTypeDesc = MinkTypeDesc {
    size: 8,
    align: 8,
    ptr_bitmap: 1,
    ext_bitmap_ptr: ptr::null(),
    ext_bitmap_words: 0,
};

/// Owned GC pointer bitmap stored in heap metadata (`Span::traces`, `MinkMap`, `ChanInner`,
/// `GrayItem`). Uses zero heap allocations for objects `<= 512B` (`None`/`Inline`) and
/// `Arc<[u64]>` for objects `> 512B` (`Ext`) so metadata never dangles across JIT unloads.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum PtrBitmap {
    None,
    Inline(u64),
    Ext { lo: u64, ext: Arc<[u64]> },
}

impl PtrBitmap {
    #[inline]
    pub(crate) fn from_inline(bm: u64) -> Self {
        if bm == 0 {
            Self::None
        } else {
            Self::Inline(bm)
        }
    }

    /// Copies pointer bitmap words out of a compiler-emitted [`MinkTypeDesc`].
    ///
    /// # Safety
    /// When `type_desc` is non-null, it must point to a readable `MinkTypeDesc` whose
    /// `ext_bitmap_ptr` is readable for `ext_bitmap_words` `u64`s whenever non-null.
    pub(crate) unsafe fn from_desc(type_desc: *const MinkTypeDesc) -> Self {
        if type_desc.is_null() {
            return Self::None;
        }
        let desc = unsafe { ptr::read_unaligned(type_desc) };
        if !desc.ext_bitmap_ptr.is_null() && desc.ext_bitmap_words > 0 {
            let raw =
                unsafe { std::slice::from_raw_parts(desc.ext_bitmap_ptr, desc.ext_bitmap_words) };
            let mut trimmed_len = raw.len();
            while trimmed_len > 0 && raw[trimmed_len - 1] == 0 {
                trimmed_len -= 1;
            }
            if trimmed_len > 0 {
                return Self::Ext {
                    lo: desc.ptr_bitmap,
                    ext: Arc::from(&raw[..trimmed_len]),
                };
            }
        }
        Self::from_inline(desc.ptr_bitmap)
    }

    #[inline]
    pub(crate) fn has_pointers(&self) -> bool {
        !matches!(self, Self::None)
    }

    pub(crate) fn trace(&self, base_addr: usize, size: usize, out_ptrs: &mut Vec<usize>) {
        match self {
            Self::None => {}
            Self::Inline(bm) => trace_bitmap_word(base_addr, size, 0, *bm, out_ptrs),
            Self::Ext { lo, ext } => {
                trace_bitmap_word(base_addr, size, 0, *lo, out_ptrs);
                for (k, &w) in ext.iter().enumerate() {
                    trace_bitmap_word(base_addr, size, (k + 1) * 64, w, out_ptrs);
                }
            }
        }
    }
}

/// Snapshot of allocation activity for diagnostics and escape-analysis tests.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct AllocStats {
    pub alloc_count: u64,
    pub bytes_allocated: u64,
}

/// Snapshot of garbage collector statistics across the runtime.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct GcStats {
    pub collections: u64,
    pub live_objects: u64,
    pub live_bytes: u64,
    pub total_freed: u64,
    pub write_barrier_shades: u64,
    pub next_gc_threshold: u64,
}

thread_local! {
    static THREAD_ALLOC_COUNT: Cell<u64> = const { Cell::new(0) };
    static THREAD_BYTES_ALLOCATED: Cell<u64> = const { Cell::new(0) };
}

/// Returns cumulative allocation counts performed on the calling thread.
#[inline(never)]
pub fn thread_alloc_stats() -> AllocStats {
    AllocStats {
        alloc_count: THREAD_ALLOC_COUNT.with(Cell::get),
        bytes_allocated: THREAD_BYTES_ALLOCATED.with(Cell::get),
    }
}

#[inline(never)]
fn record_thread_alloc(actual_size: usize) {
    THREAD_ALLOC_COUNT.with(|c| c.set(c.get() + 1));
    THREAD_BYTES_ALLOCATED.with(|b| b.set(b.get() + actual_size as u64));
}

/// Global flag set during concurrent mark (between STW mark-setup and STW mark-term).
/// When `true`, new allocations are allocated Black and the hybrid write barrier is active.
/// Polled inline by JIT/AOT write barrier fast paths before calling into the runtime.
#[unsafe(no_mangle)]
pub static mink_rt_gc_mark_active: AtomicBool = AtomicBool::new(false);
const _: () = assert!(std::mem::size_of::<AtomicBool>() == 1);
pub(crate) use mink_rt_gc_mark_active as GC_MARK_ACTIVE;
pub(crate) static GC_ALLOC_BLACK: AtomicBool = AtomicBool::new(false);
/// True only during the brief Phase 4 sweep window while `HEAP` resets span bitmaps.
pub(crate) static GC_SWEEPING: AtomicBool = AtomicBool::new(false);
/// Bumped during STW Phase 1 and Phase 3 to invalidate all thread-local allocation caches atomically.
pub(crate) static GC_CACHE_EPOCH: AtomicU64 = AtomicU64::new(1);

pub(crate) static GC_COLLECTIONS: AtomicU64 = AtomicU64::new(0);
pub(crate) static GC_LIVE_OBJECTS: AtomicU64 = AtomicU64::new(0);
pub(crate) static GC_LIVE_BYTES: AtomicU64 = AtomicU64::new(0);
pub(crate) static GC_TOTAL_FREED: AtomicU64 = AtomicU64::new(0);
pub(crate) static GC_WB_SHADES: AtomicU64 = AtomicU64::new(0);
pub(crate) static GC_PERCENT: AtomicUsize = AtomicUsize::new(100);
pub(crate) static GC_MIN_THRESHOLD: AtomicUsize = AtomicUsize::new(MIN_GC_THRESHOLD);
pub(crate) static GC_NEXT_THRESHOLD: AtomicUsize = AtomicUsize::new(MIN_GC_THRESHOLD);

/// Configures Go-style GC growth target percentage (`100` = trigger GC at 2x surviving live bytes).
pub fn set_gc_percent(percent: usize) {
    GC_PERCENT.store(percent, Ordering::Relaxed);
    let live = GC_LIVE_BYTES.load(Ordering::Relaxed) as usize;
    let min_t = GC_MIN_THRESHOLD.load(Ordering::Relaxed);
    let goal = live.saturating_mul(100 + percent) / 100;
    GC_NEXT_THRESHOLD.store(goal.max(min_t), Ordering::Release);
}

/// Configures the minimum heap threshold in bytes before automatic GC triggers.
pub fn set_min_gc_threshold(bytes: usize) {
    let clamped = bytes.max(4096);
    GC_MIN_THRESHOLD.store(clamped, Ordering::Relaxed);
    let live = GC_LIVE_BYTES.load(Ordering::Relaxed) as usize;
    let pct = GC_PERCENT.load(Ordering::Relaxed);
    let goal = live.saturating_mul(100 + pct) / 100;
    GC_NEXT_THRESHOLD.store(goal.max(clamped), Ordering::Release);
}

/// Returns a snapshot of global GC counters.
pub fn gc_stats() -> GcStats {
    GcStats {
        collections: GC_COLLECTIONS.load(Ordering::Relaxed),
        live_objects: GC_LIVE_OBJECTS.load(Ordering::Relaxed),
        live_bytes: GC_LIVE_BYTES.load(Ordering::Relaxed),
        total_freed: GC_TOTAL_FREED.load(Ordering::Relaxed),
        write_barrier_shades: GC_WB_SHADES.load(Ordering::Relaxed),
        next_gc_threshold: GC_NEXT_THRESHOLD.load(Ordering::Relaxed) as u64,
    }
}

/// Cold metadata for `> 512B` pointer-bearing objects or slice backing arrays.
#[derive(Clone)]
pub(crate) enum ComplexTrace {
    ExtObject {
        size: usize,
        bitmap: PtrBitmap,
    },
    Array {
        total_bytes: usize,
        elem_size: usize,
        elem_bitmap: PtrBitmap,
    },
}

/// Compact 16-byte per-slot tracing metadata describing how the GC scans pointers inside a slot.
#[derive(Clone)]
pub(crate) enum SlotTrace {
    /// No GC pointers inside this object (e.g. strings, `[]int`, pure-scalar structs).
    NoPointers,
    /// Common small object `<= 512B` with inline 64-bit pointer bitmap (zero extra allocations).
    InlineObj { size: u32, bitmap: u64 },
    /// Rare `> 512B` object or pointer-bearing slice backing buffer.
    Complex(Box<ComplexTrace>),
}
const _: () = assert!(std::mem::size_of::<SlotTrace>() == 16);

#[derive(Clone, Copy)]
enum SpanLoc {
    Small { class_idx: usize, span_idx: usize },
    Large { span_id: u64 },
}

#[derive(Clone, Copy)]
struct SpanRange {
    base: usize,
    end: usize,
    loc: SpanLoc,
}

/// Callback tracing child GC pointer addresses out of a custom GC object.
pub(crate) type CustomTraceFn = unsafe fn(*mut u8, &mut Vec<usize>);

/// Raw pointer and trace callback pair returned by [`Heap::lookup_custom_trace`].
pub(crate) type CustomTraceEntry = (*mut u8, CustomTraceFn);

/// Custom runtime-managed GC object (such as `MinkMap` or `MinkChan`) allocated outside
/// small spans but traced and collected by the same tri-color collector.
pub(crate) struct CustomGcObj {
    pub ptr: *mut u8,
    pub approx_bytes: usize,
    pub marked: bool,
    pub trace_fn: CustomTraceFn,
    pub drop_fn: unsafe fn(*mut u8),
}

// SAFETY: Exclusively accessed while holding the global heap mutex.
unsafe impl Send for CustomGcObj {}

/// An object reference placed on the tri-color gray worklist.
#[derive(Clone)]
pub(crate) enum GrayItem {
    SpanSlot {
        base_addr: usize,
        trace: SlotTraceKind,
    },
    Custom(usize),
}

#[derive(Clone)]
pub(crate) enum SlotTraceKind {
    Object {
        size: usize,
        bitmap: PtrBitmap,
    },
    Array {
        total_bytes: usize,
        elem_size: usize,
        elem_bitmap: PtrBitmap,
    },
}

struct Span {
    base: *mut u8,
    end: usize,
    layout: Layout,
    elem_size: usize,
    capacity: usize,
    next_free: usize,
    /// Epoch in which this span is exclusively checked out to a thread's `LocalAllocCache`
    /// (`0` or `< GC_CACHE_EPOCH` means uncached and available for checkout or slow-path alloc).
    cached_epoch: u64,
    /// Non-zero when this empty span was checked out with all slots pre-marked black during
    /// concurrent mark (`epoch == GC_CACHE_EPOCH`). Concurrent `mark_slot` skips it lock-free.
    alloc_black_epoch: u64,
    free_list: Vec<usize>,
    /// One bit per slot: 1 = allocated.
    alloc_bits: Vec<u64>,
    /// One bit per slot: 1 = marked reachable (Gray or Black in tri-color GC).
    mark_bits: Vec<u64>,
    /// Per-slot GC tracing descriptor (16 bytes/slot).
    traces: Vec<SlotTrace>,
}

// SAFETY: `Span` is exclusively accessed while holding the heap `Mutex` OR by the single
// active mutator OS thread holding exclusive checkout for the current `GC_CACHE_EPOCH` while
// `GC_SWEEPING == false` (and during `GC_ALLOC_BLACK == true`, `alloc_black_epoch == epoch`
// guarantees `mark_slot` never reads or writes this span's bitmaps/traces).
unsafe impl Send for Span {}

impl Span {
    fn new_small(elem_size: usize) -> Self {
        let capacity = (SPAN_BYTES / elem_size).max(1);
        let total = capacity * elem_size;
        let layout = Layout::from_size_align(total, 16).expect("valid span layout");
        // SAFETY: `total > 0` and alignment is a power of two.
        let base = unsafe { alloc_zeroed(layout) };
        assert!(!base.is_null(), "mink runtime out of memory");
        let end = (base as usize) + total;
        let words = capacity.div_ceil(64);
        Self {
            base,
            end,
            layout,
            elem_size,
            capacity,
            next_free: 0,
            cached_epoch: 0,
            alloc_black_epoch: 0,
            free_list: Vec::new(),
            alloc_bits: vec![0; words],
            mark_bits: vec![0; words],
            traces: vec![SlotTrace::NoPointers; capacity],
        }
    }

    fn new_large(size: usize, align: usize) -> Self {
        let align = align.max(8).next_power_of_two();
        let alloc_size = size.max(8);
        let layout = Layout::from_size_align(alloc_size, align).expect("valid large span layout");
        // SAFETY: `alloc_size > 0` and `align` is a valid power of two.
        let base = unsafe { alloc_zeroed(layout) };
        assert!(!base.is_null(), "mink runtime out of memory");
        let end = (base as usize) + alloc_size;
        Self {
            base,
            end,
            layout,
            elem_size: alloc_size,
            capacity: 1,
            next_free: 0,
            cached_epoch: 0,
            alloc_black_epoch: 0,
            free_list: Vec::new(),
            alloc_bits: vec![0],
            mark_bits: vec![0],
            traces: vec![SlotTrace::NoPointers],
        }
    }

    #[inline]
    fn has_free_slot(&self) -> bool {
        !self.free_list.is_empty() || self.next_free < self.capacity
    }

    #[inline]
    fn is_completely_empty(&self) -> bool {
        self.next_free == 0 && self.free_list.is_empty()
    }

    #[inline]
    fn alloc_slot(&mut self, trace: SlotTrace, mark_black: bool) -> Option<*mut u8> {
        let slot = if let Some(reused) = self.free_list.pop() {
            reused
        } else if self.next_free < self.capacity {
            let s = self.next_free;
            self.next_free += 1;
            s
        } else {
            return None;
        };
        let word = slot >> 6;
        let bit = 1u64 << (slot & 63);
        self.alloc_bits[word] |= bit;
        if mark_black {
            self.mark_bits[word] |= bit;
        } else {
            self.mark_bits[word] &= !bit;
        }
        self.traces[slot] = trace;
        // SAFETY: `slot < self.capacity` and `self.base` covers `capacity * elem_size` bytes.
        Some(unsafe { self.base.add(slot * self.elem_size) })
    }

    fn is_allocated(&self, slot: usize) -> bool {
        slot < self.capacity && (self.alloc_bits[slot / 64] & (1u64 << (slot % 64))) != 0
    }

    fn mark_slot(&mut self, slot: usize) -> Option<GrayItem> {
        if self.alloc_black_epoch != 0
            && self.alloc_black_epoch == GC_CACHE_EPOCH.load(Ordering::Relaxed)
        {
            // Span was checked out completely empty during this concurrent mark cycle with all
            // slots pre-marked black; never race with the owning mutator thread's TLS bump ptr.
            return None;
        }
        if !self.is_allocated(slot) {
            return None;
        }
        let word = slot / 64;
        let bit = 1u64 << (slot % 64);
        if (self.mark_bits[word] & bit) != 0 {
            return None;
        }
        self.mark_bits[word] |= bit;
        let base_addr = (self.base as usize) + slot * self.elem_size;
        match &self.traces[slot] {
            SlotTrace::NoPointers => None,
            SlotTrace::InlineObj { size, bitmap } => Some(GrayItem::SpanSlot {
                base_addr,
                trace: SlotTraceKind::Object {
                    size: *size as usize,
                    bitmap: PtrBitmap::Inline(*bitmap),
                },
            }),
            SlotTrace::Complex(c) => match &**c {
                ComplexTrace::ExtObject { size, bitmap } => Some(GrayItem::SpanSlot {
                    base_addr,
                    trace: SlotTraceKind::Object {
                        size: *size,
                        bitmap: bitmap.clone(),
                    },
                }),
                ComplexTrace::Array {
                    total_bytes,
                    elem_size,
                    elem_bitmap,
                } => Some(GrayItem::SpanSlot {
                    base_addr,
                    trace: SlotTraceKind::Array {
                        total_bytes: *total_bytes,
                        elem_size: *elem_size,
                        elem_bitmap: elem_bitmap.clone(),
                    },
                }),
            },
        }
    }

    fn clear_marks(&mut self) {
        self.alloc_black_epoch = 0;
        self.mark_bits.fill(0);
    }

    /// Sweeps unmarked slots in a small span, returning `(freed_objects, freed_bytes)`.
    fn sweep_small(&mut self) -> (u64, u64) {
        self.alloc_black_epoch = 0;
        let elem_size = self.elem_size;

        // Fast path: if ZERO live objects survive in this entire span, bulk-zero the used region
        // in one memset and reset the sequential bump pointer (`next_free = 0`) instead of
        // pushing thousands of individual slots onto `free_list`.
        let mut any_live = false;
        let mut total_alloc = 0u64;
        for (&a, &m) in self.alloc_bits.iter().zip(self.mark_bits.iter()) {
            total_alloc += u64::from(a.count_ones());
            if (a & m) != 0 {
                any_live = true;
            }
        }
        if total_alloc == 0 {
            self.mark_bits.fill(0);
            return (0, 0);
        }
        if !any_live {
            let used_slots = self.next_free;
            self.alloc_bits.fill(0);
            self.mark_bits.fill(0);
            self.free_list.clear();
            self.next_free = 0;
            for t in &mut self.traces[..used_slots] {
                *t = SlotTrace::NoPointers;
            }
            if used_slots > 0 {
                // SAFETY: All slots in `0..used_slots` are dead and exclusively owned under `HEAP`.
                unsafe {
                    ptr::write_bytes(self.base, 0, used_slots * elem_size);
                }
            }
            return (total_alloc, total_alloc * elem_size as u64);
        }

        let mut freed_objs = 0u64;
        let mut freed_bytes = 0u64;
        for word_idx in 0..self.alloc_bits.len() {
            let dead = self.alloc_bits[word_idx] & !self.mark_bits[word_idx];
            if dead == 0 {
                continue;
            }
            self.alloc_bits[word_idx] &= !dead;
            let mut bits = dead;
            while bits != 0 {
                let tz = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let slot = word_idx * 64 + tz;
                if slot >= self.capacity {
                    break;
                }
                self.traces[slot] = SlotTrace::NoPointers;
                // SAFETY: slot is dead and exclusively owned by the heap lock; zero for reuse.
                unsafe {
                    ptr::write_bytes(self.base.add(slot * elem_size), 0, elem_size);
                }
                self.free_list.push(slot);
                freed_objs += 1;
                freed_bytes += elem_size as u64;
            }
        }
        (freed_objs, freed_bytes)
    }
}

impl Drop for Span {
    fn drop(&mut self) {
        // SAFETY: `self.base` was allocated with `self.layout` in `Span::new_*`.
        unsafe { dealloc(self.base, self.layout) };
    }
}

pub(crate) struct Heap {
    next_span_id: u64,
    /// Small spans stored as `Box<Span>` so `*mut Span` addresses stay stable for TLS mcache.
    #[allow(clippy::vec_box)]
    classes: Vec<Vec<Box<Span>>>,
    large: HashMap<u64, Span>,
    /// Sorted by `base` address for O(log S) interior-pointer lookup.
    span_index: Vec<SpanRange>,
    /// Runtime-managed custom GC objects (maps, channels) keyed by pointer address.
    custom_objs: HashMap<usize, CustomGcObj>,
}

impl Heap {
    fn new() -> Self {
        Self {
            next_span_id: 1,
            classes: (0..SIZE_CLASSES.len()).map(|_| Vec::new()).collect(),
            large: HashMap::new(),
            span_index: Vec::new(),
            custom_objs: HashMap::new(),
        }
    }

    #[inline]
    fn size_class_index(size: usize, align: usize) -> Option<usize> {
        let n = size.max(align).max(1);
        if n <= 32 {
            // 1..=8 -> 0, 9..=16 -> 1, 17..=24 -> 2, 25..=32 -> 3
            Some((n - 1) >> 3)
        } else if n <= 128 {
            if n <= 48 {
                Some(4)
            } else if n <= 64 {
                Some(5)
            } else if n <= 96 {
                Some(6)
            } else {
                Some(7)
            }
        } else if n <= 512 {
            if n <= 192 {
                Some(8)
            } else if n <= 256 {
                Some(9)
            } else if n <= 384 {
                Some(10)
            } else {
                Some(11)
            }
        } else if n <= 1024 {
            Some(12)
        } else if n <= 2048 {
            Some(13)
        } else {
            None
        }
    }

    fn index_insert(&mut self, range: SpanRange) {
        let pos = self.span_index.partition_point(|r| r.base < range.base);
        self.span_index.insert(pos, range);
    }

    /// Checks out a small span with free slots for exclusive thread-local allocation during `epoch`.
    ///
    /// When `alloc_black` is `true` (concurrent mark active), only a completely empty span is
    /// checked out with `mark_bits` pre-filled to `!0` and `alloc_black_epoch = epoch`, so
    /// `mark_slot` skips it lock-free without racing with the owning mutator thread.
    fn checkout_small_span(
        &mut self,
        class_idx: usize,
        epoch: u64,
        alloc_black: bool,
    ) -> *mut Span {
        let elem_size = SIZE_CLASSES[class_idx];
        let spans = &mut self.classes[class_idx];
        if alloc_black {
            for span in spans.iter_mut().rev() {
                if span.cached_epoch != epoch && span.is_completely_empty() {
                    span.mark_bits.fill(!0u64);
                    span.alloc_black_epoch = epoch;
                    span.cached_epoch = epoch;
                    return &mut **span as *mut Span;
                }
            }
        } else {
            for span in spans.iter_mut().rev() {
                if span.cached_epoch != epoch && span.has_free_slot() {
                    span.alloc_black_epoch = 0;
                    span.cached_epoch = epoch;
                    return &mut **span as *mut Span;
                }
            }
        }
        let mut span = Box::new(Span::new_small(elem_size));
        if alloc_black {
            span.mark_bits.fill(!0u64);
            span.alloc_black_epoch = epoch;
        }
        span.cached_epoch = epoch;
        let base = span.base as usize;
        let end = span.end;
        let ptr = &mut *span as *mut Span;
        let span_idx = spans.len();
        spans.push(span);
        self.index_insert(SpanRange {
            base,
            end,
            loc: SpanLoc::Small {
                class_idx,
                span_idx,
            },
        });
        ptr
    }

    fn alloc_with_trace(
        &mut self,
        size: usize,
        align: usize,
        trace: SlotTrace,
    ) -> (*mut u8, usize) {
        let mark_black = GC_ALLOC_BLACK.load(Ordering::Acquire);
        let cur_epoch = GC_CACHE_EPOCH.load(Ordering::Relaxed);
        let actual_size;
        let ptr = if let Some(class_idx) = Self::size_class_index(size, align) {
            let elem_size = SIZE_CLASSES[class_idx];
            actual_size = elem_size;
            let spans = &mut self.classes[class_idx];
            // Only allocate from spans NOT currently checked out to a TLS mcache.
            let mut free_span_idx = None;
            for (idx, span) in spans.iter().enumerate().rev() {
                if span.cached_epoch != cur_epoch && span.has_free_slot() {
                    free_span_idx = Some(idx);
                    break;
                }
            }
            if let Some(idx) = free_span_idx {
                spans[idx]
                    .alloc_slot(trace, mark_black)
                    .expect("span with free slot must allocate")
            } else {
                let mut span = Box::new(Span::new_small(elem_size));
                let base = span.base as usize;
                let end = span.end;
                let p = span
                    .alloc_slot(trace, mark_black)
                    .expect("fresh span must have free slot");
                let span_idx = spans.len();
                spans.push(span);
                self.index_insert(SpanRange {
                    base,
                    end,
                    loc: SpanLoc::Small {
                        class_idx,
                        span_idx,
                    },
                });
                p
            }
        } else {
            let id = self.next_span_id;
            self.next_span_id += 1;
            let mut span = Span::new_large(size, align);
            actual_size = span.elem_size;
            let base = span.base as usize;
            let end = span.end;
            let p = span
                .alloc_slot(trace, mark_black)
                .expect("fresh large span must have slot");
            self.large.insert(id, span);
            self.index_insert(SpanRange {
                base,
                end,
                loc: SpanLoc::Large { span_id: id },
            });
            p
        };

        record_thread_alloc(actual_size);
        GC_LIVE_OBJECTS.fetch_add(1, Ordering::Relaxed);
        GC_LIVE_BYTES.fetch_add(actual_size as u64, Ordering::Relaxed);
        (ptr, actual_size)
    }

    pub(crate) fn register_custom(&mut self, mut obj: CustomGcObj) {
        obj.marked = GC_ALLOC_BLACK.load(Ordering::Acquire);
        let addr = obj.ptr as usize;
        let approx = obj.approx_bytes as u64;
        self.custom_objs.insert(addr, obj);
        GC_LIVE_OBJECTS.fetch_add(1, Ordering::Relaxed);
        GC_LIVE_BYTES.fetch_add(approx, Ordering::Relaxed);
    }

    /// Attempts to shade an arbitrary address (exact or interior pointer) from White to Gray.
    /// Returns `Some(GrayItem)` if the target is a live GC object that transitioned White -> Gray.
    pub(crate) fn shade_addr(&mut self, addr: usize) -> Option<GrayItem> {
        if addr < 4096 {
            return None;
        }
        // Fast check against sorted span ranges (supports interior pointers into structs/slices).
        let idx = self.span_index.partition_point(|r| r.base <= addr);
        if idx > 0 {
            let range = self.span_index[idx - 1];
            if addr >= range.base && addr < range.end {
                match range.loc {
                    SpanLoc::Small {
                        class_idx,
                        span_idx,
                    } => {
                        let span = &mut self.classes[class_idx][span_idx];
                        let slot = (addr - range.base) / span.elem_size;
                        return span.mark_slot(slot);
                    }
                    SpanLoc::Large { span_id } => {
                        if let Some(span) = self.large.get_mut(&span_id) {
                            return span.mark_slot(0);
                        }
                    }
                }
            }
        }
        // Fallback: check custom runtime GC objects (maps, channels).
        if let Some(obj) = self.custom_objs.get_mut(&addr)
            && !obj.marked
        {
            obj.marked = true;
            return Some(GrayItem::Custom(addr));
        }
        None
    }

    /// Traces a single popped `GrayItem`, collecting child pointer candidates into `out_ptrs`.
    pub(crate) fn trace_gray_item(&self, item: &GrayItem, out_ptrs: &mut Vec<usize>) {
        match item {
            GrayItem::SpanSlot { base_addr, trace } => match trace {
                SlotTraceKind::Object { size, bitmap } => {
                    bitmap.trace(*base_addr, *size, out_ptrs);
                }
                SlotTraceKind::Array {
                    total_bytes,
                    elem_size,
                    elem_bitmap,
                } => {
                    if *elem_size == 0 || !elem_bitmap.has_pointers() {
                        return;
                    }
                    let mut off = 0usize;
                    while off + *elem_size <= *total_bytes {
                        elem_bitmap.trace(*base_addr + off, *elem_size, out_ptrs);
                        off += *elem_size;
                    }
                }
            },
            GrayItem::Custom(addr) => {
                if let Some(obj) = self.custom_objs.get(addr) {
                    // SAFETY: Custom object is alive under the heap lock.
                    unsafe { (obj.trace_fn)(obj.ptr, out_ptrs) };
                }
            }
        }
    }

    /// Looks up a custom GC object's raw pointer and trace callback so the GC marker
    /// can invoke `trace_fn` strictly outside the global `HEAP` lock (preventing AB-BA
    /// deadlocks with custom object locks such as `MinkMap` and `MinkChan`).
    pub(crate) fn lookup_custom_trace(&self, addr: usize) -> Option<CustomTraceEntry> {
        self.custom_objs
            .get(&addr)
            .map(|obj| (obj.ptr, obj.trace_fn))
    }

    pub(crate) fn clear_all_marks(&mut self) {
        for class in &mut self.classes {
            for span in class {
                span.clear_marks();
            }
        }
        for span in self.large.values_mut() {
            span.clear_marks();
        }
        for obj in self.custom_objs.values_mut() {
            obj.marked = false;
        }
    }

    /// Sweeps all unmarked slots and drops unreachable large spans & custom objects.
    /// Returns `(freed_objects, freed_bytes, remaining_live_bytes)`.
    pub(crate) fn sweep_all(&mut self) -> (u64, u64, u64) {
        let mut freed_objs = 0u64;
        let mut freed_bytes = 0u64;

        for class in &mut self.classes {
            for span in class {
                let (fo, fb) = span.sweep_small();
                freed_objs += fo;
                freed_bytes += fb;
            }
        }

        let mut dead_large_ids = Vec::new();
        for (&id, span) in &self.large {
            if span.is_allocated(0) && (span.mark_bits[0] & 1) == 0 {
                dead_large_ids.push(id);
            }
        }
        if !dead_large_ids.is_empty() {
            for id in &dead_large_ids {
                if let Some(span) = self.large.remove(id) {
                    freed_objs += 1;
                    freed_bytes += span.elem_size as u64;
                }
            }
            self.span_index.retain(|r| match r.loc {
                SpanLoc::Large { span_id } => self.large.contains_key(&span_id),
                SpanLoc::Small { .. } => true,
            });
        }

        let mut dead_custom_addrs = Vec::new();
        for (&addr, obj) in &self.custom_objs {
            if !obj.marked {
                dead_custom_addrs.push(addr);
            }
        }
        let mut to_drop = Vec::with_capacity(dead_custom_addrs.len());
        for addr in dead_custom_addrs {
            if let Some(obj) = self.custom_objs.remove(&addr) {
                freed_objs += 1;
                freed_bytes += obj.approx_bytes as u64;
                to_drop.push(obj);
            }
        }

        // Compute exact live totals after sweep.
        let mut live_objs = 0u64;
        let mut live_bytes = 0u64;
        for class in &self.classes {
            for span in class {
                let count: u64 = span
                    .alloc_bits
                    .iter()
                    .map(|w| u64::from(w.count_ones()))
                    .sum();
                live_objs += count;
                live_bytes += count * span.elem_size as u64;
            }
        }
        for span in self.large.values() {
            if span.is_allocated(0) {
                live_objs += 1;
                live_bytes += span.elem_size as u64;
            }
        }
        for obj in self.custom_objs.values() {
            live_objs += 1;
            live_bytes += obj.approx_bytes as u64;
        }

        GC_LIVE_OBJECTS.store(live_objs, Ordering::Relaxed);
        GC_LIVE_BYTES.store(live_bytes, Ordering::Relaxed);
        GC_TOTAL_FREED.fetch_add(freed_objs, Ordering::Relaxed);

        let next_thresh = ((live_bytes as usize).saturating_mul(2)).max(MIN_GC_THRESHOLD);
        GC_NEXT_THRESHOLD.store(next_thresh, Ordering::Relaxed);

        // Drop custom objects (maps, channels) cleanly.
        for obj in to_drop {
            // SAFETY: Object is unreachable and removed from the heap registry.
            unsafe { (obj.drop_fn)(obj.ptr) };
        }

        (freed_objs, freed_bytes, live_bytes)
    }
}

#[inline]
pub(crate) fn trace_bitmap_word(
    base_addr: usize,
    size: usize,
    base_word_idx: usize,
    bits_word: u64,
    out_ptrs: &mut Vec<usize>,
) {
    if bits_word == 0 {
        return;
    }
    let mut bits = bits_word;
    while bits != 0 {
        let tz = bits.trailing_zeros() as usize;
        bits &= bits - 1;
        let off = (base_word_idx + tz).saturating_mul(8);
        if off.checked_add(8).is_some_and(|end| end <= size) {
            // SAFETY: `base_addr + off` is an aligned 8-byte word inside a live object/slot.
            let val = unsafe { ptr::read_unaligned((base_addr + off) as *const usize) };
            if val >= 4096 {
                out_ptrs.push(val);
            }
        }
    }
}

#[inline]
pub(crate) fn trace_bitmap(
    base_addr: usize,
    size: usize,
    ptr_bitmap: u64,
    out_ptrs: &mut Vec<usize>,
) {
    trace_bitmap_word(base_addr, size, 0, ptr_bitmap, out_ptrs);
}

/// Traces all pointer words (both `<= 512B` and `> 512B` overflow words) directly from a
/// static `MinkTypeDesc` without allocating (used during STW stack-root scanning).
///
/// # Safety
/// `type_desc` must be null or point to a valid `MinkTypeDesc`, and `base_addr` must be valid
/// for reads of `desc.size` bytes.
pub(crate) unsafe fn trace_desc(
    base_addr: usize,
    type_desc: *const MinkTypeDesc,
    out_ptrs: &mut Vec<usize>,
) {
    if type_desc.is_null() {
        return;
    }
    // SAFETY: Caller guarantees `type_desc` points to a valid static `MinkTypeDesc`.
    let desc = unsafe { ptr::read_unaligned(type_desc) };
    trace_bitmap_word(base_addr, desc.size, 0, desc.ptr_bitmap, out_ptrs);
    if !desc.ext_bitmap_ptr.is_null() && desc.ext_bitmap_words > 0 {
        let ext = unsafe { std::slice::from_raw_parts(desc.ext_bitmap_ptr, desc.ext_bitmap_words) };
        for (k, &w) in ext.iter().enumerate() {
            trace_bitmap_word(base_addr, desc.size, (k + 1) * 64, w, out_ptrs);
        }
    }
}

static HEAP: OnceLock<Mutex<Heap>> = OnceLock::new();

pub(crate) fn global_heap() -> &'static Mutex<Heap> {
    HEAP.get_or_init(|| Mutex::new(Heap::new()))
}

#[inline]
fn trace_from_desc(size: usize, type_desc: *const MinkTypeDesc) -> SlotTrace {
    if type_desc.is_null() {
        return SlotTrace::NoPointers;
    }
    // SAFETY: Compiler emits valid static `MinkTypeDesc` records.
    let desc = unsafe { ptr::read_unaligned(type_desc) };
    if desc.ext_bitmap_ptr.is_null() || desc.ext_bitmap_words == 0 {
        if desc.ptr_bitmap == 0 {
            return SlotTrace::NoPointers;
        }
        let eff_size = desc.size.max(size);
        if let Ok(sz32) = u32::try_from(eff_size) {
            return SlotTrace::InlineObj {
                size: sz32,
                bitmap: desc.ptr_bitmap,
            };
        }
    }
    let bitmap = unsafe { PtrBitmap::from_desc(type_desc) };
    if !bitmap.has_pointers() {
        SlotTrace::NoPointers
    } else {
        SlotTrace::Complex(Box::new(ComplexTrace::ExtObject {
            size: desc.size.max(size),
            bitmap,
        }))
    }
}

const NUM_SIZE_CLASSES: usize = SIZE_CLASSES.len();
const CACHE_FLUSH_BYTES: u64 = 32 * 1024;

/// Thread-local Go-style `mcache` holding one exclusively checked-out small span per size class.
///
/// Active mutator threads allocate out of their checked-out span with ZERO locks and ZERO
/// per-object global atomic RMWs during both normal execution and concurrent GC mark.
/// STW Phase 1 and Phase 3 increment `GC_CACHE_EPOCH` while all mutators are paused, atomically
/// invalidating all thread caches before GC marking or sweeping touches any span.
struct LocalAllocCache {
    epoch: u64,
    spans: [*mut Span; NUM_SIZE_CLASSES],
    pending_objs: u64,
    pending_bytes: u64,
}

impl LocalAllocCache {
    const fn new() -> Self {
        Self {
            epoch: 0,
            spans: [ptr::null_mut(); NUM_SIZE_CLASSES],
            pending_objs: 0,
            pending_bytes: 0,
        }
    }

    #[inline]
    fn flush_counters(&mut self) {
        if self.pending_bytes > 0 {
            GC_LIVE_OBJECTS.fetch_add(self.pending_objs, Ordering::Relaxed);
            GC_LIVE_BYTES.fetch_add(self.pending_bytes, Ordering::Relaxed);
            self.pending_objs = 0;
            self.pending_bytes = 0;
            gc::maybe_trigger_gc_on_alloc();
        }
    }
}

impl Drop for LocalAllocCache {
    fn drop(&mut self) {
        if self.pending_bytes > 0 {
            GC_LIVE_OBJECTS.fetch_add(self.pending_objs, Ordering::Relaxed);
            GC_LIVE_BYTES.fetch_add(self.pending_bytes, Ordering::Relaxed);
            self.pending_objs = 0;
            self.pending_bytes = 0;
        }
        let cur_epoch = GC_CACHE_EPOCH.load(Ordering::Acquire);
        if self.epoch == cur_epoch
            && self.spans.iter().any(|p| !p.is_null())
            && let Ok(_heap) = global_heap().lock()
        {
            let recheck = GC_CACHE_EPOCH.load(Ordering::Acquire);
            if self.epoch == recheck {
                for &span_ptr in &self.spans {
                    if !span_ptr.is_null() {
                        // SAFETY: Holding `HEAP` lock and `epoch` matches, so this thread
                        // still owns `span_ptr`'s checkout; releasing it returns unused slots.
                        unsafe {
                            if (*span_ptr).cached_epoch == self.epoch {
                                (*span_ptr).cached_epoch = 0;
                            }
                        }
                    }
                }
            }
        }
    }
}

thread_local! {
    static TLS_ALLOC_CACHE: RefCell<LocalAllocCache> = const { RefCell::new(LocalAllocCache::new()) };
}

/// Lock-free thread-local small-object allocation fast path.
/// Returns `Some(ptr)` on success or `None` to fall back to the locked heap path.
#[inline]
fn try_alloc_tls_fast(class_idx: usize, trace: &mut Option<SlotTrace>) -> Option<*mut u8> {
    if !gc::is_mutator_active_fast() || GC_SWEEPING.load(Ordering::Acquire) {
        return None;
    }
    let cur_epoch = GC_CACHE_EPOCH.load(Ordering::Relaxed);
    let mut need_refill = false;
    let fast_res = TLS_ALLOC_CACHE.with(|cell| {
        let mut cache = cell.borrow_mut();
        if cache.epoch != cur_epoch {
            cache.spans = [ptr::null_mut(); NUM_SIZE_CLASSES];
            cache.epoch = cur_epoch;
            cache.pending_objs = 0;
            cache.pending_bytes = 0;
        }
        let span_ptr = cache.spans[class_idx];
        if !span_ptr.is_null() {
            // SAFETY: Thread is an active mutator, `GC_SWEEPING == false`, and `span_ptr`
            // was checked out exclusively for `cur_epoch` (cannot change until STW).
            let span = unsafe { &mut *span_ptr };
            if span.has_free_slot() {
                let mark_black = span.alloc_black_epoch == cur_epoch;
                let p = span
                    .alloc_slot(trace.take().expect("trace present"), mark_black)
                    .expect("span with free slot must allocate");
                let elem_size = span.elem_size;
                THREAD_ALLOC_COUNT.with(|c| c.set(c.get() + 1));
                THREAD_BYTES_ALLOCATED.with(|b| b.set(b.get() + elem_size as u64));
                cache.pending_objs += 1;
                cache.pending_bytes += elem_size as u64;
                if cache.pending_bytes >= CACHE_FLUSH_BYTES {
                    cache.flush_counters();
                }
                return Some(p);
            }
            cache.spans[class_idx] = ptr::null_mut();
        }
        cache.flush_counters();
        need_refill = true;
        None
    });

    if fast_res.is_some() || !need_refill {
        return fast_res;
    }

    // Refill `class_idx` under `HEAP` lock (amortized over ~250–8000 allocations per 64 KiB span).
    if GC_SWEEPING.load(Ordering::Acquire) {
        return None;
    }
    let (span_ptr, checked_epoch, alloc_black) = {
        let mut heap = global_heap().lock().expect("mink heap lock poisoned");
        if GC_SWEEPING.load(Ordering::Acquire) {
            return None;
        }
        let ep = GC_CACHE_EPOCH.load(Ordering::Relaxed);
        let black = GC_ALLOC_BLACK.load(Ordering::Acquire);
        (heap.checkout_small_span(class_idx, ep, black), ep, black)
    };

    TLS_ALLOC_CACHE.with(|cell| {
        let mut cache = cell.borrow_mut();
        if cache.epoch != checked_epoch {
            cache.spans = [ptr::null_mut(); NUM_SIZE_CLASSES];
            cache.epoch = checked_epoch;
            cache.pending_objs = 0;
            cache.pending_bytes = 0;
        }
        cache.spans[class_idx] = span_ptr;
        // SAFETY: Freshly checked-out non-empty span for `checked_epoch` while active mutator.
        let span = unsafe { &mut *span_ptr };
        let p = span
            .alloc_slot(trace.take().unwrap(), alloc_black)
            .expect("checked-out span must have free slot");
        let elem_size = span.elem_size;
        THREAD_ALLOC_COUNT.with(|c| c.set(c.get() + 1));
        THREAD_BYTES_ALLOCATED.with(|b| b.set(b.get() + elem_size as u64));
        cache.pending_objs += 1;
        cache.pending_bytes += elem_size as u64;
        if cache.pending_bytes >= CACHE_FLUSH_BYTES {
            cache.flush_counters();
        }
        Some(p)
    })
}

/// Allocates zeroed GC-managed memory from the Mink segregated span heap.
#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn mink_rt_alloc(
    size: usize,
    align: usize,
    type_desc: *const MinkTypeDesc,
) -> *mut u8 {
    let mut trace = Some(trace_from_desc(size, type_desc));
    if let Some(class_idx) = Heap::size_class_index(size, align)
        && let Some(ptr) = try_alloc_tls_fast(class_idx, &mut trace)
    {
        return ptr;
    }
    gc::maybe_trigger_gc_on_alloc();
    let mut heap = global_heap().lock().expect("mink heap lock poisoned");
    let (ptr, _) = heap.alloc_with_trace(size, align, trace.expect("trace still present"));
    ptr
}

/// Allocates a GC-managed contiguous slice backing buffer with element pointer metadata.
#[inline(never)]
pub(crate) fn alloc_array_bytes(
    total_bytes: usize,
    align: usize,
    elem_size: usize,
    elem_bitmap: PtrBitmap,
) -> *mut u8 {
    let mut trace = Some(if !elem_bitmap.has_pointers() {
        SlotTrace::NoPointers
    } else {
        SlotTrace::Complex(Box::new(ComplexTrace::Array {
            total_bytes,
            elem_size,
            elem_bitmap,
        }))
    });
    if let Some(class_idx) = Heap::size_class_index(total_bytes, align)
        && let Some(ptr) = try_alloc_tls_fast(class_idx, &mut trace)
    {
        return ptr;
    }
    gc::maybe_trigger_gc_on_alloc();
    let mut heap = global_heap().lock().expect("mink heap lock poisoned");
    let (ptr, _) = heap.alloc_with_trace(total_bytes, align, trace.expect("trace still present"));
    ptr
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gc::mink_rt_write_barrier_desc;

    #[test]
    fn mink_type_desc_abi_layout_is_40_bytes_align_8() {
        assert_eq!(std::mem::size_of::<MinkTypeDesc>(), 40);
        assert_eq!(std::mem::align_of::<MinkTypeDesc>(), 8);
    }

    #[test]
    fn extended_bitmap_from_desc_and_trace_past_512_bytes() {
        // Case 1: ptr_bitmap == 0, ext == [1] (pointer at word 64 = byte 512, like struct { Pad [64]int; S string })
        let ext_words = [1u64, 0u64]; // trailing zero must be trimmed
        let desc = MinkTypeDesc {
            size: 528,
            align: 8,
            ptr_bitmap: 0,
            ext_bitmap_ptr: ext_words.as_ptr(),
            ext_bitmap_words: ext_words.len(),
        };
        let bm = unsafe { PtrBitmap::from_desc(&desc) };
        assert!(bm.has_pointers());
        match &bm {
            PtrBitmap::Ext { lo, ext } => {
                assert_eq!(*lo, 0);
                assert_eq!(&**ext, &[1u64]);
            }
            other => panic!("expected PtrBitmap::Ext, got {other:?}"),
        }

        let mut buf = vec![0usize; 66];
        buf[64] = 0x1234_5000;
        let mut out_bm = Vec::new();
        bm.trace(buf.as_ptr() as usize, 528, &mut out_bm);
        assert_eq!(out_bm, vec![0x1234_5000]);

        let mut out_desc = Vec::new();
        unsafe { trace_desc(buf.as_ptr() as usize, &desc, &mut out_desc) };
        assert_eq!(out_desc, vec![0x1234_5000]);

        // Case 2: [100]string-like bitmap with pointers at word 0, word 64, and word 198
        let ext2 = [1u64, 0u64, 1u64 << 6]; // word 64 and word 192+6=198
        let desc2 = MinkTypeDesc {
            size: 1600,
            align: 8,
            ptr_bitmap: 1u64,
            ext_bitmap_ptr: ext2.as_ptr(),
            ext_bitmap_words: ext2.len(),
        };
        let mut buf2 = vec![0usize; 200];
        buf2[0] = 0x1000_0000;
        buf2[64] = 0x2000_0000;
        buf2[198] = 0x3000_0000;
        let mut out2 = Vec::new();
        unsafe { trace_desc(buf2.as_ptr() as usize, &desc2, &mut out2) };
        assert_eq!(out2, vec![0x1000_0000, 0x2000_0000, 0x3000_0000]);

        // Case 3: write_barrier_desc shades pointer-bearing objects referenced past byte 512
        let _gc_guard = crate::gc::gc_cycle_lock()
            .lock()
            .expect("gc cycle lock poisoned");
        let obj = mink_rt_alloc(8, 8, &SCALAR_PTR_DESC);
        assert!(!obj.is_null());
        {
            let mut heap = global_heap().lock().expect("heap lock");
            heap.clear_all_marks();
        }
        let mut src = vec![0usize; 66];
        let dst = vec![0usize; 66];
        src[64] = obj as usize;
        let before = GC_WB_SHADES.load(Ordering::Relaxed);
        GC_MARK_ACTIVE.store(true, Ordering::SeqCst);
        unsafe {
            mink_rt_write_barrier_desc(dst.as_ptr() as *const u8, src.as_ptr() as *const u8, &desc);
        }
        GC_MARK_ACTIVE.store(false, Ordering::SeqCst);
        let after = GC_WB_SHADES.load(Ordering::Relaxed);
        assert!(
            after > before,
            "expected write_barrier_desc to shade pointer at byte offset 512"
        );
    }
}
