//! Go-inspired segregated size-class span allocator with tri-color mark-sweep GC support.
//!
//! Small objects (<= 2048 bytes) are carved out of 16 KiB size-class spans with
//! per-slot allocation bitmaps, mark bitmaps, free lists for reclaimed slots,
//! and type descriptors (`ptr_bitmap`) recording exact GC pointer offsets.
//! Objects larger than 2048 bytes receive dedicated large spans that are returned
//! directly to the system allocator when swept.

use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::cell::Cell;
use std::collections::HashMap;
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

use crate::gc;

const SPAN_BYTES: usize = 16 * 1024;

/// Initial heap growth trigger before automatic concurrent GC kicks in (512 KiB).
const MIN_GC_THRESHOLD: usize = 512 * 1024;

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
    /// Bit `i` is set when the 8-byte word at byte offset `i * 8` holds a GC pointer.
    pub ptr_bitmap: u64,
}

/// Static descriptor for a single 8-byte GC pointer slot (`*T`, `map[K]V`, `chan T`).
pub static SCALAR_PTR_DESC: MinkTypeDesc = MinkTypeDesc {
    size: 8,
    align: 8,
    ptr_bitmap: 1,
};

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
pub fn thread_alloc_stats() -> AllocStats {
    AllocStats {
        alloc_count: THREAD_ALLOC_COUNT.with(Cell::get),
        bytes_allocated: THREAD_BYTES_ALLOCATED.with(Cell::get),
    }
}

/// Global flag set during concurrent mark (between STW mark-setup and STW mark-term).
/// When `true`, new allocations are allocated Black and the hybrid write barrier is active.
pub(crate) static GC_MARK_ACTIVE: AtomicBool = AtomicBool::new(false);
pub(crate) static GC_ALLOC_BLACK: AtomicBool = AtomicBool::new(false);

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

/// Per-slot tracing metadata describing how the GC scans pointers inside an allocated slot.
#[derive(Clone, Copy)]
pub(crate) enum SlotTrace {
    /// No GC pointers inside this object (e.g. strings, `[]int`, pure-scalar structs).
    NoPointers,
    /// Single object described by a `MinkTypeDesc` (`size`, `ptr_bitmap`).
    Object { size: usize, ptr_bitmap: u64 },
    /// Contiguous slice backing buffer of repeated elements (`elem_size`, `elem_ptr_bitmap`).
    Array {
        total_bytes: usize,
        elem_size: usize,
        elem_ptr_bitmap: u64,
    },
}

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

/// Custom runtime-managed GC object (such as `MinkMap` or `MinkChan`) allocated outside
/// small spans but traced and collected by the same tri-color collector.
pub(crate) struct CustomGcObj {
    pub ptr: *mut u8,
    pub approx_bytes: usize,
    pub marked: bool,
    pub trace_fn: unsafe fn(*mut u8, &mut Vec<usize>),
    pub drop_fn: unsafe fn(*mut u8),
}

// SAFETY: Exclusively accessed while holding the global heap mutex.
unsafe impl Send for CustomGcObj {}

/// An object reference placed on the tri-color gray worklist.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum GrayItem {
    SpanSlot {
        base_addr: usize,
        trace: SlotTraceKind,
    },
    Custom(usize),
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum SlotTraceKind {
    Object {
        size: usize,
        ptr_bitmap: u64,
    },
    Array {
        total_bytes: usize,
        elem_size: usize,
        elem_ptr_bitmap: u64,
    },
}

struct Span {
    base: *mut u8,
    end: usize,
    layout: Layout,
    elem_size: usize,
    capacity: usize,
    next_free: usize,
    free_list: Vec<usize>,
    /// One bit per slot: 1 = allocated.
    alloc_bits: Vec<u64>,
    /// One bit per slot: 1 = marked reachable (Gray or Black in tri-color GC).
    mark_bits: Vec<u64>,
    /// Per-slot GC tracing descriptor.
    traces: Vec<SlotTrace>,
}

// SAFETY: `Span` is exclusively accessed while holding the heap `Mutex`.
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
            free_list: Vec::new(),
            alloc_bits: vec![0],
            mark_bits: vec![0],
            traces: vec![SlotTrace::NoPointers],
        }
    }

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
        let word = slot / 64;
        let bit = 1u64 << (slot % 64);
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
        match self.traces[slot] {
            SlotTrace::NoPointers => None,
            SlotTrace::Object { size, ptr_bitmap } => Some(GrayItem::SpanSlot {
                base_addr,
                trace: SlotTraceKind::Object { size, ptr_bitmap },
            }),
            SlotTrace::Array {
                total_bytes,
                elem_size,
                elem_ptr_bitmap,
            } => Some(GrayItem::SpanSlot {
                base_addr,
                trace: SlotTraceKind::Array {
                    total_bytes,
                    elem_size,
                    elem_ptr_bitmap,
                },
            }),
        }
    }

    fn clear_marks(&mut self) {
        self.mark_bits.fill(0);
    }

    /// Sweeps unmarked slots in a small span, returning `(freed_objects, freed_bytes)`.
    fn sweep_small(&mut self) -> (u64, u64) {
        let mut freed_objs = 0u64;
        let mut freed_bytes = 0u64;
        let elem_size = self.elem_size;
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
    classes: Vec<Vec<Span>>,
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

    fn size_class_index(size: usize, align: usize) -> Option<usize> {
        let needed = size.max(align).max(1);
        SIZE_CLASSES.iter().position(|&c| c >= needed)
    }

    fn index_insert(&mut self, range: SpanRange) {
        let pos = self.span_index.partition_point(|r| r.base < range.base);
        self.span_index.insert(pos, range);
    }

    fn alloc_with_trace(
        &mut self,
        size: usize,
        align: usize,
        trace: SlotTrace,
    ) -> (*mut u8, usize) {
        let mark_black = GC_ALLOC_BLACK.load(Ordering::Acquire);
        let actual_size;
        let ptr = if let Some(class_idx) = Self::size_class_index(size, align) {
            let elem_size = SIZE_CLASSES[class_idx];
            actual_size = elem_size;
            let spans = &mut self.classes[class_idx];
            let mut found = None;
            // Search from the end first (hot span), then any span with reclaimed free slots.
            for span in spans.iter_mut().rev() {
                if let Some(p) = span.alloc_slot(trace, mark_black) {
                    found = Some(p);
                    break;
                }
            }
            if let Some(p) = found {
                p
            } else {
                let mut span = Span::new_small(elem_size);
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

        THREAD_ALLOC_COUNT.with(|c| c.set(c.get() + 1));
        THREAD_BYTES_ALLOCATED.with(|b| b.set(b.get() + actual_size as u64));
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
    pub(crate) fn trace_gray_item(&self, item: GrayItem, out_ptrs: &mut Vec<usize>) {
        match item {
            GrayItem::SpanSlot { base_addr, trace } => match trace {
                SlotTraceKind::Object { size, ptr_bitmap } => {
                    trace_bitmap(base_addr, size, ptr_bitmap, out_ptrs);
                }
                SlotTraceKind::Array {
                    total_bytes,
                    elem_size,
                    elem_ptr_bitmap,
                } => {
                    if elem_size == 0 || elem_ptr_bitmap == 0 {
                        return;
                    }
                    let mut off = 0usize;
                    while off + elem_size <= total_bytes {
                        trace_bitmap(base_addr + off, elem_size, elem_ptr_bitmap, out_ptrs);
                        off += elem_size;
                    }
                }
            },
            GrayItem::Custom(addr) => {
                if let Some(obj) = self.custom_objs.get(&addr) {
                    // SAFETY: Custom object is alive under the heap lock.
                    unsafe { (obj.trace_fn)(obj.ptr, out_ptrs) };
                }
            }
        }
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
pub(crate) fn trace_bitmap(
    base_addr: usize,
    size: usize,
    ptr_bitmap: u64,
    out_ptrs: &mut Vec<usize>,
) {
    if ptr_bitmap == 0 {
        return;
    }
    let mut bits = ptr_bitmap;
    while bits != 0 {
        let word_idx = bits.trailing_zeros() as usize;
        bits &= bits - 1;
        let off = word_idx * 8;
        if off + 8 <= size {
            // SAFETY: `base_addr + off` is an aligned 8-byte word inside a live object/slot.
            let val = unsafe { ptr::read_unaligned((base_addr + off) as *const usize) };
            if val >= 4096 {
                out_ptrs.push(val);
            }
        }
    }
}

static HEAP: OnceLock<Mutex<Heap>> = OnceLock::new();

pub(crate) fn global_heap() -> &'static Mutex<Heap> {
    HEAP.get_or_init(|| Mutex::new(Heap::new()))
}

fn trace_from_desc(size: usize, type_desc: *const MinkTypeDesc) -> SlotTrace {
    if type_desc.is_null() {
        return SlotTrace::NoPointers;
    }
    // SAFETY: Compiler emits valid static `MinkTypeDesc` records.
    let desc = unsafe { ptr::read_unaligned(type_desc) };
    if desc.ptr_bitmap == 0 {
        SlotTrace::NoPointers
    } else {
        SlotTrace::Object {
            size: desc.size.max(size),
            ptr_bitmap: desc.ptr_bitmap,
        }
    }
}

/// Allocates zeroed GC-managed memory from the Mink segregated span heap.
#[unsafe(no_mangle)]
pub extern "C" fn mink_rt_alloc(
    size: usize,
    align: usize,
    type_desc: *const MinkTypeDesc,
) -> *mut u8 {
    gc::maybe_trigger_gc_on_alloc();
    let trace = trace_from_desc(size, type_desc);
    let mut heap = global_heap().lock().expect("mink heap lock poisoned");
    let (ptr, _) = heap.alloc_with_trace(size, align, trace);
    ptr
}

/// Allocates a GC-managed contiguous slice backing buffer with element pointer metadata.
pub(crate) fn alloc_array_bytes(
    total_bytes: usize,
    align: usize,
    elem_size: usize,
    elem_ptr_bitmap: u64,
) -> *mut u8 {
    gc::maybe_trigger_gc_on_alloc();
    let trace = if elem_ptr_bitmap == 0 {
        SlotTrace::NoPointers
    } else {
        SlotTrace::Array {
            total_bytes,
            elem_size,
            elem_ptr_bitmap,
        }
    };
    let mut heap = global_heap().lock().expect("mink heap lock poisoned");
    let (ptr, _) = heap.alloc_with_trace(total_bytes, align, trace);
    ptr
}
