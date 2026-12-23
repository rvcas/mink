//! Go-inspired segregated size-class span allocator foundation for the Mink GC.
//!
//! Small objects (<= 2048 bytes) are carved out of 16 KiB size-class spans
//! with per-slot allocation bitmaps, mark bitmaps (for the concurrent
//! tri-color collector), and type descriptors recording GC pointer offsets.
//! Objects larger than 2048 bytes receive dedicated large spans.

use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::cell::Cell;
use std::sync::{Mutex, OnceLock};

const SPAN_BYTES: usize = 16 * 1024;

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

/// Snapshot of allocation activity for diagnostics and escape-analysis tests.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct AllocStats {
    pub alloc_count: u64,
    pub bytes_allocated: u64,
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

struct Span {
    base: *mut u8,
    layout: Layout,
    elem_size: usize,
    capacity: usize,
    next_free: usize,
    /// One bit per slot: 1 = allocated.
    alloc_bits: Vec<u64>,
    /// One bit per slot: 1 = marked reachable (used by tri-color mark-sweep).
    #[allow(dead_code)]
    mark_bits: Vec<u64>,
    /// Per-slot type descriptor pointer (null for untyped allocations).
    type_descs: Vec<*const MinkTypeDesc>,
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
        let words = capacity.div_ceil(64);
        Self {
            base,
            layout,
            elem_size,
            capacity,
            next_free: 0,
            alloc_bits: vec![0; words],
            mark_bits: vec![0; words],
            type_descs: vec![std::ptr::null(); capacity],
        }
    }

    fn new_large(size: usize, align: usize) -> Self {
        let align = align.max(8).next_power_of_two();
        let alloc_size = size.max(8);
        let layout = Layout::from_size_align(alloc_size, align).expect("valid large span layout");
        // SAFETY: `alloc_size > 0` and `align` is a valid power of two.
        let base = unsafe { alloc_zeroed(layout) };
        assert!(!base.is_null(), "mink runtime out of memory");
        Self {
            base,
            layout,
            elem_size: alloc_size,
            capacity: 1,
            next_free: 0,
            alloc_bits: vec![0],
            mark_bits: vec![0],
            type_descs: vec![std::ptr::null()],
        }
    }

    fn alloc_slot(&mut self, type_desc: *const MinkTypeDesc) -> Option<*mut u8> {
        if self.next_free >= self.capacity {
            return None;
        }
        let slot = self.next_free;
        self.next_free += 1;
        self.alloc_bits[slot / 64] |= 1u64 << (slot % 64);
        self.type_descs[slot] = type_desc;
        // SAFETY: `slot < self.capacity` and `self.base` covers `capacity * elem_size` bytes.
        Some(unsafe { self.base.add(slot * self.elem_size) })
    }
}

impl Drop for Span {
    fn drop(&mut self) {
        // SAFETY: `self.base` was allocated with `self.layout` in `Span::new_*`.
        unsafe { dealloc(self.base, self.layout) };
    }
}

struct Heap {
    classes: Vec<Vec<Span>>,
    large: Vec<Span>,
}

impl Heap {
    fn new() -> Self {
        Self {
            classes: (0..SIZE_CLASSES.len()).map(|_| Vec::new()).collect(),
            large: Vec::new(),
        }
    }

    fn size_class_index(size: usize, align: usize) -> Option<usize> {
        let needed = size.max(align).max(1);
        SIZE_CLASSES.iter().position(|&c| c >= needed)
    }

    fn alloc(&mut self, size: usize, align: usize, type_desc: *const MinkTypeDesc) -> *mut u8 {
        let actual_size;
        let ptr = if let Some(class_idx) = Self::size_class_index(size, align) {
            let elem_size = SIZE_CLASSES[class_idx];
            actual_size = elem_size;
            let spans = &mut self.classes[class_idx];
            if let Some(p) = spans.last_mut().and_then(|s| s.alloc_slot(type_desc)) {
                p
            } else {
                let mut span = Span::new_small(elem_size);
                let p = span
                    .alloc_slot(type_desc)
                    .expect("fresh span must have free slot");
                spans.push(span);
                p
            }
        } else {
            let mut span = Span::new_large(size, align);
            actual_size = span.elem_size;
            let p = span
                .alloc_slot(type_desc)
                .expect("fresh large span must have slot");
            self.large.push(span);
            p
        };

        THREAD_ALLOC_COUNT.with(|c| c.set(c.get() + 1));
        THREAD_BYTES_ALLOCATED.with(|b| b.set(b.get() + actual_size as u64));
        ptr
    }
}

static HEAP: OnceLock<Mutex<Heap>> = OnceLock::new();

fn global_heap() -> &'static Mutex<Heap> {
    HEAP.get_or_init(|| Mutex::new(Heap::new()))
}

/// Allocates zeroed GC-managed memory from the Mink segregated span heap.
#[unsafe(no_mangle)]
pub extern "C" fn mink_rt_alloc(
    size: usize,
    align: usize,
    type_desc: *const MinkTypeDesc,
) -> *mut u8 {
    let mut heap = global_heap().lock().expect("mink heap lock poisoned");
    heap.alloc(size, align, type_desc)
}
