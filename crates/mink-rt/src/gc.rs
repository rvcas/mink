//! Concurrent tri-color mark-sweep garbage collector with Yuasa + Dijkstra
//! hybrid write barrier and precise compiler-emitted stack root frames.
//!
//! # Lock Ordering (strictly acyclic)
//! 1. `GC_CYCLE_LOCK` (GC coordinator only; mutators always call `leave_mutator` first)
//! 2. `STW_STATE` (mutator enter/leave/park coordination)
//! 3. `MUTATORS` (global mutator registry)
//! 4. `HEAP` and `GRAY_QUEUE` are NEVER held simultaneously.

use std::cell::{Cell, RefCell};
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread;

use crate::heap::{
    GC_ALLOC_BLACK, GC_COLLECTIONS, GC_LIVE_BYTES, GC_MARK_ACTIVE, GC_MIN_THRESHOLD,
    GC_NEXT_THRESHOLD, GC_PERCENT, GC_WB_SHADES, GrayItem, MinkTypeDesc, global_heap, trace_bitmap,
};
use crate::sched;

/// One precise GC root entry registered inside a function's [`MinkGcFrame`].
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct MinkGcRootSlot {
    /// Stack address of the local variable (aggregate slot or 8-byte scalar pointer slot).
    pub addr: *mut u8,
    /// Static type descriptor describing pointer offsets within `*addr`.
    pub desc: *const MinkTypeDesc,
}

/// Compiler-emitted shadow-stack frame linked per goroutine / thread.
///
/// Followed immediately in memory by `count` inline [`MinkGcRootSlot`] entries.
#[repr(C)]
pub struct MinkGcFrame {
    pub prev: *mut MinkGcFrame,
    pub count: usize,
}

impl MinkGcFrame {
    /// Returns the slice of inline root slots belonging to this frame.
    ///
    /// # Safety
    /// `self` must point to a valid compiler-initialized frame followed by `self.count` slots.
    pub unsafe fn slots(&self) -> &[MinkGcRootSlot] {
        if self.count == 0 {
            return &[];
        }
        // SAFETY: Inline `MinkGcRootSlot` array immediately follows the 16-byte header.
        let base = unsafe { (self as *const Self).add(1) as *const MinkGcRootSlot };
        unsafe { std::slice::from_raw_parts(base, self.count) }
    }
}

/// Per-OS-thread mutator descriptor registered in the global GC mutator table.
pub(crate) struct MutatorState {
    pub root_top: AtomicPtr<MinkGcFrame>,
}

// SAFETY: `root_top` is an `AtomicPtr` synchronized with STW pauses.
unsafe impl Send for MutatorState {}
unsafe impl Sync for MutatorState {}

struct StwState {
    stw_requested: bool,
    active_mutators: usize,
}

static GC_STOP_WORLD: AtomicBool = AtomicBool::new(false);
static BG_GC_PENDING: AtomicBool = AtomicBool::new(false);

static GC_CYCLE_LOCK: OnceLock<Mutex<()>> = OnceLock::new();
static STW_SYNC: OnceLock<(Mutex<StwState>, Condvar)> = OnceLock::new();
static MUTATORS: OnceLock<Mutex<Vec<Arc<MutatorState>>>> = OnceLock::new();
static GRAY_QUEUE: OnceLock<Mutex<Vec<GrayItem>>> = OnceLock::new();
static BG_GC_TRIGGER: OnceLock<Arc<(Mutex<bool>, Condvar)>> = OnceLock::new();

fn gc_cycle_lock() -> &'static Mutex<()> {
    GC_CYCLE_LOCK.get_or_init(|| Mutex::new(()))
}

fn stw_sync() -> &'static (Mutex<StwState>, Condvar) {
    STW_SYNC.get_or_init(|| {
        (
            Mutex::new(StwState {
                stw_requested: false,
                active_mutators: 0,
            }),
            Condvar::new(),
        )
    })
}

fn mutators_list() -> &'static Mutex<Vec<Arc<MutatorState>>> {
    MUTATORS.get_or_init(|| Mutex::new(Vec::new()))
}

static EXTERNAL_ROOTS: OnceLock<Mutex<Vec<usize>>> = OnceLock::new();

fn external_roots_list() -> &'static Mutex<Vec<usize>> {
    EXTERNAL_ROOTS.get_or_init(|| Mutex::new(Vec::new()))
}

/// Pins a GC-managed pointer so concurrent/STW collections retain it until unpinned
/// (e.g., a channel held by a sleeping `time.After` background timer thread).
pub(crate) fn pin_external_root(addr: usize) {
    if addr >= 4096 {
        let mut roots = external_roots_list()
            .lock()
            .expect("external roots lock poisoned");
        roots.push(addr);
    }
}

/// Unpins one occurrence of a previously pinned external GC root.
pub(crate) fn unpin_external_root(addr: usize) {
    let mut roots = external_roots_list()
        .lock()
        .expect("external roots lock poisoned");
    if let Some(pos) = roots.iter().position(|&a| a == addr) {
        roots.swap_remove(pos);
    }
}

fn gray_queue() -> &'static Mutex<Vec<GrayItem>> {
    GRAY_QUEUE.get_or_init(|| Mutex::new(Vec::new()))
}

struct ThreadGcLocal {
    state: Arc<MutatorState>,
    frame_depth: Cell<usize>,
    active: Cell<bool>,
}

thread_local! {
    static TLS_MUTATOR: RefCell<Option<ThreadGcLocal>> = const { RefCell::new(None) };
}

fn with_tls_mutator<R>(f: impl FnOnce(&ThreadGcLocal) -> R) -> R {
    TLS_MUTATOR.with(|cell| {
        let mut opt = cell.borrow_mut();
        if opt.is_none() {
            let state = Arc::new(MutatorState {
                root_top: AtomicPtr::new(ptr::null_mut()),
            });
            mutators_list()
                .lock()
                .expect("mutators lock poisoned")
                .push(Arc::clone(&state));
            *opt = Some(ThreadGcLocal {
                state,
                frame_depth: Cell::new(0),
                active: Cell::new(false),
            });
        }
        f(opt.as_ref().unwrap())
    })
}

/// Marks the calling OS thread as actively running Mink mutator code.
/// Waits if a stop-the-world GC pause is currently in progress.
pub(crate) fn enter_mutator() {
    with_tls_mutator(|tls| {
        if tls.active.get() {
            return;
        }
        let (lock, cv) = stw_sync();
        let mut st = lock.lock().expect("stw lock poisoned");
        while st.stw_requested {
            st = cv.wait(st).expect("stw condvar wait failed");
        }
        st.active_mutators += 1;
        tls.active.set(true);
    });
}

/// Marks the calling OS thread as paused / outside Mink mutator code (e.g. blocked
/// on a channel, parked in scheduler, or returning to host Rust code).
/// Its registered `root_top` remains valid and IS scanned if a GC runs while paused.
pub(crate) fn leave_mutator() {
    with_tls_mutator(|tls| {
        if !tls.active.get() {
            return;
        }
        tls.active.set(false);
        let (lock, cv) = stw_sync();
        let mut st = lock.lock().expect("stw lock poisoned");
        st.active_mutators = st.active_mutators.saturating_sub(1);
        if st.stw_requested && st.active_mutators == 0 {
            cv.notify_all();
        }
    });
}

/// Returns whether the calling thread is currently marked as an active mutator.
pub(crate) fn is_mutator_active() -> bool {
    with_tls_mutator(|tls| tls.active.get())
}

/// Swaps the current thread's `MinkGcFrame` root chain head (used on goroutine context switch).
pub(crate) fn swap_root_top(new_top: *mut MinkGcFrame) -> *mut MinkGcFrame {
    with_tls_mutator(|tls| tls.state.root_top.swap(new_top, Ordering::AcqRel))
}

/// Captures the current thread's `(root_top, frame_depth)` for panic-unwind frame restoration.
pub(crate) fn current_root_state() -> (*mut MinkGcFrame, usize) {
    with_tls_mutator(|tls| {
        (
            tls.state.root_top.load(Ordering::Acquire),
            tls.frame_depth.get(),
        )
    })
}

/// Restores the current thread's `(root_top, frame_depth)` after a panic unwinds inner frames.
pub(crate) fn restore_root_state(root_top: *mut MinkGcFrame, frame_depth: usize) {
    let should_leave = with_tls_mutator(|tls| {
        tls.state.root_top.store(root_top, Ordering::Release);
        tls.frame_depth.set(frame_depth);
        frame_depth == 0 && !sched::is_on_goroutine() && tls.active.get()
    });
    if should_leave {
        leave_mutator();
    }
}

/// Pushes a compiler-allocated [`MinkGcFrame`] onto the current thread/goroutine's root chain.
///
/// # Safety
/// `frame` must remain valid on the stack until the matching [`mink_rt_gc_pop_frame`] call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mink_rt_gc_push_frame(frame: *mut MinkGcFrame) {
    let should_enter = with_tls_mutator(|tls| {
        let prev = tls.state.root_top.load(Ordering::Relaxed);
        // SAFETY: `frame` is a valid writable stack frame header.
        unsafe {
            (*frame).prev = prev;
        }
        tls.state.root_top.store(frame, Ordering::Release);
        let depth = tls.frame_depth.get();
        tls.frame_depth.set(depth + 1);
        depth == 0 && !tls.active.get()
    });
    if should_enter {
        enter_mutator();
    }
}

/// Pops the top [`MinkGcFrame`] from the current thread/goroutine's root chain.
#[unsafe(no_mangle)]
pub extern "C" fn mink_rt_gc_pop_frame() {
    let should_leave = with_tls_mutator(|tls| {
        let top = tls.state.root_top.load(Ordering::Relaxed);
        if !top.is_null() {
            // SAFETY: `top` was pushed by `mink_rt_gc_push_frame`.
            let prev = unsafe { (*top).prev };
            tls.state.root_top.store(prev, Ordering::Release);
        }
        let depth = tls.frame_depth.get().saturating_sub(1);
        tls.frame_depth.set(depth);
        // Keep goroutine worker threads active until the scheduler itself parks the G.
        depth == 0 && !sched::is_on_goroutine()
    });
    if should_leave {
        leave_mutator();
    }
}

/// Cooperative GC safepoint poll emitted at loop back-edges and runtime boundaries.
#[unsafe(no_mangle)]
pub extern "C" fn mink_rt_gc_safepoint() {
    if !GC_STOP_WORLD.load(Ordering::Relaxed) {
        return;
    }
    if is_mutator_active() {
        leave_mutator();
        enter_mutator();
    }
}

/// Yuasa + Dijkstra hybrid write barrier for a single heap pointer store `*slot = new_val`.
///
/// Called BEFORE overwriting `*slot` when writing a GC pointer into a heap-reachable location.
/// Fast path is a single relaxed atomic load when no concurrent mark is active.
///
/// # Safety
/// `slot` must point to a readable 8-byte pointer word when the write barrier is enabled.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mink_rt_write_barrier(slot: *mut *mut u8, new_val: *mut u8) {
    if !GC_MARK_ACTIVE.load(Ordering::Relaxed) {
        return;
    }
    let old_val = if slot.is_null() {
        ptr::null_mut()
    } else {
        // SAFETY: `slot` is a valid heap pointer slot before overwrite.
        unsafe { ptr::read_unaligned(slot) }
    };
    shade_barrier_pair(old_val as usize, new_val as usize);
}

/// Yuasa + Dijkstra hybrid write barrier for aggregate copies into a heap destination
/// (slices, maps, structs containing GC pointers).
///
/// # Safety
/// `dst` and `src` must be valid for reads of `size` bytes when `ptr_bitmap != 0`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mink_rt_write_barrier_range(
    dst: *const u8,
    src: *const u8,
    size: usize,
    ptr_bitmap: u64,
) {
    if ptr_bitmap == 0 || !GC_MARK_ACTIVE.load(Ordering::Relaxed) {
        return;
    }
    let mut bits = ptr_bitmap;
    while bits != 0 {
        let word_idx = bits.trailing_zeros() as usize;
        bits &= bits - 1;
        let off = word_idx * 8;
        if off + 8 <= size {
            let old_addr = if dst.is_null() {
                0
            } else {
                // SAFETY: `dst + off` is within `size`.
                unsafe { ptr::read_unaligned(dst.add(off) as *const usize) }
            };
            let new_addr = if src.is_null() {
                0
            } else {
                // SAFETY: `src + off` is within `size`.
                unsafe { ptr::read_unaligned(src.add(off) as *const usize) }
            };
            shade_barrier_pair(old_addr, new_addr);
        }
    }
}

fn shade_barrier_pair(old_addr: usize, new_addr: usize) {
    let mut new_gray: [Option<GrayItem>; 2] = [None, None];
    let mut shaded = 0u64;
    {
        let mut heap = global_heap().lock().expect("mink heap lock poisoned");
        if old_addr >= 4096
            && let Some(item) = heap.shade_addr(old_addr)
        {
            new_gray[0] = Some(item);
            shaded += 1;
        }
        if new_addr >= 4096
            && new_addr != old_addr
            && let Some(item) = heap.shade_addr(new_addr)
        {
            new_gray[1] = Some(item);
            shaded += 1;
        }
    }
    if shaded > 0 {
        GC_WB_SHADES.fetch_add(shaded, Ordering::Relaxed);
        let mut q = gray_queue().lock().expect("gray queue lock poisoned");
        for item in new_gray.into_iter().flatten() {
            q.push(item);
        }
    }
}

/// Initiates an asynchronous background GC cycle when live heap bytes cross the GC pacing threshold.
pub(crate) fn maybe_trigger_gc_on_alloc() {
    let live = GC_LIVE_BYTES.load(Ordering::Relaxed) as usize;
    let thresh = GC_NEXT_THRESHOLD.load(Ordering::Relaxed);
    if live < thresh {
        return;
    }
    if BG_GC_PENDING
        .compare_exchange(false, true, Ordering::AcqRel, Ordering::Relaxed)
        .is_err()
    {
        return;
    }
    let pair = ensure_bg_gc_thread();
    let (lock, cv) = &**pair;
    let mut pending = lock.lock().expect("bg gc trigger lock poisoned");
    *pending = true;
    cv.notify_one();
}

fn ensure_bg_gc_thread() -> &'static Arc<(Mutex<bool>, Condvar)> {
    BG_GC_TRIGGER.get_or_init(|| {
        let pair = Arc::new((Mutex::new(false), Condvar::new()));
        let bg_pair = Arc::clone(&pair);
        let _ = thread::Builder::new()
            .name("mink-gc-bg".to_owned())
            .spawn(move || {
                let (lock, cv) = &*bg_pair;
                loop {
                    {
                        let mut pending = lock.lock().expect("bg gc trigger lock poisoned");
                        while !*pending {
                            pending = cv.wait(pending).expect("bg gc condvar failed");
                        }
                        *pending = false;
                    }
                    run_gc_cycle();
                    BG_GC_PENDING.store(false, Ordering::Release);
                }
            });
        pair
    })
}

/// Runs a full synchronous-wait concurrent tri-color mark-sweep GC cycle (`gc()`).
#[unsafe(no_mangle)]
pub extern "C" fn mink_rt_gc_collect() {
    let was_active = is_mutator_active();
    if was_active {
        leave_mutator();
    }
    run_gc_cycle();
    if was_active {
        enter_mutator();
    }
}

fn start_stw() {
    let (lock, cv) = stw_sync();
    let mut st = lock.lock().expect("stw lock poisoned");
    st.stw_requested = true;
    GC_STOP_WORLD.store(true, Ordering::SeqCst);
    while st.active_mutators > 0 {
        st = cv.wait(st).expect("stw wait failed");
    }
}

fn end_stw() {
    let (lock, cv) = stw_sync();
    let mut st = lock.lock().expect("stw lock poisoned");
    st.stw_requested = false;
    GC_STOP_WORLD.store(false, Ordering::SeqCst);
    cv.notify_all();
}

/// Walks a linked chain of [`MinkGcFrame`] frames and appends every live root pointer candidate.
fn scan_frame_chain(mut frame: *mut MinkGcFrame, out_ptrs: &mut Vec<usize>) {
    while !frame.is_null() {
        // SAFETY: Called during STW when no mutator is modifying its stack frames.
        let f = unsafe { &*frame };
        let slots = unsafe { f.slots() };
        for slot in slots {
            if slot.addr.is_null() || slot.desc.is_null() {
                continue;
            }
            // SAFETY: Compiler emits valid static `MinkTypeDesc` records.
            let desc = unsafe { ptr::read_unaligned(slot.desc) };
            trace_bitmap(slot.addr as usize, desc.size, desc.ptr_bitmap, out_ptrs);
        }
        frame = f.prev;
    }
}

/// Drains the gray worklist in small batches so mutators can allocate and mutate
/// concurrently during the concurrent mark phase.
fn drain_gray_worklist_concurrent() {
    let mut batch: Vec<GrayItem> = Vec::with_capacity(64);
    let mut child_ptrs: Vec<usize> = Vec::with_capacity(128);
    let mut new_grays: Vec<GrayItem> = Vec::with_capacity(64);

    loop {
        batch.clear();
        {
            let mut q = gray_queue().lock().expect("gray queue lock poisoned");
            let take = q.len().min(64);
            if take == 0 {
                break;
            }
            let start = q.len() - take;
            batch.extend(q.drain(start..));
        }

        child_ptrs.clear();
        new_grays.clear();
        {
            let mut heap = global_heap().lock().expect("mink heap lock poisoned");
            for &item in &batch {
                heap.trace_gray_item(item, &mut child_ptrs);
            }
            for &addr in &child_ptrs {
                if let Some(g) = heap.shade_addr(addr) {
                    new_grays.push(g);
                }
            }
        }

        if !new_grays.is_empty() {
            let mut q = gray_queue().lock().expect("gray queue lock poisoned");
            q.extend(new_grays.drain(..));
        }
    }
}

/// Executes a complete concurrent tri-color mark-sweep collection cycle:
/// 1. Brief STW Mark Setup: clear mark bits, enable hybrid write barrier, scan exact roots.
/// 2. Concurrent Mark: background marker thread drains gray worklist while mutators run!
/// 3. Brief STW Mark Termination: drain write-barrier gray tail, disable write barrier.
/// 4. Sweep: reclaim unreachable small slots, large spans, and custom GC objects while
///    `GC_ALLOC_BLACK` protects any allocations occurring between Phase 3 `end_stw()` and sweep.
fn run_gc_cycle() {
    let _cycle_guard = gc_cycle_lock().lock().expect("gc cycle lock poisoned");

    // --- Phase 1: STW Mark Setup ---
    start_stw();
    let mut root_ptrs: Vec<usize> = Vec::with_capacity(256);
    {
        // Scan all registered OS thread root chains (active main thread + active M threads).
        let mutators = mutators_list().lock().expect("mutators lock poisoned");
        for m in mutators.iter() {
            let top = m.root_top.load(Ordering::Acquire);
            scan_frame_chain(top, &mut root_ptrs);
        }
    }
    // Scan all parked / runnable goroutines (their saved `gc_root_top` + captured `arg_ptr`).
    sched::collect_goroutine_roots(|frame_top, extra_ptr| {
        scan_frame_chain(frame_top, &mut root_ptrs);
        if extra_ptr >= 4096 {
            root_ptrs.push(extra_ptr);
        }
    });
    // Scan runtime-pinned external GC roots (e.g. active `time.After` timer channels).
    {
        let ext = external_roots_list()
            .lock()
            .expect("external roots lock poisoned");
        root_ptrs.extend(ext.iter().copied());
    }

    let mut initial_grays: Vec<GrayItem> = Vec::with_capacity(root_ptrs.len());
    {
        let mut heap = global_heap().lock().expect("mink heap lock poisoned");
        heap.clear_all_marks();
        GC_ALLOC_BLACK.store(true, Ordering::SeqCst);
        GC_MARK_ACTIVE.store(true, Ordering::SeqCst);
        for &addr in &root_ptrs {
            if let Some(item) = heap.shade_addr(addr) {
                initial_grays.push(item);
            }
        }
    }
    {
        let mut q = gray_queue().lock().expect("gray queue lock poisoned");
        q.clear();
        q.extend(initial_grays);
    }
    // Release STW — mutators now execute CONCURRENTLY with the marker!
    end_stw();

    // --- Phase 2: Concurrent Tri-Color Marking on dedicated marker thread ---
    let marker_done = AtomicUsize::new(0);
    thread::scope(|s| {
        s.spawn(|| {
            drain_gray_worklist_concurrent();
            marker_done.store(1, Ordering::Release);
        });
    });
    debug_assert_eq!(marker_done.load(Ordering::Acquire), 1);

    // --- Phase 3: STW Mark Termination ---
    start_stw();
    drain_gray_worklist_concurrent();
    GC_MARK_ACTIVE.store(false, Ordering::SeqCst);
    end_stw();

    // --- Phase 4: Sweep ---
    // `GC_ALLOC_BLACK` remains `true` until `sweep_all()` completes under the heap lock so any
    // object allocated between `end_stw()` and acquiring `HEAP` is born black and never swept.
    {
        let mut heap = global_heap().lock().expect("mink heap lock poisoned");
        let (_freed_objs, _freed_bytes, live_bytes) = heap.sweep_all();
        let pct = GC_PERCENT.load(Ordering::Relaxed);
        let min_thresh = GC_MIN_THRESHOLD.load(Ordering::Relaxed);
        let next_goal = (live_bytes as usize).saturating_mul(100 + pct) / 100;
        GC_NEXT_THRESHOLD.store(next_goal.max(min_thresh), Ordering::Release);
        GC_ALLOC_BLACK.store(false, Ordering::SeqCst);
    }
    GC_COLLECTIONS.fetch_add(1, Ordering::Relaxed);
}
