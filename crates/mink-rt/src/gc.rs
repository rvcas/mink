//! Concurrent tri-color mark-sweep garbage collector with Yuasa + Dijkstra
//! hybrid write barrier and precise compiler-emitted stack root frames.
//!
//! # Lock Ordering (strictly acyclic)
//! 1. `GC_CYCLE_LOCK` (GC coordinator only; mutators always call `leave_mutator` first)
//! 2. `STW_STATE` (mutator enter/leave/park coordination)
//! 3. `MUTATORS`, `EXTERNAL_ROOTS`, `GLOBAL_ROOTS` (leaf registries; never acquired while holding each other, `HEAP`, or `GRAY_QUEUE`)
//! 4. `HEAP` and `GRAY_QUEUE` are NEVER held simultaneously.

use std::cell::{Cell, RefCell};
use std::marker::PhantomData;
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread;

use crate::heap::{
    CustomTraceEntry, GC_ALLOC_BLACK, GC_CACHE_EPOCH, GC_COLLECTIONS, GC_LIVE_BYTES,
    GC_MARK_ACTIVE, GC_MIN_THRESHOLD, GC_NEXT_THRESHOLD, GC_PERCENT, GC_SWEEPING, GC_WB_SHADES,
    GrayItem, MinkTypeDesc, PtrBitmap, global_heap, trace_desc,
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
}

/// Packed atomic mutator state for lock-free `enter_mutator` / `leave_mutator` fast paths:
/// - MSB (`STW_REQUESTED_BIT`): set while STW GC is requested or active.
/// - Low bits (`ACTIVE_MASK`): number of OS threads currently inside active Mink mutator state.
const STW_REQUESTED_BIT: usize = 1usize << (usize::BITS - 1);
const ACTIVE_MASK: usize = !STW_REQUESTED_BIT;
static MUTATOR_STATE: AtomicUsize = AtomicUsize::new(0);

/// Global STW flag polled inline at loop back-edges by JIT/AOT codegen.
#[unsafe(no_mangle)]
pub static mink_rt_gc_stop_world: AtomicBool = AtomicBool::new(false);
const _: () = assert!(std::mem::size_of::<AtomicBool>() == 1);
use mink_rt_gc_stop_world as GC_STOP_WORLD;

#[inline]
pub(crate) fn stop_world_requested() -> bool {
    GC_STOP_WORLD.load(Ordering::Relaxed)
}
static BG_GC_PENDING: AtomicBool = AtomicBool::new(false);

static GC_CYCLE_LOCK: OnceLock<Mutex<()>> = OnceLock::new();
static STW_SYNC: OnceLock<(Mutex<StwState>, Condvar)> = OnceLock::new();
static MUTATORS: OnceLock<Mutex<Vec<Arc<MutatorState>>>> = OnceLock::new();
static GRAY_QUEUE: OnceLock<Mutex<Vec<GrayItem>>> = OnceLock::new();
static BG_GC_TRIGGER: OnceLock<Arc<(Mutex<bool>, Condvar)>> = OnceLock::new();

pub(crate) fn gc_cycle_lock() -> &'static Mutex<()> {
    GC_CYCLE_LOCK.get_or_init(|| Mutex::new(()))
}

fn stw_sync() -> &'static (Mutex<StwState>, Condvar) {
    STW_SYNC.get_or_init(|| {
        (
            Mutex::new(StwState {
                stw_requested: false,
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

struct GlobalRootEntry {
    addr: usize,
    desc: *const MinkTypeDesc,
    owner_tag: u64,
}

// SAFETY: Registered global addresses and `MinkTypeDesc` pointers remain valid for
// process lifetime (`owner_tag == 0`) or until unregistered under `GLOBAL_ROOTS`
// in `JitProgram::drop` (`owner_tag != 0`).
unsafe impl Send for GlobalRootEntry {}

static GLOBAL_ROOTS: OnceLock<Mutex<Vec<GlobalRootEntry>>> = OnceLock::new();

fn global_roots_list() -> &'static Mutex<Vec<GlobalRootEntry>> {
    GLOBAL_ROOTS.get_or_init(|| Mutex::new(Vec::new()))
}

/// Registers a pointer-bearing package-level mutable `var` global slot with the GC.
///
/// - `owner_tag == 0` denotes an AOT process-lifetime global.
/// - `owner_tag != 0` identifies a specific in-process `JitProgram` so `JitProgram::drop`
///   can unregister all of its globals via [`mink_rt_gc_unregister_globals`].
///
/// # Safety
/// `addr` must point to a valid writable global slot laid out according to `*desc`, and
/// both `addr` and `desc` must remain valid until unregistered (or process exit if `owner_tag == 0`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mink_rt_gc_register_global(
    addr: *const u8,
    desc: *const MinkTypeDesc,
    owner_tag: u64,
) {
    if addr.is_null() || desc.is_null() {
        return;
    }
    let addr_usize = addr as usize;
    let mut roots = global_roots_list()
        .lock()
        .expect("global roots lock poisoned");
    if let Some(existing) = roots
        .iter_mut()
        .find(|entry| entry.addr == addr_usize && entry.owner_tag == owner_tag)
    {
        existing.desc = desc;
    } else {
        roots.push(GlobalRootEntry {
            addr: addr_usize,
            desc,
            owner_tag,
        });
    }
}

/// Unregisters every package global GC root previously registered under `owner_tag`.
///
/// A no-op when `owner_tag == 0` (AOT process-lifetime globals).
#[unsafe(no_mangle)]
pub extern "C" fn mink_rt_gc_unregister_globals(owner_tag: u64) {
    if owner_tag == 0 {
        return;
    }
    let mut roots = global_roots_list()
        .lock()
        .expect("global roots lock poisoned");
    roots.retain(|entry| entry.owner_tag != owner_tag);
}

/// Returns the number of currently registered global GC roots tagged with `owner_tag`.
pub fn global_root_count_for_owner(owner_tag: u64) -> usize {
    let roots = global_roots_list()
        .lock()
        .expect("global roots lock poisoned");
    roots.iter().filter(|e| e.owner_tag == owner_tag).count()
}

fn gray_queue() -> &'static Mutex<Vec<GrayItem>> {
    GRAY_QUEUE.get_or_init(|| Mutex::new(Vec::new()))
}

struct ThreadGcLocal {
    state: Arc<MutatorState>,
    frame_depth: usize,
    /// Strictly increasing stack of pre-increment `frame_depth` values at which
    /// `mink_rt_gc_push_frame` transitioned `active: false -> true`.
    /// Empty on normal active execution (goroutines and `MutatorGuard`-bracketed `main`),
    /// avoiding heap allocation even under deep recursion.
    frame_entered_depths: Vec<usize>,
    mutator_scope_depth: usize,
    /// Strictly increasing stack of pre-increment `mutator_scope_depth` values at which
    /// `mink_rt_gc_enter_mutator` transitioned `active: false -> true`.
    mutator_entered_depths: Vec<usize>,
    active: bool,
}

#[inline]
fn enter_mutator_counter() {
    loop {
        let prev = MUTATOR_STATE.fetch_add(1, Ordering::AcqRel);
        if prev & STW_REQUESTED_BIT == 0 {
            return;
        }
        // STW was requested concurrently: roll back our increment immediately and notify
        // `start_stw` if we dropped active count back to 0.
        let prev_sub = MUTATOR_STATE.fetch_sub(1, Ordering::AcqRel);
        if prev_sub == (STW_REQUESTED_BIT | 1) {
            let (lock, cv) = stw_sync();
            let _guard = lock.lock().expect("stw lock poisoned");
            cv.notify_all();
        }
        let (lock, cv) = stw_sync();
        let mut st = lock.lock().expect("stw lock poisoned");
        while st.stw_requested {
            st = cv.wait(st).expect("stw condvar wait failed");
        }
    }
}

#[inline]
fn leave_mutator_counter() {
    let prev = MUTATOR_STATE.fetch_sub(1, Ordering::AcqRel);
    debug_assert!(
        (prev & ACTIVE_MASK) > 0,
        "leave_mutator_counter underflow: prev={prev:#x}"
    );
    if prev == (STW_REQUESTED_BIT | 1) {
        let (lock, cv) = stw_sync();
        let _guard = lock.lock().expect("stw lock poisoned");
        cv.notify_all();
    }
}

impl Drop for ThreadGcLocal {
    fn drop(&mut self) {
        // Clear `root_top` BEFORE decrementing `active_mutators` so STW Phase 1 can never
        // dereference a dying/unwinding thread's stack before removal from `MUTATORS`.
        self.state
            .root_top
            .store(ptr::null_mut(), Ordering::Release);
        if self.active {
            self.active = false;
            leave_mutator_counter();
        }
        let mut list = mutators_list().lock().expect("mutators lock poisoned");
        if let Some(pos) = list.iter().position(|m| Arc::ptr_eq(m, &self.state)) {
            list.swap_remove(pos);
        }
    }
}

thread_local! {
    static TLS_MUTATOR: RefCell<Option<ThreadGcLocal>> = const { RefCell::new(None) };
    static TLS_FAST_ACTIVE: Cell<bool> = const { Cell::new(false) };
    static TLS_FAST_ROOT_TOP: Cell<*const AtomicPtr<MinkGcFrame>> = const { Cell::new(ptr::null()) };
    static TLS_FAST_FRAME_DEPTH: Cell<usize> = const { Cell::new(0) };
    static TLS_FAST_HAS_INACTIVE_FRAMES: Cell<bool> = const { Cell::new(false) };
    static TLS_FAST_STAY_ACTIVE: Cell<bool> = const { Cell::new(false) };
}

/// Marks whether `mink_rt_gc_pop_frame` may stay active at `depth <= 1` on the lock-free fast path
/// (true on scheduler worker threads `M` and inside outer `mink_rt_gc_enter_mutator` scopes).
#[inline(never)]
pub(crate) fn set_stay_active(stay: bool) {
    TLS_FAST_STAY_ACTIVE.with(|c| c.set(stay));
}

/// Unregisters the calling OS thread's GC mutator state immediately (used before temporary
/// syscall-compensating `M` worker threads exit so `MUTATORS` never leaks).
#[inline(never)]
pub(crate) fn unregister_current_thread_mutator() {
    TLS_FAST_ACTIVE.with(|c| c.set(false));
    TLS_FAST_ROOT_TOP.with(|c| c.set(ptr::null()));
    TLS_FAST_FRAME_DEPTH.with(|c| c.set(0));
    TLS_FAST_HAS_INACTIVE_FRAMES.with(|c| c.set(false));
    TLS_FAST_STAY_ACTIVE.with(|c| c.set(false));
    let local = TLS_MUTATOR.with(|cell| cell.borrow_mut().take());
    drop(local);
}

fn with_tls_mutator<R>(f: impl FnOnce(&mut ThreadGcLocal) -> R) -> R {
    TLS_MUTATOR.with(|cell| {
        let mut opt = cell.borrow_mut();
        if opt.is_none() {
            let state = Arc::new(MutatorState {
                root_top: AtomicPtr::new(ptr::null_mut()),
            });
            TLS_FAST_ROOT_TOP.with(|c| c.set(&raw const state.root_top));
            mutators_list()
                .lock()
                .expect("mutators lock poisoned")
                .push(Arc::clone(&state));
            *opt = Some(ThreadGcLocal {
                state,
                frame_depth: 0,
                frame_entered_depths: Vec::new(),
                mutator_scope_depth: 0,
                mutator_entered_depths: Vec::new(),
                active: false,
            });
        }
        f(opt.as_mut().unwrap())
    })
}

/// Marks the calling OS thread as actively running Mink mutator code.
/// Waits if a stop-the-world GC pause is currently in progress.
#[inline(never)]
pub(crate) fn enter_mutator() {
    if TLS_FAST_ACTIVE.with(Cell::get) {
        return;
    }
    with_tls_mutator(|tls| {
        if tls.active {
            TLS_FAST_ACTIVE.with(|c| c.set(true));
            return;
        }
        enter_mutator_counter();
        tls.active = true;
        TLS_FAST_ACTIVE.with(|c| c.set(true));
    });
}

/// Marks the calling OS thread as paused / outside Mink mutator code (e.g. blocked
/// on a channel, parked in scheduler, or returning to host Rust code).
/// Its registered `root_top` remains valid and IS scanned if a GC runs while paused.
#[inline(never)]
pub(crate) fn leave_mutator() {
    if !TLS_FAST_ACTIVE.with(Cell::get) {
        return;
    }
    with_tls_mutator(|tls| {
        if !tls.active {
            TLS_FAST_ACTIVE.with(|c| c.set(false));
            return;
        }
        tls.active = false;
        TLS_FAST_ACTIVE.with(|c| c.set(false));
        leave_mutator_counter();
    });
}

/// Returns whether the calling thread is currently marked as an active mutator.
#[inline(never)]
pub(crate) fn is_mutator_active() -> bool {
    TLS_FAST_ACTIVE.with(Cell::get)
}

/// Inline-eligible fast check for internal `mink-rt` callers that do not migrate across `M`s
/// while holding the result (e.g. `mink_rt_alloc` fast path).
#[inline]
pub(crate) fn is_mutator_active_fast() -> bool {
    TLS_FAST_ACTIVE.with(Cell::get)
}

/// Swaps the current thread's `MinkGcFrame` root chain head (used on goroutine context switch).
#[inline(never)]
pub(crate) fn swap_root_top(new_top: *mut MinkGcFrame) -> *mut MinkGcFrame {
    let fast_ptr = TLS_FAST_ROOT_TOP.with(Cell::get);
    if !fast_ptr.is_null() {
        // SAFETY: `fast_ptr` points to the live `Arc<MutatorState>::root_top` for this thread,
        // and only this thread writes to its own `root_top` (STW GC only reads after parking).
        unsafe {
            let old = (*fast_ptr).load(Ordering::Relaxed);
            (*fast_ptr).store(new_top, Ordering::Release);
            return old;
        }
    }
    with_tls_mutator(|tls| {
        let old = tls.state.root_top.load(Ordering::Relaxed);
        tls.state.root_top.store(new_top, Ordering::Release);
        old
    })
}

/// Captures the current thread's `(root_top, frame_depth)` for panic-unwind frame restoration.
#[inline(never)]
pub(crate) fn current_root_state() -> (*mut MinkGcFrame, usize) {
    let depth = TLS_FAST_FRAME_DEPTH.with(Cell::get);
    let fast_ptr = TLS_FAST_ROOT_TOP.with(Cell::get);
    if !fast_ptr.is_null() {
        // SAFETY: `fast_ptr` points to the live `Arc<MutatorState>::root_top` for this thread.
        return (unsafe { (*fast_ptr).load(Ordering::Acquire) }, depth);
    }
    with_tls_mutator(|tls| (tls.state.root_top.load(Ordering::Acquire), depth))
}

/// Enters a re-entrant outer GC mutator scope for the calling OS thread (used by AOT `main`
/// wrappers, JIT `JitProgram` invocations, and guarded FFI entry points).
///
/// While `mutator_scope_depth > 0`, [`mink_rt_gc_pop_frame`] and [`restore_root_state`] keep the
/// OS thread registered as an active mutator even when `frame_depth == 0`, preventing concurrent
/// or paced GC from sweeping unrooted register return values or racing with zero-root functions.
#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn mink_rt_gc_enter_mutator() {
    let should_enter = with_tls_mutator(|tls| {
        let depth = tls.mutator_scope_depth;
        tls.mutator_scope_depth = depth + 1;
        TLS_FAST_STAY_ACTIVE.with(|c| c.set(true));
        if !tls.active {
            tls.mutator_entered_depths.push(depth);
            true
        } else {
            false
        }
    });
    if should_enter {
        enter_mutator();
    }
}

/// Leaves a re-entrant outer GC mutator scope previously entered by [`mink_rt_gc_enter_mutator`].
///
/// Leaves active mutator state if this scope transitioned `active: false -> true` while inside
/// an enclosing syscall, OR on the outermost exit (`1 -> 0`) when no `MinkGcFrame`s remain
/// pushed and the calling thread is not executing on a goroutine.
#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn mink_rt_gc_leave_mutator() {
    let cur_frame_depth = TLS_FAST_FRAME_DEPTH.with(Cell::get);
    let should_leave = with_tls_mutator(|tls| {
        tls.frame_depth = cur_frame_depth;
        if tls.mutator_scope_depth == 0 {
            return false;
        }
        let depth = tls.mutator_scope_depth - 1;
        tls.mutator_scope_depth = depth;
        if depth == 0 && !sched::is_on_goroutine() {
            TLS_FAST_STAY_ACTIVE.with(|c| c.set(false));
        }
        let entered_from_inactive = if tls.mutator_entered_depths.last() == Some(&depth) {
            tls.mutator_entered_depths.pop();
            true
        } else {
            false
        };
        tls.active
            && ((entered_from_inactive && sched::is_in_syscall())
                || (depth == 0 && cur_frame_depth == 0 && !sched::is_on_goroutine()))
    });
    if should_leave {
        leave_mutator();
    }
}

/// RAII guard pairing [`mink_rt_gc_enter_mutator`] and [`mink_rt_gc_leave_mutator`].
///
/// Intentionally `!Send` so it cannot be dropped on a different OS thread than it was entered on.
/// Safe to nest re-entrantly (including across panic unwinding).
pub struct MutatorGuard {
    _not_send: PhantomData<*mut ()>,
}

impl MutatorGuard {
    /// Enters a re-entrant GC mutator scope on the current OS thread.
    #[inline(never)]
    pub fn enter() -> Self {
        mink_rt_gc_enter_mutator();
        Self {
            _not_send: PhantomData,
        }
    }
}

impl Drop for MutatorGuard {
    #[inline(never)]
    fn drop(&mut self) {
        mink_rt_gc_leave_mutator();
    }
}

/// Internal zero-overhead RAII guard ensuring the calling thread is an active GC mutator.
///
/// If the caller is already active (goroutines, JIT/AOT `main`, or callers holding an outer
/// mutator scope), this performs a single TLS check and leaves caller state untouched on drop.
/// Otherwise it calls [`enter_mutator`] / [`leave_mutator`] directly (bypassing
/// `mutator_scope_depth`) so leaf runtime FFI helpers invoked inside `enter_syscall()`
/// unconditionally restore `active == false` on drop.
pub(crate) struct ActiveMutatorGuard {
    entered: bool,
    _not_send: PhantomData<*mut ()>,
}

impl ActiveMutatorGuard {
    #[inline(never)]
    pub(crate) fn enter() -> Self {
        if is_mutator_active() {
            Self {
                entered: false,
                _not_send: PhantomData,
            }
        } else {
            enter_mutator();
            Self {
                entered: true,
                _not_send: PhantomData,
            }
        }
    }
}

impl Drop for ActiveMutatorGuard {
    #[inline(never)]
    fn drop(&mut self) {
        if self.entered {
            leave_mutator();
        }
    }
}

/// Restores the current thread's `(root_top, frame_depth)` after a panic unwinds inner frames.
#[inline(never)]
pub(crate) fn restore_root_state(root_top: *mut MinkGcFrame, frame_depth: usize) {
    TLS_FAST_FRAME_DEPTH.with(|c| c.set(frame_depth));
    let should_leave = with_tls_mutator(|tls| {
        tls.state.root_top.store(root_top, Ordering::Release);
        tls.frame_depth = frame_depth;
        let mut entered_from_inactive = false;
        while tls
            .frame_entered_depths
            .last()
            .is_some_and(|&d| d >= frame_depth)
        {
            tls.frame_entered_depths.pop();
            entered_from_inactive = true;
        }
        TLS_FAST_HAS_INACTIVE_FRAMES.with(|c| c.set(!tls.frame_entered_depths.is_empty()));
        tls.active
            && ((entered_from_inactive && sched::is_in_syscall())
                || (frame_depth == 0 && tls.mutator_scope_depth == 0 && !sched::is_on_goroutine()))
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
#[inline(never)]
pub unsafe extern "C" fn mink_rt_gc_push_frame(frame: *mut MinkGcFrame) {
    if TLS_FAST_ACTIVE.with(Cell::get) {
        let root_top_ptr = TLS_FAST_ROOT_TOP.with(Cell::get);
        if !root_top_ptr.is_null() {
            // SAFETY: `root_top_ptr` points to this thread's live `Arc<MutatorState>::root_top`,
            // and `frame` is a valid writable stack frame header.
            let root_top = unsafe { &*root_top_ptr };
            let prev = root_top.load(Ordering::Relaxed);
            unsafe {
                (*frame).prev = prev;
            }
            root_top.store(frame, Ordering::Release);
            TLS_FAST_FRAME_DEPTH.with(|c| c.set(c.get() + 1));
            return;
        }
    }
    let should_enter = with_tls_mutator(|tls| {
        let prev = tls.state.root_top.load(Ordering::Relaxed);
        // SAFETY: `frame` is a valid writable stack frame header.
        unsafe {
            (*frame).prev = prev;
        }
        tls.state.root_top.store(frame, Ordering::Release);
        let depth = TLS_FAST_FRAME_DEPTH.with(Cell::get);
        TLS_FAST_FRAME_DEPTH.with(|c| c.set(depth + 1));
        tls.frame_depth = depth + 1;
        if !tls.active {
            tls.frame_entered_depths.push(depth);
            TLS_FAST_HAS_INACTIVE_FRAMES.with(|c| c.set(true));
            true
        } else {
            false
        }
    });
    if should_enter {
        enter_mutator();
    }
}

/// Pops the top [`MinkGcFrame`] from the current thread/goroutine's root chain.
#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn mink_rt_gc_pop_frame() {
    if TLS_FAST_ACTIVE.with(Cell::get) && !TLS_FAST_HAS_INACTIVE_FRAMES.with(Cell::get) {
        let depth = TLS_FAST_FRAME_DEPTH.with(Cell::get);
        if depth > 1 || TLS_FAST_STAY_ACTIVE.with(Cell::get) {
            let root_top_ptr = TLS_FAST_ROOT_TOP.with(Cell::get);
            if !root_top_ptr.is_null() {
                // SAFETY: `root_top_ptr` points to this thread's live `Arc<MutatorState>::root_top`.
                let root_top = unsafe { &*root_top_ptr };
                let top = root_top.load(Ordering::Relaxed);
                if !top.is_null() {
                    let prev = unsafe { (*top).prev };
                    root_top.store(prev, Ordering::Release);
                }
                TLS_FAST_FRAME_DEPTH.with(|c| c.set(depth.saturating_sub(1)));
                return;
            }
        }
    }
    let should_leave = with_tls_mutator(|tls| {
        // Always unlink `root_top` FIRST (a goroutine migrated across Ms may pop a live
        // frame on a worker thread whose local `frame_depth == 0`).
        let top = tls.state.root_top.load(Ordering::Relaxed);
        if !top.is_null() {
            // SAFETY: `top` was pushed by `mink_rt_gc_push_frame`.
            let prev = unsafe { (*top).prev };
            tls.state.root_top.store(prev, Ordering::Release);
        }
        let cur_depth = TLS_FAST_FRAME_DEPTH.with(Cell::get);
        if cur_depth == 0 {
            tls.frame_depth = 0;
            return false;
        }
        let depth = cur_depth - 1;
        TLS_FAST_FRAME_DEPTH.with(|c| c.set(depth));
        tls.frame_depth = depth;
        let entered_from_inactive = if tls.frame_entered_depths.last() == Some(&depth) {
            tls.frame_entered_depths.pop();
            TLS_FAST_HAS_INACTIVE_FRAMES.with(|c| c.set(!tls.frame_entered_depths.is_empty()));
            true
        } else {
            false
        };
        // Keep goroutine worker threads and threads inside an outer mutator scope active
        // until the scheduler parks the G or the outer mutator scope exits, unless this
        // frame itself activated mutator state from inside an enclosing syscall.
        tls.active
            && ((entered_from_inactive && sched::is_in_syscall())
                || (depth == 0 && tls.mutator_scope_depth == 0 && !sched::is_on_goroutine()))
    });
    if should_leave {
        leave_mutator();
    }
}

/// Cooperative GC safepoint poll emitted at loop back-edges and runtime boundaries.
#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn mink_rt_gc_safepoint() {
    if !GC_STOP_WORLD.load(Ordering::Relaxed) {
        return;
    }
    if is_mutator_active() {
        leave_mutator();
        enter_mutator();
    }
}

/// Notifies the Mink GC & M:N scheduler that the current thread/goroutine is entering a
/// potentially blocking OS syscall or C FFI call (leaves GC mutator state and hands off `P`).
#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn mink_rt_gc_enter_syscall() {
    sched::enter_syscall();
}

/// Notifies the Mink GC & M:N scheduler that the current thread/goroutine has returned from a
/// blocking OS syscall or C FFI call (reacquires a `P` or requeues `G`, and re-enters GC mutator).
#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn mink_rt_gc_leave_syscall() {
    sched::exit_syscall();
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

unsafe fn write_barrier_bitmap_word(
    dst: *const u8,
    src: *const u8,
    size: usize,
    base_word_idx: usize,
    bits_word: u64,
) {
    let mut bits = bits_word;
    while bits != 0 {
        let tz = bits.trailing_zeros() as usize;
        bits &= bits - 1;
        let off = (base_word_idx + tz).saturating_mul(8);
        if off.checked_add(8).is_some_and(|end| end <= size) {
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

/// Yuasa + Dijkstra hybrid write barrier for aggregate copies into a heap destination
/// (slices, maps, structs containing GC pointers `<= 512B`).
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
    unsafe { write_barrier_bitmap_word(dst, src, size, 0, ptr_bitmap) };
}

/// Internal write barrier over an owned [`PtrBitmap`] (used by `MinkMap` and `MinkChan`).
///
/// # Safety
/// `dst` and `src` (when non-null) must be valid for reads of `size` bytes.
pub(crate) unsafe fn write_barrier_ptr_bitmap(
    dst: *const u8,
    src: *const u8,
    size: usize,
    bitmap: &PtrBitmap,
) {
    if !bitmap.has_pointers() || !GC_MARK_ACTIVE.load(Ordering::Relaxed) {
        return;
    }
    match bitmap {
        PtrBitmap::None => {}
        PtrBitmap::Inline(bm) => unsafe { write_barrier_bitmap_word(dst, src, size, 0, *bm) },
        PtrBitmap::Ext { lo, ext } => unsafe {
            write_barrier_bitmap_word(dst, src, size, 0, *lo);
            for (k, &w) in ext.iter().enumerate() {
                if w != 0 {
                    write_barrier_bitmap_word(dst, src, size, (k + 1) * 64, w);
                }
            }
        },
    }
}

/// Yuasa + Dijkstra hybrid write barrier for aggregate copies `> 512B` described by a
/// [`MinkTypeDesc`] (traces both `ptr_bitmap` and `ext_bitmap_ptr[0..ext_bitmap_words]`).
///
/// # Safety
/// `type_desc` must be null or valid; `dst` and `src` (when non-null) must be readable for
/// `(*type_desc).size` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mink_rt_write_barrier_desc(
    dst: *const u8,
    src: *const u8,
    type_desc: *const MinkTypeDesc,
) {
    if type_desc.is_null() || !GC_MARK_ACTIVE.load(Ordering::Relaxed) {
        return;
    }
    let desc = unsafe { ptr::read_unaligned(type_desc) };
    if desc.ptr_bitmap != 0 {
        unsafe { write_barrier_bitmap_word(dst, src, desc.size, 0, desc.ptr_bitmap) };
    }
    if !desc.ext_bitmap_ptr.is_null() && desc.ext_bitmap_words > 0 {
        let ext = unsafe { std::slice::from_raw_parts(desc.ext_bitmap_ptr, desc.ext_bitmap_words) };
        for (k, &w) in ext.iter().enumerate() {
            if w != 0 {
                unsafe { write_barrier_bitmap_word(dst, src, desc.size, (k + 1) * 64, w) };
            }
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

/// Batch hybrid write-barrier helper used by custom GC containers (such as `MinkMap`)
/// to shade captured overwritten/deleted pointers strictly outside container locks.
pub(crate) fn shade_addrs(addrs: &[usize]) {
    if addrs.is_empty() || !GC_MARK_ACTIVE.load(Ordering::Relaxed) {
        return;
    }
    let mut new_grays: Vec<GrayItem> = Vec::new();
    {
        let mut heap = global_heap().lock().expect("mink heap lock poisoned");
        for &addr in addrs {
            if addr >= 4096
                && let Some(item) = heap.shade_addr(addr)
            {
                new_grays.push(item);
            }
        }
    }
    if !new_grays.is_empty() {
        GC_WB_SHADES.fetch_add(new_grays.len() as u64, Ordering::Relaxed);
        let mut q = gray_queue().lock().expect("gray queue lock poisoned");
        q.extend(new_grays);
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
#[inline(never)]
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
    MUTATOR_STATE.fetch_or(STW_REQUESTED_BIT, Ordering::SeqCst);
    while (MUTATOR_STATE.load(Ordering::SeqCst) & ACTIVE_MASK) > 0 {
        st = cv.wait(st).expect("stw wait failed");
    }
}

fn end_stw() {
    let (lock, cv) = stw_sync();
    let mut st = lock.lock().expect("stw lock poisoned");
    st.stw_requested = false;
    MUTATOR_STATE.fetch_and(ACTIVE_MASK, Ordering::SeqCst);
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
            unsafe { trace_desc(slot.addr as usize, slot.desc, out_ptrs) };
        }
        frame = f.prev;
    }
}

/// Drains the gray worklist in small batches so mutators can allocate and mutate
/// concurrently during the concurrent mark phase.
fn drain_gray_worklist_concurrent() {
    let mut batch: Vec<GrayItem> = Vec::with_capacity(512);
    let mut custom_traces: Vec<CustomTraceEntry> = Vec::with_capacity(16);
    let mut child_ptrs: Vec<usize> = Vec::with_capacity(1024);
    let mut new_grays: Vec<GrayItem> = Vec::with_capacity(512);

    loop {
        batch.clear();
        {
            let mut q = gray_queue().lock().expect("gray queue lock poisoned");
            let take = q.len().min(512);
            if take == 0 {
                break;
            }
            let start = q.len() - take;
            batch.extend(q.drain(start..));
        }

        custom_traces.clear();
        child_ptrs.clear();
        new_grays.clear();
        {
            let mut heap = global_heap().lock().expect("mink heap lock poisoned");
            for item in &batch {
                match item {
                    GrayItem::SpanSlot { .. } => heap.trace_gray_item(item, &mut child_ptrs),
                    GrayItem::Custom(addr) => {
                        if let Some(entry) = heap.lookup_custom_trace(*addr) {
                            custom_traces.push(entry);
                        }
                    }
                }
            }
            if custom_traces.is_empty() {
                for &addr in &child_ptrs {
                    if let Some(g) = heap.shade_addr(addr) {
                        new_grays.push(g);
                    }
                }
            }
        }

        // Trace custom GC objects (`MinkMap`, `MinkChan`) strictly OUTSIDE the `HEAP` lock so
        // mutators holding container locks can never AB-BA deadlock with `HEAP`. Safe because
        // `GC_CYCLE_LOCK` prevents `sweep_all()` from dropping any `CustomGcObj` until Phase 4.
        if !custom_traces.is_empty() {
            for &(ptr, trace_fn) in &custom_traces {
                // SAFETY: `ptr` is a live `CustomGcObj` pinned by `GC_CYCLE_LOCK` until Phase 4.
                unsafe { trace_fn(ptr, &mut child_ptrs) };
            }
            if !child_ptrs.is_empty() {
                let mut heap = global_heap().lock().expect("mink heap lock poisoned");
                for &addr in &child_ptrs {
                    if let Some(g) = heap.shade_addr(addr) {
                        new_grays.push(g);
                    }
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
    // Scan registered package-level mutable `var` global GC roots.
    {
        let globals = global_roots_list()
            .lock()
            .expect("global roots lock poisoned");
        for entry in globals.iter() {
            // SAFETY: Registered global addresses & descriptors remain valid while present in
            // `GLOBAL_ROOTS` (unregistered under this mutex before `JitProgram` drops).
            unsafe { trace_desc(entry.addr, entry.desc, &mut root_ptrs) };
        }
    }

    {
        let mut q = gray_queue().lock().expect("gray queue lock poisoned");
        q.clear();
    }
    let mut initial_grays: Vec<GrayItem> = Vec::with_capacity(root_ptrs.len());
    {
        let mut heap = global_heap().lock().expect("mink heap lock poisoned");
        heap.clear_all_marks();
        GC_CACHE_EPOCH.fetch_add(1, Ordering::SeqCst);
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
        q.extend(initial_grays);
    }
    // Release STW — mutators now execute CONCURRENTLY with the marker!
    end_stw();

    // --- Phase 2: Concurrent Tri-Color Marking ---
    // Runs directly on the GC coordinator thread (no extra OS thread spawn/join per cycle).
    drain_gray_worklist_concurrent();

    // --- Phase 3: STW Mark Termination ---
    // Set `GC_SWEEPING` and bump `GC_CACHE_EPOCH` while all mutators are paused so every
    // thread-local black-span `mcache` is invalidated before Phase 4 sweep touches any span.
    start_stw();
    drain_gray_worklist_concurrent();
    GC_MARK_ACTIVE.store(false, Ordering::SeqCst);
    GC_SWEEPING.store(true, Ordering::SeqCst);
    GC_CACHE_EPOCH.fetch_add(1, Ordering::SeqCst);
    end_stw();

    // --- Phase 4: Sweep ---
    // `GC_ALLOC_BLACK` and `GC_SWEEPING` remain `true` until `sweep_all()` completes under `HEAP`
    // so any allocation during sweep goes through `HEAP` lock and is born black.
    {
        let mut heap = global_heap().lock().expect("mink heap lock poisoned");
        let (_freed_objs, _freed_bytes, live_bytes) = heap.sweep_all();
        let pct = GC_PERCENT.load(Ordering::Relaxed);
        let min_thresh = GC_MIN_THRESHOLD.load(Ordering::Relaxed);
        let next_goal = (live_bytes as usize).saturating_mul(100 + pct) / 100;
        GC_NEXT_THRESHOLD.store(next_goal.max(min_thresh), Ordering::Release);
        GC_ALLOC_BLACK.store(false, Ordering::SeqCst);
        GC_CACHE_EPOCH.fetch_add(1, Ordering::SeqCst);
        GC_SWEEPING.store(false, Ordering::SeqCst);
    }
    GC_COLLECTIONS.fetch_add(1, Ordering::Relaxed);
    drop(_cycle_guard);
    thread::yield_now();
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::heap::{MinkTypeDesc, SCALAR_PTR_DESC, mink_rt_alloc};

    #[test]
    fn global_roots_register_trace_ext_bitmap_and_unregister() {
        let tag: u64 = 0xDEAD_BEEF_1234_5678;
        assert_eq!(global_root_count_for_owner(tag), 0);

        // Null pointers are ignored safely.
        unsafe {
            mink_rt_gc_register_global(ptr::null(), &SCALAR_PTR_DESC, tag);
            mink_rt_gc_register_global(0x1000 as *const u8, ptr::null(), tag);
        }
        assert_eq!(global_root_count_for_owner(tag), 0);

        // Allocate a GC heap cell with a recognizable sentinel payload.
        let scalar_desc = MinkTypeDesc {
            size: 8,
            align: 8,
            ptr_bitmap: 0,
            ext_bitmap_ptr: ptr::null(),
            ext_bitmap_words: 0,
        };
        enter_mutator();
        let heap_obj = mink_rt_alloc(8, 8, &scalar_desc);
        assert!(!heap_obj.is_null());
        unsafe { (heap_obj as *mut u64).write(0xCAFE_BABE_1122_3344) };

        // Place `heap_obj` at word index 70 (byte offset 560 > 512B!) inside a simulated global
        // buffer described by an extended-bitmap `MinkTypeDesc`.
        let mut glob_buf = vec![0usize; 80]; // 640 bytes
        glob_buf[70] = heap_obj as usize;
        let ext_words: [u64; 1] = [1u64 << (70 - 64)];
        let ext_desc = MinkTypeDesc {
            size: 80 * 8,
            align: 8,
            ptr_bitmap: 0,
            ext_bitmap_ptr: ext_words.as_ptr(),
            ext_bitmap_words: 1,
        };

        unsafe {
            mink_rt_gc_register_global(glob_buf.as_ptr() as *const u8, &ext_desc, tag);
            // Repeated registration of the same `(addr, owner_tag)` is idempotent.
            mink_rt_gc_register_global(glob_buf.as_ptr() as *const u8, &ext_desc, tag);
        }
        leave_mutator();
        assert_eq!(global_root_count_for_owner(tag), 1);

        // Repeated collections must trace word 70 via `ext_bitmap_ptr` and keep `heap_obj` alive!
        mink_rt_gc_collect();
        mink_rt_gc_collect();
        assert_eq!(
            unsafe { (heap_obj as *const u64).read() },
            0xCAFE_BABE_1122_3344
        );

        // Unregistering with owner_tag == 0 is a no-op and must not remove our tagged root.
        mink_rt_gc_unregister_globals(0);
        assert_eq!(global_root_count_for_owner(tag), 1);

        // Unregistering with our tag removes the root cleanly.
        mink_rt_gc_unregister_globals(tag);
        assert_eq!(global_root_count_for_owner(tag), 0);

        // Dropping `glob_buf` & `ext_desc` and collecting afterwards must not dereference them.
        drop(glob_buf);
        mink_rt_gc_collect();
    }

    #[test]
    fn thread_gc_local_drop_clears_root_top_and_releases_stw() {
        // 1. Direct verification: dropping `ThreadGcLocal` clears `state.root_top` to null,
        //    decrements `active_mutators`, and removes `state` from `MUTATORS`.
        let mut valid_frame = MinkGcFrame {
            prev: ptr::null_mut(),
            count: 0,
        };
        let state = Arc::new(MutatorState {
            root_top: AtomicPtr::new(&mut valid_frame as *mut MinkGcFrame),
        });
        // Enter active-mutator accounting while no STW is in progress BEFORE exposing `state`
        // in `MUTATORS`, matching the exact invariant of `with_tls_mutator` + `enter_mutator`.
        enter_mutator_counter();
        mutators_list()
            .lock()
            .expect("mutators lock poisoned")
            .push(Arc::clone(&state));
        let local = ThreadGcLocal {
            state: Arc::clone(&state),
            frame_depth: 1,
            frame_entered_depths: Vec::new(),
            mutator_scope_depth: 0,
            mutator_entered_depths: Vec::new(),
            active: true,
        };
        drop(local);
        assert!(
            state.root_top.load(Ordering::Acquire).is_null(),
            "Drop for ThreadGcLocal must clear root_top to null"
        );
        assert!(
            !mutators_list()
                .lock()
                .expect("mutators lock poisoned")
                .iter()
                .any(|m| Arc::ptr_eq(m, &state)),
            "Drop for ThreadGcLocal must remove state from MUTATORS"
        );

        // 2. Real OS-thread exit verification: a thread pushing a stack `MinkGcFrame` and
        //    exiting without popping must not stall STW or leave a dangling `root_top`.
        let handle = thread::spawn(|| {
            let mut frame = MinkGcFrame {
                prev: ptr::null_mut(),
                count: 0,
            };
            unsafe {
                mink_rt_gc_push_frame(&mut frame as *mut MinkGcFrame);
            }
            assert!(is_mutator_active());
            assert_eq!(current_root_state().0, &mut frame as *mut MinkGcFrame);
        });
        handle.join().expect("exiting mutator thread panicked");

        mink_rt_gc_collect();
        mink_rt_gc_collect();
    }

    #[test]
    fn mutator_guard_reentrant_frames_syscalls_and_gc_collect_interaction() {
        use std::sync::Barrier;

        assert!(!is_mutator_active());

        // Spurious leave at depth 0 must be a safe no-op.
        mink_rt_gc_leave_mutator();
        assert!(!is_mutator_active());

        // 1. Re-entrant MutatorGuard nesting + MinkGcFrame push/pop + restore_root_state.
        {
            let _outer = MutatorGuard::enter();
            assert!(is_mutator_active());

            {
                let _inner = MutatorGuard::enter();
                assert!(is_mutator_active());

                // Pushing and popping a GC frame inside an outer mutator scope must NOT drop
                // mutator registration when frame_depth returns to 0.
                let mut frame = MinkGcFrame {
                    prev: ptr::null_mut(),
                    count: 0,
                };
                unsafe {
                    mink_rt_gc_push_frame(&mut frame as *mut MinkGcFrame);
                }
                assert!(is_mutator_active());
                mink_rt_gc_pop_frame();
                assert!(
                    is_mutator_active(),
                    "pop_frame must preserve active mutator while mutator_scope_depth > 0"
                );

                // `restore_root_state(null, 0)` (panic unwind to zero-frame pad) must also
                // keep the outer mutator scope active.
                restore_root_state(ptr::null_mut(), 0);
                assert!(
                    is_mutator_active(),
                    "restore_root_state must preserve active mutator while mutator_scope_depth > 0"
                );

                // Direct `mink_rt_gc_collect()` inside MutatorGuard must leave/re-enter cleanly.
                mink_rt_gc_collect();
                assert!(is_mutator_active());

                // ActiveMutatorGuard when already active must be a zero-effect wrapper.
                {
                    let _active = ActiveMutatorGuard::enter();
                    assert!(is_mutator_active());
                }
                assert!(is_mutator_active());
            }
            // Inner dropped (depth 2 -> 1): outer still holds mutator active.
            assert!(is_mutator_active());

            // 2. SyscallGuard inside MutatorGuard must leave mutator during the syscall so
            //    a sibling thread's STW GC completes without deadlocking, then re-enter on drop.
            {
                let _sys = sched::SyscallGuard::enter();
                assert!(!is_mutator_active());

                let b = Arc::new(Barrier::new(2));
                let b_bg = Arc::clone(&b);
                let h = thread::spawn(move || {
                    b_bg.wait();
                    mink_rt_gc_collect();
                });
                b.wait();
                h.join().expect("sibling GC during SyscallGuard panicked");
            }
            assert!(
                is_mutator_active(),
                "exiting SyscallGuard inside MutatorGuard must restore active mutator state"
            );
        }
        // Outermost guard dropped (depth 1 -> 0): mutator must be inactive again.
        assert!(!is_mutator_active());

        // 3. ActiveMutatorGuard entered from non-mutator state enters and leaves cleanly.
        {
            let _active = ActiveMutatorGuard::enter();
            assert!(is_mutator_active());
        }
        assert!(!is_mutator_active());

        // 4. Raw C-ABI enter/leave pairs nest identically to MutatorGuard.
        mink_rt_gc_enter_mutator();
        mink_rt_gc_enter_mutator();
        assert!(is_mutator_active());
        mink_rt_gc_leave_mutator();
        assert!(is_mutator_active());
        mink_rt_gc_leave_mutator();
        assert!(!is_mutator_active());

        // 5. Thread exiting with a leaked MutatorGuard must clean up via ThreadGcLocal::drop.
        let leaked_thread = thread::spawn(|| {
            let guard = MutatorGuard::enter();
            assert!(is_mutator_active());
            std::mem::forget(guard);
        });
        leaked_thread.join().expect("leaked guard thread panicked");

        mink_rt_gc_collect();
        mink_rt_gc_collect();
    }

    fn assert_stw_gc_completes_while_blocked(
        label: &'static str,
        worker: impl FnOnce(std::sync::mpsc::SyncSender<()>, std::sync::mpsc::Receiver<()>)
        + Send
        + 'static,
    ) {
        use std::sync::mpsc;
        use std::time::Duration;

        let (ready_tx, ready_rx) = mpsc::sync_channel::<()>(1);
        let (release_tx, release_rx) = mpsc::sync_channel::<()>(1);
        let worker_h = thread::spawn(move || worker(ready_tx, release_rx));

        ready_rx
            .recv_timeout(Duration::from_secs(20))
            .unwrap_or_else(|e| panic!("{label}: worker did not signal ready: {e}"));

        let (gc_tx, gc_rx) = mpsc::sync_channel::<()>(1);
        let gc_h = thread::spawn(move || {
            mink_rt_gc_collect();
            let _ = gc_tx.send(());
        });
        let gc_res = gc_rx.recv_timeout(Duration::from_secs(20));

        // Always release the blocked worker and join both threads BEFORE asserting so any
        // regression fails fast without wedging sibling tests.
        let _ = release_tx.send(());
        let worker_res = worker_h.join();
        let gc_join_res = gc_h.join();

        assert!(
            gc_res.is_ok(),
            "{label}: STW GC deadlocked while worker was blocked inside syscall!"
        );
        worker_res.unwrap_or_else(|e| panic!("{label}: worker thread panicked: {e:?}"));
        gc_join_res.unwrap_or_else(|e| panic!("{label}: sibling STW GC thread panicked: {e:?}"));
    }

    #[test]
    fn syscall_reentrant_mutator_guard_and_frames_never_deadlock_stw_gc() {
        // A2-(i) + Case 3 + Case 3B: MutatorGuard -> enter_syscall -> nested MutatorGuard_1/2
        // + MinkGcFrame push/pop + restore_root_state -> drop inner guards -> STW GC completes.
        assert_stw_gc_completes_while_blocked(
            "A2-(i) nested MutatorGuard + frames inside enter_syscall",
            |ready_tx, release_rx| {
                let outer = MutatorGuard::enter();
                assert!(is_mutator_active());
                mink_rt_gc_enter_syscall();
                assert!(!is_mutator_active());

                {
                    let inner1 = MutatorGuard::enter();
                    assert!(is_mutator_active());
                    {
                        let inner2 = MutatorGuard::enter();
                        assert!(is_mutator_active());

                        let mut f = MinkGcFrame {
                            prev: ptr::null_mut(),
                            count: 0,
                        };
                        unsafe {
                            mink_rt_gc_push_frame(&mut f as *mut MinkGcFrame);
                        }
                        assert!(is_mutator_active());
                        mink_rt_gc_pop_frame();
                        assert!(
                            is_mutator_active(),
                            "pop_frame inside nested MutatorGuard must stay active"
                        );
                        restore_root_state(ptr::null_mut(), 0);
                        assert!(
                            is_mutator_active(),
                            "restore_root_state inside nested MutatorGuard must stay active"
                        );

                        drop(inner2);
                        assert!(
                            is_mutator_active(),
                            "dropping inner2 must keep inner1 active"
                        );
                    }
                    drop(inner1);
                }
                assert!(
                    !is_mutator_active(),
                    "dropping inner1 inside enter_syscall must restore inactive state"
                );

                let _ = ready_tx.send(());
                let _ = release_rx.recv();

                mink_rt_gc_leave_syscall();
                assert!(is_mutator_active());
                drop(outer);
                assert!(!is_mutator_active());
            },
        );

        // Case 6a: Direct nested push_frame/pop_frame inside enter_syscall under outer MutatorGuard.
        assert_stw_gc_completes_while_blocked(
            "Case 6a direct push_frame/pop_frame inside enter_syscall under MutatorGuard",
            |ready_tx, release_rx| {
                let outer = MutatorGuard::enter();
                mink_rt_gc_enter_syscall();
                assert!(!is_mutator_active());

                let mut f1 = MinkGcFrame {
                    prev: ptr::null_mut(),
                    count: 0,
                };
                let mut f2 = MinkGcFrame {
                    prev: ptr::null_mut(),
                    count: 0,
                };
                unsafe {
                    mink_rt_gc_push_frame(&mut f1 as *mut MinkGcFrame);
                    assert!(is_mutator_active());
                    mink_rt_gc_push_frame(&mut f2 as *mut MinkGcFrame);
                    assert!(is_mutator_active());
                }
                mink_rt_gc_pop_frame();
                assert!(is_mutator_active(), "f1 must remain active after f2 pops");
                mink_rt_gc_pop_frame();
                assert!(
                    !is_mutator_active(),
                    "popping f1 inside syscall must restore inactive state"
                );

                let _ = ready_tx.send(());
                let _ = release_rx.recv();

                mink_rt_gc_leave_syscall();
                assert!(is_mutator_active());
                drop(outer);
                assert!(!is_mutator_active());
            },
        );

        // Case 6b: Direct push_frame/pop_frame inside enter_syscall under outer MinkGcFrame (depth=1).
        assert_stw_gc_completes_while_blocked(
            "Case 6b direct push_frame/pop_frame inside enter_syscall under outer MinkGcFrame",
            |ready_tx, release_rx| {
                let mut f1 = MinkGcFrame {
                    prev: ptr::null_mut(),
                    count: 0,
                };
                unsafe {
                    mink_rt_gc_push_frame(&mut f1 as *mut MinkGcFrame);
                }
                assert!(is_mutator_active());
                mink_rt_gc_enter_syscall();
                assert!(!is_mutator_active());

                let mut f2 = MinkGcFrame {
                    prev: ptr::null_mut(),
                    count: 0,
                };
                unsafe {
                    mink_rt_gc_push_frame(&mut f2 as *mut MinkGcFrame);
                }
                assert!(
                    is_mutator_active(),
                    "push_frame at depth 1->2 from inactive syscall must activate mutator"
                );
                mink_rt_gc_pop_frame();
                assert!(
                    !is_mutator_active(),
                    "pop_frame at depth 2->1 inside syscall must restore inactive state"
                );

                let _ = ready_tx.send(());
                let _ = release_rx.recv();

                mink_rt_gc_leave_syscall();
                assert!(is_mutator_active());
                mink_rt_gc_pop_frame();
                assert!(!is_mutator_active());
            },
        );

        // Case 6c: Direct push_frame + restore_root_state inside enter_syscall under outer MinkGcFrame.
        assert_stw_gc_completes_while_blocked(
            "Case 6c push_frame + restore_root_state inside enter_syscall under outer MinkGcFrame",
            |ready_tx, release_rx| {
                let mut f1 = MinkGcFrame {
                    prev: ptr::null_mut(),
                    count: 0,
                };
                unsafe {
                    mink_rt_gc_push_frame(&mut f1 as *mut MinkGcFrame);
                }
                let (saved_top, saved_depth) = current_root_state();
                assert_eq!(saved_depth, 1);

                mink_rt_gc_enter_syscall();
                assert!(!is_mutator_active());

                let mut f2 = MinkGcFrame {
                    prev: ptr::null_mut(),
                    count: 0,
                };
                unsafe {
                    mink_rt_gc_push_frame(&mut f2 as *mut MinkGcFrame);
                }
                assert!(is_mutator_active());
                restore_root_state(saved_top, saved_depth);
                assert!(
                    !is_mutator_active(),
                    "restore_root_state unwinding frame pushed inside syscall must restore inactive"
                );

                let _ = ready_tx.send(());
                let _ = release_rx.recv();

                mink_rt_gc_leave_syscall();
                assert!(is_mutator_active());
                mink_rt_gc_pop_frame();
                assert!(!is_mutator_active());
            },
        );

        // Case 2B (non-LIFO outside syscall), Case 8 (non-LIFO exit_syscall before inner drop),
        // and Case 9 (inactive thread enter_syscall -> MutatorGuard -> exit_syscall).
        thread::spawn(|| {
            // Case 2B: push_frame -> MutatorGuard -> pop_frame -> MutatorGuard::drop.
            let mut f = MinkGcFrame {
                prev: ptr::null_mut(),
                count: 0,
            };
            unsafe {
                mink_rt_gc_push_frame(&mut f as *mut MinkGcFrame);
            }
            let g = MutatorGuard::enter();
            mink_rt_gc_pop_frame();
            assert!(is_mutator_active());
            drop(g);
            assert!(!is_mutator_active());

            // Case 8: MutatorGuard_1 -> enter_syscall -> MutatorGuard_2 -> exit_syscall -> drop 2 -> drop 1.
            let g1 = MutatorGuard::enter();
            mink_rt_gc_enter_syscall();
            assert!(!is_mutator_active());
            let g2 = MutatorGuard::enter();
            assert!(is_mutator_active());
            mink_rt_gc_leave_syscall();
            assert!(is_mutator_active());
            drop(g2);
            assert!(
                is_mutator_active(),
                "Case 8: dropping g2 after exit_syscall must keep g1 active"
            );
            drop(g1);
            assert!(!is_mutator_active());

            // Case 9: inactive enter_syscall -> MutatorGuard -> drop -> exit_syscall.
            assert!(!is_mutator_active());
            mink_rt_gc_enter_syscall();
            assert!(!is_mutator_active());
            {
                let _m = MutatorGuard::enter();
                assert!(is_mutator_active());
            }
            assert!(!is_mutator_active());
            mink_rt_gc_leave_syscall();
            assert!(!is_mutator_active());
        })
        .join()
        .expect("Cases 2B/8/9 thread panicked");
    }

    #[test]
    fn syscall_active_mutator_guard_ffi_helpers_never_deadlock_stw_gc() {
        use std::sync::mpsc;
        use std::time::Duration;

        struct GlobalRootCleanup(u64);
        impl Drop for GlobalRootCleanup {
            fn drop(&mut self) {
                mink_rt_gc_unregister_globals(self.0);
            }
        }

        struct TempFileCleanup(std::path::PathBuf);
        impl Drop for TempFileCleanup {
            fn drop(&mut self) {
                let _ = std::fs::remove_file(&self.0);
            }
        }

        struct UnpinCleanup(usize);
        impl Drop for UnpinCleanup {
            fn drop(&mut self) {
                unpin_external_root(self.0);
            }
        }

        // A2-(ii): MutatorGuard -> enter_syscall -> mink_rt_str_concat (ActiveMutatorGuard)
        // with frame_depth == 0.
        assert_stw_gc_completes_while_blocked(
            "A2-(ii) MutatorGuard -> enter_syscall -> mink_rt_str_concat",
            |ready_tx, release_rx| {
                let tag: u64 = 0x4743_5445_5354_0002;
                let mut out = Box::new(crate::string::MinkString {
                    ptr: ptr::null(),
                    len: 0,
                });
                let outer = MutatorGuard::enter();
                unsafe {
                    mink_rt_gc_register_global(
                        (&mut *out) as *mut crate::string::MinkString as *const u8,
                        &SCALAR_PTR_DESC,
                        tag,
                    );
                }
                let _unreg = GlobalRootCleanup(tag);

                mink_rt_gc_enter_syscall();
                assert!(!is_mutator_active());

                let a = crate::string::MinkString {
                    ptr: b"hello-".as_ptr(),
                    len: 6,
                };
                let b = crate::string::MinkString {
                    ptr: b"world".as_ptr(),
                    len: 5,
                };
                unsafe {
                    crate::string::mink_rt_str_concat(&a, &b, &mut *out);
                }
                assert!(
                    !is_mutator_active(),
                    "A2-(ii): mink_rt_str_concat leaked active mutator inside syscall"
                );

                let _ = ready_tx.send(());
                let _ = release_rx.recv();

                mink_rt_gc_leave_syscall();
                assert!(is_mutator_active());
                let got = unsafe { out.as_bytes() };
                assert_eq!(got, b"hello-world");

                drop(_unreg);
                drop(outer);
                assert!(!is_mutator_active());
            },
        );

        // A2-(iii) + Case 4: Outer MinkGcFrame (rooting a live heap cell + out string) ->
        // enter_syscall -> mink_rt_str_concat + inner MutatorGuard + push/pop -> STW GC.
        assert_stw_gc_completes_while_blocked(
            "A2-(iii) + Case 4 MinkGcFrame -> enter_syscall -> str_concat + inner MutatorGuard",
            |ready_tx, release_rx| {
                #[repr(C)]
                struct TwoSlotFrame {
                    header: MinkGcFrame,
                    slots: [MinkGcRootSlot; 2],
                }

                let scalar_desc = MinkTypeDesc {
                    size: 8,
                    align: 8,
                    ptr_bitmap: 0,
                    ext_bitmap_ptr: ptr::null(),
                    ext_bitmap_words: 0,
                };
                let mut cell_ptr: *mut u8 = ptr::null_mut();
                let mut out = crate::string::MinkString {
                    ptr: ptr::null(),
                    len: 0,
                };
                let mut frame = TwoSlotFrame {
                    header: MinkGcFrame {
                        prev: ptr::null_mut(),
                        count: 2,
                    },
                    slots: [
                        MinkGcRootSlot {
                            addr: &mut cell_ptr as *mut *mut u8 as *mut u8,
                            desc: &SCALAR_PTR_DESC,
                        },
                        MinkGcRootSlot {
                            addr: &mut out as *mut crate::string::MinkString as *mut u8,
                            desc: &SCALAR_PTR_DESC,
                        },
                    ],
                };
                unsafe {
                    mink_rt_gc_push_frame(&mut frame.header as *mut MinkGcFrame);
                }
                assert!(is_mutator_active());
                cell_ptr = mink_rt_alloc(8, 8, &scalar_desc);
                assert!(!cell_ptr.is_null());
                unsafe { (cell_ptr as *mut u64).write(0x5A5A_1234_ABCD_EF01) };

                mink_rt_gc_enter_syscall();
                assert!(!is_mutator_active());

                let a = crate::string::MinkString {
                    ptr: b"case-".as_ptr(),
                    len: 5,
                };
                let b = crate::string::MinkString {
                    ptr: b"four".as_ptr(),
                    len: 4,
                };
                unsafe {
                    crate::string::mink_rt_str_concat(&a, &b, &mut out);
                }
                assert!(!is_mutator_active());

                {
                    let _inner = MutatorGuard::enter();
                    assert!(is_mutator_active());
                    let mut f_inner = MinkGcFrame {
                        prev: ptr::null_mut(),
                        count: 0,
                    };
                    unsafe {
                        mink_rt_gc_push_frame(&mut f_inner as *mut MinkGcFrame);
                    }
                    mink_rt_gc_pop_frame();
                    assert!(is_mutator_active());
                }
                assert!(!is_mutator_active());

                let _ = ready_tx.send(());
                let _ = release_rx.recv();

                mink_rt_gc_leave_syscall();
                assert!(is_mutator_active());
                assert_eq!(
                    unsafe { (cell_ptr as *const u64).read() },
                    0x5A5A_1234_ABCD_EF01,
                    "outer MinkGcFrame root must survive STW GC during syscall"
                );
                assert_eq!(unsafe { out.as_bytes() }, b"case-four");

                mink_rt_gc_pop_frame();
                assert!(!is_mutator_active());
            },
        );

        // A2-(vi) Part 1: MutatorGuard -> enter_syscall -> mink_rt_os_read_file (nested
        // ActiveMutatorGuard + SyscallGuard) -> block inside outer syscall -> STW GC.
        {
            let tmp = std::env::temp_dir().join(format!(
                "mink_rt_gc_a2_vi_{}_{:?}.txt",
                std::process::id(),
                thread::current().id()
            ));
            std::fs::write(&tmp, "a2-vi-nested-read-ok").expect("write A2-(vi) temp file");
            let _cleanup = TempFileCleanup(tmp.clone());
            let tmp_str = tmp.to_string_lossy().into_owned();

            assert_stw_gc_completes_while_blocked(
                "A2-(vi) Part 1 MutatorGuard -> enter_syscall -> mink_rt_os_read_file",
                move |ready_tx, release_rx| {
                    let tag: u64 = 0x4743_5445_5354_0006;
                    let mut out = Box::new(crate::string::MinkString {
                        ptr: ptr::null(),
                        len: 0,
                    });
                    let outer = MutatorGuard::enter();
                    unsafe {
                        mink_rt_gc_register_global(
                            (&mut *out) as *mut crate::string::MinkString as *const u8,
                            &SCALAR_PTR_DESC,
                            tag,
                        );
                    }
                    let _unreg = GlobalRootCleanup(tag);

                    mink_rt_gc_enter_syscall();
                    assert!(!is_mutator_active());

                    let path_ms = crate::string::MinkString {
                        ptr: tmp_str.as_ptr(),
                        len: tmp_str.len() as i64,
                    };
                    let rc = unsafe { crate::std_rt::mink_rt_os_read_file(&path_ms, &mut *out) };
                    assert_eq!(rc, 1);
                    assert!(
                        !is_mutator_active(),
                        "A2-(vi): mink_rt_os_read_file leaked active mutator inside outer syscall"
                    );

                    let _ = ready_tx.send(());
                    let _ = release_rx.recv();

                    mink_rt_gc_leave_syscall();
                    assert!(is_mutator_active());
                    assert_eq!(unsafe { out.as_bytes() }, b"a2-vi-nested-read-ok");

                    drop(_unreg);
                    drop(outer);
                    assert!(!is_mutator_active());
                },
            );
        }

        // A2-(vi) Part 2: Explicit blocking proof during nested Phase B (SyscallGuard inside
        // ActiveMutatorGuard inside outer enter_syscall) AND during outer syscall after drop.
        {
            let (phase_b_tx, phase_b_rx) = mpsc::sync_channel::<()>(1);
            let (rel_b_tx, rel_b_rx) = mpsc::sync_channel::<()>(1);
            let (outer_tx, outer_rx) = mpsc::sync_channel::<()>(1);
            let (rel_outer_tx, rel_outer_rx) = mpsc::sync_channel::<()>(1);

            let h = thread::spawn(move || {
                let outer = MutatorGuard::enter();
                mink_rt_gc_enter_syscall();
                assert!(!is_mutator_active());
                {
                    let _active = ActiveMutatorGuard::enter();
                    assert!(is_mutator_active());
                    {
                        let _nested_sys = sched::SyscallGuard::enter();
                        assert!(!is_mutator_active());
                        let _ = phase_b_tx.send(());
                        let _ = rel_b_rx.recv();
                    }
                    assert!(
                        is_mutator_active(),
                        "Phase C after nested SyscallGuard must be active"
                    );
                }
                assert!(
                    !is_mutator_active(),
                    "outer syscall after ActiveMutatorGuard drop must be inactive"
                );
                let _ = outer_tx.send(());
                let _ = rel_outer_rx.recv();

                mink_rt_gc_leave_syscall();
                assert!(is_mutator_active());
                drop(outer);
                assert!(!is_mutator_active());
            });

            phase_b_rx
                .recv_timeout(Duration::from_secs(20))
                .expect("A2-(vi) Part 2 did not reach nested Phase B");
            let (gc1_tx, gc1_rx) = mpsc::sync_channel::<()>(1);
            let gc1 = thread::spawn(move || {
                mink_rt_gc_collect();
                let _ = gc1_tx.send(());
            });
            let gc1_res = gc1_rx.recv_timeout(Duration::from_secs(20));
            let _ = rel_b_tx.send(());

            let outer_ready = outer_rx.recv_timeout(Duration::from_secs(20));
            let (gc2_tx, gc2_rx) = mpsc::sync_channel::<()>(1);
            let gc2 = thread::spawn(move || {
                mink_rt_gc_collect();
                let _ = gc2_tx.send(());
            });
            let gc2_res = gc2_rx.recv_timeout(Duration::from_secs(20));
            let _ = rel_outer_tx.send(());

            let worker_res = h.join();
            let gc1_join = gc1.join();
            let gc2_join = gc2.join();

            assert!(
                gc1_res.is_ok(),
                "A2-(vi) Part 2: STW GC deadlocked during nested Phase B SyscallGuard"
            );
            assert!(
                outer_ready.is_ok(),
                "A2-(vi) Part 2: worker did not reach outer syscall block"
            );
            assert!(
                gc2_res.is_ok(),
                "A2-(vi) Part 2: STW GC deadlocked during outer syscall after ActiveMutatorGuard drop"
            );
            worker_res.expect("A2-(vi) Part 2 worker panicked");
            gc1_join.expect("gc1 thread panicked");
            gc2_join.expect("gc2 thread panicked");
        }

        // Case 7: `wait_os_thread` inside `MutatorGuard -> enter_syscall -> mink_rt_chan_recv`.
        {
            let ch = {
                let _m = MutatorGuard::enter();
                let p = crate::chan::mink_rt_chan_new(std::mem::size_of::<i64>() as i64, 0, 0);
                pin_external_root(p as usize);
                p
            };
            let _unpin = UnpinCleanup(ch as usize);
            let ch_addr = ch as usize;

            let (entering_tx, entering_rx) = mpsc::sync_channel::<()>(1);
            let (after_tx, after_rx) = mpsc::sync_channel::<()>(1);
            let (release_tx, release_rx) = mpsc::sync_channel::<()>(1);

            let h = thread::spawn(move || {
                let outer = MutatorGuard::enter();
                mink_rt_gc_enter_syscall();
                assert!(!is_mutator_active());
                let _ = entering_tx.send(());

                let mut got: i64 = 0;
                let ok = unsafe {
                    crate::chan::mink_rt_chan_recv(
                        ch_addr as *mut u8,
                        &mut got as *mut i64 as *mut u8,
                    )
                };
                assert_eq!(ok, 1);
                assert_eq!(got, 42);
                assert!(
                    !is_mutator_active(),
                    "Case 7: mink_rt_chan_recv leaked active mutator inside syscall"
                );

                let _ = after_tx.send(());
                let _ = release_rx.recv();

                mink_rt_gc_leave_syscall();
                assert!(is_mutator_active());
                drop(outer);
                assert!(!is_mutator_active());
            });

            entering_rx
                .recv_timeout(Duration::from_secs(20))
                .expect("Case 7 worker failed to enter syscall");
            thread::sleep(Duration::from_millis(15));

            let (gc1_tx, gc1_rx) = mpsc::sync_channel::<()>(1);
            let gc1 = thread::spawn(move || {
                mink_rt_gc_collect();
                let _ = gc1_tx.send(());
            });
            let gc1_res = gc1_rx.recv_timeout(Duration::from_secs(20));

            let send_val: i64 = 42;
            unsafe {
                crate::chan::mink_rt_chan_send(ch, &send_val as *const i64 as *const u8);
            }

            let after_ready = after_rx.recv_timeout(Duration::from_secs(20));
            let (gc2_tx, gc2_rx) = mpsc::sync_channel::<()>(1);
            let gc2 = thread::spawn(move || {
                mink_rt_gc_collect();
                let _ = gc2_tx.send(());
            });
            let gc2_res = gc2_rx.recv_timeout(Duration::from_secs(20));
            let _ = release_tx.send(());

            let worker_res = h.join();
            let gc1_join = gc1.join();
            let gc2_join = gc2.join();

            assert!(
                gc1_res.is_ok(),
                "Case 7: STW GC deadlocked while OS thread blocked in wait_os_thread inside syscall"
            );
            assert!(
                after_ready.is_ok(),
                "Case 7: worker did not complete chan_recv"
            );
            assert!(
                gc2_res.is_ok(),
                "Case 7: STW GC deadlocked in outer syscall after chan_recv returned"
            );
            worker_res.expect("Case 7 worker panicked");
            gc1_join.expect("Case 7 gc1 panicked");
            gc2_join.expect("Case 7 gc2 panicked");
        }
    }

    #[test]
    fn goroutine_syscall_active_mutator_and_mutator_guard_never_deadlock_stw_gc() {
        use std::sync::mpsc;
        use std::time::Duration;

        struct UnpinCleanup(usize);
        impl Drop for UnpinCleanup {
            fn drop(&mut self) {
                unpin_external_root(self.0);
            }
        }

        // A2-(iv) + Case 5 + Case 6 on Goroutine:
        // Goroutine -> enter_syscall -> mink_rt_chan_close + inner MutatorGuard + direct push/pop -> STW GC.
        {
            let ch = {
                let _m = MutatorGuard::enter();
                let p = crate::chan::mink_rt_chan_new(std::mem::size_of::<i64>() as i64, 0, 0);
                pin_external_root(p as usize);
                p
            };
            let _unpin = UnpinCleanup(ch as usize);

            struct Arg {
                ch: usize,
                ready_tx: mpsc::SyncSender<()>,
                release_rx: mpsc::Receiver<()>,
                done_tx: mpsc::SyncSender<Result<(), String>>,
            }

            extern "C" fn a2_iv_thunk(raw: *mut u8) {
                let arg = unsafe { Box::from_raw(raw as *mut Arg) };
                let mut res: Result<(), String> = Ok(());
                if !(sched::is_on_goroutine() && is_mutator_active()) {
                    res = Err("goroutine did not start as active mutator".to_owned());
                }

                mink_rt_gc_enter_syscall();
                if res.is_ok() && is_mutator_active() {
                    res = Err("goroutine still active after enter_syscall".to_owned());
                }

                // A2-(iv): ActiveMutatorGuard inside goroutine syscall via mink_rt_chan_close.
                unsafe {
                    crate::chan::mink_rt_chan_close(arg.ch as *mut u8);
                }
                if res.is_ok() && is_mutator_active() {
                    res = Err("mink_rt_chan_close leaked active mutator on goroutine".to_owned());
                }

                // Case 5: Inner MutatorGuard + frame push/pop inside goroutine syscall.
                {
                    let _inner = MutatorGuard::enter();
                    if res.is_ok() && !is_mutator_active() {
                        res = Err("inner MutatorGuard failed to activate on goroutine".to_owned());
                    }
                    let mut f = MinkGcFrame {
                        prev: ptr::null_mut(),
                        count: 0,
                    };
                    unsafe {
                        mink_rt_gc_push_frame(&mut f as *mut MinkGcFrame);
                    }
                    mink_rt_gc_pop_frame();
                    if res.is_ok() && !is_mutator_active() {
                        res = Err("pop_frame inside inner MutatorGuard dropped active".to_owned());
                    }
                }
                if res.is_ok() && is_mutator_active() {
                    res = Err("inner MutatorGuard::drop leaked active on goroutine".to_owned());
                }

                // Case 6 on goroutine: Direct push_frame/pop_frame inside syscall.
                let mut f_direct = MinkGcFrame {
                    prev: ptr::null_mut(),
                    count: 0,
                };
                unsafe {
                    mink_rt_gc_push_frame(&mut f_direct as *mut MinkGcFrame);
                }
                if res.is_ok() && !is_mutator_active() {
                    res = Err("direct push_frame inside goroutine syscall failed".to_owned());
                }
                mink_rt_gc_pop_frame();
                if res.is_ok() && is_mutator_active() {
                    res = Err("direct pop_frame inside goroutine syscall leaked active".to_owned());
                }

                let _ = arg.ready_tx.send(());
                let _ = arg.release_rx.recv();

                mink_rt_gc_leave_syscall();
                if res.is_ok() && !is_mutator_active() {
                    res = Err("goroutine not active after leave_syscall".to_owned());
                }
                let _ = arg.done_tx.send(res);
            }

            let (ready_tx, ready_rx) = mpsc::sync_channel::<()>(1);
            let (release_tx, release_rx) = mpsc::sync_channel::<()>(1);
            let (done_tx, done_rx) = mpsc::sync_channel::<Result<(), String>>(1);

            sched::mink_rt_go_spawn(
                a2_iv_thunk,
                Box::into_raw(Box::new(Arg {
                    ch: ch as usize,
                    ready_tx,
                    release_rx,
                    done_tx,
                })) as *mut u8,
            );

            ready_rx
                .recv_timeout(Duration::from_secs(20))
                .expect("A2-(iv) goroutine did not reach syscall block");

            let (gc_tx, gc_rx) = mpsc::sync_channel::<()>(1);
            let gc_h = thread::spawn(move || {
                mink_rt_gc_collect();
                let _ = gc_tx.send(());
            });
            let gc_res = gc_rx.recv_timeout(Duration::from_secs(20));

            let _ = release_tx.send(());
            let g_res = done_rx.recv_timeout(Duration::from_secs(20));
            let gc_join = gc_h.join();

            assert!(
                gc_res.is_ok(),
                "A2-(iv): STW GC deadlocked while goroutine blocked in syscall after chan_close"
            );
            gc_join.expect("A2-(iv) GC thread panicked");
            assert_eq!(g_res.expect("A2-(iv) goroutine did not finish"), Ok(()));
        }

        // A2-(v) on Goroutine: Goroutine -> enter_syscall -> mink_rt_os_args -> STW GC.
        // Intentionally does NOT mutate `PROGRAM_ARGS` or assert `out.len > 0` so parallel
        // `std_rt::tests` never race on process-global `PROGRAM_ARGS`.
        {
            struct Arg {
                ready_tx: mpsc::SyncSender<()>,
                release_rx: mpsc::Receiver<()>,
                done_tx: mpsc::SyncSender<Result<(), String>>,
            }

            extern "C" fn a2_v_thunk(raw: *mut u8) {
                let arg = unsafe { Box::from_raw(raw as *mut Arg) };
                let mut res: Result<(), String> = Ok(());

                mink_rt_gc_enter_syscall();
                if is_mutator_active() {
                    res = Err("A2-(v): goroutine still active after enter_syscall".to_owned());
                }

                let mut out = crate::slice::MinkSlice {
                    ptr: ptr::null_mut(),
                    len: 0,
                    cap: 0,
                };
                unsafe {
                    crate::std_rt::mink_rt_os_args(&mut out);
                }
                if res.is_ok() && is_mutator_active() {
                    res = Err(
                        "A2-(v): mink_rt_os_args leaked active mutator on goroutine".to_owned()
                    );
                }

                let _ = arg.ready_tx.send(());
                let _ = arg.release_rx.recv();

                mink_rt_gc_leave_syscall();
                if res.is_ok() && !is_mutator_active() {
                    res = Err("A2-(v): goroutine not active after leave_syscall".to_owned());
                }
                let _ = arg.done_tx.send(res);
            }

            let (ready_tx, ready_rx) = mpsc::sync_channel::<()>(1);
            let (release_tx, release_rx) = mpsc::sync_channel::<()>(1);
            let (done_tx, done_rx) = mpsc::sync_channel::<Result<(), String>>(1);

            sched::mink_rt_go_spawn(
                a2_v_thunk,
                Box::into_raw(Box::new(Arg {
                    ready_tx,
                    release_rx,
                    done_tx,
                })) as *mut u8,
            );

            ready_rx
                .recv_timeout(Duration::from_secs(20))
                .expect("A2-(v) goroutine did not reach syscall block");

            let (gc_tx, gc_rx) = mpsc::sync_channel::<()>(1);
            let gc_h = thread::spawn(move || {
                mink_rt_gc_collect();
                let _ = gc_tx.send(());
            });
            let gc_res = gc_rx.recv_timeout(Duration::from_secs(20));

            let _ = release_tx.send(());
            let g_res = done_rx.recv_timeout(Duration::from_secs(20));
            let gc_join = gc_h.join();

            assert!(
                gc_res.is_ok(),
                "A2-(v): STW GC deadlocked while goroutine blocked in syscall after mink_rt_os_args"
            );
            gc_join.expect("A2-(v) GC thread panicked");
            assert_eq!(g_res.expect("A2-(v) goroutine did not finish"), Ok(()));
        }
    }
}
