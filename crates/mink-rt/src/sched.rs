//! M:N (`G` / `M` / `P`) work-stealing goroutine scheduler for the Mink runtime.
//!
//! - **`G` (`Goroutine`)**: lightweight user-space stackful green thread (128 KiB aligned stack)
//!   with its own SysV AMD64 [`CpuContext`] and saved precise [`MinkGcFrame`] root chain.
//! - **`P` (`Processor`)**: logical processor owning a local FIFO/LIFO run queue (`VecDeque`)
//!   with randomized work stealing from sibling `P`s and global queue fairness (every 61 ticks).
//! - **`M` (`Machine`)**: fixed pool of OS worker threads executing `G`s on `P`s. Blocking a `G`
//!   on a channel or `select` parks `G` off-stack via a race-free `mcall` handoff and immediately
//!   schedules another runnable `G` on `M` without blocking the OS thread.

use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::arch::global_asm;
use std::cell::RefCell;
use std::collections::VecDeque;
use std::ptr;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, OnceLock};
use std::thread;

use crate::gc::{self, MinkGcFrame};
use crate::panic::{self, PanicState};

/// 128 KiB stack per goroutine — comfortably supports deep Mink recursion + Rust runtime calls.
const GOROUTINE_STACK_BYTES: usize = 128 * 1024;

/// SysV AMD64 callee-saved register state saved/restored across user-space context switches.
#[repr(C)]
#[derive(Default)]
struct CpuContext {
    rsp: u64,
    rbx: u64,
    rbp: u64,
    r12: u64,
    r13: u64,
    r14: u64,
    r15: u64,
}

#[cfg(target_arch = "x86_64")]
global_asm!(
    ".global mink_switch_context",
    ".type mink_switch_context, @function",
    "mink_switch_context:",
    "mov [rdi + 0],  rsp",
    "mov [rdi + 8],  rbx",
    "mov [rdi + 16], rbp",
    "mov [rdi + 24], r12",
    "mov [rdi + 32], r13",
    "mov [rdi + 40], r14",
    "mov [rdi + 48], r15",
    "mov rsp, [rsi + 0]",
    "mov rbx, [rsi + 8]",
    "mov rbp, [rsi + 16]",
    "mov r12, [rsi + 24]",
    "mov r13, [rsi + 32]",
    "mov r14, [rsi + 40]",
    "mov r15, [rsi + 48]",
    "ret",
);

unsafe extern "C" {
    fn mink_switch_context(from: *mut CpuContext, to: *const CpuContext);
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GStatus {
    Runnable,
    Running,
    Parked,
    Dead,
}

/// A heap-allocated 16-byte-aligned goroutine stack.
struct GStack {
    base: *mut u8,
    layout: Layout,
}

unsafe impl Send for GStack {}

impl GStack {
    fn new() -> Self {
        let layout =
            Layout::from_size_align(GOROUTINE_STACK_BYTES, 16).expect("valid stack layout");
        // SAFETY: Non-zero size and power-of-two alignment.
        let base = unsafe { alloc_zeroed(layout) };
        assert!(
            !base.is_null(),
            "mink runtime failed to allocate goroutine stack"
        );
        Self { base, layout }
    }

    fn top_aligned(&self) -> usize {
        ((self.base as usize) + GOROUTINE_STACK_BYTES) & !15usize
    }
}

impl Drop for GStack {
    fn drop(&mut self) {
        // SAFETY: `self.base` was allocated with `self.layout`.
        unsafe { dealloc(self.base, self.layout) };
    }
}

/// A lightweight Mink goroutine (`G`).
pub(crate) struct Goroutine {
    #[allow(dead_code)]
    id: u64,
    ctx: CpuContext,
    _stack: GStack,
    entry: extern "C" fn(*mut u8),
    /// GC-heap-allocated argument pack struct (kept rooted for the lifetime of this `G`).
    arg_ptr: *mut u8,
    /// Saved precise GC root frame head whenever this `G` is NOT currently executing on an `M`.
    gc_root_top: *mut MinkGcFrame,
    /// Saved per-goroutine panic/recover state whenever this `G` is NOT executing on an `M`.
    panic_state: PanicState,
    status: GStatus,
}

// SAFETY: A `Goroutine` is owned by at most one `M` or waitlist at a time; handoffs happen
// off-stack via `YieldAction` after `mink_switch_context` completes.
unsafe impl Send for Goroutine {}

/// Wrapper around `*mut Goroutine` for storage in scheduler queues.
#[derive(Clone, Copy)]
struct GPtr(*mut Goroutine);

unsafe impl Send for GPtr {}

/// Action executed on `M`'s OS stack immediately after a `G` yields off its own stack.
type ParkCallback = Box<dyn FnOnce(*mut Goroutine) + Send>;

enum YieldAction {
    None,
    Requeue,
    Park(ParkCallback),
    Finish,
}

struct MachineTls {
    p_index: usize,
    m_ctx: CpuContext,
    current_g: *mut Goroutine,
    yield_action: YieldAction,
    rng_state: u64,
}

thread_local! {
    static TLS_MACHINE: RefCell<Option<MachineTls>> = const { RefCell::new(None) };
}

/// Logical processor (`P`) with its own local run queue for cache-local scheduling and work stealing.
struct Processor {
    runq: Mutex<VecDeque<GPtr>>,
}

struct WakeState {
    spawned: usize,
    idle: usize,
    peak: usize,
    signals: u64,
}

/// Global scheduler state coordinating all `P`s, the global overflow run queue, and dynamically
/// scaled worker `M`s that park indefinitely when idle.
struct Scheduler {
    processors: Vec<Processor>,
    global_runq: Mutex<VecDeque<GPtr>>,
    wake_state: Mutex<WakeState>,
    wake_cv: Condvar,
    signal_seq: AtomicU64,
    max_workers: usize,
}

/// Snapshot of M:N scheduler metrics for diagnostics and runtime tests.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SchedStats {
    pub worker_threads: usize,
    pub max_workers: usize,
    pub peak_workers: usize,
    pub parked_workers: usize,
    pub total_spawned: u64,
    pub total_completed: u64,
    pub total_steals: u64,
}

static NEXT_G_ID: AtomicU64 = AtomicU64::new(1);
static TOTAL_SPAWNED: AtomicU64 = AtomicU64::new(0);
static TOTAL_COMPLETED: AtomicU64 = AtomicU64::new(0);
static TOTAL_STEALS: AtomicU64 = AtomicU64::new(0);
static WORKER_COUNT: AtomicUsize = AtomicUsize::new(0);
static MAX_WORKERS: AtomicUsize = AtomicUsize::new(0);
static PEAK_WORKERS: AtomicUsize = AtomicUsize::new(0);
static PARKED_WORKERS: AtomicUsize = AtomicUsize::new(0);

static SCHEDULER: OnceLock<Scheduler> = OnceLock::new();
static ALL_GOROUTINES: OnceLock<Mutex<Vec<GPtr>>> = OnceLock::new();

fn all_goroutines() -> &'static Mutex<Vec<GPtr>> {
    ALL_GOROUTINES.get_or_init(|| Mutex::new(Vec::new()))
}

/// Returns a snapshot of M:N scheduler counters.
pub fn sched_stats() -> SchedStats {
    SchedStats {
        worker_threads: WORKER_COUNT.load(Ordering::Relaxed),
        max_workers: MAX_WORKERS.load(Ordering::Relaxed),
        peak_workers: PEAK_WORKERS.load(Ordering::Relaxed),
        parked_workers: PARKED_WORKERS.load(Ordering::Relaxed),
        total_spawned: TOTAL_SPAWNED.load(Ordering::Relaxed),
        total_completed: TOTAL_COMPLETED.load(Ordering::Relaxed),
        total_steals: TOTAL_STEALS.load(Ordering::Relaxed),
    }
}

/// Initializes the M:N scheduler's `P` slots lazily without eagerly spawning OS worker threads.
/// Worker `M` threads are spawned on demand up to `max_workers` as goroutines are scheduled.
fn get_scheduler() -> &'static Scheduler {
    SCHEDULER.get_or_init(|| {
        let max_p = thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(2)
            .clamp(2, 8);
        MAX_WORKERS.store(max_p, Ordering::Relaxed);
        let processors = (0..max_p)
            .map(|_| Processor {
                runq: Mutex::new(VecDeque::new()),
            })
            .collect();
        Scheduler {
            processors,
            global_runq: Mutex::new(VecDeque::new()),
            wake_state: Mutex::new(WakeState {
                spawned: 0,
                idle: 0,
                peak: 0,
                signals: 0,
            }),
            wake_cv: Condvar::new(),
            signal_seq: AtomicU64::new(0),
            max_workers: max_p,
        }
    })
}

/// Wakes a parked `M` thread if one is idle, or dynamically spawns a new `M` thread up to
/// `sched.max_workers` when all existing workers are busy.
fn wake_or_spawn_worker(sched: &Scheduler) {
    let spawn_idx = {
        let mut st = sched.wake_state.lock().expect("wake state lock poisoned");
        st.signals = st.signals.wrapping_add(1);
        sched.signal_seq.store(st.signals, Ordering::Release);
        if st.idle > 0 {
            sched.wake_cv.notify_one();
            None
        } else if st.spawned < sched.max_workers {
            let idx = st.spawned;
            st.spawned += 1;
            if st.spawned > st.peak {
                st.peak = st.spawned;
                PEAK_WORKERS.store(st.peak, Ordering::Relaxed);
            }
            WORKER_COUNT.store(st.spawned, Ordering::Relaxed);
            Some(idx)
        } else {
            None
        }
    };

    if let Some(p_idx) = spawn_idx {
        let _ = thread::Builder::new()
            .name(format!("mink-m-{p_idx}"))
            .spawn(move || worker_loop(p_idx));
    }
}

/// Returns `true` if the calling OS thread is currently executing inside a Mink goroutine `G`.
pub(crate) fn is_on_goroutine() -> bool {
    TLS_MACHINE.with(|cell| {
        cell.borrow()
            .as_ref()
            .is_some_and(|m| !m.current_g.is_null())
    })
}

/// Enumerates every live goroutine's saved `(gc_root_top, arg_ptr)` for STW GC root scanning.
pub(crate) fn collect_goroutine_roots(mut visitor: impl FnMut(*mut MinkGcFrame, usize)) {
    let list = all_goroutines()
        .lock()
        .expect("all_goroutines lock poisoned");
    for &GPtr(g_ptr) in list.iter() {
        // SAFETY: Called during STW; `g_ptr` is alive until removed under this same lock.
        let g = unsafe { &*g_ptr };
        if g.status != GStatus::Dead {
            // If `g` is currently running on an `M`, its active frame chain is already scanned via
            // `M`'s `MutatorState`, so only scan `g.gc_root_top` when `g` is not running.
            let frame = if g.status == GStatus::Running {
                ptr::null_mut()
            } else {
                g.gc_root_top
            };
            visitor(frame, g.arg_ptr as usize);
        }
    }
}

/// Enqueues a runnable goroutine onto the current `P`'s local run queue (when called from an `M`)
/// or onto the global run queue (when called from an external OS thread), waking or spawning an `M`.
pub(crate) fn schedule_goroutine(g_ptr: *mut Goroutine) {
    let sched = get_scheduler();
    // SAFETY: Caller has unique ownership of `g_ptr` transitioning into Runnable.
    unsafe {
        (*g_ptr).status = GStatus::Runnable;
    }

    let pushed_local = TLS_MACHINE.with(|cell| {
        if let Some(m) = cell.borrow().as_ref() {
            let mut local = sched.processors[m.p_index]
                .runq
                .lock()
                .expect("local runq poisoned");
            local.push_back(GPtr(g_ptr));
            true
        } else {
            false
        }
    });

    if !pushed_local {
        let mut global = sched.global_runq.lock().expect("global runq poisoned");
        global.push_back(GPtr(g_ptr));
    }
    wake_or_spawn_worker(sched);
}

/// Parks the currently executing goroutine `G` off its stack, invoking `on_park(g_ptr)` on `M`'s
/// OS stack AFTER `G`'s registers and GC root chain are completely saved.
///
/// Must only be called when [`is_on_goroutine`] is `true`.
pub(crate) fn park_current(on_park: ParkCallback) {
    // Save `G`'s GC root chain, panic state, and transition `G` out of `Running` BEFORE calling
    // `gc::leave_mutator()` so STW never sees a gap where neither `M` nor `G` owns the roots.
    let saved_root = gc::swap_root_top(ptr::null_mut());
    let saved_panic = panic::swap_panic_state(PanicState::default());
    let (g_ctx_ptr, m_ctx_ptr) = TLS_MACHINE.with(|cell| {
        let mut opt = cell.borrow_mut();
        let m = opt.as_mut().expect("park_current called outside M");
        let g = unsafe { &mut *m.current_g };
        g.gc_root_top = saved_root;
        g.panic_state = saved_panic;
        g.status = GStatus::Parked;
        m.yield_action = YieldAction::Park(on_park);
        (&mut g.ctx as *mut CpuContext, &m.m_ctx as *const CpuContext)
    });
    gc::leave_mutator();

    // SAFETY: Switches off `G`'s stack to `M`'s scheduler stack; resumes when `G` is unparked.
    unsafe {
        mink_switch_context(g_ctx_ptr, m_ctx_ptr);
    }
}

/// Cooperatively yields the currently executing goroutine back to its `P` run queue.
#[unsafe(no_mangle)]
pub extern "C" fn mink_rt_gosched() {
    if !is_on_goroutine() {
        gc::mink_rt_gc_safepoint();
        thread::yield_now();
        return;
    }
    let saved_root = gc::swap_root_top(ptr::null_mut());
    let saved_panic = panic::swap_panic_state(PanicState::default());
    let (g_ctx_ptr, m_ctx_ptr) = TLS_MACHINE.with(|cell| {
        let mut opt = cell.borrow_mut();
        let m = opt.as_mut().expect("gosched called outside M");
        let g = unsafe { &mut *m.current_g };
        g.gc_root_top = saved_root;
        g.panic_state = saved_panic;
        g.status = GStatus::Runnable;
        m.yield_action = YieldAction::Requeue;
        (&mut g.ctx as *mut CpuContext, &m.m_ctx as *const CpuContext)
    });
    gc::leave_mutator();

    // SAFETY: Switches to `M`'s scheduler stack, which re-enqueues `G`.
    unsafe {
        mink_switch_context(g_ctx_ptr, m_ctx_ptr);
    }
}

/// Entry trampoline executed on every brand-new goroutine's fresh 128 KiB stack.
extern "C" fn goroutine_entry_trampoline() -> ! {
    let (entry, arg_ptr) = TLS_MACHINE.with(|cell| {
        let opt = cell.borrow();
        let m = opt.as_ref().expect("goroutine trampoline outside M");
        let g = unsafe { &*m.current_g };
        (g.entry, g.arg_ptr)
    });

    // Run the Mink thunk function for `go expr(...)`.
    entry(arg_ptr);

    // Tear down `G` BEFORE leaving mutator state so STW never scans a dead stack.
    let _ = gc::swap_root_top(ptr::null_mut());
    let _ = panic::swap_panic_state(PanicState::default());
    let (g_ctx_ptr, m_ctx_ptr) = TLS_MACHINE.with(|cell| {
        let mut opt = cell.borrow_mut();
        let m = opt.as_mut().expect("goroutine finish outside M");
        let g = unsafe { &mut *m.current_g };
        g.gc_root_top = ptr::null_mut();
        g.panic_state = PanicState::default();
        g.status = GStatus::Dead;
        m.yield_action = YieldAction::Finish;
        (&mut g.ctx as *mut CpuContext, &m.m_ctx as *const CpuContext)
    });
    gc::leave_mutator();

    // SAFETY: Never returns; `M` frees this `G` and its stack in `YieldAction::Finish`.
    unsafe {
        mink_switch_context(g_ctx_ptr, m_ctx_ptr);
    }
    unreachable!("finished goroutine must never be resumed");
}

/// Spawns a new Mink goroutine (`go fn(args...)`) onto the M:N work-stealing scheduler.
///
/// `entry` is a compiler-generated thunk taking `arg_ptr` (a GC-heap-allocated struct containing
/// the eagerly evaluated call arguments).
#[unsafe(no_mangle)]
pub extern "C" fn mink_rt_go_spawn(entry: extern "C" fn(*mut u8), arg_ptr: *mut u8) {
    let _ = get_scheduler();
    let id = NEXT_G_ID.fetch_add(1, Ordering::Relaxed);
    let stack = GStack::new();
    let top = stack.top_aligned();

    // Prepare SysV AMD64 initial stack frame:
    // - [top - 8]  = 0 (dummy caller return address -> guarantees `rsp % 16 == 8` on entry!)
    // - [top - 16] = `goroutine_entry_trampoline` (popped by `ret` in `mink_switch_context`)
    unsafe {
        *((top - 8) as *mut u64) = 0;
        *((top - 16) as *mut u64) = goroutine_entry_trampoline as *const () as usize as u64;
    }

    let g = Box::new(Goroutine {
        id,
        ctx: CpuContext {
            rsp: (top - 16) as u64,
            rbx: 0,
            rbp: 0,
            r12: 0,
            r13: 0,
            r14: 0,
            r15: 0,
        },
        _stack: stack,
        entry,
        arg_ptr,
        gc_root_top: ptr::null_mut(),
        panic_state: PanicState::default(),
        status: GStatus::Runnable,
    });
    let g_ptr = Box::into_raw(g);

    {
        let mut all = all_goroutines()
            .lock()
            .expect("all_goroutines lock poisoned");
        all.push(GPtr(g_ptr));
    }
    TOTAL_SPAWNED.fetch_add(1, Ordering::Relaxed);
    schedule_goroutine(g_ptr);
}

fn find_runnable(
    sched: &Scheduler,
    p_idx: usize,
    ticks: u64,
    rng: &mut u64,
) -> Option<*mut Goroutine> {
    // 1. Every 61 ticks, check the global queue first to prevent starvation (Go's exact rule).
    if ticks.is_multiple_of(61) {
        let mut global = sched.global_runq.lock().expect("global runq poisoned");
        if let Some(GPtr(g)) = global.pop_front() {
            return Some(g);
        }
    }

    // 2. Pop from local P run queue.
    {
        let mut local = sched.processors[p_idx]
            .runq
            .lock()
            .expect("local runq poisoned");
        if let Some(GPtr(g)) = local.pop_front() {
            return Some(g);
        }
    }

    // 3. Batch-pull from global run queue into local P.
    let active_workers = WORKER_COUNT.load(Ordering::Acquire).max(1);
    {
        let mut global = sched.global_runq.lock().expect("global runq poisoned");
        if let Some(GPtr(first)) = global.pop_front() {
            let share = (global.len() / active_workers).clamp(0, 16);
            if share > 0 {
                let mut local = sched.processors[p_idx]
                    .runq
                    .lock()
                    .expect("local runq poisoned");
                for _ in 0..share {
                    if let Some(extra) = global.pop_front() {
                        local.push_back(extra);
                    }
                }
            }
            return Some(first);
        }
    }

    // 4. Work-steal half of another active P's local run queue in pseudo-random victim order.
    let n = active_workers.min(sched.max_workers);
    if n > 1 {
        let start = (xorshift64(rng) as usize) % n;
        for step in 0..n {
            let victim = (start + step) % n;
            if victim == p_idx {
                continue;
            }
            let mut vq = sched.processors[victim]
                .runq
                .lock()
                .expect("victim runq poisoned");
            let vlen = vq.len();
            if vlen == 0 {
                continue;
            }
            let steal_n = vlen.div_ceil(2);
            let mut stolen = Vec::with_capacity(steal_n);
            for _ in 0..steal_n {
                if let Some(item) = vq.pop_back() {
                    stolen.push(item);
                }
            }
            drop(vq);
            if let Some(GPtr(first)) = stolen.pop() {
                if !stolen.is_empty() {
                    let mut local = sched.processors[p_idx]
                        .runq
                        .lock()
                        .expect("local runq poisoned");
                    for item in stolen {
                        local.push_back(item);
                    }
                }
                TOTAL_STEALS.fetch_add(1, Ordering::Relaxed);
                return Some(first);
            }
        }
    }

    None
}

fn worker_loop(p_idx: usize) {
    TLS_MACHINE.with(|cell| {
        *cell.borrow_mut() = Some(MachineTls {
            p_index: p_idx,
            m_ctx: CpuContext::default(),
            current_g: ptr::null_mut(),
            yield_action: YieldAction::None,
            rng_state: 0x9e37_79b9_7f4a_7c15u64
                ^ ((p_idx as u64 + 1).wrapping_mul(0xbf58_476d_1ce4_e5b9)),
        });
    });

    let sched = get_scheduler();
    let mut ticks = 0u64;

    loop {
        ticks = ticks.wrapping_add(1);
        let sig_before = sched.signal_seq.load(Ordering::Acquire);
        let next_g = TLS_MACHINE.with(|cell| {
            let mut opt = cell.borrow_mut();
            let m = opt.as_mut().unwrap();
            find_runnable(sched, p_idx, ticks, &mut m.rng_state)
        });

        let Some(g_ptr) = next_g else {
            // Park M indefinitely on the scheduler condvar (0% idle CPU, NOT an active GC mutator).
            // Checking `st.signals != sig_before` under `wake_state` eliminates lost wakeups.
            let mut st = sched.wake_state.lock().expect("wake state lock poisoned");
            if st.signals == sig_before {
                st.idle += 1;
                PARKED_WORKERS.fetch_add(1, Ordering::Relaxed);
                while st.signals == sig_before {
                    st = sched
                        .wake_cv
                        .wait(st)
                        .expect("scheduler condvar wait failed");
                }
                st.idle = st.idle.saturating_sub(1);
                PARKED_WORKERS.fetch_sub(1, Ordering::Relaxed);
            }
            continue;
        };

        // Enter active mutator state FIRST (blocks if STW is in progress while `G` is still
        // `Runnable`, so STW scans `g.gc_root_top`). Only once active do we claim `G`'s root chain
        // and mark `G` as `Running`.
        gc::enter_mutator();
        let (m_ctx_ptr, g_ctx_ptr, g_root_top, g_panic) = TLS_MACHINE.with(|cell| {
            let mut opt = cell.borrow_mut();
            let m = opt.as_mut().unwrap();
            m.current_g = g_ptr;
            m.yield_action = YieldAction::None;
            let g = unsafe { &mut *g_ptr };
            g.status = GStatus::Running;
            (
                &mut m.m_ctx as *mut CpuContext,
                &g.ctx as *const CpuContext,
                g.gc_root_top,
                std::mem::take(&mut g.panic_state),
            )
        });
        let _ = gc::swap_root_top(g_root_top);
        let _ = panic::swap_panic_state(g_panic);

        // SAFETY: Switches to `G`'s stack until `G` yields, parks, or finishes.
        unsafe {
            mink_switch_context(m_ctx_ptr, g_ctx_ptr);
        }

        // Back on `M`'s OS stack (`G` already saved `gc_root_top`, updated status, and left mutator).
        let action = TLS_MACHINE.with(|cell| {
            let mut opt = cell.borrow_mut();
            let m = opt.as_mut().unwrap();
            m.current_g = ptr::null_mut();
            std::mem::replace(&mut m.yield_action, YieldAction::None)
        });

        match action {
            YieldAction::None => {}
            YieldAction::Requeue => {
                schedule_goroutine(g_ptr);
            }
            YieldAction::Park(on_park) => {
                on_park(g_ptr);
            }
            YieldAction::Finish => {
                {
                    let mut all = all_goroutines()
                        .lock()
                        .expect("all_goroutines lock poisoned");
                    if let Some(pos) = all.iter().position(|x| x.0 == g_ptr) {
                        all.swap_remove(pos);
                    }
                }
                TOTAL_COMPLETED.fetch_add(1, Ordering::Relaxed);
                // SAFETY: `g_ptr` is dead, off-stack, and removed from `ALL_GOROUTINES`.
                unsafe {
                    let _ = Box::from_raw(g_ptr);
                }
            }
        }
    }
}

#[inline]
pub(crate) fn xorshift64(state: &mut u64) -> u64 {
    let mut x = *state;
    if x == 0 {
        x = 0x2545_f491_4f6c_dd1d;
    }
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}
