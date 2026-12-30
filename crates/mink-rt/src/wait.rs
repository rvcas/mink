//! Shared single-claim waiter token (`WaitToken`) for parking and waking both
//! Mink goroutines (`G`) and external OS threads across channels, `select`, and
//! the non-blocking socket `netpoller`.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};

use crate::gc;
use crate::sched::{self, Goroutine};

/// Synchronization primitive used when an external (non-goroutine) OS thread blocks
/// on a channel, `select`, or netpoller operation.
pub(crate) struct OsWaitState {
    done: AtomicBool,
    sleeping: AtomicBool,
    lock: Mutex<bool>,
    cv: Condvar,
}

pub(crate) type OsWaitSync = Arc<OsWaitState>;

enum WaiterKind {
    Goroutine(*mut Goroutine),
    OsThread(OsWaitSync),
}

/// Shared wakeup token claimed atomically by at most one waker (e.g., winning channel
/// partner, `close(ch)`, netpoller readiness edge, or timer-wheel deadline).
pub(crate) struct WaitToken {
    claimed: AtomicBool,
    kind: WaiterKind,
    tag: AtomicUsize,
}

// SAFETY: `Goroutine` pointer handoff is synchronized through `claimed` and `sched::park_current`.
unsafe impl Send for WaitToken {}
unsafe impl Sync for WaitToken {}

impl WaitToken {
    pub(crate) fn new_goroutine(g: *mut Goroutine) -> Self {
        Self {
            claimed: AtomicBool::new(false),
            kind: WaiterKind::Goroutine(g),
            tag: AtomicUsize::new(0),
        }
    }

    pub(crate) fn new_os_thread() -> (Self, OsWaitSync) {
        let sync = Arc::new(OsWaitState {
            done: AtomicBool::new(false),
            sleeping: AtomicBool::new(false),
            lock: Mutex::new(false),
            cv: Condvar::new(),
        });
        let tok = Self {
            claimed: AtomicBool::new(false),
            kind: WaiterKind::OsThread(Arc::clone(&sync)),
            tag: AtomicUsize::new(0),
        };
        (tok, sync)
    }

    /// Atomically claims exclusive right to wake this waiter (returns `true` at most once).
    pub(crate) fn try_claim(&self) -> bool {
        self.claimed
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
    }

    /// Reads the wake reason/tag published by [`Self::wake_with_tag`].
    pub(crate) fn tag(&self) -> usize {
        self.tag.load(Ordering::Acquire)
    }

    /// Publishes `tag` with Release ordering and wakes the underlying waiter.
    ///
    /// Caller MUST have previously won [`Self::try_claim`].
    pub(crate) fn wake_with_tag(&self, tag: usize) {
        self.tag.store(tag, Ordering::Release);
        self.wake_claimed();
    }

    /// Wakes the underlying goroutine or OS thread.
    ///
    /// Caller MUST have previously won [`Self::try_claim`].
    #[inline(never)]
    pub(crate) fn wake_claimed(&self) {
        match &self.kind {
            WaiterKind::Goroutine(g) => sched::schedule_goroutine_next(*g),
            WaiterKind::OsThread(sync) => {
                // Publish `done` with SeqCst BEFORE reading `sleeping` (Dekker pairing with
                // `wait_os_thread`) so fast-path spinning waiters avoid mutex & futex completely.
                sync.done.store(true, Ordering::SeqCst);
                if sync.sleeping.load(Ordering::SeqCst) {
                    let mut done = sync.lock.lock().expect("os waiter lock poisoned");
                    *done = true;
                    sync.cv.notify_one();
                }
            }
        }
    }
}

/// Blocks an external OS thread until `sync` is signaled, leaving GC mutator state
/// for the duration of the wait so STW GC pauses are never stalled.
#[inline(never)]
pub(crate) fn wait_os_thread(sync: &OsWaitSync) {
    // Brief STW-aware spin before paying leave_mutator + kernel futex wait.
    for _ in 0..256u32 {
        if sync.done.load(Ordering::Acquire) {
            return;
        }
        if gc::stop_world_requested() {
            break;
        }
        std::hint::spin_loop();
    }
    let was_active = gc::is_mutator_active();
    if was_active {
        gc::leave_mutator();
    }
    if !sync.done.load(Ordering::Acquire) {
        let mut done = sync.lock.lock().expect("os wait lock poisoned");
        sync.sleeping.store(true, Ordering::SeqCst);
        while !*done && !sync.done.load(Ordering::SeqCst) {
            done = sync.cv.wait(done).expect("os wait condvar failed");
        }
        sync.sleeping.store(false, Ordering::Relaxed);
        drop(done);
    }
    if was_active {
        gc::enter_mutator();
    }
}

/// Parks an external OS thread forever (0% CPU, outside GC mutator state) for empty `select {}`.
#[inline(never)]
pub(crate) fn park_os_thread_forever() -> ! {
    if gc::is_mutator_active() {
        gc::leave_mutator();
    }
    let pair = (Mutex::new(false), Condvar::new());
    let mut done = pair.0.lock().expect("empty select lock poisoned");
    while !*done {
        done = pair.1.wait(done).expect("empty select condvar wait failed");
    }
    unreachable!("permanently parked OS thread must never resume")
}
