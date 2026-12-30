//! Centralized hashed timing wheel for `std/time.After`, `std/time.Sleep`, and
//! non-blocking `netpoller` socket deadlines.
//!
//! Uses a single lazily-started background timer thread backed by a 256-slot timing wheel
//! (1 ms tick granularity with overflow round counters for durations >= 256 ms). When no
//! timers are pending the wheel thread parks indefinitely on a `Condvar` (0% idle CPU);
//! when timers are pending it sleeps directly until the earliest due deadline.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread;
use std::time::{Duration, Instant};

use crate::chan::{mink_rt_chan_new, try_send_nonblocking};
use crate::gc;
use crate::std_rt::mink_rt_time_now;

const WHEEL_SLOTS: usize = 256;
const WHEEL_MASK: usize = WHEEL_SLOTS - 1;

/// Snapshot of runtime timer-wheel metrics for diagnostics and tests.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct TimerStats {
    pub wheel_threads: usize,
    pub total_scheduled: u64,
    pub total_fired: u64,
    pub pending: usize,
}

/// Target invoked when a timing-wheel entry expires.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TimerTarget {
    /// `std/time.After`: GC-pinned buffered `chan int` pointer address.
    Chan(usize),
    /// Netpoller socket deadline: generation-tagged poll token + per-direction deadline sequence.
    PollDeadline {
        token: u64,
        seq: u64,
        is_write: bool,
    },
}

/// Opaque handle enabling O(1)-slot cancellation of a scheduled timer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct TimerHandle {
    id: u64,
    slot_idx: usize,
}

struct TimerEntry {
    id: u64,
    deadline: Instant,
    rounds: u64,
    target: TimerTarget,
}

struct WheelState {
    epoch: Instant,
    cursor_tick: u64,
    slots: Vec<Vec<TimerEntry>>,
    pending: usize,
    earliest: Option<Instant>,
}

impl WheelState {
    fn new() -> Self {
        Self::new_at(Instant::now())
    }

    fn new_at(epoch: Instant) -> Self {
        Self {
            epoch,
            cursor_tick: 0,
            slots: (0..WHEEL_SLOTS).map(|_| Vec::new()).collect(),
            pending: 0,
            earliest: None,
        }
    }

    fn current_tick(&self, now: Instant) -> u64 {
        now.saturating_duration_since(self.epoch).as_millis() as u64
    }

    fn insert(&mut self, deadline: Instant, id: u64, target: TimerTarget) -> (TimerHandle, bool) {
        self.insert_at(Instant::now(), deadline, id, target)
    }

    fn insert_at(
        &mut self,
        now: Instant,
        deadline: Instant,
        id: u64,
        target: TimerTarget,
    ) -> (TimerHandle, bool) {
        let now_tick = self.current_tick(now).max(self.cursor_tick);
        let target_tick = self.current_tick(deadline).max(now_tick);
        let delta = target_tick.saturating_sub(self.cursor_tick);
        let slot_idx = (target_tick as usize) & WHEEL_MASK;
        let rounds = delta / (WHEEL_SLOTS as u64);

        self.slots[slot_idx].push(TimerEntry {
            id,
            deadline,
            rounds,
            target,
        });
        self.pending += 1;

        let is_earlier = match self.earliest {
            None => true,
            Some(prev) => deadline < prev,
        };
        if is_earlier {
            self.earliest = Some(deadline);
        }
        (TimerHandle { id, slot_idx }, is_earlier)
    }

    /// Cancels a previously scheduled timer in O(slot_len) time.
    fn cancel(&mut self, handle: TimerHandle) -> bool {
        let slot = &mut self.slots[handle.slot_idx];
        let Some(pos) = slot.iter().position(|e| e.id == handle.id) else {
            return false;
        };
        let removed = slot.swap_remove(pos);
        self.pending -= 1;
        if self.pending == 0 || self.earliest == Some(removed.deadline) {
            self.recompute_earliest();
        }
        true
    }

    /// Advances the wheel cursor up to `now` and collects every expired timer target.
    fn collect_due(&mut self, now: Instant, out_due: &mut Vec<TimerTarget>) {
        if self.pending == 0 {
            self.cursor_tick = self.current_tick(now).max(self.cursor_tick);
            self.earliest = None;
            return;
        }

        let target_tick = self.current_tick(now).max(self.cursor_tick);
        let steps = target_tick.saturating_sub(self.cursor_tick);

        if steps >= WHEEL_SLOTS as u64 {
            // Long sleep: sweep every slot directly against `now` rather than stepping one tick at a time.
            self.cursor_tick = target_tick;
            let epoch = self.epoch;
            let cursor = self.cursor_tick;
            for slot in &mut self.slots {
                let mut i = 0;
                while i < slot.len() {
                    if slot[i].deadline <= now {
                        let entry = slot.swap_remove(i);
                        out_due.push(entry.target);
                        self.pending -= 1;
                    } else {
                        let entry_tick = (slot[i]
                            .deadline
                            .saturating_duration_since(epoch)
                            .as_millis() as u64)
                            .max(cursor);
                        let rem = entry_tick.saturating_sub(cursor);
                        slot[i].rounds = rem / (WHEEL_SLOTS as u64);
                        i += 1;
                    }
                }
            }
        } else {
            // Step slot-by-slot from `cursor_tick` through `target_tick`.
            for tick in self.cursor_tick..=target_tick {
                let slot = &mut self.slots[(tick as usize) & WHEEL_MASK];
                let mut i = 0;
                while i < slot.len() {
                    if slot[i].deadline <= now {
                        let entry = slot.swap_remove(i);
                        out_due.push(entry.target);
                        self.pending -= 1;
                    } else if tick > self.cursor_tick && slot[i].rounds > 0 {
                        slot[i].rounds -= 1;
                        i += 1;
                    } else {
                        i += 1;
                    }
                }
            }
            self.cursor_tick = target_tick;
        }

        self.recompute_earliest();
    }

    fn recompute_earliest(&mut self) {
        if self.pending == 0 {
            self.earliest = None;
            return;
        }
        let mut best: Option<Instant> = None;
        for slot in &self.slots {
            for entry in slot {
                best = Some(match best {
                    None => entry.deadline,
                    Some(cur) => cur.min(entry.deadline),
                });
            }
        }
        self.earliest = best;
    }
}

static NEXT_TIMER_ID: AtomicU64 = AtomicU64::new(1);
static WHEEL_THREADS: AtomicUsize = AtomicUsize::new(0);
static TOTAL_SCHEDULED: AtomicU64 = AtomicU64::new(0);
static TOTAL_FIRED: AtomicU64 = AtomicU64::new(0);
static PENDING_TIMERS: AtomicUsize = AtomicUsize::new(0);

static TIMER_WHEEL: OnceLock<Arc<(Mutex<WheelState>, Condvar)>> = OnceLock::new();

#[cold]
#[inline(never)]
fn init_timer_wheel() -> Arc<(Mutex<WheelState>, Condvar)> {
    let pair = Arc::new((Mutex::new(WheelState::new()), Condvar::new()));
    let bg_pair = Arc::clone(&pair);
    WHEEL_THREADS.store(1, Ordering::Release);
    let _ = thread::Builder::new()
        .name("mink-timer-wheel".to_owned())
        .spawn(move || timer_wheel_loop(bg_pair));
    pair
}

fn get_wheel() -> &'static Arc<(Mutex<WheelState>, Condvar)> {
    TIMER_WHEEL.get_or_init(init_timer_wheel)
}

/// Returns a snapshot of runtime timer-wheel statistics.
pub fn timer_stats() -> TimerStats {
    // Load `pending` with Acquire before `total_fired` to pair with the Release stores in
    // `timer_wheel_loop` (`TOTAL_FIRED += fired` happens-before `PENDING_TIMERS = pending`).
    let pending = PENDING_TIMERS.load(Ordering::Acquire);
    TimerStats {
        wheel_threads: WHEEL_THREADS.load(Ordering::Acquire),
        total_scheduled: TOTAL_SCHEDULED.load(Ordering::Acquire),
        total_fired: TOTAL_FIRED.load(Ordering::Acquire),
        pending,
    }
}

#[inline(never)]
fn unix_now_ms() -> i64 {
    mink_rt_time_now()
}

#[inline(never)]
fn enqueue_chan_timer(ms: u64, ch_addr: usize) {
    let deadline = Instant::now() + Duration::from_millis(ms);
    let id = NEXT_TIMER_ID.fetch_add(1, Ordering::Relaxed);

    let (lock, cv) = &**get_wheel();
    let mut wheel = lock.lock().expect("timer wheel lock poisoned");
    let (_handle, wake) = wheel.insert(deadline, id, TimerTarget::Chan(ch_addr));
    PENDING_TIMERS.store(wheel.pending, Ordering::Release);
    if wake {
        cv.notify_one();
    }
}

/// Allocates a buffered `chan int` (cap 1) and schedules a single Unix-ms timestamp send
/// on the centralized timer wheel after `ms` milliseconds.
#[inline(never)]
pub(crate) fn schedule_after(ms: i64) -> *mut u8 {
    let was_active = gc::is_mutator_active();
    if !was_active {
        gc::enter_mutator();
    }
    let ch = mink_rt_chan_new(8, 1, 0);
    TOTAL_SCHEDULED.fetch_add(1, Ordering::Release);
    if ms <= 0 {
        let now = unix_now_ms();
        // SAFETY: `ch` is a valid cap-1 `chan int`, and `&now` points to 8 readable bytes.
        unsafe {
            let _ = try_send_nonblocking(ch, &now as *const i64 as *const u8);
        }
        TOTAL_FIRED.fetch_add(1, Ordering::Release);
        if !was_active {
            gc::leave_mutator();
        }
        return ch;
    }

    let ch_addr = ch as usize;
    gc::pin_external_root(ch_addr);
    if !was_active {
        gc::leave_mutator();
    }
    enqueue_chan_timer(ms as u64, ch_addr);
    ch
}

/// Schedules a netpoller socket deadline on the centralized timer wheel and returns a
/// cancellable [`TimerHandle`].
#[inline(never)]
pub(crate) fn schedule_poll_deadline(
    deadline: Instant,
    token: u64,
    seq: u64,
    is_write: bool,
) -> TimerHandle {
    let id = NEXT_TIMER_ID.fetch_add(1, Ordering::Relaxed);
    TOTAL_SCHEDULED.fetch_add(1, Ordering::Release);
    let (lock, cv) = &**get_wheel();
    let mut wheel = lock.lock().expect("timer wheel lock poisoned");
    let (handle, wake) = wheel.insert(
        deadline,
        id,
        TimerTarget::PollDeadline {
            token,
            seq,
            is_write,
        },
    );
    PENDING_TIMERS.store(wheel.pending, Ordering::Release);
    if wake {
        cv.notify_one();
    }
    handle
}

/// Cancels a previously scheduled timer without starting the timer wheel if uninitialized.
/// Returns `true` if the timer was still pending and removed, or `false` if already fired.
#[inline(never)]
pub(crate) fn cancel_timer(handle: TimerHandle) -> bool {
    let Some(pair) = TIMER_WHEEL.get() else {
        return false;
    };
    let (lock, _cv) = &**pair;
    let mut wheel = lock.lock().expect("timer wheel lock poisoned");
    let removed = wheel.cancel(handle);
    PENDING_TIMERS.store(wheel.pending, Ordering::Release);
    removed
}

#[cfg(test)]
pub(crate) fn is_timer_pending(handle: TimerHandle) -> bool {
    let Some(pair) = TIMER_WHEEL.get() else {
        return false;
    };
    let (lock, _cv) = &**pair;
    let wheel = lock.lock().expect("timer wheel lock poisoned");
    wheel.slots[handle.slot_idx]
        .iter()
        .any(|e| e.id == handle.id)
}

fn timer_wheel_loop(pair: Arc<(Mutex<WheelState>, Condvar)>) {
    let (lock, cv) = &*pair;
    let mut due_targets: Vec<TimerTarget> = Vec::with_capacity(32);

    loop {
        due_targets.clear();
        {
            let mut wheel = lock.lock().expect("timer wheel lock poisoned");
            loop {
                let now = Instant::now();
                wheel.collect_due(now, &mut due_targets);
                if !due_targets.is_empty() {
                    // Record fired count BEFORE dropping `pending` and waking receivers so any
                    // woken caller observing `pending == 0` is guaranteed to see the fired count.
                    TOTAL_FIRED.fetch_add(due_targets.len() as u64, Ordering::Release);
                    PENDING_TIMERS.store(wheel.pending, Ordering::Release);
                    break;
                }
                PENDING_TIMERS.store(wheel.pending, Ordering::Release);
                match wheel.earliest {
                    None => {
                        wheel = cv.wait(wheel).expect("timer wheel condvar wait failed");
                    }
                    Some(deadline) => {
                        let wait_dur = deadline.saturating_duration_since(Instant::now());
                        if wait_dur.is_zero() {
                            continue;
                        }
                        let (guard, _) = cv
                            .wait_timeout(wheel, wait_dur)
                            .expect("timer wheel condvar wait_timeout failed");
                        wheel = guard;
                    }
                }
            }
        }

        // Deliver due targets OUTSIDE the timer-wheel lock so channel/netpoller wakes and
        // GC root unpinning never contend with new timer registrations.
        let now_ms = mink_rt_time_now();
        for target in due_targets.drain(..) {
            match target {
                TimerTarget::Chan(ch_addr) => {
                    let ch_ptr = ch_addr as *mut u8;
                    // SAFETY: `ch_ptr` remained pinned as an external GC root until fired.
                    unsafe {
                        let _ = try_send_nonblocking(ch_ptr, &now_ms as *const i64 as *const u8);
                    }
                    gc::unpin_external_root(ch_addr);
                }
                TimerTarget::PollDeadline {
                    token,
                    seq,
                    is_write,
                } => {
                    crate::netpoller::fire_deadline(token, seq, is_write);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wheel_long_sleep_ge_256_preserves_future_rounds() {
        let epoch = Instant::now();
        let mut wheel = WheelState::new_at(epoch);

        let d1 = epoch + Duration::from_millis(300);
        let d2 = epoch + Duration::from_millis(1500);
        wheel.insert_at(epoch, d1, 1, TimerTarget::Chan(0x1000));
        wheel.insert_at(epoch, d2, 2, TimerTarget::Chan(0x2000));
        assert_eq!(wheel.pending, 2);

        // Advance 300 ms (`steps == 300 >= 256` -> long-sleep sweep path!).
        let mut due = Vec::new();
        wheel.collect_due(d1, &mut due);
        assert_eq!(due, vec![TimerTarget::Chan(0x1000)]);
        assert_eq!(wheel.pending, 1);
        assert_eq!(wheel.earliest, Some(d2));

        // Verify surviving `+1500ms` entry kept exact remaining rounds (`(1500 - 300) / 256 == 4`),
        // NOT `0` (regression guard for the old `.min(epoch.elapsed())` wrap bug).
        let remaining_entries: Vec<&TimerEntry> = wheel.slots.iter().flatten().collect();
        assert_eq!(remaining_entries.len(), 1);
        assert_eq!(remaining_entries[0].id, 2);
        assert_eq!(remaining_entries[0].rounds, 1200 / 256);

        // Stepping another 100 ms must NOT fire `d2` prematurely.
        due.clear();
        wheel.collect_due(epoch + Duration::from_millis(400), &mut due);
        assert!(due.is_empty());
        assert_eq!(wheel.pending, 1);

        // Advancing to `d2` fires `d2` cleanly.
        due.clear();
        wheel.collect_due(d2, &mut due);
        assert_eq!(due, vec![TimerTarget::Chan(0x2000)]);
        assert_eq!(wheel.pending, 0);
        assert_eq!(wheel.earliest, None);
    }

    #[test]
    fn wheel_cancel_timer_removes_entry_and_updates_pending() {
        let epoch = Instant::now();
        let mut wheel = WheelState::new_at(epoch);

        let deadline = epoch + Duration::from_secs(60);
        let (handle, is_earlier) = wheel.insert_at(
            epoch,
            deadline,
            42,
            TimerTarget::PollDeadline {
                token: 7,
                seq: 1,
                is_write: false,
            },
        );
        assert!(is_earlier);
        assert_eq!(wheel.pending, 1);
        assert_eq!(wheel.earliest, Some(deadline));

        assert!(wheel.cancel(handle));
        assert_eq!(wheel.pending, 0);
        assert_eq!(wheel.earliest, None);
        assert!(!wheel.cancel(handle));
    }
}
