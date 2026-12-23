//! Centralized hashed timing wheel for `std/time.After` and `std/time.Sleep`.
//!
//! Replaces thread-per-timer spawning with a single lazily-started background
//! timer thread backed by a 256-slot timing wheel (1 ms tick granularity with
//! overflow round counters for durations >= 256 ms). When no timers are pending
//! the wheel thread parks indefinitely on a `Condvar` (0% idle CPU); when timers
//! are pending it sleeps directly until the earliest due deadline.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread;
use std::time::{Duration, Instant};

use crate::chan::{mink_rt_chan_new, mink_rt_chan_send};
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

struct TimerEntry {
    deadline: Instant,
    rounds: u64,
    ch_addr: usize,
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
        Self {
            epoch: Instant::now(),
            cursor_tick: 0,
            slots: (0..WHEEL_SLOTS).map(|_| Vec::new()).collect(),
            pending: 0,
            earliest: None,
        }
    }

    fn current_tick(&self, now: Instant) -> u64 {
        now.saturating_duration_since(self.epoch).as_millis() as u64
    }

    fn insert(&mut self, deadline: Instant, ch_addr: usize) -> bool {
        let now = Instant::now();
        let now_tick = self.current_tick(now).max(self.cursor_tick);
        let target_tick = self.current_tick(deadline).max(now_tick);
        let delta = target_tick.saturating_sub(self.cursor_tick);
        let slot_idx = (target_tick as usize) & WHEEL_MASK;
        let rounds = delta / (WHEEL_SLOTS as u64);

        self.slots[slot_idx].push(TimerEntry {
            deadline,
            rounds,
            ch_addr,
        });
        self.pending += 1;

        let is_earlier = match self.earliest {
            None => true,
            Some(prev) => deadline < prev,
        };
        if is_earlier {
            self.earliest = Some(deadline);
        }
        is_earlier
    }

    /// Advances the wheel cursor up to `now` and collects every expired channel pointer.
    fn collect_due(&mut self, now: Instant, out_due: &mut Vec<usize>) {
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
            for slot in &mut self.slots {
                let mut i = 0;
                while i < slot.len() {
                    if slot[i].deadline <= now {
                        let entry = slot.swap_remove(i);
                        out_due.push(entry.ch_addr);
                        self.pending -= 1;
                    } else {
                        let entry_tick = self
                            .epoch
                            .elapsed()
                            .min(entry_tick_duration(self.epoch, slot[i].deadline))
                            .as_millis() as u64;
                        let rem = entry_tick.saturating_sub(self.cursor_tick);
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
                        out_due.push(entry.ch_addr);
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

fn entry_tick_duration(epoch: Instant, deadline: Instant) -> Duration {
    deadline.saturating_duration_since(epoch)
}

static WHEEL_THREADS: AtomicUsize = AtomicUsize::new(0);
static TOTAL_SCHEDULED: AtomicU64 = AtomicU64::new(0);
static TOTAL_FIRED: AtomicU64 = AtomicU64::new(0);
static PENDING_TIMERS: AtomicUsize = AtomicUsize::new(0);

static TIMER_WHEEL: OnceLock<Arc<(Mutex<WheelState>, Condvar)>> = OnceLock::new();

fn get_wheel() -> &'static Arc<(Mutex<WheelState>, Condvar)> {
    TIMER_WHEEL.get_or_init(|| {
        let pair = Arc::new((Mutex::new(WheelState::new()), Condvar::new()));
        let bg_pair = Arc::clone(&pair);
        WHEEL_THREADS.store(1, Ordering::Relaxed);
        let _ = thread::Builder::new()
            .name("mink-timer-wheel".to_owned())
            .spawn(move || timer_wheel_loop(bg_pair));
        pair
    })
}

/// Returns a snapshot of runtime timer-wheel statistics.
pub fn timer_stats() -> TimerStats {
    TimerStats {
        wheel_threads: WHEEL_THREADS.load(Ordering::Relaxed),
        total_scheduled: TOTAL_SCHEDULED.load(Ordering::Relaxed),
        total_fired: TOTAL_FIRED.load(Ordering::Relaxed),
        pending: PENDING_TIMERS.load(Ordering::Relaxed),
    }
}

/// Allocates a buffered `chan int` (cap 1) and schedules a single Unix-ms timestamp send
/// on the centralized timer wheel after `ms` milliseconds.
pub(crate) fn schedule_after(ms: i64) -> *mut u8 {
    let ch = mink_rt_chan_new(8, 1, 0);
    TOTAL_SCHEDULED.fetch_add(1, Ordering::Relaxed);
    if ms <= 0 {
        let now = mink_rt_time_now();
        // SAFETY: `ch` is a valid cap-1 `chan int`, and `&now` points to 8 readable bytes.
        unsafe {
            mink_rt_chan_send(ch, &now as *const i64 as *const u8);
        }
        TOTAL_FIRED.fetch_add(1, Ordering::Relaxed);
        return ch;
    }

    let ch_addr = ch as usize;
    gc::pin_external_root(ch_addr);
    let deadline = Instant::now() + Duration::from_millis(ms as u64);

    let (lock, cv) = &**get_wheel();
    {
        let mut wheel = lock.lock().expect("timer wheel lock poisoned");
        let wake = wheel.insert(deadline, ch_addr);
        PENDING_TIMERS.store(wheel.pending, Ordering::Relaxed);
        if wake {
            cv.notify_one();
        }
    }
    ch
}

fn timer_wheel_loop(pair: Arc<(Mutex<WheelState>, Condvar)>) {
    let (lock, cv) = &*pair;
    let mut due_channels: Vec<usize> = Vec::with_capacity(32);

    loop {
        due_channels.clear();
        {
            let mut wheel = lock.lock().expect("timer wheel lock poisoned");
            loop {
                let now = Instant::now();
                wheel.collect_due(now, &mut due_channels);
                PENDING_TIMERS.store(wheel.pending, Ordering::Relaxed);
                if !due_channels.is_empty() {
                    break;
                }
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

        // Deliver due timestamps OUTSIDE the timer-wheel lock so channel wakes and GC
        // root unpinning never contend with new `time.After` registrations.
        let now_ms = mink_rt_time_now();
        let fired = due_channels.len() as u64;
        for &ch_addr in &due_channels {
            let ch_ptr = ch_addr as *mut u8;
            // SAFETY: `ch_ptr` remained pinned as an external GC root until fired.
            unsafe {
                mink_rt_chan_send(ch_ptr, &now_ms as *const i64 as *const u8);
            }
            gc::unpin_external_root(ch_addr);
        }
        TOTAL_FIRED.fetch_add(fired, Ordering::Relaxed);
    }
}
