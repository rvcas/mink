//! Cross-platform non-blocking I/O netpoller integrated with the M:N goroutine scheduler
//! and centralized timer wheel.
//!
//! - **Linux:** edge-triggered `epoll` (`EPOLLET | EPOLLIN | EPOLLOUT | EPOLLRDHUP`) with
//!   `eventfd` wakeup channel.
//! - **macOS / BSD:** edge-triggered `kqueue` (`EVFILT_READ | EVFILT_WRITE | EV_CLEAR`) with
//!   `EVFILT_USER` wakeup event.
//! - **Other targets (e.g. Windows):** lazy fallback poller thread (0% idle CPU when no
//!   waiters are parked) preserving the exact same `PollDesc` / `NetpollStats` contract.
//!
//! Uses generation-tagged 64-bit slab tokens (so closed/recycled OS file descriptors can
//! never cause UAF or misrouted wakeups) and per-direction epoch counters (`read_seq` /
//! `write_seq`) so edge-triggered readiness events arriving between a `WouldBlock` syscall
//! and goroutine parking are never lost.

use std::io;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

use crate::sched;
use crate::timer::{self, TimerHandle};
use crate::wait::{self, WaitToken};

#[cfg(unix)]
pub(crate) type RawPollFd = std::os::unix::io::RawFd;
#[cfg(not(unix))]
pub(crate) type RawPollFd = usize;

/// Reserved token for the poller's internal wakeup descriptor (never issued to sockets).
#[allow(dead_code)]
const WAKEUP_TOKEN: u64 = 0;

/// Snapshot of runtime netpoller metrics for diagnostics and in-process verification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct NetpollStats {
    pub poller_threads: usize,
    pub registered_fds: usize,
    pub total_registrations: u64,
    pub total_polls: u64,
    pub total_wakeups: u64,
    pub parked_reads: u64,
    pub parked_writes: u64,
}

static POLLER_THREADS: AtomicUsize = AtomicUsize::new(0);
static REGISTERED_FDS: AtomicUsize = AtomicUsize::new(0);
static TOTAL_REGISTRATIONS: AtomicU64 = AtomicU64::new(0);
static TOTAL_POLLS: AtomicU64 = AtomicU64::new(0);
static TOTAL_WAKEUPS: AtomicU64 = AtomicU64::new(0);
static PARKED_READS: AtomicU64 = AtomicU64::new(0);
static PARKED_WRITES: AtomicU64 = AtomicU64::new(0);

/// Returns a snapshot of runtime netpoller metrics.
pub fn netpoll_stats() -> NetpollStats {
    NetpollStats {
        poller_threads: POLLER_THREADS.load(Ordering::Relaxed),
        registered_fds: REGISTERED_FDS.load(Ordering::Relaxed),
        total_registrations: TOTAL_REGISTRATIONS.load(Ordering::Relaxed),
        total_polls: TOTAL_POLLS.load(Ordering::Relaxed),
        total_wakeups: TOTAL_WAKEUPS.load(Ordering::Relaxed),
        parked_reads: PARKED_READS.load(Ordering::Relaxed),
        parked_writes: PARKED_WRITES.load(Ordering::Relaxed),
    }
}

#[repr(usize)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PollWakeReason {
    None = 0,
    Ready = 1,
    Timeout = 2,
    Closed = 3,
}

impl PollWakeReason {
    #[inline]
    fn from_usize(v: usize) -> Self {
        match v {
            1 => Self::Ready,
            2 => Self::Timeout,
            3 => Self::Closed,
            _ => Self::None,
        }
    }
}

/// Reason a parked or checked non-blocking socket operation failed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PollError {
    TimedOut,
    Closed,
}

// ============================================================================
// Generation-Tagged Slab Registry (Zero UAF / Zero Recycled-FD Misrouting)
// ============================================================================

#[inline]
fn make_token(slot_idx: u32, generation: u32) -> u64 {
    ((generation as u64) << 32) | (slot_idx as u64)
}

#[inline]
fn split_token(token: u64) -> (usize, u32) {
    ((token & 0xFFFF_FFFF) as usize, (token >> 32) as u32)
}

struct SlabSlot {
    /// Non-zero generation counter (starts at 1, skips 0 on wrap -> token is never `WAKEUP_TOKEN`).
    generation: u32,
    desc: Option<Arc<PollDesc>>,
}

struct PollRegistry {
    slots: Vec<SlabSlot>,
    free_list: Vec<u32>,
}

impl PollRegistry {
    fn new() -> Self {
        Self {
            slots: Vec::with_capacity(64),
            free_list: Vec::new(),
        }
    }

    fn insert_with(&mut self, make_desc: impl FnOnce(u64) -> Arc<PollDesc>) -> Arc<PollDesc> {
        if let Some(slot_idx) = self.free_list.pop() {
            let slot = &mut self.slots[slot_idx as usize];
            let token = make_token(slot_idx, slot.generation);
            let desc = make_desc(token);
            slot.desc = Some(Arc::clone(&desc));
            desc
        } else {
            let slot_idx =
                u32::try_from(self.slots.len()).expect("netpoller slab capacity overflow");
            let generation = 1u32;
            let token = make_token(slot_idx, generation);
            let desc = make_desc(token);
            self.slots.push(SlabSlot {
                generation,
                desc: Some(Arc::clone(&desc)),
            });
            desc
        }
    }

    fn get(&self, token: u64) -> Option<Arc<PollDesc>> {
        if token == WAKEUP_TOKEN {
            return None;
        }
        let (idx, generation) = split_token(token);
        let slot = self.slots.get(idx)?;
        if slot.generation == generation {
            slot.desc.as_ref().map(Arc::clone)
        } else {
            None
        }
    }

    fn remove(&mut self, token: u64) -> Option<Arc<PollDesc>> {
        if token == WAKEUP_TOKEN {
            return None;
        }
        let (idx, generation) = split_token(token);
        let slot = self.slots.get_mut(idx)?;
        if slot.generation != generation {
            return None;
        }
        let removed = slot.desc.take();
        // Bump generation (skipping 0 so token is never `WAKEUP_TOKEN`).
        slot.generation = slot.generation.wrapping_add(1);
        if slot.generation == 0 {
            slot.generation = 1;
        }
        self.free_list.push(idx as u32);
        removed
    }

    #[cfg(not(any(
        target_os = "linux",
        target_os = "macos",
        target_os = "freebsd",
        target_os = "openbsd",
        target_os = "dragonfly"
    )))]
    fn snapshot_all(&self) -> Vec<Arc<PollDesc>> {
        self.slots
            .iter()
            .filter_map(|s| s.desc.as_ref().map(Arc::clone))
            .collect()
    }
}

static POLL_REGISTRY: OnceLock<Mutex<PollRegistry>> = OnceLock::new();

fn registry() -> &'static Mutex<PollRegistry> {
    POLL_REGISTRY.get_or_init(|| Mutex::new(PollRegistry::new()))
}

// ============================================================================
// `PollDesc` Epoch-Based Edge-Triggered Wait State Machine
// ============================================================================

struct PollState {
    closed: bool,
    read_waiters: Vec<Arc<WaitToken>>,
    write_waiters: Vec<Arc<WaitToken>>,

    read_deadline: Option<Instant>,
    read_deadline_seq: u64,
    read_timer: Option<TimerHandle>,
    read_timed_out: bool,

    write_deadline: Option<Instant>,
    write_deadline_seq: u64,
    write_timer: Option<TimerHandle>,
    write_timed_out: bool,
}

impl PollState {
    fn new() -> Self {
        Self {
            closed: false,
            read_waiters: Vec::new(),
            write_waiters: Vec::new(),
            read_deadline: None,
            read_deadline_seq: 0,
            read_timer: None,
            read_timed_out: false,
            write_deadline: None,
            write_deadline_seq: 0,
            write_timer: None,
            write_timed_out: false,
        }
    }

    #[inline(never)]
    fn is_timed_out(&self, is_write: bool) -> bool {
        if is_write {
            self.write_timed_out || self.write_deadline.is_some_and(|d| Instant::now() >= d)
        } else {
            self.read_timed_out || self.read_deadline.is_some_and(|d| Instant::now() >= d)
        }
    }
}

/// Per-socket readiness & deadline state tracked in the global `PollRegistry`.
pub(crate) struct PollDesc {
    token: u64,
    read_seq: AtomicU64,
    write_seq: AtomicU64,
    closed_or_deadline: AtomicBool,
    state: Mutex<PollState>,
}

impl PollDesc {
    fn new(token: u64) -> Self {
        Self {
            token,
            read_seq: AtomicU64::new(0),
            write_seq: AtomicU64::new(0),
            closed_or_deadline: AtomicBool::new(false),
            state: Mutex::new(PollState::new()),
        }
    }

    #[inline]
    pub(crate) fn read_seq(&self) -> u64 {
        self.read_seq.load(Ordering::Acquire)
    }

    #[inline]
    pub(crate) fn write_seq(&self) -> u64 {
        self.write_seq.load(Ordering::Acquire)
    }

    #[inline]
    fn seq(&self, is_write: bool) -> u64 {
        if is_write {
            self.write_seq()
        } else {
            self.read_seq()
        }
    }

    /// Fast pre-syscall check for closed socket or already-expired deadline.
    #[inline(never)]
    pub(crate) fn check_err(&self, is_write: bool) -> Result<(), PollError> {
        if !self.closed_or_deadline.load(Ordering::Acquire) {
            return Ok(());
        }
        let state = self.state.lock().expect("poll desc lock poisoned");
        if state.closed {
            return Err(PollError::Closed);
        }
        if state.is_timed_out(is_write) {
            return Err(PollError::TimedOut);
        }
        Ok(())
    }

    /// Parks the calling goroutine (or external OS thread) until the socket becomes readable,
    /// its read deadline expires, or the socket is closed.
    #[inline(never)]
    pub(crate) fn wait_read(self: &Arc<Self>, seq: u64) -> Result<(), PollError> {
        self.wait_io(seq, false)
    }

    /// Parks the calling goroutine (or external OS thread) until the socket becomes writable,
    /// its write deadline expires, or the socket is closed.
    #[inline(never)]
    pub(crate) fn wait_write(self: &Arc<Self>, seq: u64) -> Result<(), PollError> {
        self.wait_io(seq, true)
    }

    /// Non-migrating OS-thread fallback path for [`Self::wait_io`], isolated behind
    /// `#[inline(never)]` so Fat-LTO cannot inline `Mutex::lock`, `Instant::now`, or `Condvar`
    /// into migrating goroutine frames.
    #[inline(never)]
    fn wait_io_os_thread(&self, seq: u64, is_write: bool) -> Result<(), PollError> {
        let (tok, sync) = WaitToken::new_os_thread();
        let tok = Arc::new(tok);
        {
            let mut state = self.state.lock().expect("poll desc lock poisoned");
            if state.closed {
                return Err(PollError::Closed);
            }
            if state.is_timed_out(is_write) {
                return Err(PollError::TimedOut);
            }
            if self.seq(is_write) != seq {
                return Ok(());
            }
            if is_write {
                state.write_waiters.push(Arc::clone(&tok));
                PARKED_WRITES.fetch_add(1, Ordering::Relaxed);
            } else {
                state.read_waiters.push(Arc::clone(&tok));
                PARKED_READS.fetch_add(1, Ordering::Relaxed);
            }
        }
        backend_on_waiter_parked();
        wait::wait_os_thread(&sync);
        match PollWakeReason::from_usize(tok.tag()) {
            PollWakeReason::Ready => Ok(()),
            PollWakeReason::Timeout => Err(PollError::TimedOut),
            PollWakeReason::Closed | PollWakeReason::None => Err(PollError::Closed),
        }
    }

    #[inline(never)]
    fn wait_io(self: &Arc<Self>, seq: u64, is_write: bool) -> Result<(), PollError> {
        if !sched::can_park_goroutine() {
            return self.wait_io_os_thread(seq, is_write);
        }

        let desc_cb = Arc::clone(self);
        let immediate_reason = Arc::new(AtomicUsize::new(PollWakeReason::None as usize));
        let immediate_cb = Arc::clone(&immediate_reason);
        let parked_tok: Arc<Mutex<Option<Arc<WaitToken>>>> = Arc::new(Mutex::new(None));
        let parked_tok_cb = Arc::clone(&parked_tok);

        sched::park_current(Box::new(move |g_ptr| {
            let mut state = desc_cb.state.lock().expect("poll desc lock poisoned");
            let immediate = if state.closed {
                Some(PollWakeReason::Closed)
            } else if state.is_timed_out(is_write) {
                Some(PollWakeReason::Timeout)
            } else if desc_cb.seq(is_write) != seq {
                Some(PollWakeReason::Ready)
            } else {
                None
            };

            if let Some(reason) = immediate {
                drop(state);
                // CRITICAL: Store `reason` with Release BEFORE scheduling `g_ptr`, so `g_ptr`
                // resuming on another `M` immediately reads it with Acquire race-free!
                immediate_cb.store(reason as usize, Ordering::Release);
                sched::schedule_goroutine(g_ptr);
                return;
            }

            let tok = Arc::new(WaitToken::new_goroutine(g_ptr));
            // CRITICAL: Populate `parked_tok_cb` BEFORE exposing `tok` in `state.*_waiters`
            // and dropping `state`, so any waker resuming `g_ptr` sees `Some(tok)`.
            *parked_tok_cb.lock().expect("poll tok holder poisoned") = Some(Arc::clone(&tok));
            if is_write {
                state.write_waiters.push(tok);
                PARKED_WRITES.fetch_add(1, Ordering::Relaxed);
            } else {
                state.read_waiters.push(tok);
                PARKED_READS.fetch_add(1, Ordering::Relaxed);
            }
            drop(state);
            backend_on_waiter_parked();
        }));

        let imm = immediate_reason.load(Ordering::Acquire);
        let reason = if imm != PollWakeReason::None as usize {
            PollWakeReason::from_usize(imm)
        } else {
            PollWakeReason::from_usize(take_parked_poll_tag(&parked_tok))
        };
        match reason {
            PollWakeReason::Ready => Ok(()),
            PollWakeReason::Timeout => Err(PollError::TimedOut),
            PollWakeReason::Closed | PollWakeReason::None => Err(PollError::Closed),
        }
    }

    /// Sets or clears the read (`is_write == false`) or write (`is_write == true`) deadline.
    #[inline(never)]
    pub(crate) fn set_deadline(
        &self,
        is_write: bool,
        deadline: Option<Instant>,
    ) -> Result<(), PollError> {
        let old_timer: Option<TimerHandle>;
        let mut to_wake: Vec<Arc<WaitToken>> = Vec::new();
        {
            let mut state = self.state.lock().expect("poll desc lock poisoned");
            if state.closed {
                return Err(PollError::Closed);
            }
            let now = Instant::now();
            if is_write {
                old_timer = state.write_timer.take();
                state.write_deadline_seq = state.write_deadline_seq.wrapping_add(1);
                let seq = state.write_deadline_seq;
                match deadline {
                    None => {
                        state.write_deadline = None;
                        state.write_timed_out = false;
                    }
                    Some(d) if d <= now => {
                        state.write_deadline = Some(d);
                        state.write_timed_out = true;
                        to_wake.append(&mut state.write_waiters);
                    }
                    Some(d) => {
                        state.write_deadline = Some(d);
                        state.write_timed_out = false;
                        state.write_timer =
                            Some(timer::schedule_poll_deadline(d, self.token, seq, true));
                    }
                }
            } else {
                old_timer = state.read_timer.take();
                state.read_deadline_seq = state.read_deadline_seq.wrapping_add(1);
                let seq = state.read_deadline_seq;
                match deadline {
                    None => {
                        state.read_deadline = None;
                        state.read_timed_out = false;
                    }
                    Some(d) if d <= now => {
                        state.read_deadline = Some(d);
                        state.read_timed_out = true;
                        to_wake.append(&mut state.read_waiters);
                    }
                    Some(d) => {
                        state.read_deadline = Some(d);
                        state.read_timed_out = false;
                        state.read_timer =
                            Some(timer::schedule_poll_deadline(d, self.token, seq, false));
                    }
                }
            }
            self.closed_or_deadline.store(
                state.closed || state.read_deadline.is_some() || state.write_deadline.is_some(),
                Ordering::Release,
            );
        }

        if let Some(old) = old_timer {
            timer::cancel_timer(old);
        }
        wake_all(to_wake, PollWakeReason::Timeout);
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn timer_handle(&self, is_write: bool) -> Option<TimerHandle> {
        let state = self.state.lock().expect("poll desc lock poisoned");
        if is_write {
            state.write_timer
        } else {
            state.read_timer
        }
    }
}

#[inline(never)]
fn take_parked_poll_tag(parked_tok: &Mutex<Option<Arc<WaitToken>>>) -> usize {
    let tok = parked_tok
        .lock()
        .expect("poll tok holder poisoned")
        .take()
        .expect("parked netpoller waiter missing WaitToken");
    tok.tag()
}

fn wake_all(waiters: Vec<Arc<WaitToken>>, reason: PollWakeReason) {
    let mut woken = 0u64;
    for tok in waiters {
        if tok.try_claim() {
            woken += 1;
            tok.wake_with_tag(reason as usize);
        }
    }
    if woken > 0 {
        TOTAL_WAKEUPS.fetch_add(woken, Ordering::Relaxed);
    }
}

fn notify_ready(token: u64, readable: bool, writable: bool) {
    if !readable && !writable {
        return;
    }
    let desc = {
        let reg = registry().lock().expect("poll registry lock poisoned");
        reg.get(token)
    };
    let Some(desc) = desc else {
        return;
    };
    let mut to_wake: Vec<Arc<WaitToken>> = Vec::new();
    {
        let mut state = desc.state.lock().expect("poll desc lock poisoned");
        if readable {
            desc.read_seq.fetch_add(1, Ordering::AcqRel);
            to_wake.append(&mut state.read_waiters);
        }
        if writable {
            desc.write_seq.fetch_add(1, Ordering::AcqRel);
            to_wake.append(&mut state.write_waiters);
        }
    }
    wake_all(to_wake, PollWakeReason::Ready);
}

/// Invoked by `timer.rs` (strictly outside `TIMER_WHEEL` lock) when a socket deadline fires.
pub(crate) fn fire_deadline(token: u64, seq: u64, is_write: bool) {
    let desc = {
        let reg = registry().lock().expect("poll registry lock poisoned");
        reg.get(token)
    };
    let Some(desc) = desc else {
        return;
    };
    let mut to_wake: Vec<Arc<WaitToken>> = Vec::new();
    {
        let mut state = desc.state.lock().expect("poll desc lock poisoned");
        if state.closed {
            return;
        }
        if is_write {
            if state.write_deadline_seq != seq {
                return;
            }
            state.write_timed_out = true;
            state.write_timer = None;
            to_wake.append(&mut state.write_waiters);
        } else {
            if state.read_deadline_seq != seq {
                return;
            }
            state.read_timed_out = true;
            state.read_timer = None;
            to_wake.append(&mut state.read_waiters);
        }
    }
    wake_all(to_wake, PollWakeReason::Timeout);
}

/// Registers a non-blocking OS socket descriptor with the global netpoller.
#[inline(never)]
pub(crate) fn register(fd: RawPollFd) -> io::Result<Arc<PollDesc>> {
    ensure_poller_started()?;
    let desc = {
        let mut reg = registry().lock().expect("poll registry lock poisoned");
        reg.insert_with(|token| Arc::new(PollDesc::new(token)))
    };
    REGISTERED_FDS.fetch_add(1, Ordering::Relaxed);
    TOTAL_REGISTRATIONS.fetch_add(1, Ordering::Relaxed);

    if let Err(err) = backend_register_fd(fd, desc.token) {
        let mut reg = registry().lock().expect("poll registry lock poisoned");
        let _ = reg.remove(desc.token);
        REGISTERED_FDS.fetch_sub(1, Ordering::Relaxed);
        return Err(err);
    }
    Ok(desc)
}

/// Marks `desc` closed, cancels pending deadlines, removes `desc` from the slab (advancing
/// its generation), deregisters `fd` from the OS poller (while `fd` is still open!), and wakes
/// all parked read/write waiters with `PollError::Closed`. Idempotent.
#[inline(never)]
pub(crate) fn deregister_and_close(desc: &Arc<PollDesc>, fd: RawPollFd) {
    let read_timer: Option<TimerHandle>;
    let write_timer: Option<TimerHandle>;
    let mut to_wake: Vec<Arc<WaitToken>> = Vec::new();
    {
        let mut state = desc.state.lock().expect("poll desc lock poisoned");
        if state.closed {
            return;
        }
        state.closed = true;
        desc.closed_or_deadline.store(true, Ordering::Release);
        read_timer = state.read_timer.take();
        write_timer = state.write_timer.take();
        to_wake.append(&mut state.read_waiters);
        to_wake.append(&mut state.write_waiters);
    }

    if let Some(t) = read_timer {
        timer::cancel_timer(t);
    }
    if let Some(t) = write_timer {
        timer::cancel_timer(t);
    }

    let removed = {
        let mut reg = registry().lock().expect("poll registry lock poisoned");
        reg.remove(desc.token).is_some()
    };

    backend_deregister_fd(fd);
    if removed {
        REGISTERED_FDS.fetch_sub(1, Ordering::Relaxed);
    }
    wake_all(to_wake, PollWakeReason::Closed);
}

// ============================================================================
// OS Backend 1: Linux `epoll` + `eventfd`
// ============================================================================

#[cfg(target_os = "linux")]
mod backend {
    use std::io;
    use std::sync::OnceLock;
    use std::sync::atomic::Ordering;
    use std::thread;

    use super::{POLLER_THREADS, RawPollFd, TOTAL_POLLS, WAKEUP_TOKEN, notify_ready};

    struct EpollPoller {
        epfd: libc::c_int,
        #[allow(dead_code)]
        wake_fd: libc::c_int,
    }

    static POLLER: OnceLock<EpollPoller> = OnceLock::new();

    #[inline(never)]
    pub(super) fn ensure_started() -> io::Result<()> {
        if POLLER.get().is_some() {
            return Ok(());
        }
        // SAFETY: `epoll_create1` with `EPOLL_CLOEXEC` is thread-safe.
        let epfd = unsafe { libc::epoll_create1(libc::EPOLL_CLOEXEC) };
        if epfd < 0 {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: `eventfd` with `EFD_NONBLOCK | EFD_CLOEXEC`.
        let wake_fd = unsafe { libc::eventfd(0, libc::EFD_NONBLOCK | libc::EFD_CLOEXEC) };
        if wake_fd < 0 {
            let err = io::Error::last_os_error();
            unsafe {
                libc::close(epfd);
            }
            return Err(err);
        }

        let mut wake_ev = libc::epoll_event {
            events: (libc::EPOLLIN | libc::EPOLLET) as u32,
            u64: WAKEUP_TOKEN,
        };
        let rc = unsafe { libc::epoll_ctl(epfd, libc::EPOLL_CTL_ADD, wake_fd, &mut wake_ev) };
        if rc != 0 {
            let err = io::Error::last_os_error();
            unsafe {
                libc::close(wake_fd);
                libc::close(epfd);
            }
            return Err(err);
        }

        if POLLER.set(EpollPoller { epfd, wake_fd }).is_ok() {
            POLLER_THREADS.store(1, Ordering::Relaxed);
            thread::Builder::new()
                .name("mink-netpoller".to_owned())
                .spawn(move || epoll_loop(epfd, wake_fd))
                .expect("failed to spawn mink-netpoller thread");
        } else {
            // Another thread won initialization; close our duplicate fds cleanly.
            unsafe {
                libc::close(wake_fd);
                libc::close(epfd);
            }
        }
        Ok(())
    }

    #[inline(never)]
    pub(super) fn register_fd(fd: RawPollFd, token: u64) -> io::Result<()> {
        let epfd = POLLER.get().expect("netpoller initialized").epfd;
        let mut ev = libc::epoll_event {
            events: (libc::EPOLLIN | libc::EPOLLOUT | libc::EPOLLRDHUP | libc::EPOLLET) as u32,
            u64: token,
        };
        let rc = unsafe { libc::epoll_ctl(epfd, libc::EPOLL_CTL_ADD, fd, &mut ev) };
        if rc != 0 {
            Err(io::Error::last_os_error())
        } else {
            Ok(())
        }
    }

    pub(super) fn deregister_fd(fd: RawPollFd) {
        if let Some(p) = POLLER.get() {
            let mut ev = libc::epoll_event { events: 0, u64: 0 };
            // Ignore ENOENT / EBADF if kernel already removed fd.
            unsafe {
                let _ = libc::epoll_ctl(p.epfd, libc::EPOLL_CTL_DEL, fd, &mut ev);
            }
        }
    }

    #[inline]
    pub(super) fn on_waiter_parked() {}

    fn epoll_loop(epfd: libc::c_int, wake_fd: libc::c_int) {
        let mut events = [libc::epoll_event { events: 0, u64: 0 }; 128];
        let read_mask = (libc::EPOLLIN | libc::EPOLLRDHUP | libc::EPOLLHUP | libc::EPOLLERR) as u32;
        let write_mask = (libc::EPOLLOUT | libc::EPOLLHUP | libc::EPOLLERR) as u32;

        loop {
            let n = unsafe { libc::epoll_wait(epfd, events.as_mut_ptr(), events.len() as i32, -1) };
            if n < 0 {
                let err = io::Error::last_os_error();
                if err.kind() == io::ErrorKind::Interrupted {
                    continue;
                }
                thread::sleep(std::time::Duration::from_millis(1));
                continue;
            }
            TOTAL_POLLS.fetch_add(1, Ordering::Relaxed);
            for ev in &events[..(n as usize)] {
                let token = ev.u64;
                if token == WAKEUP_TOKEN {
                    let mut buf: u64 = 0;
                    unsafe {
                        let _ = libc::read(
                            wake_fd,
                            (&mut buf as *mut u64).cast(),
                            std::mem::size_of::<u64>(),
                        );
                    }
                    continue;
                }
                let readable = (ev.events & read_mask) != 0;
                let writable = (ev.events & write_mask) != 0;
                notify_ready(token, readable, writable);
            }
        }
    }
}

// ============================================================================
// OS Backend 2: macOS / BSD `kqueue` + `EVFILT_USER`
// ============================================================================

#[cfg(any(
    target_os = "macos",
    target_os = "freebsd",
    target_os = "openbsd",
    target_os = "dragonfly"
))]
mod backend {
    use std::ffi::c_void;
    use std::io;
    use std::ptr;
    use std::sync::OnceLock;
    use std::sync::atomic::Ordering;
    use std::thread;

    use super::{POLLER_THREADS, RawPollFd, TOTAL_POLLS, WAKEUP_TOKEN, notify_ready};

    struct KqueuePoller {
        kq: libc::c_int,
    }

    static POLLER: OnceLock<KqueuePoller> = OnceLock::new();

    #[inline(never)]
    pub(super) fn ensure_started() -> io::Result<()> {
        if POLLER.get().is_some() {
            return Ok(());
        }
        let kq = unsafe { libc::kqueue() };
        if kq < 0 {
            return Err(io::Error::last_os_error());
        }
        unsafe {
            let _ = libc::fcntl(kq, libc::F_SETFD, libc::FD_CLOEXEC);
        }
        let mut wake_ev: libc::kevent = unsafe { std::mem::zeroed() };
        wake_ev.ident = WAKEUP_TOKEN as usize;
        wake_ev.filter = libc::EVFILT_USER;
        wake_ev.flags = libc::EV_ADD | libc::EV_CLEAR;
        let rc = unsafe { libc::kevent(kq, &wake_ev, 1, ptr::null_mut(), 0, ptr::null()) };
        if rc < 0 {
            let err = io::Error::last_os_error();
            unsafe {
                libc::close(kq);
            }
            return Err(err);
        }

        if POLLER.set(KqueuePoller { kq }).is_ok() {
            POLLER_THREADS.store(1, Ordering::Relaxed);
            thread::Builder::new()
                .name("mink-netpoller".to_owned())
                .spawn(move || kqueue_loop(kq))
                .expect("failed to spawn mink-netpoller thread");
        } else {
            unsafe {
                libc::close(kq);
            }
        }
        Ok(())
    }

    #[inline(never)]
    pub(super) fn register_fd(fd: RawPollFd, token: u64) -> io::Result<()> {
        let kq = POLLER.get().expect("netpoller initialized").kq;
        let mut changes: [libc::kevent; 2] = unsafe { std::mem::zeroed() };
        changes[0].ident = fd as usize;
        changes[0].filter = libc::EVFILT_READ;
        changes[0].flags = libc::EV_ADD | libc::EV_CLEAR;
        changes[0].udata = token as *mut c_void;

        changes[1].ident = fd as usize;
        changes[1].filter = libc::EVFILT_WRITE;
        changes[1].flags = libc::EV_ADD | libc::EV_CLEAR;
        changes[1].udata = token as *mut c_void;

        let rc = unsafe { libc::kevent(kq, changes.as_ptr(), 2, ptr::null_mut(), 0, ptr::null()) };
        if rc < 0 {
            Err(io::Error::last_os_error())
        } else {
            Ok(())
        }
    }

    pub(super) fn deregister_fd(fd: RawPollFd) {
        if let Some(p) = POLLER.get() {
            let mut changes: [libc::kevent; 2] = unsafe { std::mem::zeroed() };
            changes[0].ident = fd as usize;
            changes[0].filter = libc::EVFILT_READ;
            changes[0].flags = libc::EV_DELETE;
            changes[1].ident = fd as usize;
            changes[1].filter = libc::EVFILT_WRITE;
            changes[1].flags = libc::EV_DELETE;
            unsafe {
                let _ = libc::kevent(p.kq, changes.as_ptr(), 2, ptr::null_mut(), 0, ptr::null());
            }
        }
    }

    #[inline]
    pub(super) fn on_waiter_parked() {}

    fn kqueue_loop(kq: libc::c_int) {
        let mut events: [libc::kevent; 128] = unsafe { std::mem::zeroed() };
        loop {
            let n = unsafe {
                libc::kevent(
                    kq,
                    ptr::null(),
                    0,
                    events.as_mut_ptr(),
                    events.len() as i32,
                    ptr::null(),
                )
            };
            if n < 0 {
                let err = io::Error::last_os_error();
                if err.kind() == io::ErrorKind::Interrupted {
                    continue;
                }
                thread::sleep(std::time::Duration::from_millis(1));
                continue;
            }
            TOTAL_POLLS.fetch_add(1, Ordering::Relaxed);
            for ev in &events[..(n as usize)] {
                if ev.filter == libc::EVFILT_USER {
                    continue;
                }
                let token = ev.udata as u64;
                let is_eof_or_err = (ev.flags & (libc::EV_EOF | libc::EV_ERROR)) != 0;
                let readable = ev.filter == libc::EVFILT_READ || is_eof_or_err;
                let writable = ev.filter == libc::EVFILT_WRITE || is_eof_or_err;
                notify_ready(token, readable, writable);
            }
        }
    }
}

// ============================================================================
// OS Backend 3: Portable Fallback (Windows & other non-epoll/kqueue OSes)
// ============================================================================

#[cfg(not(any(
    target_os = "linux",
    target_os = "macos",
    target_os = "freebsd",
    target_os = "openbsd",
    target_os = "dragonfly"
)))]
mod backend {
    use std::io;
    use std::sync::atomic::Ordering;
    use std::sync::{Arc, Condvar, Mutex, OnceLock};
    use std::thread;
    use std::time::Duration;

    use super::{POLLER_THREADS, PollWakeReason, RawPollFd, TOTAL_POLLS, registry, wake_all};

    static WAKE: OnceLock<Arc<(Mutex<bool>, Condvar)>> = OnceLock::new();

    #[inline(never)]
    pub(super) fn ensure_started() -> io::Result<()> {
        WAKE.get_or_init(|| {
            let pair = Arc::new((Mutex::new(false), Condvar::new()));
            let bg = Arc::clone(&pair);
            POLLER_THREADS.store(1, Ordering::Relaxed);
            thread::Builder::new()
                .name("mink-netpoller".to_owned())
                .spawn(move || fallback_loop(bg))
                .expect("failed to spawn mink-netpoller fallback thread");
            pair
        });
        Ok(())
    }

    #[inline(never)]
    pub(super) fn register_fd(_fd: RawPollFd, _token: u64) -> io::Result<()> {
        Ok(())
    }

    pub(super) fn deregister_fd(_fd: RawPollFd) {}

    #[inline(never)]
    pub(super) fn on_waiter_parked() {
        if let Some(pair) = WAKE.get() {
            let (lock, cv) = &**pair;
            let mut active = lock.lock().expect("fallback poller lock poisoned");
            *active = true;
            cv.notify_one();
        }
    }

    fn fallback_loop(pair: Arc<(Mutex<bool>, Condvar)>) {
        let (lock, cv) = &*pair;
        loop {
            {
                let mut active = lock.lock().expect("fallback poller lock poisoned");
                while !*active {
                    active = cv.wait(active).expect("fallback poller condvar failed");
                }
                *active = false;
            }
            thread::sleep(Duration::from_millis(1));
            TOTAL_POLLS.fetch_add(1, Ordering::Relaxed);
            let descs = {
                let reg = registry().lock().expect("poll registry lock poisoned");
                reg.snapshot_all()
            };
            let mut any_woken = false;
            for desc in descs {
                let mut to_wake = Vec::new();
                {
                    let mut st = desc.state.lock().expect("poll desc lock poisoned");
                    if !st.read_waiters.is_empty() {
                        desc.read_seq.fetch_add(1, Ordering::AcqRel);
                        to_wake.append(&mut st.read_waiters);
                    }
                    if !st.write_waiters.is_empty() {
                        desc.write_seq.fetch_add(1, Ordering::AcqRel);
                        to_wake.append(&mut st.write_waiters);
                    }
                }
                if !to_wake.is_empty() {
                    any_woken = true;
                    wake_all(to_wake, PollWakeReason::Ready);
                }
            }
            if any_woken {
                let mut active = lock.lock().expect("fallback poller lock poisoned");
                *active = true;
            }
        }
    }
}

fn ensure_poller_started() -> io::Result<()> {
    backend::ensure_started()
}

fn backend_register_fd(fd: RawPollFd, token: u64) -> io::Result<()> {
    backend::register_fd(fd, token)
}

fn backend_deregister_fd(fd: RawPollFd) {
    backend::deregister_fd(fd)
}

fn backend_on_waiter_parked() {
    backend::on_waiter_parked()
}
