//! Typed Go-style channels (`chan T`) and fair multi-channel `select` for the Mink runtime.
//!
//! Supports unbuffered (rendezvous) and buffered channels, `close(ch)` broadcast wakeups,
//! exact GC tracing of buffered elements and waiting values, hybrid write barriers,
//! goroutine-native parking (never blocking an `M` worker OS thread), external OS thread
//! interop (for `main()` / JIT tests), and deadlock-free canonical-lock-order `select`.

use std::collections::VecDeque;
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};

use crate::gc::{self, maybe_trigger_gc_on_alloc, mink_rt_write_barrier_range};
use crate::heap::{CustomGcObj, global_heap, trace_bitmap};
use crate::mink_rt_panic;
use crate::sched::{self, Goroutine};

/// Kind of `select` branch passed by compiled Mink code.
pub const SELECT_RECV: u8 = 0;
pub const SELECT_SEND: u8 = 1;

/// C-ABI descriptor for one non-default branch in a `select` statement.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct MinkSelectCase {
    pub kind: u8,
    pub ch: *mut u8,
    /// For send: pointer to value to send. For recv: pointer to destination buffer for received value.
    pub val_ptr: *mut u8,
    /// For recv: pointer to `u8` receiving `1` if a value was received or `0` if channel was closed.
    pub ok_out: *mut u8,
}

/// Shared wakeup token for a single blocked channel operation or multi-channel `select`.
struct WaitToken {
    /// Atomically claimed so at most ONE channel/partner wakes this waiter (essential for `select`).
    claimed: AtomicBool,
    kind: WaiterKind,
    /// Set by the winning channel before waking: winning case index (0 for single-chan ops).
    winning_case: Mutex<Option<usize>>,
    /// Set for recv ops: `true` if a value was transferred, `false` if woken by `close(ch)`.
    recv_ok: AtomicBool,
    /// Set if a blocked sender was woken because the channel was closed (must panic!).
    closed_send_panic: AtomicBool,
}

enum WaiterKind {
    Goroutine(*mut Goroutine),
    OsThread(Arc<(Mutex<bool>, Condvar)>),
}

// SAFETY: `Goroutine` pointer handoff is synchronized through `claimed` and `sched::park_current`.
unsafe impl Send for WaitToken {}
unsafe impl Sync for WaitToken {}

impl WaitToken {
    fn new_goroutine(g: *mut Goroutine) -> Arc<Self> {
        Arc::new(Self {
            claimed: AtomicBool::new(false),
            kind: WaiterKind::Goroutine(g),
            winning_case: Mutex::new(None),
            recv_ok: AtomicBool::new(false),
            closed_send_panic: AtomicBool::new(false),
        })
    }

    fn new_os_thread() -> (Arc<Self>, Arc<(Mutex<bool>, Condvar)>) {
        let sync = Arc::new((Mutex::new(false), Condvar::new()));
        let tok = Arc::new(Self {
            claimed: AtomicBool::new(false),
            kind: WaiterKind::OsThread(Arc::clone(&sync)),
            winning_case: Mutex::new(None),
            recv_ok: AtomicBool::new(false),
            closed_send_panic: AtomicBool::new(false),
        });
        (tok, sync)
    }

    /// Attempts to claim exclusive ownership of waking this waiter.
    fn try_claim(&self) -> bool {
        self.claimed
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
    }

    fn wake(&self, case_idx: usize, recv_ok: bool, send_panic: bool) {
        self.recv_ok.store(recv_ok, Ordering::Release);
        self.closed_send_panic.store(send_panic, Ordering::Release);
        *self
            .winning_case
            .lock()
            .expect("winning_case lock poisoned") = Some(case_idx);
        match &self.kind {
            WaiterKind::Goroutine(g) => sched::schedule_goroutine(*g),
            WaiterKind::OsThread(sync) => {
                let (lock, cv) = &**sync;
                let mut done = lock.lock().expect("os waiter lock poisoned");
                *done = true;
                cv.notify_one();
            }
        }
    }
}

struct ChanWaiter {
    token: Arc<WaitToken>,
    case_idx: usize,
    val_ptr: *mut u8,
    ok_out: *mut u8,
}

// SAFETY: Waiter pointers point into the blocked goroutine/thread's live stack frame.
unsafe impl Send for ChanWaiter {}

struct ChanInner {
    elem_size: usize,
    elem_ptr_bitmap: u64,
    cap: usize,
    buf: Vec<u8>,
    head: usize,
    count: usize,
    closed: bool,
    sendq: VecDeque<ChanWaiter>,
    recvq: VecDeque<ChanWaiter>,
}

impl ChanInner {
    fn new(elem_size: usize, cap: usize, elem_ptr_bitmap: u64) -> Self {
        let stride = elem_size.max(1);
        Self {
            elem_size,
            elem_ptr_bitmap,
            cap,
            buf: vec![0u8; cap * stride],
            head: 0,
            count: 0,
            closed: false,
            sendq: VecDeque::new(),
            recvq: VecDeque::new(),
        }
    }

    fn slot_ptr(&self, idx: usize) -> *const u8 {
        let stride = self.elem_size.max(1);
        unsafe { self.buf.as_ptr().add(idx * stride) }
    }

    fn slot_mut_ptr(&mut self, idx: usize) -> *mut u8 {
        let stride = self.elem_size.max(1);
        unsafe { self.buf.as_mut_ptr().add(idx * stride) }
    }

    unsafe fn push_buf(&mut self, src: *const u8) {
        let tail = (self.head + self.count) % self.cap;
        if self.elem_size > 0 {
            let dst = self.slot_mut_ptr(tail);
            unsafe {
                mink_rt_write_barrier_range(ptr::null(), src, self.elem_size, self.elem_ptr_bitmap);
                ptr::copy_nonoverlapping(src, dst, self.elem_size);
            }
        }
        self.count += 1;
    }

    unsafe fn pop_buf(&mut self, dst: *mut u8) {
        let idx = self.head;
        if self.elem_size > 0 {
            let src = self.slot_ptr(idx);
            unsafe {
                ptr::copy_nonoverlapping(src, dst, self.elem_size);
                // Yuasa barrier before zeroing slot.
                mink_rt_write_barrier_range(src, ptr::null(), self.elem_size, self.elem_ptr_bitmap);
                ptr::write_bytes(self.slot_mut_ptr(idx), 0, self.elem_size);
            }
        }
        self.head = (self.head + 1) % self.cap;
        self.count -= 1;
    }

    fn pop_live_recv(&mut self) -> Option<ChanWaiter> {
        while let Some(w) = self.recvq.pop_front() {
            if w.token.try_claim() {
                return Some(w);
            }
        }
        None
    }

    fn pop_live_send(&mut self) -> Option<ChanWaiter> {
        while let Some(w) = self.sendq.pop_front() {
            if w.token.try_claim() {
                return Some(w);
            }
        }
        None
    }

    /// Tries to complete a send without blocking. Returns `Ok(true)` if sent,
    /// `Ok(false)` if would block, or `Err(())` if channel is closed.
    unsafe fn try_send(&mut self, val_ptr: *const u8) -> Result<bool, ()> {
        if self.closed {
            return Err(());
        }
        if let Some(recv_w) = self.pop_live_recv() {
            if self.elem_size > 0 && !recv_w.val_ptr.is_null() {
                unsafe {
                    mink_rt_write_barrier_range(
                        ptr::null(),
                        val_ptr,
                        self.elem_size,
                        self.elem_ptr_bitmap,
                    );
                    ptr::copy_nonoverlapping(val_ptr, recv_w.val_ptr, self.elem_size);
                }
            }
            if !recv_w.ok_out.is_null() {
                unsafe { *recv_w.ok_out = 1 };
            }
            recv_w.token.wake(recv_w.case_idx, true, false);
            return Ok(true);
        }
        if self.count < self.cap {
            unsafe { self.push_buf(val_ptr) };
            return Ok(true);
        }
        Ok(false)
    }

    /// Tries to complete a receive without blocking.
    /// Returns `Some(true)` if a value was received, `Some(false)` if closed & drained,
    /// or `None` if would block.
    unsafe fn try_recv(&mut self, dst_ptr: *mut u8) -> Option<bool> {
        if self.count > 0 {
            if !dst_ptr.is_null() {
                unsafe { self.pop_buf(dst_ptr) };
            } else {
                // Discard value while maintaining ring head/count and Yuasa barrier.
                let idx = self.head;
                if self.elem_size > 0 {
                    let src = self.slot_ptr(idx);
                    unsafe {
                        mink_rt_write_barrier_range(
                            src,
                            ptr::null(),
                            self.elem_size,
                            self.elem_ptr_bitmap,
                        );
                        ptr::write_bytes(self.slot_mut_ptr(idx), 0, self.elem_size);
                    }
                }
                self.head = (self.head + 1) % self.cap;
                self.count -= 1;
            }
            // If a sender was waiting on this full buffered channel, pull its item into the buffer.
            if let Some(send_w) = self.pop_live_send() {
                unsafe { self.push_buf(send_w.val_ptr) };
                send_w.token.wake(send_w.case_idx, true, false);
            }
            return Some(true);
        }
        if let Some(send_w) = self.pop_live_send() {
            if self.elem_size > 0 && !dst_ptr.is_null() {
                unsafe {
                    mink_rt_write_barrier_range(
                        ptr::null(),
                        send_w.val_ptr,
                        self.elem_size,
                        self.elem_ptr_bitmap,
                    );
                    ptr::copy_nonoverlapping(send_w.val_ptr, dst_ptr, self.elem_size);
                }
            }
            send_w.token.wake(send_w.case_idx, true, false);
            return Some(true);
        }
        if self.closed {
            return Some(false);
        }
        None
    }

    fn trace(&self, out_ptrs: &mut Vec<usize>) {
        if self.elem_ptr_bitmap == 0 || self.elem_size == 0 {
            return;
        }
        for i in 0..self.count {
            let slot = (self.head + i) % self.cap;
            trace_bitmap(
                self.slot_ptr(slot) as usize,
                self.elem_size,
                self.elem_ptr_bitmap,
                out_ptrs,
            );
        }
        for w in &self.sendq {
            if !w.val_ptr.is_null() {
                trace_bitmap(
                    w.val_ptr as usize,
                    self.elem_size,
                    self.elem_ptr_bitmap,
                    out_ptrs,
                );
            }
        }
    }
}

struct MinkChan {
    inner: Mutex<ChanInner>,
}

unsafe fn trace_mink_chan(ptr: *mut u8, out_ptrs: &mut Vec<usize>) {
    let ch = unsafe { &*(ptr as *const MinkChan) };
    if let Ok(guard) = ch.inner.try_lock() {
        guard.trace(out_ptrs);
    }
}

unsafe fn drop_mink_chan(ptr: *mut u8) {
    let _ = unsafe { Box::from_raw(ptr as *mut MinkChan) };
}

fn panic_closed_send() -> ! {
    let msg = b"send on closed channel";
    unsafe { mink_rt_panic(msg.as_ptr(), msg.len()) }
}

fn panic_closed_close() -> ! {
    let msg = b"close of closed channel";
    unsafe { mink_rt_panic(msg.as_ptr(), msg.len()) }
}

fn wait_os_thread(sync: &(Mutex<bool>, Condvar)) {
    let was_active = gc::is_mutator_active();
    if was_active {
        gc::leave_mutator();
    }
    let (lock, cv) = sync;
    let mut done = lock.lock().expect("os wait lock poisoned");
    while !*done {
        done = cv.wait(done).expect("os wait condvar failed");
    }
    drop(done);
    if was_active {
        gc::enter_mutator();
    }
}

/// Allocates a new GC-managed Mink channel (`make(chan T)` or `make(chan T, cap)`).
#[unsafe(no_mangle)]
pub extern "C" fn mink_rt_chan_new(elem_size: i64, cap: i64, elem_ptr_bitmap: u64) -> *mut u8 {
    if cap < 0 {
        let msg = b"negative channel capacity in make";
        unsafe { mink_rt_panic(msg.as_ptr(), msg.len()) };
    }
    maybe_trigger_gc_on_alloc();
    let esize = elem_size.max(0) as usize;
    let c = cap as usize;
    let ch = Box::new(MinkChan {
        inner: Mutex::new(ChanInner::new(esize, c, elem_ptr_bitmap)),
    });
    let raw = Box::into_raw(ch) as *mut u8;
    let approx = std::mem::size_of::<MinkChan>() + c * esize.max(1);
    {
        let mut heap = global_heap().lock().expect("mink heap lock poisoned");
        heap.register_custom(CustomGcObj {
            ptr: raw,
            approx_bytes: approx,
            marked: false,
            trace_fn: trace_mink_chan,
            drop_fn: drop_mink_chan,
        });
    }
    raw
}

/// Returns the number of elements currently queued in `ch`'s buffer (`len(ch)`).
///
/// # Safety
/// `ch` must be a valid pointer returned by [`mink_rt_chan_new`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mink_rt_chan_len(ch: *const u8) -> i64 {
    if ch.is_null() {
        return 0;
    }
    let c = unsafe { &*(ch as *const MinkChan) };
    let guard = c.inner.lock().expect("chan lock poisoned");
    guard.count as i64
}

/// Returns the buffer capacity of `ch` (`cap(ch)`).
///
/// # Safety
/// `ch` must be a valid pointer returned by [`mink_rt_chan_new`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mink_rt_chan_cap(ch: *const u8) -> i64 {
    if ch.is_null() {
        return 0;
    }
    let c = unsafe { &*(ch as *const MinkChan) };
    let guard = c.inner.lock().expect("chan lock poisoned");
    guard.cap as i64
}

/// Sends the element at `val_ptr` onto `ch` (`ch <- val`), blocking until a receiver or buffer
/// slot is available. Panics if `ch` is closed.
///
/// # Safety
/// `ch` must be a valid channel handle and `val_ptr` must be readable for `elem_size` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mink_rt_chan_send(ch: *mut u8, val_ptr: *const u8) {
    let c = unsafe { &*(ch as *const MinkChan) };

    // Fast path: try immediate send without parking.
    {
        let mut guard = c.inner.lock().expect("chan lock poisoned");
        match unsafe { guard.try_send(val_ptr) } {
            Ok(true) => return,
            Err(()) => {
                drop(guard);
                panic_closed_send();
            }
            Ok(false) => {}
        }
    }

    if sched::is_on_goroutine() {
        let ch_addr = ch as usize;
        let val_addr = val_ptr as usize;
        let send_panic = Arc::new(AtomicBool::new(false));
        let send_panic_cb = Arc::clone(&send_panic);
        sched::park_current(Box::new(move |g_ptr| {
            let ch_ref = unsafe { &*(ch_addr as *const MinkChan) };
            let mut guard = ch_ref.inner.lock().expect("chan lock poisoned");
            match unsafe { guard.try_send(val_addr as *const u8) } {
                Ok(true) => {
                    drop(guard);
                    sched::schedule_goroutine(g_ptr);
                }
                Err(()) => {
                    send_panic_cb.store(true, Ordering::Release);
                    drop(guard);
                    sched::schedule_goroutine(g_ptr);
                }
                Ok(false) => {
                    let tok = WaitToken::new_goroutine(g_ptr);
                    guard.sendq.push_back(ChanWaiter {
                        token: tok,
                        case_idx: 0,
                        val_ptr: val_addr as *mut u8,
                        ok_out: ptr::null_mut(),
                    });
                }
            }
        }));
        if send_panic.load(Ordering::Acquire) {
            panic_closed_send();
        }
    } else {
        let (tok, sync) = WaitToken::new_os_thread();
        {
            let mut guard = c.inner.lock().expect("chan lock poisoned");
            match unsafe { guard.try_send(val_ptr) } {
                Ok(true) => return,
                Err(()) => {
                    drop(guard);
                    panic_closed_send();
                }
                Ok(false) => {
                    guard.sendq.push_back(ChanWaiter {
                        token: Arc::clone(&tok),
                        case_idx: 0,
                        val_ptr: val_ptr as *mut u8,
                        ok_out: ptr::null_mut(),
                    });
                }
            }
        }
        wait_os_thread(&sync);
        if tok.closed_send_panic.load(Ordering::Acquire) {
            panic_closed_send();
        }
    }
}

/// Receives an element from `ch` into `dst_ptr` (`<-ch`).
/// Returns `1` (`Some(v)`) if a value was received, or `0` (`None`) if `ch` is closed and drained.
///
/// # Safety
/// `ch` must be a valid channel handle and `dst_ptr` must be writable for `elem_size` bytes
/// (or null to discard).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mink_rt_chan_recv(ch: *mut u8, dst_ptr: *mut u8) -> u8 {
    let c = unsafe { &*(ch as *const MinkChan) };

    // Fast path: try immediate receive.
    {
        let mut guard = c.inner.lock().expect("chan lock poisoned");
        if let Some(ok) = unsafe { guard.try_recv(dst_ptr) } {
            return u8::from(ok);
        }
    }

    if sched::is_on_goroutine() {
        let ch_addr = ch as usize;
        let dst_addr = dst_ptr as usize;
        let mut ok_flag: u8 = 0;
        let ok_addr = (&mut ok_flag as *mut u8) as usize;
        sched::park_current(Box::new(move |g_ptr| {
            let ch_ref = unsafe { &*(ch_addr as *const MinkChan) };
            let mut guard = ch_ref.inner.lock().expect("chan lock poisoned");
            if let Some(ok) = unsafe { guard.try_recv(dst_addr as *mut u8) } {
                unsafe { *(ok_addr as *mut u8) = u8::from(ok) };
                drop(guard);
                sched::schedule_goroutine(g_ptr);
            } else {
                let tok = WaitToken::new_goroutine(g_ptr);
                guard.recvq.push_back(ChanWaiter {
                    token: tok,
                    case_idx: 0,
                    val_ptr: dst_addr as *mut u8,
                    ok_out: ok_addr as *mut u8,
                });
            }
        }));
        ok_flag
    } else {
        let (tok, sync) = WaitToken::new_os_thread();
        let mut ok_flag: u8 = 0;
        {
            let mut guard = c.inner.lock().expect("chan lock poisoned");
            if let Some(ok) = unsafe { guard.try_recv(dst_ptr) } {
                return u8::from(ok);
            }
            guard.recvq.push_back(ChanWaiter {
                token: Arc::clone(&tok),
                case_idx: 0,
                val_ptr: dst_ptr,
                ok_out: &mut ok_flag as *mut u8,
            });
        }
        wait_os_thread(&sync);
        u8::from(tok.recv_ok.load(Ordering::Acquire))
    }
}

/// Closes `ch`, waking all blocked receivers with `None` (`ok = 0`) and panicking any blocked
/// senders. Panics if `ch` is already closed.
///
/// # Safety
/// `ch` must be a valid channel handle returned by [`mink_rt_chan_new`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mink_rt_chan_close(ch: *mut u8) {
    let c = unsafe { &*(ch as *const MinkChan) };
    let mut wake_recvs = Vec::new();
    let mut wake_sends = Vec::new();
    {
        let mut guard = c.inner.lock().expect("chan lock poisoned");
        if guard.closed {
            drop(guard);
            panic_closed_close();
        }
        guard.closed = true;
        while let Some(w) = guard.pop_live_recv() {
            wake_recvs.push(w);
        }
        while let Some(w) = guard.pop_live_send() {
            wake_sends.push(w);
        }
    }
    for w in wake_recvs {
        if !w.ok_out.is_null() {
            unsafe { *w.ok_out = 0 };
        }
        w.token.wake(w.case_idx, false, false);
    }
    for w in wake_sends {
        w.token.wake(w.case_idx, false, true);
    }
}

static SELECT_RNG: AtomicU64 = AtomicU64::new(0x1234_5678_9abc_def0);

fn next_select_seed() -> u64 {
    let mut s = SELECT_RNG.fetch_add(0x9e37_79b9_7f4a_7c15, Ordering::Relaxed);
    sched::xorshift64(&mut s)
}

/// Locks all unique channels in `cases` in canonical pointer-address order (deadlock-free!),
/// polls cases in fair pseudo-random order, and returns `Some(winning_case_idx)` if one is ready,
/// or executes `on_none_ready` while still holding all channel locks.
fn select_with_sorted_locks<R>(
    cases: &[MinkSelectCase],
    on_none_ready: impl FnOnce(&mut [(usize, std::sync::MutexGuard<'_, ChanInner>)]) -> R,
) -> Result<usize, R> {
    let mut unique_addrs: Vec<usize> = cases.iter().map(|c| c.ch as usize).collect();
    unique_addrs.sort_unstable();
    unique_addrs.dedup();

    let mut guards: Vec<(usize, std::sync::MutexGuard<'_, ChanInner>)> =
        Vec::with_capacity(unique_addrs.len());
    for addr in unique_addrs {
        let ch_ref = unsafe { &*(addr as *const MinkChan) };
        guards.push((addr, ch_ref.inner.lock().expect("chan lock poisoned")));
    }

    // Build randomized permutation of `0..cases.len()` for fair tie-breaking.
    let mut order: Vec<usize> = (0..cases.len()).collect();
    let mut seed = next_select_seed();
    for i in (1..order.len()).rev() {
        let j = (sched::xorshift64(&mut seed) as usize) % (i + 1);
        order.swap(i, j);
    }

    for &idx in &order {
        let c = &cases[idx];
        let g_pos = guards
            .binary_search_by_key(&(c.ch as usize), |&(addr, _)| addr)
            .expect("channel guard must exist");
        let inner = &mut guards[g_pos].1;
        match c.kind {
            SELECT_RECV => {
                if let Some(ok) = unsafe { inner.try_recv(c.val_ptr) } {
                    if !c.ok_out.is_null() {
                        unsafe { *c.ok_out = u8::from(ok) };
                    }
                    return Ok(idx);
                }
            }
            SELECT_SEND => match unsafe { inner.try_send(c.val_ptr) } {
                Ok(true) => return Ok(idx),
                Err(()) => {
                    drop(guards);
                    panic_closed_send();
                }
                Ok(false) => {}
            },
            _ => unreachable!("invalid select case kind"),
        }
    }

    Err(on_none_ready(&mut guards))
}

fn cleanup_select_waiters(cases: &[MinkSelectCase], token: &Arc<WaitToken>) {
    let mut unique_addrs: Vec<usize> = cases.iter().map(|c| c.ch as usize).collect();
    unique_addrs.sort_unstable();
    unique_addrs.dedup();
    for addr in unique_addrs {
        let ch_ref = unsafe { &*(addr as *const MinkChan) };
        let mut guard = ch_ref.inner.lock().expect("chan lock poisoned");
        guard.recvq.retain(|w| !Arc::ptr_eq(&w.token, token));
        guard.sendq.retain(|w| !Arc::ptr_eq(&w.token, token));
    }
}

/// Executes a Go-style `select` across `num_cases` channel send/receive branches.
///
/// Returns the winning case index (`0..num_cases`), or `-1` when `has_default != 0` and no case
/// was immediately ready.
///
/// # Safety
/// `cases_ptr` must point to `num_cases` valid [`MinkSelectCase`] descriptors.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mink_rt_select(
    cases_ptr: *const MinkSelectCase,
    num_cases: usize,
    has_default: u8,
) -> i64 {
    if num_cases == 0 {
        if has_default != 0 {
            return -1;
        }
        // Empty `select {}` blocks forever, matching Go.
        loop {
            gc::mink_rt_gc_safepoint();
            std::thread::sleep(std::time::Duration::from_secs(3600));
        }
    }

    let cases: Vec<MinkSelectCase> =
        unsafe { std::slice::from_raw_parts(cases_ptr, num_cases) }.to_vec();

    // Fast path: non-blocking poll across all cases in canonical lock order.
    if let Ok(winner) = select_with_sorted_locks(&cases, |_| ()) {
        return winner as i64;
    }
    if has_default != 0 {
        return -1;
    }

    // Blocking path: register a shared `WaitToken` across every case.
    if sched::is_on_goroutine() {
        type SelectParkResult = Option<(usize, bool, Arc<WaitToken>)>;
        let result_holder: Arc<Mutex<SelectParkResult>> = Arc::new(Mutex::new(None));
        let holder_cb = Arc::clone(&result_holder);
        let cases_cb = cases.clone();

        // Wrap `cases_cb` with raw addresses (`usize`) so the closure is cleanly `Send`.
        let raw_cases: Vec<(u8, usize, usize, usize)> = cases_cb
            .iter()
            .map(|c| (c.kind, c.ch as usize, c.val_ptr as usize, c.ok_out as usize))
            .collect();

        sched::park_current(Box::new(move |g_ptr| {
            let rebuilt: Vec<MinkSelectCase> = raw_cases
                .iter()
                .map(|&(kind, ch, val_ptr, ok_out)| MinkSelectCase {
                    kind,
                    ch: ch as *mut u8,
                    val_ptr: val_ptr as *mut u8,
                    ok_out: ok_out as *mut u8,
                })
                .collect();
            let tok = WaitToken::new_goroutine(g_ptr);
            let res = select_with_sorted_locks(&rebuilt, |guards| {
                for (idx, c) in rebuilt.iter().enumerate() {
                    let g_pos = guards
                        .binary_search_by_key(&(c.ch as usize), |&(addr, _)| addr)
                        .expect("channel guard must exist");
                    let inner = &mut guards[g_pos].1;
                    let waiter = ChanWaiter {
                        token: Arc::clone(&tok),
                        case_idx: idx,
                        val_ptr: c.val_ptr,
                        ok_out: c.ok_out,
                    };
                    if c.kind == SELECT_RECV {
                        inner.recvq.push_back(waiter);
                    } else {
                        inner.sendq.push_back(waiter);
                    }
                }
            });
            match res {
                Ok(winner) => {
                    *holder_cb.lock().expect("select holder poisoned") = Some((winner, false, tok));
                    sched::schedule_goroutine(g_ptr);
                }
                Err(()) => {
                    *holder_cb.lock().expect("select holder poisoned") =
                        Some((usize::MAX, true, tok));
                }
            }
        }));

        let (immediate_winner, was_parked, tok) = result_holder
            .lock()
            .expect("select holder poisoned")
            .take()
            .expect("select resumed without result");
        if !was_parked {
            return immediate_winner as i64;
        }
        cleanup_select_waiters(&cases, &tok);
        if tok.closed_send_panic.load(Ordering::Acquire) {
            panic_closed_send();
        }
        let winner = tok
            .winning_case
            .lock()
            .expect("winning_case poisoned")
            .expect("woken select must have winner");
        winner as i64
    } else {
        let (tok, sync) = WaitToken::new_os_thread();
        let res = select_with_sorted_locks(&cases, |guards| {
            for (idx, c) in cases.iter().enumerate() {
                let g_pos = guards
                    .binary_search_by_key(&(c.ch as usize), |&(addr, _)| addr)
                    .expect("channel guard must exist");
                let inner = &mut guards[g_pos].1;
                let waiter = ChanWaiter {
                    token: Arc::clone(&tok),
                    case_idx: idx,
                    val_ptr: c.val_ptr,
                    ok_out: c.ok_out,
                };
                if c.kind == SELECT_RECV {
                    inner.recvq.push_back(waiter);
                } else {
                    inner.sendq.push_back(waiter);
                }
            }
        });
        if let Ok(winner) = res {
            return winner as i64;
        }
        wait_os_thread(&sync);
        cleanup_select_waiters(&cases, &tok);
        if tok.closed_send_panic.load(Ordering::Acquire) {
            panic_closed_send();
        }
        let winner = tok
            .winning_case
            .lock()
            .expect("winning_case poisoned")
            .expect("woken select must have winner");
        winner as i64
    }
}
