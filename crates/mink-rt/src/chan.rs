//! Typed Go-style channels (`chan T`) and fair multi-channel `select` for the Mink runtime.
//!
//! Supports unbuffered (rendezvous) and buffered channels, `close(ch)` broadcast wakeups,
//! exact GC tracing of buffered elements and waiting values, hybrid write barriers,
//! goroutine-native parking (never blocking an `M` worker OS thread), external OS thread
//! interop (for `main()` / JIT tests), and deadlock-free canonical-lock-order `select`.

use std::cell::UnsafeCell;
use std::collections::VecDeque;
use std::ops::{Deref, DerefMut};
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;

use crate::gc::{self, maybe_trigger_gc_on_alloc, write_barrier_ptr_bitmap};
use crate::heap::{CustomGcObj, MinkTypeDesc, PtrBitmap, global_heap};
use crate::panic::SELECT_CLOSED_SEND_SENTINEL;
use crate::sched::{self, Goroutine};
use crate::wait::{OsWaitSync, WaitToken, park_os_thread_forever, wait_os_thread};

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

const WINNING_CASE_UNSET: usize = usize::MAX;

/// Shared wakeup token for multi-channel `select` and external OS-thread channel waits.
struct ChanWaitToken {
    /// Core single-claim goroutine/OS-thread wakeup primitive.
    wait: WaitToken,
    /// Set by the winning channel before waking: winning case index (or `WINNING_CASE_UNSET`).
    winning_case: AtomicUsize,
    /// Set for recv ops: `true` if a value was transferred, `false` if woken by `close(ch)`.
    recv_ok: AtomicBool,
    /// Set if a blocked sender was woken because the channel was closed (must panic!).
    closed_send_panic: AtomicBool,
}

impl ChanWaitToken {
    fn new_goroutine(g: *mut Goroutine) -> Arc<Self> {
        Arc::new(Self {
            wait: WaitToken::new_goroutine(g),
            winning_case: AtomicUsize::new(WINNING_CASE_UNSET),
            recv_ok: AtomicBool::new(false),
            closed_send_panic: AtomicBool::new(false),
        })
    }

    fn new_os_thread() -> (Arc<Self>, OsWaitSync) {
        let (wait, sync) = WaitToken::new_os_thread();
        let tok = Arc::new(Self {
            wait,
            winning_case: AtomicUsize::new(WINNING_CASE_UNSET),
            recv_ok: AtomicBool::new(false),
            closed_send_panic: AtomicBool::new(false),
        });
        (tok, sync)
    }

    /// Attempts to claim exclusive ownership of waking this waiter.
    fn try_claim(&self) -> bool {
        self.wait.try_claim()
    }

    fn wake(&self, case_idx: usize, recv_ok: bool, send_panic: bool) {
        self.recv_ok.store(recv_ok, Ordering::Release);
        self.closed_send_panic.store(send_panic, Ordering::Release);
        self.winning_case.store(case_idx, Ordering::Release);
        self.wait.wake_claimed();
    }

    fn winning_case(&self) -> usize {
        let idx = self.winning_case.load(Ordering::Acquire);
        debug_assert_ne!(idx, WINNING_CASE_UNSET, "woken select must have winner");
        idx
    }
}

/// Zero-allocation Go-style `sudog` waiter pinned on a single-channel blocked goroutine's stack.
///
/// Safety invariant: inserted into at most ONE channel queue (`sendq` or `recvq`) while `g_ptr`
/// is parked; any waker must copy `g_ptr` to a local variable and NEVER dereference `*DirectWaiter`
/// again after calling `schedule_goroutine` / `schedule_goroutine_next`.
struct DirectWaiter {
    g_ptr: AtomicPtr<Goroutine>,
    claimed: AtomicBool,
    recv_ok: AtomicBool,
    closed_send_panic: AtomicBool,
}

impl DirectWaiter {
    const fn new() -> Self {
        Self {
            g_ptr: AtomicPtr::new(ptr::null_mut()),
            claimed: AtomicBool::new(false),
            recv_ok: AtomicBool::new(false),
            closed_send_panic: AtomicBool::new(false),
        }
    }
}

enum WaiterToken {
    /// Stack-pinned waiter for single-channel goroutine send/recv (zero heap allocations).
    Direct(*const DirectWaiter),
    /// Refcounted waiter for multi-channel `select` and external OS threads.
    Shared(Arc<ChanWaitToken>),
}

impl WaiterToken {
    #[inline]
    fn try_claim(&self) -> bool {
        match self {
            Self::Direct(ptr) => unsafe {
                (**ptr)
                    .claimed
                    .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
                    .is_ok()
            },
            Self::Shared(tok) => tok.try_claim(),
        }
    }

    #[inline]
    fn wake(self, case_idx: usize, recv_ok: bool, send_panic: bool, prefer_next: bool) {
        match self {
            Self::Direct(ptr) => {
                // SAFETY: Caller won `try_claim()` so `g_ptr` is still parked on its stack frame.
                // Capture `g_ptr` BEFORE scheduling so `*ptr` is never touched once `g_ptr` can resume.
                let g_ptr = unsafe {
                    let w = &*ptr;
                    w.recv_ok.store(recv_ok, Ordering::Release);
                    w.closed_send_panic.store(send_panic, Ordering::Release);
                    w.g_ptr.load(Ordering::Acquire)
                };
                if prefer_next {
                    sched::schedule_goroutine_next(g_ptr);
                } else {
                    sched::schedule_goroutine(g_ptr);
                }
            }
            Self::Shared(tok) => tok.wake(case_idx, recv_ok, send_panic),
        }
    }

    #[inline]
    fn is_same_shared(&self, other: &Arc<ChanWaitToken>) -> bool {
        match self {
            Self::Direct(_) => false,
            Self::Shared(tok) => Arc::ptr_eq(tok, other),
        }
    }
}

struct ChanWaiter {
    token: WaiterToken,
    case_idx: usize,
    val_ptr: *mut u8,
    ok_out: *mut u8,
}

// SAFETY: Waiter pointers point into the blocked goroutine/thread's live stack frame.
unsafe impl Send for ChanWaiter {}

struct DeferredWake {
    token: WaiterToken,
    case_idx: usize,
    prefer_next: bool,
}

impl DeferredWake {
    #[inline]
    fn wake(self) {
        self.token
            .wake(self.case_idx, true, false, self.prefer_next);
    }
}

struct ChanInner {
    elem_size: usize,
    elem_bitmap: PtrBitmap,
    has_ptrs: bool,
    cap: usize,
    /// `cap - 1` when `cap` is a power of two (fast bitwise wrap), otherwise `0`.
    cap_mask: usize,
    buf: Vec<u8>,
    head: usize,
    count: usize,
    closed: bool,
    sendq: VecDeque<ChanWaiter>,
    recvq: VecDeque<ChanWaiter>,
}

#[inline(always)]
unsafe fn copy_elem(src: *const u8, dst: *mut u8, elem_size: usize) {
    if elem_size == 8 {
        unsafe {
            ptr::write_unaligned(dst.cast::<u64>(), ptr::read_unaligned(src.cast::<u64>()));
        }
    } else if elem_size > 0 {
        unsafe {
            ptr::copy_nonoverlapping(src, dst, elem_size);
        }
    }
}

impl ChanInner {
    fn new(elem_size: usize, cap: usize, elem_bitmap: PtrBitmap) -> Self {
        let stride = elem_size.max(1);
        let has_ptrs = elem_bitmap.has_pointers();
        let cap_mask = if cap.is_power_of_two() { cap - 1 } else { 0 };
        Self {
            elem_size,
            elem_bitmap,
            has_ptrs,
            cap,
            cap_mask,
            buf: vec![0u8; cap * stride],
            head: 0,
            count: 0,
            closed: false,
            sendq: VecDeque::new(),
            recvq: VecDeque::new(),
        }
    }

    #[inline(always)]
    fn wrap_idx(&self, raw: usize) -> usize {
        if self.cap_mask != 0 {
            raw & self.cap_mask
        } else {
            raw % self.cap
        }
    }

    #[inline(always)]
    fn slot_ptr(&self, idx: usize) -> *const u8 {
        let stride = self.elem_size.max(1);
        unsafe { self.buf.as_ptr().add(idx * stride) }
    }

    #[inline(always)]
    fn slot_mut_ptr(&mut self, idx: usize) -> *mut u8 {
        let stride = self.elem_size.max(1);
        unsafe { self.buf.as_mut_ptr().add(idx * stride) }
    }

    #[inline]
    unsafe fn push_buf(&mut self, src: *const u8) {
        let tail = self.wrap_idx(self.head + self.count);
        if self.elem_size > 0 {
            let dst = self.slot_mut_ptr(tail);
            unsafe {
                if self.has_ptrs {
                    write_barrier_ptr_bitmap(ptr::null(), src, self.elem_size, &self.elem_bitmap);
                }
                copy_elem(src, dst, self.elem_size);
            }
        }
        self.count += 1;
    }

    #[inline]
    unsafe fn pop_buf(&mut self, dst: *mut u8) {
        let idx = self.head;
        if self.elem_size > 0 {
            let src = self.slot_ptr(idx);
            unsafe {
                if self.has_ptrs {
                    // Hybrid Yuasa + Dijkstra barrier BEFORE overwriting `dst` and zeroing `ch.buf[idx]`:
                    // shades both old pointers in `dst` (Yuasa) and transferred pointers in `src`
                    // (Yuasa for removing from `ch.buf` + Dijkstra for installing into Black `dst`).
                    write_barrier_ptr_bitmap(dst, src, self.elem_size, &self.elem_bitmap);
                    copy_elem(src, dst, self.elem_size);
                    ptr::write_bytes(self.slot_mut_ptr(idx), 0, self.elem_size);
                } else {
                    copy_elem(src, dst, self.elem_size);
                }
            }
        }
        self.head = self.wrap_idx(self.head + 1);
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

    /// Tries to complete a send without blocking, deferring any partner wakeup until after the
    /// channel spinlock is released. Returns `Ok(Some(wake))` if sent, `Ok(None)` if would block,
    /// or `Err(())` if closed.
    unsafe fn try_send_deferred(
        &mut self,
        val_ptr: *const u8,
    ) -> Result<Option<Option<DeferredWake>>, ()> {
        if self.closed {
            return Err(());
        }
        if let Some(recv_w) = self.pop_live_recv() {
            if self.elem_size > 0 && !recv_w.val_ptr.is_null() {
                unsafe {
                    if self.has_ptrs {
                        write_barrier_ptr_bitmap(
                            recv_w.val_ptr,
                            val_ptr,
                            self.elem_size,
                            &self.elem_bitmap,
                        );
                    }
                    copy_elem(val_ptr, recv_w.val_ptr, self.elem_size);
                }
            }
            if !recv_w.ok_out.is_null() {
                unsafe { *recv_w.ok_out = 1 };
            }
            return Ok(Some(Some(DeferredWake {
                token: recv_w.token,
                case_idx: recv_w.case_idx,
                prefer_next: true,
            })));
        }
        if self.count < self.cap {
            unsafe { self.push_buf(val_ptr) };
            return Ok(Some(None));
        }
        Ok(None)
    }

    /// Tries to complete a send without blocking. Returns `Ok(true)` if sent,
    /// `Ok(false)` if would block, or `Err(())` if channel is closed.
    unsafe fn try_send(&mut self, val_ptr: *const u8) -> Result<bool, ()> {
        match unsafe { self.try_send_deferred(val_ptr) } {
            Ok(Some(wake)) => {
                if let Some(w) = wake {
                    w.wake();
                }
                Ok(true)
            }
            Ok(None) => Ok(false),
            Err(()) => Err(()),
        }
    }

    /// Tries to complete a receive without blocking, deferring any partner wakeup until after the
    /// channel spinlock is released.
    /// Returns `Some((true, wake))` if a value was received, `Some((false, None))` if closed &
    /// drained, or `None` if would block.
    unsafe fn try_recv_deferred(
        &mut self,
        dst_ptr: *mut u8,
    ) -> Option<(bool, Option<DeferredWake>)> {
        if self.count > 0 {
            if !dst_ptr.is_null() {
                unsafe { self.pop_buf(dst_ptr) };
            } else {
                // Discard value while maintaining ring head/count and Yuasa barrier.
                let idx = self.head;
                if self.elem_size > 0 && self.has_ptrs {
                    let src = self.slot_ptr(idx);
                    unsafe {
                        write_barrier_ptr_bitmap(
                            src,
                            ptr::null(),
                            self.elem_size,
                            &self.elem_bitmap,
                        );
                        ptr::write_bytes(self.slot_mut_ptr(idx), 0, self.elem_size);
                    }
                }
                self.head = self.wrap_idx(self.head + 1);
                self.count -= 1;
            }
            // If a sender was waiting on this full buffered channel, pull its item into the buffer.
            // Use `prefer_next = false` so sibling workers can immediately steal woken buffered
            // senders while this receiver continues draining the buffer without `runnext` churn.
            let wake = if let Some(send_w) = self.pop_live_send() {
                unsafe { self.push_buf(send_w.val_ptr) };
                Some(DeferredWake {
                    token: send_w.token,
                    case_idx: send_w.case_idx,
                    prefer_next: false,
                })
            } else {
                None
            };
            return Some((true, wake));
        }
        if let Some(send_w) = self.pop_live_send() {
            if self.elem_size > 0 && !dst_ptr.is_null() {
                unsafe {
                    if self.has_ptrs {
                        write_barrier_ptr_bitmap(
                            dst_ptr,
                            send_w.val_ptr,
                            self.elem_size,
                            &self.elem_bitmap,
                        );
                    }
                    copy_elem(send_w.val_ptr, dst_ptr, self.elem_size);
                }
            }
            return Some((
                true,
                Some(DeferredWake {
                    token: send_w.token,
                    case_idx: send_w.case_idx,
                    prefer_next: true,
                }),
            ));
        }
        if self.closed {
            if self.elem_size > 0 && !dst_ptr.is_null() {
                unsafe {
                    if self.has_ptrs {
                        write_barrier_ptr_bitmap(
                            dst_ptr,
                            ptr::null(),
                            self.elem_size,
                            &self.elem_bitmap,
                        );
                    }
                    ptr::write_bytes(dst_ptr, 0, self.elem_size);
                }
            }
            return Some((false, None));
        }
        None
    }

    /// Tries to complete a receive without blocking.
    /// Returns `Some(true)` if a value was received, `Some(false)` if closed & drained,
    /// or `None` if would block.
    unsafe fn try_recv(&mut self, dst_ptr: *mut u8) -> Option<bool> {
        let (ok, wake) = unsafe { self.try_recv_deferred(dst_ptr) }?;
        if let Some(w) = wake {
            w.wake();
        }
        Some(ok)
    }

    fn trace(&self, out_ptrs: &mut Vec<usize>) {
        if !self.elem_bitmap.has_pointers() || self.elem_size == 0 {
            return;
        }
        for i in 0..self.count {
            let slot = (self.head + i) % self.cap;
            self.elem_bitmap
                .trace(self.slot_ptr(slot) as usize, self.elem_size, out_ptrs);
        }
        for w in &self.sendq {
            if !w.val_ptr.is_null() {
                self.elem_bitmap
                    .trace(w.val_ptr as usize, self.elem_size, out_ptrs);
            }
        }
    }
}

/// Lightweight strict-leaf spin mutex for `MinkChan` supporting Go-style `goparkunlock`
/// (locked on a goroutine stack, unlocked immediately on `M`'s OS stack after `mink_switch_context`).
struct ChanSpinMutex<T> {
    locked: AtomicBool,
    data: UnsafeCell<T>,
}

unsafe impl<T: Send> Sync for ChanSpinMutex<T> {}
unsafe impl<T: Send> Send for ChanSpinMutex<T> {}

struct ChanSpinGuard<'a, T>(&'a ChanSpinMutex<T>);

impl<T> Deref for ChanSpinGuard<'_, T> {
    type Target = T;
    #[inline(always)]
    fn deref(&self) -> &T {
        unsafe { &*self.0.data.get() }
    }
}

impl<T> DerefMut for ChanSpinGuard<'_, T> {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut T {
        unsafe { &mut *self.0.data.get() }
    }
}

impl<T> Drop for ChanSpinGuard<'_, T> {
    #[inline(always)]
    fn drop(&mut self) {
        self.0.locked.store(false, Ordering::Release);
    }
}

impl<T> ChanSpinMutex<T> {
    #[inline]
    fn new(val: T) -> Self {
        Self {
            locked: AtomicBool::new(false),
            data: UnsafeCell::new(val),
        }
    }

    #[inline(always)]
    fn lock(&self) -> ChanSpinGuard<'_, T> {
        if self
            .locked
            .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_ok()
        {
            return ChanSpinGuard(self);
        }
        self.lock_slow()
    }

    #[cold]
    #[inline(never)]
    fn lock_slow(&self) -> ChanSpinGuard<'_, T> {
        let mut spins = 0u32;
        loop {
            while self.locked.load(Ordering::Relaxed) {
                spins += 1;
                if spins <= 256 {
                    std::hint::spin_loop();
                } else {
                    thread::yield_now();
                    spins = 0;
                }
            }
            if self
                .locked
                .compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed)
                .is_ok()
            {
                return ChanSpinGuard(self);
            }
        }
    }

    /// Releases a lock transferred via `std::mem::forget(guard)` (Go `goparkunlock`).
    ///
    /// # Safety
    /// Caller must currently hold the lock.
    #[inline(always)]
    unsafe fn unlock_raw(&self) {
        self.locked.store(false, Ordering::Release);
    }
}

struct MinkChan {
    inner: ChanSpinMutex<ChanInner>,
}

unsafe fn trace_mink_chan(ptr: *mut u8, out_ptrs: &mut Vec<usize>) {
    let ch = unsafe { &*(ptr as *const MinkChan) };
    // Safe to use blocking `.lock()`: `gc.rs` invokes custom `trace_fn` strictly outside `HEAP`,
    // and channel operations never hold `ch.inner` across STW or GC cycle locks.
    let guard = ch.inner.lock();
    guard.trace(out_ptrs);
}

unsafe fn drop_mink_chan(ptr: *mut u8) {
    let _ = unsafe { Box::from_raw(ptr as *mut MinkChan) };
}

unsafe extern "C" {
    /// Allocates a new GC-managed Mink channel (`make(chan T)` or `make(chan T, cap)`).
    /// Panics via `mink_rt_panic_raise` if `cap < 0`.
    pub safe fn mink_rt_chan_new(elem_size: i64, cap: i64, elem_ptr_bitmap: u64) -> *mut u8;

    /// Allocates a new GC-managed Mink channel for `> 512B` element types described by `elem_desc`.
    /// Panics via `mink_rt_panic_raise` if `cap < 0`.
    ///
    /// # Safety
    /// `elem_desc` must be null or point to a valid [`MinkTypeDesc`].
    pub fn mink_rt_chan_new_desc(cap: i64, elem_desc: *const MinkTypeDesc) -> *mut u8;

    /// Sends the element at `val_ptr` onto `ch` (`ch <- val`), blocking until a receiver or buffer
    /// slot is available. Panics via `mink_rt_panic_raise` if `ch` is closed.
    ///
    /// # Safety
    /// `ch` must be a valid channel handle and `val_ptr` must be readable for `elem_size` bytes.
    pub fn mink_rt_chan_send(ch: *mut u8, val_ptr: *const u8);

    /// Closes `ch`, waking all blocked receivers with `None` (`ok = 0`) and panicking any blocked
    /// senders. Panics via `mink_rt_panic_raise` if `ch` is already closed.
    ///
    /// # Safety
    /// `ch` must be a valid channel handle returned by [`mink_rt_chan_new`].
    pub fn mink_rt_chan_close(ch: *mut u8);

    /// Executes a Go-style `select` across `num_cases` channel send/receive branches.
    ///
    /// Returns the winning case index (`0..num_cases`), or `-1` when `has_default != 0` and no case
    /// was immediately ready. Panics via `mink_rt_panic_raise` on send to a closed channel.
    ///
    /// # Safety
    /// `cases_ptr` must point to `num_cases` valid [`MinkSelectCase`] descriptors.
    pub fn mink_rt_select(
        cases_ptr: *const MinkSelectCase,
        num_cases: usize,
        has_default: u8,
    ) -> i64;
}

fn alloc_chan_with_bitmap(esize: usize, cap: usize, elem_bitmap: PtrBitmap) -> *mut u8 {
    maybe_trigger_gc_on_alloc();
    let ch = Box::new(MinkChan {
        inner: ChanSpinMutex::new(ChanInner::new(esize, cap, elem_bitmap)),
    });
    let raw = Box::into_raw(ch) as *mut u8;
    let approx = std::mem::size_of::<MinkChan>() + cap * esize.max(1);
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

/// Implementation body tail-called by the `mink_rt_chan_new` assembly shim after checking `cap >= 0`.
#[unsafe(no_mangle)]
pub(crate) extern "C" fn mink_rt_chan_new_impl(
    elem_size: i64,
    cap: i64,
    elem_ptr_bitmap: u64,
) -> *mut u8 {
    debug_assert!(cap >= 0);
    let esize = elem_size.max(0) as usize;
    alloc_chan_with_bitmap(esize, cap as usize, PtrBitmap::from_inline(elem_ptr_bitmap))
}

/// Implementation body tail-called by the `mink_rt_chan_new_desc` assembly shim after checking `cap >= 0`.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mink_rt_chan_new_desc_impl(
    cap: i64,
    elem_desc: *const MinkTypeDesc,
) -> *mut u8 {
    debug_assert!(cap >= 0);
    let esize = if elem_desc.is_null() {
        0
    } else {
        unsafe { ptr::read_unaligned(elem_desc).size }
    };
    let elem_bitmap = unsafe { PtrBitmap::from_desc(elem_desc) };
    alloc_chan_with_bitmap(esize, cap as usize, elem_bitmap)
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
    let guard = c.inner.lock();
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
    let guard = c.inner.lock();
    guard.cap as i64
}

/// Go-style `goparkunlock` callback executed on `M`'s OS stack immediately after `G`'s context
/// and GC roots are saved, releasing `ch.inner` so a partner goroutine can safely wake `G`.
fn chan_unlock_on_park(_g_ptr: *mut Goroutine, raw_ch: *mut u8) {
    // SAFETY: `raw_ch` is the `MinkChan` whose spin lock was transferred via `mem::forget(guard)`.
    unsafe {
        (*(raw_ch as *const MinkChan)).inner.unlock_raw();
    }
}

/// Internal channel send returning `Err(())` if `ch` is closed (either immediately or while parked).
#[inline(never)]
unsafe fn chan_send_checked(ch: *mut u8, val_ptr: *const u8) -> Result<(), ()> {
    let _mutator = if gc::is_mutator_active_fast() {
        None
    } else {
        Some(gc::ActiveMutatorGuard::enter())
    };
    let c = unsafe { &*(ch as *const MinkChan) };

    let mut guard = c.inner.lock();
    match unsafe { guard.try_send_deferred(val_ptr) } {
        Ok(Some(wake)) => {
            drop(guard);
            if let Some(w) = wake {
                w.wake();
            }
            return Ok(());
        }
        Err(()) => return Err(()),
        Ok(None) => {}
    }

    let g_ptr = sched::parkable_current_g();
    if !g_ptr.is_null() {
        let waiter = DirectWaiter::new();
        waiter.g_ptr.store(g_ptr, Ordering::Relaxed);
        guard.sendq.push_back(ChanWaiter {
            token: WaiterToken::Direct(&raw const waiter),
            case_idx: 0,
            val_ptr: val_ptr as *mut u8,
            ok_out: ptr::null_mut(),
        });
        // Transfer lock ownership to `chan_unlock_on_park` (Go `goparkunlock`):
        // `c.inner` stays locked across `mink_switch_context` so no receiver can wake
        // this goroutine before its stack/registers are saved!
        std::mem::forget(guard);
        // SAFETY: `waiter` stays pinned on this goroutine's stack until woken, and `c.inner` is
        // unlocked on `M`'s stack immediately after `mink_switch_context`.
        unsafe {
            sched::park_current_raw(chan_unlock_on_park, (c as *const MinkChan) as *mut u8);
        }
        if waiter.closed_send_panic.load(Ordering::Acquire) {
            return Err(());
        }
        Ok(())
    } else {
        let (tok, sync) = ChanWaitToken::new_os_thread();
        guard.sendq.push_back(ChanWaiter {
            token: WaiterToken::Shared(Arc::clone(&tok)),
            case_idx: 0,
            val_ptr: val_ptr as *mut u8,
            ok_out: ptr::null_mut(),
        });
        drop(guard);
        wait_os_thread(&sync);
        if tok.closed_send_panic.load(Ordering::Acquire) {
            return Err(());
        }
        Ok(())
    }
}

/// Implementation body called by the `mink_rt_chan_send` assembly shim.
/// Returns `0` on success or `1` when sending on a closed channel so all Rust RAII guards drop
/// cleanly before `mink_rt_panic_raise` unwinds the Mink stack.
#[unsafe(no_mangle)]
#[inline(never)]
pub(crate) unsafe extern "C" fn mink_rt_chan_send_impl(ch: *mut u8, val_ptr: *const u8) -> i64 {
    i64::from(unsafe { chan_send_checked(ch, val_ptr) }.is_err())
}

/// Attempts a non-blocking send onto `ch` (used by `timer.rs` for buffered `time.After` channels).
///
/// Returns `true` if delivered to a waiting receiver or buffered, or `false` if `ch` was full or
/// closed (matching Go's non-blocking `sendTime`, with zero `park_current`/`wait_os_thread`/
/// `mink_switch_context` call edges).
#[inline(never)]
pub(crate) unsafe fn try_send_nonblocking(ch: *mut u8, val_ptr: *const u8) -> bool {
    let _mutator = if gc::is_mutator_active_fast() {
        None
    } else {
        Some(gc::ActiveMutatorGuard::enter())
    };
    let c = unsafe { &*(ch as *const MinkChan) };
    let mut guard = c.inner.lock();
    let res = unsafe { guard.try_send_deferred(val_ptr) };
    drop(guard);
    match res {
        Ok(Some(wake)) => {
            if let Some(w) = wake {
                w.wake();
            }
            true
        }
        _ => false,
    }
}

/// Receives an element from `ch` into `dst_ptr` (`<-ch`).
/// Returns `1` (`Some(v)`) if a value was received, or `0` (`None`) if `ch` is closed and drained.
///
/// # Safety
/// `ch` must be a valid channel handle and `dst_ptr` must be writable for `elem_size` bytes
/// (or null to discard).
#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn mink_rt_chan_recv(ch: *mut u8, dst_ptr: *mut u8) -> u8 {
    let _mutator = if gc::is_mutator_active_fast() {
        None
    } else {
        Some(gc::ActiveMutatorGuard::enter())
    };
    let c = unsafe { &*(ch as *const MinkChan) };

    let mut guard = c.inner.lock();
    if let Some((ok, wake)) = unsafe { guard.try_recv_deferred(dst_ptr) } {
        drop(guard);
        if let Some(w) = wake {
            w.wake();
        }
        return u8::from(ok);
    }

    let g_ptr = sched::parkable_current_g();
    if !g_ptr.is_null() {
        let mut ok_flag: u8 = 0;
        let waiter = DirectWaiter::new();
        waiter.g_ptr.store(g_ptr, Ordering::Relaxed);
        guard.recvq.push_back(ChanWaiter {
            token: WaiterToken::Direct(&raw const waiter),
            case_idx: 0,
            val_ptr: dst_ptr,
            ok_out: &raw mut ok_flag,
        });
        std::mem::forget(guard);
        // SAFETY: `waiter` and `ok_flag` stay pinned on this goroutine's stack until woken, and
        // `c.inner` is unlocked on `M`'s stack immediately after `mink_switch_context`.
        unsafe {
            sched::park_current_raw(chan_unlock_on_park, (c as *const MinkChan) as *mut u8);
        }
        ok_flag
    } else {
        let (tok, sync) = ChanWaitToken::new_os_thread();
        let mut ok_flag: u8 = 0;
        guard.recvq.push_back(ChanWaiter {
            token: WaiterToken::Shared(Arc::clone(&tok)),
            case_idx: 0,
            val_ptr: dst_ptr,
            ok_out: &mut ok_flag as *mut u8,
        });
        drop(guard);
        wait_os_thread(&sync);
        u8::from(tok.recv_ok.load(Ordering::Acquire))
    }
}

/// Implementation body called by the `mink_rt_chan_close` assembly shim.
/// Returns `0` on success or `1` when closing an already-closed channel so all Rust RAII guards
/// (`ChanSpinGuard`, `ActiveMutatorGuard`, `Vec`s) drop cleanly before `mink_rt_panic_raise`.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mink_rt_chan_close_impl(ch: *mut u8) -> i64 {
    let c = unsafe { &*(ch as *const MinkChan) };
    let mut wake_recvs = Vec::new();
    let mut wake_sends = Vec::new();
    let elem_size;
    let elem_bitmap;
    {
        let _mutator = gc::ActiveMutatorGuard::enter();
        {
            let mut guard = c.inner.lock();
            if guard.closed {
                return 1;
            }
            guard.closed = true;
            elem_size = guard.elem_size;
            elem_bitmap = guard.elem_bitmap.clone();
            while let Some(w) = guard.pop_live_recv() {
                wake_recvs.push(w);
            }
            while let Some(w) = guard.pop_live_send() {
                wake_sends.push(w);
            }
        }
        for w in &wake_recvs {
            if elem_size > 0 && !w.val_ptr.is_null() {
                unsafe {
                    // Yuasa barrier before zeroing parked receiver's destination slot.
                    write_barrier_ptr_bitmap(w.val_ptr, ptr::null(), elem_size, &elem_bitmap);
                    ptr::write_bytes(w.val_ptr, 0, elem_size);
                }
            }
            if !w.ok_out.is_null() {
                unsafe { *w.ok_out = 0 };
            }
        }
    }
    for w in wake_recvs {
        w.token.wake(w.case_idx, false, false, false);
    }
    for w in wake_sends {
        w.token.wake(w.case_idx, false, true, false);
    }
    0
}

static SELECT_RNG: AtomicU64 = AtomicU64::new(0x1234_5678_9abc_def0);

fn next_select_seed() -> u64 {
    let mut s = SELECT_RNG.fetch_add(0x9e37_79b9_7f4a_7c15, Ordering::Relaxed);
    sched::xorshift64(&mut s)
}

/// Outcome of polling all `select` cases under canonical sorted channel locks.
enum SelectPoll<R> {
    /// Case at `usize` completed immediately.
    Ready(usize),
    /// A `SELECT_SEND` case targeted a closed channel; caller must panic on its own stack
    /// (never on `M`'s OS worker stack inside `park_current`'s `on_park`).
    ClosedSend,
    /// No case was ready; `on_none_ready` ran while still holding all sorted channel locks.
    Parked(R),
}

/// Locks all unique channels in `cases` in canonical pointer-address order (deadlock-free!),
/// polls cases in fair pseudo-random order, and returns `SelectPoll::Ready(idx)` if one is ready,
/// `SelectPoll::ClosedSend` if a send case targets a closed channel, or executes `on_none_ready`
/// while still holding all channel locks and returns `SelectPoll::Parked(...)`.
fn select_with_sorted_locks<R>(
    cases: &[MinkSelectCase],
    on_none_ready: impl FnOnce(&mut [(usize, ChanSpinGuard<'_, ChanInner>)]) -> R,
) -> SelectPoll<R> {
    let mut unique_addrs: Vec<usize> = cases.iter().map(|c| c.ch as usize).collect();
    unique_addrs.sort_unstable();
    unique_addrs.dedup();

    let mut guards: Vec<(usize, ChanSpinGuard<'_, ChanInner>)> =
        Vec::with_capacity(unique_addrs.len());
    for addr in unique_addrs {
        let ch_ref = unsafe { &*(addr as *const MinkChan) };
        guards.push((addr, ch_ref.inner.lock()));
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
                    return SelectPoll::Ready(idx);
                }
            }
            SELECT_SEND => match unsafe { inner.try_send(c.val_ptr) } {
                Ok(true) => return SelectPoll::Ready(idx),
                Err(()) => return SelectPoll::ClosedSend,
                Ok(false) => {}
            },
            _ => unreachable!("invalid select case kind"),
        }
    }

    SelectPoll::Parked(on_none_ready(&mut guards))
}

fn cleanup_select_waiters(cases: &[MinkSelectCase], token: &Arc<ChanWaitToken>) {
    let mut unique_addrs: Vec<usize> = cases.iter().map(|c| c.ch as usize).collect();
    unique_addrs.sort_unstable();
    unique_addrs.dedup();
    for addr in unique_addrs {
        let ch_ref = unsafe { &*(addr as *const MinkChan) };
        let mut guard = ch_ref.inner.lock();
        guard.recvq.retain(|w| !w.token.is_same_shared(token));
        guard.sendq.retain(|w| !w.token.is_same_shared(token));
    }
}

/// Internal `select` returning `Err(())` on closed-channel send so callers panic strictly on their
/// own stack (never on an `M` OS worker stack inside `on_park`).
#[inline(never)]
unsafe fn select_checked(
    cases_ptr: *const MinkSelectCase,
    num_cases: usize,
    has_default: u8,
) -> Result<i64, ()> {
    if num_cases == 0 {
        if has_default != 0 {
            return Ok(-1);
        }
        // Empty `select {}` blocks forever without tying up an `M` worker or stalling STW GC.
        if sched::can_park_goroutine() {
            sched::park_current(Box::new(|_g_ptr| {}));
            unreachable!("empty select goroutine must never resume");
        } else {
            park_os_thread_forever();
        }
    }

    // Enter active mutator strictly AFTER handling empty `select {}` so `park_os_thread_forever`
    // never blocks while marked active. `wait_os_thread` leaves mutator during condvar sleeps
    // and restores it on wake, so `_mutator` cleanly protects fast-path, slow-path, and cleanup.
    let _mutator = gc::ActiveMutatorGuard::enter();

    let cases: Vec<MinkSelectCase> =
        unsafe { std::slice::from_raw_parts(cases_ptr, num_cases) }.to_vec();

    // Fast path: non-blocking poll across all cases in canonical lock order.
    match select_with_sorted_locks(&cases, |_| ()) {
        SelectPoll::Ready(winner) => return Ok(winner as i64),
        SelectPoll::ClosedSend => return Err(()),
        SelectPoll::Parked(()) => {}
    }
    if has_default != 0 {
        return Ok(-1);
    }

    // Blocking path: register a shared `ChanWaitToken` across every case.
    if sched::can_park_goroutine() {
        enum SelectParkOutcome {
            Ready(usize),
            ClosedSend,
            Parked(Arc<ChanWaitToken>),
        }

        let result_holder: Arc<Mutex<Option<SelectParkOutcome>>> = Arc::new(Mutex::new(None));
        let holder_cb = Arc::clone(&result_holder);

        // Wrap `cases` with raw addresses (`usize`) so the closure is cleanly `Send`.
        let raw_cases: Vec<(u8, usize, usize, usize)> = cases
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
            let tok = ChanWaitToken::new_goroutine(g_ptr);
            let poll = {
                let _guard = gc::ActiveMutatorGuard::enter();
                select_with_sorted_locks(&rebuilt, |guards| {
                    // Store parked token BEFORE exposing waiters & releasing channel locks so
                    // `result_holder` is guaranteed populated before any waker resumes `g_ptr`.
                    *holder_cb.lock().expect("select holder poisoned") =
                        Some(SelectParkOutcome::Parked(Arc::clone(&tok)));
                    for (idx, c) in rebuilt.iter().enumerate() {
                        let g_pos = guards
                            .binary_search_by_key(&(c.ch as usize), |&(addr, _)| addr)
                            .expect("channel guard must exist");
                        let inner = &mut guards[g_pos].1;
                        let waiter = ChanWaiter {
                            token: WaiterToken::Shared(Arc::clone(&tok)),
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
                })
            };
            match poll {
                SelectPoll::Ready(winner) => {
                    *holder_cb.lock().expect("select holder poisoned") =
                        Some(SelectParkOutcome::Ready(winner));
                    sched::schedule_goroutine(g_ptr);
                }
                SelectPoll::ClosedSend => {
                    *holder_cb.lock().expect("select holder poisoned") =
                        Some(SelectParkOutcome::ClosedSend);
                    sched::schedule_goroutine(g_ptr);
                }
                SelectPoll::Parked(()) => {}
            }
        }));

        match result_holder
            .lock()
            .expect("select holder poisoned")
            .take()
            .expect("select resumed without result")
        {
            SelectParkOutcome::Ready(winner) => Ok(winner as i64),
            SelectParkOutcome::ClosedSend => Err(()),
            SelectParkOutcome::Parked(tok) => {
                cleanup_select_waiters(&cases, &tok);
                if tok.closed_send_panic.load(Ordering::Acquire) {
                    return Err(());
                }
                Ok(tok.winning_case() as i64)
            }
        }
    } else {
        let (tok, sync) = ChanWaitToken::new_os_thread();
        match select_with_sorted_locks(&cases, |guards| {
            for (idx, c) in cases.iter().enumerate() {
                let g_pos = guards
                    .binary_search_by_key(&(c.ch as usize), |&(addr, _)| addr)
                    .expect("channel guard must exist");
                let inner = &mut guards[g_pos].1;
                let waiter = ChanWaiter {
                    token: WaiterToken::Shared(Arc::clone(&tok)),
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
        }) {
            SelectPoll::Ready(winner) => return Ok(winner as i64),
            SelectPoll::ClosedSend => return Err(()),
            SelectPoll::Parked(()) => {}
        }
        wait_os_thread(&sync);
        cleanup_select_waiters(&cases, &tok);
        if tok.closed_send_panic.load(Ordering::Acquire) {
            return Err(());
        }
        Ok(tok.winning_case() as i64)
    }
}

/// Implementation body called by the `mink_rt_select` assembly shim.
/// Returns [`SELECT_CLOSED_SEND_SENTINEL`] (`-2`) on send to a closed channel so all Rust RAII
/// guards drop cleanly before `mink_rt_panic_raise` unwinds the Mink stack.
#[unsafe(no_mangle)]
#[inline(never)]
pub(crate) unsafe extern "C" fn mink_rt_select_impl(
    cases_ptr: *const MinkSelectCase,
    num_cases: usize,
    has_default: u8,
) -> i64 {
    match unsafe { select_checked(cases_ptr, num_cases, has_default) } {
        Ok(idx) => idx,
        Err(()) => SELECT_CLOSED_SEND_SENTINEL,
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicU8;
    use std::time::{Duration, Instant};

    use super::*;
    use crate::gc;

    #[test]
    fn chan_send_goroutine_closed_while_parked_reports_closed_send_error() {
        gc::enter_mutator();
        let ch = mink_rt_chan_new(8, 0, 0);
        let ch_addr = ch as usize;
        gc::pin_external_root(ch_addr);
        gc::leave_mutator();

        struct SendArg {
            ch_addr: usize,
            started: Arc<AtomicBool>,
            outcome: Arc<AtomicU8>, // 0 = pending, 1 = Ok, 2 = Err (closed send)
        }

        extern "C" fn parked_sender_thunk(raw: *mut u8) {
            let arg = unsafe { Box::from_raw(raw as *mut SendArg) };
            let val: i64 = 42;
            arg.started.store(true, Ordering::Release);
            let res = unsafe {
                chan_send_checked(arg.ch_addr as *mut u8, &val as *const i64 as *const u8)
            };
            arg.outcome
                .store(if res.is_err() { 2 } else { 1 }, Ordering::Release);
        }

        let started = Arc::new(AtomicBool::new(false));
        let outcome = Arc::new(AtomicU8::new(0));
        let arg = Box::new(SendArg {
            ch_addr,
            started: Arc::clone(&started),
            outcome: Arc::clone(&outcome),
        });
        sched::mink_rt_go_spawn(parked_sender_thunk, Box::into_raw(arg) as *mut u8);

        let start_deadline = Instant::now() + Duration::from_secs(5);
        while !started.load(Ordering::Acquire) {
            assert!(
                Instant::now() < start_deadline,
                "sender goroutine failed to start"
            );
            std::thread::sleep(Duration::from_millis(1));
        }

        // Wait until the goroutine is genuinely parked in `ch.sendq`.
        let park_deadline = Instant::now() + Duration::from_secs(5);
        loop {
            let queued = {
                let c = unsafe { &*(ch as *const MinkChan) };
                let g = c.inner.lock();
                g.sendq.len()
            };
            if queued == 1 {
                break;
            }
            assert!(
                Instant::now() < park_deadline,
                "sender goroutine did not enqueue onto sendq"
            );
            std::thread::sleep(Duration::from_millis(1));
        }

        // Close the channel while the goroutine sender is parked -> must wake with closed error!
        unsafe { mink_rt_chan_close(ch) };

        let wake_deadline = Instant::now() + Duration::from_secs(5);
        while outcome.load(Ordering::Acquire) == 0 {
            assert!(
                Instant::now() < wake_deadline,
                "parked sender goroutine did not wake after close(ch)"
            );
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(
            outcome.load(Ordering::Acquire),
            2,
            "closing channel while goroutine sender is parked must report closed-send error"
        );

        gc::unpin_external_root(ch_addr);
    }

    #[test]
    fn chan_select_goroutine_closed_send_reports_error_on_goroutine_stack() {
        gc::enter_mutator();
        let ch_send = mink_rt_chan_new(8, 0, 0);
        let ch_idle = mink_rt_chan_new(8, 0, 0);
        let ch_closed = mink_rt_chan_new(8, 0, 0);
        let send_addr = ch_send as usize;
        let idle_addr = ch_idle as usize;
        let closed_addr = ch_closed as usize;
        gc::pin_external_root(send_addr);
        gc::pin_external_root(idle_addr);
        gc::pin_external_root(closed_addr);
        gc::leave_mutator();

        struct UnpinGuard(Vec<usize>);
        impl Drop for UnpinGuard {
            fn drop(&mut self) {
                for addr in self.0.drain(..) {
                    gc::unpin_external_root(addr);
                }
            }
        }
        let _unpin = UnpinGuard(vec![send_addr, idle_addr, closed_addr]);

        // Part A: `select_with_sorted_locks` returns `SelectPoll::ClosedSend` without aborting.
        unsafe { mink_rt_chan_close(ch_closed) };
        let val_a: i64 = 7;
        let cases_a = [MinkSelectCase {
            kind: SELECT_SEND,
            ch: ch_closed,
            val_ptr: (&val_a as *const i64) as *mut u8,
            ok_out: ptr::null_mut(),
        }];
        assert!(matches!(
            select_with_sorted_locks(&cases_a, |_| ()),
            SelectPoll::ClosedSend
        ));

        // Part B: Goroutine parked in `select_checked` with `SELECT_SEND` wakes cleanly on its
        // own goroutine stack when the target channel is closed (never panicking on M's stack).
        struct SelectArg {
            send_addr: usize,
            idle_addr: usize,
            started: Arc<AtomicBool>,
            outcome: Arc<AtomicU8>, // 0 = pending, 1 = Ok, 2 = Err on goroutine, 3 = Err off goroutine
        }

        extern "C" fn select_closed_send_thunk(raw: *mut u8) {
            let arg = unsafe { Box::from_raw(raw as *mut SelectArg) };
            let send_val: i64 = 99;
            let mut recv_dst: i64 = 0;
            let mut recv_ok: u8 = 0;
            let cases = [
                MinkSelectCase {
                    kind: SELECT_RECV,
                    ch: arg.idle_addr as *mut u8,
                    val_ptr: (&mut recv_dst as *mut i64) as *mut u8,
                    ok_out: &mut recv_ok as *mut u8,
                },
                MinkSelectCase {
                    kind: SELECT_SEND,
                    ch: arg.send_addr as *mut u8,
                    val_ptr: (&send_val as *const i64) as *mut u8,
                    ok_out: ptr::null_mut(),
                },
            ];
            arg.started.store(true, Ordering::Release);
            let res = unsafe { select_checked(cases.as_ptr(), cases.len(), 0) };
            let code = match res {
                Ok(_) => 1,
                Err(()) if sched::is_on_goroutine() => 2,
                Err(()) => 3,
            };
            arg.outcome.store(code, Ordering::Release);
        }

        let started = Arc::new(AtomicBool::new(false));
        let outcome = Arc::new(AtomicU8::new(0));
        let arg = Box::new(SelectArg {
            send_addr,
            idle_addr,
            started: Arc::clone(&started),
            outcome: Arc::clone(&outcome),
        });
        sched::mink_rt_go_spawn(select_closed_send_thunk, Box::into_raw(arg) as *mut u8);

        let d1 = Instant::now() + Duration::from_secs(5);
        while !started.load(Ordering::Acquire) {
            assert!(Instant::now() < d1, "select goroutine failed to start");
            std::thread::sleep(Duration::from_millis(1));
        }

        let d2 = Instant::now() + Duration::from_secs(5);
        loop {
            let queued = {
                let c = unsafe { &*(ch_send as *const MinkChan) };
                c.inner.lock().sendq.len()
            };
            if queued == 1 {
                break;
            }
            assert!(
                Instant::now() < d2,
                "select goroutine did not enqueue onto sendq"
            );
            std::thread::sleep(Duration::from_millis(1));
        }

        unsafe { mink_rt_chan_close(ch_send) };

        let d3 = Instant::now() + Duration::from_secs(5);
        while outcome.load(Ordering::Acquire) == 0 {
            assert!(
                Instant::now() < d3,
                "parked select goroutine did not wake on close"
            );
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(
            outcome.load(Ordering::Acquire),
            2,
            "select closed-send must report Err(()) on goroutine's own stack"
        );
        // Verify sibling idle channel waiter was cleaned up on resume.
        let idle_remaining = {
            let c = unsafe { &*(ch_idle as *const MinkChan) };
            c.inner.lock().recvq.len()
        };
        assert_eq!(idle_remaining, 0);
    }

    #[test]
    fn chan_write_barriers_shade_both_old_dst_and_transferred_src() {
        use crate::heap::{GC_MARK_ACTIVE, GC_WB_SHADES, SCALAR_PTR_DESC, mink_rt_alloc};

        struct MarkActiveReset;
        impl Drop for MarkActiveReset {
            fn drop(&mut self) {
                GC_MARK_ACTIVE.store(false, Ordering::SeqCst);
            }
        }

        // Hold `GC_CYCLE_LOCK` as a non-mutator thread so no real GC cycle runs concurrently.
        let _gc_guard = gc::gc_cycle_lock().lock().expect("gc cycle lock poisoned");

        let alloc_ptr_obj = || -> *mut u8 {
            let p = mink_rt_alloc(8, 8, &SCALAR_PTR_DESC);
            assert!(!p.is_null());
            p
        };
        let clear_marks = || {
            let mut heap = global_heap().lock().expect("heap lock poisoned");
            heap.clear_all_marks();
        };
        // Returns `true` iff `obj` was ALREADY marked in the global heap.
        let is_marked = |obj: *mut u8| -> bool {
            let mut heap = global_heap().lock().expect("heap lock poisoned");
            heap.shade_addr(obj as usize).is_none()
        };

        // (a) `ChanInner::pop_buf` shades BOTH old overwritten `dst` and transferred `src`.
        {
            let mut inner = ChanInner::new(8, 1, PtrBitmap::Inline(1));
            let old_dst_obj = alloc_ptr_obj();
            let src_obj = alloc_ptr_obj();
            let control_obj = alloc_ptr_obj();
            unsafe { inner.push_buf(&src_obj as *const *mut u8 as *const u8) };
            clear_marks();

            let mut dst_slot: *mut u8 = old_dst_obj;
            let before = GC_WB_SHADES.load(Ordering::Relaxed);
            GC_MARK_ACTIVE.store(true, Ordering::SeqCst);
            let reset = MarkActiveReset;
            unsafe { inner.pop_buf(&mut dst_slot as *mut *mut u8 as *mut u8) };
            drop(reset);

            assert_eq!(dst_slot, src_obj);
            assert!(GC_WB_SHADES.load(Ordering::Relaxed) >= before + 2);
            assert!(
                is_marked(old_dst_obj),
                "pop_buf must Yuasa-shade old dst pointer"
            );
            assert!(
                is_marked(src_obj),
                "pop_buf must shade transferred src pointer"
            );
            assert!(!is_marked(control_obj));
        }

        // (b) `ChanInner::try_send` direct handoff shades BOTH old `recv_w.val_ptr` and `val_ptr`.
        {
            let mut inner = ChanInner::new(8, 0, PtrBitmap::Inline(1));
            let old_dst_obj = alloc_ptr_obj();
            let src_obj = alloc_ptr_obj();
            let control_obj = alloc_ptr_obj();
            let mut recv_slot: *mut u8 = old_dst_obj;
            let mut ok_out: u8 = 0;
            let (tok, _sync) = ChanWaitToken::new_os_thread();
            inner.recvq.push_back(ChanWaiter {
                token: WaiterToken::Shared(tok),
                case_idx: 0,
                val_ptr: &mut recv_slot as *mut *mut u8 as *mut u8,
                ok_out: &mut ok_out as *mut u8,
            });
            clear_marks();

            let before = GC_WB_SHADES.load(Ordering::Relaxed);
            GC_MARK_ACTIVE.store(true, Ordering::SeqCst);
            let reset = MarkActiveReset;
            let res = unsafe { inner.try_send(&src_obj as *const *mut u8 as *const u8) };
            drop(reset);

            assert_eq!(res, Ok(true));
            assert_eq!(recv_slot, src_obj);
            assert_eq!(ok_out, 1);
            assert!(GC_WB_SHADES.load(Ordering::Relaxed) >= before + 2);
            assert!(
                is_marked(old_dst_obj),
                "try_send handoff must Yuasa-shade old recv_w.val_ptr"
            );
            assert!(
                is_marked(src_obj),
                "try_send handoff must Dijkstra-shade transferred val_ptr"
            );
            assert!(!is_marked(control_obj));
        }

        // (c) `ChanInner::try_recv` direct handoff shades BOTH old `dst_ptr` and `send_w.val_ptr`.
        {
            let mut inner = ChanInner::new(8, 0, PtrBitmap::Inline(1));
            let old_dst_obj = alloc_ptr_obj();
            let src_obj = alloc_ptr_obj();
            let control_obj = alloc_ptr_obj();
            let mut send_slot: *mut u8 = src_obj;
            let mut dst_slot: *mut u8 = old_dst_obj;
            let (tok, _sync) = ChanWaitToken::new_os_thread();
            inner.sendq.push_back(ChanWaiter {
                token: WaiterToken::Shared(tok),
                case_idx: 0,
                val_ptr: &mut send_slot as *mut *mut u8 as *mut u8,
                ok_out: ptr::null_mut(),
            });
            clear_marks();

            let before = GC_WB_SHADES.load(Ordering::Relaxed);
            GC_MARK_ACTIVE.store(true, Ordering::SeqCst);
            let reset = MarkActiveReset;
            let res = unsafe { inner.try_recv(&mut dst_slot as *mut *mut u8 as *mut u8) };
            drop(reset);

            assert_eq!(res, Some(true));
            assert_eq!(dst_slot, src_obj);
            assert!(GC_WB_SHADES.load(Ordering::Relaxed) >= before + 2);
            assert!(
                is_marked(old_dst_obj),
                "try_recv handoff must Yuasa-shade old dst_ptr"
            );
            assert!(
                is_marked(src_obj),
                "try_recv handoff must Dijkstra-shade send_w.val_ptr"
            );
            assert!(!is_marked(control_obj));
        }

        // (d) `ChanInner::try_recv` closed-and-drained zeroing Yuasa-shades old `dst_ptr`.
        {
            let mut inner = ChanInner::new(8, 0, PtrBitmap::Inline(1));
            inner.closed = true;
            let old_dst_obj = alloc_ptr_obj();
            let control_obj = alloc_ptr_obj();
            let mut dst_slot: *mut u8 = old_dst_obj;
            clear_marks();

            let before = GC_WB_SHADES.load(Ordering::Relaxed);
            GC_MARK_ACTIVE.store(true, Ordering::SeqCst);
            let reset = MarkActiveReset;
            let res = unsafe { inner.try_recv(&mut dst_slot as *mut *mut u8 as *mut u8) };
            drop(reset);

            assert_eq!(res, Some(false));
            assert!(dst_slot.is_null());
            assert!(GC_WB_SHADES.load(Ordering::Relaxed) > before);
            assert!(
                is_marked(old_dst_obj),
                "try_recv closed zeroing must Yuasa-shade old dst_ptr"
            );
            assert!(!is_marked(control_obj));
        }

        // (e) `mink_rt_chan_close` zeroing parked receiver `w.val_ptr` Yuasa-shades old pointer.
        {
            let ch = mink_rt_chan_new(8, 0, 1);
            let old_dst_obj = alloc_ptr_obj();
            let control_obj = alloc_ptr_obj();
            let mut recv_slot: *mut u8 = old_dst_obj;
            let mut ok_out: u8 = 1;
            let (tok, _sync) = ChanWaitToken::new_os_thread();
            {
                let c = unsafe { &*(ch as *const MinkChan) };
                c.inner.lock().recvq.push_back(ChanWaiter {
                    token: WaiterToken::Shared(tok),
                    case_idx: 0,
                    val_ptr: &mut recv_slot as *mut *mut u8 as *mut u8,
                    ok_out: &mut ok_out as *mut u8,
                });
            }
            clear_marks();

            let before = GC_WB_SHADES.load(Ordering::Relaxed);
            GC_MARK_ACTIVE.store(true, Ordering::SeqCst);
            let reset = MarkActiveReset;
            unsafe { mink_rt_chan_close(ch) };
            drop(reset);

            assert!(recv_slot.is_null());
            assert_eq!(ok_out, 0);
            assert!(GC_WB_SHADES.load(Ordering::Relaxed) > before);
            assert!(
                is_marked(old_dst_obj),
                "mink_rt_chan_close must Yuasa-shade parked receiver val_ptr before zeroing"
            );
            assert!(!is_marked(control_obj));
        }
    }

    #[test]
    fn chan_goroutine_on_park_transfer_survives_concurrent_gc_spam() {
        use std::sync::atomic::AtomicUsize;

        use crate::std_rt::alloc_mink_string;
        use crate::string::MinkString;

        static STRING_DESC: MinkTypeDesc = MinkTypeDesc {
            size: std::mem::size_of::<MinkString>(),
            align: std::mem::align_of::<MinkString>(),
            ptr_bitmap: 1,
            ext_bitmap_ptr: ptr::null(),
            ext_bitmap_words: 0,
        };

        #[repr(C)]
        struct OneRootFrame {
            header: gc::MinkGcFrame,
            slot: gc::MinkGcRootSlot,
        }

        const ROUNDS: usize = 120;
        gc::enter_mutator();
        let ch_unbuf = mink_rt_chan_new(std::mem::size_of::<MinkString>() as i64, 0, 1);
        let ch_buf1 = mink_rt_chan_new(std::mem::size_of::<MinkString>() as i64, 1, 1);
        let unbuf_addr = ch_unbuf as usize;
        let buf1_addr = ch_buf1 as usize;
        gc::pin_external_root(unbuf_addr);
        gc::pin_external_root(buf1_addr);
        gc::leave_mutator();

        struct UnpinGuard(Vec<usize>);
        impl Drop for UnpinGuard {
            fn drop(&mut self) {
                for addr in self.0.drain(..) {
                    gc::unpin_external_root(addr);
                }
            }
        }
        let _unpin = UnpinGuard(vec![unbuf_addr, buf1_addr]);

        let stop_gc = Arc::new(AtomicBool::new(false));
        let stop_gc_bg = Arc::clone(&stop_gc);
        let gc_thread = std::thread::spawn(move || {
            while !stop_gc_bg.load(Ordering::Acquire) {
                gc::mink_rt_gc_collect();
            }
        });

        struct WorkerArg {
            unbuf_addr: usize,
            buf1_addr: usize,
            verified: Arc<AtomicUsize>,
            done: Arc<AtomicBool>,
        }

        // Sender goroutine alternating `mink_rt_chan_send` (unbuffered) and `mink_rt_select`
        // (`SELECT_SEND` on cap-1 channel) with freshly allocated GC `MinkString`s.
        extern "C" fn sender_thunk(raw: *mut u8) {
            let arg = unsafe { Box::from_raw(raw as *mut WorkerArg) };
            let mut slot = MinkString {
                ptr: ptr::null(),
                len: 0,
            };
            let mut frame = OneRootFrame {
                header: gc::MinkGcFrame {
                    prev: ptr::null_mut(),
                    count: 1,
                },
                slot: gc::MinkGcRootSlot {
                    addr: (&mut slot as *mut MinkString).cast::<u8>(),
                    desc: &STRING_DESC,
                },
            };
            unsafe { gc::mink_rt_gc_push_frame(&mut frame.header) };
            for i in 0..ROUNDS {
                let text = format!("on-park-payload-{i}");
                slot = alloc_mink_string(&text);
                if i % 2 == 0 {
                    unsafe {
                        mink_rt_chan_send(
                            arg.unbuf_addr as *mut u8,
                            (&slot as *const MinkString).cast::<u8>(),
                        );
                    }
                } else {
                    let cases = [MinkSelectCase {
                        kind: SELECT_SEND,
                        ch: arg.buf1_addr as *mut u8,
                        val_ptr: (&mut slot as *mut MinkString).cast::<u8>(),
                        ok_out: ptr::null_mut(),
                    }];
                    let idx = unsafe { mink_rt_select(cases.as_ptr(), cases.len(), 0) };
                    assert_eq!(idx, 0);
                }
                gc::mink_rt_gc_safepoint();
            }
            gc::mink_rt_gc_pop_frame();
            arg.done.store(true, Ordering::Release);
        }

        // Receiver goroutine alternating `mink_rt_chan_recv` and `mink_rt_select` (`SELECT_RECV`),
        // intentionally overwriting its rooted `slot` in place so Yuasa+Dijkstra barriers run live.
        extern "C" fn receiver_thunk(raw: *mut u8) {
            let arg = unsafe { Box::from_raw(raw as *mut WorkerArg) };
            let mut slot = MinkString {
                ptr: ptr::null(),
                len: 0,
            };
            let mut frame = OneRootFrame {
                header: gc::MinkGcFrame {
                    prev: ptr::null_mut(),
                    count: 1,
                },
                slot: gc::MinkGcRootSlot {
                    addr: (&mut slot as *mut MinkString).cast::<u8>(),
                    desc: &STRING_DESC,
                },
            };
            unsafe { gc::mink_rt_gc_push_frame(&mut frame.header) };
            for i in 0..ROUNDS {
                let mut ok_flag: u8 = 0;
                if i % 2 == 0 {
                    ok_flag = unsafe {
                        mink_rt_chan_recv(
                            arg.unbuf_addr as *mut u8,
                            (&mut slot as *mut MinkString).cast::<u8>(),
                        )
                    };
                } else {
                    let cases = [MinkSelectCase {
                        kind: SELECT_RECV,
                        ch: arg.buf1_addr as *mut u8,
                        val_ptr: (&mut slot as *mut MinkString).cast::<u8>(),
                        ok_out: &mut ok_flag as *mut u8,
                    }];
                    let idx = unsafe { mink_rt_select(cases.as_ptr(), cases.len(), 0) };
                    assert_eq!(idx, 0);
                }
                assert_eq!(ok_flag, 1);
                gc::mink_rt_gc_safepoint();
                let got = unsafe { std::str::from_utf8(slot.as_bytes()).expect("valid utf8") };
                assert_eq!(got, format!("on-park-payload-{i}"));
                arg.verified.fetch_add(1, Ordering::AcqRel);
            }
            gc::mink_rt_gc_pop_frame();
            arg.done.store(true, Ordering::Release);
        }

        let verified = Arc::new(AtomicUsize::new(0));
        let send_done = Arc::new(AtomicBool::new(false));
        let recv_done = Arc::new(AtomicBool::new(false));

        sched::mink_rt_go_spawn(
            sender_thunk,
            Box::into_raw(Box::new(WorkerArg {
                unbuf_addr,
                buf1_addr,
                verified: Arc::clone(&verified),
                done: Arc::clone(&send_done),
            })) as *mut u8,
        );
        sched::mink_rt_go_spawn(
            receiver_thunk,
            Box::into_raw(Box::new(WorkerArg {
                unbuf_addr,
                buf1_addr,
                verified: Arc::clone(&verified),
                done: Arc::clone(&recv_done),
            })) as *mut u8,
        );

        let deadline = Instant::now() + Duration::from_secs(10);
        while !(send_done.load(Ordering::Acquire) && recv_done.load(Ordering::Acquire)) {
            assert!(
                Instant::now() < deadline,
                "chan on_park GC spam timed out ({}/{})",
                verified.load(Ordering::Acquire),
                ROUNDS
            );
            std::thread::sleep(Duration::from_millis(2));
        }

        stop_gc.store(true, Ordering::Release);
        gc_thread.join().expect("gc spam thread panicked");
        assert_eq!(verified.load(Ordering::Acquire), ROUNDS);
    }

    #[test]
    fn chan_external_non_mutator_recv_and_select_survives_concurrent_gc_spam() {
        use crate::std_rt::alloc_mink_string;
        use crate::string::MinkString;

        static STRING_DESC: MinkTypeDesc = MinkTypeDesc {
            size: std::mem::size_of::<MinkString>(),
            align: std::mem::align_of::<MinkString>(),
            ptr_bitmap: 1,
            ext_bitmap_ptr: ptr::null(),
            ext_bitmap_words: 0,
        };

        #[repr(C)]
        struct OneRootFrame {
            header: gc::MinkGcFrame,
            slot: gc::MinkGcRootSlot,
        }

        struct UnpinGuard(Vec<usize>);
        impl Drop for UnpinGuard {
            fn drop(&mut self) {
                for addr in self.0.drain(..) {
                    gc::unpin_external_root(addr);
                }
            }
        }

        struct GlobalRootGuard(u64);
        impl Drop for GlobalRootGuard {
            fn drop(&mut self) {
                gc::mink_rt_gc_unregister_globals(self.0);
            }
        }

        const ROUNDS: usize = 400;
        let (unbuf_addr, buf1_addr) = {
            let _m = gc::MutatorGuard::enter();
            let ch_unbuf = mink_rt_chan_new(std::mem::size_of::<MinkString>() as i64, 0, 1);
            let ch_buf1 = mink_rt_chan_new(std::mem::size_of::<MinkString>() as i64, 1, 1);
            let u = ch_unbuf as usize;
            let b = ch_buf1 as usize;
            gc::pin_external_root(u);
            gc::pin_external_root(b);
            (u, b)
        };
        let _unpin = UnpinGuard(vec![unbuf_addr, buf1_addr]);

        let owner_tag: u64 = 0x4348_414E_0000_4B5C;
        let mut recv_slot = Box::new(MinkString {
            ptr: ptr::null(),
            len: 0,
        });
        unsafe {
            gc::mink_rt_gc_register_global(
                (&mut *recv_slot as *mut MinkString).cast::<u8>(),
                &STRING_DESC,
                owner_tag,
            );
        }
        let _root_guard = GlobalRootGuard(owner_tag);

        let stop_gc = Arc::new(AtomicBool::new(false));
        let stop_gc_bg = Arc::clone(&stop_gc);
        let gc_thread = std::thread::spawn(move || {
            while !stop_gc_bg.load(Ordering::Acquire) {
                gc::mink_rt_gc_collect();
            }
        });

        struct SenderArg {
            unbuf_addr: usize,
            buf1_addr: usize,
            done: Arc<AtomicBool>,
        }

        extern "C" fn sender_thunk(raw: *mut u8) {
            let arg = unsafe { Box::from_raw(raw as *mut SenderArg) };
            let mut slot = MinkString {
                ptr: ptr::null(),
                len: 0,
            };
            let mut frame = OneRootFrame {
                header: gc::MinkGcFrame {
                    prev: ptr::null_mut(),
                    count: 1,
                },
                slot: gc::MinkGcRootSlot {
                    addr: (&mut slot as *mut MinkString).cast::<u8>(),
                    desc: &STRING_DESC,
                },
            };
            unsafe { gc::mink_rt_gc_push_frame(&mut frame.header) };
            for i in 0..ROUNDS {
                let payload = format!("ext-nonmut-payload-{i:04}-0123456789abcdef");
                slot = alloc_mink_string(&payload);
                if i % 2 == 0 {
                    unsafe {
                        mink_rt_chan_send(
                            arg.unbuf_addr as *mut u8,
                            (&slot as *const MinkString).cast::<u8>(),
                        );
                    }
                } else {
                    unsafe {
                        mink_rt_chan_send(
                            arg.buf1_addr as *mut u8,
                            (&slot as *const MinkString).cast::<u8>(),
                        );
                    }
                }
                // Clear sender slot immediately after transfer so the receiver's GLOBAL_ROOTS
                // slot becomes the sole live GC root for `payload`.
                unsafe {
                    ptr::write_volatile(
                        &mut slot,
                        MinkString {
                            ptr: ptr::null(),
                            len: 0,
                        },
                    );
                }
                gc::mink_rt_gc_safepoint();
            }
            gc::mink_rt_gc_pop_frame();
            arg.done.store(true, Ordering::Release);
        }

        let send_done = Arc::new(AtomicBool::new(false));
        sched::mink_rt_go_spawn(
            sender_thunk,
            Box::into_raw(Box::new(SenderArg {
                unbuf_addr,
                buf1_addr,
                done: Arc::clone(&send_done),
            })) as *mut u8,
        );

        let recv_slot_addr = (&mut *recv_slot as *mut MinkString) as usize;
        // Receive strictly from an external non-mutator OS thread into `GLOBAL_ROOTS`.
        let ext_recv = std::thread::spawn(move || {
            assert!(!gc::is_mutator_active());
            let dst = recv_slot_addr as *mut MinkString;
            for i in 0..ROUNDS {
                let mut ok_flag: u8 = 0;
                if i % 2 == 0 {
                    ok_flag = unsafe { mink_rt_chan_recv(unbuf_addr as *mut u8, dst.cast::<u8>()) };
                } else {
                    let cases = [MinkSelectCase {
                        kind: SELECT_RECV,
                        ch: buf1_addr as *mut u8,
                        val_ptr: dst.cast::<u8>(),
                        ok_out: &mut ok_flag as *mut u8,
                    }];
                    let idx = unsafe { mink_rt_select(cases.as_ptr(), cases.len(), 0) };
                    assert_eq!(idx, 0);
                }
                assert_eq!(ok_flag, 1);
                assert!(
                    !gc::is_mutator_active(),
                    "round {i}: chan_recv/select leaked active mutator on external OS thread"
                );
                if i % 8 == 0 {
                    gc::mink_rt_gc_collect();
                }
                let expected = format!("ext-nonmut-payload-{i:04}-0123456789abcdef");
                let got = unsafe { (*dst).as_bytes() };
                assert_eq!(
                    got,
                    expected.as_bytes(),
                    "round {i}: GC corrupted/reused MinkString received by external non-mutator OS thread"
                );
            }
        });

        ext_recv
            .join()
            .expect("external non-mutator receiver panicked");
        let deadline = Instant::now() + Duration::from_secs(10);
        while !send_done.load(Ordering::Acquire) {
            assert!(Instant::now() < deadline, "sender goroutine timed out");
            std::thread::sleep(Duration::from_millis(1));
        }

        stop_gc.store(true, Ordering::Release);
        gc_thread.join().expect("gc spam thread panicked");
    }
}
