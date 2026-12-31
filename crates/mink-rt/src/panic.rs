//! Structured `panic(msg)` / `recover() -> Option[string]` unwinding and `file:line` stack traces
//! for Mink.
//!
//! Uses a lightweight per-goroutine / per-thread stack of compiler-allocated [`MinkPanicFrame`]
//! records (emitted only in functions containing `defer`) backed by target-specific context
//! save/restore (`setjmp`/`longjmp`) across `x86_64` Unix (ELF & Apple Mach-O), `x86_64` Windows
//! COFF (Win64 ABI), and `aarch64` Unix (Linux/BSD ELF & Apple Silicon Mach-O). Works identically
//! on OS threads and guarded M:N goroutine stacks in both Cranelift JIT and AOT binaries.
//!
//! `mink_rt_panic_raise` and all 9 panicking runtime helpers (`bounds_check`, `slice_bounds_check`,
//! `slice_alloc`, `slice_alloc_desc`, `chan_new`, `chan_new_desc`, `chan_send`, `chan_close`,
//! `select`) enter via minimal `global_asm!` boundary shims that preserve the faulting Mink
//! function's frame pointer (`rbp`/`x29`) and return address (`[rsp]`/`x30`) across Rust frames
//! compiled without frame pointers, while ensuring every Rust RAII guard (`MutexGuard`,
//! `ActiveMutatorGuard`, `Arc`, `Vec`) drops cleanly BEFORE `mink_panic_longjmp`.

use std::arch::global_asm;
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::io::Write;
use std::process;
use std::ptr;
use std::slice as std_slice;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use crate::debug::{self, ResolvedFrame};
use crate::gc::{self, MinkGcFrame};
use crate::heap::mink_rt_alloc;
use crate::string::MinkString;

#[cfg(not(any(
    all(target_arch = "x86_64", unix),
    all(target_arch = "x86_64", target_os = "windows"),
    all(target_arch = "aarch64", unix)
)))]
compile_error!("mink-rt panic unwinding requires x86_64 (Unix/Windows) or aarch64 (Unix)");

/// Alias for a resolved Mink stack frame captured at panic time.
pub type PanicFrame = ResolvedFrame;

/// Sentinel returned by `mink_rt_select_impl` to tell the `mink_rt_select` assembly shim to raise
/// `"send on closed channel"` after all Rust RAII guards have been dropped.
pub(crate) const SELECT_CLOSED_SEND_SENTINEL: i64 = -2;

const PANIC_REASON_OOB: usize = 1;
const PANIC_REASON_SLICE_BOUNDS: usize = 2;
const PANIC_REASON_NEG_SLICE_CAP: usize = 3;
const PANIC_REASON_NEG_CHAN_CAP: usize = 4;
const PANIC_REASON_CLOSED_SEND: usize = 5;
const PANIC_REASON_CLOSED_CLOSE: usize = 6;

const MAX_BACKTRACE_FRAMES: usize = 128;

/// Stack-allocated panic-unwind landing pad record pushed by any Mink function with `defer`.
///
/// Common header invariant across all architectures:
/// - `0`:  `prev: *mut MinkPanicFrame`
/// - `8`:  `saved_gc_root_top: *mut MinkGcFrame`
/// - `16`: `saved_frame_depth: usize`
///
/// `x86_64` Unix layout (88 bytes, align 8, `align_shift = 3`).
#[cfg(all(target_arch = "x86_64", unix))]
#[repr(C)]
pub struct MinkPanicFrame {
    pub prev: *mut MinkPanicFrame,
    pub saved_gc_root_top: *mut MinkGcFrame,
    pub saved_frame_depth: usize,
    pub rbx: u64,
    pub rbp: u64,
    pub r12: u64,
    pub r13: u64,
    pub r14: u64,
    pub r15: u64,
    pub rsp: u64,
    pub rip: u64,
}

#[cfg(all(target_arch = "x86_64", unix))]
const _: () = {
    assert!(std::mem::size_of::<MinkPanicFrame>() == 88);
    assert!(std::mem::align_of::<MinkPanicFrame>() == 8);
    assert!(std::mem::offset_of!(MinkPanicFrame, prev) == 0);
    assert!(std::mem::offset_of!(MinkPanicFrame, saved_gc_root_top) == 8);
    assert!(std::mem::offset_of!(MinkPanicFrame, saved_frame_depth) == 16);
    assert!(std::mem::offset_of!(MinkPanicFrame, rbx) == 24);
    assert!(std::mem::offset_of!(MinkPanicFrame, rbp) == 32);
    assert!(std::mem::offset_of!(MinkPanicFrame, r12) == 40);
    assert!(std::mem::offset_of!(MinkPanicFrame, r13) == 48);
    assert!(std::mem::offset_of!(MinkPanicFrame, r14) == 56);
    assert!(std::mem::offset_of!(MinkPanicFrame, r15) == 64);
    assert!(std::mem::offset_of!(MinkPanicFrame, rsp) == 72);
    assert!(std::mem::offset_of!(MinkPanicFrame, rip) == 80);
};

/// Stack-allocated panic-unwind landing pad record pushed by any Mink function with `defer`.
///
/// `x86_64` Windows COFF (Win64 ABI) layout (272 bytes, align 16, `align_shift = 4`).
/// Saves Win64 callee-saved GPRs (`rbx, rbp, rdi, rsi, r12..r15`), `rsp`, `rip`, and 128-bit
/// `xmm6..xmm15`. Does not modify TIB `gs:[0x08]`/`gs:[0x10]` because `longjmp` unwinds strictly
/// within the same stack (whose TIB bounds are maintained by `mink_switch_context`).
#[cfg(all(target_arch = "x86_64", target_os = "windows"))]
#[repr(C, align(16))]
pub struct MinkPanicFrame {
    pub prev: *mut MinkPanicFrame,
    pub saved_gc_root_top: *mut MinkGcFrame,
    pub saved_frame_depth: usize,
    pub rbx: u64,
    pub rbp: u64,
    pub rdi: u64,
    pub rsi: u64,
    pub r12: u64,
    pub r13: u64,
    pub r14: u64,
    pub r15: u64,
    pub rsp: u64,
    pub rip: u64,
    pub _pad: u64,
    pub xmm: [[u64; 2]; 10],
}

#[cfg(all(target_arch = "x86_64", target_os = "windows"))]
const _: () = {
    assert!(std::mem::size_of::<MinkPanicFrame>() == 272);
    assert!(std::mem::align_of::<MinkPanicFrame>() == 16);
    assert!(std::mem::offset_of!(MinkPanicFrame, prev) == 0);
    assert!(std::mem::offset_of!(MinkPanicFrame, saved_gc_root_top) == 8);
    assert!(std::mem::offset_of!(MinkPanicFrame, saved_frame_depth) == 16);
    assert!(std::mem::offset_of!(MinkPanicFrame, rbx) == 24);
    assert!(std::mem::offset_of!(MinkPanicFrame, rbp) == 32);
    assert!(std::mem::offset_of!(MinkPanicFrame, rdi) == 40);
    assert!(std::mem::offset_of!(MinkPanicFrame, rsi) == 48);
    assert!(std::mem::offset_of!(MinkPanicFrame, r12) == 56);
    assert!(std::mem::offset_of!(MinkPanicFrame, r13) == 64);
    assert!(std::mem::offset_of!(MinkPanicFrame, r14) == 72);
    assert!(std::mem::offset_of!(MinkPanicFrame, r15) == 80);
    assert!(std::mem::offset_of!(MinkPanicFrame, rsp) == 88);
    assert!(std::mem::offset_of!(MinkPanicFrame, rip) == 96);
    assert!(std::mem::offset_of!(MinkPanicFrame, xmm) == 112);
};

/// Stack-allocated panic-unwind landing pad record pushed by any Mink function with `defer`.
///
/// `aarch64` Unix (AAPCS64 / Apple ARM64) layout (192 bytes, align 16, `align_shift = 4`).
/// Saves `sp`, callee-saved `x19..x28`, `x29` (`fp`), `x30` (`lr`), and `d8..d15`. Never touches
/// platform-reserved `x18`.
#[cfg(all(target_arch = "aarch64", unix))]
#[repr(C, align(16))]
pub struct MinkPanicFrame {
    pub prev: *mut MinkPanicFrame,
    pub saved_gc_root_top: *mut MinkGcFrame,
    pub saved_frame_depth: usize,
    pub sp: u64,
    pub x19: u64,
    pub x20: u64,
    pub x21: u64,
    pub x22: u64,
    pub x23: u64,
    pub x24: u64,
    pub x25: u64,
    pub x26: u64,
    pub x27: u64,
    pub x28: u64,
    pub x29: u64,
    pub x30: u64,
    pub d8: u64,
    pub d9: u64,
    pub d10: u64,
    pub d11: u64,
    pub d12: u64,
    pub d13: u64,
    pub d14: u64,
    pub d15: u64,
}

#[cfg(all(target_arch = "aarch64", unix))]
const _: () = {
    assert!(std::mem::size_of::<MinkPanicFrame>() == 192);
    assert!(std::mem::align_of::<MinkPanicFrame>() == 16);
    assert!(std::mem::offset_of!(MinkPanicFrame, prev) == 0);
    assert!(std::mem::offset_of!(MinkPanicFrame, saved_gc_root_top) == 8);
    assert!(std::mem::offset_of!(MinkPanicFrame, saved_frame_depth) == 16);
    assert!(std::mem::offset_of!(MinkPanicFrame, sp) == 24);
    assert!(std::mem::offset_of!(MinkPanicFrame, x19) == 32);
    assert!(std::mem::offset_of!(MinkPanicFrame, x29) == 112);
    assert!(std::mem::offset_of!(MinkPanicFrame, x30) == 120);
    assert!(std::mem::offset_of!(MinkPanicFrame, d8) == 128);
    assert!(std::mem::offset_of!(MinkPanicFrame, d15) == 184);
};

/// Per-goroutine (or per-OS-thread) panic/recovery state, swapped on goroutine context switches.
///
/// The hot `defer` frame-chain head lives separately in `TLS_PANIC_FRAME_TOP` (`Cell`) so
/// non-panicking goroutines with `defer` never touch `RefCell` or allocate `Box<PanicState>`
/// when parking/unparking.
#[derive(Default)]
pub(crate) struct PanicState {
    pub(crate) panicking: bool,
    pub(crate) message: Option<String>,
    pub(crate) backtrace: Vec<PanicFrame>,
    /// Inherited scoped capture ID (`0` = none) so parallel tests can deterministically
    /// capture panic traces from spawned goroutines without a global serialization lock.
    pub(crate) trace_capture_id: u64,
}

// SAFETY: A `PanicState` belongs exclusively to one goroutine or OS thread at a time and moves
// between `M` worker threads only when its owning goroutine is parked off-stack.
unsafe impl Send for PanicState {}

impl PanicState {
    #[inline]
    pub(crate) fn is_non_empty(&self) -> bool {
        self.panicking
            || self.trace_capture_id != 0
            || self.message.is_some()
            || !self.backtrace.is_empty()
    }
}

thread_local! {
    /// Hot-path head of the active `MinkPanicFrame` linked list (zero `RefCell`, zero heap).
    static TLS_PANIC_FRAME_TOP: Cell<*mut MinkPanicFrame> = const { Cell::new(ptr::null_mut()) };
    static TLS_PANIC_ACTIVE: Cell<bool> = const { Cell::new(false) };
    static TLS_PANIC: RefCell<PanicState> = RefCell::new(PanicState::default());
    static TLS_LAST_PANIC_TRACE: RefCell<Option<String>> = const { RefCell::new(None) };
    static TLS_OS_STACK_BOUNDS: Cell<Option<Option<(usize, usize)>>> = const { Cell::new(None) };
}

/// Fast-path swap of the calling thread's `MinkPanicFrame` chain head on goroutine context switch.
#[inline(never)]
pub(crate) fn swap_panic_frame_top(new_top: *mut MinkPanicFrame) -> *mut MinkPanicFrame {
    TLS_PANIC_FRAME_TOP.with(|c| c.replace(new_top))
}

#[inline]
fn sync_panic_active(st: &PanicState) {
    TLS_PANIC_ACTIVE.with(|c| c.set(st.is_non_empty()));
}

static NEXT_CAPTURE_SCOPE_ID: AtomicU64 = AtomicU64::new(1);
static SCOPED_TRACE_CAPTURES: OnceLock<Mutex<HashMap<u64, Vec<String>>>> = OnceLock::new();

fn scoped_trace_captures() -> &'static Mutex<HashMap<u64, Vec<String>>> {
    SCOPED_TRACE_CAPTURES.get_or_init(|| Mutex::new(HashMap::new()))
}

fn record_scoped_trace(scope_id: u64, trace: String) {
    let mut map = scoped_trace_captures()
        .lock()
        .expect("scoped trace captures lock poisoned");
    if let Some(entries) = map.get_mut(&scope_id) {
        entries.push(trace);
    }
}

/// Fast-path save of the calling thread's panic state on goroutine context switch.
/// Returns `None` in 1 TLS byte load when no panic or trace capture is active.
#[inline(never)]
pub(crate) fn take_panic_state_if_active() -> Option<Box<PanicState>> {
    if !TLS_PANIC_ACTIVE.with(Cell::get) {
        return None;
    }
    TLS_PANIC_ACTIVE.with(|c| c.set(false));
    let st = TLS_PANIC.with(|cell| std::mem::take(&mut *cell.borrow_mut()));
    if st.is_non_empty() {
        Some(Box::new(st))
    } else {
        None
    }
}

/// Fast-path restore of a goroutine's saved panic state on context switch.
/// Skips `TLS_PANIC` completely when both incoming and current states are empty.
#[inline(never)]
pub(crate) fn restore_panic_state(incoming: Option<Box<PanicState>>) {
    if let Some(st) = incoming {
        let non_empty = st.is_non_empty();
        TLS_PANIC.with(|cell| {
            *cell.borrow_mut() = *st;
        });
        TLS_PANIC_ACTIVE.with(|c| c.set(non_empty));
    } else if TLS_PANIC_ACTIVE.with(Cell::get) {
        TLS_PANIC.with(|cell| {
            *cell.borrow_mut() = PanicState::default();
        });
        TLS_PANIC_ACTIVE.with(|c| c.set(false));
    }
}

/// Returns the current thread/goroutine's active scoped trace capture ID (`0` if none).
#[inline(never)]
pub(crate) fn current_trace_capture_id() -> u64 {
    if !TLS_PANIC_ACTIVE.try_with(Cell::get).unwrap_or(false) {
        return 0;
    }
    TLS_PANIC
        .try_with(|cell| cell.borrow().trace_capture_id)
        .unwrap_or(0)
}

/// Formats a Mink panic message and captured backtrace in canonical stderr format:
/// ```text
/// mink panic: <msg>
/// stack trace:
///   <func> (<file>:<line>:<col>)
/// ```
pub fn format_panic_trace(msg: &str, frames: &[PanicFrame]) -> String {
    let mut out = format!("mink panic: {msg}");
    if !frames.is_empty() {
        out.push_str("\nstack trace:");
        for frame in frames {
            out.push('\n');
            out.push_str(&frame.format_line());
        }
    }
    out
}

/// Returns the most recent Mink panic trace raised on the calling OS thread.
#[inline(never)]
pub fn last_panic_trace() -> Option<String> {
    TLS_LAST_PANIC_TRACE.with(|cell| cell.borrow().clone())
}

/// Clears the calling OS thread's last Mink panic trace.
#[inline(never)]
pub fn clear_last_panic_trace() {
    TLS_LAST_PANIC_TRACE.with(|cell| *cell.borrow_mut() = None);
}

struct CaptureScopeGuard {
    scope_id: u64,
    prev_id: u64,
    active: bool,
}

impl CaptureScopeGuard {
    #[inline(never)]
    fn enter() -> Self {
        let scope_id = NEXT_CAPTURE_SCOPE_ID.fetch_add(1, Ordering::Relaxed);
        {
            let mut map = scoped_trace_captures()
                .lock()
                .expect("scoped trace captures lock poisoned");
            map.insert(scope_id, Vec::new());
        }
        let prev_id = TLS_PANIC.with(|cell| {
            let mut st = cell.borrow_mut();
            let prev = st.trace_capture_id;
            st.trace_capture_id = scope_id;
            sync_panic_active(&st);
            prev
        });
        Self {
            scope_id,
            prev_id,
            active: true,
        }
    }

    #[inline(never)]
    fn finish(mut self) -> Vec<String> {
        self.active = false;
        TLS_PANIC.with(|cell| {
            let mut st = cell.borrow_mut();
            st.trace_capture_id = self.prev_id;
            sync_panic_active(&st);
        });
        let mut map = scoped_trace_captures()
            .lock()
            .expect("scoped trace captures lock poisoned");
        map.remove(&self.scope_id).unwrap_or_default()
    }
}

impl Drop for CaptureScopeGuard {
    #[inline(never)]
    fn drop(&mut self) {
        if self.active {
            let _ = TLS_PANIC.try_with(|cell| {
                let mut st = cell.borrow_mut();
                st.trace_capture_id = self.prev_id;
                sync_panic_active(&st);
            });
            if let Ok(mut map) = scoped_trace_captures().lock() {
                map.remove(&self.scope_id);
            }
        }
    }
}

/// Executes `f` while deterministically capturing every Mink panic trace raised on the calling
/// thread OR any descendant goroutine spawned during `f` (100% parallel-test-safe, zero global
/// serialization lock, RAII cleanup on Rust test panic).
pub fn capture_panic_traces_during<F, R>(f: F) -> (R, Vec<String>)
where
    F: FnOnce() -> R,
{
    let guard = CaptureScopeGuard::enter();
    let result = f();
    let traces = guard.finish();
    (result, traces)
}

/// Convenience wrapper returning the last panic trace captured during `f` (if any),
/// including traces raised inside descendant goroutines spawned during `f`.
pub fn capture_panic_trace_during<F, R>(f: F) -> (R, Option<String>)
where
    F: FnOnce() -> R,
{
    let (res, mut traces) = capture_panic_traces_during(f);
    (res, traces.pop())
}

// ---------------------------------------------------------------------------
// Cross-arch `global_asm!` panic unwinding & caller-FP/PC boundary shims
// ---------------------------------------------------------------------------

// 1. x86_64 Unix ELF (Linux / BSD)
#[cfg(all(target_arch = "x86_64", unix, not(target_vendor = "apple")))]
global_asm!(
    ".text",
    ".p2align 4",
    ".globl mink_rt_panic_enter",
    ".type mink_rt_panic_enter, @function",
    "mink_rt_panic_enter:",
    "mov [rdi + 24], rbx",
    "mov [rdi + 32], rbp",
    "mov [rdi + 40], r12",
    "mov [rdi + 48], r13",
    "mov [rdi + 56], r14",
    "mov [rdi + 64], r15",
    "lea rax, [rsp + 8]",
    "mov [rdi + 72], rax",
    "mov rax, [rsp]",
    "mov [rdi + 80], rax",
    "jmp {push_fn}",
    ".p2align 4",
    ".globl mink_panic_longjmp",
    ".type mink_panic_longjmp, @function",
    "mink_panic_longjmp:",
    "mov rbx, [rdi + 24]",
    "mov rbp, [rdi + 32]",
    "mov r12, [rdi + 40]",
    "mov r13, [rdi + 48]",
    "mov r14, [rdi + 56]",
    "mov r15, [rdi + 64]",
    "mov rsp, [rdi + 72]",
    "mov rcx, [rdi + 80]",
    "mov eax, 1",
    "jmp rcx",
    ".p2align 4",
    ".globl mink_rt_panic_raise",
    ".type mink_rt_panic_raise, @function",
    "mink_rt_panic_raise:",
    "mov rdx, rbp",
    "mov rcx, [rsp]",
    "jmp {raise_impl}",
    ".p2align 4",
    ".globl mink_rt_bounds_check",
    ".type mink_rt_bounds_check, @function",
    "mink_rt_bounds_check:",
    "test rdi, rdi",
    "js   .Lpanic_oob",
    "cmp  rdi, rsi",
    "jge  .Lpanic_oob",
    "ret",
    ".p2align 4",
    ".globl mink_rt_slice_bounds_check",
    ".type mink_rt_slice_bounds_check, @function",
    "mink_rt_slice_bounds_check:",
    "test rdi, rdi",
    "js   .Lpanic_slice_bounds",
    "cmp  rsi, rdi",
    "jl   .Lpanic_slice_bounds",
    "cmp  rsi, rdx",
    "jg   .Lpanic_slice_bounds",
    "ret",
    ".p2align 4",
    ".globl mink_rt_slice_alloc",
    ".type mink_rt_slice_alloc, @function",
    "mink_rt_slice_alloc:",
    "test rdx, rdx",
    "js   .Lpanic_neg_slice_cap",
    "jmp  {slice_alloc_impl}",
    ".p2align 4",
    ".globl mink_rt_slice_alloc_desc",
    ".type mink_rt_slice_alloc_desc, @function",
    "mink_rt_slice_alloc_desc:",
    "test rdi, rdi",
    "js   .Lpanic_neg_slice_cap",
    "jmp  {slice_alloc_desc_impl}",
    ".p2align 4",
    ".globl mink_rt_chan_new",
    ".type mink_rt_chan_new, @function",
    "mink_rt_chan_new:",
    "test rsi, rsi",
    "js   .Lpanic_neg_chan_cap",
    "jmp  {chan_new_impl}",
    ".p2align 4",
    ".globl mink_rt_chan_new_desc",
    ".type mink_rt_chan_new_desc, @function",
    "mink_rt_chan_new_desc:",
    "test rdi, rdi",
    "js   .Lpanic_neg_chan_cap",
    "jmp  {chan_new_desc_impl}",
    ".p2align 4",
    ".globl mink_rt_chan_send",
    ".type mink_rt_chan_send, @function",
    "mink_rt_chan_send:",
    "sub  rsp, 8",
    "call {chan_send_impl}",
    "add  rsp, 8",
    "test rax, rax",
    "jnz  .Lpanic_closed_send",
    "ret",
    ".p2align 4",
    ".globl mink_rt_chan_close",
    ".type mink_rt_chan_close, @function",
    "mink_rt_chan_close:",
    "sub  rsp, 8",
    "call {chan_close_impl}",
    "add  rsp, 8",
    "test rax, rax",
    "jnz  .Lpanic_closed_close",
    "ret",
    ".p2align 4",
    ".globl mink_rt_select",
    ".type mink_rt_select, @function",
    "mink_rt_select:",
    "sub  rsp, 8",
    "call {select_impl}",
    "add  rsp, 8",
    "cmp  rax, -2",
    "je   .Lpanic_closed_send",
    "ret",
    ".Lpanic_oob:",
    "mov edi, 1",
    "jmp .Lpanic_reason_tail",
    ".Lpanic_slice_bounds:",
    "mov edi, 2",
    "jmp .Lpanic_reason_tail",
    ".Lpanic_neg_slice_cap:",
    "mov edi, 3",
    "jmp .Lpanic_reason_tail",
    ".Lpanic_neg_chan_cap:",
    "mov edi, 4",
    "jmp .Lpanic_reason_tail",
    ".Lpanic_closed_send:",
    "mov edi, 5",
    "jmp .Lpanic_reason_tail",
    ".Lpanic_closed_close:",
    "mov edi, 6",
    ".Lpanic_reason_tail:",
    "mov rsi, rbp",
    "mov rdx, [rsp]",
    "jmp {raise_reason}",
    push_fn = sym mink_rt_panic_push_frame,
    raise_impl = sym mink_rt_panic_raise_impl,
    raise_reason = sym mink_rt_panic_raise_reason,
    slice_alloc_impl = sym crate::slice::mink_rt_slice_alloc_impl,
    slice_alloc_desc_impl = sym crate::slice::mink_rt_slice_alloc_desc_impl,
    chan_new_impl = sym crate::chan::mink_rt_chan_new_impl,
    chan_new_desc_impl = sym crate::chan::mink_rt_chan_new_desc_impl,
    chan_send_impl = sym crate::chan::mink_rt_chan_send_impl,
    chan_close_impl = sym crate::chan::mink_rt_chan_close_impl,
    select_impl = sym crate::chan::mink_rt_select_impl,
);

// 2. x86_64 Apple Mach-O (explicit `_` prefix, no `.type`, `L` local labels)
#[cfg(all(target_arch = "x86_64", unix, target_vendor = "apple"))]
global_asm!(
    ".text",
    ".p2align 4",
    ".globl _mink_rt_panic_enter",
    "_mink_rt_panic_enter:",
    "mov [rdi + 24], rbx",
    "mov [rdi + 32], rbp",
    "mov [rdi + 40], r12",
    "mov [rdi + 48], r13",
    "mov [rdi + 56], r14",
    "mov [rdi + 64], r15",
    "lea rax, [rsp + 8]",
    "mov [rdi + 72], rax",
    "mov rax, [rsp]",
    "mov [rdi + 80], rax",
    "jmp {push_fn}",
    ".p2align 4",
    ".globl _mink_panic_longjmp",
    "_mink_panic_longjmp:",
    "mov rbx, [rdi + 24]",
    "mov rbp, [rdi + 32]",
    "mov r12, [rdi + 40]",
    "mov r13, [rdi + 48]",
    "mov r14, [rdi + 56]",
    "mov r15, [rdi + 64]",
    "mov rsp, [rdi + 72]",
    "mov rcx, [rdi + 80]",
    "mov eax, 1",
    "jmp rcx",
    ".p2align 4",
    ".globl _mink_rt_panic_raise",
    "_mink_rt_panic_raise:",
    "mov rdx, rbp",
    "mov rcx, [rsp]",
    "jmp {raise_impl}",
    ".p2align 4",
    ".globl _mink_rt_bounds_check",
    "_mink_rt_bounds_check:",
    "test rdi, rdi",
    "js   Lpanic_oob",
    "cmp  rdi, rsi",
    "jge  Lpanic_oob",
    "ret",
    ".p2align 4",
    ".globl _mink_rt_slice_bounds_check",
    "_mink_rt_slice_bounds_check:",
    "test rdi, rdi",
    "js   Lpanic_slice_bounds",
    "cmp  rsi, rdi",
    "jl   Lpanic_slice_bounds",
    "cmp  rsi, rdx",
    "jg   Lpanic_slice_bounds",
    "ret",
    ".p2align 4",
    ".globl _mink_rt_slice_alloc",
    "_mink_rt_slice_alloc:",
    "test rdx, rdx",
    "js   Lpanic_neg_slice_cap",
    "jmp  {slice_alloc_impl}",
    ".p2align 4",
    ".globl _mink_rt_slice_alloc_desc",
    "_mink_rt_slice_alloc_desc:",
    "test rdi, rdi",
    "js   Lpanic_neg_slice_cap",
    "jmp  {slice_alloc_desc_impl}",
    ".p2align 4",
    ".globl _mink_rt_chan_new",
    "_mink_rt_chan_new:",
    "test rsi, rsi",
    "js   Lpanic_neg_chan_cap",
    "jmp  {chan_new_impl}",
    ".p2align 4",
    ".globl _mink_rt_chan_new_desc",
    "_mink_rt_chan_new_desc:",
    "test rdi, rdi",
    "js   Lpanic_neg_chan_cap",
    "jmp  {chan_new_desc_impl}",
    ".p2align 4",
    ".globl _mink_rt_chan_send",
    "_mink_rt_chan_send:",
    "sub  rsp, 8",
    "call {chan_send_impl}",
    "add  rsp, 8",
    "test rax, rax",
    "jnz  Lpanic_closed_send",
    "ret",
    ".p2align 4",
    ".globl _mink_rt_chan_close",
    "_mink_rt_chan_close:",
    "sub  rsp, 8",
    "call {chan_close_impl}",
    "add  rsp, 8",
    "test rax, rax",
    "jnz  Lpanic_closed_close",
    "ret",
    ".p2align 4",
    ".globl _mink_rt_select",
    "_mink_rt_select:",
    "sub  rsp, 8",
    "call {select_impl}",
    "add  rsp, 8",
    "cmp  rax, -2",
    "je   Lpanic_closed_send",
    "ret",
    "Lpanic_oob:",
    "mov edi, 1",
    "jmp Lpanic_reason_tail",
    "Lpanic_slice_bounds:",
    "mov edi, 2",
    "jmp Lpanic_reason_tail",
    "Lpanic_neg_slice_cap:",
    "mov edi, 3",
    "jmp Lpanic_reason_tail",
    "Lpanic_neg_chan_cap:",
    "mov edi, 4",
    "jmp Lpanic_reason_tail",
    "Lpanic_closed_send:",
    "mov edi, 5",
    "jmp Lpanic_reason_tail",
    "Lpanic_closed_close:",
    "mov edi, 6",
    "Lpanic_reason_tail:",
    "mov rsi, rbp",
    "mov rdx, [rsp]",
    "jmp {raise_reason}",
    push_fn = sym mink_rt_panic_push_frame,
    raise_impl = sym mink_rt_panic_raise_impl,
    raise_reason = sym mink_rt_panic_raise_reason,
    slice_alloc_impl = sym crate::slice::mink_rt_slice_alloc_impl,
    slice_alloc_desc_impl = sym crate::slice::mink_rt_slice_alloc_desc_impl,
    chan_new_impl = sym crate::chan::mink_rt_chan_new_impl,
    chan_new_desc_impl = sym crate::chan::mink_rt_chan_new_desc_impl,
    chan_send_impl = sym crate::chan::mink_rt_chan_send_impl,
    chan_close_impl = sym crate::chan::mink_rt_chan_close_impl,
    select_impl = sym crate::chan::mink_rt_select_impl,
);

// 3. x86_64 Windows COFF (Win64 ABI, no `.type`)
#[cfg(all(target_arch = "x86_64", target_os = "windows"))]
global_asm!(
    ".text",
    ".p2align 4",
    ".globl mink_rt_panic_enter",
    "mink_rt_panic_enter:",
    "mov [rcx + 24],  rbx",
    "mov [rcx + 32],  rbp",
    "mov [rcx + 40],  rdi",
    "mov [rcx + 48],  rsi",
    "mov [rcx + 56],  r12",
    "mov [rcx + 64],  r13",
    "mov [rcx + 72],  r14",
    "mov [rcx + 80],  r15",
    "lea rax, [rsp + 8]",
    "mov [rcx + 88],  rax",
    "mov rax, [rsp]",
    "mov [rcx + 96],  rax",
    "movups [rcx + 112], xmm6",
    "movups [rcx + 128], xmm7",
    "movups [rcx + 144], xmm8",
    "movups [rcx + 160], xmm9",
    "movups [rcx + 176], xmm10",
    "movups [rcx + 192], xmm11",
    "movups [rcx + 208], xmm12",
    "movups [rcx + 224], xmm13",
    "movups [rcx + 240], xmm14",
    "movups [rcx + 256], xmm15",
    "jmp {push_fn}",
    ".p2align 4",
    ".globl mink_panic_longjmp",
    "mink_panic_longjmp:",
    "mov rbx, [rcx + 24]",
    "mov rbp, [rcx + 32]",
    "mov rdi, [rcx + 40]",
    "mov rsi, [rcx + 48]",
    "mov r12, [rcx + 56]",
    "mov r13, [rcx + 64]",
    "mov r14, [rcx + 72]",
    "mov r15, [rcx + 80]",
    "movups xmm6,  [rcx + 112]",
    "movups xmm7,  [rcx + 128]",
    "movups xmm8,  [rcx + 144]",
    "movups xmm9,  [rcx + 160]",
    "movups xmm10, [rcx + 176]",
    "movups xmm11, [rcx + 192]",
    "movups xmm12, [rcx + 208]",
    "movups xmm13, [rcx + 224]",
    "movups xmm14, [rcx + 240]",
    "movups xmm15, [rcx + 256]",
    "mov rsp, [rcx + 88]",
    "mov rdx, [rcx + 96]",
    "mov eax, 1",
    "jmp rdx",
    ".p2align 4",
    ".globl mink_rt_panic_raise",
    "mink_rt_panic_raise:",
    "mov r8, rbp",
    "mov r9, [rsp]",
    "jmp {raise_impl}",
    ".p2align 4",
    ".globl mink_rt_bounds_check",
    "mink_rt_bounds_check:",
    "test rcx, rcx",
    "js   .Lpanic_oob",
    "cmp  rcx, rdx",
    "jge  .Lpanic_oob",
    "ret",
    ".p2align 4",
    ".globl mink_rt_slice_bounds_check",
    "mink_rt_slice_bounds_check:",
    "test rcx, rcx",
    "js   .Lpanic_slice_bounds",
    "cmp  rdx, rcx",
    "jl   .Lpanic_slice_bounds",
    "cmp  rdx, r8",
    "jg   .Lpanic_slice_bounds",
    "ret",
    ".p2align 4",
    ".globl mink_rt_slice_alloc",
    "mink_rt_slice_alloc:",
    "test r8, r8",
    "js   .Lpanic_neg_slice_cap",
    "jmp  {slice_alloc_impl}",
    ".p2align 4",
    ".globl mink_rt_slice_alloc_desc",
    "mink_rt_slice_alloc_desc:",
    "test rcx, rcx",
    "js   .Lpanic_neg_slice_cap",
    "jmp  {slice_alloc_desc_impl}",
    ".p2align 4",
    ".globl mink_rt_chan_new",
    "mink_rt_chan_new:",
    "test rdx, rdx",
    "js   .Lpanic_neg_chan_cap",
    "jmp  {chan_new_impl}",
    ".p2align 4",
    ".globl mink_rt_chan_new_desc",
    "mink_rt_chan_new_desc:",
    "test rcx, rcx",
    "js   .Lpanic_neg_chan_cap",
    "jmp  {chan_new_desc_impl}",
    ".p2align 4",
    ".globl mink_rt_chan_send",
    "mink_rt_chan_send:",
    "sub  rsp, 40",
    "call {chan_send_impl}",
    "add  rsp, 40",
    "test rax, rax",
    "jnz  .Lpanic_closed_send",
    "ret",
    ".p2align 4",
    ".globl mink_rt_chan_close",
    "mink_rt_chan_close:",
    "sub  rsp, 40",
    "call {chan_close_impl}",
    "add  rsp, 40",
    "test rax, rax",
    "jnz  .Lpanic_closed_close",
    "ret",
    ".p2align 4",
    ".globl mink_rt_select",
    "mink_rt_select:",
    "sub  rsp, 40",
    "call {select_impl}",
    "add  rsp, 40",
    "cmp  rax, -2",
    "je   .Lpanic_closed_send",
    "ret",
    ".Lpanic_oob:",
    "mov ecx, 1",
    "jmp .Lpanic_reason_tail",
    ".Lpanic_slice_bounds:",
    "mov ecx, 2",
    "jmp .Lpanic_reason_tail",
    ".Lpanic_neg_slice_cap:",
    "mov ecx, 3",
    "jmp .Lpanic_reason_tail",
    ".Lpanic_neg_chan_cap:",
    "mov ecx, 4",
    "jmp .Lpanic_reason_tail",
    ".Lpanic_closed_send:",
    "mov ecx, 5",
    "jmp .Lpanic_reason_tail",
    ".Lpanic_closed_close:",
    "mov ecx, 6",
    ".Lpanic_reason_tail:",
    "mov rdx, rbp",
    "mov r8, [rsp]",
    "jmp {raise_reason}",
    push_fn = sym mink_rt_panic_push_frame,
    raise_impl = sym mink_rt_panic_raise_impl,
    raise_reason = sym mink_rt_panic_raise_reason,
    slice_alloc_impl = sym crate::slice::mink_rt_slice_alloc_impl,
    slice_alloc_desc_impl = sym crate::slice::mink_rt_slice_alloc_desc_impl,
    chan_new_impl = sym crate::chan::mink_rt_chan_new_impl,
    chan_new_desc_impl = sym crate::chan::mink_rt_chan_new_desc_impl,
    chan_send_impl = sym crate::chan::mink_rt_chan_send_impl,
    chan_close_impl = sym crate::chan::mink_rt_chan_close_impl,
    select_impl = sym crate::chan::mink_rt_select_impl,
);

// 4. aarch64 Unix ELF (Linux / BSD; BTI-safe `mov x0, #1; ret`, never touches `x18`)
#[cfg(all(target_arch = "aarch64", unix, not(target_vendor = "apple")))]
global_asm!(
    ".text",
    ".p2align 2",
    ".globl mink_rt_panic_enter",
    ".type mink_rt_panic_enter, %function",
    "mink_rt_panic_enter:",
    "mov x9, sp",
    "str x9, [x0, #24]",
    "stp x19, x20, [x0, #32]",
    "stp x21, x22, [x0, #48]",
    "stp x23, x24, [x0, #64]",
    "stp x25, x26, [x0, #80]",
    "stp x27, x28, [x0, #96]",
    "stp x29, x30, [x0, #112]",
    "stp d8,  d9,  [x0, #128]",
    "stp d10, d11, [x0, #144]",
    "stp d12, d13, [x0, #160]",
    "stp d14, d15, [x0, #176]",
    "b {push_fn}",
    ".p2align 2",
    ".globl mink_panic_longjmp",
    ".type mink_panic_longjmp, %function",
    "mink_panic_longjmp:",
    "ldp x19, x20, [x0, #32]",
    "ldp x21, x22, [x0, #48]",
    "ldp x23, x24, [x0, #64]",
    "ldp x25, x26, [x0, #80]",
    "ldp x27, x28, [x0, #96]",
    "ldp x29, x30, [x0, #112]",
    "ldp d8,  d9,  [x0, #128]",
    "ldp d10, d11, [x0, #144]",
    "ldp d12, d13, [x0, #160]",
    "ldp d14, d15, [x0, #176]",
    "ldr x9, [x0, #24]",
    "mov sp, x9",
    "mov x0, #1",
    "ret",
    ".p2align 2",
    ".globl mink_rt_panic_raise",
    ".type mink_rt_panic_raise, %function",
    "mink_rt_panic_raise:",
    "mov x2, x29",
    "mov x3, x30",
    "b   {raise_impl}",
    ".p2align 2",
    ".globl mink_rt_bounds_check",
    ".type mink_rt_bounds_check, %function",
    "mink_rt_bounds_check:",
    "cmp  x0, #0",
    "b.lt .Lpanic_oob",
    "cmp  x0, x1",
    "b.ge .Lpanic_oob",
    "ret",
    ".p2align 2",
    ".globl mink_rt_slice_bounds_check",
    ".type mink_rt_slice_bounds_check, %function",
    "mink_rt_slice_bounds_check:",
    "cmp  x0, #0",
    "b.lt .Lpanic_slice_bounds",
    "cmp  x1, x0",
    "b.lt .Lpanic_slice_bounds",
    "cmp  x1, x2",
    "b.gt .Lpanic_slice_bounds",
    "ret",
    ".p2align 2",
    ".globl mink_rt_slice_alloc",
    ".type mink_rt_slice_alloc, %function",
    "mink_rt_slice_alloc:",
    "cmp  x2, #0",
    "b.lt .Lpanic_neg_slice_cap",
    "b    {slice_alloc_impl}",
    ".p2align 2",
    ".globl mink_rt_slice_alloc_desc",
    ".type mink_rt_slice_alloc_desc, %function",
    "mink_rt_slice_alloc_desc:",
    "cmp  x0, #0",
    "b.lt .Lpanic_neg_slice_cap",
    "b    {slice_alloc_desc_impl}",
    ".p2align 2",
    ".globl mink_rt_chan_new",
    ".type mink_rt_chan_new, %function",
    "mink_rt_chan_new:",
    "cmp  x1, #0",
    "b.lt .Lpanic_neg_chan_cap",
    "b    {chan_new_impl}",
    ".p2align 2",
    ".globl mink_rt_chan_new_desc",
    ".type mink_rt_chan_new_desc, %function",
    "mink_rt_chan_new_desc:",
    "cmp  x0, #0",
    "b.lt .Lpanic_neg_chan_cap",
    "b    {chan_new_desc_impl}",
    ".p2align 2",
    ".globl mink_rt_chan_send",
    ".type mink_rt_chan_send, %function",
    "mink_rt_chan_send:",
    "stp  x29, x30, [sp, #-16]!",
    "bl   {chan_send_impl}",
    "ldp  x29, x30, [sp], #16",
    "cbnz x0, .Lpanic_closed_send",
    "ret",
    ".p2align 2",
    ".globl mink_rt_chan_close",
    ".type mink_rt_chan_close, %function",
    "mink_rt_chan_close:",
    "stp  x29, x30, [sp, #-16]!",
    "bl   {chan_close_impl}",
    "ldp  x29, x30, [sp], #16",
    "cbnz x0, .Lpanic_closed_close",
    "ret",
    ".p2align 2",
    ".globl mink_rt_select",
    ".type mink_rt_select, %function",
    "mink_rt_select:",
    "stp  x29, x30, [sp, #-16]!",
    "bl   {select_impl}",
    "ldp  x29, x30, [sp], #16",
    "cmn  x0, #2",
    "b.eq .Lpanic_closed_send",
    "ret",
    ".Lpanic_oob:",
    "mov x0, #1",
    "b   .Lpanic_reason_tail",
    ".Lpanic_slice_bounds:",
    "mov x0, #2",
    "b   .Lpanic_reason_tail",
    ".Lpanic_neg_slice_cap:",
    "mov x0, #3",
    "b   .Lpanic_reason_tail",
    ".Lpanic_neg_chan_cap:",
    "mov x0, #4",
    "b   .Lpanic_reason_tail",
    ".Lpanic_closed_send:",
    "mov x0, #5",
    "b   .Lpanic_reason_tail",
    ".Lpanic_closed_close:",
    "mov x0, #6",
    ".Lpanic_reason_tail:",
    "mov x1, x29",
    "mov x2, x30",
    "b   {raise_reason}",
    push_fn = sym mink_rt_panic_push_frame,
    raise_impl = sym mink_rt_panic_raise_impl,
    raise_reason = sym mink_rt_panic_raise_reason,
    slice_alloc_impl = sym crate::slice::mink_rt_slice_alloc_impl,
    slice_alloc_desc_impl = sym crate::slice::mink_rt_slice_alloc_desc_impl,
    chan_new_impl = sym crate::chan::mink_rt_chan_new_impl,
    chan_new_desc_impl = sym crate::chan::mink_rt_chan_new_desc_impl,
    chan_send_impl = sym crate::chan::mink_rt_chan_send_impl,
    chan_close_impl = sym crate::chan::mink_rt_chan_close_impl,
    select_impl = sym crate::chan::mink_rt_select_impl,
);

// 5. aarch64 Apple Mach-O (explicit `_` prefix, no `.type`, BTI-safe `ret`, never touches `x18`)
#[cfg(all(target_arch = "aarch64", unix, target_vendor = "apple"))]
global_asm!(
    ".text",
    ".p2align 2",
    ".globl _mink_rt_panic_enter",
    "_mink_rt_panic_enter:",
    "mov x9, sp",
    "str x9, [x0, #24]",
    "stp x19, x20, [x0, #32]",
    "stp x21, x22, [x0, #48]",
    "stp x23, x24, [x0, #64]",
    "stp x25, x26, [x0, #80]",
    "stp x27, x28, [x0, #96]",
    "stp x29, x30, [x0, #112]",
    "stp d8,  d9,  [x0, #128]",
    "stp d10, d11, [x0, #144]",
    "stp d12, d13, [x0, #160]",
    "stp d14, d15, [x0, #176]",
    "b {push_fn}",
    ".p2align 2",
    ".globl _mink_panic_longjmp",
    "_mink_panic_longjmp:",
    "ldp x19, x20, [x0, #32]",
    "ldp x21, x22, [x0, #48]",
    "ldp x23, x24, [x0, #64]",
    "ldp x25, x26, [x0, #80]",
    "ldp x27, x28, [x0, #96]",
    "ldp x29, x30, [x0, #112]",
    "ldp d8,  d9,  [x0, #128]",
    "ldp d10, d11, [x0, #144]",
    "ldp d12, d13, [x0, #160]",
    "ldp d14, d15, [x0, #176]",
    "ldr x9, [x0, #24]",
    "mov sp, x9",
    "mov x0, #1",
    "ret",
    ".p2align 2",
    ".globl _mink_rt_panic_raise",
    "_mink_rt_panic_raise:",
    "mov x2, x29",
    "mov x3, x30",
    "b   {raise_impl}",
    ".p2align 2",
    ".globl _mink_rt_bounds_check",
    "_mink_rt_bounds_check:",
    "cmp  x0, #0",
    "b.lt Lpanic_oob",
    "cmp  x0, x1",
    "b.ge Lpanic_oob",
    "ret",
    ".p2align 2",
    ".globl _mink_rt_slice_bounds_check",
    "_mink_rt_slice_bounds_check:",
    "cmp  x0, #0",
    "b.lt Lpanic_slice_bounds",
    "cmp  x1, x0",
    "b.lt Lpanic_slice_bounds",
    "cmp  x1, x2",
    "b.gt Lpanic_slice_bounds",
    "ret",
    ".p2align 2",
    ".globl _mink_rt_slice_alloc",
    "_mink_rt_slice_alloc:",
    "cmp  x2, #0",
    "b.lt Lpanic_neg_slice_cap",
    "b    {slice_alloc_impl}",
    ".p2align 2",
    ".globl _mink_rt_slice_alloc_desc",
    "_mink_rt_slice_alloc_desc:",
    "cmp  x0, #0",
    "b.lt Lpanic_neg_slice_cap",
    "b    {slice_alloc_desc_impl}",
    ".p2align 2",
    ".globl _mink_rt_chan_new",
    "_mink_rt_chan_new:",
    "cmp  x1, #0",
    "b.lt Lpanic_neg_chan_cap",
    "b    {chan_new_impl}",
    ".p2align 2",
    ".globl _mink_rt_chan_new_desc",
    "_mink_rt_chan_new_desc:",
    "cmp  x0, #0",
    "b.lt Lpanic_neg_chan_cap",
    "b    {chan_new_desc_impl}",
    ".p2align 2",
    ".globl _mink_rt_chan_send",
    "_mink_rt_chan_send:",
    "stp  x29, x30, [sp, #-16]!",
    "bl   {chan_send_impl}",
    "ldp  x29, x30, [sp], #16",
    "cbnz x0, Lpanic_closed_send",
    "ret",
    ".p2align 2",
    ".globl _mink_rt_chan_close",
    "_mink_rt_chan_close:",
    "stp  x29, x30, [sp, #-16]!",
    "bl   {chan_close_impl}",
    "ldp  x29, x30, [sp], #16",
    "cbnz x0, Lpanic_closed_close",
    "ret",
    ".p2align 2",
    ".globl _mink_rt_select",
    "_mink_rt_select:",
    "stp  x29, x30, [sp, #-16]!",
    "bl   {select_impl}",
    "ldp  x29, x30, [sp], #16",
    "cmn  x0, #2",
    "b.eq Lpanic_closed_send",
    "ret",
    "Lpanic_oob:",
    "mov x0, #1",
    "b   Lpanic_reason_tail",
    "Lpanic_slice_bounds:",
    "mov x0, #2",
    "b   Lpanic_reason_tail",
    "Lpanic_neg_slice_cap:",
    "mov x0, #3",
    "b   Lpanic_reason_tail",
    "Lpanic_neg_chan_cap:",
    "mov x0, #4",
    "b   Lpanic_reason_tail",
    "Lpanic_closed_send:",
    "mov x0, #5",
    "b   Lpanic_reason_tail",
    "Lpanic_closed_close:",
    "mov x0, #6",
    "Lpanic_reason_tail:",
    "mov x1, x29",
    "mov x2, x30",
    "b   {raise_reason}",
    push_fn = sym mink_rt_panic_push_frame,
    raise_impl = sym mink_rt_panic_raise_impl,
    raise_reason = sym mink_rt_panic_raise_reason,
    slice_alloc_impl = sym crate::slice::mink_rt_slice_alloc_impl,
    slice_alloc_desc_impl = sym crate::slice::mink_rt_slice_alloc_desc_impl,
    chan_new_impl = sym crate::chan::mink_rt_chan_new_impl,
    chan_new_desc_impl = sym crate::chan::mink_rt_chan_new_desc_impl,
    chan_send_impl = sym crate::chan::mink_rt_chan_send_impl,
    chan_close_impl = sym crate::chan::mink_rt_chan_close_impl,
    select_impl = sym crate::chan::mink_rt_select_impl,
);

unsafe extern "C" {
    /// Saves callee-saved registers into `frame`, pushes `frame` onto the active panic-defer stack,
    /// and returns `0` on normal entry. Returns `1` when unwound to by [`mink_rt_panic_raise`].
    pub fn mink_rt_panic_enter(frame: *mut MinkPanicFrame) -> i64;

    /// Raises a Mink `panic(msg)` and unwinds through active `defer` frames until `recover()`
    /// catches it or no handler remains (in which case the process aborts with a formatted
    /// `file:line` stack trace).
    ///
    /// # Safety
    /// `msg_ptr` must be valid for reads of `msg_len` bytes when `msg_len > 0`.
    pub fn mink_rt_panic_raise(msg_ptr: *const u8, msg_len: usize) -> !;

    fn mink_panic_longjmp(frame: *const MinkPanicFrame) -> !;
}

// ---------------------------------------------------------------------------
// Stack bounds query & bounded frame-pointer stack walker
// ---------------------------------------------------------------------------

#[cfg(target_os = "linux")]
fn query_os_thread_stack_bounds() -> Option<(usize, usize)> {
    unsafe {
        let mut attr: libc::pthread_attr_t = std::mem::zeroed();
        if libc::pthread_getattr_np(libc::pthread_self(), &mut attr) != 0 {
            return None;
        }
        let mut addr: *mut libc::c_void = ptr::null_mut();
        let mut size: libc::size_t = 0;
        let rc = libc::pthread_attr_getstack(&attr, &mut addr, &mut size);
        libc::pthread_attr_destroy(&mut attr);
        if rc != 0 || addr.is_null() || size == 0 {
            return None;
        }
        let lo = addr as usize;
        let hi = lo.checked_add(size)?;
        Some((lo, hi))
    }
}

#[cfg(target_vendor = "apple")]
fn query_os_thread_stack_bounds() -> Option<(usize, usize)> {
    unsafe {
        let tid = libc::pthread_self();
        let hi = libc::pthread_get_stackaddr_np(tid) as usize;
        let size = libc::pthread_get_stacksize_np(tid);
        if hi == 0 || size == 0 || hi < size {
            return None;
        }
        Some((hi - size, hi))
    }
}

#[cfg(target_os = "windows")]
fn query_os_thread_stack_bounds() -> Option<(usize, usize)> {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentThreadStackLimits(low_limit: *mut usize, high_limit: *mut usize);
    }
    let (mut lo, mut hi) = (0usize, 0usize);
    // SAFETY: Standard Win32 query writing the calling thread's stack bounds.
    unsafe {
        GetCurrentThreadStackLimits(&mut lo, &mut hi);
    }
    if lo == 0 || lo >= hi {
        return None;
    }
    Some((lo, hi))
}

#[cfg(not(any(target_os = "linux", target_vendor = "apple", target_os = "windows")))]
fn query_os_thread_stack_bounds() -> Option<(usize, usize)> {
    None
}

#[inline(never)]
pub(crate) fn current_stack_bounds() -> Option<(usize, usize)> {
    if let Some(g_bounds) = crate::sched::current_goroutine_stack_bounds() {
        return Some(g_bounds);
    }
    TLS_OS_STACK_BOUNDS.with(|cell| {
        if let Some(cached) = cell.get() {
            return cached;
        }
        let queried = query_os_thread_stack_bounds();
        cell.set(Some(queried));
        queried
    })
}

#[inline(never)]
fn capture_backtrace(caller_fp: usize, caller_ret_addr: usize) -> Vec<PanicFrame> {
    let mut frames = Vec::new();
    // 1. Always resolve the immediate faulting Mink instruction FIRST.
    if let Some(frame) = debug::lookup_return_addr(caller_ret_addr) {
        frames.push(frame);
    }
    // 2. Clamp lower bound to current SP so we never read below committed stack pages.
    let anchor: usize = 0;
    let anchor_sp = std::hint::black_box(&anchor as *const usize) as usize;
    let Some((stack_lo, stack_hi)) = current_stack_bounds() else {
        return frames;
    };
    if anchor_sp < stack_lo || anchor_sp >= stack_hi {
        return frames;
    }
    let effective_lo = stack_lo.max(anchor_sp);
    walk_fp_chain(caller_fp, effective_lo, stack_hi, &mut frames);
    frames
}

/// Bounded frame-pointer chain walker validating alignment, active stack bounds, strict upward
/// monotonicity (`next_fp > fp`), and maximum frame cap (`MAX_BACKTRACE_FRAMES`).
pub(crate) fn walk_fp_chain(
    mut fp: usize,
    stack_lo: usize,
    stack_hi: usize,
    out: &mut Vec<PanicFrame>,
) {
    // Allow up to `4 * MAX_BACKTRACE_FRAMES` raw FP steps so unrecognized trampoline/host frames
    // do not artificially shortchange real Mink frames, while strictly guaranteeing termination
    // and capping resolved frames at `out.len() <= MAX_BACKTRACE_FRAMES`.
    for _ in 0..(MAX_BACKTRACE_FRAMES * 4) {
        if out.len() >= MAX_BACKTRACE_FRAMES {
            break;
        }
        if fp == 0
            || !fp.is_multiple_of(8)
            || fp < stack_lo
            || !fp.checked_add(16).is_some_and(|end| end <= stack_hi)
        {
            break;
        }
        // SAFETY: `fp` is 8-byte aligned and `[fp, fp + 16)` lies strictly inside
        // `[stack_lo, stack_hi)` above the active stack pointer.
        let (next_fp, ret_addr) = unsafe {
            let slot = fp as *const usize;
            (*slot, *slot.add(1))
        };
        if ret_addr == 0 {
            break;
        }
        if let Some(frame) = debug::lookup_return_addr(ret_addr) {
            out.push(frame);
        }
        // Strictly increasing `next_fp > fp` guarantees termination & prevents cycles.
        if next_fp <= fp {
            break;
        }
        fp = next_fp;
    }
}

// ---------------------------------------------------------------------------
// Panic push / leave / unwind / raise / recover / rethrow
// ---------------------------------------------------------------------------

/// Links `frame` onto the current thread/goroutine's panic stack and records current GC root state.
/// Tail-called by [`mink_rt_panic_enter`].
#[unsafe(no_mangle)]
#[inline(never)]
extern "C" fn mink_rt_panic_push_frame(frame: *mut MinkPanicFrame) -> i64 {
    let (gc_top, gc_depth) = gc::current_root_state();
    TLS_PANIC_FRAME_TOP.with(|cell| {
        let prev = cell.get();
        // SAFETY: `frame` points to valid writable stack memory in the caller's frame.
        unsafe {
            (*frame).prev = prev;
            (*frame).saved_gc_root_top = gc_top;
            (*frame).saved_frame_depth = gc_depth;
        }
        cell.set(frame);
    });
    0
}

/// Pops the current function's [`MinkPanicFrame`] on normal (non-panicking) function exit.
#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn mink_rt_panic_leave() {
    TLS_PANIC_FRAME_TOP.with(|cell| {
        let top = cell.get();
        if !top.is_null() {
            // SAFETY: `top` was pushed by `mink_rt_panic_enter`.
            cell.set(unsafe { (*top).prev });
        }
    });
}

#[inline(never)]
fn unwind_or_abort() -> ! {
    let next_frame = TLS_PANIC_FRAME_TOP.with(|cell| {
        let top = cell.get();
        if !top.is_null() {
            // SAFETY: `top` is a live `MinkPanicFrame` on the current call stack.
            cell.set(unsafe { (*top).prev });
        }
        top
    });

    if next_frame.is_null() {
        let formatted = TLS_PANIC.with(|cell| {
            let st = cell.borrow();
            let msg = st.message.as_deref().unwrap_or("runtime panic");
            format_panic_trace(msg, &st.backtrace)
        });
        let _ = writeln!(std::io::stderr(), "{formatted}");
        process::abort();
    }

    // SAFETY: `next_frame` is a live frame on the stack above us; only `Copy` primitives are live.
    let (saved_gc_top, saved_gc_depth) = unsafe {
        (
            (*next_frame).saved_gc_root_top,
            (*next_frame).saved_frame_depth,
        )
    };
    gc::restore_root_state(saved_gc_top, saved_gc_depth);

    // SAFETY: Restores callee-saved registers, stack pointer, and jumps to `next_frame`'s unwind pad.
    unsafe {
        mink_panic_longjmp(next_frame);
    }
}

#[inline(never)]
fn raise_panic_with_caller(msg: String, caller_fp: usize, caller_ret_addr: usize) -> ! {
    // Scope ALL Rust allocations/guards strictly before `unwind_or_abort()` so zero live `Drop`
    // values remain on the stack if `mink_panic_longjmp` transfers control.
    {
        let frames = capture_backtrace(caller_fp, caller_ret_addr);
        let formatted = format_panic_trace(&msg, &frames);
        TLS_LAST_PANIC_TRACE.with(|cell| {
            *cell.borrow_mut() = Some(formatted.clone());
        });
        let scope_id = TLS_PANIC.with(|cell| {
            let mut st = cell.borrow_mut();
            st.panicking = true;
            st.message = Some(msg);
            st.backtrace = frames;
            st.trace_capture_id
        });
        TLS_PANIC_ACTIVE.with(|c| c.set(true));
        if scope_id != 0 {
            record_scoped_trace(scope_id, formatted);
        }
    }
    unwind_or_abort();
}

#[unsafe(no_mangle)]
unsafe extern "C" fn mink_rt_panic_raise_impl(
    msg_ptr: *const u8,
    msg_len: usize,
    caller_fp: usize,
    caller_ret_addr: usize,
) -> ! {
    let msg = if msg_ptr.is_null() || msg_len == 0 {
        String::new()
    } else {
        // SAFETY: Caller guarantees `msg_ptr` points to `msg_len` readable bytes.
        let bytes = unsafe { std_slice::from_raw_parts(msg_ptr, msg_len) };
        String::from_utf8_lossy(bytes).into_owned()
    };
    raise_panic_with_caller(msg, caller_fp, caller_ret_addr);
}

#[unsafe(no_mangle)]
extern "C" fn mink_rt_panic_raise_reason(
    reason: usize,
    caller_fp: usize,
    caller_ret_addr: usize,
) -> ! {
    let msg = match reason {
        PANIC_REASON_OOB => "index out of bounds",
        PANIC_REASON_SLICE_BOUNDS => "slice bounds out of range",
        PANIC_REASON_NEG_SLICE_CAP => "negative slice capacity in make",
        PANIC_REASON_NEG_CHAN_CAP => "negative channel capacity in make",
        PANIC_REASON_CLOSED_SEND => "send on closed channel",
        PANIC_REASON_CLOSED_CLOSE => "close of closed channel",
        _ => "runtime panic",
    };
    raise_panic_with_caller(msg.to_owned(), caller_fp, caller_ret_addr);
}

/// Implements Mink's `recover() -> Option[string]`.
///
/// If called while an active panic is unwinding (inside a `defer` call), clears the active panic
/// state (while preserving `trace_capture_id` and `TLS_LAST_PANIC_TRACE`), writes the panic
/// message as a GC-managed [`MinkString`] to `out_str`, and returns `1` (`Some`).
/// Otherwise returns `0` (`None`).
///
/// # Safety
/// - `out_str` must be a valid writable pointer to a 16-byte [`MinkString`] slot (or null).
/// - If `out_str` is non-null and not registered in a live [`MinkGcFrame`], the caller MUST hold
///   an active GC mutator scope ([`crate::gc::MutatorGuard`] / `ActiveMutatorGuard`) across the
///   call to `mink_rt_panic_recover` and any subsequent dereference of `(*out_str).ptr`.
///   Otherwise `mink_rt_panic_recover` leaves mutator state on return and a concurrent STW GC
///   could sweep the unrooted [`MinkString`] buffer before the caller reads it.
#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn mink_rt_panic_recover(out_str: *mut MinkString) -> u8 {
    let _mutator = gc::ActiveMutatorGuard::enter();
    let recovered = TLS_PANIC.with(|cell| {
        let mut st = cell.borrow_mut();
        if st.panicking {
            st.panicking = false;
            st.backtrace.clear();
            let msg = Some(st.message.take().unwrap_or_default());
            sync_panic_active(&st);
            msg
        } else {
            None
        }
    });

    match recovered {
        Some(msg) => {
            let bytes = msg.as_bytes();
            let ptr = if bytes.is_empty() {
                ptr::null_mut()
            } else {
                let buf = mink_rt_alloc(bytes.len(), 1, ptr::null());
                // SAFETY: `buf` is freshly allocated with at least `bytes.len()` writable bytes.
                unsafe {
                    ptr::copy_nonoverlapping(bytes.as_ptr(), buf, bytes.len());
                }
                buf
            };
            if !out_str.is_null() {
                // SAFETY: Caller provides a valid writable `MinkString` destination.
                unsafe {
                    gc::mink_rt_write_barrier(out_str as *mut *mut u8, ptr);
                    (*out_str).ptr = ptr;
                    (*out_str).len = bytes.len() as i64;
                }
            }
            1
        }
        None => {
            if !out_str.is_null() {
                // SAFETY: Caller provides a valid writable `MinkString` destination.
                unsafe {
                    gc::mink_rt_write_barrier(out_str as *mut *mut u8, ptr::null_mut());
                    ptr::write_bytes(out_str, 0, 1);
                }
            }
            0
        }
    }
}

/// Checks at the end of a function's `defer` unwind landing pad whether a panic is still active.
/// If `recover()` was NOT called, continues unwinding to the next enclosing [`MinkPanicFrame`]
/// (preserving the original captured backtrace); otherwise returns cleanly so the function can
/// finish returning after recovery.
#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn mink_rt_panic_rethrow() {
    let still_panicking = TLS_PANIC.with(|cell| cell.borrow().panicking);
    if still_panicking {
        unwind_or_abort();
    }
}

#[cfg(test)]
mod tests {
    use std::mem::MaybeUninit;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    use std::thread;
    use std::time::{Duration, Instant};

    use super::*;
    use crate::chan::{
        MinkSelectCase, SELECT_SEND, mink_rt_chan_close, mink_rt_chan_new, mink_rt_chan_new_desc,
        mink_rt_chan_send, mink_rt_select,
    };
    use crate::debug::{
        MinkDebugFile, MinkDebugFunc, MinkDebugLineEntry, MinkDebugTable,
        register_debug_table_owned, unregister_debug_table,
    };
    use crate::heap::MinkTypeDesc;
    use crate::sched;
    use crate::slice::{
        MinkSlice, mink_rt_bounds_check, mink_rt_slice_alloc, mink_rt_slice_alloc_desc,
        mink_rt_slice_bounds_check,
    };

    static NEXT_PANIC_TEST_OWNER: AtomicU64 = AtomicU64::new(0x7100_0000_0000_0001);

    #[inline(never)]
    fn catch_mink_panic(trigger: extern "C" fn(usize), arg: usize) -> Option<String> {
        let mut frame = MaybeUninit::<MinkPanicFrame>::zeroed();
        // SAFETY: `frame` stays live on this stack frame for `trigger(arg)`; zero `Drop`
        // locals exist when `mink_panic_longjmp` returns `1`.
        let unwound = unsafe { mink_rt_panic_enter(frame.as_mut_ptr()) };
        if unwound == 0 {
            trigger(arg);
            mink_rt_panic_leave();
            None
        } else {
            // Hold an active GC mutator guard across `mink_rt_panic_recover` and the byte copy
            // so concurrent STW GC cannot sweep the unrooted `out.ptr` before we copy it into an
            // owned Rust `String`. Drops cleanly on exit, restoring the caller's mutator state.
            let _mutator = gc::ActiveMutatorGuard::enter();
            let mut out = MinkString {
                ptr: ptr::null_mut(),
                len: 0,
            };
            let ok = unsafe { mink_rt_panic_recover(&mut out) };
            if ok != 0 {
                let msg = if out.ptr.is_null() || out.len <= 0 {
                    String::new()
                } else {
                    let bytes = unsafe { std_slice::from_raw_parts(out.ptr, out.len as usize) };
                    String::from_utf8_lossy(bytes).into_owned()
                };
                Some(msg)
            } else {
                None
            }
        }
    }

    #[test]
    fn mink_panic_frame_layout_and_field_offsets() {
        assert_eq!(std::mem::offset_of!(MinkPanicFrame, prev), 0);
        assert_eq!(std::mem::offset_of!(MinkPanicFrame, saved_gc_root_top), 8);
        assert_eq!(std::mem::offset_of!(MinkPanicFrame, saved_frame_depth), 16);

        #[cfg(all(target_arch = "x86_64", unix))]
        {
            assert_eq!(std::mem::size_of::<MinkPanicFrame>(), 88);
            assert_eq!(std::mem::align_of::<MinkPanicFrame>(), 8);
            assert_eq!(std::mem::offset_of!(MinkPanicFrame, rbx), 24);
            assert_eq!(std::mem::offset_of!(MinkPanicFrame, rbp), 32);
            assert_eq!(std::mem::offset_of!(MinkPanicFrame, r12), 40);
            assert_eq!(std::mem::offset_of!(MinkPanicFrame, r13), 48);
            assert_eq!(std::mem::offset_of!(MinkPanicFrame, r14), 56);
            assert_eq!(std::mem::offset_of!(MinkPanicFrame, r15), 64);
            assert_eq!(std::mem::offset_of!(MinkPanicFrame, rsp), 72);
            assert_eq!(std::mem::offset_of!(MinkPanicFrame, rip), 80);
        }

        #[cfg(all(target_arch = "x86_64", target_os = "windows"))]
        {
            assert_eq!(std::mem::size_of::<MinkPanicFrame>(), 272);
            assert_eq!(std::mem::align_of::<MinkPanicFrame>(), 16);
            assert_eq!(std::mem::offset_of!(MinkPanicFrame, rsp), 88);
            assert_eq!(std::mem::offset_of!(MinkPanicFrame, rip), 96);
            assert_eq!(std::mem::offset_of!(MinkPanicFrame, xmm), 112);
        }

        #[cfg(all(target_arch = "aarch64", unix))]
        {
            assert_eq!(std::mem::size_of::<MinkPanicFrame>(), 192);
            assert_eq!(std::mem::align_of::<MinkPanicFrame>(), 16);
            assert_eq!(std::mem::offset_of!(MinkPanicFrame, sp), 24);
            assert_eq!(std::mem::offset_of!(MinkPanicFrame, x19), 32);
            assert_eq!(std::mem::offset_of!(MinkPanicFrame, x29), 112);
            assert_eq!(std::mem::offset_of!(MinkPanicFrame, x30), 120);
            assert_eq!(std::mem::offset_of!(MinkPanicFrame, d8), 128);
            assert_eq!(std::mem::offset_of!(MinkPanicFrame, d15), 184);
        }
    }

    #[test]
    fn format_panic_trace_formatting() {
        assert_eq!(format_panic_trace("boom", &[]), "mink panic: boom");
        let frames = vec![
            PanicFrame {
                func_name: "Inner".to_owned(),
                file: "app.mink".to_owned(),
                line: 12,
                col: 5,
            },
            PanicFrame {
                func_name: "Middle".to_owned(),
                file: "app.mink".to_owned(),
                line: 20,
                col: 0,
            },
            PanicFrame {
                func_name: "Synth".to_owned(),
                file: "<unknown>".to_owned(),
                line: 0,
                col: 0,
            },
        ];
        assert_eq!(
            format_panic_trace("boom", &frames),
            "mink panic: boom\nstack trace:\n  Inner (app.mink:12:5)\n  Middle (app.mink:20)\n  Synth (<unknown>)"
        );
    }

    #[test]
    fn os_thread_stack_bounds_contain_local_sp() {
        let local: usize = 0;
        let sp = std::hint::black_box(&local as *const usize) as usize;
        let (lo, hi) =
            current_stack_bounds().expect("OS stack bounds available on Linux/macOS/Win");
        assert!(lo < hi, "expected lo < hi, got ({lo:#x}, {hi:#x})");
        assert!(
            sp >= lo && sp < hi,
            "local SP {sp:#x} not within stack bounds [{lo:#x}, {hi:#x})"
        );
    }

    #[test]
    fn walk_fp_chain_adversarial_and_valid_frames() {
        let owner = NEXT_PANIC_TEST_OWNER.fetch_add(1, Ordering::Relaxed);
        let file0 = b"trace.mink";
        let files = [MinkDebugFile {
            path_ptr: file0.as_ptr(),
            path_len: file0.len(),
        }];
        let code_a = [0u8; 32];
        let code_b = [0u8; 32];
        let entries_a = [MinkDebugLineEntry {
            code_start: 0,
            code_end: 32,
            file_idx: 0,
            line: 10,
            col: 5,
        }];
        let entries_b = [MinkDebugLineEntry {
            code_start: 0,
            code_end: 32,
            file_idx: 0,
            line: 25,
            col: 9,
        }];
        let funcs = [
            MinkDebugFunc {
                func_start: code_a.as_ptr(),
                func_len: 32,
                decl_file_idx: 0,
                decl_line: 8,
                decl_col: 1,
                name_ptr: b"Middle".as_ptr(),
                name_len: 6,
                entries_ptr: entries_a.as_ptr(),
                entries_len: 1,
            },
            MinkDebugFunc {
                func_start: code_b.as_ptr(),
                func_len: 32,
                decl_file_idx: 0,
                decl_line: 20,
                decl_col: 1,
                name_ptr: b"Outer".as_ptr(),
                name_len: 5,
                entries_ptr: entries_b.as_ptr(),
                entries_len: 1,
            },
        ];
        let table = MinkDebugTable {
            files_ptr: files.as_ptr(),
            files_len: files.len(),
            funcs_ptr: funcs.as_ptr(),
            funcs_len: funcs.len(),
        };
        unsafe { register_debug_table_owned(owner, &table) };

        // Construct a synthetic 8-byte-aligned stack buffer:
        // - Frame 0 (idx 0): links to Frame 1 (trampoline, non-Mink ret_addr) -> Frame 2 (Outer) -> 0
        // - Frame 12 (idx 12): self-cycle (`next_fp == fp`)
        // - Frame 16 (idx 16): backward cycle (`next_fp < fp`)
        let mut fake_stack = [0usize; 32];
        let base_addr = fake_stack.as_ptr() as usize;
        let slot_addr = |idx: usize| base_addr + idx * std::mem::size_of::<usize>();

        fake_stack[0] = slot_addr(4);
        fake_stack[1] = code_a.as_ptr() as usize + 12; // Middle
        fake_stack[4] = slot_addr(8);
        fake_stack[5] = 0xdead_beef_cafe; // Unregistered trampoline frame (must be skipped, NOT stop walk)
        fake_stack[8] = 0;
        fake_stack[9] = code_b.as_ptr() as usize + 16; // Outer
        fake_stack[12] = slot_addr(12); // self-cycle
        fake_stack[13] = code_a.as_ptr() as usize + 8;
        fake_stack[16] = slot_addr(12); // backward cycle
        fake_stack[17] = code_b.as_ptr() as usize + 8;

        // Re-derive immutable pointer strictly after all writes complete.
        let fake_ref = std::hint::black_box(&fake_stack);
        let lo = fake_ref.as_ptr() as usize;
        let hi = lo + fake_ref.len() * std::mem::size_of::<usize>();
        let addr = |idx: usize| lo + idx * std::mem::size_of::<usize>();

        let mut frames = Vec::new();
        walk_fp_chain(addr(0), lo, hi, &mut frames);
        assert_eq!(frames.len(), 2);
        assert_eq!(frames[0].func_name, "Middle");
        assert_eq!(frames[0].line, 10);
        assert_eq!(frames[1].func_name, "Outer");
        assert_eq!(frames[1].line, 25);

        // Adversarial 1: null, unaligned, below stack_lo, past stack_hi - 8
        for bad_fp in [0usize, addr(0) + 1, addr(0) + 4, lo - 8, hi - 8, hi] {
            let mut out = Vec::new();
            walk_fp_chain(bad_fp, lo, hi, &mut out);
            assert!(out.is_empty(), "bad_fp={bad_fp:#x} must yield 0 frames");
        }

        // Adversarial 2: self-cycle (`next_fp == fp`) terminates after 1 frame
        let mut out = Vec::new();
        walk_fp_chain(addr(12), lo, hi, &mut out);
        assert_eq!(out.len(), 1);

        // Adversarial 3: backward cycle (`next_fp < fp`) terminates safely
        let mut out = Vec::new();
        walk_fp_chain(addr(16), lo, hi, &mut out);
        assert_eq!(out.len(), 1);

        // Adversarial 4: deep valid chain exceeding MAX_BACKTRACE_FRAMES is strictly capped
        let mut deep_stack = vec![0usize; (MAX_BACKTRACE_FRAMES + 20) * 2];
        let deep_base = deep_stack.as_ptr() as usize;
        for i in 0..(MAX_BACKTRACE_FRAMES + 19) {
            deep_stack[i * 2] = deep_base + (i + 1) * 2 * std::mem::size_of::<usize>();
            deep_stack[i * 2 + 1] = code_a.as_ptr() as usize + 4;
        }
        let deep_ref = std::hint::black_box(&deep_stack);
        let dlo = deep_ref.as_ptr() as usize;
        let dhi = dlo + deep_ref.len() * std::mem::size_of::<usize>();
        let mut out = Vec::new();
        walk_fp_chain(dlo, dlo, dhi, &mut out);
        assert_eq!(out.len(), MAX_BACKTRACE_FRAMES);

        // Adversarial 5: when `out` already holds 1 immediate frame (mirroring `capture_backtrace`),
        // `walk_fp_chain` must still cap total frames at exactly `MAX_BACKTRACE_FRAMES` (128, not 129).
        let mut out_prefilled = vec![PanicFrame {
            func_name: "Immediate".to_owned(),
            file: "trace.mink".to_owned(),
            line: 1,
            col: 1,
        }];
        walk_fp_chain(dlo, dlo, dhi, &mut out_prefilled);
        assert_eq!(out_prefilled.len(), MAX_BACKTRACE_FRAMES);
        assert_eq!(out_prefilled[0].func_name, "Immediate");

        // Adversarial 6: interleaved non-Mink trampoline frames do not shortchange real Mink frames.
        let mut interleave_stack = vec![0usize; (MAX_BACKTRACE_FRAMES * 2 + 10) * 2];
        let ilo_base = interleave_stack.as_ptr() as usize;
        for i in 0..(MAX_BACKTRACE_FRAMES * 2 + 8) {
            interleave_stack[i * 2] = ilo_base + (i + 1) * 2 * std::mem::size_of::<usize>();
            interleave_stack[i * 2 + 1] = if i % 2 == 0 {
                0xdead_beef_cafe // non-Mink trampoline frame
            } else {
                code_a.as_ptr() as usize + 4
            };
        }
        let interleave_ref = std::hint::black_box(&interleave_stack);
        let ilo = interleave_ref.as_ptr() as usize;
        let ihi = ilo + interleave_ref.len() * std::mem::size_of::<usize>();
        let mut out_interleaved = Vec::new();
        walk_fp_chain(ilo, ilo, ihi, &mut out_interleaved);
        assert_eq!(out_interleaved.len(), MAX_BACKTRACE_FRAMES);

        unregister_debug_table(owner);
    }

    #[test]
    fn unified_runtime_panics_all_nine_helpers_recoverable_with_clean_state() {
        let initial_mutator = gc::is_mutator_active();

        // 1. bounds_check: negative index & index >= len
        extern "C" fn trig_oob_neg(_: usize) {
            mink_rt_bounds_check(-1, 5);
        }
        extern "C" fn trig_oob_hi(_: usize) {
            mink_rt_bounds_check(5, 5);
        }
        assert_eq!(
            catch_mink_panic(trig_oob_neg, 0).as_deref(),
            Some("index out of bounds")
        );
        assert_eq!(
            catch_mink_panic(trig_oob_hi, 0).as_deref(),
            Some("index out of bounds")
        );
        mink_rt_bounds_check(0, 5);
        mink_rt_bounds_check(4, 5);

        // 2. slice_bounds_check: negative lo, hi < lo, hi > cap
        extern "C" fn trig_sbounds_neg(_: usize) {
            mink_rt_slice_bounds_check(-1, 2, 5);
        }
        extern "C" fn trig_sbounds_inv(_: usize) {
            mink_rt_slice_bounds_check(3, 1, 5);
        }
        extern "C" fn trig_sbounds_over(_: usize) {
            mink_rt_slice_bounds_check(0, 6, 5);
        }
        assert_eq!(
            catch_mink_panic(trig_sbounds_neg, 0).as_deref(),
            Some("slice bounds out of range")
        );
        assert_eq!(
            catch_mink_panic(trig_sbounds_inv, 0).as_deref(),
            Some("slice bounds out of range")
        );
        assert_eq!(
            catch_mink_panic(trig_sbounds_over, 0).as_deref(),
            Some("slice bounds out of range")
        );
        mink_rt_slice_bounds_check(0, 0, 0);
        mink_rt_slice_bounds_check(1, 5, 5);

        // 3. slice_alloc: negative cap
        extern "C" fn trig_slice_alloc_neg(_: usize) {
            let mut out = MinkSlice {
                ptr: ptr::null_mut(),
                len: 0,
                cap: 0,
            };
            unsafe { mink_rt_slice_alloc(8, 8, -3, 0, &mut out) };
        }
        assert_eq!(
            catch_mink_panic(trig_slice_alloc_neg, 0).as_deref(),
            Some("negative slice capacity in make")
        );

        // 4. slice_alloc_desc: negative cap
        extern "C" fn trig_slice_alloc_desc_neg(_: usize) {
            let desc = MinkTypeDesc {
                size: 16,
                align: 8,
                ptr_bitmap: 0,
                ext_bitmap_ptr: ptr::null(),
                ext_bitmap_words: 0,
            };
            let mut out = MinkSlice {
                ptr: ptr::null_mut(),
                len: 0,
                cap: 0,
            };
            unsafe { mink_rt_slice_alloc_desc(-1, &desc, &mut out) };
        }
        assert_eq!(
            catch_mink_panic(trig_slice_alloc_desc_neg, 0).as_deref(),
            Some("negative slice capacity in make")
        );

        // 5. chan_new: negative cap
        extern "C" fn trig_chan_new_neg(_: usize) {
            let _ = mink_rt_chan_new(8, -2, 0);
        }
        assert_eq!(
            catch_mink_panic(trig_chan_new_neg, 0).as_deref(),
            Some("negative channel capacity in make")
        );

        // 6. chan_new_desc: negative cap
        extern "C" fn trig_chan_new_desc_neg(_: usize) {
            let desc = MinkTypeDesc {
                size: 640,
                align: 8,
                ptr_bitmap: 0,
                ext_bitmap_ptr: ptr::null(),
                ext_bitmap_words: 0,
            };
            let _ = unsafe { mink_rt_chan_new_desc(-5, &desc) };
        }
        assert_eq!(
            catch_mink_panic(trig_chan_new_desc_neg, 0).as_deref(),
            Some("negative channel capacity in make")
        );

        // 7, 8, 9. chan_send, chan_close, select on closed channel
        gc::enter_mutator();
        let ch = mink_rt_chan_new(8, 1, 0);
        let ch_addr = ch as usize;
        gc::pin_external_root(ch_addr);
        gc::leave_mutator();
        unsafe { mink_rt_chan_close(ch) };

        extern "C" fn trig_closed_send(ch_addr: usize) {
            let v: i64 = 42;
            unsafe { mink_rt_chan_send(ch_addr as *mut u8, &v as *const i64 as *const u8) };
        }
        extern "C" fn trig_closed_close(ch_addr: usize) {
            unsafe { mink_rt_chan_close(ch_addr as *mut u8) };
        }
        extern "C" fn trig_closed_select(ch_addr: usize) {
            let mut v: i64 = 99;
            let cases = [MinkSelectCase {
                kind: SELECT_SEND,
                ch: ch_addr as *mut u8,
                val_ptr: &mut v as *mut i64 as *mut u8,
                ok_out: ptr::null_mut(),
            }];
            let _ = unsafe { mink_rt_select(cases.as_ptr(), cases.len(), 0) };
        }

        assert_eq!(
            catch_mink_panic(trig_closed_send, ch_addr).as_deref(),
            Some("send on closed channel")
        );
        assert_eq!(
            catch_mink_panic(trig_closed_close, ch_addr).as_deref(),
            Some("close of closed channel")
        );
        assert_eq!(
            catch_mink_panic(trig_closed_select, ch_addr).as_deref(),
            Some("send on closed channel")
        );

        // Verify channel mutex is NOT poisoned (can still query len/cap cleanly).
        assert_eq!(unsafe { crate::chan::mink_rt_chan_len(ch) }, 0);
        assert_eq!(unsafe { crate::chan::mink_rt_chan_cap(ch) }, 1);
        gc::unpin_external_root(ch_addr);

        // Verify GC mutator active flag was NOT leaked by any recovered helper!
        assert_eq!(gc::is_mutator_active(), initial_mutator);
    }

    #[test]
    fn scoped_capture_isolates_parallel_goroutine_panic_traces() {
        struct GArg {
            tag: usize,
            done: Arc<AtomicBool>,
        }

        extern "C" fn trigger_tagged_panic(tag: usize) {
            let mut buf = [0u8; 32];
            let prefix = b"goroutine-panic-";
            buf[..prefix.len()].copy_from_slice(prefix);
            buf[prefix.len()] = b'0' + (tag as u8);
            let len = prefix.len() + 1;
            unsafe { mink_rt_panic_raise(buf.as_ptr(), len) };
        }

        extern "C" fn goroutine_entry(raw: *mut u8) {
            let arg = unsafe { Box::from_raw(raw as *mut GArg) };
            // Verify goroutine stack bounds match current SP.
            let local: usize = 0;
            let sp = std::hint::black_box(&local as *const usize) as usize;
            let (lo, hi) = current_stack_bounds().expect("goroutine stack bounds available");
            assert!(sp >= lo && sp < hi);

            let recovered = catch_mink_panic(trigger_tagged_panic, arg.tag);
            assert_eq!(
                recovered.as_deref(),
                Some(format!("goroutine-panic-{}", arg.tag).as_str())
            );
            arg.done.store(true, Ordering::Release);
        }

        let mut handles = Vec::new();
        for tid in 0..4usize {
            handles.push(thread::spawn(move || {
                let done = Arc::new(AtomicBool::new(false));
                let done_clone = Arc::clone(&done);
                let ((), traces) = capture_panic_traces_during(|| {
                    let arg = Box::new(GArg {
                        tag: tid,
                        done: done_clone,
                    });
                    sched::mink_rt_go_spawn(goroutine_entry, Box::into_raw(arg) as *mut u8);
                    let deadline = Instant::now() + Duration::from_secs(5);
                    while !done.load(Ordering::Acquire) {
                        assert!(Instant::now() < deadline, "goroutine {tid} timed out");
                        thread::sleep(Duration::from_millis(1));
                    }
                });
                assert_eq!(
                    traces.len(),
                    1,
                    "thread {tid} expected exactly 1 isolated trace, got: {traces:?}"
                );
                assert!(
                    traces[0].contains(&format!("mink panic: goroutine-panic-{tid}")),
                    "unexpected trace for thread {tid}: {}",
                    traces[0]
                );
            }));
        }

        for h in handles {
            h.join().expect("parallel goroutine trace thread panicked");
        }
    }

    #[test]
    fn catch_mink_panic_concurrent_stw_gc_stress_no_uaf_or_mutator_leak() {
        const EXPLICIT_MSG: &str = "concurrent-stw-gc-recover-integrity-payload-0123456789";

        extern "C" fn trig_explicit(_: usize) {
            unsafe { mink_rt_panic_raise(EXPLICIT_MSG.as_ptr(), EXPLICIT_MSG.len()) };
        }
        extern "C" fn trig_oob(_: usize) {
            mink_rt_bounds_check(-1, 5);
        }
        extern "C" fn trig_slice_bounds(_: usize) {
            mink_rt_slice_bounds_check(3, 1, 5);
        }
        extern "C" fn trig_neg_chan(_: usize) {
            let _ = mink_rt_chan_new(8, -1, 0);
        }

        let stop = Arc::new(AtomicBool::new(false));
        let gc_cycles = Arc::new(AtomicU64::new(0));
        let stop_gc = Arc::clone(&stop);
        let cycles_gc = Arc::clone(&gc_cycles);

        let gc_thread = thread::spawn(move || {
            while !stop_gc.load(Ordering::Acquire) {
                gc::mink_rt_gc_collect();
                cycles_gc.fetch_add(1, Ordering::Release);
                thread::yield_now();
            }
        });

        struct JoinGuard {
            stop: Arc<AtomicBool>,
            handle: Option<thread::JoinHandle<()>>,
        }
        impl Drop for JoinGuard {
            fn drop(&mut self) {
                self.stop.store(true, Ordering::Release);
                if let Some(h) = self.handle.take() {
                    let _ = h.join();
                }
            }
        }
        let mut guard = JoinGuard {
            stop: Arc::clone(&stop),
            handle: Some(gc_thread),
        };

        // Run panics on a fresh non-mutator OS thread so `gc::is_mutator_active()` starts `false`.
        let runner = thread::spawn({
            let cycles = Arc::clone(&gc_cycles);
            move || {
                assert!(
                    !gc::is_mutator_active(),
                    "fresh OS test thread must start as non-mutator"
                );
                let cases: &[(extern "C" fn(usize), &str)] = &[
                    (trig_explicit, EXPLICIT_MSG),
                    (trig_oob, "index out of bounds"),
                    (trig_slice_bounds, "slice bounds out of range"),
                    (trig_neg_chan, "negative channel capacity in make"),
                ];
                let deadline = Instant::now() + Duration::from_secs(10);
                let mut iter = 0usize;
                while iter < 300 || cycles.load(Ordering::Acquire) < 25 {
                    assert!(
                        Instant::now() < deadline,
                        "concurrent STW GC stress timed out after {iter} iters, {} GC cycles",
                        cycles.load(Ordering::Acquire)
                    );
                    let (trigger, expected) = cases[iter % cases.len()];
                    let recovered = catch_mink_panic(trigger, 0);
                    assert!(
                        !gc::is_mutator_active(),
                        "mutator active flag leaked after catch_mink_panic on iter {iter}"
                    );
                    assert_eq!(
                        recovered.as_deref(),
                        Some(expected),
                        "recovered panic message corrupted/zeroed under concurrent STW GC on iter {iter}"
                    );
                    iter += 1;
                    if iter.is_multiple_of(16) {
                        thread::yield_now();
                    }
                }
                assert!(!gc::is_mutator_active());
            }
        });

        runner
            .join()
            .expect("concurrent STW GC panic recovery runner panicked");
        stop.store(true, Ordering::Release);
        guard
            .handle
            .take()
            .expect("gc_thread handle")
            .join()
            .expect("concurrent STW GC thread panicked");
        assert!(
            gc_cycles.load(Ordering::Acquire) >= 25,
            "expected >= 25 concurrent STW GC cycles, observed {}",
            gc_cycles.load(Ordering::Acquire)
        );
    }
}
