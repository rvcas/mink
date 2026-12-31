//! M:N (`G` / `M` / `P`) work-stealing goroutine scheduler for the Mink runtime.
//!
//! - **`G` (`Goroutine`)**: lightweight user-space stackful green thread on a demand-paged,
//!   guard-page-protected [`GStack`] with its own target-specific [`CpuContext`] (`x86_64`
//!   Unix ELF/Mach-O, `x86_64` Windows COFF with Win64 TIB & XMM preservation, `aarch64`
//!   Unix ELF/Mach-O) and saved precise [`MinkGcFrame`] root chain.
//! - **`P` (`Processor`)**: logical processor owning a local FIFO/LIFO run queue (`VecDeque`)
//!   with randomized work stealing from sibling `P`s and global queue fairness (every 61 ticks).
//! - **`M` (`Machine`)**: dynamically scaled pool of OS worker threads decoupled from `P`s.
//!   Blocking a `G` on a channel, `select`, or non-blocking netpoller parks `G` off-stack via
//!   `mcall` without blocking `M`. Blocking OS syscalls wrap [`enter_syscall`] / [`exit_syscall`]
//!   (or [`SyscallGuard`]) to leave GC mutator state and hand off `P` to another `M` (spawning
//!   temporary extra `M`s up to `max_workers * 4` and retiring them when idle).

use std::arch::global_asm;
use std::cell::{Cell, RefCell};
use std::collections::VecDeque;
use std::marker::PhantomData;
use std::ptr;
use std::sync::atomic::{AtomicPtr, AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, OnceLock};
use std::thread;

use crate::gc::{self, MinkGcFrame};
use crate::panic::{self, PanicState};
use crate::stack::GStack;

#[cfg(not(any(
    all(target_arch = "x86_64", unix),
    all(target_arch = "x86_64", target_os = "windows"),
    all(target_arch = "aarch64", unix)
)))]
compile_error!("mink-rt scheduler requires x86_64 (Unix/Windows) or aarch64 (Unix)");

// ============================================================================
// Multi-Arch `CpuContext` Layouts & `mink_switch_context` Assembly
// ============================================================================

/// `x86_64` Unix (SysV AMD64) callee-saved register context (56 bytes, align 8).
#[cfg(all(target_arch = "x86_64", unix))]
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

#[cfg(all(target_arch = "x86_64", unix))]
const _: () = {
    assert!(std::mem::size_of::<CpuContext>() == 56);
    assert!(std::mem::align_of::<CpuContext>() == 8);
    assert!(std::mem::offset_of!(CpuContext, rsp) == 0);
    assert!(std::mem::offset_of!(CpuContext, rbx) == 8);
    assert!(std::mem::offset_of!(CpuContext, rbp) == 16);
    assert!(std::mem::offset_of!(CpuContext, r12) == 24);
    assert!(std::mem::offset_of!(CpuContext, r13) == 32);
    assert!(std::mem::offset_of!(CpuContext, r14) == 40);
    assert!(std::mem::offset_of!(CpuContext, r15) == 48);
};

#[cfg(all(target_arch = "x86_64", unix))]
impl CpuContext {
    fn init_for_goroutine(stack: &GStack, entry: usize) -> Self {
        let top = stack.top_aligned();
        // SysV AMD64 initial stack frame:
        // - [top - 8]  = 0 (dummy caller return address -> guarantees `rsp % 16 == 8` on entry)
        // - [top - 16] = `entry` (popped by `ret` in `mink_switch_context`)
        unsafe {
            *((top - 8) as *mut u64) = 0;
            *((top - 16) as *mut u64) = entry as u64;
        }
        Self {
            rsp: (top - 16) as u64,
            ..Default::default()
        }
    }
}

/// `x86_64` Windows (Win64 ABI) callee-saved context including TIB stack bounds & `xmm6..xmm15`
/// (256 bytes, align 16).
#[cfg(all(target_arch = "x86_64", target_os = "windows"))]
#[repr(C, align(16))]
#[derive(Default)]
struct CpuContext {
    rsp: u64,
    rbx: u64,
    rbp: u64,
    rdi: u64,
    rsi: u64,
    r12: u64,
    r13: u64,
    r14: u64,
    r15: u64,
    tib_stack_base: u64,
    tib_stack_limit: u64,
    _pad: u64,
    xmm: [[u64; 2]; 10],
}

#[cfg(all(target_arch = "x86_64", target_os = "windows"))]
const _: () = {
    assert!(std::mem::size_of::<CpuContext>() == 256);
    assert!(std::mem::align_of::<CpuContext>() == 16);
    assert!(std::mem::offset_of!(CpuContext, rsp) == 0);
    assert!(std::mem::offset_of!(CpuContext, rbx) == 8);
    assert!(std::mem::offset_of!(CpuContext, rbp) == 16);
    assert!(std::mem::offset_of!(CpuContext, rdi) == 24);
    assert!(std::mem::offset_of!(CpuContext, rsi) == 32);
    assert!(std::mem::offset_of!(CpuContext, r12) == 40);
    assert!(std::mem::offset_of!(CpuContext, r13) == 48);
    assert!(std::mem::offset_of!(CpuContext, r14) == 56);
    assert!(std::mem::offset_of!(CpuContext, r15) == 64);
    assert!(std::mem::offset_of!(CpuContext, tib_stack_base) == 72);
    assert!(std::mem::offset_of!(CpuContext, tib_stack_limit) == 80);
    assert!(std::mem::offset_of!(CpuContext, xmm) == 96);
};

#[cfg(all(target_arch = "x86_64", target_os = "windows"))]
impl CpuContext {
    fn init_for_goroutine(stack: &GStack, entry: usize) -> Self {
        let top = stack.top_aligned();
        let usable_bottom = stack.usable_bottom();
        // Win64 ABI initial stack frame:
        // - [top - 32 .. top]: 32-byte caller shadow/home space (zeroed even on pooled stacks)
        // - [top - 40]: 0 dummy caller return address (`rsp % 16 == 8` on entry to trampoline)
        // - [top - 48]: `entry` popped by `ret` in `mink_switch_context`
        unsafe {
            ptr::write_bytes((top - 40) as *mut u8, 0, 40);
            *((top - 48) as *mut u64) = entry as u64;
        }
        Self {
            rsp: (top - 48) as u64,
            tib_stack_base: top as u64,
            tib_stack_limit: usable_bottom as u64,
            ..Default::default()
        }
    }
}

/// `aarch64` Unix (AAPCS64 / Apple ARM64) callee-saved register context (176 bytes, align 16).
/// Never touches platform-reserved `x18`.
#[cfg(all(target_arch = "aarch64", unix))]
#[repr(C, align(16))]
#[derive(Default)]
struct CpuContext {
    x19: u64,
    x20: u64,
    x21: u64,
    x22: u64,
    x23: u64,
    x24: u64,
    x25: u64,
    x26: u64,
    x27: u64,
    x28: u64,
    x29: u64,
    x30: u64,
    sp: u64,
    _pad: u64,
    d8: u64,
    d9: u64,
    d10: u64,
    d11: u64,
    d12: u64,
    d13: u64,
    d14: u64,
    d15: u64,
}

#[cfg(all(target_arch = "aarch64", unix))]
const _: () = {
    assert!(std::mem::size_of::<CpuContext>() == 176);
    assert!(std::mem::align_of::<CpuContext>() == 16);
    assert!(std::mem::offset_of!(CpuContext, x19) == 0);
    assert!(std::mem::offset_of!(CpuContext, x20) == 8);
    assert!(std::mem::offset_of!(CpuContext, x21) == 16);
    assert!(std::mem::offset_of!(CpuContext, x22) == 24);
    assert!(std::mem::offset_of!(CpuContext, x23) == 32);
    assert!(std::mem::offset_of!(CpuContext, x24) == 40);
    assert!(std::mem::offset_of!(CpuContext, x25) == 48);
    assert!(std::mem::offset_of!(CpuContext, x26) == 56);
    assert!(std::mem::offset_of!(CpuContext, x27) == 64);
    assert!(std::mem::offset_of!(CpuContext, x28) == 72);
    assert!(std::mem::offset_of!(CpuContext, x29) == 80);
    assert!(std::mem::offset_of!(CpuContext, x30) == 88);
    assert!(std::mem::offset_of!(CpuContext, sp) == 96);
    assert!(std::mem::offset_of!(CpuContext, d8) == 112);
    assert!(std::mem::offset_of!(CpuContext, d15) == 168);
};

#[cfg(all(target_arch = "aarch64", unix))]
impl CpuContext {
    fn init_for_goroutine(stack: &GStack, entry: usize) -> Self {
        let top = stack.top_aligned();
        // AArch64 requires `sp % 16 == 0` on function entry; `ret` jumps to `x30`.
        Self {
            sp: top as u64,
            x29: 0,
            x30: entry as u64,
            ..Default::default()
        }
    }
}

// 1. x86_64 Unix ELF (Linux / BSD)
#[cfg(all(target_arch = "x86_64", unix, not(target_vendor = "apple")))]
global_asm!(
    ".text",
    ".p2align 4",
    ".globl mink_switch_context",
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

// 2. x86_64 Apple Mach-O (explicit `_` prefix, no `.type`)
#[cfg(all(target_arch = "x86_64", unix, target_vendor = "apple"))]
global_asm!(
    ".text",
    ".p2align 4",
    ".globl _mink_switch_context",
    "_mink_switch_context:",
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

// 3. x86_64 Windows COFF (Win64 ABI + NT_TIB stack bounds + xmm6..xmm15, no `.type`)
#[cfg(all(target_arch = "x86_64", target_os = "windows"))]
global_asm!(
    ".text",
    ".p2align 4",
    ".globl mink_switch_context",
    "mink_switch_context:",
    "mov [rcx + 0],  rsp",
    "mov [rcx + 8],  rbx",
    "mov [rcx + 16], rbp",
    "mov [rcx + 24], rdi",
    "mov [rcx + 32], rsi",
    "mov [rcx + 40], r12",
    "mov [rcx + 48], r13",
    "mov [rcx + 56], r14",
    "mov [rcx + 64], r15",
    "mov rax, qword ptr gs:[0x08]",
    "mov [rcx + 72], rax",
    "mov rax, qword ptr gs:[0x10]",
    "mov [rcx + 80], rax",
    "movups [rcx + 96],  xmm6",
    "movups [rcx + 112], xmm7",
    "movups [rcx + 128], xmm8",
    "movups [rcx + 144], xmm9",
    "movups [rcx + 160], xmm10",
    "movups [rcx + 176], xmm11",
    "movups [rcx + 192], xmm12",
    "movups [rcx + 208], xmm13",
    "movups [rcx + 224], xmm14",
    "movups [rcx + 240], xmm15",
    "mov rax, [rdx + 72]",
    "mov qword ptr gs:[0x08], rax",
    "mov rax, [rdx + 80]",
    "mov qword ptr gs:[0x10], rax",
    "mov rsp, [rdx + 0]",
    "mov rbx, [rdx + 8]",
    "mov rbp, [rdx + 16]",
    "mov rdi, [rdx + 24]",
    "mov rsi, [rdx + 32]",
    "mov r12, [rdx + 40]",
    "mov r13, [rdx + 48]",
    "mov r14, [rdx + 56]",
    "mov r15, [rdx + 64]",
    "movups xmm6,  [rdx + 96]",
    "movups xmm7,  [rdx + 112]",
    "movups xmm8,  [rdx + 128]",
    "movups xmm9,  [rdx + 144]",
    "movups xmm10, [rdx + 160]",
    "movups xmm11, [rdx + 176]",
    "movups xmm12, [rdx + 192]",
    "movups xmm13, [rdx + 208]",
    "movups xmm14, [rdx + 224]",
    "movups xmm15, [rdx + 240]",
    "ret",
);

// 4. aarch64 Unix ELF (Linux / BSD; routes `sp` through `x9`, never touches `x18`)
#[cfg(all(target_arch = "aarch64", unix, not(target_vendor = "apple")))]
global_asm!(
    ".text",
    ".p2align 2",
    ".globl mink_switch_context",
    ".type mink_switch_context, %function",
    "mink_switch_context:",
    "stp x19, x20, [x0, #0]",
    "stp x21, x22, [x0, #16]",
    "stp x23, x24, [x0, #32]",
    "stp x25, x26, [x0, #48]",
    "stp x27, x28, [x0, #64]",
    "stp x29, x30, [x0, #80]",
    "mov x9, sp",
    "str x9, [x0, #96]",
    "stp d8,  d9,  [x0, #112]",
    "stp d10, d11, [x0, #128]",
    "stp d12, d13, [x0, #144]",
    "stp d14, d15, [x0, #160]",
    "ldp x19, x20, [x1, #0]",
    "ldp x21, x22, [x1, #16]",
    "ldp x23, x24, [x1, #32]",
    "ldp x25, x26, [x1, #48]",
    "ldp x27, x28, [x1, #64]",
    "ldp x29, x30, [x1, #80]",
    "ldr x9, [x1, #96]",
    "mov sp, x9",
    "ldp d8,  d9,  [x1, #112]",
    "ldp d10, d11, [x1, #128]",
    "ldp d12, d13, [x1, #144]",
    "ldp d14, d15, [x1, #160]",
    "ret",
);

// 5. aarch64 Apple Mach-O (explicit `_` prefix, no `.type`, routes `sp` via `x9`, never touches `x18`)
#[cfg(all(target_arch = "aarch64", unix, target_vendor = "apple"))]
global_asm!(
    ".text",
    ".p2align 2",
    ".globl _mink_switch_context",
    "_mink_switch_context:",
    "stp x19, x20, [x0, #0]",
    "stp x21, x22, [x0, #16]",
    "stp x23, x24, [x0, #32]",
    "stp x25, x26, [x0, #48]",
    "stp x27, x28, [x0, #64]",
    "stp x29, x30, [x0, #80]",
    "mov x9, sp",
    "str x9, [x0, #96]",
    "stp d8,  d9,  [x0, #112]",
    "stp d10, d11, [x0, #128]",
    "stp d12, d13, [x0, #144]",
    "stp d14, d15, [x0, #160]",
    "ldp x19, x20, [x1, #0]",
    "ldp x21, x22, [x1, #16]",
    "ldp x23, x24, [x1, #32]",
    "ldp x25, x26, [x1, #48]",
    "ldp x27, x28, [x1, #64]",
    "ldp x29, x30, [x1, #80]",
    "ldr x9, [x1, #96]",
    "mov sp, x9",
    "ldp d8,  d9,  [x1, #112]",
    "ldp d10, d11, [x1, #128]",
    "ldp d12, d13, [x1, #144]",
    "ldp d14, d15, [x1, #160]",
    "ret",
);

unsafe extern "C" {
    fn mink_switch_context(from: *mut CpuContext, to: *const CpuContext);
}

// ============================================================================
// Goroutine, Decoupled M/P State & Syscall Handoff
// ============================================================================

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GStatus {
    Runnable = 0,
    Running = 1,
    Syscall = 2,
    Parked = 3,
    Dead = 4,
}

impl GStatus {
    fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::Runnable,
            1 => Self::Running,
            2 => Self::Syscall,
            3 => Self::Parked,
            4 => Self::Dead,
            _ => unreachable!("invalid GStatus discriminant"),
        }
    }
}

/// A lightweight Mink goroutine (`G`).
pub(crate) struct Goroutine {
    #[allow(dead_code)]
    id: u64,
    ctx: CpuContext,
    stack: GStack,
    entry: extern "C" fn(*mut u8),
    /// GC-heap-allocated argument pack struct (kept rooted for the lifetime of this `G`).
    arg_ptr: *mut u8,
    /// Saved precise GC root frame head whenever this `G` is NOT currently executing on an `M`.
    gc_root_top: *mut MinkGcFrame,
    /// Saved per-goroutine panic/recover state whenever this `G` is NOT executing on an `M`
    /// (`None` in the common zero-defer/non-panicking case so switches pay zero copy cost).
    panic_state: Option<Box<PanicState>>,
    /// Index of this `Goroutine` inside `ALL_GOROUTINES` (maintained under its mutex for O(1) removal).
    all_idx: usize,
    status: AtomicU8,
}

impl Goroutine {
    #[inline]
    fn status(&self) -> GStatus {
        GStatus::from_u8(self.status.load(Ordering::Acquire))
    }

    #[inline]
    fn set_status(&self, s: GStatus) {
        self.status.store(s as u8, Ordering::Release);
    }
}

// SAFETY: A `Goroutine` is owned by at most one `M` or waitlist at a time; handoffs happen
// off-stack via `YieldAction` after `mink_switch_context` completes.
unsafe impl Send for Goroutine {}

/// Wrapper around `*mut Goroutine` for storage in scheduler queues.
#[derive(Clone, Copy)]
struct GPtr(*mut Goroutine);

unsafe impl Send for GPtr {}

const LOCAL_GFREE_CAP: usize = 64;
const GFREE_BATCH: usize = 32;
const MAX_GLOBAL_GFREE: usize = 16384;

/// Action executed on `M`'s OS stack immediately after a `G` yields off its own stack.
type ParkCallback = Box<dyn FnOnce(*mut Goroutine) + Send>;

enum YieldAction {
    None,
    Requeue,
    Park(ParkCallback),
    /// Zero-allocation park callback taking `(g_ptr, stack_ctx_ptr)`.
    ParkRaw(fn(*mut Goroutine, *mut u8), *mut u8),
    Finish,
}

struct MachineTls {
    /// Currently attached logical processor `P` (`None` while detached in a blocking syscall).
    p_index: Option<usize>,
    m_ctx: CpuContext,
    current_g: *mut Goroutine,
    yield_action: YieldAction,
    /// Set by `exit_syscall_slow_switch` when `G` already left GC mutator state before switching to `M`.
    mutator_left: bool,
    /// Mirror of `TLS_SYSCALL.len()` so hot-path channel checks need only one TLS load.
    in_syscall_depth: u32,
    rng_state: u64,
    /// Lock-free per-`M` cache of finished `Goroutine` structs + warm stacks (Go's `p.gFree`).
    gfree: Vec<GPtr>,
}

#[derive(Clone, Copy, Debug)]
struct SyscallFrame {
    was_mutator_active: bool,
    detached_p: Option<usize>,
    marked_g_syscall: bool,
}

thread_local! {
    /// Raw pointer to the active worker `M`'s stack-pinned `MachineTls` (`null` outside workers).
    /// Eliminates `RefCell` borrow tracking and `Option` checks on every goroutine/channel switch.
    static TLS_M: Cell<*mut MachineTls> = const { Cell::new(ptr::null_mut()) };
    static TLS_SYSCALL: RefCell<Vec<SyscallFrame>> = const { RefCell::new(Vec::new()) };
}

struct TlsMGuard;

impl Drop for TlsMGuard {
    fn drop(&mut self) {
        let _ = TLS_M.try_with(|c| c.set(ptr::null_mut()));
    }
}

const LOCAL_RUNQ_LEN: usize = 256;
const LOCAL_RUNQ_MASK: usize = LOCAL_RUNQ_LEN - 1;

/// Logical processor (`P`) with a lock-free `runnext` single-slot fast path and a lock-free
/// 256-slot Go-style circular ring buffer (`runq_head`, `runq_tail`, `runq`).
struct Processor {
    /// Go-style single-slot LIFO handoff (checked before `runq`, lock-free).
    runnext: AtomicPtr<Goroutine>,
    runq_head: AtomicU32,
    runq_tail: AtomicU32,
    runq: [AtomicPtr<Goroutine>; LOCAL_RUNQ_LEN],
}

impl Processor {
    fn new() -> Self {
        Self {
            runnext: AtomicPtr::new(ptr::null_mut()),
            runq_head: AtomicU32::new(0),
            runq_tail: AtomicU32::new(0),
            runq: std::array::from_fn(|_| AtomicPtr::new(ptr::null_mut())),
        }
    }

    /// Lock-free single-producer push onto this `P`'s local ring buffer (owner `M` only).
    /// Returns `false` if full (`256` entries).
    #[inline]
    fn push_local(&self, g_ptr: *mut Goroutine) -> bool {
        let h = self.runq_head.load(Ordering::Acquire);
        let t = self.runq_tail.load(Ordering::Relaxed);
        if t.wrapping_sub(h) < LOCAL_RUNQ_LEN as u32 {
            self.runq[(t as usize) & LOCAL_RUNQ_MASK].store(g_ptr, Ordering::Relaxed);
            self.runq_tail.store(t.wrapping_add(1), Ordering::Release);
            return true;
        }
        false
    }

    /// Lock-free pop from the head of this `P`'s local ring buffer (owner `M` only).
    #[inline]
    fn pop_local(&self) -> Option<*mut Goroutine> {
        loop {
            let h = self.runq_head.load(Ordering::Acquire);
            let t = self.runq_tail.load(Ordering::Relaxed);
            if t == h {
                return None;
            }
            let g = self.runq[(h as usize) & LOCAL_RUNQ_MASK].load(Ordering::Relaxed);
            if self
                .runq_head
                .compare_exchange_weak(h, h.wrapping_add(1), Ordering::AcqRel, Ordering::Relaxed)
                .is_ok()
            {
                return Some(g);
            }
        }
    }

    /// Lock-free steal of half of this `P`'s ring buffer into `out` (Go's `runqgrab`).
    /// Safe to call from any stealing `M` or from the owning `M` during overflow spill.
    #[inline]
    fn steal_half(&self, out: &mut [*mut Goroutine; LOCAL_RUNQ_LEN / 2]) -> usize {
        loop {
            let h = self.runq_head.load(Ordering::Acquire);
            let t = self.runq_tail.load(Ordering::Acquire);
            let n = t.wrapping_sub(h);
            if n == 0 {
                return 0;
            }
            if n > LOCAL_RUNQ_LEN as u32 {
                // Transient inconsistent `(h, t)` snapshot under rapid wrap; retry.
                continue;
            }
            let take = (n - n / 2) as usize; // ceil(n / 2)
            for (i, slot) in out.iter_mut().take(take).enumerate() {
                *slot = self.runq[(h.wrapping_add(i as u32) as usize) & LOCAL_RUNQ_MASK]
                    .load(Ordering::Relaxed);
            }
            if self
                .runq_head
                .compare_exchange_weak(
                    h,
                    h.wrapping_add(take as u32),
                    Ordering::AcqRel,
                    Ordering::Relaxed,
                )
                .is_ok()
            {
                return take;
            }
        }
    }
}

struct WakeState {
    /// Unowned `P` indices (`0..max_workers`) available to be claimed by an `M`.
    idle_ps: Vec<usize>,
    /// Total live OS worker `M` threads (normal + temporary syscall-compensating extras).
    total_m: usize,
    /// Number of `M` threads currently detached inside a blocking syscall (`GStatus::Syscall`).
    in_syscall_m: usize,
    /// Number of normal `M` threads currently parked on `wake_cv` (holding no `P`).
    idle_m: usize,
    /// Number of `notify_one()` wakeups sent to parked `M`s not yet consumed.
    pending_wakes: usize,
    /// Peak normal worker count (`<= max_workers`).
    peak: usize,
    /// Monotonic wake sequence counter.
    signals: u64,
    /// Monotonic worker thread ID for naming `mink-m-{id}`.
    next_m_id: usize,
}

impl WakeState {
    #[inline]
    fn push_idle_p(&mut self, p_idx: usize) {
        self.idle_ps.push(p_idx);
        IDLE_PS_COUNT.store(self.idle_ps.len(), Ordering::SeqCst);
    }

    #[inline]
    fn pop_idle_p(&mut self) -> Option<usize> {
        let p = self.idle_ps.pop();
        IDLE_PS_COUNT.store(self.idle_ps.len(), Ordering::SeqCst);
        p
    }

    #[inline]
    fn take_preferred_idle_p(&mut self, preferred: usize) -> Option<usize> {
        let p = if let Some(pos) = self.idle_ps.iter().position(|&p| p == preferred) {
            Some(self.idle_ps.swap_remove(pos))
        } else {
            self.idle_ps.pop()
        };
        IDLE_PS_COUNT.store(self.idle_ps.len(), Ordering::SeqCst);
        p
    }
}

/// Global scheduler state coordinating all `P`s, the global overflow run queue, and dynamically
/// scaled worker `M`s (including Go-style `P`-handoff compensating `M`s during blocking syscalls).
struct Scheduler {
    processors: Vec<Processor>,
    global_runq: Mutex<VecDeque<GPtr>>,
    global_runq_len: AtomicUsize,
    /// Global overflow pool of recycled `Dead` goroutines + warm stacks (bounded by `MAX_GLOBAL_GFREE`).
    global_gfree: Mutex<Vec<GPtr>>,
    wake_state: Mutex<WakeState>,
    wake_cv: Condvar,
    signal_seq: AtomicU64,
    max_workers: usize,
    max_total_m: usize,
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
    pub syscall_handoffs: u64,
    pub extra_workers: usize,
}

static NEXT_G_ID: AtomicU64 = AtomicU64::new(1);
static TOTAL_SPAWNED: AtomicU64 = AtomicU64::new(0);
static TOTAL_COMPLETED: AtomicU64 = AtomicU64::new(0);
static TOTAL_STEALS: AtomicU64 = AtomicU64::new(0);
static SYSCALL_HANDOFFS: AtomicU64 = AtomicU64::new(0);
static WORKER_COUNT: AtomicUsize = AtomicUsize::new(0);
static EXTRA_WORKERS: AtomicUsize = AtomicUsize::new(0);
static MAX_WORKERS: AtomicUsize = AtomicUsize::new(0);
static PEAK_WORKERS: AtomicUsize = AtomicUsize::new(0);
static PARKED_WORKERS: AtomicUsize = AtomicUsize::new(0);
static RUNNABLE_COUNT: AtomicUsize = AtomicUsize::new(0);
static IDLE_PS_COUNT: AtomicUsize = AtomicUsize::new(0);
static SPINNING_WORKERS: AtomicUsize = AtomicUsize::new(0);

static SCHEDULER: OnceLock<Scheduler> = OnceLock::new();
static ALL_GOROUTINES: OnceLock<Mutex<Vec<GPtr>>> = OnceLock::new();

fn all_goroutines() -> &'static Mutex<Vec<GPtr>> {
    ALL_GOROUTINES.get_or_init(|| Mutex::new(Vec::new()))
}

fn sync_worker_counters(st: &mut WakeState, max_workers: usize) {
    let normal = st.total_m.min(max_workers);
    let extra = st.total_m.saturating_sub(max_workers);
    if normal > st.peak {
        st.peak = normal;
        PEAK_WORKERS.store(st.peak, Ordering::Relaxed);
    }
    WORKER_COUNT.store(normal, Ordering::Relaxed);
    EXTRA_WORKERS.store(extra, Ordering::Relaxed);
}

/// Returns a snapshot of M:N scheduler counters.
pub fn sched_stats() -> SchedStats {
    SchedStats {
        worker_threads: WORKER_COUNT.load(Ordering::Relaxed),
        max_workers: MAX_WORKERS.load(Ordering::Relaxed),
        peak_workers: PEAK_WORKERS.load(Ordering::Relaxed),
        parked_workers: PARKED_WORKERS.load(Ordering::Relaxed),
        total_spawned: TOTAL_SPAWNED.load(Ordering::Acquire),
        total_completed: TOTAL_COMPLETED.load(Ordering::Acquire),
        total_steals: TOTAL_STEALS.load(Ordering::Relaxed),
        syscall_handoffs: SYSCALL_HANDOFFS.load(Ordering::Relaxed),
        extra_workers: EXTRA_WORKERS.load(Ordering::Relaxed),
    }
}

/// Returns `[usable_bottom, usable_top)` of the currently running goroutine's [`GStack`],
/// or `None` when called on an OS thread.
#[inline(never)]
pub(crate) fn current_goroutine_stack_bounds() -> Option<(usize, usize)> {
    TLS_M
        .try_with(|cell| {
            let m_ptr = cell.get();
            if m_ptr.is_null() {
                return None;
            }
            // SAFETY: `m_ptr` points to `worker_loop`'s live `MachineTls` on this OS thread.
            let m = unsafe { &*m_ptr };
            if m.current_g.is_null() {
                return None;
            }
            // SAFETY: `m.current_g` is exclusively executing on this `M` worker thread.
            let g = unsafe { &*m.current_g };
            Some((g.stack.usable_bottom(), g.stack.usable_top() as usize))
        })
        .ok()
        .flatten()
}

#[cold]
#[inline(never)]
fn init_scheduler() -> Scheduler {
    let max_p = thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(2)
        .clamp(2, 8);
    MAX_WORKERS.store(max_p, Ordering::Relaxed);
    IDLE_PS_COUNT.store(max_p, Ordering::SeqCst);
    let processors = (0..max_p).map(|_| Processor::new()).collect();
    Scheduler {
        processors,
        global_runq: Mutex::new(VecDeque::new()),
        global_runq_len: AtomicUsize::new(0),
        global_gfree: Mutex::new(Vec::new()),
        wake_state: Mutex::new(WakeState {
            idle_ps: (0..max_p).rev().collect(),
            total_m: 0,
            in_syscall_m: 0,
            idle_m: 0,
            pending_wakes: 0,
            peak: 0,
            signals: 0,
            next_m_id: 0,
        }),
        wake_cv: Condvar::new(),
        signal_seq: AtomicU64::new(0),
        max_workers: max_p,
        max_total_m: max_p * 4,
    }
}

/// Initializes the M:N scheduler's `P` slots lazily without eagerly spawning OS worker threads.
/// Worker `M` threads are spawned on demand up to `max_workers` (and up to `max_workers * 4`
/// temporarily during blocking syscall `P`-handoffs) as goroutines are scheduled.
#[inline(never)]
fn get_scheduler() -> &'static Scheduler {
    SCHEDULER.get_or_init(init_scheduler)
}

#[inline(never)]
fn spawn_worker_thread(sched: &'static Scheduler, p_idx: usize, m_id: usize) {
    let res = thread::Builder::new()
        .name(format!("mink-m-{m_id}"))
        .spawn(move || worker_loop(p_idx));
    if res.is_err() {
        let mut st = sched.wake_state.lock().expect("wake state lock poisoned");
        st.push_idle_p(p_idx);
        st.total_m = st.total_m.saturating_sub(1);
        sync_worker_counters(&mut st, sched.max_workers);
    }
}

/// Wakes a parked `M` thread if one is idle, or dynamically spawns a new `M` thread taking an
/// unreserved idle `P` up to `(max_workers + in_syscall_m).min(max_total_m)`.
///
/// Lock-free fast path (Go `wakep`): skips the `wake_state` mutex and kernel futex wakeup when
/// no `P` is idle or at least one `M` is already spinning (paired via `SeqCst` with
/// `RUNNABLE_COUNT` and the post-unspin / pre-park rechecks to guarantee zero missed wakeups).
fn wake_or_spawn_worker(sched: &'static Scheduler) {
    if IDLE_PS_COUNT.load(Ordering::SeqCst) == 0 || SPINNING_WORKERS.load(Ordering::SeqCst) > 0 {
        return;
    }
    let spawn_info = {
        let mut st = sched.wake_state.lock().expect("wake state lock poisoned");
        st.signals = st.signals.wrapping_add(1);
        sched.signal_seq.store(st.signals, Ordering::Release);
        let unreserved_ps = st.idle_ps.len().saturating_sub(st.pending_wakes);
        let allowed_m = (sched.max_workers + st.in_syscall_m).min(sched.max_total_m);
        if unreserved_ps == 0 {
            None
        } else if st.idle_m > st.pending_wakes {
            st.pending_wakes += 1;
            sched.wake_cv.notify_one();
            if st.in_syscall_m > 0 {
                SYSCALL_HANDOFFS.fetch_add(1, Ordering::Relaxed);
            }
            None
        } else if st.total_m < allowed_m {
            let p_idx = st.pop_idle_p().expect("idle_ps verified non-empty");
            let m_id = st.next_m_id;
            st.next_m_id += 1;
            st.total_m += 1;
            sync_worker_counters(&mut st, sched.max_workers);
            if st.in_syscall_m > 0 {
                SYSCALL_HANDOFFS.fetch_add(1, Ordering::Relaxed);
            }
            Some((p_idx, m_id))
        } else {
            None
        }
    };

    if let Some((p_idx, m_id)) = spawn_info {
        spawn_worker_thread(sched, p_idx, m_id);
    }
}

/// Returns `p_idx` to `idle_ps` on entering a blocking syscall and immediately hands it off to
/// an idle or compensating `M` if any runnable goroutines exist in the scheduler.
fn handoff_p_on_syscall(sched: &'static Scheduler, p_idx: usize) {
    let spawn_info = {
        let mut st = sched.wake_state.lock().expect("wake state lock poisoned");
        st.in_syscall_m += 1;
        st.push_idle_p(p_idx);
        if RUNNABLE_COUNT.load(Ordering::SeqCst) > 0 {
            st.signals = st.signals.wrapping_add(1);
            sched.signal_seq.store(st.signals, Ordering::Release);
            let unreserved_ps = st.idle_ps.len().saturating_sub(st.pending_wakes);
            let allowed_m = (sched.max_workers + st.in_syscall_m).min(sched.max_total_m);
            if unreserved_ps == 0 {
                None
            } else if st.idle_m > st.pending_wakes {
                st.pending_wakes += 1;
                sched.wake_cv.notify_one();
                SYSCALL_HANDOFFS.fetch_add(1, Ordering::Relaxed);
                None
            } else if st.total_m < allowed_m {
                let handoff_p = st.pop_idle_p().expect("just pushed p_idx");
                let m_id = st.next_m_id;
                st.next_m_id += 1;
                st.total_m += 1;
                sync_worker_counters(&mut st, sched.max_workers);
                SYSCALL_HANDOFFS.fetch_add(1, Ordering::Relaxed);
                Some((handoff_p, m_id))
            } else {
                None
            }
        } else {
            None
        }
    };

    if let Some((handoff_p, m_id)) = spawn_info {
        spawn_worker_thread(sched, handoff_p, m_id);
    }
}

/// Marks the calling thread/goroutine as entering a potentially blocking OS syscall or C FFI call.
///
/// - Nested-safe with per-level mutator tracking:
///   - Outermost entry: records `was_mutator_active`, transitions `G` to `GStatus::Syscall` and
///     detaches `P` (if on a goroutine), pushes the outermost frame, leaves GC mutator state
///     (if active), and hands off `P` to an idle or temporary compensating `M`.
///   - Nested entry (e.g., `mink_rt_os_read_file` called after re-entering mutator state inside
///     an outer `mink_rt_gc_enter_syscall()`): pushes a nested frame recording the current
///     `gc::is_mutator_active()` and calls `gc::leave_mutator()` if active, WITHOUT
///     double-detaching `P`, mutating `GStatus`, or double-incrementing `syscall_handoffs`.
#[inline(never)]
pub(crate) fn enter_syscall() {
    let nested = is_in_syscall();
    let was_active = gc::is_mutator_active();

    if nested {
        TLS_SYSCALL.with(|cell| {
            cell.borrow_mut().push(SyscallFrame {
                was_mutator_active: was_active,
                detached_p: None,
                marked_g_syscall: false,
            });
        });
        let m_ptr = TLS_M.with(Cell::get);
        if !m_ptr.is_null() {
            unsafe { (*m_ptr).in_syscall_depth += 1 };
        }
        // Leave GC mutator strictly AFTER releasing the `TLS_SYSCALL` borrow!
        if was_active {
            gc::leave_mutator();
        }
        return;
    }

    // Outermost entry: transition G -> Syscall and detach P BEFORE leaving mutator state
    // so STW sees consistent G/M root ownership.
    let m_ptr = TLS_M.with(Cell::get);
    let (detached_p, marked_g) = if !m_ptr.is_null() {
        let m = unsafe { &mut *m_ptr };
        m.in_syscall_depth += 1;
        if !m.current_g.is_null() {
            // SAFETY: `m.current_g` is exclusively executing on this `M`.
            unsafe { (*m.current_g).set_status(GStatus::Syscall) };
            (m.p_index.take(), true)
        } else {
            (None, false)
        }
    } else {
        (None, false)
    };

    TLS_SYSCALL.with(|cell| {
        cell.borrow_mut().push(SyscallFrame {
            was_mutator_active: was_active,
            detached_p,
            marked_g_syscall: marked_g,
        });
    });

    // Leave GC mutator state BEFORE acquiring `wake_state` or spawning a compensating thread.
    if was_active {
        gc::leave_mutator();
    }

    if let Some(p_idx) = detached_p {
        handoff_p_on_syscall(get_scheduler(), p_idx);
    }
}

/// Pops the top [`SyscallFrame`] from the calling thread's `TLS_SYSCALL` stack.
///
/// Kept `#[inline(never)]` so LLVM cannot hoist or cache TLS addresses across
/// `mink_switch_context` inside [`exit_syscall`] under `--release`.
#[inline(never)]
fn pop_syscall_frame() -> (Option<SyscallFrame>, bool) {
    let res = TLS_SYSCALL.with(|cell| {
        let mut stack = cell.borrow_mut();
        let Some(frame) = stack.pop() else {
            return (None, false);
        };
        (Some(frame), stack.is_empty())
    });
    if res.0.is_some() {
        let m_ptr = TLS_M.with(Cell::get);
        if !m_ptr.is_null() {
            unsafe { (*m_ptr).in_syscall_depth = (*m_ptr).in_syscall_depth.saturating_sub(1) };
        }
    }
    res
}

/// Fast-path syscall exit on a goroutine that immediately reacquired `p_idx`.
#[inline(never)]
fn finish_exit_syscall_fast(p_idx: usize, was_mutator_active: bool) {
    let m_ptr = TLS_M.with(Cell::get);
    debug_assert!(!m_ptr.is_null(), "exit_syscall fast path outside M");
    unsafe {
        (*m_ptr).p_index = Some(p_idx);
    }
    if was_mutator_active {
        gc::enter_mutator();
    }
    let m = unsafe { &*m_ptr };
    if !m.current_g.is_null() {
        // SAFETY: `m.current_g` is exclusively executing on this `M`.
        unsafe { (*m.current_g).set_status(GStatus::Running) };
    }
}

/// Pre-switch preparation for slow-path syscall exit (`exitsyscall0`), executing strictly
/// before `mink_switch_context` so TLS accesses cannot be hoisted across OS-thread migration.
#[inline(never)]
fn prepare_exit_syscall_slow_switch() -> (*mut CpuContext, *const CpuContext) {
    // Unconditionally enter mutator briefly so STW cannot observe the `M -> G` `root_top`
    // transfer window, and unconditionally leave mutator right before switching to `M` so
    // `worker_loop` never parks/retires an active mutator!
    gc::enter_mutator();
    let saved_root = gc::swap_root_top(ptr::null_mut());
    let saved_panic = panic::take_panic_state_if_active();
    let m_ptr = TLS_M.with(Cell::get);
    debug_assert!(!m_ptr.is_null(), "exit_syscall slow path outside M");
    let ctxs = unsafe {
        let m = &mut *m_ptr;
        let g = &mut *m.current_g;
        g.gc_root_top = saved_root;
        g.panic_state = saved_panic;
        g.set_status(GStatus::Runnable);
        m.yield_action = YieldAction::Requeue;
        m.mutator_left = true;
        (&mut g.ctx as *mut CpuContext, &m.m_ctx as *const CpuContext)
    };
    gc::leave_mutator();
    ctxs
}

/// Slow-path syscall exit (`exitsyscall0`): switches off `G`'s stack onto `M` and resumes
/// on whichever `M`+`P` picks `G` back up from `global_runq`.
///
/// Contains ZERO direct `thread_local!` accesses so `--release` builds never cache
/// `M0`'s TLS base across `mink_switch_context`.
#[inline(never)]
fn exit_syscall_slow_switch(was_mutator_active: bool) {
    let (g_ctx_ptr, m_ctx_ptr) = prepare_exit_syscall_slow_switch();

    // SAFETY: Switches to M's stack; resumes inside this exact frame once a P picks up G
    // from `global_runq` (after `worker_loop` enters mutator and restores root/panic state).
    unsafe {
        mink_switch_context(g_ctx_ptr, m_ctx_ptr);
    }
    if !was_mutator_active {
        gc::leave_mutator();
    }
}

/// Marks the calling thread/goroutine as returning from a blocking OS syscall or C FFI call.
///
/// - Spurious exit (stack empty): safe no-op.
/// - Nested exit (stack still non-empty after pop): restores GC mutator state if and only if
///   this nested level transitioned `active: true -> false`, leaving `GStatus::Syscall` and
///   detached `P` owned by the enclosing outer syscall.
/// - Outermost exit (stack becomes empty):
///   - External OS thread: re-enters GC mutator if `frame.was_mutator_active`.
///   - Goroutine fast path: decrements `in_syscall_m`, reclaims `old_p` (or any idle `P`),
///     re-enters GC mutator, and restores `GStatus::Running`.
///   - Goroutine slow path (Go `exitsyscall0`): saves `G`'s context and GC roots while
///     temporarily active, switches off `G`'s stack to `M` (which requeues `G` on
///     `global_runq` and parks or retires `M`), and resumes on a fresh `M`+`P`.
#[inline(never)]
pub(crate) fn exit_syscall() {
    let (frame, is_outermost) = pop_syscall_frame();

    let Some(frame) = frame else {
        return;
    };

    if !is_outermost {
        // Nested exit: `TLS_SYSCALL` borrow is already released before `gc::enter_mutator()`.
        if frame.was_mutator_active {
            gc::enter_mutator();
        }
        return;
    }

    // Outermost exit (`len: 1 -> 0`): `TLS_SYSCALL` is already empty so slow-path `G`
    // migration to another `M` leaves both `M`s with clean TLS.
    if !frame.marked_g_syscall {
        if frame.was_mutator_active {
            gc::enter_mutator();
        }
        return;
    }

    // Goroutine on an M worker: decrement `in_syscall_m` and try fast re-acquire of `old_p`
    // (or any idle P).
    let sched = get_scheduler();
    let reacquired_p = if let Some(old_p) = frame.detached_p {
        let mut st = sched.wake_state.lock().expect("wake state lock poisoned");
        st.in_syscall_m = st.in_syscall_m.saturating_sub(1);
        st.take_preferred_idle_p(old_p)
    } else {
        None
    };

    if let Some(p_idx) = reacquired_p {
        finish_exit_syscall_fast(p_idx, frame.was_mutator_active);
        return;
    }

    // Slow path (Go `exitsyscall0`): all Ps are currently busy on other Ms.
    exit_syscall_slow_switch(frame.was_mutator_active);
}

/// RAII guard pairing [`enter_syscall`] and [`exit_syscall`] around blocking OS I/O.
///
/// Intentionally `!Send` so it cannot be dropped on a different OS thread than it was entered on.
pub(crate) struct SyscallGuard {
    _not_send: PhantomData<*mut ()>,
}

impl SyscallGuard {
    #[inline(never)]
    pub(crate) fn enter() -> Self {
        enter_syscall();
        Self {
            _not_send: PhantomData,
        }
    }
}

impl Drop for SyscallGuard {
    #[inline(never)]
    fn drop(&mut self) {
        exit_syscall();
    }
}

/// Returns `true` if the calling OS thread is currently executing inside a Mink goroutine `G`.
///
/// Uses `try_with` so calls during thread-local teardown never panic.
/// Marked `#[inline(never)]` so LLVM never hoists TLS addresses across goroutine migration points.
#[inline(never)]
pub(crate) fn is_on_goroutine() -> bool {
    TLS_M
        .try_with(|cell| {
            let m_ptr = cell.get();
            !m_ptr.is_null() && unsafe { !(*m_ptr).current_g.is_null() }
        })
        .unwrap_or(false)
}

/// Returns `true` if the calling OS thread is currently inside at least one
/// [`enter_syscall`] / [`SyscallGuard`] scope.
///
/// Uses `try_with` so calls during thread-local teardown never panic.
/// Marked `#[inline(never)]` so LLVM never hoists TLS addresses across goroutine migration points.
#[inline(never)]
pub(crate) fn is_in_syscall() -> bool {
    TLS_SYSCALL
        .try_with(|cell| !cell.borrow().is_empty())
        .unwrap_or(false)
}

/// Returns `true` if the calling OS thread is executing a goroutine `G` that is currently
/// attached to the scheduler (not detached inside a blocking syscall) and can safely yield
/// or park off-stack via [`park_current`].
#[inline(never)]
pub(crate) fn can_park_goroutine() -> bool {
    !parkable_current_g().is_null()
}

/// Single-TLS-load hot-path helper: returns the active `*mut Goroutine` if and only if the caller
/// is executing a goroutine attached to an `M` and NOT inside a blocking syscall (otherwise null).
#[inline(never)]
pub(crate) fn parkable_current_g() -> *mut Goroutine {
    TLS_M
        .try_with(|cell| {
            let m_ptr = cell.get();
            if m_ptr.is_null() {
                ptr::null_mut()
            } else {
                // SAFETY: `m_ptr` points to `worker_loop`'s live stack-pinned `MachineTls`.
                let m = unsafe { &*m_ptr };
                if m.in_syscall_depth == 0 {
                    m.current_g
                } else {
                    ptr::null_mut()
                }
            }
        })
        .unwrap_or(ptr::null_mut())
}

/// Enumerates every live goroutine's saved `(gc_root_top, arg_ptr)` for STW GC root scanning.
pub(crate) fn collect_goroutine_roots(mut visitor: impl FnMut(*mut MinkGcFrame, usize)) {
    let list = all_goroutines()
        .lock()
        .expect("all_goroutines lock poisoned");
    for &GPtr(g_ptr) in list.iter() {
        // SAFETY: Called during STW; `g_ptr` is alive until removed under this same lock.
        let g = unsafe { &*g_ptr };
        let st = g.status();
        if st != GStatus::Dead {
            // While `Running` or `Syscall`, `g` is actively on an `M`'s stack and its live
            // `MinkGcFrame` chain is scanned via `M`'s `MutatorState.root_top`.
            let frame = if matches!(st, GStatus::Running | GStatus::Syscall) {
                ptr::null_mut()
            } else {
                g.gc_root_top
            };
            visitor(frame, g.arg_ptr as usize);
        }
    }
}

/// Enqueues a runnable goroutine onto the current `P`'s local run queue (or `runnext` slot when
/// `prefer_next` is true) or onto the global run queue, waking or spawning an `M` if needed.
#[inline(never)]
fn schedule_goroutine_impl(g_ptr: *mut Goroutine, prefer_next: bool) {
    let sched = get_scheduler();
    // SAFETY: Caller has unique ownership of `g_ptr` transitioning into Runnable.
    unsafe {
        (*g_ptr).set_status(GStatus::Runnable);
    }

    // Increment `RUNNABLE_COUNT` BEFORE pushing `g_ptr` into any queue so a concurrent worker
    // popping `g_ptr` can never underflow `RUNNABLE_COUNT`, and paired with `SeqCst` in
    // `wake_or_spawn_worker` / `park_or_retire_holding_p` to guarantee zero missed wakeups.
    RUNNABLE_COUNT.fetch_add(1, Ordering::SeqCst);

    let m_ptr = TLS_M.with(Cell::get);
    let pushed_local = if !m_ptr.is_null()
        && let Some(p_idx) = unsafe { (*m_ptr).p_index }
    {
        let proc = &sched.processors[p_idx];
        let to_push = if prefer_next {
            let displaced = proc.runnext.swap(g_ptr, Ordering::AcqRel);
            if displaced.is_null() {
                wake_or_spawn_worker(sched);
                return;
            }
            displaced
        } else {
            g_ptr
        };
        if !proc.push_local(to_push) {
            // Local 256-slot ring buffer is full: spill half + `to_push` to `global_runq` (Go's `runqputslow`).
            let mut spilled = [ptr::null_mut(); LOCAL_RUNQ_LEN / 2];
            let n = proc.steal_half(&mut spilled);
            let mut global = sched.global_runq.lock().expect("global runq poisoned");
            for &gp in &spilled[..n] {
                global.push_back(GPtr(gp));
            }
            global.push_back(GPtr(to_push));
            sched.global_runq_len.store(global.len(), Ordering::Release);
        }
        true
    } else {
        false
    };

    if !pushed_local {
        let mut global = sched.global_runq.lock().expect("global runq poisoned");
        global.push_back(GPtr(g_ptr));
        sched.global_runq_len.store(global.len(), Ordering::Release);
    }
    wake_or_spawn_worker(sched);
}

/// Enqueues a runnable goroutine onto the current `P`'s local run queue (when called from an `M`
/// currently holding a `P`) or onto the global run queue, waking or spawning an `M`.
#[inline(never)]
pub(crate) fn schedule_goroutine(g_ptr: *mut Goroutine) {
    schedule_goroutine_impl(g_ptr, false);
}

/// Enqueues a runnable goroutine into the current `P`'s lock-free `runnext` slot for immediate
/// cache-local handoff (used when waking a channel partner goroutine).
#[inline(never)]
pub(crate) fn schedule_goroutine_next(g_ptr: *mut Goroutine) {
    schedule_goroutine_impl(g_ptr, true);
}

#[inline(never)]
fn prepare_park_action(action: YieldAction) -> (*mut CpuContext, *const CpuContext) {
    debug_assert!(
        can_park_goroutine(),
        "park_current called outside goroutine or while detached in syscall"
    );
    // Save `G`'s GC root chain, panic state, and transition `G` out of `Running` BEFORE switching
    // to `M`. `M` remains an active mutator across the switch so back-to-back goroutine handoffs
    // pay ZERO global `MUTATOR_STATE` atomic RMWs (`worker_loop` leaves mutator only on STW or idle).
    let saved_root = gc::swap_root_top(ptr::null_mut());
    let saved_panic = panic::take_panic_state_if_active();
    let m_ptr = TLS_M.with(Cell::get);
    debug_assert!(!m_ptr.is_null(), "park_current called outside M");
    unsafe {
        let m = &mut *m_ptr;
        let g = &mut *m.current_g;
        g.gc_root_top = saved_root;
        g.panic_state = saved_panic;
        g.set_status(GStatus::Parked);
        m.yield_action = action;
        (&mut g.ctx as *mut CpuContext, &m.m_ctx as *const CpuContext)
    }
}

/// Parks the currently executing goroutine `G` off its stack, invoking `on_park(g_ptr)` on `M`'s
/// OS stack AFTER `G`'s registers and GC root chain are completely saved.
///
/// Must only be called when [`can_park_goroutine`] is `true`.
#[inline(never)]
pub(crate) fn park_current(on_park: ParkCallback) {
    let (g_ctx_ptr, m_ctx_ptr) = prepare_park_action(YieldAction::Park(on_park));

    // SAFETY: Switches off `G`'s stack to `M`'s scheduler stack; resumes when `G` is unparked.
    unsafe {
        mink_switch_context(g_ctx_ptr, m_ctx_ptr);
    }
}

/// Zero-allocation variant of [`park_current`] passing a stack-pinned `ctx` pointer to `on_park`.
///
/// # Safety
/// `ctx` must remain valid until `on_park` finishes executing on `M`'s stack (guaranteed when
/// `ctx` lives on `G`'s stack and `on_park` never accesses `ctx` after rescheduling `g_ptr`).
#[inline(never)]
pub(crate) unsafe fn park_current_raw(on_park: fn(*mut Goroutine, *mut u8), ctx: *mut u8) {
    let (g_ctx_ptr, m_ctx_ptr) = prepare_park_action(YieldAction::ParkRaw(on_park, ctx));

    // SAFETY: Switches off `G`'s stack to `M`'s scheduler stack; resumes when `G` is unparked.
    unsafe {
        mink_switch_context(g_ctx_ptr, m_ctx_ptr);
    }
}

#[inline(never)]
fn prepare_gosched() -> (*mut CpuContext, *const CpuContext) {
    let saved_root = gc::swap_root_top(ptr::null_mut());
    let saved_panic = panic::take_panic_state_if_active();
    let m_ptr = TLS_M.with(Cell::get);
    debug_assert!(!m_ptr.is_null(), "gosched called outside M");
    unsafe {
        let m = &mut *m_ptr;
        let g = &mut *m.current_g;
        g.gc_root_top = saved_root;
        g.panic_state = saved_panic;
        g.set_status(GStatus::Runnable);
        m.yield_action = YieldAction::Requeue;
        (&mut g.ctx as *mut CpuContext, &m.m_ctx as *const CpuContext)
    }
}

/// Cooperatively yields the currently executing goroutine back to its `P` run queue.
#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn mink_rt_gosched() {
    if !can_park_goroutine() {
        gc::mink_rt_gc_safepoint();
        thread::yield_now();
        return;
    }
    let (g_ctx_ptr, m_ctx_ptr) = prepare_gosched();

    // SAFETY: Switches to `M`'s scheduler stack, which re-enqueues `G`.
    unsafe {
        mink_switch_context(g_ctx_ptr, m_ctx_ptr);
    }
}

/// Reads the current goroutine's entry thunk and argument pointer on initial startup.
///
/// Kept `#[inline(never)]` so [`goroutine_entry_trampoline`] holds zero TLS addresses across
/// `entry(arg_ptr)` (which may migrate this goroutine to another OS worker `M`).
#[inline(never)]
fn fetch_goroutine_entry() -> (extern "C" fn(*mut u8), *mut u8) {
    let m_ptr = TLS_M.with(Cell::get);
    debug_assert!(!m_ptr.is_null(), "goroutine trampoline outside M");
    unsafe {
        let g = &*(*m_ptr).current_g;
        (g.entry, g.arg_ptr)
    }
}

/// Marks the currently executing goroutine `Dead` and detaches its GC/panic state before the
/// final context switch back to its current OS worker `M`.
#[inline(never)]
fn prepare_finish_current_goroutine() -> (*mut CpuContext, *const CpuContext) {
    let _ = gc::swap_root_top(ptr::null_mut());
    let _ = panic::take_panic_state_if_active();
    let m_ptr = TLS_M.with(Cell::get);
    debug_assert!(!m_ptr.is_null(), "goroutine finish outside M");
    unsafe {
        let m = &mut *m_ptr;
        let g = &mut *m.current_g;
        g.gc_root_top = ptr::null_mut();
        g.panic_state = None;
        g.set_status(GStatus::Dead);
        m.yield_action = YieldAction::Finish;
        (&mut g.ctx as *mut CpuContext, &m.m_ctx as *const CpuContext)
    }
}

/// Finalizes a returning goroutine on whichever OS worker `M` it ended up on.
///
/// Contains ZERO direct `thread_local!` accesses so even unwinding a leaked syscall frame
/// via `exit_syscall()` (which itself may migrate `G`) never reuses a stale TLS base.
#[inline(never)]
fn finish_current_goroutine() -> ! {
    // Defensive cleanup: if a goroutine returned with an unmatched raw C-ABI
    // `mink_rt_gc_enter_syscall()`, unwind its syscall stack so `M` never leaks
    // `TLS_SYSCALL` or `in_syscall_m` to subsequent goroutines.
    while is_in_syscall() {
        exit_syscall();
    }

    // Record completion immediately on user-function return before contending on `STW_SYNC`
    // or `ALL_GOROUTINES`.
    TOTAL_COMPLETED.fetch_add(1, Ordering::Release);

    let (g_ctx_ptr, m_ctx_ptr) = prepare_finish_current_goroutine();

    // SAFETY: Never returns; `M` frees this `G` and returns its guarded stack to the pool.
    unsafe {
        mink_switch_context(g_ctx_ptr, m_ctx_ptr);
    }
    unreachable!("finished goroutine must never be resumed");
}

/// Entry trampoline executed on every brand-new goroutine's fresh guarded stack.
///
/// Intentionally holds ZERO direct `thread_local!` accesses so LLVM cannot cache initial
/// worker `M0`'s TLS base across `entry(arg_ptr)` after goroutine migration to `M1`.
#[inline(never)]
extern "C" fn goroutine_entry_trampoline() -> ! {
    let (entry, arg_ptr) = fetch_goroutine_entry();

    // Run the Mink thunk function for `go expr(...)`.
    entry(arg_ptr);

    finish_current_goroutine();
}

/// Attempts to pop a recycled `Dead` goroutine (with warm stack) from the calling `M`'s local
/// `gfree` cache, refilling in batches from `sched.global_gfree` when empty.
fn acquire_recycled_g(sched: &Scheduler) -> Option<*mut Goroutine> {
    // 1. Lock-free pop from local M gfree cache (when called from a worker M).
    let m_ptr = TLS_M.with(Cell::get);
    if !m_ptr.is_null()
        && let Some(GPtr(p)) = unsafe { (*m_ptr).gfree.pop() }
    {
        return Some(p);
    }

    // 2. Batch-refill from global gfree pool.
    let mut batch = Vec::new();
    let on_m = !m_ptr.is_null();
    {
        let mut global = sched.global_gfree.lock().expect("global gfree poisoned");
        let want = if on_m { GFREE_BATCH } else { 1 };
        let take = global.len().min(want);
        if take == 0 {
            return None;
        }
        let start = global.len() - take;
        batch.extend(global.drain(start..));
    }
    let GPtr(first) = batch.pop()?;
    if !batch.is_empty() && !m_ptr.is_null() {
        unsafe { (*m_ptr).gfree.extend(batch) };
    }
    Some(first)
}

/// Removes a batch of dead overflow goroutines from `ALL_GOROUTINES` in O(1) each and drops them
/// (returning their guarded stacks to `StackPool` outside the `ALL_GOROUTINES` lock).
fn drop_dead_goroutines(mut dead: Vec<GPtr>) {
    if dead.is_empty() {
        return;
    }
    {
        let mut all = all_goroutines()
            .lock()
            .expect("all_goroutines lock poisoned");
        for &GPtr(g_ptr) in &dead {
            // SAFETY: Under `ALL_GOROUTINES` lock, `g_ptr` is uniquely owned and `Dead`.
            let idx = unsafe { (*g_ptr).all_idx };
            if idx < all.len() && all[idx].0 == g_ptr {
                all.swap_remove(idx);
                if idx < all.len() {
                    let moved = all[idx].0;
                    unsafe { (*moved).all_idx = idx };
                }
            } else if let Some(pos) = all.iter().position(|x| x.0 == g_ptr) {
                all.swap_remove(pos);
                if pos < all.len() {
                    let moved = all[pos].0;
                    unsafe { (*moved).all_idx = pos };
                }
            }
        }
    }
    for GPtr(g_ptr) in dead.drain(..) {
        // SAFETY: `g_ptr` is dead, off-stack, and removed from `ALL_GOROUTINES`.
        unsafe {
            let _ = Box::from_raw(g_ptr);
        }
    }
}

/// Returns a batch of dead recycled goroutines to `sched.global_gfree` up to `MAX_GLOBAL_GFREE`,
/// dropping any overflow outside the global pool lock.
fn flush_to_global_gfree(sched: &Scheduler, mut batch: Vec<GPtr>) {
    if batch.is_empty() {
        return;
    }
    let excess = {
        let mut global = sched.global_gfree.lock().expect("global gfree poisoned");
        let avail = MAX_GLOBAL_GFREE.saturating_sub(global.len());
        let keep = batch.len().min(avail);
        global.extend(batch.drain(..keep));
        batch
    };
    drop_dead_goroutines(excess);
}

/// Spawns a new Mink goroutine (`go fn(args...)`) onto the M:N work-stealing scheduler.
///
/// `entry` is a compiler-generated thunk taking `arg_ptr` (a GC-heap-allocated struct containing
/// the eagerly evaluated call arguments).
#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn mink_rt_go_spawn(entry: extern "C" fn(*mut u8), arg_ptr: *mut u8) {
    let sched = get_scheduler();
    let id = NEXT_G_ID.fetch_add(1, Ordering::Relaxed);
    let trace_id = panic::current_trace_capture_id();
    let initial_panic = if trace_id != 0 {
        Some(Box::new(PanicState {
            trace_capture_id: trace_id,
            ..PanicState::default()
        }))
    } else {
        None
    };

    let g_ptr = if let Some(recycled) = acquire_recycled_g(sched) {
        // SAFETY: `recycled` is uniquely owned and in `GStatus::Dead` (skipped by STW GC)
        // until `schedule_goroutine` publishes `GStatus::Runnable` with Release ordering.
        unsafe {
            let g = &mut *recycled;
            g.id = id;
            g.ctx = CpuContext::init_for_goroutine(
                &g.stack,
                goroutine_entry_trampoline as *const () as usize,
            );
            g.entry = entry;
            g.arg_ptr = arg_ptr;
            g.gc_root_top = ptr::null_mut();
            g.panic_state = initial_panic;
        }
        crate::stack::record_cached_stack_reused();
        recycled
    } else {
        let stack = GStack::new();
        let ctx = CpuContext::init_for_goroutine(
            &stack,
            goroutine_entry_trampoline as *const () as usize,
        );
        let g = Box::new(Goroutine {
            id,
            ctx,
            stack,
            entry,
            arg_ptr,
            gc_root_top: ptr::null_mut(),
            panic_state: initial_panic,
            all_idx: 0,
            status: AtomicU8::new(GStatus::Dead as u8),
        });
        let ptr = Box::into_raw(g);
        {
            let mut all = all_goroutines()
                .lock()
                .expect("all_goroutines lock poisoned");
            let idx = all.len();
            unsafe { (*ptr).all_idx = idx };
            all.push(GPtr(ptr));
        }
        ptr
    };

    TOTAL_SPAWNED.fetch_add(1, Ordering::Relaxed);
    schedule_goroutine(g_ptr);
}

struct MainRunCtx {
    entry: extern "C" fn(*mut u8),
    arg_ptr: *mut u8,
    done: std::sync::Arc<(Mutex<bool>, Condvar)>,
}

extern "C" fn run_main_trampoline(raw: *mut u8) {
    // SAFETY: `raw` points to a heap-boxed `MainRunCtx` owned uniquely by this trampoline.
    let ctx = unsafe { Box::from_raw(raw as *mut MainRunCtx) };
    let done = std::sync::Arc::clone(&ctx.done);
    (ctx.entry)(ctx.arg_ptr);
    let (lock, cv) = &*done;
    let mut finished = lock.lock().expect("main done lock poisoned");
    *finished = true;
    cv.notify_one();
}

/// Runs `entry(arg_ptr)` as the initial main goroutine on Mink's M:N scheduler (matching Go's
/// `runtime.main`) and blocks the calling OS thread outside GC mutator state until it returns.
#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn mink_rt_run_main(entry: extern "C" fn(*mut u8), arg_ptr: *mut u8) {
    let was_active = gc::is_mutator_active();
    if was_active {
        gc::leave_mutator();
    }
    let done = std::sync::Arc::new((Mutex::new(false), Condvar::new()));
    let ctx = Box::new(MainRunCtx {
        entry,
        arg_ptr,
        done: std::sync::Arc::clone(&done),
    });
    mink_rt_go_spawn(run_main_trampoline, Box::into_raw(ctx).cast::<u8>());
    let (lock, cv) = &*done;
    let mut finished = lock.lock().expect("main done lock poisoned");
    while !*finished {
        finished = cv.wait(finished).expect("main done condvar wait failed");
    }
    drop(finished);
    if was_active {
        gc::enter_mutator();
    }
}

fn find_runnable(
    sched: &Scheduler,
    p_idx: usize,
    ticks: u64,
    rng: &mut u64,
    allow_steal_runnext: bool,
) -> Option<*mut Goroutine> {
    // 1. Every 61 ticks, check the global queue first to prevent starvation (Go's exact rule).
    if ticks.is_multiple_of(61) && sched.global_runq_len.load(Ordering::Acquire) > 0 {
        let mut global = sched.global_runq.lock().expect("global runq poisoned");
        if let Some(GPtr(g)) = global.pop_front() {
            sched.global_runq_len.store(global.len(), Ordering::Release);
            RUNNABLE_COUNT.fetch_sub(1, Ordering::AcqRel);
            return Some(g);
        }
        sched.global_runq_len.store(0, Ordering::Release);
    }

    let local_p = &sched.processors[p_idx];

    // 2a. Lock-free local `P.runnext` fast path (zero mutex!).
    let next = local_p.runnext.swap(ptr::null_mut(), Ordering::AcqRel);
    if !next.is_null() {
        RUNNABLE_COUNT.fetch_sub(1, Ordering::AcqRel);
        return Some(next);
    }

    // 2b. Lock-free pop from local P ring buffer.
    if let Some(g) = local_p.pop_local() {
        RUNNABLE_COUNT.fetch_sub(1, Ordering::AcqRel);
        return Some(g);
    }

    // 3. Batch-pull from global run queue into local P (skip lock completely when empty).
    if sched.global_runq_len.load(Ordering::Acquire) > 0 {
        let active_workers = WORKER_COUNT.load(Ordering::Acquire).max(1);
        let mut global = sched.global_runq.lock().expect("global runq poisoned");
        if let Some(GPtr(first)) = global.pop_front() {
            let share = (global.len() / active_workers).clamp(0, 64);
            for _ in 0..share {
                if let Some(GPtr(extra)) = global.pop_front() {
                    if !local_p.push_local(extra) {
                        global.push_front(GPtr(extra));
                        break;
                    }
                } else {
                    break;
                }
            }
            sched.global_runq_len.store(global.len(), Ordering::Release);
            RUNNABLE_COUNT.fetch_sub(1, Ordering::AcqRel);
            return Some(first);
        }
        sched.global_runq_len.store(0, Ordering::Release);
    }

    // 4. Lock-free work-steal of half of another P's ring buffer in pseudo-random victim order.
    let n = sched.processors.len();
    if n > 1 {
        let start = (xorshift64(rng) as usize) % n;
        let mut stolen = [ptr::null_mut(); LOCAL_RUNQ_LEN / 2];
        for step in 0..n {
            let victim = (start + step) % n;
            if victim == p_idx {
                continue;
            }
            let vp = &sched.processors[victim];
            let count = vp.steal_half(&mut stolen);
            if count > 0 {
                let first = stolen[0];
                for &extra in &stolen[1..count] {
                    if !local_p.push_local(extra) {
                        let mut global = sched.global_runq.lock().expect("global runq poisoned");
                        global.push_back(GPtr(extra));
                        sched.global_runq_len.store(global.len(), Ordering::Release);
                    }
                }
                TOTAL_STEALS.fetch_add(1, Ordering::Relaxed);
                RUNNABLE_COUNT.fetch_sub(1, Ordering::AcqRel);
                return Some(first);
            } else if allow_steal_runnext {
                let stolen_next = vp.runnext.swap(ptr::null_mut(), Ordering::AcqRel);
                if !stolen_next.is_null() {
                    TOTAL_STEALS.fetch_add(1, Ordering::Relaxed);
                    RUNNABLE_COUNT.fetch_sub(1, Ordering::AcqRel);
                    return Some(stolen_next);
                }
            }
        }
    }

    None
}

/// Acquires an idle `P` for an `M` that currently holds no `P` (after slow-path `exit_syscall`),
/// retiring the `M` if `total_m > max_workers`, or parking indefinitely until work arrives.
fn acquire_p_or_park_or_retire(sched: &Scheduler) -> Option<usize> {
    let mut st = sched.wake_state.lock().expect("wake state lock poisoned");
    if !st.idle_ps.is_empty() && RUNNABLE_COUNT.load(Ordering::SeqCst) > 0 {
        return Some(st.pop_idle_p().expect("idle_ps verified non-empty"));
    }
    if st.total_m > sched.max_workers {
        st.total_m -= 1;
        sync_worker_counters(&mut st, sched.max_workers);
        return None;
    }
    st.idle_m += 1;
    PARKED_WORKERS.fetch_add(1, Ordering::Relaxed);
    let mut current_sig = st.signals;
    loop {
        if !st.idle_ps.is_empty()
            && (st.signals != current_sig || RUNNABLE_COUNT.load(Ordering::SeqCst) > 0)
        {
            break;
        }
        current_sig = st.signals;
        st = sched
            .wake_cv
            .wait(st)
            .expect("scheduler condvar wait failed");
        st.pending_wakes = st.pending_wakes.saturating_sub(1);
    }
    st.idle_m = st.idle_m.saturating_sub(1);
    PARKED_WORKERS.fetch_sub(1, Ordering::Relaxed);
    Some(st.pop_idle_p().expect("idle_ps non-empty on wake"))
}

/// Releases `p_idx` when no runnable work is found, retiring temporary extra `M` threads when
/// `total_m > max_workers` or parking normal `M` threads on `wake_cv` with 0% idle CPU.
fn park_or_retire_holding_p(sched: &Scheduler, p_idx: usize, sig_before: u64) -> Option<usize> {
    let mut st = sched.wake_state.lock().expect("wake state lock poisoned");
    // Publish `p_idx` to `idle_ps` and `IDLE_PS_COUNT` FIRST, then recheck `RUNNABLE_COUNT`
    // with SeqCst (Dekker pairing with `schedule_goroutine`: RUNNABLE_COUNT++ -> IDLE_PS_COUNT).
    st.push_idle_p(p_idx);
    if st.signals != sig_before || RUNNABLE_COUNT.load(Ordering::SeqCst) > 0 {
        return Some(st.pop_idle_p().expect("just pushed p_idx"));
    }
    if st.total_m > sched.max_workers {
        st.total_m -= 1;
        sync_worker_counters(&mut st, sched.max_workers);
        return None;
    }
    st.idle_m += 1;
    PARKED_WORKERS.fetch_add(1, Ordering::Relaxed);
    let mut current_sig = sig_before;
    loop {
        if !st.idle_ps.is_empty()
            && (st.signals != current_sig || RUNNABLE_COUNT.load(Ordering::SeqCst) > 0)
        {
            break;
        }
        current_sig = st.signals;
        st = sched
            .wake_cv
            .wait(st)
            .expect("scheduler condvar wait failed");
        st.pending_wakes = st.pending_wakes.saturating_sub(1);
    }
    st.idle_m = st.idle_m.saturating_sub(1);
    PARKED_WORKERS.fetch_sub(1, Ordering::Relaxed);
    Some(st.pop_idle_p().expect("idle_ps non-empty on wake"))
}

fn worker_loop(initial_p: usize) {
    let mut m = Box::new(MachineTls {
        p_index: Some(initial_p),
        m_ctx: CpuContext::default(),
        current_g: ptr::null_mut(),
        yield_action: YieldAction::None,
        mutator_left: false,
        in_syscall_depth: 0,
        rng_state: 0x9e37_79b9_7f4a_7c15u64
            ^ ((initial_p as u64 + 1).wrapping_mul(0xbf58_476d_1ce4_e5b9)),
        gfree: Vec::with_capacity(LOCAL_GFREE_CAP),
    });
    let m_raw: *mut MachineTls = &mut *m;
    TLS_M.with(|c| c.set(m_raw));
    let _tls_guard = TlsMGuard;

    let sched = get_scheduler();
    let mut ticks = 0u64;
    let mut mutator_active = false;

    loop {
        if mutator_active && gc::stop_world_requested() {
            gc::leave_mutator();
            mutator_active = false;
        }

        // SAFETY: `m_raw` points to our owned `Box<MachineTls>` on this OS thread, and no
        // goroutine is executing while `worker_loop` accesses `*m_raw`.
        let p_opt = unsafe { (*m_raw).p_index };
        let p_idx = match p_opt {
            Some(p) => p,
            None => {
                if mutator_active {
                    gc::leave_mutator();
                    mutator_active = false;
                }
                match acquire_p_or_park_or_retire(sched) {
                    Some(p) => {
                        unsafe { (*m_raw).p_index = Some(p) };
                        p
                    }
                    None => break,
                }
            }
        };

        ticks = ticks.wrapping_add(1);
        let mut sig_before = sched.signal_seq.load(Ordering::Acquire);
        let mut next_g = find_runnable(
            sched,
            p_idx,
            ticks,
            unsafe { &mut (*m_raw).rng_state },
            false,
        );

        if next_g.is_none() {
            // Leaving active mutator state before flushing `gfree`, spinning, or parking so STW GC
            // is never delayed by an idle worker.
            if mutator_active {
                gc::leave_mutator();
                mutator_active = false;
            }
            // Queue is currently empty — flush any thread-local `gfree` goroutines to
            // `global_gfree` before spinning/parking so other threads (including non-M callers
            // like JIT `main`) immediately reuse warm stacks instead of allocating fresh ones.
            let local_free = unsafe {
                if (*m_raw).gfree.is_empty() {
                    Vec::new()
                } else {
                    std::mem::take(&mut (*m_raw).gfree)
                }
            };
            if !local_free.is_empty() {
                flush_to_global_gfree(sched, local_free);
            }
            // Go-style idle spin: keeps `SPINNING_WORKERS > 0` during rapid channel handoffs so
            // senders skip the `wake_state` mutex/futex, steals sibling `runq` immediately (attempt 0),
            // and defers stealing sibling `runnext` slots until late in the spin window so cache-local
            // unbuffered ping-pong stays on a single core without cross-core spinlock bouncing.
            SPINNING_WORKERS.fetch_add(1, Ordering::SeqCst);
            for attempt in 0..160u32 {
                if gc::stop_world_requested() {
                    break;
                }
                for _ in 0..16 {
                    std::hint::spin_loop();
                }
                if attempt == 152 {
                    thread::yield_now();
                }
                sig_before = sched.signal_seq.load(Ordering::Acquire);
                let steal_runnext = attempt >= 144;
                next_g = find_runnable(
                    sched,
                    p_idx,
                    ticks,
                    unsafe { &mut (*m_raw).rng_state },
                    steal_runnext,
                );
                if next_g.is_some() {
                    break;
                }
            }
            SPINNING_WORKERS.fetch_sub(1, Ordering::SeqCst);
            if next_g.is_none() {
                // Mandatory post-unspin recheck paired with `SPINNING_WORKERS` in
                // `wake_or_spawn_worker`: guarantees zero missed wakeups across all queues & runnext.
                sig_before = sched.signal_seq.load(Ordering::Acquire);
                next_g = find_runnable(
                    sched,
                    p_idx,
                    ticks,
                    unsafe { &mut (*m_raw).rng_state },
                    true,
                );
            }
        }

        let Some(g_ptr) = next_g else {
            unsafe { (*m_raw).p_index = None };
            match park_or_retire_holding_p(sched, p_idx, sig_before) {
                Some(new_p) => {
                    unsafe { (*m_raw).p_index = Some(new_p) };
                    continue;
                }
                None => break,
            }
        };

        // Enter active mutator state ONLY when transitioning from idle/STW (back-to-back switches
        // stay active continuously with zero global `MUTATOR_STATE` atomic RMWs).
        if !mutator_active {
            gc::enter_mutator();
            mutator_active = true;
        }
        let (m_ctx_ptr, g_ctx_ptr, g_root_top, g_panic) = unsafe {
            (*m_raw).current_g = g_ptr;
            (*m_raw).yield_action = YieldAction::None;
            (*m_raw).mutator_left = false;
            let g = &mut *g_ptr;
            g.set_status(GStatus::Running);
            let root = std::mem::replace(&mut g.gc_root_top, ptr::null_mut());
            (
                &mut (*m_raw).m_ctx as *mut CpuContext,
                &g.ctx as *const CpuContext,
                root,
                g.panic_state.take(),
            )
        };
        let _ = gc::swap_root_top(g_root_top);
        panic::restore_panic_state(g_panic);

        // SAFETY: Switches to `G`'s stack until `G` yields, parks, slow-exits syscall, or finishes.
        unsafe {
            mink_switch_context(m_ctx_ptr, g_ctx_ptr);
        }

        // Back on `M`'s OS stack (`G` already saved `gc_root_top` and updated status).
        let (action, left) = unsafe {
            (*m_raw).current_g = ptr::null_mut();
            let act = std::mem::replace(&mut (*m_raw).yield_action, YieldAction::None);
            let left = std::mem::replace(&mut (*m_raw).mutator_left, false);
            (act, left)
        };
        if left {
            mutator_active = false;
        }

        match action {
            YieldAction::None => {}
            YieldAction::Requeue => {
                schedule_goroutine(g_ptr);
            }
            YieldAction::Park(on_park) => {
                on_park(g_ptr);
            }
            YieldAction::ParkRaw(on_park, ctx) => {
                on_park(g_ptr, ctx);
            }
            YieldAction::Finish => {
                // Clear `arg_ptr` so GC never retains dead argument packs; `status` is already `Dead`.
                unsafe {
                    (*g_ptr).arg_ptr = ptr::null_mut();
                }
                crate::stack::record_cached_stack_returned();
                let mut spill = Vec::new();
                unsafe {
                    (*m_raw).gfree.push(GPtr(g_ptr));
                    if (*m_raw).gfree.len() > LOCAL_GFREE_CAP {
                        let keep = (*m_raw).gfree.len() - GFREE_BATCH;
                        spill.extend((*m_raw).gfree.drain(keep..));
                    }
                }
                if !spill.is_empty() {
                    flush_to_global_gfree(sched, spill);
                }
            }
        }
    }

    if mutator_active {
        gc::leave_mutator();
    }

    // Retiring temporary extra `M` worker: clear TLS_M before dropping `m`, return any cached
    // goroutines to `global_gfree`, drop overflow cleanly, and unregister from GC `MUTATORS`.
    drop(_tls_guard);
    let leftover = std::mem::take(&mut m.gfree);
    flush_to_global_gfree(sched, leftover);
    gc::unregister_current_thread_mutator();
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

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Barrier};
    use std::time::{Duration, Instant};

    use super::*;

    #[test]
    fn cpu_context_layout_and_field_offsets() {
        #[cfg(all(target_arch = "x86_64", unix))]
        {
            assert_eq!(std::mem::size_of::<CpuContext>(), 56);
            assert_eq!(std::mem::align_of::<CpuContext>(), 8);
            assert_eq!(std::mem::offset_of!(CpuContext, rsp), 0);
            assert_eq!(std::mem::offset_of!(CpuContext, r15), 48);
        }

        #[cfg(all(target_arch = "x86_64", target_os = "windows"))]
        {
            assert_eq!(std::mem::size_of::<CpuContext>(), 256);
            assert_eq!(std::mem::align_of::<CpuContext>(), 16);
            assert_eq!(std::mem::offset_of!(CpuContext, tib_stack_base), 72);
            assert_eq!(std::mem::offset_of!(CpuContext, tib_stack_limit), 80);
            assert_eq!(std::mem::offset_of!(CpuContext, xmm), 96);
        }

        #[cfg(all(target_arch = "aarch64", unix))]
        {
            assert_eq!(std::mem::size_of::<CpuContext>(), 176);
            assert_eq!(std::mem::align_of::<CpuContext>(), 16);
            assert_eq!(std::mem::offset_of!(CpuContext, sp), 96);
            assert_eq!(std::mem::offset_of!(CpuContext, d8), 112);
        }
    }

    #[test]
    fn nested_enter_exit_syscall_preserves_mutator_state() {
        // Run on a dedicated thread so mutator state is completely isolated.
        thread::spawn(|| {
            // Unmatched exit is a safe no-op.
            exit_syscall();
            assert!(!gc::is_mutator_active());

            gc::enter_mutator();
            assert!(gc::is_mutator_active());

            {
                let _outer = SyscallGuard::enter();
                assert!(!gc::is_mutator_active());
                {
                    let _inner = SyscallGuard::enter();
                    assert!(!gc::is_mutator_active());
                }
                // Still inside outer syscall guard -> must remain non-mutator!
                assert!(!gc::is_mutator_active());
            }
            // Outermost guard dropped -> restored to active mutator!
            assert!(gc::is_mutator_active());

            gc::leave_mutator();
            assert!(!gc::is_mutator_active());
        })
        .join()
        .expect("syscall nesting test thread panicked");
    }

    #[test]
    fn syscall_p_handoff_runs_goroutines_and_stw_gc_while_all_ms_blocked() {
        let sched = get_scheduler();
        let blockers = sched.max_workers + 2;
        let extra_jobs = 8usize;

        struct BlockerArg {
            entered: Arc<AtomicUsize>,
            release: Arc<(Mutex<bool>, Condvar)>,
            done: Arc<AtomicUsize>,
        }

        extern "C" fn blocking_syscall_thunk(raw: *mut u8) {
            let arg = unsafe { Box::from_raw(raw as *mut BlockerArg) };
            {
                let _guard = SyscallGuard::enter();
                arg.entered.fetch_add(1, Ordering::Release);
                let (lock, cv) = &*arg.release;
                let mut go = lock.lock().expect("release lock poisoned");
                while !*go {
                    go = cv.wait(go).expect("release condvar failed");
                }
            }
            arg.done.fetch_add(1, Ordering::Release);
        }

        struct JobArg {
            done: Arc<AtomicUsize>,
        }

        extern "C" fn compute_job_thunk(raw: *mut u8) {
            let arg = unsafe { Box::from_raw(raw as *mut JobArg) };
            // Perform a small GC allocation to verify mutator & allocator work during handoff.
            let _ = crate::heap::mink_rt_alloc(32, 8, ptr::null());
            arg.done.fetch_add(1, Ordering::Release);
        }

        let before = sched_stats();
        let entered = Arc::new(AtomicUsize::new(0));
        let release = Arc::new((Mutex::new(false), Condvar::new()));
        let blockers_done = Arc::new(AtomicUsize::new(0));

        for _ in 0..blockers {
            let arg = Box::new(BlockerArg {
                entered: Arc::clone(&entered),
                release: Arc::clone(&release),
                done: Arc::clone(&blockers_done),
            });
            mink_rt_go_spawn(blocking_syscall_thunk, Box::into_raw(arg) as *mut u8);
        }

        // Wait until all `blockers` (> max_workers!) are simultaneously inside `SyscallGuard`.
        let deadline = Instant::now() + Duration::from_secs(5);
        while entered.load(Ordering::Acquire) < blockers {
            assert!(
                Instant::now() < deadline,
                "timed out waiting for {blockers} goroutines to enter blocking syscall (entered={})",
                entered.load(Ordering::Acquire)
            );
            thread::sleep(Duration::from_millis(2));
        }

        // While all normal Ps were held by blocked syscalls:
        // 1. Synchronous STW GC must complete promptly without stalling!
        for _ in 0..3 {
            gc::mink_rt_gc_collect();
        }

        // 2. Additional goroutines must still execute and finish via handed-off Ps!
        let jobs_done = Arc::new(AtomicUsize::new(0));
        for _ in 0..extra_jobs {
            let arg = Box::new(JobArg {
                done: Arc::clone(&jobs_done),
            });
            mink_rt_go_spawn(compute_job_thunk, Box::into_raw(arg) as *mut u8);
        }
        let job_deadline = Instant::now() + Duration::from_secs(5);
        while jobs_done.load(Ordering::Acquire) < extra_jobs {
            assert!(
                Instant::now() < job_deadline,
                "timed out waiting for extra jobs to finish during syscall handoff"
            );
            thread::sleep(Duration::from_millis(2));
        }

        let mid = sched_stats();
        assert!(
            mid.syscall_handoffs > before.syscall_handoffs,
            "expected syscall_handoffs to increment (before={}, mid={})",
            before.syscall_handoffs,
            mid.syscall_handoffs
        );
        assert!(mid.worker_threads <= mid.max_workers);

        // Release all blocked syscall goroutines and verify clean completion.
        {
            let (lock, cv) = &*release;
            *lock.lock().expect("release lock poisoned") = true;
            cv.notify_all();
        }
        let finish_deadline = Instant::now() + Duration::from_secs(5);
        while blockers_done.load(Ordering::Acquire) < blockers {
            assert!(
                Instant::now() < finish_deadline,
                "timed out waiting for blocked syscall goroutines to finish"
            );
            thread::sleep(Duration::from_millis(2));
        }

        let after = sched_stats();
        assert!(after.worker_threads <= after.max_workers);
    }

    #[test]
    fn empty_select_goroutines_do_not_block_m_or_stw_gc() {
        let sched = get_scheduler();
        let count = sched.max_workers.max(4) + 2;

        struct EmptySelectArg {
            started: Arc<AtomicUsize>,
        }

        extern "C" fn empty_select_thunk(raw: *mut u8) {
            let arg = unsafe { Box::from_raw(raw as *mut EmptySelectArg) };
            arg.started.fetch_add(1, Ordering::Release);
            drop(arg);
            // Empty `select {}` must park G off-stack cleanly without tying up M or GC.
            unsafe {
                crate::chan::mink_rt_select(ptr::null(), 0, 0);
            }
        }

        let started = Arc::new(AtomicUsize::new(0));
        for _ in 0..count {
            let arg = Box::new(EmptySelectArg {
                started: Arc::clone(&started),
            });
            mink_rt_go_spawn(empty_select_thunk, Box::into_raw(arg) as *mut u8);
        }

        let deadline = Instant::now() + Duration::from_secs(5);
        while started.load(Ordering::Acquire) < count {
            assert!(
                Instant::now() < deadline,
                "empty select goroutines failed to start"
            );
            thread::sleep(Duration::from_millis(2));
        }
        // Give parked goroutines a moment to enter `park_current`.
        thread::sleep(Duration::from_millis(10));

        // STW GC must complete promptly with all empty-select goroutines parked.
        gc::mink_rt_gc_collect();
        gc::mink_rt_gc_collect();

        // Scheduler must still execute new goroutines normally.
        let barrier = Arc::new(Barrier::new(2));
        let b_clone = Arc::clone(&barrier);
        extern "C" fn ping_thunk(raw: *mut u8) {
            let b = unsafe { Box::from_raw(raw as *mut Arc<Barrier>) };
            b.wait();
        }
        mink_rt_go_spawn(ping_thunk, Box::into_raw(Box::new(b_clone)) as *mut u8);
        barrier.wait();
    }

    #[test]
    fn syscall_exit_slow_path_requeues_and_retires_extra_m() {
        let sched = get_scheduler();
        let max_p = sched.max_workers;

        struct SysArg {
            entered: Arc<std::sync::atomic::AtomicBool>,
            release: Arc<(Mutex<bool>, Condvar)>,
            done: Arc<std::sync::atomic::AtomicBool>,
        }

        extern "C" fn sys_thunk(raw: *mut u8) {
            let arg = unsafe { Box::from_raw(raw as *mut SysArg) };
            {
                let _guard = SyscallGuard::enter();
                arg.entered.store(true, Ordering::Release);
                let (lock, cv) = &*arg.release;
                let mut go = lock.lock().expect("sys release lock poisoned");
                while !*go {
                    go = cv.wait(go).expect("sys release cv failed");
                }
            }
            arg.done.store(true, Ordering::Release);
        }

        struct BusyArg {
            started: Arc<AtomicUsize>,
            release: Arc<std::sync::atomic::AtomicBool>,
        }

        extern "C" fn busy_p_thunk(raw: *mut u8) {
            let arg = unsafe { Box::from_raw(raw as *mut BusyArg) };
            arg.started.fetch_add(1, Ordering::Release);
            while !arg.release.load(Ordering::Acquire) {
                gc::mink_rt_gc_safepoint();
                std::hint::spin_loop();
            }
        }

        let sys_entered = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let sys_release = Arc::new((Mutex::new(false), Condvar::new()));
        let sys_done = Arc::new(std::sync::atomic::AtomicBool::new(false));
        mink_rt_go_spawn(
            sys_thunk,
            Box::into_raw(Box::new(SysArg {
                entered: Arc::clone(&sys_entered),
                release: Arc::clone(&sys_release),
                done: Arc::clone(&sys_done),
            })) as *mut u8,
        );

        let d1 = Instant::now() + Duration::from_secs(5);
        while !sys_entered.load(Ordering::Acquire) {
            assert!(Instant::now() < d1, "sys goroutine failed to enter syscall");
            thread::sleep(Duration::from_millis(1));
        }

        // Occupy all `max_p` processors so `idle_ps` is completely empty when `sys_thunk` exits.
        let busy_started = Arc::new(AtomicUsize::new(0));
        let busy_release = Arc::new(std::sync::atomic::AtomicBool::new(false));
        for _ in 0..max_p {
            mink_rt_go_spawn(
                busy_p_thunk,
                Box::into_raw(Box::new(BusyArg {
                    started: Arc::clone(&busy_started),
                    release: Arc::clone(&busy_release),
                })) as *mut u8,
            );
        }
        let d2 = Instant::now() + Duration::from_secs(5);
        while busy_started.load(Ordering::Acquire) < max_p {
            assert!(
                Instant::now() < d2,
                "busy goroutines failed to claim all Ps"
            );
            thread::sleep(Duration::from_millis(1));
        }

        // Release `sys_thunk`: all Ps are busy, forcing `exit_syscall()` onto the slow path
        // (requeue onto `global_runq` + retire extra M + unregister GC mutator).
        {
            let (lock, cv) = &*sys_release;
            *lock.lock().expect("sys release lock poisoned") = true;
            cv.notify_all();
        }
        thread::sleep(Duration::from_millis(15));

        // Release the busy Ps so one picks up the requeued `sys_thunk` from `global_runq`.
        busy_release.store(true, Ordering::Release);

        let d3 = Instant::now() + Duration::from_secs(5);
        while !sys_done.load(Ordering::Acquire) {
            assert!(
                Instant::now() < d3,
                "requeued goroutine from exit_syscall slow path did not finish"
            );
            thread::sleep(Duration::from_millis(1));
        }
        let stats = sched_stats();
        assert!(stats.worker_threads <= stats.max_workers);
    }

    fn run_sibling_stw_gc(label: &str) {
        let (done_tx, done_rx) = std::sync::mpsc::sync_channel::<()>(1);
        let h = thread::spawn(move || {
            gc::mink_rt_gc_collect();
            let _ = done_tx.send(());
        });
        let res = done_rx.recv_timeout(Duration::from_secs(5));
        assert!(
            res.is_ok(),
            "{label}: sibling STW GC deadlocked while thread was in syscall!"
        );
        h.join().expect("sibling STW GC thread panicked");
    }

    #[test]
    fn nested_syscall_after_mutator_reentry_and_unwind_preserves_gc_liveness() {
        thread::spawn(|| {
            let outer_mut = gc::MutatorGuard::enter();
            assert!(gc::is_mutator_active() && !is_in_syscall());

            let outer_sys = SyscallGuard::enter();
            assert!(!gc::is_mutator_active() && is_in_syscall());

            {
                let _inner_mut = gc::ActiveMutatorGuard::enter();
                assert!(gc::is_mutator_active() && is_in_syscall());
                {
                    let _inner_sys = SyscallGuard::enter();
                    assert!(!gc::is_mutator_active() && is_in_syscall());
                    run_sibling_stw_gc("inner SyscallGuard after ActiveMutatorGuard");
                }
                // Inner SyscallGuard dropped -> mutator restored for Phase C allocation/barriers.
                assert!(gc::is_mutator_active() && is_in_syscall());
            }
            // ActiveMutatorGuard dropped -> returned to outer syscall inactive.
            assert!(!gc::is_mutator_active() && is_in_syscall());
            run_sibling_stw_gc("outer SyscallGuard after inner ActiveMutatorGuard drop");

            // Deep alternating nesting: outer Sys1 -> Mut1 -> Sys2 -> Sys3 -> Mut2 -> Sys4.
            {
                let _m1 = gc::ActiveMutatorGuard::enter();
                assert!(gc::is_mutator_active());
                {
                    let _s2 = SyscallGuard::enter();
                    assert!(!gc::is_mutator_active());
                    {
                        let _s3 = SyscallGuard::enter();
                        assert!(!gc::is_mutator_active());
                        {
                            let _m2 = gc::ActiveMutatorGuard::enter();
                            assert!(gc::is_mutator_active());
                            {
                                let _s4 = SyscallGuard::enter();
                                assert!(!gc::is_mutator_active());
                                run_sibling_stw_gc("deep alternating Sys4");
                            }
                            assert!(gc::is_mutator_active());
                        }
                        assert!(!gc::is_mutator_active());
                    }
                    assert!(!gc::is_mutator_active());
                }
                assert!(gc::is_mutator_active());
            }
            assert!(!gc::is_mutator_active() && is_in_syscall());

            // Rust panic unwind inside nested ActiveMutatorGuard -> SyscallGuard must restore
            // outer SyscallGuard cleanly with `!is_mutator_active()`.
            let unwind = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let _m = gc::ActiveMutatorGuard::enter();
                assert!(gc::is_mutator_active());
                let _s = SyscallGuard::enter();
                assert!(!gc::is_mutator_active());
                panic!("simulated nested syscall unwind");
            }));
            assert!(unwind.is_err());
            assert!(is_in_syscall() && !gc::is_mutator_active());
            run_sibling_stw_gc("outer SyscallGuard after nested panic unwind");

            drop(outer_sys);
            assert!(!is_in_syscall() && gc::is_mutator_active());
            drop(outer_mut);
            assert!(!is_in_syscall() && !gc::is_mutator_active());
        })
        .join()
        .expect("nested syscall test thread panicked");
    }

    #[test]
    fn goroutine_nested_os_read_file_inside_syscall_no_double_handoff_or_stw_deadlock() {
        use std::sync::mpsc;

        struct TempFileGuard(std::path::PathBuf);
        impl Drop for TempFileGuard {
            fn drop(&mut self) {
                let _ = std::fs::remove_file(&self.0);
            }
        }

        let seq = NEXT_G_ID.fetch_add(1, Ordering::Relaxed);
        let temp_path = std::env::temp_dir().join(format!(
            "mink_rt_sched_nested_read_{}_{}.txt",
            std::process::id(),
            seq
        ));
        let missing_path = std::env::temp_dir().join(format!(
            "mink_rt_sched_nested_missing_{}_{}.txt",
            std::process::id(),
            seq
        ));
        let expected_body = "nested-goroutine-os-read-file-ok";
        std::fs::write(&temp_path, expected_body).expect("write temp file");
        let _cleanup = TempFileGuard(temp_path.clone());

        #[repr(C)]
        struct TwoRootFrame {
            header: MinkGcFrame,
            slots: [gc::MinkGcRootSlot; 2],
        }

        struct GoroutineArg {
            ok_path: String,
            missing_path: String,
            ready_tx: mpsc::SyncSender<()>,
            release_rx: mpsc::Receiver<()>,
            done_tx: mpsc::SyncSender<Result<(), String>>,
        }

        extern "C" fn nested_read_thunk(raw: *mut u8) {
            let arg = unsafe { Box::from_raw(raw as *mut GoroutineArg) };
            let mut ok_out = crate::string::MinkString {
                ptr: ptr::null(),
                len: 0,
            };
            let mut err_out = crate::string::MinkString {
                ptr: ptr::null(),
                len: 0,
            };
            let mut frame = TwoRootFrame {
                header: MinkGcFrame {
                    prev: ptr::null_mut(),
                    count: 2,
                },
                slots: [
                    gc::MinkGcRootSlot {
                        addr: &mut ok_out as *mut crate::string::MinkString as *mut u8,
                        desc: &crate::heap::SCALAR_PTR_DESC,
                    },
                    gc::MinkGcRootSlot {
                        addr: &mut err_out as *mut crate::string::MinkString as *mut u8,
                        desc: &crate::heap::SCALAR_PTR_DESC,
                    },
                ],
            };
            unsafe {
                gc::mink_rt_gc_push_frame(&mut frame.header as *mut MinkGcFrame);
            }

            let mut outcome: Result<(), String> = Ok(());
            {
                let _outer = SyscallGuard::enter();
                if !(is_on_goroutine()
                    && is_in_syscall()
                    && !can_park_goroutine()
                    && !gc::is_mutator_active())
                {
                    outcome = Err("outer SyscallGuard state invalid on goroutine".to_owned());
                } else {
                    let ok_path_ms = crate::string::MinkString {
                        ptr: arg.ok_path.as_ptr(),
                        len: arg.ok_path.len() as i64,
                    };
                    let rc_ok =
                        unsafe { crate::std_rt::mink_rt_os_read_file(&ok_path_ms, &mut ok_out) };
                    let miss_path_ms = crate::string::MinkString {
                        ptr: arg.missing_path.as_ptr(),
                        len: arg.missing_path.len() as i64,
                    };
                    let rc_err =
                        unsafe { crate::std_rt::mink_rt_os_read_file(&miss_path_ms, &mut err_out) };
                    if rc_ok != 1 {
                        outcome = Err(format!("expected ok read rc=1, got {rc_ok}"));
                    } else if rc_err != 0 {
                        outcome = Err(format!("expected missing read rc=0, got {rc_err}"));
                    } else if !is_in_syscall() || gc::is_mutator_active() {
                        outcome = Err(
                            "nested mink_rt_os_read_file leaked active mutator or cleared syscall"
                                .to_owned(),
                        );
                    }
                }

                let _ = arg.ready_tx.send(());
                let _ = arg.release_rx.recv();
            }

            if outcome.is_ok() {
                if is_in_syscall() || !gc::is_mutator_active() || !can_park_goroutine() {
                    outcome = Err(
                        "post-SyscallGuard goroutine state invalid after nested os_read_file"
                            .to_owned(),
                    );
                } else {
                    let got_ok = unsafe { std::str::from_utf8(ok_out.as_bytes()).unwrap_or("") };
                    let got_err = unsafe { err_out.as_bytes() };
                    if got_ok != "nested-goroutine-os-read-file-ok" {
                        outcome = Err(format!("unexpected read_file content: {got_ok:?}"));
                    } else if got_err.is_empty() {
                        outcome =
                            Err("expected non-empty error string for missing file".to_owned());
                    }
                }
            }

            gc::mink_rt_gc_pop_frame();
            let _ = arg.done_tx.send(outcome);
        }

        let (ready_tx, ready_rx) = mpsc::sync_channel::<()>(1);
        let (release_tx, release_rx) = mpsc::sync_channel::<()>(1);
        let (done_tx, done_rx) = mpsc::sync_channel::<Result<(), String>>(1);

        let arg = Box::new(GoroutineArg {
            ok_path: temp_path.to_string_lossy().into_owned(),
            missing_path: missing_path.to_string_lossy().into_owned(),
            ready_tx,
            release_rx,
            done_tx,
        });
        mink_rt_go_spawn(nested_read_thunk, Box::into_raw(arg) as *mut u8);

        ready_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("goroutine did not reach outer syscall block after nested os_read_file");

        // Run 3x STW GC via watchdog while goroutine stays blocked inside outer syscall.
        let (gc_tx, gc_rx) = mpsc::sync_channel::<()>(1);
        let gc_h = thread::spawn(move || {
            for _ in 0..3 {
                gc::mink_rt_gc_collect();
            }
            let _ = gc_tx.send(());
        });
        let gc_res = gc_rx.recv_timeout(Duration::from_secs(5));

        // Spawn a compute goroutine to verify scheduler P-handoff works cleanly.
        let (comp_tx, comp_rx) = mpsc::sync_channel::<()>(1);
        extern "C" fn compute_ping(raw: *mut u8) {
            let tx = unsafe { Box::from_raw(raw as *mut mpsc::SyncSender<()>) };
            let _ = tx.send(());
        }
        mink_rt_go_spawn(compute_ping, Box::into_raw(Box::new(comp_tx)) as *mut u8);
        let comp_res = comp_rx.recv_timeout(Duration::from_secs(5));

        // Always release the blocked goroutine BEFORE asserting so failures never wedge tests.
        let _ = release_tx.send(());
        let g_res = done_rx.recv_timeout(Duration::from_secs(5));

        assert!(
            gc_res.is_ok(),
            "STW GC deadlocked while goroutine blocked in outer syscall after mink_rt_os_read_file"
        );
        gc_h.join().expect("3x STW GC thread panicked");
        assert!(
            comp_res.is_ok(),
            "compute goroutine failed to run while syscall goroutine was blocked"
        );
        let outcome = g_res.expect("syscall goroutine did not finish after release");
        assert_eq!(outcome, Ok(()));
        let stats = sched_stats();
        assert!(stats.worker_threads <= stats.max_workers);
    }

    #[test]
    fn goroutine_blocking_chan_recv_inside_syscall_preserves_syscall_tls_and_stw_liveness() {
        use std::sync::mpsc;

        struct UnpinGuard(usize);
        impl Drop for UnpinGuard {
            fn drop(&mut self) {
                gc::unpin_external_root(self.0);
            }
        }

        let ch = {
            let _mut = gc::MutatorGuard::enter();
            let ptr = crate::chan::mink_rt_chan_new(std::mem::size_of::<i64>() as i64, 0, 0);
            gc::pin_external_root(ptr as usize);
            ptr
        };
        let _unpin = UnpinGuard(ch as usize);

        struct RecvArg {
            ch: usize,
            entered_tx: mpsc::SyncSender<()>,
            done_tx: mpsc::SyncSender<Result<i64, String>>,
        }

        extern "C" fn recv_in_syscall_thunk(raw: *mut u8) {
            let arg = unsafe { Box::from_raw(raw as *mut RecvArg) };
            let mut val: i64 = 0;
            let mut outcome: Result<i64, String> = Ok(0);
            {
                let _sys = SyscallGuard::enter();
                if !(is_on_goroutine()
                    && is_in_syscall()
                    && !can_park_goroutine()
                    && !gc::is_mutator_active())
                {
                    outcome = Err("initial SyscallGuard state invalid".to_owned());
                }
                let _ = arg.entered_tx.send(());
                let ok = unsafe {
                    crate::chan::mink_rt_chan_recv(
                        arg.ch as *mut u8,
                        &mut val as *mut i64 as *mut u8,
                    )
                };
                if outcome.is_ok() {
                    if ok != 1 {
                        outcome = Err(format!("expected chan_recv ok=1, got {ok}"));
                    } else if !is_in_syscall() {
                        outcome = Err("TLS_SYSCALL lost across blocking chan_recv".to_owned());
                    } else if gc::is_mutator_active() {
                        outcome = Err("chan_recv leaked active mutator inside syscall".to_owned());
                    }
                }
            }
            if outcome.is_ok() {
                if is_in_syscall() || !gc::is_mutator_active() || !can_park_goroutine() {
                    outcome =
                        Err("post-SyscallGuard goroutine state invalid after chan_recv".to_owned());
                } else {
                    outcome = Ok(val);
                }
            }
            let _ = arg.done_tx.send(outcome);
        }

        let (entered_tx, entered_rx) = mpsc::sync_channel::<()>(1);
        let (done_tx, done_rx) = mpsc::sync_channel::<Result<i64, String>>(1);

        mink_rt_go_spawn(
            recv_in_syscall_thunk,
            Box::into_raw(Box::new(RecvArg {
                ch: ch as usize,
                entered_tx,
                done_tx,
            })) as *mut u8,
        );

        entered_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("goroutine failed to enter SyscallGuard");
        // Allow goroutine to enter `wait_os_thread` inside `mink_rt_chan_recv`.
        thread::sleep(Duration::from_millis(15));

        let (gc_tx, gc_rx) = mpsc::sync_channel::<()>(1);
        let gc_h = thread::spawn(move || {
            gc::mink_rt_gc_collect();
            let _ = gc_tx.send(());
        });
        let gc_res = gc_rx.recv_timeout(Duration::from_secs(5));

        // Always unblock the receiver before asserting so failures never wedge tests.
        let sent: i64 = 777;
        unsafe {
            crate::chan::mink_rt_chan_send(ch, &sent as *const i64 as *const u8);
        }
        let g_res = done_rx.recv_timeout(Duration::from_secs(5));

        assert!(
            gc_res.is_ok(),
            "STW GC deadlocked while goroutine blocked on chan_recv inside SyscallGuard"
        );
        gc_h.join().expect("STW GC thread panicked");
        let val = g_res
            .expect("goroutine did not complete after chan_send")
            .expect("goroutine state assertion failed");
        assert_eq!(val, 777);
    }
}
