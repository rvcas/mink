//! Structured `panic(msg)` / `recover() -> Option[string]` unwinding for Mink.
//!
//! Uses a lightweight per-goroutine / per-thread stack of compiler-allocated [`MinkPanicFrame`]
//! records (emitted only in functions containing `defer`) backed by SysV AMD64 context save/restore
//! (`setjmp`/`longjmp`). Works identically on OS threads and 128 KiB M:N goroutine stacks in both
//! Cranelift JIT and AOT binaries without requiring DWARF `.eh_frame` tables.

use std::arch::global_asm;
use std::cell::RefCell;
use std::io::Write;
use std::process;
use std::ptr;
use std::slice as std_slice;

use crate::gc::{self, MinkGcFrame};
use crate::heap::mink_rt_alloc;
use crate::string::MinkString;

/// Stack-allocated panic-unwind landing pad record pushed by any Mink function with `defer`.
///
/// Layout (88 bytes, align 8):
/// - `0`:  `prev: *mut MinkPanicFrame`
/// - `8`:  `saved_gc_root_top: *mut MinkGcFrame`
/// - `16`: `saved_frame_depth: usize`
/// - `24`: `rbx: u64`
/// - `32`: `rbp: u64`
/// - `40`: `r12: u64`
/// - `48`: `r13: u64`
/// - `56`: `r14: u64`
/// - `64`: `r15: u64`
/// - `72`: `rsp: u64`
/// - `80`: `rip: u64`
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

/// Per-goroutine (or per-OS-thread) panic/recovery state, swapped on goroutine context switches.
#[derive(Default)]
pub(crate) struct PanicState {
    pub(crate) frame_top: *mut MinkPanicFrame,
    pub(crate) panicking: bool,
    pub(crate) message: Option<String>,
}

// SAFETY: A `PanicState` belongs exclusively to one goroutine or OS thread at a time and moves
// between `M` worker threads only when its owning goroutine is parked off-stack.
unsafe impl Send for PanicState {}

thread_local! {
    static TLS_PANIC: RefCell<PanicState> = RefCell::new(PanicState::default());
}

/// Swaps the current thread's [`PanicState`] with `incoming` (used on goroutine context switch).
pub(crate) fn swap_panic_state(incoming: PanicState) -> PanicState {
    TLS_PANIC.with(|cell| std::mem::replace(&mut *cell.borrow_mut(), incoming))
}

#[cfg(target_arch = "x86_64")]
global_asm!(
    ".global mink_rt_panic_enter",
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
    ".global mink_panic_longjmp",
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
    push_fn = sym mink_rt_panic_push_frame,
);

unsafe extern "C" {
    /// Saves callee-saved registers into `frame`, pushes `frame` onto the active panic-defer stack,
    /// and returns `0` on normal entry. Returns `1` when unwound to by [`mink_rt_panic_raise`].
    pub fn mink_rt_panic_enter(frame: *mut MinkPanicFrame) -> i64;

    fn mink_panic_longjmp(frame: *const MinkPanicFrame) -> !;
}

/// Links `frame` onto the current thread/goroutine's panic stack and records current GC root state.
/// Tail-called by [`mink_rt_panic_enter`].
#[unsafe(no_mangle)]
extern "C" fn mink_rt_panic_push_frame(frame: *mut MinkPanicFrame) -> i64 {
    let (gc_top, gc_depth) = gc::current_root_state();
    TLS_PANIC.with(|cell| {
        let mut st = cell.borrow_mut();
        // SAFETY: `frame` points to valid writable stack memory in the caller's frame.
        unsafe {
            (*frame).prev = st.frame_top;
            (*frame).saved_gc_root_top = gc_top;
            (*frame).saved_frame_depth = gc_depth;
        }
        st.frame_top = frame;
    });
    0
}

/// Pops the current function's [`MinkPanicFrame`] on normal (non-panicking) function exit.
#[unsafe(no_mangle)]
pub extern "C" fn mink_rt_panic_leave() {
    TLS_PANIC.with(|cell| {
        let mut st = cell.borrow_mut();
        if !st.frame_top.is_null() {
            // SAFETY: `st.frame_top` was pushed by `mink_rt_panic_enter`.
            st.frame_top = unsafe { (*st.frame_top).prev };
        }
    });
}

fn unwind_or_abort() -> ! {
    let next_frame = TLS_PANIC.with(|cell| {
        let mut st = cell.borrow_mut();
        let top = st.frame_top;
        if !top.is_null() {
            // SAFETY: `top` is a live `MinkPanicFrame` on the current call stack.
            st.frame_top = unsafe { (*top).prev };
        }
        top
    });

    if next_frame.is_null() {
        let msg = TLS_PANIC.with(|cell| {
            cell.borrow()
                .message
                .clone()
                .unwrap_or_else(|| "runtime panic".to_owned())
        });
        let _ = writeln!(std::io::stderr(), "mink panic: {msg}");
        process::abort();
    }

    // SAFETY: `next_frame` is a live frame on the stack above us.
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

/// Raises a Mink `panic(msg)` and unwinds through active `defer` frames until `recover()` catches
/// it or no handler remains (in which case the process aborts with the panic message).
///
/// # Safety
/// `msg_ptr` must be valid for reads of `msg_len` bytes when `msg_len > 0`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mink_rt_panic_raise(msg_ptr: *const u8, msg_len: usize) -> ! {
    let msg = if msg_ptr.is_null() || msg_len == 0 {
        String::new()
    } else {
        // SAFETY: Caller guarantees `msg_ptr` points to `msg_len` readable UTF-8 bytes.
        let bytes = unsafe { std_slice::from_raw_parts(msg_ptr, msg_len) };
        String::from_utf8_lossy(bytes).into_owned()
    };

    TLS_PANIC.with(|cell| {
        let mut st = cell.borrow_mut();
        st.panicking = true;
        st.message = Some(msg);
    });

    unwind_or_abort();
}

/// Implements Mink's `recover() -> Option[string]`.
///
/// If called while an active panic is unwinding (inside a `defer` call), clears the panic state,
/// writes the panic message as a GC-managed [`MinkString`] to `out_str`, and returns `1` (`Some`).
/// Otherwise returns `0` (`None`).
///
/// # Safety
/// `out_str` must be a valid writable pointer to a 16-byte [`MinkString`] slot.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mink_rt_panic_recover(out_str: *mut MinkString) -> u8 {
    let recovered = TLS_PANIC.with(|cell| {
        let mut st = cell.borrow_mut();
        if st.panicking {
            st.panicking = false;
            Some(st.message.take().unwrap_or_default())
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
                    (*out_str).ptr = ptr;
                    (*out_str).len = bytes.len() as i64;
                }
            }
            1
        }
        None => 0,
    }
}

/// Checks at the end of a function's `defer` unwind landing pad whether a panic is still active.
/// If `recover()` was NOT called, continues unwinding to the next enclosing [`MinkPanicFrame`];
/// otherwise returns cleanly so the function can finish returning after recovery.
#[unsafe(no_mangle)]
pub extern "C" fn mink_rt_panic_rethrow() {
    let still_panicking = TLS_PANIC.with(|cell| cell.borrow().panicking);
    if still_panicking {
        unwind_or_abort();
    }
}
