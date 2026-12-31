//! Mink runtime library.
//!
//! Linked statically into AOT binaries and registered by symbol into the
//! in-process Cranelift JIT runner. Houses:
//! - Go-style segregated size-class span heap allocator (`heap`)
//! - Concurrent tri-color mark-sweep GC with Yuasa + Dijkstra hybrid write barrier
//!   and precise compiler-emitted stack root frames (`gc`)
//! - M:N (`G` / `M` / `P`) work-stealing goroutine scheduler (`sched`)
//! - Typed unbuffered/buffered channels and deadlock-free fair `select` (`chan`)
//! - Runtime helpers for strings, slices, and GC-managed maps

pub mod atomic;
pub mod chan;
pub mod debug;
pub mod gc;
pub mod heap;
pub mod map;
pub mod math;
pub mod net;
pub mod net_ffi;
pub mod netpoller;
pub mod panic;
pub mod sched;
pub mod slice;
pub mod stack;
pub mod std_rt;
pub mod string;
pub mod timer;
pub(crate) mod wait;

use std::io::Write;
use std::process;
use std::slice as std_slice;
use std::sync::atomic::{AtomicBool, Ordering};

pub use atomic::{
    mink_rt_atomic_add_i32, mink_rt_atomic_add_i64, mink_rt_atomic_add_u64,
    mink_rt_atomic_cas_bool, mink_rt_atomic_cas_i32, mink_rt_atomic_cas_i64,
    mink_rt_atomic_cas_u64, mink_rt_atomic_load_bool, mink_rt_atomic_load_i32,
    mink_rt_atomic_load_i64, mink_rt_atomic_load_u64, mink_rt_atomic_store_bool,
    mink_rt_atomic_store_i32, mink_rt_atomic_store_i64, mink_rt_atomic_store_u64,
    mink_rt_atomic_swap_bool, mink_rt_atomic_swap_i32, mink_rt_atomic_swap_i64,
    mink_rt_atomic_swap_u64,
};
pub use chan::{
    MinkSelectCase, SELECT_RECV, SELECT_SEND, mink_rt_chan_cap, mink_rt_chan_close,
    mink_rt_chan_len, mink_rt_chan_new, mink_rt_chan_new_desc, mink_rt_chan_recv,
    mink_rt_chan_send, mink_rt_select,
};
pub use debug::{
    DEBUG_FILE_UNKNOWN, MinkDebugFile, MinkDebugFunc, MinkDebugLineEntry, MinkDebugTable,
    ResolvedFrame, debug_table_count_for_owner, lookup_pc, lookup_return_addr,
    mink_rt_register_debug_table, register_debug_table_owned, unregister_debug_table,
};
pub use gc::{
    MinkGcFrame, MinkGcRootSlot, MutatorGuard, global_root_count_for_owner, mink_rt_gc_collect,
    mink_rt_gc_enter_mutator, mink_rt_gc_enter_syscall, mink_rt_gc_leave_mutator,
    mink_rt_gc_leave_syscall, mink_rt_gc_pop_frame, mink_rt_gc_push_frame,
    mink_rt_gc_register_global, mink_rt_gc_safepoint, mink_rt_gc_stop_world,
    mink_rt_gc_unregister_globals, mink_rt_write_barrier, mink_rt_write_barrier_desc,
    mink_rt_write_barrier_range,
};
pub use heap::{
    AllocStats, GcStats, MinkTypeDesc, SCALAR_PTR_DESC, gc_stats, mink_rt_alloc,
    mink_rt_gc_mark_active, set_gc_percent, set_min_gc_threshold, thread_alloc_stats,
};
pub use map::{
    KEY_KIND_BYTES, KEY_KIND_STRING, mink_rt_map_delete, mink_rt_map_delete_i64,
    mink_rt_map_entries, mink_rt_map_get, mink_rt_map_get_i64, mink_rt_map_len, mink_rt_map_new,
    mink_rt_map_new_desc, mink_rt_map_set, mink_rt_map_set_i64,
};
pub use math::{
    mink_rt_math_acos, mink_rt_math_asin, mink_rt_math_atan, mink_rt_math_atan2, mink_rt_math_cbrt,
    mink_rt_math_ceil, mink_rt_math_cos, mink_rt_math_exp, mink_rt_math_float64bits,
    mink_rt_math_float64frombits, mink_rt_math_floor, mink_rt_math_hypot, mink_rt_math_log,
    mink_rt_math_log2, mink_rt_math_log10, mink_rt_math_mod, mink_rt_math_pow, mink_rt_math_round,
    mink_rt_math_sin, mink_rt_math_sqrt, mink_rt_math_tan, mink_rt_math_trunc,
};
pub use net_ffi::{
    mink_rt_net_lookup_host, mink_rt_net_tcp_accept, mink_rt_net_tcp_close, mink_rt_net_tcp_dial,
    mink_rt_net_tcp_listen, mink_rt_net_tcp_listener_addr, mink_rt_net_tcp_listener_close,
    mink_rt_net_tcp_listener_set_deadline, mink_rt_net_tcp_local_addr, mink_rt_net_tcp_peer_addr,
    mink_rt_net_tcp_read, mink_rt_net_tcp_set_deadline, mink_rt_net_tcp_write,
    mink_rt_net_udp_bind, mink_rt_net_udp_close, mink_rt_net_udp_local_addr,
    mink_rt_net_udp_recv_from, mink_rt_net_udp_send_to, mink_rt_net_udp_set_deadline,
};
pub use netpoller::{NetpollStats, netpoll_stats};
pub use panic::{
    MinkPanicFrame, PanicFrame, capture_panic_trace_during, capture_panic_traces_during,
    clear_last_panic_trace, format_panic_trace, last_panic_trace, mink_rt_panic_enter,
    mink_rt_panic_leave, mink_rt_panic_raise, mink_rt_panic_recover, mink_rt_panic_rethrow,
};
pub use sched::{
    SchedStats, mink_rt_go_spawn, mink_rt_go_spawn_inline, mink_rt_gosched, mink_rt_run_main,
    sched_stats,
};
pub use slice::{
    MinkSlice, mink_rt_bounds_check, mink_rt_slice_alloc, mink_rt_slice_alloc_desc,
    mink_rt_slice_append, mink_rt_slice_append_desc, mink_rt_slice_bounds_check,
};
pub use stack::{GStack, StackPoolStats, stack_pool_stats};
pub use std_rt::{
    capture_stdout_during, clear_program_args, mink_rt_flush_stdio, mink_rt_fmt_float,
    mink_rt_fmt_int, mink_rt_fmt_print, mink_rt_fmt_println, mink_rt_fmt_sprintf, mink_rt_fmt_uint,
    mink_rt_init_args, mink_rt_os_args, mink_rt_os_exit, mink_rt_os_getenv, mink_rt_os_getwd,
    mink_rt_os_mkdir, mink_rt_os_mkdir_all, mink_rt_os_read_dir, mink_rt_os_read_file,
    mink_rt_os_remove, mink_rt_os_remove_all, mink_rt_os_setenv, mink_rt_os_stat,
    mink_rt_os_temp_dir, mink_rt_os_unsetenv, mink_rt_os_write_file, mink_rt_str_to_lower,
    mink_rt_str_to_upper, mink_rt_strconv_parse_float, mink_rt_time_after, mink_rt_time_now,
    set_program_args,
};
pub use string::{
    MinkString, mink_rt_bytes_to_str, mink_rt_runes_to_str, mink_rt_str_concat,
    mink_rt_str_decode_rune, mink_rt_str_eq, mink_rt_str_from_rune, mink_rt_str_to_bytes,
    mink_rt_str_to_runes,
};
pub use timer::{TimerStats, timer_stats};

static INITIALIZED: AtomicBool = AtomicBool::new(false);

/// Initializes the Mink runtime once per process.
#[unsafe(no_mangle)]
pub extern "C" fn mink_rt_init() {
    INITIALIZED.store(true, Ordering::Release);
}

/// Aborts the process with a formatted Mink panic message.
///
/// # Safety
/// `msg_ptr` must be valid for reads of `msg_len` bytes when `msg_len > 0`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mink_rt_panic(msg_ptr: *const u8, msg_len: usize) -> ! {
    let message = if msg_ptr.is_null() || msg_len == 0 {
        "runtime panic"
    } else {
        // SAFETY: Caller guarantees `msg_ptr` points to `msg_len` readable bytes.
        let bytes = unsafe { std_slice::from_raw_parts(msg_ptr, msg_len) };
        std::str::from_utf8(bytes).unwrap_or("runtime panic (invalid utf-8)")
    };
    let _ = writeln!(std::io::stderr(), "mink panic: {message}");
    process::abort();
}

/// Returns the `(symbol_name, pointer)` table for registering runtime symbols
/// with Cranelift JIT modules.
pub fn jit_symbols() -> Vec<(&'static str, *const u8)> {
    vec![
        ("mink_rt_init", mink_rt_init as *const u8),
        ("mink_rt_init_args", mink_rt_init_args as *const u8),
        ("mink_rt_flush_stdio", mink_rt_flush_stdio as *const u8),
        ("mink_rt_panic", mink_rt_panic as *const u8),
        ("mink_rt_panic_enter", mink_rt_panic_enter as *const u8),
        ("mink_rt_panic_leave", mink_rt_panic_leave as *const u8),
        ("mink_rt_panic_raise", mink_rt_panic_raise as *const u8),
        ("mink_rt_panic_recover", mink_rt_panic_recover as *const u8),
        ("mink_rt_panic_rethrow", mink_rt_panic_rethrow as *const u8),
        (
            "mink_rt_register_debug_table",
            mink_rt_register_debug_table as *const u8,
        ),
        ("mink_rt_alloc", mink_rt_alloc as *const u8),
        ("mink_rt_gc_push_frame", mink_rt_gc_push_frame as *const u8),
        ("mink_rt_gc_pop_frame", mink_rt_gc_pop_frame as *const u8),
        ("mink_rt_gc_safepoint", mink_rt_gc_safepoint as *const u8),
        (
            "mink_rt_gc_stop_world",
            (&raw const mink_rt_gc_stop_world).cast::<u8>(),
        ),
        (
            "mink_rt_gc_mark_active",
            (&raw const mink_rt_gc_mark_active).cast::<u8>(),
        ),
        ("mink_rt_gc_collect", mink_rt_gc_collect as *const u8),
        (
            "mink_rt_gc_enter_mutator",
            mink_rt_gc_enter_mutator as *const u8,
        ),
        (
            "mink_rt_gc_leave_mutator",
            mink_rt_gc_leave_mutator as *const u8,
        ),
        (
            "mink_rt_gc_enter_syscall",
            mink_rt_gc_enter_syscall as *const u8,
        ),
        (
            "mink_rt_gc_leave_syscall",
            mink_rt_gc_leave_syscall as *const u8,
        ),
        (
            "mink_rt_gc_register_global",
            mink_rt_gc_register_global as *const u8,
        ),
        (
            "mink_rt_gc_unregister_globals",
            mink_rt_gc_unregister_globals as *const u8,
        ),
        ("mink_rt_write_barrier", mink_rt_write_barrier as *const u8),
        (
            "mink_rt_write_barrier_range",
            mink_rt_write_barrier_range as *const u8,
        ),
        (
            "mink_rt_write_barrier_desc",
            mink_rt_write_barrier_desc as *const u8,
        ),
        ("mink_rt_go_spawn", mink_rt_go_spawn as *const u8),
        (
            "mink_rt_go_spawn_inline",
            mink_rt_go_spawn_inline as *const u8,
        ),
        ("mink_rt_gosched", mink_rt_gosched as *const u8),
        ("mink_rt_run_main", mink_rt_run_main as *const u8),
        ("mink_rt_chan_new", mink_rt_chan_new as *const u8),
        ("mink_rt_chan_new_desc", mink_rt_chan_new_desc as *const u8),
        ("mink_rt_chan_len", mink_rt_chan_len as *const u8),
        ("mink_rt_chan_cap", mink_rt_chan_cap as *const u8),
        ("mink_rt_chan_send", mink_rt_chan_send as *const u8),
        ("mink_rt_chan_recv", mink_rt_chan_recv as *const u8),
        ("mink_rt_chan_close", mink_rt_chan_close as *const u8),
        ("mink_rt_select", mink_rt_select as *const u8),
        ("mink_rt_str_eq", mink_rt_str_eq as *const u8),
        ("mink_rt_str_concat", mink_rt_str_concat as *const u8),
        (
            "mink_rt_str_decode_rune",
            mink_rt_str_decode_rune as *const u8,
        ),
        ("mink_rt_str_from_rune", mink_rt_str_from_rune as *const u8),
        ("mink_rt_str_to_bytes", mink_rt_str_to_bytes as *const u8),
        ("mink_rt_bytes_to_str", mink_rt_bytes_to_str as *const u8),
        ("mink_rt_str_to_runes", mink_rt_str_to_runes as *const u8),
        ("mink_rt_runes_to_str", mink_rt_runes_to_str as *const u8),
        ("mink_rt_str_to_upper", mink_rt_str_to_upper as *const u8),
        ("mink_rt_str_to_lower", mink_rt_str_to_lower as *const u8),
        ("mink_rt_slice_alloc", mink_rt_slice_alloc as *const u8),
        (
            "mink_rt_slice_alloc_desc",
            mink_rt_slice_alloc_desc as *const u8,
        ),
        ("mink_rt_slice_append", mink_rt_slice_append as *const u8),
        (
            "mink_rt_slice_append_desc",
            mink_rt_slice_append_desc as *const u8,
        ),
        ("mink_rt_bounds_check", mink_rt_bounds_check as *const u8),
        (
            "mink_rt_slice_bounds_check",
            mink_rt_slice_bounds_check as *const u8,
        ),
        ("mink_rt_map_new", mink_rt_map_new as *const u8),
        ("mink_rt_map_new_desc", mink_rt_map_new_desc as *const u8),
        ("mink_rt_map_len", mink_rt_map_len as *const u8),
        ("mink_rt_map_set", mink_rt_map_set as *const u8),
        ("mink_rt_map_set_i64", mink_rt_map_set_i64 as *const u8),
        ("mink_rt_map_get", mink_rt_map_get as *const u8),
        ("mink_rt_map_get_i64", mink_rt_map_get_i64 as *const u8),
        ("mink_rt_map_delete", mink_rt_map_delete as *const u8),
        (
            "mink_rt_map_delete_i64",
            mink_rt_map_delete_i64 as *const u8,
        ),
        ("mink_rt_map_entries", mink_rt_map_entries as *const u8),
        ("mink_rt_fmt_print", mink_rt_fmt_print as *const u8),
        ("mink_rt_fmt_println", mink_rt_fmt_println as *const u8),
        ("mink_rt_fmt_int", mink_rt_fmt_int as *const u8),
        ("mink_rt_fmt_uint", mink_rt_fmt_uint as *const u8),
        ("mink_rt_fmt_float", mink_rt_fmt_float as *const u8),
        ("mink_rt_fmt_sprintf", mink_rt_fmt_sprintf as *const u8),
        ("mink_rt_time_now", mink_rt_time_now as *const u8),
        ("mink_rt_time_after", mink_rt_time_after as *const u8),
        ("mink_rt_os_args", mink_rt_os_args as *const u8),
        ("mink_rt_os_exit", mink_rt_os_exit as *const u8),
        ("mink_rt_os_getenv", mink_rt_os_getenv as *const u8),
        ("mink_rt_os_getwd", mink_rt_os_getwd as *const u8),
        ("mink_rt_os_mkdir", mink_rt_os_mkdir as *const u8),
        ("mink_rt_os_mkdir_all", mink_rt_os_mkdir_all as *const u8),
        ("mink_rt_os_read_dir", mink_rt_os_read_dir as *const u8),
        ("mink_rt_os_read_file", mink_rt_os_read_file as *const u8),
        ("mink_rt_os_write_file", mink_rt_os_write_file as *const u8),
        ("mink_rt_os_remove", mink_rt_os_remove as *const u8),
        ("mink_rt_os_remove_all", mink_rt_os_remove_all as *const u8),
        ("mink_rt_os_stat", mink_rt_os_stat as *const u8),
        ("mink_rt_os_temp_dir", mink_rt_os_temp_dir as *const u8),
        ("mink_rt_os_setenv", mink_rt_os_setenv as *const u8),
        ("mink_rt_os_unsetenv", mink_rt_os_unsetenv as *const u8),
        (
            "mink_rt_strconv_parse_float",
            mink_rt_strconv_parse_float as *const u8,
        ),
        ("mink_rt_math_sqrt", mink_rt_math_sqrt as *const u8),
        ("mink_rt_math_cbrt", mink_rt_math_cbrt as *const u8),
        ("mink_rt_math_pow", mink_rt_math_pow as *const u8),
        ("mink_rt_math_exp", mink_rt_math_exp as *const u8),
        ("mink_rt_math_log", mink_rt_math_log as *const u8),
        ("mink_rt_math_log2", mink_rt_math_log2 as *const u8),
        ("mink_rt_math_log10", mink_rt_math_log10 as *const u8),
        ("mink_rt_math_sin", mink_rt_math_sin as *const u8),
        ("mink_rt_math_cos", mink_rt_math_cos as *const u8),
        ("mink_rt_math_tan", mink_rt_math_tan as *const u8),
        ("mink_rt_math_asin", mink_rt_math_asin as *const u8),
        ("mink_rt_math_acos", mink_rt_math_acos as *const u8),
        ("mink_rt_math_atan", mink_rt_math_atan as *const u8),
        ("mink_rt_math_atan2", mink_rt_math_atan2 as *const u8),
        ("mink_rt_math_floor", mink_rt_math_floor as *const u8),
        ("mink_rt_math_ceil", mink_rt_math_ceil as *const u8),
        ("mink_rt_math_round", mink_rt_math_round as *const u8),
        ("mink_rt_math_trunc", mink_rt_math_trunc as *const u8),
        ("mink_rt_math_hypot", mink_rt_math_hypot as *const u8),
        ("mink_rt_math_mod", mink_rt_math_mod as *const u8),
        (
            "mink_rt_math_float64bits",
            mink_rt_math_float64bits as *const u8,
        ),
        (
            "mink_rt_math_float64frombits",
            mink_rt_math_float64frombits as *const u8,
        ),
        (
            "mink_rt_atomic_load_i64",
            mink_rt_atomic_load_i64 as *const u8,
        ),
        (
            "mink_rt_atomic_store_i64",
            mink_rt_atomic_store_i64 as *const u8,
        ),
        (
            "mink_rt_atomic_add_i64",
            mink_rt_atomic_add_i64 as *const u8,
        ),
        (
            "mink_rt_atomic_swap_i64",
            mink_rt_atomic_swap_i64 as *const u8,
        ),
        (
            "mink_rt_atomic_cas_i64",
            mink_rt_atomic_cas_i64 as *const u8,
        ),
        (
            "mink_rt_atomic_load_u64",
            mink_rt_atomic_load_u64 as *const u8,
        ),
        (
            "mink_rt_atomic_store_u64",
            mink_rt_atomic_store_u64 as *const u8,
        ),
        (
            "mink_rt_atomic_add_u64",
            mink_rt_atomic_add_u64 as *const u8,
        ),
        (
            "mink_rt_atomic_swap_u64",
            mink_rt_atomic_swap_u64 as *const u8,
        ),
        (
            "mink_rt_atomic_cas_u64",
            mink_rt_atomic_cas_u64 as *const u8,
        ),
        (
            "mink_rt_atomic_load_i32",
            mink_rt_atomic_load_i32 as *const u8,
        ),
        (
            "mink_rt_atomic_store_i32",
            mink_rt_atomic_store_i32 as *const u8,
        ),
        (
            "mink_rt_atomic_add_i32",
            mink_rt_atomic_add_i32 as *const u8,
        ),
        (
            "mink_rt_atomic_swap_i32",
            mink_rt_atomic_swap_i32 as *const u8,
        ),
        (
            "mink_rt_atomic_cas_i32",
            mink_rt_atomic_cas_i32 as *const u8,
        ),
        (
            "mink_rt_atomic_load_bool",
            mink_rt_atomic_load_bool as *const u8,
        ),
        (
            "mink_rt_atomic_store_bool",
            mink_rt_atomic_store_bool as *const u8,
        ),
        (
            "mink_rt_atomic_swap_bool",
            mink_rt_atomic_swap_bool as *const u8,
        ),
        (
            "mink_rt_atomic_cas_bool",
            mink_rt_atomic_cas_bool as *const u8,
        ),
        (
            "mink_rt_net_tcp_listen",
            mink_rt_net_tcp_listen as *const u8,
        ),
        (
            "mink_rt_net_tcp_accept",
            mink_rt_net_tcp_accept as *const u8,
        ),
        (
            "mink_rt_net_tcp_listener_addr",
            mink_rt_net_tcp_listener_addr as *const u8,
        ),
        (
            "mink_rt_net_tcp_listener_set_deadline",
            mink_rt_net_tcp_listener_set_deadline as *const u8,
        ),
        (
            "mink_rt_net_tcp_listener_close",
            mink_rt_net_tcp_listener_close as *const u8,
        ),
        ("mink_rt_net_tcp_dial", mink_rt_net_tcp_dial as *const u8),
        ("mink_rt_net_tcp_read", mink_rt_net_tcp_read as *const u8),
        ("mink_rt_net_tcp_write", mink_rt_net_tcp_write as *const u8),
        (
            "mink_rt_net_tcp_local_addr",
            mink_rt_net_tcp_local_addr as *const u8,
        ),
        (
            "mink_rt_net_tcp_peer_addr",
            mink_rt_net_tcp_peer_addr as *const u8,
        ),
        (
            "mink_rt_net_tcp_set_deadline",
            mink_rt_net_tcp_set_deadline as *const u8,
        ),
        ("mink_rt_net_tcp_close", mink_rt_net_tcp_close as *const u8),
        ("mink_rt_net_udp_bind", mink_rt_net_udp_bind as *const u8),
        (
            "mink_rt_net_udp_recv_from",
            mink_rt_net_udp_recv_from as *const u8,
        ),
        (
            "mink_rt_net_udp_send_to",
            mink_rt_net_udp_send_to as *const u8,
        ),
        (
            "mink_rt_net_udp_local_addr",
            mink_rt_net_udp_local_addr as *const u8,
        ),
        (
            "mink_rt_net_udp_set_deadline",
            mink_rt_net_udp_set_deadline as *const u8,
        ),
        ("mink_rt_net_udp_close", mink_rt_net_udp_close as *const u8),
        (
            "mink_rt_net_lookup_host",
            mink_rt_net_lookup_host as *const u8,
        ),
    ]
}
