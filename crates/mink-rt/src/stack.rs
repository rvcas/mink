//! Demand-paged, guard-page-protected goroutine stacks and bounded stack pool.
//!
//! Each goroutine stack (`GStack`) consists of:
//! - A non-accessible guard page (`PROT_NONE` on Unix, `PAGE_NOACCESS` on Windows)
//!   at the low address (`mapping_base .. mapping_base + guard_bytes`)
//! - A demand-paged writable usable stack immediately above it
//!   (`usable_base .. usable_top`), sized to a page-aligned multiple (default 512 KiB,
//!   configurable via `MINK_GOROUTINE_STACK_SIZE`).
//!
//! Paired with Cranelift inline stack probing (`probestack_strategy = "inline"`,
//! 4 KiB stride), any stack overflow deterministically faults on the guard page
//! instead of silently corrupting adjacent heap memory.
//!
//! Returned default-sized stacks are advised back to the OS (`MADV_DONTNEED` on Linux,
//! `MADV_FREE` on macOS/BSD) outside the pool mutex and retained in a bounded pool
//! (`MAX_POOLED_STACKS`) to avoid repeated `mmap`/`munmap` TLB shootdowns.

use std::ptr;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

/// Default usable stack size per goroutine (512 KiB).
pub const DEFAULT_GOROUTINE_STACK_BYTES: usize = 512 * 1024;
/// Minimum permitted usable goroutine stack size (64 KiB).
pub const MIN_GOROUTINE_STACK_BYTES: usize = 64 * 1024;
/// Maximum permitted usable goroutine stack size (64 MiB).
pub const MAX_GOROUTINE_STACK_BYTES: usize = 64 * 1024 * 1024;
/// Maximum number of idle default-sized stacks kept warm in the global pool.
pub const MAX_POOLED_STACKS: usize = 64;

/// Snapshot of goroutine stack allocator & pool metrics.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct StackPoolStats {
    pub page_size: usize,
    pub default_usable_bytes: usize,
    pub pooled_count: usize,
    pub max_pooled: usize,
    pub total_allocated: u64,
    pub total_reused: u64,
    pub total_returned: u64,
    pub total_unmapped: u64,
}

static OS_PAGE_SIZE: OnceLock<usize> = OnceLock::new();
static DEFAULT_USABLE_BYTES: OnceLock<usize> = OnceLock::new();
static GLOBAL_STACK_POOL: OnceLock<StackPool> = OnceLock::new();

struct PooledStack {
    mapping_base: *mut u8,
    total_bytes: usize,
    guard_bytes: usize,
    usable_bytes: usize,
}

// SAFETY: A `PooledStack` uniquely owns its OS virtual memory mapping and is only
// accessed by one thread at a time via `StackPool::entries`.
unsafe impl Send for PooledStack {}

struct StackPool {
    max_pooled: usize,
    entries: Mutex<Vec<PooledStack>>,
    pooled_count: AtomicUsize,
    total_allocated: AtomicU64,
    total_reused: AtomicU64,
    total_returned: AtomicU64,
    total_unmapped: AtomicU64,
}

impl StackPool {
    fn new(max_pooled: usize) -> Self {
        Self {
            max_pooled,
            entries: Mutex::new(Vec::with_capacity(max_pooled)),
            pooled_count: AtomicUsize::new(0),
            total_allocated: AtomicU64::new(0),
            total_reused: AtomicU64::new(0),
            total_returned: AtomicU64::new(0),
            total_unmapped: AtomicU64::new(0),
        }
    }

    fn stats(&self) -> StackPoolStats {
        StackPoolStats {
            page_size: os_page_size(),
            default_usable_bytes: default_usable_stack_bytes(),
            pooled_count: self.pooled_count.load(Ordering::Acquire),
            max_pooled: self.max_pooled,
            total_allocated: self.total_allocated.load(Ordering::Acquire),
            total_reused: self.total_reused.load(Ordering::Acquire),
            total_returned: self.total_returned.load(Ordering::Acquire),
            total_unmapped: self.total_unmapped.load(Ordering::Acquire),
        }
    }

    fn acquire_pooled(&self, guard_bytes: usize, usable_bytes: usize) -> PooledStack {
        if let Some(pooled) = {
            let mut pool = self.entries.lock().expect("stack pool lock poisoned");
            let popped = pool.pop();
            if popped.is_some() {
                self.pooled_count.store(pool.len(), Ordering::Release);
                self.total_reused.fetch_add(1, Ordering::Release);
            }
            popped
        } {
            debug_assert_eq!(pooled.guard_bytes, guard_bytes);
            debug_assert_eq!(pooled.usable_bytes, usable_bytes);
            return pooled;
        }

        let (mapping_base, total_bytes) = allocate_guarded_mapping(guard_bytes, usable_bytes);
        self.total_allocated.fetch_add(1, Ordering::Release);
        PooledStack {
            mapping_base,
            total_bytes,
            guard_bytes,
            usable_bytes,
        }
    }

    fn release_pooled(&self, stack: PooledStack) {
        let mapping_base = stack.mapping_base;
        let total_bytes = stack.total_bytes;
        let guard_bytes = stack.guard_bytes;
        let usable_bytes = stack.usable_bytes;

        if self.pooled_count.load(Ordering::Acquire) < self.max_pooled {
            // Advise unused physical stack pages back to the OS strictly OUTSIDE `self.entries`.
            // SAFETY: `mapping_base + guard_bytes .. mapping_base + total_bytes` is our owned usable region.
            unsafe {
                release_stack_pages(mapping_base.add(guard_bytes), usable_bytes);
            }
            let mut returned = false;
            {
                let mut pool = self.entries.lock().expect("stack pool lock poisoned");
                if pool.len() < self.max_pooled {
                    pool.push(PooledStack {
                        mapping_base,
                        total_bytes,
                        guard_bytes,
                        usable_bytes,
                    });
                    self.pooled_count.store(pool.len(), Ordering::Release);
                    self.total_returned.fetch_add(1, Ordering::Release);
                    returned = true;
                }
            }
            if returned {
                return;
            }
        }

        // Unmap strictly OUTSIDE `self.entries`.
        // SAFETY: `mapping_base` was returned by `allocate_guarded_mapping` with `total_bytes`.
        unsafe {
            unmap_stack(mapping_base, total_bytes);
        }
        self.total_unmapped.fetch_add(1, Ordering::Release);
    }

    #[inline]
    fn record_unpooled_allocated(&self) {
        self.total_allocated.fetch_add(1, Ordering::Release);
    }

    #[inline]
    fn record_unpooled_unmapped(&self) {
        self.total_unmapped.fetch_add(1, Ordering::Release);
    }
}

impl Drop for StackPool {
    fn drop(&mut self) {
        let entries = self.entries.get_mut().expect("stack pool lock poisoned");
        for entry in entries.drain(..) {
            // SAFETY: Each pooled entry uniquely owns its OS mapping returned by `allocate_guarded_mapping`.
            unsafe {
                unmap_stack(entry.mapping_base, entry.total_bytes);
            }
        }
        self.pooled_count.store(0, Ordering::Release);
    }
}

fn global_stack_pool() -> &'static StackPool {
    GLOBAL_STACK_POOL.get_or_init(|| StackPool::new(MAX_POOLED_STACKS))
}

/// Returns the host OS virtual memory page size in bytes (cached, power-of-two, `>= 4096`).
pub fn os_page_size() -> usize {
    *OS_PAGE_SIZE.get_or_init(query_os_page_size)
}

/// Returns the configured default usable stack size in bytes (cached, clamped, page-aligned).
pub fn default_usable_stack_bytes() -> usize {
    *DEFAULT_USABLE_BYTES.get_or_init(|| {
        let raw = std::env::var("MINK_GOROUTINE_STACK_SIZE").ok();
        resolve_stack_size(raw.as_deref(), os_page_size())
    })
}

/// Returns a snapshot of goroutine stack allocation and pool reuse statistics.
pub fn stack_pool_stats() -> StackPoolStats {
    let mut stats = global_stack_pool().stats();
    let (p_reused, p_returned) = crate::sched::cached_stack_reuse_counts();
    stats.total_reused += p_reused;
    stats.total_returned += p_returned;
    stats
}

/// Records a warm `GStack` reused directly from the scheduler's `gfree` goroutine cache
/// (fallback path when called from an OS thread without an attached `P`).
#[inline]
pub(crate) fn record_cached_stack_reused() {
    global_stack_pool()
        .total_reused
        .fetch_add(1, Ordering::Relaxed);
}

/// Parses an optional `MINK_GOROUTINE_STACK_SIZE` string, clamps to
/// `[MIN_GOROUTINE_STACK_BYTES, MAX_GOROUTINE_STACK_BYTES]`, and rounds up to `page_size`.
pub(crate) fn resolve_stack_size(raw: Option<&str>, page_size: usize) -> usize {
    let requested = raw
        .and_then(|s| s.trim().parse::<usize>().ok())
        .unwrap_or(DEFAULT_GOROUTINE_STACK_BYTES);
    round_up_to_page(requested, page_size)
}

fn round_up_to_page(requested_bytes: usize, page_size: usize) -> usize {
    let ps = page_size.max(4096);
    let clamped = requested_bytes.clamp(MIN_GOROUTINE_STACK_BYTES, MAX_GOROUTINE_STACK_BYTES);
    clamped.div_ceil(ps) * ps
}

/// Demand-paged, guard-page-protected goroutine stack.
pub struct GStack {
    mapping_base: *mut u8,
    total_bytes: usize,
    guard_bytes: usize,
    usable_bytes: usize,
    poolable: bool,
}

// SAFETY: A `GStack` uniquely owns its OS virtual memory mapping and moves between
// `M` worker threads only when its owning `Goroutine` is parked or finished off-stack.
unsafe impl Send for GStack {}

impl Default for GStack {
    fn default() -> Self {
        Self::new()
    }
}

impl GStack {
    /// Acquires a default-sized guarded goroutine stack (reusing a pooled stack when available).
    pub fn new() -> Self {
        let guard_bytes = guard_size_for_platform(os_page_size());
        let usable_bytes = default_usable_stack_bytes();
        let pooled = global_stack_pool().acquire_pooled(guard_bytes, usable_bytes);
        Self {
            mapping_base: pooled.mapping_base,
            total_bytes: pooled.total_bytes,
            guard_bytes: pooled.guard_bytes,
            usable_bytes: pooled.usable_bytes,
            poolable: true,
        }
    }

    /// Allocates a dedicated (non-pooled) guarded stack with at least `requested_bytes`
    /// of usable space (clamped and rounded up to the OS page size).
    pub fn with_usable_bytes(requested_bytes: usize) -> Self {
        let page_size = os_page_size();
        let guard_bytes = guard_size_for_platform(page_size);
        let usable_bytes = round_up_to_page(requested_bytes, page_size);
        let (mapping_base, total_bytes) = allocate_guarded_mapping(guard_bytes, usable_bytes);
        global_stack_pool().record_unpooled_allocated();
        Self {
            mapping_base,
            total_bytes,
            guard_bytes,
            usable_bytes,
            poolable: false,
        }
    }

    /// Low address of the entire OS virtual mapping (start of the guard page).
    #[inline]
    pub fn mapping_base(&self) -> *mut u8 {
        self.mapping_base
    }

    /// Inclusive low address of the writable usable stack (immediately above the guard page).
    #[inline]
    pub fn usable_base(&self) -> *mut u8 {
        // SAFETY: `self.guard_bytes <= self.total_bytes` within the owned mapping.
        unsafe { self.mapping_base.add(self.guard_bytes) }
    }

    /// Inclusive low address of the writable usable stack as `usize` (used for Windows TIB
    /// `StackLimit` and stack-bounds checks).
    #[inline]
    pub fn usable_bottom(&self) -> usize {
        self.usable_base() as usize
    }

    /// Exclusive high address of the writable usable stack.
    #[inline]
    pub fn usable_top(&self) -> *mut u8 {
        // SAFETY: `self.total_bytes` is the exact byte length of the owned mapping.
        unsafe { self.mapping_base.add(self.total_bytes) }
    }

    /// Exclusive 16-byte-aligned top-of-stack address for initial goroutine frame setup.
    #[inline]
    pub fn top_aligned(&self) -> usize {
        (self.usable_top() as usize) & !15usize
    }

    /// Size of the inaccessible guard region in bytes (`os_page_size()` on Unix/Windows).
    #[inline]
    pub fn guard_bytes(&self) -> usize {
        self.guard_bytes
    }

    /// Size of the writable usable stack region in bytes.
    #[inline]
    pub fn usable_bytes(&self) -> usize {
        self.usable_bytes
    }

    /// Total OS mapping size (`guard_bytes + usable_bytes`) in bytes.
    #[inline]
    pub fn total_bytes(&self) -> usize {
        self.total_bytes
    }

    /// Returns `true` if `addr` falls within this stack's guard page region.
    #[inline]
    pub fn contains_guard_addr(&self, addr: usize) -> bool {
        let base = self.mapping_base as usize;
        addr >= base && addr < base + self.guard_bytes
    }

    /// Returns `true` if `addr` falls within this stack's usable writable region.
    #[inline]
    pub fn contains_usable_addr(&self, addr: usize) -> bool {
        let lo = self.usable_bottom();
        let hi = self.usable_top() as usize;
        addr >= lo && addr < hi
    }
}

impl Drop for GStack {
    fn drop(&mut self) {
        if self.mapping_base.is_null() {
            return;
        }
        let mapping_base = self.mapping_base;
        let total_bytes = self.total_bytes;
        let guard_bytes = self.guard_bytes;
        let usable_bytes = self.usable_bytes;
        self.mapping_base = ptr::null_mut();

        let default_guard = guard_size_for_platform(os_page_size());
        let default_usable = default_usable_stack_bytes();

        if self.poolable && guard_bytes == default_guard && usable_bytes == default_usable {
            global_stack_pool().release_pooled(PooledStack {
                mapping_base,
                total_bytes,
                guard_bytes,
                usable_bytes,
            });
            return;
        }

        // Unmap non-pooled stacks directly.
        // SAFETY: `mapping_base` was returned by `allocate_guarded_mapping` with `total_bytes`.
        unsafe {
            unmap_stack(mapping_base, total_bytes);
        }
        global_stack_pool().record_unpooled_unmapped();
    }
}

// ============================================================================
// Platform Virtual Memory Primitives
// ============================================================================

#[cfg(unix)]
fn guard_size_for_platform(page_size: usize) -> usize {
    page_size
}

#[cfg(unix)]
fn query_os_page_size() -> usize {
    // SAFETY: `sysconf(_SC_PAGESIZE)` is thread-safe and has no pointer arguments.
    let ps = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    if ps > 0 {
        let u = ps as usize;
        if u.is_power_of_two() && u >= 4096 {
            return u;
        }
    }
    4096
}

#[cfg(unix)]
#[inline(never)]
fn allocate_guarded_mapping(guard_bytes: usize, usable_bytes: usize) -> (*mut u8, usize) {
    let total_bytes = guard_bytes
        .checked_add(usable_bytes)
        .expect("goroutine stack size overflow");
    // SAFETY: Anonymous private virtual mapping of `total_bytes`.
    let raw = unsafe {
        libc::mmap(
            ptr::null_mut(),
            total_bytes,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_PRIVATE | libc::MAP_ANON,
            -1,
            0,
        )
    };
    assert!(
        raw != libc::MAP_FAILED && !raw.is_null(),
        "mink runtime failed to mmap {total_bytes}-byte goroutine stack: {}",
        std::io::Error::last_os_error()
    );

    if guard_bytes > 0 {
        // SAFETY: `raw..raw+guard_bytes` is page-aligned inside the mapping we just created.
        let rc = unsafe { libc::mprotect(raw, guard_bytes, libc::PROT_NONE) };
        if rc != 0 {
            let err = std::io::Error::last_os_error();
            // Avoid leaking the virtual mapping on `mprotect` failure.
            unsafe {
                let _ = libc::munmap(raw, total_bytes);
            }
            panic!("mink runtime failed to protect goroutine stack guard page: {err}");
        }
    }

    (raw.cast::<u8>(), total_bytes)
}

#[cfg(unix)]
unsafe fn release_stack_pages(usable_base: *mut u8, usable_bytes: usize) {
    #[cfg(any(
        target_os = "macos",
        target_os = "freebsd",
        target_os = "openbsd",
        target_os = "dragonfly"
    ))]
    let advice = libc::MADV_FREE;

    #[cfg(not(any(
        target_os = "macos",
        target_os = "freebsd",
        target_os = "openbsd",
        target_os = "dragonfly"
    )))]
    let advice = libc::MADV_DONTNEED;

    // SAFETY: Caller passes the page-aligned usable region owned by this `GStack`.
    let _ = unsafe { libc::madvise(usable_base.cast(), usable_bytes, advice) };
}

#[cfg(unix)]
unsafe fn unmap_stack(mapping_base: *mut u8, total_bytes: usize) {
    // SAFETY: Caller passes the exact `(mapping_base, total_bytes)` returned by `mmap`.
    let _ = unsafe { libc::munmap(mapping_base.cast(), total_bytes) };
}

#[cfg(windows)]
mod win_vm {
    use std::ffi::c_void;

    pub const MEM_COMMIT: u32 = 0x1000;
    pub const MEM_RESERVE: u32 = 0x2000;
    pub const MEM_RELEASE: u32 = 0x8000;
    pub const PAGE_NOACCESS: u32 = 0x01;
    pub const PAGE_READWRITE: u32 = 0x04;

    #[repr(C)]
    pub struct SystemInfo {
        pub oem_id: u32,
        pub dw_page_size: u32,
        pub min_app_addr: *mut c_void,
        pub max_app_addr: *mut c_void,
        pub active_proc_mask: usize,
        pub num_procs: u32,
        pub proc_type: u32,
        pub alloc_granularity: u32,
        pub proc_level: u16,
        pub proc_revision: u16,
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        pub fn GetSystemInfo(lp_system_info: *mut SystemInfo);
        pub fn VirtualAlloc(
            lp_address: *mut c_void,
            dw_size: usize,
            fl_allocation_type: u32,
            fl_protect: u32,
        ) -> *mut c_void;
        pub fn VirtualProtect(
            lp_address: *mut c_void,
            dw_size: usize,
            fl_new_protect: u32,
            lpfl_old_protect: *mut u32,
        ) -> i32;
        pub fn VirtualFree(lp_address: *mut c_void, dw_size: usize, dw_free_type: u32) -> i32;
    }
}

#[cfg(windows)]
fn guard_size_for_platform(page_size: usize) -> usize {
    page_size
}

#[cfg(windows)]
fn query_os_page_size() -> usize {
    // SAFETY: `SystemInfo` is a plain C struct zero-initialized before `GetSystemInfo`.
    let mut info: win_vm::SystemInfo = unsafe { std::mem::zeroed() };
    unsafe { win_vm::GetSystemInfo(&mut info) };
    let ps = info.dw_page_size as usize;
    if ps.is_power_of_two() && ps >= 4096 {
        ps
    } else {
        4096
    }
}

#[cfg(windows)]
#[inline(never)]
fn allocate_guarded_mapping(guard_bytes: usize, usable_bytes: usize) -> (*mut u8, usize) {
    let total_bytes = guard_bytes
        .checked_add(usable_bytes)
        .expect("goroutine stack size overflow");
    // SAFETY: Reserves and commits `total_bytes` of private RW memory.
    let raw = unsafe {
        win_vm::VirtualAlloc(
            ptr::null_mut(),
            total_bytes,
            win_vm::MEM_RESERVE | win_vm::MEM_COMMIT,
            win_vm::PAGE_READWRITE,
        )
    };
    assert!(
        !raw.is_null(),
        "mink runtime failed to VirtualAlloc {total_bytes}-byte goroutine stack: {}",
        std::io::Error::last_os_error()
    );

    if guard_bytes > 0 {
        let mut old_protect: u32 = 0;
        // Use permanent `PAGE_NOACCESS` (not one-shot `PAGE_GUARD`) for deterministic overflow fault.
        let ok = unsafe {
            win_vm::VirtualProtect(raw, guard_bytes, win_vm::PAGE_NOACCESS, &mut old_protect)
        };
        if ok == 0 {
            let err = std::io::Error::last_os_error();
            unsafe {
                let _ = win_vm::VirtualFree(raw, 0, win_vm::MEM_RELEASE);
            }
            panic!("mink runtime failed to protect goroutine stack guard page: {err}");
        }
    }

    (raw.cast::<u8>(), total_bytes)
}

#[cfg(windows)]
unsafe fn release_stack_pages(_usable_base: *mut u8, _usable_bytes: usize) {
    // No-op on Windows: pooled stacks retain committed pages until evicted via `VirtualFree`.
}

#[cfg(windows)]
unsafe fn unmap_stack(mapping_base: *mut u8, _total_bytes: usize) {
    // SAFETY: `mapping_base` was returned by `VirtualAlloc`.
    let _ = unsafe { win_vm::VirtualFree(mapping_base.cast(), 0, win_vm::MEM_RELEASE) };
}

#[cfg(not(any(unix, windows)))]
fn guard_size_for_platform(_page_size: usize) -> usize {
    0
}

#[cfg(not(any(unix, windows)))]
fn query_os_page_size() -> usize {
    4096
}

#[cfg(not(any(unix, windows)))]
fn allocate_guarded_mapping(_guard_bytes: usize, usable_bytes: usize) -> (*mut u8, usize) {
    let layout = std::alloc::Layout::from_size_align(usable_bytes, 16).expect("valid stack layout");
    // SAFETY: Non-zero size and power-of-two alignment.
    let base = unsafe { std::alloc::alloc_zeroed(layout) };
    assert!(!base.is_null(), "mink runtime failed to allocate stack");
    (base, usable_bytes)
}

#[cfg(not(any(unix, windows)))]
unsafe fn release_stack_pages(_usable_base: *mut u8, _usable_bytes: usize) {}

#[cfg(not(any(unix, windows)))]
unsafe fn unmap_stack(mapping_base: *mut u8, total_bytes: usize) {
    let layout = std::alloc::Layout::from_size_align(total_bytes, 16).expect("valid stack layout");
    // SAFETY: Matches `allocate_guarded_mapping`.
    unsafe { std::alloc::dealloc(mapping_base, layout) };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn guarded_stack_layout_alignment_and_linux_proc_maps() {
        let ps = os_page_size();
        assert!(ps >= 4096 && ps.is_power_of_two());

        let stack = GStack::with_usable_bytes(DEFAULT_GOROUTINE_STACK_BYTES);
        assert_eq!(stack.guard_bytes(), ps);
        assert_eq!(
            stack.usable_bytes(),
            round_up_to_page(DEFAULT_GOROUTINE_STACK_BYTES, ps)
        );
        assert_eq!(
            stack.total_bytes(),
            stack.guard_bytes() + stack.usable_bytes()
        );
        assert_eq!((stack.mapping_base() as usize) % ps, 0);
        assert_eq!(stack.usable_bottom() % ps, 0);
        assert_eq!(stack.top_aligned() % 16, 0);
        assert_eq!(stack.usable_bottom(), (stack.mapping_base() as usize) + ps);

        let guard_addr = stack.mapping_base() as usize;
        let usable_lo = stack.usable_bottom();
        let usable_hi = stack.usable_top() as usize;
        assert!(stack.contains_guard_addr(guard_addr));
        assert!(stack.contains_guard_addr(guard_addr + ps - 1));
        assert!(!stack.contains_guard_addr(usable_lo));
        assert!(!stack.contains_usable_addr(guard_addr));
        assert!(stack.contains_usable_addr(usable_lo));
        assert!(stack.contains_usable_addr(usable_hi - 1));
        assert!(!stack.contains_usable_addr(usable_hi));

        // Verify both low and high ends of the usable region are genuinely writable/readable.
        unsafe {
            *stack.usable_base() = 0x5A;
            *stack.usable_top().sub(1) = 0xA5;
            assert_eq!(*stack.usable_base(), 0x5A);
            assert_eq!(*stack.usable_top().sub(1), 0xA5);
        }

        // On Linux, parse `/proc/self/maps` in-process to verify the kernel recorded `---p`
        // (PROT_NONE) for the guard page and `rw-p` for the usable stack region.
        #[cfg(target_os = "linux")]
        {
            let maps = std::fs::read_to_string("/proc/self/maps").expect("read /proc/self/maps");
            let mut found_guard_prot_none = false;
            let mut found_usable_rw = false;
            for line in maps.lines() {
                let mut parts = line.split_whitespace();
                let Some(range) = parts.next() else {
                    continue;
                };
                let Some(perms) = parts.next() else {
                    continue;
                };
                let Some((lo_s, hi_s)) = range.split_once('-') else {
                    continue;
                };
                let Ok(lo) = usize::from_str_radix(lo_s, 16) else {
                    continue;
                };
                let Ok(hi) = usize::from_str_radix(hi_s, 16) else {
                    continue;
                };
                if guard_addr >= lo && guard_addr + ps <= hi && perms == "---p" {
                    found_guard_prot_none = true;
                }
                if usable_lo >= lo && usable_hi <= hi && perms == "rw-p" {
                    found_usable_rw = true;
                }
            }
            assert!(
                found_guard_prot_none,
                "expected guard page {guard_addr:#x}..{:#x} to be mapped `---p` in /proc/self/maps",
                guard_addr + ps
            );
            assert!(
                found_usable_rw,
                "expected usable stack {usable_lo:#x}..{usable_hi:#x} to be mapped `rw-p` in /proc/self/maps"
            );
        }
    }

    #[test]
    fn stack_size_config_clamping_and_page_rounding() {
        assert_eq!(
            resolve_stack_size(None, 4096),
            DEFAULT_GOROUTINE_STACK_BYTES
        );
        assert_eq!(
            resolve_stack_size(Some("not-a-number"), 4096),
            DEFAULT_GOROUTINE_STACK_BYTES
        );
        assert_eq!(
            resolve_stack_size(Some("100"), 4096),
            MIN_GOROUTINE_STACK_BYTES
        );
        assert_eq!(resolve_stack_size(Some("70000"), 4096), 73_728);
        assert_eq!(resolve_stack_size(Some("70000"), 16_384), 81_920);
        assert_eq!(
            resolve_stack_size(Some("999999999999"), 4096),
            MAX_GOROUTINE_STACK_BYTES
        );

        let before = stack_pool_stats();
        let custom = GStack::with_usable_bytes(70 * 1024);
        assert_eq!(custom.usable_bytes() % os_page_size(), 0);
        assert!(custom.usable_bytes() >= 70 * 1024);
        drop(custom);
        let after = stack_pool_stats();
        assert!(after.total_unmapped > before.total_unmapped);
    }

    #[test]
    fn stack_pool_reuse_madvise_and_bounded_cap() {
        let guard = guard_size_for_platform(os_page_size());
        let usable = default_usable_stack_bytes();
        let dirty_offset = 4096usize.min(usable - 1);

        // Part A: Isolated `StackPool` exercising the exact acquire/release/cap/madvise/unmap
        // implementation deterministically with zero interference from parallel sibling tests.
        let pool = StackPool::new(MAX_POOLED_STACKS);

        let s1 = pool.acquire_pooled(guard, usable);
        let s1_base = s1.mapping_base as usize;
        unsafe {
            let slot = s1.mapping_base.add(guard + dirty_offset);
            *slot = 0xDE;
            assert_eq!(*slot, 0xDE);
        }
        pool.release_pooled(s1);

        let after_ret = pool.stats();
        assert_eq!(after_ret.total_allocated, 1);
        assert_eq!(after_ret.total_returned, 1);
        assert_eq!(after_ret.pooled_count, 1);
        assert_eq!(after_ret.total_unmapped, 0);

        let s2 = pool.acquire_pooled(guard, usable);
        assert_eq!(
            s2.mapping_base as usize, s1_base,
            "LIFO stack pool must reuse just-returned stack"
        );
        let after_reuse = pool.stats();
        assert_eq!(after_reuse.total_reused, 1);
        assert_eq!(after_reuse.total_allocated, 1);
        assert_eq!(after_reuse.pooled_count, 0);

        // Unconditional Linux `MADV_DONTNEED` zero-fill verification (never skipped!).
        #[cfg(target_os = "linux")]
        {
            let byte = unsafe { *s2.mapping_base.add(guard + dirty_offset) };
            assert_eq!(
                byte, 0,
                "expected MADV_DONTNEED to zero recycled stack page"
            );
        }
        pool.release_pooled(s2);

        // Bounded-cap overflow burst: hold `MAX_POOLED_STACKS + 8` live stacks simultaneously
        // (1 reused from `s2`, 71 freshly mapped), then release all 72 and verify exact counts.
        let mut stacks = Vec::with_capacity(MAX_POOLED_STACKS + 8);
        for _ in 0..(MAX_POOLED_STACKS + 8) {
            stacks.push(pool.acquire_pooled(guard, usable));
        }
        for s in stacks {
            pool.release_pooled(s);
        }

        let burst = pool.stats();
        assert_eq!(burst.pooled_count, MAX_POOLED_STACKS);
        assert_eq!(burst.total_allocated, (MAX_POOLED_STACKS + 8) as u64);
        assert_eq!(burst.total_reused, 2);
        assert_eq!(burst.total_returned, 2 + MAX_POOLED_STACKS as u64);
        assert_eq!(burst.total_unmapped, 8);
        drop(pool);

        // Part B: Race-free global `GStack::new()` / `Drop` wiring smoke check.
        let before = stack_pool_stats();
        let g1 = GStack::new();
        assert_eq!(g1.guard_bytes(), guard);
        assert_eq!(g1.usable_bytes(), usable);
        drop(g1);
        let g2 = GStack::new();
        drop(g2);
        let after = stack_pool_stats();
        assert!(after.pooled_count <= MAX_POOLED_STACKS);
        assert!(
            after.total_reused > before.total_reused,
            "global GStack::new()/Drop must reuse pooled stacks: before={before:?} after={after:?}"
        );
        assert!(
            after.total_returned + after.total_unmapped
                >= before.total_returned + before.total_unmapped + 2,
            "dropped global GStacks must be returned or unmapped: before={before:?} after={after:?}"
        );
    }

    #[test]
    fn stack_pool_concurrent_alloc_drop_respects_cap_and_accounting() {
        use std::sync::{Arc, Barrier};
        use std::thread;

        const THREADS: usize = 4;
        const WAVE1_PER_THREAD: usize = (MAX_POOLED_STACKS * 2) / THREADS;
        const WAVE2_PER_THREAD: usize = MAX_POOLED_STACKS / THREADS;
        const TOTAL_WAVE1: usize = THREADS * WAVE1_PER_THREAD;
        const TOTAL_WAVE2: usize = THREADS * WAVE2_PER_THREAD;
        assert_eq!(TOTAL_WAVE1, MAX_POOLED_STACKS * 2);
        assert_eq!(TOTAL_WAVE2, MAX_POOLED_STACKS);

        let guard = guard_size_for_platform(os_page_size());
        let usable = default_usable_stack_bytes();
        let dirty_offset = 4096usize.min(usable - 1);
        let pool = Arc::new(StackPool::new(MAX_POOLED_STACKS));

        // Wave 1: 4 threads concurrently hold 32 stacks each (128 simultaneous = 2x cap),
        // dirty a page per stack, then release all 128 concurrently.
        let barrier1 = Arc::new(Barrier::new(THREADS));
        let mut handles1 = Vec::with_capacity(THREADS);
        for tid in 0..THREADS {
            let pool_c = Arc::clone(&pool);
            let b1 = Arc::clone(&barrier1);
            handles1.push(thread::spawn(move || {
                let canary = 0xA0u8 | (tid as u8);
                let mut local = Vec::with_capacity(WAVE1_PER_THREAD);
                for _ in 0..WAVE1_PER_THREAD {
                    let s = pool_c.acquire_pooled(guard, usable);
                    unsafe {
                        let slot = s.mapping_base.add(guard + dirty_offset);
                        *slot = canary;
                        assert_eq!(*slot, canary);
                    }
                    local.push(s);
                }
                b1.wait();
                for s in local {
                    pool_c.release_pooled(s);
                }
            }));
        }
        for h in handles1 {
            h.join().expect("wave 1 stack pool thread panicked");
        }

        let after_wave1 = pool.stats();
        assert_eq!(after_wave1.pooled_count, MAX_POOLED_STACKS);
        assert_eq!(after_wave1.total_allocated, TOTAL_WAVE1 as u64);
        assert_eq!(after_wave1.total_reused, 0);
        assert_eq!(after_wave1.total_returned, MAX_POOLED_STACKS as u64);
        assert_eq!(after_wave1.total_unmapped, MAX_POOLED_STACKS as u64);

        // Wave 2: 4 threads concurrently pop all 64 cached stacks, verify unconditional Linux
        // `MADV_DONTNEED` zeroing on every recycled stack, then return all 64 concurrently.
        let barrier2 = Arc::new(Barrier::new(THREADS));
        let mut handles2 = Vec::with_capacity(THREADS);
        for _ in 0..THREADS {
            let pool_c = Arc::clone(&pool);
            let b2 = Arc::clone(&barrier2);
            handles2.push(thread::spawn(move || {
                let mut local = Vec::with_capacity(WAVE2_PER_THREAD);
                for _ in 0..WAVE2_PER_THREAD {
                    let s = pool_c.acquire_pooled(guard, usable);
                    #[cfg(target_os = "linux")]
                    {
                        let byte = unsafe { *s.mapping_base.add(guard + dirty_offset) };
                        assert_eq!(
                            byte, 0,
                            "expected MADV_DONTNEED to zero concurrently recycled stack page"
                        );
                    }
                    local.push(s);
                }
                b2.wait();
                for s in local {
                    pool_c.release_pooled(s);
                }
            }));
        }
        for h in handles2 {
            h.join().expect("wave 2 stack pool thread panicked");
        }

        let after_wave2 = pool.stats();
        assert_eq!(after_wave2.pooled_count, MAX_POOLED_STACKS);
        assert_eq!(after_wave2.total_allocated, TOTAL_WAVE1 as u64);
        assert_eq!(after_wave2.total_reused, TOTAL_WAVE2 as u64);
        assert_eq!(
            after_wave2.total_returned,
            (MAX_POOLED_STACKS + TOTAL_WAVE2) as u64
        );
        assert_eq!(after_wave2.total_unmapped, MAX_POOLED_STACKS as u64);
        assert_eq!(
            after_wave2.total_returned - after_wave2.total_reused,
            after_wave2.pooled_count as u64
        );
        assert_eq!(
            after_wave2.total_allocated - after_wave2.total_unmapped,
            after_wave2.pooled_count as u64
        );
    }
}
