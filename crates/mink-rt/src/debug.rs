//! Runtime debug metadata registry (`MinkDebugTable`) and PC -> `file:line:col` resolution.
//!
//! Both AOT binaries (static `.rodata`/`.data.rel.ro` tables with `owner_id = 0`) and in-process
//! Cranelift JIT programs (heap-pinned tables with non-zero `owner_id`) register tables using the
//! exact same `#[repr(C)]` ABI. Lock ordering guarantees that `DEBUG_TABLES` is strictly a leaf
//! lock: no code holding it ever acquires GC, scheduler, or panic locks or allocates on Mink's
//! GC heap.

use std::slice;
use std::sync::{OnceLock, RwLock};

/// Sentinel `file_idx` indicating an unknown or synthetic source file.
pub const DEBUG_FILE_UNKNOWN: u32 = u32::MAX;

/// Source file path entry (`size = 16`, `align = 8` on 64-bit targets).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct MinkDebugFile {
    pub path_ptr: *const u8,
    pub path_len: usize,
}

/// Sorted PC-range -> source-location mapping within one function
/// (`size = 20`, `align = 4`, sorted ascending by `code_start`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MinkDebugLineEntry {
    /// Inclusive byte offset from `MinkDebugFunc.func_start`. MUST be sorted ascending.
    pub code_start: u32,
    /// Exclusive byte offset from `MinkDebugFunc.func_start`.
    pub code_end: u32,
    /// Index into `MinkDebugTable.files[0..files_len]` or [`DEBUG_FILE_UNKNOWN`].
    pub file_idx: u32,
    /// 1-based line number (`0` if unknown).
    pub line: u32,
    /// 1-based UTF-8 byte column (`0` if unknown).
    pub col: u32,
}

/// Per-function debug metadata (`size = 56`, `align = 8`, zero padding holes on 64-bit targets).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct MinkDebugFunc {
    pub func_start: *const u8,
    pub func_len: u32,
    pub decl_file_idx: u32,
    pub decl_line: u32,
    pub decl_col: u32,
    pub name_ptr: *const u8,
    pub name_len: usize,
    pub entries_ptr: *const MinkDebugLineEntry,
    pub entries_len: usize,
}

/// Top-level debug table registered per AOT module or JIT program (`size = 32`, `align = 8`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct MinkDebugTable {
    pub files_ptr: *const MinkDebugFile,
    pub files_len: usize,
    pub funcs_ptr: *const MinkDebugFunc,
    pub funcs_len: usize,
}

#[cfg(target_pointer_width = "64")]
const _: () = {
    assert!(std::mem::size_of::<MinkDebugFile>() == 16);
    assert!(std::mem::align_of::<MinkDebugFile>() == 8);
    assert!(std::mem::offset_of!(MinkDebugFile, path_ptr) == 0);
    assert!(std::mem::offset_of!(MinkDebugFile, path_len) == 8);

    assert!(std::mem::size_of::<MinkDebugLineEntry>() == 20);
    assert!(std::mem::align_of::<MinkDebugLineEntry>() == 4);
    assert!(std::mem::offset_of!(MinkDebugLineEntry, code_start) == 0);
    assert!(std::mem::offset_of!(MinkDebugLineEntry, code_end) == 4);
    assert!(std::mem::offset_of!(MinkDebugLineEntry, file_idx) == 8);
    assert!(std::mem::offset_of!(MinkDebugLineEntry, line) == 12);
    assert!(std::mem::offset_of!(MinkDebugLineEntry, col) == 16);

    assert!(std::mem::size_of::<MinkDebugFunc>() == 56);
    assert!(std::mem::align_of::<MinkDebugFunc>() == 8);
    assert!(std::mem::offset_of!(MinkDebugFunc, func_start) == 0);
    assert!(std::mem::offset_of!(MinkDebugFunc, func_len) == 8);
    assert!(std::mem::offset_of!(MinkDebugFunc, decl_file_idx) == 12);
    assert!(std::mem::offset_of!(MinkDebugFunc, decl_line) == 16);
    assert!(std::mem::offset_of!(MinkDebugFunc, decl_col) == 20);
    assert!(std::mem::offset_of!(MinkDebugFunc, name_ptr) == 24);
    assert!(std::mem::offset_of!(MinkDebugFunc, name_len) == 32);
    assert!(std::mem::offset_of!(MinkDebugFunc, entries_ptr) == 40);
    assert!(std::mem::offset_of!(MinkDebugFunc, entries_len) == 48);

    assert!(std::mem::size_of::<MinkDebugTable>() == 32);
    assert!(std::mem::align_of::<MinkDebugTable>() == 8);
    assert!(std::mem::offset_of!(MinkDebugTable, files_ptr) == 0);
    assert!(std::mem::offset_of!(MinkDebugTable, files_len) == 8);
    assert!(std::mem::offset_of!(MinkDebugTable, funcs_ptr) == 16);
    assert!(std::mem::offset_of!(MinkDebugTable, funcs_len) == 24);
};

/// Resolved Mink source location for one call stack frame.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedFrame {
    pub func_name: String,
    pub file: String,
    pub line: u32,
    pub col: u32,
}

impl ResolvedFrame {
    /// Formats one indented stack trace frame line.
    pub fn format_line(&self) -> String {
        if self.line > 0 && self.col > 0 {
            format!(
                "  {} ({}:{}:{})",
                self.func_name, self.file, self.line, self.col
            )
        } else if self.line > 0 {
            format!("  {} ({}:{})", self.func_name, self.file, self.line)
        } else {
            format!("  {} ({})", self.func_name, self.file)
        }
    }
}

struct RegisteredDebugTable {
    owner_id: u64,
    table: *const MinkDebugTable,
    /// Sorted ascending by `func_start`: `(func_start, func_end, func_idx)`.
    sorted_funcs: Vec<(usize, usize, usize)>,
}

// SAFETY: AOT tables (`owner_id == 0`) live in static read-only memory for the process lifetime.
// JIT tables (`owner_id != 0`) remain immutable and valid until `unregister_debug_table(owner_id)`
// finishes under the exclusive `DEBUG_TABLES.write()` lock in `JitProgram::drop` BEFORE backing
// slices or JIT code pages are freed.
unsafe impl Send for RegisteredDebugTable {}
unsafe impl Sync for RegisteredDebugTable {}

static DEBUG_TABLES: OnceLock<RwLock<Vec<RegisteredDebugTable>>> = OnceLock::new();

fn debug_tables() -> &'static RwLock<Vec<RegisteredDebugTable>> {
    DEBUG_TABLES.get_or_init(|| RwLock::new(Vec::new()))
}

unsafe fn register_debug_table_inner(owner_id: u64, table: *const MinkDebugTable) {
    if table.is_null() {
        return;
    }

    // Build sorted PC index outside the write lock.
    // SAFETY: Caller guarantees `table` and its referenced arrays remain valid and immutable.
    let t = unsafe { &*table };
    let funcs = if t.funcs_ptr.is_null() || t.funcs_len == 0 {
        &[]
    } else {
        unsafe { slice::from_raw_parts(t.funcs_ptr, t.funcs_len) }
    };

    let mut sorted_funcs = Vec::with_capacity(funcs.len());
    for (idx, f) in funcs.iter().enumerate() {
        if !f.func_start.is_null() && f.func_len > 0 {
            let start = f.func_start as usize;
            let end = start.saturating_add(f.func_len as usize);
            sorted_funcs.push((start, end, idx));
        }
    }
    sorted_funcs.sort_unstable_by_key(|&(start, _, _)| start);

    let mut tables = debug_tables()
        .write()
        .expect("debug tables write lock poisoned");
    if tables
        .iter()
        .any(|reg| reg.owner_id == owner_id && reg.table == table)
    {
        return;
    }
    tables.push(RegisteredDebugTable {
        owner_id,
        table,
        sorted_funcs,
    });
}

/// Registers an AOT static read-only [`MinkDebugTable`] (`owner_id = 0`).
///
/// Null pointers are ignored, and repeated registrations of the same pointer are idempotent.
///
/// # Safety
/// When non-null, `table` and all pointers nested inside it must remain valid and immutable for
/// the remainder of the process lifetime.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mink_rt_register_debug_table(table: *const MinkDebugTable) {
    // SAFETY: Forwarded from caller's contract for static AOT debug tables.
    unsafe { register_debug_table_inner(0, table) };
}

/// Registers a JIT-owned [`MinkDebugTable`] tagged with `owner_id != 0`.
///
/// Deduplicates idempotently by `(owner_id, table)`.
///
/// # Safety
/// When non-null, `table` and all pointers nested inside it must remain valid and immutable until
/// [`unregister_debug_table`] returns for `owner_id`.
pub unsafe fn register_debug_table_owned(owner_id: u64, table: *const MinkDebugTable) {
    // SAFETY: Forwarded from caller's contract for owned JIT debug tables.
    unsafe { register_debug_table_inner(owner_id, table) };
}

/// Unregisters all debug tables owned by `owner_id`.
///
/// No-op when `owner_id == 0` so AOT static tables cannot be unregistered accidentally.
/// Acquires the exclusive `DEBUG_TABLES` write lock before returning so no concurrent lookup can
/// observe pointers into freed JIT storage.
pub fn unregister_debug_table(owner_id: u64) {
    if owner_id == 0 {
        return;
    }
    let mut tables = debug_tables()
        .write()
        .expect("debug tables write lock poisoned");
    tables.retain(|reg| reg.owner_id != owner_id);
}

/// Returns the number of currently registered debug tables for `owner_id`.
pub fn debug_table_count_for_owner(owner_id: u64) -> usize {
    let tables = debug_tables()
        .read()
        .expect("debug tables read lock poisoned");
    tables.iter().filter(|reg| reg.owner_id == owner_id).count()
}

unsafe fn decode_utf8_lossy(ptr: *const u8, len: usize) -> String {
    if ptr.is_null() || len == 0 {
        return String::new();
    }
    // SAFETY: Caller guarantees `(ptr, len)` refers to valid readable bytes in a registered table.
    let bytes = unsafe { slice::from_raw_parts(ptr, len) };
    String::from_utf8_lossy(bytes).into_owned()
}

/// Resolves a return address pushed by a `call`/`bl` instruction by looking up
/// `ret_addr.saturating_sub(1)`, landing inside the calling instruction's byte range.
pub fn lookup_return_addr(ret_addr: usize) -> Option<ResolvedFrame> {
    if ret_addr == 0 {
        return None;
    }
    lookup_pc(ret_addr.saturating_sub(1))
}

/// Resolves an exact instruction address `pc` across all currently registered [`MinkDebugTable`]s.
pub fn lookup_pc(pc: usize) -> Option<ResolvedFrame> {
    let tables = debug_tables()
        .read()
        .expect("debug tables read lock poisoned");

    for reg in tables.iter() {
        let pos = reg
            .sorted_funcs
            .partition_point(|&(start, _, _)| start <= pc);
        if pos == 0 {
            continue;
        }
        let (start, end, func_idx) = reg.sorted_funcs[pos - 1];
        if pc < start || pc >= end {
            continue;
        }

        // SAFETY: Holding `DEBUG_TABLES` read lock guarantees `reg.table` and all referenced slices
        // remain live and immutable for the duration of this lookup.
        let t = unsafe { &*reg.table };
        let funcs = if t.funcs_ptr.is_null() || t.funcs_len == 0 {
            &[]
        } else {
            unsafe { slice::from_raw_parts(t.funcs_ptr, t.funcs_len) }
        };
        let Some(func) = funcs.get(func_idx) else {
            continue;
        };
        let files = if t.files_ptr.is_null() || t.files_len == 0 {
            &[]
        } else {
            unsafe { slice::from_raw_parts(t.files_ptr, t.files_len) }
        };
        let entries = if func.entries_ptr.is_null() || func.entries_len == 0 {
            &[]
        } else {
            unsafe { slice::from_raw_parts(func.entries_ptr, func.entries_len) }
        };

        let rel_offset = (pc - start) as u32;
        let (file_idx, line, col) = resolve_line_entry(func, entries, rel_offset);

        let file = if file_idx != DEBUG_FILE_UNKNOWN {
            files
                .get(file_idx as usize)
                .map(|f| unsafe { decode_utf8_lossy(f.path_ptr, f.path_len) })
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| "<unknown>".to_owned())
        } else {
            "<unknown>".to_owned()
        };

        let func_name = {
            let decoded = unsafe { decode_utf8_lossy(func.name_ptr, func.name_len) };
            if decoded.is_empty() {
                "<unknown>".to_owned()
            } else {
                decoded
            }
        };

        return Some(ResolvedFrame {
            func_name,
            file,
            line,
            col,
        });
    }

    None
}

fn resolve_line_entry(
    func: &MinkDebugFunc,
    entries: &[MinkDebugLineEntry],
    rel_offset: u32,
) -> (u32, u32, u32) {
    let idx = entries.partition_point(|e| e.code_start <= rel_offset);
    if idx > 0 {
        let cand = &entries[idx - 1];
        if rel_offset < cand.code_end && cand.line > 0 && cand.file_idx != DEBUG_FILE_UNKNOWN {
            return (cand.file_idx, cand.line, cand.col);
        }
        // In an unattributed gap past `code_end` or at a synthetic zero-line entry:
        // scan backward to the nearest valid preceding entry.
        let mut k = idx;
        while k > 0 {
            k -= 1;
            let e = &entries[k];
            if e.line > 0 && e.file_idx != DEBUG_FILE_UNKNOWN {
                return (e.file_idx, e.line, e.col);
            }
        }
    }
    (func.decl_file_idx, func.decl_line, func.decl_col)
}

#[cfg(test)]
mod tests {
    use std::ptr;
    use std::sync::atomic::{AtomicU64, Ordering};

    use super::*;

    static NEXT_TEST_OWNER: AtomicU64 = AtomicU64::new(0x7000_0000_0000_0001);

    fn fresh_owner() -> u64 {
        NEXT_TEST_OWNER.fetch_add(1, Ordering::Relaxed)
    }

    #[test]
    fn debug_table_register_lookup_interval_gap_prologue_and_unregister() {
        let owner = fresh_owner();
        let file0 = b"main.mink";
        let file1 = b"helper.mink";
        let files = [
            MinkDebugFile {
                path_ptr: file0.as_ptr(),
                path_len: file0.len(),
            },
            MinkDebugFile {
                path_ptr: file1.as_ptr(),
                path_len: file1.len(),
            },
        ];

        // Synthetic code buffers with unique addresses so parallel tests never collide.
        let code_a = [0u8; 64];
        let code_b = [0u8; 32];
        let base_a = code_a.as_ptr() as usize;
        let base_b = code_b.as_ptr() as usize;

        let entries_a = [
            MinkDebugLineEntry {
                code_start: 8,
                code_end: 20,
                file_idx: 0,
                line: 10,
                col: 5,
            },
            // Gap at [20..28) should fall back to preceding valid entry (line 10, col 5)
            MinkDebugLineEntry {
                code_start: 28,
                code_end: 40,
                file_idx: 0,
                line: 12,
                col: 9,
            },
            // Unattributed synthetic entry at [40..48) should scan backward to line 12
            MinkDebugLineEntry {
                code_start: 40,
                code_end: 48,
                file_idx: DEBUG_FILE_UNKNOWN,
                line: 0,
                col: 0,
            },
        ];

        let name_a = b"Outer";
        let name_b = b"Inner";
        // Intentionally register functions out of address order to test registration-time sort.
        let funcs = [
            MinkDebugFunc {
                func_start: code_b.as_ptr(),
                func_len: code_b.len() as u32,
                decl_file_idx: 1,
                decl_line: 3,
                decl_col: 1,
                name_ptr: name_b.as_ptr(),
                name_len: name_b.len(),
                entries_ptr: ptr::null(),
                entries_len: 0,
            },
            MinkDebugFunc {
                func_start: code_a.as_ptr(),
                func_len: code_a.len() as u32,
                decl_file_idx: 0,
                decl_line: 7,
                decl_col: 1,
                name_ptr: name_a.as_ptr(),
                name_len: name_a.len(),
                entries_ptr: entries_a.as_ptr(),
                entries_len: entries_a.len(),
            },
        ];

        let table = MinkDebugTable {
            files_ptr: files.as_ptr(),
            files_len: files.len(),
            funcs_ptr: funcs.as_ptr(),
            funcs_len: funcs.len(),
        };

        // Null is safely ignored.
        unsafe { register_debug_table_owned(owner, ptr::null()) };
        assert_eq!(debug_table_count_for_owner(owner), 0);

        // Idempotent duplicate registration.
        unsafe {
            register_debug_table_owned(owner, &table);
            register_debug_table_owned(owner, &table);
        }
        assert_eq!(debug_table_count_for_owner(owner), 1);

        // Prologue offset before first entry -> falls back to decl location.
        assert_eq!(
            lookup_pc(base_a),
            Some(ResolvedFrame {
                func_name: "Outer".to_owned(),
                file: "main.mink".to_owned(),
                line: 7,
                col: 1,
            })
        );
        // Exact interval match.
        assert_eq!(
            lookup_pc(base_a + 12),
            Some(ResolvedFrame {
                func_name: "Outer".to_owned(),
                file: "main.mink".to_owned(),
                line: 10,
                col: 5,
            })
        );
        // Return address right at `code_end` maps via `ret_addr - 1` back into line 10.
        assert_eq!(
            lookup_return_addr(base_a + 20),
            Some(ResolvedFrame {
                func_name: "Outer".to_owned(),
                file: "main.mink".to_owned(),
                line: 10,
                col: 5,
            })
        );
        // Gap at offset 24 scans backward to line 10.
        assert_eq!(
            lookup_pc(base_a + 24),
            Some(ResolvedFrame {
                func_name: "Outer".to_owned(),
                file: "main.mink".to_owned(),
                line: 10,
                col: 5,
            })
        );
        // Synthetic zero-line entry at offset 44 scans backward to line 12.
        assert_eq!(
            lookup_pc(base_a + 44),
            Some(ResolvedFrame {
                func_name: "Outer".to_owned(),
                file: "main.mink".to_owned(),
                line: 12,
                col: 9,
            })
        );
        // Empty-entries function falls back to decl location; ret_addr == func_end hits last byte.
        assert_eq!(
            lookup_return_addr(base_b + code_b.len()),
            Some(ResolvedFrame {
                func_name: "Inner".to_owned(),
                file: "helper.mink".to_owned(),
                line: 3,
                col: 1,
            })
        );
        assert_eq!(lookup_pc(base_b + code_b.len()), None);
        assert_eq!(lookup_return_addr(0), None);

        // `unregister_debug_table(0)` is a strict no-op and never touches owned tables.
        unregister_debug_table(0);
        assert_eq!(debug_table_count_for_owner(owner), 1);

        // Unregister removes the table completely.
        unregister_debug_table(owner);
        assert_eq!(debug_table_count_for_owner(owner), 0);
        assert_eq!(lookup_pc(base_a + 12), None);
        assert_eq!(lookup_pc(base_b), None);
    }
}
