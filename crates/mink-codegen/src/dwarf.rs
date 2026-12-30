//! DWARF v4 debug section emission (ELF/COFF/Mach-O), Cranelift `SourceLoc` mapping,
//! AOT static `MinkDebugTable` emission, and move-safe JIT `OwnedJitDebugTable` construction.

use std::collections::HashMap;
use std::ptr;
use std::sync::Arc;

use cranelift_codegen::Context;
use cranelift_codegen::ir::{Endianness as ClifEndianness, SourceLoc};
use cranelift_module::{DataDescription, DataId, FuncId as ClifFuncId, Linkage, Module};
use cranelift_object::object::BinaryFormat;
use cranelift_object::object::write::{
    Relocation as ObjRelocation, RelocationEncoding, RelocationFlags, RelocationKind, SectionId,
    SectionKind, StandardSegment, SymbolId,
};
use cranelift_object::{ObjectModule, ObjectProduct};
use gimli::write::{
    Address, AttributeValue, DwarfUnit, EndianVec, LineProgram, LineString, Range, RangeList,
    Relocation, RelocationTarget, Sections, Writer,
};
use mink_diagnostics::{Diagnostic, DiagnosticBag};
use mink_mir::MirFunction;
use mink_rt::debug::{
    DEBUG_FILE_UNKNOWN, MinkDebugFile, MinkDebugFunc, MinkDebugLineEntry, MinkDebugTable,
};
use mink_span::{FileId, SourceMap, Span};
use target_lexicon::{Endianness as TripleEndianness, Triple};

use crate::lower::mangle_fn_name;

// ---------------------------------------------------------------------------
// Canonical `#[repr(C)]` layout constants (verified in lockstep with `mink-rt`)
// ---------------------------------------------------------------------------

const DEBUG_FILE_SIZE: usize = 16;
const DEBUG_FILE_OFF_PATH_PTR: u32 = 0;
const DEBUG_FILE_OFF_PATH_LEN: usize = 8;

const DEBUG_LINE_ENTRY_SIZE: usize = 20;
const DEBUG_LINE_ENTRY_OFF_CODE_START: usize = 0;
const DEBUG_LINE_ENTRY_OFF_CODE_END: usize = 4;
const DEBUG_LINE_ENTRY_OFF_FILE_IDX: usize = 8;
const DEBUG_LINE_ENTRY_OFF_LINE: usize = 12;
const DEBUG_LINE_ENTRY_OFF_COL: usize = 16;

const DEBUG_FUNC_SIZE: usize = 56;
const DEBUG_FUNC_OFF_FUNC_START: u32 = 0;
const DEBUG_FUNC_OFF_FUNC_LEN: usize = 8;
const DEBUG_FUNC_OFF_DECL_FILE_IDX: usize = 12;
const DEBUG_FUNC_OFF_DECL_LINE: usize = 16;
const DEBUG_FUNC_OFF_DECL_COL: usize = 20;
const DEBUG_FUNC_OFF_NAME_PTR: u32 = 24;
const DEBUG_FUNC_OFF_NAME_LEN: usize = 32;
const DEBUG_FUNC_OFF_ENTRIES_PTR: u32 = 40;
const DEBUG_FUNC_OFF_ENTRIES_LEN: usize = 48;

const DEBUG_TABLE_SIZE: usize = 32;
const DEBUG_TABLE_OFF_FILES_PTR: u32 = 0;
const DEBUG_TABLE_OFF_FILES_LEN: usize = 8;
const DEBUG_TABLE_OFF_FUNCS_PTR: u32 = 16;
const DEBUG_TABLE_OFF_FUNCS_LEN: usize = 24;

// ---------------------------------------------------------------------------
// SourceLocTable & Cranelift MachSrcLoc extraction
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct SourceLocEntry {
    pub file_idx: u32,
    pub line: u32, // 1-based
    pub col: u32,  // 1-based UTF-8 byte column
}

#[derive(Default)]
pub(crate) struct SourceLocTable {
    entries: Vec<SourceLocEntry>, // 1-based Cranelift SourceLoc ID -> entries[id - 1]
    dedup: HashMap<SourceLocEntry, u32>,
    local_mode: bool,
    local_files: Vec<String>,
    file_remap: HashMap<FileId, u32>,
}

impl SourceLocTable {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// Creates a CGU-isolated table that remaps encountered [`FileId`]s to dense local
    /// `0..local_files.len()` indices so unrelated files in `SourceMap` cannot shift indices
    /// or leak into per-CGU `.o` debug tables.
    pub(crate) fn new_local() -> Self {
        Self {
            local_mode: true,
            ..Self::default()
        }
    }

    /// Resolves `file` to a table-local file index (global `file.0` in global mode, dense local
    /// index in CGU-local mode).
    pub(crate) fn intern_file(&mut self, sources: &SourceMap, file: FileId) -> Option<u32> {
        if file == FileId::DUMMY {
            return None;
        }
        if !self.local_mode {
            return Some(file.0);
        }
        if let Some(&idx) = self.file_remap.get(&file) {
            return Some(idx);
        }
        let name = sources.file_name(file)?.to_owned();
        let idx = self.local_files.len() as u32;
        self.local_files.push(name);
        self.file_remap.insert(file, idx);
        Some(idx)
    }

    pub(crate) fn local_files(&self) -> &[String] {
        &self.local_files
    }

    /// Interns `(file_idx, line, col)` and returns a valid non-default 31-bit [`SourceLoc`].
    pub(crate) fn intern(&mut self, entry: SourceLocEntry) -> SourceLoc {
        if let Some(&id) = self.dedup.get(&entry) {
            return SourceLoc::new(id);
        }
        // Keep ID strictly in `1..0x7fff_ffff` (never 0, never `0x7fff_ffff` default sentinel).
        let next = self.entries.len() + 1;
        if next >= 0x7fff_ffff {
            return SourceLoc::default();
        }
        let id = next as u32;
        self.entries.push(entry);
        self.dedup.insert(entry, id);
        SourceLoc::new(id)
    }

    pub(crate) fn intern_span(&mut self, sources: &SourceMap, span: Span) -> SourceLoc {
        if span.file == FileId::DUMMY {
            return SourceLoc::default();
        }
        let Some((line, col)) = sources.line_col_1based(span.file, span.start) else {
            return SourceLoc::default();
        };
        let Some(file_idx) = self.intern_file(sources, span.file) else {
            return SourceLoc::default();
        };
        self.intern(SourceLocEntry {
            file_idx,
            line,
            col,
        })
    }

    pub(crate) fn get(&self, id: u32) -> Option<SourceLocEntry> {
        id.checked_sub(1)
            .and_then(|idx| self.entries.get(idx as usize).copied())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct CompiledSrcLoc {
    pub start: u32,
    pub end: u32,
    pub file_idx: u32,
    pub line: u32,
    pub col: u32,
}

#[derive(Debug, Clone)]
pub(crate) struct CompiledFuncDebug {
    pub clif_func_id: ClifFuncId,
    pub human_name: String,
    pub linkage_name: String,
    pub is_exported: bool,
    pub code_len: u32,
    pub decl_file_idx: Option<u32>,
    pub decl_line: u32,
    pub decl_col: u32,
    pub locs: Vec<CompiledSrcLoc>,
}

/// Extracts compiled machine-code length and coalesced sorted PC-offset source locations from
/// `ctx.compiled_code()` immediately after `module.define_function`.
pub(crate) fn extract_compiled_func_debug(
    clif_func_id: ClifFuncId,
    func: &MirFunction,
    is_pkg_init: bool,
    sources: Option<&SourceMap>,
    srcloc_table: &mut SourceLocTable,
    ctx: &Context,
) -> CompiledFuncDebug {
    extract_compiled_func_debug_with_name(
        clif_func_id,
        func,
        &func.name,
        is_pkg_init,
        sources,
        srcloc_table,
        ctx,
    )
}

/// Same as [`extract_compiled_func_debug`], but emits DWARF `DW_AT_name` / `DW_AT_linkage_name`
/// and `MinkDebugFunc.name` using an explicit canonical function name `func_name` (used by
/// incremental CGU caching so closure symbols are invariant to whole-program `FuncId` shifts).
pub(crate) fn extract_compiled_func_debug_with_name(
    clif_func_id: ClifFuncId,
    func: &MirFunction,
    func_name: &str,
    is_pkg_init: bool,
    sources: Option<&SourceMap>,
    srcloc_table: &mut SourceLocTable,
    ctx: &Context,
) -> CompiledFuncDebug {
    let compiled = ctx
        .compiled_code()
        .expect("define_function must populate Context::compiled_code");
    let code_len = compiled.buffer.data().len() as u32;
    let base = ctx.func.params.base_srcloc();

    let (decl_file_idx, decl_line, decl_col) = match sources {
        Some(sm) if func.span.file != FileId::DUMMY => {
            match sm.line_col_1based(func.span.file, func.span.start) {
                Some((line, col)) => (srcloc_table.intern_file(sm, func.span.file), line, col),
                None => (None, 0, 0),
            }
        }
        _ => (None, 0, 0),
    };

    let mut locs: Vec<CompiledSrcLoc> = Vec::new();
    for s in compiled.buffer.get_srclocs_sorted() {
        let abs = if s.loc.is_abs() {
            s.loc.as_abs()
        } else {
            s.loc.relocate(base)
        };
        if abs.is_default() || s.end <= s.start {
            continue;
        }
        let Some(entry) = srcloc_table.get(abs.bits()) else {
            continue;
        };
        if let Some(last) = locs.last_mut()
            && last.file_idx == entry.file_idx
            && last.line == entry.line
            && last.col == entry.col
            && last.end == s.start
        {
            last.end = s.end;
            continue;
        }
        locs.push(CompiledSrcLoc {
            start: s.start,
            end: s.end,
            file_idx: entry.file_idx,
            line: entry.line,
            col: entry.col,
        });
    }

    let linkage_name = if is_pkg_init {
        "mink_pkg_init".to_owned()
    } else {
        mangle_fn_name(func_name)
    };

    CompiledFuncDebug {
        clif_func_id,
        human_name: func_name.to_owned(),
        linkage_name,
        is_exported: !is_pkg_init,
        code_len,
        decl_file_idx,
        decl_line,
        decl_col,
        locs,
    }
}

pub(crate) fn collect_source_files(sources: Option<&SourceMap>) -> Vec<String> {
    match sources {
        Some(sm) => sm.files().iter().map(|f| f.name.clone()).collect(),
        None => Vec::new(),
    }
}

// ---------------------------------------------------------------------------
// DWARF v4 emission (ELF / COFF / Mach-O)
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct DwarfSectionWriter {
    writer: EndianVec<gimli::RunTimeEndian>,
    relocations: Vec<Relocation>,
    /// True for ELF/COFF (section-to-section offsets use relocations); false for Mach-O
    /// (where `dsymutil`/`lldb`/`gimli` read inline section offsets without relocations).
    relocate_section_offsets: bool,
}

impl DwarfSectionWriter {
    fn new(endian: gimli::RunTimeEndian, relocate_section_offsets: bool) -> Self {
        Self {
            writer: EndianVec::new(endian),
            relocations: Vec::new(),
            relocate_section_offsets,
        }
    }
}

impl Writer for DwarfSectionWriter {
    type Endian = gimli::RunTimeEndian;

    fn endian(&self) -> Self::Endian {
        self.writer.endian()
    }

    fn len(&self) -> usize {
        self.writer.len()
    }

    fn write(&mut self, bytes: &[u8]) -> gimli::write::Result<()> {
        self.writer.write(bytes)
    }

    fn write_at(&mut self, offset: usize, bytes: &[u8]) -> gimli::write::Result<()> {
        self.writer.write_at(offset, bytes)
    }

    fn write_address(&mut self, address: Address, size: u8) -> gimli::write::Result<()> {
        match address {
            Address::Constant(val) => self.writer.write_udata(val, size),
            Address::Symbol { symbol, addend } => {
                self.relocations.push(Relocation {
                    offset: self.len(),
                    size,
                    target: RelocationTarget::Symbol(symbol),
                    addend,
                    eh_pe: None,
                });
                self.writer.write_udata(0, size)
            }
        }
    }

    fn write_offset(
        &mut self,
        val: usize,
        section: gimli::SectionId,
        size: u8,
    ) -> gimli::write::Result<()> {
        if self.relocate_section_offsets {
            self.relocations.push(Relocation {
                offset: self.len(),
                size,
                target: RelocationTarget::Section(section),
                addend: val as i64,
                eh_pe: None,
            });
            self.writer.write_udata(0, size)
        } else {
            self.writer.write_udata(val as u64, size)
        }
    }

    fn write_offset_at(
        &mut self,
        offset: usize,
        val: usize,
        section: gimli::SectionId,
        size: u8,
    ) -> gimli::write::Result<()> {
        if self.relocate_section_offsets {
            self.relocations.push(Relocation {
                offset,
                size,
                target: RelocationTarget::Section(section),
                addend: val as i64,
                eh_pe: None,
            });
            self.writer.write_udata_at(offset, 0, size)
        } else {
            self.writer.write_udata_at(offset, val as u64, size)
        }
    }
}

/// Strips interior NUL bytes (which panic `gimli::write::LineProgram` in DWARF v4) and splits a
/// path into `(optional_dir, non_empty_filename)`.
fn split_dir_file(raw: &str) -> (Option<String>, String) {
    let clean: String = raw.chars().filter(|&c| c != '\0').collect();
    if clean.is_empty() {
        return (None, "<unknown>".to_owned());
    }
    if let Some(pos) = clean.rfind(['/', '\\']) {
        let dir = &clean[..pos];
        let file = &clean[pos + 1..];
        let dir_opt = if pos == 0 && clean.starts_with('/') {
            Some("/".to_owned())
        } else if dir.is_empty() || dir == "." {
            None
        } else {
            Some(dir.to_owned())
        };
        let file_str = if file.is_empty() {
            "<unknown>".to_owned()
        } else {
            file.to_owned()
        };
        (dir_opt, file_str)
    } else {
        (None, clean)
    }
}

fn sanitize_cstr(raw: &str) -> Vec<u8> {
    raw.bytes().filter(|&b| b != 0).collect()
}

/// Emits DWARF v4 debug sections (`.debug_info`, `.debug_abbrev`, `.debug_line`, `.debug_str`,
/// `.debug_ranges` — or `__debug_*` in `__DWARF` on Mach-O) into `product.object`.
pub(crate) fn emit_dwarf(
    product: &mut ObjectProduct,
    compiled_funcs: &[CompiledFuncDebug],
    source_files: &[String],
    triple: &Triple,
) -> Result<(), String> {
    let format = product.object.format();
    let endian = match triple.endianness().unwrap_or(TripleEndianness::Little) {
        TripleEndianness::Little => gimli::RunTimeEndian::Little,
        TripleEndianness::Big => gimli::RunTimeEndian::Big,
    };
    let address_size = triple.pointer_width().map(|w| w.bytes()).unwrap_or(8);
    let encoding = gimli::Encoding {
        format: gimli::Format::Dwarf32,
        version: 4,
        address_size,
    };

    let primary_raw = source_files
        .first()
        .map(String::as_str)
        .filter(|s| !s.is_empty())
        .unwrap_or("<mink>");
    let (prim_dir_opt, prim_file) = split_dir_file(primary_raw);

    let mut dwarf = DwarfUnit::new(encoding);
    let working_dir = LineString::new(b".", encoding, &mut dwarf.line_strings);
    let source_dir =
        prim_dir_opt.map(|d| LineString::new(d.as_bytes(), encoding, &mut dwarf.line_strings));
    let source_file = LineString::new(prim_file.as_bytes(), encoding, &mut dwarf.line_strings);
    dwarf.unit.line_program = LineProgram::new(
        encoding,
        gimli::LineEncoding::default(),
        working_dir,
        source_dir,
        source_file,
        None,
    );

    let mut dir_cache: HashMap<String, gimli::write::DirectoryId> = HashMap::new();
    let mut file_ids: Vec<gimli::write::FileId> = Vec::with_capacity(source_files.len());
    for raw_path in source_files {
        let (dir_opt, fname) = split_dir_file(raw_path);
        let dir_id = match dir_opt {
            Some(d) => *dir_cache.entry(d.clone()).or_insert_with(|| {
                let ls = LineString::new(d.as_bytes(), encoding, &mut dwarf.line_strings);
                dwarf.unit.line_program.add_directory(ls)
            }),
            None => dwarf.unit.line_program.default_directory(),
        };
        let fname_ls = LineString::new(fname.as_bytes(), encoding, &mut dwarf.line_strings);
        let fid = dwarf.unit.line_program.add_file(fname_ls, dir_id, None);
        file_ids.push(fid);
    }

    // Root DW_TAG_compile_unit attributes.
    let root_id = dwarf.unit.root();
    {
        let producer = dwarf.strings.add(b"mink".as_slice());
        let cu_name = dwarf.strings.add(sanitize_cstr(primary_raw));
        let comp_dir = dwarf.strings.add(b".".as_slice());
        let root = dwarf.unit.get_mut(root_id);
        root.set(gimli::DW_AT_producer, AttributeValue::StringRef(producer));
        root.set(
            gimli::DW_AT_language,
            AttributeValue::Language(gimli::DW_LANG_Go),
        );
        root.set(gimli::DW_AT_name, AttributeValue::StringRef(cu_name));
        root.set(gimli::DW_AT_comp_dir, AttributeValue::StringRef(comp_dir));
    }

    let mut func_symbols: Vec<SymbolId> = Vec::with_capacity(compiled_funcs.len());
    let mut cu_ranges: Vec<Range> = Vec::with_capacity(compiled_funcs.len());

    for func in compiled_funcs {
        let sym_id = product.function_symbol(func.clif_func_id);
        let sym_idx = func_symbols.len();
        func_symbols.push(sym_id);
        let low_pc = Address::Symbol {
            symbol: sym_idx,
            addend: 0,
        };

        let sub_id = dwarf.unit.add(root_id, gimli::DW_TAG_subprogram);
        let name_ref = dwarf.strings.add(sanitize_cstr(&func.human_name));
        let link_ref = dwarf.strings.add(sanitize_cstr(&func.linkage_name));
        let decl_fid = func
            .decl_file_idx
            .and_then(|idx| file_ids.get(idx as usize).copied());

        {
            let sub = dwarf.unit.get_mut(sub_id);
            sub.set(gimli::DW_AT_name, AttributeValue::StringRef(name_ref));
            sub.set(
                gimli::DW_AT_linkage_name,
                AttributeValue::StringRef(link_ref),
            );
            sub.set(gimli::DW_AT_low_pc, AttributeValue::Address(low_pc));
            sub.set(
                gimli::DW_AT_high_pc,
                AttributeValue::Udata(u64::from(func.code_len)),
            );
            if let Some(g_fid) = decl_fid {
                sub.set(
                    gimli::DW_AT_decl_file,
                    AttributeValue::FileIndex(Some(g_fid)),
                );
            }
            if func.decl_line > 0 {
                sub.set(
                    gimli::DW_AT_decl_line,
                    AttributeValue::Udata(u64::from(func.decl_line)),
                );
            }
            if func.is_exported {
                sub.set(gimli::DW_AT_external, AttributeValue::FlagPresent);
            }
        }

        if func.code_len > 0 {
            cu_ranges.push(Range::StartLength {
                begin: low_pc,
                length: u64::from(func.code_len),
            });

            // Collect valid line rows; fall back to decl location so empty-body functions
            // (e.g. `fn main() {}`) still emit a valid non-end-sequence `.debug_line` row.
            let mut rows: Vec<(u64, u32, u32, u32)> = Vec::new();
            for loc in &func.locs {
                if loc.line > 0 && (loc.file_idx as usize) < file_ids.len() {
                    rows.push((u64::from(loc.start), loc.file_idx, loc.line, loc.col));
                }
            }
            if rows.is_empty()
                && let Some(fidx) = func.decl_file_idx
                && func.decl_line > 0
                && (fidx as usize) < file_ids.len()
            {
                rows.push((0, fidx, func.decl_line, func.decl_col));
            }

            if !rows.is_empty() {
                dwarf.unit.line_program.begin_sequence(Some(low_pc));
                let mut last_offset = 0u64;
                let mut last_loc: Option<(u32, u32, u32)> = None;
                for (offset, file_idx, line, col) in rows {
                    if offset < last_offset {
                        continue;
                    }
                    if last_loc.is_some() && offset == last_offset {
                        continue;
                    }
                    if last_loc == Some((file_idx, line, col)) {
                        continue;
                    }
                    let row = dwarf.unit.line_program.row();
                    row.address_offset = offset;
                    row.file = file_ids[file_idx as usize];
                    row.line = u64::from(line);
                    row.column = u64::from(col);
                    row.is_statement = true;
                    dwarf.unit.line_program.generate_row();
                    last_offset = offset;
                    last_loc = Some((file_idx, line, col));
                }
                dwarf
                    .unit
                    .line_program
                    .end_sequence(u64::from(func.code_len).max(last_offset));
            }
        }
    }

    if !cu_ranges.is_empty() {
        let range_id = dwarf.unit.ranges.add(RangeList(cu_ranges));
        let root = dwarf.unit.get_mut(root_id);
        root.set(
            gimli::DW_AT_low_pc,
            AttributeValue::Address(Address::Constant(0)),
        );
        root.set(gimli::DW_AT_ranges, AttributeValue::RangeListRef(range_id));
    }

    let relocate_section_offsets = format != BinaryFormat::MachO;
    let mut sections = Sections::new(DwarfSectionWriter::new(endian, relocate_section_offsets));
    dwarf
        .write(&mut sections)
        .map_err(|e| format!("failed to write DWARF sections: {e}"))?;

    // Pass 1: add all non-empty DWARF sections into the object file.
    let segment = product.object.segment_name(StandardSegment::Debug).to_vec();
    let mut obj_section_ids: HashMap<gimli::SectionId, SectionId> = HashMap::new();
    sections
        .for_each(|id, sec| -> Result<(), ()> {
            if sec.writer.len() == 0 {
                return Ok(());
            }
            let sec_name = if format == BinaryFormat::MachO {
                format!("__{}", &id.name()[1..]).into_bytes()
            } else {
                id.name().as_bytes().to_vec()
            };
            let kind = if id.is_string() {
                SectionKind::DebugString
            } else {
                SectionKind::Debug
            };
            let obj_sec_id = product.object.add_section(segment.clone(), sec_name, kind);
            product
                .object
                .append_section_data(obj_sec_id, sec.writer.slice(), 1);
            obj_section_ids.insert(id, obj_sec_id);
            Ok(())
        })
        .ok();

    // Pass 2: attach all recorded relocations.
    let mut reloc_err: Option<String> = None;
    let _ = sections.for_each(|id, sec| -> Result<(), ()> {
        let Some(&obj_sec_id) = obj_section_ids.get(&id) else {
            return Ok(());
        };
        for reloc in &sec.relocations {
            let (symbol, kind) = match reloc.target {
                RelocationTarget::Symbol(idx) => (func_symbols[idx], RelocationKind::Absolute),
                RelocationTarget::Section(target_sec) => {
                    let Some(&target_obj_sec) = obj_section_ids.get(&target_sec) else {
                        continue;
                    };
                    let sym = product.object.section_symbol(target_obj_sec);
                    let kind = if format == BinaryFormat::Coff {
                        RelocationKind::SectionOffset
                    } else {
                        RelocationKind::Absolute
                    };
                    (sym, kind)
                }
            };
            if let Err(e) = product.object.add_relocation(
                obj_sec_id,
                ObjRelocation {
                    offset: reloc.offset as u64,
                    symbol,
                    addend: reloc.addend,
                    flags: RelocationFlags::Generic {
                        kind,
                        encoding: RelocationEncoding::Generic,
                        size: reloc.size * 8,
                    },
                },
            ) {
                reloc_err = Some(format!(
                    "failed to add DWARF relocation in {}: {e}",
                    id.name()
                ));
                return Err(());
            }
        }
        Ok(())
    });

    if let Some(err) = reloc_err {
        return Err(err);
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// AOT Static `MinkDebugTable` Emission (`.rodata` + `.data.rel.ro`)
// ---------------------------------------------------------------------------

fn write_u32_endian(buf: &mut [u8], val: u32, endian: ClifEndianness) {
    let bytes = match endian {
        ClifEndianness::Little => val.to_le_bytes(),
        ClifEndianness::Big => val.to_be_bytes(),
    };
    buf.copy_from_slice(&bytes);
}

fn write_u64_endian(buf: &mut [u8], val: u64, endian: ClifEndianness) {
    let bytes = match endian {
        ClifEndianness::Little => val.to_le_bytes(),
        ClifEndianness::Big => val.to_be_bytes(),
    };
    buf.copy_from_slice(&bytes);
}

fn declare_define_ro_data(
    module: &mut ObjectModule,
    name: &str,
    linkage: Linkage,
    align: u64,
    desc: &mut DataDescription,
    diagnostics: &mut DiagnosticBag,
) -> Option<DataId> {
    desc.set_align(align);
    let data_id = match module.declare_data(name, linkage, false, false) {
        Ok(id) => id,
        Err(err) => {
            diagnostics.push(
                Diagnostic::error(format!("failed to declare debug table `{name}`: {err}"))
                    .with_code("E0305"),
            );
            return None;
        }
    };
    if let Err(err) = module.define_data(data_id, desc) {
        diagnostics.push(
            Diagnostic::error(format!("failed to define debug table `{name}`: {err}"))
                .with_code("E0305"),
        );
        return None;
    }
    Some(data_id)
}

/// Emits static read-only `MinkDebugTable` data objects into `module` and returns the [`DataId`]
/// of the top-level 32-byte `__mink_debug_table` symbol for `mink_rt_register_debug_table`.
pub(crate) fn emit_aot_debug_table(
    module: &mut ObjectModule,
    source_files: &[String],
    compiled_funcs: &[CompiledFuncDebug],
    diagnostics: &mut DiagnosticBag,
) -> Option<DataId> {
    emit_aot_debug_table_with_symbol(
        module,
        "__mink_debug_table",
        Linkage::Local,
        source_files,
        compiled_funcs,
        diagnostics,
    )
}

/// Emits static read-only `MinkDebugTable` data objects into `module` using custom `table_sym` and
/// `table_linkage` for the top-level 32-byte table (while inner backing arrays stay `Linkage::Local`).
pub(crate) fn emit_aot_debug_table_with_symbol(
    module: &mut ObjectModule,
    table_sym: &str,
    table_linkage: Linkage,
    source_files: &[String],
    compiled_funcs: &[CompiledFuncDebug],
    diagnostics: &mut DiagnosticBag,
) -> Option<DataId> {
    let endian = module.isa().endianness();

    // 1. Flat UTF-8 string table: all source file names followed by all function human names.
    let mut strtab: Vec<u8> = Vec::new();
    let mut file_slices: Vec<(i64, usize)> = Vec::with_capacity(source_files.len());
    for path in source_files {
        let off = strtab.len() as i64;
        strtab.extend_from_slice(path.as_bytes());
        file_slices.push((off, path.len()));
    }
    let mut func_name_slices: Vec<(i64, usize)> = Vec::with_capacity(compiled_funcs.len());
    for f in compiled_funcs {
        let off = strtab.len() as i64;
        strtab.extend_from_slice(f.human_name.as_bytes());
        func_name_slices.push((off, f.human_name.len()));
    }
    if strtab.is_empty() {
        strtab.push(0);
    }
    let mut strtab_desc = DataDescription::new();
    strtab_desc.define(strtab.into_boxed_slice());
    let strtab_id = declare_define_ro_data(
        module,
        "__mink_debug_strtab",
        Linkage::Local,
        1,
        &mut strtab_desc,
        diagnostics,
    )?;

    // 2. Flat array of 20-byte `MinkDebugLineEntry` records.
    let total_entries: usize = compiled_funcs.iter().map(|f| f.locs.len()).sum();
    let mut entries_bytes = vec![0u8; (total_entries * DEBUG_LINE_ENTRY_SIZE).max(4)];
    let mut func_entry_slices: Vec<(i64, usize)> = Vec::with_capacity(compiled_funcs.len());
    let mut byte_cursor = 0usize;
    for f in compiled_funcs {
        let start_byte = byte_cursor as i64;
        for loc in &f.locs {
            write_u32_endian(
                &mut entries_bytes[byte_cursor + DEBUG_LINE_ENTRY_OFF_CODE_START
                    ..byte_cursor + DEBUG_LINE_ENTRY_OFF_CODE_START + 4],
                loc.start,
                endian,
            );
            write_u32_endian(
                &mut entries_bytes[byte_cursor + DEBUG_LINE_ENTRY_OFF_CODE_END
                    ..byte_cursor + DEBUG_LINE_ENTRY_OFF_CODE_END + 4],
                loc.end,
                endian,
            );
            write_u32_endian(
                &mut entries_bytes[byte_cursor + DEBUG_LINE_ENTRY_OFF_FILE_IDX
                    ..byte_cursor + DEBUG_LINE_ENTRY_OFF_FILE_IDX + 4],
                loc.file_idx,
                endian,
            );
            write_u32_endian(
                &mut entries_bytes[byte_cursor + DEBUG_LINE_ENTRY_OFF_LINE
                    ..byte_cursor + DEBUG_LINE_ENTRY_OFF_LINE + 4],
                loc.line,
                endian,
            );
            write_u32_endian(
                &mut entries_bytes[byte_cursor + DEBUG_LINE_ENTRY_OFF_COL
                    ..byte_cursor + DEBUG_LINE_ENTRY_OFF_COL + 4],
                loc.col,
                endian,
            );
            byte_cursor += DEBUG_LINE_ENTRY_SIZE;
        }
        func_entry_slices.push((start_byte, f.locs.len()));
    }
    let mut entries_desc = DataDescription::new();
    entries_desc.define(entries_bytes.into_boxed_slice());
    let entries_id = declare_define_ro_data(
        module,
        "__mink_debug_entries",
        Linkage::Local,
        4,
        &mut entries_desc,
        diagnostics,
    )?;

    // 3. Array of 16-byte `MinkDebugFile` entries (`.data.rel.ro`).
    let mut files_bytes = vec![0u8; (file_slices.len() * DEBUG_FILE_SIZE).max(8)];
    for (i, &(_, len)) in file_slices.iter().enumerate() {
        let base = i * DEBUG_FILE_SIZE;
        write_u64_endian(
            &mut files_bytes[base + DEBUG_FILE_OFF_PATH_LEN..base + DEBUG_FILE_OFF_PATH_LEN + 8],
            len as u64,
            endian,
        );
    }
    let mut files_desc = DataDescription::new();
    files_desc.define(files_bytes.into_boxed_slice());
    let strtab_gv_in_files = module.declare_data_in_data(strtab_id, &mut files_desc);
    for (i, &(str_off, len)) in file_slices.iter().enumerate() {
        if len > 0 {
            let off = (i * DEBUG_FILE_SIZE) as u32 + DEBUG_FILE_OFF_PATH_PTR;
            files_desc.write_data_addr(off, strtab_gv_in_files, str_off);
        }
    }
    let files_id = declare_define_ro_data(
        module,
        "__mink_debug_files",
        Linkage::Local,
        8,
        &mut files_desc,
        diagnostics,
    )?;

    // 4. Array of 56-byte `MinkDebugFunc` entries (`.data.rel.ro`).
    let mut funcs_bytes = vec![0u8; (compiled_funcs.len() * DEBUG_FUNC_SIZE).max(8)];
    for (i, f) in compiled_funcs.iter().enumerate() {
        let base = i * DEBUG_FUNC_SIZE;
        write_u32_endian(
            &mut funcs_bytes[base + DEBUG_FUNC_OFF_FUNC_LEN..base + DEBUG_FUNC_OFF_FUNC_LEN + 4],
            f.code_len,
            endian,
        );
        write_u32_endian(
            &mut funcs_bytes
                [base + DEBUG_FUNC_OFF_DECL_FILE_IDX..base + DEBUG_FUNC_OFF_DECL_FILE_IDX + 4],
            f.decl_file_idx.unwrap_or(DEBUG_FILE_UNKNOWN),
            endian,
        );
        write_u32_endian(
            &mut funcs_bytes[base + DEBUG_FUNC_OFF_DECL_LINE..base + DEBUG_FUNC_OFF_DECL_LINE + 4],
            f.decl_line,
            endian,
        );
        write_u32_endian(
            &mut funcs_bytes[base + DEBUG_FUNC_OFF_DECL_COL..base + DEBUG_FUNC_OFF_DECL_COL + 4],
            f.decl_col,
            endian,
        );
        write_u64_endian(
            &mut funcs_bytes[base + DEBUG_FUNC_OFF_NAME_LEN..base + DEBUG_FUNC_OFF_NAME_LEN + 8],
            func_name_slices[i].1 as u64,
            endian,
        );
        write_u64_endian(
            &mut funcs_bytes
                [base + DEBUG_FUNC_OFF_ENTRIES_LEN..base + DEBUG_FUNC_OFF_ENTRIES_LEN + 8],
            func_entry_slices[i].1 as u64,
            endian,
        );
    }
    let mut funcs_desc = DataDescription::new();
    funcs_desc.define(funcs_bytes.into_boxed_slice());
    let strtab_gv_in_funcs = module.declare_data_in_data(strtab_id, &mut funcs_desc);
    let entries_gv_in_funcs = module.declare_data_in_data(entries_id, &mut funcs_desc);
    for (i, f) in compiled_funcs.iter().enumerate() {
        let base = (i * DEBUG_FUNC_SIZE) as u32;
        let func_ref = module.declare_func_in_data(f.clif_func_id, &mut funcs_desc);
        funcs_desc.write_function_addr(base + DEBUG_FUNC_OFF_FUNC_START, func_ref);

        let (name_off, name_len) = func_name_slices[i];
        if name_len > 0 {
            funcs_desc.write_data_addr(
                base + DEBUG_FUNC_OFF_NAME_PTR,
                strtab_gv_in_funcs,
                name_off,
            );
        }
        let (entries_off, entries_len) = func_entry_slices[i];
        if entries_len > 0 {
            funcs_desc.write_data_addr(
                base + DEBUG_FUNC_OFF_ENTRIES_PTR,
                entries_gv_in_funcs,
                entries_off,
            );
        }
    }
    let funcs_id = declare_define_ro_data(
        module,
        "__mink_debug_funcs",
        Linkage::Local,
        8,
        &mut funcs_desc,
        diagnostics,
    )?;

    // 5. Top-level 32-byte `MinkDebugTable` (`.data.rel.ro`).
    let mut table_bytes = vec![0u8; DEBUG_TABLE_SIZE];
    write_u64_endian(
        &mut table_bytes[DEBUG_TABLE_OFF_FILES_LEN..DEBUG_TABLE_OFF_FILES_LEN + 8],
        file_slices.len() as u64,
        endian,
    );
    write_u64_endian(
        &mut table_bytes[DEBUG_TABLE_OFF_FUNCS_LEN..DEBUG_TABLE_OFF_FUNCS_LEN + 8],
        compiled_funcs.len() as u64,
        endian,
    );
    let mut table_desc = DataDescription::new();
    table_desc.define(table_bytes.into_boxed_slice());
    if !file_slices.is_empty() {
        let files_gv = module.declare_data_in_data(files_id, &mut table_desc);
        table_desc.write_data_addr(DEBUG_TABLE_OFF_FILES_PTR, files_gv, 0);
    }
    if !compiled_funcs.is_empty() {
        let funcs_gv = module.declare_data_in_data(funcs_id, &mut table_desc);
        table_desc.write_data_addr(DEBUG_TABLE_OFF_FUNCS_PTR, funcs_gv, 0);
    }
    declare_define_ro_data(
        module,
        table_sym,
        table_linkage,
        8,
        &mut table_desc,
        diagnostics,
    )
}

// ---------------------------------------------------------------------------
// Move-Safe Heap-Pinned JIT `OwnedJitDebugTable`
// ---------------------------------------------------------------------------

/// Heap-pinned backing storage for a JIT-registered [`MinkDebugTable`].
///
/// Uses [`Arc`] (shared heap provenance, rather than `Box`/`Unique`) so every raw pointer inside
/// `table`, `_files`, and `_funcs` — as well as the pointer returned by [`Self::as_ptr`] — stays
/// valid across by-value moves of `OwnedJitDebugTable` / `JitProgram` under strict Stacked Borrows
/// / Miri aliasing rules with zero manual `Drop` boilerplate.
pub(crate) struct OwnedJitDebugTable {
    table: Arc<MinkDebugTable>,
    _funcs: Arc<[MinkDebugFunc]>,
    _files: Arc<[MinkDebugFile]>,
    _entries: Arc<[MinkDebugLineEntry]>,
    _strtab: Arc<[u8]>,
}

// SAFETY: All inner raw pointers reference immutable `Arc`-owned allocations held by this struct
// or finalized executable code pages of the owning `JITModule`.
unsafe impl Send for OwnedJitDebugTable {}
unsafe impl Sync for OwnedJitDebugTable {}

impl OwnedJitDebugTable {
    pub(crate) fn build(
        source_files: &[String],
        compiled_funcs: &[CompiledFuncDebug],
        resolve_fn_ptr: impl Fn(ClifFuncId) -> *const u8,
    ) -> Self {
        // 1. Freeze flat string table in an `Arc<[u8]>` before deriving any raw pointers.
        let mut strtab_vec = Vec::new();
        let mut file_slices = Vec::with_capacity(source_files.len());
        for path in source_files {
            let off = strtab_vec.len();
            strtab_vec.extend_from_slice(path.as_bytes());
            file_slices.push((off, path.len()));
        }
        let mut func_name_slices = Vec::with_capacity(compiled_funcs.len());
        for f in compiled_funcs {
            let off = strtab_vec.len();
            strtab_vec.extend_from_slice(f.human_name.as_bytes());
            func_name_slices.push((off, f.human_name.len()));
        }
        let strtab: Arc<[u8]> = Arc::from(strtab_vec);
        let strtab_base = Arc::as_ptr(&strtab).cast::<u8>();

        // 2. Freeze flat line entries in an `Arc<[MinkDebugLineEntry]>` before deriving pointers.
        let total_entries: usize = compiled_funcs.iter().map(|f| f.locs.len()).sum();
        let mut entries_vec = Vec::with_capacity(total_entries);
        let mut func_entry_slices = Vec::with_capacity(compiled_funcs.len());
        for f in compiled_funcs {
            let start_idx = entries_vec.len();
            for loc in &f.locs {
                entries_vec.push(MinkDebugLineEntry {
                    code_start: loc.start,
                    code_end: loc.end,
                    file_idx: loc.file_idx,
                    line: loc.line,
                    col: loc.col,
                });
            }
            func_entry_slices.push((start_idx, f.locs.len()));
        }
        let entries: Arc<[MinkDebugLineEntry]> = Arc::from(entries_vec);
        let entries_base = Arc::as_ptr(&entries).cast::<MinkDebugLineEntry>();

        // 3. Freeze `MinkDebugFile` array.
        let mut files_vec = Vec::with_capacity(file_slices.len());
        for (off, len) in file_slices {
            let path_ptr = if len == 0 {
                ptr::null()
            } else {
                // SAFETY: `off + len <= strtab.len()`.
                unsafe { strtab_base.add(off) }
            };
            files_vec.push(MinkDebugFile {
                path_ptr,
                path_len: len,
            });
        }
        let files: Arc<[MinkDebugFile]> = Arc::from(files_vec);

        // 4. Freeze `MinkDebugFunc` array.
        let mut funcs_vec = Vec::with_capacity(compiled_funcs.len());
        for (i, f) in compiled_funcs.iter().enumerate() {
            let (name_off, name_len) = func_name_slices[i];
            let name_ptr = if name_len == 0 {
                ptr::null()
            } else {
                // SAFETY: `name_off + name_len <= strtab.len()`.
                unsafe { strtab_base.add(name_off) }
            };
            let (entry_start, entry_len) = func_entry_slices[i];
            let entries_ptr = if entry_len == 0 {
                ptr::null()
            } else {
                // SAFETY: `entry_start + entry_len <= entries.len()`.
                unsafe { entries_base.add(entry_start) }
            };
            funcs_vec.push(MinkDebugFunc {
                func_start: resolve_fn_ptr(f.clif_func_id),
                func_len: f.code_len,
                decl_file_idx: f.decl_file_idx.unwrap_or(DEBUG_FILE_UNKNOWN),
                decl_line: f.decl_line,
                decl_col: f.decl_col,
                name_ptr,
                name_len,
                entries_ptr,
                entries_len: entry_len,
            });
        }
        let funcs: Arc<[MinkDebugFunc]> = Arc::from(funcs_vec);

        // 5. Store the top-level `MinkDebugTable` in an `Arc` (not `Rc` or `Box`) so its address
        //    and shared Stacked-Borrows provenance stay pinned across by-value & cross-thread moves
        //    of `OwnedJitDebugTable` (which carries `unsafe impl Send + Sync`).
        #[allow(clippy::arc_with_non_send_sync)]
        let table = Arc::new(MinkDebugTable {
            files_ptr: if files.is_empty() {
                ptr::null()
            } else {
                Arc::as_ptr(&files).cast::<MinkDebugFile>()
            },
            files_len: files.len(),
            funcs_ptr: if funcs.is_empty() {
                ptr::null()
            } else {
                Arc::as_ptr(&funcs).cast::<MinkDebugFunc>()
            },
            funcs_len: funcs.len(),
        });

        Self {
            table,
            _funcs: funcs,
            _files: files,
            _entries: entries,
            _strtab: strtab,
        }
    }

    pub(crate) fn as_ptr(&self) -> *const MinkDebugTable {
        Arc::as_ptr(&self.table)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicU64, Ordering};

    use super::*;

    static NEXT_CODEGEN_DEBUG_OWNER: AtomicU64 = AtomicU64::new(0x7200_0000_0000_0001);

    #[test]
    fn aot_debug_table_layout_constants_match_mink_rt_abi() {
        assert_eq!(std::mem::size_of::<MinkDebugFile>(), DEBUG_FILE_SIZE);
        assert_eq!(std::mem::align_of::<MinkDebugFile>(), 8);
        assert_eq!(
            std::mem::offset_of!(MinkDebugFile, path_ptr),
            DEBUG_FILE_OFF_PATH_PTR as usize
        );
        assert_eq!(
            std::mem::offset_of!(MinkDebugFile, path_len),
            DEBUG_FILE_OFF_PATH_LEN
        );

        assert_eq!(
            std::mem::size_of::<MinkDebugLineEntry>(),
            DEBUG_LINE_ENTRY_SIZE
        );
        assert_eq!(std::mem::align_of::<MinkDebugLineEntry>(), 4);
        assert_eq!(
            std::mem::offset_of!(MinkDebugLineEntry, code_start),
            DEBUG_LINE_ENTRY_OFF_CODE_START
        );
        assert_eq!(
            std::mem::offset_of!(MinkDebugLineEntry, code_end),
            DEBUG_LINE_ENTRY_OFF_CODE_END
        );
        assert_eq!(
            std::mem::offset_of!(MinkDebugLineEntry, file_idx),
            DEBUG_LINE_ENTRY_OFF_FILE_IDX
        );
        assert_eq!(
            std::mem::offset_of!(MinkDebugLineEntry, line),
            DEBUG_LINE_ENTRY_OFF_LINE
        );
        assert_eq!(
            std::mem::offset_of!(MinkDebugLineEntry, col),
            DEBUG_LINE_ENTRY_OFF_COL
        );

        assert_eq!(std::mem::size_of::<MinkDebugFunc>(), DEBUG_FUNC_SIZE);
        assert_eq!(std::mem::align_of::<MinkDebugFunc>(), 8);
        assert_eq!(
            std::mem::offset_of!(MinkDebugFunc, func_start),
            DEBUG_FUNC_OFF_FUNC_START as usize
        );
        assert_eq!(
            std::mem::offset_of!(MinkDebugFunc, func_len),
            DEBUG_FUNC_OFF_FUNC_LEN
        );
        assert_eq!(
            std::mem::offset_of!(MinkDebugFunc, decl_file_idx),
            DEBUG_FUNC_OFF_DECL_FILE_IDX
        );
        assert_eq!(
            std::mem::offset_of!(MinkDebugFunc, decl_line),
            DEBUG_FUNC_OFF_DECL_LINE
        );
        assert_eq!(
            std::mem::offset_of!(MinkDebugFunc, decl_col),
            DEBUG_FUNC_OFF_DECL_COL
        );
        assert_eq!(
            std::mem::offset_of!(MinkDebugFunc, name_ptr),
            DEBUG_FUNC_OFF_NAME_PTR as usize
        );
        assert_eq!(
            std::mem::offset_of!(MinkDebugFunc, name_len),
            DEBUG_FUNC_OFF_NAME_LEN
        );
        assert_eq!(
            std::mem::offset_of!(MinkDebugFunc, entries_ptr),
            DEBUG_FUNC_OFF_ENTRIES_PTR as usize
        );
        assert_eq!(
            std::mem::offset_of!(MinkDebugFunc, entries_len),
            DEBUG_FUNC_OFF_ENTRIES_LEN
        );

        assert_eq!(std::mem::size_of::<MinkDebugTable>(), DEBUG_TABLE_SIZE);
        assert_eq!(std::mem::align_of::<MinkDebugTable>(), 8);
        assert_eq!(
            std::mem::offset_of!(MinkDebugTable, files_ptr),
            DEBUG_TABLE_OFF_FILES_PTR as usize
        );
        assert_eq!(
            std::mem::offset_of!(MinkDebugTable, files_len),
            DEBUG_TABLE_OFF_FILES_LEN
        );
        assert_eq!(
            std::mem::offset_of!(MinkDebugTable, funcs_ptr),
            DEBUG_TABLE_OFF_FUNCS_PTR as usize
        );
        assert_eq!(
            std::mem::offset_of!(MinkDebugTable, funcs_len),
            DEBUG_TABLE_OFF_FUNCS_LEN
        );
    }

    #[test]
    fn source_loc_table_dedup_and_dummy_span() {
        let mut sm = SourceMap::new();
        let fid = sm.add_file("app.mink", "package main\nfn main() {}\n");
        let mut table = SourceLocTable::new();

        assert!(table.intern_span(&sm, Span::DUMMY).is_default());
        let l1 = table.intern_span(&sm, Span::new(fid, 13, 15));
        let l2 = table.intern_span(&sm, Span::new(fid, 13, 20));
        let l3 = table.intern_span(&sm, Span::new(fid, 16, 20));
        assert!(!l1.is_default());
        assert_eq!(l1, l2);
        assert_ne!(l1, l3);
        assert_eq!(
            table.get(l1.bits()),
            Some(SourceLocEntry {
                file_idx: fid.0,
                line: 2,
                col: 1,
            })
        );
        assert_eq!(
            table.get(l3.bits()),
            Some(SourceLocEntry {
                file_idx: fid.0,
                line: 2,
                col: 4,
            })
        );
        assert_eq!(table.get(0), None);
    }

    #[test]
    fn owned_jit_debug_table_is_move_safe_and_unregisters_cleanly() {
        let owner = NEXT_CODEGEN_DEBUG_OWNER.fetch_add(1, Ordering::Relaxed);
        let code = [0u8; 48];
        let funcs = vec![CompiledFuncDebug {
            clif_func_id: ClifFuncId::from_u32(0),
            human_name: "Demo".to_owned(),
            linkage_name: "mink_fn_Demo".to_owned(),
            is_exported: true,
            code_len: code.len() as u32,
            decl_file_idx: Some(0),
            decl_line: 3,
            decl_col: 1,
            locs: vec![CompiledSrcLoc {
                start: 4,
                end: 20,
                file_idx: 0,
                line: 5,
                col: 9,
            }],
        }];
        let owned = OwnedJitDebugTable::build(&["demo.mink".to_owned()], &funcs, |_| code.as_ptr());
        let ptr_before_move = owned.as_ptr();
        unsafe { mink_rt::register_debug_table_owned(owner, ptr_before_move) };

        // Move `owned` to a new stack slot and verify its pinned table pointer never changes.
        let moved = owned;
        assert_eq!(moved.as_ptr(), ptr_before_move);
        assert_eq!(mink_rt::debug_table_count_for_owner(owner), 1);

        let frame = mink_rt::lookup_pc(code.as_ptr() as usize + 12).expect("resolved frame");
        assert_eq!(frame.func_name, "Demo");
        assert_eq!(frame.file, "demo.mink");
        assert_eq!(frame.line, 5);
        assert_eq!(frame.col, 9);

        mink_rt::unregister_debug_table(owner);
        assert_eq!(mink_rt::debug_table_count_for_owner(owner), 0);
        assert!(mink_rt::lookup_pc(code.as_ptr() as usize + 12).is_none());
        drop(moved);
    }

    #[test]
    fn split_dir_file_preserves_root_and_handles_edge_paths() {
        assert_eq!(
            split_dir_file("/abs.mink"),
            (Some("/".to_owned()), "abs.mink".to_owned())
        );
        assert_eq!(
            split_dir_file("/a/b/abs.mink"),
            (Some("/a/b".to_owned()), "abs.mink".to_owned())
        );
        assert_eq!(split_dir_file("main.mink"), (None, "main.mink".to_owned()));
        assert_eq!(
            split_dir_file("sub/helper.mink"),
            (Some("sub".to_owned()), "helper.mink".to_owned())
        );
        assert_eq!(split_dir_file("."), (None, ".".to_owned()));
        assert_eq!(
            split_dir_file("/"),
            (Some("/".to_owned()), "<unknown>".to_owned())
        );
        assert_eq!(split_dir_file(""), (None, "<unknown>".to_owned()));
        assert_eq!(
            split_dir_file("bad\0name.mink"),
            (None, "badname.mink".to_owned())
        );
        assert_eq!(split_dir_file("./rel.mink"), (None, "rel.mink".to_owned()));
        assert_eq!(
            split_dir_file("/bad\0name.mink"),
            (Some("/".to_owned()), "badname.mink".to_owned())
        );
    }
}
