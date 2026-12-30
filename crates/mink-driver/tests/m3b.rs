use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::PathBuf;
use std::str::FromStr;
use std::sync::atomic::{AtomicU64, Ordering};

use gimli::{
    AttributeValue, CieOrFde, DwarfSections, EhFrame, EndianSlice, RunTimeEndian, UnwindSection,
};
use mink_mir::{MirStmt, Terminator};
use mink_test_support::{compile_jit_from_packages, indoc::indoc};
use object::{
    BinaryFormat, Object, ObjectSection, ObjectSymbol, RelocationFlags, RelocationKind,
    RelocationTarget, SectionKind, SymbolKind,
};
use target_lexicon::Triple;

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

fn unique_temp_path(label: &str) -> PathBuf {
    let n = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!("mink_m3b_{}_{}_{}", std::process::id(), label, n))
}

fn compile_jit_named(filename: &str, source: &str) -> mink_codegen::JitProgram {
    let mut out = mink_driver::check_source(filename, source);
    assert!(
        !out.has_errors(),
        "unexpected compile errors in `{filename}`:\n{}",
        out.render_diagnostics_plain()
    );
    out.compile_jit().unwrap_or_else(|| {
        panic!(
            "JIT compilation failed:\n{}",
            out.render_diagnostics_plain()
        )
    })
}

fn normalize_obj_symbol(format: BinaryFormat, name: &str) -> &str {
    match format {
        BinaryFormat::MachO => name.strip_prefix('_').unwrap_or(name),
        _ => name,
    }
}

/// Extracts all normalized relocation target symbol names (in code-offset order) inside
/// defined function `fn_symbol` of a Mink AOT object file.
fn object_fn_reloc_symbols(obj_file: &object::File<'_>, fn_symbol: &str) -> Vec<String> {
    let fmt = obj_file.format();
    let sym = obj_file
        .symbols()
        .find(|s| {
            s.is_definition()
                && s.name()
                    .is_ok_and(|n| normalize_obj_symbol(fmt, n) == fn_symbol)
        })
        .unwrap_or_else(|| {
            let defined: Vec<String> = obj_file
                .symbols()
                .filter(|s| s.is_definition())
                .filter_map(|s| {
                    s.name()
                        .ok()
                        .map(|n| normalize_obj_symbol(fmt, n).to_owned())
                })
                .collect();
            panic!("AOT object must define symbol `{fn_symbol}`; defined symbols: {defined:?}");
        });
    let sec_idx = sym
        .section_index()
        .unwrap_or_else(|| panic!("symbol `{fn_symbol}` must reside in a section"));
    let sec = obj_file
        .section_by_index(sec_idx)
        .unwrap_or_else(|e| panic!("invalid section for `{fn_symbol}`: {e}"));

    let sym_start = sym.address() - sec.address();
    let sec_size = sec.size();
    let sym_end = if sym.size() > 0 {
        sym_start + sym.size()
    } else {
        obj_file
            .symbols()
            .filter(|other| {
                other.is_definition()
                    && other.section_index() == Some(sec_idx)
                    && !matches!(other.kind(), SymbolKind::Section | SymbolKind::Label)
                    && other.name().is_ok_and(|n| {
                        let norm = normalize_obj_symbol(fmt, n);
                        !norm.is_empty() && !norm.starts_with('.') && !norm.starts_with('L')
                    })
            })
            .filter_map(|other| other.address().checked_sub(sec.address()))
            .filter(|&off| off > sym_start)
            .min()
            .unwrap_or(sec_size)
    };
    assert!(
        sym_end > sym_start,
        "defined function `{fn_symbol}` has zero byte extent"
    );

    let mut hits: Vec<(u64, String)> = Vec::new();
    for (offset, reloc) in sec.relocations() {
        if offset < sym_start || offset >= sym_end {
            continue;
        }
        if let RelocationTarget::Symbol(target_idx) = reloc.target()
            && let Ok(target_sym) = obj_file.symbol_by_index(target_idx)
            && let Ok(raw) = target_sym.name()
        {
            hits.push((offset, normalize_obj_symbol(fmt, raw).to_owned()));
        }
    }
    hits.sort_by_key(|(off, _)| *off);
    hits.into_iter().map(|(_, name)| name).collect()
}

#[derive(Debug)]
struct SubprogramInfo {
    name: String,
    linkage_name: Option<String>,
    low_pc: u64,
    high_pc_len: u64,
    decl_file: Option<String>,
    decl_line: Option<u64>,
}

#[derive(Debug)]
struct DwarfInspection {
    producer: Option<String>,
    language: Option<gimli::DwLang>,
    cu_name: Option<String>,
    has_ranges: bool,
    subprograms: Vec<SubprogramInfo>,
    /// File name -> set of 1-based line numbers present in non-end-sequence `.debug_line` rows.
    lines_by_file: BTreeMap<String, BTreeSet<u64>>,
    /// Raw relocation count in `.debug_info` / `__debug_info` split into (symbol_relocs, section_relocs).
    debug_info_reloc_counts: (usize, usize),
    /// Whether any section-offset (`SECREL`) relocation was observed in `.debug_info`.
    saw_coff_secrel: bool,
    /// `.eh_frame` (cie_count, fde_count) when `.eh_frame` exists.
    eh_frame_counts: Option<(usize, usize)>,
}

fn find_dwarf_section<'a>(
    obj_file: &'a object::File<'a>,
    id: gimli::SectionId,
) -> Option<object::Section<'a, 'a>> {
    let dot_name = id.name();
    let macho_name = format!("__{}", &dot_name[1..]);
    obj_file.sections().find(|sec| {
        sec.name()
            .is_ok_and(|n| n == dot_name || n == macho_name.as_str())
    })
}

fn inspect_dwarf(bytes: &[u8]) -> DwarfInspection {
    let obj_file = object::File::parse(bytes).expect("valid object file");
    let format = obj_file.format();
    let endian = if obj_file.is_little_endian() {
        RunTimeEndian::Little
    } else {
        RunTimeEndian::Big
    };

    // Assign each defined non-section symbol a unique synthetic address spaced by 0x10000 so
    // symbol relocations in `.debug_info`, `.debug_line`, and `.debug_ranges` resolve cleanly.
    let mut sym_addrs: HashMap<object::SymbolIndex, u64> = HashMap::new();
    let mut next_addr: u64 = 0x1000_0000;
    for sym in obj_file.symbols() {
        if sym.is_definition() && !matches!(sym.kind(), SymbolKind::Section) {
            sym_addrs.insert(sym.index(), next_addr);
            next_addr += 0x1_0000;
        }
    }

    let mut debug_info_sym_relocs = 0usize;
    let mut debug_info_sec_relocs = 0usize;
    let mut saw_coff_secrel = false;

    let load_relocated_section = |id: gimli::SectionId| -> Result<Vec<u8>, gimli::Error> {
        let Some(sec) = find_dwarf_section(&obj_file, id) else {
            return Ok(Vec::new());
        };
        let mut data = sec
            .uncompressed_data()
            .expect("readable section")
            .into_owned();
        let is_info = id == gimli::SectionId::DebugInfo;

        for (offset, reloc) in sec.relocations() {
            let off = offset as usize;
            let size_bytes = (reloc.size() / 8) as usize;
            if size_bytes != 4 && size_bytes != 8 || off + size_bytes > data.len() {
                continue;
            }
            let existing = if reloc.has_implicit_addend() {
                if size_bytes == 8 {
                    let arr: [u8; 8] = data[off..off + 8].try_into().unwrap();
                    match endian {
                        RunTimeEndian::Little => u64::from_le_bytes(arr),
                        RunTimeEndian::Big => u64::from_be_bytes(arr),
                    }
                } else {
                    let arr: [u8; 4] = data[off..off + 4].try_into().unwrap();
                    u64::from(match endian {
                        RunTimeEndian::Little => u32::from_le_bytes(arr),
                        RunTimeEndian::Big => u32::from_be_bytes(arr),
                    })
                }
            } else {
                0
            };

            let target_base = match reloc.target() {
                RelocationTarget::Symbol(sym_idx) => {
                    let sym = obj_file
                        .symbol_by_index(sym_idx)
                        .expect("valid reloc symbol");
                    if matches!(sym.kind(), SymbolKind::Section) {
                        if is_info {
                            debug_info_sec_relocs += 1;
                            if matches!(
                                reloc.flags(),
                                RelocationFlags::Coff {
                                    typ: object::pe::IMAGE_REL_AMD64_SECREL
                                        | object::pe::IMAGE_REL_ARM64_SECREL
                                }
                            ) || reloc.kind() == RelocationKind::SectionOffset
                            {
                                saw_coff_secrel = true;
                            }
                        }
                        0u64
                    } else {
                        if is_info {
                            debug_info_sym_relocs += 1;
                        }
                        *sym_addrs.get(&sym_idx).unwrap_or(&0)
                    }
                }
                RelocationTarget::Section(_) => {
                    if is_info {
                        debug_info_sec_relocs += 1;
                        if reloc.kind() == RelocationKind::SectionOffset {
                            saw_coff_secrel = true;
                        }
                    }
                    0u64
                }
                _ => 0u64,
            };

            let relocated = target_base
                .wrapping_add(existing)
                .wrapping_add_signed(reloc.addend());
            if size_bytes == 8 {
                let encoded = match endian {
                    RunTimeEndian::Little => relocated.to_le_bytes(),
                    RunTimeEndian::Big => relocated.to_be_bytes(),
                };
                data[off..off + 8].copy_from_slice(&encoded);
            } else {
                let encoded = match endian {
                    RunTimeEndian::Little => (relocated as u32).to_le_bytes(),
                    RunTimeEndian::Big => (relocated as u32).to_be_bytes(),
                };
                data[off..off + 4].copy_from_slice(&encoded);
            }
        }
        Ok(data)
    };

    let dwarf_sections = DwarfSections::load(load_relocated_section).expect("load DWARF sections");
    let dwarf = dwarf_sections.borrow(|sec| EndianSlice::new(sec.as_slice(), endian));

    let mut producer = None;
    let mut language = None;
    let mut cu_name = None;
    let mut has_ranges = false;
    let mut subprograms = Vec::new();
    let mut lines_by_file: BTreeMap<String, BTreeSet<u64>> = BTreeMap::new();

    let mut units = dwarf.units();
    let header = units
        .next()
        .expect("parse unit header")
        .expect("expected at least one DW_TAG_compile_unit");
    let unit = dwarf.unit(header).expect("parse unit");

    let resolve_file = |file_index: u64,
                        lp_header: &gimli::LineProgramHeader<EndianSlice<'_, RunTimeEndian>>|
     -> Option<String> {
        let file = lp_header.file(file_index)?;
        let fname = dwarf
            .attr_string(&unit, file.path_name())
            .ok()?
            .to_string_lossy()
            .into_owned();
        if let Some(dir_attr) = file.directory(lp_header) {
            let dir = dwarf
                .attr_string(&unit, dir_attr)
                .ok()?
                .to_string_lossy()
                .into_owned();
            if dir == "/" {
                return Some(format!("/{fname}"));
            }
            if !dir.is_empty() && dir != "." {
                return Some(format!("{dir}/{fname}"));
            }
        }
        Some(fname)
    };

    if let Some(program) = unit.line_program.clone() {
        let lp_header = program.header().clone();
        let mut rows = program.rows();
        while let Some((_hdr, row)) = rows.next_row().expect("next line row") {
            if row.end_sequence() {
                continue;
            }
            let Some(line) = row.line() else { continue };
            let file_name = resolve_file(row.file_index(), &lp_header)
                .unwrap_or_else(|| "<unknown>".to_owned());
            lines_by_file
                .entry(file_name)
                .or_default()
                .insert(line.get());
        }
    }

    let lp_header_opt = unit.line_program.as_ref().map(|lp| lp.header().clone());

    let mut entries = unit.entries();
    while let Some(entry) = entries.next_dfs().expect("next DIE") {
        match entry.tag() {
            gimli::DW_TAG_compile_unit => {
                if let Some(attr) = entry.attr_value(gimli::DW_AT_producer) {
                    producer = Some(
                        dwarf
                            .attr_string(&unit, attr)
                            .expect("producer string")
                            .to_string_lossy()
                            .into_owned(),
                    );
                }
                if let Some(AttributeValue::Language(lang)) =
                    entry.attr_value(gimli::DW_AT_language)
                {
                    language = Some(lang);
                }
                if let Some(attr) = entry.attr_value(gimli::DW_AT_name) {
                    cu_name = Some(
                        dwarf
                            .attr_string(&unit, attr)
                            .expect("cu name string")
                            .to_string_lossy()
                            .into_owned(),
                    );
                }
                if entry.attr_value(gimli::DW_AT_ranges).is_some() {
                    has_ranges = true;
                }
            }
            gimli::DW_TAG_subprogram => {
                let name = entry
                    .attr_value(gimli::DW_AT_name)
                    .map(|a| {
                        dwarf
                            .attr_string(&unit, a)
                            .expect("subprogram name")
                            .to_string_lossy()
                            .into_owned()
                    })
                    .unwrap_or_default();
                let linkage_name = entry.attr_value(gimli::DW_AT_linkage_name).map(|a| {
                    dwarf
                        .attr_string(&unit, a)
                        .expect("linkage name")
                        .to_string_lossy()
                        .into_owned()
                });
                let low_pc = match entry.attr_value(gimli::DW_AT_low_pc) {
                    Some(AttributeValue::Addr(a)) => a,
                    _ => 0,
                };
                let high_pc_len = match entry.attr_value(gimli::DW_AT_high_pc) {
                    Some(AttributeValue::Udata(len)) => len,
                    Some(AttributeValue::Data4(len)) => u64::from(len),
                    Some(AttributeValue::Data8(len)) => len,
                    _ => 0,
                };
                let decl_file = match entry.attr_value(gimli::DW_AT_decl_file) {
                    Some(AttributeValue::FileIndex(idx)) => lp_header_opt
                        .as_ref()
                        .and_then(|hdr| resolve_file(idx, hdr)),
                    _ => None,
                };
                let decl_line = entry
                    .attr_value(gimli::DW_AT_decl_line)
                    .and_then(|v| v.udata_value());

                subprograms.push(SubprogramInfo {
                    name,
                    linkage_name,
                    low_pc,
                    high_pc_len,
                    decl_file,
                    decl_line,
                });
            }
            _ => {}
        }
    }

    let eh_frame_counts = obj_file
        .sections()
        .find(|s| {
            s.name()
                .is_ok_and(|n| n == ".eh_frame" || n == "__eh_frame")
        })
        .map(|sec| {
            let data = sec.uncompressed_data().expect("eh_frame bytes");
            let eh = EhFrame::new(data.as_ref(), endian);
            let bases = gimli::BaseAddresses::default()
                .set_eh_frame(0)
                .set_text(0x1000_0000);
            let mut entries = eh.entries(&bases);
            let mut cies = 0usize;
            let mut fdes = 0usize;
            while let Some(entry) = entries.next().expect("eh_frame entry") {
                match entry {
                    CieOrFde::Cie(_) => cies += 1,
                    CieOrFde::Fde(_) => fdes += 1,
                }
            }
            (cies, fdes)
        });

    let _ = format;
    DwarfInspection {
        producer,
        language,
        cu_name,
        has_ranges,
        subprograms,
        lines_by_file,
        debug_info_reloc_counts: (debug_info_sym_relocs, debug_info_sec_relocs),
        saw_coff_secrel,
        eh_frame_counts,
    }
}

// ===========================================================================
// 1. MIR SoA Span Invariants & Panic-Chain No-Inlining
// ===========================================================================

#[test]
fn mir_spans_invariants_and_no_inlining_through_panics() {
    let src = indoc! {r#"
        package main

        var gScalar int = 10
        var gStr string = "hello"

        type Box struct {
            val int
        }

        impl Box {
            fn Get(self) int {
                return self.val
            }
        }

        fn AddOne(x int) int {
            return x + 1
        }

        fn Inner(n int) {
            if n < 0 {
                panic("boom")
            }
        }

        fn Middle(n int) {
            Inner(n)
        }

        fn Outer(n int) {
            Middle(n)
        }

        var gCleanupHits int = 0

        fn cleanup() {
            gCleanupHits += 1
            if gCleanupHits < 0 {
                panic("never")
            }
        }

        fn Run(n int) int {
            defer cleanup()
            f := fn(a int) int { return a * 2 }
            b := Box{val: AddOne(n)}
            xs := []int{1, 2, 3}
            sum := 0
            for _, v := range xs {
                sum += v
            }
            a, c := sum, b.Get()
            a, c = c, a
            match a {
                x if x > 0 => { sum = f(x) + gScalar }
                _ => { sum = c }
            }
            if n < 0 {
                Outer(n)
            }
            return sum + len(gStr)
        }

        fn main() int {
            return Run(5)
        }
    "#};

    let out = mink_driver::check_source("spans_test.mink", src);
    assert!(
        !out.has_errors(),
        "unexpected errors:\n{}",
        out.render_diagnostics_plain()
    );
    let mir = out.mir.as_ref().expect("MIR present");
    mink_mir::assert_package_spans_valid(mir);

    // Every lowered function (including closures & `__mink_pkg_init`) carries a non-dummy span.
    for func in &mir.functions {
        assert!(
            !func.span.is_dummy(),
            "function `{}` has dummy span",
            func.name
        );
    }

    // `Inner`'s `Terminator::PanicRaise` must carry exact line 22 (`panic("boom")`).
    let inner = mir
        .functions
        .iter()
        .find(|f| f.name == "Inner")
        .expect("Inner function");
    let panic_bb = inner
        .blocks
        .iter()
        .find(|bb| matches!(bb.term, Terminator::PanicRaise { .. }))
        .expect("Inner must contain PanicRaise");
    let (_, _, panic_line, _) = out
        .sources
        .resolve_span(panic_bb.term_span)
        .expect("resolved panic span");
    assert_eq!(panic_line, 22, "expected PanicRaise on line 22");

    // `Outer -> Middle -> Inner -> panic(...)` must NOT inline away `Middle` or `Outer`!
    let outer = mir
        .functions
        .iter()
        .find(|f| f.name == "Outer")
        .expect("Outer function");
    let middle = mir
        .functions
        .iter()
        .find(|f| f.name == "Middle")
        .expect("Middle function");
    let run_fn = mir
        .functions
        .iter()
        .find(|f| f.name == "Run")
        .expect("Run function");

    let has_direct_call = |caller: &mink_mir::MirFunction, target_id| {
        caller
            .blocks
            .iter()
            .any(|bb| matches!(bb.term, Terminator::Call { callee, .. } if callee == target_id))
    };
    assert!(
        has_direct_call(run_fn, outer.id),
        "Run must retain direct call to Outer"
    );
    assert!(
        has_direct_call(outer, middle.id),
        "Outer must retain direct call to Middle"
    );
    assert!(
        has_direct_call(middle, inner.id),
        "Middle must retain direct call to Inner"
    );

    // `Run`'s deferred call to `cleanup` must carry line 44 (`defer cleanup()`).
    let cleanup = mir
        .functions
        .iter()
        .find(|f| f.name == "cleanup")
        .expect("cleanup function");
    let defer_call_bb = run_fn
        .blocks
        .iter()
        .find(|bb| matches!(bb.term, Terminator::Call { callee, .. } if callee == cleanup.id))
        .expect("Run must contain deferred call to cleanup");
    let (_, _, defer_line, _) = out
        .sources
        .resolve_span(defer_call_bb.term_span)
        .expect("resolved defer span");
    assert_eq!(defer_line, 44, "expected deferred call on line 44");

    // Meanwhile, small non-panicking `AddOne` IS inlined into `Run`, and its inlined
    // statements are attributed to the caller's call-site line 46 (`b := Box{val: AddOne(n)}`)!
    let add_one = mir
        .functions
        .iter()
        .find(|f| f.name == "AddOne")
        .expect("AddOne function");
    assert!(
        !has_direct_call(run_fn, add_one.id),
        "small pure helper AddOne should be inlined into Run"
    );
    let inlined_add_span = run_fn
        .blocks
        .iter()
        .flat_map(|bb| bb.stmts.iter().zip(bb.stmt_spans.iter()))
        .find_map(|(stmt, &span)| match stmt {
            MirStmt::Assign { dst, .. }
                if matches!(dst.base, mink_mir::PlaceBase::Local(lid) if run_fn.locals[lid.index()].name.starts_with("inl_AddOne_")) =>
            {
                Some(span)
            }
            _ => None,
        })
        .expect("expected inlined AddOne local assignment in Run");
    let (_, _, inl_line, _) = out
        .sources
        .resolve_span(inlined_add_span)
        .expect("resolved inlined span");
    assert_eq!(
        inl_line, 46,
        "inlined AddOne statements should map to caller call-site line 46"
    );
}

// ===========================================================================
// 2. DWARF v4 & `.eh_frame` Inspection (ELF, Windows COFF, macOS Mach-O)
// ===========================================================================

const MULTI_FILE_DWARF_MAIN: &str = indoc! {r#"
    package main

    import "sub"

    var gInit int = sub.Helper(20)

    fn Noop() {}

    fn Outer(x int) int {
        Noop()
        y := sub.Helper(x)
        return y + gInit
    }

    fn main() int {
        return Outer(2)
    }
"#};

const MULTI_FILE_DWARF_SUB: &str = indoc! {r#"
    package sub

    fn Helper(v int) int {
        doubled := v * 2
        return doubled + 1
    }
"#};

#[test]
fn aot_default_dwarf_v4_elf_and_eh_frame_multi_file() {
    let mut out = mink_driver::check_packages(&[
        ("main.mink", MULTI_FILE_DWARF_MAIN),
        ("sub/helper.mink", MULTI_FILE_DWARF_SUB),
    ]);
    assert!(
        !out.has_errors(),
        "unexpected errors:\n{}",
        out.render_diagnostics_plain()
    );
    let bytes = out.compile_to_object().expect("default AOT object bytes");
    let obj_file = object::File::parse(bytes.as_slice()).expect("valid ELF object");
    assert_eq!(obj_file.format(), BinaryFormat::Elf);

    // All 5 DWARF v4 sections + `.eh_frame` must be emitted by default.
    for sec_name in [
        ".debug_info",
        ".debug_abbrev",
        ".debug_line",
        ".debug_str",
        ".debug_ranges",
        ".eh_frame",
    ] {
        let sec = obj_file
            .section_by_name(sec_name)
            .unwrap_or_else(|| panic!("expected section `{sec_name}` in default AOT .o"));
        assert!(sec.size() > 0, "section `{sec_name}` must be non-empty");
    }

    let info = inspect_dwarf(&bytes);
    assert_eq!(info.producer.as_deref(), Some("mink"));
    assert_eq!(info.language, Some(gimli::DW_LANG_Go));
    assert_eq!(info.cu_name.as_deref(), Some("main.mink"));
    assert!(info.has_ranges, "CU must emit DW_AT_ranges");

    let (cies, fdes) = info.eh_frame_counts.expect(".eh_frame parsed");
    assert!(cies >= 1, "expected >= 1 CIE in .eh_frame, got {cies}");
    assert!(
        fdes >= 5,
        "expected >= 5 FDEs (Noop, Outer, main, Helper, __mink_pkg_init, C main), got {fdes}"
    );

    let find_sub = |needle: &str| -> &SubprogramInfo {
        info.subprograms
            .iter()
            .find(|s| s.name == needle || s.name.ends_with(&format!("__{needle}")))
            .unwrap_or_else(|| {
                panic!(
                    "expected DW_TAG_subprogram `{needle}`, got: {:?}",
                    info.subprograms
                )
            })
    };

    let noop = find_sub("Noop");
    assert_eq!(noop.decl_file.as_deref(), Some("main.mink"));
    assert_eq!(noop.decl_line, Some(7));
    assert!(noop.high_pc_len > 0);
    assert_ne!(noop.low_pc, 0);

    let outer = find_sub("Outer");
    assert_eq!(outer.decl_file.as_deref(), Some("main.mink"));
    assert_eq!(outer.decl_line, Some(9));
    assert_eq!(outer.linkage_name.as_deref(), Some("mink_fn_Outer"));
    assert!(outer.high_pc_len > 0);

    let main_sp = find_sub("main");
    assert_eq!(main_sp.decl_file.as_deref(), Some("main.mink"));
    assert_eq!(main_sp.decl_line, Some(15));
    assert_eq!(main_sp.linkage_name.as_deref(), Some("mink_fn_main"));
    assert!(main_sp.high_pc_len > 0);

    let helper = find_sub("Helper");
    assert_eq!(helper.decl_file.as_deref(), Some("sub/helper.mink"));
    assert_eq!(helper.decl_line, Some(3));
    assert!(helper.high_pc_len > 0);

    let pkg_init = find_sub("__mink_pkg_init");
    assert_eq!(pkg_init.linkage_name.as_deref(), Some("mink_pkg_init"));
    assert!(pkg_init.high_pc_len > 0);

    // Line matrix must contain exact 1-based lines across BOTH source files (including `Noop`!).
    let main_lines = info
        .lines_by_file
        .get("main.mink")
        .unwrap_or_else(|| panic!("missing main.mink lines: {:?}", info.lines_by_file));
    assert!(
        main_lines.contains(&7),
        "empty-body Noop line 7 missing: {main_lines:?}"
    );
    assert!(
        main_lines.contains(&11),
        "Outer call line 11 missing: {main_lines:?}"
    );
    assert!(
        main_lines.contains(&16),
        "main call line 16 missing: {main_lines:?}"
    );

    let sub_lines = info
        .lines_by_file
        .get("sub/helper.mink")
        .unwrap_or_else(|| panic!("missing sub/helper.mink lines: {:?}", info.lines_by_file));
    assert!(
        sub_lines.contains(&4) || sub_lines.contains(&5),
        "sub/helper.mink body lines missing: {sub_lines:?}"
    );
}

#[test]
fn aot_cross_format_dwarf_coff_macho_and_debug_info_off() {
    // 1. Windows COFF (`x86_64-pc-windows-msvc`): SECREL section relocs + full gimli parse.
    {
        let mut out = mink_driver::check_packages(&[
            ("main.mink", MULTI_FILE_DWARF_MAIN),
            ("sub/helper.mink", MULTI_FILE_DWARF_SUB),
        ]);
        assert!(!out.has_errors());
        let mir = out.mir.as_mut().unwrap();
        let triple = Triple::from_str("x86_64-pc-windows-msvc").expect("valid COFF triple");
        let bytes = mink_codegen::compile_to_object_for_target(
            mir,
            Some(&out.sources),
            &triple,
            true,
            &mut out.diagnostics,
        )
        .expect("COFF object emission succeeded");

        let obj_file = object::File::parse(bytes.as_slice()).expect("valid COFF object");
        assert_eq!(obj_file.format(), BinaryFormat::Coff);
        let info = inspect_dwarf(&bytes);
        assert_eq!(info.producer.as_deref(), Some("mink"));
        assert_eq!(info.language, Some(gimli::DW_LANG_Go));
        assert!(
            info.saw_coff_secrel,
            "COFF .debug_info must use SECREL section-offset relocations"
        );
        assert!(
            info.subprograms
                .iter()
                .any(|s| s.name == "Outer" && s.decl_line == Some(9)),
            "COFF subprograms: {:?}",
            info.subprograms
        );
        assert!(
            info.lines_by_file
                .get("main.mink")
                .is_some_and(|ls| ls.contains(&11) && ls.contains(&16)),
            "COFF main.mink lines: {:?}",
            info.lines_by_file
        );
        assert!(
            info.lines_by_file.contains_key("sub/helper.mink"),
            "COFF sub/helper.mink lines: {:?}",
            info.lines_by_file
        );
    }

    // 2. macOS Mach-O (`x86_64-apple-darwin`): NO panic, NO `__eh_frame`, `__DWARF` segment,
    //    ZERO section-offset relocations, and full inline `gimli` parse!
    {
        let mut out = mink_driver::check_packages(&[
            ("main.mink", MULTI_FILE_DWARF_MAIN),
            ("sub/helper.mink", MULTI_FILE_DWARF_SUB),
        ]);
        assert!(!out.has_errors());
        let mir = out.mir.as_mut().unwrap();
        let triple = Triple::from_str("x86_64-apple-darwin").expect("valid Mach-O triple");
        let bytes = mink_codegen::compile_to_object_for_target(
            mir,
            Some(&out.sources),
            &triple,
            true,
            &mut out.diagnostics,
        )
        .expect("Mach-O object emission succeeded without unwinding panic");

        let obj_file = object::File::parse(bytes.as_slice()).expect("valid Mach-O object");
        assert_eq!(obj_file.format(), BinaryFormat::MachO);
        assert!(
            obj_file.section_by_name("__eh_frame").is_none()
                && obj_file.section_by_name(".eh_frame").is_none(),
            "Mach-O object must NOT emit __eh_frame/.eh_frame"
        );
        for sec_name in [
            "__debug_info",
            "__debug_abbrev",
            "__debug_line",
            "__debug_str",
            "__debug_ranges",
        ] {
            let sec = obj_file
                .section_by_name(sec_name)
                .unwrap_or_else(|| panic!("expected Mach-O section `{sec_name}`"));
            assert_eq!(
                sec.segment_name().ok().flatten(),
                Some("__DWARF"),
                "section `{sec_name}` must reside in __DWARF segment"
            );
            assert!(sec.size() > 0);
        }

        let info = inspect_dwarf(&bytes);
        assert_eq!(info.producer.as_deref(), Some("mink"));
        assert_eq!(info.language, Some(gimli::DW_LANG_Go));
        assert_eq!(
            info.debug_info_reloc_counts.1, 0,
            "Mach-O __debug_info must emit ZERO section-offset relocations (inline offsets only)"
        );
        assert!(
            info.debug_info_reloc_counts.0 >= 4,
            "Mach-O __debug_info must emit symbol relocations for DW_AT_low_pc"
        );
        assert!(
            info.subprograms
                .iter()
                .any(|s| s.name == "Outer" && s.decl_line == Some(9)),
            "Mach-O subprograms: {:?}",
            info.subprograms
        );
        assert!(
            info.lines_by_file
                .get("main.mink")
                .is_some_and(|ls| ls.contains(&11) && ls.contains(&16)),
            "Mach-O main.mink lines: {:?}",
            info.lines_by_file
        );
        assert!(
            info.lines_by_file.contains_key("sub/helper.mink"),
            "Mach-O sub/helper.mink lines: {:?}",
            info.lines_by_file
        );
    }

    // 3. `debug_info = false` on host ELF strips DWARF, `.eh_frame`, and debug table registration.
    {
        let mut out = mink_driver::check_source(
            "stripped.mink",
            indoc! {r#"
            package main
            fn main() int { return 0 }
        "#},
        );
        assert!(!out.has_errors());
        let mir = out.mir.as_mut().unwrap();
        let bytes = mink_codegen::compile_to_object_for_target(
            mir,
            Some(&out.sources),
            &Triple::host(),
            false,
            &mut out.diagnostics,
        )
        .expect("stripped object bytes");
        let obj_file = object::File::parse(bytes.as_slice()).expect("valid ELF");
        assert!(obj_file.section_by_name(".debug_info").is_none());
        assert!(obj_file.section_by_name(".debug_line").is_none());
        assert!(obj_file.section_by_name(".eh_frame").is_none());
        let calls = object_fn_reloc_symbols(&obj_file, "main");
        assert!(
            !calls.iter().any(|s| s == "mink_rt_register_debug_table"),
            "debug_info=false must not emit mink_rt_register_debug_table: {calls:?}"
        );
        // Positive control: C `main` still calls `mink_rt_init_args` and `mink_rt_run_main`,
        // and `__mink_main_thunk` calls `mink_fn_main`.
        assert!(calls.iter().any(|s| s == "mink_rt_init_args"));
        assert!(calls.iter().any(|s| s == "mink_rt_run_main"));
        let thunk_calls = object_fn_reloc_symbols(&obj_file, "__mink_main_thunk");
        assert!(thunk_calls.iter().any(|s| s == "mink_fn_main"));
    }
}

#[test]
fn aot_c_main_debug_table_relocation_order_and_staticlib_link() {
    let src = indoc! {r#"
        package main

        var gSeed int = 40

        fn FailIf(b bool) {
            if b {
                panic("aot-check")
            }
        }

        fn main() int {
            FailIf(false)
            xs := make([]int, 2)
            xs = append(xs, gSeed)
            ch := make(chan int, 1)
            ch <- xs[0]
            close(ch)
            return gSeed + 2
        }
    "#};

    let mut out = mink_driver::check_source("aot_link.mink", src);
    assert!(
        !out.has_errors(),
        "unexpected errors:\n{}",
        out.render_diagnostics_plain()
    );
    let obj_bytes = out.compile_to_object().expect("AOT .o bytes");
    let obj_file = object::File::parse(obj_bytes.as_slice()).expect("valid ELF object");
    let fmt = obj_file.format();

    // Verify exact C `main` relocation order:
    // init_args < register_debug_table < __mink_main_thunk < mink_rt_run_main < flush_stdio
    let calls = object_fn_reloc_symbols(&obj_file, "main");
    let pos = |target: &str| {
        calls
            .iter()
            .position(|s| s == target)
            .unwrap_or_else(|| panic!("expected `{target}` in C `main` relocs: {calls:?}"))
    };
    let p_init = pos("mink_rt_init_args");
    let p_reg_dbg = pos("mink_rt_register_debug_table");
    let p_thunk = pos("__mink_main_thunk");
    let p_run_main = pos("mink_rt_run_main");
    let p_flush = pos("mink_rt_flush_stdio");

    assert!(
        p_init < p_reg_dbg && p_reg_dbg < p_thunk && p_thunk < p_run_main && p_run_main < p_flush,
        "unexpected C `main` call ordering: {calls:?}"
    );

    let thunk_calls = object_fn_reloc_symbols(&obj_file, "__mink_main_thunk");
    let tpos = |target: &str| {
        thunk_calls
            .iter()
            .position(|s| s == target)
            .unwrap_or_else(|| {
                panic!("expected `{target}` in `__mink_main_thunk` relocs: {thunk_calls:?}")
            })
    };
    assert!(
        tpos("mink_pkg_init") < tpos("mink_fn_main"),
        "expected `mink_pkg_init` before `mink_fn_main` in `__mink_main_thunk`: {thunk_calls:?}"
    );

    // Verify pure data symbols reside in `.rodata` and relocated tables in `.data.rel.ro`.
    for sym_name in ["__mink_debug_strtab", "__mink_debug_entries"] {
        let sym = obj_file
            .symbols()
            .find(|s| {
                s.is_definition()
                    && s.name()
                        .is_ok_and(|n| normalize_obj_symbol(fmt, n) == sym_name)
            })
            .unwrap_or_else(|| panic!("expected static debug table symbol `{sym_name}`"));
        let sec = obj_file
            .section_by_index(sym.section_index().expect("section index"))
            .expect("section");
        assert_eq!(
            sec.kind(),
            SectionKind::ReadOnlyData,
            "symbol `{sym_name}` should be in ReadOnlyData (.rodata), got {:?}",
            sec.kind()
        );
    }
    for sym_name in [
        "__mink_debug_files",
        "__mink_debug_funcs",
        "__mink_debug_table",
    ] {
        let sym = obj_file
            .symbols()
            .find(|s| {
                s.is_definition()
                    && s.name()
                        .is_ok_and(|n| normalize_obj_symbol(fmt, n) == sym_name)
            })
            .unwrap_or_else(|| panic!("expected static debug table symbol `{sym_name}`"));
        let sec = obj_file
            .section_by_index(sym.section_index().expect("section index"))
            .expect("section");
        let sec_name = sec.name().unwrap_or("");
        assert!(
            matches!(
                sec.kind(),
                SectionKind::ReadOnlyData | SectionKind::ReadOnlyDataWithRel
            ) || sec_name.starts_with(".data.rel.ro"),
            "symbol `{sym_name}` should be in .rodata or .data.rel.ro, got kind={:?} name={sec_name}",
            sec.kind()
        );
    }

    // Link against `libmink_rt.a` into a temp file and immediately delete WITHOUT executing!
    let rt_lib = mink_codegen::find_runtime_staticlib()
        .expect("libmink_rt.a should exist; build with `cargo build --locked -p mink-rt`");
    let exe_path = unique_temp_path("aot_dwarf_link_check");
    let link_res = mink_codegen::link_executable(&obj_bytes, &exe_path, &rt_lib);
    let _ = std::fs::remove_file(&exe_path);
    assert!(
        link_res.is_ok(),
        "AOT link failed against libmink_rt.a: {:?}",
        link_res.err()
    );
}

// ===========================================================================
// 3. In-Process JIT `file:line:col` Panic Stack Traces
// ===========================================================================

#[test]
fn jit_panic_multi_frame_call_stack_exact_file_line_order() {
    let src = indoc! {r#"
        package main

        fn Inner() {
            panic("boom-multi")
        }

        fn Middle() {
            Inner()
        }

        fn Outer() {
            Middle()
        }

        fn RunGuarded(out *int) {
            defer fn() {
                match recover() {
                    Some(msg) => {
                        if msg == "boom-multi" {
                            *out = 1
                        }
                    }
                    None => {}
                }
            }()
            Outer()
        }

        fn Run() int {
            recovered := 0
            RunGuarded(&recovered)
            return recovered
        }
    "#};

    let jit = compile_jit_named("stack_demo.mink", src);
    mink_rt::panic::clear_last_panic_trace();
    let ok = jit.call_i64("Run");
    assert_eq!(ok, 1, "expected Run to recover panic");

    let trace = mink_rt::panic::last_panic_trace().expect("captured panic trace");
    let lines: Vec<&str> = trace.lines().collect();
    assert_eq!(lines[0], "mink panic: boom-multi", "full trace:\n{trace}");
    assert_eq!(lines[1], "stack trace:", "full trace:\n{trace}");

    // Exact innermost-to-outermost frame ordering with exact 1-based line numbers:
    //   Inner (stack_demo.mink:4:...)
    //   Middle (stack_demo.mink:8:...)
    //   Outer (stack_demo.mink:12:...)
    //   RunGuarded (stack_demo.mink:26:...)
    //   Run (stack_demo.mink:31:...)
    let p_inner = trace
        .find("  Inner (stack_demo.mink:4:")
        .unwrap_or_else(|| panic!("missing Inner frame on line 4:\n{trace}"));
    let p_middle = trace
        .find("  Middle (stack_demo.mink:8:")
        .unwrap_or_else(|| panic!("missing Middle frame on line 8:\n{trace}"));
    let p_outer = trace
        .find("  Outer (stack_demo.mink:12:")
        .unwrap_or_else(|| panic!("missing Outer frame on line 12:\n{trace}"));
    let p_guarded = trace
        .find("  RunGuarded (stack_demo.mink:26:")
        .unwrap_or_else(|| panic!("missing RunGuarded frame on line 26:\n{trace}"));
    let p_run = trace
        .find("  Run (stack_demo.mink:31:")
        .unwrap_or_else(|| panic!("missing Run frame on line 31:\n{trace}"));
    assert!(
        p_inner < p_middle && p_middle < p_outer && p_outer < p_guarded && p_guarded < p_run,
        "frames out of innermost-to-outermost order:\n{trace}"
    );
}

#[test]
fn jit_panic_deferred_rethrow_preserves_original_trace_and_nested_defer_panic() {
    let src = indoc! {r#"
        package main

        var gCleanupCount int = 0

        fn CleanupNoRecover() {
            gCleanupCount += 1
        }

        fn InnerOrig() {
            panic("orig-err")
        }

        fn MiddleRethrow() {
            defer CleanupNoRecover()
            InnerOrig()
        }

        fn CatchRethrow(out *int) {
            defer fn() {
                match recover() {
                    Some(msg) => {
                        if msg == "orig-err" {
                            *out = 1
                        }
                    }
                    None => {}
                }
            }()
            MiddleRethrow()
        }

        fn TestRethrow() int {
            ok := 0
            CatchRethrow(&ok)
            return ok + gCleanupCount
        }

        fn PanicInDefer() {
            panic("nested-defer-err")
        }

        fn MiddleNested() {
            defer PanicInDefer()
            InnerOrig()
        }

        fn CatchNested(out *int) {
            defer fn() {
                match recover() {
                    Some(msg) => {
                        if msg == "nested-defer-err" {
                            *out = 1
                        }
                    }
                    None => {}
                }
            }()
            MiddleNested()
        }

        fn TestNestedDeferPanic() int {
            ok := 0
            CatchNested(&ok)
            return ok
        }
    "#};

    let jit = compile_jit_named("rethrow.mink", src);

    // 1. Non-recovering intermediate `defer` rethrow must preserve the original `InnerOrig` trace.
    mink_rt::panic::clear_last_panic_trace();
    let res = jit.call_i64("TestRethrow");
    assert_eq!(res, 2, "expected recovery + CleanupNoRecover ran once");
    let trace = mink_rt::panic::last_panic_trace().expect("rethrow trace");
    assert!(
        trace.starts_with("mink panic: orig-err\nstack trace:\n"),
        "unexpected rethrow trace:\n{trace}"
    );
    let p_inner = trace
        .find("  InnerOrig (rethrow.mink:10:")
        .unwrap_or_else(|| panic!("original InnerOrig line 10 lost on rethrow:\n{trace}"));
    let p_mid = trace
        .find("  MiddleRethrow (rethrow.mink:15:")
        .unwrap_or_else(|| panic!("MiddleRethrow line 15 lost on rethrow:\n{trace}"));
    let p_top = trace
        .find("  CatchRethrow (rethrow.mink:29:")
        .unwrap_or_else(|| panic!("CatchRethrow line 29 lost on rethrow:\n{trace}"));
    assert!(p_inner < p_mid && p_mid < p_top, "trace:\n{trace}");

    // 2. Nested panic raised inside a `defer` captures BOTH traces; the second trace points to
    //    `PanicInDefer` (line 39) called from `MiddleNested`'s `defer` line 43!
    let (nested_ok, traces) =
        mink_rt::panic::capture_panic_traces_during(|| jit.call_i64("TestNestedDeferPanic"));
    assert_eq!(nested_ok, 1, "expected nested defer panic to be recovered");
    assert_eq!(
        traces.len(),
        2,
        "expected 2 captured panic traces (orig + nested), got: {traces:?}"
    );
    assert!(traces[0].contains("mink panic: orig-err"), "{}", traces[0]);
    assert!(
        traces[0].contains("  InnerOrig (rethrow.mink:10:"),
        "{}",
        traces[0]
    );
    assert!(
        traces[1].contains("mink panic: nested-defer-err"),
        "{}",
        traces[1]
    );
    let p_defer_fn = traces[1]
        .find("  PanicInDefer (rethrow.mink:39:")
        .unwrap_or_else(|| panic!("missing PanicInDefer line 39:\n{}", traces[1]));
    let p_defer_site = traces[1]
        .find("  MiddleNested (rethrow.mink:43:")
        .unwrap_or_else(|| panic!("missing MiddleNested defer line 43:\n{}", traces[1]));
    assert!(p_defer_fn < p_defer_site, "nested trace:\n{}", traces[1]);
}

#[test]
fn jit_panic_multi_package_exact_files_and_lines() {
    let jit = compile_jit_from_packages(&[
        (
            "main.mink",
            indoc! {r#"
                package main

                import "sub"

                fn EntryGuarded(out *int) {
                    defer fn() {
                        match recover() {
                            Some(msg) => {
                                if msg == "pkg-boom" {
                                    *out = 1
                                }
                            }
                            None => {}
                        }
                    }()
                    sub.Trigger()
                }

                fn Entry() int {
                    ok := 0
                    EntryGuarded(&ok)
                    return ok
                }
            "#},
        ),
        (
            "sub/helper.mink",
            indoc! {r#"
                package sub

                fn leaf() {
                    panic("pkg-boom")
                }

                fn Trigger() {
                    leaf()
                }
            "#},
        ),
    ]);

    mink_rt::panic::clear_last_panic_trace();
    assert_eq!(jit.call_i64("Entry"), 1);
    let trace = mink_rt::panic::last_panic_trace().expect("multi-package trace");
    let p_leaf = trace
        .find("(sub/helper.mink:4:")
        .unwrap_or_else(|| panic!("missing sub/helper.mink:4 in trace:\n{trace}"));
    let p_trigger = trace
        .find("(sub/helper.mink:8:")
        .unwrap_or_else(|| panic!("missing sub/helper.mink:8 in trace:\n{trace}"));
    let p_entry = trace
        .find("  EntryGuarded (main.mink:16:")
        .unwrap_or_else(|| panic!("missing main.mink:16 in trace:\n{trace}"));
    assert!(
        p_leaf < p_trigger && p_trigger < p_entry,
        "multi-package frame ordering wrong:\n{trace}"
    );
}

#[test]
fn jit_panic_interface_vtable_dispatch_and_closure_indirect_call() {
    let src = indoc! {r#"
        package main

        type Runner interface {
            fn Run(self)
        }

        type Bomb struct {
            code int
        }

        impl Runner for Bomb {
            fn Run(self) {
                if self.code > 0 {
                    panic("vtable-boom")
                }
            }
        }

        fn noop() {}

        fn InvokeIface(r Runner) {
            defer noop()
            r.Run()
        }

        fn CatchVtable(out *int) {
            defer fn() {
                match recover() {
                    Some(msg) => {
                        if msg == "vtable-boom" {
                            *out = 1
                        }
                    }
                    None => {}
                }
            }()
            var r Runner = Bomb{code: 7}
            InvokeIface(r)
        }

        fn TestVtable() int {
            ok := 0
            CatchVtable(&ok)
            return ok
        }

        fn InvokeClosure(cb fn(int)) {
            defer noop()
            cb(42)
        }

        fn CatchClosure(out *int) {
            defer fn() {
                match recover() {
                    Some(msg) => {
                        if msg == "closure-boom" {
                            *out = 1
                        }
                    }
                    None => {}
                }
            }()
            bias := 10
            f := fn(x int) {
                if x + bias > 0 {
                    panic("closure-boom")
                }
            }
            InvokeClosure(f)
        }

        fn TestClosure() int {
            ok := 0
            CatchClosure(&ok)
            return ok
        }
    "#};

    let jit = compile_jit_named("indirect.mink", src);

    // 1. Interface vtable dispatch: skips `mink_tramp_*` cleanly, preserves Bomb.Run -> InvokeIface -> CatchVtable.
    mink_rt::panic::clear_last_panic_trace();
    assert_eq!(jit.call_i64("TestVtable"), 1);
    let vtrace = mink_rt::panic::last_panic_trace().expect("vtable panic trace");
    let p_impl = vtrace
        .find("(indirect.mink:14:")
        .unwrap_or_else(|| panic!("missing Bomb.Run line 14:\n{vtrace}"));
    let p_inv = vtrace
        .find("  InvokeIface (indirect.mink:23:")
        .unwrap_or_else(|| panic!("missing InvokeIface line 23:\n{vtrace}"));
    let p_test = vtrace
        .find("  CatchVtable (indirect.mink:38:")
        .unwrap_or_else(|| panic!("missing CatchVtable line 38:\n{vtrace}"));
    assert!(p_impl < p_inv && p_inv < p_test, "vtable trace:\n{vtrace}");

    // 2. Closure indirect call: skips `mink_fn_wrap_*` cleanly, preserves closure -> InvokeClosure -> CatchClosure.
    mink_rt::panic::clear_last_panic_trace();
    assert_eq!(jit.call_i64("TestClosure"), 1);
    let ctrace = mink_rt::panic::last_panic_trace().expect("closure panic trace");
    let p_clos = ctrace
        .find("(indirect.mink:66:")
        .unwrap_or_else(|| panic!("missing closure panic line 66:\n{ctrace}"));
    let p_cinv = ctrace
        .find("  InvokeClosure (indirect.mink:49:")
        .unwrap_or_else(|| panic!("missing InvokeClosure line 49:\n{ctrace}"));
    let p_ctest = ctrace
        .find("  CatchClosure (indirect.mink:69:")
        .unwrap_or_else(|| panic!("missing CatchClosure line 69:\n{ctrace}"));
    assert!(
        p_clos < p_cinv && p_cinv < p_ctest,
        "closure trace:\n{ctrace}"
    );
}

#[test]
fn jit_panic_global_init_stack_trace() {
    let src = indoc! {r#"
        package main

        var gVal int = GuardedInit()

        fn InitBoom() {
            panic("global-init-boom")
        }

        fn CatchInit(out *int) {
            defer fn() {
                match recover() {
                    Some(msg) => {
                        if msg == "global-init-boom" {
                            *out = 77
                        }
                    }
                    None => {}
                }
            }()
            InitBoom()
        }

        fn GuardedInit() int {
            res := 0
            CatchInit(&res)
            return res
        }

        fn ReadGlobal() int {
            return gVal
        }
    "#};

    let jit = compile_jit_named("globals_panic.mink", src);
    mink_rt::panic::clear_last_panic_trace();
    assert_eq!(jit.call_i64("ReadGlobal"), 77);

    let trace = mink_rt::panic::last_panic_trace().expect("global init trace");
    let p_boom = trace
        .find("  InitBoom (globals_panic.mink:6:")
        .unwrap_or_else(|| panic!("missing InitBoom line 6:\n{trace}"));
    let p_catch = trace
        .find("  CatchInit (globals_panic.mink:20:")
        .unwrap_or_else(|| panic!("missing CatchInit line 20:\n{trace}"));
    let p_guard = trace
        .find("  GuardedInit (globals_panic.mink:25:")
        .unwrap_or_else(|| panic!("missing GuardedInit line 25:\n{trace}"));
    let p_init = trace
        .find("  __mink_pkg_init (globals_panic.mink:3:")
        .unwrap_or_else(|| panic!("missing __mink_pkg_init line 3:\n{trace}"));
    assert!(
        p_boom < p_catch && p_catch < p_guard && p_guard < p_init,
        "global init frame order wrong:\n{trace}"
    );
}

#[test]
fn jit_panic_spawned_goroutine_trace_capture() {
    let src = indoc! {r#"
        package main

        fn WorkerInner() {
            panic("goroutine-boom")
        }

        fn Worker(done chan int) {
            ok := 0
            defer fn() {
                match recover() {
                    Some(msg) => {
                        if msg == "goroutine-boom" {
                            ok = 1
                        }
                    }
                    None => {}
                }
                done <- ok
            }()
            WorkerInner()
        }

        fn Run() int {
            done := make(chan int, 1)
            go Worker(done)
            match <-done {
                Some(v) => { return v }
                None => { return 0 }
            }
        }
    "#};

    let jit = compile_jit_named("goroutine_panic.mink", src);
    let (res, trace_opt) = mink_rt::panic::capture_panic_trace_during(|| jit.call_i64("Run"));
    assert_eq!(res, 1, "expected goroutine to recover and report 1");

    let trace = trace_opt.expect("captured goroutine panic trace");
    assert!(
        trace.starts_with("mink panic: goroutine-boom\nstack trace:\n"),
        "unexpected goroutine trace:\n{trace}"
    );
    let p_inner = trace
        .find("  WorkerInner (goroutine_panic.mink:4:")
        .unwrap_or_else(|| panic!("missing WorkerInner line 4:\n{trace}"));
    let p_worker = trace
        .find("  Worker (goroutine_panic.mink:20:")
        .unwrap_or_else(|| panic!("missing Worker line 20:\n{trace}"));
    assert!(p_inner < p_worker, "goroutine trace:\n{trace}");
}

#[test]
fn jit_unified_runtime_panics_recoverable_with_exact_file_line_traces() {
    let src = indoc! {r#"
        package main

        fn noop() {}

        fn ReadSliceOob(idx int) int {
            defer noop()
            xs := []int{10, 20}
            return xs[idx]
        }

        fn WriteSliceOob(idx int) {
            defer noop()
            xs := []int{10, 20}
            xs[idx] = 99
        }

        fn ReadArrayOob(idx int) int {
            defer noop()
            arr := [3]int{1, 2, 3}
            return arr[idx]
        }

        fn InlinedSliceOob(idx int) int {
            xs := []int{10, 20}
            return xs[idx]
        }

        fn ReadStrOob(idx int) byte {
            s := "hi"
            return s[idx]
        }

        fn BadSubslice(lo int, hi int) []int {
            xs := []int{1, 2, 3, 4}
            return xs[lo:hi]
        }

        fn NegSliceCap(n int) int {
            xs := make([]int, n)
            return len(xs)
        }

        fn NegChanCap(n int) int {
            ch := make(chan int, n)
            return cap(ch)
        }

        fn SendClosed() {
            ch := make(chan int, 1)
            close(ch)
            ch <- 42
        }

        fn CloseClosed() {
            ch := make(chan int, 1)
            close(ch)
            close(ch)
        }

        fn SelectSendClosed() {
            ch := make(chan int, 1)
            close(ch)
            select {
                ch <- 7 => {}
            }
        }

        type BigDescElem struct {
            tag string
            pad [72]int
        }

        fn NegSliceDescCap(n int) int {
            xs := make([]BigDescElem, n)
            return len(xs)
        }

        fn NegChanDescCap(n int) int {
            ch := make(chan BigDescElem, n)
            return cap(ch)
        }

        fn CallCaseGuarded(kind int, out *int) {
            defer fn() {
                match recover() {
                    Some(msg) => {
                        if msg == "index out of bounds" {
                            *out = 1
                        } else if msg == "slice bounds out of range" {
                            *out = 2
                        } else if msg == "negative slice capacity in make" {
                            *out = 3
                        } else if msg == "negative channel capacity in make" {
                            *out = 4
                        } else if msg == "send on closed channel" {
                            *out = 5
                        } else if msg == "close of closed channel" {
                            *out = 6
                        } else {
                            *out = 99
                        }
                    }
                    None => {}
                }
            }()
            if kind == 1 {
                _ = ReadSliceOob(10)
            } else if kind == 2 {
                WriteSliceOob(10)
            } else if kind == 3 {
                _ = ReadArrayOob(5)
            } else if kind == 4 {
                _ = ReadStrOob(99)
            } else if kind == 5 {
                _ = BadSubslice(3, 1)
            } else if kind == 6 {
                _ = BadSubslice(0, 99)
            } else if kind == 7 {
                _ = NegSliceCap(-1)
            } else if kind == 8 {
                _ = NegChanCap(-2)
            } else if kind == 9 {
                SendClosed()
            } else if kind == 10 {
                CloseClosed()
            } else if kind == 11 {
                SelectSendClosed()
            } else if kind == 12 {
                _ = InlinedSliceOob(10)
            } else if kind == 13 {
                _ = NegSliceDescCap(-1)
            } else if kind == 14 {
                _ = NegChanDescCap(-3)
            }
        }

        fn CallCase(kind int) int {
            code := 0
            CallCaseGuarded(kind, &code)
            return code
        }
    "#};

    let jit = compile_jit_named("rt_panics.mink", src);

    let cases: &[(i64, i64, &str, &str, &str)] = &[
        (
            1,
            1,
            "mink panic: index out of bounds",
            "  ReadSliceOob (rt_panics.mink:8:",
            "  CallCaseGuarded (rt_panics.mink:107:",
        ),
        (
            2,
            1,
            "mink panic: index out of bounds",
            "  WriteSliceOob (rt_panics.mink:14:",
            "  CallCaseGuarded (rt_panics.mink:109:",
        ),
        (
            3,
            1,
            "mink panic: index out of bounds",
            "  ReadArrayOob (rt_panics.mink:20:",
            "  CallCaseGuarded (rt_panics.mink:111:",
        ),
        (
            4,
            1,
            "mink panic: index out of bounds",
            "  ReadStrOob (rt_panics.mink:30:",
            "  CallCaseGuarded (rt_panics.mink:113:",
        ),
        (
            5,
            2,
            "mink panic: slice bounds out of range",
            "  BadSubslice (rt_panics.mink:35:",
            "  CallCaseGuarded (rt_panics.mink:115:",
        ),
        (
            6,
            2,
            "mink panic: slice bounds out of range",
            "  BadSubslice (rt_panics.mink:35:",
            "  CallCaseGuarded (rt_panics.mink:117:",
        ),
        (
            7,
            3,
            "mink panic: negative slice capacity in make",
            "  NegSliceCap (rt_panics.mink:39:",
            "  CallCaseGuarded (rt_panics.mink:119:",
        ),
        (
            8,
            4,
            "mink panic: negative channel capacity in make",
            "  NegChanCap (rt_panics.mink:44:",
            "  CallCaseGuarded (rt_panics.mink:121:",
        ),
        (
            9,
            5,
            "mink panic: send on closed channel",
            "  SendClosed (rt_panics.mink:51:",
            "  CallCaseGuarded (rt_panics.mink:123:",
        ),
        (
            10,
            6,
            "mink panic: close of closed channel",
            "  CloseClosed (rt_panics.mink:57:",
            "  CallCaseGuarded (rt_panics.mink:125:",
        ),
        (
            11,
            5,
            "mink panic: send on closed channel",
            "  SelectSendClosed (rt_panics.mink:63:",
            "  CallCaseGuarded (rt_panics.mink:127:",
        ),
        // Inlined small helper attributes OOB cleanly to caller's call-site line 129 -> CallCase line 139.
        (
            12,
            1,
            "mink panic: index out of bounds",
            "  CallCaseGuarded (rt_panics.mink:129:",
            "  CallCase (rt_panics.mink:139:",
        ),
        // >512B pointer-bearing element types (`slice_alloc_desc` & `chan_new_desc`) negative cap:
        (
            13,
            3,
            "mink panic: negative slice capacity in make",
            "  NegSliceDescCap (rt_panics.mink:74:",
            "  CallCaseGuarded (rt_panics.mink:131:",
        ),
        (
            14,
            4,
            "mink panic: negative channel capacity in make",
            "  NegChanDescCap (rt_panics.mink:79:",
            "  CallCaseGuarded (rt_panics.mink:133:",
        ),
    ];

    for &(kind, expected_code, expected_header, expected_inner, expected_caller) in cases {
        mink_rt::panic::clear_last_panic_trace();
        let got = jit.call_i64_1("CallCase", kind);
        assert_eq!(
            got, expected_code,
            "case kind={kind} failed recovery code check"
        );
        let trace = mink_rt::panic::last_panic_trace()
            .unwrap_or_else(|| panic!("case kind={kind} produced no panic trace"));
        assert!(
            trace.starts_with(expected_header),
            "case kind={kind} wrong header:\n{trace}"
        );
        let p_in = trace
            .find(expected_inner)
            .unwrap_or_else(|| panic!("case kind={kind} missing `{expected_inner}` in:\n{trace}"));
        let p_out = trace
            .find(expected_caller)
            .unwrap_or_else(|| panic!("case kind={kind} missing `{expected_caller}` in:\n{trace}"));
        assert!(p_in < p_out, "case kind={kind} wrong frame order:\n{trace}");
    }
}

#[test]
fn jit_goroutine_unified_runtime_panics_oob_and_parked_closed_send() {
    let src = indoc! {r#"
        package main

        fn noop() {}

        fn GoroutineOobLeaf(idx int) int {
            defer noop()
            xs := []int{1, 2, 3}
            return xs[idx]
        }

        fn OobWorker(done chan int) {
            ok := 0
            defer fn() {
                match recover() {
                    Some(msg) => {
                        if msg == "index out of bounds" {
                            ok = 1
                        }
                    }
                    None => {}
                }
                done <- ok
            }()
            _ = GoroutineOobLeaf(99)
        }

        fn ParkedSendLeaf(ch chan int) {
            ch <- 123
        }

        fn ParkedSendWorker(ch chan int, ready chan int, done chan int) {
            ok := 0
            defer fn() {
                match recover() {
                    Some(msg) => {
                        if msg == "send on closed channel" {
                            ok = 1
                        }
                    }
                    None => {}
                }
                done <- ok
            }()
            ready <- 1
            ParkedSendLeaf(ch)
        }

        fn RunBoth() int {
            d1 := make(chan int, 1)
            go OobWorker(d1)
            r1 := 0
            match <-d1 {
                Some(v) => { r1 = v }
                None => {}
            }

            ch := make(chan int)
            ready := make(chan int, 1)
            d2 := make(chan int, 1)
            go ParkedSendWorker(ch, ready, d2)
            _ = <-ready
            close(ch)
            r2 := 0
            match <-d2 {
                Some(v) => { r2 = v }
                None => {}
            }
            return r1 * 10 + r2
        }
    "#};

    let jit = compile_jit_named("goroutine_rt_panics.mink", src);
    let (res, traces) = mink_rt::panic::capture_panic_traces_during(|| jit.call_i64("RunBoth"));
    assert_eq!(res, 11, "both goroutines must recover cleanly");
    assert_eq!(
        traces.len(),
        2,
        "expected exactly 2 captured goroutine runtime-panic traces, got: {traces:?}"
    );

    // Trace 0: goroutine slice OOB
    let p_oob_leaf = traces[0]
        .find("  GoroutineOobLeaf (goroutine_rt_panics.mink:8:")
        .unwrap_or_else(|| panic!("missing GoroutineOobLeaf line 8:\n{}", traces[0]));
    let p_oob_worker = traces[0]
        .find("  OobWorker (goroutine_rt_panics.mink:24:")
        .unwrap_or_else(|| panic!("missing OobWorker line 24:\n{}", traces[0]));
    assert!(
        traces[0].starts_with("mink panic: index out of bounds\n") && p_oob_leaf < p_oob_worker,
        "{}",
        traces[0]
    );

    // Trace 1: goroutine parked on unbuffered send when closed by sibling
    let p_send_leaf = traces[1]
        .find("  ParkedSendLeaf (goroutine_rt_panics.mink:28:")
        .unwrap_or_else(|| panic!("missing ParkedSendLeaf line 28:\n{}", traces[1]));
    let p_send_worker = traces[1]
        .find("  ParkedSendWorker (goroutine_rt_panics.mink:45:")
        .unwrap_or_else(|| panic!("missing ParkedSendWorker line 45:\n{}", traces[1]));
    assert!(
        traces[1].starts_with("mink panic: send on closed channel\n")
            && p_send_leaf < p_send_worker,
        "{}",
        traces[1]
    );
}

#[test]
fn jit_program_drop_unregisters_debug_table_stress() {
    let src = indoc! {r#"
        package main

        fn Boom() {
            panic("drop-stress")
        }

        fn SafeGuarded(out *int) {
            defer fn() {
                match recover() {
                    Some(_) => { *out = 1 }
                    None => {}
                }
            }()
            Boom()
        }

        fn Safe() int {
            ok := 0
            SafeGuarded(&ok)
            return ok
        }
    "#};

    let mut dropped_tags = Vec::new();
    for i in 0..32usize {
        let fname = format!("drop_iter_{i}.mink");
        let jit = compile_jit_named(&fname, src);
        let tag = jit.debug_owner_tag();
        assert_ne!(tag, 0, "expected non-zero debug_owner_tag");
        assert_eq!(mink_rt::debug_table_count_for_owner(tag), 1);
        assert_eq!(jit.call_i64("Safe"), 1);
        let trace = mink_rt::panic::last_panic_trace().expect("trace while alive");
        assert!(trace.contains(&format!("  Boom ({fname}:4:")), "{trace}");
        drop(jit);
        assert_eq!(
            mink_rt::debug_table_count_for_owner(tag),
            0,
            "debug table must unregister immediately on JitProgram::drop"
        );
        dropped_tags.push(tag);
    }

    for tag in dropped_tags {
        assert_eq!(mink_rt::debug_table_count_for_owner(tag), 0);
    }

    // Trigger a fresh JIT panic after 32 dropped modules to ensure zero stale pointers / crashes.
    let fresh = compile_jit_named("post_drop.mink", src);
    let fresh_tag = fresh.debug_owner_tag();
    mink_rt::panic::clear_last_panic_trace();
    assert_eq!(fresh.call_i64("Safe"), 1);
    let trace = mink_rt::panic::last_panic_trace().expect("fresh trace");
    assert!(
        trace.contains("  Boom (post_drop.mink:4:")
            && trace.contains("  SafeGuarded (post_drop.mink:14:"),
        "unexpected post-drop trace:\n{trace}"
    );
    drop(fresh);
    assert_eq!(mink_rt::debug_table_count_for_owner(fresh_tag), 0);
}

#[test]
fn jit_deep_200_frame_recursive_panic_caps_exactly_at_128_frames() {
    let src = indoc! {r#"
        package main

        fn DeepExplicit(n int) int {
            if n <= 0 {
                panic("deep-explicit-200")
            }
            return DeepExplicit(n - 1) + 1
        }

        fn DeepOob(n int) int {
            if n <= 0 {
                xs := []int{1}
                return xs[5]
            }
            return DeepOob(n - 1) + 1
        }

        fn CatchDeep(kind int, out *int) {
            defer fn() {
                match recover() {
                    Some(msg) => {
                        if msg == "deep-explicit-200" {
                            *out = 1
                        } else if msg == "index out of bounds" {
                            *out = 2
                        }
                    }
                    None => {}
                }
            }()
            if kind == 1 {
                _ = DeepExplicit(200)
            } else {
                _ = DeepOob(200)
            }
        }

        fn RunDeep(kind int) int {
            code := 0
            CatchDeep(kind, &code)
            return code
        }
    "#};

    let jit = compile_jit_named("deep_rec.mink", src);

    // 1. Explicit panic at recursion depth 200: must cap at EXACTLY 128 frames (not 129).
    mink_rt::panic::clear_last_panic_trace();
    assert_eq!(jit.call_i64_1("RunDeep", 1), 1);
    let trace_explicit = mink_rt::panic::last_panic_trace().expect("explicit deep trace");
    let lines_explicit: Vec<&str> = trace_explicit.lines().collect();
    assert_eq!(lines_explicit[0], "mink panic: deep-explicit-200");
    assert_eq!(lines_explicit[1], "stack trace:");
    let frames_explicit = &lines_explicit[2..];
    assert_eq!(
        frames_explicit.len(),
        128,
        "200-frame recursive explicit panic must cap at exactly 128 frames (got {}):\n{trace_explicit}",
        frames_explicit.len()
    );
    assert!(
        frames_explicit[0].starts_with("  DeepExplicit (deep_rec.mink:5:"),
        "innermost frame wrong: {}",
        frames_explicit[0]
    );
    for (idx, frame) in frames_explicit[1..].iter().enumerate() {
        assert!(
            frame.starts_with("  DeepExplicit (deep_rec.mink:7:"),
            "frame {} wrong: {frame}",
            idx + 1
        );
    }

    // 2. Runtime OOB panic at recursion depth 200: must also cap at EXACTLY 128 frames (not 129).
    mink_rt::panic::clear_last_panic_trace();
    assert_eq!(jit.call_i64_1("RunDeep", 2), 2);
    let trace_oob = mink_rt::panic::last_panic_trace().expect("oob deep trace");
    let lines_oob: Vec<&str> = trace_oob.lines().collect();
    assert_eq!(lines_oob[0], "mink panic: index out of bounds");
    assert_eq!(lines_oob[1], "stack trace:");
    let frames_oob = &lines_oob[2..];
    assert_eq!(
        frames_oob.len(),
        128,
        "200-frame recursive OOB panic must cap at exactly 128 frames (got {}):\n{trace_oob}",
        frames_oob.len()
    );
    assert!(
        frames_oob[0].starts_with("  DeepOob (deep_rec.mink:13:"),
        "innermost OOB frame wrong: {}",
        frames_oob[0]
    );
    for (idx, frame) in frames_oob[1..].iter().enumerate() {
        assert!(
            frame.starts_with("  DeepOob (deep_rec.mink:15:"),
            "OOB frame {} wrong: {frame}",
            idx + 1
        );
    }
}

#[test]
fn aot_dwarf_root_absolute_path_preserves_leading_slash() {
    let src = indoc! {r#"
        package main

        fn main() int {
            return 42
        }
    "#};
    let mut out = mink_driver::check_source("/abs.mink", src);
    assert!(!out.has_errors(), "{}", out.render_diagnostics_plain());
    let bytes = out.compile_to_object().expect("ELF object bytes");
    let info = inspect_dwarf(&bytes);
    assert_eq!(info.cu_name.as_deref(), Some("/abs.mink"));
    let main_sp = info
        .subprograms
        .iter()
        .find(|s| s.name == "main")
        .expect("main subprogram");
    assert_eq!(main_sp.decl_file.as_deref(), Some("/abs.mink"));
    assert!(
        info.lines_by_file
            .get("/abs.mink")
            .is_some_and(|ls| ls.contains(&4)),
        "expected /abs.mink:4 in DWARF .debug_line, got: {:?}",
        info.lines_by_file
    );
}

#[test]
fn jit_64_migrated_goroutines_read_file_timer_and_recovered_panics() {
    struct TempFileGuard(PathBuf);
    impl Drop for TempFileGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    let tmp_path = unique_temp_path("migrated_tls_64g.txt");
    std::fs::write(&tmp_path, "mink-tls-migration-ok").expect("write temp file");
    let _cleanup = TempFileGuard(tmp_path.clone());
    let escaped_path = tmp_path
        .to_string_lossy()
        .replace('\\', "\\\\")
        .replace('"', "\\\"");

    let src = format!(
        indoc! {r#"
            package main

            import "std/os"
            import "std/time"

            fn TriggerMigratedPanic(id int) {{
                if id % 2 == 0 {{
                    panic("migrated-explicit")
                }}
                xs := []int{{10, 20}}
                _ = xs[5]
            }}

            fn RecoverAfterMigration(id int, out *int) {{
                defer fn() {{
                    match recover() {{
                        Some(msg) => {{
                            if id % 2 == 0 && msg == "migrated-explicit" {{
                                *out = 100
                            }} else if id % 2 == 1 && msg == "index out of bounds" {{
                                *out = 200
                            }}
                        }}
                        None => {{}}
                    }}
                }}()
                TriggerMigratedPanic(id)
            }}

            fn Worker(id int, path string, done chan int) {{
                _ = <-time.After(1)
                readOk := 0
                match os.ReadFile(path) {{
                    Ok(content) => {{
                        if content == "mink-tls-migration-ok" {{
                            readOk = 1
                        }}
                    }}
                    Err(_) => {{}}
                }}
                _ = <-time.After(1)
                match os.ReadFile(path) {{
                    Ok(content) => {{
                        if content == "mink-tls-migration-ok" {{
                            readOk += 1
                        }}
                    }}
                    Err(_) => {{}}
                }}
                recCode := 0
                RecoverAfterMigration(id, &recCode)
                _ = <-time.After(1)
                done <- readOk * 1000 + recCode + id
            }}

            fn RunWave() int {{
                path := "{escaped_path}"
                done := make(chan int, 64)
                i := 0
                for i < 64 {{
                    go Worker(i, path, done)
                    i += 1
                }}
                sum := 0
                j := 0
                for j < 64 {{
                    match <-done {{
                        Some(v) => {{ sum += v }}
                        None => {{}}
                    }}
                    j += 1
                }}
                return sum
            }}
        "#},
        escaped_path = escaped_path
    );

    let jit = compile_jit_named("migrated_goroutines_tls.mink", &src);

    // 64 * 2000 (two os.ReadFile hits) + 32 * 100 (even explicit panic)
    // + 32 * 200 (odd OOB panic) + sum(0..64) = 128000 + 3200 + 6400 + 2016 = 139616.
    const EXPECTED_SUM: i64 = 139_616;

    // Run 3 waves of 64 goroutines so temporary syscall-compensating M workers both spawn
    // and retire across waves, exercising cross-M TLS isolation under debug and `--release`.
    for wave in 0..3 {
        let (sum, traces) = mink_rt::panic::capture_panic_traces_during(|| jit.call_i64("RunWave"));
        assert_eq!(
            sum, EXPECTED_SUM,
            "wave {wave}: all 64 migrated goroutines must complete os.ReadFile, time.After, and recover"
        );
        assert_eq!(
            traces.len(),
            64,
            "wave {wave}: expected 64 captured goroutine panic traces, got {}",
            traces.len()
        );

        let mut explicit_count = 0usize;
        let mut oob_count = 0usize;
        for trace in &traces {
            let p_recover = trace
                .find("  RecoverAfterMigration (migrated_goroutines_tls.mink:27:")
                .unwrap_or_else(|| panic!("wave {wave}: missing RecoverAfterMigration:\n{trace}"));
            let p_worker = trace
                .find("  Worker (migrated_goroutines_tls.mink:51:")
                .unwrap_or_else(|| panic!("wave {wave}: missing Worker:\n{trace}"));
            if trace.starts_with("mink panic: migrated-explicit\n") {
                let p_trigger = trace
                    .find("  TriggerMigratedPanic (migrated_goroutines_tls.mink:8:")
                    .unwrap_or_else(|| {
                        panic!("wave {wave}: missing TriggerMigratedPanic line 8:\n{trace}")
                    });
                assert!(
                    p_trigger < p_recover && p_recover < p_worker,
                    "wave {wave}: wrong frame order in explicit trace:\n{trace}"
                );
                explicit_count += 1;
            } else if trace.starts_with("mink panic: index out of bounds\n") {
                let p_trigger = trace
                    .find("  TriggerMigratedPanic (migrated_goroutines_tls.mink:11:")
                    .unwrap_or_else(|| {
                        panic!("wave {wave}: missing TriggerMigratedPanic line 11:\n{trace}")
                    });
                assert!(
                    p_trigger < p_recover && p_recover < p_worker,
                    "wave {wave}: wrong frame order in OOB trace:\n{trace}"
                );
                oob_count += 1;
            } else {
                panic!("wave {wave}: unexpected panic trace:\n{trace}");
            }
        }
        assert_eq!(
            explicit_count, 32,
            "wave {wave}: expected 32 explicit panic traces"
        );
        assert_eq!(oob_count, 32, "wave {wave}: expected 32 OOB panic traces");
    }
}
