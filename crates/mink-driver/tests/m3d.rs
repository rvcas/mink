use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs;
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Barrier, Mutex};

use gimli::{AttributeValue, DwarfSections, EndianSlice, RunTimeEndian};
use mink_codegen::{find_runtime_staticlib, link_objects_with_options};
use mink_diagnostics::DiagnosticBag;
use mink_driver::{
    CodegenOptions, OptLevel, Triple, check_packages, check_source, parse_target_triple,
};
use mink_span::SourceMap;
use mink_test_support::{format_snapshot, indoc::indoc, insta};
use object::{
    Architecture, BinaryFormat, Object, ObjectSection, ObjectSymbol, RelocationTarget, SymbolKind,
};

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);
static ARGS_LOCK: Mutex<()> = Mutex::new(());

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(label: &str) -> Self {
        let id = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "mink_driver_m3d_{}_{}_{}",
            std::process::id(),
            label,
            id
        ));
        fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn normalize_obj_symbol(format: BinaryFormat, name: &str) -> &str {
    match format {
        BinaryFormat::MachO => name.strip_prefix('_').unwrap_or(name),
        BinaryFormat::Coff => name.strip_prefix(".refptr.").unwrap_or(name),
        _ => name,
    }
}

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
            panic!("object must define `{fn_symbol}`; defined: {defined:?}");
        });
    let sec_idx = sym.section_index().expect("symbol section index");
    let sec = obj_file.section_by_index(sec_idx).expect("symbol section");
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
    assert!(sym_end > sym_start, "zero byte extent for `{fn_symbol}`");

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

struct DwarfSummary {
    subprograms: BTreeSet<String>,
    line_row_count: usize,
    has_eh_frame: bool,
    has_any_debug_section: bool,
}

fn inspect_dwarf_summary(bytes: &[u8]) -> DwarfSummary {
    let obj_file = object::File::parse(bytes).expect("valid object file");
    let has_eh_frame = obj_file.sections().any(|s| {
        s.name()
            .is_ok_and(|n| n == ".eh_frame" || n == "__eh_frame")
    });
    let has_any_debug_section = obj_file.sections().any(|s| {
        s.name()
            .is_ok_and(|n| n.starts_with(".debug_") || n.starts_with("__debug_"))
    });
    if !has_any_debug_section {
        return DwarfSummary {
            subprograms: BTreeSet::new(),
            line_row_count: 0,
            has_eh_frame,
            has_any_debug_section: false,
        };
    }

    let endian = if obj_file.is_little_endian() {
        RunTimeEndian::Little
    } else {
        RunTimeEndian::Big
    };

    let mut sym_addrs: HashMap<object::SymbolIndex, u64> = HashMap::new();
    let mut next_addr: u64 = 0x1000_0000;
    for sym in obj_file.symbols() {
        if sym.is_definition() && !matches!(sym.kind(), SymbolKind::Section) {
            sym_addrs.insert(sym.index(), next_addr);
            next_addr += 0x1_0000;
        }
    }

    let load_section = |id: gimli::SectionId| -> Result<Vec<u8>, gimli::Error> {
        let Some(sec) = find_dwarf_section(&obj_file, id) else {
            return Ok(Vec::new());
        };
        let mut data = sec
            .uncompressed_data()
            .expect("readable section")
            .into_owned();
        for (offset, reloc) in sec.relocations() {
            let off = offset as usize;
            let size_bytes = (reloc.size() / 8) as usize;
            if (size_bytes != 4 && size_bytes != 8) || off + size_bytes > data.len() {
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
                        0
                    } else {
                        *sym_addrs.get(&sym_idx).unwrap_or(&0)
                    }
                }
                _ => 0,
            };
            let val = target_base
                .wrapping_add(existing)
                .wrapping_add_signed(reloc.addend());
            if size_bytes == 8 {
                let bytes = match endian {
                    RunTimeEndian::Little => val.to_le_bytes(),
                    RunTimeEndian::Big => val.to_be_bytes(),
                };
                data[off..off + 8].copy_from_slice(&bytes);
            } else {
                let bytes = match endian {
                    RunTimeEndian::Little => (val as u32).to_le_bytes(),
                    RunTimeEndian::Big => (val as u32).to_be_bytes(),
                };
                data[off..off + 4].copy_from_slice(&bytes);
            }
        }
        Ok(data)
    };

    let dwarf_sections = DwarfSections::load(load_section).expect("load DWARF sections");
    let dwarf = dwarf_sections.borrow(|sec| EndianSlice::new(sec, endian));

    let mut subprograms = BTreeSet::new();
    let mut line_row_count = 0usize;

    let mut units = dwarf.units();
    while let Some(header) = units.next().expect("parse DWARF unit header") {
        let unit = dwarf.unit(header).expect("parse DWARF unit");
        let mut entries = unit.entries();
        while let Some(entry) = entries.next_dfs().expect("walk DIE tree") {
            if entry.tag() == gimli::DW_TAG_subprogram
                && let Some(attr) = entry.attr_value(gimli::DW_AT_name)
                && let Ok(name_slice) = dwarf.attr_string(&unit, attr)
                && let Ok(name) = name_slice.to_string()
            {
                subprograms.insert(name.to_owned());
            }
            if entry.tag() == gimli::DW_TAG_compile_unit
                && let Some(AttributeValue::DebugLineRef(line_off)) =
                    entry.attr_value(gimli::DW_AT_stmt_list)
                && let Ok(program) = dwarf.debug_line.program(
                    line_off,
                    unit.header.address_size(),
                    unit.comp_dir,
                    unit.name,
                )
            {
                let mut rows = program.rows();
                while let Some((_, row)) = rows.next_row().expect("walk debug_line rows") {
                    if !row.end_sequence() && row.line().is_some() {
                        line_row_count += 1;
                    }
                }
            }
        }
    }

    DwarfSummary {
        subprograms,
        line_row_count,
        has_eh_frame,
        has_any_debug_section: true,
    }
}

fn collect_all_files(root: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let Ok(rd) = fs::read_dir(root) else {
        return out;
    };
    for entry in rd.flatten() {
        let p = entry.path();
        if p.is_dir() {
            out.extend(collect_all_files(&p));
        } else {
            out.push(p);
        }
    }
    out
}

fn assert_no_tmp_files(cache_dir: &Path) {
    for file in collect_all_files(cache_dir) {
        let name = file.file_name().unwrap().to_string_lossy();
        assert!(
            !name.contains(".tmp."),
            "leftover temp file in cache dir: {}",
            file.display()
        );
    }
}

// ===========================================================================
// 1. Optimization Levels (O0, O1, O2, Os): MIR, CLIF, Object, & JIT Parity
// ===========================================================================

#[test]
fn opt_level_mir_clif_and_object_differentiation() {
    let src = indoc! {r#"
        package main

        fn Double(x int) int {
            return x + x
        }

        fn ClampPos(x int) int {
            if x > 0 {
                return x
            }
            return 0
        }

        fn Compute(x int) int {
            dead := 999 * 777
            y := Double(x)
            z := ClampPos(y)
            if true && (10 > 3) {
                return z + (2 + 3)
            }
            return 9999
        }

        fn main() int {
            return Compute(7)
        }
    "#};

    let mut out = check_source("opt_diff.mink", src);
    assert!(
        !out.has_errors(),
        "unexpected errors:\n{}",
        out.render_diagnostics_plain()
    );

    let mir0 = out.emit_mir_text(OptLevel::O0).unwrap();
    let mir1 = out.emit_mir_text(OptLevel::O1).unwrap();
    let mir2 = out.emit_mir_text(OptLevel::O2).unwrap();
    let mirs = out.emit_mir_text(OptLevel::Os).unwrap();

    // All 4 MIR outputs must be pairwise distinct.
    assert_ne!(mir0, mir1, "O0 and O1 MIR must differ");
    assert_ne!(mir1, mir2, "O1 and O2 MIR must differ");
    assert_ne!(mir2, mirs, "O2 and Os MIR must differ");
    assert_ne!(mir1, mirs, "O1 and Os MIR must differ");

    // Extract Compute body for exact structural assertions.
    fn compute_slice(mir: &str) -> &str {
        let start = mir.find("fn Compute(").expect("fn Compute present");
        let rest = &mir[start..];
        let end = rest[1..].find("\nfn ").map_or(rest.len(), |i| i + 1);
        &rest[..end]
    }

    let c0 = compute_slice(&mir0);
    let c1 = compute_slice(&mir1);
    let c2 = compute_slice(&mir2);
    let cs = compute_slice(&mirs);

    // O0: keeps dead multiplication (999 * 777), const branch, and both calls.
    assert!(
        c0.contains("999") && c0.contains("777"),
        "O0 keeps dead expr:\n{c0}"
    );
    assert!(
        c0.contains("call Double") && c0.contains("call ClampPos"),
        "O0 keeps calls:\n{c0}"
    );

    // O1: eliminates dead expr & folds constant branch, keeps both calls out-of-line.
    assert!(
        !c1.contains("999 * 777") && !c1.contains("9999"),
        "O1 folds dead/const:\n{c1}"
    );
    assert!(
        c1.contains("call Double") && c1.contains("call ClampPos"),
        "O1 skips inlining:\n{c1}"
    );

    // O2: inlines BOTH Double (1 block) and ClampPos (multi-block <= 4).
    assert!(
        !c2.contains("call Double") && !c2.contains("call ClampPos"),
        "O2 inlines both:\n{c2}"
    );

    // Os: inlines 1-block Double, keeps multi-block ClampPos out-of-line.
    assert!(
        !cs.contains("call Double"),
        "Os inlines 1-block wrapper Double:\n{cs}"
    );
    assert!(
        cs.contains("call ClampPos"),
        "Os keeps multi-block ClampPos out-of-line:\n{cs}"
    );

    // Cranelift CLIF text differentiation (`O0` vs `O2` vs `Os`).
    let clif0 = out
        .emit_clif_with_options(&CodegenOptions::for_opt_level(OptLevel::O0))
        .unwrap();
    let clif2 = out
        .emit_clif_with_options(&CodegenOptions::for_opt_level(OptLevel::O2))
        .unwrap();
    let clifs = out
        .emit_clif_with_options(&CodegenOptions::for_opt_level(OptLevel::Os))
        .unwrap();
    assert_ne!(clif0, clif2, "O0 and O2 CLIF must differ");
    assert_ne!(clif2, clifs, "O2 and Os CLIF must differ");

    // Native object machine code differs between O0 and O2/Os (with debug_info: false).
    let obj0 = out
        .compile_to_object_with_options(&CodegenOptions {
            opt_level: OptLevel::O0,
            debug_info: false,
            ..CodegenOptions::default()
        })
        .unwrap();
    let obj2 = out
        .compile_to_object_with_options(&CodegenOptions {
            opt_level: OptLevel::O2,
            debug_info: false,
            ..CodegenOptions::default()
        })
        .unwrap();
    let f0 = object::File::parse(obj0.as_slice()).unwrap();
    let f2 = object::File::parse(obj2.as_slice()).unwrap();
    let text0 = f0.section_by_name(".text").unwrap().data().unwrap();
    let text2 = f2.section_by_name(".text").unwrap().data().unwrap();
    assert_ne!(text0, text2, "O0 and O2 .text machine code must differ");
}

#[test]
fn opt_level_jit_execution_parity_all_features_and_run_main() {
    let src = indoc! {r#"
        package main

        import "std/os"

        #[link(name = "m")]
        extern "C" fn sqrt(x f64) f64

        extern "C" fn abs(x i32) i32

        var GlobalSeed int = 10

        type Base interface {
            fn Score(self) int
        }

        type Sub interface {
            Base
            fn Bonus(self) int
        }

        type Item struct {
            Val int
        }

        impl Base for Item {
            fn Score(self) int {
                return self.Val * 2
            }
        }

        impl Sub for Item {
            fn Bonus(self) int {
                return self.Val + 5
            }
        }

        fn Fib(n int) int {
            if n <= 1 {
                return n
            }
            return Fib(n - 1) + Fib(n - 2)
        }

        fn SumLoop(n int) int {
            arr := [4]int{1, 2, 3, 4}
            xs := make([]int, 0)
            i := 0
            for i < n {
                xs = append(xs, i + arr[i % 4])
                i = i + 1
            }
            total := 0
            for _, v := range xs {
                total = total + v
            }
            return total
        }

        fn ClosureCounter() int {
            acc := 10
            inc := fn(d int) int {
                acc = acc + d
                return acc
            }
            a := inc(5)
            b := inc(7)
            return a + b
        }

        fn IfaceDispatch() int {
            var s Sub = Item{Val: 6}
            var b Base = s
            return s.Bonus() + b.Score()
        }

        fn DeferRecover() int {
            res := 0
            func_inner := fn() {
                defer fn() {
                    match recover() {
                        Some(_) => { res = 42 }
                        None => { res = -1 }
                    }
                }()
                panic("boom")
            }
            func_inner()
            return res
        }

        fn GcSurvival() int {
            v := Item{Val: 33}
            p := &v
            gc()
            return p.Val
        }

        fn FfiCalc() int {
            a := int(abs(-19))
            b := int(sqrt(25.0))
            return a + b
        }

        fn main() int {
            GlobalSeed = GlobalSeed + len(os.Args())
            return GlobalSeed + Fib(8)
        }
    "#};

    let mut out = check_source("opt_parity.mink", src);
    assert!(
        !out.has_errors(),
        "unexpected errors:\n{}",
        out.render_diagnostics_plain()
    );

    for level in [OptLevel::O0, OptLevel::O1, OptLevel::O2, OptLevel::Os] {
        let opts = CodegenOptions {
            opt_level: level,
            debug_info: true,
            ..CodegenOptions::default()
        };
        let jit = out.compile_jit_with_options(&opts).unwrap_or_else(|| {
            panic!("JIT failed at {level}:\n{}", out.render_diagnostics_plain())
        });

        assert_eq!(jit.call_i64_1("Fib", 12), 144, "Fib at {level}");
        assert_eq!(jit.call_i64_1("SumLoop", 8), 48, "SumLoop at {level}");
        assert_eq!(
            jit.call_i64("ClosureCounter"),
            37,
            "ClosureCounter at {level}"
        );
        assert_eq!(
            jit.call_i64("IfaceDispatch"),
            23,
            "IfaceDispatch at {level}"
        );
        assert_eq!(jit.call_i64("DeferRecover"), 42, "DeferRecover at {level}");
        assert_eq!(jit.call_i64("GcSurvival"), 33, "GcSurvival at {level}");
        assert_eq!(jit.call_i64("FfiCalc"), 24, "FfiCalc at {level}");
    }

    // Verify `run_main_with_options` across all 4 opt levels with `os.Args()` + RAII cleanup.
    let _guard = ARGS_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    for level in [OptLevel::O0, OptLevel::O1, OptLevel::O2, OptLevel::Os] {
        let opts = CodegenOptions {
            opt_level: level,
            debug_info: true,
            ..CodegenOptions::default()
        };
        let exit = out
            .run_main_with_options(
                vec![
                    "mink_m3d_sentinel_prog".to_owned(),
                    "x".to_owned(),
                    "y".to_owned(),
                ],
                &opts,
            )
            .unwrap_or_else(|e| panic!("run_main_with_options failed at {level}: {e}"));
        // GlobalSeed (10) + len(args) (3) + Fib(8) (21) = 34
        assert_eq!(exit, 34, "run_main_with_options at {level}");
    }
    // Verify RAII `ProgramArgsGuard` cleared the custom `PROGRAM_ARGS` override cleanly
    // so `os.Args()` reverts to the process argv (no `"mink_m3d_sentinel_prog"` leaked).
    let mut after_out = check_source(
        "check_cleared_args.mink",
        r#"
            package main
            import "std/os"
            fn HasSentinel() int {
                args := os.Args()
                if len(args) > 0 && args[0] == "mink_m3d_sentinel_prog" {
                    return 1
                }
                return 0
            }
        "#,
    );
    let after_jit = after_out.compile_jit().unwrap();
    assert_eq!(after_jit.call_i64("HasSentinel"), 0);
}

#[test]
fn diag_jit_cross_target_e0319_snapshot() {
    let src = indoc! {r#"
        package main
        fn main() int {
            return 0
        }
    "#};
    let mut out = check_source("cross_jit.mink", src);
    assert!(!out.has_errors());

    let foreign_triple_str = if Triple::host().to_string() == "aarch64-unknown-linux-gnu" {
        "x86_64-unknown-linux-gnu"
    } else {
        "aarch64-unknown-linux-gnu"
    };
    let foreign = Triple::from_str(foreign_triple_str).unwrap();
    let opts = CodegenOptions {
        target: Some(foreign),
        ..CodegenOptions::default()
    };
    assert!(out.compile_jit_with_options(&opts).is_none());
    assert!(out.has_errors());
    let rendered = out.render_diagnostics_plain();
    assert!(rendered.contains("E0319"), "expected E0319:\n{rendered}");

    let normalized = rendered
        .replace(&Triple::host().to_string(), "<host-triple>")
        .replace(foreign_triple_str, "aarch64-unknown-linux-gnu");
    let snap = format_snapshot("diagnostics", src, &normalized);
    insta::with_settings!({ omit_expression => true }, {
        insta::assert_snapshot!("diag_jit_cross_target_e0319", snap);
    });
}

// ===========================================================================
// 2. Cross-Compilation (`--target`): All 4 Targets × debug_info × OptLevel
// ===========================================================================

#[test]
fn cross_target_aot_all_four_targets_with_and_without_debug_info() {
    let src = indoc! {r#"
        package main

        extern "C" fn abs(x i32) i32

        var Counter int = 7

        type Pair struct {
            A int
            B int
        }

        fn Work(n int) int {
            p := Pair{A: n, B: Counter}
            xs := make([]int, 0)
            xs = append(xs, p.A)
            xs = append(xs, p.B)
            res := 0
            defer fn() {
                match recover() {
                    Some(_) => { res = -1 }
                    None => {}
                }
            }()
            res = xs[0] + xs[1] + int(abs(-3))
            return res
        }

        fn main() int {
            return Work(5)
        }
    "#};

    let mut out = check_source("cross_prog.mink", src);
    assert!(
        !out.has_errors(),
        "unexpected errors:\n{}",
        out.render_diagnostics_plain()
    );

    let matrix = [
        (
            "x86_64-unknown-linux-gnu",
            BinaryFormat::Elf,
            Architecture::X86_64,
            true, // ELF emits `.eh_frame` when `debug_info: true`
        ),
        (
            "aarch64-unknown-linux-gnu",
            BinaryFormat::Elf,
            Architecture::Aarch64,
            true,
        ),
        (
            "aarch64-apple-darwin",
            BinaryFormat::MachO,
            Architecture::Aarch64,
            false, // Mach-O strictly gates off `unwind_info`
        ),
        (
            "x86_64-pc-windows-msvc",
            BinaryFormat::Coff,
            Architecture::X86_64,
            false, // Win64 COFF ignores SystemV `.eh_frame`
        ),
    ];

    for (triple_str, expected_fmt, expected_arch, expect_eh_frame) in matrix {
        let mut parse_diags = DiagnosticBag::new();
        let triple = parse_target_triple(triple_str, &mut parse_diags)
            .unwrap_or_else(|| panic!("target `{triple_str}` must be supported: {parse_diags:?}"));

        for opt_level in [OptLevel::O0, OptLevel::O2] {
            for debug_info in [true, false] {
                let opts = CodegenOptions {
                    opt_level,
                    target: Some(triple.clone()),
                    debug_info,
                    ..CodegenOptions::default()
                };
                let bytes = out
                    .compile_to_object_with_options(&opts)
                    .unwrap_or_else(|| {
                        panic!(
                            "AOT failed for {triple_str} {opt_level} debug={debug_info}:\n{}",
                            out.render_diagnostics_plain()
                        )
                    });

                let obj = object::File::parse(bytes.as_slice()).unwrap_or_else(|e| {
                    panic!("invalid object for {triple_str} {opt_level} debug={debug_info}: {e}")
                });
                assert_eq!(obj.format(), expected_fmt, "{triple_str}");
                assert_eq!(obj.architecture(), expected_arch, "{triple_str}");

                let defined: BTreeSet<String> = obj
                    .symbols()
                    .filter(|s| s.is_definition())
                    .filter_map(|s| {
                        s.name()
                            .ok()
                            .map(|n| normalize_obj_symbol(expected_fmt, n).to_owned())
                    })
                    .collect();
                let undefined: BTreeSet<String> = obj
                    .symbols()
                    .filter(|s| s.is_undefined())
                    .filter_map(|s| {
                        s.name()
                            .ok()
                            .map(|n| normalize_obj_symbol(expected_fmt, n).to_owned())
                    })
                    .collect();

                assert!(defined.contains("main"), "{triple_str} missing C main");
                assert!(
                    defined.contains("mink_fn_main"),
                    "{triple_str} missing mink_fn_main"
                );
                assert!(
                    defined.contains("mink_fn_Work"),
                    "{triple_str} missing mink_fn_Work"
                );
                assert!(
                    undefined.contains("abs"),
                    "{triple_str} missing extern `abs` import: {undefined:?}"
                );

                let main_relocs = object_fn_reloc_symbols(&obj, "main");
                let summary = inspect_dwarf_summary(&bytes);

                if debug_info {
                    assert!(
                        summary.has_any_debug_section,
                        "{triple_str} {opt_level} debug=true missing DWARF sections"
                    );
                    assert!(
                        summary.subprograms.contains("Work")
                            && summary.subprograms.contains("main"),
                        "{triple_str} {opt_level} missing DWARF subprograms: {:?}",
                        summary.subprograms
                    );
                    assert!(
                        summary.line_row_count > 0,
                        "{triple_str} {opt_level} missing .debug_line rows"
                    );
                    assert_eq!(
                        summary.has_eh_frame, expect_eh_frame,
                        "{triple_str} {opt_level} .eh_frame mismatch"
                    );
                    assert!(
                        main_relocs
                            .iter()
                            .any(|r| r == "mink_rt_register_debug_table"),
                        "{triple_str} {opt_level} main missing mink_rt_register_debug_table: {main_relocs:?}"
                    );
                } else {
                    assert!(
                        !summary.has_any_debug_section,
                        "{triple_str} {opt_level} debug=false leaked DWARF section"
                    );
                    assert!(
                        !summary.has_eh_frame,
                        "{triple_str} {opt_level} debug=false leaked .eh_frame"
                    );
                    assert!(
                        !main_relocs
                            .iter()
                            .any(|r| r == "mink_rt_register_debug_table"),
                        "{triple_str} {opt_level} debug=false leaked debug table registration"
                    );
                }
            }
        }
    }
}

#[test]
fn diag_invalid_target_triple_e0317_snapshot() {
    let mut bad_syntax_diags = DiagnosticBag::new();
    assert!(parse_target_triple("not-a-valid-triple", &mut bad_syntax_diags).is_none());
    let snap_e0317 = format_snapshot(
        "diagnostics",
        "target = \"not-a-valid-triple\"",
        &bad_syntax_diags.render_plain(&SourceMap::new()),
    );
    insta::with_settings!({ omit_expression => true }, {
        insta::assert_snapshot!("diag_invalid_target_triple_e0317", snap_e0317);
    });
}

#[test]
fn cross_target_panic_guards_and_e0318_snapshot() {
    let src = indoc! {r#"
        package main
        fn main() int { return 0 }
    "#};

    // 1. E0318 unsupported target snapshot (`wasm32-unknown-unknown` + `aarch64-pc-windows-msvc`).
    let mut unsupported_diags = DiagnosticBag::new();
    assert!(parse_target_triple("wasm32-unknown-unknown", &mut unsupported_diags).is_none());
    assert!(parse_target_triple("aarch64-pc-windows-msvc", &mut unsupported_diags).is_none());
    let snap_e0318 = format_snapshot(
        "diagnostics",
        "targets = [\"wasm32-unknown-unknown\", \"aarch64-pc-windows-msvc\"]",
        &unsupported_diags.render_plain(&SourceMap::new()),
    );
    insta::with_settings!({ omit_expression => true }, {
        insta::assert_snapshot!("diag_unsupported_target_triple_e0318", snap_e0318);
    });

    // 2. Direct CodegenOptions invocation on ALL Cranelift 0.139.1 panic-hazard triples
    //    must cleanly emit E0318 with zero panics.
    let panic_hazards = [
        "aarch64_be-unknown-linux-gnu",
        "arm64_32-apple-watchos",
        "aarch64-pc-windows-msvc",
        "s390x-ibm-zos",
        "s390x-unknown-linux-gnu",
        "wasm32-unknown-unknown",
        "i686-unknown-linux-gnu",
        "riscv64gc-apple-darwin",
    ];
    for raw in panic_hazards {
        let triple = Triple::from_str(raw).unwrap();
        let mut out = check_source("hazard.mink", src);
        let opts = CodegenOptions {
            target: Some(triple),
            ..CodegenOptions::default()
        };
        assert!(
            out.compile_to_object_with_options(&opts).is_none(),
            "expected `{raw}` to be rejected cleanly"
        );
        let rendered = out.render_diagnostics_plain();
        assert!(
            rendered.contains("E0318"),
            "expected E0318 for `{raw}`, got:\n{rendered}"
        );
    }
}

// ===========================================================================
// 3. Incremental Per-Package CGU `.o` Cache: Lifecycle, Soundness, Concurrency & Link
// ===========================================================================

#[test]
fn incremental_cgu_cache_full_lifecycle_and_partial_invalidation() {
    let cache = TempDir::new("cgu_lifecycle");

    let pkg_a_v1 = r#"
        package pkg_a
        fn SmallAdd(a int, b int) int {
            return a + b
        }
    "#;
    let pkg_b_v1 = r#"
        package pkg_b
        fn Keep(x int) int {
            return x * 3
        }
    "#;
    let main_v1 = r#"
        package main
        import "pkg_a"
        import "pkg_b"
        fn main() int {
            return pkg_a.SmallAdd(2, 3) + pkg_b.Keep(4)
        }
    "#;

    let base_opts =
        |opt_level: OptLevel, debug_info: bool, target: Option<Triple>| CodegenOptions {
            opt_level,
            target,
            debug_info,
            cache_dir: Some(cache.path().to_path_buf()),
            ..CodegenOptions::default()
        };

    // 1. Cold build (O0, debug=true)
    let mut out1 = check_packages(&[
        ("main.mink", main_v1),
        ("pkg_a/a.mink", pkg_a_v1),
        ("pkg_b/b.mink", pkg_b_v1),
    ]);
    assert!(!out1.has_errors(), "{}", out1.render_diagnostics_plain());
    let s1 = out1
        .compile_cached_objects(&base_opts(OptLevel::O0, true, None))
        .expect("cold cached build");
    assert_eq!(s1.hits, 0);
    assert_eq!(s1.misses, s1.cgu_count);
    assert!(
        s1.cgu_count >= 4,
        "expected pkg_a, pkg_b, root, entry; got {:?}",
        s1.cgus
    );
    for art in &s1.cgus {
        let bytes = fs::read(&art.path).expect("cached .o exists");
        object::File::parse(bytes.as_slice()).expect("valid cached .o");
    }
    assert_no_tmp_files(cache.path());

    // 2. Warm rebuild (identical inputs -> 100% cache hit)
    let mut out2 = check_packages(&[
        ("main.mink", main_v1),
        ("pkg_a/a.mink", pkg_a_v1),
        ("pkg_b/b.mink", pkg_b_v1),
    ]);
    let s2 = out2
        .compile_cached_objects(&base_opts(OptLevel::O0, true, None))
        .expect("warm cached build");
    assert_eq!(s2.hits, s2.cgu_count);
    assert_eq!(s2.misses, 0);
    assert_eq!(s2.object_paths, s1.object_paths);

    // 3. Edit ONLY `pkg_a` (body of 1-line small fn + brand-new struct & helper shifting whole-program IDs!)
    let pkg_a_v2 = r#"
        package pkg_a
        type ExtraBox struct {
            X int
            Y int
        }
        fn Helper(v int) int {
            b := ExtraBox{X: v, Y: 1}
            return b.X + b.Y
        }
        fn SmallAdd(a int, b int) int {
            return Helper(a + b)
        }
    "#;
    let mut out3 = check_packages(&[
        ("main.mink", main_v1),
        ("pkg_a/a.mink", pkg_a_v2),
        ("pkg_b/b.mink", pkg_b_v1),
    ]);
    assert!(!out3.has_errors(), "{}", out3.render_diagnostics_plain());
    let s3 = out3
        .compile_cached_objects(&base_opts(OptLevel::O0, true, None))
        .expect("partial rebuild");
    let hit_map: BTreeMap<&str, bool> = s3.cgus.iter().map(|c| (c.name.as_str(), c.hit)).collect();
    assert_eq!(
        hit_map.get("pkg_pkg_Ua"),
        Some(&false),
        "edited pkg_a must MISS: {hit_map:?}"
    );
    assert_eq!(
        hit_map.get("pkg_pkg_Ub"),
        Some(&true),
        "untouched pkg_b must HIT: {hit_map:?}"
    );
    assert_eq!(
        hit_map.get("root"),
        Some(&true),
        "caller root must HIT: {hit_map:?}"
    );
    assert_eq!(
        hit_map.get("entry"),
        Some(&true),
        "entry must HIT: {hit_map:?}"
    );

    // 4. Same small-fn body edit at O2 also preserves `pkg_b` & `root` as HITs!
    let mut out_o2_cold = check_packages(&[
        ("main.mink", main_v1),
        ("pkg_a/a.mink", pkg_a_v1),
        ("pkg_b/b.mink", pkg_b_v1),
    ]);
    let s_o2_cold = out_o2_cold
        .compile_cached_objects(&base_opts(OptLevel::O2, true, None))
        .expect("O2 cold");
    assert_eq!(s_o2_cold.hits, 0, "O0 -> O2 must isolate buckets");
    assert_eq!(s_o2_cold.misses, s_o2_cold.cgu_count);

    let mut out_o2_edit = check_packages(&[
        ("main.mink", main_v1),
        ("pkg_a/a.mink", pkg_a_v2),
        ("pkg_b/b.mink", pkg_b_v1),
    ]);
    let s_o2_edit = out_o2_edit
        .compile_cached_objects(&base_opts(OptLevel::O2, true, None))
        .expect("O2 partial edit");
    let o2_hits: BTreeMap<&str, bool> = s_o2_edit
        .cgus
        .iter()
        .map(|c| (c.name.as_str(), c.hit))
        .collect();
    assert_eq!(o2_hits.get("pkg_pkg_Ua"), Some(&false));
    assert_eq!(o2_hits.get("pkg_pkg_Ub"), Some(&true));
    assert_eq!(
        o2_hits.get("root"),
        Some(&true),
        "intra-pkg inlining keeps root HIT at O2"
    );

    // 5. Signature edit on `pkg_a.SmallAdd` invalidates BOTH `pkg_a` and caller `root`, while `pkg_b` STILL hits!
    let pkg_a_sig = r#"
        package pkg_a
        fn SmallAdd(a int, b int, c int) int {
            return a + b + c
        }
    "#;
    let main_sig = r#"
        package main
        import "pkg_a"
        import "pkg_b"
        fn main() int {
            return pkg_a.SmallAdd(2, 3, 5) + pkg_b.Keep(4)
        }
    "#;
    let mut out_sig = check_packages(&[
        ("main.mink", main_sig),
        ("pkg_a/a.mink", pkg_a_sig),
        ("pkg_b/b.mink", pkg_b_v1),
    ]);
    assert!(
        !out_sig.has_errors(),
        "{}",
        out_sig.render_diagnostics_plain()
    );
    let s_sig = out_sig
        .compile_cached_objects(&base_opts(OptLevel::O0, true, None))
        .expect("sig-change rebuild");
    let sig_hits: BTreeMap<&str, bool> = s_sig
        .cgus
        .iter()
        .map(|c| (c.name.as_str(), c.hit))
        .collect();
    assert_eq!(sig_hits.get("pkg_pkg_Ua"), Some(&false));
    assert_eq!(
        sig_hits.get("root"),
        Some(&false),
        "caller root must MISS on sig edit"
    );
    assert_eq!(
        sig_hits.get("pkg_pkg_Ub"),
        Some(&true),
        "untouched pkg_b must still HIT"
    );

    // 6. Debug-info & cross-target cache isolation in the SAME cache_dir
    let mut out_iso = check_packages(&[
        ("main.mink", main_v1),
        ("pkg_a/a.mink", pkg_a_v1),
        ("pkg_b/b.mink", pkg_b_v1),
    ]);
    let s_nodbg = out_iso
        .compile_cached_objects(&base_opts(OptLevel::O0, false, None))
        .expect("debug=false");
    assert_eq!(s_nodbg.hits, 0, "debug_info true -> false must miss");

    for (triple_str, fmt, arch) in [
        (
            "aarch64-unknown-linux-gnu",
            BinaryFormat::Elf,
            Architecture::Aarch64,
        ),
        (
            "aarch64-apple-darwin",
            BinaryFormat::MachO,
            Architecture::Aarch64,
        ),
        (
            "x86_64-pc-windows-msvc",
            BinaryFormat::Coff,
            Architecture::X86_64,
        ),
    ] {
        let t = Triple::from_str(triple_str).unwrap();
        let sc = out_iso
            .compile_cached_objects(&base_opts(OptLevel::O2, true, Some(t.clone())))
            .unwrap_or_else(|| panic!("cross cache cold failed for {triple_str}"));
        assert_eq!(sc.hits, 0, "{triple_str} cold must miss");
        assert_eq!(sc.misses, sc.cgu_count);
        for p in &sc.object_paths {
            let b = fs::read(p).unwrap();
            let obj = object::File::parse(b.as_slice()).unwrap();
            assert_eq!(obj.format(), fmt, "{triple_str}");
            assert_eq!(obj.architecture(), arch, "{triple_str}");
        }
        let sw = out_iso
            .compile_cached_objects(&base_opts(OptLevel::O2, true, Some(t)))
            .expect("cross cache warm");
        assert_eq!(sw.hits, sw.cgu_count, "{triple_str} warm must hit");
        assert_eq!(sw.misses, 0);
    }

    assert_no_tmp_files(cache.path());
}

#[test]
fn incremental_cgu_cache_gc_soundness_across_cgu_boundary() {
    let cache = TempDir::new("cgu_gc_soundness");
    let opts = CodegenOptions {
        opt_level: OptLevel::O2,
        debug_info: true,
        cache_dir: Some(cache.path().to_path_buf()),
        ..CodegenOptions::default()
    };

    let main_src = r#"
        package main
        import "util"
        type Holder struct {
            Tag int
        }
        fn main() int {
            val := Holder{Tag: 11}
            h := &val
            n := util.Work("hello")
            return h.Tag + n
        }
    "#;
    // Version 1: util.Work is completely pure (no allocations, no loops).
    let util_pure = r#"
        package util
        fn Work(s string) int {
            return len(s)
        }
    "#;
    // Version 2: util.Work allocates on GC heap and explicitly triggers GC!
    let util_alloc = r#"
        package util
        fn Work(s string) int {
            t := s + "_allocated"
            gc()
            return len(t)
        }
    "#;

    let mut out1 = check_packages(&[("main.mink", main_src), ("util/util.mink", util_pure)]);
    assert!(!out1.has_errors(), "{}", out1.render_diagnostics_plain());
    let s1 = out1.compile_cached_objects(&opts).expect("v1 cached build");
    let root_art = s1.cgus.iter().find(|c| c.name == "root").expect("root CGU");
    let root_bytes = fs::read(&root_art.path).unwrap();
    let root_obj = object::File::parse(root_bytes.as_slice()).unwrap();
    let main_relocs = object_fn_reloc_symbols(&root_obj, "mink_fn_main");
    assert!(
        main_relocs.iter().any(|r| r == "mink_rt_gc_push_frame"),
        "root CGU must conservatively root live heap ptr `h` across cross-CGU call to pure util.Work: {main_relocs:?}"
    );

    // Edit util.Work to allocate + gc(): root CGU stays a SAFE cache hit while pkg_util recompiles!
    let mut out2 = check_packages(&[("main.mink", main_src), ("util/util.mink", util_alloc)]);
    assert!(!out2.has_errors(), "{}", out2.render_diagnostics_plain());
    let s2 = out2.compile_cached_objects(&opts).expect("v2 cached build");
    let hits: BTreeMap<&str, bool> = s2.cgus.iter().map(|c| (c.name.as_str(), c.hit)).collect();
    assert_eq!(hits.get("pkg_util"), Some(&false));
    assert_eq!(
        hits.get("root"),
        Some(&true),
        "root stays safe cache HIT when util starts allocating"
    );

    // Link all cached CGUs against libmink_rt.a (never spawning the binary!).
    let rt_lib = find_runtime_staticlib().expect("libmink_rt.a must be built");
    let exe_path = cache.path().join("gc_boundary_exe");
    link_objects_with_options(&s2.object_paths, &exe_path, &rt_lib, &out2.link_options())
        .expect("multi-CGU link must succeed");
    assert!(fs::read(&exe_path).unwrap().starts_with(b"\x7fELF"));
}

#[test]
fn incremental_cgu_cache_full_feature_multi_cgu_link_and_dwarf() {
    let dir = TempDir::new("cgu_full_feature_link");
    let cache_dir = dir.path().join("cache");

    let pkg_a_src = r#"
        package pkg_a

        #[link(name = "m")]
        extern "C" fn sqrt(x f64) f64

        var GlobalCount int = 5
        var GlobalLabel string = "alpha"

        type Counter interface {
            fn Val(self) int
        }

        type RichCounter interface {
            Counter
            fn Scaled(self, k int) int
        }

        type Boxed struct {
            N int
        }

        impl Counter for Boxed {
            fn Val(self) int {
                return self.N + GlobalCount
            }
        }

        impl RichCounter for Boxed {
            fn Scaled(self, k int) int {
                return self.Val() * k
            }
        }

        fn ComputeA(x int) int {
            return x + int(sqrt(16.0)) + len(GlobalLabel)
        }

        fn AsyncBump(ch chan int, v int) {
            ch <- v + 1
        }
    "#;

    let pkg_b_src = r#"
        package pkg_b

        extern "C" fn abs(x i32) i32

        fn Identity[T](v T) T {
            return v
        }

        fn Transform(x int) int {
            return int(abs(-7)) + Identity[int](x)
        }
    "#;

    let main_src = r#"
        package main

        import "pkg_a"
        import "pkg_b"

        var MainClosure fn(int) int = fn(v int) int {
            return v + 2
        }

        fn main() int {
            f := pkg_a.ComputeA
            base := f(10) + pkg_b.Transform(3) + MainClosure(1)

            var rc pkg_a.RichCounter = pkg_a.Boxed{N: 4}
            var c pkg_a.Counter = rc
            iface_sum := rc.Scaled(2) + c.Val()

            ch := make(chan int, 2)
            go pkg_a.AsyncBump(ch, 5)
            go func_val := fn(dst chan int) {
                dst <- 9
            }
            _ = func_val
            go rc.Val()

            recovered := 0
            defer fn() {
                match recover() {
                    Some(_) => { recovered = 1 }
                    None => {}
                }
            }()

            return base + iface_sum + recovered
        }
    "#;

    // Fix closure syntax for `go` indirect spawn (clean Mink syntax).
    let main_src = main_src.replace(
        "go func_val := fn(dst chan int) {\n                dst <- 9\n            }\n            _ = func_val",
        "worker := fn(dst chan int) {\n                dst <- 9\n            }\n            go worker(ch)",
    );

    let mut out = check_packages(&[
        ("main.mink", &main_src),
        ("pkg_a/a.mink", pkg_a_src),
        ("pkg_b/b.mink", pkg_b_src),
    ]);
    assert!(
        !out.has_errors(),
        "unexpected compile errors:\n{}",
        out.render_diagnostics_plain()
    );

    let opts = CodegenOptions {
        opt_level: OptLevel::O2,
        debug_info: true,
        cache_dir: Some(cache_dir.clone()),
        ..CodegenOptions::default()
    };
    let stats = out.compile_cached_objects(&opts).unwrap_or_else(|| {
        panic!(
            "CGU cache build failed:\n{}",
            out.render_diagnostics_plain()
        )
    });

    assert!(stats.cgu_count >= 4, "expected >=4 CGUs: {:?}", stats.cgus);

    // Inspect EVERY CGU `.o`:
    // - ZERO duplicate global/Export symbol definitions across CGUs!
    // - Every non-entry CGU with functions exports `__mink_debug_table_<cgu_id>` & has DWARF rows.
    // - `entry` CGU registers debug tables via `mink_rt_register_debug_table`.
    let mut global_exports: HashMap<String, String> = HashMap::new();
    let mut expected_debug_tables: BTreeSet<String> = BTreeSet::new();

    for art in &stats.cgus {
        let bytes = fs::read(&art.path).expect("cached .o readable");
        let obj = object::File::parse(bytes.as_slice()).expect("valid ELF .o");
        let fmt = obj.format();

        for sym in obj.symbols() {
            if sym.is_definition() && sym.is_global() {
                let name = normalize_obj_symbol(fmt, sym.name().unwrap()).to_owned();
                if let Some(prev) = global_exports.insert(name.clone(), art.name.clone()) {
                    panic!(
                        "duplicate global symbol `{name}` exported by both `{prev}` and `{}`",
                        art.name
                    );
                }
            }
        }

        let summary = inspect_dwarf_summary(&bytes);
        if art.name != "entry" {
            let expected_sym = format!("__mink_debug_table_{}", art.name);
            assert!(
                global_exports.contains_key(&expected_sym),
                "CGU `{}` missing exported debug table `{expected_sym}`",
                art.name
            );
            expected_debug_tables.insert(expected_sym);
            assert!(
                summary.line_row_count > 0,
                "CGU `{}` missing DWARF .debug_line rows",
                art.name
            );
        } else {
            let main_relocs = object_fn_reloc_symbols(&obj, "main");
            let reg_count = main_relocs
                .iter()
                .filter(|r| r.as_str() == "mink_rt_register_debug_table")
                .count();
            assert!(
                reg_count >= expected_debug_tables.len(),
                "entry `main` must register every non-empty CGU debug table (got {reg_count}, expected >= {}): {main_relocs:?}",
                expected_debug_tables.len()
            );
        }
    }

    // Link ALL cached CGU `.o` files against `libmink_rt.a` into a real native ELF binary
    // (NEVER spawning the compiled executable!).
    let rt_lib = find_runtime_staticlib().expect("libmink_rt.a must be built");
    let exe_path = dir.path().join("full_feature_multi_cgu");
    let link_opts = out.link_options_with_codegen(&opts);
    link_objects_with_options(&stats.object_paths, &exe_path, &rt_lib, &link_opts)
        .expect("multi-CGU link must succeed with zero undefined/duplicate symbols");

    let exe_bytes = fs::read(&exe_path).expect("linked binary readable");
    assert!(
        exe_bytes.starts_with(b"\x7fELF"),
        "expected valid ELF binary"
    );

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = fs::metadata(&exe_path).unwrap().permissions().mode();
        assert_ne!(
            mode & 0o111,
            0,
            "linked binary must have executable bit set"
        );
    }

    let linked_elf = object::File::parse(exe_bytes.as_slice()).expect("linked ELF parses cleanly");
    let linked_defined: BTreeSet<String> = linked_elf
        .symbols()
        .filter(|s| s.is_definition())
        .filter_map(|s| s.name().ok().map(str::to_owned))
        .collect();
    assert!(linked_defined.contains("main"));
    assert!(linked_defined.contains("mink_fn_main"));
    assert!(linked_defined.contains("mink_fn___pkg_pkg_Ua__ComputeA"));
    assert!(linked_defined.contains("mink_fn___pkg_pkg_Ub__Transform"));
    assert_no_tmp_files(&cache_dir);
}

#[test]
fn incremental_cgu_cache_concurrent_4_threads_atomic_safety() {
    let dir = TempDir::new("cgu_concurrent_4t");
    let cache_dir = Arc::new(dir.path().join("shared_cache"));
    let barrier = Arc::new(Barrier::new(4));

    let handles: Vec<_> = (0..4)
        .map(|_| {
            let cache_dir = Arc::clone(&cache_dir);
            let barrier = Arc::clone(&barrier);
            std::thread::spawn(move || {
                let mut out = check_packages(&[
                    (
                        "main.mink",
                        r#"
                            package main
                            import "util"
                            fn main() int { return util.Mul(6, 7) }
                        "#,
                    ),
                    (
                        "util/util.mink",
                        r#"
                            package util
                            fn Mul(a int, b int) int { return a * b }
                        "#,
                    ),
                ]);
                assert!(!out.has_errors());
                let opts = CodegenOptions {
                    opt_level: OptLevel::O2,
                    debug_info: true,
                    cache_dir: Some((*cache_dir).clone()),
                    ..CodegenOptions::default()
                };
                barrier.wait();
                out.compile_cached_objects(&opts)
                    .unwrap_or_else(|| panic!("thread failed:\n{}", out.render_diagnostics_plain()))
            })
        })
        .collect();

    let results: Vec<_> = handles.into_iter().map(|h| h.join().unwrap()).collect();
    for res in &results[1..] {
        assert_eq!(res.object_paths, results[0].object_paths);
    }
    for p in &results[0].object_paths {
        let bytes = fs::read(p).expect("cached .o exists");
        object::File::parse(bytes.as_slice()).expect("valid ELF after concurrent publish");
    }
    assert_no_tmp_files(&cache_dir);
}

#[test]
fn diag_cache_missing_dir_e0320_snapshot() {
    let src = indoc! {r#"
        package main
        fn main() int {
            return 0
        }
    "#};
    let mut out = check_source("missing_cache_dir.mink", src);
    assert!(!out.has_errors());

    let opts = CodegenOptions {
        cache_dir: None,
        ..CodegenOptions::default()
    };
    assert!(out.compile_cached_objects(&opts).is_none());
    let rendered = out.render_diagnostics_plain();
    assert!(rendered.contains("E0320"), "expected E0320:\n{rendered}");

    let snap = format_snapshot("diagnostics", src, &rendered);
    insta::with_settings!({ omit_expression => true }, {
        insta::assert_snapshot!("diag_cache_missing_dir_e0320", snap);
    });
}

#[test]
fn incremental_cgu_cache_validates_extern_funcs_before_hits() {
    let dir = TempDir::new("cgu_extern_guard");
    let opts = CodegenOptions {
        opt_level: OptLevel::O0,
        debug_info: true,
        cache_dir: Some(dir.path().to_path_buf()),
        ..CodegenOptions::default()
    };

    // Warm up `util` CGU in cache first.
    let util_src = r#"
        package util
        fn OkVal() int { return 7 }
    "#;
    let mut warm = check_packages(&[
        (
            "main.mink",
            r#"
                package main
                import "util"
                fn main() int { return util.OkVal() }
            "#,
        ),
        ("util/util.mink", util_src),
    ]);
    assert!(warm.compile_cached_objects(&opts).is_some());

    // Now add a reserved-symbol `extern "C"` declaration: cache MUST NOT bypass `E0313`.
    let mut bad = check_packages(&[
        (
            "main.mink",
            r#"
                package main
                import "util"
                extern "C" fn mink_rt_alloc(n int) int
                fn main() int { return util.OkVal() + mink_rt_alloc(8) }
            "#,
        ),
        ("util/util.mink", util_src),
    ]);
    assert!(bad.compile_cached_objects(&opts).is_none());
    let rendered = bad.render_diagnostics_plain();
    assert!(
        rendered.contains("E0313"),
        "expected up-front E0313 reserved-symbol rejection:\n{rendered}"
    );
}

#[test]
fn incremental_cgu_cache_rejects_vtable_reserved_symbol_e0313() {
    let dir = TempDir::new("cgu_vtable_e0313");
    let opts = CodegenOptions {
        opt_level: OptLevel::O0,
        debug_info: true,
        cache_dir: Some(dir.path().to_path_buf()),
        ..CodegenOptions::default()
    };

    let util_src = r#"
        package util

        type Greeter interface {
            fn Greet(self) int
        }

        type Bot struct {
            Id int
        }

        impl Greeter for Bot {
            fn Greet(self) int { return self.Id }
        }
    "#;

    // Warm up `util` CGU in cache first so we also verify warm-cache rejection.
    let mut warm = check_packages(&[
        (
            "main.mink",
            r#"
                package main
                import "util"
                fn main() int {
                    var g util.Greeter = util.Bot{Id: 1}
                    return g.Greet()
                }
            "#,
        ),
        ("util/util.mink", util_src),
    ]);
    assert!(
        warm.compile_cached_objects(&opts).is_some(),
        "warm build failed:\n{}",
        warm.render_diagnostics_plain()
    );

    // Attempt to bind an `extern "C"` function to a `__vtable_*` symbol.
    let bad_main = r#"
        package main
        import "util"

        #[link_name = "__vtable___pkg_util__Greeter____pkg_util__Bot"]
        extern "C" fn hijack() int

        fn main() int {
            var g util.Greeter = util.Bot{Id: 1}
            return g.Greet() + hijack()
        }
    "#;

    // Single-object AOT MUST reject with E0313.
    let mut single = check_packages(&[("main.mink", bad_main), ("util/util.mink", util_src)]);
    assert!(!single.has_errors());
    assert!(
        single
            .compile_to_object_with_options(&CodegenOptions::default())
            .is_none(),
        "single-object AOT must reject `__vtable_*` extern symbol"
    );
    let single_diag = single.render_diagnostics_plain();
    assert!(
        single_diag.contains("E0313"),
        "expected E0313 in single-object AOT:\n{single_diag}"
    );

    // Multi-CGU cached AOT MUST also reject with E0313 (never linking a call into `.rodata`!).
    let mut cached = check_packages(&[("main.mink", bad_main), ("util/util.mink", util_src)]);
    assert!(!cached.has_errors());
    assert!(
        cached.compile_cached_objects(&opts).is_none(),
        "multi-CGU cache mode must reject `__vtable_*` extern symbol"
    );
    let cached_diag = cached.render_diagnostics_plain();
    assert!(
        cached_diag.contains("E0313"),
        "expected E0313 in multi-CGU cache mode:\n{cached_diag}"
    );
}

#[test]
fn incremental_cgu_cache_closures_and_defer_recover_no_false_invalidation() {
    let dir = TempDir::new("cgu_closures_stable");
    let cache_dir = dir.path().join("cache");
    let opts = CodegenOptions {
        opt_level: OptLevel::O2,
        debug_info: true,
        cache_dir: Some(cache_dir.clone()),
        ..CodegenOptions::default()
    };

    let pkg_b_src = r#"
        package pkg_b

        var Inc fn(int) int = fn(x int) int {
            return x + 1
        }

        fn MakeAdder(n int) fn(int) int {
            return fn(x int) int {
                return x + n
            }
        }

        fn MakeNested(a int) fn(int) fn(int) int {
            return fn(b int) fn(int) int {
                return fn(c int) int {
                    return a + b + c
                }
            }
        }

        fn SafeRecover(x int) int {
            out := x
            defer fn() {
                match recover() {
                    Some(_) => { out = -1 }
                    None => {}
                }
            }()
            return out + 2
        }

        fn WrapGeneric[T](v T) fn() T {
            return fn() T {
                return v
            }
        }

        fn RunAll(x int) int {
            add := MakeAdder(10)
            nested := MakeNested(1)(2)
            gen := WrapGeneric[int](5)
            return Inc(x) + add(x) + nested(x) + SafeRecover(x) + gen()
        }
    "#;

    let main_v1 = r#"
        package main
        import "pkg_b"
        fn main() int {
            return pkg_b.RunAll(3)
        }
    "#;

    // Adding unrelated functions to `main` shifts whole-program `FuncId`s for every closure in `pkg_b`.
    let main_v2 = r#"
        package main
        import "pkg_b"
        fn ExtraOne() int { return 1 }
        fn ExtraTwo() int { return 2 }
        fn ExtraThree() int { return 3 }
        fn main() int {
            return pkg_b.RunAll(3) + ExtraOne() + ExtraTwo() + ExtraThree()
        }
    "#;

    let mut out1 = check_packages(&[("main.mink", main_v1), ("pkg_b/b.mink", pkg_b_src)]);
    assert!(!out1.has_errors(), "{}", out1.render_diagnostics_plain());
    let s1 = out1.compile_cached_objects(&opts).unwrap_or_else(|| {
        panic!("v1 build failed:\n{}", out1.render_diagnostics_plain());
    });
    let pkg_b_v1 = s1
        .cgus
        .iter()
        .find(|c| c.name == "pkg_pkg_Ub")
        .expect("pkg_b CGU");
    assert!(!pkg_b_v1.hit, "cold build must be a miss");

    // Verify canonical 0-based closure symbols and DWARF subprogram names in `pkg_b`'s CGU `.o`.
    let b_bytes = fs::read(&pkg_b_v1.path).unwrap();
    let b_obj = object::File::parse(b_bytes.as_slice()).unwrap();
    let b_defined: BTreeSet<String> = b_obj
        .symbols()
        .filter(|s| s.is_definition() && s.is_global())
        .filter_map(|s| s.name().ok().map(str::to_owned))
        .collect();
    for expected in [
        "mink_fn___global_pkg_pkg_Ub__Inc__closure_0",
        "mink_fn___pkg_pkg_Ub__MakeAdder__closure_0",
        "mink_fn___pkg_pkg_Ub__MakeNested__closure_0",
        "mink_fn___pkg_pkg_Ub__MakeNested__closure_1",
        "mink_fn___pkg_pkg_Ub__SafeRecover__closure_0",
    ] {
        assert!(
            b_defined.contains(expected),
            "expected canonical closure symbol `{expected}` in {b_defined:?}"
        );
    }
    let b_dwarf = inspect_dwarf_summary(&b_bytes);
    assert!(
        b_dwarf
            .subprograms
            .contains("__pkg_pkg_Ub__MakeAdder__closure_0")
    );
    assert!(
        b_dwarf
            .subprograms
            .contains("__pkg_pkg_Ub__SafeRecover__closure_0")
    );

    let entry_v1 = s1
        .cgus
        .iter()
        .find(|c| c.name == "entry")
        .expect("entry CGU v1");
    let e_bytes = fs::read(&entry_v1.path).unwrap();
    let e_obj = object::File::parse(e_bytes.as_slice()).unwrap();
    let e_defined: BTreeSet<String> = e_obj
        .symbols()
        .filter(|s| s.is_definition() && s.is_global())
        .filter_map(|s| s.name().ok().map(str::to_owned))
        .collect();
    assert!(
        e_defined.contains("mink_fn___pkg_pkg_Ub__WrapGeneric__closure_0__int"),
        "expected canonical generic closure symbol in entry CGU: {e_defined:?}"
    );

    // Rebuild with extra functions in `main`: untouched `pkg_b` AND `entry` MUST be cache HITs!
    let mut out2 = check_packages(&[("main.mink", main_v2), ("pkg_b/b.mink", pkg_b_src)]);
    assert!(!out2.has_errors(), "{}", out2.render_diagnostics_plain());
    let s2 = out2.compile_cached_objects(&opts).unwrap_or_else(|| {
        panic!("v2 build failed:\n{}", out2.render_diagnostics_plain());
    });
    let pkg_b_v2 = s2
        .cgus
        .iter()
        .find(|c| c.name == "pkg_pkg_Ub")
        .expect("pkg_b CGU v2");
    assert!(
        pkg_b_v2.hit,
        "untouched pkg_b with closures & defer recover must stay cache HIT when main adds functions (v1={}, v2={})",
        pkg_b_v1.hash, pkg_b_v2.hash
    );
    assert_eq!(pkg_b_v1.hash, pkg_b_v2.hash);

    let entry_v2 = s2
        .cgus
        .iter()
        .find(|c| c.name == "entry")
        .expect("entry CGU v2");
    assert!(
        entry_v2.hit,
        "entry CGU (with global-init & generic closures) must stay cache HIT when main adds unrelated functions (v1={}, v2={})",
        entry_v1.hash, entry_v2.hash
    );
    assert_eq!(entry_v1.hash, entry_v2.hash);

    // Real multi-CGU native ELF link using cached `pkg_b.o` + rebuilt `root.o`/`entry.o`.
    let rt_lib = find_runtime_staticlib().expect("libmink_rt.a must be built");
    let exe_path = dir.path().join("closures_multi_cgu");
    link_objects_with_options(&s2.object_paths, &exe_path, &rt_lib, &out2.link_options())
        .expect("multi-CGU link with cached closure CGU must succeed");
    assert!(fs::read(&exe_path).unwrap().starts_with(b"\x7fELF"));
    assert_no_tmp_files(&cache_dir);
}

#[test]
fn incremental_cgu_cache_extern_fn_value_no_false_invalidation() {
    let dir = TempDir::new("cgu_extern_fn_val_stable");
    let cache_dir = dir.path().join("cache");
    let opts = CodegenOptions {
        opt_level: OptLevel::O0,
        debug_info: true,
        cache_dir: Some(cache_dir.clone()),
        ..CodegenOptions::default()
    };

    let pkg_b_src = r#"
        package pkg_b

        extern "C" fn abs(x i32) i32

        fn UseAbsVal(x i32) int {
            f := abs
            go abs(-4)
            return int(f(x))
        }
    "#;

    let pkg_a_v1 = r#"
        package pkg_a
        fn Work() int { return 1 }
    "#;
    let pkg_a_v2 = r#"
        package pkg_a
        extern "C" fn labs(x i64) i64
        fn Work() int { return int(labs(-10)) }
    "#;

    let main_src = r#"
        package main
        import "pkg_a"
        import "pkg_b"
        fn main() int { return pkg_a.Work() + pkg_b.UseAbsVal(-9) }
    "#;

    let mut out1 = check_packages(&[
        ("main.mink", main_src),
        ("pkg_a/a.mink", pkg_a_v1),
        ("pkg_b/b.mink", pkg_b_src),
    ]);
    assert!(!out1.has_errors(), "{}", out1.render_diagnostics_plain());
    let s1 = out1.compile_cached_objects(&opts).expect("v1 build");
    let pkg_b_v1 = s1
        .cgus
        .iter()
        .find(|c| c.name == "pkg_pkg_Ub")
        .expect("pkg_b CGU");

    let mut out2 = check_packages(&[
        ("main.mink", main_src),
        ("pkg_a/a.mink", pkg_a_v2),
        ("pkg_b/b.mink", pkg_b_src),
    ]);
    assert!(!out2.has_errors(), "{}", out2.render_diagnostics_plain());
    let s2 = out2.compile_cached_objects(&opts).expect("v2 build");
    let pkg_b_v2 = s2
        .cgus
        .iter()
        .find(|c| c.name == "pkg_pkg_Ub")
        .expect("pkg_b CGU v2");
    assert!(
        pkg_b_v2.hit,
        "untouched pkg_b with `f := abs` must stay cache HIT when pkg_a adds unrelated `extern \"C\"` fn (v1={}, v2={})",
        pkg_b_v1.hash, pkg_b_v2.hash
    );
    assert_eq!(pkg_b_v1.hash, pkg_b_v2.hash);

    let rt_lib = find_runtime_staticlib().expect("libmink_rt.a must be built");
    let exe_path = dir.path().join("extern_fn_val_multi_cgu");
    link_objects_with_options(&s2.object_paths, &exe_path, &rt_lib, &out2.link_options())
        .expect("multi-CGU link with cached extern fn value CGU must succeed");
    assert!(fs::read(&exe_path).unwrap().starts_with(b"\x7fELF"));
}

#[test]
fn incremental_cgu_cache_blank_global_no_false_invalidation() {
    let dir = TempDir::new("cgu_blank_global_stable");
    let cache_dir = dir.path().join("cache");
    let opts = CodegenOptions {
        opt_level: OptLevel::O0,
        debug_info: true,
        cache_dir: Some(cache_dir),
        ..CodegenOptions::default()
    };

    let pkg_b_src = r#"
        package pkg_b
        var _ int = 1
        var _ int = 2
        fn Val() int { return 42 }
    "#;
    let pkg_a_v1 = r#"
        package pkg_a
        fn A() int { return 5 }
    "#;
    let pkg_a_v2 = r#"
        package pkg_a
        var AG int = 9
        var _ int = 10
        fn A() int { return AG }
    "#;
    let main_src = r#"
        package main
        import "pkg_a"
        import "pkg_b"
        fn main() int { return pkg_a.A() + pkg_b.Val() }
    "#;

    let mut out1 = check_packages(&[
        ("main.mink", main_src),
        ("pkg_a/a.mink", pkg_a_v1),
        ("pkg_b/b.mink", pkg_b_src),
    ]);
    assert!(!out1.has_errors(), "{}", out1.render_diagnostics_plain());
    let s1 = out1.compile_cached_objects(&opts).expect("v1 build");
    let pkg_b_v1 = s1
        .cgus
        .iter()
        .find(|c| c.name == "pkg_pkg_Ub")
        .expect("pkg_b CGU");

    let mut out2 = check_packages(&[
        ("main.mink", main_src),
        ("pkg_a/a.mink", pkg_a_v2),
        ("pkg_b/b.mink", pkg_b_src),
    ]);
    assert!(!out2.has_errors(), "{}", out2.render_diagnostics_plain());
    let s2 = out2.compile_cached_objects(&opts).expect("v2 build");
    let pkg_b_v2 = s2
        .cgus
        .iter()
        .find(|c| c.name == "pkg_pkg_Ub")
        .expect("pkg_b CGU v2");
    assert!(
        pkg_b_v2.hit,
        "untouched pkg_b with `var _ int` must stay cache HIT when pkg_a adds globals (v1={}, v2={})",
        pkg_b_v1.hash, pkg_b_v2.hash
    );
    assert_eq!(pkg_b_v1.hash, pkg_b_v2.hash);

    let rt_lib = find_runtime_staticlib().expect("libmink_rt.a must be built");
    let exe_path = dir.path().join("blank_global_multi_cgu");
    link_objects_with_options(&s2.object_paths, &exe_path, &rt_lib, &out2.link_options())
        .expect("multi-CGU link with cached blank globals must succeed");
    assert!(fs::read(&exe_path).unwrap().starts_with(b"\x7fELF"));
}

#[test]
fn incremental_cgu_cache_mono_disambig_collision_no_false_invalidation() {
    let dir = TempDir::new("cgu_mono_disambig_stable");
    let cache_dir = dir.path().join("cache");
    let opts = CodegenOptions {
        opt_level: OptLevel::O0,
        debug_info: true,
        cache_dir: Some(cache_dir),
        ..CodegenOptions::default()
    };

    let pkg_b_src = r#"
        package pkg_b

        type Foo struct {
            X int
        }

        impl Foo {
            fn Bar(self) int { return self.X }
        }

        fn Foo__Bar() int { return 7 }

        fn CallBoth() int {
            f := Foo{X: 3}
            return f.Bar() + Foo__Bar()
        }
    "#;
    let pkg_a_v1 = r#"
        package pkg_a
        fn A1() int { return 1 }
    "#;
    let pkg_a_v2 = r#"
        package pkg_a
        fn A1() int { return 1 }
        fn A2() int { return 2 }
        fn A3() int { return 3 }
    "#;
    let main_src = r#"
        package main
        import "pkg_a"
        import "pkg_b"
        fn main() int { return pkg_a.A1() + pkg_b.CallBoth() }
    "#;

    let mut out1 = check_packages(&[
        ("main.mink", main_src),
        ("pkg_a/a.mink", pkg_a_v1),
        ("pkg_b/b.mink", pkg_b_src),
    ]);
    assert!(!out1.has_errors(), "{}", out1.render_diagnostics_plain());
    let s1 = out1.compile_cached_objects(&opts).expect("v1 build");
    let pkg_b_v1 = s1
        .cgus
        .iter()
        .find(|c| c.name == "pkg_pkg_Ub")
        .expect("pkg_b CGU");

    let mut out2 = check_packages(&[
        ("main.mink", main_src),
        ("pkg_a/a.mink", pkg_a_v2),
        ("pkg_b/b.mink", pkg_b_src),
    ]);
    assert!(!out2.has_errors(), "{}", out2.render_diagnostics_plain());
    let s2 = out2.compile_cached_objects(&opts).expect("v2 build");
    let pkg_b_v2 = s2
        .cgus
        .iter()
        .find(|c| c.name == "pkg_pkg_Ub")
        .expect("pkg_b CGU v2");
    assert!(
        pkg_b_v2.hit,
        "untouched pkg_b with colliding Foo.Bar + Foo__Bar must stay cache HIT when pkg_a adds functions (v1={}, v2={})",
        pkg_b_v1.hash, pkg_b_v2.hash
    );
    assert_eq!(pkg_b_v1.hash, pkg_b_v2.hash);

    let rt_lib = find_runtime_staticlib().expect("libmink_rt.a must be built");
    let exe_path = dir.path().join("mono_disambig_multi_cgu");
    link_objects_with_options(&s2.object_paths, &exe_path, &rt_lib, &out2.link_options())
        .expect("multi-CGU link with cached disambiguated symbols must succeed");
    assert!(fs::read(&exe_path).unwrap().starts_with(b"\x7fELF"));
}
