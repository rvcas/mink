use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::path::PathBuf;
use std::str::FromStr;
use std::sync::atomic::{AtomicI64, AtomicU64, Ordering};
use std::sync::{Arc, Barrier};

use gimli::{AttributeValue, DwarfSections, EndianSlice, RunTimeEndian};
use mink_codegen::{JitProgram, LinkOptions, link_executable_with_options};
use mink_mir::{Terminator, assert_package_spans_valid, optimize_package};
use mink_sema::Storage;
use mink_test_support::{
    compile_jit_from_packages, compile_jit_from_source, format_snapshot, indoc::indoc, insta,
    snapshot_ast, snapshot_diag, snapshot_mir,
};
use object::{BinaryFormat, Object, ObjectSection, ObjectSymbol, RelocationTarget, SymbolKind};
use target_lexicon::Triple;

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

fn unique_temp_path(label: &str) -> PathBuf {
    let n = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!("mink_m3c_{}_{}_{}", std::process::id(), label, n))
}

fn compile_jit_with_extra(source: &str, extra: &[(&str, *const u8)]) -> JitProgram {
    let mut out = mink_driver::check_source("test.mink", source);
    assert!(
        !out.has_errors(),
        "unexpected compile errors:\n{}",
        out.render_diagnostics_plain()
    );
    let mir = out.mir.as_mut().expect("MIR missing");
    JitProgram::compile_with_symbols_and_sources(
        mir,
        extra,
        Some(&out.sources),
        &mut out.diagnostics,
    )
    .unwrap_or_else(|| {
        panic!(
            "JIT compilation failed:\n{}",
            out.render_diagnostics_plain()
        )
    })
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

fn inspect_dwarf_subprograms_and_lines(
    bytes: &[u8],
) -> (Vec<String>, BTreeMap<String, BTreeSet<u64>>) {
    let obj_file = object::File::parse(bytes).expect("valid object file");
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
                        0u64
                    } else {
                        *sym_addrs.get(&sym_idx).unwrap_or(&0)
                    }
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

    let dwarf_sections = DwarfSections::load(load_section).expect("load DWARF sections");
    let dwarf = dwarf_sections.borrow(|sec| EndianSlice::new(sec.as_slice(), endian));
    let mut units = dwarf.units();
    let header = units
        .next()
        .expect("parse unit header")
        .expect("expected compile unit");
    let unit = dwarf.unit(header).expect("parse unit");

    let mut lines_by_file: BTreeMap<String, BTreeSet<u64>> = BTreeMap::new();
    if let Some(program) = unit.line_program.clone() {
        let lp_header = program.header().clone();
        let mut rows = program.rows();
        while let Some((_hdr, row)) = rows.next_row().expect("next line row") {
            if row.end_sequence() {
                continue;
            }
            let Some(line) = row.line() else { continue };
            let fname = lp_header
                .file(row.file_index())
                .and_then(|f| dwarf.attr_string(&unit, f.path_name()).ok())
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_else(|| "<unknown>".to_owned());
            lines_by_file.entry(fname).or_default().insert(line.get());
        }
    }

    let mut subprograms = Vec::new();
    let mut entries = unit.entries();
    while let Some(entry) = entries.next_dfs().expect("next DIE") {
        if entry.tag() == gimli::DW_TAG_subprogram
            && let Some(attr) = entry.attr_value(gimli::DW_AT_name)
        {
            if let Ok(s) = dwarf.attr_string(&unit, attr) {
                subprograms.push(s.to_string_lossy().into_owned());
            } else if let AttributeValue::String(bytes) = attr {
                subprograms.push(String::from_utf8_lossy(bytes.slice()).into_owned());
            }
        }
    }
    (subprograms, lines_by_file)
}

// ============================================================================
// 1. AST, MIR, and Diagnostic Snapshots (insta + indoc, omit_expression => true)
// ============================================================================

#[test]
fn ast_extern_c_declarations_and_blocks() {
    snapshot_ast!(
        "ast_extern_c_declarations_and_blocks",
        r#"
        package ffi

        #[link(name = "m")]
        extern "C" fn sqrt(x f64) f64

        #[link(name = "c")]
        extern "C" {
            #[link_name = "strlen"]
            fn CStrlen(s *u8) uint
            fn free(p *u8)
        }

        #[link(name = "m")]
        extern "C" {}
        "#
    );
}

#[test]
fn mir_extern_c_block_and_call_extern() {
    snapshot_mir!(
        "mir_extern_c_block_and_call_extern",
        r#"
        package main

        #[link(name = "m")]
        extern "C" fn sqrt(x f64) f64

        #[link(name = "definitely_unused_lib")]
        extern "C" fn unused_fn(x i32) i32

        #[link(name = "c")]
        extern "C" {
            #[link_name = "abs"]
            fn CAbs(x i32) i32
        }

        fn Compute(v f64, n i32) f64 {
            a := CAbs(n)
            return sqrt(v) + f64(a)
        }
        "#
    );
}

#[test]
fn diag_parser_extern_malformed() {
    snapshot_diag!(
        "diag_parser_extern_malformed",
        r#"
        package main

        extern "stdcall" fn bad_abi()
        extern "C" fn has_body(x i32) i32 {
            return x
        }
        extern "C" fn is_generic[T](x T) T
        extern "C" fn is_variadic(xs ...int)
        #[link(name = "-evil")]
        extern "C" fn bad_flag()
        #[link(name = "m")]
        fn Normal() {}
        "#
    );
}

#[test]
fn diag_sema_by_value_struct() {
    snapshot_diag!(
        "diag_sema_by_value_struct",
        r#"
        package main

        type Point struct {
            X i32
            Y i32
        }

        extern "C" fn take_point(p Point) i32
        extern "C" fn make_point() Point
        "#
    );
}

#[test]
fn diag_sema_non_ffi_types() {
    snapshot_diag!(
        "diag_sema_non_ffi_types",
        r#"
        package main

        type Point struct { X i32 }
        type WrapPoint Point
        type Color enum { Red; Blue(i32) }
        type Reader interface { fn Read(self) i32 }

        extern "C" fn f_str(s string)
        extern "C" fn f_slice(b []u8)
        extern "C" fn f_arr(a [4]u8)
        extern "C" fn f_map(m map[int]int)
        extern "C" fn f_chan(c chan int)
        extern "C" fn f_enum(e Color)
        extern "C" fn f_opt(o Option[int])
        extern "C" fn f_res(r Result[int, string])
        extern "C" fn f_iface(r Reader)
        extern "C" fn f_tuple(t (int, int))
        extern "C" fn f_fn(cb fn(int) int)
        extern "C" fn f_unit(u ())
        extern "C" fn f_wrap_struct(w WrapPoint)
        extern "C" fn f_ast(a Ast)
        extern "C" fn f_ast_ptr(a *Ast)
        "#
    );
}

#[test]
fn diag_sema_macro_purity_extern_c() {
    snapshot_diag!(
        "diag_sema_macro_purity_extern_c",
        r#"
        package main

        extern "C" fn abs(x i32) i32

        macro Impure() Ast {
            _ = abs(-1)
            return ast_parse_expr("1")
        }

        fn main() int {
            return Impure!()
        }
        "#
    );
}

#[test]
fn diag_sema_conflicting_c_signatures() {
    snapshot_diag!(
        "diag_sema_conflicting_c_signatures",
        r#"
        package main

        #[link_name = "foo"]
        extern "C" fn FooI8(x i8) i32

        #[link_name = "foo"]
        extern "C" fn FooU8(x u8) i32
        "#
    );
}

#[test]
fn diag_codegen_reserved_symbol() {
    let src = indoc! {r#"
        package main

        extern "C" fn mink_rt_gc_enter_syscall(x i32) i32
        extern "C" {
            #[link_name = "main"]
            fn CMain(x i32) i32
        }

        fn main() i32 {
            return mink_rt_gc_enter_syscall(1) + CMain(2)
        }
    "#};
    let mut out = mink_driver::check_source("test.mink", src);
    assert!(!out.has_errors(), "sema should pass so codegen E0313 runs");
    assert!(
        out.compile_jit().is_none(),
        "codegen must reject reserved Mink symbols"
    );
    let rendered = format_snapshot("diagnostics", src, &out.render_diagnostics_plain());
    insta::with_settings!({ omit_expression => true }, {
        insta::assert_snapshot!("diag_codegen_reserved_symbol", rendered);
    });
}

#[test]
fn diag_jit_unresolved_symbol() {
    let src = indoc! {r#"
        package main

        extern "C" fn definitely_missing_mink_c_sym_xyz() i32

        fn Run() i32 {
            return definitely_missing_mink_c_sym_xyz()
        }
    "#};
    let mut out = mink_driver::check_source("test.mink", src);
    assert!(!out.has_errors());
    assert!(
        out.compile_jit().is_none(),
        "JIT must return None with E0314 instead of panicking"
    );
    let rendered = format_snapshot("diagnostics", src, &out.render_diagnostics_plain());
    insta::with_settings!({ omit_expression => true }, {
        insta::assert_snapshot!("diag_jit_unresolved_symbol", rendered);
    });
}

#[test]
fn diag_jit_missing_library() {
    let src = indoc! {r#"
        package main

        #[link(name = "nonexistent_mink_ffi_lib_xyz")]
        extern "C" fn ghost_fn() i32

        fn Run() i32 {
            return ghost_fn()
        }
    "#};
    let mut out = mink_driver::check_source("test.mink", src);
    assert!(!out.has_errors());
    assert!(
        out.compile_jit().is_none(),
        "JIT must return None with E0315 instead of panicking"
    );
    let rendered = format_snapshot("diagnostics", src, &out.render_diagnostics_plain());
    insta::with_settings!({ omit_expression => true }, {
        insta::assert_snapshot!("diag_jit_missing_library", rendered);
    });
}

// ============================================================================
// 2. JIT Live libc / libm / libz Execution & Full C ABI Matrix
// ============================================================================

#[test]
fn jit_libc_and_libm_core() {
    let src = indoc! {r#"
        package main

        extern "C" fn abs(x i32) i32
        extern "C" fn labs(x i64) i64

        #[link(name = "m")]
        extern "C" fn sqrt(x f64) f64

        #[link(name = "m")]
        extern "C" {
            fn pow(x f64, y f64) f64
            fn sqrtf(x f32) f32
        }

        #[link(name = "c")]
        extern "C" {
            #[link_name = "strlen"]
            fn CStrlen(s *u8) uint
            #[link_name = "memcmp"]
            fn CMemcmp(a *u8, b *u8, n uint) i32
        }

        fn TestAbs() i32 {
            return abs(-42)
        }

        fn TestLabs() i64 {
            return labs(-9000000000)
        }

        fn TestMath() f64 {
            return sqrt(81.0) + pow(2.0, 10.0)
        }

        fn TestSqrtf() f32 {
            return sqrtf(f32(49.0))
        }

        fn TestStrlenAndMemcmp() i64 {
            bs := append([]byte("hello_mink"), 0)
            n1 := CStrlen(&bs[0])
            arr := [6]u8{104, 101, 108, 108, 111, 0}
            n2 := CStrlen(&arr[0])
            cmp := CMemcmp(&bs[0], &arr[0], uint(5))
            if cmp == 0 {
                return i64(n1) * 100 + i64(n2)
            }
            return -1
        }
    "#};
    let jit = compile_jit_from_source(src);
    assert_eq!(jit.call_i32("TestAbs"), 42);
    assert_eq!(jit.call_i64("TestLabs"), 9_000_000_000);
    assert!((jit.call_f64("TestMath") - 1033.0).abs() < 1e-9);
    assert!((jit.call_f32("TestSqrtf") - 7.0).abs() < 1e-5);
    assert_eq!(jit.call_i64("TestStrlenAndMemcmp"), 1005);
}

#[test]
fn jit_dlopen_libz_non_ambient() {
    // `libz.so.1` is NOT linked into the test binary, exercising genuine runtime `dlopen`.
    let src = indoc! {r#"
        package main

        #[link(name = "c")]
        extern "C" fn strlen(s *u8) uint

        #[link(name = "z")]
        extern "C" {
            fn zlibVersion() *u8
            fn adler32(adler uint, buf *u8, len u32) uint
        }

        fn TestZlib() i64 {
            ver := zlibVersion()
            if uint(ver) == uint(0) {
                return -1
            }
            vlen := strlen(ver)
            if vlen == uint(0) {
                return -2
            }
            // Adler-32("Wikipedia") == 0x11E60398 (300286872)
            data := []byte("Wikipedia")
            a0 := adler32(uint(0), (*u8)(0), u32(0))
            a1 := adler32(a0, &data[0], u32(len(data)))
            return i64(a1)
        }
    "#};
    let jit = compile_jit_from_source(src);
    assert_eq!(jit.call_i64("TestZlib"), 0x11E6_0398);
}

#[repr(C)]
struct TestCStruct {
    a: i32,
    b: i64,
    c: f64,
}

unsafe extern "C" fn ffi_subword_sum(a: i8, b: u8, c: i16, d: u16, flag: bool) -> i64 {
    let mut sum = i64::from(a) + i64::from(b) + i64::from(c) + i64::from(d);
    if flag {
        sum += 1000;
    }
    sum
}

unsafe extern "C" fn ffi_ret_i8(x: i8) -> i8 {
    x.wrapping_sub(3)
}

unsafe extern "C" fn ffi_ret_u8(x: u8) -> u8 {
    x.wrapping_add(5)
}

unsafe extern "C" fn ffi_ret_i16(x: i16) -> i16 {
    x.wrapping_sub(100)
}

unsafe extern "C" fn ffi_ret_u16(x: u16) -> u16 {
    x.wrapping_add(10)
}

unsafe extern "C" fn ffi_ret_bool(x: i32) -> bool {
    x > 0
}

unsafe extern "C" fn ffi_many_ints(
    a1: i64,
    a2: i64,
    a3: i64,
    a4: i64,
    a5: i64,
    a6: i64,
    a7: i64,
    a8: i64,
) -> i64 {
    a1 + a2 * 2 + a3 * 3 + a4 * 4 + a5 * 5 + a6 * 6 + a7 * 7 + a8 * 8
}

unsafe extern "C" fn ffi_many_floats(
    f1: f64,
    f2: f64,
    f3: f64,
    f4: f64,
    f5: f64,
    f6: f64,
    f7: f64,
    f8: f64,
    f9: f64,
    f10: f64,
) -> f64 {
    f1 + f2 + f3 + f4 + f5 + f6 + f7 + f8 + f9 * 10.0 + f10 * 100.0
}

unsafe extern "C" fn ffi_mutate_struct(p: *mut TestCStruct) {
    // SAFETY: Caller passes a valid Mink-allocated `TestCStruct` pointer.
    unsafe {
        (*p).a += 10;
        (*p).b *= 3;
        (*p).c += 0.5;
    }
}

unsafe extern "C" fn ffi_roundtrip_void_ptr(p: *mut u8) -> *mut u8 {
    p
}

#[test]
fn jit_full_c_abi_subword_multiarg_void_newtype_and_ptr_casts() {
    let src = indoc! {r#"
        package main

        type CInt i32
        type CPtr *u8

        type Payload struct {
            A i32
            B i64
            C f64
        }

        extern "C" {
            fn ffi_subword_sum(a i8, b u8, c i16, d u16, flag bool) i64
            fn ffi_ret_i8(x i8) i8
            fn ffi_ret_u8(x u8) u8
            fn ffi_ret_i16(x i16) i16
            fn ffi_ret_u16(x u16) u16
            fn ffi_ret_bool(x CInt) bool
            fn ffi_many_ints(a1 i64, a2 i64, a3 i64, a4 i64, a5 i64, a6 i64, a7 i64, a8 i64) i64
            fn ffi_many_floats(
                f1 f64, f2 f64, f3 f64, f4 f64, f5 f64,
                f6 f64, f7 f64, f8 f64, f9 f64, f10 f64,
            ) f64
            fn ffi_mutate_struct(p *Payload)
            fn ffi_roundtrip_void_ptr(p CPtr) CPtr
        }

        fn TestSubword() i64 {
            s1 := ffi_subword_sum(i8(-5), u8(250), i16(-300), u16(65000), true)
            s2 := ffi_subword_sum(i8(-5), u8(250), i16(-300), u16(65000), false)
            r1 := i64(ffi_ret_i8(i8(-10)))
            r2 := i64(ffi_ret_u8(u8(245)))
            r3 := i64(ffi_ret_i16(i16(-200)))
            r4 := i64(ffi_ret_u16(u16(65000)))
            b1 := ffi_ret_bool(CInt(5))
            b2 := ffi_ret_bool(CInt(-1))
            if !b1 || b2 {
                return -999
            }
            return (s1 - s2) + r1 + r2 + r3 + r4
        }

        fn TestMultiInts() i64 {
            return ffi_many_ints(1, 2, 3, 4, 5, 6, 7, 8)
        }

        fn TestMultiFloats() f64 {
            return ffi_many_floats(1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0)
        }

        fn TestStructAndPtrCasts() i64 {
            p := Payload{A: 7, B: 11, C: 2.0}
            ffi_mutate_struct(&p)
            // Cast *Payload -> *u8 -> CPtr -> roundtrip -> *Payload
            raw := CPtr((*u8)(&p))
            back_raw := ffi_roundtrip_void_ptr(raw)
            back := (*Payload)((*u8)(back_raw))
            null_p := (*u8)(0)
            if uint(null_p) != uint(0) || uint((*u8)(back_raw)) == uint(0) {
                return -1
            }
            return i64((*back).A) * 1000 + (*back).B * 10 + i64((*back).C * 2.0)
        }
    "#};

    let extra: &[(&str, *const u8)] = &[
        ("ffi_subword_sum", ffi_subword_sum as *const u8),
        ("ffi_ret_i8", ffi_ret_i8 as *const u8),
        ("ffi_ret_u8", ffi_ret_u8 as *const u8),
        ("ffi_ret_i16", ffi_ret_i16 as *const u8),
        ("ffi_ret_u16", ffi_ret_u16 as *const u8),
        ("ffi_ret_bool", ffi_ret_bool as *const u8),
        ("ffi_many_ints", ffi_many_ints as *const u8),
        ("ffi_many_floats", ffi_many_floats as *const u8),
        ("ffi_mutate_struct", ffi_mutate_struct as *const u8),
        (
            "ffi_roundtrip_void_ptr",
            ffi_roundtrip_void_ptr as *const u8,
        ),
    ];
    let jit = compile_jit_with_extra(src, extra);
    // (1000) + (-13) + 250 + (-300) + 65010 = 65947
    assert_eq!(jit.call_i64("TestSubword"), 65_947);
    // 1 + 4 + 9 + 16 + 25 + 36 + 49 + 64 = 204
    assert_eq!(jit.call_i64("TestMultiInts"), 204);
    // (1+2+3+4+5+6+7+8) + 90 + 1000 = 1126.0
    assert!((jit.call_f64("TestMultiFloats") - 1126.0).abs() < 1e-9);
    // A = 17, B = 33, C = 2.5 -> 17000 + 330 + 5 = 17335
    assert_eq!(jit.call_i64("TestStructAndPtrCasts"), 17_335);
}

unsafe extern "C" fn ffi_atomic_add_u64(ptr: *mut AtomicI64, delta: i64) {
    // SAFETY: Caller passes pointer to a live `AtomicI64` or `*i64` slot.
    unsafe {
        (*ptr).fetch_add(delta, Ordering::SeqCst);
    }
}

#[test]
fn jit_defer_panic_recover_fn_value_and_go_extern() {
    let src = indoc! {r#"
        package main

        import "std/time"

        extern "C" fn abs(x i32) i32
        extern "C" fn ffi_atomic_add_u64(p *i64, delta i64)

        var GlobalAbs fn(i32) i32 = abs

        fn DeferNormal(flag *i64) {
            defer ffi_atomic_add_u64(flag, 10)
            ffi_atomic_add_u64(flag, 1)
        }

        fn DeferPanic(flag *i64) {
            defer ffi_atomic_add_u64(flag, 100)
            panic("boom")
        }

        fn TestDeferAndRecover() i64 {
            flag := i64(0)
            DeferNormal(&flag)
            run_panic := fn() {
                defer fn() {
                    _ = recover()
                }()
                DeferPanic(&flag)
            }
            run_panic()
            return flag
        }

        fn TestFnValues() i32 {
            local_fp := abs
            return local_fp(-17) + GlobalAbs(-25)
        }

        fn TestGoExtern() i64 {
            done := i64(0)
            go ffi_atomic_add_u64(&done, 77)
            for i := 0; i < 200; i += 1 {
                if done == 77 {
                    return done
                }
                time.Sleep(1)
            }
            return done
        }
    "#};

    let extra: &[(&str, *const u8)] = &[("ffi_atomic_add_u64", ffi_atomic_add_u64 as *const u8)];
    let jit = compile_jit_with_extra(src, extra);
    assert_eq!(jit.call_i64("TestDeferAndRecover"), 111);
    assert_eq!(jit.call_i32("TestFnValues"), 42);
    assert_eq!(jit.call_i64("TestGoExtern"), 77);
}

#[test]
fn jit_unreferenced_extern_with_macros_and_dead_lib() {
    let src = indoc! {r#"
        package main

        #[link(name = "definitely_missing_mink_lib_unused")]
        extern "C" fn never_called_sym() i32

        extern "C" fn abs(x i32) i32

        macro FortyTwo() Ast {
            return ast_parse_expr("42")
        }

        fn Run() i32 {
            return i32(FortyTwo!()) + abs(-8)
        }
    "#};
    let mut out = mink_driver::check_source("test.mink", src);
    assert!(
        !out.has_errors(),
        "unexpected errors:\n{}",
        out.render_diagnostics_plain()
    );
    let mir = out.mir.as_ref().expect("MIR present");
    assert_eq!(mir.extern_funcs.len(), 1);
    assert_eq!(mir.extern_funcs[0].c_link_name, "abs");
    assert!(
        mir.link_libs.is_empty(),
        "unused extern library must not appear in mir.link_libs: {:?}",
        mir.link_libs
    );
    let jit = out.compile_jit().expect("JIT must succeed");
    assert_eq!(jit.call_i32("Run"), 50);
}

#[test]
fn macro_demand_driven_isolates_unreferenced_extern_pointee_layouts() {
    let assert_demand_driven_ok = |label: &str, src: &str| {
        let mut sources = mink_span::SourceMap::new();
        let file = sources.add_file("test.mink", src);
        let mut interner = mink_span::Interner::new();
        let mut parse_diags = mink_diagnostics::DiagnosticBag::new();
        let mut ast = mink_parser::parse_file(file, src, &mut interner, &mut parse_diags);
        assert!(
            !parse_diags.has_errors(),
            "{label}: unexpected parse errors:\n{}",
            parse_diags.render_plain(&sources)
        );

        // 1. Direct demand-driven `check_macro_package` rooted solely at `PureHelper` must emit
        //    zero diagnostics despite unreferenced `extern "C"` decls with invalid pointee layouts.
        let helper_decl = ast
            .top_level
            .iter()
            .copied()
            .find(|&did| match ast.decl_kind(did) {
                mink_ast::DeclKind::Func { name, .. } => interner.resolve(name) == "PureHelper",
                _ => false,
            })
            .expect("PureHelper decl present");
        let roots: HashSet<mink_ast::DeclId> = [helper_decl].into_iter().collect();
        let mut sema_diags = mink_diagnostics::DiagnosticBag::new();
        let _ = mink_sema::check_macro_package(&ast, &roots, &mut interner, &mut sema_diags);
        assert!(
            sema_diags.is_empty(),
            "{label}: demand-driven `check_macro_package` leaked diagnostics from unreferenced extern:\n{}",
            sema_diags.render_plain(&sources)
        );

        // 2. Full `expand_macros` (JIT-compiling & running `PureVal!()`) must succeed with 0 diagnostics.
        let mut macro_diags = mink_diagnostics::DiagnosticBag::new();
        let stats =
            mink_macro::expand_macros(&mut ast, &mut sources, &mut interner, &mut macro_diags);
        assert!(
            macro_diags.is_empty(),
            "{label}: `expand_macros` aborted on unreferenced extern:\n{}",
            macro_diags.render_plain(&sources)
        );
        assert_eq!(stats.jit_macros, 1, "{label}: expected 1 JIT macro");
        assert_eq!(stats.expansions, 1, "{label}: expected 1 macro expansion");
    };

    // (a)/(b1) Unreferenced extern referencing cyclic generic pointee `*Bad[i32]`.
    let cyclic_src = indoc! {r#"
        package main

        type Bad[T] struct {
            Next Bad[T]
        }

        extern "C" fn unused_bad(p *Bad[i32])

        macro PureVal() Ast {
            return ast_parse_expr("41 + 1")
        }

        fn PureHelper() i32 {
            return 42
        }

        fn Run() i32 {
            return i32(PureVal!())
        }
    "#};
    assert_demand_driven_ok("cyclic_pointee", cyclic_src);
    let cyclic_out = mink_driver::check_source("test.mink", cyclic_src);
    assert!(
        cyclic_out.has_errors()
            && cyclic_out
                .diagnostics
                .iter()
                .any(|d| matches!(d.code.as_deref(), Some("E0220" | "E0403"))),
        "full check_source must still catch invalid cyclic extern pointee (E0220/E0403), got:\n{}",
        cyclic_out.render_diagnostics_plain()
    );

    // (a)/(b2) Unreferenced extern referencing oversized zero-length array pointee `*[0][524321]string`
    // (`524321 * 16 = 8,389,136 > MAX_GC_TRACEABLE_BYTES = 8,389,120`).
    let oversized_zero_arr_src = indoc! {r#"
        package main

        extern "C" fn unused_zero_arr(p *[0][524321]string)

        macro PureVal() Ast {
            return ast_parse_expr("10 + 32")
        }

        fn PureHelper() i32 {
            return 42
        }

        fn Run() i32 {
            return i32(PureVal!())
        }
    "#};
    assert_demand_driven_ok("oversized_zero_arr", oversized_zero_arr_src);
    let oversized_arr_out = mink_driver::check_source("test.mink", oversized_zero_arr_src);
    assert!(
        oversized_arr_out.has_errors()
            && oversized_arr_out
                .diagnostics
                .iter()
                .any(|d| d.code.as_deref() == Some("E0403")),
        "full check_source must still catch oversized zero-length array extern pointee (E0403), got:\n{}",
        oversized_arr_out.render_diagnostics_plain()
    );

    // (a)/(b3) Unreferenced extern returning oversized concrete generic struct pointee `*Wrap[i64]`
    // (`300_000_000 * 8 = 2.4 GiB > i32::MAX`; generic `Wrap[T]` is skipped by Sections 1 & 2,
    // proving Section 5b validates concrete return pointees in full mode).
    let oversized_ret_src = indoc! {r#"
        package main

        type Wrap[T] struct {
            Data [300000000]T
        }

        extern "C" fn unused_big_ret() *Wrap[i64]

        macro PureVal() Ast {
            return ast_parse_expr("20 + 22")
        }

        fn PureHelper() i32 {
            return 42
        }

        fn Run() i32 {
            return i32(PureVal!())
        }
    "#};
    assert_demand_driven_ok("oversized_generic_ret", oversized_ret_src);
    let oversized_ret_out = mink_driver::check_source("test.mink", oversized_ret_src);
    assert!(
        oversized_ret_out.has_errors()
            && oversized_ret_out
                .diagnostics
                .iter()
                .any(|d| d.code.as_deref() == Some("E0403")),
        "full check_source must still catch oversized generic return pointee via Section 5b (E0403), got:\n{}",
        oversized_ret_out.render_diagnostics_plain()
    );

    // (c) Pure macro + unreferenced extern with valid concrete pointee `*SomeStruct`:
    //     full compilation & JIT execution succeed cleanly with dead extern pruned.
    let valid_pointee_src = indoc! {r#"
        package main

        type SomeStruct struct {
            A i64
            B i32
        }

        #[link(name = "definitely_missing_unused_pointee_lib")]
        extern "C" fn unused_valid_pointee(p *SomeStruct) *SomeStruct

        macro PureVal() Ast {
            return ast_parse_expr("100 + 23")
        }

        fn Run() i32 {
            return i32(PureVal!())
        }
    "#};
    let mut valid_out = mink_driver::check_source("test.mink", valid_pointee_src);
    assert!(
        !valid_out.has_errors(),
        "unexpected errors for valid unreferenced extern pointee:\n{}",
        valid_out.render_diagnostics_plain()
    );
    let mir = valid_out.mir.as_ref().expect("MIR present");
    assert!(
        mir.extern_funcs.is_empty(),
        "unreferenced extern must stay pruned from MIR: {:?}",
        mir.extern_funcs
    );
    assert!(
        mir.link_libs.is_empty(),
        "unreferenced extern library must not appear in mir.link_libs: {:?}",
        mir.link_libs
    );
    let jit = valid_out.compile_jit().expect("JIT must succeed");
    assert_eq!(jit.call_i32("Run"), 123);
}

// ============================================================================
// 3. Escape Analysis, MIR Opt Invariants, GC Last-Use Roots & P-Handoff Stress
// ============================================================================

#[test]
fn sema_escape_and_mir_opt_invariants() {
    let src = indoc! {r#"
        package main

        #[link(name = "m")]
        extern "C" fn sqrt(x f64) f64

        #[link(name = "c")]
        extern "C" fn strlen(s *u8) uint

        type Boxed struct {
            V i64
        }

        extern "C" fn sink(p *u8)

        fn CheckEscape() *u8 {
            x := u8(65)
            sink(&x)
            buf := [3]u8{65, 66, 0}
            _ = strlen(&buf[0])
            s := Boxed{V: 9}
            sink((*u8)(&s))
            ret_local := u8(7)
            p := (*u8)(&ret_local)
            y := 16.0
            _ = sqrt(y)
            return p
        }

        fn UseWrapper() fn(f64) f64 {
            return sqrt
        }
    "#};

    let out = mink_driver::check_source("test.mink", src);
    assert!(
        !out.has_errors(),
        "unexpected compile errors:\n{}",
        out.render_diagnostics_plain()
    );
    let typed = out.typed.as_ref().expect("typed package");
    let check_fid = typed
        .functions
        .iter()
        .find(|f| out.interner.resolve(f.name) == "CheckEscape")
        .expect("CheckEscape func")
        .id;
    let locals = &typed.func_locals[check_fid.index()];
    let storage_of = |name: &str| -> Storage {
        locals
            .iter()
            .find(|l| out.interner.resolve(l.name) == name)
            .unwrap_or_else(|| panic!("missing local `{name}`"))
            .storage
    };
    assert_eq!(
        storage_of("x"),
        Storage::Heap,
        "&x passed to extern must escape to Heap"
    );
    assert_eq!(
        storage_of("buf"),
        Storage::Heap,
        "&buf[0] passed to extern must escape to Heap"
    );
    assert_eq!(
        storage_of("s"),
        Storage::Heap,
        "(*u8)(&s) cast passed to extern must escape to Heap"
    );
    assert_eq!(
        storage_of("ret_local"),
        Storage::Heap,
        "(*u8)(&ret_local) returned must escape to Heap"
    );
    assert_eq!(
        storage_of("y"),
        Storage::Register,
        "scalar arg to sqrt(y) must stay in Register"
    );

    // Run MIR optimizer explicitly again and verify all invariants & SoA spans.
    let mut mir = out.mir.clone().expect("MIR present");
    optimize_package(&mut mir);
    assert_package_spans_valid(&mir);
    let check_mir = mir
        .functions
        .iter()
        .find(|f| f.name == "CheckEscape")
        .expect("CheckEscape MIR");
    let call_extern_count = check_mir
        .blocks
        .iter()
        .filter(|bb| matches!(bb.term, Terminator::CallExtern { .. }))
        .count();
    assert_eq!(
        call_extern_count, 4,
        "all 4 CallExtern sites must survive MIR opt"
    );
    assert!(
        mir.functions
            .iter()
            .any(|f| f.name.starts_with("__mink_extern_wrap_")),
        "synthetic extern wrapper must remain un-inlined for fn value"
    );
}

struct GcBarrierCtx {
    entered: Barrier,
    gc_done: Barrier,
}

unsafe extern "C" fn ffi_block_and_mutate_i64(p: *mut i64, ctx_raw: i64) -> i64 {
    // SAFETY: `ctx_raw` points to a live `GcBarrierCtx` owned by the test thread.
    let ctx = unsafe { &*(ctx_raw as *const GcBarrierCtx) };
    ctx.entered.wait();
    ctx.gc_done.wait();
    // SAFETY: Caller passed `&x` which MUST remain GC-rooted across `CallExtern`.
    unsafe {
        let before = *p;
        if before != 42 {
            return -before;
        }
        *p = 142;
        *p
    }
}

unsafe extern "C" fn ffi_block_and_check_cstr(p: *const u8, ctx_raw: i64) -> i64 {
    let ctx = unsafe { &*(ctx_raw as *const GcBarrierCtx) };
    ctx.entered.wait();
    ctx.gc_done.wait();
    let expected = b"mink_gc_alive";
    // SAFETY: Caller passed `&bs[0]` of a NUL-terminated byte slice rooted across `CallExtern`.
    unsafe {
        for (i, &want) in expected.iter().enumerate() {
            if *p.add(i) != want {
                return -(i as i64) - 1;
            }
        }
        if *p.add(expected.len()) != 0 {
            return -99;
        }
    }
    expected.len() as i64
}

#[test]
fn jit_gc_last_use_pointer_root_under_5x_stw_gc() {
    let src = indoc! {r#"
        package main

        extern "C" {
            fn ffi_block_and_mutate_i64(p *i64, ctx i64) i64
            fn ffi_block_and_check_cstr(p *u8, ctx i64) i64
        }

        // `x` is DEAD immediately after `CallExtern` — only the argument roots it!
        fn DeadLocalAfterCall(ctx i64) i64 {
            x := i64(42)
            return ffi_block_and_mutate_i64(&x, ctx)
        }

        // `bs` is DEAD immediately after `CallExtern` — only `&bs[0]` roots the backing buffer!
        fn DeadSliceAfterCall(ctx i64) i64 {
            bs := append([]byte("mink_gc_alive"), 0)
            return ffi_block_and_check_cstr(&bs[0], ctx)
        }
    "#};

    let extra: &[(&str, *const u8)] = &[
        (
            "ffi_block_and_mutate_i64",
            ffi_block_and_mutate_i64 as *const u8,
        ),
        (
            "ffi_block_and_check_cstr",
            ffi_block_and_check_cstr as *const u8,
        ),
    ];
    let jit = compile_jit_with_extra(src, extra);

    for (fn_name, expected) in [
        ("DeadLocalAfterCall", 142i64),
        ("DeadSliceAfterCall", 13i64),
    ] {
        let ctx = Arc::new(GcBarrierCtx {
            entered: Barrier::new(2),
            gc_done: Barrier::new(2),
        });
        let ctx_bg = Arc::clone(&ctx);
        let gc_thread = std::thread::spawn(move || {
            ctx_bg.entered.wait();
            for _ in 0..5 {
                mink_rt::mink_rt_gc_collect();
            }
            ctx_bg.gc_done.wait();
        });

        let got = jit.call_i64_1(fn_name, Arc::as_ptr(&ctx) as i64);
        gc_thread.join().expect("GC thread joined cleanly");
        assert_eq!(
            got, expected,
            "`{fn_name}` failed GC last-use rooting under 5x concurrent STW GC"
        );
    }
}

#[cfg(unix)]
#[test]
fn jit_goroutine_usleep_p_handoff_under_stw_gc() {
    let src = indoc! {r#"
        package main

        #[link(name = "c")]
        extern "C" fn usleep(usec u32) i32

        fn Run(n_sleepers i64) i64 {
            done := make(chan i64, 64)
            work := make(chan i64, 4)
            for i := i64(0); i < n_sleepers; i += 1 {
                go fn() {
                    _ = usleep(u32(40000))
                    done <- 1
                }()
            }
            // Spawn a fast worker + GC trigger while sleepers occupy OS threads in `usleep`.
            go fn() {
                gc()
                gc()
                work <- 999
            }()
            w := i64(0)
            match <-work {
                Some(v) => {
                    w = v
                }
                None => {}
            }
            total := i64(0)
            for i := i64(0); i < n_sleepers; i += 1 {
                match <-done {
                    Some(x) => {
                        total += x
                    }
                    None => {}
                }
            }
            return w + total
        }
    "#};

    let jit = compile_jit_from_source(src);
    let stats_before = mink_rt::sched_stats();
    let n_sleepers = (stats_before.max_workers.max(2) + 2) as i64;
    let res = jit.call_i64_1("Run", n_sleepers);
    let stats_after = mink_rt::sched_stats();
    assert_eq!(res, 999 + n_sleepers);
    assert!(
        stats_after.syscall_handoffs > stats_before.syscall_handoffs,
        "expected goroutine `usleep` FFI calls to trigger P-handoff (before={}, after={})",
        stats_before.syscall_handoffs,
        stats_after.syscall_handoffs
    );
}

// ============================================================================
// 4. Multi-Package Visibility, Cross-Package Signatures & Deduplication
// ============================================================================

#[test]
fn multi_package_extern_visibility_dedup_and_conflicts() {
    // 4a. Private lowercase `extern "C"` rejected cross-package (`E0261`).
    let priv_out = mink_driver::check_packages(&[
        (
            "clib/clib.mink",
            indoc! {r#"
                package clib
                #[link(name = "c")]
                extern "C" fn strlen(s *u8) uint
            "#},
        ),
        (
            "main.mink",
            indoc! {r#"
                package main
                import "clib"
                fn Run() uint {
                    bs := append([]byte("hi"), 0)
                    return clib.strlen(&bs[0])
                }
            "#},
        ),
    ]);
    assert!(priv_out.has_errors());
    assert!(
        priv_out
            .diagnostics
            .iter()
            .any(|d| d.code.as_deref() == Some("E0261")),
        "expected E0261 for private extern fn, got:\n{}",
        priv_out.render_diagnostics_plain()
    );

    // 4b. Two packages declaring identical C symbols (`sqrt` and pointer-compatible `memcmp`)
    //     compile & run cleanly in BOTH JIT and AOT with deduplicated `link_libs`!
    let dedup_files = &[
        (
            "pkg_a/a.mink",
            indoc! {r#"
                package pkg_a

                #[link(name = "m")]
                extern "C" fn sqrt(x f64) f64

                #[link(name = "c")]
                extern "C" {
                    #[link_name = "memcmp"]
                    fn CmpBytes(a *u8, b *u8, n uint) i32
                }

                fn SqrtA(x f64) f64 {
                    return sqrt(x)
                }

                fn SameBytes() i32 {
                    a := [3]u8{1, 2, 3}
                    b := [3]u8{1, 2, 3}
                    return CmpBytes(&a[0], &b[0], uint(3))
                }
            "#},
        ),
        (
            "pkg_b/b.mink",
            indoc! {r#"
                package pkg_b

                type Pair struct {
                    X i32
                    Y i32
                }

                #[link(name = "m")]
                extern "C" {
                    #[link_name = "sqrt"]
                    fn CSqrt(x f64) f64
                }

                #[link(name = "c")]
                extern "C" {
                    #[link_name = "memcmp"]
                    fn CmpPairs(a *Pair, b *Pair, n uint) i32
                }

                fn SqrtB(x f64) f64 {
                    return CSqrt(x)
                }

                fn SamePairs() i32 {
                    p1 := Pair{X: 4, Y: 5}
                    p2 := Pair{X: 4, Y: 5}
                    return CmpPairs(&p1, &p2, uint(8))
                }
            "#},
        ),
        (
            "main.mink",
            indoc! {r#"
                package main

                import "pkg_a"
                import "pkg_b"

                fn Run() i64 {
                    s := pkg_a.SqrtA(25.0) + pkg_b.SqrtB(36.0)
                    c := pkg_a.SameBytes() + pkg_b.SamePairs()
                    if c == 0 {
                        return i64(s)
                    }
                    return -1
                }
            "#},
        ),
    ];
    let mut dedup_out = mink_driver::check_packages(dedup_files);
    assert!(
        !dedup_out.has_errors(),
        "dedup packages failed:\n{}",
        dedup_out.render_diagnostics_plain()
    );
    assert_eq!(dedup_out.link_libs(), &["m".to_owned(), "c".to_owned()]);
    assert!(
        dedup_out.compile_to_object().is_some(),
        "AOT dedup failed:\n{}",
        dedup_out.render_diagnostics_plain()
    );
    let jit = compile_jit_from_packages(dedup_files);
    assert_eq!(jit.call_i64("Run"), 11);

    // 4c. Cross-package conflicting C ABI signatures rejected with `E0428`.
    let conflict_out = mink_driver::check_packages(&[
        (
            "pkg_a/a.mink",
            indoc! {r#"
                package pkg_a
                #[link_name = "shared_c_sym"]
                extern "C" fn A(x i32) i32
            "#},
        ),
        (
            "pkg_b/b.mink",
            indoc! {r#"
                package pkg_b
                #[link_name = "shared_c_sym"]
                extern "C" fn B(x f64) f64
            "#},
        ),
        (
            "main.mink",
            indoc! {r#"
                package main
                import "pkg_a"
                import "pkg_b"
                fn main() {
                    _ = pkg_a.A(1)
                    _ = pkg_b.B(1.0)
                }
            "#},
        ),
    ]);
    assert!(conflict_out.has_errors());
    assert!(
        conflict_out
            .diagnostics
            .iter()
            .any(|d| d.code.as_deref() == Some("E0428")),
        "expected E0428 for cross-package C signature conflict, got:\n{}",
        conflict_out.render_diagnostics_plain()
    );
}

// ============================================================================
// 5. AOT Cross-Target Object Relocations, DWARF, and In-Process Linking
// ============================================================================

#[test]
fn aot_relocations_cross_target_and_dwarf() {
    let src = indoc! {r#"
        package main

        #[link(name = "m")]
        extern "C" fn sqrt(x f64) f64

        extern "C" {
            fn abs(x i32) i32
            #[link_name = "strlen"]
            fn CStrlen(s *u8) uint
            fn mutate(p *i32)
        }

        fn PureAdd(a i32, b i32) i32 {
            return a + b
        }

        fn CallAbs(x i32) i32 {
            return abs(x)
        }

        fn CallMathAndLen(v f64) i64 {
            bs := append([]byte("abc"), 0)
            return i64(sqrt(v)) + i64(CStrlen(&bs[0]))
        }

        fn PassPtrToC(p *i32) {
            mutate(p)
        }
    "#};

    let call_abs_line = src
        .lines()
        .enumerate()
        .find_map(|(idx, line)| line.contains("return abs(x)").then_some((idx + 1) as u64))
        .expect("CallAbs line");

    let mut out = mink_driver::check_source("ffi_aot.mink", src);
    assert!(
        !out.has_errors(),
        "unexpected compile errors:\n{}",
        out.render_diagnostics_plain()
    );
    let mut mir = out.mir.take().expect("MIR present");

    for (triple_str, expected_fmt) in [
        ("x86_64-unknown-linux-gnu", BinaryFormat::Elf),
        ("x86_64-pc-windows-msvc", BinaryFormat::Coff),
        ("x86_64-apple-darwin", BinaryFormat::MachO),
    ] {
        let triple = Triple::from_str(triple_str).expect("valid triple");
        let bytes = mink_codegen::compile_to_object_for_target(
            &mut mir,
            Some(&out.sources),
            &triple,
            true,
            &mut out.diagnostics,
        )
        .unwrap_or_else(|| {
            panic!(
                "AOT failed for `{triple_str}`:\n{}",
                out.render_diagnostics_plain()
            )
        });

        let obj_file = object::File::parse(bytes.as_slice()).expect("parse AOT object");
        assert_eq!(obj_file.format(), expected_fmt);

        // 1. Imported C symbols are unmangled (NEVER `mink_fn_abs` or `CStrlen`).
        let undef_syms: BTreeSet<String> = obj_file
            .symbols()
            .filter(|s| s.is_undefined())
            .filter_map(|s| {
                s.name()
                    .ok()
                    .map(|n| normalize_obj_symbol(expected_fmt, n).to_owned())
            })
            .collect();
        for expected_sym in ["abs", "sqrt", "strlen", "mutate"] {
            assert!(
                undef_syms.contains(expected_sym),
                "target `{triple_str}` missing unmangled undefined symbol `{expected_sym}`; got: {undef_syms:?}"
            );
        }
        for forbidden_sym in ["mink_fn_abs", "mink_fn_sqrt", "CStrlen", "mink_fn_CStrlen"] {
            assert!(
                !undef_syms.contains(forbidden_sym),
                "target `{triple_str}` unexpectedly referenced mangled symbol `{forbidden_sym}`"
            );
        }

        // 2. Exact syscall-guarded relocation sequence in CallAbs + positive control PureAdd.
        let call_abs_relocs = object_fn_reloc_symbols(&obj_file, "mink_fn_CallAbs");
        assert_eq!(
            call_abs_relocs,
            vec![
                "mink_rt_gc_enter_syscall".to_owned(),
                "abs".to_owned(),
                "mink_rt_gc_leave_syscall".to_owned(),
            ],
            "target `{triple_str}` CallAbs relocations mismatch"
        );
        let pure_add_relocs = object_fn_reloc_symbols(&obj_file, "mink_fn_PureAdd");
        assert!(
            pure_add_relocs.is_empty(),
            "target `{triple_str}` PureAdd positive control must have 0 relocations, got: {pure_add_relocs:?}"
        );

        // 3. PassPtrToC pushes GC frame to root `p` around enter_syscall / mutate / leave_syscall.
        let pass_ptr_relocs: Vec<String> = object_fn_reloc_symbols(&obj_file, "mink_fn_PassPtrToC")
            .into_iter()
            .filter(|s| !s.starts_with('.') && !s.starts_with("Ldata") && !s.starts_with("data"))
            .collect();
        assert_eq!(
            pass_ptr_relocs,
            vec![
                "mink_rt_gc_push_frame".to_owned(),
                "mink_rt_gc_enter_syscall".to_owned(),
                "mutate".to_owned(),
                "mink_rt_gc_leave_syscall".to_owned(),
                "mink_rt_gc_pop_frame".to_owned(),
            ],
            "target `{triple_str}` PassPtrToC relocations mismatch"
        );

        // 4. DWARF lists ONLY defined Mink functions (never imported C externs) + exact CallExtern line.
        let (subprograms, lines_by_file) = inspect_dwarf_subprograms_and_lines(&bytes);
        for defined_fn in ["PureAdd", "CallAbs", "CallMathAndLen", "PassPtrToC"] {
            assert!(
                subprograms.iter().any(|s| s == defined_fn),
                "target `{triple_str}` DWARF missing defined subprogram `{defined_fn}`; got: {subprograms:?}"
            );
        }
        for extern_fn in ["abs", "sqrt", "strlen", "CStrlen", "mutate"] {
            assert!(
                !subprograms.iter().any(|s| s == extern_fn),
                "target `{triple_str}` DWARF must NOT emit DW_TAG_subprogram for imported extern `{extern_fn}`"
            );
        }
        let ffi_lines = lines_by_file
            .get("ffi_aot.mink")
            .expect("DWARF line table must include ffi_aot.mink");
        assert!(
            ffi_lines.contains(&call_abs_line),
            "target `{triple_str}` DWARF .debug_line missing CallExtern line {call_abs_line}; got: {ffi_lines:?}"
        );
    }
}

#[cfg(target_os = "linux")]
#[test]
fn aot_link_executable_with_options_libm_and_libz() {
    use std::os::unix::fs::PermissionsExt;

    let src = indoc! {r#"
        package main

        #[link(name = "m")]
        extern "C" fn sqrt(x f64) f64

        #[link(name = "z")]
        extern "C" fn zlibVersion() *u8

        #[link(name = "c")]
        extern "C" fn strlen(s *u8) uint

        fn main() i32 {
            v := zlibVersion()
            n := strlen(v)
            return i32(sqrt(16.0)) + i32(n)
        }
    "#};

    let mut out = mink_driver::check_source("main.mink", src);
    assert!(
        !out.has_errors(),
        "unexpected compile errors:\n{}",
        out.render_diagnostics_plain()
    );
    let link_opts: LinkOptions = out.link_options();
    assert_eq!(link_opts.libs, vec!["z", "c", "m"]);

    let obj_bytes = out
        .compile_to_object()
        .expect("AOT object compilation succeeded");
    let rt_lib = mink_codegen::find_runtime_staticlib()
        .expect("libmink_rt.a must be built via `cargo build --locked -p mink-rt`");
    let exe_path = unique_temp_path("ffi_linked_exe");
    let link_res = link_executable_with_options(&obj_bytes, &exe_path, &rt_lib, &link_opts);
    assert!(
        link_res.is_ok(),
        "AOT linking with -lm -lz failed: {link_res:?}"
    );

    // Verify linked ELF output header & executable permission bits WITHOUT spawning/executing it!
    let linked_bytes = std::fs::read(&exe_path).expect("read linked executable");
    assert!(
        linked_bytes.starts_with(b"\x7fELF"),
        "linked output must be a valid ELF binary"
    );
    let mode = std::fs::metadata(&exe_path)
        .expect("stat linked executable")
        .permissions()
        .mode();
    assert_ne!(mode & 0o111, 0, "linked executable must have +x mode bits");
    let _ = std::fs::remove_file(&exe_path);
}
