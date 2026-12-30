use std::os::unix::fs::PermissionsExt;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use mink_ast::{ExprKind, TypeId, TypeKind};
use mink_sema::{ConstValue, TyId, TyKind, TypeResolution};
use mink_test_support::{compile_aot_object, jit, snapshot_ast, snapshot_diag, snapshot_mir};

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

fn unique_temp_path(label: &str) -> PathBuf {
    let n = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!("mink_m1b_{}_{}_{}", std::process::id(), label, n))
}

// ============================================================================
// 1. Snapshots (AST, MIR, Diagnostics)
// ============================================================================

#[test]
fn ast_runes_raw_strings_and_casts() {
    snapshot_ast!(
        "ast_runes_raw_strings_and_casts",
        r#"
            package main

            fn Id[T](x T) T {
                return x
            }

            fn Demo(s string, r rune) int {
                a := 'a'
                crab := '🦀'
                raw := `hello\n"world"`
                bs := []byte(s)
                rs := []rune(s)
                u8s := []u8(raw)
                i32s := []i32(raw)
                s1 := string(bs)
                s2 := string(rs)
                s3 := string(r)
                first := []byte(s1)[0]
                f := Id[rune]
                total := int(first) + int(len(u8s)) + int(len(i32s)) + len(s2) + len(s3)
                for _, ch := range []rune(s) {
                    match ch {
                        'a' => { total += 1 }
                        '🦀' => { total += 4 }
                        _ => { total += int(f(a)) + int(crab) }
                    }
                }
                return total
            }
        "#
    );
}

#[test]
fn mir_string_for_range_and_conversions() {
    snapshot_mir!(
        "mir_string_for_range_and_conversions",
        r#"
            package main

            fn Roundtrip(s string, r rune) int {
                bs := []byte(s)
                s1 := string(bs)
                rs := []rune(s1)
                s2 := string(rs)
                s3 := string(r)
                sum := 0
                for i, ch := range s2 {
                    if ch == '!' {
                        continue
                    }
                    sum += i + int(ch)
                }
                return sum + len(s3)
            }
        "#
    );
}

#[test]
fn diag_rune_and_escape_errors() {
    snapshot_diag!(
        "diag_rune_and_escape_errors",
        r#"
            package main

            fn Bad() {
                a := ''
                b := 'ab'
                c := 'a
                s1 := "\xZZ"
                s2 := "\xFF"
                s3 := "\uD800"
                s4 := "\u{110000}"
                s5 := "\u{}"
                s6 := "\u{0000041}"
                s7 := "\🦀"
                raw := `unterminated
            }
        "#
    );
}

#[test]
fn diag_numeric_underscore_errors() {
    snapshot_diag!(
        "diag_numeric_underscore_errors",
        r#"
            package main

            fn BadNums() {
                a := 0x_1
                b := 0b_1
                c := 0o_1
                d := 1_
                e := 1__2
                f := 1._5
                g := 1_.5
                h := 1e_5
                i := 1e+_5
                j := 1.2_
                k := 1e
            }
        "#
    );
}

#[test]
fn diag_rune_overflow_and_match_errors() {
    snapshot_diag!(
        "diag_rune_overflow_and_match_errors",
        r#"
            package main

            const BadByte byte = '中'

            fn BadRunes(b byte, r rune, opt Option[rune], s string) {
                var b1 byte = '中'
                var i1 i8 = 'é'
                var u1 u16 = '😀'
                r1 := '中'
                var b2 byte = r1
                eq := '中' == b
                match b {
                    '中' => {}
                    _ => {}
                }
                match r {
                    'a' => {}
                }
                match opt {
                    Some('a') => {}
                    None => {}
                }
                match s {
                    'a' => {}
                    _ => {}
                }
                for x, x := range s {
                    y := x
                }
            }
        "#
    );
}

#[test]
fn diag_invalid_string_slice_casts() {
    snapshot_diag!(
        "diag_invalid_string_slice_casts",
        r#"
            package main

            fn BadCasts(s string, bs []byte, rs []rune) {
                c1 := string()
                c2 := string(bs, rs)
                c3 := string(true)
                c4 := string(3.14)
                c5 := string([]int{1, 2})
                c6 := []int(s)
                c7 := []byte(42)
                c8 := []byte(rs)
                c9 := []rune(bs)
                c10 := []byte()
                c11 := []byte(s, s)
                c12 := rune("a")
            }
        "#
    );
}

// ============================================================================
// 2. Sema Metadata, Type Alias Conflicts, and Macros
// ============================================================================

#[test]
fn type_resolutions_for_rune_and_slice_conversions() {
    let out = mink_driver::check_source(
        "test.mink",
        r#"
            package main

            fn Convert(s string, r rune) ([]byte, []rune) {
                return ([]byte(s), []rune(s))
            }
        "#,
    );
    assert!(
        !out.has_errors(),
        "unexpected errors:\n{}",
        out.render_diagnostics_plain()
    );
    let typed = out.typed.as_ref().expect("typed package missing");
    assert_eq!(typed.type_resolutions.len(), out.ast.types.len());

    // Confirm `rune` resolves to Builtin(TyId::I32) and `[]byte`/`[]rune` in TypeConv populate type_resolutions.
    let mut saw_rune_builtin = false;
    let mut saw_byte_builtin = false;
    let mut saw_typeconv_bytes = false;
    let mut saw_typeconv_runes = false;

    for idx in 0..out.ast.types.len() {
        let tid = TypeId(idx as u32);
        if let TypeKind::Named(sym) = out.ast.type_kind(tid) {
            match out.interner.resolve(sym) {
                "rune" => {
                    assert_eq!(
                        typed.type_resolutions[idx],
                        Some(TypeResolution::Builtin(TyId::I32))
                    );
                    assert_eq!(typed.type_tys[idx], TyId::I32);
                    saw_rune_builtin = true;
                }
                "byte" => {
                    assert_eq!(
                        typed.type_resolutions[idx],
                        Some(TypeResolution::Builtin(TyId::U8))
                    );
                    assert_eq!(typed.type_tys[idx], TyId::U8);
                    saw_byte_builtin = true;
                }
                _ => {}
            }
        }
    }

    for idx in 0..out.ast.exprs.len() {
        if let ExprKind::TypeConv { ty, .. } = out.ast.exprs.kind()[idx] {
            let resolved_ty = typed.type_tys[ty.index()];
            match *typed.types.kind(resolved_ty) {
                TyKind::Slice(TyId::U8) => saw_typeconv_bytes = true,
                TyKind::Slice(TyId::I32) => saw_typeconv_runes = true,
                _ => {}
            }
        }
    }

    assert!(
        saw_rune_builtin,
        "expected TypeResolution::Builtin for rune"
    );
    assert!(
        saw_byte_builtin,
        "expected TypeResolution::Builtin for byte"
    );
    assert!(
        saw_typeconv_bytes,
        "expected TypeConv []byte type resolution"
    );
    assert!(
        saw_typeconv_runes,
        "expected TypeConv []rune type resolution"
    );
}

#[test]
fn diag_rune_alias_conflicts_and_inherent_impl() {
    let conflict = mink_driver::check_source(
        "test.mink",
        r#"
            package main

            type Show interface {
                fn Code(self) int
            }

            impl Show for rune {
                fn Code(self) int { return int(self) }
            }

            impl Show for i32 {
                fn Code(self) int { return int(self) }
            }
        "#,
    );
    assert!(conflict.has_errors());
    assert!(
        conflict
            .diagnostics
            .iter()
            .any(|d| d.code.as_deref() == Some("E0253")),
        "expected E0253 conflicting impl for rune/i32:\n{}",
        conflict.render_diagnostics_plain()
    );

    let inherent = mink_driver::check_source(
        "test.mink",
        r#"
            package main

            impl rune {
                fn Foo(self) int { return int(self) }
            }
        "#,
    );
    assert!(inherent.has_errors());
    assert!(
        inherent
            .diagnostics
            .iter()
            .any(|d| d.code.as_deref() == Some("E0223")),
        "expected E0223 inherent impl on rune:\n{}",
        inherent.render_diagnostics_plain()
    );
}

#[test]
fn exec_macros_with_runes_raw_strings_and_type_conv() {
    let jit = jit!(
        r#"
            package main

            macro KindOf(x Ast) Ast {
                k := ast_kind(x)
                return ast_parse_expr("\"" + k + "\"")
            }

            macro TextOf(x Ast) Ast {
                t := ast_text(x)
                return ast_parse_expr("`" + t + "`")
            }

            macro TwiceLen(x Ast) Ast {
                return ast_parse_expr("len(" + ast_splice(x) + ") + len(" + ast_splice(x) + ")")
            }

            macro MakeRaw() Ast {
                return ast_parse_expr("`hi`")
            }

            fn Run() int {
                k_rune := KindOf!('🦀')
                k_conv := KindOf!([]byte("hi"))
                t_rune := TextOf!('a')
                t_conv := TextOf!([]byte("hi"))

                if k_rune != "rune" { return -1 }
                if k_conv != "type_conv" { return -2 }
                if t_rune != "'a'" { return -3 }
                if t_conv != `[]byte("hi")` { return -4 }

                // Expand macro inside TypeConv argument and clone TypeConv via multi-splice
                bs := []byte(MakeRaw!())
                if len(bs) != 2 || bs[0] != 'h' || bs[1] != 'i' { return -5 }

                return TwiceLen!([]byte("abc"))
            }
        "#
    );
    assert_eq!(jit.call_i64("Run"), 6);
}

// ============================================================================
// 3. In-Process JIT E2E Tests
// ============================================================================

#[test]
fn exec_rune_literals_escapes_consts_and_match() {
    let jit = jit!(
        r#"
            package main

            import "std/fmt"

            const ConstA = 'a'
            const ConstPlus1 = 'a' + 1
            const ConstOnePlus = 1 + 'a'
            const ConstInt int = 1 + 'a'
            const ConstByte byte = 'é'
            const ConstTruncByte = byte('中')
            const ConstRuneCast = rune(65)
            const ConstStrEmoji = string('😀')
            const ConstStrNeg = string(-1)
            const ConstStrStr = string("ok")

            type Box[T] struct {
                Val T
            }

            type Show interface {
                fn Code(self) int
            }

            impl Show for rune {
                fn Code(self) int {
                    return int(self)
                }
            }

            fn Id[T](x T) T {
                return x
            }

            fn Classify(r rune) int {
                match r {
                    'a' => { return 1 }
                    'é' => { return 2 }
                    '中' => { return 3 }
                    '🦀' => { return 4 }
                    '\n' => { return 5 }
                    '\0' => { return 6 }
                    _ => { return 99 }
                }
            }

            fn MatchOpt(opt Option[rune]) int {
                match opt {
                    Some('🦀') => { return 10 }
                    Some(v) => { return int(v) }
                    None => { return -1 }
                }
            }

            fn Run() int {
                // Escape coverage in rune literals
                if '\n' != 10 { return -1 }
                if '\r' != 13 { return -2 }
                if '\t' != 9 { return -3 }
                if '\0' != 0 { return -4 }
                if '\\' != 92 { return -5 }
                if '\'' != 39 { return -6 }
                if '"' != 34 || '\"' != 34 { return -7 }
                if '\x41' != 'A' { return -8 }
                if '\xFF' != 255 { return -9 }
                if '\u0041' != 'A' { return -10 }
                if '\u00e9' != 'é' { return -11 }
                if '\u{1F980}' != '🦀' { return -12 }
                if '\u{10FFFF}' != 0x10_FFFF { return -13 }

                // String escapes (\x00..=7F, \uHHHH, \u{...}, \')
                esc := "\x41\u00e9\u{1F980}\'"
                if len(esc) != 1 + 2 + 4 + 1 { return -14 }

                // Constants & arithmetic promotion
                var rA i32 = ConstA
                var rP1 i32 = ConstPlus1
                var r1P i32 = ConstOnePlus
                if rA != 97 || rP1 != 98 || r1P != 98 { return -15 }
                if ConstInt != 98 || ConstByte != 233 { return -16 }
                if ConstTruncByte != 45 { return -17 } // 20013 & 0xFF == 45
                if ConstRuneCast != 'A' { return -18 }
                if ConstStrEmoji != "😀" { return -19 }
                if ConstStrNeg != "\u{FFFD}" { return -20 }
                if ConstStrStr != "ok" { return -21 }

                // Untyped inference & promotion ('a' + 1 and 1 + 'a' both default to rune/i32)
                var x1 i32 = 'a' + 1
                var x2 i32 = 1 + 'a'
                var x3 int = 'z' - 'a'
                var b1 byte = 'é'
                if x1 != 98 || x2 != 98 || x3 != 25 || b1 != 233 { return -22 }

                // Explicit truncating cast byte('中') is valid
                if byte('中') != 45 { return -23 }

                // rune == i32 interchangeability, generics, first-class Id[rune], maps, interfaces
                bx := Box[rune]{Val: '🦀'}
                var bx_i32 Box[i32] = bx
                f := Id[rune]
                if f(bx_i32.Val) != '🦀' { return -24 }

                m := map[rune]int{'a': 10, '🦀': 20}
                if len(m) != 2 { return -25 }

                var sh Show = 'A'
                if sh.Code() != 65 { return -26 }
                r_local := 'B'
                if r_local.Code() != 66 { return -27 }

                // Match on rune & Option[rune]
                if Classify('a') != 1 || Classify('é') != 2 || Classify('中') != 3 { return -28 }
                if Classify('🦀') != 4 || Classify('\n') != 5 || Classify('\0') != 6 { return -29 }
                if Classify('z') != 99 { return -30 }
                if MatchOpt(Some('🦀')) != 10 || MatchOpt(Some('a')) != 97 || MatchOpt(None) != -1 {
                    return -31
                }

                // std/fmt Sprintf with rune literal (defaults to i32 -> signed int 97)
                if fmt.Sprintf("%v", 'a') != "97" { return -32 }

                return 42
            }
        "#
    );
    assert_eq!(jit.call_i64("Run"), 42);
}

#[test]
fn exec_raw_string_literals() {
    let jit = jit!(
        r#"
            package main

            const RawConst = `line1\n"quoted"\t'single'`

            fn Run() int {
                empty := ``
                if len(empty) != 0 || empty != "" { return -1 }

                // Verbatim backslashes and quotes (no escape processing)
                s := `\n\r\t\0\x41\u0041\\"'`
                if len(s) != 22 { return -2 }
                if s[0] != '\\' || s[1] != 'n' { return -3 }

                // Multi-line raw string (newlines inside do NOT trigger ASI)
                multi := `first
second
third`
                if multi != "first\nsecond\nthird" { return -4 }

                // Unicode & comments preserved verbatim inside raw string
                u := `// not a comment /* block */ café 🦀`
                if u != "// not a comment /* block */ café 🦀" { return -5 }

                // Const raw string & concatenation
                if RawConst != "line1\\n\"quoted\"\\t'single'" { return -6 }
                joined := `foo` + `bar`
                if joined != "foobar" { return -7 }

                return 100
            }
        "#
    );
    assert_eq!(jit.call_i64("Run"), 100);

    // Explicit CRLF inside raw string: `\r` stripped per Go spec!
    let crlf_src = "package main\nfn Run() int {\n    s := `a\r\nb\r\nc`\n    if s == \"a\\nb\\nc\" && len(s) == 5 { return 1 }\n    return 0\n}\n";
    let mut out = mink_driver::check_source("crlf.mink", crlf_src);
    assert!(!out.has_errors(), "{}", out.render_diagnostics_plain());
    let jit_crlf = out.compile_jit().expect("JIT failed");
    assert_eq!(jit_crlf.call_i64("Run"), 1);
}

#[test]
fn exec_for_range_utf8_strings() {
    let jit = jit!(
        r#"
            package main

            fn GenericCount[T](s string, extra T) int {
                kept_extra := extra
                n := 0
                for _, r := range s {
                    if r == '🦀' {
                        n += 10
                    } else {
                        n += 1
                    }
                }
                return n
            }

            fn Run() int {
                s := "aé中🦀!"
                // Byte length is 1 + 2 + 3 + 4 + 1 = 11
                if len(s) != 11 { return -1 }

                // 1. Exact (byte_offset, rune) pairs via `for i, r := range s`
                offsets := make([]int, 0)
                runes := make([]rune, 0)
                for i, r := range s {
                    offsets = append(offsets, i)
                    runes = append(runes, r)
                    // Mutating loop variables must NOT affect iteration
                    i = 999
                    r = 'Z'
                }
                if len(offsets) != 5 || len(runes) != 5 { return -2 }
                if offsets[0] != 0 || offsets[1] != 1 || offsets[2] != 3 || offsets[3] != 6 || offsets[4] != 10 {
                    return -3
                }
                if runes[0] != 'a' || runes[1] != 'é' || runes[2] != '中' || runes[3] != '🦀' || runes[4] != '!' {
                    return -4
                }

                // 2. All other loop header forms: `for i := range s`, `for _, r := range s`, `for i, _ := range s`, `for _, _ := range s`, `for range s`
                off_sum := 0
                for i := range s {
                    off_sum += i
                }
                if off_sum != 0 + 1 + 3 + 6 + 10 { return -5 }

                bare_count := 0
                for range s {
                    bare_count += 1
                }
                if bare_count != 5 { return -6 }

                discard_count := 0
                for _, _ := range s {
                    discard_count += 1
                }
                if discard_count != 5 { return -7 }

                idx_only_sum := 0
                for i, _ := range s {
                    idx_only_sum += i
                }
                if idx_only_sum != 20 { return -8 }

                // 3. Empty string -> 0 iterations
                empty_count := 0
                for _, _ := range "" {
                    empty_count += 1
                }
                if empty_count != 0 { return -9 }

                // 4. `continue` on first, multi-byte, and invalid runes MUST step by width (never infinite-loop)
                kept := 0
                for i, r := range s {
                    if i == 0 || r == 'é' || r == '🦀' {
                        continue
                    }
                    kept += 1
                }
                if kept != 2 { return -10 } // '中' and '!'

                // 5. `break` mid-string
                before_crab := 0
                for _, r := range s {
                    if r == '🦀' {
                        break
                    }
                    before_crab += 1
                }
                if before_crab != 3 { return -11 }

                // 6. Closure capture of per-iteration `i` and `r` (Storage::Heap)
                fns := make([]fn() int, 0)
                for i, r := range s {
                    fns = append(fns, fn() int { return i * 1000000 + int(r) })
                }
                if len(fns) != 5 { return -12 }
                if fns[0]() != int('a') { return -13 }
                if fns[3]() != 6 * 1000000 + int('🦀') { return -14 }

                // 7. Generic function containing `for range s`
                if GenericCount(s, true) != 14 { return -15 }

                // 8. Invalid UTF-8 sequences built via string([]byte{...}):
                // overlong 2B (C0 80), surrogate U+D800 (ED A0 80), >U+10FFFF (F4 90 80 80),
                // truncated 3B before 'A' (E2 82 41), valid '🦀' (F0 9F A6 80), lone cont (80), bad lead (FF)
                bad_bytes := []byte{
                    0xC0, 0x80,
                    0xED, 0xA0, 0x80,
                    0xF4, 0x90, 0x80, 0x80,
                    0xE2, 0x82, 0x41,
                    0xF0, 0x9F, 0xA6, 0x80,
                    0x80,
                    0xFF,
                }
                bad_s := string(bad_bytes)
                range_runes := make([]rune, 0)
                range_offs := make([]int, 0)
                for i, r := range bad_s {
                    range_offs = append(range_offs, i)
                    range_runes = append(range_runes, r)
                    if r == 0xFFFD {
                        continue
                    }
                }
                conv_runes := []rune(bad_s)
                if len(range_runes) != len(conv_runes) { return -16 }
                // Total bytes = 18; '🦀' takes 4 bytes -> 15 runes total!
                if len(range_runes) != 15 { return -17 }
                for k := 0; k < len(range_runes); k += 1 {
                    if range_runes[k] != conv_runes[k] { return -18 }
                }
                // Check specific positions:
                // 0..=10: 11 invalid bytes (0xFFFD), 11: 'A' at byte 11, 12: '🦀' at byte 12 (width 4), 13: 0xFFFD at byte 16, 14: 0xFFFD at byte 17
                if range_runes[0] != 0xFFFD || range_runes[10] != 0xFFFD { return -19 }
                if range_runes[11] != 'A' || range_offs[11] != 11 { return -20 }
                if range_runes[12] != '🦀' || range_offs[12] != 12 { return -21 }
                if range_runes[13] != 0xFFFD || range_offs[13] != 16 { return -22 }
                if range_runes[14] != 0xFFFD || range_offs[14] != 17 { return -23 }

                return 77
            }
        "#
    );
    assert_eq!(jit.call_i64("Run"), 77);
}

#[test]
fn exec_string_byte_rune_conversions_and_gc_safety() {
    let jit = jit!(
        r#"
            package main

            type Holder struct {
                S string
                B []byte
                R []rune
            }

            fn IdSlice[T](xs []T) []T {
                return []T(xs)
            }

            fn Run() int {
                // 1. []byte(s) on .rodata literal & heap string: copy isolation + append + empty
                lit := "hello"
                bs := []byte(lit)
                if len(bs) != 5 || bs[0] != 'h' || bs[4] != 'o' { return -1 }
                bs[0] = 'H'
                if lit != "hello" { return -2 }
                bs = append(bs, '!')
                if string(bs) != "Hello!" { return -3 }

                heap_s := lit + " world"
                hbs := []byte(heap_s)
                hbs[0] = 'X'
                if heap_s != "hello world" { return -4 }

                empty_bs := []byte("")
                if len(empty_bs) != 0 { return -5 }

                // Alias []u8(s) and postfix chaining
                u8s := []u8("ab")
                if len(u8s) != 2 || []byte("xy")[1] != 'y' { return -6 }
                []byte("xy")[0] = 'z'

                // 2. string(bs): copy isolation, empty/nil, embedded NUL, raw invalid UTF-8
                src_bs := []byte{'A', 0, 0xFF, 'B'}
                s_from_bs := string(src_bs)
                src_bs[0] = 'Q'
                if len(s_from_bs) != 4 || s_from_bs[0] != 'A' || s_from_bs[1] != 0 || s_from_bs[2] != 0xFF || s_from_bs[3] != 'B' {
                    return -7
                }
                if string(make([]byte, 0)) != "" { return -8 }

                // 3. string(r) & string(int_widths): valid, NUL, invalid, 64-bit non-wraparound
                if string('A') != "A" { return -9 }
                nul_s := string('\0')
                if len(nul_s) != 1 || nul_s[0] != 0 { return -10 }
                if string('é') != "é" || string('中') != "中" || string('🦀') != "🦀" { return -11 }

                // Invalid scalars -> U+FFFD (3 bytes: EF BF BD)
                rep := "\u{FFFD}"
                if string(rune(-1)) != rep { return -12 }
                if string(rune(0xD800)) != rep { return -13 }
                if string(rune(0xDFFF)) != rep { return -14 }
                if string(rune(0x11_0000)) != rep { return -15 }

                // All integer width edge cases (no 64-bit truncation wraparound!)
                var big_i64 int = 0x1_0000_0041
                if string(big_i64) != rep { return -16 }
                var neg_i64 int = -42
                if string(neg_i64) != rep { return -17 }
                var neg_i8 i8 = -1
                if string(neg_i8) != rep { return -18 }
                var pos_u8 u8 = 0xFF
                if string(pos_u8) != "ÿ" { return -19 }
                var big_u64 u64 = 0x1_0000_0041
                if string(big_u64) != rep { return -20 }
                var big_u32 u32 = 0x8000_0041
                if string(big_u32) != rep { return -21 }
                if string(65) != "A" { return -22 }

                // 4. []rune(s), []i32(s), string(rs)
                uni := "aé中🦀"
                rs := []rune(uni)
                if len(rs) != 4 || rs[0] != 'a' || rs[1] != 'é' || rs[2] != '中' || rs[3] != '🦀' {
                    return -23
                }
                if []rune("🦀")[0] != '🦀' { return -24 }
                i32s := []i32(uni)
                if len(i32s) != 4 || string(i32s) != uni { return -25 }
                if len([]rune("")) != 0 || string(make([]rune, 0)) != "" { return -26 }

                bad_rs := []rune{'a', rune(-1), rune(0xD800), '🦀', rune(0x11_0000)}
                if string(bad_rs) != "a\u{FFFD}\u{FFFD}🦀\u{FFFD}" { return -27 }

                // 5. Identity conversions (string(s), []byte(bs), generic []T(xs))
                if string(uni) != uni { return -28 }
                same_bs := []byte(bs)
                if len(same_bs) != len(bs) || same_bs[0] != bs[0] { return -29 }
                id_rs := IdSlice(rs)
                if len(id_rs) != 4 || id_rs[3] != '🦀' { return -30 }

                // 6. GC stress with Yuasa write barrier on heap struct field overwrites
                h := Holder{S: "init", B: []byte("init"), R: []rune("init")}
                hp := &h
                for iter := 0; iter < 120; iter += 1 {
                    hp.B = []byte("aé中🦀")
                    hp.S = string(hp.B)
                    hp.R = []rune(hp.S)
                    hp.S = string(hp.R)
                    hp.S = string('🦀') + hp.S
                    if iter % 20 == 0 {
                        gc()
                    }
                    if hp.S != "🦀aé中🦀" { return -31 }
                }
                // Overwrite heap fields with empty results & trigger GC
                hp.S = string(make([]byte, 0))
                hp.B = []byte("")
                hp.R = []rune("")
                gc()
                if len(hp.S) != 0 || len(hp.B) != 0 || len(hp.R) != 0 { return -32 }

                return 123
            }
        "#
    );
    assert_eq!(jit.call_i64("Run"), 123);
}

#[test]
fn exec_numeric_literals_valid_underscores() {
    let jit = jit!(
        r#"
            package main

            type NumMethod interface {
                fn PlusOne(self) int
            }

            impl NumMethod for int {
                fn PlusOne(self) int {
                    return self + 1
                }
            }

            fn Run() int {
                dec := 1_000_000
                hex := 0xFF_00
                bin := 0b1100_0011
                oct := 0o7_5_5
                z := 0_0
                if dec != 1000000 || hex != 65280 || bin != 195 || oct != 493 || z != 0 {
                    return -1
                }
                if 0x1e5 != 485 || 0x1e+5 != 35 { return -2 }

                f1 := 1_2.5_0
                f2 := 1_0e+1_0
                f3 := 5_0e-1
                if f1 != 12.5 || f2 != 100000000000.0 || f3 != 5.0 { return -3 }

                // Ensure `1.PlusOne()` still parses as integer + method call, not float!
                if 1.PlusOne() != 2 { return -4 }

                return 55
            }
        "#
    );
    assert_eq!(jit.call_i64("Run"), 55);
}

// ============================================================================
// 4. In-Process AOT ELF Link Smoke Test (NEVER executes the binary)
// ============================================================================

#[test]
fn aot_links_m1b_runes_raw_strings_range_and_casts() {
    let obj_bytes = compile_aot_object!(
        r#"
            package main

            import "std/fmt"

            fn main() {
                raw := `aé中🦀\n`
                bs := []byte(raw)
                s1 := string(bs)
                rs := []rune(s1)
                s2 := string(rs)
                s3 := string('🦀')
                total := 0
                for i, r := range s2 {
                    total += i + int(r)
                }
                fmt.Println(total, s3)
            }
        "#
    );
    assert!(obj_bytes.len() > 256);

    let rt_lib = mink_codegen::find_runtime_staticlib()
        .expect("libmink_rt.a should exist; build with `cargo build -p mink-rt`");
    let exe_path = unique_temp_path("m1b_bin");
    let link_res = mink_codegen::link_executable(&obj_bytes, &exe_path, &rt_lib);
    assert!(
        link_res.is_ok(),
        "linking M1b executable failed: {:?}",
        link_res.err()
    );

    let bytes = std::fs::read(&exe_path).expect("linked executable should exist on disk");
    let mode = std::fs::metadata(&exe_path)
        .expect("metadata")
        .permissions()
        .mode();
    let _ = std::fs::remove_file(&exe_path);

    assert!(bytes.starts_with(b"\x7fELF"), "expected ELF header");
    assert_ne!(mode & 0o111, 0, "expected executable permission bits");
}

// ============================================================================
// 5. M1b Regression Tests (Const Shifts/Promotion + Subscript Disambiguation)
// ============================================================================

#[test]
fn exec_const_shifts_and_compound_rune_promotion() {
    let src = r#"
        package main

        const Big = 1 << '\x28'
        const CS = string(Big)
        const RShiftHi = 0x1_0000_0000 >> '\x01'
        const RShiftSimple = 1024 >> '\x02'
        const RuneShift = 'a' << 1
        const MixedU8 = 1 << u8(3)
        const MixedU64 = u64(1) << '\x28'
        const NarrowI32 i32 = 1 << 31
        const NarrowNeg = NarrowI32 < 0

        const NegPlus = -1 + 'a'
        const ChainPlus = 1 + 2 + 'a'
        const NestedRight1 = 1 + ('a' + 1)
        const NestedRight2 = 1 + (1 + 'a')
        const BaseA = 'a'
        const OnePlusA = 1 + BaseA
        const FwdOnePlus = 1 + FwdA
        const FwdA = 'a'
        const BaseB = 'a' + 1
        const OnePlusB = 1 + BaseB
        const ExplicitInt int = -1 + 'a'
        const ShiftPlusRune = (1 << '\x02') + 'a'
        const BitNotPlus = ^0 + 'a'
        const ShiftCompoundRhs = 1 << (1 + '\x02')
        const RuneShiftExpr = 1 + ('a' << 1)
        const CmpEq = 1 + 96 == 'a'

        fn ReturnShift() int {
            return RShiftSimple
        }

        fn ExpectRune(r rune) int {
            return int(r)
        }

        fn Run() int {
            if int(Big) != 1099511627776 { return -1 }
            if CS != "\u{FFFD}" || CS != string(Big) { return -2 }
            if int(RShiftHi) != 2147483648 { return -3 }
            if ReturnShift() != 256 { return -4 }
            if ExpectRune(RuneShift) != 194 { return -5 }
            if MixedU8 != 8 { return -6 }
            var u64_val u64 = MixedU64
            if u64_val != 1099511627776 { return -7 }
            if !NarrowNeg || !(NarrowI32 < 0) || int(NarrowI32) != -2147483648 { return -8 }

            if ExpectRune(NegPlus) != 96 { return -9 }
            if ExpectRune(ChainPlus) != 100 { return -10 }
            if ExpectRune(NestedRight1) != 99 { return -11 }
            if ExpectRune(NestedRight2) != 99 { return -12 }
            if ExpectRune(OnePlusA) != 98 { return -13 }
            if ExpectRune(FwdOnePlus) != 98 { return -14 }
            if ExpectRune(OnePlusB) != 99 { return -15 }
            var ei int = ExplicitInt
            if ei != 96 { return -16 }
            if ExpectRune(ShiftPlusRune) != 101 { return -17 }
            if ExpectRune(BitNotPlus) != 96 { return -18 }
            if ShiftCompoundRhs != 8 { return -19 }
            if ExpectRune(RuneShiftExpr) != 195 { return -20 }
            if !CmpEq { return -21 }

            // Local const shifts and compound rune promotion
            const la = 'a'
            const lx = -1 + la
            const lbig = 1 << '\x28'
            const lcs = string(lbig)
            if ExpectRune(lx) != 96 { return -22 }
            if lbig != 1099511627776 || lcs != string(lbig) { return -23 }

            return 77
        }
    "#;

    let mut out = mink_driver::check_source("const_shifts.mink", src);
    assert!(
        !out.has_errors(),
        "unexpected errors:\n{}",
        out.render_diagnostics_plain()
    );

    let typed = out.typed.as_ref().expect("typed package missing");
    let find_const = |name: &str| {
        typed
            .consts
            .iter()
            .find(|c| out.interner.resolve(c.name) == name)
            .unwrap_or_else(|| panic!("missing const `{name}`"))
    };

    assert_eq!(find_const("Big").ty, TyId::INT);
    assert_eq!(find_const("Big").value, ConstValue::Int(1_099_511_627_776));
    assert_eq!(find_const("RShiftHi").ty, TyId::INT);
    assert_eq!(find_const("RShiftHi").value, ConstValue::Int(2_147_483_648));
    assert_eq!(find_const("RShiftSimple").ty, TyId::INT);
    assert_eq!(find_const("RShiftSimple").value, ConstValue::Int(256));
    assert_eq!(find_const("RuneShift").ty, TyId::I32);
    assert_eq!(find_const("RuneShift").value, ConstValue::Int(194));
    assert_eq!(find_const("MixedU8").ty, TyId::INT);
    assert_eq!(find_const("MixedU8").value, ConstValue::Int(8));
    assert_eq!(find_const("MixedU64").ty, TyId::U64);
    assert_eq!(
        find_const("MixedU64").value,
        ConstValue::Uint(1_099_511_627_776)
    );
    assert_eq!(find_const("NarrowI32").ty, TyId::I32);
    assert_eq!(
        find_const("NarrowI32").value,
        ConstValue::Int(i64::from(i32::MIN))
    );
    assert_eq!(find_const("NegPlus").ty, TyId::I32);
    assert_eq!(find_const("NegPlus").value, ConstValue::Int(96));
    assert_eq!(find_const("ChainPlus").ty, TyId::I32);
    assert_eq!(find_const("ChainPlus").value, ConstValue::Int(100));
    assert_eq!(find_const("NestedRight1").ty, TyId::I32);
    assert_eq!(find_const("NestedRight1").value, ConstValue::Int(99));
    assert_eq!(find_const("NestedRight2").ty, TyId::I32);
    assert_eq!(find_const("NestedRight2").value, ConstValue::Int(99));
    assert_eq!(find_const("OnePlusA").ty, TyId::I32);
    assert_eq!(find_const("OnePlusA").value, ConstValue::Int(98));
    assert_eq!(find_const("FwdOnePlus").ty, TyId::I32);
    assert_eq!(find_const("FwdOnePlus").value, ConstValue::Int(98));
    assert_eq!(find_const("OnePlusB").ty, TyId::I32);
    assert_eq!(find_const("OnePlusB").value, ConstValue::Int(99));
    assert_eq!(find_const("ExplicitInt").ty, TyId::INT);
    assert_eq!(find_const("ExplicitInt").value, ConstValue::Int(96));

    let jit_prog = out.compile_jit().expect("JIT failed");
    assert_eq!(jit_prog.call_i64("Run"), 77);

    // Cross-package compound rune const promotion
    let pkg_files = [
        ("dep/dep.mink", "package dep\nconst RuneA = 'a'\n"),
        (
            "main.mink",
            r#"
                package main

                import "dep"

                const Cross = 1 + dep.RuneA

                fn Run() int {
                    var r rune = Cross
                    return int(r)
                }
            "#,
        ),
    ];
    let mut pkg_out = mink_driver::check_packages(&pkg_files);
    assert!(
        !pkg_out.has_errors(),
        "cross-package const rune promotion failed:\n{}",
        pkg_out.render_diagnostics_plain()
    );
    let pkg_jit = pkg_out.compile_jit().expect("cross-package JIT failed");
    assert_eq!(pkg_jit.call_i64("Run"), 98);
}

#[test]
fn diag_const_shift_errors() {
    let cases = [
        ("neg_shift", "package main\nconst X = 1 << -1\n", "E0291"),
        ("overflow_i64", "package main\nconst X = 1 << 64\n", "E0291"),
        (
            "overflow_rune",
            "package main\nconst X = 'a' << 32\n",
            "E0291",
        ),
        (
            "overflow_u8",
            "package main\nconst X = u8(1) << 8\n",
            "E0291",
        ),
        (
            "overflow_u64_rhs",
            "package main\nconst X = 1 << u64(64)\n",
            "E0291",
        ),
        (
            "non_int_rhs",
            "package main\nconst X = 1 << \"a\"\n",
            "E0291",
        ),
        (
            "non_int_lhs",
            "package main\nconst X = \"a\" << 1\n",
            "E0291",
        ),
        (
            "type_mismatch_rhs",
            "package main\nconst X = 1 + \"a\"\n",
            "E0206",
        ),
    ];

    for (label, src, expected_code) in cases {
        let out = mink_driver::check_source(&format!("{label}.mink"), src);
        assert!(out.has_errors(), "case `{label}` should fail");
        assert!(
            out.diagnostics
                .iter()
                .any(|d| d.code.as_deref() == Some(expected_code)),
            "case `{label}` expected `{expected_code}`, got:\n{}",
            out.render_diagnostics_plain()
        );
    }
}

#[test]
fn exec_subscript_conversions_and_generic_instantiations() {
    let jit = jit!(
        r#"
            package main

            type Point struct {
                X int
            }

            type Box[T] struct {
                Val T
            }

            impl[T] Box[T] {
                fn New(v T) Box[T] {
                    return Box[T]{Val: v}
                }
            }

            type Pair[A, B] struct {
                First A
                Second B
            }

            fn Id[T](x T) T {
                return x
            }

            fn UnwrapOr(opt Option[int], fallback int) int {
                match opt {
                    Some(v) => { return v }
                    None => { return fallback }
                }
            }

            fn RuneCode(r rune) int {
                return int(r)
            }

            fn Split(n int) (rune, int) {
                return (rune(n), n + 1)
            }

            fn Run() int {
                // 1. Subscript conversions in rvalue and lvalue positions
                ms := make(map[string]int)
                bs := []byte("hi")
                ms[string(bs)] = 42
                if UnwrapOr(ms[string(bs)], -1) != 42 { return -1 }

                r := '🦀'
                ms[string(r)] = 7
                if UnwrapOr(ms[string(r)], -1) != 7 { return -2 }

                mr := make(map[rune]int)
                x := 97
                mr[rune(x)] = 19
                if UnwrapOr(mr[rune(x)], -1) != 19 { return -3 }

                xs := []int{10, 20, 30}
                idx := rune(1)
                if xs[int(idx)] != 20 { return -4 }
                xs[int(idx)] = 99
                if xs[int(idx)] != 99 { return -5 }
                xs[int(idx)] += 1
                if xs[1] != 100 { return -6 }

                // 2. Nested slice/conversion indexing and slice/struct literals inside subscripts
                s := "Aé中🦀"
                mb := make(map[byte]int)
                mb[[]byte(s)[0]] = 11
                if UnwrapOr(mb[[]byte(s)[0]], -1) != 11 { return -7 }
                if UnwrapOr(mb[[]byte{65}[0]], -1) != 11 { return -8 }

                mr[[]rune(s)[3]] = 22
                if UnwrapOr(mr[[]rune(s)[3]], -1) != 22 { return -9 }

                ms[string([]byte("abcd")[1:3])] = 33
                if UnwrapOr(ms[string([]byte("abcd")[1:3])], -1) != 33 { return -10 }

                xs[Point{X: 2}.X] = 55
                if xs[Point{X: 2}.X] != 55 { return -11 }

                // Calling a function retrieved via a map lookup keyed by `string(bs)`
                fm := make(map[string]fn(int) int)
                fm[string(bs)] = fn(v int) int { return v * 3 }
                match fm[string(bs)] {
                    Some(cb) => {
                        if cb(5) != 15 { return -12 }
                    }
                    None => { return -13 }
                }

                // 3. All valid generic instantiations remain classified as GenericInst / GenericStructLit
                f_rune := Id[rune]
                if f_rune('a') != 'a' { return -14 }

                f_str := Id[string]
                if f_str("ok") != "ok" { return -15 }

                f_byte := Id[byte]
                if f_byte(65) != 65 { return -16 }

                f_rslice := Id[[]rune]
                if len(f_rslice([]rune("hi"))) != 2 { return -17 }

                f_bslice := Id[[]byte]
                if len(f_bslice([]byte("hi"))) != 2 { return -18 }

                f_fn1 := Id[fn(rune) int]
                if f_fn1(RuneCode)('A') != 65 { return -19 }

                f_fn2 := Id[fn(int) (rune, int)]
                pair_res := f_fn2(Split)(66)
                if pair_res.0 != 'B' || pair_res.1 != 67 { return -20 }

                f_tup := Id[(rune, int)]
                t1 := f_tup(('z', 5))
                t2 := Id[(rune, int)](('y', 6))
                if t1.0 != 'z' || t1.1 != 5 || t2.0 != 'y' || t2.1 != 6 { return -21 }

                f_map_bs := Id[map[string][]byte]
                mbs := make(map[string][]byte)
                mbs["k"] = []byte("v")
                if len(f_map_bs(mbs)) != 1 { return -22 }

                f_map_tup := Id[map[string](int, rune)]
                mtup := make(map[string](int, rune))
                mtup["k"] = (1, 'a')
                if len(f_map_tup(mtup)) != 1 { return -23 }

                f_opt := Id[Option[rune]]
                match f_opt(Some('🦀')) {
                    Some(v) => {
                        if v != '🦀' { return -24 }
                    }
                    None => { return -25 }
                }

                bx := Box[rune].New('🦀')
                if bx.Val != '🦀' { return -26 }

                pr := Pair[rune, []byte]{First: 'a', Second: []byte("hi")}
                if pr.First != 'a' || len(pr.Second) != 2 { return -27 }

                return 88
            }
        "#
    );
    assert_eq!(jit.call_i64("Run"), 88);

    // Qualified package call inside subscript: `m[helper.Key(x)]`
    let pkg_files = [
        (
            "helper/helper.mink",
            r#"
                package helper

                fn Key(x int) string {
                    if x == 1 { return "one" }
                    return "other"
                }
            "#,
        ),
        (
            "main.mink",
            r#"
                package main

                import "helper"

                fn Run() int {
                    m := make(map[string]int)
                    m[helper.Key(1)] = 123
                    match m[helper.Key(1)] {
                        Some(v) => { return v }
                        None => { return -1 }
                    }
                }
            "#,
        ),
    ];
    let mut pkg_out = mink_driver::check_packages(&pkg_files);
    assert!(
        !pkg_out.has_errors(),
        "qualified subscript call failed:\n{}",
        pkg_out.render_diagnostics_plain()
    );
    let pkg_jit = pkg_out
        .compile_jit()
        .expect("qualified subscript JIT failed");
    assert_eq!(pkg_jit.call_i64("Run"), 123);
}

#[test]
fn parse_subscript_conversions_never_misclassified_as_generic() {
    // Forms that may fail later in sema (e.g., slice indexed by `rune`, or `[]byte` map key,
    // or struct literal map key) MUST still parse cleanly as `ExprKind::Index` with zero
    // parser diagnostics (no `E0111` generic-instantiation misclassification).
    let src = r#"
        package main

        type Point struct {
            X int
        }

        fn ParseOnly(xs []int, m map[string]int, s string, x int) {
            a := xs[rune(x)]
            xs[rune(x)] = 99
            b := m[[]byte(s)[1:3]]
            c := m[Point{X: 1}]
        }
    "#;
    let parsed = mink_driver::parse_source("subscript_parse.mink", src);
    assert!(
        !parsed.has_errors(),
        "parser should classify all subscript expressions as Index, got:\n{}",
        parsed.render_diagnostics_plain()
    );
    assert!(
        !parsed
            .ast
            .exprs
            .kind()
            .iter()
            .any(|k| matches!(k, ExprKind::GenericInst { .. })),
        "no expression in ParseOnly should be classified as GenericInst"
    );
    let index_count = parsed
        .ast
        .exprs
        .kind()
        .iter()
        .filter(|k| matches!(k, ExprKind::Index { .. }))
        .count();
    assert_eq!(index_count, 4, "expected 4 Index expressions in ParseOnly");

    // Confirm `xs[rune(x)]` produces clean sema `E0206` (not parser `E0111`).
    let checked = mink_driver::check_source(
        "slice_rune_idx.mink",
        "package main\nfn F(xs []int, x int) int { return xs[rune(x)] }\n",
    );
    assert!(checked.has_errors());
    assert!(
        checked
            .diagnostics
            .iter()
            .all(|d| d.code.as_deref() == Some("E0206")),
        "expected only E0206 for xs[rune(x)], got:\n{}",
        checked.render_diagnostics_plain()
    );
}

#[test]
fn exec_unambiguous_generic_insts_tuples_unit_and_nested() {
    let jit = jit!(
        r#"
            package main

            type Point struct {
                X int
            }

            type Node struct {
                Y int
            }

            type Box[T] struct {
                Val T
            }

            type Pair[A, B] struct {
                First A
                Second B
            }

            type Holder struct {
                field []int
            }

            fn Bump[T](x T) int {
                return 77
            }

            fn Id[T](x T) T {
                return x
            }

            fn ShadowInt(xs []int) int {
                int := 0
                return xs[(int)]
            }

            fn ShadowRune(xs []int) int {
                rune := 1
                return xs[(rune)]
            }

            fn Run() int {
                // 1. Unit tuple type argument `Bump[()]` must NOT silently miscompile as Index
                f_bump := Bump[()]
                if f_bump(()) != 77 { return -1 }

                // 2. Multi-element tuple type arguments (regardless of first element being user type vs builtin)
                f_pt_int := Id[(Point, int)]
                t1 := f_pt_int((Point{X: 7}, 9))
                if t1.0.X + t1.1 != 16 { return -2 }

                f_pt_rune := Id[(Point, rune)]
                t2 := f_pt_rune((Point{X: 5}, 'A'))
                if t2.0.X + int(t2.1) != 70 { return -3 }

                f_rune_pt := Id[(rune, Point)]
                t3 := f_rune_pt(('B', Point{X: 4}))
                if int(t3.0) + t3.1.X != 70 { return -4 }

                // 3. Nested generic type arguments
                f_box_rune := Id[Box[rune]]
                b1 := f_box_rune(Box[rune]{Val: '🦀'})
                if b1.Val != '🦀' { return -5 }

                f_box_box := Id[Box[Box[rune]]]
                b2 := f_box_box(Box[Box[rune]]{Val: Box[rune]{Val: 'Z'}})
                if b2.Val.Val != 'Z' { return -6 }

                f_pair_pn := Id[Pair[Point, Node]]
                pr := f_pair_pn(Pair[Point, Node]{First: Point{X: 11}, Second: Node{Y: 22}})
                if pr.First.X + pr.Second.Y != 33 { return -7 }

                f_box_unit := Id[Box[()]]
                bu := f_box_unit(Box[()]{Val: ()})
                if f_bump(bu.Val) != 77 { return -8 }

                f_box_tup := Id[Box[(Point, int)]]
                bt := f_box_tup(Box[(Point, int)]{Val: (Point{X: 10}, 20)})
                if bt.Val.0.X + bt.Val.1 != 30 { return -9 }

                // 4. Parenthesized shadowed local variables and nested value indexing remain Index
                xs := []int{10, 20, 30}
                if ShadowInt(xs) != 10 { return -10 }
                if ShadowRune(xs) != 20 { return -11 }

                i := 2
                p := &i
                a := []int{1, 2, 0}
                s := Holder{field: []int{2, 0, 1}}
                if xs[(i)] != 30 { return -12 }
                if xs[((i))] != 30 { return -13 }
                if xs[(*p)] != 30 { return -14 }
                if xs[a[i]] != 10 { return -15 }
                if xs[s.field[i]] != 20 { return -16 }

                return f_bump(())
            }
        "#
    );
    assert_eq!(jit.call_i64("Run"), 77);

    // Multi-package nested qualified generic instantiation: `f := Id[pkg.Box[rune]]`
    let pkg_files = [
        (
            "pkg/pkg.mink",
            r#"
                package pkg

                type Box[T] struct {
                    Val T
                }
            "#,
        ),
        (
            "main.mink",
            r#"
                package main

                import "pkg"

                fn Id[T](x T) T {
                    return x
                }

                fn Run() int {
                    f := Id[pkg.Box[rune]]
                    b := f(pkg.Box[rune]{Val: 'A'})
                    return int(b.Val)
                }
            "#,
        ),
    ];
    let mut pkg_out = mink_driver::check_packages(&pkg_files);
    assert!(
        !pkg_out.has_errors(),
        "qualified nested generic instantiation failed:\n{}",
        pkg_out.render_diagnostics_plain()
    );
    let pkg_jit = pkg_out
        .compile_jit()
        .expect("qualified nested generic instantiation JIT failed");
    assert_eq!(pkg_jit.call_i64("Run"), 65);
}

#[test]
fn parse_unambiguous_generic_insts_vs_parenthesized_and_nested_indexes() {
    let index_src = r#"
        package main

        fn Indexes(xs []int, a []int, s Holder, m map[int]int, i int, k int, p *int) {
            int := 0
            v1 := xs[(int)]
            rune := 1
            v2 := xs[(rune)]
            v3 := xs[(i)]
            v4 := xs[((i))]
            v5 := xs[(*p)]
            v6 := xs[a[i]]
            v7 := xs[s.field[i]]
            v8 := xs[m[k]]
        }
    "#;
    let parsed_indexes = mink_driver::parse_source("index_disambig.mink", index_src);
    assert!(
        !parsed_indexes.has_errors(),
        "parenthesized and nested indexes should parse without errors:\n{}",
        parsed_indexes.render_diagnostics_plain()
    );
    assert!(
        !parsed_indexes
            .ast
            .exprs
            .kind()
            .iter()
            .any(|k| matches!(k, ExprKind::GenericInst { .. })),
        "no expression in Indexes should be classified as GenericInst"
    );
    let index_count = parsed_indexes
        .ast
        .exprs
        .kind()
        .iter()
        .filter(|k| matches!(k, ExprKind::Index { .. }))
        .count();
    assert_eq!(index_count, 11, "expected 11 Index expressions in Indexes");

    let generic_src = r#"
        package main

        fn Generics() {
            f1 := Bump[()]
            f2 := Id[(Point, int)]
            f3 := Id[(Point, rune)]
            f4 := Id[(rune, Point)]
            f5 := Id[Box[rune]]
            f6 := Id[pkg.Box[rune]]
            f7 := Id[Box[Box[rune]]]
            f8 := Id[Pair[Point, Node]]
            f9 := Id[Box[()]]
            f10 := Id[Box[(Point, int)]]
        }
    "#;
    let parsed_generics = mink_driver::parse_source("generic_disambig.mink", generic_src);
    assert!(
        !parsed_generics.has_errors(),
        "unambiguous generic instantiations should parse without errors:\n{}",
        parsed_generics.render_diagnostics_plain()
    );
    assert!(
        !parsed_generics
            .ast
            .exprs
            .kind()
            .iter()
            .any(|k| matches!(k, ExprKind::Index { .. })),
        "no expression in Generics should be classified as Index"
    );
    let generic_count = parsed_generics
        .ast
        .exprs
        .kind()
        .iter()
        .filter(|k| matches!(k, ExprKind::GenericInst { .. }))
        .count();
    assert_eq!(
        generic_count, 10,
        "expected 10 GenericInst expressions in Generics"
    );
}

#[test]
fn exec_zst_aggregate_preserves_slice_bounds_checks() {
    // `mink_rt_bounds_check` aborts the process via `mink_rt_panic` in production;
    // overriding only that symbol for this JIT instance routes OOB traps through
    // `mink_rt_panic_raise` so every OOB case is verified end-to-end in-process via
    // Mink's `defer` + `recover()`.
    extern "C" fn recoverable_bounds_check(idx: i64, len: i64) {
        if idx < 0 || idx >= len {
            let msg = b"index out of bounds";
            // SAFETY: `msg` is a static UTF-8 slice; `mink_rt_panic_raise` unwinds to
            // the enclosing `MinkPanicFrame` without crossing any Rust Drop frames.
            unsafe { mink_rt::mink_rt_panic_raise(msg.as_ptr(), msg.len()) };
        }
    }

    let src = r#"
        package main

        type Empty struct {}

        type Box[T] struct {
            Val T
        }

        type Big struct {
            A int
            E Empty
            U ()
        }

        fn Bump[T](x T) int {
            return 77
        }

        fn Id[T](x T) T {
            return x
        }

        fn ExpectOob(body fn()) bool {
            panicked := false
            msg := ""
            runner := fn() {
                defer fn() {
                    match recover() {
                        Some(m) => {
                            panicked = true
                            msg = m
                        }
                        None => {}
                    }
                }()
                body()
            }
            runner()
            return panicked && msg == "index out of bounds"
        }

        fn RunOob() int {
            bs := []Big{Big{A: 1, E: Empty{}, U: ()}}
            es := []Empty{Empty{}}
            us := [](){()}
            bxs := []Box[()]{Box[()]{Val: ()}}
            g := [][]Empty{[]Empty{Empty{}}}

            // 1. OOB projected destinations with zero-sized Rvalue::Aggregate MUST panic cleanly
            if !ExpectOob(fn() { bs[999].E = Empty{} }) { return -1 }
            if !ExpectOob(fn() { bs[-100].E = Empty{} }) { return -2 }
            if !ExpectOob(fn() { es[5] = Empty{} }) { return -3 }
            if !ExpectOob(fn() { es[-1] = Empty{} }) { return -4 }
            if !ExpectOob(fn() { us[5] = () }) { return -5 }
            if !ExpectOob(fn() { bs[999].U = () }) { return -6 }
            if !ExpectOob(fn() { bxs[5] = Box[()]{Val: ()} }) { return -7 }
            if !ExpectOob(fn() { g[99][0] = Empty{} }) { return -8 }

            // 2. OOB projected ZST aggregate operands MUST panic cleanly
            if !ExpectOob(fn() {
                b := Box[Empty]{Val: es[5]}
            }) {
                return -9
            }
            if !ExpectOob(fn() {
                t := (es[5], Empty{})
            }) {
                return -10
            }

            return RunInBounds()
        }

        fn RunInBounds() int {
            bs := []Big{Big{A: 1, E: Empty{}, U: ()}}
            es := []Empty{Empty{}}
            us := [](){()}
            bxs := []Box[()]{Box[()]{Val: ()}}
            g := [][]Empty{[]Empty{Empty{}}}

            // 3. In-bounds projected ZST assignments and operands succeed cleanly
            bs[0].E = Empty{}
            bs[0].U = ()
            us[0] = ()
            es[0] = Empty{}
            bxs[0] = Box[()]{Val: ()}
            g[0][0] = Empty{}
            in_box := Box[Empty]{Val: es[0]}
            in_tup := (es[0], Empty{})
            if bs[0].A != 1 { return -11 }
            if Bump[Box[Empty]](in_box) != 77 { return -12 }
            if Bump[(Empty, Empty)](in_tup) != 77 { return -13 }

            // 4. Bare unit / ZST aggregate constructions and generic instantiations succeed cleanly
            f := Bump[()]
            if f(()) != 77 { return -14 }

            bu := Box[()]{Val: ()}
            if f(bu.Val) != 77 { return -15 }

            tu := ((), ())
            if f(tu.0) != 77 || f(tu.1) != 77 { return -16 }

            f_id := Id[Box[()]]
            bu2 := f_id(Box[()]{Val: ()})
            if f(bu2.Val) != 77 { return -17 }

            return 77
        }
    "#;

    let mut out = mink_driver::check_source("zst_bounds.mink", src);
    assert!(
        !out.has_errors(),
        "unexpected errors:\n{}",
        out.render_diagnostics_plain()
    );

    // Run in-bounds + bare-unit/ZST cases with unmodified default runtime symbols.
    let std_jit = out.compile_jit().expect("standard JIT compilation failed");
    assert_eq!(std_jit.call_i64("RunInBounds"), 77);

    // Run all OOB + in-bounds cases with recoverable bounds checks via defer + recover().
    let mir = out.mir.as_mut().expect("MIR missing");
    let oob_jit = mink_codegen::JitProgram::compile_with_symbols(
        mir,
        &[(
            "mink_rt_bounds_check",
            recoverable_bounds_check as *const u8,
        )],
        &mut out.diagnostics,
    )
    .expect("recoverable-bounds-check JIT compilation failed");
    assert_eq!(oob_jit.call_i64("RunOob"), 77);
}
