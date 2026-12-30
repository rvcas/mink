use std::os::unix::fs::PermissionsExt;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use mink_test_support::{
    compile_aot_object, jit, jit_packages, snapshot_ast, snapshot_diag, snapshot_mir,
};

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

fn unique_temp_path(label: &str) -> PathBuf {
    let n = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!("mink_m2b_{}_{}_{}", std::process::id(), label, n))
}

// ============================================================================
// 1. Snapshots (AST, MIR, Diagnostics) — m2b__*.snap ONLY
// ============================================================================

#[test]
fn ast_rich_match_patterns() {
    snapshot_ast!(
        "ast_rich_match_patterns",
        r#"
            package main

            type Point struct {
                X int
                Y int
            }

            type Box[T] struct {
                Val T
            }

            type Choice enum {
                A(int)
                B(int)
            }

            fn Demo(s string, t (int, (int, bool)), p Point, b Box[int], c Choice, r rune) {
                match s {
                    "hello" => {}
                    `raw\nstr` => {}
                    _ => {}
                }
                match t {
                    (0..10, (1 | 2, true)) => {}
                    (-5..=5, (a, _)) if a > 0 => {}
                    _ => {}
                }
                match p {
                    Point{X: a, Y, ..} if a + Y > 10 => {}
                    _ => {}
                }
                match b {
                    Box[int]{Val: x} => {
                        _ = x
                    }
                }
                match c {
                    | Choice.A(v) | Choice.B(v) if v != 0 => {
                        _ = v
                    }
                    _ => {}
                }
                match r {
                    'a'..='z' => {}
                    _ => {}
                }
            }
        "#
    );
}

#[test]
fn mir_rich_match_patterns_and_guards() {
    snapshot_mir!(
        "mir_rich_match_patterns_and_guards",
        r#"
            package main

            type Point struct {
                X int
                Y int
            }

            type Pair enum {
                Left(int)
                Right(int)
            }

            fn MatchStrAndRange(s string, n int, b u8) int {
                match s {
                    "ok" | "yes" => {
                        return 1
                    }
                    _ => {}
                }
                match n {
                    -5..=5 => {
                        return 2
                    }
                    10..20 => {
                        return 3
                    }
                    _ => {}
                }
                match b {
                    0..128 => {
                        return 4
                    }
                    128..=255 => {
                        return 5
                    }
                }
            }

            fn MatchStructAndGuard(p Point) int {
                match p {
                    Point{X, Y} if X > Y => {
                        return X - Y
                    }
                    Point{X: 0, ..} => {
                        return 0
                    }
                    Point{Y: y, ..} => {
                        return y
                    }
                }
            }

            fn MatchOrEscaped(p Pair) *int {
                match p {
                    Pair.Left(x) | Pair.Right(x) => {
                        return &x
                    }
                }
            }
        "#
    );
}

#[test]
fn diag_parser_m2b_errors() {
    snapshot_diag!(
        "diag_parser_m2b_errors",
        r#"
            package main

            type Point struct {
                X int
                Y int
            }

            fn BadParse(x int, p Point) {
                match p {
                    Point{.., X: 1} => {}
                    Point{.., ..} => {}
                    Point{...} => {}
                    Point[int] => {}
                }
                match x {
                    ..10 => {}
                    10.. => {}
                    1..2..3 => {}
                    "a".."z" => {}
                    true..=false => {}
                    a if => {}
                }
            }
        "#
    );
}

#[test]
fn diag_pattern_sema_errors() {
    snapshot_diag!(
        "diag_pattern_sema_errors",
        r#"
            package main

            type Point struct {
                X int
                Y int
            }

            type MyPoint Point

            type Val enum {
                Int(int)
                Str(string)
            }

            fn BadPatterns(
                n int,
                b u8,
                s string,
                t (int, int),
                u (),
                p Point,
                mp MyPoint,
                opt Option[int],
                v Val,
            ) {
                match n {
                    "str" => {}
                    (1, 2) => {}
                    18446744073709551615 => {}
                    10..5 => {}
                    5..5 => {}
                    10..=5 => {}
                    x if 42 => {
                        _ = x
                    }
                    _ => {}
                }
                match b {
                    300 => {}
                    0..256 => {}
                    0..=256 => {}
                    -1..=5 => {}
                    'a'..='中' => {}
                    _ => {}
                }
                match s {
                    0..=10 => {}
                    _ => {}
                }
                match t {
                    (a, b, c) => {
                        _ = (a, b, c)
                    }
                    (x, x) => {
                        _ = x
                    }
                    _ => {}
                }
                match u {
                    (a,) => {
                        _ = a
                    }
                    _ => {}
                }
                match p {
                    Point{X: 1} => {}
                    Point{X: 1, X: 2, Y: 3} => {}
                    Point{X: 1, Z: 2, ..} => {}
                    Point{X, Y: X} => {
                        _ = X
                    }
                    Unknown{X: 1} => {}
                    _ => {}
                }
                match mp {
                    Point{X: 1, Y: 2} => {}
                    _ => {}
                }
                match opt {
                    Some(x) | None => {
                        _ = x
                    }
                    _ => {}
                }
                match v {
                    Val{..} => {}
                    Val.Int(x) | Val.Str(x) => {
                        _ = x
                    }
                    Val.Int(a) | Val.Str(b) => {
                        _ = a
                    }
                    _ => {}
                }
                match 'a' {
                    'z'..='a' => {}
                    _ => {}
                }
            }
        "#
    );
}

#[test]
fn diag_exhaustiveness_matrix_errors() {
    snapshot_diag!(
        "diag_exhaustiveness_matrix_errors",
        r#"
            package main

            type Wrap struct {
                Flag bool
                Opt Option[int]
            }

            fn MissingCases(
                b bool,
                p (bool, bool),
                po (Option[int], bool),
                w Wrap,
                u u8,
                ub (u8, bool),
                r rune,
                cond bool,
            ) int {
                match b {
                    true if cond => {}
                    false => {}
                }
                match p {
                    (true, true) => {}
                    (false, _) => {}
                }
                match po {
                    (Some(_), true) => {}
                    (Some(_), false) => {}
                    (None, true) => {}
                }
                match w {
                    Wrap{Flag: true, ..} => {}
                    Wrap{Flag: false, Opt: None} => {}
                }
                match u {
                    0..100 => {}
                    101..=255 => {}
                }
                match ub {
                    (0..=100, true) => {}
                    (102..=255, true) => {}
                    (0..=200, false) => {}
                    (201..=255, false) => {}
                }
                match r {
                    'a'..='z' => {}
                }
                match b {
                    _ if cond => {
                        return 1
                    }
                }
            }
        "#
    );
}

// ============================================================================
// 2. F1 — String & Rune Match Patterns
// ============================================================================

#[test]
fn exec_f1_string_and_rune_patterns() {
    let prog = jit!(
        r#"
            package main

            type Key string

            fn ClassifyStr(s string) int {
                match s {
                    "" => { return 1 }
                    "hello" => { return 2 }
                    `a\nb` => { return 3 }
                    "café 🦀" => { return 4 }
                    "\x00a" => { return 5 }
                    _ => { return 0 }
                }
            }

            fn ClassifyKey(k Key) int {
                match k {
                    "alpha" => { return 10 }
                    "beta" => { return 20 }
                    _ => { return 30 }
                }
            }

            fn ClassifyRune(r rune) int {
                match r {
                    'a' => { return 1 }
                    '\n' => { return 2 }
                    '🦀' => { return 3 }
                    _ => { return 0 }
                }
            }

            fn ClassifyByte(b byte) int {
                match b {
                    'A' => { return 11 }
                    'Z' => { return 22 }
                    _ => { return 33 }
                }
            }

            fn ClassifyOptRes(o Option[string], r Result[string, int]) int {
                sum := 0
                match o {
                    Some("hit") => { sum += 100 }
                    Some(_) => { sum += 10 }
                    None => { sum += 1 }
                }
                match r {
                    Ok("good") => { sum += 200 }
                    Ok(_) => { sum += 20 }
                    Err(7) => { sum += 7 }
                    Err(_) => { sum += 2 }
                }
                return sum
            }

            fn Run() int {
                a := ClassifyStr("")
                b := ClassifyStr("he" + "llo")
                c := ClassifyStr(`a\nb`)
                d := ClassifyStr("café 🦀")
                e := ClassifyStr("\x00a")
                f := ClassifyStr("other")
                k1 := ClassifyKey(Key("alpha"))
                k2 := ClassifyKey(Key("gamma"))
                r1 := ClassifyRune('a') + ClassifyRune('\n') + ClassifyRune('🦀') + ClassifyRune('x')
                b1 := ClassifyByte(byte('A')) + ClassifyByte(byte('Z')) + ClassifyByte(byte('0'))
                o1 := ClassifyOptRes(Some("hit"), Ok("good"))
                o2 := ClassifyOptRes(None, Err(7))
                if a != 1 || b != 2 || c != 3 || d != 4 || e != 5 || f != 0 {
                    return -1
                }
                if k1 != 10 || k2 != 30 {
                    return -2
                }
                if r1 != 6 || b1 != 66 {
                    return -3
                }
                if o1 != 300 || o2 != 8 {
                    return -4
                }
                return 42
            }
        "#
    );
    assert_eq!(prog.call_i64("Run"), 42);
}

// ============================================================================
// 3. F2 — Tuple & Struct Destructuring Patterns
// ============================================================================

#[test]
fn exec_f2_tuple_and_struct_destructuring() {
    let prog = jit!(
        r#"
            package main

            type Empty struct {}

            type Point struct {
                X int
                Y int
            }

            type PtAlias = Point
            type MyPt Point
            type MyPair (int, int)

            type Color enum {
                Red
                Green
            }

            type Pixel struct {
                Red Color
            }

            type WrapOpt struct {
                None Option[int]
            }

            type Box[T] struct {
                Val T
            }

            type Pair[T, U] struct {
                First T
                Second U
            }

            type Big struct {
                Arr [100]string
                Tag string
            }

            fn UnboxPair[T, U](p Pair[T, U]) (U, T) {
                match p {
                    Pair{First: a, Second: b} => {
                        return (b, a)
                    }
                }
            }

            fn Run() int {
                // Nested tuple, 1-tuple, unit, tuple newtype
                t := (10, (20, 30))
                res := 0
                match t {
                    (a, (b, _)) => {
                        res += a + b
                    }
                }
                one := (7,)
                match one {
                    (v,) => {
                        res += v
                    }
                }
                match () {
                    () => {
                        res += 1
                    }
                }
                mp := MyPair((3, 4))
                match mp {
                    (x, y) => {
                        res += x * y
                    }
                }

                // Empty struct, shorthand, reordered, rest, alias, newtype
                e := Empty{}
                match e {
                    Empty{} => {
                        res += 2
                    }
                }
                pt := Point{X: 5, Y: 9}
                match pt {
                    Point{Y: y, X: x} => {
                        res += y - x
                    }
                }
                match pt {
                    Point{X, Y} => {
                        res += X + Y
                    }
                }
                match pt {
                    Point{X: x, ..} => {
                        res += x
                    }
                }
                match pt {
                    PtAlias{X: x, Y: y} => {
                        res += x * y
                    }
                }
                npt := MyPt(Point{X: 8, Y: 2})
                match npt {
                    MyPt{X, Y} => {
                        res += X / Y
                    }
                }

                // CRITICAL: shorthand field matching enum variant name MUST bind a local variable!
                px := Pixel{Red: Color.Green}
                match px {
                    Pixel{Red} => {
                        match Red {
                            Color.Green => { res += 100 }
                            Color.Red => { return -10 }
                        }
                    }
                }
                wo := WrapOpt{None: Some(55)}
                match wo {
                    WrapOpt{None} => {
                        match None {
                            Some(n) => { res += n }
                            Option.None => { return -11 }
                        }
                    }
                }

                // Deeply nested Option + Struct + Tuple + String
                nested := Some(Pair[Point, string]{First: Point{X: 11, Y: 22}, Second: "hi"})
                match nested {
                    Some(Pair{First: Point{X: a, ..}, Second: "hi"}) => {
                        res += a
                    }
                    _ => { return -12 }
                }

                // Explicit generic struct pattern & generic function
                bx := Box[int]{Val: 13}
                match bx {
                    Box[int]{Val: v} => { res += v }
                }
                swapped := UnboxPair[int, int](Pair[int, int]{First: 2, Second: 9})
                match swapped {
                    (hi, lo) => { res += hi - lo }
                }

                // Large >512B struct destructuring under GC
                arr := ["ok"; 100]
                arr[99] = "tail"
                big := Big{Arr: arr, Tag: "large"}
                gc()
                match big {
                    Big{Tag: "large", Arr: a} => {
                        gc()
                        match a[99] {
                            "tail" => { res += 1000 }
                            _ => { return -13 }
                        }
                    }
                    _ => { return -14 }
                }

                return res
            }
        "#
    );
    // 30 + 7 + 1 + 12 + 2 + 4 + 14 + 5 + 45 + 4 + 100 + 55 + 11 + 13 + 7 + 1000 = 1310
    assert_eq!(prog.call_i64("Run"), 1310);
}

#[test]
fn exec_and_diag_f2_cross_package_struct_visibility() {
    let prog = jit_packages!([
        "secret/secret.mink" => r#"
            package secret

            type Vault struct {
                Public int
                hidden int
            }

            fn MakeVault(p int, h int) Vault {
                return Vault{Public: p, hidden: h}
            }
        "#,
        "main.mink" => r#"
            package main

            import "secret"

            fn Run() int {
                v := secret.MakeVault(40, 999)
                out := 0
                match v {
                    secret.Vault{Public: p, ..} => {
                        out += p
                    }
                }
                match v {
                    secret.Vault{..} => {
                        out += 2
                    }
                }
                return out
            }
        "#,
    ]);
    assert_eq!(prog.call_i64("Run"), 42);

    // Explicitly naming an unexported field -> E0261; omitting without `..` -> E0407.
    let files = [
        (
            "secret/secret.mink",
            r#"
                package secret

                type Vault struct {
                    Public int
                    hidden int
                }

                fn MakeVault(p int, h int) Vault {
                    return Vault{Public: p, hidden: h}
                }
            "#,
        ),
        (
            "main.mink",
            r#"
                package main

                import "secret"

                fn Bad() {
                    v := secret.MakeVault(1, 2)
                    match v {
                        secret.Vault{Public: p} => {
                            _ = p
                        }
                    }
                    match v {
                        secret.Vault{hidden: _, ..} => {}
                    }
                }
            "#,
        ),
    ];
    let out = mink_driver::check_packages(&files);
    assert!(
        out.has_errors(),
        "cross-package visibility violations must fail sema"
    );
    let rendered = out.render_diagnostics_plain();
    assert!(
        rendered.contains("E0407"),
        "expected E0407 for missing unexported field without `..`, got:\n{rendered}"
    );
    assert!(
        rendered.contains("E0261"),
        "expected E0261 for naming unexported field, got:\n{rendered}"
    );
}

// ============================================================================
// 4. F3 — OR-Patterns, Canonical Bindings & Escaped Heap Allocation
// ============================================================================

#[test]
fn exec_f3_or_patterns_and_escaped_bindings() {
    let prog = jit!(
        r#"
            package main

            type Inner enum {
                A(int)
                B(int)
            }

            type Outer enum {
                One(Inner)
                Two(int)
            }

            type PairEnum enum {
                Fwd(int, int)
                Swap(int, int)
            }

            type Tagged enum {
                Item(string, int)
                Other(string, int)
            }

            type Pt struct {
                X int
                Y int
            }

            fn MatchTopAndNested(x int, s string, o Option[int], t (int, int)) int {
                sum := 0
                match x {
                    | 1 | 2 | 3 => { sum += 10 }
                    _ => {}
                }
                match s {
                    "a" | "b" | "c" => { sum += 20 }
                    _ => {}
                }
                match o {
                    Some(1 | 2) => { sum += 30 }
                    _ => {}
                }
                match t {
                    (1 | 2, 3 | 4) => { sum += 40 }
                    _ => {}
                }
                return sum
            }

            fn NestedOrForward(o Outer) int {
                match o {
                    Outer.One(Inner.A(x) | Inner.B(x)) | Outer.Two(x) => {
                        return x
                    }
                }
            }

            fn NestedOrReversed(o Outer) int {
                match o {
                    Outer.Two(x) | Outer.One(Inner.A(x) | Inner.B(x)) => {
                        return x
                    }
                }
            }

            fn ReorderedOr(p PairEnum) int {
                match p {
                    PairEnum.Fwd(x, y) | PairEnum.Swap(y, x) => {
                        return x * 10 + y
                    }
                }
            }

            fn StructOr(p Pt) int {
                match p {
                    Pt{X: v, Y: 0} | Pt{X: 0, Y: v} => {
                        return v
                    }
                    _ => {
                        return -1
                    }
                }
            }

            fn EscapedOrPtr(o Outer) *int {
                match o {
                    Outer.One(Inner.A(x) | Inner.B(x)) | Outer.Two(x) => {
                        return &x
                    }
                }
            }

            fn EscapedPartialFailAndGc(t Tagged) fn() string {
                match t {
                    Tagged.Item(s, 1) | Tagged.Item(s, 2) | Tagged.Other(s, 2) => {
                        gc()
                        return fn() string {
                            return s + "!"
                        }
                    }
                    _ => {
                        return fn() string {
                            return "none"
                        }
                    }
                }
            }

            fn Run() int {
                if MatchTopAndNested(2, "b", Some(2), (1, 4)) != 100 {
                    return -1
                }
                if NestedOrForward(Outer.One(Inner.A(5))) != 5 ||
                    NestedOrForward(Outer.One(Inner.B(6))) != 6 ||
                    NestedOrForward(Outer.Two(7)) != 7 {
                    return -2
                }
                if NestedOrReversed(Outer.One(Inner.A(5))) != 5 ||
                    NestedOrReversed(Outer.One(Inner.B(6))) != 6 ||
                    NestedOrReversed(Outer.Two(7)) != 7 {
                    return -3
                }
                if ReorderedOr(PairEnum.Fwd(3, 4)) != 34 || ReorderedOr(PairEnum.Swap(4, 3)) != 34 {
                    return -4
                }
                if StructOr(Pt{X: 9, Y: 0}) != 9 || StructOr(Pt{X: 0, Y: 8}) != 8 || StructOr(Pt{X: 1, Y: 1}) != -1 {
                    return -5
                }

                // Loop distinct heap boxes per iteration + GC
                ptrs := make([]*int, 0)
                for i := 0; i < 6; i += 1 {
                    var o Outer = Outer.Two(i * 10)
                    if i % 2 == 0 {
                        o = Outer.One(Inner.B(i * 10))
                    }
                    ptrs = append(ptrs, EscapedOrPtr(o))
                    gc()
                }
                sum := 0
                for _, p := range ptrs {
                    sum += *p
                }
                if sum != 150 {
                    return -6
                }

                // Partial failure before OR fallback (`Tagged.Item(s, 1)` fails, `Tagged.Item(s, 2)` matches)
                f1 := EscapedPartialFailAndGc(Tagged.Item("hello", 2))
                f2 := EscapedPartialFailAndGc(Tagged.Other("world", 2))
                gc()
                if f1() != "hello!" || f2() != "world!" {
                    return -7
                }
                return 42
            }
        "#
    );
    assert_eq!(prog.call_i64("Run"), 42);
}

// ============================================================================
// 5. F4 — Range Patterns (Signed, Unsigned, u64 > i64::MAX, i64::MIN, Runes)
// ============================================================================

#[test]
fn exec_f4_range_patterns_signed_unsigned_runes_and_const_fold() {
    let prog = jit!(
        r#"
            package main

            type Port u16

            fn ClassifyI64(n int) int {
                match n {
                    -9223372036854775808..=-9223372036854775808 => { return 1 }
                    -9223372036854775807..-10 => { return 2 }
                    -10..-1 => { return 3 }
                    -1..=5 => { return 4 }
                    6..=9223372036854775807 => { return 5 }
                }
            }

            fn ClassifyU8(b u8) int {
                match b {
                    0..128 => { return 10 }
                    128..=255 => { return 20 }
                }
            }

            fn ClassifyI8(x i8) int {
                match x {
                    -128..0 => { return 1 }
                    0..=127 => { return 2 }
                }
            }

            fn ClassifyU64(u u64) int {
                match u {
                    0..=9223372036854775807 => { return 1 }
                    9223372036854775808..=18446744073709551614 => { return 2 }
                    18446744073709551615 => { return 3 }
                }
            }

            fn ClassifyRune(r rune) int {
                match r {
                    'a'..='z' => { return 1 }
                    'A'..'Z' => { return 2 }
                    'Z' => { return 3 }
                    '0'..='9' => { return 4 }
                    'α'..='ω' => { return 5 }
                    _ => { return 0 }
                }
            }

            fn ClassifyPort(p Port) int {
                match p {
                    0..1024 => { return 1 }
                    1024..=65535 => { return 2 }
                }
            }

            fn ClassifyNestedRange(o Option[int]) int {
                match o {
                    Some(1..10 | 20..=30) => { return 1 }
                    Some(_) => { return 2 }
                    None => { return 3 }
                }
            }

            fn ConstFoldedU64Max() int {
                match u64(18446744073709551615) {
                    0..=100 => { return -1 }
                    9223372036854775808..=18446744073709551615 => { return 99 }
                    _ => { return -2 }
                }
            }

            fn Run() int {
                i64_min := -9223372036854775807 - 1
                if ClassifyI64(i64_min) != 1 ||
                    ClassifyI64(-100) != 2 ||
                    ClassifyI64(-10) != 3 ||
                    ClassifyI64(-2) != 3 ||
                    ClassifyI64(-1) != 4 ||
                    ClassifyI64(5) != 4 ||
                    ClassifyI64(6) != 5 ||
                    ClassifyI64(9223372036854775807) != 5 {
                    return -1
                }

                if ClassifyU8(u8(0)) != 10 ||
                    ClassifyU8(u8(127)) != 10 ||
                    ClassifyU8(u8(128)) != 20 ||
                    ClassifyU8(u8(255)) != 20 {
                    return -2
                }

                if ClassifyI8(i8(-128)) != 1 ||
                    ClassifyI8(i8(-1)) != 1 ||
                    ClassifyI8(i8(0)) != 2 ||
                    ClassifyI8(i8(127)) != 2 {
                    return -3
                }

                if ClassifyU64(u64(5)) != 1 ||
                    ClassifyU64(u64(9223372036854775807)) != 1 ||
                    ClassifyU64(u64(9223372036854775808)) != 2 ||
                    ClassifyU64(u64(18446744073709551614)) != 2 ||
                    ClassifyU64(u64(18446744073709551615)) != 3 {
                    return -4
                }

                if ClassifyRune('m') != 1 ||
                    ClassifyRune('A') != 2 ||
                    ClassifyRune('Y') != 2 ||
                    ClassifyRune('Z') != 3 ||
                    ClassifyRune('5') != 4 ||
                    ClassifyRune('λ') != 5 ||
                    ClassifyRune('!') != 0 {
                    return -5
                }

                if ClassifyPort(Port(80)) != 1 ||
                    ClassifyPort(Port(1024)) != 2 ||
                    ClassifyPort(Port(65535)) != 2 {
                    return -6
                }

                if ClassifyNestedRange(Some(9)) != 1 ||
                    ClassifyNestedRange(Some(10)) != 2 ||
                    ClassifyNestedRange(Some(30)) != 1 ||
                    ClassifyNestedRange(None) != 3 {
                    return -7
                }

                if ConstFoldedU64Max() != 99 {
                    return -8
                }
                return 42
            }
        "#
    );
    assert_eq!(prog.call_i64("Run"), 42);
}

// ============================================================================
// 6. F5 — Guards, Overlapping OR Backtracking & Side-Effect Semantics
// ============================================================================

#[test]
fn exec_f5_guards_overlapping_or_backtracking_and_side_effects() {
    let prog = jit!(
        r#"
            package main

            type Flag bool

            type Point struct {
                X int
                Y int
            }

            fn BumpAndVal(counter *int, val int) int {
                *counter += 1
                return val
            }

            fn BumpAndFalse(counter *int) bool {
                *counter += 1
                return false
            }

            fn OverlapTuple(t (int, int)) int {
                match t {
                    (a, _) | (_, a) if a == 2 => { return a }
                    _ => { return 0 }
                }
            }

            fn OverlapNestedOption(o Option[(int, int)]) int {
                match o {
                    Some((a, _) | (_, a)) if a == 2 => { return a }
                    _ => { return 0 }
                }
            }

            fn OverlapStruct(p Point) int {
                match p {
                    Point{X: v, ..} | Point{Y: v, ..} if v > 5 => { return v }
                    _ => { return 0 }
                }
            }

            fn OverlapEscapedNoAlias() int {
                var stashed []fn() int = make([]fn() int, 0)
                capture_and_check := fn(f fn() int, ok bool) bool {
                    stashed = append(stashed, f)
                    return ok
                }
                got := 0
                match (1, 2) {
                    (a, _) | (_, a) if capture_and_check(fn() int { return a }, a == 2) => {
                        got = a
                    }
                    _ => {
                        got = -1
                    }
                }
                // Closure from failed alt 1 MUST still observe 1 (not aliased/overwritten by alt 2's 2)!
                if len(stashed) != 2 || got != 2 {
                    return -10
                }
                if stashed[0]() != 1 || stashed[1]() != 2 {
                    return -11
                }
                return 1
            }

            fn Run() int {
                // Scrutinee evaluated strictly once across multiple failing guards
                sc_count := 0
                out := 0
                match BumpAndVal(&sc_count, 7) {
                    x if x == 1 => { out = 1 }
                    x if x == 2 => { out = 2 }
                    x if x == Point{X: 7, Y: 0}.X => { out = 70 }
                    _ => { out = -1 }
                }
                if sc_count != 1 || out != 70 {
                    return -1
                }

                // Bool newtype guard + bitwise `|` inside guard
                ok := Flag(true)
                match 2 {
                    a if ok => { out += a }
                    _ => { return -2 }
                }
                match 2 {
                    a if (a | 1) == 3 => { out += 1 }
                    _ => { return -2 }
                }

                // Disjoint OR + guard runs guard ONCE (not once per alt)
                guard_count := 0
                match 2 {
                    1 | 2 | 3 if BumpAndFalse(&guard_count) => { return -3 }
                    _ => {}
                }
                if guard_count != 1 {
                    return -4
                }

                // Overlapping OR + guard backtracking (exact Rust RFC 2535 semantics)
                if OverlapTuple((1, 2)) != 2 || OverlapTuple((2, 1)) != 2 || OverlapTuple((1, 3)) != 0 {
                    return -5
                }
                if OverlapNestedOption(Some((1, 2))) != 2 || OverlapNestedOption(None) != 0 {
                    return -6
                }
                if OverlapStruct(Point{X: 1, Y: 10}) != 10 || OverlapStruct(Point{X: 9, Y: 1}) != 9 {
                    return -7
                }
                if OverlapEscapedNoAlias() != 1 {
                    return -8
                }
                return 42
            }
        "#
    );
    assert_eq!(prog.call_i64("Run"), 42);
}

// ============================================================================
// 7. F5 — Monomorphization, Interfaces, Closures, Try, Panic & GC in Guards
// ============================================================================

#[test]
fn exec_f5_guards_monomorphization_closures_try_panic_and_gc() {
    let prog = jit!(
        r#"
            package main

            type Eq interface {
                fn Equals(self, other Self) bool
            }

            type Describer interface {
                fn Code(self) int
            }

            type Num struct {
                V int
            }

            impl Eq for Num {
                fn Equals(self, other Num) bool {
                    return self.V == other.V
                }
            }

            impl Describer for Num {
                fn Code(self) int {
                    return self.V * 2
                }
            }

            type Wrap[T] T
            type Box[T] struct {
                Val T
            }

            fn Pred[T Eq](a T, b T) bool {
                return a.Equals(b)
            }

            fn CheckGeneric[T Eq](x Option[T], target T) int {
                match x {
                    Some(v) if Pred[T](v, target) => { return 1 }
                    Some(v) if v.Equals(target) => { return 2 }
                    Some(_) => { return 3 }
                    None => { return 4 }
                }
            }

            fn TakesDescriber(d Describer) bool {
                return d.Code() == 14
            }

            fn AddTen(log *int) {
                *log += 10
            }

            fn GuardWithTry(x Option[int], check Option[bool], log *int) Option[int] {
                defer AddTen(log)
                match x {
                    Some(v) if check? => {
                        return Some(v + 1)
                    }
                    _ => {
                        return Some(0)
                    }
                }
            }

            fn CatchBoom(caught *int) {
                r := recover()
                match r {
                    Some("boom") => {
                        *caught = 1
                    }
                    _ => {}
                }
            }

            fn GuardWithPanicRecover(x int, caught *int) int {
                defer CatchBoom(caught)
                match x {
                    v if TriggerPanic(v) => {
                        return 99
                    }
                    _ => {
                        return 0
                    }
                }
            }

            fn TriggerPanic(v int) bool {
                if v > 0 {
                    panic("boom")
                }
                return false
            }

            fn AllocAndGcFalse() bool {
                s := "ephemeral-" + "garbage"
                _ = s
                gc()
                return false
            }

            fn GuardGcRootsScrutinee() int {
                // Scrutinee holds a freshly allocated string; arm 1's guard runs gc() and fails,
                // arm 2 reads the scrutinee's string payload afterwards.
                match Some("kept-" + "alive") {
                    Some(_) if AllocAndGcFalse() => { return -1 }
                    Some(s) => {
                        gc()
                        if s == "kept-alive" {
                            return 1
                        }
                        return -2
                    }
                    None => { return -3 }
                }
            }

            fn GenericNewtypePattern[T](b Box[Wrap[T]]) Wrap[T] {
                match b {
                    Box{Val: v} => {
                        return v
                    }
                }
            }

            fn Run() int {
                // Monomorphized generic helper + bounded interface method inside guard
                if CheckGeneric[Num](Some(Num{V: 7}), Num{V: 7}) != 1 ||
                    CheckGeneric[Num](Some(Num{V: 7}), Num{V: 8}) != 3 ||
                    CheckGeneric[Num](None, Num{V: 7}) != 4 {
                    return -1
                }

                // Dynamic interface coercion + closure inside guard
                n := Num{V: 7}
                match n {
                    v if TakesDescriber(v) && fn(k int) bool { return k == v.V }(7) => {}
                    _ => { return -2 }
                }

                // Try `?` inside guard with active `defer`
                log := 0
                t1 := GuardWithTry(Some(5), Some(true), &log)
                t2 := GuardWithTry(Some(5), None, &log)
                if log != 20 {
                    return -3
                }
                match (t1, t2) {
                    (Some(6), None) => {}
                    _ => { return -4 }
                }

                // Panic inside guard caught by defer + recover
                caught := 0
                _ = GuardWithPanicRecover(1, &caught)
                if caught != 1 {
                    return -50
                }

                // GC inside failing guard keeps scrutinee rooted
                if GuardGcRootsScrutinee() != 1 {
                    return -5
                }

                // Generic struct containing generic newtype (`ensure_newtype_peels_deep`)
                bw := Box[Wrap[int]]{Val: Wrap[int](77)}
                if int(GenericNewtypePattern[int](bw)) != 77 {
                    return -6
                }
                match bw {
                    Box{Val: 70..=80} => {}
                    _ => { return -7 }
                }
                bt := Box[Wrap[(int, int)]]{Val: Wrap[(int, int)]((3, 4))}
                match bt {
                    Box{Val: (a, b)} if a + b == 7 => {}
                    _ => { return -8 }
                }
                return 42
            }
        "#
    );
    assert_eq!(prog.call_i64("Run"), 42);
}

// ============================================================================
// 8. F5 — Exhaustive Matrix Matches, Empty Enum & Recursive Enum Safety
// ============================================================================

#[test]
fn exec_f5_matrix_exhaustiveness_and_empty_enum() {
    let prog = jit!(
        r#"
            package main

            type Never enum {}

            type Color enum {
                Red
                Green
                Blue
            }

            type Flags struct {
                A bool
                B Color
            }

            type List enum {
                Nil
                Cons(int, *List)
            }

            fn Absurd(n Never) int {
                match n {}
            }

            fn AbsurdPair(p (int, Never)) int {
                match p {}
            }

            fn ExhaustBoolPair(a bool, b bool) int {
                match (a, b) {
                    (true, true) => { return 1 }
                    (true, false) => { return 2 }
                    (false, true) => { return 3 }
                    (false, false) => { return 4 }
                }
            }

            fn ExhaustOptBool(o Option[bool], b bool) int {
                match (o, b) {
                    (Some(true | false), true) => { return 10 }
                    (Some(true), false) => { return 11 }
                    (Some(false), false) => { return 12 }
                    (None, true | false) => { return 13 }
                }
            }

            fn ExhaustStruct(f Flags) int {
                match f {
                    Flags{A: true, B: Color.Red | Color.Green} => { return 1 }
                    Flags{A: true, B: Color.Blue} => { return 2 }
                    Flags{A: false, B: Color.Red} => { return 3 }
                    Flags{A: false, B: Color.Green | Color.Blue} => { return 4 }
                }
            }

            fn ExhaustOverlapU8Bool(x u8, b bool) int {
                match (x, b) {
                    (0..=100, true) => { return 1 }
                    (101..=255, true) => { return 2 }
                    (0..=200, false) => { return 3 }
                    (201..=255, false) => { return 4 }
                }
            }

            fn GuardPlusExhaustiveReturn(b bool, extra bool) int {
                match b {
                    true if extra => { return 100 }
                    true => { return 10 }
                    false => { return 1 }
                }
            }

            fn SumList(l List) int {
                match l {
                    List.Nil => { return 0 }
                    List.Cons(h, tail) => { return h + SumList(*tail) }
                }
            }

            fn Run() int {
                if ExhaustBoolPair(true, false) != 2 || ExhaustBoolPair(false, false) != 4 {
                    return -1
                }
                if ExhaustOptBool(Some(false), false) != 12 || ExhaustOptBool(None, true) != 13 {
                    return -2
                }
                if ExhaustStruct(Flags{A: true, B: Color.Blue}) != 2 ||
                    ExhaustStruct(Flags{A: false, B: Color.Green}) != 4 {
                    return -3
                }
                if ExhaustOverlapU8Bool(u8(100), true) != 1 ||
                    ExhaustOverlapU8Bool(u8(101), true) != 2 ||
                    ExhaustOverlapU8Bool(u8(200), false) != 3 ||
                    ExhaustOverlapU8Bool(u8(201), false) != 4 {
                    return -4
                }
                if GuardPlusExhaustiveReturn(true, true) != 100 ||
                    GuardPlusExhaustiveReturn(true, false) != 10 ||
                    GuardPlusExhaustiveReturn(false, true) != 1 {
                    return -5
                }
                n0 := List.Nil
                n1 := List.Cons(10, &n0)
                n2 := List.Cons(32, &n1)
                if SumList(n2) != 42 {
                    return -6
                }
                return 42
            }
        "#
    );
    assert_eq!(prog.call_i64("Run"), 42);
}

// ============================================================================
// 9. Macro Expansion Inside Match Guards, Patterns & Macro Bodies
// ============================================================================

#[test]
fn exec_m2b_macros_in_guards_and_patterns() {
    let prog = jit!(
        r#"
            package main

            type ArrBox[T] struct {
                Data T
            }

            macro Size() Ast {
                return ast_parse_expr("2")
            }

            macro IsEven(x Ast) Ast {
                return ast_parse_expr("((" + ast_splice(x) + ") % 2) == 0")
            }

            macro MatchHelper(tag Ast) Ast {
                // Uses rich match patterns and guard inside the macro's own JIT body
                s := ast_text(tag)
                match s {
                    "big" | "large" if len(s) >= 3 => {
                        return ast_parse_expr("100")
                    }
                    _ => {
                        return ast_parse_expr("1")
                    }
                }
            }

            fn Run() int {
                b := ArrBox[[2]int]{Data: [2]int{10, 32}}
                res := 0
                match b {
                    ArrBox[[Size!()]int]{Data: arr} => {
                        res += arr[0] + arr[1]
                    }
                }
                match 8 {
                    v if IsEven!(v) => {
                        res += v
                    }
                    _ => {
                        return -1
                    }
                }
                res += MatchHelper!(large)
                // 42 + 8 + 100 = 150
                return res
            }
        "#
    );
    assert_eq!(prog.call_i64("Run"), 150);
}

// ============================================================================
// 10. AOT Object Compilation & ELF Linking Test (Never Spawn!)
// ============================================================================

#[test]
fn aot_links_m2b_rich_patterns_and_guards() {
    let obj_bytes = compile_aot_object!(
        r#"
            package main

            import "std/fmt"

            type Point struct {
                X int
                Y int
            }

            type Msg enum {
                Text(string)
                Pair(int, int)
            }

            fn Classify[T](v Option[T], ok bool) int {
                match v {
                    Some(_) if ok => { return 1 }
                    Some(_) => { return 2 }
                    None => { return 3 }
                }
            }

            fn main() int {
                m := Msg.Pair(1, 2)
                val := 0
                match m {
                    Msg.Pair(a, _) | Msg.Pair(_, a) if a == 2 => {
                        p := &a
                        gc()
                        val = *p
                    }
                    Msg.Text("hi" | "hello") => {
                        val = 10
                    }
                    _ => {
                        val = -1
                    }
                }
                pt := Point{X: 3, Y: 4}
                match pt {
                    Point{X, Y} if X + Y == 7 => {
                        val += Classify[int](Some(val), true)
                    }
                    _ => {}
                }
                match u8(200) {
                    0..100 => { val += 1 }
                    100..=255 => { val += 2 }
                }
                fmt.Println(val)
                return 0
            }
        "#
    );
    assert!(obj_bytes.len() > 256);

    let rt_lib = mink_codegen::find_runtime_staticlib()
        .expect("libmink_rt.a should exist; build with `cargo build -p mink-rt`");
    let exe_path = unique_temp_path("m2b_bin");
    let link_res = mink_codegen::link_executable(&obj_bytes, &exe_path, &rt_lib);
    assert!(
        link_res.is_ok(),
        "linking M2b executable failed: {:?}",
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
// 11. Iteration 2 Regression Tests (M2B-FIX-1 .. M2B-FIX-6)
// ============================================================================

#[test]
fn reg_m2b_fix1_post_inference_exhaustiveness_and_definite_return() {
    // Soundness repros: rune-defaulted IntVar unified later to i64 MUST emit E0248
    // and MUST NOT compile to MIR (preventing Terminator::Unreachable SIGILL UB).
    for (name, src) in [
        (
            "Boom",
            r#"
                package main
                fn Boom(big i64) int {
                    x := 'a'
                    for i := 0; i < 2; i += 1 {
                        if i == 1 {
                            match x {
                                -2147483648..=2147483647 => { return 1 }
                            }
                        }
                        x = big
                    }
                    return 0
                }
            "#,
        ),
        (
            "Boom2",
            r#"
                package main
                fn Boom2(big i64) int {
                    x := 5
                    for i := 0; i < 2; i += 1 {
                        if i == 1 {
                            match x {
                                'a' => { return 1 }
                                -2147483648..=2147483647 => { return 2 }
                            }
                        }
                        x = big
                    }
                    return 0
                }
            "#,
        ),
        (
            "Exploit",
            r#"
                package main
                fn Exploit() int {
                    x := 'a'
                    x = 5000000000
                    match x {
                        -2147483648..=2147483647 => {}
                    }
                    var y i64 = x
                    return int(y)
                }
            "#,
        ),
        (
            "BoomClosure",
            r#"
                package main
                fn BoomClosure(big i64) int {
                    x := 'a'
                    f := fn() int {
                        match x {
                            -2147483648..=2147483647 => { return 1 }
                        }
                    }
                    x = big
                    return f()
                }
            "#,
        ),
    ] {
        let out = mink_driver::check_source("test.mink", src);
        assert!(
            out.has_errors(),
            "{name} must be rejected by post-inference exhaustiveness"
        );
        assert!(
            out.mir.is_none(),
            "{name} must not lower to MIR on exhaustiveness error"
        );
        let rendered = out.render_diagnostics_plain();
        assert!(
            rendered.contains("E0248"),
            "{name} expected E0248, got:\n{rendered}"
        );
        if name == "BoomClosure" {
            assert!(
                rendered.contains("E0210"),
                "BoomClosure must also report closure E0210, got:\n{rendered}"
            );
        }
    }

    // Valid post-inference exhaustive matches (no false-positive E0248 / E0210):
    let prog = jit!(
        r#"
            package main

            type Never enum {}

            fn ValidU8() u8 {
                x := 5
                match x {
                    0..=255 => {}
                }
                return x
            }

            fn ValidU64() u64 {
                x := 0
                match x {
                    0..=9223372036854775807 => {}
                    9223372036854775808..=18446744073709551615 => {}
                }
                return x
            }

            fn NestedIntVar() int {
                match (5, true) {
                    (-9223372036854775808..=9223372036854775807, true) => { return 1 }
                    (-9223372036854775808..=9223372036854775807, false) => { return 2 }
                }
            }

            fn LateNever() Option[Never] {
                x := None
                match x {
                    None => {}
                }
                return x
            }

            fn LateClosureExhaustiveU8() int {
                x := 42
                f := fn() int {
                    match x {
                        0..=255 => { return int(x) }
                    }
                }
                var narrow u8 = x
                _ = narrow
                return f()
            }

            fn Run() int {
                if ValidU8() != u8(5) {
                    return -1
                }
                if ValidU64() != u64(0) {
                    return -2
                }
                if NestedIntVar() != 1 {
                    return -3
                }
                match LateNever() {
                    None => {}
                }
                if LateClosureExhaustiveU8() != 42 {
                    return -4
                }
                return 42
            }
        "#
    );
    assert_eq!(prog.call_i64("Run"), 42);
}

#[test]
fn reg_m2b_fix2_memoized_is_uninhabited_30_level_dag() {
    // 30-level acyclic zero-sized struct DAG: without memoization this triggers 2^30 calls.
    let mut src = String::from("package main\ntype S0 struct {}\n");
    for i in 1..=30 {
        src.push_str(&format!(
            "type S{i} struct {{ A S{}; B S{} }}\n",
            i - 1,
            i - 1
        ));
    }
    src.push_str("fn MissingSome(o Option[S30]) {\n    match o {\n        None => {}\n    }\n}\n");

    let start = std::time::Instant::now();
    let out = mink_driver::check_source("dag.mink", &src);
    let elapsed = start.elapsed();
    assert!(
        elapsed < std::time::Duration::from_secs(2),
        "Option[S30] exhaustiveness took too long ({elapsed:?}); expected memoized O(|V|+|E|)"
    );
    assert!(out.has_errors(), "Option[S30] missing Some(_) must fail");
    let rendered = out.render_diagnostics_plain();
    assert!(
        rendered.contains("E0248"),
        "expected E0248 on Option[S30], got:\n{rendered}"
    );

    // Uninhabited 30-level DAG (zero-sized S0..S29 traversed before trailing Never field):
    // Option[Dead30] with only None is exhaustive and compiles/executes rapidly.
    let mut dead_src = String::from("package main\ntype Never enum {}\ntype S0 struct {}\n");
    for i in 1..=29 {
        dead_src.push_str(&format!(
            "type S{i} struct {{ A S{}; B S{} }}\n",
            i - 1,
            i - 1
        ));
    }
    dead_src.push_str("type Dead30 struct { Left S29; Right S29; Dead Never }\n");
    dead_src.push_str(
        "fn OnlyNone(o Option[Dead30]) int {\n    match o {\n        None => { return 7 }\n    }\n}\n",
    );
    dead_src
        .push_str("fn Run() int {\n    var o Option[Dead30] = None\n    return OnlyNone(o)\n}\n");

    let start2 = std::time::Instant::now();
    let mut out2 = mink_driver::check_source("dead_dag.mink", &dead_src);
    let elapsed2 = start2.elapsed();
    assert!(
        elapsed2 < std::time::Duration::from_secs(2),
        "Option[Dead30] exhaustiveness took too long ({elapsed2:?})"
    );
    assert!(
        !out2.has_errors(),
        "Option[Dead30] must be exhaustive, got:\n{}",
        out2.render_diagnostics_plain()
    );
    let prog = out2.compile_jit().expect("JIT should succeed");
    assert_eq!(prog.call_i64("Run"), 7);
}

#[test]
fn reg_m2b_fix3_disjoint_outer_or_with_nested_overlapping_inner_or() {
    let prog = jit!(
        r#"
            package main

            type Outer enum {
                One((int, int))
                Two(int)
            }

            type Tagged struct {
                Tag int
                Pair (int, int)
            }

            fn TestEnum(o Outer) int {
                match o {
                    Outer.One((a, _) | (_, a)) | Outer.Two(a) if a == 2 => { return a }
                    _ => { return 0 }
                }
            }

            fn TestEnumReversed(o Outer) int {
                match o {
                    Outer.Two(a) | Outer.One((a, _) | (_, a)) if a == 2 => { return a }
                    _ => { return 0 }
                }
            }

            fn TestTuple(t (int, (int, int))) int {
                match t {
                    (1, (a, _) | (_, a)) | (2, (a, _) | (_, a)) if a == 2 => { return a }
                    _ => { return 0 }
                }
            }

            fn TestResultBoth(r Result[(int, int), (int, int)]) int {
                match r {
                    Ok((a, _) | (_, a)) | Err((a, _) | (_, a)) if a == 2 => { return a }
                    _ => { return 0 }
                }
            }

            fn TestResultMixed(r Result[(int, int), int]) int {
                match r {
                    Ok((a, _) | (_, a)) | Err(a) if a == 2 => { return a }
                    _ => { return 0 }
                }
            }

            fn TestStruct(s Tagged) int {
                match s {
                    Tagged{Tag: 1, Pair: (a, _) | (_, a)} | Tagged{Tag: 2, Pair: (a, _) | (_, a)} if a == 2 => {
                        return a
                    }
                    _ => { return 0 }
                }
            }

            fn TestStrDisjoint(t (string, (int, int))) int {
                match t {
                    ("foo", (a, _) | (_, a)) | ("bar", (a, _) | (_, a)) if a == 2 => { return a }
                    _ => { return 0 }
                }
            }

            fn TestRangeDisjoint(t (int, (int, int))) int {
                match t {
                    (0..10, (a, _) | (_, a)) | (10..20, (a, _) | (_, a)) if a == 2 => { return a }
                    _ => { return 0 }
                }
            }

            fn Run() int {
                if TestEnum(Outer.One((1, 2))) != 2 || TestEnum(Outer.Two(2)) != 2 || TestEnum(Outer.One((1, 3))) != 0 {
                    return -1
                }
                if TestEnumReversed(Outer.One((1, 2))) != 2 || TestEnumReversed(Outer.Two(2)) != 2 || TestEnumReversed(Outer.One((1, 3))) != 0 {
                    return -2
                }
                if TestTuple((1, (1, 2))) != 2 || TestTuple((2, (1, 2))) != 2 || TestTuple((1, (3, 4))) != 0 {
                    return -3
                }
                if TestResultBoth(Ok((1, 2))) != 2 || TestResultBoth(Err((1, 2))) != 2 || TestResultBoth(Err((3, 4))) != 0 {
                    return -4
                }
                if TestResultMixed(Ok((1, 2))) != 2 || TestResultMixed(Err(2)) != 2 || TestResultMixed(Err(3)) != 0 {
                    return -5
                }
                if TestStruct(Tagged{Tag: 1, Pair: (1, 2)}) != 2 || TestStruct(Tagged{Tag: 2, Pair: (1, 2)}) != 2 || TestStruct(Tagged{Tag: 1, Pair: (3, 4)}) != 0 {
                    return -6
                }
                if TestStrDisjoint(("foo", (1, 2))) != 2 || TestStrDisjoint(("bar", (1, 2))) != 2 || TestStrDisjoint(("baz", (1, 2))) != 0 {
                    return -7
                }
                if TestRangeDisjoint((5, (1, 2))) != 2 || TestRangeDisjoint((15, (1, 2))) != 2 || TestRangeDisjoint((25, (1, 2))) != 0 {
                    return -8
                }
                return 42
            }
        "#
    );
    assert_eq!(prog.call_i64("Run"), 42);
}

#[test]
fn reg_m2b_fix4_stack_and_heap_outer_bindings_match_in_overlapping_or_guards() {
    let prog = jit!(
        r#"
            package main

            type Counter struct {
                Val int
                Tag string
            }

            impl Counter {
                fn Inc(*self) bool {
                    self.Val += 1
                    gc()
                    return false
                }
            }

            fn BumpPtr(p *int) bool {
                *p += 1
                return false
            }

            fn RunStackAutoAddrOf() int {
                match (Counter{Val: 10, Tag: "ok" + "!"}, (1, 2)) {
                    (c, (y, _) | (_, y)) if c.Inc() || y == 2 => {
                        if c.Tag != "ok!" {
                            return -99
                        }
                        return c.Val
                    }
                    _ => { return -1 }
                }
            }

            fn RunHeapAutoAddrOf() int {
                match (Counter{Val: 10, Tag: "ok" + "!"}, (1, 2)) {
                    (c, (y, _) | (_, y)) if c.Inc() || y == 2 => {
                        f := fn() int { return c.Val }
                        return f()
                    }
                    _ => { return -1 }
                }
            }

            fn RunStackAddrOf() int {
                match (10, (1, 2)) {
                    (x, (y, _) | (_, y)) if BumpPtr(&x) || y == 2 => {
                        return x
                    }
                    _ => { return -1 }
                }
            }

            fn RunHeapAddrOf() int {
                match (10, (1, 2)) {
                    (x, (y, _) | (_, y)) if BumpPtr(&x) || y == 2 => {
                        f := fn() int { return x }
                        return f()
                    }
                    _ => { return -1 }
                }
            }

            fn Run() int {
                a := RunStackAutoAddrOf()
                b := RunHeapAutoAddrOf()
                c := RunStackAddrOf()
                d := RunHeapAddrOf()
                if a != 11 || b != 11 || a != b {
                    return -10
                }
                if c != 11 || d != 11 || c != d {
                    return -20
                }
                return 42
            }
        "#
    );
    assert_eq!(prog.call_i64("Run"), 42);
}

#[test]
fn reg_m2b_fix5_overlapping_or_guard_budget_enforced_with_e0413() {
    // 1. 7 nested 2-way overlapping ORs (128 combinations, 127 splits > 64) -> E0413, mir.is_none()
    let nested_7 = r#"
        package main
        fn TooDeep(
            t ((int, int), (int, int), (int, int), (int, int), (int, int), (int, int), (int, int)),
        ) int {
            match t {
                (
                    (a, _) | (_, a),
                    (b, _) | (_, b),
                    (c, _) | (_, c),
                    (d, _) | (_, d),
                    (e, _) | (_, e),
                    (f, _) | (_, f),
                    (g, _) | (_, g),
                ) if a + b + c + d + e + f + g == 14 => {
                    return 1
                }
                _ => { return 0 }
            }
        }
    "#;
    let out_nested = mink_driver::check_source("nested7.mink", nested_7);
    assert!(
        out_nested.has_errors(),
        "7 nested overlapping ORs must fail"
    );
    assert!(
        out_nested.mir.is_none(),
        "over-budget arm must not lower to MIR"
    );
    let e0413_count_nested = out_nested
        .diagnostics
        .iter()
        .filter(|d| d.code.as_deref() == Some("E0413"))
        .count();
    assert_eq!(
        e0413_count_nested,
        1,
        "expected exactly one deduplicated E0413, got:\n{}",
        out_nested.render_diagnostics_plain()
    );

    // 2. Flat 70-way overlapping OR (cost 69 > 64) -> E0413, mir.is_none()
    let mut flat_arms = Vec::new();
    for i in 0..70 {
        if i % 2 == 0 {
            flat_arms.push("(a, _)");
        } else {
            flat_arms.push("(_, a)");
        }
    }
    let flat_70 = format!(
        "package main\nfn Flat70(t (int, int)) int {{\n    match t {{\n        {} if a == 2 => {{ return 1 }}\n        _ => {{ return 0 }}\n    }}\n}}\n",
        flat_arms.join(" | ")
    );
    let out_flat = mink_driver::check_source("flat70.mink", &flat_70);
    assert!(
        out_flat.has_errors(),
        "flat 70-way overlapping OR must fail"
    );
    assert!(
        out_flat.mir.is_none(),
        "flat 70-way over-budget arm must not lower to MIR"
    );
    let e0413_count_flat = out_flat
        .diagnostics
        .iter()
        .filter(|d| d.code.as_deref() == Some("E0413"))
        .count();
    assert_eq!(
        e0413_count_flat,
        1,
        "expected exactly one deduplicated E0413 on flat 70-way OR, got:\n{}",
        out_flat.render_diagnostics_plain()
    );

    // 3. 70-way purely disjoint OR + guard AND 6 nested 2-way overlapping ORs (63 splits <= 64)
    // MUST still compile cleanly and execute accurately!
    let disjoint_alts: Vec<String> = (0..70).map(|i| i.to_string()).collect();
    let ok_src = format!(
        r#"
            package main

            fn Disjoint70(x int, ok bool) int {{
                match x {{
                    {} if ok => {{ return 10 }}
                    _ => {{ return 0 }}
                }}
            }}

            fn Disjoint70WithOneOverlap(t (int, (int, int))) int {{
                match t {{
                    ({}, (a, _) | (_, a)) if a == 2 => {{ return a }}
                    _ => {{ return 0 }}
                }}
            }}

            fn Nested6(
                t ((int, int), (int, int), (int, int), (int, int), (int, int), (int, int)),
            ) int {{
                match t {{
                    (
                        (a, _) | (_, a),
                        (b, _) | (_, b),
                        (c, _) | (_, c),
                        (d, _) | (_, d),
                        (e, _) | (_, e),
                        (f, _) | (_, f),
                    ) if a + b + c + d + e + f == 12 => {{
                        return 1
                    }}
                    _ => {{ return 0 }}
                }}
            }}

            fn Run() int {{
                if Disjoint70(69, true) != 10 || Disjoint70(69, false) != 0 || Disjoint70(70, true) != 0 {{
                    return -1
                }}
                if Disjoint70WithOneOverlap((42, (1, 2))) != 2 || Disjoint70WithOneOverlap((70, (1, 2))) != 0 {{
                    return -2
                }}
                // Last combination (every pair chooses second element = 2, sum = 12)
                if Nested6(((1, 2), (1, 2), (1, 2), (1, 2), (1, 2), (1, 2))) != 1 {{
                    return -3
                }}
                if Nested6(((1, 1), (1, 2), (1, 2), (1, 2), (1, 2), (1, 2))) != 0 {{
                    return -4
                }}
                return 42
            }}
        "#,
        disjoint_alts.join(" | "),
        disjoint_alts.join(" | "),
    );
    let mut out_ok = mink_driver::check_source("disjoint70.mink", &ok_src);
    assert!(
        !out_ok.has_errors(),
        "70-way disjoint OR and 6-nested overlapping OR must compile cleanly, got:\n{}",
        out_ok.render_diagnostics_plain()
    );
    let prog = out_ok.compile_jit().expect("JIT should succeed");
    assert_eq!(prog.call_i64("Run"), 42);
}

#[test]
fn reg_m2b_fix6_empty_struct_pattern_type_args_and_non_struct_recovery() {
    // 1. Unqualified Point[]{...} and Box[]{...} rejected with E0132
    let src = r#"
        package main
        type Point struct { X int; Y int }
        type Box[T] struct { Val T }
        fn Bad(p Point, b Box[int]) int {
            match p {
                Point[]{X: x, Y: y} => {
                    match b {
                        Box[]{Val: v} => { return x + y + v }
                    }
                }
            }
        }
    "#;
    let out = mink_driver::check_source("empty_targs.mink", src);
    assert!(out.has_errors(), "empty [] in struct patterns must fail");
    let e0132_count = out
        .diagnostics
        .iter()
        .filter(|d| d.code.as_deref() == Some("E0132"))
        .count();
    assert_eq!(
        e0132_count,
        2,
        "expected two E0132 errors (Point[] and Box[]), got:\n{}",
        out.render_diagnostics_plain()
    );

    // 2. Package-qualified pkg.Box[]{Val: v} rejected with E0132
    let files = [
        (
            "pkg/pkg.mink",
            r#"
                package pkg
                type Box[T] struct { Val T }
            "#,
        ),
        (
            "main.mink",
            r#"
                package main
                import "pkg"
                fn BadPkg(b pkg.Box[int]) int {
                    match b {
                        pkg.Box[]{Val: v} => { return v }
                    }
                }
            "#,
        ),
    ];
    let out_pkg = mink_driver::check_packages(&files);
    assert!(out_pkg.has_errors(), "pkg.Box[] must fail");
    let rendered_pkg = out_pkg.render_diagnostics_plain();
    assert!(
        rendered_pkg.contains("E0132"),
        "expected E0132 for pkg.Box[], got:\n{rendered_pkg}"
    );

    // 3. Non-struct generic newtype & alias matched against unbound Option TypeVar:
    // MUST emit clean E0206 without cascading E0245 (cannot infer type) or E0256!
    let recovery_src = r#"
        package main

        type Eq interface {
            fn Same(self, other Self) bool
        }

        type Phantom[T Eq] int
        type PhantomAlias[T Eq] = int

        fn RecoverNewtype() {
            o := None
            match o {
                Some(Phantom{}) => {}
                None => {}
            }
        }

        fn RecoverAlias() {
            o := None
            match o {
                Some(PhantomAlias{}) => {}
                None => {}
            }
        }
    "#;
    let out_rec = mink_driver::check_source("recovery.mink", recovery_src);
    assert!(
        out_rec.has_errors(),
        "non-struct generic newtype/alias pattern must fail"
    );
    let rendered_rec = out_rec.render_diagnostics_plain();
    assert!(
        rendered_rec.contains("E0206"),
        "expected E0206 for non-struct generic newtype/alias pattern, got:\n{rendered_rec}"
    );
    assert!(
        !rendered_rec.contains("E0245"),
        "must not cascade E0245 after non-struct newtype/alias failure, got:\n{rendered_rec}"
    );
    assert!(
        !rendered_rec.contains("E0256"),
        "must not cascade E0256 after non-struct newtype/alias failure, got:\n{rendered_rec}"
    );
}

#[test]
fn reg_m2b_fix7_post_inference_ident_pattern_variants() {
    // 1. Positive JIT verification of every late-unified TypeVar / Assoc ident-pattern case:
    //    NoClosureLoop, SurpriseOpt, SurpriseEnum, AssocEnumBug2, ResultNoneBug, TupleNoneBug,
    //    OrVariant (Red | Blue), OrVariantWithBinding, OrVariantGuardedOverlap, OrNone (None | _),
    //    conjunctive (Red, Red), and inner-block shadowing of a unit variant name.
    let prog = jit!(
        r#"
            package main

            type Color enum {
                Red
                Blue
            }

            type HasItem interface {
                type Item
            }

            type ColorCarrier struct {}

            impl HasItem for ColorCarrier {
                type Item = Color
            }

            type Holder[T HasItem] struct {
                Opt Option[T.Item]
            }

            fn MakeHolder[T HasItem]() Holder[T] {
                return Holder[T]{Opt: None}
            }

            fn NoClosureLoop(c Color) int {
                x := None
                for i := 0; i < 2; i += 1 {
                    match x {
                        None => {}
                        Some(v) => {
                            match v {
                                Red => { return 10 }
                                Blue => { return 20 }
                            }
                        }
                    }
                    x = Some(c)
                }
                return 0
            }

            fn SurpriseOpt() int {
                x := None
                f := fn() int {
                    match x {
                        None => { return 1 }
                        Some(v) => {
                            match v {
                                None => { return 10 }
                                _ => { return 20 }
                            }
                        }
                    }
                }
                x = Some(Some(99))
                return f()
            }

            fn SurpriseEnum() int {
                x := None
                f := fn() int {
                    match x {
                        None => { return 1 }
                        Some(v) => {
                            match v {
                                Red => { return 10 }
                                Blue => { return 20 }
                            }
                        }
                    }
                }
                x = Some(Color.Blue)
                return f()
            }

            fn AssocEnumBug2() int {
                h := MakeHolder()
                f := fn() int {
                    match h.Opt {
                        None => { return 1 }
                        Some(v) => {
                            match v {
                                Red => { return 10 }
                                Blue => { return 20 }
                            }
                        }
                    }
                }
                var h2 Holder[ColorCarrier] = Holder[ColorCarrier]{Opt: Some(Color.Blue)}
                h = h2
                return f()
            }

            fn ResultNoneBug() int {
                r := Ok(1)
                f := fn() int {
                    match r {
                        Ok(_) => { return 1 }
                        Err(v) => {
                            match v {
                                None => { return 10 }
                                _ => { return 20 }
                            }
                        }
                    }
                }
                r = Err(Some(99))
                return f()
            }

            fn TupleNoneBug() int {
                x := None
                f := fn() int {
                    match x {
                        None => { return 1 }
                        Some(v) => {
                            match (v, 1) {
                                (None, 1) => { return 10 }
                                _ => { return 20 }
                            }
                        }
                    }
                }
                x = Some(Some(99))
                return f()
            }

            fn OrVariant() int {
                x := None
                f := fn() int {
                    match x {
                        None => { return 0 }
                        Some(v) => {
                            match v {
                                Red | Blue => { return 1 }
                            }
                        }
                    }
                }
                x = Some(Color.Blue)
                return f()
            }

            fn OrVariantWithBinding() int {
                x := None
                f := fn() int {
                    match x {
                        None => { return 0 }
                        Some(v) => {
                            match v {
                                (Red, y) | (Blue, y) => { return y }
                            }
                        }
                    }
                }
                x = Some((Color.Blue, 33))
                return f()
            }

            fn IsBlue(c Color) bool {
                match c {
                    Blue => { return true }
                    Red => { return false }
                }
            }

            fn OrVariantGuardedOverlap(pair (Color, Color)) int {
                x := None
                f := fn() int {
                    match x {
                        None => { return 0 }
                        Some(v) => {
                            match v {
                                (Red, y) | (y, Red) if IsBlue(y) => { return 20 }
                                _ => { return 10 }
                            }
                        }
                    }
                }
                x = Some(pair)
                return f()
            }

            fn OrNone() int {
                x := None
                f := fn() int {
                    match x {
                        None => { return 0 }
                        Some(v) => {
                            match v {
                                None | _ => { return 10 }
                            }
                        }
                    }
                }
                x = Some(Some(99))
                return f()
            }

            fn ConjunctiveDoubleRed() int {
                x := None
                f := fn() int {
                    match x {
                        None => { return 0 }
                        Some(v) => {
                            match v {
                                (Red, Red) => { return 7 }
                                _ => { return 9 }
                            }
                        }
                    }
                }
                x = Some((Color.Red, Color.Blue))
                return f()
            }

            fn InnerShadowingAfterVariant() int {
                x := None
                f := fn() int {
                    match x {
                        None => { return 0 }
                        Some(v) => {
                            match v {
                                Red => {
                                    Red := 55
                                    return Red
                                }
                                Blue => { return 66 }
                            }
                        }
                    }
                }
                x = Some(Color.Red)
                return f()
            }

            type OtherColor enum {
                Red
                Green
            }

            fn TwoEnumsSameVariantOr() int {
                x := None
                f := fn() int {
                    match x {
                        None => { return 0 }
                        Some(v) => {
                            match v {
                                (Red, _) | (_, Red) => { return 15 }
                                _ => { return 16 }
                            }
                        }
                    }
                }
                x = Some((Color.Blue, OtherColor.Red))
                return f()
            }

            fn Run() int {
                if NoClosureLoop(Color.Blue) != 20 || NoClosureLoop(Color.Red) != 10 {
                    return -1
                }
                if SurpriseOpt() != 20 {
                    return -2
                }
                if SurpriseEnum() != 20 {
                    return -3
                }
                if AssocEnumBug2() != 20 {
                    return -4
                }
                if ResultNoneBug() != 20 {
                    return -5
                }
                if TupleNoneBug() != 20 {
                    return -6
                }
                if OrVariant() != 1 {
                    return -7
                }
                if OrVariantWithBinding() != 33 {
                    return -8
                }
                if OrVariantGuardedOverlap((Color.Blue, Color.Red)) != 20 ||
                    OrVariantGuardedOverlap((Color.Red, Color.Blue)) != 20 ||
                    OrVariantGuardedOverlap((Color.Red, Color.Red)) != 10 {
                    return -9
                }
                if OrNone() != 10 {
                    return -10
                }
                if ConjunctiveDoubleRed() != 9 {
                    return -11
                }
                if InnerShadowingAfterVariant() != 55 {
                    return -12
                }
                if TwoEnumsSameVariantOr() != 15 {
                    return -13
                }
                return 42
            }
        "#
    );
    assert_eq!(prog.call_i64("Run"), 42);

    // 2. Negative single-package checks: MissingBlue (E0248), PayloadSilentWild (E0243),
    //    genuine late (x, x) (E0408), genuine late x | _ (E0409), genuine late (x, y) | (y, x)
    //    mismatched types (E0410), and using unit variant as local binding in body / nested closure (E0205).
    for (name, expected_code, src) in [
        (
            "MissingBlue",
            "E0248",
            r#"
                package main
                type Color enum { Red; Blue }
                fn MissingBlue() int {
                    x := None
                    f := fn() int {
                        match x {
                            None => { return 1 }
                            Some(v) => {
                                match v {
                                    Red => { return 10 }
                                }
                            }
                        }
                    }
                    x = Some(Color.Blue)
                    return f()
                }
            "#,
        ),
        (
            "PayloadSilentWild",
            "E0243",
            r#"
                package main
                type Choice enum { A(int); B }
                fn PayloadSilentWild() int {
                    x := None
                    f := fn() int {
                        match x {
                            None => { return 1 }
                            Some(v) => {
                                match v {
                                    A => { return 10 }
                                    B => { return 20 }
                                }
                            }
                        }
                    }
                    x = Some(Choice.B)
                    return f()
                }
            "#,
        ),
        (
            "LateDupBinding",
            "E0408",
            r#"
                package main
                fn LateDupBinding() int {
                    x := None
                    f := fn() int {
                        match x {
                            None => { return 0 }
                            Some(v) => {
                                match v {
                                    (a, a) => { return a }
                                }
                            }
                        }
                    }
                    x = Some((1, 2))
                    return f()
                }
            "#,
        ),
        (
            "LateOrMissingBinding",
            "E0409",
            r#"
                package main
                fn LateOrMissingBinding() int {
                    x := None
                    f := fn() int {
                        match x {
                            None => { return 0 }
                            Some(v) => {
                                match v {
                                    a | _ => { return 1 }
                                }
                            }
                        }
                    }
                    x = Some(1)
                    return f()
                }
            "#,
        ),
        (
            "LateOrTypeMismatch",
            "E0410",
            r#"
                package main
                fn LateOrTypeMismatch() int {
                    x := None
                    f := fn() int {
                        match x {
                            None => { return 0 }
                            Some(v) => {
                                match v {
                                    (a, _) | (_, a) => { return 1 }
                                }
                            }
                        }
                    }
                    x = Some((1, "hi"))
                    return f()
                }
            "#,
        ),
        (
            "UnitVariantUsedAsLocal",
            "E0205",
            r#"
                package main
                type Color enum { Red; Blue }
                fn BadUse() Color {
                    x := None
                    f := fn() Color {
                        match x {
                            None => { return Color.Blue }
                            Some(v) => {
                                match v {
                                    Red => { return Red }
                                    Blue => { return Color.Blue }
                                }
                            }
                        }
                    }
                    x = Some(Color.Red)
                    return f()
                }
            "#,
        ),
        (
            "UnitVariantCapturedInNestedClosure",
            "E0205",
            r#"
                package main
                type Color enum { Red; Blue }
                fn BadCapture() Color {
                    x := None
                    f := fn() Color {
                        match x {
                            None => { return Color.Blue }
                            Some(v) => {
                                match v {
                                    Red => {
                                        g := fn() Color { return Red }
                                        return g()
                                    }
                                    Blue => { return Color.Blue }
                                }
                            }
                        }
                    }
                    x = Some(Color.Red)
                    return f()
                }
            "#,
        ),
        (
            "UnitVariantUsedInGuard",
            "E0205",
            r#"
                package main
                type Color enum { Red; Blue }
                fn IsBlue(c Color) bool {
                    match c {
                        Blue => { return true }
                        Red => { return false }
                    }
                }
                fn BadGuardUse() int {
                    x := None
                    f := fn() int {
                        match x {
                            None => { return 0 }
                            Some(v) => {
                                match v {
                                    Red if IsBlue(Red) => { return 1 }
                                    _ => { return 2 }
                                }
                            }
                        }
                    }
                    x = Some(Color.Red)
                    return f()
                }
            "#,
        ),
    ] {
        let out = mink_driver::check_source(&format!("{name}.mink"), src);
        assert!(
            out.has_errors(),
            "case `{name}` must fail with {expected_code}"
        );
        assert!(
            out.mir.is_none(),
            "case `{name}` must not lower to MIR after error"
        );
        let rendered = out.render_diagnostics_plain();
        assert!(
            rendered.contains(expected_code),
            "case `{name}` expected {expected_code}, got:\n{rendered}"
        );
    }

    // 3. Cross-package unexported enum variant visibility check (E0261) on late-unified TypeVar.
    let cross_pkg_files = [
        (
            "dep/dep.mink",
            r#"
                package dep
                type Secret enum {
                    Public
                    hidden
                }
                fn Make() Secret { return Secret.Public }
            "#,
        ),
        (
            "main.mink",
            r#"
                package main
                import "dep"
                fn CrossPkgHiddenEnumBug() int {
                    x := None
                    f := fn() int {
                        match x {
                            None => { return 0 }
                            Some(v) => {
                                match v {
                                    Public => { return 1 }
                                    hidden => { return 2 }
                                }
                            }
                        }
                    }
                    x = Some(dep.Make())
                    return f()
                }
            "#,
        ),
    ];
    let out_cross = mink_driver::check_packages(&cross_pkg_files);
    assert!(
        out_cross.has_errors(),
        "cross-package unexported enum variant on late TypeVar must fail"
    );
    assert!(out_cross.mir.is_none());
    let rendered_cross = out_cross.render_diagnostics_plain();
    assert!(
        rendered_cross.contains("E0261"),
        "expected E0261 for unexported cross-package variant, got:\n{rendered_cross}"
    );
}

#[test]
fn reg_m2b_fix8_uninhabited_root_cache_and_shared_budget() {
    // 1. Valid 65-level zero-sized acyclic DAG (S0..S65) in a 2-arm bool-tuple (k=8, 256 leaves):
    //    must resolve accurately with 0 errors and complete rapidly (no 349x multiplicative blowup).
    let mut s65_src = String::from("package main\ntype S0 struct {}\n");
    for i in 1..=65 {
        s65_src.push_str(&format!(
            "type S{i} struct {{ A S{}; B S{} }}\n",
            i - 1,
            i - 1
        ));
    }
    s65_src.push_str(
        r#"
        fn BoolTuple8(b0 bool, b1 bool, b2 bool, b3 bool, b4 bool, b5 bool, b6 bool, b7 bool, o Option[S65]) int {
            match (b0, b1, b2, b3, b4, b5, b6, b7, o) {
                (true | false, true | false, true | false, true | false, true | false, true | false, true | false, true | false, None) => { return 1 }
                (true | false, true | false, true | false, true | false, true | false, true | false, true | false, true | false, Some(_)) => { return 2 }
            }
        }
        "#,
    );
    // Also include (u8, E) with 16 S65 fields and 64 u8 arms (1,024 calls to is_ty_uninhabited).
    let fields16: Vec<String> = (0..16).map(|i| format!("F{i} S65")).collect();
    s65_src.push_str(&format!(
        "type BigS65 struct {{ {} }}\n",
        fields16.join("; ")
    ));
    s65_src.push_str("type WrapS65 enum { A(BigS65); B }\n");
    s65_src.push_str("fn ManyU8(x u8, e WrapS65) int {\n    match (x, e) {\n");
    for i in 0..64 {
        s65_src.push_str(&format!(
            "        ({i}, WrapS65.A(_)) => {{ return {i} }}\n"
        ));
    }
    s65_src.push_str(
        "        (_, WrapS65.B) => { return 100 }\n        _ => { return 200 }\n    }\n}\n",
    );

    let t0 = std::time::Instant::now();
    let out_s65 = mink_driver::check_source("s65_dag.mink", &s65_src);
    let elapsed_s65 = t0.elapsed();
    assert!(
        !out_s65.has_errors(),
        "valid S65 DAG matches must compile with 0 errors, got:\n{}",
        out_s65.render_diagnostics_plain()
    );
    assert!(
        elapsed_s65 < std::time::Duration::from_secs(2),
        "S65 DAG exhaustiveness took too long ({elapsed_s65:?})"
    );

    // 2. Uninhabited 65-level DAG (S0..S64 + trailing Never): Option[Dead65] with only None is exhaustive.
    let mut dead65_src = String::from("package main\ntype Never enum {}\ntype S0 struct {}\n");
    for i in 1..=64 {
        dead65_src.push_str(&format!(
            "type S{i} struct {{ A S{}; B S{} }}\n",
            i - 1,
            i - 1
        ));
    }
    dead65_src.push_str("type Dead65 struct { Left S64; Right S64; Dead Never }\n");
    dead65_src.push_str(
        "fn OnlyNone(o Option[Dead65]) int {\n    match o {\n        None => { return 77 }\n    }\n}\n",
    );
    dead65_src
        .push_str("fn Run() int {\n    var o Option[Dead65] = None\n    return OnlyNone(o)\n}\n");
    let mut out_dead65 = mink_driver::check_source("dead65.mink", &dead65_src);
    assert!(
        !out_dead65.has_errors(),
        "Option[Dead65] must be exhaustive, got:\n{}",
        out_dead65.render_diagnostics_plain()
    );
    let prog_dead65 = out_dead65.compile_jit().expect("JIT should succeed");
    assert_eq!(prog_dead65.call_i64("Run"), 77);

    // 3. Cyclic 25-node struct DAG (C0..C24 -> C0) queried across 256 leaves:
    //    must terminate rapidly without hanging (root + per-call cyclic memoization + shared budget).
    let mut cyc_src = String::from("package main\n");
    for i in 0..24 {
        cyc_src.push_str(&format!(
            "type C{i} struct {{ A C{}; B C{} }}\n",
            i + 1,
            i + 1
        ));
    }
    cyc_src.push_str("type C24 struct { A C0; B C0 }\n");
    let cyc_fields16: Vec<String> = (0..16).map(|i| format!("F{i} C0")).collect();
    cyc_src.push_str(&format!(
        "type CycPack struct {{ {} }}\n",
        cyc_fields16.join("; ")
    ));
    cyc_src.push_str("type CycWrap enum { A(CycPack); B }\n");
    cyc_src.push_str("fn CyclicMatch(x u8, e CycWrap) int {\n    match (x, e) {\n");
    for i in 0..16 {
        cyc_src.push_str(&format!(
            "        ({i}, CycWrap.A(_)) => {{ return {i} }}\n"
        ));
    }
    cyc_src
        .push_str("        (_, CycWrap.B) => { return 1 }\n        _ => { return 2 }\n    }\n}\n");

    let t1 = std::time::Instant::now();
    let out_cyc = mink_driver::check_source("cyclic_dag.mink", &cyc_src);
    let elapsed_cyc = t1.elapsed();
    assert!(
        elapsed_cyc < std::time::Duration::from_secs(2),
        "cyclic C0..C24 -> C0 match took too long ({elapsed_cyc:?})"
    );
    // validate_layouts rejects recursive value structs cleanly.
    assert!(out_cyc.has_errors());

    // 4. Over-depth acyclic DAG (S0..S300, depth 300 > MAX_UNINHABITED_DEPTH 256)
    //    queried across 256 leaves: root + per-call memoization keeps it fast.
    let mut s300_src = String::from("package main\ntype S0 struct {}\n");
    for i in 1..=300 {
        s300_src.push_str(&format!(
            "type S{i} struct {{ A S{}; B S{} }}\n",
            i - 1,
            i - 1
        ));
    }
    s300_src.push_str(
        r#"
        fn OverDepth(b0 bool, b1 bool, b2 bool, b3 bool, b4 bool, b5 bool, b6 bool, b7 bool, o Option[S300]) int {
            match (b0, b1, b2, b3, b4, b5, b6, b7, o) {
                (true | false, true | false, true | false, true | false, true | false, true | false, true | false, true | false, None) => { return 1 }
                (true | false, true | false, true | false, true | false, true | false, true | false, true | false, true | false, Some(_)) => { return 2 }
            }
        }
        "#,
    );
    let t2 = std::time::Instant::now();
    let out_s300 = mink_driver::check_source("s300_dag.mink", &s300_src);
    let elapsed_s300 = t2.elapsed();
    assert!(
        !out_s300.has_errors(),
        "valid S300 DAG must compile cleanly, got:\n{}",
        out_s300.render_diagnostics_plain()
    );
    assert!(
        elapsed_s300 < std::time::Duration::from_secs(2),
        "S300 DAG exhaustiveness took too long ({elapsed_s300:?})"
    );
}

#[test]
fn reg_m2b_fix9_guard_split_budget_unconditional_and_error_recovery() {
    // 1. SixtyTwoAlts (6 + 6 + 50 disjoint-with-nested-overlap alts): previously slipped through
    //    at 57/64 budget and emitted 2,499 guard copies. Must now fail fast with E0413.
    let d_m = |var: &str, m: usize| -> String {
        let mut parts = Vec::with_capacity(m + 1);
        for i in 0..m {
            parts.push(format!("({i}, ({var}, 0))"));
        }
        parts.push(format!("({m}, ({var}, _) | (_, {var}))"));
        parts.join(" | ")
    };

    let sixty_two = format!(
        r#"
            package main
            fn Guard(a int, b int, c int) bool {{ return a + b + c == 99 }}
            fn SixtyTwoAlts(t ((int, (int, int)), (int, (int, int)), (int, (int, int)))) int {{
                match t {{
                    ({}, {}, {}) if Guard(a, b, c) => {{ return 1 }}
                    _ => {{ return 0 }}
                }}
            }}
        "#,
        d_m("a", 5),
        d_m("b", 5),
        d_m("c", 49),
    );

    // 2. Bomb (5 overlapping pairs + D_50): previously 63/64 budget -> 1,664 guard copies.
    let bomb = format!(
        r#"
            package main
            fn Guard(a int, b int, c int, d int, e int, f int) bool {{
                return a + b + c + d + e + f == 12
            }}
            fn Bomb(t ((int, int), (int, int), (int, int), (int, int), (int, int), (int, (int, int)))) int {{
                match t {{
                    (
                        (a, _) | (_, a),
                        (b, _) | (_, b),
                        (c, _) | (_, c),
                        (d, _) | (_, d),
                        (e, _) | (_, e),
                        {},
                    ) if Guard(a, b, c, d, e, f) => {{ return 1 }}
                    _ => {{ return 0 }}
                }}
            }}
        "#,
        d_m("f", 50),
    );

    // 3. FlatDisjOneOv (M=200): previously 1/64 budget -> 202 guard copies.
    let flat_disj_one_ov = format!(
        r#"
            package main
            fn FlatDisjOneOv(t (int, (int, int))) int {{
                match t {{
                    {} if a == 2 => {{ return 1 }}
                    _ => {{ return 0 }}
                }}
            }}
        "#,
        d_m("a", 200),
    );

    // 4. 30-element error-recovery tuple where alt 2 has out-of-range u8 literal 999 (None)
    //    before (1 | _): previously hung O(2^30) because None returned true early without visiting rest!
    let elem_tys: Vec<&str> = (0..30).map(|_| "(int, (u8, int))").collect();
    let elem_pats: Vec<&str> = (0..30)
        .map(|_| "(0, (0, 0)) | (1, (0, 0)) | (2, (999, (1 | _)))")
        .collect();
    let err_recovery_30 = format!(
        "package main\nfn ErrRec30(t ({})) int {{\n    match t {{\n        ({}) if true => {{ return 1 }}\n        _ => {{ return 0 }}\n    }}\n}}\n",
        elem_tys.join(", "),
        elem_pats.join(", "),
    );

    for (name, src) in [
        ("SixtyTwoAlts", sixty_two),
        ("Bomb", bomb),
        ("FlatDisjOneOv", flat_disj_one_ov),
        ("ErrRec30", err_recovery_30),
    ] {
        let t0 = std::time::Instant::now();
        let out = mink_driver::check_source(&format!("{name}.mink"), &src);
        let elapsed = t0.elapsed();
        assert!(
            elapsed < std::time::Duration::from_secs(2),
            "case `{name}` took too long ({elapsed:?})"
        );
        assert!(out.has_errors(), "case `{name}` must fail with E0413");
        assert!(out.mir.is_none(), "case `{name}` must not lower to MIR");
        let rendered = out.render_diagnostics_plain();
        assert!(
            rendered.contains("E0413"),
            "case `{name}` expected E0413, got:\n{rendered}"
        );
    }

    // 5. Purely disjoint 70-way OR and (0|...|69, (a,_)|(_,a)) STILL compile & JIT cleanly (0 cost on disjoint fast path).
    let disjoint70: Vec<String> = (0..70).map(|i| i.to_string()).collect();
    let ok_src = format!(
        r#"
            package main
            fn StillFast(t (int, (int, int))) int {{
                match t {{
                    ({}, (a, _) | (_, a)) if a == 2 => {{ return a }}
                    _ => {{ return 0 }}
                }}
            }}
            fn Run() int {{
                if StillFast((69, (1, 2))) != 2 || StillFast((70, (1, 2))) != 0 {{
                    return -1
                }}
                return 42
            }}
        "#,
        disjoint70.join(" | "),
    );
    let mut out_ok = mink_driver::check_source("still_fast.mink", &ok_src);
    assert!(
        !out_ok.has_errors(),
        "purely disjoint 70-way OR paired with 1 overlap must stay valid, got:\n{}",
        out_ok.render_diagnostics_plain()
    );
    let prog = out_ok.compile_jit().expect("JIT should succeed");
    assert_eq!(prog.call_i64("Run"), 42);
}

#[test]
fn reg_m2b_fix10_empty_type_args_in_type_position_and_nested_patterns() {
    // 1. Unqualified type positions and nested struct pattern type args:
    //    Box[Point[]]{Val: q}, fn F(p Point[]), Color[], Newtype[], Alias[], Iface[]
    let src = r#"
        package main
        type Point struct { X int; Y int }
        type Box[T] struct { Val T }
        type Color enum { Red; Blue }
        type Newtype int
        type Alias = int
        type Iface interface { fn Ping(self) int }

        fn Bad(p Point[], c Color[], n Newtype[], a Alias[], i Iface[], b Box[Point]) int {
            match b {
                Box[Point[]]{Val: q} => { return p.X + q.Y }
            }
        }
    "#;
    let out = mink_driver::check_source("empty_type_args_pos.mink", src);
    assert!(out.has_errors(), "empty [] in type position must fail");
    assert!(out.mir.is_none());
    let e0132_count = out
        .diagnostics
        .iter()
        .filter(|d| d.code.as_deref() == Some("E0132"))
        .count();
    assert_eq!(
        e0132_count,
        6,
        "expected 6 E0132 diagnostics (Point[], Color[], Newtype[], Alias[], Iface[], Box[Point[]]), got:\n{}",
        out.render_diagnostics_plain()
    );

    // 2. Package-qualified dep.Box[dep.Point[]]{Val: q} and dep.Point[] parameter type:
    let files = [
        (
            "dep/dep.mink",
            r#"
                package dep
                type Point struct { X int; Y int }
                type Box[T] struct { Val T }
            "#,
        ),
        (
            "main.mink",
            r#"
                package main
                import "dep"
                fn BadPkg(p dep.Point[], b dep.Box[dep.Point]) int {
                    match b {
                        dep.Box[dep.Point[]]{Val: q} => { return p.X + q.Y }
                    }
                }
            "#,
        ),
    ];
    let out_pkg = mink_driver::check_packages(&files);
    assert!(
        out_pkg.has_errors(),
        "empty [] in package-qualified type position must fail"
    );
    assert!(out_pkg.mir.is_none());
    let pkg_e0132_count = out_pkg
        .diagnostics
        .iter()
        .filter(|d| d.code.as_deref() == Some("E0132"))
        .count();
    assert_eq!(
        pkg_e0132_count,
        2,
        "expected 2 E0132 diagnostics (dep.Point[] and dep.Box[dep.Point[]]), got:\n{}",
        out_pkg.render_diagnostics_plain()
    );
}

#[test]
fn reg_m2b_fix11_exhaust_depth_and_epoch_cache() {
    // 1. Acyclic depth-256 diamond where the long chain hits MAX_UNINHABITED_DEPTH (256)
    //    before the shallow field visits the same uninhabited struct at depth 1:
    //    both field orders (Long first vs Short first) must prove uninhabited and JIT cleanly.
    let mut diamond_src = String::from(
        "package main\ntype Never enum {}\ntype C0 struct { N Never }\ntype X struct { N Never }\ntype A1 struct { F X }\n",
    );
    for i in 1..=255 {
        diamond_src.push_str(&format!("type C{i} struct {{ A C{} }}\n", i - 1));
    }
    for i in 2..=256 {
        diamond_src.push_str(&format!("type A{i} struct {{ F A{} }}\n", i - 1));
    }
    diamond_src.push_str(
        r#"
        type Top1 struct { Long C255; Short C0 }
        type Top2 struct { Short C0; Long C255 }
        type Root1 struct { Long A256; Short A1 }
        type Root2 struct { Short A1; Long A256 }

        fn OnlyNoneTop1(o Option[Top1]) int {
            match o {
                None => { return 77 }
            }
        }

        fn OnlyNoneTop2(o Option[Top2]) int {
            match o {
                None => { return 77 }
            }
        }

        fn OnlyNoneRoot1(o Option[Root1]) int {
            match o {
                None => { return 77 }
            }
        }

        fn OnlyNoneRoot2(o Option[Root2]) int {
            match o {
                None => { return 77 }
            }
        }

        fn Run() int {
            var o1 Option[Top1] = None
            var o2 Option[Top2] = None
            var r1 Option[Root1] = None
            var r2 Option[Root2] = None
            if OnlyNoneTop1(o1) != 77 || OnlyNoneTop2(o2) != 77 ||
                OnlyNoneRoot1(r1) != 77 || OnlyNoneRoot2(r2) != 77 {
                return -1
            }
            return 77
        }
        "#,
    );

    let t0 = std::time::Instant::now();
    let mut out_diamond = mink_driver::check_source("depth256_diamond.mink", &diamond_src);
    let elapsed_diamond = t0.elapsed();
    assert!(
        elapsed_diamond < std::time::Duration::from_secs(2),
        "depth-256 diamond exhaustiveness took too long ({elapsed_diamond:?})"
    );
    assert!(
        !out_diamond.has_errors(),
        "both Long-first and Short-first depth-256 uninhabited diamonds must be exhaustive, got:\n{}",
        out_diamond.render_diagnostics_plain()
    );
    let prog = out_diamond.compile_jit().expect("JIT should succeed");
    assert_eq!(prog.call_i64("Run"), 77);

    // 2. Cyclic diamond DAG containing `Never`: `A` is proven uninhabited via `Y: Never`
    //    after `B` transiently failed on cycle `A -> B -> A`; epoch invalidation must allow
    //    `V2(W)` -> `B` -> `Back(A)` to prove `Root` uninhabited with zero E0248 / E0210.
    let cyclic_diamond_src = r#"
        package main
        type Never enum {}
        type A struct { X B; Y Never }
        type B enum { Back(A) }
        type W struct { Inner B }
        type Root enum { V1(A); V2(W) }

        fn OnlyNoneCyclicDiamond(o Option[Root]) int {
            match o {
                None => { return 77 }
            }
        }
    "#;
    let t1 = std::time::Instant::now();
    let out_cyc = mink_driver::check_source("cyclic_diamond_never.mink", cyclic_diamond_src);
    let elapsed_cyc = t1.elapsed();
    assert!(
        elapsed_cyc < std::time::Duration::from_secs(2),
        "cyclic diamond exhaustiveness took too long ({elapsed_cyc:?})"
    );
    let rendered_cyc = out_cyc.render_diagnostics_plain();
    assert!(
        !rendered_cyc.contains("E0248") && !rendered_cyc.contains("E0210"),
        "Root must be proven uninhabited with zero E0248/E0210, got:\n{rendered_cyc}"
    );
}

#[test]
fn reg_m2b_fix12_deferred_arm_body_or_unify_and_fixpoint() {
    // 1. Positive JIT suite covering every M2B-FIX-12 repro:
    //    - Nested OR combined_reuse / remapping (SilentMiscompile string, int, escaped closure + GC)
    //    - Eager non-deferred OR unification (r := Err(...): field, method, index, tuple proj,
    //      call, if, !, swapped tuple arithmetic, guard, qualified enum match, u8 IntVar narrowing)
    //    - Fixpoint convergence: (Some(c), _) | (_, Some(c)) -> match c { Red => 1; _ => 2 },
    //      Option None vs Some(99), 2-hop chain, reverse order, (Red, a) | (Blue, a), p.X
    //    - Zero shadowing: None => return None, OptStrToOptInt, outer Red := 99, outer Red := Color.Blue,
    //      const Red, fn Red(), prelude Some/Ok/Err, Color.Blue, outer Red = 99, outer guard Red == 99,
    //      nested closure capturing outer z inside deferred arm, conjunctive (Red, Red) on (Color, int)
    //      and (Color, Palette), ((Red, Red) | (Blue, Red)), and mutual-arm constraint.
    let prog = jit!(
        r#"
            package main

            type Point struct { X int }

            impl Point {
                fn Get(self) int {
                    return self.X
                }
            }

            type Color enum { Red; Blue }
            type Palette enum { Cyan; Magenta }
            type C enum { A; B }
            type TagSome enum { Some; Other }
            type TagRes enum { Ok; Err; Other }
            type TagColor enum { Color; Other }

            const ConstRed = 99

            fn FnRed() int {
                return 99
            }

            // m2b_rev_6 Finding #2: nested OR inside deferred outer OR (string + int + heap closure)
            fn SilentMiscompile(tag string) string {
                x := None
                f := fn() string {
                    match x {
                        None => { return "none" }
                        Some(v) => {
                            match (0, (v, "real")) {
                                (1, (a, "x")) | (0, ("two", a) | ("three", a)) => { return a }
                                _ => { return "miss" }
                            }
                        }
                    }
                }
                x = Some(tag)
                return f()
            }

            fn SilentMiscompileIntAndHeap(tag int) int {
                x := None
                var getter fn() int = fn() int { return -1 }
                f := fn() int {
                    match x {
                        None => { return 0 }
                        Some(v) => {
                            match (0, (v, 77)) {
                                (1, (a, 9)) | (0, (2, a) | (3, a)) => {
                                    getter = fn() int { return a }
                                    return a
                                }
                                _ => { return -2 }
                            }
                        }
                    }
                }
                x = Some(tag)
                first := f()
                gc()
                return first + getter()
            }

            // m2b_chal_5 Bug 1: everyday r := Err(...) OR-pattern parity
            fn ErrOrField(p Point) int {
                r := Err(p)
                match r {
                    Ok(v) | Err(v) => { return v.X }
                }
            }

            fn ErrOrMethod(p Point) int {
                r := Err(p)
                match r {
                    Ok(v) | Err(v) => { return v.Get() }
                }
            }

            fn ErrOrIndex(s []int) int {
                r := Err(s)
                match r {
                    Ok(v) | Err(v) => { return v[0] }
                }
            }

            fn ErrOrTupleProj(t (int, string)) int {
                r := Err(t)
                match r {
                    Ok(v) | Err(v) => { return v.0 }
                }
            }

            fn ErrOrCall(g fn() int) int {
                r := Err(g)
                match r {
                    Ok(v) | Err(v) => { return v() }
                }
            }

            fn ErrOrIfAndNot(b bool) int {
                r1 := Err(b)
                r2 := Err(b)
                var out int = 0
                match r1 {
                    Ok(v) | Err(v) => {
                        if v {
                            out += 10
                        }
                    }
                }
                match r2 {
                    Ok(v) | Err(v) => {
                        if !v {
                            out += 1
                        } else {
                            out += 2
                        }
                    }
                }
                return out
            }

            fn ErrOrSwapArith(p (int, int)) int {
                r := Err(p)
                match r {
                    Ok((a, b)) | Err((b, a)) => { return a + b }
                }
            }

            fn ErrOrGuard(p Point) int {
                r := Err(p)
                match r {
                    Ok(v) | Err(v) if v.X > 0 => { return v.X }
                    _ => { return 0 }
                }
            }

            fn ErrOrMatchC(c C) int {
                r := Err(c)
                match r {
                    Ok(v) | Err(v) => {
                        match v {
                            C.A => { return 1 }
                            C.B => { return 2 }
                        }
                    }
                }
            }

            fn ErrOrNarrowU8() u8 {
                r := Err(10)
                match r {
                    Ok(v) | Err(v) => {
                        var b u8 = v
                        return b
                    }
                }
            }

            // m2b_chal_6 Bug 1: fixpoint convergence across OR-patterns and nested matches
            fn OrIntoColorMatch() int {
                x := None
                match (x, Some(Color.Blue)) {
                    (Some(c), _) | (_, Some(c)) => {
                        match c {
                            Red => { return 1 }
                            _ => { return 2 }
                        }
                    }
                    (None, None) => { return 0 }
                }
            }

            fn OrIntoOptionMatch() int {
                x := None
                var inner Option[int] = Some(99)
                match (x, Some(inner)) {
                    (Some(o), _) | (_, Some(o)) => {
                        match o {
                            None => { return 1 }
                            _ => { return 2 }
                        }
                    }
                    (None, None) => { return 0 }
                }
            }

            fn OrTwoHopChain() int {
                x := None
                y := None
                f := fn() int {
                    match (x, y) {
                        (Some(c1), _) | (_, Some(c1)) => {
                            z := None
                            match (z, Some(c1)) {
                                (Some(c2), _) | (_, Some(c2)) => {
                                    match c2 {
                                        Red => { return 1 }
                                        _ => { return 2 }
                                    }
                                }
                                (None, None) => { return -1 }
                            }
                        }
                        (None, None) => { return 0 }
                    }
                }
                y = Some(Color.Blue)
                return f()
            }

            fn OrReverseOrder() int {
                x := None
                f := fn() int {
                    match x {
                        None => { return 0 }
                        Some(v) => {
                            match v {
                                Red => { return 12 }
                                _ => { return 22 }
                            }
                        }
                    }
                }
                y := None
                g := fn() int {
                    match (x, y) {
                        (Some(c), _) | (_, Some(c)) => {
                            _ = c
                            return 1
                        }
                        (None, None) => { return 0 }
                    }
                }
                y = Some(Color.Blue)
                _ = g()
                return f()
            }

            fn OrReverseOrderMatched() int {
                x := None
                f := fn() int {
                    match x {
                        None => { return 0 }
                        Some(v) => {
                            match v {
                                Red => { return 12 }
                                _ => { return 22 }
                            }
                        }
                    }
                }
                y := None
                g := fn() int {
                    match (x, y) {
                        (Some(c), _) | (_, Some(c)) => {
                            _ = c
                            return 1
                        }
                        (None, None) => { return 0 }
                    }
                }
                y = Some(Color.Blue)
                x = Some(Color.Blue)
                _ = g()
                return f()
            }

            fn OrIntoDisjointColorPair() int {
                x := None
                match (x, Some((Color.Blue, 42))) {
                    (Some(p), _) | (_, Some(p)) => {
                        match p {
                            (Red, a) | (Blue, a) => { return a }
                        }
                    }
                    (None, None) => { return 0 }
                }
            }

            fn OrIntoPointField() int {
                x := None
                match (x, Some(Point{X: 42})) {
                    (Some(p), _) | (_, Some(p)) => { return p.X }
                    (None, None) => { return 0 }
                }
            }

            // m2b_rev_5 Findings 1-3 + m2b_chal_5 Bug 2 + m2b_chal_6 Bugs 2-3
            fn OptNonePassthrough(inner Option[int]) Option[int] {
                x := None
                f := fn() Option[int] {
                    match x {
                        None => { return None }
                        Some(v) => {
                            match v {
                                None => { return None }
                                Some(n) => { return Some(n + 1) }
                            }
                        }
                    }
                }
                x = Some(inner)
                return f()
            }

            fn OptStrToOptInt(inner Option[string]) Option[int] {
                x := None
                f := fn() Option[int] {
                    match x {
                        None => { return None }
                        Some(v) => {
                            match v {
                                None => { return None }
                                _ => { return Some(1) }
                            }
                        }
                    }
                }
                x = Some(inner)
                return f()
            }

            fn OuterIntAndAssignAndGuard() int {
                Red := 99
                x := None
                f := fn() int {
                    match x {
                        None => { return 0 }
                        Some(v) => {
                            match v {
                                Red if Red == 99 => {
                                    Red = 100
                                    return Red
                                }
                                _ => { return -1 }
                            }
                        }
                    }
                }
                x = Some(Color.Red)
                return f() + Red
            }

            fn OuterColorLocal() int {
                Red := Color.Blue
                x := None
                f := fn() Color {
                    match x {
                        None => { return Color.Red }
                        Some(v) => {
                            match v {
                                Red => { return Red }
                                Blue => { return Color.Red }
                            }
                        }
                    }
                }
                x = Some(Color.Red)
                match f() {
                    Blue => { return 42 }
                    Red => { return -1 }
                }
            }

            fn OuterConstAndFnShadow() int {
                const Red = 99
                x := None
                f := fn() int {
                    match x {
                        None => { return 0 }
                        Some(v) => {
                            match v {
                                Red => { return Red }
                                Blue => { return FnRed() }
                            }
                        }
                    }
                }
                x = Some(Color.Red)
                return f()
            }

            fn TopLevelFnRed() int {
                x := None
                f := fn() int {
                    match x {
                        None => { return 0 }
                        Some(v) => {
                            match v {
                                FnRed => { return FnRed() }
                                _ => { return -1 }
                            }
                        }
                    }
                }
                x = Some(TagFn.FnRed)
                return f()
            }

            type TagFn enum { FnRed; Other }

            fn PreludeConstructorsNotShadowed() int {
                x := None
                f := fn() Option[int] {
                    match x {
                        None => { return None }
                        Some(v) => {
                            match v {
                                Some => { return Some(42) }
                                Other => { return None }
                            }
                        }
                    }
                }
                x = Some(TagSome.Some)

                y := None
                g := fn() Result[int, string] {
                    match y {
                        None => { return Err("none") }
                        Some(v) => {
                            match v {
                                Ok => { return Ok(42) }
                                Err => { return Err("fail") }
                                Other => { return Ok(0) }
                            }
                        }
                    }
                }
                y = Some(TagRes.Ok)

                z := None
                h := fn() Color {
                    match z {
                        None => { return Color.Red }
                        Some(v) => {
                            match v {
                                Color => { return Color.Blue }
                                Other => { return Color.Red }
                            }
                        }
                    }
                }
                z = Some(TagColor.Color)

                var sum int = 0
                match f() {
                    Some(n) => { sum += n }
                    None => {}
                }
                match g() {
                    Ok(n) => { sum += n }
                    Err(_) => {}
                }
                match h() {
                    Blue => { sum += 1 }
                    Red => {}
                }
                return sum
            }

            fn ConjunctiveVariantThenBinding() int {
                x := None
                f := fn() int {
                    match x {
                        None => { return 0 }
                        Some(v) => {
                            match v {
                                (Red, Red) => { return Red }
                                _ => { return -1 }
                            }
                        }
                    }
                }
                x = Some((Color.Red, 77))

                y := None
                g := fn() int {
                    match y {
                        None => { return 0 }
                        Some(v) => {
                            match v {
                                (Red, Red) | (Blue, Red) => { return Red }
                            }
                        }
                    }
                }
                y = Some((Color.Blue, 23))

                z := None
                h := fn() int {
                    match z {
                        None => { return 0 }
                        Some((a, b)) => {
                            match (a, b) {
                                (Red, Red) => {
                                    _ = Red
                                    return 1
                                }
                                (Blue, _) => { return 2 }
                            }
                        }
                    }
                }
                z = Some((Color.Red, Palette.Cyan))

                return f() + g() + h()
            }

            fn TransitiveClosureCaptureInDeferredArm() int {
                outer_val := 30
                x := None
                f := fn() int {
                    match x {
                        None => { return 0 }
                        Some(v) => {
                            match v {
                                Red => {
                                    g := fn() int { return outer_val + 12 }
                                    return g()
                                }
                                Blue => { return outer_val }
                            }
                        }
                    }
                }
                x = Some(Color.Red)
                return f()
            }

            fn MutualArmConstraint() int {
                x := None
                f := fn() int {
                    match x {
                        None => { return 0 }
                        Some(v) => {
                            match v {
                                Red => { return 1 }
                                other => {
                                    var c Color = other
                                    _ = c
                                    return 2
                                }
                            }
                        }
                    }
                }
                x = Some(Color.Blue)
                return f()
            }

            fn Run() int {
                if SilentMiscompile("three") != "real" || SilentMiscompile("two") != "real" {
                    return -1
                }
                if SilentMiscompileIntAndHeap(3) != 154 || SilentMiscompileIntAndHeap(2) != 154 {
                    return -2
                }
                p := Point{X: 42}
                if ErrOrField(p) != 42 || ErrOrMethod(p) != 42 || ErrOrIndex([]int{42}) != 42 ||
                    ErrOrTupleProj((42, "ok")) != 42 || ErrOrCall(fn() int { return 42 }) != 42 ||
                    ErrOrIfAndNot(true) != 12 || ErrOrSwapArith((10, 32)) != 42 ||
                    ErrOrGuard(p) != 42 || ErrOrMatchC(C.B) != 2 || ErrOrNarrowU8() != 10 {
                    return -3
                }
                if OrIntoColorMatch() != 2 || OrIntoOptionMatch() != 2 ||
                    OrTwoHopChain() != 2 || OrReverseOrder() != 0 ||
                    OrReverseOrderMatched() != 22 ||
                    OrIntoDisjointColorPair() != 42 || OrIntoPointField() != 42 {
                    return -4
                }
                var none_int Option[int] = None
                match OptNonePassthrough(none_int) {
                    None => {}
                    Some(_) => { return -5 }
                }
                match OptNonePassthrough(Some(41)) {
                    Some(42) => {}
                    _ => { return -6 }
                }
                var none_str Option[string] = None
                match OptStrToOptInt(none_str) {
                    None => {}
                    Some(_) => { return -7 }
                }
                match OptStrToOptInt(Some("hi")) {
                    Some(1) => {}
                    _ => { return -8 }
                }
                if OuterIntAndAssignAndGuard() != 200 || OuterColorLocal() != 42 ||
                    OuterConstAndFnShadow() != 99 || TopLevelFnRed() != 99 ||
                    PreludeConstructorsNotShadowed() != 85 {
                    return -9
                }
                if ConjunctiveVariantThenBinding() != 101 {
                    return -10
                }
                if TransitiveClosureCaptureInDeferredArm() != 42 || MutualArmConstraint() != 2 {
                    return -11
                }
                return 42
            }
        "#
    );
    assert_eq!(prog.call_i64("Run"), 42);

    // 2. Imported package alias `dep.Val()` not shadowed by deferred unit variant named `dep`.
    let pkg_files = [
        (
            "dep/dep.mink",
            r#"
                package dep
                fn Val() int { return 42 }
            "#,
        ),
        (
            "main.mink",
            r#"
                package main
                import "dep"
                type TagDep enum { dep; Other }
                fn Run() int {
                    x := None
                    f := fn() int {
                        match x {
                            None => { return 0 }
                            Some(v) => {
                                match v {
                                    dep => { return dep.Val() }
                                    Other => { return -1 }
                                }
                            }
                        }
                    }
                    x = Some(TagDep.dep)
                    return f()
                }
            "#,
        ),
    ];
    let mut out_pkg = mink_driver::check_packages(&pkg_files);
    assert!(
        !out_pkg.has_errors(),
        "imported package alias must not be shadowed by deferred unit variant, got:\n{}",
        out_pkg.render_diagnostics_plain()
    );
    let prog_pkg = out_pkg.compile_jit().expect("JIT should succeed");
    assert_eq!(prog_pkg.call_i64("Run"), 42);

    // 3. m2b_chal_6 Bug 1B: non-exhaustive match after OR-unification must fail with E0248.
    let non_exh_src = r#"
        package main
        type Color enum { Red; Blue }
        fn Run() int {
            x := None
            match (x, Some(Color.Blue)) {
                (Some(c), _) | (_, Some(c)) => {
                    match c {
                        Red => { return 1 }
                    }
                }
                (None, None) => { return 0 }
            }
        }
    "#;
    let out_non_exh = mink_driver::check_source("or_non_exh.mink", non_exh_src);
    assert!(out_non_exh.has_errors());
    assert!(out_non_exh.mir.is_none());
    assert!(
        out_non_exh.render_diagnostics_plain().contains("E0248"),
        "expected E0248, got:\n{}",
        out_non_exh.render_diagnostics_plain()
    );

    // 4. m2b_rev_5 Finding #4 + m2b_rev_6 Finding #3: exact SINGLE E0408 (never 2!)
    //    on mixed non-deferred / deferred OR-patterns colliding with outer binding.
    for (name, src) in [
        (
            "SingleE0408_Rev5",
            r#"
                package main
                fn Bad() int {
                    x_opt := None
                    f := fn() int {
                        match x_opt {
                            None => { return 0 }
                            Some(v) => {
                                match ((1, v), 2) {
                                    ((x, a) | (a, x), x) => { return x + a }
                                }
                            }
                        }
                    }
                    x_opt = Some(10)
                    return f()
                }
            "#,
        ),
        (
            "SingleE0408_Rev5_StillDeferred",
            r#"
                package main
                fn Bad() int {
                    x_opt := None
                    f := fn() int {
                        match x_opt {
                            None => { return 0 }
                            Some(v) => {
                                match ((1, v), 2) {
                                    ((x, a) | (b, x), x) => { return x }
                                }
                            }
                        }
                    }
                    x_opt = Some(10)
                    return f()
                }
            "#,
        ),
        (
            "SingleE0408_Rev6",
            r#"
                package main
                fn Bad() int {
                    x_opt := None
                    f := fn() int {
                        match x_opt {
                            None => { return 0 }
                            Some(v) => {
                                match (10, (1, v)) {
                                    (a, (a, 1) | (2, a)) => { return a }
                                    _ => { return 0 }
                                }
                            }
                        }
                    }
                    x_opt = Some(10)
                    return f()
                }
            "#,
        ),
    ] {
        let out = mink_driver::check_source(&format!("{name}.mink"), src);
        assert!(out.has_errors(), "{name} must fail");
        assert!(out.mir.is_none(), "{name} must not lower to MIR");
        let e0408_count = out
            .diagnostics
            .iter()
            .filter(|d| d.code.as_deref() == Some("E0408"))
            .count();
        assert_eq!(
            e0408_count,
            1,
            "{name} must emit exactly 1 E0408 (no duplicate), got:\n{}",
            out.render_diagnostics_plain()
        );
    }

    // 5. Genuinely undefined `Red` inside deferred variant arm (body, nested closure, guard)
    //    must STILL emit E0205 with `mir.is_none()`.
    for (name, src) in [
        (
            "UndefRedBody",
            r#"
                package main
                type Color enum { Red; Blue }
                fn Bad() Color {
                    x := None
                    f := fn() Color {
                        match x {
                            None => { return Color.Blue }
                            Some(v) => {
                                match v {
                                    Red => { return Red }
                                    Blue => { return Color.Blue }
                                }
                            }
                        }
                    }
                    x = Some(Color.Red)
                    return f()
                }
            "#,
        ),
        (
            "UndefRedClosure",
            r#"
                package main
                type Color enum { Red; Blue }
                fn Bad() Color {
                    x := None
                    f := fn() Color {
                        match x {
                            None => { return Color.Blue }
                            Some(v) => {
                                match v {
                                    Red => {
                                        g := fn() Color { return Red }
                                        return g()
                                    }
                                    Blue => { return Color.Blue }
                                }
                            }
                        }
                    }
                    x = Some(Color.Red)
                    return f()
                }
            "#,
        ),
        (
            "UndefRedGuard",
            r#"
                package main
                type Color enum { Red; Blue }
                fn IsBlue(c Color) bool {
                    match c {
                        Blue => { return true }
                        Red => { return false }
                    }
                }
                fn Bad() int {
                    x := None
                    f := fn() int {
                        match x {
                            None => { return 0 }
                            Some(v) => {
                                match v {
                                    Red if IsBlue(Red) => { return 1 }
                                    _ => { return 2 }
                                }
                            }
                        }
                    }
                    x = Some(Color.Red)
                    return f()
                }
            "#,
        ),
    ] {
        let out = mink_driver::check_source(&format!("{name}.mink"), src);
        assert!(out.has_errors(), "{name} must fail with E0205");
        assert!(out.mir.is_none(), "{name} must not lower to MIR");
        assert!(
            out.render_diagnostics_plain().contains("E0205"),
            "{name} expected E0205, got:\n{}",
            out.render_diagnostics_plain()
        );
    }

    // 6. Early-checked ambiguous arm (`Red => { return Red }` before `Other => { var c Color = Other }`):
    //    must fail cleanly (E0245) and NEVER silently compile `Red` as a wildcard binding!
    let early_ambig_src = r#"
        package main
        type Color enum { Red; Blue }
        fn Ambig() Color {
            x := None
            f := fn() Color {
                match x {
                    None => { return Color.Blue }
                    Some(v) => {
                        match v {
                            Red => { return Red }
                            Other => {
                                var c Color = Other
                                return c
                            }
                        }
                    }
                }
            }
            return f()
        }
    "#;
    let out_ambig = mink_driver::check_source("early_ambig.mink", early_ambig_src);
    assert!(
        out_ambig.has_errors(),
        "ambiguous early-checked variant-vs-binding arm must be rejected"
    );
    assert!(out_ambig.mir.is_none());
    assert!(
        out_ambig.render_diagnostics_plain().contains("E0245"),
        "expected E0245, got:\n{}",
        out_ambig.render_diagnostics_plain()
    );
}

#[test]
fn reg_m2b_fix13_deep_pattern_stack_safety() {
    // Build a 60-level nested unguarded `(0, ...) | (1, ...)` tuple+OR pattern
    // and compile + JIT-execute it directly on Rust's default 2 MiB debug test thread stack,
    // plus verify an 80-level nested tuple+OR pattern compiles cleanly on the default stack.
    for (depth, run_jit) in [(60usize, true), (80usize, false)] {
        let mut ty = String::from("int");
        let mut pat = String::from("0");
        let mut expr = String::from("0");
        for _ in 0..depth {
            ty = format!("(int, {ty})");
            pat = format!("(0, {pat}) | (1, _)");
            expr = format!("(0, {expr})");
        }

        let src = if run_jit {
            format!(
                r#"
                    package main
                    fn DeepMatch(x {ty}) int {{
                        match x {{
                            {pat} => {{ return 42 }}
                            _ => {{ return 0 }}
                        }}
                    }}
                    fn Run() int {{
                        v := {expr}
                        return DeepMatch(v)
                    }}
                "#
            )
        } else {
            format!(
                r#"
                    package main
                    fn DeepMatch(x {ty}) int {{
                        match x {{
                            {pat} => {{ return 42 }}
                            _ => {{ return 0 }}
                        }}
                    }}
                "#
            )
        };

        let mut out = mink_driver::check_source(&format!("deep_pattern_{depth}.mink"), &src);
        assert!(
            !out.has_errors(),
            "{depth}-level nested tuple+OR pattern must compile cleanly without stack overflow, got:\n{}",
            out.render_diagnostics_plain()
        );
        if run_jit {
            let prog = out.compile_jit().expect("JIT should succeed");
            assert_eq!(prog.call_i64("Run"), 42);
        }
    }
}

#[test]
fn reg_m2b_fix14_purge_rewritten_early_provisional_locals() {
    // 1. GhostUndef: undefined `Red` inside a nested deferred arm after outer `Red`
    //    is rewritten from provisional binding to `Color.Red` must emit E0205.
    let ghost_undef_src = r#"
        package main

        type Color enum { Red; Blue }

        fn GhostUndef() int {
            x := None
            y := None
            match x {
                None => { return 0 }
                Some(v) => {
                    match v {
                        Red => {
                            match y {
                                None => { return 1 }
                                Some(w) => {
                                    match w {
                                        Z => {
                                            var t int = Z
                                            _ = t
                                            _ = Red
                                            return 2
                                        }
                                    }
                                }
                            }
                        }
                        Other => {
                            var c Color = Other
                            _ = c
                            return 3
                        }
                    }
                }
            }
        }
    "#;
    let out = mink_driver::check_source("fix14_ghost_undef.mink", ghost_undef_src);
    assert!(out.has_errors(), "undefined Red must be rejected");
    assert!(out.mir.is_none());
    let plain = out.render_diagnostics_plain();
    assert!(plain.contains("E0205"), "expected E0205, got:\n{plain}");

    // 2. SingleArmBypass: `&Red`, `Red = ()`, `TakesUnit(Red)` must emit E0205.
    let single_arm_bypass_src = r#"
        package main

        type Color enum { Red; Blue }
        fn TakesUnit(u ()) int { return 42 }

        fn SingleArmBypass() int {
            x := None
            y := None
            match x {
                Some((Red, k)) => {
                    match y {
                        Some(w) => {
                            p := &Red
                            _ = p
                            Red = ()
                            return TakesUnit(Red) + w + k
                        }
                        None => {}
                    }
                    x = Some((Color.Red, 5))
                    y = Some(10)
                    return k
                }
                Some(_) => { return 1 }
                None => { return 0 }
            }
        }
    "#;
    let out = mink_driver::check_source("fix14_single_arm_bypass.mink", single_arm_bypass_src);
    assert!(out.has_errors(), "SingleArmBypass must be rejected");
    assert!(out.mir.is_none());
    let plain = out.render_diagnostics_plain();
    assert!(plain.contains("E0205"), "expected E0205, got:\n{plain}");

    // 3. LiveRuntimeExec: Assoc-delayed nested arm referencing dead provisional `Red` must emit E0205.
    let live_runtime_exec_src = r#"
        package main

        type Color enum { Red; Blue }
        type HasItem interface { type Item; fn Make(self) Self.Item }
        impl HasItem for int { type Item = Color; fn Make(self) Color { return Color.Red } }
        fn GetItem[T HasItem](t T) T.Item { return t.Make() }
        fn TakesUnit(u ()) int { return 42 }

        fn Run() int {
            x := None
            n := 10
            v := GetItem(n)
            match v {
                Red => { x = Some((Color.Red, 5)) }
                Blue => {}
            }
            match x {
                Some((Red, k)) => {
                    match v {
                        Red => {
                            p := &Red
                            _ = p
                            Red = ()
                            return TakesUnit(Red) + k
                        }
                        Blue => { return 0 }
                    }
                }
                Some(_) => { return 1 }
                None => { return 0 }
            }
        }
    "#;
    let out = mink_driver::check_source("fix14_live_runtime_exec.mink", live_runtime_exec_src);
    assert!(out.has_errors(), "LiveRuntimeExec must be rejected");
    assert!(out.mir.is_none());
    let plain = out.render_diagnostics_plain();
    assert!(plain.contains("E0205"), "expected E0205, got:\n{plain}");

    // 4. EvilGhostRuntime: nested closure inside nested deferred arm referencing dead `Red` must emit E0205.
    let evil_ghost_runtime_src = r#"
        package main

        type Color enum { Red; Blue }
        type Delay interface {
            type Out
            fn Go(self) Self.Out
        }
        impl Delay for int {
            type Out = int
            fn Go(self) int { return self + 1 }
        }
        fn DelayGo[T Delay](v T) T.Out { return v.Go() }

        fn EvilGhostRuntime() int {
            x := None
            y := None
            f := fn() int {
                match x {
                    None => { return -1 }
                    Some(v) => {
                        match v {
                            Red => {
                                match y {
                                    None => { return -2 }
                                    Some(w) => {
                                        match w {
                                            Z => {
                                                var t0 int = Z
                                                _ = t0
                                                cb := fn() int {
                                                    _ = Red
                                                    gc()
                                                    return 77
                                                }
                                                gc()
                                                return cb()
                                            }
                                        }
                                    }
                                }
                            }
                            Other => {
                                var t1 Color = Other
                                _ = t1
                                return 3
                            }
                        }
                    }
                }
            }
            match DelayGo(0) {
                step => {
                    _ = step
                    x = Some(Color.Red)
                    y = Some(1)
                }
            }
            return f()
        }
    "#;
    let out = mink_driver::check_source("fix14_evil_ghost_runtime.mink", evil_ghost_runtime_src);
    assert!(out.has_errors(), "EvilGhostRuntime must be rejected");
    assert!(out.mir.is_none());
    let plain = out.render_diagnostics_plain();
    assert!(plain.contains("E0205"), "expected E0205, got:\n{plain}");

    // 5. HijackNone + HijackOuterRed + GhostLeaksUnit + nested closure outer_frames purge:
    //    all must compile cleanly with zero shadowing and execute with exact runtime results.
    let clean_visibility_src = r#"
        package main

        type Color enum { Red; Blue }

        fn HijackNone() int {
            x := None
            y := None
            res := fn() Option[int] {
                match x {
                    Some(v) => {
                        match v {
                            (None, k) => {
                                match y {
                                    Some(w) => {
                                        _ = w + k
                                        return None
                                    }
                                    None => { return Some(0) }
                                }
                            }
                            (other, m) => {
                                var o Option[int] = other
                                var i int = m
                                y = Some(10)
                                _ = o
                                return Some(i)
                            }
                        }
                    }
                    None => { return Some(0) }
                }
            }
            x = Some((None, 7))
            y = Some(10)
            match res() {
                None => { return 100 }
                Some(n) => { return n }
            }
        }

        fn HijackOuterRed() int {
            Red := 99
            x := None
            y := None
            f := fn() int {
                match x {
                    Some((Red, k)) => {
                        match y {
                            Some(w) => { return Red + w + k }
                            None => { return 0 }
                        }
                    }
                    Some((other, m)) => {
                        var c Color = other
                        var i int = m
                        _ = c
                        return i
                    }
                    None => { return 0 }
                }
            }
            x = Some((Color.Red, 5))
            y = Some(10)
            return f()
        }

        fn GhostLeaksUnitAndClosure() int {
            Red := 42
            x := None
            y := None
            f := fn() int {
                match x {
                    None => { return 0 }
                    Some(v) => {
                        match v {
                            Red => {
                                c := fn() int {
                                    match y {
                                        None => { return 1 }
                                        Some(w) => {
                                            match w {
                                                Z => {
                                                    var t int = Z
                                                    return Red + t
                                                }
                                            }
                                        }
                                    }
                                }
                                return c()
                            }
                            Other => {
                                var c Color = Other
                                _ = c
                                return 3
                            }
                        }
                    }
                }
            }
            x = Some(Color.Red)
            y = Some(8)
            return f()
        }

        fn HijackNonePure() int {
            x := None
            y := None
            res := fn() Option[int] {
                match x {
                    Some(v) => {
                        match v {
                            (None, k) => {
                                match y {
                                    Some(w) => {
                                        _ = w + k
                                        return None
                                    }
                                    None => { return Some(0) }
                                }
                            }
                            (other, m) => {
                                var o Option[int] = other
                                var i int = m
                                y = Some(10)
                                _ = o
                                return Some(i)
                            }
                        }
                    }
                    None => { return None }
                }
            }
            match res() {
                None => { return 10 }
                Some(n) => { return n }
            }
        }

        fn HijackOuterRedPure() int {
            Red := 99
            x := None
            y := None
            match x {
                Some(v) => {
                    match v {
                        (Red, k) => {
                            match y {
                                Some(w) => { return Red + w + k }
                                None => { return 0 }
                            }
                        }
                        (other, m) => {
                            var c Color = other
                            var i int = m
                            y = Some(10)
                            _ = c
                            return i
                        }
                    }
                }
                None => { return 11 }
            }
        }

        fn GhostLeaksUnitAndClosurePure() int {
            Red := 42
            x := None
            y := None
            match x {
                None => { return 12 }
                Some(v) => {
                    match v {
                        Red => {
                            c := fn() int {
                                match y {
                                    None => { return 1 }
                                    Some(w) => {
                                        match w {
                                            Z => {
                                                var t int = Z
                                                return Red + t
                                            }
                                        }
                                    }
                                }
                            }
                            return c()
                        }
                        Other => {
                            var c Color = Other
                            _ = c
                            return 3
                        }
                    }
                }
            }
        }

        fn HijackNoneEarly() int {
            x := None
            y := None
            res := fn() Option[int] {
                match x {
                    Some(v) => {
                        match v {
                            (None, k) => {
                                match y {
                                    Some(w) => {
                                        _ = w + k
                                        return None
                                    }
                                    None => { return Some(0) }
                                }
                            }
                            (Other, M) => {
                                var o Option[int] = Other
                                var i int = M
                                y = Some(10)
                                _ = o
                                return Some(i)
                            }
                        }
                    }
                    None => { return None }
                }
            }
            match res() {
                None => { return 13 }
                Some(n) => { return n }
            }
        }

        fn HijackOuterRedEarly() int {
            Red := 99
            x := None
            y := None
            match x {
                Some(v) => {
                    match v {
                        (Red, k) => {
                            match y {
                                Some(w) => { return Red + w + k }
                                None => { return 0 }
                            }
                        }
                        (Other, M) => {
                            var c Color = Other
                            var i int = M
                            y = Some(10)
                            _ = c
                            return i
                        }
                    }
                }
                None => { return 14 }
            }
        }

        fn Run() int {
            return HijackNone() +
                HijackOuterRed() +
                GhostLeaksUnitAndClosure() +
                HijackNonePure() +
                HijackOuterRedPure() +
                GhostLeaksUnitAndClosurePure() +
                HijackNoneEarly() +
                HijackOuterRedEarly()
        }
    "#;
    let mut out = mink_driver::check_source("fix14_clean_visibility.mink", clean_visibility_src);
    assert!(
        !out.has_errors(),
        "purged early locals must not hijack None or outer Red, got:\n{}",
        out.render_diagnostics_plain()
    );
    let prog = out.compile_jit().expect("JIT should succeed");
    assert_eq!(
        prog.call_i64("Run"),
        100 + 114 + 50 + 10 + 11 + 12 + 13 + 14
    );
}

#[test]
fn reg_m2b_fix15_nested_assoc_over_int_var_fixpoint() {
    // 1. 2-level and 3-level nested Assoc-over-IntVar matches plus nested Assoc-over-IntVar
    //    inside a TypeVar b-fallback arm must all resolve variants cleanly and JIT-return exact values.
    let nested_assoc_src = r#"
        package main

        type Color enum { Red; Blue }

        type HasItem interface {
            type Item
            fn Make(self) Self.Item
        }

        impl HasItem for int {
            type Item = Color
            fn Make(self) Color {
                if self == 1 { return Color.Red }
                return Color.Blue
            }
        }

        fn GetItem[T HasItem](v T) T.Item { return v.Make() }

        fn NestedTwoLevel() int {
            x1 := GetItem(1)
            match x1 {
                Red => {
                    x2 := GetItem(2)
                    match x2 {
                        Red => { return 10 }
                        Blue => { return 20 }
                    }
                }
                Blue => { return 99 }
            }
        }

        fn NestedThreeLevel() int {
            x1 := GetItem(1)
            match x1 {
                Red => {
                    x2 := GetItem(1)
                    match x2 {
                        Red => {
                            x3 := GetItem(2)
                            match x3 {
                                Red => { return 1 }
                                Blue => { return 30 }
                            }
                        }
                        Blue => { return 2 }
                    }
                }
                Blue => { return 3 }
            }
        }

        fn InsideFallbackArm() int {
            opt := None
            f := fn() int {
                match opt {
                    Some(v) => {
                        var n int = v
                        x2 := GetItem(2)
                        match x2 {
                            Red => { return n + 1 }
                            Blue => { return n + 20 }
                        }
                    }
                    None => { return 0 }
                }
            }
            opt = Some(5)
            return f()
        }

        fn Run() int {
            return NestedTwoLevel() + NestedThreeLevel() + InsideFallbackArm()
        }
    "#;
    let mut out = mink_driver::check_source("fix15_nested_assoc.mink", nested_assoc_src);
    assert!(
        !out.has_errors(),
        "nested Assoc-over-IntVar matches must compile cleanly, got:\n{}",
        out.render_diagnostics_plain()
    );
    let prog = out.compile_jit().expect("JIT should succeed");
    assert_eq!(prog.call_i64("Run"), 20 + 30 + 25);

    // 2. Exhaustiveness must NOT be bypassed when omitting `Blue =>` in nested `match x2`.
    let non_exhaustive_src = r#"
        package main

        type Color enum { Red; Blue }

        type HasItem interface {
            type Item
            fn Make(self) Self.Item
        }

        impl HasItem for int {
            type Item = Color
            fn Make(self) Color {
                if self == 1 { return Color.Red }
                return Color.Blue
            }
        }

        fn GetItem[T HasItem](v T) T.Item { return v.Make() }

        fn MissingBlue() int {
            x1 := GetItem(1)
            match x1 {
                Red => {
                    x2 := GetItem(2)
                    match x2 {
                        Red => { return 10 }
                    }
                }
                Blue => { return 99 }
            }
        }
    "#;
    let out = mink_driver::check_source("fix15_non_exhaustive.mink", non_exhaustive_src);
    assert!(out.has_errors(), "omitting Blue must fail exhaustiveness");
    assert!(out.mir.is_none());
    let plain = out.render_diagnostics_plain();
    assert!(plain.contains("E0248"), "expected E0248, got:\n{plain}");
}

#[test]
fn reg_m2b_fix16_deferred_or_compound_and_shorthand_unification() {
    let src = r#"
        package main

        type Color enum { Red; Blue }
        type Wrap[T] struct { X T }

        // 2A pure: unconstrained x := None (exact verbatim repro)
        fn CompoundOrSameVariantPure() int {
            x := None
            match (x, Some(Color.Blue), x) {
                (a, _, Some(Red)) | (_, a, Some(Red)) => {
                    _ = a
                    return 1
                }
                _ => { return 2 }
            }
        }

        // 2B pure: unconstrained x := None with distinct variants Red / Blue
        fn CompoundOrDistinctVariantsPure() int {
            x := None
            match (x, Some(Color.Blue), x) {
                (a, _, Some(Red)) | (_, a, Some(Blue)) => {
                    _ = a
                    return 1
                }
                _ => { return 2 }
            }
        }

        // 2A runtime: hit branch with closure
        fn CompoundOrSameVariant(pick bool) int {
            x := None
            f := fn() int {
                match (x, Some(Color.Blue), x) {
                    (a, _, Some(Red)) | (_, a, Some(Red)) => {
                        _ = a
                        return 1
                    }
                    _ => { return 2 }
                }
            }
            if pick {
                x = Some(Color.Red)
            }
            return f()
        }

        // 2B runtime: hit branch with closure
        fn CompoundOrDistinctVariants(pick bool) int {
            x := None
            f := fn() int {
                match (x, Some(Color.Blue), x) {
                    (a, _, Some(Red)) | (_, a, Some(Blue)) => {
                        _ = a
                        return 1
                    }
                    _ => { return 2 }
                }
            }
            if pick {
                x = Some(Color.Blue)
            }
            return f()
        }

        // 2C: preceding `Some(Red)` deferred arm + compound OR unification without E0410
        fn PrecedingRedAndCompoundOr() int {
            Red := 42
            x := None
            y := None
            r := 0
            match x {
                Some(Red) => { r = Red }
                _ => { r = 1 }
            }
            match (x, Some(Color.Blue), y) {
                (a, _, Some(b)) | (_, a, Some(b)) => {
                    var n int = b
                    _ = a
                    return r + n
                }
                _ => {}
            }
            return r
        }

        // 2D(a): struct shorthand `Wrap{X}` where `X: ?T0` is `!deferred`
        fn ShorthandStructOr() int {
            w := None
            x := None
            match (w, Some(Wrap[Color]{X: Color.Blue}), x) {
                (Some(Wrap{X}), _, Some(Red)) | (_, Some(Wrap{X}), Some(Red)) => {
                    var c Color = X
                    _ = c
                    return 1
                }
                _ => {
                    x = Some(Color.Blue)
                    return 2
                }
            }
        }

        // 2D(a) delayed: exercises speculatively_unify_or across separate deferred arms
        fn ShorthandStructOrDelayed() int {
            w1 := None
            w2 := None
            x := None
            r := 0
            match (w1, w2, x) {
                (Some(Wrap{X}), _, Some(Red)) | (_, Some(Wrap{X}), Some(Red)) => {
                    _ = X
                    r = 1
                }
                _ => { r = 2 }
            }
            match w2 {
                Some(v) => {
                    var wv Wrap[Color] = v
                    _ = wv
                }
                None => {}
            }
            match x {
                Some(v) => {
                    var c Color = v
                    _ = c
                }
                None => {}
            }
            return r
        }

        // 2D(b): compound tuple `(?T0, int)` in deferred OR
        fn CompoundTupleOr() int {
            p := None
            x := None
            match (p, Some((Color.Blue, 1)), x) {
                (Some(pair), _, Some(Red)) | (_, Some(pair), Some(Red)) => {
                    _ = pair
                    return 1
                }
                _ => {
                    x = Some(Color.Blue)
                    return 2
                }
            }
        }

        // Reversed order where target_ty is Option[Color] and alt is Option[?T0]
        fn ReversedCompoundOr() int {
            x := None
            match (Some(Color.Blue), x, x) {
                (a, _, Some(Red)) | (_, a, Some(Red)) => {
                    _ = a
                    return 1
                }
                _ => { return 2 }
            }
        }

        // Delayed compound Option[?T0] vs Option[?T1] where ?T1 resolves in a later deferred arm
        // (exercises speculatively_unify_or progress detection on compound types!)
        fn DelayedSpeculativeCompoundOr() int {
            x := None
            y := None
            r := 0
            match (x, y, x) {
                (a, _, Some(Red)) | (_, a, Some(Blue)) => {
                    _ = a
                    r = 1
                }
                _ => { r = 2 }
            }
            match y {
                Some(v) => {
                    var c Color = v
                    _ = c
                }
                None => {}
            }
            return r
        }

        fn Run() int {
            return CompoundOrSameVariantPure() +
                CompoundOrDistinctVariantsPure() +
                CompoundOrSameVariant(false) +
                CompoundOrSameVariant(true) +
                CompoundOrDistinctVariants(false) +
                CompoundOrDistinctVariants(true) +
                PrecedingRedAndCompoundOr() +
                ShorthandStructOr() +
                ShorthandStructOrDelayed() +
                CompoundTupleOr() +
                ReversedCompoundOr() +
                DelayedSpeculativeCompoundOr()
        }
    "#;
    let mut out = mink_driver::check_source("fix16_compound_shorthand_or.mink", src);
    assert!(
        !out.has_errors(),
        "deferred OR compound/shorthand bindings must unify cleanly, got:\n{}",
        out.render_diagnostics_plain()
    );
    let prog = out.compile_jit().expect("JIT should succeed");
    assert_eq!(
        prog.call_i64("Run"),
        2 + 2 + 2 + 1 + 2 + 1 + 1 + 2 + 2 + 2 + 2 + 2
    );
}

#[test]
fn reg_m2b_fix17_mixed_num_assoc_and_type_var_wait_for_defaulting() {
    let src = r#"
        package main

        type Color enum { Red; Blue }
        type HasItem interface { type Item; fn Make(self) Self.Item }
        impl HasItem for int {
            type Item = Color
            fn Make(self) Color {
                if self == 1 { return Color.Red }
                return Color.Blue
            }
        }
        fn GetItem[T HasItem](t T) T.Item { return t.Make() }

        fn MixedNumAssocOr(hit bool) int {
            n := 10
            v := GetItem(n)
            x := None
            f := fn() int {
                match (v, x) {
                    (Red, Some(k)) | (Blue, Some(k)) => {
                        var i int = k
                        return i
                    }
                    _ => { return 42 }
                }
            }
            if hit {
                x = Some(7)
            }
            return f()
        }

        fn MixedNumAssocShadow(hit bool) int {
            Red := 99
            n := 10
            if hit {
                n = 1
            }
            v := GetItem(n)
            x := None
            f := fn() int {
                match (v, x) {
                    (Red, Some(k)) => {
                        var i int = k
                        return Red + i
                    }
                    (Blue, _) => { return 2 }
                    _ => { return 42 }
                }
            }
            if hit {
                x = Some(7)
            }
            return f()
        }

        fn MixedNumAssocOrPure() int {
            n := 10
            v := GetItem(n)
            x := None
            match (v, x) {
                (Red, Some(k)) | (Blue, Some(k)) => {
                    var i int = k
                    return i
                }
                _ => { return 42 }
            }
        }

        fn MixedNumAssocShadowPure() int {
            Red := 99
            n := 10
            v := GetItem(n)
            x := None
            match (v, x) {
                (Red, Some(k)) => {
                    var i int = k
                    return Red + i
                }
                (Blue, _) => { return 2 }
                _ => { return 42 }
            }
        }

        fn Run() int {
            return MixedNumAssocOrPure() +
                MixedNumAssocShadowPure() +
                MixedNumAssocOr(false) +
                MixedNumAssocOr(true) +
                MixedNumAssocShadow(false) +
                MixedNumAssocShadow(true)
        }
    "#;
    let mut out = mink_driver::check_source("fix17_mixed_num_assoc.mink", src);
    assert!(
        !out.has_errors(),
        "mixed Assoc(IntVar) + TypeVar arms must wait for numeric defaulting, got:\n{}",
        out.render_diagnostics_plain()
    );
    let prog = out.compile_jit().expect("JIT should succeed");
    assert_eq!(prog.call_i64("Run"), 42 + 2 + 42 + 7 + 2 + 106);
}

#[test]
fn reg_m2b_fix18_bfallback_deprioritize_dup_and_upper_idents() {
    let src = r#"
        package main

        type Color enum { Red; Blue }

        // 1. Uppercase conjunctive duplicate `(Red, Red)` before `(Other1, Other2)` on `(Color, Color)`
        fn EarlyConjunctiveBothVariant(hit bool) int {
            x := None
            f := fn() int {
                match x {
                    None => { return 0 }
                    Some(v) => {
                        match v {
                            (Red, Red) => { return 10 }
                            (Other1, Other2) => {
                                var c1 Color = Other1
                                var c2 Color = Other2
                                _ = c1
                                _ = c2
                                return 2
                            }
                        }
                    }
                }
            }
            if hit {
                x = Some((Color.Red, Color.Red))
            }
            return f()
        }

        // 2. Uppercase conjunctive duplicate `(Red, Red)` on `(Color, int)` (variant + binding)
        fn EarlyConjunctiveVariantAndBinding(hit bool) int {
            x := None
            f := fn() int {
                match x {
                    None => { return 0 }
                    Some(v) => {
                        match v {
                            (Red, Red) => { return Red }
                            (Other1, Other2) => {
                                var c1 Color = Other1
                                var n int = Other2
                                _ = c1
                                return n
                            }
                        }
                    }
                }
            }
            if hit {
                x = Some((Color.Red, 33))
            }
            return f()
        }

        // 3. Lowercase `(Red, Red, a)` before `(c, n, k)`
        fn LowercaseEarlyDup(hit bool) int {
            x := None
            f := fn() int {
                match x {
                    None => { return 42 }
                    Some(v) => {
                        match v {
                            (Red, Red, a) => { return Red + a }
                            (c, n, k) => {
                                var t1 Color = c
                                var t2 int = n
                                _ = t1
                                _ = t2
                                return k
                            }
                        }
                    }
                }
            }
            if hit {
                x = Some((Color.Red, 7, 15))
            }
            return f()
        }

        // Pure unconstrained versions (x := None never assigned externally, so b-fallback MUST rank arms!)
        fn EarlyConjunctiveBothVariantPure() int {
            x := None
            match x {
                None => { return 1 }
                Some(v) => {
                    match v {
                        (Red, Red) => { return 10 }
                        (Other1, Other2) => {
                            var c1 Color = Other1
                            var c2 Color = Other2
                            _ = c1
                            _ = c2
                            return 2
                        }
                    }
                }
            }
        }

        fn EarlyConjunctiveVariantAndBindingPure() int {
            x := None
            match x {
                None => { return 2 }
                Some(v) => {
                    match v {
                        (Red, Red) => { return Red }
                        (Other1, Other2) => {
                            var c1 Color = Other1
                            var n int = Other2
                            _ = c1
                            return n
                        }
                    }
                }
            }
        }

        fn LowercaseEarlyDupPure() int {
            x := None
            match x {
                None => { return 3 }
                Some(v) => {
                    match v {
                        (Red, Red, a) => { return Red + a }
                        (c, n, k) => {
                            var t1 Color = c
                            var t2 int = n
                            _ = t1
                            _ = t2
                            return k
                        }
                    }
                }
            }
        }

        fn Run() int {
            return EarlyConjunctiveBothVariantPure() +
                EarlyConjunctiveVariantAndBindingPure() +
                LowercaseEarlyDupPure() +
                EarlyConjunctiveBothVariant(true) +
                EarlyConjunctiveVariantAndBinding(true) +
                LowercaseEarlyDup(false) +
                LowercaseEarlyDup(true)
        }
    "#;
    let mut out = mink_driver::check_source("fix18_bfallback_priority.mink", src);
    assert!(
        !out.has_errors(),
        "b-fallback must deprioritize duplicate/uppercase unresolved idents without E0408, got:\n{}",
        out.render_diagnostics_plain()
    );
    let prog = out.compile_jit().expect("JIT should succeed");
    assert_eq!(prog.call_i64("Run"), 1 + 2 + 3 + 10 + 33 + 42 + 22);
}

#[test]
fn reg_m2b_fix19_exhaust_entry_epoch_and_root_retry() {
    // Build acyclic depth-256 chain C0..C255 -> A -> Never and verify:
    //  - 3A: RootBad { First EBad; Second EBad } (EBad = V1(C254) | V2(A)) vs RootGood
    //  - 3B: RootP { First P; Second P } (P = { Long C254; Unrelated W })
    //  - 3C: Root-level E255Bad (V1(C255) | V2(A)) vs E255Good
    let mut src = String::from(
        r#"
        package main
        type Never enum {}
        type A struct { N Never }
        type C0 struct { Inner A }
    "#,
    );
    for i in 1..=255 {
        src.push_str(&format!("type C{i} struct {{ Inner C{} }}\n", i - 1));
    }
    src.push_str(
        r#"
        type EBad enum { V1(C254); V2(A) }
        type EGood enum { V2(A); V1(C254) }
        type RootBad struct { First EBad; Second EBad }
        type RootGood struct { First EGood; Second EGood }

        type W enum { V1(A); V2(int) }
        type P struct { Long C254; Unrelated W }
        type RootP struct { First P; Second P }

        type E255Bad enum { V1(C255); V2(A) }
        type E255Good enum { V2(A); V1(C255) }

        fn CheckBad(o Option[RootBad]) int { match o { None => { return 1 } } }
        fn CheckGood(o Option[RootGood]) int { match o { None => { return 2 } } }
        fn CheckP(o Option[RootP]) int { match o { None => { return 3 } } }
        fn Check255Bad(o Option[E255Bad]) int { match o { None => { return 4 } } }
        fn Check255Good(o Option[E255Good]) int { match o { None => { return 5 } } }

        fn Run() int {
            return CheckBad(None) + CheckGood(None) + CheckP(None) + Check255Bad(None) + Check255Good(None)
        }
    "#,
    );

    let mut out = mink_driver::check_source("fix19_epoch_self_poison.mink", &src);
    assert!(
        !out.has_errors(),
        "entry_epoch & root retry must prevent epoch self-poisoning, got:\n{}",
        out.render_diagnostics_plain()
    );
    let prog = out.compile_jit().expect("JIT should succeed");
    assert_eq!(prog.call_i64("Run"), 15);

    // Also verify bounded fast behavior on an over-depth 300-level acyclic DAG with no Never
    // (must conservatively reject with E0248, quickly and without spinning).
    let mut dag_src = String::from("package main\ntype S0 struct { X int }\n");
    for i in 1..=300 {
        dag_src.push_str(&format!(
            "type S{i} struct {{ A S{}; B S{} }}\n",
            i - 1,
            i - 1
        ));
    }
    dag_src.push_str("fn CheckDag(o Option[S300]) int { match o { None => { return 1 } } }\n");
    let dag_out = mink_driver::check_source("fix19_s300_dag.mink", &dag_src);
    assert!(dag_out.has_errors());
    assert!(dag_out.render_diagnostics_plain().contains("E0248"));
}

#[test]
fn reg_m2b_fix20_step_b_respects_early_prov() {
    let src = r#"
        package main

        type Color enum { Red; Blue }
        type HasItem interface { type Item; fn Make(self) Self.Item }
        impl HasItem for int {
            type Item = Color
            fn Make(self) Color {
                if self == 1 { return Color.Red }
                return Color.Blue
            }
        }
        fn GetItem[T HasItem](t T) T.Item { return t.Make() }

        // 1A: HijackNoneEarlyStepB (pure unconstrained)
        fn HijackNoneEarlyStepB() int {
            x := None
            y := None
            match x {
                None => { return 42 }
                Some(v) => {
                    match v {
                        (None, k) => {
                            var r Option[int] = Some(1)
                            match y {
                                Some(w) => {
                                    _ = w + k
                                    r = None
                                }
                                None => {}
                            }
                            y = Some(10)
                            match r {
                                None => { return 42 }
                                Some(n) => { return n }
                            }
                        }
                        (Other, M) => {
                            var o Option[string] = Other
                            var i int = M
                            _ = o
                            return i
                        }
                    }
                }
            }
        }

        // 1A runtime-hit variant: execute the nested Some(w) arm via a closure so
        // `r = None` runs at runtime and proves prelude `None` was not hijacked.
        fn HijackNoneEarlyStepBRuntime() int {
            x := None
            y := None
            f := fn() int {
                match x {
                    None => { return 0 }
                    Some(v) => {
                        match v {
                            (None, k) => {
                                var r Option[int] = Some(1)
                                match y {
                                    Some(w) => {
                                        _ = w + k
                                        r = None
                                    }
                                    None => {}
                                }
                                y = Some(10)
                                match r {
                                    None => { return 42 }
                                    Some(n) => { return n }
                                }
                            }
                            (Other, M) => {
                                var o Option[string] = Other
                                var i int = M
                                _ = o
                                return i
                            }
                        }
                    }
                }
            }
            x = Some((None, 5))
            y = Some(10)
            return f()
        }

        // 1B: HijackOuterRedEarlyStepB (pure unconstrained)
        fn HijackOuterRedEarlyStepB() int {
            Red := 27
            x := None
            y := None
            match x {
                None => { return 42 }
                Some(v) => {
                    match v {
                        (Red, k) => {
                            r := 0
                            match y {
                                Some(w) => { r = Red + w + k }
                                None => { r = 0 }
                            }
                            y = Some(10)
                            return r
                        }
                        (Other, M) => {
                            var c Color = Other
                            var i int = M
                            _ = c
                            return i
                        }
                    }
                }
            }
        }

        // 1B pure unconstrained + closure variant: nested Some(w) captures outer `Red := 27`
        // inside a closure under pure deferred Step (b) scheduling.
        fn HijackOuterRedClosureEarlyStepB() int {
            Red := 27
            x := None
            y := None
            match x {
                None => { return 42 }
                Some(v) => {
                    match v {
                        (Red, k) => {
                            r := 0
                            match y {
                                Some(w) => {
                                    g := fn() int { return Red + w + k }
                                    r = g()
                                }
                                None => { r = 0 }
                            }
                            y = Some(10)
                            return r
                        }
                        (Other, M) => {
                            var c Color = Other
                            var i int = M
                            _ = c
                            return i
                        }
                    }
                }
            }
        }

        // 1B runtime-hit + closure variant: nested Some(w) captures outer `Red := 27`
        // inside a closure and returns `27 + 10 + 5 = 42`.
        fn HijackOuterRedClosureStepB() int {
            Red := 27
            x := None
            y := None
            f := fn() int {
                match x {
                    None => { return 0 }
                    Some(v) => {
                        match v {
                            (Red, k) => {
                                r := 0
                                match y {
                                    Some(w) => {
                                        g := fn() int { return Red + w + k }
                                        r = g()
                                    }
                                    None => { r = 0 }
                                }
                                y = Some(10)
                                return r
                            }
                            (Other, M) => {
                                var c Color = Other
                                var i int = M
                                _ = c
                                return i
                            }
                        }
                    }
                }
            }
            x = Some((Color.Red, 5))
            y = Some(10)
            return f()
        }

        // OR-sibling constraining arm variant: `arm_has_early_prov` ranked ahead of `has_or`
        // lets sibling OR-arm `(Other, 1) | (Other, 2)` constrain `?T0 = Color` before the
        // ready nested `Some(w)` arm runs.
        fn HijackOuterRedOrSiblingStepB() int {
            Red := 27
            x := None
            y := None
            match x {
                None => { return 42 }
                Some(v) => {
                    match v {
                        (Red, k) => {
                            r := 0
                            match y {
                                Some(w) => { r = Red + w + k }
                                None => { r = 0 }
                            }
                            y = Some(10)
                            return r
                        }
                        (Other, 1) | (Other, 2) => {
                            var c Color = Other
                            _ = c
                            return 1
                        }
                        _ => { return 0 }
                    }
                }
            }
        }

        // Numeric-Assoc waiting sibling arm variant: sibling arm `(Other, Tag)` waits on
        // `IntVar` defaulting, so `any_waiting_on_num_assoc` yields instead of running the
        // ready nested `Some(w)` arm (`arm_has_early_prov == true`) prematurely.
        fn HijackOuterRedNumAssocSiblingStepB() int {
            Red := 27
            n := 1
            tag := GetItem(n)
            x := None
            y := None
            match x {
                None => { return 42 }
                Some(v) => {
                    match (v, tag) {
                        ((Red, k), _) => {
                            r := 0
                            match y {
                                Some(w) => { r = Red + w + k }
                                None => { r = 0 }
                            }
                            y = Some(10)
                            return r
                        }
                        ((Other, M), Tag) => {
                            var c Color = Other
                            var i int = M
                            _ = c
                            _ = Tag
                            return i
                        }
                    }
                }
            }
        }

        fn Run() int {
            return HijackNoneEarlyStepB() +
                HijackNoneEarlyStepBRuntime() +
                HijackOuterRedEarlyStepB() +
                HijackOuterRedClosureEarlyStepB() +
                HijackOuterRedClosureStepB() +
                HijackOuterRedOrSiblingStepB() +
                HijackOuterRedNumAssocSiblingStepB()
        }
    "#;

    let mut out = mink_driver::check_source("fix20_step_b_early_prov.mink", src);
    assert!(
        !out.has_errors(),
        "Step (b) & b-fallback must honor arm_has_early_prov, got:\n{}",
        out.render_diagnostics_plain()
    );
    assert!(out.emit_clif_text().is_some(), "CLIF emission must succeed");
    assert!(
        out.compile_to_object().is_some(),
        "AOT object compilation must succeed"
    );
    let prog = out.compile_jit().expect("JIT should succeed");
    assert_eq!(prog.call_i64("Run"), 42 * 7);

    // Undefined `Red` variant: once `(Other, M)` constrains `Red` to `Color.Red` and purges
    // provisional `Red` from nested `Some(w)`, `_ = Red` must emit E0205 (not E0245) with mir == None.
    let undef_src = r#"
        package main

        type Color enum { Red; Blue }

        fn UndefRedEarlyStepB() int {
            x := None
            y := None
            match x {
                None => { return 42 }
                Some(v) => {
                    match v {
                        (Red, k) => {
                            match y {
                                Some(w) => {
                                    _ = w + k
                                    _ = Red
                                }
                                None => {}
                            }
                            y = Some(10)
                            return 1
                        }
                        (Other, M) => {
                            var c Color = Other
                            var i int = M
                            _ = c
                            return i
                        }
                    }
                }
            }
        }
    "#;
    let undef_out = mink_driver::check_source("fix20_undef_red_step_b.mink", undef_src);
    let rendered = undef_out.render_diagnostics_plain();
    assert!(
        undef_out.has_errors(),
        "undefined Red in nested Step (b) arm must error"
    );
    assert!(
        rendered.contains("E0205"),
        "expected E0205 for undefined Red, got:\n{rendered}"
    );
    assert!(
        !rendered.contains("E0245"),
        "must not hijack provisional Red into E0245, got:\n{rendered}"
    );
    assert!(
        undef_out.mir.is_none(),
        "errored program must not lower to MIR"
    );
}

#[test]
fn reg_m2b_fix21_bfallback_resolved_vs_unresolved_dup() {
    let src = r#"
        package main

        type Color enum { Red; Blue }
        type Wrap struct { Red int }
        type Dir enum { up; down }

        // 2A: `(Some(Red), Red)` before `(Some(Other), M)` (pure + runtime hit)
        fn MixTupleInt() int {
            x := None
            match (x, 42) {
                (Some(Red), Red) => { return Red }
                (Some(Other), M) => {
                    var t Color = Other
                    _ = t
                    return M
                }
                (None, n) => { return n }
            }
        }

        fn MixTupleIntHit() int {
            x := None
            f := fn() int {
                match (x, 42) {
                    (Some(Red), Red) => { return Red }
                    (Some(Other), M) => {
                        var t Color = Other
                        _ = t
                        return M
                    }
                    (None, n) => { return n }
                }
            }
            x = Some(Color.Red)
            return f()
        }

        // 2B order 1: `(Wrap{Red}, Some(Red))` before `(Wrap{Red: M}, Some(Other))`
        fn MixWrapShorthandFirst() int {
            x := None
            match (Wrap{Red: 42}, x) {
                (Wrap{Red}, Some(Red)) => { return Red }
                (Wrap{Red: M}, Some(Other)) => {
                    var t Color = Other
                    _ = t
                    return M
                }
                (Wrap{Red}, None) => { return Red }
            }
        }

        fn MixWrapShorthandFirstHit() int {
            x := None
            f := fn() int {
                match (Wrap{Red: 42}, x) {
                    (Wrap{Red}, Some(Red)) => { return Red }
                    (Wrap{Red: M}, Some(Other)) => {
                        var t Color = Other
                        _ = t
                        return M
                    }
                    (Wrap{Red}, None) => { return Red }
                }
            }
            x = Some(Color.Red)
            return f()
        }

        // 2B order 2: `(Some(Red), Wrap{Red})` before `(Some(Other), Wrap{Red: M})`
        fn MixWrapShorthandSecond() int {
            x := None
            match (x, Wrap{Red: 42}) {
                (Some(Red), Wrap{Red}) => { return Red }
                (Some(Other), Wrap{Red: M}) => {
                    var t Color = Other
                    _ = t
                    return M
                }
                (None, Wrap{Red}) => { return Red }
            }
        }

        fn MixWrapShorthandSecondHit() int {
            x := None
            f := fn() int {
                match (x, Wrap{Red: 42}) {
                    (Some(Red), Wrap{Red}) => { return Red }
                    (Some(Other), Wrap{Red: M}) => {
                        var t Color = Other
                        _ = t
                        return M
                    }
                    (None, Wrap{Red}) => { return Red }
                }
            }
            x = Some(Color.Red)
            return f()
        }

        // 2C: Lowercase enum `(Some(up), up)` before `(Some(d), n)`
        fn MixLowercaseEnum() int {
            x := None
            match (x, 42) {
                (Some(up), up) => { return up }
                (Some(d), n) => {
                    var t Dir = d
                    _ = t
                    return n
                }
                (None, n) => { return n }
            }
        }

        fn MixLowercaseEnumHit() int {
            x := None
            f := fn() int {
                match (x, 42) {
                    (Some(up), up) => { return up }
                    (Some(d), n) => {
                        var t Dir = d
                        _ = t
                        return n
                    }
                    (None, n) => { return n }
                }
            }
            x = Some(Dir.up)
            return f()
        }

        // Non-collision check: already-resolved variant `(Red, Some(Red))` where first `Red`
        // resolves to `Color.Red` must NOT be treated as a duplicate binding.
        fn ResolvedVariantNoFalseDup() int {
            c := Color.Red
            x := None
            match (c, x) {
                (Red, Some(Red)) => {
                    var n int = Red
                    return n
                }
                _ => { return 42 }
            }
        }

        fn Run() int {
            return MixTupleInt() +
                MixTupleIntHit() +
                MixWrapShorthandFirst() +
                MixWrapShorthandFirstHit() +
                MixWrapShorthandSecond() +
                MixWrapShorthandSecondHit() +
                MixLowercaseEnum() +
                MixLowercaseEnumHit() +
                ResolvedVariantNoFalseDup()
        }
    "#;

    let mut out = mink_driver::check_source("fix21_resolved_vs_unresolved_dup.mink", src);
    assert!(
        !out.has_errors(),
        "b-fallback must detect resolved-vs-unresolved duplicate bindings without E0408, got:\n{}",
        out.render_diagnostics_plain()
    );
    assert!(out.emit_clif_text().is_some(), "CLIF emission must succeed");
    assert!(
        out.compile_to_object().is_some(),
        "AOT object compilation must succeed"
    );
    let prog = out.compile_jit().expect("JIT should succeed");
    assert_eq!(prog.call_i64("Run"), 42 * 9);
}
