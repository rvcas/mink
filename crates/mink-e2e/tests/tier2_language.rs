//! Tier 2 E2E Language Boundary, Corner & Negative Diagnostics Suite
//! (F1–F7, F10–F16, F43 — 15 features × 5 tests = 75 tests).
//!
//! Every test is opaque-box, requirement-driven, and executes strictly in-process
//! via `mink-e2e` (zero binary/process spawning, zero third-party library tests,
//! zero `#[ignore]`). Negative tests verify clean `miette` rendering and compiler
//! phase isolation without ICEs.

use mink_e2e::{
    DiagSummary, ObjectKind, TempDir, assert_compile_err, assert_compile_ok, assert_diag_code,
    assert_packages_err, check_path, compile_aot_object_packages, indoc, inspect_object, run_i64,
    run_main, run_packages_i64, run_packages_main, run_path_i64, with_gc_tuning,
    write_temp_project,
};

/// Asserts a clean semantic/macro error (`E02xx`) with non-empty `miette` output
/// and zero lexer (`E00xx`) or parser (`E01xx`) errors.
fn assert_sema_err(source: &str) -> DiagSummary {
    let summary = assert_compile_err(source);
    assert!(
        !summary.plain.trim().is_empty(),
        "miette rendered empty diagnostic output"
    );
    assert!(
        !summary.has_code_prefix("E00") && !summary.has_code_prefix("E01"),
        "expected semantic error without lexer/parser errors, got codes {:?}:\n{}",
        summary.codes,
        summary.plain
    );
    assert!(
        summary.has_code_prefix("E02") || summary.has_code_prefix("E04"),
        "expected E02xx semantic diagnostic, got codes {:?}:\n{}",
        summary.codes,
        summary.plain
    );
    summary
}

/// Asserts a clean multi-package semantic/macro error (`E02xx`) with non-empty
/// `miette` output and zero lexer (`E00xx`) or parser (`E01xx`) errors.
fn assert_packages_sema_err(files: &[(&str, &str)]) -> DiagSummary {
    let summary = assert_packages_err(files);
    assert!(
        !summary.plain.trim().is_empty(),
        "miette rendered empty multi-package diagnostic output"
    );
    assert!(
        !summary.has_code_prefix("E00") && !summary.has_code_prefix("E01"),
        "expected semantic error without lexer/parser errors, got codes {:?}:\n{}",
        summary.codes,
        summary.plain
    );
    assert!(
        summary.has_code_prefix("E02") || summary.has_code_prefix("E04"),
        "expected E02xx semantic diagnostic, got codes {:?}:\n{}",
        summary.codes,
        summary.plain
    );
    summary
}

/// Asserts a clean lexer error (`E00xx`) with non-empty `miette` output.
fn assert_lexer_err(source: &str) -> DiagSummary {
    let summary = assert_compile_err(source);
    assert!(
        !summary.plain.trim().is_empty(),
        "miette rendered empty lexer diagnostic output"
    );
    assert!(
        summary.has_code_prefix("E00"),
        "expected E00xx lexer diagnostic, got codes {:?}:\n{}",
        summary.codes,
        summary.plain
    );
    summary
}

/// Asserts a clean parser-or-sema error (`E01xx` or `E02xx`, never `E00xx`) with
/// non-empty `miette` output. Call only after a valid-syntax `assert_compile_ok`
/// baseline guard for the feature under test.
fn assert_parser_or_sema_err(source: &str) -> DiagSummary {
    let summary = assert_compile_err(source);
    assert!(
        !summary.plain.trim().is_empty(),
        "miette rendered empty diagnostic output"
    );
    assert!(
        !summary.has_code_prefix("E00")
            && (summary.has_code_prefix("E01")
                || summary.has_code_prefix("E02")
                || summary.has_code_prefix("E04")),
        "expected parser (E01xx) or sema (E02xx) diagnostic, got codes {:?}:\n{}",
        summary.codes,
        summary.plain
    );
    summary
}

// ============================================================================
// F1: String `match` patterns (5 tests)
// ============================================================================

#[test]
fn tier2_f01_str_match_embedded_nul_and_prefix_collision() {
    let src = indoc! {r#"
        package main

        fn Classify(s string) int {
            match s {
                "" => { return 1 }
                "a" => { return 2 }
                "a\0b" => { return 3 }
                "a\0c" => { return 4 }
                "aa" => { return 5 }
                "aaa" => { return 6 }
                "ab" => { return 7 }
                _ => { return 99 }
            }
        }

        fn Run() int {
            if Classify("") != 1 { return 1 }
            if Classify("a") != 2 { return 2 }
            if Classify("a\0b") != 3 { return 3 }
            if Classify("a\0c") != 4 { return 4 }
            if Classify("a" + "\0" + "b") != 3 { return 5 }
            if Classify("a" + "\0" + "c") != 4 { return 6 }
            if Classify("a" + "\0") != 99 { return 7 }
            wrapped := "x" + "a\0b" + "y"
            sliced := wrapped[1:4]
            if len(sliced) != 3 || Classify(sliced) != 3 { return 8 }
            if Classify("aa") != 5 { return 9 }
            if Classify("aaa") != 6 { return 10 }
            if Classify("ab") != 7 { return 11 }
            if Classify("aaaa") != 99 { return 12 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier2_f01_str_match_multibyte_utf8_and_long_strings() {
    let src = indoc! {r#"
        package main

        fn MatchUtf8(s string) int {
            match s {
                "café" => { return 1 }
                "cafè" => { return 2 }
                "日本語" => { return 3 }
                "🚀🎉" => { return 4 }
                "0123456789012345678901234567890123456789012345678901234567890123456A" => { return 5 }
                "0123456789012345678901234567890123456789012345678901234567890123456B" => { return 6 }
                _ => { return 0 }
            }
        }

        fn Run() int {
            if MatchUtf8("caf" + "é") != 1 { return 1 }
            if MatchUtf8("caf" + "è") != 2 { return 2 }
            if MatchUtf8("日本" + "語") != 3 { return 3 }
            if MatchUtf8("🚀" + "🎉") != 4 { return 4 }
            if MatchUtf8("🚀") != 0 { return 5 }

            prefix := "0123456789012345678901234567890123456789012345678901234567890123456"
            if len(prefix) != 67 { return 6 }
            if MatchUtf8(prefix + "A") != 5 { return 7 }
            if MatchUtf8(prefix + "B") != 6 { return 8 }
            if MatchUtf8(prefix + "C") != 0 { return 9 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier2_f01_str_match_duplicate_arm_first_wins_and_fallthrough() {
    let src = indoc! {r#"
        package main

        fn FirstWins(s string) int {
            match s {
                "dup" => { return 10 }
                "dup" => { return 20 }
                _ => { return 30 }
            }
        }

        fn Accumulate(s string) int {
            acc := 1
            match s {
                "" => { acc += 10 }
                "hit" => { acc += 100 }
                _ => {}
            }
            acc += 5
            return acc
        }

        fn Run() int {
            if FirstWins("dup") != 10 { return 1 }
            if FirstWins("other") != 30 { return 2 }
            if Accumulate("") != 16 { return 3 }
            if Accumulate("hit") != 106 { return 4 }
            if Accumulate("miss") != 6 { return 5 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier2_f01_err_non_exhaustive_string_match_missing_wildcard() {
    let src = indoc! {r#"
        package main

        fn Bad(s string) int {
            match s {
                "a" => { return 1 }
                "b" => { return 2 }
            }
        }
    "#};
    let summary = assert_sema_err(src);
    assert!(
        summary.has_code("E0248"),
        "expected E0248 non-exhaustive match, got {:?}:\n{}",
        summary.codes,
        summary.plain
    );
    assert!(
        summary.contains("non-exhaustive"),
        "expected non-exhaustive diagnostic text:\n{}",
        summary.plain
    );
}

#[test]
fn tier2_f01_err_string_pattern_against_non_string_scrutinee() {
    let src = indoc! {r#"
        package main

        fn Bad(n int) int {
            match n {
                "hello" => { return 1 }
                _ => { return 0 }
            }
        }
    "#};
    let summary = assert_sema_err(src);
    assert!(
        summary.has_code("E0206"),
        "expected E0206 mismatched pattern type, got {:?}:\n{}",
        summary.codes,
        summary.plain
    );
}

// ============================================================================
// F2: Tuple & struct destructuring `match` patterns (5 tests)
// ============================================================================

#[test]
fn tier2_f02_empty_single_generic_struct_and_deep_tuples() {
    let src = indoc! {r#"
        package main

        type Marker struct {}

        type Wrap struct {
            V int
        }

        type Pair[A, B] struct {
            First A
            Second B
        }

        fn CheckMarker(m Marker) int {
            a := 0
            match m {
                Marker{} => { a = 1 }
            }
            b := 0
            match m {
                Marker{..} => { b = 2 }
            }
            return a + b
        }

        fn CheckWrap(w Wrap) int {
            match w {
                Wrap{V: 0} => { return 10 }
                Wrap{V} => {
                    match w {
                        Wrap{..} => { return V + 1 }
                    }
                }
            }
        }

        fn CheckPair(p Pair[int, bool]) int {
            match p {
                Pair{First: a, Second: true} => { return a * 2 }
                Pair{First: a, Second: false} => { return a }
            }
        }

        fn CheckQuad(q (int, int, int, int)) int {
            match q {
                (1, _, 3, d) => { return d + 100 }
                (a, b, c, d) => { return a + b + c + d }
            }
        }

        fn CheckDeep(v ((int, bool), (string, int))) int {
            match v {
                ((x, true), (s, y)) => { return x + len(s) + y }
                ((x, false), (_, y)) => { return x - y }
            }
        }

        fn Run() int {
            if CheckMarker(Marker{}) != 3 { return 1 }
            if CheckWrap(Wrap{V: 0}) != 10 { return 2 }
            if CheckWrap(Wrap{V: 6}) != 7 { return 3 }
            if CheckPair(Pair[int, bool]{First: 9, Second: true}) != 18 { return 4 }
            if CheckPair(Pair[int, bool]{First: 9, Second: false}) != 9 { return 5 }
            if CheckQuad((1, 50, 3, 7)) != 107 { return 6 }
            if CheckQuad((2, 3, 4, 5)) != 14 { return 7 }
            if CheckDeep(((10, true), ("mink", 5))) != 19 { return 8 }
            if CheckDeep(((10, false), ("ignored", 3))) != 7 { return 9 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier2_f02_heap_fields_gc_survival_and_partial_match_fallthrough() {
    let src = indoc! {r#"
        package main

        type Node struct {
            Val int
        }

        type Entry struct {
            Tag int
            Val int
            Name string
            Items []int
            Ptr *Node
        }

        fn MakeNode(v int) *Node {
            n := Node{Val: v}
            return &n
        }

        fn Churn() {
            for i := 0; i < 200; i += 1 {
                MakeNode(i)
                "tmp-" + "garbage"
            }
        }

        fn MatchTuplePartial(p (int, int)) int {
            match p {
                (1, 2) => { return 100 }
                (1, y) => { return 200 + y }
                (x, y) => { return x + y }
            }
        }

        fn MatchEntry(e Entry) int {
            match e {
                Entry{Tag: 1, Val: 2, Name: s, Items: xs, Ptr: p} => {
                    Churn()
                    gc()
                    return len(s) + len(xs) + p.Val
                }
                Entry{Tag: 1, Val: v, Name: s, Items: xs, Ptr: p} => {
                    Churn()
                    gc()
                    return v * 10 + len(s) + xs[0] + p.Val
                }
                Entry{Name: s, ..} => {
                    Churn()
                    gc()
                    return len(s)
                }
            }
        }

        fn Run() int {
            if MatchTuplePartial((1, 2)) != 100 { return 1 }
            if MatchTuplePartial((1, 99)) != 299 { return 2 }
            if MatchTuplePartial((4, 5)) != 9 { return 3 }

            e1 := Entry{
                Tag: 1,
                Val: 2,
                Name: "al" + "pha",
                Items: []int{10, 20, 30},
                Ptr: MakeNode(7),
            }
            e2 := Entry{
                Tag: 1,
                Val: 9,
                Name: "be" + "ta",
                Items: []int{11, 22},
                Ptr: MakeNode(5),
            }
            e3 := Entry{
                Tag: 3,
                Val: 0,
                Name: "gam" + "ma",
                Items: []int{},
                Ptr: MakeNode(1),
            }
            // e1: 5 + 3 + 7 = 15
            if MatchEntry(e1) != 15 { return 4 }
            // e2: 90 + 4 + 11 + 5 = 110
            if MatchEntry(e2) != 110 { return 5 }
            // e3: 5
            if MatchEntry(e3) != 5 { return 6 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier2_f02_err_tuple_pattern_arity_and_type_mismatch() {
    let wrong_arity = indoc! {r#"
        package main

        fn Bad(p (int, int)) int {
            match p {
                (a, b, c) => { return a + b + c }
            }
        }
    "#};
    assert_sema_err(wrong_arity);

    let non_tuple = indoc! {r#"
        package main

        fn Bad(n int) int {
            match n {
                (a, b) => { return a + b }
            }
        }
    "#};
    assert_sema_err(non_tuple);
}

#[test]
fn tier2_f02_err_struct_pattern_unknown_missing_and_duplicate_field() {
    let unknown_field = indoc! {r#"
        package main

        type Point struct {
            X int
            Y int
        }

        fn Bad(p Point) int {
            match p {
                Point{X: a, Z: b} => { return a + b }
            }
        }
    "#};
    assert_sema_err(unknown_field);

    let missing_field = indoc! {r#"
        package main

        type Point struct {
            X int
            Y int
        }

        fn Bad(p Point) int {
            match p {
                Point{X: a} => { return a }
            }
        }
    "#};
    assert_sema_err(missing_field);

    let duplicate_field = indoc! {r#"
        package main

        type Point struct {
            X int
            Y int
        }

        fn Bad(p Point) int {
            match p {
                Point{X: a, X: b, ..} => { return a + b }
            }
        }
    "#};
    assert_sema_err(duplicate_field);
}

#[test]
fn tier2_f02_err_cross_package_private_struct_field_in_pattern() {
    let vault = indoc! {r#"
        package vault

        type Secret struct {
            Pub int
            hidden int
        }

        fn Make() Secret {
            return Secret{Pub: 1, hidden: 2}
        }
    "#};

    let files_private_access = [
        ("vault/vault.mink", vault),
        (
            "main.mink",
            indoc! {r#"
                package main

                import "vault"

                fn Run() int {
                    s := vault.Make()
                    match s {
                        vault.Secret{Pub: a, hidden: b} => { return a + b }
                    }
                }
            "#},
        ),
    ];
    let summary_a = assert_packages_sema_err(&files_private_access);
    assert!(
        summary_a.has_code("E0261"),
        "expected E0261 private field error, got {:?}:\n{}",
        summary_a.codes,
        summary_a.plain
    );
    assert!(
        summary_a.contains("private"),
        "expected 'private' in diagnostic:\n{}",
        summary_a.plain
    );

    let files_missing_rest = [
        ("vault/vault.mink", vault),
        (
            "main.mink",
            indoc! {r#"
                package main

                import "vault"

                fn Run() int {
                    s := vault.Make()
                    match s {
                        vault.Secret{Pub: a} => { return a }
                    }
                }
            "#},
        ),
    ];
    assert_packages_sema_err(&files_missing_rest);
}

// ============================================================================
// F3: OR-patterns (`A | B`) (5 tests)
// ============================================================================

#[test]
fn tier2_f03_or_pattern_deep_nested_positions_heap_and_bool() {
    let src = indoc! {r#"
        package main

        type Msg enum {
            Text(string)
            Warn(string)
            Empty
        }

        fn NestedPair(p (int, int)) int {
            match p {
                ((1 | 2), (10 | 20)) => { return 1 }
                _ => { return 0 }
            }
        }

        fn ExtractMsg(m Msg) int {
            match m {
                Msg.Text(s) | Msg.Warn(s) => {
                    for i := 0; i < 150; i += 1 {
                        "churn-" + "str"
                    }
                    gc()
                    return len(s)
                }
                Msg.Empty => { return 0 }
            }
        }

        fn UnifiedCrossPos(pair (Result[int, string], Option[int])) int {
            match pair {
                (Ok(v), _) | (Err(_), Some(v)) => { return v }
                (Err(_), None) => { return -1 }
            }
        }

        fn FiveWay(n int) int {
            match n {
                1 | 2 | 3 | 4 | 5 => { return 10 }
                _ => { return 0 }
            }
        }

        fn ExhaustBool(b bool) int {
            match b {
                true | false => { return 7 }
            }
        }

        fn Run() int {
            if NestedPair((1, 20)) != 1 || NestedPair((2, 10)) != 1 || NestedPair((2, 30)) != 0 {
                return 1
            }
            if ExtractMsg(Msg.Text("hel" + "lo")) != 5 { return 2 }
            if ExtractMsg(Msg.Warn("wa" + "rn!")) != 5 { return 3 }
            if ExtractMsg(Msg.Empty) != 0 { return 4 }

            if UnifiedCrossPos((Ok(42), None)) != 42 { return 5 }
            if UnifiedCrossPos((Err("x"), Some(99))) != 99 { return 6 }
            if UnifiedCrossPos((Err("x"), None)) != -1 { return 7 }

            if FiveWay(1) != 10 || FiveWay(5) != 10 || FiveWay(6) != 0 { return 8 }
            if ExhaustBool(true) != 7 || ExhaustBool(false) != 7 { return 9 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier2_f03_or_pattern_priority_and_nested_cartesian_exhaustiveness() {
    let src = indoc! {r#"
        package main

        fn Priority(n int) int {
            match n {
                1 | 2 => { return 10 }
                2 => { return 20 }
                _ => { return 30 }
            }
        }

        fn ExhaustCartesian(pair (bool, Option[int])) int {
            match pair {
                (true | false, Some(_) | None) => { return 7 }
            }
        }

        fn NestedOpt(opt Option[int]) int {
            match opt {
                Some(1 | 2) | None => { return 100 }
                Some(x) => { return x }
            }
        }

        fn Run() int {
            if Priority(1) != 10 || Priority(2) != 10 || Priority(3) != 30 { return 1 }
            if ExhaustCartesian((true, Some(1))) != 7 { return 2 }
            if ExhaustCartesian((false, None)) != 7 { return 3 }
            if NestedOpt(Some(1)) != 100 || NestedOpt(Some(2)) != 100 || NestedOpt(None) != 100 {
                return 4
            }
            if NestedOpt(Some(55)) != 55 { return 5 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier2_f03_err_or_pattern_mismatched_binding_names() {
    let missing_right = indoc! {r#"
        package main

        type Event enum {
            Click(int)
            Quit
        }

        fn Bad(e Event) int {
            match e {
                Event.Click(x) | Event.Quit => { return x }
            }
        }
    "#};
    assert_sema_err(missing_right);

    let different_names = indoc! {r#"
        package main

        type Event enum {
            Click(int)
            Key(int)
        }

        fn Bad(e Event) int {
            match e {
                Event.Click(a) | Event.Key(b) => { return a }
            }
        }
    "#};
    assert_sema_err(different_names);
}

#[test]
fn tier2_f03_err_or_pattern_mismatched_binding_types() {
    let src = indoc! {r#"
        package main

        type Val enum {
            Num(int)
            Str(string)
        }

        fn Bad(v Val) int {
            match v {
                Val.Num(x) | Val.Str(x) => { return 1 }
            }
        }
    "#};
    assert_sema_err(src);
}

#[test]
fn tier2_f03_err_or_pattern_non_exhaustive_enum() {
    let src = indoc! {r#"
        package main

        type Dir enum {
            North
            South
            East
            West
        }

        fn Bad(d Dir) int {
            match d {
                Dir.North | Dir.South => { return 1 }
                Dir.East => { return 2 }
            }
        }
    "#};
    let summary = assert_sema_err(src);
    assert!(
        summary.has_code("E0248"),
        "expected E0248 non-exhaustive enum OR-pattern, got {:?}:\n{}",
        summary.codes,
        summary.plain
    );
    assert!(
        summary.contains("non-exhaustive"),
        "expected 'non-exhaustive' in diagnostic:\n{}",
        summary.plain
    );
}

// ============================================================================
// F4: Range patterns (`lo..hi`, `lo..=hi`) (5 tests)
// ============================================================================

#[test]
fn tier2_f04_i64_min_max_minimal_exclusive_and_singleton() {
    let src = indoc! {r#"
        package main

        const MinI64 int = -9223372036854775807 - 1
        const MaxI64 int = 9223372036854775807

        fn ClassifyExtremes(n int) int {
            match n {
                -9223372036854775808..=-9223372036854775807 => { return 1 }
                9223372036854775806..=9223372036854775807 => { return 2 }
                0..1 => { return 3 }
                _ => { return 9 }
            }
        }

        fn ClassifySingleton(n int) int {
            match n {
                -1..=-1 => { return 10 }
                0..=0 => { return 20 }
                _ => { return 30 }
            }
        }

        fn Run() int {
            if ClassifyExtremes(MinI64) != 1 { return 1 }
            if ClassifyExtremes(MinI64 + 1) != 1 { return 2 }
            if ClassifyExtremes(MinI64 + 2) != 9 { return 3 }
            if ClassifyExtremes(MaxI64) != 2 { return 4 }
            if ClassifyExtremes(MaxI64 - 1) != 2 { return 5 }
            if ClassifyExtremes(MaxI64 - 2) != 9 { return 6 }
            if ClassifyExtremes(0) != 3 { return 7 }
            if ClassifyExtremes(-1) != 9 { return 8 }
            if ClassifyExtremes(1) != 9 { return 9 }

            if ClassifySingleton(-2) != 30 { return 10 }
            if ClassifySingleton(-1) != 10 { return 11 }
            if ClassifySingleton(0) != 20 { return 12 }
            if ClassifySingleton(1) != 30 { return 13 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier2_f04_u64_sign_bit_boundary_and_unicode_plane_runes() {
    let src = indoc! {r#"
        package main

        fn ClassifyU64(v u64) int {
            match v {
                0..=0x7FFF_FFFF_FFFF_FFFE => { return 1 }
                0x7FFF_FFFF_FFFF_FFFF..=0x8000_0000_0000_0000 => { return 2 }
                0x8000_0000_0000_0001..=0xFFFF_FFFF_FFFF_FFFF => { return 3 }
                _ => { return 9 }
            }
        }

        fn ClassifyRune(r rune) int {
            match r {
                '\u{0000}'..='\u{007F}' => { return 1 }
                '\u{0370}'..='\u{03FF}' => { return 2 }
                '\u{1F600}'..='\u{1F64F}' => { return 3 }
                '\u{10FFFF}'..='\u{10FFFF}' => { return 4 }
                _ => { return 9 }
            }
        }

        fn Run() int {
            var z u64 = 0
            var below u64 = 0x7FFF_FFFF_FFFF_FFFE
            var loSign u64 = 0x7FFF_FFFF_FFFF_FFFF
            var hiSign u64 = 0x8000_0000_0000_0000
            var above u64 = 0x8000_0000_0000_0001
            var maxU u64 = 0xFFFF_FFFF_FFFF_FFFF
            if ClassifyU64(z) != 1 || ClassifyU64(below) != 1 { return 1 }
            if ClassifyU64(loSign) != 2 || ClassifyU64(hiSign) != 2 { return 2 }
            if ClassifyU64(above) != 3 || ClassifyU64(maxU) != 3 { return 3 }

            if ClassifyRune('\u{0000}') != 1 || ClassifyRune('\x7F') != 1 { return 4 }
            if ClassifyRune('α') != 2 { return 5 }
            if ClassifyRune('😀') != 3 || ClassifyRune('🙏') != 3 { return 6 }
            if ClassifyRune('\u{1F650}') != 9 { return 7 }
            if ClassifyRune('\u{10FFFF}') != 4 { return 8 }
            if ClassifyRune('\u{10FFFE}') != 9 { return 9 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier2_f04_overlapping_range_priority_and_nested_in_option() {
    let src = indoc! {r#"
        package main

        fn Overlap(n int) int {
            match n {
                0..=10 => { return 1 }
                5..=15 => { return 2 }
                10..20 => { return 3 }
                _ => { return 4 }
            }
        }

        fn OptRange(opt Option[int]) int {
            match opt {
                Some(0..10) => { return 10 }
                Some(10..=20) => { return 20 }
                Some(_) => { return 30 }
                None => { return 0 }
            }
        }

        fn Run() int {
            if Overlap(0) != 1 || Overlap(7) != 1 || Overlap(10) != 1 { return 1 }
            if Overlap(11) != 2 || Overlap(15) != 2 { return 2 }
            if Overlap(16) != 3 || Overlap(19) != 3 { return 3 }
            if Overlap(20) != 4 || Overlap(-1) != 4 { return 4 }

            if OptRange(Some(0)) != 10 || OptRange(Some(9)) != 10 { return 5 }
            if OptRange(Some(10)) != 20 || OptRange(Some(20)) != 20 { return 6 }
            if OptRange(Some(21)) != 30 || OptRange(Some(-5)) != 30 { return 7 }
            if OptRange(None) != 0 { return 8 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier2_f04_err_reversed_int_and_rune_range_bounds() {
    let reversed_excl = indoc! {r#"
        package main

        fn Bad(n int) int {
            match n {
                10..5 => { return 1 }
                _ => { return 0 }
            }
        }
    "#};
    assert_sema_err(reversed_excl);

    let reversed_incl = indoc! {r#"
        package main

        fn Bad(n int) int {
            match n {
                10..=5 => { return 1 }
                _ => { return 0 }
            }
        }
    "#};
    assert_sema_err(reversed_incl);

    let reversed_rune = indoc! {r#"
        package main

        fn Bad(r rune) int {
            match r {
                'z'..='a' => { return 1 }
                _ => { return 0 }
            }
        }
    "#};
    assert_sema_err(reversed_rune);
}

#[test]
fn tier2_f04_err_range_invalid_type_and_non_exhaustive() {
    let bad_type = indoc! {r#"
        package main

        fn Bad(b bool) int {
            match b {
                0..10 => { return 1 }
                _ => { return 0 }
            }
        }
    "#};
    assert_sema_err(bad_type);

    let non_exhaustive = indoc! {r#"
        package main

        fn Bad(n int) int {
            match n {
                0..=100 => { return 1 }
            }
        }
    "#};
    let summary = assert_sema_err(non_exhaustive);
    assert!(
        summary.has_code("E0248"),
        "expected E0248 non-exhaustive range match, got {:?}:\n{}",
        summary.codes,
        summary.plain
    );
    assert!(
        summary.contains("non-exhaustive"),
        "expected 'non-exhaustive' in diagnostic:\n{}",
        summary.plain
    );
}

// ============================================================================
// F5: `match` guards & matrix exhaustiveness (5 tests)
// ============================================================================

#[test]
fn tier2_f05_guard_fallthrough_binding_isolation_and_or_guard() {
    let src = indoc! {r#"
        package main

        type Event enum {
            A(int)
            B(int)
            Done
        }

        fn Probe(calls *int, ok bool) bool {
            *calls += 1
            return ok
        }

        fn EvalPair(p (Option[int], bool)) int {
            match p {
                _ if false => { return 999 }
                (Some(x), true) if x > 10 => { return x * 2 }
                (Some(x), true) if x > 0 => { return x + 1 }
                (Some(x), _) => { return x - 1 }
                (None, _) => { return 0 }
            }
        }

        fn EvalOrGuard(e Event, calls *int) int {
            match e {
                Event.A(v) | Event.B(v) if Probe(calls, v > 10) => { return v * 10 }
                Event.A(v) | Event.B(v) => { return v }
                Event.Done => { return -1 }
            }
        }

        fn Run() int {
            if EvalPair((Some(20), true)) != 40 { return 1 }
            if EvalPair((Some(5), true)) != 6 { return 2 }
            if EvalPair((Some(-3), true)) != -4 { return 3 }
            if EvalPair((Some(20), false)) != 19 { return 4 }
            if EvalPair((None, true)) != 0 { return 5 }

            calls := 0
            if EvalOrGuard(Event.A(12), &calls) != 120 || calls != 1 { return 6 }
            if EvalOrGuard(Event.B(5), &calls) != 5 || calls != 2 { return 7 }
            if EvalOrGuard(Event.B(15), &calls) != 150 || calls != 3 { return 8 }
            if EvalOrGuard(Event.Done, &calls) != -1 || calls != 3 { return 9 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier2_f05_matrix_exhaustiveness_nested_products_no_wildcard() {
    let src = indoc! {r#"
        package main

        fn MatrixBoolOpt(p (bool, Option[bool])) int {
            match p {
                (true, Some(true)) => { return 1 }
                (true, Some(false)) => { return 2 }
                (true, None) => { return 3 }
                (false, Some(_)) => { return 4 }
                (false, None) => { return 5 }
            }
        }

        fn MatrixResOpt(r Result[Option[bool], bool]) int {
            match r {
                Ok(Some(true)) => { return 10 }
                Ok(Some(false)) => { return 20 }
                Ok(None) => { return 30 }
                Err(true) => { return 40 }
                Err(false) => { return 50 }
            }
        }

        fn Run() int {
            if MatrixBoolOpt((true, Some(true))) != 1 { return 1 }
            if MatrixBoolOpt((true, Some(false))) != 2 { return 2 }
            if MatrixBoolOpt((true, None)) != 3 { return 3 }
            if MatrixBoolOpt((false, Some(true))) != 4 { return 4 }
            if MatrixBoolOpt((false, Some(false))) != 4 { return 5 }
            if MatrixBoolOpt((false, None)) != 5 { return 6 }

            if MatrixResOpt(Ok(Some(true))) != 10 { return 7 }
            if MatrixResOpt(Ok(Some(false))) != 20 { return 8 }
            if MatrixResOpt(Ok(None)) != 30 { return 9 }
            if MatrixResOpt(Err(true)) != 40 { return 10 }
            if MatrixResOpt(Err(false)) != 50 { return 11 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier2_f05_err_guarded_arms_never_establish_exhaustiveness() {
    let guarded_wildcard = indoc! {r#"
        package main

        fn Bad(n int) int {
            match n {
                x if x > 0 => { return 1 }
                _ if n <= 0 => { return 2 }
            }
        }
    "#};
    let s1 = assert_sema_err(guarded_wildcard);
    assert!(
        s1.has_code("E0248"),
        "expected E0248 for guarded wildcard, got {:?}:\n{}",
        s1.codes,
        s1.plain
    );

    let guarded_some = indoc! {r#"
        package main

        fn Bad(opt Option[int]) int {
            match opt {
                Some(v) if v > 0 => { return v }
                None => { return 0 }
            }
        }
    "#};
    let s2 = assert_sema_err(guarded_some);
    assert!(
        s2.has_code("E0248"),
        "expected E0248 for guarded Some, got {:?}:\n{}",
        s2.codes,
        s2.plain
    );
}

#[test]
fn tier2_f05_err_non_bool_guard_condition() {
    let src = indoc! {r#"
        package main

        fn Bad(n int) int {
            match n {
                x if x + 1 => { return 1 }
                _ => { return 0 }
            }
        }
    "#};
    let summary = assert_sema_err(src);
    assert!(
        summary.contains("bool"),
        "expected 'bool' in non-bool guard diagnostic:\n{}",
        summary.plain
    );
}

#[test]
fn tier2_f05_err_matrix_non_exhaustive_nested_hole() {
    let src = indoc! {r#"
        package main

        fn Bad(p (bool, Option[bool])) int {
            match p {
                (true, Some(true)) => { return 1 }
                (true, Some(false)) => { return 2 }
                (true, None) => { return 3 }
                (false, Some(true)) => { return 4 }
                (false, None) => { return 5 }
            }
        }
    "#};
    let summary = assert_sema_err(src);
    assert!(
        summary.has_code("E0248"),
        "expected E0248 for missing (false, Some(false)) matrix cell, got {:?}:\n{}",
        summary.codes,
        summary.plain
    );
    assert!(
        summary.contains("non-exhaustive"),
        "expected 'non-exhaustive' in diagnostic:\n{}",
        summary.plain
    );
}

// ============================================================================
// F6: Tuple destructuring & multi-assign (5 tests)
// ============================================================================

#[test]
fn tier2_f06_parallel_ptr_field_4cycle_slice_and_call_swap() {
    let src = indoc! {r#"
        package main

        type Pair struct {
            A int
            B int
        }

        fn DivMod(x int, y int) (int, int) {
            return (x / y, x % y)
        }

        fn Run() int {
            x := 11
            y := 22
            px := &x
            py := &y
            *px, *py = *py, *px
            if x != 22 || y != 11 { return 1 }

            p := Pair{A: 3, B: 8}
            p.A, p.B = p.B, p.A
            if p.A != 8 || p.B != 3 { return 2 }

            a, b, c, d := 1, 2, 3, 4
            a, b, c, d = b, c, d, a
            if a != 2 || b != 3 || c != 4 || d != 1 { return 3 }

            xs := []int{10, 20, 30}
            xs[0], xs[1], xs[2] = xs[1], xs[2], xs[0]
            if xs[0] != 20 || xs[1] != 30 || xs[2] != 10 { return 4 }

            a, b = a, b
            if a != 2 || b != 3 { return 5 }

            q, r := 5, 23
            q, r = DivMod(r, q)
            if q != 4 || r != 3 { return 6 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier2_f06_inner_block_shadowing_vs_same_block_partial_redeclare() {
    let src = indoc! {r#"
        package main

        fn Pair(v int) (int, int) {
            return (v, v + 1)
        }

        fn Run() int {
            x := 1
            px := &x
            x, y := 10, 20
            if x != 10 || y != 20 || *px != 10 { return 1 }

            innerSum := 0
            if true {
                x, y := 50, 60
                innerSum = x + y
            }
            if innerSum != 110 { return 2 }
            if x != 10 || y != 20 || *px != 10 { return 3 }

            _, a := Pair(7)
            _, b := Pair(9)
            if a != 8 || b != 10 { return 4 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier2_f06_tuple_destructure_heap_gc_and_single_rhs_eval() {
    let src = indoc! {r#"
        package main

        fn Make(calls *int) (string, []int, Option[string]) {
            *calls += 1
            s := "mi" + "nk"
            xs := []int{3, 6, 9}
            opt := Some("ok-" + "val")
            return (s, xs, opt)
        }

        fn Run() int {
            calls := 0
            s, nums, opt := Make(&calls)
            if calls != 1 { return 1 }

            for i := 0; i < 200; i += 1 {
                "garbage-" + "alloc"
                []int{i, i + 1}
            }
            gc()
            gc()

            if s != "mink" { return 2 }
            if len(nums) != 3 || nums[0] != 3 || nums[2] != 9 { return 3 }
            match opt {
                Some(v) => {
                    if v != "ok-val" { return 4 }
                }
                None => { return 5 }
            }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier2_f06_err_no_new_vars_single_blank_and_redeclare_type_mismatch() {
    // Sub-case A: intentional single-LHS `_ :=` (forbidden everywhere else in the suite).
    let single_blank = indoc! {r#"
        package main

        fn Bad() {
            _ := 42
        }
    "#};
    assert_sema_err(single_blank);

    let all_existing = indoc! {r#"
        package main

        fn Bad() int {
            a, b := 1, 2
            a, b := 3, 4
            return a + b
        }
    "#};
    assert_sema_err(all_existing);

    let existing_plus_blank = indoc! {r#"
        package main

        fn Bad() int {
            a := 1
            a, _ := 2, 3
            return a
        }
    "#};
    assert_sema_err(existing_plus_blank);

    let redeclare_type_mismatch = indoc! {r#"
        package main

        fn Bad() int {
            x := 1
            x, y := "wrong", 2
            return x + y
        }
    "#};
    assert_sema_err(redeclare_type_mismatch);
}

#[test]
fn tier2_f06_err_arity_non_tuple_and_multi_assign_type_mismatch() {
    let tuple_arity = indoc! {r#"
        package main

        fn Pair() (int, int) {
            return (1, 2)
        }

        fn Bad() int {
            a, b, c := Pair()
            return a + b + c
        }
    "#};
    assert_sema_err(tuple_arity);

    let parallel_arity = indoc! {r#"
        package main

        fn Bad() int {
            a, b := 1, 2, 3
            return a + b
        }
    "#};
    assert_sema_err(parallel_arity);

    let non_tuple_rhs = indoc! {r#"
        package main

        fn Bad() int {
            a, b := 42
            return a + b
        }
    "#};
    assert_sema_err(non_tuple_rhs);

    let multi_assign_type = indoc! {r#"
        package main

        fn Bad() int {
            a, b := 1, 2
            a, b = "str", 3
            return a + b
        }
    "#};
    assert_sema_err(multi_assign_type);
}

// ============================================================================
// F7: Go-style variadic functions (5 tests)
// ============================================================================

#[test]
fn tier2_f07_variadic_zero_empty_subslice_many_args_and_callee_append() {
    let src = indoc! {r#"
        package main

        fn SumWithBonus(xs ...int) int {
            xs = append(xs, 100)
            total := 0
            for _, v := range xs {
                total += v
            }
            return total
        }

        fn WeightedSum(xs ...int) int {
            total := 0
            for i, v := range xs {
                total += (i + 1) * v
            }
            return total
        }

        fn Run() int {
            if SumWithBonus() != 100 { return 1 }
            empty := []int{}
            if SumWithBonus(empty...) != 100 { return 2 }

            xs := []int{10, 20, 30, 40}
            if SumWithBonus(xs[2:2]...) != 100 { return 3 }
            if SumWithBonus(xs[1:2]...) != 120 { return 4 }

            // 12 args: sum_{i=1..12} i*i = 12*13*25/6 = 650
            w := WeightedSum(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12)
            if w != 650 { return 5 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier2_f07_variadic_heap_gc_nested_and_recursive_spread() {
    let src = indoc! {r#"
        package main

        fn JoinParts(parts ...string) string {
            for i := 0; i < 150; i += 1 {
                "gc-" + "churn"
            }
            gc()
            out := ""
            for i, p := range parts {
                if i > 0 {
                    out += "-"
                }
                out += p
            }
            return out
        }

        fn Sum(xs ...int) int {
            total := 0
            for _, v := range xs {
                total += v
            }
            return total
        }

        fn RecSum(vals ...int) int {
            if len(vals) == 0 {
                return 0
            }
            return vals[0] + RecSum(vals[1:len(vals)]...)
        }

        fn Run() int {
            joined := JoinParts("a" + "1", "b" + "2", "c" + "3")
            if joined != "a1-b2-c3" { return 1 }
            if JoinParts() != "" { return 2 }
            if Sum(Sum(1, 2), Sum(), Sum(3, 4, 5)) != 15 { return 3 }
            if RecSum(10, 20, 30, 40) != 100 { return 4 }
            if RecSum() != 0 { return 5 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier2_f07_variadic_interface_dynamic_method_and_generic_spread() {
    let src = indoc! {r#"
        package main

        type Acc interface {
            fn AddAll(*self, xs ...int) int
        }

        type Buf struct {
            Total int
        }

        impl Acc for Buf {
            fn AddAll(*self, xs ...int) int {
                for _, v := range xs {
                    self.Total += v
                }
                return self.Total
            }
        }

        fn FirstOr[T](fallback T, items ...T) T {
            if len(items) == 0 {
                return fallback
            }
            return items[0]
        }

        fn Run() int {
            b := Buf{Total: 1}
            if b.AddAll() != 1 { return 1 }
            if b.AddAll(2, 3) != 6 { return 2 }

            var a Acc = &b
            if a.AddAll() != 6 { return 3 }
            if a.AddAll(4, 5) != 15 { return 4 }
            more := []int{10, 20}
            if a.AddAll(more...) != 45 { return 5 }
            if b.Total != 45 { return 6 }

            empty := []int{}
            if FirstOr[int](99, empty...) != 99 { return 7 }
            if FirstOr(99, more...) != 10 { return 8 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier2_f07_err_non_final_or_duplicate_variadic_param() {
    assert_compile_ok(indoc! {r#"
        package main

        fn Ok(xs ...int) int {
            return len(xs)
        }
    "#});

    let non_final = indoc! {r#"
        package main

        fn Bad(xs ...int, tail int) int {
            return tail
        }
    "#};
    assert_parser_or_sema_err(non_final);

    let duplicate = indoc! {r#"
        package main

        fn Bad2(a ...int, b ...int) int {
            return 0
        }
    "#};
    assert_parser_or_sema_err(duplicate);
}

#[test]
fn tier2_f07_err_spread_type_non_slice_non_variadic_and_arity() {
    let wrong_elem = indoc! {r#"
        package main

        fn Sum(xs ...int) int { return len(xs) }

        fn Bad() int {
            strs := []string{"a"}
            return Sum(strs...)
        }
    "#};
    assert_sema_err(wrong_elem);

    let non_slice = indoc! {r#"
        package main

        fn Sum(xs ...int) int { return len(xs) }

        fn Bad() int {
            return Sum(42...)
        }
    "#};
    assert_sema_err(non_slice);

    let non_variadic = indoc! {r#"
        package main

        fn Fixed(a int) int { return a }

        fn Bad() int {
            xs := []int{1}
            return Fixed(xs...)
        }
    "#};
    assert_sema_err(non_variadic);

    let mix_before_spread = indoc! {r#"
        package main

        fn Sum(xs ...int) int { return len(xs) }

        fn Bad() int {
            xs := []int{2, 3}
            return Sum(1, xs...)
        }
    "#};
    assert_sema_err(mix_before_spread);

    let missing_fixed = indoc! {r#"
        package main

        fn Weighted(a int, b int, xs ...int) int { return a + b + len(xs) }

        fn Bad() int {
            return Weighted(1)
        }
    "#};
    assert_sema_err(missing_fixed);
}

// ============================================================================
// F10: `rune` / char literals & escapes (5 tests)
// ============================================================================

#[test]
fn tier2_f10_unicode_scalar_boundaries_and_string_utf8_escapes() {
    let src = indoc! {r#"
        package main

        fn Run() int {
            if int('\u{0}') != 0 { return 1 }
            if int('\x00') != 0 { return 2 }
            if int('\x7F') != 0x7F { return 3 }
            if int('\u0080') != 0x80 { return 4 }
            if int('\u07FF') != 0x7FF { return 5 }
            if int('\u0800') != 0x800 { return 6 }
            if int('\uD7FF') != 0xD7FF { return 7 }
            if int('\uE000') != 0xE000 { return 8 }
            if int('\uFFFF') != 0xFFFF { return 9 }
            if int('\u{10000}') != 0x10000 { return 10 }
            if int('\u{10FFFF}') != 0x10FFFF { return 11 }

            // 1 + 1 + 2 + 3 + 3 + 4 = 14 UTF-8 bytes
            s := "\u{0}\x7F\u0080\uD7FF\uE000\u{10FFFF}"
            if len(s) != 14 { return 12 }
            if s[0] != 0x00 || s[1] != 0x7F { return 13 }
            if s[2] != 0xC2 || s[3] != 0x80 { return 14 }
            if s[10] != 0xF4 || s[11] != 0x8F || s[12] != 0xBF || s[13] != 0xBF { return 15 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier2_f10_rune_i32_alias_map_key_and_arithmetic() {
    let src = indoc! {r#"
        package main

        fn NextCode(x i32) rune {
            return x + 1
        }

        fn SumI32(xs []i32) int {
            acc := 0
            for _, v := range xs {
                acc += int(v)
            }
            return acc
        }

        fn Run() int {
            var r rune = 'a'
            if NextCode(r) != 'b' { return 1 }

            rs := []rune{'A', 'B', 'C'}
            if SumI32(rs) != 65 + 66 + 67 { return 2 }

            upper := 'm' - 'a' + 'A'
            if upper != 'M' { return 3 }

            if !('a' < 'é' && 'é' < '中' && '中' < '😀') { return 4 }

            counts := map[rune]int{
                'a': 1,
                'é': 2,
                '中': 3,
                '😀': 4,
            }
            total := 0
            for _, k := range []rune{'a', 'é', '中', '😀'} {
                match counts[k] {
                    Some(v) => { total += v }
                    None => { return 5 }
                }
            }
            if total != 10 { return 6 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier2_f10_err_empty_multi_char_and_unterminated_rune() {
    assert_compile_ok(indoc! {r#"
        package main

        fn Ok() rune {
            return 'a'
        }
    "#});

    let empty = indoc! {r#"
        package main

        fn Bad() rune {
            return ''
        }
    "#};
    assert_lexer_err(empty);

    let multi = indoc! {r#"
        package main

        fn Bad() rune {
            return 'ab'
        }
    "#};
    assert_lexer_err(multi);

    let unterminated = "package main\nfn Bad() rune {\n    return 'a\n}\n";
    assert_lexer_err(unterminated);
}

#[test]
fn tier2_f10_err_surrogate_and_out_of_range_unicode_escapes() {
    assert_compile_ok(indoc! {r#"
        package main

        fn Ok() int {
            r := '\u0041'
            s := "\x41\u0041\u{1F600}"
            return int(r) + len(s)
        }
    "#});

    let surr_u4 = indoc! {r#"
        package main

        fn Bad() rune {
            return '\uD800'
        }
    "#};
    assert_lexer_err(surr_u4);

    let surr_brace = indoc! {r#"
        package main

        fn Bad() rune {
            return '\u{DFFF}'
        }
    "#};
    assert_lexer_err(surr_brace);

    let oob_rune = indoc! {r#"
        package main

        fn Bad() rune {
            return '\u{110000}'
        }
    "#};
    assert_lexer_err(oob_rune);

    let oob_str = indoc! {r#"
        package main

        fn Bad() string {
            return "\u{110000}"
        }
    "#};
    assert_lexer_err(oob_str);

    let empty_braces = indoc! {r#"
        package main

        fn Bad() string {
            return "\u{}"
        }
    "#};
    assert_lexer_err(empty_braces);
}

#[test]
fn tier2_f10_err_malformed_hex_and_unknown_escapes() {
    assert_compile_ok(indoc! {r#"
        package main

        fn Ok() int {
            r := '\x41'
            s := "\x41\u0041\u{1F600}"
            return int(r) + len(s)
        }
    "#});

    let unknown_rune_esc = indoc! {r#"
        package main

        fn Bad() rune {
            return '\q'
        }
    "#};
    assert_lexer_err(unknown_rune_esc);

    let bad_hex_rune = indoc! {r#"
        package main

        fn Bad() rune {
            return '\xZZ'
        }
    "#};
    assert_lexer_err(bad_hex_rune);

    let truncated_u = indoc! {r#"
        package main

        fn Bad() string {
            return "\u00"
        }
    "#};
    assert_lexer_err(truncated_u);

    let unknown_str_esc = indoc! {r#"
        package main

        fn Bad() string {
            return "\q"
        }
    "#};
    assert_diag_code(unknown_str_esc, "E0005");
}

// ============================================================================
// F11: Raw strings (`` `...` ``) (5 tests)
// ============================================================================

#[test]
fn tier2_f11_raw_string_backslashes_and_invalid_escape_lookalikes() {
    let src = indoc! {r#"
        package main

        fn Run() int {
            one := `\`
            if len(one) != 1 || one[0] != 92 { return 1 }

            two := `\\`
            if len(two) != 2 || two != "\\\\" { return 2 }

            trailing := `abc\`
            if len(trailing) != 4 || trailing[3] != 92 { return 3 }

            lookalike := `\u{110000}\xZZ\q\0\"\'`
            expected := "\\u{110000}\\xZZ\\q\\0\\\"\\'"
            if lookalike != expected { return 4 }
            if len(lookalike) != len(expected) { return 5 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier2_f11_raw_string_asi_multiline_and_exact_indentation() {
    // Explicit Rust string (not `indoc!`) to preserve exact indentation and blank lines.
    let src = concat!(
        "package main\n",
        "\n",
        "fn MakeRaw() string {\n",
        "    return `  a\n",
        "\tb\n",
        "\n",
        " c`\n",
        "}\n",
        "\n",
        "fn Run() int {\n",
        "    s := MakeRaw()\n",
        "    expected := \"  a\\n\\tb\\n\\n c\"\n",
        "    if s != expected { return 1 }\n",
        "    if len(s) != 10 { return 2 }\n",
        "    a := `first`\n",
        "    b := `second`\n",
        "    if a + b != \"firstsecond\" { return 3 }\n",
        "    return 0\n",
        "}\n",
    );
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier2_f11_raw_string_comment_tokens_delimiters_and_slices() {
    let src = indoc! {r#"
        package main

        type Doc struct {
            Body string
        }

        fn Run() int {
            lineCom := `// not a comment`
            blockCom := `/* also not a comment */`
            unclosedCom := `/* unclosed block comment token`
            delims := `fn { [ ( ) ] } café 🚀`
            parts := []string{lineCom, blockCom, unclosedCom, delims}
            d := Doc{Body: parts[2]}
            if len(parts) != 4 { return 1 }
            if parts[0][0] != 47 || parts[0][1] != 47 { return 2 }
            if parts[1] != "/* also not a comment */" { return 3 }
            if d.Body != "/* unclosed block comment token" { return 4 }
            if parts[3] != "fn { [ ( ) ] } café 🚀" { return 5 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier2_f11_err_unterminated_raw_string_single_multiline_and_eof() {
    assert_compile_ok("package main\nfn Ok() string { return `ok` }\n");

    let single_line = "package main\nfn Bad() string { return `hello }\n";
    assert_lexer_err(single_line);

    let multi_line = "package main\nfn Bad() string {\n    s := `line1\nfn fake() {}\n";
    assert_lexer_err(multi_line);

    let lone_eof = "package main\nfn Bad() { s := `";
    assert_lexer_err(lone_eof);
}

#[test]
fn tier2_f11_err_raw_string_type_mismatch_and_invalid_op() {
    let type_mismatch = indoc! {r#"
        package main

        fn Bad() int {
            var n int = `123`
            return n
        }
    "#};
    let s1 = assert_sema_err(type_mismatch);
    assert!(
        s1.has_code("E0206"),
        "expected E0206 assigning raw string to int, got {:?}:\n{}",
        s1.codes,
        s1.plain
    );

    let bad_op = indoc! {r#"
        package main

        fn Bad() string {
            return `abc` - `a`
        }
    "#};
    let s2 = assert_sema_err(bad_op);
    assert!(
        s2.has_code("E0213"),
        "expected E0213 subtracting raw strings, got {:?}:\n{}",
        s2.codes,
        s2.plain
    );
}

// ============================================================================
// F12: UTF-8 `for range` over `string` & byte/rune casts (5 tests)
// ============================================================================

#[test]
fn tier2_f12_invalid_utf8_overlong_surrogate_truncated_width1() {
    let src = indoc! {r#"
        package main

        fn CheckDecode(raw []byte, wantOffs []int, wantRunes []int) int {
            s := string(raw)
            offs := []int{}
            rs := []rune{}
            for i, r := range s {
                offs = append(offs, i)
                rs = append(rs, r)
            }
            if len(offs) != len(wantOffs) || len(rs) != len(wantRunes) { return 1 }
            for k := 0; k < len(wantOffs); k += 1 {
                if offs[k] != wantOffs[k] || int(rs[k]) != wantRunes[k] { return 2 }
            }
            casted := []rune(s)
            if len(casted) != len(wantRunes) { return 3 }
            for k := 0; k < len(wantRunes); k += 1 {
                if int(casted[k]) != wantRunes[k] { return 4 }
            }
            return 0
        }

        fn Run() int {
            // 1. Lone continuation byte
            if CheckDecode([]byte{0x80, 65}, []int{0, 1}, []int{0xFFFD, 65}) != 0 { return 1 }
            // 2. Overlong 2-byte '/'
            if CheckDecode([]byte{0xC0, 0xAF, 66}, []int{0, 1, 2}, []int{0xFFFD, 0xFFFD, 66}) != 0 { return 2 }
            // 3. Truncated 3-byte at EOF
            if CheckDecode([]byte{0xE4, 0xB8}, []int{0, 1}, []int{0xFFFD, 0xFFFD}) != 0 { return 3 }
            // 4. Truncated 4-byte at EOF
            if CheckDecode([]byte{0xF0, 0x9F, 0x98}, []int{0, 1, 2}, []int{0xFFFD, 0xFFFD, 0xFFFD}) != 0 { return 4 }
            // 5. Encoded UTF-16 surrogate U+D800
            if CheckDecode([]byte{0xED, 0xA0, 0x80}, []int{0, 1, 2}, []int{0xFFFD, 0xFFFD, 0xFFFD}) != 0 { return 5 }
            // 6. Code point > U+10FFFF
            if CheckDecode([]byte{0xF4, 0x90, 0x80, 0x80}, []int{0, 1, 2, 3}, []int{0xFFFD, 0xFFFD, 0xFFFD, 0xFFFD}) != 0 {
                return 6
            }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier2_f12_invalid_rune_to_string_replacement_and_embedded_nul() {
    let src = indoc! {r#"
        package main

        fn IsReplacement(s string) bool {
            return len(s) == 3 && s[0] == 0xEF && s[1] == 0xBF && s[2] == 0xBD
        }

        fn Run() int {
            if !IsReplacement(string(rune(-1))) { return 1 }
            if !IsReplacement(string(rune(0xD800))) { return 2 }
            if !IsReplacement(string(rune(0x110000))) { return 3 }

            mixed := string([]rune{'A', rune(-5), rune(0xD800), 'Z'})
            // 1 + 3 + 3 + 1 = 8 bytes
            if len(mixed) != 8 || mixed[0] != 65 || mixed[7] != 90 { return 4 }
            if mixed[1] != 0xEF || mixed[2] != 0xBF || mixed[3] != 0xBD { return 5 }
            if mixed[4] != 0xEF || mixed[5] != 0xBF || mixed[6] != 0xBD { return 6 }

            nulStr := "a\0bé\0"
            offs := []int{}
            rs := []rune{}
            for i, r := range nulStr {
                offs = append(offs, i)
                rs = append(rs, r)
            }
            if len(rs) != 5 { return 7 }
            if offs[0] != 0 || offs[1] != 1 || offs[2] != 2 || offs[3] != 3 || offs[4] != 5 {
                return 8
            }
            if rs[0] != 'a' || int(rs[1]) != 0 || rs[2] != 'b' || int(rs[3]) != 0xE9 || int(rs[4]) != 0 {
                return 9
            }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier2_f12_for_range_sliced_substr_break_continue_and_copy_isolation() {
    let src = indoc! {r#"
        package main

        fn Run() int {
            full := "xxAé中😀yy"
            sub := full[2:12]
            offs := []int{}
            rs := []rune{}
            for i, r := range sub {
                offs = append(offs, i)
                rs = append(rs, r)
            }
            if len(offs) != 4 { return 1 }
            if offs[0] != 0 || offs[1] != 1 || offs[2] != 3 || offs[3] != 6 { return 2 }
            if rs[0] != 'A' || int(rs[1]) != 0xE9 || int(rs[2]) != 0x4E2D || int(rs[3]) != 0x1F600 {
                return 3
            }

            kept := []rune{}
            for _, r := range sub {
                if r == 'é' {
                    continue
                }
                if r == '😀' {
                    break
                }
                kept = append(kept, r)
            }
            if len(kept) != 2 || kept[0] != 'A' || kept[1] != '中' { return 4 }

            copyRunes := []rune(sub)
            copyRunes[1] = 'X'
            rebuilt := string(copyRunes)
            if sub != "Aé中😀" { return 5 }
            if rebuilt != "AX中😀" { return 6 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier2_f12_err_invalid_string_byte_rune_conversions() {
    let cases = [
        indoc! {r#"
            package main

            fn Bad() string {
                return string(true)
            }
        "#},
        indoc! {r#"
            package main

            fn Bad() []byte {
                return []byte(42)
            }
        "#},
        indoc! {r#"
            package main

            fn Bad() []rune {
                return []rune(true)
            }
        "#},
        indoc! {r#"
            package main

            fn Bad() string {
                return string([]int{1, 2})
            }
        "#},
    ];
    for src in cases {
        let summary = assert_sema_err(src);
        assert!(
            !summary.has_code("E0205") && !summary.has_code("E0202"),
            "conversion must be recognized by sema and rejected as invalid conversion (not E0205/E0202), got {:?}:\n{}",
            summary.codes,
            summary.plain
        );
    }
}

#[test]
fn tier2_f12_err_for_range_string_yields_rune_not_u8_and_non_iterable() {
    let rune_not_u8 = indoc! {r#"
        package main

        fn Bad() int {
            for _, r := range "abc" {
                var b u8 = r
                if b == 0 { return 1 }
            }
            return 0
        }
    "#};
    let s1 = assert_sema_err(rune_not_u8);
    assert!(
        s1.has_code("E0206"),
        "expected E0206 assigning string-range rune (i32) to u8, got {:?}:\n{}",
        s1.codes,
        s1.plain
    );

    let non_iterable = indoc! {r#"
        package main

        fn Bad() {
            for _, _ := range 123 {}
        }
    "#};
    let s2 = assert_sema_err(non_iterable);
    assert!(
        s2.has_code("E0264"),
        "expected E0264 cannot range over int, got {:?}:\n{}",
        s2.codes,
        s2.plain
    );
}

// ============================================================================
// F13: Hex/binary/octal/underscore numeric literals (5 tests)
// ============================================================================

#[test]
fn tier2_f13_extreme_64bit_boundaries_and_uppercase_prefixes() {
    let src = indoc! {r#"
        package main

        const MinI64 int = -9_223_372_036_854_775_807 - 1

        fn Run() int {
            var uDec u64 = 18_446_744_073_709_551_615
            var uHex u64 = 0xFFFF_FFFF_FFFF_FFFF
            var uBin u64 = 0b1111_1111_1111_1111_1111_1111_1111_1111_1111_1111_1111_1111_1111_1111_1111_1111
            var uOct u64 = 0o1_777_777_777_777_777_777_777
            if uDec != uHex || uHex != uBin || uBin != uOct { return 1 }

            var iMax int = 0x7FFF_FFFF_FFFF_FFFF
            if iMax != 9_223_372_036_854_775_807 { return 2 }

            var iMin int = -9_223_372_036_854_775_808
            if iMin != MinI64 { return 3 }

            if 0X1_A != 26 { return 4 }
            if 0B10_10 != 10 { return 5 }
            if 0O7_7 != 63 { return 6 }

            var f1 f64 = 1_000.25_0
            var f2 f64 = 1_0e+0_2
            if f1 * 4.0 != 4001.0 { return 7 }
            if f2 != 1000.0 { return 8 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier2_f13_radix_const_folding_and_narrow_int_types() {
    let src = indoc! {r#"
        package main

        const MixedMask = (0xFF_00 | 0b0000_1111) ^ 0o0_007

        fn Run() int {
            // (0xFF00 | 0x000F) ^ 0x0007 = 0xFF0F ^ 0x0007 = 0xFF08 = 65288
            if MixedMask != 0xFF08 { return 1 }

            var maxU8 u8 = 0b1111_1111
            var maxU16 u16 = 0xFFFF
            var maxU32 u32 = 0xFFFF_FFFF
            if int(maxU8) != 255 { return 2 }
            if int(maxU16) != 65535 { return 3 }
            if int(maxU32) != 4294967295 { return 4 }

            if 0x10 != 16 || 0b10 != 2 || 0o10 != 8 || 10 != 10 { return 5 }
            var unit f64 = 0.000_125 * 8_000.0
            if unit != 1.0 { return 6 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier2_f13_err_invalid_underscore_placement() {
    let bad_literals = [
        "1__0", "100_", "0xFF_", "0x_", "1_.5", "1.5_", "1.0__5", "1e5_",
    ];
    for lit in bad_literals {
        let src = format!("package main\nfn Bad() {{ x := {lit}; x }}\n");
        assert_lexer_err(&src);
    }
}

#[test]
fn tier2_f13_err_invalid_radix_digits_and_empty_prefixes() {
    let bad_literals = ["0x", "0b", "0o", "0b102", "0o78", "0x1G"];
    for lit in bad_literals {
        let src = format!("package main\nfn Bad() int {{ return {lit} }}\n");
        let summary = assert_lexer_err(&src);
        assert!(
            summary.has_code("E0003"),
            "expected E0003 for `{lit}`, got {:?}:\n{}",
            summary.codes,
            summary.plain
        );
    }
}

#[test]
fn tier2_f13_err_integer_literal_64bit_overflow() {
    let overflow_literals = [
        "18446744073709551616",
        "0x1_0000_0000_0000_0000",
        "0b1_0000_0000_0000_0000_0000_0000_0000_0000_0000_0000_0000_0000_0000_0000_0000_0000",
    ];
    for lit in overflow_literals {
        let src = format!("package main\nfn Bad() u64 {{ return {lit} }}\n");
        let summary = assert_lexer_err(&src);
        assert!(
            summary.has_code("E0003"),
            "expected E0003 overflow for `{lit}`, got {:?}:\n{}",
            summary.codes,
            summary.plain
        );
    }
}

// ============================================================================
// F14: Labeled `break` / `continue` (5 tests)
// ============================================================================

#[test]
fn tier2_f14_labeled_break_infinite_outer_and_nested_match_reachability() {
    let src = indoc! {r#"
        package main

        fn BreakInfinite() int {
            outer: for {
                for j := 0; j < 3; j += 1 {
                    if j == 2 {
                        break outer
                    }
                }
            }
            return 77
        }

        fn BreakNestedMatch() int {
            state := 0
            outer2: for {
                match state {
                    1 => {
                        for k := 0; k < 2; k += 1 {
                            break outer2
                        }
                    }
                    _ => {
                        state = 1
                    }
                }
            }
            return 99
        }

        fn Run() int {
            if BreakInfinite() != 77 { return 1 }
            if BreakNestedMatch() != 99 { return 2 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier2_f14_labeled_break_continue_inside_match_select_and_str_range() {
    let src = indoc! {r#"
        package main

        fn SelectLoop() int {
            ch := make(chan int, 2)
            ch <- 10
            ch <- 20
            sum := 0
            outer: for step := 0; step < 5; step += 1 {
                for inner := 0; inner < 2; inner += 1 {
                    select {
                        v := <-ch => {
                            match v {
                                Some(n) => {
                                    sum += n
                                    continue outer
                                }
                                None => { break outer }
                            }
                        }
                        default => {
                            sum += 1
                            break outer
                        }
                    }
                }
            }
            return sum
        }

        fn StrRangeContinue() int {
            kept := 0
            outer: for _, r := range "aé中b" {
                for k := 0; k < 2; k += 1 {
                    if r == 'é' || r == '中' {
                        continue outer
                    }
                }
                kept += 1
            }
            return kept
        }

        fn Run() int {
            // step 0 -> recv 10, continue outer; step 1 -> recv 20, continue outer; step 2 -> default +1, break outer => 31
            if SelectLoop() != 31 { return 1 }
            // keeps 'a' and 'b' => 2
            if StrRangeContinue() != 2 { return 2 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier2_f14_labeled_self_loop_and_defer_not_premature() {
    let src = indoc! {r#"
        package main

        fn SelfAndDefer(observed *int) int {
            sum := 0
            defer fn() {
                *observed = sum
            }()
            selfLoop: for i := 0; i < 5; i += 1 {
                if i == 2 {
                    continue selfLoop
                }
                if i == 4 {
                    break selfLoop
                }
                sum += i
            }
            // i = 0, 1, 3 => sum = 4; defer must not have run yet.
            if *observed != -1 {
                return -100
            }
            sum += 10
            return sum
        }

        fn Run() int {
            observed := -1
            res := SelfAndDefer(&observed)
            if res != 14 { return 1 }
            if observed != 14 { return 2 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier2_f14_err_unknown_and_non_enclosing_sibling_label() {
    let unknown_break = indoc! {r#"
        package main

        fn Bad() {
            for i := 0; i < 2; i += 1 {
                break unknown
            }
        }
    "#};
    assert_sema_err(unknown_break);

    let unknown_continue = indoc! {r#"
        package main

        fn Bad() {
            for i := 0; i < 2; i += 1 {
                continue unknown
            }
        }
    "#};
    assert_sema_err(unknown_continue);

    let sibling_label = indoc! {r#"
        package main

        fn Bad() {
            first: for i := 0; i < 2; i += 1 {
                break first
            }
            for j := 0; j < 2; j += 1 {
                break first
            }
        }
    "#};
    assert_sema_err(sibling_label);
}

#[test]
fn tier2_f14_err_outside_loop_closure_boundary_and_contains_break_return() {
    let outside_break = indoc! {r#"
        package main

        fn Bad() {
            break
        }
    "#};
    let s1 = assert_sema_err(outside_break);
    assert!(
        s1.has_code("E0211"),
        "expected E0211 break outside loop, got {:?}:\n{}",
        s1.codes,
        s1.plain
    );

    let outside_continue = indoc! {r#"
        package main

        fn Bad() {
            continue
        }
    "#};
    let s2 = assert_sema_err(outside_continue);
    assert!(
        s2.has_code("E0211"),
        "expected E0211 continue outside loop, got {:?}:\n{}",
        s2.codes,
        s2.plain
    );

    let closure_boundary = indoc! {r#"
        package main

        fn Bad() {
            outer: for i := 0; i < 2; i += 1 {
                f := fn() {
                    break outer
                }
                f()
            }
        }
    "#};
    assert_sema_err(closure_boundary);

    let missing_return = indoc! {r#"
        package main

        fn MissingReturn() int {
            outer: for {
                for j := 0; j < 2; j += 1 {
                    if j == 1 {
                        break outer
                    }
                }
            }
        }
    "#};
    let s4 = assert_sema_err(missing_return);
    assert!(
        s4.has_code("E0210"),
        "expected E0210 missing return after labeled break out of infinite loop, got {:?}:\n{}",
        s4.codes,
        s4.plain
    );
}

// ============================================================================
// F16: Package-level mutable `var` globals + GC roots (5 tests)
// ============================================================================

#[test]
fn tier2_f16_global_gc_stress_and_jit_drop_root_unregistration() {
    let run1_src = indoc! {r#"
        package main

        type Node struct {
            Val int
            Next Option[*Node]
        }

        fn MakeNode(v int) *Node {
            n := Node{Val: v, Next: None}
            return &n
        }

        fn MakeAdder(base int) fn(int) int {
            tag := "closure-" + "live"
            return fn(x int) int {
                return base + x + len(tag)
            }
        }

        var Head *Node = MakeNode(10)
        var Words []string = []string{"one", "two"}
        var Buckets map[string][]int = map[string][]int{"a": []int{1, 2, 3}}
        var Adder fn(int) int = MakeAdder(5)
        var MaybeNode Option[*Node] = Some(MakeNode(77))

        fn main() int {
            for round := 0; round < 4; round += 1 {
                for i := 0; i < 300; i += 1 {
                    MakeNode(i)
                    "tmp-" + "garbage"
                }
                gc()

                next := MakeNode(10 + round + 1)
                next.Next = Some(Head)
                Head = next
                Words = append(Words, "w-" + "ok")
                Buckets["b"] = []int{round, round + 10}
                MaybeNode = Some(MakeNode(80 + round))
                gc()
            }

            if Head.Val != 14 { return 1 }
            if len(Words) != 6 || Words[0] != "one" || Words[5] != "w-ok" { return 2 }
            if Adder(3) != 20 { return 3 }
            match Buckets["a"] {
                Some(xs) => {
                    if len(xs) != 3 || xs[2] != 3 { return 4 }
                }
                None => { return 5 }
            }
            match Buckets["b"] {
                Some(xs) => {
                    if len(xs) != 2 || xs[0] != 3 || xs[1] != 13 { return 6 }
                }
                None => { return 7 }
            }
            match MaybeNode {
                Some(n) => {
                    if n.Val != 83 { return 8 }
                }
                None => { return 9 }
            }
            return 0
        }
    "#};

    let run2_src = indoc! {r#"
        package main

        var Tag string = "fresh-" + "module"
        var Items []int = []int{10, 20, 30}

        fn main() int {
            for i := 0; i < 400; i += 1 {
                "post-drop-" + "churn"
                []int{i, i + 1, i + 2}
            }
            gc()
            gc()
            if Tag != "fresh-module" { return 1 }
            if len(Items) != 3 || Items[0] + Items[1] + Items[2] != 60 { return 2 }
            return 0
        }
    "#};

    with_gc_tuning(1, 4096, || {
        assert_eq!(run_main(run1_src, &[]).exit_code, 0);
        // Run 1's JitProgram has now been dropped; Run 2 triggers repeated GCs to ensure
        // Run 1's GLOBAL_ROOTS entries were cleanly unregistered without UAF.
        assert_eq!(run_main(run2_src, &[]).exit_code, 0);
    });
}

#[test]
fn tier2_f16_global_multi_file_topo_interface_value_and_local_shadowing() {
    let files = [
        (
            "dep/dep.mink",
            indoc! {r#"
                package dep

                var Counter int = 12
            "#},
        ),
        (
            "a.mink",
            indoc! {r#"
                package main

                import "dep"

                var Total int = Base * 2 + Extra
                var Mirror int = dep.Counter + 10
            "#},
        ),
        (
            "b.mink",
            indoc! {r#"
                package main

                fn Helper() int {
                    return 8
                }

                type Talker interface {
                    fn Speak(self) int
                }

                type Dog struct {
                    N int
                }

                impl Talker for Dog {
                    fn Speak(self) int {
                        return self.N * 3
                    }
                }

                var Base int = 15
                var Extra int = Helper()
                var Speaker Talker = Dog{N: 7}
                var x int = 1
            "#},
        ),
        (
            "main.mink",
            indoc! {r#"
                package main

                fn ShadowTest() int {
                    x := 99
                    return x
                }

                fn main() int {
                    for i := 0; i < 200; i += 1 {
                        "churn-" + "iface"
                    }
                    gc()
                    gc()
                    if Total != 38 { return 1 }
                    if Mirror != 22 { return 2 }
                    if Speaker.Speak() != 21 { return 3 }
                    if ShadowTest() != 99 { return 4 }
                    if x != 1 { return 5 }
                    return 0
                }
            "#},
        ),
    ];
    assert_eq!(run_packages_main(&files, &[]).exit_code, 0);
}

#[test]
fn tier2_f16_err_uninitialized_top_level_var() {
    assert_compile_ok(indoc! {r#"
        package main

        var OkCount int = 0

        fn main() {}
    "#});

    let src = indoc! {r#"
        package main

        var Count int

        fn main() {}
    "#};
    let summary = assert_compile_err(src);
    assert!(
        !summary.plain.trim().is_empty(),
        "miette rendered empty diagnostic output"
    );
    assert!(
        !summary.has_code_prefix("E00")
            && !summary.has_code("E0102")
            && (summary.has_code_prefix("E01")
                || summary.has_code_prefix("E02")
                || summary.has_code_prefix("E04")),
        "expected uninitialized top-level var diagnostic (not E0102), got {:?}:\n{}",
        summary.codes,
        summary.plain
    );
}

#[test]
fn tier2_f16_err_cyclic_top_level_var_initializers() {
    let self_cycle = indoc! {r#"
        package main

        var A int = A + 1

        fn main() {}
    "#};
    assert_sema_err(self_cycle);

    let two_cycle = indoc! {r#"
        package main

        var A int = B + 1
        var B int = A + 1

        fn main() {}
    "#};
    assert_sema_err(two_cycle);

    let three_cycle = indoc! {r#"
        package main

        var A int = B
        var B int = C
        var C int = A

        fn main() {}
    "#};
    assert_sema_err(three_cycle);
}

#[test]
fn tier2_f16_err_global_type_mismatch_duplicate_and_private_visibility() {
    let type_mismatch = indoc! {r#"
        package main

        var Count int = "not-int"

        fn main() {}
    "#};
    let s1 = assert_sema_err(type_mismatch);
    assert!(
        s1.has_code("E0206"),
        "expected E0206 global type mismatch, got {:?}:\n{}",
        s1.codes,
        s1.plain
    );

    let duplicate = indoc! {r#"
        package main

        var Count int = 1
        var Count int = 2

        fn main() {}
    "#};
    assert_sema_err(duplicate);

    let private_files = [
        (
            "store/store.mink",
            indoc! {r#"
                package store

                var secret int = 42
            "#},
        ),
        (
            "main.mink",
            indoc! {r#"
                package main

                import "store"

                fn main() int {
                    return store.secret
                }
            "#},
        ),
    ];
    let s3 = assert_packages_sema_err(&private_files);
    assert!(
        s3.has_code("E0261"),
        "expected E0261 private global access, got {:?}:\n{}",
        s3.codes,
        s3.plain
    );
    assert!(
        s3.contains("private"),
        "expected 'private' in diagnostic:\n{}",
        s3.plain
    );
}

// ============================================================================
// F43: Package pipeline & tooling enablers (5 tests — LIVE ON HEAD)
// ============================================================================

#[test]
fn tier2_f43_injective_link_names_underscore_slash_and_closures() {
    let files = [
        (
            "a_b/c/c.mink",
            indoc! {r#"
                package c

                type Calc interface {
                    fn Base(*self) int
                    fn Total(*self) int { return self.Base() + 100 }
                }

                type Item struct {
                    V int
                }

                impl Item {
                    fn Get(*self) int { return self.V + 1 }
                }

                impl Calc for Item {
                    fn Base(*self) int { return self.V + 10 }
                }

                fn ClosureVal(x int) int {
                    f := fn(y int) int { return x + y + 1 }
                    return f(2)
                }
            "#},
        ),
        (
            "a/b_c/c.mink",
            indoc! {r#"
                package c

                type Calc interface {
                    fn Base(*self) int
                    fn Total(*self) int { return self.Base() + 200 }
                }

                type Item struct {
                    V int
                }

                impl Item {
                    fn Get(*self) int { return self.V + 2 }
                }

                impl Calc for Item {
                    fn Base(*self) int { return self.V + 20 }
                }

                fn ClosureVal(x int) int {
                    f := fn(y int) int { return x + y + 2 }
                    return f(2)
                }
            "#},
        ),
        (
            "a/b/c/c.mink",
            indoc! {r#"
                package c

                type Calc interface {
                    fn Base(*self) int
                    fn Total(*self) int { return self.Base() + 300 }
                }

                type Item struct {
                    V int
                }

                impl Item {
                    fn Get(*self) int { return self.V + 3 }
                }

                impl Calc for Item {
                    fn Base(*self) int { return self.V + 30 }
                }

                fn ClosureVal(x int) int {
                    f := fn(y int) int { return x + y + 3 }
                    return f(2)
                }
            "#},
        ),
        (
            "main.mink",
            indoc! {r#"
                package main

                import (
                    p1 "a_b/c"
                    p2 "a/b_c"
                    p3 "a/b/c"
                )

                fn Run() int {
                    i1 := p1.Item{V: 5}
                    i2 := p2.Item{V: 5}
                    i3 := p3.Item{V: 5}
                    if i1.Get() != 6 || i2.Get() != 7 || i3.Get() != 8 { return 1 }
                    if i1.Total() != 115 || i2.Total() != 225 || i3.Total() != 335 { return 2 }
                    if p1.ClosureVal(10) != 13 || p2.ClosureVal(10) != 14 || p3.ClosureVal(10) != 15 {
                        return 3
                    }
                    return 0
                }

                fn main() int {
                    return Run()
                }
            "#},
        ),
    ];
    assert_eq!(run_packages_i64(&files, "Run"), 0);

    let obj = compile_aot_object_packages(&files);
    let info = inspect_object(&obj);
    assert_eq!(info.kind, ObjectKind::Relocatable);
    assert!(info.text_size > 0);
    assert!(info.has_defined_symbol("main"));
}

#[test]
fn tier2_f43_disk_test_file_filtering_and_explicit_single_test_file() {
    let dir = write_temp_project(&[
        (
            "dep/dep.mink",
            indoc! {r#"
                package dep

                fn Val() int { return 30 }
            "#},
        ),
        ("dep/dep_test.mink", "@@@ invalid syntax must be excluded"),
        (
            "helper.mink",
            indoc! {r#"
                package main

                fn HelperVal() int { return 7 }
            "#},
        ),
        (
            "test.mink",
            indoc! {r#"
                package main

                fn FromTestDotMink() int { return 5 }
            "#},
        ),
        ("main_test.mink", "@@@ invalid syntax must be excluded"),
        ("_test.mink", "@@@ invalid syntax must be excluded"),
        (
            "main.mink",
            indoc! {r#"
                package main

                import "dep"

                fn Run() int {
                    if dep.Val() + HelperVal() + FromTestDotMink() != 42 { return 1 }
                    return 0
                }
            "#},
        ),
    ]);
    assert_eq!(run_path_i64(dir.path(), "Run"), 0);

    let solo_dir = write_temp_project(&[
        (
            "dep/dep.mink",
            indoc! {r#"
                package dep

                fn Val() int { return 19 }
            "#},
        ),
        ("dep/dep_test.mink", "@@@ invalid syntax must be excluded"),
        (
            "solo_test.mink",
            indoc! {r#"
                package main

                import "dep"

                fn Run() int {
                    if dep.Val() != 19 { return 1 }
                    return 0
                }
            "#},
        ),
    ]);
    let solo_path = solo_dir.path().join("solo_test.mink");
    assert_eq!(run_path_i64(&solo_path, "Run"), 0);
}

#[test]
fn tier2_f43_err_duplicate_import_and_sibling_file_import_isolation() {
    let dup_same_path = [
        (
            "alpha/alpha.mink",
            "package alpha\nfn A() int { return 1 }\n",
        ),
        (
            "main.mink",
            indoc! {r#"
                package main

                import "alpha"
                import "alpha"

                fn Run() int { return alpha.A() }
            "#},
        ),
    ];
    let s1 = assert_packages_sema_err(&dup_same_path);
    assert!(
        s1.has_code("E0260") && s1.contains("duplicate import"),
        "expected E0260 duplicate import, got {:?}:\n{}",
        s1.codes,
        s1.plain
    );

    let dup_alias = [
        (
            "alpha/alpha.mink",
            "package alpha\nfn A() int { return 1 }\n",
        ),
        ("beta/beta.mink", "package beta\nfn B() int { return 2 }\n"),
        (
            "main.mink",
            indoc! {r#"
                package main

                import "alpha"
                import alpha "beta"

                fn Run() int { return alpha.A() }
            "#},
        ),
    ];
    let s2 = assert_packages_sema_err(&dup_alias);
    assert!(
        s2.has_code("E0260") && s2.contains("duplicate import"),
        "expected E0260 duplicate import alias, got {:?}:\n{}",
        s2.codes,
        s2.plain
    );

    let sibling_isolation = [
        (
            "helper/helper.mink",
            indoc! {r#"
                package helper

                type Box struct {
                    V int
                }
            "#},
        ),
        (
            "a.mink",
            indoc! {r#"
                package main

                import "helper"

                fn MakeA() int {
                    b := helper.Box{V: 1}
                    return b.V
                }
            "#},
        ),
        (
            "b.mink",
            indoc! {r#"
                package main

                fn MakeB() int {
                    b := helper.Box{V: 2}
                    return b.V
                }
            "#},
        ),
    ];
    let s3 = assert_packages_sema_err(&sibling_isolation);
    assert!(
        s3.has_code("E0260") && s3.contains("not imported"),
        "expected E0260 sibling import isolation error, got {:?}:\n{}",
        s3.codes,
        s3.plain
    );
}

#[test]
fn tier2_f43_err_import_cycle_and_mismatched_package_name() {
    let cycle_files = [
        (
            "a/a.mink",
            indoc! {r#"
                package a

                import "b"

                fn FA() int { return b.FB() }
            "#},
        ),
        (
            "b/b.mink",
            indoc! {r#"
                package b

                import "a"

                fn FB() int { return a.FA() }
            "#},
        ),
        (
            "main.mink",
            indoc! {r#"
                package main

                import "a"

                fn Run() int { return a.FA() }
            "#},
        ),
    ];
    let s1 = assert_packages_sema_err(&cycle_files);
    assert!(
        s1.has_code("E0265") && s1.contains("cycle"),
        "expected E0265 import cycle, got {:?}:\n{}",
        s1.codes,
        s1.plain
    );

    let mismatched_pkg_files = [
        ("pkg/one.mink", "package alpha\nfn One() int { return 1 }\n"),
        ("pkg/two.mink", "package beta\nfn Two() int { return 2 }\n"),
        (
            "main.mink",
            indoc! {r#"
                package main

                import "pkg"

                fn Run() int { return pkg.One() }
            "#},
        ),
    ];
    let s2 = assert_packages_err(&mismatched_pkg_files);
    assert!(
        !s2.plain.trim().is_empty(),
        "miette rendered empty diagnostic output"
    );
    assert!(
        s2.has_code("E0115") && s2.contains("mismatched package name"),
        "expected E0115 mismatched package name, got {:?}:\n{}",
        s2.codes,
        s2.plain
    );
}

#[test]
fn tier2_f43_err_private_visibility_and_test_only_or_empty_dir() {
    let private_files = [
        (
            "secret/secret.mink",
            indoc! {r#"
                package secret

                fn hidden() int { return 42 }
            "#},
        ),
        (
            "main.mink",
            indoc! {r#"
                package main

                import "secret"

                fn Run() int { return secret.hidden() }
            "#},
        ),
    ];
    let s1 = assert_packages_sema_err(&private_files);
    assert!(
        s1.has_code("E0261") && s1.contains("private"),
        "expected E0261 private item error, got {:?}:\n{}",
        s1.codes,
        s1.plain
    );

    let test_only = write_temp_project(&[(
        "only_test.mink",
        indoc! {r#"
            package main

            fn TestOnly() int { return 0 }
        "#},
    )]);
    let out_test_only = check_path(test_only.path());
    assert!(
        out_test_only.has_errors(),
        "expected test-only directory to error on normal check_path"
    );
    let s2 = DiagSummary::from_output(&out_test_only);
    assert!(
        !s2.plain.trim().is_empty() && s2.has_code("E0001") && s2.contains("*_test.mink"),
        "expected E0001 *_test.mink diagnostic for test-only dir, got {:?}:\n{}",
        s2.codes,
        s2.plain
    );

    let empty = TempDir::new().expect("create empty temp dir");
    let out_empty = check_path(empty.path());
    assert!(
        out_empty.has_errors(),
        "expected empty directory to error on check_path"
    );
    let s3 = DiagSummary::from_output(&out_empty);
    assert!(
        !s3.plain.trim().is_empty() && s3.has_code("E0001"),
        "expected E0001 diagnostic for empty dir, got {:?}:\n{}",
        s3.codes,
        s3.plain
    );
}
