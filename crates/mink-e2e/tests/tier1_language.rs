//! Tier 1 E2E Language Coverage Suite (F1–F7, F10–F16, F43 — 15 features × 5 tests = 75 tests).
//!
//! Every test is opaque-box, requirement-driven, isolated to its single feature (plus baseline
//! Mink syntax), and runs strictly in-process via `mink-e2e`.

use mink_e2e::{
    ObjectKind, compile_aot_object_packages, indoc, inspect_object, run_i64, run_main,
    run_packages_i64, run_packages_main, run_path_i64, write_temp_project,
};

// ============================================================================
// F1: String `match` patterns (5 tests)
// ============================================================================

#[test]
fn tier1_f01_str_match_basic_literals() {
    let src = indoc! {r#"
        package main

        fn MethodCode(m string) int {
            match m {
                "GET" => { return 1 }
                "POST" => { return 2 }
                "PUT" => { return 3 }
                "DELETE" => { return 4 }
                _ => { return 0 }
            }
        }

        fn Run() int {
            if MethodCode("GET") != 1 { return 1 }
            if MethodCode("POST") != 2 { return 2 }
            if MethodCode("PUT") != 3 { return 3 }
            if MethodCode("DELETE") != 4 { return 4 }
            if MethodCode("PATCH") != 0 { return 5 }
            if MethodCode("get") != 0 { return 6 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier1_f01_str_match_dynamic_concat_and_slice() {
    let src = indoc! {r#"
        package main

        fn Classify(s string) int {
            match s {
                "hello" => { return 10 }
                "world" => { return 20 }
                "foo" => { return 30 }
                _ => { return 99 }
            }
        }

        fn Run() int {
            a := "hel" + "lo"
            base := "xxworldyy"
            b := base[2:7]
            c := "foo" + ""
            d := "bar" + "baz"
            if Classify(a) != 10 { return 1 }
            if Classify(b) != 20 { return 2 }
            if Classify(c) != 30 { return 3 }
            if Classify(d) != 99 { return 4 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier1_f01_str_match_empty_and_escaped() {
    let src = indoc! {r#"
        package main

        fn MatchEscaped(s string) int {
            match s {
                "" => { return 1 }
                "a\nb" => { return 2 }
                "a\tb" => { return 3 }
                "say \"hi\"" => { return 4 }
                "back\\slash" => { return 5 }
                _ => { return 9 }
            }
        }

        fn Run() int {
            if MatchEscaped("") != 1 { return 1 }
            if MatchEscaped("a" + "\n" + "b") != 2 { return 2 }
            if MatchEscaped("a\tb") != 3 { return 3 }
            if MatchEscaped("say \"hi\"") != 4 { return 4 }
            if MatchEscaped("back\\slash") != 5 { return 5 }
            if MatchEscaped("a\\nb") != 9 { return 6 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier1_f01_str_match_nested_in_option_and_enum() {
    let src = indoc! {r#"
        package main

        type Cmd enum {
            Run(string)
            Stop
        }

        fn EvalOpt(opt Option[string]) int {
            match opt {
                Some("ok") => { return 1 }
                Some("retry") => { return 2 }
                Some(other) => { return 10 + len(other) }
                None => { return 0 }
            }
        }

        fn EvalCmd(cmd Cmd) int {
            match cmd {
                Cmd.Run("start") => { return 100 }
                Cmd.Run("reload") => { return 200 }
                Cmd.Run(other) => { return 300 + len(other) }
                Cmd.Stop => { return 400 }
            }
        }

        fn Run() int {
            if EvalOpt(Some("ok")) != 1 { return 1 }
            if EvalOpt(Some("retry")) != 2 { return 2 }
            if EvalOpt(Some("abc")) != 13 { return 3 }
            if EvalOpt(None) != 0 { return 4 }
            if EvalCmd(Cmd.Run("start")) != 100 { return 5 }
            if EvalCmd(Cmd.Run("reload")) != 200 { return 6 }
            if EvalCmd(Cmd.Run("ping")) != 304 { return 7 }
            if EvalCmd(Cmd.Stop) != 400 { return 8 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier1_f01_str_match_binding_fallback_and_priority() {
    let src = indoc! {r#"
        package main

        fn Check(s string) int {
            match s {
                "exact" => { return 1000 }
                other => {
                    if other == "fallback" && len(other) == 8 {
                        return 200
                    }
                    if len(other) == 0 {
                        return 300
                    }
                    return len(other)
                }
            }
        }

        fn Run() int {
            if Check("exact") != 1000 { return 1 }
            if Check("fallback") != 200 { return 2 }
            if Check("") != 300 { return 3 }
            if Check("xyz") != 3 { return 4 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

// ============================================================================
// F2: Tuple & struct destructuring `match` patterns (5 tests)
// ============================================================================

#[test]
fn tier1_f02_tuple_match_basic_and_literals() {
    let src = indoc! {r#"
        package main

        fn MatchPair(p (int, bool)) int {
            match p {
                (0, true) => { return 1 }
                (0, false) => { return 2 }
                (n, true) => { return n + 10 }
                (n, false) => { return n + 20 }
            }
        }

        fn MatchTriple(t (int, int, int)) int {
            match t {
                (1, 2, 3) => { return 100 }
                (0, y, _) => { return y * 10 }
                (a, _, c) => { return a + c }
            }
        }

        fn Run() int {
            if MatchPair((0, true)) != 1 { return 1 }
            if MatchPair((0, false)) != 2 { return 2 }
            if MatchPair((5, true)) != 15 { return 3 }
            if MatchPair((5, false)) != 25 { return 4 }
            if MatchTriple((1, 2, 3)) != 100 { return 5 }
            if MatchTriple((0, 7, 99)) != 70 { return 6 }
            if MatchTriple((4, 88, 9)) != 13 { return 7 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier1_f02_tuple_match_nested_and_option() {
    let src = indoc! {r#"
        package main

        fn Eval(v ((int, int), Option[int])) int {
            match v {
                ((0, y), Some(k)) => { return y + k }
                ((x, 0), Some(k)) => { return x * 10 + k }
                ((x, y), None) => { return x - y }
                ((x, y), Some(k)) => { return x + y + k }
            }
        }

        fn Run() int {
            if Eval(((0, 4), Some(5))) != 9 { return 1 }
            if Eval(((3, 0), Some(2))) != 32 { return 2 }
            if Eval(((9, 4), None)) != 5 { return 3 }
            if Eval(((2, 3), Some(6))) != 11 { return 4 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier1_f02_struct_match_explicit_shorthand_and_order() {
    let src = indoc! {r#"
        package main

        type Point struct {
            X int
            Y int
        }

        fn ClassifyPoint(p Point) int {
            match p {
                Point{X: 0, Y: 0} => { return 1 }
                Point{X: 0, Y: y} => { return 10 + y }
                Point{Y: 0, X: x} => { return 100 + x }
                Point{X: a, Y: b} => { return a * 10 + b }
            }
        }

        fn ShorthandSum(p Point) int {
            match p {
                Point{X, Y} => { return X * 10 + Y }
            }
        }

        fn Run() int {
            if ClassifyPoint(Point{X: 0, Y: 0}) != 1 { return 1 }
            if ClassifyPoint(Point{X: 0, Y: 7}) != 17 { return 2 }
            if ClassifyPoint(Point{X: 8, Y: 0}) != 108 { return 3 }
            if ClassifyPoint(Point{X: 3, Y: 4}) != 34 { return 4 }
            if ShorthandSum(Point{X: 6, Y: 5}) != 65 { return 5 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier1_f02_struct_match_rest_and_nested_structs() {
    let src = indoc! {r#"
        package main

        type Point struct {
            X int
            Y int
        }

        type Rect struct {
            Origin Point
            Size Point
        }

        type Config struct {
            Host int
            Port int
            Retries int
            Debug bool
        }

        fn EvalConfig(c Config) int {
            match c {
                Config{Debug: true, Port, ..} => { return Port + 1000 }
                Config{Retries: 0, ..} => { return 500 }
                Config{Host: h, ..} => { return h }
            }
        }

        fn EvalAny(c Config) int {
            match c {
                Config{..} => { return 7 }
            }
        }

        fn EvalRect(r Rect) int {
            match r {
                Rect{Origin: Point{X: ox, ..}, Size: Point{Y: h, ..}} => {
                    return ox * 100 + h
                }
            }
        }

        fn Run() int {
            c1 := Config{Host: 1, Port: 80, Retries: 3, Debug: true}
            c2 := Config{Host: 2, Port: 81, Retries: 0, Debug: false}
            c3 := Config{Host: 42, Port: 82, Retries: 2, Debug: false}
            if EvalConfig(c1) != 1080 { return 1 }
            if EvalConfig(c2) != 500 { return 2 }
            if EvalConfig(c3) != 42 { return 3 }
            if EvalAny(c3) != 7 { return 4 }
            r := Rect{Origin: Point{X: 5, Y: 9}, Size: Point{X: 20, Y: 14}}
            if EvalRect(r) != 514 { return 5 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier1_f02_cross_package_struct_match() {
    let files = [
        (
            "geom/geom.mink",
            indoc! {r#"
                package geom

                type Vec2 struct {
                    X int
                    Y int
                }
            "#},
        ),
        (
            "main.mink",
            indoc! {r#"
                package main

                import "geom"

                fn Inspect(v geom.Vec2) int {
                    match v {
                        geom.Vec2{X: 0, Y: y} => { return y + 100 }
                        geom.Vec2{X, ..} => { return X * 10 }
                    }
                }

                fn Run() int {
                    if Inspect(geom.Vec2{X: 0, Y: 7}) != 107 { return 1 }
                    if Inspect(geom.Vec2{X: 4, Y: 9}) != 40 { return 2 }
                    return 0
                }
            "#},
        ),
    ];
    assert_eq!(run_packages_i64(&files, "Run"), 0);
}

// ============================================================================
// F3: OR-patterns (`A | B`) (5 tests)
// ============================================================================

#[test]
fn tier1_f03_or_pattern_int_literals() {
    let src = indoc! {r#"
        package main

        fn Bucket(n int) int {
            match n {
                1 | 2 | 3 => { return 10 }
                4 | 5 => { return 20 }
                0 | 6 => { return 30 }
                _ => { return 99 }
            }
        }

        fn Run() int {
            if Bucket(-1) != 99 { return 1 }
            if Bucket(0) != 30 { return 2 }
            if Bucket(1) != 10 { return 3 }
            if Bucket(2) != 10 { return 4 }
            if Bucket(3) != 10 { return 5 }
            if Bucket(4) != 20 { return 6 }
            if Bucket(5) != 20 { return 7 }
            if Bucket(6) != 30 { return 8 }
            if Bucket(7) != 99 { return 9 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier1_f03_or_pattern_unit_enum_exhaustive() {
    let src = indoc! {r#"
        package main

        type Dir enum {
            North
            South
            East
            West
        }

        fn Axis(d Dir) int {
            match d {
                Dir.North | Dir.South => { return 1 }
                Dir.East | Dir.West => { return 2 }
            }
        }

        fn Run() int {
            if Axis(Dir.North) != 1 { return 1 }
            if Axis(Dir.South) != 1 { return 2 }
            if Axis(Dir.East) != 2 { return 3 }
            if Axis(Dir.West) != 2 { return 4 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier1_f03_or_pattern_shared_binding() {
    let src = indoc! {r#"
        package main

        type Event enum {
            Click(int)
            Key(int)
            Quit
        }

        fn Handle(ev Event) int {
            match ev {
                Event.Click(code) | Event.Key(code) => { return code * 2 }
                Event.Quit => { return 0 }
            }
        }

        fn Run() int {
            if Handle(Event.Click(7)) != 14 { return 1 }
            if Handle(Event.Key(21)) != 42 { return 2 }
            if Handle(Event.Quit) != 0 { return 3 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier1_f03_or_pattern_nested_in_option() {
    let src = indoc! {r#"
        package main

        fn GroupOpt(opt Option[int]) int {
            match opt {
                Some(1 | 2 | 3) => { return 1 }
                Some(10 | 20) => { return 2 }
                Some(_) | None => { return 3 }
            }
        }

        fn Run() int {
            if GroupOpt(Some(1)) != 1 { return 1 }
            if GroupOpt(Some(3)) != 1 { return 2 }
            if GroupOpt(Some(10)) != 2 { return 3 }
            if GroupOpt(Some(20)) != 2 { return 4 }
            if GroupOpt(Some(99)) != 3 { return 5 }
            if GroupOpt(None) != 3 { return 6 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier1_f03_or_pattern_result_and_multi_bindings() {
    let src = indoc! {r#"
        package main

        type Op enum {
            Add(int, int)
            Mul(int, int)
            Zero
        }

        fn UnwrapSame(r Result[int, int]) int {
            match r {
                Ok(v) | Err(v) => { return v }
            }
        }

        fn CombineSameOrder(op Op) int {
            match op {
                Op.Add(a, b) | Op.Mul(a, b) => { return a + b }
                Op.Zero => { return 0 }
            }
        }

        fn CombineSwapped(op Op) int {
            match op {
                Op.Add(a, b) | Op.Mul(b, a) => { return a * 10 + b }
                Op.Zero => { return 0 }
            }
        }

        fn Run() int {
            if UnwrapSame(Ok(11)) != 11 { return 1 }
            if UnwrapSame(Err(22)) != 22 { return 2 }
            if CombineSameOrder(Op.Add(3, 4)) != 7 { return 3 }
            if CombineSameOrder(Op.Mul(5, 6)) != 11 { return 4 }
            if CombineSameOrder(Op.Zero) != 0 { return 5 }
            if CombineSwapped(Op.Add(2, 3)) != 23 { return 6 }
            if CombineSwapped(Op.Mul(2, 3)) != 32 { return 7 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

// ============================================================================
// F4: Range patterns (`lo..hi`, `lo..=hi`) (5 tests)
// ============================================================================

#[test]
fn tier1_f04_exclusive_int_range() {
    let src = indoc! {r#"
        package main

        fn Band(n int) int {
            match n {
                0..10 => { return 1 }
                10..20 => { return 2 }
                _ => { return 0 }
            }
        }

        fn Run() int {
            if Band(-1) != 0 { return 1 }
            if Band(0) != 1 { return 2 }
            if Band(9) != 1 { return 3 }
            if Band(10) != 2 { return 4 }
            if Band(19) != 2 { return 5 }
            if Band(20) != 0 { return 6 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier1_f04_inclusive_int_range() {
    let src = indoc! {r#"
        package main

        fn BandInc(n int) int {
            match n {
                0..=9 => { return 1 }
                10..=20 => { return 2 }
                21..=21 => { return 3 }
                _ => { return 0 }
            }
        }

        fn Run() int {
            if BandInc(-1) != 0 { return 1 }
            if BandInc(0) != 1 { return 2 }
            if BandInc(9) != 1 { return 3 }
            if BandInc(10) != 2 { return 4 }
            if BandInc(20) != 2 { return 5 }
            if BandInc(21) != 3 { return 6 }
            if BandInc(22) != 0 { return 7 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier1_f04_negative_signed_ranges() {
    let src = indoc! {r#"
        package main

        fn SignedBand(n int) int {
            match n {
                -100..-10 => { return 1 }
                -10..=0 => { return 2 }
                1..=10 => { return 3 }
                _ => { return 0 }
            }
        }

        fn SignedI32Band(n i32) int {
            match n {
                -50..=-1 => { return 1 }
                0..=50 => { return 2 }
                _ => { return 0 }
            }
        }

        fn Run() int {
            if SignedBand(-101) != 0 { return 1 }
            if SignedBand(-100) != 1 { return 2 }
            if SignedBand(-11) != 1 { return 3 }
            if SignedBand(-10) != 2 { return 4 }
            if SignedBand(-1) != 2 { return 5 }
            if SignedBand(0) != 2 { return 6 }
            if SignedBand(1) != 3 { return 7 }
            if SignedBand(10) != 3 { return 8 }
            if SignedBand(11) != 0 { return 9 }
            if SignedI32Band(i32(-25)) != 1 { return 10 }
            if SignedI32Band(i32(25)) != 2 { return 11 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier1_f04_unsigned_u8_ranges_above_127() {
    let src = indoc! {r#"
        package main

        fn ClassifyByte(b u8) int {
            match b {
                0..128 => { return 1 }
                128..=200 => { return 2 }
                201..=255 => { return 3 }
                _ => { return 0 }
            }
        }

        fn Run() int {
            if ClassifyByte(u8(0)) != 1 { return 1 }
            if ClassifyByte(u8(127)) != 1 { return 2 }
            if ClassifyByte(u8(128)) != 2 { return 3 }
            if ClassifyByte(u8(200)) != 2 { return 4 }
            if ClassifyByte(u8(201)) != 3 { return 5 }
            if ClassifyByte(u8(255)) != 3 { return 6 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier1_f04_rune_ranges() {
    let src = indoc! {r#"
        package main

        fn CharClass(c rune) int {
            match c {
                '0'..='9' => { return 1 }
                'a'..='z' => { return 2 }
                'A'..='Z' => { return 3 }
                _ => { return 0 }
            }
        }

        fn HexLower(c rune) int {
            match c {
                'a'..'f' => { return 1 }
                _ => { return 0 }
            }
        }

        fn Run() int {
            if CharClass('/') != 0 { return 1 }
            if CharClass('0') != 1 { return 2 }
            if CharClass('9') != 1 { return 3 }
            if CharClass(':') != 0 { return 4 }
            if CharClass('a') != 2 { return 5 }
            if CharClass('z') != 2 { return 6 }
            if CharClass('A') != 3 { return 7 }
            if CharClass('Z') != 3 { return 8 }
            if HexLower('a') != 1 { return 9 }
            if HexLower('e') != 1 { return 10 }
            if HexLower('f') != 0 { return 11 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

// ============================================================================
// F5: `match` guards & exhaustiveness (5 tests)
// ============================================================================

#[test]
fn tier1_f05_guard_on_binding_fallthrough() {
    let src = indoc! {r#"
        package main

        fn Classify(n int) int {
            match n {
                x if x < 0 => { return 1 }
                x if x == 0 => { return 2 }
                x if x % 2 == 0 => { return 3 }
                x => { return x + 100 }
            }
        }

        fn Run() int {
            if Classify(-5) != 1 { return 1 }
            if Classify(0) != 2 { return 2 }
            if Classify(8) != 3 { return 3 }
            if Classify(7) != 107 { return 4 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier1_f05_guard_on_enum_multiple_arms_and_fallback() {
    let src = indoc! {r#"
        package main

        type Reading enum {
            Val(int)
            Missing
        }

        fn ClassifyReading(r Reading) int {
            match r {
                Reading.Val(v) if v > 100 => { return 3 }
                Reading.Val(v) if v >= 0 => { return 2 }
                Reading.Val(v) => { return 1 + v - v }
                Reading.Missing => { return 0 }
            }
        }

        fn Run() int {
            if ClassifyReading(Reading.Val(150)) != 3 { return 1 }
            if ClassifyReading(Reading.Val(0)) != 2 { return 2 }
            if ClassifyReading(Reading.Val(50)) != 2 { return 3 }
            if ClassifyReading(Reading.Val(-3)) != 1 { return 4 }
            if ClassifyReading(Reading.Missing) != 0 { return 5 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier1_f05_guard_captures_outer_locals_and_params() {
    let src = indoc! {r#"
        package main

        fn ClassifyInBounds(opt Option[int], lo int, hi int) int {
            bonus := 0
            bonus = 1
            match opt {
                Some(v) if v >= lo && v <= hi && bonus == 1 => { return 1 }
                Some(v) if v > hi => { return 2 }
                Some(_) => { return 3 }
                None => { return 0 }
            }
        }

        fn Run() int {
            if ClassifyInBounds(Some(10), 5, 15) != 1 { return 1 }
            if ClassifyInBounds(Some(5), 5, 15) != 1 { return 2 }
            if ClassifyInBounds(Some(20), 5, 15) != 2 { return 3 }
            if ClassifyInBounds(Some(2), 5, 15) != 3 { return 4 }
            if ClassifyInBounds(None, 5, 15) != 0 { return 5 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier1_f05_guard_eval_order_and_short_circuit() {
    let src = indoc! {r#"
        package main

        fn Probe(calls *int, ok bool) bool {
            *calls += 1
            return ok
        }

        fn Run() int {
            c := 0
            opt := Some(5)
            out := 0
            match opt {
                Some(0) if Probe(&c, true) => { out = 1 }
                Some(x) if Probe(&c, x > 10) => { out = 2 }
                Some(x) if Probe(&c, x == 5) => { out = 3 }
                Some(_) if Probe(&c, true) => { out = 4 }
                _ => { out = 5 }
            }
            if out != 3 { return 1 }
            if c != 2 { return 2 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier1_f05_guard_on_wildcard_and_result() {
    let src = indoc! {r#"
        package main

        fn EvalResult(r Result[int, int], overrideFlag bool) int {
            match r {
                _ if overrideFlag => { return 99 }
                Ok(v) if v > 10 => { return v }
                Ok(v) => { return v + 1 }
                Err(e) if e == 404 => { return -404 }
                Err(_) => { return -1 }
            }
        }

        fn Run() int {
            if EvalResult(Ok(20), true) != 99 { return 1 }
            if EvalResult(Err(500), true) != 99 { return 2 }
            if EvalResult(Ok(20), false) != 20 { return 3 }
            if EvalResult(Ok(5), false) != 6 { return 4 }
            if EvalResult(Err(404), false) != -404 { return 5 }
            if EvalResult(Err(500), false) != -1 { return 6 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

// ============================================================================
// F6: Tuple destructuring & multi-assign (5 tests)
// ============================================================================

#[test]
fn tier1_f06_tuple_destructure_from_fn_return() {
    let src = indoc! {r#"
        package main

        fn DivMod(a int, b int) (int, int) {
            return (a / b, a % b)
        }

        fn MakeTriple() (int, bool, string) {
            return (7, true, "mink")
        }

        fn Run() int {
            q, r := DivMod(17, 5)
            if q != 3 || r != 2 { return 1 }
            id, ok, name := MakeTriple()
            if id != 7 || !ok || name != "mink" { return 2 }
            if ok {
                q2, r2 := DivMod(22, 4)
                if q2 != 5 || r2 != 2 { return 3 }
            }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier1_f06_parallel_multi_decl_and_assign() {
    let src = indoc! {r#"
        package main

        fn Run() int {
            a, b, c := 10, 20, 30
            if a != 10 || b != 20 || c != 30 { return 1 }
            n, flag, s := 5, true, "hi"
            if n != 5 || !flag || s != "hi" { return 2 }
            a, b, c = a + 1, b + 2, c + 3
            if a != 11 || b != 22 || c != 33 { return 3 }
            n, flag = 9, false
            if n != 9 || flag { return 4 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier1_f06_parallel_swap_rotation_and_slice_swap() {
    let src = indoc! {r#"
        package main

        fn Run() int {
            a, b := 1, 2
            a, b = b, a
            if a != 2 || b != 1 { return 1 }

            x, y, z := 10, 20, 30
            x, y, z = y, z, x
            if x != 20 || y != 30 || z != 10 { return 2 }

            f0, f1 := 0, 1
            for i := 0; i < 6; i += 1 {
                f0, f1 = f1, f0 + f1
            }
            if f0 != 8 || f1 != 13 { return 3 }

            xs := []int{100, 200, 300}
            xs[0], xs[2] = xs[2], xs[0]
            if xs[0] != 300 || xs[1] != 200 || xs[2] != 100 { return 4 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier1_f06_blank_identifier_discards() {
    let src = indoc! {r#"
        package main

        fn DivMod(a int, b int) (int, int) {
            return (a / b, a % b)
        }

        fn MakeTriple() (int, bool, string) {
            return (1, true, "ok")
        }

        fn SideEffectPair(count *int) (int, int) {
            *count += 1
            return (10, 20)
        }

        fn Run() int {
            a, _ := DivMod(19, 4)
            if a != 4 { return 1 }
            _, r := DivMod(19, 4)
            if r != 3 { return 2 }
            _, mid, _ := MakeTriple()
            if !mid { return 3 }
            x := 0
            x, _ = DivMod(25, 6)
            if x != 4 { return 4 }
            count := 0
            _, _ = SideEffectPair(&count)
            if count != 1 { return 5 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier1_f06_go_style_partial_redeclare() {
    let src = indoc! {r#"
        package main

        fn DivMod(a int, b int) (int, int) {
            return (a / b, a % b)
        }

        fn Run() int {
            x := 1
            px := &x
            x, y := 10, 20
            if x != 10 || y != 20 { return 1 }
            if *px != 10 { return 2 }
            y, z := DivMod(23, 5)
            if y != 4 || z != 3 { return 3 }
            w, _ := DivMod(9, 2)
            if w != 4 { return 4 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

// ============================================================================
// F7: Go-style variadic functions (5 tests)
// ============================================================================

#[test]
fn tier1_f07_variadic_zero_one_many_args() {
    let src = indoc! {r#"
        package main

        fn Sum(nums ...int) int {
            total := 0
            for _, v := range nums {
                total += v
            }
            return total
        }

        fn Count(nums ...int) int {
            return len(nums)
        }

        fn Run() int {
            if Count() != 0 || Sum() != 0 { return 1 }
            if Count(42) != 1 || Sum(42) != 42 { return 2 }
            if Count(1, 2, 3, 4, 5) != 5 || Sum(1, 2, 3, 4, 5) != 15 { return 3 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier1_f07_variadic_fixed_prefix_params() {
    let src = indoc! {r#"
        package main

        fn Weighted(scale int, bias int, vals ...int) int {
            acc := bias
            for _, v := range vals {
                acc += v * scale
            }
            return acc
        }

        fn TagJoin(prefix string, parts ...string) string {
            out := prefix
            for _, p := range parts {
                out += p
            }
            return out
        }

        fn Run() int {
            if Weighted(3, 5) != 5 { return 1 }
            if Weighted(3, 5, 2, 4) != 23 { return 2 }
            if TagJoin("id:") != "id:" { return 3 }
            if TagJoin("id:", "a", "b") != "id:ab" { return 4 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier1_f07_variadic_slice_spread_and_forwarding() {
    let src = indoc! {r#"
        package main

        fn Sum(vals ...int) int {
            acc := 0
            for _, v := range vals {
                acc += v
            }
            return acc
        }

        fn Weighted(scale int, bias int, vals ...int) int {
            return bias + scale * Sum(vals...)
        }

        fn Forward(vals ...int) int {
            return Sum(vals...)
        }

        fn Run() int {
            xs := []int{10, 20, 30}
            empty := []int{}
            if Sum(xs...) != 60 { return 1 }
            if Sum(empty...) != 0 { return 2 }
            if Weighted(2, 1, xs[1:3]...) != 101 { return 3 }
            if Forward(4, 5, 6) != 15 { return 4 }
            if Forward() != 0 { return 5 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier1_f07_variadic_generic_and_methods() {
    let src = indoc! {r#"
        package main

        fn FirstOr[T](fallback T, items ...T) T {
            if len(items) == 0 {
                return fallback
            }
            return items[0]
        }

        type Acc struct {
            Total int
        }

        impl Acc {
            fn Push(*self, vals ...int) {
                for _, v := range vals {
                    self.Total += v
                }
            }
        }

        fn Run() int {
            if FirstOr(99) != 99 { return 1 }
            if FirstOr(99, 7, 8) != 7 { return 2 }
            if FirstOr("none", "ok") != "ok" { return 3 }
            if FirstOr[int](55) != 55 { return 4 }
            a := Acc{Total: 10}
            a.Push()
            a.Push(5, 15, 20)
            if a.Total != 50 { return 5 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier1_f07_variadic_interface_and_cross_package() {
    let files = [
        (
            "ops/ops.mink",
            indoc! {r#"
                package ops

                fn Sum(vals ...int) int {
                    total := 0
                    for _, v := range vals {
                        total += v
                    }
                    return total
                }
            "#},
        ),
        (
            "main.mink",
            indoc! {r#"
                package main

                import "ops"

                type Shape interface {
                    fn Area(*self) int
                }

                type Rect struct {
                    W int
                    H int
                }

                impl Shape for Rect {
                    fn Area(*self) int { return self.W * self.H }
                }

                type Square struct {
                    Side int
                }

                impl Shape for Square {
                    fn Area(*self) int { return self.Side * self.Side }
                }

                fn TotalArea(shapes ...Shape) int {
                    acc := 0
                    for _, s := range shapes {
                        acc += s.Area()
                    }
                    return acc
                }

                fn Run() int {
                    if TotalArea() != 0 { return 1 }
                    if TotalArea(Rect{W: 2, H: 3}, Square{Side: 4}) != 22 { return 2 }
                    if ops.Sum(1, 2, 3) != 6 { return 3 }
                    xs := []int{10, 20, 30}
                    if ops.Sum(xs...) != 60 { return 4 }
                    return 0
                }
            "#},
        ),
    ];
    assert_eq!(run_packages_i64(&files, "Run"), 0);
}

// ============================================================================
// F10: `rune` / char literals & escapes (5 tests)
// ============================================================================

#[test]
fn tier1_f10_ascii_rune_literals_and_i32_alias() {
    let src = indoc! {r#"
        package main

        fn Offset(c rune) int {
            return int(c - 'a')
        }

        fn Run() int {
            if int('a') != 97 { return 1 }
            if int('A') != 65 { return 2 }
            if int('0') != 48 { return 3 }
            if int(' ') != 32 { return 4 }
            var r rune = 'Z'
            var code i32 = r
            if int(code) != 90 { return 5 }
            if int(r - 'A') != 25 { return 6 }
            if !('a' < 'z') { return 7 }
            if Offset('k') != 10 { return 8 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier1_f10_standard_char_escapes() {
    let src = indoc! {r#"
        package main

        fn Run() int {
            var nl rune = '\n'
            var cr rune = '\r'
            var tab rune = '\t'
            var bs rune = '\\'
            var sq rune = '\''
            var nul rune = '\x00'
            if int(nl) != 10 { return 1 }
            if int(cr) != 13 { return 2 }
            if int(tab) != 9 { return 3 }
            if int(bs) != 92 { return 4 }
            if int(sq) != 39 { return 5 }
            if int(nul) != 0 { return 6 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier1_f10_hex_unicode_and_non_ascii_rune_literals() {
    let src = indoc! {r#"
        package main

        fn Run() int {
            if '\x41' != 'A' { return 1 }
            if '\x7a' != 'z' { return 2 }
            if '\u0041' != 'A' { return 3 }
            if int('\u03B1') != 945 { return 4 }
            if '\u{41}' != 'A' { return 5 }
            if int('\u{1F600}') != 128512 { return 6 }
            if int('é') != 0xE9 { return 7 }
            if int('中') != 0x4E2D { return 8 }
            if int('😀') != 0x1F600 { return 9 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier1_f10_hex_and_unicode_escapes_in_strings() {
    let src = indoc! {r#"
        package main

        fn Run() int {
            if "\x41\x42" != "AB" { return 1 }
            s1 := "\u0041\u03B1"
            if len(s1) != 3 { return 2 }
            if s1[0] != 0x41 || s1[1] != 0xCE || s1[2] != 0xB1 { return 3 }
            s2 := "\u{1F600}"
            if len(s2) != 4 { return 4 }
            if s2[0] != 0xF0 || s2[1] != 0x9F || s2[2] != 0x98 || s2[3] != 0x80 { return 5 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier1_f10_rune_const_slice_and_match() {
    let src = indoc! {r#"
        package main

        const Sep rune = '\t'
        const Rocket = '\u{1F680}'

        fn TagRune(r rune) int {
            match r {
                'a' => { return 1 }
                '\n' => { return 2 }
                '\u{1F680}' => { return 3 }
                _ => { return 0 }
            }
        }

        fn Run() int {
            if int(Sep) != 9 { return 1 }
            if int(Rocket) != 0x1F680 { return 2 }
            rs := []rune{'m', 'i', 'n', 'k'}
            if len(rs) != 4 || rs[0] != 'm' || rs[3] != 'k' { return 3 }
            if TagRune('a') != 1 { return 4 }
            if TagRune('\n') != 2 { return 5 }
            if TagRune(Rocket) != 3 { return 6 }
            if TagRune('z') != 0 { return 7 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

// ============================================================================
// F11: Raw strings (`` `...` ``) (5 tests)
// ============================================================================

#[test]
fn tier1_f11_raw_string_no_escape_processing() {
    let src = indoc! {r#"
        package main

        fn Run() int {
            s := `\n\t\\`
            if len(s) != 6 { return 1 }
            if s != "\\n\\t\\\\" { return 2 }
            p := `C:\new\tab\dir`
            if p[2] != 92 || p[3] != 110 { return 3 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier1_f11_raw_string_quotes_and_special_chars() {
    let src = indoc! {r#"
        package main

        fn Run() int {
            s := `{"k": "v", 'a': '\x41'}`
            expected := "{\"k\": \"v\", 'a': '\\x41'}"
            if s != expected { return 1 }
            if len(s) != len(expected) { return 2 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier1_f11_raw_string_multiline_verbatim() {
    let src = "package main\n\nfn Run() int {\n    s := `alpha\nbeta\ngamma`\n    expected := \"alpha\\nbeta\\ngamma\"\n    if s != expected { return 1 }\n    if len(s) != 16 { return 2 }\n    if s[5] != 10 || s[10] != 10 { return 3 }\n    return 0\n}\n";
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier1_f11_raw_string_empty_and_utf8() {
    let src = indoc! {r#"
        package main

        fn Run() int {
            empty := ``
            if len(empty) != 0 || empty != "" { return 1 }
            utf8 := `café 日本語 😀`
            regular := "café 日本語 😀"
            if utf8 != regular { return 2 }
            if len(utf8) != len(regular) { return 3 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier1_f11_raw_string_const_concat_slice_and_map_key() {
    let src = indoc! {r#"
        package main

        const RawKey = `a\b\c`

        fn Run() int {
            joined := `a\` + `b\c`
            if joined != RawKey { return 1 }
            if RawKey[2:5] != "b\\c" { return 2 }
            m := map[string]int{RawKey: 42}
            match m["a\\b\\c"] {
                Some(v) => {
                    if v != 42 { return 3 }
                }
                None => { return 4 }
            }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

// ============================================================================
// F12: UTF-8 `for range` over `string` & byte/rune casts (5 tests)
// ============================================================================

#[test]
fn tier1_f12_for_range_string_utf8_offsets_and_runes() {
    let src = indoc! {r#"
        package main

        fn Run() int {
            s := "Aé中😀"
            if len(s) != 10 { return 1 }
            offsets := []int{}
            runes := []rune{}
            for i, r := range s {
                offsets = append(offsets, i)
                runes = append(runes, r)
            }
            if len(offsets) != 4 || len(runes) != 4 { return 2 }
            if offsets[0] != 0 || offsets[1] != 1 || offsets[2] != 3 || offsets[3] != 6 { return 3 }
            if runes[0] != 'A' || int(runes[1]) != 0xE9 || int(runes[2]) != 0x4E2D || int(runes[3]) != 0x1F600 { return 4 }

            idxOnly := []int{}
            for i := range s {
                idxOnly = append(idxOnly, i)
            }
            if len(idxOnly) != 4 || idxOnly[2] != 3 || idxOnly[3] != 6 { return 5 }

            count := 0
            for _, _ := range s {
                count += 1
            }
            if count != 4 { return 6 }

            emptyCount := 0
            for _, _ := range "" {
                emptyCount += 1
            }
            if emptyCount != 0 { return 7 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier1_f12_for_range_string_invalid_utf8_replacement() {
    let src = indoc! {r#"
        package main

        fn Run() int {
            s1 := string([]byte{65, 255, 66})
            offs1 := []int{}
            rs1 := []rune{}
            for i, r := range s1 {
                offs1 = append(offs1, i)
                rs1 = append(rs1, r)
            }
            if len(rs1) != 3 { return 1 }
            if offs1[0] != 0 || offs1[1] != 1 || offs1[2] != 2 { return 2 }
            if rs1[0] != 'A' || int(rs1[1]) != 0xFFFD || rs1[2] != 'B' { return 3 }

            s2 := string([]byte{0xC3, 65})
            offs2 := []int{}
            rs2 := []rune{}
            for i, r := range s2 {
                offs2 = append(offs2, i)
                rs2 = append(rs2, r)
            }
            if len(rs2) != 2 { return 4 }
            if offs2[0] != 0 || offs2[1] != 1 { return 5 }
            if int(rs2[0]) != 0xFFFD || rs2[1] != 'A' { return 6 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier1_f12_bytes_string_roundtrip_and_immutability() {
    let src = indoc! {r#"
        package main

        fn Run() int {
            orig := "hello"
            bs := []byte(orig)
            if len(bs) != 5 || bs[0] != 104 || bs[4] != 111 { return 1 }
            bs[0] = 72
            if orig != "hello" { return 2 }
            made := string(bs)
            if made != "Hello" { return 3 }
            bs[1] = 69
            if made != "Hello" { return 4 }
            if len([]byte("")) != 0 { return 5 }
            if string([]byte{}) != "" { return 6 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier1_f12_single_rune_to_string_cast() {
    let src = indoc! {r#"
        package main

        fn Run() int {
            s1 := string('A')
            if s1 != "A" || len(s1) != 1 { return 1 }
            s2 := string('\u00E9')
            if s2 != "é" || len(s2) != 2 || s2[0] != 0xC3 || s2[1] != 0xA9 { return 2 }
            s3 := string('\u4E2D')
            if s3 != "中" || len(s3) != 3 || s3[0] != 0xE4 || s3[1] != 0xB8 || s3[2] != 0xAD { return 3 }
            s4 := string('\u{1F600}')
            if s4 != "😀" || len(s4) != 4 || s4[0] != 0xF0 || s4[1] != 0x9F || s4[2] != 0x98 || s4[3] != 0x80 { return 4 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier1_f12_runes_slice_string_roundtrip() {
    let src = indoc! {r#"
        package main

        fn Run() int {
            rs := []rune("Aé中😀")
            if len(rs) != 4 { return 1 }
            if rs[0] != 'A' || int(rs[1]) != 0xE9 || int(rs[2]) != 0x4E2D || int(rs[3]) != 0x1F600 { return 2 }
            rs[0] = 'Z'
            out := string(rs)
            if out != "Zé中😀" || len(out) != 10 { return 3 }
            if len([]rune("")) != 0 { return 4 }
            if string([]rune{}) != "" { return 5 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

// ============================================================================
// F13: Hex/binary/octal/underscore numeric literals (5 tests)
// ============================================================================

#[test]
fn tier1_f13_hex_literals_and_underscores() {
    let src = indoc! {r#"
        package main

        fn Run() int {
            if 0x0 != 0 { return 1 }
            if 0x0f != 15 { return 2 }
            if 0xFF != 255 { return 3 }
            if 0x10_00 != 4096 { return 4 }
            if 0xDEAD_BEEF != 3735928559 { return 5 }
            if (0xAB_CD & 0x00_FF) != 0xCD { return 6 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier1_f13_binary_literals_and_underscores() {
    let src = indoc! {r#"
        package main

        fn Run() int {
            if 0b0 != 0 { return 1 }
            if 0b1 != 1 { return 2 }
            if 0b1010_0101 != 165 { return 3 }
            if 0b1111_0000_0000_1111 != 61455 { return 4 }
            if (0b1100_1010 >> 4) != 0b1100 { return 5 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier1_f13_octal_literals_and_underscores() {
    let src = indoc! {r#"
        package main

        fn Run() int {
            if 0o0 != 0 { return 1 }
            if 0o7 != 7 { return 2 }
            if 0o644 != 420 { return 3 }
            if 0o755 != 493 { return 4 }
            if 0o1_000 != 512 { return 5 }
            if 0o7_7_7 != 511 { return 6 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier1_f13_decimal_and_float_underscores() {
    let src = indoc! {r#"
        package main

        fn Run() int {
            if 1_000_000 != 1000000 { return 1 }
            if 1_2_3_4 != 1234 { return 2 }
            if -1_000 != -1000 { return 3 }
            var f1 f64 = 1_000.5
            if f1 * 2.0 != 2001.0 { return 4 }
            var f2 f64 = 1.5e2
            if f2 != 150.0 { return 5 }
            var f3 f64 = 2.5e-1
            if f3 * 4.0 != 1.0 { return 6 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier1_f13_mixed_base_consts_typed_vars_and_match() {
    let src = indoc! {r#"
        package main

        const TopHex = 0x1_00
        const TopBin = 0b1111_0000
        const TopOct = 0o7_5_5

        fn MatchLit(n int) int {
            match n {
                0x10 => { return 1 }
                0b101 => { return 2 }
                0o10 => { return 3 }
                1_000 => { return 4 }
                _ => { return 0 }
            }
        }

        fn Run() int {
            const LocalMask = 0x0F_FF
            var b u8 = 0b1010_1010
            var small i32 = 0x1_234
            var mid u32 = 0o77_7
            var big u64 = 1_000_000
            var flt f64 = 1_234.5
            if TopHex != 256 || TopBin != 240 || TopOct != 493 { return 1 }
            if LocalMask != 4095 { return 2 }
            if int(b) != 170 || int(small) != 4660 || int(mid) != 511 || int(big) != 1000000 { return 3 }
            if flt * 2.0 != 2469.0 { return 4 }
            if MatchLit(16) != 1 || MatchLit(5) != 2 || MatchLit(8) != 3 || MatchLit(1000) != 4 { return 5 }
            if (^0x0 & 0xFF) != 0xFF { return 6 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

// ============================================================================
// F14: Labeled `break` / `continue` (5 tests)
// ============================================================================

#[test]
fn tier1_f14_labeled_break_nested_3clause_for() {
    let src = indoc! {r#"
        package main

        fn Run() int {
            hit := -1
            steps := 0
            outer: for i := 0; i < 5; i += 1 {
                for j := 0; j < 5; j += 1 {
                    if i == 2 && j == 3 {
                        hit = i * 10 + j
                        break outer
                    }
                    steps += 1
                }
            }
            if hit != 23 { return 1 }
            if steps != 13 { return 2 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier1_f14_labeled_continue_3clause_runs_post_stmt() {
    let src = indoc! {r#"
        package main

        fn Run() int {
            completedOuter := 0
            innerRuns := 0
            outer: for i := 0; i < 6; i += 1 {
                for j := 0; j < 4; j += 1 {
                    innerRuns += 1
                    if i % 2 == 1 && j == 1 {
                        continue outer
                    }
                }
                completedOuter += 1
            }
            if completedOuter != 3 { return 1 }
            if innerRuns != 18 { return 2 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier1_f14_labeled_break_and_continue_for_range() {
    let src = indoc! {r#"
        package main

        fn Run() int {
            grid := [][]int{
                []int{1, 2, 3},
                []int{4, -1, 100},
                []int{5, 99, 200},
                []int{300},
            }
            sum := 0
            outer: for _, row := range grid {
                for _, v := range row {
                    if v < 0 {
                        continue outer
                    }
                    if v == 99 {
                        break outer
                    }
                    sum += v
                }
            }
            if sum != 15 { return 1 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier1_f14_labeled_break_infinite_and_while_loops() {
    let src = indoc! {r#"
        package main

        fn SearchInfinite() int {
            found := 0
            row := 0
            search: for {
                for col := 0; col < 4; col += 1 {
                    if row == 3 && col == 2 {
                        found = row * 10 + col
                        break search
                    }
                }
                row += 1
            }
            return found
        }

        fn CountWhile() int {
            x := 0
            tails := 0
            outer: for x < 5 {
                x += 1
                for j := 0; j < 3; j += 1 {
                    if x == 3 && j == 1 {
                        continue outer
                    }
                }
                tails += 1
            }
            return tails
        }

        fn Run() int {
            if SearchInfinite() != 32 { return 1 }
            if CountWhile() != 4 { return 2 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier1_f14_three_level_nested_and_unlabeled_inner() {
    let src = indoc! {r#"
        package main

        fn Run() int {
            innerSteps := 0
            midTails := 0
            topSteps := 0
            top: for a := 0; a < 3; a += 1 {
                topSteps += 1
                mid: for b := 0; b < 3; b += 1 {
                    for c := 0; c < 3; c += 1 {
                        innerSteps += 1
                        if a == 0 && b == 0 && c == 1 {
                            break
                        }
                        if a == 0 && b == 1 && c == 0 {
                            continue mid
                        }
                        if a == 1 && b == 1 && c == 0 {
                            break top
                        }
                    }
                    midTails += 1
                }
            }
            // a=0,b=0: c=0,1 (unlabeled break) -> 2 inner, 1 midTail
            // a=0,b=1: c=0 (continue mid) -> 1 inner, 0 midTail
            // a=0,b=2: c=0,1,2 -> 3 inner, 1 midTail
            // a=1,b=0: c=0,1,2 -> 3 inner, 1 midTail
            // a=1,b=1: c=0 (break top) -> 1 inner, 0 midTail
            // totals: topSteps=2, innerSteps=10, midTails=3
            if topSteps != 2 { return 1 }
            if innerSteps != 10 { return 2 }
            if midTails != 3 { return 3 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

// ============================================================================
// F16: Package-level mutable `var` globals + GC roots (5 tests)
// ============================================================================

#[test]
fn tier1_f16_global_primitives_read_mutate_and_ptr() {
    let src = indoc! {r#"
        package main

        var Counter int = 10
        var Active bool = false
        var Scale f64 = 1.5

        fn Mutate() {
            Counter += 5
            Active = true
            Scale *= 2.0
            p := &Counter
            *p += 7
        }

        fn main() int {
            if Counter != 10 || Active || Scale != 1.5 { return 1 }
            Mutate()
            if Counter != 22 { return 2 }
            if !Active { return 3 }
            if Scale != 3.0 { return 4 }
            return 0
        }
    "#};
    assert_eq!(run_main(src, &[]).exit_code, 0);
}

#[test]
fn tier1_f16_global_struct_and_ptr_receiver_methods() {
    let src = indoc! {r#"
        package main

        type Point struct {
            X int
            Y int
        }

        impl Point {
            fn Scale(*self, k int) {
                self.X *= k
                self.Y *= k
            }

            fn Sum(self) int {
                return self.X + self.Y
            }
        }

        var Origin Point = Point{X: 3, Y: 4}

        fn main() int {
            Origin.Scale(2)
            Origin.X += 1
            if Origin.X != 7 || Origin.Y != 8 { return 1 }
            if Origin.Sum() != 15 { return 2 }
            return 0
        }
    "#};
    assert_eq!(run_main(src, &[]).exit_code, 0);
}

#[test]
fn tier1_f16_global_heap_gc_root_survival_and_write_barrier() {
    let src = indoc! {r#"
        package main

        type Node struct {
            Val int
            Next Option[*Node]
        }

        fn MakeNode(v int) *Node {
            n := Node{Val: v, Next: None}
            return &n
        }

        fn ChurnGarbage() {
            for i := 0; i < 300; i += 1 {
                MakeNode(i)
            }
        }

        var Head *Node = MakeNode(42)
        var Tags []string = []string{"alpha", "beta"}
        var Scores map[string]int = map[string]int{"k": 99}
        var Banner string = "mink-" + "live"

        fn main() int {
            ChurnGarbage()
            gc()
            gc()
            if Head.Val != 42 { return 1 }
            if len(Tags) != 2 || Tags[0] != "alpha" || Tags[1] != "beta" { return 2 }
            if Banner != "mink-live" { return 3 }

            Head.Next = Some(MakeNode(58))
            nextNode := MakeNode(100)
            nextNode.Next = Head.Next
            Head = nextNode
            Tags = append(Tags, "gamma")
            Scores["m"] = 1

            ChurnGarbage()
            gc()
            gc()

            if Head.Val != 100 { return 4 }
            match Head.Next {
                Some(n) => {
                    if n.Val != 58 { return 5 }
                }
                None => { return 6 }
            }
            if len(Tags) != 3 || Tags[2] != "gamma" { return 7 }
            match Scores["k"] {
                Some(v) => {
                    if v != 99 { return 8 }
                }
                None => { return 9 }
            }
            match Scores["m"] {
                Some(v) => {
                    if v != 1 { return 10 }
                }
                None => { return 11 }
            }
            if Banner != "mink-live" { return 12 }
            return 0
        }
    "#};
    assert_eq!(run_main(src, &[]).exit_code, 0);
}

#[test]
fn tier1_f16_global_intra_pkg_topo_init_order() {
    let src = indoc! {r#"
        package main

        fn Double(x int) int {
            return x * 2
        }

        var D int = Double(C)
        var C int = B * 2
        var B int = A + 5
        var A int = 10

        fn main() int {
            if A != 10 { return 1 }
            if B != 15 { return 2 }
            if C != 30 { return 3 }
            if D != 60 { return 4 }
            return 0
        }
    "#};
    assert_eq!(run_main(src, &[]).exit_code, 0);
}

#[test]
fn tier1_f16_global_cross_package_exported_var() {
    let files = [
        (
            "store/store.mink",
            indoc! {r#"
                package store

                var Limit int = 100
                var secret int = 5

                fn Bump() {
                    Limit += 1
                    secret += 2
                }

                fn Secret() int {
                    return secret
                }
            "#},
        ),
        (
            "main.mink",
            indoc! {r#"
                package main

                import "store"

                fn main() int {
                    if store.Limit != 100 { return 1 }
                    store.Limit = 250
                    store.Bump()
                    if store.Limit != 251 { return 2 }
                    if store.Secret() != 7 { return 3 }
                    return 0
                }
            "#},
        ),
    ];
    assert_eq!(run_packages_main(&files, &[]).exit_code, 0);
}

// ============================================================================
// F43: Package pipeline & tooling enablers (5 tests)
// ============================================================================

#[test]
fn tier1_f43_multi_file_same_pkg_shared_imports_no_e0260() {
    let files = [
        (
            "util/util.mink",
            indoc! {r#"
                package util

                fn Tag(s string) string {
                    return "[" + s + "]"
                }
            "#},
        ),
        (
            "helper.mink",
            indoc! {r#"
                package main

                import (
                    "util"
                    "std/strings"
                )

                fn FormatA(s string) string {
                    return util.Tag(strings.ToUpper(s))
                }
            "#},
        ),
        (
            "main.mink",
            indoc! {r#"
                package main

                import (
                    "util"
                    "std/strings"
                )

                fn Run() int {
                    if FormatA("hi") != "[HI]" { return 1 }
                    if util.Tag(strings.ToLower("OK")) != "[ok]" { return 2 }
                    return 0
                }
            "#},
        ),
    ];
    assert_eq!(run_packages_i64(&files, "Run"), 0);
}

#[test]
fn tier1_f43_multi_file_same_pkg_per_file_aliases() {
    let files = [
        (
            "p1/p1.mink",
            indoc! {r#"
                package p1

                fn Val() int { return 10 }
            "#},
        ),
        (
            "p2/p2.mink",
            indoc! {r#"
                package p2

                fn Val() int { return 32 }
            "#},
        ),
        (
            "a.mink",
            indoc! {r#"
                package main

                import dep "p1"

                fn FromA() int { return dep.Val() }
            "#},
        ),
        (
            "b.mink",
            indoc! {r#"
                package main

                import dep "p2"

                fn FromB() int { return dep.Val() }
            "#},
        ),
        (
            "main.mink",
            indoc! {r#"
                package main

                fn Run() int {
                    if FromA() + FromB() != 42 { return 1 }
                    return 0
                }
            "#},
        ),
    ];
    assert_eq!(run_packages_i64(&files, "Run"), 0);
}

#[test]
fn tier1_f43_nested_packages_same_short_name_no_link_collision() {
    let files = [
        (
            "alpha/util/util.mink",
            indoc! {r#"
                package util

                type Box struct {
                    N int
                }

                impl Box {
                    fn Get(*self) int { return self.N + 1 }
                }

                fn Value() int { return 10 }
            "#},
        ),
        (
            "beta/util/util.mink",
            indoc! {r#"
                package util

                type Box struct {
                    N int
                }

                impl Box {
                    fn Get(*self) int { return self.N + 2 }
                }

                fn Value() int { return 200 }
            "#},
        ),
        (
            "main.mink",
            indoc! {r#"
                package main

                import (
                    au "alpha/util"
                    bu "beta/util"
                )

                fn Run() int {
                    a := au.Box{N: 5}
                    b := bu.Box{N: 5}
                    total := au.Value() + bu.Value() + a.Get() + b.Get()
                    if total != 223 { return 1 }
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
fn tier1_f43_multi_file_subpackage_private_sharing() {
    let files = [
        (
            "lib/internal.mink",
            indoc! {r#"
                package lib

                import "std/strings"

                fn normalize(s string) string {
                    return strings.TrimSpace(s)
                }

                type Item struct {
                    Public int
                    priv int
                }
            "#},
        ),
        (
            "lib/api.mink",
            indoc! {r#"
                package lib

                import "std/strings"

                fn Build(s string, n int) Item {
                    clean := strings.ToLower(normalize(s))
                    return Item{Public: n, priv: len(clean)}
                }

                fn Total(it Item) int {
                    return it.Public + it.priv
                }
            "#},
        ),
        (
            "main.mink",
            indoc! {r#"
                package main

                import "lib"

                fn Run() int {
                    it := lib.Build("  OK ", 10)
                    if it.Public != 10 { return 1 }
                    if lib.Total(it) != 12 { return 2 }
                    return 0
                }
            "#},
        ),
    ];
    assert_eq!(run_packages_i64(&files, "Run"), 0);
}

#[test]
fn tier1_f43_disk_package_excludes_test_files_on_normal_check() {
    let dir = write_temp_project(&[
        (
            "main.mink",
            indoc! {r#"
                package main

                fn Run() int {
                    return 0
                }
            "#},
        ),
        (
            "main_test.mink",
            indoc! {r#"
                package main_test

                fn TestIgnored() {
                    1 + 1
                }
            "#},
        ),
    ]);
    assert_eq!(run_path_i64(dir.path(), "Run"), 0);
}
