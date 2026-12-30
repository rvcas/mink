use std::mem::size_of;
use std::os::unix::fs::PermissionsExt;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use mink_test_support::{
    compile_aot_object, jit, jit_packages, snapshot_ast, snapshot_diag, snapshot_mir,
};

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

fn unique_temp_path(label: &str) -> PathBuf {
    let n = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!("mink_m1c_{}_{}_{}", std::process::id(), label, n))
}

// ============================================================================
// 1. Snapshots (AST, MIR, Diagnostics) — m1c__*.snap ONLY
// ============================================================================

#[test]
fn ast_labeled_loops_multi_assign_and_variadics() {
    snapshot_ast!(
        "ast_labeled_loops_multi_assign_and_variadics",
        r#"
            package main

            type Point struct {
                X int
                Y int
            }

            type Logger interface {
                fn Log(self, prefix string, items ...string) int
            }

            fn Join[T](sep T, items ...T) []T {
                return items
            }

            fn TrailingComma(xs ...int,) int {
                return len(xs)
            }

            fn Demo(xs []int, p Point, cb fn(string, ...int) int) int {
                a, b := 1, 2
                c, d := Pair()
                a, b = b, a
                p.X, xs[0] = c, d
                _, a = Pair()

                f := fn(nums ...int) int {
                    return len(nums)
                }

                outer:
                for i, j := 0, len(xs); i < j; i, j = i + 1, j - 1 {
                    inner: for _, v := range xs {
                        if v == 0 {
                            continue outer
                        }
                        if v < 0 {
                            break outer
                        }
                        break
                        outer2: for {
                            break outer2
                        }
                    }
                }

                n1 := TrailingComma(xs...)
                n2 := TrailingComma(
                    1,
                    2,
                )
                n3 := TrailingComma(
                    xs[0:1]...
                )
                n4 := cb("hi", xs...)
                n5 := f(1, 2, 3)
                return n1 + n2 + n3 + n4 + n5 + a + b
            }
        "#
    );
}

#[test]
fn mir_labeled_loops_multi_assign_and_variadics() {
    snapshot_mir!(
        "mir_labeled_loops_multi_assign_and_variadics",
        r#"
            package main

            fn Pair() (int, int) {
                return (10, 20)
            }

            fn Sum(nums ...int) int {
                total := 0
                for _, v := range nums {
                    total += v
                }
                return total
            }

            fn Run(xs []int) int {
                a, b := Pair()
                a, b = b, a
                acc := Sum() + Sum(1, 2, 3) + Sum(xs...)
                outer: for i := 0; i < 3; i += 1 {
                    for j := 0; j < 3; j += 1 {
                        if j == 1 {
                            continue outer
                        }
                        if i == 2 {
                            break outer
                        }
                        acc += i + j
                    }
                }
                return acc + a - b
            }
        "#
    );
}

#[test]
fn diag_parser_m1c_errors() {
    snapshot_diag!(
        "diag_parser_m1c_errors",
        r#"
            package main

            fn NonFinal(a ...int, b int) {}
            fn DupVar(a ...int, b ...int) {}
            fn MissingTy(a ...) {}
            macro BadMacro(args ...Ast) Ast { return args }
            fn BadFnTy(f fn(...int, int), g fn(...int, ...int), h fn(...)) {}

            fn BadStmts(xs []int, p Point) {
                a := 1
                b := 2
                a, b += 1, 2
                p.X, b := 1, 2
                p.X := 1
                a, b
                z := (xs...)
                w := []int{xs...}
                NonFinal(xs......)
                y := xs...;
                dangling:
            }
        "#
    );
}

#[test]
fn diag_labeled_loop_errors() {
    snapshot_diag!(
        "diag_labeled_loop_errors",
        r#"
            package main

            fn BadLabels() {
                not_loop: x := 1
                not_loop2: if x > 0 {
                    x = 2
                }
                stacked1: stacked2: for {
                    break stacked2
                }
                _: for {
                    break
                }
                outer: for {
                    outer: for {
                        break outer
                    }
                    f := fn() {
                        break outer
                        continue outer
                    }
                    f()
                    break unknown_lbl
                    continue missing_lbl
                }
            }
        "#
    );
}

#[test]
fn diag_multi_decl_and_assign_errors() {
    snapshot_diag!(
        "diag_multi_decl_and_assign_errors",
        r#"
            package main

            fn Triple() (int, int, int) {
                return (1, 2, 3)
            }

            fn BadMulti(s string) {
                a, b := 1
                c, d := Triple()
                e, f := 1, 2, 3
                g := 1, 2
                _, _ := 1, 2
                x := 1
                y := 2
                x, y := 3, 4
                x, _ := 5, 6
                x, z := "bad", 7
                x, w := ("wrong", 8)
                p, p := 1, 2
                u, v := (), 1
                x, y = 1
                x, y = Triple()
                x, y = 1, 2, 3
                x = 1, 2
                1, x = 2, 3
                s[0], x = 65, 2
                x, y = "wrong", true
                m := map[string]int{"k": 1}
                m["k"], x = "bad", 2
            }
        "#
    );
}

#[test]
fn diag_variadic_and_spread_errors() {
    snapshot_diag!(
        "diag_variadic_and_spread_errors",
        r#"
            package main

            type Iface interface {
                fn VarM(self, xs ...int) int
                fn PlainM(self, xs []int) int
            }

            type BadImpl struct {}

            impl Iface for BadImpl {
                fn VarM(self, xs []int) int {
                    return len(xs)
                }
                fn PlainM(self, xs ...int) int {
                    return len(xs)
                }
            }

            fn Plain(xs []int) int {
                return len(xs)
            }

            fn VarOnly(xs ...int) int {
                return len(xs)
            }

            fn Tagged(prefix string, xs ...int) int {
                return len(prefix) + len(xs)
            }

            fn BadCalls(xs []int, strs []string) {
                Plain(xs...)
                VarOnly(xs..., 1)
                VarOnly(xs..., xs...)
                VarOnly(1, xs...)
                Tagged()
                Tagged(xs...)
                Tagged("ok", 1, xs...)
                VarOnly(42...)
                VarOnly(strs...)
                VarOnly(1, "bad")
                n := len(xs...)
                var f fn([]int) int = VarOnly
                var g fn(...int) int = Plain
                _ = n
                _ = f
                _ = g
            }
        "#
    );
}

// ============================================================================
// 2. F14 — Labeled `break` / `continue` In-Process JIT Tests
// ============================================================================

#[test]
fn exec_labeled_break_and_continue_nested_for() {
    let prog = jit!(
        r#"
            package main

            fn NestedForPosts() int {
                outer_post := 0
                inner_post := 0
                hits := 0
                outer: for i := 0; i < 4; i, outer_post = i + 1, outer_post + 1 {
                    for j := 0; j < 4; j, inner_post = j + 1, inner_post + 1 {
                        if i == 1 && j == 1 {
                            // Runs outer's post, skips inner's post
                            continue outer
                        }
                        if i == 3 && j == 2 {
                            // Skips both posts
                            break outer
                        }
                        hits += 1
                    }
                }
                // i=0: j=0,1,2,3 -> hits=4, inner_post=4, outer_post=1
                // i=1: j=0 (hit, inner_post=5), j=1 (continue outer -> outer_post=2)
                // i=2: j=0,1,2,3 -> hits=9, inner_post=9, outer_post=3
                // i=3: j=0,1 (hits=11, inner_post=11), j=2 (break outer)
                return hits * 10000 + outer_post * 100 + inner_post
            }

            fn ThreeLevelNested() int {
                total := 0
                l1: for a := 0; a < 3; a += 1 {
                    l2: for b := 0; b < 3; b += 1 {
                        for c := 0; c < 3; c += 1 {
                            if a == 0 && b == 1 && c == 1 {
                                continue l2
                            }
                            if a == 1 && b == 0 && c == 2 {
                                continue l1
                            }
                            if a == 2 && b == 1 && c == 0 {
                                break l1
                            }
                            total += 1
                        }
                    }
                }
                // a=0: b=0 (3), b=1 (c=0 -> 1, c=1 continue l2), b=2 (3) => 7
                // a=1: b=0 (c=0,1 -> 2, c=2 continue l1) => 2
                // a=2: b=0 (3), b=1 (c=0 break l1) => 3
                // Total = 12
                return total
            }

            fn SiblingLabelReuse() int {
                sum := 0
                loop: for i := 0; i < 5; i += 1 {
                    if i == 3 {
                        break loop
                    }
                    sum += i
                }
                loop: for j := 0; j < 5; j += 1 {
                    if j == 2 {
                        continue loop
                    }
                    sum += j * 10
                }
                // First loop: 0+1+2 = 3. Second loop: (0+1+3+4)*10 = 80. Total = 83.
                return sum
            }

            // Return-path analysis (`contains_break_for`) checks:
            fn DivergingOuterOnlyInnerBreak(flag bool) int {
                if flag {
                    return 42
                }
                outer: for {
                    for {
                        break
                    }
                }
            }

            fn DivergingOuterLabeledInnerBreak(flag bool) int {
                if flag {
                    return 43
                }
                outer: for {
                    inner: for {
                        break inner
                    }
                }
            }

            fn DivergingOuterContinueOuter(flag bool) int {
                if flag {
                    return 44
                }
                outer: for {
                    for {
                        continue outer
                    }
                }
            }

            fn NonDivergingOuterBreakFromInner() int {
                x := 0
                outer: for {
                    for {
                        x = 99
                        break outer
                    }
                }
                return x
            }

            fn NonDivergingOuterBreakFromForRange() int {
                xs := []int{10, 20, 30}
                found := 0
                outer: for {
                    for _, v := range xs {
                        if v == 20 {
                            found = v
                            break outer
                        }
                    }
                }
                return found
            }

            fn GrandBreakThroughMid() int {
                res := 0
                grand: for {
                    mid: for {
                        res = 77
                        break grand
                    }
                }
                return res
            }

            type Tag enum {
                Skip
                Stop
                Val(int)
            }

            fn InsideMatchAndSelect() int {
                items := []Tag{Tag.Val(3), Tag.Skip, Tag.Val(5), Tag.Stop, Tag.Val(100)}
                ch := make(chan int, 1)
                ch <- 7
                acc := 0
                outer: for round := 0; round < 2; round += 1 {
                    for _, item := range items {
                        match item {
                            Tag.Val(v) => { acc += v }
                            Tag.Skip => { continue outer }
                            Tag.Stop => { break outer }
                        }
                    }
                }
                // round=0: Val(3) -> acc=3, Skip -> continue outer
                // round=1: Val(3) -> acc=6, Skip -> continue outer -> loop ends!
                sel_loop: for k := 0; k < 4; k += 1 {
                    select {
                        v := <-ch => {
                            match v {
                                Some(n) => {
                                    acc += n
                                    continue sel_loop
                                }
                                None => { break sel_loop }
                            }
                        }
                        default => {
                            acc += 100
                            break sel_loop
                        }
                    }
                }
                // k=0: recv Some(7) -> acc=13, continue sel_loop
                // k=1: default -> acc=113, break sel_loop
                return acc
            }

            fn DeferWithLabeledBreak() int {
                log := 0
                helper := fn(out *int) {
                    outer: for i := 0; i < 3; i += 1 {
                        defer fn(v int) {
                            *out = *out * 10 + v
                        }(i + 1)
                        for j := 0; j < 2; j += 1 {
                            if i == 0 && j == 1 {
                                continue outer
                            }
                            if i == 1 && j == 0 {
                                break outer
                            }
                        }
                    }
                    // Defer MUST NOT have run yet!
                    if *out != 0 {
                        *out = -999
                    }
                }
                helper(&log)
                // Defers are function-scoped and overwrote the single defer slot:
                // i=0 sets arg=1, i=1 sets arg=2, break outer -> function returns -> runs defer(2).
                return log
            }

            fn Run() int {
                if NestedForPosts() != 110311 { return -1 }
                if ThreeLevelNested() != 12 { return -2 }
                if SiblingLabelReuse() != 83 { return -3 }
                if DivergingOuterOnlyInnerBreak(true) != 42 { return -4 }
                if DivergingOuterLabeledInnerBreak(true) != 43 { return -5 }
                if DivergingOuterContinueOuter(true) != 44 { return -6 }
                if NonDivergingOuterBreakFromInner() != 99 { return -7 }
                if NonDivergingOuterBreakFromForRange() != 20 { return -8 }
                if GrandBreakThroughMid() != 77 { return -9 }
                if InsideMatchAndSelect() != 113 { return -10 }
                if DeferWithLabeledBreak() != 2 { return -11 }
                return 1
            }
        "#
    );
    assert_eq!(prog.call_i64("Run"), 1);
}

#[test]
fn exec_labeled_for_range_slice_string_chan() {
    let prog = jit!(
        r#"
            package main

            fn RangeSliceLabeled() int {
                grid := [][]int{
                    []int{1, 2, 3},
                    []int{4, -1, 6},
                    []int{7, 8, -9},
                    []int{100, 200},
                }
                sum := 0
                rows: for r, row := range grid {
                    for _, v := range row {
                        if v == -1 {
                            continue rows
                        }
                        if v == -9 {
                            break rows
                        }
                        sum += r * 10 + v
                    }
                }
                // r=0: 1+2+3 = 6
                // r=1: 14, then -1 -> continue rows
                // r=2: 27 + 28 = 55, then -9 -> break rows
                // Total = 6 + 14 + 55 = 75
                return sum
            }

            fn RangeStringUtf8Labeled() int {
                s := "aé中🦀!"
                // Byte offsets: 'a'@0 (1B), 'é'@1 (2B), '中'@3 (3B), '🦀'@6 (4B), '!'@10 (1B)
                offset_sum := 0
                rune_count := 0
                chars: for i, r := range s {
                    for k := 0; k < 2; k += 1 {
                        if r == 'é' {
                            continue chars
                        }
                        if r == '!' {
                            break chars
                        }
                        if k == 0 {
                            offset_sum += i
                            rune_count += 1
                        }
                    }
                }
                // Visited (not skipped/broken): 'a'@0, '中'@3, '🦀'@6 -> offset_sum = 9, rune_count = 3
                return offset_sum * 10 + rune_count
            }

            fn RangeChanLabeled() int {
                ch := make(chan int, 6)
                ch <- 10
                ch <- 20
                ch <- 30
                ch <- 40
                ch <- 50
                close(ch)

                sum := 0
                recv: for v := range ch {
                    for step := 0; step < 2; step += 1 {
                        if v == 20 {
                            continue recv
                        }
                        if v == 40 {
                            break recv
                        }
                        if step == 0 {
                            sum += v
                        }
                    }
                }
                // 10 + 30 = 40
                return sum
            }

            fn RangeCaptureUnderGc() int {
                xs := []int{3, 5, 7, 11}
                var fns []fn() int = []fn() int{}
                outer: for i, v := range xs {
                    for k := 0; k < 1; k += 1 {
                        if v == 7 {
                            continue outer
                        }
                        idx := i
                        val := v
                        fns = append(fns, fn() int { return idx * 100 + val })
                    }
                }
                gc()
                total := 0
                for _, f := range fns {
                    total += f()
                }
                // (0*100+3) + (1*100+5) + (3*100+11) = 3 + 105 + 311 = 419
                return total
            }

            fn Run() int {
                if RangeSliceLabeled() != 75 { return -1 }
                if RangeStringUtf8Labeled() != 93 { return -2 }
                if RangeChanLabeled() != 40 { return -3 }
                if RangeCaptureUnderGc() != 419 { return -4 }
                return 1
            }
        "#
    );
    assert_eq!(prog.call_i64("Run"), 1);
}

// ============================================================================
// 3. F6 — Tuple Destructuring & Multi-Assign In-Process JIT Tests
// ============================================================================

#[test]
fn exec_tuple_destructuring_and_partial_redeclare() {
    let prog = jit!(
        r#"
            package main

            type Empty struct {}

            type PairStruct struct {
                A int
                B string
            }

            type Speaker interface {
                fn Speak(self) int
            }

            type Dog struct {
                V int
            }

            type Cat struct {
                V int
            }

            impl Speaker for Dog {
                fn Speak(self) int { return self.V }
            }

            impl Speaker for Cat {
                fn Speak(self) int { return self.V * 10 }
            }

            fn MakePair[T, U](a T, b U) (T, U) {
                return (a, b)
            }

            fn CountedPair(counter *int) (int, int) {
                *counter += 1
                return (*counter * 10, *counter * 100)
            }

            fn Triple() (int, string, bool) {
                return (7, "ok", true)
            }

            fn EmptyPair() (Empty, int) {
                return (Empty{}, 55)
            }

            fn DoubleEmpty() (Empty, Empty) {
                return (Empty{}, Empty{})
            }

            fn Run() int {
                // 1. Single tuple RHS + `_` discard executes RHS strictly once
                calls := 0
                a, b := CountedPair(&calls)
                if calls != 1 || a != 10 || b != 100 { return -1 }

                _, b2 := CountedPair(&calls)
                if calls != 2 || b2 != 200 { return -2 }

                a3, _ := CountedPair(&calls)
                if calls != 3 || a3 != 30 { return -3 }

                // 2. Triple & multi-type destructuring
                t0, t1, t2 := Triple()
                if t0 != 7 || t1 != "ok" || !t2 { return -4 }

                // 3. Generic tuple destructuring
                gx, gs := MakePair(42, "mink")
                if gx != 42 || gs != "mink" { return -5 }

                // 4. Multi-RHS across scalars, strings, structs, slices
                m1, m2, m3 := 3, "hi", PairStruct{A: 9, B: "z"}
                if m1 != 3 || m2 != "hi" || m3.A != 9 || m3.B != "z" { return -6 }

                // 5. Partial redeclaration (non-escaped) evaluates RHS before mutating `r`
                r := 1
                r, r2 := r + 10, r
                if r != 11 || r2 != 1 { return -7 }

                // Tuple-RHS partial redeclaration evaluates tuple before mutating `r`
                r, r3 := (r + 5, r * 2)
                if r != 16 || r3 != 22 { return -8 }

                // 6. CRITICAL Trap 1: Partial redeclaration of HEAP-ESCAPED local + closure capture!
                // Redeclared `h` MUST keep its existing heap cell so `*hp` and `hf()` see the update!
                h := 5
                hp := &h
                hf := fn() int { return h }
                h, h_new := h + 20, h
                if h != 25 || h_new != 5 || *hp != 25 || hf() != 25 { return -9 }

                // Also test tuple-RHS partial redeclaration of heap-escaped local!
                h, h_new2 := (h + 10, h)
                if h != 35 || h_new2 != 25 || *hp != 35 || hf() != 35 { return -10 }

                // Inside a nested `for` block, `h, fresh := h + k, ...` SHADOWS outer `h`
                // (leaving outer `h` / `*hp` / `hf()` at 35), while same-block redeclaration
                // of heap-escaped `x` preserves `*xp` and allocates fresh cells each iteration!
                var getters []fn() int = []fn() int{}
                for k := 1; k <= 3; k += 1 {
                    h, shadow_fresh := h + k, k * 10
                    if h != 35 + k || shadow_fresh != k * 10 { return -11 }
                    x := k
                    xp := &x
                    x, fresh := x + 100, k * 10
                    getters = append(getters, fn() int { return *xp * 1000 + fresh })
                }
                gc()
                if *hp != 35 || hf() != 35 { return -11 }
                if getters[0]() != 101010 || getters[1]() != 102020 || getters[2]() != 103030 { return -12 }

                // 7. Inner-block shadowing leaves outer `h` untouched
                {
                    h, inner := 999, 888
                    if h != 999 || inner != 888 { return -13 }
                }
                if h != 35 || *hp != 35 { return -14 }

                // 8. ZST `struct Empty {}` destructuring
                e1, n_e := EmptyPair()
                e2, e3 := DoubleEmpty()
                _ = e1
                _ = e2
                _ = e3
                if n_e != 55 { return -15 }

                // 9. Interface coercion in multi-RHS partial redeclaration
                var sp Speaker = Dog{V: 4}
                if sp.Speak() != 4 { return -16 }
                sp, code := Cat{V: 7}, 12
                if sp.Speak() != 70 || code != 12 { return -17 }

                return 1
            }
        "#
    );
    assert_eq!(prog.call_i64("Run"), 1);
}

#[test]
fn exec_multi_assign_parallel_evaluation_and_aliasing() {
    let prog = jit!(
        r#"
            package main

            type Point struct {
                X int
                Y int
            }

            type OuterBox struct {
                Nested Point
            }

            type Node struct {
                Val  int
                Next Option[*Node]
            }

            type PtrHolder struct {
                Val  int
                Next *int
            }

            type Speaker interface {
                fn Speak(self) int
            }

            type Dog struct {
                V int
            }

            type Cat struct {
                V int
            }

            impl Speaker for Dog {
                fn Speak(self) int { return self.V }
            }

            impl Speaker for Cat {
                fn Speak(self) int { return self.V * 10 }
            }

            fn Pair(x int) (int, int) {
                return (x + 1, x + 2)
            }

            fn Log(log *[]int, tag int, val int) int {
                *log = append(*log, tag)
                return val
            }

            fn Run() int {
                // 1. Parallel swaps (int, string, struct, slice, interface) & 3-way rotation
                a, b := 10, 20
                a, b = b, a
                if a != 20 || b != 10 { return -1 }

                x, y, z := 1, 2, 3
                x, y, z = y, z, x
                if x != 2 || y != 3 || z != 1 { return -2 }

                s1, s2 := "alpha", "beta"
                s1, s2 = s2, s1
                if s1 != "beta" || s2 != "alpha" { return -3 }

                p1, p2 := Point{X: 1, Y: 2}, Point{X: 3, Y: 4}
                p1, p2 = p2, p1
                if p1.X != 3 || p1.Y != 4 || p2.X != 1 || p2.Y != 2 { return -4 }

                var sp1 Speaker = Dog{V: 3}
                var sp2 Speaker = Cat{V: 5}
                sp1, sp2 = sp2, sp1
                if sp1.Speak() != 50 || sp2.Speak() != 3 { return -5 }

                // 2. Single tuple RHS into locals, fields, slice elements, map entries, `_`
                pt := Point{X: 0, Y: 0}
                xs := []int{0, 0, 0}
                mp := map[string]int{"a": 0, "b": 0}
                pt.X, xs[1] = Pair(10)
                if pt.X != 11 || xs[1] != 12 { return -6 }
                mp["a"], _ = Pair(20)
                if mp["a"] != Some(21) { return -7 }

                // 3. Aliasing & freezing torture suite:
                // 3a. `i, xs[i] = 1, 99` -> writes xs[0] = 99, i = 1!
                idx := 0
                arr := []int{10, 20}
                idx, arr[idx] = 1, 99
                if idx != 1 || arr[0] != 99 || arr[1] != 20 { return -8 }

                // 3b. `xs, xs[0] = ys, 99` -> writes OLD xs[0] = 99, then xs = ys!
                old_arr := []int{1, 2}
                alias_old := old_arr
                new_arr := []int{7, 8}
                old_arr, old_arr[0] = new_arr, 99
                if alias_old[0] != 99 || old_arr[0] != 7 || new_arr[0] != 7 { return -9 }

                // 3c. `xs[0], xs = 42, append(xs, 99)` -> writes old backing elem 0 = 42
                s_grow := []int{5}
                s_orig := s_grow
                s_grow[0], s_grow = 42, append(s_grow, 99)
                if s_orig[0] != 42 || len(s_grow) != 2 || s_grow[1] != 99 { return -10 }

                // 3d. `xs[i], xs[j] = xs[j], xs[i]` (distinct AND same index)
                sw := []int{10, 20, 30}
                sw[0], sw[2] = sw[2], sw[0]
                if sw[0] != 30 || sw[2] != 10 { return -11 }
                sw[1], sw[1] = sw[1] + 5, sw[1] + 7
                if sw[1] != 27 { return -12 }

                // 3e. 2D slice `matrix[i][j], i, j = 42, 0, 0`
                mat := [][]int{[]int{1, 2}, []int{3, 4}}
                mi, mj := 1, 1
                mat[mi][mj], mi, mj = 42, 0, 0
                if mi != 0 || mj != 0 || mat[0][0] != 1 || mat[1][1] != 42 { return -13 }

                // 3f. Pointer aliasing: `p, *p = q, 99` and `p, p.X = q, 99` and `*p, *q = *q, *p`
                v1, v2 := 1, 2
                pv, qv := &v1, &v2
                pv, *pv = qv, 99
                if v1 != 99 || v2 != 2 || *pv != 2 { return -14 }

                ptA := Point{X: 1, Y: 2}
                ptB := Point{X: 3, Y: 4}
                pp, qp := &ptA, &ptB
                pp, pp.X = qp, 88
                if ptA.X != 88 || ptB.X != 3 || pp.X != 3 { return -15 }

                *(&v1), *(&v2) = *(&v2), *(&v1)
                if v1 != 2 || v2 != 99 { return -16 }
                // Aliased pointer swap (`p == q`)
                same_p := &v1
                same_q := &v1
                *same_p, *same_q = *same_q + 1, *same_p + 10
                if v1 != 12 { return -17 }

                // 3g. Pointer-field rebind (`p, p.Next = q, &v2`)
                h1 := PtrHolder{Val: 1, Next: &v1}
                h2 := PtrHolder{Val: 2, Next: &v1}
                hp := &h1
                hp, hp.Next = &h2, &v2
                if *(h1.Next) != 99 || *(h2.Next) != 12 || hp.Val != 2 { return -18 }

                // 3h. Linked-list reversal via parallel multi-assign!
                n3 := Node{Val: 3, Next: None}
                n2 := Node{Val: 2, Next: Some(&n3)}
                n1 := Node{Val: 1, Next: Some(&n2)}
                var prev Option[*Node] = None
                var curr Option[*Node] = Some(&n1)
                for {
                    match curr {
                        Some(c) => {
                            prev, c.Next, curr = Some(c), prev, c.Next
                        }
                        None => { break }
                    }
                }
                // Reversed order must be 3 -> 2 -> 1
                rev_sum := 0
                cur2 := prev
                for {
                    match cur2 {
                        Some(c) => {
                            rev_sum = rev_sum * 10 + c.Val
                            cur2 = c.Next
                        }
                        None => { break }
                    }
                }
                if rev_sum != 321 { return -19 }

                // 3i. Value struct Go semantics: `s, s.X = Point{X: 1, Y: 2}, 99` -> `{99, 2}`
                sv := Point{X: 10, Y: 20}
                sv, sv.X = Point{X: 1, Y: 2}, 99
                if sv.X != 99 || sv.Y != 2 { return -20 }

                // 3j. Map multi-assign & freezing (`k, m[k] = "b", 42`, `m, m["k"] = m2, 77`, interface map)
                mk := map[string]int{"a": 1, "b": 2}
                mk["a"], mk["b"] = 10, 20
                if mk["a"] != Some(10) || mk["b"] != Some(20) { return -21 }
                key := "a"
                key, mk[key] = "b", 42
                if key != "b" || mk["a"] != Some(42) || mk["b"] != Some(20) { return -22 }

                m_old := map[string]int{"k": 1}
                m_alias := m_old
                m_new := map[string]int{"k": 2}
                m_old, m_old["k"] = m_new, 77
                if m_alias["k"] != Some(77) || m_old["k"] != Some(2) || m_new["k"] != Some(2) { return -23 }

                ms := map[string]Speaker{}
                ms["d"], ms["c"] = Dog{V: 2}, Cat{V: 3}
                match ms["d"] {
                    Some(sp) => { if sp.Speak() != 2 { return -24 } }
                    None => { return -24 }
                }
                match ms["c"] {
                    Some(sp) => { if sp.Speak() != 30 { return -25 } }
                    None => { return -25 }
                }

                // 3k. Duplicate LHS `a, a = 1, 2` -> left-to-right store leaves `a == 2`
                dup := 0
                dup, dup = 1, 2
                if dup != 2 { return -26 }

                // 3l. Exact left-to-right evaluation order: LHS indices first, then RHS left-to-right!
                ev_log := []int{}
                ev_arr := []int{0, 0}
                ev_arr[Log(&ev_log, 1, 0)], ev_arr[Log(&ev_log, 2, 1)] = Log(&ev_log, 3, 10), Log(&ev_log, 4, 20)
                if len(ev_log) != 4 || ev_log[0] != 1 || ev_log[1] != 2 || ev_log[2] != 3 || ev_log[3] != 4 {
                    return -27
                }
                if ev_arr[0] != 10 || ev_arr[1] != 20 { return -28 }

                // 3m. Unit `()` targets & discards in MultiAssign
                us := [](){()}
                ux := 0
                us[0], ux = (), 7
                if ux != 7 { return -29 }
                _, ux = us[0], 9
                if ux != 9 { return -30 }

                // 4. 3-clause `for` with MultiShortVarDecl init and MultiAssign post: in-place reverse!
                rev := []int{1, 2, 3, 4, 5}
                for i, j := 0, len(rev) - 1; i < j; i, j = i + 1, j - 1 {
                    rev[i], rev[j] = rev[j], rev[i]
                }
                if rev[0] != 5 || rev[1] != 4 || rev[2] != 3 || rev[3] != 2 || rev[4] != 1 {
                    return -31
                }

                // 5. Double-pointer auto-deref (`pp, pp.X = &qp, 55`), nested value field through
                //    pointer (`op, op.Nested.X = &ob2, 77`), closure capture swap, and tuple-RHS
                //    untyped integer literal narrowing (`i32`, `i64`)!
                dp1 := Point{X: 1, Y: 2}
                dp2 := Point{X: 3, Y: 4}
                p_dp1 := &dp1
                p_dp2 := &dp2
                pp_dp := &p_dp1
                pp_dp, pp_dp.X = &p_dp2, 55
                if dp1.X != 55 || dp2.X != 3 || pp_dp.X != 3 { return -32 }

                ob1 := OuterBox{Nested: Point{X: 1, Y: 2}}
                ob2 := OuterBox{Nested: Point{X: 3, Y: 4}}
                op := &ob1
                op, op.Nested.X = &ob2, 77
                if ob1.Nested.X != 77 || ob2.Nested.X != 3 || op.Nested.X != 3 { return -33 }

                cap_a, cap_b := 100, 200
                swap_caps := fn() {
                    cap_a, cap_b = cap_b, cap_a
                }
                swap_caps()
                if cap_a != 200 || cap_b != 100 { return -34 }

                var n32 i32 = 0
                var n64 i64 = 0
                n32, n64 = (12, 34)
                if int(n32) != 12 || int(n64) != 34 { return -35 }

                return 1
            }
        "#
    );
    assert_eq!(prog.call_i64("Run"), 1);
}

#[test]
fn exec_multi_assign_and_zst_oob_bounds_checks() {
    extern "C" fn recoverable_bounds_check(idx: i64, len: i64) {
        if idx < 0 || idx >= len {
            let msg = b"index out of bounds";
            // SAFETY: static UTF-8 slice; `mink_rt_panic_raise` unwinds to enclosing Mink frame.
            unsafe { mink_rt::mink_rt_panic_raise(msg.as_ptr(), msg.len()) };
        }
    }

    let src = r#"
        package main

        type Big struct {
            A int
            U ()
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
            xs := []int{10, 20}
            us := [](){()}
            bs := []Big{Big{A: 1, U: ()}}

            // 1. `a, xs[999] = 1, 2` panics in Phase 1 BEFORE mutating `a`!
            a := 55
            if !ExpectOob(fn() { a, xs[999] = 1, 2 }) { return -1 }
            if a != 55 { return -2 }

            // 2. Discarded OOB RHS in MultiAssign (`_, x = xs[999], 1`) MUST panic!
            x := 0
            if !ExpectOob(fn() { _, x = xs[999], 1 }) { return -3 }
            if x != 0 { return -4 }

            // 3. Discarded OOB RHS in MultiShortVarDecl (`_, y := xs[999], 1`) MUST panic!
            if !ExpectOob(fn() {
                _, y := xs[999], 1
                _ = y
            }) {
                return -5
            }

            // 4. Projected `()` writes & reads MUST panic cleanly via codegen ZST fix!
            if !ExpectOob(fn() { us[999], x = (), 1 }) { return -6 }
            if !ExpectOob(fn() { _, x = us[999], 1 }) { return -7 }
            if !ExpectOob(fn() { us[999] = () }) { return -8 }
            if !ExpectOob(fn() { bs[999].U = () }) { return -9 }
            if !ExpectOob(fn() { _ = us[999] }) { return -10 }

            return 1
        }
    "#;

    let mut out = mink_driver::check_source("m1c_oob.mink", src);
    assert!(
        !out.has_errors(),
        "unexpected errors:\n{}",
        out.render_diagnostics_plain()
    );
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
    assert_eq!(oob_jit.call_i64("RunOob"), 1);
}

// ============================================================================
// 4. F7 — Go-Style Variadic Functions In-Process JIT Tests
// ============================================================================

#[test]
fn exec_variadic_functions_methods_closures_and_spread() {
    let prog = jit!(
        r#"
            package main

            type Empty struct {}

            type Acc struct {
                Base int
            }

            impl Acc {
                fn AddVal(self, nums ...int) int {
                    total := self.Base
                    for _, n := range nums {
                        total += n
                    }
                    return total
                }

                fn AddPtr(*self, scale int, nums ...int) int {
                    for _, n := range nums {
                        self.Base += n * scale
                    }
                    return self.Base
                }
            }

            fn Sum(nums ...int) int {
                total := 0
                for _, n := range nums {
                    total += n
                }
                return total
            }

            fn Tagged(prefix string, mult int, nums ...int) (string, int) {
                total := 0
                for _, n := range nums {
                    total += n * mult
                }
                return (prefix, total)
            }

            fn MutateFirst(nums ...int) {
                if len(nums) > 0 {
                    nums[0] = 777
                }
            }

            fn Bump(p *int) int {
                *p += 1
                return *p
            }

            fn GetSliceAndBump(p *int) []int {
                *p += 10
                return []int{*p, *p + 1}
            }

            fn Weighted(first int, rest ...int) int {
                s := first * 1000
                for i, v := range rest {
                    s += v * (i + 1)
                }
                return s
            }

            fn ApplyVar(f fn(int, ...int) int) int {
                xs := []int{5, 6}
                return f(1, 2, 3) + f(2) + f(3, xs...)
            }

            fn Pack[T](items ...T) []T {
                return items
            }

            fn CountUnits(us ...()) int {
                return len(us)
            }

            fn CountEmpties(es ...Empty) int {
                return len(es)
            }

            fn Run() int {
                // 1. 0, 1, K args, and spread
                if Sum() != 0 { return -1 }
                if Sum(7) != 7 { return -2 }
                if Sum(1, 2, 3, 4) != 10 { return -3 }
                xs := []int{10, 20, 30}
                if Sum(xs...) != 60 { return -4 }

                // 2. Fixed + variadic + tuple destructuring
                p1, s1 := Tagged("zero", 3)
                p2, s2 := Tagged("many", 2, 1, 2, 3)
                p3, s3 := Tagged("spread", 10, xs...)
                if p1 != "zero" || s1 != 0 { return -5 }
                if p2 != "many" || s2 != 12 { return -6 }
                if p3 != "spread" || s3 != 600 { return -7 }

                // 3. Zero-copy spread mutation proof
                shared := []int{1, 2, 3}
                MutateFirst(shared...)
                if shared[0] != 777 { return -8 }

                // 4. Evaluation order:
                // Sum(x, Bump(&x), x) with x=1 => [1, 2, 2] => 5
                ex := 1
                if Sum(ex, Bump(&ex), ex) != 5 { return -9 }
                // Weighted(fx, Bump(&fx)) with fx=1 => first=1 (snapshotted!), rest=[2] => 1002
                fx := 1
                if Weighted(fx, Bump(&fx)) != 1002 { return -10 }
                // Weighted(gx, GetSliceAndBump(&gx)...) with gx=2 => first=2, rest=[12, 13] => 2000 + 12 + 26 = 2038
                gx := 2
                if Weighted(gx, GetSliceAndBump(&gx)...) != 2038 { return -11 }

                // 5. Inherent variadic methods (`self` and `*self`)
                acc := Acc{Base: 100}
                if acc.AddVal() != 100 { return -12 }
                if acc.AddVal(1, 2, 3) != 106 { return -13 }
                if acc.AddVal(xs...) != 160 { return -14 }
                if acc.AddPtr(2, 5, 10) != 130 { return -15 }
                if acc.AddPtr(1, xs...) != 190 { return -16 }

                // 6. First-class variadic fn values, variadic fn(...) type, variadic closures,
                //    and instantiated generic variadic fn value!
                fsum := Sum
                if fsum() != 0 || fsum(4, 5) != 9 || fsum(xs...) != 60 { return -17 }

                bias := 10
                vclos := fn(head int, tail ...int) int {
                    t := bias + head
                    for _, v := range tail {
                        t += v
                    }
                    return t
                }
                if vclos(5) != 15 || vclos(5, 1, 2) != 18 || vclos(5, xs...) != 75 { return -18 }

                // Pass variadic closure as `fn(int, ...int) int`
                // f(1,2,3)=16, f(2)=12, f(3,5,6)=24 => 52
                if ApplyVar(vclos) != 52 { return -19 }

                // Instantiated generic variadic fn value
                pack_int := Pack[int]
                p_empty := pack_int()
                p_vals := pack_int(8, 9)
                p_spread := pack_int(xs...)
                if len(p_empty) != 0 || len(p_vals) != 2 || p_vals[1] != 9 || len(p_spread) != 3 {
                    return -20
                }

                // 7. ZST variadics (`...()` and `...Empty`)
                us := [](){(), ()}
                es := []Empty{Empty{}, Empty{}, Empty{}}
                if CountUnits() != 0 || CountUnits((), (), ()) != 3 || CountUnits(us...) != 2 {
                    return -21
                }
                if CountEmpties() != 0 || CountEmpties(Empty{}) != 1 || CountEmpties(es...) != 3 {
                    return -22
                }

                return 1
            }
        "#
    );
    assert_eq!(prog.call_i64("Run"), 1);
}

#[test]
fn exec_variadic_cross_package() {
    let prog = jit_packages!([
        "mathx/var.mink" => r#"
            package mathx

            type Calc struct {
                Offset int
            }

            impl Calc {
                fn Sum(self, nums ...int) int {
                    t := self.Offset
                    for _, n := range nums {
                        t += n
                    }
                    return t
                }
            }

            fn JoinSum(base int, nums ...int) int {
                t := base
                for _, n := range nums {
                    t += n
                }
                return t
            }
        "#,
        "main.mink" => r#"
            package main

            import "mathx"

            fn Run() int {
                xs := []int{10, 20}
                c := mathx.Calc{Offset: 100}
                a := mathx.JoinSum(5)
                b := mathx.JoinSum(5, 1, 2, 3)
                d := mathx.JoinSum(5, xs...)
                e := c.Sum(1, 2) + c.Sum(xs...)
                // 5 + 11 + 35 + 103 + 130 = 284
                return a + b + d + e
            }
        "#
    ]);
    assert_eq!(prog.call_i64("Run"), 284);
}

#[test]
fn exec_variadic_generics_interfaces_go_defer_and_gc() {
    let prog = jit!(
        r#"
            package main

            type Stringer interface {
                fn Str(self) string
            }

            type Dog struct {
                Name string
            }

            type Cat struct {
                Name string
            }

            impl Stringer for Dog {
                fn Str(self) string { return "dog:" + self.Name }
            }

            impl Stringer for Cat {
                fn Str(self) string { return "cat:" + self.Name }
            }

            type Adder interface {
                fn AddAll(self, nums ...int) int
                fn DoubleAdd(self, nums ...int) int {
                    return self.AddAll(nums...) * 2
                }
            }

            type Counter struct {
                Base int
            }

            impl Adder for Counter {
                fn AddAll(self, nums ...int) int {
                    t := self.Base
                    for _, n := range nums {
                        t += n
                    }
                    return t
                }
            }

            // Non-object-safe interface with `...Self` variadic param (valid for static `[T Combiner]`)
            type Combiner interface {
                fn Combine(self, others ...Self) int
            }

            type Num struct {
                V int
            }

            impl Combiner for Num {
                fn Combine(self, others ...Num) int {
                    t := self.V
                    for _, o := range others {
                        t += o.V
                    }
                    return t
                }
            }

            fn CombineStatic[T Combiner](head T, a T, b T) int {
                return head.Combine(a, b)
            }

            fn Collect[T](first T, rest ...T) []T {
                out := []T{first}
                for _, item := range rest {
                    out = append(out, item)
                }
                return out
            }

            fn Pack[T](items ...T) []T {
                return items
            }

            type Bag[T] struct {
                Items []T
            }

            impl[T] Bag[T] {
                fn PushAll(*self, more ...T) int {
                    for _, item := range more {
                        self.Items = append(self.Items, item)
                    }
                    return len(self.Items)
                }
            }

            fn PushViaGeneric[U](b *Bag[U], a U, c U) int {
                return b.PushAll(a, c)
            }

            fn AddViaBound[T Adder](a T, xs []int) int {
                return a.AddAll() + a.AddAll(1, 2) + a.AddAll(xs...) + a.DoubleAdd(3, 4)
            }

            fn ConcatAll(items ...Stringer) string {
                out := ""
                for i, it := range items {
                    if i > 0 {
                        out += ","
                    }
                    out += it.Str()
                }
                return out
            }

            fn RecordDefer(log *[]int, nums ...int) {
                s := 0
                for _, n := range nums {
                    s += n
                }
                *log = append(*log, s)
            }

            type DeferLogger interface {
                fn Push(self, log *[]int, nums ...int)
            }

            type TagLogger struct {
                Tag int
            }

            impl DeferLogger for TagLogger {
                fn Push(self, log *[]int, nums ...int) {
                    s := self.Tag
                    for _, n := range nums {
                        s += n
                    }
                    *log = append(*log, s)
                }
            }

            fn DeferVariadicTest() int {
                log := []int{}
                inner := fn(out *[]int) {
                    x := 10
                    xs := []int{100, 200}
                    var dl DeferLogger = TagLogger{Tag: 1000}
                    f := RecordDefer
                    defer RecordDefer(out, x, x + 1)
                    defer RecordDefer(out)
                    defer RecordDefer(out, xs...)
                    defer dl.Push(out, 5, 6)
                    defer f(out, 7, 8)
                    x = 999
                }
                inner(&log)
                // LIFO order:
                // 1. f(out, 7, 8) -> 15
                // 2. dl.Push(out, 5, 6) -> 1011
                // 3. RecordDefer(out, xs...) -> 300
                // 4. RecordDefer(out) -> 0
                // 5. RecordDefer(out, 10, 11) -> 21 (eagerly packed BEFORE x=999!)
                if len(log) != 5 { return -1 }
                if log[0] != 15 || log[1] != 1011 || log[2] != 300 || log[3] != 0 || log[4] != 21 {
                    return -2
                }
                return 1
            }

            fn SendSum(ch chan int, nums ...int) {
                s := 0
                for _, n := range nums {
                    s += n
                }
                ch <- s
            }

            type GoSender interface {
                fn Send(self, ch chan int, nums ...int)
            }

            type BiasSender struct {
                Bias int
            }

            impl GoSender for BiasSender {
                fn Send(self, ch chan int, nums ...int) {
                    s := self.Bias
                    for _, n := range nums {
                        s += n
                    }
                    ch <- s
                }
            }

            fn GoVariadicTest() int {
                ch := make(chan int, 8)
                xs := []int{100, 200}
                var gs GoSender = BiasSender{Bias: 1000}
                f := SendSum

                go SendSum(ch, 10, 20, 30)
                go SendSum(ch)
                go SendSum(ch, xs...)
                go gs.Send(ch, 4, 5)
                go f(ch, 7, 8)

                total := 0
                for i := 0; i < 5; i += 1 {
                    match <-ch {
                        Some(v) => { total += v }
                        None => {}
                    }
                }
                // 60 + 0 + 300 + 1009 + 15 = 1384
                return total
            }

            fn KeepPtrs(ps ...*int) []*int {
                return ps
            }

            fn MakeEscapedPtrs() []*int {
                a := 111
                b := 222
                return KeepPtrs(&a, &b)
            }

            fn Run() int {
                // 1. Generic variadics: inferred, explicit, spread, return-type inferred 0-arg
                c1 := Collect(1, 2, 3)
                c2 := Collect[int](9)
                xs := []int{4, 5}
                c3 := Collect(1, xs...)
                var empty_ints []int = Pack()
                p_strs := Pack("a", "b")
                if len(c1) != 3 || c1[2] != 3 { return -1 }
                if len(c2) != 1 || c2[0] != 9 { return -2 }
                if len(c3) != 3 || c3[1] != 4 || c3[2] != 5 { return -3 }
                if len(empty_ints) != 0 { return -4 }
                if len(p_strs) != 2 || p_strs[0] != "a" || p_strs[1] != "b" { return -5 }

                // Generic impl[T] variadic method called directly and from a generic caller
                bag := Bag[int]{Items: []int{1}}
                if bag.PushAll() != 1 { return -19 }
                if PushViaGeneric(&bag, 2, 3) != 3 { return -20 }
                if bag.PushAll(xs...) != 5 || bag.Items[4] != 5 { return -21 }

                // 2. Static interface bound (`[T Adder]` including default method + `[T Combiner]` `...Self`)
                ctr := Counter{Base: 10}
                // 10 + 13 + 19 + 34 = 76
                if AddViaBound(ctr, xs) != 76 { return -6 }
                if CombineStatic(Num{V: 1}, Num{V: 2}, Num{V: 3}) != 6 { return -7 }

                // 3. Dynamic fat-pointer interface variadic method (0, K, spread)
                var dyn_adder Adder = Counter{Base: 5}
                if dyn_adder.AddAll() != 5 { return -8 }
                if dyn_adder.AddAll(1, 2, 3) != 11 { return -9 }
                if dyn_adder.AddAll(xs...) != 14 { return -10 }
                if dyn_adder.DoubleAdd(2, 3) != 20 { return -11 }

                // 4. Interface-typed variadic elements (`...Stringer` with mixed Dog/Cat)
                joined := ConcatAll(Dog{Name: "rex"}, Cat{Name: "luna"})
                if joined != "dog:rex,cat:luna" { return -12 }
                if ConcatAll() != "" { return -13 }

                // 5. `defer` variadic (direct, 0-arg, spread, dynamic interface, indirect fn)
                if DeferVariadicTest() != 1 { return -14 }

                // 6. `go` variadic (direct, 0-arg, spread, dynamic interface, indirect fn)
                if GoVariadicTest() != 1384 { return -15 }

                // 7. Escape analysis for packed variadic pointers + GC stress
                ptrs := MakeEscapedPtrs()
                gc()
                if len(ptrs) != 2 || *(ptrs[0]) != 111 || *(ptrs[1]) != 222 { return -16 }

                // GC stress packing strings & interfaces + parallel swaps
                sA, sB := "one", "two"
                for iter := 0; iter < 50; iter += 1 {
                    sA, sB = sB, sA
                    packed := Pack(sA + "!", sB + "?", ConcatAll(Dog{Name: sA}, Cat{Name: sB}))
                    if iter % 10 == 0 {
                        gc()
                    }
                    if len(packed) != 3 { return -17 }
                }
                if sA != "one" || sB != "two" { return -18 }

                return 1
            }
        "#
    );
    assert_eq!(prog.call_i64("Run"), 1);
}

#[test]
fn exec_variadic_eval_order_snapshots_receivers_callees_and_fixed_args() {
    let prog = jit!(
        r#"
            package main

            type Box struct {
                V int
            }

            impl Box {
                fn AddVal(self, nums ...int) int {
                    t := self.V * 100
                    for _, n := range nums {
                        t += n
                    }
                    return t
                }

                fn AddValFixed(self, fixed int, nums ...int) int {
                    t := self.V * 10000 + fixed * 100
                    for _, n := range nums {
                        t += n
                    }
                    return t
                }

                fn AddPtr(*self, nums ...int) int {
                    t := self.V * 100
                    for _, n := range nums {
                        t += n
                    }
                    return t
                }

                fn RecordVal(self, out *int, nums ...int) {
                    t := self.V * 100
                    for _, n := range nums {
                        t += n
                    }
                    *out = t
                }

                fn SendVal(self, ch chan int, nums ...int) {
                    t := self.V * 100
                    for _, n := range nums {
                        t += n
                    }
                    ch <- t
                }
            }

            type Adder interface {
                fn AddAll(self, nums ...int) int
                fn DoubleAll(self, nums ...int) int {
                    return self.AddAll(nums...) * 2
                }
                fn RecordAll(self, out *int, nums ...int)
                fn SendAll(self, ch chan int, nums ...int)
            }

            impl Adder for Box {
                fn AddAll(self, nums ...int) int {
                    t := self.V * 100
                    for _, n := range nums {
                        t += n
                    }
                    return t
                }

                fn RecordAll(self, out *int, nums ...int) {
                    t := self.V * 100
                    for _, n := range nums {
                        t += n
                    }
                    *out = t
                }

                fn SendAll(self, ch chan int, nums ...int) {
                    t := self.V * 100
                    for _, n := range nums {
                        t += n
                    }
                    ch <- t
                }
            }

            fn Bump(p *int) int {
                *p += 1
                return *p
            }

            fn SliceAndBump(p *int) []int {
                *p += 1
                return []int{*p, *p + 1}
            }

            fn SwapAdder(ad *Adder, next Adder) int {
                *ad = next
                return 7
            }

            fn SwapBoxPtr(pp **Box, next *Box) int {
                *pp = next
                return 3
            }

            fn SwapBox[T](p *T, next T) int {
                *p = next
                return 4
            }

            fn CallBound[T Adder](a T, other T) int {
                return a.AddAll(SwapBox(&a, other))
            }

            fn CallBoundDefault[T Adder](a T, other T) int {
                return a.DoubleAll(SwapBox(&a, other))
            }

            fn Sum100(nums ...int) int {
                t := 100
                for _, n := range nums {
                    t += n
                }
                return t
            }

            fn Sum900(nums ...int) int {
                t := 900
                for _, n := range nums {
                    t += n
                }
                return t
            }

            fn SwapFn(fp *fn(...int) int, next fn(...int) int) int {
                *fp = next
                return 5
            }

            fn Record100(out *int, nums ...int) {
                t := 100
                for _, n := range nums {
                    t += n
                }
                *out = t
            }

            fn Record900(out *int, nums ...int) {
                t := 900
                for _, n := range nums {
                    t += n
                }
                *out = t
            }

            fn SwapDeferFn(fp *fn(*int, ...int), next fn(*int, ...int)) int {
                *fp = next
                return 5
            }

            fn Send100(ch chan int, nums ...int) {
                t := 100
                for _, n := range nums {
                    t += n
                }
                ch <- t
            }

            fn Send900(ch chan int, nums ...int) {
                t := 900
                for _, n := range nums {
                    t += n
                }
                ch <- t
            }

            fn SwapGoFn(fp *fn(chan int, ...int), next fn(chan int, ...int)) int {
                *fp = next
                return 5
            }

            fn Tagged2(a int, b int, rest ...int) int {
                s := a * 1000 + b * 10
                for _, v := range rest {
                    s += v
                }
                return s
            }

            fn RecvInt(ch chan int) int {
                match <-ch {
                    Some(v) => { return v }
                    None => { return -1 }
                }
            }

            fn TestDeferMethod(out *int) {
                b := Box{V: 1}
                defer b.RecordVal(out, Bump(&b.V))
                b.V = 99
            }

            fn TestDeferIndirect(out *int) {
                f := Record100
                defer f(out, SwapDeferFn(&f, Record900))
            }

            fn TestDeferDynamic(out *int) {
                var ad Adder = Box{V: 1}
                defer ad.RecordAll(out, SwapAdder(&ad, Box{V: 9}))
            }

            fn Run() int {
                // 1. Direct value receiver + variadic side effect
                b1 := Box{V: 1}
                if b1.AddVal(Bump(&b1.V)) != 102 || b1.V != 2 { return -1 }

                // 2. Direct value receiver + spread side effect
                b2 := Box{V: 1}
                if b2.AddVal(SliceAndBump(&b2.V)...) != 105 || b2.V != 2 { return -2 }

                // 3. Direct value receiver + fixed arg + variadic side effects (and 0-variadic fixed arg)
                b3 := Box{V: 1}
                x3 := 3
                if b3.AddValFixed(x3, Bump(&b3.V), Bump(&x3)) != 10306 || b3.V != 2 || x3 != 4 {
                    return -3
                }
                b3z := Box{V: 1}
                if b3z.AddValFixed(Bump(&b3z.V)) != 10200 || b3z.V != 2 { return -30 }

                // 4. AutoDeref value receiver (`p.AddVal(...)`)
                b4 := Box{V: 1}
                p4 := &b4
                if p4.AddVal(Bump(&b4.V)) != 102 || b4.V != 2 { return -4 }
                b4a, b4b := Box{V: 1}, Box{V: 9}
                p4swap := &b4a
                if p4swap.AddVal(SwapBoxPtr(&p4swap, &b4b)) != 103 || p4swap.V != 9 { return -40 }

                // 5. PassDirect pointer receiver (`p.AddPtr(...)`)
                b5a, b5b := Box{V: 1}, Box{V: 9}
                p5 := &b5a
                if p5.AddPtr(SwapBoxPtr(&p5, &b5b)) != 103 || p5.V != 9 { return -5 }

                // 6. Static `[T Adder]` bound receiver (required + default variadic method)
                if CallBound(Box{V: 1}, Box{V: 9}) != 104 { return -6 }
                if CallBoundDefault(Box{V: 1}, Box{V: 9}) != 208 { return -60 }

                // 7. Dynamic interface receiver (direct + AutoDeref + default method)
                var ad7 Adder = Box{V: 1}
                if ad7.AddAll(SwapAdder(&ad7, Box{V: 9})) != 107 || ad7.AddAll() != 900 {
                    return -7
                }
                var ad7p Adder = Box{V: 1}
                pad7 := &ad7p
                if pad7.DoubleAll(SwapAdder(pad7, Box{V: 9})) != 214 || ad7p.AddAll() != 900 {
                    return -70
                }

                // 8. Indirect variadic function value
                f8 := Sum100
                if f8(SwapFn(&f8, Sum900)) != 105 || f8(1) != 901 { return -8 }

                // 9. `defer` direct method, indirect variadic fn, and dynamic interface method
                out9m := 0
                TestDeferMethod(&out9m)
                if out9m != 102 { return -9 }

                out9f := 0
                TestDeferIndirect(&out9f)
                if out9f != 105 { return -91 }

                out9d := 0
                TestDeferDynamic(&out9d)
                if out9d != 107 { return -92 }

                // 10. `go` direct method and dynamic interface method
                ch10 := make(chan int, 1)
                b10 := Box{V: 1}
                go b10.SendVal(ch10, Bump(&b10.V))
                if RecvInt(ch10) != 102 || b10.V != 2 { return -10 }

                ch10d := make(chan int, 1)
                var ad10 Adder = Box{V: 1}
                go ad10.SendAll(ch10d, SwapAdder(&ad10, Box{V: 9}))
                if RecvInt(ch10d) != 107 || ad10.AddAll() != 900 { return -101 }

                // 11. `go` indirect variadic fn
                ch11 := make(chan int, 1)
                f11 := Send100
                go f11(ch11, SwapGoFn(&f11, Send900))
                if RecvInt(ch11) != 105 { return -11 }

                // 12. Variadic fn with >=2 fixed args and 0 variadic args vs non-empty variadic args
                x12 := 1
                if Tagged2(x12, Bump(&x12)) != 1020 || x12 != 2 { return -12 }
                y12 := 1
                if Tagged2(y12, Bump(&y12), y12) != 1022 || y12 != 2 { return -121 }
                z12 := 1
                if Tagged2(z12, (fn() int { z12 += 1; return z12 })()) != 1020 || z12 != 2 {
                    return -122
                }

                return 1
            }
        "#
    );
    assert_eq!(prog.call_i64("Run"), 1);
}

// ============================================================================
// 5. Cross-Feature Integration, Macros & SoA Layout Guard
// ============================================================================

#[test]
fn exec_m1c_cross_feature_and_macros() {
    // Hard constraint verification: 0 bytes added to SoA `StmtKind` / `ExprKind` enums.
    assert!(
        size_of::<mink_ast::StmtKind>() <= 52,
        "StmtKind bloated to {} bytes",
        size_of::<mink_ast::StmtKind>()
    );
    assert!(
        size_of::<mink_ast::ExprKind>() <= 56,
        "ExprKind bloated to {} bytes",
        size_of::<mink_ast::ExprKind>()
    );

    let prog = jit!(
        r#"
            package main

            macro GenSlice() Ast {
                return ast_parse_expr("[]int{10, 20, 30}")
            }

            macro SwapStmt(a Ast, b Ast) Ast {
                return ast_parse_stmt(ast_splice(a) + ", " + ast_splice(b) + " = " + ast_splice(b) + ", " + ast_splice(a))
            }

            macro HygienicSameNameMultiDecl(res Ast, caller_var Ast) Ast {
                // Both LHS bindings are named `tmp`, with DIFFERENT `SyntaxContext`s!
                return ast_parse_stmt(
                    ast_splice(caller_var) + ", tmp := (" + ast_splice(caller_var) + " + 10, 88)\n" +
                    ast_splice(res) + " = " + ast_splice(caller_var) + " + tmp",
                )
            }

            macro HygienicLoopBreak(out Ast) Ast {
                // Uses label `outer` in MACRO SyntaxContext inside caller's `outer:` loop!
                return ast_parse_stmt(
                    "outer: for k := 0; k < 5; k += 1 {\n" +
                    "  if k == 2 { break outer }\n" +
                    "  " + ast_splice(out) + " += 1\n" +
                    "}",
                )
            }

            macro WrapSpread(expr Ast) Ast {
                // Uses `ast_splice` twice to exercise `clone_expr` on `ExprKind::Spread` / inner exprs.
                return ast_parse_expr("Sum(" + ast_splice(expr) + "...) + Sum(" + ast_splice(expr) + "...)")
            }

            fn Sum(nums ...int) int {
                t := 0
                for _, n := range nums {
                    t += n
                }
                return t
            }

            fn SumAndCount(nums ...int) (int, int) {
                t := 0
                for _, n := range nums {
                    t += n
                }
                return (t, len(nums))
            }

            fn Run() int {
                // 1. Macro expansion inside spread call + WrapSpread cloning
                m1 := Sum(GenSlice!()...)
                if m1 != 60 { return -1 }

                base := []int{1, 2, 3}
                if WrapSpread!(base) != 12 { return -2 }

                // 2. Macro generating MultiAssign + per-binding hygienic MultiShortVarDecl
                x, y := 10, 20
                SwapStmt!(x, y)
                if x != 20 || y != 10 { return -3 }

                tmp := 5
                res := 0
                HygienicSameNameMultiDecl!(res, tmp)
                // Caller's `tmp` MUST remain 5, while `res` = (5 + 10) + 88 = 103!
                if res != 103 || tmp != 5 { return -4 }

                // 3. Macro generating hygienic labeled loop `outer:` nested inside caller's `outer:`!
                hyg_hits := 0
                outer: for round := 0; round < 3; round += 1 {
                    HygienicLoopBreak!(hyg_hits)
                    if round == 1 {
                        break outer
                    }
                }
                // round=0 -> +2, round=1 -> +2 then break outer => hyg_hits == 4!
                if hyg_hits != 4 { return -5 }

                // 4. Combined F14 + F6 + F7: labeled 3-clause multi-init/post `for` +
                //    tuple destructuring from variadic helper + parallel swap + labeled jumps
                arr := []int{1, 2, 3, 4, 5, 6}
                acc := 0
                outer: for i, j := 0, len(arr) - 1; i < j; i, j = i + 1, j - 1 {
                    s, cnt := SumAndCount(arr[i], arr[j])
                    arr[i], arr[j] = arr[j], arr[i]
                    for step := 0; step < cnt; step += 1 {
                        if i == 1 && step == 1 {
                            continue outer
                        }
                        acc += s
                    }
                }
                // i=0,j=5: s=7, cnt=2 -> acc += 14 (swapped 6..1)
                // i=1,j=4: s=7, cnt=2 -> step=0 acc += 7, step=1 continue outer -> acc=21
                // i=2,j=3: s=7, cnt=2 -> acc += 14 -> acc=35
                if acc != 35 { return -6 }
                if arr[0] != 6 || arr[1] != 5 || arr[2] != 4 || arr[3] != 3 || arr[4] != 2 || arr[5] != 1 {
                    return -7
                }

                return 1
            }
        "#
    );
    assert_eq!(prog.call_i64("Run"), 1);
}

// ============================================================================
// 6. In-Process AOT ELF Link Smoke Test (NEVER executes the binary)
// ============================================================================

#[test]
fn aot_links_m1c_labeled_loops_multi_assign_and_variadics() {
    let obj_bytes = compile_aot_object!(
        r#"
            package main

            import "std/fmt"

            type Adder interface {
                fn Add(self, nums ...int) int
            }

            type Box struct {
                Base int
            }

            impl Adder for Box {
                fn Add(self, nums ...int) int {
                    t := self.Base
                    for _, n := range nums {
                        t += n
                    }
                    return t
                }
            }

            fn Collect[T](first T, rest ...T) []T {
                out := []T{first}
                for _, item := range rest {
                    out = append(out, item)
                }
                return out
            }

            fn Pair(a int, b int) (int, int) {
                return (b, a)
            }

            fn Notify(ch chan int, nums ...int) {
                s := 0
                for _, n := range nums {
                    s += n
                }
                ch <- s
            }

            fn main() {
                a, b := Pair(1, 2)
                a, b = b, a
                xs := Collect(a, b, 3)
                var ad Adder = Box{Base: 10}
                total := ad.Add(xs...)
                m := map[string]int{"x": 0, "y": 0}
                m["x"], m["y"] = a, b
                outer: for i, j := 0, len(xs) - 1; i < j; i, j = i + 1, j - 1 {
                    for _, v := range xs {
                        if v == 2 {
                            continue outer
                        }
                        if v == 3 {
                            break outer
                        }
                        total += v
                    }
                }
                ch := make(chan int, 1)
                defer fmt.Println("done", total)
                go Notify(ch, 10, 20)
                _ = <-ch
            }
        "#
    );
    assert!(obj_bytes.len() > 256);

    let rt_lib = mink_codegen::find_runtime_staticlib()
        .expect("libmink_rt.a should exist; build with `cargo build -p mink-rt`");
    let exe_path = unique_temp_path("m1c_bin");
    let link_res = mink_codegen::link_executable(&obj_bytes, &exe_path, &rt_lib);
    assert!(
        link_res.is_ok(),
        "linking M1c executable failed: {:?}",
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
