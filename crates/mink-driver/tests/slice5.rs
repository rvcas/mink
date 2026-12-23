use mink_test_support::{
    compile_aot_object_packages, jit, jit_packages, snapshot_ast, snapshot_clif, snapshot_diag,
    snapshot_diag_packages, snapshot_mir,
};

#[test]
fn ast_packages_strings_slices_maps_and_range() {
    snapshot_ast!(
        "ast_packages_strings_slices_maps_and_range",
        r#"
        package main

        import "math"
        import (
            "util"
            g "geom"
        )

        fn Demo(xs []int, m map[string]int) string {
            s := "hello\n"
            buf := make([]int, 4)
            sub := xs[1:3]
            scores := map[string]int{"a": 1, "b": 2}
            for i, v := range xs {
                xs[i] = v + 1
            }
            return s
        }
    "#
    );
}

#[test]
fn diag_visibility_casing_across_packages() {
    snapshot_diag_packages!("diag_visibility_casing_across_packages", [
        "secret/secret.mink" => r#"
            package secret

            type hidden struct {
                Val int
            }

            type Box struct {
                Public int
                priv int
            }

            impl Box {
                fn internal(*self) int {
                    return self.priv
                }
            }

            type Flag enum {
                On
                off
            }

            fn helper() int {
                return 1
            }
        "#,
        "main.mink" => r#"
            package main

            import "secret"

            fn Bad(b secret.Box, f secret.Flag) int {
                h := secret.hidden{Val: 1}
                x := secret.helper()
                y := b.priv
                z := b.internal()
                match f {
                    secret.Flag.On => { return x + y + z }
                    secret.Flag.off => { return 0 }
                }
            }
        "#,
    ]);
}

#[test]
fn diag_orphan_rule_across_packages() {
    snapshot_diag_packages!("diag_orphan_rule_across_packages", [
        "api/api.mink" => r#"
            package api

            type Show interface {
                fn Score(*self) int
            }
        "#,
        "model/model.mink" => r#"
            package model

            type Item struct {
                Id int
            }
        "#,
        "main.mink" => r#"
            package main

            import "api"
            import "model"

            impl api.Show for model.Item {
                fn Score(*self) int {
                    return self.Id
                }
            }

            impl api.Show for int {
                fn Score(*self) int {
                    return *self
                }
            }
        "#,
    ]);
}

#[test]
fn diag_map_key_and_make_errors() {
    snapshot_diag!(
        "diag_map_key_and_make_errors",
        r#"
        package main

        fn Bad() int {
            m := map[[]int]int{}
            xs := make([]int)
            bad := make(int)
            return 0
        }
    "#
    );
}

#[test]
fn diag_import_cycle() {
    snapshot_diag_packages!("diag_import_cycle", [
        "a/a.mink" => r#"
            package a
            import "b"
            fn A() int { return 1 }
        "#,
        "b/b.mink" => r#"
            package b
            import "a"
            fn B() int { return 2 }
        "#,
        "main.mink" => r#"
            package main
            import "a"
            fn Main() int { return a.A() }
        "#,
    ]);
}

#[test]
fn mir_slices_maps_and_range() {
    snapshot_mir!(
        "mir_slices_maps_and_range",
        r#"
        package main

        fn SumAndLookup(k string) int {
            xs := make([]int, 2)
            xs = append(xs, 10, 20)
            xs[0] = 15
            total := 0
            for i, v := range xs {
                total = total + i + v
            }
            m := map[string]int{"x": total}
            match m[k] {
                Some(v) => { return v }
                None => { return 0 }
            }
        }
    "#
    );
}

#[test]
fn clif_string_and_map_lookup() {
    snapshot_clif!(
        "clif_string_and_map_lookup",
        r#"
        package main

        fn Check(a string, b string) int {
            joined := a + b
            m := map[string]int{"ab": 42}
            match m[joined] {
                Some(v) => { return v }
                None => { return 0 }
            }
        }
    "#
    );
}

#[test]
fn exec_strings_concat_eq_index_slice_and_range() {
    let jit = jit!(
        r#"
        package main

        fn TestStrings() int {
            a := "hello"
            b := " world"
            c := a + b
            if len(c) != 11 {
                return -1
            }
            if c != "hello world" {
                return -2
            }
            if c == "hello" {
                return -3
            }

            // Byte indexing & slicing
            sub := c[6:11]
            if sub != "world" {
                return -4
            }
            prefix := c[:5]
            suffix := c[6:]
            if prefix + " " + suffix != c {
                return -5
            }

            // Escapes
            esc := "a\nb\"c"
            if len(esc) != 5 {
                return -6
            }
            if esc[1] != 10 {
                return -7
            }
            if esc[3] != 34 {
                return -8
            }

            // Empty string concat & range over string bytes
            empty := ""
            if len(empty) != 0 || (empty + a) != "hello" {
                return -9
            }

            sum := 0
            for i, ch := range a {
                if ch == 104 {
                    sum = sum + i + 100
                } else {
                    sum = sum + 1
                }
            }
            // 'h' at i=0 gives +100, remaining 4 bytes give +4 => 104
            return sum
        }
    "#
    );

    assert_eq!(jit.call_i64("TestStrings"), 104);
}

#[test]
fn exec_slices_literals_make_append_growth_mutation_subslice_and_range() {
    let jit = jit!(
        r#"
        package main

        fn TestSlices() int {
            // Slice literal & element mutation
            xs := []int{10, 20, 30, 40}
            if len(xs) != 4 || cap(xs) != 4 {
                return -1
            }
            xs[1] = 25
            if xs[0] + xs[1] + xs[2] + xs[3] != 105 {
                return -2
            }

            // Subslice shares backing storage
            sub := xs[1:3]
            if len(sub) != 2 || sub[0] != 25 || sub[1] != 30 {
                return -3
            }
            sub[0] = 99
            if xs[1] != 99 {
                return -4
            }

            // make([]int, cap) starts with len=0, cap=cap (no zero init) and grows on append
            buf := make([]int, 2)
            if len(buf) != 0 || cap(buf) != 2 {
                return -5
            }
            i := 0
            for i < 20 {
                buf = append(buf, i * 2)
                i = i + 1
            }
            if len(buf) != 20 || cap(buf) < 20 {
                return -6
            }

            // Multi-arg append
            buf = append(buf, 100, 200)
            if len(buf) != 22 {
                return -7
            }

            // for i, v := range with continue and break
            total := 0
            for idx, val := range buf {
                if idx == 0 {
                    continue
                }
                if idx == 6 {
                    break
                }
                total = total + idx + val
            }
            // idx = 1..=5, val = 2,4,6,8,10 => sum(idx)=15, sum(val)=30 => 45
            if total != 45 {
                return -8
            }

            // Single-variable range form
            idxSum := 0
            for idx := range xs {
                idxSum = idxSum + idx
            }
            // 0 + 1 + 2 + 3 = 6
            return total + idxSum + buf[20] + buf[21]
        }
    "#
    );

    // 45 + 6 + 100 + 200 = 351
    assert_eq!(jit.call_i64("TestSlices"), 351);
}

#[test]
fn exec_slices_of_structs_and_dynamic_interfaces() {
    let jit = jit!(
        r#"
        package main

        type Point struct {
            X int
            Y int
        }

        type Shape interface {
            fn Area(*self) int
        }

        type Rect struct {
            W int
            H int
        }

        type Square struct {
            Side int
        }

        impl Shape for Rect {
            fn Area(*self) int {
                return self.W * self.H
            }
        }

        impl Shape for Square {
            fn Area(*self) int {
                return self.Side * self.Side
            }
        }

        fn TotalArea(shapes []Shape) int {
            sum := 0
            for _, s := range shapes {
                sum = sum + s.Area()
            }
            return sum
        }

        fn Run() int {
            pts := []Point{Point{X: 1, Y: 2}, Point{X: 3, Y: 4}}
            pts[0].X = 10
            ptSum := pts[0].X + pts[0].Y + pts[1].X + pts[1].Y

            shapes := []Shape{Rect{W: 3, H: 4}, Square{Side: 5}}
            shapes = append(shapes, Rect{W: 2, H: 6})
            return ptSum + TotalArea(shapes)
        }
    "#
    );

    // ptSum = 10 + 2 + 3 + 4 = 19; areas = 12 + 25 + 12 = 49 => 68
    assert_eq!(jit.call_i64("Run"), 68);
}

#[test]
fn exec_maps_option_lookup_try_delete_resize_and_ref_semantics() {
    let jit = jit!(
        r#"
        package main

        type Pair struct {
            A int
            B int
        }

        fn LookupSum(m map[string]int, k1 string, k2 string) Option[int] {
            a := m[k1]?
            b := m[k2]?
            return Some(a + b)
        }

        fn InsertMut(m map[string]int, k string, v int) {
            m[k] = v
        }

        fn TestMaps() int {
            // Map literal with string keys (lookup by newly concatenated string tests value equality)
            scores := map[string]int{"alice": 10, "bob": 20}
            if len(scores) != 2 {
                return -1
            }

            // Reference semantics across function call
            InsertMut(scores, "carol", 30)
            if len(scores) != 3 {
                return -2
            }

            // Overwrite existing key
            scores["alice"] = 15
            if len(scores) != 3 {
                return -3
            }

            // Dynamic string key lookup & ? propagation on Option[int]
            key := "al" + "ice"
            got := 0
            match LookupSum(scores, key, "carol") {
                Some(v) => { got = v }
                None => { return -4 }
            }
            if got != 45 {
                return -5
            }

            // Missing key returns None
            match LookupSum(scores, "alice", "missing") {
                Some(_) => { return -6 }
                None => {}
            }

            // Delete existing + deleting absent key is a no-op
            delete(scores, "bob")
            delete(scores, "nope")
            if len(scores) != 2 {
                return -7
            }
            match scores["bob"] {
                Some(_) => { return -8 }
                None => {}
            }

            // Int-keyed map with struct values + resizing well past initial 8-slot capacity
            big := make(map[int]Pair)
            i := 0
            for i < 30 {
                big[i] = Pair{A: i, B: i * 10}
                i = i + 1
            }
            if len(big) != 30 {
                return -9
            }

            // Delete 10 keys, then verify remaining 20 keys survived resize + tombstones
            i = 0
            for i < 10 {
                delete(big, i * 3)
                i = i + 1
            }
            if len(big) != 20 {
                return -10
            }

            sum := 0
            i = 0
            for i < 30 {
                match big[i] {
                    Some(p) => { sum = sum + p.A + p.B }
                    None => {}
                }
                i = i + 1
            }
            // Sum of 11*i for i in 0..30 = 11*435 = 4785
            // Deleted i = 0,3,6,9,12,15,18,21,24,27 => sum(i)=135 => 11*135 = 1485
            // Remaining = 4785 - 1485 = 3300
            return got + sum
        }
    "#
    );

    // 45 + 3300 = 3345
    assert_eq!(jit.call_i64("TestMaps"), 3345);
}

#[test]
fn exec_directory_packages_imports_aliases_generics_and_local_impl() {
    let jit = jit_packages!([
        "math/helper.mink" => r#"
            package math

            fn scale(x int) int {
                return x * 2
            }
        "#,
        "math/ops.mink" => r#"
            package math

            fn AddScaled(a int, b int) int {
                return scale(a) + scale(b)
            }

            fn Id[T](x T) T {
                return x
            }
        "#,
        "geom/shapes.mink" => r#"
            package geom

            type Rect struct {
                W int
                H int
            }

            impl Rect {
                fn Area(*self) int {
                    return self.W * self.H
                }
            }

            type Color enum {
                Red
                Green(int)
            }
        "#,
        "main.mink" => r#"
            package main

            import "math"
            import g "geom"

            type Measure interface {
                fn Score(*self) int
            }

            // Local interface implemented for imported struct: allowed by orphan rule!
            impl Measure for g.Rect {
                fn Score(*self) int {
                    return self.Area() + 1
                }
            }

            fn ScoreOf(m Measure) int {
                return m.Score()
            }

            fn Run() int {
                r := g.Rect{W: 4, H: 5}
                s := ScoreOf(r)
                scaled := math.AddScaled(3, 4)
                echoed := math.Id[int](100)
                c := g.Color.Green(7)
                bonus := 0
                match c {
                    g.Color.Red => { bonus = 1 }
                    g.Color.Green(n) => { bonus = n }
                }
                return s + scaled + echoed + bonus
            }
        "#,
    ]);

    // s = 20 + 1 = 21; scaled = 6 + 8 = 14; echoed = 100; bonus = 7 => 142
    assert_eq!(jit.call_i64("Run"), 142);
}

#[test]
fn aot_emits_valid_object_for_packages_strings_slices_and_maps() {
    let bytes = compile_aot_object_packages!([
        "util/util.mink" => r#"
            package util

            fn Greet(name string) string {
                return "hi " + name
            }
        "#,
        "main.mink" => r#"
            package main

            import "util"

            fn Main() int {
                msg := util.Greet("mink")
                xs := []int{1, 2, 3}
                xs = append(xs, len(msg))
                m := map[string]int{msg: xs[3]}
                total := 0
                for _, v := range xs {
                    total = total + v
                }
                match m[msg] {
                    Some(n) => { return total + n }
                    None => { return total }
                }
            }
        "#,
    ]);

    assert!(bytes.len() > 256, "object file unexpectedly small");
    assert_eq!(&bytes[..4], b"\x7fELF", "expected valid ELF object header");
}
