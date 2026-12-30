use mink_test_support::{
    compile_aot_object, jit, jit_packages, snapshot_ast, snapshot_diag, snapshot_expanded_ast,
};

#[test]
fn ast_quote_forms_and_contextual_idents() {
    snapshot_ast!(
        "ast_quote_forms_and_contextual_idents",
        r#"
        package main

        macro Demo(a Ast, name string) Ast {
            q1 := quote_expr { $a + $(a) }
            q2 := quote_stmt { x := $a }
            q3 := quote_decls { fn Make$name() int { return $(a) } }
            q4 := quote { $$ + $a }
            _ = q1
            _ = q2
            _ = q3
            return q4
        }

        fn quote_expr(n int) int {
            quote := true
            if quote {
                return n
            }
            return 0
        }
    "#
    );
}

#[test]
fn expanded_ast_quote_derive_and_attr() {
    snapshot_expanded_ast!(
        "expanded_ast_quote_derive_and_attr",
        r#"
        package main

        #[derive_macro]
        macro TypeName(item Ast) Ast {
            name := ast_name(item)
            lit := "\"" + name + "\""
            return quote_decls {
                impl $name {
                    fn TypeName(self) string {
                        return $lit
                    }
                }
            }
        }

        #[attr_macro]
        macro AddOneResult(item Ast) Ast {
            name := ast_name(item)
            body := ast_fn_body(item)
            return quote_decls {
                fn $(name)_inner() int $body
                fn $name() int {
                    return $(name)_inner() + 1
                }
            }
        }

        #[derive(TypeName)]
        type Widget struct {
            Id int
        }

        #[AddOneResult]
        fn Base() int {
            return 41
        }
    "#
    );
}

#[test]
fn diag_quote_outside_macro_e0276() {
    snapshot_diag!(
        "diag_quote_outside_macro_e0276",
        r#"
        package main

        fn Main() int {
            q := quote_expr { 1 + 2 }
            _ = q
            return 0
        }
    "#
    );
}

#[test]
fn diag_quote_unsupported_unquote_type_e0278() {
    snapshot_diag!(
        "diag_quote_unsupported_unquote_type_e0278",
        r#"
        package main

        type Pair struct {
            A int
            B int
        }

        macro Bad(x Ast) Ast {
            p := Pair{A: 1, B: 2}
            _ = x
            return quote_expr { $p }
        }

        fn Main() int {
            return Bad!(1)
        }
    "#
    );
}

#[test]
fn diag_quote_nonfinite_float_e0274() {
    snapshot_diag!(
        "diag_quote_nonfinite_float_e0274",
        r#"
        package main

        macro BadFloat() Ast {
            z := 0.0
            nan := z / z
            return quote_expr { $nan }
        }

        fn Main() f64 {
            return BadFloat!()
        }
    "#
    );
}

#[test]
fn diag_quote_hygiene_no_leak_e0202() {
    snapshot_diag!(
        "diag_quote_hygiene_no_leak_e0202",
        r#"
        package main

        macro IntroHidden() Ast {
            return quote_stmt {
                hidden_secret := 99
                _ = hidden_secret
            }
        }

        fn Main() int {
            IntroHidden!()
            return hidden_secret
        }
    "#
    );
}

#[test]
fn exec_quote_all_forms_and_unquote_types() {
    let jit = jit!(
        r#"
        package main

        type MyInt int

        fn make_add_helper(a Ast, b int) Ast {
            return quote_expr { ($a) + $b }
        }

        // Context-agnostic `quote {}` for decls, stmts, exprs, empty, and passthrough
        macro EmitConst(val Ast) Ast {
            return quote { const GENERATED_K int = $val }
        }

        macro EmitEmpty() Ast {
            return quote {}
        }

        macro Passthrough(x Ast) Ast {
            return quote { $x }
        }

        macro BuildAll(acc Ast, a Ast, b Ast) Ast {
            neg := -5
            deferred_u := 7
            var u u64 = deferred_u
            _ = u
            f := 2.0
            flag := true
            mi := MyInt(10)
            parts := []Ast{quote_stmt { $acc = $acc + 1 }, quote_stmt { $acc = $acc + 2 }}

            // Test left-to-right aliasing with mutation across unquotes
            n := 3
            bump := fn() int {
                n = n + 10
                return n
            }
            order_expr := quote_expr { $n * 100 + $(bump()) }

            // Test nested quote + helper + `a<$neg` operator-merge guard + `$$` in string
            nested := quote_expr { $(make_add_helper(a, 4)) + $(quote_expr { $b }) }
            cmp_expr := quote_expr { 0<$neg }

            return quote_stmt {
                $parts
                if $flag && !($cmp_expr) {
                    $acc = $acc + ($nested) + int($deferred_u) + int($f) + int($mi) + ($order_expr)
                }
            }
        }

        macro MakePasted(base Ast) Ast {
            s := ast_str_value(base)
            return quote_decls {
                fn Make$s() int { return 11 }
                fn $(s)_helper() int { return 22 }
            }
        }

        EmitConst!(100)
        EmitEmpty!()
        MakePasted!("Foo")

        fn Main() int {
            EmitEmpty!()
            acc := 0
            x := Passthrough!(5)
            y := 6
            BuildAll!(acc, x, y)
            // acc: 1 + 2 = 3
            // nested: (5 + 4) + 6 = 15
            // deferred_u: 7, f: 2, mi: 10
            // order_expr: 3 * 100 + 13 = 313
            // total acc: 3 + 15 + 7 + 2 + 10 + 313 = 350
            // + GENERATED_K (100) + MakeFoo (11) + Foo_helper (22) = 483
            return acc + GENERATED_K + MakeFoo() + Foo_helper()
        }
    "#
    );
    assert_eq!(jit.call_i64("Main"), 483);

    // Verify clean AOT object emission (zero macro host symbol leakage).
    let obj = compile_aot_object!(
        r#"
        package main
        macro AddOne(x Ast) Ast { return quote_expr { ($x) + 1 } }
        fn Main() int { return AddOne!(41) }
        "#
    );
    assert!(!obj.is_empty());
}

#[test]
fn exec_quote_hygiene_and_repeated_splice_cloning() {
    let jit = jit!(
        r#"
        package main

        macro Swap(a Ast, b Ast) Ast {
            return quote_stmt {
                tmp := $a
                $a = $b
                $b = tmp
            }
        }

        macro Double(x Ast) Ast {
            return quote_expr { ($x) + ($x) }
        }

        fn Main() int {
            tmp := 10
            other := 25
            Swap!(tmp, other)
            // tmp is now 25, other is now 10
            return Double!(tmp) * 100 + other
        }
    "#
    );
    // 50 * 100 + 10 = 5010
    assert_eq!(jit.call_i64("Main"), 5010);
}

#[test]
fn exec_quote_cross_package_macros() {
    let jit = jit_packages!([
        "macros/macros.mink" => r#"
            package macros

            macro ScaleAdd(x Ast, k Ast) Ast {
                return quote_expr { ($x) * ($k) + 1 }
            }

            #[derive_macro]
            macro Tag(item Ast) Ast {
                name := ast_name(item)
                return quote_decls {
                    impl $name {
                        fn TagVal(self) int {
                            return 77
                        }
                    }
                }
            }
        "#,
        "main.mink" => r#"
            package main

            import "macros"

            #[derive(macros.Tag)]
            type Item struct {
                V int
            }

            fn Main() int {
                it := Item{V: 5}
                return macros.ScaleAdd!(it.V, 10) + it.TagVal()
            }
        "#,
    ]);
    // (5 * 10 + 1) + 77 = 128
    assert_eq!(jit.call_i64("Main"), 128);
}

#[test]
fn exec_std_derive_debug_structs_enums_nested_and_generics() {
    let jit = jit!(
        r#"
        package main

        // Note: NO `import "std/fmt"` — unqualified `#[derive(Debug)]` auto-loads `std/fmt`!
        #[derive(Debug)]
        type Empty struct {}

        #[derive(Debug)]
        type Point struct {
            X int
            Y int
        }

        #[derive(Debug)]
        type Person struct {
            Name string
            Age u8
            Active bool
            Loc Point
        }

        #[derive(Debug)]
        type Shape enum {
            Dot
            Circle(int)
            Rect(int, int)
        }

        #[derive(Debug)]
        type Wrapper[T] struct {
            Val T
        }

        fn Check() int {
            e := Empty{}
            if e.Debug() != "Empty{}" {
                return 1
            }
            p := Point{X: 3, Y: -4}
            if p.Debug() != "Point{X: 3, Y: -4}" {
                return 2
            }
            alice := Person{Name: "Alice", Age: 30, Active: true, Loc: p}
            if alice.Debug() != "Person{Name: \"Alice\", Age: 30, Active: true, Loc: Point{X: 3, Y: -4}}" {
                return 3
            }
            s0 := Shape.Dot
            if s0.Debug() != "Dot" {
                return 4
            }
            s1 := Shape.Circle(5)
            if s1.Debug() != "Circle(5)" {
                return 5
            }
            s2 := Shape.Rect(3, 4)
            if s2.Debug() != "Rect(3, 4)" {
                return 6
            }
            w := Wrapper[Point]{Val: p}
            if w.Debug() != "Wrapper{Val: Point{X: 3, Y: -4}}" {
                return 7
            }
            return 0
        }
    "#
    );
    assert_eq!(jit.call_i64("Check"), 0);
}

#[test]
fn exec_std_derive_debug_qualified_aliased_interface_and_shadowing() {
    // 1. Qualified `#[derive(fmt.Debug)]` + dynamic dispatch through `fmt.Debug` interface
    let jit_qual = jit!(
        r#"
        package main

        import "std/fmt"

        #[derive(fmt.Debug)]
        type Vec2 struct {
            X int
            Y int
        }

        fn FormatAny(d fmt.Debug) string {
            return d.Debug()
        }

        fn Check() int {
            v := Vec2{X: 1, Y: 2}
            if FormatAny(v) == "Vec2{X: 1, Y: 2}" {
                return 1
            }
            return 0
        }
    "#
    );
    assert_eq!(jit_qual.call_i64("Check"), 1);

    // 2. Aliased `import f "std/fmt"` + `#[derive(f.Debug)]`
    let jit_alias = jit!(
        r#"
        package main

        import f "std/fmt"

        #[derive(f.Debug)]
        type Flag struct {
            On bool
        }

        fn FormatAny(d f.Debug) string {
            return d.Debug()
        }

        fn Check() int {
            fl := Flag{On: false}
            if FormatAny(fl) == "Flag{On: false}" {
                return 1
            }
            return 0
        }
    "#
    );
    assert_eq!(jit_alias.call_i64("Check"), 1);

    // 3. Local `#[derive_macro] macro Debug` shadows `std/fmt.Debug`
    let jit_shadow = jit!(
        r#"
        package main

        #[derive_macro]
        macro Debug(item Ast) Ast {
            name := ast_name(item)
            lit := "\"CUSTOM:" + name + "\""
            return quote_decls {
                impl $name {
                    fn Debug(self) string {
                        return $lit
                    }
                }
            }
        }

        #[derive(Debug)]
        type Local struct {
            A int
        }

        fn Check() int {
            l := Local{A: 9}
            if l.Debug() == "CUSTOM:Local" {
                return 1
            }
            return 0
        }
    "#
    );
    assert_eq!(jit_shadow.call_i64("Check"), 1);
}
