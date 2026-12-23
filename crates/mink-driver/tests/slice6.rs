use mink_test_support::{
    compile_aot_object, jit, jit_packages, snapshot_ast, snapshot_clif, snapshot_diag,
    snapshot_diag_packages, snapshot_expanded_ast, snapshot_mir,
};

#[test]
fn ast_macros_attributes_and_invocations() {
    snapshot_ast!(
        "ast_macros_attributes_and_invocations",
        r#"
        package main

        #[derive(Clone, Eq)]
        type Point struct {
            X int
            Y int
        }

        #[derive_macro]
        macro CustomDerive(item Ast) Ast {
            return ast_parse_decls("")
        }

        macro Double(x Ast) Ast {
            s := ast_splice(x)
            return ast_parse_expr("(" + s + " + " + s + ")")
        }

        macro SumAll(args []Ast) Ast {
            return ast_parse_expr("0")
        }

        Make!(Answer, 42)

        fn Demo(a int, b int) int {
            Swap!(a, b)
            return Double!(a + 1) + util.Scale!(b)
        }
    "#
    );
}

#[test]
fn expanded_ast_derive_and_macros() {
    snapshot_expanded_ast!(
        "expanded_ast_derive_and_macros",
        r#"
        package main

        #[derive(Clone, Eq)]
        type Point struct {
            X int
            Y int
        }

        macro Double(x Ast) Ast {
            s := ast_splice(x)
            return ast_parse_expr("(" + s + " + " + s + ")")
        }

        fn Compute(a int) int {
            return Double!(a + 1)
        }
    "#
    );
}

#[test]
fn diag_macro_errors_and_arity() {
    snapshot_diag!(
        "diag_macro_errors_and_arity",
        r#"
        package main

        macro RequirePositive(x Ast) Ast {
            if ast_text(x) == "0" {
                ast_error("argument to RequirePositive! must not be zero")
            }
            return x
        }

        macro Pair(a Ast, b Ast) Ast {
            return a
        }

        fn Bad() int {
            a := RequirePositive!(0)
            b := Pair!(1)
            return a + b
        }
    "#
    );
}

#[test]
fn diag_macro_intrinsic_in_runtime_fn() {
    snapshot_diag!(
        "diag_macro_intrinsic_in_runtime_fn",
        r#"
        package main

        fn Bad() int {
            x := ast_parse_expr("1 + 2")
            return 0
        }
    "#
    );
}

#[test]
fn diag_macro_visibility_and_derive_errors() {
    snapshot_diag_packages!("diag_macro_visibility_and_derive_errors", [
        "macros/macros.mink" => r#"
            package macros

            macro secret(x Ast) Ast {
                return x
            }

            macro NotADerive(x Ast) Ast {
                return x
            }
        "#,
        "main.mink" => r#"
            package main

            import "macros"

            #[derive(macros.NotADerive)]
            type BadStruct struct {
                X int
            }

            fn Run() int {
                return macros.secret!(1)
            }
        "#,
    ]);
}

#[test]
fn diag_macro_recursion_limit() {
    snapshot_diag!(
        "diag_macro_recursion_limit",
        r#"
        package main

        macro Loop(x Ast) Ast {
            return ast_parse_expr("Loop!(" + ast_splice(x) + ")")
        }

        fn Run() int {
            return Loop!(1)
        }
    "#
    );
}

#[test]
fn mir_expanded_derive_eq_and_macro() {
    snapshot_mir!(
        "mir_expanded_derive_eq_and_macro",
        r#"
        package main

        #[derive(Eq)]
        type Vec2 struct {
            X int
            Y int
        }

        macro AddOne(x Ast) Ast {
            return ast_parse_expr("(" + ast_splice(x) + " + 1)")
        }

        fn Same(a Vec2, b Vec2) bool {
            c := Vec2{X: AddOne!(a.X), Y: a.Y}
            return c.Eq(&b)
        }
    "#
    );
}

#[test]
fn clif_expanded_derive_eq_and_macro() {
    snapshot_clif!(
        "clif_expanded_derive_eq_and_macro",
        r#"
        package main

        #[derive(Eq)]
        type Vec2 struct {
            X int
            Y int
        }

        macro AddOne(x Ast) Ast {
            return ast_parse_expr("(" + ast_splice(x) + " + 1)")
        }

        fn Same(a Vec2, b Vec2) bool {
            c := Vec2{X: AddOne!(a.X), Y: a.Y}
            return c.Eq(&b)
        }
    "#
    );
}

#[test]
fn exec_builtin_derive_clone_and_eq_struct_and_enum() {
    let jit = jit!(
        r#"
        package main

        #[derive(Clone, Eq)]
        type User struct {
            Id int
            Name string
        }

        #[derive(Clone, Eq)]
        type Pair[T] struct {
            First T
            Second T
        }

        #[derive(Clone, Eq)]
        type Token enum {
            Eof
            Num(int)
            Word(string)
        }

        #[derive(Clone, Eq)]
        type Either[A, B] enum {
            Left(A)
            Right(B)
        }

        fn TestStruct() int {
            u1 := User{Id: 7, Name: "ada"}
            u2 := u1.Clone()
            u3 := User{Id: 7, Name: "grace"}
            score := 0
            if u1.Eq(&u2) {
                score = score + 1
            }
            if !u1.Eq(&u3) {
                score = score + 10
            }
            u2.Id = 99
            if !u1.Eq(&u2) && u1.Id == 7 {
                score = score + 100
            }
            return score
        }

        fn TestGenericStruct() int {
            p1 := Pair[int]{First: 3, Second: 4}
            p2 := p1.Clone()
            p3 := Pair[int]{First: 3, Second: 5}
            score := 0
            if p1.Eq(&p2) {
                score = score + 1
            }
            if !p1.Eq(&p3) {
                score = score + 10
            }
            return score
        }

        fn TestEnum() int {
            a := Token.Eof
            b := a.Clone()
            c := Token.Num(42)
            d := c.Clone()
            e := Token.Num(43)
            f := Token.Word("mink")
            g := f.Clone()
            score := 0
            if a.Eq(&b) { score = score + 1 }
            if c.Eq(&d) { score = score + 10 }
            if !c.Eq(&e) { score = score + 100 }
            if f.Eq(&g) { score = score + 1000 }
            if !a.Eq(&c) { score = score + 10000 }
            return score
        }

        fn TestGenericEnum() int {
            x := Either[int, bool].Left(5)
            y := x.Clone()
            z := Either[int, bool].Right(true)
            w := z.Clone()
            score := 0
            if x.Eq(&y) { score = score + 1 }
            if z.Eq(&w) { score = score + 10 }
            if !x.Eq(&z) { score = score + 100 }
            return score
        }
    "#
    );

    assert_eq!(jit.call_i64("TestStruct"), 111);
    assert_eq!(jit.call_i64("TestGenericStruct"), 11);
    assert_eq!(jit.call_i64("TestEnum"), 11111);
    assert_eq!(jit.call_i64("TestGenericEnum"), 111);
}

#[test]
fn exec_expr_and_variadic_macros_with_precedence() {
    let jit = jit!(
        r#"
        package main

        macro Double(x Ast) Ast {
            s := ast_splice(x)
            return ast_parse_expr("(" + s + " + " + s + ")")
        }

        macro Quad(x Ast) Ast {
            return ast_parse_expr("Double!(Double!(" + ast_splice(x) + "))")
        }

        macro SumAll(args []Ast) Ast {
            if len(args) == 0 {
                return ast_parse_expr("0")
            }
            out := "("
            for i, a := range args {
                if i > 0 {
                    out = out + " + "
                }
                out = out + ast_splice(a)
            }
            out = out + ")"
            return ast_parse_expr(out)
        }

        fn Precedence() int {
            // Double!(1 + 2) => ((1 + 2) + (1 + 2)) = 6, * 3 => 18
            return Double!(1 + 2) * 3
        }

        fn Nested(n int) int {
            return Quad!(n)
        }

        fn Variadic() int {
            return SumAll!(1, 2, 3, 4, 5) + SumAll!()
        }
    "#
    );

    assert_eq!(jit.call_i64("Precedence"), 18);
    assert_eq!(jit.call_i64_1("Nested", 7), 28);
    assert_eq!(jit.call_i64("Variadic"), 15);
}

#[test]
fn exec_hygienic_stmt_macro_no_capture_or_shadowing() {
    let jit = jit!(
        r#"
        package main

        macro Swap(a Ast, b Ast) Ast {
            sa := ast_splice(a)
            sb := ast_splice(b)
            src := "tmp := " + sa + "; " + sa + " = " + sb + "; " + sb + " = tmp"
            return ast_parse_stmt(src)
        }

        macro AddWithTemp(x Ast) Ast {
            sx := ast_splice(x)
            src := "tmp := 999; " + sx + " = " + sx + " + 10"
            return ast_parse_stmt(src)
        }

        macro SetCallerTarget(val Ast) Ast {
            target := ast_splice(ast_call_ident("target"))
            return ast_parse_stmt(target + " = " + ast_splice(val))
        }

        fn TestSwapHygiene() int {
            // Caller local is literally named `tmp` — must NOT collide with macro's `tmp`!
            tmp := 10
            y := 25
            Swap!(tmp, y)
            return tmp * 100 + y
        }

        fn TestNoShadowing() int {
            tmp := 5
            AddWithTemp!(tmp)
            // Macro introduced `tmp := 999` in its own syntax context;
            // caller's `tmp` must be 5 + 10 = 15, NOT 999!
            return tmp
        }

        fn TestCallSiteOptOut() int {
            target := 1
            SetCallerTarget!(77)
            return target
        }
    "#
    );

    assert_eq!(jit.call_i64("TestSwapHygiene"), 2510);
    assert_eq!(jit.call_i64("TestNoShadowing"), 15);
    assert_eq!(jit.call_i64("TestCallSiteOptOut"), 77);
}

#[test]
fn exec_custom_jit_derive_macro_struct_and_enum() {
    let jit = jit!(
        r#"
        package main

        fn build_sum_body(item Ast) string {
            n := ast_field_count(item)
            expr := "0"
            i := 0
            for i < n {
                if ast_field_type(item, i) == "int" {
                    expr = expr + " + self." + ast_field_name(item, i)
                }
                i = i + 1
            }
            return expr
        }

        #[derive_macro]
        macro SumIntFields(item Ast) Ast {
            name := ast_name(item)
            body := build_sum_body(item)
            src := "impl " + name + " { fn SumInts(*self) int { return " + body + " } }"
            return ast_parse_decls(src)
        }

        #[derive_macro]
        macro VariantMeta(item Ast) Ast {
            name := ast_name(item)
            vc := int_to_string(ast_variant_count(item))
            first := ast_variant_name(item, 0)
            src := "impl " + name + " { fn Count(*self) int { return " + vc + " } fn FirstLen(*self) int { return len(\"" + first + "\") } }"
            return ast_parse_decls(src)
        }

        macro GenConstFn(name Ast, val Ast) Ast {
            src := "fn " + ast_text(name) + "() int { return " + ast_splice(val) + " }"
            return ast_parse_decls(src)
        }

        #[derive(SumIntFields)]
        type Metrics struct {
            Label string
            A int
            B int
            C int
        }

        #[derive(VariantMeta)]
        type Color enum {
            Crimson
            Green
            Blue
        }

        GenConstFn!(Answer, 40 + 2)

        fn Run() int {
            m := Metrics{Label: "ok", A: 10, B: 20, C: 12}
            c := Color.Blue
            // SumInts = 42, Count = 3, FirstLen("Crimson") = 7, Answer() = 42
            return m.SumInts() * 1000 + c.Count() * 100 + c.FirstLen() * 10 + Answer()
        }
    "#
    );

    assert_eq!(jit.call_i64("Run"), 42000 + 300 + 70 + 42);
}

#[test]
fn exec_cross_package_macros_and_derives() {
    let jit = jit_packages!([
        "macros/macros.mink" => r#"
            package macros

            fn sum_expr(item Ast) string {
                n := ast_field_count(item)
                expr := "0"
                i := 0
                for i < n {
                    expr = expr + " + self." + ast_field_name(item, i)
                    i = i + 1
                }
                return expr
            }

            macro Double(x Ast) Ast {
                s := ast_splice(x)
                return ast_parse_expr("(" + s + " + " + s + ")")
            }

            #[derive_macro]
            macro SumFields(item Ast) Ast {
                name := ast_name(item)
                src := "impl " + name + " { fn Total(*self) int { return " + sum_expr(item) + " } }"
                return ast_parse_decls(src)
            }
        "#,
        "main.mink" => r#"
            package main

            import "macros"

            #[derive(macros.SumFields)]
            type Stats struct {
                Hits int
                Bonus int
            }

            fn Run() int {
                s := Stats{Hits: 12, Bonus: 9}
                return macros.Double!(s.Total())
            }
        "#,
    ]);

    assert_eq!(jit.call_i64("Run"), 42);
}

#[test]
fn aot_emits_valid_object_with_macros_and_derives() {
    let bytes = compile_aot_object!(
        r#"
        package main

        #[derive(Clone, Eq)]
        type Point struct {
            X int
            Y int
        }

        macro Double(x Ast) Ast {
            s := ast_splice(x)
            return ast_parse_expr("(" + s + " + " + s + ")")
        }

        fn Main() int {
            p := Point{X: 3, Y: 4}
            q := p.Clone()
            if p.Eq(&q) {
                return Double!(p.X + p.Y)
            }
            return 0
        }
    "#
    );

    assert!(bytes.len() > 64, "expected non-empty ELF object file");
    assert_eq!(&bytes[..4], b"\x7fELF", "expected valid ELF magic bytes");
    // Ensure compile-time macro host symbols never leak into final AOT runtime objects.
    let needle = b"mink_macro_";
    assert!(
        !bytes.windows(needle.len()).any(|w| w == needle),
        "compile-time mink_macro_* symbol leaked into AOT object"
    );
}
