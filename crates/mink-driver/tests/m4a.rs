use mink_test_support::{
    compile_aot_object, jit, jit_packages, snapshot_ast, snapshot_diag, snapshot_diag_packages,
    snapshot_expanded_ast,
};

#[test]
fn ast_attr_macros_and_field_attrs() {
    snapshot_ast!(
        "ast_attr_macros_and_field_attrs",
        r#"
        package main

        #[attr_macro]
        macro Route(args []Ast, item Ast) Ast {
            return item
        }

        #[pkg.Route("/users", method = "GET", auth = true)]
        #[Tag = 42]
        fn GetUsers(id int) int {
            return id
        }

        #[derive(Clone)]
        type User struct {
            #[json(rename = "user_id")]
            Id int
            #[json(skip)]
            #[meta.Flag]
            Secret string
        }
    "#
    );
}

#[test]
fn expanded_ast_attr_macro_and_multi_attr_composition() {
    snapshot_expanded_ast!(
        "expanded_ast_attr_macro_and_multi_attr_composition",
        r##"
        package main

        #[attr_macro]
        macro AddVersion(item Ast) Ast {
            name := ast_name(item)
            n := ast_field_count(item)
            body := ""
            i := 0
            for i < n {
                body = body + "    " + ast_field_name(item, i) + " " + ast_field_type(item, i) + "\n"
                i = i + 1
            }
            body = body + "    Version int\n"
            return ast_parse_decls("#[derive(Clone, Eq)]\ntype " + name + " struct {\n" + body + "}")
        }

        #[AddVersion]
        type Record struct {
            Id int
        }

        fn Main() int {
            r := Record{Id: 7, Version: 1}
            c := r.Clone()
            if r.Eq(&c) {
                return c.Id + c.Version
            }
            return 0
        }
    "##
    );
}

#[test]
fn exec_attr_macro_1arg_transform_fn_struct_enum_passthrough_delete_and_multi_decl() {
    let jit = jit!(
        r#"
        package main

        // 1. Passthrough `return item` (must strip attr cleanly without infinite recursion)
        #[attr_macro]
        macro Keep(item Ast) Ast {
            return item
        }

        // 2. Delete item completely by returning empty `ast_parse_decls("")`
        #[attr_macro]
        macro Drop(item Ast) Ast {
            return ast_parse_decls("")
        }

        // 3. Transform `fn`: rename to `Orig` + emit wrapper calling it, returning 2 decls
        #[attr_macro]
        macro AddTen(item Ast) Ast {
            name := ast_name(item)
            ret := ast_return_type(item)
            p0 := ast_splice(ast_call_ident(ast_param_name(item, 0)))
            t0 := ast_param_type(item, 0)
            body := ast_splice(ast_fn_body(item))
            inner := "fn __inner_" + name + "(" + p0 + " " + t0 + ") " + ret + " " + body
            wrap := "fn " + name + "(v " + t0 + ") " + ret + " { return __inner_" + name + "(v) + 10 }"
            return ast_parse_decls(inner + "\n" + wrap)
        }

        // 4. Transform void `fn` using direct block splice `fn Foo() <spliced_body>`
        #[attr_macro]
        macro DuplicateVoid(item Ast) Ast {
            name := ast_name(item)
            body := ast_splice(ast_fn_body(item))
            return ast_parse_decls("fn " + name + "() " + body + "\nfn " + name + "Copy() " + body)
        }

        // 5. Transform `struct` to struct + impl + free factory fn (3 decls)
        #[attr_macro]
        macro WithFactory(item Ast) Ast {
            name := ast_name(item)
            s := ast_splice(item)
            impl_src := "impl " + name + " { fn Get(*self) int { return self.Val } }"
            factory := "fn Make" + name + "(v int) " + name + " { return " + name + "{Val: v} }"
            return ast_parse_decls(s + "\n" + impl_src + "\n" + factory)
        }

        // 6. Transform `enum` to enum + variant-count method
        #[attr_macro]
        macro CountVariants(item Ast) Ast {
            name := ast_name(item)
            n := int_to_string(ast_variant_count(item))
            s := ast_splice(item)
            impl_src := "impl " + name + " { fn VariantCount(*self) int { return " + n + " } }"
            return ast_parse_decls(s + "\n" + impl_src)
        }

        #[Drop]
        fn DeletedDuplicate() int {
            return 999
        }

        // Because the previous `DeletedDuplicate` was deleted (0 decls), defining it here compiles cleanly!
        fn DeletedDuplicate() int {
            return 1
        }

        #[Keep]
        #[Keep()]
        fn Identity(x int) int {
            return x
        }

        #[AddTen]
        fn Compute(x int) int {
            return x * 2
        }

        var side_effect int = 0

        #[DuplicateVoid]
        fn Bump() {
            side_effect += 3
        }

        #[WithFactory]
        type Boxed struct {
            Val int
        }

        #[CountVariants]
        type Color enum {
            Red
            Green
            Blue
        }

        fn Run() int {
            Bump()
            BumpCopy()
            b := MakeBoxed(5)
            c := Color.Red
            // Compute(4) = 18, Identity(2) = 2, DeletedDuplicate() = 1, side_effect = 6, b.Get() = 5, c.VariantCount() = 3
            return Compute(4) + Identity(2) + DeletedDuplicate() + side_effect + b.Get() + c.VariantCount()
        }
    "#
    );

    assert_eq!(jit.call_i64("Run"), 18 + 2 + 1 + 6 + 5 + 3);
}

#[test]
fn exec_attr_macro_2arg_positional_kv_name_value_and_gc_slice_mutation() {
    let jit = jit!(
        r#"
        package main

        // Compile-time-only helper struct using `Ast` (must be stripped by `decl_uses_ast_type`)
        type MacroMeta struct {
            Node Ast
            Tag string
        }

        impl MacroMeta {
            fn GetTag(*self) string {
                return self.Tag
            }
        }

        #[attr_macro]
        macro ScaleAndRename(args []Ast, item Ast) Ast {
            // Mutate `args` slice with `append` and allocate strings to exercise caller-rooted
            // `SingleRootFrame` + `with_rooted_i64_slice` GC safety!
            orig_len := len(args)
            args = append(args, item)
            k := 0
            sink := ""
            for k < 200 {
                sink = sink + "x"
                k = k + 1
            }
            if len(args) != orig_len + 1 || len(sink) != 200 {
                ast_error("slice mutation failed")
            }

            meta := MacroMeta{Node: item, Tag: ast_name(item)}
            out_name := meta.GetTag()
            scale_expr := "1"
            offset_expr := "0"

            i := 0
            for i < orig_len {
                a := args[i]
                key := ast_attr_key(a)
                if key == "" {
                    if ast_kind(a) == "int" || ast_kind(a) == "binary" {
                        offset_expr = ast_splice(ast_attr_value(a))
                    } else if ast_kind(a) == "string" {
                        out_name = ast_str_value(a)
                    }
                } else if key == "rename" {
                    out_name = ast_str_value(a)
                } else if key == "scale" {
                    scale_expr = ast_splice(ast_attr_value(a))
                }
                i = i + 1
            }

            p0 := ast_splice(ast_call_ident(ast_param_name(item, 0)))
            body := ast_splice(ast_fn_body(item))
            inner := "fn __orig_" + out_name + "(" + p0 + " int) int " + body
            outer := "fn " + out_name + "(v int) int { return __orig_" + out_name + "(v) * (" + scale_expr + ") + (" + offset_expr + ") }"
            return ast_parse_decls(inner + "\n" + outer)
        }

        // 0 args (Marker)
        #[ScaleAndRename]
        fn Base(x int) int {
            return x + 1
        }

        // Name-value `#[Attr = "Alias"]`
        #[ScaleAndRename = "RenamedViaEq"]
        fn Ignored1(x int) int {
            return x + 2
        }

        // Mixed positional expr + named key=val args
        #[ScaleAndRename(10 + 5, rename = "Scaled", scale = 2 + 1)]
        fn Ignored2(x int) int {
            return x + 3
        }

        fn Run() int {
            // Base(4) = 5
            // RenamedViaEq(4) = 6
            // Scaled(4) = (4 + 3) * 3 + 15 = 36
            return Base(4) * 1000 + RenamedViaEq(4) * 100 + Scaled(4)
        }
    "#
    );

    assert_eq!(jit.call_i64("Run"), 5 * 1000 + 6 * 100 + 36);
}

#[test]
fn exec_multi_attr_outer_to_inner_composition_and_ffi_coexistence() {
    let jit = jit!(
        r##"
        package main

        // M3c FFI coexistence in the same file as custom attribute macros
        #[link(name = "m")]
        extern "C" fn sqrt(x f64) f64

        #[attr_macro]
        macro AddSumMethod(item Ast) Ast {
            name := ast_name(item)
            s := ast_splice(item)
            return ast_parse_decls(s + "\nimpl " + name + " { fn Sum(*self) int { return self.X + self.Y } }")
        }

        #[attr_macro]
        macro AddProductMethod(item Ast) Ast {
            name := ast_name(item)
            s := ast_splice(item)
            return ast_parse_decls(s + "\nimpl " + name + " { fn Prod(*self) int { return self.X * self.Y } }")
        }

        macro Ten() Ast {
            return ast_parse_expr("10")
        }

        #[attr_macro]
        macro EmitInnerAttr(item Ast) Ast {
            name := ast_name(item)
            return ast_parse_decls("#[AddTenFn]\nfn " + name + "() int { return Ten!() }")
        }

        #[attr_macro]
        macro AddTenFn(item Ast) Ast {
            name := ast_name(item)
            body := ast_splice(ast_fn_body(item))
            src := "fn " + name + "() int {\n" +
                "    f := fn() int " + body + "\n" +
                "    return f() + 10\n" +
                "}"
            return ast_parse_decls(src)
        }

        // Case 1: Custom attr OUTSIDE `#[derive(Clone, Eq)]` — `AddSumMethod` uses `ast_splice(item)`
        // without re-typing `#[derive(Clone, Eq)]`, proving `strip_attr_at` preserved `#[derive(Clone, Eq)]`!
        #[AddSumMethod]
        #[derive(Clone, Eq)]
        type PtA struct {
            X int
            Y int
        }

        // Case 2: `#[derive(Clone, Eq)]` OUTSIDE custom attr — Round 1 expands Clone+Eq (preserving `#[AddProductMethod]`),
        // Round 2 expands `#[AddProductMethod]`!
        #[derive(Clone, Eq)]
        #[AddProductMethod]
        type PtB struct {
            X int
            Y int
        }

        // Case 3: Stacked custom attrs `#[AddSumMethod] #[AddProductMethod]` + `#[derive(Clone)]`!
        #[AddSumMethod]
        #[AddProductMethod]
        #[derive(Clone)]
        type PtC struct {
            X int
            Y int
        }

        // Case 4: `#[EmitInnerAttr]` emits `#[AddTenFn]` + `Ten!()` macro call inside body!
        #[EmitInnerAttr]
        fn Twenty() int {
            return 0
        }

        // Case 5: Standalone struct with passive field helper attrs and NO macro attrs (zero error!)
        type PassiveConfig struct {
            #[json(rename = "host_name")]
            Host string
            #[json(skip)]
            Port int
        }

        fn Run() int {
            a := PtA{X: 3, Y: 4}
            a2 := a.Clone()
            b := PtB{X: 5, Y: 6}
            b2 := b.Clone()
            c := PtC{X: 2, Y: 7}
            c2 := c.Clone()
            cfg := PassiveConfig{Host: "localhost", Port: 8080}
            eq_bonus := 0
            if a.Eq(&a2) && b.Eq(&b2) && cfg.Port == 8080 {
                eq_bonus = 1
            }
            s := int(sqrt(16.0))
            // a.Sum() = 7, b.Prod() = 30, c2.Sum() = 9, c2.Prod() = 14, Twenty() = 20, s = 4, eq_bonus = 1
            return a.Sum() + b.Prod() + c2.Sum() + c2.Prod() + Twenty() + s + eq_bonus
        }
    "##
    );

    assert_eq!(jit.call_i64("Run"), 7 + 30 + 9 + 14 + 20 + 4 + 1);
}

#[test]
fn exec_strict_outer_to_inner_attr_order_proof() {
    // Proves strict outer-to-inner ordering:
    // Each `#[AddTagField("...")]` sees remaining inner attributes intact in `ast_text(item)`
    // and transforms the target struct by appending a field whose name encodes the order in which
    // attributes actually executed. `#[derive(Clone, Eq)]` at the innermost position sees BOTH added fields!
    let jit = jit!(
        r##"
        package main

        #[attr_macro]
        macro AddTagField(args []Ast, item Ast) Ast {
            name := ast_name(item)
            suffix := ast_str_value(args[0])
            idx := int_to_string(ast_field_count(item))
            // New field name encodes `<suffix>_<field_index_when_macro_ran>`!
            // If outer runs first on 1-field struct: `Outer_1` (field count was 1).
            // Then inner runs second on 2-field struct: `Inner_2` (field count was 2)!
            n := ast_field_count(item)
            fields_src := ""
            i := 0
            for i < n {
                fields_src = fields_src + "    " + ast_field_name(item, i) + " " + ast_field_type(item, i) + "\n"
                i = i + 1
            }
            fields_src = fields_src + "    " + suffix + "_" + idx + " int\n"

            // Verify `ast_text(item)` preserves remaining inner attributes (`#[...`) at the top!
            full := ast_text(item)
            prefix := ""
            if len(full) >= 2 && full[0:2] == "#[" {
                if suffix == "Outer" {
                    prefix = "#[AddTagField(\"Inner\")]\n#[derive(Clone, Eq)]\n"
                } else {
                    prefix = "#[derive(Clone, Eq)]\n"
                }
            }
            return ast_parse_decls(prefix + "type " + name + " struct {\n" + fields_src + "}")
        }

        #[AddTagField("Outer")]
        #[AddTagField("Inner")]
        #[derive(Clone, Eq)]
        type Ordered struct {
            Base int
        }

        fn Run() int {
            // Compiles ONLY if `Outer` ran at count=1 (`Outer_1`) and `Inner` ran at count=2 (`Inner_2`),
            // AND `#[derive(Clone, Eq)]` ran third seeing all 3 fields!
            o := Ordered{Base: 10, Outer_1: 20, Inner_2: 30}
            c := o.Clone()
            c.Inner_2 = 99
            if o.Eq(&c) {
                return 0
            }
            c.Inner_2 = 30
            if o.Eq(&c) {
                return o.Base + o.Outer_1 + o.Inner_2
            }
            return 0
        }
    "##
    );

    assert_eq!(jit.call_i64("Run"), 60);
}

#[test]
fn exec_all_17_host_intrinsics_field_attrs_type_params_fn_info_and_oob_safety() {
    let jit = jit!(
        r#"
        package main

        #[derive_macro]
        macro InspectStruct(item Ast) Ast {
            name := ast_name(item)
            // Type parameter introspection
            tp_cnt := ast_type_param_count(item)
            tp0_name := ast_type_param_name(item, 0)
            tp0_bounds := ast_type_param_bounds(item, 0)
            // Out-of-bounds safety checks (negative & past-end must return "" / 0)
            oob_ok := ast_type_param_name(item, -1) == "" &&
                ast_type_param_name(item, 99) == "" &&
                ast_type_param_bounds(item, -1) == "" &&
                ast_field_attr_count(item, -1) == 0 &&
                ast_field_attr_count(item, 99) == 0 &&
                ast_field_attr_name(item, 0, -1) == "" &&
                ast_field_attr_name(item, 0, 99) == "" &&
                ast_field_attr_arg_count(item, 0, 99) == 0 &&
                ast_field_attr_arg_key(item, 0, 0, -1) == "" &&
                ast_field_attr_arg(item, 0, 0, 99) == ""

            // Field 0: `#[json(rename = "user_id")]` + `#[meta.Tag = "v1"]`
            f0_acnt := ast_field_attr_count(item, 0)
            f0_a0_name := ast_field_attr_name(item, 0, 0)
            f0_a0_argc := ast_field_attr_arg_count(item, 0, 0)
            f0_a0_key := ast_field_attr_arg_key(item, 0, 0, 0)
            f0_a0_val := ast_field_attr_arg(item, 0, 0, 0)
            f0_a1_name := ast_field_attr_name(item, 0, 1)
            f0_a1_argc := ast_field_attr_arg_count(item, 0, 1)
            f0_a1_key := ast_field_attr_arg_key(item, 0, 1, 0)
            f0_a1_val := ast_field_attr_arg(item, 0, 1, 0)

            // Field 1: `#[json(skip)]` + `#[Marker]`
            f1_acnt := ast_field_attr_count(item, 1)
            f1_a0_key := ast_field_attr_arg_key(item, 1, 0, 0)
            f1_a0_val := ast_field_attr_arg(item, 1, 0, 0)
            f1_a1_argc := ast_field_attr_arg_count(item, 1, 1)

            score := 0
            if tp_cnt == 1 && tp0_name == "T" && tp0_bounds == "Clone + Eq" {
                score = score + 1
            }
            if oob_ok {
                score = score + 2
            }
            if f0_acnt == 2 && f0_a0_name == "json" && f0_a0_argc == 1 && f0_a0_key == "rename" && f0_a0_val == "user_id" {
                score = score + 4
            }
            if f0_a1_name == "meta.Tag" && f0_a1_argc == 1 && f0_a1_key == "" && f0_a1_val == "v1" {
                score = score + 8
            }
            if f1_acnt == 2 && f1_a0_key == "" && f1_a0_val == "skip" && f1_a1_argc == 0 {
                score = score + 16
            }

            return ast_parse_decls("fn " + name + "StructScore() int { return " + int_to_string(score) + " }")
        }

        #[attr_macro]
        macro InspectFn(args []Ast, item Ast) Ast {
            name := ast_name(item)
            pcnt := ast_param_count(item)
            p0n := ast_param_name(item, 0)
            p0t := ast_param_type(item, 0)
            p1n := ast_param_name(item, 1)
            p1t := ast_param_type(item, 1)
            ret := ast_return_type(item)
            recv := ast_fn_receiver(item)
            tpc := ast_type_param_count(item)
            tpn := ast_type_param_name(item, 0)
            // Verify `ast_fn_body` returns a valid Stmt node and `ast_text` formats it
            body_node := ast_fn_body(item)
            body_ok := ast_kind(body_node) == "stmt" && len(ast_text(body_node)) > 0
            // Verify OOB safety on param intrinsics and non-string `ast_str_value`
            oob_ok := ast_param_name(item, -1) == "" &&
                ast_param_type(item, 99) == "" &&
                ast_str_value(item) == "" &&
                ast_attr_key(item) == ""

            // Inspect attr args: `#[InspectFn("hello", count = 7)]`
            a0_ok := ast_attr_key(args[0]) == "" && ast_str_value(args[0]) == "hello" && ast_kind(ast_attr_value(args[0])) == "string"
            a1_ok := ast_kind(args[1]) == "attr_kv" && ast_name(args[1]) == "count" && ast_attr_key(args[1]) == "count" && ast_text(args[1]) == "7" && ast_str_value(args[1]) == "" && ast_kind(ast_attr_value(args[1])) == "int"

            // Also inspect a closure expression parsed via ast_parse_expr
            clos := ast_parse_expr("fn(z int) int { return z + 1 }")
            clos_ok := ast_param_count(clos) == 1 && ast_param_name(clos, 0) == "z" && ast_param_type(clos, 0) == "int" && ast_return_type(clos) == "int" && ast_kind(ast_fn_body(clos)) == "stmt"

            score := 0
            if pcnt == 2 && p0n == "prefix" && p0t == "string" && p1n == "nums" && p1t == "...int" {
                score = score + 1
            }
            if ret == "int" && recv == "" && tpc == 1 && tpn == "U" {
                score = score + 2
            }
            if body_ok && oob_ok && a0_ok && a1_ok && clos_ok {
                score = score + 4
            }
            return ast_parse_decls(ast_splice(item) + "\nfn " + name + "FnScore() int { return " + int_to_string(score) + " }")
        }

        type Clone interface {
            fn Clone(*self) Self
        }

        type Eq interface {
            fn Eq(*self, other *Self) bool
        }

        #[derive(InspectStruct)]
        type User[T Clone + Eq] struct {
            #[json(rename = "user_id")]
            #[meta.Tag = "v1"]
            Id T
            #[json(skip)]
            #[Marker]
            Secret int
        }

        #[InspectFn("hello", count = 7)]
        fn VariadicDemo[U](prefix string, nums ...int) int {
            return len(prefix) + len(nums)
        }

        fn Run() int {
            // StructScore = 1+2+4+8+16 = 31; FnScore = 1+2+4 = 7; VariadicDemo = 2 + 3 = 5
            return UserStructScore() * 100 + VariadicDemoFnScore() * 10 + VariadicDemo[int]("hi", 1, 2, 3)
        }
    "#
    );

    assert_eq!(jit.call_i64("Run"), 31 * 100 + 7 * 10 + 5);
}

#[test]
fn exec_closure_multi_splice_deep_clone_hygienic_fn_wrap_and_ast_text_roundtrip() {
    let jit = jit!(
        r#"
        package main

        // 1. Splicing a single closure expression TWICE via one `ast_splice(x)` call
        //    proves BOTH `ExprKind::Closure` deep-clone AND parser multi-use splice cloning!
        macro CallTwice(f Ast) Ast {
            s := ast_splice(f)
            return ast_parse_expr("(" + s + ")(3) + (" + s + ")(4)")
        }

        // 2. Hygienic function-wrapping `#[attr_macro]`:
        //    - Splices params with `ast_call_ident(ast_param_name(item, i))` (call_site_ctx)
        //    - Splices `ast_fn_body(item)` (call_site_ctx)
        //    - Introduces macro-internal local `tmp := 100` (expansion_ctx) which MUST NOT
        //      collide with or capture the user function's own `tmp := a + b`!
        #[attr_macro]
        macro HygienicWrap(item Ast) Ast {
            name := ast_name(item)
            p0 := ast_splice(ast_call_ident(ast_param_name(item, 0)))
            p1 := ast_splice(ast_call_ident(ast_param_name(item, 1)))
            body := ast_splice(ast_fn_body(item))
            src := "fn " + name + "(" + p0 + " int, " + p1 + " int) int {\n" +
                "    tmp := 100\n" +
                "    inner := fn(" + p0 + " int, " + p1 + " int) int " + body + "\n" +
                "    return tmp + inner(" + p0 + ", " + p1 + ")\n" +
                "}"
            return ast_parse_decls(src)
        }

        // 3. Statement splice reused twice in `ast_parse_stmt` (creates Stmt via `ast_parse_stmt`,
        //    splices it TWICE with a single placeholder to prove multi-use stmt deep-cloning!)
        macro AddTwice(target Ast, delta Ast) Ast {
            step := ast_parse_stmt(ast_splice(target) + " = " + ast_splice(target) + " + " + ast_splice(delta))
            s := ast_splice(step)
            return ast_parse_stmt(s + "\n" + s)
        }

        // 4. `ast_text` round-trip on `Decl` (struct with field attrs) and `Closure` expr
        #[attr_macro]
        macro RoundTripDecl(item Ast) Ast {
            src := ast_text(item)
            return ast_parse_decls(src)
        }

        macro RoundTripExpr(e Ast) Ast {
            return ast_parse_expr(ast_text(e))
        }

        #[HygienicWrap]
        fn AddWithTmp(a int, b int) int {
            tmp := a + b
            return tmp * 2
        }

        #[RoundTripDecl]
        type Tagged struct {
            #[json(rename = "v")]
            Val int
        }

        fn Run() int {
            // Closure spliced twice via single placeholder: (3*10) + (4*10) = 70
            c1 := CallTwice!(fn(y int) int { return y * 10 })
            // Closure round-tripped via `ast_text` (previously emitted `{ ... }` stub!): (5 + 7) = 12
            f2 := RoundTripExpr!(fn(z int) int { return z + 7 })
            c2 := f2(5)
            // HygienicWrap: tmp(100) + ((2 + 3) * 2) = 110 (zero collision with user `tmp`)
            c3 := AddWithTmp(2, 3)
            // RoundTripDecl struct works cleanly
            t := Tagged{Val: 8}
            // Statement splice reused twice: 0 + 5 + 5 = 10
            acc := 0
            AddTwice!(acc, 5)
            return c1 + c2 + c3 + t.Val + acc
        }
    "#
    );

    assert_eq!(jit.call_i64("Run"), 70 + 12 + 110 + 8 + 10);
}

#[test]
fn exec_qualified_cross_package_attr_macros() {
    let jit = jit_packages!([
        "attrs/attrs.mink" => r#"
            package attrs

            #[attr_macro]
            macro AddOffset(args []Ast, item Ast) Ast {
                name := ast_name(item)
                p0 := ast_splice(ast_call_ident(ast_param_name(item, 0)))
                body := ast_splice(ast_fn_body(item))
                off := ast_splice(ast_attr_value(args[0]))
                src := "fn " + name + "(" + p0 + " int) int {\n" +
                    "    f := fn(" + p0 + " int) int " + body + "\n" +
                    "    return f(" + p0 + ") + (" + off + ")\n" +
                    "}"
                return ast_parse_decls(src)
            }

            #[attr_macro]
            macro DoubleRes(item Ast) Ast {
                name := ast_name(item)
                p0 := ast_splice(ast_call_ident(ast_param_name(item, 0)))
                body := ast_splice(ast_fn_body(item))
                src := "fn " + name + "(" + p0 + " int) int {\n" +
                    "    f := fn(" + p0 + " int) int " + body + "\n" +
                    "    return f(" + p0 + ") * 2\n" +
                    "}"
                return ast_parse_decls(src)
            }
        "#,
        "main.mink" => r#"
            package main

            import "attrs"

            #[attrs.AddOffset(by = 15)]
            fn Inc(x int) int {
                return x + 1
            }

            #[attrs.DoubleRes]
            fn Twice(x int) int {
                return x + 3
            }

            fn Run() int {
                // Inc(4) = 20, Twice(4) = 14
                return Inc(4) + Twice(4)
            }
        "#,
    ]);

    assert_eq!(jit.call_i64("Run"), 34);
}

#[test]
fn diag_attr_macro_unknown_and_cross_pkg() {
    snapshot_diag_packages!("diag_attr_macro_unknown_and_cross_pkg", [
        "attrs/attrs.mink" => r#"
            package attrs

            #[attr_macro]
            macro secret(item Ast) Ast {
                return item
            }
        "#,
        "main.mink" => r#"
            package main

            import "attrs"

            #[attrs.secret]
            fn PrivateErr() {}
        "#,
    ]);

    snapshot_diag_packages!("diag_attr_macro_unimported_sibling", [
        "attrs/attrs.mink" => r#"
            package attrs

            #[attr_macro]
            macro Public(item Ast) Ast {
                return item
            }
        "#,
        "main.mink" => r#"
            package main

            import "attrs"

            #[attrs.Public]
            fn ImportedOk() {}
        "#,
        "sibling.mink" => r#"
            package main

            #[attrs.Public]
            fn UnimportedErr() {}
        "#,
    ]);

    snapshot_diag!(
        "diag_unknown_attr_without_macros",
        r#"
        package main

        #[NonExistent]
        fn Foo() {}
    "#
    );
}

#[test]
fn diag_attr_macro_signatures_and_arity() {
    snapshot_diag!(
        "diag_attr_macro_invalid_signatures",
        r#"
        package main

        #[attr_macro]
        macro ZeroParams() Ast {
            return ast_parse_decls("")
        }

        #[attr_macro]
        macro ThreeParams(a Ast, b Ast, c Ast) Ast {
            return a
        }

        #[attr_macro]
        macro BadPair(a Ast, b Ast) Ast {
            return a
        }

        #[attr_macro]
        macro BadSingle(args []Ast) Ast {
            return ast_parse_decls("")
        }

        #[attr_macro]
        macro derive(item Ast) Ast {
            return item
        }
    "#
    );

    snapshot_diag!(
        "diag_attr_macro_1arg_unexpected_args",
        r#"
        package main

        #[attr_macro]
        macro NoArgs(item Ast) Ast {
            return item
        }

        #[NoArgs(1)]
        fn BadList() {}
    "#
    );
}

#[test]
fn diag_attr_macro_return_kind_and_recursion() {
    snapshot_diag!(
        "diag_attr_macro_wrong_return_kind",
        r#"
        package main

        #[attr_macro]
        macro BadReturn(item Ast) Ast {
            return ast_parse_expr("1")
        }

        #[BadReturn]
        fn Target() {}
    "#
    );

    snapshot_diag!(
        "diag_attr_macro_recursion_limit",
        r##"
        package main

        #[attr_macro]
        macro Loop(item Ast) Ast {
            return ast_parse_decls("#[Loop]\n" + ast_splice(item))
        }

        #[Loop]
        fn Target() {}
    "##
    );
}

#[test]
fn diag_attr_macro_misuse_and_kind_matrix() {
    snapshot_diag!(
        "diag_attr_macro_conflicting_markers",
        r#"
        package main

        #[derive_macro]
        #[attr_macro]
        macro Both(item Ast) Ast {
            return item
        }
    "#
    );

    snapshot_diag!(
        "diag_attr_macro_target_and_kind_errors",
        r#"
        package main

        #[attr_macro]
        macro MyAttr(item Ast) Ast {
            return item
        }

        #[derive_macro]
        macro MyDerive(item Ast) Ast {
            return item
        }

        macro MyFunc(x Ast) Ast {
            return x
        }

        #[MyAttr]
        const BadConst int = 1

        fn BadCalls() int {
            a := MyAttr!(1)
            b := MyDerive!(1)
            return a + b
        }
    "#
    );

    snapshot_diag!(
        "diag_attr_macro_wrong_macro_kind_in_attr",
        r#"
        package main

        macro Plain(x Ast) Ast {
            return x
        }

        #[Plain]
        fn Target() {}
    "#
    );

    snapshot_diag!(
        "diag_attr_macro_marker_on_non_macro_and_macro_call",
        r#"
        package main

        #[attr_macro]
        fn NotAMacro() {}
    "#
    );

    snapshot_diag!(
        "diag_attr_macro_derive_used_as_attr",
        r#"
        package main

        #[derive_macro]
        macro MyDerive(item Ast) Ast {
            return item
        }

        #[MyDerive]
        type S struct {}
    "#
    );
}

#[test]
fn diag_new_macro_intrinsics_in_runtime_fn() {
    snapshot_diag!(
        "diag_new_macro_intrinsics_in_runtime_fn",
        r#"
        package main

        fn Bad(a int) int {
            _ = ast_param_count(a)
            _ = ast_type_param_count(a)
            _ = ast_field_attr_count(a, 0)
            _ = ast_attr_key(a)
            _ = ast_fn_body(a)
            return 0
        }
    "#
    );
}

#[test]
fn aot_emits_valid_object_with_attr_macros_and_zero_mink_macro_leakage() {
    let bytes = compile_aot_object!(
        r#"
        package main

        #[attr_macro]
        macro AddBonus(args []Ast, item Ast) Ast {
            name := ast_name(item)
            p0 := ast_splice(ast_param_ident(item, 0))
            body := ast_splice(ast_fn_body(item))
            bonus := ast_splice(ast_attr_value(args[0]))
            src := "fn " + name + "(" + p0 + " int) int {\n" +
                "    f := fn(" + p0 + " int) int " + body + "\n" +
                "    return f(" + p0 + ") + (" + bonus + ")\n" +
                "}"
            return ast_parse_decls(src)
        }

        #[derive(Clone)]
        type Item struct {
            #[json(rename = "item_id")]
            Id int
        }

        #[AddBonus(bonus = 7)]
        fn Calc(x int) int {
            it := Item{Id: x}
            c := it.Clone()
            return c.Id * 2
        }

        fn Main() int {
            return Calc(10)
        }
    "#
    );

    assert!(bytes.len() > 64, "expected non-empty ELF object file");
    assert_eq!(&bytes[..4], b"\x7fELF", "expected valid ELF magic bytes");
    let needle = b"mink_macro_";
    assert!(
        !bytes.windows(needle.len()).any(|w| w == needle),
        "compile-time mink_macro_* symbol leaked into AOT object"
    );
}

#[test]
fn attr_macro_target_and_error_matrix() {
    let cases: &[(&str, &str, &str)] = &[
        (
            "attr_on_var",
            "package main\n#[attr_macro]\nmacro M(i Ast) Ast { return i }\n#[M]\nvar G int = 1\n",
            "E0277",
        ),
        (
            "attr_on_type_alias",
            "package main\n#[attr_macro]\nmacro M(i Ast) Ast { return i }\n#[M]\ntype A = int\n",
            "E0277",
        ),
        (
            "attr_on_newtype",
            "package main\n#[attr_macro]\nmacro M(i Ast) Ast { return i }\n#[M]\ntype U int\n",
            "E0277",
        ),
        (
            "attr_on_interface",
            "package main\n#[attr_macro]\nmacro M(i Ast) Ast { return i }\n#[M]\ntype I interface { fn F(self) }\n",
            "E0277",
        ),
        (
            "attr_on_impl",
            "package main\n#[attr_macro]\nmacro M(i Ast) Ast { return i }\ntype S struct {}\n#[M]\nimpl S {}\n",
            "E0277",
        ),
        (
            "attr_on_extern_fn",
            "package main\n#[attr_macro]\nmacro M(i Ast) Ast { return i }\n#[M]\nextern \"C\" fn abs(x i32) i32\n",
            "E0277",
        ),
        (
            "attr_inside_extern_block",
            "package main\n#[attr_macro]\nmacro M(i Ast) Ast { return i }\nextern \"C\" {\n    #[M]\n    fn abs(x i32) i32\n}\n",
            "E0277",
        ),
        (
            "attr_on_macro_call",
            "package main\n#[attr_macro]\nmacro M(i Ast) Ast { return i }\nmacro Gen() Ast { return ast_parse_decls(\"\") }\n#[M]\nGen!()\n",
            "E0277",
        ),
        (
            "attr_on_macro_decl",
            "package main\n#[attr_macro]\nmacro M(i Ast) Ast { return i }\n#[M]\nmacro Other(x Ast) Ast { return x }\n",
            "E0277",
        ),
        (
            "1arg_attr_with_name_value",
            "package main\n#[attr_macro]\nmacro M(i Ast) Ast { return i }\n#[M = \"x\"]\nfn F() {}\n",
            "E0271",
        ),
        (
            "derive_macro_marker_on_fn",
            "package main\n#[derive_macro]\nfn NotAMacro() {}\n",
            "E0277",
        ),
        (
            "attr_macro_args_rejected_by_parser",
            "package main\n#[attr_macro(x)]\nmacro M(i Ast) Ast { return i }\n",
            "E0125",
        ),
        (
            "bare_derive_marker_on_struct",
            "package main\n#[derive]\ntype S struct {}\n",
            "E0275",
        ),
    ];

    for &(label, src, expected_code) in cases {
        let out = mink_driver::check_source("test.mink", src);
        assert!(
            out.diagnostics
                .iter()
                .any(|d| d.code.as_deref() == Some(expected_code)),
            "case `{label}` expected `{expected_code}`, got: {:?}",
            out.diagnostics
                .iter()
                .map(|d| (&d.code, &d.message))
                .collect::<Vec<_>>()
        );
    }
}

#[test]
fn regression_m4a_fix1_and_fix9_wrong_position_splices_and_qualified_extern_attr() {
    let cases: &[(&str, &str, &str)] = &[
        (
            "decl_as_fn_name",
            r#"
            package main
            #[attr_macro]
            macro Bad(item Ast) Ast {
                s := ast_splice(item)
                return ast_parse_decls("fn " + s + "() {}")
            }
            #[Bad] type S struct {}
            "#,
            "E0272",
        ),
        (
            "stmt_as_param_type",
            r#"
            package main
            #[attr_macro]
            macro Bad(item Ast) Ast {
                s := ast_splice(ast_fn_body(item))
                return ast_parse_decls("fn F(x " + s + ") {}")
            }
            #[Bad] fn Orig() {}
            "#,
            "E0272",
        ),
        (
            "stmt_in_impl",
            r#"
            package main
            #[attr_macro]
            macro Bad(item Ast) Ast {
                s := ast_splice(ast_fn_body(item))
                return ast_parse_decls("type T struct {}\nimpl T { " + s + " }")
            }
            #[Bad] fn Orig() {}
            "#,
            "E0272",
        ),
        (
            "decl_in_void_fn_block",
            r#"
            package main
            #[attr_macro]
            macro Bad(item Ast) Ast {
                s := ast_splice(item)
                return ast_parse_decls("fn F() " + s)
            }
            #[Bad] type S struct {}
            "#,
            "E0272",
        ),
        (
            "expr_in_if_block",
            r#"
            package main
            macro Bad(e Ast) Ast {
                s := ast_splice(e)
                return ast_parse_stmt("if true " + s)
            }
            fn F() { Bad!(1) }
            "#,
            "E0272",
        ),
        (
            "attributed_fn_spliced_into_impl",
            r#"
            package main
            #[attr_macro]
            macro PutInImpl(item Ast) Ast {
                return ast_parse_decls("type S struct {}\nimpl S {\n" + ast_splice(item) + "\n}")
            }
            #[PutInImpl]
            #[NonExistentAttr]
            fn StaticMethod() int { return 7 }
            "#,
            "E0116",
        ),
    ];

    for &(label, src, expected_code) in cases {
        let out = mink_driver::check_source("test.mink", src);
        let codes: Vec<_> = out
            .diagnostics
            .iter()
            .filter_map(|d| d.code.as_deref())
            .collect();
        assert!(
            codes.contains(&expected_code),
            "case `{label}` expected `{expected_code}`, got codes={codes:?}"
        );
        assert!(
            !codes.contains(&"E0202"),
            "case `{label}` leaked splice placeholder into sema E0202: {codes:?}"
        );
        for d in out.diagnostics.iter() {
            assert!(
                !d.message.contains("__mink_ast_splice_"),
                "case `{label}` leaked splice placeholder in diagnostic message: {}",
                d.message
            );
        }
        let formatted_ast = out.ast.format(&out.interner);
        assert!(
            !formatted_ast.contains("__mink_ast_splice_"),
            "case `{label}` leaked splice placeholder into AST:\n{formatted_ast}"
        );
    }

    // M4A-FIX-9: qualified attribute inside `extern "C" { ... }` formats `#[pkg.MyAttr]` in E0277.
    let ext_out = mink_driver::check_source(
        "test.mink",
        r#"
        package main
        extern "C" {
            #[pkg.MyAttr]
            fn abs(x i32) i32
        }
        "#,
    );
    let ext_rendered = ext_out.render_diagnostics_plain();
    assert!(
        ext_out
            .diagnostics
            .iter()
            .any(|d| d.code.as_deref() == Some("E0277") && d.message.contains("#[pkg.MyAttr]")),
        "expected qualified #[pkg.MyAttr] in E0277, got:\n{ext_rendered}"
    );
}

#[test]
fn regression_m4a_fix2_cross_file_spans_render_cleanly_in_miette() {
    let padding = format!("// {}\n", "p".repeat(2400));
    let cases = [
        (
            "binary_rhs",
            format!(
                "package main\nmacro AddOne(e Ast) Ast {{\n    s := ast_splice(e)\n    return ast_parse_expr(\"1 + \" + s)\n}}\n{padding}fn Foo() string {{ return AddOne!(41) }}\n"
            ),
        ),
        (
            "unary_neg",
            format!(
                "package main\nmacro Neg(e Ast) Ast {{\n    s := ast_splice(e)\n    return ast_parse_expr(\"-\" + s)\n}}\n{padding}fn Foo() string {{ return Neg!(41) }}\n"
            ),
        ),
        (
            "return_spliced",
            format!(
                "package main\nmacro Ret(e Ast) Ast {{\n    s := ast_splice(e)\n    return ast_parse_stmt(\"return \" + s)\n}}\n{padding}fn Foo() string {{ Ret!(41) }}\n"
            ),
        ),
        (
            "try_on_spliced",
            format!(
                "package main\nmacro TryIt(e Ast) Ast {{\n    s := ast_splice(e)\n    return ast_parse_expr(s + \"?\")\n}}\n{padding}fn Foo() int {{ return TryIt!(41) }}\n"
            ),
        ),
        (
            "index_on_spliced",
            format!(
                "package main\nmacro Idx(e Ast) Ast {{\n    s := ast_splice(e)\n    return ast_parse_expr(s + \"[0]\")\n}}\n{padding}fn Foo() int {{ return Idx!(41) }}\n"
            ),
        ),
    ];

    for (label, src) in &cases {
        let out = mink_driver::check_source("padded.mink", src);
        assert!(
            out.diagnostics.has_errors(),
            "case `{label}` expected a type error"
        );
        let rendered = out.render_diagnostics_plain();
        assert!(
            !rendered.contains("OutOfBounds") && !rendered.contains("Failed to read contents"),
            "case `{label}` produced OOB span in miette rendering:\n{rendered}"
        );
    }
}

#[test]
fn regression_m4a_fix3_stacked_chained_hygienic_attr_macros_and_ast_param_ident() {
    let jit = jit!(
        r##"
        package main

        fn extract_attrs(src string) string {
            out := ""
            n := len(src)
            i := 0
            for i < n {
                if i + 2 <= n && src[i:i+2] == "#[" {
                    start := i
                    for i < n && src[i:i+1] != "\n" {
                        i = i + 1
                    }
                    if i < n {
                        i = i + 1
                    }
                    out = out + src[start:i]
                } else {
                    break
                }
            }
            return out
        }

        // 1. Stacked `#[HygienicWrap] #[HygienicWrap]` using `ast_call_ident(ast_param_name(item, i))`
        #[attr_macro]
        macro HygienicWrap(item Ast) Ast {
            attrs := extract_attrs(ast_text(item))
            name := ast_name(item)
            p0 := ast_splice(ast_call_ident(ast_param_name(item, 0)))
            p1 := ast_splice(ast_call_ident(ast_param_name(item, 1)))
            body := ast_splice(ast_fn_body(item))
            src := attrs + "fn " + name + "(" + p0 + " int, " + p1 + " int) int {\n" +
                "    tmp := 100\n" +
                "    inner := fn(" + p0 + " int, " + p1 + " int) int " + body + "\n" +
                "    return tmp + inner(" + p0 + ", " + p1 + ")\n" +
                "}"
            return ast_parse_decls(src)
        }

        // 2. Chained `#[OuterWrap]` emitting `#[InnerWrap]` on rebuilt `fn`
        #[attr_macro]
        macro OuterWrap(item Ast) Ast {
            name := ast_name(item)
            p0 := ast_splice(ast_call_ident(ast_param_name(item, 0)))
            p1 := ast_splice(ast_call_ident(ast_param_name(item, 1)))
            body := ast_splice(ast_fn_body(item))
            code := "#[InnerWrap]\n" +
                "fn " + name + "(" + p0 + " int, " + p1 + " int) int {\n" +
                "    tmp := 100\n" +
                "    f := fn(" + p0 + " int, " + p1 + " int) int " + body + "\n" +
                "    return tmp + f(" + p0 + ", " + p1 + ")\n" +
                "}"
            return ast_parse_decls(code)
        }

        #[attr_macro]
        macro InnerWrap(item Ast) Ast {
            name := ast_name(item)
            p0 := ast_splice(ast_call_ident(ast_param_name(item, 0)))
            p1 := ast_splice(ast_call_ident(ast_param_name(item, 1)))
            body := ast_splice(ast_fn_body(item))
            code := "fn " + name + "(" + p0 + " int, " + p1 + " int) int {\n" +
                "    tmp := 1000\n" +
                "    g := fn(" + p0 + " int, " + p1 + " int) int " + body + "\n" +
                "    return tmp + g(" + p0 + ", " + p1 + ")\n" +
                "}"
            return ast_parse_decls(code)
        }

        // 3. Direct first-class `ast_param_ident(item, i)` stacked twice
        #[attr_macro]
        macro ParamIdentWrap(item Ast) Ast {
            attrs := extract_attrs(ast_text(item))
            name := ast_name(item)
            p0 := ast_splice(ast_param_ident(item, 0))
            p1 := ast_splice(ast_param_ident(item, 1))
            // Also verify safe OOB/negative behavior on `ast_param_ident`
            if ast_name(ast_param_ident(item, -1)) != "" || ast_name(ast_param_ident(item, 9)) != "" {
                ast_error("expected empty OOB param ident")
            }
            body := ast_splice(ast_fn_body(item))
            src := attrs + "fn " + name + "(" + p0 + " int, " + p1 + " int) int {\n" +
                "    tmp := 50\n" +
                "    h := fn(" + p0 + " int, " + p1 + " int) int " + body + "\n" +
                "    return tmp + h(" + p0 + ", " + p1 + ")\n" +
                "}"
            return ast_parse_decls(src)
        }

        #[HygienicWrap]
        #[HygienicWrap]
        fn AddWithTmp(a int, b int) int {
            tmp := a + b
            return tmp * 2
        }

        #[OuterWrap]
        fn Compute(x int, y int) int {
            tmp := x + y
            return tmp * 2
        }

        #[ParamIdentWrap]
        #[ParamIdentWrap]
        fn DirectParamIdent(u int, v int) int {
            tmp := u + v
            return tmp * 3
        }

        fn Run() int {
            // AddWithTmp(2, 3) = 100 + 100 + 10 = 210
            // Compute(3, 4) = 1000 + 100 + 14 = 1114
            // DirectParamIdent(1, 2) = 50 + 50 + 9 = 109
            return AddWithTmp(2, 3) + Compute(3, 4) + DirectParamIdent(1, 2)
        }
    "##
    );

    assert_eq!(jit.call_i64("Run"), 210 + 1114 + 109);
}

#[test]
fn regression_m4a_fix4_local_const_hygiene_anti_capture() {
    let jit = jit!(
        r#"
        package main

        macro ConstCapture(e Ast) Ast {
            s := ast_splice(e)
            return ast_parse_expr("fn() int { const K = 100\n return (" + s + ") + K }()")
        }

        macro ConstArrayLen(e Ast) Ast {
            s := ast_splice(e)
            return ast_parse_expr("fn() int { const N = 10\n a := [N]int{0, 1, 2, 3, 4, 5, 6, 7, 8, 9}\n return len(a) + (" + s + ") }()")
        }

        macro SameBlockConst(target Ast) Ast {
            t := ast_splice(target)
            return ast_parse_stmt("const K = 500\n" + t + " = " + t + " + K")
        }

        fn Run() int {
            const K = 7
            const N = 3
            a := [N]int{1, 2, 3}
            sum := 0
            SameBlockConst!(sum)
            // ConstCapture!(K) = 7 + 100 = 107 (not 200!)
            // ConstArrayLen!(N) = 10 + 3 = 13 (not 20!)
            // SameBlockConst!(sum) = 500, caller K is still 7!
            return ConstCapture!(K) + ConstArrayLen!(N) + len(a) + sum + K
        }
    "#
    );

    assert_eq!(jit.call_i64("Run"), 107 + 13 + 3 + 500 + 7);
}

#[test]
fn regression_m4a_fix5_compile_time_stripping_shadowing_cross_pkg_interface_and_mixed_impl() {
    let jit = jit_packages!([
        "mhelp/mhelp.mink" => r#"
            package mhelp

            type NodeWrap struct {
                Node Ast
            }

            type GenericWrap[U] struct {
                Node Ast
                Extra U
            }
        "#,
        "main.mink" => r#"
            package main

            import h "mhelp"

            // 1. Generic type parameter named `Ast` must NOT be stripped!
            type GenericBox[Ast] struct {
                Val Ast
            }

            fn IdAst[Ast](x Ast) Ast {
                return x
            }

            // 2. Compile-time struct named `T` alongside runtime generic `Box[T]` & `Id[T]`!
            type T struct {
                Node Ast
            }

            type Box[T] struct {
                Val T
            }

            fn Id[T](x T) T {
                return x
            }

            // 3. Cross-package compile-time helper via aliased import `h` (both Assoc & Qualified)!
            type LocalWrap struct {
                Inner h.NodeWrap
            }

            type LocalGenericWrap struct {
                Inner h.GenericWrap[int]
            }

            fn extract_name(w h.NodeWrap) string {
                return ast_name(w.Node)
            }

            // 4. Compile-time `Interface`, interface `impl`, and `Impl.assoc_bindings`
            type BoxInspector interface {
                fn Inspect(*self, b T) string
            }

            type InspImpl struct {}

            impl BoxInspector for InspImpl {
                fn Inspect(*self, b T) string {
                    return ast_name(b.Node)
                }
            }

            type AssocHolder interface {
                type Out
                fn Tag(*self) int
            }

            type CtAssocImpl struct {}

            impl AssocHolder for CtAssocImpl {
                type Out = Ast
                fn Tag(*self) int { return 1 }
            }

            // 5. Mixed inherent `impl Dual` with both runtime AND compile-time methods!
            type Dual struct {
                V int
            }

            impl Dual {
                fn RuntimeVal(*self) int {
                    return self.V
                }

                fn MacroTag(*self, n Ast) string {
                    return ast_name(n)
                }
            }

            #[attr_macro]
            macro CheckAll(item Ast) Ast {
                _ = LocalWrap{Inner: h.NodeWrap{Node: item}}
                _ = LocalGenericWrap{Inner: h.GenericWrap[int]{Node: item, Extra: 1}}
                _ = extract_name(h.NodeWrap{Node: item})
                insp := InspImpl{}
                _ = insp.Inspect(T{Node: item})
                ca := CtAssocImpl{}
                _ = ca.Tag()
                dual := Dual{V: 1}
                _ = dual.MacroTag(item)
                return item
            }

            #[CheckAll]
            fn Run() int {
                gb := GenericBox[int]{Val: 10}
                b := Box[int]{Val: 20}
                d := Dual{V: 30}
                return gb.Val + IdAst[int](1) + b.Val + Id[int](2) + d.RuntimeVal()
            }
        "#,
    ]);

    assert_eq!(jit.call_i64("Run"), 10 + 1 + 20 + 2 + 30);
}

#[test]
fn regression_m4a_fix6_ast_text_roundtrip_edge_cases() {
    let jit = jit!(
        r#"
        package main

        #[attr_macro]
        macro RT(item Ast) Ast {
            return ast_parse_decls(ast_text(item))
        }

        type Flag struct {
            Ok bool
        }

        impl Flag {
            fn IsOk(self) bool {
                return self.Ok
            }
        }

        type Flags struct {
            A [2]bool
        }

        type BoxI struct {
            V int
        }

        type Holder struct {
            Items []int
        }

        type S struct {
            X int
        }

        fn Inc(n int) int {
            return n + 1
        }

        #[RT]
        fn Exercise() int {
            acc := 0

            // 1. Chained TupleIndex: (t.0).1
            t := ((10, 11), 99)
            acc = acc + (t.0).1

            // 2. Ptr & Func TypeConv: (*int)(&v), (fn(int) int)(Inc)
            v := 5
            p := (*int)(&v)
            f := (fn(int) int)(Inc)
            acc = acc + f(*p)

            // 3. Control-flow headers with postfix chains rooted at StructLit
            if (Flag{Ok: true}).Ok {
                acc = acc + 10
            }
            if (Flag{Ok: true}).IsOk() {
                acc = acc + 20
            }
            if (Flags{A: [2]bool{false, true}}).A[1] {
                acc = acc + 30
            }
            match (BoxI{V: 33}).V {
                33 => { acc = acc + 33 }
                _ => { acc = acc + 0 }
            }
            for _, item := range (Holder{Items: []int{1, 2, 3}}).Items {
                acc = acc + item
            }
            for s := (S{X: 1}); s.X < 2; s = (S{X: 2}) {
                acc = acc + s.X
            }

            return acc
        }

        fn Run() int {
            // 11 + 6 + 10 + 20 + 30 + 33 + 6 + 1 = 117
            return Exercise()
        }
    "#
    );

    assert_eq!(jit.call_i64("Run"), 11 + 6 + 10 + 20 + 30 + 33 + 6 + 1);
}

#[test]
fn regression_m4a_fix7_step5_outer_to_inner_drop_suppresses_inner_macro_call() {
    let jit = jit!(
        r#"
        package main

        #[attr_macro]
        macro Keep(item Ast) Ast {
            return item
        }

        #[attr_macro]
        macro Drop(item Ast) Ast {
            return ast_parse_decls("")
        }

        #[Keep]
        #[Drop]
        fn Dead() int {
            return NonExistent!()
        }

        fn Run() int {
            return 42
        }
    "#
    );

    assert_eq!(jit.call_i64("Run"), 42);
}

#[test]
fn regression_m4a_fix8_exact_64_stacked_attrs_succeed_and_65_emits_e0273_with_real_span() {
    let attrs_64 = "#[Pass]\n".repeat(64);
    let src_64 = format!(
        r#"
        package main

        #[attr_macro]
        macro Pass(item Ast) Ast {{
            return item
        }}

        #[attr_macro]
        macro Drop(item Ast) Ast {{
            return ast_parse_decls("")
        }}

        // Dead dropped fn containing a MacroCall must NOT cause a false E0273 at round 64.
        #[Drop]
        fn Dead() int {{
            return NonExistent!()
        }}

        {attrs_64}fn Ok64() int {{
            return 64
        }}
    "#
    );
    let jit_64 = mink_test_support::compile_jit_from_source(&src_64);
    assert_eq!(jit_64.call_i64("Ok64"), 64);

    let attrs_65 = "#[Pass]\n".repeat(65);
    let src_65 = format!(
        r#"
        package main

        #[attr_macro]
        macro Pass(item Ast) Ast {{
            return item
        }}

        {attrs_65}fn TooMany65() int {{
            return 65
        }}
    "#
    );
    let out_65 = mink_driver::check_source("test65.mink", &src_65);
    let e0273 = out_65
        .diagnostics
        .iter()
        .find(|d| d.code.as_deref() == Some("E0273"))
        .expect("65 stacked attrs must emit E0273");
    assert!(
        e0273.labels.iter().any(|l| !l.span.is_dummy()),
        "E0273 must carry a real non-dummy span, got: {e0273:?}"
    );
    let rendered = out_65.render_diagnostics_plain();
    assert!(
        !rendered.contains("OutOfBounds"),
        "E0273 diagnostic failed to render cleanly:\n{rendered}"
    );
}

#[test]
fn regression_m4a_fix10_exhaustive_splice_sites_and_hygienic_match_and_field_splices() {
    // 1. Negative cases: every newly audited ident & return-type splice position emits crisp E0272
    //    with ZERO `__mink_ast_splice_` leaks into diagnostics or AST and ZERO cascade E0102.
    let neg_cases: &[(&str, &str)] = &[
        (
            "match_decl_pat",
            r#"
            package main
            #[attr_macro]
            macro Bad(item Ast) Ast {
                s := ast_splice(item)
                return ast_parse_decls("fn Run(v int) int { match v { " + s + " => { return 1 } } }")
            }
            #[Bad] type S struct {}
            "#,
        ),
        (
            "field_attr_kv_key",
            r#"
            package main
            #[attr_macro]
            macro Bad(item Ast) Ast {
                s := ast_splice(item)
                return ast_parse_decls("type Out struct {\n    #[json(" + s + " = 1)]\n    X int\n}")
            }
            #[Bad] type S struct {}
            "#,
        ),
        (
            "field_attr_name",
            r#"
            package main
            #[attr_macro]
            macro Bad(item Ast) Ast {
                s := ast_splice(item)
                return ast_parse_decls("type Out struct {\n    #[" + s + "]\n    X int\n}")
            }
            #[Bad] type S struct {}
            "#,
        ),
        (
            "decl_attr_name",
            r##"
            package main
            #[attr_macro]
            macro Bad(item Ast) Ast {
                s := ast_splice(item)
                return ast_parse_decls("#[" + s + "]\nfn F() {}")
            }
            #[Bad] type S struct {}
            "##,
        ),
        (
            "decl_attr_qualified_name",
            r##"
            package main
            #[attr_macro]
            macro Bad(item Ast) Ast {
                s := ast_splice(item)
                return ast_parse_decls("#[attrs." + s + "]\nfn F() {}")
            }
            #[Bad] type S struct {}
            "##,
        ),
        (
            "iface_assoc_type",
            r#"
            package main
            #[attr_macro]
            macro Bad(item Ast) Ast {
                s := ast_splice(item)
                return ast_parse_decls("type I interface {\n    type " + s + "\n}")
            }
            #[Bad] type S struct {}
            "#,
        ),
        (
            "impl_assoc_type",
            r#"
            package main
            type I interface { type Out }
            type Box struct {}
            #[attr_macro]
            macro Bad(item Ast) Ast {
                s := ast_splice(item)
                return ast_parse_decls("impl I for Box {\n    type " + s + " = int\n}")
            }
            #[Bad] type S struct {}
            "#,
        ),
        (
            "struct_lit_field",
            r#"
            package main
            type P struct { X int }
            #[attr_macro]
            macro Bad(item Ast) Ast {
                s := ast_splice(item)
                return ast_parse_decls("fn F() P { return P{" + s + ": 1} }")
            }
            #[Bad] type S struct {}
            "#,
        ),
        (
            "member_field",
            r#"
            package main
            type P struct { X int }
            #[attr_macro]
            macro Bad(item Ast) Ast {
                s := ast_splice(item)
                return ast_parse_decls("fn F(p P) int { return p." + s + " }")
            }
            #[Bad] type S struct {}
            "#,
        ),
        (
            "member_method",
            r#"
            package main
            type P struct { X int }
            #[attr_macro]
            macro Bad(item Ast) Ast {
                b := ast_splice(ast_fn_body(item))
                return ast_parse_decls("fn F(p P) int { return p." + b + "() }")
            }
            #[Bad] fn Dummy() {}
            "#,
        ),
        (
            "match_struct_pat_field",
            r#"
            package main
            type P struct { X int }
            #[attr_macro]
            macro Bad(item Ast) Ast {
                s := ast_splice(item)
                return ast_parse_decls("fn F(p P) int { match p { P{" + s + ": a} => { return a } } }")
            }
            #[Bad] type S struct {}
            "#,
        ),
        (
            "match_struct_pat_shorthand",
            r#"
            package main
            type P struct { X int }
            #[attr_macro]
            macro Bad(item Ast) Ast {
                s := ast_splice(item)
                return ast_parse_decls("fn F(p P) int { match p { P{" + s + "} => { return 1 } } }")
            }
            #[Bad] type S struct {}
            "#,
        ),
        (
            "match_enum_variant",
            r#"
            package main
            type E enum { A }
            #[attr_macro]
            macro Bad(item Ast) Ast {
                s := ast_splice(item)
                return ast_parse_decls("fn F(e E) int { match e { E." + s + " => { return 1 } } }")
            }
            #[Bad] type S struct {}
            "#,
        ),
        (
            "top_qualified_macro_call",
            r#"
            package main
            #[attr_macro]
            macro Bad(item Ast) Ast {
                s := ast_splice(item)
                return ast_parse_decls("pkg." + s + "!()")
            }
            #[Bad] type S struct {}
            "#,
        ),
        (
            "fn_stmt_splice_before_lbrace",
            r#"
            package main
            #[attr_macro]
            macro Bad(item Ast) Ast {
                b := ast_splice(ast_fn_body(item))
                return ast_parse_decls("fn F() " + b + " {}")
            }
            #[Bad] fn Dummy() {}
            "#,
        ),
        (
            "fn_decl_dot_bar_before_lbrace",
            r#"
            package main
            #[attr_macro]
            macro Bad(item Ast) Ast {
                s := ast_splice(item)
                return ast_parse_decls("fn F() " + s + ".Bar {}")
            }
            #[Bad] type S struct {}
            "#,
        ),
        (
            "fn_decl_bracket_before_lbrace",
            r#"
            package main
            #[attr_macro]
            macro Bad(item Ast) Ast {
                s := ast_splice(item)
                return ast_parse_decls("fn F() " + s + "[int] {}")
            }
            #[Bad] type S struct {}
            "#,
        ),
    ];

    for &(label, src) in neg_cases {
        let out = mink_driver::check_source("test.mink", src);
        let codes: Vec<_> = out
            .diagnostics
            .iter()
            .filter_map(|d| d.code.as_deref())
            .collect();
        assert!(
            codes.contains(&"E0272"),
            "case `{label}` expected E0272, got codes={codes:?}, rendered:\n{}",
            out.render_diagnostics_plain()
        );
        assert!(
            !codes.contains(&"E0102"),
            "case `{label}` produced cascade E0102: {codes:?}"
        );
        for d in out.diagnostics.iter() {
            assert!(
                !d.message.contains("__mink_ast_splice_"),
                "case `{label}` leaked splice placeholder in diagnostic: {}",
                d.message
            );
        }
        let formatted_ast = out.ast.format(&out.interner);
        assert!(
            !formatted_ast.contains("__mink_ast_splice_"),
            "case `{label}` leaked splice placeholder in AST:\n{formatted_ast}"
        );
    }

    // 2. Positive hygienic ident splices in match patterns, struct pattern shorthand,
    //    struct literals, field access, and method calls.
    let jit = jit!(
        r#"
        package main

        type Point struct {
            X int
            Y int
        }

        impl Point {
            fn Sum(*self) int {
                return self.X + self.Y
            }
        }

        macro MatchVal(e Ast, step Ast) Ast {
            ex := ast_splice(e)
            v := ast_splice(ast_call_ident("v"))
            b := ast_splice(step)
            return ast_parse_stmt("match " + ex + " { " + v + " => { (" + b + ")() } }")
        }

        macro MatchStructShorthand(p Ast, step Ast) Ast {
            ps := ast_splice(p)
            fx := ast_splice(ast_call_ident("X"))
            b := ast_splice(step)
            return ast_parse_stmt("match " + ps + " { Point{" + fx + ", ..} => { (" + b + ")() } }")
        }

        macro BuildAndRead(a Ast, b Ast) Ast {
            as_ := ast_splice(a)
            bs_ := ast_splice(b)
            fx := ast_splice(ast_ident("X"))
            fy := ast_splice(ast_ident("Y"))
            m := ast_splice(ast_ident("Sum"))
            code := "fn() int { p := Point{" + fx + ": " + as_ + ", " + fy + ": " + bs_ + "}\n return p." + fx + " + p." + m + "() }()"
            return ast_parse_expr(code)
        }

        fn Run() int {
            res := 0
            MatchVal!(42, fn() { res = res + v })
            p := Point{X: 10, Y: 5}
            MatchStructShorthand!(p, fn() { res = res + X })
            // 42 + 10 + (3 + (3 + 4)) = 62
            return res + BuildAndRead!(3, 4)
        }
    "#
    );

    assert_eq!(jit.call_i64("Run"), 62);
}

#[test]
fn regression_m4a_fix11_ct_interface_bounds_and_impl_interface_never_shadowed_by_type_params() {
    let jit = jit_packages!([
        "pkg/pkg.mink" => r#"
            package pkg

            type CtIface interface {
                fn Inspect(*self, n Ast) string
            }
        "#,
        "main.mink" => r#"
            package main

            import "pkg"

            type Base interface {
                fn Inspect(*self, n Ast) string
            }

            type I interface {
                Base
            }

            // 1. Struct type param named `I` bounded by compile-time interface `I`.
            type Wrap[I I] struct {
                Val I
            }

            // 2. Generic fn with `[T I, I]` where type param `I` matches ct interface `I`.
            fn UseI[T I, I](x T, y I) int {
                _ = x
                _ = y
                return 1
            }

            // 3. `impl[I] I for Box[I]` where impl type param `I` shares name with ct interface `I`.
            type Box[T] struct {
                Val T
            }

            impl[T] Base for Box[T] {
                fn Inspect(*self, n Ast) string {
                    return ast_name(n)
                }
            }

            impl[I] I for Box[I] {}

            // 4. Mixed inherent `impl[I] Rt[I]`: keep runtime `Val`, strip ct method `Helper[T I]`.
            type Rt[T] struct {
                V T
            }

            impl[I] Rt[I] {
                fn Val(*self) I {
                    return self.V
                }

                fn Helper[T I](*self, x T) int {
                    _ = x
                    return 1
                }
            }

            // 5. Cross-package compile-time interface bound shadowed by type param named `pkg`.
            type CrossWrap[pkg pkg.CtIface] struct {
                Val pkg
            }

            #[attr_macro]
            macro Touch(item Ast) Ast {
                b := Box[int]{Val: 1}
                w := Wrap[Box[int]]{Val: b}
                _ = w.Val.Inspect(item)
                _ = UseI[Box[int], int](b, 2)
                rt := Rt[int]{V: 3}
                _ = rt.Helper[Box[int]](b)
                return item
            }

            #[Touch]
            fn Run() int {
                r := Rt[int]{V: 40}
                b := Box[int]{Val: 2}
                return r.Val() + b.Val
            }
        "#,
    ]);

    assert_eq!(jit.call_i64("Run"), 42);
}

#[test]
fn regression_m4a_fix12_for_range_per_binding_hygiene() {
    let jit = jit!(
        r#"
        package main

        // Attack A: macro-local `i` + caller-context `v`, macro references its own `i`.
        macro EachWithCallerVal(xs Ast, step Ast) Ast {
            x := ast_splice(xs)
            v := ast_splice(ast_call_ident("v"))
            b := ast_splice(step)
            code := "for i, " + v + " := range " + x + " {\n    _ = i\n    (" + b + ")()\n}"
            return ast_parse_stmt(code)
        }

        // Attack B: caller-context `i` + macro-local `v`, macro references its own `v`.
        macro EachWithCallerIdx(xs Ast, step Ast) Ast {
            x := ast_splice(xs)
            idx := ast_splice(ast_call_ident("i"))
            b := ast_splice(step)
            code := "for " + idx + ", v := range " + x + " {\n    _ = v\n    (" + b + ")()\n}"
            return ast_parse_stmt(code)
        }

        // Attack C: silent capture test — caller's `i` (1000) must NOT be captured by macro's `i`.
        macro EachSilentCapture(xs Ast, step Ast) Ast {
            x := ast_splice(xs)
            v := ast_splice(ast_call_ident("v"))
            b := ast_splice(step)
            code := "for i, " + v + " := range " + x + " {\n    (" + b + ")()\n}"
            return ast_parse_stmt(code)
        }

        // Attack D: same symbol `x` in macro context (index) and caller context (value) — distinct!
        macro EachSameNameDistinctCtx(xs Ast, step Ast) Ast {
            x_iter := ast_splice(xs)
            x_val := ast_splice(ast_call_ident("x"))
            b := ast_splice(step)
            code := "for x, " + x_val + " := range " + x_iter + " {\n    _ = x\n    (" + b + ")()\n}"
            return ast_parse_stmt(code)
        }

        fn TestA() int {
            xs := []int{10, 20, 30}
            i := 1000
            sum := 0
            EachWithCallerVal!(xs, fn() { sum += v + i })
            return sum
        }

        fn TestB() int {
            xs := []int{10, 20, 30}
            v := 500
            sum := 0
            EachWithCallerIdx!(xs, fn() { sum += i + v })
            return sum
        }

        fn TestC() int {
            xs := []int{10, 20, 30}
            i := 1000
            sum := 0
            EachSilentCapture!(xs, fn() { sum += v + i })
            return sum
        }

        fn TestD() int {
            xs := []int{10, 20, 30}
            sum := 0
            EachSameNameDistinctCtx!(xs, fn() { sum += x })
            return sum
        }
    "#
    );

    assert_eq!(jit.call_i64("TestA"), 3060);
    assert_eq!(jit.call_i64("TestB"), 1503);
    assert_eq!(jit.call_i64("TestC"), 3060);
    assert_eq!(jit.call_i64("TestD"), 60);

    // Same-context duplicate `for x, x := range xs` must still emit E0204.
    let dup_out = mink_driver::check_source(
        "dup_range.mink",
        r#"
        package main
        fn Bad() {
            xs := []int{1, 2}
            for x, x := range xs {
                _ = x
            }
        }
        "#,
    );
    assert!(
        dup_out
            .diagnostics
            .iter()
            .any(|d| d.code.as_deref() == Some("E0204")),
        "expected E0204 for duplicate same-context for-range bindings, got:\n{}",
        dup_out.render_diagnostics_plain()
    );
}

#[test]
fn regression_m4a_fix13_round64_extern_block_item_attr_emits_e0277_without_duplicates() {
    let attrs_63 = "#[Pass]\n".repeat(63);
    let cases = [
        (
            "round0_direct",
            r#"
            package main
            extern "C" {
                #[pkg.MyAttr]
                fn foo()
            }
            "#
            .to_owned(),
        ),
        (
            "round1_emitted",
            r#"
            package main
            #[attr_macro]
            macro GenBadExt(item Ast) Ast {
                return ast_parse_decls("extern \"C\" {\n    #[pkg.MyAttr]\n    fn foo()\n}")
            }
            #[GenBadExt]
            fn Dummy() {}
            "#
            .to_owned(),
        ),
        (
            "round64_emitted",
            format!(
                r#"
                package main
                #[attr_macro]
                macro Pass(item Ast) Ast {{
                    return item
                }}
                #[attr_macro]
                macro GenBadExt(item Ast) Ast {{
                    return ast_parse_decls("extern \"C\" {{\n    #[pkg.MyAttr]\n    fn foo()\n}}")
                }}
                {attrs_63}#[GenBadExt]
                fn Dummy() {{}}
                "#
            ),
        ),
    ];

    for (label, src) in &cases {
        let out = mink_driver::check_source("extern_attr.mink", src);
        let e0277s: Vec<_> = out
            .diagnostics
            .iter()
            .filter(|d| d.code.as_deref() == Some("E0277"))
            .collect();
        assert_eq!(
            e0277s.len(),
            1,
            "case `{label}` expected exactly 1 E0277 (no missing/duplicate errors), got:\n{}",
            out.render_diagnostics_plain()
        );
        assert!(
            e0277s[0].message.contains("#[pkg.MyAttr]"),
            "case `{label}` expected #[pkg.MyAttr] in E0277, got: {}",
            e0277s[0].message
        );
        assert!(
            out.diagnostics
                .iter()
                .all(|d| d.code.as_deref() != Some("E0273")),
            "case `{label}` must emit E0277 rather than E0273, got:\n{}",
            out.render_diagnostics_plain()
        );
    }
}

#[test]
fn regression_m4a_fix14_hygienic_same_name_params_distinct_contexts_and_same_context_e0201() {
    // 1. Valid mixed-context same-name parameters on both `fn` AND closure (`CalcSame(4, 7) == 1408`).
    let jit = jit!(
        r##"
        package main

        #[attr_macro]
        macro AddSameNameSyntheticParam(item Ast) Ast {
            name := ast_name(item)
            orig_x := ast_splice(ast_param_ident(item, 0))
            body := ast_splice(ast_fn_body(item))
            code := "#[PreserveSameNameParams]\n" +
                "fn " + name + "(x int, " + orig_x + " int) int {\n" +
                "    f := fn(" + orig_x + " int) int " + body + "\n" +
                "    return x * 100 + f(" + orig_x + ")\n" +
                "}"
            return ast_parse_decls(code)
        }

        #[attr_macro]
        macro PreserveSameNameParams(item Ast) Ast {
            name := ast_name(item)
            p0 := ast_splice(ast_param_ident(item, 0))
            p1 := ast_splice(ast_param_ident(item, 1))
            body := ast_splice(ast_fn_body(item))
            code := "fn " + name + "(" + p0 + " int, " + p1 + " int) int {\n" +
                "    g := fn(" + p0 + " int, " + p1 + " int) int " + body + "\n" +
                "    return 1000 + g(" + p0 + ", " + p1 + ")\n" +
                "}"
            return ast_parse_decls(code)
        }

        #[AddSameNameSyntheticParam]
        fn CalcSame(x int) int {
            return x + 1
        }

        fn Run() int {
            return CalcSame(4, 7)
        }
    "##
    );

    assert_eq!(jit.call_i64("Run"), 1408);

    // 2. Genuine same-context duplicate parameters still emit E0201 on fn, closure, and extern fn.
    for (label, src) in [
        (
            "fn_dup",
            "package main\nfn Bad(x int, x int) int { return x }",
        ),
        (
            "closure_dup",
            "package main\nfn Bad() int { f := fn(x int, x int) int { return x }\n return f(1, 2) }",
        ),
        (
            "extern_fn_dup",
            "package main\nextern \"C\" fn bad_ext(x i32, x i32) i32",
        ),
    ] {
        let out = mink_driver::check_source("dup_param.mink", src);
        assert!(
            out.diagnostics
                .iter()
                .any(|d| d.code.as_deref() == Some("E0201")),
            "case `{label}` expected E0201, got:\n{}",
            out.render_diagnostics_plain()
        );
    }
}

#[test]
fn regression_m4a_fix15_fix16_for_post_splice_and_stmt_continuations_emit_e0272() {
    // 1. M4A-FIX-15: exact CHAL5-BUG-1 JIT miscompilation counterexample MUST fail with E0272
    //    (never compile with 0 errors and return 10!).
    let for_post_bad = mink_driver::check_source(
        "for_post_splice.mink",
        r#"
        package main

        macro LoopWithPostSplice(sum Ast) Ast {
            ci := ast_splice(ast_call_ident("i"))
            csum := ast_splice(sum)
            inc := ast_splice(ast_parse_stmt(ci + " += 1"))
            code := "for " + ci + " := 0; " + ci + " < 3; " + inc + " { " + csum + " += 10 }"
            return ast_parse_stmt(code)
        }

        fn Run() int {
            sum := 0
            LoopWithPostSplice!(sum)
            return sum
        }
        "#,
    );
    let codes: Vec<_> = for_post_bad
        .diagnostics
        .iter()
        .filter_map(|d| d.code.as_deref())
        .collect();
    assert_eq!(
        codes,
        vec!["E0272"],
        "for post stmt splice must fail cleanly with exact [\"E0272\"], got:\n{}",
        for_post_bad.render_diagnostics_plain()
    );
    assert!(
        for_post_bad.diagnostics.iter().all(|d| {
            !d.message.contains("__mink_ast_splice_")
                && d.labels
                    .iter()
                    .all(|lbl| !lbl.message.contains("__mink_ast_splice_"))
                && d.help
                    .as_deref()
                    .is_none_or(|h| !h.contains("__mink_ast_splice_"))
        }),
        "diagnostic text leaked raw splice placeholder:\n{}",
        for_post_bad.render_diagnostics_plain()
    );

    // 2. Remaining M4A-FIX-15 & M4A-FIX-16 counterexamples end-to-end through macro expansion.
    let e0272_cases = [
        (
            "for_cond_stmt",
            r#"
            package main
            macro Gen() Ast {
                s := ast_splice(ast_parse_stmt("x := 1"))
                return ast_parse_stmt("for " + s + " {}")
            }
            fn F() { Gen!() }
            "#,
        ),
        (
            "for_init_stmt_semi",
            r#"
            package main
            macro Gen() Ast {
                s := ast_splice(ast_parse_stmt("x := 1"))
                return ast_parse_stmt("for " + s + "; false; {}")
            }
            fn F() { Gen!() }
            "#,
        ),
        (
            "for_cond_stmt_eq",
            r#"
            package main
            macro Gen() Ast {
                s := ast_splice(ast_parse_stmt("x := 1"))
                return ast_parse_stmt("for " + s + " == true {}")
            }
            fn F() { Gen!() }
            "#,
        ),
        (
            "closure_two_stmt_splices",
            r#"
            package main
            macro Gen() Ast {
                s1 := ast_splice(ast_parse_stmt("x := 1"))
                s2 := ast_splice(ast_parse_stmt("y := 2"))
                return ast_parse_stmt("_ = fn() " + s1 + " " + s2)
            }
            fn F() { Gen!() }
            "#,
        ),
        (
            "fn_two_stmt_splices",
            r#"
            package main
            #[attr_macro]
            macro Gen(item Ast) Ast {
                _ = item
                s1 := ast_splice(ast_parse_stmt("x := 1"))
                s2 := ast_splice(ast_parse_stmt("y := 2"))
                return ast_parse_decls("fn G() " + s1 + " " + s2)
            }
            #[Gen]
            fn Placeholder() {}
            "#,
        ),
        (
            "stmt_send_continuation",
            r#"
            package main
            macro Gen() Ast {
                s := ast_splice(ast_parse_stmt("x := 1"))
                return ast_parse_stmt(s + " <- 1")
            }
            fn F() { Gen!() }
            "#,
        ),
        (
            "stmt_assign_continuation",
            r#"
            package main
            macro Gen() Ast {
                s := ast_splice(ast_parse_stmt("x := 1"))
                return ast_parse_stmt(s + " = 1")
            }
            fn F() { Gen!() }
            "#,
        ),
        (
            "stmt_compound_assign_continuation",
            r#"
            package main
            macro Gen() Ast {
                s := ast_splice(ast_parse_stmt("x := 1"))
                return ast_parse_stmt(s + " += 1")
            }
            fn F() { Gen!() }
            "#,
        ),
        (
            "stmt_multi_assign_continuation",
            r#"
            package main
            macro Gen() Ast {
                s := ast_splice(ast_parse_stmt("x := 1"))
                b := ast_splice(ast_call_ident("b"))
                return ast_parse_stmt(s + ", " + b + " = 1, 2")
            }
            fn F() { b := 0; Gen!(); _ = b }
            "#,
        ),
        (
            "stmt_add_continuation",
            r#"
            package main
            macro Gen() Ast {
                s := ast_splice(ast_parse_stmt("x := 1"))
                return ast_parse_stmt(s + " + 1")
            }
            fn F() { Gen!() }
            "#,
        ),
        (
            "stmt_field_continuation",
            r#"
            package main
            macro Gen() Ast {
                s := ast_splice(ast_parse_stmt("x := 1"))
                return ast_parse_stmt(s + ".X")
            }
            fn F() { Gen!() }
            "#,
        ),
        (
            "decl_assign_continuation",
            r#"
            package main
            macro Gen() Ast {
                d := ast_splice(ast_parse_decls("fn H() {}"))
                return ast_parse_stmt(d + " = 1")
            }
            fn F() { Gen!() }
            "#,
        ),
    ];

    for (label, src) in e0272_cases {
        let out = mink_driver::check_source("m4a_fix15_16.mink", src);
        let got: Vec<_> = out
            .diagnostics
            .iter()
            .filter_map(|d| d.code.as_deref())
            .collect();
        assert_eq!(
            got,
            vec!["E0272"],
            "case `{label}` expected exact [\"E0272\"], got codes={got:?}:\n{}",
            out.render_diagnostics_plain()
        );
        assert!(
            out.diagnostics.iter().all(|d| {
                !d.message.contains("__mink_ast_splice_")
                    && d.labels
                        .iter()
                        .all(|lbl| !lbl.message.contains("__mink_ast_splice_"))
                    && d.help
                        .as_deref()
                        .is_none_or(|h| !h.contains("__mink_ast_splice_"))
            }),
            "case `{label}` leaked splice placeholder into diagnostic text:\n{}",
            out.render_diagnostics_plain()
        );
    }

    // 3. Valid `for <body_splice>` and `for i := 0; i < 3; <body_splice>` continue executing cleanly.
    let jit = jit!(
        r#"
        package main

        macro RepeatThree(sum Ast) Ast {
            csum := ast_splice(sum)
            body := ast_splice(ast_parse_stmt(csum + " += 10\ni += 1"))
            return ast_parse_stmt("for i := 0; i < 3; " + body + "\n")
        }

        macro BreakOnce(sum Ast) Ast {
            csum := ast_splice(sum)
            body := ast_splice(ast_parse_stmt(csum + " += 5\nbreak"))
            return ast_parse_stmt("for " + body + "\n")
        }

        fn Run() int {
            sum := 0
            RepeatThree!(sum)
            BreakOnce!(sum)
            return sum
        }
    "#
    );
    assert_eq!(jit.call_i64("Run"), 35);
}

#[test]
fn regression_m4a_fix17_generic_constructor_never_shadowed_by_type_param() {
    // Covers all 10 subcases from m4a_chal_6 Defect 1 plus runtime non-stripping when a
    // type parameter named `CtBox` is used ONLY as a bare type parameter.
    let jit = jit!(
        r#"
        package main

        type RtTrait interface {
            fn Tag(*self) int
        }

        type CtBox[T] struct {
            Node Ast
            V T
        }
        type CtAlias[T] = []Ast
        type CtEnum[T] enum {
            Node(Ast)
            Val(T)
        }

        // Subcases 1-7: generic type constructors shadowed by identically named type params.
        type WrapStruct[CtBox] struct {
            A CtBox[int]
            B CtBox
        }
        fn UseGeneric[CtBox](a CtBox[int], b CtBox) int {
            _ = a.Node
            _ = b
            return a.V
        }
        type WrapAlias[CtBox] = CtBox[int]
        type WrapNewt[CtBox] CtBox[int]
        type WrapEnum[CtBox] enum {
            A(CtBox[int])
            B(CtBox)
        }
        type WrapCtAlias[CtAlias] struct {
            A CtAlias[int]
            B CtAlias
        }
        type WrapCtEnum[CtEnum] struct {
            A CtEnum[int]
            B CtEnum
        }

        // Subcase 8: mixed inherent impl with runtime `Val` + compile-time `Helper`.
        type Rt[T] struct {
            V T
        }
        impl[CtBox] Rt[CtBox] {
            fn Val(*self) CtBox {
                return self.V
            }
            fn Helper(*self, x CtBox[int]) int {
                _ = x.Node
                return x.V
            }
        }

        // Subcases 9-10: trait impl & inherent impl targeting `CtBox[CtBox]`.
        impl[CtBox] RtTrait for CtBox[CtBox] {
            fn Tag(*self) int {
                _ = self.Node
                return 7
            }
        }
        impl[CtBox] CtBox[CtBox] {
            fn GetNode(*self) Ast {
                return self.Node
            }
        }

        // Runtime-only struct using `CtBox` strictly as a bare type parameter MUST stay alive!
        type RtOnly[CtBox] struct {
            B CtBox
        }

        #[attr_macro]
        macro TouchAll(item Ast) Ast {
            b := CtBox[int]{Node: item, V: 10}
            w := WrapStruct[int]{A: b, B: 2}
            _ = UseGeneric[int](b, 3)
            var al WrapAlias[int] = b
            _ = al.V
            nt := WrapNewt[int](b)
            _ = CtBox[int](nt).V
            we := WrapEnum[int].A(b)
            match we {
                WrapEnum.A(inner) => { _ = inner.V }
                WrapEnum.B(v) => { _ = v }
            }
            wca := WrapCtAlias[int]{A: []Ast{item}, B: 1}
            _ = len(wca.A) + wca.B
            wce := WrapCtEnum[int]{A: CtEnum[int].Node(item), B: 1}
            _ = wce.B
            rt := Rt[int]{V: 5}
            _ = rt.Val() + rt.Helper(b) + b.Tag()
            _ = ast_name(b.GetNode())
            _ = w.A.V + w.B
            return item
        }

        #[TouchAll]
        fn Run() int {
            rt := Rt[int]{V: 20}
            ro := RtOnly[int]{B: 22}
            return rt.Val() + ro.B
        }
    "#
    );
    assert_eq!(jit.call_i64("Run"), 42);
}

#[test]
fn regression_m4a_fix18_concrete_assoc_projections_stripped_across_aliases_generics_and_packages() {
    // Covers all 8 subcases from m4a_chal_6 Defect 2, plus mixed inherent `impl` with `Self.Out`,
    // compile-time interface `impl CtProducer for CtProd { type Out = int }`, and runtime
    // `RtHold[pkg HasOut]` / `RtProd.Out` preservation.
    let jit = jit_packages!([
        "dep/dep.mink" => r#"
            package dep

            type Producer interface {
                type Out
                fn Produce(*self) Self.Out
            }

            type CtProd struct {
                X int
            }

            impl Producer for CtProd {
                type Out = Ast
                fn Produce(*self) Ast {
                    return ast_parse_expr("1")
                }
            }

            type GenProd[T] struct {
                X T
            }

            impl[T] Producer for GenProd[T] {
                type Out = Ast
                fn Produce(*self) Ast {
                    return ast_parse_expr("2")
                }
            }

            type Out struct {
                Node Ast
            }
        "#,
        "main.mink" => r#"
            package main

            import "dep"

            type Producer interface {
                type Out
                fn Produce(*self) Self.Out
            }

            type Consumer interface {
                type Item
                fn Consume(*self, x Self.Item) string
            }

            type CtProducer interface {
                type Tag
                fn Inspect(*self, n Ast) Self.Tag
            }

            type CtNode struct {
                N Ast
            }

            type CtProd struct {
                X int
            }
            impl Producer for CtProd {
                type Out = Ast
                fn Produce(*self) Ast {
                    return ast_parse_expr("1")
                }
            }
            impl CtProducer for CtProd {
                type Tag = int
                fn Inspect(*self, n Ast) int {
                    return len(ast_name(n))
                }
            }

            // Mixed inherent impl: runtime `GetX` kept, compile-time `UseOut` & `UseSelfOut` stripped.
            impl CtProd {
                fn GetX(*self) int {
                    return self.X
                }
                fn UseOut(*self, a CtProd.Out) string {
                    return ast_text(a)
                }
                fn UseSelfOut(*self, a Self.Out) string {
                    return ast_text(a)
                }
            }

            // Subcases 1-3: fn, type alias, struct field referencing `CtProd.Out`.
            fn TakeOut(a CtProd.Out) string {
                return ast_text(a)
            }
            type OutAlias = CtProd.Out
            type Holder struct {
                Node CtProd.Out
            }
            fn TakeTag(t CtProd.Tag) int {
                return t + 1
            }

            // Subcase 4: generic concrete projection `GenProd[int].Out`.
            type GenProd[T] struct {
                X T
            }
            impl[T] Producer for GenProd[T] {
                type Out = Ast
                fn Produce(*self) Ast {
                    return ast_parse_expr("2")
                }
            }
            fn TakeGenOut(a GenProd[int].Out) string {
                return ast_text(a)
            }

            // Subcase 5: transitive `type Out = CtNode`.
            type TransProd struct {
                X int
            }
            impl Producer for TransProd {
                type Out = CtNode
                fn Produce(*self) CtNode {
                    return CtNode{N: ast_parse_expr("3")}
                }
            }
            type TransHolder struct {
                Node TransProd.Out
            }

            // Subcase 6: transparent alias `ProdAlias.Out`.
            type ProdAlias = CtProd
            fn TakeAliasOut(a ProdAlias.Out) string {
                return ast_text(a)
            }

            // Subcase 7: downstream `impl Consumer for CtCons { type Item = CtProd.Out }`.
            type CtCons struct {
                Y int
            }
            impl Consumer for CtCons {
                type Item = CtProd.Out
                fn Consume(*self, x CtProd.Out) string {
                    return ast_text(x)
                }
            }
            fn TakeConsItem(x CtCons.Item) string {
                return ast_text(x)
            }

            // Subcase 8: cross-package `dep.CtProd.Out` & `dep.GenProd[int].Out`.
            type CrossHolder struct {
                A dep.CtProd.Out
                B dep.GenProd[int].Out
            }

            // Runtime control 1: `RtHold[dep HasOut]` shadowing imported package `dep` MUST stay alive!
            type HasOut interface {
                type Out
                fn Get(*self) Self.Out
            }
            type RtNum struct {
                V int
            }
            impl HasOut for RtNum {
                type Out = int
                fn Get(*self) int {
                    return self.V
                }
            }
            type RtHold[dep HasOut] struct {
                X dep.Out
            }
            fn ReadRtOut(v RtNum.Out) int {
                return v
            }

            #[attr_macro]
            macro TouchAssoc(item Ast) Ast {
                p := CtProd{X: 1}
                node := p.Produce()
                _ = TakeOut(node)
                _ = p.UseOut(node)
                _ = p.UseSelfOut(node)
                _ = TakeTag(p.Inspect(item))
                gp := GenProd[int]{X: 2}
                _ = TakeGenOut(gp.Produce())
                tp := TransProd{X: 3}
                _ = ast_text(tp.Produce().N)
                _ = TakeAliasOut(node)
                cc := CtCons{Y: 4}
                _ = cc.Consume(node)
                _ = TakeConsItem(node)
                dp := dep.CtProd{X: 5}
                dgp := dep.GenProd[int]{X: 6}
                _ = ast_text(dp.Produce()) + ast_text(dgp.Produce())
                return item
            }

            #[TouchAssoc]
            fn Run() int {
                p := CtProd{X: 10}
                dp := dep.CtProd{X: 11}
                cc := CtCons{Y: 12}
                rh := RtHold[RtNum]{X: 9}
                return p.GetX() + dp.X + cc.Y + ReadRtOut(rh.X)
            }
        "#,
    ]);
    assert_eq!(jit.call_i64("Run"), 42);
}

#[test]
fn regression_m4a_fix19_compile_time_const_stripping_and_var_preservation() {
    // 1. Compile-time `const`s (annotated with ct alias, assoc projection, conversion, or
    //    transitively referencing another stripped ct `const` across packages, plus `[Magic]int`
    //    array type) are cleanly stripped, while runtime `const`s sharing a name with a ct `type`
    //    are preserved!
    let jit = jit_packages!([
        "dep/dep.mink" => r#"
            package dep

            type CtIface interface {
                fn Inspect(*self, n Ast) string
            }
            type CtImpl struct {}
            impl CtIface for CtImpl {
                fn Inspect(*self, n Ast) string {
                    return ast_name(n)
                }
            }
            type CtAlias[T CtIface] = int
            const DepMagic CtAlias[CtImpl] = 20
        "#,
        "main.mink" => r#"
            package main

            import "dep"

            type CtIface interface {
                fn Inspect(*self, n Ast) string
            }
            type CtImpl struct {}
            impl CtIface for CtImpl {
                fn Inspect(*self, n Ast) string {
                    return ast_name(n)
                }
            }
            type CtAlias[T CtIface] = int
            type CtInt = CtAlias[CtImpl]

            const Magic CtAlias[CtImpl] = 4
            const Magic2 = Magic + 1
            const MagicConv = CtInt(10)
            const CrossMagic = dep.DepMagic + Magic2 + MagicConv

            // Compile-time array type referencing stripped `const Magic` is also stripped cleanly.
            type CtBuf struct {
                Data [Magic]int
            }

            // Runtime `const` sharing a name with a compile-time `type` MUST stay alive!
            type SameName struct {
                Node Ast
            }
            const SameName = 6
            const DerivedRuntime = SameName + 1

            #[attr_macro]
            macro EmitMagic(item Ast) Ast {
                _ = item
                buf := CtBuf{Data: [4]int{1, 2, 3, 4}}
                total := CrossMagic + buf.Data[0]
                return ast_parse_decls("fn FromMacro() int { return " + int_to_string(total) + " }")
            }

            #[EmitMagic]
            fn Placeholder() {}

            fn Run() int {
                return FromMacro() + DerivedRuntime
            }
        "#,
    ]);
    // CrossMagic = 20 + (4 + 1) + 10 = 35; total = 35 + 1 = 36; DerivedRuntime = 6 + 1 = 7; 36 + 7 = 43.
    assert_eq!(jit.call_i64("Run"), 43);

    // 2. Runtime `var` globals mentioning `Ast` MUST NOT be stripped (still emit E0276!).
    let bad_var = mink_driver::check_source(
        "var_ast.mink",
        r#"
        package main
        var Bad Ast = ast_parse_expr("1")
        fn Run() int { return 0 }
        "#,
    );
    assert!(
        bad_var
            .diagnostics
            .iter()
            .any(|d| d.code.as_deref() == Some("E0276")),
        "runtime `var` mentioning `Ast` must still emit E0276, got:\n{}",
        bad_var.render_diagnostics_plain()
    );
}

#[test]
fn regression_m4a_iter5_two_interface_same_assoc_collision_matrix() {
    // 1. `CtIface` declared BEFORE `RtIface` on `Item`, plus `ItemOutAlias`, `Wrap`, `const C`,
    //    and `ReadRt(x Item.Out) int` — all runtime uses resolve cleanly to `RtIface.Out = int`!
    let jit_ct_before_rt = jit!(
        r#"
        package main

        type CtIface interface { type Out }
        type RtIface interface { type Out }
        type Item struct {}

        impl CtIface for Item { type Out = Ast }
        impl RtIface for Item { type Out = int }

        type OutOf[T RtIface] = T.Out
        type ItemOutAlias = OutOf[Item]
        type Wrap struct { Val ItemOutAlias }
        const C ItemOutAlias = 40

        fn ReadRt(x Item.Out) int {
            w := Wrap{Val: x}
            return w.Val + C
        }

        macro Keep(x Ast) Ast { return x }

        fn Run() int {
            return Keep!(ReadRt(2))
        }
        "#
    );
    assert_eq!(jit_ct_before_rt.call_i64("Run"), 42);

    // 2. `RtIface` declared BEFORE `CtIface` on `Item`.
    let jit_rt_before_ct = jit!(
        r#"
        package main

        type RtIface interface { type Out }
        type CtIface interface { type Out }
        type Item struct {}

        impl RtIface for Item { type Out = int }
        impl CtIface for Item { type Out = Ast }

        fn ReadS(x Item.Out) int { return x + 2 }

        macro Keep(x Ast) Ast { return x }

        fn Run() int { return Keep!(ReadS(40)) }
        "#
    );
    assert_eq!(jit_rt_before_ct.call_i64("Run"), 42);

    // 3. Nested shadowed assoc `S.M.Out` (`CtMid` before `RtMid`, `S.M` switches `CtTarget -> RtTarget`).
    let jit_nested = jit!(
        r#"
        package main

        type CtTarget struct { N Ast }
        type RtTarget struct {}
        type CtMid interface { type M }
        type RtMid interface { type M }
        type HasOut interface { type Out }
        type S struct {}

        impl CtMid for S { type M = CtTarget }
        impl RtMid for S { type M = RtTarget }
        impl HasOut for CtTarget { type Out = Ast }
        impl HasOut for RtTarget { type Out = int }

        fn ReadNested(x S.M.Out) int { return x + 1 }

        macro Keep(x Ast) Ast { return x }

        fn Run() int { return Keep!(ReadNested(41)) }
        "#
    );
    assert_eq!(jit_nested.call_i64("Run"), 42);

    // 4. Bounded generic CT impl `impl[T CtTag] Producer for Box[T] { type Out = Ast }`
    //    + `impl[T] RtOut for Box[T] { type Out = T }` + `fn ReadBox(x Box[int].Out) int`.
    let jit_bounded_box = jit!(
        r#"
        package main

        type CtTag interface { fn Node(*self) Ast }
        type Producer interface { type Out }
        type RtOut interface { type Out }
        type Box[T] struct { V T }

        impl[T CtTag] Producer for Box[T] { type Out = Ast }
        impl[T] RtOut for Box[T] { type Out = T }

        fn ReadBox(x Box[int].Out) int { return x + 5 }

        macro Keep(x Ast) Ast { return x }

        fn Run() int { return Keep!(ReadBox(37)) }
        "#
    );
    assert_eq!(jit_bounded_box.call_i64("Run"), 42);

    // 5. Unbounded blanket `impl[T] CtIface for T { type Out = Ast }` BEFORE
    //    `impl RtIface for RtNum { type Out = int }` alongside:
    //    - `ReadRt(x RtNum.Out) int` (SURVIVES!)
    //    - `TakeCt(x CtOnly.Out) string` (STRIPPED!)
    //    - `type Mixed struct { A CtOnly.Out; B RtNum.Out }` (STRIPPED!)
    //    - `type BadMap struct { M map[RtNum.Out]int; B CtOnly.Out }` (STRIPPED!)
    let jit_unbounded_blanket = jit!(
        r#"
        package main

        type CtIface interface { type Out }
        type RtIface interface { type Out }
        type RtNum struct {}
        type CtOnly struct {}

        impl[T] CtIface for T { type Out = Ast }
        impl RtIface for RtNum { type Out = int }

        fn TakeCt(x CtOnly.Out) string { return ast_text(x) }
        type Mixed struct { A CtOnly.Out; B RtNum.Out }
        type BadMap struct { M map[RtNum.Out]int; B CtOnly.Out }

        fn ReadRt(x RtNum.Out) int { return x + 12 }

        macro Keep(x Ast) Ast {
            _ = TakeCt(x)
            return x
        }

        fn Run() int { return Keep!(ReadRt(30)) }
        "#
    );
    assert_eq!(jit_unbounded_blanket.call_i64("Run"), 42);

    // 6. Pass-1b middle ordering (`impl CtIface for Item`, `impl Carrier for Other { Val = Item.Out }`,
    //    `impl RtIface for Item`) AND trait-impl method signature CT alias (`impl RtGetter for Foo { fn Get(*self) CtAlias[CtImpl] }`).
    let jit_middle_and_method = jit!(
        r#"
        package main

        type CtIface interface { type Out }
        type RtIface interface { type Out }
        type Carrier interface { type Val }
        type Item struct {}
        type Other struct {}

        impl CtIface for Item { type Out = Ast }
        impl Carrier for Other { type Val = Item.Out }
        impl RtIface for Item { type Out = int }

        type CtNodeIface interface { fn Node(*self) Ast }
        type CtImpl struct {}
        impl CtNodeIface for CtImpl { fn Node(*self) Ast { return ast_parse_expr("1") } }
        type CtAlias[T CtNodeIface] = int

        type RtGetter interface { fn Get(*self) int }
        type Foo struct {}
        impl RtGetter for Foo {
            fn Get(*self) CtAlias[CtImpl] {
                return 99
            }
        }

        fn ReadOther(x Other.Val) int { return x + 2 }

        macro Keep(x Ast) Ast { return x }

        fn Run() int { return Keep!(ReadOther(40)) }
        "#
    );
    assert_eq!(jit_middle_and_method.call_i64("Run"), 42);
}

#[test]
fn regression_m4a_iter5_chal8_defect1_exact_target_matching_no_false_strips() {
    // Defect 1a: Bounded blanket `impl[T Marker] CtProducer for T { type Out = Ast }` + unrelated `RtNum.Out`.
    // Defect 1b: Deferred-assoc `impl Producer for AliasItem[PtIter]` AND 35-level alias chain `A35..A0` + `RtNum.Out`.
    // Defect 1c: Named-const `[N]int` (`N = 3`) vs `[M]int` (`M = 4`).
    // Defect 1d: Distinct `fn(int) int` vs `fn(string) bool` impls.
    // Defect 1e: `Pair[T, T]` vs `Pair[T, Box[T]]` with rigid generic `fn ReadPair[U](x Pair[U, Box[U]].Out) int`.
    let mut alias_chain = String::new();
    alias_chain.push_str("type A0 = Point\n");
    for k in 1..=35 {
        alias_chain.push_str(&format!("type A{k} = A{}\n", k - 1));
    }

    let src = format!(
        r#"
        package main

        type Marker interface {{ fn Mark(*self) int }}
        type CtProducer interface {{ type Out }}
        type Producer interface {{ type Out }}
        type RtNum struct {{}}
        type CtTagged struct {{}}
        type Point struct {{}}
        type PtIter struct {{}}
        type Iter interface {{ type Item }}
        type AliasItem[T Iter] = T.Item
        {alias_chain}

        impl Marker for CtTagged {{ fn Mark(*self) int {{ return 1 }} }}
        impl[T Marker] CtProducer for T {{ type Out = Ast }}
        impl Producer for RtNum {{ type Out = int }}

        impl Iter for PtIter {{ type Item = A35 }}
        impl Producer for AliasItem[PtIter] {{ type Out = Ast }}
        fn TakePtOut(x Point.Out) string {{ return ast_text(x) }}

        const N = 3
        const M = 4
        type Arr3 = [3]int
        type Arr4 = [4]int
        impl Producer for [N]int {{ type Out = Ast }}
        impl Producer for [M]int {{ type Out = int }}
        fn Take3(x Arr3.Out) string {{ return ast_text(x) }}
        fn Read4(x Arr4.Out) int {{ return x }}

        type Fn1 = fn(int) int
        type Fn2 = fn(string) bool
        impl Producer for fn(int) int {{ type Out = Ast }}
        impl Producer for fn(string) bool {{ type Out = int }}
        fn TakeF1(x Fn1.Out) string {{ return ast_text(x) }}
        fn ReadF2(x Fn2.Out) int {{ return x }}

        type Box[T] struct {{ V T }}
        type Pair[A, B] struct {{ First A; Second B }}
        impl[T] Producer for Pair[T, T] {{ type Out = Ast }}
        impl[T] Producer for Pair[T, Box[T]] {{ type Out = int }}
        fn ReadPair[U](x Pair[U, Box[U]].Out) int {{ return x }}

        fn ReadRt(x RtNum.Out) int {{ return x }}

        macro Keep(x Ast) Ast {{
            _ = TakePtOut(x)
            _ = Take3(x)
            _ = TakeF1(x)
            return x
        }}

        fn Run() int {{
            return Keep!(ReadRt(10) + Read4(11) + ReadF2(12) + ReadPair[string](9))
        }}
        "#
    );

    let jit = mink_test_support::compile_jit_from_source(&src);
    assert_eq!(jit.call_i64("Run"), 42);
}

#[test]
fn regression_m4a_iter5_chal8_defect2_downstream_ct_stripping() {
    // Covers ALL 4 Defect 2 cases (local + cross-package):
    // 2a: `Sub: Super` superinterface propagation (`impl Sub for CtProd` + `TakeSubOut(CtProd.SubOut)`).
    // 2b: Runtime generic alias `type MyOut[T Producer] = T.Out` (local, cross-pkg `dep.MyOut[CtProd]`,
    //     and `const Magic MyOut[CtProd]`).
    // 2c: Forwarding `impl[T Producer] Relay for Box[T] { type Inner = T.Out }` AND blanket
    //     `impl[T Producer] BlanketRelay for T { type Inner2 = T.Out }`.
    // 2d: Bounded generic nominal `type NeedProd[T Producer] struct { V T }` AND alias-hidden
    //     `type GenAlias[T Producer] = NeedMark[T.Out]` instantiated concretely.
    let jit = jit_packages!([
        "dep/dep.mink" => r#"
            package dep

            type Producer interface { type Out }
            type MyOut[T Producer] = T.Out
        "#,
        "main.mink" => r#"
            package main

            import "dep"

            type Super interface { type Out }
            type Sub interface {
                Super
                type SubOut
            }
            type CtProd struct {}
            type RtProd struct {}

            // 2a: Super -> Sub propagation
            impl Super for CtProd { type Out = Ast }
            impl Sub for CtProd { type SubOut = int }
            impl Super for RtProd { type Out = int }
            impl Sub for RtProd { type SubOut = int }
            fn TakeSubOut(x CtProd.SubOut) int { return x }
            fn ReadRtSubOut(x RtProd.SubOut) int { return x }

            // 2b: Generic runtime alias (local + cross-pkg + const)
            type MyOut[T dep.Producer] = T.Out
            type CtIntMarker interface { fn Node(*self) Ast }
            type CtIntHost struct {}
            impl CtIntMarker for CtIntHost { fn Node(*self) Ast { return ast_parse_expr("1") } }
            type CtIntAlias[T CtIntMarker] = int

            impl dep.Producer for CtProd { type Out = Ast }
            impl dep.Producer for RtProd { type Out = int }
            fn TakeMyOut(a MyOut[CtProd]) string { return ast_text(a) }
            fn TakeDepMyOut(a dep.MyOut[CtProd]) string { return ast_text(a) }
            const Magic CtIntAlias[CtIntHost] = 4
            fn ReadRtMyOut(a MyOut[RtProd], b dep.MyOut[RtProd]) int { return a + b }

            // 2c: Forwarding impls (Box[T] & blanket T)
            type Box[T] struct { V T }
            type Relay interface { type Inner }
            type BlanketRelay interface { type Inner2 }
            impl[T dep.Producer] Relay for Box[T] { type Inner = T.Out }
            impl[T dep.Producer] BlanketRelay for T { type Inner2 = T.Out }
            fn TakeRelay(x Box[CtProd].Inner) string { return ast_text(x) }
            fn TakeBlanketRelay(x CtProd.Inner2) string { return ast_text(x) }
            fn ReadRtRelay(x Box[RtProd].Inner, y RtProd.Inner2) int { return x + y }

            // 2d: Bounded generic nominal & alias-hidden bound (`GenAlias[T] = NeedMark[T.Out]`)
            type NeedProd[T dep.Producer] struct { V T }
            fn UseNeed(w NeedProd[CtProd]) int { _ = w; return 0 }

            type MarkSuper interface { fn Node(*self) Ast }
            type Mark interface { fn M(*self) int }
            type CtMark interface {
                Mark
                MarkSuper
            }
            type CtLeaf struct {}
            type RtLeaf struct {}
            type CtWrapper struct {}
            type RtWrapper struct {}
            impl dep.Producer for CtWrapper { type Out = CtLeaf }
            impl dep.Producer for RtWrapper { type Out = RtLeaf }
            impl MarkSuper for CtLeaf { fn Node(*self) Ast { return ast_parse_expr("1") } }
            impl Mark for CtLeaf { fn M(*self) int { return 1 } }
            impl CtMark for CtLeaf {}
            impl Mark for RtLeaf { fn M(*self) int { return 2 } }
            type NeedMark[T Mark] struct { V T }
            type NeedCtMark[T CtMark] struct { V T }
            type GenAlias[T dep.Producer] = NeedMark[T.Out]
            type GenCtAlias[T dep.Producer] = NeedCtMark[T.Out]
            type NeedProdWrap struct { W NeedProd[CtProd] }
            fn UseCtAlias(x GenCtAlias[CtWrapper]) int { _ = x; return 0 }
            fn UseRtAlias(x GenAlias[RtWrapper]) int { return x.V.M() }

            macro Keep(x Ast) Ast {
                _ = TakeSubOut(Magic)
                _ = TakeMyOut(x)
                _ = TakeDepMyOut(x)
                _ = TakeRelay(x)
                _ = TakeBlanketRelay(x)
                _ = UseNeed(NeedProd[CtProd]{V: CtProd{}})
                _ = UseCtAlias(NeedCtMark[CtLeaf]{V: CtLeaf{}})
                return x
            }

            fn Run() int {
                w := NeedProd[RtProd]{V: RtProd{}}
                _ = w
                return Keep!(
                    ReadRtSubOut(10) +
                    ReadRtMyOut(10, 10) +
                    ReadRtRelay(5, 5) +
                    UseRtAlias(NeedMark[RtLeaf]{V: RtLeaf{}}),
                )
            }
        "#,
    ]);
    assert_eq!(jit.call_i64("Run"), 42);
}

#[test]
fn regression_m4a_iter5_chal8_defect3_and_defect4_bound_assoc_and_const_conv_namespace() {
    // Defect 3a: Bounded blanket chain `HasMidA` vs `HasMidB`, `S1: TagB`, `TakeLeaf(S1.Mid.Leaf)` stripped.
    // Defect 3b: Unrelated bounded blanket `impl[T Marker] RtIface for T { Tag = int }` +
    //            `impl CtIface for CtProd { Tag = int }`, `TakeTag(CtProd.Tag)` stripped.
    // Defect 4: Local & cross-pkg `const RtVal = SameName(42)` / `dep.SameName(42)` with
    //           runtime `type SameName int` + compile-time `const SameName CtAlias[CtImpl] = 6`.
    let jit = jit_packages!([
        "dep/dep.mink" => r#"
            package dep

            type CtIface interface { fn Node(*self) Ast }
            type CtImpl struct {}
            impl CtIface for CtImpl { fn Node(*self) Ast { return ast_parse_expr("1") } }
            type CtAlias[T CtIface] = int

            type SameName int
            const SameName CtAlias[CtImpl] = 6
        "#,
        "main.mink" => r#"
            package main

            import "dep"

            // Defect 3a
            type TagA interface { fn A(*self) int }
            type TagB interface { fn B(*self) int }
            type HasMidA interface { type Mid }
            type HasMidB interface { type Mid }
            type HasLeaf interface { type Leaf }
            type RtTarget struct {}
            type CtTarget struct {}
            type S1 struct {}

            impl TagB for S1 { fn B(*self) int { return 1 } }
            impl[T TagA] HasMidA for T { type Mid = RtTarget }
            impl[T TagB] HasMidB for T { type Mid = CtTarget }
            impl HasLeaf for RtTarget { type Leaf = int }
            impl HasLeaf for CtTarget { type Leaf = Ast }
            fn TakeLeaf(x S1.Mid.Leaf) string { return ast_text(x) }

            // Defect 3b
            type Marker interface { fn M(*self) int }
            type RtTagIface interface { type Tag }
            type CtTagIface interface {
                type Tag
                fn Node(*self) Ast
            }
            type CtProd struct {}
            impl[T Marker] RtTagIface for T { type Tag = int }
            impl CtTagIface for CtProd {
                type Tag = int
                fn Node(*self) Ast { return ast_parse_expr("1") }
            }
            fn TakeTag(t CtProd.Tag) int { return t }

            // Defect 4 (local + cross-pkg const conversion vs CT const of same name)
            type CtNode interface { fn N(*self) Ast }
            type CtH struct {}
            impl CtNode for CtH { fn N(*self) Ast { return ast_parse_expr("1") } }
            type CtAlias[T CtNode] = int

            type SameName int
            const SameName CtAlias[CtH] = 6
            const LocalRtVal = SameName(20)
            const CrossRtVal = dep.SameName(22)

            macro Keep(x Ast) Ast {
                _ = TakeLeaf(x)
                _ = TakeTag(1)
                return x
            }

            fn Run() int {
                return Keep!(int(LocalRtVal) + int(CrossRtVal))
            }
        "#,
    ]);
    assert_eq!(jit.call_i64("Run"), 42);
}

#[test]
fn regression_m4a_iter5_chal8_defect5_pathological_dag_scaling() {
    // 1. 14-level 3-way transparent alias diamond (`3^14 = 4,782,969` un-interned paths!)
    //    with macro + `type CtDummy struct { N Ast }` (bypassing Tier 2 fast path!).
    let mut alias_src = String::from(
        r#"
        package main
        type Triple[A, B, C] struct { X A; Y B; Z C }
        type CtDummy struct { N Ast }
        type A0 = int
        "#,
    );
    for k in 1..=14 {
        alias_src.push_str(&format!(
            "type A{k} = Triple[A{}, A{}, A{}]\n",
            k - 1,
            k - 1,
            k - 1
        ));
    }
    alias_src.push_str(
        r#"
        fn UseDiamond(p *A14) int { _ = p; return 42 }
        macro Keep(x Ast) Ast { return x }
        fn Run() int { return Keep!(42) }
        "#,
    );
    let t0 = std::time::Instant::now();
    let jit1 = mink_test_support::compile_jit_from_source(&alias_src);
    let elapsed1 = t0.elapsed();
    assert_eq!(jit1.call_i64("Run"), 42);
    assert!(
        elapsed1.as_millis() < 250,
        "14-level 3-way alias diamond took {elapsed1:?} (expected < 250ms)"
    );

    // 2. Depth-38 3-way assoc diamond (`T12 + C14`) with macro + `CtDummy`.
    let mut assoc_src = String::from(
        r#"
        package main
        type Triple[A, B, C] struct { X A; Y B; Z C }
        type CtDummy struct { N Ast }
        type Step interface { type Next }
        type T0 struct {}
        impl Step for T0 { type Next = int }
        "#,
    );
    for k in 1..=12 {
        assoc_src.push_str(&format!(
            "type T{k} struct {{}}\nimpl Step for T{k} {{ type Next = Triple[T{p}.Next, T{p}.Next, T{p}.Next] }}\n",
            p = k - 1
        ));
    }
    assoc_src.push_str("type C0 struct {}\nimpl Step for C0 { type Next = T12.Next }\n");
    for k in 1..=14 {
        assoc_src.push_str(&format!(
            "type C{k} struct {{}}\nimpl Step for C{k} {{ type Next = C{}.Next }}\n",
            k - 1
        ));
    }
    assoc_src.push_str(
        r#"
        fn UseAssoc(p *C14.Next) int { _ = p; return 42 }
        macro Keep(x Ast) Ast { return x }
        fn Run() int { return Keep!(42) }
        "#,
    );
    let t1 = std::time::Instant::now();
    let jit2 = mink_test_support::compile_jit_from_source(&assoc_src);
    let elapsed2 = t1.elapsed();
    assert_eq!(jit2.call_i64("Run"), 42);
    assert!(
        elapsed2.as_millis() < 250,
        "depth-38 assoc diamond took {elapsed2:?} (expected < 250ms)"
    );

    // 3. 12-level 3-way alias diamond inside an `interface` method signature (verifies
    //    `find_non_object_safe_ty` & `ty_contains_non_object_safe_iface` DAG memoization!).
    let mut iface_src = String::from(
        r#"
        package main
        type Triple[A, B, C] struct { X A; Y B; Z C }
        type CtDummy struct { N Ast }
        type A0 = int
        "#,
    );
    for k in 1..=12 {
        iface_src.push_str(&format!(
            "type A{k} = Triple[A{}, A{}, A{}]\n",
            k - 1,
            k - 1,
            k - 1
        ));
    }
    iface_src.push_str(
        r#"
        type BigIface interface {
            fn Take(*self, p *A12) int
        }
        macro Keep(x Ast) Ast { return x }
        fn Run() int { return Keep!(42) }
        "#,
    );
    let t2 = std::time::Instant::now();
    let jit3 = mink_test_support::compile_jit_from_source(&iface_src);
    let elapsed3 = t2.elapsed();
    assert_eq!(jit3.call_i64("Run"), 42);
    assert!(
        elapsed3.as_millis() < 250,
        "interface method 3-way diamond took {elapsed3:?} (expected < 250ms)"
    );
}

#[test]
fn regression_m4a_iter5_zero_swallowed_errors_and_tier1_derive_safety() {
    // 1. Tier 1 fast path: built-in `#[derive(Clone)]`-only file (NO `macro` defs) with
    //    `fn Bad(x Ast)` MUST NOT strip `Bad` and MUST emit `E0276`!
    let derive_only = mink_driver::check_source(
        "derive_only_ast.mink",
        r#"
        package main

        #[derive(Clone)]
        type Pt struct { X int }

        fn Bad(x Ast) string {
            return ast_text(x)
        }

        fn Run() int { return 0 }
        "#,
    );
    assert!(
        derive_only
            .diagnostics
            .iter()
            .any(|d| d.code.as_deref() == Some("E0276")),
        "derive-only file with `fn Bad(x Ast)` must emit E0276, got:\n{}",
        derive_only.render_diagnostics_plain()
    );

    // 2. Macro-bearing files with pre-existing broken runtime decls, duplicates, and exempt decls
    //    MUST preserve every single diagnostic!
    let cases: &[(&str, &str, &str)] = &[
        (
            "var_ast",
            "E0276",
            r#"
            package main
            macro Keep(x Ast) Ast { return x }
            var Bad Ast = ast_parse_expr("1")
            fn Run() int { return Keep!(0) }
            "#,
        ),
        (
            "extern_c_ast",
            "E0420",
            r#"
            package main
            macro Keep(x Ast) Ast { return x }
            extern "C" fn Bad(x Ast)
            fn Run() int { return Keep!(0) }
            "#,
        ),
        (
            "cyclic_alias",
            "E0400",
            r#"
            package main
            type CtDummy struct { N Ast }
            type A = B
            type B = A
            macro Keep(x Ast) Ast { return x }
            fn Run() int { return Keep!(0) }
            "#,
        ),
        (
            "cyclic_assoc",
            "E0257",
            r#"
            package main
            type CtDummy struct { N Ast }
            type I interface { type Out }
            type S struct {}
            impl I for S { type Out = S.Out }
            macro Keep(x Ast) Ast { return x }
            fn Run() int { return Keep!(0) }
            "#,
        ),
        (
            "unknown_type",
            "E0202",
            r#"
            package main
            type CtDummy struct { N Ast }
            fn Broken(x UnknownType) int { return 0 }
            macro Keep(x Ast) Ast { return x }
            fn Run() int { return Keep!(0) }
            "#,
        ),
        (
            "preexisting_bound_err",
            "E0256",
            r#"
            package main
            type CtDummy struct { N Ast }
            type Producer interface { type Out }
            type NeedProd[T Producer] struct { V T }
            type Bad struct {}
            fn Broken(w NeedProd[Bad]) int { _ = w; return 0 }
            macro Keep(x Ast) Ast { return x }
            fn Run() int { return Keep!(0) }
            "#,
        ),
        (
            "preexisting_superiface_err",
            "E0416",
            r#"
            package main
            type CtDummy struct { N Ast }
            type Super interface { fn S(*self) int }
            type Sub interface { Super }
            type Bad struct {}
            impl Sub for Bad {}
            macro Keep(x Ast) Ast { return x }
            fn Run() int { return Keep!(0) }
            "#,
        ),
        (
            "dup_type_with_ast",
            "E0221",
            r#"
            package main
            type Dup struct { A Ast }
            type Dup struct { B int }
            macro Keep(x Ast) Ast { return x }
            fn Run() int { return Keep!(0) }
            "#,
        ),
        (
            "dup_fn_with_ast",
            "E0200",
            r#"
            package main
            fn Dup(x Ast) { _ = x }
            fn Dup() {}
            macro Keep(x Ast) Ast { return x }
            fn Run() int { return Keep!(0) }
            "#,
        ),
        (
            "dup_const_with_ct_alias",
            "E0201",
            r#"
            package main
            type CtIface interface { fn N(*self) Ast }
            type CtImpl struct {}
            impl CtIface for CtImpl { fn N(*self) Ast { return ast_parse_expr("1") } }
            type CtAlias[T CtIface] = int
            const C CtAlias[CtImpl] = 1
            const C = 2
            macro Keep(x Ast) Ast { return x }
            fn Run() int { return Keep!(0) }
            "#,
        ),
        (
            "inherent_impl_assoc_e0251",
            "E0251",
            r#"
            package main
            type CtProd struct { N Ast }
            impl CtProd {
                type Bad = Ast
                fn X(*self) int { return 1 }
            }
            macro Keep(x Ast) Ast { return x }
            fn Run() int { return Keep!(0) }
            "#,
        ),
    ];

    for &(label, expected_code, src) in cases {
        let res = mink_driver::check_source(&format!("{label}.mink"), src);
        assert!(
            res.diagnostics
                .iter()
                .any(|d| d.code.as_deref() == Some(expected_code)),
            "case `{label}` must preserve `{expected_code}`, got:\n{}",
            res.render_diagnostics_plain()
        );
    }

    // 3. Import alias named `Ast` MUST NOT be treated as compile-time builtin `Ast`!
    let jit_import_ast = jit_packages!([
        "dep/dep.mink" => r#"
            package dep
            type Point struct { X int }
        "#,
        "main.mink" => r#"
            package main
            import Ast "dep"
            fn Use(p Ast.Point) int { return p.X }
            macro Keep(x Ast) Ast { return x }
            fn Run() int { return Keep!(Use(Ast.Point{X: 42})) }
        "#,
    ]);
    assert_eq!(jit_import_ast.call_i64("Run"), 42);
}

#[test]
fn regression_m4a_iter5_e2e_parser_splice_disambiguation_jit_and_diags() {
    // 1. Positive end-to-end macro JIT execution for CHAL7-BUG-2, CHAL7-BUG-3,
    //    CHAL7-BUG-4 + AUDIT-2, and AUDIT-3.
    let jit = jit!(
        r#"
        package main

        // CHAL7-BUG-2: single-line semicolon-terminated 3-clause & infinite `for <body_splice>;`
        macro Repeat3AndAdd(inc Ast) Ast {
            body := ast_parse_stmt("{ sum += " + ast_splice(inc) + "; i += 1 }")
            inf_body := ast_parse_stmt("{ break }")
            src := "sum := 0; for i := 0; i < 3; " + ast_splice(body) + "; sum += 1; for " +
                ast_splice(inf_body) + "; sum += 2; return sum"
            return ast_parse_stmt(src)
        }

        // CHAL7-BUG-3: #[attr_macro] wrapping functions returning fn() / []fn() / *fn() / map[int]fn() / chan fn()
        #[attr_macro]
        macro WrapBody(item Ast) Ast {
            name := ast_name(item)
            ret := ast_return_type(item)
            body := ast_fn_body(item)
            return ast_parse_decls("fn " + name + "() " + ret + " " + ast_splice(body))
        }

        macro MakeClosureFn() Ast {
            body := ast_parse_stmt("{ return fn() {} }")
            return ast_parse_expr("fn() fn() " + ast_splice(body))
        }

        // CHAL7-BUG-4 + AUDIT-2: indexing fn slice / field fn slice / map / spliced field
        macro CallAt(fns Ast, idx Ast) Ast {
            return ast_parse_expr(ast_splice(fns) + "[" + ast_splice(idx) + "](10)")
        }
        macro CallFieldAt(holder Ast, idx Ast) Ast {
            return ast_parse_expr(ast_splice(holder) + ".Fns[" + ast_splice(idx) + "](20)")
        }
        macro CallByFieldSplice(fns Ast, holder Ast, fld Ast) Ast {
            return ast_parse_expr(ast_splice(fns) + "[" + ast_splice(holder) + "." + ast_splice(fld) + "](5)")
        }

        // AUDIT-3: non-ident Expr splice as array length in `type MyArr[<expr_4>] int`
        macro DefArrType(n Ast) Ast {
            return ast_parse_decls("type MyArr[" + ast_splice(n) + "] int")
        }

        DefArrType!(4)

        type Holder struct {
            Fns []fn(int) int
            Idx int
        }

        #[WrapBody]
        fn MakeCb() fn() {
            return fn() {}
        }

        #[WrapBody]
        fn MakeCbSlice() []fn() {
            return []fn(){fn() {}}
        }

        #[WrapBody]
        fn MakeCbPtr() *fn() {
            f := fn() {}
            return &f
        }

        #[WrapBody]
        fn MakeCbMap() map[int]fn() {
            return map[int]fn(){1: fn() {}}
        }

        #[WrapBody]
        fn MakeCbChan() chan fn() {
            return make(chan fn(), 1)
        }

        macro LookupMapKey(m Ast, k Ast) Ast {
            return ast_parse_expr(ast_splice(m) + "[" + ast_splice(k) + "]")
        }

        fn TestForSemi() int {
            Repeat3AndAdd!(10)
        }

        fn AddOne(x int) int { return x + 1 }

        fn Run() int {
            cb := MakeCb()
            cb()
            cbs := MakeCbSlice()
            cbs[0]()
            cbp := MakeCbPtr()
            (*cbp)()
            m := MakeCbMap()
            _ = m
            ch := MakeCbChan()
            _ = ch
            cl := MakeClosureFn!()
            cl()()

            fns := []fn(int) int{AddOne}
            h := Holder{Fns: fns, Idx: 0}
            fmap := map[string]fn(int) int{"k": AddOne}
            a := CallAt!(fns, 0)              // 11
            b := CallFieldAt!(h, 0)           // 21
            c := 0
            match LookupMapKey!(fmap, "k") {
                Some(f) => { c = f(10) }
                None => {}
            }
            d := CallByFieldSplice!(fns, h, Idx) // 6
            arr := MyArr([4]int{1, 2, 3, 4})
            _ = arr
            // TestForSemi() = 3*10 + 1 + 2 = 33; a+b+c+d = 11+21+11+6 = 49; total = 82
            return TestForSemi() + a + b + c + d
        }
        "#
    );
    assert_eq!(jit.call_i64("Run"), 82);

    // 2. Negative end-to-end diagnostic checks: exact ["E0272"], zero cascade, zero placeholder leak.
    let neg_cases: &[(&str, &str)] = &[
        (
            "e2e_for_stmt_macro",
            r#"
            package main
            macro Bad() Ast {
                s := ast_parse_stmt("x := 1")
                return ast_parse_stmt("for " + ast_splice(s) + "!() {}")
            }
            fn Run() { Bad!() }
            "#,
        ),
        (
            "e2e_expr42_macro",
            r#"
            package main
            macro Bad() Ast {
                e := ast_parse_expr("42")
                return ast_parse_stmt("x := " + ast_splice(e) + "!()")
            }
            fn Run() { Bad!() }
            "#,
        ),
        (
            "e2e_stmt_struct_lit",
            r#"
            package main
            macro Bad() Ast {
                s := ast_parse_stmt("x := 1")
                return ast_parse_stmt("x := " + ast_splice(s) + "{X: 1}")
            }
            fn Run() { Bad!() }
            "#,
        ),
        (
            "e2e_body_splice_index_assign",
            r#"
            package main
            macro Bad() Ast {
                b := ast_parse_stmt("{ x := 1 }")
                return ast_parse_stmt(ast_splice(b) + "[0] = 1")
            }
            fn Run() { Bad!() }
            "#,
        ),
        (
            "e2e_stmt_mul",
            r#"
            package main
            macro Bad() Ast {
                s := ast_parse_stmt("x := 1")
                return ast_parse_stmt(ast_splice(s) + " * 2")
            }
            fn Run() { Bad!() }
            "#,
        ),
        (
            "e2e_decl_index_assign",
            r#"
            package main
            macro Bad() Ast {
                d := ast_parse_decls("fn Helper() {}")
                return ast_parse_stmt(ast_splice(d) + "[0] = 1")
            }
            fn Run() { Bad!() }
            "#,
        ),
        (
            "e2e_audit1_range_pattern_decl",
            r#"
            package main
            macro Bad() Ast {
                d := ast_parse_decls("fn Helper() {}")
                return ast_parse_stmt("match 5 { " + ast_splice(d) + "..=10 => {} _ => {} }")
            }
            fn Run() { Bad!() }
            "#,
        ),
    ];

    for &(label, src) in neg_cases {
        let res = mink_driver::check_source(&format!("{label}.mink"), src);
        let codes: Vec<_> = res
            .diagnostics
            .iter()
            .filter_map(|d| d.code.as_deref())
            .collect();
        assert_eq!(
            codes,
            vec!["E0272"],
            "case `{label}` expected exact [\"E0272\"], got codes={codes:?}:\n{}",
            res.render_diagnostics_plain()
        );
        assert!(
            res.diagnostics.iter().all(|d| {
                !d.message.contains("__mink_ast_splice_")
                    && d.labels
                        .iter()
                        .all(|lbl| !lbl.message.contains("__mink_ast_splice_"))
                    && d.help
                        .as_deref()
                        .is_none_or(|h| !h.contains("__mink_ast_splice_"))
            }),
            "case `{label}` leaked placeholder in diagnostic text:\n{}",
            res.render_diagnostics_plain()
        );
    }
}

#[test]
fn regression_m4a_iter6_a1_nominal_bounds_post_order_all_decls_and_transitive() {
    // 1. Shared wrapper `Box[Holder[RtWrapper]]` across multiple decls + ALL decl kinds
    //    (generic fn, generic struct/enum/alias, interface, trait impl target & assoc,
    //    inherent impl owner_ty, const) + non-alias `NeedMark[T.Out]` + `AliasMark[T]`
    //    + 2-level nested `Holder1 -> Holder2` + self-recursive `BadNode[T]`.
    let jit = jit!(
        r#"
        package main

        type Producer interface { type Out }
        type Producer2 interface { type Out2 }
        type Marker interface { type Tag }
        type Dummy interface { type X }

        type CtLeaf struct {}
        type Mid struct {}
        type RtWrapper struct {}
        type UseImpl struct {}

        impl Producer for RtWrapper { type Out = Mid }
        impl Producer2 for Mid { type Out2 = CtLeaf }
        impl Marker for CtLeaf { type Tag = Ast }

        type Box[T] struct { V T }
        type NeedMark[T Marker] struct { V T }
        type MarkAlias[T Marker] = T
        type AliasMark[T Producer2] = MarkAlias[T.Out2]

        // Non-alias bounded field (deferred during generic struct checking -> transitive body check!)
        type HolderField[T Producer2] struct { W NeedMark[T.Out2] }
        // Alias-proof field (`owner_bound_proofs`)
        type HolderProof[T Producer2] struct { W AliasMark[T] }
        // 2-level nested generic nominals (both field-bound and proof-bound)
        type Holder1Field[T Producer] struct { H2 HolderField[T.Out] }
        type Holder1Proof[T Producer] struct { H2 HolderProof[T.Out] }
        // Self-recursive generic struct with cycle + failing sibling field
        type BadNode[T Producer2] struct {
            Next *BadNode[T]
            Bad  NeedMark[T.Out2]
        }
        // Generic newtype with failing underlying proof (used in `const`)
        type CtNumHolder[T Producer2] AliasMark[T]

        // Shared wrappers (must NEVER poison `ty_memo` for Use2 / Use3!)
        fn Use1(x Box[HolderProof[Mid]]) int { _ = x; return 0 }
        fn Use2(x Box[HolderProof[Mid]]) int { _ = x; return 0 }
        fn Use3(x Box[HolderField[Mid]]) int { _ = x; return 0 }
        fn Use4(x Box[HolderField[Mid]]) int { _ = x; return 0 }

        // Generic decls, interfaces, impls (target + assoc), inherent owner_ty, nested, recursive
        fn UseGen[U](h HolderProof[Mid], u U) U { _ = h; return u }
        type GenStruct[U] struct { H HolderField[Mid]; V U }
        type GenEnum[U] enum { A(HolderProof[Mid]); B(U) }
        type GenAlias[U] = (HolderField[Mid], U)
        type CtIf interface { fn Take(*self, h HolderProof[Mid]) int }
        impl Dummy for UseImpl { type X = HolderField[Mid] }
        impl Dummy for HolderProof[Mid] { type X = int }
        impl Box[HolderProof[Mid]] { fn M(*self) int { return 0 } }
        fn UseNestedField(h Holder1Field[RtWrapper]) int { _ = h; return 0 }
        fn UseNestedProof(h Holder1Proof[RtWrapper]) int { _ = h; return 0 }
        fn UseRec1(n *BadNode[Mid]) int { _ = n; return 0 }
        fn UseRec2(n *BadNode[Mid]) int { _ = n; return 0 }

        macro Keep(x Ast) Ast { return x }
        fn Run() int { return Keep!(42) }
        "#
    );
    assert_eq!(jit.call_i64("Run"), 42);

    // 2. Permanent `owner_memo` cache-poisoning regression: an unstripped broken decl
    //    (`BrokenStruct` with `Unknown`) sharing `Box[HolderProof[Mid]]` MUST NOT prevent
    //    `CtUse2` from being stripped (only `E0202` on `Unknown` may fire, ZERO `E0256` on `CtUse2`).
    let res = mink_driver::check_source(
        "owner_memo_no_poison.mink",
        r#"
        package main

        type Producer interface { type Out }
        type Marker interface { type Tag }
        type CtLeaf struct {}
        type RtWrapper struct {}
        impl Producer for RtWrapper { type Out = CtLeaf }
        impl Marker for CtLeaf { type Tag = Ast }

        type Box[T] struct { V T }
        type MarkAlias[T Marker] = T
        type AliasMark[T Producer] = MarkAlias[T.Out]
        type Holder[T Producer] struct { W AliasMark[T] }

        type BrokenStruct struct {
            A Box[Holder[RtWrapper]]
            B UnknownType
        }
        fn CtUse2(x Box[Holder[RtWrapper]]) int { _ = x; return 0 }

        macro Keep(x Ast) Ast { return x }
        fn Run() int { return Keep!(42) }
        "#,
    );
    let codes: Vec<_> = res
        .diagnostics
        .iter()
        .filter_map(|d| d.code.as_deref())
        .collect();
    assert!(
        codes.contains(&"E0202"),
        "expected E0202 for BrokenStruct.B, got:\n{}",
        res.render_diagnostics_plain()
    );
    assert!(
        !res.render_diagnostics_plain().contains("CtUse2"),
        "CtUse2 must be stripped (zero cache poisoning from BrokenStruct), got:\n{}",
        res.render_diagnostics_plain()
    );

    // 3. `const` holding a failing generic newtype bound (`NewtypeHolder[RtWrapper]`).
    let jit_const = jit!(
        r#"
        package main

        type Producer interface { type Out }
        type Marker interface { type Tag }
        type CtLeaf struct {}
        type RtWrapper struct {}
        impl Producer for RtWrapper { type Out = CtLeaf }
        impl Marker for CtLeaf { type Tag = Ast }
        type MarkInt[T Marker] = int
        type NewtypeHolder[T Producer] MarkInt[T.Out]

        const CtConst NewtypeHolder[RtWrapper] = 7

        macro Keep(x Ast) Ast {
            if int(CtConst) == 7 { return x }
            return ast_parse_expr("0")
        }
        fn Run() int { return Keep!(42) }
        "#
    );
    assert_eq!(jit_const.call_i64("Run"), 42);
}

#[test]
fn regression_m4a_iter6_a2_exact_deprioritized_impls_and_assoc_safe_superiface() {
    // 1. Direction A1: 2-hop CT nominal (`CtOuter -> CtInner -> Ast`) shadowing runtime impl
    //    in both blanket and concrete impls alongside `BadMap` and `UsesCtInner`.
    let jit_a1 = jit!(
        r#"
        package main

        type CtInner struct { N Ast }
        type CtOuter struct { Inner CtInner }

        type CtIface interface { type Out }
        type RtIface interface { type Out }
        type RtNum struct {}
        type CtOnly struct {}

        impl[T] CtIface for T { type Out = CtOuter }
        impl RtIface for RtNum { type Out = int }

        type UsesCtInner struct {
            M map[RtNum.Out]int
            X CtInner
        }
        type BadMap struct {
            M map[RtNum.Out]int
            B CtOnly.Out
        }

        fn ReadRt(x RtNum.Out) int { return x + 12 }
        macro Keep(x Ast) Ast { return x }
        fn Run() int { return Keep!(ReadRt(30)) }
        "#
    );
    assert_eq!(jit_a1.call_i64("Run"), 42);

    // 2. Direction A2 + I5/I6: CT superinterface (`CtIface: CtSuper`) + 2-hop `CtWrap`
    //    shadowing `RtIface` alongside `BadMap` and `const RtC Item.Out = 42; const CtDerived = RtC + CtK`.
    let jit_a2 = jit!(
        r#"
        package main

        type CtSuper interface { fn Node(*self) Ast }
        type CtIface interface { CtSuper; type Out }
        type RtIface interface { type Out }
        type PlainStruct struct {}
        type Item struct {}
        type CtOnly struct {}

        impl[T] CtSuper for T { fn Node(*self) Ast { return ast_parse_expr("1") } }
        impl[T] CtIface for T { type Out = PlainStruct }
        impl RtIface for Item { type Out = int }

        type CtAlias[T CtSuper] = int
        const CtK CtAlias[Item] = 10
        const RtC Item.Out = 42
        const CtDerived = RtC + CtK

        type BadMap struct {
            M map[Item.Out]int
            B CtOnly.Out
        }

        macro Keep(x Ast) Ast { return x }
        fn Run() int { return Keep!(RtC) }
        "#
    );
    assert_eq!(jit_a2.call_i64("Run"), 42);

    // 2b. 3-way shadowed impl chain (`Ct1 -> Ct2 -> Rt`): exercises multi-pass `deprioritized_impls`
    //     accumulation across `tracked_ambiguous_winners`.
    let jit_3way = jit!(
        r#"
        package main

        type CtInner1 struct { N Ast }
        type CtOuter1 struct { I CtInner1 }
        type CtInner2 struct { N Ast }
        type CtOuter2 struct { I CtInner2 }
        type CtIface1 interface { type Out }
        type CtIface2 interface { type Out }
        type RtIface interface { type Out }
        type RtNum struct {}
        type CtOnly struct {}

        impl[T] CtIface1 for T { type Out = CtOuter1 }
        impl[T] CtIface2 for T { type Out = CtOuter2 }
        impl RtIface for RtNum { type Out = int }

        type BadMap3 struct {
            M map[RtNum.Out]int
            B CtOnly.Out
        }

        fn ReadRt(x RtNum.Out) int { return x + 2 }
        macro Keep(x Ast) Ast { return x }
        fn Run() int { return Keep!(ReadRt(40)) }
        "#
    );
    assert_eq!(jit_3way.call_i64("Run"), 42);

    // 3. Bounded-generic CT impl (`impl[T CtTag] Producer for Box[T]`) shadowing runtime impl.
    let jit_bounded = jit!(
        r#"
        package main

        type CtInner struct { N Ast }
        type CtTag interface { fn Tag(*self) Ast }
        type Producer interface { type Out }
        type RtOut interface { type Out }
        type Box[T] struct { V T }
        type Tagged struct {}

        impl CtTag for Tagged { fn Tag(*self) Ast { return ast_parse_expr("1") } }
        impl[T CtTag] Producer for Box[T] { type Out = []int }
        impl[T] RtOut for Box[T] { type Out = int }

        type NeedStrip struct {
            M map[Box[Tagged].Out]int
            X CtInner
        }

        fn ReadBox(x Box[Tagged].Out) int { return x }
        macro Keep(x Ast) Ast { return x }
        fn Run() int { return Keep!(ReadBox(42)) }
        "#
    );
    assert_eq!(jit_bounded.call_i64("Run"), 42);

    // 4. Direction B1 (`REV9-F2B`): valid macro helper `TakeCtLeaf(x Item.Out.Leaf)` executes
    //    in JIT against `CtIface` (`impls[0]`), strips cleanly, while `ReadRt(Item.Out)` survives.
    let jit_b1 = jit!(
        r#"
        package main

        type CtIface interface { type Out }
        type RtIface interface { type Out }
        type CtTarget struct { N Ast }
        type RtTarget struct {}
        type OnlyCt interface { type Leaf }
        impl OnlyCt for CtTarget { type Leaf = Ast }
        type Item struct {}
        impl CtIface for Item { type Out = CtTarget }
        impl RtIface for Item { type Out = RtTarget }

        fn TakeCtLeaf(x Item.Out.Leaf) string { return ast_text(x) }
        fn ReadRt(x Item.Out) int { _ = x; return 42 }
        macro Keep(x Ast) Ast { _ = TakeCtLeaf(x); return x }
        fn Run() int { return Keep!(ReadRt(RtTarget{})) }
        "#
    );
    assert_eq!(jit_b1.call_i64("Run"), 42);

    // 5. Direction B2 (`CHAL10-DEFECT-1B` A5, A6, B5): valid macro helpers & consts using
    //    `CtIface.Out` (`int`) before `RtIface.Out` (`string`) execute in JIT and strip cleanly.
    let jit_b2 = jit!(
        r#"
        package main

        type CtIface interface { type Out; fn ToAst(*self) Ast }
        type RtIface interface { type Out }
        type IntMark interface { fn Mark(*self) int }
        type NeedInt[T IntMark] struct { V T }
        type CtBox struct { N Ast }
        type Item struct {}

        impl IntMark for int { fn Mark(*self) int { return *self } }
        impl[T] CtIface for T {
            type Out = int
            fn ToAst(*self) Ast { return ast_parse_expr("1") }
        }
        impl RtIface for Item { type Out = string }

        const CtNum Item.Out = 4
        fn CtHelper(w NeedInt[Item.Out], b CtBox) string {
            _ = w.V.Mark()
            return ast_text(b.N)
        }
        fn ReadRt(s Item.Out) int { return len(s) }
        macro M(x Ast) Ast {
            _ = CtHelper(NeedInt[Item.Out]{V: CtNum}, CtBox{N: x})
            if CtNum == 4 { return ast_parse_expr("40") }
            return ast_parse_expr("0")
        }
        fn Run() int { return M!(1) + ReadRt("ok") }
        "#
    );
    assert_eq!(jit_b2.call_i64("Run"), 42);

    // 6. `CHAL10-DEFECT-1A` (A7b, A8b, A9b): valid runtime `impl Sub for ValOf[Other]`
    //    MUST NOT be falsely stripped when `ValOf[Other]` resolves through a shadowed `Assoc`!
    for (label, ct_setup) in [
        (
            "A7b_ct_super",
            r#"
            type CtSuper interface { fn F(*self) Ast }
            type CtIface interface { CtSuper; type Out }
            impl CtSuper for Item { fn F(*self) Ast { return ast_parse_expr("1") } }
            impl CtIface for Item { type Out = CtTarget }
            "#,
        ),
        (
            "A8b_2hop_ct_wrap",
            r#"
            type CtInner struct { N Ast }
            type CtWrap struct { I CtInner }
            type CtIface interface { type Out }
            impl CtIface for Item { type Out = CtWrap }
            impl Super for CtWrap { type SOut = Ast }
            "#,
        ),
        (
            "A9b_1hop_ct_method",
            r#"
            type CtBox struct { N Ast }
            type CtIface interface { type Out; fn F(*self) CtBox }
            impl CtIface for Item {
                type Out = CtTarget
                fn F(*self) CtBox { return CtBox{N: ast_parse_expr("1")} }
            }
            "#,
        ),
    ] {
        let src = format!(
            r#"
            package main
            type RtIface interface {{ type Out }}
            type Carrier interface {{ type Val }}
            type Item struct {{}}
            type Other struct {{}}
            type CtTarget struct {{}}
            type RtTarget struct {{}}
            type Super interface {{ type SOut }}
            type Sub interface {{ Super; fn Get(*self) int }}
            {ct_setup}
            impl Carrier for Other {{ type Val = Item.Out }}
            impl RtIface for Item {{ type Out = RtTarget }}
            impl Super for CtTarget {{ type SOut = Ast }}
            impl Super for RtTarget {{ type SOut = int }}

            type ValOf[T Carrier] = T.Val
            impl Sub for ValOf[Other] {{ fn Get(*self) int {{ return 42 }} }}

            fn UseSub[T Sub](x *T) int {{ return x.Get() }}
            macro Keep(x Ast) Ast {{ return x }}
            fn Run() int {{ r := RtTarget{{}}; return Keep!(UseSub[RtTarget](&r)) }}
            "#
        );
        let jit = mink_test_support::compile_jit_from_source(&src);
        assert_eq!(
            jit.call_i64("Run"),
            42,
            "case `{label}` falsely stripped valid runtime `impl Sub for ValOf[Other]`"
        );
    }
}

#[test]
fn regression_m4a_iter6_a3_pre_impl_recovery_wrapped_c4_c5_c6_c8() {
    // 1. Step B2 recovery with `OutAlias = CtProd.Out`, `OutAlias.Leaf`, wrapped `[]OutAlias` /
    //    `*OutAlias` / `[Magic]OutAlias`, AND wrapped `OutSlice = []CtProd.Out` + `C4`/`C4b`!
    let jit_b2_c4 = jit!(
        r#"
        package main

        type Prod interface { type Out }
        type OutOf[T Prod] = T.Out
        type RtProd struct {}
        type Mid struct {}
        impl Prod for RtProd { type Out = Mid }

        type OutAlias = OutOf[RtProd]
        type OutSlice = []OutOf[RtProd]

        type CtSubIface interface { type CtSub }
        impl CtSubIface for Mid { type CtSub = Ast }

        type Consumer interface {
            type Item
            type ItemSlice
            type ItemPtr
            type ItemArr
            type WrapSlice
        }
        type CtCons struct {}
        const Magic = 2
        impl Consumer for CtCons {
            type Item = OutAlias.CtSub
            type ItemSlice = []OutAlias.CtSub
            type ItemPtr = *OutAlias.CtSub
            type ItemArr = [Magic]OutAlias.CtSub
            type WrapSlice = OutSlice
        }

        fn TakeCons(x CtCons.Item) string { return ast_text(x) }
        fn ReadMid(x OutAlias) int { _ = x; return 42 }
        macro Keep(x Ast) Ast { _ = TakeCons(x); return x }
        fn Run() int { return Keep!(ReadMid(Mid{})) }
        "#
    );
    assert_eq!(jit_b2_c4.call_i64("Run"), 42);

    // 2. `C5` & `C6` (plus chained newtype `CtNew2`): pre-`impl` alias and newtype const
    //    conversions inside `[N]int` array lengths resolve cleanly BEFORE `resolve_deferred_array_lens`.
    let jit_c5_c6 = jit!(
        r#"
        package main

        type CtProdIface interface { type Out; fn ToAst(*self) Ast }
        type OutOf[T CtProdIface] = T.Out
        type CtProd struct {}

        type CtInt = OutOf[CtProd]
        type CtNew OutOf[CtProd]
        type CtNew2 CtNew

        const N1 = CtInt(4)
        const N2 = CtNew(4)
        const N3 = CtNew2(4)

        type CtBuf1 struct { D [N1]int }
        type CtBuf2 struct { D [N2]int }
        type CtBuf3 struct { D [N3]int }

        impl CtProdIface for CtProd {
            type Out = int
            fn ToAst(*self) Ast { return ast_parse_expr("1") }
        }

        macro Keep(x Ast) Ast {
            _ = CtBuf1{D: [4]int{1, 2, 3, 4}}
            _ = CtBuf2{D: [4]int{1, 2, 3, 4}}
            _ = CtBuf3{D: [4]int{1, 2, 3, 4}}
            return x
        }
        fn Run() int { return Keep!(42) }
        "#
    );
    assert_eq!(jit_c5_c6.call_i64("Run"), 42);

    // 3. `C8`: 10-hop alternating pre-`impl` alias + `impl` chain (exceeds old `0..8` cap!).
    let mut c8_src = String::from(
        r#"
        package main
        type Step interface { type Next }
        type NextOf[T Step] = T.Next
        type T0 struct {}
        type A0 = T0
        "#,
    );
    for k in 1..=10 {
        c8_src.push_str(&format!(
            "type T{k} struct {{}}\ntype A{k} = NextOf[A{p}]\nimpl Step for A{p} {{ type Next = T{k} }}\n",
            p = k - 1
        ));
    }
    c8_src.push_str(
        r#"
        type LastIface interface { type Out }
        type CtHolder struct { X A10.Out }
        impl LastIface for A10 { type Out = Ast }
        macro Keep(x Ast) Ast { return x }
        fn Run() int { return Keep!(42) }
        "#,
    );
    let jit_c8 = mink_test_support::compile_jit_from_source(&c8_src);
    assert_eq!(jit_c8.call_i64("Run"), 42);

    // 4. Deferred-target `impl MidIface for A` (registered in Step B1) referenced by a Pass-1b
    //    `impl Consumer for CtCons { type Item = MidTarget.Val }`: must NOT poison `orig`!
    let jit_step_b1_b2 = jit!(
        r#"
        package main

        type Seed interface { type Out }
        type SeedOf[T Seed] = T.Out
        type CtSeed struct {}
        type MidTarget struct {}
        type A = SeedOf[CtSeed]

        type MidIface interface { type Val }
        type Consumer interface { type Item }
        type CtCons struct {}

        impl Consumer for CtCons { type Item = A.Val }
        impl MidIface for A { type Val = Ast }
        impl Seed for CtSeed { type Out = MidTarget }

        fn UseCt(x CtCons.Item) string { return ast_text(x) }
        macro Keep(x Ast) Ast { _ = UseCt(x); return x }
        fn Run() int { return Keep!(42) }
        "#
    );
    assert_eq!(jit_step_b1_b2.call_i64("Run"), 42);
}

#[test]
fn regression_m4a_iter6_a4_zero_swallowed_errors_direct_ast_and_var_extern_collisions() {
    let cases: &[(&str, &str, &str)] = &[
        (
            "impl_ast_e0223",
            "E0223",
            r#"
            package main
            impl Ast { fn Foo(*self) {} }
            macro Keep(x Ast) Ast { return x }
            fn Run() int { return Keep!(0) }
            "#,
        ),
        (
            "impl_ast_with_ast_method_e0223",
            "E0223",
            r#"
            package main
            impl Ast { fn Foo(*self, x Ast) { _ = x } }
            macro Keep(x Ast) Ast { return x }
            fn Run() int { return Keep!(0) }
            "#,
        ),
        (
            "const_bad_ast_e0206",
            "E0206",
            r#"
            package main
            const Bad Ast = 42
            macro Keep(x Ast) Ast { return x }
            fn Run() int { return Keep!(0) }
            "#,
        ),
        (
            "cyclic_alias_with_ast_e0400",
            "E0400",
            r#"
            package main
            type BadAlias = (BadAlias, Ast)
            macro Keep(x Ast) Ast { return x }
            fn Run() int { return Keep!(0) }
            "#,
        ),
        (
            "broken_fn_ast_and_unknown_e0202",
            "E0202",
            r#"
            package main
            fn Broken(x Ast, y UnknownType) int { _ = x; _ = y; return 0 }
            macro Keep(x Ast) Ast { return x }
            fn Run() int { return Keep!(0) }
            "#,
        ),
        (
            "dup_struct_field_with_ast_e0222",
            "E0222",
            r#"
            package main
            type BadDupField struct { X Ast; X int }
            macro Keep(x Ast) Ast { return x }
            fn Run() int { return Keep!(0) }
            "#,
        ),
        (
            "dup_enum_variant_with_ast_e0241",
            "E0241",
            r#"
            package main
            type BadDupVar enum { A(Ast); A(int) }
            macro Keep(x Ast) Ast { return x }
            fn Run() int { return Keep!(0) }
            "#,
        ),
        (
            "bad_struct_tparam_with_pre_impl_assoc_e0255",
            "E0255",
            r#"
            package main
            type Prod interface { type Out }
            type CtProd struct {}
            type BadStruct[T UnknownIface] struct { F CtProd.Out }
            impl Prod for CtProd { type Out = Ast }
            macro Keep(x Ast) Ast { return x }
            fn Run() int { return Keep!(0) }
            "#,
        ),
        (
            "bad_iface_super_with_pre_impl_assoc_e0255",
            "E0255",
            r#"
            package main
            type Prod interface { type Out }
            type CtProd struct {}
            type BadIface interface { UnknownSuper; fn F(*self) CtProd.Out }
            impl Prod for CtProd { type Out = Ast }
            macro Keep(x Ast) Ast { return x }
            fn Run() int { return Keep!(0) }
            "#,
        ),
        (
            "e10a_var_vs_ct_fn_e0201",
            "E0201",
            r#"
            package main
            var Dup int = 1
            fn Dup(x Ast) { _ = x }
            macro Keep(x Ast) Ast { return x }
            fn Run() int { return Keep!(0) }
            "#,
        ),
        (
            "e10b_extern_fn_vs_ct_fn_e0200",
            "E0200",
            r#"
            package main
            extern "C" fn Dup(x int) int
            fn Dup(x Ast) { _ = x }
            macro Keep(x Ast) Ast { return x }
            fn Run() int { return Keep!(0) }
            "#,
        ),
        (
            "e10b_extern_block_vs_ct_fn_e0200",
            "E0200",
            r#"
            package main
            extern "C" { fn Dup(x int) int }
            fn Dup(x Ast) { _ = x }
            macro Keep(x Ast) Ast { return x }
            fn Run() int { return Keep!(0) }
            "#,
        ),
        (
            "e10c_var_vs_ct_struct_e0201",
            "E0201",
            r#"
            package main
            var Dup int = 1
            type Dup struct { N Ast }
            macro Keep(x Ast) Ast { return x }
            fn Run() int { return Keep!(0) }
            "#,
        ),
        (
            "e10d_var_vs_ct_const_e0201",
            "E0201",
            r#"
            package main
            type CtIface interface { fn N(*self) Ast }
            type CtImpl struct {}
            impl CtIface for CtImpl { fn N(*self) Ast { return ast_parse_expr("1") } }
            type CtAlias[T CtIface] = int
            var Dup int = 1
            const Dup CtAlias[CtImpl] = 2
            macro Keep(x Ast) Ast { return x }
            fn Run() int { return Keep!(0) }
            "#,
        ),
    ];

    for &(label, expected_code, src) in cases {
        let res = mink_driver::check_source(&format!("{label}.mink"), src);
        assert!(
            res.diagnostics
                .iter()
                .any(|d| d.code.as_deref() == Some(expected_code)),
            "case `{label}` must preserve `{expected_code}`, got:\n{}",
            res.render_diagnostics_plain()
        );
    }
}

#[test]
fn regression_m4a_iter6_chal9_e2e_jit_and_exact_e0272() {
    // 1. Positive end-to-end JIT execution for CHAL9-BUG-1..5 & CHAL9-BUG-6 `f[*<p>](1)`.
    let jit = jit!(
        r#"
        package main

        type Point struct { X int }
        type Box[T] struct { V T }
        fn Noop() {}
        fn Add10(x int) int { return x + 10 }

        // CHAL9-BUG-1: parenthesized closure IIFEs with spliced bodies
        macro RunParenIifes() Ast {
            res := ast_splice(ast_call_ident("res"))
            b1 := ast_parse_stmt("{ " + res + " += 10 }")
            b2 := ast_parse_stmt("{ return fn() { " + res + " += 12 } }")
            b3 := ast_parse_stmt("{ return []fn(){fn() { " + res + " += 20 }} }")
            src := "(fn() " + ast_splice(b1) + ")(); " +
                "(fn() fn() " + ast_splice(b2) + ")()(); " +
                "(fn() []fn() " + ast_splice(b3) + ")()[0]()"
            return ast_parse_stmt(src)
        }

        // CHAL9-BUG-2: single-line `for <body>; Noop(); <composite/closure/spliced_stmt>`
        // + `for i := 0; i < 3; <body> *p = 1`
        macro TestForComposites() Ast {
            b := ast_parse_stmt("{ break }")
            s := ast_parse_stmt("z := 5")
            inc := ast_parse_stmt("{ total += 1; i += 1 }")
            src := "for " + ast_splice(b) + "; Noop(); xs := []int{1, 2}; " +
                "for " + ast_splice(b) + "; Noop(); pt := Point{X: 3}; " +
                "for " + ast_splice(b) + "; Noop(); mp := map[int]int{1: 4}; _ = mp; " +
                "for " + ast_splice(b) + "; Noop(); cb := fn() int { return 6 }; " +
                "for " + ast_splice(b) + "; Noop(); " + ast_splice(s) + "; " +
                "total := 0; extra := 0; p := &extra; " +
                "for i := 0; i < 3; " + ast_splice(inc) + " *p = 7; " +
                "return xs[0] + xs[1] + pt.X + cb() + z + total + extra"
            return ast_parse_stmt(src)
        }

        // CHAL9-BUG-3: interface default methods with spliced bodies (void & fn() return)
        macro GenIface() Ast {
            b1 := ast_parse_stmt("{ _ = self }")
            b2 := ast_parse_stmt("{ return fn() {} }")
            src := "type Greeter interface {\n" +
                "    fn Touch(self) " + ast_splice(b1) + "\n" +
                "    fn Make(self) fn() " + ast_splice(b2) + "\n" +
                "}"
            return ast_parse_decls(src)
        }
        GenIface!()
        type ImplS struct {}
        impl Greeter for ImplS {}

        // CHAL9-BUG-4: `impl [<T>] Box[T]` and `type Nt [<T>] Box[T]`
        macro GenSpacedGeneric() Ast {
            t := ast_splice(ast_ident("T"))
            src := "impl [" + t + "] Box[T] {\n    fn Get(*self) T { return self.V }\n}\n" +
                "type Nt [" + t + "] Box[T]"
            return ast_parse_decls(src)
        }
        GenSpacedGeneric!()

        // CHAL9-BUG-5 + CHAL9-BUG-6 valid `f[*<p>](1)`
        macro TestPtrConvAndDerefIndex(fns Ast, idxp Ast) Ast {
            b := ast_parse_stmt("{ _ = 1 }")
            src := "a := 1; arr := [2]*int{&a, &a}; " +
                ast_splice(b) + " [2]*int(arr); " +
                "return " + ast_splice(fns) + "[*" + ast_splice(idxp) + "](1)"
            return ast_parse_stmt(src)
        }

        fn TestBug1() int {
            res := 0
            RunParenIifes!()
            return res // 10 + 12 + 20 = 42
        }

        fn TestBug2() int {
            TestForComposites!() // 1 + 2 + 3 + 6 + 5 + 3 + 7 = 27
        }

        fn TestBug56() int {
            fns := []fn(int) int{Add10}
            idx := 0
            p := &idx
            TestPtrConvAndDerefIndex!(fns, p) // 11
        }

        fn Run() int {
            s := ImplS{}
            s.Touch()
            cb := s.Make()
            cb()
            bx := Box[int]{V: 20}
            nt := Nt[int](bx)
            _ = nt
            // 42 + 27 + 20 + 11 = 100
            return TestBug1() + TestBug2() + bx.Get() + TestBug56()
        }
        "#
    );
    assert_eq!(jit.call_i64("Run"), 100);

    // 2. Negative E2E exact ["E0272"] + zero placeholder leak for CHAL9-BUG-3 & CHAL9-BUG-6.
    let neg_cases: &[(&str, &str)] = &[
        (
            "e2e_chal9_chained_stmt_macro",
            r#"
            package main
            macro Bad() Ast {
                s := ast_parse_stmt("x := 1")
                return ast_parse_stmt("x := " + ast_splice(s) + ".A.B!()")
            }
            fn Run() { Bad!() }
            "#,
        ),
        (
            "e2e_chal9_chained_stmt_struct",
            r#"
            package main
            macro Bad() Ast {
                s := ast_parse_stmt("x := 1")
                return ast_parse_stmt("x := " + ast_splice(s) + ".A.B{X: 1}")
            }
            fn Run() { Bad!() }
            "#,
        ),
        (
            "e2e_chal9_chained_bracket_struct",
            r#"
            package main
            macro Bad() Ast {
                s := ast_parse_stmt("x := 1")
                return ast_parse_stmt("x := " + ast_splice(s) + "[Foo][Bar]{X: 1}")
            }
            fn Run() { Bad!() }
            "#,
        ),
        (
            "e2e_chal9_generic_inst_macro",
            r#"
            package main
            macro Bad() Ast {
                s := ast_parse_stmt("x := 1")
                return ast_parse_stmt("x := " + ast_splice(s) + "[int]!()")
            }
            fn Run() { Bad!() }
            "#,
        ),
        (
            "e2e_chal9_method_slice_expr_splice",
            r#"
            package main
            macro Bad() Ast {
                e := ast_parse_expr("0")
                return ast_parse_stmt("_ = x.Map[[]" + ast_splice(e) + "](1)")
            }
            fn Run() { Bad!() }
            "#,
        ),
        (
            "e2e_chal9_fn_map_expr_splice",
            r#"
            package main
            macro Bad() Ast {
                e := ast_parse_expr("0")
                return ast_parse_stmt("_ = f[map[int]" + ast_splice(e) + "](1)")
            }
            fn Run() { Bad!() }
            "#,
        ),
        (
            "e2e_chal9_fn_chan_expr_splice",
            r#"
            package main
            macro Bad() Ast {
                e := ast_parse_expr("0")
                return ast_parse_stmt("_ = f[chan " + ast_splice(e) + "](1)")
            }
            fn Run() { Bad!() }
            "#,
        ),
        (
            "e2e_chal9_iface_decl_body_splice",
            r#"
            package main
            macro Bad() Ast {
                d := ast_parse_decls("fn Helper() {}")
                return ast_parse_decls("type I interface { fn Val(self) int " + ast_splice(d) + " }")
            }
            Bad!()
            fn Run() {}
            "#,
        ),
    ];

    for &(label, src) in neg_cases {
        let res = mink_driver::check_source(&format!("{label}.mink"), src);
        let codes: Vec<_> = res
            .diagnostics
            .iter()
            .filter_map(|d| d.code.as_deref())
            .collect();
        assert_eq!(
            codes,
            vec!["E0272"],
            "case `{label}` expected exact [\"E0272\"], got codes={codes:?}:\n{}",
            res.render_diagnostics_plain()
        );
        assert!(
            res.diagnostics.iter().all(|d| {
                !d.message.contains("__mink_ast_splice_")
                    && d.labels
                        .iter()
                        .all(|lbl| !lbl.message.contains("__mink_ast_splice_"))
                    && d.help
                        .as_deref()
                        .is_none_or(|h| !h.contains("__mink_ast_splice_"))
            }),
            "case `{label}` leaked placeholder:\n{}",
            res.render_diagnostics_plain()
        );
    }
}

#[test]
fn regression_m4a_iter7_a1_bounds_parity_and_deep_chains() {
    // 1. REV1-F1A: prerequisite `impl.type_params` bounds chain (`TagIface -> OuterBound -> Holder`).
    let jit_1a_rev1 = jit!(
        r#"
        package main

        type Producer interface { type Out }
        type Mark interface { type Tag }
        type CtLeaf struct {}
        type RtWrapper struct {}
        impl Producer for RtWrapper { type Out = CtLeaf }
        impl Mark for CtLeaf { type Tag = Ast }

        type NeedMark[T Mark] struct { V T }
        type Holder[T Producer] struct { W NeedMark[T.Out] }

        type Wrap[U] struct { V U }
        type OuterBound interface { type Y }
        impl[U Producer] OuterBound for Wrap[U] { type Y = Holder[U] }

        type Box[T] struct { V T }
        type TagIface interface { fn Ping(*self) int }
        impl[T OuterBound] TagIface for Box[T] { fn Ping(*self) int { return 0 } }

        type NeedTag[T TagIface] struct { V T }
        fn CtUse(x NeedTag[Box[Wrap[RtWrapper]]]) int { _ = x; return 0 }

        macro Keep(x Ast) Ast { return x }
        fn Run() int { return Keep!(42) }
        "#
    );
    assert_eq!(jit_1a_rev1.call_i64("Run"), 42);

    // 2. REV2-F1: blanket `impl[T A] B for T` prerequisite bound with `Use(...)` executed in macro JIT.
    let jit_1a_rev2 = jit!(
        r#"
        package main

        type Producer interface { type Out }
        type Marker interface { type Tag }
        type CtLeaf struct {}
        type RtWrapper struct {}
        type Box[T] struct { V T }

        impl Producer for RtWrapper { type Out = CtLeaf }
        impl Marker for CtLeaf { type Tag = Ast }

        type NeedMark[T Marker] struct { V T }
        type A interface { type X }
        type B interface {}
        type NeedB[T B] struct { V T }

        impl[T Producer] A for Box[T] { type X = NeedMark[T.Out] }
        impl[T A] B for T {}

        fn Use(x NeedB[Box[RtWrapper]]) int { _ = x; return 42 }

        macro Keep(x Ast) Ast {
            _ = Use(NeedB[Box[RtWrapper]]{V: Box[RtWrapper]{V: RtWrapper{}}})
            return x
        }
        fn Run() int { return Keep!(42) }
        "#
    );
    assert_eq!(jit_1a_rev2.call_i64("Run"), 42);

    // 3. REV1-F1B / REV2-F2 / ITER6-CHAL2-DEFECT-2: non-generic `impl Sub` whose superinterface
    //    `Super` is satisfied via a generic `impl` with assoc-deferred bounds (direct, 2-level,
    //    `Box[T]`, `MarkAlias`, and transitive `Holder[T]`).
    let jit_1b = jit!(
        r#"
        package main

        type Producer interface { type Out }
        type Mark interface { type Tag }
        type CtLeaf struct {}
        type RtWrapper struct {}
        type Box[T] struct { V T }
        type Wrap[U] struct { V U }

        impl Producer for RtWrapper { type Out = CtLeaf }
        impl Mark for CtLeaf { type Tag = Ast }

        type NeedMark[T Mark] struct { V T }
        type MarkAlias[T Mark] = int
        type Holder[T Producer] struct { W NeedMark[T.Out] }

        type SuperA interface { type SOut }
        type SubA1 interface { SuperA; fn PingA(*self) int }
        type SubA2 interface { SubA1; fn PingA2(*self) int }
        impl[T Producer] SuperA for T { type SOut = NeedMark[T.Out] }
        impl SubA1 for RtWrapper { fn PingA(*self) int { return 42 } }
        impl SubA2 for RtWrapper { fn PingA2(*self) int { return 42 } }

        type SuperB interface { type BOut }
        type SubB interface { SuperB; fn PingB(*self) int }
        impl[T Producer] SuperB for Box[T] { type BOut = MarkAlias[T.Out] }
        impl SubB for Box[RtWrapper] { fn PingB(*self) int { return 42 } }

        type SuperC interface { type COut }
        type SubC interface { SuperC; fn PingC(*self) int }
        impl[U Producer] SuperC for Wrap[U] { type COut = Holder[U] }
        impl SubC for Wrap[RtWrapper] { fn PingC(*self) int { return 42 } }

        macro Keep(x Ast) Ast {
            r := RtWrapper{}
            b := Box[RtWrapper]{V: RtWrapper{}}
            w := Wrap[RtWrapper]{V: RtWrapper{}}
            if r.PingA() == 42 && r.PingA2() == 42 && b.PingB() == 42 && w.PingC() == 42 {
                return x
            }
            return ast_parse_expr("0")
        }
        fn Run() int { return Keep!(42) }
        "#
    );
    assert_eq!(jit_1b.call_i64("Run"), 42);

    // 4. REV1-F1C (empty inherent `impl Holder[RtWrapper] {}`) + REV1-F1D (phantom generic alias
    //    `Ignore[Holder[RtWrapper]]`).
    let jit_1cd = jit!(
        r#"
        package main

        type Producer interface { type Out }
        type Mark interface { type Tag }
        type CtLeaf struct {}
        type RtWrapper struct {}
        impl Producer for RtWrapper { type Out = CtLeaf }
        impl Mark for CtLeaf { type Tag = Ast }

        type NeedMark[T Mark] struct { V T }
        type Holder[T Producer] struct { W NeedMark[T.Out] }
        type Ignore[T] = int
        type RtStruct struct {}
        type AliasToRt[T] = RtStruct

        impl Holder[RtWrapper] {}
        impl AliasToRt[Holder[RtWrapper]] {}
        fn CtUse(x Ignore[Holder[RtWrapper]]) int { return x }
        impl RtStruct {
            fn CtMethod(self, x Ignore[Holder[RtWrapper]]) int { _ = self; return x }
            fn RtOk(self) int { _ = self; return 42 }
        }

        macro Keep(x Ast) Ast { return x }
        fn Run() int {
            r := RtStruct{}
            return Keep!(r.RtOk())
        }
        "#
    );
    assert_eq!(jit_1cd.call_i64("Run"), 42);

    // 5. ITER6-CHAL2-DEFECT-4: non-cyclic 35-level `*S_k[T]` chain AND 70-level direct `S_k[T]`
    //    chain MUST NOT truncate before runtime `validate_post_body_concrete_bounds`.
    for &(label, depth, use_ptr) in &[("ptr_35", 35usize, true), ("direct_70", 70usize, false)] {
        let mut src = String::from(
            "package main\n\
             type Producer interface { type Out }\n\
             type Mark interface { type Tag }\n\
             type CtLeaf struct {}\n\
             type RtWrapper struct {}\n\
             impl Producer for RtWrapper { type Out = CtLeaf }\n\
             impl Mark for CtLeaf { type Tag = Ast }\n\
             type NeedMark[T Mark] struct { V T }\n\
             type S0[T Producer] struct { W NeedMark[T.Out] }\n",
        );
        for k in 1..=depth {
            let prev = k - 1;
            if use_ptr {
                src.push_str(&format!(
                    "type S{k}[T Producer] struct {{ F *S{prev}[T] }}\n"
                ));
            } else {
                src.push_str(&format!(
                    "type S{k}[T Producer] struct {{ F S{prev}[T] }}\n"
                ));
            }
        }
        src.push_str(&format!(
            "fn CtUse(x *S{depth}[RtWrapper]) int {{ _ = x; return 0 }}\n\
             macro Keep(x Ast) Ast {{ return x }}\n\
             fn Run() int {{ return Keep!(42) }}\n"
        ));
        let mut res = mink_driver::check_source(&format!("iter7_deep_{label}.mink"), &src);
        assert!(
            !res.diagnostics.has_errors(),
            "deep chain `{label}` must strip cleanly, got:\n{}",
            res.render_diagnostics_plain()
        );
        let prog = res
            .compile_jit()
            .unwrap_or_else(|| panic!("deep chain `{label}` JIT failed"));
        assert_eq!(prog.call_i64("Run"), 42);
    }
}

#[test]
fn regression_m4a_iter7_a2_assoc_retargeting_superinterface_impl_sub_survives() {
    // 1. REV1-F2 / b2_a2_hyp1: WITH CT `impl Super for RtTarget { type SOut = Ast }`,
    //    while `impl Super for ValOf[Other] { type SOut = int }` retargets to `RtTarget`.
    let jit_with_ct_super = jit!(
        r#"
        package main

        type CtSuper interface { fn F(*self) Ast }
        type CtIface interface { CtSuper; type Out }
        type RtIface interface { type Out }
        type Carrier interface { type Val }
        type Item struct {}
        type Other struct {}
        type CtTarget struct {}
        type RtTarget struct {}
        type Super interface { type SOut }
        type Sub interface { Super; fn Get(*self) int }

        impl CtSuper for Item { fn F(*self) Ast { return ast_parse_expr("1") } }
        impl CtIface for Item { type Out = CtTarget }
        impl Carrier for Other { type Val = Item.Out }
        impl RtIface for Item { type Out = RtTarget }

        type ValOf[T Carrier] = T.Val
        impl Super for ValOf[Other] { type SOut = int }
        impl Super for RtTarget { type SOut = Ast }

        impl Sub for RtTarget { fn Get(*self) int { return 42 } }

        fn UseSub[T Sub](x *T) int { return x.Get() }
        macro Keep(x Ast) Ast { return x }
        fn Run() int { r := RtTarget{}; return Keep!(UseSub[RtTarget](&r)) }
        "#
    );
    assert_eq!(jit_with_ct_super.call_i64("Run"), 42);

    // 2. ITER6-CHAL2-DEFECT-1 (b4_a2_hyp25_rt_sub): WITHOUT CT `impl Super for RtTarget`.
    let jit_without_ct_super = jit!(
        r#"
        package main

        type CtIface interface { type Out; fn F(*self) Ast }
        type RtIface interface { type Out }
        type Carrier interface { type Val }
        type Item struct {}
        type Other struct {}
        type CtTarget struct {}
        type RtTarget struct {}
        type Super interface { type SOut }
        type Sub interface { Super; fn Get(*self) int }

        impl CtIface for Item { type Out = CtTarget; fn F(*self) Ast { return ast_parse_expr("1") } }
        impl RtIface for Item { type Out = RtTarget }
        impl Carrier for Other { type Val = Item.Out }

        type ValOf[T Carrier] = T.Val
        impl Super for ValOf[Other] { type SOut = int }
        impl Sub for RtTarget { fn Get(*self) int { return 42 } }

        fn UseSub[T Sub](x *T) int { return x.Get() }
        macro Keep(x Ast) Ast { return x }
        fn Run() int { r := RtTarget{}; return Keep!(UseSub[RtTarget](&r)) }
        "#
    );
    assert_eq!(jit_without_ct_super.call_i64("Run"), 42);

    // 3. ITER6-CHAL2-DEFECT-1 (b3_a2_hyp1b): 2-hop `CtOuter -> CtInner -> Ast` with `Box[ValOf[Other]]`.
    let jit_two_hop_box = jit!(
        r#"
        package main

        type CtInner struct { A Ast }
        type CtOuter struct { I CtInner }
        type CtIface interface { type Out; fn F(*self) CtOuter }
        type RtIface interface { type Out }
        type Carrier interface { type Val }
        type Item struct {}
        type Other struct {}
        type CtTarget struct {}
        type RtTarget struct {}
        type Box[T] struct { V T }
        type Super interface { type SOut }
        type Sub interface { Super; fn Get(*self) int }

        impl CtIface for Item {
            type Out = CtTarget
            fn F(*self) CtOuter { return CtOuter{I: CtInner{A: ast_parse_expr("1")}} }
        }
        impl RtIface for Item { type Out = RtTarget }
        impl Carrier for Other { type Val = Item.Out }

        type ValOf[T Carrier] = T.Val
        impl Super for Box[ValOf[Other]] { type SOut = int }
        impl Super for Box[RtTarget] { type SOut = CtInner }
        impl Sub for Box[RtTarget] { fn Get(*self) int { return 42 } }

        fn UseSub[T Sub](x *T) int { return x.Get() }
        macro Keep(x Ast) Ast { return x }
        fn Run() int {
            b := Box[RtTarget]{V: RtTarget{}}
            return Keep!(UseSub[Box[RtTarget]](&b))
        }
        "#
    );
    assert_eq!(jit_two_hop_box.call_i64("Run"), 42);

    // 4. Positive stripping sanity: a genuinely orphaned `impl Sub` (no surviving `impl Super`)
    //    is STILL accurately stripped by Step 5's real `mink-sema` `cur` pass.
    let jit_genuinely_orphaned_sub = jit!(
        r#"
        package main

        type Target struct {}
        type Super interface { type SOut }
        type Sub interface { Super; fn Get(*self) int }

        impl Super for Target { type SOut = Ast }
        impl Sub for Target { fn Get(*self) int { return 7 } }

        macro Keep(x Ast) Ast { return x }
        fn Run() int { return Keep!(42) }
        "#
    );
    assert_eq!(jit_genuinely_orphaned_sub.call_i64("Run"), 42);
}

#[test]
fn regression_m4a_iter7_a3_and_a4_deferred_const_annotations_and_direct_ast_value_cycles() {
    // 1. ITER6-CHAL2-DEFECT-3 Direction 1: deferred pre-impl alias AND newtype in explicit
    //    `const` annotation evaluated during Pass 1a (`impl Consumer for [N]int`) AND Pass 1b
    //    (`type Item = [N]int`) must defer cleanly instead of caching `N` as `int`.
    let jit_pass1b_alias = jit!(
        r#"
        package main
        type Prod interface { type Out; fn ToAst(*self) Ast }
        type OutOf[T Prod] = T.Out
        type CtProd struct {}

        type CtU8 = OutOf[CtProd]
        const N CtU8 = 4
        const M u8 = N + 1

        type Consumer interface { type Item }
        type CtHolder struct {}
        impl Consumer for CtHolder { type Item = [N]int }

        impl Prod for CtProd {
            type Out = u8
            fn ToAst(*self) Ast { return ast_parse_expr("1") }
        }

        macro Keep(x Ast) Ast {
            if M == 5 { return x }
            return ast_parse_expr("0")
        }
        fn Run() int { return Keep!(42) }
        "#
    );
    assert_eq!(jit_pass1b_alias.call_i64("Run"), 42);

    let jit_pass1a_alias = jit!(
        r#"
        package main
        type Prod interface { type Out; fn ToAst(*self) Ast }
        type OutOf[T Prod] = T.Out
        type CtProd struct {}

        type CtU8 = OutOf[CtProd]
        const N CtU8 = 4
        const M u8 = N + 1

        type Consumer interface { fn Tag(*self) int }
        impl Consumer for [N]int { fn Tag(*self) int { return 1 } }

        impl Prod for CtProd {
            type Out = u8
            fn ToAst(*self) Ast { return ast_parse_expr("1") }
        }

        macro Keep(x Ast) Ast {
            if M == 5 { return x }
            return ast_parse_expr("0")
        }
        fn Run() int { return Keep!(42) }
        "#
    );
    assert_eq!(jit_pass1a_alias.call_i64("Run"), 42);

    let jit_pass1b_newtype = jit!(
        r#"
        package main
        type Prod interface { type Out; fn ToAst(*self) Ast }
        type OutOf[T Prod] = T.Out
        type CtProd struct {}

        type CtNewU8 OutOf[CtProd]
        const N CtNewU8 = 4
        const M CtNewU8 = N + 1

        type Consumer interface { type Item }
        type CtHolder struct {}
        impl Consumer for CtHolder { type Item = [N]int }

        impl Prod for CtProd {
            type Out = u8
            fn ToAst(*self) Ast { return ast_parse_expr("1") }
        }

        macro Keep(x Ast) Ast {
            if u8(M) == 5 { return x }
            return ast_parse_expr("0")
        }
        fn Run() int { return Keep!(42) }
        "#
    );
    assert_eq!(jit_pass1b_newtype.call_i64("Run"), 42);

    // 2. ITER6-CHAL2-DEFECT-3 Direction 2: broken `const Bad CtStr = 4` / `CtNewStr` MUST
    //    NEVER be silently stripped/swallowed (dead case fails compilation because `Bad` hits
    //    `E0206` in `orig.error_decls` and survives stripping; macro-reached case emits `E0206`).
    let non_swallowed_const_cases: &[(&str, &str)] = &[
        (
            "a3_broken_const_deferred_alias_pass1b_not_swallowed",
            r#"
            package main
            type Prod interface { type Out; fn ToAst(*self) Ast }
            type OutOf[T Prod] = T.Out
            type CtProd struct {}

            type CtStr = OutOf[CtProd]
            const Bad CtStr = 4

            type Consumer interface { type Item }
            type CtHolder struct {}
            impl Consumer for CtHolder { type Item = [Bad]int }

            impl Prod for CtProd {
                type Out = string
                fn ToAst(*self) Ast { return ast_parse_expr("1") }
            }

            macro Keep(x Ast) Ast { return x }
            fn Run() int { return Keep!(42) }
            "#,
        ),
        (
            "a3_broken_const_deferred_alias_pass1a_not_swallowed",
            r#"
            package main
            type Prod interface { type Out; fn ToAst(*self) Ast }
            type OutOf[T Prod] = T.Out
            type CtProd struct {}

            type CtStr = OutOf[CtProd]
            const Bad CtStr = 4

            type Consumer interface { fn Tag(*self) int }
            impl Consumer for [Bad]int { fn Tag(*self) int { return 1 } }

            impl Prod for CtProd {
                type Out = string
                fn ToAst(*self) Ast { return ast_parse_expr("1") }
            }

            macro Keep(x Ast) Ast { return x }
            fn Run() int { return Keep!(42) }
            "#,
        ),
        (
            "a3_broken_const_deferred_newtype_pass1b_not_swallowed",
            r#"
            package main
            type Prod interface { type Out; fn ToAst(*self) Ast }
            type OutOf[T Prod] = T.Out
            type CtProd struct {}

            type CtNewStr OutOf[CtProd]
            const Bad CtNewStr = 4

            type Consumer interface { type Item }
            type CtHolder struct {}
            impl Consumer for CtHolder { type Item = [Bad]int }

            impl Prod for CtProd {
                type Out = string
                fn ToAst(*self) Ast { return ast_parse_expr("1") }
            }

            macro Keep(x Ast) Ast { return x }
            fn Run() int { return Keep!(42) }
            "#,
        ),
    ];

    for &(label, src) in non_swallowed_const_cases {
        let res = mink_driver::check_source(&format!("{label}.mink"), src);
        assert!(
            res.diagnostics.has_errors(),
            "case `{label}` must NOT silently swallow broken const error (expected non-empty diagnostics)"
        );
    }

    let diag_cases: &[(&str, &str, &str)] = &[
        (
            "a3_broken_const_deferred_alias_macro_reached_e0206",
            "E0206",
            r#"
            package main
            type Prod interface { type Out; fn ToAst(*self) Ast }
            type OutOf[T Prod] = T.Out
            type CtProd struct {}

            type CtStr = OutOf[CtProd]
            const Bad CtStr = 4

            type Consumer interface { type Item }
            type CtHolder struct {}
            impl Consumer for CtHolder { type Item = [Bad]int }

            impl Prod for CtProd {
                type Out = string
                fn ToAst(*self) Ast { return ast_parse_expr("1") }
            }

            macro Keep(x Ast) Ast {
                _ = Bad
                return x
            }
            fn Run() int { return Keep!(42) }
            "#,
        ),
        (
            "a3_broken_const_deferred_newtype_macro_reached_e0206",
            "E0206",
            r#"
            package main
            type Prod interface { type Out; fn ToAst(*self) Ast }
            type OutOf[T Prod] = T.Out
            type CtProd struct {}

            type CtNewStr OutOf[CtProd]
            const Bad CtNewStr = 4

            type Consumer interface { type Item }
            type CtHolder struct {}
            impl Consumer for CtHolder { type Item = [Bad]int }

            impl Prod for CtProd {
                type Out = string
                fn ToAst(*self) Ast { return ast_parse_expr("1") }
            }

            macro Keep(x Ast) Ast {
                _ = Bad
                return x
            }
            fn Run() int { return Keep!(42) }
            "#,
        ),
        // 3. ITER6-CHAL2-DEFECT-5: direct-`Ast` infinite-size value cycles MUST preserve
        //    `E0220`, `E0240`, `E0401`.
        (
            "a4_direct_ast_struct_cycle_e0220",
            "E0220",
            r#"
            package main
            type BadCycle struct { Next BadCycle; X Ast }
            macro Keep(x Ast) Ast { return x }
            fn Run() int { return Keep!(42) }
            "#,
        ),
        (
            "a4_direct_ast_enum_cycle_e0240",
            "E0240",
            r#"
            package main
            type BadEnumCycle enum { A(BadEnumCycle, Ast) }
            macro Keep(x Ast) Ast { return x }
            fn Run() int { return Keep!(42) }
            "#,
        ),
        (
            "a4_direct_ast_newtype_mutual_cycle_e0401",
            "E0401",
            r#"
            package main
            type NtA (NtB, Ast)
            type NtB NtA
            macro Keep(x Ast) Ast { return x }
            fn Run() int { return Keep!(42) }
            "#,
        ),
        (
            "a4_direct_ast_assoc_mediated_struct_cycle_e0220",
            "E0220",
            r#"
            package main
            type Prod interface { type Out }
            type OutOf[T Prod] = T.Out
            type P struct {}
            impl Prod for P { type Out = BadCycle }
            type BadCycle struct { Next OutOf[P]; X Ast }
            macro Keep(x Ast) Ast { return x }
            fn Run() int { return Keep!(42) }
            "#,
        ),
    ];

    for &(label, expected_code, src) in diag_cases {
        let res = mink_driver::check_source(&format!("{label}.mink"), src);
        assert!(
            res.diagnostics
                .iter()
                .any(|d| d.code.as_deref() == Some(expected_code)),
            "case `{label}` must preserve `{expected_code}`, got:\n{}",
            res.render_diagnostics_plain()
        );
    }

    // 4. Positive control for A4: pointer breaks value cycle (`Next *Node[T]`) -> strips cleanly!
    let jit_ptr_node = jit!(
        r#"
        package main
        type Node[T] struct { Next *Node[T]; X Ast }
        macro Keep(x Ast) Ast { return x }
        fn Run() int { return Keep!(42) }
        "#
    );
    assert_eq!(jit_ptr_node.call_i64("Run"), 42);
}

#[test]
fn regression_m4a_iter7_chal11_e2e_jit_and_exact_e0272() {
    // 1. Positive E2E JIT execution for CHAL11-BUG-2A, CHAL11-BUG-3, and CHAL11-BUG-4B controls.
    let jit = jit!(
        r#"
        package main

        type item struct {}
        type Empty struct {}
        type Box[T] struct {}
        fn Noop() {}
        fn f0() {}
        fn Add10(x int) int { return x + 10 }

        macro TestBug2A() Ast {
            b := ast_parse_stmt("{ break }")
            b2 := ast_parse_stmt("{ res += 10 }")
            inc := ast_parse_stmt("{ i += 1 }")
            src := "res := 0; " +
                "for " + ast_splice(b) + "; Noop(); p1 := item{}; _ = p1; " +
                "for " + ast_splice(b) + "; Noop(); p2 := Empty {}; _ = p2; " +
                "for " + ast_splice(b) + "; Noop(); bx := Box[int] {}; _ = bx; " +
                "for " + ast_splice(b) + "; Noop(); { res += 12 }; " +
                "for " + ast_splice(b) + "; Noop(); " + ast_splice(b2) + "; " +
                "v := item{}; pv := &v; " +
                "for i := 0; i < 1; " + ast_splice(inc) + " *pv = item{}; " +
                "res += 20; return res"
            return ast_parse_stmt(src)
        }

        macro TestBug3() Ast {
            b := ast_parse_stmt("{ _ = 1 }")
            src := "a := 10; arr_i := [2]int{1, 2}; arr_s := [2][]int{[]int{1}, []int{2}}; " +
                "arr_p := [2]*int{&a, &a}; " +
                ast_splice(b) + " [2](int){1, 2}; " +
                ast_splice(b) + " [2](fn()){f0, f0}; " +
                ast_splice(b) + " [2]([]int)(arr_s); " +
                ast_splice(b) + " [2](*int)(arr_p); " +
                ast_splice(b) + " [2](int)(arr_i); " +
                "return 42"
            return ast_parse_stmt(src)
        }

        macro TestBug4BControls(fns Ast, p Ast, pp Ast) Ast {
            src := "return " + ast_splice(fns) + "[*" + ast_splice(p) + "](1) + " +
                ast_splice(fns) + "[**" + ast_splice(pp) + "](2) + " +
                ast_splice(fns) + "[*[]*int{" + ast_splice(p) + "}[0]](3)"
            return ast_parse_stmt(src)
        }

        fn RunBug2A() int { TestBug2A!() }
        fn RunBug3() int { TestBug3!() }
        fn RunBug4B() int {
            fns := []fn(int) int{Add10}
            idx := 0
            p := &idx
            pp := &p
            TestBug4BControls!(fns, p, pp) // 11 + 12 + 13 = 36
        }
        fn Run() int { return RunBug2A() + RunBug3() + RunBug4B() } // 42 + 42 + 36 = 120
        "#
    );
    assert_eq!(jit.call_i64("Run"), 120);

    // 2. Negative E2E exact ["E0272"] + zero placeholder leak for CHAL11-BUG-1, 2B, 4A, 4B.
    let neg_cases: &[(&str, &str)] = &[
        (
            "e2e_chal11_2b_no_silent_infinite_loop_foo",
            r#"
            package main
            type Foo struct {}
            macro BadFor() Ast {
                s := ast_parse_stmt("x := 42")
                return ast_parse_stmt("for " + ast_splice(s) + "; false; _ = Foo{}")
            }
            fn Run() int { BadFor!(); return 0 }
            "#,
        ),
        (
            "e2e_chal11_2b_index_empty_body",
            r#"
            package main
            macro BadFor() Ast {
                s := ast_parse_stmt("x := 42")
                a := ast_splice(ast_call_ident("a"))
                y := ast_splice(ast_call_ident("y"))
                return ast_parse_stmt("for " + ast_splice(s) + "; false; " + y + " = " + a + "[0]{}")
            }
            fn Run() int { a := []int{1}; y := 0; BadFor!(); return y }
            "#,
        ),
        (
            "e2e_chal11_1a_fn_int_stmt",
            r#"
            package main
            macro Bad() Ast {
                b := ast_parse_stmt("{ _ = 1 }")
                return ast_parse_expr("(fn(int) " + ast_splice(b) + ")(f)")
            }
            fn Run() int { f := fn(x int) {}; _ = Bad!(); return 0 }
            "#,
        ),
        (
            "e2e_chal11_1b_rev2_f3_fn_slice_stmt",
            r#"
            package main
            macro Bad() Ast {
                b := ast_parse_stmt("{ _ = 1 }")
                return ast_parse_expr("(fn() []" + ast_splice(b) + ")(f)")
            }
            fn Run() int { f := fn() {}; _ = Bad!(); return 0 }
            "#,
        ),
        (
            "e2e_chal11_4a_call_member_macro",
            r#"
            package main
            macro Bad() Ast {
                s := ast_parse_stmt("x := 1")
                return ast_parse_stmt("x := " + ast_splice(s) + "(1).B!()")
            }
            fn Run() { Bad!() }
            "#,
        ),
        (
            "e2e_chal11_4a_try_member_macro",
            r#"
            package main
            macro Bad() Ast {
                s := ast_parse_stmt("x := 1")
                return ast_parse_stmt("x := " + ast_splice(s) + "?.A!()")
            }
            fn Run() { Bad!() }
            "#,
        ),
        (
            "e2e_chal11_4b_ptr_slice_expr_splice",
            r#"
            package main
            macro Bad() Ast {
                e := ast_parse_expr("0")
                return ast_parse_stmt("_ = f[*[]" + ast_splice(e) + "](1)")
            }
            fn Run() { Bad!() }
            "#,
        ),
    ];

    for &(label, src) in neg_cases {
        let res = mink_driver::check_source(&format!("{label}.mink"), src);
        let codes: Vec<_> = res
            .diagnostics
            .iter()
            .filter_map(|d| d.code.as_deref())
            .collect();
        assert_eq!(
            codes,
            vec!["E0272"],
            "case `{label}` expected exact [\"E0272\"], got codes={codes:?}:\n{}",
            res.render_diagnostics_plain()
        );
        assert!(
            res.diagnostics.iter().all(|d| {
                !d.message.contains("__mink_ast_splice_")
                    && d.labels
                        .iter()
                        .all(|lbl| !lbl.message.contains("__mink_ast_splice_"))
                    && d.help
                        .as_deref()
                        .is_none_or(|h| !h.contains("__mink_ast_splice_"))
            }),
            "case `{label}` leaked placeholder:\n{}",
            res.render_diagnostics_plain()
        );
    }
}

fn run_jit_i64(label: &str, src: &str) -> i64 {
    let mut out = mink_driver::check_source(&format!("{label}.mink"), src);
    assert!(
        !out.diagnostics.has_errors(),
        "case `{label}` failed check_source:\n{}",
        out.render_diagnostics_plain()
    );
    let prog = out
        .compile_jit()
        .unwrap_or_else(|| panic!("case `{label}` failed compile_jit"));
    prog.call_i64("Run")
}

#[test]
fn regression_m4a_iter8_a1_deferred_array_rollback_and_bound_proof_rewrite() {
    // 1. REV1-ITER7-F1A-i + ITER7-CHAL2-DEFECT-2: Pass 1a / Step B1 atomic rollback across
    //    `pending_type_bounds`, `array_type_checks`, `pending_map_key_checks`,
    //    `decl_bound_checks`, and 2-hop Step B1 (zero panic, JIT Run() == 42).
    let jit_cases: &[(&str, &str)] = &[
        (
            "rev1_f1a_pass1a_pending_bounds",
            r#"
            package main
            type Prod interface { type Out; fn ToAst(*self) Ast }
            type OutOf[T Prod] = T.Out
            type CtProd struct {}
            type CtU8 = OutOf[CtProd]
            const N CtU8 = 2

            type SomeIface interface {}
            type NeedIface[T SomeIface] struct { V T }
            type Pair[A, B] struct { X A; Y B }
            type Consumer interface { fn Ping(*self) int }

            impl Consumer for Pair[NeedIface[[N]int], CtU8] { fn Ping(*self) int { return 1 } }

            impl Prod for CtProd {
                type Out = u8
                fn ToAst(*self) Ast { return ast_parse_expr("1") }
            }
            impl SomeIface for [2]int {}

            macro Keep(x Ast) Ast { return x }
            fn Run() int { return Keep!(42) }
            "#,
        ),
        (
            "rev1_f1a_index_reuse_corruption",
            r#"
            package main
            type Prod interface { type Out; fn ToAst(*self) Ast }
            type OutOf[T Prod] = T.Out
            type CtProd struct {}
            type CtU8 = OutOf[CtProd]
            const N CtU8 = 2

            type RtProd interface { type Size }
            type RtSrc struct {}
            const K RtSrc.Size = 3

            type SomeIface interface {}
            type NeedIface[T SomeIface] struct { V T }
            type Pair[A, B] struct { X A; Y B }
            type Consumer interface { fn Ping(*self) int }
            type Other interface { type Arr }
            type Dummy struct {}

            impl Consumer for Pair[NeedIface[[N]int], CtU8] { fn Ping(*self) int { return 1 } }
            impl Other for Dummy { type Arr = [K]int }

            impl RtProd for RtSrc { type Size = u8 }
            impl Prod for CtProd {
                type Out = u8
                fn ToAst(*self) Ast { return ast_parse_expr("1") }
            }
            impl SomeIface for [2]int {}

            macro Keep(x Ast) Ast { return x }
            fn Run() int { return Keep!(42) }
            "#,
        ),
        (
            "chal2_d2_pass1a_nested_array_checks",
            r#"
            package main
            type Prod interface { type Out; fn ToAst(*self) Ast }
            type OutOf[T Prod] = T.Out
            type CtProd struct {}
            type CtU8 = OutOf[CtProd]
            const N CtU8 = 4
            type Consumer interface {}
            impl Consumer for ([2][N]int, CtU8) {}
            impl Prod for CtProd { type Out = u8; fn ToAst(*self) Ast { return ast_parse_expr("1") } }
            macro Keep(x Ast) Ast { return x }
            fn Run() int { return Keep!(42) }
            "#,
        ),
        (
            "chal2_d2_step_b1_2hop_rollback",
            r#"
            package main
            type Prod1 interface { type Out1; fn ToAst(*self) Ast }
            type OutOf1[T Prod1] = T.Out1
            type Prod2 interface { type Out2 }
            type OutOf2[T Prod2] = T.Out2
            type P1 struct {}
            type P2 struct {}
            type CtA = OutOf1[P1]
            type CtB = OutOf2[CtA]
            const N CtB = 4
            type SomeIface interface {}
            impl SomeIface for [4]int {}
            type NeedIface[T SomeIface] struct { V T }
            type Consumer interface {}
            impl Consumer for (NeedIface[[N]int], CtB) {}
            impl Prod1 for P1 { type Out1 = P2; fn ToAst(*self) Ast { return ast_parse_expr("1") } }
            impl Prod2 for P2 { type Out2 = u8 }
            macro Keep(x Ast) Ast { return x }
            fn Run() int { return Keep!(42) }
            "#,
        ),
        (
            "rev1_f1b_pass1b_impl_assoc_bound_proofs_rollback",
            r#"
            package main
            type Prod interface { type Out; fn ToAst(*self) Ast }
            type OutOf[T Prod] = T.Out
            type CtProd struct {}
            type CtU8 = OutOf[CtProd]
            const N CtU8 = 2

            type SomeIface interface {}
            type Wrap[T, U] struct { A T; B U }
            type Pair[A, B] struct { X A; Y B }
            type Box[T] struct { V T }
            type Consumer interface { type Item }
            type NeedConsumer[T Consumer] struct { V T }
            type CheckedAlias[X SomeIface] = int

            impl[T] SomeIface for Wrap[T, [2]int] {}
            impl[T] Consumer for Box[T] { type Item = Pair[CheckedAlias[Wrap[T, [N]int]], CtU8] }
            fn Use(x NeedConsumer[Box[int]]) int { _ = x; return 0 }

            impl Prod for CtProd {
                type Out = u8
                fn ToAst(*self) Ast { return ast_parse_expr("1") }
            }
            macro Keep(x Ast) Ast { return x }
            fn Run() int { return Keep!(42) }
            "#,
        ),
        (
            "rev1_f1c_owner_bound_proofs_rewrite",
            r#"
            package main
            type RtProd interface { type Size }
            type SizeOf[T RtProd] = T.Size
            type RtSrc struct {}
            const K SizeOf[RtSrc] = 2

            type SomeIface interface {}
            type Wrap[T, U] struct { A T; B U }
            type CheckedAlias[X SomeIface] = int
            type Holder[T] struct { X CheckedAlias[Wrap[T, [K]int]]; A Ast }

            impl[T] SomeIface for Wrap[T, [2]int] {}
            impl RtProd for RtSrc { type Size = u8 }

            fn Use(h Holder[int]) int { _ = h; return 0 }
            macro Keep(x Ast) Ast { return x }
            fn Run() int { return Keep!(42) }
            "#,
        ),
        (
            "rev1_f1c_impl_assoc_bound_proofs_rewrite",
            r#"
            package main
            type RtProd interface { type Size }
            type SizeOf[T RtProd] = T.Size
            type RtSrc struct {}
            const K SizeOf[RtSrc] = 2

            type SomeIface interface {}
            type Wrap[T, U] struct { A T; B U }
            type Box[T] struct { V T }
            type Consumer interface { type Item; type CtTag }
            type NeedConsumer[T Consumer] struct { V T }
            type CheckedAlias[X SomeIface] = int

            impl[T] SomeIface for Wrap[T, [2]int] {}
            impl[T] Consumer for Box[T] { type Item = CheckedAlias[Wrap[T, [K]int]]; type CtTag = Ast }
            impl RtProd for RtSrc { type Size = u8 }

            fn Use(x NeedConsumer[Box[int]]) int { _ = x; return 0 }
            macro Keep(x Ast) Ast { return x }
            fn Run() int { return Keep!(42) }
            "#,
        ),
        (
            "rev2_f1_chal2_d1_pass1b_downstream_impl_assoc",
            r#"
            package main
            type Prod interface { type Out; fn ToAst(*self) Ast }
            type OutOf[T Prod] = T.Out
            type CtProd struct {}
            type CtU8 = OutOf[CtProd]
            const N CtU8 = 4
            type Consumer interface { type Item }
            type Consumer2 interface { type Item2 }
            type CtHolder struct {}
            impl Consumer for CtHolder { type Item = [N]int }
            impl Consumer2 for CtHolder { type Item2 = CtHolder.Item }
            impl Prod for CtProd {
                type Out = u8
                fn ToAst(*self) Ast { return ast_parse_expr("1") }
            }
            macro Keep(x Ast) Ast { return x }
            fn Run() int { return Keep!(42) }
            "#,
        ),
        (
            "rev2_f1_pass1b_downstream_alias",
            r#"
            package main
            type Prod interface { type Out; fn ToAst(*self) Ast }
            type OutOf[T Prod] = T.Out
            type CtProd struct {}
            type CtU8 = OutOf[CtProd]
            const N CtU8 = 4
            type Consumer interface { type Item }
            type ItemOf[T Consumer] = T.Item
            type CtHolder struct {}
            type MyArr = ItemOf[CtHolder]
            impl Consumer for CtHolder { type Item = ([N]int, int) }
            impl Prod for CtProd {
                type Out = u8
                fn ToAst(*self) Ast { return ast_parse_expr("1") }
            }
            macro Keep(x Ast) Ast { return x }
            fn Run() int { return Keep!(42) }
            "#,
        ),
        (
            "rev2_f2_two_hop_pre_impl_valid",
            r#"
            package main
            type Prod interface { type Out; fn ToAst(*self) Ast }
            type OutOf[T Prod] = T.Out
            type CtProd struct {}

            type B interface { type Y }
            type YOf[T B] = T.Y
            type S struct {}
            type OtherAlias = YOf[S]
            type CtU8 = OutOf[CtProd]
            const N CtU8 = 4
            const M u8 = N + 1

            type SomeIface interface {}
            impl SomeIface for [4]int {}
            type NeedIface[T SomeIface] struct { V T }
            type A interface { type X }
            impl A for S { type X = NeedIface[[N]int] }

            impl Prod for CtProd {
                type Out = OtherAlias
                fn ToAst(*self) Ast { return ast_parse_expr("1") }
            }
            impl B for S { type Y = u8 }

            macro Keep(x Ast) Ast {
                if M == 5 { return x }
                return ast_parse_expr("0")
            }
            fn Run() int { return Keep!(42) }
            "#,
        ),
    ];

    for &(label, src) in jit_cases {
        let got = run_jit_i64(label, src);
        assert_eq!(got, 42, "iter8 A1 case `{label}` expected 42, got {got}");
    }

    // 2. REV2-ITER7-FINDING-2 Direction 2: 2-hop broken const MUST NOT be swallowed!
    //    (a) Unreached by macro: `Bad` stays unstripped so runtime sema reports error (never 0 errors).
    //    (b) Reached by macro: macro JIT emits exact `E0206`.
    let broken_2hop = r#"
        package main
        type Prod interface { type Out; fn ToAst(*self) Ast }
        type OutOf[T Prod] = T.Out
        type CtProd struct {}

        type B interface { type Y }
        type YOf[T B] = T.Y
        type S struct {}
        type OtherAlias = YOf[S]
        type CtStr = OutOf[CtProd]
        const Bad CtStr = 4

        type A interface { type X }
        impl A for S { type X = [Bad]int }

        impl Prod for CtProd {
            type Out = OtherAlias
            fn ToAst(*self) Ast { return ast_parse_expr("1") }
        }
        impl B for S { type Y = string }

        macro Keep(x Ast) Ast { return x }
        fn Run() int { return Keep!(42) }
    "#;
    let res = mink_driver::check_source("rev2_f2_two_hop_broken.mink", broken_2hop);
    assert!(
        res.diagnostics.has_errors(),
        "2-hop broken const must NOT be silently stripped"
    );

    let broken_2hop_macro_reached = r#"
        package main
        type Prod interface { type Out; fn ToAst(*self) Ast }
        type OutOf[T Prod] = T.Out
        type CtProd struct {}

        type B interface { type Y }
        type YOf[T B] = T.Y
        type S struct {}
        type OtherAlias = YOf[S]
        type CtStr = OutOf[CtProd]
        const Bad CtStr = 4

        type A interface { type X }
        impl A for S { type X = [Bad]int }

        impl Prod for CtProd {
            type Out = OtherAlias
            fn ToAst(*self) Ast { return ast_parse_expr("1") }
        }
        impl B for S { type Y = string }

        macro Keep(x Ast) Ast {
            _ = Bad
            return x
        }
        fn Run() int { return Keep!(42) }
    "#;
    let res = mink_driver::check_source(
        "rev2_f2_two_hop_broken_macro_reached.mink",
        broken_2hop_macro_reached,
    );
    let codes: Vec<_> = res
        .diagnostics
        .iter()
        .filter_map(|d| d.code.as_deref())
        .collect();
    assert!(
        codes.contains(&"E0206"),
        "macro-reached 2-hop broken const must emit E0206, got codes={codes:?}:\n{}",
        res.render_diagnostics_plain()
    );
}

#[test]
fn regression_m4a_iter8_a2_asymmetric_assoc_retargeting() {
    // ITER7-CHAL2-DEFECT-3 Reproducer 1: `impl Sub for RtTarget` survives when `impl CtIface`
    // is stripped in Step 5 Round 1 and retargets `ValOf[Other]` from `CtTarget` to `RtTarget`.
    let asym_sub = r#"
        package main
        type Producer interface { type Out }
        type Mark interface { type Tag }
        type CtLeaf struct {}
        type RtWrapper struct {}
        impl Producer for RtWrapper { type Out = CtLeaf }
        impl Mark for CtLeaf { type Tag = Ast }
        type NeedMark[T Mark] struct { V T }
        type Holder[T Producer] struct { W NeedMark[T.Out] }

        type CtIface interface { type Out; fn H(*self) Holder[RtWrapper] }
        type RtIface interface { type Out }
        type Carrier interface { type Val }
        type Item struct {}
        type Other struct {}
        type CtTarget struct {}
        type RtTarget struct {}
        type Super interface { type SOut }
        type Sub interface { Super; fn Get(*self) int }

        impl CtIface for Item {
            type Out = CtTarget
            fn H(*self) Holder[RtWrapper] { return Holder[RtWrapper]{W: NeedMark[CtLeaf]{V: CtLeaf{}}} }
        }
        impl RtIface for Item { type Out = RtTarget }
        impl Carrier for Other { type Val = Item.Out }
        type ValOf[T Carrier] = T.Val

        impl Super for ValOf[Other] { type SOut = int }
        impl Super for RtTarget { type SOut = Ast }
        impl Sub for RtTarget { fn Get(*self) int { return 42 } }

        fn UseSub[T Sub](x *T) int { return x.Get() }
        macro Keep(x Ast) Ast { return x }
        fn Run() int { r := RtTarget{}; return Keep!(UseSub[RtTarget](&r)) }
    "#;
    assert_eq!(run_jit_i64("asym_sub", asym_sub), 42);

    // ITER7-CHAL2-DEFECT-3 Reproducer 2: runtime `fn UseSuper(x NeedSuper[RtTarget])` survives.
    let asym_fn = r#"
        package main
        type Producer interface { type Out }
        type Mark interface { type Tag }
        type CtLeaf struct {}
        type RtWrapper struct {}
        impl Producer for RtWrapper { type Out = CtLeaf }
        impl Mark for CtLeaf { type Tag = Ast }
        type NeedMark[T Mark] struct { V T }
        type Holder[T Producer] struct { W NeedMark[T.Out] }

        type CtIface interface { type Out; fn H(*self) Holder[RtWrapper] }
        type RtIface interface { type Out }
        type Carrier interface { type Val }
        type Item struct {}
        type Other struct {}
        type CtTarget struct {}
        type RtTarget struct {}
        type Super interface { type SOut }
        type NeedSuper[T Super] struct { V T }

        impl CtIface for Item {
            type Out = CtTarget
            fn H(*self) Holder[RtWrapper] { return Holder[RtWrapper]{W: NeedMark[CtLeaf]{V: CtLeaf{}}} }
        }
        impl RtIface for Item { type Out = RtTarget }
        impl Carrier for Other { type Val = Item.Out }
        type ValOf[T Carrier] = T.Val

        impl Super for ValOf[Other] { type SOut = int }
        impl Super for RtTarget { type SOut = Ast }

        fn UseSuper(x NeedSuper[RtTarget]) int { _ = x; return 42 }
        macro Keep(x Ast) Ast { return x }
        fn Run() int { return Keep!(UseSuper(NeedSuper[RtTarget]{V: RtTarget{}})) }
    "#;
    assert_eq!(run_jit_i64("asym_fn", asym_fn), 42);
}

#[test]
fn regression_m4a_iter8_a3_growing_vs_non_growing_reentry() {
    // 1. ITER7-CHAL2-DEFECT-4 Reproducer 1: 9-level shrinking concrete blanket-impl chain
    //    `Box^9[RtWrap[RtWrapper]]` via `impl[T A] A for Box[T]` strips `CtUse` cleanly.
    let box9_macro = r#"
        package main
        type Producer interface { type Out }
        type Mark interface { type Tag }
        type CtLeaf struct {}
        type RtWrapper struct {}
        impl Producer for RtWrapper { type Out = CtLeaf }
        impl Mark for CtLeaf { type Tag = Ast }
        type NeedMark[T Mark] struct { V T }
        type A interface { type X }
        type RtWrap[T] struct { V T }
        type Box[T] struct { V T }
        impl[T Producer] A for RtWrap[T] { type X = NeedMark[T.Out] }
        impl[T A] A for Box[T] { type X = int }
        type NeedA[T A] struct { V T }
        fn CtUse(x NeedA[Box[Box[Box[Box[Box[Box[Box[Box[Box[RtWrap[RtWrapper]]]]]]]]]]]) int { _ = x; return 0 }
        macro Keep(x Ast) Ast { return x }
        fn Run() int { return Keep!(42) }
    "#;
    assert_eq!(run_jit_i64("box9_macro", box9_macro), 42);

    // 2. ITER7-CHAL2-DEFECT-4 Reproducer 2: 9-level non-growing concrete state machine
    //    `Walk[St9] -> Walk[St8] -> ... -> Walk[St0]` strips `CtUse` cleanly.
    let walk9_macro = r#"
        package main
        type Producer interface { type Out }
        type Mark interface { type Tag }
        type CtLeaf struct {}
        type RtWrapper struct {}
        impl Producer for RtWrapper { type Out = CtLeaf }
        impl Mark for CtLeaf { type Tag = Ast }
        type NeedMark[T Mark] struct { V T }
        type Holder[T Producer] struct { W NeedMark[T.Out] }

        type Step interface { type Next; type Payload }
        type St0 struct {}
        type St1 struct {}
        type St2 struct {}
        type St3 struct {}
        type St4 struct {}
        type St5 struct {}
        type St6 struct {}
        type St7 struct {}
        type St8 struct {}
        type St9 struct {}
        impl Step for St0 { type Next = St0; type Payload = Holder[RtWrapper] }
        impl Step for St1 { type Next = St0; type Payload = int }
        impl Step for St2 { type Next = St1; type Payload = int }
        impl Step for St3 { type Next = St2; type Payload = int }
        impl Step for St4 { type Next = St3; type Payload = int }
        impl Step for St5 { type Next = St4; type Payload = int }
        impl Step for St6 { type Next = St5; type Payload = int }
        impl Step for St7 { type Next = St6; type Payload = int }
        impl Step for St8 { type Next = St7; type Payload = int }
        impl Step for St9 { type Next = St8; type Payload = int }

        type Walk[T Step] struct { Next *Walk[T.Next]; P T.Payload }
        fn CtUse(x *Walk[St9]) int { _ = x; return 0 }
        macro Keep(x Ast) Ast { return x }
        fn Run() int { return Keep!(42) }
    "#;
    assert_eq!(run_jit_i64("walk9_macro", walk9_macro), 42);

    // 3. Growing polymorphic recursion (`Poly[Box[T]]`) still terminates cleanly!
    let poly_rec = r#"
        package main
        type Box[T] struct { V T }
        type Poly[T] struct { Next *Poly[Box[T]]; V T }
        type CtOnly struct { A Ast }
        fn UsePoly(p *Poly[int]) int { _ = p; return 42 }
        macro Keep(x Ast) Ast { return x }
        fn Run() int {
            var p Poly[int] = Poly[int]{Next: &Poly[Box[int]]{Next: &Poly[Box[Box[int]]]{}, V: Box[int]{V: 1}}, V: 0}
            _ = p
            return Keep!(42)
        }
    "#;
    let res = mink_driver::check_source("poly_rec_term.mink", poly_rec);
    // Just verify header stripping terminated cleanly (not infinite recursion) and UsePoly survives.
    let codes: Vec<_> = res
        .diagnostics
        .iter()
        .filter_map(|d| d.code.as_deref())
        .collect();
    assert!(
        !codes.contains(&"E0205"),
        "poly_rec should terminate cleanly, got {codes:?}:\n{}",
        res.render_diagnostics_plain()
    );
}

#[test]
fn regression_m4a_iter8_a4_generic_wrapper_value_cycles_and_inherent_ct_pinning() {
    // 1. ITER7-CHAL2-DEFECT-5: generic value-wrapper cycles MUST preserve E0403 / E0257.
    let cyclic_cases: &[(&str, &str, &[&str])] = &[
        (
            "wrapper_box_bad",
            r#"
            package main
            type Box[T] struct { Val T }
            type Bad struct { Inner Box[Bad]; X Ast }
            macro Keep(x Ast) Ast { return x }
            fn Run() int { return Keep!(42) }
            "#,
            &["E0403", "E0220"],
        ),
        (
            "wrapper_enum_bad",
            r#"
            package main
            type WrapE[T] enum { V(T) }
            type Bad struct { Inner WrapE[Bad]; X Ast }
            macro Keep(x Ast) Ast { return x }
            fn Run() int { return Keep!(42) }
            "#,
            &["E0403", "E0220", "E0240"],
        ),
        (
            "wrapper_newtype_bad",
            r#"
            package main
            type WrapNt[T] T
            type Bad struct { Inner WrapNt[Bad]; X Ast }
            macro Keep(x Ast) Ast { return x }
            fn Run() int { return Keep!(42) }
            "#,
            &["E0403", "E0220", "E0401"],
        ),
        (
            "wrapper_generic_bad_t",
            r#"
            package main
            type Box[T] struct { Val T }
            type Bad[T] struct { Inner Box[Bad[T]]; X Ast }
            fn Use(b Bad[int]) int { _ = b; return 42 }
            macro Keep(x Ast) Ast { return x }
            fn Run() int { return Keep!(42) }
            "#,
            &["E0257", "E0403", "E0220"],
        ),
    ];
    for &(label, src, expected_any) in cyclic_cases {
        let res = mink_driver::check_source(&format!("{label}.mink"), src);
        let codes: Vec<_> = res
            .diagnostics
            .iter()
            .filter_map(|d| d.code.as_deref())
            .collect();
        assert!(
            codes.iter().any(|c| expected_any.contains(c)),
            "`{label}` must preserve cycle diagnostic ({expected_any:?}), got codes={codes:?}:\n{}",
            res.render_diagnostics_plain()
        );
    }

    // Passing controls: pointer & slice generic wrappers break cycles and strip cleanly!
    let indirect_wrappers_ok = r#"
        package main
        type PtrBox[T] struct { P *T }
        type SliceBox[T] struct { S []T }
        type OkNode struct { Next PtrBox[OkNode]; Kids SliceBox[OkNode]; X Ast }
        macro Keep(x Ast) Ast { return x }
        fn Run() int { return Keep!(42) }
    "#;
    assert_eq!(
        run_jit_i64("indirect_wrappers_ok", indirect_wrappers_ok),
        42
    );

    // 2. ITER7-CHAL2-DEFECT-6: inherent `impl Ct` with broken or duplicate child method MUST NOT
    //    be silently stripped, while clean CT sibling methods inside the block still strip.
    let broken_inherent_ct = r#"
        package main
        type Ct struct { X Ast }
        impl Ct {
            fn CleanCt(*self) Ast { return self.X }
            fn Broken(*self) Unknown { return 0 }
        }
        macro Keep(x Ast) Ast { return x }
        fn Run() int { return Keep!(42) }
    "#;
    let res = mink_driver::check_source("broken_inherent_ct.mink", broken_inherent_ct);
    let codes: Vec<_> = res
        .diagnostics
        .iter()
        .filter_map(|d| d.code.as_deref())
        .collect();
    assert!(
        codes.contains(&"E0202"),
        "inherent impl Ct broken method must emit E0202, got codes={codes:?}:\n{}",
        res.render_diagnostics_plain()
    );

    let dup_inherent_ct = r#"
        package main
        type Ct struct { X Ast }
        impl Ct {
            fn Dup(*self) int { return 1 }
            fn Dup(*self) int { return 2 }
        }
        macro Keep(x Ast) Ast { return x }
        fn Run() int { return Keep!(42) }
    "#;
    let res = mink_driver::check_source("dup_inherent_ct.mink", dup_inherent_ct);
    assert!(
        res.diagnostics.has_errors(),
        "inherent impl Ct duplicate method must NOT be silently stripped"
    );

    // Clean CT sibling method inside an inherent `impl Rt` with a broken sibling method still
    // strips cleanly so runtime sema reports ONLY the genuine `E0202` on `Unknown` (not `Ast`).
    let mixed_inherent_rt = r#"
        package main
        type Rt struct { V int }
        impl Rt {
            fn CleanCt(*self) Ast { return ast_parse_expr("1") }
            fn Broken(*self) Unknown { return 0 }
        }
        macro Keep(x Ast) Ast { return x }
        fn Run() int { return Keep!(42) }
    "#;
    let res = mink_driver::check_source("mixed_inherent_rt.mink", mixed_inherent_rt);
    let codes: Vec<_> = res
        .diagnostics
        .iter()
        .filter_map(|d| d.code.as_deref())
        .collect();
    assert_eq!(
        codes,
        vec!["E0202"],
        "mixed inherent impl Rt must strip CleanCt and keep only E0202 on Unknown, got {codes:?}:\n{}",
        res.render_diagnostics_plain()
    );
}

#[test]
fn regression_m4a_iter8_chal1_and_rev2_e2e_jit_and_exact_e0272() {
    // Valid E2E JIT controls confirming zero regressions on BUG-1..4.
    let valid_e2e = r#"
        package main
        fn Add1(x int) int { return x + 1 }
        macro Controls() Ast {
            p := ast_parse_expr("pf")
            f := ast_parse_expr("Add1")
            b := ast_parse_stmt("{ acc += 10 }")
            e0 := ast_parse_expr("0")
            pi := ast_parse_expr("pi")
            s_if := ast_parse_stmt("if true { acc += 1 }")
            loop_b := ast_parse_stmt("{ acc += 1; break }")
            res_id := ast_splice(ast_call_ident("res"))
            return ast_parse_stmt(
                "fnVal := Add1; pf := &fnVal; idx := 0; pi := &idx; fs := []fn(int) int{Add1}; acc := 0; " +
                "for " + ast_splice(loop_b) + "; false; " + ast_splice(s_if) + "; " +
                "acc += (*" + ast_splice(p) + ")(9); " +
                "acc += ((" + ast_splice(f) + "))(9); " +
                "((fn() " + ast_splice(b) + "))(); " +
                "acc += fs[(" + ast_splice(e0) + ")](3); " +
                "acc += fs[(*" + ast_splice(pi) + ")](2); " +
                "acc += fs[*(" + ast_splice(pi) + ")](2); " +
                res_id + " = acc")
        }
        fn Run() int {
            res := 0
            Controls!()
            return res
        }
    "#;
    // acc = 1 (loop_b) + 1 (s_if) + 10 ((*pf)(9)) + 10 (((Add1))(9)) + 10 (((fn() b))())
    //     + 4 (fs[(0)](3)) + 3 (fs[(*pi)](2)) + 3 (fs[*(pi)](2)) = 42!
    assert_eq!(run_jit_i64("valid_e2e", valid_e2e), 42);

    // E2E negative cases: MUST emit exact ["E0272"] with 0 placeholder leaks and 0 silent loops.
    let neg_cases: &[(&str, &str)] = &[
        (
            "e2e_chal1_1a_for_if_empty_body",
            r#"
            package main
            macro Bad() Ast {
                s := ast_parse_stmt("if true { _ = 1 }")
                return ast_parse_stmt("for " + ast_splice(s) + "; false; {}")
            }
            fn Run() int { Bad!(); return 0 }
            "#,
        ),
        (
            "e2e_chal1_1a_for_if_foo_struct",
            r#"
            package main
            type Foo struct {}
            macro Bad() Ast {
                s := ast_parse_stmt("if true { _ = 1 }")
                return ast_parse_stmt("for " + ast_splice(s) + "; false; _ = Foo{}")
            }
            fn Run() int { Bad!(); return 0 }
            "#,
        ),
        (
            "e2e_chal1_1b_for_post_if_body",
            r#"
            package main
            macro Bad() Ast {
                s1 := ast_parse_stmt("x := 42")
                s2 := ast_parse_stmt("if true { _ = 1 }")
                return ast_parse_stmt("for " + ast_splice(s1) + "; false; " + ast_splice(s2) + " {}")
            }
            fn Run() int { Bad!(); return 0 }
            "#,
        ),
        (
            "e2e_chal1_2a_labeled_for_body_splice",
            r#"
            package main
            macro Bad() Ast {
                s := ast_parse_stmt("x := 42")
                inner := ast_parse_stmt("for { break }")
                i := ast_splice(ast_call_ident("i"))
                return ast_parse_stmt("for " + ast_splice(s) + "; false; " + i + " += 1 { lbl: " + ast_splice(inner) + " }")
            }
            fn Run() int { i := 0; Bad!(); return i }
            "#,
        ),
        (
            "e2e_chal1_2b_labeled_block_body_zero_inner_splice",
            r#"
            package main
            macro Bad() Ast {
                s := ast_parse_stmt("x := 42")
                i := ast_splice(ast_call_ident("i"))
                return ast_parse_stmt("for " + ast_splice(s) + "; false; " + i + " += 1 { lbl: { break } }")
            }
            fn Run() int { i := 0; Bad!(); return i }
            "#,
        ),
        (
            "e2e_chal1_3a_tuple_conv_int_e0",
            r#"
            package main
            macro Bad() Ast {
                e := ast_parse_expr("0")
                return ast_parse_expr("(int, " + ast_splice(e) + ")(x)")
            }
            fn Run() int { x := (1, 2); _ = Bad!(); return 0 }
            "#,
        ),
        (
            "e2e_chal1_3b_fn_int_e0_conv",
            r#"
            package main
            macro Bad() Ast {
                e := ast_parse_expr("0")
                return ast_parse_expr("(fn(int) " + ast_splice(e) + ")(f)")
            }
            fn Run() int { f := fn(x int) {}; _ = Bad!(); return 0 }
            "#,
        ),
        (
            "e2e_chal1_3c_slice_e0_conv",
            r#"
            package main
            macro Bad() Ast {
                e := ast_parse_expr("0")
                return ast_parse_expr("([]" + ast_splice(e) + ")(x)")
            }
            fn Run() int { x := []int{1}; _ = Bad!(); return 0 }
            "#,
        ),
        (
            "e2e_chal1_4a_generic_tuple_int_e0",
            r#"
            package main
            fn Id[T](x int) int { return x }
            macro Bad() Ast {
                e := ast_parse_expr("0")
                return ast_parse_expr("Id[(int, " + ast_splice(e) + ")](1)")
            }
            fn Run() int { return Bad!() }
            "#,
        ),
        (
            "e2e_chal1_4b_generic_paren_slice_e0",
            r#"
            package main
            fn Id[T](x int) int { return x }
            macro Bad() Ast {
                e := ast_parse_expr("0")
                return ast_parse_expr("Id[([]" + ast_splice(e) + ")](1)")
            }
            fn Run() int { return Bad!() }
            "#,
        ),
        (
            "e2e_chal1_4c_method_paren_slice_e0",
            r#"
            package main
            type Box struct {}
            impl Box { fn Map[T](*self, x int) int { return x } }
            macro Bad() Ast {
                e := ast_parse_expr("0")
                return ast_parse_expr("b.Map[([]" + ast_splice(e) + ")](1)")
            }
            fn Run() int { b := Box{}; return Bad!() }
            "#,
        ),
        (
            "e2e_rev2_f3_fn_stmt_dot",
            r#"
            package main
            macro Bad() Ast {
                s := ast_parse_stmt("x := 42")
                return ast_parse_expr("(fn() " + ast_splice(s) + ".A)(f)")
            }
            fn Run() int { f := fn() {}; _ = Bad!(); return 0 }
            "#,
        ),
    ];

    for &(label, src) in neg_cases {
        let res = mink_driver::check_source(&format!("{label}.mink"), src);
        let codes: Vec<_> = res
            .diagnostics
            .iter()
            .filter_map(|d| d.code.as_deref())
            .collect();
        assert!(
            !codes.is_empty() && codes.iter().all(|&c| c == "E0272"),
            "case `{label}` expected only E0272, got codes={codes:?}:\n{}",
            res.render_diagnostics_plain()
        );
        assert!(
            res.diagnostics.iter().all(|d| {
                !d.message.contains("__mink_ast_splice_")
                    && d.labels
                        .iter()
                        .all(|lbl| !lbl.message.contains("__mink_ast_splice_"))
                    && d.help
                        .as_deref()
                        .is_none_or(|h| !h.contains("__mink_ast_splice_"))
            }),
            "case `{label}` leaked placeholder:\n{}",
            res.render_diagnostics_plain()
        );
    }
}

fn diag_codes(label: &str, src: &str) -> (Vec<String>, String) {
    let out = mink_driver::check_source(&format!("{label}.mink"), src);
    let codes: Vec<String> = out
        .diagnostics
        .iter()
        .filter_map(|d| d.code.clone())
        .collect();
    let rendered = out.render_diagnostics_plain();
    (codes, rendered)
}

#[test]
fn m4a_iter9_transactional_rollback_plain_arrays() {
    // 1. Rev 1 1A: plain non-macro First = [N]MissingType, Second = [K]int -> zero ICE panic, exact ["E0202"].
    let rev1_1a = r#"
        package main
        type Prod interface { type Out }
        type OutOf[T Prod] = T.Out
        type Src struct {}
        impl Prod for Src { type Out = u8 }
        const K OutOf[Src] = 2
        type Drop[A, B] = A
        const N Drop[OutOf[Src], Second] = 3
        type First = [N]MissingType
        type Second = [K]int
        fn main() {
            var b Second = [2]int{1, 2}
            _ = b
        }
    "#;
    let (codes, rendered) = diag_codes("rev1_1a", rev1_1a);
    assert_eq!(codes, vec!["E0202"], "rev1_1a:\n{rendered}");

    // 2. Rev 1 1B: Second1/Second2 = [K]int with K = 2 MUST NOT suffer index-0 reuse from First = [N]int (N = 3).
    let rev1_1b_valid = r#"
        package main
        type Prod interface { type Out }
        type OutOf[T Prod] = T.Out
        type Src struct {}
        impl Prod for Src { type Out = u8 }
        const K OutOf[Src] = 2
        type First = [N]int
        type Drop[A, B] = A
        const N Drop[OutOf[Src], (Second1, Second2)] = 3
        type Second1 = [K]int
        type Second2 = [K]int
        fn Run() int {
            var a First = [3]int{10, 12, 10}
            var b1 Second1 = [2]int{3, 4}
            var b2 Second2 = [2]int{1, 2}
            return a[0] + a[1] + a[2] + b1[0] + b1[1] + b2[0] + b2[1]
        }
    "#;
    assert_eq!(run_jit_i64("rev1_1b_valid", rev1_1b_valid), 42);

    let rev1_1b_broken = r#"
        package main
        type Prod interface { type Out }
        type OutOf[T Prod] = T.Out
        type Src struct {}
        impl Prod for Src { type Out = u8 }
        const K OutOf[Src] = 2
        type First = [N]int
        type Drop[A, B] = A
        const N Drop[OutOf[Src], (Second1, Second2)] = 3
        type Second1 = [K]int
        type Second2 = [K]int
        fn main() {
            var a First = [3]int{10, 20, 12}
            var b1 Second1 = [3]int{1, 2, 3}
            var b2 Second2 = "NOT EVEN AN ARRAY"
            _ = a
            _ = b1
            _ = b2
        }
    "#;
    let (codes, rendered) = diag_codes("rev1_1b_broken", rev1_1b_broken);
    assert_eq!(
        codes.iter().filter(|c| c.as_str() == "E0206").count(),
        2,
        "rev1_1b_broken must report BOTH E0206s:\n{rendered}"
    );

    // 3. Chal 2 1B-i/ii: pure non-macro BadAlias = [K]int (K = 5) vs ArrAlias = [A]int (A = 1).
    let chal2_1b_valid = r#"
        package main
        type Prod interface { type Out }
        type OutOf[T Prod] = T.Out
        type Src struct {}
        type RtU8 = OutOf[Src]
        const K RtU8 = 5
        type ArrAlias = [A]int
        type BadAlias = [K]int
        type Ignore[T] = u8
        const A Ignore[BadAlias] = RtU8(1)
        impl Prod for Src { type Out = u8 }
        fn Take(x BadAlias) int { return len(x) }
        fn Run() int {
            arr := [5]int{10, 20, 30, 40, 50}
            return Take(arr)
        }
    "#;
    assert_eq!(run_jit_i64("chal2_1b_valid", chal2_1b_valid), 5);

    let chal2_1b_wrong_len = r#"
        package main
        type Prod interface { type Out }
        type OutOf[T Prod] = T.Out
        type Src struct {}
        type RtU8 = OutOf[Src]
        const K RtU8 = 5
        type ArrAlias = [A]int
        type BadAlias = [K]int
        type Ignore[T] = u8
        const A Ignore[BadAlias] = RtU8(1)
        impl Prod for Src { type Out = u8 }
        fn Take(x BadAlias) int { return len(x) }
        fn Run() int {
            arr := [1]int{99}
            return Take(arr)
        }
    "#;
    let (codes, rendered) = diag_codes("chal2_1b_wrong_len", chal2_1b_wrong_len);
    assert_eq!(codes, vec!["E0206"], "chal2_1b_wrong_len:\n{rendered}");

    // 4. Plain non-macro committed inner alias Second = [1]MissingType inside deferred N -> E0202.
    let plain_second_missing = r#"
        package main
        type Prod interface { type Out }
        type OutOf[T Prod] = T.Out
        type Src struct {}
        impl Prod for Src { type Out = u8 }
        type Drop[A, B] = A
        const N Drop[OutOf[Src], Second] = 3
        type First = [N]int
        type Second = [1]MissingType
        fn main() {}
    "#;
    let (codes, rendered) = diag_codes("plain_second_missing", plain_second_missing);
    assert_eq!(codes, vec!["E0202"], "plain_second_missing:\n{rendered}");

    // 5. Plain non-macro cyclic alias A = [N]int; const N Drop[A, int] = K -> E0400 preserved!
    let plain_cyclic_alias = r#"
        package main
        type Prod interface { type Out }
        type OutOf[T Prod] = T.Out
        type Src struct {}
        impl Prod for Src { type Out = u8 }
        const K OutOf[Src] = 2
        type Drop[A, B] = A
        type A = [N]int
        const N Drop[A, int] = K
        fn main() {}
    "#;
    let (codes, rendered) = diag_codes("plain_cyclic_alias", plain_cyclic_alias);
    assert!(
        codes.iter().any(|c| c == "E0400"),
        "plain_cyclic_alias must preserve E0400, got {codes:?}:\n{rendered}"
    );
}

#[test]
fn m4a_iter9_transactional_rollback_plain_diags() {
    let cases: &[(&str, &str, &str)] = &[
        // Rev 1 1C-i: committed inner C2 with E0256 before const N = C2 + K deferral
        (
            "rev1_1ci_e0256",
            r#"
            package main
            type Prod interface { type Out }
            type OutOf[T Prod] = T.Out
            type Src struct {}
            impl Prod for Src { type Out = u8 }
            type SomeIface interface { fn Ping(*self) int }
            type NeedIface[T SomeIface] struct { V T }
            type Drop[A, B] = A
            const K OutOf[Src] = 2
            const C2 Drop[u8, NeedIface[int]] = 1
            const N = C2 + K
            type First = [N]int
            fn main() { var a First = [3]int{1, 2, 3}; _ = a }
            "#,
            "E0256",
        ),
        // Rev 1 1C-i: committed inner C2 with immediate E0262 map key error
        (
            "rev1_1ci_e0262",
            r#"
            package main
            type Prod interface { type Out }
            type OutOf[T Prod] = T.Out
            type Src struct {}
            impl Prod for Src { type Out = u8 }
            type Drop[A, B] = A
            const K OutOf[Src] = 2
            const C2 Drop[u8, map[[]int]int] = 1
            const N = C2 + K
            type First = [N]int
            fn main() { var a First = [3]int{1, 2, 3}; _ = a }
            "#,
            "E0262",
        ),
        // Rev 1 1C-ii: Pass 1b deferral after committed inner C2
        (
            "rev1_1cii_pass1b_e0256",
            r#"
            package main
            type SomeIface interface { fn Ping(*self) int }
            type NeedIface[T SomeIface] struct { V T }
            type Drop[A, B] = A
            const C2 Drop[u8, NeedIface[int]] = 2
            type FwdA interface { type Out }
            type FwdB interface { type Val }
            type S struct {}
            impl FwdA for S { type Out = ([C2]int, S.Val) }
            impl FwdB for S { type Val = int }
            fn main() {}
            "#,
            "E0256",
        ),
        // Rev 2 1A: lookup_or_eval_const rollback preserves committed inner D's E0256
        (
            "rev2_1a_const_e0256",
            r#"
            package main
            type RtProd interface { type Size }
            type SizeOf[T RtProd] = T.Size
            type RtSrc struct {}
            const E SizeOf[RtSrc] = 2
            type SomeIface interface {}
            type BadType struct {}
            type TagNt[T SomeIface] u8
            const D TagNt[BadType] = 1
            const C u8 = u8(D) + E
            type Holder struct { X [C]int }
            impl RtProd for RtSrc { type Size = u8 }
            fn Run() int { return int(C) }
            "#,
            "E0256",
        ),
        // Rev 2 1B: Pass 1b rollback preserves committed inner D's E0256
        (
            "rev2_1b_pass1b_e0256",
            r#"
            package main
            type SomeIface interface {}
            type BadType struct {}
            type TagNt[T SomeIface] u8
            const D TagNt[BadType] = 1
            type Fwd interface { type Out }
            type FwdS struct {}
            type Consumer interface { type Item }
            type Holder struct {}
            impl Consumer for Holder { type Item = ([D]int, FwdS.Out) }
            impl Fwd for FwdS { type Out = int }
            fn Run() int { return 42 }
            "#,
            "E0256",
        ),
        // Rev 2 pass1b_d_e0206_lost: const D u8 = "bad" inside Pass 1b deferral
        (
            "rev2_pass1b_d_e0206",
            r#"
            package main
            const D u8 = "bad"
            type Fwd interface { type Out }
            type FwdS struct {}
            type Consumer interface { type Item }
            type Holder struct {}
            impl Consumer for Holder { type Item = ([D]int, FwdS.Out) }
            impl Fwd for FwdS { type Out = int }
            fn Run() int { return 42 }
            "#,
            "E0206",
        ),
        // Rev 2 1F: oversized array E0403 inside committed inner D across Pass 1b deferral
        (
            "rev2_1f_pass1b_array_e0403",
            r#"
            package main
            type Big struct { A [1024]int }
            type WrapNt[T] u8
            const D WrapNt[[1000000]Big] = 1
            type Fwd interface { type Out }
            type FwdS struct {}
            type Consumer interface { type Item }
            type Holder struct {}
            impl Consumer for Holder { type Item = ([D]int, FwdS.Out) }
            impl Fwd for FwdS { type Out = int }
            fn Run() int { return 42 }
            "#,
            "E0403",
        ),
        // Rev 2 1C (const rollback): phantom generic alias Ignore[[K]int] -> E0256
        (
            "rev2_1c_const_phantom_alias_e0256",
            r#"
            package main
            type RtProd interface { type Size }
            type SizeOf[T RtProd] = T.Size
            type RtSrc struct {}
            const K SizeOf[RtSrc] = 4
            const E SizeOf[RtSrc] = 2
            type SomeIface interface {}
            type Ignore[T SomeIface] = u8
            const D Ignore[[K]int] = 1
            const C u8 = D + E
            type Holder struct { X [C]int }
            impl RtProd for RtSrc { type Size = u8 }
            fn Run() int { return int(C) }
            "#,
            "E0256",
        ),
        // Rev 2 1C (Pass 1b rollback): phantom generic alias Ignore[[K]int] -> E0256
        (
            "rev2_1c_pass1b_phantom_alias_e0256",
            r#"
            package main
            type RtProd interface { type Size }
            type SizeOf[T RtProd] = T.Size
            type RtSrc struct {}
            const K SizeOf[RtSrc] = 4
            type SomeIface interface {}
            type Ignore[T SomeIface] = u8
            const D Ignore[[K]int] = 1
            type Fwd interface { type Out }
            type FwdS struct {}
            type Consumer interface { type Item }
            type Holder struct {}
            impl Consumer for Holder { type Item = ([D]int, FwdS.Out) }
            impl Fwd for FwdS { type Out = int }
            impl RtProd for RtSrc { type Size = u8 }
            fn Run() int { return 42 }
            "#,
            "E0256",
        ),
        // Rev 2 1G: phantom generic alias Ignore[[BadLen]int] where BadLen is string -> E0402
        (
            "rev2_1g_pass1b_bad_len_e0402",
            r#"
            package main
            type RtProd interface { type Size }
            type SizeOf[T RtProd] = T.Size
            type RtSrc struct {}
            const BadLen SizeOf[RtSrc] = "oops"
            type Ignore[T] = u8
            const D Ignore[[BadLen]int] = 1
            type Fwd interface { type Out }
            type FwdS struct {}
            type Consumer interface { type Item }
            type Holder struct {}
            impl Consumer for Holder { type Item = ([D]int, FwdS.Out) }
            impl Fwd for FwdS { type Out = int }
            impl RtProd for RtSrc { type Size = string }
            fn Run() int { return 42 }
            "#,
            "E0402",
        ),
        // Chal 2 1C (5 variants): const B E0256, negative array len E0402, map key E0262, BadAlias E0256, BadNt E0256
        (
            "chal2_1c_const_b_e0256",
            r#"
            package main
            type Prod interface { type Out }
            type OutOf[T Prod] = T.Out
            type Src struct {}
            type RtU8 = OutOf[Src]
            type SomeIface interface {}
            type NoImpl struct {}
            type AliasWithBound[T SomeIface] = u8
            const B AliasWithBound[NoImpl] = 2
            const A = B + RtU8(1)
            type Holder struct { Arr [A]int }
            impl Prod for Src { type Out = u8 }
            fn Run() int { return 42 }
            "#,
            "E0256",
        ),
        (
            "chal2_1c_neg_array_len_e0402",
            r#"
            package main
            type Prod interface { type Out }
            type OutOf[T Prod] = T.Out
            type Src struct {}
            type RtI8 = OutOf[Src]
            type Ignore[T] = i8
            const K RtI8 = -1
            const B Ignore[[K]int] = 2
            const A = B + RtI8(1)
            type Holder struct { Arr [A]int }
            impl Prod for Src { type Out = i8 }
            fn Run() int { return 42 }
            "#,
            "E0402",
        ),
        (
            "chal2_1c_map_key_e0262",
            r#"
            package main
            type Prod interface { type Out }
            type OutOf[T Prod] = T.Out
            type Src struct {}
            type RtU8 = OutOf[Src]
            type Ignore[T] = u8
            const K RtU8 = 2
            const B Ignore[map[[K]int]int] = 2
            const A = B + RtU8(1)
            type Holder struct { Arr [A]int }
            impl Prod for Src { type Out = u8 }
            fn Run() int { return 42 }
            "#,
            "E0262",
        ),
        (
            "chal2_1c_bad_alias_e0256",
            r#"
            package main
            type Prod interface { type Out }
            type OutOf[T Prod] = T.Out
            type Src struct {}
            type RtU8 = OutOf[Src]
            type SomeIface interface {}
            type NoImpl struct {}
            type AliasWithBound[T SomeIface] = u8
            type BadAlias = AliasWithBound[NoImpl]
            type ArrAlias = [A]int
            const A BadAlias = RtU8(1)
            impl Prod for Src { type Out = u8 }
            fn Run() int { return 42 }
            "#,
            "E0256",
        ),
        (
            "chal2_1c_bad_nt_e0256",
            r#"
            package main
            type Prod interface { type Out }
            type OutOf[T Prod] = T.Out
            type Src struct {}
            type RtU8 = OutOf[Src]
            type SomeIface interface {}
            type NoImpl struct {}
            type AliasWithBound[T SomeIface] = u8
            type BadNt AliasWithBound[NoImpl]
            type ArrAlias = [A]int
            const A BadNt = BadNt(RtU8(1))
            impl Prod for Src { type Out = u8 }
            fn Run() int { return 42 }
            "#,
            "E0256",
        ),
        // Bonus: UnaryLayer::Array [D + E]int where D commits with duplicate const E0201 while E defers!
        (
            "bonus_unary_array_dup_const_e0201",
            r#"
            package main
            type Prod interface { type Out }
            type OutOf[T Prod] = T.Out
            type Src struct {}
            impl Prod for Src { type Out = u8 }
            const E OutOf[Src] = 2
            const D u8 = 1
            const D u8 = 1
            type Holder struct { Arr [D + E]int }
            fn Run() int { return 42 }
            "#,
            "E0201",
        ),
    ];

    for &(label, src, expected_code) in cases {
        let (codes, rendered) = diag_codes(label, src);
        assert!(
            codes.iter().any(|c| c == expected_code),
            "case `{label}` expected `{expected_code}`, got {codes:?}:\n{rendered}"
        );
    }
}

#[test]
fn m4a_iter9_transactional_rollback_macro_stripping() {
    // 1. Rev 1 1C-i in check_macro_package (macro Keep referencing broken C2 -> E0256)
    let rev1_1ci_macro_used = r#"
        package main
        type Prod interface { type Out }
        type OutOf[T Prod] = T.Out
        type Src struct {}
        impl Prod for Src { type Out = u8 }
        type SomeIface interface { fn Ping(*self) int }
        type NeedIface[T SomeIface] struct { V T }
        type Drop[A, B] = A
        const K OutOf[Src] = 2
        const C2 Drop[u8, NeedIface[int]] = 1
        const N = C2 + K
        type First = [N]int
        macro Keep(x Ast) Ast { var v u8 = C2; _ = v; return x }
        fn Run() int { var a First = [3]int{1, 2, 3}; _ = a; return Keep!(42) }
    "#;
    let (codes, rendered) = diag_codes("rev1_1ci_macro_used", rev1_1ci_macro_used);
    assert!(
        codes.iter().any(|c| c == "E0256"),
        "rev1_1ci_macro_used expected E0256, got {codes:?}:\n{rendered}"
    );

    // Rev 1 1C-i in macro file where macro does NOT reference C2 -> runtime still reports E0256
    let rev1_1ci_macro_unused = r#"
        package main
        type Prod interface { type Out }
        type OutOf[T Prod] = T.Out
        type Src struct {}
        impl Prod for Src { type Out = u8 }
        type SomeIface interface { fn Ping(*self) int }
        type NeedIface[T SomeIface] struct { V T }
        type Drop[A, B] = A
        const K OutOf[Src] = 2
        const C2 Drop[u8, NeedIface[int]] = 1
        const N = C2 + K
        type First = [N]int
        macro Keep(x Ast) Ast { return x }
        fn Run() int { var a First = [3]int{1, 2, 3}; _ = a; return Keep!(42) }
    "#;
    let (codes, rendered) = diag_codes("rev1_1ci_macro_unused", rev1_1ci_macro_unused);
    assert!(
        codes.iter().any(|c| c == "E0256"),
        "rev1_1ci_macro_unused expected E0256, got {codes:?}:\n{rendered}"
    );

    // 2. Chal 2 1A (b5_bug1_ice_panic_empty_deferred_array_lens_leaked_alias) -> zero panic, JIT 42.
    let chal2_1a_ice = r#"
        package main
        type Prod interface { type Out }
        type OutOf[T Prod] = T.Out
        type Src struct {}
        type RtU8 = OutOf[Src]
        const K RtU8 = 5
        type ArrAlias = [A]RtU8
        type BadAlias = [K]int
        type Ignore[T] = u8
        const A Ignore[BadAlias] = RtU8(1)
        impl Prod for Src { type Out = u8 }
        type Ct struct { X Ast }
        macro Keep(x Ast) Ast { return x }
        fn Run() int { return Keep!(42) }
    "#;
    assert_eq!(run_jit_i64("chal2_1a_ice", chal2_1a_ice), 42);

    // 3. Chal 2 1D (Pass 1a AND 2-hop Step B1): valid macro const N must strip cleanly -> JIT 42.
    let chal2_1d_pass1a = r#"
        package main
        type RtProd interface { type Out }
        type RtOutOf[T RtProd] = T.Out
        type RtSrc struct {}
        type RtU8 = RtOutOf[RtSrc]
        type SomeIface interface { type Tag }
        type RtWrap struct {}
        impl SomeIface for RtWrap { type Tag = Ast }
        type AliasWithBound[T SomeIface] = u8
        const N AliasWithBound[RtWrap] = 2
        type Pair[A, B] struct { X A; Y B }
        type Consumer interface {}
        impl Consumer for Pair[[N]int, RtU8] {}
        impl RtProd for RtSrc { type Out = u8 }
        macro Keep(x Ast) Ast { return x }
        fn Run() int { return Keep!(42) }
    "#;
    assert_eq!(run_jit_i64("chal2_1d_pass1a", chal2_1d_pass1a), 42);

    let chal2_1d_step_b1 = r#"
        package main
        type Prod1 interface { type Out1 }
        type Prod2 interface { type Out2 }
        type OutOf1[T Prod1] = T.Out1
        type OutOf2[T Prod2] = T.Out2
        type P1 struct {}
        type P2 struct {}
        type RtA = OutOf1[P1]
        type RtB = OutOf2[RtA]
        type SomeIface interface { type Tag }
        type RtWrap struct {}
        impl SomeIface for RtWrap { type Tag = Ast }
        type AliasWithBound[T SomeIface] = u8
        const N AliasWithBound[RtWrap] = 2
        type Pair[A, B] struct { X A; Y B }
        type Consumer interface {}
        impl Consumer for Pair[[N]int, RtB] {}
        impl Prod1 for P1 { type Out1 = P2 }
        impl Prod2 for P2 { type Out2 = u8 }
        macro Keep(x Ast) Ast { return x }
        fn Run() int { return Keep!(42) }
    "#;
    assert_eq!(run_jit_i64("chal2_1d_step_b1", chal2_1d_step_b1), 42);

    // 4. Chal 2 1E: macro stripping Pass 1a & Pass 1b broken const N MUST preserve E0256/E0402/E0262!
    let chal2_1e_cases: &[(&str, &str, &str)] = &[
        (
            "chal2_1e_pass1a_e0256",
            r#"
            package main
            type RtProd interface { type Out }
            type RtOutOf[T RtProd] = T.Out
            type RtSrc struct {}
            type RtU8 = RtOutOf[RtSrc]
            type SomeIface interface {}
            type NoImpl struct {}
            type AliasWithBound[T SomeIface, U] = u8
            const N AliasWithBound[NoImpl, Ast] = 2
            type Pair[A, B] struct { X A; Y B }
            type Consumer interface {}
            impl Consumer for Pair[[N]int, RtU8] {}
            impl RtProd for RtSrc { type Out = u8 }
            macro Keep(x Ast) Ast { return x }
            fn Run() int { return Keep!(42) }
            "#,
            "E0256",
        ),
        (
            "chal2_1e_pass1b_e0256",
            r#"
            package main
            type RtProd interface { type Out }
            type RtOutOf[T RtProd] = T.Out
            type RtSrc struct {}
            type RtU8 = RtOutOf[RtSrc]
            type SomeIface interface {}
            type NoImpl struct {}
            type AliasWithBound[T SomeIface, U] = u8
            const N AliasWithBound[NoImpl, Ast] = 2
            type Pair[A, B] struct { X A; Y B }
            type Consumer interface { type Item }
            type Holder struct {}
            impl Consumer for Holder { type Item = Pair[[N]int, RtU8] }
            impl RtProd for RtSrc { type Out = u8 }
            macro Keep(x Ast) Ast { return x }
            fn Run() int { return Keep!(42) }
            "#,
            "E0256",
        ),
        (
            "chal2_1e_pass1a_neg_len_e0402",
            r#"
            package main
            type RtProd interface { type Out }
            type RtOutOf[T RtProd] = T.Out
            type RtSrc struct {}
            type RtI8 = RtOutOf[RtSrc]
            type Ignore[T] = i8
            const K RtI8 = -1
            const N Ignore[([K]int, Ast)] = 2
            type Pair[A, B] struct { X A; Y B }
            type Consumer interface {}
            impl Consumer for Pair[[N]int, RtI8] {}
            impl RtProd for RtSrc { type Out = i8 }
            macro Keep(x Ast) Ast { return x }
            fn Run() int { return Keep!(42) }
            "#,
            "E0402",
        ),
        (
            "chal2_1e_pass1a_map_key_e0262",
            r#"
            package main
            type RtProd interface { type Out }
            type RtOutOf[T RtProd] = T.Out
            type RtSrc struct {}
            type RtU8 = RtOutOf[RtSrc]
            type Ignore[T] = u8
            const K RtU8 = 2
            const N Ignore[(map[[K]int]int, Ast)] = 2
            type Pair[A, B] struct { X A; Y B }
            type Consumer interface {}
            impl Consumer for Pair[[N]int, RtU8] {}
            impl RtProd for RtSrc { type Out = u8 }
            macro Keep(x Ast) Ast { return x }
            fn Run() int { return Keep!(42) }
            "#,
            "E0262",
        ),
    ];
    for &(label, src, expected_code) in chal2_1e_cases {
        let (codes, rendered) = diag_codes(label, src);
        assert!(
            codes.iter().any(|c| c == expected_code),
            "case `{label}` expected `{expected_code}`, got {codes:?}:\n{rendered}"
        );
    }
}

#[test]
fn regression_m4a_iter9_a2_verified_deprioritized_impls() {
    let cases: &[(&str, &str)] = &[
        // 1. REV1-ITER8-F2: innocent runtime `impl Sub for RtTarget` colliding with `OtherX` on `X`
        (
            "rev1_ambig_victim_sub_otherx",
            r#"
            package main
            type Producer interface { type Out }
            type Mark interface { type Tag }
            type CtLeaf struct {}
            type RtWrapper struct {}
            impl Producer for RtWrapper { type Out = CtLeaf }
            impl Mark for CtLeaf { type Tag = Ast }
            type NeedMark[T Mark] struct { V T }
            type Holder[T Producer] struct { W NeedMark[T.Out] }

            type CtIface interface { type Out; fn H(*self) Holder[RtWrapper] }
            type RtIface interface { type Out }
            type Carrier interface { type Val }
            type Item struct {}
            type Other struct {}
            type CtTarget struct {}
            type RtTarget struct {}
            type Super interface { type SOut }
            type Sub interface { Super; type X; fn Get(*self) int }
            type OtherX interface { type X }
            type Carrier2 interface { type X2 }
            type Other2 struct {}

            impl CtIface for Item {
                type Out = CtTarget
                fn H(*self) Holder[RtWrapper] { return Holder[RtWrapper]{W: NeedMark[CtLeaf]{V: CtLeaf{}}} }
            }
            impl RtIface for Item { type Out = RtTarget }
            impl Carrier for Other { type Val = Item.Out }
            type ValOf[T Carrier] = T.Val

            impl Super for ValOf[Other] { type SOut = int }
            impl Super for RtTarget { type SOut = Ast }
            impl Sub for RtTarget { type X = int; fn Get(*self) int { return 41 } }
            impl OtherX for RtTarget { type X = string }
            impl Carrier2 for Other2 { type X2 = RtTarget.X }
            type X2Of[T Carrier2] = T.X2

            fn UseSub[T Sub](x *T) int { return x.Get() }
            macro Keep(x Ast) Ast { return x }
            fn Run() int {
                r := RtTarget{}
                var v X2Of[Other2] = 1
                return Keep!(UseSub[RtTarget](&r) + v)
            }
            "#,
        ),
        // 2. REV2-ITER8-FINDING-2: double ambiguous winner `SubA` + `SubB` on `RtTarget.X`
        (
            "rev2_double_ambig_winner_suba_subb",
            r#"
            package main
            type Producer interface { type Out }
            type Mark interface { type Tag }
            type CtLeaf struct {}
            type RtWrapper struct {}
            impl Producer for RtWrapper { type Out = CtLeaf }
            impl Mark for CtLeaf { type Tag = Ast }
            type NeedMark[T Mark] struct { V T }
            type Holder[T Producer] struct { W NeedMark[T.Out] }

            type CtIface interface { type Out; fn H(*self) Holder[RtWrapper] }
            type RtIface interface { type Out }
            type Carrier interface { type Val }
            type Item struct {}
            type Other struct {}
            type CtTarget struct {}
            type RtTarget struct {}
            type Super interface { type SOut }
            type SubA interface { Super; type X; fn Get(*self) int }
            type SubB interface { type X }

            impl CtIface for Item {
                type Out = CtTarget
                fn H(*self) Holder[RtWrapper] { return Holder[RtWrapper]{W: NeedMark[CtLeaf]{V: CtLeaf{}}} }
            }
            impl RtIface for Item { type Out = RtTarget }
            impl Carrier for Other { type Val = Item.Out }
            type ValOf[T Carrier] = T.Val

            impl Super for ValOf[Other] { type SOut = int }
            impl Super for RtTarget { type SOut = Ast }
            impl SubA for RtTarget { type X = int; fn Get(*self) int { return 42 } }
            impl SubB for RtTarget { type X = bool }

            fn UseSubA[T SubA](x *T) int { return x.Get() }
            fn UseX(v RtTarget.X) int { return v }
            macro Keep(x Ast) Ast { return x }
            fn Run() int { r := RtTarget{}; return Keep!(UseSubA[RtTarget](&r) + UseX(0)) }
            "#,
        ),
        // 3. Topology 2: 2-hop indirect CT `CtIface` (SuperMid[Ast] -> SubMid -> CtIface) + 1-hop victim `SubA`
        (
            "two_hop_indirect_ct_with_one_hop_ambig_victim",
            r#"
            package main
            type SuperMid interface { type Tag }
            type SubMid interface { SuperMid }
            type MidTarget struct {}
            impl SuperMid for MidTarget { type Tag = Ast }
            impl SubMid for MidTarget {}
            type NeedSubMid[T SubMid] struct { V T }

            type CtIface interface { type Out; fn Need(*self) NeedSubMid[MidTarget] }
            type RtIface interface { type Out }
            type Carrier interface { type Val }
            type Item struct {}
            type Other struct {}
            type CtTarget struct {}
            type RtTarget struct {}
            type Super interface { type SOut }
            type SubA interface { Super; type X; fn Get(*self) int }
            type SubB interface { type X }

            impl CtIface for Item {
                type Out = CtTarget
                fn Need(*self) NeedSubMid[MidTarget] { return NeedSubMid[MidTarget]{V: MidTarget{}} }
            }
            impl RtIface for Item { type Out = RtTarget }
            impl Carrier for Other { type Val = Item.Out }
            type ValOf[T Carrier] = T.Val

            impl Super for ValOf[Other] { type SOut = int }
            impl Super for RtTarget { type SOut = Ast }
            impl SubA for RtTarget { type X = int; fn Get(*self) int { return 42 } }
            impl SubB for RtTarget { type X = bool }

            fn UseSubA[T SubA](x *T) int { return x.Get() }
            fn UseX(v RtTarget.X) int { return v }
            macro Keep(x Ast) Ast { return x }
            fn Run() int { r := RtTarget{}; return Keep!(UseSubA[RtTarget](&r) + UseX(0)) }
            "#,
        ),
        // 4. Topology 3A: 2-stage cascade (`CtIface1 -> CtIface2 -> RtIface`) + ambiguous runtime victim `SubA`
        (
            "two_stage_cascade_with_ambig_victim",
            r#"
            package main
            type Producer interface { type Out }
            type Mark interface { type Tag }
            type CtLeaf struct {}
            type RtWrapper struct {}
            impl Producer for RtWrapper { type Out = CtLeaf }
            impl Mark for CtLeaf { type Tag = Ast }
            type NeedMark[T Mark] struct { V T }
            type Holder[T Producer] struct { W NeedMark[T.Out] }

            type CtIface1 interface { type Out; fn H1(*self) Holder[RtWrapper] }
            type CtIface2 interface { type Out; fn H2(*self) Holder[RtWrapper] }
            type RtIface interface { type Out }
            type Carrier interface { type Val }
            type Item struct {}
            type Other struct {}
            type CtTarget1 struct {}
            type CtTarget2 struct {}
            type RtTarget struct {}
            type Super interface { type SOut }
            type SubA interface { Super; type X; fn Get(*self) int }
            type SubB interface { type X }

            impl CtIface1 for Item {
                type Out = CtTarget1
                fn H1(*self) Holder[RtWrapper] { return Holder[RtWrapper]{W: NeedMark[CtLeaf]{V: CtLeaf{}}} }
            }
            impl CtIface2 for Item {
                type Out = CtTarget2
                fn H2(*self) Holder[RtWrapper] { return Holder[RtWrapper]{W: NeedMark[CtLeaf]{V: CtLeaf{}}} }
            }
            impl RtIface for Item { type Out = RtTarget }
            impl Carrier for Other { type Val = Item.Out }
            type ValOf[T Carrier] = T.Val

            impl Super for ValOf[Other] { type SOut = int }
            impl Super for RtTarget { type SOut = Ast }
            impl SubA for RtTarget { type X = int; fn Get(*self) int { return 42 } }
            impl SubB for RtTarget { type X = bool }

            fn UseSubA[T SubA](x *T) int { return x.Get() }
            fn UseX(v RtTarget.X) int { return v }
            macro Keep(x Ast) Ast { return x }
            fn Run() int { r := RtTarget{}; return Keep!(UseSubA[RtTarget](&r) + UseX(0)) }
            "#,
        ),
        // 5. Topology 4A: Self-poisoning victim `SubA` referencing `NeedInt[RtTarget.X]`
        (
            "self_poisoning_ambig_victim",
            r#"
            package main
            type Producer interface { type Out }
            type Mark interface { type Tag }
            type CtLeaf struct {}
            type RtWrapper struct {}
            impl Producer for RtWrapper { type Out = CtLeaf }
            impl Mark for CtLeaf { type Tag = Ast }
            type NeedMark[T Mark] struct { V T }
            type Holder[T Producer] struct { W NeedMark[T.Out] }

            type IsInt interface {}
            impl IsInt for int {}
            type NeedInt[T IsInt] struct { V T }

            type CtIface interface { type Out; fn H(*self) Holder[RtWrapper] }
            type RtIface interface { type Out }
            type Carrier interface { type Val }
            type Item struct {}
            type Other struct {}
            type CtTarget struct {}
            type RtTarget struct {}
            type Super interface { type SOut }
            type SubA interface { Super; type X; type Check; fn Get(*self) int }
            type SubB interface { type X }

            impl CtIface for Item {
                type Out = CtTarget
                fn H(*self) Holder[RtWrapper] { return Holder[RtWrapper]{W: NeedMark[CtLeaf]{V: CtLeaf{}}} }
            }
            impl RtIface for Item { type Out = RtTarget }
            impl Carrier for Other { type Val = Item.Out }
            type ValOf[T Carrier] = T.Val

            impl Super for ValOf[Other] { type SOut = int }
            impl Super for RtTarget { type SOut = Ast }
            impl SubA for RtTarget {
                type X = int
                type Check = NeedInt[RtTarget.X]
                fn Get(*self) int { return 42 }
            }
            impl SubB for RtTarget { type X = string }

            fn UseSubA[T SubA](x *T) int { return x.Get() }
            fn UseX(v RtTarget.X) int { return v }
            macro Keep(x Ast) Ast { return x }
            fn Run() int { r := RtTarget{}; return Keep!(UseSubA[RtTarget](&r) + UseX(0)) }
            "#,
        ),
        // 6. Topology 4B (Attack #2): Mutual cross-poisoning runtime victims `SubA1 <-> SubA2`
        (
            "mutual_cross_poisoning_victims",
            r#"
            package main
            type Producer interface { type Out }
            type Mark interface { type Tag }
            type CtLeaf struct {}
            type RtWrapper struct {}
            impl Producer for RtWrapper { type Out = CtLeaf }
            impl Mark for CtLeaf { type Tag = Ast }
            type NeedMark[T Mark] struct { V T }
            type Holder[T Producer] struct { W NeedMark[T.Out] }

            type IsInt interface {}
            impl IsInt for int {}
            type NeedInt[T IsInt] struct { V T }

            type CtIface interface { type Out; fn H(*self) Holder[RtWrapper] }
            type RtIface interface { type Out }
            type Carrier interface { type Val }
            type Item struct {}
            type Other struct {}
            type CtTarget struct {}
            type RtTarget struct {}
            type Super interface { type SOut }
            type SubA1 interface { Super; type X; type Check1; fn Get1(*self) int }
            type SubA2 interface { Super; type Y; type Check2; fn Get2(*self) int }
            type SubB1 interface { type X }
            type SubB2 interface { type Y }

            impl CtIface for Item {
                type Out = CtTarget
                fn H(*self) Holder[RtWrapper] { return Holder[RtWrapper]{W: NeedMark[CtLeaf]{V: CtLeaf{}}} }
            }
            impl RtIface for Item { type Out = RtTarget }
            impl Carrier for Other { type Val = Item.Out }
            type ValOf[T Carrier] = T.Val

            impl Super for ValOf[Other] { type SOut = int }
            impl Super for RtTarget { type SOut = Ast }
            impl SubA1 for RtTarget {
                type X = int
                type Check1 = NeedInt[RtTarget.Y]
                fn Get1(*self) int { return 20 }
            }
            impl SubA2 for RtTarget {
                type Y = int
                type Check2 = NeedInt[RtTarget.X]
                fn Get2(*self) int { return 22 }
            }
            impl SubB1 for RtTarget { type X = string }
            impl SubB2 for RtTarget { type Y = string }

            fn Use1[T SubA1](x *T) int { return x.Get1() }
            fn Use2[T SubA2](x *T) int { return x.Get2() }
            fn UseXY(x RtTarget.X, y RtTarget.Y) int { return x + y }
            macro Keep(x Ast) Ast { return x }
            fn Run() int {
                r := RtTarget{}
                return Keep!(Use1[RtTarget](&r) + Use2[RtTarget](&r) + UseXY(0, 0))
            }
            "#,
        ),
        // 7. Topology 5: Self-healing CT `impl CtIface for Item` MUST strip while `SubA` MUST survive!
        (
            "self_healing_ct_iface_with_victim",
            r#"
            package main
            type Mark interface { type Tag }
            type NeedMark[T Mark] struct { V T }
            type CtTarget struct {}
            type RtTarget struct {}
            impl Mark for CtTarget { type Tag = Ast }
            impl Mark for RtTarget { type Tag = int }

            type CtIface interface { type Out; type Out2 }
            type RtIface interface { type Out }
            type Carrier interface { type Val }
            type Item struct {}
            type Other struct {}
            type Super interface { type SOut }
            type SubA interface { Super; type X; fn Get(*self) int }
            type SubB interface { type X }

            impl CtIface for Item {
                type Out = CtTarget
                type Out2 = NeedMark[Item.Out]
            }
            impl RtIface for Item { type Out = RtTarget }
            impl Carrier for Other { type Val = Item.Out }
            type ValOf[T Carrier] = T.Val

            impl Super for ValOf[Other] { type SOut = int }
            impl Super for RtTarget { type SOut = Ast }
            impl SubA for RtTarget { type X = int; fn Get(*self) int { return 42 } }
            impl SubB for RtTarget { type X = bool }

            fn UseSubA[T SubA](x *T) int { return x.Get() }
            fn UseX(v RtTarget.X) int { return v }
            macro Keep(x Ast) Ast { return x }
            fn Run() int { r := RtTarget{}; return Keep!(UseSubA[RtTarget](&r) + UseX(0)) }
            "#,
        ),
    ];

    for &(label, src) in cases {
        assert_eq!(run_jit_i64(label, src), 42, "topology `{label}` failed");
    }
}

#[test]
fn regression_m4a_iter9_a3_growing_reentry_limits() {
    // 1. 10-step finite growing owner chain (`Grow[St10]`) -> strips CtUse cleanly -> JIT 42.
    let mut owner_chain = String::from(
        r#"
        package main
        type Producer interface { type Out }
        type Mark interface { type Tag }
        type CtLeaf struct {}
        type RtWrapper struct {}
        impl Producer for RtWrapper { type Out = CtLeaf }
        impl Mark for CtLeaf { type Tag = Ast }
        type NeedMark[T Mark] struct { V T }
        type Holder[T Producer] struct { W NeedMark[T.Out] }

        type Box[T] struct { V T }
        type Step interface { type Next; type Payload }
        type St0 struct {}
        impl Step for St0 { type Next = St0; type Payload = Holder[RtWrapper] }
        impl[T Step] Step for Box[T] { type Next = Box[T.Next]; type Payload = T.Payload }
        "#,
    );
    for i in 1..=10 {
        owner_chain.push_str(&format!(
            "type St{i} struct {{}}\nimpl Step for St{i} {{ type Next = Box[St{}]; type Payload = int }}\n",
            i - 1
        ));
    }
    owner_chain.push_str(
        r#"
        type Grow[T Step] struct { Next *Grow[T.Next]; P T.Payload }
        fn CtUse(x *Grow[St10]) int { _ = x; return 0 }
        macro Keep(x Ast) Ast { return x }
        fn Run() int { return Keep!(42) }
        "#,
    );
    assert_eq!(
        run_jit_i64("finite_growing_10_step_owner_chain", &owner_chain),
        42
    );

    // 2. 10-step finite growing impl chain (`NeedCheck[St10]`) -> strips CtUse cleanly -> JIT 42.
    let mut impl_chain = String::from(
        r#"
        package main
        type Producer interface { type Out }
        type Mark interface { type Tag }
        type CtLeaf struct {}
        type RtWrapper struct {}
        impl Producer for RtWrapper { type Out = CtLeaf }
        impl Mark for CtLeaf { type Tag = Ast }
        type NeedMark[T Mark] struct { V T }
        type Holder[T Producer] struct { W NeedMark[T.Out] }

        type Box[T] struct { V T }
        type Step interface { type Next; type Payload }
        type St0 struct {}
        impl Step for St0 { type Next = St0; type Payload = Holder[RtWrapper] }
        impl[T Step] Step for Box[T] { type Next = Box[T.Next]; type Payload = T.Payload }
        "#,
    );
    for i in 1..=10 {
        impl_chain.push_str(&format!(
            "type St{i} struct {{}}\nimpl Step for St{i} {{ type Next = Box[St{}]; type Payload = int }}\n",
            i - 1
        ));
    }
    impl_chain.push_str(
        r#"
        type Check interface { type Checked }
        type NeedCheck[T Check] struct { V T }
        impl[T Step] Check for T { type Checked = (NeedCheck[T.Next], T.Payload) }
        fn CtUse(x NeedCheck[St10]) int { _ = x; return 0 }
        macro Keep(x Ast) Ast { return x }
        fn Run() int { return Keep!(42) }
        "#,
    );
    assert_eq!(
        run_jit_i64("finite_growing_10_step_impl_chain", &impl_chain),
        42
    );

    // 3. Branching polymorphic recursion across bound-free AND bound/assoc-carrying
    //    `BinPoly`, `Poly1->Poly2->Poly3`, 6-level 2-way `Poly1..Poly6`, and branching
    //    `impl RecIface` MUST keep pure header validation strictly `< 100 ms` (zero Cranelift
    //    noise), full `check_source` `< 1000 ms` (CI-stable under parallel load), and JIT `42`!
    let poly_cases: &[(&str, &str)] = &[
        (
            "branching_binpoly",
            r#"
            package main
            type Box[T] struct { V T }
            type Wrap[T] struct { V T }
            type BinPoly[T] struct { A *BinPoly[Box[T]]; B *BinPoly[Wrap[T]] }
            type Ct struct { X Ast }
            fn UseAll(a *BinPoly[int]) int { _ = a; return 42 }
            macro Keep(x Ast) Ast { return x }
            fn Run() int { return Keep!(42) }
            "#,
        ),
        (
            "branching_nested_poly123",
            r#"
            package main
            type Box[T] struct { V T }
            type Wrap[T] struct { V T }
            type Poly3[T] struct { A *Poly3[Box[T]]; B *Poly3[Wrap[T]] }
            type Poly2[T] struct { A *Poly2[Box[T]]; B *Poly3[T] }
            type Poly1[T] struct { A *Poly1[Box[T]]; B *Poly2[T] }
            type Ct struct { X Ast }
            fn UseAll(b *Poly1[int]) int { _ = b; return 42 }
            macro Keep(x Ast) Ast { return x }
            fn Run() int { return Keep!(42) }
            "#,
        ),
        (
            "branching_nested_poly123_bound_carrying",
            r#"
            package main
            type Box[T] struct { V T }
            type Wrap[T] struct { V T }
            type Mark interface { type Tag }
            impl[T] Mark for T { type Tag = int }
            type Poly3[T Mark] struct { A *Poly3[Box[T]]; B *Poly3[Wrap[T]]; G T.Tag }
            type Poly2[T Mark] struct { A *Poly2[Box[T]]; B *Poly3[T] }
            type Poly1[T Mark] struct { A *Poly1[Box[T]]; B *Poly2[T] }
            type Ct struct { X Ast }
            fn UseAll(b *Poly1[int]) int { _ = b; return 42 }
            macro Keep(x Ast) Ast { return x }
            fn Run() int { return Keep!(42) }
            "#,
        ),
        (
            "branching_nested_poly1_to_poly6_2way_bound_free",
            r#"
            package main
            type Box[T] struct { V T }
            type Wrap[T] struct { V T }
            type Poly6[T] struct { A *Poly6[Box[T]]; B *Poly6[Wrap[T]] }
            type Poly5[T] struct { A *Poly5[Box[T]]; B *Poly6[T]; C *Poly6[Wrap[T]] }
            type Poly4[T] struct { A *Poly4[Box[T]]; B *Poly5[T]; C *Poly5[Wrap[T]] }
            type Poly3[T] struct { A *Poly3[Box[T]]; B *Poly4[T]; C *Poly4[Wrap[T]] }
            type Poly2[T] struct { A *Poly2[Box[T]]; B *Poly3[T]; C *Poly3[Wrap[T]] }
            type Poly1[T] struct { A *Poly1[Box[T]]; B *Poly2[T]; C *Poly2[Wrap[T]] }
            type Ct struct { X Ast }
            fn UseAll(b *Poly1[int]) int { _ = b; return 42 }
            macro Keep(x Ast) Ast { return x }
            fn Run() int { return Keep!(42) }
            "#,
        ),
        (
            "branching_nested_poly1_to_poly6_2way_bound_carrying",
            r#"
            package main
            type Box[T] struct { V T }
            type Wrap[T] struct { V T }
            type Mark interface {}
            impl[T] Mark for T {}
            type Poly6[T Mark] struct { A *Poly6[Box[T]]; B *Poly6[Wrap[T]] }
            type Poly5[T Mark] struct { A *Poly5[Box[T]]; B *Poly6[T]; C *Poly6[Wrap[T]] }
            type Poly4[T Mark] struct { A *Poly4[Box[T]]; B *Poly5[T]; C *Poly5[Wrap[T]] }
            type Poly3[T Mark] struct { A *Poly3[Box[T]]; B *Poly4[T]; C *Poly4[Wrap[T]] }
            type Poly2[T Mark] struct { A *Poly2[Box[T]]; B *Poly3[T]; C *Poly3[Wrap[T]] }
            type Poly1[T Mark] struct { A *Poly1[Box[T]]; B *Poly2[T]; C *Poly2[Wrap[T]] }
            type Ct struct { X Ast }
            fn UseAll(b *Poly1[int]) int { _ = b; return 42 }
            macro Keep(x Ast) Ast { return x }
            fn Run() int { return Keep!(42) }
            "#,
        ),
        (
            "branching_impl_reciface",
            r#"
            package main
            type Box[T] struct { V T }
            type Wrap[T] struct { V T }
            type RecIface interface { type Next }
            type NeedRec[T RecIface] struct { V T }
            impl[T] RecIface for T { type Next = (*NeedRec[Box[T]], *NeedRec[Wrap[T]]) }
            type Ct struct { X Ast }
            fn UseAll(c *NeedRec[int]) int { _ = c; return 42 }
            macro Keep(x Ast) Ast { return x }
            fn Run() int { return Keep!(42) }
            "#,
        ),
        (
            "branching_nested_poly1_to_poly6_2way_assoc_blanket",
            r#"
            package main
            type Box[T] struct { V T }
            type Wrap[T] struct { V T }
            type Mark interface { type Tag }
            impl[T] Mark for T { type Tag = int }
            type Poly6[T Mark] struct { A *Poly6[Box[T]]; B *Poly6[Wrap[T]]; G T.Tag }
            type Poly5[T Mark] struct { A *Poly5[Box[T]]; B *Poly6[T]; C *Poly6[Wrap[T]]; G T.Tag }
            type Poly4[T Mark] struct { A *Poly4[Box[T]]; B *Poly5[T]; C *Poly5[Wrap[T]]; G T.Tag }
            type Poly3[T Mark] struct { A *Poly3[Box[T]]; B *Poly4[T]; C *Poly4[Wrap[T]]; G T.Tag }
            type Poly2[T Mark] struct { A *Poly2[Box[T]]; B *Poly3[T]; C *Poly3[Wrap[T]]; G T.Tag }
            type Poly1[T Mark] struct { A *Poly1[Box[T]]; B *Poly2[T]; C *Poly2[Wrap[T]]; G T.Tag }
            type Ct struct { X Ast }
            fn UseAll(b *Poly1[int]) int { _ = b; return 42 }
            macro Keep(x Ast) Ast { return x }
            fn Run() int { return Keep!(42) }
            "#,
        ),
        (
            "branching_nested_poly1_to_poly6_2way_assoc_non_blanket",
            r#"
            package main
            type Box[T] struct { V T }
            type Wrap[T] struct { V T }
            type Mark interface { type Tag }
            impl Mark for int { type Tag = int }
            impl[T] Mark for Box[T] { type Tag = int }
            impl[T] Mark for Wrap[T] { type Tag = int }
            type Poly6[T Mark] struct { A *Poly6[Box[T]]; B *Poly6[Wrap[T]]; G T.Tag }
            type Poly5[T Mark] struct { A *Poly5[Box[T]]; B *Poly6[T]; C *Poly6[Wrap[T]]; G T.Tag }
            type Poly4[T Mark] struct { A *Poly4[Box[T]]; B *Poly5[T]; C *Poly5[Wrap[T]]; G T.Tag }
            type Poly3[T Mark] struct { A *Poly3[Box[T]]; B *Poly4[T]; C *Poly4[Wrap[T]]; G T.Tag }
            type Poly2[T Mark] struct { A *Poly2[Box[T]]; B *Poly3[T]; C *Poly3[Wrap[T]]; G T.Tag }
            type Poly1[T Mark] struct { A *Poly1[Box[T]]; B *Poly2[T]; C *Poly2[Wrap[T]]; G T.Tag }
            type Ct struct { X Ast }
            fn UseAll(b *Poly1[int]) int { _ = b; return 42 }
            macro Keep(x Ast) Ast { return x }
            fn Run() int { return Keep!(42) }
            "#,
        ),
    ];
    for &(label, src) in poly_cases {
        assert_headers_fast_and_jit_42(label, src, 100, 1000);
    }

    // 100-step finite growing owner chain (`100 <= MAX_REL_DEPTH_GROWTH = 128`) ending in CT
    // `Holder[RtWrapper]` MUST reach step 100, strip `CtUse`, and execute cleanly -> JIT 42.
    let mut chain_100 = String::from(
        r#"
        package main
        type Producer interface { type Out }
        type Mark interface { type Tag }
        type CtLeaf struct {}
        type RtWrapper struct {}
        impl Producer for RtWrapper { type Out = CtLeaf }
        impl Mark for CtLeaf { type Tag = Ast }
        type NeedMark[T Mark] struct { V T }
        type Holder[T Producer] struct { W NeedMark[T.Out] }
        type Box[T] struct { V T }
        type Step interface { type Next; type Payload }
        type St0 struct {}
        impl Step for St0 { type Next = St0; type Payload = Holder[RtWrapper] }
        impl[T Step] Step for Box[T] { type Next = Box[T.Next]; type Payload = T.Payload }
        "#,
    );
    for i in 1..=100 {
        chain_100.push_str(&format!(
            "type St{i} struct {{}}\nimpl Step for St{i} {{ type Next = Box[St{}]; type Payload = int }}\n",
            i - 1
        ));
    }
    chain_100.push_str(
        r#"
        type Grow[T Step] struct { Next *Grow[T.Next]; P T.Payload }
        fn CtUse(g *Grow[St100]) int { _ = g; return 0 }
        macro Keep(x Ast) Ast { return x }
        fn Run() int { return Keep!(42) }
        "#,
    );
    assert_eq!(
        run_jit_i64("finite_growing_100_step_owner_chain", &chain_100),
        42
    );
}

fn assert_headers_fast_and_jit_42(label: &str, src: &str, max_header_ms: u128, max_check_ms: u128) {
    let mut interner = mink_span::Interner::new();
    let mut diags = mink_diagnostics::DiagnosticBag::new();
    let ast = mink_parser::parse_file(mink_span::FileId(0), src, &mut interner, &mut diags);
    assert!(
        !diags.has_errors(),
        "case `{label}` failed parse_file: {:?}",
        diags
    );
    let macros_only: std::collections::HashSet<mink_ast::DeclId> = ast
        .top_level
        .iter()
        .copied()
        .filter(|&d| matches!(ast.decl_kind(d), mink_ast::DeclKind::Macro { .. }))
        .collect();
    let t_hdr = std::time::Instant::now();
    let headers =
        mink_sema::check_package_headers_for_stripping(&ast, &macros_only, None, &mut interner);
    let hdr_elapsed = t_hdr.elapsed();
    assert!(
        headers.error_decls.is_empty(),
        "case `{label}` had unexpected orig header errors: {:?}",
        headers.error_decls
    );
    assert!(
        hdr_elapsed.as_millis() < max_header_ms,
        "`{label}` check_package_headers_for_stripping took {hdr_elapsed:?} (expected < {max_header_ms} ms)"
    );

    let t_chk = std::time::Instant::now();
    let mut out = mink_driver::check_source(&format!("{label}.mink"), src);
    let chk_elapsed = t_chk.elapsed();
    assert!(
        !out.diagnostics.has_errors(),
        "case `{label}` failed check_source:\n{}",
        out.render_diagnostics_plain()
    );
    assert!(
        chk_elapsed.as_millis() < max_check_ms,
        "`{label}` check_source took {chk_elapsed:?} (expected < {max_check_ms} ms)"
    );
    let prog = out
        .compile_jit()
        .unwrap_or_else(|| panic!("case `{label}` failed compile_jit"));
    assert_eq!(prog.call_i64("Run"), 42, "case `{label}` wrong JIT result");
}

#[test]
fn regression_m4a_iter9_a3_deep_500_level_2mib_stack() {
    // 500-level `*S_k[T]` chain ending in a CT `Holder[RtWrapper]` on a 2 MiB thread stack:
    // `headers.rs` MUST traverse all 500 levels iteratively without stack overflow and strip
    // `CtUse` cleanly -> JIT 42.
    let mut deep_chain = String::from(
        r#"
        package main
        type Producer interface { type Out }
        type Mark interface { type Tag }
        type CtLeaf struct {}
        type RtWrapper struct {}
        impl Producer for RtWrapper { type Out = CtLeaf }
        impl Mark for CtLeaf { type Tag = Ast }
        type NeedMark[T Mark] struct { V T }
        type Holder[T Producer] struct { W NeedMark[T.Out] }
        type S0[T] struct { V T; H Holder[RtWrapper] }
        "#,
    );
    for k in 1..=500 {
        deep_chain.push_str(&format!("type S{k}[T] struct {{ Next *S{}[T] }}\n", k - 1));
    }
    deep_chain.push_str(
        r#"
        fn CtUse(x *S500[int]) int { _ = x; return 0 }
        macro Keep(x Ast) Ast { return x }
        fn Run() int { return Keep!(42) }
        "#,
    );
    let handle = std::thread::Builder::new()
        .name("m4a-iter9-deep-500-2mib".into())
        .stack_size(2 * 1024 * 1024)
        .spawn(move || run_jit_i64("deep_500_level_chain_2mib_stack", &deep_chain))
        .expect("spawn 2 MiB stack thread");
    let res = handle.join().expect("deep 500-level thread panicked");
    assert_eq!(res, 42);
}

#[test]
fn regression_m4a_iter9_a3_value_cycle_assoc_wrappers() {
    // All cyclic generic assoc value-wrapper cases MUST preserve E0403 in macro files!
    let cyclic_cases: &[(&str, &str)] = &[
        (
            "cyclic_struct_assoc_box",
            r#"
            package main
            type Id interface { type Out }
            impl[T] Id for T { type Out = T }
            type Box[T Id] struct { Val T.Out }
            type Bad struct { Inner Box[Bad]; X Ast }
            macro Keep(x Ast) Ast { return x }
            fn Run() int { return Keep!(42) }
            "#,
        ),
        (
            "cyclic_enum_assoc_wrape",
            r#"
            package main
            type Id interface { type Out }
            impl[T] Id for T { type Out = T }
            type WrapE[T Id] enum { V(T.Out) }
            type Bad struct { Inner WrapE[Bad]; X Ast }
            macro Keep(x Ast) Ast { return x }
            fn Run() int { return Keep!(42) }
            "#,
        ),
        (
            "cyclic_newtype_assoc_wrapnt",
            r#"
            package main
            type Id interface { type Out }
            impl[T] Id for T { type Out = T }
            type WrapNt[T Id] T.Out
            type Bad struct { Inner WrapNt[Bad]; X Ast }
            macro Keep(x Ast) Ast { return x }
            fn Run() int { return Keep!(42) }
            "#,
        ),
        (
            "cyclic_concrete_target_assoc_box_h",
            r#"
            package main
            type Helper interface { type Out }
            type H struct {}
            type Box[T Helper] struct { Val T.Out }
            type Bad struct { Inner Box[H]; X Ast }
            impl Helper for H { type Out = Bad }
            macro Keep(x Ast) Ast { return x }
            fn Run() int { return Keep!(42) }
            "#,
        ),
        (
            "cyclic_two_level_outer_box",
            r#"
            package main
            type Id interface { type Out }
            impl[T] Id for T { type Out = T }
            type Box[T Id] struct { Val T.Out }
            type Outer[T Id] struct { Inner Box[T] }
            type Bad struct { O Outer[Bad]; X Ast }
            macro Keep(x Ast) Ast { return x }
            fn Run() int { return Keep!(42) }
            "#,
        ),
        (
            "cyclic_two_level_simplebox_tout",
            r#"
            package main
            type Id interface { type Out }
            impl[T] Id for T { type Out = T }
            type SimpleBox[U] struct { Val U }
            type Outer[T Id] struct { Inner SimpleBox[T.Out] }
            type Bad struct { O Outer[Bad]; X Ast }
            macro Keep(x Ast) Ast { return x }
            fn Run() int { return Keep!(42) }
            "#,
        ),
        (
            "cyclic_generic_bad_t",
            r#"
            package main
            type Id interface { type Out }
            impl[T] Id for T { type Out = T }
            type Box[T Id] struct { Val T.Out }
            type Bad[T] struct { Inner Box[Bad[T]]; X Ast }
            fn Use(b Bad[int]) int { _ = b; return 42 }
            macro Keep(x Ast) Ast { return x }
            fn Run() int { return Keep!(42) }
            "#,
        ),
        (
            "cyclic_instantiated_box_int",
            r#"
            package main
            type Id interface { type Out }
            type Box[T Id] struct { Val T.Out }
            impl Id for int { type Out = Box[int] }
            type Bad struct { B Box[int]; X Ast }
            macro Keep(x Ast) Ast { return x }
            fn Run() int { return Keep!(42) }
            "#,
        ),
        (
            "cyclic_growing_value_wrapper",
            r#"
            package main
            type Grow interface { type Out }
            type Wrap[T] struct { V T }
            type Box[T Grow] struct { Val T.Out }
            impl[T] Grow for T { type Out = Box[Wrap[T]] }
            type Bad struct { B Box[int]; X Ast }
            macro Keep(x Ast) Ast { return x }
            fn Run() int { return Keep!(42) }
            "#,
        ),
    ];

    for &(label, src) in cyclic_cases {
        let (codes, rendered) = diag_codes(label, src);
        let ok = if label == "cyclic_generic_bad_t" || label == "cyclic_growing_value_wrapper" {
            codes.iter().any(|c| c == "E0403" || c == "E0257")
        } else {
            codes.iter().any(|c| c == "E0403")
        };
        assert!(
            ok,
            "cyclic assoc wrapper `{label}` must emit cycle diagnostic, got {codes:?}:\n{rendered}"
        );
    }

    // All non-cyclic controls MUST strip cleanly and run JIT to 42!
    let ok_cases: &[(&str, &str)] = &[
        (
            "non_cyclic_ptrbox_oknode",
            r#"
            package main
            type PtrId interface { type Out }
            impl[T] PtrId for T { type Out = *T }
            type PtrBox[T PtrId] struct { Val T.Out }
            type OkNode struct { Inner PtrBox[OkNode]; X Ast }
            macro Keep(x Ast) Ast { return x }
            fn Run() int { return Keep!(42) }
            "#,
        ),
        (
            "non_cyclic_generic_wrapper",
            r#"
            package main
            type Id interface { type Out }
            impl[T] Id for T { type Out = T }
            type Box[T Id] struct { Val T.Out }
            type Wrapper[T Id] struct { Inner Box[T]; X Ast }
            macro Keep(x Ast) Ast { return x }
            fn Run() int { return Keep!(42) }
            "#,
        ),
        (
            "non_cyclic_pair_int",
            r#"
            package main
            type Id interface { type Out }
            impl[T] Id for T { type Out = T }
            type Pair[T Id] struct { A T.Out; B T.Out }
            type Ok struct { P Pair[int]; X Ast }
            macro Keep(x Ast) Ast { return x }
            fn Run() int { return Keep!(42) }
            "#,
        ),
    ];

    for &(label, src) in ok_cases {
        assert_eq!(run_jit_i64(label, src), 42, "control `{label}` failed");
    }
}

#[test]
fn regression_m4a_iter9_parser_disambiguation_e2e_jit_and_exact_e0272() {
    // 1. Plain non-macro TypeConv & shadowed-builtin JIT controls.
    let plain_triple_paren_int = r#"
        package main
        type Pair (int, int)
        fn Run() int {
            p := Pair((1, 2))
            x := (((int), (int)))(p)
            return x.0 + x.1
        }
    "#;
    assert_eq!(
        run_jit_i64("plain_triple_paren_int", plain_triple_paren_int),
        3
    );

    let plain_dbl_paren_box = r#"
        package main
        type Box[T] struct { V T }
        type Pair (Box[int], Box[int])
        fn Run() int {
            p := Pair((Box[int]{V: 1}, Box[int]{V: 2}))
            x := ((Box[int], Box[int]))(p)
            return x.0.V + x.1.V
        }
    "#;
    assert_eq!(run_jit_i64("plain_dbl_paren_box", plain_dbl_paren_box), 3);

    let plain_dbl_paren_ab = r#"
        package main
        type A struct { V int }
        type B struct { V int }
        type Pair (A, B)
        fn Run() int {
            p := Pair((A{V: 1}, B{V: 2}))
            x := ((A, B))(p)
            return x.0.V + x.1.V
        }
    "#;
    assert_eq!(run_jit_i64("plain_dbl_paren_ab", plain_dbl_paren_ab), 3);

    let plain_shadowed_int = r#"
        package main
        fn Add1(x int) int { return x + 1 }
        fn Run() int {
            int := 0
            fs := []fn(int) int{Add1}
            return fs[(int)](41)
        }
    "#;
    assert_eq!(run_jit_i64("plain_shadowed_int", plain_shadowed_int), 42);

    // 2. Spliced valid controls: struct-lit multi-line / closure / channel-recv after `for <body>;`
    //    AND `((int)(41), <e1>)` / `(Box[int]{V: 1}, <e0>)`.
    let spliced_valid_controls = r#"
        package main
        type Point struct { X int; Y int }
        type PointOpt struct { X Option[int]; Y int }
        type FnHolder struct { F fn() }
        type Box[T] struct { V T }
        macro Emit() Ast {
            loop_b := ast_parse_stmt("{ break }")
            noop_b := ast_parse_stmt("{ _ = 1 }")
            e0 := ast_parse_expr("0")
            e1 := ast_parse_expr("1")
            res_id := ast_splice(ast_call_ident("res"))
            return ast_parse_stmt(
                "ch := make(chan int, 1); ch <- 30; " +
                "for " + ast_splice(loop_b) + "; false; p1 := Point{\n X: 5,\n Y: 5\n}; " +
                "for " + ast_splice(loop_b) + "; false; p2 := PointOpt{X: <-ch, Y: 0}; " +
                "v2 := 0; match p2.X { Some(v) => { v2 = v }, None => {} }; " +
                "for " + ast_splice(loop_b) + "; false; _ = FnHolder{F: fn() " + ast_splice(noop_b) + "}; " +
                "t1 := ((int)(1), " + ast_splice(e1) + "); " +
                "t2 := (Box[int]{V: 0}, " + ast_splice(e0) + "); " +
                res_id + " = p1.X + p1.Y + v2 + t1.0 + t1.1 + t2.0.V + t2.1")
        }
        fn Run() int {
            res := 0
            Emit!()
            return res
        }
    "#;
    assert_eq!(
        run_jit_i64("spliced_valid_controls", spliced_valid_controls),
        42
    );

    // 3. E2E negative reproducers (BUG-1, BUG-2, BUG-3): exact E0272-only & 0 placeholder leaks.
    let neg_cases: &[(&str, &str)] = &[
        (
            "e2e_iter9_b1_id_box_int_e0",
            r#"
            package main
            type Box[T] struct { V T }
            fn Id[T](x int) int { return x }
            macro Bad() Ast {
                e := ast_parse_expr("0")
                return ast_parse_expr("Id[(Box[int], " + ast_splice(e) + ")](1)")
            }
            fn Run() int { return Bad!() }
            "#,
        ),
        (
            "e2e_iter9_b1_method_box_int_e0",
            r#"
            package main
            type Box[T] struct { V T }
            type S struct {}
            impl S { fn Map[T](self, x int) int { return x } }
            macro Bad() Ast {
                e := ast_parse_expr("0")
                s := ast_splice(ast_call_ident("s"))
                return ast_parse_expr(s + ".Map[(Box[int], " + ast_splice(e) + ")](1)")
            }
            fn Run() int { s := S{}; return Bad!() }
            "#,
        ),
        (
            "e2e_iter9_b1_id_paren_int_e0",
            r#"
            package main
            fn Id[T](x int) int { return x }
            macro Bad() Ast {
                e := ast_parse_expr("0")
                return ast_parse_expr("Id[((int), " + ast_splice(e) + ")](1)")
            }
            fn Run() int { return Bad!() }
            "#,
        ),
        (
            "e2e_iter9_b1_conv_paren_int_e0",
            r#"
            package main
            macro Bad() Ast {
                e := ast_parse_expr("0")
                return ast_parse_expr("((int), " + ast_splice(e) + ")(x)")
            }
            fn Run() int { x := (1, 2); _ = Bad!(); return 0 }
            "#,
        ),
        (
            "e2e_iter9_b2_chained_label_for",
            r#"
            package main
            macro Bad() Ast {
                s := ast_parse_stmt("x := 42")
                x := ast_splice(ast_call_ident("x"))
                return ast_parse_stmt("for " + ast_splice(s) + "; false; _ = " + x + " { l1: l2: for { break } }")
            }
            fn Run() int { x := 0; Bad!(); return x }
            "#,
        ),
        (
            "e2e_iter9_b2_labeled_short_decl",
            r#"
            package main
            macro Bad() Ast {
                s := ast_parse_stmt("x := 42")
                x := ast_splice(ast_call_ident("x"))
                return ast_parse_stmt("for " + ast_splice(s) + "; false; _ = " + x + " { lbl: y := 1 }")
            }
            fn Run() int { x := 0; Bad!(); return x }
            "#,
        ),
        (
            "e2e_iter9_b2_labeled_multi_decl",
            r#"
            package main
            macro Bad() Ast {
                s := ast_parse_stmt("x := 42")
                x := ast_splice(ast_call_ident("x"))
                return ast_parse_stmt("for " + ast_splice(s) + "; false; _ = " + x + " { lbl: a, b := 1, 2 }")
            }
            fn Run() int { x := 0; Bad!(); return x }
            "#,
        ),
        (
            "e2e_iter9_b2_labeled_chan_send",
            r#"
            package main
            macro Bad() Ast {
                s := ast_parse_stmt("x := 42")
                x := ast_splice(ast_call_ident("x"))
                return ast_parse_stmt("for " + ast_splice(s) + "; false; _ = " + x + " { lbl: ch <- 1 }")
            }
            fn Run() int { x := 0; Bad!(); return x }
            "#,
        ),
        (
            "e2e_iter9_b3_stmt_macro_struct",
            r#"
            package main
            macro Bad() Ast {
                s := ast_parse_stmt("x := 42")
                return ast_parse_stmt("y := " + ast_splice(s) + "!(){X: 1}")
            }
            fn Run() int { Bad!(); return 0 }
            "#,
        ),
        (
            "e2e_iter9_b3_expr_macro_struct",
            r#"
            package main
            macro Bad() Ast {
                e := ast_parse_expr("0")
                return ast_parse_stmt("y := " + ast_splice(e) + "!(){X: 1}")
            }
            fn Run() int { Bad!(); return 0 }
            "#,
        ),
        (
            "e2e_iter9_b3_stmt_struct_macro",
            r#"
            package main
            macro Bad() Ast {
                s := ast_parse_stmt("x := 42")
                return ast_parse_stmt("y := " + ast_splice(s) + "{X: 1}!()")
            }
            fn Run() int { Bad!(); return 0 }
            "#,
        ),
    ];

    for &(label, src) in neg_cases {
        let res = mink_driver::check_source(&format!("{label}.mink"), src);
        let codes: Vec<_> = res
            .diagnostics
            .iter()
            .filter_map(|d| d.code.as_deref())
            .collect();
        assert!(
            !codes.is_empty() && codes.iter().all(|&c| c == "E0272"),
            "case `{label}` expected only E0272, got codes={codes:?}:\n{}",
            res.render_diagnostics_plain()
        );
        assert!(
            res.diagnostics.iter().all(|d| {
                !d.message.contains("__mink_ast_splice_")
                    && d.labels
                        .iter()
                        .all(|lbl| !lbl.message.contains("__mink_ast_splice_"))
                    && d.help
                        .as_deref()
                        .is_none_or(|h| !h.contains("__mink_ast_splice_"))
            }),
            "case `{label}` leaked placeholder:\n{}",
            res.render_diagnostics_plain()
        );
    }
}

#[test]
fn regression_m4a_iter10_subst_dag_cyclic_dag_and_body_owner_soundness() {
    let build_3way_dag = |levels: usize| {
        let mut s = String::from("type D0[T] = T\n");
        for k in 1..=levels {
            s.push_str(&format!(
                "type D{k}[T] = (D{p}[T], D{p}[T], D{p}[T])\n",
                p = k - 1
            ));
        }
        s
    };
    let build_2way_dag = |levels: usize| {
        let mut s = String::from("type D0[T] = (T, T)\n");
        for k in 1..=levels {
            s.push_str(&format!("type D{k}[T] = (D{p}[T], D{p}[T])\n", p = k - 1));
        }
        s
    };

    let d16_3way = build_3way_dag(16);
    let d22_2way = build_2way_dag(22);

    // 1. REV1-ITER9-F1 + ITER9-CHAL2-DEFECT-5: 16-level 3-way (43M paths) generic alias DAG
    //    across ALL 4 `subst_ty_no_assoc` call sites (NominalBody, ImplAssocs, NominalProofs,
    //    ImplProofs) + bound-free NominalBody fast path.
    let dag_cases: Vec<(&str, String)> = vec![
        (
            "d16_3way_43m_nominal_body_bound_free",
            format!(
                r#"
                package main
                {d16_3way}
                type Wrap[T] struct {{ F *D16[T] }}
                type Ct struct {{ X Ast }}
                fn Use(w *Wrap[int]) int {{ _ = w; return 0 }}
                macro Keep(x Ast) Ast {{ return x }}
                fn Run() int {{ return Keep!(42) }}
                "#
            ),
        ),
        (
            "d16_3way_43m_nominal_body_bound_carrying",
            format!(
                r#"
                package main
                {d16_3way}
                type Mark interface {{ type Tag }}
                type CtLeaf struct {{}}
                impl Mark for CtLeaf {{ type Tag = Ast }}
                type NeedMark[T Mark] struct {{ V T }}
                type Holder[T Mark] struct {{ X *D16[T]; M NeedMark[T] }}
                fn CtUse(h *Holder[CtLeaf]) int {{ _ = h; return 0 }}
                macro Keep(x Ast) Ast {{ return x }}
                fn Run() int {{ return Keep!(42) }}
                "#
            ),
        ),
        (
            "d16_3way_43m_impl_assocs",
            format!(
                r#"
                package main
                {d16_3way}
                type Prod interface {{ type Out }}
                impl[T] Prod for T {{ type Out = *D16[T] }}
                type NeedProd[T Prod] struct {{ V T }}
                type Ct struct {{ X Ast }}
                fn Use(x NeedProd[int]) int {{ _ = x; return 0 }}
                macro Keep(x Ast) Ast {{ return x }}
                fn Run() int {{ return Keep!(42) }}
                "#
            ),
        ),
        (
            "d16_3way_43m_nominal_proofs",
            format!(
                r#"
                package main
                {d16_3way}
                type Tag interface {{}}
                impl[T] Tag for T {{}}
                type ReqTag[U Tag] = int
                type ProofHolder[T] struct {{ X ReqTag[*D16[T]] }}
                type Ct struct {{ X Ast }}
                fn Use(p *ProofHolder[int]) int {{ _ = p; return 0 }}
                macro Keep(x Ast) Ast {{ return x }}
                fn Run() int {{ return Keep!(42) }}
                "#
            ),
        ),
        (
            "d16_3way_43m_impl_proofs",
            format!(
                r#"
                package main
                {d16_3way}
                type Tag interface {{}}
                impl[T] Tag for T {{}}
                type ReqTag[U Tag] = int
                type ProofIface interface {{ type Out }}
                impl[T] ProofIface for T {{ type Out = ReqTag[*D16[T]] }}
                type NeedProof[T ProofIface] struct {{ V T }}
                type Ct struct {{ X Ast }}
                fn Use(p NeedProof[int]) int {{ _ = p; return 0 }}
                macro Keep(x Ast) Ast {{ return x }}
                fn Run() int {{ return Keep!(42) }}
                "#
            ),
        ),
        // 2. REV2-ITER9-FINDING-2: 22-level 2-way (4.2M paths) generic alias DAG
        //    (both bound-free and bound-carrying).
        (
            "d22_2way_4m_bound_free",
            format!(
                r#"
                package main
                {d22_2way}
                type Big[T] struct {{ F *D22[T] }}
                type Ct struct {{ X Ast }}
                fn Use(b *Big[int]) int {{ _ = b; return 0 }}
                macro Keep(x Ast) Ast {{ return x }}
                fn Run() int {{ return Keep!(42) }}
                "#
            ),
        ),
        (
            "d22_2way_4m_bound_carrying",
            format!(
                r#"
                package main
                {d22_2way}
                type Mark interface {{}}
                impl[T] Mark for T {{}}
                type NeedMark[T Mark] struct {{ V T }}
                type BigBound[T Mark] struct {{ F *D22[T]; M NeedMark[T] }}
                type Ct struct {{ X Ast }}
                fn Use(b *BigBound[int]) int {{ _ = b; return 0 }}
                macro Keep(x Ast) Ast {{ return x }}
                fn Run() int {{ return Keep!(42) }}
                "#
            ),
        ),
    ];

    for (label, src) in &dag_cases {
        assert_headers_fast_and_jit_42(label, src, 100, 1000);
    }

    // 3. 500-level deep raw `*` chain substituted by `subst_ty_no_assoc` on a 2 MiB stack
    //    (proves strictly O(1) Rust stack space in BOTH `orig` and Step 5 of `headers.rs`,
    //    stripping `CtUse` cleanly -> JIT 42 with `< 100 ms` header pass and zero stack overflow).
    let mut deep_raw = String::from(
        r#"
        package main
        type Producer interface { type Out }
        type Mark interface { type Tag }
        type CtLeaf struct {}
        type RtWrapper struct {}
        impl Producer for RtWrapper { type Out = CtLeaf }
        impl Mark for CtLeaf { type Tag = Ast }
        type NeedMark[T Mark] struct { V T }
        type P0[T] = *T
        "#,
    );
    for k in 1..=500 {
        deep_raw.push_str(&format!("type P{k}[T] = *P{}[T]\n", k - 1));
    }
    deep_raw.push_str(
        r#"
        type DeepRaw[T Producer] struct { F P500[T]; W NeedMark[T.Out] }
        fn CtUse(d *DeepRaw[RtWrapper]) int { _ = d; return 0 }
        macro Keep(x Ast) Ast { return x }
        fn Run() int { return Keep!(42) }
        "#,
    );
    let handle = std::thread::Builder::new()
        .name("m4a-iter10-subst-500-deep-2mib".into())
        .stack_size(2 * 1024 * 1024)
        .spawn(move || {
            assert_headers_fast_and_jit_42("subst_500_deep_raw_ptr_2mib", &deep_raw, 100, 1000)
        })
        .expect("spawn 2 MiB stack thread");
    handle.join().expect("500-deep subst thread panicked");

    // 4. 26-level cyclic binary DAG `G0..G26` w/ `Back *G26[T]` + `*Poly[T]` in a macro file
    //    (proves cycle-scoped `local_done_tys` prevents 2^26 blowup in `headers.rs`).
    let mut g_defs = String::from("type G0[T HasOut] struct { Back *G26[T]; P *Poly[T] }\n");
    for k in 1..=26 {
        g_defs.push_str(&format!(
            "type G{k}[T HasOut] struct {{ L *G{p}[T]; R *G{p}[T] }}\n",
            p = k - 1
        ));
    }
    let cyclic_g26 = format!(
        r#"
        package main
        type HasOut interface {{ type Out }}
        type Good struct {{}}
        impl HasOut for Good {{ type Out = int }}
        type Wrap[T] struct {{ P *T }}
        impl[T] HasOut for Wrap[T] {{ type Out = int }}
        type Poly[T HasOut] struct {{ Next *Poly[Wrap[T]]; V T.Out }}
        {g_defs}
        type Ct struct {{ X Ast }}
        fn Use(g *G26[Good]) int {{ _ = g; return 0 }}
        macro Keep(x Ast) Ast {{ return x }}
        fn Run() int {{ return Keep!(42) }}
        "#
    );
    assert_headers_fast_and_jit_42("cyclic_g26_binary_dag_plus_poly", &cyclic_g26, 100, 1000);

    // 5. Soundness controls for `owners_needing_concrete_body` and `find_outermost_growing`
    //    (zero false negatives / missed CT stripping).
    let soundness_cases: &[(&str, &str)] = &[
        (
            "unconstrained_box_around_failing_arg",
            r#"
            package main
            type Mark interface { type Tag }
            type CtLeaf struct {}
            impl Mark for CtLeaf { type Tag = Ast }
            type NeedMark[T Mark] struct { V T }
            type Box[T] struct { V T }
            fn CtUse(x *Box[NeedMark[CtLeaf]]) int { _ = x; return 0 }
            macro Keep(x Ast) Ast { return x }
            fn Run() int { return Keep!(42) }
            "#,
        ),
        (
            "unconstrained_s1_s0_concrete_needmark_no_assoc",
            r#"
            package main
            type Mark interface { type Tag }
            type CtLeaf struct {}
            impl Mark for CtLeaf { type Tag = Ast }
            type NeedMark[T Mark] struct { V T }
            type S0[T] struct { V T; M NeedMark[CtLeaf] }
            type S1[T] struct { Next *S0[T] }
            fn CtUse(x *S1[int]) int { _ = x; return 0 }
            macro Keep(x Ast) Ast { return x }
            fn Run() int { return Keep!(42) }
            "#,
        ),
        (
            "unconstrained_outer_over_phantom_owner_bound_proof",
            r#"
            package main
            type Producer interface { type Out }
            type Mark interface { type Tag }
            type CtLeaf struct {}
            type RtWrapper struct {}
            impl Producer for RtWrapper { type Out = CtLeaf }
            impl Mark for CtLeaf { type Tag = Ast }
            type Phantom[U Mark] = int
            type UsesPhantom[T Producer] struct { X Phantom[T.Out] }
            type Outer[T] struct { U UsesPhantom[RtWrapper]; V T }
            fn CtUse(x *Outer[int]) int { _ = x; return 0 }
            macro Keep(x Ast) Ast { return x }
            fn Run() int { return Keep!(42) }
            "#,
        ),
    ];
    for &(label, src) in soundness_cases {
        assert_eq!(
            run_jit_i64(label, src),
            42,
            "soundness case `{label}` failed"
        );
    }

    // 6. Non-growing wrapper `Pair[T]` holding an infinite `BinPoly[T]` BEFORE a 10-step finite
    //    growing `Grow[St10]` ending in CT `Holder[RtWrapper]`: `Pair` must NOT inherit
    //    `BinPoly`'s exhausted 512 budget, so `Grow[St10]` still detects and strips `CtUse`!
    let mut pair_poly_grow = String::from(
        r#"
        package main
        type Producer interface { type Out }
        type Mark interface { type Tag }
        type CtLeaf struct {}
        type RtWrapper struct {}
        impl Producer for RtWrapper { type Out = CtLeaf }
        impl Mark for CtLeaf { type Tag = Ast }
        type NeedMark[T Mark] struct { V T }
        type Holder[T Producer] struct { W NeedMark[T.Out] }

        type Box[T] struct { V T }
        type Wrap[T] struct { V T }
        type AnyTag interface {}
        impl[T] AnyTag for T {}
        type BinPoly[T AnyTag] struct { A *BinPoly[Box[T]]; B *BinPoly[Wrap[T]] }

        type Step interface { type Next; type Payload }
        type St0 struct {}
        impl Step for St0 { type Next = St0; type Payload = Holder[RtWrapper] }
        impl[T Step] Step for Box[T] { type Next = Box[T.Next]; type Payload = T.Payload }
        "#,
    );
    for i in 1..=10 {
        pair_poly_grow.push_str(&format!(
            "type St{i} struct {{}}\nimpl Step for St{i} {{ type Next = Box[St{}]; type Payload = int }}\n",
            i - 1
        ));
    }
    pair_poly_grow.push_str(
        r#"
        type Grow[T Step] struct { Next *Grow[T.Next]; P T.Payload }
        type Pair[T AnyTag] struct { X *BinPoly[T]; Y *Grow[St10] }
        fn CtUse(p *Pair[int]) int { _ = p; return 0 }
        macro Keep(x Ast) Ast { return x }
        fn Run() int { return Keep!(42) }
        "#,
    );
    assert_eq!(
        run_jit_i64("non_growing_pair_binpoly_then_grow_st10", &pair_poly_grow),
        42
    );
}

#[test]
fn regression_m4a_iter10_deferred_iface_value_ref_e0255() {
    let assert_exact_e0255 = |label: &str, src: &str| {
        let out = mink_driver::check_source(&format!("{label}.mink"), src);
        let codes: Vec<_> = out
            .diagnostics
            .iter()
            .filter_map(|d| d.code.as_deref())
            .collect();
        assert_eq!(
            codes,
            vec!["E0255"],
            "`{label}` expected exact [\"E0255\"], got {codes:?}:\n{}",
            out.render_diagnostics_plain()
        );
    };

    // 1. Actively demanded default method in `check_macro_package` (exact `["E0255"]`, matching
    //    plain non-macro control!).
    let demanded_default_macro = r#"
        package main
        type NonObjSafe interface { fn Static() int }
        type BadIface interface {
            fn F(self, x NonObjSafe, y Ast) { _ = x; _ = y }
            fn Ok(self) int { return 42 }
        }
        type Dummy struct {}
        impl BadIface for Dummy {}
        fn Use[T BadIface](v T) int { return v.Ok() }
        macro Keep(x Ast) Ast {
            _ = Use[Dummy](Dummy{})
            return x
        }
        fn Run() int { return Keep!(42) }
    "#;
    assert_exact_e0255(
        "macro_demanded_default_method_e0255",
        demanded_default_macro,
    );

    // 2. Header-stripping mode: `BadIface` has direct `NonObjSafe` + `Ast` in method signature;
    //    `orig.error_decls` MUST retain `BadIface` so runtime sema reports `E0255` instead of
    //    stripping `BadIface` silently!
    let header_strip_direct = r#"
        package main
        type NonObjSafe interface { fn Static() int }
        type BadIface interface {
            fn F(self, x NonObjSafe, y Ast)
        }
        macro Keep(x Ast) Ast { return x }
        fn Run() int { return Keep!(42) }
    "#;
    assert_exact_e0255(
        "header_strip_direct_non_obj_safe_e0255",
        header_strip_direct,
    );

    // 3. Alias indirection (`type BadAlias = NonObjSafe`) inside interface method + `Ast`.
    let header_strip_alias = r#"
        package main
        type NonObjSafe interface { fn Static() int }
        type BadAlias = NonObjSafe
        type BadIface interface {
            fn F(self, x BadAlias, y Ast)
        }
        macro Keep(x Ast) Ast { return x }
        fn Run() int { return Keep!(42) }
    "#;
    assert_exact_e0255("header_strip_alias_non_obj_safe_e0255", header_strip_alias);

    // 4. Cross-package `dep.NonObjSafe` via `check_packages`.
    let cross_pkg_out = mink_driver::check_packages(&[
        (
            "dep/dep.mink",
            r#"
            package dep
            type NonObjSafe interface { fn Static() int }
            "#,
        ),
        (
            "main.mink",
            r#"
            package main
            import "dep"
            type BadIface interface {
                fn F(self, x dep.NonObjSafe, y Ast)
            }
            macro Keep(x Ast) Ast { return x }
            fn Run() int { return Keep!(42) }
            "#,
        ),
    ]);
    let cross_codes: Vec<_> = cross_pkg_out
        .diagnostics
        .iter()
        .filter_map(|d| d.code.as_deref())
        .collect();
    assert_eq!(
        cross_codes,
        vec!["E0255"],
        "cross-pkg `dep.NonObjSafe` expected exact [\"E0255\"], got {cross_codes:?}:\n{}",
        cross_pkg_out.render_diagnostics_plain()
    );

    // 5. Plain non-macro control: `type BadNt NonObjSafe` eagerly resolved during
    //    `resolve_interfaces` MUST emit exact single `["E0255"]` (no duplicate!).
    let plain_eager_newtype = r#"
        package main
        type NonObjSafe interface { fn Static() int }
        type BadIface interface {
            fn F(self, x BadNt)
        }
        type BadNt NonObjSafe
        fn Run() int { return 42 }
    "#;
    assert_exact_e0255("plain_eager_newtype_single_e0255", plain_eager_newtype);

    // 6. Deferred const `const K Ignore[NonObjSafe] = RtU8(1)` inside `[K]int` in interface
    //    method -> exact single `["E0255"]` in BOTH plain and macro modes.
    let deferred_const_plain = r#"
        package main
        type NonObjSafe interface { fn Static() int }
        type Ignore[T] = int
        type RtTag interface { type Out }
        type RtOutOf[T RtTag] = T.Out
        type RtSrc struct {}
        type RtU8 = RtOutOf[RtSrc]
        impl RtTag for RtSrc { type Out = u8 }
        const K Ignore[NonObjSafe] = int(RtU8(1))
        type BadIface interface {
            fn F(self, x [K]int)
        }
        fn Run() int { return 42 }
    "#;
    assert_exact_e0255("deferred_const_plain_single_e0255", deferred_const_plain);

    let deferred_const_macro = r#"
        package main
        type NonObjSafe interface { fn Static() int }
        type Ignore[T] = int
        type RtTag interface { type Out }
        type RtOutOf[T RtTag] = T.Out
        type RtSrc struct {}
        type RtU8 = RtOutOf[RtSrc]
        impl RtTag for RtSrc { type Out = u8 }
        const K Ignore[NonObjSafe] = int(RtU8(1))
        type BadIface interface {
            fn F(self, x [K]int, y Ast)
        }
        macro Keep(x Ast) Ast { return x }
        fn Run() int { return Keep!(42) }
    "#;
    assert_exact_e0255("deferred_const_macro_single_e0255", deferred_const_macro);
}

#[test]
fn regression_m4a_iter10_multi_wave_deferred_array_no_tag_leak() {
    // 1. Pure non-macro bounded generic alias in BOTH declaration orders (`HolderB` before
    //    `HolderA` AND `HolderA` before `HolderB`) -> JIT 42!
    let bounded_alias_b_first = r#"
        package main
        type RtTag interface { type Out }
        type RtOutOf[T RtTag] = T.Out
        type RtSrc struct {}
        type RtU8 = RtOutOf[RtSrc]
        impl RtTag for RtSrc { type Out = u8 }

        type Prod interface { type Out }
        type Wrap[T] struct { V T }
        impl Prod for Wrap[[5]int] { type Out = u8 }
        type OutOf[T Prod] = T.Out

        const A = int(RtU8(5))
        type HolderB = [A]int
        const B OutOf[Wrap[HolderB]] = 3
        type HolderA = [B]int
        fn Run() int {
            var a HolderA = [3]int{10, 12, 20}
            return a[0] + a[1] + a[2]
        }
    "#;
    assert_eq!(
        run_jit_i64("wave_bounded_alias_b_first", bounded_alias_b_first),
        42
    );

    let bounded_alias_a_first = r#"
        package main
        type RtTag interface { type Out }
        type RtOutOf[T RtTag] = T.Out
        type RtSrc struct {}
        type RtU8 = RtOutOf[RtSrc]
        impl RtTag for RtSrc { type Out = u8 }

        type Prod interface { type Out }
        type Wrap[T] struct { V T }
        impl Prod for Wrap[[5]int] { type Out = u8 }
        type OutOf[T Prod] = T.Out

        type HolderA = [B]int
        const B OutOf[Wrap[HolderB]] = 3
        type HolderB = [A]int
        const A = int(RtU8(5))
        fn Run() int {
            var a HolderA = [3]int{10, 12, 20}
            return a[0] + a[1] + a[2]
        }
    "#;
    assert_eq!(
        run_jit_i64("wave_bounded_alias_a_first", bounded_alias_a_first),
        42
    );

    // 2. Pure non-macro bounded generic struct (`const B Ignore[NeedProd[Wrap[HolderB]]] = 3`).
    let bounded_struct_wave = r#"
        package main
        type RtTag interface { type Out }
        type RtOutOf[T RtTag] = T.Out
        type RtSrc struct {}
        type RtU8 = RtOutOf[RtSrc]
        impl RtTag for RtSrc { type Out = u8 }

        type Prod interface { type Out }
        type Wrap[T] struct { V T }
        impl Prod for Wrap[[5]int] { type Out = u8 }
        type NeedProd[T Prod] struct { V T }
        type Ignore[T] = int

        type HolderA = [B]int
        const B Ignore[NeedProd[Wrap[HolderB]]] = 3
        type HolderB = [A]int
        const A = int(RtU8(5))
        fn Run() int {
            var a HolderA = [3]int{10, 12, 20}
            return a[0] + a[1] + a[2]
        }
    "#;
    assert_eq!(
        run_jit_i64("wave_bounded_struct_ignore", bounded_struct_wave),
        42
    );

    // 3. Pure non-macro direct `TypeKind::Assoc` (`const B Wrap[HolderB].Out = 3`).
    let direct_assoc_wave = r#"
        package main
        type RtTag interface { type Out }
        type RtOutOf[T RtTag] = T.Out
        type RtSrc struct {}
        type RtU8 = RtOutOf[RtSrc]
        impl RtTag for RtSrc { type Out = u8 }

        type Prod interface { type Out }
        type Wrap[T] struct { V T }
        impl Prod for Wrap[[5]int] { type Out = u8 }

        type HolderA = [B]int
        const B Wrap[HolderB].Out = 3
        type HolderB = [A]int
        const A = int(RtU8(5))
        fn Run() int {
            var a HolderA = [3]int{10, 12, 20}
            return a[0] + a[1] + a[2]
        }
    "#;
    assert_eq!(
        run_jit_i64("wave_direct_assoc_projection", direct_assoc_wave),
        42
    );

    // 4. Pure non-macro between-wave alias conversion & newtype (`AliasOut(3)` & `NtOut`).
    let between_wave_alias_and_nt = r#"
        package main
        type RtTag interface { type Out }
        type RtOutOf[T RtTag] = T.Out
        type RtSrc struct {}
        type RtU8 = RtOutOf[RtSrc]
        impl RtTag for RtSrc { type Out = u8 }

        type Prod interface { type Out }
        type Wrap[T] struct { V T }
        impl Prod for Wrap[[5]int] { type Out = u8 }
        type OutOf[T Prod] = T.Out

        type HolderA = [C]int
        type AliasOut = OutOf[Wrap[HolderB]]
        type NtOut OutOf[Wrap[HolderB]]
        const B NtOut = 2
        const C = int(AliasOut(1)) + int(B)
        type HolderB = [A]int
        const A = int(RtU8(5))
        fn Run() int {
            var a HolderA = [3]int{10, 12, 20}
            return a[0] + a[1] + a[2]
        }
    "#;
    assert_eq!(
        run_jit_i64(
            "between_wave_alias_conv_and_newtype",
            between_wave_alias_and_nt
        ),
        42
    );

    // 5. Pure non-macro multi-hop `S.Mid.Out` (`Step1` -> `Wrap[HolderB]` -> `Step2` -> `u8`).
    let multi_hop_assoc = r#"
        package main
        type RtTag interface { type Out }
        type RtOutOf[T RtTag] = T.Out
        type RtSrc struct {}
        type RtU8 = RtOutOf[RtSrc]
        impl RtTag for RtSrc { type Out = u8 }

        type Wrap[T] struct { V T }
        type Step1 interface { type Mid }
        type Step2 interface { type Out }
        type S struct {}
        impl Step1 for S { type Mid = Wrap[HolderB] }
        impl Step2 for Wrap[[5]int] { type Out = u8 }
        type OutOf2[T Step2] = T.Out
        type Pipe[T Step1] = T.Mid

        type HolderA = [B]int
        const B OutOf2[Pipe[S]] = 3
        type HolderB = [A]int
        const A = int(RtU8(5))
        fn Run() int {
            var a HolderA = [3]int{10, 12, 20}
            return a[0] + a[1] + a[2]
        }
    "#;
    assert_eq!(run_jit_i64("wave_multi_hop_s_mid_out", multi_hop_assoc), 42);

    // 6. Pure non-macro `map[HolderB]int` & `map[Nt[HolderB]]int` in Wave 1 -> `E0262` with real
    //    `[5]int` and ZERO `9223372036854775808` tag leak!
    let map_wave_cases: &[(&str, &str)] = &[
        (
            "wave_map_holder_b_key_e0262",
            r#"
            package main
            type RtTag interface { type Out }
            type RtOutOf[T RtTag] = T.Out
            type RtSrc struct {}
            type RtU8 = RtOutOf[RtSrc]
            impl RtTag for RtSrc { type Out = u8 }
            type Ignore[T] = int

            type HolderA = [B]int
            const B Ignore[map[HolderB]int] = 3
            type HolderB = [A]int
            const A = int(RtU8(5))
            fn Run() int { return 0 }
            "#,
        ),
        (
            "wave_map_newtype_holder_b_key_e0262",
            r#"
            package main
            type RtTag interface { type Out }
            type RtOutOf[T RtTag] = T.Out
            type RtSrc struct {}
            type RtU8 = RtOutOf[RtSrc]
            impl RtTag for RtSrc { type Out = u8 }
            type Ignore[T] = int
            type Nt[T] [1]int

            type HolderA = [B]int
            const B Ignore[map[Nt[HolderB]]int] = 3
            type HolderB = [A]int
            const A = int(RtU8(5))
            fn Run() int { return 0 }
            "#,
        ),
    ];
    for &(label, src) in map_wave_cases {
        let out = mink_driver::check_source(&format!("{label}.mink"), src);
        let rendered = out.render_diagnostics_plain();
        let codes: Vec<_> = out
            .diagnostics
            .iter()
            .filter_map(|d| d.code.as_deref())
            .collect();
        assert!(
            codes.contains(&"E0262"),
            "`{label}` expected E0262, got {codes:?}:\n{rendered}"
        );
        assert!(
            !rendered.contains("9223372036854775808"),
            "`{label}` leaked DEFERRED_ARRAY_LEN_TAG:\n{rendered}"
        );
        assert!(
            rendered.contains("[5]int") || rendered.contains("Nt[[5]int]"),
            "`{label}` expected real rewritten `[5]int` in diagnostic:\n{rendered}"
        );
    }

    // 7. Pure non-macro true cyclic deferred consts -> clean `E0257`/`E0291`, terminates cleanly,
    //    and NEVER leaks `9223372036854775808`!
    let true_cycle_cases: &[(&str, &str)] = &[
        (
            "true_cycle_deferred_assoc_const",
            r#"
            package main
            type RtTag interface { type Out }
            type RtOutOf[T RtTag] = T.Out
            type RtSrc struct {}
            type RtU8 = RtOutOf[RtSrc]
            impl RtTag for RtSrc { type Out = u8 }
            type Prod interface { type Out }
            type Wrap[T] struct { V T }
            impl Prod for Wrap[[5]int] { type Out = u8 }
            type OutOf[T Prod] = T.Out

            type HolderB = [K]int
            const K = int(RtU8(1)) + int(B)
            const B OutOf[Wrap[HolderB]] = 3
            fn Run() int { return 0 }
            "#,
        ),
        (
            "true_cycle_deferred_direct_const",
            r#"
            package main
            type RtTag interface { type Out }
            type RtOutOf[T RtTag] = T.Out
            type RtSrc struct {}
            type RtU8 = RtOutOf[RtSrc]
            impl RtTag for RtSrc { type Out = u8 }

            type HolderB = [K]int
            const K = int(RtU8(1)) + int(B)
            const B HolderB = 5
            fn Run() int { return 0 }
            "#,
        ),
        (
            "true_cycle_deferred_const_conv",
            r#"
            package main
            type RtTag interface { type Out }
            type RtOutOf[T RtTag] = T.Out
            type RtSrc struct {}
            type RtU8 = RtOutOf[RtSrc]
            impl RtTag for RtSrc { type Out = u8 }

            type HolderB = [K]int
            const K = int(RtU8(1)) + int(B)
            const B = HolderB(5)
            fn Run() int { return 0 }
            "#,
        ),
    ];
    for &(label, src) in true_cycle_cases {
        let out = mink_driver::check_source(&format!("{label}.mink"), src);
        let rendered = out.render_diagnostics_plain();
        let codes: Vec<_> = out
            .diagnostics
            .iter()
            .filter_map(|d| d.code.as_deref())
            .collect();
        assert!(
            codes.iter().any(|&c| c == "E0257" || c == "E0291"),
            "`{label}` expected E0257 or E0291, got {codes:?}:\n{rendered}"
        );
        assert!(
            !rendered.contains("9223372036854775808"),
            "`{label}` leaked DEFERRED_ARRAY_LEN_TAG:\n{rendered}"
        );
    }
}

#[test]
fn regression_m4a_iter10_cyclic_alias_and_const_header_stripping() {
    // 1. Direct & deferred alias cycle through CT const (`type CycA = [K]int; const K Ignore[(CycA, Ast)] = ...`)
    //    MUST preserve `E0400` (not strip `K` and turn into bogus `E0291`!).
    let alias_cycle_cases: &[(&str, &str)] = &[
        (
            "cyc_alias_through_direct_ct_const",
            r#"
            package main
            type Ignore[T] = int
            type CycA = [K]int
            const K Ignore[(CycA, Ast)] = 1
            macro Keep(x Ast) Ast { return x }
            fn Run() int { return Keep!(42) }
            "#,
        ),
        (
            "cyc_alias_through_deferred_ct_const",
            r#"
            package main
            type Ignore[T] = int
            type RtTag interface { type Out }
            type RtOutOf[T RtTag] = T.Out
            type RtSrc struct {}
            type RtU8 = RtOutOf[RtSrc]
            impl RtTag for RtSrc { type Out = u8 }
            type CycA = [K]int
            const K Ignore[(CycA, Ast)] = int(RtU8(1))
            macro Keep(x Ast) Ast { return x }
            fn Run() int { return Keep!(42) }
            "#,
        ),
        (
            "cyc_alias_3hop_through_ct_const",
            r#"
            package main
            type Ignore[T] = int
            type CycA = [K1]int
            const K1 Ignore[Ast] = K2
            const K2 Ignore[CycA] = 1
            macro Keep(x Ast) Ast { return x }
            fn Run() int { return Keep!(42) }
            "#,
        ),
    ];
    for &(label, src) in alias_cycle_cases {
        let out = mink_driver::check_source(&format!("{label}.mink"), src);
        let codes: Vec<_> = out
            .diagnostics
            .iter()
            .filter_map(|d| d.code.as_deref())
            .collect();
        assert!(
            codes.contains(&"E0400"),
            "`{label}` expected E0400, got {codes:?}:\n{}",
            out.render_diagnostics_plain()
        );
    }

    // 2. Symmetric const cycle through CT alias: `type A = [K1]int; const K1 Ignore[B] = 1;
    //    type B = Ignore[(C, Ast)]; type C = [K1]int` MUST emit `E0291` (not bogus `E0202: unknown type B`!).
    let sym_const_cycle = r#"
        package main
        type Ignore[T] = int
        type A = [K1]int
        const K1 Ignore[B] = 1
        type B = Ignore[(C, Ast)]
        type C = [K1]int
        macro Keep(x Ast) Ast { return x }
        fn Run() int { return Keep!(42) }
    "#;
    let sym_out =
        mink_driver::check_source("sym_const_cycle_through_ct_alias.mink", sym_const_cycle);
    let sym_codes: Vec<_> = sym_out
        .diagnostics
        .iter()
        .filter_map(|d| d.code.as_deref())
        .collect();
    assert!(
        sym_codes.contains(&"E0291"),
        "symmetric const cycle expected E0291, got {sym_codes:?}:\n{}",
        sym_out.render_diagnostics_plain()
    );
    assert!(
        !sym_codes.contains(&"E0202"),
        "symmetric const cycle must NOT strip `B` into bogus E0202, got {sym_codes:?}:\n{}",
        sym_out.render_diagnostics_plain()
    );

    // 3. Unrelated CT ancestor above a cycle (`type OuterCt = (CycA, Ast); type CycA = CycA`)
    //    MUST NOT pin `OuterCt`, emitting exact `["E0400"]` (zero spurious `E0276`!).
    let unrelated_ancestor = r#"
        package main
        type OuterCt = (CycA, Ast)
        type CycA = CycA
        macro Keep(x Ast) Ast { return x }
        fn Run() int { return Keep!(42) }
    "#;
    let anc_out =
        mink_driver::check_source("unrelated_ct_ancestor_above_cycle.mink", unrelated_ancestor);
    let anc_codes: Vec<_> = anc_out
        .diagnostics
        .iter()
        .filter_map(|d| d.code.as_deref())
        .collect();
    assert_eq!(
        anc_codes,
        vec!["E0400"],
        "unrelated CT ancestor expected exact [\"E0400\"] (zero spurious E0276), got {anc_codes:?}:\n{}",
        anc_out.render_diagnostics_plain()
    );
}

#[test]
fn regression_m4a_iter10_verify_ct_candidates_all_topologies() {
    let cases: &[(&str, &str)] = &[
        // Mode 4A: 2 independent CT winners (`CtIfaceA`, `CtIfaceB`) + mutual victims `SubA1 <-> SubA2`.
        (
            "mode_4a_two_independent_ct_with_mutual_victims",
            r#"
            package main
            type Producer interface { type Out }
            type Mark interface { type Tag }
            type CtLeaf struct {}
            type RtWrapper struct {}
            impl Producer for RtWrapper { type Out = CtLeaf }
            impl Mark for CtLeaf { type Tag = Ast }
            type NeedMark[T Mark] struct { V T }
            type Holder[T Producer] struct { W NeedMark[T.Out] }

            type IsInt interface {}
            impl IsInt for int {}
            type NeedInt[T IsInt] struct { V T }

            type CtIfaceA interface { type Out; fn H(*self) Holder[RtWrapper] }
            type RtIfaceA interface { type Out }
            type CtIfaceB interface { type Out; fn H(*self) Holder[RtWrapper] }
            type RtIfaceB interface { type Out }
            type CarrierA interface { type Val }
            type CarrierB interface { type Val }
            type ItemA struct {}
            type ItemB struct {}
            type OtherA struct {}
            type OtherB struct {}
            type CtTargetA struct {}
            type CtTargetB struct {}
            type RtTarget struct {}
            type SuperA interface { type SOutA }
            type SuperB interface { type SOutB }
            type SubA1 interface { SuperA; type X; type Check1; fn Get1(*self) int }
            type SubA2 interface { SuperB; type Y; type Check2; fn Get2(*self) int }
            type SubB1 interface { type X }
            type SubB2 interface { type Y }

            impl CtIfaceA for ItemA {
                type Out = CtTargetA
                fn H(*self) Holder[RtWrapper] { return Holder[RtWrapper]{W: NeedMark[CtLeaf]{V: CtLeaf{}}} }
            }
            impl RtIfaceA for ItemA { type Out = RtTarget }
            impl CarrierA for OtherA { type Val = ItemA.Out }
            type ValOfA[T CarrierA] = T.Val

            impl CtIfaceB for ItemB {
                type Out = CtTargetB
                fn H(*self) Holder[RtWrapper] { return Holder[RtWrapper]{W: NeedMark[CtLeaf]{V: CtLeaf{}}} }
            }
            impl RtIfaceB for ItemB { type Out = RtTarget }
            impl CarrierB for OtherB { type Val = ItemB.Out }
            type ValOfB[T CarrierB] = T.Val

            impl SuperA for ValOfA[OtherA] { type SOutA = int }
            impl SuperA for RtTarget { type SOutA = Ast }
            impl SuperB for ValOfB[OtherB] { type SOutB = int }
            impl SuperB for RtTarget { type SOutB = Ast }

            impl SubA1 for RtTarget {
                type X = int
                type Check1 = NeedInt[RtTarget.Y]
                fn Get1(*self) int { return 20 }
            }
            impl SubA2 for RtTarget {
                type Y = int
                type Check2 = NeedInt[RtTarget.X]
                fn Get2(*self) int { return 22 }
            }
            impl SubB1 for RtTarget { type X = string }
            impl SubB2 for RtTarget { type Y = string }

            fn Use1[T SubA1](x *T) int { return x.Get1() }
            fn Use2[T SubA2](x *T) int { return x.Get2() }
            fn UseXY(x RtTarget.X, y RtTarget.Y) int { return x + y }
            macro Keep(x Ast) Ast { return x }
            fn Run() int {
                r := RtTarget{}
                return Keep!(Use1[RtTarget](&r) + Use2[RtTarget](&r) + UseXY(0, 0))
            }
            "#,
        ),
        // Mode 4A-double-super: BOTH `SubA1` & `SubA2` embed BOTH `SuperA` & `SuperB`
        // (neither `CtIfaceA` nor `CtIfaceB` alone heals any victim -> Stage 2 LGO required!).
        (
            "mode_4a_double_super_mutual_victims",
            r#"
            package main
            type Producer interface { type Out }
            type Mark interface { type Tag }
            type CtLeaf struct {}
            type RtWrapper struct {}
            impl Producer for RtWrapper { type Out = CtLeaf }
            impl Mark for CtLeaf { type Tag = Ast }
            type NeedMark[T Mark] struct { V T }
            type Holder[T Producer] struct { W NeedMark[T.Out] }

            type IsInt interface {}
            impl IsInt for int {}
            type NeedInt[T IsInt] struct { V T }

            type CtIfaceA interface { type Out; fn H(*self) Holder[RtWrapper] }
            type RtIfaceA interface { type Out }
            type CtIfaceB interface { type Out; fn H(*self) Holder[RtWrapper] }
            type RtIfaceB interface { type Out }
            type CarrierA interface { type Val }
            type CarrierB interface { type Val }
            type ItemA struct {}
            type ItemB struct {}
            type OtherA struct {}
            type OtherB struct {}
            type CtTargetA struct {}
            type CtTargetB struct {}
            type RtTarget struct {}
            type SuperA interface { type SOutA }
            type SuperB interface { type SOutB }
            type SubA1 interface { SuperA; SuperB; type X; type Check1; fn Get1(*self) int }
            type SubA2 interface { SuperA; SuperB; type Y; type Check2; fn Get2(*self) int }
            type SubB1 interface { type X }
            type SubB2 interface { type Y }

            impl CtIfaceA for ItemA {
                type Out = CtTargetA
                fn H(*self) Holder[RtWrapper] { return Holder[RtWrapper]{W: NeedMark[CtLeaf]{V: CtLeaf{}}} }
            }
            impl RtIfaceA for ItemA { type Out = RtTarget }
            impl CarrierA for OtherA { type Val = ItemA.Out }
            type ValOfA[T CarrierA] = T.Val

            impl CtIfaceB for ItemB {
                type Out = CtTargetB
                fn H(*self) Holder[RtWrapper] { return Holder[RtWrapper]{W: NeedMark[CtLeaf]{V: CtLeaf{}}} }
            }
            impl RtIfaceB for ItemB { type Out = RtTarget }
            impl CarrierB for OtherB { type Val = ItemB.Out }
            type ValOfB[T CarrierB] = T.Val

            impl SuperA for ValOfA[OtherA] { type SOutA = int }
            impl SuperA for RtTarget { type SOutA = Ast }
            impl SuperB for ValOfB[OtherB] { type SOutB = int }
            impl SuperB for RtTarget { type SOutB = Ast }

            impl SubA1 for RtTarget {
                type X = int
                type Check1 = NeedInt[RtTarget.Y]
                fn Get1(*self) int { return 20 }
            }
            impl SubA2 for RtTarget {
                type Y = int
                type Check2 = NeedInt[RtTarget.X]
                fn Get2(*self) int { return 22 }
            }
            impl SubB1 for RtTarget { type X = string }
            impl SubB2 for RtTarget { type Y = string }

            fn Use1[T SubA1](x *T) int { return x.Get1() }
            fn Use2[T SubA2](x *T) int { return x.Get2() }
            fn UseXY(x RtTarget.X, y RtTarget.Y) int { return x + y }
            macro Keep(x Ast) Ast { return x }
            fn Run() int {
                r := RtTarget{}
                return Keep!(Use1[RtTarget](&r) + Use2[RtTarget](&r) + UseXY(0, 0))
            }
            "#,
        ),
        // Mode 4B: True Round-2 same-site 2-stage cascade (`CtIface1 -> CtIface2`) + mutual
        // victims `SubA1 <-> SubA2`.
        (
            "mode_4b_round2_same_site_cascade_with_mutual_victims",
            r#"
            package main
            type Producer interface { type Out }
            type Mark interface { type Tag }
            type CtLeaf struct {}
            type RtWrapper struct {}
            impl Producer for RtWrapper { type Out = CtLeaf }
            impl Mark for CtLeaf { type Tag = Ast }
            type NeedMark[T Mark] struct { V T }
            type Holder[T Producer] struct { W NeedMark[T.Out] }

            type IsInt interface {}
            impl IsInt for int {}
            type NeedInt[T IsInt] struct { V T }

            type CtIface1 interface { type Out; fn H1(*self) Holder[RtWrapper] }
            type CtIface2 interface { type Out; fn H2(*self) Holder[RtWrapper] }
            type RtIface interface { type Out }
            type Carrier interface { type Val }
            type Item struct {}
            type Other struct {}
            type CtTarget1 struct {}
            type CtTarget2 struct {}
            type RtTarget struct {}
            type Super interface { type SOut }
            type SubA1 interface { Super; type X; type Check1; fn Get1(*self) int }
            type SubA2 interface { Super; type Y; type Check2; fn Get2(*self) int }
            type SubB1 interface { type X }
            type SubB2 interface { type Y }

            impl CtIface1 for Item {
                type Out = CtTarget1
                fn H1(*self) Holder[RtWrapper] { return Holder[RtWrapper]{W: NeedMark[CtLeaf]{V: CtLeaf{}}} }
            }
            impl CtIface2 for Item {
                type Out = CtTarget2
                fn H2(*self) Holder[RtWrapper] { return Holder[RtWrapper]{W: NeedMark[CtLeaf]{V: CtLeaf{}}} }
            }
            impl RtIface for Item { type Out = RtTarget }
            impl Carrier for Other { type Val = Item.Out }
            type ValOf[T Carrier] = T.Val

            impl Super for ValOf[Other] { type SOut = int }
            impl Super for RtTarget { type SOut = Ast }
            impl SubA1 for RtTarget {
                type X = int
                type Check1 = NeedInt[RtTarget.Y]
                fn Get1(*self) int { return 20 }
            }
            impl SubA2 for RtTarget {
                type Y = int
                type Check2 = NeedInt[RtTarget.X]
                fn Get2(*self) int { return 22 }
            }
            impl SubB1 for RtTarget { type X = string }
            impl SubB2 for RtTarget { type Y = string }

            fn Use1[T SubA1](x *T) int { return x.Get1() }
            fn Use2[T SubA2](x *T) int { return x.Get2() }
            fn UseXY(x RtTarget.X, y RtTarget.Y) int { return x + y }
            macro Keep(x Ast) Ast { return x }
            fn Run() int {
                r := RtTarget{}
                return Keep!(Use1[RtTarget](&r) + Use2[RtTarget](&r) + UseXY(0, 0))
            }
            "#,
        ),
        // Mode 4C: Symmetric mutual-healing CT pair (`Ct1 <-> Ct2`) + single victim `SubA`.
        (
            "mode_4c_mutual_healing_ct_pair_single_victim",
            r#"
            package main
            type Mark interface { type Tag }
            type NeedMark[T Mark] struct { V T }
            type CtTarget struct {}
            type RtTarget struct {}
            impl Mark for CtTarget { type Tag = Ast }
            impl Mark for RtTarget { type Tag = int }

            type Ct1 interface { type Out; type Check1 }
            type Rt1 interface { type Out }
            type Ct2 interface { type Out; type Check2 }
            type Rt2 interface { type Out }
            type Carrier interface { type Val }
            type Item1 struct {}
            type Item2 struct {}
            type Other struct {}
            type Super interface { type SOut }
            type SubA interface { Super; type X; fn Get(*self) int }
            type SubB interface { type X }

            impl Ct1 for Item1 {
                type Out = CtTarget
                type Check1 = NeedMark[Item2.Out]
            }
            impl Rt1 for Item1 { type Out = RtTarget }
            impl Ct2 for Item2 {
                type Out = CtTarget
                type Check2 = NeedMark[Item1.Out]
            }
            impl Rt2 for Item2 { type Out = RtTarget }
            impl Carrier for Other { type Val = Item1.Out }
            type ValOf[T Carrier] = T.Val

            impl Super for ValOf[Other] { type SOut = int }
            impl Super for RtTarget { type SOut = Ast }
            impl SubA for RtTarget { type X = int; fn Get(*self) int { return 42 } }
            impl SubB for RtTarget { type X = bool }

            fn UseSubA[T SubA](x *T) int { return x.Get() }
            fn UseX(v RtTarget.X) int { return v }
            macro Keep(x Ast) Ast { return x }
            fn Run() int { r := RtTarget{}; return Keep!(UseSubA[RtTarget](&r) + UseX(0)) }
            "#,
        ),
        // Mode 4C-double (independent victims `SubA1`, `SubA2`): `Ct1` poisons `SubA1`, `Ct2`
        // poisons `SubA2` -> Stage 3 `healers` union MUST promote BOTH `{Ct1, Ct2}` together!
        (
            "mode_4c_double_mutual_healing_ct_two_independent_victims",
            r#"
            package main
            type Mark interface { type Tag }
            type NeedMark[T Mark] struct { V T }
            type CtTarget struct {}
            type RtTarget struct {}
            impl Mark for CtTarget { type Tag = Ast }
            impl Mark for RtTarget { type Tag = int }

            type Ct1 interface { type Out; type Check1 }
            type Rt1 interface { type Out }
            type Ct2 interface { type Out; type Check2 }
            type Rt2 interface { type Out }
            type Carrier1 interface { type Val }
            type Carrier2 interface { type Val }
            type Item1 struct {}
            type Item2 struct {}
            type Other1 struct {}
            type Other2 struct {}
            type Super1 interface { type SOut1 }
            type Super2 interface { type SOut2 }
            type SubA1 interface { Super1; type X; fn Get1(*self) int }
            type SubA2 interface { Super2; type Y; fn Get2(*self) int }
            type SubB1 interface { type X }
            type SubB2 interface { type Y }

            impl Ct1 for Item1 {
                type Out = CtTarget
                type Check1 = NeedMark[Item2.Out]
            }
            impl Rt1 for Item1 { type Out = RtTarget }
            impl Ct2 for Item2 {
                type Out = CtTarget
                type Check2 = NeedMark[Item1.Out]
            }
            impl Rt2 for Item2 { type Out = RtTarget }

            impl Carrier1 for Other1 { type Val = Item1.Out }
            type ValOf1[T Carrier1] = T.Val
            impl Carrier2 for Other2 { type Val = Item2.Out }
            type ValOf2[T Carrier2] = T.Val

            impl Super1 for ValOf1[Other1] { type SOut1 = int }
            impl Super1 for RtTarget { type SOut1 = Ast }
            impl Super2 for ValOf2[Other2] { type SOut2 = int }
            impl Super2 for RtTarget { type SOut2 = Ast }

            impl SubA1 for RtTarget { type X = int; fn Get1(*self) int { return 20 } }
            impl SubA2 for RtTarget { type Y = int; fn Get2(*self) int { return 22 } }
            impl SubB1 for RtTarget { type X = string }
            impl SubB2 for RtTarget { type Y = string }

            fn Use1[T SubA1](x *T) int { return x.Get1() }
            fn Use2[T SubA2](x *T) int { return x.Get2() }
            fn UseXY(x RtTarget.X, y RtTarget.Y) int { return x + y }
            macro Keep(x Ast) Ast { return x }
            fn Run() int {
                r := RtTarget{}
                return Keep!(Use1[RtTarget](&r) + Use2[RtTarget](&r) + UseXY(0, 0))
            }
            "#,
        ),
        // Mode 4C-double-mutual (`Ct1 <-> Ct2` mutual healing + mutual cross-poisoning `SubA1 <-> SubA2`).
        (
            "mode_4c_double_mutual_healing_ct_mutual_victims",
            r#"
            package main
            type Mark interface { type Tag }
            type NeedMark[T Mark] struct { V T }
            type CtTarget struct {}
            type RtTarget struct {}
            impl Mark for CtTarget { type Tag = Ast }
            impl Mark for RtTarget { type Tag = int }

            type IsInt interface {}
            impl IsInt for int {}
            type NeedInt[T IsInt] struct { V T }

            type Ct1 interface { type Out; type Check1 }
            type Rt1 interface { type Out }
            type Ct2 interface { type Out; type Check2 }
            type Rt2 interface { type Out }
            type Carrier1 interface { type Val }
            type Carrier2 interface { type Val }
            type Item1 struct {}
            type Item2 struct {}
            type Other1 struct {}
            type Other2 struct {}
            type Super1 interface { type SOut1 }
            type Super2 interface { type SOut2 }
            type SubA1 interface { Super1; type X; type CheckV1; fn Get1(*self) int }
            type SubA2 interface { Super2; type Y; type CheckV2; fn Get2(*self) int }
            type SubB1 interface { type X }
            type SubB2 interface { type Y }

            impl Ct1 for Item1 {
                type Out = CtTarget
                type Check1 = NeedMark[Item2.Out]
            }
            impl Rt1 for Item1 { type Out = RtTarget }
            impl Ct2 for Item2 {
                type Out = CtTarget
                type Check2 = NeedMark[Item1.Out]
            }
            impl Rt2 for Item2 { type Out = RtTarget }

            impl Carrier1 for Other1 { type Val = Item1.Out }
            type ValOf1[T Carrier1] = T.Val
            impl Carrier2 for Other2 { type Val = Item2.Out }
            type ValOf2[T Carrier2] = T.Val

            impl Super1 for ValOf1[Other1] { type SOut1 = int }
            impl Super1 for RtTarget { type SOut1 = Ast }
            impl Super2 for ValOf2[Other2] { type SOut2 = int }
            impl Super2 for RtTarget { type SOut2 = Ast }

            impl SubA1 for RtTarget {
                type X = int
                type CheckV1 = NeedInt[RtTarget.Y]
                fn Get1(*self) int { return 20 }
            }
            impl SubA2 for RtTarget {
                type Y = int
                type CheckV2 = NeedInt[RtTarget.X]
                fn Get2(*self) int { return 22 }
            }
            impl SubB1 for RtTarget { type X = string }
            impl SubB2 for RtTarget { type Y = string }

            fn Use1[T SubA1](x *T) int { return x.Get1() }
            fn Use2[T SubA2](x *T) int { return x.Get2() }
            fn UseXY(x RtTarget.X, y RtTarget.Y) int { return x + y }
            macro Keep(x Ast) Ast { return x }
            fn Run() int {
                r := RtTarget{}
                return Keep!(Use1[RtTarget](&r) + Use2[RtTarget](&r) + UseXY(0, 0))
            }
            "#,
        ),
    ];

    for &(label, src) in cases {
        assert_eq!(run_jit_i64(label, src), 42, "topology `{label}` failed");
    }
}

#[test]
fn regression_m4a_iter10_ptr_value_index_parity() {
    // 1. Plain non-macro JIT 42 across all pointer value-index forms (single/multi-deref,
    //    parenthesized, field-index, struct-field pointer, newtype pointer, captured pointer,
    //    and generic function controls).
    let pos_src = r#"
        package main
        type IntPtr *int
        type MyType struct { V int }
        type Holder struct {
            Fs []fn(int) int
            Ip *int
            NtIp IntPtr
        }
        fn Inc(x int) int { return x + 1 }
        fn Id[T](x T) T { return x }

        fn Run() int {
            fs := []fn(int) int{Inc}
            i := 0
            ip := &i
            ipp := &ip
            nt_ip := IntPtr(&i)
            h := Holder{Fs: fs, Ip: ip, NtIp: nt_ip}
            hp := &h

            if fs[*ip](41) != 42 { return 1 }
            if fs[*(ip)](41) != 42 { return 2 }
            if fs[**ipp](41) != 42 { return 3 }
            if fs[*(*(ipp))](41) != 42 { return 4 }
            if fs[(*ip)](41) != 42 { return 5 }
            if fs[*h.Ip](41) != 42 { return 6 }
            if fs[*(h.Ip)](41) != 42 { return 7 }
            if h.Fs[*ip](41) != 42 { return 8 }
            if h.Fs[*(ip)](41) != 42 { return 9 }
            if h.Fs[**ipp](41) != 42 { return 10 }
            if h.Fs[*h.Ip](41) != 42 { return 11 }
            if fs[*nt_ip](41) != 42 { return 12 }
            if fs[*h.NtIp](41) != 42 { return 13 }
            if h.Fs[*hp.NtIp](41) != 42 { return 14 }

            cl := fn() int {
                return fs[*ip](41)
            }
            if cl() != 42 { return 15 }

            v := MyType{V: 42}
            vp := Id[*MyType](&v)
            n := 42
            np := Id[*(int)](&n)
            if (*vp).V != 42 || *np != 42 { return 16 }
            return 42
        }
    "#;
    assert_eq!(run_jit_i64("ptr_value_index_parity_pos", pos_src), 42);

    // 2. Error parity: non-pointer deref (`E0237`) and wrong index type (`E0206`).
    let neg_cases: &[(&str, &str, &[&str])] = &[
        (
            "ptr_val_idx_deref_non_ptr_int",
            r#"
            package main
            fn Inc(x int) int { return x + 1 }
            fn Run() int {
                fs := []fn(int) int{Inc}
                i := 0
                return fs[*i](41)
            }
            "#,
            &["E0237"],
        ),
        (
            "ptr_val_idx_double_deref_single_ptr",
            r#"
            package main
            fn Inc(x int) int { return x + 1 }
            fn Run() int {
                fs := []fn(int) int{Inc}
                i := 0
                ip := &i
                return fs[**ip](41)
            }
            "#,
            &["E0237"],
        ),
        (
            "ptr_val_idx_deref_const",
            r#"
            package main
            const C = 0
            fn Inc(x int) int { return x + 1 }
            fn Run() int {
                fs := []fn(int) int{Inc}
                return fs[*C](41)
            }
            "#,
            &["E0237"],
        ),
        (
            "ptr_val_idx_deref_string_ptr_e0206",
            r#"
            package main
            fn Inc(x int) int { return x + 1 }
            fn Run() int {
                fs := []fn(int) int{Inc}
                s := "hi"
                sp := &s
                return fs[*sp](41)
            }
            "#,
            &["E0206"],
        ),
    ];
    for &(label, src, expected) in neg_cases {
        let out = mink_driver::check_source(&format!("{label}.mink"), src);
        let codes: Vec<_> = out
            .diagnostics
            .iter()
            .filter_map(|d| d.code.as_deref())
            .collect();
        assert_eq!(
            codes,
            expected,
            "`{label}` expected {expected:?}, got {codes:?}:\n{}",
            out.render_diagnostics_plain()
        );
    }
}

#[test]
fn regression_m4a_iter10_parser_bugs_1_to_4_e2e_jit_and_diags() {
    // 1. Plain non-macro JIT 42 covering BUG-1 pointer TypeConvs, BUG-3 first-class GenericInst
    //    & generic method calls, and BUG-3 shadowed-`int` controls.
    let plain_pos_src = r#"
        package main
        type Box[T] struct { V T }
        type Mapper struct {}
        impl Mapper {
            fn Map[T](self, x T) T { return x }
        }
        fn Id[T](x T) T { return x }
        fn Inc(x int) int { return x + 1 }
        fn Zero() int { return 42 }
        fn CheckUnitPtr(p *()) int {
            pu := (*())(p)
            pu2 := ((*()))(p)
            _ = pu
            _ = pu2
            return 42
        }

        fn Run() int {
            // BUG-1 pointer & tuple TypeConvs
            n := 42
            p := &n
            pp := &p
            p1 := ((*int))(p)
            p2 := (*(int))(p)
            p3 := ((*(int)))(p)
            p4 := ((**int))(pp)
            s := "ok"
            ps := ((*string))(&s)
            b := true
            pb := (*(bool))(&b)
            bx := Box[int]{V: 42}
            pbx := ((*Box[int]))(&bx)
            _ = CheckUnitPtr
            tup := (10, 32)
            ptup := (*(int, int))(&tup)
            if *p1 != 42 || *p2 != 42 || *p3 != 42 || **p4 != 42 || *ps != "ok" || !*pb || (*pbx).V != 42 || (*ptup).0 + (*ptup).1 != 42 {
                return 1
            }

            // BUG-3 first-class GenericInst values & generic method calls
            f_slice := Id[Box[([]int)]]
            f_map := Id[Box[(map[int]int)]]
            f_fn := Id[Box[(fn() int)]]
            f_box := Id[Box[(Box[int])]]
            f_ptr_box := Id[*(Box[int])]
            f_arr := Id[Box[([2]int)]]
            f_chan := Id[Box[(chan int)]]
            if f_slice(Box[[]int]{V: []int{42}}).V[0] != 42 { return 2 }
            m := map[int]int{1: 42}
            _ = f_map(Box[map[int]int]{V: m})
            fn_box := f_fn(Box[fn() int]{V: Zero})
            if (fn_box.V)() != 42 { return 3 }
            if f_box(Box[Box[int]]{V: Box[int]{V: 42}}).V.V != 42 { return 4 }
            if (*f_ptr_box(&bx)).V != 42 { return 5 }
            if f_arr(Box[[2]int]{V: [2]int{40, 2}}).V[0] != 40 { return 6 }
            ch := make(chan int, 1)
            _ = f_chan(Box[chan int]{V: ch})
            mp := Mapper{}
            if mp.Map[(Box[int])](Box[int]{V: 42}).V != 42 { return 7 }

            // BUG-3 shadowed-`int` controls
            {
                int := 0
                fs := []fn(int) int{Inc}
                a := []int{0}
                xs := []int{42}
                if fs[(int)](41) != 42 { return 8 }
                if xs[a[(int)]] != 42 { return 9 }
            }
            {
                idx := 0
                int := &idx
                xs := []int{42}
                if xs[*(int)] != 42 { return 10 }
                if xs[(*int)] != 42 { return 11 }
            }
            return 42
        }
    "#;
    assert_eq!(
        run_jit_i64("parser_bugs_1_to_4_plain_jit", plain_pos_src),
        42
    );

    // 2. BUG-1 spliced closure & deref-call macro controls -> JIT 42.
    let macro_pos_src = r#"
        package main
        fn Inc(x int) int { return x + 1 }
        macro SpliceControls() Ast {
            body := ast_parse_stmt("{ return 42 }")
            p := ast_parse_expr("fp")
            b := ast_splice(body)
            ps := ast_splice(p)
            return ast_parse_stmt("{ f := Inc; fp := &f; if ((fn() int " + b + "))() != 42 { return 1 }; if (((fn() int " + b + ")))() != 42 { return 2 }; if (*" + ps + ")(41) != 42 { return 3 }; if ((*" + ps + "))(41) != 42 { return 4 }; if (*(" + ps + "))(41) != 42 { return 5 } }")
        }
        fn Run() int {
            SpliceControls!()
            return 42
        }
    "#;
    assert_eq!(
        run_jit_i64("parser_bug1_macro_splice_controls", macro_pos_src),
        42
    );

    // 3. E2E Negative Diagnostics (exact E0272-only & zero placeholder leaks across BUG-1, 2, 4).
    let neg_cases: &[(&str, &str, bool)] = &[
        // BUG-1 spliced tuple/ptr TypeConvs
        (
            "e2e_iter10_bug1_a_e0",
            r#"
            package main
            macro Bad() Ast {
                e0 := ast_parse_expr("0")
                return ast_parse_stmt("_ = (A, " + ast_splice(e0) + ")(p)")
            }
            fn Run() int { Bad!(); return 0 }
            "#,
            true,
        ),
        (
            "e2e_iter10_bug1_dbl_a_e0",
            r#"
            package main
            macro Bad() Ast {
                e0 := ast_parse_expr("0")
                return ast_parse_stmt("_ = ((A, " + ast_splice(e0) + "))(p)")
            }
            fn Run() int { Bad!(); return 0 }
            "#,
            true,
        ),
        (
            "e2e_iter10_bug1_box_a_e0",
            r#"
            package main
            macro Bad() Ast {
                e0 := ast_parse_expr("0")
                return ast_parse_stmt("_ = (Box[A], " + ast_splice(e0) + ")(p)")
            }
            fn Run() int { Bad!(); return 0 }
            "#,
            true,
        ),
        (
            "e2e_iter10_bug1_dbl_e0_e1",
            r#"
            package main
            macro Bad() Ast {
                e0 := ast_parse_expr("0")
                e1 := ast_parse_expr("1")
                return ast_parse_stmt("_ = ((" + ast_splice(e0) + ", " + ast_splice(e1) + "))(p)")
            }
            fn Run() int { Bad!(); return 0 }
            "#,
            false,
        ),
        (
            "e2e_iter10_bug1_ptr_a_e0",
            r#"
            package main
            macro Bad() Ast {
                e0 := ast_parse_expr("0")
                return ast_parse_stmt("_ = (*(A, " + ast_splice(e0) + "))(p)")
            }
            fn Run() int { Bad!(); return 0 }
            "#,
            true,
        ),
        // BUG-2 post-clause RHS Stmt splices (exact single E0272, zero blame on valid body!)
        (
            "e2e_iter10_bug2_assign_x42",
            r#"
            package main
            macro Bad() Ast {
                body := ast_parse_stmt("{ break }")
                s := ast_parse_stmt("x := 42")
                return ast_parse_stmt("for " + ast_splice(body) + "; false; _ = " + ast_splice(s))
            }
            fn Run() int { Bad!(); return 0 }
            "#,
            true,
        ),
        (
            "e2e_iter10_bug2_assign_body2",
            r#"
            package main
            macro Bad() Ast {
                body := ast_parse_stmt("{ break }")
                body2 := ast_parse_stmt("{ _ = 2 }")
                return ast_parse_stmt("for " + ast_splice(body) + "; false; _ = " + ast_splice(body2))
            }
            fn Run() int { Bad!(); return 0 }
            "#,
            true,
        ),
        (
            "e2e_iter10_bug2_pluseq_x42",
            r#"
            package main
            macro Bad() Ast {
                body := ast_parse_stmt("{ break }")
                s := ast_parse_stmt("x := 42")
                return ast_parse_stmt("for " + ast_splice(body) + "; false; x += " + ast_splice(s))
            }
            fn Run() int { Bad!(); return 0 }
            "#,
            true,
        ),
        (
            "e2e_iter10_bug2_field_x42",
            r#"
            package main
            macro Bad() Ast {
                body := ast_parse_stmt("{ break }")
                s := ast_parse_stmt("x := 42")
                return ast_parse_stmt("for " + ast_splice(body) + "; false; _ = a." + ast_splice(s))
            }
            fn Run() int { Bad!(); return 0 }
            "#,
            true,
        ),
        // BUG-4 bad member splice suffix consumption (exact single E0272, zero E0110/E0108/E0132!)
        (
            "e2e_iter10_bug4_member_macro_struct",
            r#"
            package main
            macro Bad() Ast {
                s := ast_parse_stmt("x := 42")
                return ast_parse_stmt("y := a." + ast_splice(s) + "!(){X: 1}")
            }
            fn Run() int { Bad!(); return 0 }
            "#,
            true,
        ),
        (
            "e2e_iter10_bug4_member_struct_macro",
            r#"
            package main
            macro Bad() Ast {
                s := ast_parse_stmt("x := 42")
                return ast_parse_stmt("y := a." + ast_splice(s) + "{X: 1}!()")
            }
            fn Run() int { Bad!(); return 0 }
            "#,
            true,
        ),
        (
            "e2e_iter10_bug4_member_gen_method_macro_struct",
            r#"
            package main
            macro Bad() Ast {
                s := ast_parse_stmt("x := 42")
                return ast_parse_stmt("y := a." + ast_splice(s) + "[int](1)!(){X: 1}")
            }
            fn Run() int { Bad!(); return 0 }
            "#,
            true,
        ),
        (
            "e2e_iter10_bug4_member_chained_b_macro_struct",
            r#"
            package main
            macro Bad() Ast {
                s := ast_parse_stmt("x := 42")
                return ast_parse_stmt("y := a." + ast_splice(s) + ".B!(){X: 1}")
            }
            fn Run() int { Bad!(); return 0 }
            "#,
            true,
        ),
        (
            "e2e_iter10_bug4_base_err_empty_targs",
            r#"
            package main
            macro Bad() Ast {
                s := ast_parse_stmt("x := 42")
                return ast_parse_stmt("y := " + ast_splice(s) + ".A[]()!(){X: 1}")
            }
            fn Run() int { Bad!(); return 0 }
            "#,
            true,
        ),
    ];

    for &(label, src, exact_single) in neg_cases {
        let res = mink_driver::check_source(&format!("{label}.mink"), src);
        let codes: Vec<_> = res
            .diagnostics
            .iter()
            .filter_map(|d| d.code.as_deref())
            .collect();
        if exact_single {
            assert_eq!(
                codes,
                vec!["E0272"],
                "case `{label}` expected exact [\"E0272\"], got {codes:?}:\n{}",
                res.render_diagnostics_plain()
            );
        } else {
            assert!(
                !codes.is_empty() && codes.iter().all(|&c| c == "E0272"),
                "case `{label}` expected E0272-only, got {codes:?}:\n{}",
                res.render_diagnostics_plain()
            );
        }
        assert!(
            res.diagnostics.iter().all(|d| {
                !d.message.contains("__mink_ast_splice_")
                    && d.labels
                        .iter()
                        .all(|lbl| !lbl.message.contains("__mink_ast_splice_"))
                    && d.help
                        .as_deref()
                        .is_none_or(|h| !h.contains("__mink_ast_splice_"))
            }),
            "case `{label}` leaked placeholder:\n{}",
            res.render_diagnostics_plain()
        );
    }
}

#[test]
fn regression_m4a_iter11_bfs_wave_no_skip_and_field_order_parity() {
    // 1. REV1-ITER10-F1 `CE_D`: NominalBody at depth 1 behind 2-way `Poly1` (assoc-projected).
    let rev1_ce_d = r#"
        package main
        type Box[T] struct { V T }
        type Wrap[T] struct { V T }
        type Id interface { type Out }
        impl[T] Id for T { type Out = T }
        type Mark interface {
            type Tag
            fn M(self)
        }
        impl Mark for int { type Tag = int; fn M(self) {} }
        impl[T] Mark for Wrap[T] { type Tag = int; fn M(self) {} }
        impl[T] Mark for Box[Box[T]] { type Tag = int; fn M(self) {} }
        impl[T] Mark for Box[Wrap[T]] { type Tag = int; fn M(self) {} }
        impl Mark for Box[int] { type Tag = Ast; fn M(self) {} }
        type NeedMark[T Mark] struct { V T }
        type Wrapper[T Id] struct { Inner NeedMark[T.Out] }
        type Poly1[T Id] struct {
            A *Poly1[Box[T.Out]]
            B *Poly1[Wrap[T.Out]]
            Check *Wrapper[T.Out]
        }
        fn CtUse(x *Poly1[int]) int { _ = x; return 0 }
        macro Keep(x Ast) Ast { return x }
        fn Run() int { return Keep!(42) }
    "#;
    assert_eq!(run_jit_i64("rev1_ce_d_nominal_body_depth1", rev1_ce_d), 42);

    // 2. REV1-ITER10-F1 `CE_E`: ImplExpand/ImplAssocs at depth 1 behind 2-way `Poly1`.
    let rev1_ce_e = r#"
        package main
        type Box[T] struct { V T }
        type Wrap[T] struct { V T }
        type Id interface { type Out }
        impl[T] Id for T { type Out = T }
        type Mark interface { type Tag }
        impl Mark for int { type Tag = Ast }
        impl[T] Mark for Box[T] { type Tag = int }
        impl[T] Mark for Wrap[T] { type Tag = int }
        type NeedMark[T Mark] struct { V T }
        type Outer interface { type Aux }
        impl Outer for int { type Aux = int }
        impl[T] Outer for Wrap[T] { type Aux = int }
        impl[T Id] Outer for Box[T] { type Aux = NeedMark[T.Out] }
        type NeedOuter[T Outer] struct { V T }
        type Poly1[T Id] struct {
            A *Poly1[Box[T.Out]]
            B *Poly1[Wrap[T.Out]]
            Check *NeedOuter[T.Out]
        }
        fn CtUse(x *Poly1[int]) int { _ = x; return 0 }
        macro Keep(x Ast) Ast { return x }
        fn Run() int { return Keep!(42) }
    "#;
    assert_eq!(run_jit_i64("rev1_ce_e_impl_expand_depth1", rev1_ce_e), 42);

    // 3. REV2 Repro A (`NominalBody`) & Repro B (`ImplExpand`) — BOTH field orders (`A;B;C` & `C;A;B`).
    for (suffix, fields) in [
        (
            "c_last",
            "A *Poly1[T.NextA]; B *Poly1[T.NextB]; C *CheckOut[T]",
        ),
        (
            "c_first",
            "C *CheckOut[T]; A *Poly1[T.NextA]; B *Poly1[T.NextB]",
        ),
    ] {
        let rev2_a = format!(
            r#"
            package main
            type Mark interface {{ type Tag }}
            type Step interface {{ type NextA; type NextB; type Out }}
            type Box[T] struct {{ V T }}
            type Wrap[T] struct {{ V T }}
            type Box1[T] struct {{ V T }}
            type Tag0 struct {{}}
            type Tag1 struct {{}}
            type TagOk struct {{}}
            type CtOnlyTarget struct {{}}
            impl Mark for int {{ type Tag = int }}
            impl Mark for CtOnlyTarget {{ type Tag = Ast }}
            impl Step for Tag0 {{ type NextA = Box1[Tag1]; type NextB = TagOk; type Out = int }}
            impl Step for Box1[Tag1] {{ type NextA = Box[Box[TagOk]]; type NextB = Wrap[Box[TagOk]]; type Out = CtOnlyTarget }}
            impl Step for TagOk {{ type NextA = Box[TagOk]; type NextB = Wrap[TagOk]; type Out = int }}
            impl[T] Step for Box[T] {{ type NextA = Box[Box[T]]; type NextB = Wrap[Box[T]]; type Out = int }}
            impl[T] Step for Wrap[T] {{ type NextA = Box[Wrap[T]]; type NextB = Wrap[Wrap[T]]; type Out = int }}
            type NeedMark[T Mark] struct {{ V T }}
            type CheckOut[T Step] struct {{ X NeedMark[T.Out] }}
            type Poly1[T Step] struct {{ {fields} }}
            fn CtHelper(p *Poly1[Tag0]) int {{ _ = p; return 0 }}
            macro Keep(x Ast) Ast {{ return x }}
            fn Run() int {{ return Keep!(42) }}
            "#
        );
        assert_eq!(run_jit_i64(&format!("rev2_repro_a_{suffix}"), &rev2_a), 42);
    }

    for (suffix, fields) in [
        (
            "c_last",
            "A *Poly1[T.NextA]; B *Poly1[T.NextB]; C *NeedMark[Wrap2[T]]",
        ),
        (
            "c_first",
            "C *NeedMark[Wrap2[T]]; A *Poly1[T.NextA]; B *Poly1[T.NextB]",
        ),
    ] {
        let rev2_b = format!(
            r#"
            package main
            type Mark interface {{ type Tag }}
            type SubMark interface {{ type Tag }}
            type Step interface {{ type NextA; type NextB; type Leaf }}
            type Box[T] struct {{ V T }}
            type Wrap[T] struct {{ V T }}
            type Box1[T] struct {{ V T }}
            type Wrap2[T] struct {{ V T }}
            type Tag0 struct {{}}
            type Tag1 struct {{}}
            type TagOk struct {{}}
            type CtLeaf struct {{}}
            impl SubMark for int {{ type Tag = int }}
            impl SubMark for CtLeaf {{ type Tag = Ast }}
            type NeedSub[T SubMark] struct {{ V T }}
            impl[U Step] Mark for Wrap2[U] {{ type Tag = NeedSub[U.Leaf] }}
            impl Step for Tag0 {{ type NextA = Box1[Tag1]; type NextB = TagOk; type Leaf = int }}
            impl Step for Box1[Tag1] {{ type NextA = Box[Box[TagOk]]; type NextB = Wrap[Box[TagOk]]; type Leaf = CtLeaf }}
            impl Step for TagOk {{ type NextA = Box[TagOk]; type NextB = Wrap[TagOk]; type Leaf = int }}
            impl[T] Step for Box[T] {{ type NextA = Box[Box[T]]; type NextB = Wrap[Box[T]]; type Leaf = int }}
            impl[T] Step for Wrap[T] {{ type NextA = Box[Wrap[T]]; type NextB = Wrap[Wrap[T]]; type Leaf = int }}
            type NeedMark[T Mark] struct {{ V T }}
            type Poly1[T Step] struct {{ {fields} }}
            fn CtHelper(p *Poly1[Tag0]) int {{ _ = p; return 0 }}
            macro Keep(x Ast) Ast {{ return x }}
            fn Run() int {{ return Keep!(42) }}
            "#
        );
        assert_eq!(run_jit_i64(&format!("rev2_repro_b_{suffix}"), &rev2_b), 42);
    }

    // 4. CHAL2 `B1` (`NominalBody`), `B3` (`ImplAssocs`), `B3_impl_proofs` (`ImplProofs`).
    let chal2_b1 = r#"
        package main
        type Box[T] struct { V T }
        type Pair[T] struct { A T; B T }
        type Wrap[T] struct { V T }
        type NeedRec interface { type Payload }
        impl NeedRec for int { type Payload = int }
        impl[T] NeedRec for Box[T] { type Payload = Wrap[T] }
        impl[T] NeedRec for Pair[T] { type Payload = int }
        type Mark interface { type Tag }
        impl Mark for int { type Tag = int }
        impl Mark for Wrap[int] { type Tag = Ast }
        impl[U] Mark for Wrap[Box[U]] { type Tag = int }
        impl[U] Mark for Wrap[Pair[U]] { type Tag = int }
        type NeedMark[T Mark] struct { V T }
        type BadWrap[T NeedRec] struct { M NeedMark[T.Payload] }
        type Poly[T NeedRec] struct {
            A *Poly[Box[T]]
            B *Poly[Pair[T]]
            C *BadWrap[T]
        }
        fn CtUse(p *Poly[int]) int { _ = p; return 0 }
        macro Keep(x Ast) Ast { return x }
        fn Run() int { return Keep!(42) }
    "#;
    assert_eq!(run_jit_i64("chal2_b1_nominal_body", chal2_b1), 42);

    let chal2_b3_assocs = r#"
        package main
        type Box[T] struct { V T }
        type Pair[T] struct { A T; B T }
        type Wrap[T] struct { V T }
        type NeedRec interface { type Payload }
        impl NeedRec for int { type Payload = int }
        impl[T] NeedRec for Box[T] { type Payload = Wrap[T] }
        impl[T] NeedRec for Pair[T] { type Payload = int }
        type CtOnly interface { type K }
        impl CtOnly for int { type K = Ast }
        impl[U] CtOnly for Box[U] { type K = int }
        impl[U] CtOnly for Pair[U] { type K = int }
        type NeedCt[T CtOnly] struct { V T }
        type Inner interface { type Sub }
        impl Inner for int { type Sub = int }
        impl[U] Inner for Box[U] { type Sub = Box[U] }
        impl[U] Inner for Pair[U] { type Sub = Pair[U] }
        type Mark interface { type Tag }
        impl Mark for int { type Tag = int }
        impl[U Inner] Mark for Wrap[U] { type Tag = NeedCt[U.Sub] }
        type NeedMark[T Mark] struct { V T }
        type Poly[T NeedRec] struct {
            A *Poly[Box[T]]
            B *Poly[Pair[T]]
            C NeedMark[T.Payload]
        }
        fn CtUse(p *Poly[int]) int { _ = p; return 0 }
        macro Keep(x Ast) Ast { return x }
        fn Run() int { return Keep!(42) }
    "#;
    assert_eq!(run_jit_i64("chal2_b3_impl_assocs", chal2_b3_assocs), 42);

    let chal2_b3_proofs = r#"
        package main
        type Box[T] struct { V T }
        type Pair[T] struct { A T; B T }
        type Wrap[T] struct { V T }
        type NeedRec interface { type Payload }
        impl NeedRec for int { type Payload = int }
        impl[T] NeedRec for Box[T] { type Payload = Wrap[T] }
        impl[T] NeedRec for Pair[T] { type Payload = int }
        type CtOnly interface { type K }
        impl CtOnly for int { type K = Ast }
        impl[U] CtOnly for Box[U] { type K = int }
        impl[U] CtOnly for Pair[U] { type K = int }
        type PhCt[T CtOnly] = int
        type Inner interface { type Sub }
        impl Inner for int { type Sub = int }
        impl[U] Inner for Box[U] { type Sub = Box[U] }
        impl[U] Inner for Pair[U] { type Sub = Pair[U] }
        type Mark interface { type Tag }
        impl Mark for int { type Tag = int }
        impl[U Inner] Mark for Wrap[U] { type Tag = PhCt[U.Sub] }
        type NeedMark[T Mark] struct { V T }
        type Poly[T NeedRec] struct {
            A *Poly[Box[T]]
            B *Poly[Pair[T]]
            C NeedMark[T.Payload]
        }
        fn CtUse(p *Poly[int]) int { _ = p; return 0 }
        macro Keep(x Ast) Ast { return x }
        fn Run() int { return Keep!(42) }
    "#;
    assert_eq!(run_jit_i64("chal2_b3_impl_proofs", chal2_b3_proofs), 42);

    // 5. Trap 1 parity: 1-way finite 10-step `Poly1` with sibling 2-way `BinPoly` MUST NOT stop
    //    `Poly1`'s own waves after `BinPoly` exhausts `Poly1.subtree_growing_reentries == 512`!
    let mut poly1_with_sibling_binpoly = String::from(
        r#"
        package main
        type Producer interface { type Out }
        type Mark interface { type Tag }
        type CtLeaf struct {}
        type RtWrapper struct {}
        impl Producer for RtWrapper { type Out = CtLeaf }
        impl Mark for CtLeaf { type Tag = Ast }
        type NeedMark[T Mark] struct { V T }
        type Holder[T Producer] struct { W NeedMark[T.Out] }

        type Box[T] struct { V T }
        type Wrap[T] struct { V T }
        type Step interface { type Next; type Payload }
        type St0 struct {}
        impl Step for St0 { type Next = St0; type Payload = Holder[RtWrapper] }
        impl[T Step] Step for Box[T] { type Next = Box[T.Next]; type Payload = T.Payload }
        impl[T Step] Step for Wrap[T] { type Next = Wrap[T.Next]; type Payload = int }
        "#,
    );
    for i in 1..=10 {
        poly1_with_sibling_binpoly.push_str(&format!(
            "type St{i} struct {{}}\nimpl Step for St{i} {{ type Next = Box[St{}]; type Payload = int }}\n",
            i - 1
        ));
    }
    poly1_with_sibling_binpoly.push_str(
        r#"
        type BinPoly[T Step] struct { A *BinPoly[Box[T]]; B *BinPoly[Wrap[T]]; Dummy T.Payload }
        type Poly1[T Step] struct {
            A *Poly1[T.Next]
            B *BinPoly[T]
            P T.Payload
        }
        fn CtUse(x *Poly1[St10]) int { _ = x; return 0 }
        macro Keep(x Ast) Ast { return x }
        fn Run() int { return Keep!(42) }
        "#,
    );
    assert_eq!(
        run_jit_i64(
            "poly1_1way_wave10_with_sibling_binpoly",
            &poly1_with_sibling_binpoly
        ),
        42
    );

    // 6. Trap 2 parity: `Frame::Wave` invalidation between growing Wave 1 (exhausting
    //    `Outer.subtree_growing == 512` and capping `BinFail[int]`) and non-growing Wave 2
    //    (`Outer[int]`, where `BinFail[int]` MUST get its full 256 budget and fail at depth 2!).
    let wave1_grow_wave2_nongrow = r#"
        package main
        type Box[T] struct { V T }
        type Wrap[T] struct { V T }
        type Tag interface { type Out }
        impl Tag for int { type Out = int }
        impl[T Tag] Tag for Box[T] { type Out = Box[T.Out] }
        impl[T Tag] Tag for Wrap[T] { type Out = Wrap[T.Out] }

        type FailIface interface { type K }
        impl FailIface for int { type K = int }
        impl FailIface for Box[int] { type K = int }
        impl FailIface for Wrap[int] { type K = int }
        impl FailIface for Box[Box[int]] { type K = Ast }
        impl[T] FailIface for Box[Wrap[T]] { type K = int }
        impl[T] FailIface for Wrap[Box[T]] { type K = int }
        impl[T] FailIface for Wrap[Wrap[T]] { type K = int }
        impl[T] FailIface for Box[Box[Box[T]]] { type K = int }
        impl[T] FailIface for Box[Box[Wrap[T]]] { type K = int }
        type NeedFail[T FailIface] struct { V T }

        type BinOk[T Tag] struct { A *BinOk[Box[T]]; B *BinOk[Wrap[T]]; D T.Out }
        type BinFail[T Tag] struct { A *BinFail[Box[T]]; B *BinFail[Wrap[T]]; N NeedFail[T.Out] }

        type OuterStep interface { type Next1; type Next2; type RunOk1; type RunOk2; type RunFail }
        impl OuterStep for Box[int] {
            type Next1 = Box[Box[int]]
            type Next2 = int
            type RunOk1 = int
            type RunOk2 = int
            type RunFail = int
        }
        impl OuterStep for Box[Box[int]] {
            type Next1 = Box[int]
            type Next2 = Box[int]
            type RunOk1 = *BinOk[int]
            type RunOk2 = *BinOk[Box[int]]
            type RunFail = *BinFail[int]
        }
        impl OuterStep for int {
            type Next1 = int
            type Next2 = int
            type RunOk1 = int
            type RunOk2 = int
            type RunFail = *BinFail[int]
        }
        type Outer[T OuterStep] struct {
            N1 *Outer[T.Next1]
            N2 *Outer[T.Next2]
            O1 T.RunOk1
            O2 T.RunOk2
            F T.RunFail
        }
        fn CtUse(x *Outer[Box[int]]) int { _ = x; return 0 }
        macro Keep(x Ast) Ast { return x }
        fn Run() int { return Keep!(42) }
    "#;
    assert_eq!(
        run_jit_i64(
            "wave1_grow_wave2_nongrow_no_local_done_poison",
            wave1_grow_wave2_nongrow
        ),
        42
    );
}

#[test]
fn regression_m4a_iter11_reentry_impl_depth_cap_parity() {
    // 1. CHAL2 `A1_e0276`: Direct-`Ast` macro helper using recursive `Poly[T NeedRec]` MUST strip.
    let a1_e0276 = r#"
        package main
        type Box[T] struct { V T }
        type NeedRec interface {}
        impl NeedRec for int {}
        impl[T NeedRec] NeedRec for Box[T] {}
        type Poly[T NeedRec] struct { Next *Poly[Box[T]] }
        fn CtHelper(p *Poly[int], x Ast) Ast { _ = p; _ = x; return ast_parse_expr("42") }
        macro Keep(x Ast) Ast { return x }
        fn Run() int { return Keep!(42) }
    "#;
    assert_eq!(run_jit_i64("chal2_a1_e0276", a1_e0276), 42);

    // 2. CHAL2 `A2_indirect`: Indirect CT helper using `Poly[T NeedRec]` MUST strip cleanly.
    let a2_indirect = r#"
        package main
        type Box[T] struct { V T }
        type NeedRec interface {}
        impl NeedRec for int {}
        impl[T NeedRec] NeedRec for Box[T] {}
        type Mark interface { type Tag }
        type CtLeaf struct {}
        impl Mark for CtLeaf { type Tag = Ast }
        type NeedMark[T Mark] struct { V T }
        type Poly[T NeedRec] struct {
            Next *Poly[Box[T]]
            M NeedMark[CtLeaf]
        }
        fn CtUse(p *Poly[int]) int { _ = p; return 0 }
        macro Keep(x Ast) Ast { return x }
        fn Run() int { return Keep!(42) }
    "#;
    assert_eq!(run_jit_i64("chal2_a2_indirect", a2_indirect), 42);

    // 3. CHAL2 `A3_fn`: Valid runtime `fn RtHelper` MUST NOT be falsely stripped in Step 5!
    let a3_fn = r#"
        package main
        type Box[T] struct { V T }
        type NeedRec interface {}
        impl NeedRec for int {}
        impl[T NeedRec] NeedRec for Box[T] {}
        type Poly[T NeedRec] struct { Next *Poly[Box[T]] }
        type CtTag struct {}
        type Gate interface { type Inner }
        impl Gate for CtTag { type Inner = int }
        impl Gate for int { type Inner = *Poly[int] }
        type InnerOf[T Gate] = T.Inner
        type Item struct {}
        type CtIface interface { type Out; type K }
        type RtIface interface { type Out }
        impl CtIface for Item { type Out = CtTag; type K = Ast }
        impl RtIface for Item { type Out = int }
        fn RtHelper(p Option[InnerOf[Item.Out]]) int { _ = p; return 42 }
        macro Keep(x Ast) Ast { return x }
        fn Run() int { return RtHelper(None) + Keep!(0) }
    "#;
    assert_eq!(run_jit_i64("chal2_a3_fn", a3_fn), 42);

    // 4. Trap 3 sibling: Depth-64 assoc substitution overflow during speculative re-entry MUST NOT
    //    falsely fail `Poly[int]`.
    let a1_assoc_depth64 = r#"
        package main
        type Box[T] struct { V T }
        type Step interface { type Out }
        impl Step for int { type Out = int }
        impl[T Step] Step for Box[T] { type Out = T.Out }
        type Poly[T Step] struct { Next *Poly[Box[T]]; V T.Out }
        fn CtHelper(p *Poly[int], x Ast) Ast { _ = p; _ = x; return ast_parse_expr("42") }
        macro Keep(x Ast) Ast { return x }
        fn Run() int { return Keep!(42) }
    "#;
    assert_eq!(
        run_jit_i64("a1_sibling_assoc_depth64", a1_assoc_depth64),
        42
    );

    // 5. Negative controls: genuine missing impl at Wave 0 MUST still fail (`E0256`), and genuine
    //    missing impl at Wave 1 MUST still strip `CtUse` cleanly!
    let missing_wave0 = r#"
        package main
        type Box[T] struct { V T }
        type NeedRec interface {}
        impl NeedRec for int {}
        impl[T NeedRec] NeedRec for Box[T] {}
        type Poly[T NeedRec] struct { Next *Poly[Box[T]] }
        fn Bad(p *Poly[string]) int { _ = p; return 0 }
        macro Keep(x Ast) Ast { return x }
        fn Run() int { return Keep!(42) }
    "#;
    let (codes, rendered) = diag_codes("missing_wave0_e0256", missing_wave0);
    assert!(
        codes.contains(&"E0256".to_owned()),
        "missing impl at Wave 0 must still fail with E0256, got {codes:?}:\n{rendered}"
    );

    let missing_wave1_ct = r#"
        package main
        type Box[T] struct { V T }
        type NeedRec interface { type Out }
        impl NeedRec for int { type Out = int }
        impl[T NeedRec] NeedRec for Box[T] { type Out = Box[T.Out] }
        type Mark interface { type Tag }
        impl Mark for int { type Tag = int }
        impl Mark for Box[int] { type Tag = Ast }
        impl[T] Mark for Box[Box[T]] { type Tag = int }
        type NeedMark[T Mark] struct { V T }
        type Poly[T NeedRec] struct { Next *Poly[Box[T]]; M NeedMark[T.Out] }
        fn CtUse(p *Poly[int]) int { _ = p; return 0 }
        macro Keep(x Ast) Ast { return x }
        fn Run() int { return Keep!(42) }
    "#;
    assert_eq!(run_jit_i64("missing_wave1_ct_strips", missing_wave1_ct), 42);

    // 6. Universal blanket impl soundness controls (failing const-assoc & parametric CT assoc MUST
    //    NOT be falsely fast-pathed!).
    let blanket_failing_const_assoc = r#"
        package main
        type Box[T] struct { V T }
        type Bad interface { type K }
        impl Bad for int { type K = Ast }
        type NeedBad[T Bad] struct { V T }
        type Mark interface { type Tag }
        impl[T] Mark for T { type Tag = NeedBad[int] }
        type Poly[T Mark] struct { A *Poly[Box[T]]; G T.Tag }
        fn CtUse(p *Poly[int]) int { _ = p; return 0 }
        macro Keep(x Ast) Ast { return x }
        fn Run() int { return Keep!(42) }
    "#;
    assert_eq!(
        run_jit_i64("blanket_failing_const_assoc", blanket_failing_const_assoc),
        42
    );

    let blanket_parametric_ct_assoc = r#"
        package main
        type Box[T] struct { V T }
        type Bad interface { type K }
        impl Bad for int { type K = int }
        impl Bad for Box[int] { type K = Ast }
        impl[T] Bad for Box[Box[T]] { type K = int }
        type NeedBad[T Bad] struct { V T }
        type Mark interface { type Tag }
        impl[T] Mark for T { type Tag = T }
        type Poly[T Mark] struct { A *Poly[Box[T]]; G NeedBad[T.Tag] }
        fn CtUse(p *Poly[int]) int { _ = p; return 0 }
        macro Keep(x Ast) Ast { return x }
        fn Run() int { return Keep!(42) }
    "#;
    assert_eq!(
        run_jit_i64("blanket_parametric_ct_assoc", blanket_parametric_ct_assoc),
        42
    );
}

#[test]
fn regression_m4a_iter11_verify_ct_candidates_topologies_6a_to_6h() {
    let assert_ct_and_control = |label: &str, tmpl: &str| {
        let ctrl = tmpl.replace("__CT__", "int");
        assert_eq!(
            run_jit_i64(&format!("{label}_ctrl"), &ctrl),
            42,
            "non-macro control failed for `{label}`"
        );
        let ct = tmpl.replace("__CT__", "Ast");
        assert_eq!(
            run_jit_i64(&format!("{label}_ct"), &ct),
            42,
            "macro stripping failed for `{label}`"
        );
    };

    // 1. Topology 6A: `Ct1 <-> Ct2` mutual healing + independent unconditional `Ct3` + single
    //    runtime victim `SubA1` embedding `Super1 + Super3`.
    let topo_6a = r#"
        package main
        type Mark interface { type Tag }
        type NeedMark[T Mark] struct { V T }
        type CtTarget struct {}
        type RtTarget struct {}
        impl Mark for CtTarget { type Tag = __CT__ }
        impl Mark for RtTarget { type Tag = int }

        type Box1 struct {}
        type Box2 struct {}
        type Ct1 interface { type Out; type Check1 }
        type Rt1 interface { type Out }
        type Ct2 interface { type Out; type Check2 }
        type Rt2 interface { type Out }
        impl Ct1 for Box1 { type Out = CtTarget; type Check1 = NeedMark[Box2.Out] }
        impl Rt1 for Box1 { type Out = RtTarget }
        impl Ct2 for Box2 { type Out = CtTarget; type Check2 = NeedMark[Box1.Out] }
        impl Rt2 for Box2 { type Out = RtTarget }

        type CtWitness interface { type W }
        type WLeaf struct {}
        impl CtWitness for WLeaf { type W = __CT__ }
        type NeedWitness[T CtWitness] struct { V T }
        type Box3 struct {}
        type CtTarget3 struct {}
        type RtTarget3 struct {}
        type Ct3 interface { type Out; type Check3 }
        type Rt3 interface { type Out }
        impl Ct3 for Box3 { type Out = CtTarget3; type Check3 = NeedWitness[WLeaf] }
        impl Rt3 for Box3 { type Out = RtTarget3 }

        type RtFinal struct {}
        type Carrier1 interface { type Val }
        type Other1 struct {}
        impl Carrier1 for Other1 { type Val = Box1.Out }
        type Bridge interface { type Dst }
        impl Bridge for CtTarget { type Dst = CtTarget }
        impl Bridge for RtTarget { type Dst = RtFinal }
        impl Bridge for CtTarget3 { type Dst = CtTarget3 }
        impl Bridge for RtTarget3 { type Dst = RtFinal }
        type ValOf1[T Carrier1] = T.Val
        type DstOf[T Bridge] = T.Dst

        type Carrier3 interface { type Val }
        type Other3 struct {}
        impl Carrier3 for Other3 { type Val = Box3.Out }
        type ValOf3[T Carrier3] = T.Val

        type Super1 interface { type S1 }
        type Super3 interface { type S3 }
        impl Super1 for RtFinal { type S1 = __CT__ }
        impl Super1 for DstOf[ValOf1[Other1]] { type S1 = int }
        impl Super3 for RtFinal { type S3 = __CT__ }
        impl Super3 for DstOf[ValOf3[Other3]] { type S3 = int }

        type SubA1 interface { Super1; Super3; type X }
        type SubB1 interface { type X }
        impl SubA1 for RtFinal { type X = int }
        impl SubB1 for RtFinal { type X = bool }

        fn UseSubA1(x RtFinal.X) int { return x }
        macro Keep(x Ast) Ast { return x }
        fn Run() int { return UseSubA1(Keep!(42)) }
    "#;
    assert_ct_and_control("topo_6a", topo_6a);

    // 1b. Topology 6A caller-less library (no `UseSubA1` / `Run`): Phase 3C `must_strip ∪ healers`
    //     MUST still preserve `impl SubA1 for RtFinal` in the expanded AST with 0 errors!
    let topo_6a_lib = topo_6a
        .replace("__CT__", "Ast")
        .replace("fn UseSubA1(x RtFinal.X) int { return x }", "")
        .replace(
            "fn Run() int { return UseSubA1(Keep!(42)) }",
            "fn Run() int { return Keep!(42) }",
        );
    let lib_out = mink_driver::check_source("topo_6a_lib.mink", &topo_6a_lib);
    assert!(
        !lib_out.diagnostics.has_errors(),
        "topo_6a_lib failed:\n{}",
        lib_out.render_diagnostics_plain()
    );
    let lib_ast = lib_out.format_ast();
    assert!(
        lib_ast.contains("Impl SubA1 for RtFinal")
            && !lib_ast.contains("Impl Ct1 for Box1")
            && !lib_ast.contains("Impl Ct2 for Box2")
            && !lib_ast.contains("Impl Ct3 for Box3"),
        "topo_6a_lib unexpected stripped/preserved impls:\n{lib_ast}"
    );

    // 2. Topology 6A-mutual: `Ct1 <-> Ct2` + unconditional `Ct3` + mutual victims `SubA1 <-> SubA2`
    //    (proves Stage 2 directed reverse-poison `must_strip` isolates `{Ct3}`, NOT `SubA1`/`SubA2`).
    let topo_6a_mutual = r#"
        package main
        type Mark interface { type Tag }
        type NeedMark[T Mark] struct { V T }
        type CtTarget struct {}
        type RtTarget struct {}
        impl Mark for CtTarget { type Tag = __CT__ }
        impl Mark for RtTarget { type Tag = int }

        type IsInt interface {}
        impl IsInt for int {}
        type NeedInt[T IsInt] struct { V T }

        type Box1 struct {}
        type Box2 struct {}
        type Ct1 interface { type Out; type Check1 }
        type Rt1 interface { type Out }
        type Ct2 interface { type Out; type Check2 }
        type Rt2 interface { type Out }
        impl Ct1 for Box1 { type Out = CtTarget; type Check1 = NeedMark[Box2.Out] }
        impl Rt1 for Box1 { type Out = RtTarget }
        impl Ct2 for Box2 { type Out = CtTarget; type Check2 = NeedMark[Box1.Out] }
        impl Rt2 for Box2 { type Out = RtTarget }

        type CtWitness interface { type W }
        type WLeaf struct {}
        impl CtWitness for WLeaf { type W = __CT__ }
        type NeedWitness[T CtWitness] struct { V T }
        type Box3 struct {}
        type CtTarget3 struct {}
        type RtTarget3 struct {}
        type Ct3 interface { type Out; type Check3 }
        type Rt3 interface { type Out }
        impl Ct3 for Box3 { type Out = CtTarget3; type Check3 = NeedWitness[WLeaf] }
        impl Rt3 for Box3 { type Out = RtTarget3 }

        type RtFinal struct {}
        type Bridge interface { type Dst }
        impl Bridge for CtTarget { type Dst = CtTarget }
        impl Bridge for RtTarget { type Dst = RtFinal }
        impl Bridge for CtTarget3 { type Dst = CtTarget3 }
        impl Bridge for RtTarget3 { type Dst = RtFinal }
        type Carrier1 interface { type Val }
        type Other1 struct {}
        impl Carrier1 for Other1 { type Val = Box1.Out }
        type Carrier3 interface { type Val }
        type Other3 struct {}
        impl Carrier3 for Other3 { type Val = Box3.Out }
        type ValOf1[T Carrier1] = T.Val
        type ValOf3[T Carrier3] = T.Val
        type DstOf[T Bridge] = T.Dst

        type Super1 interface { type S1 }
        type Super3 interface { type S3 }
        impl Super1 for RtFinal { type S1 = __CT__ }
        impl Super1 for DstOf[ValOf1[Other1]] { type S1 = int }
        impl Super3 for RtFinal { type S3 = __CT__ }
        impl Super3 for DstOf[ValOf3[Other3]] { type S3 = int }

        type SubA1 interface { Super1; Super3; type X; type C1 }
        type SubA2 interface { Super1; Super3; type Y; type C2 }
        type SubB1 interface { type X }
        type SubB2 interface { type Y }
        impl SubA1 for RtFinal { type X = int; type C1 = NeedInt[RtFinal.Y] }
        impl SubA2 for RtFinal { type Y = int; type C2 = NeedInt[RtFinal.X] }
        impl SubB1 for RtFinal { type X = bool }
        impl SubB2 for RtFinal { type Y = bool }

        fn UseXY(x RtFinal.X, y RtFinal.Y) int { return x + y }
        macro Keep(x Ast) Ast { return x }
        fn Run() int { return UseXY(Keep!(20), 22) }
    "#;
    assert_ct_and_control("topo_6a_mutual", topo_6a_mutual);

    // 3. Topology 6B-lethal (forward AND reversed declaration order):
    //    `Ct1 <-> Ct2` + `CtWeird` (healed by `SubA`) + `SubA` embedding `Super1 + SuperW`.
    let make_topo_6b_lethal = |rev_order: bool, extra_fn: &str, suba_extra_method: &str| {
        let ct_weird_block = r#"
            impl CtWeird for BoxW { type Out = CtTargetW; type CheckW = NeedMark[RtFinal.Y] }
            impl RtWeird for BoxW { type Out = RtTargetW }
        "#;
        let sub_a_block = format!(
            r#"
            impl SubA for RtFinal {{ type X = int; type Y = CtVal; {suba_extra_method} }}
            impl SubB for RtFinal {{ type X = bool; type Y = int }}
            "#
        );
        let (first, second) = if rev_order {
            (ct_weird_block, sub_a_block.as_str())
        } else {
            (sub_a_block.as_str(), ct_weird_block)
        };
        let suba_iface_extra = if suba_extra_method.is_empty() {
            ""
        } else {
            "fn Bad(*self) int;"
        };
        format!(
            r#"
            package main
            type Mark interface {{ type Tag }}
            type NeedMark[T Mark] struct {{ V T }}
            type CtTarget struct {{}}
            type RtTarget struct {{}}
            type CtVal struct {{}}
            impl Mark for CtTarget {{ type Tag = __CT__ }}
            impl Mark for CtVal {{ type Tag = __CT__ }}
            impl Mark for RtTarget {{ type Tag = int }}
            impl Mark for int {{ type Tag = int }}

            type Box1 struct {{}}
            type Box2 struct {{}}
            type BoxW struct {{}}
            type Ct1 interface {{ type Out; type Check1 }}
            type Rt1 interface {{ type Out }}
            type Ct2 interface {{ type Out; type Check2 }}
            type Rt2 interface {{ type Out }}
            type CtTargetW struct {{}}
            type RtTargetW struct {{}}
            type CtWeird interface {{ type Out; type CheckW }}
            type RtWeird interface {{ type Out }}
            impl Ct1 for Box1 {{ type Out = CtTarget; type Check1 = NeedMark[Box2.Out] }}
            impl Rt1 for Box1 {{ type Out = RtTarget }}
            impl Ct2 for Box2 {{ type Out = CtTarget; type Check2 = NeedMark[Box1.Out] }}
            impl Rt2 for Box2 {{ type Out = RtTarget }}

            type RtFinal struct {{}}
            type Bridge interface {{ type Dst }}
            impl Bridge for CtTarget {{ type Dst = CtTarget }}
            impl Bridge for RtTarget {{ type Dst = RtFinal }}
            impl Bridge for CtTargetW {{ type Dst = CtTargetW }}
            impl Bridge for RtTargetW {{ type Dst = RtFinal }}
            type Carrier1 interface {{ type Val }}
            type Other1 struct {{}}
            impl Carrier1 for Other1 {{ type Val = Box1.Out }}
            type CarrierW interface {{ type Val }}
            type OtherW struct {{}}
            impl CarrierW for OtherW {{ type Val = BoxW.Out }}
            type ValOf1[T Carrier1] = T.Val
            type ValOfW[T CarrierW] = T.Val
            type DstOf[T Bridge] = T.Dst

            type Super1 interface {{ type S1 }}
            type SuperW interface {{ type SW }}
            impl Super1 for RtFinal {{ type S1 = __CT__ }}
            impl Super1 for DstOf[ValOf1[Other1]] {{ type S1 = int }}
            impl SuperW for RtFinal {{ type SW = __CT__ }}
            impl SuperW for DstOf[ValOfW[OtherW]] {{ type SW = int }}

            type SubA interface {{ Super1; SuperW; type X; type Y; {suba_iface_extra} }}
            type SubB interface {{ type X; type Y }}
            {first}
            {second}

            {extra_fn}
            fn UseSubA(x RtFinal.X) int {{ return x }}
            macro Keep(x Ast) Ast {{ return x }}
            fn Run() int {{ return UseSubA(Keep!(42)) }}
            "#
        )
    };
    assert_ct_and_control("topo_6b_lethal_fwd", &make_topo_6b_lethal(false, "", ""));
    assert_ct_and_control("topo_6b_lethal_rev", &make_topo_6b_lethal(true, "", ""));

    // 4. Topology 6B-PURE (World A vs World B' — byte-identical decl headers, opposite fixed points
    //    decided strictly by runtime `mink_sema::check_package`!).
    let topo_6b_pure_headers = r#"
        package main
        type Mark interface { type Tag }
        type NeedMark[T Mark] struct { V T }
        type CtVal struct {}
        type CtTargetW struct {}
        type RtTargetW struct {}
        impl Mark for CtVal { type Tag = __CT__ }
        impl Mark for int { type Tag = int }

        type BoxW struct {}
        type CtWeird interface { type Out; type CheckW }
        type RtWeird interface { type Out }
        type RtFinal struct {}
        type Bridge interface { type Dst }
        impl Bridge for CtTargetW { type Dst = CtTargetW }
        impl Bridge for RtTargetW { type Dst = RtFinal }
        type CarrierW interface { type Val }
        type OtherW struct {}
        impl CarrierW for OtherW { type Val = BoxW.Out }
        type ValOfW[T CarrierW] = T.Val
        type DstOf[T Bridge] = T.Dst

        type SuperW interface { type SW }
        impl SuperW for RtFinal { type SW = __CT__ }
        impl SuperW for DstOf[ValOfW[OtherW]] { type SW = int }

        type SubA interface { SuperW; type X; type Y }
        type SubB interface { type X; type Y }
        impl SubA for RtFinal { type X = int; type Y = CtVal }
        impl SubB for RtFinal { type X = bool; type Y = int }
        impl CtWeird for BoxW { type Out = CtTargetW; type CheckW = NeedMark[RtFinal.Y] }
        impl RtWeird for BoxW { type Out = RtTargetW }
        macro Keep(x Ast) Ast { return x }
    "#;
    let world_a = format!(
        "{topo_6b_pure_headers}\nfn UseX(x RtFinal.X) int {{ return x }}\nfn Run() int {{ return UseX(Keep!(42)) }}\n"
    );
    assert_ct_and_control("topo_6b_pure_world_a", &world_a);
    let world_b_prime = format!(
        "{topo_6b_pure_headers}\nfn UseBool(x RtFinal.X) int {{ if x {{ return 42 }} else {{ return 0 }} }}\nfn Run() int {{ return UseBool(Keep!(true)) }}\n"
    );
    // World B' requires `SubA` stripped (exposing `SubB.X = bool` and keeping `CtWeird`!).
    assert_eq!(
        run_jit_i64(
            "topo_6b_pure_world_b_prime_ct",
            &world_b_prime.replace("__CT__", "Ast")
        ),
        42
    );

    // 5. Topology 6C: Full combined gauntlet (`Ct1 <-> Ct2` + `Ct3` + `CtWeird` + mutual `SubA1 <-> SubA2`).
    let topo_6c = r#"
        package main
        type Mark interface { type Tag }
        type NeedMark[T Mark] struct { V T }
        type CtTarget struct {}
        type RtTarget struct {}
        type CtVal struct {}
        impl Mark for CtTarget { type Tag = __CT__ }
        impl Mark for CtVal { type Tag = __CT__ }
        impl Mark for RtTarget { type Tag = int }
        impl Mark for int { type Tag = int }

        type IsInt interface {}
        impl IsInt for int {}
        type NeedInt[T IsInt] struct { V T }

        type Box1 struct {}
        type Box2 struct {}
        type Box3 struct {}
        type BoxW struct {}
        type Ct1 interface { type Out; type Check1 }
        type Rt1 interface { type Out }
        type Ct2 interface { type Out; type Check2 }
        type Rt2 interface { type Out }
        impl Ct1 for Box1 { type Out = CtTarget; type Check1 = NeedMark[Box2.Out] }
        impl Rt1 for Box1 { type Out = RtTarget }
        impl Ct2 for Box2 { type Out = CtTarget; type Check2 = NeedMark[Box1.Out] }
        impl Rt2 for Box2 { type Out = RtTarget }

        type CtWitness interface { type W }
        type WLeaf struct {}
        impl CtWitness for WLeaf { type W = __CT__ }
        type NeedWitness[T CtWitness] struct { V T }
        type CtTarget3 struct {}
        type RtTarget3 struct {}
        type Ct3 interface { type Out; type Check3 }
        type Rt3 interface { type Out }
        impl Ct3 for Box3 { type Out = CtTarget3; type Check3 = NeedWitness[WLeaf] }
        impl Rt3 for Box3 { type Out = RtTarget3 }

        type CtTargetW struct {}
        type RtTargetW struct {}
        type CtWeird interface { type Out; type CheckW }
        type RtWeird interface { type Out }

        type RtFinal struct {}
        type Bridge interface { type Dst }
        impl Bridge for CtTarget { type Dst = CtTarget }
        impl Bridge for RtTarget { type Dst = RtFinal }
        impl Bridge for CtTarget3 { type Dst = CtTarget3 }
        impl Bridge for RtTarget3 { type Dst = RtFinal }
        impl Bridge for CtTargetW { type Dst = CtTargetW }
        impl Bridge for RtTargetW { type Dst = RtFinal }
        type Carrier1 interface { type Val }
        type Other1 struct {}
        impl Carrier1 for Other1 { type Val = Box1.Out }
        type Carrier3 interface { type Val }
        type Other3 struct {}
        impl Carrier3 for Other3 { type Val = Box3.Out }
        type CarrierW interface { type Val }
        type OtherW struct {}
        impl CarrierW for OtherW { type Val = BoxW.Out }
        type ValOf1[T Carrier1] = T.Val
        type ValOf3[T Carrier3] = T.Val
        type ValOfW[T CarrierW] = T.Val
        type DstOf[T Bridge] = T.Dst

        type Super1 interface { type S1 }
        type Super3 interface { type S3 }
        type SuperW interface { type SW }
        impl Super1 for RtFinal { type S1 = __CT__ }
        impl Super1 for DstOf[ValOf1[Other1]] { type S1 = int }
        impl Super3 for RtFinal { type S3 = __CT__ }
        impl Super3 for DstOf[ValOf3[Other3]] { type S3 = int }
        impl SuperW for RtFinal { type SW = __CT__ }
        impl SuperW for DstOf[ValOfW[OtherW]] { type SW = int }

        type SubA1 interface { Super1; Super3; SuperW; type X; type Y; type C1 }
        type SubA2 interface { Super1; Super3; type Z; type C2 }
        type SubB1 interface { type X; type Y }
        type SubB2 interface { type Z }
        impl SubA1 for RtFinal { type X = int; type Y = CtVal; type C1 = NeedInt[RtFinal.Z] }
        impl SubA2 for RtFinal { type Z = int; type C2 = NeedInt[RtFinal.X] }
        impl SubB1 for RtFinal { type X = bool; type Y = int }
        impl SubB2 for RtFinal { type Z = bool }
        impl CtWeird for BoxW { type Out = CtTargetW; type CheckW = NeedMark[RtFinal.Y] }
        impl RtWeird for BoxW { type Out = RtTargetW }

        fn UseXZ(x RtFinal.X, z RtFinal.Z) int { return x + z }
        macro Keep(x Ast) Ast { return x }
        fn Run() int { return UseXZ(Keep!(20), 22) }
    "#;
    assert_ct_and_control("topo_6c_gauntlet", topo_6c);

    // 6. Topology 6D (independent 2-cluster & coupled 2-cluster) + 6H (6-cluster 18-candidate
    //    scalability verifying $O(|U|)$ simultaneous union without exponential blowup).
    let build_multi_cluster = |clusters: usize, coupled: bool| -> String {
        let mut src = String::from(
            r#"
            package main
            type Mark interface { type Tag }
            type NeedMark[T Mark] struct { V T }
            type CtTarget struct {}
            type RtTarget struct {}
            impl Mark for CtTarget { type Tag = __CT__ }
            impl Mark for RtTarget { type Tag = int }
            type Bridge interface { type Dst }
            impl Bridge for CtTarget { type Dst = CtTarget }
            type DstOf[T Bridge] = T.Dst
            "#,
        );
        for k in 0..clusters {
            src.push_str(&format!(
                r#"
                type RtFinal{k} struct {{}}
                impl Bridge for RtTarget{k} {{ type Dst = RtFinal{k} }}
                type RtTarget{k} struct {{}}
                impl Mark for RtTarget{k} {{ type Tag = int }}
                type BoxA{k} struct {{}}
                type BoxB{k} struct {{}}
                type CtA{k} interface {{ type Out; type CA }}
                type RtA{k} interface {{ type Out }}
                type CtB{k} interface {{ type Out; type CB }}
                type RtB{k} interface {{ type Out }}
                impl CtA{k} for BoxA{k} {{ type Out = CtTarget; type CA = NeedMark[BoxB{k}.Out] }}
                impl RtA{k} for BoxA{k} {{ type Out = RtTarget{k} }}
                impl CtB{k} for BoxB{k} {{ type Out = CtTarget; type CB = NeedMark[BoxA{k}.Out] }}
                impl RtB{k} for BoxB{k} {{ type Out = RtTarget{k} }}
                type Carrier{k} interface {{ type Val }}
                type Other{k} struct {{}}
                impl Carrier{k} for Other{k} {{ type Val = BoxA{k}.Out }}
                type ValOf{k}[T Carrier{k}] = T.Val
                type Super{k} interface {{ type S }}
                impl Super{k} for RtFinal{k} {{ type S = __CT__ }}
                impl Super{k} for DstOf[ValOf{k}[Other{k}]] {{ type S = int }}
                type SubA{k} interface {{ Super{k}; type X }}
                type SubB{k} interface {{ type X }}
                impl SubA{k} for RtFinal{k} {{ type X = int }}
                impl SubB{k} for RtFinal{k} {{ type X = bool }}
                fn Use{k}(x RtFinal{k}.X) int {{ return x }}
                "#
            ));
        }
        if coupled && clusters == 2 {
            src.push_str("fn UseBoth(a RtFinal0.X, b RtFinal1.X) int { return a + b }\n");
            src.push_str("macro Keep(x Ast) Ast { return x }\n");
            src.push_str("fn Run() int { return UseBoth(Keep!(20), 22) }\n");
        } else {
            src.push_str("macro Keep(x Ast) Ast { return x }\n");
            let mut sum_expr = String::from("0");
            for k in 0..clusters {
                let val = if k == 0 { 42 } else { 0 };
                sum_expr.push_str(&format!(" + Use{k}({val})"));
            }
            src.push_str(&format!("fn Run() int {{ return Keep!({sum_expr}) }}\n"));
        }
        src
    };
    assert_ct_and_control("topo_6d_independent", &build_multi_cluster(2, false));
    assert_ct_and_control("topo_6d_coupled", &build_multi_cluster(2, true));
    assert_ct_and_control("topo_6h_6clusters_18cands", &build_multi_cluster(6, false));

    // 7. Topology 6E: 3-way CT healing cycle (`Ct1 -> Ct2 -> Ct3 -> Ct1`) + runtime victim `SubA`.
    let topo_6e = r#"
        package main
        type Mark interface { type Tag }
        type NeedMark[T Mark] struct { V T }
        type CtTarget struct {}
        type RtTarget struct {}
        impl Mark for CtTarget { type Tag = __CT__ }
        impl Mark for RtTarget { type Tag = int }

        type Box1 struct {}
        type Box2 struct {}
        type Box3 struct {}
        type Ct1 interface { type Out; type C1 }
        type Rt1 interface { type Out }
        type Ct2 interface { type Out; type C2 }
        type Rt2 interface { type Out }
        type Ct3 interface { type Out; type C3 }
        type Rt3 interface { type Out }
        impl Ct1 for Box1 { type Out = CtTarget; type C1 = NeedMark[Box2.Out] }
        impl Rt1 for Box1 { type Out = RtTarget }
        impl Ct2 for Box2 { type Out = CtTarget; type C2 = NeedMark[Box3.Out] }
        impl Rt2 for Box2 { type Out = RtTarget }
        impl Ct3 for Box3 { type Out = CtTarget; type C3 = NeedMark[Box1.Out] }
        impl Rt3 for Box3 { type Out = RtTarget }

        type RtFinal struct {}
        type Bridge interface { type Dst }
        impl Bridge for CtTarget { type Dst = CtTarget }
        impl Bridge for RtTarget { type Dst = RtFinal }
        type Carrier1 interface { type Val }
        type Other1 struct {}
        impl Carrier1 for Other1 { type Val = Box1.Out }
        type ValOf1[T Carrier1] = T.Val
        type DstOf[T Bridge] = T.Dst
        type Super1 interface { type S1 }
        impl Super1 for RtFinal { type S1 = __CT__ }
        impl Super1 for DstOf[ValOf1[Other1]] { type S1 = int }

        type SubA interface { Super1; type X }
        type SubB interface { type X }
        impl SubA for RtFinal { type X = int }
        impl SubB for RtFinal { type X = bool }

        fn UseA(x RtFinal.X) int { return x }
        macro Keep(x Ast) Ast { return x }
        fn Run() int { return UseA(Keep!(42)) }
    "#;
    assert_ct_and_control("topo_6e_3way_ct_cycle", topo_6e);

    // 8. Topology 6F: 2-hop victim chain (`SubA1 -> SubA2`) behind `Ct1 <-> Ct2`.
    let topo_6f = r#"
        package main
        type Mark interface { type Tag }
        type NeedMark[T Mark] struct { V T }
        type CtTarget struct {}
        type RtTarget struct {}
        impl Mark for CtTarget { type Tag = __CT__ }
        impl Mark for RtTarget { type Tag = int }

        type IsInt interface {}
        impl IsInt for int {}
        type NeedInt[T IsInt] struct { V T }

        type Box1 struct {}
        type Box2 struct {}
        type Ct1 interface { type Out; type C1 }
        type Rt1 interface { type Out }
        type Ct2 interface { type Out; type C2 }
        type Rt2 interface { type Out }
        impl Ct1 for Box1 { type Out = CtTarget; type C1 = NeedMark[Box2.Out] }
        impl Rt1 for Box1 { type Out = RtTarget }
        impl Ct2 for Box2 { type Out = CtTarget; type C2 = NeedMark[Box1.Out] }
        impl Rt2 for Box2 { type Out = RtTarget }

        type RtFinal struct {}
        type Bridge interface { type Dst }
        impl Bridge for CtTarget { type Dst = CtTarget }
        impl Bridge for RtTarget { type Dst = RtFinal }
        type Carrier1 interface { type Val }
        type Other1 struct {}
        impl Carrier1 for Other1 { type Val = Box1.Out }
        type ValOf1[T Carrier1] = T.Val
        type DstOf[T Bridge] = T.Dst
        type Super1 interface { type S1 }
        impl Super1 for RtFinal { type S1 = __CT__ }
        impl Super1 for DstOf[ValOf1[Other1]] { type S1 = int }

        type SubA1 interface { Super1; type X }
        type SubB1 interface { type X }
        type SubA2 interface { type Y; type C2 }
        type SubB2 interface { type Y }
        impl SubA1 for RtFinal { type X = int }
        impl SubB1 for RtFinal { type X = bool }
        impl SubA2 for RtFinal { type Y = int; type C2 = NeedInt[RtFinal.X] }
        impl SubB2 for RtFinal { type Y = bool }

        fn UseY(y RtFinal.Y) int { return y }
        macro Keep(x Ast) Ast { return x }
        fn Run() int { return UseY(Keep!(42)) }
    "#;
    assert_ct_and_control("topo_6f_2hop_victim_chain", topo_6f);

    // 9. Mode 4C: `Ct1` (`Ast` in header) + `Ct2` (`ast_parse_expr` in method body) vs genuine
    //    runtime `Rt2` called by `Run()`.
    let mode_4c_ct2_ast_body = r#"
        package main
        type Mark interface { type Tag }
        type NeedMark[T Mark] struct { V T }
        type CtTarget struct {}
        type RtTarget struct {}
        impl Mark for CtTarget { type Tag = Ast }
        impl Mark for RtTarget { type Tag = int }

        type Box1 struct {}
        type Box2 struct {}
        type Ct1 interface { type Out; type C1 }
        type Rt1 interface { type Out }
        type Ct2 interface { type Out; type C2; fn Build(*self) int }
        type Rt2 interface { type Out }
        impl Ct1 for Box1 { type Out = CtTarget; type C1 = NeedMark[Box2.Out] }
        impl Rt1 for Box1 { type Out = RtTarget }
        impl Ct2 for Box2 {
            type Out = CtTarget
            type C2 = NeedMark[Box1.Out]
            fn Build(*self) int { _ = ast_parse_expr("1"); return 0 }
        }
        impl Rt2 for Box2 { type Out = RtTarget }

        macro Keep(x Ast) Ast { return x }
        fn Run() int { return Keep!(42) }
    "#;
    assert_eq!(
        run_jit_i64("mode_4c_ct2_ast_body", mode_4c_ct2_ast_body),
        42
    );

    let mode_4c_ct2_runtime_used = r#"
        package main
        type Mark interface { type Tag }
        type NeedMark[T Mark] struct { V T }
        type CtTarget struct {}
        type RtTarget struct {}
        impl Mark for CtTarget { type Tag = __CT__ }
        impl Mark for RtTarget { type Tag = int }

        type Box1 struct {}
        type Box2 struct {}
        type Ct1 interface { type Out; type C1 }
        type Rt1 interface { type Out }
        type Rt2A interface { type Out; type C2; fn Val(*self) int }
        type Rt2B interface { type Out }
        impl Ct1 for Box1 { type Out = CtTarget; type C1 = NeedMark[Box2.Out] }
        impl Rt1 for Box1 { type Out = RtTarget }
        impl Rt2A for Box2 {
            type Out = CtTarget
            type C2 = NeedMark[Box1.Out]
            fn Val(*self) int { return 42 }
        }
        impl Rt2B for Box2 { type Out = RtTarget }

        fn CallRt2[T Rt2A](x *T) int { return x.Val() }
        macro Keep(x Ast) Ast { return x }
        fn Run() int { b := Box2{}; return Keep!(CallRt2[Box2](&b)) }
    "#;
    assert_ct_and_control("mode_4c_ct2_runtime_used", mode_4c_ct2_runtime_used);

    // 10. Negative diagnostic preservation controls:
    //     (a) `topo_6b_unrelated_err`: unrelated `E0206` in `Broken` MUST NOT cause `SubA` to strip!
    let topo_6b_unrelated = make_topo_6b_lethal(false, "fn Broken() int { return \"oops\" }", "")
        .replace("__CT__", "Ast");
    let (codes_unrel, rendered_unrel) = diag_codes("topo_6b_unrelated_err", &topo_6b_unrelated);
    assert_eq!(
        codes_unrel,
        vec!["E0206"],
        "topo_6b_unrelated_err must preserve SubA and report ONLY Broken's E0206:\n{rendered_unrel}"
    );

    //     (b) `topo_6b_suba_body_bugs`: genuine type bug inside `SubA`'s own method body MUST
    //         preserve `SubA` (zero `SubB` `bool` mismatch on `UseSubA`!) and report `E0206`.
    let topo_6b_suba_bug = make_topo_6b_lethal(false, "", "fn Bad(*self) int { return \"bad\" }")
        .replace("__CT__", "Ast");
    let (codes_bug, rendered_bug) = diag_codes("topo_6b_suba_body_bugs", &topo_6b_suba_bug);
    assert_eq!(
        codes_bug,
        vec!["E0206"],
        "topo_6b_suba_body_bugs must preserve SubA and report ONLY SubA.Bad's E0206:\n{rendered_bug}"
    );
    assert!(
        !rendered_bug.contains("found `bool`"),
        "topo_6b_suba_body_bugs falsely stripped SubA exposing SubB's bool:\n{rendered_bug}"
    );

    //     (c) `mode_4c_suba_e0276`: runtime-used `SubA` calling `ast_parse_expr` MUST report `E0276`!
    let mode_4c_suba_e0276 = make_topo_6b_lethal(
        false,
        "",
        "fn Bad(*self) int { _ = ast_parse_expr(\"1\"); return 0 }",
    )
    .replace("__CT__", "Ast");
    let (codes_e0276, rendered_e0276) = diag_codes("mode_4c_suba_e0276", &mode_4c_suba_e0276);
    assert_eq!(
        codes_e0276,
        vec!["E0276"],
        "mode_4c_suba_e0276 must preserve SubA and report genuine E0276:\n{rendered_e0276}"
    );
}

#[test]
fn regression_m4a_iter11_chal1_bugs_1_to_6_e2e_jit_and_diags() {
    // --- 1. BUG-1 E2E: Recursive `ValueIndexExpr` (all 10 Iter 10 regressions + nested/generic/closure/go/defer/global/cross-pkg) ---
    let bug1_pos_cases: &[(&str, &str)] = &[
        (
            "bug1_xs_paren_a_int",
            r#"
            package main
            fn Run() int {
                int := 0
                a := []int{0}
                xs := []int{42}
                return xs[(a[int])]
            }
            "#,
        ),
        (
            "bug1_xs_paren_a_deref_int",
            r#"
            package main
            fn Run() int {
                idx := 0
                int := &idx
                a := []int{0}
                xs := []int{42}
                return xs[(a[*int])]
            }
            "#,
        ),
        (
            "bug1_xs_paren_deref_a_int",
            r#"
            package main
            fn Run() int {
                idx := 0
                int := 0
                a := []*int{&idx}
                xs := []int{42}
                return xs[(*a[int])]
            }
            "#,
        ),
        (
            "bug1_xs_deref_paren_a_int",
            r#"
            package main
            fn Run() int {
                idx := 0
                int := 0
                a := []*int{&idx}
                xs := []int{42}
                return xs[*(a[int])]
            }
            "#,
        ),
        (
            "bug1_xs_paren_struct_field_a_int",
            r#"
            package main
            type S struct { A []int }
            fn Run() int {
                int := 0
                s := S{A: []int{0}}
                xs := []int{42}
                return xs[(s.A[int])]
            }
            "#,
        ),
        (
            "bug1_fs_paren_a_int_call",
            r#"
            package main
            fn Add1(x int) int { return x + 1 }
            fn Run() int {
                int := 0
                a := []int{0}
                fs := []fn(int) int{Add1}
                return fs[(a[int])](41)
            }
            "#,
        ),
        (
            "bug1_fs_deref_paren_a_int_call",
            r#"
            package main
            fn Add1(x int) int { return x + 1 }
            fn Run() int {
                idx := 0
                int := 0
                a := []*int{&idx}
                fs := []fn(int) int{Add1}
                return fs[*(a[int])](41)
            }
            "#,
        ),
        (
            "bug1_h_fs_paren_a_int_call",
            r#"
            package main
            type H struct { Fs []fn(int) int }
            fn Add1(x int) int { return x + 1 }
            fn Run() int {
                int := 0
                a := []int{0}
                h := H{Fs: []fn(int) int{Add1}}
                return h.Fs[(a[int])](41)
            }
            "#,
        ),
        (
            "bug1_h_fs_paren_deref_a_int_call",
            r#"
            package main
            type H struct { Fs []fn(int) int }
            fn Add1(x int) int { return x + 1 }
            fn Run() int {
                idx := 0
                int := 0
                a := []*int{&idx}
                h := H{Fs: []fn(int) int{Add1}}
                return h.Fs[(*a[int])](41)
            }
            "#,
        ),
        (
            "bug1_xs_paren_shadowed_option_a",
            r#"
            package main
            fn Run() int {
                A := 0
                Option := []int{0}
                xs := []int{42}
                return xs[(Option[A])]
            }
            "#,
        ),
        (
            "bug1_unparen_nested_field_str_map_generic_closure_go_defer",
            r#"
            package main
            type Box struct { Idx int }
            fn Get[T](xs []T, a []int, int int) T { return xs[a[int]] }
            fn Add1(x int) int { return x + 1 }
            fn Run() int {
                int := 0
                A := 0
                Option := []int{0}
                a := []int{0}
                b := []int{0}
                boxes := []Box{Box{Idx: 0}}
                xs := []int{42}
                s := "A"
                m2 := map[u8]int{65: 42}

                r1 := xs[a[int]]
                r2 := xs[Option[A]]
                r3 := xs[a[b[int]]]
                r4 := xs[boxes[int].Idx]
                r5 := 0
                match m2[s[int]] {
                    Option.Some(v) => { r5 = v }
                    Option.None => { r5 = 0 }
                }
                r6 := Get[int](xs, a, int)
                cl := fn() int { return xs[a[int]] }
                r7 := cl()

                ch := make(chan int, 1)
                fs := []fn(int) int{Add1}
                go fn() { ch <- fs[(a[int])](41) }()
                r8 := 0
                match <-ch {
                    Option.Some(v) => { r8 = v }
                    Option.None => { r8 = 0 }
                }

                acc := 0
                run_defer := fn() int {
                    defer fn() { acc = fs[(a[int])](41) }()
                    return 0
                }
                _ = run_defer()
                if r1 == 42 && r2 == 42 && r3 == 42 && r4 == 42 && r5 == 42 && r6 == 42 && r7 == 42 && r8 == 42 && acc == 42 {
                    return 42
                }
                return 0
            }
            "#,
        ),
        (
            "bug1_reverse_declared_global_init_nested_index",
            r#"
            package main
            var X int = G0[G1[G2]]
            var G0 []int = []int{10, 42}
            var G1 []int = []int{1}
            var G2 int = 0
            fn Run() int { return X }
            "#,
        ),
    ];
    for &(label, src) in bug1_pos_cases {
        assert_eq!(run_jit_i64(label, src), 42, "BUG-1 case `{label}` failed");
    }

    // Cross-package BUG-1 `dep.G[int]`:
    {
        let files = &[
            ("dep/dep.mink", "package dep\nvar G []int = []int{0}\n"),
            (
                "main.mink",
                r#"
                package main
                import "dep"
                fn Run() int {
                    int := 0
                    xs := []int{42}
                    return xs[dep.G[int]]
                }
                "#,
            ),
        ];
        let mut out = mink_driver::check_packages(files);
        assert!(
            !out.diagnostics.has_errors(),
            "bug1_cross_pkg failed:\n{}",
            out.render_diagnostics_plain()
        );
        let prog = out.compile_jit().expect("bug1_cross_pkg compile_jit");
        assert_eq!(prog.call_i64("Run"), 42);
    }

    // BUG-1 negative parity:
    for &(label, src, expected_code) in &[
        (
            "bug1_neg_map_opt_as_slice_idx",
            r#"
            package main
            fn Run() int {
                string := "k"
                m := map[string]int{"k": 0}
                xs := []int{42}
                return xs[m[string]]
            }
            "#,
            "E0206",
        ),
        (
            "bug1_neg_deref_non_ptr",
            r#"
            package main
            fn Run() int {
                int := 0
                a := []int{0}
                xs := []int{42}
                return xs[*a[int]]
            }
            "#,
            "E0237",
        ),
        (
            "bug1_neg_index_non_container",
            r#"
            package main
            fn Run() int {
                int := 0
                x := 7
                xs := []int{42}
                return xs[x[int]]
            }
            "#,
            "E0264",
        ),
        (
            "bug1_neg_missing_field_on_indexed",
            r#"
            package main
            type Box struct { Idx int }
            fn Run() int {
                int := 0
                a := []Box{Box{Idx: 0}}
                xs := []int{42}
                return xs[a[int].Missing]
            }
            "#,
            "E0228",
        ),
    ] {
        let (codes, rendered) = diag_codes(label, src);
        assert!(
            codes.contains(&expected_code.to_owned()),
            "BUG-1 neg `{label}` expected {expected_code}, got {codes:?}:\n{rendered}"
        );
    }

    // --- 2. BUG-4 E2E: `GenericInst` Map Assignment Parity ---
    let bug4_pos = r#"
        package main
        type H struct { M map[string]int }
        type HI struct { M map[int]int }
        type MyMap map[string]int
        var GM map[string]int = map[string]int{}

        fn Unwrap(o Option[int]) int {
            match o {
                Option.Some(v) => { return v }
                Option.None => { return 0 }
            }
        }

        fn Bump(kp *string) int {
            *kp = "mutated"
            return 42
        }

        fn EscapeIntoMap() map[string]*int {
            k := "esc"
            string := &k
            local_x := 42
            mp := map[string]*int{}
            mp[*string] = &local_x
            return mp
        }

        fn Run() int {
            k1 := "a"
            string := &k1
            m := map[string]int{}
            m[*string] = 42
            v1 := Unwrap(m[k1])

            int := 7
            mi := map[int]int{}
            mi[int] = 42
            v2 := Unwrap(mi[7])

            a_idx := []int{0, 0, 0, 0, 0, 0, 0, 9}
            mi[a_idx[int]] = 42
            v3 := Unwrap(mi[9])

            h := H{M: map[string]int{}}
            h.M[*string] = 42
            v4 := Unwrap(h.M[k1])

            hi := HI{M: map[int]int{}}
            hi.M[int] = 42
            v5 := Unwrap(hi.M[7])

            nm := MyMap(map[string]int{})
            nm[*string] = 42
            v6 := Unwrap(nm[k1])

            GM[*string] = 42
            v7 := Unwrap(GM[k1])

            // Multi-assign:
            m2 := map[string]int{}
            extra := 0
            m2[*string], extra = 40, 2
            v8 := Unwrap(m2[k1]) + extra

            // Eval-order swap: LHS key frozen BEFORE `k_swap` is mutated by multi-assign!
            k_swap := "orig"
            m3 := map[string]int{}
            {
                string := &k_swap
                m3[*string], k_swap = 42, "other"
            }
            v9 := Unwrap(m3["orig"])

            // RHS-mutating single assign: LHS key snapshotted BEFORE `Bump(&k_mut)`!
            k_mut := "before"
            m4 := map[string]int{}
            {
                string := &k_mut
                m4[*string] = Bump(&k_mut)
            }
            v10 := Unwrap(m4["before"])

            // Heap escape via GenericInst map write:
            mp := EscapeIntoMap()
            v11 := 0
            match mp["esc"] {
                Option.Some(p) => { v11 = *p }
                Option.None => { v11 = 0 }
            }

            if v1 == 42 && v2 == 42 && v3 == 42 && v4 == 42 && v5 == 42 && v6 == 42 && v7 == 42 && v8 == 42 && v9 == 42 && v10 == 42 && v11 == 42 {
                return 42
            }
            return 0
        }
    "#;
    assert_eq!(run_jit_i64("bug4_map_writes_all", bug4_pos), 42);

    // BUG-4 negative parity:
    for &(label, src, expected_code) in &[
        (
            "bug4_neg_wrong_key_ty",
            r#"
            package main
            fn Run() int {
                x := 1
                int := &x
                m := map[string]int{}
                m[*int] = 42
                return 0
            }
            "#,
            "E0206",
        ),
        (
            "bug4_neg_wrong_val_ty",
            r#"
            package main
            fn Run() int {
                k := "a"
                string := &k
                m := map[string]int{}
                m[*string] = "bad"
                return 0
            }
            "#,
            "E0206",
        ),
        (
            "bug4_neg_compound_assign",
            r#"
            package main
            fn Run() int {
                k := "a"
                string := &k
                m := map[string]int{}
                m[*string] += 1
                return 0
            }
            "#,
            "E0224",
        ),
        (
            "bug4_neg_string_index_write",
            r#"
            package main
            fn Run() int {
                i := 0
                int := &i
                s := "A"
                s[*int] = 65
                return 0
            }
            "#,
            "E0224",
        ),
        (
            "bug4_neg_generic_func_assign",
            r#"
            package main
            fn Id[T](x T) T { return x }
            fn Run() int {
                Id[int] = 42
                return 0
            }
            "#,
            "E0224",
        ),
    ] {
        let (codes, rendered) = diag_codes(label, src);
        assert!(
            codes.contains(&expected_code.to_owned()),
            "BUG-4 neg `{label}` expected {expected_code}, got {codes:?}:\n{rendered}"
        );
    }

    // --- 3. BUG-5 E2E: Pointer/Index 1-Arg Generic Conversions & Controls ---
    let bug5_pos = r#"
        package main
        type A int
        type Box[T] struct { V T }
        type Alias[T] = Box[T]
        type Wrap[T] T
        type P *Box[A]
        type PP **Box[A]
        type P2 *Box[Box[A]]

        type HasItem interface { type Item }
        type Carrier struct {}
        impl HasItem for Carrier { type Item = Box[A] }

        fn CastParam[T](p *T) *T { return (*T)(p) }
        fn CastAssoc[T HasItem](p *T.Item) *T.Item { return (*T.Item)(p) }

        fn Run() int {
            v := Box[A]{V: A(42)}
            p := P(&v)
            q1 := (*Box[A])(p)
            q2 := ((*Box[A]))(p)
            pv := &v
            pp := PP(&pv)
            q3 := (**Box[A])(pp)
            q4 := (*Alias[A])(p)

            v2 := Box[Box[A]]{V: v}
            p2 := P2(&v2)
            q5 := (*Box[Box[A]])(p2)

            q6 := CastParam[Box[A]](&v)
            q7 := CastAssoc[Carrier](&v)
            w := (Wrap[A])(A(42))

            if int((*q1).V) == 42 && int((*q2).V) == 42 && int((**q3).V) == 42 &&
                int((*q4).V) == 42 && int((*q5).V.V) == 42 &&
                int((*q6).V) == 42 && int((*q7).V) == 42 && int(A(w)) == 42 {
                return 42
            }
            return 0
        }
    "#;
    assert_eq!(run_jit_i64("bug5_ptr_and_index_convs", bug5_pos), 42);

    // Cross-package BUG-5 `(*dep.Box[dep.A])(p)` + `(*dep.GlobalS.FnPtr)(41)` runtime deref-call control:
    {
        let files = &[
            (
                "dep/dep.mink",
                r#"
                package dep
                type A int
                type Box[T] struct { V T }
                type S struct { FnPtr *fn(int) int }
                fn Add1(x int) int { return x + 1 }
                var F fn(int) int = Add1
                var GlobalS S = S{FnPtr: &F}
                "#,
            ),
            (
                "main.mink",
                r#"
                package main
                import "dep"
                type P *dep.Box[dep.A]
                fn Run() int {
                    v := dep.Box[dep.A]{V: dep.A(42)}
                    p := P(&v)
                    q := (*dep.Box[dep.A])(p)
                    r := (*dep.GlobalS.FnPtr)(41)
                    if int((*q).V) == 42 && r == 42 { return 42 }
                    return 0
                }
                "#,
            ),
        ];
        let mut out = mink_driver::check_packages(files);
        assert!(
            !out.diagnostics.has_errors(),
            "bug5_cross_pkg failed:\n{}",
            out.render_diagnostics_plain()
        );
        let prog = out.compile_jit().expect("bug5_cross_pkg compile_jit");
        assert_eq!(prog.call_i64("Run"), 42);
    }

    // BUG-5 negative parity: bound failure `E0256` and non-object-safe `E0255`
    for &(label, src, expected_code) in &[
        (
            "bug5_neg_bound_fail_e0256",
            r#"
            package main
            type Mark interface {}
            type Bad struct {}
            type BoundedBox[T Mark] struct { V T }
            fn F(p *int) { _ = (*BoundedBox[Bad])(p) }
            "#,
            "E0256",
        ),
        (
            "bug5_neg_non_obj_safe_e0255",
            r#"
            package main
            type NonObj interface { fn Clone(self) Self }
            type A struct {}
            type AliasNonObj[T] = NonObj
            fn F(p *int) { _ = (*AliasNonObj[A])(p) }
            "#,
            "E0255",
        ),
    ] {
        let (codes, rendered) = diag_codes(label, src);
        assert!(
            codes.contains(&expected_code.to_owned()),
            "BUG-5 neg `{label}` expected {expected_code}, got {codes:?}:\n{rendered}"
        );
    }

    // --- 4. BUG-3 Macro E2E JIT `42` ---
    for &(label, src) in &[
        (
            "bug3_e2e_for_void_closure_brace",
            r#"
            package main
            macro Gen() Ast {
                b := ast_parse_stmt("{ _ = 1 }")
                x := ast_splice(ast_call_ident("x"))
                return ast_parse_stmt("for i := 0; i < 1; _ = fn() " + ast_splice(b) + " { " + x + " = 42; i += 1 }")
            }
            fn Run() int { x := 0; Gen!(); return x }
            "#,
        ),
        (
            "bug3_e2e_for_void_closure_b2",
            r#"
            package main
            macro Gen() Ast {
                b1 := ast_parse_stmt("{ _ = 1 }")
                x := ast_splice(ast_call_ident("x"))
                b2 := ast_parse_stmt("{ " + x + " = 42; i += 1 }")
                return ast_parse_stmt("for i := 0; i < 1; _ = fn() " + ast_splice(b1) + " " + ast_splice(b2))
            }
            fn Run() int { x := 0; Gen!(); return x }
            "#,
        ),
        (
            "bug3_e2e_for_nested_fn_closure_brace",
            r#"
            package main
            macro Gen() Ast {
                b := ast_parse_stmt("{ return fn() { _ = 1 } }")
                x := ast_splice(ast_call_ident("x"))
                return ast_parse_stmt("for i := 0; i < 1; _ = fn() fn() " + ast_splice(b) + " { " + x + " = 42; i += 1 }")
            }
            fn Run() int { x := 0; Gen!(); return x }
            "#,
        ),
        (
            "bug3_e2e_match_void_closure",
            r#"
            package main
            macro Gen() Ast {
                b := ast_parse_stmt("{ _ = 1 }")
                return ast_parse_stmt("match fn() " + ast_splice(b) + " { _ => { return 42 } }")
            }
            fn Run() int { Gen!(); return 0 }
            "#,
        ),
    ] {
        assert_eq!(run_jit_i64(label, src), 42, "BUG-3 E2E `{label}` failed");
    }

    // --- 5. BUG-2 & BUG-6 Macro E2E exact `["E0272"]` with zero `__mink_ast_splice_` leaks ---
    for &(label, src) in &[
        (
            "bug2_e2e_slice_conv_x42",
            r#"
            package main
            macro Bad() Ast {
                b := ast_parse_stmt("{ break }")
                s := ast_parse_stmt("x := 42")
                return ast_parse_stmt("for " + ast_splice(b) + "; false; _ = []" + ast_splice(s) + "(y)")
            }
            fn Run() int { y := []int{1}; _ = y; Bad!(); return 0 }
            "#,
        ),
        (
            "bug2_e2e_arr_conv_x42",
            r#"
            package main
            macro Bad() Ast {
                b := ast_parse_stmt("{ break }")
                s := ast_parse_stmt("x := 42")
                return ast_parse_stmt("for " + ast_splice(b) + "; false; _ = [2]" + ast_splice(s) + "(y)")
            }
            fn Run() int { y := [2]int{1, 2}; _ = y; Bad!(); return 0 }
            "#,
        ),
        (
            "bug2_e2e_map_conv_x42",
            r#"
            package main
            macro Bad() Ast {
                b := ast_parse_stmt("{ break }")
                s := ast_parse_stmt("x := 42")
                return ast_parse_stmt("for " + ast_splice(b) + "; false; _ = map[int]" + ast_splice(s) + "(y)")
            }
            fn Run() int { y := map[int]int{}; _ = y; Bad!(); return 0 }
            "#,
        ),
        (
            "bug6_e2e_member_empty_brackets_macro_struct",
            r#"
            package main
            type A struct {}
            macro Bad() Ast {
                s := ast_parse_stmt("x := 42")
                a := ast_splice(ast_call_ident("a"))
                return ast_parse_stmt("y := " + a + "." + ast_splice(s) + "[]!(){X: 1}")
            }
            fn Run() int { a := A{}; _ = a; Bad!(); return 0 }
            "#,
        ),
        (
            "bug6_e2e_member_empty_brackets_struct_macro",
            r#"
            package main
            type A struct {}
            macro Bad() Ast {
                s := ast_parse_stmt("x := 42")
                a := ast_splice(ast_call_ident("a"))
                return ast_parse_stmt("y := " + a + "." + ast_splice(s) + "[]{X: 1}!()")
            }
            fn Run() int { a := A{}; _ = a; Bad!(); return 0 }
            "#,
        ),
        (
            "bug6_e2e_if_member_empty_brackets",
            r#"
            package main
            type A struct {}
            macro Bad() Ast {
                s := ast_parse_stmt("x := 42")
                a := ast_splice(ast_call_ident("a"))
                return ast_parse_stmt("if " + a + "." + ast_splice(s) + "[] { _ = 1 }")
            }
            fn Run() int { a := A{}; _ = a; Bad!(); return 0 }
            "#,
        ),
    ] {
        let res = mink_driver::check_source(&format!("{label}.mink"), src);
        let codes: Vec<_> = res
            .diagnostics
            .iter()
            .filter_map(|d| d.code.as_deref())
            .collect();
        assert_eq!(
            codes,
            vec!["E0272"],
            "`{label}` expected exact [\"E0272\"], got {codes:?}:\n{}",
            res.render_diagnostics_plain()
        );
        assert!(
            res.diagnostics.iter().all(|d| {
                !d.message.contains("__mink_ast_splice_")
                    && d.labels
                        .iter()
                        .all(|lbl| !lbl.message.contains("__mink_ast_splice_"))
                    && d.help
                        .as_deref()
                        .is_none_or(|h| !h.contains("__mink_ast_splice_"))
            }),
            "`{label}` leaked splice placeholder:\n{}",
            res.render_diagnostics_plain()
        );
    }
}

#[test]
fn regression_m4a_iter12_verify_ct_candidates_defects_1_to_5() {
    let run_jit_with_ast = |label: &str, src: &str| -> (i64, String) {
        let mut out = mink_driver::check_source(&format!("{label}.mink"), src);
        assert!(
            !out.diagnostics.has_errors(),
            "`{label}` failed:\n{}",
            out.render_diagnostics_plain()
        );
        let ast_text = out.format_ast();
        let prog = out
            .compile_jit()
            .unwrap_or_else(|| panic!("`{label}` compile_jit failed"));
        (prog.call_i64("Run"), ast_text)
    };

    let run_control_and_macro = |label: &str, template: &str| -> String {
        let ctrl_src = template.replace("__CT__", "int");
        let (ctrl_val, _) = run_jit_with_ast(&format!("{label}_ctrl"), &ctrl_src);
        assert_eq!(ctrl_val, 42, "`{label}` non-macro control expected 42");
        let macro_src = template.replace("__CT__", "Ast");
        let (macro_val, macro_ast) = run_jit_with_ast(&format!("{label}_macro"), &macro_src);
        assert_eq!(macro_val, 42, "`{label}` macro expected 42");
        macro_ast
    };

    // 1a. ITER11-CHAL2-DEFECT-1 (`ATTACK_C1_BYPASS`): 2-hop Round-1 victim-heals-CT topology
    //     that previously converged with `candidates.len() == 1` (`[SubA]`) and bypassed
    //     `verify_ct_candidates`, stripping valid runtime `SubA` while keeping CT `CtW`.
    let defect1_attack_c1 = r#"
        package main

        type Mark interface { type Tag }
        type NeedMark[T Mark] struct { V T }
        type CtVal struct {}
        impl Mark for CtVal { type Tag = __CT__ }
        impl Mark for int { type Tag = int }

        type Mark2 interface { type Tag2 }
        type NeedMark2[T Mark2] struct { V T }
        impl Mark2 for CtVal { type Tag2 = NeedMark[CtVal] }
        impl Mark2 for int { type Tag2 = int }

        type CtTarget struct {}
        type RtTarget struct {}
        type RtFinal struct {}
        type Bridge interface { type Dst }
        impl Bridge for CtTarget { type Dst = CtTarget }
        impl Bridge for RtTarget { type Dst = RtFinal }
        type DstOf[T Bridge] = T.Dst

        type BoxW struct {}
        type CtW interface { type Out; type CheckW }
        type RtW interface { type Out }
        impl CtW for BoxW { type Out = CtTarget; type CheckW = NeedMark2[RtFinal.Y] }
        impl RtW for BoxW { type Out = RtTarget }

        type CarrierW interface { type Val }
        type OtherW struct {}
        impl CarrierW for OtherW { type Val = BoxW.Out }
        type ValOfW[T CarrierW] = T.Val

        type SuperW interface { type SW }
        type NeedSuperW[T SuperW] struct { V T }
        impl SuperW for RtFinal { type SW = __CT__ }
        impl SuperW for DstOf[ValOfW[OtherW]] { type SW = int }

        type SubA interface { type X; type Y; type CheckA }
        type SubB interface { type X; type Y }
        impl SubA for RtFinal { type X = int; type Y = CtVal; type CheckA = NeedSuperW[RtFinal] }
        impl SubB for RtFinal { type X = bool; type Y = int }

        fn UseSubA(x RtFinal.X) int { return x }
        macro Keep(x Ast) Ast { return x }
        fn Run() int { return UseSubA(Keep!(42)) }
    "#;
    let ast_1a = run_control_and_macro("defect1_attack_c1_2hop", defect1_attack_c1);
    assert!(
        ast_1a.contains("Impl SubA for RtFinal") && !ast_1a.contains("Impl CtW for BoxW"),
        "defect1_attack_c1_2hop unexpected AST:\n{ast_1a}"
    );

    // 1b. Sibling (`defect1_3hop_ambig_pinned_loo`): 3-hop chain with an intermediate ambiguous
    //     winner (`Mark2` competing with `RtMark2` on `CtVal2`) -> `Mark3` -> `CtW`.
    let defect1_3hop = r#"
        package main

        type Mark interface { type Tag }
        type NeedMark[T Mark] struct { V T }
        type CtVal struct {}
        impl Mark for CtVal { type Tag = __CT__ }
        impl Mark for int { type Tag = int }

        type CtVal2 struct {}
        type Mark2 interface { type Tag2; type M2 }
        type RtMark2 interface { type M2 }
        impl Mark2 for CtVal2 { type Tag2 = NeedMark[CtVal]; type M2 = int }
        impl RtMark2 for CtVal2 { type M2 = CtVal }

        type Mark3 interface { type Tag3 }
        type NeedMark3[T Mark3] struct { V T }
        impl Mark3 for CtVal2 { type Tag3 = NeedMark[CtVal2.M2] }
        impl Mark3 for int { type Tag3 = int }

        type CtTarget struct {}
        type RtTarget struct {}
        type RtFinal struct {}
        type Bridge interface { type Dst }
        impl Bridge for CtTarget { type Dst = CtTarget }
        impl Bridge for RtTarget { type Dst = RtFinal }
        type DstOf[T Bridge] = T.Dst

        type BoxW struct {}
        type CtW interface { type Out; type CheckW }
        type RtW interface { type Out }
        impl CtW for BoxW { type Out = CtTarget; type CheckW = NeedMark3[RtFinal.Y] }
        impl RtW for BoxW { type Out = RtTarget }

        type CarrierW interface { type Val }
        type OtherW struct {}
        impl CarrierW for OtherW { type Val = BoxW.Out }
        type ValOfW[T CarrierW] = T.Val

        type SuperW interface { type SW }
        type NeedSuperW[T SuperW] struct { V T }
        impl SuperW for RtFinal { type SW = __CT__ }
        impl SuperW for DstOf[ValOfW[OtherW]] { type SW = int }

        type SubA interface { type X; type Y; type CheckA }
        type SubB interface { type X; type Y }
        impl SubA for RtFinal { type X = int; type Y = CtVal2; type CheckA = NeedSuperW[RtFinal] }
        impl SubB for RtFinal { type X = bool; type Y = int }

        fn UseSubA(x RtFinal.X) int { return x }
        macro Keep(x Ast) Ast { return x }
        fn Run() int { return UseSubA(Keep!(42)) }
    "#;
    let ast_1b = run_control_and_macro("defect1_3hop_ambig_pinned_loo", defect1_3hop);
    assert!(
        ast_1b.contains("Impl SubA for RtFinal") && !ast_1b.contains("Impl CtW for BoxW"),
        "defect1_3hop_ambig_pinned_loo unexpected AST:\n{ast_1b}"
    );

    // 2a. ITER11-CHAL2-DEFECT-2 (`ATTACK_C2A_1`): `base`-coupled mutual runtime victims
    //     `SubA1 <-> SubA2` whose fallbacks (`CtVal`) only fail after `base` strips `Mark for CtVal`.
    let defect2a = r#"
        package main

        type Mark interface { type Tag }
        type NeedMark[T Mark] struct { V T }
        type CtTarget struct {}
        type RtTarget struct {}
        type CtVal struct {}
        impl Mark for CtTarget { type Tag = __CT__ }
        impl Mark for CtVal { type Tag = __CT__ }
        impl Mark for RtTarget { type Tag = int }
        impl Mark for int { type Tag = int }

        type Box1 struct {}
        type Box2 struct {}
        type Ct1 interface { type Out; type Check1 }
        type Rt1 interface { type Out }
        type Ct2 interface { type Out; type Check2 }
        type Rt2 interface { type Out }
        impl Ct1 for Box1 { type Out = CtTarget; type Check1 = NeedMark[Box2.Out] }
        impl Rt1 for Box1 { type Out = RtTarget }
        impl Ct2 for Box2 { type Out = CtTarget; type Check2 = NeedMark[Box1.Out] }
        impl Rt2 for Box2 { type Out = RtTarget }

        type CtDummy1 struct {}
        type CtDummy2 struct {}
        type Rt1Fin struct {}
        type Rt2Fin struct {}
        type Carrier1 interface { type Val }
        type Other1 struct {}
        impl Carrier1 for Other1 { type Val = Box1.Out }
        type ValOf1[T Carrier1] = T.Val

        type Bridge1 interface { type Dst }
        impl Bridge1 for CtTarget { type Dst = CtDummy1 }
        impl Bridge1 for RtTarget { type Dst = Rt1Fin }
        type DstOf1[T Bridge1] = T.Dst

        type Bridge2 interface { type Dst }
        impl Bridge2 for CtTarget { type Dst = CtDummy2 }
        impl Bridge2 for RtTarget { type Dst = Rt2Fin }
        type DstOf2[T Bridge2] = T.Dst

        type Super1 interface { type S1 }
        impl Super1 for Rt1Fin { type S1 = __CT__ }
        impl Super1 for DstOf1[ValOf1[Other1]] { type S1 = int }
        impl Super1 for Rt2Fin { type S1 = __CT__ }
        impl Super1 for DstOf2[ValOf1[Other1]] { type S1 = int }

        type SubA1 interface { Super1; type X; type Z; type Peer }
        type SubB1 interface { type X; type Z }
        type SubA2 interface { Super1; type X; type Z; type Peer }
        type SubB2 interface { type X; type Z }

        impl SubA1 for Rt1Fin { type X = int; type Z = int; type Peer = NeedMark[Rt2Fin.Z] }
        impl SubB1 for Rt1Fin { type X = bool; type Z = CtVal }
        impl SubA2 for Rt2Fin { type X = int; type Z = int; type Peer = NeedMark[Rt1Fin.Z] }
        impl SubB2 for Rt2Fin { type X = bool; type Z = CtVal }

        fn Use1(x Rt1Fin.X) int { return x }
        fn Use2(x Rt2Fin.X) int { return x }
        macro Keep(x Ast) Ast { return x }
        fn Run() int { return Use1(Keep!(20)) + Use2(22) }
    "#;
    let ast_2a = run_control_and_macro("defect2a_base_coupled_mutual", defect2a);
    assert!(
        ast_2a.contains("Impl SubA1 for Rt1Fin")
            && ast_2a.contains("Impl SubA2 for Rt2Fin")
            && !ast_2a.contains("Impl Ct1 for Box1")
            && !ast_2a.contains("Impl Ct2 for Box2"),
        "defect2a_base_coupled_mutual unexpected AST:\n{ast_2a}"
    );

    // 2b. ITER11-CHAL2-DEFECT-2 (`ATTACK_C2A_2`): same `base`-coupled mutual victims + `CtW`
    //     healed by `SubA1` (previously permanently exonerated `CtW` at Stage 2!).
    let defect2b = r#"
        package main

        type Mark interface { type Tag }
        type NeedMark[T Mark] struct { V T }
        type CtTarget struct {}
        type RtTarget struct {}
        type CtVal struct {}
        impl Mark for CtTarget { type Tag = __CT__ }
        impl Mark for CtVal { type Tag = __CT__ }
        impl Mark for RtTarget { type Tag = int }
        impl Mark for int { type Tag = int }

        type Box1 struct {}
        type Box2 struct {}
        type Ct1 interface { type Out; type Check1 }
        type Rt1 interface { type Out }
        type Ct2 interface { type Out; type Check2 }
        type Rt2 interface { type Out }
        impl Ct1 for Box1 { type Out = CtTarget; type Check1 = NeedMark[Box2.Out] }
        impl Rt1 for Box1 { type Out = RtTarget }
        impl Ct2 for Box2 { type Out = CtTarget; type Check2 = NeedMark[Box1.Out] }
        impl Rt2 for Box2 { type Out = RtTarget }

        type CtDummy1 struct {}
        type CtDummy2 struct {}
        type Rt1Fin struct {}
        type Rt2Fin struct {}
        type Carrier1 interface { type Val }
        type Other1 struct {}
        impl Carrier1 for Other1 { type Val = Box1.Out }
        type ValOf1[T Carrier1] = T.Val

        type Bridge1 interface { type Dst }
        impl Bridge1 for CtTarget { type Dst = CtDummy1 }
        impl Bridge1 for RtTarget { type Dst = Rt1Fin }
        type DstOf1[T Bridge1] = T.Dst

        type Bridge2 interface { type Dst }
        impl Bridge2 for CtTarget { type Dst = CtDummy2 }
        impl Bridge2 for RtTarget { type Dst = Rt2Fin }
        type DstOf2[T Bridge2] = T.Dst

        type Super1 interface { type S1 }
        impl Super1 for Rt1Fin { type S1 = __CT__ }
        impl Super1 for DstOf1[ValOf1[Other1]] { type S1 = int }
        impl Super1 for Rt2Fin { type S1 = __CT__ }
        impl Super1 for DstOf2[ValOf1[Other1]] { type S1 = int }

        type BoxW struct {}
        type CtW interface { type Out; type CheckW }
        type RtW interface { type Out }
        impl CtW for BoxW { type Out = CtTarget; type CheckW = NeedMark[Rt1Fin.Y] }
        impl RtW for BoxW { type Out = RtTarget }
        type CarrierW interface { type Val }
        type OtherW struct {}
        impl CarrierW for OtherW { type Val = BoxW.Out }
        type ValOfW[T CarrierW] = T.Val
        type SuperW interface { type SW }
        impl SuperW for Rt1Fin { type SW = __CT__ }
        impl SuperW for DstOf1[ValOfW[OtherW]] { type SW = int }

        type SubA1 interface { Super1; SuperW; type X; type Y; type Z; type Peer }
        type SubB1 interface { type X; type Y; type Z }
        type SubA2 interface { Super1; type X; type Z; type Peer }
        type SubB2 interface { type X; type Z }

        impl SubA1 for Rt1Fin { type X = int; type Y = CtVal; type Z = int; type Peer = NeedMark[Rt2Fin.Z] }
        impl SubB1 for Rt1Fin { type X = bool; type Y = int; type Z = CtVal }
        impl SubA2 for Rt2Fin { type X = int; type Z = int; type Peer = NeedMark[Rt1Fin.Z] }
        impl SubB2 for Rt2Fin { type X = bool; type Z = CtVal }

        fn Use1(x Rt1Fin.X) int { return x }
        fn Use2(x Rt2Fin.X) int { return x }
        macro Keep(x Ast) Ast { return x }
        fn Run() int { return Use1(Keep!(20)) + Use2(22) }
    "#;
    let ast_2b = run_control_and_macro("defect2b_base_coupled_mutual_with_ctw", defect2b);
    assert!(
        ast_2b.contains("Impl SubA1 for Rt1Fin")
            && ast_2b.contains("Impl SubA2 for Rt2Fin")
            && !ast_2b.contains("Impl Ct1 for Box1")
            && !ast_2b.contains("Impl Ct2 for Box2")
            && !ast_2b.contains("Impl CtW for BoxW"),
        "defect2b_base_coupled_mutual_with_ctw unexpected AST:\n{ast_2b}"
    );

    // 3a. ITER11-CHAL2-DEFECT-3 (`ATTACK_C2B_FIXED_2`): redundant 2-of-2 pure-runtime fallback
    //     (`SubA2` and `SubA3` both supply `RtP.Z = int` above `BadNoMark`, while `SubA1` heals `CtW`).
    let defect3a = r#"
        package main

        type Mark interface { type Tag }
        type NeedMark[T Mark] struct { V T }
        type CtTarget struct {}
        type RtTarget struct {}
        type CtVal struct {}
        type BadNoMark struct {}
        impl Mark for CtTarget { type Tag = __CT__ }
        impl Mark for CtVal { type Tag = __CT__ }
        impl Mark for RtTarget { type Tag = int }
        impl Mark for int { type Tag = int }

        type Box1 struct {}
        type Box2 struct {}
        type Ct1 interface { type Out; type Check1 }
        type Rt1 interface { type Out }
        type Ct2 interface { type Out; type Check2 }
        type Rt2 interface { type Out }
        impl Ct1 for Box1 { type Out = CtTarget; type Check1 = NeedMark[Box2.Out] }
        impl Rt1 for Box1 { type Out = RtTarget }
        impl Ct2 for Box2 { type Out = CtTarget; type Check2 = NeedMark[Box1.Out] }
        impl Rt2 for Box2 { type Out = RtTarget }

        type CtDummy1 struct {}
        type CtDummyP struct {}
        type Rt1Fin struct {}
        type RtP struct {}
        type Carrier1 interface { type Val }
        type Other1 struct {}
        impl Carrier1 for Other1 { type Val = Box1.Out }
        type ValOf1[T Carrier1] = T.Val

        type Bridge1 interface { type Dst }
        impl Bridge1 for CtTarget { type Dst = CtDummy1 }
        impl Bridge1 for RtTarget { type Dst = Rt1Fin }
        type DstOf1[T Bridge1] = T.Dst

        type BridgeP interface { type Dst }
        impl BridgeP for CtTarget { type Dst = CtDummyP }
        impl BridgeP for RtTarget { type Dst = RtP }
        type DstOfP[T BridgeP] = T.Dst

        type Super1 interface { type S1 }
        impl Super1 for Rt1Fin { type S1 = __CT__ }
        impl Super1 for DstOf1[ValOf1[Other1]] { type S1 = int }
        impl Super1 for RtP { type S1 = __CT__ }
        impl Super1 for DstOfP[ValOf1[Other1]] { type S1 = int }

        type BoxW struct {}
        type CtW interface { type Out; type CheckW }
        type RtW interface { type Out }
        impl CtW for BoxW { type Out = CtTarget; type CheckW = NeedMark[Rt1Fin.Y] }
        impl RtW for BoxW { type Out = RtTarget }
        type CarrierW interface { type Val }
        type OtherW struct {}
        impl CarrierW for OtherW { type Val = BoxW.Out }
        type ValOfW[T CarrierW] = T.Val
        type SuperW interface { type SW }
        impl SuperW for Rt1Fin { type SW = __CT__ }
        impl SuperW for DstOf1[ValOfW[OtherW]] { type SW = int }

        type SubA1 interface { Super1; SuperW; type X; type Y; type Peer }
        type SubB1 interface { type X; type Y }
        impl SubA1 for Rt1Fin { type X = int; type Y = CtVal; type Peer = NeedMark[RtP.Z] }
        impl SubB1 for Rt1Fin { type X = bool; type Y = int }

        type SubA2 interface { Super1; type Z }
        type SubA3 interface { Super1; type Z; type Z3 }
        type SubBp interface { type Z; type Z3 }
        impl SubA2 for RtP { type Z = int }
        impl SubA3 for RtP { type Z = int; type Z3 = int }
        impl SubBp for RtP { type Z = BadNoMark; type Z3 = bool }

        fn Use1(x Rt1Fin.X) int { return x }
        fn UseZ3(x RtP.Z3) int { return x }
        macro Keep(x Ast) Ast { return x }
        fn Run() int { return Use1(Keep!(20)) + UseZ3(22) }
    "#;
    let ast_3a = run_control_and_macro("defect3_redundant_2of2_ctw", defect3a);
    assert!(
        ast_3a.contains("Impl SubA1 for Rt1Fin")
            && ast_3a.contains("Impl SubA2 for RtP")
            && ast_3a.contains("Impl SubA3 for RtP")
            && !ast_3a.contains("Impl CtW for BoxW"),
        "defect3_redundant_2of2_ctw unexpected AST:\n{ast_3a}"
    );

    // 3b. Sibling (`ATTACK_X4`): conjunctive 2-helper dependency (`SubA1` needs BOTH `SubA2`
    //     for `RtP1.Z1` AND `SubA3` for `RtP2.Z2`, plus unconditional `Ct3` + `CtW`).
    let defect3b = r#"
        package main

        type Mark interface { type Tag }
        type NeedMark[T Mark] struct { V T }
        type CtTarget struct {}
        type RtTarget struct {}
        type CtVal struct {}
        type BadNoMark struct {}
        impl Mark for CtTarget { type Tag = __CT__ }
        impl Mark for CtVal { type Tag = __CT__ }
        impl Mark for RtTarget { type Tag = int }
        impl Mark for int { type Tag = int }

        type Box1 struct {}
        type Box2 struct {}
        type Ct1 interface { type Out; type Check1 }
        type Rt1 interface { type Out }
        type Ct2 interface { type Out; type Check2 }
        type Rt2 interface { type Out }
        impl Ct1 for Box1 { type Out = CtTarget; type Check1 = NeedMark[Box2.Out] }
        impl Rt1 for Box1 { type Out = RtTarget }
        impl Ct2 for Box2 { type Out = CtTarget; type Check2 = NeedMark[Box1.Out] }
        impl Rt2 for Box2 { type Out = RtTarget }

        type CtWitness interface { type W }
        type WLeaf struct {}
        impl CtWitness for WLeaf { type W = __CT__ }
        type NeedWitness[T CtWitness] struct { V T }
        type Box3 struct {}
        type Ct3 interface { type Out; type Check3 }
        type Rt3 interface { type Out }
        impl Ct3 for Box3 { type Out = CtTarget; type Check3 = NeedWitness[WLeaf] }
        impl Rt3 for Box3 { type Out = RtTarget }

        type CtDummy1 struct {}
        type CtDummyP1 struct {}
        type CtDummyP2 struct {}
        type Rt1Fin struct {}
        type RtP1 struct {}
        type RtP2 struct {}
        type Carrier1 interface { type Val }
        type Other1 struct {}
        impl Carrier1 for Other1 { type Val = Box1.Out }
        type ValOf1[T Carrier1] = T.Val

        type Bridge1 interface { type Dst }
        impl Bridge1 for CtTarget { type Dst = CtDummy1 }
        impl Bridge1 for RtTarget { type Dst = Rt1Fin }
        type DstOf1[T Bridge1] = T.Dst

        type BridgeP1 interface { type Dst }
        impl BridgeP1 for CtTarget { type Dst = CtDummyP1 }
        impl BridgeP1 for RtTarget { type Dst = RtP1 }
        type DstOfP1[T BridgeP1] = T.Dst

        type BridgeP2 interface { type Dst }
        impl BridgeP2 for CtTarget { type Dst = CtDummyP2 }
        impl BridgeP2 for RtTarget { type Dst = RtP2 }
        type DstOfP2[T BridgeP2] = T.Dst

        type Super1 interface { type S1 }
        impl Super1 for Rt1Fin { type S1 = __CT__ }
        impl Super1 for DstOf1[ValOf1[Other1]] { type S1 = int }
        impl Super1 for RtP1 { type S1 = __CT__ }
        impl Super1 for DstOfP1[ValOf1[Other1]] { type S1 = int }
        impl Super1 for RtP2 { type S1 = __CT__ }
        impl Super1 for DstOfP2[ValOf1[Other1]] { type S1 = int }

        type BoxW struct {}
        type CtW interface { type Out; type CheckW }
        type RtW interface { type Out }
        impl CtW for BoxW { type Out = CtTarget; type CheckW = NeedMark[Rt1Fin.Y] }
        impl RtW for BoxW { type Out = RtTarget }
        type CarrierW interface { type Val }
        type OtherW struct {}
        impl CarrierW for OtherW { type Val = BoxW.Out }
        type ValOfW[T CarrierW] = T.Val
        type SuperW interface { type SW }
        impl SuperW for Rt1Fin { type SW = __CT__ }
        impl SuperW for DstOf1[ValOfW[OtherW]] { type SW = int }

        type Pair[A, B] struct { A A; B B }
        type BothMark interface {}
        impl[A Mark, B Mark] BothMark for Pair[A, B] {}
        type NeedBoth[T BothMark] struct { V T }

        type SubA1 interface { Super1; SuperW; type X; type Y; type Peer }
        type SubB1 interface { type X; type Y }
        impl SubA1 for Rt1Fin { type X = int; type Y = CtVal; type Peer = NeedBoth[Pair[RtP1.Z1, RtP2.Z2]] }
        impl SubB1 for Rt1Fin { type X = bool; type Y = int }

        type SubA2 interface { Super1; type Z1 }
        type SubB2 interface { type Z1 }
        impl SubA2 for RtP1 { type Z1 = int }
        impl SubB2 for RtP1 { type Z1 = BadNoMark }

        type SubA3 interface { Super1; type Z2 }
        type SubB3 interface { type Z2 }
        impl SubA3 for RtP2 { type Z2 = int }
        impl SubB3 for RtP2 { type Z2 = BadNoMark }

        fn Use1(x Rt1Fin.X) int { return x }
        macro Keep(x Ast) Ast { return x }
        fn Run() int { return Use1(Keep!(42)) }
    "#;
    let ast_3b = run_control_and_macro("defect3_conjunctive_2helper_x4", defect3b);
    assert!(
        ast_3b.contains("Impl SubA1 for Rt1Fin")
            && ast_3b.contains("Impl SubA2 for RtP1")
            && ast_3b.contains("Impl SubA3 for RtP2")
            && !ast_3b.contains("Impl Ct3 for Box3")
            && !ast_3b.contains("Impl CtW for BoxW"),
        "defect3_conjunctive_2helper_x4 unexpected AST:\n{ast_3b}"
    );

    // 4a. ITER11-CHAL2-DEFECT-4 (`ATTACK_C7`): 2-way conjunctive `AndOf[Pair[Rt1Fin.X, Rt2Fin.X]]`
    //     with identical single-cluster `DiagSig` across two independent 6B-lethal clusters.
    let defect4a = r#"
        package main

        type Mark interface { type Tag }
        type NeedMark[T Mark] struct { V T }
        type CtTarget struct {}
        type RtTarget struct {}
        type CtVal struct {}
        impl Mark for CtTarget { type Tag = __CT__ }
        impl Mark for CtVal { type Tag = __CT__ }
        impl Mark for RtTarget { type Tag = int }
        impl Mark for int { type Tag = int }

        // Cluster 1
        type Box1a struct {}
        type Box1b struct {}
        type Ct1a interface { type Out; type Check }
        type Rt1a interface { type Out }
        type Ct1b interface { type Out; type Check }
        type Rt1b interface { type Out }
        impl Ct1a for Box1a { type Out = CtTarget; type Check = NeedMark[Box1b.Out] }
        impl Rt1a for Box1a { type Out = RtTarget }
        impl Ct1b for Box1b { type Out = CtTarget; type Check = NeedMark[Box1a.Out] }
        impl Rt1b for Box1b { type Out = RtTarget }

        type CtDummy1 struct {}
        type Rt1Fin struct {}
        type Carrier1 interface { type Val }
        type Other1 struct {}
        impl Carrier1 for Other1 { type Val = Box1a.Out }
        type ValOf1[T Carrier1] = T.Val
        type Bridge1 interface { type Dst }
        impl Bridge1 for CtTarget { type Dst = CtDummy1 }
        impl Bridge1 for RtTarget { type Dst = Rt1Fin }
        type DstOf1[T Bridge1] = T.Dst
        type Super1 interface { type S1 }
        impl Super1 for Rt1Fin { type S1 = __CT__ }
        impl Super1 for DstOf1[ValOf1[Other1]] { type S1 = int }

        type BoxW1 struct {}
        type CtW1 interface { type Out; type CheckW }
        type RtW1 interface { type Out }
        impl CtW1 for BoxW1 { type Out = CtTarget; type CheckW = NeedMark[Rt1Fin.Y] }
        impl RtW1 for BoxW1 { type Out = RtTarget }
        type CarrierW1 interface { type Val }
        type OtherW1 struct {}
        impl CarrierW1 for OtherW1 { type Val = BoxW1.Out }
        type ValOfW1[T CarrierW1] = T.Val
        type SuperW1 interface { type SW }
        impl SuperW1 for Rt1Fin { type SW = __CT__ }
        impl SuperW1 for DstOf1[ValOfW1[OtherW1]] { type SW = int }

        type SubA1 interface { Super1; SuperW1; type X; type Y }
        type SubB1 interface { type X; type Y }
        impl SubA1 for Rt1Fin { type X = int; type Y = CtVal }
        impl SubB1 for Rt1Fin { type X = bool; type Y = int }

        // Cluster 2
        type Box2a struct {}
        type Box2b struct {}
        type Ct2a interface { type Out; type Check }
        type Rt2a interface { type Out }
        type Ct2b interface { type Out; type Check }
        type Rt2b interface { type Out }
        impl Ct2a for Box2a { type Out = CtTarget; type Check = NeedMark[Box2b.Out] }
        impl Rt2a for Box2a { type Out = RtTarget }
        impl Ct2b for Box2b { type Out = CtTarget; type Check = NeedMark[Box2a.Out] }
        impl Rt2b for Box2b { type Out = RtTarget }

        type CtDummy2 struct {}
        type Rt2Fin struct {}
        type Carrier2 interface { type Val }
        type Other2 struct {}
        impl Carrier2 for Other2 { type Val = Box2a.Out }
        type ValOf2[T Carrier2] = T.Val
        type Bridge2 interface { type Dst }
        impl Bridge2 for CtTarget { type Dst = CtDummy2 }
        impl Bridge2 for RtTarget { type Dst = Rt2Fin }
        type DstOf2[T Bridge2] = T.Dst
        type Super2 interface { type S2 }
        impl Super2 for Rt2Fin { type S2 = __CT__ }
        impl Super2 for DstOf2[ValOf2[Other2]] { type S2 = int }

        type BoxW2 struct {}
        type CtW2 interface { type Out; type CheckW }
        type RtW2 interface { type Out }
        impl CtW2 for BoxW2 { type Out = CtTarget; type CheckW = NeedMark[Rt2Fin.Y] }
        impl RtW2 for BoxW2 { type Out = RtTarget }
        type CarrierW2 interface { type Val }
        type OtherW2 struct {}
        impl CarrierW2 for OtherW2 { type Val = BoxW2.Out }
        type ValOfW2[T CarrierW2] = T.Val
        type SuperW2 interface { type SW }
        impl SuperW2 for Rt2Fin { type SW = __CT__ }
        impl SuperW2 for DstOf2[ValOfW2[OtherW2]] { type SW = int }

        type SubA2 interface { Super2; SuperW2; type X; type Y }
        type SubB2 interface { type X; type Y }
        impl SubA2 for Rt2Fin { type X = int; type Y = CtVal }
        impl SubB2 for Rt2Fin { type X = bool; type Y = int }

        type Pair[A, B] struct { A A; B B }
        type AndGate interface { type Out }
        impl AndGate for Pair[int, int] { type Out = int }
        impl AndGate for Pair[int, bool] { type Out = bool }
        impl AndGate for Pair[bool, int] { type Out = bool }
        impl AndGate for Pair[bool, bool] { type Out = bool }
        type AndOf[T AndGate] = T.Out

        fn UseAnd(x AndOf[Pair[Rt1Fin.X, Rt2Fin.X]]) int { return x }
        macro Keep(x Ast) Ast { return x }
        fn Run() int { return UseAnd(Keep!(42)) }
    "#;
    let ast_4a = run_control_and_macro("defect4_attack_c7_and_gate", defect4a);
    assert!(
        ast_4a.contains("Impl SubA1 for Rt1Fin")
            && ast_4a.contains("Impl SubA2 for Rt2Fin")
            && !ast_4a.contains("Impl CtW1 for BoxW1")
            && !ast_4a.contains("Impl CtW2 for BoxW2"),
        "defect4_attack_c7_and_gate unexpected AST:\n{ast_4a}"
    );

    // 4b. Sibling (`defect4_c7_pure_3way_plus_noise`): 3-way header-symmetric `6B-PURE` AND-gate
    //     + unrelated CT noise cycle `Noise1 <-> Noise2`.
    let defect4b = r#"
        package main

        type Mark interface { type Tag }
        type NeedMark[T Mark] struct { V T }
        type CtVal struct {}
        impl Mark for CtVal { type Tag = __CT__ }
        impl Mark for int { type Tag = int }

        // 3 symmetric 2-impl mutual-healing conflict pairs (RtAi vs CtAi)
        type Rt1 struct {}
        type CtBox1 struct {}
        type RtA1 interface { type X; type Y; type Check }
        type RtB1 interface { type X; type Y }
        type CtA1 interface { type Y; type Check }
        type CtB1 interface { type Y }
        impl RtA1 for Rt1 { type X = int; type Y = CtVal; type Check = NeedMark[CtBox1.Y] }
        impl RtB1 for Rt1 { type X = bool; type Y = int }
        impl CtA1 for CtBox1 { type Y = CtVal; type Check = NeedMark[Rt1.Y] }
        impl CtB1 for CtBox1 { type Y = int }

        type Rt2 struct {}
        type CtBox2 struct {}
        type RtA2 interface { type X; type Y; type Check }
        type RtB2 interface { type X; type Y }
        type CtA2 interface { type Y; type Check }
        type CtB2 interface { type Y }
        impl RtA2 for Rt2 { type X = int; type Y = CtVal; type Check = NeedMark[CtBox2.Y] }
        impl RtB2 for Rt2 { type X = bool; type Y = int }
        impl CtA2 for CtBox2 { type Y = CtVal; type Check = NeedMark[Rt2.Y] }
        impl CtB2 for CtBox2 { type Y = int }

        type Rt3 struct {}
        type CtBox3 struct {}
        type RtA3 interface { type X; type Y; type Check }
        type RtB3 interface { type X; type Y }
        type CtA3 interface { type Y; type Check }
        type CtB3 interface { type Y }
        impl RtA3 for Rt3 { type X = int; type Y = CtVal; type Check = NeedMark[CtBox3.Y] }
        impl RtB3 for Rt3 { type X = bool; type Y = int }
        impl CtA3 for CtBox3 { type Y = CtVal; type Check = NeedMark[Rt3.Y] }
        impl CtB3 for CtBox3 { type Y = int }

        // Unrelated CT noise cycle `Noise1 <-> Noise2`
        type NoiseBox1 struct {}
        type NoiseBox2 struct {}
        type Noise1 interface { type Out; type Check }
        type NoiseRt1 interface { type Out }
        type Noise2 interface { type Out; type Check }
        type NoiseRt2 interface { type Out }
        impl Noise1 for NoiseBox1 { type Out = CtVal; type Check = NeedMark[NoiseBox2.Out] }
        impl NoiseRt1 for NoiseBox1 { type Out = int }
        impl Noise2 for NoiseBox2 { type Out = CtVal; type Check = NeedMark[NoiseBox1.Out] }
        impl NoiseRt2 for NoiseBox2 { type Out = int }

        type Triple[A, B, C] struct { A A; B B; C C }
        type And3 interface { type Out }
        impl And3 for Triple[int, int, int] { type Out = int }
        impl And3 for Triple[int, int, bool] { type Out = bool }
        impl And3 for Triple[int, bool, int] { type Out = bool }
        impl And3 for Triple[int, bool, bool] { type Out = bool }
        impl And3 for Triple[bool, int, int] { type Out = bool }
        impl And3 for Triple[bool, int, bool] { type Out = bool }
        impl And3 for Triple[bool, bool, int] { type Out = bool }
        impl And3 for Triple[bool, bool, bool] { type Out = bool }
        type And3Of[T And3] = T.Out

        fn UseAnd3(x And3Of[Triple[Rt1.X, Rt2.X, Rt3.X]]) int { return x }
        macro Keep(x Ast) Ast { return x }
        fn Run() int { return UseAnd3(Keep!(42)) }
    "#;
    let ast_4b = run_control_and_macro("defect4_c7_pure_3way_plus_noise", defect4b);
    assert!(
        ast_4b.contains("Impl RtA1 for Rt1")
            && ast_4b.contains("Impl RtA2 for Rt2")
            && ast_4b.contains("Impl RtA3 for Rt3")
            && !ast_4b.contains("Impl CtA1 for CtBox1")
            && !ast_4b.contains("Impl CtA2 for CtBox2")
            && !ast_4b.contains("Impl CtA3 for CtBox3")
            && !ast_4b.contains("Impl Noise1 for NoiseBox1")
            && !ast_4b.contains("Impl Noise2 for NoiseBox2"),
        "defect4_c7_pure_3way_plus_noise unexpected AST:\n{ast_4b}"
    );

    // 5a. ITER11-CHAL2-DEFECT-5 (`ATTACK_C11`): Zero-Swallowed-Errors check on plain `Ct1 <-> Ct2`
    //     when runtime `SubA1` has a genuine pre-existing body error (`return "oops"`).
    let defect5_template = r#"
        package main

        type Mark interface { type Tag }
        type NeedMark[T Mark] struct { V T }
        type CtTarget struct {}
        type RtTarget struct {}
        impl Mark for CtTarget { type Tag = __CT__ }
        impl Mark for RtTarget { type Tag = int }

        type Box1 struct {}
        type Box2 struct {}
        type Ct1 interface { type Out; type Check1 }
        type Rt1 interface { type Out }
        type Ct2 interface { type Out; type Check2 }
        type Rt2 interface { type Out }
        impl Ct1 for Box1 { type Out = CtTarget; type Check1 = NeedMark[Box2.Out] }
        impl Rt1 for Box1 { type Out = RtTarget }
        impl Ct2 for Box2 { type Out = CtTarget; type Check2 = NeedMark[Box1.Out] }
        impl Rt2 for Box2 { type Out = RtTarget }

        type RtFinal struct {}
        type Carrier1 interface { type Val }
        type Other1 struct {}
        impl Carrier1 for Other1 { type Val = Box1.Out }
        type Bridge interface { type Dst }
        impl Bridge for CtTarget { type Dst = CtTarget }
        impl Bridge for RtTarget { type Dst = RtFinal }
        type ValOf1[T Carrier1] = T.Val
        type DstOf[T Bridge] = T.Dst

        type Super1 interface { type S1 }
        impl Super1 for RtFinal { type S1 = __CT__ }
        impl Super1 for DstOf[ValOf1[Other1]] { type S1 = int }

        type SubA1 interface { Super1; type X; fn Bad(*self) int }
        type SubB1 interface { type X }
        impl SubA1 for RtFinal { type X = int; fn Bad(*self) int { __BODY__ } }
        impl SubB1 for RtFinal { type X = bool }

        __EXTRA__
        macro Keep(x Ast) Ast { return x }
        fn Run() int { return Keep!(42) }
    "#;

    // 5a-i: Clean control (`__CT__ = Ast`, `return 0`) -> Ok(42), SubA1 kept, Ct1/Ct2 stripped.
    let c11_clean = defect5_template
        .replace("__CT__", "Ast")
        .replace("__BODY__", "return 0")
        .replace("__EXTRA__", "");
    let (v_clean, ast_clean) = run_jit_with_ast("defect5_c11_clean", &c11_clean);
    assert_eq!(v_clean, 42);
    assert!(
        ast_clean.contains("Impl SubA1 for RtFinal")
            && !ast_clean.contains("Impl Ct1 for Box1")
            && !ast_clean.contains("Impl Ct2 for Box2"),
        "defect5_c11_clean unexpected AST:\n{ast_clean}"
    );

    // 5a-ii: Broken non-macro control (`__CT__ = int`, `return "oops"`) -> exact `["E0206"]`.
    let c11_ctrl_broken = defect5_template
        .replace("__CT__", "int")
        .replace("__BODY__", r#"return "oops""#)
        .replace("__EXTRA__", "");
    let ctrl_broken_out =
        mink_driver::check_source("defect5_c11_ctrl_broken.mink", &c11_ctrl_broken);
    let ctrl_broken_codes: Vec<_> = ctrl_broken_out
        .diagnostics
        .iter()
        .filter_map(|d| d.code.as_deref())
        .collect();
    assert_eq!(
        ctrl_broken_codes,
        vec!["E0206"],
        "defect5_c11_ctrl_broken expected [\"E0206\"]:\n{}",
        ctrl_broken_out.render_diagnostics_plain()
    );

    // 5a-iii: Broken macro (`__CT__ = Ast`, `return "oops"`) -> MUST NOT swallow `E0206`!
    let c11_macro_broken = defect5_template
        .replace("__CT__", "Ast")
        .replace("__BODY__", r#"return "oops""#)
        .replace("__EXTRA__", "");
    let macro_broken_out =
        mink_driver::check_source("defect5_c11_macro_broken.mink", &c11_macro_broken);
    let macro_broken_codes: Vec<_> = macro_broken_out
        .diagnostics
        .iter()
        .filter_map(|d| d.code.as_deref())
        .collect();
    assert_eq!(
        macro_broken_codes,
        vec!["E0206"],
        "defect5_c11_macro_broken swallowed or altered E0206:\n{}",
        macro_broken_out.render_diagnostics_plain()
    );
    let ast_broken = macro_broken_out.format_ast();
    assert!(
        ast_broken.contains("Impl SubA1 for RtFinal")
            && !ast_broken.contains("Impl Ct1 for Box1")
            && !ast_broken.contains("Impl Ct2 for Box2"),
        "defect5_c11_macro_broken unexpected AST:\n{ast_broken}"
    );

    // 5a-iv: Broken macro with `AliasX` associated-type projection (`CXHolder.CX = RtFinal.X`)
    //        paired with non-macro control -> exact `["E0206"]`.
    let c11_alias_extra = r#"
        type CarrierX interface { type CX }
        type CXHolder struct {}
        impl CarrierX for CXHolder { type CX = RtFinal.X }
        type AliasX[T CarrierX] = T.CX
        fn UseAlias(x AliasX[CXHolder]) int { return x }
    "#;
    let c11_alias_ctrl = defect5_template
        .replace("__CT__", "int")
        .replace("__BODY__", r#"return "oops""#)
        .replace("__EXTRA__", c11_alias_extra);
    let alias_ctrl_out = mink_driver::check_source("defect5_c11_alias_ctrl.mink", &c11_alias_ctrl);
    let alias_ctrl_codes: Vec<_> = alias_ctrl_out
        .diagnostics
        .iter()
        .filter_map(|d| d.code.as_deref())
        .collect();
    assert_eq!(
        alias_ctrl_codes,
        vec!["E0206"],
        "defect5_c11_alias_ctrl expected [\"E0206\"]:\n{}",
        alias_ctrl_out.render_diagnostics_plain()
    );
    let c11_alias = defect5_template
        .replace("__CT__", "Ast")
        .replace("__BODY__", r#"return "oops""#)
        .replace("__EXTRA__", c11_alias_extra);
    let alias_out = mink_driver::check_source("defect5_c11_alias.mink", &c11_alias);
    let alias_codes: Vec<_> = alias_out
        .diagnostics
        .iter()
        .filter_map(|d| d.code.as_deref())
        .collect();
    assert_eq!(
        alias_codes,
        vec!["E0206"],
        "defect5_c11_alias expected [\"E0206\"]:\n{}",
        alias_out.render_diagnostics_plain()
    );
    let ast_alias = alias_out.format_ast();
    assert!(
        ast_alias.contains("Impl SubA1 for RtFinal")
            && !ast_alias.contains("Impl Ct1 for Box1")
            && !ast_alias.contains("Impl Ct2 for Box2"),
        "defect5_c11_alias unexpected AST:\n{ast_alias}"
    );

    // 5b. Cases B & C (`RtUse` transient orig error with and without `UseSubA`):
    //     - Case B (`defect5_case_b_no_usesuba`, no `UseSubA`, no `SubA1.Bad`): per the formal
    //       P* Alpha-Equivalence Impossibility Theorem (`m4a_iter14_exp_2` §2.3 &
    //       `m4a_iter14_chal_2` `ITER14-CHAL2-DEFECT-3`), a candidate with zero positive runtime
    //       consumer and zero internal body error whose only external reference expects the
    //       fallback type is alpha-equivalent to a compile-time candidate `CtD` (`UseD`); under
    //       the uniform `ExtScore::le_all` spec contract, P* deterministically selects the
    //       0-error world (`Ok(42)`) while stripping `Ct1`/`Ct2`.
    //     - Case C (`defect5_case_c_with_usesuba`): `UseSubA` positively requires `SubA1.X = int`,
    //       so `SubA1` MUST survive and `RtUse`'s `E0206` MUST be reported (never swallowed).
    {
        let label = "defect5_case_b_no_usesuba";
        let extra_fn = "fn RtUse(x RtFinal.X) bool { return x }";
        let ctrl_b = defect5_template
            .replace("__CT__", "int")
            .replace("__BODY__", "return 0")
            .replace("__EXTRA__", extra_fn);
        let ctrl_b_out = mink_driver::check_source(&format!("{label}_ctrl.mink"), &ctrl_b);
        let ctrl_b_codes: Vec<_> = ctrl_b_out
            .diagnostics
            .iter()
            .filter_map(|d| d.code.as_deref())
            .collect();
        assert_eq!(
            ctrl_b_codes,
            vec!["E0206"],
            "`{label}` control expected [\"E0206\"]:\n{}",
            ctrl_b_out.render_diagnostics_plain()
        );

        let macro_b = defect5_template
            .replace("__CT__", "Ast")
            .replace("__BODY__", "return 0")
            .replace("__EXTRA__", extra_fn);
        let mut macro_b_out = mink_driver::check_source(&format!("{label}_macro.mink"), &macro_b);
        assert!(
            !macro_b_out.has_errors(),
            "`{label}` P* macro expected Ok(42):\n{}",
            macro_b_out.render_diagnostics_plain()
        );
        let ast_b = macro_b_out.format_ast();
        assert!(
            !ast_b.contains("Impl Ct1 for Box1") && !ast_b.contains("Impl Ct2 for Box2"),
            "`{label}` unexpected AST:\n{ast_b}"
        );
        let jit_b = macro_b_out.compile_jit().expect("case_b P* jit compile");
        assert_eq!(jit_b.call_i64("Run"), 42);
    }
    {
        let label = "defect5_case_c_with_usesuba";
        let extra_fn =
            "fn RtUse(x RtFinal.X) bool { return x }\nfn UseSubA(x RtFinal.X) int { return x }";
        let run_body = "return UseSubA(Keep!(42))";
        let ctrl_bc = defect5_template
            .replace("__CT__", "int")
            .replace("__BODY__", "return 0")
            .replace("__EXTRA__", extra_fn)
            .replace("return Keep!(42)", run_body);
        let ctrl_bc_out = mink_driver::check_source(&format!("{label}_ctrl.mink"), &ctrl_bc);
        let ctrl_bc_codes: Vec<_> = ctrl_bc_out
            .diagnostics
            .iter()
            .filter_map(|d| d.code.as_deref())
            .collect();
        assert_eq!(
            ctrl_bc_codes,
            vec!["E0206"],
            "`{label}` control expected [\"E0206\"]:\n{}",
            ctrl_bc_out.render_diagnostics_plain()
        );

        let macro_bc = defect5_template
            .replace("__CT__", "Ast")
            .replace("__BODY__", "return 0")
            .replace("__EXTRA__", extra_fn)
            .replace("return Keep!(42)", run_body);
        let macro_bc_out = mink_driver::check_source(&format!("{label}_macro.mink"), &macro_bc);
        let macro_bc_codes: Vec<_> = macro_bc_out
            .diagnostics
            .iter()
            .filter_map(|d| d.code.as_deref())
            .collect();
        assert_eq!(
            macro_bc_codes,
            vec!["E0206"],
            "`{label}` macro expected [\"E0206\"]:\n{}",
            macro_bc_out.render_diagnostics_plain()
        );
        let ast_bc = macro_bc_out.format_ast();
        assert!(
            ast_bc.contains("Impl SubA1 for RtFinal")
                && !ast_bc.contains("Impl Ct1 for Box1")
                && !ast_bc.contains("Impl Ct2 for Box2"),
            "`{label}` unexpected AST:\n{ast_bc}"
        );
    }

    // 5c. Case E: Pre-existing body error inside CT `Ct1` itself -> `Ct1`/`Ct2` strip cleanly
    //     and `Run()` succeeds with JIT `42`!
    let defect5_case_e = r#"
        package main

        type Mark interface { type Tag }
        type NeedMark[T Mark] struct { V T }
        type CtTarget struct {}
        type RtTarget struct {}
        impl Mark for CtTarget { type Tag = Ast }
        impl Mark for RtTarget { type Tag = int }

        type Box1 struct {}
        type Box2 struct {}
        type Ct1 interface { type Out; type Check1; fn CtBad(*self) int }
        type Rt1 interface { type Out }
        type Ct2 interface { type Out; type Check2 }
        type Rt2 interface { type Out }
        impl Ct1 for Box1 { type Out = CtTarget; type Check1 = NeedMark[Box2.Out]; fn CtBad(*self) int { return "oops" } }
        impl Rt1 for Box1 { type Out = RtTarget }
        impl Ct2 for Box2 { type Out = CtTarget; type Check2 = NeedMark[Box1.Out] }
        impl Rt2 for Box2 { type Out = RtTarget }

        type RtFinal struct {}
        type Carrier1 interface { type Val }
        type Other1 struct {}
        impl Carrier1 for Other1 { type Val = Box1.Out }
        type Bridge interface { type Dst }
        impl Bridge for CtTarget { type Dst = CtTarget }
        impl Bridge for RtTarget { type Dst = RtFinal }
        type ValOf1[T Carrier1] = T.Val
        type DstOf[T Bridge] = T.Dst

        type Super1 interface { type S1 }
        impl Super1 for RtFinal { type S1 = Ast }
        impl Super1 for DstOf[ValOf1[Other1]] { type S1 = int }

        type SubA1 interface { Super1; type X }
        type SubB1 interface { type X }
        impl SubA1 for RtFinal { type X = int }
        impl SubB1 for RtFinal { type X = bool }

        fn UseSubA(x RtFinal.X) int { return x }
        macro Keep(x Ast) Ast { return x }
        fn Run() int { return UseSubA(Keep!(42)) }
    "#;
    let (v_case_e, ast_case_e) = run_jit_with_ast("defect5_case_e_ct_body_err", defect5_case_e);
    assert_eq!(v_case_e, 42);
    assert!(
        ast_case_e.contains("Impl SubA1 for RtFinal")
            && !ast_case_e.contains("Impl Ct1 for Box1")
            && !ast_case_e.contains("Impl Ct2 for Box2"),
        "defect5_case_e unexpected AST:\n{ast_case_e}"
    );
}

#[test]
fn regression_m4a_iter12_chal1_bugs_1_and_2_e2e_jit_and_diags() {
    let run_jit_i64 = |label: &str, src: &str| -> i64 {
        let mut out = mink_driver::check_source(&format!("{label}.mink"), src);
        assert!(
            !out.diagnostics.has_errors(),
            "`{label}` failed:\n{}",
            out.render_diagnostics_plain()
        );
        let prog = out
            .compile_jit()
            .unwrap_or_else(|| panic!("`{label}` compile_jit failed"));
        prog.call_i64("Run")
    };

    let run_pkgs_jit_i64 = |label: &str, files: &[(&str, &str)]| -> i64 {
        let mut out = mink_driver::check_packages(files);
        assert!(
            !out.diagnostics.has_errors(),
            "`{label}` failed:\n{}",
            out.render_diagnostics_plain()
        );
        let prog = out
            .compile_jit()
            .unwrap_or_else(|| panic!("`{label}` compile_jit failed"));
        prog.call_i64("Run")
    };

    let check_no_placeholder_leak = |label: &str, out: &mink_driver::CompileOutput| {
        assert!(
            out.diagnostics.iter().all(|d| {
                !d.message.contains("__mink_ast_splice_")
                    && d.labels
                        .iter()
                        .all(|lbl| !lbl.message.contains("__mink_ast_splice_"))
                    && d.help
                        .as_deref()
                        .is_none_or(|h| !h.contains("__mink_ast_splice_"))
            }),
            "`{label}` leaked splice placeholder:\n{}",
            out.render_diagnostics_plain()
        );
    };

    // 1. BUG-1: Shadowed `(*int)(41)` (local, closure capture, package global `var int`) MUST call
    //    `Add1(41) == 42` instead of silently casting `41` into dangling pointer `0x29`!
    for &(label, src) in &[
        (
            "b1_shadow_int_local",
            r#"
            package main
            fn Add1(x int) int { return x + 1 }
            fn Run() int {
                fp := Add1
                int := &fp
                return (*int)(41)
            }
            "#,
        ),
        (
            "b1_shadow_int_closure_capture",
            r#"
            package main
            fn Add1(x int) int { return x + 1 }
            fn Run() int {
                fp := Add1
                int := &fp
                f := fn() int { return (*int)(41) }
                return f()
            }
            "#,
        ),
        (
            "b1_shadow_int_global",
            r#"
            package main
            fn Add1(x int) int { return x + 1 }
            var Fp fn(int) int = Add1
            var int *fn(int) int = &Fp
            fn Run() int { return (*int)(41) }
            "#,
        ),
    ] {
        assert_eq!(run_jit_i64(label, src), 42, "`{label}` expected 42");
    }

    // 2. BUG-1: All 9 plain non-macro runtime deref-call reproducers MUST JIT to `42`.
    let b1_local_deref_calls = r#"
        package main
        fn Add1(x int) int { return x + 1 }
        type Holder struct { Arr []*fn(int) int }
        fn Run() int {
            fp := Add1
            p := &fp
            pp := &p
            arr := []*fn(int) int{p}
            arr2 := []**fn(int) int{pp}
            a := []int{0}
            s := Holder{Arr: arr}
            Option := arr
            int := 0
            A := 0
            idx := 0
            ip := &idx

            r1 := (*arr[int])(41)
            r2 := (*arr[*ip])(41)
            r3 := (*arr[(int)])(41)
            r4 := (*arr[a[int]])(41)
            r5 := (*s.Arr[int])(41)
            r6 := ((*arr[int]))(41)
            r7 := (**arr2[int])(41)
            r8 := (*Option[A])(41)

            // Also verify `(*arr[*int])(41)` with `int` itself a `*int` pointer!
            r9 := 0
            {
                z := 0
                int := &z
                r9 = (*arr[*int])(41)
            }

            if r1 == 42 && r2 == 42 && r3 == 42 && r4 == 42 && r5 == 42 &&
                r6 == 42 && r7 == 42 && r8 == 42 && r9 == 42 {
                return 42
            }
            return 0
        }
    "#;
    assert_eq!(
        run_jit_i64("b1_all_local_deref_calls", b1_local_deref_calls),
        42
    );

    // Cross-package `(*dep.GlobalArr[int])(41)` + `(*dep.Box[dep.A])(p)` positive control:
    assert_eq!(
        run_pkgs_jit_i64(
            "b1_cross_pkg_deref_and_conv",
            &[
                (
                    "dep/dep.mink",
                    r#"
                    package dep
                    type A int
                    type Box[T] struct { V T }
                    fn Add1(x int) int { return x + 1 }
                    var Fp fn(int) int = Add1
                    var GlobalArr []*fn(int) int = []*fn(int) int{&Fp}
                    "#,
                ),
                (
                    "main.mink",
                    r#"
                    package main
                    import "dep"
                    type PBox *dep.Box[dep.A]
                    fn Run() int {
                        r := 0
                        {
                            int := 0
                            r = (*dep.GlobalArr[int])(41)
                        }
                        v := dep.Box[dep.A]{V: dep.A(42)}
                        q := (*dep.Box[dep.A])(PBox(&v))
                        if r == 42 && int((*q).V) == 42 { return 42 }
                        return 0
                    }
                    "#,
                ),
            ],
        ),
        42
    );

    // 3. BUG-1: Positive pointer `TypeConv` controls (builtin primitives, parenthesized/nested
    //    pointers, generics, `Option`/`Result`, aliases, type params, assoc types, `Self`,
    //    slices/arrays).
    let b1_ptr_typeconv_controls = r#"
        package main
        type A int
        type Box[T] struct { V T }
        type Alias[T] = Box[T]
        type HasItem interface { type Item }
        type Carrier struct {}
        impl HasItem for Carrier { type Item = A }
        impl HasItem for Box[int] { type Item = int }

        type PInt *int
        type PPInt **int
        type PStr *string
        type PBool *bool
        type PBoxInt *Box[int]
        type PBoxA *Box[A]
        type POptInt *Option[int]
        type POptA *Option[A]
        type PRes *Result[int, string]
        type PSlice *[]int
        type PArr *[2]int

        type SelfBox struct { V int }
        type PSelf *SelfBox
        impl SelfBox {
            fn CastSelf(p PSelf) *Self {
                return (*Self)(p)
            }
        }

        fn CastT[T](p *T) *T { return (*T)(p) }
        fn CastItem[T HasItem](p *T.Item) *T.Item { return (*T.Item)(p) }

        fn Run() int {
            x := 42
            px := &x
            ppx := &px
            q1 := (*int)(PInt(px))
            q2 := ((*int))(PInt(px))
            q3 := (*(int))(PInt(px))
            q4 := ((*(int)))(PInt(px))
            q5 := ((**int))(PPInt(ppx))
            q6 := (*(*int))(PPInt(ppx))

            s := "ok"
            qs := (*string)(PStr(&s))
            b := true
            qb := (*(bool))(PBool(&b))

            bi := Box[int]{V: 42}
            qbi1 := (*Box[int])(PBoxInt(&bi))
            qbi2 := ((*Box[int]))(PBoxInt(&bi))
            qbi3 := (*(Box[int]))(PBoxInt(&bi))

            ba := Box[A]{V: A(42)}
            qba := (*Alias[A])(PBoxA(&ba))

            oi := Some(42)
            qoi := (*Option[int])(POptInt(&oi))
            oa := Some(A(42))
            qoa := (*Option[A])(POptA(&oa))
            ri := Result[int, string].Ok(42)
            qri := (*Result[int, string])(PRes(&ri))

            a := A(42)
            qt := CastT[int](&x)
            qi := CastItem[Carrier](&a)
            qassoc := (*Box[int].Item)(PInt(&x))

            sb := SelfBox{V: 42}
            qself := SelfBox.CastSelf(PSelf(&sb))

            sl := []int{42}
            qsl := (*[]int)(PSlice(&sl))
            ar := [2]int{42, 1}
            qar := (*[2]int)(PArr(&ar))

            oi_val := 0
            match *qoi {
                Some(v) => { oi_val = v }
                None => {}
            }
            oa_val := 0
            match *qoa {
                Some(v) => { oa_val = int(v) }
                None => {}
            }
            ri_val := 0
            match *qri {
                Ok(v) => { ri_val = v }
                Err(_) => {}
            }

            if *q1 == 42 && *q2 == 42 && *q3 == 42 && *q4 == 42 && **q5 == 42 && **q6 == 42 &&
                len(*qs) == 2 && *qb &&
                (*qbi1).V == 42 && (*qbi2).V == 42 && (*qbi3).V == 42 &&
                int((*qba).V) == 42 && oi_val == 42 && oa_val == 42 && ri_val == 42 &&
                *qt == 42 && int(*qi) == 42 && *qassoc == 42 &&
                (*qself).V == 42 && (*qsl)[0] == 42 && (*qar)[0] == 42 {
                return 42
            }
            return 0
        }
    "#;
    assert_eq!(
        run_jit_i64("b1_ptr_typeconv_controls", b1_ptr_typeconv_controls),
        42
    );

    // 4. BUG-1: Shadowed non-pointer `int := 5; _ = (*int)(41)` MUST emit `E0237` (not silently cast!).
    {
        let out = mink_driver::check_source(
            "b1_shadow_non_ptr_e0237.mink",
            r#"
            package main
            fn Run() int {
                int := 5
                _ = (*int)(41)
                return 0
            }
            "#,
        );
        let codes: Vec<_> = out
            .diagnostics
            .iter()
            .filter_map(|d| d.code.as_deref())
            .collect();
        assert!(
            codes.contains(&"E0237"),
            "b1_shadow_non_ptr_e0237 expected E0237, got {codes:?}:\n{}",
            out.render_diagnostics_plain()
        );
    }

    // 5. BUG-1: Spliced macro JIT `42` & spliced pointer `E0272` controls (0 leaks).
    let b1_spliced_jit = r#"
        package main
        fn Add1(x int) int { return x + 1 }
        macro CallDeref() Ast {
            p := ast_call_ident("p")
            arr := ast_call_ident("arr")
            idx := ast_parse_expr("0")
            return ast_parse_expr("(*" + ast_splice(p) + ")(20) + (*" + ast_splice(arr) + "[" + ast_splice(idx) + "])(20)")
        }
        fn Run() int {
            fp := Add1
            p := &fp
            arr := []*fn(int) int{p}
            return CallDeref!()
        }
    "#;
    assert_eq!(run_jit_i64("b1_spliced_jit", b1_spliced_jit), 42);

    for &(label, frag) in &[
        (
            "b1_e2e_neg_ptr_slice_e0",
            r#"(*[]" + ast_splice(e) + ")(p)"#,
        ),
        (
            "b1_e2e_neg_ptr_opt_slice_e0",
            r#"(*Option[[]" + ast_splice(e) + "])(p)"#,
        ),
    ] {
        let src = format!(
            r#"
            package main
            macro Bad() Ast {{
                e := ast_parse_expr("1 + 2")
                p := ast_call_ident("p")
                return ast_parse_stmt("_ = {frag}")
            }}
            fn Run() int {{ x := 0; p := &x; _ = p; Bad!(); return 0 }}
            "#
        );
        let out = mink_driver::check_source(&format!("{label}.mink"), &src);
        let codes: Vec<_> = out
            .diagnostics
            .iter()
            .filter_map(|d| d.code.as_deref())
            .collect();
        assert_eq!(
            codes,
            vec!["E0272"],
            "`{label}` expected exact [\"E0272\"], got {codes:?}:\n{}",
            out.render_diagnostics_plain()
        );
        check_no_placeholder_leak(label, &out);
    }

    // 6. BUG-2: Full-pipeline Macro E2E reproducers — MUST emit single `E0272` on the bad splice
    //    only (NEVER blaming valid `for <b>` or leaking `__mink_ast_splice_`).
    for &(label, src, exact_single_e0272) in &[
        (
            "b2_e2e_complete_ret_e0",
            r#"
            package main
            macro Bad() Ast {
                b := ast_parse_stmt("{ break }")
                e := ast_parse_expr("1 + 2")
                return ast_parse_stmt("for " + ast_splice(b) + "; false; _ = fn() " + ast_splice(e) + " { _ = 1 }")
            }
            fn Run() int { Bad!(); return 0 }
            "#,
            true,
        ),
        (
            "b2_e2e_complete_ret_slice_e0",
            r#"
            package main
            macro Bad() Ast {
                b := ast_parse_stmt("{ break }")
                e := ast_parse_expr("1 + 2")
                return ast_parse_stmt("for " + ast_splice(b) + "; false; _ = fn() []" + ast_splice(e) + " { _ = 1 }")
            }
            fn Run() int { Bad!(); return 0 }
            "#,
            true,
        ),
        (
            "b2_e2e_complete_ret_stmt_dot_foo",
            r#"
            package main
            macro Bad() Ast {
                b := ast_parse_stmt("{ break }")
                s := ast_parse_stmt("x := 42")
                return ast_parse_stmt("for " + ast_splice(b) + "; false; _ = fn() " + ast_splice(s) + ".Foo { _ = 1 }")
            }
            fn Run() int { Bad!(); return 0 }
            "#,
            true,
        ),
        (
            "b2_e2e_complete_ret_stmt_bracket_int",
            r#"
            package main
            macro Bad() Ast {
                b := ast_parse_stmt("{ break }")
                s := ast_parse_stmt("x := 42")
                return ast_parse_stmt("for " + ast_splice(b) + "; false; _ = fn() " + ast_splice(s) + "[int] { _ = 1 }")
            }
            fn Run() int { Bad!(); return 0 }
            "#,
            true,
        ),
        (
            "b2_e2e_incomplete_ret_slice_stmt",
            r#"
            package main
            macro Bad() Ast {
                b := ast_parse_stmt("{ break }")
                s := ast_parse_stmt("x := 42")
                return ast_parse_stmt("for " + ast_splice(b) + "; false; _ = fn() []" + ast_splice(s))
            }
            fn Run() int { Bad!(); return 0 }
            "#,
            false,
        ),
        (
            "b2_e2e_incomplete_ret_inferred_arr_stmt",
            r#"
            package main
            macro Bad() Ast {
                b := ast_parse_stmt("{ break }")
                s := ast_parse_stmt("x := 42")
                return ast_parse_stmt("for " + ast_splice(b) + "; false; _ = fn() [...]" + ast_splice(s))
            }
            fn Run() int { Bad!(); return 0 }
            "#,
            false,
        ),
    ] {
        let out = mink_driver::check_source(&format!("{label}.mink"), src);
        let codes: Vec<_> = out
            .diagnostics
            .iter()
            .filter_map(|d| d.code.as_deref())
            .collect();
        if exact_single_e0272 {
            assert_eq!(
                codes,
                vec!["E0272"],
                "`{label}` expected exact [\"E0272\"], got {codes:?}:\n{}",
                out.render_diagnostics_plain()
            );
        } else {
            let e0272_count = codes.iter().filter(|&&c| c == "E0272").count();
            assert_eq!(
                e0272_count,
                1,
                "`{label}` expected exactly 1 E0272 (never blaming `b`), got {codes:?}:\n{}",
                out.render_diagnostics_plain()
            );
        }
        check_no_placeholder_leak(label, &out);
    }

    // 7. BUG-2: Trailing-body Macro E2E JIT `42` control.
    let b2_trailing_jit = r#"
        package main
        macro GenLoop() Ast {
            x := ast_splice(ast_call_ident("x"))
            b := ast_parse_stmt("{ " + x + " = 42; i += 1 }")
            return ast_parse_stmt("for i := 0; i < 1; _ = fn() int { return 1 } " + ast_splice(b))
        }
        fn Run() int {
            x := 0
            GenLoop!()
            return x
        }
    "#;
    assert_eq!(run_jit_i64("b2_trailing_jit", b2_trailing_jit), 42);
}

#[test]
fn regression_m4a_iter12_chal1_bugs_3_and_4_e2e_jit_and_diags() {
    let run_jit_i64 = |label: &str, src: &str| -> i64 {
        let mut out = mink_driver::check_source(&format!("{label}.mink"), src);
        assert!(
            !out.diagnostics.has_errors(),
            "`{label}` failed:\n{}",
            out.render_diagnostics_plain()
        );
        let prog = out
            .compile_jit()
            .unwrap_or_else(|| panic!("`{label}` compile_jit failed"));
        prog.call_i64("Run")
    };

    let run_pkgs_jit_i64 = |label: &str, files: &[(&str, &str)]| -> i64 {
        let mut out = mink_driver::check_packages(files);
        assert!(
            !out.diagnostics.has_errors(),
            "`{label}` failed:\n{}",
            out.render_diagnostics_plain()
        );
        let prog = out
            .compile_jit()
            .unwrap_or_else(|| panic!("`{label}` compile_jit failed"));
        prog.call_i64("Run")
    };

    // 1. BUG-3: Multi-package E2E where type param `dep` shadows imported package `dep` exporting
    //    colliding `Item`, `Make`, `G`, `A`, `Box[T]`, `Wrap[T]`, plus non-shadowing controls!
    let dep_pkg = r#"
        package dep
        type Item struct { Bad bool }
        type A int
        type Box[T] struct { V T }
        type Wrap[T] T
        type Holder struct { Fn fn(int) int }
        type HasItem interface { type Item }
        impl HasItem for Box[A] { type Item = A }
        fn Make() int { return 999 }
        fn Add1(x int) int { return x + 1 }
        var G int = 777
        var GlobalS Holder = Holder{Fn: Add1}
    "#;

    let bug3_main = r#"
        package main
        import "dep"

        type LocalA int
        type LocalBox[T] struct { V T }
        impl[T] LocalBox[T] {
            fn New(v T) LocalBox[T] { return LocalBox[T]{V: v} }
        }
        type LocalWrap[T] T

        type HasItem interface { type Item }
        type Maker interface { fn Make() int }
        type Carrier struct {}
        impl HasItem for Carrier { type Item = LocalA }
        impl Maker for Carrier { fn Make() int { return 42 } }

        fn RunShadow[dep HasItem + Maker](c dep, x dep.Item, p *dep.Item, pp **dep.Item, cp *dep) int {
            m := dep.Make()
            a1 := dep.Item(x)
            a2 := (dep.Item)(x)
            p1 := (*dep.Item)(p)
            pp1 := (**dep.Item)(pp)
            c1 := dep(c)
            c2 := (dep)(c)
            cp1 := (*dep)(cp)
            bx := LocalBox[dep.Item].New(a1)
            pbx := (*LocalBox[dep.Item])(&bx)
            w := (LocalWrap[dep.Item])(a2)
            _ = c1
            _ = c2
            _ = cp1
            _ = p1
            _ = pp1
            _ = pbx
            _ = w
            cl := fn() int {
                _ = (dep.Item)(x)
                _ = (*dep.Item)(p)
                return dep.Make()
            }
            if m == 42 && cl() == 42 { return 42 }
            return 0
        }

        type PDepBox *dep.Box[dep.A]

        fn Run() int {
            c := Carrier{}
            a := LocalA(42)
            pa := &a
            ppa := &pa
            r_shadow := RunShadow[Carrier](c, a, pa, ppa, &c)

            // Non-shadowing controls: `dep` still resolves to imported package `dep`.
            r_pkg_fn := dep.Make()
            db := dep.Box[dep.A]{V: dep.A(42)}
            pdb := (*dep.Box[dep.A])(PDepBox(&db))
            da1 := dep.Box[dep.A].Item(42)
            da2 := (dep.Box[dep.A].Item)(42)

            if r_shadow == 42 && r_pkg_fn == 999 && int((*pdb).V) == 42 &&
                int(da1) == 42 && int(da2) == 42 {
                return 42
            }
            return 0
        }
    "#;
    assert_eq!(
        run_pkgs_jit_i64(
            "b3_type_param_shadowing_imported_pkg",
            &[("dep/dep.mink", dep_pkg), ("main.mink", bug3_main)],
        ),
        42
    );

    // BUG-3 negatives: bare `dep` in value position and `dep.G` MUST NOT leak imported package `dep`.
    for &(label, main_src) in &[
        (
            "b3_neg_bare_dep_value",
            r#"
            package main
            import "dep"
            type HasItem interface { type Item }
            fn F[dep HasItem]() int {
                _ = dep
                return 0
            }
            fn Run() int { _ = dep.G; return 0 }
            "#,
        ),
        (
            "b3_neg_dep_g_no_leak",
            r#"
            package main
            import "dep"
            type HasItem interface { type Item }
            fn F[dep HasItem]() int {
                return dep.G
            }
            fn Run() int { _ = dep.G; return 0 }
            "#,
        ),
    ] {
        let out =
            mink_driver::check_packages(&[("dep/dep.mink", dep_pkg), ("main.mink", main_src)]);
        assert!(
            out.diagnostics.has_errors(),
            "`{label}` expected diagnostic error, got 0 errors"
        );
    }

    // 2. BUG-4: Full positive E2E matrix — `T(x)`/`(T)(x)`/`((T))(x)`, `Self(x)`/`(Self)(x)`
    //    (inherent, generic inherent, interface impl, default interface method), `Self.Out(x)`/
    //    `(Self.Out)(x)` (impl, subinterface super assoc, default interface method), `T.Item(x)`/
    //    `(T.Item)(x)`, `Carrier.Item(x)`/`(Carrier.Item)(x)`, `Box[A].Item(x)`/`(Box[A].Item)(x)`,
    //    `int.Out(x)`/`(int.Out)(x)`, `Option[int].Out(x)`/`(Option[int].Out)(x)`, chained
    //    `Carrier.Item.Sub(x)` / `Self.Out.Sub(x)` / `T.Item.Sub(x)`.
    let bug4_pos = r#"
        package main

        type A int
        type MyNum int
        impl MyNum {
            fn Make(x int) Self {
                a := Self(x)
                b := (Self)(int(a))
                return b
            }
        }

        type GenWrap[T] T
        impl[T] GenWrap[T] {
            fn Wrap(v T) Self {
                a := Self(v)
                return (Self)(a)
            }
        }

        type HasOut interface {
            type Out
            fn DefaultCast(x Self) Self {
                return Self(x)
            }
            fn DefaultOut(x Self.Out) Self.Out {
                a := Self.Out(x)
                return (Self.Out)(a)
            }
            fn MakeOut(x int) Self.Out
        }

        type SubOut interface {
            HasOut
            fn SuperCast(x Self.Out) Self.Out
        }

        type Mid struct {}
        type HasSub interface { type Sub }
        impl HasSub for Mid { type Sub = A }
        type HasSub2 interface { type Sub2 }
        impl[X] HasSub2 for X { type Sub2 = int }

        type Carrier struct {}
        impl HasOut for Carrier {
            type Out = MyNum
            fn MakeOut(x int) Self.Out {
                a := Self.Out(x)
                return (Self.Out)(int(a))
            }
        }
        impl SubOut for Carrier {
            fn SuperCast(x Self.Out) Self.Out {
                a := Self.Out(x)
                return (Self.Out)(a)
            }
        }

        type DeepCarrier struct {}
        type DeepIface interface {
            type Out
            fn MakeSub(x int) int
        }
        impl DeepIface for DeepCarrier {
            type Out = Mid
            fn MakeSub(x int) int {
                return int(Self.Out.Sub(x))
            }
        }

        type HasItem interface { type Item }
        type Box[T] struct { V T }
        impl HasItem for Carrier { type Item = Mid }
        impl HasItem for Box[A] { type Item = A }
        impl HasOut for int {
            type Out = A
            fn MakeOut(x int) Self.Out { return Self.Out(x) }
        }
        impl HasOut for Option[int] {
            type Out = A
            fn MakeOut(x int) Self.Out { return Self.Out(x) }
        }

        fn IdT[T](x T) T {
            a := T(x)
            b := (T)(a)
            return ((T))(b)
        }
        fn IdItem[T HasItem](x T.Item) T.Item {
            a := T.Item(x)
            return (T.Item)(a)
        }
        fn IdChainedT[T HasItem](x T.Item.Sub2) T.Item.Sub2 {
            return T.Item.Sub2(x)
        }

        fn Run() int {
            r1 := IdT[int](42)
            r2 := int(MyNum.Make(42))
            r3 := GenWrap[int].Wrap(42)
            _ = r3
            c := Carrier{}
            _ = Carrier.DefaultCast(c)
            r4 := int(Carrier.DefaultOut(MyNum(42)))
            r5 := int(Carrier.MakeOut(42))
            r6 := int(Carrier.SuperCast(MyNum(42)))
            _ = IdItem[Carrier](Mid{})
            r7 := int(Box[A].Item(42))
            r8 := int((Box[A].Item)(42))
            r9 := int(Carrier.Out(42))
            r10 := int((Carrier.Out)(42))
            r11 := int(int.Out(42))
            r12 := int((int.Out)(42))
            r13 := int(Option[int].Out(42))
            r14 := int((Option[int].Out)(42))
            r15 := int(Carrier.Item.Sub(42))
            r16 := DeepCarrier.MakeSub(42)
            r17 := IdChainedT[Box[A]](42)

            if r1 == 42 && r2 == 42 && r4 == 42 && r5 == 42 && r6 == 42 &&
                r7 == 42 && r8 == 42 && r9 == 42 && r10 == 42 && r11 == 42 &&
                r12 == 42 && r13 == 42 && r14 == 42 && r15 == 42 && r16 == 42 &&
                r17 == 42 {
                return 42
            }
            return 0
        }
    "#;
    assert_eq!(run_jit_i64("b4_positive_matrix", bug4_pos), 42);

    // 3. BUG-4: Zero-regression controls (enum unit-variant method calls, `Option[int].None.IsNone()`,
    //    alias enum variant, parenthesized field fn calls, local var shadowing `T`, type param
    //    shadowing prelude `Some`).
    let bug4_controls_main = r#"
        package main
        import "dep"

        type Color enum {
            Red
            Blue
        }
        impl Color {
            fn ToInt(self) int {
                match self {
                    Color.Red => { return 42 }
                    Color.Blue => { return 0 }
                }
            }
        }
        type AliasColor = Color
        type CheckOpt interface { fn IsNone(self) bool }
        impl CheckOpt for Option[int] {
            fn IsNone(self) bool {
                match self {
                    None => { return true }
                    Some(_) => { return false }
                }
            }
        }

        type Holder struct { Fn fn(int) int }
        fn Add1(x int) int { return x + 1 }
        var GlobalS Holder = Holder{Fn: Add1}

        fn ShadowT[T](x T) int {
            _ = x
            T := Add1
            return T(41)
        }
        fn ShadowPrelude[Some](x Some) Some {
            return Some(x)
        }

        fn Run() int {
            r1 := Color.Red.ToInt()
            r2 := AliasColor.Red.ToInt()
            b3 := Option[int].None.IsNone()
            local_s := Holder{Fn: Add1}
            r4 := (local_s.Fn)(41)
            r5 := (GlobalS.Fn)(41)
            r6 := (dep.GlobalS.Fn)(41)
            arr := []Holder{local_s}
            int := 0
            r7 := (arr[int].Fn)(41)
            r8 := ShadowT[int](0)
            r9 := ShadowPrelude[int](42)
            if r1 == 42 && r2 == 42 && b3 && r4 == 42 && r5 == 42 &&
                r6 == 42 && r7 == 42 && r8 == 42 && r9 == 42 {
                return 42
            }
            return 0
        }
    "#;
    assert_eq!(
        run_pkgs_jit_i64(
            "b4_zero_regression_controls",
            &[("dep/dep.mink", dep_pkg), ("main.mink", bug4_controls_main)],
        ),
        42
    );

    // 4. BUG-4: Negative diagnostic parity (`E0202`, `E0242`, `E0233`, `E0257`, `E0288`, `E0255`, `E0256`, `E0280`).
    for &(label, src, expected_code) in &[
        (
            "b4_neg_self_outside_impl_e0202",
            "package main\nfn F(x int) { _ = Self(x) }\n",
            "E0202",
        ),
        (
            "b4_neg_tparam_targs_e0242",
            "package main\nfn F[T](x T) { _ = T[int](x) }\n",
            "E0242",
        ),
        (
            "b4_neg_self_targs_e0242",
            "package main\ntype N int\nimpl N { fn F(x int) { _ = Self[int](x) } }\n",
            "E0242",
        ),
        (
            "b4_neg_tparam_assoc_targs_e0242",
            "package main\ntype H interface { type Item }\nfn F[T H](x T.Item) { _ = T.Item[int](x) }\n",
            "E0242",
        ),
        (
            "b4_neg_concrete_assoc_targs_e0242",
            "package main\ntype H interface { type Item }\ntype C struct {}\nimpl H for C { type Item = int }\nfn F() { _ = C.Item[int](1) }\n",
            "E0242",
        ),
        (
            "b4_neg_tparam_missing_assoc_e0233",
            "package main\ntype H interface { type Item }\nfn F[T H](x int) { _ = T.Missing(x) }\n",
            "E0233",
        ),
        (
            "b4_neg_ambig_assoc_conv_e0257",
            "package main\ntype I1 interface { type Item }\ntype I2 interface { type Item }\nfn F[T I1 + I2](x int) { _ = T.Item(x) }\n",
            "E0257",
        ),
        (
            "b4_neg_ambig_assoc_paren_conv_e0257",
            "package main\ntype I1 interface { type Item }\ntype I2 interface { type Item }\nfn F[T I1 + I2](x int) { _ = (T.Item)(x) }\n",
            "E0257",
        ),
        (
            "b4_neg_invalid_generic_cast_e0288",
            "package main\nfn F[T](x int) T { return T(x) }\n",
            "E0288",
        ),
        (
            "b4_neg_conv_arity_e0288",
            "package main\nfn F[T](x T) T { return T(x, x) }\n",
            "E0288",
        ),
        (
            "b4_neg_go_on_tparam_conv_e0280",
            "package main\nfn F[T](x T) { go T(x) }\n",
            "E0280",
        ),
        (
            "b4_neg_defer_on_assoc_conv_e0249",
            "package main\ntype H interface { type Item }\ntype C struct {}\nimpl H for C { type Item = int }\nfn F() { defer C.Item(1) }\n",
            "E0249",
        ),
        (
            "b4_neg_non_obj_safe_assoc_e0255",
            "package main\ntype NonObj interface { fn Clone(self) Self }\ntype H interface { type Item }\ntype C struct {}\nimpl H for C { type Item = NonObj }\nfn F(x int) { _ = C.Item(x) }\n",
            "E0255",
        ),
        (
            "b4_neg_bound_fail_box_assoc_e0256",
            "package main\ntype Mark interface {}\ntype Bad struct {}\ntype Bounded[T Mark] struct { V T }\ntype H interface { type Item }\nimpl[T Mark] H for Bounded[T] { type Item = int }\nfn F() { _ = (Bounded[Bad].Item)(1) }\n",
            "E0256",
        ),
    ] {
        let out = mink_driver::check_source(&format!("{label}.mink"), src);
        let codes: Vec<_> = out
            .diagnostics
            .iter()
            .filter_map(|d| d.code.as_deref())
            .collect();
        assert!(
            codes.contains(&expected_code),
            "`{label}` expected `{expected_code}`, got {codes:?}:\n{}",
            out.render_diagnostics_plain()
        );
    }
}

#[test]
fn regression_m4a_iter13_verify_ct_candidates_all_8_findings_and_siblings() {
    let run_jit_with_ast = |label: &str, src: &str| -> (i64, String) {
        let mut out = mink_driver::check_source(&format!("{label}.mink"), src);
        assert!(
            !out.diagnostics.has_errors(),
            "`{label}` failed:\n{}",
            out.render_diagnostics_plain()
        );
        let ast_text = out.format_ast();
        let prog = out
            .compile_jit()
            .unwrap_or_else(|| panic!("`{label}` compile_jit failed"));
        (prog.call_i64("Run"), ast_text)
    };

    let run_control_and_macro = |label: &str, template: &str| -> String {
        let ctrl_src = template.replace("__CT__", "int");
        let (ctrl_val, _) = run_jit_with_ast(&format!("{label}_ctrl"), &ctrl_src);
        assert_eq!(ctrl_val, 42, "`{label}` non-macro control expected 42");
        let macro_src = template.replace("__CT__", "Ast");
        let (macro_val, macro_ast) = run_jit_with_ast(&format!("{label}_macro"), &macro_src);
        assert_eq!(macro_val, 42, "`{label}` macro expected 42");
        macro_ast
    };

    // Helper generating a `6B-lethal` cluster (`k` = 1, 2, ...) sharing `Mark`/`NeedMark`/
    // `CtTarget`/`RtTarget`/`CtVal`/`Bridge`/`DstOf`.
    let make_6b_lethal_cluster = |k: usize, swap_order: bool| -> String {
        let sub_a = format!(
            r#"
        type SubA{k} interface {{ Super1_{k}; SuperW{k}; type X; type Y }}
        type SubB{k} interface {{ type X; type Y }}
        impl SubA{k} for Rt{k}Fin {{ type X = int; type Y = CtVal }}
        impl SubB{k} for Rt{k}Fin {{ type X = bool; type Y = int }}
            "#
        );
        let ct_w = format!(
            r#"
        type BoxW{k} struct {{}}
        type CtW{k} interface {{ type Out; type CheckW }}
        type RtW{k} interface {{ type Out }}
        impl CtW{k} for BoxW{k} {{ type Out = CtTarget; type CheckW = NeedMark[Rt{k}Fin.Y] }}
        impl RtW{k} for BoxW{k} {{ type Out = RtTarget }}
            "#
        );
        let (first, second) = if swap_order {
            (ct_w, sub_a)
        } else {
            (sub_a, ct_w)
        };
        format!(
            r#"
        type CtDummy{k} struct {{}}
        type Rt{k}Fin struct {{}}
        type Bridge{k} interface {{ type Dst }}
        impl Bridge{k} for CtTarget {{ type Dst = CtDummy{k} }}
        impl Bridge{k} for RtTarget {{ type Dst = Rt{k}Fin }}
        type DstOf{k}[T Bridge{k}] = T.Dst

        type Box1_{k} struct {{}}
        type Box2_{k} struct {{}}
        type Ct1_{k} interface {{ type Out; type Check1 }}
        type Rt1_{k} interface {{ type Out }}
        type Ct2_{k} interface {{ type Out; type Check2 }}
        type Rt2_{k} interface {{ type Out }}
        impl Ct1_{k} for Box1_{k} {{ type Out = CtTarget; type Check1 = NeedMark[Box2_{k}.Out] }}
        impl Rt1_{k} for Box1_{k} {{ type Out = RtTarget }}
        impl Ct2_{k} for Box2_{k} {{ type Out = CtTarget; type Check2 = NeedMark[Box1_{k}.Out] }}
        impl Rt2_{k} for Box2_{k} {{ type Out = RtTarget }}

        type Carrier1_{k} interface {{ type Val }}
        type Other1_{k} struct {{}}
        impl Carrier1_{k} for Other1_{k} {{ type Val = Box1_{k}.Out }}
        type ValOf1_{k}[T Carrier1_{k}] = T.Val

        type Super1_{k} interface {{ type S1 }}
        impl Super1_{k} for Rt{k}Fin {{ type S1 = __CT__ }}
        impl Super1_{k} for DstOf{k}[ValOf1_{k}[Other1_{k}]] {{ type S1 = int }}

        type CarrierW{k} interface {{ type Val }}
        type OtherW{k} struct {{}}
        impl CarrierW{k} for OtherW{k} {{ type Val = BoxW{k}.Out }}
        type ValOfW{k}[T CarrierW{k}] = T.Val

        type SuperW{k} interface {{ type SW }}
        impl SuperW{k} for Rt{k}Fin {{ type SW = __CT__ }}
        impl SuperW{k} for DstOf{k}[ValOfW{k}[OtherW{k}]] {{ type SW = int }}
        {first}
        {second}
            "#
        )
    };

    // Helper generating a `6B-PURE` / `C7-PURE` cluster (`SubA_k <-> CtW_k` mutual cycle).
    let make_c7_pure_cluster = |k: usize, swap_order: bool| -> String {
        let sub_a = format!(
            r#"
        type SubA{k} interface {{ SuperW{k}; type X; type Y }}
        type SubB{k} interface {{ type X; type Y }}
        impl SubA{k} for Rt{k}Fin {{ type X = int; type Y = CtVal }}
        impl SubB{k} for Rt{k}Fin {{ type X = bool; type Y = int }}
            "#
        );
        let ct_w = format!(
            r#"
        type BoxW{k} struct {{}}
        type CtW{k} interface {{ type Out; type CheckW }}
        type RtW{k} interface {{ type Out }}
        impl CtW{k} for BoxW{k} {{ type Out = CtTarget; type CheckW = NeedMark[Rt{k}Fin.Y] }}
        impl RtW{k} for BoxW{k} {{ type Out = RtTarget }}
            "#
        );
        let (first, second) = if swap_order {
            (ct_w, sub_a)
        } else {
            (sub_a, ct_w)
        };
        format!(
            r#"
        type CtDummy{k} struct {{}}
        type Rt{k}Fin struct {{}}
        type Bridge{k} interface {{ type Dst }}
        impl Bridge{k} for CtTarget {{ type Dst = CtDummy{k} }}
        impl Bridge{k} for RtTarget {{ type Dst = Rt{k}Fin }}
        type DstOf{k}[T Bridge{k}] = T.Dst

        type CarrierW{k} interface {{ type Val }}
        type OtherW{k} struct {{}}
        impl CarrierW{k} for OtherW{k} {{ type Val = BoxW{k}.Out }}
        type ValOfW{k}[T CarrierW{k}] = T.Val

        type SuperW{k} interface {{ type SW }}
        impl SuperW{k} for Rt{k}Fin {{ type SW = __CT__ }}
        impl SuperW{k} for DstOf{k}[ValOfW{k}[OtherW{k}]] {{ type SW = int }}
        {first}
        {second}
            "#
        )
    };

    let make_noise_cycle = |k: usize| -> String {
        format!(
            r#"
        type NBox1_{k} struct {{}}
        type NBox2_{k} struct {{}}
        type NCt1_{k} interface {{ type Out; type Check1 }}
        type NRt1_{k} interface {{ type Out }}
        type NCt2_{k} interface {{ type Out; type Check2 }}
        type NRt2_{k} interface {{ type Out }}
        impl NCt1_{k} for NBox1_{k} {{ type Out = CtTarget; type Check1 = NeedMark[NBox2_{k}.Out] }}
        impl NRt1_{k} for NBox1_{k} {{ type Out = RtTarget }}
        impl NCt2_{k} for NBox2_{k} {{ type Out = CtTarget; type Check2 = NeedMark[NBox1_{k}.Out] }}
        impl NRt2_{k} for NBox2_{k} {{ type Out = RtTarget }}
            "#
        )
    };

    let common_preamble = r#"
        package main

        type Mark interface { type Tag }
        type NeedMark[T Mark] struct { V T }
        type CtTarget struct {}
        type RtTarget struct {}
        type CtVal struct {}
        impl Mark for CtTarget { type Tag = __CT__ }
        impl Mark for CtVal { type Tag = __CT__ }
        impl Mark for RtTarget { type Tag = int }
        impl Mark for int { type Tag = int }
    "#;

    // 1. ITER12-CHAL2-DEFECT-1 (`ATTACK_A1` [`6B-lethal`] & `ATTACK_A2` [`6B-PURE`]):
    //    Single-cluster worsening (`fn Same(a Rt1Fin.X, b Rt2Fin.X) bool { return a == b }`)
    //    must NOT exclude `SubA1`/`SubA2` from conjunctive search or brand them `bad_cands`.
    for (label, c1, c2) in [
        (
            "iter13_chal2_d1_attack_a1_6b_lethal",
            make_6b_lethal_cluster(1, false),
            make_6b_lethal_cluster(2, false),
        ),
        (
            "iter13_chal2_d1_attack_a2_6b_pure",
            make_c7_pure_cluster(1, false),
            make_c7_pure_cluster(2, false),
        ),
    ] {
        let src = format!(
            r#"
            {common_preamble}
            {c1}
            {c2}
            type Pair[A, B] struct {{ A A; B B }}
            type AndGate interface {{ type Out }}
            impl AndGate for Pair[int, int] {{ type Out = int }}
            impl AndGate for Pair[int, bool] {{ type Out = bool }}
            impl AndGate for Pair[bool, int] {{ type Out = bool }}
            impl AndGate for Pair[bool, bool] {{ type Out = bool }}
            type AndOf[T AndGate] = T.Out

            fn Same(a Rt1Fin.X, b Rt2Fin.X) bool {{ return a == b }}
            fn UseAnd(x AndOf[Pair[Rt1Fin.X, Rt2Fin.X]]) int {{ return x }}
            macro Keep(x Ast) Ast {{ return x }}
            fn Run() int {{ return UseAnd(Keep!(42)) }}
            "#
        );
        let ast = run_control_and_macro(label, &src);
        assert!(
            ast.contains("Impl SubA1 for Rt1Fin")
                && ast.contains("Impl SubA2 for Rt2Fin")
                && !ast.contains("Impl CtW1 for BoxW1")
                && !ast.contains("Impl CtW2 for BoxW2"),
            "`{label}` unexpected AST:\n{ast}"
        );
    }

    // 2a. ITER12-CHAL2-DEFECT-2 (`ATTACK_B1` 1-hop): Multi-candidate barrier `C1` + 2-victim-guarded
    //     hidden `CtW` discovered via `discover_pinned_candidates` Probes B2/C + Stage 2 pinned cascades.
    let defect2_1hop = r#"
        package main

        type Mark interface { type Tag }
        type NeedMark[T Mark] struct { V T }
        type CtHelper struct {}
        type CtVal struct {}
        type CtTarget struct {}
        type RtTarget struct {}
        impl Mark for CtHelper { type Tag = __CT__ }
        impl Mark for CtVal { type Tag = __CT__ }
        impl Mark for CtTarget { type Tag = __CT__ }
        impl Mark for RtTarget { type Tag = int }
        impl Mark for int { type Tag = int }

        type BoxC struct {}
        type C1 interface { type Out; type CheckC }
        type R1 interface { type Out }
        impl C1 for BoxC { type Out = int; type CheckC = NeedMark[CtHelper] }
        impl R1 for BoxC { type Out = CtVal }

        type Pair[A, B] struct { A A; B B }
        type Gate interface { type G }
        type NeedGate[T Gate] struct { V T }
        impl Gate for Pair[CtVal, CtVal] { type G = NeedMark[BoxC.Out] }
        impl Gate for Pair[int, CtVal] { type G = int }
        impl Gate for Pair[CtVal, int] { type G = int }
        impl Gate for Pair[int, int] { type G = int }

        type CtDummy1 struct {}
        type CtDummy2 struct {}
        type Rt1Fin struct {}
        type Rt2Fin struct {}
        type Bridge1 interface { type Dst }
        impl Bridge1 for CtTarget { type Dst = CtDummy1 }
        impl Bridge1 for RtTarget { type Dst = Rt1Fin }
        type DstOf1[T Bridge1] = T.Dst
        type Bridge2 interface { type Dst }
        impl Bridge2 for CtTarget { type Dst = CtDummy2 }
        impl Bridge2 for RtTarget { type Dst = Rt2Fin }
        type DstOf2[T Bridge2] = T.Dst

        type BoxW struct {}
        type CtW interface { type Out; type CheckW }
        type RtW interface { type Out }
        impl CtW for BoxW { type Out = CtTarget; type CheckW = NeedGate[Pair[Rt1Fin.Y, Rt2Fin.Y]] }
        impl RtW for BoxW { type Out = RtTarget }

        type CarrierW interface { type Val }
        type OtherW struct {}
        impl CarrierW for OtherW { type Val = BoxW.Out }
        type ValOfW[T CarrierW] = T.Val

        type SuperW interface { type SW }
        type NeedSuperW[T SuperW] struct { V T }
        impl SuperW for Rt1Fin { type SW = __CT__ }
        impl SuperW for DstOf1[ValOfW[OtherW]] { type SW = int }
        impl SuperW for Rt2Fin { type SW = __CT__ }
        impl SuperW for DstOf2[ValOfW[OtherW]] { type SW = int }

        type SubA1 interface { type X; type Y; type CheckA }
        type SubB1 interface { type X; type Y }
        impl SubA1 for Rt1Fin { type X = int; type Y = CtVal; type CheckA = NeedSuperW[Rt1Fin] }
        impl SubB1 for Rt1Fin { type X = bool; type Y = int }

        type SubA2 interface { type X; type Y; type CheckA }
        type SubB2 interface { type X; type Y }
        impl SubA2 for Rt2Fin { type X = int; type Y = CtVal; type CheckA = NeedSuperW[Rt2Fin] }
        impl SubB2 for Rt2Fin { type X = bool; type Y = int }

        fn Use1(x Rt1Fin.X) int { return x }
        fn Use2(x Rt2Fin.X) int { return x }
        macro Keep(x Ast) Ast { return x }
        fn Run() int { return Use1(Keep!(20)) + Use2(22) }
    "#;
    let ast_d2_1 = run_control_and_macro("iter13_chal2_d2_attack_b1_1hop", defect2_1hop);
    assert!(
        ast_d2_1.contains("Impl SubA1 for Rt1Fin")
            && ast_d2_1.contains("Impl SubA2 for Rt2Fin")
            && !ast_d2_1.contains("Impl CtW for BoxW")
            && !ast_d2_1.contains("Impl C1 for BoxC"),
        "iter13_chal2_d2_attack_b1_1hop unexpected AST:\n{ast_d2_1}"
    );

    // 2b. Sibling (`ATTACK_B1` 2-hop chained barriers `C1 -> C2 -> Gate -> CtW` via Probe B2).
    let defect2_2hop = r#"
        package main

        type Mark interface { type Tag }
        type NeedMark[T Mark] struct { V T }
        type CtHelper struct {}
        type CtVal struct {}
        type CtTarget struct {}
        type RtTarget struct {}
        impl Mark for CtHelper { type Tag = __CT__ }
        impl Mark for CtVal { type Tag = __CT__ }
        impl Mark for CtTarget { type Tag = __CT__ }
        impl Mark for RtTarget { type Tag = int }
        impl Mark for int { type Tag = int }

        type BoxC1 struct {}
        type C1 interface { type Out; type CheckC }
        type R1 interface { type Out }
        impl C1 for BoxC1 { type Out = int; type CheckC = NeedMark[CtHelper] }
        impl R1 for BoxC1 { type Out = CtVal }

        type BoxC2 struct {}
        type C2 interface { type Out; type CheckC2 }
        type R2 interface { type Out }
        impl C2 for BoxC2 { type Out = int; type CheckC2 = NeedMark[BoxC1.Out] }
        impl R2 for BoxC2 { type Out = CtVal }

        type Pair[A, B] struct { A A; B B }
        type Gate interface { type G }
        type NeedGate[T Gate] struct { V T }
        impl Gate for Pair[CtVal, CtVal] { type G = NeedMark[BoxC2.Out] }
        impl Gate for Pair[int, CtVal] { type G = int }
        impl Gate for Pair[CtVal, int] { type G = int }
        impl Gate for Pair[int, int] { type G = int }

        type CtDummy1 struct {}
        type CtDummy2 struct {}
        type Rt1Fin struct {}
        type Rt2Fin struct {}
        type Bridge1 interface { type Dst }
        impl Bridge1 for CtTarget { type Dst = CtDummy1 }
        impl Bridge1 for RtTarget { type Dst = Rt1Fin }
        type DstOf1[T Bridge1] = T.Dst
        type Bridge2 interface { type Dst }
        impl Bridge2 for CtTarget { type Dst = CtDummy2 }
        impl Bridge2 for RtTarget { type Dst = Rt2Fin }
        type DstOf2[T Bridge2] = T.Dst

        type BoxW struct {}
        type CtW interface { type Out; type CheckW }
        type RtW interface { type Out }
        impl CtW for BoxW { type Out = CtTarget; type CheckW = NeedGate[Pair[Rt1Fin.Y, Rt2Fin.Y]] }
        impl RtW for BoxW { type Out = RtTarget }

        type CarrierW interface { type Val }
        type OtherW struct {}
        impl CarrierW for OtherW { type Val = BoxW.Out }
        type ValOfW[T CarrierW] = T.Val

        type SuperW interface { type SW }
        type NeedSuperW[T SuperW] struct { V T }
        impl SuperW for Rt1Fin { type SW = __CT__ }
        impl SuperW for DstOf1[ValOfW[OtherW]] { type SW = int }
        impl SuperW for Rt2Fin { type SW = __CT__ }
        impl SuperW for DstOf2[ValOfW[OtherW]] { type SW = int }

        type SubA1 interface { type X; type Y; type CheckA }
        type SubB1 interface { type X; type Y }
        impl SubA1 for Rt1Fin { type X = int; type Y = CtVal; type CheckA = NeedSuperW[Rt1Fin] }
        impl SubB1 for Rt1Fin { type X = bool; type Y = int }

        type SubA2 interface { type X; type Y; type CheckA }
        type SubB2 interface { type X; type Y }
        impl SubA2 for Rt2Fin { type X = int; type Y = CtVal; type CheckA = NeedSuperW[Rt2Fin] }
        impl SubB2 for Rt2Fin { type X = bool; type Y = int }

        fn Use1(x Rt1Fin.X) int { return x }
        fn Use2(x Rt2Fin.X) int { return x }
        macro Keep(x Ast) Ast { return x }
        fn Run() int { return Use1(Keep!(20)) + Use2(22) }
    "#;
    let ast_d2_2 = run_control_and_macro("iter13_chal2_d2_attack_b1_2hop_chain", defect2_2hop);
    assert!(
        ast_d2_2.contains("Impl SubA1 for Rt1Fin")
            && ast_d2_2.contains("Impl SubA2 for Rt2Fin")
            && !ast_d2_2.contains("Impl CtW for BoxW")
            && !ast_d2_2.contains("Impl C1 for BoxC1")
            && !ast_d2_2.contains("Impl C2 for BoxC2"),
        "iter13_chal2_d2_attack_b1_2hop_chain unexpected AST:\n{ast_d2_2}"
    );

    // 3a. ITER12-CHAL2-DEFECT-3 (`ATTACK_C2_double_lock_bypass_3cycle`):
    //     1-way `CtOne` + `CtW` + 3-cycle of mutual runtime victims `SubA1 -> SubA2 -> SubA3 -> SubA1`.
    let defect3_c2 = r#"
        package main

        type Mark interface { type Tag }
        type NeedMark[T Mark] struct { V T }
        type CtTarget struct {}
        type RtTarget struct {}
        type CtVal struct {}
        impl Mark for CtTarget { type Tag = __CT__ }
        impl Mark for CtVal { type Tag = __CT__ }
        impl Mark for RtTarget { type Tag = int }
        impl Mark for int { type Tag = int }

        type BoxOne struct {}
        type CtOne interface { type Out; type CheckOne }
        type RtOne interface { type Out }
        impl CtOne for BoxOne { type Out = CtTarget; type CheckOne = NeedMark[CtVal] }
        impl RtOne for BoxOne { type Out = RtTarget }

        type CarrierOne interface { type Val }
        type OtherOne struct {}
        impl CarrierOne for OtherOne { type Val = BoxOne.Out }
        type ValOfOne[T CarrierOne] = T.Val

        type CtDummy1 struct {}
        type CtDummy2 struct {}
        type CtDummy3 struct {}
        type Rt1Fin struct {}
        type Rt2Fin struct {}
        type Rt3Fin struct {}

        type Bridge1 interface { type Dst }
        impl Bridge1 for CtTarget { type Dst = CtDummy1 }
        impl Bridge1 for RtTarget { type Dst = Rt1Fin }
        type DstOf1[T Bridge1] = T.Dst
        type Bridge2 interface { type Dst }
        impl Bridge2 for CtTarget { type Dst = CtDummy2 }
        impl Bridge2 for RtTarget { type Dst = Rt2Fin }
        type DstOf2[T Bridge2] = T.Dst
        type Bridge3 interface { type Dst }
        impl Bridge3 for CtTarget { type Dst = CtDummy3 }
        impl Bridge3 for RtTarget { type Dst = Rt3Fin }
        type DstOf3[T Bridge3] = T.Dst

        type Super1 interface { type S1 }
        impl Super1 for Rt1Fin { type S1 = __CT__ }
        impl Super1 for DstOf1[ValOfOne[OtherOne]] { type S1 = int }
        impl Super1 for Rt2Fin { type S1 = __CT__ }
        impl Super1 for DstOf2[ValOfOne[OtherOne]] { type S1 = int }
        impl Super1 for Rt3Fin { type S1 = __CT__ }
        impl Super1 for DstOf3[ValOfOne[OtherOne]] { type S1 = int }

        type BoxW struct {}
        type CtW interface { type Out; type CheckW }
        type RtW interface { type Out }
        impl CtW for BoxW { type Out = CtTarget; type CheckW = NeedMark[Rt1Fin.Y] }
        impl RtW for BoxW { type Out = RtTarget }

        type CarrierW interface { type Val }
        type OtherW struct {}
        impl CarrierW for OtherW { type Val = BoxW.Out }
        type ValOfW[T CarrierW] = T.Val

        type SuperW interface { type SW }
        impl SuperW for Rt1Fin { type SW = __CT__ }
        impl SuperW for DstOf1[ValOfW[OtherW]] { type SW = int }

        type SubA1 interface { Super1; SuperW; type X; type Y; type Z; type Peer }
        type SubB1 interface { type X; type Y; type Z }
        impl SubA1 for Rt1Fin { type X = int; type Y = CtVal; type Z = int; type Peer = NeedMark[Rt2Fin.Z] }
        impl SubB1 for Rt1Fin { type X = bool; type Y = int; type Z = CtVal }

        type SubA2 interface { Super1; type Z; type Peer }
        type SubB2 interface { type Z }
        impl SubA2 for Rt2Fin { type Z = int; type Peer = NeedMark[Rt3Fin.Z] }
        impl SubB2 for Rt2Fin { type Z = CtVal }

        type SubA3 interface { Super1; type Z; type Peer }
        type SubB3 interface { type Z }
        impl SubA3 for Rt3Fin { type Z = int; type Peer = NeedMark[Rt1Fin.Z] }
        impl SubB3 for Rt3Fin { type Z = CtVal }

        fn Use1(x Rt1Fin.X) int { return x }
        macro Keep(x Ast) Ast { return x }
        fn Run() int { return Use1(Keep!(42)) }
    "#;
    let ast_d3_c2 = run_control_and_macro("iter13_chal2_d3_attack_c2_3cycle", defect3_c2);
    assert!(
        ast_d3_c2.contains("Impl SubA1 for Rt1Fin")
            && ast_d3_c2.contains("Impl SubA2 for Rt2Fin")
            && ast_d3_c2.contains("Impl SubA3 for Rt3Fin")
            && !ast_d3_c2.contains("Impl CtW for BoxW")
            && !ast_d3_c2.contains("Impl CtOne for BoxOne"),
        "iter13_chal2_d3_attack_c2_3cycle unexpected AST:\n{ast_d3_c2}"
    );

    // 3b. ITER12-CHAL2-DEFECT-3 (`ATTACK_C3_3cycle_Ct12_CtW_plus_SubA4`): Pure `Ct1 <-> Ct2` +
    //     `CtW` + `SubA4` + 3-cycle `SubA1 -> SubA2 -> SubA3 -> SubA1` (zero `CtOne`!).
    let defect3_c3 = r#"
        package main

        type Mark interface { type Tag }
        type NeedMark[T Mark] struct { V T }
        type CtTarget struct {}
        type RtTarget struct {}
        type CtVal struct {}
        impl Mark for CtTarget { type Tag = __CT__ }
        impl Mark for CtVal { type Tag = __CT__ }
        impl Mark for RtTarget { type Tag = int }
        impl Mark for int { type Tag = int }

        type Box1 struct {}
        type Box2 struct {}
        type Ct1 interface { type Out; type Check1 }
        type Rt1 interface { type Out }
        type Ct2 interface { type Out; type Check2 }
        type Rt2 interface { type Out }
        impl Ct1 for Box1 { type Out = CtTarget; type Check1 = NeedMark[Box2.Out] }
        impl Rt1 for Box1 { type Out = RtTarget }
        impl Ct2 for Box2 { type Out = CtTarget; type Check2 = NeedMark[Box1.Out] }
        impl Rt2 for Box2 { type Out = RtTarget }

        type Carrier1 interface { type Val }
        type Other1 struct {}
        impl Carrier1 for Other1 { type Val = Box1.Out }
        type ValOf1[T Carrier1] = T.Val

        type CtDummy1 struct {}
        type CtDummy2 struct {}
        type CtDummy3 struct {}
        type CtDummy4 struct {}
        type Rt1Fin struct {}
        type Rt2Fin struct {}
        type Rt3Fin struct {}
        type Rt4Fin struct {}

        type Bridge1 interface { type Dst }
        impl Bridge1 for CtTarget { type Dst = CtDummy1 }
        impl Bridge1 for RtTarget { type Dst = Rt1Fin }
        type DstOf1[T Bridge1] = T.Dst
        type Bridge2 interface { type Dst }
        impl Bridge2 for CtTarget { type Dst = CtDummy2 }
        impl Bridge2 for RtTarget { type Dst = Rt2Fin }
        type DstOf2[T Bridge2] = T.Dst
        type Bridge3 interface { type Dst }
        impl Bridge3 for CtTarget { type Dst = CtDummy3 }
        impl Bridge3 for RtTarget { type Dst = Rt3Fin }
        type DstOf3[T Bridge3] = T.Dst
        type Bridge4 interface { type Dst }
        impl Bridge4 for CtTarget { type Dst = CtDummy4 }
        impl Bridge4 for RtTarget { type Dst = Rt4Fin }
        type DstOf4[T Bridge4] = T.Dst

        type Super1 interface { type S1 }
        impl Super1 for Rt1Fin { type S1 = __CT__ }
        impl Super1 for DstOf1[ValOf1[Other1]] { type S1 = int }
        impl Super1 for Rt2Fin { type S1 = __CT__ }
        impl Super1 for DstOf2[ValOf1[Other1]] { type S1 = int }
        impl Super1 for Rt3Fin { type S1 = __CT__ }
        impl Super1 for DstOf3[ValOf1[Other1]] { type S1 = int }
        impl Super1 for Rt4Fin { type S1 = __CT__ }
        impl Super1 for DstOf4[ValOf1[Other1]] { type S1 = int }

        type BoxW struct {}
        type CtW interface { type Out; type CheckW }
        type RtW interface { type Out }
        impl CtW for BoxW { type Out = CtTarget; type CheckW = NeedMark[Rt1Fin.Y] }
        impl RtW for BoxW { type Out = RtTarget }

        type CarrierW interface { type Val }
        type OtherW struct {}
        impl CarrierW for OtherW { type Val = BoxW.Out }
        type ValOfW[T CarrierW] = T.Val

        type SuperW interface { type SW }
        impl SuperW for Rt1Fin { type SW = __CT__ }
        impl SuperW for DstOf1[ValOfW[OtherW]] { type SW = int }

        type SubA4 interface { Super1; type Z }
        type SubB4 interface { type Z }
        impl SubA4 for Rt4Fin { type Z = int }
        impl SubB4 for Rt4Fin { type Z = CtVal }

        type SubA1 interface { Super1; SuperW; type X; type Y; type Z; type Peer; type Peer4 }
        type SubB1 interface { type X; type Y; type Z }
        impl SubA1 for Rt1Fin { type X = int; type Y = CtVal; type Z = int; type Peer = NeedMark[Rt2Fin.Z]; type Peer4 = NeedMark[Rt4Fin.Z] }
        impl SubB1 for Rt1Fin { type X = bool; type Y = int; type Z = CtVal }

        type SubA2 interface { Super1; type Z; type Peer }
        type SubB2 interface { type Z }
        impl SubA2 for Rt2Fin { type Z = int; type Peer = NeedMark[Rt3Fin.Z] }
        impl SubB2 for Rt2Fin { type Z = CtVal }

        type SubA3 interface { Super1; type Z; type Peer }
        type SubB3 interface { type Z }
        impl SubA3 for Rt3Fin { type Z = int; type Peer = NeedMark[Rt1Fin.Z] }
        impl SubB3 for Rt3Fin { type Z = CtVal }

        fn Use1(x Rt1Fin.X) int { return x }
        macro Keep(x Ast) Ast { return x }
        fn Run() int { return Use1(Keep!(42)) }
    "#;
    let ast_d3_c3 = run_control_and_macro("iter13_chal2_d3_attack_c3_pure_3cycle", defect3_c3);
    assert!(
        ast_d3_c3.contains("Impl SubA1 for Rt1Fin")
            && ast_d3_c3.contains("Impl SubA2 for Rt2Fin")
            && ast_d3_c3.contains("Impl SubA3 for Rt3Fin")
            && ast_d3_c3.contains("Impl SubA4 for Rt4Fin")
            && !ast_d3_c3.contains("Impl CtW for BoxW"),
        "iter13_chal2_d3_attack_c3_pure_3cycle unexpected AST:\n{ast_d3_c3}"
    );

    // 4a. ITER12-CHAL2-DEFECT-4A (`ATTACK_D3_with_UseD_BoxD_Out`):
    //     100% valid program with dead-weight CT `CtD` + `fn UseD(x BoxD.Out) RtTarget` must keep
    //     `SubA1`, strip `CtD` and `Ct1`/`Ct2`, and return JIT `42`!
    let defect4_a = r#"
        package main

        type Mark interface { type Tag }
        type NeedMark[T Mark] struct { V T }
        type CtTarget struct {}
        type RtTarget struct {}
        type CtVal struct {}
        impl Mark for CtTarget { type Tag = __CT__ }
        impl Mark for CtVal { type Tag = __CT__ }
        impl Mark for RtTarget { type Tag = int }
        impl Mark for int { type Tag = int }

        type Box1 struct {}
        type Box2 struct {}
        type Ct1 interface { type Out; type Check1 }
        type Rt1 interface { type Out }
        type Ct2 interface { type Out; type Check2 }
        type Rt2 interface { type Out }
        impl Ct1 for Box1 { type Out = CtTarget; type Check1 = NeedMark[Box2.Out] }
        impl Rt1 for Box1 { type Out = RtTarget }
        impl Ct2 for Box2 { type Out = CtTarget; type Check2 = NeedMark[Box1.Out] }
        impl Rt2 for Box2 { type Out = RtTarget }

        type CtDummy struct {}
        type RtFinal struct {}
        type Carrier1 interface { type Val }
        type Other1 struct {}
        impl Carrier1 for Other1 { type Val = Box1.Out }
        type ValOf1[T Carrier1] = T.Val
        type Bridge interface { type Dst }
        impl Bridge for CtTarget { type Dst = CtDummy }
        impl Bridge for RtTarget { type Dst = RtFinal }
        type DstOf[T Bridge] = T.Dst

        type Super1 interface { type S1 }
        impl Super1 for RtFinal { type S1 = __CT__ }
        impl Super1 for DstOf[ValOf1[Other1]] { type S1 = int }

        type BoxD struct {}
        type CtD interface { type Out; type CheckD }
        type RtD interface { type Out }
        impl CtD for BoxD { type Out = CtTarget; type CheckD = NeedMark[RtFinal.Y] }
        impl RtD for BoxD { type Out = RtTarget }
        type CarrierD interface { type Val }
        type OtherD struct {}
        impl CarrierD for OtherD { type Val = BoxD.Out }

        type SubA1 interface { Super1; type X; type Y; fn Bad(*self) int }
        type SubB1 interface { type X; type Y }
        impl SubA1 for RtFinal { type X = int; type Y = CtVal; fn Bad(*self) int { return 0 } }
        impl SubB1 for RtFinal { type X = bool; type Y = int }

        fn UseD(x BoxD.Out) RtTarget { return x }
        macro Keep(x Ast) Ast { return x }
        fn Run() int { _ = UseD(RtTarget{}); return Keep!(42) }
    "#;
    // Note: in non-macro control (`__CT__ = int`), `CtD` isn't stripped so `BoxD.Out` is `CtTarget`,
    // therefore test macro (`Ast`) directly for JIT `42` and clean AST!
    let (val_4a, ast_4a) = run_jit_with_ast(
        "iter13_chal2_d4a_use_d",
        &defect4_a.replace("__CT__", "Ast"),
    );
    assert_eq!(val_4a, 42);
    assert!(
        ast_4a.contains("Impl SubA1 for RtFinal")
            && !ast_4a.contains("Impl CtD for BoxD")
            && !ast_4a.contains("Impl Ct1 for Box1"),
        "iter13_chal2_d4a_use_d unexpected AST:\n{ast_4a}"
    );

    // 4b. ITER12-CHAL2-DEFECT-4B (`ATTACK_D1_6b_lethal_swallowed_e0206`) + macro-spliced sibling
    //     (synthetic `FileId` inside `SubA1`'s method body): genuine pre-existing `E0206` inside
    //     unreferenced runtime `SubA1` MUST NEVER be swallowed and CT `CtW` MUST be stripped!
    for (label, body_expr) in [
        ("iter13_chal2_d4b_direct_body_e0206", r#""oops""#),
        ("iter13_chal2_d4b_macro_spliced_body_e0206", r#"BadStr!()"#),
    ] {
        let src = format!(
            r#"
            package main

            type Mark interface {{ type Tag }}
            type NeedMark[T Mark] struct {{ V T }}
            type CtTarget struct {{}}
            type RtTarget struct {{}}
            type CtVal struct {{}}
            impl Mark for CtTarget {{ type Tag = __CT__ }}
            impl Mark for CtVal {{ type Tag = __CT__ }}
            impl Mark for RtTarget {{ type Tag = int }}
            impl Mark for int {{ type Tag = int }}

            type Box1 struct {{}}
            type Box2 struct {{}}
            type Ct1 interface {{ type Out; type Check1 }}
            type Rt1 interface {{ type Out }}
            type Ct2 interface {{ type Out; type Check2 }}
            type Rt2 interface {{ type Out }}
            impl Ct1 for Box1 {{ type Out = CtTarget; type Check1 = NeedMark[Box2.Out] }}
            impl Rt1 for Box1 {{ type Out = RtTarget }}
            impl Ct2 for Box2 {{ type Out = CtTarget; type Check2 = NeedMark[Box1.Out] }}
            impl Rt2 for Box2 {{ type Out = RtTarget }}

            type CtDummy struct {{}}
            type RtFinal struct {{}}
            type Carrier1 interface {{ type Val }}
            type Other1 struct {{}}
            impl Carrier1 for Other1 {{ type Val = Box1.Out }}
            type ValOf1[T Carrier1] = T.Val
            type Bridge interface {{ type Dst }}
            impl Bridge for CtTarget {{ type Dst = CtDummy }}
            impl Bridge for RtTarget {{ type Dst = RtFinal }}
            type DstOf[T Bridge] = T.Dst

            type Super1 interface {{ type S1 }}
            impl Super1 for RtFinal {{ type S1 = __CT__ }}
            impl Super1 for DstOf[ValOf1[Other1]] {{ type S1 = int }}

            type BoxW struct {{}}
            type CtW interface {{ type Out; type CheckW }}
            type RtW interface {{ type Out }}
            impl CtW for BoxW {{ type Out = CtTarget; type CheckW = NeedMark[RtFinal.Y] }}
            impl RtW for BoxW {{ type Out = RtTarget }}
            type CarrierW interface {{ type Val }}
            type OtherW struct {{}}
            impl CarrierW for OtherW {{ type Val = BoxW.Out }}
            type ValOfW[T CarrierW] = T.Val

            type SuperW interface {{ type SW }}
            impl SuperW for RtFinal {{ type SW = __CT__ }}
            impl SuperW for DstOf[ValOfW[OtherW]] {{ type SW = int }}

            macro BadStr() Ast {{ return ast_parse_expr("\"oops\"") }}

            type SubA1 interface {{ Super1; SuperW; type X; type Y; fn Bad(*self) int }}
            type SubB1 interface {{ type X; type Y }}
            impl SubA1 for RtFinal {{ type X = int; type Y = CtVal; fn Bad(*self) int {{ return {body_expr} }} }}
            impl SubB1 for RtFinal {{ type X = bool; type Y = int }}

            macro Keep(x Ast) Ast {{ return x }}
            fn Run() int {{ return Keep!(42) }}
            "#
        );
        let ctrl_out =
            mink_driver::check_source(&format!("{label}_ctrl.mink"), &src.replace("__CT__", "int"));
        let ctrl_codes: Vec<_> = ctrl_out
            .diagnostics
            .iter()
            .filter_map(|d| d.code.as_deref())
            .collect();
        assert_eq!(
            ctrl_codes,
            vec!["E0206"],
            "`{label}` control expected E0206"
        );

        let macro_out = mink_driver::check_source(
            &format!("{label}_macro.mink"),
            &src.replace("__CT__", "Ast"),
        );
        let macro_codes: Vec<_> = macro_out
            .diagnostics
            .iter()
            .filter_map(|d| d.code.as_deref())
            .collect();
        assert_eq!(
            macro_codes,
            vec!["E0206"],
            "`{label}` swallowed genuine E0206:\n{}",
            macro_out.render_diagnostics_plain()
        );
        let ast = macro_out.format_ast();
        assert!(
            ast.contains("Impl SubA1 for RtFinal") && !ast.contains("Impl CtW for BoxW"),
            "`{label}` must keep SubA1 and strip CtW:\n{ast}"
        );
    }

    // 5. ITER12-CHAL2-DEFECT-5 (`ATTACK_E1_asym_shared_cycle_components_len_1`):
    //    Shared `Ct1 <-> Ct2` cycle bridging asymmetric Cluster 1 (`Super1` on `SubA1`) and
    //    Cluster 2 (`Super1` on `CtW2`) must split cleanly via `bridge_cycles`!
    let defect5_e1 = r#"
        package main

        type Mark interface { type Tag }
        type NeedMark[T Mark] struct { V T }
        type CtTarget struct {}
        type RtTarget struct {}
        type CtVal struct {}
        impl Mark for CtTarget { type Tag = __CT__ }
        impl Mark for CtVal { type Tag = __CT__ }
        impl Mark for RtTarget { type Tag = int }
        impl Mark for int { type Tag = int }

        type Box1 struct {}
        type Box2 struct {}
        type Ct1 interface { type Out; type Check1 }
        type Rt1 interface { type Out }
        type Ct2 interface { type Out; type Check2 }
        type Rt2 interface { type Out }
        impl Ct1 for Box1 { type Out = CtTarget; type Check1 = NeedMark[Box2.Out] }
        impl Rt1 for Box1 { type Out = RtTarget }
        impl Ct2 for Box2 { type Out = CtTarget; type Check2 = NeedMark[Box1.Out] }
        impl Rt2 for Box2 { type Out = RtTarget }

        type Carrier1 interface { type Val }
        type Other1 struct {}
        impl Carrier1 for Other1 { type Val = Box1.Out }
        type ValOf1[T Carrier1] = T.Val

        type CtDummy1 struct {}
        type CtDummy2 struct {}
        type Rt1Fin struct {}
        type Rt2Fin struct {}
        type BoxW1 struct {}
        type BoxW2 struct {}

        type Bridge1 interface { type Dst }
        impl Bridge1 for CtTarget { type Dst = CtDummy1 }
        impl Bridge1 for RtTarget { type Dst = Rt1Fin }
        type DstOf1[T Bridge1] = T.Dst

        type Bridge2 interface { type Dst }
        impl Bridge2 for CtTarget { type Dst = CtDummy2 }
        impl Bridge2 for RtTarget { type Dst = Rt2Fin }
        type DstOf2[T Bridge2] = T.Dst

        type BridgeW2 interface { type Dst }
        impl BridgeW2 for CtTarget { type Dst = CtDummy2 }
        impl BridgeW2 for RtTarget { type Dst = BoxW2 }
        type DstOfW2[T BridgeW2] = T.Dst

        type Super1 interface { type S1 }
        impl Super1 for Rt1Fin { type S1 = __CT__ }
        impl Super1 for DstOf1[ValOf1[Other1]] { type S1 = int }
        impl Super1 for BoxW2 { type S1 = __CT__ }
        impl Super1 for DstOfW2[ValOf1[Other1]] { type S1 = int }

        type CtW1 interface { type Out; type CheckW }
        type RtW1 interface { type Out }
        impl CtW1 for BoxW1 { type Out = CtTarget; type CheckW = NeedMark[Rt1Fin.Y] }
        impl RtW1 for BoxW1 { type Out = RtTarget }
        type CarrierW1 interface { type Val }
        type OtherW1 struct {}
        impl CarrierW1 for OtherW1 { type Val = BoxW1.Out }
        type ValOfW1[T CarrierW1] = T.Val
        type SuperW1 interface { type SW }
        impl SuperW1 for Rt1Fin { type SW = __CT__ }
        impl SuperW1 for DstOf1[ValOfW1[OtherW1]] { type SW = int }

        type SubA1 interface { Super1; SuperW1; type X; type Y }
        type SubB1 interface { type X; type Y }
        impl SubA1 for Rt1Fin { type X = int; type Y = CtVal }
        impl SubB1 for Rt1Fin { type X = bool; type Y = int }

        type CtW2 interface { Super1; type Out; type CheckW }
        type RtW2 interface { type Out }
        impl CtW2 for BoxW2 { type Out = CtTarget; type CheckW = NeedMark[Rt2Fin.Y] }
        impl RtW2 for BoxW2 { type Out = RtTarget }
        type CarrierW2 interface { type Val }
        type OtherW2 struct {}
        impl CarrierW2 for OtherW2 { type Val = BoxW2.Out }
        type ValOfW2[T CarrierW2] = T.Val
        type SuperW2 interface { type SW }
        impl SuperW2 for Rt2Fin { type SW = __CT__ }
        impl SuperW2 for DstOf2[ValOfW2[OtherW2]] { type SW = int }

        type SubA2 interface { SuperW2; type X; type Y }
        type SubB2 interface { type X; type Y }
        impl SubA2 for Rt2Fin { type X = int; type Y = CtVal }
        impl SubB2 for Rt2Fin { type X = bool; type Y = int }

        type Pair[A, B] struct { A A; B B }
        type AndGate interface { type Out }
        impl AndGate for Pair[int, int] { type Out = int }
        impl AndGate for Pair[int, bool] { type Out = bool }
        impl AndGate for Pair[bool, int] { type Out = bool }
        impl AndGate for Pair[bool, bool] { type Out = bool }
        type AndOf[T AndGate] = T.Out

        fn UseAnd(x AndOf[Pair[Rt1Fin.X, Rt2Fin.X]]) int { return x }
        macro Keep(x Ast) Ast { return x }
        fn Run() int { return UseAnd(Keep!(42)) }
    "#;
    let ast_d5 = run_control_and_macro("iter13_chal2_d5_attack_e1_asym_shared_cycle", defect5_e1);
    assert!(
        ast_d5.contains("Impl SubA1 for Rt1Fin")
            && ast_d5.contains("Impl SubA2 for Rt2Fin")
            && !ast_d5.contains("Impl CtW1 for BoxW1")
            && !ast_d5.contains("Impl CtW2 for BoxW2"),
        "iter13_chal2_d5_attack_e1_asym_shared_cycle unexpected AST:\n{ast_d5}"
    );

    // 6a. ITER12-CHAL2-DEFECT-6 (`D4_SIB_4way_c7_pure_plus_2_ct_noise_cycles`):
    //     4-way `C7-PURE` alternating declaration order `(0, 1, 0, 1)` + 2 unrelated CT noise cycles (`r = 6`).
    {
        let src = format!(
            r#"
            {common_preamble}
            {c1}
            {c2}
            {c3}
            {c4}
            {n1}
            {n2}
            type Quad[A, B, C, D] struct {{ A A; B B; C C; D D }}
            type Pair[A, B] struct {{ A A; B B }}
            type AndGate interface {{ type Out }}
            impl AndGate for Pair[int, int] {{ type Out = int }}
            impl AndGate for Pair[int, bool] {{ type Out = bool }}
            impl AndGate for Pair[bool, int] {{ type Out = bool }}
            impl AndGate for Pair[bool, bool] {{ type Out = bool }}
            type AndOf[T AndGate] = T.Out
            fn Use4(x AndOf[Pair[AndOf[Pair[Rt1Fin.X, Rt2Fin.X]], AndOf[Pair[Rt3Fin.X, Rt4Fin.X]]]]) int {{ return x }}
            macro Keep(x Ast) Ast {{ return x }}
            fn Run() int {{ return Use4(Keep!(42)) }}
            "#,
            c1 = make_c7_pure_cluster(1, false),
            c2 = make_c7_pure_cluster(2, true),
            c3 = make_c7_pure_cluster(3, false),
            c4 = make_c7_pure_cluster(4, true),
            n1 = make_noise_cycle(1),
            n2 = make_noise_cycle(2),
        );
        let ast = run_control_and_macro("iter13_chal2_d6_4way_c7_pure_plus_2_noise", &src);
        assert!(
            ast.contains("Impl SubA1 for Rt1Fin")
                && ast.contains("Impl SubA2 for Rt2Fin")
                && ast.contains("Impl SubA3 for Rt3Fin")
                && ast.contains("Impl SubA4 for Rt4Fin")
                && !ast.contains("Impl CtW1 for BoxW1")
                && !ast.contains("Impl CtW2 for BoxW2")
                && !ast.contains("Impl CtW3 for BoxW3")
                && !ast.contains("Impl CtW4 for BoxW4")
                && !ast.contains("Impl NCt1_1 for NBox1_1")
                && !ast.contains("Impl NCt1_2 for NBox1_2"),
            "iter13_chal2_d6_4way_c7_pure_plus_2_noise unexpected AST:\n{ast}"
        );
    }

    // 6b. ITER12-CHAL2-DEFECT-6 (`ATTACK_E2_3way_c7_pure_plus_4_noise_budget_starvation`):
    //     3-way `C7-PURE` `(0, 1, 0)` + 4 unrelated `6B-PURE` noise clusters (`r = 7`).
    {
        let src = format!(
            r#"
            {common_preamble}
            {c1}
            {c2}
            {c3}
            {c4}
            {c5}
            {c6}
            {c7}
            type Pair[A, B] struct {{ A A; B B }}
            type AndGate interface {{ type Out }}
            impl AndGate for Pair[int, int] {{ type Out = int }}
            impl AndGate for Pair[int, bool] {{ type Out = bool }}
            impl AndGate for Pair[bool, int] {{ type Out = bool }}
            impl AndGate for Pair[bool, bool] {{ type Out = bool }}
            type AndOf[T AndGate] = T.Out
            fn Use3(x AndOf[Pair[AndOf[Pair[Rt1Fin.X, Rt2Fin.X]], Rt3Fin.X]]) int {{ return x }}
            macro Keep(x Ast) Ast {{ return x }}
            fn Run() int {{ return Use3(Keep!(42)) }}
            "#,
            c1 = make_c7_pure_cluster(1, false),
            c2 = make_c7_pure_cluster(2, true),
            c3 = make_c7_pure_cluster(3, false),
            c4 = make_c7_pure_cluster(4, false),
            c5 = make_c7_pure_cluster(5, true),
            c6 = make_c7_pure_cluster(6, false),
            c7 = make_c7_pure_cluster(7, true),
        );
        let ast = run_control_and_macro("iter13_chal2_d6_3way_c7_pure_plus_4_noise", &src);
        assert!(
            ast.contains("Impl SubA1 for Rt1Fin")
                && ast.contains("Impl SubA2 for Rt2Fin")
                && ast.contains("Impl SubA3 for Rt3Fin")
                && !ast.contains("Impl CtW1 for BoxW1")
                && !ast.contains("Impl CtW2 for BoxW2")
                && !ast.contains("Impl CtW3 for BoxW3"),
            "iter13_chal2_d6_3way_c7_pure_plus_4_noise unexpected AST:\n{ast}"
        );
    }

    // 7. REV2-F1 + REV2-F2 + REV2-F3: Disjoint multi-cycle post-minimization (`continue` not `break`)
    //    with 2 unrelated CT noise cycles alongside a used `6B-PURE` cluster -> both noise cycles strip!
    {
        let src = format!(
            r#"
            {common_preamble}
            {c1}
            {n1}
            {n2}
            fn Use1(x Rt1Fin.X) int {{ return x }}
            macro Keep(x Ast) Ast {{ return x }}
            fn Run() int {{ return Use1(Keep!(42)) }}
            "#,
            c1 = make_c7_pure_cluster(1, true),
            n1 = make_noise_cycle(1),
            n2 = make_noise_cycle(2),
        );
        let ast = run_control_and_macro("iter13_rev2_f1_f2_f3_multi_cycle_post_min", &src);
        assert!(
            ast.contains("Impl SubA1 for Rt1Fin")
                && !ast.contains("Impl CtW1 for BoxW1")
                && !ast.contains("Impl NCt1_1 for NBox1_1")
                && !ast.contains("Impl NCt2_1 for NBox2_1")
                && !ast.contains("Impl NCt1_2 for NBox1_2")
                && !ast.contains("Impl NCt2_2 for NBox2_2"),
            "iter13_rev2_f1_f2_f3_multi_cycle_post_min unexpected AST:\n{ast}"
        );
    }
}

#[test]
fn regression_m4a_iter13_chal1_bugs_1_2_3_e2e_jit_and_diags() {
    let run_jit_i64 = |label: &str, src: &str| -> i64 {
        let mut out = mink_driver::check_source(&format!("{label}.mink"), src);
        assert!(
            !out.diagnostics.has_errors(),
            "`{label}` failed:\n{}",
            out.render_diagnostics_plain()
        );
        let prog = out
            .compile_jit()
            .unwrap_or_else(|| panic!("`{label}` compile_jit failed"));
        prog.call_i64("Run")
    };

    let run_pkgs_jit_i64 = |label: &str, files: &[(&str, &str)]| -> i64 {
        let mut out = mink_driver::check_packages(files);
        assert!(
            !out.diagnostics.has_errors(),
            "`{label}` failed:\n{}",
            out.render_diagnostics_plain()
        );
        let prog = out
            .compile_jit()
            .unwrap_or_else(|| panic!("`{label}` compile_jit failed"));
        prog.call_i64("Run")
    };

    // 1. BUG-1: Generic identity/projection aliases & associated-type projections to Enums and
    //    `Option` on BOTH unit-variant field accesses AND direct unit-variant method calls!
    let dep_b1 = r#"
        package dep
        type Color enum { Red; Blue; Payload(int) }
        impl Color {
            fn ToInt(self) int {
                match self {
                    Color.Red => { return 42 }
                    Color.Blue => { return 0 }
                    Color.Payload(n) => { return n }
                }
            }
        }
        type Id[T] = T
        type PrivEnum enum { hidden; Visible }
    "#;
    let main_b1 = r#"
        package main
        import "dep"

        type Color enum { Red; Blue; Payload(int) }
        impl Color {
            fn ToInt(self) int {
                match self {
                    Color.Red => { return 42 }
                    Color.Blue => { return 0 }
                    Color.Payload(n) => { return n }
                }
            }
        }
        type GenEnum[T] enum { Empty; Val(T) }
        impl[T] GenEnum[T] {
            fn IsEmpty(self) bool {
                match self {
                    GenEnum.Empty => { return true }
                    GenEnum.Val(_) => { return false }
                }
            }
        }
        type CheckOpt interface { fn IsNone(self) bool }
        impl CheckOpt for Option[int] {
            fn IsNone(self) bool {
                match self {
                    None => { return true }
                    Some(_) => { return false }
                }
            }
        }

        type Id[T] = T
        type Pick2[A, B] = B
        type HasTypes interface { type C; type Opt }
        type Carrier struct {}
        impl HasTypes for Carrier {
            type C = Color
            type Opt = Option[int]
        }

        fn Run() int {
            r1 := Id[Color].Red.ToInt()
            r2 := Id[Id[Color]].Red.ToInt()
            r3 := Pick2[int, Color].Red.ToInt()
            r4 := dep.Id[dep.Color].Red.ToInt()
            r5 := Id[dep.Color].Red.ToInt()
            b1 := Id[Option[int]].None.IsNone()
            b2 := Id[GenEnum[int]].Empty.IsEmpty()
            c_assoc := Carrier.C.Red
            r6 := c_assoc.ToInt()
            r7 := Carrier.C.Red.ToInt()
            o_assoc := Carrier.Opt.None
            b3 := o_assoc.IsNone()
            b4 := Carrier.Opt.None.IsNone()
            if r1 == 42 && r2 == 42 && r3 == 42 && r4 == 42 && r5 == 42 &&
                r6 == 42 && r7 == 42 && b1 && b2 && b3 && b4 {
                return 42
            }
            return 0
        }
    "#;
    assert_eq!(
        run_pkgs_jit_i64(
            "iter13_b1_alias_and_assoc_enum_unit_variants",
            &[("dep/dep.mink", dep_b1), ("main.mink", main_b1)],
        ),
        42
    );

    // BUG-1 negative controls: payload variant without args (`E0243`), unknown variant (`E0244`/
    // `E0257`), non-enum assoc field access (`E0214`), unexported foreign variant (`E0261`).
    for &(label, src, expected_code) in &[
        (
            "iter13_b1_neg_id_payload_e0243",
            r#"
            package main
            type Color enum { Red; Payload(int) }
            impl Color { fn ToInt(self) int { return 0 } }
            type Id[T] = T
            fn F() int { return Id[Color].Payload.ToInt() }
            "#,
            "E0243",
        ),
        (
            "iter13_b1_neg_assoc_payload_e0243",
            r#"
            package main
            type Color enum { Red; Payload(int) }
            impl Color { fn ToInt(self) int { return 0 } }
            type HasC interface { type C }
            type Carrier struct {}
            impl HasC for Carrier { type C = Color }
            fn F() int { return Carrier.C.Payload.ToInt() }
            "#,
            "E0243",
        ),
        (
            "iter13_b1_neg_assoc_missing_variant_e0244",
            r#"
            package main
            type Color enum { Red }
            type HasC interface { type C }
            type Carrier struct {}
            impl HasC for Carrier { type C = Color }
            fn F() { _ = Carrier.C.Missing }
            "#,
            "E0244",
        ),
        (
            "iter13_b1_neg_assoc_non_enum_field_e0214",
            r#"
            package main
            type HasC interface { type C }
            type Carrier struct {}
            impl HasC for Carrier { type C = int }
            fn F() { _ = Carrier.C.Foo }
            "#,
            "E0214",
        ),
        (
            "iter13_b1_neg_id_missing_method_e0257",
            r#"
            package main
            type Color enum { Red }
            impl Color { fn ToInt(self) int { return 0 } }
            type Id[T] = T
            fn F() int { return Id[Color].Missing.ToInt() }
            "#,
            "E0257",
        ),
    ] {
        let out = mink_driver::check_source(&format!("{label}.mink"), src);
        let codes: Vec<_> = out
            .diagnostics
            .iter()
            .filter_map(|d| d.code.as_deref())
            .collect();
        assert!(
            codes.contains(&expected_code),
            "`{label}` expected `{expected_code}`, got {codes:?}:\n{}",
            out.render_diagnostics_plain()
        );
    }
    {
        let out = mink_driver::check_packages(&[
            ("dep/dep.mink", dep_b1),
            (
                "main.mink",
                r#"
                package main
                import "dep"
                type Id[T] = T
                fn F() { _ = Id[dep.PrivEnum].hidden }
                "#,
            ),
        ]);
        let codes: Vec<_> = out
            .diagnostics
            .iter()
            .filter_map(|d| d.code.as_deref())
            .collect();
        assert!(
            codes.contains(&"E0261"),
            "iter13_b1_neg_foreign_priv_variant expected E0261, got {codes:?}:\n{}",
            out.render_diagnostics_plain()
        );
    }

    // 2. BUG-2: `(*T)(p)` type-parameter precedence over colliding pkg `var`/`fn`/`const` +
    //    closure-captured & pkg-shadowed prelude builtins (`len`, `Some`, `int`, `panic`, etc.)!
    let main_b2_tparam_and_closures = r#"
        package main

        var T int = 999
        fn U() int { return 888 }
        const V = 777

        fn CastT[T](p *T) *T { return (*T)(p) }
        fn CastU[U](p *U) *U { return (*U)(p) }
        fn CastV[V](p *V) *V { return (*V)(p) }

        fn Add1(x int) int { return x + 1 }

        fn CapturedBuiltins() int {
            len := Add1
            Some := Add1
            int := Add1
            panic := Add1
            string := Add1
            bool := Add1
            cap := Add1
            f := fn() int {
                if len(41) == 42 && Some(41) == 42 && int(41) == 42 &&
                    panic(41) == 42 && string(41) == 42 && bool(41) == 42 && cap(41) == 42 {
                    return 42
                }
                return 0
            }
            return f()
        }

        fn Run() int {
            x := 42
            p1 := CastT[int](&x)
            p2 := CastU[int](&x)
            p3 := CastV[int](&x)
            r := CapturedBuiltins()
            if *p1 == 42 && *p2 == 42 && *p3 == 42 && r == 42 {
                return 42
            }
            return 0
        }
    "#;
    assert_eq!(
        run_jit_i64(
            "iter13_b2_tparam_deref_and_closure_captured_builtins",
            main_b2_tparam_and_closures
        ),
        42
    );

    // BUG-2: Package-level type/fn/const shadowing prelude builtins (`type Some int`, `fn int()`)
    let main_b2_pkg_shadow_prelude = r#"
        package main
        type Some int
        fn Run() int {
            s := Some(42)
            return int(s)
        }
    "#;
    assert_eq!(
        run_jit_i64(
            "iter13_b2_pkg_type_shadows_some",
            main_b2_pkg_shadow_prelude
        ),
        42
    );

    // BUG-2: Negative diagnostic controls: `(*T[int])(p)` -> `E0242`, `(*Self[int])(p)` -> `E0242`,
    // local/pkg `const Some = 5; _ = Some(1)` -> `E0208`, `const int = 5; _ = int(1)` -> `E0208`,
    // `const int = 5; _ = int[0](1)` -> `E0242`/`E0208`, `const int = 5; _ = (*int)(p)` -> `E0237`,
    // `fn int() int` with `int.Method()` -> NOT primitive static call (`E0233` on fn type, not `int`).
    for &(label, src, expected_code) in &[
        (
            "iter13_b2_neg_deref_tparam_targs_e0242",
            "package main\nvar T int = 0\nfn F[T](p *T) { _ = (*T[int])(p) }\n",
            "E0242",
        ),
        (
            "iter13_b2_neg_deref_self_targs_e0242",
            "package main\ntype N int\nimpl N { fn F(p *N) { _ = (*Self[int])(p) } }\n",
            "E0242",
        ),
        (
            "iter13_b2_neg_local_const_shadows_some_e0214",
            "package main\nfn F() { const Some = 5; _ = Some(1) }\n",
            "E0214",
        ),
        (
            "iter13_b2_neg_pkg_const_shadows_some_e0214",
            "package main\nconst Some = 5\nfn F() { _ = Some(1) }\n",
            "E0214",
        ),
        (
            "iter13_b2_neg_pkg_const_shadows_int_e0214",
            "package main\nconst int = 5\nfn F() { _ = int(1) }\n",
            "E0214",
        ),
        (
            "iter13_b2_neg_pkg_const_deref_int_e0237",
            "package main\nconst int = 5\nfn F(p *int) { _ = (*int)(p) }\n",
            "E0237",
        ),
        (
            "iter13_b2_neg_pkg_const_targs_e0242",
            "package main\nconst C = 5\nfn F() { _ = C[int](1) }\n",
            "E0242",
        ),
        (
            "iter13_b2_neg_pkg_const_shadows_option_field_e0230",
            "package main\nconst Option = 5\nfn F() { _ = Option.None }\n",
            "E0230",
        ),
    ] {
        let out = mink_driver::check_source(&format!("{label}.mink"), src);
        let codes: Vec<_> = out
            .diagnostics
            .iter()
            .filter_map(|d| d.code.as_deref())
            .collect();
        assert!(
            codes.contains(&expected_code),
            "`{label}` expected `{expected_code}`, got {codes:?}:\n{}",
            out.render_diagnostics_plain()
        );
    }

    // 3. BUG-3: Full-pipeline Macro E2E reproducers for nested `[...]` closure return-type splices
    //    inside `for <b>; false; ...` — MUST emit single `E0272` on the bad splice (NEVER blaming
    //    valid `for <b>`, ZERO `__mink_ast_splice_` leaks), plus positive trailing-body JIT `42`.
    for &(label, src) in &[
        (
            "iter13_b3_e2e_arr_inferred_e0",
            r#"
            package main
            macro Bad() Ast {
                b := ast_parse_stmt("{ break }")
                e := ast_parse_expr("1 + 2")
                return ast_parse_stmt("for " + ast_splice(b) + "; false; _ = fn() [2][...]" + ast_splice(e) + " { _ = 1 }")
            }
            fn Run() int { Bad!(); return 0 }
            "#,
        ),
        (
            "iter13_b3_e2e_map_inferred_stmt",
            r#"
            package main
            macro Bad() Ast {
                b := ast_parse_stmt("{ break }")
                s := ast_parse_stmt("x := 42")
                return ast_parse_stmt("for " + ast_splice(b) + "; false; _ = fn() map[int][...]" + ast_splice(s) + " { _ = 1 }")
            }
            fn Run() int { Bad!(); return 0 }
            "#,
        ),
        (
            "iter13_b3_e2e_tuple_inferred_stmt",
            r#"
            package main
            macro Bad() Ast {
                b := ast_parse_stmt("{ break }")
                s := ast_parse_stmt("x := 42")
                return ast_parse_stmt("for " + ast_splice(b) + "; false; _ = fn() (int, [...]" + ast_splice(s) + ") { _ = 1 }")
            }
            fn Run() int { Bad!(); return 0 }
            "#,
        ),
        (
            "iter13_b3_e2e_fn_arr_inferred_stmt",
            r#"
            package main
            macro Bad() Ast {
                b := ast_parse_stmt("{ break }")
                s := ast_parse_stmt("x := 42")
                return ast_parse_stmt("for " + ast_splice(b) + "; false; _ = fn() fn() [2][...]" + ast_splice(s) + " { _ = 1 }")
            }
            fn Run() int { Bad!(); return 0 }
            "#,
        ),
    ] {
        let out = mink_driver::check_source(&format!("{label}.mink"), src);
        let codes: Vec<_> = out
            .diagnostics
            .iter()
            .filter_map(|d| d.code.as_deref())
            .collect();
        let e0272_count = codes.iter().filter(|&&c| c == "E0272").count();
        assert_eq!(
            e0272_count,
            1,
            "`{label}` expected exactly 1 E0272 (never blaming `b`), got {codes:?}:\n{}",
            out.render_diagnostics_plain()
        );
        assert!(
            out.diagnostics.iter().all(|d| {
                !d.message.contains("__mink_ast_splice_")
                    && d.labels
                        .iter()
                        .all(|lbl| !lbl.message.contains("__mink_ast_splice_"))
                    && d.help
                        .as_deref()
                        .is_none_or(|h| !h.contains("__mink_ast_splice_"))
            }),
            "`{label}` leaked splice placeholder:\n{}",
            out.render_diagnostics_plain()
        );
    }

    let b3_pos_jit = r#"
        package main
        macro GenLoop() Ast {
            x := ast_splice(ast_call_ident("x"))
            b := ast_parse_stmt("{ " + x + " = 42; i += 1 }")
            return ast_parse_stmt("for i := 0; i < 1; _ = [2][2]int{[2]int{1, 2}, [2]int{3, 4}} " + ast_splice(b))
        }
        fn Run() int {
            x := 0
            GenLoop!()
            return x
        }
    "#;
    assert_eq!(
        run_jit_i64("iter13_b3_pos_nested_arr_post_jit", b3_pos_jit),
        42
    );
}

#[test]
fn regression_m4a_iter13_chal1_bugs_4_and_5_e2e_jit_and_diags() {
    let run_pkgs_jit_i64 = |label: &str, files: &[(&str, &str)]| -> i64 {
        let mut out = mink_driver::check_packages(files);
        assert!(
            !out.diagnostics.has_errors(),
            "`{label}` failed:\n{}",
            out.render_diagnostics_plain()
        );
        let prog = out
            .compile_jit()
            .unwrap_or_else(|| panic!("`{label}` compile_jit failed"));
        prog.call_i64("Run")
    };

    // 1. BUG-4: Generic type parameter shadowing imported package / local types in patterns,
    //    struct literals, local `const`s, array lengths `[dep.K]int`, `[0; dep.K]`, and header
    //    `DeferredArrayLen`!
    let dep_b4 = r#"
        package dep
        type Pt struct { X int }
        type Color enum { Red; Blue }
        type AliasColor = Color
        type MyInt int
        type AliasInt = int
        type OptInt = Option[int]
        type ResInt = Result[int, string]
        const K = 3
    "#;

    for &(label, main_src, expected_code) in &[
        (
            "iter13_b4_const_dep_k_e0291",
            "package main\nimport \"dep\"\nfn F[dep]() int { const c = dep.K; return c }\n",
            "E0291",
        ),
        (
            "iter13_b4_const_dep_conv_e0291",
            "package main\nimport \"dep\"\nfn F[dep]() int { const c = dep.MyInt(42); return int(c) }\n",
            "E0291",
        ),
        (
            "iter13_b4_const_dep_alias_conv_e0291",
            "package main\nimport \"dep\"\nfn F[dep]() int { const c = dep.AliasInt(42); return c }\n",
            "E0291",
        ),
        (
            "iter13_b4_var_arr_dep_k_e0291",
            "package main\nimport \"dep\"\nfn F[dep]() int { var a [dep.K]int = [3]int{1, 2, 3}; return len(a) }\n",
            "E0291",
        ),
        (
            "iter13_b4_repeat_arr_dep_k_e0291",
            "package main\nimport \"dep\"\nfn F[dep]() int { a := [0; dep.K]; return len(a) }\n",
            "E0291",
        ),
        (
            "iter13_b4_struct_header_arr_dep_k_e0291",
            "package main\nimport \"dep\"\ntype Wrap[dep] struct { A [dep.K]int }\n",
            "E0291",
        ),
        (
            "iter13_b4_deferred_arr_dep_k_e0291",
            r#"
            package main
            import "dep"
            type Tag[T] int
            type HasN interface { type N }
            type Box struct {}
            impl HasN for Box { type N = int }
            const AssocLen Tag[Box.N] = 1
            type Wrap[dep] struct { A [dep.K + int(AssocLen)]int }
            "#,
            "E0291",
        ),
        (
            "iter13_b4_unqual_const_tparam_e0291",
            "package main\nconst K = 3\nfn F[K]() int { const c = K; return c }\n",
            "E0291",
        ),
        (
            "iter13_b4_unqual_conv_tparam_e0291",
            "package main\ntype MyInt int\nfn F[MyInt]() int { const c = MyInt(3); return int(c) }\n",
            "E0291",
        ),
        (
            "iter13_b4_pat_dep_struct_e0260",
            "package main\nimport \"dep\"\ntype MyPt = dep.Pt\nfn F[dep](p MyPt) int { match p { dep.Pt{X: x} => { return x } } }\n",
            "E0260",
        ),
        (
            "iter13_b4_pat_dep_enum_e0206",
            "package main\nimport \"dep\"\ntype MyColor = dep.Color\nfn F[dep](c MyColor) int { match c { dep.Color.Red => { return 1 } _ => { return 0 } } }\n",
            "E0206",
        ),
        (
            "iter13_b4_pat_dep_alias_enum_e0206",
            "package main\nimport \"dep\"\ntype MyColor = dep.Color\nfn F[dep](c MyColor) int { match c { dep.AliasColor.Red => { return 1 } _ => { return 0 } } }\n",
            "E0206",
        ),
        (
            "iter13_b4_pat_dep_alias_opt_e0260",
            "package main\nimport \"dep\"\ntype MyOpt = Option[int]\nfn F[dep](o MyOpt) int { match o { dep.OptInt.Some(v) => { return v } _ => { return 0 } } }\n",
            "E0260",
        ),
        (
            "iter13_b4_pat_dep_alias_res_e0260",
            "package main\nimport \"dep\"\ntype MyRes = Result[int, string]\nfn F[dep](r MyRes) int { match r { dep.ResInt.Ok(v) => { return v } _ => { return 0 } } }\n",
            "E0260",
        ),
        (
            "iter13_b4_unqual_struct_lit_tparam_e0226",
            "package main\ntype Pt struct { X int }\nfn F[Pt]() { _ = Pt{X: 1} }\n",
            "E0226",
        ),
        (
            "iter13_b4_unqual_struct_pat_tparam_e0226",
            "package main\ntype Pt struct { X int }\ntype AliasPt = Pt\nfn F[Pt](p AliasPt) { match p { Pt{X} => { _ = X } } }\n",
            "E0226",
        ),
        (
            "iter13_b4_unqual_enum_pat_tparam_e0206",
            "package main\ntype Color enum { Red; Blue }\ntype AliasColor = Color\nfn F[Color](c AliasColor) { match c { Color.Red => {} _ => {} } }\n",
            "E0206",
        ),
        (
            "iter13_b4_unqual_opt_pat_tparam_e0206",
            "package main\nfn F[Option](o int) { _ = o }\ntype OptA = Option[int]\nfn G[Option](o OptA) { match o { Option.Some(_) => {} _ => {} } }\n",
            "E0206",
        ),
        (
            "iter13_b4_unqual_res_pat_tparam_e0206",
            "package main\ntype ResA = Result[int, string]\nfn G[Result](r ResA) { match r { Result.Ok(_) => {} _ => {} } }\n",
            "E0206",
        ),
    ] {
        let out = mink_driver::check_packages(&[("dep/dep.mink", dep_b4), ("main.mink", main_src)]);
        let codes: Vec<_> = out
            .diagnostics
            .iter()
            .filter_map(|d| d.code.as_deref())
            .collect();
        assert!(
            codes.contains(&expected_code),
            "`{label}` expected `{expected_code}`, got {codes:?}:\n{}",
            out.render_diagnostics_plain()
        );
    }

    // BUG-4 positive control: non-shadowed `dep.*` patterns & consts execute cleanly (JIT `42`).
    let b4_pos_main = r#"
        package main
        import "dep"
        fn Run() int {
            const c1 = dep.K
            const c2 = dep.MyInt(36)
            var a [dep.K]int = [3]int{1, 2, 3}
            p := dep.Pt{X: 0}
            c := dep.Color.Red
            got := 0
            match p { dep.Pt{X: x} => { got += x } }
            match c { dep.Color.Red => { got += 0 } _ => { got += 100 } }
            match c { dep.AliasColor.Red => { got += 0 } _ => { got += 100 } }
            return c1 + int(c2) + len(a) + got
        }
    "#;
    assert_eq!(
        run_pkgs_jit_i64(
            "iter13_b4_positive_non_shadowed",
            &[("dep/dep.mink", dep_b4), ("main.mink", b4_pos_main)],
        ),
        42
    );

    // 2. BUG-5: Cross-package private associated-type visibility parity (BOTH normal AND macro
    //    modes) + private-method shadowing of public assoc types + sibling-file foreign interface!
    let dep_b5 = r#"
        package dep

        type privIface interface { type Secret }
        type HasPriv interface { type privItem }
        type PrivCarrier struct {}
        impl privIface for PrivCarrier { type Secret = int }
        impl HasPriv for PrivCarrier { type privItem = int }

        type privSuper interface { type Output }
        type PubSub interface { privSuper }
        type PubSubCarrier struct {}
        impl privSuper for PubSubCarrier { type Output = int }
        impl PubSub for PubSubCarrier {}

        type privMethodIface interface { fn Item() int }
        type HasItem interface { type Item }
        type DualPriv struct {}
        impl privMethodIface for DualPriv { fn Item() int { return 999 } }
        impl HasItem for DualPriv { type Item = int }

        type Maker interface { fn Make() int }
    "#;

    // 2a. BUG-5 negative visibility matrix in BOTH normal mode AND macro mode (`E0261`):
    for &(label, main_src) in &[
        (
            "iter13_b5_neg_normal_priv_assoc_type",
            "package main\nimport \"dep\"\nfn F(x dep.PrivCarrier.privItem) int { return x }\n",
        ),
        (
            "iter13_b5_neg_normal_priv_assoc_conv",
            "package main\nimport \"dep\"\nfn F() int { return dep.PrivCarrier.privItem(42) }\n",
        ),
        (
            "iter13_b5_neg_normal_priv_iface_assoc_type",
            "package main\nimport \"dep\"\nfn F(x dep.PrivCarrier.Secret) int { return x }\n",
        ),
        (
            "iter13_b5_neg_normal_priv_iface_assoc_conv",
            "package main\nimport \"dep\"\nfn F() int { return dep.PrivCarrier.Secret(42) }\n",
        ),
        (
            "iter13_b5_neg_normal_tparam_priv_assoc_type",
            "package main\nimport \"dep\"\nfn F[T dep.HasPriv](x T.privItem) T.privItem { return x }\n",
        ),
        (
            "iter13_b5_neg_normal_tparam_priv_assoc_conv",
            "package main\nimport \"dep\"\nfn F[T dep.HasPriv](x int) int { _ = T.privItem(x); return 0 }\n",
        ),
        (
            "iter13_b5_neg_macro_priv_assoc_type",
            "package main\nimport \"dep\"\nfn Helper(x dep.PrivCarrier.privItem) int { return x }\nmacro M() Ast { return ast_parse_expr(int_to_string(Helper(42))) }\nfn Run() int { return M!() }\n",
        ),
        (
            "iter13_b5_neg_macro_priv_assoc_conv",
            "package main\nimport \"dep\"\nmacro M() Ast { return ast_parse_expr(int_to_string(dep.PrivCarrier.privItem(42))) }\nfn Run() int { return M!() }\n",
        ),
        (
            "iter13_b5_neg_macro_priv_iface_assoc_type",
            "package main\nimport \"dep\"\nfn Helper(x dep.PrivCarrier.Secret) int { return x }\nmacro M() Ast { return ast_parse_expr(int_to_string(Helper(42))) }\nfn Run() int { return M!() }\n",
        ),
        (
            "iter13_b5_neg_macro_priv_iface_assoc_conv",
            "package main\nimport \"dep\"\nmacro M() Ast { return ast_parse_expr(int_to_string(dep.PrivCarrier.Secret(42))) }\nfn Run() int { return M!() }\n",
        ),
        (
            "iter13_b5_neg_macro_tparam_priv_assoc_conv",
            "package main\nimport \"dep\"\nfn Helper[T dep.HasPriv](x int) int { _ = T.privItem(x); return 0 }\nmacro M() Ast { return ast_parse_expr(int_to_string(Helper[dep.PrivCarrier](42))) }\nfn Run() int { return M!() }\n",
        ),
    ] {
        let out = mink_driver::check_packages(&[("dep/dep.mink", dep_b5), ("main.mink", main_src)]);
        let codes: Vec<_> = out
            .diagnostics
            .iter()
            .filter_map(|d| d.code.as_deref())
            .collect();
        assert!(
            codes.contains(&"E0261"),
            "`{label}` expected E0261, got {codes:?}:\n{}",
            out.render_diagnostics_plain()
        );
    }

    // 2b. BUG-5 positive parity:
    //     - `dep.DualPriv.Item(21)` (private method `privMethodIface.Item` does NOT shadow public `HasItem.Item`!)
    //     - Local `impl LocalSecret for dep.PrivCarrier { type Secret = int }` wins over hidden foreign `privIface.Secret`!
    //     - Promoted uppercase assoc via public subinterface `dep.PubSub` embedding `dep.privSuper { type Output }`!
    //     - Type-param with BOTH instance method `fn Item(self)` AND assoc `type Item` -> `T.Item(42)`!
    //     - Generic alias `Id[T].Make()` and `Id[T].Item(42)` via `check_type_param_static_call`!
    //     - Sibling-file foreign-interface impl: `a.mink` imports `dep` and implements `impl dep.Maker for Local`;
    //       `b.mink` does NOT import `dep` and calls `Local.Make()` -> JIT `42`!
    let main_b5_a = r#"
        package main
        import "dep"

        type LocalSecret interface { type Secret }
        impl LocalSecret for dep.PrivCarrier { type Secret = int }

        type DualBound interface {
            type Item
            fn Item(self) int
        }
        type DualLocal struct {}
        impl DualBound for DualLocal {
            type Item = int
            fn Item(self) int { return 999 }
        }

        type Id[T] = T
        type LocalMaker interface { fn Make() int }
        type Local struct {}
        impl dep.Maker for Local { fn Make() int { return 42 } }
        impl LocalMaker for DualLocal { fn Make() int { return 42 } }

        fn UsePromoted[T dep.PubSub](x T.Output) T.Output { return T.Output(x) }
        fn UseDualBound[T DualBound](x T.Item) T.Item {
            a := T.Item(x)
            b := Id[T].Item(a)
            return b
        }
        fn UseIdMaker[T LocalMaker]() int { return Id[T].Make() }

        fn RunPartA() int {
            r1 := dep.DualPriv.Item(21) + dep.DualPriv.Item(21)
            r2 := dep.PrivCarrier.Secret(42)
            r3 := UsePromoted[dep.PubSubCarrier](42)
            r4 := UseDualBound[DualLocal](42)
            r5 := UseIdMaker[DualLocal]()
            if r1 == 42 && r2 == 42 && r3 == 42 && r4 == 42 && r5 == 42 {
                return 42
            }
            return 0
        }
    "#;
    let main_b5_b = r#"
        package main

        fn Run() int {
            r_sibling := Local.Make()
            r_a := RunPartA()
            if r_sibling == 42 && r_a == 42 {
                return 42
            }
            return 0
        }
    "#;
    assert_eq!(
        run_pkgs_jit_i64(
            "iter13_b5_positive_dual_priv_local_override_promoted_and_sibling_file",
            &[
                ("dep/dep.mink", dep_b5),
                ("a.mink", main_b5_a),
                ("b.mink", main_b5_b),
            ],
        ),
        42
    );
}

#[test]
fn regression_m4a_iter14_clone_ast_redesign_all_4_defects_and_stress() {
    let run_jit = |label: &str, src: &str| -> (i64, String) {
        let mut out = mink_driver::check_source(&format!("{label}.mink"), src);
        assert!(
            !out.has_errors(),
            "`{label}` unexpected compile errors:\n{}",
            out.render_diagnostics_plain()
        );
        let ast_text = out.format_ast();
        let jit = out
            .compile_jit()
            .unwrap_or_else(|| panic!("`{label}` JIT failed:\n{}", out.render_diagnostics_plain()));
        (jit.call_i64("Run"), ast_text)
    };
    let check_codes = |label: &str, src: &str, expected: &[&str]| -> String {
        let out = mink_driver::check_source(&format!("{label}.mink"), src);
        let codes: Vec<&str> = out
            .diagnostics
            .iter()
            .filter_map(|d| d.code.as_deref())
            .collect();
        assert_eq!(
            codes,
            expected,
            "`{label}` expected codes {expected:?}, got {codes:?}:\n{}",
            out.render_diagnostics_plain()
        );
        out.format_ast()
    };

    // Common preamble for `Mark` / `NeedMark` / `Bridge` / `DstOf`
    let base_preamble = r#"
        package main
        type Mark interface { type Tag }
        type NeedMark[T Mark] struct { V T }
        type CtTarget struct {}
        type RtTarget struct {}
        type CtVal struct {}
        impl Mark for CtTarget { type Tag = __CT__ }
        impl Mark for CtVal { type Tag = __CT__ }
        impl Mark for RtTarget { type Tag = int }
        impl Mark for int { type Tag = int }

        type CtDummy struct {}
        type RtFinal struct {}
        type Bridge interface { type Dst }
        impl Bridge for CtTarget { type Dst = CtDummy }
        impl Bridge for RtTarget { type Dst = RtFinal }
        type DstOf[T Bridge] = T.Dst
    "#;

    // ------------------------------------------------------------------------
    // 1. ITER13-CHAL2-DEFECT-1 Suite (4 variants + non-macro controls)
    // ------------------------------------------------------------------------

    // 1a. `ATTACK_C3` with TWO `CtW1`/`CtW2` (`Ct1<->Ct2 + CtW1 + CtW2 + SubA4 + 3-cycle SubA1..3`)
    let defect1_c3_two_ctw = r#"
        package main
        type Mark interface { type Tag }
        type NeedMark[T Mark] struct { V T }
        type CtTarget struct {}
        type RtTarget struct {}
        type CtVal struct {}
        impl Mark for CtTarget { type Tag = __CT__ }
        impl Mark for CtVal { type Tag = __CT__ }
        impl Mark for RtTarget { type Tag = int }
        impl Mark for int { type Tag = int }

        type CtDummy1 struct {}
        type CtDummy2 struct {}
        type CtDummy3 struct {}
        type CtDummy4 struct {}
        type Rt1Fin struct {}
        type Rt2Fin struct {}
        type Rt3Fin struct {}
        type Rt4Fin struct {}
        type Bridge1 interface { type Dst }
        impl Bridge1 for CtTarget { type Dst = CtDummy1 }
        impl Bridge1 for RtTarget { type Dst = Rt1Fin }
        type Dst1[T Bridge1] = T.Dst
        type Bridge2 interface { type Dst }
        impl Bridge2 for CtTarget { type Dst = CtDummy2 }
        impl Bridge2 for RtTarget { type Dst = Rt2Fin }
        type Dst2[T Bridge2] = T.Dst
        type Bridge3 interface { type Dst }
        impl Bridge3 for CtTarget { type Dst = CtDummy3 }
        impl Bridge3 for RtTarget { type Dst = Rt3Fin }
        type Dst3[T Bridge3] = T.Dst
        type Bridge4 interface { type Dst }
        impl Bridge4 for CtTarget { type Dst = CtDummy4 }
        impl Bridge4 for RtTarget { type Dst = Rt4Fin }
        type Dst4[T Bridge4] = T.Dst

        type Box1 struct {}
        type Box2 struct {}
        type Ct1 interface { type Out; type Check1 }
        type Rt1 interface { type Out }
        type Ct2 interface { type Out; type Check2 }
        type Rt2 interface { type Out }
        impl Ct1 for Box1 { type Out = CtTarget; type Check1 = NeedMark[Box2.Out] }
        impl Rt1 for Box1 { type Out = RtTarget }
        impl Ct2 for Box2 { type Out = CtTarget; type Check2 = NeedMark[Box1.Out] }
        impl Rt2 for Box2 { type Out = RtTarget }
        type Carrier1 interface { type Val }; type Other1 struct {}
        impl Carrier1 for Other1 { type Val = Box1.Out }
        type Val1[T Carrier1] = T.Val
        type Super1 interface { type S }
        impl Super1 for Rt1Fin { type S = __CT__ }
        impl Super1 for Rt2Fin { type S = __CT__ }
        impl Super1 for Rt3Fin { type S = __CT__ }
        impl Super1 for Rt4Fin { type S = __CT__ }
        impl Super1 for Dst1[Val1[Other1]] { type S = int }
        impl Super1 for Dst2[Val1[Other1]] { type S = int }
        impl Super1 for Dst3[Val1[Other1]] { type S = int }
        impl Super1 for Dst4[Val1[Other1]] { type S = int }

        type BoxW1 struct {}
        type CtW1 interface { type Out; type CheckW }
        type RtW1 interface { type Out }
        impl CtW1 for BoxW1 { type Out = CtTarget; type CheckW = NeedMark[Rt1Fin.Y] }
        impl RtW1 for BoxW1 { type Out = RtTarget }
        type CarrierW1 interface { type Val }; type OtherW1 struct {}
        impl CarrierW1 for OtherW1 { type Val = BoxW1.Out }
        type ValW1[T CarrierW1] = T.Val
        type SuperW1 interface { type SW }
        impl SuperW1 for Rt1Fin { type SW = __CT__ }
        impl SuperW1 for Dst1[ValW1[OtherW1]] { type SW = int }

        type BoxW2 struct {}
        type CtW2 interface { type Out; type CheckW }
        type RtW2 interface { type Out }
        impl CtW2 for BoxW2 { type Out = CtTarget; type CheckW = NeedMark[Rt2Fin.Y] }
        impl RtW2 for BoxW2 { type Out = RtTarget }
        type CarrierW2 interface { type Val }; type OtherW2 struct {}
        impl CarrierW2 for OtherW2 { type Val = BoxW2.Out }
        type ValW2[T CarrierW2] = T.Val
        type SuperW2 interface { type SW }
        impl SuperW2 for Rt2Fin { type SW = __CT__ }
        impl SuperW2 for Dst2[ValW2[OtherW2]] { type SW = int }

        type SubA4 interface { Super1; type Z }
        type SubB4 interface { type Z }
        impl SubA4 for Rt4Fin { type Z = int }
        impl SubB4 for Rt4Fin { type Z = CtVal }

        type SubA1 interface { Super1; SuperW1; type X; type Y; type Z; type Peer; type Peer4 }
        type SubB1 interface { type X; type Y; type Z }
        impl SubA1 for Rt1Fin { type X = int; type Y = CtVal; type Z = int; type Peer = NeedMark[Rt2Fin.Z]; type Peer4 = NeedMark[Rt4Fin.Z] }
        impl SubB1 for Rt1Fin { type X = bool; type Y = int; type Z = CtVal }

        type SubA2 interface { Super1; SuperW2; type Y; type Z; type Peer }
        type SubB2 interface { type Y; type Z }
        impl SubA2 for Rt2Fin { type Y = CtVal; type Z = int; type Peer = NeedMark[Rt3Fin.Z] }
        impl SubB2 for Rt2Fin { type Y = int; type Z = CtVal }

        type SubA3 interface { Super1; type Z; type Peer }
        type SubB3 interface { type Z }
        impl SubA3 for Rt3Fin { type Z = int; type Peer = NeedMark[Rt1Fin.Z] }
        impl SubB3 for Rt3Fin { type Z = CtVal }

        fn Use1(x Rt1Fin.X) int { return x }
        macro Keep(x Ast) Ast { return x }
        fn Run() int { return Use1(Keep!(42)) }
    "#;
    assert_eq!(
        run_jit(
            "d1_c3_two_ctw_ctrl",
            &defect1_c3_two_ctw.replace("__CT__", "int")
        )
        .0,
        42
    );
    let (v, ast_s) = run_jit(
        "d1_c3_two_ctw_macro",
        &defect1_c3_two_ctw.replace("__CT__", "Ast"),
    );
    assert_eq!(v, 42);
    assert!(
        ast_s.contains("Impl SubA1 for Rt1Fin")
            && ast_s.contains("Impl SubA2 for Rt2Fin")
            && ast_s.contains("Impl SubA3 for Rt3Fin")
            && ast_s.contains("Impl SubA4 for Rt4Fin")
            && !ast_s.contains("Impl CtW1 for BoxW1")
            && !ast_s.contains("Impl CtW2 for BoxW2"),
        "d1_c3_two_ctw unexpected AST:\n{ast_s}"
    );

    // 1b & 1c. `CtOne1 + CtOne2 + CtW` with 3-cycle AND 4-cycle
    let make_two_ctone_ctw_cycle = |four_cycle: bool, bad_body: bool| -> String {
        let rt4_defs = if four_cycle {
            r#"
            type CtDummy4 struct {}
            type Rt4Fin struct {}
            type Bridge4 interface { type Dst }
            impl Bridge4 for CtTarget { type Dst = CtDummy4 }
            impl Bridge4 for RtTarget { type Dst = Rt4Fin }
            type Dst4[T Bridge4] = T.Dst
            impl Super1 for Rt4Fin { type S = __CT__ }
            impl Super1 for Dst4[ValOne1[OtherOne1]] { type S = int }
            impl Super2 for Rt4Fin { type S2 = __CT__ }
            impl Super2 for Dst4[ValOne2[OtherOne2]] { type S2 = int }
            type SubA4 interface { Super1; Super2; type Z; type Peer }
            type SubB4 interface { type Z }
            impl SubA4 for Rt4Fin { type Z = int; type Peer = NeedMark[Rt1Fin.Z] }
            impl SubB4 for Rt4Fin { type Z = CtVal }
            "#
        } else {
            ""
        };
        let suba3_peer = if four_cycle { "Rt4Fin.Z" } else { "Rt1Fin.Z" };
        let (suba1_sig, suba1_impl_fn, run_expr) = if bad_body {
            (
                "; fn Bad(*self) int",
                "; fn Bad(*self) int { return \"oops\" }",
                "return Keep!(42)",
            )
        } else {
            ("", "", "return Use1(Keep!(42))")
        };
        format!(
            r#"
            package main
            type Mark interface {{ type Tag }}
            type NeedMark[T Mark] struct {{ V T }}
            type CtTarget struct {{}}
            type RtTarget struct {{}}
            type CtVal struct {{}}
            impl Mark for CtTarget {{ type Tag = __CT__ }}
            impl Mark for CtVal {{ type Tag = __CT__ }}
            impl Mark for RtTarget {{ type Tag = int }}
            impl Mark for int {{ type Tag = int }}

            type CtDummy1 struct {{}}
            type CtDummy2 struct {{}}
            type CtDummy3 struct {{}}
            type Rt1Fin struct {{}}
            type Rt2Fin struct {{}}
            type Rt3Fin struct {{}}
            type Bridge1 interface {{ type Dst }}
            impl Bridge1 for CtTarget {{ type Dst = CtDummy1 }}
            impl Bridge1 for RtTarget {{ type Dst = Rt1Fin }}
            type Dst1[T Bridge1] = T.Dst
            type Bridge2 interface {{ type Dst }}
            impl Bridge2 for CtTarget {{ type Dst = CtDummy2 }}
            impl Bridge2 for RtTarget {{ type Dst = Rt2Fin }}
            type Dst2[T Bridge2] = T.Dst
            type Bridge3 interface {{ type Dst }}
            impl Bridge3 for CtTarget {{ type Dst = CtDummy3 }}
            impl Bridge3 for RtTarget {{ type Dst = Rt3Fin }}
            type Dst3[T Bridge3] = T.Dst

            type BoxOne1 struct {{}}
            type CtOne1 interface {{ type Out; type CheckOne }}
            type RtOne1 interface {{ type Out }}
            impl CtOne1 for BoxOne1 {{ type Out = CtTarget; type CheckOne = NeedMark[CtVal] }}
            impl RtOne1 for BoxOne1 {{ type Out = RtTarget }}
            type CarrierOne1 interface {{ type Val }}; type OtherOne1 struct {{}}
            impl CarrierOne1 for OtherOne1 {{ type Val = BoxOne1.Out }}
            type ValOne1[T CarrierOne1] = T.Val
            type Super1 interface {{ type S }}
            impl Super1 for Rt1Fin {{ type S = __CT__ }}
            impl Super1 for Rt2Fin {{ type S = __CT__ }}
            impl Super1 for Rt3Fin {{ type S = __CT__ }}
            impl Super1 for Dst1[ValOne1[OtherOne1]] {{ type S = int }}
            impl Super1 for Dst2[ValOne1[OtherOne1]] {{ type S = int }}
            impl Super1 for Dst3[ValOne1[OtherOne1]] {{ type S = int }}

            type BoxOne2 struct {{}}
            type CtOne2 interface {{ type Out; type CheckOne }}
            type RtOne2 interface {{ type Out }}
            impl CtOne2 for BoxOne2 {{ type Out = CtTarget; type CheckOne = NeedMark[CtVal] }}
            impl RtOne2 for BoxOne2 {{ type Out = RtTarget }}
            type CarrierOne2 interface {{ type Val }}; type OtherOne2 struct {{}}
            impl CarrierOne2 for OtherOne2 {{ type Val = BoxOne2.Out }}
            type ValOne2[T CarrierOne2] = T.Val
            type Super2 interface {{ type S2 }}
            impl Super2 for Rt1Fin {{ type S2 = __CT__ }}
            impl Super2 for Rt2Fin {{ type S2 = __CT__ }}
            impl Super2 for Rt3Fin {{ type S2 = __CT__ }}
            impl Super2 for Dst1[ValOne2[OtherOne2]] {{ type S2 = int }}
            impl Super2 for Dst2[ValOne2[OtherOne2]] {{ type S2 = int }}
            impl Super2 for Dst3[ValOne2[OtherOne2]] {{ type S2 = int }}

            type BoxW struct {{}}
            type CtW interface {{ type Out; type CheckW }}
            type RtW interface {{ type Out }}
            impl CtW for BoxW {{ type Out = CtTarget; type CheckW = NeedMark[Rt1Fin.Y] }}
            impl RtW for BoxW {{ type Out = RtTarget }}
            type CarrierW interface {{ type Val }}; type OtherW struct {{}}
            impl CarrierW for OtherW {{ type Val = BoxW.Out }}
            type ValW[T CarrierW] = T.Val
            type SuperW interface {{ type SW }}
            impl SuperW for Rt1Fin {{ type SW = __CT__ }}
            impl SuperW for Dst1[ValW[OtherW]] {{ type SW = int }}

            {rt4_defs}

            type SubA1 interface {{ Super1; Super2; SuperW; type X; type Y; type Z; type Peer{suba1_sig} }}
            type SubB1 interface {{ type X; type Y; type Z }}
            impl SubA1 for Rt1Fin {{ type X = int; type Y = CtVal; type Z = int; type Peer = NeedMark[Rt2Fin.Z]{suba1_impl_fn} }}
            impl SubB1 for Rt1Fin {{ type X = bool; type Y = int; type Z = CtVal }}

            type SubA2 interface {{ Super1; Super2; type Z; type Peer }}
            type SubB2 interface {{ type Z }}
            impl SubA2 for Rt2Fin {{ type Z = int; type Peer = NeedMark[Rt3Fin.Z] }}
            impl SubB2 for Rt2Fin {{ type Z = CtVal }}

            type SubA3 interface {{ Super1; Super2; type Z; type Peer }}
            type SubB3 interface {{ type Z }}
            impl SubA3 for Rt3Fin {{ type Z = int; type Peer = NeedMark[{suba3_peer}] }}
            impl SubB3 for Rt3Fin {{ type Z = CtVal }}

            fn Use1(x Rt1Fin.X) int {{ return x }}
            macro Keep(x Ast) Ast {{ return x }}
            fn Run() int {{ {run_expr} }}
            "#
        )
    };
    for &(label, four_cycle) in &[
        ("d1_two_ctone_ctw_3cyc", false),
        ("d1_two_ctone_ctw_4cyc", true),
    ] {
        let tmpl = make_two_ctone_ctw_cycle(four_cycle, false);
        assert_eq!(
            run_jit(&format!("{label}_ctrl"), &tmpl.replace("__CT__", "int")).0,
            42
        );
        let (v, ast_s) = run_jit(&format!("{label}_macro"), &tmpl.replace("__CT__", "Ast"));
        assert_eq!(v, 42);
        assert!(
            ast_s.contains("Impl SubA1 for Rt1Fin")
                && ast_s.contains("Impl SubA2 for Rt2Fin")
                && ast_s.contains("Impl SubA3 for Rt3Fin")
                && !ast_s.contains("Impl CtOne1 for BoxOne1")
                && !ast_s.contains("Impl CtOne2 for BoxOne2")
                && !ast_s.contains("Impl CtW for BoxW"),
            "`{label}` unexpected AST:\n{ast_s}"
        );
    }

    // 1d. `CtOne + TWO CtW1/CtW2 + 3-cycle`
    let defect1_ctone_two_ctw = r#"
        package main
        type Mark interface { type Tag }
        type NeedMark[T Mark] struct { V T }
        type CtTarget struct {}
        type RtTarget struct {}
        type CtVal struct {}
        impl Mark for CtTarget { type Tag = __CT__ }
        impl Mark for CtVal { type Tag = __CT__ }
        impl Mark for RtTarget { type Tag = int }
        impl Mark for int { type Tag = int }

        type CtDummy1 struct {}
        type CtDummy2 struct {}
        type CtDummy3 struct {}
        type Rt1Fin struct {}
        type Rt2Fin struct {}
        type Rt3Fin struct {}
        type Bridge1 interface { type Dst }
        impl Bridge1 for CtTarget { type Dst = CtDummy1 }
        impl Bridge1 for RtTarget { type Dst = Rt1Fin }
        type Dst1[T Bridge1] = T.Dst
        type Bridge2 interface { type Dst }
        impl Bridge2 for CtTarget { type Dst = CtDummy2 }
        impl Bridge2 for RtTarget { type Dst = Rt2Fin }
        type Dst2[T Bridge2] = T.Dst
        type Bridge3 interface { type Dst }
        impl Bridge3 for CtTarget { type Dst = CtDummy3 }
        impl Bridge3 for RtTarget { type Dst = Rt3Fin }
        type Dst3[T Bridge3] = T.Dst

        type BoxOne struct {}
        type CtOne interface { type Out; type CheckOne }
        type RtOne interface { type Out }
        impl CtOne for BoxOne { type Out = CtTarget; type CheckOne = NeedMark[CtVal] }
        impl RtOne for BoxOne { type Out = RtTarget }
        type CarrierOne interface { type Val }; type OtherOne struct {}
        impl CarrierOne for OtherOne { type Val = BoxOne.Out }
        type ValOne[T CarrierOne] = T.Val
        type Super1 interface { type S }
        impl Super1 for Rt1Fin { type S = __CT__ }
        impl Super1 for Rt2Fin { type S = __CT__ }
        impl Super1 for Rt3Fin { type S = __CT__ }
        impl Super1 for Dst1[ValOne[OtherOne]] { type S = int }
        impl Super1 for Dst2[ValOne[OtherOne]] { type S = int }
        impl Super1 for Dst3[ValOne[OtherOne]] { type S = int }

        type BoxW1 struct {}
        type CtW1 interface { type Out; type CheckW }
        type RtW1 interface { type Out }
        impl CtW1 for BoxW1 { type Out = CtTarget; type CheckW = NeedMark[Rt1Fin.Y] }
        impl RtW1 for BoxW1 { type Out = RtTarget }
        type CarrierW1 interface { type Val }; type OtherW1 struct {}
        impl CarrierW1 for OtherW1 { type Val = BoxW1.Out }
        type ValW1[T CarrierW1] = T.Val
        type SuperW1 interface { type SW }
        impl SuperW1 for Rt1Fin { type SW = __CT__ }
        impl SuperW1 for Dst1[ValW1[OtherW1]] { type SW = int }

        type BoxW2 struct {}
        type CtW2 interface { type Out; type CheckW }
        type RtW2 interface { type Out }
        impl CtW2 for BoxW2 { type Out = CtTarget; type CheckW = NeedMark[Rt2Fin.Y] }
        impl RtW2 for BoxW2 { type Out = RtTarget }
        type CarrierW2 interface { type Val }; type OtherW2 struct {}
        impl CarrierW2 for OtherW2 { type Val = BoxW2.Out }
        type ValW2[T CarrierW2] = T.Val
        type SuperW2 interface { type SW }
        impl SuperW2 for Rt2Fin { type SW = __CT__ }
        impl SuperW2 for Dst2[ValW2[OtherW2]] { type SW = int }

        type SubA1 interface { Super1; SuperW1; type X; type Y; type Z; type Peer }
        type SubB1 interface { type X; type Y; type Z }
        impl SubA1 for Rt1Fin { type X = int; type Y = CtVal; type Z = int; type Peer = NeedMark[Rt2Fin.Z] }
        impl SubB1 for Rt1Fin { type X = bool; type Y = int; type Z = CtVal }

        type SubA2 interface { Super1; SuperW2; type Y; type Z; type Peer }
        type SubB2 interface { type Y; type Z }
        impl SubA2 for Rt2Fin { type Y = CtVal; type Z = int; type Peer = NeedMark[Rt3Fin.Z] }
        impl SubB2 for Rt2Fin { type Y = int; type Z = CtVal }

        type SubA3 interface { Super1; type Z; type Peer }
        type SubB3 interface { type Z }
        impl SubA3 for Rt3Fin { type Z = int; type Peer = NeedMark[Rt1Fin.Z] }
        impl SubB3 for Rt3Fin { type Z = CtVal }

        fn Use1(x Rt1Fin.X) int { return x }
        macro Keep(x Ast) Ast { return x }
        fn Run() int { return Use1(Keep!(42)) }
    "#;
    assert_eq!(
        run_jit(
            "d1_ctone_two_ctw_ctrl",
            &defect1_ctone_two_ctw.replace("__CT__", "int")
        )
        .0,
        42
    );
    let (v, ast_s) = run_jit(
        "d1_ctone_two_ctw_macro",
        &defect1_ctone_two_ctw.replace("__CT__", "Ast"),
    );
    assert_eq!(v, 42);
    assert!(
        ast_s.contains("Impl SubA1 for Rt1Fin")
            && ast_s.contains("Impl SubA2 for Rt2Fin")
            && ast_s.contains("Impl SubA3 for Rt3Fin")
            && !ast_s.contains("Impl CtOne for BoxOne")
            && !ast_s.contains("Impl CtW1 for BoxW1")
            && !ast_s.contains("Impl CtW2 for BoxW2"),
        "d1_ctone_two_ctw unexpected AST:\n{ast_s}"
    );

    // ------------------------------------------------------------------------
    // 2. ITER13-CHAL2-DEFECT-2 Suite (6B-PURE + CtD + UseD, CtOne, MarkW/MarkD, P*, Controls)
    // ------------------------------------------------------------------------
    let make_6b_pure_ctd_used = |with_ctone: bool, with_usesuba: bool| -> String {
        let (ctone_defs, super1_on_sub) = if with_ctone {
            (
                r#"
                type BoxOne struct {}
                type CtOne interface { type Out; type CheckOne }
                type RtOne interface { type Out }
                impl CtOne for BoxOne { type Out = CtTarget; type CheckOne = NeedMark[CtVal] }
                impl RtOne for BoxOne { type Out = RtTarget }
                type CarrierOne interface { type Val }; type OtherOne struct {}
                impl CarrierOne for OtherOne { type Val = BoxOne.Out }
                type ValOne[T CarrierOne] = T.Val
                type Super1 interface { type S }
                impl Super1 for RtFinal { type S = Ast }
                impl Super1 for DstOf[ValOne[OtherOne]] { type S = int }
                "#,
                "Super1; ",
            )
        } else {
            ("", "")
        };
        let (use_sub_fn, run_ret) = if with_usesuba {
            (
                "fn UseSubA(x RtFinal.X) int { return x }",
                "return UseSubA(Keep!(42))",
            )
        } else {
            ("", "return Keep!(42)")
        };
        format!(
            r#"
            {base_preamble}
            {ctone_defs}
            type BoxW struct {{}}
            type CtW interface {{ type Out; type CheckW }}
            type RtW interface {{ type Out }}
            impl CtW for BoxW {{ type Out = CtTarget; type CheckW = NeedMark[RtFinal.Y] }}
            impl RtW for BoxW {{ type Out = RtTarget }}
            type CarrierW interface {{ type Val }}; type OtherW struct {{}}
            impl CarrierW for OtherW {{ type Val = BoxW.Out }}
            type ValOfW[T CarrierW] = T.Val
            type SuperW interface {{ type SW }}
            impl SuperW for RtFinal {{ type SW = Ast }}
            impl SuperW for DstOf[ValOfW[OtherW]] {{ type SW = int }}

            type BoxD struct {{}}
            type CtD interface {{ type Out; type CheckD }}
            type RtD interface {{ type Out }}
            impl CtD for BoxD {{ type Out = CtTarget; type CheckD = NeedMark[RtFinal.Y] }}
            impl RtD for BoxD {{ type Out = RtTarget }}

            type SubA1 interface {{ {super1_on_sub}SuperW; type X; type Y }}
            type SubB1 interface {{ type X; type Y }}
            impl SubA1 for RtFinal {{ type X = int; type Y = CtVal }}
            impl SubB1 for RtFinal {{ type X = bool; type Y = int }}

            fn UseD(x BoxD.Out) RtTarget {{ return x }}
            {use_sub_fn}
            macro Keep(x Ast) Ast {{ return x }}
            fn Run() int {{ _ = UseD(RtTarget{{}}); {run_ret} }}
            "#
        )
        .replace("__CT__", "Ast")
    };
    for &(label, with_ctone, with_usesuba) in &[
        ("d2_6bpure_ctd_used", false, false),
        ("d2_ctone_6bpure_ctd_used", true, false),
        ("d2_6bpure_ctd_used_with_usesuba_ctrl", false, true),
    ] {
        let (v, ast_s) = run_jit(label, &make_6b_pure_ctd_used(with_ctone, with_usesuba));
        assert_eq!(v, 42);
        assert!(
            !ast_s.contains("Impl CtD for BoxD"),
            "`{label}` must strip CtD:\n{ast_s}"
        );
        if with_usesuba {
            assert!(
                ast_s.contains("Impl SubA1 for RtFinal"),
                "`{label}` must keep SubA1"
            );
        }
    }

    // 2d. Distinct-seed adversarial `MarkW`/`MarkD`/`WrongRt` variant of DEFECT-2
    let d2_distinct_seed = r#"
        package main
        type MarkW interface { type Tag }
        type NeedMarkW[T MarkW] struct { V T }
        type MarkD interface { type Tag }
        type NeedMarkD[T MarkD] struct { V T }
        type CtValW struct {}; type CtValD struct {}
        type CtTarget struct {}; type RtTarget struct {}
        impl MarkW for CtValW { type Tag = Ast }
        impl MarkW for int { type Tag = int }
        impl MarkD for CtValD { type Tag = Ast }
        impl MarkD for int { type Tag = int }

        type CtDummy struct {}; type RtFinal struct {}
        type Bridge interface { type Dst }
        impl Bridge for CtTarget { type Dst = CtDummy }
        impl Bridge for RtTarget { type Dst = RtFinal }
        type DstOf[T Bridge] = T.Dst

        type BoxW struct {}
        type CtW interface { type Out; type CheckW }
        type RtW interface { type Out }
        impl CtW for BoxW { type Out = CtTarget; type CheckW = NeedMarkW[RtFinal.YW] }
        impl RtW for BoxW { type Out = RtTarget }
        type CarrierW interface { type Val }; type OtherW struct {}
        impl CarrierW for OtherW { type Val = BoxW.Out }
        type ValOfW[T CarrierW] = T.Val
        type SuperW interface { type SW }
        impl SuperW for RtFinal { type SW = Ast }
        impl SuperW for DstOf[ValOfW[OtherW]] { type SW = int }

        type BoxD struct {}
        type CtD interface { type Out; type CheckD }
        type RtD interface { type Out }
        impl CtD for BoxD { type Out = CtTarget; type CheckD = NeedMarkD[RtFinal.YD] }
        impl RtD for BoxD { type Out = RtTarget }

        type SubA1 interface { SuperW; type X; type YW; type YD }
        type SubB1 interface { type X; type YW; type YD }
        impl SubA1 for RtFinal { type X = int; type YW = CtValW; type YD = CtValD }
        impl SubB1 for RtFinal { type X = bool; type YW = int; type YD = int }

        fn UseD(x BoxD.Out) RtTarget { return x }
        macro Keep(x Ast) Ast { return x }
        fn Run() int { _ = UseD(RtTarget{}); return Keep!(42) }
    "#;
    let (v, ast_s) = run_jit("d2_distinct_seed_markw_markd", d2_distinct_seed);
    assert_eq!(v, 42);
    assert!(!ast_s.contains("Impl CtD for BoxD"));

    // 2e. Alpha-equivalent `P*` test (`A <-> B` + `C` + `F(C.X) bool`) -> `Ok(42)`
    let d2_p_star = r#"
        package main
        type Mark interface { type Tag }
        type NeedMark[T Mark] struct { V T }
        type T1 struct {}
        type T2 struct {}
        impl Mark for T1 { type Tag = Ast }
        impl Mark for T2 { type Tag = int }
        type A struct {}; type B struct {}; type C struct {}
        type IA1 interface { type Out; type Check }; type IA2 interface { type Out }
        impl IA1 for A { type Out = T1; type Check = NeedMark[B.Out] }
        impl IA2 for A { type Out = T2 }
        type IB1 interface { type Out; type Check }; type IB2 interface { type Out }
        impl IB1 for B { type Out = T1; type Check = NeedMark[A.Out] }
        impl IB2 for B { type Out = T2 }
        type IC1 interface { type X; type Check }; type IC2 interface { type X }
        impl IC1 for C { type X = int; type Check = NeedMark[A.Out] }
        impl IC2 for C { type X = bool }
        fn F(x C.X) bool { return x }
        macro Keep(x Ast) Ast { return x }
        fn Run() int { _ = F(true); return Keep!(42) }
    "#;
    let (v, ast_s) = run_jit("d2_p_star_alpha_equiv", d2_p_star);
    assert_eq!(v, 42);
    assert!(!ast_s.contains("Impl IC1 for C"));

    // 2f. `D4A_plus_CaseB_RtUse` (P* reconciliation per formal P* Impossibility Theorem,
    //     `m4a_iter14_exp_2` §2.3 & `m4a_iter14_chal_2` `ITER14-CHAL2-DEFECT-3`): with no
    //     `UseSubA` and no `SubA1.Bad`, both `SubA1` (`RtUse`) and `CtD` (`UseD`) are pure P*
    //     candidates; uniform `ExtScore::le_all` deterministically selects the 0-error world
    //     (`Ok(42)`) while stripping `Ct1`, `Ct2`, and `CtD`.
    let d2_d4a_caseb_rtuse = format!(
        r#"
        {base_preamble}
        type Box1 struct {{}}; type Box2 struct {{}}
        type Ct1 interface {{ type Out; type Check1 }}; type Rt1 interface {{ type Out }}
        type Ct2 interface {{ type Out; type Check2 }}; type Rt2 interface {{ type Out }}
        impl Ct1 for Box1 {{ type Out = CtTarget; type Check1 = NeedMark[Box2.Out] }}
        impl Rt1 for Box1 {{ type Out = RtTarget }}
        impl Ct2 for Box2 {{ type Out = CtTarget; type Check2 = NeedMark[Box1.Out] }}
        impl Rt2 for Box2 {{ type Out = RtTarget }}
        type Carrier1 interface {{ type Val }}; type Other1 struct {{}}
        impl Carrier1 for Other1 {{ type Val = Box1.Out }}
        type Val1[T Carrier1] = T.Val
        type Super1 interface {{ type S }}
        impl Super1 for RtFinal {{ type S = __CT__ }}
        impl Super1 for DstOf[Val1[Other1]] {{ type S = int }}

        type BoxD struct {{}}
        type CtD interface {{ type Out; type CheckD }}
        type RtD interface {{ type Out }}
        impl CtD for BoxD {{ type Out = CtTarget; type CheckD = NeedMark[RtFinal.Y] }}
        impl RtD for BoxD {{ type Out = RtTarget }}

        type SubA1 interface {{ Super1; type X; type Y }}
        type SubB1 interface {{ type X; type Y }}
        impl SubA1 for RtFinal {{ type X = int; type Y = CtVal }}
        impl SubB1 for RtFinal {{ type X = bool; type Y = int }}

        fn UseD(x BoxD.Out) RtTarget {{ return x }}
        fn RtUse(x RtFinal.X) bool {{ return x }}
        macro Keep(x Ast) Ast {{ return x }}
        fn Run() int {{ _ = UseD(RtTarget{{}}); return Keep!(42) }}
        "#
    );
    let (v_cb, ast_cb) = run_jit(
        "d2_d4a_caseb_rtuse_pstar",
        &d2_d4a_caseb_rtuse.replace("__CT__", "Ast"),
    );
    assert_eq!(v_cb, 42);
    assert!(
        !ast_cb.contains("Impl Ct1 for Box1")
            && !ast_cb.contains("Impl Ct2 for Box2")
            && !ast_cb.contains("Impl CtD for BoxD"),
        "d2_d4a_caseb_rtuse unexpected AST:\n{ast_cb}"
    );

    // ------------------------------------------------------------------------
    // 3. ITER13-CHAL2-DEFECT-3 Suite (2-way C7-PURE + projected CtD: ast_body, UseD, 2-leaf CtD1+CtD2)
    // ------------------------------------------------------------------------
    let make_c7_cluster = |k: usize, is_bool: bool| -> String {
        let (x_a, x_b) = if is_bool {
            ("bool", "int")
        } else {
            ("int", "bool")
        };
        format!(
            r#"
            type Rt{k}Fin struct {{}}
            type Bridge{k} interface {{ type Dst }}
            impl Bridge{k} for CtTarget {{ type Dst = CtDummy }}
            impl Bridge{k} for RtTarget {{ type Dst = Rt{k}Fin }}
            type Dst{k}[T Bridge{k}] = T.Dst
            type BoxW{k} struct {{}}
            type CtW{k} interface {{ type Out; type CheckW }}
            type RtW{k} interface {{ type Out }}
            impl CtW{k} for BoxW{k} {{ type Out = CtTarget; type CheckW = NeedMark[Rt{k}Fin.Y] }}
            impl RtW{k} for BoxW{k} {{ type Out = RtTarget }}
            type CarrierW{k} interface {{ type Val }}; type OtherW{k} struct {{}}
            impl CarrierW{k} for OtherW{k} {{ type Val = BoxW{k}.Out }}
            type ValW{k}[T CarrierW{k}] = T.Val
            type SuperW{k} interface {{ type SW }}
            impl SuperW{k} for Rt{k}Fin {{ type SW = Ast }}
            impl SuperW{k} for Dst{k}[ValW{k}[OtherW{k}]] {{ type SW = int }}
            type SubA{k} interface {{ SuperW{k}; type X; type Y }}
            type SubB{k} interface {{ type X; type Y }}
            impl SubA{k} for Rt{k}Fin {{ type X = {x_a}; type Y = CtVal }}
            impl SubB{k} for Rt{k}Fin {{ type X = {x_b}; type Y = int }}
            "#
        )
    };
    let c1 = make_c7_cluster(1, false);
    let c2 = make_c7_cluster(2, true);
    let d3_ast_body = format!(
        r#"
        {base_preamble}
        {c1}
        {c2}
        type BoxD struct {{}}
        type CtD interface {{ type Out; type CheckD; fn CtOnly(*self) int }}
        type RtD interface {{ type Out }}
        impl CtD for BoxD {{
            type Out = CtTarget
            type CheckD = NeedMark[Rt1Fin.Y]
            fn CtOnly(*self) int {{ _ = ast_parse_expr("1"); return 1 }}
        }}
        impl RtD for BoxD {{ type Out = RtTarget }}
        type CarrierD interface {{ type Val }}; type OtherD struct {{}}
        impl CarrierD for OtherD {{ type Val = BoxD.Out }}

        fn UseAnd(a Rt1Fin.X, b Rt2Fin.X) int {{ if b {{ return a }} return 0 }}
        macro Keep(x Ast) Ast {{ return x }}
        fn Run() int {{ return UseAnd(Keep!(42), true) }}
        "#
    )
    .replace("__CT__", "Ast");
    let (v, ast_s) = run_jit("d3_2way_c7pure_projected_ctd_astbody", &d3_ast_body);
    assert_eq!(v, 42);
    assert!(
        ast_s.contains("Impl SubA1 for Rt1Fin")
            && ast_s.contains("Impl SubA2 for Rt2Fin")
            && !ast_s.contains("Impl CtW1 for BoxW1")
            && !ast_s.contains("Impl CtW2 for BoxW2")
            && !ast_s.contains("Impl CtD for BoxD"),
        "d3_ast_body unexpected AST:\n{ast_s}"
    );

    let d3_used = format!(
        r#"
        {base_preamble}
        {c1}
        {c2}
        type BoxD struct {{}}
        type CtD interface {{ type Out; type CheckD }}
        type RtD interface {{ type Out }}
        impl CtD for BoxD {{ type Out = CtTarget; type CheckD = NeedMark[Rt1Fin.Y] }}
        impl RtD for BoxD {{ type Out = RtTarget }}
        fn UseD(x BoxD.Out) RtTarget {{ return x }}
        fn UseAnd(a Rt1Fin.X, b Rt2Fin.X) int {{ if b {{ return a }} return 0 }}
        macro Keep(x Ast) Ast {{ return x }}
        fn Run() int {{ _ = UseD(RtTarget{{}}); return UseAnd(Keep!(42), true) }}
        "#
    )
    .replace("__CT__", "Ast");
    let (v, ast_s) = run_jit("d3_2way_c7pure_projected_ctd_used", &d3_used);
    assert_eq!(v, 42);
    assert!(
        ast_s.contains("Impl SubA1 for Rt1Fin")
            && ast_s.contains("Impl SubA2 for Rt2Fin")
            && !ast_s.contains("Impl CtD for BoxD"),
        "d3_used unexpected AST:\n{ast_s}"
    );

    let d3_two_leaves = format!(
        r#"
        {base_preamble}
        {c1}
        {c2}
        type BoxD1 struct {{}}; type CtD1 interface {{ type Out; type CheckD }}; type RtD1 interface {{ type Out }}
        impl CtD1 for BoxD1 {{ type Out = CtTarget; type CheckD = NeedMark[Rt1Fin.Y] }}
        impl RtD1 for BoxD1 {{ type Out = RtTarget }}
        type BoxD2 struct {{}}; type CtD2 interface {{ type Out; type CheckD }}; type RtD2 interface {{ type Out }}
        impl CtD2 for BoxD2 {{ type Out = CtTarget; type CheckD = NeedMark[Rt1Fin.Y] }}
        impl RtD2 for BoxD2 {{ type Out = RtTarget }}
        fn UseD1(x BoxD1.Out) RtTarget {{ return x }}
        fn UseD2(x BoxD2.Out) RtTarget {{ return x }}
        fn UseAnd(a Rt1Fin.X, b Rt2Fin.X) int {{ if b {{ return a }} return 0 }}
        macro Keep(x Ast) Ast {{ return x }}
        fn Run() int {{ _ = UseD1(RtTarget{{}}); _ = UseD2(RtTarget{{}}); return UseAnd(Keep!(42), true) }}
        "#
    )
    .replace("__CT__", "Ast");
    let (v, ast_s) = run_jit("d3_2way_c7pure_two_ctd_leaves", &d3_two_leaves);
    assert_eq!(v, 42);
    assert!(
        ast_s.contains("Impl SubA1 for Rt1Fin")
            && ast_s.contains("Impl SubA2 for Rt2Fin")
            && !ast_s.contains("Impl CtD1 for BoxD1")
            && !ast_s.contains("Impl CtD2 for BoxD2"),
        "d3_two_leaves unexpected AST:\n{ast_s}"
    );

    // ------------------------------------------------------------------------
    // 4. ITER13-CHAL2-DEFECT-4 & Stress Suite (4A direct/spliced, 4B, S1, S2a, S3, S8)
    // ------------------------------------------------------------------------
    let make_6b_lethal_body = |use_ctone: bool,
                               sub_bad_body: Option<&str>,
                               ctw_bad: bool,
                               extra_fn: &str|
     -> String {
        let ct_root = if use_ctone {
            r#"
                type BoxOne struct {}
                type CtOne interface { type Out; type CheckOne }
                type RtOne interface { type Out }
                impl CtOne for BoxOne { type Out = CtTarget; type CheckOne = NeedMark[CtVal] }
                impl RtOne for BoxOne { type Out = RtTarget }
                type Carrier1 interface { type Val }; type Other1 struct {}
                impl Carrier1 for Other1 { type Val = BoxOne.Out }
                type Val1[T Carrier1] = T.Val
                type Super1 interface { type S }
                impl Super1 for RtFinal { type S = __CT__ }
                impl Super1 for DstOf[Val1[Other1]] { type S = int }
                "#
        } else {
            r#"
                type Box1 struct {}; type Box2 struct {}
                type Ct1 interface { type Out; type Check1 }; type Rt1 interface { type Out }
                type Ct2 interface { type Out; type Check2 }; type Rt2 interface { type Out }
                impl Ct1 for Box1 { type Out = CtTarget; type Check1 = NeedMark[Box2.Out] }
                impl Rt1 for Box1 { type Out = RtTarget }
                impl Ct2 for Box2 { type Out = CtTarget; type Check2 = NeedMark[Box1.Out] }
                impl Rt2 for Box2 { type Out = RtTarget }
                type Carrier1 interface { type Val }; type Other1 struct {}
                impl Carrier1 for Other1 { type Val = Box1.Out }
                type Val1[T Carrier1] = T.Val
                type Super1 interface { type S }
                impl Super1 for RtFinal { type S = __CT__ }
                impl Super1 for DstOf[Val1[Other1]] { type S = int }
                "#
        };
        let (ctw_sig, ctw_body) = if ctw_bad {
            (
                "; fn CtBad(*self) int",
                "; fn CtBad(*self) int { return \"oops\" }",
            )
        } else {
            ("", "")
        };
        let (sub_sig, sub_body) = match sub_bad_body {
            Some(b) => (
                "; fn Bad(*self) int",
                format!("; fn Bad(*self) int {{ {b} }}"),
            ),
            None => ("", String::new()),
        };
        format!(
            r#"
                {base_preamble}
                {ct_root}
                type BoxW struct {{}}
                type CtW interface {{ type Out; type CheckW{ctw_sig} }}
                type RtW interface {{ type Out }}
                impl CtW for BoxW {{ type Out = CtTarget; type CheckW = NeedMark[RtFinal.Y]{ctw_body} }}
                impl RtW for BoxW {{ type Out = RtTarget }}
                type CarrierW interface {{ type Val }}; type OtherW struct {{}}
                impl CarrierW for OtherW {{ type Val = BoxW.Out }}
                type ValOfW[T CarrierW] = T.Val
                type SuperW interface {{ type SW }}
                impl SuperW for RtFinal {{ type SW = __CT__ }}
                impl SuperW for DstOf[ValOfW[OtherW]] {{ type SW = int }}

                type SubA1 interface {{ Super1; SuperW; type X; type Y{sub_sig} }}
                type SubB1 interface {{ type X; type Y }}
                impl SubA1 for RtFinal {{ type X = int; type Y = CtVal{sub_body} }}
                impl SubB1 for RtFinal {{ type X = bool; type Y = int }}

                macro BadStr() Ast {{ return ast_parse_expr("\"oops\"") }}
                macro Keep(x Ast) Ast {{ return x }}
                {extra_fn}
                fn Run() int {{ return Keep!(42) }}
                "#
        )
    };

    // 4A (direct & macro-spliced `BadStr!()`) under `CtOne`: MUST preserve `SubA1.Bad`'s `E0206`!
    for &(label, body) in &[
        ("d4a_ctone_6blethal_direct", "return \"oops\""),
        ("d4a_ctone_6blethal_spliced", "return BadStr!()"),
    ] {
        let tmpl = make_6b_lethal_body(true, Some(body), false, "");
        let _ = check_codes(
            &format!("{label}_ctrl"),
            &tmpl.replace("__CT__", "int"),
            &["E0206"],
        );
        let ast_s = check_codes(
            &format!("{label}_macro"),
            &tmpl.replace("__CT__", "Ast"),
            &["E0206"],
        );
        assert!(
            ast_s.contains("Impl SubA1 for RtFinal")
                && !ast_s.contains("Impl CtOne for BoxOne")
                && !ast_s.contains("Impl CtW for BoxW"),
            "`{label}` unexpected AST:\n{ast_s}"
        );
    }

    // 4B: `Ct1<->Ct2` + clean `SubA1` + broken `CtW.CtBad` -> `Ok(42)`, `CtW` stripped!
    let d4b = make_6b_lethal_body(false, None, true, "");
    let (v, ast_s) = run_jit("d4b_ct12_ctw_ctbad", &d4b.replace("__CT__", "Ast"));
    assert_eq!(v, 42);
    assert!(
        !ast_s.contains("Impl CtW for BoxW"),
        "d4b must strip CtW:\n{ast_s}"
    );

    // Stress S1: `CtOne` + `6B-PURE` + `SubA1.Bad` + `CtW.CtBad` -> `Err(["E0206"])`, keeps `SubA1`, strips `CtOne/CtW`!
    let s1 = make_6b_lethal_body(true, Some("return \"oops\""), true, "");
    let ast_s = check_codes(
        "stress_s1_ctone_both_bad",
        &s1.replace("__CT__", "Ast"),
        &["E0206"],
    );
    assert!(
        ast_s.contains("Impl SubA1 for RtFinal")
            && !ast_s.contains("Impl CtOne for BoxOne")
            && !ast_s.contains("Impl CtW for BoxW"),
        "stress_s1 unexpected AST:\n{ast_s}"
    );

    // Stress S8: unrelated unfixable `Broken()` + `CtOne` + `6B-lethal` + `SubA1.Bad` -> BOTH `E0206`s preserved!
    let s8 = make_6b_lethal_body(
        true,
        Some("return \"oops\""),
        false,
        "fn Broken() int { return \"broken\" }",
    );
    let _ = check_codes(
        "stress_s8_ctrl",
        &s8.replace("__CT__", "int"),
        &["E0206", "E0206"],
    );
    let ast_s = check_codes(
        "stress_s8_macro",
        &s8.replace("__CT__", "Ast"),
        &["E0206", "E0206"],
    );
    assert!(
        ast_s.contains("Impl SubA1 for RtFinal")
            && !ast_s.contains("Impl CtOne for BoxOne")
            && !ast_s.contains("Impl CtW for BoxW"),
        "stress_s8 unexpected AST:\n{ast_s}"
    );

    // Stress S2a: `Ct1<->Ct2` (and `CtOne`) + `SubA1.Bad` + `CtD` + `UseD` -> `Err(["E0206"])`, keeps `SubA1`, strips `CtD`!
    for &(label, use_ctone) in &[("stress_s2a_ct12", false), ("stress_s2a_ctone", true)] {
        let ct_root = if use_ctone {
            r#"
            type BoxOne struct {}
            type CtOne interface { type Out; type CheckOne }
            type RtOne interface { type Out }
            impl CtOne for BoxOne { type Out = CtTarget; type CheckOne = NeedMark[CtVal] }
            impl RtOne for BoxOne { type Out = RtTarget }
            type Carrier1 interface { type Val }; type Other1 struct {}
            impl Carrier1 for Other1 { type Val = BoxOne.Out }
            type Val1[T Carrier1] = T.Val
            type Super1 interface { type S }
            impl Super1 for RtFinal { type S = Ast }
            impl Super1 for DstOf[Val1[Other1]] { type S = int }
            "#
        } else {
            r#"
            type Box1 struct {}; type Box2 struct {}
            type Ct1 interface { type Out; type Check1 }; type Rt1 interface { type Out }
            type Ct2 interface { type Out; type Check2 }; type Rt2 interface { type Out }
            impl Ct1 for Box1 { type Out = CtTarget; type Check1 = NeedMark[Box2.Out] }
            impl Rt1 for Box1 { type Out = RtTarget }
            impl Ct2 for Box2 { type Out = CtTarget; type Check2 = NeedMark[Box1.Out] }
            impl Rt2 for Box2 { type Out = RtTarget }
            type Carrier1 interface { type Val }; type Other1 struct {}
            impl Carrier1 for Other1 { type Val = Box1.Out }
            type Val1[T Carrier1] = T.Val
            type Super1 interface { type S }
            impl Super1 for RtFinal { type S = Ast }
            impl Super1 for DstOf[Val1[Other1]] { type S = int }
            "#
        };
        let s2a = format!(
            r#"
            {base_preamble}
            {ct_root}
            type BoxD struct {{}}
            type CtD interface {{ type Out; type CheckD }}
            type RtD interface {{ type Out }}
            impl CtD for BoxD {{ type Out = CtTarget; type CheckD = NeedMark[RtFinal.Y] }}
            impl RtD for BoxD {{ type Out = RtTarget }}
            type SubA1 interface {{ Super1; type X; type Y; fn Bad(*self) int }}
            type SubB1 interface {{ type X; type Y }}
            impl SubA1 for RtFinal {{ type X = int; type Y = CtVal; fn Bad(*self) int {{ return "oops" }} }}
            impl SubB1 for RtFinal {{ type X = bool; type Y = int }}
            fn UseD(x BoxD.Out) RtTarget {{ return x }}
            macro Keep(x Ast) Ast {{ return x }}
            fn Run() int {{ _ = UseD(RtTarget{{}}); return Keep!(42) }}
            "#
        )
        .replace("__CT__", "Ast");
        let ast_s = check_codes(label, &s2a, &["E0206"]);
        assert!(
            ast_s.contains("Impl SubA1 for RtFinal") && !ast_s.contains("Impl CtD for BoxD"),
            "`{label}` unexpected AST:\n{ast_s}"
        );
    }

    // Stress S3: 3-cycle `SubA1..3` + `CtOne1 + CtOne2 + CtW` + `SubA1.Bad` (no `Use1`) -> `Err(["E0206"])`!
    let s3 = make_two_ctone_ctw_cycle(false, true);
    let _ = check_codes("stress_s3_ctrl", &s3.replace("__CT__", "int"), &["E0206"]);
    let ast_s = check_codes("stress_s3_macro", &s3.replace("__CT__", "Ast"), &["E0206"]);
    assert!(
        ast_s.contains("Impl SubA1 for Rt1Fin")
            && ast_s.contains("Impl SubA2 for Rt2Fin")
            && ast_s.contains("Impl SubA3 for Rt3Fin")
            && !ast_s.contains("Impl CtOne1 for BoxOne1")
            && !ast_s.contains("Impl CtOne2 for BoxOne2")
            && !ast_s.contains("Impl CtW for BoxW"),
        "stress_s3 unexpected AST:\n{ast_s}"
    );
}

#[test]
fn regression_m4a_iter14_chal1_bugs_1_to_4_e2e_jit_and_diags() {
    let run_jit = |label: &str, src: &str| -> i64 {
        let mut out = mink_driver::check_source(&format!("{label}.mink"), src);
        assert!(
            !out.has_errors(),
            "`{label}` unexpected errors:\n{}",
            out.render_diagnostics_plain()
        );
        let jit = out
            .compile_jit()
            .unwrap_or_else(|| panic!("`{label}` JIT failed:\n{}", out.render_diagnostics_plain()));
        jit.call_i64("Run")
    };
    let assert_codes = |label: &str, src: &str, expected: &[&str]| {
        let out = mink_driver::check_source(&format!("{label}.mink"), src);
        for d in out.diagnostics.iter() {
            assert!(
                !d.message.contains("__mink_ast_splice_"),
                "`{label}` leaked splice placeholder: {}",
                d.message
            );
            for l in &d.labels {
                assert!(
                    !l.message.contains("__mink_ast_splice_"),
                    "`{label}` leaked splice placeholder in label: {}",
                    l.message
                );
            }
        }
        let codes: Vec<&str> = out
            .diagnostics
            .iter()
            .filter_map(|d| d.code.as_deref())
            .collect();
        assert_eq!(
            codes,
            expected,
            "`{label}` expected {expected:?}, got {codes:?}:\n{}",
            out.render_diagnostics_plain()
        );
    };
    let assert_has_code = |label: &str, src: &str, code: &str| {
        let out = mink_driver::check_source(&format!("{label}.mink"), src);
        let codes: Vec<&str> = out
            .diagnostics
            .iter()
            .filter_map(|d| d.code.as_deref())
            .collect();
        assert!(
            codes.contains(&code),
            "`{label}` expected code `{code}`, got {codes:?}:\n{}",
            out.render_diagnostics_plain()
        );
    };

    // ------------------------------------------------------------------------
    // BUG-1 + Siblings S1/S2/S3/S4/S5: Pkg type precedence over primitives & Option/Result
    // ------------------------------------------------------------------------
    assert_eq!(
        run_jit(
            "iter14_b1_type_int_alias_string_ptr_conv",
            r#"
            package main
            type int = string
            fn Run() i64 {
                s := "hello"
                p := (*int)(&s)
                if len(*p) == 5 { return 42 }
                return 0
            }
            "#,
        ),
        42
    );
    assert_has_code(
        "iter14_b1_type_int_alias_string_no_i64_confusion",
        r#"
        package main
        type int = string
        fn Run() i64 {
            s := "hello"
            p := (*int)(&s)
            return *p + 1
        }
        "#,
        "E0213",
    );
    assert_eq!(
        run_jit(
            "iter14_b1_type_int_and_rune_struct_ptr_conv",
            r#"
            package main
            type int struct { X i64 }
            type rune struct { X i64 }
            fn Run() i64 {
                v := int{X: 20}
                v2 := int(v)
                p := (*int)(&v2)
                r := rune{X: 22}
                r2 := rune(r)
                pr := (*rune)(&r2)
                return p.X + pr.X
            }
            "#,
        ),
        42
    );
    assert_eq!(
        run_jit(
            "iter14_b1_type_option_and_result_pkg_shadowing",
            r#"
            package main
            type Option struct { X int }
            type Result struct { Y int }
            fn Run() int {
                o := Option{X: 10}
                o2 := Option(o)
                po := (*Option)(&o)
                r := Result{Y: 11}
                r2 := Result(r)
                pr := (*Result)(&r)
                var x Option = o2
                var y Result = r2
                return x.X + po.X + y.Y + pr.Y
            }
            "#,
        ),
        42
    );
    assert_eq!(
        run_jit(
            "iter14_b1_type_option_newtype_and_alias_conv",
            r#"
            package main
            type Option int
            type Result = int
            fn Run() int {
                a := Option(20)
                b := Result(22)
                return int(a) + b
            }
            "#,
        ),
        42
    );
    // Sibling S3: `type int = string` in `const c = int("hi")` & `type Option int; match opt { Option.Some(_) => ... }`
    assert_eq!(
        run_jit(
            "iter14_b1_s3_const_conv_pkg_alias_int",
            r#"
            package main
            type int = string
            const s = int("hello")
            fn Run() i64 {
                if len(s) == 5 { return 42 }
                return 0
            }
            "#,
        ),
        42
    );
    assert_has_code(
        "iter14_b1_s4_const_conv_shadowed_by_fn_int",
        r#"
        package main
        fn int(x i64) i64 { return x }
        const c = int(42)
        fn Run() i64 { return c }
        "#,
        "E0291",
    );
    assert_has_code(
        "iter14_b1_s5_pattern_option_shadowed_by_pkg_type",
        r#"
        package main
        type Option struct { X int }
        fn Run() int {
            x := Some(42)
            match x {
                Option.Some(v) => { return v }
                Option.None => { return 0 }
            }
        }
        "#,
        "E0206",
    );
    assert_has_code(
        "iter14_b1_s5_pattern_result_shadowed_by_pkg_type",
        r#"
        package main
        type Result struct { X int }
        fn Run() int {
            x := Ok(42)
            if false { x = Err("bad") }
            match x {
                Result.Ok(v) => { return v }
                Result.Err(_) => { return 0 }
            }
        }
        "#,
        "E0206",
    );

    // ------------------------------------------------------------------------
    // BUG-2 + Sibling S6: Package `const` and `interface` shadowing in `extract_type_receiver`
    // ------------------------------------------------------------------------
    assert_has_code(
        "iter14_b2_const_option_generic_some",
        r#"
        package main
        const Option = 0
        fn Run() int {
            o := Option[int].Some(42)
            match o { Some(v) => { return v } None => { return 0 } }
        }
        "#,
        "E0214",
    );
    assert_has_code(
        "iter14_b2_const_option_generic_none",
        r#"
        package main
        const Option = 0
        fn Run() int {
            _ = Option[int].None
            return 0
        }
        "#,
        "E0214",
    );
    assert_has_code(
        "iter14_b2_const_int_compound_assoc",
        r#"
        package main
        type HasSub interface { type Sub }
        type SubC struct {}
        impl HasSub for SubC { type Sub = int }
        type HasItem interface { type Item }
        impl HasItem for int { type Item = SubC }
        const int = 0
        fn Run() int { return int.Item.Sub(42) }
        "#,
        "E0230",
    );
    assert_has_code(
        "iter14_b2_const_int_paren_assoc_conv",
        r#"
        package main
        type HasItem interface { type Item }
        impl HasItem for int { type Item = int }
        const int = 0
        fn Run() int { return (int.Item)(42) }
        "#,
        "E0230",
    );
    assert_has_code(
        "iter14_b2_s6_interface_option_shadow",
        r#"
        package main
        type Option interface { fn M(*self) int }
        fn Run() int { _ = Option[int].None; return 0 }
        "#,
        "E0214",
    );

    // ------------------------------------------------------------------------
    // BUG-3(a) (Authorized Option 1) + BUG-3(b) + Siblings S7/S8/S9
    // ------------------------------------------------------------------------
    // Non-constructor type param in `TypeKind::Generic` -> crisp `E0242` (not `E0202`)
    assert_codes(
        "iter14_b3a_tparam_generic_app_e0242",
        r#"
        package main
        fn F[T](x T[int]) int { _ = x; return 0 }
        fn Run() int { return 0 }
        "#,
        &["E0242"],
    );
    // Expression-position `resolve_expr_as_type_arg_inner` under `[Option]` -> `E0242`
    assert_has_code(
        "iter14_b3a_expr_type_arg_option_shadowed",
        r#"
        package main
        type HasItem interface { type Item }
        impl HasItem for Option[int] { type Item = int }
        fn F[Option]() int {
            x := 21
            return (Option[int].Item)(21) + *(*Option[int].Item)(&x)
        }
        fn Run() int { return F[string]() }
        "#,
        "E0242",
    );
    // Sibling S7: `f := Id[int]` inside `fn F[Id]()` -> `E0214` (type param shadows generic fn)
    assert_has_code(
        "iter14_b3a_s7_first_class_generic_fn_shadowed_by_tparam",
        r#"
        package main
        fn Id[T](x T) T { return x }
        fn F[Id]() int {
            f := Id[int]
            return f(42)
        }
        fn Run() int { return F[string]() }
        "#,
        "E0214",
    );
    // BUG-3(b): Runtime local / closure capture shadows pkg `const K = 3` in `eval_const_expr`
    assert_codes(
        "iter14_b3b_local_shadows_pkg_const_in_local_const",
        r#"
        package main
        const K = 3
        fn Run() int {
            K := 10
            const c = K
            return K
        }
        "#,
        &["E0291"],
    );
    assert_codes(
        "iter14_b3b_local_shadows_pkg_const_in_array_repeat",
        r#"
        package main
        const K = 3
        fn Run() int {
            K := 10
            a := [0; K]
            return len(a)
        }
        "#,
        &["E0291"],
    );
    assert_codes(
        "iter14_b3b_closure_capture_shadows_pkg_const",
        r#"
        package main
        const K = 3
        fn Run() int {
            K := 10
            f := fn() int {
                const c = K
                return K
            }
            return f()
        }
        "#,
        &["E0291"],
    );
    // Cross-package `dep := 1` shadows `import "dep"` in `const c = dep.K`, `[dep.K]int`, `[0; dep.K]`, `dep.MyInt(38)`
    {
        let dep_src = r#"
            package dep
            const K = 3
            type MyInt int
        "#;
        let main_src = r#"
            package main
            import "dep"
            fn Run() int {
                dep := 1
                const c1 = dep.K
                const c2 = dep.MyInt(38)
                var a [dep.K]int = [3]int{1, 2, 3}
                b := [0; dep.K]
                return dep + c1 + int(c2) + len(a) - len(b)
            }
        "#;
        let out =
            mink_driver::check_packages(&[("dep/dep.mink", dep_src), ("main.mink", main_src)]);
        let e0291_count = out
            .diagnostics
            .iter()
            .filter(|d| d.code.as_deref() == Some("E0291"))
            .count();
        assert!(
            e0291_count >= 4,
            "iter14_b3b_dep_shadow expected >= 4 E0291s, got {e0291_count}:\n{}",
            out.render_diagnostics_plain()
        );
    }
    // Positive controls for depth-ordered lexical shadowing (`K := 10; { const K = 4; ... }` and `{ const K = 4; { K := 10; ... } }`)
    assert_eq!(
        run_jit(
            "iter14_b3b_s8_depth_ordered_inner_const_over_outer_var_and_closure",
            r#"
            package main
            const K = 1
            fn Run() int {
                K := 10
                r := 0
                {
                    const K = 4
                    a := [0; K]
                    f := fn() int {
                        const c = K
                        return K + c
                    }
                    r = len(a) + f()
                }
                g := fn() int { return K }
                // r = 4 + (4 + 4) = 12; K = 10; g() = 10; 12 + 10 + 10 + 10 = 42
                return r + K + g() + 10
            }
            "#,
        ),
        42
    );
    // Same-block var/const collision emits `E0204`
    assert_codes(
        "iter14_b3b_s9_same_block_var_const_collision",
        r#"
        package main
        fn Run() int {
            K := 10
            const K = 4
            return K
        }
        "#,
        &["E0204"],
    );
    assert_codes(
        "iter14_b3b_s9_same_block_const_var_collision",
        r#"
        package main
        fn Run() int {
            const K = 4
            K := 10
            return K
        }
        "#,
        &["E0204"],
    );

    // ------------------------------------------------------------------------
    // BUG-4 Full-Pipeline Macro E2E (zero spurious leading E0272 on `<b1>`, zero placeholder leak)
    // ------------------------------------------------------------------------
    for &(label, post_frag, expected) in &[
        (
            "iter14_b4_e2e_box_slice_e0",
            "Box[[]\" + ast_splice(e) + \"]{V: 1}",
            &["E0272"][..],
        ),
        (
            "iter14_b4_e2e_box_multi_arg_e0",
            "Box[int, \" + ast_splice(e) + \"]{V: 1}",
            &["E0272"][..],
        ),
        (
            "iter14_b4_e2e_box_inferred_int",
            "Box[[...]int]{V: 1}",
            &["E0131"][..],
        ),
        (
            "iter14_b4_e2e_box_inferred_e0",
            "Box[[...]\" + ast_splice(e) + \"]{V: 1}",
            &["E0131", "E0272"][..],
        ),
    ] {
        let src = format!(
            r#"
            package main
            type Box[T] struct {{ V T }}
            macro Bad() Ast {{
                b := ast_parse_stmt("{{ break }}")
                e := ast_parse_expr("1 + 2")
                return ast_parse_stmt("for " + ast_splice(b) + "; false; _ = {post_frag}")
            }}
            fn Run() int {{ Bad!(); return 0 }}
            "#
        );
        assert_codes(label, &src, expected);
    }
    {
        let dep_src = r#"
            package dep
            type Box[T] struct { V T }
        "#;
        let main_src = r#"
            package main
            import "dep"
            macro Bad() Ast {
                b := ast_parse_stmt("{ break }")
                e := ast_parse_expr("1 + 2")
                return ast_parse_stmt("for " + ast_splice(b) + "; false; _ = dep.Box[" + ast_splice(e) + "]{V: 1}")
            }
            fn Run() int { Bad!(); return 0 }
        "#;
        let out =
            mink_driver::check_packages(&[("dep/dep.mink", dep_src), ("main.mink", main_src)]);
        let codes: Vec<&str> = out
            .diagnostics
            .iter()
            .filter_map(|d| d.code.as_deref())
            .collect();
        assert_eq!(
            codes,
            vec!["E0272"],
            "iter14_b4_e2e_dep_box_e0 expected [\"E0272\"], got {codes:?}:\n{}",
            out.render_diagnostics_plain()
        );
    }
}

/// Regression test for M4a Iter 15 final surgical closeout — covers ALL 6 Iter 14 findings:
/// 1. `REV2-ITER14-F1`: componentwise `ExtScore::le_all` blocks `swallowed > 0` under
///    `eval_all.new_errors > 0` across Phase 3C and Post-Polish.
/// 2. `ITER14-CHAL2-DEFECT-1`: 3-lock permanent exoneration (Lock 1 `solver.exonerated` +
///    Lock 3 runtime semantics gate) fixes 3-cand chain `CtOne -> CtW -> SubA1 -> UseSubA`,
///    chained-barrier `C1 -> C2`, `Mode 4C` under `CtOne` (`H1a`/`H1b`), and `CtOne -> CtD + UseD`
///    (`H1c`).
/// 3. `ITER14-CHAL2-DEFECT-2`: ascending Substep 2C (`r_len in 2..=10`, `MAX_RESIDUAL_PROBES = 256`)
///    and per-`sub` `compat_cs` helper expansion fixes `H6_WHAMMY`, `MEGA_C3_X4`,
///    `NIGHTMARE_CONJ_CYCLE` (4 `CtOne`s), and `ALL3_NEED_SUBA4`.
/// 4. `ITER14-CHAL2-DEFECT-3`: uniform `ExtScore::le_all` + deleted `filter_pure_ct_victims`
///    fixes `H2` (empty `base_cyc`), `H3c` (superinterface bypass), and `H4` ($P^*$ consistency).
/// 5. `ITER14-CHAL2-DEFECT-4`: Rule C2 before Rule C1b + strict `bad` set fixes `H5a`
///    (`keep_ctw = false`), `H5b`/`H5c`/`H5d` (`Err(["E0206", "E0206"])`, `keep_sub = true`,
///    `keep_ctw = false`).
/// 6. `ITER14-CHAL2-DEFECT-5`: component-local multi-bridge splitting fixes `H7a` (parallel
///    double-bridge + noise cycle) and `H7b` (parallel double-bridge + Cluster 3).
#[test]
fn regression_m4a_iter15_closeout_all_6_findings() {
    let run_jit = |label: &str, src: &str| -> (i64, String) {
        let mut out = mink_driver::check_source(&format!("{label}.mink"), src);
        assert!(
            !out.has_errors(),
            "`{label}` expected 0 errors, got:\n{}",
            out.render_diagnostics_plain()
        );
        let ast = out.format_ast();
        let jit = out
            .compile_jit()
            .unwrap_or_else(|| panic!("`{label}` JIT failed"));
        let val = jit.call_i64("Run");
        (val, ast)
    };
    let check_codes = |label: &str, src: &str, expected: &[&str]| -> String {
        let out = mink_driver::check_source(&format!("{label}.mink"), src);
        let codes: Vec<&str> = out
            .diagnostics
            .iter()
            .filter_map(|d| d.code.as_deref())
            .collect();
        assert_eq!(
            codes,
            expected,
            "`{label}` expected codes {expected:?}, got {codes:?}:\n{}",
            out.render_diagnostics_plain()
        );
        out.format_ast()
    };

    let base_preamble = r#"
        package main
        type Mark interface { type Tag }
        type NeedMark[T Mark] struct { V T }
        type CtTarget struct {}; type RtTarget struct {}; type CtVal struct {}
        impl Mark for CtTarget { type Tag = __CT__ }
        impl Mark for CtVal { type Tag = __CT__ }
        impl Mark for RtTarget { type Tag = int }
        impl Mark for int { type Tag = int }
        type CtDummy struct {}; type RtFinal struct {}
        type Bridge interface { type Dst }
        impl Bridge for CtTarget { type Dst = CtDummy }
        impl Bridge for RtTarget { type Dst = RtFinal }
        type DstOf[T Bridge] = T.Dst
    "#;

    // ------------------------------------------------------------------------
    // 1. REV2-ITER14-F1: `eval_all.new_errors > 0` + candidate with `swallowed > 0`
    //    MUST NOT swallow pre-existing runtime error `PreErr` in Phase 3C or Post-Polish!
    // ------------------------------------------------------------------------
    {
        // `PreErr` is a non-ambiguous runtime function with a genuine pre-existing `E0206`
        // (`return "bad"`). In `eval_all` (`CtOne` + `CtSwallow` stripped), `BoxSw.Out = RtTarget`
        // so `PreErr` survives (`orig_error_sigs` has `PreErr`) while `UseFix` has `new_errors = 2`
        // -> `base_ext = (2, 0, 0)`. Keeping `CtSwallow` fixes `UseFix` (`new_errors = 0`) at the
        // cost of stripping `PreErr` (`BoxSw.Out = CtTarget` -> `swallowed = 1`), giving
        // `ext = (0, 1, 0)`. Lexicographic `(0, 1, 0) <= (2, 0, 0)` would falsely exonerate
        // `CtSwallow` and swallow `PreErr` (compiling as `Ok(42)`); componentwise `ExtScore::le_all`
        // MUST reject `CtSwallow` so `PreErr` survives and emits its `E0206`!
        for &(label, use_ct12) in &[
            ("rev2_f1_ctone_no_swallow", false),
            ("rev2_f1_ct12_no_swallow", true),
        ] {
            let ct_root = if use_ct12 {
                r#"
                type BoxOne struct {}; type BoxTwo struct {}
                type CtOne interface { type Out; type CheckOne }; type RtOne interface { type Out }
                type CtTwo interface { type Out; type CheckTwo }; type RtTwo interface { type Out }
                impl CtOne for BoxOne { type Out = CtTarget; type CheckOne = NeedMark[BoxTwo.Out] }
                impl RtOne for BoxOne { type Out = RtTarget }
                impl CtTwo for BoxTwo { type Out = CtTarget; type CheckTwo = NeedMark[BoxOne.Out] }
                impl RtTwo for BoxTwo { type Out = RtTarget }
                "#
            } else {
                r#"
                type BoxOne struct {}
                type CtOne interface { type Out; type CheckOne }; type RtOne interface { type Out }
                impl CtOne for BoxOne { type Out = CtTarget; type CheckOne = NeedMark[CtVal] }
                impl RtOne for BoxOne { type Out = RtTarget }
                "#
            };
            let f1_src = format!(
                r#"
                {base_preamble}
                {ct_root}
                type BoxSw struct {{}}
                type CtSwallow interface {{ type Out; type Fix; type CheckSw }}
                type RtSwallow interface {{ type Out; type Fix }}
                impl CtSwallow for BoxSw {{ type Out = CtTarget; type Fix = int; type CheckSw = NeedMark[BoxOne.Out] }}
                impl RtSwallow for BoxSw {{ type Out = RtTarget; type Fix = bool }}

                fn PreErr(x NeedMark[BoxSw.Out]) int {{ _ = x; return "bad" }}
                fn UseFix(x BoxSw.Fix) int {{ return x }}
                macro Keep(x Ast) Ast {{ return x }}
                fn Run() int {{ return UseFix(Keep!(42)) }}
                "#
            );
            let out = mink_driver::check_source(
                &format!("{label}.mink"),
                &f1_src.replace("__CT__", "Ast"),
            );
            assert!(
                out.has_errors(),
                "`{label}` must preserve PreErr's E0206 and never swallow it"
            );
            let ast = out.format_ast();
            assert!(
                ast.contains("Func PreErr") && !ast.contains("Impl CtSwallow for BoxSw"),
                "`{label}` must keep PreErr and strip CtSwallow:\n{ast}"
            );
            let codes: Vec<&str> = out
                .diagnostics
                .iter()
                .filter_map(|d| d.code.as_deref())
                .collect();
            assert!(
                codes.contains(&"E0206") && codes.len() >= 2,
                "`{label}` must preserve PreErr's E0206 (got {codes:?}):\n{}",
                out.render_diagnostics_plain()
            );
        }
    }

    // ------------------------------------------------------------------------
    // 2. ITER14-CHAL2-DEFECT-1: 3-cand chain, chained barrier C1->C2, H1a, H1b, H1c
    // ------------------------------------------------------------------------
    {
        // 2a. Minimal 3-candidate linear chain `CtOne -> CtW -> SubA1 -> UseSubA`
        let chain3 = format!(
            r#"
            {base_preamble}
            type BoxOne struct {{}}
            type CtOne interface {{ type Out; type CheckOne }}; type RtOne interface {{ type Out }}
            impl CtOne for BoxOne {{ type Out = CtTarget; type CheckOne = NeedMark[CtVal] }}
            impl RtOne for BoxOne {{ type Out = RtTarget }}

            type BoxW struct {{}}
            type CtW interface {{ type Out; type CheckW }}; type RtW interface {{ type Out }}
            impl CtW for BoxW {{ type Out = CtTarget; type CheckW = NeedMark[BoxOne.Out] }}
            impl RtW for BoxW {{ type Out = RtTarget }}

            type CarrierW interface {{ type Val }}; type OtherW struct {{}}
            impl CarrierW for OtherW {{ type Val = BoxW.Out }}
            type ValW[T CarrierW] = T.Val
            type SuperW interface {{ type SW }}
            impl SuperW for RtFinal {{ type SW = __CT__ }}
            impl SuperW for DstOf[ValW[OtherW]] {{ type SW = int }}

            type SubA1 interface {{ SuperW; type X }}; type SubB1 interface {{ type X }}
            impl SubA1 for RtFinal {{ type X = int }}
            impl SubB1 for RtFinal {{ type X = bool }}

            fn UseSubA(x RtFinal.X) int {{ return x }}
            macro Keep(x Ast) Ast {{ return x }}
            fn Run() int {{ return UseSubA(Keep!(42)) }}
            "#
        );
        let (v_ctrl, _) = run_jit("d1_3cand_chain_ctrl", &chain3.replace("__CT__", "int"));
        assert_eq!(v_ctrl, 42);
        let (v_mac, ast_mac) = run_jit("d1_3cand_chain_macro", &chain3.replace("__CT__", "Ast"));
        assert_eq!(v_mac, 42);
        assert!(
            ast_mac.contains("Impl SubA1 for RtFinal")
                && !ast_mac.contains("Impl CtOne for BoxOne")
                && !ast_mac.contains("Impl CtW for BoxW"),
            "d1_3cand_chain_macro unexpected AST:\n{ast_mac}"
        );

        // 2b. Chained-barrier `C1 -> C2` + `BGate[C1, C2] -> CtW -> SubA1, SubA2`
        let chain_barrier = format!(
            r#"
            {base_preamble}
            type Pair[A, B] struct {{ A A; B B }}
            type Gate interface {{ type Out }}
            impl Gate for Pair[RtTarget, RtTarget] {{ type Out = int }}
            impl Gate for Pair[CtTarget, RtTarget] {{ type Out = CtVal }}
            impl Gate for Pair[RtTarget, CtTarget] {{ type Out = CtVal }}
            impl Gate for Pair[CtTarget, CtTarget] {{ type Out = CtVal }}
            type NeedGate[G Gate] = NeedMark[G.Out]

            type BoxC1 struct {{}}; type BoxC2 struct {{}}
            type C1 interface {{ type Out; type Check1 }}; type RtC1 interface {{ type Out }}
            type C2 interface {{ type Out; type Check2 }}; type RtC2 interface {{ type Out }}
            impl C1 for BoxC1 {{ type Out = CtTarget; type Check1 = NeedMark[CtVal] }}
            impl RtC1 for BoxC1 {{ type Out = RtTarget }}
            impl C2 for BoxC2 {{ type Out = CtTarget; type Check2 = NeedMark[BoxC1.Out] }}
            impl RtC2 for BoxC2 {{ type Out = RtTarget }}

            type BoxW struct {{}}
            type CtW interface {{ type Out; type CheckW }}; type RtW interface {{ type Out }}
            impl CtW for BoxW {{ type Out = CtTarget; type CheckW = NeedGate[Pair[BoxC1.Out, BoxC2.Out]] }}
            impl RtW for BoxW {{ type Out = RtTarget }}

            type CarrierW interface {{ type Val }}; type OtherW struct {{}}
            impl CarrierW for OtherW {{ type Val = BoxW.Out }}
            type ValW[T CarrierW] = T.Val
            type SuperW interface {{ type SW }}
            impl SuperW for RtFinal {{ type SW = __CT__ }}
            impl SuperW for DstOf[ValW[OtherW]] {{ type SW = int }}

            type Rt2Fin struct {{}}
            type Bridge2 interface {{ type Dst }}
            impl Bridge2 for CtTarget {{ type Dst = CtDummy }}
            impl Bridge2 for RtTarget {{ type Dst = Rt2Fin }}
            type Dst2[T Bridge2] = T.Dst
            type SuperW2 interface {{ type SW }}
            impl SuperW2 for Rt2Fin {{ type SW = __CT__ }}
            impl SuperW2 for Dst2[ValW[OtherW]] {{ type SW = int }}

            type SubA1 interface {{ SuperW; type X }}; type SubB1 interface {{ type X }}
            impl SubA1 for RtFinal {{ type X = int }}
            impl SubB1 for RtFinal {{ type X = bool }}
            type SubA2 interface {{ SuperW2; type X }}; type SubB2 interface {{ type X }}
            impl SubA2 for Rt2Fin {{ type X = int }}
            impl SubB2 for Rt2Fin {{ type X = bool }}

            fn Use1(x RtFinal.X) int {{ return x }}
            fn Use2(x Rt2Fin.X) int {{ return x }}
            macro Keep(x Ast) Ast {{ return x }}
            fn Run() int {{ return Use1(Keep!(20)) + Use2(Keep!(22)) }}
            "#
        );
        let (v_cb_ctrl, _) = run_jit(
            "d1_chained_barrier_c1_c2_ctrl",
            &chain_barrier.replace("__CT__", "int"),
        );
        assert_eq!(v_cb_ctrl, 42);
        let (v_cb, ast_cb) = run_jit(
            "d1_chained_barrier_c1_c2_macro",
            &chain_barrier.replace("__CT__", "Ast"),
        );
        assert_eq!(v_cb, 42);
        assert!(
            ast_cb.contains("Impl SubA1 for RtFinal")
                && ast_cb.contains("Impl SubA2 for Rt2Fin")
                && !ast_cb.contains("Impl CtW for BoxW"),
            "d1_chained_barrier_c1_c2 unexpected AST:\n{ast_cb}"
        );

        // 2c. H1a: `Mode 4C` under `CtOne` (`CtOne -> projected CtD` calling `ast_parse_expr("1")`)
        let h1a = format!(
            r#"
            {base_preamble}
            type BoxOne struct {{}}
            type CtOne interface {{ type Out; type CheckOne }}; type RtOne interface {{ type Out }}
            impl CtOne for BoxOne {{ type Out = CtTarget; type CheckOne = NeedMark[CtVal] }}
            impl RtOne for BoxOne {{ type Out = RtTarget }}

            type BoxD struct {{}}
            type CtD interface {{ type Out; type CheckD; fn CtOnly(*self) int }}
            type RtD interface {{ type Out }}
            impl CtD for BoxD {{
                type Out = CtTarget
                type CheckD = NeedMark[BoxOne.Out]
                fn CtOnly(*self) int {{ _ = ast_parse_expr("1"); return 1 }}
            }}
            impl RtD for BoxD {{ type Out = RtTarget }}
            type CarrierD interface {{ type Val }}; type OtherD struct {{}}
            impl CarrierD for OtherD {{ type Val = BoxD.Out }}
            macro Keep(x Ast) Ast {{ return x }}
            fn Run() int {{ return Keep!(42) }}
            "#
        );
        let (v_1a, ast_1a) = run_jit("d1_h1a_ctone_ctd_astbody", &h1a.replace("__CT__", "Ast"));
        assert_eq!(v_1a, 42);
        assert!(
            !ast_1a.contains("Impl CtD for BoxD") && !ast_1a.contains("Impl CtOne for BoxOne"),
            "d1_h1a unexpected AST:\n{ast_1a}"
        );

        // 2d. H1b: `CtOne -> SubA1` (both WITH and WITHOUT `UseSubA`) + `CtOne -> projected CtD(ast_parse_expr)`
        for &(label, with_use) in &[
            ("d1_h1b_ctone_suba1_ctd_no_use", false),
            ("d1_h1b_ctone_suba1_ctd_with_use", true),
        ] {
            let (use_fn, run_expr) = if with_use {
                (
                    "fn UseSubA(x RtFinal.X) int { return x }",
                    "UseSubA(Keep!(42))",
                )
            } else {
                ("", "Keep!(42)")
            };
            let h1b = format!(
                r#"
                {base_preamble}
                type BoxOne struct {{}}
                type CtOne interface {{ type Out; type CheckOne }}; type RtOne interface {{ type Out }}
                impl CtOne for BoxOne {{ type Out = CtTarget; type CheckOne = NeedMark[CtVal] }}
                impl RtOne for BoxOne {{ type Out = RtTarget }}

                type Carrier1 interface {{ type Val }}; type Other1 struct {{}}
                impl Carrier1 for Other1 {{ type Val = BoxOne.Out }}
                type Val1[T Carrier1] = T.Val
                type Super1 interface {{ type S }}
                impl Super1 for RtFinal {{ type S = __CT__ }}
                impl Super1 for DstOf[Val1[Other1]] {{ type S = int }}

                type SubA1 interface {{ Super1; type X }}; type SubB1 interface {{ type X }}
                impl SubA1 for RtFinal {{ type X = int }}
                impl SubB1 for RtFinal {{ type X = bool }}

                type BoxD struct {{}}
                type CtD interface {{ type Out; type CheckD; fn CtOnly(*self) int }}
                type RtD interface {{ type Out }}
                impl CtD for BoxD {{
                    type Out = CtTarget
                    type CheckD = NeedMark[BoxOne.Out]
                    fn CtOnly(*self) int {{ _ = ast_parse_expr("1"); return 1 }}
                }}
                impl RtD for BoxD {{ type Out = RtTarget }}
                type CarrierD interface {{ type Val }}; type OtherD struct {{}}
                impl CarrierD for OtherD {{ type Val = BoxD.Out }}
                {use_fn}
                macro Keep(x Ast) Ast {{ return x }}
                fn Run() int {{ return {run_expr} }}
                "#
            );
            let (v_1b, ast_1b) = run_jit(label, &h1b.replace("__CT__", "Ast"));
            assert_eq!(v_1b, 42);
            assert!(
                ast_1b.contains("Impl SubA1 for RtFinal")
                    && !ast_1b.contains("Impl CtD for BoxD")
                    && !ast_1b.contains("Impl CtOne for BoxOne"),
                "`{label}` unexpected AST:\n{ast_1b}"
            );
        }

        // 2e. H1c: `CtOne -> CtD + UseD`
        let h1c = format!(
            r#"
            {base_preamble}
            type BoxOne struct {{}}
            type CtOne interface {{ type Out; type CheckOne }}; type RtOne interface {{ type Out }}
            impl CtOne for BoxOne {{ type Out = CtTarget; type CheckOne = NeedMark[CtVal] }}
            impl RtOne for BoxOne {{ type Out = RtTarget }}

            type BoxD struct {{}}
            type CtD interface {{ type Out; type CheckD }}; type RtD interface {{ type Out }}
            impl CtD for BoxD {{ type Out = CtTarget; type CheckD = NeedMark[BoxOne.Out] }}
            impl RtD for BoxD {{ type Out = RtTarget }}
            fn UseD(x BoxD.Out) RtTarget {{ return x }}
            macro Keep(x Ast) Ast {{ return x }}
            fn Run() int {{ _ = UseD(RtTarget{{}}); return Keep!(42) }}
            "#
        );
        let (v_1c, ast_1c) = run_jit("d1_h1c_ctone_ctd_used", &h1c.replace("__CT__", "Ast"));
        assert_eq!(v_1c, 42);
        assert!(
            !ast_1c.contains("Impl CtD for BoxD") && !ast_1c.contains("Impl CtOne for BoxOne"),
            "d1_h1c unexpected AST:\n{ast_1c}"
        );
    }

    // ------------------------------------------------------------------------
    // 3. ITER14-CHAL2-DEFECT-2: H6_WHAMMY, MEGA_C3_X4, NIGHTMARE_CONJ_CYCLE, ALL3_NEED_SUBA4
    // ------------------------------------------------------------------------
    {
        let conj_preamble = format!(
            r#"
            {base_preamble}
            type Pair[A, B] struct {{ A A; B B }}
            type Gate interface {{ type Out }}
            impl Gate for Pair[int, int] {{ type Out = int }}
            impl Gate for Pair[CtVal, int] {{ type Out = CtVal }}
            impl Gate for Pair[int, CtVal] {{ type Out = CtVal }}
            impl Gate for Pair[CtVal, CtVal] {{ type Out = CtVal }}
            type NeedGate[G Gate] = NeedMark[G.Out]

            type CtDummy1 struct {{}}; type CtDummy2 struct {{}}; type CtDummy3 struct {{}}; type CtDummy4 struct {{}}
            type Rt1Fin struct {{}}; type Rt2Fin struct {{}}; type Rt3Fin struct {{}}; type Rt4Fin struct {{}}
            type Bridge1 interface {{ type Dst }}; impl Bridge1 for CtTarget {{ type Dst = CtDummy1 }}; impl Bridge1 for RtTarget {{ type Dst = Rt1Fin }}; type Dst1[T Bridge1] = T.Dst
            type Bridge2 interface {{ type Dst }}; impl Bridge2 for CtTarget {{ type Dst = CtDummy2 }}; impl Bridge2 for RtTarget {{ type Dst = Rt2Fin }}; type Dst2[T Bridge2] = T.Dst
            type Bridge3 interface {{ type Dst }}; impl Bridge3 for CtTarget {{ type Dst = CtDummy3 }}; impl Bridge3 for RtTarget {{ type Dst = Rt3Fin }}; type Dst3[T Bridge3] = T.Dst
            type Bridge4 interface {{ type Dst }}; impl Bridge4 for CtTarget {{ type Dst = CtDummy4 }}; impl Bridge4 for RtTarget {{ type Dst = Rt4Fin }}; type Dst4[T Bridge4] = T.Dst
            "#
        );

        let build_conj_case = |num_ctone: usize,
                               use_ct12: bool,
                               with_suba4: bool,
                               with_ctw4: bool,
                               all3_need_suba4: bool|
         -> String {
            let mut root = String::new();
            let mut super_list = String::new();
            if use_ct12 {
                root.push_str(
                        r#"
                        type Box1 struct {}; type Box2 struct {}
                        type Ct1 interface { type Out; type Check1 }; type Rt1 interface { type Out }
                        type Ct2 interface { type Out; type Check2 }; type Rt2 interface { type Out }
                        impl Ct1 for Box1 { type Out = CtTarget; type Check1 = NeedMark[Box2.Out] }
                        impl Rt1 for Box1 { type Out = RtTarget }
                        impl Ct2 for Box2 { type Out = CtTarget; type Check2 = NeedMark[Box1.Out] }
                        impl Rt2 for Box2 { type Out = RtTarget }
                        type Carrier1 interface { type Val }; type Other1 struct {}
                        impl Carrier1 for Other1 { type Val = Box1.Out }
                        type Val1[T Carrier1] = T.Val
                        type Super1 interface { type S }
                        impl Super1 for Rt1Fin { type S = __CT__ }; impl Super1 for Dst1[Val1[Other1]] { type S = int }
                        impl Super1 for Rt2Fin { type S = __CT__ }; impl Super1 for Dst2[Val1[Other1]] { type S = int }
                        impl Super1 for Rt3Fin { type S = __CT__ }; impl Super1 for Dst3[Val1[Other1]] { type S = int }
                        impl Super1 for Rt4Fin { type S = __CT__ }; impl Super1 for Dst4[Val1[Other1]] { type S = int }
                        "#,
                    );
                super_list.push_str("Super1;");
            } else {
                for k in 1..=num_ctone {
                    root.push_str(&format!(
                            r#"
                            type BoxOne{k} struct {{}}
                            type CtOne{k} interface {{ type Out; type CheckOne }}
                            type RtOne{k} interface {{ type Out }}
                            impl CtOne{k} for BoxOne{k} {{ type Out = CtTarget; type CheckOne = NeedMark[CtVal] }}
                            impl RtOne{k} for BoxOne{k} {{ type Out = RtTarget }}
                            type CarrierOne{k} interface {{ type Val }}; type OtherOne{k} struct {{}}
                            impl CarrierOne{k} for OtherOne{k} {{ type Val = BoxOne{k}.Out }}
                            type ValOne{k}[T CarrierOne{k}] = T.Val
                            type SuperOne{k} interface {{ type S{k} }}
                            impl SuperOne{k} for Rt1Fin {{ type S{k} = __CT__ }}; impl SuperOne{k} for Dst1[ValOne{k}[OtherOne{k}]] {{ type S{k} = int }}
                            impl SuperOne{k} for Rt2Fin {{ type S{k} = __CT__ }}; impl SuperOne{k} for Dst2[ValOne{k}[OtherOne{k}]] {{ type S{k} = int }}
                            impl SuperOne{k} for Rt3Fin {{ type S{k} = __CT__ }}; impl SuperOne{k} for Dst3[ValOne{k}[OtherOne{k}]] {{ type S{k} = int }}
                            impl SuperOne{k} for Rt4Fin {{ type S{k} = __CT__ }}; impl SuperOne{k} for Dst4[ValOne{k}[OtherOne{k}]] {{ type S{k} = int }}
                            "#
                        ));
                    super_list.push_str(&format!("SuperOne{k};"));
                }
            }
            let sub4_block = if with_suba4 {
                let ctw4_block = if with_ctw4 {
                    r#"
                        type BoxW4 struct {}
                        type CtW4 interface { type Out; type CheckW4 }; type RtW4 interface { type Out }
                        impl CtW4 for BoxW4 { type Out = CtTarget; type CheckW4 = NeedMark[Rt4Fin.Y4] }
                        impl RtW4 for BoxW4 { type Out = RtTarget }
                        type CarrierW4 interface { type Val }; type OtherW4 struct {}
                        impl CarrierW4 for OtherW4 { type Val = BoxW4.Out }
                        type ValW4[T CarrierW4] = T.Val
                        type SuperW4 interface { type SW4 }
                        impl SuperW4 for Rt4Fin { type SW4 = __CT__ }
                        impl SuperW4 for Dst4[ValW4[OtherW4]] { type SW4 = int }
                        "#
                } else {
                    ""
                };
                let sw4_emb = if with_ctw4 { "SuperW4;" } else { "" };
                format!(
                    r#"
                        {ctw4_block}
                        type SubA4 interface {{ {super_list} {sw4_emb} type Z; type Y4 }}
                        type SubB4 interface {{ type Z; type Y4 }}
                        impl SubA4 for Rt4Fin {{ type Z = int; type Y4 = CtVal }}
                        impl SubB4 for Rt4Fin {{ type Z = CtVal; type Y4 = int }}
                        "#
                )
            } else {
                String::new()
            };
            let (p4_decl1, p4_bind1) = if with_suba4 {
                ("type Peer4;", "type Peer4 = NeedMark[Rt4Fin.Z];")
            } else {
                ("", "")
            };
            let (p4_decl23, p4_bind23) = if with_suba4 && all3_need_suba4 {
                ("type Peer4;", "type Peer4 = NeedMark[Rt4Fin.Z];")
            } else {
                ("", "")
            };
            format!(
                r#"
                    {conj_preamble}
                    {root}
                    type BoxW struct {{}}
                    type CtW interface {{ type Out; type CheckW }}; type RtW interface {{ type Out }}
                    impl CtW for BoxW {{ type Out = CtTarget; type CheckW = NeedMark[Rt1Fin.Y] }}
                    impl RtW for BoxW {{ type Out = RtTarget }}
                    type CarrierW interface {{ type Val }}; type OtherW struct {{}}
                    impl CarrierW for OtherW {{ type Val = BoxW.Out }}
                    type ValW[T CarrierW] = T.Val
                    type SuperW interface {{ type SW }}
                    impl SuperW for Rt1Fin {{ type SW = __CT__ }}
                    impl SuperW for Dst1[ValW[OtherW]] {{ type SW = int }}
                    {sub4_block}
                    type SubA1 interface {{ {super_list} SuperW; type X; type Y; type Z; type Peer; {p4_decl1} }}
                    type SubB1 interface {{ type X; type Y; type Z }}
                    impl SubA1 for Rt1Fin {{ type X = int; type Y = CtVal; type Z = int; type Peer = NeedGate[Pair[Rt2Fin.Z, Rt3Fin.Z]]; {p4_bind1} }}
                    impl SubB1 for Rt1Fin {{ type X = bool; type Y = int; type Z = CtVal }}
                    type SubA2 interface {{ {super_list} type Z; type Peer; {p4_decl23} }}; type SubB2 interface {{ type Z }}
                    impl SubA2 for Rt2Fin {{ type Z = int; type Peer = NeedGate[Pair[Rt3Fin.Z, Rt1Fin.Z]]; {p4_bind23} }}
                    impl SubB2 for Rt2Fin {{ type Z = CtVal }}
                    type SubA3 interface {{ {super_list} type Z; type Peer; {p4_decl23} }}; type SubB3 interface {{ type Z }}
                    impl SubA3 for Rt3Fin {{ type Z = int; type Peer = NeedGate[Pair[Rt1Fin.Z, Rt2Fin.Z]]; {p4_bind23} }}
                    impl SubB3 for Rt3Fin {{ type Z = CtVal }}
                    fn Use1(x Rt1Fin.X) int {{ return x }}
                    macro Keep(x Ast) Ast {{ return x }}
                    fn Run() int {{ return Use1(Keep!(42)) }}
                    "#
            )
        };

        for &(label, num_ctone, use_ct12, with_suba4, with_ctw4, all3_need_suba4) in &[
            ("d2_h6_whammy", 1, false, true, false, false),
            ("d2_mega_c3_x4", 0, true, true, true, false),
            ("d2_nightmare_4ctone_conj3", 4, false, false, false, false),
            ("d2_all3_need_suba4", 1, false, true, true, true),
        ] {
            let tmpl = build_conj_case(num_ctone, use_ct12, with_suba4, with_ctw4, all3_need_suba4);
            let (vc, _) = run_jit(&format!("{label}_ctrl"), &tmpl.replace("__CT__", "int"));
            assert_eq!(vc, 42);
            let (vm, ast_m) = run_jit(&format!("{label}_macro"), &tmpl.replace("__CT__", "Ast"));
            assert_eq!(vm, 42);
            assert!(
                ast_m.contains("Impl SubA1 for Rt1Fin")
                    && ast_m.contains("Impl SubA2 for Rt2Fin")
                    && ast_m.contains("Impl SubA3 for Rt3Fin")
                    && !ast_m.contains("Impl CtW for BoxW"),
                "`{label}` unexpected AST:\n{ast_m}"
            );
            if with_suba4 {
                assert!(
                    ast_m.contains("Impl SubA4 for Rt4Fin"),
                    "`{label}` must keep SubA4:\n{ast_m}"
                );
            }
            if with_ctw4 {
                assert!(
                    !ast_m.contains("Impl CtW4 for BoxW4"),
                    "`{label}` must strip CtW4:\n{ast_m}"
                );
            }
        }
    }

    // ------------------------------------------------------------------------
    // 4. ITER14-CHAL2-DEFECT-3: H2 (empty base_cyc), H3c (superiface bypass), H4 (P* consistency)
    // ------------------------------------------------------------------------
    {
        // 4a. H2: `CtOne (Mark1)` + `6B-PURE (SubA1 <-> CtW)` + `CtD (Mark2[BoxOne.Out])` + `UseD`
        let h2 = format!(
            r#"
            {base_preamble}
            type Mark2 interface {{ type Tag2 }}
            type NeedMark2[T Mark2] struct {{ V T }}
            impl Mark2 for CtTarget {{ type Tag2 = __CT__ }}
            impl Mark2 for RtTarget {{ type Tag2 = int }}

            type BoxOne struct {{}}
            type CtOne interface {{ type Out; type CheckOne }}; type RtOne interface {{ type Out }}
            impl CtOne for BoxOne {{ type Out = CtTarget; type CheckOne = NeedMark[CtVal] }}
            impl RtOne for BoxOne {{ type Out = RtTarget }}
            type Carrier1 interface {{ type Val }}; type Other1 struct {{}}
            impl Carrier1 for Other1 {{ type Val = BoxOne.Out }}
            type Val1[T Carrier1] = T.Val
            type Super1 interface {{ type S }}
            impl Super1 for RtFinal {{ type S = __CT__ }}
            impl Super1 for DstOf[Val1[Other1]] {{ type S = int }}

            type BoxW struct {{}}
            type CtW interface {{ type Out; type CheckW }}; type RtW interface {{ type Out }}
            impl CtW for BoxW {{ type Out = CtTarget; type CheckW = NeedMark[RtFinal.Y] }}
            impl RtW for BoxW {{ type Out = RtTarget }}
            type CarrierW interface {{ type Val }}; type OtherW struct {{}}
            impl CarrierW for OtherW {{ type Val = BoxW.Out }}
            type ValW[T CarrierW] = T.Val
            type SuperW interface {{ type SW }}
            impl SuperW for RtFinal {{ type SW = __CT__ }}
            impl SuperW for DstOf[ValW[OtherW]] {{ type SW = int }}

            type SubA1 interface {{ Super1; SuperW; type X; type Y }}; type SubB1 interface {{ type X; type Y }}
            impl SubA1 for RtFinal {{ type X = int; type Y = CtVal }}
            impl SubB1 for RtFinal {{ type X = bool; type Y = int }}

            type BoxD struct {{}}
            type CtD interface {{ type Out; type CheckD }}; type RtD interface {{ type Out }}
            impl CtD for BoxD {{ type Out = CtTarget; type CheckD = NeedMark2[BoxOne.Out] }}
            impl RtD for BoxD {{ type Out = RtTarget }}
            fn UseD(x BoxD.Out) RtTarget {{ return x }}
            macro Keep(x Ast) Ast {{ return x }}
            fn Run() int {{ _ = UseD(RtTarget{{}}); return Keep!(42) }}
            "#
        );
        let (v_h2, ast_h2) = run_jit("d3_h2_empty_base_cyc_ctd", &h2.replace("__CT__", "Ast"));
        assert_eq!(v_h2, 42);
        assert!(
            !ast_h2.contains("Impl CtD for BoxD") && !ast_h2.contains("Impl CtOne for BoxOne"),
            "d3_h2 must strip CtD and CtOne:\n{ast_h2}"
        );

        // 4b. H3c: non-empty `base_cyc` superinterface bypass (`SuperW2`/`SuperD`, zero CheckW/CheckD)
        let h3c = format!(
            r#"
            {base_preamble}
            type BoxW struct {{}}; type BoxD struct {{}}
            type BridgeW interface {{ type Dst }}
            impl BridgeW for CtVal {{ type Dst = CtDummy }}
            impl BridgeW for int {{ type Dst = BoxW }}
            type DstW[T BridgeW] = T.Dst
            type BridgeD interface {{ type Dst }}
            impl BridgeD for CtVal {{ type Dst = CtDummy }}
            impl BridgeD for int {{ type Dst = BoxD }}
            type DstD[T BridgeD] = T.Dst

            type CarrierYW interface {{ type Val }}; type OtherYW struct {{}}
            impl CarrierYW for OtherYW {{ type Val = RtFinal.YW }}
            type ValYW[T CarrierYW] = T.Val
            type SuperW2 interface {{ type SW2 }}
            impl SuperW2 for BoxW {{ type SW2 = __CT__ }}
            impl SuperW2 for DstW[ValYW[OtherYW]] {{ type SW2 = int }}

            type CarrierYD interface {{ type Val }}; type OtherYD struct {{}}
            impl CarrierYD for OtherYD {{ type Val = RtFinal.YD }}
            type ValYD[T CarrierYD] = T.Val
            type SuperD interface {{ type SD }}
            impl SuperD for BoxD {{ type SD = __CT__ }}
            impl SuperD for DstD[ValYD[OtherYD]] {{ type SD = int }}

            type CtW interface {{ SuperW2; type Out }}; type RtW interface {{ type Out }}
            impl CtW for BoxW {{ type Out = CtTarget }}
            impl RtW for BoxW {{ type Out = RtTarget }}
            type CarrierW interface {{ type Val }}; type OtherW struct {{}}
            impl CarrierW for OtherW {{ type Val = BoxW.Out }}
            type ValW[T CarrierW] = T.Val
            type SuperW interface {{ type SW }}
            impl SuperW for RtFinal {{ type SW = __CT__ }}
            impl SuperW for DstOf[ValW[OtherW]] {{ type SW = int }}

            type SubA1 interface {{ SuperW; type X; type YW; type YD }}; type SubB1 interface {{ type X; type YW; type YD }}
            impl SubA1 for RtFinal {{ type X = int; type YW = CtVal; type YD = CtVal }}
            impl SubB1 for RtFinal {{ type X = bool; type YW = int; type YD = int }}

            type CtD interface {{ SuperD; type Out }}; type RtD interface {{ type Out }}
            impl CtD for BoxD {{ type Out = CtTarget }}
            impl RtD for BoxD {{ type Out = RtTarget }}

            fn UseD(x BoxD.Out) RtTarget {{ return x }}
            macro Keep(x Ast) Ast {{ return x }}
            fn Run() int {{ _ = UseD(RtTarget{{}}); return Keep!(42) }}
            "#
        );
        let (v_h3c, ast_h3c) = run_jit("d3_h3c_superiface_ctd", &h3c.replace("__CT__", "Ast"));
        assert_eq!(v_h3c, 42);
        assert!(
            !ast_h3c.contains("Impl CtD for BoxD"),
            "d3_h3c must strip CtD:\n{ast_h3c}"
        );

        // 4c. H4: asymmetric `Ct1 <-> Ct2` (`Ct1` embeds `Super2`, `Ct2` uses `type Check2`):
        //     - Without `UseSubA` (P*): deterministically selects 0-error world `Ok(42)`.
        //     - With `UseSubA` (Case C): keeps `SubA1` and reports `RtUse`'s `E0206`.
        let make_h4 = |with_usesuba: bool| -> String {
            let (extra, body) = if with_usesuba {
                (
                    "fn UseSubA(x RtFinal.X) int { return x }",
                    "UseSubA(Keep!(42))",
                )
            } else {
                ("", "Keep!(42)")
            };
            format!(
                r#"
                {base_preamble}
                type Box1 struct {{}}; type Box2 struct {{}}
                type BridgeB1 interface {{ type Dst }}
                impl BridgeB1 for CtTarget {{ type Dst = CtDummy }}
                impl BridgeB1 for RtTarget {{ type Dst = Box1 }}
                type DstB1[T BridgeB1] = T.Dst
                type Carrier2 interface {{ type Val }}; type Other2 struct {{}}
                impl Carrier2 for Other2 {{ type Val = Box2.Out }}
                type Val2[T Carrier2] = T.Val
                type Super2 interface {{ type S2 }}
                impl Super2 for Box1 {{ type S2 = __CT__ }}
                impl Super2 for DstB1[Val2[Other2]] {{ type S2 = int }}

                type Ct1 interface {{ Super2; type Out }}; type Rt1 interface {{ type Out }}
                type Ct2 interface {{ type Out; type Check2 }}; type Rt2 interface {{ type Out }}
                impl Ct1 for Box1 {{ type Out = CtTarget }}
                impl Rt1 for Box1 {{ type Out = RtTarget }}
                impl Ct2 for Box2 {{ type Out = CtTarget; type Check2 = NeedMark[Box1.Out] }}
                impl Rt2 for Box2 {{ type Out = RtTarget }}

                type Carrier1 interface {{ type Val }}; type Other1 struct {{}}
                impl Carrier1 for Other1 {{ type Val = Box1.Out }}
                type Val1[T Carrier1] = T.Val
                type Super1 interface {{ type S }}
                impl Super1 for RtFinal {{ type S = __CT__ }}
                impl Super1 for DstOf[Val1[Other1]] {{ type S = int }}

                type SubA1 interface {{ Super1; type X }}; type SubB1 interface {{ type X }}
                impl SubA1 for RtFinal {{ type X = int }}
                impl SubB1 for RtFinal {{ type X = bool }}

                fn RtUse(x RtFinal.X) bool {{ return x }}
                {extra}
                macro Keep(x Ast) Ast {{ return x }}
                fn Run() int {{ return {body} }}
                "#
            )
        };
        let (v_h4, ast_h4) = run_jit("d3_h4_asym_pstar", &make_h4(false).replace("__CT__", "Ast"));
        assert_eq!(v_h4, 42);
        assert!(
            !ast_h4.contains("Impl Ct1 for Box1") && !ast_h4.contains("Impl Ct2 for Box2"),
            "d3_h4_asym_pstar unexpected AST:\n{ast_h4}"
        );
        let ast_h4c = check_codes(
            "d3_h4_asym_casec",
            &make_h4(true).replace("__CT__", "Ast"),
            &["E0206"],
        );
        assert!(
            ast_h4c.contains("Impl SubA1 for RtFinal")
                && !ast_h4c.contains("Impl Ct1 for Box1")
                && !ast_h4c.contains("Impl Ct2 for Box2"),
            "d3_h4_asym_casec unexpected AST:\n{ast_h4c}"
        );
    }

    // ------------------------------------------------------------------------
    // 5. ITER14-CHAL2-DEFECT-4: H5a (`keep_ctw = false`), H5b, H5c, H5d
    // ------------------------------------------------------------------------
    {
        let make_h5 = |use_ctone: bool, sub_bad: bool, ctw_bad: bool| -> String {
            let ct_root = if use_ctone {
                r#"
                type BoxOne struct {}
                type CtOne interface { type Out; type CheckOne }; type RtOne interface { type Out }
                impl CtOne for BoxOne { type Out = CtTarget; type CheckOne = NeedMark[CtVal] }
                impl RtOne for BoxOne { type Out = RtTarget }
                type Carrier1 interface { type Val }; type Other1 struct {}
                impl Carrier1 for Other1 { type Val = BoxOne.Out }
                "#
            } else {
                r#"
                type Box1 struct {}; type Box2 struct {}
                type Ct1 interface { type Out; type Check1 }; type Rt1 interface { type Out }
                type Ct2 interface { type Out; type Check2 }; type Rt2 interface { type Out }
                impl Ct1 for Box1 { type Out = CtTarget; type Check1 = NeedMark[Box2.Out] }
                impl Rt1 for Box1 { type Out = RtTarget }
                impl Ct2 for Box2 { type Out = CtTarget; type Check2 = NeedMark[Box1.Out] }
                impl Rt2 for Box2 { type Out = RtTarget }
                type Carrier1 interface { type Val }; type Other1 struct {}
                impl Carrier1 for Other1 { type Val = Box1.Out }
                "#
            };
            let (sub_m_sig, sub_m_impl) = if sub_bad {
                (
                    "; fn Bad(*self) int",
                    "; fn Bad(*self) int { return \"oops\" }",
                )
            } else {
                ("", "")
            };
            let (ctw_m_sig, ctw_m_impl) = if ctw_bad {
                (
                    "; fn CtBad(*self) int",
                    "; fn CtBad(*self) int { return \"ct\" }",
                )
            } else {
                ("", "")
            };
            format!(
                r#"
                {base_preamble}
                {ct_root}
                type Val1[T Carrier1] = T.Val
                type Super1 interface {{ type S }}
                impl Super1 for RtFinal {{ type S = __CT__ }}
                impl Super1 for DstOf[Val1[Other1]] {{ type S = int }}

                type BoxW struct {{}}
                type CtW interface {{ type Out; type CheckW {ctw_m_sig} }}; type RtW interface {{ type Out }}
                impl CtW for BoxW {{ type Out = CtTarget; type CheckW = NeedMark[RtFinal.Y] {ctw_m_impl} }}
                impl RtW for BoxW {{ type Out = RtTarget }}
                type CarrierW interface {{ type Val }}; type OtherW struct {{}}
                impl CarrierW for OtherW {{ type Val = BoxW.Out }}
                type ValW[T CarrierW] = T.Val
                type SuperW interface {{ type SW }}
                impl SuperW for RtFinal {{ type SW = __CT__ }}
                impl SuperW for DstOf[ValW[OtherW]] {{ type SW = int }}

                type SubA1 interface {{ Super1; SuperW; type X; type Y {sub_m_sig} }}
                type SubB1 interface {{ type X; type Y }}
                impl SubA1 for RtFinal {{ type X = int; type Y = CtVal {sub_m_impl} }}
                impl SubB1 for RtFinal {{ type X = bool; type Y = int }}

                fn RtUse(x RtFinal.X) bool {{ return x }}
                macro Keep(x Ast) Ast {{ return x }}
                fn Run() int {{ return Keep!(42) }}
                "#
            )
        };

        // 5a. H5a: `6B-lethal + RtUse` (no `SubA1.Bad`) -> P* `Ok(42)` AND `CtW` MUST be stripped!
        let (v_5a, ast_5a) = run_jit(
            "d4_h5a_6blethal_rtuse_no_bad",
            &make_h5(false, false, false).replace("__CT__", "Ast"),
        );
        assert_eq!(v_5a, 42);
        assert!(
            !ast_5a.contains("Impl CtW for BoxW")
                && !ast_5a.contains("Impl Ct1 for Box1")
                && !ast_5a.contains("Impl Ct2 for Box2"),
            "d4_h5a must NEVER exonerate CtW:\n{ast_5a}"
        );

        // 5b/5c/5d. H5b (`Ct1<->Ct2`), H5c (`CtOne`), H5d (`Ct1<->Ct2 + CtW.CtBad`) with `SubA1.Bad` + `RtUse`:
        //     MUST preserve BOTH `SubA1.Bad` and `RtUse` (`["E0206", "E0206"]`), `keep_sub = true`, `keep_ctw = false`!
        for &(label, use_ctone, ctw_bad) in &[
            ("d4_h5b_ct12_suba1_bad_rtuse", false, false),
            ("d4_h5c_ctone_suba1_bad_rtuse", true, false),
            ("d4_h5d_ct12_both_bad_rtuse", false, true),
        ] {
            let tmpl = make_h5(use_ctone, true, ctw_bad);
            if !ctw_bad {
                let _ = check_codes(
                    &format!("{label}_ctrl"),
                    &tmpl.replace("__CT__", "int"),
                    &["E0206", "E0206"],
                );
            }
            let ast_m = check_codes(
                &format!("{label}_macro"),
                &tmpl.replace("__CT__", "Ast"),
                &["E0206", "E0206"],
            );
            assert!(
                ast_m.contains("Impl SubA1 for RtFinal") && !ast_m.contains("Impl CtW for BoxW"),
                "`{label}` must keep SubA1 and strip CtW:\n{ast_m}"
            );
        }
    }

    // ------------------------------------------------------------------------
    // 6. ITER14-CHAL2-DEFECT-5: H7a (parallel double-bridge + noise cycle)
    //    & H7b (parallel double-bridge + standalone Cluster 3)
    // ------------------------------------------------------------------------
    {
        let build_h7 = |with_noise: bool, with_cluster3: bool| -> String {
            let noise_block = if with_noise {
                r#"
                type NBox1 struct {}; type NBox2 struct {}
                type NCt1 interface { type Out; type CheckN1 }; type NRt1 interface { type Out }
                type NCt2 interface { type Out; type CheckN2 }; type NRt2 interface { type Out }
                impl NCt1 for NBox1 { type Out = CtTarget; type CheckN1 = NeedMark[NBox2.Out] }
                impl NRt1 for NBox1 { type Out = RtTarget }
                impl NCt2 for NBox2 { type Out = CtTarget; type CheckN2 = NeedMark[NBox1.Out] }
                impl NRt2 for NBox2 { type Out = RtTarget }
                "#
            } else {
                ""
            };
            let c3_block = if with_cluster3 {
                r#"
                    type Rt3Fin struct {}
                    type Bridge3 interface { type Dst }
                    impl Bridge3 for CtTarget { type Dst = CtDummy }
                    impl Bridge3 for RtTarget { type Dst = Rt3Fin }
                    type Dst3[T Bridge3] = T.Dst
                    type BoxW3 struct {}
                    type CtW3 interface { type Out; type CheckW3 }; type RtW3 interface { type Out }
                    impl CtW3 for BoxW3 { type Out = CtTarget; type CheckW3 = NeedMark[Rt3Fin.Y] }
                    impl RtW3 for BoxW3 { type Out = RtTarget }
                    type CarrierW3 interface { type Val }; type OtherW3 struct {}
                    impl CarrierW3 for OtherW3 { type Val = BoxW3.Out }
                    type ValW3[T CarrierW3] = T.Val
                    type SuperW3 interface { type SW3 }
                    impl SuperW3 for Rt3Fin { type SW3 = __CT__ }
                    impl SuperW3 for Dst3[ValW3[OtherW3]] { type SW3 = int }
                    type SubA3 interface { SuperW3; type X; type Y }; type SubB3 interface { type X; type Y }
                    impl SubA3 for Rt3Fin { type X = int; type Y = CtVal }
                    impl SubB3 for Rt3Fin { type X = bool; type Y = int }
                    "#
            } else {
                ""
            };
            let use_conj_param = if with_cluster3 {
                "G2Out[Pair[G2Out[Pair[Rt1Fin.X, Rt2Fin.X]], Rt3Fin.X]]"
            } else {
                "G2Out[Pair[Rt1Fin.X, Rt2Fin.X]]"
            };
            format!(
                r#"
                {base_preamble}
                type CtDummy1 struct {{}}; type CtDummy2 struct {{}}
                type Rt1Fin struct {{}}; type Rt2Fin struct {{}}
                type Bridge1 interface {{ type Dst }}; impl Bridge1 for CtTarget {{ type Dst = CtDummy1 }}; impl Bridge1 for RtTarget {{ type Dst = Rt1Fin }}; type Dst1[T Bridge1] = T.Dst
                type Bridge2 interface {{ type Dst }}; impl Bridge2 for CtTarget {{ type Dst = CtDummy2 }}; impl Bridge2 for RtTarget {{ type Dst = Rt2Fin }}; type Dst2[T Bridge2] = T.Dst

                // Parallel double-bridge: BOTH `Ct1<->Ct2` AND `Ct3<->Ct4` poison Cluster 1 (`SubA1`) AND Cluster 2 (`SubA2`).
                type Box1 struct {{}}; type Box2 struct {{}}
                type Ct1 interface {{ type Out; type Check1 }}; type Rt1 interface {{ type Out }}
                type Ct2 interface {{ type Out; type Check2 }}; type Rt2 interface {{ type Out }}
                impl Ct1 for Box1 {{ type Out = CtTarget; type Check1 = NeedMark[Box2.Out] }}
                impl Rt1 for Box1 {{ type Out = RtTarget }}
                impl Ct2 for Box2 {{ type Out = CtTarget; type Check2 = NeedMark[Box1.Out] }}
                impl Rt2 for Box2 {{ type Out = RtTarget }}
                type Carrier1 interface {{ type Val }}; type Other1 struct {{}}
                impl Carrier1 for Other1 {{ type Val = Box1.Out }}
                type Val1[T Carrier1] = T.Val
                type SuperB1 interface {{ type SB1 }}
                impl SuperB1 for Rt1Fin {{ type SB1 = __CT__ }}; impl SuperB1 for Dst1[Val1[Other1]] {{ type SB1 = int }}
                impl SuperB1 for Rt2Fin {{ type SB1 = __CT__ }}; impl SuperB1 for Dst2[Val1[Other1]] {{ type SB1 = int }}

                type Box3 struct {{}}; type Box4 struct {{}}
                type Ct3 interface {{ type Out; type Check3 }}; type Rt3 interface {{ type Out }}
                type Ct4 interface {{ type Out; type Check4 }}; type Rt4 interface {{ type Out }}
                impl Ct3 for Box3 {{ type Out = CtTarget; type Check3 = NeedMark[Box4.Out] }}
                impl Rt3 for Box3 {{ type Out = RtTarget }}
                impl Ct4 for Box4 {{ type Out = CtTarget; type Check4 = NeedMark[Box3.Out] }}
                impl Rt4 for Box4 {{ type Out = RtTarget }}
                type Carrier3 interface {{ type Val }}; type Other3 struct {{}}
                impl Carrier3 for Other3 {{ type Val = Box3.Out }}
                type Val3[T Carrier3] = T.Val
                type SuperB2 interface {{ type SB2 }}
                impl SuperB2 for Rt1Fin {{ type SB2 = __CT__ }}; impl SuperB2 for Dst1[Val3[Other3]] {{ type SB2 = int }}
                impl SuperB2 for Rt2Fin {{ type SB2 = __CT__ }}; impl SuperB2 for Dst2[Val3[Other3]] {{ type SB2 = int }}

                // Cluster 1: `SubA1 <-> CtW1`
                type BoxW1 struct {{}}
                type CtW1 interface {{ type Out; type CheckW1 }}; type RtW1 interface {{ type Out }}
                impl CtW1 for BoxW1 {{ type Out = CtTarget; type CheckW1 = NeedMark[Rt1Fin.Y] }}
                impl RtW1 for BoxW1 {{ type Out = RtTarget }}
                type CarrierW1 interface {{ type Val }}; type OtherW1 struct {{}}
                impl CarrierW1 for OtherW1 {{ type Val = BoxW1.Out }}
                type ValW1[T CarrierW1] = T.Val
                type SuperW1 interface {{ type SW1 }}
                impl SuperW1 for Rt1Fin {{ type SW1 = __CT__ }}; impl SuperW1 for Dst1[ValW1[OtherW1]] {{ type SW1 = int }}
                type SubA1 interface {{ SuperB1; SuperB2; SuperW1; type X; type Y }}; type SubB1 interface {{ type X; type Y }}
                impl SubA1 for Rt1Fin {{ type X = int; type Y = CtVal }}
                impl SubB1 for Rt1Fin {{ type X = bool; type Y = int }}

                // Cluster 2: `SubA2 <-> CtW2`
                type BoxW2 struct {{}}
                type CtW2 interface {{ type Out; type CheckW2 }}; type RtW2 interface {{ type Out }}
                impl CtW2 for BoxW2 {{ type Out = CtTarget; type CheckW2 = NeedMark[Rt2Fin.Y] }}
                impl RtW2 for BoxW2 {{ type Out = RtTarget }}
                type CarrierW2 interface {{ type Val }}; type OtherW2 struct {{}}
                impl CarrierW2 for OtherW2 {{ type Val = BoxW2.Out }}
                type ValW2[T CarrierW2] = T.Val
                type SuperW2 interface {{ type SW2 }}
                impl SuperW2 for Rt2Fin {{ type SW2 = __CT__ }}; impl SuperW2 for Dst2[ValW2[OtherW2]] {{ type SW2 = int }}
                type SubA2 interface {{ SuperB1; SuperB2; SuperW2; type X; type Y }}; type SubB2 interface {{ type X; type Y }}
                impl SubA2 for Rt2Fin {{ type X = int; type Y = CtVal }}
                impl SubB2 for Rt2Fin {{ type X = bool; type Y = int }}

                {noise_block}
                {c3_block}

                // True opaque conjunctive gate: EVERY proper subset evaluates to `bool`
                // (byte-identical baseline error_sigs => `alters_baseline_new_error == false`),
                // forcing Phase 3B Part 2 multi-bridge splitting!
                type Pair[A, B] struct {{ A A; B B }}
                type Gate2 interface {{ type Out }}
                impl Gate2 for Pair[int, int] {{ type Out = int }}
                impl Gate2 for Pair[bool, int] {{ type Out = bool }}
                impl Gate2 for Pair[int, bool] {{ type Out = bool }}
                impl Gate2 for Pair[bool, bool] {{ type Out = bool }}
                type G2Out[G Gate2] = G.Out
                fn UseConj(x {use_conj_param}) int {{ return x }}
                macro Keep(x Ast) Ast {{ return x }}
                fn Run() int {{ return UseConj(Keep!(42)) }}
                "#
            )
        };

        for &(label, with_noise, with_cluster3) in &[
            ("d5_h7a_par_double_bridge_plus_noise", true, false),
            ("d5_h7b_par_double_bridge_plus_cluster3", false, true),
            (
                "d5_h7c_par_double_bridge_plus_noise_and_cluster3",
                true,
                true,
            ),
        ] {
            let tmpl = build_h7(with_noise, with_cluster3);
            let (vc, _) = run_jit(&format!("{label}_ctrl"), &tmpl.replace("__CT__", "int"));
            assert_eq!(vc, 42);
            let (vm, ast_m) = run_jit(&format!("{label}_macro"), &tmpl.replace("__CT__", "Ast"));
            assert_eq!(vm, 42);
            assert!(
                ast_m.contains("Impl SubA1 for Rt1Fin")
                    && ast_m.contains("Impl SubA2 for Rt2Fin")
                    && !ast_m.contains("Impl Ct1 for Box1")
                    && !ast_m.contains("Impl Ct3 for Box3")
                    && !ast_m.contains("Impl CtW1 for BoxW1")
                    && !ast_m.contains("Impl CtW2 for BoxW2"),
                "`{label}` unexpected AST:\n{ast_m}"
            );
            if with_cluster3 {
                assert!(
                    ast_m.contains("Impl SubA3 for Rt3Fin")
                        && !ast_m.contains("Impl CtW3 for BoxW3"),
                    "`{label}` must preserve Cluster 3:\n{ast_m}"
                );
            }
        }
    }
}

/// Iter 16 E2E closeout regressions covering all 4 solver findings:
/// 1. `DEFECT-1` (`exp_1`):
///    - 1a: Single non-clique `P4` conflict component (`W1 - W2 - W3 - W4`, `nontrivial_sccs = ∅`)
///      with conjunctive `PairGate[Box1.X1, Box4.X4]` solved via Bron-Kerbosch MIS (`{W1, W4}`).
///    - 1b: Single component with 2 bridging 2-cycles (`B1<->B2`, `B3<->B4`) + 1 leaf 2-cycle
///      (`L1<->L2`) where `L1` is conjunctive-needed alongside `Target` -> exact 2-subcomponent
///      bridging rule splits bridges while NEVER stripping leaf SCC `{L1, L2}`.
///    - 1c: `clean_nw` pool prioritized before `nw` when a conflicting world causes
///      `external_reappeared > 0`.
/// 2. `DEFECT-2` (`exp_1`):
///    - 2a: Phase 2 Substep 2B `expand_core_helpers` needing 2 non-quiet helpers `{H1, H2}` that
///      conflict with `{P1, P2}` inside `safe` (solved via `conflict_free_helper_picks`).
///    - 2b: Phase 2 Substep 2C `probe_residual_all_err` needing a 2-cycle `{C1, C2}` + 2 non-quiet
///      helpers `{H1, H2}` conflicting with `{P1, P2}` inside `compat_cs`.
/// 3. `DEFECT-3` (`exp_3`):
///    - 3a: Rule C2 anti-hitchhike Layer 2 (`poisoned_int == 0`): poisoned clean `CleanA` paired
///      with unpoisoned broken CT `HitchB` (`E0206`) MUST NOT exonerate `{CleanA, HitchB}`.
///    - 3b: Rule C2 anti-hitchhike Layer 1 (`minimize_rule_c2_world`): poisoned broken `RtBroken`
///      (`E0206`) paired with unpoisoned broken CT `HitchB` (`E0206`) drops `HitchB`, preserving
///      ONLY `RtBroken`'s single `E0206` and stripping `HitchB`.
///    - 3c: Rule C2 required support preservation: poisoned broken `RtBroken` (`E0206`) genuinely
///      needing unpoisoned `RtSup` keeps `{RtBroken, RtSup}` and preserves `RtBroken`'s `E0206`.
/// 4. `DEFECT-4` (`exp_2`):
///    - 4a: `|res| = 12` (10 unconditional `CtOne`s + runtime 2-cycle) -> single-pass taint-peel.
///    - 4b: `|res| = 13` (chained `CtA -> CtB -> CtC` × 3 + 2 `CtOne`s + 2-cycle) -> multi-round peel.
///    - 4c: `|res| = 12` (8 `CtOne`s + 1 non-peelable decoy + runtime 3-cycle) -> Stage 2C-2 LOO.
///    - 4d: `|res| = 14` (12 `CtOne`s + 2-cycle connected via generic alias + superinterface chain)
///      -> soundness of R1/R2/R4/R5 taint rules.
#[test]
fn regression_m4a_iter16_defects_1_to_4_e2e_jit_and_diags() {
    let run_jit = |label: &str, src: &str| -> (i64, String) {
        let mut out = mink_driver::check_source(&format!("{label}.mink"), src);
        assert!(
            !out.has_errors(),
            "`{label}` expected 0 errors, got:\n{}",
            out.render_diagnostics_plain()
        );
        let ast = out.format_ast();
        let jit = out
            .compile_jit()
            .unwrap_or_else(|| panic!("`{label}` JIT failed"));
        let val = jit.call_i64("Run");
        (val, ast)
    };
    let check_codes = |label: &str, src: &str, expected: &[&str]| -> String {
        let out = mink_driver::check_source(&format!("{label}.mink"), src);
        let codes: Vec<&str> = out
            .diagnostics
            .iter()
            .filter_map(|d| d.code.as_deref())
            .collect();
        assert_eq!(
            codes,
            expected,
            "`{label}` expected codes {expected:?}, got {codes:?}:\n{}",
            out.render_diagnostics_plain()
        );
        out.format_ast()
    };

    let base_preamble = r#"
        package main
        type Mark interface { type Tag }
        type NeedMark[T Mark] struct { V T }
        type CtTarget struct {}; type RtTarget struct {}; type CtVal struct {}
        impl Mark for CtTarget { type Tag = __CT__ }
        impl Mark for CtVal { type Tag = __CT__ }
        impl Mark for RtTarget { type Tag = int }
        impl Mark for int { type Tag = int }
        type Pair[A, B] struct { A A; B B }
        type Gate interface { type Val }
        impl Gate for Pair[int, int] { type Val = int }
        impl Gate for Pair[bool, bool] { type Val = bool }
        impl Gate for Pair[int, bool] { type Val = bool }
        impl Gate for Pair[bool, int] { type Val = bool }
        type GateVal[T Gate] = T.Val
        type OkMark interface { type M }
        impl OkMark for Pair[int, int] { type M = RtTarget }
        impl OkMark for Pair[bool, bool] { type M = CtTarget }
        impl OkMark for Pair[int, bool] { type M = CtTarget }
        impl OkMark for Pair[bool, int] { type M = CtTarget }
        type OkOut[T OkMark] = T.M
    "#;

    // ------------------------------------------------------------------------
    // 1. DEFECT-1: Non-clique P4 MIS, Leaf-SCC + 2-bridge splitting, clean_nw
    // ------------------------------------------------------------------------
    {
        // 1a. Single non-clique P4 path `W1 - W2 - W3 - W4` (DAG heals, `nontrivial_sccs = ∅`).
        let d1a = format!(
            r#"
            {base_preamble}
            type Box0 struct {{}}; type Box1 struct {{}}; type Box2 struct {{}}
            type Box3 struct {{}}; type Box4 struct {{}}
            type Ct0 interface {{ type Out; type Chk0 }}; type Rt0 interface {{ type Out }}
            impl Ct0 for Box0 {{ type Out = CtTarget; type Chk0 = NeedMark[CtVal] }}
            impl Rt0 for Box0 {{ type Out = RtTarget }}

            type I1 interface {{ type Out; type X; type Chk1 }}; type Rt1 interface {{ type Out; type X }}
            impl I1 for Box1 {{ type Out = CtTarget; type X = int; type Chk1 = NeedMark[Box0.Out] }}
            impl Rt1 for Box1 {{ type Out = RtTarget; type X = bool }}

            type I2 interface {{ type Out; type Chk2 }}; type Rt2 interface {{ type Out }}
            impl I2 for Box2 {{ type Out = CtTarget; type Chk2 = NeedMark[Box1.Out] }}
            impl Rt2 for Box2 {{ type Out = RtTarget }}

            type I3 interface {{ type Out; type Chk3 }}; type Rt3 interface {{ type Out }}
            impl I3 for Box3 {{ type Out = CtTarget; type Chk3 = NeedMark[Box2.Out] }}
            impl Rt3 for Box3 {{ type Out = RtTarget }}

            type I4 interface {{ type X; type Chk4 }}; type Rt4 interface {{ type X }}
            impl I4 for Box4 {{ type X = int; type Chk4 = NeedMark[Box3.Out] }}
            impl Rt4 for Box4 {{ type X = bool }}

            fn Use14(x GateVal[Pair[Box1.X, Box4.X]]) int {{ return x }}
            macro Keep(x Ast) Ast {{ return x }}
            fn Run() int {{ return Use14(Keep!(42)) }}
            "#
        );
        let (vc, _) = run_jit("d1a_p4_ctrl", &d1a.replace("__CT__", "int"));
        assert_eq!(vc, 42);
        let (vm, ast_m) = run_jit("d1a_p4_macro", &d1a.replace("__CT__", "Ast"));
        assert_eq!(vm, 42);
        assert!(
            ast_m.contains("Impl I1 for Box1")
                && ast_m.contains("Impl I4 for Box4")
                && !ast_m.contains("Impl Ct0 for Box0")
                && !ast_m.contains("Impl I2 for Box2")
                && !ast_m.contains("Impl I3 for Box3"),
            "d1a_p4_macro unexpected AST:\n{ast_m}"
        );

        // 1b. Two bridging 2-cycles (`B1<->B2`, `B3<->B4`) + ONE leaf 2-cycle (`L1<->L2`) in the
        //     same connected component: `L1` and `Tgt` are conjunctive-needed via `GateVal`.
        //     `L1` poisons `L2` and `L2` poisons `L1` (leaf SCC `{L1, L2}` touching only subcomp A
        //     via `L2` poisoning `A`); `B1<->B2` and `B3<->B4` both bridge subcomp A and subcomp B
        //     (`Tgt` is in subcomp B alongside `BNoise`). Exact 2-subcomponent-bridging rule splits
        //     ONLY `{B1, B2}` and `{B3, B4}` while preserving `{L1, L2}` -> MIS picks `{L1, Tgt}`!
        let d1b = format!(
            r#"
            {base_preamble}
            type BoxL1 struct {{}}; type BoxL2 struct {{}}
            type BoxA struct {{}}; type BoxA2 struct {{}}
            type BoxB1 struct {{}}; type BoxB2 struct {{}}
            type BoxB3 struct {{}}; type BoxB4 struct {{}}
            type BoxTgt struct {{}}; type BoxTN struct {{}}

            type IL1 interface {{ type Out; type X; type Chk }}; type RL1 interface {{ type Out; type X }}
            impl IL1 for BoxL1 {{ type Out = CtTarget; type X = int; type Chk = NeedMark[BoxL2.Out] }}
            impl RL1 for BoxL1 {{ type Out = RtTarget; type X = bool }}

            type IL2 interface {{ type Out; type Chk }}; type RL2 interface {{ type Out }}
            impl IL2 for BoxL2 {{ type Out = CtTarget; type Chk = NeedMark[BoxL1.Out] }}
            impl RL2 for BoxL2 {{ type Out = RtTarget }}

            type IA interface {{ type Out; type Chk1; type Chk2; type Chk3 }}; type RA interface {{ type Out }}
            impl IA for BoxA {{
                type Out = CtTarget
                type Chk1 = NeedMark[BoxL2.Out]
                type Chk2 = NeedMark[BoxB1.Out]
                type Chk3 = NeedMark[BoxB3.Out]
            }}
            impl RA for BoxA {{ type Out = RtTarget }}
            type IA2 interface {{ type Chk }}; type RA2 interface {{ type Dummy }}
            impl IA2 for BoxA2 {{ type Chk = NeedMark[BoxA.Out] }}
            impl RA2 for BoxA2 {{ type Dummy = int }}

            type IB1 interface {{ type Out; type Chk }}; type RB1 interface {{ type Out }}
            impl IB1 for BoxB1 {{ type Out = CtTarget; type Chk = NeedMark[BoxB2.Out] }}
            impl RB1 for BoxB1 {{ type Out = RtTarget }}
            type IB2 interface {{ type Out; type Chk }}; type RB2 interface {{ type Out }}
            impl IB2 for BoxB2 {{ type Out = CtTarget; type Chk = NeedMark[BoxB1.Out] }}
            impl RB2 for BoxB2 {{ type Out = RtTarget }}

            type IB3 interface {{ type Out; type Chk }}; type RB3 interface {{ type Out }}
            impl IB3 for BoxB3 {{ type Out = CtTarget; type Chk = NeedMark[BoxB4.Out] }}
            impl RB3 for BoxB3 {{ type Out = RtTarget }}
            type IB4 interface {{ type Out; type Chk }}; type RB4 interface {{ type Out }}
            impl IB4 for BoxB4 {{ type Out = CtTarget; type Chk = NeedMark[BoxB3.Out] }}
            impl RB4 for BoxB4 {{ type Out = RtTarget }}

            type ITN interface {{ type Out; type Chk1; type Chk2 }}; type RTN interface {{ type Out }}
            impl ITN for BoxTN {{
                type Out = CtTarget
                type Chk1 = NeedMark[BoxB2.Out]
                type Chk2 = NeedMark[BoxB4.Out]
            }}
            impl RTN for BoxTN {{ type Out = RtTarget }}

            type ITgt interface {{ type X; type Chk }}; type RTgt interface {{ type X }}
            impl ITgt for BoxTgt {{ type X = int; type Chk = NeedMark[BoxTN.Out] }}
            impl RTgt for BoxTgt {{ type X = bool }}

            fn UseLeafAndTgt(x GateVal[Pair[BoxL1.X, BoxTgt.X]]) int {{ return x }}
            macro Keep(x Ast) Ast {{ return x }}
            fn Run() int {{ return UseLeafAndTgt(Keep!(42)) }}
            "#
        );
        let (vc, _) = run_jit("d1b_leaf_scc_ctrl", &d1b.replace("__CT__", "int"));
        assert_eq!(vc, 42);
        let (vm, ast_m) = run_jit("d1b_leaf_scc_macro", &d1b.replace("__CT__", "Ast"));
        assert_eq!(vm, 42);
        assert!(
            ast_m.contains("Impl IL1 for BoxL1")
                && ast_m.contains("Impl ITgt for BoxTgt")
                && !ast_m.contains("Impl IL2 for BoxL2")
                && !ast_m.contains("Impl IB1 for BoxB1")
                && !ast_m.contains("Impl IB2 for BoxB2")
                && !ast_m.contains("Impl IB3 for BoxB3")
                && !ast_m.contains("Impl IB4 for BoxB4"),
            "d1b_leaf_scc_macro unexpected AST:\n{ast_m}"
        );

        // 1c. `clean_nw` pool prioritizes worlds with `ext.le_all(base_ext)` over worlds that
        //     have `external_reappeared > 0` while conflicting with `{W1, W4}`.
        let d1c = format!(
            r#"
            {base_preamble}
            type Box0 struct {{}}; type Box1 struct {{}}; type Box2 struct {{}}
            type Box3 struct {{}}; type Box4 struct {{}}; type BoxExt struct {{}}

            type Ct0 interface {{ type Out; type Chk0 }}; type Rt0 interface {{ type Out }}
            impl Ct0 for Box0 {{ type Out = CtTarget; type Chk0 = NeedMark[CtVal] }}
            impl Rt0 for Box0 {{ type Out = RtTarget }}

            type IExt interface {{ type Out; type Chk }}; type RExt interface {{ type Out }}
            impl IExt for BoxExt {{ type Out = RtTarget; type Chk = NeedMark[Box1.Out] }}
            impl RExt for BoxExt {{ type Out = CtTarget }}
            fn ExtReappear(x NeedMark[BoxExt.Out]) int {{ _ = x; return "ext_err" }}

            type I1 interface {{ type Out; type X; type Chk1 }}; type Rt1 interface {{ type Out; type X }}
            impl I1 for Box1 {{ type Out = CtTarget; type X = int; type Chk1 = NeedMark[Box0.Out] }}
            impl Rt1 for Box1 {{ type Out = RtTarget; type X = bool }}

            type I2 interface {{ type Out; type Chk2 }}; type Rt2 interface {{ type Out }}
            impl I2 for Box2 {{ type Out = CtTarget; type Chk2 = NeedMark[Box1.Out] }}
            impl Rt2 for Box2 {{ type Out = RtTarget }}

            type I3 interface {{ type Out; type Chk3 }}; type Rt3 interface {{ type Out }}
            impl I3 for Box3 {{ type Out = CtTarget; type Chk3 = NeedMark[Box2.Out] }}
            impl Rt3 for Box3 {{ type Out = RtTarget }}

            type I4 interface {{ type X; type Chk4 }}; type Rt4 interface {{ type X }}
            impl I4 for Box4 {{ type X = int; type Chk4 = NeedMark[Box3.Out] }}
            impl Rt4 for Box4 {{ type X = bool }}

            fn Use14(x GateVal[Pair[Box1.X, Box4.X]]) int {{ return x }}
            macro Keep(x Ast) Ast {{ return x }}
            fn Run() int {{ return Use14(Keep!(42)) }}
            "#
        );
        let (vm, ast_m) = run_jit("d1c_clean_nw_macro", &d1c.replace("__CT__", "Ast"));
        assert_eq!(vm, 42);
        assert!(
            ast_m.contains("Impl I1 for Box1")
                && ast_m.contains("Impl I4 for Box4")
                && !ast_m.contains("Func ExtReappear")
                && !ast_m.contains("Impl IExt for BoxExt"),
            "d1c_clean_nw_macro unexpected AST:\n{ast_m}"
        );
    }

    // ------------------------------------------------------------------------
    // 2. DEFECT-2: Conflict-free helper picks in Phase 2 Substep 2B & Substep 2C
    // ------------------------------------------------------------------------
    {
        // 2a. Substep 2B: `NeedV` requires BOTH non-quiet helpers `{H1, H2}` via `OkOut`,
        //     while `H1` conflicts with `P1` (and poisons `D1`) and `H2` conflicts with `P2`
        //     (and poisons `D2`). All 6 helpers `{H1, H2, P1, P2, D1, D2}` survive LOO!
        //     Neither `H1` nor `H2` is quiet, neither is a 1-step helper of `NeedV`, and `k_all`
        //     kills `H1`/`H2` via `P1`/`P2` -> ONLY `conflict_free_helper_picks` discovers `NeedV`!
        let d2a = format!(
            r#"
            {base_preamble}
            type BoxH1 struct {{}}; type BoxH2 struct {{}}
            type BoxP1 struct {{}}; type BoxP2 struct {{}}
            type BoxD1 struct {{}}; type BoxD2 struct {{}}
            type BoxV struct {{}}

            type IH1 interface {{ type Out; type X; type Chk }}; type RH1 interface {{ type Out; type X }}
            impl IH1 for BoxH1 {{ type Out = CtTarget; type X = int; type Chk = NeedMark[BoxP1.Out] }}
            impl RH1 for BoxH1 {{ type Out = RtTarget; type X = bool }}

            type IP1 interface {{ type Out; type Chk }}; type RP1 interface {{ type Out }}
            impl IP1 for BoxP1 {{ type Out = CtTarget; type Chk = NeedMark[BoxH1.Out] }}
            impl RP1 for BoxP1 {{ type Out = RtTarget }}

            type ID1 interface {{ type Chk }}; type RD1 interface {{ type Dummy }}
            impl ID1 for BoxD1 {{ type Chk = NeedMark[BoxH1.Out] }}
            impl RD1 for BoxD1 {{ type Dummy = int }}

            type IH2 interface {{ type Out; type X; type Chk }}; type RH2 interface {{ type Out; type X }}
            impl IH2 for BoxH2 {{ type Out = CtTarget; type X = int; type Chk = NeedMark[BoxP2.Out] }}
            impl RH2 for BoxH2 {{ type Out = RtTarget; type X = bool }}

            type IP2 interface {{ type Out; type Chk }}; type RP2 interface {{ type Out }}
            impl IP2 for BoxP2 {{ type Out = CtTarget; type Chk = NeedMark[BoxH2.Out] }}
            impl RP2 for BoxP2 {{ type Out = RtTarget }}

            type ID2 interface {{ type Chk }}; type RD2 interface {{ type Dummy }}
            impl ID2 for BoxD2 {{ type Chk = NeedMark[BoxH2.Out] }}
            impl RD2 for BoxD2 {{ type Dummy = int }}

            type IV interface {{ type X; type Chk }}; type RV interface {{ type X }}
            impl IV for BoxV {{ type X = int; type Chk = NeedMark[OkOut[Pair[BoxH1.X, BoxH2.X]]] }}
            impl RV for BoxV {{ type X = bool }}

            fn UseV(x BoxV.X) int {{ return x }}
            macro Keep(x Ast) Ast {{ return x }}
            fn Run() int {{ return UseV(Keep!(42)) }}
            "#
        );
        let (vc, _) = run_jit("d2a_2b_helpers_ctrl", &d2a.replace("__CT__", "int"));
        assert_eq!(vc, 42);
        let (vm, ast_m) = run_jit("d2a_2b_helpers_macro", &d2a.replace("__CT__", "Ast"));
        assert_eq!(vm, 42);
        assert!(
            ast_m.contains("Impl IV for BoxV")
                && ast_m.contains("Impl IH1 for BoxH1")
                && ast_m.contains("Impl IH2 for BoxH2")
                && !ast_m.contains("Impl IP1 for BoxP1")
                && !ast_m.contains("Impl IP2 for BoxP2"),
            "d2a_2b_helpers_macro unexpected AST:\n{ast_m}"
        );

        // 2b. Substep 2C `probe_residual_all_err`: mutual 2-cycle `{C1, C2}` in `res` where
        //     `C1` requires `C2` AND `{H1, H2}` (via `OkOut`), and `C2` requires `C1` AND `{H1, H2}`,
        //     with non-quiet `{H1, H2}` conflicting with `{P1, P2}` in `compat_cs`.
        let d2b = format!(
            r#"
            {base_preamble}
            type BoxH1 struct {{}}; type BoxH2 struct {{}}
            type BoxP1 struct {{}}; type BoxP2 struct {{}}
            type BoxD1 struct {{}}; type BoxD2 struct {{}}
            type BoxC1 struct {{}}; type BoxC2 struct {{}}

            type IH1 interface {{ type Out; type X; type Chk }}; type RH1 interface {{ type Out; type X }}
            impl IH1 for BoxH1 {{ type Out = CtTarget; type X = int; type Chk = NeedMark[BoxP1.Out] }}
            impl RH1 for BoxH1 {{ type Out = RtTarget; type X = bool }}
            type IP1 interface {{ type Out; type Chk }}; type RP1 interface {{ type Out }}
            impl IP1 for BoxP1 {{ type Out = CtTarget; type Chk = NeedMark[BoxH1.Out] }}
            impl RP1 for BoxP1 {{ type Out = RtTarget }}
            type ID1 interface {{ type Chk }}; type RD1 interface {{ type Dummy }}
            impl ID1 for BoxD1 {{ type Chk = NeedMark[BoxH1.Out] }}
            impl RD1 for BoxD1 {{ type Dummy = int }}

            type IH2 interface {{ type Out; type X; type Chk }}; type RH2 interface {{ type Out; type X }}
            impl IH2 for BoxH2 {{ type Out = CtTarget; type X = int; type Chk = NeedMark[BoxP2.Out] }}
            impl RH2 for BoxH2 {{ type Out = RtTarget; type X = bool }}
            type IP2 interface {{ type Out; type Chk }}; type RP2 interface {{ type Out }}
            impl IP2 for BoxP2 {{ type Out = CtTarget; type Chk = NeedMark[BoxH2.Out] }}
            impl RP2 for BoxP2 {{ type Out = RtTarget }}
            type ID2 interface {{ type Chk }}; type RD2 interface {{ type Dummy }}
            impl ID2 for BoxD2 {{ type Chk = NeedMark[BoxH2.Out] }}
            impl RD2 for BoxD2 {{ type Dummy = int }}

            type IC1 interface {{ type Out; type X; type Chk1; type Chk2 }}
            type RC1 interface {{ type Out; type X }}
            impl IC1 for BoxC1 {{
                type Out = RtTarget
                type X = int
                type Chk1 = NeedMark[BoxC2.Out]
                type Chk2 = NeedMark[OkOut[Pair[BoxH1.X, BoxH2.X]]]
            }}
            impl RC1 for BoxC1 {{ type Out = CtTarget; type X = bool }}

            type IC2 interface {{ type Out; type Chk1; type Chk2 }}
            type RC2 interface {{ type Out }}
            impl IC2 for BoxC2 {{
                type Out = RtTarget
                type Chk1 = NeedMark[BoxC1.Out]
                type Chk2 = NeedMark[OkOut[Pair[BoxH1.X, BoxH2.X]]]
            }}
            impl RC2 for BoxC2 {{ type Out = CtTarget }}

            fn UseC1(x BoxC1.X) int {{ return x }}
            macro Keep(x Ast) Ast {{ return x }}
            fn Run() int {{ return UseC1(Keep!(42)) }}
            "#
        );
        let (vc, _) = run_jit("d2b_2c_cycle_helpers_ctrl", &d2b.replace("__CT__", "int"));
        assert_eq!(vc, 42);
        let (vm, ast_m) = run_jit("d2b_2c_cycle_helpers_macro", &d2b.replace("__CT__", "Ast"));
        assert_eq!(vm, 42);
        assert!(
            ast_m.contains("Impl IC1 for BoxC1")
                && ast_m.contains("Impl IC2 for BoxC2")
                && ast_m.contains("Impl IH1 for BoxH1")
                && ast_m.contains("Impl IH2 for BoxH2")
                && !ast_m.contains("Impl IP1 for BoxP1")
                && !ast_m.contains("Impl IP2 for BoxP2"),
            "d2b_2c_cycle_helpers_macro unexpected AST:\n{ast_m}"
        );
    }

    // ------------------------------------------------------------------------
    // 3. DEFECT-3: Rule C2 2-layer anti-hitchhike & minimized exoneration
    // ------------------------------------------------------------------------
    {
        // 3a. Layer 2 (`poisoned_int == 0`): `Ct0` (`base_ct_p = {Ct0}`) poisons clean `CleanA`
        //     and `RtOk`; after `Ct0` is stripped, `{RtOk, HitchB}` form an `s3` cycle so Rule C1a
        //     (`s_mc = {Ct0, RtOk, HitchB}`) has `k_surv = ∅` and falls straight into Rule C2!
        //     `CleanA` requires unpoisoned CT `HitchB` (`E0206`). World `[CleanA, HitchB]` has
        //     `internal_reappeared = 1` and `CleanA ∈ pt`, but `poisoned_int == 0` -> Rule C2
        //     MUST REJECT `[CleanA, HitchB]`, stripping `HitchB` so `Run()` succeeds with `42`!
        let d3a = format!(
            r#"
            {base_preamble}
            type Box0 struct {{}}; type BoxOk struct {{}}
            type BoxClean struct {{}}; type BoxHitch struct {{}}

            type Ct0 interface {{ type Out; type Chk }}; type Rt0 interface {{ type Out }}
            impl Ct0 for Box0 {{ type Out = CtTarget; type Chk = NeedMark[CtVal] }}
            impl Rt0 for Box0 {{ type Out = RtTarget }}

            type RtOk interface {{ type Out; type Chk1; type Chk2 }}; type RtOkFb interface {{ type Out }}
            impl RtOk for BoxOk {{
                type Out = CtTarget
                type Chk1 = NeedMark[Box0.Out]
                type Chk2 = NeedMark[BoxHitch.Out]
            }}
            impl RtOkFb for BoxOk {{ type Out = RtTarget }}

            type HitchB interface {{ type Out; type Sup; type Chk; fn HitchBad(self) int }}
            type RtHitch interface {{ type Out; type Sup }}
            impl HitchB for BoxHitch {{
                type Out = CtTarget
                type Sup = RtTarget
                type Chk = NeedMark[BoxOk.Out]
                fn HitchBad(self) int {{ return "ct_hitch_err" }}
            }}
            impl RtHitch for BoxHitch {{ type Out = RtTarget; type Sup = CtTarget }}

            type CleanA interface {{ type X; type Chk1; type Chk2 }}; type RtClean interface {{ type X }}
            impl CleanA for BoxClean {{
                type X = int
                type Chk1 = NeedMark[Box0.Out]
                type Chk2 = NeedMark[BoxHitch.Sup]
            }}
            impl RtClean for BoxClean {{ type X = bool }}
            fn UseClean(x BoxClean.X) int {{ _ = x; return 0 }}

            macro Keep(x Ast) Ast {{ return x }}
            fn Run() int {{ return Keep!(42) }}
            "#
        );
        let (vm, ast_m) = run_jit(
            "d3a_c2_poisoned_clean_hitch_macro",
            &d3a.replace("__CT__", "Ast"),
        );
        assert_eq!(vm, 42);
        assert!(
            !ast_m.contains("Impl HitchB for BoxHitch") && !ast_m.contains("Impl Ct0 for Box0"),
            "d3a must strip unpoisoned HitchB and never leak its CT error:\n{ast_m}"
        );

        // 3b. Layer 1 (`minimize_rule_c2_world`): `Ct0` (`base_ct_p = {Ct0}`) poisons broken
        //     `RtBroken` (`E0206`), `RtOk` (clean, poisons `HitchB`), and `Blk` (breaks `GuardBlk`
        //     so Rule C1a cannot short-circuit!). `RtBroken` requires BOTH `RtSup1` and `RtSup2`
        //     (via `OkOut[Pair[BoxSup1.X, BoxSup2.X]]`, so neither is a 1-step helper in Substep 2A!).
        //     In Substep 2B, `quiet_iso = {RtSup1, RtSup2, HitchB}` (all quiet `can_survive`), so
        //     Substep 2B discovers `[RtBroken, RtSup1, RtSup2, HitchB]` (int=2) as the SOLE world
        //     containing `RtBroken`! Rule C2 Layer 1 (`minimize_rule_c2_world`) tries dropping
        //     `RtSup1` (fails), `RtSup2` (fails), and `HitchB` (SUCCEEDS -> drops `HitchB`!),
        //     exonerating ONLY `[RtBroken, RtSup1, RtSup2]` and stripping `HitchB` (`["E0206"]`)!
        let d3b = format!(
            r#"
            {base_preamble}
            type Box0 struct {{}}; type BoxOk struct {{}}
            type BoxSup1 struct {{}}; type BoxSup2 struct {{}}
            type BoxRt struct {{}}; type BoxHitch struct {{}}; type BoxBlk struct {{}}

            type Ct0 interface {{ type Out; type Chk }}; type Rt0 interface {{ type Out }}
            impl Ct0 for Box0 {{ type Out = CtTarget; type Chk = NeedMark[CtVal] }}
            impl Rt0 for Box0 {{ type Out = RtTarget }}

            type Blk interface {{ type Out; type G; type Chk }}; type BlkFb interface {{ type Out; type G }}
            impl Blk for BoxBlk {{ type Out = CtTarget; type G = bool; type Chk = NeedMark[Box0.Out] }}
            impl BlkFb for BoxBlk {{ type Out = RtTarget; type G = int }}
            fn GuardBlk(x BoxBlk.G) int {{ return x }}

            type RtOk interface {{ type Out; type Chk }}; type RtOkFb interface {{ type Out }}
            impl RtOk for BoxOk {{ type Out = CtTarget; type Chk = NeedMark[Box0.Out] }}
            impl RtOkFb for BoxOk {{ type Out = RtTarget }}

            type RtSup1 interface {{ type X; type Chk }}; type RtSup1Fb interface {{ type X }}
            impl RtSup1 for BoxSup1 {{ type X = int; type Chk = NeedMark[BoxBlk.Out] }}
            impl RtSup1Fb for BoxSup1 {{ type X = bool }}

            type RtSup2 interface {{ type X; type Chk }}; type RtSup2Fb interface {{ type X }}
            impl RtSup2 for BoxSup2 {{ type X = int; type Chk = NeedMark[BoxBlk.Out] }}
            impl RtSup2Fb for BoxSup2 {{ type X = bool }}

            type RtBroken interface {{ type X; type Chk1; type Chk2; fn RtBad(self) int }}
            type RtFallback interface {{ type X }}
            impl RtBroken for BoxRt {{
                type X = int
                type Chk1 = NeedMark[Box0.Out]
                type Chk2 = NeedMark[OkOut[Pair[BoxSup1.X, BoxSup2.X]]]
                fn RtBad(self) int {{ return "rt_err" }}
            }}
            impl RtFallback for BoxRt {{ type X = bool }}
            fn UseRtB(x BoxRt.X) int {{ _ = x; return 0 }}

            type HitchB interface {{ type Y; type Chk; fn HitchBad(self) int }}
            type RtHitch interface {{ type Y }}
            impl HitchB for BoxHitch {{
                type Y = int
                type Chk = NeedMark[BoxOk.Out]
                fn HitchBad(self) int {{ return "ct_hitch_err" }}
            }}
            impl RtHitch for BoxHitch {{ type Y = bool }}
            fn UseHitchB(x BoxHitch.Y) int {{ _ = x; return 0 }}

            macro Keep(x Ast) Ast {{ return x }}
            fn Run() int {{ return GuardBlk(Keep!(42)) }}
            "#
        );
        let ast_3b = check_codes(
            "d3b_c2_minimize_hitch_macro",
            &d3b.replace("__CT__", "Ast"),
            &["E0206"],
        );
        assert!(
            ast_3b.contains("Impl RtBroken for BoxRt")
                && ast_3b.contains("Impl RtSup1 for BoxSup1")
                && ast_3b.contains("Impl RtSup2 for BoxSup2")
                && !ast_3b.contains("Impl HitchB for BoxHitch")
                && !ast_3b.contains("Impl Ct0 for Box0"),
            "d3b must keep RtBroken + RtSup1 + RtSup2 and strip unpoisoned HitchB:\n{ast_3b}"
        );

        // 3c. Required unpoisoned support preservation: `Ct0` (`base_ct_p = {Ct0}`) poisons broken
        //     `RtBroken` (`E0206`), which genuinely REQUIRES unpoisoned clean `RtSup` (`RtSup` is
        //     in an `s3` cycle `{RtSup, CtH}` after `Ct0` is stripped, so Rule C1a has `k_surv = ∅`
        //     and falls straight into Rule C2!). `minimize_rule_c2_world` tries dropping `RtSup`,
        //     sees `RtBroken` dies, retains `[RtBroken, RtSup]` with `poisoned_int == 1`, and
        //     preserves `RtBroken`'s `E0206`!
        let d3c = format!(
            r#"
            {base_preamble}
            type Box0 struct {{}}; type BoxH struct {{}}
            type BoxSup struct {{}}; type BoxRt struct {{}}

            type Ct0 interface {{ type Out; type Chk }}; type Rt0 interface {{ type Out }}
            impl Ct0 for Box0 {{ type Out = CtTarget; type Chk = NeedMark[CtVal] }}
            impl Rt0 for Box0 {{ type Out = RtTarget }}

            type CtH interface {{ type Out; type Chk1; type Chk2 }}; type RtH interface {{ type Out }}
            impl CtH for BoxH {{
                type Out = CtTarget
                type Chk1 = NeedMark[Box0.Out]
                type Chk2 = NeedMark[BoxSup.Kill]
            }}
            impl RtH for BoxH {{ type Out = RtTarget }}

            type RtSup interface {{ type Out; type Kill; type Chk }}; type RtSupFb interface {{ type Out; type Kill }}
            impl RtSup for BoxSup {{ type Out = RtTarget; type Kill = CtTarget; type Chk = NeedMark[BoxH.Out] }}
            impl RtSupFb for BoxSup {{ type Out = CtTarget; type Kill = RtTarget }}

            type RtBroken interface {{ type X; type Chk1; type Chk2; fn RtBad(self) int }}
            type RtFallback interface {{ type X }}
            impl RtBroken for BoxRt {{
                type X = int
                type Chk1 = NeedMark[Box0.Out]
                type Chk2 = NeedMark[BoxSup.Out]
                fn RtBad(self) int {{ return "rt_err" }}
            }}
            impl RtFallback for BoxRt {{ type X = bool }}
            fn UseRt(x BoxRt.X) int {{ _ = x; return 0 }}

            macro Keep(x Ast) Ast {{ return x }}
            fn Run() int {{ return Keep!(42) }}
            "#
        );
        let ast_3c = check_codes(
            "d3c_c2_required_support_macro",
            &d3c.replace("__CT__", "Ast"),
            &["E0206"],
        );
        assert!(
            ast_3c.contains("Impl RtBroken for BoxRt")
                && ast_3c.contains("Impl RtSup for BoxSup")
                && !ast_3c.contains("Impl Ct0 for Box0")
                && !ast_3c.contains("Impl CtH for BoxH"),
            "d3c must keep RtBroken + required RtSup and preserve E0206:\n{ast_3c}"
        );
    }

    // ------------------------------------------------------------------------
    // 4. DEFECT-4: Static forward taint-peeling in Substep 2C (`|res| >= 12`)
    // ------------------------------------------------------------------------
    {
        let gen_ct_ones = |count: usize| -> String {
            (0..count)
                .map(|i| {
                    format!(
                        r#"
                        type BoxU{i} struct {{}}
                        type CtU{i} interface {{ type Out; type Chk }}; type RtU{i} interface {{ type Out }}
                        impl CtU{i} for BoxU{i} {{ type Out = CtTarget; type Chk = NeedMark[CtVal] }}
                        impl RtU{i} for BoxU{i} {{ type Out = RtTarget }}
                        "#
                    )
                })
                .collect()
        };

        // 4a. `|res| = 12`: 10 unconditional `CtOne`s + 1 runtime-needed mutual 2-cycle `{CycA, CycB}`.
        let ct10 = gen_ct_ones(10);
        let d4a = format!(
            r#"
            {base_preamble}
            {ct10}
            type BoxCA struct {{}}; type BoxCB struct {{}}
            type CycA interface {{ type Out; type X; type Chk; type Chk0 }}; type RtCA interface {{ type Out; type X }}
            impl CycA for BoxCA {{ type Out = RtTarget; type X = int; type Chk = NeedMark[BoxCB.Out]; type Chk0 = NeedMark[BoxU0.Out] }}
            impl RtCA for BoxCA {{ type Out = CtTarget; type X = bool }}
            type CycB interface {{ type Out; type Chk }}; type RtCB interface {{ type Out }}
            impl CycB for BoxCB {{ type Out = RtTarget; type Chk = NeedMark[BoxCA.Out] }}
            impl RtCB for BoxCB {{ type Out = CtTarget }}

            fn UseCyc(x BoxCA.X) int {{ return x }}
            macro Keep(x Ast) Ast {{ return x }}
            fn Run() int {{ return UseCyc(Keep!(42)) }}
            "#
        );
        let (vc, _) = run_jit("d4a_res12_ctrl", &d4a.replace("__CT__", "int"));
        assert_eq!(vc, 42);
        let (vm, ast_m) = run_jit("d4a_res12_macro", &d4a.replace("__CT__", "Ast"));
        assert_eq!(vm, 42);
        assert!(
            ast_m.contains("Impl CycA for BoxCA")
                && ast_m.contains("Impl CycB for BoxCB")
                && !ast_m.contains("Impl CtU0 for BoxU0")
                && !ast_m.contains("Impl CtU9 for BoxU9"),
            "d4a_res12_macro unexpected AST:\n{ast_m}"
        );

        // 4b. `|res| = 13`: 3 chains of depth 3 (`CtC_k_0 -> CtC_k_1 -> CtC_k_2`, 9 decls) +
        //     2 standalone `CtOne`s (= 11 unconditional failers requiring 3 peeling rounds!) +
        //     runtime 2-cycle `{CycA, CycB}`.
        let chains: String = (0..3)
            .map(|k| {
                format!(
                    r#"
                    type BoxCh{k}A struct {{}}; type BoxCh{k}B struct {{}}; type BoxCh{k}C struct {{}}
                    type CtCh{k}A interface {{ type Out; type Chk }}; type RtCh{k}A interface {{ type Out }}
                    impl CtCh{k}A for BoxCh{k}A {{ type Out = RtTarget; type Chk = NeedMark[CtVal] }}
                    impl RtCh{k}A for BoxCh{k}A {{ type Out = CtTarget }}
                    type CtCh{k}B interface {{ type Out; type Chk }}; type RtCh{k}B interface {{ type Out }}
                    impl CtCh{k}B for BoxCh{k}B {{ type Out = RtTarget; type Chk = NeedMark[BoxCh{k}A.Out] }}
                    impl RtCh{k}B for BoxCh{k}B {{ type Out = CtTarget }}
                    type CtCh{k}C interface {{ type Out; type Chk }}; type RtCh{k}C interface {{ type Out }}
                    impl CtCh{k}C for BoxCh{k}C {{ type Out = RtTarget; type Chk = NeedMark[BoxCh{k}B.Out] }}
                    impl RtCh{k}C for BoxCh{k}C {{ type Out = CtTarget }}
                    "#
                )
            })
            .collect();
        let ct2 = gen_ct_ones(2);
        let d4b = format!(
            r#"
            {base_preamble}
            {chains}
            {ct2}
            type BoxCA struct {{}}; type BoxCB struct {{}}
            type CycA interface {{ type Out; type X; type Chk; type Chk0 }}; type RtCA interface {{ type Out; type X }}
            impl CycA for BoxCA {{ type Out = RtTarget; type X = int; type Chk = NeedMark[BoxCB.Out]; type Chk0 = NeedMark[BoxU0.Out] }}
            impl RtCA for BoxCA {{ type Out = CtTarget; type X = bool }}
            type CycB interface {{ type Out; type Chk }}; type RtCB interface {{ type Out }}
            impl CycB for BoxCB {{ type Out = RtTarget; type Chk = NeedMark[BoxCA.Out] }}
            impl RtCB for BoxCB {{ type Out = CtTarget }}

            fn UseCyc(x BoxCA.X) int {{ return x }}
            macro Keep(x Ast) Ast {{ return x }}
            fn Run() int {{ return UseCyc(Keep!(42)) }}
            "#
        );
        let (vc, _) = run_jit("d4b_res13_chains_ctrl", &d4b.replace("__CT__", "int"));
        assert_eq!(vc, 42);
        let (vm, ast_m) = run_jit("d4b_res13_chains_macro", &d4b.replace("__CT__", "Ast"));
        assert_eq!(vm, 42);
        assert!(
            ast_m.contains("Impl CycA for BoxCA")
                && ast_m.contains("Impl CycB for BoxCB")
                && !ast_m.contains("Impl CtCh0A for BoxCh0A")
                && !ast_m.contains("Impl CtCh2C for BoxCh2C"),
            "d4b_res13_chains_macro unexpected AST:\n{ast_m}"
        );

        // 4c. `|res| = 12`: 8 `CtOne`s + 1 non-peelable `CtDecoy` (tainted by `Cyc1`, poisons `Cyc1`)
        //     + runtime 3-cycle `{Cyc1, Cyc2, Cyc3}` -> `res_live` has size 4 (`{CtDecoy, Cyc1..3}`);
        //     Stage 2C-1 (whole `res_live`) fails because `CtDecoy` poisons `Cyc1`, Stage 2C-2 LOO
        //     drops `CtDecoy` and discovers `{Cyc1, Cyc2, Cyc3}`!
        let ct8 = gen_ct_ones(8);
        let d4c = format!(
            r#"
            {base_preamble}
            {ct8}
            type BoxDec struct {{}}; type BoxC1 struct {{}}; type BoxC2 struct {{}}; type BoxC3 struct {{}}
            type CtDecoy interface {{ type Out; type Chk1; type Chk2 }}; type RtDecoy interface {{ type Out }}
            impl CtDecoy for BoxDec {{
                type Out = CtTarget
                type Chk1 = NeedMark[CtVal]
                type Chk2 = NeedMark[BoxC1.Out]
            }}
            impl RtDecoy for BoxDec {{ type Out = RtTarget }}

            type Cyc1 interface {{ type Out; type X; type Chk1; type Chk2 }}
            type RtC1 interface {{ type Out; type X }}
            impl Cyc1 for BoxC1 {{
                type Out = RtTarget
                type X = int
                type Chk1 = NeedMark[BoxC3.Out]
                type Chk2 = NeedMark[BoxDec.Out]
            }}
            impl RtC1 for BoxC1 {{ type Out = CtTarget; type X = bool }}

            type Cyc2 interface {{ type Out; type Chk }}; type RtC2 interface {{ type Out }}
            impl Cyc2 for BoxC2 {{ type Out = RtTarget; type Chk = NeedMark[BoxC1.Out] }}
            impl RtC2 for BoxC2 {{ type Out = CtTarget }}

            type Cyc3 interface {{ type Out; type Chk }}; type RtC3 interface {{ type Out }}
            impl Cyc3 for BoxC3 {{ type Out = RtTarget; type Chk = NeedMark[BoxC2.Out] }}
            impl RtC3 for BoxC3 {{ type Out = CtTarget }}

            fn UseCyc3(x BoxC1.X) int {{ return x }}
            macro Keep(x Ast) Ast {{ return x }}
            fn Run() int {{ return UseCyc3(Keep!(42)) }}
            "#
        );
        let (vc, _) = run_jit("d4c_res12_decoy_ctrl", &d4c.replace("__CT__", "int"));
        assert_eq!(vc, 42);
        let (vm, ast_m) = run_jit("d4c_res12_decoy_macro", &d4c.replace("__CT__", "Ast"));
        assert_eq!(vm, 42);
        assert!(
            ast_m.contains("Impl Cyc1 for BoxC1")
                && ast_m.contains("Impl Cyc2 for BoxC2")
                && ast_m.contains("Impl Cyc3 for BoxC3")
                && !ast_m.contains("Impl CtDecoy for BoxDec")
                && !ast_m.contains("Impl CtU0 for BoxU0"),
            "d4c_res12_decoy_macro unexpected AST:\n{ast_m}"
        );

        // 4d. `|res| = 14`: 12 `CtOne`s + 2-cycle `{CycA, CycB}` connected through a generic type
        //     alias (`Carrier`/`ValOf`) AND a superinterface (`SuperA` -> `CycA`), exercising
        //     `ct_peel.rs` R1/R2/R4/R5 soundness so `{CycA, CycB}` are NOT falsely peeled!
        let ct12 = gen_ct_ones(12);
        let d4d = format!(
            r#"
            {base_preamble}
            {ct12}
            type CtDummy struct {{}}; type BoxCA struct {{}}; type BoxCB struct {{}}
            type BridgeA interface {{ type Dst }}
            impl BridgeA for CtTarget {{ type Dst = CtDummy }}
            impl BridgeA for RtTarget {{ type Dst = BoxCA }}
            type DstA[T BridgeA] = T.Dst
            type CarrierB interface {{ type Val }}; type OtherB struct {{}}
            impl CarrierB for OtherB {{ type Val = BoxCB.Out }}
            type ValB[T CarrierB] = T.Val
            type SuperA interface {{ type SA }}
            impl SuperA for DstA[ValB[OtherB]] {{ type SA = int }}

            type CycA interface {{ SuperA; type Out; type X; type Chk0 }}; type RtCA interface {{ type Out; type X }}
            impl CycA for BoxCA {{ type Out = RtTarget; type X = int; type Chk0 = NeedMark[BoxU0.Out] }}
            impl RtCA for BoxCA {{ type Out = CtTarget; type X = bool }}
            type CycB interface {{ type Out; type Chk }}; type RtCB interface {{ type Out }}
            impl CycB for BoxCB {{ type Out = RtTarget; type Chk = NeedMark[BoxCA.Out] }}
            impl RtCB for BoxCB {{ type Out = CtTarget }}

            fn UseCycSuper(x BoxCA.X) int {{ return x }}
            macro Keep(x Ast) Ast {{ return x }}
            fn Run() int {{ return UseCycSuper(Keep!(42)) }}
            "#
        );
        let (vc, _) = run_jit("d4d_res14_super_ctrl", &d4d.replace("__CT__", "int"));
        assert_eq!(vc, 42);
        let (vm, ast_m) = run_jit("d4d_res14_super_macro", &d4d.replace("__CT__", "Ast"));
        assert_eq!(vm, 42);
        assert!(
            ast_m.contains("Impl CycA for BoxCA")
                && ast_m.contains("Impl CycB for BoxCB")
                && !ast_m.contains("Impl CtU0 for BoxU0")
                && !ast_m.contains("Impl CtU11 for BoxU11"),
            "d4d_res14_super_macro unexpected AST:\n{ast_m}"
        );
    }
}

/// Iter 17 final lock regression suite covering all 5 pinpoint fixes + controls:
/// 1. `ITER16-CHAL1-DEFECT-1`: `expand_macros` syncs `ast.top_level = root.decls.clone()` on
///    built-in `#[derive(...)]`-only single-file and multi-package compilation units.
/// 2. `REV2-ITER16-F1` / `ITER16-CHAL2-DEFECT-1`: `ct_peel::site_tainted` accounts for tainted
///    non-candidate trait impls (`td \ live_x`), covering TARGET, BLANKET, and rejected `AuxImpl`.
/// 3. `ITER16-CHAL2-DEFECT-2`: Rule C2 pre-filter defers `new_errors`/`swallowed` rejection until
///    after `minimize_rule_c2_world` strips noisy hitchhikers (`RT_B1` `new_errors > base`,
///    `RT_B2` `swallowed > 0`, and controls).
/// 4. `ITER16-CHAL2-DEFECT-3`: Phase 2 `run_phase2_residual` runs on `res.len() == 1` (`RT_C3`)
///    and `probe_residual_all_err` tests bounded `sz = 2..=3` quiet combinations (`RT_C2`, `RT_C3`
///    + `RT_C2` combined, and controls).
/// 5. `ITER16-CHAL2-DEFECT-4`: `probe_residual_all_err` `cap` lets `cartesian_bfs_tuples` reach
///    opposite-side corner seeds on 5-cycle + 2 unpoisoned conflicting helper pairs regardless of
///    declaration order (`ATK_C4_5cyc_ctw_first` & `CTRL_C4a_5cyc_sub_first`).
#[test]
fn regression_m4a_iter17_final_lock_all_5_fixes() {
    let run_jit = |label: &str, src: &str| -> (i64, String) {
        let mut out = mink_driver::check_source(&format!("{label}.mink"), src);
        assert!(
            !out.has_errors(),
            "`{label}` expected 0 errors, got:\n{}",
            out.render_diagnostics_plain()
        );
        let ast = out.format_ast();
        let jit = out
            .compile_jit()
            .unwrap_or_else(|| panic!("`{label}` JIT failed"));
        let val = jit.call_i64("Run");
        (val, ast)
    };
    let check_codes = |label: &str, src: &str, expected: &[&str]| -> String {
        let out = mink_driver::check_source(&format!("{label}.mink"), src);
        let codes: Vec<&str> = out
            .diagnostics
            .iter()
            .filter_map(|d| d.code.as_deref())
            .collect();
        assert_eq!(
            codes,
            expected,
            "`{label}` expected codes {expected:?}, got {codes:?}:\n{}",
            out.render_diagnostics_plain()
        );
        out.format_ast()
    };

    let base_preamble = r#"
        package main
        type Mark interface { type Tag }
        type NeedMark[T Mark] struct { V T }
        type CtTarget struct {}; type RtTarget struct {}; type CtVal struct {}
        impl Mark for CtTarget { type Tag = __CT__ }
        impl Mark for CtVal { type Tag = __CT__ }
        impl Mark for RtTarget { type Tag = int }
        impl Mark for int { type Tag = int }
        type Pair[A, B] struct { A A; B B }
        type GateInt interface { type G }
        impl GateInt for Pair[int, int] { type G = int }
        impl GateInt for Pair[int, CtVal] { type G = CtVal }
        impl GateInt for Pair[CtVal, int] { type G = CtVal }
        impl GateInt for Pair[CtVal, CtVal] { type G = CtVal }
        type GateIntOut[T GateInt] = T.G
        type NeedGate[T GateInt] = NeedMark[T.G]
        type OkMark interface { type M }
        impl OkMark for Pair[int, int] { type M = RtTarget }
        impl OkMark for Pair[bool, bool] { type M = CtTarget }
        impl OkMark for Pair[int, bool] { type M = CtTarget }
        impl OkMark for Pair[bool, int] { type M = CtTarget }
        type OkOut[T OkMark] = T.M
    "#;

    // ------------------------------------------------------------------------
    // 1. chal1_derive_only_top_level_sync (ITER16-CHAL1-DEFECT-1)
    // ------------------------------------------------------------------------
    {
        let single_clone = r#"
            package main
            #[derive(Clone)]
            type P struct { X int }
            fn Run() int {
                p := P{X: 42}
                return p.Clone().X
            }
        "#;
        let mut out = mink_driver::check_source("chal1_single_clone.mink", single_clone);
        assert!(
            !out.has_errors(),
            "chal1_single_clone failed:\n{}",
            out.render_diagnostics_plain()
        );
        assert_eq!(out.ast.top_level.len(), out.ast.packages[0].decls.len());
        assert_eq!(out.ast.top_level.len(), 3);
        let ast_s = out.format_ast();
        assert!(
            ast_s.contains("Impl P"),
            "single #[derive(Clone)] must show expanded Impl P in format_ast:\n{ast_s}"
        );
        assert_eq!(out.compile_jit().expect("JIT").call_i64("Run"), 42);

        let single_clone_eq = r#"
            package main
            #[derive(Clone, Eq)]
            type P struct { X int }
            fn Run() int {
                p := P{X: 42}
                q := p.Clone()
                if p.Eq(&q) { return q.X }
                return 0
            }
        "#;
        let mut out_eq = mink_driver::check_source("chal1_single_clone_eq.mink", single_clone_eq);
        assert!(
            !out_eq.has_errors(),
            "chal1_single_clone_eq failed:\n{}",
            out_eq.render_diagnostics_plain()
        );
        assert_eq!(
            out_eq.ast.top_level.len(),
            out_eq.ast.packages[0].decls.len()
        );
        assert_eq!(out_eq.ast.top_level.len(), 4);
        let ast_eq = out_eq.format_ast();
        assert!(
            ast_eq.contains("Impl P"),
            "single #[derive(Clone, Eq)] must show expanded Impl P in format_ast:\n{ast_eq}"
        );
        assert_eq!(out_eq.compile_jit().expect("JIT").call_i64("Run"), 42);

        let dep_src = r#"
            package dep
            #[derive(Clone)]
            type D struct { V int }
        "#;
        let main_src = r#"
            package main
            import "dep"
            #[derive(Clone)]
            type P struct { X int }
            fn Run() int {
                d := dep.D{V: 20}
                p := P{X: 22}
                return d.Clone().V + p.Clone().X
            }
        "#;
        let mut out_pkg =
            mink_driver::check_packages(&[("dep/dep.mink", dep_src), ("main.mink", main_src)]);
        assert!(
            !out_pkg.has_errors(),
            "chal1_multi_pkg_derive failed:\n{}",
            out_pkg.render_diagnostics_plain()
        );
        assert_eq!(
            out_pkg.ast.top_level.len(),
            out_pkg.ast.packages[0].decls.len()
        );
        assert_eq!(out_pkg.ast.top_level.len(), 3);
        let ast_pkg = out_pkg.format_ast();
        assert!(
            ast_pkg.contains("Impl P"),
            "multi-pkg derive-only must show expanded Impl P in format_ast:\n{ast_pkg}"
        );
        assert_eq!(out_pkg.compile_jit().expect("JIT").call_i64("Run"), 42);

        // Control: identical single-file source + unused user macro produces identical parity.
        let ctrl_macro =
            format!("{single_clone}\nmacro Dummy() Ast {{ return ast_parse_expr(\"0\") }}\n");
        let mut out_ctrl = mink_driver::check_source("chal1_ctrl_macro.mink", &ctrl_macro);
        assert!(!out_ctrl.has_errors());
        assert_eq!(
            out_ctrl.ast.top_level.len(),
            out_ctrl.ast.packages[0].decls.len()
        );
        assert!(out_ctrl.format_ast().contains("Impl P"));
        assert_eq!(out_ctrl.compile_jit().expect("JIT").call_i64("Run"), 42);
    }

    // ------------------------------------------------------------------------
    // 2. peel_non_live_x_tainted_impl (REV2-ITER16-F1 / ITER16-CHAL2-DEFECT-1)
    // ------------------------------------------------------------------------
    {
        let build_peel_case = |mid_block: &str, br_ct_impl: &str, with_ctone: bool| -> String {
            let (ctone_block, chko_decl, chko_bind) = if with_ctone {
                (
                    r#"
                    type BoxOne struct {}
                    type CtOne interface { type Out; type Chk }; type RtOne interface { type Out }
                    impl CtOne for BoxOne { type Out = CtTarget; type Chk = NeedMark[CtVal] }
                    impl RtOne for BoxOne { type Out = RtTarget }
                    "#,
                    "type ChkO;",
                    "type ChkO = NeedMark[BoxOne.Out];",
                )
            } else {
                ("", "", "")
            };
            format!(
                r#"
                {base_preamble}
                {ctone_block}
                type BoxC1 struct {{}}; type BoxC2 struct {{}}; type BoxC3 struct {{}}
                type SubA2 interface {{ {chko_decl} type Z; type Peer }}; type SubB2 interface {{ type Z }}
                impl SubA2 for BoxC2 {{ {chko_bind} type Z = int; type Peer = NeedGate[Pair[BoxC1.Z, BoxC3.Z]] }}
                impl SubB2 for BoxC2 {{ type Z = CtVal }}
                type SubA3 interface {{ {chko_decl} type Z; type Peer }}; type SubB3 interface {{ type Z }}
                impl SubA3 for BoxC3 {{ {chko_bind} type Z = int; type Peer = NeedGate[Pair[BoxC1.Z, BoxC2.Z]] }}
                impl SubB3 for BoxC3 {{ type Z = CtVal }}

                type Box1In struct {{}}; type DummyMid struct {{}}
                type BrMid interface {{ type D }}
                impl BrMid for int {{ type D = Box1In }}
                {br_ct_impl}
                type DstMid[T BrMid] = T.D
                type CarrierZ23 interface {{ type V }}; type OtherZ23 struct {{}}
                impl CarrierZ23 for OtherZ23 {{ type V = GateIntOut[Pair[BoxC2.Z, BoxC3.Z]] }}
                type ValZ23[T CarrierZ23] = T.V

                type Mid1 interface {{ type M }}; type Fb1 interface {{ type M }}
                {mid_block}
                impl Fb1 for Box1In {{ type M = CtTarget }}

                type SubA1 interface {{ {chko_decl} type X; type Z; type Tgt; fn ChkPeer(self, x Self.Tgt) }}
                type SubB1 interface {{ type X; type Z }}
                impl SubA1 for BoxC1 {{
                    {chko_bind}
                    type X = int; type Z = int; type Tgt = NeedMark[RtTarget]
                    fn ChkPeer(self, x NeedMark[Box1In.M]) {{ _ = x }}
                }}
                impl SubB1 for BoxC1 {{ type X = bool; type Z = CtVal }}
                fn Use1(x BoxC1.X) int {{ return x }}
                macro Keep(x Ast) Ast {{ return x }}
                fn Run() int {{ return Use1(Keep!(42)) }}
                "#
            )
        };

        let cases = [
            (
                "peel_target_non_live_x",
                "impl Mid1 for DstMid[ValZ23[OtherZ23]] { type M = RtTarget }",
                "impl BrMid for CtVal { type D = DummyMid }",
            ),
            (
                "peel_blanket_non_live_x",
                "type GateB interface {}\nimpl GateB for DstMid[ValZ23[OtherZ23]] {}\nimpl[T GateB] Mid1 for T { type M = RtTarget }",
                "impl BrMid for CtVal { type D = DummyMid }",
            ),
            (
                "peel_rejected_aux_impl_1b",
                "impl Mid1 for DstMid[ValZ23[OtherZ23]] { type M = RtTarget }",
                "",
            ),
        ];

        for (label, mid_block, br_ct_impl) in cases {
            let ctrl_no_ct = build_peel_case(mid_block, br_ct_impl, false);
            let (v0, _) = run_jit(
                &format!("{label}_ctrl_no_ctone"),
                &ctrl_no_ct.replace("__CT__", "Ast"),
            );
            assert_eq!(v0, 42);

            let full = build_peel_case(mid_block, br_ct_impl, true);
            let (vc, _) = run_jit(&format!("{label}_ctrl_int"), &full.replace("__CT__", "int"));
            assert_eq!(vc, 42);

            let (vm, ast_m) = run_jit(&format!("{label}_macro"), &full.replace("__CT__", "Ast"));
            assert_eq!(vm, 42);
            assert!(
                ast_m.contains("Impl SubA1 for BoxC1")
                    && ast_m.contains("Impl SubA2 for BoxC2")
                    && ast_m.contains("Impl SubA3 for BoxC3")
                    && !ast_m.contains("Impl CtOne for BoxOne"),
                "`{label}` must preserve 3-cycle SubA1..3 and strip CtOne:\n{ast_m}"
            );
        }
    }

    // ------------------------------------------------------------------------
    // 3. rule_c2_noisy_hitchhiker (ITER16-CHAL2-DEFECT-2: RT_B1 & RT_B2 + controls)
    // ------------------------------------------------------------------------
    {
        let build_c2_noisy = |with_rtbroken: bool,
                              with_hitch: bool,
                              swallowed_mode: bool|
         -> String {
            let rt_block = if with_rtbroken {
                r#"
                type RtBroken interface { type X; type Chk1; type Chk2; fn RtBad(self) int }
                type RtFallback interface { type X }
                impl RtBroken for BoxRt {
                    type X = int
                    type Chk1 = NeedMark[Box0.Out]
                    type Chk2 = NeedMark[OkOut[Pair[BoxSup1.X, BoxSup2.X]]]
                    fn RtBad(self) int { return "rt_err" }
                }
                impl RtFallback for BoxRt { type X = bool }
                fn UseRtB(x BoxRt.X) int { _ = x; return 0 }
                "#
            } else {
                ""
            };
            let (ct_t, rt_t, fb_t) = if swallowed_mode {
                ("bool", "int", "bool")
            } else {
                ("int", "bool", "int")
            };
            let hitch_impl = if with_hitch {
                format!(
                    r#"
                    type HitchMap interface {{ type T }}
                    impl HitchMap for CtTarget {{ type T = {ct_t} }}
                    impl HitchMap for RtTarget {{ type T = {rt_t} }}
                    type HMap[M HitchMap] = M.T
                    type HitchB interface {{ type Y; type Chk }}
                    impl HitchB for BoxHitch {{ type Y = HMap[Box0.Out]; type Chk = NeedMark[BoxOk.Out] }}
                    "#
                )
            } else {
                String::new()
            };
            format!(
                r#"
                {base_preamble}
                type Box0 struct {{}}; type BoxOk struct {{}}
                type BoxSup1 struct {{}}; type BoxSup2 struct {{}}
                type BoxRt struct {{}}; type BoxHitch struct {{}}; type BoxBlk struct {{}}

                type Ct0 interface {{ type Out; type Chk }}; type Rt0 interface {{ type Out }}
                impl Ct0 for Box0 {{ type Out = CtTarget; type Chk = NeedMark[CtVal] }}
                impl Rt0 for Box0 {{ type Out = RtTarget }}

                type Blk interface {{ type Out; type G; type Chk }}; type BlkFb interface {{ type Out; type G }}
                impl Blk for BoxBlk {{ type Out = CtTarget; type G = bool; type Chk = NeedMark[Box0.Out] }}
                impl BlkFb for BoxBlk {{ type Out = RtTarget; type G = int }}
                fn GuardBlk(x BoxBlk.G) int {{ return x }}

                type RtOk interface {{ type Out; type Chk }}; type RtOkFb interface {{ type Out }}
                impl RtOk for BoxOk {{ type Out = CtTarget; type Chk = NeedMark[Box0.Out] }}
                impl RtOkFb for BoxOk {{ type Out = RtTarget }}

                type RtSup1 interface {{ type X; type Chk }}; type RtSup1Fb interface {{ type X }}
                impl RtSup1 for BoxSup1 {{ type X = int; type Chk = NeedMark[BoxBlk.Out] }}
                impl RtSup1Fb for BoxSup1 {{ type X = bool }}

                type RtSup2 interface {{ type X; type Chk }}; type RtSup2Fb interface {{ type X }}
                impl RtSup2 for BoxSup2 {{ type X = int; type Chk = NeedMark[BoxBlk.Out] }}
                impl RtSup2Fb for BoxSup2 {{ type X = bool }}

                {rt_block}
                {hitch_impl}
                type RtHitch interface {{ type Y }}
                impl RtHitch for BoxHitch {{ type Y = {fb_t} }}
                fn UseHitchB(x BoxHitch.Y) int {{ return x }}

                macro Keep(x Ast) Ast {{ return x }}
                fn Run() int {{ return GuardBlk(Keep!(42)) }}
                "#
            )
        };

        // RT_B1 (`new_errors > base_ext.new_errors`): controls + attack
        let b1_no_hitch = build_c2_noisy(true, false, false);
        let ast_b1_ctrl = check_codes(
            "rt_b1_ctrl_no_hitch",
            &b1_no_hitch.replace("__CT__", "Ast"),
            &["E0206"],
        );
        assert!(ast_b1_ctrl.contains("Impl RtBroken for BoxRt"));
        let b1_no_rt = build_c2_noisy(false, true, false);
        let (v_b1_ctrl, ast_b1_nort) =
            run_jit("rt_b1_ctrl_no_rtbroken", &b1_no_rt.replace("__CT__", "Ast"));
        assert_eq!(v_b1_ctrl, 42);
        assert!(!ast_b1_nort.contains("Impl HitchB for BoxHitch"));

        let b1_atk = build_c2_noisy(true, true, false);
        let ast_b1 = check_codes(
            "rt_b1_c2_hitch_new_error",
            &b1_atk.replace("__CT__", "Ast"),
            &["E0206"],
        );
        assert!(
            ast_b1.contains("Impl RtBroken for BoxRt")
                && ast_b1.contains("Impl RtSup1 for BoxSup1")
                && ast_b1.contains("Impl RtSup2 for BoxSup2")
                && !ast_b1.contains("Impl HitchB for BoxHitch")
                && !ast_b1.contains("Impl Ct0 for Box0"),
            "RT_B1 must keep RtBroken + RtSup1/2 and strip HitchB:\n{ast_b1}"
        );

        // RT_B2 (`swallowed > 0`): controls + attack
        let b2_no_hitch = build_c2_noisy(true, false, true);
        let ast_b2_ctrl = check_codes(
            "rt_b2_ctrl_no_hitch",
            &b2_no_hitch.replace("__CT__", "Ast"),
            &["E0206", "E0206"],
        );
        assert!(ast_b2_ctrl.contains("Impl RtBroken for BoxRt"));
        let b2_no_rt = build_c2_noisy(false, true, true);
        let ast_b2_nort = check_codes(
            "rt_b2_ctrl_no_rtbroken",
            &b2_no_rt.replace("__CT__", "Ast"),
            &["E0206"],
        );
        assert!(!ast_b2_nort.contains("Impl HitchB for BoxHitch"));

        let b2_atk = build_c2_noisy(true, true, true);
        let ast_b2 = check_codes(
            "rt_b2_c2_hitch_swallowed",
            &b2_atk.replace("__CT__", "Ast"),
            &["E0206", "E0206"],
        );
        assert!(
            ast_b2.contains("Impl RtBroken for BoxRt")
                && ast_b2.contains("Impl RtSup1 for BoxSup1")
                && ast_b2.contains("Impl RtSup2 for BoxSup2")
                && !ast_b2.contains("Impl HitchB for BoxHitch")
                && !ast_b2.contains("Impl Ct0 for Box0"),
            "RT_B2 must preserve BOTH E0206 (RtBroken + UseHitchB) and strip HitchB:\n{ast_b2}"
        );

        // RT_B3: Runtime-required unpoisoned `RtHelp` (needed ONLY for `UsePair` runtime type, NOT
        // in `RtBroken`'s header!) alongside TWO noisy hitchhikers `Hitch1`, `Hitch2` (both causing
        // `new_errors > base` when `Ct0` is stripped) + a clean broken `HitchClean`: verifies
        // `minimize_rule_c2_world`'s runtime-validity fallback loop drops both noisy hitchhikers
        // (`nm.ext < rt_m.ext`), drops `HitchClean` on pass 2, keeps `RtBroken + RtHelp`, and
        // preserves exact `["E0206"]`.
        let rt_b3 = format!(
            r#"
            {base_preamble}
            type Box0 struct {{}}; type BoxOk struct {{}}; type BoxBlk struct {{}}
            type BoxSup1 struct {{}}; type BoxSup2 struct {{}}
            type BoxRt struct {{}}; type BoxHelp struct {{}}
            type BoxH1 struct {{}}; type BoxH2 struct {{}}; type BoxHC struct {{}}

            type Ct0 interface {{ type Out; type Chk }}; type Rt0 interface {{ type Out }}
            impl Ct0 for Box0 {{ type Out = CtTarget; type Chk = NeedMark[CtVal] }}
            impl Rt0 for Box0 {{ type Out = RtTarget }}

            type Blk interface {{ type Out; type G; type Chk }}; type BlkFb interface {{ type Out; type G }}
            impl Blk for BoxBlk {{ type Out = CtTarget; type G = bool; type Chk = NeedMark[Box0.Out] }}
            impl BlkFb for BoxBlk {{ type Out = RtTarget; type G = int }}
            fn GuardBlk(x BoxBlk.G) int {{ return x }}

            type RtOk interface {{ type Out; type Chk }}; type RtOkFb interface {{ type Out }}
            impl RtOk for BoxOk {{ type Out = CtTarget; type Chk = NeedMark[Box0.Out] }}
            impl RtOkFb for BoxOk {{ type Out = RtTarget }}

            type RtSup1 interface {{ type X; type Chk }}; type RtSup1Fb interface {{ type X }}
            impl RtSup1 for BoxSup1 {{ type X = int; type Chk = NeedMark[BoxBlk.Out] }}
            impl RtSup1Fb for BoxSup1 {{ type X = bool }}

            type RtSup2 interface {{ type X; type Chk }}; type RtSup2Fb interface {{ type X }}
            impl RtSup2 for BoxSup2 {{ type X = int; type Chk = NeedMark[BoxBlk.Out] }}
            impl RtSup2Fb for BoxSup2 {{ type X = bool }}

            type HitchMap interface {{ type T }}
            impl HitchMap for CtTarget {{ type T = int }}
            impl HitchMap for RtTarget {{ type T = bool }}
            type HMap[M HitchMap] = M.T

            type HitchClean interface {{ type Y; type Chk; fn BadHC(self) int }}
            type RtHC interface {{ type Y }}
            impl HitchClean for BoxHC {{ type Y = int; type Chk = NeedMark[BoxOk.Out]; fn BadHC(self) int {{ return "hc" }} }}
            impl RtHC for BoxHC {{ type Y = bool }}
            fn UseHC(x BoxHC.Y) int {{ _ = x; return 0 }}

            type Hitch1 interface {{ type Y; type Chk }}; type RtH1 interface {{ type Y }}
            impl Hitch1 for BoxH1 {{ type Y = HMap[Box0.Out]; type Chk = NeedMark[BoxOk.Out] }}
            impl RtH1 for BoxH1 {{ type Y = int }}
            fn UseH1(x BoxH1.Y) int {{ return x }}

            type RtHelp interface {{ type X; type Chk }}; type RtHelpFb interface {{ type X }}
            impl RtHelp for BoxHelp {{ type X = int; type Chk = NeedMark[BoxBlk.Out] }}
            impl RtHelpFb for BoxHelp {{ type X = bool }}

            type Hitch2 interface {{ type Y; type Chk }}; type RtH2 interface {{ type Y }}
            impl Hitch2 for BoxH2 {{ type Y = HMap[Box0.Out]; type Chk = NeedMark[BoxOk.Out] }}
            impl RtH2 for BoxH2 {{ type Y = int }}
            fn UseH2(x BoxH2.Y) int {{ return x }}

            type RtBroken interface {{ type X; type Chk1; type Chk2; fn RtBad(self) int }}
            type RtFallback interface {{ type X }}
            impl RtBroken for BoxRt {{
                type X = int
                type Chk1 = NeedMark[Box0.Out]
                type Chk2 = NeedMark[OkOut[Pair[BoxSup1.X, BoxSup2.X]]]
                fn RtBad(self) int {{ return "rt_err" }}
            }}
            impl RtFallback for BoxRt {{ type X = bool }}

            type PairEq interface {{ type R }}
            impl PairEq for Pair[int, int] {{ type R = int }}
            impl PairEq for Pair[bool, bool] {{ type R = int }}
            impl PairEq for Pair[int, bool] {{ type R = bool }}
            impl PairEq for Pair[bool, int] {{ type R = bool }}
            type PairEqOut[T PairEq] = T.R
            fn UsePair(x PairEqOut[Pair[BoxRt.X, BoxHelp.X]]) int {{ return x }}

            macro Keep(x Ast) Ast {{ return x }}
            fn Run() int {{ return GuardBlk(Keep!(42)) }}
            "#
        );
        let ast_b3 = check_codes(
            "rt_b3_two_noisy_hitch_plus_rt_help",
            &rt_b3.replace("__CT__", "Ast"),
            &["E0206"],
        );
        assert!(
            ast_b3.contains("Impl RtBroken for BoxRt")
                && ast_b3.contains("Impl RtSup1 for BoxSup1")
                && ast_b3.contains("Impl RtSup2 for BoxSup2")
                && ast_b3.contains("Impl RtHelp for BoxHelp")
                && !ast_b3.contains("Impl Hitch1 for BoxH1")
                && !ast_b3.contains("Impl Hitch2 for BoxH2")
                && !ast_b3.contains("Impl HitchClean for BoxHC")
                && !ast_b3.contains("Impl Ct0 for Box0"),
            "RT_B3 must keep RtBroken + RtSup1/2 + RtHelp and strip Hitch1/Hitch2/HitchClean:\n{ast_b3}"
        );
    }

    // ------------------------------------------------------------------------
    // 4. phase2_isolated_direct_poisoners (ITER16-CHAL2-DEFECT-3: RT_C3 & RT_C2 + controls)
    // ------------------------------------------------------------------------
    {
        let build_iso_poison = |use_cycle_src: bool, bad_count: usize| -> String {
            let src_block = if use_cycle_src {
                // Mutual poison 2-cycle `W1 <-> W2`: BOTH survive LOO -> ZERO `CtOne` -> `res = [SubA1]` (`res.len() == 1`)!
                r#"
                type BoxOne struct {}; type BoxW2 struct {}
                type W1 interface { type Out; type Chk }; type RtW1 interface { type Out }
                type W2 interface { type Out; type Chk }; type RtW2 interface { type Out }
                impl W1 for BoxOne { type Out = CtTarget; type Chk = NeedMark[BoxW2.Out] }
                impl RtW1 for BoxOne { type Out = RtTarget }
                impl W2 for BoxW2 { type Out = CtTarget; type Chk = NeedMark[BoxOne.Out] }
                impl RtW2 for BoxW2 { type Out = RtTarget }
                "#
            } else {
                r#"
                type BoxOne struct {}
                type CtOne interface { type Out; type Chk }; type RtOne interface { type Out }
                impl CtOne for BoxOne { type Out = CtTarget; type Chk = NeedMark[CtVal] }
                impl RtOne for BoxOne { type Out = RtTarget }
                "#
            };
            let mut bad_decls = String::new();
            let mut bad_if = String::new();
            let mut bad_binds = String::new();
            for k in 1..=bad_count {
                bad_decls.push_str(&format!(
                    r#"
                    type BoxBad{k} struct {{}}
                    type BadIso{k} interface {{ type Out; type Chk }}; type RtBad{k} interface {{ type Out }}
                    impl BadIso{k} for BoxBad{k} {{ type Out = CtTarget; type Chk = NeedMark[BoxOne.Out] }}
                    impl RtBad{k} for BoxBad{k} {{ type Out = RtTarget }}
                    "#
                ));
                bad_if.push_str(&format!("; type ChkB{k}"));
                bad_binds.push_str(&format!("type ChkB{k} = NeedMark[BoxBad{k}.Out]; "));
            }
            format!(
                r#"
                {base_preamble}
                {src_block}
                type BoxH1 struct {{}}; type BoxH2 struct {{}}; type BoxS1 struct {{}}
                type IH1 interface {{ type X; type Chk }}; type RH1 interface {{ type X }}
                impl IH1 for BoxH1 {{ type X = int; type Chk = NeedMark[BoxOne.Out] }}
                impl RH1 for BoxH1 {{ type X = bool }}
                type IH2 interface {{ type X; type Chk }}; type RH2 interface {{ type X }}
                impl IH2 for BoxH2 {{ type X = int; type Chk = NeedMark[BoxOne.Out] }}
                impl RH2 for BoxH2 {{ type X = bool }}
                {bad_decls}
                type SubA1 interface {{ type X; type ChkH; type ChkOne {bad_if} }}
                type SubB1 interface {{ type X }}
                impl SubA1 for BoxS1 {{
                    type X = int
                    type ChkH = NeedMark[OkOut[Pair[BoxH1.X, BoxH2.X]]]
                    type ChkOne = NeedMark[BoxOne.Out]
                    {bad_binds}
                }}
                impl SubB1 for BoxS1 {{ type X = bool }}
                fn UseS1(x BoxS1.X) int {{ return x }}
                macro Keep(x Ast) Ast {{ return x }}
                fn Run() int {{ return UseS1(Keep!(42)) }}
                "#
            )
        };

        for (label, use_cycle_src, bad_count) in [
            ("rt_c0_ctrl_zero_badiso", false, 0usize),
            ("rt_c1_ctrl_one_badiso", false, 1usize),
            ("rt_c2_two_badiso_ctone", false, 2usize),
            ("rt_c3_zero_ctone_res1_one_badiso", true, 1usize),
            ("rt_c3_zero_ctone_res1_two_badiso", true, 2usize),
        ] {
            let tmpl = build_iso_poison(use_cycle_src, bad_count);
            let (vc, _) = run_jit(&format!("{label}_ctrl"), &tmpl.replace("__CT__", "int"));
            assert_eq!(vc, 42);
            let (vm, ast_m) = run_jit(&format!("{label}_macro"), &tmpl.replace("__CT__", "Ast"));
            assert_eq!(vm, 42);
            assert!(
                ast_m.contains("Impl SubA1 for BoxS1")
                    && ast_m.contains("Impl IH1 for BoxH1")
                    && ast_m.contains("Impl IH2 for BoxH2")
                    && if use_cycle_src {
                        !ast_m.contains("Impl W1 for BoxOne")
                    } else {
                        !ast_m.contains("Impl CtOne for BoxOne")
                    },
                "`{label}` must keep SubA1 + IH1 + IH2 and strip poison source:\n{ast_m}"
            );
            for k in 1..=bad_count {
                assert!(
                    !ast_m.contains(&format!("Impl BadIso{k} for BoxBad{k}")),
                    "`{label}` must strip BadIso{k}:\n{ast_m}"
                );
            }
        }
    }

    // ------------------------------------------------------------------------
    // 5. phase2_5cycle_unpoisoned_2helper_decl_order (ITER16-CHAL2-DEFECT-4)
    // ------------------------------------------------------------------------
    {
        let build_5cyc_2helper = |ctw_first: bool| -> String {
            let helper_pair = |k: usize| -> String {
                let ctw = format!(
                    r#"
                    type CtW{k} interface {{ type Out; type Chk }}; type RtW{k} interface {{ type Out }}
                    impl CtW{k} for BoxW{k} {{ type Out = CtTarget; type Chk = NeedMark[BoxH{k}.Y] }}
                    impl RtW{k} for BoxW{k} {{ type Out = RtTarget }}
                    "#
                );
                let sub = format!(
                    r#"
                    type SubA{k} interface {{ type Z; type Y; type Chk }}; type SubB{k} interface {{ type Z; type Y }}
                    impl SubA{k} for BoxH{k} {{ type Z = int; type Y = CtVal; type Chk = NeedMark[BoxW{k}.Out] }}
                    impl SubB{k} for BoxH{k} {{ type Z = CtVal; type Y = int }}
                    "#
                );
                if ctw_first {
                    format!("type BoxW{k} struct {{}}; type BoxH{k} struct {{}}\n{ctw}\n{sub}")
                } else {
                    format!("type BoxW{k} struct {{}}; type BoxH{k} struct {{}}\n{sub}\n{ctw}")
                }
            };
            let h6 = helper_pair(6);
            let h7 = helper_pair(7);
            format!(
                r#"
                {base_preamble}
                type BoxOne struct {{}}
                type CtOne interface {{ type Out; type Chk }}; type RtOne interface {{ type Out }}
                impl CtOne for BoxOne {{ type Out = CtTarget; type Chk = NeedMark[CtVal] }}
                impl RtOne for BoxOne {{ type Out = RtTarget }}

                {h6}
                {h7}

                type BoxC1 struct {{}}; type BoxC2 struct {{}}; type BoxC3 struct {{}}; type BoxC4 struct {{}}; type BoxC5 struct {{}}
                type SubA1 interface {{ type X; type Z; type ChkO; type Peer; type ChkH }}
                type SubB1 interface {{ type X; type Z }}
                impl SubA1 for BoxC1 {{
                    type X = int; type Z = int
                    type ChkO = NeedMark[BoxOne.Out]
                    type Peer = NeedMark[BoxC2.Z]
                    type ChkH = NeedGate[Pair[BoxH6.Z, BoxH7.Z]]
                }}
                impl SubB1 for BoxC1 {{ type X = bool; type Z = CtVal }}

                type SubA2 interface {{ type Z; type ChkO; type Peer }}; type SubB2 interface {{ type Z }}
                impl SubA2 for BoxC2 {{ type Z = int; type ChkO = NeedMark[BoxOne.Out]; type Peer = NeedMark[BoxC3.Z] }}
                impl SubB2 for BoxC2 {{ type Z = CtVal }}

                type SubA3 interface {{ type Z; type ChkO; type Peer }}; type SubB3 interface {{ type Z }}
                impl SubA3 for BoxC3 {{ type Z = int; type ChkO = NeedMark[BoxOne.Out]; type Peer = NeedMark[BoxC4.Z] }}
                impl SubB3 for BoxC3 {{ type Z = CtVal }}

                type SubA4 interface {{ type Z; type ChkO; type Peer }}; type SubB4 interface {{ type Z }}
                impl SubA4 for BoxC4 {{ type Z = int; type ChkO = NeedMark[BoxOne.Out]; type Peer = NeedMark[BoxC5.Z] }}
                impl SubB4 for BoxC4 {{ type Z = CtVal }}

                type SubA5 interface {{ type Z; type ChkO; type Peer }}; type SubB5 interface {{ type Z }}
                impl SubA5 for BoxC5 {{ type Z = int; type ChkO = NeedMark[BoxOne.Out]; type Peer = NeedMark[BoxC1.Z] }}
                impl SubB5 for BoxC5 {{ type Z = CtVal }}

                fn Use5(x BoxC1.X) int {{ return x }}
                macro Keep(x Ast) Ast {{ return x }}
                fn Run() int {{ return Use5(Keep!(42)) }}
                "#
            )
        };

        for (label, ctw_first) in [
            ("atk_c4_5cyc_ctw_first", true),
            ("ctrl_c4a_5cyc_sub_first", false),
        ] {
            let tmpl = build_5cyc_2helper(ctw_first);
            let (vc, _) = run_jit(&format!("{label}_ctrl"), &tmpl.replace("__CT__", "int"));
            assert_eq!(vc, 42);
            let (vm, ast_m) = run_jit(&format!("{label}_macro"), &tmpl.replace("__CT__", "Ast"));
            assert_eq!(vm, 42);
            assert!(
                ast_m.contains("Impl SubA1 for BoxC1")
                    && ast_m.contains("Impl SubA2 for BoxC2")
                    && ast_m.contains("Impl SubA3 for BoxC3")
                    && ast_m.contains("Impl SubA4 for BoxC4")
                    && ast_m.contains("Impl SubA5 for BoxC5")
                    && ast_m.contains("Impl SubA6 for BoxH6")
                    && ast_m.contains("Impl SubA7 for BoxH7")
                    && !ast_m.contains("Impl CtW6 for BoxW6")
                    && !ast_m.contains("Impl CtW7 for BoxW7")
                    && !ast_m.contains("Impl CtOne for BoxOne"),
                "`{label}` must keep SubA1..7 and strip CtW6/CtW7/CtOne:\n{ast_m}"
            );
        }
    }
}

/// M4a Iter 18 Group 1 (`REV2-ITER17-F1` / `ITER17-CHAL2-DEFECT-2` + Authorized Spec Contract #4):
/// - `ATK_17B1a` & `RT_B4_MASKED3`: `HitchB` mutates `RtBroken`'s internal error (`internal_reappeared = 0`,
///   `new_errors > base`) -> stripped, exact `["E0206"]`.
/// - `RT_B4_MASKED3_UseRtB`: Case II sharpened boundary (`base_ext = (1,0,0), w.ext = (1,0,0), alters_err = true`)
///   -> stripped, exact `["E0206"]`.
/// - `ATK_17B1c`: `external_reappeared = 1` mask (`internal_reappeared = 0, new_errors = 0, swallowed = 0`)
///   -> stripped, exact `["E0206"]`.
/// - Authorized Theorem 1 Spec Contract #4 (`HEALED_attack_int` / `ATK_17B1b` / `U_honest` + unrelated error control):
///   0-error runtime world where `HitchB`/`RtMapper` heals `RtBad` MUST return `Ok(42)` keeping `HitchB`,
///   and with an unrelated `eval_all` error (`alters_err = false`) MUST still keep `HitchB`.
#[test]
fn regression_m4a_iter18_final_lock_group1_c2_masking_and_spec4() {
    let run_jit = |label: &str, src: &str| -> (i64, String) {
        let mut out = mink_driver::check_source(&format!("{label}.mink"), src);
        assert!(
            !out.has_errors(),
            "`{label}` expected 0 errors, got:\n{}",
            out.render_diagnostics_plain()
        );
        let ast = out.format_ast();
        let jit = out
            .compile_jit()
            .unwrap_or_else(|| panic!("`{label}` JIT failed"));
        (jit.call_i64("Run"), ast)
    };
    let check_codes = |label: &str, src: &str, expected: &[&str]| -> String {
        let out = mink_driver::check_source(&format!("{label}.mink"), src);
        let codes: Vec<&str> = out
            .diagnostics
            .iter()
            .filter_map(|d| d.code.as_deref())
            .collect();
        assert_eq!(
            codes,
            expected,
            "`{label}` expected codes {expected:?}, got {codes:?}:\n{}",
            out.render_diagnostics_plain()
        );
        out.format_ast()
    };

    let base_preamble = r#"
        package main
        type Mark interface { type Tag }
        type NeedMark[T Mark] struct { V T }
        type CtTarget struct {}; type RtTarget struct {}; type CtVal struct {}
        impl Mark for CtTarget { type Tag = __CT__ }
        impl Mark for CtVal { type Tag = __CT__ }
        impl Mark for RtTarget { type Tag = int }
        impl Mark for int { type Tag = int }
        type Pair[A, B] struct { A A; B B }
        type OkMark interface { type M }
        impl OkMark for Pair[int, int] { type M = RtTarget }
        impl OkMark for Pair[bool, bool] { type M = CtTarget }
        impl OkMark for Pair[int, bool] { type M = CtTarget }
        impl OkMark for Pair[bool, int] { type M = CtTarget }
        type OkOut[T OkMark] = T.M
    "#;

    let build_world = |ct_t: &str,
                       rt_t: &str,
                       fb_t: &str,
                       with_rtbroken: bool,
                       with_hitch: bool,
                       rt_sig_body: &str,
                       hitch_extra_if: &str,
                       hitch_extra_bind: &str,
                       rthitch_extra_bind: &str,
                       extra_fns: &str|
     -> String {
        let rt_block = if with_rtbroken {
            format!(
                r#"
                type RtBroken interface {{ type X; type Chk1; type Chk2; {rt_sig_body} }}
                type RtFallback interface {{ type X }}
                impl RtBroken for BoxRt {{
                    type X = int
                    type Chk1 = NeedMark[Box0.Out]
                    type Chk2 = NeedMark[OkOut[Pair[BoxSup1.X, BoxSup2.X]]]
                    {rt_sig_body}
                }}
                impl RtFallback for BoxRt {{ type X = bool }}
                "#
            )
        } else {
            String::new()
        };
        let hitch_block = if with_hitch {
            format!(
                r#"
                type HitchMap interface {{ type T }}
                impl HitchMap for CtTarget {{ type T = {ct_t} }}
                impl HitchMap for RtTarget {{ type T = {rt_t} }}
                type HMap[M HitchMap] = M.T
                type HitchB interface {{ type Y; type Chk {hitch_extra_if} }}
                impl HitchB for BoxHitch {{ type Y = HMap[Box0.Out]; type Chk = NeedMark[BoxOk.Out] {hitch_extra_bind} }}
                "#
            )
        } else {
            String::new()
        };
        let use_hitch = if extra_fns.contains("BoxHitch.Y") {
            ""
        } else {
            "fn UseHitch(x BoxHitch.Y) int { _ = x; return 0 }"
        };
        format!(
            r#"
            {base_preamble}
            type Box0 struct {{}}; type BoxOk struct {{}}; type BoxBlk struct {{}}
            type BoxSup1 struct {{}}; type BoxSup2 struct {{}}
            type BoxRt struct {{}}; type BoxHitch struct {{}}

            type Ct0 interface {{ type Out; type Chk }}; type Rt0 interface {{ type Out }}
            impl Ct0 for Box0 {{ type Out = CtTarget; type Chk = NeedMark[CtVal] }}
            impl Rt0 for Box0 {{ type Out = RtTarget }}

            type Blk interface {{ type Out; type G; type Chk }}; type BlkFb interface {{ type Out; type G }}
            impl Blk for BoxBlk {{ type Out = CtTarget; type G = bool; type Chk = NeedMark[Box0.Out] }}
            impl BlkFb for BoxBlk {{ type Out = RtTarget; type G = int }}
            fn GuardBlk(x BoxBlk.G) int {{ return x }}

            type RtOk interface {{ type Out; type Chk }}; type RtOkFb interface {{ type Out }}
            impl RtOk for BoxOk {{ type Out = CtTarget; type Chk = NeedMark[Box0.Out] }}
            impl RtOkFb for BoxOk {{ type Out = RtTarget }}

            type RtSup1 interface {{ type X; type Chk }}; type RtSup1Fb interface {{ type X }}
            impl RtSup1 for BoxSup1 {{ type X = int; type Chk = NeedMark[BoxBlk.Out] }}
            impl RtSup1Fb for BoxSup1 {{ type X = bool }}

            type RtSup2 interface {{ type X; type Chk }}; type RtSup2Fb interface {{ type X }}
            impl RtSup2 for BoxSup2 {{ type X = int; type Chk = NeedMark[BoxBlk.Out] }}
            impl RtSup2Fb for BoxSup2 {{ type X = bool }}

            {hitch_block}
            type RtHitch interface {{ type Y {hitch_extra_if} }}
            impl RtHitch for BoxHitch {{ type Y = {fb_t} {rthitch_extra_bind} }}
            {use_hitch}
            {rt_block}
            {extra_fns}
            macro Keep(x Ast) Ast {{ return x }}
            fn Run() int {{ return GuardBlk(Keep!(42)) }}
            "#
        )
    };

    // Helper for interface method vs impl method bodies (interface only needs signature).
    let build_case = |ct_t: &str,
                      rt_t: &str,
                      fb_t: &str,
                      with_rtbroken: bool,
                      with_hitch: bool,
                      rt_iface_sig: &str,
                      rt_impl_fn: &str,
                      hitch_extra_if: &str,
                      hitch_extra_bind: &str,
                      rthitch_extra_bind: &str,
                      extra_fns: &str|
     -> String {
        let s = build_world(
            ct_t,
            rt_t,
            fb_t,
            false,
            with_hitch,
            "",
            hitch_extra_if,
            hitch_extra_bind,
            rthitch_extra_bind,
            extra_fns,
        );
        if !with_rtbroken {
            return s;
        }
        let use_rtb = if extra_fns.contains("fn UseRtB") {
            ""
        } else {
            "fn UseRtB(x BoxRt.X) int { _ = x; return 0 }"
        };
        let rt_block = format!(
            r#"
            type RtBroken interface {{ type X; type Chk1; type Chk2; {rt_iface_sig} }}
            type RtFallback interface {{ type X }}
            impl RtBroken for BoxRt {{
                type X = int
                type Chk1 = NeedMark[Box0.Out]
                type Chk2 = NeedMark[OkOut[Pair[BoxSup1.X, BoxSup2.X]]]
                {rt_impl_fn}
            }}
            impl RtFallback for BoxRt {{ type X = bool }}
            {use_rtb}
            "#
        );
        s.replace("macro Keep", &format!("{rt_block}\nmacro Keep"))
    };

    // 1A. ATK_17B1a (`var y BoxHitch.Y = "rt_err"`) + controls
    {
        let sig = "fn RtBad(self) int";
        let imp = r#"fn RtBad(self) int { var y BoxHitch.Y = "rt_err"; _ = y; return 0 }"#;
        let ctrl_no_hitch = build_case("int", "bool", "int", true, false, sig, imp, "", "", "", "");
        let ast_nh = check_codes(
            "atk_17b1a_ctrl_no_hitch",
            &ctrl_no_hitch.replace("__CT__", "Ast"),
            &["E0206"],
        );
        assert!(ast_nh.contains("Impl RtBroken for BoxRt"));

        let ctrl_no_rt = build_case("int", "bool", "int", false, true, sig, imp, "", "", "", "");
        let (v_nr, ast_nr) = run_jit(
            "atk_17b1a_ctrl_no_rtbroken",
            &ctrl_no_rt.replace("__CT__", "Ast"),
        );
        assert_eq!(v_nr, 42);
        assert!(!ast_nr.contains("Impl HitchB for BoxHitch"));

        let atk = build_case("int", "bool", "int", true, true, sig, imp, "", "", "", "");
        let ast = check_codes("atk_17b1a", &atk.replace("__CT__", "Ast"), &["E0206"]);
        assert!(
            ast.contains("Impl RtBroken for BoxRt")
                && ast.contains("Impl RtSup1 for BoxSup1")
                && ast.contains("Impl RtSup2 for BoxSup2")
                && !ast.contains("Impl HitchB for BoxHitch")
                && !ast.contains("Impl Ct0 for Box0")
                && !ast.contains("Impl Blk for BoxBlk"),
            "ATK_17B1a must keep RtBroken + RtSup1/2 and strip HitchB:\n{ast}"
        );
    }

    // 1B. RT_B4_MASKED3 (`return GetY()` mutating bool -> string) & RT_B4_MASKED3_UseRtB (Case II sharpened boundary)
    {
        let sig = "fn RtBad(self) int";
        let imp = "fn RtBad(self) int { return GetY() }";
        let get_y = "fn GetY() BoxHitch.Y { return GetY() }";
        let masked3 = build_case(
            "bool", "string", "bool", true, true, sig, imp, "", "", "", get_y,
        );
        let ast_m3 = check_codes(
            "rt_b4_masked3",
            &masked3.replace("__CT__", "Ast"),
            &["E0206"],
        );
        assert!(
            ast_m3.contains("Impl RtBroken for BoxRt")
                && ast_m3.contains("Impl RtSup1 for BoxSup1")
                && ast_m3.contains("Impl RtSup2 for BoxSup2")
                && !ast_m3.contains("Impl HitchB for BoxHitch")
                && !ast_m3.contains("Impl Ct0 for Box0"),
            "RT_B4_MASKED3 must strip HitchB and preserve E0206:\n{ast_m3}"
        );

        let masked3_usertb = build_case(
            "bool",
            "string",
            "bool",
            true,
            true,
            sig,
            imp,
            "",
            "",
            "",
            &format!("{get_y}\nfn UseRtB(x BoxRt.X) int {{ return x }}"),
        );
        let ast_u = check_codes(
            "rt_b4_masked3_usertb",
            &masked3_usertb.replace("__CT__", "Ast"),
            &["E0206"],
        );
        assert!(
            ast_u.contains("Impl RtBroken for BoxRt")
                && ast_u.contains("Impl RtSup1 for BoxSup1")
                && ast_u.contains("Impl RtSup2 for BoxSup2")
                && !ast_u.contains("Impl HitchB for BoxHitch")
                && !ast_u.contains("Impl Ct0 for Box0"),
            "RT_B4_MASKED3_UseRtB (Case II sharpened boundary) must strip HitchB:\n{ast_u}"
        );
    }

    // 1C. ATK_17B1c (`external_reappeared = 1` mask with `internal_reappeared = 0, new_errors = 0, swallowed = 0`)
    {
        let sig = "fn RtBad(self) int";
        let imp = "fn RtBad(self) int { return GetY() }";
        let atk_c = build_case(
            "bool",
            "int",
            "bool",
            true,
            true,
            sig,
            imp,
            "; type Z",
            "; type Z = bool",
            "; type Z = int",
            "fn GetY() BoxHitch.Y { return GetY() }\nfn ExtUse(z BoxHitch.Z) int { return z }",
        );
        let ast_c = check_codes(
            "atk_17b1c_ext_reappeared_mask",
            &atk_c.replace("__CT__", "Ast"),
            &["E0206"],
        );
        assert!(
            ast_c.contains("Impl RtBroken for BoxRt")
                && ast_c.contains("Impl RtSup1 for BoxSup1")
                && ast_c.contains("Impl RtSup2 for BoxSup2")
                && !ast_c.contains("Impl HitchB for BoxHitch")
                && !ast_c.contains("Impl Ct0 for Box0"),
            "ATK_17B1c must strip HitchB via external_reappeared > 0 and preserve RtBroken E0206:\n{ast_c}"
        );
    }

    // 1D. Authorized Spec Contract #4 (Theorem 1 — Thesis A):
    // `HEALED_attack_int`, `ATK_17B1b` / `U_honest` -> `Ok(42)` keeping `HitchB`,
    // plus `U_honest` + unrelated `eval_all` error -> preserves `HitchB` with only the unrelated `E0206`.
    {
        let healed_int = build_case(
            "bool",
            "int",
            "bool",
            true,
            true,
            "fn RtBad(self) int",
            "fn RtBad(self) int { return GetY() }",
            "",
            "",
            "",
            "fn GetY() BoxHitch.Y { return GetY() }",
        );
        let (v_hi, ast_hi) = run_jit(
            "healed_attack_int_spec4",
            &healed_int.replace("__CT__", "Ast"),
        );
        assert_eq!(v_hi, 42);
        assert!(
            ast_hi.contains("Impl RtBroken for BoxRt")
                && ast_hi.contains("Impl RtSup1 for BoxSup1")
                && ast_hi.contains("Impl RtSup2 for BoxSup2")
                && ast_hi.contains("Impl HitchB for BoxHitch")
                && !ast_hi.contains("Impl Ct0 for Box0")
                && !ast_hi.contains("Impl Blk for BoxBlk")
                && !ast_hi.contains("Impl RtOk for BoxOk"),
            "Authorized Spec Contract #4 (HEALED_attack_int) must keep HitchB and strip Ct0/Blk/RtOk:\n{ast_hi}"
        );

        let atk_17b1b = build_case(
            "int",
            "bool",
            "int",
            true,
            true,
            "fn RtBad(self) int",
            "fn RtBad(self) int { var y BoxHitch.Y = true; _ = y; return 0 }",
            "",
            "",
            "",
            "",
        );
        let (v_b1b, ast_b1b) = run_jit(
            "atk_17b1b_u_honest_spec4",
            &atk_17b1b.replace("__CT__", "Ast"),
        );
        assert_eq!(v_b1b, 42);
        assert!(
            ast_b1b.contains("Impl RtBroken for BoxRt")
                && ast_b1b.contains("Impl RtSup1 for BoxSup1")
                && ast_b1b.contains("Impl RtSup2 for BoxSup2")
                && ast_b1b.contains("Impl HitchB for BoxHitch")
                && !ast_b1b.contains("Impl Ct0 for Box0")
                && !ast_b1b.contains("Impl Blk for BoxBlk")
                && !ast_b1b.contains("Impl RtOk for BoxOk"),
            "Authorized Spec Contract #4 (ATK_17B1b / U_honest) must return Ok(42) keeping HitchB:\n{ast_b1b}"
        );

        let u_honest_unrel = build_case(
            "int",
            "bool",
            "int",
            true,
            true,
            "fn RtBad(self) int",
            "fn RtBad(self) int { var y BoxHitch.Y = true; _ = y; return 0 }",
            "",
            "",
            "",
            r#"fn Unrel() int { return "unrel" }"#,
        );
        let ast_unrel = check_codes(
            "u_honest_with_unrelated_error",
            &u_honest_unrel.replace("__CT__", "Ast"),
            &["E0206"],
        );
        assert!(
            ast_unrel.contains("Impl HitchB for BoxHitch")
                && ast_unrel.contains("Impl RtBroken for BoxRt")
                && !ast_unrel.contains("Impl RtOk for BoxOk"),
            "U_honest + unrelated eval_all error must keep HitchB (only 1 E0206 from Unrel):\n{ast_unrel}"
        );
    }
}

/// M4a Iter 18 Group 2 (`ITER17-CHAL2-DEFECT-3` — Plateau-Free Bottom-Up Rule C2 Minimization):
/// - `ATK_17B2_conj_noisy_h1h2_plus_rthelp` + 3 controls (`no_h2`, `no_rthelp`, `no_rtbroken`).
/// - `ATK_18_conj2_rthelp12_plus_conj_noisy_h1h2` (both OR-noisy & AND-noisy `Hitch1, Hitch2` + `HitchClean`).
/// - `ATK_18_chain2_rthelp_plus_conj_noisy_h1h2` (`RtHelpSup -> RtHelp` header chain + conjunctive noisy `Hitch1, Hitch2`).
#[test]
fn regression_m4a_iter18_final_lock_group2_c2_plateau_free_minimization() {
    let run_jit = |label: &str, src: &str| -> (i64, String) {
        let mut out = mink_driver::check_source(&format!("{label}.mink"), src);
        assert!(
            !out.has_errors(),
            "`{label}` expected 0 errors, got:\n{}",
            out.render_diagnostics_plain()
        );
        let ast = out.format_ast();
        let jit = out
            .compile_jit()
            .unwrap_or_else(|| panic!("`{label}` JIT failed"));
        (jit.call_i64("Run"), ast)
    };
    let check_codes = |label: &str, src: &str, expected: &[&str]| -> String {
        let out = mink_driver::check_source(&format!("{label}.mink"), src);
        let codes: Vec<&str> = out
            .diagnostics
            .iter()
            .filter_map(|d| d.code.as_deref())
            .collect();
        assert_eq!(
            codes,
            expected,
            "`{label}` expected codes {expected:?}, got {codes:?}:\n{}",
            out.render_diagnostics_plain()
        );
        out.format_ast()
    };

    let c2_shell = r#"
        package main
        type Mark interface { type Tag }
        type NeedMark[T Mark] struct { V T }
        type CtTarget struct {}; type RtTarget struct {}; type CtVal struct {}
        impl Mark for CtTarget { type Tag = __CT__ }
        impl Mark for CtVal { type Tag = __CT__ }
        impl Mark for RtTarget { type Tag = int }
        impl Mark for int { type Tag = int }
        type Pair[A, B] struct { A A; B B }
        type Triple[A, B, C] struct { A A; B B; C C }
        type OkMark interface { type M }
        impl OkMark for Pair[int, int] { type M = RtTarget }
        impl OkMark for Pair[bool, bool] { type M = CtTarget }
        impl OkMark for Pair[int, bool] { type M = CtTarget }
        impl OkMark for Pair[bool, int] { type M = CtTarget }
        type OkOut[T OkMark] = T.M

        type Box0 struct {}; type BoxOk struct {}; type BoxBlk struct {}
        type BoxSup1 struct {}; type BoxSup2 struct {}; type BoxRt struct {}
        type BoxH1 struct {}; type BoxH2 struct {}; type BoxHC struct {}

        type Ct0 interface { type Out; type Chk }; type Rt0 interface { type Out }
        impl Ct0 for Box0 { type Out = CtTarget; type Chk = NeedMark[CtVal] }
        impl Rt0 for Box0 { type Out = RtTarget }

        type Blk interface { type Out; type G; type Chk }; type BlkFb interface { type Out; type G }
        impl Blk for BoxBlk { type Out = CtTarget; type G = bool; type Chk = NeedMark[Box0.Out] }
        impl BlkFb for BoxBlk { type Out = RtTarget; type G = int }
        fn GuardBlk(x BoxBlk.G) int { return x }

        type RtOk interface { type Out; type Chk }; type RtOkFb interface { type Out }
        impl RtOk for BoxOk { type Out = CtTarget; type Chk = NeedMark[Box0.Out] }
        impl RtOkFb for BoxOk { type Out = RtTarget }

        type RtSup1 interface { type X; type Chk }; type RtSup1Fb interface { type X }
        impl RtSup1 for BoxSup1 { type X = int; type Chk = NeedMark[BoxBlk.Out] }
        impl RtSup1Fb for BoxSup1 { type X = bool }

        type RtSup2 interface { type X; type Chk }; type RtSup2Fb interface { type X }
        impl RtSup2 for BoxSup2 { type X = int; type Chk = NeedMark[BoxBlk.Out] }
        impl RtSup2Fb for BoxSup2 { type X = bool }

        type HitchMap interface { type T }
        impl HitchMap for CtTarget { type T = int }
        impl HitchMap for RtTarget { type T = bool }
        type HMap[M HitchMap] = M.T

        type HitchClean interface { type Y; type Chk; fn BadHC(self) int }
        type RtHC interface { type Y }
        impl HitchClean for BoxHC { type Y = int; type Chk = NeedMark[BoxOk.Out]; fn BadHC(self) int { return "hc" } }
        impl RtHC for BoxHC { type Y = bool }
        fn UseHC(x BoxHC.Y) int { _ = x; return 0 }

        type PairEq interface { type R }
        impl PairEq for Pair[int, int] { type R = int }
        impl PairEq for Pair[bool, bool] { type R = int }
        impl PairEq for Pair[int, bool] { type R = bool }
        impl PairEq for Pair[bool, int] { type R = bool }
        type PairEqOut[T PairEq] = T.R

        type PairOrBad interface { type R }
        impl PairOrBad for Pair[int, int] { type R = int }
        impl PairOrBad for Pair[int, bool] { type R = bool }
        impl PairOrBad for Pair[bool, int] { type R = bool }
        impl PairOrBad for Pair[bool, bool] { type R = bool }
        type PairOrBadOut[T PairOrBad] = T.R

        type PairAndBad interface { type R }
        impl PairAndBad for Pair[int, int] { type R = int }
        impl PairAndBad for Pair[int, bool] { type R = int }
        impl PairAndBad for Pair[bool, int] { type R = int }
        impl PairAndBad for Pair[bool, bool] { type R = bool }
        type PairAndBadOut[T PairAndBad] = T.R

        type TripleEq interface { type R }
        impl TripleEq for Triple[int, int, int] { type R = int }
        impl TripleEq for Triple[bool, bool, bool] { type R = int }
        impl TripleEq for Triple[int, int, bool] { type R = bool }
        impl TripleEq for Triple[int, bool, int] { type R = bool }
        impl TripleEq for Triple[bool, int, int] { type R = bool }
        impl TripleEq for Triple[int, bool, bool] { type R = bool }
        impl TripleEq for Triple[bool, int, bool] { type R = bool }
        impl TripleEq for Triple[bool, bool, int] { type R = bool }
        type TripleEqOut[T TripleEq] = T.R
    "#;

    let rt_broken_block = r#"
        type RtBroken interface { type X; type Chk1; type Chk2; fn RtBad(self) int }
        type RtFallback interface { type X }
        impl RtBroken for BoxRt {
            type X = int
            type Chk1 = NeedMark[Box0.Out]
            type Chk2 = NeedMark[OkOut[Pair[BoxSup1.X, BoxSup2.X]]]
            fn RtBad(self) int { return "rt_err" }
        }
        impl RtFallback for BoxRt { type X = bool }
    "#;

    let hitch12_block = |with_h2: bool, gate: &str| -> String {
        let h2 = if with_h2 {
            r#"
            type Hitch2 interface { type Y; type Chk }; type RtH2 interface { type Y }
            impl Hitch2 for BoxH2 { type Y = HMap[Box0.Out]; type Chk = NeedMark[BoxOk.Out] }
            impl RtH2 for BoxH2 { type Y = int }
            "#
        } else {
            r#"
            type RtH2 interface { type Y }
            impl RtH2 for BoxH2 { type Y = int }
            "#
        };
        format!(
            r#"
            type Hitch1 interface {{ type Y; type Chk }}; type RtH1 interface {{ type Y }}
            impl Hitch1 for BoxH1 {{ type Y = HMap[Box0.Out]; type Chk = NeedMark[BoxOk.Out] }}
            impl RtH1 for BoxH1 {{ type Y = int }}
            {h2}
            fn UseH12(x {gate}[Pair[BoxH1.Y, BoxH2.Y]]) int {{ return x }}
            "#
        )
    };

    // 2A. ATK_17B2 (`UseH12` OR-noisy plateau + `RtHelp`) + 3 controls (`no_h2`, `no_rthelp`, `no_rtbroken`)
    {
        let build_17b2 = |with_rtbroken: bool, with_rthelp: bool, with_h2: bool| -> String {
            let rt_b = if with_rtbroken {
                rt_broken_block
            } else {
                "type RtFallback interface { type X }\nimpl RtFallback for BoxRt { type X = bool }"
            };
            let rh = if with_rthelp {
                r#"
                type BoxHelp struct {}
                type RtHelp interface { type X; type Chk }; type RtHelpFb interface { type X }
                impl RtHelp for BoxHelp { type X = int; type Chk = NeedMark[BoxBlk.Out] }
                impl RtHelpFb for BoxHelp { type X = bool }
                fn UsePair(x PairEqOut[Pair[BoxRt.X, BoxHelp.X]]) int { return x }
                "#
            } else {
                "fn UseRtB(x BoxRt.X) int { _ = x; return 0 }"
            };
            let h12 = hitch12_block(with_h2, "PairOrBadOut");
            format!(
                "{c2_shell}\n{h12}\n{rh}\n{rt_b}\nmacro Keep(x Ast) Ast {{ return x }}\nfn Run() int {{ return GuardBlk(Keep!(42)) }}"
            )
        };

        let ast_atk = check_codes(
            "atk_17b2_conj_noisy_h1h2_plus_rthelp",
            &build_17b2(true, true, true).replace("__CT__", "Ast"),
            &["E0206"],
        );
        assert!(
            ast_atk.contains("Impl RtBroken for BoxRt")
                && ast_atk.contains("Impl RtHelp for BoxHelp")
                && !ast_atk.contains("Impl Hitch1 for BoxH1")
                && !ast_atk.contains("Impl Hitch2 for BoxH2")
                && !ast_atk.contains("Impl HitchClean for BoxHC")
                && !ast_atk.contains("Impl Ct0 for Box0"),
            "ATK_17B2 must keep RtBroken + RtHelp and strip Hitch1/Hitch2/HitchClean:\n{ast_atk}"
        );

        let ast_noh2 = check_codes(
            "ctrl_17b2_no_h2",
            &build_17b2(true, true, false).replace("__CT__", "Ast"),
            &["E0206"],
        );
        assert!(
            ast_noh2.contains("Impl RtBroken for BoxRt")
                && ast_noh2.contains("Impl RtHelp for BoxHelp")
                && !ast_noh2.contains("Impl Hitch1 for BoxH1")
        );

        let ast_norh = check_codes(
            "ctrl_17b2_no_rthelp",
            &build_17b2(true, false, true).replace("__CT__", "Ast"),
            &["E0206"],
        );
        assert!(
            ast_norh.contains("Impl RtBroken for BoxRt")
                && !ast_norh.contains("Impl Hitch1 for BoxH1")
                && !ast_norh.contains("Impl Hitch2 for BoxH2")
        );

        let (v_nort, ast_nort) = run_jit(
            "ctrl_17b2_no_rtbroken",
            &build_17b2(false, true, true).replace("__CT__", "Ast"),
        );
        assert_eq!(v_nort, 42);
        assert!(
            !ast_nort.contains("Impl Hitch1 for BoxH1")
                && !ast_nort.contains("Impl Hitch2 for BoxH2")
                && !ast_nort.contains("Impl HitchClean for BoxHC")
        );
    }

    // 2B. ATK_18_conj2_rthelp12_plus_conj_noisy_h1h2 (OR-noisy & AND-noisy variants)
    for (label, gate) in [
        ("atk_18_conj2_rthelp12_or_noisy_h1h2", "PairOrBadOut"),
        ("atk_18_conj2_rthelp12_and_noisy_h1h2", "PairAndBadOut"),
    ] {
        let h12 = hitch12_block(true, gate);
        let src = format!(
            r#"
            {c2_shell}
            {h12}
            type BoxHelp1 struct {{}}; type BoxHelp2 struct {{}}
            type RtHelp1 interface {{ type X; type Chk }}; type RtHelp1Fb interface {{ type X }}
            impl RtHelp1 for BoxHelp1 {{ type X = int; type Chk = NeedMark[BoxBlk.Out] }}
            impl RtHelp1Fb for BoxHelp1 {{ type X = bool }}
            type RtHelp2 interface {{ type X; type Chk }}; type RtHelp2Fb interface {{ type X }}
            impl RtHelp2 for BoxHelp2 {{ type X = int; type Chk = NeedMark[BoxBlk.Out] }}
            impl RtHelp2Fb for BoxHelp2 {{ type X = bool }}
            {rt_broken_block}
            fn UseTriple(x TripleEqOut[Triple[BoxRt.X, BoxHelp1.X, BoxHelp2.X]]) int {{ return x }}
            macro Keep(x Ast) Ast {{ return x }}
            fn Run() int {{ return GuardBlk(Keep!(42)) }}
            "#
        );
        let ast = check_codes(label, &src.replace("__CT__", "Ast"), &["E0206"]);
        assert!(
            ast.contains("Impl RtBroken for BoxRt")
                && ast.contains("Impl RtHelp1 for BoxHelp1")
                && ast.contains("Impl RtHelp2 for BoxHelp2")
                && !ast.contains("Impl Hitch1 for BoxH1")
                && !ast.contains("Impl Hitch2 for BoxH2")
                && !ast.contains("Impl HitchClean for BoxHC")
                && !ast.contains("Impl Ct0 for Box0"),
            "`{label}` must restore conjunctive RtHelp1+RtHelp2 and strip Hitch1/Hitch2/HitchClean:\n{ast}"
        );
    }

    // 2C. ATK_18_chain2_rthelp_plus_conj_noisy_h1h2 (`RtHelpSup -> RtHelp` header chain)
    {
        let h12 = hitch12_block(true, "PairOrBadOut");
        let src = format!(
            r#"
            {c2_shell}
            {h12}
            type BoxHelpSup struct {{}}; type BoxHelp struct {{}}
            type RtHelpSup interface {{ type Out; type Chk }}; type RtHelpSupFb interface {{ type Out }}
            impl RtHelpSup for BoxHelpSup {{ type Out = RtTarget; type Chk = NeedMark[BoxBlk.Out] }}
            impl RtHelpSupFb for BoxHelpSup {{ type Out = CtTarget }}
            type RtHelp interface {{ type X; type Chk1; type Chk2 }}; type RtHelpFb interface {{ type X }}
            impl RtHelp for BoxHelp {{ type X = int; type Chk1 = NeedMark[BoxBlk.Out]; type Chk2 = NeedMark[BoxHelpSup.Out] }}
            impl RtHelpFb for BoxHelp {{ type X = bool }}
            {rt_broken_block}
            fn UsePair(x PairEqOut[Pair[BoxRt.X, BoxHelp.X]]) int {{ return x }}
            macro Keep(x Ast) Ast {{ return x }}
            fn Run() int {{ return GuardBlk(Keep!(42)) }}
            "#
        );
        let ast = check_codes(
            "atk_18_chain2_rthelp_plus_conj_noisy_h1h2",
            &src.replace("__CT__", "Ast"),
            &["E0206"],
        );
        assert!(
            ast.contains("Impl RtBroken for BoxRt")
                && ast.contains("Impl RtHelpSup for BoxHelpSup")
                && ast.contains("Impl RtHelp for BoxHelp")
                && !ast.contains("Impl Hitch1 for BoxH1")
                && !ast.contains("Impl Hitch2 for BoxH2")
                && !ast.contains("Impl HitchClean for BoxHC")
                && !ast.contains("Impl Ct0 for Box0"),
            "ATK_18_chain2_rthelp must restore chained RtHelpSup+RtHelp and strip Hitch1/Hitch2/HitchClean:\n{ast}"
        );
    }
}

/// M4a Iter 18 Group 3 (`ITER17-CHAL2-DEFECT-1` — Static Header Relevance Cone & Unified Conflict-Free Superset Masking):
/// - `ATK_17A1` (`CtOne` + `IH1 <-> CtW1` + `IH2` + `BadIso1`, `IH1`-first, `CtW1`-first, same-box).
/// - `ATK_17A2` (`W1 <-> W2` zero-`CtOne` + `IH1 <-> CtW1` + `IH2` + `BadIso1`).
/// - `CTRL_17A3_qpool8`, `ATK_17A3_qpool9`, `ATK_18A_qpool16_12qhelp_first`, `ATK_18A_25_qhelps_3_badiso`,
///   `ATK_18A_mixed_2badiso_6qhelp`.
/// - `ATK_18_nonquiet_badiso_w1w2` (non-quiet `Bad1` poisoning `DummyInSnap` + `IH1 — CtW1 — Bad1`).
/// - `ATK_18_ctdecoy_plus_suba1_rlen2` (`r_len == 2`: size-1 residual subset probe).
/// - `ATK_18_2cyc_half_ok_plus_badiso` (partial-OK fallthrough into `probe_residual_pool`).
#[test]
fn regression_m4a_iter18_final_lock_group3_phase2_relevance_and_masking() {
    let run_jit = |label: &str, src: &str| -> (i64, String) {
        let mut out = mink_driver::check_source(&format!("{label}.mink"), src);
        assert!(
            !out.has_errors(),
            "`{label}` expected 0 errors, got:\n{}",
            out.render_diagnostics_plain()
        );
        let ast = out.format_ast();
        let jit = out
            .compile_jit()
            .unwrap_or_else(|| panic!("`{label}` JIT failed"));
        (jit.call_i64("Run"), ast)
    };

    let base_preamble = r#"
        package main
        type Mark interface { type Tag }
        type NeedMark[T Mark] struct { V T }
        type CtTarget struct {}; type RtTarget struct {}; type CtVal struct {}
        impl Mark for CtTarget { type Tag = __CT__ }
        impl Mark for CtVal { type Tag = __CT__ }
        impl Mark for RtTarget { type Tag = int }
        impl Mark for int { type Tag = int }
        type Pair[A, B] struct { A A; B B }
        type OkMark interface { type M }
        impl OkMark for Pair[int, int] { type M = RtTarget }
        impl OkMark for Pair[bool, bool] { type M = CtTarget }
        impl OkMark for Pair[int, bool] { type M = CtTarget }
        impl OkMark for Pair[bool, int] { type M = CtTarget }
        type OkOut[T OkMark] = T.M
    "#;

    let build_src_block = |use_w1w2: bool| -> &'static str {
        if use_w1w2 {
            r#"
            type BoxOne struct {}; type BoxW2 struct {}
            type W1 interface { type Out; type Chk }; type RtW1 interface { type Out }
            type W2 interface { type Out; type Chk }; type RtW2 interface { type Out }
            impl W1 for BoxOne { type Out = CtTarget; type Chk = NeedMark[BoxW2.Out] }
            impl RtW1 for BoxOne { type Out = RtTarget }
            impl W2 for BoxW2 { type Out = CtTarget; type Chk = NeedMark[BoxOne.Out] }
            impl RtW2 for BoxW2 { type Out = RtTarget }
            "#
        } else {
            r#"
            type BoxOne struct {}
            type CtOne interface { type Out; type Chk }; type RtOne interface { type Out }
            impl CtOne for BoxOne { type Out = CtTarget; type Chk = NeedMark[CtVal] }
            impl RtOne for BoxOne { type Out = RtTarget }
            "#
        }
    };

    let build_17a = |use_w1w2: bool,
                     with_ctw1: bool,
                     ctw1_first: bool,
                     same_box_ctw1: bool,
                     bad_count: usize,
                     qhelp_count: usize,
                     qhelp_first: bool|
     -> String {
        let src_block = build_src_block(use_w1w2);
        let h1_block = if with_ctw1 {
            let (w_box, w_chk_box) = if same_box_ctw1 {
                ("BoxH1", "BoxH1")
            } else {
                ("BoxW1", "BoxW1")
            };
            let box_decl = if same_box_ctw1 {
                "type BoxH1 struct {}"
            } else {
                "type BoxH1 struct {}; type BoxW1 struct {}"
            };
            let ih1 = format!(
                r#"
                type IH1 interface {{ type X; type Y; type Chk; type ChkO }}; type RH1 interface {{ type X; type Y }}
                impl IH1 for BoxH1 {{ type X = int; type Y = CtVal; type Chk = NeedMark[{w_chk_box}.Out]; type ChkO = NeedMark[BoxOne.Out] }}
                impl RH1 for BoxH1 {{ type X = bool; type Y = int }}
                "#
            );
            let ctw1 = format!(
                r#"
                type CtW1 interface {{ type Out; type Chk; type ChkO }}; type RtW1H interface {{ type Out }}
                impl CtW1 for {w_box} {{ type Out = CtTarget; type Chk = NeedMark[BoxH1.Y]; type ChkO = NeedMark[BoxOne.Out] }}
                impl RtW1H for {w_box} {{ type Out = RtTarget }}
                "#
            );
            if ctw1_first {
                format!("{box_decl}\n{ctw1}\n{ih1}")
            } else {
                format!("{box_decl}\n{ih1}\n{ctw1}")
            }
        } else {
            r#"
            type BoxH1 struct {}
            type IH1 interface { type X; type Chk }; type RH1 interface { type X }
            impl IH1 for BoxH1 { type X = int; type Chk = NeedMark[BoxOne.Out] }
            impl RH1 for BoxH1 { type X = bool }
            "#
            .to_string()
        };
        let mut qhelps = String::new();
        for q in 1..=qhelp_count {
            qhelps.push_str(&format!(
                r#"
                type BoxQ{q} struct {{}}
                type QHelp{q} interface {{ type X; type Out; type Chk }}; type RQH{q} interface {{ type X; type Out }}
                impl QHelp{q} for BoxQ{q} {{ type X = int; type Out = RtTarget; type Chk = NeedMark[BoxOne.Out] }}
                impl RQH{q} for BoxQ{q} {{ type X = bool; type Out = CtTarget }}
                "#
            ));
        }
        let mut bad_decls = String::new();
        let mut bad_if = String::new();
        let mut bad_binds = String::new();
        for k in 1..=bad_count {
            bad_decls.push_str(&format!(
                r#"
                type BoxBad{k} struct {{}}
                type BadIso{k} interface {{ type Out; type Chk }}; type RtBad{k} interface {{ type Out }}
                impl BadIso{k} for BoxBad{k} {{ type Out = CtTarget; type Chk = NeedMark[BoxOne.Out] }}
                impl RtBad{k} for BoxBad{k} {{ type Out = RtTarget }}
                "#
            ));
            bad_if.push_str(&format!("; type ChkB{k}"));
            bad_binds.push_str(&format!("type ChkB{k} = NeedMark[BoxBad{k}.Out]; "));
        }
        let (q_before, q_after) = if qhelp_first {
            (qhelps.as_str(), "")
        } else {
            ("", qhelps.as_str())
        };
        format!(
            r#"
            {base_preamble}
            {src_block}
            {q_before}
            {h1_block}
            type BoxH2 struct {{}}; type BoxS1 struct {{}}
            type IH2 interface {{ type X; type Chk }}; type RH2 interface {{ type X }}
            impl IH2 for BoxH2 {{ type X = int; type Chk = NeedMark[BoxOne.Out] }}
            impl RH2 for BoxH2 {{ type X = bool }}
            {bad_decls}
            {q_after}
            type SubA1 interface {{ type X; type ChkH; type ChkOne {bad_if} }}
            type SubB1 interface {{ type X }}
            impl SubA1 for BoxS1 {{
                type X = int
                type ChkH = NeedMark[OkOut[Pair[BoxH1.X, BoxH2.X]]]
                type ChkOne = NeedMark[BoxOne.Out]
                {bad_binds}
            }}
            impl SubB1 for BoxS1 {{ type X = bool }}
            fn UseS1(x BoxS1.X) int {{ return x }}
            macro Keep(x Ast) Ast {{ return x }}
            fn Run() int {{ return UseS1(Keep!(42)) }}
            "#
        )
    };

    // 3A. ATK_17A1, ATK_17A2, CTRL_17A3_qpool8, ATK_17A3_qpool9, ATK_18A_qpool16_12qhelp_first,
    //     ATK_18A_25_qhelps_3_badiso, ATK_18A_mixed_2badiso_6qhelp
    for (label, use_w1w2, with_ctw1, ctw1_first, same_box, bad_cnt, q_cnt, q_first) in [
        ("atk_17a1_ih1_first", false, true, false, false, 1, 0, false),
        ("atk_17a1_ctw1_first", false, true, true, false, 1, 0, false),
        ("atk_17a1_same_box", false, true, true, true, 1, 0, false),
        ("atk_17a2_w1w2_badiso", true, true, true, false, 1, 0, false),
        ("ctrl_17a3_qpool8", false, false, false, false, 1, 5, false),
        ("atk_17a3_qpool9", false, false, false, false, 1, 6, false),
        (
            "atk_18a_qpool16_12qhelp_first",
            false,
            false,
            false,
            false,
            2,
            12,
            true,
        ),
        (
            "atk_18a_25_qhelps_3_badiso",
            false,
            false,
            false,
            false,
            3,
            25,
            true,
        ),
        (
            "atk_18a_mixed_2badiso_6qhelp",
            false,
            true,
            true,
            false,
            2,
            6,
            true,
        ),
    ] {
        let tmpl = build_17a(
            use_w1w2, with_ctw1, ctw1_first, same_box, bad_cnt, q_cnt, q_first,
        );
        let (vc, _) = run_jit(&format!("{label}_ctrl"), &tmpl.replace("__CT__", "int"));
        assert_eq!(vc, 42);
        let (vm, ast_m) = run_jit(&format!("{label}_macro"), &tmpl.replace("__CT__", "Ast"));
        assert_eq!(vm, 42);
        assert!(
            ast_m.contains("Impl SubA1 for BoxS1")
                && ast_m.contains("Impl IH1 for BoxH1")
                && ast_m.contains("Impl IH2 for BoxH2")
                && (!with_ctw1 || !ast_m.contains("Impl CtW1"))
                && if use_w1w2 {
                    !ast_m.contains("Impl W1 for BoxOne")
                } else {
                    !ast_m.contains("Impl CtOne for BoxOne")
                },
            "`{label}` must keep SubA1 + IH1 + IH2 and strip CtW1/poison source:\n{ast_m}"
        );
        for k in 1..=bad_cnt {
            assert!(
                !ast_m.contains(&format!("Impl BadIso{k} for BoxBad{k}")),
                "`{label}` must strip BadIso{k}:\n{ast_m}"
            );
        }
    }

    // 3B. ATK_18_nonquiet_badiso_w1w2: non-quiet `Bad1` poisoning `DummyInSnap` AND `SubA1`
    {
        let src_w = build_src_block(true);
        let tmpl = format!(
            r#"
            {base_preamble}
            {src_w}
            type BoxH1 struct {{}}; type BoxW1 struct {{}}; type BoxH2 struct {{}}
            type BoxBad1 struct {{}}; type BoxDum struct {{}}; type BoxS1 struct {{}}
            type CtW1 interface {{ type Out; type Chk; type ChkO }}; type RtW1H interface {{ type Out }}
            impl CtW1 for BoxW1 {{ type Out = CtTarget; type Chk = NeedMark[BoxH1.Y]; type ChkO = NeedMark[BoxOne.Out] }}
            impl RtW1H for BoxW1 {{ type Out = RtTarget }}
            type IH1 interface {{ type X; type Y; type Chk; type ChkO }}; type RH1 interface {{ type X; type Y }}
            impl IH1 for BoxH1 {{ type X = int; type Y = CtVal; type Chk = NeedMark[BoxW1.Out]; type ChkO = NeedMark[BoxOne.Out] }}
            impl RH1 for BoxH1 {{ type X = bool; type Y = int }}
            type IH2 interface {{ type X; type Chk }}; type RH2 interface {{ type X }}
            impl IH2 for BoxH2 {{ type X = int; type Chk = NeedMark[BoxOne.Out] }}
            impl RH2 for BoxH2 {{ type X = bool }}
            type Bad1 interface {{ type Out; type Chk }}; type RtBad1 interface {{ type Out }}
            impl Bad1 for BoxBad1 {{ type Out = CtTarget; type Chk = NeedMark[BoxOne.Out] }}
            impl RtBad1 for BoxBad1 {{ type Out = RtTarget }}
            type DummyInSnap interface {{ type X; type Chk1; type Chk2 }}; type RtDum interface {{ type X }}
            impl DummyInSnap for BoxDum {{ type X = int; type Chk1 = NeedMark[BoxOne.Out]; type Chk2 = NeedMark[BoxBad1.Out] }}
            impl RtDum for BoxDum {{ type X = bool }}
            type SubA1 interface {{ type X; type ChkH; type ChkOne; type ChkB }}
            type SubB1 interface {{ type X }}
            impl SubA1 for BoxS1 {{
                type X = int
                type ChkH = NeedMark[OkOut[Pair[BoxH1.X, BoxH2.X]]]
                type ChkOne = NeedMark[BoxOne.Out]
                type ChkB = NeedMark[BoxBad1.Out]
            }}
            impl SubB1 for BoxS1 {{ type X = bool }}
            fn UseS1(x BoxS1.X) int {{ return x }}
            macro Keep(x Ast) Ast {{ return x }}
            fn Run() int {{ return UseS1(Keep!(42)) }}
            "#
        );
        let (vc, _) = run_jit(
            "atk_18_nonquiet_badiso_w1w2_ctrl",
            &tmpl.replace("__CT__", "int"),
        );
        assert_eq!(vc, 42);
        let (vm, ast_m) = run_jit(
            "atk_18_nonquiet_badiso_w1w2_macro",
            &tmpl.replace("__CT__", "Ast"),
        );
        assert_eq!(vm, 42);
        assert!(
            ast_m.contains("Impl SubA1 for BoxS1")
                && ast_m.contains("Impl IH1 for BoxH1")
                && ast_m.contains("Impl IH2 for BoxH2")
                && !ast_m.contains("Impl Bad1 for BoxBad1")
                && !ast_m.contains("Impl CtW1 for BoxW1")
                && !ast_m.contains("Impl W1 for BoxOne"),
            "ATK_18_nonquiet_badiso_w1w2 must keep SubA1 + IH1 + IH2 and strip Bad1/CtW1/W1:\n{ast_m}"
        );
    }

    // 3C. ATK_18_ctdecoy_plus_suba1_rlen2 (`live = [CtDecoy, SubA1]`, `r_len == 2`)
    {
        let src_w = build_src_block(true);
        let tmpl = format!(
            r#"
            {base_preamble}
            {src_w}
            type BoxH1 struct {{}}; type BoxH2 struct {{}}; type BoxBad1 struct {{}}
            type BoxDecoy struct {{}}; type BoxS1 struct {{}}
            type IH1 interface {{ type X; type Chk }}; type RH1 interface {{ type X }}
            impl IH1 for BoxH1 {{ type X = int; type Chk = NeedMark[BoxOne.Out] }}
            impl RH1 for BoxH1 {{ type X = bool }}
            type IH2 interface {{ type X; type Chk }}; type RH2 interface {{ type X }}
            impl IH2 for BoxH2 {{ type X = int; type Chk = NeedMark[BoxOne.Out] }}
            impl RH2 for BoxH2 {{ type X = bool }}
            type BadIso1 interface {{ type Out; type Chk }}; type RtBad1 interface {{ type Out }}
            impl BadIso1 for BoxBad1 {{ type Out = CtTarget; type Chk = NeedMark[BoxOne.Out] }}
            impl RtBad1 for BoxBad1 {{ type Out = RtTarget }}
            type CtDecoy interface {{ type Out; type ChkO; type ChkS }}; type RtDecoy interface {{ type Out }}
            impl CtDecoy for BoxDecoy {{ type Out = CtTarget; type ChkO = NeedMark[BoxOne.Out]; type ChkS = NeedMark[BoxS1.Z] }}
            impl RtDecoy for BoxDecoy {{ type Out = RtTarget }}
            type SubA1 interface {{ type X; type Z; type ChkH; type ChkOne; type ChkB; type ChkD }}
            type SubB1 interface {{ type X; type Z }}
            impl SubA1 for BoxS1 {{
                type X = int; type Z = int
                type ChkH = NeedMark[OkOut[Pair[BoxH1.X, BoxH2.X]]]
                type ChkOne = NeedMark[BoxOne.Out]
                type ChkB = NeedMark[BoxBad1.Out]
                type ChkD = NeedMark[BoxDecoy.Out]
            }}
            impl SubB1 for BoxS1 {{ type X = bool; type Z = CtVal }}
            fn UseS1(x BoxS1.X) int {{ return x }}
            macro Keep(x Ast) Ast {{ return x }}
            fn Run() int {{ return UseS1(Keep!(42)) }}
            "#
        );
        let (vc, _) = run_jit("atk_18_ctdecoy_rlen2_ctrl", &tmpl.replace("__CT__", "int"));
        assert_eq!(vc, 42);
        let (vm, ast_m) = run_jit("atk_18_ctdecoy_rlen2_macro", &tmpl.replace("__CT__", "Ast"));
        assert_eq!(vm, 42);
        assert!(
            ast_m.contains("Impl SubA1 for BoxS1")
                && ast_m.contains("Impl IH1 for BoxH1")
                && ast_m.contains("Impl IH2 for BoxH2")
                && !ast_m.contains("Impl CtDecoy for BoxDecoy")
                && !ast_m.contains("Impl BadIso1 for BoxBad1"),
            "ATK_18_ctdecoy_plus_suba1_rlen2 must keep SubA1 + IH1 + IH2 and strip CtDecoy/BadIso1:\n{ast_m}"
        );
    }

    // 3D. ATK_18_2cyc_half_ok_plus_badiso (partial-OK fallthrough: SubA1 OK in sub, SubA2 needs IH1+IH2 & poisoned by BadIso1)
    {
        let src_c = build_src_block(false);
        let tmpl = format!(
            r#"
            {base_preamble}
            {src_c}
            type BoxH1 struct {{}}; type BoxH2 struct {{}}; type BoxBad1 struct {{}}
            type BoxC1 struct {{}}; type BoxC2 struct {{}}
            type IH1 interface {{ type X; type Chk }}; type RH1 interface {{ type X }}
            impl IH1 for BoxH1 {{ type X = int; type Chk = NeedMark[BoxOne.Out] }}
            impl RH1 for BoxH1 {{ type X = bool }}
            type IH2 interface {{ type X; type Chk }}; type RH2 interface {{ type X }}
            impl IH2 for BoxH2 {{ type X = int; type Chk = NeedMark[BoxOne.Out] }}
            impl RH2 for BoxH2 {{ type X = bool }}
            type BadIso1 interface {{ type Out; type Chk }}; type RtBad1 interface {{ type Out }}
            impl BadIso1 for BoxBad1 {{ type Out = CtTarget; type Chk = NeedMark[BoxOne.Out] }}
            impl RtBad1 for BoxBad1 {{ type Out = RtTarget }}
            type SubA1 interface {{ type X; type Z; type ChkO; type Peer }}; type SubB1 interface {{ type X; type Z }}
            impl SubA1 for BoxC1 {{ type X = int; type Z = int; type ChkO = NeedMark[BoxOne.Out]; type Peer = NeedMark[BoxC2.Z] }}
            impl SubB1 for BoxC1 {{ type X = bool; type Z = CtVal }}
            type SubA2 interface {{ type Z; type ChkO; type Peer; type ChkH; type ChkB }}; type SubB2 interface {{ type Z }}
            impl SubA2 for BoxC2 {{
                type Z = int
                type ChkO = NeedMark[BoxOne.Out]
                type Peer = NeedMark[BoxC1.Z]
                type ChkH = NeedMark[OkOut[Pair[BoxH1.X, BoxH2.X]]]
                type ChkB = NeedMark[BoxBad1.Out]
            }}
            impl SubB2 for BoxC2 {{ type Z = CtVal }}
            fn Use1(x BoxC1.X) int {{ return x }}
            macro Keep(x Ast) Ast {{ return x }}
            fn Run() int {{ return Use1(Keep!(42)) }}
            "#
        );
        let (vc, _) = run_jit("atk_18_2cyc_half_ok_ctrl", &tmpl.replace("__CT__", "int"));
        assert_eq!(vc, 42);
        let (vm, ast_m) = run_jit("atk_18_2cyc_half_ok_macro", &tmpl.replace("__CT__", "Ast"));
        assert_eq!(vm, 42);
        assert!(
            ast_m.contains("Impl SubA1 for BoxC1")
                && ast_m.contains("Impl SubA2 for BoxC2")
                && ast_m.contains("Impl IH1 for BoxH1")
                && ast_m.contains("Impl IH2 for BoxH2")
                && !ast_m.contains("Impl BadIso1 for BoxBad1")
                && !ast_m.contains("Impl CtOne for BoxOne"),
            "ATK_18_2cyc_half_ok_plus_badiso must keep SubA1..2 + IH1..2 and strip BadIso1/CtOne:\n{ast_m}"
        );
    }
}

/// M4a Iter 18 Group 4 (`ITER17-CHAL2-DEFECT-4` — Cliff-Free 5-Cycle Mixed-Order Helper Expansion):
/// - `ATK_17C_5cyc_mixed_101` (`CtDecoy` + 5-cycle + `[1,0,1]` separate-box & same-box, plus `[0,0,0]`, `[1,1,1]`,
///   4-cycle `[1,0,1]`, 4 same-box pairs `[1,0,1,0]` + `BadIso1`, and `__CT__ = int` controls).
/// - `ATK_18C_8ctone_decoy_5cyc_010` (`8` `CtOne`s + `CtDecoy` + 5-cycle + `[0,1,0]`).
#[test]
fn regression_m4a_iter18_final_lock_group4_phase2_5cycle_mixed_order() {
    let run_jit = |label: &str, src: &str| -> (i64, String) {
        let mut out = mink_driver::check_source(&format!("{label}.mink"), src);
        assert!(
            !out.has_errors(),
            "`{label}` expected 0 errors, got:\n{}",
            out.render_diagnostics_plain()
        );
        let ast = out.format_ast();
        let jit = out
            .compile_jit()
            .unwrap_or_else(|| panic!("`{label}` JIT failed"));
        (jit.call_i64("Run"), ast)
    };

    let base_preamble = r#"
        package main
        type Mark interface { type Tag }
        type NeedMark[T Mark] struct { V T }
        type CtTarget struct {}; type RtTarget struct {}; type CtVal struct {}
        impl Mark for CtTarget { type Tag = __CT__ }
        impl Mark for CtVal { type Tag = __CT__ }
        impl Mark for RtTarget { type Tag = int }
        impl Mark for int { type Tag = int }
        type Pair[A, B] struct { A A; B B }
        type GateInt interface { type G }
        impl GateInt for Pair[int, int] { type G = int }
        impl GateInt for Pair[int, CtVal] { type G = CtVal }
        impl GateInt for Pair[CtVal, int] { type G = CtVal }
        impl GateInt for Pair[CtVal, CtVal] { type G = CtVal }
        type GateIntOut[T GateInt] = T.G
        type NeedGate[T GateInt] = NeedMark[T.G]
    "#;

    let build_cyc = |cyc_len: usize,
                     ctone_count: usize,
                     order: &[bool],
                     same_box: bool,
                     with_decoy: bool,
                     with_badiso: bool|
     -> String {
        let mut ctones = String::new();
        let mut chko_if = String::new();
        let mut chko_binds = String::new();
        for o in 1..=ctone_count {
            ctones.push_str(&format!(
                r#"
                type BoxOne{o} struct {{}}
                type CtOne{o} interface {{ type Out; type Chk }}; type RtOne{o} interface {{ type Out }}
                impl CtOne{o} for BoxOne{o} {{ type Out = CtTarget; type Chk = NeedMark[CtVal] }}
                impl RtOne{o} for BoxOne{o} {{ type Out = RtTarget }}
                "#
            ));
            chko_if.push_str(&format!("; type ChkO{o}"));
            chko_binds.push_str(&format!("type ChkO{o} = NeedMark[BoxOne{o}.Out]; "));
        }
        let mut helpers = String::new();
        for (idx, &ctw_first) in order.iter().enumerate() {
            let k = 6 + idx;
            let (w_box, chk_box, box_decl) = if same_box {
                (
                    format!("BoxH{k}"),
                    format!("BoxH{k}"),
                    format!("type BoxH{k} struct {{}}"),
                )
            } else {
                (
                    format!("BoxW{k}"),
                    format!("BoxW{k}"),
                    format!("type BoxW{k} struct {{}}; type BoxH{k} struct {{}}"),
                )
            };
            let ctw = format!(
                r#"
                type CtW{k} interface {{ type Out; type Chk }}; type RtW{k} interface {{ type Out }}
                impl CtW{k} for {w_box} {{ type Out = CtTarget; type Chk = NeedMark[BoxH{k}.Y] }}
                impl RtW{k} for {w_box} {{ type Out = RtTarget }}
                "#
            );
            let sub = format!(
                r#"
                type SubA{k} interface {{ type Z; type Y; type Chk }}; type SubB{k} interface {{ type Z; type Y }}
                impl SubA{k} for BoxH{k} {{ type Z = int; type Y = CtVal; type Chk = NeedMark[{chk_box}.Out] }}
                impl SubB{k} for BoxH{k} {{ type Z = CtVal; type Y = int }}
                "#
            );
            if ctw_first {
                helpers.push_str(&format!("{box_decl}\n{ctw}\n{sub}\n"));
            } else {
                helpers.push_str(&format!("{box_decl}\n{sub}\n{ctw}\n"));
            }
        }
        let gate_expr = match order.len() {
            3 => "Pair[GateIntOut[Pair[BoxH6.Z, BoxH7.Z]], BoxH8.Z]",
            4 => "Pair[GateIntOut[Pair[BoxH6.Z, BoxH7.Z]], GateIntOut[Pair[BoxH8.Z, BoxH9.Z]]]",
            _ => "Pair[BoxH6.Z, BoxH7.Z]",
        };
        let (decoy_block, dec_if, dec_bind) = if with_decoy {
            (
                r#"
                type BoxDecoy struct {}
                type CtDecoy interface { type Out; type ChkO; type ChkC }; type RtDecoy interface { type Out }
                impl CtDecoy for BoxDecoy { type Out = CtTarget; type ChkO = NeedMark[BoxOne1.Out]; type ChkC = NeedMark[BoxC1.Z] }
                impl RtDecoy for BoxDecoy { type Out = RtTarget }
                "#,
                "; type ChkD",
                "type ChkD = NeedMark[BoxDecoy.Out];",
            )
        } else {
            ("", "", "")
        };
        let (bad_block, bad_if, bad_bind) = if with_badiso {
            (
                r#"
                type BoxBad1 struct {}
                type BadIso1 interface { type Out; type Chk }; type RtBad1 interface { type Out }
                impl BadIso1 for BoxBad1 { type Out = CtTarget; type Chk = NeedMark[BoxOne1.Out] }
                impl RtBad1 for BoxBad1 { type Out = RtTarget }
                "#,
                "; type ChkB",
                "type ChkB = NeedMark[BoxBad1.Out];",
            )
        } else {
            ("", "", "")
        };
        let mut cyc_boxes = String::new();
        let mut cyc_rest = String::new();
        for i in 1..=cyc_len {
            cyc_boxes.push_str(&format!("type BoxC{i} struct {{}}; "));
            if i >= 2 {
                let next = if i == cyc_len { 1 } else { i + 1 };
                cyc_rest.push_str(&format!(
                    r#"
                    type SubA{i} interface {{ type Z; type ChkO; type Peer }}; type SubB{i} interface {{ type Z }}
                    impl SubA{i} for BoxC{i} {{ type Z = int; type ChkO = NeedMark[BoxOne1.Out]; type Peer = NeedMark[BoxC{next}.Z] }}
                    impl SubB{i} for BoxC{i} {{ type Z = CtVal }}
                    "#
                ));
            }
        }
        format!(
            r#"
            {base_preamble}
            {ctones}
            {helpers}
            {bad_block}
            {decoy_block}
            {cyc_boxes}
            type SubA1 interface {{ type X; type Z; type Peer; type ChkH {chko_if} {dec_if} {bad_if} }}
            type SubB1 interface {{ type X; type Z }}
            impl SubA1 for BoxC1 {{
                type X = int; type Z = int
                type Peer = NeedMark[BoxC2.Z]
                type ChkH = NeedGate[{gate_expr}]
                {chko_binds}
                {dec_bind}
                {bad_bind}
            }}
            impl SubB1 for BoxC1 {{ type X = bool; type Z = CtVal }}
            {cyc_rest}
            fn UseC(x BoxC1.X) int {{ return x }}
            macro Keep(x Ast) Ast {{ return x }}
            fn Run() int {{ return UseC(Keep!(42)) }}
            "#
        )
    };

    type CycCase<'a> = (&'a str, usize, usize, &'a [bool], bool, bool, bool);
    let cases: &[CycCase<'_>] = &[
        (
            "atk_17c_5cyc_mixed_101_sep",
            5,
            1,
            &[true, false, true],
            false,
            true,
            false,
        ),
        (
            "atk_17c_5cyc_mixed_101_samebox",
            5,
            1,
            &[true, false, true],
            true,
            true,
            false,
        ),
        (
            "ctrl_17c_5cyc_000",
            5,
            1,
            &[false, false, false],
            false,
            true,
            false,
        ),
        (
            "ctrl_17c_5cyc_111",
            5,
            1,
            &[true, true, true],
            false,
            true,
            false,
        ),
        (
            "ctrl_17c_4cyc_101",
            4,
            1,
            &[true, false, true],
            false,
            true,
            false,
        ),
        (
            "atk_18c_5cyc_4samebox_1010_badiso",
            5,
            1,
            &[true, false, true, false],
            true,
            true,
            true,
        ),
        (
            "atk_18c_8ctone_decoy_5cyc_010",
            5,
            8,
            &[false, true, false],
            false,
            true,
            false,
        ),
    ];

    for &(label, cyc_len, ctone_cnt, order, same_box, with_decoy, with_badiso) in cases {
        let tmpl = build_cyc(cyc_len, ctone_cnt, order, same_box, with_decoy, with_badiso);
        let (vc, _) = run_jit(&format!("{label}_ctrl"), &tmpl.replace("__CT__", "int"));
        assert_eq!(vc, 42);
        let (vm, ast_m) = run_jit(&format!("{label}_macro"), &tmpl.replace("__CT__", "Ast"));
        assert_eq!(vm, 42);
        for i in 1..=cyc_len {
            assert!(
                ast_m.contains(&format!("Impl SubA{i} for BoxC{i}")),
                "`{label}` must keep SubA{i}:\n{ast_m}"
            );
        }
        for idx in 0..order.len() {
            let k = 6 + idx;
            assert!(
                ast_m.contains(&format!("Impl SubA{k} for BoxH{k}"))
                    && !ast_m.contains(&format!("Impl CtW{k}")),
                "`{label}` must keep SubA{k} and strip CtW{k}:\n{ast_m}"
            );
        }
        for o in 1..=ctone_cnt {
            assert!(
                !ast_m.contains(&format!("Impl CtOne{o} for BoxOne{o}")),
                "`{label}` must strip CtOne{o}:\n{ast_m}"
            );
        }
        if with_decoy {
            assert!(
                !ast_m.contains("Impl CtDecoy for BoxDecoy"),
                "`{label}` must strip CtDecoy:\n{ast_m}"
            );
        }
        if with_badiso {
            assert!(
                !ast_m.contains("Impl BadIso1 for BoxBad1"),
                "`{label}` must strip BadIso1:\n{ast_m}"
            );
        }
    }
}

/// M4a Iter 19 — `REV2-ITER18-F1`: Least-fixpoint `relevant_compat` determinism & order-symmetry.
/// Exercises BOTH binding orders (`IH2`-first vs `IH1`-first) AND two trait-impl methods with
/// `[A1(1)]int` / `[A2(1)]int` `HeaderConstDep::TypeAlias` deps (which enter `headers.rs:120`
/// `HashMap` in random SipHash order), verifying identical stripped decl sets and `Ok(42)`!
#[test]
fn regression_m4a_iter19_f1_relevant_compat_fixpoint_determinism() {
    let run_jit = |label: &str, src: &str| -> (i64, String) {
        let mut out = mink_driver::check_source(&format!("{label}.mink"), src);
        assert!(
            !out.has_errors(),
            "`{label}` expected 0 errors, got:\n{}",
            out.render_diagnostics_plain()
        );
        let ast = out.format_ast();
        let jit = out
            .compile_jit()
            .unwrap_or_else(|| panic!("`{label}` JIT failed"));
        (jit.call_i64("Run"), ast)
    };

    let build_f1 = |ih2_first: bool, use_const_deps: bool| -> String {
        let mut qhelps = String::new();
        for q in 1..=14 {
            qhelps.push_str(&format!(
                r#"
                type BoxQ{q} struct {{}}
                type QHelp{q} interface {{ type X; type Y; type Out; type Chk }}; type RQH{q} interface {{ type X; type Y; type Out }}
                impl QHelp{q} for BoxQ{q} {{ type X = int; type Y = int; type Out = RtTarget; type Chk = NeedMark[BoxOne.Out] }}
                impl RQH{q} for BoxQ{q} {{ type X = bool; type Y = bool; type Out = CtTarget }}
                fn UseQ{q}(x BoxQ{q}.X) int {{ _ = x; return 0 }}
                "#
            ));
        }
        let (sub_iface_extra, sub_impl_extra) = if use_const_deps {
            (
                "fn M1(self, a [A1(C1)]int) int; fn M2(self, b [A2(C2)]int) int",
                "fn M1(self, a [A1(C1)]int) int { _ = self; _ = a; return 0 }\nfn M2(self, b [A2(C2)]int) int { _ = self; _ = b; return 0 }",
            )
        } else if ih2_first {
            ("type B2; type B1", "type B2 = BoxH2.K; type B1 = BoxH1.X")
        } else {
            ("type B1; type B2", "type B1 = BoxH1.X; type B2 = BoxH2.K")
        };
        let (ih1_decl, ih2_decl) = (
            r#"
            type IH1 interface { type X; type ChkF; type ChkO }; type RH1 interface { type X }
            impl IH1 for BoxH1 { type X = int; type ChkF = NeedFoo[BoxH2.Y]; type ChkO = NeedMark[BoxOne.Out] }
            impl RH1 for BoxH1 { type X = bool }
            "#,
            r#"
            type IH2 interface { type K; type Y; type ChkO }; type RH2 interface { type K; type Y }
            impl IH2 for BoxH2 { type K = int; type Y = MyBox; type ChkO = NeedMark[BoxOne.Out] }
            impl RH2 for BoxH2 { type K = int; type Y = int }
            "#,
        );
        let helpers_order = if ih2_first {
            format!("{ih2_decl}\n{ih1_decl}")
        } else {
            format!("{ih1_decl}\n{ih2_decl}")
        };
        let aliases = if use_const_deps {
            if ih2_first {
                "type A2 = int\ntype A1 = int\nconst C2 BoxH2.K = 1\nconst C1 BoxH1.X = 1"
            } else {
                "type A1 = int\ntype A2 = int\nconst C1 BoxH1.X = 1\nconst C2 BoxH2.K = 1"
            }
        } else {
            ""
        };
        format!(
            r#"
            package main
            type Mark interface {{ type Tag }}
            type NeedMark[T Mark] struct {{ V T }}
            type CtTarget struct {{}}; type RtTarget struct {{}}; type CtVal struct {{}}
            impl Mark for CtTarget {{ type Tag = __CT__ }}
            impl Mark for CtVal {{ type Tag = __CT__ }}
            impl Mark for RtTarget {{ type Tag = int }}
            impl Mark for int {{ type Tag = int }}

            type Foo interface {{ type Chk }}
            type NeedFoo[T Foo] struct {{ V T }}
            type MyBox struct {{}}
            impl Foo for int {{ type Chk = int }}

            type BoxOne struct {{}}
            type CtOne interface {{ type Out; type Chk }}; type RtOne interface {{ type Out }}
            impl CtOne for BoxOne {{ type Out = CtTarget; type Chk = NeedMark[CtVal] }}
            impl RtOne for BoxOne {{ type Out = RtTarget }}

            {qhelps}

            type BoxH1 struct {{}}; type BoxH2 struct {{}}; type BoxH3 struct {{}}
            type BoxBad1 struct {{}}; type BoxBad2 struct {{}}; type BoxS1 struct {{}}

            {helpers_order}
            type IH3 interface {{ type Z; type ChkO }}; type RH3 interface {{ type Z }}
            impl IH3 for BoxH3 {{ type Z = int; type ChkO = NeedMark[BoxOne.Out] }}
            impl RH3 for BoxH3 {{ type Z = CtVal }}
            impl Foo for MyBox {{ type Chk = NeedMark[BoxH3.Z] }}
            fn UseH1(x BoxH1.X) int {{ _ = x; return 0 }}
            fn UseH2(x BoxH2.K) int {{ _ = x; return 0 }}
            fn UseH3(x BoxH3.Z) int {{ _ = x; return 0 }}
            {aliases}

            type BadIso1 interface {{ type Out; type Chk }}; type RtBad1 interface {{ type Out }}
            impl BadIso1 for BoxBad1 {{ type Out = CtTarget; type Chk = NeedMark[BoxOne.Out] }}
            impl RtBad1 for BoxBad1 {{ type Out = RtTarget }}
            type BadIso2 interface {{ type Out; type Chk }}; type RtBad2 interface {{ type Out }}
            impl BadIso2 for BoxBad2 {{ type Out = CtTarget; type Chk = NeedMark[BoxOne.Out] }}
            impl RtBad2 for BoxBad2 {{ type Out = RtTarget }}

            type SubA1 interface {{ type X; type ChkO; type Chk1; type ChkB1; type ChkB2; {sub_iface_extra} }}
            type SubB1 interface {{ type X }}
            impl SubA1 for BoxS1 {{
                type X = int
                type ChkO = NeedMark[BoxOne.Out]
                type Chk1 = NeedMark[BoxH1.X]
                type ChkB1 = NeedMark[BoxBad1.Out]
                type ChkB2 = NeedMark[BoxBad2.Out]
                {sub_impl_extra}
            }}
            impl SubB1 for BoxS1 {{ type X = bool }}
            fn UseS1(x BoxS1.X) int {{ return x }}
            macro Keep(x Ast) Ast {{ return x }}
            fn Run() int {{ return UseS1(Keep!(42)) }}
            "#
        )
    };

    for (label, ih2_first, use_cd) in [
        ("f1_bind_ih1_first", false, false),
        ("f1_bind_ih2_first", true, false),
        ("f1_const_deps_ih1_first", false, true),
        ("f1_const_deps_ih2_first", true, true),
    ] {
        let tmpl = build_f1(ih2_first, use_cd);
        let (vc, _) = run_jit(&format!("{label}_ctrl"), &tmpl.replace("__CT__", "int"));
        assert_eq!(vc, 42);
        let (vm, ast_m) = run_jit(&format!("{label}_macro"), &tmpl.replace("__CT__", "Ast"));
        assert_eq!(vm, 42);
        assert!(
            ast_m.contains("Impl SubA1 for BoxS1")
                && ast_m.contains("Impl IH1 for BoxH1")
                && ast_m.contains("Impl IH2 for BoxH2")
                && ast_m.contains("Impl IH3 for BoxH3")
                && !ast_m.contains("Impl BadIso1 for BoxBad1")
                && !ast_m.contains("Impl BadIso2 for BoxBad2")
                && !ast_m.contains("Impl CtOne for BoxOne"),
            "`{label}` must deterministically keep SubA1 + IH1/2/3 and strip BadIso1/2 + CtOne:\n{ast_m}"
        );
    }
    // Verify repeated runs of const_deps variant yield byte-identical stripped AST.
    let src_cd = build_f1(true, true).replace("__CT__", "Ast");
    let (_, ast_ref) = run_jit("f1_const_deps_repeat_0", &src_cd);
    for run in 1..=5 {
        let (v, ast_cur) = run_jit(&format!("f1_const_deps_repeat_{run}"), &src_cd);
        assert_eq!(v, 42);
        assert_eq!(
            ast_cur, ast_ref,
            "const_deps run {run} produced different AST than run 0!"
        );
    }
}

/// M4a Iter 19 — `REV2-ITER18-N1`: Direct coverage of the non-`orig` `eval_all` `new_errors > 0 && !rs.alters_err(w)`
/// Rule C2 skip branch (Authorized Spec Contract #4 `U_honest` + unrelated stripped CT impl causing a genuine
/// non-`orig` `E0206` in both `eval_all` and `w`), plus contrast with `MASKED3` + same unrelated error.
#[test]
fn regression_m4a_iter19_n1_u_honest_non_orig_eval_all_new_error() {
    let check_codes = |label: &str, src: &str, expected: &[&str]| -> String {
        let out = mink_driver::check_source(&format!("{label}.mink"), src);
        let codes: Vec<&str> = out
            .diagnostics
            .iter()
            .filter_map(|d| d.code.as_deref())
            .collect();
        assert_eq!(
            codes,
            expected,
            "`{label}` expected codes {expected:?}, got {codes:?}:\n{}",
            out.render_diagnostics_plain()
        );
        out.format_ast()
    };

    let build_n1 = |rt_t: &str, rt_bad_body: &str| -> String {
        format!(
            r#"
            package main
            type Mark interface {{ type Tag }}
            type NeedMark[T Mark] struct {{ V T }}
            type CtTarget struct {{}}; type RtTarget struct {{}}; type CtVal struct {{}}
            impl Mark for CtTarget {{ type Tag = Ast }}
            impl Mark for CtVal {{ type Tag = Ast }}
            impl Mark for RtTarget {{ type Tag = int }}
            impl Mark for int {{ type Tag = int }}
            type Pair[A, B] struct {{ A A; B B }}
            type OkMark interface {{ type M }}
            impl OkMark for Pair[int, int] {{ type M = RtTarget }}
            impl OkMark for Pair[bool, bool] {{ type M = CtTarget }}
            impl OkMark for Pair[int, bool] {{ type M = CtTarget }}
            impl OkMark for Pair[bool, int] {{ type M = CtTarget }}
            type OkOut[T OkMark] = T.M

            type Box0 struct {{}}; type BoxOk struct {{}}; type BoxBlk struct {{}}
            type BoxSup1 struct {{}}; type BoxSup2 struct {{}}
            type BoxRt struct {{}}; type BoxHitch struct {{}}; type BoxUnrel struct {{}}

            type Ct0 interface {{ type Out; type Chk }}; type Rt0 interface {{ type Out }}
            impl Ct0 for Box0 {{ type Out = CtTarget; type Chk = NeedMark[CtVal] }}
            impl Rt0 for Box0 {{ type Out = RtTarget }}

            type Blk interface {{ type Out; type G; type Chk }}; type BlkFb interface {{ type Out; type G }}
            impl Blk for BoxBlk {{ type Out = CtTarget; type G = bool; type Chk = NeedMark[Box0.Out] }}
            impl BlkFb for BoxBlk {{ type Out = RtTarget; type G = int }}
            fn GuardBlk(x BoxBlk.G) int {{ return x }}

            type RtOk interface {{ type Out; type Chk }}; type RtOkFb interface {{ type Out }}
            impl RtOk for BoxOk {{ type Out = CtTarget; type Chk = NeedMark[Box0.Out] }}
            impl RtOkFb for BoxOk {{ type Out = RtTarget }}

            type RtSup1 interface {{ type X; type Chk }}; type RtSup1Fb interface {{ type X }}
            impl RtSup1 for BoxSup1 {{ type X = int; type Chk = NeedMark[BoxBlk.Out] }}
            impl RtSup1Fb for BoxSup1 {{ type X = bool }}
            type RtSup2 interface {{ type X; type Chk }}; type RtSup2Fb interface {{ type X }}
            impl RtSup2 for BoxSup2 {{ type X = int; type Chk = NeedMark[BoxBlk.Out] }}
            impl RtSup2Fb for BoxSup2 {{ type X = bool }}

            type HitchMap interface {{ type T }}
            impl HitchMap for CtTarget {{ type T = int }}
            impl HitchMap for RtTarget {{ type T = {rt_t} }}
            type HMap[M HitchMap] = M.T
            type HitchB interface {{ type Y; type Chk }}
            impl HitchB for BoxHitch {{ type Y = HMap[Box0.Out]; type Chk = NeedMark[BoxOk.Out] }}
            type RtHitch interface {{ type Y }}
            impl RtHitch for BoxHitch {{ type Y = int }}
            fn UseHitch(x BoxHitch.Y) int {{ _ = x; return 0 }}

            type RtBroken interface {{ type X; type Chk1; type Chk2; fn RtBad(self) int }}
            type RtFallback interface {{ type X }}
            impl RtBroken for BoxRt {{
                type X = int
                type Chk1 = NeedMark[Box0.Out]
                type Chk2 = NeedMark[OkOut[Pair[BoxSup1.X, BoxSup2.X]]]
                fn RtBad(self) int {{ {rt_bad_body} }}
            }}
            impl RtFallback for BoxRt {{ type X = bool }}
            fn UseRtB(x BoxRt.X) int {{ _ = x; return 0 }}

            // Unrelated CT impl: compiles cleanly in orig (U = int), stripped in eval_all -> U = bool -> non-orig E0206!
            type CtUnrel interface {{ type U; type Chk }}; type RtUnrel interface {{ type U }}
            impl CtUnrel for BoxUnrel {{ type U = int; type Chk = NeedMark[CtVal] }}
            impl RtUnrel for BoxUnrel {{ type U = bool }}
            fn UseUnrel(x BoxUnrel.U) int {{ return x }}

            macro Keep(x Ast) Ast {{ return x }}
            fn Run() int {{ return GuardBlk(Keep!(42)) }}
            "#
        )
    };

    // U_honest + genuine non-orig eval_all new_error (`w.metrics.ext.new_errors == 1 && !rs.alters_err(w)`):
    // MUST keep HitchB and emit ONLY UseUnrel's E0206!
    let ast_honest = check_codes(
        "n1_u_honest_non_orig_eval_all_err",
        &build_n1("bool", "var y BoxHitch.Y = true; _ = y; return 0"),
        &["E0206"],
    );
    assert!(
        ast_honest.contains("Impl HitchB for BoxHitch")
            && ast_honest.contains("Impl RtBroken for BoxRt")
            && !ast_honest.contains("Impl CtUnrel for BoxUnrel")
            && !ast_honest.contains("Impl RtOk for BoxOk"),
        "N1 U_honest + non-orig eval_all error must keep HitchB + RtBroken:\n{ast_honest}"
    );

    // Contrast: MASKED3 + same non-orig eval_all error (`w.metrics.ext.new_errors == 2 > base_ext == 1`):
    // MUST strip HitchB and emit BOTH RtBad's orig E0206 AND UseUnrel's non-orig E0206!
    let ast_masked = check_codes(
        "n1_masked_plus_non_orig_eval_all_err",
        &build_n1("bool", r#"var y BoxHitch.Y = "rt_err"; _ = y; return 0"#),
        &["E0206", "E0206"],
    );
    assert!(
        ast_masked.contains("Impl RtBroken for BoxRt")
            && !ast_masked.contains("Impl HitchB for BoxHitch")
            && !ast_masked.contains("Impl CtUnrel for BoxUnrel"),
        "N1 MASKED + non-orig eval_all error must strip HitchB and preserve both E0206s:\n{ast_masked}"
    );
}

/// M4a Iter 19 — `ITER18-CHAL2-DEFECT-1`: `c2_rt_key` includes `external_reappeared`, so Stage 2A
/// restores `RtHelp` (`(0,0,1) -> (0,0,0)`) cleanly without restoring `HitchClean`, matching manual-delete control!
#[test]
fn regression_m4a_iter19_defect1_c2_ext_reapp_rthelp() {
    let check_codes = |label: &str, src: &str, expected: &[&str]| -> String {
        let out = mink_driver::check_source(&format!("{label}.mink"), src);
        let codes: Vec<&str> = out
            .diagnostics
            .iter()
            .filter_map(|d| d.code.as_deref())
            .collect();
        assert_eq!(
            codes,
            expected,
            "`{label}` expected codes {expected:?}, got {codes:?}:\n{}",
            out.render_diagnostics_plain()
        );
        out.format_ast()
    };

    let p1_4_full = r#"
        package main
        type Mark interface { type Tag }
        type NeedMark[T Mark] struct { V T }
        type CtTarget struct {}; type RtTarget struct {}; type CtVal struct {}
        impl Mark for CtTarget { type Tag = Ast }
        impl Mark for CtVal { type Tag = Ast }
        impl Mark for RtTarget { type Tag = int }
        impl Mark for int { type Tag = int }
        type Pair[A, B] struct { A A; B B }
        type OkMark interface { type M }
        impl OkMark for Pair[int, int] { type M = RtTarget }
        impl OkMark for Pair[bool, bool] { type M = CtTarget }
        impl OkMark for Pair[int, bool] { type M = CtTarget }
        impl OkMark for Pair[bool, int] { type M = CtTarget }
        type OkOut[T OkMark] = T.M
        type PairEq interface { type R }
        impl PairEq for Pair[int, int] { type R = int }
        impl PairEq for Pair[bool, bool] { type R = int }
        impl PairEq for Pair[int, bool] { type R = bool }
        impl PairEq for Pair[bool, int] { type R = bool }
        type PairEqOut[T PairEq] = T.R
        type HMapInvI interface { type T }
        impl HMapInvI for CtTarget { type T = bool }
        impl HMapInvI for RtTarget { type T = int }
        type HMapInv[M HMapInvI] = M.T

        type Box0 struct {}; type BoxOk struct {}; type BoxBlk struct {}
        type BoxSup1 struct {}; type BoxSup2 struct {}; type BoxRt struct {}
        type BoxHC struct {}; type BoxHelp struct {}
        type Ct0 interface { type Out; type Chk }; type Rt0 interface { type Out }
        impl Ct0 for Box0 { type Out = CtTarget; type Chk = NeedMark[CtVal] }
        impl Rt0 for Box0 { type Out = RtTarget }
        type Blk interface { type Out; type G; type Chk }; type BlkFb interface { type Out; type G }
        impl Blk for BoxBlk { type Out = CtTarget; type G = bool; type Chk = NeedMark[Box0.Out] }
        impl BlkFb for BoxBlk { type Out = RtTarget; type G = int }
        fn GuardBlk(x BoxBlk.G) int { return x }
        type RtOk interface { type Out; type Chk }; type RtOkFb interface { type Out }
        impl RtOk for BoxOk { type Out = CtTarget; type Chk = NeedMark[Box0.Out] }
        impl RtOkFb for BoxOk { type Out = RtTarget }
        type RtSup1 interface { type X; type Chk }; type RtSup1Fb interface { type X }
        impl RtSup1 for BoxSup1 { type X = int; type Chk = NeedMark[BoxBlk.Out] }
        impl RtSup1Fb for BoxSup1 { type X = bool }
        type RtSup2 interface { type X; type Chk }; type RtSup2Fb interface { type X }
        impl RtSup2 for BoxSup2 { type X = int; type Chk = NeedMark[BoxBlk.Out] }
        impl RtSup2Fb for BoxSup2 { type X = bool }
        type HitchClean interface { type Y; type Chk; fn BadHC(self) int }
        type RtHC interface { type Y }
        impl HitchClean for BoxHC { type Y = int; type Chk = NeedMark[BoxOk.Out]; fn BadHC(self) int { return "hc" } }
        impl RtHC for BoxHC { type Y = bool }
        fn UseHC(x BoxHC.Y) int { _ = x; return 0 }
        type RtHelp interface { type X; type Chk }; type RtHelpFb interface { type X }
        impl RtHelp for BoxHelp { type X = HMapInv[Box0.Out]; type Chk = NeedMark[BoxBlk.Out] }
        impl RtHelpFb for BoxHelp { type X = bool }
        type RtBroken interface { type X; type Chk1; type Chk2; fn RtBad(self) int }
        type RtFallback interface { type X }
        impl RtBroken for BoxRt {
            type X = int
            type Chk1 = NeedMark[Box0.Out]
            type Chk2 = NeedMark[OkOut[Pair[BoxSup1.X, BoxSup2.X]]]
            fn RtBad(self) int { return "rt_err" }
        }
        impl RtFallback for BoxRt { type X = bool }
        fn ExtOrig(x PairEqOut[Pair[BoxRt.X, BoxHelp.X]]) int { return x }
        macro Keep(x Ast) Ast { return x }
        fn Run() int { return GuardBlk(Keep!(42)) }
    "#;

    let p1_4_manual_ctrl = r#"
        package main
        type Mark interface { type Tag }
        type NeedMark[T Mark] struct { V T }
        type RtTarget struct {}
        impl Mark for RtTarget { type Tag = int }
        impl Mark for int { type Tag = int }
        type Pair[A, B] struct { A A; B B }
        type OkMark interface { type M }
        impl OkMark for Pair[int, int] { type M = RtTarget }
        type OkOut[T OkMark] = T.M
        type PairEq interface { type R }
        impl PairEq for Pair[int, int] { type R = int }
        type PairEqOut[T PairEq] = T.R
        type HMapInvI interface { type T }
        impl HMapInvI for RtTarget { type T = int }
        type HMapInv[M HMapInvI] = M.T

        type Box0 struct {}; type BoxBlk struct {}
        type BoxSup1 struct {}; type BoxSup2 struct {}; type BoxRt struct {}
        type BoxHC struct {}; type BoxHelp struct {}
        type Rt0 interface { type Out }
        impl Rt0 for Box0 { type Out = RtTarget }
        type BlkFb interface { type Out; type G }
        impl BlkFb for BoxBlk { type Out = RtTarget; type G = int }
        fn GuardBlk(x BoxBlk.G) int { return x }
        type RtSup1 interface { type X; type Chk }
        impl RtSup1 for BoxSup1 { type X = int; type Chk = NeedMark[BoxBlk.Out] }
        type RtSup2 interface { type X; type Chk }
        impl RtSup2 for BoxSup2 { type X = int; type Chk = NeedMark[BoxBlk.Out] }
        type RtHC interface { type Y }
        impl RtHC for BoxHC { type Y = bool }
        fn UseHC(x BoxHC.Y) int { _ = x; return 0 }
        type RtHelp interface { type X; type Chk }
        impl RtHelp for BoxHelp { type X = HMapInv[Box0.Out]; type Chk = NeedMark[BoxBlk.Out] }
        type RtBroken interface { type X; type Chk1; type Chk2; fn RtBad(self) int }
        impl RtBroken for BoxRt {
            type X = int
            type Chk1 = NeedMark[Box0.Out]
            type Chk2 = NeedMark[OkOut[Pair[BoxSup1.X, BoxSup2.X]]]
            fn RtBad(self) int { return "rt_err" }
        }
        fn ExtOrig(x PairEqOut[Pair[BoxRt.X, BoxHelp.X]]) int { return x }
        fn Run() int { return GuardBlk(42) }
    "#;

    let _ = check_codes("p1_4_manual_delete_ctrl", p1_4_manual_ctrl, &["E0206"]);
    let ast = check_codes("p1_4_atk_c2_ext_reapp_rthelp", p1_4_full, &["E0206"]);
    assert!(
        ast.contains("Impl RtBroken for BoxRt")
            && ast.contains("Impl RtHelp for BoxHelp")
            && !ast.contains("Impl HitchClean for BoxHC")
            && !ast.contains("Impl Ct0 for Box0")
            && !ast.contains("Impl Blk for BoxBlk"),
        "P1_4 must keep RtBroken + RtHelp and strip HitchClean/Ct0/Blk:\n{ast}"
    );
}

/// M4a Iter 19 — `ITER18-CHAL2-DEFECT-2`: Error-decl static relevance (`c2_err_rel`) & 4-tier
/// non-worsening ordering in `restore_c2_bottom_up` eliminates `MAX_CONJUNCTIVE_TRIALS = 64` starvation
/// on `P1_7` (4 `HitchClean` + 3 conj `RtHelp`), `P1_6` (11 `HitchClean` + 2 conj `RtHelp`),
/// `R4_ATK_6silent` (6 zero-error `Sil` + 3 conj `RtHelp`), body-referenced `RtHelp1..3`, and
/// `10 Sil` + chained `RtHelpSup -> RtHelp`!
#[test]
fn regression_m4a_iter19_defect2_c2_err_rel_and_tiering() {
    let check_codes = |label: &str, src: &str, expected: &[&str]| -> String {
        let out = mink_driver::check_source(&format!("{label}.mink"), src);
        let codes: Vec<&str> = out
            .diagnostics
            .iter()
            .filter_map(|d| d.code.as_deref())
            .collect();
        assert_eq!(
            codes,
            expected,
            "`{label}` expected codes {expected:?}, got {codes:?}:\n{}",
            out.render_diagnostics_plain()
        );
        out.format_ast()
    };

    let build_d2 = |hc_cnt: usize, sil_cnt: usize, conj_cnt: usize, in_body: bool| -> String {
        let mut hcs = String::new();
        for i in 1..=hc_cnt {
            hcs.push_str(&format!(
                r#"
                type BoxHC{i} struct {{}}
                type HitchClean{i} interface {{ type Y; type Chk; fn BadHC{i}(self) int }}
                type RtHC{i} interface {{ type Y }}
                impl HitchClean{i} for BoxHC{i} {{ type Y = int; type Chk = NeedMark[BoxOk.Out]; fn BadHC{i}(self) int {{ return "hc" }} }}
                impl RtHC{i} for BoxHC{i} {{ type Y = bool }}
                fn UseHC{i}(x BoxHC{i}.Y) int {{ _ = x; return 0 }}
                "#
            ));
        }
        let mut sils = String::new();
        for i in 1..=sil_cnt {
            sils.push_str(&format!(
                r#"
                type BoxSil{i} struct {{}}
                type Sil{i} interface {{ type X; type Chk }}; type SilFb{i} interface {{ type X }}
                impl Sil{i} for BoxSil{i} {{ type X = int; type Chk = NeedMark[BoxBlk.Out] }}
                impl SilFb{i} for BoxSil{i} {{ type X = bool }}
                fn UseSil{i}(x BoxSil{i}.X) int {{ _ = x; return 0 }}
                "#
            ));
        }
        let mut rthelps = String::new();
        for i in 1..=conj_cnt {
            rthelps.push_str(&format!(
                r#"
                type BoxHelp{i} struct {{}}
                type RtHelp{i} interface {{ type X; type Chk }}; type RtHelpFb{i} interface {{ type X }}
                impl RtHelp{i} for BoxHelp{i} {{ type X = int; type Chk = NeedMark[BoxBlk.Out] }}
                impl RtHelpFb{i} for BoxHelp{i} {{ type X = bool }}
                "#
            ));
        }
        let gate_ty = if conj_cnt == 2 {
            "TripleEqOut[Triple[BoxRt.X, BoxHelp1.X, BoxHelp2.X]]"
        } else {
            "MatchRBOut[Pair[BoxRt.X, Bool3Out[Triple[BoxHelp1.X, BoxHelp2.X, BoxHelp3.X]]]]"
        };
        let use_fn = if in_body {
            format!(
                "fn UseHdr(a BoxRt.X, b BoxHelp1.X, c BoxHelp2.X, d BoxHelp3.X) int {{ _ = a; _ = b; _ = c; _ = d; return 0 }}\nfn UseConj() int {{ var x {gate_ty} = 0; return x }}"
            )
        } else {
            format!("fn UseConj(x {gate_ty}) int {{ return x }}")
        };
        format!(
            r#"
            package main
            type Mark interface {{ type Tag }}
            type NeedMark[T Mark] struct {{ V T }}
            type CtTarget struct {{}}; type RtTarget struct {{}}; type CtVal struct {{}}
            impl Mark for CtTarget {{ type Tag = Ast }}
            impl Mark for CtVal {{ type Tag = Ast }}
            impl Mark for RtTarget {{ type Tag = int }}
            impl Mark for int {{ type Tag = int }}
            type Pair[A, B] struct {{ A A; B B }}
            type Triple[A, B, C] struct {{ A A; B B; C C }}
            type OkMark interface {{ type M }}
            impl OkMark for Pair[int, int] {{ type M = RtTarget }}
            impl OkMark for Pair[bool, bool] {{ type M = CtTarget }}
            impl OkMark for Pair[int, bool] {{ type M = CtTarget }}
            impl OkMark for Pair[bool, int] {{ type M = CtTarget }}
            type OkOut[T OkMark] = T.M

            type PairOrBad interface {{ type R }}
            impl PairOrBad for Pair[int, int] {{ type R = int }}
            impl PairOrBad for Pair[int, bool] {{ type R = bool }}
            impl PairOrBad for Pair[bool, int] {{ type R = bool }}
            impl PairOrBad for Pair[bool, bool] {{ type R = bool }}
            type PairOrBadOut[T PairOrBad] = T.R

            type TripleEq interface {{ type R }}
            impl TripleEq for Triple[int, int, int] {{ type R = int }}
            impl TripleEq for Triple[bool, bool, bool] {{ type R = int }}
            impl TripleEq for Triple[int, int, bool] {{ type R = bool }}
            impl TripleEq for Triple[int, bool, int] {{ type R = bool }}
            impl TripleEq for Triple[bool, int, int] {{ type R = bool }}
            impl TripleEq for Triple[int, bool, bool] {{ type R = bool }}
            impl TripleEq for Triple[bool, int, bool] {{ type R = bool }}
            impl TripleEq for Triple[bool, bool, int] {{ type R = bool }}
            type TripleEqOut[T TripleEq] = T.R

            type Bool3 interface {{ type R }}
            impl Bool3 for Triple[int, int, int] {{ type R = int }}
            impl Bool3 for Triple[bool, bool, bool] {{ type R = bool }}
            impl Bool3 for Triple[int, int, bool] {{ type R = string }}
            impl Bool3 for Triple[int, bool, int] {{ type R = string }}
            impl Bool3 for Triple[bool, int, int] {{ type R = string }}
            impl Bool3 for Triple[int, bool, bool] {{ type R = string }}
            impl Bool3 for Triple[bool, int, bool] {{ type R = string }}
            impl Bool3 for Triple[bool, bool, int] {{ type R = string }}
            type Bool3Out[T Bool3] = T.R

            type MatchRB interface {{ type R }}
            impl MatchRB for Pair[int, int] {{ type R = int }}
            impl MatchRB for Pair[bool, bool] {{ type R = int }}
            impl MatchRB for Pair[int, bool] {{ type R = bool }}
            impl MatchRB for Pair[bool, int] {{ type R = bool }}
            impl MatchRB for Pair[int, string] {{ type R = bool }}
            impl MatchRB for Pair[bool, string] {{ type R = bool }}
            type MatchRBOut[T MatchRB] = T.R

            type HitchMap interface {{ type T }}
            impl HitchMap for CtTarget {{ type T = int }}
            impl HitchMap for RtTarget {{ type T = bool }}
            type HMap[M HitchMap] = M.T

            type Box0 struct {{}}; type BoxOk struct {{}}; type BoxBlk struct {{}}
            type BoxSup1 struct {{}}; type BoxSup2 struct {{}}; type BoxRt struct {{}}
            type BoxH1 struct {{}}; type BoxH2 struct {{}}

            type Ct0 interface {{ type Out; type Chk }}; type Rt0 interface {{ type Out }}
            impl Ct0 for Box0 {{ type Out = CtTarget; type Chk = NeedMark[CtVal] }}
            impl Rt0 for Box0 {{ type Out = RtTarget }}
            type Blk interface {{ type Out; type G; type Chk }}; type BlkFb interface {{ type Out; type G }}
            impl Blk for BoxBlk {{ type Out = CtTarget; type G = bool; type Chk = NeedMark[Box0.Out] }}
            impl BlkFb for BoxBlk {{ type Out = RtTarget; type G = int }}
            fn GuardBlk(x BoxBlk.G) int {{ return x }}
            type RtOk interface {{ type Out; type Chk }}; type RtOkFb interface {{ type Out }}
            impl RtOk for BoxOk {{ type Out = CtTarget; type Chk = NeedMark[Box0.Out] }}
            impl RtOkFb for BoxOk {{ type Out = RtTarget }}
            type RtSup1 interface {{ type X; type Chk }}; type RtSup1Fb interface {{ type X }}
            impl RtSup1 for BoxSup1 {{ type X = int; type Chk = NeedMark[BoxBlk.Out] }}
            impl RtSup1Fb for BoxSup1 {{ type X = bool }}
            type RtSup2 interface {{ type X; type Chk }}; type RtSup2Fb interface {{ type X }}
            impl RtSup2 for BoxSup2 {{ type X = int; type Chk = NeedMark[BoxBlk.Out] }}
            impl RtSup2Fb for BoxSup2 {{ type X = bool }}

            type Hitch1 interface {{ type Y; type Chk }}; type RtH1 interface {{ type Y }}
            impl Hitch1 for BoxH1 {{ type Y = HMap[Box0.Out]; type Chk = NeedMark[BoxOk.Out] }}
            impl RtH1 for BoxH1 {{ type Y = int }}
            type Hitch2 interface {{ type Y; type Chk }}; type RtH2 interface {{ type Y }}
            impl Hitch2 for BoxH2 {{ type Y = HMap[Box0.Out]; type Chk = NeedMark[BoxOk.Out] }}
            impl RtH2 for BoxH2 {{ type Y = int }}
            fn UseH12(x PairOrBadOut[Pair[BoxH1.Y, BoxH2.Y]]) int {{ return x }}

            {hcs}
            {sils}
            {rthelps}

            type RtBroken interface {{ type X; type Chk1; type Chk2; fn RtBad(self) int }}
            type RtFallback interface {{ type X }}
            impl RtBroken for BoxRt {{
                type X = int
                type Chk1 = NeedMark[Box0.Out]
                type Chk2 = NeedMark[OkOut[Pair[BoxSup1.X, BoxSup2.X]]]
                fn RtBad(self) int {{ return "rt_err" }}
            }}
            impl RtFallback for BoxRt {{ type X = bool }}
            {use_fn}
            macro Keep(x Ast) Ast {{ return x }}
            fn Run() int {{ return GuardBlk(Keep!(42)) }}
            "#
        )
    };

    for (label, hc_cnt, sil_cnt, conj_cnt, in_body) in [
        ("p1_7_4hitchclean_conj3_or_noisy", 4, 0, 3, false),
        ("p1_6_11hitchclean_conj2_or_noisy", 11, 0, 2, false),
        ("r4_atk_6silent_conj3_or_noisy", 0, 6, 3, false),
        ("p1_7_body_ref_4hc_6sil_conj3", 4, 6, 3, true),
    ] {
        let ast = check_codes(
            label,
            &build_d2(hc_cnt, sil_cnt, conj_cnt, in_body),
            &["E0206"],
        );
        assert!(
            ast.contains("Impl RtBroken for BoxRt")
                && !ast.contains("Impl Hitch1 for BoxH1")
                && !ast.contains("Impl Hitch2 for BoxH2")
                && !ast.contains("Impl Ct0 for Box0"),
            "`{label}` must keep RtBroken and strip Hitch1/Hitch2/Ct0:\n{ast}"
        );
        for i in 1..=conj_cnt {
            assert!(
                ast.contains(&format!("Impl RtHelp{i} for BoxHelp{i}")),
                "`{label}` must restore RtHelp{i}:\n{ast}"
            );
        }
        for i in 1..=hc_cnt {
            assert!(
                !ast.contains(&format!("Impl HitchClean{i} for BoxHC{i}")),
                "`{label}` must strip HitchClean{i}:\n{ast}"
            );
        }
    }

    // Bonus Defect 2: 10 zero-error Sil1..10 + header-chained RtHelpSup -> RtHelp + OR-noisy Hitch1/2.
    {
        let mut sils = String::new();
        for i in 1..=10 {
            sils.push_str(&format!(
                r#"
                type BoxSil{i} struct {{}}
                type Sil{i} interface {{ type X; type Chk }}; type SilFb{i} interface {{ type X }}
                impl Sil{i} for BoxSil{i} {{ type X = int; type Chk = NeedMark[BoxBlk.Out] }}
                impl SilFb{i} for BoxSil{i} {{ type X = bool }}
                fn UseSil{i}(x BoxSil{i}.X) int {{ _ = x; return 0 }}
                "#
            ));
        }
        let src = format!(
            r#"
            package main
            type Mark interface {{ type Tag }}
            type NeedMark[T Mark] struct {{ V T }}
            type CtTarget struct {{}}; type RtTarget struct {{}}; type CtVal struct {{}}
            impl Mark for CtTarget {{ type Tag = Ast }}
            impl Mark for CtVal {{ type Tag = Ast }}
            impl Mark for RtTarget {{ type Tag = int }}
            impl Mark for int {{ type Tag = int }}
            type Pair[A, B] struct {{ A A; B B }}
            type OkMark interface {{ type M }}
            impl OkMark for Pair[int, int] {{ type M = RtTarget }}
            impl OkMark for Pair[bool, bool] {{ type M = CtTarget }}
            impl OkMark for Pair[int, bool] {{ type M = CtTarget }}
            impl OkMark for Pair[bool, int] {{ type M = CtTarget }}
            type OkOut[T OkMark] = T.M
            type PairEq interface {{ type R }}
            impl PairEq for Pair[int, int] {{ type R = int }}
            impl PairEq for Pair[bool, bool] {{ type R = int }}
            impl PairEq for Pair[int, bool] {{ type R = bool }}
            impl PairEq for Pair[bool, int] {{ type R = bool }}
            type PairEqOut[T PairEq] = T.R
            type PairOrBad interface {{ type R }}
            impl PairOrBad for Pair[int, int] {{ type R = int }}
            impl PairOrBad for Pair[int, bool] {{ type R = bool }}
            impl PairOrBad for Pair[bool, int] {{ type R = bool }}
            impl PairOrBad for Pair[bool, bool] {{ type R = bool }}
            type PairOrBadOut[T PairOrBad] = T.R
            type HitchMap interface {{ type T }}
            impl HitchMap for CtTarget {{ type T = int }}
            impl HitchMap for RtTarget {{ type T = bool }}
            type HMap[M HitchMap] = M.T
            type Box0 struct {{}}; type BoxOk struct {{}}; type BoxBlk struct {{}}
            type BoxSup1 struct {{}}; type BoxSup2 struct {{}}; type BoxRt struct {{}}
            type BoxH1 struct {{}}; type BoxH2 struct {{}}
            type BoxHelpSup struct {{}}; type BoxHelp struct {{}}
            type Ct0 interface {{ type Out; type Chk }}; type Rt0 interface {{ type Out }}
            impl Ct0 for Box0 {{ type Out = CtTarget; type Chk = NeedMark[CtVal] }}
            impl Rt0 for Box0 {{ type Out = RtTarget }}
            type Blk interface {{ type Out; type G; type Chk }}; type BlkFb interface {{ type Out; type G }}
            impl Blk for BoxBlk {{ type Out = CtTarget; type G = bool; type Chk = NeedMark[Box0.Out] }}
            impl BlkFb for BoxBlk {{ type Out = RtTarget; type G = int }}
            fn GuardBlk(x BoxBlk.G) int {{ return x }}
            type RtOk interface {{ type Out; type Chk }}; type RtOkFb interface {{ type Out }}
            impl RtOk for BoxOk {{ type Out = CtTarget; type Chk = NeedMark[Box0.Out] }}
            impl RtOkFb for BoxOk {{ type Out = RtTarget }}
            type RtSup1 interface {{ type X; type Chk }}; type RtSup1Fb interface {{ type X }}
            impl RtSup1 for BoxSup1 {{ type X = int; type Chk = NeedMark[BoxBlk.Out] }}
            impl RtSup1Fb for BoxSup1 {{ type X = bool }}
            type RtSup2 interface {{ type X; type Chk }}; type RtSup2Fb interface {{ type X }}
            impl RtSup2 for BoxSup2 {{ type X = int; type Chk = NeedMark[BoxBlk.Out] }}
            impl RtSup2Fb for BoxSup2 {{ type X = bool }}
            type Hitch1 interface {{ type Y; type Chk }}; type RtH1 interface {{ type Y }}
            impl Hitch1 for BoxH1 {{ type Y = HMap[Box0.Out]; type Chk = NeedMark[BoxOk.Out] }}
            impl RtH1 for BoxH1 {{ type Y = int }}
            type Hitch2 interface {{ type Y; type Chk }}; type RtH2 interface {{ type Y }}
            impl Hitch2 for BoxH2 {{ type Y = HMap[Box0.Out]; type Chk = NeedMark[BoxOk.Out] }}
            impl RtH2 for BoxH2 {{ type Y = int }}
            fn UseH12(x PairOrBadOut[Pair[BoxH1.Y, BoxH2.Y]]) int {{ return x }}
            {sils}
            type RtHelpSup interface {{ type Out; type Chk }}; type RtHelpSupFb interface {{ type Out }}
            impl RtHelpSup for BoxHelpSup {{ type Out = RtTarget; type Chk = NeedMark[BoxBlk.Out] }}
            impl RtHelpSupFb for BoxHelpSup {{ type Out = CtTarget }}
            type RtHelp interface {{ type X; type Chk1; type Chk2 }}; type RtHelpFb interface {{ type X }}
            impl RtHelp for BoxHelp {{ type X = int; type Chk1 = NeedMark[BoxBlk.Out]; type Chk2 = NeedMark[BoxHelpSup.Out] }}
            impl RtHelpFb for BoxHelp {{ type X = bool }}
            type RtBroken interface {{ type X; type Chk1; type Chk2; fn RtBad(self) int }}
            type RtFallback interface {{ type X }}
            impl RtBroken for BoxRt {{
                type X = int
                type Chk1 = NeedMark[Box0.Out]
                type Chk2 = NeedMark[OkOut[Pair[BoxSup1.X, BoxSup2.X]]]
                fn RtBad(self) int {{ return "rt_err" }}
            }}
            impl RtFallback for BoxRt {{ type X = bool }}
            fn UsePair(x PairEqOut[Pair[BoxRt.X, BoxHelp.X]]) int {{ return x }}
            macro Keep(x Ast) Ast {{ return x }}
            fn Run() int {{ return GuardBlk(Keep!(42)) }}
            "#
        );
        let ast = check_codes("p1_7_10sil_chain2_rthelp", &src, &["E0206"]);
        assert!(
            ast.contains("Impl RtBroken for BoxRt")
                && ast.contains("Impl RtHelpSup for BoxHelpSup")
                && ast.contains("Impl RtHelp for BoxHelp")
                && !ast.contains("Impl Hitch1 for BoxH1")
                && !ast.contains("Impl Hitch2 for BoxH2")
                && !ast.contains("Impl Ct0 for Box0"),
            "10-Sil + chained RtHelpSup->RtHelp must restore both and strip Hitch1/2:\n{ast}"
        );
    }
}

/// M4a Iter 19 — `ITER18-CHAL2-DEFECT-3`: Cliff-free `probe_residual_pool` (no `.take(4)` cliff,
/// standalone `iso` always included, `pick ∪ q_iso` before `pick ∪ iso`, `drop_first` priority).
/// Covers `P2_3` (3 real competing pairs `[1,0,1]` with `IHIso` and 2 `BadIso`), `P2_2` (2 pairs
/// `[1,0]` with `IHIso`, non-quiet `BadNq`, and 2 `BadIso`), and `R2_ATK_iso_omitted`
/// (`(BadA <-> BadB)` with non-quiet `IH1_nq`, `IH2..4`, and 2 `BadIso`) with `__CT__ = int` controls!
#[test]
fn regression_m4a_iter19_defect3_residual_no_take4_cliff_and_iso() {
    let run_jit = |label: &str, src: &str| -> (i64, String) {
        let mut out = mink_driver::check_source(&format!("{label}.mink"), src);
        assert!(
            !out.has_errors(),
            "`{label}` expected 0 errors, got:\n{}",
            out.render_diagnostics_plain()
        );
        let ast = out.format_ast();
        let jit = out
            .compile_jit()
            .unwrap_or_else(|| panic!("`{label}` JIT failed"));
        (jit.call_i64("Run"), ast)
    };

    let preamble = r#"
        package main
        type Mark interface { type Tag }
        type NeedMark[T Mark] struct { V T }
        type CtTarget struct {}; type RtTarget struct {}; type CtVal struct {}
        impl Mark for CtTarget { type Tag = __CT__ }
        impl Mark for CtVal { type Tag = __CT__ }
        impl Mark for RtTarget { type Tag = int }
        impl Mark for int { type Tag = int }
        type Pair[A, B] struct { A A; B B }
        type GateInt interface { type G }
        impl GateInt for Pair[int, int] { type G = int }
        impl GateInt for Pair[int, CtVal] { type G = CtVal }
        impl GateInt for Pair[CtVal, int] { type G = CtVal }
        impl GateInt for Pair[CtVal, CtVal] { type G = CtVal }
        type GateIntOut[T GateInt] = T.G
        type NeedGate[T GateInt] = NeedMark[T.G]
        type BoxOne struct {}
        type CtOne interface { type Out; type Chk }; type RtOne interface { type Out }
        impl CtOne for BoxOne { type Out = CtTarget; type Chk = NeedMark[CtVal] }
        impl RtOne for BoxOne { type Out = RtTarget }
    "#;

    // Helper generating real competing pairs where BOTH CtW{k} AND SubA{k} define `type Z` on BoxH{k}.
    let build_p2_pairs = |order: &[bool], with_bad_nq: bool| -> String {
        let mut pairs = String::new();
        for (i, &ctw_first) in order.iter().enumerate() {
            let k = i + 1;
            let ctw = format!(
                r#"
                type CtW{k} interface {{ type Out; type Z; type Chk; type ChkO }}; type RtW{k} interface {{ type Out }}
                impl CtW{k} for BoxH{k} {{ type Out = CtTarget; type Z = CtVal; type Chk = NeedMark[BoxH{k}.Y]; type ChkO = NeedMark[BoxOne.Out] }}
                impl RtW{k} for BoxH{k} {{ type Out = RtTarget }}
                "#
            );
            let sub = format!(
                r#"
                type SubA{k} interface {{ type Z; type Y; type Chk; type ChkO }}; type SubB{k} interface {{ type Z; type Y }}
                impl SubA{k} for BoxH{k} {{ type Z = int; type Y = CtVal; type Chk = NeedMark[BoxH{k}.Out]; type ChkO = NeedMark[BoxOne.Out] }}
                impl SubB{k} for BoxH{k} {{ type Z = CtVal; type Y = int }}
                "#
            );
            pairs.push_str(&format!("type BoxH{k} struct {{}}\n"));
            if ctw_first {
                pairs.push_str(&format!("{ctw}\n{sub}\n"));
            } else {
                pairs.push_str(&format!("{sub}\n{ctw}\n"));
            }
        }
        let gate = if order.len() == 3 {
            "Pair[GateIntOut[Pair[BoxH1.Z, BoxH2.Z]], GateIntOut[Pair[BoxH3.Z, BoxIso.Z]]]"
        } else {
            "Pair[GateIntOut[Pair[BoxH1.Z, BoxH2.Z]], BoxIso.Z]"
        };
        let (nq_decls, nq_if, nq_bind) = if with_bad_nq {
            (
                r#"
                type BoxNq struct {}; type BoxDum struct {}
                type BadNq interface { type Out; type Chk }; type RtNq interface { type Out }
                impl BadNq for BoxNq { type Out = CtTarget; type Chk = NeedMark[BoxOne.Out] }
                impl RtNq for BoxNq { type Out = RtTarget }
                type DummyInSnap interface { type X; type Chk1; type Chk2 }; type RtDum interface { type X }
                impl DummyInSnap for BoxDum { type X = int; type Chk1 = NeedMark[BoxOne.Out]; type Chk2 = NeedMark[BoxNq.Out] }
                impl RtDum for BoxDum { type X = bool }
                fn UseDum(x BoxDum.X) int { _ = x; return 0 }
                "#,
                "; type ChkNq",
                "type ChkNq = NeedMark[BoxNq.Out];",
            )
        } else {
            ("", "", "")
        };
        format!(
            r#"
            {preamble}
            {pairs}
            type BoxIso struct {{}}; type BoxBad1 struct {{}}; type BoxBad2 struct {{}}; type BoxS1 struct {{}}
            type IHIso interface {{ type Z; type Chk }}; type RHIso interface {{ type Z }}
            impl IHIso for BoxIso {{ type Z = int; type Chk = NeedMark[BoxOne.Out] }}
            impl RHIso for BoxIso {{ type Z = CtVal }}
            {nq_decls}
            type BadIso1 interface {{ type Out; type Chk }}; type RtBad1 interface {{ type Out }}
            impl BadIso1 for BoxBad1 {{ type Out = CtTarget; type Chk = NeedMark[BoxOne.Out] }}
            impl RtBad1 for BoxBad1 {{ type Out = RtTarget }}
            type BadIso2 interface {{ type Out; type Chk }}; type RtBad2 interface {{ type Out }}
            impl BadIso2 for BoxBad2 {{ type Out = CtTarget; type Chk = NeedMark[BoxOne.Out] }}
            impl RtBad2 for BoxBad2 {{ type Out = RtTarget }}

            type SubS1 interface {{ type X; type ChkH; type ChkO; type ChkB1; type ChkB2 {nq_if} }}
            type SubS1Fb interface {{ type X }}
            impl SubS1 for BoxS1 {{
                type X = int
                type ChkH = NeedGate[{gate}]
                type ChkO = NeedMark[BoxOne.Out]
                type ChkB1 = NeedMark[BoxBad1.Out]
                type ChkB2 = NeedMark[BoxBad2.Out]
                {nq_bind}
            }}
            impl SubS1Fb for BoxS1 {{ type X = bool }}
            fn UseS1(x BoxS1.X) int {{ return x }}
            macro Keep(x Ast) Ast {{ return x }}
            fn Run() int {{ return UseS1(Keep!(42)) }}
            "#
        )
    };

    // P2_3: 3 real competing pairs [1,0,1] + IHIso + 2 BadIso
    {
        let tmpl = build_p2_pairs(&[true, false, true], false);
        assert_eq!(run_jit("p2_3_ctrl", &tmpl.replace("__CT__", "int")).0, 42);
        let (v, ast) = run_jit("p2_3_macro", &tmpl.replace("__CT__", "Ast"));
        assert_eq!(v, 42);
        assert!(
            ast.contains("Impl SubS1 for BoxS1")
                && ast.contains("Impl IHIso for BoxIso")
                && ast.contains("Impl SubA1 for BoxH1")
                && ast.contains("Impl SubA2 for BoxH2")
                && ast.contains("Impl SubA3 for BoxH3")
                && !ast.contains("Impl BadIso1 for BoxBad1")
                && !ast.contains("Impl BadIso2 for BoxBad2")
                && !ast.contains("Impl CtW1")
                && !ast.contains("Impl CtW2")
                && !ast.contains("Impl CtW3"),
            "P2_3 failed AST assertions:\n{ast}"
        );
    }

    // P2_2: 2 real competing pairs [1,0] + IHIso + non-quiet BadNq + 2 BadIso
    {
        let tmpl = build_p2_pairs(&[true, false], true);
        assert_eq!(run_jit("p2_2_ctrl", &tmpl.replace("__CT__", "int")).0, 42);
        let (v, ast) = run_jit("p2_2_macro", &tmpl.replace("__CT__", "Ast"));
        assert_eq!(v, 42);
        assert!(
            ast.contains("Impl SubS1 for BoxS1")
                && ast.contains("Impl IHIso for BoxIso")
                && ast.contains("Impl SubA1 for BoxH1")
                && ast.contains("Impl SubA2 for BoxH2")
                && !ast.contains("Impl BadNq for BoxNq")
                && !ast.contains("Impl BadIso1 for BoxBad1")
                && !ast.contains("Impl BadIso2 for BoxBad2"),
            "P2_2 failed AST assertions:\n{ast}"
        );
    }

    // R2_ATK_iso_omitted: (BadA <-> BadB) both poisoning SubS1 + non-quiet IH1_nq + IH2..4 + 2 BadIso
    {
        let tmpl = format!(
            r#"
            {preamble}
            type BoxAB struct {{}}; type BoxH1 struct {{}}; type BoxH2 struct {{}}; type BoxH3 struct {{}}; type BoxH4 struct {{}}
            type BoxDum struct {{}}; type BoxBad1 struct {{}}; type BoxBad2 struct {{}}; type BoxS1 struct {{}}

            type BadA interface {{ type Out; type Y; type Chk; type ChkO }}; type RtBA interface {{ type Out; type Y }}
            impl BadA for BoxAB {{ type Out = CtTarget; type Y = CtVal; type Chk = NeedMark[BoxAB.Z]; type ChkO = NeedMark[BoxOne.Out] }}
            impl RtBA for BoxAB {{ type Out = RtTarget; type Y = int }}
            type BadB interface {{ type Out; type Z; type Chk; type ChkO }}; type RtBB interface {{ type Z }}
            impl BadB for BoxAB {{ type Out = CtTarget; type Z = CtVal; type Chk = NeedMark[BoxAB.Y]; type ChkO = NeedMark[BoxOne.Out] }}
            impl RtBB for BoxAB {{ type Z = int }}

            type IH1 interface {{ type Z; type Out; type Chk }}; type RH1 interface {{ type Z; type Out }}
            impl IH1 for BoxH1 {{ type Z = int; type Out = CtTarget; type Chk = NeedMark[BoxOne.Out] }}
            impl RH1 for BoxH1 {{ type Z = CtVal; type Out = RtTarget }}
            type DummyInSnap interface {{ type X; type Chk1; type Chk2 }}; type RtDum interface {{ type X }}
            impl DummyInSnap for BoxDum {{ type X = int; type Chk1 = NeedMark[BoxOne.Out]; type Chk2 = NeedMark[BoxH1.Out] }}
            impl RtDum for BoxDum {{ type X = bool }}

            type IH2 interface {{ type Z; type Chk }}; type RH2 interface {{ type Z }}
            impl IH2 for BoxH2 {{ type Z = int; type Chk = NeedMark[BoxOne.Out] }}
            impl RH2 for BoxH2 {{ type Z = CtVal }}
            type IH3 interface {{ type Z; type Chk }}; type RH3 interface {{ type Z }}
            impl IH3 for BoxH3 {{ type Z = int; type Chk = NeedMark[BoxOne.Out] }}
            impl RH3 for BoxH3 {{ type Z = CtVal }}
            type IH4 interface {{ type Z; type Chk }}; type RH4 interface {{ type Z }}
            impl IH4 for BoxH4 {{ type Z = int; type Chk = NeedMark[BoxOne.Out] }}
            impl RH4 for BoxH4 {{ type Z = CtVal }}

            type BadIso1 interface {{ type Out; type Chk }}; type RtBad1 interface {{ type Out }}
            impl BadIso1 for BoxBad1 {{ type Out = CtTarget; type Chk = NeedMark[BoxOne.Out] }}
            impl RtBad1 for BoxBad1 {{ type Out = RtTarget }}
            type BadIso2 interface {{ type Out; type Chk }}; type RtBad2 interface {{ type Out }}
            impl BadIso2 for BoxBad2 {{ type Out = CtTarget; type Chk = NeedMark[BoxOne.Out] }}
            impl RtBad2 for BoxBad2 {{ type Out = RtTarget }}

            type SubS1 interface {{ type X; type ChkH; type ChkAB; type ChkO; type ChkB1; type ChkB2 }}
            type SubS1Fb interface {{ type X }}
            impl SubS1 for BoxS1 {{
                type X = int
                type ChkH = NeedGate[Pair[GateIntOut[Pair[BoxH1.Z, BoxH2.Z]], GateIntOut[Pair[BoxH3.Z, BoxH4.Z]]]]
                type ChkAB = NeedMark[BoxAB.Out]
                type ChkO = NeedMark[BoxOne.Out]
                type ChkB1 = NeedMark[BoxBad1.Out]
                type ChkB2 = NeedMark[BoxBad2.Out]
            }}
            impl SubS1Fb for BoxS1 {{ type X = bool }}
            fn UseS1(x BoxS1.X) int {{ return x }}
            macro Keep(x Ast) Ast {{ return x }}
            fn Run() int {{ return UseS1(Keep!(42)) }}
            "#
        );
        assert_eq!(
            run_jit("r2_iso_omitted_ctrl", &tmpl.replace("__CT__", "int")).0,
            42
        );
        let (v, ast) = run_jit("r2_iso_omitted_macro", &tmpl.replace("__CT__", "Ast"));
        assert_eq!(v, 42);
        assert!(
            ast.contains("Impl SubS1 for BoxS1")
                && ast.contains("Impl IH1 for BoxH1")
                && ast.contains("Impl IH2 for BoxH2")
                && ast.contains("Impl IH3 for BoxH3")
                && ast.contains("Impl IH4 for BoxH4")
                && !ast.contains("Impl BadA for BoxAB")
                && !ast.contains("Impl BadB for BoxAB")
                && !ast.contains("Impl BadIso1 for BoxBad1")
                && !ast.contains("Impl BadIso2 for BoxBad2"),
            "R2_ATK_iso_omitted failed AST assertions:\n{ast}"
        );
    }
}

/// M4a Iter 19 — `ITER18-CHAL2-DEFECT-4`: Precise compat-dynamic base analysis in `relevant_compat`
/// (zero `QHelp` flood!) with 16 REAL `QHelp`s (each having `fn UseQ{q}(x BoxQ{q}.X)` so they truly
/// enter `compat`) + 2 `BadIso`s across static alias (`AliasH1.X`), generic alias (`Id[BoxH1].X`),
/// non-compat chained assoc (`BoxWrap.Inner.X`), compat-chained assoc (`Box1.Mid.X`), and alias-to-compat
/// (`AliasT.Mid.X`)!
#[test]
fn regression_m4a_iter19_defect4_precise_compat_dynamic_base() {
    let run_jit = |label: &str, src: &str| -> (i64, String) {
        let mut out = mink_driver::check_source(&format!("{label}.mink"), src);
        assert!(
            !out.has_errors(),
            "`{label}` expected 0 errors, got:\n{}",
            out.render_diagnostics_plain()
        );
        let ast = out.format_ast();
        let jit = out
            .compile_jit()
            .unwrap_or_else(|| panic!("`{label}` JIT failed"));
        (jit.call_i64("Run"), ast)
    };

    let build_d4 = |extra_defs: &str, h1_expr: &str| -> String {
        let mut qhelps = String::new();
        for q in 1..=16 {
            qhelps.push_str(&format!(
                r#"
                type BoxQ{q} struct {{}}
                type QHelp{q} interface {{ type X; type Chk }}; type RQH{q} interface {{ type X }}
                impl QHelp{q} for BoxQ{q} {{ type X = int; type Chk = NeedMark[BoxOne.Out] }}
                impl RQH{q} for BoxQ{q} {{ type X = bool }}
                fn UseQ{q}(x BoxQ{q}.X) int {{ _ = x; return 0 }}
                "#
            ));
        }
        format!(
            r#"
            package main
            type Mark interface {{ type Tag }}
            type NeedMark[T Mark] struct {{ V T }}
            type CtTarget struct {{}}; type RtTarget struct {{}}; type CtVal struct {{}}
            impl Mark for CtTarget {{ type Tag = __CT__ }}
            impl Mark for CtVal {{ type Tag = __CT__ }}
            impl Mark for RtTarget {{ type Tag = int }}
            impl Mark for int {{ type Tag = int }}
            type Pair[A, B] struct {{ A A; B B }}
            type OkMark interface {{ type M }}
            impl OkMark for Pair[int, int] {{ type M = RtTarget }}
            impl OkMark for Pair[bool, bool] {{ type M = CtTarget }}
            impl OkMark for Pair[int, bool] {{ type M = CtTarget }}
            impl OkMark for Pair[bool, int] {{ type M = CtTarget }}
            type OkOut[T OkMark] = T.M

            type BoxOne struct {{}}
            type CtOne interface {{ type Out; type Chk }}; type RtOne interface {{ type Out }}
            impl CtOne for BoxOne {{ type Out = CtTarget; type Chk = NeedMark[CtVal] }}
            impl RtOne for BoxOne {{ type Out = RtTarget }}

            {qhelps}

            type BoxH1 struct {{}}; type BoxH2 struct {{}}; type BoxS1 struct {{}}
            type BoxBad1 struct {{}}; type BoxBad2 struct {{}}
            type IH1 interface {{ type X; type Chk }}; type RH1 interface {{ type X }}
            impl IH1 for BoxH1 {{ type X = int; type Chk = NeedMark[BoxOne.Out] }}
            impl RH1 for BoxH1 {{ type X = bool }}
            type IH2 interface {{ type X; type Chk }}; type RH2 interface {{ type X }}
            impl IH2 for BoxH2 {{ type X = int; type Chk = NeedMark[BoxOne.Out] }}
            impl RH2 for BoxH2 {{ type X = bool }}
            {extra_defs}

            type BadIso1 interface {{ type Out; type Chk }}; type RtBad1 interface {{ type Out }}
            impl BadIso1 for BoxBad1 {{ type Out = CtTarget; type Chk = NeedMark[BoxOne.Out] }}
            impl RtBad1 for BoxBad1 {{ type Out = RtTarget }}
            type BadIso2 interface {{ type Out; type Chk }}; type RtBad2 interface {{ type Out }}
            impl BadIso2 for BoxBad2 {{ type Out = CtTarget; type Chk = NeedMark[BoxOne.Out] }}
            impl RtBad2 for BoxBad2 {{ type Out = RtTarget }}

            type SubA1 interface {{ type X; type ChkH; type ChkOne; type ChkB1; type ChkB2 }}
            type SubB1 interface {{ type X }}
            impl SubA1 for BoxS1 {{
                type X = int
                type ChkH = NeedMark[OkOut[Pair[{h1_expr}, BoxH2.X]]]
                type ChkOne = NeedMark[BoxOne.Out]
                type ChkB1 = NeedMark[BoxBad1.Out]
                type ChkB2 = NeedMark[BoxBad2.Out]
            }}
            impl SubB1 for BoxS1 {{ type X = bool }}
            fn UseS1(x BoxS1.X) int {{ return x }}
            macro Keep(x Ast) Ast {{ return x }}
            fn Run() int {{ return UseS1(Keep!(42)) }}
            "#
        )
    };

    let cases = [
        (
            "d4_static_type_alias",
            "type AliasH1 = BoxH1",
            "AliasH1.X",
            false,
        ),
        (
            "d4_generic_type_alias",
            "type Id[T] = T",
            "Id[BoxH1].X",
            false,
        ),
        (
            "d4_non_compat_chained_assoc",
            "type BoxWrap struct {}\ntype WrapI interface { type Inner }\nimpl WrapI for BoxWrap { type Inner = BoxH1 }",
            "BoxWrap.Inner.X",
            false,
        ),
        (
            "d4_compat_chained_assoc",
            r#"
            type Box1 struct {}; type BoxOther struct {}
            type MidOther interface { type X }
            impl MidOther for BoxOther { type X = bool }
            type MidCompat interface { type Mid; type Chk }; type MidFb interface { type Mid }
            impl MidCompat for Box1 { type Mid = BoxH1; type Chk = NeedMark[BoxOne.Out] }
            impl MidFb for Box1 { type Mid = BoxOther }
            fn UseMid(x Box1.Mid) int { _ = x; return 0 }
            "#,
            "Box1.Mid.X",
            true,
        ),
        (
            "d4_alias_to_compat_chained_assoc",
            r#"
            type Box1 struct {}; type BoxOther struct {}
            type AliasT = Box1
            type MidOther interface { type X }
            impl MidOther for BoxOther { type X = bool }
            type MidCompat interface { type Mid; type Chk }; type MidFb interface { type Mid }
            impl MidCompat for Box1 { type Mid = BoxH1; type Chk = NeedMark[BoxOne.Out] }
            impl MidFb for Box1 { type Mid = BoxOther }
            fn UseMid(x Box1.Mid) int { _ = x; return 0 }
            "#,
            "AliasT.Mid.X",
            true,
        ),
    ];

    for (label, extra, h1_expr, has_mid) in cases {
        let tmpl = build_d4(extra, h1_expr);
        assert_eq!(
            run_jit(&format!("{label}_ctrl"), &tmpl.replace("__CT__", "int")).0,
            42
        );
        let (v, ast) = run_jit(&format!("{label}_macro"), &tmpl.replace("__CT__", "Ast"));
        assert_eq!(v, 42);
        assert!(
            ast.contains("Impl SubA1 for BoxS1")
                && ast.contains("Impl IH1 for BoxH1")
                && ast.contains("Impl IH2 for BoxH2")
                && (!has_mid || ast.contains("Impl MidCompat for Box1"))
                && !ast.contains("Impl BadIso1 for BoxBad1")
                && !ast.contains("Impl BadIso2 for BoxBad2")
                && !ast.contains("Impl CtOne for BoxOne"),
            "`{label}` failed AST assertions:\n{ast}"
        );
    }
}

/// M4a Iter 19 — `ITER18-CHAL2-DEFECT-5`: `P2_6` (5-cycle + `CtDec1` + 4 REAL competing pairs
/// `[1,0,1,0]` where BOTH `CtW{k}` AND `SubA{k}` define `type Z` + `IHIso` + `BadIso1`),
/// tested with `CtDec1` BOTH before AND after the 5-cycle, plus `__CT__ = int` control!
#[test]
fn regression_m4a_iter19_defect5_5cyc_4real_pairs_ihiso_badiso() {
    let run_jit = |label: &str, src: &str| -> (i64, String) {
        let mut out = mink_driver::check_source(&format!("{label}.mink"), src);
        assert!(
            !out.has_errors(),
            "`{label}` expected 0 errors, got:\n{}",
            out.render_diagnostics_plain()
        );
        let ast = out.format_ast();
        let jit = out
            .compile_jit()
            .unwrap_or_else(|| panic!("`{label}` JIT failed"));
        (jit.call_i64("Run"), ast)
    };

    let build_p2_6 = |decoy_after: bool| -> String {
        let order = [true, false, true, false];
        let mut helpers = String::new();
        for (idx, &ctw_first) in order.iter().enumerate() {
            let k = 6 + idx;
            let ctw = format!(
                r#"
                type CtW{k} interface {{ type Out; type Z; type Chk }}; type RtW{k} interface {{ type Out }}
                impl CtW{k} for BoxH{k} {{ type Out = CtTarget; type Z = CtVal; type Chk = NeedMark[BoxH{k}.Y] }}
                impl RtW{k} for BoxH{k} {{ type Out = RtTarget }}
                "#
            );
            let sub = format!(
                r#"
                type SubA{k} interface {{ type Z; type Y; type Chk }}; type SubB{k} interface {{ type Z; type Y }}
                impl SubA{k} for BoxH{k} {{ type Z = int; type Y = CtVal; type Chk = NeedMark[BoxH{k}.Out] }}
                impl SubB{k} for BoxH{k} {{ type Z = CtVal; type Y = int }}
                "#
            );
            helpers.push_str(&format!("type BoxH{k} struct {{}}\n"));
            if ctw_first {
                helpers.push_str(&format!("{ctw}\n{sub}\n"));
            } else {
                helpers.push_str(&format!("{sub}\n{ctw}\n"));
            }
        }
        let decoy_block = r#"
            type CtDecoy interface { type Out; type ChkO; type ChkC }; type RtDecoy interface { type Out }
            impl CtDecoy for BoxDecoy { type Out = CtTarget; type ChkO = NeedMark[BoxOne1.Out]; type ChkC = NeedMark[BoxC1.Z] }
            impl RtDecoy for BoxDecoy { type Out = RtTarget }
        "#;
        let (dec_before, dec_after) = if decoy_after {
            ("", decoy_block)
        } else {
            (decoy_block, "")
        };
        let mut cyc_rest = String::new();
        for i in 2..=5 {
            let next = if i == 5 { 1 } else { i + 1 };
            cyc_rest.push_str(&format!(
                r#"
                type SubA{i} interface {{ type Z; type ChkO; type Peer }}; type SubB{i} interface {{ type Z }}
                impl SubA{i} for BoxC{i} {{ type Z = int; type ChkO = NeedMark[BoxOne1.Out]; type Peer = NeedMark[BoxC{next}.Z] }}
                impl SubB{i} for BoxC{i} {{ type Z = CtVal }}
                "#
            ));
        }
        format!(
            r#"
            package main
            type Mark interface {{ type Tag }}
            type NeedMark[T Mark] struct {{ V T }}
            type CtTarget struct {{}}; type RtTarget struct {{}}; type CtVal struct {{}}
            impl Mark for CtTarget {{ type Tag = __CT__ }}
            impl Mark for CtVal {{ type Tag = __CT__ }}
            impl Mark for RtTarget {{ type Tag = int }}
            impl Mark for int {{ type Tag = int }}
            type Pair[A, B] struct {{ A A; B B }}
            type GateInt interface {{ type G }}
            impl GateInt for Pair[int, int] {{ type G = int }}
            impl GateInt for Pair[int, CtVal] {{ type G = CtVal }}
            impl GateInt for Pair[CtVal, int] {{ type G = CtVal }}
            impl GateInt for Pair[CtVal, CtVal] {{ type G = CtVal }}
            type GateIntOut[T GateInt] = T.G
            type NeedGate[T GateInt] = NeedMark[T.G]

            type BoxOne1 struct {{}}
            type CtOne1 interface {{ type Out; type Chk }}; type RtOne1 interface {{ type Out }}
            impl CtOne1 for BoxOne1 {{ type Out = CtTarget; type Chk = NeedMark[CtVal] }}
            impl RtOne1 for BoxOne1 {{ type Out = RtTarget }}

            {helpers}

            type BoxIso struct {{}}; type BoxBad1 struct {{}}; type BoxDecoy struct {{}}
            type IHIso interface {{ type Z; type Chk }}; type RHIso interface {{ type Z }}
            impl IHIso for BoxIso {{ type Z = int; type Chk = NeedMark[BoxOne1.Out] }}
            impl RHIso for BoxIso {{ type Z = CtVal }}
            type BadIso1 interface {{ type Out; type Chk }}; type RtBad1 interface {{ type Out }}
            impl BadIso1 for BoxBad1 {{ type Out = CtTarget; type Chk = NeedMark[BoxOne1.Out] }}
            impl RtBad1 for BoxBad1 {{ type Out = RtTarget }}

            type BoxC1 struct {{}}; type BoxC2 struct {{}}; type BoxC3 struct {{}}; type BoxC4 struct {{}}; type BoxC5 struct {{}}
            {dec_before}
            type SubA1 interface {{ type X; type Z; type Peer; type ChkH; type ChkI; type ChkO; type ChkD; type ChkB }}
            type SubB1 interface {{ type X; type Z }}
            impl SubA1 for BoxC1 {{
                type X = int; type Z = int
                type Peer = NeedMark[BoxC2.Z]
                type ChkH = NeedGate[Pair[GateIntOut[Pair[BoxH6.Z, BoxH7.Z]], GateIntOut[Pair[BoxH8.Z, BoxH9.Z]]]]
                type ChkI = NeedMark[BoxIso.Z]
                type ChkO = NeedMark[BoxOne1.Out]
                type ChkD = NeedMark[BoxDecoy.Out]
                type ChkB = NeedMark[BoxBad1.Out]
            }}
            impl SubB1 for BoxC1 {{ type X = bool; type Z = CtVal }}
            {cyc_rest}
            {dec_after}
            fn UseC(x BoxC1.X) int {{ return x }}
            macro Keep(x Ast) Ast {{ return x }}
            fn Run() int {{ return UseC(Keep!(42)) }}
            "#
        )
    };

    for (label, decoy_after) in [
        ("p2_6_decoy_before_5cyc", false),
        ("p2_6_decoy_after_5cyc", true),
    ] {
        let tmpl = build_p2_6(decoy_after);
        assert_eq!(
            run_jit(&format!("{label}_ctrl"), &tmpl.replace("__CT__", "int")).0,
            42
        );
        let (v, ast) = run_jit(&format!("{label}_macro"), &tmpl.replace("__CT__", "Ast"));
        assert_eq!(v, 42);
        for i in 1..=5 {
            assert!(
                ast.contains(&format!("Impl SubA{i} for BoxC{i}")),
                "`{label}` must keep SubA{i}:\n{ast}"
            );
        }
        for k in 6..=9 {
            assert!(
                ast.contains(&format!("Impl SubA{k} for BoxH{k}"))
                    && !ast.contains(&format!("Impl CtW{k}")),
                "`{label}` must keep SubA{k} and strip CtW{k}:\n{ast}"
            );
        }
        assert!(
            ast.contains("Impl IHIso for BoxIso")
                && !ast.contains("Impl CtDecoy for BoxDecoy")
                && !ast.contains("Impl BadIso1 for BoxBad1")
                && !ast.contains("Impl CtOne1 for BoxOne1"),
            "`{label}` must keep IHIso and strip CtDecoy/BadIso1/CtOne1:\n{ast}"
        );
    }
}
