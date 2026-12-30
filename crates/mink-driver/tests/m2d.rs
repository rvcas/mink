use std::os::unix::fs::PermissionsExt;
use std::path::PathBuf;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use mink_sema::Storage;
use mink_test_support::{
    compile_aot_object_packages, indoc::indoc, jit, jit_packages, snapshot_ast, snapshot_diag,
    snapshot_diag_packages, snapshot_mir,
};

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);
static GC_STATS_LOCK: Mutex<()> = Mutex::new(());

fn unique_temp_path(label: &str) -> PathBuf {
    let n = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!("mink_m2d_{}_{}_{}", std::process::id(), label, n))
}

fn assert_has_diag(label: &str, src: &str, expected_code: &str) {
    let out = mink_driver::check_source("test.mink", src);
    let codes: Vec<&str> = out
        .diagnostics
        .iter()
        .filter_map(|d| d.code.as_deref())
        .collect();
    assert!(
        codes.contains(&expected_code),
        "[{label}] expected diagnostic `{expected_code}`, got {codes:?}\n{}",
        out.render_diagnostics_plain()
    );
}

fn assert_has_diag_packages(label: &str, files: &[(&str, &str)], expected_code: &str) {
    let out = mink_driver::check_packages(files);
    let codes: Vec<&str> = out
        .diagnostics
        .iter()
        .filter_map(|d| d.code.as_deref())
        .collect();
    assert!(
        codes.contains(&expected_code),
        "[{label}] expected diagnostic `{expected_code}`, got {codes:?}\n{}",
        out.render_diagnostics_plain()
    );
}

// ============================================================================
// 1. Snapshots (AST, MIR, Diagnostics) — m2d__*.snap ONLY
// ============================================================================

#[test]
fn ast_package_var_globals() {
    snapshot_ast!(
        "ast_package_var_globals",
        r#"
            package main

            var Counter int = 0
            var Inferred = 42
            var _ = Counter + Inferred

            var (
                Name string = "mink"
                Items = []int{1, 2, 3}
                Opt Option[int] = None
            )

            var ()

            fn Bump() int {
                Counter += 1
                return Counter
            }
        "#
    );
}

#[test]
fn mir_package_var_globals_and_pkg_init() {
    snapshot_mir!(
        "mir_package_var_globals_and_pkg_init",
        r#"
            package main

            var Scalar int = 10
            var Doubled = Scalar * 2
            var Label string = "hi"

            fn Read() int {
                Scalar += 1
                return Scalar + Doubled + len(Label)
            }
        "#
    );
}

#[test]
fn diag_parser_m2d_var_errors() {
    snapshot_diag!(
        "diag_parser_m2d_var_errors",
        r#"
            package main

            var X
            var A, B = 1, 2
            var Bad := 3
            var (
                +
                Ok = 10
            )

            fn Keep() int {
                return Ok
            }
        "#
    );
}

#[test]
fn diag_sema_m2d_var_decl_and_mutability_errors() {
    snapshot_diag!(
        "diag_sema_m2d_var_decl_and_mutability_errors",
        r#"
            package main

            var Uninit int
            var (
                Good = 1
                Missing string
            )
            var VoidVar = noop()
            var UninferredNone = None
            var Mismatch int = "nope"
            var Dup = 1
            var Dup = 2
            const C = 10
            var C = 20
            var BadConst = 5
            const FromVar = BadConst

            fn noop() {}

            fn MutateConst() {
                C = 99
            }
        "#
    );
}

#[test]
fn diag_sema_m2d_init_cycles_e0418() {
    snapshot_diag!(
        "diag_sema_m2d_init_cycles_e0418",
        r#"
            package main

            var SelfA int = SelfA + 1

            var MutA = MutB + 1
            var MutB = MutA + 1
            var NonCycleDependent = MutA + 5

            var FnA int = getB()
            var FnB int = getA()

            fn getA() int { return FnA }
            fn getB() int { return FnB }
        "#
    );
}

#[test]
fn diag_macro_purity_e0419() {
    snapshot_diag!(
        "diag_macro_purity_e0419",
        r#"
            package main

            var Counter int = 1

            macro ReadGlobal() Ast {
                _ = Counter
                return ast_parse_expr("0")
            }

            fn main() int {
                return ReadGlobal!()
            }
        "#
    );
}

#[test]
fn diag_sema_m2d_cross_pkg_visibility_e0261() {
    snapshot_diag_packages!(
        "diag_sema_m2d_cross_pkg_visibility_e0261",
        [
            "secret/secret.mink" => r#"
                package secret

                var hidden int = 7
                var Exported int = 10
            "#,
            "main.mink" => r#"
                package main

                import "secret"

                fn Bad() int {
                    secret.hidden = 9
                    return secret.hidden + secret.Exported
                }
            "#,
        ]
    );
}

// ============================================================================
// 2. Semantic Diagnostics Matrix (Collisions, Bounds, Object Safety, Layout, E0418, E0419)
// ============================================================================

#[test]
fn diag_sema_m2d_collisions_bounds_layout_and_cycles_matrix() {
    // 1. Collisions with fn, type, and same-file import alias -> E0201.
    assert_has_diag(
        "var_collides_with_fn",
        indoc! {r#"
            package main
            fn Foo() int { return 1 }
            var Foo = 2
        "#},
        "E0201",
    );
    assert_has_diag(
        "var_collides_with_struct",
        indoc! {r#"
            package main
            type Point struct { X int }
            var Point = 1
        "#},
        "E0201",
    );
    assert_has_diag_packages(
        "var_collides_with_same_file_import",
        &[
            ("util/u.mink", "package util\nvar V = 1\n"),
            ("main.mink", "package main\nimport \"util\"\nvar util = 2\n"),
        ],
        "E0201",
    );
    // Sibling file duplicate global -> E0201.
    assert_has_diag_packages(
        "dup_global_across_sibling_files",
        &[
            ("a.mink", "package main\nvar Shared = 1\n"),
            ("b.mink", "package main\nvar Shared = 2\n"),
        ],
        "E0201",
    );

    // 2. Uninferred `Ok(1)` -> E0245; `#[derive(Clone)] var` -> E0275.
    assert_has_diag(
        "uninferred_ok",
        indoc! {r#"
            package main
            var R = Ok(1)
        "#},
        "E0245",
    );
    assert_has_diag(
        "derive_on_var",
        indoc! {r#"
            package main
            #[derive(Clone)]
            var X = 1
        "#},
        "E0275",
    );

    // 3. Unsatisfied bound on global type -> E0256; non-object-safe interface -> E0255.
    assert_has_diag(
        "global_unsatisfied_bound",
        indoc! {r#"
            package main
            type Show interface { fn Show(self) int }
            type Box[T Show] struct { V T }
            type NoShow struct { X int }
            var B Box[NoShow] = Box[NoShow]{V: NoShow{X: 1}}
        "#},
        "E0256",
    );
    assert_has_diag(
        "global_non_object_safe_iface",
        indoc! {r#"
            package main
            type CloneLike interface { fn Clone(self) Self }
            type S struct { X int }
            impl CloneLike for S { fn Clone(self) Self { return self } }
            var C CloneLike = S{X: 1}
        "#},
        "E0255",
    );

    // 4. Oversized GC-traceable global array -> E0403 cleanly (no panic!).
    assert_has_diag(
        "global_gc_bitmap_limit",
        indoc! {r#"
            package main
            var Huge [600000]string = ["x"; 600000]
        "#},
        "E0403",
    );

    // 5. Transitive closure cycle -> E0418; cross-pkg private global fn-call & addr-of -> E0261.
    assert_has_diag(
        "closure_init_cycle",
        indoc! {r#"
            package main
            var F fn() int = fn() int { return X }
            var X int = F()
        "#},
        "E0418",
    );
    assert_has_diag_packages(
        "cross_pkg_private_global_call_and_addr",
        &[
            (
                "cb/cb.mink",
                indoc! {r#"
                    package cb
                    var privFn fn(int) int = fn(x int) int { return x + 1 }
                    var privVal int = 3
                "#},
            ),
            (
                "main.mink",
                indoc! {r#"
                    package main
                    import "cb"
                    fn Use() int {
                        p := &cb.privVal
                        return cb.privFn(*p)
                    }
                "#},
            ),
        ],
        "E0261",
    );

    // 6. Cross-package macro purity violation -> E0419.
    assert_has_diag_packages(
        "cross_pkg_macro_purity_e0419",
        &[
            ("cfg/cfg.mink", "package cfg\nvar Flag int = 1\n"),
            (
                "main.mink",
                indoc! {r#"
                    package main
                    import "cfg"
                    macro Bad() Ast {
                        _ = cfg.Flag
                        return ast_parse_expr("0")
                    }
                    fn main() int { return Bad!() }
                "#},
            ),
        ],
        "E0419",
    );

    // 7. `const C = pkg.Global` rejected with E0291; `var Bad Ast = ...` rejected with E0202.
    assert_has_diag_packages(
        "const_from_pkg_global_e0291",
        &[
            ("cfg/cfg.mink", "package cfg\nvar N int = 5\n"),
            (
                "main.mink",
                "package main\nimport \"cfg\"\nconst C = cfg.N\n",
            ),
        ],
        "E0291",
    );
    assert_has_diag(
        "var_ast_intrinsic_in_runtime_e0276",
        indoc! {r#"
            package main
            var Bad Ast = ast_parse_expr("1")
        "#},
        "E0276",
    );
}

// ============================================================================
// 3. Execution Tests: All Types, Blank `_`, Descoped F15, Macros, Isolation
// ============================================================================

#[test]
fn exec_f16_all_types_blank_descoped_f15_and_reserved_names() {
    let prog = jit!(
        r#"
            package main

            type Point struct {
                X int
                Y int
            }

            type Empty struct {}

            type UserId int

            type PairAlias = (int, string)

            type Reader interface {
                fn Read(self) int
            }

            type ReadPlus interface {
                Reader
                fn Extra(self) int
            }

            type Src struct {
                V int
            }

            impl Reader for Src {
                fn Read(self) int { return self.V }
            }

            impl ReadPlus for Src {
                fn Extra(self) int { return self.V * 2 }
            }

            var SideLog = []int{}

            fn record(v int) int {
                SideLog = append(SideLog, v)
                return v
            }

            // Blank `_` globals execute side effects in order without colliding.
            var _ = record(10)
            var _ = record(20)

            // Typed & inferred globals across every Mink type family.
            var GInt = 42
            var GF64 f64 = 1.5
            var GBool = true
            var GRune rune = 'Z'
            var GStr = "mink"
            var GStruct = Point{X: 3, Y: 4}
            var GTuple PairAlias = (7, "ok")
            var GArr = [3]int{1, 2, 3}
            var GArrInfer = [...]int{10, 20}
            var GArrRep = [5; 4]
            var GSlice = []int{9, 8}
            var GMap = map[string]int{"a": 11, "b": 22}
            var GChan = make(chan int, 2)
            var GOpt Option[int] = Some(100)
            var GNone Option[int] = None
            var GRes Result[int, string] = Ok(55)
            var GSub ReadPlus = Src{V: 6}
            var GSuper Reader = GSub
            var GNewtype UserId = UserId(13)
            var GEmpty1 = Empty{}
            var GEmpty2 = Empty{}
            var GZeroArr = [0]int{}
            var GFn fn(int) int = fn(x int) int { return x + GInt }
            var errno int = 99
            var stdout int = 88

            // `F15` is descoped: `fn init` is an ordinary function that does NOT auto-run.
            var InitRan int = 0
            fn init() {
                InitRan = 999
            }

            // User function named `__mink_pkg_init` must not collide with synthetic pkg init.
            fn __mink_pkg_init() int {
                return 77
            }

            fn Run() int {
                if InitRan != 0 {
                    return -1
                }
                if len(SideLog) != 2 || SideLog[0] != 10 || SideLog[1] != 20 {
                    return -2
                }
                GChan <- 33
                got_ch := 0
                match <-GChan {
                    Some(v) => { got_ch = v }
                    None => { return -3 }
                }
                opt_v := 0
                match GOpt {
                    Some(v) => { opt_v = v }
                    None => { return -4 }
                }
                match GNone {
                    Some(_) => { return -5 }
                    None => {}
                }
                res_v := 0
                match GRes {
                    Ok(v) => { res_v = v }
                    Err(_) => { return -6 }
                }
                // Zero-sized globals have valid non-null addresses.
                p1 := &GEmpty1
                p2 := &GEmpty2
                p3 := &GZeroArr
                _ = p1
                _ = p2
                _ = p3

                m_a := 0
                match GMap["a"] {
                    Some(v) => { m_a = v }
                    None => { return -7 }
                }

                sum := GInt +
                    int(GF64 * 2.0) +
                    int(GRune) +
                    len(GStr) +
                    GStruct.X + GStruct.Y +
                    GTuple.0 + len(GTuple.1) +
                    GArr[0] + GArr[1] + GArr[2] +
                    GArrInfer[0] + GArrInfer[1] +
                    GArrRep[3] +
                    GSlice[0] + GSlice[1] +
                    m_a +
                    got_ch +
                    opt_v +
                    res_v +
                    GSub.Read() + GSub.Extra() + GSuper.Read() +
                    int(GNewtype) +
                    GFn(8) +
                    errno + stdout +
                    __mink_pkg_init()
                if !GBool {
                    return -8
                }
                return sum
            }
        "#
    );
    // 42 + 3 + 90 + 4 + 7 + 9 + 6 + 30 + 5 + 17 + 11 + 33 + 100 + 55 + 24 + 13 + 50 + 99 + 88 + 77 = 763
    assert_eq!(prog.call_i64("Run"), 763);
}

#[test]
fn exec_f16_macros_with_globals_and_demand_isolation() {
    // 1. Expression macro in global initializer + declaration macro generating single & grouped `var`s
    //    + `#[derive(Clone)]` runtime global NEVER poisoning macro JIT!
    let prog = jit!(
        r#"
            package main

            macro Double(x Ast) Ast {
                s := ast_splice(x)
                return ast_parse_expr("(" + s + ") * 2")
            }

            macro GenGlobals() Ast {
                return ast_parse_decls("var GenSingle int = 100\nvar (\n  GenA = 20\n  GenB = GenA + 5\n)\n")
            }

            #[derive(Clone, Eq)]
            type Item struct {
                Val int
            }

            // Unreferenced by macros and invokes derived `.Clone()` — must NOT poison macro JIT!
            var BaseItem = Item{Val: 7}
            var ClonedItem = BaseItem.Clone()
            var MacroExprVal = Double!(21)

            GenGlobals!()

            fn Run() int {
                if !BaseItem.Eq(&ClonedItem) {
                    return -1
                }
                GenSingle += 1
                return ClonedItem.Val + MacroExprVal + GenSingle + GenA + GenB
            }
        "#
    );
    // 7 + 42 + 101 + 20 + 25 = 195
    assert_eq!(prog.call_i64("Run"), 195);
}

// ============================================================================
// 4. Execution Tests: Mutations, Aliasing, Shadowing, & Optimizer Safety
// ============================================================================

#[test]
fn exec_f16_mutations_aliasing_shadowing_and_opt_anti_regression() {
    let prog = jit!(
        r#"
            package main

            type Point struct {
                X int
                Y int
            }

            impl Point {
                fn Sum(self) int { return self.X + self.Y }
                fn Shift(*self, dx int, dy int) {
                    self.X += dx
                    self.Y += dy
                }
            }

            type Holder struct {
                Fns []fn(int) int
            }

            var G1 int = 10
            var G2 int = 20
            var GStr string = "hi"
            var GPt Point = Point{X: 3, Y: 7}
            var GTup (int, int) = (11, 22)
            var GArr [4]int = [4]int{1, 2, 3, 4}
            var GIdx int = 1
            var GPtr *Point = &GPt
            var GHolder = Holder{Fns: []fn(int) int{
                fn(x int) int { return x + 1 },
                fn(x int) int { return x * 10 },
            }}

            fn MutateG1() {
                G1 = 999
            }

            // Small helpers eligible for MIR inlining touching globals.
            fn GetG2() int {
                return G2
            }
            fn SetG2(v int) {
                G2 = v
            }

            // Optimizer anti-regression 1: copy-prop MUST NOT hoist `a := G1` across call.
            fn TestCopyPropAcrossCall() int {
                G1 = 10
                a := G1
                MutateG1()
                return a * 10000 + G1
            }

            // Optimizer anti-regression 2: intra-block copy-prop MUST NOT alias `a := G1` across `G1 = 55`.
            fn TestIntraBlockCopyProp() int {
                G1 = 42
                a := G1
                G1 = 55
                return a * 100 + G1
            }

            // Local & closure shadowing must not touch the global.
            fn TestShadowing() int {
                G1 = 77
                {
                    G1 := 5
                    G1 += 1
                    _ = G1
                }
                cl := fn() int {
                    G1 := 3
                    return G1
                }
                return G1 * 10 + cl()
            }

            fn Run() int {
                // Multi-assign swap of globals.
                G1, G2 = G2, G1
                if G1 != 20 || G2 != 10 {
                    return -1
                }
                // Compound assign on int & string globals.
                G1 += 5
                GStr += "!"
                if G1 != 25 || GStr != "hi!" {
                    return -2
                }
                // Self-referencing struct & tuple literal writes.
                GPt = Point{X: GPt.Y, Y: GPt.X}
                GTup = (GTup.1, GTup.0)
                if GPt.X != 7 || GPt.Y != 3 || GTup.0 != 22 || GTup.1 != 11 {
                    return -3
                }
                // Value method, auto-addr-of `*self` method, and auto-deref pointer global method.
                GPt.Shift(1, 2)
                if GPt.Sum() != 13 || GPtr.Sum() != 13 {
                    return -4
                }
                // Slicing global array mutates underlying global array in place.
                sl := GArr[1:3]
                sl[0] = 99
                if GArr[1] != 99 {
                    return -5
                }
                // Taking address of global field and element.
                px := &GPt.X
                *px = 50
                pe := &GArr[2]
                *pe = 88
                if GPt.X != 50 || GArr[2] != 88 {
                    return -6
                }
                // `FieldIndexCallInfo` using global index `GHolder.Fns[GIdx](6)` -> 60.
                if GHolder.Fns[GIdx](6) != 60 {
                    return -7
                }
                // Inlined global getter & setter (and non-DCE'd store).
                SetG2(123)
                if GetG2() != 123 {
                    return -8
                }
                if TestCopyPropAcrossCall() != 100999 {
                    return -9
                }
                if TestIntraBlockCopyProp() != 4255 {
                    return -10
                }
                if TestShadowing() != 773 {
                    return -11
                }
                return 1
            }
        "#
    );
    assert_eq!(prog.call_i64("Run"), 1);
}

// ============================================================================
// 5. Execution Tests: Topo-Sort (Intra-Pkg + Cross-Pkg), Cross-Pkg Globals, Symbol Isolation
// ============================================================================

#[test]
fn exec_f16_topo_sort_cross_pkg_and_symbol_isolation() {
    let prog = jit_packages!([
        "a/util/util.mink" => r#"
            package util

            var Trace = []int{}

            fn Push(v int) int {
                Trace = append(Trace, v)
                return v
            }

            // Same global name `Counter` in `a/util`, `b/util`, and `main`!
            var Counter int = Push(1)
            var Callback fn(int) int = fn(x int) int { return x + Counter }
        "#,
        "b/util/util.mink" => r#"
            package util

            import au "a/util"

            // Must initialize AFTER `a/util`!
            var Counter int = au.Push(2) + au.Counter
            var Idx int = 1

            type Box struct {
                Idx int
            }
            var BoxHolder = Box{Idx: 0}

            type Getter interface {
                fn Get(self) int
            }
            fn InvokeGetter(g Getter) int {
                return g.Get()
            }
        "#,
        "sibling.mink" => r#"
            package main

            // Sibling file in `main` sees `DepRoot` from `main.mink` and initializes after it.
            var SiblingVal = DepRoot * 3
        "#,
        "main.mink" => r#"
            package main

            import au "a/util"
            import bu "b/util"

            // Declared BEFORE `DepRoot`, depends transitively via helper + generic + boxed interface + closure!
            var Derived = computeDerived()
            var ViaGeneric = identity[int](DepRoot) + 1
            var ViaIface = bu.InvokeGetter(MainGetter{})
            var ViaClosure = closureReader()
            var DepRoot = au.Push(3) * 10
            var RecFact = fact(5)
            var Counter int = 100

            type MainGetter struct {}
            impl bu.Getter for MainGetter {
                fn Get(self) int { return DepRoot + 7 }
            }

            fn computeDerived() int {
                return DepRoot + SiblingVal
            }

            fn identity[T](x T) T {
                return x
            }

            fn closureReader() int {
                f := fn() int { return DepRoot + 2 }
                return f()
            }

            // Recursive named function called during global init is NOT a global cycle.
            fn fact(n int) int {
                if n <= 1 { return 1 }
                return n * fact(n - 1)
            }

            type Dispatch struct {
                Fns []fn(int) int
            }

            fn Run() int {
                // Cross-package init order: a/util (1) -> b/util (2) -> main (3).
                if len(au.Trace) != 3 || au.Trace[0] != 1 || au.Trace[1] != 2 || au.Trace[2] != 3 {
                    return -1
                }
                // Symbol isolation across a/util.Counter, b/util.Counter, main.Counter.
                if au.Counter != 1 || bu.Counter != 3 || Counter != 100 {
                    return -2
                }
                // Intra-package topo-sort results: DepRoot=30, SiblingVal=90, Derived=120,
                // ViaGeneric=31, ViaIface=37, ViaClosure=32, RecFact=120.
                if DepRoot != 30 || SiblingVal != 90 || Derived != 120 ||
                    ViaGeneric != 31 || ViaIface != 37 || ViaClosure != 32 || RecFact != 120 {
                    return -3
                }
                // Cross-package mutations, `+=`, `&pkg.G`, multi-assign swap, `pkg.Callback(x)`,
                // `go pkg.Callback(x)`, and `s.Fns[pkg.Idx](x)` / `s.Fns[pkg.BoxHolder.Idx](x)`.
                au.Counter += 10
                p := &bu.Counter
                *p = 50
                au.Counter, bu.Counter = bu.Counter, au.Counter
                if au.Counter != 50 || bu.Counter != 11 {
                    return -4
                }
                if au.Callback(5) != 55 {
                    return -5
                }
                ch := make(chan int, 1)
                done := fn(v int) int {
                    ch <- v
                    return v
                }
                au.Callback = done
                go au.Callback(77)
                got := 0
                match <-ch {
                    Some(v) => { got = v }
                    None => { return -6 }
                }
                if got != 77 {
                    return -7
                }
                d := Dispatch{Fns: []fn(int) int{
                    fn(x int) int { return x + 100 },
                    fn(x int) int { return x * 2 },
                }}
                if d.Fns[bu.Idx](9) != 18 || d.Fns[bu.BoxHolder.Idx](9) != 109 {
                    return -8
                }
                return 1
            }
        "#,
    ]);
    assert_eq!(prog.call_i64("Run"), 1);
}

// ============================================================================
// 6. Escape Analysis Verification (AST/Sema `Storage::Heap` + Runtime Survival)
// ============================================================================

#[test]
fn exec_f16_escape_analysis_all_global_store_forms() {
    let files: &[(&str, &str)] = &[
        (
            "cfg/cfg.mink",
            indoc! {r#"
                package cfg

                type Box struct {
                    P *int
                }

                var GP *int = initZero()
                var GBox = Box{P: initZero()}

                fn initZero() *int {
                    z := 0
                    return &z
                }
            "#},
        ),
        (
            "main.mink",
            indoc! {r#"
                package main

                import "cfg"

                type Holder struct {
                    P *int
                }

                type Speak interface {
                    fn Val(self) int
                }

                type LocalNum struct {
                    N int
                }

                impl Speak for LocalNum {
                    fn Val(self) int { return self.N }
                }

                fn mkZero() *int {
                    z := 0
                    return &z
                }

                var G1 *int = mkZero()
                var G2 *int = mkZero()
                var GH = Holder{P: mkZero()}
                var GArr [2]*int = [2]*int{mkZero(), mkZero()}
                var GTup (*int, int) = (mkZero(), 0)
                var GSlice = []int{}
                var GIface Speak = LocalNum{N: 0}

                fn storeViaHelper(p *int) {
                    G2 = p
                }

                fn Populate() {
                    x1 := 101
                    G1 = &x1

                    x2 := 102
                    cfg.GP = &x2

                    x3 := 103
                    GH.P = &x3

                    x4 := 104
                    cfg.GBox.P = &x4

                    x5 := 105
                    GArr[0] = &x5

                    x6 := 106
                    GTup.0 = &x6

                    arr7 := [2]int{107, 108}
                    GSlice = arr7[:]

                    x8 := 109
                    x9 := 110
                    GArr[1], G2 = &x8, &x9

                    x10 := 111
                    storeViaHelper(&x10)

                    locIface := LocalNum{N: 112}
                    GIface = &locIface
                }

                fn ClobberStack(n int) int {
                    buf := [64]int{0, 0, 0, 0, 0, 0, 0, 0,
                        0, 0, 0, 0, 0, 0, 0, 0,
                        0, 0, 0, 0, 0, 0, 0, 0,
                        0, 0, 0, 0, 0, 0, 0, 0,
                        0, 0, 0, 0, 0, 0, 0, 0,
                        0, 0, 0, 0, 0, 0, 0, 0,
                        0, 0, 0, 0, 0, 0, 0, 0,
                        0, 0, 0, 0, 0, 0, 0, 0}
                    if n <= 0 {
                        return buf[0]
                    }
                    buf[n % 64] = n * 1337
                    return buf[n % 64] + ClobberStack(n - 1)
                }

                fn Run() int {
                    Populate()
                    _ = ClobberStack(12)
                    gc()
                    gc()
                    return *G1 + *cfg.GP + *GH.P + *cfg.GBox.P +
                        *GArr[0] + *GTup.0 + GSlice[0] + GSlice[1] +
                        *GArr[1] + *G2 + GIface.Val()
                }
            "#},
        ),
    ];

    // Assert directly on TypedPackage that EVERY escaped local in `Populate` was promoted to `Storage::Heap`!
    let mut out = mink_driver::check_packages(files);
    assert!(
        !out.has_errors(),
        "unexpected errors:\n{}",
        out.render_diagnostics_plain()
    );
    {
        let typed = out.typed.as_ref().expect("typed package missing");
        let pop_idx = typed
            .functions
            .iter()
            .position(|f| out.interner.resolve(f.name) == "Populate")
            .expect("Populate function missing");
        for expected_heap_local in [
            "x1", "x2", "x3", "x4", "x5", "x6", "arr7", "x8", "x9", "x10", "locIface",
        ] {
            let local = typed.func_locals[pop_idx]
                .iter()
                .find(|l| out.interner.resolve(l.name) == expected_heap_local)
                .unwrap_or_else(|| panic!("missing local `{expected_heap_local}`"));
            assert_eq!(
                local.storage,
                Storage::Heap,
                "local `{expected_heap_local}` stored into global MUST escape to Storage::Heap!"
            );
        }
    }

    let prog = out.compile_jit().expect("JIT failed");
    // 101 + 102 + 103 + 104 + 105 + 106 + 107 + 108 + 109 + 111 + 112 = 1168
    // (G2 was overwritten with &x10 = 111 after &x9)
    assert_eq!(prog.call_i64("Run"), 1168);
}

// ============================================================================
// 7. GC Roots, >512B Extended Bitmap, Enum Reclamation, Concurrent WB, & JitProgram::drop
// ============================================================================

#[test]
fn exec_f16_gc_roots_ext_bitmap_enum_reclaim_and_concurrent_stress() {
    // 1. All pointer-bearing global types + >512B `[100]string` global root survive repeated GC,
    //    AND whole `>512B` overwrite exercises `mink_rt_write_barrier_desc`, AND concurrent goroutine
    //    mutations under low GC threshold preserve heap integrity without corruption/UAF.
    let prog = jit!(
        r#"
            package main

            type Node struct {
                Val int
                Next Option[*Node]
            }

            type Greeter interface {
                fn Greet(self) int
            }

            type BoxG struct {
                N int
            }

            impl Greeter for BoxG {
                fn Greet(self) int { return self.N }
            }

            fn makeNode(v int, next Option[*Node]) *Node {
                n := Node{Val: v, Next: next}
                return &n
            }

            fn makeClosure(seed int) fn(int) int {
                x := seed
                return fn(d int) int {
                    x += d
                    return x
                }
            }

            fn makeStr(a string, b string) string {
                return a + b
            }

            var GList *Node = makeNode(10, Some(makeNode(20, Some(makeNode(30, None)))))
            var GStr string = makeStr("hello", "_world")
            var GSlice []*Node = []*Node{makeNode(1, None), makeNode(2, None)}
            var GMap map[string]*Node = map[string]*Node{"k": makeNode(77, None)}
            var GChan chan *Node = make(chan *Node, 2)
            var GIface Greeter = BoxG{N: 88}
            var GClosure fn(int) int = makeClosure(50)
            var GOpt Option[*Node] = Some(makeNode(99, None))
            // 100 * 16 = 1600 bytes (> 512B -> uses `ext_ptr_bitmap`!)
            var GBig [100]string = ["init"; 100]

            fn SetupAndCollect() int {
                GChan <- makeNode(44, None)
                GBig[80] = makeStr("past_", "512bytes")
                // Trigger multiple GC cycles while objects are ONLY reachable via globals!
                gc()
                gc()
                gc()

                // Verify linked list intact.
                sum := GList.Val
                match GList.Next {
                    Some(n2) => {
                        sum += n2.Val
                        match n2.Next {
                            Some(n3) => { sum += n3.Val }
                            None => { return -1 }
                        }
                    }
                    None => { return -2 }
                }
                if GStr != "hello_world" { return -3 }
                if GSlice[0].Val + GSlice[1].Val != 3 { return -4 }
                match GMap["k"] {
                    Some(n) => { sum += n.Val }
                    None => { return -5 }
                }
                match <-GChan {
                    Some(n) => { sum += n.Val }
                    None => { return -6 }
                }
                sum += GIface.Greet()
                sum += GClosure(5)
                match GOpt {
                    Some(n) => { sum += n.Val }
                    None => { return -7 }
                }
                if GBig[80] != "past_512bytes" { return -8 }

                // Overwrite whole >512B global array (exercises `mink_rt_write_barrier_desc`).
                other := ["z"; 100]
                other[90] = makeStr("over_", "written")
                GBig = other
                gc()
                if GBig[90] != "over_written" { return -9 }

                // Overwrite `GOpt` from `Some(ptr)` -> `None` (exercises EnumInit Yuasa WB + zeroing).
                GOpt = None
                gc()
                match GOpt {
                    Some(_) => { return -10 }
                    None => {}
                }

                // Concurrent goroutine stress mutating pointer-bearing globals while GC runs.
                done := make(chan int, 4)
                for w := 0; w < 4; w += 1 {
                    id := w
                    go fn() {
                        for i := 0; i < 60; i += 1 {
                            s := makeStr("w", "v")
                            GStr = s
                            GSlice = append(GSlice, makeNode(id + i, None))
                            if len(GSlice) > 32 {
                                GSlice = []*Node{makeNode(id, None)}
                            }
                            GOpt = Some(makeNode(i, None))
                            GOpt = None
                            GClosure = makeClosure(i)
                            GIface = BoxG{N: i}
                            GBig[85] = makeStr("c", "gc")
                            if i % 15 == 0 {
                                gc()
                            }
                        }
                        done <- 1
                    }()
                }
                for w := 0; w < 4; w += 1 {
                    _ = <-done
                }
                gc()
                // sum = (10+20+30) + 77 + 44 + 88 + 55 + 99 = 423
                return sum
            }
        "#
    );

    let _gc_guard = GC_STATS_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    mink_rt::set_min_gc_threshold(4096);
    assert_eq!(prog.call_i64("SetupAndCollect"), 423);
    mink_rt::set_min_gc_threshold(65536);
}

#[test]
fn exec_f16_enum_global_overwrite_reclaims_old_heap_object() {
    let _gc_guard = GC_STATS_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    // Verify overwriting `var BigOpt Option[*BigPayload] = Some(...)` with `None`
    // zeroes the stale payload pointer slot so GC reclaims the large object instead of leaking it!
    let prog = jit!(
        r#"
            package main

            type BigPayload struct {
                Data [4096]int
            }

            fn makeBig() *BigPayload {
                b := BigPayload{Data: [1; 4096]}
                return &b
            }

            var BigOpt Option[*BigPayload] = Some(makeBig())

            fn ClearBig() int {
                BigOpt = None
                gc()
                gc()
                return 1
            }

            fn Touch() int {
                gc()
                match BigOpt {
                    Some(p) => { return p.Data[0] }
                    None => { return 0 }
                }
            }
        "#
    );

    assert_eq!(prog.call_i64("Touch"), 1);
    let live_while_held = mink_rt::gc_stats().live_bytes;
    assert!(
        live_while_held >= 32_768,
        "expected >= 32KiB live while BigOpt holds BigPayload, got {live_while_held}"
    );
    assert_eq!(prog.call_i64("ClearBig"), 1);
    let live_after_clear = mink_rt::gc_stats().live_bytes;
    assert!(
        live_after_clear + 16_384 <= live_while_held,
        "overwriting Option[*BigPayload] global with None MUST reclaim BigPayload (before={live_while_held}, after={live_after_clear})"
    );
}

#[test]
fn exec_f16_jit_drop_unregisters_global_roots_and_reclaims() {
    let _gc_guard = GC_STATS_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let prog = jit!(
        r#"
            package main

            type BigBuf struct {
                Words [4096]int
            }

            fn makeBig() *BigBuf {
                b := BigBuf{Words: [7; 4096]}
                return &b
            }

            // 2 pointer-bearing globals (`*BigBuf`, `[100]string`) and 2 scalar globals (`int`, `f64`).
            var PtrGlob *BigBuf = makeBig()
            var BigArrGlob [100]string = ["hi"; 100]
            var ScalarInt int = 123
            var ScalarFloat f64 = 4.5

            fn Check() int {
                gc()
                return PtrGlob.Words[0] + len(BigArrGlob[99]) + ScalarInt + int(ScalarFloat)
            }
        "#
    );

    let owner_tag = prog.gc_owner_tag();
    assert_ne!(owner_tag, 0);
    // Before first invocation, lazy init hasn't run yet.
    assert_eq!(mink_rt::global_root_count_for_owner(owner_tag), 0);

    // 7 + 2 + 123 + 4 = 136
    assert_eq!(prog.call_i64("Check"), 136);
    // Only the 2 pointer-bearing globals are registered (NOT the 2 scalar globals!).
    assert_eq!(mink_rt::global_root_count_for_owner(owner_tag), 2);
    let live_before_drop = mink_rt::gc_stats().live_bytes;
    assert!(live_before_drop >= 32_768);

    // Drop `JitProgram` -> `Drop::drop` MUST unregister both roots immediately!
    drop(prog);
    assert_eq!(mink_rt::global_root_count_for_owner(owner_tag), 0);

    // Repeated GC collections after drop MUST NOT crash/UAF AND must reclaim `BigBuf`!
    mink_rt::mink_rt_gc_collect();
    mink_rt::mink_rt_gc_collect();
    let live_after_drop = mink_rt::gc_stats().live_bytes;
    assert!(
        live_after_drop + 16_384 <= live_before_drop,
        "dropped JitProgram's BigBuf global should be reclaimed (before={live_before_drop}, after={live_after_drop})"
    );
}

// ============================================================================
// 8. `run_main` + `os.Args()` + `capture_stdout_during` + AOT Object Linking
// ============================================================================

#[test]
fn exec_f16_run_main_os_args_and_capture_stdout_during_init() {
    // 1. `var InitArgs = os.Args()` works inside `CompileOutput::run_main(...)`.
    let src_args = indoc! {r#"
        package main

        import "std/os"

        var InitArgs []string = os.Args()

        fn main() int {
            if len(InitArgs) != 3 {
                return 1
            }
            if InitArgs[0] != "prog" || InitArgs[1] != "alpha" || InitArgs[2] != "beta" {
                return 2
            }
            return 42
        }
    "#};
    let mut out = mink_driver::check_source("main.mink", src_args);
    assert!(
        !out.has_errors(),
        "unexpected errors:\n{}",
        out.render_diagnostics_plain()
    );
    let code = out
        .run_main(vec!["prog".into(), "alpha".into(), "beta".into()])
        .expect("run_main failed");
    assert_eq!(code, 42);

    // 2. `fmt.Println(...)` inside a global initializer runs lazily on first call,
    //    so `capture_stdout_during` captures it cleanly!
    let prog = jit!(
        r#"
            package main

            import "std/fmt"

            fn announce() int {
                fmt.Println("init_ran")
                return 7
            }

            var Boot int = announce()

            fn Run() int {
                fmt.Println("body_ran")
                return Boot
            }
        "#
    );
    let (ret, stdout) = mink_rt::capture_stdout_during(|| prog.call_i64("Run"));
    assert_eq!(ret, 7);
    assert_eq!(stdout, "init_ran\nbody_ran\n");

    // Calling a second time must NOT re-run `__mink_pkg_init`!
    let (ret2, stdout2) = mink_rt::capture_stdout_during(|| prog.call_i64("Run"));
    assert_eq!(ret2, 7);
    assert_eq!(stdout2, "body_ran\n");
}

#[test]
fn aot_links_m2d_package_globals_and_cross_package_init() {
    let obj_bytes = compile_aot_object_packages!([
        "a/util/u.mink" => r#"
            package util

            var Counter int = 10
            var Label string = "a"
        "#,
        "b/util/u.mink" => r#"
            package util

            import au "a/util"

            var Counter int = au.Counter + 5
        "#,
        "main.mink" => r#"
            package main

            import "std/fmt"
            import "std/os"
            import au "a/util"
            import bu "b/util"

            var InitArgs []string = os.Args()
            var Big [100]string = ["aot"; 100]
            var Counter int = au.Counter + bu.Counter

            fn main() int {
                Counter += len(InitArgs)
                fmt.Println(au.Label, Big[80], Counter)
                return 0
            }
        "#,
    ]);
    assert!(obj_bytes.len() > 256);

    let rt_lib = mink_codegen::find_runtime_staticlib()
        .expect("libmink_rt.a should exist; build with `cargo build -p mink-rt`");
    let exe_path = unique_temp_path("m2d_bin");
    let link_res = mink_codegen::link_executable(&obj_bytes, &exe_path, &rt_lib);
    assert!(
        link_res.is_ok(),
        "linking M2d executable failed: {:?}",
        link_res.err()
    );

    let bytes = std::fs::read(&exe_path).expect("linked executable should exist on disk");
    let mode = std::fs::metadata(&exe_path)
        .expect("metadata")
        .permissions()
        .mode();
    let _ = std::fs::remove_file(&exe_path);

    assert!(bytes.len() > 1024, "linked binary unexpectedly small");
    assert_eq!(&bytes[..4], b"\x7fELF", "expected ELF magic bytes");
    assert_ne!(mode & 0o111, 0, "expected executable permission bit");
}

// ============================================================================
// Iteration 2 Regression Tests (M2D-FIX-1 through M2D-FIX-8)
// ============================================================================

#[test]
fn diag_m2d_fix1_global_init_post_body_concrete_bounds_e0256() {
    // 1. Direct generic call in a global initializer violating assoc-deferred nominal bound.
    assert_has_diag(
        "fix1_direct_global_call_e0256",
        indoc! {r#"
            package main

            type Eq interface {
                fn Equal(self, other Self) bool
            }

            type Producer interface {
                type Out
                fn Make(self) Self.Out
            }

            type NoEq struct { V int }
            type IntProd struct {}

            impl Producer for IntProd {
                type Out = NoEq
                fn Make(self) NoEq { return NoEq{V: 1} }
            }

            type SortedSet[T Eq] struct { Elem T }

            fn Build[P Producer](p P) int {
                var s Option[SortedSet[P.Out]] = None
                _ = s
                return 1
            }

            var Trigger = Build[IntProd](IntProd{})

            fn main() int {
                return Trigger
            }
        "#},
        "E0256",
    );

    // 2. Closure-wrapped generic call inside a global initializer.
    assert_has_diag(
        "fix1_closure_global_call_e0256",
        indoc! {r#"
            package main

            type Eq interface {
                fn Equal(self, other Self) bool
            }

            type Producer interface {
                type Out
                fn Make(self) Self.Out
            }

            type NoEq struct { V int }
            type IntProd struct {}

            impl Producer for IntProd {
                type Out = NoEq
                fn Make(self) NoEq { return NoEq{V: 1} }
            }

            type SortedSet[T Eq] struct { Elem T }

            fn Build[P Producer](p P) int {
                var s Option[SortedSet[P.Out]] = None
                _ = s
                return 1
            }

            var Trigger = fn() int { return Build[IntProd](IntProd{}) }()

            fn main() int {
                return Trigger
            }
        "#},
        "E0256",
    );

    // 3. Interface coercion on a global seeding a generic impl method body with invalid bound.
    assert_has_diag(
        "fix1_iface_coercion_global_e0256",
        indoc! {r#"
            package main

            type Eq interface {
                fn Equal(self, other Self) bool
            }

            type Producer interface {
                type Out
                fn Make(self) Self.Out
            }

            type AnyIface interface {
                fn Ping(self) int
            }

            type NoEq struct { V int }
            type IntProd struct {}

            impl Producer for IntProd {
                type Out = NoEq
                fn Make(self) NoEq { return NoEq{V: 1} }
            }

            type SortedSet[T Eq] struct { Elem T }
            type GenericBox[P Producer] struct {}

            impl[P Producer] AnyIface for GenericBox[P] {
                fn Ping(self) int {
                    var s Option[SortedSet[P.Out]] = None
                    _ = s
                    return 1
                }
            }

            var G AnyIface = GenericBox[IntProd]{}

            fn main() int {
                return 0
            }
        "#},
        "E0256",
    );
}

#[test]
fn exec_and_diag_m2d_fix2_generic_inst_value_index_disambiguation() {
    // Exercise all 10 runtime forms: value/place-position indexing, field mutation,
    // value/ptr method calls, cross-pkg containers & indices, struct-field indices,
    // fixed-size arrays, local indices, defer, go, and escape promotion.
    let prog = jit_packages!([
        "p/p.mink" => r#"
            package p

            type Item struct {
                Field int
                P *int
            }

            impl Item {
                fn Get(self) int {
                    return self.Field
                }

                fn AddInPlace(*self, d int) {
                    self.Field += d
                }
            }

            var Items = []Item{
                Item{Field: 10, P: newInt(1)},
                Item{Field: 42, P: newInt(2)},
            }

            fn newInt(v int) *int {
                x := v
                return &x
            }

            var GlobalIdx int = 1

            var Handlers = []fn(int) int{
                fn(x int) int { return x + 1 },
                fn(x int) int { return x * 10 },
            }

            var DeferLog int = 0
            var DeferHandlers = []fn(int){
                fn(x int) { DeferLog += x },
                fn(x int) { DeferLog += x * 100 },
            }
            var GoChHandlers = []fn(chan int, int){
                fn(ch chan int, x int) { ch <- x + 1 },
                fn(ch chan int, x int) { ch <- x * 100 },
            }
        "#,
        "main.mink" => r#"
            package main

            import "p"

            type LocalItem struct {
                Field int
                P *int
            }

            impl LocalItem {
                fn Get(self) int {
                    return self.Field
                }

                fn Bump(*self, d int) {
                    self.Field += d
                }
            }

            type Holder struct {
                Idx int
            }

            fn mkPtr(v int) *int {
                x := v
                return &x
            }

            var Items = []LocalItem{
                LocalItem{Field: 10, P: mkPtr(0)},
                LocalItem{Field: 42, P: mkPtr(0)},
            }
            var UpperGlobal int = 1
            var G = Holder{Idx: 1}

            // Topo-sort forward reference via GenericInst value index (both Items & UpperGlobal).
            var PreComputed int = Items[UpperGlobal].Field + Handlers[GlobalIdx](3)

            var GlobalIdx int = 1
            var Handlers = []fn(int) int{
                fn(x int) int { return x + 1 },
                fn(x int) int { return x * 10 },
            }
            var ArrHandlers = [2]fn(int) int{
                fn(x int) int { return x + 2 },
                fn(x int) int { return x * 7 },
            }

            var LocalDeferSum int = 0
            var LocalDeferHandlers = []fn(int){
                fn(x int) { LocalDeferSum += x },
                fn(x int) { LocalDeferSum += x * 10 },
            }

            var GoLocalHandlers = []fn(chan int, int){
                fn(ch chan int, v int) { ch <- v },
                fn(ch chan int, v int) { ch <- v * 2 },
            }

            fn storeEscaped() {
                a := 77
                b := 88
                Items[UpperGlobal].P = &a
                p.Items[UpperGlobal].P = &b
            }

            fn clobber(depth int) int {
                var buf [16]int = [depth; 16]
                if depth == 0 {
                    return buf[0]
                }
                return clobber(depth - 1) + buf[depth % 16]
            }

            fn runDefers() {
                defer LocalDeferHandlers[GlobalIdx](3)
                defer p.DeferHandlers[GlobalIdx](4)
            }

            fn Run() int {
                // 1. Items[UpperGlobal].Field & .Get()
                r1 := Items[UpperGlobal].Field        // 42
                r2 := Items[UpperGlobal].Get()        // 42

                // 2. Mutation & ptr-receiver method on Items[UpperGlobal]
                Items[UpperGlobal].Field = 99
                Items[UpperGlobal].Bump(1)
                r3 := Items[UpperGlobal].Field        // 100

                // 3. Cross-pkg p.Items[UpperGlobal].Field & mutation
                r4 := p.Items[UpperGlobal].Field      // 42
                p.Items[UpperGlobal].Field = 55
                p.Items[UpperGlobal].AddInPlace(5)
                r5 := p.Items[UpperGlobal].Get()      // 60

                // 4. All call forms: GlobalIdx, lowercase local i, cross-pkg p.Handlers,
                //    p.GlobalIdx, G.Idx, fixed-size array ArrHandlers, local slice
                i := 1
                c1 := Handlers[GlobalIdx](5)          // 50
                c2 := Handlers[i](5)                  // 50
                c3 := p.Handlers[GlobalIdx](6)        // 60
                c4 := Handlers[p.GlobalIdx](5)        // 50
                c5 := Handlers[G.Idx](5)              // 50
                c6 := ArrHandlers[GlobalIdx](7)       // 49
                localHs := []fn(int) int{
                    fn(x int) int { return x + 3 },
                    fn(x int) int { return x + 30 },
                }
                c7 := localHs[i](2)                   // 32

                // 5. Escape promotion via Items[UpperGlobal].P = &a and p.Items[UpperGlobal].P = &b
                storeEscaped()
                _ = clobber(12)
                gc()
                e1 := *Items[UpperGlobal].P           // 77
                e2 := *p.Items[UpperGlobal].P         // 88

                // 6. defer and go on indexed global handlers (same-pkg and cross-pkg)
                runDefers()                           // LocalDeferSum = 30, p.DeferLog = 400
                done1 := make(chan int, 1)
                done2 := make(chan int, 1)
                go GoLocalHandlers[GlobalIdx](done1, 9) // sends 18
                go p.GoChHandlers[GlobalIdx](done2, 2)  // sends 200
                gv1 := 0
                match <-done1 {
                    Some(v) => { gv1 = v }
                    None => {}
                }
                gv2 := 0
                match <-done2 {
                    Some(v) => { gv2 = v }
                    None => {}
                }

                // Check PreComputed == 42 + 30 == 72.
                if PreComputed != 72 || r1 != 42 || r2 != 42 || r3 != 100 || r4 != 42 || r5 != 60 {
                    return -1
                }
                if c1 != 50 || c2 != 50 || c3 != 60 || c4 != 50 || c5 != 50 || c6 != 49 || c7 != 32 {
                    return -2
                }
                if e1 != 77 || e2 != 88 || LocalDeferSum != 30 || p.DeferLog != 400 {
                    return -3
                }
                if gv1 != 18 || gv2 != 200 {
                    return -4
                }
                return 1
            }
        "#,
    ]);
    assert_eq!(prog.call_i64("Run"), 1);

    // Static escape verification: `a` and `b` stored through `Items[UpperGlobal].P` /
    // `p.Items[UpperGlobal].P` must be promoted to `Storage::Heap`.
    let out = mink_driver::check_packages(&[
        (
            "p/p.mink",
            indoc! {r#"
                package p
                type Box struct { P *int }
                var Items = []Box{Box{P: mk()}}
                fn mk() *int { x := 0; return &x }
            "#},
        ),
        (
            "main.mink",
            indoc! {r#"
                package main
                import "p"
                type Box struct { P *int }
                var Items = []Box{Box{P: mk()}}
                var UpperIdx int = 0
                fn mk() *int { x := 0; return &x }
                fn Store() {
                    local_same := 1
                    local_cross := 2
                    Items[UpperIdx].P = &local_same
                    p.Items[UpperIdx].P = &local_cross
                }
            "#},
        ),
    ]);
    assert!(
        !out.has_errors(),
        "unexpected errors:\n{}",
        out.render_diagnostics_plain()
    );
    let typed = out.typed.as_ref().expect("typed");
    let store_fn = typed
        .functions
        .iter()
        .find(|f| out.interner.resolve(f.name) == "Store")
        .expect("Store fn");
    for name in ["local_same", "local_cross"] {
        let loc = typed.func_locals[store_fn.id.index()]
            .iter()
            .find(|l| out.interner.resolve(l.name) == name)
            .unwrap_or_else(|| panic!("local {name} missing"));
        assert_eq!(
            loc.storage,
            Storage::Heap,
            "expected `{name}` stored into GenericInst indexed global field to escape to Heap"
        );
    }

    // Diagnostics: E0242 still emitted for genuine invalid type args on globals.
    assert_has_diag(
        "fix2_e0242_non_indexable_global_fn",
        indoc! {r#"
            package main
            var GlobalFn fn(int) int = fn(x int) int { return x }
            fn Run() int { return GlobalFn[int](5) }
        "#},
        "E0242",
    );
    assert_has_diag(
        "fix2_e0242_multi_type_args_on_slice_global",
        indoc! {r#"
            package main
            var Handlers = []fn(int) int{fn(x int) int { return x }}
            fn Run() int { return Handlers[int, string](5) }
        "#},
        "E0242",
    );
    assert_has_diag(
        "fix2_e0242_type_arg_on_slice_global",
        indoc! {r#"
            package main
            var Handlers = []fn(int) int{fn(x int) int { return x }}
            fn Run() int { return Handlers[int](5) }
        "#},
        "E0242",
    );

    // Diagnostics: E0261 cross-package visibility on private index and private container.
    assert_has_diag_packages(
        "fix2_e0261_private_index_in_call",
        &[
            (
                "p/p.mink",
                indoc! {r#"
                    package p
                    var secretIdx int = 0
                "#},
            ),
            (
                "main.mink",
                indoc! {r#"
                    package main
                    import "p"
                    var Handlers = []fn(int) int{fn(x int) int { return x }}
                    fn Run() int { return Handlers[p.secretIdx](5) }
                "#},
            ),
        ],
        "E0261",
    );
    assert_has_diag_packages(
        "fix2_e0261_private_container_cross_pkg_call",
        &[
            (
                "p/p.mink",
                indoc! {r#"
                    package p
                    var secretHandlers = []fn(int) int{fn(x int) int { return x }}
                "#},
            ),
            (
                "main.mink",
                indoc! {r#"
                    package main
                    import "p"
                    var GlobalIdx int = 0
                    fn Run() int { return p.secretHandlers[GlobalIdx](5) }
                "#},
            ),
        ],
        "E0261",
    );

    // Diagnostics: E0419 macro purity on both container and index.
    assert_has_diag(
        "fix2_e0419_macro_global_index_field",
        indoc! {r#"
            package main
            type Item struct { Field int }
            var Items = []Item{Item{Field: 1}}
            var UpperGlobal int = 0

            macro Bad() Ast {
                _ = Items[UpperGlobal].Field
                return ast_parse_expr("0")
            }

            fn Run() int { return Bad!() }
        "#},
        "E0419",
    );
    assert_has_diag(
        "fix2_e0419_macro_local_container_global_index",
        indoc! {r#"
            package main
            var GlobalIdx int = 0

            macro Bad() Ast {
                hs := []fn(int) int{fn(x int) int { return x }}
                _ = hs[GlobalIdx](5)
                return ast_parse_expr("0")
            }

            fn Run() int { return Bad!() }
        "#},
        "E0419",
    );

    // Diagnostics: E0418 cycle via GenericInst indexed global initializer.
    assert_has_diag(
        "fix2_e0418_cycle_via_generic_inst_index",
        indoc! {r#"
            package main
            type Item struct { Field int }
            var Items = []Item{Item{Field: 0}}
            var B int = Items[B].Field
            fn Run() int { return B }
        "#},
        "E0418",
    );
    assert_has_diag(
        "fix2_e0418_cycle_via_handler_index_call",
        indoc! {r#"
            package main
            var Handlers = []fn(int) int{fn(x int) int { return x }}
            var B int = Handlers[B](1)
            fn Run() int { return B }
        "#},
        "E0418",
    );
}

#[test]
fn exec_m2d_fix3_prelude_none_shadowed_by_global() {
    let prog = jit!(
        r#"
            package main

            var None int = 5

            fn Run() int {
                None += 1
                return None
            }
        "#
    );
    assert_eq!(prog.call_i64("Run"), 6);
}

#[test]
fn exec_m2d_fix4_defer_cross_package_global_fn() {
    let prog = jit_packages!([
        "cb/cb.mink" => r#"
            package cb

            var Hits int = 0
            var Recovered string = ""

            var OnExit fn(int) = fn(v int) {
                Hits += v
            }

            var VarExit fn(int, ...int) = fn(base int, xs ...int) {
                Hits += base
                for _, x := range xs {
                    Hits += x
                }
            }

            var OnPanic fn(string) = fn(tag string) {
                match recover() {
                    Some(msg) => {
                        Recovered = tag + ":" + msg
                        Hits += 1000
                    }
                    None => {}
                }
            }
        "#,
        "main.mink" => r#"
            package main

            import "cb"

            fn runNormalAndSnapshot() {
                defer cb.OnExit(42)
                // Reassigning after `defer` must NOT affect the already-snapshotted callee!
                cb.OnExit = fn(v int) {
                    cb.Hits += v * 100
                }
            }

            fn runVariadicDefer() {
                defer cb.VarExit(10, 1, 2, 3)
            }

            fn runPanicRecover() {
                defer cb.OnPanic("caught")
                panic("boom")
            }

            fn Run() int {
                runNormalAndSnapshot()
                if cb.Hits != 42 {
                    return -1
                }
                runVariadicDefer()
                if cb.Hits != 58 {
                    return -2
                }
                runPanicRecover()
                if cb.Hits != 1058 {
                    return -3
                }
                if cb.Recovered != "caught:boom" {
                    return -4
                }
                return cb.Hits
            }
        "#,
    ]);
    assert_eq!(prog.call_i64("Run"), 1058);
}

#[test]
fn exec_m2d_fix5_no_gc_leak_in_none_globals_via_stack_temps() {
    let _guard = GC_STATS_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    mink_rt::mink_rt_gc_collect();
    mink_rt::mink_rt_gc_collect();
    let baseline = mink_rt::gc_stats().live_bytes;

    let prog = jit!(
        r#"
            package main

            type BigObj struct {
                Words [4096]int
            }

            fn mkBig() *BigObj {
                b := BigObj{Words: [1; 4096]}
                return &b
            }

            fn mkBigStr() string {
                s := "0123456789abcdef"
                for i := 0; i < 11; i += 1 {
                    s = s + s
                }
                return s
            }

            var GMapRes Option[*BigObj] = None
            var GChanRes Option[*BigObj] = None
            var GChanBlockedRes Option[*BigObj] = None
            var GRecRes Option[string] = None
            var GOpt Option[*BigObj] = None

            fn LeakMapGet() {
                m := map[string]*BigObj{"hit": mkBig()}
                for i := 0; i < 2; i += 1 {
                    k := "missing"
                    if i == 0 {
                        k = "hit"
                    }
                    GMapRes = m[k]
                    if i == 0 {
                        delete(m, "hit")
                    }
                }
            }

            fn LeakChanRecv() {
                ch := make(chan *BigObj, 1)
                ch <- mkBig()
                close(ch)
                for i := 0; i < 2; i += 1 {
                    GChanRes = <-ch
                }
            }

            fn LeakChanRecvBlockedClose() {
                ch := make(chan *BigObj, 1)
                ch <- mkBig()
                done := make(chan int, 1)
                go fn() {
                    done <- 1
                    close(ch)
                }()
                for i := 0; i < 2; i += 1 {
                    GChanBlockedRes = <-ch
                    if i == 0 {
                        _ = <-done
                    }
                }
            }

            fn LeakRecover() {
                defer fn() {
                    for i := 0; i < 2; i += 1 {
                        GRecRes = recover()
                    }
                }()
                panic(mkBigStr())
            }

            fn LeakEnumInit() {
                var opt Option[*BigObj] = None
                for i := 0; i < 2; i += 1 {
                    if i == 0 {
                        opt = Some(mkBig())
                    } else {
                        opt = None
                    }
                    GOpt = opt
                }
            }

            fn CheckAllNone() int {
                match GMapRes {
                    Some(_) => { return -1 }
                    None => {}
                }
                match GChanRes {
                    Some(_) => { return -2 }
                    None => {}
                }
                match GChanBlockedRes {
                    Some(_) => { return -3 }
                    None => {}
                }
                match GRecRes {
                    Some(_) => { return -4 }
                    None => {}
                }
                match GOpt {
                    Some(_) => { return -5 }
                    None => {}
                }
                return 1
            }
        "#
    );

    prog.call_void("LeakMapGet");
    mink_rt::mink_rt_gc_collect();
    mink_rt::mink_rt_gc_collect();
    let after_map = mink_rt::gc_stats().live_bytes;
    assert!(
        after_map <= baseline + 4096,
        "MapGet None global leaked memory: baseline={baseline}, after_map={after_map}"
    );

    prog.call_void("LeakChanRecv");
    mink_rt::mink_rt_gc_collect();
    mink_rt::mink_rt_gc_collect();
    let after_chan = mink_rt::gc_stats().live_bytes;
    assert!(
        after_chan <= baseline + 4096,
        "ChanRecv None global leaked memory: baseline={baseline}, after_chan={after_chan}"
    );

    prog.call_void("LeakChanRecvBlockedClose");
    mink_rt::mink_rt_gc_collect();
    mink_rt::mink_rt_gc_collect();
    let after_chan_blocked = mink_rt::gc_stats().live_bytes;
    assert!(
        after_chan_blocked <= baseline + 4096,
        "Blocked ChanRecv close None global leaked memory: baseline={baseline}, after={after_chan_blocked}"
    );

    prog.call_void("LeakRecover");
    mink_rt::mink_rt_gc_collect();
    mink_rt::mink_rt_gc_collect();
    let after_rec = mink_rt::gc_stats().live_bytes;
    assert!(
        after_rec <= baseline + 4096,
        "Recover None global leaked memory: baseline={baseline}, after_rec={after_rec}"
    );

    prog.call_void("LeakEnumInit");
    mink_rt::mink_rt_gc_collect();
    mink_rt::mink_rt_gc_collect();
    let after_enum = mink_rt::gc_stats().live_bytes;
    assert!(
        after_enum <= baseline + 4096,
        "EnumInit None global leaked memory: baseline={baseline}, after_enum={after_enum}"
    );

    assert_eq!(prog.call_i64("CheckAllNone"), 1);
}

#[test]
fn exec_m2d_fix6_indirect_self_aliasing_via_ptr_and_slice() {
    let prog = jit!(
        r#"
            package main

            type Point struct {
                X int
                Y int
            }

            type StrPair struct {
                A string
                B string
            }

            var GPt = Point{X: 11, Y: 22}
            var GPt2 = Point{X: 11, Y: 22}
            var GStrPt = StrPair{A: "left", B: "right"}
            var GTup = (33, 44)
            var GArr = [2]Point{Point{X: 1, Y: 2}, Point{X: 3, Y: 4}}

            fn Run() int {
                // 1. *p = Point{X: GPt.Y, Y: GPt.X}
                p1 := &GPt
                *p1 = Point{X: GPt.Y, Y: GPt.X}
                if GPt.X != 22 || GPt.Y != 11 {
                    return -1
                }

                // 2. *p = Point{X: p.Y, Y: p.X}
                p2 := &GPt2
                *p2 = Point{X: p2.Y, Y: p2.X}
                if GPt2.X != 22 || GPt2.Y != 11 {
                    return -2
                }

                // 3. *p = StrPair{A: GStrPt.B, B: GStrPt.A}
                ps := &GStrPt
                *ps = StrPair{A: GStrPt.B, B: GStrPt.A}
                if GStrPt.A != "right" || GStrPt.B != "left" {
                    return -3
                }

                // 4. *p = (GTup.1, GTup.0)
                pt := &GTup
                *pt = (GTup.1, GTup.0)
                if GTup.0 != 44 || GTup.1 != 33 {
                    return -4
                }

                // 5. sl[0] = Point{X: GArr[0].Y, Y: GArr[0].X}
                sl := GArr[0:2]
                sl[0] = Point{X: GArr[0].Y, Y: GArr[0].X}
                if GArr[0].X != 2 || GArr[0].Y != 1 {
                    return -5
                }

                // 6. Local struct aliased via pointer
                localPt := Point{X: 5, Y: 6}
                pl := &localPt
                *pl = Point{X: localPt.Y, Y: localPt.X}
                if localPt.X != 6 || localPt.Y != 5 {
                    return -6
                }

                return 1
            }
        "#
    );
    assert_eq!(prog.call_i64("Run"), 1);
}

#[test]
fn exec_m2d_fix7_left_to_right_global_mutation_eval_order() {
    let prog = jit!(
        r#"
            package main

            type Pair struct {
                A int
                B int
            }

            impl Pair {
                fn SumWith(self, x int) int {
                    return self.A * 1000 + x
                }
            }

            type Adder interface {
                fn Apply(self, x int) int
            }

            type AddA struct { K int }
            type AddB struct { K int }

            impl Adder for AddA {
                fn Apply(self, x int) int { return self.K + x }
            }

            impl Adder for AddB {
                fn Apply(self, x int) int { return self.K + x }
            }

            var G int = 10
            var GP = Pair{A: 10, B: 20}
            var F fn(int) int = fn(x int) int { return x + 100 }
            var GIface Adder = AddA{K: 100}

            fn mutate() int {
                G = 99
                return G
            }

            fn mutateGP() int {
                GP = Pair{A: 88, B: 88}
                return 88
            }

            fn swapFnAndArg() int {
                F = fn(x int) int { return x + 1 }
                return 5
            }

            fn swapIfaceAndArg() int {
                GIface = AddB{K: 1}
                return 5
            }

            fn combine(a int, b int) int {
                return a * 1000 + b
            }

            fn Run() int {
                // 1. Non-variadic call: combine(G, mutate()) -> 10099
                G = 10
                if combine(G, mutate()) != 10099 {
                    return -1
                }

                // 2. Binary op: G + mutate() -> 109
                G = 10
                if G + mutate() != 109 {
                    return -2
                }

                // 3. Local struct literal: Pair{A: G, B: mutate()} -> 10099
                G = 10
                lp := Pair{A: G, B: mutate()}
                if lp.A * 1000 + lp.B != 10099 {
                    return -3
                }

                // 4. Global struct literal: GP = Pair{A: G, B: mutate()} -> 10099
                G = 10
                GP = Pair{A: G, B: mutate()}
                if GP.A * 1000 + GP.B != 10099 {
                    return -4
                }

                // 5. Tuple literal: (G, mutate()) -> 10099
                G = 10
                t := (G, mutate())
                if t.0 * 1000 + t.1 != 10099 {
                    return -5
                }

                // 6. Slice literal: []int{G, mutate()} -> 10099
                G = 10
                s := []int{G, mutate()}
                if s[0] * 1000 + s[1] != 10099 {
                    return -6
                }

                // 7. Value-receiver method call: GP.SumWith(mutateGP()) -> 10088
                GP = Pair{A: 10, B: 20}
                if GP.SumWith(mutateGP()) != 10088 {
                    return -7
                }

                // 8. Global function value call: F(swapFnAndArg()) -> 105
                if F(swapFnAndArg()) != 105 {
                    return -8
                }

                // 9. Dynamic interface method call: GIface.Apply(swapIfaceAndArg()) -> 105
                if GIface.Apply(swapIfaceAndArg()) != 105 {
                    return -9
                }

                // 10. Global self-referencing struct literal with later mutation
                GP = Pair{A: 12, B: 34}
                GP = Pair{A: GP.A, B: mutateGP()}
                if GP.A != 12 || GP.B != 88 {
                    return -10
                }

                return 1
            }
        "#
    );
    assert_eq!(prog.call_i64("Run"), 1);
}

#[test]
fn exec_m2d_fix9_symmetric_local_dst_aliasing() {
    let prog = jit!(
        r#"
            package main

            type Point struct {
                X int
                Y int
            }

            type StrPair struct {
                A string
                B string
            }

            type Wrap struct {
                P Point
            }

            var DummyPt = Point{X: 0, Y: 0}
            var GPtr *Point = &DummyPt
            var DummyTup = (0, 0)
            var GTupPtr *(int, int) = &DummyTup
            var DummyStr = StrPair{A: "", B: ""}
            var GStrPtr *StrPair = &DummyStr

            fn Run() int {
                // 1. Local struct aliased via local pointer
                lpt1 := Point{X: 11, Y: 22}
                p1 := &lpt1
                lpt1 = Point{X: p1.Y, Y: p1.X}
                if lpt1.X * 100 + lpt1.Y != 2211 {
                    return -1
                }

                // 2. Local struct aliased via global pointer
                lpt2 := Point{X: 11, Y: 22}
                GPtr = &lpt2
                lpt2 = Point{X: GPtr.Y, Y: GPtr.X}
                if lpt2.X * 100 + lpt2.Y != 2211 {
                    return -2
                }

                // 3. Local tuple aliased via global pointer
                lt := (33, 44)
                GTupPtr = &lt
                lt = (GTupPtr.1, GTupPtr.0)
                if lt.0 * 100 + lt.1 != 4433 {
                    return -3
                }

                // 4. Local string-bearing struct aliased via global pointer
                ls := StrPair{A: "left", B: "right"}
                GStrPtr = &ls
                ls = StrPair{A: GStrPtr.B, B: GStrPtr.A}
                if ls.A != "right" || ls.B != "left" {
                    return -4
                }

                // 5. Nested field of local struct aliased via global pointer (&w.P)
                w := Wrap{P: Point{X: 11, Y: 22}}
                GPtr = &w.P
                w.P = Point{X: GPtr.Y, Y: GPtr.X}
                if w.P.X * 100 + w.P.Y != 2211 {
                    return -5
                }

                // 6. Local struct aliased through slice of pointers
                lpt3 := Point{X: 11, Y: 22}
                sl := []*Point{&lpt3}
                lpt3 = Point{X: sl[0].Y, Y: sl[0].X}
                if lpt3.X * 100 + lpt3.Y != 2211 {
                    return -6
                }

                return 1
            }
        "#
    );
    assert_eq!(prog.call_i64("Run"), 1);
}

#[test]
fn exec_m2d_fix9_escaped_captured_and_addr_taken_local_eval_order() {
    let prog = jit!(
        r#"
            package main

            type Pair struct {
                A int
                B int
            }

            type Calc interface {
                fn Method(self, v int) int
            }

            type Add100 struct {}
            type Add1 struct {}

            impl Calc for Add100 {
                fn Method(self, v int) int { return v + 100 }
            }

            impl Calc for Add1 {
                fn Method(self, v int) int { return v + 1 }
            }

            var DefaultInt int = 0
            var GPtr *int = &DefaultInt

            fn mutateViaGPtr() int {
                *GPtr = 99
                return 99
            }

            fn mutatePtr(p *int) int {
                *p = 99
                return 99
            }

            fn combine(a int, b int) int {
                return a * 1000 + b
            }

            fn Run() int {
                // 1. Heap-escaped local via global pointer in call args & binary op
                x1 := 10
                GPtr = &x1
                if combine(x1, mutateViaGPtr()) != 10099 {
                    return -1
                }
                x2 := 10
                GPtr = &x2
                if x2 + mutateViaGPtr() != 109 {
                    return -2
                }

                // 2. Closure-captured local in binary op & struct literal
                x3 := 10
                mutX3 := fn() int {
                    x3 = 99
                    return 99
                }
                if x3 + mutX3() != 109 {
                    return -3
                }
                x4 := 10
                mutX4 := fn() int {
                    x4 = 99
                    return 99
                }
                p4 := Pair{A: x4, B: mutX4()}
                if p4.A * 1000 + p4.B != 10099 {
                    return -4
                }

                // 3. Captured indirect callee `f(swap())`
                f := fn(v int) int { return v + 100 }
                swapF := fn() int {
                    f = fn(v int) int { return v + 1 }
                    return 5
                }
                if f(swapF()) != 105 {
                    return -5
                }

                // 4. Captured dynamic interface receiver `c.Method(swap())`
                var c Calc = Add100{}
                swapC := fn() int {
                    c = Add1{}
                    return 5
                }
                if c.Method(swapC()) != 105 {
                    return -6
                }

                // 5. Non-escaping Storage::Stack address-taken local
                x5 := 10
                if combine(x5, mutatePtr(&x5)) != 10099 {
                    return -7
                }

                // 6. Captured local slice rebound during index evaluation
                sl := []int{10, 20}
                swapSl := fn() int {
                    sl = []int{99, 88}
                    return 0
                }
                if sl[swapSl()] != 10 {
                    return -8
                }

                // 7. Captured indirect callee & dynamic receiver in `go` and `defer`
                done := make(chan int, 2)
                gf := fn(v int) { done <- v + 100 }
                swapGf := fn() int {
                    gf = fn(v int) { done <- v + 1 }
                    return 5
                }
                go gf(swapGf())
                if recvInt(done) != 105 {
                    return -9
                }

                var gc SendCalc = Send100{Ch: done}
                swapGc := fn() int {
                    gc = Send1{Ch: done}
                    return 5
                }
                go gc.Send(swapGc())
                if recvInt(done) != 105 {
                    return -10
                }

                if deferCapturedIndirect() != 105 {
                    return -11
                }

                if deferCapturedDynamic() != 105 {
                    return -12
                }

                return 1
            }

            fn recvInt(ch chan int) int {
                match <-ch {
                    Some(v) => { return v }
                    None => { return -1 }
                }
            }

            type SendCalc interface {
                fn Send(self, v int)
            }

            type Send100 struct { Ch chan int }
            type Send1 struct { Ch chan int }

            impl SendCalc for Send100 {
                fn Send(self, v int) { self.Ch <- v + 100 }
            }

            impl SendCalc for Send1 {
                fn Send(self, v int) { self.Ch <- v + 1 }
            }

            var DeferLog int = 0

            type LogCalc interface {
                fn Log(self, v int)
            }

            type Log100 struct {}
            type Log1 struct {}

            impl LogCalc for Log100 {
                fn Log(self, v int) { DeferLog = v + 100 }
            }

            impl LogCalc for Log1 {
                fn Log(self, v int) { DeferLog = v + 1 }
            }

            fn runDeferIndirect() {
                df := fn(v int) { DeferLog = v + 100 }
                swapDf := fn() int {
                    df = fn(v int) { DeferLog = v + 1 }
                    return 5
                }
                defer df(swapDf())
            }

            fn deferCapturedIndirect() int {
                DeferLog = 0
                runDeferIndirect()
                return DeferLog
            }

            fn runDeferDynamic() {
                var dc LogCalc = Log100{}
                swapDc := fn() int {
                    dc = Log1{}
                    return 5
                }
                defer dc.Log(swapDc())
            }

            fn deferCapturedDynamic() int {
                DeferLog = 0
                runDeferDynamic()
                return DeferLog
            }
        "#
    );
    assert_eq!(prog.call_i64("Run"), 1);
}

#[test]
fn exec_m2d_fix9_assign_and_compound_assign_lhs_freeze_and_snapshot() {
    let prog = jit!(
        r#"
            package main

            type Item struct {
                Field int
            }

            type Box struct {
                X int
            }

            var Items = []Item{Item{Field: 10}, Item{Field: 20}}
            var OtherItems = []Item{Item{Field: 100}, Item{Field: 200}}
            var UpperGlobal int = 1

            var A int = 1
            var B int = 2
            var GPtr *int = &A

            var BA = Box{X: 1}
            var BB = Box{X: 2}
            var GBoxPtr *Box = &BA

            var S1 = []int{10, 20}
            var S2 = []int{30, 40}
            var GSlice = S1
            var GIdx int = 0

            var G int = 10
            var GStr string = "old_"

            fn shrinkItems() int {
                Items = []Item{}
                return 999
            }

            fn replaceItems() int {
                Items = OtherItems
                return 999
            }

            fn swapIntPtr() int {
                GPtr = &B
                return 99
            }

            fn swapBoxPtr() int {
                GBoxPtr = &BB
                return 99
            }

            fn swapSlice() int {
                GSlice = S2
                return 99
            }

            fn swapSliceAndIdx() int {
                GSlice = S2
                GIdx = 1
                return 99
            }

            fn swapIntPtrAdd() int {
                GPtr = &B
                return 5
            }

            fn swapSliceAdd() int {
                GSlice = S2
                return 5
            }

            fn mutateG() int {
                G = 99
                return 5
            }

            fn mutateGStr() string {
                GStr = "new_"
                return "tail"
            }

            fn Run() int {
                // 1. GenericInst LHS shrink (must NOT OOB panic; writes to old[1].Field)
                old1 := Items
                Items[UpperGlobal].Field = shrinkItems()
                if old1[1].Field != 999 || len(Items) != 0 {
                    return -1
                }

                // 2. GenericInst LHS replace (writes to old2[1].Field, not OtherItems[1].Field)
                Items = []Item{Item{Field: 10}, Item{Field: 20}}
                OtherItems = []Item{Item{Field: 100}, Item{Field: 200}}
                old2 := Items
                Items[UpperGlobal].Field = replaceItems()
                if old2[1].Field * 1000 + OtherItems[1].Field != 999200 {
                    return -2
                }

                // 3. *GPtr = swapIntPtr()
                A = 1
                B = 2
                GPtr = &A
                *GPtr = swapIntPtr()
                if A * 100 + B != 9902 {
                    return -3
                }

                // 4. GBoxPtr.X = swapBoxPtr()
                BA = Box{X: 1}
                BB = Box{X: 2}
                GBoxPtr = &BA
                GBoxPtr.X = swapBoxPtr()
                if BA.X * 100 + BB.X != 9902 {
                    return -4
                }

                // 5. GSlice[0] = swapSlice()
                S1 = []int{10, 20}
                S2 = []int{30, 40}
                GSlice = S1
                GSlice[0] = swapSlice()
                if S1[0] * 100 + S2[0] != 9930 {
                    return -5
                }

                // 6. GSlice[GIdx] = swapSliceAndIdx()
                S1 = []int{10, 20}
                S2 = []int{30, 40}
                GSlice = S1
                GIdx = 0
                GSlice[GIdx] = swapSliceAndIdx()
                if S1[0] * 100 + S2[0] != 9930 || S2[1] != 40 {
                    return -6
                }

                // 7. Captured local pointer *lp = swapLocalPtr()
                la := 1
                lb := 2
                lp := &la
                swapLp := fn() int {
                    lp = &lb
                    return 99
                }
                *lp = swapLp()
                if la * 100 + lb != 9902 {
                    return -7
                }

                // 8. *GPtr += swapIntPtrAdd()
                A = 10
                B = 200
                GPtr = &A
                *GPtr += swapIntPtrAdd()
                if A * 1000 + B != 15200 {
                    return -8
                }

                // 9. GSlice[0] += swapSliceAdd()
                S1 = []int{10, 20}
                S2 = []int{200, 300}
                GSlice = S1
                GSlice[0] += swapSliceAdd()
                if S1[0] * 1000 + S2[0] != 15200 {
                    return -9
                }

                // 10. G += mutateG()
                G = 10
                G += mutateG()
                if G != 15 {
                    return -10
                }

                // 11. GStr += mutateGStr()
                GStr = "old_"
                GStr += mutateGStr()
                if GStr != "old_tail" {
                    return -11
                }

                // 12. Captured local lx += mutateLocalX()
                lx := 10
                mutLx := fn() int {
                    lx = 99
                    return 5
                }
                lx += mutLx()
                if lx != 15 {
                    return -12
                }

                return 1
            }
        "#
    );
    assert_eq!(prog.call_i64("Run"), 1);
}

#[test]
fn exec_m2d_fix9_slice_send_select_fmt_and_std_intrinsic_eval_order() {
    let prog = jit!(
        r#"
            package main

            import "std/fmt"
            import "std/strings"

            var GSlice = []int{10, 20, 30, 40}
            var GStr string = "abcd"
            var GArr = [4]int{10, 20, 30, 40}
            var GArr2 = [4]int{100, 200, 300, 400}
            var GPtrArr *[4]int = &GArr
            var G int = 1

            var Ch1 = make(chan int, 2)
            var Ch2 = make(chan int, 2)
            var GChan = Ch1
            var GVal int = 55

            var GFmt string = "old=%d"
            var GPrintStr string = "OLD"

            fn mutateSliceAndG() int {
                G = 2
                GSlice = []int{100, 200, 300, 400}
                return 3
            }

            fn mutateStrAndG() int {
                G = 2
                GStr = "WXYZ"
                return 3
            }

            fn mutateGForArr() int {
                G = 2
                return 3
            }

            fn swapPtrArr() int {
                GPtrArr = &GArr2
                return 2
            }

            fn swapChan(v int) int {
                GChan = Ch2
                return v
            }

            fn mutateGVal() int {
                GVal = 999
                return 88
            }

            fn swapGFmt() int {
                GFmt = "NEW=%d"
                return 7
            }

            fn mutatePrintStr() string {
                GPrintStr = "NEW"
                return "TAIL"
            }

            fn mutateStrForContains() string {
                GStr = "zzzz"
                return "bc"
            }

            fn recvInt(ch chan int) int {
                match <-ch {
                    Some(v) => { return v }
                    None => { return -1 }
                }
            }

            fn Run() int {
                // 1. Slice expr on global slice: GSlice[G:mutateSliceAndG()] -> [20, 30]
                G = 1
                GSlice = []int{10, 20, 30, 40}
                s1 := GSlice[G:mutateSliceAndG()]
                if len(s1) * 1000 + s1[0] != 2020 || s1[1] != 30 {
                    return -1
                }

                // 2. Slice expr on global string: GStr[G:mutateStrAndG()] -> "bc"
                G = 1
                GStr = "abcd"
                s2 := GStr[G:mutateStrAndG()]
                if s2 != "bc" {
                    return -2
                }

                // 3. Slice expr on global array: GArr[G:mutateGForArr()] -> [20, 30]
                G = 1
                s3 := GArr[G:mutateGForArr()]
                if len(s3) * 1000 + s3[0] != 2020 || s3[1] != 30 {
                    return -3
                }

                // 4. Slice expr on dereferenced global array ptr: (*GPtrArr)[0:swapPtrArr()]
                GPtrArr = &GArr
                s4 := (*GPtrArr)[0:swapPtrArr()]
                if len(s4) != 2 || s4[0] != 10 || s4[1] != 20 {
                    return -4
                }

                // 5. Channel send: GChan <- swapChan(42) sends into Ch1
                GChan = Ch1
                GChan <- swapChan(42)
                if len(Ch1) != 1 || len(Ch2) != 0 || recvInt(Ch1) != 42 {
                    return -5
                }

                // 6. Select send: select { GChan <- swapChan(77) => {} } sends into Ch1
                GChan = Ch1
                select {
                    GChan <- swapChan(77) => {}
                }
                if len(Ch1) != 1 || len(Ch2) != 0 || recvInt(Ch1) != 77 {
                    return -6
                }

                // 7. Select with earlier arm reading GVal/GChan before later arm mutates them
                GChan = Ch1
                GVal = 55
                blocked := make(chan int, 0)
                select {
                    GChan <- GVal => {}
                    blocked <- mutateGVal() => {}
                }
                if len(Ch1) != 1 || recvInt(Ch1) != 55 {
                    return -7
                }

                // 8. fmt.Sprintf(GFmt, swapGFmt()) -> "old=7"
                GFmt = "old=%d"
                formatted := fmt.Sprintf(GFmt, swapGFmt())
                if formatted != "old=7" {
                    return -8
                }

                // 9. strings.Contains(GStr, mutateStrForContains()) -> true
                GStr = "abcd"
                if !strings.Contains(GStr, mutateStrForContains()) {
                    return -9
                }

                // 10. fmt.Println & fmt.Print on global string mutated by later arg
                GPrintStr = "OLD"
                fmt.Println(GPrintStr, mutatePrintStr())
                GPrintStr = "OLD"
                fmt.Print(GPrintStr, mutatePrintStr())

                return 1
            }
        "#
    );
    let (ret, stdout) = mink_rt::capture_stdout_during(|| prog.call_i64("Run"));
    assert_eq!(ret, 1);
    assert_eq!(stdout, "OLD TAIL\nOLDTAIL");
}

#[test]
fn diag_m2d_fix10_error_recovery_and_cross_pkg_map_index_parity() {
    fn diag_codes(src: &str) -> (Vec<String>, String) {
        let out = mink_driver::check_source("test.mink", src);
        let codes = out
            .diagnostics
            .iter()
            .filter_map(|d| d.code.clone())
            .collect();
        (codes, out.render_diagnostics_plain())
    }

    fn diag_codes_packages(files: &[(&str, &str)]) -> (Vec<String>, String) {
        let out = mink_driver::check_packages(files);
        let codes = out
            .diagnostics
            .iter()
            .filter_map(|d| d.code.clone())
            .collect();
        (codes, out.render_diagnostics_plain())
    }

    // M2D-FIX-10a Case 1: unannotated cyclic global in indexed call position -> E0418, NO E0242
    let (codes, plain) = diag_codes(indoc! {r#"
        package main

        var Idx int = 0
        var Handlers = []fn(int) int{ fn(x int) int { return A } }
        var A = Handlers[Idx](1)

        fn Run() int {
            return A
        }
    "#});
    assert!(
        codes.iter().any(|c| c == "E0418"),
        "expected E0418, got {codes:?}\n{plain}"
    );
    assert!(
        !codes.iter().any(|c| c == "E0242"),
        "unexpected spurious E0242, got {codes:?}\n{plain}"
    );

    // M2D-FIX-10a Case 2: cross-pkg broken Handlers + private index -> E0261, NO E0242
    let (codes, plain) = diag_codes_packages(&[
        (
            "p/p.mink",
            indoc! {r#"
                package p

                var Handlers = bad_init_sym
                var secretIdx int = 0
            "#},
        ),
        (
            "main.mink",
            indoc! {r#"
                package main

                import "p"

                fn Run() int {
                    return p.Handlers[p.secretIdx](5)
                }
            "#},
        ),
    ]);
    assert!(
        codes.iter().any(|c| c == "E0261"),
        "expected E0261, got {codes:?}\n{plain}"
    );
    assert!(
        !codes.iter().any(|c| c == "E0242"),
        "unexpected spurious E0242, got {codes:?}\n{plain}"
    );

    // M2D-FIX-10a Case 3: broken local + cross-pkg private index -> E0261, NO E0242
    let (codes, plain) = diag_codes_packages(&[
        (
            "p/p.mink",
            indoc! {r#"
                package p

                var secretIdx int = 0
            "#},
        ),
        (
            "main.mink",
            indoc! {r#"
                package main

                import "p"

                fn Run() int {
                    hs := bad_init_sym
                    return hs[p.secretIdx](5)
                }
            "#},
        ),
    ]);
    assert!(
        codes.iter().any(|c| c == "E0261"),
        "expected E0261, got {codes:?}\n{plain}"
    );
    assert!(
        !codes.iter().any(|c| c == "E0242"),
        "unexpected spurious E0242, got {codes:?}\n{plain}"
    );

    // M2D-FIX-10a Case 4: broken container in GenericInst value expr preserves E0418 cycle on index
    let (codes, plain) = diag_codes(indoc! {r#"
        package main

        var Items = undefined_sym
        var A = Items[B].Field
        var B = A

        fn Run() int {
            return B
        }
    "#});
    assert!(
        codes.iter().any(|c| c == "E0418"),
        "expected E0418, got {codes:?}\n{plain}"
    );
    assert!(
        !codes.iter().any(|c| c == "E0242"),
        "unexpected spurious E0242, got {codes:?}\n{plain}"
    );

    // M2D-FIX-10a Case 5: broken receiver in FieldIndexCall preserves E0418 cycle on index
    let (codes, plain) = diag_codes(indoc! {r#"
        package main

        var BoxGlobal = undefined_sym
        var A = BoxGlobal.Fns[B](5)
        var B = A

        fn Run() int {
            return B
        }
    "#});
    assert!(
        codes.iter().any(|c| c == "E0418"),
        "expected E0418, got {codes:?}\n{plain}"
    );
    assert!(
        !codes.iter().any(|c| c == "E0242"),
        "unexpected spurious E0242, got {codes:?}\n{plain}"
    );

    // M2D-FIX-10b Case 1: cross-pkg MapHandlers[p.GlobalKey](5) -> E0214, NO E0242
    let (codes, plain) = diag_codes_packages(&[
        (
            "p/p.mink",
            indoc! {r#"
                package p

                var MapHandlers = map[string]fn(int) int{"k": fn(x int) int { return x * 10 }}
                var GlobalKey string = "k"
            "#},
        ),
        (
            "main.mink",
            indoc! {r#"
                package main

                import "p"

                fn Run() int {
                    return p.MapHandlers[p.GlobalKey](5)
                }
            "#},
        ),
    ]);
    assert!(
        codes.iter().any(|c| c == "E0214"),
        "expected E0214, got {codes:?}\n{plain}"
    );
    assert!(
        !codes.iter().any(|c| c == "E0242"),
        "unexpected spurious E0242, got {codes:?}\n{plain}"
    );

    // M2D-FIX-10b Case 2: cross-pkg MapHandlers[p.secretKey](5) -> E0261 + E0214, NO E0242
    let (codes, plain) = diag_codes_packages(&[
        (
            "p/p.mink",
            indoc! {r#"
                package p

                var MapHandlers = map[string]fn(int) int{"k": fn(x int) int { return x * 10 }}
                var secretKey string = "k"
            "#},
        ),
        (
            "main.mink",
            indoc! {r#"
                package main

                import "p"

                fn Run() int {
                    return p.MapHandlers[p.secretKey](5)
                }
            "#},
        ),
    ]);
    assert!(
        codes.iter().any(|c| c == "E0261") && codes.iter().any(|c| c == "E0214"),
        "expected E0261 + E0214, got {codes:?}\n{plain}"
    );
    assert!(
        !codes.iter().any(|c| c == "E0242"),
        "unexpected spurious E0242, got {codes:?}\n{plain}"
    );

    // M2D-FIX-10b Case 3: cross-pkg MapHandlers with cyclic key -> E0418 + E0214, NO E0242
    let (codes, plain) = diag_codes_packages(&[
        (
            "p/p.mink",
            indoc! {r#"
                package p

                var MapHandlers = map[string]fn(int) int{"k": fn(x int) int { return x * 10 }}
            "#},
        ),
        (
            "main.mink",
            indoc! {r#"
                package main

                import "p"

                var A = p.MapHandlers[B](5)
                var B = A

                fn Run() int {
                    return 0
                }
            "#},
        ),
    ]);
    assert!(
        codes.iter().any(|c| c == "E0418") && codes.iter().any(|c| c == "E0214"),
        "expected E0418 + E0214, got {codes:?}\n{plain}"
    );
    assert!(
        !codes.iter().any(|c| c == "E0242"),
        "unexpected spurious E0242, got {codes:?}\n{plain}"
    );

    // Negative controls: genuine type arguments on globals MUST still emit E0242
    assert_has_diag(
        "same_pkg_global_fn_type_arg",
        indoc! {r#"
            package main

            var GlobalFn fn(int) int = fn(x int) int { return x }

            fn Run() int {
                return GlobalFn[int](5)
            }
        "#},
        "E0242",
    );
    assert_has_diag_packages(
        "cross_pkg_global_fn_type_arg",
        &[
            (
                "p/p.mink",
                indoc! {r#"
                    package p

                    var GlobalFn fn(int) int = fn(x int) int { return x }
                "#},
            ),
            (
                "main.mink",
                indoc! {r#"
                    package main

                    import "p"

                    fn Run() int {
                        return p.GlobalFn[int](5)
                    }
                "#},
            ),
        ],
        "E0242",
    );
    assert_has_diag(
        "same_pkg_handlers_type_arg",
        indoc! {r#"
            package main

            var Handlers = []fn(int) int{ fn(x int) int { return x } }

            fn Run() int {
                return Handlers[int](5)
            }
        "#},
        "E0242",
    );
    assert_has_diag_packages(
        "cross_pkg_handlers_type_arg",
        &[
            (
                "p/p.mink",
                indoc! {r#"
                    package p

                    var Handlers = []fn(int) int{ fn(x int) int { return x } }
                "#},
            ),
            (
                "main.mink",
                indoc! {r#"
                    package main

                    import "p"

                    fn Run() int {
                        return p.Handlers[int](5)
                    }
                "#},
            ),
        ],
        "E0242",
    );
    assert_has_diag(
        "same_pkg_handlers_two_type_args",
        indoc! {r#"
            package main

            var Handlers = []fn(int) int{ fn(x int) int { return x } }

            fn Run() int {
                return Handlers[int, string](5)
            }
        "#},
        "E0242",
    );
    assert_has_diag_packages(
        "cross_pkg_handlers_two_type_args",
        &[
            (
                "p/p.mink",
                indoc! {r#"
                    package p

                    var Handlers = []fn(int) int{ fn(x int) int { return x } }
                "#},
            ),
            (
                "main.mink",
                indoc! {r#"
                    package main

                    import "p"

                    fn Run() int {
                        return p.Handlers[int, string](5)
                    }
                "#},
            ),
        ],
        "E0242",
    );
}

// ============================================================================
// Iteration 4 Regression Tests (M2D-FIX-11a & M2D-FIX-11b)
// ============================================================================

#[test]
fn exec_m2d_fix11a_lower_place_array_base_freeze_on_mutating_index() {
    let prog = jit!(
        r#"
            package main

            type Cell struct {
                Val int
            }

            impl Cell {
                fn Add(*self, d int) {
                    self.Val += d
                }
            }

            type ArrBox struct {
                Arr   [2]int
                Cells [2]Cell
            }

            type Item struct {
                Arr [2]int
            }

            var A1 = [2]int{10, 20}
            var A2 = [2]int{100, 200}
            var GArrPtr *[2]int = &A1

            var GSliceOfArr = [][2]int{[2]int{10, 20}, [2]int{30, 40}}
            var OtherArrs = [][2]int{[2]int{100, 200}, [2]int{300, 400}}

            var BA = ArrBox{
                Arr:   [2]int{10, 20},
                Cells: [2]Cell{Cell{Val: 1}, Cell{Val: 2}},
            }
            var BB = ArrBox{
                Arr:   [2]int{30, 40},
                Cells: [2]Cell{Cell{Val: 3}, Cell{Val: 4}},
            }
            var GBoxPtr *ArrBox = &BA

            var Items = []Item{
                Item{Arr: [2]int{10, 20}},
                Item{Arr: [2]int{30, 40}},
            }
            var OtherItems = []Item{
                Item{Arr: [2]int{100, 200}},
                Item{Arr: [2]int{300, 400}},
            }
            var UpperGlobal int = 1

            var Mat1 = [2][2]int{[2]int{11, 22}, [2]int{33, 44}}
            var Mat2 = [2][2]int{[2]int{55, 66}, [2]int{77, 88}}
            var GMatPtr *[2][2]int = &Mat1

            fn swapArrPtr() int {
                GArrPtr = &A2
                return 0
            }

            fn clearSliceOfArr() int {
                GSliceOfArr = [][2]int{}
                return 1
            }

            fn rebindSliceOfArr() int {
                GSliceOfArr = OtherArrs
                return 1
            }

            fn swapBoxPtr() int {
                GBoxPtr = &BB
                return 1
            }

            fn replaceItemsIdx() int {
                Items = OtherItems
                return 1
            }

            fn shrinkItemsIdx() int {
                Items = []Item{}
                return 1
            }

            fn swapMatPtr() int {
                GMatPtr = &Mat2
                return 1
            }

            fn Run() int {
                // 1. (*GArrPtr)[swapArrPtr()]: read, pure-RHS assign, pure-RHS +=, &
                A1 = [2]int{10, 20}
                A2 = [2]int{100, 200}
                GArrPtr = &A1
                r1 := (*GArrPtr)[swapArrPtr()]
                if r1 != 10 {
                    return -1
                }

                GArrPtr = &A1
                (*GArrPtr)[swapArrPtr()] = 99
                if A1[0] != 99 || A2[0] != 100 {
                    return -2
                }

                GArrPtr = &A1
                (*GArrPtr)[swapArrPtr()] += 5
                if A1[0] != 104 || A2[0] != 100 {
                    return -3
                }

                GArrPtr = &A1
                p1 := &(*GArrPtr)[swapArrPtr()]
                if *p1 != 104 {
                    return -4
                }
                *p1 = 77
                if A1[0] != 77 || A2[0] != 100 {
                    return -5
                }

                // 2. GSliceOfArr[0][clearSliceOfArr()]: shrink read & pure-RHS assign (no OOB!)
                GSliceOfArr = [][2]int{[2]int{10, 20}, [2]int{30, 40}}
                w1 := GSliceOfArr[0][clearSliceOfArr()]
                if w1 != 20 || len(GSliceOfArr) != 0 {
                    return -6
                }

                GSliceOfArr = [][2]int{[2]int{10, 20}, [2]int{30, 40}}
                oldSlice := GSliceOfArr
                GSliceOfArr[0][clearSliceOfArr()] = 99
                if oldSlice[0][1] != 99 || len(GSliceOfArr) != 0 {
                    return -7
                }

                // Rebind to OtherArrs: read & pure-RHS assign
                GSliceOfArr = [][2]int{[2]int{10, 20}, [2]int{30, 40}}
                OtherArrs = [][2]int{[2]int{100, 200}, [2]int{300, 400}}
                w2 := GSliceOfArr[0][rebindSliceOfArr()]
                if w2 != 20 {
                    return -8
                }
                GSliceOfArr = [][2]int{[2]int{10, 20}, [2]int{30, 40}}
                oldSlice2 := GSliceOfArr
                GSliceOfArr[0][rebindSliceOfArr()] = 88
                if oldSlice2[0][1] != 88 || OtherArrs[0][1] != 200 {
                    return -9
                }

                // 3. GBoxPtr.Arr[swapBoxPtr()]: =, +=, read, &, AutoAddrOf
                BA = ArrBox{
                    Arr:   [2]int{10, 20},
                    Cells: [2]Cell{Cell{Val: 1}, Cell{Val: 2}},
                }
                BB = ArrBox{
                    Arr:   [2]int{30, 40},
                    Cells: [2]Cell{Cell{Val: 3}, Cell{Val: 4}},
                }
                GBoxPtr = &BA
                bRead := GBoxPtr.Arr[swapBoxPtr()]
                if bRead != 20 {
                    return -10
                }

                GBoxPtr = &BA
                GBoxPtr.Arr[swapBoxPtr()] = 99
                if BA.Arr[1] != 99 || BB.Arr[1] != 40 {
                    return -11
                }

                GBoxPtr = &BA
                GBoxPtr.Arr[swapBoxPtr()] += 5
                if BA.Arr[1] != 104 || BB.Arr[1] != 40 {
                    return -12
                }

                GBoxPtr = &BA
                bp := &GBoxPtr.Arr[swapBoxPtr()]
                if *bp != 104 {
                    return -13
                }

                GBoxPtr = &BA
                GBoxPtr.Cells[swapBoxPtr()].Add(100)
                if BA.Cells[1].Val != 102 || BB.Cells[1].Val != 4 {
                    return -14
                }

                // 4. GenericInst + array index: Items[UpperGlobal].Arr[replaceItemsIdx()] = 999
                Items = []Item{
                    Item{Arr: [2]int{10, 20}},
                    Item{Arr: [2]int{30, 40}},
                }
                OtherItems = []Item{
                    Item{Arr: [2]int{100, 200}},
                    Item{Arr: [2]int{300, 400}},
                }
                oldItems := Items
                Items[UpperGlobal].Arr[replaceItemsIdx()] = 999
                if oldItems[1].Arr[1] != 999 || OtherItems[1].Arr[1] != 400 {
                    return -15
                }

                Items = []Item{
                    Item{Arr: [2]int{10, 20}},
                    Item{Arr: [2]int{30, 40}},
                }
                oldItems2 := Items
                Items[UpperGlobal].Arr[shrinkItemsIdx()] = 555
                if oldItems2[1].Arr[1] != 555 || len(Items) != 0 {
                    return -16
                }

                // 5. 2D dereferenced array (*GMatPtr)[0][swapMatPtr()] & captured local array ptr
                Mat1 = [2][2]int{[2]int{11, 22}, [2]int{33, 44}}
                Mat2 = [2][2]int{[2]int{55, 66}, [2]int{77, 88}}
                GMatPtr = &Mat1
                if (*GMatPtr)[0][swapMatPtr()] != 22 {
                    return -17
                }
                GMatPtr = &Mat1
                (*GMatPtr)[0][swapMatPtr()] = 222
                if Mat1[0][1] != 222 || Mat2[0][1] != 66 {
                    return -18
                }

                la := [2]int{1, 2}
                lb := [2]int{3, 4}
                lp := &la
                swapLp := fn() int {
                    lp = &lb
                    return 1
                }
                (*lp)[swapLp()] = 77
                if la[1] != 77 || lb[1] != 4 {
                    return -19
                }

                return 1
            }
        "#
    );
    assert_eq!(prog.call_i64("Run"), 1);
}

#[test]
fn exec_m2d_fix11b_lower_fmt_call_stringer_mutation_eval_order() {
    let prog = jit!(
        r#"
            package main

            import "std/fmt"

            var GStr string = "OLD"
            var GFmt string = "old=%s"
            var GStrPtr *string = &GStr

            type MutStringer struct {
                Tag string
            }

            impl fmt.Stringer for MutStringer {
                fn String(self) string {
                    GStr = "NEW"
                    GFmt = "NEW=%s"
                    *GStrPtr = "MUTATED_LOCAL"
                    return self.Tag
                }
            }

            fn printlnGeneric[T fmt.Stringer](v T) {
                fmt.Println(GStr, v)
            }

            fn sprintfGeneric[T fmt.Stringer](v T) string {
                return fmt.Sprintf(GFmt, v)
            }

            fn Run() int {
                m := MutStringer{Tag: "TAIL"}
                var dynM fmt.Stringer = m

                // 1. fmt.Println(GStr, m) — StringerDirect
                GStr = "OLD"
                GStrPtr = &GStr
                fmt.Println(GStr, m)

                // 2. fmt.Println(GStr, v) — StringerBound
                GStr = "OLD"
                GStrPtr = &GStr
                printlnGeneric[MutStringer](m)

                // 3. fmt.Println(ls, m) — heap-escaped local string mutated by m.String()
                ls := "LOCAL_OLD"
                GStrPtr = &ls
                fmt.Println(ls, m)
                if ls != "MUTATED_LOCAL" {
                    return -1
                }

                // 4. fmt.Print(GStr, dynM) — StringerDynamic
                GStr = "OLD"
                GStrPtr = &GStr
                fmt.Print(GStr, dynM)

                // 5. fmt.Sprintf(GFmt, m) — StringerDirect
                GFmt = "old=%s"
                GStrPtr = &GStr
                s1 := fmt.Sprintf(GFmt, m)
                if s1 != "old=TAIL" {
                    return -2
                }

                // 6. fmt.Sprintf(GFmt, dynM) — StringerDynamic
                GFmt = "old=%s"
                s2 := fmt.Sprintf(GFmt, dynM)
                if s2 != "old=TAIL" {
                    return -3
                }

                // 7. fmt.Sprintf(GFmt, v) — StringerBound
                GFmt = "old=%s"
                s3 := sprintfGeneric[MutStringer](m)
                if s3 != "old=TAIL" {
                    return -4
                }

                // 8. Multi-arg fmt.Sprintf(GFmt, GStr, m) and fmt.Sprintf(GFmt, 7, m)
                GFmt = "old=%s:%s"
                GStr = "OLD"
                s4 := fmt.Sprintf(GFmt, GStr, m)
                if s4 != "old=OLD:TAIL" {
                    return -5
                }

                GFmt = "old=%d:%s"
                s5 := fmt.Sprintf(GFmt, 7, m)
                if s5 != "old=7:TAIL" {
                    return -6
                }

                return 1
            }
        "#
    );
    let (ret, stdout) = mink_rt::capture_stdout_during(|| prog.call_i64("Run"));
    assert_eq!(ret, 1);
    assert_eq!(stdout, "OLD TAIL\nOLD TAIL\nLOCAL_OLD TAIL\nOLDTAIL");
}
