use std::os::unix::fs::PermissionsExt;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use mink_test_support::{
    compile_aot_object, jit, jit_packages, snapshot_ast, snapshot_diag, snapshot_mir,
};

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

fn unique_temp_path(label: &str) -> PathBuf {
    let n = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!("mink_m2c_{}_{}_{}", std::process::id(), label, n))
}

// ============================================================================
// 1. Snapshots (AST, MIR, Diagnostics) — m2c__*.snap ONLY
// ============================================================================

#[test]
fn ast_m2c_generics_embedding_and_bounds() {
    snapshot_ast!(
        "ast_m2c_generics_embedding_and_bounds",
        r#"
            package main

            type Eq interface {
                fn Eq(self, other Self) bool
            }

            type Hash interface {
                fn Hash(self) int
            }

            type Reader interface {
                fn Read(*self) int
            }

            type Writer interface {
                fn Write(*self, v int) int
            }

            type ReadWriter interface {
                Reader
                Writer
                fn Flush(*self) int
            }

            type Box[T] struct {
                Val T
            }

            type Functor interface {
                type Item
                fn Map[U](self, f fn(Self.Item) U) U
            }

            impl[T] Box[T] {
                fn Transform[U Eq + Hash](self, f fn(T) U) U {
                    return f(self.Val)
                }
            }

            fn UseAll[T Eq + Hash, U, V Reader + Writer](a T, b U, c V) bool {
                _ = b
                _ = c
                return a.Eq(a) && a.Hash() > 0
            }

            fn Calls(b Box[int], f fn(int) string) {
                _ = b.Transform[string](f)
                _ = int.Default()
                _ = Self.Default()
            }
        "#
    );
}

#[test]
fn mir_m2c_embedding_upcast_and_generic_methods() {
    snapshot_mir!(
        "mir_m2c_embedding_upcast_and_generic_methods",
        r#"
            package main

            type Base interface {
                fn Id(self) int
            }

            type Left interface {
                Base
                fn LeftVal(self) int
            }

            type Right interface {
                Base
                fn RightVal(self) int
            }

            type Diamond interface {
                Left
                Right
                fn Sum(self) int
            }

            type Node struct {
                V int
            }

            impl Base for Node {
                fn Id(self) int { return self.V }
            }

            impl Left for Node {
                fn LeftVal(self) int { return self.V + 1 }
            }

            impl Right for Node {
                fn RightVal(self) int { return self.V + 2 }
            }

            impl Diamond for Node {
                fn Sum(self) int { return self.V * 3 }
            }

            type Default interface {
                fn Default() Self
            }

            impl Default for Node {
                fn Default() Self { return Node{V: 7} }
            }

            type Box[T] struct {
                Val T
            }

            impl[T] Box[T] {
                fn Map[U](self, f fn(T) U) Box[U] {
                    return Box[U]{Val: f(self.Val)}
                }
            }

            fn ReadBase(b Base) int {
                return b.Id()
            }

            fn MakeDefault[T Default]() T {
                return T.Default()
            }

            fn Run() int {
                d := Diamond(MakeDefault[Node]())
                b := Base(d)
                bx := Box[int]{Val: d.Id() + d.LeftVal() + d.RightVal() + b.Id()}
                mapped := bx.Map[int](fn(x int) int { return x + 1 })
                return mapped.Val
            }
        "#
    );
}

#[test]
fn diag_parser_m2c_errors() {
    snapshot_diag!(
        "diag_parser_generic_interface",
        r#"
            package main
            type Foo[T] interface {
                fn Get(self) T
            }
        "#
    );

    snapshot_diag!(
        "diag_parser_empty_tparams_and_malformed_bounds",
        r#"
            package main
            fn Empty[]() {}
            fn MissingPlus[T Eq Clone](x T) {}
            fn TrailingPlus[T Eq +](x T) {}
        "#
    );

    snapshot_diag!(
        "diag_parser_empty_method_type_args",
        r#"
            package main
            type S struct {}
            fn Bad(s S) {
                _ = s.Map[](1)
            }
        "#
    );
}

#[test]
fn diag_f17_generic_method_errors() {
    snapshot_diag!(
        "diag_f17_shadow_impl_tparam",
        r#"
            package main
            type Box[T] struct { Val T }
            impl[T] Box[T] {
                fn BadShadow[T](self, x T) T { return x }
            }
        "#
    );

    snapshot_diag!(
        "diag_f17_self_as_tparam",
        r#"
            package main
            type Box[T] struct { Val T }
            impl[T] Box[T] {
                fn BadSelf[Self](self, x Self) Self { return x }
            }
        "#
    );

    snapshot_diag!(
        "diag_f17_method_targ_arity_and_bound",
        r#"
            package main
            type Eq interface { fn Eq(self, other Self) bool }
            type NoEq struct { V int }
            type Box[T] struct { Val T }
            impl[T] Box[T] {
                fn NeedEq[U Eq](self, u U) bool { return u.Eq(u) }
            }
            fn Test(b Box[int], n NoEq) {
                _ = b.NeedEq[int, bool](1)
                _ = b.NeedEq[NoEq](n)
            }
        "#
    );

    snapshot_diag!(
        "diag_f17_interface_method_conformance_and_obj_safety",
        r#"
            package main
            type Eq interface { fn Eq(self, other Self) bool }
            type Hash interface { fn Hash(self) int }
            type Mapper interface {
                fn Map[U Eq](self, x U) U
            }
            type BadCount struct {}
            impl Mapper for BadCount {
                fn Map(self, x int) int { return x }
            }
            type BadBounds struct {}
            impl Mapper for BadBounds {
                fn Map[V Hash](self, x V) V { return x }
            }
            fn TakeDyn(m Mapper) {}
        "#
    );
}

#[test]
fn diag_f18_interface_embedding_errors() {
    snapshot_diag!(
        "diag_f18_embedding_cycles",
        r#"
            package main
            type SelfCyc interface {
                SelfCyc
                fn A(self) int
            }
            type MutA interface {
                MutB
                fn Ma(self) int
            }
            type MutB interface {
                MutA
                fn Mb(self) int
            }
        "#
    );

    snapshot_diag!(
        "diag_f18_conflicting_inherited_members",
        r#"
            package main
            type A interface {
                type Item
                fn Name(self) string
            }
            type B interface {
                type Item
                fn Name(self) string
            }
            type Clash interface {
                A
                B
            }
            type Shadow interface {
                A
                fn Name(self) string
            }
        "#
    );

    snapshot_diag!(
        "diag_f18_missing_super_impl_and_non_object_safe_super",
        r#"
            package main
            type Reader interface {
                fn Read(self) int
            }
            type ReadWriter interface {
                Reader
                fn Write(self, v int) int
            }
            type OnlyW struct {}
            impl ReadWriter for OnlyW {
                fn Write(self, v int) int { return v }
            }
            type NonObj interface {
                fn Eq(self, other Self) bool
            }
            type SubNonObj interface {
                NonObj
                fn Tag(self) int
            }
            fn TakeSub(x SubNonObj) {}
        "#
    );

    snapshot_diag!(
        "diag_f18_super_method_in_sub_impl",
        r#"
            package main
            type Reader interface {
                fn Read(self) int
            }
            type ReadWriter interface {
                Reader
                fn Write(self, v int) int
            }
            type File struct { V int }
            impl Reader for File {
                fn Read(self) int { return self.V }
            }
            impl ReadWriter for File {
                fn Read(self) int { return self.V }
                fn Write(self, v int) int { return v }
            }
        "#
    );
}

#[test]
fn diag_f19_and_f20_multi_bound_and_static_dispatch_errors() {
    snapshot_diag!(
        "diag_f19_missing_one_bound_and_ambiguous",
        r#"
            package main
            type Eq interface { fn Eq(self, other Self) bool }
            type Hash interface { fn Hash(self) int }
            type OnlyEq struct { V int }
            impl Eq for OnlyEq { fn Eq(self, other Self) bool { return self.V == other.V } }
            type Set[T Eq + Hash] struct { Items []T }
            fn NeedBoth[T Eq + Hash](x T) int { return x.Hash() }
            fn BadCall(o OnlyEq) int {
                var s Set[OnlyEq] = Set[OnlyEq]{Items: []OnlyEq{o}}
                _ = s
                return NeedBoth(o)
            }
            type Left interface { fn Ping(self) int }
            type Right interface { fn Ping(self) int }
            fn Ambig[T Left + Right](x T) int {
                return x.Ping()
            }
        "#
    );

    snapshot_diag!(
        "diag_f20_static_dispatch_errors",
        r#"
            package main
            type HasInst interface {
                fn Get(self) int
            }
            type FactoryA interface {
                fn Make() Self
            }
            type FactoryB interface {
                fn Make() Self
            }
            type Thing struct { V int }
            impl FactoryA for Thing {
                fn Make() Self { return Thing{V: 1} }
            }
            impl FactoryB for Thing {
                fn Make() Self { return Thing{V: 2} }
            }
            fn CallInstStatically[T HasInst]() int {
                return T.Get()
            }
            fn CallMissing[T HasInst]() int {
                return T.Unknown()
            }
            fn CallAmbigStatic() Thing {
                return Thing.Make()
            }
        "#
    );

    // Cross-package unexported interface / method static dispatch must emit E0261.
    let priv_out = mink_driver::check_packages(&[
        (
            "secret/secret.mink",
            r#"
                package secret
                type hidden interface {
                    fn Make() Self
                }
                type Pub struct { V int }
                impl hidden for Pub {
                    fn Make() Self { return Pub{V: 1} }
                }
            "#,
        ),
        (
            "main.mink",
            r#"
                package main
                import "secret"
                fn Run() int {
                    p := secret.Pub.Make()
                    return p.V
                }
            "#,
        ),
    ]);
    assert!(
        priv_out.has_errors()
            && priv_out
                .diagnostics
                .iter()
                .any(|d| d.code.as_deref() == Some("E0261")),
        "expected E0261 for private foreign static interface call, got: {:?}",
        priv_out.diagnostics
    );
}

// ============================================================================
// 2. Execution Tests (JIT) — F17, F18, F19, F20 & Cross-Feature
// ============================================================================

#[test]
fn exec_f17_inherent_generic_methods_explicit_and_inferred() {
    let eng = jit!(
        r#"
            package main

            type Box[T] struct {
                Val T
            }

            impl[T] Box[T] {
                fn Map[U](self, f fn(T) U) Box[U] {
                    return Box[U]{Val: f(self.Val)}
                }

                fn MapPtr[U](*self, f fn(T) U) Box[U] {
                    return Box[U]{Val: f(self.Val)}
                }

                fn PairWith[U](self, other U) (T, U) {
                    return (self.Val, other)
                }

                fn Combine[U, V](self, u U, f fn(T, U) V) V {
                    return f(self.Val, u)
                }
            }

            type Converter struct {
                Bias int
            }

            impl Converter {
                fn Apply[U](self, x int, f fn(int) U) U {
                    return f(x + self.Bias)
                }

                fn MakePair[A, B](a A, b B) (A, B) {
                    return (a, b)
                }
            }

            type MyOpt[T] enum {
                Empty
                Full(T)
            }

            impl[T] MyOpt[T] {
                fn MapOr[U](self, def U, f fn(T) U) U {
                    match self {
                        MyOpt.Empty => { return def }
                        MyOpt.Full(v) => { return f(v) }
                    }
                }
            }

            type Wrapper[T] T

            impl[T] Wrapper[T] {
                fn Convert[U](self, f fn(Wrapper[T]) U) U {
                    return f(self)
                }
            }

            type Meter int

            impl Meter {
                fn MapInt[U](self, f fn(int) U) U {
                    return f(int(self))
                }
            }

            fn Run() int {
                b := Box[int]{Val: 10}
                // Explicit method type arg + chained calls
                b2 := b.Map[int](fn(x int) int { return x * 2 }).Map[string](fn(x int) string {
                    if x == 20 { return "twenty" }
                    return "other"
                })
                score := 0
                if b2.Val == "twenty" {
                    score += 10
                }
                // Inferred method type arg + auto-addr-of pointer receiver
                b3 := b.MapPtr(fn(x int) int { return x + 5 })
                score += b3.Val // +15 => 25

                // Multi type param explicit & inferred
                t := b.PairWith[bool](true)
                if t.1 {
                    score += t.0 // +10 => 35
                }
                c := b.Combine[int, int](7, fn(a int, bb int) int { return a + bb })
                score += c // +17 => 52

                // Concrete struct generic instance & static method
                conv := Converter{Bias: 3}
                score += conv.Apply[int](4, fn(x int) int { return x * 2 }) // +14 => 66
                pr := Converter.MakePair[int, bool](8, true)
                if pr.1 {
                    score += pr.0 // +8 => 74
                }

                // Generic enum method
                o1 := MyOpt[int].Full(6)
                o2 := MyOpt[int].Empty
                score += o1.MapOr[int](0, fn(v int) int { return v * 2 }) // +12 => 86
                score += o2.MapOr(4, fn(v int) int { return v * 100 })    // +4 => 90

                // Generic & concrete newtype methods
                w := Wrapper[int](6)
                score += w.Convert[int](fn(v Wrapper[int]) int { return int(v) }) // +6 => 96
                m := Meter(4)
                score += m.MapInt[int](fn(v int) int { return v }) // +4 => 100
                return score
            }
        "#
    );
    assert_eq!(eng.call_i64("Run"), 100);
}

#[test]
fn exec_f17_interface_generic_methods_and_defaults() {
    let eng = jit!(
        r#"
            package main

            type Scoreable interface {
                fn Score(self) int
            }

            type Tag struct {
                N int
            }

            impl Scoreable for Tag {
                fn Score(self) int { return self.N }
            }

            type Mappable interface {
                type Item
                fn Map[U](self, f fn(Self.Item) U) U
                fn MapWithTag[U Scoreable](self, tag U, f fn(Self.Item, int) int) int {
                    return self.Map[int](fn(x Self.Item) int {
                        return f(x, tag.Score())
                    })
                }
            }

            type Holder[T] struct {
                Val T
            }

            // Alpha-renamed method type parameter `V` (interface declared `U`)
            impl[T] Mappable for Holder[T] {
                type Item = T
                fn Map[V](self, f fn(T) V) V {
                    return f(self.Val)
                }
            }

            fn RunGeneric[M Mappable](m M, f fn(M.Item) int) int {
                // Explicit + inferred generic interface method calls through bound
                a := m.Map[int](f)
                b := m.Map(f)
                c := m.MapWithTag[Tag](Tag{N: 5}, fn(x M.Item, s int) int {
                    return f(x) + s
                })
                return a + b + c
            }

            fn Run() int {
                h := Holder[int]{Val: 10}
                // Direct impl calls (explicit + default generic method)
                direct := h.Map[int](fn(x int) int { return x + 1 })
                def_call := h.MapWithTag(Tag{N: 3}, fn(x int, s int) int { return x * s })
                // Bounded generic dispatch
                via_bound := RunGeneric[Holder[int]](h, fn(x int) int { return x + 2 })
                // direct=11, def_call=30, via_bound=12+12+17=41 => 82
                return direct + def_call + via_bound
            }
        "#
    );
    assert_eq!(eng.call_i64("Run"), 82);
}

#[test]
fn exec_f18_interface_embedding_dynamic_upcast_diamond_defer_go_fmt_and_gc() {
    let eng = jit!(
        r#"
            package main

            import "std/fmt"

            type Base interface {
                fn Id(*self) int
                fn Bump(*self, delta int)
            }

            type Left interface {
                Base
                fn LeftVal(*self) int
            }

            type Right interface {
                Base
                fn RightVal(*self) int
            }

            type Diamond interface {
                Left
                Right
                fmt.Stringer
                fn Total(*self) int
            }

            type Counter struct {
                Val int
                Tag string
            }

            impl Base for Counter {
                fn Id(*self) int { return self.Val }
                fn Bump(*self, delta int) { self.Val = self.Val + delta }
            }

            impl Left for Counter {
                fn LeftVal(*self) int { return self.Val + 10 }
            }

            impl Right for Counter {
                fn RightVal(*self) int { return self.Val + 20 }
            }

            impl fmt.Stringer for Counter {
                fn String(self) string { return self.Tag }
            }

            impl Diamond for Counter {
                fn Total(*self) int { return self.Val * 2 }
            }

            type BaseHolder struct {
                B Base
            }

            fn CallBase(b Base) int {
                b.Bump(1)
                return b.Id()
            }

            fn CallLeft(l Left) int {
                return l.Id() + l.LeftVal()
            }

            fn CallRight(r Right) int {
                return r.Id() + r.RightVal()
            }

            fn TestDeferUpcast(d Diamond) int {
                defer d.Bump(5)
                return d.Id()
            }

            fn Run() int {
                c := Counter{Val: 10, Tag: "cnt"}
                // Pointer-boxed fat pointer so mutations are shared across upcasts
                var d Diamond = &c
                // Direct calls to inherited superinterface methods on subinterface
                s0 := d.Id() + d.LeftVal() + d.RightVal() + d.Total() // 10 + 20 + 30 + 20 = 80

                // Implicit upcasts via assignment, call argument, and explicit conversion
                var l Left = d
                var r Right = d
                var b Base = d
                b2 := Base(l)
                _ = b2

                // Upcasted fat pointer shares the exact same underlying Counter pointer
                after_bump := CallBase(d) // bumps 10 -> 11, returns 11
                s1 := CallLeft(l)         // 11 + 21 = 32
                s2 := CallRight(r)        // 11 + 31 = 42
                s3 := b.Id()              // 11

                // defer on inherited superinterface method
                before_defer := TestDeferUpcast(d) // returns 11, defers Bump(5) => 16
                after_defer := c.Val               // 16

                // go goroutine on inherited superinterface method
                done := make(chan int, 1)
                go func_bump(d, done)
                _ = <-done
                after_go := c.Val // 16 + 4 = 20

                // fmt.Sprintf on subinterface embedding fmt.Stringer
                formatted := fmt.Sprintf("[%s]", d)
                fmt_ok := 0
                if formatted == "[cnt]" {
                    fmt_ok = 1
                }

                // Value-boxed Diamond + heap-stored upcast + GC stress
                var val_d Diamond = Counter{Val: 7, Tag: "val"}
                holder := BaseHolder{B: val_d}
                holder_ptr := &holder
                var slice_b []Base = []Base{val_d, b}
                gc()
                gc()
                gc_sum := holder_ptr.B.Id() + slice_b[0].Id() + slice_b[1].Id() // 7 + 7 + 20 = 34

                // 80 + 11 + 32 + 42 + 11 + 11 + 16 + 20 + 1 + 34 = 258
                return s0 + after_bump + s1 + s2 + s3 + before_defer + after_defer + after_go + fmt_ok + gc_sum
            }

            fn func_bump(d Diamond, done chan int) {
                d.Bump(4)
                done <- 1
            }
        "#
    );
    assert_eq!(eng.call_i64("Run"), 258);
}

#[test]
fn exec_f18_inherited_assoc_types_and_cross_package_embedding() {
    let eng = jit_packages!([
        "io/io.mink" => r#"
                package io

                type Reader interface {
                    type Chunk
                    fn Read(self) Self.Chunk
                }

                type Writer interface {
                    fn Write(self, n int) int
                }

                type Point struct {
                    X int
                }

                type Factory interface {
                    fn Zero() Self
                }

                impl Factory for Point {
                    fn Zero() Self { return Point{X: 9} }
                }
            "#,
        "main.mink" => r#"
                package main

                import "io"

                type MyReader = io.Reader

                type ReadWriter interface {
                    MyReader
                    io.Writer
                    fn Echo(self) Self.Chunk
                }

                type Pipe struct {
                    Val int
                }

                impl io.Reader for Pipe {
                    type Chunk = int
                    fn Read(self) int { return self.Val }
                }

                impl io.Writer for Pipe {
                    fn Write(self, n int) int { return self.Val + n }
                }

                impl ReadWriter for Pipe {
                    fn Echo(self) Self.Chunk { return self.Val * 2 }
                }

                type Wrap[T] struct {
                    Inner T
                }

                impl[T io.Reader] io.Reader for Wrap[T] {
                    type Chunk = T.Chunk
                    fn Read(self) Self.Chunk { return self.Inner.Read() }
                }

                impl[T io.Writer] io.Writer for Wrap[T] {
                    fn Write(self, n int) int { return self.Inner.Write(n) }
                }

                impl[T io.Reader + io.Writer] ReadWriter for Wrap[T] {
                    fn Echo(self) Self.Chunk { return self.Inner.Read() }
                }

                fn UseRW[T ReadWriter](rw T) (T.Chunk, int) {
                    return (rw.Echo(), rw.Write(3))
                }

                type Box[T] struct {
                    Val T
                }

                impl[T] Box[T] {
                    fn New(v T) Box[T] { return Box[T]{Val: v} }
                }

                fn Run() int {
                    p := Pipe{Val: 10}
                    r1 := UseRW(p) // (20, 13)
                    w := Wrap[Pipe]{Inner: Pipe{Val: 5}}
                    r2 := UseRW(w) // (5, 8)
                    // Cross-package static interface call & Box[pkg.Point].New
                    pt := io.Point.Zero()
                    bp := Box[io.Point].New(pt)
                    // 20 + 13 + 5 + 8 + 9 = 55
                    return r1.0 + r1.1 + r2.0 + r2.1 + bp.Val.X
                }
            "#
    ]);
    assert_eq!(eng.call_i64("Run"), 55);
}

#[test]
fn exec_f19_multi_bound_generics_and_transitive_satisfaction() {
    let eng = jit!(
        r#"
            package main

            type Eq interface {
                fn Eq(self, other Self) bool
            }

            type Hash interface {
                fn Hash(self) int
            }

            type Ord interface {
                Eq
                fn Cmp(self, other Self) int
            }

            type Key struct {
                V int
            }

            impl Eq for Key {
                fn Eq(self, other Self) bool { return self.V == other.V }
            }

            impl Hash for Key {
                fn Hash(self) int { return self.V * 31 }
            }

            impl Ord for Key {
                fn Cmp(self, other Self) int { return self.V - other.V }
            }

            type Entry[K Eq + Hash, V] struct {
                Key K
                Val V
            }

            impl[K Eq + Hash, V] Entry[K, V] {
                fn MatchHash(self, other K) int {
                    if self.Key.Eq(other) {
                        return self.Key.Hash()
                    }
                    return 0
                }
            }

            fn CheckEq[T Eq](a T, b T) bool {
                return a.Eq(b)
            }

            fn CheckEqAndOrd[T Eq + Ord](a T, b T) int {
                if a.Eq(b) {
                    return 0
                }
                return a.Cmp(b)
            }

            // Transitive satisfaction: `T Ord` satisfies both `Eq` and `Eq + Ord`!
            fn UseOrd[T Ord](a T, b T) int {
                if CheckEq(a, b) {
                    return 100
                }
                return CheckEqAndOrd(a, b)
            }

            // Mixed bounded/unbounded + redundant duplicate bound `[T Eq + Eq + Hash, U, V Ord]`
            fn Mixed[T Eq + Eq + Hash, U, V Ord](a T, u U, v1 V, v2 V) (int, U) {
                score := a.Hash() + UseOrd(v1, v2)
                if a.Eq(a) {
                    score += 1
                }
                return (score, u)
            }

            fn Run() int {
                k1 := Key{V: 2}
                k2 := Key{V: 5}
                e := Entry[Key, int]{Key: k1, Val: 7}
                h := e.MatchHash(k1) // 62
                m := Mixed(k1, 10, k2, k1) // (62 + 3 + 1, 10) = (66, 10)
                same := UseOrd(k1, k1) // 100
                // 62 + 66 + 10 + 100 + 7 = 245
                return h + m.0 + m.1 + same + e.Val
            }
        "#
    );
    assert_eq!(eng.call_i64("Run"), 245);
}

#[test]
fn exec_f20_static_interface_dispatch_all_receivers() {
    let eng = jit!(
        r#"
            package main

            type Default interface {
                fn Default() Self
                fn MakeTwice() (Self, Self) {
                    return (Self.Default(), Self.Default())
                }
            }

            type ExtDefault interface {
                Default
                fn Tag() int
            }

            type Parser interface {
                fn Parse[U](raw int, f fn(int) U) U
            }

            impl Default for int {
                fn Default() Self { return 42 }
            }

            impl Default for string {
                fn Default() Self { return "ok" }
            }

            impl Default for bool {
                fn Default() Self { return true }
            }

            type Point struct {
                X int
                Y int
            }

            impl Default for Point {
                fn Default() Self { return Point{X: 3, Y: 4} }
            }

            impl ExtDefault for Point {
                fn Tag() int { return 11 }
            }

            impl Parser for Point {
                fn Parse[U](raw int, f fn(int) U) U {
                    return f(raw + 1)
                }
            }

            type Box[T] struct {
                Val T
            }

            impl[T Default] Default for Box[T] {
                fn Default() Self { return Box[T]{Val: T.Default()} }
            }

            type Meter int

            impl Default for Meter {
                fn Default() Self { return Meter(9) }
            }

            impl[T Default] Default for Option[T] {
                fn Default() Self { return Option[T].Some(T.Default()) }
            }

            fn NewDefault[T Default]() T {
                return T.Default()
            }

            fn NewViaSub[T ExtDefault]() (T, int) {
                return (T.Default(), T.Tag())
            }

            fn RunParser[T Parser](n int) int {
                return T.Parse[int](n, fn(v int) int { return v * 2 })
            }

            type Shadow struct {
                Val int
            }

            impl Shadow {
                fn Default(self) int { return self.Val }
            }

            fn TestPrimitiveShadowing() int {
                // Local variable named `int` shadows primitive type receiver!
                int := Shadow{Val: 13}
                return int.Default()
            }

            fn Run() int {
                score := 0
                score += int.Default() // 42
                if string.Default() == "ok" && bool.Default() {
                    score += 8 // 50
                }
                p := Point.Default()
                score += p.X + p.Y // +7 => 57

                // Generic default method calling `Self.Default()`
                pp := Point.MakeTwice()
                score += pp.0.X + pp.1.Y // +7 => 64

                // Type parameter static dispatch (direct, inherited from superinterface, generic static)
                p2 := NewDefault[Point]()
                score += p2.X // +3 => 67
                sub_res := NewViaSub[Point]()
                score += sub_res.0.Y + sub_res.1 // +15 => 82
                score += RunParser[Point](4) // +(4+1)*2 = +10 => 92

                // Generic nominal static interface call (explicit + inferred from expected)
                b1 := Box[int].Default()
                var b2 Box[Point] = Box.Default()
                score += b1.Val + b2.Val.X // +45 => 137

                // Newtype & Option static interface calls
                m := Meter.Default()
                score += int(m) // +9 => 146
                opt := Option[int].Default()
                match opt {
                    Some(v) => { score += v } // +42 => 188
                    None => {}
                }

                // Local variable shadowing primitive receiver
                score += TestPrimitiveShadowing() // +13 => 201
                return score
            }
        "#
    );
    assert_eq!(eng.call_i64("Run"), 201);
}

#[test]
fn exec_disambiguation_field_index_calls_and_slicing() {
    let eng = jit!(
        r#"
            package main

            const IDX_ONE = 1

            type myPrivate struct {
                V int
            }

            type Dispatch struct {
                FnSlice []fn(int) int
                FnArr   [2]fn(int) int
                FnMap   map[string]fn(int) int
                Items   []int
            }

            impl Dispatch {
                fn Map[U](self, f fn(int) U) U {
                    return f(self.Items[0])
                }
            }

            fn Run() int {
                add1 := fn(x int) int { return x + 1 }
                mul2 := fn(x int) int { return x * 2 }
                m := map[string]fn(int) int{"add": add1, "mul": mul2}
                d := Dispatch{
                    FnSlice: []fn(int) int{add1, mul2},
                    FnArr:   [2]fn(int) int{add1, mul2},
                    FnMap:   m,
                    Items:   []int{10, 20, 30},
                }
                i := 1
                key := "mul"
                p := &d

                // Indexing callable struct fields by local, const, literal, expression, and ptr auto-deref
                r1 := d.FnSlice[i](5)        // 10
                r2 := d.FnArr[IDX_ONE](6)    // 12
                r3 := 0
                match d.FnMap[key] {
                    Some(f) => { r3 = f(7) } // 14
                    None => {}
                }
                r4 := p.FnSlice[i](8)        // 16
                r5 := d.FnSlice[0](9)        // 10
                r6 := d.FnSlice[i - 1](10)   // 11
                r7 := (d.FnSlice[i])(4)      // 8

                // Closure capturing `i` inside `d.FnSlice[i](...)`
                call_captured := fn(v int) int {
                    return d.FnSlice[i](v)
                }
                r8 := call_captured(3)       // 6

                // Slicing & ordinary indexing remain untouched
                sub := d.Items[1:3]
                r9 := sub[0] + sub[1]        // 50

                // Generic method call with lowercase private type argument on the SAME struct!
                mp := d.Map[myPrivate](fn(x int) myPrivate { return myPrivate{V: x + 3} })
                r10 := mp.V                  // 13

                // 10 + 12 + 14 + 16 + 10 + 11 + 8 + 6 + 50 + 13 = 150
                return r1 + r2 + r3 + r4 + r5 + r6 + r7 + r8 + r9 + r10
            }
        "#
    );
    assert_eq!(eng.call_i64("Run"), 150);
}

#[test]
fn exec_m2c_macros_with_generics_embedding_and_bounds() {
    let eng = jit!(
        r#"
            package main

            type Base interface {
                fn Val(self) int
            }

            type Ext interface {
                Base
                fn Bonus(self) int
            }

            type Default interface {
                fn Default() Self
            }

            type Item struct {
                N int
            }

            impl Base for Item {
                fn Val(self) int { return self.N }
            }

            impl Ext for Item {
                fn Bonus(self) int { return self.N * 2 }
            }

            impl Default for Item {
                fn Default() Self { return Item{N: 7} }
            }

            impl Item {
                fn Apply[U](self, f fn(int) U) U {
                    return f(self.N)
                }
            }

            fn Compute[T Ext + Default]() int {
                it := T.Default()
                var e Ext = it
                var b Base = e
                return b.Val() + e.Bonus()
            }

            macro ConstAnswer() Ast {
                it := Item.Default()
                a := it.Apply[int](fn(x int) int { return x + 3 })
                b := Compute[Item]()
                return ast_parse_expr(int_to_string(a + b))
            }

            fn Run() int {
                // a = 10, b = 7 + 14 = 21 => 31
                return ConstAnswer!()
            }
        "#
    );
    assert_eq!(eng.call_i64("Run"), 31);
}

// ============================================================================
// 3. AOT Object & Link Verification (Strictly In-Process — No Execution Spawn)
// ============================================================================

#[test]
fn aot_links_m2c_all_features() {
    let obj_bytes = compile_aot_object!(
        r#"
            package main

            import "std/fmt"

            type Base interface {
                fn Id(*self) int
                fn Inc(*self)
            }

            type Left interface {
                Base
                fn L(*self) int
            }

            type Right interface {
                Base
                fn R(*self) int
            }

            type Diamond interface {
                Left
                Right
                fmt.Stringer
                fn All(*self) int
            }

            type Default interface {
                fn Default() Self
            }

            type Node struct {
                V int
            }

            impl Base for Node {
                fn Id(*self) int { return self.V }
                fn Inc(*self) { self.V = self.V + 1 }
            }

            impl Left for Node {
                fn L(*self) int { return self.V + 10 }
            }

            impl Right for Node {
                fn R(*self) int { return self.V + 20 }
            }

            impl fmt.Stringer for Node {
                fn String(self) string { return "node" }
            }

            impl Diamond for Node {
                fn All(*self) int { return self.V * 3 }
            }

            impl Default for Node {
                fn Default() Self { return Node{V: 5} }
            }

            type Box[T] struct {
                Val T
            }

            impl[T] Box[T] {
                fn Map[U](self, f fn(T) U) Box[U] {
                    return Box[U]{Val: f(self.Val)}
                }
            }

            fn MakeAndUse[T Diamond + Default]() int {
                n := T.Default()
                var d Diamond = &n
                defer d.Inc()
                var b Base = d
                b.Inc()
                s := fmt.Sprintf("%s", d)
                _ = s
                return d.Id() + d.L() + d.R() + d.All()
            }

            fn main() int {
                res := MakeAndUse[Node]()
                bx := Box[int]{Val: res}.Map[int](fn(x int) int { return x + 1 })
                fmt.Println(bx.Val)
                return 0
            }
        "#
    );
    assert!(obj_bytes.len() > 256);

    let rt_lib = mink_codegen::find_runtime_staticlib()
        .expect("libmink_rt.a should exist; build with `cargo build -p mink-rt`");
    let exe_path = unique_temp_path("m2c_bin");
    let link_res = mink_codegen::link_executable(&obj_bytes, &exe_path, &rt_lib);
    assert!(
        link_res.is_ok(),
        "linking M2c executable failed: {:?}",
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
// 4. Iteration 2 Targeted Regression & Coverage Suite (M2C-FIX-1..10)
// ============================================================================

#[test]
fn diag_and_exec_m2c_iter2_f19_generic_type_position_bounds() {
    let assert_has_code = |label: &str, src: &str, expected: &str, forbidden: Option<&str>| {
        let out = mink_driver::check_source("test.mink", src);
        let codes: Vec<&str> = out
            .diagnostics
            .iter()
            .filter_map(|d| d.code.as_deref())
            .collect();
        assert!(
            out.has_errors() && codes.contains(&expected),
            "{label}: expected `{expected}`, got codes={codes:?}, diags={:?}",
            out.diagnostics
        );
        if let Some(bad) = forbidden {
            assert!(
                !codes.contains(&bad),
                "{label}: must NOT emit `{bad}`, got codes={codes:?}"
            );
        }
    };

    // Unbounded generic fn param/return referencing bounded struct
    assert_has_code(
        "unbounded_fn_sorted_set",
        r#"
            package main
            type Ord interface { fn Cmp(self, other Self) int }
            type SortedSet[T Ord] struct { Items []T }
            fn Bad[T](s SortedSet[T]) SortedSet[T] { return s }
        "#,
        "E0256",
        None,
    );

    // Partial bound on generic fn missing second bound (`Hash`)
    assert_has_code(
        "partial_bound_set",
        r#"
            package main
            type Eq interface { fn Eq(self, other Self) bool }
            type Hash interface { fn Hash(self) int }
            type Set[T Eq + Hash] struct { Items []T }
            fn BadPartial[T Eq](s Set[T]) int { return 0 }
        "#,
        "E0256",
        None,
    );

    // Generic struct/enum/newtype holder + impl referencing bounded struct/enum/newtype
    for (label, decl) in [
        (
            "bad_struct_holder",
            "type BadHolder[T] struct { S SortedSet[T] }",
        ),
        (
            "bad_enum_holder",
            "type BadEnumHolder[T] enum { Wrap(OrdEnum[T]) }",
        ),
        ("bad_newtype_holder", "type BadNtHolder[T] OrdWrap[T]"),
        (
            "bad_impl_target",
            "impl[T] SortedSet[T] { fn Len(self) int { return len(self.Items) } }",
        ),
    ] {
        let src = format!(
            r#"
                package main
                type Ord interface {{ fn Cmp(self, other Self) int }}
                type SortedSet[T Ord] struct {{ Items []T }}
                type OrdEnum[T Ord] enum {{ Empty; One(T) }}
                type OrdWrap[T Ord] []T
                {decl}
            "#
        );
        assert_has_code(label, &src, "E0256", None);
    }

    // Soundness bypass repro: `EmptySets[NoOrd]()` & `Wrap[NoOrd]{S: None}`
    assert_has_code(
        "soundness_bypass_empty_sets_and_wrap",
        r#"
            package main
            type Ord interface { fn Cmp(self, other Self) int }
            type NoOrd struct { V int }
            type SortedSet[T Ord] struct { Items []T }
            fn EmptySets[T]() []SortedSet[T] { return []SortedSet[T]{} }
            type Wrap[T] struct { S Option[SortedSet[T]] }
            fn Run() int {
                xs := EmptySets[NoOrd]()
                w := Wrap[NoOrd]{S: None}
                _ = w
                return len(xs)
            }
        "#,
        "E0256",
        None,
    );

    // Assoc-type bound bypass must emit E0256 (NOT bogus E0403 layout recursion overflow)
    assert_has_code(
        "assoc_bound_bypass_emits_e0256_not_e0403",
        r#"
            package main
            type HasItem interface { type Item; fn Get(self) Self.Item }
            type NoImpl struct {}
            type Box[T HasItem] struct { Val T.Item }
            fn MakeNone[T]() Option[Box[T]] { return None }
            fn Run() int {
                x := MakeNone[NoImpl]()
                match x { Some(_) => { return 1 } None => { return 0 } }
            }
        "#,
        "E0256",
        Some("E0403"),
    );

    // Positive control: properly bounded generic struct/enum/newtype + assoc-projected `Inner[T.Out]`
    let eng = jit!(
        r#"
            package main
            type Ord interface { fn Cmp(self, other Self) int }
            type I1 interface { type Out }
            type I2 interface { type Val }
            type Num struct { V int }
            impl Ord for Num { fn Cmp(self, other Self) int { return self.V - other.V } }
            type Seed struct {}
            impl I1 for Seed { type Out = Num }
            impl I2 for Num { type Val = int }
            type SortedSet[T Ord] struct { Items []T }
            type OrdEnum[T Ord] enum { Empty; One(T) }
            type OrdWrap[T Ord] []T
            type GoodHolder[T Ord] struct { S SortedSet[T]; O OrdEnum[T]; W OrdWrap[T] }
            type Inner[U I2] struct { G U.Val }
            type Outer[T I1] struct { F Option[Inner[T.Out]] }
            fn Good[T Ord](s SortedSet[T]) int { return len(s.Items) }
            fn Run() int {
                h := GoodHolder[Num]{
                    S: SortedSet[Num]{Items: []Num{Num{V: 7}}},
                    O: OrdEnum[Num].One(Num{V: 3}),
                    W: OrdWrap[Num]([]Num{Num{V: 9}}),
                }
                o := Outer[Seed]{F: Some(Inner[Num]{G: 11})}
                v := 0
                match o.F { Some(in_v) => { v = in_v.G } None => {} }
                return Good(h.S) + v
            }
        "#
    );
    assert_eq!(eng.call_i64("Run"), 12);
}

#[test]
fn exec_and_diag_m2c_iter2_field_index_defer_go_chain_and_non_int() {
    // JIT execution: defer/go on `s.FnSlice[i](...)`, newtypes, and `s.FnSlice[h.Idx]` / `h.Inner.Idx`
    let eng = jit!(
        r#"
            package main

            type InnerIdx struct {
                Idx int
            }

            type IdxHolder[T] struct {
                Idx   int
                Inner InnerIdx
                Tag   T
            }

            type WrapHolder IdxHolder[int]
            type FnItem fn(int) int
            type FnList []FnItem
            type DeferFnItem fn(*int)
            type DeferFnList []DeferFnItem

            type Dispatch struct {
                DeferFns   []fn(*int)
                GoFns      []fn(chan int)
                FnSlice    []fn(int) int
                FnArr      [2]fn(int) int
                NtFns      FnList
                NtDeferFns DeferFnList
            }

            fn TestDeferVarIdx(d Dispatch, i int, out *int) {
                idx := i
                defer d.DeferFns[idx](out)
                // Mutating idx after defer must NOT affect the snapshotted callee!
                idx = 0
                _ = idx
            }

            fn TestDeferFieldChain(d Dispatch, h IdxHolder[int], out *int) {
                defer d.DeferFns[h.Inner.Idx](out)
            }

            fn TestDeferNewtype(d Dispatch, i int, out *int) {
                defer d.NtDeferFns[i](out)
            }

            fn Run() int {
                add1 := fn(x int) int { return x + 1 }
                mul10 := fn(x int) int { return x * 10 }
                inc10 := fn(p *int) { *p = *p + 10 }
                inc20 := fn(p *int) { *p = *p + 20 }
                d := Dispatch{
                    DeferFns: []fn(*int){inc10, inc20},
                    GoFns: []fn(chan int){
                        fn(ch chan int) { ch <- 100 },
                        fn(ch chan int) { ch <- 200 },
                    },
                    FnSlice:    []fn(int) int{add1, mul10},
                    FnArr:      [2]fn(int) int{add1, mul10},
                    NtFns:      FnList([]FnItem{FnItem(add1), FnItem(mul10)}),
                    NtDeferFns: DeferFnList([]DeferFnItem{DeferFnItem(inc10), DeferFnItem(inc20)}),
                }

                // 1. defer with local variable index (M2C-FIX-2)
                out1 := 0
                i := 1
                TestDeferVarIdx(d, i, &out1) // 20

                // 2. go with local variable index (M2C-FIX-2)
                ch1 := make(chan int, 1)
                j := 1
                go d.GoFns[j](ch1)
                g1 := 0
                match <-ch1 { Some(v) => { g1 = v } None => {} } // 200

                // 3. Field-access index chains: h.Idx, h.Inner.Idx, pointer auto-deref, newtype, closure capture (M2C-FIX-8)
                h := IdxHolder[int]{Idx: 1, Inner: InnerIdx{Idx: 1}, Tag: 0}
                hp := &h
                wh := WrapHolder(h)
                c1 := d.FnSlice[h.Idx](7)        // 70
                c2 := d.FnSlice[h.Inner.Idx](3)  // 30
                c3 := d.FnArr[hp.Idx](4)         // 40
                c4 := d.FnSlice[wh.Idx](5)       // 50
                cap_fn := fn(v int) int { return d.FnSlice[h.Inner.Idx](v) }
                c5 := cap_fn(2)                  // 20

                // 4. defer & go with field-chain index + newtype callable container
                out2 := 0
                TestDeferFieldChain(d, h, &out2) // 20
                out3 := 0
                TestDeferNewtype(d, i, &out3) // 20
                ch2 := make(chan int, 1)
                go d.GoFns[h.Inner.Idx](ch2)
                g2 := 0
                match <-ch2 { Some(v) => { g2 = v } None => {} } // 200
                nt_val := d.NtFns[i](6) // 60

                // 20 + 200 + 70 + 30 + 40 + 50 + 20 + 20 + 20 + 200 + 60 = 730
                return out1 + g1 + c1 + c2 + c3 + c4 + c5 + out2 + out3 + g2 + nt_val
            }
        "#
    );
    assert_eq!(eng.call_i64("Run"), 730);

    // Non-`int` indices must emit E0206 cleanly (M2C-FIX-3), never crash Cranelift!
    for (label, src) in [
        (
            "slice_i32_idx",
            r#"
                package main
                type H struct { Fns []fn(int) int }
                fn Run() int {
                    h := H{Fns: []fn(int) int{fn(x int) int { return x + 1 }}}
                    var idx i32 = 0
                    return h.Fns[idx](41)
                }
            "#,
        ),
        (
            "array_u32_idx",
            r#"
                package main
                type H struct { Fns [1]fn(int) int }
                fn Run() int {
                    h := H{Fns: [1]fn(int) int{fn(x int) int { return x + 1 }}}
                    var idx u32 = 0
                    return h.Fns[idx](41)
                }
            "#,
        ),
        (
            "field_chain_i32_idx",
            r#"
                package main
                type BadIdx struct { Idx i32 }
                type H struct { Fns []fn(int) int }
                fn Run() int {
                    h := H{Fns: []fn(int) int{fn(x int) int { return x + 1 }}}
                    b := BadIdx{Idx: 0}
                    return h.Fns[b.Idx](41)
                }
            "#,
        ),
    ] {
        let out = mink_driver::check_source("test.mink", src);
        let codes: Vec<&str> = out
            .diagnostics
            .iter()
            .filter_map(|d| d.code.as_deref())
            .collect();
        assert!(
            out.has_errors() && codes.contains(&"E0206"),
            "{label}: expected E0206, got codes={codes:?}, diags={:?}",
            out.diagnostics
        );
    }

    // Cross-package private field in `s.FnSlice[p.secret](x)` must emit E0261
    let priv_out = mink_driver::check_packages(&[
        (
            "sub/sub.mink",
            r#"
                package sub
                type Holder struct { secret int }
                fn Make() Holder { return Holder{secret: 0} }
            "#,
        ),
        (
            "main.mink",
            r#"
                package main
                import "sub"
                type H struct { Fns []fn(int) int }
                fn Run() int {
                    h := H{Fns: []fn(int) int{fn(x int) int { return x + 1 }}}
                    p := sub.Make()
                    return h.Fns[p.secret](41)
                }
            "#,
        ),
    ]);
    let priv_codes: Vec<&str> = priv_out
        .diagnostics
        .iter()
        .filter_map(|d| d.code.as_deref())
        .collect();
    assert!(
        priv_out.has_errors() && priv_codes.contains(&"E0261"),
        "expected E0261 on cross-package private index field, got codes={priv_codes:?}"
    );
}

#[test]
fn exec_and_diag_m2c_iter2_specialized_inherent_impls() {
    // Valid specialized inherent impls (`impl[T] Pair[T, T]`, `impl Box[int]`, `impl Box[string]`)
    let eng = jit!(
        r#"
            package main

            type Pair[A, B] struct {
                First  A
                Second B
            }

            impl[T] Pair[T, T] {
                fn Dup[U](x T, u U) (Pair[T, T], U) {
                    return (Pair[T, T]{First: x, Second: x}, u)
                }
                fn GetSecond[U](self, u U) (T, U) {
                    return (self.Second, u)
                }
            }

            type Box[T] struct {
                Val T
            }

            type IntBox = Box[int]

            impl Box[int] {
                fn FromInt[U](x int, u U) (Box[int], U) {
                    return (Box[int]{Val: x}, u)
                }
                fn Tag(self) int { return self.Val + 1 }
            }

            impl Box[string] {
                fn FromInt[U](x int, u U) (Box[string], U) {
                    return (Box[string]{Val: "s"}, u)
                }
                fn Tag(self) int { return len(self.Val) + 100 }
            }

            fn Run() int {
                r1 := Pair[int, int].Dup[int](7, 5)       // 7 + 7 + 5 = 19
                r2 := Pair.Dup[int](3, 4)                 // 3 + 3 + 4 = 10
                r3 := r1.0.GetSecond[int](2)              // 7 + 2 = 9
                b1 := Box[int].FromInt[int](10, 20)       // 10 + 20 = 30
                b2 := IntBox.FromInt[int](5, 6)           // 5 + 6 = 11
                b3 := Box[string].FromInt[int](0, 8)      // Tag = 101, u = 8
                t1 := b1.0.Tag()                          // 11
                t2 := b3.0.Tag()                          // 101
                // 19 + 10 + 9 + 30 + 11 + 8 + 11 + 101 = 199
                return (r1.0.First + r1.0.Second + r1.1) +
                    (r2.0.First + r2.0.Second + r2.1) +
                    (r3.0 + r3.1) +
                    (b1.0.Val + b1.1) +
                    (b2.0.Val + b2.1) +
                    b3.1 +
                    t1 +
                    t2
            }
        "#
    );
    assert_eq!(eng.call_i64("Run"), 199);

    // Negative cases: wrong arity -> E0242; inapplicable specialized impl -> E0233 (never Cranelift crash!)
    for (label, src, expected) in [
        (
            "pair_wrong_arity",
            r#"
                package main
                type Pair[A, B] struct { First A; Second B }
                impl[T] Pair[T, T] { fn Dup[U](x T, u U) (Pair[T, T], U) { return (Pair[T, T]{First: x, Second: x}, u) } }
                fn Run() int {
                    res := Pair[int].Dup[int](7, 5)
                    return res.1
                }
            "#,
            "E0242",
        ),
        (
            "pair_mismatched_instance_receiver",
            r#"
                package main
                type Pair[A, B] struct { First A; Second B }
                impl[T] Pair[T, T] { fn GetSecond[U](self, u U) (T, U) { return (self.Second, u) } }
                fn Run() int {
                    p := Pair[int, string]{First: 1, Second: "no"}
                    r := p.GetSecond[int](2)
                    return r.0 + r.1
                }
            "#,
            "E0233",
        ),
        (
            "box_mismatched_concrete_instance",
            r#"
                package main
                type Box[T] struct { Val T }
                impl Box[int] { fn Tag(self) int { return self.Val } }
                fn Run() int {
                    b := Box[string]{Val: "hi"}
                    return b.Tag()
                }
            "#,
            "E0233",
        ),
        (
            "box_mismatched_concrete_static",
            r#"
                package main
                type Box[T] struct { Val T }
                impl Box[int] { fn FromInt(x int) Box[int] { return Box[int]{Val: x} } }
                fn Run() int {
                    b := Box[string].FromInt(5)
                    return b.Val
                }
            "#,
            "E0233",
        ),
    ] {
        let out = mink_driver::check_source("test.mink", src);
        let codes: Vec<&str> = out
            .diagnostics
            .iter()
            .filter_map(|d| d.code.as_deref())
            .collect();
        assert!(
            out.has_errors() && codes.contains(&expected),
            "{label}: expected {expected}, got codes={codes:?}, diags={:?}",
            out.diagnostics
        );
    }
}

#[test]
fn exec_and_diag_m2c_iter2_f20_disambig_self_builtin_and_nested_receivers() {
    let eng = jit_packages!([
        "p/p.mink" => r#"
            package p

            type Default interface {
                fn Default() Self
            }

            impl Default for int {
                fn Default() Self { return 5 }
            }

            type Point struct {
                X int
            }

            impl Default for Point {
                fn Default() Self { return Point{X: 9} }
            }

            type Box[T] struct {
                Val T
            }

            impl[T Default] Default for Box[T] {
                fn Default() Self { return Box[T]{Val: T.Default()} }
            }
        "#,
        "main.mink" => r#"
            package main

            import "p"

            // M2C-FIX-5: static + instance interface methods of the same name on concrete type
            type HasStatic interface { fn Ping() int }
            type HasInst interface { fn Ping(self) int }

            type Node struct { X int }
            impl HasStatic for Node { fn Ping() int { return 3 } }
            impl HasInst for Node { fn Ping(self) int { return self.X } }

            fn ViaGeneric[T HasStatic + HasInst](x T) int {
                return T.Ping() + x.Ping()
            }

            // M2C-FIX-6: Self.Some / Self.None / Self.Ok / Self.Err inside Option/Result impls
            type MakeOpt interface {
                fn Full() Self
                fn Empty() Self
            }

            impl[T p.Default] MakeOpt for Option[T] {
                fn Full() Self { return Self.Some(T.Default()) }
                fn Empty() Self { return Self.None }
            }

            impl[T p.Default] MakeOpt for Result[T, string] {
                fn Full() Self { return Self.Ok(T.Default()) }
                fn Empty() Self { return Self.Err("none") }
            }

            // M2C-FIX-7: associated-type static receivers (`Box[Self.Item]`, `Wrap[T.Item]`, `Box[Holder.Item]`)
            type HasItem interface {
                type Item
                fn MakeDefaultBox() p.Box[Self.Item]
            }

            type Wrap[T] struct { Items []T }
            type EmptyMaker interface { fn Empty() Self }
            impl[T] EmptyMaker for Wrap[T] {
                fn Empty() Self { return Wrap[T]{Items: []T{}} }
            }

            type Holder struct {}
            impl HasItem for Holder {
                type Item = int
                fn MakeDefaultBox() p.Box[Self.Item] {
                    return p.Box[Self.Item].Default()
                }
            }

            fn MakeEmptyWrap[T HasItem]() int {
                w := Wrap[T.Item].Empty()
                return len(w.Items)
            }

            fn Run() int {
                // M2C-FIX-5
                n := Node{X: 10}
                s1 := Node.Ping() + n.Ping() + ViaGeneric(n) // 3 + 10 + 13 = 26

                // M2C-FIX-6
                opt_full := Option[int].Full()
                opt_empty := Option[int].Empty()
                res_full := Result[int, string].Full()
                res_empty := Result[int, string].Empty()
                s2 := 0
                match opt_full { Some(v) => { s2 += v } None => {} }        // +5
                match opt_empty { Some(_) => {} None => { s2 += 1 } }       // +1
                match res_full { Ok(v) => { s2 += v } Err(_) => {} }        // +5
                match res_empty { Ok(_) => {} Err(e) => { s2 += len(e) } }  // +4 => s2 = 15

                // M2C-FIX-7: nested package-qualified + assoc-type static receivers
                b1 := p.Box[p.Point].Default()             // 9
                b2 := p.Box[p.Box[p.Point]].Default()      // 9
                b3 := Holder.MakeDefaultBox()              // 5
                b4 := p.Box[Holder.Item].Default()         // 5
                w0 := MakeEmptyWrap[Holder]()              // 0
                s3 := b1.Val.X + b2.Val.Val.X + b3.Val + b4.Val + w0 // 28

                // 26 + 15 + 28 = 69
                return s1 + s2 + s3
            }
        "#
    ]);
    assert_eq!(eng.call_i64("Run"), 69);

    // M2C-FIX-5 negative control: calling static-only interface method via instance still emits E0234
    let static_only = mink_driver::check_source(
        "test.mink",
        r#"
            package main
            type HasStatic interface { fn Ping() int }
            type Node struct { X int }
            impl HasStatic for Node { fn Ping() int { return 3 } }
            fn Run() int {
                n := Node{X: 10}
                return n.Ping()
            }
        "#,
    );
    let codes: Vec<&str> = static_only
        .diagnostics
        .iter()
        .filter_map(|d| d.code.as_deref())
        .collect();
    assert!(
        static_only.has_errors() && codes.contains(&"E0234"),
        "expected E0234 for static-only interface method called on instance, got {codes:?}"
    );
}

#[test]
fn diag_m2c_iter2_polymorphic_recursion_emits_e0417() {
    for (label, src) in [
        (
            "generic_method_poly_rec",
            r#"
                package main
                type Box[T] struct { Val T }
                impl[T] Box[T] {
                    fn Poly[U](self, n int, u U) int {
                        if n <= 0 { return 1 }
                        return self.Poly[*U](n - 1, &u) + 1
                    }
                }
                fn Run() int {
                    b := Box[int]{Val: 1}
                    return b.Poly[int](3, 42)
                }
            "#,
        ),
        (
            "free_generic_fn_poly_rec",
            r#"
                package main
                fn Rec[T](n int, v T) int {
                    if n <= 0 { return 1 }
                    return Rec[*T](n - 1, &v) + 1
                }
                fn Run() int {
                    return Rec[int](3, 42)
                }
            "#,
        ),
        (
            "macro_jit_poly_rec",
            r#"
                package main
                fn Rec[T](n int, v T) int {
                    if n <= 0 { return 1 }
                    return Rec[*T](n - 1, &v) + 1
                }
                macro Eval() Ast {
                    return ast_parse_expr(int_to_string(Rec[int](2, 0)))
                }
                fn Run() int { return Eval!() }
            "#,
        ),
    ] {
        let started = std::time::Instant::now();
        let out = mink_driver::check_source("test.mink", src);
        let elapsed = started.elapsed();
        let codes: Vec<&str> = out
            .diagnostics
            .iter()
            .filter_map(|d| d.code.as_deref())
            .collect();
        assert!(
            out.has_errors()
                && codes.contains(&"E0417")
                && out.mir.is_none()
                && elapsed < std::time::Duration::from_secs(2),
            "{label}: expected fast E0417 without MIR/SIGABRT (elapsed={elapsed:?}), got codes={codes:?}, diags={:?}",
            out.diagnostics
        );
    }
}

#[test]
fn exec_m2c_iter2_direct_go_super_method_and_extended_gc_upcast() {
    let eng = jit!(
        r#"
            package main

            type Payload struct {
                Num int
            }

            type Base interface {
                fn Notify(*self, ch chan int)
                fn Checksum(*self) int
            }

            type Left interface {
                Base
                fn L(*self) int
            }

            type Right interface {
                Base
                fn R(*self) int
            }

            type Diamond interface {
                Left
                Right
                fn D(*self) int
            }

            // >512-byte extended-bitmap struct spanning heap pointers both below and above byte 512.
            type Huge struct {
                Head    *Payload
                HeadTag string
                Pad     [80]string
                Tail    *Payload
                TailTag string
            }

            impl Base for Huge {
                fn Notify(*self, ch chan int) {
                    ch <- self.Head.Num + self.Tail.Num
                }
                fn Checksum(*self) int {
                    return self.Head.Num + len(self.HeadTag) + len(self.Pad[0]) + len(self.Pad[79]) + self.Tail.Num + len(self.TailTag)
                }
            }

            impl Left for Huge {
                fn L(*self) int { return self.Head.Num }
            }

            impl Right for Huge {
                fn R(*self) int { return self.Tail.Num }
            }

            impl Diamond for Huge {
                fn D(*self) int { return self.Head.Num + self.Tail.Num }
            }

            type HeapHolder struct {
                B Base
            }

            fn MakeHugeDiamond(a int, b int) Diamond {
                p1 := Payload{Num: a}
                p2 := Payload{Num: b}
                h := Huge{
                    Head:    &p1,
                    HeadTag: "head",
                    Pad:     ["xy"; 80],
                    Tail:    &p2,
                    TailTag: "tail!",
                }
                var d Diamond = h
                return d
            }

            fn Run() int {
                // Direct `go d.Notify(done)` on an inherited superinterface method (GoTarget::Dynamic + upcast)
                d := MakeHugeDiamond(30, 70)
                done := make(chan int, 1)
                go d.Notify(done)
                go_res := 0
                match <-done { Some(v) => { go_res = v } None => {} } // 100

                // Heap-stored write-barrier upcast `hp.B = d`, original dropped, + GC churn
                holder := HeapHolder{B: MakeHugeDiamond(1, 2)}
                hp := &holder
                hp.B = d
                d = MakeHugeDiamond(0, 0)
                _ = d

                for i := 0; i < 64; i += 1 {
                    junk := []string{"alpha", "beta", "gamma", "delta"}
                    _ = junk
                    if i % 8 == 0 {
                        gc()
                    }
                }
                gc()

                // Checksum: 30 + 4 + 2 + 2 + 70 + 5 = 113
                // Total: 100 + 113 = 213
                return go_res + hp.B.Checksum()
            }
        "#
    );
    assert_eq!(eng.call_i64("Run"), 213);
}

#[test]
fn exec_and_diag_m2c_iter2_macro_splice_type_arg_and_demand_isolation() {
    // 1. `ast_splice` duplicating `x.Map[[2]int](f)` + macro inside method type arg `x.Map[[Len!()]int](f)`
    //    + generic interface method type-param demand scope (`drain_pending_demand_scopes`).
    let eng = jit!(
        r#"
            package main

            type I1 interface {
                type Out
                fn Make(self) Self.Out
            }

            type Good struct { V int }
            impl I1 for Good {
                type Out = int
                fn Make(self) int { return self.V }
            }

            type Mapper interface {
                fn MapWith[U I1](self, u U) U.Out
            }

            type Box[T] struct {
                Val T
            }

            impl[T] Box[T] {
                fn Map[U](self, f fn(T) U) U {
                    return f(self.Val)
                }
            }

            impl Mapper for Box[int] {
                fn MapWith[U I1](self, u U) U.Out {
                    return u.Make()
                }
            }

            macro Len() Ast {
                return ast_parse_expr("2")
            }

            macro DupSum(expr Ast) Ast {
                s1 := ast_splice(expr)
                s2 := ast_splice(expr)
                return ast_parse_expr("(" + s1 + ")[0] + (" + s1 + ")[1] + (" + s2 + ")[0] + (" + s2 + ")[1]")
            }

            macro EvalMapper() Ast {
                b := Box[int]{Val: 9}
                return ast_parse_expr(int_to_string(b.MapWith[Good](Good{V: 9})))
            }

            fn Run() int {
                b := Box[int]{Val: 10}
                // `ast_splice` duplicates `b.Map[[2]int](...)` twice: (10 + 11) * 2 = 42
                s1 := DupSum!(b.Map[[2]int](fn(x int) [2]int { return [2]int{x, x + 1} }))
                // Macro invocation inside method type argument `[Len!()]int`
                arr := b.Map[[Len!()]int](fn(x int) [2]int { return [2]int{x + 2, x + 3} })
                s2 := arr[0] + arr[1] // 12 + 13 = 25
                // Macro using generic interface method with bounded method type param
                s3 := EvalMapper!() // 9
                // 42 + 25 + 9 = 76
                return s1 + s2 + s3
            }
        "#
    );
    assert_eq!(eng.call_i64("Run"), 76);

    // 2. Demand-driven macro isolation: unreached runtime `impl Sub for Dead` missing superinterface
    //    `Base` must NOT poison macro compilation (`E0270`); macro expands cleanly and final sema
    //    emits only `E0416`.
    let out = mink_driver::check_source(
        "test.mink",
        r#"
            package main
            type Base interface { fn BaseFn(self) int }
            type Sub interface { Base; fn SubFn(self) int }
            type Dead struct {}
            impl Sub for Dead { fn SubFn(self) int { return 1 } }
            macro Answer() Ast { return ast_parse_expr("42") }
            fn Run() int { return Answer!() }
        "#,
    );
    let codes: Vec<&str> = out
        .diagnostics
        .iter()
        .filter_map(|d| d.code.as_deref())
        .collect();
    assert!(
        out.has_errors() && codes.contains(&"E0416") && !codes.contains(&"E0270"),
        "dead E0416 must stay deferred during macro JIT (no E0270), got codes={codes:?}, diags={:?}",
        out.diagnostics
    );
}

#[test]
fn diag_m2c_iter3_ty_depth_memo_no_poisoning() {
    // M2C-FIX-11: Unwinding `Bad[A130]()` from `remaining == 0` must NOT poison `ty_depth_memo`
    // for shallow sub-type `A3` (`***int`) used by `Good[A3]()` in the same function.
    let src = r#"
        package main

        type A3   = ***int
        type A10  = *******A3
        type A20  = **********A10
        type A30  = **********A20
        type A40  = **********A30
        type A50  = **********A40
        type A60  = **********A50
        type A70  = **********A60
        type A80  = **********A70
        type A90  = **********A80
        type A100 = **********A90
        type A110 = **********A100
        type A120 = **********A110
        type A130 = **********A120

        fn Bad[T]() int { return 1 }
        fn Good[T]() int { return 2 }

        fn Run() int {
            return Bad[A130]() + Good[A3]()
        }
    "#;
    let out = mink_driver::check_source("test.mink", src);
    let e0417: Vec<_> = out
        .diagnostics
        .iter()
        .filter(|d| d.code.as_deref() == Some("E0417"))
        .collect();
    assert!(out.has_errors() && out.mir.is_none());
    assert_eq!(
        e0417.len(),
        1,
        "expected exact 1 E0417 (only for Bad, never poisoned Good), got: {:?}",
        out.diagnostics
    );
    assert!(
        e0417[0].message.contains("Bad") && !e0417[0].message.contains("Good"),
        "expected E0417 for `Bad` only, got: {}",
        e0417[0].message
    );

    // Binary DAG `Result[D128, D128]` must short-circuit in O(|DAG| + MAX_MONO_TYPE_DEPTH).
    let mut dag_src = String::from("package main\ntype D0 = int\n");
    for i in 1..=129 {
        dag_src.push_str(&format!("type D{i} = Result[D{}, D{}]\n", i - 1, i - 1));
    }
    dag_src.push_str("fn Take[T]() int { return 1 }\nfn Run() int { return Take[D129]() }\n");
    let start = std::time::Instant::now();
    let dag_out = mink_driver::check_source("dag.mink", &dag_src);
    let elapsed = start.elapsed();
    assert!(
        elapsed < std::time::Duration::from_millis(500),
        "deep Result DAG took too long: {elapsed:?}"
    );
    assert!(
        dag_out.has_errors()
            && dag_out.mir.is_none()
            && dag_out
                .diagnostics
                .iter()
                .any(|d| d.code.as_deref() == Some("E0417")),
        "expected E0417 on Result^129 DAG, got: {:?}",
        dag_out.diagnostics
    );
}

#[test]
fn diag_and_exec_m2c_iter3_assoc_type_bounds_and_depth_cap() {
    // M2C-FIX-12a (Repro 1A): `MakeNone[BadProducer]()` via `Box[T.Out]` MUST emit E0256 and NEVER E0403.
    let repro_1a = r#"
        package main
        type HasItem interface { type Item; fn Get(self) Self.Item }
        type HasOut interface { type Out }
        type NoImpl struct {}
        type BadProducer struct {}
        impl HasOut for BadProducer { type Out = NoImpl }

        type Box[T HasItem] struct { Val T.Item }
        fn MakeNone[T HasOut]() Option[Box[T.Out]] { return None }
        fn Run() int {
            x := MakeNone[BadProducer]()
            match x { Some(_) => { return 1 } None => { return 0 } }
        }
    "#;
    let out_1a = mink_driver::check_source("repro_1a.mink", repro_1a);
    let codes_1a: Vec<&str> = out_1a
        .diagnostics
        .iter()
        .filter_map(|d| d.code.as_deref())
        .collect();
    assert!(
        out_1a.has_errors()
            && out_1a.mir.is_none()
            && codes_1a.contains(&"E0256")
            && !codes_1a.contains(&"E0403"),
        "Repro 1A must emit E0256 without bogus E0403, got codes={codes_1a:?}, diags={:?}",
        out_1a.diagnostics
    );

    // Valid control for Repro 1A: `MakeNone[GoodProducer]()` compiles and runs cleanly.
    let eng_good = jit!(
        r#"
            package main
            type HasItem interface { type Item; fn Get(self) Self.Item }
            type HasOut interface { type Out }
            type Good struct { V int }
            impl HasItem for Good {
                type Item = int
                fn Get(self) Self.Item { return self.V }
            }
            type GoodProducer struct {}
            impl HasOut for GoodProducer { type Out = Good }

            type Box[T HasItem] struct { Val T.Item }
            fn MakeNone[T HasOut]() Option[Box[T.Out]] { return None }
            fn Run() int {
                x := MakeNone[GoodProducer]()
                match x { Some(b) => { return b.Val } None => { return 42 } }
            }
        "#
    );
    assert_eq!(eng_good.call_i64("Run"), 42);

    // M2C-FIX-12a (Repro 1B + hidden body local + transitive generic call): every shape emits E0256.
    let prelude = r#"
        package main
        type Ord interface { fn Cmp(self, other Self) int }
        type HasOut interface { type Out }
        type SortedSet[T Ord] struct { Items []T }
        type NoOrd struct { V int }
        type BadProducer struct {}
        impl HasOut for BadProducer { type Out = NoOrd }
    "#;
    for (label, body) in [
        (
            "empty_sets_generic_fn",
            r#"
                fn EmptySets[T HasOut]() []SortedSet[T.Out] { return []SortedSet[T.Out]{} }
                fn Run() int { return len(EmptySets[BadProducer]()) }
            "#,
        ),
        (
            "holder_generic_struct",
            r#"
                type Holder[T HasOut] struct { S Option[SortedSet[T.Out]] }
                fn Run() int { h := Holder[BadProducer]{S: None}; _ = h; return 0 }
            "#,
        ),
        (
            "alias_generic_type",
            r#"
                type Alias[T HasOut] = SortedSet[T.Out]
                fn Run() int { var a Option[Alias[BadProducer]] = None; _ = a; return 0 }
            "#,
        ),
        (
            "hidden_body_var_transitive_call",
            r#"
                fn Hidden[T HasOut]() int {
                    var s Option[SortedSet[T.Out]] = None
                    _ = s
                    return 42
                }
                fn Relay[T HasOut]() int { return Hidden[T]() }
                fn Run() int { return Relay[BadProducer]() }
            "#,
        ),
    ] {
        let src = format!("{prelude}\n{body}");
        let out = mink_driver::check_source("repro_1b.mink", &src);
        let codes: Vec<&str> = out
            .diagnostics
            .iter()
            .filter_map(|d| d.code.as_deref())
            .collect();
        assert!(
            out.has_errors() && out.mir.is_none() && codes.contains(&"E0256"),
            "case `{label}` must emit E0256 with mir=None, got codes={codes:?}, diags={:?}",
            out.diagnostics
        );
    }

    // M2C-FIX-12b (Repro 1C): Deep `Wrap^33[NoOrd]` and `Wrap^130[NoOrd]` MUST NEVER silently pass!
    for depth in [33usize, 130usize] {
        let mut wrapped = String::from("NoOrd");
        for _ in 0..depth {
            wrapped = format!("Wrap[{wrapped}]");
        }
        let src = format!(
            r#"
                package main
                type Ord interface {{ fn Cmp(self, other Self) int }}
                type NoOrd struct {{ V int }}
                type Wrap[T] struct {{ P *T }}
                impl[T Ord] Ord for Wrap[T] {{ fn Cmp(self, other Self) int {{ return 0 }} }}
                type SortedSet[T Ord] struct {{ Items []T }}
                fn Run() int {{
                    var s Option[SortedSet[{wrapped}]] = None
                    match s {{ Some(_) => {{ return 1 }} None => {{ return 99 }} }}
                }}
            "#
        );
        let out = mink_driver::check_source("repro_1c.mink", &src);
        let codes: Vec<&str> = out
            .diagnostics
            .iter()
            .filter_map(|d| d.code.as_deref())
            .collect();
        assert!(
            out.has_errors() && out.mir.is_none() && codes.contains(&"E0256"),
            "Wrap^{depth}[NoOrd] must emit E0256 with mir=None, got codes={codes:?}, diags={:?}",
            out.diagnostics
        );
    }
}

#[test]
fn exec_m2c_iter3_omitted_receiver_static_inherent_filter() {
    // M2C-FIX-13: Omitted-receiver static inherent calls must filter to static_only
    // so mixed static + instance inherent impl blocks never emit false E0258.
    let eng_a = jit!(
        r#"
            package main
            type Box[T] struct { Val T }
            impl[T] Box[T] { fn Make(x T) Box[T] { return Box[T]{Val: x} } }
            impl Box[int] { fn Make(self) int { return self.Val + 1 } }
            fn Run() int {
                b := Box.Make(42)
                return b.Make()
            }
        "#
    );
    assert_eq!(eng_a.call_i64("Run"), 43);

    let eng_b = jit!(
        r#"
            package main
            type Box[T] struct { Val T }
            impl Box[int] { fn Mix(self) int { return self.Val } }
            impl Box[string] { fn Mix() int { return 99 } }
            fn Run() int {
                b := Box[int]{Val: 1}
                return b.Mix() + Box[string].Mix() + Box.Mix()
            }
        "#
    );
    assert_eq!(eng_b.call_i64("Run"), 199);

    let eng_c = jit!(
        r#"
            package main
            type Box[T] struct { Val T }
            impl Box[int] { fn Clone(self) Box[int] { return Box[int]{Val: self.Val + 1} } }
            impl[T] Box[T] { fn Clone(x T) Box[T] { return Box[T]{Val: x} } }
            fn Run() int {
                var b Box[int] = Box.Clone(42)
                return b.Clone().Val
            }
        "#
    );
    assert_eq!(eng_c.call_i64("Run"), 43);
}

#[test]
fn exec_and_diag_m2c_iter3_nested_bare_ident_and_ptr_static_receivers() {
    // M2C-FIX-14: Nested package-qualified / lowercase generic receivers with bare local/param
    // inner args and pointer-to-local/param receivers must compile & execute cleanly.
    let p_src = r#"
        package p
        type Default interface { fn Default() Self }
        type Box[T] struct { Val T }
        impl[T Default] Default for Box[T] {
            fn Default() Self { return Box[T]{Val: T.Default()} }
        }
        impl[T Default] Default for Option[T] {
            fn Default() Self { return Some(T.Default()) }
        }
    "#;
    let main_src = r#"
        package main
        import "p"

        type LocalPt struct { X int }
        impl p.Default for LocalPt { fn Default() Self { return LocalPt{X: 11} } }

        type PtrDefault interface { fn MakeDefault() Self }
        impl PtrDefault for *LocalPt {
            fn MakeDefault() Self { pt := LocalPt{X: 17}; return &pt }
        }

        type Box[T] struct { Val T }
        impl[T p.Default] p.Default for Box[T] {
            fn Default() Self { return Box[T]{Val: T.Default()} }
        }
        impl[T PtrDefault] PtrDefault for Box[T] {
            fn MakeDefault() Self { return Box[T]{Val: T.MakeDefault()} }
        }

        type myBox[T] struct { Val T }
        impl[T p.Default] p.Default for myBox[T] {
            fn Default() Self { return myBox[T]{Val: T.Default()} }
        }

        type Wrap[T] struct { Items []T }
        type EmptyMaker interface { fn Empty() Self }
        impl[T] EmptyMaker for Wrap[T] {
            fn Empty() Self { return Wrap[T]{Items: []T{}} }
        }

        fn GenericNested[T p.Default]() p.Box[p.Box[T]] {
            return p.Box[p.Box[T]].Default()
        }
        fn GenericOptNested[T p.Default]() Option[p.Box[T]] {
            return Option[p.Box[T]].Default()
        }
        fn MakePtrWrap[T]() int {
            w := Wrap[*T].Empty()
            return len(w.Items) + 5
        }

        fn Run() int {
            a := p.Box[p.Box[LocalPt]].Default().Val.Val.X           // 11
            b := Box[p.Box[LocalPt]].Default().Val.Val.X             // 11
            c := 0
            match Option[p.Box[LocalPt]].Default() {
                Some(v) => { c = v.Val.X }                           // 11
                None => {}
            }
            d := Box[myBox[LocalPt]].Default().Val.Val.X             // 11
            e := myBox[myBox[LocalPt]].Default().Val.Val.X           // 11
            f := GenericNested[LocalPt]().Val.Val.X                  // 11
            g := 0
            match GenericOptNested[LocalPt]() {
                Some(v) => { g = v.Val.X }                           // 11
                None => {}
            }
            h := Box[*LocalPt].MakeDefault().Val.X                   // 17
            k := MakePtrWrap[LocalPt]()                              // 5
            // 7 * 11 + 17 + 5 = 99
            return a + b + c + d + e + f + g + h + k
        }
    "#;
    let jit_eng = mink_test_support::compile_jit_from_packages(&[
        ("main.mink", main_src),
        ("p/p.mink", p_src),
    ]);
    assert_eq!(jit_eng.call_i64("Run"), 99);

    // `m2a` Fix 6 preservation: top-level `Box[my_alias].New(1)` must STILL emit E0214!
    let fix6_src = r#"
        package main
        type my_alias = int
        type Box[T] struct { Val T }
        impl[T] Box[T] { fn New(v T) Box[T] { return Box[T]{Val: v} } }
        fn Run() int { return Box[my_alias].New(1).Val }
    "#;
    let fix6_out = mink_driver::check_source("fix6.mink", fix6_src);
    let fix6_codes: Vec<&str> = fix6_out
        .diagnostics
        .iter()
        .filter_map(|d| d.code.as_deref())
        .collect();
    assert!(
        fix6_out.has_errors() && fix6_out.mir.is_none() && fix6_codes.contains(&"E0214"),
        "top-level Box[my_alias].New(1) must preserve E0214, got codes={fix6_codes:?}"
    );
}

#[test]
fn diag_m2c_iter3_resolve_expr_as_type_arg_never_silent_error() {
    // M2C-FIX-15: Invalid nested GenericInst inside static receivers MUST ALWAYS emit a diagnostic
    // (`has_errors() == true`, `mir.is_none()`) and NEVER silently compile or leak TyId::ERROR.
    for (label, src) in [
        (
            "t_outer_inner_generic_inst",
            r#"
                package main
                type Default interface { fn Default() Self }
                type HasOuter interface { type Outer }
                type Box[T] struct { Val T }
                impl[T Default] Default for Box[T] {
                    fn Default() Self { return Box[T]{Val: T.Default()} }
                }
                type Inner struct {}
                impl HasOuter for Inner { type Outer = int }
                fn Bad[T HasOuter]() int {
                    Box[T.Outer.Inner[int]].Default()
                    return 99
                }
                fn Run() int { return Bad[Inner]() }
            "#,
        ),
        (
            "self_outer_inner_generic_inst",
            r#"
                package main
                type Default interface { fn Default() Self }
                type HasOuter interface { type Outer }
                type Box[T] struct { Val T }
                impl[T Default] Default for Box[T] {
                    fn Default() Self { return Box[T]{Val: T.Default()} }
                }
                type S struct {}
                impl HasOuter for S { type Outer = int }
                impl S {
                    fn Bad(self) int {
                        Box[Self.Outer.Inner[int]].Default()
                        return 99
                    }
                }
                fn Run() int { s := S{}; return s.Bad() }
            "#,
        ),
    ] {
        let out = mink_driver::check_source("silent_err.mink", src);
        let codes: Vec<&str> = out
            .diagnostics
            .iter()
            .filter_map(|d| d.code.as_deref())
            .collect();
        assert!(
            out.has_errors() && out.mir.is_none() && codes.contains(&"E0202"),
            "case `{label}` must emit E0202 and mir=None, got codes={codes:?}, diags={:?}",
            out.diagnostics
        );
    }

    let p_src = r#"
        package p
        type HasItem interface { type Item }
        type Point struct { X int }
        type Holder struct {}
        impl HasItem for Holder { type Item = Point }
    "#;
    for (label, main_src) in [
        (
            "cross_pkg_holder_item_generic_inst_stmt",
            r#"
                package main
                import "p"
                type Default interface { fn Default() Self }
                type Box[T] struct { Val T }
                impl[T Default] Default for Box[T] {
                    fn Default() Self { return Box[T]{Val: T.Default()} }
                }
                fn Run() int {
                    Box[p.Holder.Item[int]].Default()
                    return 42
                }
            "#,
        ),
        (
            "cross_pkg_holder_item_generic_inst_binding",
            r#"
                package main
                import "p"
                type Default interface { fn Default() Self }
                type Box[T] struct { Val T }
                impl[T Default] Default for Box[T] {
                    fn Default() Self { return Box[T]{Val: T.Default()} }
                }
                fn Run() int {
                    x := Box[p.Holder.Item[int]].Default()
                    _ = x
                    return 42
                }
            "#,
        ),
        (
            "cross_pkg_option_holder_item_generic_inst",
            r#"
                package main
                import "p"
                type Default interface { fn Default() Self }
                impl[T Default] Default for Option[T] {
                    fn Default() Self { return Some(T.Default()) }
                }
                fn Run() int {
                    x := Option[p.Holder.Item[int]].Default()
                    _ = x
                    return 42
                }
            "#,
        ),
    ] {
        let out = mink_driver::check_packages(&[("main.mink", main_src), ("p/p.mink", p_src)]);
        let codes: Vec<&str> = out
            .diagnostics
            .iter()
            .filter_map(|d| d.code.as_deref())
            .collect();
        let rendered: String = out
            .diagnostics
            .iter()
            .map(|d| d.message.as_str())
            .collect::<Vec<_>>()
            .join("\n");
        assert!(
            out.has_errors()
                && out.mir.is_none()
                && codes.contains(&"E0202")
                && !codes.contains(&"E0233")
                && !rendered.contains("<error>"),
            "case `{label}` must emit E0202 with zero E0233 / `<error>` leaks, got codes={codes:?}, diags={:?}",
            out.diagnostics
        );
    }
}

#[test]
fn diag_m2c_iter4_no_error_ty_leaks_on_builtin_and_alias_receivers() {
    // M2C-FIX-18: Option[...], Result[...], and alias static receivers must short-circuit to
    // TyId::ERROR when any type argument fails to resolve — ZERO cascading E0233 and ZERO `<error>`.
    let p_src = r#"
        package p
        type HasItem interface { type Item }
        type Point struct { X int }
        type Holder struct {}
        impl HasItem for Holder { type Item = Point }
    "#;
    for (label, main_src) in [
        (
            "option_non_blanket_impl",
            r#"
                package main
                import "p"
                type Default interface { fn Default() Self }
                impl Default for Option[int] { fn Default() Self { return Some(0) } }
                fn Run() int {
                    Option[p.Holder.Item[int]].Default()
                    return 42
                }
            "#,
        ),
        (
            "result_err_arg_bad_with_blanket_impl",
            r#"
                package main
                import "p"
                type Default interface { fn Default() Self }
                impl[T Default] Default for Result[T, string] {
                    fn Default() Self { return Ok(T.Default()) }
                }
                fn Run() int {
                    Result[int, p.NoSuchType].Default()
                    return 42
                }
            "#,
        ),
        (
            "result_ok_arg_bad_unqualified",
            r#"
                package main
                type Default interface { fn Default() Self }
                fn Run() int {
                    Result[NoSuchType, int].Default()
                    return 42
                }
            "#,
        ),
        (
            "option_blanket_binding_downstream_method",
            r#"
                package main
                import "p"
                type Default interface { fn Default() Self }
                impl[T Default] Default for Option[T] {
                    fn Default() Self { return Some(T.Default()) }
                }
                fn Run() int {
                    x := Option[p.Holder.Item[int]].Default()
                    return x.Foo()
                }
            "#,
        ),
        (
            "option_none_downstream_method",
            r#"
                package main
                import "p"
                fn Run() int {
                    x := Option[p.Holder.Item[int]].None
                    _ = x.Foo()
                    return 42
                }
            "#,
        ),
        (
            "option_some_downstream_method",
            r#"
                package main
                import "p"
                fn Run() int {
                    x := Option[p.Holder.Item[int]].Some(1)
                    _ = x.Foo()
                    return 42
                }
            "#,
        ),
        (
            "opt_alias_default_and_none",
            r#"
                package main
                import "p"
                type Default interface { fn Default() Self }
                type OptAlias[T] = Option[T]
                fn Run() int {
                    OptAlias[p.Holder.Item[int]].Default()
                    y := OptAlias[p.Holder.Item[int]].None
                    _ = y.Foo()
                    return 42
                }
            "#,
        ),
        (
            "res_alias_default",
            r#"
                package main
                import "p"
                type Default interface { fn Default() Self }
                type ResAlias[T, E] = Result[T, E]
                fn Run() int {
                    ResAlias[int, p.NoSuchType].Default()
                    return 42
                }
            "#,
        ),
    ] {
        let out = mink_driver::check_packages(&[("main.mink", main_src), ("p/p.mink", p_src)]);
        let codes: Vec<&str> = out
            .diagnostics
            .iter()
            .filter_map(|d| d.code.as_deref())
            .collect();
        let rendered: String = out
            .diagnostics
            .iter()
            .map(|d| d.message.as_str())
            .collect::<Vec<_>>()
            .join("\n");
        assert!(
            out.has_errors()
                && out.mir.is_none()
                && codes.contains(&"E0202")
                && !codes.contains(&"E0233")
                && !rendered.contains("<error>"),
            "case `{label}` must emit E0202 with zero cascading E0233 or `<error>`, got codes={codes:?}, diags={:?}",
            out.diagnostics
        );
    }
}

#[test]
fn diag_and_perf_m2c_iter4_iterative_worklist_inst_cap_and_generic_impl_assocs() {
    // M2C-FIX-17a: Distinct instantiations of the same nominal owner (Flip, Node struct/slice/
    // enum/newtype, mutual A <-> B, Chain[Step1] with Box[T.Out], and macro demand-driven mode)
    // must ALL emit E0256 with ZERO bogus E0403.
    let prelude = r#"
        package main
        type Ord interface { fn Cmp(self, other Self) int }
        type HasOut interface { type Out }
        type SortedSet[T Ord] struct { Items []T }
        type GoodOrd struct { V int }
        impl Ord for GoodOrd { fn Cmp(self, other Self) int { return self.V - other.V } }
        type NoOrd struct { V int }
        type GoodProducer struct {}
        impl HasOut for GoodProducer { type Out = GoodOrd }
        type BadProducer struct {}
        impl HasOut for BadProducer { type Out = NoOrd }
    "#;
    for (label, body) in [
        (
            "flip_swapped_params",
            r#"
                type Flip[A HasOut, B HasOut] struct {
                    Other *Flip[B, A]
                    Set   Option[SortedSet[A.Out]]
                }
                fn Run() int {
                    var x Option[Flip[GoodProducer, BadProducer]] = None
                    _ = x
                    return 42
                }
            "#,
        ),
        (
            "node_ptr_struct",
            r#"
                type Node[A HasOut, B HasOut] struct {
                    Val  Option[SortedSet[A.Out]]
                    Next Option[*Node[B, B]]
                }
                fn Run() int {
                    var n Option[Node[GoodProducer, BadProducer]] = None
                    _ = n
                    return 42
                }
            "#,
        ),
        (
            "node_slice_struct",
            r#"
                type Node[A HasOut, B HasOut] struct {
                    Val      Option[SortedSet[A.Out]]
                    Children []Node[B, B]
                }
                fn Run() int {
                    xs := []Node[GoodProducer, BadProducer]{}
                    return len(xs)
                }
            "#,
        ),
        (
            "node_enum",
            r#"
                type ENode[A HasOut, B HasOut] enum {
                    Leaf(Option[SortedSet[A.Out]])
                    Link(*ENode[B, B])
                }
                fn Run() int {
                    var e Option[ENode[GoodProducer, BadProducer]] = None
                    _ = e
                    return 42
                }
            "#,
        ),
        (
            "node_newtype",
            r#"
                type NtNode[A HasOut, B HasOut] (Option[SortedSet[A.Out]], Option[*NtNode[B, B]])
                fn Run() int {
                    var n Option[NtNode[GoodProducer, BadProducer]] = None
                    _ = n
                    return 42
                }
            "#,
        ),
        (
            "mutual_cycle_a_b",
            r#"
                type A[X HasOut, Y HasOut] struct {
                    Val  Option[SortedSet[X.Out]]
                    Next Option[*B[X, Y]]
                }
                type B[X HasOut, Y HasOut] struct {
                    Back Option[*A[Y, Y]]
                }
                fn Run() int {
                    var a Option[A[GoodProducer, BadProducer]] = None
                    _ = a
                    return 42
                }
            "#,
        ),
        (
            "macro_demand_driven_node",
            r#"
                type Node[A HasOut, B HasOut] struct {
                    Val  Option[SortedSet[A.Out]]
                    Next Option[*Node[B, B]]
                }
                macro BadMac() Ast {
                    var n Option[Node[GoodProducer, BadProducer]] = None
                    _ = n
                    return ast_int(1)
                }
                fn Run() int { return BadMac!() }
            "#,
        ),
    ] {
        let src = format!("{prelude}\n{body}");
        let out = mink_driver::check_source("iter4_17a.mink", &src);
        let codes: Vec<&str> = out
            .diagnostics
            .iter()
            .filter_map(|d| d.code.as_deref())
            .collect();
        assert!(
            out.has_errors()
                && out.mir.is_none()
                && codes.contains(&"E0256")
                && !codes.contains(&"E0403"),
            "17a case `{label}` must emit E0256 with zero E0403, got codes={codes:?}, diags={:?}",
            out.diagnostics
        );
    }

    // M2C-FIX-17a single-param Chain[Step1] -> *Chain[Mid] -> Option[Box[NoImpl]]: E0256, zero E0403.
    let chain_src = r#"
        package main
        type HasItem interface { type Item; fn Get(self) Self.Item }
        type HasOut interface { type Out }
        type NoImpl struct {}
        type Mid struct {}
        impl HasItem for Mid { type Item = int; fn Get(self) Self.Item { return 0 } }
        impl HasOut for Mid { type Out = NoImpl }
        type Step1 struct {}
        impl HasOut for Step1 { type Out = Mid }
        type Box[T HasItem] struct { Val T.Item }
        type Chain[T HasOut] struct {
            Val  Option[Box[T.Out]]
            Next []Chain[T.Out]
        }
        fn Run() int {
            var c Option[Chain[Step1]] = None
            match c { Some(_) => { return 1 } None => { return 42 } }
        }
    "#;
    let chain_out = mink_driver::check_source("chain.mink", chain_src);
    let chain_codes: Vec<&str> = chain_out
        .diagnostics
        .iter()
        .filter_map(|d| d.code.as_deref())
        .collect();
    assert!(
        chain_out.has_errors()
            && chain_out.mir.is_none()
            && chain_codes.contains(&"E0256")
            && !chain_codes.contains(&"E0403"),
        "Chain[Step1] must emit E0256 without bogus E0403, got codes={chain_codes:?}"
    );

    // M2C-FIX-17b: 129th instantiation (`Hidden[G0..G127]() + Hidden[BadProducer]()`) MUST be
    // validated (MAX_INSTS_PER_FUNC = 2048) for SortedSet[T.Out], Box[T.Out], and Holder[T].
    for (label, hidden_body, extra_defs) in [
        (
            "inst129_sorted_set",
            "var s Option[SortedSet[T.Out]] = None\n_ = s\nreturn 1",
            "",
        ),
        (
            "inst129_holder_struct",
            "var h Option[Holder[T]] = None\n_ = h\nreturn 1",
            "type Holder[T HasOut] struct { S Option[SortedSet[T.Out]] }\n",
        ),
    ] {
        let mut src =
            format!("{prelude}\n{extra_defs}fn Hidden[T HasOut]() int {{\n{hidden_body}\n}}\n");
        for i in 0..128 {
            src.push_str(&format!(
                "type G{i} struct {{}}\nimpl HasOut for G{i} {{ type Out = GoodOrd }}\n"
            ));
        }
        src.push_str("fn Run() int {\nacc := 0\n");
        for i in 0..128 {
            src.push_str(&format!("acc = acc + Hidden[G{i}]()\n"));
        }
        src.push_str("acc = acc + Hidden[BadProducer]()\nreturn acc\n}\n");
        let out = mink_driver::check_source("inst129.mink", &src);
        let codes: Vec<&str> = out
            .diagnostics
            .iter()
            .filter_map(|d| d.code.as_deref())
            .collect();
        assert!(
            out.has_errors()
                && out.mir.is_none()
                && codes.contains(&"E0256")
                && !codes.contains(&"E0403"),
            "17b case `{label}` must emit E0256 without E0403, got codes={codes:?}"
        );
    }
    let mut box129_src = String::from(
        r#"
        package main
        type HasItem interface { type Item; fn Get(self) Self.Item }
        type HasOut interface { type Out }
        type Good struct {}
        impl HasItem for Good { type Item = int; fn Get(self) Self.Item { return 0 } }
        type NoImpl struct {}
        type BadProducer struct {}
        impl HasOut for BadProducer { type Out = NoImpl }
        type Box[T HasItem] struct { Val T.Item }
        fn Hidden[T HasOut]() int {
            var b Option[Box[T.Out]] = None
            _ = b
            return 1
        }
        "#,
    );
    for i in 0..128 {
        box129_src.push_str(&format!(
            "type G{i} struct {{}}\nimpl HasOut for G{i} {{ type Out = Good }}\n"
        ));
    }
    box129_src.push_str("fn Run() int {\nacc := 0\n");
    for i in 0..128 {
        box129_src.push_str(&format!("acc = acc + Hidden[G{i}]()\n"));
    }
    box129_src.push_str("acc = acc + Hidden[BadProducer]()\nreturn acc\n}\n");
    let box129_out = mink_driver::check_source("box129.mink", &box129_src);
    let box129_codes: Vec<&str> = box129_out
        .diagnostics
        .iter()
        .filter_map(|d| d.code.as_deref())
        .collect();
    assert!(
        box129_out.has_errors()
            && box129_out.mir.is_none()
            && box129_codes.contains(&"E0256")
            && !box129_codes.contains(&"E0403"),
        "17b box129 must emit E0256 with ZERO bogus E0403, got codes={box129_codes:?}"
    );

    // M2C-FIX-17c: Generic `impl[T HasOut] HasBox for Wrap[T] { type Boxed = Option[SortedSet[T.Out]] }`
    // validated via direct call, chained generic Relay, superinterface, struct bound, and interface coercion.
    let gen_impl_prelude = format!(
        r#"
        {prelude}
        type HasBox interface {{ type Boxed; fn Ping(self) int }}
        type SubBox interface {{ HasBox }}
        type Wrap[T] struct {{ V T }}
        impl[T HasOut] HasBox for Wrap[T] {{
            type Boxed = Option[SortedSet[T.Out]]
            fn Ping(self) int {{ return 1 }}
        }}
        impl[T HasOut] SubBox for Wrap[T] {{}}
        "#
    );
    for (label, body) in [
        (
            "direct_use_generic_impl",
            r#"
                fn Use[X HasBox](x X) int { _ = x; return 42 }
                fn Run() int { return Use[Wrap[BadProducer]](Wrap[BadProducer]{V: BadProducer{}}) }
            "#,
        ),
        (
            "chained_relay_generic_impl",
            r#"
                fn Use[X HasBox](x X) int { _ = x; return 42 }
                fn Relay[T HasOut](x T) int { return Use[Wrap[T]](Wrap[T]{V: x}) }
                fn Run() int { return Relay[BadProducer](BadProducer{}) }
            "#,
        ),
        (
            "superinterface_assoc_generic_impl",
            r#"
                fn SubUse[X SubBox](x X) int { _ = x; return 42 }
                fn Run() int { return SubUse[Wrap[BadProducer]](Wrap[BadProducer]{V: BadProducer{}}) }
            "#,
        ),
        (
            "struct_bound_generic_impl",
            r#"
                type BoxHolder[X HasBox] struct { V X }
                fn Run() int {
                    var h Option[BoxHolder[Wrap[BadProducer]]] = None
                    _ = h
                    return 42
                }
            "#,
        ),
        (
            "interface_coercion_generic_impl",
            r#"
                fn Run() int {
                    var h HasBox = Wrap[BadProducer]{V: BadProducer{}}
                    return h.Ping()
                }
            "#,
        ),
    ] {
        let src = format!("{gen_impl_prelude}\n{body}");
        let out = mink_driver::check_source("iter4_17c.mink", &src);
        let codes: Vec<&str> = out
            .diagnostics
            .iter()
            .filter_map(|d| d.code.as_deref())
            .collect();
        assert!(
            out.has_errors()
                && out.mir.is_none()
                && codes.contains(&"E0256")
                && !codes.contains(&"E0255")
                && !codes.contains(&"E0403"),
            "17c case `{label}` must emit E0256 without E0255/E0403 and mir=None, got codes={codes:?}, diags={:?}",
            out.diagnostics
        );
    }

    // Valid control for 17c: `Use[Wrap[GoodProducer]]` compiles & executes cleanly in JIT.
    let valid_17c_src = format!(
        r#"
        {gen_impl_prelude}
        fn Use[X HasBox](x X) int {{ return x.Ping() + 41 }}
        fn Run() int {{ return Use[Wrap[GoodProducer]](Wrap[GoodProducer]{{V: GoodProducer{{}}}}) }}
        "#
    );
    let eng_17c = mink_test_support::compile_jit_from_source(&valid_17c_src);
    assert_eq!(eng_17c.call_i64("Run"), 42);

    // M2C-FIX-17a Complexity & Termination (< 500ms wall-clock each):
    // 1. Cyclic 26-level binary DAG `G0..G26` with back-edge `Back *G26[T]`
    let mut cyclic_dag_src = format!(
        "{prelude}\ntype G0[T HasOut] struct {{ S Option[SortedSet[T.Out]]; Back *G26[T] }}\n"
    );
    for i in 1..=26 {
        cyclic_dag_src.push_str(&format!(
            "type G{i}[T HasOut] struct {{ A *G{}[T]; B *G{}[T] }}\n",
            i - 1,
            i - 1
        ));
    }
    cyclic_dag_src
        .push_str("fn Run() int { var x Option[G26[GoodProducer]] = None; _ = x; return 1 }\n");
    let t0 = std::time::Instant::now();
    let cyclic_out = mink_driver::check_source("cyclic_dag.mink", &cyclic_dag_src);
    assert!(
        t0.elapsed() < std::time::Duration::from_millis(500),
        "cyclic G0..G26 DAG took too long: {:?}",
        t0.elapsed()
    );
    assert!(
        !cyclic_out.has_errors(),
        "valid cyclic G0..G26 DAG should have 0 errors, got: {:?}",
        cyclic_out.diagnostics
    );

    // 2. Self-recursive `Tree[T]` under 22-level binary DAG `N0..N22`
    let mut tree_dag_src = format!(
        "{prelude}\ntype Tree[T HasOut] struct {{ Left *Tree[T]; Right *Tree[T]; Set Option[SortedSet[T.Out]] }}\n\
         type N0[T HasOut] struct {{ A *Tree[T]; B *Tree[T] }}\n"
    );
    for i in 1..=22 {
        tree_dag_src.push_str(&format!(
            "type N{i}[T HasOut] struct {{ A *N{}[T]; B *N{}[T] }}\n",
            i - 1,
            i - 1
        ));
    }
    tree_dag_src
        .push_str("fn Run() int { var x Option[N22[GoodProducer]] = None; _ = x; return 1 }\n");
    let t1 = std::time::Instant::now();
    let tree_out = mink_driver::check_source("tree_dag.mink", &tree_dag_src);
    assert!(
        t1.elapsed() < std::time::Duration::from_millis(500),
        "Tree under N0..N22 DAG took too long: {:?}",
        t1.elapsed()
    );
    assert!(
        !tree_out.has_errors(),
        "valid Tree under N0..N22 should have 0 errors, got: {:?}",
        tree_out.diagnostics
    );

    // 3. Acyclic 28-level generic tuple DAG `*D28[T]` inside `Outer[T HasOut]`
    let mut tuple_dag_src = format!("{prelude}\ntype D0[T] = (T, T)\n");
    for i in 1..=28 {
        tuple_dag_src.push_str(&format!("type D{i}[T] = (D{}[T], D{}[T])\n", i - 1, i - 1));
    }
    tuple_dag_src.push_str(
        "type Outer[T HasOut] struct { S Option[SortedSet[T.Out]]; P *D28[T] }\n\
         fn Run() int { var x Option[Outer[GoodProducer]] = None; _ = x; return 1 }\n",
    );
    let t2 = std::time::Instant::now();
    let tuple_out = mink_driver::check_source("tuple_dag.mink", &tuple_dag_src);
    assert!(
        t2.elapsed() < std::time::Duration::from_millis(500),
        "*D28[T] tuple DAG took too long: {:?}",
        t2.elapsed()
    );
    assert!(
        !tuple_out.has_errors(),
        "valid *D28[T] inside Outer should have 0 errors, got: {:?}",
        tuple_out.diagnostics
    );

    // 4. Polymorphic-recursive struct `Poly[T HasOut]` terminates cleanly in < 500ms
    let poly_src = format!(
        r#"
        {prelude}
        type Wrap[T] struct {{ P *T }}
        impl[T] HasOut for Wrap[T] {{ type Out = GoodOrd }}
        type Poly[T HasOut] struct {{
            Next *Poly[Wrap[T]]
            Set  Option[SortedSet[T.Out]]
        }}
        fn Run() int {{
            var x Option[Poly[GoodProducer]] = None
            _ = x
            return 1
        }}
        "#
    );
    let t3 = std::time::Instant::now();
    let poly_out = mink_driver::check_source("poly_rec.mink", &poly_src);
    assert!(
        t3.elapsed() < std::time::Duration::from_millis(500),
        "polymorphic-recursive Poly[T HasOut] took too long: {:?}",
        t3.elapsed()
    );
    assert!(
        !poly_out.has_errors(),
        "valid Poly[GoodProducer] should have 0 errors, got: {:?}",
        poly_out.diagnostics
    );
}

#[test]
fn exec_and_diag_m2c_iter4_local_interface_nested_and_ptr_receivers() {
    // M2C-FIX-19: Local object-safe interfaces inside nested and pointer static receivers must
    // match foreign interfaces, shadowed local variables must remain value expressions, and
    // non-object-safe local interfaces must emit clean E0255 (not bogus E0214 + E0205).
    let p_src = r#"
        package p
        type Box[T] struct { Val T }
        impl[T] Box[T] { fn Zero() int { return 10 } }
        type Reader interface { fn Read(self) int }
        type NotObjSafe interface { fn Clone(self) Self }
    "#;
    let main_src = r#"
        package main
        import "p"
        type Reader interface { fn Read(self) int }
        type myBox[T] struct { Val T }
        type Box[T] struct { Val T }
        impl[T] Box[T] { fn Zero() int { return 42 } }

        fn ShadowedIndex() int {
            arr := [3]int{10, 20, 30}
            idx := 2
            Reader := &idx
            return arr[*Reader]
        }

        fn Run() int {
            a := Box[*p.Reader].Zero()           // 42
            b := Box[p.Box[p.Reader]].Zero()     // 42
            c := Box[*Reader].Zero()             // 42
            d := p.Box[p.Box[Reader]].Zero()     // 10
            e := Box[myBox[Reader]].Zero()       // 42
            f := ShadowedIndex()                 // 30
            // 42 + 42 + 42 + 10 + 42 + 30 = 208
            return a + b + c + d + e + f
        }
    "#;
    let eng = mink_test_support::compile_jit_from_packages(&[
        ("main.mink", main_src),
        ("p/p.mink", p_src),
    ]);
    assert_eq!(eng.call_i64("Run"), 208);

    // Non-object-safe local interface inside pointer receiver must emit E0255 (not E0214/E0205).
    let not_obj_safe_src = r#"
        package main
        type LocalNotObjSafe interface { fn Clone(self) Self }
        type Box[T] struct { Val T }
        impl[T] Box[T] { fn Zero() int { return 42 } }
        fn Run() int { return Box[*LocalNotObjSafe].Zero() }
    "#;
    let out = mink_driver::check_source("local_not_obj_safe.mink", not_obj_safe_src);
    let codes: Vec<&str> = out
        .diagnostics
        .iter()
        .filter_map(|d| d.code.as_deref())
        .collect();
    assert!(
        out.has_errors()
            && out.mir.is_none()
            && codes.contains(&"E0255")
            && !codes.contains(&"E0214")
            && !codes.contains(&"E0205"),
        "Box[*LocalNotObjSafe].Zero() must emit E0255 without E0214/E0205, got codes={codes:?}, diags={:?}",
        out.diagnostics
    );
}

#[test]
fn exec_and_diag_m2c_iter5_nominal_bounds_no_cache_poisoning() {
    let prelude = r#"
        package main
        type Ord interface { fn Cmp(self, other Self) int }
        type HasOut interface { type Out }
        type SortedSet[T Ord] struct { Items []T }
        type GoodOrd struct { V int }
        impl Ord for GoodOrd { fn Cmp(self, other Self) int { return self.V - other.V } }
        type NoOrd struct { V int }
        type GoodProducer struct {}
        impl HasOut for GoodProducer { type Out = GoodOrd }
        type BadProducer struct {}
        impl HasOut for BadProducer { type Out = NoOrd }
    "#;

    // 1A: 129-tuple `(Option[Holder[G0..G127]], Option[Holder[BadProducer]])` + separate `fn Other()`
    // must NOT poison `visited_tys` and must emit E0256 with ZERO E0403.
    {
        let mut src =
            format!("{prelude}\ntype Holder[T HasOut] struct {{ S Option[SortedSet[T.Out]] }}\n");
        for i in 0..128 {
            src.push_str(&format!(
                "type G{i} struct {{}}\nimpl HasOut for G{i} {{ type Out = GoodOrd }}\n"
            ));
        }
        src.push_str("fn Run() int {\nvar big Option[(");
        for i in 0..128 {
            src.push_str(&format!("Option[Holder[G{i}]], "));
        }
        src.push_str(
            "Option[Holder[BadProducer]])] = None\n_ = big\nreturn 42\n}\n\
             fn Other() int {\nvar b Option[Holder[BadProducer]] = None\n_ = b\nreturn 1\n}\n",
        );
        let out = mink_driver::check_source("iter5_1a_tuple129_sorted_set.mink", &src);
        let codes: Vec<&str> = out
            .diagnostics
            .iter()
            .filter_map(|d| d.code.as_deref())
            .collect();
        assert!(
            out.has_errors()
                && out.mir.is_none()
                && codes.contains(&"E0256")
                && !codes.contains(&"E0403"),
            "1A 129-tuple SortedSet must emit E0256 with zero E0403, got codes={codes:?}"
        );
    }

    // 1B: 129-tuple `Box[T.Out]` (`HasItem`) must emit E0256 with ZERO bogus E0403.
    {
        let mut src = String::from(
            r#"
            package main
            type HasItem interface { type Item; fn Get(self) Self.Item }
            type HasOut interface { type Out }
            type Good struct {}
            impl HasItem for Good { type Item = int; fn Get(self) Self.Item { return 0 } }
            type NoImpl struct {}
            type BadProducer struct {}
            impl HasOut for BadProducer { type Out = NoImpl }
            type Box[T HasItem] struct { Val T.Item }
            type Holder[T HasOut] struct { B Option[Box[T.Out]] }
            "#,
        );
        for i in 0..128 {
            src.push_str(&format!(
                "type G{i} struct {{}}\nimpl HasOut for G{i} {{ type Out = Good }}\n"
            ));
        }
        src.push_str("fn Run() int {\nvar big Option[(");
        for i in 0..128 {
            src.push_str(&format!("Option[Holder[G{i}]], "));
        }
        src.push_str(
            "Option[Holder[BadProducer]])] = None\n_ = big\nreturn 42\n}\n\
             fn Other() int {\nvar b Option[Holder[BadProducer]] = None\n_ = b\nreturn 1\n}\n",
        );
        let out = mink_driver::check_source("iter5_1b_tuple129_box.mink", &src);
        let codes: Vec<&str> = out
            .diagnostics
            .iter()
            .filter_map(|d| d.code.as_deref())
            .collect();
        assert!(
            out.has_errors()
                && out.mir.is_none()
                && codes.contains(&"E0256")
                && !codes.contains(&"E0403"),
            "1B 129-tuple Box[T.Out] must emit E0256 with ZERO bogus E0403, got codes={codes:?}"
        );
    }

    // 1D-1: 129-tuple inside generic `Make[T HasOut]` + separate `Other[T HasOut]`
    // (`visited_iface_assocs` non-poisoning).
    {
        let mut src = format!(
            "{prelude}\n\
             type HasBox interface {{ type Boxed }}\n\
             type Wrap[T] struct {{ V T }}\n\
             impl[T HasOut] HasBox for Wrap[T] {{ type Boxed = Option[SortedSet[T.Out]] }}\n\
             type BoxHolder[X HasBox] struct {{ V X }}\n"
        );
        for i in 0..128 {
            src.push_str(&format!(
                "type Tag{i}[T] struct {{ P *T }}\nimpl[T] HasOut for Tag{i}[T] {{ type Out = GoodOrd }}\n"
            ));
        }
        src.push_str("fn Make[T HasOut]() int {\nvar big Option[(");
        for i in 0..128 {
            src.push_str(&format!("Option[BoxHolder[Wrap[Tag{i}[T]]]], "));
        }
        src.push_str(
            "Option[BoxHolder[Wrap[T]]])] = None\n_ = big\nreturn 1\n}\n\
             fn Other[T HasOut]() int {\nvar b Option[BoxHolder[Wrap[T]]] = None\n_ = b\nreturn 42\n}\n\
             fn Run() int { return Make[BadProducer]() + Other[BadProducer]() }\n",
        );
        let out = mink_driver::check_source("iter5_1d_iface_assoc_129.mink", &src);
        let codes: Vec<&str> = out
            .diagnostics
            .iter()
            .filter_map(|d| d.code.as_deref())
            .collect();
        assert!(
            out.has_errors()
                && out.mir.is_none()
                && codes.contains(&"E0256")
                && !codes.contains(&"E0403"),
            "1D-1 generic 129-tuple iface assoc must emit E0256 with zero E0403, got codes={codes:?}"
        );
    }

    // 1C: 35 valid `Poly[G0..G34]` roots (exceeding global re-entry cap 4096) + `Poly[BadProducer]`
    // must ALWAYS allow depth-0 expansion on `Poly[BadProducer]` (both SortedSet and Box).
    {
        let mut src = format!(
            "{prelude}\n\
             type Wrap[T] struct {{ P *T }}\n\
             impl[T] HasOut for Wrap[T] {{ type Out = GoodOrd }}\n\
             type Poly[T HasOut] struct {{ Next *Poly[Wrap[T]]; Set Option[SortedSet[T.Out]] }}\n"
        );
        for i in 0..35 {
            src.push_str(&format!(
                "type G{i} struct {{}}\nimpl HasOut for G{i} {{ type Out = GoodOrd }}\n"
            ));
        }
        src.push_str("fn Run() int {\n");
        for i in 0..35 {
            src.push_str(&format!("var p{i} Option[Poly[G{i}]] = None\n_ = p{i}\n"));
        }
        src.push_str("var bad Option[Poly[BadProducer]] = None\n_ = bad\nreturn 42\n}\n");
        let t0 = std::time::Instant::now();
        let out = mink_driver::check_source("iter5_1c_poly35_sorted_set.mink", &src);
        assert!(
            t0.elapsed() < std::time::Duration::from_millis(500),
            "1C 35 Poly roots took too long: {:?}",
            t0.elapsed()
        );
        let codes: Vec<&str> = out
            .diagnostics
            .iter()
            .filter_map(|d| d.code.as_deref())
            .collect();
        assert!(
            out.has_errors()
                && out.mir.is_none()
                && codes.contains(&"E0256")
                && !codes.contains(&"E0403"),
            "1C 35 Poly + Poly[BadProducer] (SortedSet) must emit E0256 without E0403, got codes={codes:?}"
        );
    }
    {
        let mut src = String::from(
            r#"
            package main
            type HasItem interface { type Item; fn Get(self) Self.Item }
            type HasOut interface { type Out }
            type Good struct {}
            impl HasItem for Good { type Item = int; fn Get(self) Self.Item { return 0 } }
            type NoImpl struct {}
            type BadProducer struct {}
            impl HasOut for BadProducer { type Out = NoImpl }
            type Box[T HasItem] struct { Val T.Item }
            type Wrap[T] struct { P *T }
            impl[T] HasOut for Wrap[T] { type Out = Good }
            type Poly[T HasOut] struct { Next *Poly[Wrap[T]]; B Option[Box[T.Out]] }
            "#,
        );
        for i in 0..35 {
            src.push_str(&format!(
                "type G{i} struct {{}}\nimpl HasOut for G{i} {{ type Out = Good }}\n"
            ));
        }
        src.push_str("fn Run() int {\n");
        for i in 0..35 {
            src.push_str(&format!("var p{i} Option[Poly[G{i}]] = None\n_ = p{i}\n"));
        }
        src.push_str("var bad Option[Poly[BadProducer]] = None\n_ = bad\nreturn 42\n}\n");
        let t0 = std::time::Instant::now();
        let out = mink_driver::check_source("iter5_1c_poly35_box.mink", &src);
        assert!(
            t0.elapsed() < std::time::Duration::from_millis(500),
            "1C 35 Poly Box roots took too long: {:?}",
            t0.elapsed()
        );
        let codes: Vec<&str> = out
            .diagnostics
            .iter()
            .filter_map(|d| d.code.as_deref())
            .collect();
        assert!(
            out.has_errors()
                && out.mir.is_none()
                && codes.contains(&"E0256")
                && !codes.contains(&"E0403"),
            "1C 35 Poly + Poly[BadProducer] (Box) must emit E0256 with ZERO E0403, got codes={codes:?}"
        );
    }

    // 1D-2: 35 valid `BoxHolder[PolyWrap[G0..G34]]` + unrelated `BoxHolder[BadWrap[BadProducer]]`
    // (per-ImplId re-entry tracking & depth-0 allowance).
    {
        let mut src = format!(
            "{prelude}\n\
             type HasBox interface {{ type Boxed }}\n\
             type BoxHolder[X HasBox] struct {{ P *X }}\n\
             type PolyWrap[T] struct {{ P *T }}\n\
             impl[T] HasBox for PolyWrap[T] {{ type Boxed = Option[BoxHolder[PolyWrap[PolyWrap[T]]]] }}\n\
             type BadWrap[T] struct {{ V T }}\n\
             impl[T HasOut] HasBox for BadWrap[T] {{ type Boxed = Option[SortedSet[T.Out]] }}\n"
        );
        for i in 0..35 {
            src.push_str(&format!("type G{i} struct {{}}\n"));
        }
        src.push_str("fn Run() int {\n");
        for i in 0..35 {
            src.push_str(&format!(
                "var p{i} Option[BoxHolder[PolyWrap[G{i}]]] = None\n_ = p{i}\n"
            ));
        }
        src.push_str(
            "var bad Option[BoxHolder[BadWrap[BadProducer]]] = None\n_ = bad\nreturn 42\n}\n",
        );
        let t0 = std::time::Instant::now();
        let out = mink_driver::check_source("iter5_1d_polywrap_badwrap.mink", &src);
        assert!(
            t0.elapsed() < std::time::Duration::from_millis(500),
            "1D-2 PolyWrap + BadWrap took too long: {:?}",
            t0.elapsed()
        );
        let codes: Vec<&str> = out
            .diagnostics
            .iter()
            .filter_map(|d| d.code.as_deref())
            .collect();
        assert!(
            out.has_errors()
                && out.mir.is_none()
                && codes.contains(&"E0256")
                && !codes.contains(&"E0403"),
            "1D-2 PolyWrap + BadWrap must emit E0256 without E0403, got codes={codes:?}"
        );
    }

    // 1E: Finite 129-step non-poly-rec chain `Chain[S0 -> S1 -> ... -> S128 -> NoOrd]`.
    {
        let mut src = format!(
            "{prelude}\n\
             type Chain[T HasOut] struct {{ Val Option[SortedSet[T.Out]]; Next *Chain[T.Out] }}\n"
        );
        for i in 0..=128 {
            src.push_str(&format!(
                "type S{i} struct {{}}\nimpl Ord for S{i} {{ fn Cmp(self, other Self) int {{ return 0 }} }}\n"
            ));
        }
        for i in 0..128 {
            src.push_str(&format!(
                "impl HasOut for S{i} {{ type Out = S{} }}\n",
                i + 1
            ));
        }
        src.push_str(
            "impl HasOut for S128 { type Out = NoOrd }\n\
             fn Run() int { var c Option[Chain[S0]] = None; _ = c; return 42 }\n",
        );
        let t0 = std::time::Instant::now();
        let out = mink_driver::check_source("iter5_1e_chain129.mink", &src);
        assert!(
            t0.elapsed() < std::time::Duration::from_millis(500),
            "1E 129-step chain took too long: {:?}",
            t0.elapsed()
        );
        let codes: Vec<&str> = out
            .diagnostics
            .iter()
            .filter_map(|d| d.code.as_deref())
            .collect();
        assert!(
            out.has_errors()
                && out.mir.is_none()
                && codes.contains(&"E0256")
                && !codes.contains(&"E0403"),
            "1E 129-step Chain[S0..S128 -> NoOrd] must emit E0256 without E0403, got codes={codes:?}"
        );
    }

    // Branching polymorphic recursion `BPoly[T]`: fast termination (< 500ms) on valid control
    // AND depth-0 detection of `BPoly[BadProducer]` after 4 valid `BPoly[G0..G3]` roots.
    {
        let bpoly_defs = format!(
            "{prelude}\n\
             type W1[T] struct {{ P *T }}\n\
             type W2[T] struct {{ P *T }}\n\
             impl[T] HasOut for W1[T] {{ type Out = GoodOrd }}\n\
             impl[T] HasOut for W2[T] {{ type Out = GoodOrd }}\n\
             type BPoly[T HasOut] struct {{\n\
                 A   *BPoly[W1[T]]\n\
                 B   *BPoly[W2[T]]\n\
                 Set Option[SortedSet[T.Out]]\n\
             }}\n"
        );
        let valid_bpoly = format!(
            "{bpoly_defs}\nfn Run() int {{ var x Option[BPoly[GoodProducer]] = None; _ = x; return 1 }}\n"
        );
        let t0 = std::time::Instant::now();
        let valid_out = mink_driver::check_source("iter5_bpoly_valid.mink", &valid_bpoly);
        assert!(
            t0.elapsed() < std::time::Duration::from_millis(500),
            "valid BPoly took too long: {:?}",
            t0.elapsed()
        );
        assert!(
            !valid_out.has_errors(),
            "valid BPoly must have 0 errors, got: {:?}",
            valid_out.diagnostics
        );

        let mut bad_bpoly = bpoly_defs;
        for i in 0..4 {
            bad_bpoly.push_str(&format!(
                "type G{i} struct {{}}\nimpl HasOut for G{i} {{ type Out = GoodOrd }}\n"
            ));
        }
        bad_bpoly.push_str(
            "fn Run() int {\n\
             var b0 Option[BPoly[G0]] = None; _ = b0\n\
             var b1 Option[BPoly[G1]] = None; _ = b1\n\
             var b2 Option[BPoly[G2]] = None; _ = b2\n\
             var b3 Option[BPoly[G3]] = None; _ = b3\n\
             var bad Option[BPoly[BadProducer]] = None; _ = bad\n\
             return 42\n}\n",
        );
        let t1 = std::time::Instant::now();
        let bad_out = mink_driver::check_source("iter5_bpoly_bad.mink", &bad_bpoly);
        assert!(
            t1.elapsed() < std::time::Duration::from_millis(500),
            "bad BPoly took too long: {:?}",
            t1.elapsed()
        );
        let bad_codes: Vec<&str> = bad_out
            .diagnostics
            .iter()
            .filter_map(|d| d.code.as_deref())
            .collect();
        assert!(
            bad_out.has_errors()
                && bad_out.mir.is_none()
                && bad_codes.contains(&"E0256")
                && !bad_codes.contains(&"E0403"),
            "4 valid BPoly + BPoly[BadProducer] must emit E0256 without E0403, got codes={bad_codes:?}"
        );
    }
}

#[test]
fn exec_and_diag_m2c_iter5_conditional_impl_and_subiface_assoc_bounds() {
    let prelude = r#"
        package main
        type Ord interface { fn Cmp(self, other Self) int }
        type HasOut interface { type Out }
        type SortedSet[T Ord] struct { Items []T }
        type GoodOrd struct { V int }
        impl Ord for GoodOrd { fn Cmp(self, other Self) int { return self.V - other.V } }
        type NoOrd struct { V int }
        type GoodProducer struct {}
        impl HasOut for GoodProducer { type Out = GoodOrd }
        type BadProducer struct {}
        impl HasOut for BadProducer { type Out = NoOrd }

        type HasBox interface { type Boxed; fn Ping(self) int }
        type SubBox interface { HasBox; fn SubPing(self) int }
        type Wrap[T] struct { V T }
        impl[T HasOut] HasBox for Wrap[T] {
            type Boxed = Option[SortedSet[T.Out]]
            fn Ping(self) int { return 1 }
        }
        impl[T HasOut] SubBox for Wrap[T] {
            fn SubPing(self) int { return 2 }
        }
    "#;

    for (label, body) in [
        // 2A: Direct sub-interface method call `w.SubPing()`
        (
            "direct_subbox_method_call",
            r#"
                fn Run() int {
                    w := Wrap[BadProducer]{V: BadProducer{}}
                    return w.SubPing()
                }
            "#,
        ),
        // 2B-1: Conditional impl via generic function bound (no method call on marker)
        (
            "conditional_outer_fn_bound",
            r#"
                type Outer interface { fn Touch(self) int }
                type OuterWrap[X] struct { Inner X }
                impl[X HasBox] Outer for OuterWrap[X] { fn Touch(self) int { return 42 } }
                fn UseMarker[Z Outer](z Z) int { _ = z; return 42 }
                fn Run() int {
                    return UseMarker[OuterWrap[Wrap[BadProducer]]](
                        OuterWrap[Wrap[BadProducer]]{Inner: Wrap[BadProducer]{V: BadProducer{}}},
                    )
                }
            "#,
        ),
        // 2B-2: Conditional impl via generic struct bound
        (
            "conditional_outer_struct_bound",
            r#"
                type Outer interface { fn Touch(self) int }
                type OuterWrap[X] struct { Inner X }
                impl[X HasBox] Outer for OuterWrap[X] { fn Touch(self) int { return 42 } }
                type OuterHolder[Z Outer] struct { V Z }
                fn Run() int {
                    var h Option[OuterHolder[OuterWrap[Wrap[BadProducer]]]] = None
                    _ = h
                    return 42
                }
            "#,
        ),
        // 2B-3: Conditional impl via interface coercion
        (
            "conditional_outer_coercion",
            r#"
                type Outer interface { fn Touch(self) int }
                type OuterWrap[X] struct { Inner X }
                impl[X HasBox] Outer for OuterWrap[X] { fn Touch(self) int { return 42 } }
                fn Run() int {
                    var o Outer = OuterWrap[Wrap[BadProducer]]{Inner: Wrap[BadProducer]{V: BadProducer{}}}
                    return o.Touch()
                }
            "#,
        ),
        // 2B-4: Conditional impl where outer interface has an unrelated assoc type `type Dummy = int`
        (
            "conditional_outer_unrelated_assoc",
            r#"
                type Outer interface { type Dummy; fn Touch(self) int }
                type OuterWrap[X] struct { Inner X }
                impl[X HasBox] Outer for OuterWrap[X] {
                    type Dummy = int
                    fn Touch(self) int { return 42 }
                }
                fn TouchIt[Z Outer](z Z) int { return z.Touch() }
                fn Run() int {
                    return TouchIt[OuterWrap[Wrap[BadProducer]]](
                        OuterWrap[Wrap[BadProducer]]{Inner: Wrap[BadProducer]{V: BadProducer{}}},
                    )
                }
            "#,
        ),
        // 2B-6: Conditional impl over sub-interface `impl[X SubBox] Outer for OuterWrap[X]`
        (
            "conditional_over_subbox_fn_bound",
            r#"
                type Outer interface { fn Touch(self) int }
                type OuterWrap[X] struct { Inner X }
                impl[X SubBox] Outer for OuterWrap[X] { fn Touch(self) int { return 42 } }
                fn TouchIt[Z Outer](z Z) int { return z.Touch() }
                fn Run() int {
                    return TouchIt[OuterWrap[Wrap[BadProducer]]](
                        OuterWrap[Wrap[BadProducer]]{Inner: Wrap[BadProducer]{V: BadProducer{}}},
                    )
                }
            "#,
        ),
        (
            "conditional_over_subbox_coercion",
            r#"
                type Outer interface { fn Touch(self) int }
                type OuterWrap[X] struct { Inner X }
                impl[X SubBox] Outer for OuterWrap[X] { fn Touch(self) int { return 42 } }
                fn Run() int {
                    var o Outer = OuterWrap[Wrap[BadProducer]]{Inner: Wrap[BadProducer]{V: BadProducer{}}}
                    return o.Touch()
                }
            "#,
        ),
        // 2B-7: 2-level conditional impl direct method call `o2.Touch2()`
        (
            "two_level_conditional_direct_method",
            r#"
                type Outer interface { fn Touch(self) int }
                type OuterWrap[X] struct { Inner X }
                impl[X HasBox] Outer for OuterWrap[X] { fn Touch(self) int { return 1 } }
                type Outer2 interface { fn Touch2(self) int }
                type OuterWrap2[Y] struct { Inner Y }
                impl[Y Outer] Outer2 for OuterWrap2[Y] { fn Touch2(self) int { return 42 } }
                fn Run() int {
                    o2 := OuterWrap2[OuterWrap[Wrap[BadProducer]]]{
                        Inner: OuterWrap[Wrap[BadProducer]]{Inner: Wrap[BadProducer]{V: BadProducer{}}},
                    }
                    return o2.Touch2()
                }
            "#,
        ),
        // 2B-8: Mixed alternating sub-interface + conditional impl chain (`HasBox <- SubBox -> Mid <- SubMid -> Top`)
        (
            "alternating_subiface_and_conditional_chain",
            r#"
                type Mid interface { fn MidOp(self) int }
                type SubMid interface { Mid; fn SubMidOp(self) int }
                type MidWrap[X] struct { Inner X }
                impl[X SubBox] Mid for MidWrap[X] { fn MidOp(self) int { return 1 } }
                impl[X SubBox] SubMid for MidWrap[X] { fn SubMidOp(self) int { return 2 } }
                type Top interface { fn TopOp(self) int }
                type TopWrap[Y] struct { Inner Y }
                impl[Y SubMid] Top for TopWrap[Y] { fn TopOp(self) int { return 42 } }
                fn UseTop[Z Top](z Z) int { _ = z; return 42 }
                fn Run() int {
                    return UseTop[TopWrap[MidWrap[Wrap[BadProducer]]]](
                        TopWrap[MidWrap[Wrap[BadProducer]]]{
                            Inner: MidWrap[Wrap[BadProducer]]{Inner: Wrap[BadProducer]{V: BadProducer{}}},
                        },
                    )
                }
            "#,
        ),
        // 2B-9: Demand-driven macro mode calling conditional impl generic fn & direct SubBox method
        (
            "macro_demand_driven_conditional_and_subbox",
            r#"
                type Outer interface { fn Touch(self) int }
                type OuterWrap[X] struct { Inner X }
                impl[X SubBox] Outer for OuterWrap[X] { fn Touch(self) int { return 42 } }
                fn UseMarker[Z Outer](z Z) int { _ = z; return 42 }
                macro BadMac() Ast {
                    _ = UseMarker[OuterWrap[Wrap[BadProducer]]](
                        OuterWrap[Wrap[BadProducer]]{Inner: Wrap[BadProducer]{V: BadProducer{}}},
                    )
                    return ast_parse_expr("1")
                }
                fn Run() int { return BadMac!() }
            "#,
        ),
    ] {
        let src = format!("{prelude}\n{body}");
        let out = mink_driver::check_source("iter5_fix22.mink", &src);
        let codes: Vec<&str> = out
            .diagnostics
            .iter()
            .filter_map(|d| d.code.as_deref())
            .collect();
        assert!(
            out.has_errors()
                && out.mir.is_none()
                && codes.contains(&"E0256")
                && !codes.contains(&"E0205")
                && !codes.contains(&"E0255")
                && !codes.contains(&"E0403"),
            "FIX-22 case `{label}` must emit E0256 without E0205/E0255/E0403 and mir=None, got codes={codes:?}, diags={:?}",
            out.diagnostics
        );
    }

    // 2B-5: Conditional impl with `Box[T.Out]` (`HasItem`) inside `HasBox`: E0256, ZERO bogus E0403.
    let box_cond_src = r#"
        package main
        type HasItem interface { type Item; fn Get(self) Self.Item }
        type HasOut interface { type Out }
        type NoImpl struct {}
        type BadProducer struct {}
        impl HasOut for BadProducer { type Out = NoImpl }
        type Box[T HasItem] struct { Val T.Item }
        type HasBox interface { type Boxed; fn Ping(self) int }
        type Wrap[T] struct { V T }
        impl[T HasOut] HasBox for Wrap[T] {
            type Boxed = Option[Box[T.Out]]
            fn Ping(self) int { return 1 }
        }
        type Outer interface { fn Touch(self) int }
        type OuterWrap[X] struct { Inner X }
        impl[X HasBox] Outer for OuterWrap[X] { fn Touch(self) int { return 42 } }
        fn TouchIt[Z Outer](z Z) int { return z.Touch() }
        fn Run() int {
            return TouchIt[OuterWrap[Wrap[BadProducer]]](
                OuterWrap[Wrap[BadProducer]]{Inner: Wrap[BadProducer]{V: BadProducer{}}},
            )
        }
    "#;
    let box_cond_out = mink_driver::check_source("iter5_fix22_box.mink", box_cond_src);
    let box_cond_codes: Vec<&str> = box_cond_out
        .diagnostics
        .iter()
        .filter_map(|d| d.code.as_deref())
        .collect();
    assert!(
        box_cond_out.has_errors()
            && box_cond_out.mir.is_none()
            && box_cond_codes.contains(&"E0256")
            && !box_cond_codes.contains(&"E0403"),
        "FIX-22 Box[T.Out] conditional impl must emit E0256 with ZERO E0403, got codes={box_cond_codes:?}"
    );

    // Non-generic sub-interface impl over generic superinterface impl (`impl SubBox for Wrap[BadProducer]`).
    let nongen_sub_src = r#"
        package main
        type Ord interface { fn Cmp(self, other Self) int }
        type HasOut interface { type Out }
        type SortedSet[T Ord] struct { Items []T }
        type NoOrd struct { V int }
        type BadProducer struct {}
        impl HasOut for BadProducer { type Out = NoOrd }
        type HasBox interface { type Boxed; fn Ping(self) int }
        type SubBox interface { HasBox; fn SubPing(self) int }
        type Wrap[T] struct { V T }
        impl[T HasOut] HasBox for Wrap[T] {
            type Boxed = Option[SortedSet[T.Out]]
            fn Ping(self) int { return 1 }
        }
        impl SubBox for Wrap[BadProducer] {
            fn SubPing(self) int { return 2 }
        }
        fn Run() int {
            w := Wrap[BadProducer]{V: BadProducer{}}
            return w.SubPing()
        }
    "#;
    let nongen_sub_out = mink_driver::check_source("iter5_fix22_nongen_sub.mink", nongen_sub_src);
    let nongen_sub_codes: Vec<&str> = nongen_sub_out
        .diagnostics
        .iter()
        .filter_map(|d| d.code.as_deref())
        .collect();
    assert!(
        nongen_sub_out.has_errors()
            && nongen_sub_out.mir.is_none()
            && nongen_sub_codes.contains(&"E0256")
            && !nongen_sub_codes.contains(&"E0403"),
        "FIX-22 non-generic SubBox impl over generic HasBox impl must emit E0256, got codes={nongen_sub_codes:?}"
    );

    // Valid JIT control: `GoodProducer` through SubBox direct call, conditional Outer (fn/struct/coercion),
    // and 2-level Outer2 direct method call executes cleanly in JIT returning 42.
    let valid_src = format!(
        r#"
        {prelude}
        type Outer interface {{ fn Touch(self) int }}
        type OuterWrap[X] struct {{ Inner X }}
        impl[X SubBox] Outer for OuterWrap[X] {{ fn Touch(self) int {{ return 10 }} }}
        type OuterHolder[Z Outer] struct {{ V Z }}
        type Outer2 interface {{ fn Touch2(self) int }}
        type OuterWrap2[Y] struct {{ Inner Y }}
        impl[Y Outer] Outer2 for OuterWrap2[Y] {{ fn Touch2(self) int {{ return 20 }} }}
        fn TouchIt[Z Outer](z Z) int {{ return z.Touch() }}
        fn Run() int {{
            w := Wrap[GoodProducer]{{V: GoodProducer{{}}}}
            a := w.SubPing()                                                                   // 2
            ow := OuterWrap[Wrap[GoodProducer]]{{Inner: Wrap[GoodProducer]{{V: GoodProducer{{}}}}}}
            var h Option[OuterHolder[OuterWrap[Wrap[GoodProducer]]]] = None
            _ = h
            b := TouchIt[OuterWrap[Wrap[GoodProducer]]](ow)                                    // 10
            var o Outer = OuterWrap[Wrap[GoodProducer]]{{Inner: Wrap[GoodProducer]{{V: GoodProducer{{}}}}}}
            c := o.Touch()                                                                     // 10
            o2 := OuterWrap2[OuterWrap[Wrap[GoodProducer]]]{{
                Inner: OuterWrap[Wrap[GoodProducer]]{{Inner: Wrap[GoodProducer]{{V: GoodProducer{{}}}}}},
            }}
            d := o2.Touch2()                                                                   // 20
            return a + b + c + d
        }}
        "#
    );
    let eng = mink_test_support::compile_jit_from_source(&valid_src);
    assert_eq!(eng.call_i64("Run"), 42);
}

#[test]
fn diag_and_perf_m2c_iter6_active_ancestor_dfs_no_sibling_or_cross_root_starvation() {
    let assert_e0256_only = |label: &str, src: &str| {
        let out = mink_driver::check_source(&format!("iter6_fix23_{label}.mink"), src);
        let codes: Vec<&str> = out
            .diagnostics
            .iter()
            .filter_map(|d| d.code.as_deref())
            .collect();
        assert!(
            out.has_errors()
                && out.mir.is_none()
                && codes.contains(&"E0256")
                && !codes.contains(&"E0403"),
            "FIX-23 case `{label}` must emit E0256 with ZERO E0403 and mir=None, got codes={codes:?}, diags={:?}",
            out.diagnostics
        );
    };

    let ord_prelude = r#"
        package main
        type Ord interface { fn Cmp(self, other Self) int }
        type HasOut interface { type Out }
        type SortedSet[T Ord] struct { Items []T }
        type GoodOrd struct { V int }
        impl Ord for GoodOrd { fn Cmp(self, other Self) int { return self.V - other.V } }
        type NoOrd struct { V int }
        type GoodProducer struct {}
        impl HasOut for GoodProducer { type Out = GoodOrd }
        type BadProducer struct {}
        impl HasOut for BadProducer { type Out = NoOrd }
    "#;

    let box_prelude = r#"
        package main
        type HasItem interface { type Item; fn Get(self) Self.Item }
        type HasOut interface { type Out }
        type Box[T HasItem] struct { Val T.Item }
        type GoodItem struct { V int }
        impl HasItem for GoodItem {
            type Item = int
            fn Get(self) int { return self.V }
        }
        type NoImpl struct {}
        type GoodProducer struct {}
        impl HasOut for GoodProducer { type Out = GoodItem }
        type BadProducer struct {}
        impl HasOut for BadProducer { type Out = NoImpl }
    "#;

    // 1. Non-recursive deep-arg siblings (`P128 = *...*int` & `T128 = D^128[int]`), both SortedSet & Box,
    //    plus `PairHolder[Pair[Wrap[GoodProducer], Wrap[WrapBad[T128]]]]` (impl expansion).
    {
        let mut ptr_chain = String::from("type P1 = *int\n");
        for i in 2..=128 {
            ptr_chain.push_str(&format!("type P{i} = *P{}\n", i - 1));
        }
        let mut tup_chain = String::from("type D0[X] = X\n");
        for i in 1..=128 {
            tup_chain.push_str(&format!("type D{i}[X] = Option[D{}[X]]\n", i - 1));
        }
        for (tag, prelude, bad_ty, holder_field) in [
            (
                "sorted_set",
                ord_prelude,
                "NoOrd",
                "S Option[SortedSet[T.Out]]",
            ),
            ("box", box_prelude, "NoImpl", "B Option[Box[T.Out]]"),
        ] {
            let src_ptr = format!(
                r#"
                {prelude}
                {ptr_chain}
                type WrapBad[X] struct {{ P *X }}
                impl[X] HasOut for WrapBad[X] {{ type Out = {bad_ty} }}
                type Holder[T HasOut] struct {{ {holder_field} }}
                type Pair[T HasOut] struct {{ A Option[Holder[GoodProducer]]; B Option[Holder[T]] }}
                fn Run() int {{
                    var p Option[Pair[WrapBad[P128]]] = None
                    _ = p
                    return 42
                }}
                "#
            );
            assert_e0256_only(&format!("deep129_ptr_sibling_{tag}"), &src_ptr);

            let src_impl = format!(
                r#"
                {prelude}
                {tup_chain}
                type WrapBad[X] struct {{ P *X }}
                impl[X] HasOut for WrapBad[X] {{ type Out = {bad_ty} }}
                type HasBox interface {{ type Boxed }}
                type Wrap[T] struct {{ V T }}
                impl[T HasOut] HasBox for Wrap[T] {{ type Boxed = Option[{target}] }}
                type PairIface interface {{ fn Ping(self) int }}
                type Pair[A, B] struct {{ A A; B B }}
                impl[A HasBox, B HasBox] PairIface for Pair[A, B] {{ fn Ping(self) int {{ return 42 }} }}
                type PairHolder[Z PairIface] struct {{ P *Z }}
                fn Run() int {{
                    var h Option[PairHolder[Pair[Wrap[GoodProducer], Wrap[WrapBad[D128[int]]]]]] = None
                    _ = h
                    return 42
                }}
                "#,
                target = if tag == "box" {
                    "Box[T.Out]"
                } else {
                    "SortedSet[T.Out]"
                }
            );
            assert_e0256_only(&format!("deep129_impl_sibling_{tag}"), &src_impl);
        }
    }

    // 2. Zero-recursion wide struct (`Big[BadProducer]` with 2049 `*Holder[...]` fields)
    //    AND finite `Wrap11[BadProducer]` (`2048` leaves + `Opt20[Holder/BoxHolder]`).
    {
        let mut g_defs = String::new();
        let mut fields = String::new();
        for i in 0..2048 {
            g_defs.push_str(&format!(
                "type G{i} struct {{}}\nimpl HasOut for G{i} {{ type Out = GoodOrd }}\n"
            ));
            fields.push_str(&format!("F{i} *Holder[G{i}]\n"));
        }
        let big_src = format!(
            r#"
            {ord_prelude}
            type Holder[T HasOut] struct {{ S Option[SortedSet[T.Out]] }}
            {g_defs}
            type Big[T HasOut] struct {{
                {fields}
                FBad *Holder[T]
            }}
            fn Run() int {{
                var b Option[Big[BadProducer]] = None
                _ = b
                return 42
            }}
            "#
        );
        assert_e0256_only("zero_rec_big_2049_fields", &big_src);

        let opt20 = r#"
            type Opt5[X] = Option[Option[Option[Option[Option[X]]]]]
            type Opt20[X] = Opt5[Opt5[Opt5[Opt5[X]]]]
        "#;
        let tree_defs = r#"
            type P0[X] struct { V X }
            type P1[X] struct { V X }
            impl[X] HasOut for P0[X] { type Out = GOOD_TY }
            impl[X] HasOut for P1[X] { type Out = GOOD_TY }
            type L0[X] = LEAF_TY[X]
            type L1[X] = (L0[P0[X]], L0[P1[X]])
            type L2[X] = (L1[P0[X]], L1[P1[X]])
            type L3[X] = (L2[P0[X]], L2[P1[X]])
            type L4[X] = (L3[P0[X]], L3[P1[X]])
            type L5[X] = (L4[P0[X]], L4[P1[X]])
            type L6[X] = (L5[P0[X]], L5[P1[X]])
            type L7[X] = (L6[P0[X]], L6[P1[X]])
            type L8[X] = (L7[P0[X]], L7[P1[X]])
            type L9[X] = (L8[P0[X]], L8[P1[X]])
            type L10[X] = (L9[P0[X]], L9[P1[X]])
            type L11[X] = (L10[P0[X]], L10[P1[X]])
        "#;
        for (tag, prelude, good_ty, holder_field) in [
            (
                "sorted_set",
                ord_prelude,
                "GoodOrd",
                "S Option[SortedSet[T.Out]]",
            ),
            ("box", box_prelude, "GoodItem", "B Option[Box[T.Out]]"),
        ] {
            let td = tree_defs
                .replace("GOOD_TY", good_ty)
                .replace("LEAF_TY", "Holder");
            let wrap11_src = format!(
                r#"
                {prelude}
                type Holder[T HasOut] struct {{ {holder_field} }}
                {opt20}
                {td}
                type Wrap11[T HasOut] struct {{ Good *L11[GoodProducer]; Bad *Opt20[Holder[T]] }}
                fn Run() int {{
                    var w Option[Wrap11[BadProducer]] = None
                    _ = w
                    return 42
                }}
                "#
            );
            assert_e0256_only(&format!("finite_wrap11_holder_{tag}"), &wrap11_src);
        }
        let td_impl = tree_defs
            .replace("GOOD_TY", "GoodOrd")
            .replace("LEAF_TY", "BoxOf");
        let wrap11_impl_src = format!(
            r#"
            {ord_prelude}
            type HasBox interface {{ type Boxed }}
            type Wrap[T] struct {{ V T }}
            impl[T HasOut] HasBox for Wrap[T] {{ type Boxed = Option[SortedSet[T.Out]] }}
            type BoxHolder[X HasBox] struct {{ P *X }}
            type BoxOf[T] = BoxHolder[Wrap[T]]
            {opt20}
            {td_impl}
            type Wrap11[T HasOut] struct {{ Good *L11[GoodProducer]; Bad *Opt20[BoxHolder[Wrap[T]]] }}
            fn Run() int {{
                var w Option[Wrap11[BadProducer]] = None
                _ = w
                return 42
            }}
            "#
        );
        assert_e0256_only("finite_wrap11_impl_boxholder", &wrap11_impl_src);
    }

    // 3. Single-root sibling starvation (`BPair`, `Container` w/ `BPolyH`/`BPolyB`, AND right-branch BFS `BPoly`).
    {
        let opt30 = r#"
            type Opt5[X] = Option[Option[Option[Option[Option[X]]]]]
            type Opt30[X] = Opt5[Opt5[Opt5[Opt5[Opt5[Opt5[X]]]]]]
        "#;
        for (tag, prelude, good_ty, target) in [
            ("sorted_set", ord_prelude, "GoodOrd", "SortedSet[T.Out]"),
            ("box", box_prelude, "GoodItem", "Box[T.Out]"),
        ] {
            let bpair_src = format!(
                r#"
                {prelude}
                type W1[T] struct {{ P *T }}
                type W2[T] struct {{ P *T }}
                impl[T] HasOut for W1[T] {{ type Out = {good_ty} }}
                impl[T] HasOut for W2[T] {{ type Out = {good_ty} }}
                type BPoly[T HasOut] struct {{ A *BPoly[W1[T]]; B *BPoly[W2[T]]; S Option[{target}] }}
                {opt30}
                type BPair[T HasOut] struct {{ A Option[BPoly[GoodProducer]]; B *Opt30[BPoly[T]] }}
                fn Run() int {{
                    var p Option[BPair[BadProducer]] = None
                    _ = p
                    return 42
                }}
                "#
            );
            assert_e0256_only(&format!("single_root_bpair_{tag}"), &bpair_src);

            let container_src = format!(
                r#"
                {prelude}
                type W1[T] struct {{ P *T }}
                type W2[T] struct {{ P *T }}
                impl[T] HasOut for W1[T] {{ type Out = {good_ty} }}
                impl[T] HasOut for W2[T] {{ type Out = {good_ty} }}
                type Holder[T HasOut] struct {{ S Option[{target}] }}
                type BPolyH[T HasOut] struct {{ A *BPolyH[W1[T]]; B *BPolyH[W2[T]]; H Option[Holder[T]] }}
                {opt30}
                type Container[T HasOut] struct {{ P *BPolyH[GoodProducer]; D *Opt30[Holder[T]] }}
                fn Run() int {{
                    var c Option[Container[BadProducer]] = None
                    _ = c
                    return 42
                }}
                "#
            );
            assert_e0256_only(
                &format!("single_root_container_holder_{tag}"),
                &container_src,
            );
        }

        let container_impl_src = format!(
            r#"
            {ord_prelude}
            type W1[T] struct {{ P *T }}
            type W2[T] struct {{ P *T }}
            impl[T] HasOut for W1[T] {{ type Out = GoodOrd }}
            impl[T] HasOut for W2[T] {{ type Out = GoodOrd }}
            type HasBox interface {{ type Boxed }}
            type Wrap[T] struct {{ V T }}
            impl[T HasOut] HasBox for Wrap[T] {{ type Boxed = Option[SortedSet[T.Out]] }}
            type BoxHolder[X HasBox] struct {{ P *X }}
            type BPolyB[T HasOut] struct {{ A *BPolyB[W1[T]]; B *BPolyB[W2[T]]; H Option[BoxHolder[Wrap[T]]] }}
            {opt30}
            type Container[T HasOut] struct {{ P *BPolyB[GoodProducer]; D *Opt30[BoxHolder[Wrap[T]]] }}
            fn Run() int {{
                var c Option[Container[BadProducer]] = None
                _ = c
                return 42
            }}
            "#
        );
        assert_e0256_only("single_root_container_impl_boxholder", &container_impl_src);

        // Right-branch BFS ordering inside branching polymorphic recursion (`W2 -> NoOrd`).
        let bpoly_right_src = format!(
            r#"
            {ord_prelude}
            type W1[T] struct {{ P *T }}
            type W2[T] struct {{ P *T }}
            impl[T] HasOut for W1[T] {{ type Out = GoodOrd }}
            impl[T] HasOut for W2[T] {{ type Out = NoOrd }}
            type BPoly[T HasOut] struct {{ A *BPoly[W1[T]]; B *BPoly[W2[T]]; S Option[SortedSet[T.Out]] }}
            fn Run() int {{
                var p Option[BPoly[GoodProducer]] = None
                _ = p
                return 42
            }}
            "#
        );
        assert_e0256_only("bpoly_right_branch_bfs", &bpoly_right_src);
    }

    // 4. Cross-root independence after 35+ valid poly roots:
    //    `Pair[G35, BadProducer]`, `Wrapper[BadProducer]`, `UseOuter[Pair[Wrap[G0], Wrap[BadProducer]]]`,
    //    `PolyFlip`, finite 2-step `Chain[Step1]`, and finite 3-step `BoxHolder[Wrap[Step0]]`.
    {
        for (tag, prelude, good_ty, bad_ty, target) in [
            (
                "sorted_set",
                ord_prelude,
                "GoodOrd",
                "NoOrd",
                "SortedSet[T.Out]",
            ),
            ("box", box_prelude, "GoodItem", "NoImpl", "Box[T.Out]"),
        ] {
            let mut g_defs = String::new();
            let mut p_vars = String::new();
            for i in 0..36 {
                g_defs.push_str(&format!(
                    "type G{i} struct {{}}\nimpl HasOut for G{i} {{ type Out = {good_ty} }}\n"
                ));
            }
            for i in 0..35 {
                p_vars.push_str(&format!("var p{i} Option[Poly[G{i}]] = None\n_ = p{i}\n"));
            }

            // 4a. 35 linear Poly roots + `Pair[G35, BadProducer]`
            let pair_after_poly_src = format!(
                r#"
                {prelude}
                type Wrap[T] struct {{ P *T }}
                impl[T] HasOut for Wrap[T] {{ type Out = {good_ty} }}
                type Poly[T HasOut] struct {{ Next *Poly[Wrap[T]]; S Option[{target}] }}
                type Pair[A HasOut, B HasOut] struct {{ X Option[Poly[A]]; Y Option[Poly[B]] }}
                {g_defs}
                fn Run() int {{
                    {p_vars}
                    var pair Option[Pair[G35, BadProducer]] = None
                    _ = pair
                    return 42
                }}
                "#
            );
            assert_e0256_only(&format!("poly35_pair_{tag}"), &pair_after_poly_src);

            // 4b. 35 linear Poly roots + `Wrapper[BadProducer]` (acyclic Holder sibling)
            let wrapper_after_poly_src = format!(
                r#"
                {prelude}
                type Wrap[T] struct {{ P *T }}
                impl[T] HasOut for Wrap[T] {{ type Out = {good_ty} }}
                type Holder[T HasOut] struct {{ S Option[{target}] }}
                type Poly[T HasOut] struct {{ Next *Poly[Wrap[T]]; H Option[Holder[T]] }}
                type Wrapper[T HasOut] struct {{ Good Option[Holder[G35]]; Bad Option[Holder[T]] }}
                {g_defs}
                fn Run() int {{
                    {p_vars}
                    var w Option[Wrapper[BadProducer]] = None
                    _ = w
                    return 42
                }}
                "#
            );
            assert_e0256_only(&format!("poly35_wrapper_{tag}"), &wrapper_after_poly_src);

            // 4c. 4 branching BPoly roots + `UseOuter[Pair[Wrap[G0], Wrap[BadProducer]]]`
            let multi_bound_outer_src = format!(
                r#"
                {prelude}
                type W1[T] struct {{ P *T }}
                type W2[T] struct {{ P *T }}
                impl[T] HasOut for W1[T] {{ type Out = {good_ty} }}
                impl[T] HasOut for W2[T] {{ type Out = {good_ty} }}
                type HasBox interface {{ type Boxed; fn Ping(self) int }}
                type BoxHolder[X HasBox] struct {{ P *X }}
                type Wrap[T] struct {{ V T }}
                impl[T HasOut] HasBox for Wrap[T] {{
                    type Boxed = (Option[BoxHolder[Wrap[W1[T]]]], Option[BoxHolder[Wrap[W2[T]]]], Option[{target}])
                    fn Ping(self) int {{ return 1 }}
                }}
                type Outer interface {{ fn Touch(self) int }}
                type Pair[A, B] struct {{ A A; B B }}
                impl[A HasBox, B HasBox] Outer for Pair[A, B] {{ fn Touch(self) int {{ return 42 }} }}
                fn UseBox[X HasBox](x X) int {{ _ = x; return 1 }}
                fn UseOuter[Z Outer](z Z) int {{ _ = z; return 42 }}
                {g_defs}
                fn Run() int {{
                    _ = UseBox[Wrap[G0]](Wrap[G0]{{V: G0{{}}}})
                    _ = UseBox[Wrap[G1]](Wrap[G1]{{V: G1{{}}}})
                    _ = UseBox[Wrap[G2]](Wrap[G2]{{V: G2{{}}}})
                    _ = UseBox[Wrap[G3]](Wrap[G3]{{V: G3{{}}}})
                    return UseOuter[Pair[Wrap[G0], Wrap[BadProducer]]](Pair[Wrap[G0], Wrap[BadProducer]]{{
                        A: Wrap[G0]{{V: G0{{}}}},
                        B: Wrap[BadProducer]{{V: BadProducer{{}}}},
                    }})
                }}
                "#
            );
            assert_e0256_only(&format!("multi_bound_outer_{tag}"), &multi_bound_outer_src);

            // 4d. 35 PolyFlip roots + `PolyFlip[GoodProducer, BadProducer]` (bug at depth 1)
            let mut pf_vars = String::new();
            for i in 0..35 {
                pf_vars.push_str(&format!(
                    "var pf{i} Option[PolyFlip[G{i}, GoodProducer]] = None\n_ = pf{i}\n"
                ));
            }
            let polyflip_src = format!(
                r#"
                {prelude}
                type Wrap[T] struct {{ P *T }}
                impl[T] HasOut for Wrap[T] {{ type Out = {good_ty} }}
                type PolyFlip[A HasOut, B HasOut] struct {{ Next *PolyFlip[B, Wrap[A]]; S Option[{target_a}] }}
                {g_defs}
                fn Run() int {{
                    {pf_vars}
                    var bad Option[PolyFlip[GoodProducer, BadProducer]] = None
                    _ = bad
                    return 42
                }}
                "#,
                target_a = target.replace("T.Out", "A.Out")
            );
            assert_e0256_only(&format!("polyflip35_depth1_{tag}"), &polyflip_src);

            // 4e. 35 `Chain[Grow[G0..G34]]` + finite 2-step `Chain[Step1]`
            let mut cg_defs = String::new();
            let mut cg_vars = String::new();
            for i in 0..35 {
                cg_defs.push_str(&format!("type CG{i} struct {{}}\n"));
                cg_vars.push_str(&format!(
                    "var c{i} Option[Chain[Grow[CG{i}]]] = None\n_ = c{i}\n"
                ));
            }
            let grow_bound_impl = if tag == "box" {
                "impl[T] HasItem for Grow[T] { type Item = int; fn Get(self) int { return 0 } }\nimpl HasItem for Step2 { type Item = int; fn Get(self) int { return 0 } }"
            } else {
                "impl[T] Ord for Grow[T] { fn Cmp(self, other Self) int { return 0 } }\nimpl Ord for Step2 { fn Cmp(self, other Self) int { return 0 } }"
            };
            let chain_src = format!(
                r#"
                {prelude}
                type Grow[T] struct {{ P *T }}
                impl[T] HasOut for Grow[T] {{ type Out = Grow[Grow[T]] }}
                type Step2 struct {{}}
                impl HasOut for Step2 {{ type Out = {bad_ty} }}
                type Step1 struct {{}}
                impl HasOut for Step1 {{ type Out = Step2 }}
                {grow_bound_impl}
                type Chain[T HasOut] struct {{ Val Option[{target}]; Next *Chain[T.Out] }}
                {cg_defs}
                fn Run() int {{
                    {cg_vars}
                    var bad Option[Chain[Step1]] = None
                    _ = bad
                    return 42
                }}
                "#
            );
            assert_e0256_only(&format!("chain_grow35_step1_{tag}"), &chain_src);

            // 4f. 35 `BoxHolder[Wrap[Grow[G0..G34]]]` + finite 3-step `BoxHolder[Wrap[Step0]]`
            let mut bh_vars = String::new();
            for i in 0..35 {
                bh_vars.push_str(&format!(
                    "var b{i} Option[BoxHolder[Wrap[Grow[CG{i}]]]] = None\n_ = b{i}\n"
                ));
            }
            let step0_bound_impl = if tag == "box" {
                "impl HasItem for Step1 { type Item = int; fn Get(self) int { return 0 } }"
            } else {
                "impl Ord for Step1 { fn Cmp(self, other Self) int { return 0 } }"
            };
            let boxholder_3step_src = format!(
                r#"
                {prelude}
                type Grow[T] struct {{ P *T }}
                impl[T] HasOut for Grow[T] {{ type Out = Grow[Grow[T]] }}
                type Step2 struct {{}}
                impl HasOut for Step2 {{ type Out = {bad_ty} }}
                type Step1 struct {{}}
                impl HasOut for Step1 {{ type Out = Step2 }}
                type Step0 struct {{}}
                impl HasOut for Step0 {{ type Out = Step1 }}
                {grow_bound_impl}
                {step0_bound_impl}
                type HasBox interface {{ type Boxed }}
                type BoxHolder[X HasBox] struct {{ P *X }}
                type Wrap[T] struct {{ V T }}
                impl[T HasOut] HasBox for Wrap[T] {{
                    type Boxed = (Option[{target}], Option[BoxHolder[Wrap[T.Out]]])
                }}
                {cg_defs}
                fn Run() int {{
                    {bh_vars}
                    var bad Option[BoxHolder[Wrap[Step0]]] = None
                    _ = bad
                    return 42
                }}
                "#
            );
            assert_e0256_only(
                &format!("boxholder_grow35_step0_{tag}"),
                &boxholder_3step_src,
            );
        }
    }

    // 5. Performance controls:
    //    - 200 distinct wrappers around `BPoly[GoodProducer]`
    //    - Binary DAG `D0..D26 -> *Poly[GoodProducer]`
    //    - Cyclic binary DAG `G0..G26` w/ `Back *G26` + `*Poly[GoodProducer]`
    {
        let mut r_defs = String::new();
        let mut r_vars = String::new();
        for i in 0..200 {
            r_defs.push_str(&format!("type R{i}[T HasOut] struct {{ P *BPoly[T] }}\n"));
            r_vars.push_str(&format!(
                "var r{i} Option[R{i}[GoodProducer]] = None\n_ = r{i}\n"
            ));
        }
        let wrap200_src = format!(
            r#"
            {ord_prelude}
            type W1[T] struct {{ P *T }}
            type W2[T] struct {{ P *T }}
            impl[T] HasOut for W1[T] {{ type Out = GoodOrd }}
            impl[T] HasOut for W2[T] {{ type Out = GoodOrd }}
            type BPoly[T HasOut] struct {{ A *BPoly[W1[T]]; B *BPoly[W2[T]]; S Option[SortedSet[T.Out]] }}
            {r_defs}
            fn Run() int {{
                {r_vars}
                return 42
            }}
            "#
        );
        let t0 = std::time::Instant::now();
        let out = mink_driver::check_source("iter6_fix23_200_wrappers_bpoly.mink", &wrap200_src);
        let elapsed = t0.elapsed();
        assert!(
            !out.has_errors() && out.mir.is_some(),
            "200 distinct wrappers around BPoly must succeed cleanly, diags={:?}",
            out.diagnostics
        );
        assert!(
            elapsed.as_millis() < 2000,
            "200 distinct wrappers around BPoly must run in O(|V|+|E|), took {}ms",
            elapsed.as_millis()
        );
        let eng = mink_test_support::compile_jit_from_source(&wrap200_src);
        assert_eq!(eng.call_i64("Run"), 42);

        let mut dag_defs = String::from("type D0[T HasOut] struct { P *Poly[T] }\n");
        for i in 1..=26 {
            dag_defs.push_str(&format!(
                "type D{i}[T HasOut] struct {{ L *D{}[T]; R *D{}[T] }}\n",
                i - 1,
                i - 1
            ));
        }
        let dag_src = format!(
            r#"
            {ord_prelude}
            type Wrap[T] struct {{ P *T }}
            impl[T] HasOut for Wrap[T] {{ type Out = GoodOrd }}
            type Poly[T HasOut] struct {{ Next *Poly[Wrap[T]]; S Option[SortedSet[T.Out]] }}
            {dag_defs}
            fn Run() int {{
                var d Option[D26[GoodProducer]] = None
                _ = d
                return 42
            }}
            "#
        );
        let t1 = std::time::Instant::now();
        let out_dag = mink_driver::check_source("iter6_fix23_dag_d26_poly.mink", &dag_src);
        let elapsed_dag = t1.elapsed();
        assert!(
            !out_dag.has_errors() && out_dag.mir.is_some(),
            "D0..D26 binary DAG -> *Poly must succeed cleanly, diags={:?}",
            out_dag.diagnostics
        );
        assert!(
            elapsed_dag.as_millis() < 2000,
            "D0..D26 binary DAG -> *Poly must run in O(|V|+|E|), took {}ms",
            elapsed_dag.as_millis()
        );

        let mut cyc_defs = String::from("type G0[T HasOut] struct { Back *G26[T]; P *Poly[T] }\n");
        for i in 1..=26 {
            cyc_defs.push_str(&format!(
                "type G{i}[T HasOut] struct {{ L *G{}[T]; R *G{}[T] }}\n",
                i - 1,
                i - 1
            ));
        }
        let cyc_src = format!(
            r#"
            {ord_prelude}
            type Wrap[T] struct {{ P *T }}
            impl[T] HasOut for Wrap[T] {{ type Out = GoodOrd }}
            type Poly[T HasOut] struct {{ Next *Poly[Wrap[T]]; S Option[SortedSet[T.Out]] }}
            {cyc_defs}
            fn Run() int {{
                var g Option[G26[GoodProducer]] = None
                _ = g
                return 42
            }}
            "#
        );
        let t2 = std::time::Instant::now();
        let out_cyc = mink_driver::check_source("iter6_fix23_cyclic_dag_g26_poly.mink", &cyc_src);
        let elapsed_cyc = t2.elapsed();
        assert!(
            !out_cyc.has_errors() && out_cyc.mir.is_some(),
            "Cyclic G0..G26 DAG w/ Back *G26 + *Poly must succeed cleanly, diags={:?}",
            out_cyc.diagnostics
        );
        assert!(
            elapsed_cyc.as_millis() < 2000,
            "Cyclic G0..G26 DAG w/ Back *G26 + *Poly must run in O(|V|+|E|), took {}ms",
            elapsed_cyc.as_millis()
        );
    }
}

#[test]
fn exec_and_diag_m2c_iter6_assoc_projection_and_alias_bound_proofs() {
    let prelude = r#"
        package main
        type Ord interface { fn Cmp(self, other Self) int }
        type HasOut interface { type Out }
        type SortedSet[T Ord] struct { Items []T }
        type GoodOrd struct { V int }
        impl Ord for GoodOrd { fn Cmp(self, other Self) int { return self.V - other.V } }
        type NoOrd struct { V int }
        type GoodProducer struct {}
        impl HasOut for GoodProducer { type Out = GoodOrd }
        type BadProducer struct {}
        impl HasOut for BadProducer { type Out = NoOrd }
        type HasBox interface { type Boxed; type Dummy; fn Ping(self) int }
        type SubBox interface { HasBox; type SubDummy; fn SubPing(self) int }
        type Wrap[T] struct { V T }
        impl[T HasOut] HasBox for Wrap[T] {
            type Boxed = Option[SortedSet[T.Out]]
            type Dummy = int
            fn Ping(self) int { return 1 }
        }
        impl[T HasOut] SubBox for Wrap[T] {
            type SubDummy = int
            fn SubPing(self) int { return 2 }
        }
        type Outer interface { type Dummy; fn Touch(self) int }
        type OuterWrap[X] struct { Inner X }
        impl[X HasBox] Outer for OuterWrap[X] {
            type Dummy = int
            fn Touch(self) int { return 42 }
        }
    "#;

    let assert_e0256 = |label: &str, src: &str| {
        let out = mink_driver::check_source(&format!("iter6_fix24_{label}.mink"), src);
        let codes: Vec<&str> = out
            .diagnostics
            .iter()
            .filter_map(|d| d.code.as_deref())
            .collect();
        assert!(
            out.has_errors()
                && out.mir.is_none()
                && codes.contains(&"E0256")
                && !codes.contains(&"E0403")
                && !codes.contains(&"E0205"),
            "FIX-24 case `{label}` must emit E0256 without E0403/E0205 and mir=None, got codes={codes:?}, diags={:?}",
            out.diagnostics
        );
    };

    for (label, body) in [
        // 14: Concrete conditional .Dummy
        (
            "concrete_cond_dummy",
            r#"
                fn Run() int {
                    var x OuterWrap[Wrap[BadProducer]].Dummy = 42
                    return x
                }
            "#,
        ),
        // 15: Concrete sibling .Dummy
        (
            "concrete_sibling_dummy",
            r#"
                fn Run() int {
                    var x Wrap[BadProducer].Dummy = 42
                    return x
                }
            "#,
        ),
        // 16: Concrete sub-interface .SubDummy
        (
            "concrete_subiface_subdummy",
            r#"
                fn Run() int {
                    var x Wrap[BadProducer].SubDummy = 42
                    return x
                }
            "#,
        ),
        // 18a: Generic fn body projecting conditional .Dummy
        (
            "generic_fn_body_cond_dummy",
            r#"
                fn GetDummy[T HasOut]() OuterWrap[Wrap[T]].Dummy {
                    var x OuterWrap[Wrap[T]].Dummy = 42
                    return x
                }
                fn Run() int { return GetDummy[BadProducer]() }
            "#,
        ),
        // 18b: Generic fn signature-only projecting conditional .Dummy
        (
            "generic_fn_sig_only_cond_dummy",
            r#"
                fn PassDummy[T HasOut](x OuterWrap[Wrap[T]].Dummy) int { return x }
                fn Run() int { return PassDummy[BadProducer](42) }
            "#,
        ),
        // 18c: Concrete fn signature projecting conditional .Dummy
        (
            "concrete_fn_sig_cond_dummy",
            r#"
                fn PassDummy(x OuterWrap[Wrap[BadProducer]].Dummy) int { return x }
                fn Run() int { return PassDummy(42) }
            "#,
        ),
        // 18f: Generic impl assoc type projecting conditional .Dummy (method call)
        (
            "generic_impl_assoc_cond_dummy_call",
            r#"
                type Another interface { type Out2; fn Go(self) Self.Out2 }
                type AnotherWrap[T] struct { V T }
                impl[T HasOut] Another for AnotherWrap[T] {
                    type Out2 = OuterWrap[Wrap[T]].Dummy
                    fn Go(self) Self.Out2 { return 42 }
                }
                fn Run() int {
                    a := AnotherWrap[BadProducer]{V: BadProducer{}}
                    return a.Go()
                }
            "#,
        ),
        // 18f-2: 2-hop assoc projection (`AnotherWrap[BadProducer].Out2`)
        (
            "generic_impl_assoc_cond_dummy_2hop_proj",
            r#"
                type Another interface { type Out2; fn Go(self) Self.Out2 }
                type AnotherWrap[T] struct { V T }
                impl[T HasOut] Another for AnotherWrap[T] {
                    type Out2 = OuterWrap[Wrap[T]].Dummy
                    fn Go(self) Self.Out2 { return 42 }
                }
                fn Run() int {
                    var x AnotherWrap[BadProducer].Out2 = 42
                    return x
                }
            "#,
        ),
        // 31e: Generic method on unbounded struct projecting conditional .Dummy
        (
            "generic_method_on_unbounded_struct_cond_dummy",
            r#"
                type S struct {}
                impl S {
                    fn M[T HasOut](self, x OuterWrap[Wrap[T]].Dummy) int { return x }
                }
                fn Run() int {
                    s := S{}
                    return s.M[BadProducer](42)
                }
            "#,
        ),
        // 31f: Generic fn body projecting sibling .Dummy
        (
            "generic_fn_body_sibling_dummy",
            r#"
                fn GetDummy[T HasOut]() Wrap[T].Dummy {
                    var x Wrap[T].Dummy = 42
                    return x
                }
                fn Run() int { return GetDummy[BadProducer]() }
            "#,
        ),
        // Proactive: Generic type alias erasing Outer bound -> generic fn sig
        (
            "generic_alias_fn_sig",
            r#"
                type HolderAlias[U Outer] = int
                type Alias2[T HasOut] = HolderAlias[OuterWrap[Wrap[T]]]
                fn PassAlias[T HasOut](x Alias2[T]) int { return x }
                fn Run() int { return PassAlias[BadProducer](42) }
            "#,
        ),
        // Proactive: Generic type alias erasing Outer bound -> generic fn body
        (
            "generic_alias_fn_body",
            r#"
                type HolderAlias[U Outer] = int
                type Alias2[T HasOut] = HolderAlias[OuterWrap[Wrap[T]]]
                fn UseAlias[T HasOut]() int {
                    var x Alias2[T] = 42
                    return x
                }
                fn Run() int { return UseAlias[BadProducer]() }
            "#,
        ),
        // Proactive: Generic type alias erasing Outer bound -> generic struct field
        (
            "generic_alias_struct_field",
            r#"
                type HolderAlias[U Outer] = int
                type Alias2[T HasOut] = HolderAlias[OuterWrap[Wrap[T]]]
                type BadStruct[T HasOut] struct { X Alias2[T] }
                fn Run() int {
                    var s Option[BadStruct[BadProducer]] = None
                    _ = s
                    return 42
                }
            "#,
        ),
        // Proactive: Generic type alias erasing Outer bound -> generic enum variant
        (
            "generic_alias_enum_variant",
            r#"
                type HolderAlias[U Outer] = int
                type Alias2[T HasOut] = HolderAlias[OuterWrap[Wrap[T]]]
                type BadEnum[T HasOut] enum { A(Alias2[T]) }
                fn Run() int {
                    var e Option[BadEnum[BadProducer]] = None
                    _ = e
                    return 42
                }
            "#,
        ),
        // Proactive: Generic type alias erasing Outer bound -> generic newtype
        (
            "generic_alias_newtype",
            r#"
                type HolderAlias[U Outer] = int
                type Alias2[T HasOut] = HolderAlias[OuterWrap[Wrap[T]]]
                type BadNt[T HasOut] Alias2[T]
                fn Run() int {
                    var n Option[BadNt[BadProducer]] = None
                    _ = n
                    return 42
                }
            "#,
        ),
        // Proactive: Generic type alias erasing Outer bound -> generic impl assoc
        (
            "generic_alias_impl_assoc",
            r#"
                type HolderAlias[U Outer] = int
                type Alias2[T HasOut] = HolderAlias[OuterWrap[Wrap[T]]]
                type Another interface { type Out2; fn Go(self) Self.Out2 }
                type AnotherWrap[T] struct { V T }
                impl[T HasOut] Another for AnotherWrap[T] {
                    type Out2 = Alias2[T]
                    fn Go(self) Self.Out2 { return 42 }
                }
                fn Run() int {
                    a := AnotherWrap[BadProducer]{V: BadProducer{}}
                    return a.Go()
                }
            "#,
        ),
        // Proactive: Concrete nested generic alias instantiation
        (
            "concrete_nested_generic_alias",
            r#"
                type HolderAlias[U Outer] = int
                type Alias2[T HasOut] = HolderAlias[OuterWrap[Wrap[T]]]
                fn Run() int {
                    var x Alias2[BadProducer] = 42
                    return x
                }
            "#,
        ),
        // Proactive: Demand-driven macro calling concrete fn sig with .Dummy
        (
            "macro_demand_concrete_fn_sig_dummy",
            r#"
                fn PassDummy(x OuterWrap[Wrap[BadProducer]].Dummy) int { return x }
                macro BadMac() Ast {
                    _ = PassDummy(42)
                    return ast_parse_expr("42")
                }
                fn Run() int { return BadMac!() }
            "#,
        ),
        // Proactive: Expression-level generic alias conversion (`Alias2[T](42)`) inside generic fn
        (
            "generic_alias_expr_conv",
            r#"
                type HolderAlias[U Outer] = int
                type Alias2[T HasOut] = HolderAlias[OuterWrap[Wrap[T]]]
                fn Conv[T HasOut]() int { return Alias2[T](42) }
                fn Run() int { return Conv[BadProducer]() }
            "#,
        ),
        // Proactive: Inherent generic impl header projecting conditional .Dummy
        (
            "inherent_impl_header_cond_dummy",
            r#"
                type Tag[A, B] struct { A A; B B }
                impl[T HasOut] Tag[T, OuterWrap[Wrap[T]].Dummy] {
                    fn Go(self) int { return 42 }
                }
                fn Run() int {
                    t := Tag[BadProducer, int]{A: BadProducer{}, B: 1}
                    return t.Go()
                }
            "#,
        ),
    ] {
        assert_e0256(label, &format!("{prelude}\n{body}"));
    }

    // Forward-declaration order: `impl[T HasOut] Another` appears BEFORE `impl[X HasBox] Outer`.
    let forward_order_src = r#"
        package main
        type Ord interface { fn Cmp(self, other Self) int }
        type HasOut interface { type Out }
        type SortedSet[T Ord] struct { Items []T }
        type NoOrd struct { V int }
        type BadProducer struct {}
        impl HasOut for BadProducer { type Out = NoOrd }
        type HasBox interface { type Boxed; fn Ping(self) int }
        type Wrap[T] struct { V T }
        type Outer interface { type Dummy; fn Touch(self) int }
        type OuterWrap[X] struct { Inner X }
        type Another interface { type Out2; fn Go(self) Self.Out2 }
        type AnotherWrap[T] struct { V T }
        impl[T HasOut] Another for AnotherWrap[T] {
            type Out2 = OuterWrap[Wrap[T]].Dummy
            fn Go(self) Self.Out2 { return 42 }
        }
        impl[X HasBox] Outer for OuterWrap[X] {
            type Dummy = int
            fn Touch(self) int { return 42 }
        }
        impl[T HasOut] HasBox for Wrap[T] {
            type Boxed = Option[SortedSet[T.Out]]
            fn Ping(self) int { return 1 }
        }
        fn Run() int {
            a := AnotherWrap[BadProducer]{V: BadProducer{}}
            return a.Go()
        }
    "#;
    assert_e0256("forward_order_impl_assoc_cond_dummy", forward_order_src);

    // 18e: `Box[T.Out]` (`HasItem`) + `.Dummy` -> E0256, ZERO bogus E0403.
    let box_dummy_src = r#"
        package main
        type HasItem interface { type Item; fn Get(self) Self.Item }
        type HasOut interface { type Out }
        type NoImpl struct {}
        type BadProducer struct {}
        impl HasOut for BadProducer { type Out = NoImpl }
        type Box[T HasItem] struct { Val T.Item }
        type HasBox interface { type Boxed; fn Ping(self) int }
        type Wrap[T] struct { V T }
        impl[T HasOut] HasBox for Wrap[T] {
            type Boxed = Option[Box[T.Out]]
            fn Ping(self) int { return 1 }
        }
        type Outer interface { type Dummy; fn Touch(self) int }
        type OuterWrap[X] struct { Inner X }
        impl[X HasBox] Outer for OuterWrap[X] {
            type Dummy = int
            fn Touch(self) int { return 42 }
        }
        fn Run() int {
            var x OuterWrap[Wrap[BadProducer]].Dummy = 42
            return x
        }
    "#;
    assert_e0256("box_hasitem_cond_dummy", box_dummy_src);

    // 25e: Cross-package `p.OuterWrap[p.Wrap[BadProducer]].Dummy` -> E0256.
    let p_src = r#"
        package p
        type Ord interface { fn Cmp(self, other Self) int }
        type HasOut interface { type Out }
        type SortedSet[T Ord] struct { Items []T }
        type HasBox interface { type Boxed; fn Ping(self) int }
        type Wrap[T] struct { V T }
        impl[T HasOut] HasBox for Wrap[T] {
            type Boxed = Option[SortedSet[T.Out]]
            fn Ping(self) int { return 1 }
        }
        type Outer interface { type Dummy; fn Touch(self) int }
        type OuterWrap[X] struct { Inner X }
        impl[X HasBox] Outer for OuterWrap[X] {
            type Dummy = int
            fn Touch(self) int { return 42 }
        }
    "#;
    let main_src = r#"
        package main
        import "p"
        type NoOrd struct { V int }
        type BadProducer struct {}
        impl p.HasOut for BadProducer { type Out = NoOrd }
        fn Run() int {
            var x p.OuterWrap[p.Wrap[BadProducer]].Dummy = 42
            return x
        }
    "#;
    let xpkg_out = mink_driver::check_packages(&[("main.mink", main_src), ("p/p.mink", p_src)]);
    let xpkg_codes: Vec<&str> = xpkg_out
        .diagnostics
        .iter()
        .filter_map(|d| d.code.as_deref())
        .collect();
    assert!(
        xpkg_out.has_errors()
            && xpkg_out.mir.is_none()
            && xpkg_codes.contains(&"E0256")
            && !xpkg_codes.contains(&"E0403"),
        "FIX-24 cross-package .Dummy must emit E0256, got codes={xpkg_codes:?}, diags={:?}",
        xpkg_out.diagnostics
    );

    // Valid JIT control: `GoodProducer` across concrete/generic .Dummy, AnotherWrap.Go(),
    // nested alias, and macro demand-isolation control executes cleanly returning 42.
    let valid_src = format!(
        r#"
        {prelude}
        type Another interface {{ type Out2; fn Go(self) Self.Out2 }}
        type AnotherWrap[T] struct {{ V T }}
        impl[T HasOut] Another for AnotherWrap[T] {{
            type Out2 = OuterWrap[Wrap[T]].Dummy
            fn Go(self) Self.Out2 {{ return 10 }}
        }}
        type HolderAlias[U Outer] = int
        type Alias2[T HasOut] = HolderAlias[OuterWrap[Wrap[T]]]
        fn PassDummy[T HasOut](x OuterWrap[Wrap[T]].Dummy) int {{ return x }}
        fn PassAlias[T HasOut](x Alias2[T]) int {{ return x }}
        macro GoodMac() Ast {{ return ast_parse_expr("12") }}
        fn Run() int {{
            var a OuterWrap[Wrap[GoodProducer]].Dummy = 5
            var b Wrap[GoodProducer].SubDummy = 5
            c := PassDummy[GoodProducer](5)
            d := PassAlias[GoodProducer](5)
            aw := AnotherWrap[GoodProducer]{{V: GoodProducer{{}}}}
            e := aw.Go()
            f := GoodMac!()
            return a + b + c + d + e + f
        }}
        "#
    );
    let eng = mink_test_support::compile_jit_from_source(&valid_src);
    assert_eq!(eng.call_i64("Run"), 42);
}

#[test]
fn diag_and_perf_m2c_iter7_dfs_owner_frame_wave_speculative_and_subtree_cap() {
    use std::fmt::Write as _;

    let sorted_prelude = r#"
        package main
        type Ord interface { fn Cmp(self, other Self) int }
        type HasOut interface { type Out }
        type SortedSet[T Ord] struct { Items []T }
        type GoodOrd struct { V int }
        impl Ord for GoodOrd { fn Cmp(self, other Self) int { return self.V - other.V } }
        type NoOrd struct { V int }
        type GoodProducer struct {}
        impl HasOut for GoodProducer { type Out = GoodOrd }
        type BadProducer struct {}
        impl HasOut for BadProducer { type Out = NoOrd }
    "#;

    let box_prelude = r#"
        package main
        type HasItem interface { type Item; fn Get(self) Self.Item }
        type HasOut interface { type Out }
        type Box[T HasItem] struct { Val T.Item }
        type GoodItem struct { V int }
        impl HasItem for GoodItem { type Item = int; fn Get(self) int { return self.V } }
        type NoImpl struct {}
        type GoodProducer struct {}
        impl HasOut for GoodProducer { type Out = GoodItem }
        type BadProducer struct {}
        impl HasOut for BadProducer { type Out = NoImpl }
    "#;

    let mut p132_defs = String::from("type P1 = *int\n");
    for i in 2..=132 {
        let _ = writeln!(p132_defs, "type P{i} = *P{}", i - 1);
    }
    let mut gp130_defs = String::from("type GP0[U] = U\n");
    for i in 1..=130 {
        let _ = writeln!(gp130_defs, "type GP{i}[U] = *GP{}[U]", i - 1);
    }

    let assert_e0256_no_e0403 = |label: &str, src: &str| {
        let out = mink_driver::check_source(&format!("iter7_fix25_{label}.mink"), src);
        let codes: Vec<&str> = out
            .diagnostics
            .iter()
            .filter_map(|d| d.code.as_deref())
            .collect();
        assert!(
            out.has_errors()
                && out.mir.is_none()
                && codes.contains(&"E0256")
                && !codes.contains(&"E0403"),
            "FIX-25 case `{label}` must emit E0256 without E0403 and mir=None, got codes={codes:?}, diags={:?}",
            out.diagnostics
        );
    };

    // 25a-1: Stale local_done_tys across ExitOwner -> args_owned (deep P132/P129, SortedSet & Box).
    let a1b_src = format!(
        r#"
        {sorted_prelude}
        {p132_defs}
        type B[X HasOut] struct {{ Bad *Poly[X, P132] }}
        type Poly[T HasOut, Extra] struct {{ UseExtra *Extra; Set Option[SortedSet[T.Out]] }}
        type Outer[T HasOut] struct {{ P Option[Poly[GoodProducer, B[T]]] }}
        fn Run() int {{
            var o Option[Outer[BadProducer]] = None
            _ = o
            return 42
        }}
        "#
    );
    assert_e0256_no_e0403("25a_args_p132_sorted_set", &a1b_src);

    for (tag, pre, good_ty, bad_ty, holder_field) in [
        (
            "sorted_set",
            sorted_prelude,
            "GoodOrd",
            "NoOrd",
            "Option[SortedSet[T.Out]]",
        ),
        (
            "box",
            box_prelude,
            "GoodItem",
            "NoImpl",
            "Option[Box[T.Out]]",
        ),
    ] {
        // 25a-2: 1-field Poly[Sub[X]] with P129 in Sub's deferred Poly re-entry.
        let src_1bp = format!(
            r#"
            {pre}
            {p132_defs}
            type WrapBad[X] struct {{ P *X }}
            impl[X] HasOut for WrapBad[X] {{ type Out = {bad_ty} }}
            type Sub[X] struct {{ Bad *Poly[WrapBad[(X, P129)]] }}
            impl[X] HasOut for Sub[X] {{ type Out = {good_ty} }}
            type Poly[T HasOut] struct {{ F *T; S {holder_field} }}
            type Boxed[X] struct {{ P Option[Poly[Sub[X]]] }}
            fn Run() int {{
                var x Option[Boxed[int]] = None
                _ = x
                return 42
            }}
            "#
        );
        assert_e0256_no_e0403(&format!("25a_1bp_{tag}"), &src_1bp);

        // 25a-3: Shallow depth <= 4, zero P130, growing_reentries=256 cap stale local_done_tys.
        let mut tags_and_fan = String::new();
        for i in 0..256 {
            let _ = writeln!(
                tags_and_fan,
                "type Tag{i}[X] struct {{ P *X }}\nimpl[X] HasExtra for Tag{i}[X] {{ type Out = {good_ty}; type Extra = int }}"
            );
        }
        tags_and_fan.push_str("type Fan[U] struct {\n");
        for i in 0..256 {
            let _ = writeln!(tags_and_fan, "    F{i} *Poly[Tag{i}[Tag{i}[U]]]");
        }
        tags_and_fan.push_str("    Dummy *U\n}\n");
        let src_shallow256 = format!(
            r#"
            {pre}
            type HasExtra interface {{ type Out; type Extra }}
            {tags_and_fan}
            type Wrap1[X] struct {{ P *X }}
            type Wrap2[X] struct {{ P *X }}
            impl[X] HasExtra for Wrap2[X] {{ type Out = {bad_ty}; type Extra = int }}
            type Poly[T HasExtra] struct {{ E *T.Extra; Ref *T; S {holder_field} }}
            type Mid[U] struct {{ Bad *Poly[Wrap2[Wrap1[U]]]; Dummy *U }}
            impl[U] HasExtra for Mid[U] {{ type Out = {good_ty}; type Extra = Fan[U] }}
            type Outer[U] struct {{ P *Poly[Mid[U]] }}
            fn Run() int {{
                var o Option[Outer[int]] = None
                _ = o
                return 42
            }}
            "#
        );
        assert_e0256_no_e0403(&format!("25a_shallow256_{tag}"), &src_shallow256);

        // 25a-4: Stale local_done_ifaces across ExitOwner -> args_owned.
        let src_ifaces = format!(
            r#"
            {pre}
            {gp130_defs}
            type WrapBad[X] struct {{ P *X }}
            impl[X] HasOut for WrapBad[X] {{ type Out = {bad_ty} }}
            type HasBox interface {{ type Boxed }}
            type Wrap[U] struct {{ P *U }}
            impl[U] HasBox for Wrap[U] {{ type Boxed = Option[Holder[WrapBad[GP130[U]]]] }}
            type BoxHolder[T HasBox] struct {{ B *T.Boxed }}
            type Holder[T HasOut] struct {{ S {holder_field}; Ref *T }}
            type Mid[U] struct {{ B *BoxHolder[Wrap[U]]; Dummy *U }}
            impl[U] HasOut for Mid[U] {{ type Out = {good_ty} }}
            type Outer[U] struct {{ H *Holder[Mid[U]] }}
            fn Run() int {{
                var o Option[Outer[int]] = None
                _ = o
                return 42
            }}
            "#
        );
        assert_e0256_no_e0403(&format!("25a_local_done_ifaces_{tag}"), &src_ifaces);

        // 25a-5: Stale local_done_tys across non-growing 2048 cap -> ExitOwnerFrame invalidates.
        if tag == "sorted_set" {
            let mut ng_tags = String::new();
            for i in 0..2049 {
                let _ = writeln!(
                    ng_tags,
                    "type NTag{i}[X] struct {{ P *X }}\nimpl[X] HasExtra for NTag{i}[X] {{ type Out = {good_ty}; type Extra = int }}"
                );
            }
            ng_tags.push_str("type NFan[U] struct {\n");
            for i in 0..2049 {
                let _ = writeln!(ng_tags, "    F{i} *Flat[NTag{i}[U]]");
            }
            ng_tags.push_str("    Dummy *U\n}\n");
            let src_nongrow2048 = format!(
                r#"
                {pre}
                type HasExtra interface {{ type Out; type Extra }}
                {ng_tags}
                type BadTag[X] struct {{ P *X }}
                impl[X] HasExtra for BadTag[X] {{ type Out = {bad_ty}; type Extra = int }}
                type Flat[T HasExtra] struct {{ E *T.Extra; Ref *T; S {holder_field} }}
                type NMid[U] struct {{ Bad *Flat[BadTag[U]]; Dummy *U }}
                impl[U] HasExtra for NMid[U] {{ type Out = {good_ty}; type Extra = NFan[U] }}
                type NOuter[U] struct {{ F *Flat[NMid[U]] }}
                fn Run() int {{
                    var o Option[NOuter[int]] = None
                    _ = o
                    return 42
                }}
                "#
            );
            assert_e0256_no_e0403("25a_nongrow2048_sorted_set", &src_nongrow2048);
        }

        // 25b-1: 1-step finite Chain[Step1] -> Chain[Step2[P130]].
        let step2_impl = if tag == "sorted_set" {
            "impl[X] Ord for Step2[X] { fn Cmp(self, other Self) int { return 0 } }"
        } else {
            "impl[X] HasItem for Step2[X] { type Item = int; fn Get(self) int { return 0 } }"
        };
        let src_chain_1step = format!(
            r#"
            {pre}
            {p132_defs}
            type Step2[X] struct {{ P *X }}
            {step2_impl}
            impl[X] HasOut for Step2[X] {{ type Out = {bad_ty} }}
            type Step1 struct {{}}
            impl HasOut for Step1 {{ type Out = Step2[P130] }}
            type Chain[T HasOut] struct {{ Val {holder_field}; Next *Chain[T.Out] }}
            fn Run() int {{
                var c Option[Chain[Step1]] = None
                _ = c
                return 42
            }}
            "#
        );
        assert_e0256_no_e0403(&format!("25b_1step_chain_{tag}"), &src_chain_1step);

        // 25b-2: 1-step finite Node[Step0] -> Node[WrapBad[P129]].
        let src_node_1step = format!(
            r#"
            {pre}
            {p132_defs}
            type HasStep interface {{ type Out; type Step }}
            type StepDone struct {{}}
            impl HasStep for StepDone {{ type Out = {good_ty}; type Step = StepDone }}
            type WrapBad[X] struct {{ P *X }}
            impl[X] HasStep for WrapBad[X] {{ type Out = {bad_ty}; type Step = StepDone }}
            type Step0 struct {{}}
            impl HasStep for Step0 {{ type Out = {good_ty}; type Step = WrapBad[P129] }}
            type Node[T HasStep] struct {{ S {holder_field}; Next *Node[T.Step] }}
            fn Run() int {{
                var n Option[Node[Step0]] = None
                _ = n
                return 42
            }}
            "#
        );
        assert_e0256_no_e0403(&format!("25b_1step_node_{tag}"), &src_node_1step);

        // 25b-3: 1-step finite impl cycle BoxHolder[Wrap[Step0]] -> BoxHolder[Wrap[WrapBad[P129]]].
        let src_impl_1step = format!(
            r#"
            {pre}
            {p132_defs}
            type HasStep interface {{ type Out; type Step }}
            type StepDone struct {{}}
            impl HasStep for StepDone {{ type Out = {good_ty}; type Step = StepDone }}
            type WrapBad[X] struct {{ P *X }}
            impl[X] HasStep for WrapBad[X] {{ type Out = {bad_ty}; type Step = StepDone }}
            type Step0 struct {{}}
            impl HasStep for Step0 {{ type Out = {good_ty}; type Step = WrapBad[P129] }}
            type HasBox interface {{ type Boxed; type NextBox }}
            type Wrap[T] struct {{ P *T }}
            impl[T HasStep] HasBox for Wrap[T] {{
                type Boxed = {holder_field}
                type NextBox = *BoxHolder[Wrap[T.Step]]
            }}
            type BoxHolder[B HasBox] struct {{ Val B.Boxed; Next B.NextBox }}
            fn Run() int {{
                var b Option[BoxHolder[Wrap[Step0]]] = None
                _ = b
                return 42
            }}
            "#
        );
        assert_e0256_no_e0403(&format!("25b_1step_impl_{tag}"), &src_impl_1step);
    }

    // 25c-1: Valid conditional polymorphic recursion (`Poly1[GoodProducer]` & `BoxHolder[Wrap[GoodProducer]]`)
    // compiles with 0 errors and executes in JIT returning 42.
    let valid_cond_poly_src = format!(
        r#"
        {sorted_prelude}
        type WrapPoly[T] struct {{ P *T }}
        impl[T HasOut] HasOut for WrapPoly[T] {{ type Out = GoodOrd }}
        type Poly1[T HasOut] struct {{ Next *Poly1[WrapPoly[T]]; S Option[SortedSet[T.Out]] }}
        type HasBox interface {{ type Boxed }}
        type Wrap[T] struct {{ P *T }}
        impl[T HasOut] HasBox for Wrap[T] {{ type Boxed = Option[BoxHolder[Wrap[WrapPoly[T]]]] }}
        type BoxHolder[T HasBox] struct {{ B *T.Boxed }}
        fn Run() int {{
            var a Option[Poly1[GoodProducer]] = None
            var b Option[BoxHolder[Wrap[GoodProducer]]] = None
            _ = a
            _ = b
            return 42
        }}
        "#
    );
    let eng_cond = mink_test_support::compile_jit_from_source(&valid_cond_poly_src);
    assert_eq!(eng_cond.call_i64("Run"), 42);

    // 25c-2: Non-reentrant (depth-0) `WrapOrd^130[NoOrd]` STILL emits E0256.
    let mut wrap130 = String::from("NoOrd");
    for _ in 0..130 {
        wrap130 = format!("WrapOrd[{wrap130}]");
    }
    let non_reentrant_depth130_src = format!(
        r#"
        {sorted_prelude}
        type WrapOrd[T] struct {{ P *T }}
        impl[T Ord] Ord for WrapOrd[T] {{ fn Cmp(self, other Self) int {{ return 0 }} }}
        fn Run() int {{
            var s Option[SortedSet[{wrap130}]] = None
            _ = s
            return 42
        }}
        "#
    );
    assert_e0256_no_e0403("25c_non_reentrant_wrap130", &non_reentrant_depth130_src);

    // 25d-1: Nested branching polymorphic recursion (`B2 -> B1` and 3-level `B3 -> B2 -> B1`)
    // completes cleanly in < 500ms and executes in JIT returning 42.
    let nested_b3_b2_b1_src = format!(
        r#"
        {sorted_prelude}
        type W1[T] struct {{ P *T }}
        type W2[T] struct {{ P *T }}
        impl[T] HasOut for W1[T] {{ type Out = GoodOrd }}
        impl[T] HasOut for W2[T] {{ type Out = GoodOrd }}
        type B1[T HasOut] struct {{
            A *B1[W1[T]]
            B *B1[W2[T]]
            S Option[SortedSet[T.Out]]
        }}
        type B2[T HasOut] struct {{
            A *B2[W1[T]]
            B *B2[W2[T]]
            Sub *B1[T]
            S Option[SortedSet[T.Out]]
        }}
        type B3[T HasOut] struct {{
            A *B3[W1[T]]
            B *B3[W2[T]]
            Sub *B2[T]
            S Option[SortedSet[T.Out]]
        }}
        fn Run() int {{
            var x Option[B2[GoodProducer]] = None
            var y Option[B3[GoodProducer]] = None
            _ = x
            _ = y
            return 42
        }}
        "#
    );
    let t0 = std::time::Instant::now();
    let out_nested =
        mink_driver::check_source("iter7_fix25d_nested_b3_b2_b1.mink", &nested_b3_b2_b1_src);
    let elapsed_ms = t0.elapsed().as_millis();
    assert!(
        !out_nested.has_errors() && out_nested.mir.is_some(),
        "nested B3->B2->B1 must compile cleanly, diags={:?}",
        out_nested.diagnostics
    );
    assert!(
        elapsed_ms < 500,
        "nested B3->B2->B1 must complete in < 500ms (got {elapsed_ms}ms)"
    );
    let eng_nested = mink_test_support::compile_jit_from_source(&nested_b3_b2_b1_src);
    assert_eq!(eng_nested.call_i64("Run"), 42);

    // 25d-2: Sibling independence — `Pair[B2[GoodProducer], B1[BadProducer]]` MUST still emit E0256.
    let sibling_b2_bad_b1_src = format!(
        r#"
        {sorted_prelude}
        type W1[T] struct {{ P *T }}
        type W2[T] struct {{ P *T }}
        impl[T] HasOut for W1[T] {{ type Out = GoodOrd }}
        impl[T] HasOut for W2[T] {{ type Out = GoodOrd }}
        type B1[T HasOut] struct {{
            A *B1[W1[T]]
            B *B1[W2[T]]
            S Option[SortedSet[T.Out]]
        }}
        type B2[T HasOut] struct {{
            A *B2[W1[T]]
            B *B2[W2[T]]
            Sub *B1[T]
            S Option[SortedSet[T.Out]]
        }}
        type Pair[A, B] struct {{ Left *A; Right *B }}
        fn Run() int {{
            var p Option[Pair[B2[GoodProducer], B1[BadProducer]]] = None
            _ = p
            return 42
        }}
        "#
    );
    assert_e0256_no_e0403("25d_sibling_b2_good_b1_bad", &sibling_b2_bad_b1_src);
}

#[test]
fn exec_and_diag_m2c_iter7_bound_proof_verification_patterns_and_iface_sigs() {
    let prelude = r#"
        package main
        type Ord interface { fn Cmp(self, other Self) int }
        type HasOut interface { type Out }
        type SortedSet[T Ord] struct { Items []T }
        type GoodOrd struct { V int }
        impl Ord for GoodOrd { fn Cmp(self, other Self) int { return self.V - other.V } }
        type NoOrd struct { V int }
        type GoodProducer struct {}
        impl HasOut for GoodProducer { type Out = GoodOrd }
        type BadProducer struct {}
        impl HasOut for BadProducer { type Out = NoOrd }
        type HasBox interface { type Boxed; type Dummy; fn Ping(self) int }
        type Wrap[T] struct { V T }
        impl[T HasOut] HasBox for Wrap[T] {
            type Boxed = Option[SortedSet[T.Out]]
            type Dummy = int
            fn Ping(self) int { return 1 }
        }
        type Outer interface { type Dummy; fn Touch(self) int }
        type OuterWrap[X] struct { Inner X }
        impl[X HasBox] Outer for OuterWrap[X] {
            type Dummy = int
            fn Touch(self) int { return 42 }
        }
        type OrdAlias[U Ord] = int
        type BoxAlias[U HasBox] = int
        type OuterAlias[U Outer] = int
        type OrdAlias2[T HasOut] = OrdAlias[T.Out]
        type OuterAlias2[T HasOut] = OuterAlias[OuterWrap[Wrap[T]]]
    "#;

    let assert_e0256 = |label: &str, src: &str| {
        let out = mink_driver::check_source(&format!("iter7_fix26_{label}.mink"), src);
        let codes: Vec<&str> = out
            .diagnostics
            .iter()
            .filter_map(|d| d.code.as_deref())
            .collect();
        assert!(
            out.has_errors()
                && out.mir.is_none()
                && codes.contains(&"E0256")
                && !codes.contains(&"E0403")
                && !codes.contains(&"E0205"),
            "FIX-26 case `{label}` must emit E0256 without E0403/E0205 and mir=None, got codes={codes:?}, diags={:?}",
            out.diagnostics
        );
    };

    for (label, body) in [
        // 26a/b: Erased OrdAlias[T.Out] / BoxAlias[T.Out] / OuterAlias[T.Out] across all positions.
        (
            "ord_alias_concrete_local",
            r#"
                fn Run() int {
                    var x OrdAlias2[BadProducer] = 42
                    return x
                }
            "#,
        ),
        (
            "ord_alias_pass1a_top_alias",
            r#"
                type Bad = OrdAlias2[BadProducer]
                fn Run() int { return 42 }
            "#,
        ),
        (
            "ord_alias_fn_body_direct_concrete_assoc",
            r#"
                fn Run() int {
                    var x OrdAlias[BadProducer.Out] = 42
                    return x
                }
            "#,
        ),
        (
            "pass1a_top_alias_unnormalized_assoc_proof",
            r#"
                type HasTarget interface { type Target }
                type BadTarget struct {}
                impl HasTarget for BadTarget { type Target = OuterWrap[Wrap[BadProducer]] }
                type TargetAlias[T HasTarget] = OuterAlias[T.Target]
                type Bad = TargetAlias[BadTarget]
                fn Run() int { return 42 }
            "#,
        ),
        (
            "ord_alias_generic_fn_sig",
            r#"
                fn Take[T HasOut](x OrdAlias[T.Out]) int { return x }
                fn Run() int { return Take[BadProducer](42) }
            "#,
        ),
        (
            "ord_alias_generic_fn_body",
            r#"
                fn Use[T HasOut]() int {
                    var x OrdAlias[T.Out] = 42
                    return x
                }
                fn Run() int { return Use[BadProducer]() }
            "#,
        ),
        (
            "ord_alias_expr_conv_generic_fn",
            r#"
                fn Conv[T HasOut](x int) int { return OrdAlias2[T](x) }
                fn Run() int { return Conv[BadProducer](42) }
            "#,
        ),
        (
            "ord_alias_generic_struct",
            r#"
                type BadS[T HasOut] struct { X OrdAlias[T.Out] }
                fn Run() int {
                    var s Option[BadS[BadProducer]] = None
                    _ = s
                    return 42
                }
            "#,
        ),
        (
            "box_alias_generic_struct",
            r#"
                type BadS[T HasOut] struct { X BoxAlias[T.Out] }
                fn Run() int {
                    var s Option[BadS[BadProducer]] = None
                    _ = s
                    return 42
                }
            "#,
        ),
        (
            "outer_alias_generic_struct",
            r#"
                type BadS[T HasOut] struct { X OuterAlias[T.Out] }
                fn Run() int {
                    var s Option[BadS[BadProducer]] = None
                    _ = s
                    return 42
                }
            "#,
        ),
        (
            "ord_alias_generic_enum",
            r#"
                type BadE[T HasOut] enum { Mk(OrdAlias[T.Out]) }
                fn Run() int {
                    var e Option[BadE[BadProducer]] = None
                    _ = e
                    return 42
                }
            "#,
        ),
        (
            "ord_alias_generic_newtype",
            r#"
                type BadNt[T HasOut] OrdAlias[T.Out]
                fn Run() int {
                    var n Option[BadNt[BadProducer]] = None
                    _ = n
                    return 42
                }
            "#,
        ),
        (
            "ord_alias_generic_impl_assoc",
            r#"
                type Another interface { type Out2; fn Go(self) Self.Out2 }
                type AnotherWrap[T] struct { V T }
                impl[T HasOut] Another for AnotherWrap[T] {
                    type Out2 = OrdAlias[T.Out]
                    fn Go(self) Self.Out2 { return 42 }
                }
                fn Run() int {
                    a := AnotherWrap[BadProducer]{V: BadProducer{}}
                    return a.Go()
                }
            "#,
        ),
        (
            "ord_alias_inherent_impl_header",
            r#"
                type Tag[A, B] struct { A A; B B }
                impl[T HasOut] Tag[T, OrdAlias[T.Out]] {
                    fn Go(self) int { return 42 }
                }
                fn Run() int {
                    t := Tag[BadProducer, int]{A: BadProducer{}, B: 1}
                    return t.Go()
                }
            "#,
        ),
        (
            "ord_alias_macro_demand_driven",
            r#"
                macro BadMac() Ast {
                    var x OrdAlias2[BadProducer] = 42
                    _ = x
                    return ast_parse_expr("42")
                }
                fn Run() int { return BadMac!() }
            "#,
        ),
        // 26c: Pattern-matching type alias replay (struct & enum, concrete & generic, Outer & Ord).
        (
            "struct_pat_alias_concrete",
            r#"
                type Pt struct { X int }
                type HolderPt[U Outer] = Pt
                type AliasPt[T HasOut] = HolderPt[OuterWrap[Wrap[T]]]
                fn Run() int {
                    p := Pt{X: 42}
                    match p {
                        AliasPt[BadProducer]{X: v} => { return v }
                    }
                }
            "#,
        ),
        (
            "struct_pat_alias_generic_ord",
            r#"
                type Pt struct { X int }
                type OrdPt[U Ord] = Pt
                type AliasPt[T HasOut] = OrdPt[T.Out]
                fn MatchPt[T HasOut](p Pt) int {
                    match p {
                        AliasPt[T]{X: v} => { return v }
                    }
                }
                fn Run() int { return MatchPt[BadProducer](Pt{X: 42}) }
            "#,
        ),
        (
            "enum_pat_alias_concrete",
            r#"
                type MyE[T] enum { Mk(int, T) }
                type HolderE[U Outer, T] = MyE[T]
                type AliasE[T HasOut] = HolderE[OuterWrap[Wrap[T]], T]
                fn Run() int {
                    e := MyE[BadProducer].Mk(42, BadProducer{})
                    match e {
                        AliasE.Mk(v, _) => { return v }
                    }
                }
            "#,
        ),
        (
            "enum_pat_alias_generic_ord",
            r#"
                type MyE[T] enum { Mk(int, T) }
                type OrdE[U Ord, T] = MyE[T]
                type AliasE[T HasOut] = OrdE[T.Out, T]
                fn MatchE[T HasOut](e MyE[T]) int {
                    match e {
                        AliasE.Mk(v, _) => { return v }
                    }
                }
                fn Run() int { return MatchE[BadProducer](MyE[BadProducer].Mk(42, BadProducer{})) }
            "#,
        ),
        (
            "struct_pat_alias_macro",
            r#"
                type Pt struct { X int }
                type HolderPt[U Outer] = Pt
                type AliasPt[T HasOut] = HolderPt[OuterWrap[Wrap[T]]]
                macro BadMac() Ast {
                    p := Pt{X: 42}
                    match p {
                        AliasPt[BadProducer]{X: v} => { _ = v }
                    }
                    return ast_parse_expr("42")
                }
                fn Run() int { return BadMac!() }
            "#,
        ),
        // 26d: Interface method signatures (default & abstract, Self & generic [T HasOut]).
        (
            "iface_default_method_generic_outer_alias",
            r#"
                type Runner interface {
                    fn DefaultGo[T HasOut](self, x OuterAlias2[T]) int { return x }
                }
                type S struct {}
                impl Runner for S {}
                fn Run() int {
                    s := S{}
                    return s.DefaultGo[BadProducer](42)
                }
            "#,
        ),
        (
            "iface_default_method_generic_ord_alias",
            r#"
                type Runner interface {
                    fn DefaultGo[T HasOut](self, x OrdAlias[T.Out]) int { return x }
                }
                type S struct {}
                impl Runner for S {}
                fn Run() int {
                    s := S{}
                    return s.DefaultGo[BadProducer](42)
                }
            "#,
        ),
        (
            "iface_default_method_self_alias_called",
            r#"
                type Runner interface {
                    HasOut
                    fn DefaultGo(self, x OuterAlias2[Self]) int { return x }
                }
                impl Runner for BadProducer {}
                fn Run() int {
                    b := BadProducer{}
                    return b.DefaultGo(42)
                }
            "#,
        ),
        (
            "iface_default_method_self_alias_uncalled",
            r#"
                type Runner interface {
                    HasOut
                    fn DefaultGo(self, x OrdAlias2[Self]) int { return x }
                }
                impl Runner for BadProducer {}
                fn Run() int { return 42 }
            "#,
        ),
        (
            "iface_abstract_method_self_erased_int",
            r#"
                type Runner interface {
                    HasOut
                    fn Foo(self, x OuterAlias2[Self]) int
                }
                impl Runner for BadProducer {
                    fn Foo(self, x int) int { return x }
                }
                fn Run() int { return 42 }
            "#,
        ),
        (
            "iface_abstract_method_generic_erased_int",
            r#"
                type Runner interface {
                    fn Foo[T HasOut](self, x OuterAlias2[T]) int
                }
                type S struct {}
                impl Runner for S {
                    fn Foo[T HasOut](self, x int) int { return x }
                }
                fn Run() int {
                    s := S{}
                    return s.Foo[BadProducer](42)
                }
            "#,
        ),
        (
            "iface_abstract_method_generic_impl_self_uncalled",
            r#"
                type Runner interface {
                    HasOut
                    fn Foo(self, x OrdAlias2[Self]) int
                }
                type Box2[T] struct { V T }
                impl[T HasOut] HasOut for Box2[T] { type Out = T.Out }
                impl[T HasOut] Runner for Box2[T] {
                    fn Foo(self, x int) int { return x }
                }
                fn Touch[R Runner](r R) int { return 1 }
                fn Run() int {
                    _ = Touch(Box2[BadProducer]{V: BadProducer{}})
                    return 42
                }
            "#,
        ),
        (
            "iface_default_method_macro",
            r#"
                type Runner interface {
                    fn DefaultGo[T HasOut](self, x OuterAlias2[T]) int { return x }
                }
                type S struct {}
                impl Runner for S {}
                macro BadMac() Ast {
                    s := S{}
                    _ = s.DefaultGo[BadProducer](42)
                    return ast_parse_expr("42")
                }
                fn Run() int { return BadMac!() }
            "#,
        ),
        // Demand-driven macro isolation: unused bad Pass-1a alias & impl must NOT break GoodMac!();
        // macro expands cleanly, main pass still emits E0256 (and ZERO macro-failure E027x).
    ] {
        assert_e0256(label, &format!("{prelude}\n{body}"));
    }

    let iso_src = format!(
        r#"
        {prelude}
        type UnusedBadAlias = OrdAlias2[BadProducer]
        type Runner interface {{
            HasOut
            fn Foo(self, x OuterAlias2[Self]) int
        }}
        impl Runner for BadProducer {{
            fn Foo(self, x int) int {{ return x }}
        }}
        macro GoodMac() Ast {{
            return ast_parse_expr("42")
        }}
        fn Run() int {{ return GoodMac!() }}
        "#
    );
    let iso_out = mink_driver::check_source("iter7_fix26_macro_isolation.mink", &iso_src);
    let iso_codes: Vec<&str> = iso_out
        .diagnostics
        .iter()
        .filter_map(|d| d.code.as_deref())
        .collect();
    assert!(
        iso_out.has_errors()
            && iso_out.mir.is_none()
            && iso_codes.contains(&"E0256")
            && !iso_codes.iter().any(|c| c.starts_with("E027")),
        "macro isolation must expand GoodMac! cleanly (no E027x) and emit E0256 in main pass, got codes={iso_codes:?}, diags={:?}",
        iso_out.diagnostics
    );

    // Valid GoodProducer JIT 42 control exercising every M2C-FIX-26 path end-to-end.
    let valid_src = format!(
        r#"
        {prelude}
        type GoodTop = OrdAlias2[GoodProducer]
        type GoodS[T HasOut] struct {{ X OrdAlias[T.Out] }}
        type GoodE[T HasOut] enum {{ Mk(OrdAlias[T.Out]) }}
        type GoodNt[T HasOut] OrdAlias[T.Out]
        type Another interface {{ type Out2; fn Go(self) Self.Out2 }}
        type AnotherWrap[T] struct {{ V T }}
        impl[T HasOut] Another for AnotherWrap[T] {{
            type Out2 = OrdAlias[T.Out]
            fn Go(self) Self.Out2 {{ return 4 }}
        }}
        type Tag[A, B] struct {{ A A; B B }}
        impl[T HasOut] Tag[T, OrdAlias[T.Out]] {{
            fn Go(self) int {{ return 4 }}
        }}
        fn Take[T HasOut](x OrdAlias[T.Out]) int {{ return x }}
        fn Conv[T HasOut](x int) int {{ return OrdAlias2[T](x) }}

        type Pt struct {{ X int }}
        type HolderPt[U Outer] = Pt
        type AliasPt[T HasOut] = HolderPt[OuterWrap[Wrap[T]]]
        type OrdPt[U Ord] = Pt
        type AliasOrdPt[T HasOut] = OrdPt[T.Out]
        fn MatchPt[T HasOut](p Pt) int {{
            match p {{
                AliasOrdPt[T]{{X: v}} => {{ return v }}
            }}
        }}

        type MyE[T] enum {{ Mk(int, T) }}
        type OrdE[U Ord, T] = MyE[T]
        type AliasOrdE[T HasOut] = OrdE[T.Out, T]
        fn MatchE[T HasOut](e MyE[T]) int {{
            match e {{
                AliasOrdE.Mk(v, _) => {{ return v }}
            }}
        }}

        type Runner interface {{
            HasOut
            fn DefaultGo[T HasOut](self, x OrdAlias[T.Out]) int {{ return x }}
            fn DefaultSelf(self, x OuterAlias2[Self]) int {{ return x }}
            fn AbstractGo[T HasOut](self, x OuterAlias2[T]) int
            fn AbstractSelf(self, x OrdAlias2[Self]) int
        }}
        impl Runner for GoodProducer {{
            fn AbstractGo[T HasOut](self, x int) int {{ return x }}
            fn AbstractSelf(self, x int) int {{ return x }}
        }}

        macro GoodMac() Ast {{
            var x OrdAlias2[GoodProducer] = 6
            _ = x
            return ast_parse_expr("6")
        }}

        fn Run() int {{
            var a GoodTop = 2
            var b OrdAlias[GoodProducer.Out] = 2
            var s Option[GoodS[GoodProducer]] = None
            var e Option[GoodE[GoodProducer]] = None
            var n Option[GoodNt[GoodProducer]] = None
            _ = s
            _ = e
            _ = n
            aw := AnotherWrap[GoodProducer]{{V: GoodProducer{{}}}}
            tg := Tag[GoodProducer, int]{{A: GoodProducer{{}}, B: 1}}
            p := Pt{{X: 4}}
            var pm int = 0
            match p {{
                AliasPt[GoodProducer]{{X: v}} => {{ pm = v }}
            }}
            gp := GoodProducer{{}}
            return a + b +
                aw.Go() +
                tg.Go() +
                Take[GoodProducer](4) +
                Conv[GoodProducer](4) +
                pm +
                MatchPt[GoodProducer](Pt{{X: 4}}) +
                MatchE[GoodProducer](MyE[GoodProducer].Mk(4, GoodProducer{{}})) +
                gp.DefaultGo[GoodProducer](1) +
                gp.DefaultSelf(1) +
                gp.AbstractGo[GoodProducer](1) +
                gp.AbstractSelf(1) +
                GoodMac!()
        }}
        "#
    );
    let eng = mink_test_support::compile_jit_from_source(&valid_src);
    assert_eq!(eng.call_i64("Run"), 42);
}

#[test]
fn exec_and_diag_m2c_iter8_normalized_proof_activation_and_subtree_clear_cap() {
    // M2C-FIX-27a: Normalized bound proofs (where `Self.MyOut` or `Wrapper[T].Out` already
    // simplified to `Param(i)` targeting a non-assoc interface like `Ord`) must still activate
    // generic owners/impls in Step 1 and `EnterIface` instead of being silently dropped.
    let prelude = r#"
        package main
        type Ord interface { fn Cmp(self, other Self) int }
        type GoodOrd struct { V int }
        impl Ord for GoodOrd { fn Cmp(self, other Self) int { return self.V - other.V } }
        type NoOrd struct { V int }
        type OrdAlias[U Ord] = int
        type HasOut interface { type Out }
        type Wrapper[T] struct { V T }
        impl[T] HasOut for Wrapper[T] { type Out = T }
        type Alias2[X HasOut] = OrdAlias[X.Out]
    "#;

    let assert_e0256 = |label: &str, src: &str| {
        let out = mink_driver::check_source("iter8_fix27.mink", src);
        let codes: Vec<&str> = out
            .diagnostics
            .iter()
            .filter_map(|d| d.code.as_deref())
            .collect();
        assert!(
            out.has_errors()
                && out.mir.is_none()
                && codes.contains(&"E0256")
                && !codes.contains(&"E0403")
                && !codes.contains(&"E0205"),
            "iter8 case `{label}` must emit E0256 with zero E0403/E0205 and mir=None, got codes={codes:?}, diags={:?}",
            out.diagnostics
        );
    };

    for (label, body) in [
        (
            "q1a_p6b_abstract_self_myout_eq_t_touch",
            r#"
                type Runner interface {
                    type MyOut
                    fn Foo(self, x OrdAlias[Self.MyOut]) int
                }
                type Box2[T] struct { V T }
                impl[T] Runner for Box2[T] {
                    type MyOut = T
                    fn Foo(self, x int) int { return x }
                }
                fn Touch[R Runner](r R) int { return 1 }
                fn Run() int {
                    _ = Touch(Box2[NoOrd]{V: NoOrd{V: 1}})
                    return 42
                }
            "#,
        ),
        (
            "q1b_p6c_default_self_myout_eq_t_touch",
            r#"
                type Runner interface {
                    type MyOut
                    fn DefaultFoo(self, x OrdAlias[Self.MyOut]) int { return x }
                }
                type Box2[T] struct { V T }
                impl[T] Runner for Box2[T] {
                    type MyOut = T
                }
                fn Touch[R Runner](r R) int { return 1 }
                fn Run() int {
                    _ = Touch(Box2[NoOrd]{V: NoOrd{V: 1}})
                    return 42
                }
            "#,
        ),
        (
            "q1c_p6f_struct_bound_holder_box2_noord",
            r#"
                type Runner interface {
                    type MyOut
                    fn Foo(self, x OrdAlias[Self.MyOut]) int
                }
                type Box2[T] struct { V T }
                impl[T] Runner for Box2[T] {
                    type MyOut = T
                    fn Foo(self, x int) int { return x }
                }
                type Holder[R Runner] struct { X R }
                fn Run() int {
                    var h Option[Holder[Box2[NoOrd]]] = None
                    _ = h
                    return 42
                }
            "#,
        ),
        (
            "p6g_subrunner_self_myout_eq_t_touch",
            r#"
                type Runner interface {
                    type MyOut
                    fn Foo(self, x OrdAlias[Self.MyOut]) int
                }
                type SubRunner interface { Runner }
                type Box2[T] struct { V T }
                impl[T] Runner for Box2[T] {
                    type MyOut = T
                    fn Foo(self, x int) int { return x }
                }
                impl[T] SubRunner for Box2[T] {}
                fn TouchSub[R SubRunner](r R) int { return 1 }
                fn Run() int {
                    _ = TouchSub(Box2[NoOrd]{V: NoOrd{V: 1}})
                    return 42
                }
            "#,
        ),
        (
            "q2d_generic_impl_assoc_alias2_wrapper_t_touch",
            r#"
                type Another interface {
                    type Out2
                    fn Go(self) Self.Out2
                }
                type AWrap[T] struct { V T }
                impl[T] Another for AWrap[T] {
                    type Out2 = Alias2[Wrapper[T]]
                    fn Go(self) Self.Out2 { return 42 }
                }
                fn Touch[A Another](a A) int { return 1 }
                fn Run() int {
                    _ = Touch(AWrap[NoOrd]{V: NoOrd{V: 1}})
                    return 42
                }
            "#,
        ),
        (
            "q4_generic_impl_assoc_alias2_wrapper_t_direct_go",
            r#"
                type Another interface {
                    type Out2
                    fn Go(self) Self.Out2
                }
                type AWrap[T] struct { V T }
                impl[T] Another for AWrap[T] {
                    type Out2 = Alias2[Wrapper[T]]
                    fn Go(self) Self.Out2 { return 42 }
                }
                fn Run() int {
                    a := AWrap[NoOrd]{V: NoOrd{V: 1}}
                    return a.Go()
                }
            "#,
        ),
    ] {
        assert_e0256(label, &format!("{prelude}\n{body}"));
    }

    // Valid GoodOrd JIT 42 control (Q1e / Q5).
    let valid_27a_src = format!(
        r#"
        {prelude}
        type Runner interface {{
            type MyOut
            fn Foo(self, x OrdAlias[Self.MyOut]) int
            fn DefaultFoo(self, x OrdAlias[Self.MyOut]) int {{ return x }}
        }}
        type SubRunner interface {{ Runner }}
        type Box2[T] struct {{ V T }}
        impl[T] Runner for Box2[T] {{
            type MyOut = T
            fn Foo(self, x int) int {{ return x }}
        }}
        impl[T] SubRunner for Box2[T] {{}}
        type Holder[R Runner] struct {{ X R }}
        fn Touch[R Runner](r R) int {{ return r.Foo(5) + r.DefaultFoo(5) }}
        fn TouchSub[R SubRunner](r R) int {{ return r.Foo(6) }}

        type Another interface {{
            type Out2
            fn Go(self) Self.Out2
        }}
        type AWrap[T] struct {{ V T }}
        impl[T] Another for AWrap[T] {{
            type Out2 = Alias2[Wrapper[T]]
            fn Go(self) Self.Out2 {{ return 13 }}
        }}
        fn TouchAnother[A Another](a A) int {{ return 13 }}

        fn Run() int {{
            b := Box2[GoodOrd]{{V: GoodOrd{{V: 1}}}}
            var h Option[Holder[Box2[GoodOrd]]] = None
            _ = h
            a := AWrap[GoodOrd]{{V: GoodOrd{{V: 2}}}}
            return Touch(b) + TouchSub(b) + TouchAnother(a) + a.Go()
        }}
        "#
    );
    let eng_27a = mink_test_support::compile_jit_from_source(&valid_27a_src);
    assert_eq!(eng_27a.call_i64("Run"), 42);

    // M2C-FIX-27b (P1h): Inner cycle hitting 2049 non-growing re-entries + 1 queued growing
    // re-entry under an outer growing cycle `B2` whose 512 subtree cap is exhausted must record
    // `og.entry_frame_id()` before clearing `deferred_reentries`, preventing cache poisoning of
    // `ctx.checked_nominal_roots` (ExitOwner) and `ctx.checked_iface_roots` (ExitImpl) so a
    // sibling outside `B2` still validates the growing branch and emits `E0256`.
    let mut p1h_common = format!(
        r#"
        {prelude}
        type SortedSet[T Ord] struct {{ Items []T }}
        type GoodProducer struct {{}}
        impl HasOut for GoodProducer {{ type Out = GoodOrd }}
        type W1[T] struct {{ V T }}
        type W2[T] struct {{ V T }}
        impl[T HasOut] HasOut for W1[T] {{ type Out = GoodOrd }}
        impl[T HasOut] HasOut for W2[T] {{ type Out = GoodOrd }}
        type B1[T HasOut] struct {{
            A *B1[W1[T]]
            B *B1[W2[T]]
            S Option[SortedSet[T.Out]]
        }}
        type HasExtra interface {{
            type Out
            type Extra
        }}
        type PairStep[A, B] struct {{}}
        impl[A, B] HasExtra for PairStep[A, B] {{
            type Out = GoodOrd
            type Extra = int
        }}
        type WrapOuter[U] struct {{ V U }}
        type WrapBad[U] struct {{ V U }}
        impl[U] HasExtra for WrapBad[U] {{
            type Out = NoOrd
            type Extra = int
        }}
        type HasStep interface {{
            type Next
            type Payload
        }}
        type S0 struct {{}}
        type S1[X] struct {{ V X }}
        type S2[X] struct {{ V X }}
        type S3[X] struct {{ V X }}
        impl HasStep for S0 {{
            type Next = S1[S0]
            type Payload = int
        }}
        impl[X] HasStep for S1[X] {{
            type Next = S2[X]
            type Payload = B1[W1[GoodProducer]]
        }}
        impl[X] HasStep for S2[X] {{
            type Next = S3[X]
            type Payload = B1[W2[GoodProducer]]
        }}
        type B2[T HasStep] struct {{
            Next *B2[T.Next]
            Pay  *T.Payload
        }}
        "#
    );
    for i in 0..46 {
        p1h_common.push_str(&format!("type M{i} struct {{}}\n"));
    }

    // 27b Owner (`ExitOwner` / `ctx.checked_nominal_roots`):
    let mut p1h_owner = p1h_common.clone();
    p1h_owner.push_str(
        r#"
        type BadFlat[T HasExtra] struct {
            E *T.Extra
            S Option[SortedSet[T.Out]]
        }
        type FanRow[A] struct {
        "#,
    );
    for j in 0..46 {
        p1h_owner.push_str(&format!("    C{j} *BadFlat[PairStep[A, M{j}]]\n"));
    }
    p1h_owner.push_str("}\ntype NFan[U] struct {\n");
    for i in 0..45 {
        p1h_owner.push_str(&format!("    R{i} *FanRow[M{i}]\n"));
    }
    p1h_owner.push_str(
        r#"    FBad *BadFlat[WrapBad[WrapOuter[U]]]
        }
        type Start[U] struct { V U }
        impl[U] HasExtra for Start[U] {
            type Out = GoodOrd
            type Extra = NFan[U]
        }
        impl[X] HasStep for S3[X] {
            type Next = S3[X]
            type Payload = BadFlat[Start[X]]
        }
        type WrapPair[X HasStep] struct {
            Left  *B2[X]
            Right *BadFlat[Start[X]]
        }
        fn Run() int {
            var p Option[WrapPair[S0]] = None
            _ = p
            return 42
        }
        "#,
    );
    assert_e0256("p1h_owner_outer_subtree_clear_cap", &p1h_owner);

    // 27b Impl (`ExitImpl` / `ctx.checked_iface_roots`):
    // Uses `type CheckI[X IBadFlat] = int` and distinct `TriggerA`/`TriggerB` wrappers so
    // `IBadFlat`'s generic impl re-enters directly via `EnterIface` -> `EnterImpl` (without an
    // enclosing shared nominal owner intercepting re-entries) and exercises `checked_iface_roots`.
    let mut p1h_impl = p1h_common;
    p1h_impl.push_str(
        r#"
        type IBadFlat interface {
            type Extra
            type Out
        }
        type WrapI[T] struct { V T }
        impl[T HasExtra] IBadFlat for WrapI[T] {
            type Extra = T.Extra
            type Out = SortedSet[T.Out]
        }
        type CheckI[X IBadFlat] = int
        type FanRowI[A] struct {
        "#,
    );
    for j in 0..46 {
        p1h_impl.push_str(&format!("    C{j} CheckI[WrapI[PairStep[A, M{j}]]]\n"));
    }
    p1h_impl.push_str("}\ntype NFanI[U] struct {\n");
    for i in 0..45 {
        p1h_impl.push_str(&format!("    R{i} *FanRowI[M{i}]\n"));
    }
    p1h_impl.push_str(
        r#"    FBad CheckI[WrapI[WrapBad[WrapOuter[U]]]]
        }
        type Start[U] struct { V U }
        impl[U] HasExtra for Start[U] {
            type Out = GoodOrd
            type Extra = NFanI[U]
        }
        type TriggerA[U] struct { F CheckI[WrapI[Start[U]]] }
        type TriggerB[U] struct { F CheckI[WrapI[Start[U]]] }
        impl[X] HasStep for S3[X] {
            type Next = S3[X]
            type Payload = TriggerA[X]
        }
        type WrapPair[X HasStep] struct {
            Left  *B2[X]
            Right *TriggerB[X]
        }
        fn Run() int {
            var p Option[WrapPair[S0]] = None
            _ = p
            return 42
        }
        "#,
    );
    assert_e0256("p1h_impl_outer_subtree_clear_cap", &p1h_impl);
}
