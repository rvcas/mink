use mink_test_support::{
    compile_aot_object, jit, snapshot_ast, snapshot_clif, snapshot_diag, snapshot_mir,
};

#[test]
fn ast_generics_interfaces_and_impls() {
    snapshot_ast!(
        "ast_generics_interfaces_and_impls",
        r#"
        package main

        type Box[T] struct {
            Val T
        }

        type Either[A, B] enum {
            Left(A)
            Right(B)
        }

        type Metric interface {
            type Scalar
            fn Measure(*self) Self.Scalar
            fn Double(*self) int {
                return 0
            }
        }

        impl Metric for int {
            type Scalar = int
            fn Measure(*self) int {
                return *self
            }
        }

        fn Id[T](x T) T {
            return x
        }
    "#
    );
}

#[test]
fn diag_unsatisfied_interface_bound() {
    snapshot_diag!(
        "diag_unsatisfied_interface_bound",
        r#"
        package main

        type Ord interface {
            fn Less(*self, other Self) bool
        }

        type Tag struct {
            Id int
        }

        fn Max[T Ord](a T, b T) T {
            if a.Less(b) {
                return b
            }
            return a
        }

        fn Bad() Tag {
            a := Tag{Id: 1}
            b := Tag{Id: 2}
            return Max(a, b)
        }
    "#
    );
}

#[test]
fn diag_missing_interface_method_and_assoc() {
    snapshot_diag!(
        "diag_missing_interface_method_and_assoc",
        r#"
        package main

        type Metric interface {
            type Unit
            fn Measure(*self) Self.Unit
        }

        type Meter struct {
            N int
        }

        impl Metric for Meter {
        }
    "#
    );
}

#[test]
fn diag_non_object_safe_interface_value() {
    snapshot_diag!(
        "diag_non_object_safe_interface_value",
        r#"
        package main

        type Ord interface {
            fn Less(*self, other Self) bool
        }

        type Metric interface {
            type Unit
            fn Measure(*self) Self.Unit
        }

        fn BadOrd(a Ord) bool {
            return true
        }

        fn BadMetric(m Metric) int {
            return 0
        }
    "#
    );
}

#[test]
fn diag_conflicting_interface_impls() {
    snapshot_diag!(
        "diag_conflicting_interface_impls",
        r#"
        package main

        type Area interface {
            fn Area(*self) int
        }

        type Circle struct {
            R int
        }

        impl Area for Circle {
            fn Area(*self) int {
                return self.R * self.R
            }
        }

        impl Area for Circle {
            fn Area(*self) int {
                return self.R
            }
        }
    "#
    );
}

#[test]
fn mir_generic_mono_and_vtable_dispatch() {
    snapshot_mir!(
        "mir_generic_mono_and_vtable_dispatch",
        r#"
        package main

        type Area interface {
            fn Area(*self) int
        }

        type Square struct {
            Side int
        }

        impl Area for Square {
            fn Area(*self) int {
                return self.Side * self.Side
            }
        }

        fn Id[T](x T) T {
            return x
        }

        fn Measure(s Area) int {
            return s.Area()
        }

        fn Main() int {
            sq := Square{Side: Id(6)}
            return Measure(sq)
        }
    "#
    );
}

#[test]
fn clif_vtable_dynamic_dispatch() {
    snapshot_clif!(
        "clif_vtable_dynamic_dispatch",
        r#"
        package main

        type Area interface {
            fn Area(*self) int
        }

        type Square struct {
            Side int
        }

        impl Area for Square {
            fn Area(*self) int {
                return self.Side * self.Side
            }
        }

        fn Measure(s Area) int {
            return s.Area()
        }

        fn Run() int {
            sq := Square{Side: 5}
            return Measure(sq)
        }
    "#
    );
}

#[test]
fn exec_generic_functions_structs_enums_and_impls() {
    let prog = jit!(
        r#"
        package main

        type Point struct {
            X int
            Y int
        }

        type Box[T] struct {
            Val T
        }

        impl[T] Box[T] {
            fn New(v T) Box[T] {
                return Box[T]{Val: v}
            }

            fn Get(*self) T {
                return self.Val
            }

            fn Set(*self, v T) {
                self.Val = v
            }
        }

        type Either[A, B] enum {
            Left(A)
            Right(B)
        }

        fn Id[T](x T) T {
            return x
        }

        fn MakeRight(flag bool) Either[int, bool] {
            return Either.Right(flag)
        }

        fn EvalEither(e Either[int, bool]) int {
            match e {
                Either.Left(n) => {
                    return n * 10
                }
                Either.Right(b) => {
                    if b {
                        return 7
                    }
                    return 3
                }
            }
        }

        fn RunAll() int {
            a := Id[int](10)
            b := Id(5)

            bi := Box[int].New(a + b)
            bi.Set(bi.Get() + 5)

            bp := Box.New(Point{X: 3, Y: 4})
            p := bp.Get()

            e1 := Either[int, bool].Left(2)
            e2 := MakeRight(true)

            return bi.Get() + p.X + p.Y + EvalEither(e1) + EvalEither(e2)
        }
    "#
    );

    // bi.Get()=20, p.X=3, p.Y=4, EvalEither(Left(2))=20, EvalEither(Right(true))=7 -> 54
    assert_eq!(prog.call_i64("RunAll"), 54);
}

#[test]
fn exec_bounded_generics_and_associated_types() {
    let prog = jit!(
        r#"
        package main

        type Ord interface {
            fn Less(*self, other Self) bool
        }

        type Score struct {
            Points int
            Bonus  int
        }

        impl Ord for int {
            fn Less(*self, other int) bool {
                return *self < other
            }
        }

        impl Ord for Score {
            fn Less(*self, other Score) bool {
                return self.Points + self.Bonus < other.Points + other.Bonus
            }
        }

        fn Max[T Ord](a T, b T) T {
            if a.Less(b) {
                return b
            }
            return a
        }

        type Metric interface {
            type Unit
            fn Measure(*self) Self.Unit
        }

        type Rect struct {
            W int
            H int
        }

        impl Metric for Rect {
            type Unit = int
            fn Measure(*self) int {
                return self.W * self.H
            }
        }

        type Flag struct {
            On bool
        }

        impl Metric for Flag {
            type Unit = bool
            fn Measure(*self) bool {
                return self.On
            }
        }

        fn ReadMetric[T Metric](m *T) T.Unit {
            return m.Measure()
        }

        fn TestMaxInt(a int, b int) int {
            return Max(a, b)
        }

        fn TestMaxScore() int {
            s1 := Score{Points: 10, Bonus: 5}
            s2 := Score{Points: 12, Bonus: 8}
            best := Max(s1, s2)
            return best.Points + best.Bonus
        }

        fn TestAssoc() int {
            r := Rect{W: 6, H: 7}
            f := Flag{On: true}
            area := ReadMetric(&r)
            if ReadMetric(&f) {
                return area + 1
            }
            return area
        }
    "#
    );

    assert_eq!(prog.call_i64_2("TestMaxInt", 17, 42), 42);
    assert_eq!(prog.call_i64_2("TestMaxInt", 99, 12), 99);
    assert_eq!(prog.call_i64("TestMaxScore"), 20);
    assert_eq!(prog.call_i64("TestAssoc"), 43);
}

#[test]
fn exec_interface_default_methods_inherited_and_overridden() {
    let prog = jit!(
        r#"
        package main

        type Scorer interface {
            fn Base(*self) int
            fn Total(*self) int {
                return self.Base() * 2 + 1
            }
        }

        type Basic struct {
            N int
        }

        impl Scorer for Basic {
            fn Base(*self) int {
                return self.N
            }
        }

        type Bonus struct {
            N int
        }

        impl Scorer for Bonus {
            fn Base(*self) int {
                return self.N
            }
            fn Total(*self) int {
                return self.N * 10
            }
        }

        fn EvalStatic[T Scorer](x *T) int {
            return x.Total()
        }

        fn EvalDyn(s Scorer) int {
            return s.Total()
        }

        fn Run() int {
            a := Basic{N: 5}
            b := Bonus{N: 5}
            // Direct: a.Total() = 11, b.Total() = 50
            // Static generic: 11 + 50
            // Dynamic vtable: 11 + 50
            return a.Total() + b.Total() + EvalStatic(&a) + EvalStatic(&b) + EvalDyn(a) + EvalDyn(b)
        }
    "#
    );

    assert_eq!(prog.call_i64("Run"), (11 + 50) * 3);
}

#[test]
fn exec_dynamic_dispatch_fat_pointer_no_dyn() {
    let prog = jit!(
        r#"
        package main

        type Shape interface {
            fn Area(*self) int
            fn Scale(*self, k int)
            fn ScaledArea(*self, k int) int {
                self.Scale(k)
                return self.Area()
            }
        }

        type Square struct {
            Side int
        }

        impl Shape for Square {
            fn Area(*self) int {
                return self.Side * self.Side
            }
            fn Scale(*self, k int) {
                self.Side = self.Side * k
            }
        }

        type Rect struct {
            W int
            H int
        }

        impl Shape for Rect {
            fn Area(*self) int {
                return self.W * self.H
            }
            fn Scale(*self, k int) {
                self.W = self.W * k
                self.H = self.H * k
            }
        }

        // Primitives can also implement interfaces and coerce to dynamic fat pointers!
        impl Shape for int {
            fn Area(*self) int {
                return *self
            }
            fn Scale(*self, k int) {
                *self = *self * k
            }
        }

        fn Measure(s Shape) int {
            return s.Area()
        }

        fn MutateAndMeasure(s Shape, k int) int {
            return s.ScaledArea(k)
        }

        // Generic-to-dynamic erasure!
        fn Erase[T Shape](x T) Shape {
            return x
        }

        // Returning different concrete types as the same interface fat pointer!
        fn MakeShape(kind int) Shape {
            if kind == 0 {
                return Square{Side: 4}
            }
            if kind == 1 {
                return Rect{W: 3, H: 5}
            }
            return 11
        }

        fn TestValueBoxingDoesNotMutateCaller() int {
            sq := Square{Side: 3}
            scaled := MutateAndMeasure(sq, 2)
            // Value coercion boxed a copy, so caller's `sq.Side` is still 3 (area 9),
            // while `scaled` is 6*6 = 36!
            return scaled * 100 + sq.Area()
        }

        fn TestPointerCoercionMutatesCaller() int {
            sq := Square{Side: 3}
            scaled := MutateAndMeasure(&sq, 2)
            // Pointer coercion passed `&sq` directly, so `sq.Side` is now 6 (area 36)!
            return scaled * 100 + sq.Area()
        }

        fn TestPolymorphicReturnAndPrimitives() int {
            s0 := MakeShape(0)
            s1 := MakeShape(1)
            s2 := MakeShape(2)
            s3 := Erase(Rect{W: 2, H: 9})
            return Measure(s0) + Measure(s1) + Measure(s2) + Measure(s3)
        }
    "#
    );

    assert_eq!(prog.call_i64("TestValueBoxingDoesNotMutateCaller"), 3609);
    assert_eq!(prog.call_i64("TestPointerCoercionMutatesCaller"), 3636);
    // 16 + 15 + 11 + 18 = 60
    assert_eq!(prog.call_i64("TestPolymorphicReturnAndPrimitives"), 60);
}

#[test]
fn aot_emits_valid_object_for_generics_and_vtables() {
    let bytes = compile_aot_object!(
        r#"
        package main

        type Area interface {
            fn Area(*self) int
            fn Double(*self) int {
                return self.Area() * 2
            }
        }

        type Box[T] struct {
            Val T
        }

        impl Area for Box[int] {
            fn Area(*self) int {
                return self.Val
            }
        }

        fn Read(a Area) int {
            return a.Double()
        }

        fn main() int {
            b := Box[int]{Val: 21}
            return Read(b)
        }
    "#
    );

    assert!(bytes.len() > 64, "object file unexpectedly tiny");
    assert_eq!(
        &bytes[0..4],
        b"\x7fELF",
        "expected ELF object output on Linux"
    );
}
