//! Tier 1 E2E Types, Runtime, AOT/DWARF, FFI & Macros Suite
//! (F8, F9, F17–F19, F24, F36–F42 — 13 features × 5 tests = 65 tests).
//!
//! Every test is opaque-box, requirement-driven, isolated to its feature, and executes
//! strictly in-process (zero binary/process spawning, zero mocks, zero third-party library tests).

use std::collections::BTreeSet;
use std::time::Duration;

use mink_e2e::{
    Architecture, BinaryFormat, ObjectKind, TempDir, assert_aot_links, compile_aot_object,
    compile_aot_object_named, compile_aot_object_packages, gc_stats, indoc, inspect_object,
    link_aot_object_and_inspect, run_f64, run_i64, run_packages_i64, sched_stats, timer_stats,
    wait_for_sched_completed, wait_for_timers_fired,
};

fn expected_host_format() -> BinaryFormat {
    if cfg!(target_os = "macos") {
        BinaryFormat::MachO
    } else if cfg!(target_os = "windows") {
        BinaryFormat::Coff
    } else {
        BinaryFormat::Elf
    }
}

fn expected_host_linked_format() -> BinaryFormat {
    if cfg!(target_os = "macos") {
        BinaryFormat::MachO
    } else if cfg!(target_os = "windows") {
        BinaryFormat::Pe
    } else {
        BinaryFormat::Elf
    }
}

fn expected_host_arch() -> Architecture {
    if cfg!(target_arch = "aarch64") {
        Architecture::Aarch64
    } else {
        Architecture::X86_64
    }
}

// ============================================================================
// F8: Type aliases & nominal newtypes (5 tests)
// ============================================================================

#[test]
fn tier1_f08_transparent_type_alias_primitives_and_composites() {
    let src = indoc! {r#"
        package main

        type Score = int
        type Scores = []Score
        type Record = (string, Score)

        fn AddScore(a Score, b Score) Score {
            return a + b
        }

        fn SumScores(xs Scores) int {
            total := 0
            for _, v := range xs {
                total = AddScore(total, v)
            }
            return total
        }

        fn SumRaw(xs []int) int {
            total := 0
            for _, v := range xs {
                total += v
            }
            return total
        }

        fn RecordNameLen(r Record) int {
            return len(r.0)
        }

        fn Run() int {
            var base int = 10
            var bonus Score = 20
            combined := AddScore(base, bonus)
            var xs Scores = []Score{10, 20, 30}
            var rec Record = ("hello", 5)
            if combined != 30 { return -1 }
            if len(xs) != 3 { return -2 }
            if rec.1 != 5 { return -3 }
            if SumRaw(xs) != 60 { return -4 }
            if SumScores([]int{10, 20, 30}) != 60 { return -5 }
            if RecordNameLen(("hello", 5)) != 5 { return -6 }
            return SumScores(xs) + len(rec.0)
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 65);
}

#[test]
fn tier1_f08_generic_type_alias_instantiation() {
    let src = indoc! {r#"
        package main

        type Box[T] struct {
            Val T
        }

        type IntMap[V] = map[string]V
        type Maybe[T] = Option[T]
        type Wrapped[T] = Box[T]

        fn UnwrapOr(m Maybe[int], fallback int) int {
            match m {
                Some(v) => { return v }
                None => { return fallback }
            }
        }

        fn Run() int {
            var m IntMap[int] = map[string]int{"a": 10, "b": 25}
            aVal := 0
            match m["a"] {
                Some(v) => { aVal = v }
                None => { return 1 }
            }
            match m["missing"] {
                Some(_) => { return 2 }
                None => {}
            }
            var s Maybe[int] = Some(7)
            var n Maybe[int] = None
            if UnwrapOr(s, 0) != 7 { return 3 }
            if UnwrapOr(n, 99) != 99 { return 4 }
            w := Wrapped[string]{Val: "mink"}
            if aVal != 10 || w.Val != "mink" || len(w.Val) != 4 { return 5 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier1_f08_nominal_newtype_explicit_casts_and_distinctness() {
    let src = indoc! {r#"
        package main

        type UserId int
        type OrderId int
        type Tag string

        type Entry struct {
            User UserId
            Order OrderId
            Label Tag
        }

        fn ReadUser(u UserId) int { return int(u) }
        fn ReadOrder(o OrderId) int { return int(o) }
        fn ReadTagLen(t Tag) int { return len(string(t)) }

        fn Run() int {
            u := UserId(42)
            o := OrderId(100)
            t := Tag("vip")
            e := Entry{User: u, Order: o, Label: t}
            ids := []UserId{UserId(1), UserId(2), e.User}
            if len(ids) != 3 || int(ids[0]) != 1 || int(ids[2]) != 42 { return -1 }
            return ReadUser(e.User) + ReadOrder(e.Order) + ReadTagLen(e.Label)
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 145);
}

#[test]
fn tier1_f08_nominal_newtype_operator_inheritance() {
    let src = indoc! {r#"
        package main

        type Meters int
        type Temp f64
        type Mask u32
        type Label string

        fn Run() int {
            dist := Meters(10) + Meters(5) * Meters(2)
            if dist != Meters(20) { return 1 }
            if !(Meters(20) > Meters(10)) { return 2 }

            t := (Temp(1.5) + Temp(2.5)) * Temp(2.0)
            if t != Temp(8.0) { return 3 }

            m1 := Mask(0xF0) | Mask(0x0F)
            if m1 != Mask(0xFF) { return 4 }
            if (m1 & Mask(0x0F)) != Mask(0x0F) { return 5 }
            if (m1 ^ Mask(0x0F)) != Mask(0xF0) { return 6 }

            lbl := Label("hi-") + Label("mink")
            if lbl != Label("hi-mink") { return 7 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier1_f08_nominal_newtype_inherent_and_interface_impls() {
    let src = indoc! {r#"
        package main

        import "std/fmt"

        type Points int

        impl Points {
            fn Bump(*self, d int) {
                *self = Points(int(*self) + d)
            }

            fn Raw(self) int {
                return int(self)
            }
        }

        type Scorer interface {
            fn Score(*self) int
        }

        impl Scorer for Points {
            fn Score(*self) int {
                return int(*self) * 2
            }
        }

        impl fmt.Stringer for Points {
            fn String(self) string {
                return fmt.Sprintf("pts:%d", int(self))
            }
        }

        fn EvalGeneric[T Scorer](x *T) int {
            return x.Score()
        }

        fn EvalDyn(s Scorer) int {
            return s.Score()
        }

        fn Run() int {
            p := Points(10)
            p.Bump(5)
            if p.Raw() != 15 { return 1 }
            if EvalGeneric(&p) != 30 { return 2 }
            if EvalDyn(p) != 30 { return 3 }
            if fmt.Sprintf("%v", p) != "pts:15" { return 4 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

// ============================================================================
// F9: Fixed-size arrays `[N]T` (5 tests)
// ============================================================================

#[test]
fn tier1_f09_array_literals_explicit_inferred_and_repeat() {
    let src = indoc! {r#"
        package main

        fn Run() int {
            a := [3]int{10, 20, 30}
            b := [...]int{1, 2, 3, 4}
            c := [7; 5]
            if len(a) != 3 || cap(a) != 3 { return -1 }
            if len(b) != 4 || cap(b) != 4 { return -2 }
            if len(c) != 5 || cap(c) != 5 { return -3 }
            sum := 0
            for i := 0; i < len(a); i += 1 {
                sum += a[i]
            }
            for i := 0; i < len(b); i += 1 {
                sum += b[i]
            }
            for i := 0; i < len(c); i += 1 {
                sum += c[i]
            }
            return sum
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 105);
}

#[test]
fn tier1_f09_array_indexing_mutation_and_value_copy_semantics() {
    let src = indoc! {r#"
        package main

        fn MutateByVal(a [4]int) int {
            a[0] = 99
            return a[0] + a[3]
        }

        fn MutateByPtr(a *[4]int) {
            (*a)[0] = 50
            (*a)[2] = 75
        }

        fn Run() int {
            arr := [4]int{1, 2, 3, 4}
            valRes := MutateByVal(arr)
            if valRes != 103 { return 1 }
            if arr[0] != 1 || arr[3] != 4 { return 2 }

            MutateByPtr(&arr)
            if arr[0] != 50 || arr[1] != 2 || arr[2] != 75 || arr[3] != 4 { return 3 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier1_f09_array_slicing_and_escape_promotion() {
    let src = indoc! {r#"
        package main

        fn MakeEscapedSlice(base int) []int {
            a := [4]int{base, base + 1, base + 2, base + 3}
            return a[1:3]
        }

        fn Churn() {
            for i := 0; i < 200; i += 1 {
                []int{i, i + 1, i + 2, i + 3}
            }
        }

        fn Run() int {
            arr := [5]int{10, 20, 30, 40, 50}
            sub := arr[1:4]
            head := arr[:2]
            tail := arr[3:]
            if len(sub) != 3 || len(head) != 2 || len(tail) != 2 { return 1 }
            sub[0] = 200
            if arr[1] != 200 || head[1] != 200 { return 2 }
            if tail[0] != 40 || tail[1] != 50 { return 3 }

            escaped := MakeEscapedSlice(10)
            Churn()
            gc()
            gc()
            if len(escaped) != 2 || escaped[0] != 11 || escaped[1] != 12 { return 4 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier1_f09_array_for_range_and_multidimensional() {
    let src = indoc! {r#"
        package main

        fn Run() int {
            arr := [4]int{2, 4, 6, 8}
            weighted := 0
            for i, v := range arr {
                weighted += i * 10 + v
            }
            idxSum := 0
            for i := range arr {
                idxSum += i
            }
            // weighted = (0+2) + (10+4) + (20+6) + (30+8) = 80; idxSum = 6
            if weighted != 80 || idxSum != 6 { return -1 }

            m := [2][3]int{
                [3]int{1, 2, 3},
                [3]int{4, 5, 6},
            }
            m[1][2] = 60
            matSum := 0
            for _, row := range m {
                for _, v := range row {
                    matSum += v
                }
            }
            // 1 + 2 + 3 + 4 + 5 + 60 = 75
            if matSum != 75 { return -2 }
            return weighted + idxSum + matSum
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 161);
}

#[test]
fn tier1_f09_array_of_structs_and_gc_references() {
    let src = indoc! {r#"
        package main

        type Node struct {
            Val int
        }

        type Item struct {
            Tag string
            Ptr *Node
        }

        fn MakeNode(v int) *Node {
            n := Node{Val: v}
            return &n
        }

        fn Run() int {
            items := [3]Item{
                Item{Tag: "aa" + "1", Ptr: MakeNode(10)},
                Item{Tag: "bb" + "22", Ptr: MakeNode(20)},
                Item{Tag: "cc" + "333", Ptr: MakeNode(30)},
            }
            ptrs := [4]*Node{MakeNode(1), MakeNode(2), MakeNode(3), MakeNode(4)}

            for i := 0; i < 250; i += 1 {
                MakeNode(i * 100)
                "garbage-" + "payload"
            }
            gc()
            gc()

            if items[0].Tag != "aa1" || items[1].Tag != "bb22" || items[2].Tag != "cc333" {
                return -1
            }
            total := 0
            for i := 0; i < 3; i += 1 {
                total += items[i].Ptr.Val + len(items[i].Tag)
            }
            for i := 0; i < 4; i += 1 {
                total += ptrs[i].Val
            }
            // (10+3) + (20+4) + (30+5) + (1+2+3+4) = 82
            return total
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 82);
}

// ============================================================================
// F17: Generic methods (5 tests)
// ============================================================================

#[test]
fn tier1_f17_inherent_generic_method_inferred_and_explicit_type_args() {
    let src = indoc! {r#"
        package main

        type Box[T] struct {
            Val T
        }

        impl[T] Box[T] {
            fn Map[U](self, f fn(T) U) Box[U] {
                return Box[U]{Val: f(self.Val)}
            }
        }

        fn Run() int {
            b := Box[int]{Val: 14}
            tripled := b.Map(fn(x int) int { return x * 3 })
            if tripled.Val != 42 { return 1 }

            flag := b.Map[bool](fn(x int) bool { return x > 10 })
            if !flag.Val { return 2 }

            label := b.Map[string](fn(x int) string {
                if x > 10 {
                    return "big"
                }
                return "small"
            })
            if label.Val != "big" { return 3 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier1_f17_generic_method_on_non_generic_struct_and_enum() {
    let src = indoc! {r#"
        package main

        type Svc struct {
            Base int
        }

        impl Svc {
            fn Tag[T](*self, v T) (int, T) {
                return (self.Base, v)
            }
        }

        type Mode enum {
            Fast
            Slow
        }

        impl Mode {
            fn Pick[T](self, a T, b T) T {
                match self {
                    Mode.Fast => { return a }
                    Mode.Slow => { return b }
                }
            }
        }

        fn Run() int {
            svc := Svc{Base: 100}
            p1 := svc.Tag[int](5)
            p2 := svc.Tag("ok")
            m1 := Mode.Fast
            m2 := Mode.Slow
            pickedInt := m1.Pick(10, 20)
            pickedStr := m2.Pick[string]("a", "bc")
            if p1.0 != 100 || p1.1 != 5 { return -1 }
            if p2.0 != 100 || p2.1 != "ok" { return -2 }
            if pickedInt != 10 || pickedStr != "bc" { return -3 }
            return p1.0 + p1.1 + len(p2.1) + pickedInt + len(pickedStr)
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 119);
}

#[test]
fn tier1_f17_generic_method_with_interface_bounds_and_multi_params() {
    let src = indoc! {r#"
        package main

        type Weight interface {
            fn Wt(*self) int
        }

        type Light struct {
            Grams int
        }

        impl Weight for Light {
            fn Wt(*self) int { return self.Grams }
        }

        type Heavy struct {
            Kilos int
        }

        impl Weight for Heavy {
            fn Wt(*self) int { return self.Kilos * 10 }
        }

        type Box[T] struct {
            Val T
        }

        impl[T] Box[T] {
            fn AddWeight[U Weight](*self, u *U) int {
                return u.Wt()
            }

            fn Triple[U, V](self, u U, v V) (T, U, V) {
                return (self.Val, u, v)
            }
        }

        fn Run() int {
            b := Box[int]{Val: 7}
            l := Light{Grams: 3}
            h := Heavy{Kilos: 2}
            w1 := b.AddWeight(&l)
            w2 := b.AddWeight[Heavy](&h)
            t1 := b.Triple[string, bool]("hi", true)
            t2 := b.Triple(10, "mink")
            if !t1.2 { return -1 }
            return w1 + w2 + t1.0 + len(t1.1) + t2.1 + len(t2.2)
        }
    "#};
    // 3 + 20 + 7 + 2 + 10 + 4 = 46
    assert_eq!(run_i64(src, "Run"), 46);
}

#[test]
fn tier1_f17_static_generic_method_on_struct_and_enum() {
    let src = indoc! {r#"
        package main

        type Box[T] struct {
            Val T
        }

        type Factory struct {
            Id int
        }

        impl Factory {
            fn Wrap[T](v T) Box[T] {
                return Box[T]{Val: v}
            }
        }

        type Pair[A] struct {
            First A
        }

        impl[A] Pair[A] {
            fn WithSecond[B](a A, b B) (A, B) {
                return (a, b)
            }
        }

        type Tagged enum {
            Num(int)
            Empty
        }

        impl Tagged {
            fn Make[T](v T, n int) (Tagged, T) {
                return (Tagged.Num(n), v)
            }
        }

        type Maybe[T] enum {
            Just(T)
            Empty
        }

        impl[T] Maybe[T] {
            fn PairWith[U](v T, u U) (Maybe[T], U) {
                return (Maybe[T].Just(v), u)
            }
        }

        fn Run() int {
            bi := Factory.Wrap[int](42)
            bs := Factory.Wrap("mink")
            pr := Pair[int].WithSecond[bool](7, true)
            if !pr.1 { return -1 }

            t1 := Tagged.Make[string]("hi", 10)
            t2 := Tagged.Make(true, 5)
            if !t2.1 { return -2 }

            tSum := 0
            match t1.0 {
                Tagged.Num(n) => { tSum += n }
                Tagged.Empty => { return -3 }
            }
            match t2.0 {
                Tagged.Num(n) => { tSum += n }
                Tagged.Empty => { return -4 }
            }

            mp := Maybe[int].PairWith[string](11, "ok")
            mVal := 0
            match mp.0 {
                Maybe.Just(x) => { mVal = x }
                Maybe.Empty => { return -5 }
            }

            // 42 + 4 + 7 + 15 + 2 + 11 + 2 = 83
            return bi.Val + len(bs.Val) + pr.0 + tSum + len(t1.1) + mVal + len(mp.1)
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 83);
}

#[test]
fn tier1_f17_generic_method_in_interface_and_impl() {
    let src = indoc! {r#"
        package main

        type Mapper interface {
            fn Apply[T](*self, x T, f fn(T) int) int
        }

        type DirectMapper struct {
            Bias int
        }

        impl Mapper for DirectMapper {
            fn Apply[T](*self, x T, f fn(T) int) int {
                return f(x) + self.Bias
            }
        }

        type DoubleMapper struct {
            Factor int
        }

        impl Mapper for DoubleMapper {
            fn Apply[T](*self, x T, f fn(T) int) int {
                return f(x) * self.Factor
            }
        }

        fn RunWith[M Mapper](m *M) int {
            a := m.Apply[int](10, fn(v int) int { return v + 1 })
            b := m.Apply("mink", fn(s string) int { return len(s) })
            return a + b
        }

        fn Run() int {
            d1 := DirectMapper{Bias: 1}
            d2 := DoubleMapper{Factor: 2}
            // d1: (11+1) + (4+1) = 17; d2: (11*2) + (4*2) = 30
            return RunWith(&d1) + RunWith(&d2)
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 47);
}

// ============================================================================
// F18: Interface embedding / superinterfaces (5 tests)
// ============================================================================

#[test]
fn tier1_f18_single_and_multi_superinterface_embedding() {
    let src = indoc! {r#"
        package main

        type Reader interface {
            fn Read(*self) int
        }

        type Writer interface {
            fn Write(*self, v int)
        }

        type ReadWriter interface {
            Reader
            Writer
            fn Flush(*self) int
        }

        type Buffer struct {
            Cur int
            Flushes int
        }

        impl Reader for Buffer {
            fn Read(*self) int { return self.Cur }
        }

        impl Writer for Buffer {
            fn Write(*self, v int) { self.Cur += v }
        }

        impl ReadWriter for Buffer {
            fn Flush(*self) int {
                self.Flushes += 1
                return self.Cur + self.Flushes
            }
        }

        fn Pump[T ReadWriter](rw *T, x int) int {
            rw.Write(x)
            first := rw.Read()
            flushed := rw.Flush()
            return first + flushed
        }

        fn Run() int {
            buf := Buffer{Cur: 10, Flushes: 0}
            // Write(15) -> Cur=25; Read()=25; Flush() -> Flushes=1, returns 26; 25+26 = 51
            return Pump(&buf, 15)
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 51);
}

#[test]
fn tier1_f18_superinterface_dynamic_dispatch_and_upcasting() {
    let src = indoc! {r#"
        package main

        type Reader interface {
            fn Read(*self) int
        }

        type Writer interface {
            fn Write(*self, v int)
        }

        type ReadWriter interface {
            Reader
            Writer
            fn Flush(*self) int
        }

        type MemBuf struct {
            Val int
        }

        impl Reader for MemBuf {
            fn Read(*self) int { return self.Val }
        }

        impl Writer for MemBuf {
            fn Write(*self, v int) { self.Val += v }
        }

        impl ReadWriter for MemBuf {
            fn Flush(*self) int { return self.Val * 2 }
        }

        type OffsetBuf struct {
            Val int
            Off int
        }

        impl Reader for OffsetBuf {
            fn Read(*self) int { return self.Val + self.Off }
        }

        impl Writer for OffsetBuf {
            fn Write(*self, v int) { self.Val += v }
        }

        impl ReadWriter for OffsetBuf {
            fn Flush(*self) int { return self.Val + self.Off * 2 }
        }

        fn UseReader(r Reader) int {
            return r.Read()
        }

        fn UseWriter(w Writer, v int) {
            w.Write(v)
        }

        fn UseBoth(rw ReadWriter) int {
            UseWriter(rw, 15)
            var r Reader = rw
            return UseReader(rw) + r.Read() + rw.Flush()
        }

        fn Run() int {
            m := MemBuf{Val: 5}
            o := OffsetBuf{Val: 10, Off: 3}
            // m: Val=20 -> 20 + 20 + 40 = 80
            // o: Val=25, Off=3 -> 28 + 28 + 31 = 87
            return UseBoth(&m) + UseBoth(&o)
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 167);
}

#[test]
fn tier1_f18_transitive_multi_level_and_diamond_embedding() {
    let src = indoc! {r#"
        package main

        type Base interface {
            fn Id(*self) int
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

        type Node struct {
            Tag int
        }

        impl Base for Node {
            fn Id(*self) int { return self.Tag }
        }

        impl Left for Node {
            fn L(*self) int { return self.Tag + 10 }
        }

        impl Right for Node {
            fn R(*self) int { return self.Tag + 20 }
        }

        impl Diamond for Node {
            fn D(*self) int { return self.Tag + 30 }
        }

        fn ReadBase(b Base) int { return b.Id() }
        fn ReadLeft(l Left) int { return ReadBase(l) + l.L() }
        fn ReadRight(r Right) int { return ReadBase(r) + r.R() }

        fn RunGeneric[T Diamond](x *T) int {
            return x.Id() + x.L() + x.R() + x.D()
        }

        fn RunDyn(d Diamond) int {
            return ReadBase(d) + ReadLeft(d) + ReadRight(d) + d.D()
        }

        fn Run() int {
            n := Node{Tag: 5}
            // Generic: 5 + 15 + 25 + 35 = 80
            // Dyn: 5 + (5+15) + (5+25) + 35 = 90
            return RunGeneric(&n) + RunDyn(&n)
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 170);
}

#[test]
fn tier1_f18_embedded_interface_default_methods_and_override() {
    let src = indoc! {r#"
        package main

        type Measurable interface {
            fn Raw(*self) int
            fn Doubled(*self) int {
                return self.Raw() * 2
            }
        }

        type LabeledMeasurable interface {
            Measurable
            fn Tag(*self) int
            fn Combined(*self) int {
                return self.Doubled() + self.Tag()
            }
        }

        type Standard struct {
            Base int
            Code int
        }

        impl Measurable for Standard {
            fn Raw(*self) int { return self.Base }
        }

        impl LabeledMeasurable for Standard {
            fn Tag(*self) int { return self.Code }
        }

        type Boosted struct {
            Base int
            Code int
        }

        impl Measurable for Boosted {
            fn Raw(*self) int { return self.Base }
            fn Doubled(*self) int { return self.Raw() * 3 }
        }

        impl LabeledMeasurable for Boosted {
            fn Tag(*self) int { return self.Code }
        }

        fn EvalGen[T LabeledMeasurable](x *T) int {
            return x.Combined()
        }

        fn EvalBase(m Measurable) int {
            return m.Doubled()
        }

        fn EvalDyn(lm LabeledMeasurable) int {
            return lm.Combined() + EvalBase(lm)
        }

        fn Run() int {
            s := Standard{Base: 10, Code: 4}
            b := Boosted{Base: 10, Code: 4}
            // s: Doubled=20, Combined=24; EvalGen=24, EvalDyn=24+20=44 -> 68
            // b: Doubled=30, Combined=34; EvalGen=34, EvalDyn=34+30=64 -> 98
            if s.Combined() != 24 || b.Combined() != 34 { return -1 }
            return EvalGen(&s) + EvalDyn(&s) + EvalGen(&b) + EvalDyn(&b)
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 166);
}

#[test]
fn tier1_f18_static_interface_method_dispatch() {
    let src = indoc! {r#"
        package main

        type Defaultable interface {
            fn Default() Self
        }

        type Tagged interface {
            fn KindId() int
            fn Value(*self) int
        }

        type Alpha struct {
            V int
        }

        impl Defaultable for Alpha {
            fn Default() Alpha { return Alpha{V: 11} }
        }

        impl Tagged for Alpha {
            fn KindId() int { return 1 }
            fn Value(*self) int { return self.V }
        }

        type Beta struct {
            V int
        }

        impl Defaultable for Beta {
            fn Default() Beta { return Beta{V: 22} }
        }

        impl Tagged for Beta {
            fn KindId() int { return 2 }
            fn Value(*self) int { return self.V }
        }

        fn MakeTwo[T Defaultable]() (T, T) {
            return (T.Default(), T.Default())
        }

        fn Inspect[T Tagged](x *T) int {
            return T.KindId() * 100 + x.Value()
        }

        fn Run() int {
            pairA := MakeTwo[Alpha]()
            pairB := MakeTwo[Beta]()
            a0 := pairA.0
            a1 := pairA.1
            b0 := pairB.0
            b1 := pairB.1
            // Inspect(&a0)=111, Inspect(&b0)=222, Alpha.KindId()=1, Beta.KindId()=2, a1.V=11, b1.V=22
            return Inspect(&a0) + Inspect(&b0) + Alpha.KindId() + Beta.KindId() + a1.V + b1.V
        }
    "#};
    // 111 + 222 + 1 + 2 + 11 + 22 = 369
    assert_eq!(run_i64(src, "Run"), 369);
}

// ============================================================================
// F19: Multiple trait bounds (5 tests)
// ============================================================================

#[test]
fn tier1_f19_multi_bound_generic_function() {
    let src = indoc! {r#"
        package main

        type Named interface {
            fn Name(*self) string
        }

        type Scored interface {
            fn Score(*self) int
        }

        type Player struct {
            Handle string
            Pts int
        }

        impl Named for Player {
            fn Name(*self) string { return self.Handle }
        }

        impl Scored for Player {
            fn Score(*self) int { return self.Pts }
        }

        type Team struct {
            Title string
            Wins int
        }

        impl Named for Team {
            fn Name(*self) string { return self.Title }
        }

        impl Scored for Team {
            fn Score(*self) int { return self.Wins * 10 }
        }

        fn ScoreAndName[T Named + Scored](x *T) int {
            return len(x.Name()) + x.Score()
        }

        fn Run() int {
            p := Player{Handle: "ada", Pts: 20}
            t := Team{Title: "minks", Wins: 4}
            // (3 + 20) + (5 + 40) = 68
            return ScoreAndName(&p) + ScoreAndName(&t)
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 68);
}

#[test]
fn tier1_f19_three_bounds_and_multiple_type_params() {
    let src = indoc! {r#"
        package main

        type Named interface {
            fn Name(*self) string
        }

        type Scored interface {
            fn Score(*self) int
        }

        type Resettable interface {
            fn Reset(*self)
        }

        type Counter struct {
            Tag string
            Val int
        }

        impl Named for Counter {
            fn Name(*self) string { return self.Tag }
        }

        impl Scored for Counter {
            fn Score(*self) int { return self.Val }
        }

        impl Resettable for Counter {
            fn Reset(*self) { self.Val = 0 }
        }

        type Badge struct {
            Label string
            Rank int
        }

        impl Named for Badge {
            fn Name(*self) string { return self.Label }
        }

        impl Scored for Badge {
            fn Score(*self) int { return self.Rank }
        }

        fn Combine[A Named + Scored + Resettable, B Named + Scored](a *A, b *B) int {
            before := len(a.Name()) + a.Score() + len(b.Name()) + b.Score()
            a.Reset()
            after := a.Score()
            return before * 10 + after
        }

        fn Run() int {
            c := Counter{Tag: "hits", Val: 15}
            b := Badge{Label: "gold", Rank: 5}
            // before = 4 + 15 + 4 + 5 = 28; after = 0 -> 280
            res := Combine(&c, &b)
            if c.Val != 0 { return -1 }
            return res
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 280);
}

#[test]
fn tier1_f19_diamond_and_duplicate_bounds_no_ambiguity() {
    let src = indoc! {r#"
        package main

        type Base interface {
            fn BaseVal(*self) int
        }

        type Left interface {
            Base
            fn L(*self) int
        }

        type Right interface {
            Base
            fn R(*self) int
        }

        type Item struct {
            N int
        }

        impl Base for Item {
            fn BaseVal(*self) int { return self.N }
        }

        impl Left for Item {
            fn L(*self) int { return self.N + 1 }
        }

        impl Right for Item {
            fn R(*self) int { return self.N + 2 }
        }

        fn EvalDiamond[T Left + Right](x *T) int {
            return x.BaseVal() + x.L() + x.R()
        }

        fn EvalDup[T Base + Base](x *T) int {
            return x.BaseVal()
        }

        fn Run() int {
            it := Item{N: 10}
            // (10 + 11 + 12) + 10 = 43
            return EvalDiamond(&it) + EvalDup(&it)
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 43);
}

#[test]
fn tier1_f19_multi_bound_on_generic_struct_enum_and_impl() {
    let src = indoc! {r#"
        package main

        type Named interface {
            fn Name(*self) string
        }

        type Scored interface {
            fn Score(*self) int
        }

        type Player struct {
            Handle string
            Pts int
        }

        impl Named for Player {
            fn Name(*self) string { return self.Handle }
        }

        impl Scored for Player {
            fn Score(*self) int { return self.Pts }
        }

        type Holder[T Named + Scored] struct {
            Item T
        }

        impl[T Named + Scored] Holder[T] {
            fn Summary(*self) int {
                return len(self.Item.Name()) + self.Item.Score()
            }
        }

        type Slot[T Named + Scored] enum {
            Full(T)
            Empty
        }

        fn EvalSlot[T Named + Scored](s Slot[T]) int {
            match s {
                Slot.Full(item) => {
                    it := item
                    return len(it.Name()) * 10 + it.Score()
                }
                Slot.Empty => { return 0 }
            }
        }

        fn Run() int {
            h := Holder[Player]{Item: Player{Handle: "mink", Pts: 30}}
            s1 := Slot[Player].Full(Player{Handle: "go", Pts: 7})
            s2 := Slot[Player].Empty
            // h.Summary() = 4 + 30 = 34; EvalSlot(s1) = 20 + 7 = 27; EvalSlot(s2) = 0
            return h.Summary() + EvalSlot(s1) + EvalSlot(s2)
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 61);
}

#[test]
fn tier1_f19_multi_bound_cross_package_and_associated_types() {
    let files = [
        (
            "traits/traits.mink",
            indoc! {r#"
                package traits

                type Producer interface {
                    type Out
                    fn Produce(*self) Self.Out
                }

                type Weight interface {
                    fn Wt(*self) int
                }
            "#},
        ),
        (
            "main.mink",
            indoc! {r#"
                package main

                import "traits"

                type Widget struct {
                    Val int
                    Mass int
                }

                impl traits.Producer for Widget {
                    type Out = int
                    fn Produce(*self) int { return self.Val * 2 }
                }

                impl traits.Weight for Widget {
                    fn Wt(*self) int { return self.Mass }
                }

                fn Extract[T traits.Producer + traits.Weight](x *T) (T.Out, int) {
                    return (x.Produce(), x.Wt())
                }

                fn Run() int {
                    w := Widget{Val: 15, Mass: 12}
                    pair := Extract(&w)
                    return pair.0 + pair.1
                }
            "#},
        ),
    ];
    assert_eq!(run_packages_i64(&files, "Run"), 42);
}

// ============================================================================
// F24: DWARF debug info & `file:line` panic stack traces (5 tests)
// ============================================================================

#[test]
fn tier1_f24_aot_object_contains_valid_dwarf_sections_and_cu() {
    let src = indoc! {r#"
        package main

        fn Compute(x int) int {
            return x * 2 + 1
        }

        fn main() int {
            return Compute(20) - 41
        }
    "#};
    let obj = compile_aot_object_named("dwarf_cu.mink", src);
    let info = inspect_object(&obj);

    assert!(info.has_dwarf_info, "expected non-empty .debug_info");
    assert!(info.has_dwarf_abbrev, "expected non-empty .debug_abbrev");
    assert!(info.has_dwarf_line, "expected non-empty .debug_line");
    assert!(
        info.dwarf_unit_count >= 1,
        "expected >= 1 DWARF compile unit, got {}",
        info.dwarf_unit_count
    );
    assert!(
        info.dwarf_cu_names
            .iter()
            .any(|name| name.contains("dwarf_cu.mink")),
        "expected CU DW_AT_name containing `dwarf_cu.mink`, got {:?}",
        info.dwarf_cu_names
    );
}

#[test]
fn tier1_f24_dwarf_subprogram_dies_match_mink_functions() {
    let src = indoc! {r#"
        package main

        fn Add(a int, b int) int {
            return a + b
        }

        fn Scale(x int, k int) int {
            return x * k
        }

        fn main() int {
            return Add(Scale(3, 4), 5) - 17
        }
    "#};
    let obj = compile_aot_object_named("subprograms.mink", src);
    let info = inspect_object(&obj);

    assert!(info.has_dwarf_info, "expected non-empty .debug_info");
    for expected_fn in ["Add", "Scale", "main"] {
        assert!(
            info.dwarf_subprograms.iter().any(|name| {
                name == expected_fn
                    || name == &format!("mink_fn_{expected_fn}")
                    || name.ends_with(&format!("::{expected_fn}"))
                    || name.ends_with(&format!(".{expected_fn}"))
            }),
            "missing DW_TAG_subprogram for `{expected_fn}`; found {:?}",
            info.dwarf_subprograms
        );
    }
}

#[test]
fn tier1_f24_dwarf_line_program_maps_instructions_to_source_lines() {
    let src = indoc! {r#"
        package main

        fn Compute(n int) int {
            acc := 0
            i := 0
            for i < n {
                acc += i * 2
                i += 1
            }
            if acc > 10 {
                acc += 1
            }
            return acc
        }

        fn main() int {
            v := Compute(5)
            return v - 21
        }
    "#};
    let total_lines = src.lines().count() as u64;
    let obj = compile_aot_object_named("line_map.mink", src);
    let info = inspect_object(&obj);

    assert!(info.has_dwarf_line, "expected non-empty .debug_line");
    let matching_lines: BTreeSet<u64> = info
        .dwarf_line_entries
        .iter()
        .filter(|(file, line)| {
            *line >= 1
                && *line <= total_lines
                && file
                    .as_deref()
                    .is_some_and(|name| name.contains("line_map.mink"))
        })
        .map(|(_, line)| *line)
        .collect();

    assert!(
        matching_lines.len() >= 3,
        "expected >= 3 distinct source lines mapped to `line_map.mink` (1..={total_lines}), got {:?} (all entries: {:?})",
        matching_lines,
        info.dwarf_line_entries
    );
}

#[test]
fn tier1_f24_aot_object_has_valid_eh_frame_unwind_info() {
    let src = indoc! {r#"
        package main

        fn Leaf(x int) int {
            return x + 1
        }

        fn Middle(x int) int {
            acc := 0
            defer fn() { acc += 1 }()
            return Leaf(x) + acc
        }

        fn main() int {
            return Middle(40) - 41
        }
    "#};
    let obj = compile_aot_object_named("unwind.mink", src);
    let info = inspect_object(&obj);

    if info.format != BinaryFormat::MachO {
        assert!(info.has_eh_frame, "expected .eh_frame on non-Mach-O target");
        assert!(
            info.eh_frame_cie_count >= 1,
            "expected >= 1 CIE in .eh_frame, got {}",
            info.eh_frame_cie_count
        );
        assert!(
            info.eh_frame_fde_count >= 2,
            "expected >= 2 FDEs in .eh_frame, got {}",
            info.eh_frame_fde_count
        );
    } else {
        assert!(
            info.text_size > 0,
            "expected non-empty text section on Mach-O target"
        );
        assert!(
            !info.has_eh_frame,
            "expected .eh_frame unwind info to be disabled on Mach-O per PROJECT.md:196"
        );
    }
}

#[test]
fn tier1_f24_panic_unwind_across_deep_frames_and_goroutines_preserves_message() {
    let files = [
        (
            "deep/deep.mink",
            indoc! {r#"
                package deep

                fn Layer3(log *string) {
                    defer fn() { *log += "3" }()
                    panic("deep-trace-msg")
                }

                fn Layer2(log *string) {
                    defer fn() { *log += "2" }()
                    Layer3(log)
                }

                fn Layer1(log *string) {
                    defer fn() { *log += "1" }()
                    Layer2(log)
                }
            "#},
        ),
        (
            "main.mink",
            indoc! {r#"
                package main

                import "deep"

                fn CatchCrossPkg() int {
                    log := ""
                    msg := ""
                    fn() {
                        defer fn() {
                            match recover() {
                                Some(m) => { msg = m }
                                None => {}
                            }
                        }()
                        deep.Layer1(&log)
                    }()
                    if log != "321" { return 1 }
                    if msg != "deep-trace-msg" { return 2 }
                    return 0
                }

                fn CatchInGoroutine() int {
                    ch := make(chan string, 1)
                    go fn() {
                        defer fn() {
                            match recover() {
                                Some(m) => { ch <- m }
                                None => { ch <- "none" }
                            }
                        }()
                        panic("goroutine-trace-msg")
                    }()
                    match <-ch {
                        Some(m) => {
                            if m != "goroutine-trace-msg" { return 3 }
                            return 0
                        }
                        None => { return 4 }
                    }
                }

                fn Run() int {
                    r1 := CatchCrossPkg()
                    if r1 != 0 { return r1 }
                    return CatchInGoroutine()
                }
            "#},
        ),
    ];
    assert_eq!(run_packages_i64(&files, "Run"), 0);
}

// ============================================================================
// F36: Multi-arch / cross-platform runtime (5 tests)
// ============================================================================

#[test]
fn tier1_f36_context_switch_preserves_callee_saved_int_and_float_regs() {
    let src = indoc! {r#"
        package main

        fn Worker(id int, ping chan int, pong chan int, done chan int) {
            i1 := id + 1
            i2 := id + 2
            i3 := id + 3
            i4 := id + 4
            i5 := id + 5
            i6 := id + 6
            var f1 f64 = f64(id) + 0.25
            var f2 f64 = f64(id) + 0.50
            var f3 f64 = f64(id) + 0.75
            var f4 f64 = f64(id) + 1.50

            for step := 0; step < 20; step += 1 {
                ping <- step
                <-pong
            }

            intSum := i1 + i2 + i3 + i4 + i5 + i6
            fltSum := int((f1 + f2 + f3 + f4) * 4.0)
            done <- intSum + fltSum
        }

        fn Echo(ping chan int, pong chan int) {
            for step := 0; step < 20; step += 1 {
                match <-ping {
                    Some(v) => { pong <- v }
                    None => { return }
                }
            }
        }

        fn Run() int {
            done := make(chan int, 8)
            for id := 0; id < 8; id += 1 {
                ping := make(chan int)
                pong := make(chan int)
                go Echo(ping, pong)
                go Worker(id, ping, pong, done)
            }
            total := 0
            for i := 0; i < 8; i += 1 {
                match <-done {
                    Some(v) => { total += v }
                    None => { return -1 }
                }
            }
            return total
        }
    "#};
    // Per id in 0..8:
    // intSum = 6*id + 21
    // fltSum = (4*id + 3.0) * 4 = 16*id + 12
    // per worker = 22*id + 33
    // sum_{id=0..7} (22*id + 33) = 22*28 + 33*8 = 616 + 264 = 880
    assert_eq!(run_i64(src, "Run"), 880);
}

#[test]
fn tier1_f36_panic_recover_preserves_registers_across_longjmp_on_goroutine() {
    let src = indoc! {r#"
        package main

        fn Run() int {
            ch := make(chan int, 1)
            go fn() {
                a := 10
                b := 20
                c := 30
                d := 40
                e := 50
                f := 60
                var x f64 = 1.5
                var y f64 = 2.5
                var z f64 = 3.0
                caught := false
                fn() {
                    defer fn() {
                        match recover() {
                            Some(m) => {
                                if m == "boom" {
                                    caught = true
                                }
                            }
                            None => {}
                        }
                    }()
                    panic("boom")
                }()
                if !caught {
                    ch <- -1
                    return
                }
                ch <- a + b + c + d + e + f + int((x + y + z) * 10.0)
            }()
            match <-ch {
                Some(v) => { return v }
                None => { return -2 }
            }
        }
    "#};
    // 10+20+30+40+50+60 + 70 = 280
    assert_eq!(run_i64(src, "Run"), 280);
}

#[test]
fn tier1_f36_nested_repanic_and_multiple_goroutine_concurrent_panics() {
    let src = indoc! {r#"
        package main

        import "std/fmt"

        fn Worker(id int, out chan int) {
            expected := fmt.Sprintf("outer:inner-%d", id)
            got := ""
            fn() {
                defer fn() {
                    match recover() {
                        Some(m) => { got = m }
                        None => {}
                    }
                }()
                fn() {
                    defer fn() {
                        match recover() {
                            Some(inner) => { panic("outer:" + inner) }
                            None => {}
                        }
                    }()
                    panic(fmt.Sprintf("inner-%d", id))
                }()
            }()
            if got == expected {
                out <- 1
            } else {
                out <- 0
            }
        }

        fn Run() int {
            out := make(chan int, 16)
            for i := 0; i < 16; i += 1 {
                go Worker(i, out)
            }
            passed := 0
            for i := 0; i < 16; i += 1 {
                match <-out {
                    Some(v) => { passed += v }
                    None => { return -1 }
                }
            }
            return passed
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 16);
}

#[test]
fn tier1_f36_native_aot_object_matches_host_arch_and_format() {
    let src = indoc! {r#"
        package main

        fn Compute(x f64) int {
            ch := make(chan int, 1)
            go fn() {
                defer fn() {
                    recover()
                }()
                ch <- int(x * 2.0)
            }()
            match <-ch {
                Some(v) => { return v }
                None => { return 0 }
            }
        }

        fn main() int {
            return Compute(21.0) - 42
        }
    "#};
    let obj = compile_aot_object(src);
    let info = inspect_object(&obj);

    assert!(info.is_64);
    assert_eq!(info.kind, ObjectKind::Relocatable);
    assert_eq!(info.format, expected_host_format());
    assert_eq!(info.architecture, expected_host_arch());
    assert!(info.has_defined_symbol("main"));
    assert!(info.has_defined_symbol("mink_fn_main"));
}

#[test]
fn tier1_f36_aot_links_multi_feature_runtime_binary_cleanly() {
    let src = indoc! {r#"
        package main

        import "std/fmt"

        fn main() int {
            ch := make(chan int, 1)
            go fn() {
                defer fn() {
                    recover()
                }()
                var f f64 = 2.5
                ch <- int(f * 4.0)
            }()
            res := 0
            select {
                v := <-ch => {
                    match v {
                        Some(n) => { res = n }
                        None => { res = -1 }
                    }
                }
            }
            fmt.Println("res", res)
            return res - 10
        }
    "#};
    let linked = assert_aot_links(src);

    assert!(linked.is_executable_mode);
    assert!(linked.size_bytes > 0);
    assert!(linked.object_info.is_64);
    assert_eq!(linked.object_info.format, expected_host_linked_format());
    assert_eq!(linked.object_info.architecture, expected_host_arch());
    assert!(matches!(
        linked.object_info.kind,
        ObjectKind::Executable | ObjectKind::Dynamic
    ));
}

// ============================================================================
// F37: Guarded stacks, netpoller & syscall handoff (5 tests)
// ============================================================================

#[test]
fn tier1_f37_goroutine_deep_recursion_and_large_stack_frames() {
    let src = indoc! {r#"
        package main

        type FramePad struct {
            A int
            B int
            C int
            D int
            E int
            F int
            G int
            H int
        }

        fn SumDeep(n int) int {
            pad := FramePad{
                A: n,
                B: n + 1,
                C: n + 2,
                D: n + 3,
                E: n + 4,
                F: n + 5,
                G: n + 6,
                H: n + 7,
            }
            if n <= 0 {
                return pad.A
            }
            return pad.A + SumDeep(n - 1)
        }

        fn Run() int {
            ch := make(chan int, 4)
            for i := 0; i < 4; i += 1 {
                go fn() {
                    ch <- SumDeep(400)
                }()
            }
            total := 0
            for i := 0; i < 4; i += 1 {
                match <-ch {
                    Some(v) => { total += v }
                    None => { return -1 }
                }
            }
            return total
        }
    "#};
    // 4 * (400 * 401 / 2) = 4 * 80200 = 320800
    assert_eq!(run_i64(src, "Run"), 320_800);
}

#[test]
fn tier1_f37_stack_pool_reuse_across_many_short_lived_goroutines() {
    let src = indoc! {r#"
        package main

        fn RecSum(n int) int {
            if n <= 0 {
                return 0
            }
            return n + RecSum(n - 1)
        }

        fn Run() int {
            total := 0
            for batch := 0; batch < 10; batch += 1 {
                ch := make(chan int, 20)
                for i := 0; i < 20; i += 1 {
                    idx := i
                    go fn() {
                        xs := []int{idx, idx + 1, idx + 2}
                        ch <- RecSum(8) + len(xs)
                    }()
                }
                for i := 0; i < 20; i += 1 {
                    match <-ch {
                        Some(v) => { total += v }
                        None => { return -1 }
                    }
                }
            }
            return total
        }
    "#};
    let before = sched_stats();
    let total = run_i64(src, "Run");
    let min_completed = before.total_completed + 200;
    let after = wait_for_sched_completed(min_completed, Duration::from_millis(500));

    // Each of 200 goroutines computes RecSum(8) + 3 = 36 + 3 = 39; 200 * 39 = 7800
    assert_eq!(total, 7800);
    assert!(
        after.total_spawned >= before.total_spawned + 200,
        "expected >= 200 spawned goroutines, before={} after={}",
        before.total_spawned,
        after.total_spawned
    );
    assert!(
        after.total_completed >= min_completed,
        "expected >= 200 completed goroutines, before={} after={}",
        before.total_completed,
        after.total_completed
    );
    assert!(after.worker_threads <= after.max_workers);
}

#[test]
fn tier1_f37_concurrent_timers_do_not_starve_compute_goroutines() {
    let src = indoc! {r#"
        package main

        import "std/time"

        fn Run() int {
            timerDone := make(chan int, 24)
            computeDone := make(chan int, 8)

            for i := 0; i < 12; i += 1 {
                go fn() {
                    t := time.After(25)
                    <-t
                    timerDone <- 1
                }()
            }
            for i := 0; i < 12; i += 1 {
                go fn() {
                    time.Sleep(25)
                    timerDone <- 1
                }()
            }
            for i := 0; i < 8; i += 1 {
                id := i
                go fn() {
                    acc := 0
                    for k := 1; k <= 50; k += 1 {
                        acc += k
                    }
                    computeDone <- acc + id
                }()
            }

            total := 0
            for i := 0; i < 8; i += 1 {
                match <-computeDone {
                    Some(v) => { total += v }
                    None => { return -1 }
                }
            }
            for i := 0; i < 24; i += 1 {
                match <-timerDone {
                    Some(v) => { total += v }
                    None => { return -2 }
                }
            }
            return total
        }
    "#};
    let before = timer_stats();
    let total = run_i64(src, "Run");
    let min_fired = before.total_fired + 24;
    let after = wait_for_timers_fired(min_fired, Duration::from_millis(500));

    // 8 * 1275 + (0+1+...+7) + 24 = 10200 + 28 + 24 = 10252
    assert_eq!(total, 10_252);
    assert_eq!(after.wheel_threads, 1);
    assert!(
        after.total_fired >= min_fired,
        "expected >= 24 fired timers, before={} after={}",
        before.total_fired,
        after.total_fired
    );
}

#[test]
fn tier1_f37_concurrent_file_io_and_compute_handoff_liveness() {
    let tmp = TempDir::new().expect("create temp dir for concurrent file I/O");
    let base_dir = tmp
        .path()
        .to_str()
        .expect("UTF-8 temp path")
        .replace('\\', "\\\\")
        .replace('"', "\\\"");

    let src = format!(
        indoc! {r#"
            package main

            import (
                "std/fmt"
                "std/os"
            )

            fn Run() int {{
                baseDir := "{base_dir}"
                done := make(chan int, 12)

                for i := 0; i < 6; i += 1 {{
                    idx := i
                    go fn() {{
                        path := fmt.Sprintf("%s/file_%d.txt", baseDir, idx)
                        payload := fmt.Sprintf("payload-%d-ok", idx)
                        match os.WriteFile(path, payload) {{
                            Ok(_) => {{}}
                            Err(_) => {{
                                done <- 0
                                return
                            }}
                        }}
                        ok := 0
                        match os.ReadFile(path) {{
                            Ok(got) => {{
                                if got == payload {{
                                    ok = 1
                                }}
                            }}
                            Err(_) => {{}}
                        }}
                        os.Remove(path)
                        done <- ok
                    }}()
                }}

                for i := 0; i < 6; i += 1 {{
                    go fn() {{
                        ping := make(chan int, 1)
                        ping <- 1
                        match <-ping {{
                            Some(v) => {{ done <- v }}
                            None => {{ done <- 0 }}
                        }}
                    }}()
                }}

                total := 0
                for i := 0; i < 12; i += 1 {{
                    match <-done {{
                        Some(v) => {{ total += v }}
                        None => {{ return -1 }}
                    }}
                }}
                return total
            }}
        "#},
        base_dir = base_dir
    );

    assert_eq!(run_i64(&src, "Run"), 12);
}

#[test]
fn tier1_f37_concurrent_gc_with_timers_maps_and_channels_stability() {
    let src = indoc! {r#"
        package main

        import (
            "std/fmt"
            "std/time"
        )

        type Node struct {
            Val int
        }

        fn MakeNode(v int) *Node {
            n := Node{Val: v}
            return &n
        }

        fn Run() int {
            out := make(chan int, 12)
            stopGc := make(chan int, 1)

            go fn() {
                for i := 0; i < 6; i += 1 {
                    gc()
                    t := time.After(5)
                    <-t
                }
                stopGc <- 1
            }()

            for w := 0; w < 12; w += 1 {
                id := w
                go fn() {
                    m := map[string]*Node{}
                    relay := make(chan *Node, 4)
                    for k := 1; k <= 4; k += 1 {
                        key := fmt.Sprintf("k-%d-%d", id, k)
                        node := MakeNode(id * 10 + k)
                        m[key] = node
                        relay <- node
                    }
                    t := time.After(5)
                    <-t
                    sum := 0
                    for k := 1; k <= 4; k += 1 {
                        key := fmt.Sprintf("k-%d-%d", id, k)
                        match m[key] {
                            Some(n) => { sum += n.Val }
                            None => { sum -= 10000 }
                        }
                        match <-relay {
                            Some(n) => { sum += n.Val }
                            None => { sum -= 10000 }
                        }
                    }
                    out <- sum
                }()
            }

            total := 0
            for i := 0; i < 12; i += 1 {
                match <-out {
                    Some(v) => { total += v }
                    None => { return -1 }
                }
            }
            <-stopGc
            return total
        }
    "#};
    let before = gc_stats();
    let total = run_i64(src, "Run");
    let after = gc_stats();

    // For each id in 0..12, sum_{k=1..4} (id*10 + k) = 40*id + 10; counted twice (map + relay) = 80*id + 20.
    // sum_{id=0..11} (80*id + 20) = 80*66 + 240 = 5280 + 240 = 5520.
    assert_eq!(total, 5520);
    assert!(
        after.collections > before.collections,
        "expected GC collections to increase, before={} after={}",
        before.collections,
        after.collections
    );
}

// ============================================================================
// F38: C FFI (`extern "C"`) (5 tests)
// ============================================================================

#[test]
fn tier1_f38_extern_c_single_fn_libm_sqrt_and_fabs() {
    let src = indoc! {r#"
        package main

        #[link(name = "m")]
        extern "C" fn sqrt(x f64) f64

        #[link(name = "m")]
        extern "C" fn fabs(x f64) f64

        fn Run() f64 {
            return sqrt(81.0) + fabs(-12.5)
        }
    "#};
    let res = run_f64(src, "Run");
    assert!((res - 21.5).abs() < 1e-9, "expected 21.5, got {res}");
}

#[test]
fn tier1_f38_extern_c_block_with_link_name_alias() {
    let src = indoc! {r#"
        package main

        #[link(name = "c")]
        extern "C" {
            #[link_name = "abs"]
            fn CAbs(x i32) i32
            #[link_name = "llabs"]
            fn CLlabs(x i64) i64
        }

        fn Run() int {
            a := CAbs(i32(-42))
            b := CLlabs(i64(-1000))
            return int(a) + int(b)
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 1042);
}

#[test]
fn tier1_f38_extern_c_pointer_passing_and_out_param() {
    let src = indoc! {r#"
        package main

        #[link(name = "m")]
        extern "C" fn modf(x f64, iptr *f64) f64

        fn Run() int {
            var whole f64 = 0.0
            frac := modf(3.75, &whole)
            if whole != 3.0 { return -1 }
            if frac != 0.75 { return -2 }
            return int(whole * 100.0 + frac * 100.0)
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 375);
}

#[test]
fn tier1_f38_extern_c_called_from_goroutines_with_gc() {
    let src = indoc! {r#"
        package main

        #[link(name = "m")]
        extern "C" fn pow(base f64, exp f64) f64

        fn Run() int {
            ch := make(chan int, 8)
            for i := 0; i < 8; i += 1 {
                exp := i
                go fn() {
                    "ffi-gc-" + "churn"
                    v := pow(2.0, f64(exp))
                    gc()
                    ch <- int(v)
                }()
            }
            total := 0
            for i := 0; i < 8; i += 1 {
                match <-ch {
                    Some(v) => { total += v }
                    None => { return -1 }
                }
            }
            return total
        }
    "#};
    // 1 + 2 + 4 + 8 + 16 + 32 + 64 + 128 = 255
    assert_eq!(run_i64(src, "Run"), 255);
}

#[test]
fn tier1_f38_extern_c_aot_object_emits_undefined_c_symbol_and_links() {
    let src = indoc! {r#"
        package main

        #[link(name = "m")]
        extern "C" fn sqrt(x f64) f64

        #[link(name = "m")]
        extern "C" {
            #[link_name = "cos"]
            fn MyCos(x f64) f64
        }

        fn main() int {
            a := sqrt(16.0)
            b := MyCos(0.0)
            return int(a + b) - 5
        }
    "#};
    let obj = compile_aot_object(src);
    let info = inspect_object(&obj);

    let has_undef = |name: &str| {
        info.undefined_symbols
            .iter()
            .any(|s| s == name || s == &format!("_{name}"))
    };
    assert!(
        has_undef("sqrt"),
        "expected undefined symbol `sqrt`, got {:?}",
        info.undefined_symbols
    );
    assert!(
        has_undef("cos"),
        "expected undefined symbol `cos`, got {:?}",
        info.undefined_symbols
    );
    assert!(
        !info.undefined_symbols.iter().any(|s| s.contains("MyCos")),
        "alias name `MyCos` must not appear as C symbol: {:?}",
        info.undefined_symbols
    );
    assert!(
        !info
            .undefined_symbols
            .iter()
            .any(|s| s.contains("mink_fn_sqrt")),
        "extern C fn must not be mangled as `mink_fn_sqrt`: {:?}",
        info.undefined_symbols
    );

    let linked = link_aot_object_and_inspect(&obj);
    assert!(linked.is_executable_mode);
    assert!(linked.size_bytes > 0);
}

// ============================================================================
// F39: Optimization, `--target`, & incremental `.o` cache (5 tests)
// ============================================================================

#[test]
fn tier1_f39_aot_object_emits_valid_sections_and_exported_symbols() {
    let src = indoc! {r#"
        package main

        macro Double(x Ast) Ast {
            s := ast_splice(x)
            return ast_parse_expr("(" + s + " + " + s + ")")
        }

        fn Helper(x int) int {
            return Double!(x + 1)
        }

        fn Compute(x int) int {
            return Helper(x) + 2
        }

        fn main() int {
            return Compute(19) - 42
        }
    "#};
    let obj = compile_aot_object(src);
    let info = inspect_object(&obj);

    assert!(info.text_size > 0);
    assert!(info.has_defined_symbol("main"));
    assert!(info.has_defined_symbol("mink_fn_main"));
    assert!(info.has_defined_symbol("mink_fn_Compute"));
    assert!(
        !info
            .defined_symbols
            .iter()
            .chain(info.undefined_symbols.iter())
            .any(|sym| sym.contains("mink_macro_")),
        "compile-time macro symbols leaked into AOT object"
    );
}

#[test]
fn tier1_f39_aot_multi_package_compilation_and_symbol_mangling() {
    let files = [
        (
            "math/math.mink",
            indoc! {r#"
                package math

                fn Square(n int) int { return n * n }
            "#},
        ),
        (
            "util/util.mink",
            indoc! {r#"
                package util

                fn AddOne(n int) int { return n + 1 }
            "#},
        ),
        (
            "main.mink",
            indoc! {r#"
                package main

                import (
                    "math"
                    "util"
                )

                fn main() int {
                    return util.AddOne(math.Square(6)) - 37
                }
            "#},
        ),
    ];
    let obj = compile_aot_object_packages(&files);
    let info = inspect_object(&obj);

    assert!(info.text_size > 0);
    assert!(info.has_defined_symbol("main"));
    assert!(
        info.defined_symbols.iter().any(|s| s.contains("Square")),
        "missing math.Square symbol: {:?}",
        info.defined_symbols
    );
    assert!(
        info.defined_symbols.iter().any(|s| s.contains("AddOne")),
        "missing util.AddOne symbol: {:?}",
        info.defined_symbols
    );

    let linked = link_aot_object_and_inspect(&obj);
    assert!(linked.is_executable_mode);
    assert!(linked.size_bytes > 0);
}

#[test]
fn tier1_f39_aot_deterministic_recompilation_produces_consistent_objects() {
    let src = indoc! {r#"
        package main

        fn MulAdd(a int, b int, c int) int {
            return a * b + c
        }

        fn main() int {
            return MulAdd(6, 7, 0) - 42
        }
    "#};
    let obj1 = compile_aot_object(src);
    let obj2 = compile_aot_object(src);

    let info1 = inspect_object(&obj1);
    let info2 = inspect_object(&obj2);

    let mut syms1 = info1.defined_symbols.clone();
    let mut syms2 = info2.defined_symbols.clone();
    syms1.sort();
    syms2.sort();

    assert_eq!(info1.text_size, info2.text_size);
    assert_eq!(syms1, syms2);
}

#[test]
fn tier1_f39_opt_preserves_arithmetic_branching_and_inlining_semantics() {
    let src = indoc! {r#"
        package main

        const Folded = (10 + 20) * 3 - 5

        fn TinyAdd(a int, b int) int {
            return a + b
        }

        fn Fib(n int) int {
            if n <= 1 {
                return n
            }
            return Fib(n - 1) + Fib(n - 2)
        }

        fn Run() int {
            acc := Folded
            if false {
                acc += 99999
            }
            acc = TinyAdd(acc, Fib(12))

            var b u8 = 0xF0
            var low u8 = 0x0F
            var mask u8 = (b | low) & 0x3C
            var neg i32 = -16
            shifted := neg >> 2

            // Folded=85, Fib(12)=144, mask=60, shifted=-4, (^0 & 7)=7
            return acc + int(mask) + int(shifted) + (^0 & 7)
        }
    "#};
    // 85 + 144 + 60 - 4 + 7 = 292
    assert_eq!(run_i64(src, "Run"), 292);
}

#[test]
fn tier1_f39_aot_links_full_std_and_runtime_program_without_execution() {
    let src = indoc! {r#"
        package main

        import (
            "std/fmt"
            "std/strings"
            "std/sync"
            "std/time"
        )

        type Worker interface {
            fn RunWork(*self) int
        }

        type Job[T] struct {
            Name string
            Val T
        }

        impl Worker for Job[int] {
            fn RunWork(*self) int { return self.Val + len(self.Name) }
        }

        fn main() int {
            wg := sync.NewWaitGroup()
            wg.Add(1)
            ch := make(chan int, 1)
            j := Job[int]{Name: strings.ToUpper("ok"), Val: 40}
            var w Worker = &j
            go fn() {
                defer wg.Done()
                t := time.After(1)
                <-t
                m := map[string]int{"k": w.RunWork()}
                match m["k"] {
                    Some(v) => { ch <- v }
                    None => { ch <- 0 }
                }
            }()
            wg.Wait()
            out := 0
            match <-ch {
                Some(v) => { out = v }
                None => {}
            }
            fmt.Println("out", out)
            return out - 42
        }
    "#};
    let linked = assert_aot_links(src);

    assert!(linked.is_executable_mode);
    assert!(linked.size_bytes > 0);
    assert!(linked.object_info.is_64);
    assert!(linked.object_info.text_size > 0);
    assert_eq!(linked.object_info.format, expected_host_linked_format());
    assert!(matches!(
        linked.object_info.kind,
        ObjectKind::Executable | ObjectKind::Dynamic
    ));
}

// ============================================================================
// F40: Custom `#[Attr]` attribute macros (5 tests)
// ============================================================================

#[test]
fn tier1_f40_attr_macro_on_function_wrapping_behavior() {
    let src = indoc! {r#"
        package main

        #[attr_macro]
        macro WithDoubled(item Ast) Ast {
            name := ast_name(item)
            orig := ast_splice(item)
            return ast_parse_decls(orig + "\nfn " + name + "Doubled(x int) int { return " + name + "(x) * 2 }")
        }

        #[attr_macro]
        macro ReplaceWithTriple(item Ast) Ast {
            name := ast_name(item)
            return ast_parse_decls("fn " + name + "(x int) int { return x * 3 }")
        }

        #[WithDoubled]
        fn Compute(x int) int {
            return x + 1
        }

        #[ReplaceWithTriple]
        fn Triple(x int) int {
            return -999
        }

        fn Run() int {
            if Compute(20) != 21 { return 1 }
            if ComputeDoubled(20) != 42 { return 2 }
            if Triple(14) != 42 { return 3 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier1_f40_attr_macro_with_positional_and_kv_args() {
    let src = indoc! {r#"
        package main

        #[attr_macro]
        macro Scale(args []Ast, item Ast) Ast {
            if len(args) < 1 {
                ast_error("Scale expects at least one argument")
                return ast_parse_decls("")
            }
            if len(args) == 2 && len(ast_text(args[1])) == 0 {
                ast_error("Scale expected non-empty kv argument")
                return ast_parse_decls("")
            }
            name := ast_name(item)
            factor := ast_splice(args[0])
            return ast_parse_decls("fn " + name + "(x int) int { return x * (" + factor + ") }")
        }

        #[attr_macro]
        macro TagKv(args []Ast, item Ast) Ast {
            if len(args) != 1 || len(ast_text(args[0])) == 0 {
                ast_error("TagKv expects one kv argument")
                return ast_parse_decls("")
            }
            name := ast_name(item)
            orig := ast_splice(item)
            return ast_parse_decls(orig + "\nfn " + name + "ArgCount() int { return " + int_to_string(len(args)) + " }")
        }

        #[Scale(3)]
        fn A(x int) int {
            return -1
        }

        #[Scale(5, mode = "mul")]
        fn B(x int) int {
            return -1
        }

        #[TagKv(label = "v1")]
        fn C() int {
            return 7
        }

        fn Run() int {
            if A(4) != 12 { return 1 }
            if B(4) != 20 { return 2 }
            if C() != 7 { return 3 }
            if CArgCount() != 1 { return 4 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier1_f40_attr_macro_on_struct_and_enum() {
    let src = indoc! {r#"
        package main

        #[attr_macro]
        macro WithKind(item Ast) Ast {
            name := ast_name(item)
            kind := ast_kind(item)
            orig := ast_splice(item)
            extra := "\nimpl " + name + " { fn Kind(*self) string { return \"" + name + "\" } fn AstKind(*self) string { return \"" + kind + "\" } }"
            return ast_parse_decls(orig + extra)
        }

        #[WithKind]
        type User struct {
            Id int
        }

        #[WithKind]
        type Status enum {
            Ready
            Busy
        }

        fn Run() int {
            u := User{Id: 9}
            s := Status.Ready
            if u.Kind() != "User" || u.AstKind() != "struct" { return 1 }
            if s.Kind() != "Status" || s.AstKind() != "enum" { return 2 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier1_f40_attr_macro_with_struct_field_helper_attributes() {
    let src = indoc! {r#"
        package main

        #[attr_macro]
        macro FieldSummary(item Ast) Ast {
            name := ast_name(item)
            n := ast_field_count(item)
            spec := ""
            i := 0
            for i < n {
                if i > 0 {
                    spec = spec + ","
                }
                spec = spec + ast_field_name(item, i) + ":" + ast_field_type(item, i)
                i += 1
            }
            orig := ast_splice(item)
            extra := "\nimpl " + name + " { fn FieldCount(*self) int { return " + int_to_string(n) + " } fn FieldSpec(*self) string { return \"" + spec + "\" } }"
            return ast_parse_decls(orig + extra)
        }

        #[FieldSummary]
        type Config struct {
            #[tag(rename = "port_num")]
            Port int
            #[tag(skip)]
            Secret string
            Host string
        }

        fn Run() int {
            c := Config{Port: 8080, Secret: "xyz", Host: "localhost"}
            if c.Port != 8080 || c.Host != "localhost" { return 1 }
            if c.FieldCount() != 3 { return 2 }
            if c.FieldSpec() != "Port:int,Secret:string,Host:string" { return 3 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier1_f40_cross_package_qualified_attr_macro() {
    let files = [
        (
            "attrs/attrs.mink",
            indoc! {r#"
                package attrs

                #[attr_macro]
                macro AddTen(item Ast) Ast {
                    name := ast_name(item)
                    orig := ast_splice(item)
                    return ast_parse_decls(orig + "\nfn " + name + "PlusTen(x int) int { return " + name + "(x) + 10 }")
                }

                #[attr_macro]
                macro ConstFortyTwo(item Ast) Ast {
                    name := ast_name(item)
                    return ast_parse_decls("fn " + name + "() int { return 42 }")
                }
            "#},
        ),
        (
            "main.mink",
            indoc! {r#"
                package main

                import "attrs"

                #[attrs.AddTen]
                fn Base(x int) int {
                    return x * 2
                }

                #[attrs.ConstFortyTwo]
                fn Replaced() int {
                    return 0
                }

                fn Run() int {
                    if Base(16) != 32 { return 1 }
                    if BasePlusTen(16) != 42 { return 2 }
                    if Replaced() != 42 { return 3 }
                    return 0
                }
            "#},
        ),
    ];
    assert_eq!(run_packages_i64(&files, "Run"), 0);
}

// ============================================================================
// F41: Quasi-quoting syntax (5 tests)
// ============================================================================

#[test]
fn tier1_f41_quote_expr_basic_and_ident_unquote() {
    let src = indoc! {r#"
        package main

        macro AddMul(a Ast, b Ast) Ast {
            return quote_expr { ($a + $b) * 2 }
        }

        fn Run() int {
            v1 := AddMul!(3 + 2, 4) + 1
            v2 := AddMul!(10, 2 * 3)
            if v1 != 19 { return 1 }
            if v2 != 32 { return 2 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier1_f41_quote_stmt_hygienic_local_bindings() {
    let src = indoc! {r#"
        package main

        macro SwapQ(a Ast, b Ast) Ast {
            return quote_stmt {
                tmp := $a
                $a = $b
                $b = tmp
            }
        }

        fn Run() int {
            tmp := 10
            y := 25
            SwapQ!(tmp, y)
            return tmp * 100 + y
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 2510);
}

#[test]
fn tier1_f41_quote_decls_generating_fn_and_impl() {
    let src = indoc! {r#"
        package main

        macro MakeGetter(ty Ast, val Ast) Ast {
            return quote_decls {
                impl $ty {
                    fn Magic(*self) int {
                        return $val
                    }
                }
            }
        }

        macro MakeFn(val Ast) Ast {
            return quote_decls {
                fn Answer() int {
                    return $val
                }
            }
        }

        type Box struct {
            X int
        }

        MakeGetter!(Box, 40 + 2)
        MakeFn!(6 * 7)

        fn Run() int {
            b := Box{X: 1}
            if b.Magic() != 42 { return 1 }
            if Answer() != 42 { return 2 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier1_f41_quote_general_form_and_typed_expr_unquoting() {
    let src = indoc! {r#"
        package main

        macro TypedUnquote(x Ast) Ast {
            n := 40
            tag := "\"ok\""
            return quote_expr { $(x) + $(n + 2) + len($(tag)) }
        }

        macro TripleQ(x Ast) Ast {
            return quote { ($x) * 3 }
        }

        fn Run() int {
            a := TypedUnquote!(10)
            b := TripleQ!(4 + 5)
            // a = 10 + 42 + 2 = 54; b = 27
            if a != 54 { return 1 }
            if b != 27 { return 2 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier1_f41_quote_inside_derive_and_attr_macros() {
    let src = indoc! {r#"
        package main

        #[derive_macro]
        macro ConstId(item Ast) Ast {
            ty := ast_call_ident(ast_name(item))
            return quote_decls {
                impl $ty {
                    fn ConstId(*self) int {
                        return 77
                    }
                }
            }
        }

        #[attr_macro]
        macro AddHundred(item Ast) Ast {
            fnName := ast_call_ident(ast_name(item))
            return quote_decls {
                fn $fnName(x int) int {
                    return x + 100
                }
            }
        }

        #[derive(ConstId)]
        type Token struct {
            Raw int
        }

        #[AddHundred]
        fn Bump(x int) int {
            return -1
        }

        fn Run() int {
            t := Token{Raw: 5}
            if t.ConstId() != 77 { return 1 }
            if Bump(23) != 123 { return 2 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

// ============================================================================
// F42: Macro-expanded `#[derive(Debug, Serialize, Deserialize)]` in `std` (5 tests)
// ============================================================================

#[test]
fn tier1_f42_derive_debug_unqualified_struct_and_enum() {
    let src = indoc! {r#"
        package main

        import (
            "std/fmt"
            "std/strings"
        )

        #[derive(Debug)]
        type User struct {
            Id int
            Name string
            Active bool
        }

        #[derive(Debug)]
        type State enum {
            Idle
            Running(int)
        }

        fn Run() int {
            u := User{Id: 7, Name: "ada", Active: true}
            du := u.Debug()
            if !strings.Contains(du, "User") { return 1 }
            if !strings.Contains(du, "Id") || !strings.Contains(du, "7") { return 2 }
            if !strings.Contains(du, "Name") || !strings.Contains(du, "ada") { return 3 }
            if !strings.Contains(du, "Active") || !strings.Contains(du, "true") { return 4 }

            s1 := State.Idle
            s2 := State.Running(99)
            if !strings.Contains(s1.Debug(), "Idle") { return 5 }
            d2 := s2.Debug()
            if !strings.Contains(d2, "Running") || !strings.Contains(d2, "99") { return 6 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier1_f42_derive_debug_qualified_and_nested_structs() {
    let src = indoc! {r#"
        package main

        import (
            "std/fmt"
            "std/strings"
        )

        #[derive(fmt.Debug)]
        type Inner struct {
            X int
        }

        #[derive(fmt.Debug)]
        type Outer struct {
            Label string
            Inner Inner
        }

        fn Run() int {
            o := Outer{Label: "top", Inner: Inner{X: 42}}
            out := o.Debug()
            if !strings.Contains(out, "Outer") { return 1 }
            if !strings.Contains(out, "Inner") { return 2 }
            if !strings.Contains(out, "top") { return 3 }
            if !strings.Contains(out, "42") { return 4 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier1_f42_derive_serialize_unqualified_struct_and_enum() {
    let src = indoc! {r#"
        package main

        import (
            "std/encoding/json"
            "std/strings"
        )

        #[derive(Serialize)]
        type Item struct {
            Id int
            Name string
            Tags []string
        }

        #[derive(Serialize)]
        type Kind enum {
            Alpha
            Beta(int)
        }

        fn Run() int {
            it := Item{Id: 12, Name: "widget", Tags: []string{"fast", "small"}}
            rawItem := ""
            match json.Marshal(it) {
                Ok(s) => { rawItem = s }
                Err(_) => { return 1 }
            }
            if !strings.Contains(rawItem, "widget") || !strings.Contains(rawItem, "12") { return 2 }
            if !strings.Contains(rawItem, "fast") || !strings.Contains(rawItem, "small") { return 3 }
            match json.Parse(rawItem) {
                Ok(_) => {}
                Err(_) => { return 4 }
            }

            k := Kind.Beta(77)
            rawKind := ""
            match json.Marshal(k) {
                Ok(s) => { rawKind = s }
                Err(_) => { return 5 }
            }
            if !strings.Contains(rawKind, "Beta") || !strings.Contains(rawKind, "77") { return 6 }
            match json.Parse(rawKind) {
                Ok(_) => {}
                Err(_) => { return 7 }
            }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier1_f42_derive_deserialize_and_roundtrip_unqualified() {
    let src = indoc! {r#"
        package main

        import "std/encoding/json"

        #[derive(Serialize, Deserialize)]
        type Addr struct {
            City string
            Zip int
        }

        #[derive(Serialize, Deserialize)]
        type Person struct {
            Name string
            Age int
            Home Addr
            Scores []int
        }

        fn Run() int {
            orig := Person{
                Name: "grace",
                Age: 34,
                Home: Addr{City: "Boston", Zip: 2110},
                Scores: []int{95, 88, 100},
            }
            raw := ""
            match json.Marshal(orig) {
                Ok(s) => { raw = s }
                Err(_) => { return 1 }
            }
            match json.Unmarshal[Person](raw) {
                Ok(got) => {
                    if got.Name != "grace" || got.Age != 34 { return 2 }
                    if got.Home.City != "Boston" || got.Home.Zip != 2110 { return 3 }
                    if len(got.Scores) != 3 { return 4 }
                    if got.Scores[0] != 95 || got.Scores[1] != 88 || got.Scores[2] != 100 { return 5 }
                    return 0
                }
                Err(_) => { return 6 }
            }
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier1_f42_derive_qualified_json_and_field_attrs_with_clone_eq_debug() {
    let src = indoc! {r#"
        package main

        import (
            "std/encoding/json"
            "std/fmt"
            "std/strings"
        )

        #[derive(Clone, Eq, fmt.Debug, json.Serialize, json.Deserialize)]
        type Account struct {
            #[json(rename = "account_id")]
            Id int
            #[json(skip)]
            Secret string
            Name string
        }

        fn Run() int {
            a := Account{Id: 42, Secret: "topsecret", Name: "ada"}
            b := a.Clone()
            if !a.Eq(&b) { return 1 }
            if !strings.Contains(a.Debug(), "Account") { return 2 }

            raw := ""
            match json.Marshal(a) {
                Ok(s) => { raw = s }
                Err(_) => { return 3 }
            }
            if !strings.Contains(raw, "account_id") || !strings.Contains(raw, "42") { return 4 }
            if !strings.Contains(raw, "ada") { return 5 }
            if strings.Contains(raw, "Secret") || strings.Contains(raw, "topsecret") { return 6 }

            match json.Unmarshal[Account](raw) {
                Ok(restored) => {
                    if restored.Id != 42 || restored.Name != "ada" { return 7 }
                    return 0
                }
                Err(_) => { return 8 }
            }
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}
