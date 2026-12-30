use std::os::unix::fs::PermissionsExt;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use mink_test_support::{
    compile_aot_object, jit, jit_packages, snapshot_ast, snapshot_diag, snapshot_mir,
};

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

fn unique_temp_path(label: &str) -> PathBuf {
    let n = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!("mink_m2a_{}_{}_{}", std::process::id(), label, n))
}

// ============================================================================
// 1. Snapshots (AST, MIR, Diagnostics) — m2a__*.snap ONLY
// ============================================================================

#[test]
fn ast_aliases_newtypes_and_arrays() {
    snapshot_ast!(
        "ast_aliases_newtypes_and_arrays",
        r#"
            package main

            const N = 4

            type Num = int
            type Pair[T] = (T, T)
            type UserId int
            type Boxed[T] []T
            type Vec3 [3]f64

            type Matrix struct {
                Rows [N * 2][3]int
            }

            impl UserId {
                fn New(v int) UserId {
                    return UserId(v)
                }

                fn Raw(self) int {
                    return int(self)
                }
            }

            fn Demo(p Pair[Num], u UserId, v Vec3) [3]int {
                a := [3]int{1, 2, 3}
                b := [...]int{10, 20, 30}
                c := [0; N]
                s := b[1:3]
                _ = (p, u, v, c, s)
                return [3]int(a)
            }
        "#
    );
}

#[test]
fn mir_aliases_newtypes_and_arrays() {
    snapshot_mir!(
        "mir_aliases_newtypes_and_arrays",
        r#"
            package main

            type UserId int
            type AliasId = UserId

            fn MakeTailSlice() []string {
                var big [100]string = ["ok"; 100]
                return big[70:80]
            }

            fn Run(a AliasId) int {
                u := a + 1
                arr := [3]int{10, 20, 30}
                rep := [7; 4]
                sum := 0
                for i, v := range arr {
                    sum += i + v
                }
                eq := arr == [3]int{10, 20, 30}
                if eq {
                    sum += len(rep) + cap(arr) + int(u)
                }
                return sum
            }
        "#
    );
}

#[test]
fn diag_parser_m2a_errors() {
    snapshot_diag!(
        "diag_parser_m2a_errors",
        r#"
            package main

            type BadAlias = [...]int

            fn BadParam(x [...]int) int {
                var y [...]int = [1]int{1}
                w := [...]int
                z := [1; 2, 3]
                return len(x) + len(y) + len(w) + len(z)
            }
        "#
    );
}

#[test]
fn diag_alias_and_newtype_errors() {
    snapshot_diag!(
        "diag_alias_and_newtype_errors",
        r#"
            package main

            type CycA = CycB
            type CycB = CycA

            type GenCyc[T] = GenCyc[T]

            type ValCycA ValCycB
            type ValCycB ValCycA

            type BadNode struct {
                Kids [2]BadNode
            }

            type Point struct {
                X int
            }

            impl Point {
                fn GetX(self) int {
                    return self.X
                }
            }

            type Greeter interface {
                fn Greet(self) int
            }

            impl Greeter for Point {
                fn Greet(self) int {
                    return self.X
                }
            }

            type MyPoint Point
            type UserId int
            type OrderId int
            type IntAlias = int
            type MyByte byte

            impl IntAlias {
                fn Nope(self) int {
                    return self
                }
            }

            fn TakeGreeter(g Greeter) int {
                return g.Greet()
            }

            fn BadUsage() int {
                var u UserId = 1
                var o OrderId = u
                var raw int = u
                mp := MyPoint{X: 5}
                _ = mp.GetX()
                _ = TakeGreeter(mp)
                _ = UserId("not-an-int")
                var b MyByte = 'λ'
                return int(o) + raw + int(b)
            }
        "#
    );
}

#[test]
fn diag_array_errors() {
    snapshot_diag!(
        "diag_array_errors",
        r#"
            package main

            const Neg = -1
            const FloatLen = 2.5
            const HugeBytes = 300000000
            const HugeLen = 3000000000

            fn MakeArr() [3]int {
                return [3]int{1, 2, 3}
            }

            fn BadArrays(n int) int {
                var a [n]int = [0; 1]
                var b [Neg]int = [0; 1]
                var c [FloatLen]int = [0; 1]
                var d [HugeBytes]int = [0; 1]
                var d2 [HugeLen]u8 = [0; 1]
                e := [3]int{1, 2}
                f := [2]int{1, 2, 3}
                s1 := [3]int{1, 2, 3}[0:2]
                s2 := MakeArr()[0:2]
                eq1 := [2]int{1, 2} == [3]int{1, 2, 3}
                eq2 := [2][]int{[]int{1}, []int{2}} == [2][]int{[]int{1}, []int{2}}
                [3]int{1, 2, 3}[0] = 9
                p := &[3]int{1, 2, 3}[0]
                _ = (a, b, c, d, d2, e, f, s1, s2, eq1, eq2, p)
                return 0
            }
        "#
    );
}

// ============================================================================
// 2. Type Alias Execution Tests
// ============================================================================

#[test]
fn exec_type_aliases_transparent_generic_and_cross_package() {
    let prog = jit_packages!([
        "types/types.mink" => r#"
            package types

            type Point struct {
                X int
                Y int
            }

            impl Point {
                fn New(x int, y int) Point {
                    return Point{X: x, Y: y}
                }

                fn Sum(self) int {
                    return self.X + self.Y
                }
            }

            type Color enum {
                Red
                Rgb(int, int, int)
            }

            type Box[T] struct {
                Val T
            }

            impl[T] Box[T] {
                fn Make(v T) Box[T] {
                    return Box[T]{Val: v}
                }
            }

            type Pt = Point
            type Col = Color
            type IntBox = Box[int]
            type Wrap[T] = Box[T]
            type Pair[T] = (T, T)
            type Score = int

            type Measurable interface {
                fn Measure(self) Score
            }

            type M = Measurable
        "#,
        "main.mink" => r#"
            package main

            import "types"

            type LocalPt = types.Pt
            type LocalCol = types.Col
            type OptInt = Option[int]
            type ResInt = Result[int, string]
            type StrMap[V] = map[string]V
            type LocalM = types.M

            type Widget struct {
                W int
            }

            type WidgetAlias = Widget

            impl WidgetAlias {
                fn Double(self) int {
                    return self.W * 2
                }
            }

            impl LocalM for WidgetAlias {
                fn Measure(self) types.Score {
                    return self.W + 100
                }
            }

            fn AcceptOpt(x OptInt) int {
                match x {
                    OptInt.Some(v) => { return v }
                    OptInt.None => { return -1 }
                }
            }

            fn AcceptRes(r ResInt) int {
                match r {
                    ResInt.Ok(v) => { return v }
                    ResInt.Err(_) => { return -2 }
                }
            }

            fn TryOpt(x OptInt) Option[int] {
                v := x?
                return Some(v + 5)
            }

            fn Run() int {
                // Transparent assignment across chains of aliases
                var n types.Score = 10
                var raw int = n
                if raw != 10 { return -1 }

                // Struct literal, static method, and instance method via alias
                p1 := types.Pt{X: 3, Y: 4}
                var p2 LocalPt = types.Pt.New(5, 6)
                var p3 types.Point = p1
                if p1.Sum() + p2.Sum() + p3.Sum() != 7 + 11 + 7 { return -2 }

                // Generic alias struct literal & static method
                var b1 types.IntBox = types.IntBox{Val: 42}
                b2 := types.Wrap{Val: 58}
                b3 := types.Wrap[int].Make(100)
                if b1.Val + b2.Val + b3.Val != 200 { return -3 }

                // Enum unit & payload variants + pattern matching via alias
                var c1 types.Color = types.Col.Red
                c2 := LocalCol.Rgb(1, 2, 3)
                cval := 0
                match c1 {
                    LocalCol.Red => { cval += 10 }
                    LocalCol.Rgb(r, g, b) => { cval += r + g + b }
                }
                match c2 {
                    types.Col.Red => { cval += 99 }
                    types.Col.Rgb(r, g, b) => { cval += r + g + b }
                }
                if cval != 16 { return -4 }

                // Option/Result aliases (variants, match, `?`)
                o1 := OptInt.Some(30)
                o2 := OptInt.None
                if AcceptOpt(o1) != 30 || AcceptOpt(o2) != -1 { return -5 }
                if AcceptRes(ResInt.Ok(77)) != 77 || AcceptRes(ResInt.Err("bad")) != -2 { return -6 }
                match TryOpt(o1) {
                    Some(v) => {
                        if v != 35 { return -7 }
                    }
                    None => { return -8 }
                }

                // Generic tuple & map aliases
                var pair types.Pair[int] = (11, 22)
                var m StrMap[int] = map[string]int{"a": pair.0, "b": pair.1}
                match m["b"] {
                    Some(v) => {
                        if v != 22 { return -9 }
                    }
                    None => { return -10 }
                }

                // Impl on alias + interface impl through interface alias
                w := WidgetAlias{W: 7}
                if w.Double() != 14 { return -11 }
                var iface types.Measurable = w
                if iface.Measure() != 107 { return -12 }

                return 1
            }
        "#,
    ]);
    assert_eq!(prog.call_i64("Run"), 1);
}

#[test]
fn diag_unexported_type_alias_across_packages() {
    let out = mink_driver::check_packages(&[
        ("dep/dep.mink", "package dep\ntype hidden = int\n"),
        (
            "main.mink",
            "package main\nimport \"dep\"\nfn F(x dep.hidden) int { return x }\n",
        ),
    ]);
    assert!(out.has_errors(), "expected visibility error on dep.hidden");
    let rendered = out.render_diagnostics_plain();
    assert!(
        rendered.contains("E0261"),
        "expected E0261, got:\n{rendered}"
    );
}

// ============================================================================
// 3. Nominal Newtype Execution Tests
// ============================================================================

#[test]
fn exec_newtypes_nominal_operators_conversions_and_methods() {
    let prog = jit!(
        r#"
            package main

            import "std/fmt"

            type UserId int
            type OrderId int
            type MyU8 u8
            type MyI8 i8
            type MyF32 f32
            type MyF64 f64
            type Flag bool
            type Label string
            type PlainStr string
            type Empty ()
            type MyPtr *int
            type MySlice []int
            type MyMap map[Label]int
            type MyChan chan int
            type MyTuple (int, string)
            type MyFn fn(int) int
            type MyOpt Option[int]
            type Vec3 [3]int

            type Point struct {
                X int
                Y int
            }
            type MyPoint Point

            type Boxed[T] []T

            type Describer interface {
                fn Desc(self) string
            }

            type Mutator interface {
                fn Bump(self) int
            }

            impl UserId {
                fn New(v int) UserId {
                    return UserId(v)
                }

                fn Inc(*self) {
                    *self = *self + 1
                }

                fn Raw(self) int {
                    return int(self)
                }
            }

            impl fmt.Stringer for UserId {
                fn String(self) string {
                    return fmt.Sprintf("user#%v", int(self))
                }
            }

            impl Describer for UserId {
                fn Desc(self) string {
                    return fmt.Sprintf("%v", self)
                }
            }

            // Critical vtable trampoline test: `MyPtr` wraps `*int` and implements `fn Bump(self)`
            // with a VALUE receiver `self` (NOT `*self`), so the trampoline MUST load the `*int`
            // from the heap-boxed cell rather than passing `data_ptr` directly!
            impl Mutator for MyPtr {
                fn Bump(self) int {
                    *self = *self + 10
                    return *self
                }
            }

            impl[T] Boxed[T] {
                fn Count(self) int {
                    return len(self)
                }
            }

            fn ReturnEmpty() Empty {
                return Empty(())
            }

            fn TryMyOpt(x MyOpt) MyOpt {
                v := x?
                return MyOpt(Some(v * 2))
            }

            fn Run() int {
                // Untyped literal adoption + arithmetic + methods + pointer receiver
                var u UserId = 41
                u = u + 1
                u = 10 + u - 10
                u.Inc()
                if u.Raw() != 43 { return -1 }
                o := OrderId(u)
                if int(o) != 43 { return -2 }
                var d Describer = u
                if d.Desc() != "user#43" { return -3 }
                // Newtype without Stringer formats underlying primitive/string
                if fmt.Sprintf("%v-%v", o, PlainStr("hi")) != "43-hi" { return -4 }

                // Narrow unsigned & signed newtypes (unsigned division, comparisons, casts, const-fold)
                var b1 MyU8 = 200
                var b2 MyU8 = 2
                if int(b1) != 200 { return -5 }
                if int(b1 / b2) != 100 { return -6 }
                if !(MyU8(10) < b1) { return -7 }
                if int(^MyU8(0)) != 255 { return -8 }
                var s1 MyI8 = -1
                if int(-s1) != 1 { return -9 }

                // Float newtypes
                var f32a MyF32 = 1.5
                var f32b MyF32 = 2.5
                if f64(f32a + f32b) != 4.0 { return -10 }
                var f64a MyF64 = 10.0
                if -f64a != -10.0 { return -11 }

                // Bool newtype in conditions, unary `!`, `&&`/`||`, `match`
                var fl Flag = true
                if !fl { return -12 }
                if fl && false { return -13 }
                if !(true && fl) { return -14 }
                if !bool(fl) { return -15 }
                fl2 := Flag(false)
                mres := 0
                match fl2 {
                    true => { mres = 1 }
                    false => { mres = 2 }
                }
                if mres != 2 { return -16 }

                // String newtype: literals, concat both orders, eq both orders, conversions, range
                var lbl Label = "he"
                lbl = lbl + "llo"
                lbl = "!" + lbl
                if lbl != "!hello" || "!hello" != lbl { return -17 }
                bs := []byte(lbl)
                lbl2 := Label(bs)
                if lbl2 != "!hello" { return -18 }
                lbl3 := Label('α')
                if string(lbl3) != "α" { return -19 }
                rcount := 0
                for _, r := range lbl3 {
                    if r == 'α' { rcount += 1 }
                }
                if rcount != 1 { return -20 }

                // Pointer newtype dynamic dispatch with value receiver `self`
                target := 5
                var mp MyPtr = MyPtr(&target)
                var mutator Mutator = mp
                if mutator.Bump() != 15 || target != 15 { return -21 }

                // Slice, Map, Chan, Struct, Tuple, Func, Option, Array, Unit newtypes
                ms := MySlice([]int{1, 2})
                ms = append(ms, 3)
                if len(ms) != 3 || ms[2] != 3 { return -22 }

                mm := make(MyMap)
                mm[Label("k")] = 99
                match mm[Label("k")] {
                    Some(v) => {
                        if v != 99 { return -23 }
                    }
                    None => { return -24 }
                }
                delete(mm, Label("k"))
                if len(mm) != 0 { return -25 }

                mc := make(MyChan, 2)
                mc <- 7
                mc <- 8
                close(mc)
                csum := 0
                for v := range mc {
                    csum += v
                }
                if csum != 15 { return -26 }

                pt := MyPoint{X: 3, Y: 4}
                if pt.X + pt.Y != 7 { return -27 }
                rawPt := Point(pt)
                if rawPt.X != 3 || MyPoint(rawPt).Y != 4 { return -28 }

                mt := MyTuple((12, "ok"))
                if mt.0 != 12 || mt.1 != "ok" { return -29 }

                mf := MyFn(fn(x int) int { return x * 3 })
                if mf(7) != 21 { return -30 }

                match Option[int](TryMyOpt(MyOpt(Some(21)))) {
                    Some(v) => {
                        if v != 42 { return -31 }
                    }
                    None => { return -32 }
                }

                // Generic newtype conversion with inferred T + method
                bx := Boxed([]int{4, 5, 6})
                if bx.Count() != 3 { return -33 }
                if len([]int(bx)) != 3 { return -34 }

                // Array newtype conversion, indexing, equality
                v3 := Vec3([3]int{1, 2, 3})
                if v3[1] != 2 || v3 != Vec3([3]int{1, 2, 3}) { return -35 }
                if [3]int(v3)[2] != 3 { return -36 }

                // Unit newtype
                _ = ReturnEmpty()

                return 1
            }
        "#
    );
    assert_eq!(prog.call_i64("Run"), 1);
}

#[test]
fn exec_newtype_cross_package_and_orphan_rule() {
    let prog = jit_packages!([
        "ids/ids.mink" => r#"
            package ids

            type UserId int

            impl UserId {
                fn New(v int) UserId {
                    return UserId(v)
                }

                fn Get(self) int {
                    return int(self)
                }
            }
        "#,
        "main.mink" => r#"
            package main

            import "ids"

            type LocalIface interface {
                fn Code(self) int
            }

            // Allowed by orphan rule: LocalIface is local to `main`!
            impl LocalIface for ids.UserId {
                fn Code(self) int {
                    return self.Get() + 100
                }
            }

            fn Run() int {
                u1 := ids.UserId(7)
                u2 := ids.UserId.New(8)
                var li LocalIface = u1
                return li.Code() + u2.Get()
            }
        "#,
    ]);
    assert_eq!(prog.call_i64("Run"), 115);

    // Orphan rule violation: neither interface nor newtype is local.
    let bad = mink_driver::check_packages(&[
        (
            "a/a.mink",
            "package a\ntype Show interface { fn S(self) int }\n",
        ),
        ("b/b.mink", "package b\ntype Num int\n"),
        (
            "main.mink",
            r#"
                package main
                import "a"
                import "b"
                impl a.Show for b.Num {
                    fn S(self) int { return int(self) }
                }
                fn main() {}
            "#,
        ),
    ]);
    assert!(bad.has_errors(), "expected orphan rule error");
    assert!(
        bad.render_diagnostics_plain().contains("E0254"),
        "expected E0254, got:\n{}",
        bad.render_diagnostics_plain()
    );
}

// ============================================================================
// 4. Fixed-Size Array `[N]T` Execution Tests
// ============================================================================

#[test]
fn exec_arrays_literals_repeat_index_slice_range_eq_and_value_semantics() {
    let prog = jit!(
        r#"
            package main

            const Base = 3
            const Doubled = Base * 2

            type Holder struct {
                Buf [4]int
            }

            fn MutateCopy(a [4]int) [4]int {
                a[0] = 999
                return a
            }

            fn ReturnEscapingSlice() []int {
                arr := [4]int{10, 20, 30, 40}
                return arr[1:3]
            }

            fn ReturnEscapingElemPtr() *int {
                arr := [4]int{5, 6, 7, 8}
                return &arr[2]
            }

            fn ReturnStructArrSlice() []int {
                h := Holder{Buf: [4]int{100, 200, 300, 400}}
                return h.Buf[2:4]
            }

            fn First[T](a [3]T) T {
                return a[0]
            }

            fn Run() int {
                // Explicit, inferred `[...]`, const-expr lengths, local const lengths
                const LocalN = 2
                a := [3]int{1, 2, 3}
                b := [...]int{10, 20, 30, 40}
                c := [0; Doubled]
                var d [LocalN + 1]int = [7; 3]
                if len(a) != 3 || cap(a) != 3 { return -1 }
                if len(b) != 4 || cap(b) != 4 { return -2 }
                if len(c) != 6 || len(d) != 3 || d[2] != 7 { return -3 }

                // Value copy semantics
                bCopy := MutateCopy(b)
                if b[0] != 10 || bCopy[0] != 999 { return -4 }

                // Self-assignment on >64B array (exercises `call_memmove` overlap safety!)
                big := [42; 100]
                big[0] = 1
                big[99] = 2
                big = big
                if big[0] != 1 || big[50] != 42 || big[99] != 2 { return -5 }

                // Large zero-repeat fast path (`call_memset`)
                zeros := [0; 1024]
                if zeros[0] != 0 || zeros[511] != 0 || zeros[1023] != 0 { return -6 }

                // `[val; N]` side-effect evaluated strictly ONCE for both N > 0 and N == 0!
                calls := 0
                next := fn() int {
                    calls += 1
                    return calls * 10
                }
                r5 := [next(); 5]
                if calls != 1 || r5[0] != 10 || r5[4] != 10 { return -7 }
                r0 := [next(); 0]
                if calls != 2 || len(r0) != 0 { return -8 }

                // Aliasing repeat `arr = [arr[2]; 100]`
                aliasArr := [1; 100]
                aliasArr[2] = 77
                aliasArr = [aliasArr[2]; 100]
                if aliasArr[0] != 77 || aliasArr[2] != 77 || aliasArr[99] != 77 { return -9 }

                // Slicing mutates backing array + escaping slices & `&arr[i]`
                sl := b[1:3]
                if len(sl) != 2 || cap(sl) != 3 || sl[0] != 20 || sl[1] != 30 { return -10 }
                sl[0] = 222
                if b[1] != 222 { return -11 }

                endSl := b[4:4]
                if len(endSl) != 0 || cap(endSl) != 0 { return -12 }

                esc := ReturnEscapingSlice()
                gc()
                if len(esc) != 2 || esc[0] != 20 || esc[1] != 30 { return -13 }

                ep := ReturnEscapingElemPtr()
                gc()
                if *ep != 7 { return -14 }

                sesc := ReturnStructArrSlice()
                gc()
                if len(sesc) != 2 || sesc[0] != 300 || sesc[1] != 400 { return -15 }

                // `for range` value-copy semantics on `[N]T`
                rsrc := [3]int{1, 2, 3}
                rsum := 0
                for i, v := range rsrc {
                    rsrc[2] = 999
                    rsum += i * 10 + v
                }
                // v must see original 1, 2, 3 (not 999)
                if rsum != (0 + 1) + (10 + 2) + (20 + 3) { return -16 }

                // MultiAssign parallel swap on 1D and 2D arrays
                sw := [4]int{1, 2, 3, 4}
                sw[0], sw[3] = sw[3], sw[0]
                if sw[0] != 4 || sw[3] != 1 { return -17 }

                mat := [2][2]int{[2]int{1, 2}, [2]int{3, 4}}
                mat[0][1], mat[1][0] = mat[1][0], mat[0][1]
                if mat[0][1] != 3 || mat[1][0] != 2 { return -18 }

                // Elementwise `==` and `!=` on int, string, nested 2D, and 0-length arrays
                if !(a == [3]int{1, 2, 3}) || a != [3]int{1, 2, 3} { return -19 }
                if a == [3]int{1, 2, 9} || !(a != [3]int{1, 2, 9}) { return -20 }
                sa := [2]string{"ab" + "c", "de"}
                sb := [2]string{"abc", "d" + "e"}
                sc := [2]string{"abc", "xx"}
                if !(sa == sb) || sa != sb { return -21 }
                if sa == sc || !(sa != sc) { return -22 }
                if !(mat == [2][2]int{[2]int{1, 3}, [2]int{2, 4}}) { return -23 }
                if !([0]int{} == [0]int{}) || [0]int{} != [0]int{} { return -24 }

                // Generic function taking `[3]T`
                if First(a) != 1 || First([3]string{"x", "y", "z"}) != "x" { return -25 }

                return 1
            }
        "#
    );
    assert_eq!(prog.call_i64("Run"), 1);
}

#[test]
fn exec_array_and_zst_oob_bounds_checks() {
    extern "C" fn recoverable_bounds_check(idx: i64, len: i64) {
        if idx < 0 || idx >= len {
            let msg = b"index out of bounds";
            // SAFETY: static UTF-8 slice; `mink_rt_panic_raise` unwinds to enclosing Mink frame.
            unsafe { mink_rt::mink_rt_panic_raise(msg.as_ptr(), msg.len()) };
        }
    }
    extern "C" fn recoverable_slice_bounds_check(low: i64, high: i64, cap: i64) {
        if low < 0 || high < low || high > cap {
            let msg = b"slice bounds out of range";
            // SAFETY: static UTF-8 slice; `mink_rt_panic_raise` unwinds to enclosing Mink frame.
            unsafe { mink_rt::mink_rt_panic_raise(msg.as_ptr(), msg.len()) };
        }
    }

    let src = r#"
        package main

        fn ExpectPanic(expected string, body fn()) bool {
            panicked := false
            got := ""
            runner := fn() {
                defer fn() {
                    match recover() {
                        Some(m) => {
                            panicked = true
                            got = m
                        }
                        None => {}
                    }
                }()
                body()
            }
            runner()
            return panicked && got == expected
        }

        fn RunOob() int {
            arr := [3]int{10, 20, 30}
            empty := [0]int{}
            zst := [(); 5]
            idx := 3
            neg := -1

            if !ExpectPanic("index out of bounds", fn() { _ = arr[idx] }) { return -1 }
            if !ExpectPanic("index out of bounds", fn() { _ = arr[neg] }) { return -2 }
            if !ExpectPanic("index out of bounds", fn() { arr[idx] = 99 }) { return -3 }
            if !ExpectPanic("index out of bounds", fn() { _ = empty[0] }) { return -4 }
            if !ExpectPanic("index out of bounds", fn() { _ = zst[5] }) { return -5 }
            if !ExpectPanic("index out of bounds", fn() { zst[5] = () }) { return -6 }
            if !ExpectPanic("slice bounds out of range", fn() { _ = arr[1:4] }) { return -7 }
            if !ExpectPanic("slice bounds out of range", fn() { _ = arr[2:1] }) { return -8 }

            // Phase-1 OOB in MultiAssign must not mutate earlier targets!
            a := 55
            if !ExpectPanic("index out of bounds", fn() { a, arr[idx] = 1, 2 }) { return -9 }
            if a != 55 { return -10 }

            return 1
        }
    "#;

    let mut out = mink_driver::check_source("m2a_oob.mink", src);
    assert!(
        !out.has_errors(),
        "unexpected errors:\n{}",
        out.render_diagnostics_plain()
    );
    let mir = out.mir.as_mut().expect("MIR missing");
    let oob_jit = mink_codegen::JitProgram::compile_with_symbols(
        mir,
        &[
            (
                "mink_rt_bounds_check",
                recoverable_bounds_check as *const u8,
            ),
            (
                "mink_rt_slice_bounds_check",
                recoverable_slice_bounds_check as *const u8,
            ),
        ],
        &mut out.diagnostics,
    )
    .expect("recoverable-bounds-check JIT compilation failed");
    assert_eq!(oob_jit.call_i64("RunOob"), 1);
}

#[test]
fn exec_macros_with_aliases_newtypes_and_arrays() {
    let prog = jit!(
        r#"
            package main

            const Count = 4

            type Offset int
            type OffAlias = Offset

            // Exercises demand-driven sema for Const, TypeAlias, Newtype, and `[N]T` inside macro JIT!
            macro MakeArraySum() Ast {
                var seed [Count]OffAlias = [Count]OffAlias{OffAlias(10), OffAlias(20), OffAlias(30), OffAlias(40)}
                _ = seed
                return ast_parse_decls(
                    "fn Computed() int { var arr [Count]OffAlias = [Count]OffAlias{OffAlias(10), OffAlias(20), OffAlias(30), OffAlias(40)}; total := OffAlias(0); for _, v := range arr { total = total + v }; return int(total) }",
                )
            }

            MakeArraySum!()

            fn Run() int {
                return Computed()
            }
        "#
    );
    assert_eq!(prog.call_i64("Run"), 100);
}

// ============================================================================
// 5. >512B Extended GC Bitmap Stress Tests (Stack, Heap, Slices, Maps, Chans, Go)
// ============================================================================

#[test]
fn exec_gc_extended_bitmap_arrays_over_512_bytes() {
    let prog = jit!(
        r#"
            package main

            import "std/fmt"

            type PadThenStr struct {
                Pad [64]int
                Tail string
            }

            fn FreshStr(tag string, n int) string {
                return tag + "-" + fmt.Sprintf("%v", n)
            }

            fn Churn() {
                i := 0
                for i < 200 {
                    _ = "garbage-" + fmt.Sprintf("%v", i)
                    i += 1
                }
                gc()
            }

            fn MakeHeapPadThenStr() *PadThenStr {
                p := PadThenStr{Pad: [0; 64], Tail: FreshStr("pad-heap", 777)}
                return &p
            }

            // Small-span (>512B, <=2048B) heap-promoted array interior slice
            fn MakeSmallSpanTailSlice() []string {
                arr := ["init"; 100]
                arr[0] = FreshStr("sm", 0)
                arr[32] = FreshStr("sm", 32)
                arr[70] = FreshStr("sm", 70)
                arr[99] = FreshStr("sm", 99)
                return arr[70:100]
            }

            // Large-span (>2048B) heap-promoted array interior slice
            fn MakeLargeSpanTailSlice() []string {
                arr := ["init"; 200]
                arr[0] = FreshStr("lg", 0)
                arr[150] = FreshStr("lg", 150)
                arr[199] = FreshStr("lg", 199)
                return arr[150:200]
            }

            fn Worker(done chan string, big [100]string) {
                Churn()
                done <- big[99]
            }

            fn Run() int {
                // 1. Stack-rooted [100]string (1600B) and [200]string (3200B) surviving GC
                s100 := ["z"; 100]
                s100[0] = FreshStr("s100", 0)
                s100[31] = FreshStr("s100", 31)
                s100[32] = FreshStr("s100", 32)
                s100[63] = FreshStr("s100", 63)
                s100[64] = FreshStr("s100", 64)
                s100[99] = FreshStr("s100", 99)

                s200 := ["z"; 200]
                s200[0] = FreshStr("s200", 0)
                s200[128] = FreshStr("s200", 128)
                s200[199] = FreshStr("s200", 199)

                // Self-assign on >512B pointer-bearing array
                s100 = s100

                // 2. Struct with ptr_bitmap == 0 and ext_ptr_bitmap == [1] on stack & heap!
                stackPad := PadThenStr{Pad: [0; 64], Tail: FreshStr("pad-stack", 555)}
                heapPad := MakeHeapPadThenStr()

                // 3. Interior-pointer slices into small-span (1600B) & large-span (3200B) heap arrays
                smTail := MakeSmallSpanTailSlice()
                lgTail := MakeLargeSpanTailSlice()
                endZero := s100[100:100]

                // 4. Slice of >512B arrays (`[][100]string`): make + append + grow + GC
                list := make([][100]string, 1)
                list = append(list, s100)
                s100b := ["y"; 100]
                s100b[98] = FreshStr("list2", 98)
                list = append(list, s100b)

                // 5. Map with >512B array values (`map[string][100]string`) + GC
                mp := make(map[string][100]string)
                mp["k1"] = s100
                mp["k2"] = s100b

                // 6. Channel with >512B array elements (`chan [100]string`) + GC
                ch := make(chan [100]string, 2)
                ch <- s100
                ch <- s100b

                // 7. Option[[100]string] (payload_offset == 8 shifts bitmap across word 63 -> 64!)
                opt := Some(s100)

                // 8. Goroutine spawning with >512B array arg (pack layout ext_ptr_bitmap!)
                done := make(chan string, 1)
                go Worker(done, s100)

                // Force multiple GC cycles with heap churn
                Churn()
                Churn()

                // Verify every single string past byte 512 survived intact!
                if s100[0] != "s100-0" || s100[31] != "s100-31" || s100[32] != "s100-32" { return -1 }
                if s100[63] != "s100-63" || s100[64] != "s100-64" || s100[99] != "s100-99" { return -2 }
                if s200[0] != "s200-0" || s200[128] != "s200-128" || s200[199] != "s200-199" { return -3 }
                if stackPad.Tail != "pad-stack-555" { return -4 }
                if heapPad.Tail != "pad-heap-777" { return -5 }
                if smTail[0] != "sm-70" || smTail[29] != "sm-99" { return -6 }
                if lgTail[0] != "lg-150" || lgTail[49] != "lg-199" { return -7 }
                if len(endZero) != 0 || cap(endZero) != 0 { return -8 }
                if list[0][99] != "s100-99" || list[1][98] != "list2-98" { return -9 }

                match mp["k1"] {
                    Some(v) => {
                        if v[99] != "s100-99" { return -10 }
                    }
                    None => { return -11 }
                }
                match mp["k2"] {
                    Some(v) => {
                        if v[98] != "list2-98" { return -12 }
                    }
                    None => { return -13 }
                }

                match <-ch {
                    Some(v) => {
                        if v[99] != "s100-99" { return -14 }
                    }
                    None => { return -15 }
                }
                match <-ch {
                    Some(v) => {
                        if v[98] != "list2-98" { return -16 }
                    }
                    None => { return -17 }
                }

                match opt {
                    Some(v) => {
                        if v[64] != "s100-64" || v[99] != "s100-99" { return -18 }
                    }
                    None => { return -19 }
                }

                match <-done {
                    Some(s) => {
                        if s != "s100-99" { return -20 }
                    }
                    None => { return -21 }
                }

                // 9. Concurrent write-barrier stress on heap `[100]string` past byte 512
                heapArr := ["w"; 100]
                heapPtr := &heapArr
                stressDone := make(chan int, 1)
                go fn() {
                    j := 0
                    for j < 20 {
                        Churn()
                        j += 1
                    }
                    stressDone <- 1
                }()
                k := 0
                for k < 50 {
                    fresh := ["wb"; 100]
                    fresh[95] = FreshStr("wb", k)
                    *heapPtr = fresh
                    k += 1
                }
                _ = <-stressDone
                Churn()
                if (*heapPtr)[95] != "wb-49" { return -22 }

                return 1
            }
        "#
    );
    assert_eq!(prog.call_i64("Run"), 1);
}

// ============================================================================
// 6. AOT Object Compilation & ELF Linking Test (No Binary Execution)
// ============================================================================

#[test]
fn aot_links_m2a_aliases_newtypes_arrays_and_ext_gc() {
    let obj_bytes = compile_aot_object!(
        r#"
            package main

            import "std/fmt"

            const Size = 100

            type ExitCode int
            type CodeAlias = ExitCode

            type PadStr struct {
                Pad [64]int
                Msg string
            }

            impl ExitCode {
                fn Ok() ExitCode {
                    return ExitCode(0)
                }
            }

            fn main() CodeAlias {
                a := [0; 256]
                b := a
                big := ["aot"; Size]
                big[99] = "ok-" + fmt.Sprintf("%v", len(b))
                ps := PadStr{Pad: [0; 64], Msg: big[99]}

                sl := make([][Size]string, 1)
                sl = append(sl, big)

                mp := make(map[string][Size]string)
                mp["x"] = big

                ch := make(chan [Size]string, 1)
                ch <- big
                _ = <-ch

                // Trigger write barrier on >512B heap array
                hp := &big
                *hp = sl[0]

                gc()
                fmt.Println(ps.Msg)
                return ExitCode.Ok()
            }
        "#
    );
    assert!(obj_bytes.len() > 256);

    let rt_lib = mink_codegen::find_runtime_staticlib()
        .expect("libmink_rt.a should exist; build with `cargo build -p mink-rt`");
    let exe_path = unique_temp_path("m2a_bin");
    let link_res = mink_codegen::link_executable(&obj_bytes, &exe_path, &rt_lib);
    assert!(
        link_res.is_ok(),
        "linking M2a executable failed: {:?}",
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

// ============================================================================
// 7. M2a Iteration 2 Regression Suite (FIX-1 through FIX-12)
// ============================================================================

#[test]
fn exec_and_mir_fix1_indirect_array_escape_promotion() {
    let src = r#"
        package main

        type Box struct {
            Arr [10]int
        }

        impl Box {
            fn Tail(*self) []int {
                k := 0
                for k < 1 { k += 1 }
                for k > 0 { k -= 1 }
                return self.Arr[2:5]
            }

            fn ReadAsync(*self, done chan int) {
                k := 0
                for k < 1 { k += 1 }
                for k > 0 { k -= 1 }
                done <- self.Arr[7]
            }
        }

        fn ClobberStack(depth int) int {
            buf := [999999; 256]
            if depth <= 0 {
                return buf[0] + buf[128] + buf[255]
            }
            return buf[depth % 256] + ClobberStack(depth - 1)
        }

        fn SliceViaDeref(n int) []int {
            arr := [10]int{10, 11, 12, 13, 14, 15, 16, 17, 18, 19}
            k := 0
            for k < n { k += 1 }
            for k > 0 { k -= 1 }
            p := &arr
            return (*p)[2:5]
        }

        fn SliceStructFieldViaPtr(n int) []int {
            b := Box{Arr: [10]int{20, 21, 22, 23, 24, 25, 26, 27, 28, 29}}
            k := 0
            for k < n { k += 1 }
            for k > 0 { k -= 1 }
            p := &b
            return p.Arr[2:5]
        }

        fn ElemPtrViaDeref(n int) *int {
            arr := [10]int{30, 31, 32, 33, 34, 35, 36, 37, 38, 39}
            k := 0
            for k < n { k += 1 }
            for k > 0 { k -= 1 }
            p := &arr
            return &(*p)[3]
        }

        fn ElemPtrViaSliceOfArray(n int) *int {
            arr := [10]int{60, 61, 62, 63, 64, 65, 66, 67, 68, 69}
            k := 0
            for k < n { k += 1 }
            for k > 0 { k -= 1 }
            s := arr[:]
            return &s[4]
        }

        fn SliceViaMethodAutoAddrOf() []int {
            b := Box{Arr: [10]int{40, 41, 42, 43, 44, 45, 46, 47, 48, 49}}
            k := 0
            for k < 1 { k += 1 }
            for k > 0 { k -= 1 }
            return b.Tail()
        }

        fn SliceHelper(p *[10]int) []int {
            k := 0
            for k < 1 { k += 1 }
            for k > 0 { k -= 1 }
            return (*p)[2:5]
        }

        fn SliceViaHelperFn() []int {
            arr := [10]int{50, 51, 52, 53, 54, 55, 56, 57, 58, 59}
            k := 0
            for k < 1 { k += 1 }
            for k > 0 { k -= 1 }
            return SliceHelper(&arr)
        }

        fn SpawnAutoAddrOf() chan int {
            b := Box{Arr: [10]int{70, 71, 72, 73, 74, 75, 76, 77, 78, 79}}
            done := make(chan int, 1)
            go b.ReadAsync(done)
            return done
        }

        fn Run() int {
            s1 := SliceViaDeref(1)
            s2 := SliceStructFieldViaPtr(1)
            p3 := ElemPtrViaDeref(1)
            p4 := ElemPtrViaSliceOfArray(1)
            s5 := SliceViaMethodAutoAddrOf()
            s6 := SliceViaHelperFn()
            ch7 := SpawnAutoAddrOf()

            _ = ClobberStack(24)
            gc()
            _ = ClobberStack(24)
            gc()

            if s1[0] != 12 || s1[1] != 13 || s1[2] != 14 { return -1 }
            if s2[0] != 22 || s2[1] != 23 || s2[2] != 24 { return -2 }
            if *p3 != 33 { return -3 }
            if *p4 != 64 { return -4 }
            if s5[0] != 42 || s5[1] != 43 || s5[2] != 44 { return -5 }
            if s6[0] != 52 || s6[1] != 53 || s6[2] != 54 { return -6 }
            match <-ch7 {
                Some(v) => {
                    if v != 77 { return -7 }
                }
                None => { return -8 }
            }
            return 1
        }
    "#;

    let mut out = mink_driver::check_source("fix1.mink", src);
    assert!(
        !out.has_errors(),
        "unexpected errors:\n{}",
        out.render_diagnostics_plain()
    );
    let mir = out.mir.as_ref().expect("MIR should be produced");
    for (fn_name, local_name) in [
        ("SliceViaDeref", "arr"),
        ("SliceStructFieldViaPtr", "b"),
        ("ElemPtrViaDeref", "arr"),
        ("ElemPtrViaSliceOfArray", "arr"),
        ("SliceViaMethodAutoAddrOf", "b"),
        ("SliceViaHelperFn", "arr"),
        ("SpawnAutoAddrOf", "b"),
    ] {
        let f = mir
            .functions
            .iter()
            .find(|f| f.name == fn_name)
            .unwrap_or_else(|| panic!("missing MIR function `{fn_name}`"));
        let loc = f
            .locals
            .iter()
            .find(|l| l.name == local_name)
            .unwrap_or_else(|| panic!("missing local `{local_name}` in `{fn_name}`"));
        assert_eq!(
            loc.storage,
            mink_sema::Storage::Heap,
            "expected `{fn_name}::{local_name}` to be heap-promoted"
        );
    }

    let jit = out.compile_jit().expect("JIT should succeed");
    assert_eq!(jit.call_i64("Run"), 1);
}

#[test]
fn exec_fix2_non_escaping_stack_array_slice_gc_rooting() {
    let prog = jit!(
        r#"
            package main

            import "std/fmt"

            type Holder struct {
                Arr [100]string
            }

            fn Fresh(a string, b string) string {
                return a + b
            }

            fn TrashHeap() {
                i := 0
                for i < 2000 {
                    _ = fmt.Sprintf("garbage-%d", i)
                    i += 1
                }
                gc()
                gc()
                gc()
            }

            fn Run() int {
                // Standalone non-escaping stack array sliced past byte 512; `arr` is dead at `TrashHeap()`.
                arr := [""; 100]
                arr[75] = Fresh("hello-", "world")
                s := arr[70:80]
                TrashHeap()
                if s[5] != "hello-world" {
                    return -1
                }

                // Struct-embedded non-escaping stack array sliced past byte 512.
                h := Holder{Arr: [""; 100]}
                h.Arr[85] = Fresh("struct-", "slice")
                hs := h.Arr[80:90]
                TrashHeap()
                if hs[5] != "struct-slice" {
                    return -2
                }

                return 1
            }
        "#
    );
    assert_eq!(prog.call_i64("Run"), 1);
}

#[test]
fn exec_fix3_by_value_aggregate_param_gc_rooting() {
    let prog = jit!(
        r#"
            package main

            import "std/fmt"

            type Runner interface {
                fn Go(self) string
            }

            type BigArr [100]string

            impl Runner for BigArr {
                fn Go(self) string {
                    k := 0
                    for k < 3 {
                        self[95 + k] = "vtable_fresh_" + fmt.Sprintf("%d", 95 + k)
                        k += 1
                    }
                    TrashHeap()
                    return self[97]
                }
            }

            fn TrashHeap() {
                i := 0
                for i < 2500 {
                    _ = fmt.Sprintf("churn_payload_%d", i)
                    i += 1
                }
                gc()
                gc()
                gc()
            }

            fn MutateParamAndGc(a [100]string) string {
                k := 0
                for k < 3 {
                    a[90 + k] = "fresh_param_" + fmt.Sprintf("%d", 90 + k)
                    k += 1
                }
                TrashHeap()
                return a[92]
            }

            fn MakeHeapArr() *[100]string {
                arr := ["init"; 100]
                arr[99] = "precious_val_" + fmt.Sprintf("%d", 42)
                return &arr
            }

            fn ReadAfterOverwrite(a [100]string, p *[100]string) string {
                i := 0
                for i < 100 {
                    (*p)[i] = "wiped"
                    i += 1
                }
                TrashHeap()
                return a[99]
            }

            fn WorkerMutate(a [100]string, done chan string) {
                a[99] = "go_fresh_" + fmt.Sprintf("%d", 777)
                TrashHeap()
                done <- a[99]
            }

            fn Run() int {
                // 1. Direct call mutating by-value aggregate param across GC.
                orig := ["old"; 100]
                if MutateParamAndGc(orig) != "fresh_param_92" {
                    return -1
                }
                if orig[92] != "old" {
                    return -2
                }

                // 2. Direct call reading unmutated by-value copy after overwriting original `*p`.
                p := MakeHeapArr()
                if ReadAfterOverwrite(*p, p) != "precious_val_42" {
                    return -3
                }

                // 3. Goroutine mutating by-value aggregate param across GC.
                done := make(chan string, 1)
                go WorkerMutate(orig, done)
                match <-done {
                    Some(v) => {
                        if v != "go_fresh_777" { return -4 }
                    }
                    None => { return -5 }
                }

                // 4. Dynamic vtable dispatch with value-receiver aggregate mutating `self` across GC.
                var r Runner = BigArr(["base"; 100])
                if r.Go() != "vtable_fresh_97" {
                    return -6
                }

                // 5. Indirect fn-value call passing by-value aggregate param across GC.
                f := MutateParamAndGc
                if f(orig) != "fresh_param_92" {
                    return -7
                }

                // 6. Goroutine via indirect fn-value passing by-value aggregate param across GC.
                done2 := make(chan string, 1)
                wf := WorkerMutate
                go wf(orig, done2)
                match <-done2 {
                    Some(v) => {
                        if v != "go_fresh_777" { return -8 }
                    }
                    None => { return -9 }
                }

                return 1
            }
        "#
    );
    assert_eq!(prog.call_i64("Run"), 1);
}

#[test]
fn exec_fix4_self_aliasing_array_lit_assignment() {
    let prog = jit!(
        r#"
            package main

            fn Bump(p *int) int {
                *p = *p + 1
                return *p
            }

            fn Run() int {
                // 2-element int swap
                arr := [2]int{10, 20}
                arr = [2]int{arr[1], arr[0]}
                if arr[0] != 20 || arr[1] != 10 { return -1 }

                // 3-element int rotation
                rot := [3]int{10, 20, 30}
                rot = [3]int{rot[2], rot[0], rot[1]}
                if rot[0] != 30 || rot[1] != 10 || rot[2] != 20 { return -2 }

                // String array self-aliasing swap & rotation
                s := [2]string{"first", "second"}
                s = [2]string{s[1], s[0]}
                if s[0] != "second" || s[1] != "first" { return -3 }

                s3 := [3]string{"a", "b", "c"}
                s3 = [3]string{s3[2], s3[0], s3[1]}
                if s3[0] != "c" || s3[1] != "a" || s3[2] != "b" { return -4 }

                // Nested 2D array swap
                mat := [2][2]int{[2]int{1, 2}, [2]int{3, 4}}
                mat = [2][2]int{mat[1], mat[0]}
                if mat[0][0] != 3 || mat[0][1] != 4 || mat[1][0] != 1 || mat[1][1] != 2 {
                    return -5
                }

                // Pointer deref self-aliasing swap
                p := &arr
                *p = [2]int{(*p)[1], (*p)[0]}
                if arr[0] != 10 || arr[1] != 20 { return -6 }

                // Left-to-right element snapshot order when later element mutates earlier variable
                x := 10
                ord := [2]int{x, Bump(&x)}
                if ord[0] != 10 || ord[1] != 11 { return -7 }

                return 1
            }
        "#
    );
    assert_eq!(prog.call_i64("Run"), 1);
}

#[test]
fn diag_fix5_array_size_and_gc_limit_overflows() {
    // 5a: Untyped integer & float ArrayRepeat must emit E0403 after defaulting.
    for (label, src) in [
        (
            "untyped_int_repeat",
            r#"
                package main
                fn MakeHuge() int {
                    huge := [0; 300000000]
                    return huge[0]
                }
            "#,
        ),
        (
            "untyped_float_repeat",
            r#"
                package main
                fn MakeHugeF() f64 {
                    huge := [0.0; 300000000]
                    return huge[0]
                }
            "#,
        ),
        (
            "generic_alias_overflow",
            r#"
                package main
                type Big[T] = [1000000000]T
                fn Take(x Big[int]) int {
                    return x[0]
                }
            "#,
        ),
        (
            "pointer_bearing_over_8mib",
            r#"
                package main
                fn MakeHugePtrs() *[600000]string {
                    arr := [""; 600000]
                    return &arr
                }
            "#,
        ),
        (
            "generic_fn_mono_int_overflow",
            r#"
                package main
                fn Huge[T](x T) [1000000000]T {
                    return [x; 1000000000]
                }
                fn Run() int {
                    _ = Huge[int](1)
                    return 0
                }
            "#,
        ),
        (
            "generic_fn_mono_ptr_over_8mib",
            r#"
                package main
                fn HugePtr[T](x T) [600000]T {
                    return [x; 600000]
                }
                fn Run() int {
                    _ = HugePtr[string]("")
                    return 0
                }
            "#,
        ),
    ] {
        let out = mink_driver::check_source("fix5.mink", src);
        let rendered = out.render_diagnostics_plain();
        assert!(
            out.has_errors() && rendered.contains("E0403"),
            "case `{label}` expected E0403, got:\n{rendered}"
        );
    }

    // Positive controls: pointerless >8 MiB (<= 2 GiB) and exact 8,389,120 B pointer-bearing boundary compile cleanly.
    let ok_src = r#"
        package main
        fn ValidPointerless(x *[10000000]u8) int {
            return len(*x)
        }
        fn ValidExactGcLimit(x *[524320]string) int {
            return len(*x)
        }
    "#;
    let ok = mink_driver::check_source("fix5_ok.mink", ok_src);
    assert!(
        !ok.has_errors(),
        "expected valid boundary arrays to compile cleanly, got:\n{}",
        ok.render_diagnostics_plain()
    );
}

#[test]
fn diag_fix6_bare_type_and_alias_values_rejected() {
    for (label, src) in [
        (
            "bare_type_alias_return",
            r#"
                package main
                type Alias = int
                fn Run() int { return Alias }
            "#,
        ),
        (
            "bare_newtype_return",
            r#"
                package main
                type UserId int
                fn Run() int { return UserId }
            "#,
        ),
        (
            "bare_alias_field_access_no_mir_ice",
            r#"
                package main
                type Point struct { X int }
                type PA = Point
                fn Run() int { return PA.X }
            "#,
        ),
        (
            "lowercase_alias_static_method_no_mir_ice",
            r#"
                package main
                type my_alias = int
                type Box[T] struct { val T }
                impl[T] Box[T] { fn New(x T) Box[T] { return Box[T]{val: x} } }
                fn Run() int { return Box[my_alias].New(42).val }
            "#,
        ),
        (
            "bare_struct_and_enum",
            r#"
                package main
                type Point struct { X int }
                type Color enum { Red }
                fn Run() {
                    _ = Point
                    _ = Color
                }
            "#,
        ),
    ] {
        let out = mink_driver::check_source("fix6.mink", src);
        let rendered = out.render_diagnostics_plain();
        assert!(
            out.has_errors() && rendered.contains("E0214"),
            "case `{label}` expected E0214 (and no silent compile or MIR ICE), got:\n{rendered}"
        );
    }
}

#[test]
fn diag_and_exec_fix7_type_alias_pattern_soundness() {
    // Mismatched concrete alias targets must emit E0206.
    for (label, src, expected_code) in [
        (
            "option_alias_type_arg_mismatch",
            r#"
                package main
                type OptStr = Option[string]
                fn Bad(x Option[int]) int {
                    match x {
                        OptStr.Some(v) => { return v }
                        OptStr.None => { return 0 }
                    }
                }
            "#,
            "E0206",
        ),
        (
            "result_alias_type_arg_mismatch",
            r#"
                package main
                type ResStr = Result[string, int]
                fn Bad(x Result[int, string]) int {
                    match x {
                        ResStr.Ok(v) => { return v }
                        ResStr.Err(_) => { return 0 }
                    }
                }
            "#,
            "E0206",
        ),
        (
            "enum_alias_type_arg_mismatch",
            r#"
                package main
                type Maybe[T] enum { Nothing; Just(T) }
                type MaybeStr = Maybe[string]
                fn Bad(x Maybe[int]) int {
                    match x {
                        MaybeStr.Just(v) => { return v }
                        MaybeStr.Nothing => { return 0 }
                    }
                }
            "#,
            "E0206",
        ),
        (
            "option_unimported_pkg_prefix",
            r#"
                package main
                type IntOpt = Option[int]
                fn Bad(x Option[int]) int {
                    match x {
                        bogus.IntOpt.Some(v) => { return v }
                        IntOpt.None => { return 0 }
                    }
                }
            "#,
            "E0260",
        ),
        (
            "result_unimported_pkg_prefix",
            r#"
                package main
                type IntRes = Result[int, string]
                fn Bad(x Result[int, string]) int {
                    match x {
                        bogus.IntRes.Ok(v) => { return v }
                        IntRes.Err(_) => { return 0 }
                    }
                }
            "#,
            "E0260",
        ),
        (
            "generic_alias_pattern_bound_check",
            r#"
                package main
                type Show interface { fn Show(self) int }
                type BoundedOpt[T Show] = Option[T]
                fn Bad(x Option[int]) int {
                    match x {
                        BoundedOpt.Some(v) => { return v }
                        BoundedOpt.None => { return 0 }
                    }
                }
            "#,
            "E0256",
        ),
    ] {
        let out = mink_driver::check_source("fix7.mink", src);
        let rendered = out.render_diagnostics_plain();
        assert!(
            out.has_errors() && rendered.contains(expected_code),
            "case `{label}` expected {expected_code}, got:\n{rendered}"
        );
    }

    // Valid matching concrete & generic aliases execute cleanly.
    let prog = jit!(
        r#"
            package main

            type IntOpt = Option[int]
            type GenOpt[T] = Option[T]
            type Maybe[T] enum { Nothing; Just(T) }
            type MaybeInt = Maybe[int]
            type MaybeGen[T] = Maybe[T]

            fn Run() int {
                var o IntOpt = Some(10)
                match o {
                    IntOpt.Some(v) => { return v }
                    IntOpt.None => { return 0 }
                }
            }

            fn RunAll() int {
                var o Option[int] = Some(15)
                r1 := 0
                match o {
                    GenOpt.Some(v) => { r1 = v }
                    GenOpt.None => { r1 = 0 }
                }
                var m Maybe[int] = Maybe.Just(27)
                r2 := 0
                match m {
                    MaybeInt.Just(v) => { r2 = v }
                    MaybeInt.Nothing => { r2 = 0 }
                }
                r3 := 0
                match m {
                    MaybeGen.Just(v) => { r3 = v }
                    MaybeGen.Nothing => { r3 = 0 }
                }
                return r1 + r2 + r3
            }
        "#
    );
    assert_eq!(prog.call_i64("Run"), 10);
    assert_eq!(prog.call_i64("RunAll"), 69);
}

#[test]
fn exec_fix8_narrow_const_eval_masking() {
    let prog = jit!(
        r#"
            package main

            type MyU8 u8
            type MyI8 i8
            type Flag bool

            const U8BitNotEq  = (^MyU8(0)) == MyU8(255)
            const U8BitNotDiv = (^MyU8(0)) / MyU8(2)
            const U8AddWrap   = (MyU8(200) + MyU8(100)) == MyU8(44)
            const U8SubWrap   = (MyU8(0) - MyU8(1)) == MyU8(255)
            const I8NegMin    = -MyI8(-128) == MyI8(-128)
            const PlainU8Not  = (^u8(0)) == u8(255)

            fn Run() int {
                var arr [^MyU8(0)]int = [0; 255]
                if len(arr) != 255 { return -1 }
                if !U8BitNotEq { return -2 }
                if int(U8BitNotDiv) != 127 { return -3 }
                if !U8AddWrap { return -4 }
                if !U8SubWrap { return -5 }
                if !I8NegMin { return -6 }
                if !PlainU8Not { return -7 }

                // Bool newtype short-circuit `&&` / `||` (MIR temp typing cleanliness)
                t := Flag(true)
                f := Flag(false)
                if !(t && t) { return -8 }
                if t && f { return -9 }
                if !(f || t) { return -10 }
                return 1
            }
        "#
    );
    assert_eq!(prog.call_i64("Run"), 1);
}

#[test]
fn exec_fix9_run_main_newtype_exit_code_and_unit() {
    let mut out_int = mink_driver::check_source(
        "main_exit_int.mink",
        r#"
            package main
            type ExitCode int
            fn main() ExitCode { return ExitCode(42) }
        "#,
    );
    assert!(
        !out_int.has_errors(),
        "unexpected errors:\n{}",
        out_int.render_diagnostics_plain()
    );
    assert_eq!(out_int.run_main(vec![]), Ok(42));

    let mut out_i32 = mink_driver::check_source(
        "main_exit_i32.mink",
        r#"
            package main
            type Code32 i32
            fn main() Code32 { return Code32(7) }
        "#,
    );
    assert!(
        !out_i32.has_errors(),
        "unexpected errors:\n{}",
        out_i32.render_diagnostics_plain()
    );
    assert_eq!(out_i32.run_main(vec![]), Ok(7));

    let mut out_unit = mink_driver::check_source(
        "main_exit_unit.mink",
        r#"
            package main
            type Empty ()
            type GenUnit[T] ()
            fn MakeUnit[T]() GenUnit[T] { return GenUnit[T](()) }
            fn main() Empty {
                _ = MakeUnit[int]()
                return Empty(())
            }
        "#,
    );
    assert!(
        !out_unit.has_errors(),
        "unexpected errors:\n{}",
        out_unit.render_diagnostics_plain()
    );
    assert_eq!(out_unit.run_main(vec![]), Ok(0));
}

#[test]
fn exec_and_diag_fix10_interface_newtype_unwrap() {
    let prog = jit_packages!([
        "io2/io2.mink" => r#"
            package io2

            type Reader interface {
                fn Read(self) int
            }
        "#,
        "main.mink" => r#"
            package main

            import "io2"

            type LocalReader interface {
                fn Read(self) int
            }

            type MyLocal LocalReader
            type MyRemote io2.Reader

            type Box struct {
                V int
            }

            impl LocalReader for Box {
                fn Read(self) int { return self.V }
            }

            impl io2.Reader for Box {
                fn Read(self) int { return self.V * 10 }
            }

            fn Run() int {
                var r LocalReader = Box{V: 7}
                mr := MyLocal(r)
                if LocalReader(mr).Read() != 7 { return -1 }

                var rr io2.Reader = Box{V: 3}
                mrr := MyRemote(rr)
                if io2.Reader(mrr).Read() != 30 { return -2 }

                return 1
            }
        "#,
    ]);
    assert_eq!(prog.call_i64("Run"), 1);

    // Non-object-safe interface conversion emits E0255; unexpected type args emits E0242.
    let bad_obj = mink_driver::check_source(
        "fix10_obj.mink",
        r#"
            package main
            type NonObj interface { fn Clone(self) Self }
            type X struct { V int }
            fn F(x X) { _ = NonObj(x) }
        "#,
    );
    assert!(
        bad_obj.has_errors() && bad_obj.render_diagnostics_plain().contains("E0255"),
        "expected E0255, got:\n{}",
        bad_obj.render_diagnostics_plain()
    );

    let bad_args = mink_driver::check_source(
        "fix10_args.mink",
        r#"
            package main
            type Reader interface { fn Read(self) int }
            type MyReader Reader
            fn F(mr MyReader) { _ = Reader[int](mr) }
        "#,
    );
    assert!(
        bad_args.has_errors() && bad_args.render_diagnostics_plain().contains("E0242"),
        "expected E0242, got:\n{}",
        bad_args.render_diagnostics_plain()
    );
}

#[test]
fn exec_and_diag_fix11_fix12_parser_asi_vs_explicit_semi_and_generic_arg() {
    // Valid multi-line `[N\n]T` inside generic type-arg list + multi-line repeat + index with `[1; 2]`.
    let prog = jit!(
        r#"
            package main

            const N = 4

            type Box[T] struct {
                Val T
            }

            fn Run() int {
                b := Box[[N
                ]int]{Val: [N
                ]int{1, 2, 3, 4}}
                rep := [
                    10;
                    4
                ]
                return b.Val[3] + rep[2]
            }
        "#
    );
    assert_eq!(prog.call_i64("Run"), 14);

    // `m[[1; 2]]` must still parse as `Index` (NOT a generic instantiation).
    let parsed_idx = mink_driver::parse_source(
        "fix12_idx.mink",
        r#"
            package main
            fn F(m [2]int) int {
                return m[[1; 2][0]]
            }
        "#,
    );
    assert!(
        !parsed_idx.has_errors(),
        "unexpected parse errors:\n{}",
        parsed_idx.render_diagnostics_plain()
    );

    // Explicit semicolons in `[4;]int`, `[2;]int{1, 2}`, and `[1; 4;]` must all be rejected!
    for (label, src) in [
        (
            "explicit_semi_in_array_type",
            "package main\ntype Bad = [4;]int\n",
        ),
        (
            "explicit_semi_in_array_lit",
            "package main\nfn F() { _ = [2;]int{1, 2} }\n",
        ),
        (
            "explicit_trailing_semi_in_array_repeat",
            "package main\nfn F() { _ = [1; 4;] }\n",
        ),
        (
            "explicit_semi_in_generic_arg_array_type",
            "package main\ntype Box[T] struct { V T }\nfn F() { _ = Box[[4;]int]{V: [4]int{1, 2, 3, 4}} }\n",
        ),
    ] {
        let parsed = mink_driver::parse_source("fix11.mink", src);
        assert!(
            parsed.has_errors(),
            "case `{label}` must be rejected with a parse error, but parsed cleanly!"
        );
    }
}

#[test]
fn diag_fix_a_composite_and_go_pack_layout_limits() {
    for (label, src) in [
        (
            "bigpad_struct_gc_trunc",
            r#"
                package main
                type BigPad struct {
                    Pad [8500000]u8
                    S   string
                }
                fn Run() int { return 0 }
            "#,
        ),
        (
            "array_of_bigpad_gc_trunc",
            r#"
                package main
                type BigPad struct {
                    Pad [8500000]u8
                    S   string
                }
                fn F(p *[2]BigPad) int { return len(*p) }
            "#,
        ),
        (
            "two_arr_struct_gc_trunc",
            r#"
                package main
                type TwoArr struct {
                    A [500000]string
                    B [500000]string
                }
                fn F(p *TwoArr) int { return len(p.A) }
            "#,
        ),
        (
            "shifted_boundary_struct_gc_trunc",
            r#"
                package main
                type ShiftedBoundary struct {
                    A   int
                    B   int
                    Arr [524320]string
                }
                fn F(p *ShiftedBoundary) int { return len(p.Arr) }
            "#,
        ),
        (
            "tuple_shifted_boundary_gc_trunc",
            r#"
                package main
                fn F() int {
                    t := ("hdr", [""; 524320])
                    return len(t.1)
                }
            "#,
        ),
        (
            "tuple_alias_shifted_boundary_gc_trunc",
            r#"
                package main
                type BadTup = (string, [524320]string)
                fn Run() int { return 0 }
            "#,
        ),
        (
            "big_enum_gc_trunc",
            r#"
                package main
                type BigEnum enum {
                    Empty
                    Full([8500000]u8, string)
                }
                fn Run() int { return 0 }
            "#,
        ),
        (
            "overlap_struct_size_overflow",
            r#"
                package main
                type Overlap struct {
                    A [200000000]int
                    B [200000000]int
                    C [200000000]int
                    D int
                    E int
                }
                fn ReadDE(p *Overlap) int { return p.D + p.E }
            "#,
        ),
        (
            "two_big_ints_over_2gib",
            r#"
                package main
                type TwoBig struct {
                    A [200000000]int
                    B [200000000]int
                }
                fn Run() int { return 0 }
            "#,
        ),
        (
            "go_pack_direct_two_arr_gc_trunc",
            r#"
                package main
                fn WorkerTwoArr(a [500000]string, b [500000]string, gate chan int, done chan string) {
                    _ = (a, b, gate, done)
                }
                fn Launch(a [500000]string, b [500000]string, gate chan int, done chan string) {
                    go WorkerTwoArr(a, b, gate, done)
                }
            "#,
        ),
        (
            "go_pack_dynamic_shifted_gc_trunc",
            r#"
                package main
                type Runner interface {
                    fn Go(self, arr [524320]string)
                }
                fn Launch(r Runner, arr [524320]string) {
                    go r.Go(arr)
                }
            "#,
        ),
        (
            "go_pack_indirect_shifted_gc_trunc",
            r#"
                package main
                fn Launch(f fn([524320]string), arr [524320]string) {
                    go f(arr)
                }
            "#,
        ),
        (
            "go_pack_direct_size_overflow",
            r#"
                package main
                fn BigWorker(a [200000000]int, b [200000000]int) {
                    _ = (a, b)
                }
                fn Launch(a [200000000]int, b [200000000]int) {
                    go BigWorker(a, b)
                }
            "#,
        ),
        (
            "unused_alias_generic_struct_overflow",
            r#"
                package main
                type Wrap[T] struct { A [1000000000]T }
                type Bad = Wrap[int]
                fn Run() int { return 0 }
            "#,
        ),
        (
            "unused_alias_generic_newtype_gc_trunc",
            r#"
                package main
                type BigN[T] [600000]T
                type Bad = BigN[string]
                fn Run() int { return 0 }
            "#,
        ),
        (
            "unused_holder_generic_struct_gc_trunc",
            r#"
                package main
                type Wrap[T] struct { A [600000]T }
                type Holder struct { W Wrap[string] }
                fn Run() int { return 0 }
            "#,
        ),
        (
            "zero_len_array_of_overflow_struct",
            r#"
                package main
                type Wrap[T] struct { A [1000000000]T }
                fn Zero[T]() [0]T { return [0]T{} }
                fn Run() int {
                    _ = Zero[Wrap[int]]()
                    return 0
                }
            "#,
        ),
        (
            "zero_len_array_alias_of_overflow_struct",
            r#"
                package main
                type Wrap[T] struct { A [1000000000]T }
                type Bad = [0]Wrap[int]
                fn Run() int { return 0 }
            "#,
        ),
        (
            "generic_struct_mono_two_arr_gc_trunc",
            r#"
                package main
                type Pair[T] struct {
                    A [500000]T
                    B [500000]T
                }
                fn Check[T](p *Pair[T]) int { return len(p.A) }
                fn Run(p *Pair[string]) int { return Check[string](p) }
            "#,
        ),
    ] {
        let out = mink_driver::check_source("fix_a.mink", src);
        let rendered = out.render_diagnostics_plain();
        assert!(
            out.has_errors() && rendered.contains("E0403") && out.mir.is_none(),
            "case `{label}` expected E0403 with mir=None, got:\n{rendered}"
        );
    }

    // Positive controls that MUST remain valid (<= 2 GiB and every pointer < 8_389_120 bytes).
    let ok_src = r#"
        package main

        type FrontPtr struct {
            S   string
            Pad [10000000]u8
        }

        fn ValidFrontPtr(p *FrontPtr) int {
            return len(p.Pad)
        }

        fn ValidArr1FrontPtr(p *[1]FrontPtr) int {
            return len(*p)
        }

        fn ValidOptExactBoundary(p *Option[[524320]string]) int {
            _ = p
            return 1
        }

        fn ValidArrays(
            a *[524320]string,
            b *[1048640]*int,
            c *[10000000]u8,
            d *[268435455]int,
        ) int {
            return len(*a) + len(*b) + len(*c) + len(*d)
        }
    "#;
    let ok = mink_driver::check_source("fix_a_ok.mink", ok_src);
    assert!(
        !ok.has_errors() && ok.mir.is_some(),
        "expected valid positive controls to compile cleanly, got:\n{}",
        ok.render_diagnostics_plain()
    );
}

#[test]
fn exec_and_diag_fix_c_narrow_int_lit_const_eval_masking() {
    let prog = jit!(
        r#"
            package main

            type MyU8 u8
            type MyI8 i8
            type MyI16 i16
            type MyI32 i32

            const OverU8 MyU8   = 256
            const OverU8EqConst = OverU8 == MyU8(0)
            const CmpLitRhs     = MyU8(0) == 256
            const CmpLitLhs     = 256 == MyU8(0)
            const ShiftHalf     = OverU8 >> 1
            const DivHalf       = OverU8 / MyU8(2)
            const ModTen        = OverU8 % MyU8(10)
            const DivConst MyU8 = 1000 / 10
            const OverI8 MyI8   = 200
            const OverI8EqConst = OverI8 == MyI8(-56)
            const MinI8 MyI8    = -128
            const MinI16 MyI16  = -32768
            const MinI32 MyI32  = -2147483648
            const PlainU8 u8    = 300
            const PlainU8Eq     = PlainU8 == u8(44)
            const Big64         = 1 << 40

            fn Run() int {
                if !OverU8EqConst { return -1 }
                if OverU8 != MyU8(0) { return -2 }
                if !CmpLitRhs || !CmpLitLhs { return -3 }
                if int(ShiftHalf) != 0 { return -4 }
                if int(DivHalf) != 0 { return -5 }
                if int(ModTen) != 0 { return -6 }
                var rtDiv MyU8 = 1000 / 10
                if int(DivConst) != 23 || DivConst != rtDiv { return -7 }
                if !OverI8EqConst || OverI8 != MyI8(-56) { return -8 }
                if int(MinI8) != -128 { return -9 }
                if int(MinI16) != -32768 { return -10 }
                if int(MinI32) != -2147483648 { return -11 }
                if !PlainU8Eq || PlainU8 != u8(44) { return -12 }
                if Big64 != 1099511627776 { return -13 }
                var zeroArr [OverU8]int = [0]int{}
                if len(zeroArr) != 0 { return -14 }
                return 1
            }
        "#
    );
    assert_eq!(prog.call_i64("Run"), 1);

    // Narrow wrapped signed literal `-56` must be rejected by E0402 as negative array length.
    let neg_arr = mink_driver::check_source(
        "fix_c_neg.mink",
        r#"
            package main
            type MyI8 i8
            const OverI8 MyI8 = 200
            fn Bad() int {
                var a [OverI8]int = [0; 1]
                return len(a)
            }
        "#,
    );
    let rendered = neg_arr.render_diagnostics_plain();
    assert!(
        neg_arr.has_errors() && rendered.contains("E0402"),
        "expected E0402 for [OverI8]int where OverI8 == -56, got:\n{rendered}"
    );

    // Wrapped literal divisor `256` as MyU8 == `0` must be rejected by E0291 (div-by-zero).
    let div_zero = mink_driver::check_source(
        "fix_c_div0.mink",
        r#"
            package main
            type MyU8 u8
            const Bad MyU8 = 100 / 256
        "#,
    );
    let rendered_div = div_zero.render_diagnostics_plain();
    assert!(
        div_zero.has_errors() && rendered_div.contains("E0291"),
        "expected E0291 for `const Bad MyU8 = 100 / 256`, got:\n{rendered_div}"
    );
}

#[test]
fn exec_and_diag_fix_d_generic_type_alias_assoc_types() {
    let prog = jit_packages!([
        "iterpkg/iterpkg.mink" => r#"
            package iterpkg

            type Iter interface {
                type Item
                fn Next(self) Option[Self.Item]
            }

            type AliasItem[T Iter] = T.Item
            type IterOpt[T Iter] = Option[T.Item]
        "#,
        "main.mink" => r#"
            package main

            import "iterpkg"

            type LocalIter interface {
                type Item
                fn Next(self) Option[Self.Item]
            }

            type LocalAlias[T LocalIter] = T.Item
            type LocalOpt[T LocalIter] = Option[T.Item]
            type CrossAlias[T iterpkg.Iter] = T.Item
            type CrossOpt[T iterpkg.Iter] = Option[T.Item]

            type LocalIntIter struct {
                V int
            }

            type CrossIntIter struct {
                V int
            }

            impl LocalIter for LocalIntIter {
                type Item = int
                fn Next(self) Option[int] { return Some(self.V) }
            }

            impl iterpkg.Iter for CrossIntIter {
                type Item = int
                fn Next(self) Option[int] { return Some(self.V * 2) }
            }

            type ConcreteLocalItem = LocalAlias[LocalIntIter]

            fn TakeLocal(x LocalAlias[LocalIntIter], opt LocalOpt[LocalIntIter]) ConcreteLocalItem {
                match opt {
                    Some(v) => { return x + v }
                    None => { return x }
                }
            }

            fn TakeCross[T iterpkg.Iter](it T, fallback CrossAlias[T]) iterpkg.AliasItem[T] {
                var o CrossOpt[T] = it.Next()
                match o {
                    Some(v) => { return v }
                    None => { return fallback }
                }
            }

            fn TakePkgOpt(o iterpkg.IterOpt[CrossIntIter]) int {
                match o {
                    Some(v) => { return v }
                    None => { return 0 }
                }
            }

            fn Run() int {
                lit := LocalIntIter{V: 10}
                cit := CrossIntIter{V: 10}
                a := TakeLocal(5, lit.Next())
                b := TakeCross[CrossIntIter](cit, 1)
                c := TakePkgOpt(Some(7))
                return a + b + c
            }
        "#,
    ]);
    assert_eq!(prog.call_i64("Run"), 42);

    // Unknown associated type in generic alias MUST still emit E0257.
    let bad_assoc = mink_driver::check_source(
        "fix_d_bad.mink",
        r#"
            package main
            type Iter interface {
                type Item
                fn Next(self) Option[Self.Item]
            }
            type BadAlias[T Iter] = T.Missing
        "#,
    );
    let rendered = bad_assoc.render_diagnostics_plain();
    assert!(
        bad_assoc.has_errors() && rendered.contains("E0257"),
        "expected E0257 for unknown assoc type in alias, got:\n{rendered}"
    );

    // Duplicate associated type on an interface MUST still emit exact single E0251.
    let dup_assoc = mink_driver::check_source(
        "fix_d_dup.mink",
        r#"
            package main
            type DupIter interface {
                type Item
                type Item
                fn Next(self) Option[Self.Item]
            }
            type AliasItem[T DupIter] = T.Item
        "#,
    );
    let e0251_count = dup_assoc
        .diagnostics
        .iter()
        .filter(|d| d.code.as_deref() == Some("E0251"))
        .count();
    assert_eq!(
        e0251_count,
        1,
        "expected exact single E0251 for duplicate associated type, got:\n{}",
        dup_assoc.render_diagnostics_plain()
    );
}

#[test]
fn exec_and_diag_fix_e_layout_iterative_and_reentry() {
    // 1. Valid `G9[u8]` (1024 B, depth 12) and `Small { Tree F9[Z]; X int }` MUST compute exact
    //    non-zero layouts, copy `*dst = *src` accurately in JIT, and never panic in codegen.
    let g9_src = r#"
        package main

        type A[T] struct { V T }
        type B[T] struct { V T }
        type G0[T] struct { a A[A[T]]; b B[B[T]] }
        type G1[T] struct { a G0[A[T]]; b G0[B[T]] }
        type G2[T] struct { a G1[A[T]]; b G1[B[T]] }
        type G3[T] struct { a G2[A[T]]; b G2[B[T]] }
        type G4[T] struct { a G3[A[T]]; b G3[B[T]] }
        type G5[T] struct { a G4[A[T]]; b G4[B[T]] }
        type G6[T] struct { a G5[A[T]]; b G5[B[T]] }
        type G7[T] struct { a G6[A[T]]; b G6[B[T]] }
        type G8[T] struct { a G7[A[T]]; b G7[B[T]] }
        type G9[T] struct { a G8[A[T]]; b G8[B[T]] }
        type WrapG9 struct { G G9[u8]; Tag int }

        fn CopyWrap(dst *WrapG9, src *WrapG9) {
            *dst = *src
        }

        fn Run() int {
            var a WrapG9 = default_wrap(1)
            var b WrapG9 = default_wrap(42)
            CopyWrap(&a, &b)
            return a.Tag
        }

        fn default_wrap(tag int) WrapG9 {
            var z G9[u8] = mk_g9(u8(tag))
            return WrapG9{G: z, Tag: tag}
        }

        fn mk_g0[T](v T) G0[T] { return G0[T]{a: A[A[T]]{V: A[T]{V: v}}, b: B[B[T]]{V: B[T]{V: v}}} }
        fn mk_g1[T](v T) G1[T] { return G1[T]{a: mk_g0[A[T]](A[T]{V: v}), b: mk_g0[B[T]](B[T]{V: v})} }
        fn mk_g2[T](v T) G2[T] { return G2[T]{a: mk_g1[A[T]](A[T]{V: v}), b: mk_g1[B[T]](B[T]{V: v})} }
        fn mk_g3[T](v T) G3[T] { return G3[T]{a: mk_g2[A[T]](A[T]{V: v}), b: mk_g2[B[T]](B[T]{V: v})} }
        fn mk_g4[T](v T) G4[T] { return G4[T]{a: mk_g3[A[T]](A[T]{V: v}), b: mk_g3[B[T]](B[T]{V: v})} }
        fn mk_g5[T](v T) G5[T] { return G5[T]{a: mk_g4[A[T]](A[T]{V: v}), b: mk_g4[B[T]](B[T]{V: v})} }
        fn mk_g6[T](v T) G6[T] { return G6[T]{a: mk_g5[A[T]](A[T]{V: v}), b: mk_g5[B[T]](B[T]{V: v})} }
        fn mk_g7[T](v T) G7[T] { return G7[T]{a: mk_g6[A[T]](A[T]{V: v}), b: mk_g6[B[T]](B[T]{V: v})} }
        fn mk_g8[T](v T) G8[T] { return G8[T]{a: mk_g7[A[T]](A[T]{V: v}), b: mk_g7[B[T]](B[T]{V: v})} }
        fn mk_g9[T](v T) G9[T] { return G9[T]{a: mk_g8[A[T]](A[T]{V: v}), b: mk_g8[B[T]](B[T]{V: v})} }
    "#;
    let mut g9_out = mink_driver::check_source("fix_e_g9.mink", g9_src);
    assert!(
        !g9_out.has_errors() && g9_out.mir.is_some(),
        "valid G9[u8] must compile cleanly, got:\n{}",
        g9_out.render_diagnostics_plain()
    );
    {
        let mir = g9_out.mir.as_mut().unwrap();
        let wrap_sid = mir
            .structs
            .iter()
            .find(|s| g9_out.interner.resolve(s.name) == "WrapG9")
            .unwrap()
            .id;
        let wrap_ty = mir.types.struct_ty(wrap_sid, Vec::new());
        let l = mir.layout_of(wrap_ty);
        assert_eq!(l.size, 1024 + 8);
        assert_eq!(l.field_offsets, vec![0, 1024]);
        assert!(!l.layout_aborted);
    }
    let g9_prog = mink_test_support::compile_jit_from_source(g9_src);
    assert_eq!(g9_prog.call_i64("Run"), 42);

    // 2. Valid `Small { Tree F9[Z]; X int }` and `go Worker(a F8[A], b F8[B])` compile & run cleanly.
    let f9_valid_src = r#"
        package main

        type Z struct {}
        type A struct {}
        type B struct {}
        type P[X, Y] struct { L X; R Y }
        type F1[T] = P[P[T, u8], P[T, i8]]
        type F2[T] = P[F1[P[T, u8]], F1[P[T, i8]]]
        type F3[T] = P[F2[P[T, u8]], F2[P[T, i8]]]
        type F4[T] = P[F3[P[T, u8]], F3[P[T, i8]]]
        type F5[T] = P[F4[P[T, u8]], F4[P[T, i8]]]
        type F6[T] = P[F5[P[T, u8]], F5[P[T, i8]]]
        type F7[T] = P[F6[P[T, u8]], F6[P[T, i8]]]
        type F8[T] = P[F7[P[T, u8]], F7[P[T, i8]]]
        type F9[T] = P[F8[P[T, u8]], F8[P[T, i8]]]

        type Small struct { Tree F9[Z]; X int }

        fn mk_f1[T](t T) F1[T] { return P[P[T, u8], P[T, i8]]{L: P[T, u8]{L: t, R: u8(1)}, R: P[T, i8]{L: t, R: i8(2)}} }
        fn mk_f2[T](t T) F2[T] { return P[F1[P[T, u8]], F1[P[T, i8]]]{L: mk_f1[P[T, u8]](P[T, u8]{L: t, R: u8(1)}), R: mk_f1[P[T, i8]](P[T, i8]{L: t, R: i8(2)})} }
        fn mk_f3[T](t T) F3[T] { return P[F2[P[T, u8]], F2[P[T, i8]]]{L: mk_f2[P[T, u8]](P[T, u8]{L: t, R: u8(1)}), R: mk_f2[P[T, i8]](P[T, i8]{L: t, R: i8(2)})} }
        fn mk_f4[T](t T) F4[T] { return P[F3[P[T, u8]], F3[P[T, i8]]]{L: mk_f3[P[T, u8]](P[T, u8]{L: t, R: u8(1)}), R: mk_f3[P[T, i8]](P[T, i8]{L: t, R: i8(2)})} }
        fn mk_f5[T](t T) F5[T] { return P[F4[P[T, u8]], F4[P[T, i8]]]{L: mk_f4[P[T, u8]](P[T, u8]{L: t, R: u8(1)}), R: mk_f4[P[T, i8]](P[T, i8]{L: t, R: i8(2)})} }
        fn mk_f6[T](t T) F6[T] { return P[F5[P[T, u8]], F5[P[T, i8]]]{L: mk_f5[P[T, u8]](P[T, u8]{L: t, R: u8(1)}), R: mk_f5[P[T, i8]](P[T, i8]{L: t, R: i8(2)})} }
        fn mk_f7[T](t T) F7[T] { return P[F6[P[T, u8]], F6[P[T, i8]]]{L: mk_f6[P[T, u8]](P[T, u8]{L: t, R: u8(1)}), R: mk_f6[P[T, i8]](P[T, i8]{L: t, R: i8(2)})} }
        fn mk_f8[T](t T) F8[T] { return P[F7[P[T, u8]], F7[P[T, i8]]]{L: mk_f7[P[T, u8]](P[T, u8]{L: t, R: u8(1)}), R: mk_f7[P[T, i8]](P[T, i8]{L: t, R: i8(2)})} }
        fn mk_f9[T](t T) F9[T] { return P[F8[P[T, u8]], F8[P[T, i8]]]{L: mk_f8[P[T, u8]](P[T, u8]{L: t, R: u8(1)}), R: mk_f8[P[T, i8]](P[T, i8]{L: t, R: i8(2)})} }

        fn CopySmall(dst *Small, src *Small) { *dst = *src }
        fn Worker(a F8[A], b F8[B], ch chan int) {
            _ = a
            _ = b
            ch <- 10
        }

        fn Run() int {
            s1 := Small{Tree: mk_f9[Z](Z{}), X: 1}
            s2 := Small{Tree: mk_f9[Z](Z{}), X: 32}
            CopySmall(&s1, &s2)
            ch := make(chan int, 1)
            go Worker(mk_f8[A](A{}), mk_f8[B](B{}), ch)
            match <-ch {
                Some(v) => { return s1.X + v }
                None => { return -1 }
            }
        }
    "#;
    let f9_prog = mink_test_support::compile_jit_from_source(f9_valid_src);
    assert_eq!(f9_prog.call_i64("Run"), 42);

    // 3. Bad Evil/Bad/BadEnum with `G9[u8]` / `F9[Z]` + `[8500000]u8` + `string` MUST emit E0403.
    let f9_bad_cases = [
        (
            "evil_g9",
            r#"
                package main
                type A[T] struct { V T }
                type B[T] struct { V T }
                type G0[T] struct { a A[A[T]]; b B[B[T]] }
                type G1[T] struct { a G0[A[T]]; b G0[B[T]] }
                type G2[T] struct { a G1[A[T]]; b G1[B[T]] }
                type G3[T] struct { a G2[A[T]]; b G2[B[T]] }
                type G4[T] struct { a G3[A[T]]; b G3[B[T]] }
                type G5[T] struct { a G4[A[T]]; b G4[B[T]] }
                type G6[T] struct { a G5[A[T]]; b G5[B[T]] }
                type G7[T] struct { a G6[A[T]]; b G6[B[T]] }
                type G8[T] struct { a G7[A[T]]; b G7[B[T]] }
                type G9[T] struct { a G8[A[T]]; b G8[B[T]] }
                type Evil struct { Decoy G9[u8]; Pad [8500000]u8; S string }
                fn Run() int { return 0 }
            "#,
        ),
        (
            "bad_f9_struct",
            r#"
                package main
                type Z struct {}
                type P[X, Y] struct { L X; R Y }
                type F1[T] = P[P[T, u8], P[T, i8]]
                type F2[T] = P[F1[P[T, u8]], F1[P[T, i8]]]
                type F3[T] = P[F2[P[T, u8]], F2[P[T, i8]]]
                type F4[T] = P[F3[P[T, u8]], F3[P[T, i8]]]
                type F5[T] = P[F4[P[T, u8]], F4[P[T, i8]]]
                type F6[T] = P[F5[P[T, u8]], F5[P[T, i8]]]
                type F7[T] = P[F6[P[T, u8]], F6[P[T, i8]]]
                type F8[T] = P[F7[P[T, u8]], F7[P[T, i8]]]
                type F9[T] = P[F8[P[T, u8]], F8[P[T, i8]]]
                type Bad struct { Tree F9[Z]; Pad [8500000]u8; S string }
                fn Run() int { return 0 }
            "#,
        ),
        (
            "bad_f9_enum",
            r#"
                package main
                type Z struct {}
                type P[X, Y] struct { L X; R Y }
                type F1[T] = P[P[T, u8], P[T, i8]]
                type F2[T] = P[F1[P[T, u8]], F1[P[T, i8]]]
                type F3[T] = P[F2[P[T, u8]], F2[P[T, i8]]]
                type F4[T] = P[F3[P[T, u8]], F3[P[T, i8]]]
                type F5[T] = P[F4[P[T, u8]], F4[P[T, i8]]]
                type F6[T] = P[F5[P[T, u8]], F5[P[T, i8]]]
                type F7[T] = P[F6[P[T, u8]], F6[P[T, i8]]]
                type F8[T] = P[F7[P[T, u8]], F7[P[T, i8]]]
                type F9[T] = P[F8[P[T, u8]], F8[P[T, i8]]]
                type BadEnum enum { Empty; Full(F9[Z], [8500000]u8, string) }
                fn Run() int { return 0 }
            "#,
        ),
    ];
    for (label, src) in f9_bad_cases {
        let out = mink_driver::check_source(&format!("fix_e_{label}.mink"), src);
        let rendered = out.render_diagnostics_plain();
        assert!(
            out.has_errors() && out.mir.is_none() && rendered.contains("E0403"),
            "FIX-E bad case `{label}` expected E0403 with mir=None, got:\n{rendered}"
        );
    }

    // 4. 1024 sibling `Box[Box[S_i]]` fields + `[8500000]u8` + `string` -> E0403 (depth-2 guard bypass closed).
    let mut sib_bad = String::from("package main\ntype Box[T] struct { V T }\n");
    for i in 0..1024 {
        sib_bad.push_str(&format!("type S{i} struct {{ B u8 }}\n"));
    }
    sib_bad.push_str("type Outer struct {\n");
    for i in 0..1024 {
        sib_bad.push_str(&format!("    F{i} Box[Box[S{i}]]\n"));
    }
    sib_bad.push_str("    Pad [8500000]u8\n    S string\n}\nfn Run() int { return 0 }\n");
    let sib_out = mink_driver::check_source("fix_e_1024_sib.mink", &sib_bad);
    let sib_rendered = sib_out.render_diagnostics_plain();
    assert!(
        sib_out.has_errors() && sib_out.mir.is_none() && sib_rendered.contains("E0403"),
        "1024 sibling Box[Box[S_i]] + Pad + string expected E0403, got:\n{sib_rendered}"
    );

    // 5. Deep non-cyclic 260-deep structs (`L0..L259`):
    //    - Forward valid compiles & runs in JIT (zero codegen panic, zero stack overflow).
    let mut fwd_deep = String::from("package main\ntype L0 struct { X int }\n");
    for i in 1..260 {
        fwd_deep.push_str(&format!("type L{i} struct {{ A L{} }}\n", i - 1));
    }
    fwd_deep.push_str(
        "fn Read(p *L259) int { _ = p.A; return 42 }\nfn Run() int { var x Option[*L259] = None; _ = x; return 42 }\n",
    );
    let fwd_prog = mink_test_support::compile_jit_from_source(&fwd_deep);
    assert_eq!(fwd_prog.call_i64("Run"), 42);

    //    - Reverse bad (`L259 { A L258; S string }`, ..., `L0 { Pad [8500000]u8 }`): E0403, zero SO.
    let mut rev_bad = String::from("package main\ntype L259 struct { A L258; S string }\n");
    for i in (1..259).rev() {
        rev_bad.push_str(&format!("type L{i} struct {{ A L{} }}\n", i - 1));
    }
    rev_bad.push_str("type L0 struct { Pad [8500000]u8 }\nfn Run() int { return 0 }\n");
    let rev_out = mink_driver::check_source("fix_e_rev260.mink", &rev_bad);
    let rev_rendered = rev_out.render_diagnostics_plain();
    assert!(
        rev_out.has_errors() && rev_out.mir.is_none() && rev_rendered.contains("E0403"),
        "reverse 260-deep bad struct expected E0403, got:\n{rev_rendered}"
    );

    // 6. 260-deep `[1][1]...[1]string` (via alias chain): exact 16-byte layout with `has_pointers() == true`.
    let mut deep_arr_src = String::from("package main\ntype A0 = string\n");
    for i in 1..=260 {
        deep_arr_src.push_str(&format!("type A{i} = [1]A{}\n", i - 1));
    }
    deep_arr_src.push_str("type WrapArr struct { Arr A260; Tag int }\nfn Run() int { return 7 }\n");
    let mut deep_arr_out = mink_driver::check_source("fix_e_deep_arr260.mink", &deep_arr_src);
    assert!(
        !deep_arr_out.has_errors() && deep_arr_out.mir.is_some(),
        "260-deep [1]...[1]string must compile cleanly, got:\n{}",
        deep_arr_out.render_diagnostics_plain()
    );
    {
        let mir = deep_arr_out.mir.as_mut().unwrap();
        let wsid = mir
            .structs
            .iter()
            .find(|s| deep_arr_out.interner.resolve(s.name) == "WrapArr")
            .unwrap()
            .id;
        let wty = mir.types.struct_ty(wsid, Vec::new());
        let l = mir.layout_of(wty);
        assert_eq!(l.size, 24);
        assert_eq!(l.align, 8);
        assert_eq!(l.field_offsets, vec![0, 16]);
        assert!(l.has_pointers());
        assert!(!l.layout_aborted);
    }

    // 7. Literal 260-deep `[1][1]...[1]string` AND 260-deep nested tuple via alias chain.
    let lit_brackets = "[1]".repeat(260);
    let lit_arr_src = format!(
        "package main\ntype DeepLit = {lit_brackets}string\ntype HolderLit struct {{ A DeepLit; Tag int }}\nfn Run() int {{ return 9 }}\n"
    );
    let mut lit_arr_out = mink_driver::check_source("fix_e_lit_arr260.mink", &lit_arr_src);
    assert!(
        !lit_arr_out.has_errors() && lit_arr_out.mir.is_some(),
        "literal 260-deep [1]...[1]string must compile cleanly, got:\n{}",
        lit_arr_out.render_diagnostics_plain()
    );
    {
        let mir = lit_arr_out.mir.as_mut().unwrap();
        let hsid = mir
            .structs
            .iter()
            .find(|s| lit_arr_out.interner.resolve(s.name) == "HolderLit")
            .unwrap()
            .id;
        let hty = mir.types.struct_ty(hsid, Vec::new());
        let l = mir.layout_of(hty);
        assert_eq!(l.size, 24);
        assert_eq!(l.field_offsets, vec![0, 16]);
        assert!(l.has_pointers());
        assert!(!l.layout_aborted);
    }

    let mut deep_tup_src = String::from("package main\ntype T0 = int\n");
    for i in 1..=260 {
        deep_tup_src.push_str(&format!("type T{i} = (T{}, ())\n", i - 1));
    }
    deep_tup_src.push_str(
        "type WrapTup struct { T T260; Tag int }\nfn Run() int { var x Option[*WrapTup] = None; _ = x; return 42 }\n",
    );
    let mut deep_tup_out = mink_driver::check_source("fix_e_deep_tup260.mink", &deep_tup_src);
    assert!(
        !deep_tup_out.has_errors() && deep_tup_out.mir.is_some(),
        "260-deep nested tuple must compile cleanly, got:\n{}",
        deep_tup_out.render_diagnostics_plain()
    );
    {
        let mir = deep_tup_out.mir.as_mut().unwrap();
        let wsid = mir
            .structs
            .iter()
            .find(|s| deep_tup_out.interner.resolve(s.name) == "WrapTup")
            .unwrap()
            .id;
        let wty = mir.types.struct_ty(wsid, Vec::new());
        let l = mir.layout_of(wty);
        assert_eq!(l.size, 16);
        assert_eq!(l.field_offsets, vec![0, 8]);
        assert!(!l.layout_aborted);
    }
}

#[test]
fn exec_and_diag_fix_f_deep_newtype_chains() {
    // 1. Valid 64-newtype chain `N0..N63` over `int` must peel cleanly and return 42 in JIT.
    let mut valid_src = String::from("package main\ntype N0 int\n");
    for i in 1..=63 {
        valid_src.push_str(&format!("type N{i} N{}\n", i - 1));
    }
    valid_src.push_str(
        r#"
        fn Make(v int) N63 { return N63(v) }
        fn Unwrap(x N63) int { return int(x) }
        fn Run() int { return Unwrap(Make(42)) }
        "#,
    );
    let prog = mink_test_support::compile_jit_from_source(&valid_src);
    assert_eq!(prog.call_i64("Run"), 42);

    // 2. Bad 64-newtype chain `N0..N63` over `[8500000]u8` inside `Top { X N63; S string }` -> E0403.
    let mut bad_src = String::from("package main\ntype N0 [8500000]u8\n");
    for i in 1..=63 {
        bad_src.push_str(&format!("type N{i} N{}\n", i - 1));
    }
    bad_src.push_str(
        r#"
        type Top struct { X N63; S string }
        fn Copy(dst *Top, src *Top) { *dst = *src }
        fn Run() int { return 0 }
        "#,
    );
    let bad_out = mink_driver::check_source("fix_f_bad64.mink", &bad_src);
    let rendered = bad_out.render_diagnostics_plain();
    assert!(
        bad_out.has_errors() && bad_out.mir.is_none() && rendered.contains("E0403"),
        "64-newtype chain over [8500000]u8 + string expected E0403, got:\n{rendered}"
    );
}

#[test]
fn exec_and_diag_fix_g_concrete_assoc_normalization() {
    // 1. Repro 1A: `Holder { P AliasItem[PtIter] }` -> JIT == 42 and AOT `.o` compiles cleanly.
    let repro_1a = r#"
        package main

        type Point struct { X int; Y int }
        type Iter interface { type Item; fn Next(self) Option[Self.Item] }
        type AliasItem[T Iter] = T.Item
        type PtIter struct { P Point }
        impl Iter for PtIter {
            type Item = Point
            fn Next(self) Option[Point] { return Some(self.P) }
        }
        type Holder struct { P AliasItem[PtIter] }

        fn Run() int {
            h := Holder{P: Point{X: 10, Y: 32}}
            return h.P.X + h.P.Y
        }
    "#;
    let prog_1a = mink_test_support::compile_jit_from_source(repro_1a);
    assert_eq!(prog_1a.call_i64("Run"), 42);
    let obj_1a = mink_test_support::compile_object_from_source(repro_1a);
    assert!(!obj_1a.is_empty());

    // 2. Repro 1B: `Holder`, `SingleBox`, `NewStr`, `Boxed` enum, `ArrHolder`, `TupHolder`,
    //    `ConcreteStr`, and cross-package `iterpkg.AliasItem[iterpkg.StrIter]` with GC churn!
    let repro_1b_pkg = r#"
        package iterpkg

        type Iter interface {
            type Item
            fn Next(self) Option[Self.Item]
        }
        type AliasItem[T Iter] = T.Item
        type StrIter struct { S string }
        impl Iter for StrIter {
            type Item = string
            fn Next(self) Option[string] { return Some(self.S) }
        }
    "#;
    let repro_1b_main = r#"
        package main

        import "iterpkg"

        type Iter interface {
            type Item
            fn Next(self) Option[Self.Item]
        }
        type AliasItem[T Iter] = T.Item
        type StrIter struct { S string }
        impl Iter for StrIter {
            type Item = string
            fn Next(self) Option[string] { return Some(self.S) }
        }

        type ConcreteStr = AliasItem[StrIter]
        type Holder struct { X AliasItem[StrIter]; Y int }
        type SingleBox struct { X AliasItem[StrIter] }
        type NewStr AliasItem[StrIter]
        type WrapNew struct { M NewStr; Tag int }
        type Boxed enum { Has(AliasItem[StrIter]); Empty }
        type ArrHolder struct { Arr [2]AliasItem[StrIter]; Tag int }
        type TupHolder struct { T (AliasItem[StrIter], int); Z int }
        type CrossHolder struct { C iterpkg.AliasItem[iterpkg.StrIter]; N int }

        fn churn() {
            i := 0
            for i < 200 {
                _ = "gc-" + "churn"
                i += 1
            }
        }

        fn Run() int {
            s1 := "hello-" + "world"
            s2 := "single-" + "box"
            s3 := "new-" + "str"
            s4 := "inside-" + "enum"
            s5 := "arr-" + "one"
            s6 := "arr-" + "two"
            s7 := "tup-" + "str"
            s8 := "cross-" + "pkg"

            h := Holder{X: s1, Y: 100}
            sb := SingleBox{X: s2}
            wn := WrapNew{M: NewStr(s3), Tag: 55}
            bx := Boxed.Has(s4)
            ah := ArrHolder{Arr: [2]ConcreteStr{s5, s6}, Tag: 77}
            th := TupHolder{T: (s7, 88), Z: 99}
            ch := CrossHolder{C: s8, N: 123}

            churn()

            if h.X != "hello-world" || h.Y != 100 { return -1 }
            if sb.X != "single-box" { return -2 }
            if string(wn.M) != "new-str" || wn.Tag != 55 { return -3 }
            match bx {
                Boxed.Has(v) => { if v != "inside-enum" { return -4 } }
                Boxed.Empty => { return -5 }
            }
            if ah.Arr[0] != "arr-one" || ah.Arr[1] != "arr-two" || ah.Tag != 77 { return -6 }
            if th.T.0 != "tup-str" || th.T.1 != 88 || th.Z != 99 { return -7 }
            if ch.C != "cross-pkg" || ch.N != 123 { return -8 }
            return 42
        }
    "#;
    let mut out_1b = mink_driver::check_packages(&[
        ("iterpkg/iterpkg.mink", repro_1b_pkg),
        ("main.mink", repro_1b_main),
    ]);
    assert!(
        !out_1b.has_errors() && out_1b.mir.is_some(),
        "Repro 1B must compile cleanly, got:\n{}",
        out_1b.render_diagnostics_plain()
    );
    {
        let mir = out_1b.mir.as_mut().unwrap();
        let find_struct_layout = |mir: &mut mink_mir::MirPackage, name: &str| {
            let sid = mir
                .structs
                .iter()
                .find(|s| out_1b.interner.resolve(s.name) == name)
                .unwrap()
                .id;
            let ty = mir.types.struct_ty(sid, Vec::new());
            mir.layout_of(ty)
        };
        let l_holder = find_struct_layout(mir, "Holder");
        assert_eq!(l_holder.size, 24);
        assert_eq!(l_holder.field_offsets, vec![0, 16]);
        assert_eq!(l_holder.ptr_bitmap, 1);

        let l_single = find_struct_layout(mir, "SingleBox");
        assert_eq!(l_single.size, 16);
        assert_eq!(l_single.ptr_bitmap, 1);

        let l_cross = find_struct_layout(mir, "CrossHolder");
        assert_eq!(l_cross.size, 24);
        assert_eq!(l_cross.field_offsets, vec![0, 16]);
        assert_eq!(l_cross.ptr_bitmap, 1);

        let boxed_eid = mir
            .enums
            .iter()
            .find(|e| out_1b.interner.resolve(e.name) == "Boxed")
            .unwrap()
            .id;
        let boxed_ty = mir.types.enum_ty(boxed_eid, Vec::new());
        let l_boxed = mir.enum_layout_of(boxed_ty);
        assert_eq!(l_boxed.size, 24);
        assert_eq!(l_boxed.align, 8);
        assert_eq!(l_boxed.ptr_bitmap, 0b10);
        assert_eq!(l_boxed.variant_field_offsets, vec![vec![8], vec![]]);
    }
    let prog_1b = mink_test_support::compile_jit_from_packages(&[
        ("iterpkg/iterpkg.mink", repro_1b_pkg),
        ("main.mink", repro_1b_main),
    ]);
    assert_eq!(prog_1b.call_i64("Run"), 42);

    // 3. Repro 1C: cyclic struct/enum/newtype via `AliasItem[LoopIter]` -> E0220 / E0240 / E0401;
    //    oversized aggregates (`TwoBad`, `Over2G`, `BadHolder`) -> E0403;
    //    cyclic concrete assoc bindings -> E0257.
    for (label, src, expected_code) in [
        (
            "recursive_struct_via_assoc_alias",
            r#"
                package main
                type Iter interface { type Item; fn Next(self) Option[Self.Item] }
                type AliasItem[T Iter] = T.Item
                type Loop struct { Next AliasItem[LoopIter] }
                type LoopIter struct { X int }
                impl Iter for LoopIter {
                    type Item = Loop
                    fn Next(self) Option[Loop] { return None }
                }
                fn Run() int { return 0 }
            "#,
            "E0220",
        ),
        (
            "recursive_enum_via_assoc_alias",
            r#"
                package main
                type Iter interface { type Item; fn Next(self) Option[Self.Item] }
                type AliasItem[T Iter] = T.Item
                type EnumLoop enum { V(AliasItem[LoopIter]); End }
                type LoopIter struct { X int }
                impl Iter for LoopIter {
                    type Item = EnumLoop
                    fn Next(self) Option[EnumLoop] { return None }
                }
                fn Run() int { return 0 }
            "#,
            "E0240",
        ),
        (
            "recursive_newtype_via_assoc_alias",
            r#"
                package main
                type Iter interface { type Item; fn Next(self) Option[Self.Item] }
                type AliasItem[T Iter] = T.Item
                type NewLoop AliasItem[LoopIter]
                type LoopIter struct { X int }
                impl Iter for LoopIter {
                    type Item = NewLoop
                    fn Next(self) Option[NewLoop] { return None }
                }
                fn Run() int { return 0 }
            "#,
            "E0401",
        ),
        (
            "two_bad_16mb",
            r#"
                package main
                type Big500k struct { A [500000]string }
                type Iter interface { type Item; fn Next(self) Option[Self.Item] }
                type AliasItem[T Iter] = T.Item
                type HalfIter struct { X int }
                impl Iter for HalfIter {
                    type Item = Big500k
                    fn Next(self) Option[Big500k] { return None }
                }
                type TwoBad struct { A AliasItem[HalfIter]; B AliasItem[HalfIter] }
                fn Take(p *TwoBad) int { return len(p.A.A) + len(p.B.A) }
                fn Run() int { return 0 }
            "#,
            "E0403",
        ),
        (
            "over_2g_via_assoc",
            r#"
                package main
                type BigHalf struct { A [200000000]int }
                type Iter interface { type Item; fn Next(self) Option[Self.Item] }
                type AliasItem[T Iter] = T.Item
                type HalfIter struct { X int }
                impl Iter for HalfIter {
                    type Item = BigHalf
                    fn Next(self) Option[BigHalf] { return None }
                }
                type Over2G struct { A AliasItem[HalfIter]; B AliasItem[HalfIter] }
                fn Run() int { return 0 }
            "#,
            "E0403",
        ),
        (
            "bad_holder_9_6mb",
            r#"
                package main
                type Wrap[T] struct { A [600000]T }
                type Tag interface { type Item }
                type AliasItem[T Tag] = T.Item
                type BigTag struct {}
                impl Tag for BigTag { type Item = Wrap[string] }
                type BadHolder struct { X AliasItem[BigTag] }
                fn Run() int { return 0 }
            "#,
            "E0403",
        ),
        (
            "cyclic_concrete_impl_assocs",
            r#"
                package main
                type Tag interface { type Item }
                type AliasItem[T Tag] = T.Item
                type A struct {}
                type B struct {}
                impl Tag for A { type Item = AliasItem[B] }
                impl Tag for B { type Item = AliasItem[A] }
                type Holder struct { X AliasItem[A] }
                fn Run() int { return 0 }
            "#,
            "E0257",
        ),
    ] {
        let out = mink_driver::check_source(&format!("fix_g_{label}.mink"), src);
        let rendered = out.render_diagnostics_plain();
        assert!(
            out.has_errors() && out.mir.is_none() && rendered.contains(expected_code),
            "FIX-G case `{label}` expected {expected_code} with mir=None, got:\n{rendered}"
        );
    }

    // 4. Repro 1D: `Consumer` interface with `AliasItem[IntIter]` and `ConcreteInt`, including
    //    `struct S { C Consumer }` compiles cleanly, is object-safe, and returns 42 in JIT.
    let repro_1d = r#"
        package main

        type Iter interface { type Item; fn Next(self) Option[Self.Item] }
        type AliasItem[T Iter] = T.Item
        type IntIter struct { V int }
        impl Iter for IntIter {
            type Item = int
            fn Next(self) Option[int] { return Some(self.V) }
        }

        type ConcreteInt = AliasItem[IntIter]

        type Consumer interface {
            fn Consume(self, x AliasItem[IntIter]) ConcreteInt
        }
        type Holder struct { C Consumer }
        type Adder struct { Base int }
        impl Consumer for Adder {
            fn Consume(self, x int) int { return self.Base + x }
        }
        fn CallDyn(c Consumer, v int) int { return c.Consume(v) }
        fn Run() int {
            h := Holder{C: Adder{Base: 30}}
            return CallDyn(h.C, 12)
        }
    "#;
    let prog_1d = mink_test_support::compile_jit_from_source(repro_1d);
    assert_eq!(prog_1d.call_i64("Run"), 42);

    // Negative control: genuinely non-object-safe `Iter` (uses `Self.Item`) MUST still emit E0255.
    let non_obj_safe = mink_driver::check_source(
        "fix_g_non_obj_safe.mink",
        r#"
            package main
            type Iter interface { type Item; fn Next(self) Option[Self.Item] }
            type BadStruct struct { I Iter }
            fn Run() int { return 0 }
        "#,
    );
    let nos_rendered = non_obj_safe.render_diagnostics_plain();
    assert!(
        non_obj_safe.has_errors() && nos_rendered.contains("E0255"),
        "non-object-safe Iter in struct field must still emit E0255, got:\n{nos_rendered}"
    );

    // 5. Macro JIT (demand-driven) and macro-generated nominal types using concrete `AliasItem[...]`.
    let macro_1a = r#"
        package main

        type Point struct { X int; Y int }
        type Iter interface { type Item; fn Next(self) Option[Self.Item] }
        type AliasItem[T Iter] = T.Item
        type PtIter struct { P Point }
        impl Iter for PtIter {
            type Item = Point
            fn Next(self) Option[Point] { return Some(self.P) }
        }
        type Holder struct { P AliasItem[PtIter] }

        macro MakeHolder() Ast {
            return ast_parse_decls("type GenHolder struct { P AliasItem[PtIter] }")
        }
        MakeHolder!()

        macro EvalAtCompileTime() Ast {
            h := Holder{P: Point{X: 12, Y: 30}}
            return ast_parse_expr(int_to_string(h.P.X + h.P.Y))
        }

        fn Run() int {
            g := GenHolder{P: Point{X: 20, Y: 22}}
            if g.P.X + g.P.Y != 42 { return -1 }
            return EvalAtCompileTime!()
        }
    "#;
    let prog_macro = mink_test_support::compile_jit_from_source(macro_1a);
    assert_eq!(prog_macro.call_i64("Run"), 42);
}

#[test]
fn diag_fix_h_stmt_fragment_and_macro_no_infinite_loop() {
    for (label, src) in [
        (
            "macro_explicit_semi_array_lit",
            r#"
                package main
                macro Bad() Ast { return ast_parse_stmt("x := [2;]int{1, 2}") }
                fn Run() int { Bad!(); return 0 }
            "#,
        ),
        (
            "macro_stray_rbrace",
            r#"
                package main
                macro Bad() Ast { return ast_parse_stmt("}") }
                fn Run() int { Bad!(); return 0 }
            "#,
        ),
    ] {
        let out = mink_driver::check_source(&format!("fix_h_{label}.mink"), src);
        let rendered = out.render_diagnostics_plain();
        assert!(
            out.has_errors() && out.mir.is_none(),
            "FIX-H macro case `{label}` must terminate with parse errors and mir=None, got:\n{rendered}"
        );
    }
}

#[test]
fn exec_fix_i_static_nominal_guards_and_cache_determinism() {
    use std::fmt::Write as _;

    // 1. O0..O18 (`Outer[T] { X Box^5[T] }`) cold & warmed (`Warm(*O9)`):
    //    live JIT `CopyO18` returns 42 (not 1), `Read`, `MakeSome` (`Option[O18]`), and
    //    `go Worker(*p)` all compile and run cleanly.
    let mut o18_int = String::from(
        r#"
        package main
        type Box[T] struct { V T }
        type Outer[T] struct { X Box[Box[Box[Box[Box[T]]]]] }
        type O0 = int
        "#,
    );
    for i in 1..=18 {
        let _ = writeln!(o18_int, "type O{i} = Outer[O{}]", i - 1);
    }
    o18_int.push_str(
        r#"
        fn mk_b5[T](v T) Box[Box[Box[Box[Box[T]]]]] {
            return Box[Box[Box[Box[Box[T]]]]]{V: Box[Box[Box[Box[T]]]]{V: Box[Box[Box[T]]]{V: Box[Box[T]]{V: Box[T]{V: v}}}}}
        }
        fn get_b5[T](b Box[Box[Box[Box[Box[T]]]]]) T {
            return b.V.V.V.V.V
        }
        fn mk0(v int) O0 { return v }
        fn get0(x O0) int { return x }
        "#,
    );
    for i in 1..=18 {
        let _ = writeln!(
            o18_int,
            "fn mk{i}(v int) O{i} {{ return Outer[O{}]{{X: mk_b5(mk{}(v))}} }}",
            i - 1,
            i - 1
        );
        let _ = writeln!(
            o18_int,
            "fn get{i}(x O{i}) int {{ return get{}(get_b5(x.X)) }}",
            i - 1
        );
    }
    o18_int.push_str(
        r#"
        fn Warm(p *O9) { _ = p }
        fn CopyO18(dst *O18, src *O18, flag bool) {
            if flag {
                *dst = *src
            }
        }
        fn Read(p *O18) int { _ = p.X; return 1 }
        fn MakeSome(p *O18) Option[O18] { return Some(*p) }
        fn Worker(x O18, ch chan int) { ch <- get18(x) }
        fn Run() int {
            a := mk18(1)
            b := mk18(42)
            f := CopyO18
            f(&a, &b, true)
            if get18(a) != 42 { return -1 }
            if Read(&a) != 1 { return -2 }
            match MakeSome(&a) {
                Some(v) => {
                    if get18(v) != 42 { return -3 }
                }
                None => { return -4 }
            }
            ch := make(chan int, 1)
            go Worker(a, ch)
            match <-ch {
                Some(v) => { return v }
                None => { return -5 }
            }
        }
        "#,
    );
    let prog_o18 = mink_test_support::compile_jit_from_source(&o18_int);
    assert_eq!(prog_o18.call_i64("Run"), 42);

    // 2. O0..O18 over `string` with `Warm(*O9)` + `AllocPtr(p *O18) *O18`:
    //    must allocate 16 bytes with `ptr_bitmap != 0` and survive GC churn.
    let mut o18_str = String::from(
        r#"
        package main
        type Box[T] struct { V T }
        type Outer[T] struct { X Box[Box[Box[Box[Box[T]]]]] }
        type O0 = string
        "#,
    );
    for i in 1..=18 {
        let _ = writeln!(o18_str, "type O{i} = Outer[O{}]", i - 1);
    }
    o18_str.push_str(
        r#"
        fn mk_b5[T](v T) Box[Box[Box[Box[Box[T]]]]] {
            return Box[Box[Box[Box[Box[T]]]]]{V: Box[Box[Box[Box[T]]]]{V: Box[Box[Box[T]]]{V: Box[Box[T]]{V: Box[T]{V: v}}}}}
        }
        fn get_b5[T](b Box[Box[Box[Box[Box[T]]]]]) T {
            return b.V.V.V.V.V
        }
        fn mk0(v string) O0 { return v }
        fn get0(x O0) string { return x }
        "#,
    );
    for i in 1..=18 {
        let _ = writeln!(
            o18_str,
            "fn mk{i}(v string) O{i} {{ return Outer[O{}]{{X: mk_b5(mk{}(v))}} }}",
            i - 1,
            i - 1
        );
        let _ = writeln!(
            o18_str,
            "fn get{i}(x O{i}) string {{ return get{}(get_b5(x.X)) }}",
            i - 1
        );
    }
    o18_str.push_str(
        r#"
        fn Warm(p *O9) { _ = p }
        fn AllocPtr(p *O18) *O18 {
            v := *p
            return &v
        }
        fn Run() int {
            orig := mk18("hello" + "_mink_o18")
            ptr := AllocPtr(&orig)
            i := 0
            for i < 2000 {
                _ = "gc_churn_" + "padding_payload_for_gc"
                _ = make([]int, 64)
                i += 1
            }
            if get18(*ptr) == "hello_mink_o18" { return 42 }
            return -1
        }
        "#,
    );
    let mut out_o18_str = mink_driver::check_source("fix_i_o18_str.mink", &o18_str);
    assert!(
        !out_o18_str.has_errors() && out_o18_str.mir.is_some(),
        "O18 string failed:\n{}",
        out_o18_str.render_diagnostics_plain()
    );
    {
        let mir = out_o18_str.mir.as_mut().unwrap();
        let alloc_fn = mir
            .functions
            .iter()
            .find(|f| f.name == "AllocPtr")
            .expect("AllocPtr fn");
        let o18_ty = alloc_fn
            .locals
            .iter()
            .find(|l| l.name == "v")
            .expect("local v: O18")
            .ty;
        let l = mir.layout_of(o18_ty);
        assert_eq!(l.size, 16);
        assert_eq!(l.align, 8);
        assert_ne!(l.ptr_bitmap, 0);
        assert!(!l.layout_aborted);
    }
    let prog_o18_str = mink_test_support::compile_jit_from_source(&o18_str);
    assert_eq!(prog_o18_str.call_i64("Run"), 42);

    // 3. S0..S66 with `Wrap[T]` (struct) and `EWrap[T]` (enum) + `Warm(*S33)` -> JIT returns 42.
    let mut s66_src = String::from(
        r#"
        package main
        type Wrap[T] struct { V T }
        type EWrap[T] enum { One(T) }
        type S0 struct { X int }
        type E0 struct { X int }
        "#,
    );
    for i in 1..=66 {
        let _ = writeln!(s66_src, "type S{i} struct {{ A Wrap[S{}] }}", i - 1);
        let _ = writeln!(s66_src, "type E{i} struct {{ A EWrap[E{}] }}", i - 1);
    }
    s66_src.push_str("fn mk_s0(v int) S0 { return S0{X: v} }\n");
    s66_src.push_str("fn get_s0(x S0) int { return x.X }\n");
    s66_src.push_str("fn mk_e0(v int) E0 { return E0{X: v} }\n");
    s66_src.push_str("fn get_e0(x E0) int { return x.X }\n");
    for i in 1..=66 {
        let _ = writeln!(
            s66_src,
            "fn mk_s{i}(v int) S{i} {{ return S{i}{{A: Wrap[S{}]{{V: mk_s{}(v)}}}} }}",
            i - 1,
            i - 1
        );
        let _ = writeln!(
            s66_src,
            "fn get_s{i}(x S{i}) int {{ return get_s{}(x.A.V) }}",
            i - 1
        );
        let _ = writeln!(
            s66_src,
            "fn mk_e{i}(v int) E{i} {{ return E{i}{{A: EWrap[E{}].One(mk_e{}(v))}} }}",
            i - 1,
            i - 1
        );
        let _ = writeln!(
            s66_src,
            "fn get_e{i}(x E{i}) int {{ match x.A {{ EWrap.One(v) => {{ return get_e{}(v) }} }} }}",
            i - 1
        );
    }
    s66_src.push_str(
        r#"
        fn Warm(p *S33, q *E33) { _ = p; _ = q }
        fn CopyS66(dst *S66, src *S66) { *dst = *src }
        fn CopyE66(dst *E66, src *E66) { *dst = *src }
        fn Run() int {
            a := mk_s66(1)
            b := mk_s66(20)
            CopyS66(&a, &b)
            ea := mk_e66(2)
            eb := mk_e66(22)
            CopyE66(&ea, &eb)
            return get_s66(a) + get_e66(ea)
        }
        "#,
    );
    let prog_s66 = mink_test_support::compile_jit_from_source(&s66_src);
    assert_eq!(prog_s66.call_i64("Run"), 42);

    // 4. `P[Wrap[S]]` where `S.Item = P^128[int]` + `Warm` + `Touch(p *P[Wrap[S]])` -> JIT 42.
    let p128_src = r#"
        package main
        type Tag interface { type Item }
        type P[T] struct { X T }
        type Wrap[T Tag] struct { Y T.Item }
        type S struct {}
        type P1[T] = P[P[T]]
        type P2[T] = P1[P1[T]]
        type P3[T] = P2[P2[T]]
        type P4[T] = P3[P3[T]]
        type P5[T] = P4[P4[T]]
        type P6[T] = P5[P5[T]]
        type P7[T] = P6[P6[T]]
        impl Tag for S { type Item = P7[int] }
        type Warm struct { A P7[int]; B P[Wrap[S]] }
        fn Touch(p *P[Wrap[S]]) int { _ = p.X; return 42 }
        fn CopyP(dst *P[Wrap[S]], src *P[Wrap[S]]) { *dst = *src }
        fn Run() int {
            var w Option[*Warm] = None
            _ = w
            var a Option[P[Wrap[S]]] = None
            _ = a
            return 42
        }
    "#;
    let out_p128 = mink_driver::check_source("fix_i_p128.mink", p128_src);
    assert!(
        !out_p128.has_errors() && out_p128.mir.is_some(),
        "P[Wrap[S]] with P^128[int] failed:\n{}",
        out_p128.render_diagnostics_plain()
    );
    let prog_p128 = mink_test_support::compile_jit_from_source(p128_src);
    assert_eq!(prog_p128.call_i64("Run"), 42);

    // 5. `Wrap^80[int]` generic newtype and `N0..N65` alternating `NWrap[T]` -> JIT returns 42.
    let mut nt_src = String::from(
        r#"
        package main
        type Wrap[T] T
        type NWrap[T] T
        type W0 = int
        "#,
    );
    for i in 1..=80 {
        let _ = writeln!(nt_src, "type W{i} = Wrap[W{}]", i - 1);
    }
    nt_src.push_str("type N0 int\n");
    for i in 1..=65 {
        let _ = writeln!(nt_src, "type N{i} NWrap[N{}]", i - 1);
    }
    nt_src.push_str(
        r#"
        fn MakeW(v int) W80 { return W80(v) }
        fn UnwrapW(x W80) int { return int(x) }
        fn MakeN(v int) N65 { return N65(v) }
        fn UnwrapN(x N65) int { return int(x) }
        fn Run() int {
            return UnwrapW(MakeW(20)) + UnwrapN(MakeN(22))
        }
        "#,
    );
    let prog_nt = mink_test_support::compile_jit_from_source(&nt_src);
    assert_eq!(prog_nt.call_i64("Run"), 42);

    // 6. `BigSib` (1025 depth-2 `C_i -> Wrap[B_i] -> Wrap[A_i]` sibling fields, zero assocs):
    //    must compile cleanly with 0 errors (no false E0257 from NominalValidator).
    let mut big_sib = String::from("package main\ntype Wrap[T] struct { V T }\n");
    for i in 0..1025 {
        let _ = writeln!(
            big_sib,
            "type A{i} struct {{ X int }}\ntype B{i} struct {{ F Wrap[A{i}] }}\ntype C{i} struct {{ F Wrap[B{i}] }}"
        );
    }
    big_sib.push_str("type BigSib struct {\n");
    for i in 0..1025 {
        let _ = writeln!(big_sib, "    F{i} C{i}");
    }
    big_sib.push_str("}\nfn Use(p *BigSib) int { _ = p; return 1 }\nfn Run() int { return 0 }\n");
    let out_big_sib = mink_driver::check_source("fix_i_big_sib.mink", &big_sib);
    assert!(
        !out_big_sib.has_errors() && out_big_sib.mir.is_some(),
        "BigSib (1025 siblings) failed:\n{}",
        out_big_sib.render_diagnostics_plain()
    );

    // 7. `precompute_newtype_peels` OOM repros (6-line macro + 12-line non-macro):
    //    must terminate cleanly without OOM or hang.
    let oom_macro_src = r#"
        package main
        type Box[T] struct { V T }
        type Loop[T] Loop[Box[T]]
        macro M() Ast { return ast_parse_expr("1") }
        fn Run() int { return M!() }
    "#;
    let out_oom_macro = mink_driver::check_source("fix_i_oom_macro.mink", oom_macro_src);
    let oom_macro_rendered = out_oom_macro.render_diagnostics_plain();
    assert!(
        out_oom_macro.has_errors()
            && out_oom_macro.mir.is_none()
            && oom_macro_rendered.contains("E0401"),
        "Loop[Box[T]] macro repro must terminate cleanly with E0401, got:\n{oom_macro_rendered}"
    );

    let oom_non_macro_src = r#"
        package main
        type Iter interface {
            type Item
            fn Dummy(self) int
        }
        type Box[T] struct { V T }
        type Loop[T Iter] T.Item
        impl[T] Iter for Box[T] {
            type Item = Loop[Box[Box[T]]]
            fn Dummy(self) int { return 0 }
        }
        fn Run() int { return 0 }
    "#;
    let out_oom_non_macro =
        mink_driver::check_source("fix_i_oom_non_macro.mink", oom_non_macro_src);
    assert!(
        !out_oom_non_macro.has_errors(),
        "unused generic Loop[T Iter] T.Item must terminate cleanly without OOM:\n{}",
        out_oom_non_macro.render_diagnostics_plain()
    );
}

#[test]
fn exec_fix_j_impl_target_normalization_and_post_subst_methods() {
    // 1. Conflicting impl `impl Show for Box[string]` + `impl Show for Box[AliasItem[StrIter]]`
    //    must emit E0253 in BOTH declaration orders.
    for (label, first_impl, second_impl) in [
        (
            "concrete_then_alias",
            "impl Show for Box[string] { fn Show(self) int { return 1 } }",
            "impl Show for Box[AliasItem[StrIter]] { fn Show(self) int { return 2 } }",
        ),
        (
            "alias_then_concrete",
            "impl Show for Box[AliasItem[StrIter]] { fn Show(self) int { return 2 } }",
            "impl Show for Box[string] { fn Show(self) int { return 1 } }",
        ),
    ] {
        let src = format!(
            r#"
            package main
            type Iter interface {{ type Item }}
            type AliasItem[T Iter] = T.Item
            type StrIter struct {{}}
            impl Iter for StrIter {{ type Item = string }}
            type Box[T] struct {{ V T }}
            type Show interface {{ fn Show(self) int }}
            {first_impl}
            {second_impl}
            fn Run() int {{
                var s Show = Box[string]{{V: "a"}}
                return s.Show()
            }}
            "#
        );
        let out = mink_driver::check_source(&format!("fix_j_conflict_{label}.mink"), &src);
        let rendered = out.render_diagnostics_plain();
        assert!(
            out.has_errors() && out.mir.is_none() && rendered.contains("E0253"),
            "FIX-J `{label}` expected E0253 with mir=None, got:\n{rendered}"
        );
    }

    // 2. Valid impls targeting concrete `AliasItem[...]`:
    //    - `impl Show for Box[AliasItem[StrIter]]`
    //    - `impl Show for AliasItem[PtIter]` (with `&self` escaping!)
    //    - `impl[T] Show for Pair[T, AliasItem[StrIter]]`
    //    - `impl Iter for Box[AliasItem[StrIter]] { type Item = int }`
    let valid_targets_src = r#"
        package main
        type Point struct { X int; Y int }
        type Iter interface { type Item }
        type AliasItem[T Iter] = T.Item
        type StrIter struct {}
        impl Iter for StrIter { type Item = string }
        type PtIter struct {}
        impl Iter for PtIter { type Item = Point }
        type Box[T] struct { V T }
        type Pair[A, B] struct { First A; Second B }
        type Show interface { fn Show(self) int }

        impl Show for Box[AliasItem[StrIter]] {
            fn Show(self) int { return len(self.V) }
        }
        impl Show for AliasItem[PtIter] {
            fn Show(self) int {
                p := &self
                return p.X + p.Y
            }
        }
        impl[T] Show for Pair[T, AliasItem[StrIter]] {
            fn Show(self) int { return len(self.Second) }
        }
        impl Iter for Box[AliasItem[StrIter]] {
            type Item = int
        }
        type ChainedHolder struct { V AliasItem[Box[string]] }

        fn Run() int {
            b := Box[string]{V: "hello"}
            pt := Point{X: 10, Y: 15}
            pr := Pair[bool, string]{First: true, Second: "mink"}
            h := ChainedHolder{V: 8}
            var s1 Show = b
            var s2 Show = pt
            var s3 Show = pr
            return s1.Show() + s2.Show() + s3.Show() + h.V
        }
    "#;
    let prog_valid = mink_test_support::compile_jit_from_source(valid_targets_src);
    assert_eq!(prog_valid.call_i64("Run"), 42);

    // 3. Cross-package orphan rule: `impl foreign.Show for AliasItem[LocalPtIter]` passes and runs;
    //    `impl foreign.Show for AliasItem[ForeignPtIter]` rejects with E0254.
    let foreign_pkg = r#"
        package foreign
        type Show interface { fn Show(self) int }
        type ForeignPt struct { V int }
    "#;
    let local_ok_main = r#"
        package main
        import "foreign"
        type Point struct { X int; Y int }
        type Iter interface { type Item }
        type AliasItem[T Iter] = T.Item
        type PtIter struct {}
        impl Iter for PtIter { type Item = Point }
        impl foreign.Show for AliasItem[PtIter] {
            fn Show(self) int { return self.X + self.Y }
        }
        fn Run() int {
            p := Point{X: 10, Y: 32}
            return p.Show()
        }
    "#;
    let prog_cross = mink_test_support::compile_jit_from_packages(&[
        ("foreign/foreign.mink", foreign_pkg),
        ("main.mink", local_ok_main),
    ]);
    assert_eq!(prog_cross.call_i64("Run"), 42);

    let foreign_bad_main = r#"
        package main
        import "foreign"
        type Iter interface { type Item }
        type AliasItem[T Iter] = T.Item
        type ForeignPtIter struct {}
        impl Iter for ForeignPtIter { type Item = foreign.ForeignPt }
        impl foreign.Show for AliasItem[ForeignPtIter] {
            fn Show(self) int { return self.V }
        }
        fn Run() int { return 0 }
    "#;
    let out_orphan = mink_driver::check_packages(&[
        ("foreign/foreign.mink", foreign_pkg),
        ("main.mink", foreign_bad_main),
    ]);
    let orphan_rendered = out_orphan.render_diagnostics_plain();
    assert!(
        out_orphan.has_errors()
            && out_orphan.mir.is_none()
            && orphan_rendered.contains("E0254")
            && orphan_rendered.contains("ForeignPt"),
        "expected E0254 naming ForeignPt, got:\n{orphan_rendered}"
    );

    // 4. `Echoer` interface with `fn Echo(self, x AliasItem[Box[Self]]) Self` and
    //    `fn Make(self) AliasItem[Box[Self]]` -> post-substitution normalization compiles & runs.
    let echoer_src = r#"
        package main
        type Iter interface { type Item }
        type AliasItem[T Iter] = T.Item
        type Box[T] struct { V T }
        impl[T] Iter for Box[T] { type Item = T }

        type Echoer interface {
            fn Echo(self, x AliasItem[Box[Self]]) Self
            fn Make(self) AliasItem[Box[Self]]
        }
        type Num struct { V int }
        impl Echoer for Num {
            fn Echo(self, x Num) Num { return Num{V: self.V + x.V} }
            fn Make(self) Num { return Num{V: self.V + 2} }
        }
        fn Call[T Echoer](a T, b T) T { return a.Echo(b).Make() }
        fn Run() int { return Call(Num{V: 10}, Num{V: 30}).V }
    "#;
    let prog_echoer = mink_test_support::compile_jit_from_source(echoer_src);
    assert_eq!(prog_echoer.call_i64("Run"), 42);
}

#[test]
fn exec_fix_k_pre_impl_assoc_const_array_lens_and_map_keys() {
    // 1. Pre-impl lazy const array lengths `[N]T` referencing concrete `AliasItem[...]`,
    //    `ConcreteInt`, `ConcreteInt(4)`, `NewInt`, and wrapping `u8(256) == 0` across
    //    type alias, struct, enum, newtype, interface, and impl.
    let const_arr_src = r#"
        package main
        type Iter interface { type Item }
        type AliasItem[T Iter] = T.Item
        type IntIter struct {}
        impl Iter for IntIter { type Item = int }
        type U8Iter struct {}
        impl Iter for U8Iter { type Item = u8 }

        type ConcreteInt = AliasItem[IntIter]
        type NewInt AliasItem[IntIter]

        const N1 AliasItem[IntIter] = 4
        const N2 ConcreteInt = 4
        const N3 = ConcreteInt(4)
        const N4 NewInt = 4
        const Over AliasItem[U8Iter] = 256

        type A1 = [N1]int
        type A2 = [N2]int
        type A3 = [N3]int
        type A4 = [N4]int
        type ZeroArr = [Over]int

        type S struct { X [N1]int }
        type E enum { Arr([N2]int) }
        type Buf [N3]int
        type Consumer interface { fn Sum(self, a [N4]int) int }
        type Show interface { fn Show(self) int }
        impl Show for [N1]int {
            fn Show(self) int { return self[0] + self[1] + self[2] + self[3] }
        }
        type Adder struct {}
        impl Consumer for Adder {
            fn Sum(self, a [4]int) int { return a[0] + a[1] + a[2] + a[3] }
        }

        fn Run() int {
            var a1 A1 = [4]int{1, 2, 3, 4}
            var a2 A2 = a1
            var a3 A3 = a2
            var a4 A4 = a3
            var z ZeroArr = [0]int{}
            s := S{X: a4}
            e := E.Arr(s.X)
            b := Buf(a4)
            add := Adder{}
            from_e := 0
            match e {
                E.Arr(arr) => { from_e = arr.Show() }
            }
            if len(z) != 0 { return -1 }
            return add.Sum(a4) + from_e + b[0] + b[1] + b[2] + b[3] + 12
        }
    "#;
    let prog_arr = mink_test_support::compile_jit_from_source(const_arr_src);
    assert_eq!(prog_arr.call_i64("Run"), 42);

    // Negative control: string const typed via `AliasItem[StrIter]` used as `[Bad]int` -> E0402.
    let bad_arr_src = r#"
        package main
        type Iter interface { type Item }
        type AliasItem[T Iter] = T.Item
        type StrIter struct {}
        impl Iter for StrIter { type Item = string }
        const Bad AliasItem[StrIter] = "hi"
        type A = [Bad]int
        fn Run() int { return 0 }
    "#;
    let out_bad_arr = mink_driver::check_source("fix_k_bad_arr.mink", bad_arr_src);
    let bad_arr_rendered = out_bad_arr.render_diagnostics_plain();
    assert!(
        out_bad_arr.has_errors() && out_bad_arr.mir.is_none() && bad_arr_rendered.contains("E0402"),
        "expected E0402 for non-integer assoc const array length, got:\n{bad_arr_rendered}"
    );

    // 2. Deferred pre-impl `map[K]V` key validation: valid `map[AliasItem[StrIter]]int`,
    //    `map[AliasItem[IntIter]]int`, and `map[KeyStr]int` compile & return 42 in JIT.
    let map_ok_src = r#"
        package main
        type Iter interface { type Item }
        type AliasItem[T Iter] = T.Item
        type StrIter struct {}
        impl Iter for StrIter { type Item = string }
        type IntIter struct {}
        impl Iter for IntIter { type Item = int }
        type KeyStr AliasItem[StrIter]

        type IntMap = map[AliasItem[IntIter]]int
        type MapHolder struct {
            MS map[AliasItem[StrIter]]int
            MI IntMap
            MK map[KeyStr]int
        }
        type Reader interface { fn Get(self, m map[AliasItem[StrIter]]int) int }
        type R struct {}
        impl Reader for R {
            fn Get(self, m map[string]int) int {
                match m["k"] {
                    Some(v) => { return v }
                    None => { return -1 }
                }
            }
        }
        fn Run() int {
            h := MapHolder{
                MS: map[string]int{"k": 20},
                MI: map[int]int{1: 12},
                MK: map[KeyStr]int{KeyStr("x"): 10},
            }
            var r Reader = R{}
            a := r.Get(h.MS)
            b := 0
            match h.MI[1] {
                Some(v) => { b = v }
                None => { b = -100 }
            }
            c := 0
            match h.MK[KeyStr("x")] {
                Some(v) => { c = v }
                None => { c = -100 }
            }
            return a + b + c
        }
    "#;
    let prog_map = mink_test_support::compile_jit_from_source(map_ok_src);
    assert_eq!(prog_map.call_i64("Run"), 42);

    // Negative control: `map[AliasItem[PtIter]]int` (where `PtIter.Item == Point`) -> E0262 naming Point.
    let map_bad_src = r#"
        package main
        type Point struct { X int }
        type Iter interface { type Item }
        type AliasItem[T Iter] = T.Item
        type PtIter struct {}
        impl Iter for PtIter { type Item = Point }
        type BadHolder struct { M map[AliasItem[PtIter]]int }
        fn Run() int { return 0 }
    "#;
    let out_bad_map = mink_driver::check_source("fix_k_bad_map.mink", map_bad_src);
    let bad_map_rendered = out_bad_map.render_diagnostics_plain();
    assert!(
        out_bad_map.has_errors()
            && out_bad_map.mir.is_none()
            && bad_map_rendered.contains("E0262")
            && bad_map_rendered.contains("Point"),
        "expected E0262 naming Point, got:\n{bad_map_rendered}"
    );
}

#[test]
fn exec_fix_l_demand_driven_macro_isolation_and_dep_flush() {
    // 1. Demand-driven macro isolation: unrelated `RuntimeHolder { X AliasItem[RuntimeIter] }`
    //    must NOT eagerly demand `RuntimeIter.Next` before `Gen!()` generates `GeneratedFn()`.
    let isolation_src = r#"
        package main
        type Iter interface { type Item; fn Next(self) Option[Self.Item] }
        type AliasItem[T Iter] = T.Item
        type RuntimeIter struct {}
        impl Iter for RuntimeIter {
            type Item = int
            fn Next(self) Option[int] { return Some(GeneratedFn()) }
        }
        type RuntimeHolder struct { X AliasItem[RuntimeIter] }
        macro Gen() Ast { return ast_parse_decls("fn GeneratedFn() int { return 42 }") }
        Gen!()
        fn Run() int {
            h := RuntimeHolder{X: 1}
            return h.X + GeneratedFn()
        }
    "#;
    let prog_iso = mink_test_support::compile_jit_from_source(isolation_src);
    assert_eq!(prog_iso.call_i64("Run"), 43);

    // 2. Demand-driven macro dep flush: `macro Bad()` instantiating `AliasItem[Broken]`
    //    must demand `Impl(Broken)` and flush `E0202` (`unknown type DoesNotExist`, NOT Cranelift `E0311`).
    let dep_flush_src = r#"
        package main
        type Tag interface { type Item }
        type AliasItem[T Tag] = T.Item
        type Broken struct {}
        impl Tag for Broken {
            type Item = DoesNotExist
        }
        macro Bad() Ast {
            var x AliasItem[Broken] = 42
            return ast_parse_expr("1")
        }
        fn Run() int { return Bad!() }
    "#;
    let out_flush = mink_driver::check_source("fix_l_dep_flush.mink", dep_flush_src);
    let flush_rendered = out_flush.render_diagnostics_plain();
    assert!(
        out_flush.has_errors()
            && out_flush.mir.is_none()
            && flush_rendered.contains("E0202")
            && flush_rendered.contains("DoesNotExist")
            && !flush_rendered.contains("E0311"),
        "expected clean E0202 (DoesNotExist) without E0311, got:\n{flush_rendered}"
    );
}

#[test]
fn diag_fix_m_select_stray_rparen_no_infinite_loop() {
    for (label, src) in [
        (
            "direct_select_stray_rparen",
            "package main\nfn F() { select { ) } }\n",
        ),
        (
            "macro_ast_parse_stmt_select_stray_rparen",
            r#"
                package main
                macro Bad() Ast { return ast_parse_stmt("select { ) }") }
                fn Run() int { Bad!(); return 0 }
            "#,
        ),
    ] {
        let out = mink_driver::check_source(&format!("fix_m_{label}.mink"), src);
        let rendered = out.render_diagnostics_plain();
        assert!(
            out.has_errors() && out.mir.is_none(),
            "FIX-M case `{label}` must terminate with parse diagnostics and mir=None, got:\n{rendered}"
        );
    }
}

#[test]
fn diag_fix_n_newtype_structural_wrapper_assoc_cycles() {
    for (label, extra_defs, underlying, extra_fn) in [
        ("array_wrapper", "", "[1]T.Item", ""),
        (
            "struct_wrapper",
            "type A[U] struct { X U }",
            "A[T.Item]",
            "",
        ),
        ("tuple_wrapper", "", "(T.Item, int)", ""),
        ("option_wrapper", "", "Option[T.Item]", ""),
        ("result_wrapper", "", "Result[T.Item, int]", ""),
        (
            "enum_wrapper",
            "type E[U] enum { Just(U); Empty }",
            "E[T.Item]",
            "type Holder struct { X N[Box[int]] }",
        ),
    ] {
        let src = format!(
            r#"
                package main
                type Iter interface {{ type Item }}
                type Box[T] struct {{ V T }}
                {extra_defs}
                type N[T Iter] {underlying}
                impl[T] Iter for Box[T] {{ type Item = N[Box[Box[T]]] }}
                type Bad = N[Box[int]]
                {extra_fn}
                fn Run() int {{ return 0 }}
            "#
        );
        let out = mink_driver::check_source(&format!("fix_n_{label}.mink"), &src);
        let rendered = out.render_diagnostics_plain();
        assert!(
            out.has_errors() && out.mir.is_none() && rendered.contains("E0257"),
            "FIX-N case `{label}` must terminate with E0257 and mir=None, got:\n{rendered}"
        );
    }
}

#[test]
fn exec_fix_o_nested_generic_newtypes_and_no_overflow_poisoning() {
    // 1. 3-layer nested generic newtypes over arrays of string newtypes (`Cmp[int]` lowered
    //    before `Make[int]`): `lower_array_eq` must peel `Inner2[int]` -> `string` cleanly.
    let arr_str_eq_src = r#"
        package main

        type Inner2[T] string
        type Inner[T] [2]Inner2[T]
        type Wrap[T] [2]Inner[T]

        fn Cmp[T](a Wrap[T], b Wrap[T]) bool {
            return a == b
        }

        fn Make[T](s string) Wrap[T] {
            e := Inner2[T](s)
            row := Inner[T]([2]Inner2[T]{e, e})
            return Wrap[T]([2]Inner[T]{row, row})
        }

        fn Run() int {
            var f fn(Wrap[int], Wrap[int]) bool = Cmp[int]
            a := Make[int]("hello")
            b := Make[int]("he" + "llo")
            c := Make[int]("world")
            if f(a, b) && !f(a, c) {
                return 1
            }
            return 0
        }
    "#;
    let prog_arr_str = mink_test_support::compile_jit_from_source(arr_str_eq_src);
    assert_eq!(prog_arr_str.call_i64("Run"), 1);

    // 2. 3-layer nested generic newtypes over `[2]int` arrays (`lower_array_eq` recursive array eq).
    let arr_nested_eq_src = r#"
        package main

        type Inner2[T] [2]int
        type Inner[T] [2]Inner2[T]
        type Wrap[T] [2]Inner[T]

        fn Cmp[T](a Wrap[T], b Wrap[T]) bool { return a == b }

        fn Make[T](v int) Wrap[T] {
            e := Inner2[T]([2]int{v, v + 1})
            row := Inner[T]([2]Inner2[T]{e, e})
            return Wrap[T]([2]Inner[T]{row, row})
        }

        fn Run() int {
            var f fn(Wrap[int], Wrap[int]) bool = Cmp[int]
            if f(Make[int](5), Make[int](5)) && !f(Make[int](5), Make[int](6)) {
                return 1
            }
            return 0
        }
    "#;
    let prog_arr_nested = mink_test_support::compile_jit_from_source(arr_nested_eq_src);
    assert_eq!(prog_arr_nested.call_i64("Run"), 1);

    // 3. 3-layer `Outer -> Mid -> Inner -> Pair` (`SetAndReadY` & `CopyY`):
    //    - Must compile cleanly in BOTH JIT and AOT (no Cranelift verifier crash E0311/E0302).
    //    - `SetAndReadY` and `CopyY` must actually load & store `Y` (never silent no-op).
    let nested_field_src = r#"
        package main

        type Pair[T] struct { Pad int; Y T }
        type Inner[T] Pair[T]
        type Box[T] struct { P T }
        type Mid[T] Box[Inner[T]]
        type Outer[T] Box[Mid[T]]

        fn SetAndReadY[T](o *Mid[T], v T) T {
            o.P.Y = v
            return o.P.Y
        }

        fn CopyY[T](dst *Mid[T], src *Mid[T]) {
            dst.P.Y = src.P.Y
        }

        fn Caller[T](v T) int {
            var opt Option[Mid[T]] = None
            match opt {
                Some(o) => { _ = SetAndReadY(&o, v); return 1 }
                None => { return 42 }
            }
        }

        fn TouchOuter(p *Outer[int]) { _ = p }

        fn RunLive() int {
            src := Mid[int](Box[Inner[int]]{P: Inner[int](Pair[int]{Pad: 1, Y: 0})})
            dst := Mid[int](Box[Inner[int]]{P: Inner[int](Pair[int]{Pad: 2, Y: 0})})
            got := SetAndReadY(&src, 42)
            CopyY(&dst, &src)
            if got != 42 { return -1 }
            return dst.P.Y
        }

        fn Run() int { return Caller(42) }
    "#;
    let prog_field = mink_test_support::compile_jit_from_source(nested_field_src);
    assert_eq!(prog_field.call_i64("Run"), 42);
    assert_eq!(prog_field.call_i64("RunLive"), 42);
    let mut out_field = mink_driver::check_source("fix_o_field.mink", nested_field_src);
    assert!(
        !out_field.has_errors() && out_field.mir.is_some(),
        "unexpected errors:\n{}",
        out_field.render_diagnostics_plain()
    );
    let mut aot_diags = mink_diagnostics::DiagnosticBag::new();
    let obj_field =
        mink_codegen::compile_to_object(out_field.mir.as_mut().unwrap(), &mut aot_diags)
            .expect("AOT compile_to_object must succeed for SetAndReadY/CopyY");
    assert!(!aot_diags.has_errors() && !obj_field.is_empty());

    // 4. 3-layer string-keyed map newtype (`Outer -> Mid -> map[Inner[T]]int`, `Inner[T] string`):
    //    `mink_rt_map_new` must receive `key_kind = 1` (string) and dynamic string lookup + GC work.
    let map_nested_src = r#"
        package main

        type Inner[T] string
        type Mid[T] map[Inner[T]]int
        type Holder[T] struct { M T }
        type Outer[T] Holder[Mid[T]]

        fn MakeAndLen[T](dummy T) int {
            _ = dummy
            m := make(Mid[T])
            k1 := Inner[T]("he" + "llo")
            k2 := Inner[T]("wor" + "ld")
            m[k1] = 20
            m[k2] = 22
            gc()
            a := 0
            match m[Inner[T]("hello")] {
                Some(v) => { a = v }
                None => { a = -100 }
            }
            b := 0
            match m[Inner[T]("world")] {
                Some(v) => { b = v }
                None => { b = -100 }
            }
            return a + b + len(m) - 2
        }

        fn TouchOuter(p *Outer[int]) { _ = p }

        fn Run() int { return MakeAndLen(1) }
    "#;
    let map_out = mink_driver::check_source("fix_o_map.mink", map_nested_src);
    assert!(
        !map_out.has_errors() && map_out.mir.is_some(),
        "unexpected errors:\n{}",
        map_out.render_diagnostics_plain()
    );
    let prog_map = mink_test_support::compile_jit_from_source(map_nested_src);
    assert_eq!(prog_map.call_i64("Run"), 42);

    // Minimal Repro 2C where `MakeAndLen` never mentions `Inner[T]` explicitly:
    // verify `mink_rt_map_new` still receives `key_kind = 1` (string, NOT 0).
    let map_min_src = r#"
        package main
        type Inner[T] string
        type Mid[T] map[Inner[T]]int
        type Holder[T] struct { M T }
        type Outer[T] Holder[Mid[T]]

        fn MakeAndLen[T](dummy T) int {
            _ = dummy
            m := make(Mid[T])
            return len(m)
        }
        fn TouchOuter(p *Outer[int]) { _ = p }
        fn Run() int { return MakeAndLen(1) }
    "#;
    let mut map_min_out = mink_driver::check_source("fix_o_map_min.mink", map_min_src);
    assert!(
        !map_min_out.has_errors() && map_min_out.mir.is_some(),
        "unexpected errors:\n{}",
        map_min_out.render_diagnostics_plain()
    );
    let mut map_clif_diags = mink_diagnostics::DiagnosticBag::new();
    let map_min_clif =
        mink_codegen::emit_clif_text(map_min_out.mir.as_mut().unwrap(), &mut map_clif_diags)
            .expect("emit_clif_text must succeed for MakeAndLen");
    assert!(!map_clif_diags.has_errors());
    let make_fn_section = map_min_clif
        .split("; fn MakeAndLen")
        .nth(1)
        .and_then(|s| s.split("; fn ").next())
        .expect("MakeAndLen CLIF section present");
    assert!(
        make_fn_section.contains("iconst.i64 16")
            && make_fn_section.contains("iconst.i64 8")
            && make_fn_section.contains("iconst.i64 1"),
        "expected MakeAndLen to pass key_size=16, val_size=8, key_kind=1 to mink_rt_map_new, got:\n{make_fn_section}"
    );
    let prog_map_min = mink_test_support::compile_jit_from_source(map_min_src);
    assert_eq!(prog_map_min.call_i64("Run"), 0);

    // 5. Demand-driven macro compilation: dead overflowing `Bad[Box[int]]` (`Bad[T] = Bad[Good[T]]`)
    //    must NOT poison `Good[Box[int]]` used by live `Helper[int]` during macro JIT execution
    //    (proving `Helper[int]()` compiles & returns `5` with zero E0311, leaving only post-macro
    //    full-package E0401 on the dead recursive `Bad` type).
    let macro_no_poison_src = r#"
        package main

        type Box[T] struct { V T }
        type Good[T] string
        type Bad[T] Bad[Good[T]]
        type Trigger[T] (Bad[Box[T]], int)

        fn Dead(p *Trigger[int]) { _ = p }

        fn Helper[T]() int {
            g := Good[Box[T]]("hello")
            return len(string(g))
        }

        macro M() Ast {
            if Helper[int]() != 5 {
                return ast_parse_expr("bad_ident_never_hit")
            }
            return ast_parse_expr("42")
        }

        fn Run() int { return M!() }
    "#;
    let macro_out = mink_driver::check_source("fix_o_macro_no_poison.mink", macro_no_poison_src);
    let macro_rendered = macro_out.render_diagnostics_plain();
    assert!(
        macro_out.has_errors()
            && macro_rendered.contains("E0401")
            && !macro_rendered.contains("E0311")
            && !macro_rendered.contains("bad_ident_never_hit"),
        "expected macro JIT to run Helper[int]() == 5 cleanly and report only post-macro E0401, got:\n{macro_rendered}"
    );

    // 6. Hidden generic struct field newtype (`HiddenBox[T] { P Inner[T] }`) + valid recursive
    //    slice newtype (`Tree[T] []Tree[Box[T]]`) must compile and execute cleanly.
    let hidden_and_tree_src = r#"
        package main

        type Pair[T] struct { Pad int; Y T }
        type Inner[T] Pair[T]
        type HiddenBox[T] struct { P Inner[T] }
        type Mid[T] HiddenBox[T]
        type Box[T] struct { V T }
        type Tree[T] []Tree[Box[T]]

        fn SetHidden[T](m *Mid[T], v T) T {
            m.P.Y = v
            return m.P.Y
        }

        fn Run() int {
            m := Mid[int](HiddenBox[int]{P: Inner[int](Pair[int]{Pad: 1, Y: 0})})
            t := make(Tree[int], 0)
            return SetHidden(&m, 42) + len(t)
        }
    "#;
    let prog_ht = mink_test_support::compile_jit_from_source(hidden_and_tree_src);
    assert_eq!(prog_ht.call_i64("Run"), 42);
}

#[test]
fn exec_and_diag_fix_p_pointer_wrapper_acyclic_owners_and_poly_cycles() {
    // 1. S0..S130 through `Wrap[T] { V T; H Handle[Wrap[T]] }` (`Handle[T] { P *T }`):
    //    `check_source`, `emit_clif_text` (cold LayoutCache!), JIT (`CopyS130`, `Read`, `go Worker`),
    //    and AOT `compile_to_object` must all succeed with 0 errors and zero ICE panic.
    let mut s130_src = String::from(
        r#"
            package main
            type Handle[T] struct { P *T }
            type Wrap[T] struct { V T; H Handle[Wrap[T]] }
            type S0 struct { X int }
        "#,
    );
    for i in 1..=130 {
        s130_src.push_str(&format!("type S{i} struct {{ A Wrap[S{}] }}\n", i - 1));
    }
    s130_src.push_str(
        r#"
            fn Warm1(p *S45) { _ = p }
            fn Warm2(p *S90) { _ = p }
            fn Read(p *S130) int { _ = p.A; return 1 }
            fn CopyS130(dst *S130, src *S130) { *dst = *src }
            fn Worker(x S130, done chan int) {
                _ = x
                done <- 42
            }
            fn Launch(p *S130) int {
                done := make(chan int, 1)
                go Worker(*p, done)
                match <-done {
                    Some(v) => { return v }
                    None => { return -1 }
                }
            }
            fn Run() int { return 42 }
        "#,
    );
    let mut out_s130 = mink_driver::check_source("fix_p_s130.mink", &s130_src);
    assert!(
        !out_s130.has_errors() && out_s130.mir.is_some(),
        "S0..S130 with Handle[Wrap[T]] must succeed, got:\n{}",
        out_s130.render_diagnostics_plain()
    );
    let mut clif_diags = mink_diagnostics::DiagnosticBag::new();
    let clif = mink_codegen::emit_clif_text(out_s130.mir.as_mut().unwrap(), &mut clif_diags)
        .expect("emit_clif_text must succeed on cold LayoutCache for S130");
    assert!(!clif_diags.has_errors() && clif.contains("CopyS130") && clif.contains("Launch"));
    let prog_s130 = mink_test_support::compile_jit_from_source(&s130_src);
    assert_eq!(prog_s130.call_i64("Run"), 42);
    let mut aot_s130_diags = mink_diagnostics::DiagnosticBag::new();
    let obj_s130 =
        mink_codegen::compile_to_object(out_s130.mir.as_mut().unwrap(), &mut aot_s130_diags)
            .expect("AOT compile_to_object must succeed for S130");
    assert!(!aot_s130_diags.has_errors() && !obj_s130.is_empty());

    // 2. `S0..S66` without any `Warm` functions AND `BigSib` (1025 depth-2 siblings) through
    //    `Wrap[T] { V T; H Handle[Wrap[T]] }` must pass with 0 errors (no false E0257!).
    let mut s66_src = String::from(
        r#"
            package main
            type Handle[T] struct { P *T }
            type Wrap[T] struct { V T; H Handle[Wrap[T]] }
            type S0 struct { X int }
        "#,
    );
    for i in 1..=66 {
        s66_src.push_str(&format!("type S{i} struct {{ A Wrap[S{}] }}\n", i - 1));
    }
    s66_src.push_str("fn Read(p *S66) int { _ = p.A; return 1 }\nfn Run() int { return 0 }\n");
    let out_s66 = mink_driver::check_source("fix_p_s66.mink", &s66_src);
    assert!(
        !out_s66.has_errors() && out_s66.mir.is_some(),
        "S0..S66 with Handle[Wrap[T]] must pass with 0 errors, got:\n{}",
        out_s66.render_diagnostics_plain()
    );

    let mut bigsib_src = String::from(
        r#"
            package main
            type Handle[T] struct { P *T }
            type Wrap[T] struct { V T; H Handle[Wrap[T]] }
        "#,
    );
    for i in 0..1025 {
        bigsib_src.push_str(&format!(
            "type A{i} struct {{ X int }}\ntype B{i} struct {{ A Wrap[A{i}] }}\ntype C{i} struct {{ B Wrap[B{i}] }}\n"
        ));
    }
    bigsib_src.push_str("type BigSib struct {\n");
    for i in 0..1025 {
        bigsib_src.push_str(&format!("    F{i} C{i}\n"));
    }
    bigsib_src
        .push_str("}\nfn Use(p *BigSib) int { _ = p; return 1 }\nfn Run() int { return 0 }\n");
    let out_bigsib = mink_driver::check_source("fix_p_bigsib.mink", &bigsib_src);
    assert!(
        !out_bigsib.has_errors() && out_bigsib.mir.is_some(),
        "BigSib (1025 depth-2 siblings) with Handle[Wrap[T]] must pass with 0 errors, got:\n{}",
        out_bigsib.render_diagnostics_plain()
    );

    // 3. Negative controls: genuine polymorphic-recursive cycles MUST still terminate & reject!
    for (label, src) in [
        (
            "bad_box_t",
            r#"
                package main
                type Box[T] struct { V T }
                type Bad[T] struct { X Bad[Box[T]] }
                fn F(p *Bad[int]) { _ = p }
            "#,
        ),
        (
            "bad_ptr_self",
            r#"
                package main
                type Bad[T] struct { X Bad[*T] }
                fn F(p *Bad[int]) { _ = p }
            "#,
        ),
        (
            "swap_ba",
            r#"
                package main
                type Swap[A, B] struct { V A; Next Swap[B, A] }
                fn F(p *Swap[int, bool]) { _ = p }
            "#,
        ),
        (
            "ping_pong",
            r#"
                package main
                type Box[T] struct { V T }
                type Ping[T] struct { X Pong[Box[T]] }
                type Pong[T] struct { Y Ping[T] }
                fn F(p *Ping[int]) { _ = p }
            "#,
        ),
        (
            "bad_enum",
            r#"
                package main
                type Box[T] struct { V T }
                type BadEnum[T] enum { A(BadEnum[Box[T]]) }
                fn F(p *BadEnum[int]) { _ = p }
            "#,
        ),
        (
            "bad_newtype",
            r#"
                package main
                type Box[T] struct { V T }
                type BadNT[T] BadNT[Box[T]]
                fn F(p *BadNT[int]) { _ = p }
            "#,
        ),
    ] {
        let out = mink_driver::check_source(&format!("fix_p_neg_{label}.mink"), src);
        assert!(
            out.has_errors() && out.mir.is_none(),
            "FIX-P negative control `{label}` must reject with mir=None, got:\n{}",
            out.render_diagnostics_plain()
        );
    }
}

#[test]
fn exec_fix_q_deferred_array_len_const_types_no_tag_leak() {
    // 1. Exact repro from m2a_rev_10 BLOCKING-3: `const C Tag[[N]int] = 1` + `const CZ Tag[[N]Zst] = 1`
    //    + `type Holder struct { X [C]int; Y [CZ]int }` + `var x Tag[[N]int] = C` + `Leak(CZ)`
    //    plus alias conversion `type MyTag = Tag[[N]int]; const C2 = MyTag(1)` and chained
    //    deferred consts `A -> B -> D`.
    let src = r#"
        package main

        type Iter interface { type Item; fn Dummy(self) int }
        type IntIter struct {}
        impl Iter for IntIter { type Item = int; fn Dummy(self) int { return 0 } }
        type AliasItem[T Iter] = T.Item

        const N AliasItem[IntIter] = 4
        type Zst struct {}
        type Tag[T] int
        type MyTag = Tag[[N]int]

        const C Tag[[N]int] = 1
        const CZ Tag[[N]Zst] = 1
        const C2 = MyTag(1)
        const A MyTag = 2
        const B Tag[[N]int] = A
        const D = C2 + B

        type Holder struct {
            X [C]int
            Y [CZ]int
            Z [C2]int
            W [B]int
            Q [D]int
        }

        fn Leak[U](x Tag[U]) int {
            var opt Option[U] = None
            _ = opt
            return int(x)
        }

        fn Run() int {
            var x Tag[[N]int] = C
            var y MyTag = C2
            var z Tag[[4]int] = B
            h := Holder{
                X: [1]int{10},
                Y: [1]int{20},
                Z: [1]int{3},
                W: [2]int{4, 5},
                Q: [3]int{0, 0, 0},
            }
            if len(h.X) != 1 || len(h.Y) != 1 || len(h.Z) != 1 || len(h.W) != 2 || len(h.Q) != 3 {
                return -1
            }
            return int(x) + int(y) + int(z) + Leak(C) + Leak(CZ) + h.X[0] + h.Y[0] + h.Z[0] + h.W[0]
        }
    "#;
    let out = mink_driver::check_source("fix_q.mink", src);
    assert!(
        !out.has_errors() && out.mir.is_some(),
        "FIX-Q deferred array const types must compile with 0 errors, got:\n{}",
        out.render_diagnostics_plain()
    );
    let prog = mink_test_support::compile_jit_from_source(src);
    // 1 + 1 + 2 + 1 + 1 + 10 + 20 + 3 + 4 = 43
    assert_eq!(prog.call_i64("Run"), 43);
}
