use mink_test_support::{
    compile_aot_object, jit, snapshot_ast, snapshot_clif, snapshot_diag, snapshot_mir,
};

#[test]
fn ast_structs_impl_pointers_tuples() {
    snapshot_ast!(
        "ast_structs_impl_pointers_tuples",
        r#"
        package main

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

            fn Scale(*self, k int) {
                self.X = self.X * k
                self.Y = self.Y * k
            }
        }

        fn Swap(pair (int, int)) (int, int) {
            return (pair.1, pair.0)
        }
    "#
    );
}

#[test]
fn diag_missing_struct_fields_no_zero_init() {
    snapshot_diag!(
        "diag_missing_struct_fields_no_zero_init",
        r#"
        package main

        type Point struct {
            X int
            Y int
        }

        fn Bad() Point {
            return Point{X: 1}
        }
    "#
    );
}

#[test]
fn diag_recursive_value_struct() {
    snapshot_diag!(
        "diag_recursive_value_struct",
        r#"
        package main

        type Node struct {
            Val int
            Next Node
        }
    "#
    );
}

#[test]
fn diag_pointer_and_addressability_errors() {
    snapshot_diag!(
        "diag_pointer_and_addressability_errors",
        r#"
        package main

        type Point struct {
            X int
        }

        impl Point {
            fn Bump(*self) {
                self.X = self.X + 1
            }
        }

        fn Bad(n int) int {
            Point{X: 1}.Bump()
            p := &(n + 1)
            return *n
        }
    "#
    );
}

#[test]
fn diag_tuple_index_out_of_bounds() {
    snapshot_diag!(
        "diag_tuple_index_out_of_bounds",
        r#"
        package main

        fn Bad() int {
            t := (10, true)
            return t.2
        }
    "#
    );
}

#[test]
fn mir_escape_analysis_and_ptr_bitmap() {
    snapshot_mir!(
        "mir_escape_analysis_and_ptr_bitmap",
        r#"
        package main

        type Node struct {
            Val int
            Next *Node
        }

        impl Node {
            fn Bump(*self, delta int) {
                self.Val = self.Val + delta
            }
        }

        fn HeapNode(v int, next *Node) *Node {
            n := Node{Val: v, Next: next}
            return &n
        }

        fn StackOnly(v int, next *Node) int {
            n := Node{Val: v, Next: next}
            n.Bump(5)
            return n.Val
        }
    "#
    );
}

#[test]
fn clif_struct_heap_escape() {
    snapshot_clif!(
        "clif_struct_heap_escape",
        r#"
        package main

        type Point struct {
            X int
            Y int
        }

        fn MakePoint(x int, y int) *Point {
            p := Point{X: x, Y: y}
            return &p
        }
    "#
    );
}

#[test]
fn exec_structs_nested_and_value_semantics() {
    let prog = jit!(
        r#"
        package main

        type Point struct {
            X int
            Y int
        }

        type Rect struct {
            Origin Point
            Size Point
        }

        fn MutateCopy(p Point) int {
            p.X = 999
            return p.X + p.Y
        }

        fn Run() int {
            p := Point{X: 3, Y: 4}
            copy_sum := MutateCopy(p)
            r := Rect{Origin: p, Size: Point{X: 10, Y: 20}}
            r.Size.Y = 30
            // copy_sum = 1003, p.X stays 3 (value semantics), r.Origin.Y = 4, r.Size.Y = 30
            return copy_sum + p.X + r.Origin.Y + r.Size.Y
        }
    "#
    );
    assert_eq!(prog.call_i64("Run"), 1003 + 3 + 4 + 30);
}

#[test]
fn exec_impl_methods_auto_deref_and_static_ctor() {
    let prog = jit!(
        r#"
        package main

        type Point struct {
            X int
            Y int
        }

        impl Point {
            fn New(x int, y int) Point {
                return Point{X: x, Y: y}
            }

            fn Sum(self) int {
                self.X = self.X + 100
                return self.X + self.Y
            }

            fn Scale(*self, k int) {
                self.X = self.X * k
                self.Y = self.Y * k
            }
        }

        fn Run() int {
            p := Point.New(3, 4)
            // Value receiver mutates only its own copy: 103 + 4 = 107
            a := p.Sum()
            // Pointer receiver mutates `p` in place: (6, 8)
            p.Scale(2)
            // Auto-deref when calling value receiver through `*Point`
            ptr := &p
            b := ptr.Sum() // 106 + 8 = 114
            // Pointer field mutation through `*Point`
            ptr.X = ptr.X + 1
            return a + b + p.X + p.Y
        }
    "#
    );
    assert_eq!(prog.call_i64("Run"), 107 + 114 + 7 + 8);
}

#[test]
fn exec_tuples_access_mutation_and_return() {
    let prog = jit!(
        r#"
        package main

        type Point struct {
            X int
            Y int
        }

        fn MakePair(a int, b int) (int, Point) {
            return (a + b, Point{X: a, Y: b})
        }

        fn Run(x int, y int) int {
            pair := MakePair(x, y)
            pair.0 = pair.0 * 2
            pair.1.X = pair.1.X + 5
            return pair.0 + pair.1.X + pair.1.Y
        }
    "#
    );
    // x=3, y=7 => MakePair => (10, Point{3, 7}) => pair.0=20, pair.1.X=8 => 20 + 8 + 7 = 35
    assert_eq!(prog.call_i64_2("Run", 3, 7), 35);
}

#[test]
fn exec_pointers_and_deref_assignment() {
    let prog = jit!(
        r#"
        package main

        fn AddViaPtr(dst *int, delta int) {
            *dst = *dst + delta
        }

        fn Run() int {
            x := 10
            p := &x
            pp := &p
            AddViaPtr(*pp, 32)
            return x
        }
    "#
    );
    assert_eq!(prog.call_i64("Run"), 42);
}

#[test]
fn exec_escape_analysis_heap_vs_stack_allocs() {
    let prog = jit!(
        r#"
        package main

        type Point struct {
            X int
            Y int
        }

        impl Point {
            fn Scale(*self, k int) {
                self.X = self.X * k
                self.Y = self.Y * k
            }
        }

        fn MakePoint(x int, y int) *Point {
            p := Point{X: x, Y: y}
            return &p
        }

        fn MakeInteriorField(v int) *int {
            p := Point{X: v, Y: 99}
            return &p.X
        }

        fn UseEscaping() int {
            a := MakePoint(10, 20)
            b := MakePoint(3, 4)
            a.Scale(2)
            fp := MakeInteriorField(7)
            *fp = *fp + 1
            return a.X + a.Y + b.X + b.Y + *fp
        }

        fn UseStackOnly() int {
            p := Point{X: 3, Y: 4}
            p.Scale(5)
            return p.X + p.Y
        }
    "#
    );

    let before_stack = mink_rt::thread_alloc_stats();
    assert_eq!(prog.call_i64("UseStackOnly"), 35);
    let after_stack = mink_rt::thread_alloc_stats();
    assert_eq!(
        after_stack.alloc_count, before_stack.alloc_count,
        "non-escaping local struct must stay on stack with 0 heap allocations"
    );

    let before_heap = mink_rt::thread_alloc_stats();
    // a=(20,40), b=(3,4), *fp=8 => 75
    assert_eq!(prog.call_i64("UseEscaping"), 75);
    let after_heap = mink_rt::thread_alloc_stats();
    assert_eq!(
        after_heap.alloc_count - before_heap.alloc_count,
        3,
        "expected exactly 3 Mink heap allocations (2 MakePoint + 1 MakeInteriorField)"
    );
}

#[test]
fn aot_emits_valid_object_for_structs_and_heap_alloc() {
    let bytes = compile_aot_object!(
        r#"
        package main

        type Point struct {
            X int
            Y int
        }

        impl Point {
            fn Sum(self) int {
                return self.X + self.Y
            }
        }

        fn NewHeap(x int, y int) *Point {
            p := Point{X: x, Y: y}
            return &p
        }

        fn main() int {
            p := NewHeap(20, 22)
            return p.Sum()
        }
    "#
    );
    assert!(!bytes.is_empty());
    #[cfg(target_os = "linux")]
    assert_eq!(&bytes[..4], b"\x7fELF");
}
