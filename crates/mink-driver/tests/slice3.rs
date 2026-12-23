use mink_test_support::{
    compile_aot_object, jit, snapshot_ast, snapshot_clif, snapshot_diag, snapshot_mir,
};

#[test]
fn ast_enums_match_try_and_defer() {
    snapshot_ast!(
        "ast_enums_match_try_and_defer",
        r#"
        package main

        type Shape enum {
            Circle(int)
            Rect(int, int)
            Empty
        }

        impl Shape {
            fn Area(self) int {
                match self {
                    Shape.Circle(r) => {
                        return r * r * 3
                    }
                    Shape.Rect(w, h) => {
                        return w * h
                    }
                    Shape.Empty => {
                        return 0
                    }
                }
            }
        }

        fn Compute(opt Option[int], log *int) Result[int, int] {
            defer Cleanup(log)
            v := CheckPositive(opt)?
            return Ok(v)
        }
    "#
    );
}

#[test]
fn diag_non_exhaustive_match_enum_and_option() {
    snapshot_diag!(
        "diag_non_exhaustive_match_enum_and_option",
        r#"
        package main

        type Color enum {
            Red
            Green
            Blue
        }

        fn Code(c Color, opt Option[int]) int {
            match c {
                Color.Red => {
                    return 1
                }
            }
            match opt {
                Some(x) => {
                    return x
                }
            }
            return 0
        }
    "#
    );
}

#[test]
fn diag_recursive_value_enum() {
    snapshot_diag!(
        "diag_recursive_value_enum",
        r#"
        package main

        type Expr enum {
            Num(int)
            Neg(Expr)
        }
    "#
    );
}

#[test]
fn diag_try_errors_and_defer_validation() {
    snapshot_diag!(
        "diag_try_errors_and_defer_validation",
        r#"
        package main

        fn FailErr() Result[int, bool] {
            return Err(true)
        }

        fn Bad(n int) Result[int, int] {
            defer n + 1
            a := n?
            b := FailErr()?
            return Ok(a + b)
        }
    "#
    );
}

#[test]
fn diag_uninferrable_none() {
    snapshot_diag!(
        "diag_uninferrable_none",
        r#"
        package main

        fn Bad() {
            x := None
        }
    "#
    );
}

#[test]
fn mir_try_with_defer() {
    snapshot_mir!(
        "mir_try_with_defer",
        r#"
        package main

        fn Mark(p *int, tag int) {
            *p = *p * 10 + tag
        }

        fn CheckedDiv(a int, b int) Result[int, int] {
            if b == 0 {
                return Err(1)
            }
            return Ok(a / b)
        }

        fn Run(b int, log *int) Result[int, int] {
            defer Mark(log, 9)
            q := CheckedDiv(100, b)?
            return Ok(q + 1)
        }
    "#
    );
}

#[test]
fn clif_enum_match() {
    snapshot_clif!(
        "clif_enum_match",
        r#"
        package main

        type Shape enum {
            Circle(int)
            Rect(int, int)
            Empty
        }

        fn Area(s Shape) int {
            match s {
                Shape.Circle(r) => {
                    return r * r * 3
                }
                Shape.Rect(w, h) => {
                    return w * h
                }
                Shape.Empty => {
                    return 0
                }
            }
        }
    "#
    );
}

#[test]
fn exec_user_adt_and_enum_impl_methods() {
    let prog = jit!(
        r#"
        package main

        type Shape enum {
            Circle(int)
            Rect(int, int)
            Empty
        }

        impl Shape {
            fn Area(self) int {
                match self {
                    Shape.Circle(r) => {
                        return r * r * 3
                    }
                    Shape.Rect(w, h) => {
                        return w * h
                    }
                    Shape.Empty => {
                        return 0
                    }
                }
            }
        }

        fn Run() int {
            c := Shape.Circle(4)
            r := Shape.Rect(5, 6)
            e := Shape.Empty
            return c.Area() + r.Area() + e.Area()
        }
    "#
    );
    // 4*4*3 (48) + 5*6 (30) + 0 = 78
    assert_eq!(prog.call_i64("Run"), 78);
}

#[test]
fn exec_recursive_heap_list_adt() {
    let prog = jit!(
        r#"
        package main

        type List enum {
            Nil
            Cons(int, *List)
        }

        fn ConsNode(head int, tail *List) *List {
            node := List.Cons(head, tail)
            return &node
        }

        fn NilNode() *List {
            node := List.Nil
            return &node
        }

        fn Sum(list *List) int {
            match *list {
                List.Nil => {
                    return 0
                }
                List.Cons(head, tail) => {
                    return head + Sum(tail)
                }
            }
        }

        fn Run() int {
            l := NilNode()
            l = ConsNode(10, l)
            l = ConsNode(20, l)
            l = ConsNode(12, l)
            return Sum(l)
        }
    "#
    );
    assert_eq!(prog.call_i64("Run"), 42);
}

#[test]
fn exec_option_result_and_try_propagation() {
    let prog = jit!(
        r#"
        package main

        fn SafeDivOpt(a int, b int) Option[int] {
            if b == 0 {
                return None
            }
            return Some(a / b)
        }

        fn ChainOpt(a int, b int) Option[int] {
            x := SafeDivOpt(a, b)?
            y := SafeDivOpt(x, 2)?
            return Some(y + 1)
        }

        fn UnwrapOptOr(a int, b int) int {
            match ChainOpt(a, b) {
                Some(0) => {
                    return -1
                }
                Some(v) => {
                    return v
                }
                None => {
                    return -999
                }
            }
        }

        fn SafeDivRes(a int, b int) Result[int, int] {
            if b == 0 {
                return Err(404)
            }
            return Ok(a / b)
        }

        fn ChainRes(a int, b int) Result[int, int] {
            x := SafeDivRes(a, b)?
            return Ok(x * 3)
        }

        fn EvalRes(a int, b int) int {
            match ChainRes(a, b) {
                Ok(v) => {
                    return v
                }
                Err(code) => {
                    return -code
                }
            }
        }
    "#
    );
    assert_eq!(prog.call_i64_2("UnwrapOptOr", 40, 2), 11);
    assert_eq!(prog.call_i64_2("UnwrapOptOr", 40, 0), -999);
    assert_eq!(prog.call_i64_2("EvalRes", 42, 3), 42);
    assert_eq!(prog.call_i64_2("EvalRes", 42, 0), -404);
}

#[test]
fn exec_defer_lifo_arg_eval_conditional_and_try_early_return() {
    let prog = jit!(
        r#"
        package main

        fn PushDigit(log *int, d int) {
            *log = *log * 10 + d
        }

        fn LifoAndArgEval(log *int, run_mid bool) int {
            n := 1
            defer PushDigit(log, n)
            n = 2
            if run_mid {
                defer PushDigit(log, n)
            }
            n = 3
            defer PushDigit(log, n)
            // Return value is captured before defers run.
            return *log
        }

        fn TestLifo(run_mid int) int {
            log := 0
            ret := LifoAndArgEval(&log, run_mid != 0)
            // ret must be 0 (captured before defers ran)
            return log * 10 + ret
        }

        fn FailIfZero(x int) Result[int, int] {
            if x == 0 {
                return Err(7)
            }
            return Ok(x)
        }

        fn DeferWithTry(x int, log *int) Result[int, int] {
            defer PushDigit(log, 1)
            v := FailIfZero(x)?
            defer PushDigit(log, 2)
            return Ok(v)
        }

        fn TestDeferTry(x int) int {
            log := 0
            match DeferWithTry(x, &log) {
                Ok(v) => {
                    return log * 100 + v
                }
                Err(e) => {
                    return log * 100 + e
                }
            }
        }
    "#
    );
    // run_mid=1 => LIFO digits 3, 2, 1 => log = 321, ret = 0 => 3210
    assert_eq!(prog.call_i64_1("TestLifo", 1), 3210);
    // run_mid=0 => mid defer never executed => LIFO digits 3, 1 => log = 31, ret = 0 => 310
    assert_eq!(prog.call_i64_1("TestLifo", 0), 310);
    // x=0 => FailIfZero(0)? returns Err(7) BEFORE defer 2 is reached, so only defer 1 runs! log=1, e=7 => 107
    assert_eq!(prog.call_i64_1("TestDeferTry", 0), 107);
    // x=5 => both defers reached, LIFO 2 then 1 => log=21, v=5 => 2105
    assert_eq!(prog.call_i64_1("TestDeferTry", 5), 2105);
}

#[test]
fn aot_emits_valid_object_for_enums_try_and_defer() {
    let bytes = compile_aot_object!(
        r#"
        package main

        type Step enum {
            Done(int)
            Fail
        }

        fn Mark(p *int) {
            *p = *p + 1
        }

        fn Check(x int) Option[int] {
            if x < 0 {
                return None
            }
            return Some(x * 2)
        }

        fn Compute(x int, counter *int) Option[int] {
            defer Mark(counter)
            v := Check(x)?
            return Some(v + 1)
        }

        fn main() int {
            c := 0
            match Compute(20, &c) {
                Some(v) => {
                    return v + c
                }
                None => {
                    return c
                }
            }
        }
    "#
    );
    assert!(!bytes.is_empty());
    #[cfg(target_os = "linux")]
    assert_eq!(&bytes[..4], b"\x7fELF");
}
