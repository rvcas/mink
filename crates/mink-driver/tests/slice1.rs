use mink_test_support::{
    compile_aot_object, jit, snapshot_ast, snapshot_clif, snapshot_diag, snapshot_mir,
};

#[test]
fn ast_arithmetic_and_asi() {
    snapshot_ast!(
        "ast_arithmetic_and_asi",
        r#"
        package main

        fn Compute(a int, b int) int {
            x := a + b * 2
            y := (a - b) / 3
            return x + y
        }
    "#
    );
}

#[test]
fn ast_control_flow() {
    snapshot_ast!(
        "ast_control_flow",
        r#"
        package main

        fn LoopSum(n int) int {
            acc := 0
            i := 0
            for i < n {
                i = i + 1
                if i == 3 {
                    continue
                } else if i == 10 {
                    break
                }
                acc = acc + i
            }
            return acc
        }
    "#
    );
}

#[test]
fn diag_missing_param_type() {
    snapshot_diag!(
        "diag_missing_param_type",
        r#"
        package main

        fn Add(a, b int) int {
            return a + b
        }
    "#
    );
}

#[test]
fn diag_return_type_wins() {
    snapshot_diag!(
        "diag_return_type_wins",
        r#"
        package main

        fn Flag() bool {
            return 42
        }
    "#
    );
}

#[test]
fn diag_missing_explicit_return() {
    snapshot_diag!(
        "diag_missing_explicit_return",
        r#"
        package main

        fn Missing(x int) int {
            if x > 0 {
                return x
            }
        }
    "#
    );
}

#[test]
fn diag_redeclaration_and_loop_control() {
    snapshot_diag!(
        "diag_redeclaration_and_loop_control",
        r#"
        package main

        fn Bad() int {
            x := 1
            x := 2
            break
            return x
        }
    "#
    );
}

#[test]
fn mir_short_circuit_and_loop() {
    snapshot_mir!(
        "mir_short_circuit_and_loop",
        r#"
        package main

        fn CountEven(n int) int {
            i := 0
            count := 0
            for i < n {
                if i > 0 && i % 2 == 0 {
                    count = count + 1
                }
                i = i + 1
            }
            return count
        }
    "#
    );
}

#[test]
fn clif_fibonacci() {
    snapshot_clif!(
        "clif_fibonacci",
        r#"
        package main

        fn Fib(n int) int {
            if n <= 1 {
                return n
            }
            return Fib(n - 1) + Fib(n - 2)
        }
    "#
    );
}

#[test]
fn exec_arithmetic_and_precedence() {
    let prog = jit!(
        r#"
        package main

        fn Calc(a int, b int) int {
            x := a + b * 3 - 4 / 2
            return -x + (a % b)
        }
    "#
    );
    // a=10, b=3 => x = 10 + 9 - 2 = 17 => -17 + 1 = -16
    assert_eq!(prog.call_i64_2("Calc", 10, 3), -16);
}

#[test]
fn exec_recursive_fibonacci() {
    let prog = jit!(
        r#"
        package main

        fn Fib(n int) int {
            if n <= 1 {
                return n
            }
            return Fib(n - 1) + Fib(n - 2)
        }
    "#
    );
    assert_eq!(prog.call_i64_1("Fib", 0), 0);
    assert_eq!(prog.call_i64_1("Fib", 1), 1);
    assert_eq!(prog.call_i64_1("Fib", 10), 55);
}

#[test]
fn exec_loops_break_continue_and_mutation() {
    let prog = jit!(
        r#"
        package main

        fn SumSkippingMultiplesOfThree(limit int) int {
            acc := 0
            i := 0
            for {
                i = i + 1
                if i > limit {
                    break
                }
                if i % 3 == 0 {
                    continue
                }
                acc = acc + i
            }
            return acc
        }
    "#
    );
    // 1 + 2 + 4 + 5 + 7 + 8 + 10 = 37
    assert_eq!(prog.call_i64_1("SumSkippingMultiplesOfThree", 10), 37);
}

#[test]
fn exec_short_circuit_avoids_div_by_zero() {
    let prog = jit!(
        r#"
        package main

        fn SafeAnd(d int) bool {
            return d != 0 && (100 / d) > 5
        }

        fn SafeOr(d int) bool {
            return d == 0 || (100 / d) > 5
        }
    "#
    );
    assert!(!prog.call_bool_1("SafeAnd", 0));
    assert!(prog.call_bool_1("SafeAnd", 10));
    assert!(!prog.call_bool_1("SafeAnd", 50));
    assert!(prog.call_bool_1("SafeOr", 0));
    assert!(prog.call_bool_1("SafeOr", 10));
    assert!(!prog.call_bool_1("SafeOr", 50));
}

#[test]
fn exec_local_int_inference_from_return_type() {
    let prog = jit!(
        r#"
        package main

        fn AddTenI32(x i32) i32 {
            offset := 10
            return x + offset
        }
    "#
    );
    assert_eq!(prog.call_i32_1("AddTenI32", 32), 42);
}

#[test]
fn aot_emits_valid_object_file() {
    let bytes = compile_aot_object!(
        r#"
        package main

        fn Helper(x int) int {
            return x * 2
        }

        fn main() int {
            return Helper(21)
        }
    "#
    );
    assert!(!bytes.is_empty());
    // Native Linux ELF magic header
    #[cfg(target_os = "linux")]
    assert_eq!(&bytes[..4], b"\x7fELF");
}
