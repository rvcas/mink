use mink_test_support::{
    compile_aot_object, jit, jit_packages, snapshot_ast, snapshot_clif, snapshot_diag,
    snapshot_diag_packages, snapshot_mir,
};

#[test]
fn ast_closures_floats_const_var_for_and_panic() {
    snapshot_ast!(
        "ast_closures_floats_const_var_for_and_panic",
        r#"
        package main

        const Scale f64 = 2.5
        const Mask = 0xFF & 0b1111_0000

        fn Apply(f fn(int) int, x int) int {
            return f(x)
        }

        fn Demo() int {
            const Step = 2
            var acc int = 0
            for i := 0; i < 10; i += Step {
                if i == 4 {
                    continue
                }
                acc += i
            }
            add := fn(v int) int {
                acc += v
                return acc
            }
            defer fn() {
                recover()
            }()
            var x f64 = f64(Apply(add, Mask)) * Scale
            if x < 0.0 {
                panic("negative")
            }
            return int(x) ^ ^0
        }
    "#
    );
}

#[test]
fn diag_var_const_cast_and_panic_errors() {
    snapshot_diag!(
        "diag_var_const_cast_and_panic_errors",
        r#"
        package main

        fn NonConst(x int) int {
            return x + 1
        }

        const BadConst = NonConst(1)

        fn Bad(n int) int {
            var uninit int
            badCast := f64("nope")
            panic(123)
            r := recover(1)
            y := n(1)
            return uninit + int(badCast) + y
        }
    "#
    );
}

#[test]
fn diag_unexported_const_across_packages() {
    snapshot_diag_packages!("diag_unexported_const_across_packages", [
        "cfg/cfg.mink" => r#"
            package cfg

            const PublicLimit = 100
            const secretLimit = 42
        "#,
        "main.mink" => r#"
            package main

            import "cfg"

            fn Read() int {
                return cfg.PublicLimit + cfg.secretLimit
            }
        "#,
    ]);
}

#[test]
fn mir_closures_floats_and_panic_recover() {
    snapshot_mir!(
        "mir_closures_floats_and_panic_recover",
        r#"
        package main

        fn Inc(x int) int {
            return x + 1
        }

        fn SafeDiv(a int, b int) int {
            res := 0
            defer fn() {
                match recover() {
                    Some(_) => { res = -1 }
                    None => {}
                }
            }()
            if b == 0 {
                panic("div by zero")
            }
            f := Inc
            res = int(f64(f(a)) / f64(b))
            return res
        }
    "#
    );
}

#[test]
fn clif_closure_and_float_cast() {
    snapshot_clif!(
        "clif_closure_and_float_cast",
        r#"
        package main

        fn Scale(n int) f64 {
            k := 2.5
            f := fn(x int) f64 {
                return f64(x) * k
            }
            return f(n)
        }
    "#
    );
}

#[test]
fn exec_panic_and_recover_nested_defer_and_goroutine() {
    let prog = jit!(
        r#"
        package main

        fn NoPanicRecover() int {
            match recover() {
                Some(_) => { return 1 }
                None => { return 0 }
            }
        }

        fn Boom(msg string) int {
            panic(msg)
        }

        fn Middle(log *[]int, trigger bool) int {
            defer fn() {
                *log = append(*log, 20)
            }()
            if false {
                defer fn() {
                    *log = append(*log, 999)
                }()
            }
            if trigger {
                return Boom("kaboom")
            }
            return 7
        }

        fn TestDeepUnwindAndOrder() int {
            log := []int{}
            recovered := ""

            run := fn() {
                defer fn() {
                    log = append(log, 10)
                    match recover() {
                        Some(msg) => { recovered = msg }
                        None => {}
                    }
                }()
                defer fn() {
                    log = append(log, 15)
                }()
                Middle(&log, true)
                log = append(log, 888)
            }
            run()

            if recovered != "kaboom" {
                return -1
            }
            // LIFO unwind order: Middle's defer (20), then run's second defer (15), then first defer (10).
            if len(log) != 3 {
                return -2
            }
            return log[0] * 10000 + log[1] * 100 + log[2]
        }

        fn TestRepanicCaughtByOuter() int {
            outerMsg := ""
            outer := fn() {
                defer fn() {
                    match recover() {
                        Some(m) => { outerMsg = m }
                        None => {}
                    }
                }()
                inner := fn() {
                    defer fn() {
                        match recover() {
                            Some(m) => { panic(m + "->escalated") }
                            None => {}
                        }
                    }()
                    panic("first")
                }
                inner()
            }
            outer()
            if outerMsg == "first->escalated" {
                return 42
            }
            return 0
        }

        fn TestPanicRecoverInGoroutine() int {
            ch := make(chan string, 1)
            go fn() {
                defer fn() {
                    match recover() {
                        Some(msg) => { ch <- msg }
                        None => { ch <- "none" }
                    }
                }()
                Boom("goroutine-boom")
            }()
            match <-ch {
                Some(s) => {
                    if s == "goroutine-boom" {
                        return 77
                    }
                    return -1
                }
                None => { return -2 }
            }
        }

        fn TestNormalDeferStillWorks() int {
            log := []int{}
            Middle(&log, false)
            if len(log) == 1 && log[0] == 20 {
                return 1
            }
            return 0
        }
    "#
    );

    assert_eq!(prog.call_i64("NoPanicRecover"), 0);
    assert_eq!(prog.call_i64("TestDeepUnwindAndOrder"), 201510);
    assert_eq!(prog.call_i64("TestRepanicCaughtByOuter"), 42);
    assert_eq!(prog.call_i64("TestPanicRecoverInGoroutine"), 77);
    assert_eq!(prog.call_i64("TestNormalDeferStillWorks"), 1);
}

#[test]
fn exec_closures_capture_mutation_nesting_fn_values_and_gc() {
    let prog = jit!(
        r#"
        package main

        type Boxed struct {
            Label string
            Apply fn(int) int
        }

        fn Double(x int) int {
            return x * 2
        }

        fn Id[T](x T) T {
            return x
        }

        fn MakeCounter(start int) fn() int {
            n := start
            return fn() int {
                n += 1
                return n
            }
        }

        fn Fold(xs []int, init int, f fn(int, int) int) int {
            acc := init
            for _, v := range xs {
                acc = f(acc, v)
            }
            return acc
        }

        fn TestCounterAndParamCapture() int {
            c1 := MakeCounter(10)
            c2 := MakeCounter(100)
            a := c1() // 11
            b := c1() // 12
            c := c2() // 101
            d := c1() // 13
            return a + b + c + d
        }

        fn TestThreeLevelNestedClosure() int {
            total := 0
            makeAdder := fn(step int) fn() fn(int) int {
                return fn() fn(int) int {
                    return fn(mult int) int {
                        total += step * mult
                        return total
                    }
                }
            }
            f := makeAdder(5)()
            f(2) // 10
            f(3) // 25
            return total
        }

        fn TestTopLevelAndGenericFnValues() int {
            f := Double
            g := Id[int]
            xs := []int{1, 2, 3, 4}
            sum := Fold(xs, 0, fn(a int, b int) int { return a + b })
            return f(g(sum))
        }

        fn TestClosuresInStructSliceChannelAndGc() int {
            prefix := "hello-"
            suffix := "mink"
            makeGreeting := fn(tag string) string {
                return prefix + tag + "-" + suffix
            }

            // Force garbage collection while closure env holds heap-allocated strings & slices.
            gc()

            b := Boxed{
                Label: makeGreeting("v8"),
                Apply: fn(x int) int { return x + len(prefix) },
            }
            fns := []fn(int) int{b.Apply, Double}

            ch := make(chan fn(int) int, 1)
            go fn(out chan fn(int) int) {
                base := 30
                out <- fn(k int) int {
                    return base + k
                }
            }(ch)

            gc()

            got := 0
            match <-ch {
                Some(cb) => { got = cb(12) }
                None => {}
            }

            if b.Label != "hello-v8-mink" {
                return -1
            }
            return fns[0](4) + fns[1](5) + got
        }
    "#
    );

    assert_eq!(
        prog.call_i64("TestCounterAndParamCapture"),
        11 + 12 + 101 + 13
    );
    assert_eq!(prog.call_i64("TestThreeLevelNestedClosure"), 25);
    assert_eq!(prog.call_i64("TestTopLevelAndGenericFnValues"), 20);
    // fns[0](4) = 4 + 6 = 10, fns[1](5) = 10, got = 42 => 62
    assert_eq!(prog.call_i64("TestClosuresInStructSliceChannelAndGc"), 62);
}

#[test]
fn exec_floats_widths_casts_bitwise_const_var_compound_and_3clause_for() {
    let prog = jit!(
        r#"
        package main

        const Pi f64 = 3.14159
        const HexMask = 0x0F
        const BinFlag = 0b1010_0101
        const OctPerm = 0o755
        const Derived = (HexMask + 1) * 2
        const Greeting = "hi"

        fn TestFloat64() f64 {
            var a f64 = 1.5e1
            var b f64 = 2.5
            c := -(a / b) + 10.25
            c *= 2.0
            c -= 0.5
            if c >= 8.0 && c <= 8.5 {
                return c
            }
            return -1.0
        }

        fn TestFloat32() f32 {
            var a f32 = 1.5
            var b f32 = 2.0
            return a * b + 0.5
        }

        fn TestCastsAndWidths() int {
            var s8 i8 = -10
            var u u8 = 250
            var s32 i32 = i32(s8)
            var u64v u64 = u64(u)
            // Unsigned vs signed comparison & division:
            var high u8 = 200
            var low u8 = 10
            if !(high > low) {
                return -1
            }
            q := high / low // 20
            r := high % 7   // 4

            // Signed arithmetic shift right vs unsigned logical shift right:
            var neg i32 = -16
            sShift := neg >> 2 // -4
            var pos u32 = 16
            uShift := pos >> 2 // 4

            // Int <-> Float casts:
            f := f64(s32) + 3.75 // -6.25
            f32v := f32(f)
            back := int(f64(f32v)) // -6

            return int(u64v) + int(q) + int(r) + int(sShift) + int(uShift) + back
        }

        fn TestBitwiseConstVarAndCompound() int {
            const LocalBase = Derived + 10 // 42
            var x int = HexMask | 0xF0     // 0xFF = 255
            x &= 0x3C                      // 60
            x ^= 0x0F                      // 51
            x <<= 1                        // 102
            x >>= 2                        // 25
            x += 5                         // 30
            x -= 2                         // 28
            x *= 3                         // 84
            x /= 4                         // 21
            x %= 10                        // 1

            var b byte = 0b0000_1111
            nb := ^b // 0b1111_0000 = 240

            s := Greeting
            s += "!"
            if s != "hi!" {
                return -1
            }

            return LocalBase + x + int(nb) + BinFlag + OctPerm
        }

        fn TestThreeClauseForAndContinue() int {
            sum := 0
            // Continue MUST execute `i += 1` so loop terminates and skips odd numbers.
            for i := 0; i < 10; i += 1 {
                if i % 2 == 1 {
                    continue
                }
                if i == 8 {
                    break
                }
                sum += i
            }
            // 0 + 2 + 4 + 6 = 12
            return sum
        }
    "#
    );

    assert!((prog.call_f64("TestFloat64") - 8.0).abs() < 1e-9);
    assert!((prog.call_f32("TestFloat32") - 3.5).abs() < 1e-6);
    // 250 + 20 + 4 + (-4) + 4 + (-6) = 268
    assert_eq!(prog.call_i64("TestCastsAndWidths"), 268);
    // 42 + 1 + 240 + 165 + 493 = 941
    assert_eq!(prog.call_i64("TestBitwiseConstVarAndCompound"), 941);
    assert_eq!(prog.call_i64("TestThreeClauseForAndContinue"), 12);
}

#[test]
fn exec_cross_package_const_and_fn_values() {
    let prog = jit_packages!([
        "mathx/mathx.mink" => r#"
            package mathx

            const Factor = 3

            fn Square(x int) int {
                return x * x
            }
        "#,
        "main.mink" => r#"
            package main

            import "mathx"

            fn MapSum(xs []int, f fn(int) int) int {
                acc := 0
                for _, v := range xs {
                    acc += f(v)
                }
                return acc
            }

            fn Run() int {
                f := mathx.Square
                return MapSum([]int{1, 2, 3}, f) * mathx.Factor
            }
        "#,
    ]);

    // (1 + 4 + 9) * 3 = 42
    assert_eq!(prog.call_i64("Run"), 42);
}

#[test]
fn aot_emits_valid_object_for_slice8_features() {
    let bytes = compile_aot_object!(
        r#"
        package main

        const Scale f64 = 2.0

        fn main() int {
            var acc int = 0
            defer fn() {
                recover()
            }()
            add := fn(x int) int {
                acc += x
                return acc
            }
            for i := 0; i < 5; i += 1 {
                add(i)
            }
            if acc < 0 {
                panic("impossible")
            }
            return int(f64(acc) * Scale)
        }
    "#
    );

    assert!(bytes.len() > 64, "object file unexpectedly small");
    assert_eq!(&bytes[0..4], b"\x7fELF", "expected valid ELF object header");
}
