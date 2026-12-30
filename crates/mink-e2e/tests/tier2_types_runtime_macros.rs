//! Tier 2 E2E Types, Runtime, AOT/DWARF, FFI & Macros Boundary/Negative Suite
//! (F8, F9, F17–F19, F24, F36–F42 — 13 features × 5 tests = 65 tests).
//!
//! Every test is opaque-box, requirement-driven, and executes strictly in-process
//! (zero binary/process spawning, zero third-party library tests, zero `#[ignore]`).
//! Negative tests verify clean `miette` rendering and phase isolation without ICEs.

use std::collections::BTreeSet;
use std::time::Duration;

use mink_e2e::{
    Architecture, BinaryFormat, DiagSummary, ObjectKind, assert_aot_links,
    assert_aot_packages_links, assert_compile_err, assert_compile_ok, assert_no_ice,
    assert_packages_err, compile_aot_object, compile_aot_object_named, compile_aot_object_packages,
    gc_stats, indoc, inspect_object, link_aot_object_and_inspect, run_i64, run_packages_i64,
    sched_stats, timer_stats, wait_for_sched_completed, wait_for_timers_fired, with_gc_tuning,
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

/// Asserts a clean semantic/macro error (`E02xx`) with non-empty `miette` output
/// and zero lexer (`E00xx`) or parser (`E01xx`) errors.
fn assert_sema_err(source: &str) -> DiagSummary {
    let summary = assert_compile_err(source);
    assert!(
        !summary.plain.trim().is_empty(),
        "miette rendered empty diagnostic output"
    );
    assert!(
        !summary.has_code_prefix("E00") && !summary.has_code_prefix("E01"),
        "expected semantic/macro error without lexer/parser errors, got codes {:?}:\n{}",
        summary.codes,
        summary.plain
    );
    assert!(
        summary.has_code_prefix("E02") || summary.has_code_prefix("E04"),
        "expected E02xx semantic/macro diagnostic, got codes {:?}:\n{}",
        summary.codes,
        summary.plain
    );
    summary
}

/// Asserts a clean multi-package semantic/macro error (`E02xx`) with non-empty
/// `miette` output and zero lexer (`E00xx`) or parser (`E01xx`) errors.
fn assert_packages_sema_err(files: &[(&str, &str)]) -> DiagSummary {
    let summary = assert_packages_err(files);
    assert!(
        !summary.plain.trim().is_empty(),
        "miette rendered empty multi-package diagnostic output"
    );
    assert!(
        !summary.has_code_prefix("E00") && !summary.has_code_prefix("E01"),
        "expected semantic/macro error without lexer/parser errors, got codes {:?}:\n{}",
        summary.codes,
        summary.plain
    );
    assert!(
        summary.has_code_prefix("E02") || summary.has_code_prefix("E04"),
        "expected E02xx semantic/macro diagnostic, got codes {:?}:\n{}",
        summary.codes,
        summary.plain
    );
    summary
}

/// Asserts a clean FFI semantic/ABI error (`E02xx` or `E03xx`) with non-empty
/// `miette` output and zero lexer (`E00xx`) or parser (`E01xx`) errors.
fn assert_ffi_sema_err(source: &str) -> DiagSummary {
    let summary = assert_compile_err(source);
    assert!(
        !summary.plain.trim().is_empty(),
        "miette rendered empty FFI diagnostic output"
    );
    assert!(
        !summary.has_code_prefix("E00") && !summary.has_code_prefix("E01"),
        "expected FFI semantic/codegen error without lexer/parser errors, got codes {:?}:\n{}",
        summary.codes,
        summary.plain
    );
    assert!(
        summary.has_code_prefix("E02")
            || summary.has_code_prefix("E03")
            || summary.has_code_prefix("E04"),
        "expected E02xx or E03xx FFI diagnostic, got codes {:?}:\n{}",
        summary.codes,
        summary.plain
    );
    summary
}

/// Asserts a clean parser-or-sema error (`E01xx` or `E02xx`, never `E00xx`) with
/// non-empty `miette` output. Call only after a valid-syntax `assert_compile_ok`
/// baseline guard for the feature under test.
fn assert_parser_or_sema_err(source: &str) -> DiagSummary {
    let summary = assert_compile_err(source);
    assert!(
        !summary.plain.trim().is_empty(),
        "miette rendered empty diagnostic output"
    );
    assert!(
        !summary.has_code_prefix("E00")
            && (summary.has_code_prefix("E01")
                || summary.has_code_prefix("E02")
                || summary.has_code_prefix("E04")),
        "expected parser (E01xx) or sema (E02xx) diagnostic, got codes {:?}:\n{}",
        summary.codes,
        summary.plain
    );
    summary
}

// ============================================================================
// F8: Type aliases & nominal newtypes (5 tests)
// ============================================================================

#[test]
fn tier2_f08_cyclic_and_recursive_type_alias_errors() {
    let direct_cycle = indoc! {r#"
        package main

        type SelfAlias = SelfAlias

        fn Use(x SelfAlias) int { return 0 }
    "#};
    let s1 = assert_sema_err(direct_cycle);
    assert!(
        !s1.has_code("E0202"),
        "direct alias cycle must be caught as cycle, not unknown type E0202:\n{}",
        s1.plain
    );

    let mutual_cycle = indoc! {r#"
        package main

        type A = B
        type B = A

        fn Use(x A) int { return 0 }
    "#};
    let s2 = assert_sema_err(mutual_cycle);
    assert!(
        !s2.has_code("E0202"),
        "mutual alias cycle must be caught as cycle, not unknown type E0202:\n{}",
        s2.plain
    );

    let generic_cycle = indoc! {r#"
        package main

        type Loop[T] = Loop[T]

        fn Use(x Loop[int]) int { return 0 }
    "#};
    let s3 = assert_sema_err(generic_cycle);
    assert!(
        !s3.has_code("E0202"),
        "generic alias cycle must be caught as cycle, not unknown type E0202:\n{}",
        s3.plain
    );
}

#[test]
fn tier2_f08_nominal_newtype_implicit_conversion_rejected() {
    let int_to_newtype = indoc! {r#"
        package main

        type UserId int

        fn TakesUser(u UserId) int { return int(u) }

        fn Bad() int {
            var raw int = 42
            return TakesUser(raw)
        }
    "#};
    assert_sema_err(int_to_newtype);

    let cross_newtype = indoc! {r#"
        package main

        type UserId int
        type OrderId int

        fn TakesUser(u UserId) int { return int(u) }

        fn Bad() int {
            return TakesUser(OrderId(42))
        }
    "#};
    assert_sema_err(cross_newtype);

    let mixed_arith = indoc! {r#"
        package main

        type UserId int
        type OrderId int

        fn Bad() int {
            x := UserId(1) + OrderId(2)
            return int(x)
        }
    "#};
    assert_sema_err(mixed_arith);
}

#[test]
fn tier2_f08_nominal_newtype_missing_and_uninherited_methods_rejected() {
    let uninherited = indoc! {r#"
        package main

        type Inner struct {
            Val int
        }

        impl Inner {
            fn Get(*self) int { return self.Val }
        }

        type Wrapper Inner

        fn Bad() int {
            w := Wrapper(Inner{Val: 5})
            return w.Get()
        }
    "#};
    let s1 = assert_sema_err(uninherited);
    assert!(
        s1.has_code("E0233"),
        "expected E0233 uninherited method on newtype, got {:?}:\n{}",
        s1.codes,
        s1.plain
    );

    let missing_method = indoc! {r#"
        package main

        type UserId int

        fn Bad() int {
            u := UserId(1)
            return u.Missing()
        }
    "#};
    let s2 = assert_sema_err(missing_method);
    assert!(
        s2.has_code("E0233"),
        "expected E0233 missing method on newtype, got {:?}:\n{}",
        s2.codes,
        s2.plain
    );
}

#[test]
fn tier2_f08_nested_and_generic_type_alias_boundary() {
    let ok_src = indoc! {r#"
        package main

        type Base = int
        type Mid = Base
        type Top = Mid

        type Pair[A, B] = (A, B)
        type SamePair[T] = Pair[T, T]
        type MaybePair[T] = Option[SamePair[T]]

        type UserId int

        impl UserId {
            fn Double(self) int {
                return int(self) * 2
            }
        }

        type UID = UserId

        fn SumMaybePair(mp MaybePair[Top]) int {
            match mp {
                Some(p) => { return p.0 + p.1 }
                None => { return -1 }
            }
        }

        fn AcceptUID(u UID) int {
            return u.Double()
        }

        fn Run() int {
            var a Top = 15
            var b Base = 27
            var mp MaybePair[Top] = Some((a, b))
            if SumMaybePair(mp) != 42 { return 1 }
            if SumMaybePair(None) != -1 { return 2 }

            rawId := UserId(11)
            var aliasId UID = rawId
            if AcceptUID(rawId) != 22 { return 3 }
            if aliasId.Double() != 22 { return 4 }
            return 0
        }
    "#};
    assert_eq!(run_i64(ok_src, "Run"), 0);

    let bad_arity = indoc! {r#"
        package main

        type Wrap[T] = Option[T]

        fn Bad() int {
            var bad Wrap[int, string] = None
            match bad {
                Some(_) => { return 1 }
                None => { return 0 }
            }
        }
    "#};
    assert_sema_err(bad_arity);
}

#[test]
fn tier2_f08_newtype_explicit_cast_i64_and_scalar_extremes() {
    let src = indoc! {r#"
        package main

        const MinI64 int = -9223372036854775807 - 1
        const MaxI64 int = 9223372036854775807

        type SignedId int
        type ByteTag u8
        type Flt f64

        fn Run() int {
            minId := SignedId(MinI64)
            maxId := SignedId(MaxI64)
            if int(minId) != MinI64 { return 1 }
            if int(maxId) != MaxI64 { return 2 }
            if !(minId < maxId) { return 3 }
            if SignedId(0) != SignedId(-0) { return 4 }

            loB := ByteTag(u8(0))
            hiB := ByteTag(u8(255))
            if u8(loB) != u8(0) || u8(hiB) != u8(255) { return 5 }

            negZ := Flt(-0.0)
            if f64(negZ) != 0.0 { return 6 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

// ============================================================================
// F9: Fixed-size arrays `[N]T` + >512B GC bitmaps (5 tests)
// ============================================================================

#[test]
fn tier2_f09_large_array_over_512b_gc_overflow_bitmap_and_write_barrier() {
    let src = indoc! {r#"
        package main

        import "std/fmt"

        type Node struct {
            Val int
        }

        // 100 * 8B = 800B (> 512B); 80 * 16B = 1280B (> 512B); total = 2080B.
        // Ptrs[64..99] occupy byte offsets 512..792; Tags[32..79] occupy offsets 512..1264.
        type BigHolder struct {
            Ptrs [100]*Node
            Tags [80]string
        }

        fn MakeNode(v int) *Node {
            n := Node{Val: v}
            return &n
        }

        fn NewHolder(seed *Node) *BigHolder {
            h := BigHolder{
                Ptrs: [seed; 100],
                Tags: ["init"; 80],
            }
            for i := 0; i < 100; i += 1 {
                h.Ptrs[i] = MakeNode(2000 + i)
            }
            for i := 0; i < 80; i += 1 {
                h.Tags[i] = fmt.Sprintf("init-%d", i)
            }
            return &h
        }

        fn OverwritePtrs(h *BigHolder, seed *Node, base int) {
            replacementPtrs := [seed; 100]
            for i := 0; i < 100; i += 1 {
                replacementPtrs[i] = MakeNode(base + i)
            }
            h.Ptrs = replacementPtrs
        }

        fn Run() int {
            seed := MakeNode(-1)
            holder := NewHolder(seed)

            // Stack-rooted array > 512B (800B) with live pointers beyond byte offset 512.
            stackPtrs := [seed; 100]
            for i := 0; i < 100; i += 1 {
                stackPtrs[i] = MakeNode(1000 + i)
            }

            // Concurrent GC-churn goroutine stressing mark-sweep and write barriers.
            gcDone := make(chan int, 1)
            go fn() {
                for round := 0; round < 12; round += 1 {
                    for k := 0; k < 100; k += 1 {
                        MakeNode(70000 + round * 1000 + k)
                        fmt.Sprintf("bg-garbage-%d-%d", round, k)
                    }
                    gc()
                }
                gcDone <- 1
            }()

            // 1. Mutate indices strictly beyond byte offset 512 with brand-new heap objects.
            for i := 64; i < 100; i += 1 {
                holder.Ptrs[i] = MakeNode(3000 + i)
            }
            for i := 32; i < 80; i += 1 {
                holder.Tags[i] = fmt.Sprintf("high-%d", i)
            }
            gc()

            for i := 64; i < 100; i += 1 {
                if holder.Ptrs[i].Val != 3000 + i {
                    <-gcDone
                    return 1
                }
            }

            // 2. Whole-array aggregate overwrite into heap object while concurrent GC runs
            //    (exercises extended overflow bitmap write barrier beyond bit 63).
            //    Executed in a helper so `replacementPtrs`'s `MinkGcFrame` pops before churn/GC,
            //    guaranteeing `holder.Ptrs` on the heap is the sole root keeping nodes alive.
            OverwritePtrs(holder, seed, 4000)
            OverwritePtrs(holder, seed, 5000)

            for k := 0; k < 400; k += 1 {
                MakeNode(90000 + k)
                fmt.Sprintf("churn-%d", k)
            }
            gc()
            gc()
            <-gcDone

            // 3. Verify every element across low and >512B high offsets survived intact.
            for i := 0; i < 100; i += 1 {
                if holder.Ptrs[i].Val != 5000 + i { return 2 }
                if stackPtrs[i].Val != 1000 + i { return 3 }
            }
            for i := 0; i < 32; i += 1 {
                if holder.Tags[i] != fmt.Sprintf("init-%d", i) { return 4 }
            }
            for i := 32; i < 80; i += 1 {
                if holder.Tags[i] != fmt.Sprintf("high-%d", i) { return 5 }
            }
            return 0
        }
    "#};

    with_gc_tuning(10, 1024, || {
        let before = gc_stats();
        let res = run_i64(src, "Run");
        let after = gc_stats();
        assert_eq!(res, 0);
        assert!(
            after.collections > before.collections,
            "expected GC collections to increase during >512B array stress test, before={} after={}",
            before.collections,
            after.collections
        );
    });
}

#[test]
fn tier2_f09_zero_length_array_boundary() {
    let src = indoc! {r#"
        package main

        type EmptyWrap struct {
            Empty [0]int
            Tag int
        }

        fn CheckZero(x [0]int) int {
            return len(x) + cap(x)
        }

        fn Run() int {
            a := [0]int{}
            b := [0]string{}
            c := [7; 0]
            if len(a) != 0 || cap(a) != 0 { return 1 }
            if len(b) != 0 || cap(b) != 0 { return 2 }
            if len(c) != 0 || cap(c) != 0 { return 3 }

            iters := 0
            for range a {
                iters += 1
            }
            for i, v := range a {
                iters += i + v + 1
            }
            if iters != 0 { return 4 }

            s := a[0:0]
            if len(s) != 0 { return 5 }
            if CheckZero(a) != 0 { return 6 }

            w := EmptyWrap{Empty: a, Tag: 77}
            if w.Tag != 77 || len(w.Empty) != 0 { return 7 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier2_f09_array_out_of_bounds_index_panic_safely_recovered() {
    let src = indoc! {r#"
        package main

        fn Run() int {
            arr := [3]int{10, 20, 30}
            hi := 3
            neg := -1
            end := 5
            caught := 0
            sink := 0

            fn() {
                defer fn() {
                    match recover() {
                        Some(m) => {
                            if len(m) > 0 { caught += 1 }
                        }
                        None => {}
                    }
                }()
                sink = arr[hi]
            }()

            fn() {
                defer fn() {
                    match recover() {
                        Some(m) => {
                            if len(m) > 0 { caught += 1 }
                        }
                        None => {}
                    }
                }()
                sink = arr[neg]
            }()

            fn() {
                defer fn() {
                    match recover() {
                        Some(m) => {
                            if len(m) > 0 { caught += 1 }
                        }
                        None => {}
                    }
                }()
                sub := arr[1:end]
                sink = len(sub)
            }()

            if caught != 3 { return 1 }
            if arr[0] + arr[1] + arr[2] + sink != 60 { return 2 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier2_f09_array_literal_wrong_element_count_rejected() {
    let too_few = indoc! {r#"
        package main

        fn Bad() int {
            a := [3]int{1, 2}
            return a[0]
        }
    "#};
    assert_sema_err(too_few);

    let too_many = indoc! {r#"
        package main

        fn Bad() int {
            a := [2]int{1, 2, 3}
            return a[0]
        }
    "#};
    assert_sema_err(too_many);

    let empty_nonzero = indoc! {r#"
        package main

        fn Bad() int {
            a := [3]int{}
            return len(a)
        }
    "#};
    assert_sema_err(empty_nonzero);
}

#[test]
fn tier2_f09_array_negative_or_non_constant_length_rejected() {
    assert_compile_ok(indoc! {r#"
        package main

        fn Ok() int {
            a := [2]int{1, 2}
            return a[0] + a[1]
        }
    "#});

    let neg_lit = indoc! {r#"
        package main

        fn Bad() int {
            a := [-1]int{}
            return len(a)
        }
    "#};
    assert_parser_or_sema_err(neg_lit);

    let neg_repeat = indoc! {r#"
        package main

        fn Bad() int {
            a := [1; -2]
            return len(a)
        }
    "#};
    assert_parser_or_sema_err(neg_repeat);

    let runtime_len = indoc! {r#"
        package main

        fn Bad(n int) int {
            a := [n]int{}
            return len(a)
        }
    "#};
    assert_parser_or_sema_err(runtime_len);

    let runtime_repeat = indoc! {r#"
        package main

        fn Bad(n int) int {
            a := [0; n]
            return len(a)
        }
    "#};
    assert_parser_or_sema_err(runtime_repeat);
}

// ============================================================================
// F17: Generic methods (5 tests)
// ============================================================================

#[test]
fn tier2_f17_generic_method_wrong_type_arg_count_rejected() {
    assert_compile_ok(indoc! {r#"
        package main

        type Box[T] struct {
            Val T
        }

        impl[T] Box[T] {
            fn Map[U](self, f fn(T) U) Box[U] {
                return Box[U]{Val: f(self.Val)}
            }

            fn Pair[U, V](self, u U, v V) (U, V) {
                return (u, v)
            }
        }

        fn Ok() int {
            b := Box[int]{Val: 1}
            r := b.Map[int](fn(x int) int { return x })
            p := b.Pair[int, string](1, "a")
            return r.Val + p.0 + len(p.1)
        }
    "#});

    let too_many = indoc! {r#"
        package main

        type Box[T] struct {
            Val T
        }

        impl[T] Box[T] {
            fn Map[U](self, f fn(T) U) Box[U] {
                return Box[U]{Val: f(self.Val)}
            }
        }

        fn Bad() int {
            b := Box[int]{Val: 1}
            r := b.Map[int, int](fn(x int) int { return x })
            return r.Val
        }
    "#};
    assert_sema_err(too_many);

    let too_few = indoc! {r#"
        package main

        type Box[T] struct {
            Val T
        }

        impl[T] Box[T] {
            fn Pair[U, V](self, u U, v V) (U, V) {
                return (u, v)
            }
        }

        fn Bad() int {
            b := Box[int]{Val: 1}
            p := b.Pair[int](1, "a")
            return p.0
        }
    "#};
    assert_sema_err(too_few);
}

#[test]
fn tier2_f17_generic_method_unsatisfied_trait_bound_rejected() {
    let explicit = indoc! {r#"
        package main

        type Scorer interface {
            fn Score(*self) int
        }

        type Plain struct {
            X int
        }

        type Box[T] struct {
            Val T
        }

        impl[T] Box[T] {
            fn AddScore[U Scorer](*self, u *U) int {
                return u.Score()
            }
        }

        fn Bad() int {
            b := Box[int]{Val: 1}
            p := Plain{X: 2}
            return b.AddScore[Plain](&p)
        }
    "#};
    let s1 = assert_sema_err(explicit);
    assert!(
        s1.has_code("E0256"),
        "expected E0256 unsatisfied bound on explicit generic method call, got {:?}:\n{}",
        s1.codes,
        s1.plain
    );

    let inferred = indoc! {r#"
        package main

        type Scorer interface {
            fn Score(*self) int
        }

        type Plain struct {
            X int
        }

        type Box[T] struct {
            Val T
        }

        impl[T] Box[T] {
            fn AddScore[U Scorer](*self, u *U) int {
                return u.Score()
            }
        }

        fn Bad() int {
            b := Box[int]{Val: 1}
            p := Plain{X: 2}
            return b.AddScore(&p)
        }
    "#};
    let s2 = assert_sema_err(inferred);
    assert!(
        s2.has_code("E0256"),
        "expected E0256 unsatisfied bound on inferred generic method call, got {:?}:\n{}",
        s2.codes,
        s2.plain
    );
}

#[test]
fn tier2_f17_static_generic_method_type_mismatch_rejected() {
    let arg_mismatch = indoc! {r#"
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

        fn Bad() int {
            b := Factory.Wrap[int]("not-an-int")
            return b.Val
        }
    "#};
    let s1 = assert_sema_err(arg_mismatch);
    assert!(
        s1.has_code("E0206"),
        "expected E0206 arg mismatch on static generic method, got {:?}:\n{}",
        s1.codes,
        s1.plain
    );

    let ret_mismatch = indoc! {r#"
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

        fn Bad() int {
            var s string = Factory.Wrap[int](42).Val
            return len(s)
        }
    "#};
    let s2 = assert_sema_err(ret_mismatch);
    assert!(
        s2.has_code("E0206"),
        "expected E0206 return mismatch on static generic method, got {:?}:\n{}",
        s2.codes,
        s2.plain
    );
}

#[test]
fn tier2_f17_generic_method_unit_struct_and_identity_boundary() {
    let src = indoc! {r#"
        package main

        type Unit struct {}

        impl Unit {
            fn Id[T](self, x T) T {
                return x
            }

            fn Pair[T](*self, x T) (Unit, T) {
                return (Unit{}, x)
            }
        }

        type Box[T] struct {
            Val T
        }

        impl[T] Box[T] {
            fn Map[U](self, f fn(T) U) Box[U] {
                return Box[U]{Val: f(self.Val)}
            }
        }

        fn Run() int {
            u := Unit{}
            if u.Id[int](42) != 42 { return 1 }
            if u.Id("mink") != "mink" { return 2 }
            u2 := u.Id(Unit{})
            p := u2.Pair[bool](true)
            if !p.1 { return 3 }
            bu := Box[Unit]{Val: p.0}
            mapped := bu.Map[int](fn(v Unit) int { return 99 })
            if mapped.Val != 99 { return 4 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier2_f17_chained_and_nested_generic_method_calls() {
    let src = indoc! {r#"
        package main

        type Box[T] struct {
            Val T
        }

        impl[T] Box[T] {
            fn Map[U](self, f fn(T) U) Box[U] {
                return Box[U]{Val: f(self.Val)}
            }

            fn FlatMap[U](self, f fn(T) Box[U]) Box[U] {
                return f(self.Val)
            }

            fn Zip[U](self, other U) Box[(T, U)] {
                return Box[(T, U)]{Val: (self.Val, other)}
            }
        }

        fn IntToWord(x int) string {
            if x == 12 {
                return "twelve"
            }
            return "bad"
        }

        fn Run() int {
            chained := Box[int]{Val: 3}.Map[int](fn(x int) int { return x * 4 }).Map[string](IntToWord).FlatMap[int](fn(s string) Box[int] { return Box[int]{Val: len(s) + 10} }).Zip[bool](true)
            if chained.Val.0 != 16 || !chained.Val.1 { return 1 }

            nested := Box[Box[int]]{Val: Box[int]{Val: 7}}
            res := nested.Map[int](fn(inner Box[int]) int {
                return inner.Map[int](fn(v int) int { return v * 6 }).Val
            })
            if res.Val != 42 { return 2 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

// ============================================================================
// F18: Interface embedding / superinterfaces & static iface calls (5 tests)
// ============================================================================

#[test]
fn tier2_f18_cyclic_interface_embedding_rejected() {
    let direct = indoc! {r#"
        package main

        type SelfIface interface {
            SelfIface
            fn F(*self) int
        }
    "#};
    assert_sema_err(direct);

    let two_cycle = indoc! {r#"
        package main

        type A interface {
            B
            fn FA(*self) int
        }

        type B interface {
            A
            fn FB(*self) int
        }
    "#};
    assert_sema_err(two_cycle);

    let three_cycle = indoc! {r#"
        package main

        type A interface {
            B
            fn FA(*self) int
        }

        type B interface {
            C
            fn FB(*self) int
        }

        type C interface {
            A
            fn FC(*self) int
        }
    "#};
    assert_sema_err(three_cycle);
}

#[test]
fn tier2_f18_missing_superinterface_impl_rejected() {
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

        type OnlyWriter struct {
            V int
        }

        impl Writer for OnlyWriter {
            fn Write(*self, v int) { self.V += v }
        }

        impl ReadWriter for OnlyWriter {
            fn Flush(*self) int { return self.V }
        }
    "#};
    let summary = assert_sema_err(src);
    assert!(
        summary.contains("Reader") || summary.contains("OnlyWriter"),
        "expected diagnostic mentioning missing superinterface or type:\n{}",
        summary.plain
    );
}

#[test]
fn tier2_f18_superinterface_method_conflict_and_signature_mismatch_rejected() {
    let sig_mismatch = indoc! {r#"
        package main

        type Reader interface {
            fn Read(*self) int
        }

        type ReadWriter interface {
            Reader
            fn Flush(*self) int
        }

        type BadBuf struct {
            V int
        }

        impl Reader for BadBuf {
            fn Read(*self) string { return "wrong" }
        }

        impl ReadWriter for BadBuf {
            fn Flush(*self) int { return self.V }
        }
    "#};
    let s1 = assert_sema_err(sig_mismatch);
    assert!(
        s1.has_code("E0252"),
        "expected E0252 signature mismatch, got {:?}:\n{}",
        s1.codes,
        s1.plain
    );

    let dual_conflict = indoc! {r#"
        package main

        type A interface {
            fn Same(*self) int
        }

        type B interface {
            fn Same(*self) string
        }

        type C interface {
            A
            B
        }

        fn Use[T C](x *T) int {
            return x.Same()
        }
    "#};
    assert_sema_err(dual_conflict);
}

#[test]
fn tier2_f18_diamond_superinterface_upcast_preserves_dynamic_dispatch() {
    let src = indoc! {r#"
        package main

        type A interface {
            fn Id(*self) int
        }

        type B interface {
            A
            fn Bump(*self, delta int)
        }

        type C interface {
            A
            fn Tag(*self) int
        }

        type D interface {
            B
            C
            fn Extra(*self) int
        }

        type SmallNode struct {
            V int
        }

        impl A for SmallNode {
            fn Id(*self) int { return self.V }
        }

        impl B for SmallNode {
            fn Bump(*self, delta int) { self.V += delta }
        }

        impl C for SmallNode {
            fn Tag(*self) int { return 100 }
        }

        impl D for SmallNode {
            fn Extra(*self) int { return 1 }
        }

        type WideNode struct {
            Pad string
            V int
            Bonus int
        }

        impl A for WideNode {
            fn Id(*self) int { return self.V + self.Bonus }
        }

        impl B for WideNode {
            fn Bump(*self, delta int) { self.V += delta * 2 }
        }

        impl C for WideNode {
            fn Tag(*self) int { return 200 + len(self.Pad) }
        }

        impl D for WideNode {
            fn Extra(*self) int { return 2 }
        }

        fn ReadA(a A) int { return a.Id() }
        fn ViaB(b B) int {
            b.Bump(5)
            return ReadA(b)
        }
        fn ViaC(c C) int { return ReadA(c) + c.Tag() }

        fn Run() int {
            s := SmallNode{V: 10}
            w := WideNode{Pad: "wide", V: 20, Bonus: 3}
            var d1 D = &s
            var d2 D = &w
            items := []D{d1, d2}

            // SmallNode: ViaB -> V=15 -> ReadA=15; ViaC -> 15+100=115; Direct ReadA=15; Extra=1
            // WideNode: ViaB -> V=30 -> ReadA=33; ViaC -> 33+204=237; Direct ReadA=33; Extra=2
            if ViaB(items[0]) != 15 { return 1 }
            if ViaC(items[0]) != 115 { return 2 }
            if ReadA(items[0]) != 15 || items[0].Extra() != 1 { return 3 }

            if ViaB(items[1]) != 33 { return 4 }
            if ViaC(items[1]) != 237 { return 5 }
            if ReadA(items[1]) != 33 || items[1].Extra() != 2 { return 6 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier2_f18_static_interface_call_missing_bound_rejected() {
    assert_compile_ok(indoc! {r#"
        package main

        type Defaultable interface {
            fn Default() Self
        }

        type Val struct {
            N int
        }

        impl Defaultable for Val {
            fn Default() Val { return Val{N: 7} }
        }

        fn Make[T Defaultable]() T {
            return T.Default()
        }

        fn Ok() int {
            return Make[Val]().N
        }
    "#});

    let unbounded = indoc! {r#"
        package main

        fn Bad[T](x T) T {
            return T.Default()
        }
    "#};
    assert_sema_err(unbounded);

    let wrong_bound = indoc! {r#"
        package main

        type Other interface {
            fn Ping(*self) int
        }

        fn Bad2[T Other](x *T) T {
            return T.Default()
        }
    "#};
    assert_sema_err(wrong_bound);
}

// ============================================================================
// F19: Multiple trait bounds `[T Eq + Clone]` (5 tests)
// ============================================================================

#[test]
fn tier2_f19_unsatisfied_second_bound_on_generic_fn_rejected() {
    let src = indoc! {r#"
        package main

        type A interface {
            fn FA(*self) int
        }

        type B interface {
            fn FB(*self) int
        }

        type OnlyA struct {
            V int
        }

        impl A for OnlyA {
            fn FA(*self) int { return self.V }
        }

        fn NeedBoth[T A + B](x *T) int {
            return x.FA() + x.FB()
        }

        fn Bad() int {
            a := OnlyA{V: 7}
            return NeedBoth(&a)
        }
    "#};
    let summary = assert_sema_err(src);
    assert!(
        summary.has_code("E0256") && summary.contains("B") && summary.contains("OnlyA"),
        "expected E0256 naming B and OnlyA, got {:?}:\n{}",
        summary.codes,
        summary.plain
    );
}

#[test]
fn tier2_f19_unsatisfied_multi_bound_on_generic_struct_and_enum_rejected() {
    let preamble = indoc! {r#"
        package main

        type A interface {
            fn FA(*self) int
        }

        type B interface {
            fn FB(*self) int
        }

        type OnlyA struct {
            V int
        }

        impl A for OnlyA {
            fn FA(*self) int { return self.V }
        }

        type Holder[T A + B] struct {
            Item T
        }

        type Slot[T A + B] enum {
            Full(T)
            Empty
        }
    "#};

    let struct_lit = format!(
        "{preamble}\nfn Bad() int {{\n    h := Holder[OnlyA]{{Item: OnlyA{{V: 1}}}}\n    return h.Item.V\n}}\n"
    );
    let s1 = assert_sema_err(&struct_lit);
    assert!(
        s1.has_code("E0256"),
        "expected E0256 on Holder[OnlyA] struct literal, got {:?}:\n{}",
        s1.codes,
        s1.plain
    );

    let enum_ctor = format!(
        "{preamble}\nfn Bad() int {{\n    s := Slot[OnlyA].Empty\n    match s {{\n        Slot.Full(_) => {{ return 1 }}\n        Slot.Empty => {{ return 0 }}\n    }}\n}}\n"
    );
    let s2 = assert_sema_err(&enum_ctor);
    assert!(
        s2.has_code("E0256"),
        "expected E0256 on Slot[OnlyA].Empty enum constructor, got {:?}:\n{}",
        s2.codes,
        s2.plain
    );

    let param_ty = format!("{preamble}\nfn Take(h Holder[OnlyA]) int {{ return h.Item.V }}\n");
    let s3 = assert_sema_err(&param_ty);
    assert!(
        s3.has_code("E0256"),
        "expected E0256 on Holder[OnlyA] parameter annotation, got {:?}:\n{}",
        s3.codes,
        s3.plain
    );
}

#[test]
fn tier2_f19_duplicate_and_diamond_bounds_no_false_e0258() {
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
            fn L(*self) int { return self.N + 10 }
        }

        impl Right for Item {
            fn R(*self) int { return self.N + 20 }
        }

        type Wrap[T Left + Right] struct {
            Inner T
        }

        impl[T Left + Right] Wrap[T] {
            fn Total(*self) int {
                return self.Inner.BaseVal() + self.Inner.L() + self.Inner.R()
            }
        }

        fn TripleDup[T Base + Base + Base](x *T) int {
            return x.BaseVal()
        }

        fn DiamondFn[T Left + Right + Base](x *T) int {
            return x.BaseVal() + x.L() + x.R()
        }

        fn Run() int {
            it := Item{N: 5}
            w := Wrap[Item]{Inner: Item{N: 4}}
            // TripleDup: 5; DiamondFn: 5 + 15 + 25 = 45; Wrap.Total: 4 + 14 + 24 = 42
            if TripleDup(&it) != 5 { return 1 }
            if DiamondFn(&it) != 45 { return 2 }
            if w.Total() != 42 { return 3 }
            return 0
        }
    "#};
    assert_compile_ok(src);
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier2_f19_four_trait_bounds_with_default_and_assoc_boundary() {
    let src = indoc! {r#"
        package main

        type B1 interface {
            fn One(*self) int
        }

        type B2 interface {
            fn Two(*self) int
            fn TwoBonus(*self) int {
                return self.Two() * 2
            }
        }

        type B3 interface {
            fn Three(*self) int
        }

        type B4 interface {
            type Out
            fn Four(*self) Self.Out
        }

        type Alpha struct {
            V int
        }

        impl B1 for Alpha {
            fn One(*self) int { return self.V }
        }

        impl B2 for Alpha {
            fn Two(*self) int { return self.V + 1 }
        }

        impl B3 for Alpha {
            fn Three(*self) int { return self.V + 2 }
        }

        impl B4 for Alpha {
            type Out = int
            fn Four(*self) int { return self.V * 10 }
        }

        type Beta struct {
            Tag string
            N int
        }

        impl B1 for Beta {
            fn One(*self) int { return self.N }
        }

        impl B2 for Beta {
            fn Two(*self) int { return len(self.Tag) }
            fn TwoBonus(*self) int { return len(self.Tag) * 3 }
        }

        impl B3 for Beta {
            fn Three(*self) int { return self.N + len(self.Tag) }
        }

        impl B4 for Beta {
            type Out = string
            fn Four(*self) string { return self.Tag }
        }

        fn CombineScore[T B1 + B2 + B3 + B4](x *T) int {
            return x.One() + x.TwoBonus() + x.Three()
        }

        fn ExtractOut[T B1 + B2 + B3 + B4](x *T) T.Out {
            return x.Four()
        }

        fn Run() int {
            a := Alpha{V: 5}
            b := Beta{Tag: "mink", N: 10}
            // Alpha: One=5, TwoBonus=(5+1)*2=12, Three=7 -> 24; Out=50
            // Beta: One=10, TwoBonus=4*3=12, Three=14 -> 36; Out="mink"
            if CombineScore(&a) != 24 { return 1 }
            if ExtractOut(&a) != 50 { return 2 }
            if CombineScore(&b) != 36 { return 3 }
            if ExtractOut(&b) != "mink" { return 4 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier2_f19_calling_method_from_unlisted_bound_rejected() {
    let src = indoc! {r#"
        package main

        type A interface {
            fn FA(*self) int
        }

        type B interface {
            fn FB(*self) int
        }

        fn OnlyA[T A](x *T) int {
            return x.FA() + x.FB()
        }
    "#};
    let summary = assert_sema_err(src);
    assert!(
        summary.has_code("E0233") && summary.contains("FB"),
        "expected E0233 mentioning FB, got {:?}:\n{}",
        summary.codes,
        summary.plain
    );
}

// ============================================================================
// F24: DWARF debug info & `file:line` panic stack traces (5 tests)
// ============================================================================

#[test]
fn tier2_f24_recovered_panic_deep_nested_call_chain_no_abort() {
    let src = indoc! {r#"
        package main

        fn Level6(log *string) {
            defer fn() { *log += "6" }()
            panic("nested-6")
        }

        fn Level5(log *string) {
            Level6(log)
        }

        fn Level4(log *string) {
            defer fn() { *log += "4" }()
            Level5(log)
        }

        fn Level3(log *string) {
            Level4(log)
        }

        fn Level2(log *string) {
            defer fn() { *log += "2" }()
            Level3(log)
        }

        fn Level1(log *string) string {
            caught := ""
            defer fn() {
                match recover() {
                    Some(m) => { caught = m }
                    None => {}
                }
            }()
            Level2(log)
            return caught
        }

        fn NormalAdd(a int, b int) int {
            return a + b
        }

        fn Run() int {
            // Outside any panic, recover() must return None.
            match recover() {
                Some(_) => { return 1 }
                None => {}
            }

            log := ""
            msg := ""
            fn() {
                defer fn() {
                    match recover() {
                        Some(m) => { msg = m }
                        None => {}
                    }
                }()
                Level2(&log)
            }()
            if log != "642" { return 2 }
            if msg != "nested-6" { return 3 }

            // After recovery, recover() must again return None and normal calls work.
            match recover() {
                Some(_) => { return 4 }
                None => {}
            }
            log2 := ""
            Level1(&log2)
            if log2 != "642" { return 5 }
            if NormalAdd(19, 23) != 42 { return 6 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier2_f24_recovered_panic_inside_defer_and_goroutine_handshake() {
    let src = indoc! {r#"
        package main

        import "std/fmt"

        fn OverridePanic() string {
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
                        panic("defer-override")
                    }()
                    panic("initial-boom")
                }()
            }()
            return got
        }

        fn NormalReturnDeferPanic() string {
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
                        panic("defer-on-normal-return")
                    }()
                }()
            }()
            return got
        }

        fn Run() int {
            if OverridePanic() != "defer-override" { return 1 }
            if NormalReturnDeferPanic() != "defer-on-normal-return" { return 2 }

            ch := make(chan string, 4)
            for i := 0; i < 4; i += 1 {
                id := i
                go fn() {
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
                                panic(fmt.Sprintf("g-defer-%d", id))
                            }()
                            panic("g-initial")
                        }()
                    }()
                    ch <- got
                }()
            }

            seen := 0
            for i := 0; i < 4; i += 1 {
                match <-ch {
                    Some(m) => {
                        if m == "g-defer-0" {
                            seen |= 1
                        } else if m == "g-defer-1" {
                            seen |= 2
                        } else if m == "g-defer-2" {
                            seen |= 4
                        } else if m == "g-defer-3" {
                            seen |= 8
                        } else {
                            return 5
                        }
                    }
                    None => { return 3 }
                }
            }
            if seen != 15 { return 4 }
            return 0
        }
    "#};
    let before = sched_stats();
    assert_eq!(run_i64(src, "Run"), 0);
    let min_completed = before.total_completed + 4;
    let after = wait_for_sched_completed(min_completed, Duration::from_secs(2));
    assert!(
        after.total_completed >= min_completed,
        "expected >= 4 completed goroutines, before={} after={}",
        before.total_completed,
        after.total_completed
    );
}

#[test]
fn tier2_f24_minimal_empty_function_aot_dwarf_valid() {
    let src = indoc! {r#"
        package main

        fn Empty() {}

        fn main() {
            Empty()
        }
    "#};
    let obj = compile_aot_object_named("empty_fn.mink", src);
    let info = inspect_object(&obj);

    assert!(info.text_size > 0, "expected non-empty .text section");
    assert!(info.has_dwarf_info, "expected .debug_info");
    assert!(info.has_dwarf_abbrev, "expected .debug_abbrev");
    assert!(info.has_dwarf_line, "expected .debug_line");
    assert!(
        info.dwarf_unit_count >= 1,
        "expected >= 1 DWARF compile unit, got {}",
        info.dwarf_unit_count
    );
    for expected_fn in ["Empty", "main"] {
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
fn tier2_f24_multi_package_aot_dwarf_line_table_and_subprograms() {
    let files = [
        (
            "alpha/alpha.mink",
            indoc! {r#"
                package alpha

                fn AlphaCalc(x int) int {
                    y := x * 2
                    return y + 1
                }
            "#},
        ),
        (
            "beta/beta.mink",
            indoc! {r#"
                package beta

                fn BetaCalc(x int) int {
                    y := x + 10
                    return y * 3
                }
            "#},
        ),
        (
            "main.mink",
            indoc! {r#"
                package main

                import (
                    "alpha"
                    "beta"
                )

                fn main() int {
                    a := alpha.AlphaCalc(5)
                    b := beta.BetaCalc(a)
                    return b - 63
                }
            "#},
        ),
    ];
    let obj = compile_aot_object_packages(&files);
    let info = inspect_object(&obj);

    assert!(info.has_dwarf_info, "expected .debug_info");
    assert!(info.has_dwarf_line, "expected .debug_line");
    assert!(info.dwarf_unit_count >= 1, "expected >= 1 DWARF CU");

    for expected_fn in ["AlphaCalc", "BetaCalc", "main"] {
        assert!(
            info.dwarf_subprograms
                .iter()
                .any(|name| { name == expected_fn || name.contains(expected_fn) }),
            "missing DW_TAG_subprogram for `{expected_fn}`; found {:?}",
            info.dwarf_subprograms
        );
    }

    let mut mapped_files: BTreeSet<&str> = BTreeSet::new();
    for (file, line) in &info.dwarf_line_entries {
        if *line >= 1
            && let Some(name) = file.as_deref()
        {
            for expected_file in ["alpha.mink", "beta.mink", "main.mink"] {
                if name.contains(expected_file) {
                    mapped_files.insert(expected_file);
                }
            }
        }
    }
    assert!(
        mapped_files.len() >= 2,
        "expected valid DWARF line mappings across >= 2 package source files, got {:?} (all entries: {:?})",
        mapped_files,
        info.dwarf_line_entries
    );
}

#[test]
fn tier2_f24_aot_compile_error_returns_clean_diagnostics_no_ice() {
    let cases = [
        indoc! {r#"
            package main

            fn main() int {
                var x int = "wrong"
                return x
            }
        "#},
        "package main\nfn main( {\n",
        indoc! {r#"
            package main

            fn main() int {
                return doesNotExist + 1
            }
        "#},
    ];
    for src in cases {
        let mut out = assert_no_ice(src);
        assert!(
            out.has_errors(),
            "expected compile errors for invalid input"
        );
        assert!(
            out.mir.is_none(),
            "expected no MIR emitted on compile error"
        );
        assert!(
            out.compile_to_object().is_none(),
            "expected no AOT object emitted on compile error"
        );
        let summary = DiagSummary::from_output(&out);
        assert!(
            !summary.plain.trim().is_empty(),
            "expected non-empty rendered miette diagnostics"
        );
        assert!(
            summary.has_code_prefix("E01")
                || summary.has_code_prefix("E02")
                || summary.has_code_prefix("E04"),
            "expected E01xx/E02xx diagnostic, got {:?}:\n{}",
            summary.codes,
            summary.plain
        );
    }
}

// ============================================================================
// F36: Multi-arch / cross-platform runtime (5 tests)
// ============================================================================

#[test]
fn tier2_f36_deep_nested_goroutine_switches_with_register_spills() {
    let src = indoc! {r#"
        package main

        fn RingNode(id int, rx chan int, tx chan int, done chan int) {
            i0 := id + 1
            i1 := id + 2
            i2 := id + 3
            i3 := id + 4
            i4 := id + 5
            i5 := id + 6
            i6 := id + 7
            i7 := id + 8
            i8 := id + 9
            i9 := id + 10
            i10 := id + 11
            i11 := id + 12
            i12 := id + 13
            i13 := id + 14
            i14 := id + 15
            i15 := id + 16

            var f0 f64 = f64(id) + 0.125
            var f1 f64 = f64(id) + 0.250
            var f2 f64 = f64(id) + 0.375
            var f3 f64 = f64(id) + 0.500
            var f4 f64 = f64(id) + 0.625
            var f5 f64 = f64(id) + 0.750
            var f6 f64 = f64(id) + 0.875
            var f7 f64 = f64(id) + 1.000
            var f8 f64 = f64(id) + 1.125
            var f9 f64 = f64(id) + 1.250
            var f10 f64 = f64(id) + 1.375
            var f11 f64 = f64(id) + 1.500

            for round := 0; round < 30; round += 1 {
                match <-rx {
                    Some(v) => { tx <- v + 1 }
                    None => { done <- -1; return }
                }
            }

            iSum := i0 + i1 + i2 + i3 + i4 + i5 + i6 + i7 + i8 + i9 + i10 + i11 + i12 + i13 + i14 + i15
            fSum := int((f0 + f1 + f2 + f3 + f4 + f5 + f6 + f7 + f8 + f9 + f10 + f11) * 8.0)
            // Expected iSum = 16*id + 136; fSum = (12*id + 9.75)*8 = 96*id + 78
            if iSum != 16 * id + 136 || fSum != 96 * id + 78 {
                done <- -2
                return
            }
            done <- 1
        }

        fn Run() int {
            c0 := make(chan int, 1)
            c1 := make(chan int)
            c2 := make(chan int)
            done := make(chan int, 3)

            go RingNode(0, c0, c1, done)
            go RingNode(1, c1, c2, done)
            go RingNode(2, c2, c0, done)

            c0 <- 0

            ok := 0
            for i := 0; i < 3; i += 1 {
                match <-done {
                    Some(v) => {
                        if v != 1 { return 1 }
                        ok += 1
                    }
                    None => { return 2 }
                }
            }
            match <-c0 {
                Some(finalVal) => {
                    if finalVal != 90 { return 3 }
                }
                None => { return 4 }
            }
            if ok != 3 { return 5 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier2_f36_simultaneous_defer_recover_on_main_and_spawned_goroutines() {
    let src = indoc! {r#"
        package main

        import "std/fmt"

        fn PanicCycle(tag string) bool {
            got := ""
            fn() {
                defer fn() {
                    match recover() {
                        Some(m) => { got = m }
                        None => {}
                    }
                }()
                panic(tag)
            }()
            return got == tag
        }

        fn Run() int {
            ready := make(chan int, 12)
            done := make(chan int, 12)
            for i := 0; i < 12; i += 1 {
                id := i
                go fn() {
                    ready <- 1
                    ok := 1
                    for step := 0; step < 5; step += 1 {
                        if !PanicCycle(fmt.Sprintf("g-%d-%d", id, step)) {
                            ok = 0
                        }
                    }
                    done <- ok
                }()
            }

            // Interleave main-thread panic/recover cycles concurrently with spawned goroutines.
            for i := 0; i < 12; i += 1 {
                <-ready
                if !PanicCycle(fmt.Sprintf("main-%d", i)) { return 1 }
            }

            passed := 0
            for i := 0; i < 12; i += 1 {
                match <-done {
                    Some(v) => { passed += v }
                    None => { return 2 }
                }
            }
            if passed != 12 { return 3 }
            return 0
        }
    "#};
    let before = sched_stats();
    assert_eq!(run_i64(src, "Run"), 0);
    let min_completed = before.total_completed + 12;
    let after = wait_for_sched_completed(min_completed, Duration::from_secs(2));
    assert!(
        after.total_completed >= min_completed,
        "expected >= 12 completed goroutines, before={} after={}",
        before.total_completed,
        after.total_completed
    );
}

#[test]
fn tier2_f36_immediate_exit_goroutine_burst_and_sched_stats() {
    let src = indoc! {r#"
        package main

        fn Run() int {
            done := make(chan int, 48)
            for i := 0; i < 16; i += 1 {
                go fn() {}()
            }
            for i := 0; i < 48; i += 1 {
                go fn() {
                    done <- 1
                }()
            }
            total := 0
            for i := 0; i < 48; i += 1 {
                match <-done {
                    Some(v) => { total += v }
                    None => { return -1 }
                }
            }
            return total
        }
    "#};
    let before = sched_stats();
    let res = run_i64(src, "Run");
    let min_completed = before.total_completed + 64;
    let after = wait_for_sched_completed(min_completed, Duration::from_secs(2));

    assert_eq!(res, 48);
    assert!(
        after.total_spawned >= before.total_spawned + 64,
        "expected >= 64 spawned goroutines, before={} after={}",
        before.total_spawned,
        after.total_spawned
    );
    assert!(
        after.total_completed >= min_completed,
        "expected >= 64 completed goroutines, before={} after={}",
        before.total_completed,
        after.total_completed
    );
    assert!(after.worker_threads <= after.max_workers);
}

#[test]
fn tier2_f36_multi_package_aot_arch_format_and_elf_only_eh_frame() {
    let files = [
        (
            "worker/worker.mink",
            indoc! {r#"
                package worker

                fn SafeWork(v int) int {
                    ch := make(chan int, 1)
                    go fn() {
                        defer fn() {
                            recover()
                        }()
                        ch <- v * 2
                    }()
                    match <-ch {
                        Some(n) => { return n }
                        None => { return 0 }
                    }
                }
            "#},
        ),
        (
            "main.mink",
            indoc! {r#"
                package main

                import "worker"

                fn main() int {
                    return worker.SafeWork(21) - 42
                }
            "#},
        ),
    ];
    let obj = compile_aot_object_packages(&files);
    let info = inspect_object(&obj);

    assert!(info.is_64);
    assert_eq!(info.kind, ObjectKind::Relocatable);
    assert_eq!(info.format, expected_host_format());
    assert_eq!(info.architecture, expected_host_arch());
    assert!(info.text_size > 0);
    assert!(info.has_defined_symbol("main"));
    assert!(
        info.defined_symbols.iter().any(|s| s.contains("SafeWork")),
        "missing worker.SafeWork symbol: {:?}",
        info.defined_symbols
    );

    if info.format == BinaryFormat::Elf {
        assert!(info.has_eh_frame, "expected .eh_frame on ELF target");
        assert!(
            info.eh_frame_cie_count >= 1,
            "expected >= 1 CIE in ELF .eh_frame, got {}",
            info.eh_frame_cie_count
        );
        assert!(
            info.eh_frame_fde_count >= 2,
            "expected >= 2 FDEs in ELF .eh_frame, got {}",
            info.eh_frame_fde_count
        );
    } else if matches!(info.format, BinaryFormat::MachO | BinaryFormat::Coff) {
        assert!(
            !info.has_eh_frame,
            "expected .eh_frame to be absent on Mach-O/COFF targets"
        );
    }
}

#[test]
fn tier2_f36_calling_convention_many_args_stack_spill_boundary() {
    let src = indoc! {r#"
        package main

        fn ManyArgs(
            depth int,
            a0 int, a1 int, a2 int, a3 int, a4 int, a5 int,
            a6 int, a7 int, a8 int, a9 int, a10 int,
            f0 f64, f1 f64, f2 f64, f3 f64, f4 f64,
            f5 f64, f6 f64, f7 f64, f8 f64, f9 f64) int {
            intWeighted := a0 * 1 + a1 * 2 + a2 * 3 + a3 * 4 + a4 * 5 + a5 * 6 +
                a6 * 7 + a7 * 8 + a8 * 9 + a9 * 10 + a10 * 11
            fltSum := f0 * 1.0 + f1 * 2.0 + f2 * 3.0 + f3 * 4.0 + f4 * 5.0 +
                f5 * 6.0 + f6 * 7.0 + f7 * 8.0 + f8 * 9.0 + f9 * 10.0
            fltWeighted := int(fltSum * 2.0)
            cur := intWeighted + fltWeighted
            if depth <= 0 {
                return cur
            }
            return cur + ManyArgs(
                depth - 1,
                a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10,
                f0, f1, f2, f3, f4, f5, f6, f7, f8, f9)
        }

        fn Run() int {
            // a0..a10 = 1..11 => sum k^2 (1..11) = 11*12*23/6 = 506
            // f0..f9 = 0.5, 1.0, ..., 5.0 => (sum 0.5*k^2 for 1..10) * 2 = sum k^2 (1..10) = 385
            // single call = 891
            direct := ManyArgs(
                0,
                1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11,
                0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0)
            if direct != 891 { return 1 }

            // depth 3 => 4 calls = 3564
            rec := ManyArgs(
                3,
                1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11,
                0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0)
            if rec != 3564 { return 2 }

            ch := make(chan int, 1)
            go fn() {
                ch <- ManyArgs(
                    2,
                    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11,
                    0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0)
            }()
            match <-ch {
                Some(v) => {
                    if v != 2673 { return 3 }
                }
                None => { return 4 }
            }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

// ============================================================================
// F37: Guarded stacks, netpoller & syscall handoff (5 tests)
// ============================================================================

/// Targets M3 F37 runtime hardening (demand-paged guarded goroutine stacks > 128 KiB).
///
/// Compiles cleanly pre-M3, but should only be executed live once M3 lands because
/// pre-M3 goroutine stacks are fixed at 128 KiB without demand-paged growth.
#[test]
fn tier2_f37_deep_recursion_demand_paged_stack_growth() {
    let src = indoc! {r#"
        package main

        type Pad4 struct {
            A int
            B int
            C int
            D int
        }

        fn DeepAccum(n int) int {
            pad := Pad4{A: n, B: n + 1, C: n + 2, D: n + 3}
            if n <= 0 {
                return pad.A
            }
            return pad.A + DeepAccum(n - 1)
        }

        fn Run() int {
            ch := make(chan int, 2)
            for i := 0; i < 2; i += 1 {
                go fn() {
                    ch <- DeepAccum(2500)
                }()
            }
            total := 0
            for i := 0; i < 2; i += 1 {
                match <-ch {
                    Some(v) => { total += v }
                    None => { return -1 }
                }
            }
            return total
        }
    "#};
    let before = sched_stats();
    let total = run_i64(src, "Run");
    let min_completed = before.total_completed + 2;
    let after = wait_for_sched_completed(min_completed, Duration::from_secs(2));

    // 2 * (2500 * 2501 / 2) = 6_252_500
    assert_eq!(total, 6_252_500);
    assert!(
        after.total_completed >= min_completed,
        "expected >= 2 completed goroutines, before={} after={}",
        before.total_completed,
        after.total_completed
    );
}

#[test]
fn tier2_f37_goroutine_panic_recovery_and_sched_completion() {
    let src = indoc! {r#"
        package main

        fn BoomHelper(id int) {
            if id % 2 == 0 {
                panic("even-boom")
            }
        }

        fn Run() int {
            done := make(chan int, 16)
            for i := 0; i < 16; i += 1 {
                id := i
                if id % 2 == 0 {
                    go fn() {
                        recovered := 0
                        fn() {
                            defer fn() {
                                match recover() {
                                    Some(m) => {
                                        if m == "even-boom" { recovered = 1 }
                                    }
                                    None => {}
                                }
                            }()
                            BoomHelper(id)
                        }()
                        done <- recovered
                    }()
                } else {
                    gate := make(chan int)
                    go fn() {
                        match <-gate {
                            Some(v) => { done <- v }
                            None => { done <- 0 }
                        }
                    }()
                    gate <- 1
                }
            }

            ok := 0
            for i := 0; i < 16; i += 1 {
                match <-done {
                    Some(v) => { ok += v }
                    None => { return 1 }
                }
            }
            if ok != 16 { return 2 }
            return 0
        }
    "#};
    let before = sched_stats();
    assert_eq!(run_i64(src, "Run"), 0);
    let min_completed = before.total_completed + 16;
    let after = wait_for_sched_completed(min_completed, Duration::from_secs(2));
    assert!(
        after.total_completed >= min_completed,
        "expected >= 16 completed goroutines, before={} after={}",
        before.total_completed,
        after.total_completed
    );
}

/// Targets M3 F37 runtime hardening (concurrent GC-safe `MinkMap` growth & tracing).
///
/// Compiles cleanly pre-M3, but should only be executed live once M3 lands because
/// pre-M3 `MinkMap::grow()` is not synchronized against concurrent GC map tracing.
#[test]
fn tier2_f37_concurrent_map_reads_writes_under_gc_pressure() {
    let src = indoc! {r#"
        package main

        import (
            "std/fmt"
            "std/sync"
        )

        type Node struct {
            Val int
        }

        fn MakeNode(v int) *Node {
            n := Node{Val: v}
            return &n
        }

        fn Run() int {
            shared := map[string]*Node{}
            mu := sync.NewMutex()
            done := make(chan int, 8)
            gcDone := make(chan int, 1)

            go fn() {
                for r := 0; r < 10; r += 1 {
                    for k := 0; k < 64; k += 1 {
                        MakeNode(k)
                    }
                    gc()
                }
                gcDone <- 1
            }()

            for w := 0; w < 8; w += 1 {
                id := w
                go fn() {
                    local := map[string]*Node{}
                    for k := 0; k < 64; k += 1 {
                        key := fmt.Sprintf("k-%d-%d", id, k)
                        local[key] = MakeNode(id * 100 + k)
                        mu.Lock()
                        shared[key] = MakeNode(id * 1000 + k)
                        mu.Unlock()
                    }
                    // Overwrite even keys and delete multiples of 4 to stress growth/tombstones.
                    for k := 0; k < 64; k += 1 {
                        key := fmt.Sprintf("k-%d-%d", id, k)
                        if k % 4 == 0 {
                            delete(local, key)
                            mu.Lock()
                            delete(shared, key)
                            mu.Unlock()
                        } else if k % 2 == 0 {
                            local[key] = MakeNode(id * 100 + k + 500)
                            mu.Lock()
                            shared[key] = MakeNode(id * 1000 + k + 5000)
                            mu.Unlock()
                        }
                    }

                    ok := 1
                    for k := 0; k < 64; k += 1 {
                        key := fmt.Sprintf("k-%d-%d", id, k)
                        if k % 4 == 0 {
                            match local[key] {
                                Some(_) => { ok = 0 }
                                None => {}
                            }
                        } else if k % 2 == 0 {
                            match local[key] {
                                Some(n) => {
                                    if n.Val != id * 100 + k + 500 { ok = 0 }
                                }
                                None => { ok = 0 }
                            }
                        } else {
                            match local[key] {
                                Some(n) => {
                                    if n.Val != id * 100 + k { ok = 0 }
                                }
                                None => { ok = 0 }
                            }
                        }
                    }
                    done <- ok
                }()
            }

            passed := 0
            for i := 0; i < 8; i += 1 {
                match <-done {
                    Some(v) => { passed += v }
                    None => { return 1 }
                }
            }
            <-gcDone
            if passed != 8 { return 2 }

            // Verify shared map survived concurrent mutations and GC.
            for id := 0; id < 8; id += 1 {
                for k := 0; k < 64; k += 1 {
                    key := fmt.Sprintf("k-%d-%d", id, k)
                    if k % 4 == 0 {
                        match shared[key] {
                            Some(_) => { return 3 }
                            None => {}
                        }
                    } else if k % 2 == 0 {
                        match shared[key] {
                            Some(n) => {
                                if n.Val != id * 1000 + k + 5000 { return 4 }
                            }
                            None => { return 5 }
                        }
                    } else {
                        match shared[key] {
                            Some(n) => {
                                if n.Val != id * 1000 + k { return 6 }
                            }
                            None => { return 7 }
                        }
                    }
                }
            }
            return 0
        }
    "#};

    with_gc_tuning(10, 1024, || {
        let before = gc_stats();
        let res = run_i64(src, "Run");
        let after = gc_stats();
        assert_eq!(res, 0);
        assert!(
            after.collections > before.collections,
            "expected GC collections to increase during concurrent map stress, before={} after={}",
            before.collections,
            after.collections
        );
    });
}

#[test]
fn tier2_f37_timer_zero_negative_and_short_duration_firing() {
    let src = indoc! {r#"
        package main

        import "std/time"

        fn CheckAfter(ms int) bool {
            ch := time.After(ms)
            match <-ch {
                Some(ts) => { return ts > 0 }
                None => { return false }
            }
        }

        fn Run() int {
            if !CheckAfter(0) { return 1 }
            if !CheckAfter(-10) { return 2 }
            if !CheckAfter(1) { return 3 }
            if !CheckAfter(15) { return 4 }
            time.Sleep(0)
            time.Sleep(5)
            return 0
        }
    "#};
    let before = timer_stats();
    assert_eq!(run_i64(src, "Run"), 0);
    let min_fired = before.total_fired + 6;
    let after = wait_for_timers_fired(min_fired, Duration::from_secs(2));
    assert!(
        after.total_fired >= min_fired,
        "expected >= 6 fired timers, before={} after={}",
        before.total_fired,
        after.total_fired
    );
    assert!(
        after.wheel_threads <= 1,
        "expected <= 1 timer wheel thread, got {}",
        after.wheel_threads
    );
}

#[test]
fn tier2_f37_nested_select_with_default_and_closed_channel_readiness() {
    let src = indoc! {r#"
        package main

        fn Run() int {
            // (a) 0-case default-only select fast path.
            step := 0
            select {
                default => { step = 1 }
            }
            if step != 1 { return 1 }

            // (b) Outer select on unready unbuffered chan takes default, entering inner select
            //     on closed empty chan which MUST immediately yield None (never default).
            unready := make(chan int)
            closedEmpty := make(chan int)
            close(closedEmpty)
            innerOutcome := 0
            select {
                v := <-unready => {
                    match v {
                        Some(_) => { return 2 }
                        None => { return 3 }
                    }
                }
                default => {
                    select {
                        v := <-closedEmpty => {
                            match v {
                                Some(_) => { innerOutcome = -1 }
                                None => { innerOutcome = 10 }
                            }
                        }
                        default => { innerOutcome = -2 }
                    }
                }
            }
            if innerOutcome != 10 { return 4 }

            // (c) Draining a closed buffered chan [11, 22] yields Some(11), Some(22), then None.
            buf := make(chan int, 2)
            buf <- 11
            buf <- 22
            close(buf)

            seen := []int{}
            closedSeen := 0
            for i := 0; i < 3; i += 1 {
                select {
                    v := <-buf => {
                        match v {
                            Some(n) => { seen = append(seen, n) }
                            None => { closedSeen += 1 }
                        }
                    }
                    default => { return 5 }
                }
            }
            if len(seen) != 2 || seen[0] != 11 || seen[1] != 22 { return 6 }
            if closedSeen != 1 { return 7 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

// ============================================================================
// F38: C FFI (`extern "C"`) (5 tests)
// ============================================================================

#[test]
fn tier2_f38_extern_c_by_value_struct_param_rejected() {
    let single_fn = indoc! {r#"
        package main

        type Pair struct {
            A int
            B int
        }

        #[link(name = "c")]
        extern "C" fn BadParam(p Pair) int

        fn Run() int {
            return BadParam(Pair{A: 1, B: 2})
        }
    "#};
    assert_ffi_sema_err(single_fn);

    let block_fn = indoc! {r#"
        package main

        type Pair struct {
            A int
            B int
        }

        #[link(name = "c")]
        extern "C" {
            fn BadBlockParam(p Pair) int
        }

        fn Run() int {
            return BadBlockParam(Pair{A: 1, B: 2})
        }
    "#};
    assert_ffi_sema_err(block_fn);
}

#[test]
fn tier2_f38_extern_c_by_value_struct_return_rejected() {
    let single_fn = indoc! {r#"
        package main

        type Pair struct {
            A int
            B int
        }

        #[link(name = "c")]
        extern "C" fn BadRet(x int) Pair

        fn Run() int {
            return BadRet(1).A
        }
    "#};
    assert_ffi_sema_err(single_fn);

    let block_fn = indoc! {r#"
        package main

        type Pair struct {
            A int
            B int
        }

        #[link(name = "c")]
        extern "C" {
            fn BadBlockRet() Pair
        }

        fn Run() int {
            return BadBlockRet().A
        }
    "#};
    assert_ffi_sema_err(block_fn);
}

#[test]
fn tier2_f38_extern_c_invalid_abi_string_rejected() {
    assert_compile_ok(indoc! {r#"
        package main

        #[link(name = "m")]
        extern "C" fn fabs(x f64) f64

        fn Ok() f64 {
            return fabs(-1.0)
        }
    "#});

    let bad_single = indoc! {r#"
        package main

        extern "Rust" fn BadAbi(x int) int
    "#};
    let s1 = assert_compile_err(bad_single);
    assert!(!s1.plain.trim().is_empty());
    assert!(
        !s1.has_code_prefix("E00")
            && (s1.has_code_prefix("E01")
                || s1.has_code_prefix("E02")
                || s1.has_code_prefix("E03")),
        "expected E01/E02/E03 for invalid ABI string, got {:?}:\n{}",
        s1.codes,
        s1.plain
    );

    let bad_block = indoc! {r#"
        package main

        extern "unknown" {
            fn BadBlockAbi(x int) int
        }
    "#};
    let s2 = assert_compile_err(bad_block);
    assert!(!s2.plain.trim().is_empty());
    assert!(
        !s2.has_code_prefix("E00")
            && (s2.has_code_prefix("E01")
                || s2.has_code_prefix("E02")
                || s2.has_code_prefix("E03")),
        "expected E01/E02/E03 for invalid block ABI string, got {:?}:\n{}",
        s2.codes,
        s2.plain
    );
}

#[test]
fn tier2_f38_extern_c_call_site_arity_and_type_mismatch_rejected() {
    let extra_arg = indoc! {r#"
        package main

        #[link(name = "m")]
        extern "C" fn sqrt(x f64) f64

        fn Bad() f64 {
            return sqrt(1.0, 2.0)
        }
    "#};
    assert_sema_err(extra_arg);

    let missing_arg = indoc! {r#"
        package main

        #[link(name = "m")]
        extern "C" fn pow(base f64, exp f64) f64

        fn Bad() f64 {
            return pow(2.0)
        }
    "#};
    assert_sema_err(missing_arg);

    let wrong_str = indoc! {r#"
        package main

        #[link(name = "m")]
        extern "C" fn sqrt(x f64) f64

        fn Bad() f64 {
            return sqrt("nope")
        }
    "#};
    assert_sema_err(wrong_str);

    let wrong_int = indoc! {r#"
        package main

        #[link(name = "m")]
        extern "C" fn sqrt(x f64) f64

        fn Bad() f64 {
            var n int = 42
            return sqrt(n)
        }
    "#};
    assert_sema_err(wrong_int);
}

#[test]
fn tier2_f38_extern_c_scalar_boundary_values_no_c_ub() {
    let src = indoc! {r#"
        package main

        #[link(name = "c")]
        extern "C" {
            #[link_name = "llabs"]
            fn CLlabs(x i64) i64
            #[link_name = "abs"]
            fn CAbs(x i32) i32
        }

        #[link(name = "m")]
        extern "C" {
            fn fabs(x f64) f64
            fn sqrt(x f64) f64
        }

        fn Run() int {
            if CLlabs(i64(0)) != i64(0) { return 1 }
            // -(i64::MIN + 1) == i64::MAX (strictly avoids C signed overflow UB on llabs(INT64_MIN))
            if CLlabs(i64(-9223372036854775807)) != i64(9223372036854775807) { return 2 }

            if CAbs(i32(0)) != i32(0) { return 3 }
            // -(i32::MIN + 1) == i32::MAX (strictly avoids C signed overflow UB on abs(INT32_MIN))
            if CAbs(i32(-2147483647)) != i32(2147483647) { return 4 }

            posZero := fabs(-0.0)
            if posZero != 0.0 || !(1.0 / posZero > 0.0) { return 5 }
            if sqrt(0.0) != 0.0 { return 6 }
            if !(fabs(-1.7976931348623157e308) > 1.0e308) { return 7 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

// ============================================================================
// F39: Optimization, `--target`, & incremental `.o` cache (5 tests — LIVE)
// ============================================================================

#[test]
fn tier2_f39_empty_and_trivial_functions_aot_compile_and_link() {
    let src = indoc! {r#"
        package main

        fn Noop() {}

        fn Zero() int {
            return 0
        }

        fn main() int {
            Noop()
            return Zero()
        }
    "#};
    let obj = compile_aot_object(src);
    let info = inspect_object(&obj);

    assert!(info.text_size > 0);
    assert!(info.has_defined_symbol("main"));
    assert!(info.has_defined_symbol("mink_fn_Noop"));
    assert!(info.has_defined_symbol("mink_fn_Zero"));

    let linked = link_aot_object_and_inspect(&obj);
    assert!(linked.is_executable_mode);
    assert!(linked.size_bytes > 0);
    assert_eq!(linked.object_info.format, expected_host_linked_format());
    assert_eq!(linked.object_info.architecture, expected_host_arch());
    assert!(matches!(
        linked.object_info.kind,
        ObjectKind::Executable | ObjectKind::Dynamic
    ));
}

#[test]
fn tier2_f39_heavy_constant_fold_and_loop_jit_and_aot_link_parity() {
    let src = indoc! {r#"
        package main

        const FoldExpr = ((100 + 25) * 4 - 50) / 5

        fn Compute() int {
            acc := FoldExpr
            if 2 + 2 == 5 {
                acc += 999999
            }
            for i := 0; i < 100; i += 1 {
                for j := 0; j < 10; j += 1 {
                    x := i + j
                    acc += (x ^ x) + (x & 0) + (x * 1)
                }
            }
            var w u8 = 250
            var wrap u8 = w + 10
            var s i32 = -64
            var shifted i32 = s >> 3
            return acc + int(wrap) + int(shifted)
        }

        fn main() int {
            return Compute() - 54086
        }
    "#};
    // FoldExpr = 90
    // loop sum: 100*(0+..+9) + 10*(0+..+99) = 100*45 + 10*4950 = 4500 + 49500 = 54000
    // wrap = 4, shifted = -8 => 90 + 54000 + 4 - 8 = 54086
    assert_eq!(run_i64(src, "Compute"), 54_086);

    let linked = assert_aot_links(src);
    assert!(linked.is_executable_mode);
    assert!(linked.size_bytes > 0);
}

#[test]
fn tier2_f39_large_multi_package_aot_object_and_symbol_table() {
    let files = [
        (
            "core/core.mink",
            indoc! {r#"
                package core

                fn helper(x int) int { return x + 1 }
                fn Seed() int { return helper(9) }
            "#},
        ),
        (
            "arith/arith.mink",
            indoc! {r#"
                package arith

                import "core"

                fn helper(x int) int { return x * 2 }
                fn Scale() int { return helper(core.Seed()) }
            "#},
        ),
        (
            "text/text.mink",
            indoc! {r#"
                package text

                import "core"

                fn helper(s string) int { return len(s) + core.Seed() }
                fn Measure() int { return helper("mink") }
            "#},
        ),
        (
            "agg/agg.mink",
            indoc! {r#"
                package agg

                import (
                    "arith"
                    "text"
                )

                fn helper(a int, b int) int { return a + b }
                fn Combine() int { return helper(arith.Scale(), text.Measure()) }
            "#},
        ),
        (
            "main.mink",
            indoc! {r#"
                package main

                import "agg"

                fn Run() int {
                    return agg.Combine()
                }

                fn main() int {
                    return Run() - 34
                }
            "#},
        ),
    ];
    // core.Seed=10, arith.Scale=20, text.Measure=14, agg.Combine=34
    assert_eq!(run_packages_i64(&files, "Run"), 34);

    let obj = compile_aot_object_packages(&files);
    let info = inspect_object(&obj);
    assert!(info.text_size > 0);
    assert!(info.has_defined_symbol("main"));
    for expected in ["Seed", "Scale", "Measure", "Combine"] {
        assert!(
            info.defined_symbols.iter().any(|s| s.contains(expected)),
            "missing expected symbol `{expected}` in {:?}",
            info.defined_symbols
        );
    }

    let linked = link_aot_object_and_inspect(&obj);
    assert!(linked.is_executable_mode);
    assert!(linked.size_bytes > 0);
}

#[test]
fn tier2_f39_dead_unused_functions_and_cross_package_calls_link_cleanly() {
    let files = [
        (
            "lib/lib.mink",
            indoc! {r#"
                package lib

                fn UnusedDeadFn(x int) int { return x * 999 }
                fn UnusedGeneric[T](x T) T { return x }
                fn privateDead(a int, b int) int { return a - b }

                fn LiveAdd(a int, b int) int {
                    return a + b
                }
            "#},
        ),
        (
            "main.mink",
            indoc! {r#"
                package main

                import "lib"

                fn DeadLocal() int { return 12345 }

                fn Run() int {
                    return lib.LiveAdd(17, 25)
                }

                fn main() int {
                    return Run() - 42
                }
            "#},
        ),
    ];
    assert_eq!(run_packages_i64(&files, "Run"), 42);

    let linked = assert_aot_packages_links(&files);
    assert!(linked.is_executable_mode);
    assert!(linked.size_bytes > 0);
}

#[test]
fn tier2_f39_invalid_source_rejected_before_codegen_zero_ice() {
    let cases = [
        "package main\ntype Broken struct {\n",
        indoc! {r#"
            package main

            fn main() int {
                var n int = true
                return n
            }
        "#},
        indoc! {r#"
            package main

            fn main() int {
                var uninit int
                return uninit
            }
        "#},
        indoc! {r#"
            package main

            fn Missing(flag bool) int {
                if flag {
                    return 1
                }
            }

            fn main() int {
                return Missing(true)
            }
        "#},
    ];
    for src in cases {
        let mut out = assert_no_ice(src);
        assert!(out.has_errors(), "expected compilation error");
        assert!(out.mir.is_none(), "expected no MIR on error");
        assert!(
            out.compile_to_object().is_none(),
            "expected no AOT object on error"
        );
        assert!(
            out.compile_jit().is_none(),
            "expected no JIT program on error"
        );
        let summary = DiagSummary::from_output(&out);
        assert!(
            !summary.plain.trim().is_empty(),
            "expected non-empty miette plain diagnostic"
        );
    }
}

// ============================================================================
// F40: Custom `#[Attr]` attribute macros (5 tests)
// ============================================================================

#[test]
fn tier2_f40_attr_macro_emitting_ast_error_diagnostic() {
    let src = indoc! {r#"
        package main

        #[attr_macro]
        macro RejectItem(item Ast) Ast {
            ast_error("custom-attr-sentinel-error")
            return item
        }

        #[RejectItem]
        fn Target() int {
            return 1
        }

        fn Run() int {
            return Target()
        }
    "#};
    let summary = assert_sema_err(src);
    assert!(
        summary.has_code("E0274") && summary.contains("custom-attr-sentinel-error"),
        "expected E0274 with sentinel message, got {:?}:\n{}",
        summary.codes,
        summary.plain
    );
}

#[test]
fn tier2_f40_unknown_attribute_macro_rejected() {
    let on_fn = indoc! {r#"
        package main

        #[NoSuchAttr]
        fn Foo() int {
            return 1
        }
    "#};
    let s1 = assert_sema_err(on_fn);
    assert!(
        s1.contains("NoSuchAttr"),
        "expected diagnostic naming NoSuchAttr:\n{}",
        s1.plain
    );

    let on_struct = indoc! {r#"
        package main

        #[NoSuchAttr]
        type Bar struct {
            X int
        }
    "#};
    let s2 = assert_sema_err(on_struct);
    assert!(
        s2.contains("NoSuchAttr"),
        "expected diagnostic naming NoSuchAttr:\n{}",
        s2.plain
    );

    let cross_pkg = [
        (
            "attrs/attrs.mink",
            indoc! {r#"
                package attrs

                #[attr_macro]
                macro RealAttr(item Ast) Ast {
                    return item
                }
            "#},
        ),
        (
            "main.mink",
            indoc! {r#"
                package main

                import "attrs"

                #[attrs.NoSuchAttr]
                fn Baz() int {
                    return 1
                }
            "#},
        ),
    ];
    let s3 = assert_packages_sema_err(&cross_pkg);
    assert!(
        s3.contains("NoSuchAttr"),
        "expected cross-package diagnostic naming NoSuchAttr:\n{}",
        s3.plain
    );
}

#[test]
fn tier2_f40_attr_macro_wrong_arity_and_invalid_target_rejected() {
    assert_compile_ok(indoc! {r#"
        package main

        #[attr_macro]
        macro Id(item Ast) Ast {
            return item
        }

        #[Id]
        fn Ok() int {
            return 1
        }
    "#});

    let bad_sig = indoc! {r#"
        package main

        #[attr_macro]
        macro BadSig(a Ast, b Ast, c Ast) Ast {
            return a
        }
    "#};
    assert_sema_err(bad_sig);

    let unexpected_args = indoc! {r#"
        package main

        #[attr_macro]
        macro Id(item Ast) Ast {
            return item
        }

        #[Id(1, 2)]
        fn Target() int {
            return 1
        }
    "#};
    assert_sema_err(unexpected_args);

    let non_attr_macro = indoc! {r#"
        package main

        macro Plain(x Ast) Ast {
            return x
        }

        #[Plain]
        fn Target() int {
            return 1
        }
    "#};
    assert_sema_err(non_attr_macro);
}

#[test]
fn tier2_f40_stacked_multiple_attr_macros_composition_boundary() {
    let src = indoc! {r#"
        package main

        #[attr_macro]
        macro GenA(item Ast) Ast {
            name := ast_name(item)
            orig := ast_splice(item)
            return ast_parse_decls(orig + "\nfn " + name + "A() int { return 10 }")
        }

        #[attr_macro]
        macro GenB(item Ast) Ast {
            name := ast_name(item)
            orig := ast_splice(item)
            return ast_parse_decls(orig + "\nfn " + name + "B() int { return 20 }")
        }

        #[attr_macro]
        macro GenC(item Ast) Ast {
            name := ast_name(item)
            orig := ast_splice(item)
            return ast_parse_decls(orig + "\nfn " + name + "C() int { return 30 }")
        }

        #[attr_macro]
        macro DoubleBody(item Ast) Ast {
            name := ast_name(item)
            return ast_parse_decls("fn " + name + "(x int) int { return x * 2 }")
        }

        #[attr_macro]
        macro AddTag(item Ast) Ast {
            name := ast_name(item)
            orig := ast_splice(item)
            return ast_parse_decls(orig + "\nfn " + name + "Tag() int { return 7 }")
        }

        #[GenA]
        #[GenB]
        #[GenC]
        fn Target(x int) int {
            return x + 1
        }

        #[AddTag]
        #[DoubleBody]
        fn Work(x int) int {
            return 999
        }

        fn Run() int {
            if Target(4) != 5 { return 1 }
            if TargetA() != 10 || TargetB() != 20 || TargetC() != 30 { return 2 }
            if Work(21) != 42 { return 3 }
            if WorkTag() != 7 { return 4 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier2_f40_attr_macro_on_empty_struct_and_zero_param_fn_boundary() {
    let src = indoc! {r#"
        package main

        #[attr_macro]
        macro CountFields(item Ast) Ast {
            if ast_kind(item) != "struct" {
                ast_error("CountFields expects a struct")
                return ast_parse_decls("")
            }
            name := ast_name(item)
            n := ast_field_count(item)
            orig := ast_splice(item)
            extra := "\nimpl " + name + " { fn Count(*self) int { return " + int_to_string(n) + " } }"
            return ast_parse_decls(orig + extra)
        }

        #[attr_macro]
        macro WrapVoid(item Ast) Ast {
            if ast_kind(item) != "fn" {
                ast_error("WrapVoid expects a fn")
                return ast_parse_decls("")
            }
            name := ast_name(item)
            orig := ast_splice(item)
            return ast_parse_decls(orig + "\nfn " + name + "Tag() int { return 1 }")
        }

        #[CountFields]
        type Empty struct {}

        #[WrapVoid]
        fn Ping() {}

        fn Run() int {
            e := Empty{}
            Ping()
            if e.Count() != 0 { return 1 }
            if PingTag() != 1 { return 2 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

// ============================================================================
// F41: Quasi-quoting syntax (5 tests)
// ============================================================================

#[test]
fn tier2_f41_quote_expr_hygiene_no_capture_or_shadow_boundary() {
    let src = indoc! {r#"
        package main

        macro IsolatedAdd(val Ast) Ast {
            return quote_expr {
                fn() int {
                    tmp := 7
                    tmp += 1
                    return tmp + $val
                }()
            }
        }

        macro BumpShadow(dst Ast) Ast {
            return quote_stmt {
                acc := 50
                $dst = $dst + acc
            }
        }

        fn Run() int {
            tmp := 100
            acc := 5
            r1 := IsolatedAdd!(tmp)
            r2 := IsolatedAdd!(tmp + 2)
            out := 10
            BumpShadow!(out)
            if r1 != 108 { return 1 }
            if r2 != 110 { return 2 }
            if tmp != 100 { return 3 }
            if acc != 5 { return 4 }
            if out != 60 { return 5 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier2_f41_quote_unquote_undefined_var_and_bad_type_rejected() {
    let undefined_var = indoc! {r#"
        package main

        macro BadRef(x Ast) Ast {
            return quote_expr { $doesNotExist + $x }
        }

        fn Run() int {
            return BadRef!(1)
        }
    "#};
    let s1 = assert_sema_err(undefined_var);
    assert!(
        s1.contains("doesNotExist"),
        "expected diagnostic naming doesNotExist:\n{}",
        s1.plain
    );

    let bad_unquote_type = indoc! {r#"
        package main

        macro BadType(x Ast) Ast {
            xs := []int{1, 2}
            return quote_expr { $(xs) + $x }
        }

        fn Run() int {
            return BadType!(1)
        }
    "#};
    assert_sema_err(bad_unquote_type);
}

#[test]
fn tier2_f41_quote_decls_empty_and_multiple_declarations_boundary() {
    let src = indoc! {r#"
        package main

        macro EmitEmpty() Ast {
            return quote_decls {}
        }

        macro EmitBundle(base Ast) Ast {
            return quote_decls {
                type Generated struct {
                    Val int
                }

                fn MakeGenerated() Generated {
                    return Generated{Val: $base}
                }

                fn DoubleGenerated(g Generated) int {
                    return g.Val * 2
                }
            }
        }

        EmitEmpty!()
        EmitBundle!(21)

        fn Run() int {
            g := MakeGenerated()
            if g.Val != 21 { return 1 }
            if DoubleGenerated(g) != 42 { return 2 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier2_f41_nested_expr_unquote_arithmetic_and_string_splice_boundary() {
    let src = indoc! {r#"
        package main

        macro Inner(x Ast) Ast {
            return quote_expr { ($x) * 2 }
        }

        macro Outer(x Ast) Ast {
            a := 2
            b := 3
            return quote_expr { Inner!($(x)) + $((a + b) * 3) }
        }

        macro MakeTag() Ast {
            return quote_expr { $("\"mink_" + "quote\"") }
        }

        fn Run() int {
            // Outer!(10) = Inner!(10) + 15 = 20 + 15 = 35
            if Outer!(10) != 35 { return 1 }
            tag := MakeTag!()
            if tag != "mink_quote" || len(tag) != 10 { return 2 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier2_f41_malformed_token_stream_inside_quote_clean_error() {
    assert_compile_ok(indoc! {r#"
        package main

        macro GoodExpr() Ast {
            return quote_expr { 1 + 2 }
        }

        fn Ok() int {
            return GoodExpr!()
        }
    "#});

    let broken_expr = indoc! {r#"
        package main

        macro BrokenExpr() Ast {
            return quote_expr { 1 + * 2 }
        }

        fn Run() int {
            return BrokenExpr!()
        }
    "#};
    assert_parser_or_sema_err(broken_expr);

    let broken_stmt = indoc! {r#"
        package main

        macro BrokenStmt() Ast {
            return quote_stmt { if === { } }
        }

        fn Run() int {
            BrokenStmt!()
            return 0
        }
    "#};
    assert_parser_or_sema_err(broken_stmt);
}

// ============================================================================
// F42: Macro-expanded `#[derive(Debug, Serialize, Deserialize)]` in `std` (5 tests)
// ============================================================================

#[test]
fn tier2_f42_unknown_derive_macro_rejected() {
    let src = indoc! {r#"
        package main

        #[derive(NonExistentTrait)]
        type Foo struct {
            X int
        }
    "#};
    let summary = assert_sema_err(src);
    assert!(
        summary.has_code_prefix("E027") && summary.contains("NonExistentTrait"),
        "expected E027x naming NonExistentTrait, got {:?}:\n{}",
        summary.codes,
        summary.plain
    );
}

#[test]
fn tier2_f42_derive_debug_empty_unit_struct_and_unit_only_enum_boundary() {
    let src = indoc! {r#"
        package main

        import (
            "std/fmt"
            "std/strings"
        )

        #[derive(Debug)]
        type Unit struct {}

        #[derive(Debug)]
        type Color enum {
            Red
            Green
            Blue
        }

        fn Run() int {
            u := Unit{}
            if !strings.Contains(u.Debug(), "Unit") { return 1 }

            r := Color.Red
            g := Color.Green
            b := Color.Blue
            dr := r.Debug()
            dg := g.Debug()
            db := b.Debug()
            if !strings.Contains(dr, "Red") { return 2 }
            if !strings.Contains(dg, "Green") { return 3 }
            if !strings.Contains(db, "Blue") { return 4 }
            if dr == dg || dg == db || dr == db { return 5 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier2_f42_derive_debug_nested_struct_and_payload_enum_boundary() {
    let src = indoc! {r#"
        package main

        import (
            "std/fmt"
            "std/strings"
        )

        #[derive(Debug)]
        type Leaf struct {
            Code int
            Tag string
        }

        #[derive(Debug)]
        type Mid struct {
            Leaf Leaf
            Flag bool
        }

        #[derive(Debug)]
        type Outer struct {
            Title string
            Left Mid
            Right Leaf
        }

        #[derive(Debug)]
        type Event enum {
            Empty
            Single(Leaf)
            Pair(int, string)
        }

        fn Run() int {
            o := Outer{
                Title: "root",
                Left: Mid{Leaf: Leaf{Code: 42, Tag: "left-tag"}, Flag: true},
                Right: Leaf{Code: 99, Tag: "right-tag"},
            }
            out := o.Debug()
            if !strings.Contains(out, "Outer") || !strings.Contains(out, "root") { return 1 }
            if !strings.Contains(out, "Mid") || !strings.Contains(out, "true") { return 2 }
            if !strings.Contains(out, "Leaf") || !strings.Contains(out, "42") || !strings.Contains(out, "left-tag") {
                return 3
            }
            if !strings.Contains(out, "99") || !strings.Contains(out, "right-tag") { return 4 }

            e0 := Event.Empty
            e1 := Event.Single(Leaf{Code: 7, Tag: "ev"})
            e2 := Event.Pair(123, "payload")
            if !strings.Contains(e0.Debug(), "Empty") { return 5 }
            d1 := e1.Debug()
            if !strings.Contains(d1, "Single") || !strings.Contains(d1, "7") || !strings.Contains(d1, "ev") {
                return 6
            }
            d2 := e2.Debug()
            if !strings.Contains(d2, "Pair") || !strings.Contains(d2, "123") || !strings.Contains(d2, "payload") {
                return 7
            }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier2_f42_derive_serialize_unsupported_field_type_rejected() {
    let opaque_field = indoc! {r#"
        package main

        import "std/encoding/json"

        type Opaque struct {
            Raw int
        }

        #[derive(Serialize)]
        type BadRecord struct {
            Id int
            Hidden Opaque
        }
    "#};
    let s1 = assert_sema_err(opaque_field);
    assert!(
        !s1.has_code("E0260") && !s1.has_code("E0270"),
        "expected unsupported-field error (not missing std/encoding/json E0260 or unknown macro E0270), got {:?}:\n{}",
        s1.codes,
        s1.plain
    );

    let chan_field = indoc! {r#"
        package main

        import "std/encoding/json"

        #[derive(Serialize)]
        type BadChan struct {
            Ch chan int
        }
    "#};
    let s2 = assert_sema_err(chan_field);
    assert!(
        !s2.has_code("E0260") && !s2.has_code("E0270"),
        "expected unsupported-field error (not missing std/encoding/json E0260 or unknown macro E0270), got {:?}:\n{}",
        s2.codes,
        s2.plain
    );
}

#[test]
fn tier2_f42_derive_debug_on_invalid_item_fn_and_interface_rejected() {
    let on_fn = indoc! {r#"
        package main

        import "std/fmt"

        #[derive(Debug)]
        fn NotAType() int {
            return 1
        }
    "#};
    let s1 = assert_sema_err(on_fn);
    assert!(
        s1.has_code("E0275"),
        "expected E0275 deriving on fn, got {:?}:\n{}",
        s1.codes,
        s1.plain
    );

    let on_iface = indoc! {r#"
        package main

        import "std/fmt"

        #[derive(Debug)]
        type BadIface interface {
            fn F(*self) int
        }
    "#};
    let s2 = assert_sema_err(on_iface);
    assert!(
        s2.has_code("E0275"),
        "expected E0275 deriving on interface, got {:?}:\n{}",
        s2.codes,
        s2.plain
    );
}
