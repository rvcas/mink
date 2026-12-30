use std::os::unix::fs::PermissionsExt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use mink_test_support::{compile_aot_object, jit, snapshot_clif, snapshot_mir};

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

fn unique_temp_path(label: &str) -> std::path::PathBuf {
    let n = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!(
        "mink_slice10_{}_{}_{}",
        std::process::id(),
        label,
        n
    ))
}

struct GcTuningGuard;

impl Drop for GcTuningGuard {
    fn drop(&mut self) {
        mink_rt::set_gc_percent(100);
        mink_rt::set_min_gc_threshold(512 * 1024);
    }
}

#[test]
fn mir_opt_const_fold_copy_prop_dce_and_inlining() {
    snapshot_mir!(
        "mir_opt_const_fold_copy_prop_dce_and_inlining",
        r#"
            package main

            fn Double(n int) int {
                return n + n
            }

            fn Square(n int) int {
                return n * n
            }

            fn ComputeConst() int {
                dead := 999 * 777
                a := Double(4)
                b := Square(3)
                if true && (10 > 3) {
                    return a + b
                }
                return dead
            }

            fn Identity(p *int) *int {
                return p
            }

            fn ReadViaIdentity(n int) int {
                x := n
                q := Identity(&x)
                return *q
            }

            fn EscapeViaIdentity(n int) *int {
                x := n
                return Identity(&x)
            }
        "#
    );
}

#[test]
fn clif_gc_root_frame_tightening_leaf_and_non_allocating() {
    snapshot_clif!(
        "clif_gc_root_frame_tightening_leaf_and_non_allocating",
        r#"
            package main

            import "std/time"

            fn LeafRead(p *int) int {
                return *p + 1
            }

            fn NonAllocatingCaller(p *int) int {
                a := LeafRead(p)
                t := time.Now()
                if t > 0 {
                    return a
                }
                return 0
            }

            fn AllocatingWithLiveRoot(prefix string, suffix string) string {
                mid := prefix + ":"
                return mid + suffix
            }
        "#
    );
}

#[test]
fn exec_tighter_escape_analysis_return_flow_and_std_intrinsics() {
    let prog = jit!(
        r#"
            package main

            import "std/os"

            fn Identity(p *int) *int {
                return p
            }

            fn ChainedIdentity(p *int) *int {
                q := Identity(p)
                return Identity(q)
            }

            fn Bump(p *int, delta int) {
                *p += delta
            }

            fn ReadThroughIdentity(n int) int {
                x := n
                Bump(&x, 5)
                q := ChainedIdentity(&x)
                return *q
            }

            fn EscapeThroughIdentity(n int) *int {
                x := n
                return Identity(&x)
            }

            fn VerifyEscapeSurvivesGc(n int) int {
                p := EscapeThroughIdentity(n)
                gc()
                gc()
                return *p
            }

            fn CheckOsReadFileMissing() int {
                match os.ReadFile("/nonexistent/mink_slice10_missing_file") {
                    Ok(_) => { return -1 }
                    Err(_) => { return 1 }
                }
            }
        "#
    );

    let before = mink_rt::thread_alloc_stats();
    let v = prog.call_i64_1("ReadThroughIdentity", 37);
    let after = mink_rt::thread_alloc_stats();
    assert_eq!(v, 42);
    assert_eq!(
        after.alloc_count, before.alloc_count,
        "ReadThroughIdentity should keep `x` on the stack with 0 heap allocations"
    );

    let before_esc = mink_rt::thread_alloc_stats();
    let survived = prog.call_i64_1("VerifyEscapeSurvivesGc", 77);
    let after_esc = mink_rt::thread_alloc_stats();
    assert_eq!(survived, 77);
    assert!(
        after_esc.alloc_count > before_esc.alloc_count,
        "EscapeThroughIdentity must heap-allocate `x` when returned via Identity"
    );

    assert_eq!(prog.call_i64("CheckOsReadFileMissing"), 1);
}

#[test]
fn exec_mir_opt_inlining_folding_and_dce_correctness() {
    let prog = jit!(
        r#"
            package main

            type Pair struct {
                a int
                b int
            }

            fn MakePair(x int) Pair {
                return Pair{a: x, b: x * 2}
            }

            fn SumPair(p Pair) int {
                return p.a + p.b
            }

            fn FoldedWidths(x int) int {
                var a u8 = 250
                var b u8 = 10
                var wrapped u8 = a + b
                var neg i8 = -4
                var shifted i32 = (1 << 5) >> 2
                var flt f64 = (1.5 + 2.5) * 2.0
                id := (x + 0) * 1 + (x * 0) + (x ^ x) + (x & 0)
                if false || (3 < 2) {
                    return -999
                }
                return id + int(wrapped) + int(neg) + int(shifted) + int(flt)
            }

            fn InlineChain(n int) int {
                p := MakePair(n)
                return SumPair(p)
            }

            fn Fib(n int) int {
                if n <= 1 {
                    return n
                }
                return Fib(n - 1) + Fib(n - 2)
            }
        "#
    );

    // wrapped = (250 + 10) mod 256 = 4; neg = -4; shifted = 32 >> 2 = 8; flt = 8.0 -> 8
    // total = x + 4 - 4 + 8 + 8 = x + 16
    assert_eq!(prog.call_i64_1("FoldedWidths", 10), 26);
    assert_eq!(prog.call_i64_1("InlineChain", 7), 21);
    assert_eq!(prog.call_i64_1("Fib", 10), 55);
}

#[test]
fn exec_runtime_timer_wheel_many_concurrent_timers() {
    let prog = jit!(
        r#"
            package main

            import "std/sync"
            import "std/time"

            fn TimerWorker(delay int, wg *sync.WaitGroup, done chan int) {
                defer wg.Done()
                t := time.After(delay)
                never := make(chan int)
                select {
                    ts := <-t => {
                        match ts {
                            Some(v) => {
                                if v > 1700000000000 {
                                    done <- 1
                                } else {
                                    done <- 0
                                }
                            }
                            None => { done <- 0 }
                        }
                    }
                    _ := <-never => {
                        done <- 0
                    }
                }
            }

            fn RunTimers(n int) int {
                wg := sync.NewWaitGroup()
                done := make(chan int, n)
                for i := 0; i < n; i += 1 {
                    wg.Add(1)
                    delay := (i % 5) * 4
                    go TimerWorker(delay, &wg, done)
                }
                wg.Wait()
                total := 0
                for i := 0; i < n; i += 1 {
                    match <-done {
                        Some(v) => { total += v }
                        None => {}
                    }
                }
                return total
            }
        "#
    );

    let before = mink_rt::timer_stats();
    let count = 40i64;
    let ok = prog.call_i64_1("RunTimers", count);
    assert_eq!(ok, count);

    let deadline = Instant::now() + Duration::from_millis(500);
    let mut after = mink_rt::timer_stats();
    while after.pending != 0 && Instant::now() < deadline {
        thread::sleep(Duration::from_millis(5));
        after = mink_rt::timer_stats();
    }

    assert_eq!(
        after.wheel_threads, 1,
        "timer wheel must use exactly one background thread"
    );
    assert!(
        after.total_fired >= before.total_fired + count as u64,
        "expected at least {count} newly fired timers: before={before:?}, after={after:?}"
    );
    assert_eq!(
        after.pending, 0,
        "all scheduled timers should drain cleanly: {after:?}"
    );
}

#[test]
fn exec_runtime_scheduler_dynamic_m_scaling_and_parking() {
    let prog = jit!(
        r#"
            package main

            import "std/sync"

            fn SpinWorker(id int, wg *sync.WaitGroup, out chan int) {
                defer wg.Done()
                acc := 0
                for i := 0; i < 200; i += 1 {
                    acc += (i + id) & 7
                }
                out <- acc
            }

            fn RunBurst(n int) int {
                wg := sync.NewWaitGroup()
                out := make(chan int, n)
                for i := 0; i < n; i += 1 {
                    wg.Add(1)
                    go SpinWorker(i, &wg, out)
                }
                wg.Wait()
                sum := 0
                for i := 0; i < n; i += 1 {
                    match <-out {
                        Some(v) => { sum += v }
                        None => {}
                    }
                }
                return sum
            }
        "#
    );

    let before = mink_rt::sched_stats();
    let n = 32i64;
    let sum = prog.call_i64_1("RunBurst", n);
    assert!(sum > 0);

    let deadline = Instant::now() + Duration::from_millis(500);
    let mut after = mink_rt::sched_stats();
    while (after.parked_workers == 0 || after.total_completed < before.total_completed + n as u64)
        && Instant::now() < deadline
    {
        thread::sleep(Duration::from_millis(5));
        after = mink_rt::sched_stats();
    }

    assert!(
        after.max_workers >= 2,
        "expected max_workers >= 2: {after:?}"
    );
    assert!(
        after.worker_threads <= after.max_workers,
        "worker_threads must not exceed max_workers: {after:?}"
    );
    assert!(
        after.peak_workers >= 2,
        "burst should dynamically scale M workers: {after:?}"
    );
    assert!(
        after.total_completed >= before.total_completed + n as u64,
        "expected at least {n} completed goroutines: before={before:?}, after={after:?}"
    );
    assert!(
        after.parked_workers > 0,
        "idle workers should park on condvar instead of busy-spinning: {after:?}"
    );
}

#[test]
fn exec_runtime_gc_pacing_updates_threshold_and_reclaims() {
    let _guard = GcTuningGuard;
    mink_rt::set_gc_percent(100);
    mink_rt::set_min_gc_threshold(64 * 1024);

    let prog = jit!(
        r#"
            package main

            import "std/strings"

            fn ChurnHeap(iters int) int {
                kept := []string{}
                for i := 0; i < 16; i += 1 {
                    kept = append(kept, strings.ToUpper("keep-") + "ok")
                }
                for i := 0; i < iters; i += 1 {
                    tmp := "garbage-payload-0123456789abcdef-" + "more-bytes-0123456789abcdef"
                    _ := tmp + tmp
                }
                valid := 0
                for i := 0; i < len(kept); i += 1 {
                    if kept[i] == "KEEP-ok" {
                        valid += 1
                    }
                }
                return valid
            }
        "#
    );

    let before = mink_rt::gc_stats();
    let valid = prog.call_i64_1("ChurnHeap", 3000);

    let deadline = Instant::now() + Duration::from_millis(500);
    let mut after = mink_rt::gc_stats();
    while (after.collections == before.collections || after.total_freed == before.total_freed)
        && Instant::now() < deadline
    {
        thread::sleep(Duration::from_millis(5));
        after = mink_rt::gc_stats();
    }

    assert_eq!(valid, 16, "live slice roots must survive paced GC cycles");
    assert!(
        after.collections > before.collections,
        "heap churn should trigger automatic paced GC: before={before:?}, after={after:?}"
    );
    assert!(
        after.total_freed > before.total_freed,
        "automatic GC should reclaim garbage objects: before={before:?}, after={after:?}"
    );
    assert!(
        after.next_gc_threshold >= 64 * 1024,
        "adaptive GC threshold should respect min threshold: {after:?}"
    );
}

#[test]
fn aot_links_optimized_standalone_elf_executable() {
    let obj_bytes = compile_aot_object!(
        r#"
            package main

            import "std/fmt"
            import "std/sync"
            import "std/time"

            fn Double(n int) int {
                return n + n
            }

            fn Identity(p *int) *int {
                return p
            }

            fn main() {
                x := Double(21)
                v := *Identity(&x)
                wg := sync.NewWaitGroup()
                wg.Add(1)
                go fn() {
                    defer wg.Done()
                    _ := <-time.After(1)
                }()
                wg.Wait()
                fmt.Println("hardened:", v)
            }
        "#
    );
    assert!(obj_bytes.len() > 256);

    let rt_lib = mink_codegen::find_runtime_staticlib()
        .expect("libmink_rt.a should exist; build with `cargo build -p mink-rt`");
    let exe_path = unique_temp_path("hardened_bin");
    let link_res = mink_codegen::link_executable(&obj_bytes, &exe_path, &rt_lib);
    assert!(
        link_res.is_ok(),
        "linking standalone executable failed: {:?}",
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
