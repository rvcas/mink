#[cfg(unix)]
use std::os::unix::fs::PermissionsExt;
use std::path::PathBuf;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use mink_test_support::{compile_jit_from_source, compile_object_from_source, jit, render_clif};

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);
static GC_STATS_LOCK: Mutex<()> = Mutex::new(());

fn unique_temp_path(label: &str) -> PathBuf {
    let n = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!("mink_m3a_{}_{}_{}", std::process::id(), label, n))
}

struct GcTuningGuard;

impl Drop for GcTuningGuard {
    fn drop(&mut self) {
        mink_rt::set_gc_percent(100);
        mink_rt::set_min_gc_threshold(512 * 1024);
    }
}

fn normalize_obj_symbol(format: object::BinaryFormat, name: &str) -> &str {
    match format {
        object::BinaryFormat::MachO => name.strip_prefix('_').unwrap_or(name),
        _ => name,
    }
}

/// Extracts all normalized relocation target symbol names (in code-offset order) inside
/// defined function `fn_symbol` of a Mink AOT object file.
///
/// Panics if `fn_symbol` is missing or empty, preventing silent vacuous negative assertions.
fn object_fn_reloc_symbols(obj_file: &object::File<'_>, fn_symbol: &str) -> Vec<String> {
    use object::{Object, ObjectSection, ObjectSymbol, RelocationTarget, SymbolKind};

    let fmt = obj_file.format();
    let sym = obj_file
        .symbols()
        .find(|s| {
            s.is_definition()
                && s.name()
                    .is_ok_and(|n| normalize_obj_symbol(fmt, n) == fn_symbol)
        })
        .unwrap_or_else(|| {
            let defined: Vec<String> = obj_file
                .symbols()
                .filter(|s| s.is_definition())
                .filter_map(|s| {
                    s.name()
                        .ok()
                        .map(|n| normalize_obj_symbol(fmt, n).to_owned())
                })
                .collect();
            panic!("AOT object must define symbol `{fn_symbol}`; defined symbols: {defined:?}");
        });
    let sec_idx = sym
        .section_index()
        .unwrap_or_else(|| panic!("symbol `{fn_symbol}` must reside in a code section"));
    let sec = obj_file
        .section_by_index(sec_idx)
        .unwrap_or_else(|e| panic!("invalid section for `{fn_symbol}`: {e}"));

    let sym_start = sym.address().checked_sub(sec.address()).unwrap_or_else(|| {
        panic!(
            "symbol `{fn_symbol}` address ({:#x}) precedes section address ({:#x})",
            sym.address(),
            sec.address()
        )
    });
    let sec_size = sec.size();
    let sym_end = if sym.size() > 0 {
        sym_start + sym.size()
    } else {
        obj_file
            .symbols()
            .filter(|other| {
                other.is_definition()
                    && other.section_index() == Some(sec_idx)
                    && !matches!(other.kind(), SymbolKind::Section | SymbolKind::Label)
                    && other.name().is_ok_and(|n| {
                        let norm = normalize_obj_symbol(fmt, n);
                        !norm.starts_with(".L") && !norm.starts_with("ltmp")
                    })
            })
            .filter_map(|other| other.address().checked_sub(sec.address()))
            .filter(|&off| off > sym_start)
            .min()
            .unwrap_or(sec_size)
    };
    assert!(
        sym_end > sym_start,
        "symbol `{fn_symbol}` must have non-zero code extent (start={sym_start:#x}, end={sym_end:#x})"
    );

    let mut calls: Vec<(u64, String)> = sec
        .relocations()
        .filter(|&(off, _)| off >= sym_start && off < sym_end)
        .filter_map(|(off, reloc)| match reloc.target() {
            RelocationTarget::Symbol(sym_idx) => obj_file
                .symbol_by_index(sym_idx)
                .ok()
                .and_then(|s| s.name().ok())
                .map(|n| (off, normalize_obj_symbol(fmt, n).to_owned())),
            _ => None,
        })
        .collect();
    calls.sort_by_key(|(off, _)| *off);
    calls.into_iter().map(|(_, name)| name).collect()
}

fn count_reloc_symbol(relocs: &[String], target: &str) -> usize {
    relocs.iter().filter(|s| s.as_str() == target).count()
}

#[test]
fn exec_f37_large_stack_frame_probestack_in_main_and_goroutines() {
    let src = r#"
        package main

        import "std/sync"

        fn TouchBigFrame(seed int) int {
            // 32 KiB stack frame (8 pages @ 4 KiB) exercises Cranelift inline probestack.
            buf := [0; 4096]
            buf[0] = seed
            buf[512] = seed + 1
            buf[1024] = seed + 2
            buf[2048] = seed + 3
            buf[4095] = seed + 4
            return buf[0] + buf[512] + buf[1024] + buf[2048] + buf[4095]
        }

        fn RunMainAndGoroutines() int {
            total := TouchBigFrame(10)
            wg := sync.NewWaitGroup()
            out := make(chan int, 8)
            for i := 0; i < 8; i += 1 {
                wg.Add(1)
                idx := i
                go fn() {
                    defer wg.Done()
                    out <- TouchBigFrame(idx)
                }()
            }
            wg.Wait()
            for i := 0; i < 8; i += 1 {
                match <-out {
                    Some(v) => { total += v }
                    None => {}
                }
            }
            return total
        }
    "#;

    // 1. Verify JIT execution across both main thread and guarded goroutine stacks.
    let prog = compile_jit_from_source(src);
    let mut expected = 5 * 10 + 10;
    for i in 0..8 {
        expected += 5 * i + 10;
    }
    assert_eq!(prog.call_i64("RunMainAndGoroutines"), expected);

    // 2. Verify AOT object emission compiles large-frame inline probestack cleanly with
    //    zero dependency on outline `__rust_probestack` / `__chkstk` symbols.
    use object::{Object, ObjectSymbol};

    let obj_bytes = compile_object_from_source(src);
    assert!(obj_bytes.len() > 256);
    let obj_file = object::File::parse(obj_bytes.as_slice()).expect("valid native object file");
    // Positive control: verify Mink AOT relocations resolve cleanly for this module.
    let run_relocs = object_fn_reloc_symbols(&obj_file, "mink_fn_RunMainAndGoroutines");
    assert!(
        count_reloc_symbol(&run_relocs, "mink_rt_go_spawn")
            + count_reloc_symbol(&run_relocs, "mink_rt_go_spawn_inline")
            >= 1,
        "positive control failed: RunMainAndGoroutines must call mink_rt_go_spawn(_inline), got: {run_relocs:?}"
    );
    // Verify `TouchBigFrame` is emitted with inline probestack and zero outline probestack/chkstk calls.
    let touch_relocs = object_fn_reloc_symbols(&obj_file, "mink_fn_TouchBigFrame");
    let is_outline_probe = |name: &str| {
        let lower = name.to_ascii_lowercase();
        lower.contains("probestack") || lower.contains("chkstk")
    };
    assert!(
        !touch_relocs.iter().any(|s| is_outline_probe(s)),
        "TouchBigFrame inline probestack must not call outline probestack/chkstk: {touch_relocs:?}"
    );
    let bad_syms: Vec<&str> = obj_file
        .symbols()
        .filter_map(|s| s.name().ok())
        .filter(|n| is_outline_probe(n))
        .collect();
    assert!(
        bad_syms.is_empty(),
        "inline probestack AOT object must not reference outline probestack/chkstk symbols: {bad_syms:?}"
    );
}

#[test]
fn exec_f37_deep_recursion_exceeding_128kib_and_stack_pool_reuse() {
    let prog = jit!(
        r#"
            package main

            import "std/sync"

            fn DeepRecurse(depth int, acc int) int {
                // 512-byte local array per frame * 400 frames = ~200 KiB > old 128 KiB limit!
                pad := [0; 64]
                pad[0] = depth
                pad[63] = acc
                if depth <= 0 {
                    return pad[63]
                }
                return DeepRecurse(depth - 1, pad[63] + 1)
            }

            fn RunBatch(n int, depth int) int {
                wg := sync.NewWaitGroup()
                out := make(chan int, n)
                for i := 0; i < n; i += 1 {
                    wg.Add(1)
                    seed := i
                    go fn() {
                        defer wg.Done()
                        out <- DeepRecurse(depth, seed)
                    }()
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

    let before = mink_rt::stack_pool_stats();
    let expected = (0..16i64).map(|i| i + 400).sum::<i64>();
    assert_eq!(prog.call_i64_2("RunBatch", 16, 400), expected);
    // Second identical batch reuses pooled guarded stacks returned by the first batch.
    assert_eq!(prog.call_i64_2("RunBatch", 16, 400), expected);

    let after = mink_rt::stack_pool_stats();
    assert!(
        after.total_returned > before.total_returned,
        "finished goroutines should return stacks to the pool: before={before:?} after={after:?}"
    );
    assert!(
        after.total_reused > before.total_reused,
        "second goroutine batch should reuse pooled stacks: before={before:?} after={after:?}"
    );
}

#[cfg(unix)]
#[test]
fn exec_f37_blocking_os_fifo_read_in_goroutines_with_concurrent_gc() {
    use std::ffi::CString;

    unsafe extern "C" {
        fn mkfifo(path: *const std::os::raw::c_char, mode: u32) -> std::os::raw::c_int;
    }

    struct FifoCleanup(Vec<PathBuf>);
    impl Drop for FifoCleanup {
        fn drop(&mut self) {
            for p in &self.0 {
                let _ = std::fs::remove_file(p);
            }
        }
    }

    let max_w = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(2)
        .clamp(2, 8);
    let mut paths = Vec::with_capacity(max_w);
    for i in 0..max_w {
        let p = unique_temp_path(&format!("fifo_{i}"));
        let cstr = CString::new(p.to_string_lossy().as_bytes()).expect("valid C path");
        let rc = unsafe { mkfifo(cstr.as_ptr(), 0o600) };
        assert_eq!(
            rc,
            0,
            "mkfifo({}) failed: {}",
            p.display(),
            std::io::Error::last_os_error()
        );
        paths.push(p);
    }
    let _cleanup = FifoCleanup(paths.clone());

    let mut path_literals = String::new();
    for (i, p) in paths.iter().enumerate() {
        if i > 0 {
            path_literals.push_str(", ");
        }
        path_literals.push('"');
        path_literals.push_str(&p.to_string_lossy());
        path_literals.push('"');
    }

    let src = format!(
        r#"
        package main

        import "std/os"
        import "std/sync"
        import "std/time"

        fn RunBlockingFifos() int {{
            fifos := []string{{{path_literals}}}
            n := len(fifos)
            wg := sync.NewWaitGroup()
            started := make(chan int, n)
            results := make(chan int, n)

            // Spawn `max_workers` goroutines that genuinely block in kernel `open`/`read` on FIFOs.
            for i := 0; i < n; i += 1 {{
                wg.Add(1)
                p := fifos[i]
                go fn() {{
                    defer wg.Done()
                    started <- 1
                    match os.ReadFile(p) {{
                        Ok(data) => {{
                            if data == "unblock-mink" {{
                                results <- 1
                            }} else {{
                                results <- 0
                            }}
                        }}
                        Err(_) => {{
                            results <- 0
                        }}
                    }}
                }}()
            }}

            for i := 0; i < n; i += 1 {{
                _ = <-started
            }}
            // Allow all readers to enter the blocking kernel syscall.
            _ = <-time.After(25)

            // While all `max_workers` readers are blocked in OS syscalls:
            // 1. Synchronous GC must NOT stall!
            gc()
            gc()

            // 2. New writer goroutines must still be scheduled via P-handoff to unblock the FIFOs!
            for i := 0; i < n; i += 1 {{
                wg.Add(1)
                p := fifos[i]
                go fn() {{
                    defer wg.Done()
                    _ = os.WriteFile(p, "unblock-mink")
                }}()
            }}

            wg.Wait()
            ok := 0
            for i := 0; i < n; i += 1 {{
                match <-results {{
                    Some(v) => {{ ok += v }}
                    None => {{}}
                }}
            }}
            return ok
        }}
        "#
    );

    let before = mink_rt::sched_stats();
    let prog = compile_jit_from_source(&src);
    let ok = prog.call_i64("RunBlockingFifos");
    assert_eq!(ok, max_w as i64);

    let after = mink_rt::sched_stats();
    assert!(
        after.syscall_handoffs > before.syscall_handoffs,
        "blocking os.ReadFile on FIFOs must trigger P-handoff: before={before:?} after={after:?}"
    );
    assert!(after.worker_threads <= after.max_workers);
}

#[test]
fn exec_f37_empty_select_goroutine_does_not_stall_scheduler_or_gc() {
    let prog = jit!(
        r#"
            package main

            import "std/sync"

            fn ParkForever(ready chan int) {
                ready <- 1
                select {}
            }

            fn RunWithEmptySelect() int {
                ready := make(chan int, 12)
                for i := 0; i < 12; i += 1 {
                    go ParkForever(ready)
                }
                for i := 0; i < 12; i += 1 {
                    _ = <-ready
                }

                // Force GC while all 12 empty-select goroutines remain permanently parked.
                gc()

                // Verify the M:N scheduler still runs new work cleanly.
                wg := sync.NewWaitGroup()
                out := make(chan int, 16)
                for i := 0; i < 16; i += 1 {
                    wg.Add(1)
                    v := i + 1
                    go fn() {
                        defer wg.Done()
                        s := "alloc-" + "payload"
                        if len(s) == 13 {
                            out <- v
                        } else {
                            out <- 0
                        }
                    }()
                }
                wg.Wait()
                gc()

                sum := 0
                for i := 0; i < 16; i += 1 {
                    match <-out {
                        Some(v) => { sum += v }
                        None => {}
                    }
                }
                return sum
            }
        "#
    );

    assert_eq!(prog.call_i64("RunWithEmptySelect"), (1..=16).sum::<i64>());
}

#[test]
fn exec_f37_map_concurrent_resize_with_paced_and_explicit_gc() {
    let _lock = GC_STATS_LOCK.lock().expect("gc stats lock poisoned");
    let _guard = GcTuningGuard;
    mink_rt::set_gc_percent(50);
    mink_rt::set_min_gc_threshold(32 * 1024);

    let prog = jit!(
        r#"
            package main

            import "std/fmt"
            import "std/sync"

            type Box struct {
                Tag string
                Val int
            }

            fn RunMapGcStress() int {
                strMap := make(map[string]string)
                boxMap := make(map[int]*Box)
                stop := make(chan int, 1)
                wg := sync.NewWaitGroup()

                wg.Add(1)
                go fn() {
                    defer wg.Done()
                    for {
                        select {
                            _ := <-stop => {
                                return
                            }
                            default => {
                                gc()
                            }
                        }
                    }
                }()

                for i := 0; i < 1200; i += 1 {
                    k := fmt.Sprintf("key-%d", i)
                    v := fmt.Sprintf("val-%d", i)
                    strMap[k] = v
                    b := Box{Tag: v, Val: i * 3}
                    boxMap[i] = &b
                    if i % 4 == 0 {
                        strMap[k] = fmt.Sprintf("upd-%d", i)
                    }
                    if i % 7 == 0 {
                        delete(strMap, k)
                        delete(boxMap, i)
                    }
                }

                stop <- 1
                wg.Wait()
                gc()

                ok := 0
                for i := 0; i < 1200; i += 1 {
                    k := fmt.Sprintf("key-%d", i)
                    if i % 7 == 0 {
                        match strMap[k] {
                            None => {}
                            Some(_) => { return -1 }
                        }
                        match boxMap[i] {
                            None => {}
                            Some(_) => { return -2 }
                        }
                    } else {
                        expected := fmt.Sprintf("val-%d", i)
                        if i % 4 == 0 {
                            expected = fmt.Sprintf("upd-%d", i)
                        }
                        match strMap[k] {
                            Some(got) => {
                                if got != expected {
                                    return -3
                                }
                            }
                            None => { return -4 }
                        }
                        match boxMap[i] {
                            Some(bp) => {
                                if bp.Val != i * 3 {
                                    return -5
                                }
                            }
                            None => { return -6 }
                        }
                        ok += 1
                    }
                }
                return ok
            }
        "#
    );

    let expected_survivors = (0..1200i64).filter(|i| i % 7 != 0).count() as i64;
    assert_eq!(prog.call_i64("RunMapGcStress"), expected_survivors);
}

#[test]
fn exec_f37_timer_after_long_sleep_over_256ms() {
    let prog = jit!(
        r#"
            package main

            import "std/time"

            fn RaceShortAndLongTimers() int {
                start := time.Now()
                shortCh := time.After(20)
                longCh := time.After(300)

                first := 0
                select {
                    _ := <-shortCh => {
                        first = 1
                    }
                    _ := <-longCh => {
                        first = 2
                    }
                }
                if first != 1 {
                    return -1
                }

                _ = <-longCh
                elapsed := time.Now() - start
                if elapsed < 250 {
                    return -2
                }
                return 1
            }
        "#
    );

    assert_eq!(prog.call_i64("RaceShortAndLongTimers"), 1);
}

#[test]
fn exec_f36_panic_recover_across_goroutines_and_aot_link() {
    let src = r#"
        package main

        import "std/fmt"
        import "std/sync"

        fn InnerPanic(id int, ping chan int) {
            // Yield across goroutines/Ms between defer registration and panic to verify
            // PanicState + MinkPanicFrame register preservation across M migration.
            _ = <-ping
            panic(fmt.Sprintf("boom-%d", id))
        }

        fn RecoveringWorker(id int, ping chan int, out chan int) {
            a := id * 11
            b := id * 13
            c := id * 17
            defer fn() {
                match recover() {
                    Some(msg) => {
                        if msg == fmt.Sprintf("boom-%d", id) {
                            out <- (a + b + c)
                        } else {
                            out <- -1
                        }
                    }
                    None => {
                        out <- -2
                    }
                }
            }()
            InnerPanic(id, ping)
        }

        fn RunRecoverAcrossGoroutines() int {
            n := 12
            ping := make(chan int, n)
            out := make(chan int, n)
            for i := 0; i < n; i += 1 {
                go RecoveringWorker(i + 1, ping, out)
            }
            for i := 0; i < n; i += 1 {
                ping <- 1
            }
            sum := 0
            for i := 0; i < n; i += 1 {
                match <-out {
                    Some(v) => {
                        if v < 0 {
                            return v
                        }
                        sum += v
                    }
                    None => { return -3 }
                }
            }
            return sum
        }

        fn main() {
            wg := sync.NewWaitGroup()
            wg.Add(1)
            go fn() {
                defer wg.Done()
            }()
            wg.Wait()
            fmt.Println(RunRecoverAcrossGoroutines())
        }
    "#;

    let prog = compile_jit_from_source(src);
    let expected = (1..=12i64).map(|id| id * (11 + 13 + 17)).sum::<i64>();
    assert_eq!(prog.call_i64("RunRecoverAcrossGoroutines"), expected);

    // Verify AOT object + staticlib (`libmink_rt.a`) link resolves all M3a symbols cleanly
    // without ever executing the linked binary.
    let obj_bytes = compile_object_from_source(src);
    assert!(obj_bytes.len() > 256);

    let rt_lib = mink_codegen::find_runtime_staticlib()
        .expect("libmink_rt.a should exist; build with `cargo build -p mink-rt`");
    let exe_path = unique_temp_path("m3a_aot_bin");
    let link_res = mink_codegen::link_executable(&obj_bytes, &exe_path, &rt_lib);
    assert!(
        link_res.is_ok(),
        "linking AOT executable against M3a libmink_rt.a failed: {:?}",
        link_res.err()
    );

    let bytes = std::fs::read(&exe_path).expect("linked executable should exist on disk");
    #[cfg(unix)]
    let mode = std::fs::metadata(&exe_path)
        .expect("metadata")
        .permissions()
        .mode();
    let _ = std::fs::remove_file(&exe_path);

    assert!(bytes.len() > 256, "linked executable should be non-empty");
    #[cfg(target_os = "linux")]
    assert!(bytes.starts_with(b"\x7fELF"), "expected ELF header");
    #[cfg(target_os = "macos")]
    assert!(
        matches!(
            &bytes[..4],
            b"\xcf\xfa\xed\xfe" | b"\xfe\xed\xfa\xcf" | b"\xca\xfe\xba\xbe" | b"\xbe\xba\xfe\xca"
        ),
        "expected Mach-O header"
    );
    #[cfg(unix)]
    assert_ne!(mode & 0o111, 0, "expected executable permission bits");
}

fn clif_section_for_fn<'a>(clif: &'a str, fn_name: &str) -> &'a str {
    let first_marker = format!("; fn {fn_name}\n");
    let rest = if let Some(after) = clif.strip_prefix(&first_marker) {
        after
    } else {
        let mid_marker = format!("\n; fn {fn_name}\n");
        let start = clif
            .find(&mid_marker)
            .unwrap_or_else(|| panic!("missing `; fn {fn_name}` in CLIF:\n{clif}"));
        &clif[start + mid_marker.len()..]
    };
    match rest.find("\n; fn ") {
        Some(end) => &rest[..end],
        None => rest,
    }
}

#[test]
fn exec_f37_fmt_print_println_uncaptured_gc_safepoint_rooting() {
    use std::sync::{Arc, Barrier};
    use std::thread;
    use std::time::Duration;

    // 1. Static AOT relocation + CLIF check: `PrintThenRead` has no loops or allocations of its
    //    own, yet calling `PrintHelper()` -> `fmt.Print("")` MUST propagate `may_safepoint = true`,
    //    emit a `mink_rt_gc_push_frame` call, and allocate a 1-root 32B `MinkGcFrame` for `p *Payload`.
    let static_src = r#"
        package main

        import "std/fmt"

        type Payload struct {
            A int
            B int
            C int
            D int
        }

        fn PrintHelper(depth int) {
            if depth > 0 {
                PrintHelper(depth - 1)
                return
            }
            fmt.Print("")
        }

        fn PrintThenRead(p *Payload) int {
            PrintHelper(0)
            return p.A + p.B + p.C + p.D
        }

        fn PureLeaf(x int) int {
            return x + 1
        }
    "#;
    let obj_bytes = compile_object_from_source(static_src);
    let obj_file = object::File::parse(obj_bytes.as_slice()).expect("valid native object file");

    let print_helper_relocs = object_fn_reloc_symbols(&obj_file, "mink_fn_PrintHelper");
    assert!(
        count_reloc_symbol(&print_helper_relocs, "mink_rt_gc_push_frame") >= 1
            && count_reloc_symbol(&print_helper_relocs, "mink_rt_fmt_print") >= 1,
        "PrintHelper must emit mink_rt_gc_push_frame across fmt.Print: {print_helper_relocs:?}"
    );
    let print_then_read_relocs = object_fn_reloc_symbols(&obj_file, "mink_fn_PrintThenRead");
    assert!(
        count_reloc_symbol(&print_then_read_relocs, "mink_rt_gc_push_frame") >= 1
            && count_reloc_symbol(&print_then_read_relocs, "mink_fn_PrintHelper") >= 1,
        "PrintThenRead must emit mink_rt_gc_push_frame via PrintHelper -> fmt.Print: {print_then_read_relocs:?}"
    );
    let pure_leaf_relocs = object_fn_reloc_symbols(&obj_file, "mink_fn_PureLeaf");
    assert_eq!(
        count_reloc_symbol(&pure_leaf_relocs, "mink_rt_gc_push_frame"),
        0,
        "negative control PureLeaf should omit MinkGcFrame: {pure_leaf_relocs:?}"
    );

    let clif = render_clif(static_src);
    let print_then_read_clif = clif_section_for_fn(&clif, "PrintThenRead");
    assert!(
        print_then_read_clif.contains("explicit_slot 32, align = 8"),
        "PrintThenRead must allocate 1-root MinkGcFrame (32 bytes) for *Payload:\n{print_then_read_clif}"
    );

    // 2. Runtime UAF regression: compile JIT program BEFORE acquiring `io::stdout().lock()`,
    //    then hold `io::stdout().lock()` from a non-mutator helper thread and run
    //    `mink_rt_gc_collect()` 3x while Mink blocks inside `SyscallGuard` on uncaptured
    //    `fmt.Print("")` (main OS thread, live `*Payload`) and `fmt.Println("")` (goroutine
    //    with loop, live GC `string`).
    let runtime_src = r#"
        package main

        import "std/fmt"

        type Payload struct {
            A int
            B int
            C int
            D int
        }

        fn AllocPayload(seed int) *Payload {
            p := Payload{A: seed, B: seed + 1, C: seed + 2, D: seed + 3}
            return &p
        }

        fn PrintHelper(depth int) {
            if depth > 0 {
                PrintHelper(depth - 1)
                return
            }
            fmt.Print("")
        }

        fn PrintThenRead(p *Payload) int {
            PrintHelper(0)
            return p.A + p.B + p.C + p.D
        }

        fn RunMainThreadFmtPrintUafGuard(seed int) int {
            p := AllocPayload(seed)
            return PrintThenRead(p)
        }

        fn RunGoroutineLoopFmtPrintlnUafGuard() int {
            out := make(chan int, 1)
            go fn() {
                s := "prefix"
                for i := 0; i < 3; i += 1 {
                    s = s + "-ok"
                }
                fmt.Println("")
                if s == "prefix-ok-ok-ok" {
                    out <- 42
                } else {
                    out <- -1
                }
            }()
            match <-out {
                Some(v) => { return v }
                None => { return -2 }
            }
        }
    "#;
    let prog = compile_jit_from_source(runtime_src);

    // Case A: Main OS thread `*Payload` across `PrintHelper()` -> `fmt.Print("")`.
    {
        let barrier = Arc::new(Barrier::new(2));
        let b_bg = Arc::clone(&barrier);
        let helper = thread::spawn(move || {
            let stdout_guard = std::io::stdout().lock();
            b_bg.wait();
            thread::sleep(Duration::from_millis(15));
            for _ in 0..3 {
                mink_rt::mink_rt_gc_collect();
                thread::sleep(Duration::from_millis(10));
            }
            drop(stdout_guard);
        });
        barrier.wait();
        let sum = prog.call_i64_1("RunMainThreadFmtPrintUafGuard", 100);
        helper.join().expect("stdout-lock GC helper panicked");
        assert_eq!(sum, 100 + 101 + 102 + 103);
    }

    // Case B: Goroutine-with-loop fresh GC `string` across `fmt.Println("")`.
    {
        let barrier = Arc::new(Barrier::new(2));
        let b_bg = Arc::clone(&barrier);
        let helper = thread::spawn(move || {
            let stdout_guard = std::io::stdout().lock();
            b_bg.wait();
            thread::sleep(Duration::from_millis(15));
            for _ in 0..3 {
                mink_rt::mink_rt_gc_collect();
                thread::sleep(Duration::from_millis(10));
            }
            drop(stdout_guard);
        });
        barrier.wait();
        let res = prog.call_i64("RunGoroutineLoopFmtPrintlnUafGuard");
        helper.join().expect("stdout-lock GC helper panicked");
        assert_eq!(res, 42);
    }
}

#[test]
fn exec_f37_call_backedge_loop_emits_gc_safepoint_no_stw_deadlock() {
    // 1. Static AOT relocation check: `thread_empty_jumps` threads the loop back-edge directly onto
    //    `Terminator::Call { next: head_bb }`. Verify `find_loop_headers` detects it and
    //    emits `mink_rt_gc_safepoint` in `SpinStep` (with `Step` as negative control).
    let static_src = r#"
        package main

        fn Step(x int) int {
            if x < 0 {
                return Step(x + 1)
            }
            return x + 1
        }

        fn SpinStep(ch chan int) int {
            acc := 0
            for {
                select {
                    _ := <-ch => { return acc }
                    default => { acc = Step(acc) }
                }
            }
        }
    "#;
    let obj_bytes = compile_object_from_source(static_src);
    let obj_file = object::File::parse(obj_bytes.as_slice()).expect("valid native object file");

    let spin_relocs = object_fn_reloc_symbols(&obj_file, "mink_fn_SpinStep");
    assert!(
        count_reloc_symbol(&spin_relocs, "mink_rt_gc_safepoint") >= 1,
        "SpinStep Call-backedge loop must emit mink_rt_gc_safepoint: {spin_relocs:?}"
    );
    assert!(
        count_reloc_symbol(&spin_relocs, "mink_fn_Step") >= 1
            && count_reloc_symbol(&spin_relocs, "mink_rt_select") >= 1,
        "SpinStep must call Step inside select loop (not inlined): {spin_relocs:?}"
    );
    // Negative control: pure recursive `Step` has no loop back-edge and omits `mink_rt_gc_safepoint`.
    let step_relocs = object_fn_reloc_symbols(&obj_file, "mink_fn_Step");
    assert_eq!(
        count_reloc_symbol(&step_relocs, "mink_rt_gc_safepoint"),
        0,
        "Step has no loop back-edge and should emit 0 mink_rt_gc_safepoint calls: {step_relocs:?}"
    );

    // 2. Runtime regression: 4 goroutines spinning in a `for { select { _ := <-stop ... default => { DoWork(...) } } }`
    //    Call-backedge loop doing allocations + map mutations while main thread invokes `gc()` 5x.
    //    Without Call-backedge loop-header detection, this deadlocks STW immediately!
    let prog = jit!(
        r#"
            package main

            import "std/fmt"
            import "std/sync"

            fn DoWork(m map[string]string, id int, iter int) int {
                // Recursive guard prevents MIR inlining so the loop tail lowers to `Terminator::Call { next: head_bb }`.
                if iter < 0 {
                    return DoWork(m, id, iter + 1)
                }
                k := fmt.Sprintf("w%d-%d", id, iter % 64)
                v := fmt.Sprintf("val-%d-%d", id, iter)
                m[k] = v
                if iter % 8 == 0 {
                    delete(m, k)
                }
                return iter + 1
            }

            fn RunCallBackedgeLoopWithStwGc() int {
                m := make(map[string]string)
                stop := make(chan int)
                started := make(chan int, 4)
                counts := make(chan int, 4)
                wg := sync.NewWaitGroup()

                for i := 0; i < 4; i += 1 {
                    wg.Add(1)
                    id := i
                    go fn() {
                        defer wg.Done()
                        started <- 1
                        n := 0
                        for {
                            select {
                                _ := <-stop => {
                                    counts <- n
                                    return
                                }
                                default => {
                                    n = DoWork(m, id, n)
                                }
                            }
                        }
                    }()
                }

                for i := 0; i < 4; i += 1 {
                    _ = <-started
                }

                // Trigger 5 STW GC cycles while all 4 Call-backedge workers are actively spinning.
                for i := 0; i < 5; i += 1 {
                    gc()
                }

                close(stop)
                wg.Wait()

                total := 0
                for i := 0; i < 4; i += 1 {
                    match <-counts {
                        Some(c) => { total += c }
                        None => {}
                    }
                }
                return total
            }
        "#
    );

    let iters = prog.call_i64("RunCallBackedgeLoopWithStwGc");
    assert!(
        iters >= 0,
        "Call-backedge workers must finish cleanly after STW GC"
    );
}

#[test]
fn exec_f37_64kib_probestack_nested_goroutine_defer_panic_recover_and_deep_recursion_gc() {
    let prog = jit!(
        r#"
            package main

            import "std/fmt"
            import "std/sync"

            // (a) 64 KiB (16 x 4 KiB pages) stack frames in main, goroutines, and defer-bearing frames.
            fn Touch64KiB(seed int) int {
                buf := [0; 8192]
                buf[0] = seed
                buf[1024] = seed + 1
                buf[4096] = seed + 2
                buf[8191] = seed + 3
                return buf[0] + buf[1024] + buf[4096] + buf[8191]
            }

            fn Touch64KiBWithDefer(seed int, out chan int) {
                buf := [0; 8192]
                buf[0] = seed
                buf[4096] = seed + 10
                buf[8191] = seed + 20
                sum := buf[0] + buf[4096] + buf[8191]
                defer fn() {
                    out <- sum
                }()
            }

            fn Run64KiBProbestack() int {
                total := Touch64KiB(5)
                wg := sync.NewWaitGroup()
                out := make(chan int, 16)
                for i := 0; i < 8; i += 1 {
                    wg.Add(1)
                    seed := i
                    go fn() {
                        defer wg.Done()
                        out <- Touch64KiB(seed)
                    }()
                    wg.Add(1)
                    go fn() {
                        defer wg.Done()
                        Touch64KiBWithDefer(seed, out)
                    }()
                }
                wg.Wait()
                for i := 0; i < 16; i += 1 {
                    match <-out {
                        Some(v) => { total += v }
                        None => {}
                    }
                }
                return total
            }

            // (b) 32 goroutines running 2-level nested defer/panic/recover with channel M-migrations
            //     both before panic and mid-unwind + concurrent `gc()`.
            fn Level2Panic(id int, gate1 chan int, gate2 chan int, innerTrace chan int) {
                defer fn() {
                    // Inner defer yields across channels/Ms while panicking, does NOT recover.
                    _ = <-gate2
                    innerTrace <- id
                }()
                _ = <-gate1
                panic(fmt.Sprintf("nested-%d", id))
            }

            fn Level1Recover(id int, gate1 chan int, gate2 chan int, innerTrace chan int, out chan int) {
                k1 := id * 3
                k2 := id * 5
                defer fn() {
                    match recover() {
                        Some(msg) => {
                            if msg == fmt.Sprintf("nested-%d", id) {
                                out <- (k1 + k2)
                            } else {
                                out <- -1
                            }
                        }
                        None => {
                            out <- -2
                        }
                    }
                }()
                Level2Panic(id, gate1, gate2, innerTrace)
            }

            fn Run32NestedDeferPanicRecover() int {
                n := 32
                gate1 := make(chan int, n)
                gate2 := make(chan int, n)
                innerTrace := make(chan int, n)
                out := make(chan int, n)
                for i := 0; i < n; i += 1 {
                    go Level1Recover(i + 1, gate1, gate2, innerTrace, out)
                }
                gc()
                for i := 0; i < n; i += 1 {
                    gate1 <- 1
                }
                gc()
                for i := 0; i < n; i += 1 {
                    gate2 <- 1
                }
                gc()

                traceSum := 0
                for i := 0; i < n; i += 1 {
                    match <-innerTrace {
                        Some(v) => { traceSum += v }
                        None => { return -10 }
                    }
                }
                recSum := 0
                for i := 0; i < n; i += 1 {
                    match <-out {
                        Some(v) => {
                            if v < 0 {
                                return v
                            }
                            recSum += v
                        }
                        None => { return -11 }
                    }
                }
                return traceSum + recSum
            }

            // (c) 8 goroutines recursing 520 frames (~290 KiB > 260 KiB) allocating a live `*RecNode`
            //     per frame and running `gc()` mid-recursion at depth 260.
            type RecNode struct {
                Depth int
                Seed int
            }

            fn DeepRecurseWithGc(depth int, seed int) int {
                pad := [0; 64]
                pad[0] = depth
                pad[63] = seed
                n := RecNode{Depth: depth, Seed: seed + depth}
                np := &n
                if depth == 260 {
                    gc()
                }
                if depth <= 0 {
                    return np.Seed + pad[0]
                }
                child := DeepRecurseWithGc(depth - 1, seed)
                if np.Depth != depth || np.Seed != seed + depth {
                    return -1000000
                }
                return child + np.Seed
            }

            fn RunDeepRecursionWithMidGc() int {
                wg := sync.NewWaitGroup()
                out := make(chan int, 8)
                for i := 0; i < 8; i += 1 {
                    wg.Add(1)
                    seed := i + 1
                    go fn() {
                        defer wg.Done()
                        out <- DeepRecurseWithGc(520, seed)
                    }()
                }
                wg.Wait()
                sum := 0
                for i := 0; i < 8; i += 1 {
                    match <-out {
                        Some(v) => { sum += v }
                        None => { return -1 }
                    }
                }
                return sum
            }
        "#
    );

    // (a) Check 64 KiB probestack results across main + 16 goroutines (8 plain + 8 defer).
    let mut expected_64k = 4 * 5 + 6;
    for seed in 0..8i64 {
        expected_64k += 4 * seed + 6;
        expected_64k += 3 * seed + 30;
    }
    assert_eq!(prog.call_i64("Run64KiBProbestack"), expected_64k);

    // (b) Check 32 nested defer/panic/recover results (`id` in innerTrace + `8 * id` in outer recover).
    let expected_nested: i64 = (1..=32i64).map(|id| id + 8 * id).sum();
    assert_eq!(
        prog.call_i64("Run32NestedDeferPanicRecover"),
        expected_nested
    );

    // (c) Check 8 goroutines x 521 frames deep recursion with mid-recursion GC.
    let expected_rec: i64 = (1..=8i64)
        .map(|seed| (0..=520i64).map(|d| seed + d).sum::<i64>())
        .sum();
    assert_eq!(prog.call_i64("RunDeepRecursionWithMidGc"), expected_rec);
}

#[test]
fn exec_f37_main_thread_outer_mutator_scope_prevents_unrooted_return_and_global_uaf() {
    // Part 1 (m3a_chal_3 Probe 5a-1 & 5a-2): Pure single-threaded automatic paced GC
    // (0 goroutines, 0 explicit `gc()`, 0 globals) returning an unrooted `*Payload` to a
    // zero-GC-frame caller on the OS main thread.
    {
        let part1_src = r#"
            package main

            type Payload struct {
                A int
                B int
                C int
                D int
            }

            fn AllocAndTriggerPacedGc(seed int) *Payload {
                p := Payload{A: seed, B: seed + 1, C: seed + 2, D: seed + 3}
                ptr := &p
                _ = make([]int, 8192)
                return ptr
            }

            fn Fib(n int) int {
                if n <= 1 {
                    return n
                }
                return Fib(n - 1) + Fib(n - 2)
            }

            fn PureSingleThreadedMain(seed int) int {
                p := AllocAndTriggerPacedGc(seed)
                d := Fib(24)
                if d < 0 {
                    return -999
                }
                return p.A + p.B + p.C + p.D
            }
        "#;

        // Static verification by exact AOT relocation symbol names:
        // Positive control `AllocAndTriggerPacedGc` emits `mink_rt_gc_push_frame`, while
        // `PureSingleThreadedMain` genuinely omits `MinkGcFrame`.
        let obj1 = compile_object_from_source(part1_src);
        let obj1_file = object::File::parse(obj1.as_slice()).expect("valid native object file");
        let alloc1_relocs = object_fn_reloc_symbols(&obj1_file, "mink_fn_AllocAndTriggerPacedGc");
        assert!(
            count_reloc_symbol(&alloc1_relocs, "mink_rt_gc_push_frame") >= 1
                && count_reloc_symbol(&alloc1_relocs, "mink_rt_slice_alloc") >= 1,
            "positive control failed: AllocAndTriggerPacedGc must emit mink_rt_gc_push_frame & mink_rt_slice_alloc, got: {alloc1_relocs:?}"
        );
        let main1_relocs = object_fn_reloc_symbols(&obj1_file, "mink_fn_PureSingleThreadedMain");
        assert_eq!(
            count_reloc_symbol(&main1_relocs, "mink_rt_gc_push_frame"),
            0,
            "PureSingleThreadedMain must omit MinkGcFrame (0 mink_rt_gc_push_frame calls), got: {main1_relocs:?}"
        );
        assert!(
            count_reloc_symbol(&main1_relocs, "mink_fn_AllocAndTriggerPacedGc") >= 1
                && count_reloc_symbol(&main1_relocs, "mink_fn_Fib") >= 1,
            "PureSingleThreadedMain must call AllocAndTriggerPacedGc and Fib, got: {main1_relocs:?}"
        );

        let prog = compile_jit_from_source(part1_src);

        let _lock = GC_STATS_LOCK.lock().expect("gc stats lock poisoned");
        let _guard = GcTuningGuard;
        mink_rt::set_gc_percent(30);
        mink_rt::set_min_gc_threshold(16 * 1024);
        // Drain any in-flight GC cycle and sweep leftover garbage from prior tests so
        // `GC_NEXT_THRESHOLD` starts tight (`max(live * 130%, 16 KiB)`).
        mink_rt::mink_rt_gc_collect();
        let before_gc = mink_rt::gc_stats().collections;

        const MIN_ITERS: i64 = 20;
        const MAX_ITERS: i64 = 200;
        let mut iter = 0i64;
        while iter < MIN_ITERS || (iter < MAX_ITERS && mink_rt::gc_stats().collections == before_gc)
        {
            let seed = 1000 + iter;
            let expected = 4 * seed + 6;
            assert_eq!(
                prog.call_i64_1("PureSingleThreadedMain", seed),
                expected,
                "single-threaded paced GC corrupted unrooted *Payload return on iter {iter}"
            );
            iter += 1;
            if iter >= MIN_ITERS && mink_rt::gc_stats().collections == before_gc {
                std::thread::yield_now();
            }
        }
        let after_gc = mink_rt::gc_stats().collections;
        assert!(
            after_gc > before_gc,
            "PureSingleThreadedMain must trigger >= 1 automatic paced GC cycle (before={before_gc}, after={after_gc}, iters={iter})"
        );
    }

    // Part 2 (m3a_chal_3 Probe 5a-4): Straight-line `time.Now()` (0 loops, 0 recursion) on main
    // thread holding an unrooted `*Payload` returned from a callee while a sibling goroutine
    // spams `gc()`.
    {
        let part2_src = r#"
            package main

            import "std/sync"
            import "std/time"

            type Payload struct {
                A int
                B int
                C int
                D int
            }

            fn AllocPayload(seed int) *Payload {
                p := Payload{A: seed, B: seed + 1, C: seed + 2, D: seed + 3}
                return &p
            }

            fn Clock10() int {
                t := time.Now()
                t += time.Now()
                t += time.Now()
                t += time.Now()
                t += time.Now()
                t += time.Now()
                t += time.Now()
                t += time.Now()
                t += time.Now()
                t += time.Now()
                return t
            }

            fn Clock100() int {
                t := Clock10()
                t += Clock10()
                t += Clock10()
                t += Clock10()
                t += Clock10()
                t += Clock10()
                t += Clock10()
                t += Clock10()
                t += Clock10()
                t += Clock10()
                return t
            }

            fn Clock1000() int {
                t := Clock100()
                t += Clock100()
                t += Clock100()
                t += Clock100()
                t += Clock100()
                t += Clock100()
                t += Clock100()
                t += Clock100()
                t += Clock100()
                t += Clock100()
                return t
            }

            fn StraightLineTimeNowMain(seed int) int {
                p := AllocPayload(seed)
                t := Clock1000()
                if t == -1 {
                    return -999
                }
                return p.A + p.B + p.C + p.D
            }

            fn StartGcSpammer(stop chan int, done chan int) {
                wg := sync.NewWaitGroup()
                wg.Add(1)
                go fn() {
                    defer wg.Done()
                    for {
                        select {
                            _ := <-stop => {
                                done <- 1
                                return
                            }
                            default => {
                                gc()
                            }
                        }
                    }
                }()
            }

            var gStop chan int = make(chan int, 1)
            var gDone chan int = make(chan int, 1)

            fn StartBgGc() {
                StartGcSpammer(gStop, gDone)
            }

            fn StopBgGc() int {
                gStop <- 1
                match <-gDone {
                    Some(v) => { return v }
                    None => { return 0 }
                }
            }
        "#;

        let obj2 = compile_object_from_source(part2_src);
        let obj2_file = object::File::parse(obj2.as_slice()).expect("valid native object file");
        let alloc2_relocs = object_fn_reloc_symbols(&obj2_file, "mink_fn_AllocPayload");
        assert!(
            count_reloc_symbol(&alloc2_relocs, "mink_rt_gc_push_frame") >= 1
                && count_reloc_symbol(&alloc2_relocs, "mink_rt_alloc") >= 1,
            "positive control failed: AllocPayload must emit mink_rt_gc_push_frame & mink_rt_alloc, got: {alloc2_relocs:?}"
        );
        let main2_relocs = object_fn_reloc_symbols(&obj2_file, "mink_fn_StraightLineTimeNowMain");
        assert_eq!(
            count_reloc_symbol(&main2_relocs, "mink_rt_gc_push_frame"),
            0,
            "StraightLineTimeNowMain must omit MinkGcFrame (0 mink_rt_gc_push_frame calls), got: {main2_relocs:?}"
        );
        assert!(
            count_reloc_symbol(&main2_relocs, "mink_fn_AllocPayload") >= 1
                && count_reloc_symbol(&main2_relocs, "mink_fn_Clock1000") >= 1,
            "StraightLineTimeNowMain must call AllocPayload and Clock1000, got: {main2_relocs:?}"
        );
        let clock10_relocs = object_fn_reloc_symbols(&obj2_file, "mink_fn_Clock10");
        assert!(
            count_reloc_symbol(&clock10_relocs, "mink_rt_time_now") >= 1
                && count_reloc_symbol(&clock10_relocs, "mink_rt_gc_push_frame") == 0
                && count_reloc_symbol(&clock10_relocs, "mink_rt_gc_safepoint") == 0,
            "Clock10 must be straight-line time.Now() with 0 GC frames and 0 safepoints, got: {clock10_relocs:?}"
        );

        let prog = compile_jit_from_source(part2_src);

        prog.call_void("StartBgGc");
        for iter in 0..50i64 {
            let seed = 2000 + iter;
            let expected = 4 * seed + 6;
            assert_eq!(
                prog.call_i64_1("StraightLineTimeNowMain", seed),
                expected,
                "straight-line time.Now() main thread hit GC UAF on iter {iter}"
            );
        }
        assert_eq!(prog.call_i64("StopBgGc"), 1);
    }

    // Part 3 (m3a_chal_4 probe_5g): Zero-GC-frame main-thread function swapping live heap strings
    // between `gBoxes[i].Val` and `gArr[i]` across 300 passes while a sibling goroutine spams `gc()`.
    {
        let src = r#"
            package main

            import "std/fmt"

            type Holder struct {
                Val string
            }

            var gArr [1000]string = [""; 1000]
            var gBoxes []*Holder = make([]*Holder, 0)
            var gStop chan int = make(chan int, 1)
            var gDone chan int = make(chan int, 1)

            fn SetupGlobals() {
                for i := 0; i < 1000; i += 1 {
                    h := Holder{Val: fmt.Sprintf("live-global-payload-%04d-0123456789abcdef", i)}
                    gBoxes = append(gBoxes, &h)
                    gArr[i] = ""
                }
            }

            fn SpawnGcWorker() {
                go fn() {
                    for {
                        select {
                            _ := <-gStop => {
                                gDone <- 1
                                return
                            }
                            default => {
                                gc()
                            }
                        }
                    }
                }()
            }

            fn RunZeroFrameGlobalSwap() int {
                for pass := 0; pass < 300; pass += 1 {
                    for i := 0; i < 1000; i += 1 {
                        gArr[i] = gBoxes[i].Val
                        gBoxes[i].Val = ""
                    }
                    for i := 0; i < 1000; i += 1 {
                        gBoxes[i].Val = gArr[i]
                        gArr[i] = ""
                    }
                }
                return 1
            }

            fn StopAndVerify() int {
                gStop <- 1
                _ = <-gDone
                gc()
                gc()
                bad := 0
                for i := 0; i < 1000; i += 1 {
                    expected := fmt.Sprintf("live-global-payload-%04d-0123456789abcdef", i)
                    if gBoxes[i].Val != expected {
                        bad += 1
                    }
                }
                return bad
            }
        "#;

        // Verify by exact AOT relocation symbol names (immune to CLIF FuncId thunk/vtable shifts) that
        // `RunZeroFrameGlobalSwap` omits `mink_rt_gc_push_frame` while still emitting loop-header
        // `mink_rt_gc_safepoint` polls, with `SetupGlobals` as positive control.
        let obj_bytes = compile_object_from_source(src);
        let obj_file = object::File::parse(obj_bytes.as_slice()).expect("valid native object file");
        let setup_relocs = object_fn_reloc_symbols(&obj_file, "mink_fn_SetupGlobals");
        assert!(
            count_reloc_symbol(&setup_relocs, "mink_rt_gc_push_frame") >= 1,
            "positive control failed: SetupGlobals must emit mink_rt_gc_push_frame, got: {setup_relocs:?}"
        );
        let swap_relocs = object_fn_reloc_symbols(&obj_file, "mink_fn_RunZeroFrameGlobalSwap");
        assert_eq!(
            count_reloc_symbol(&swap_relocs, "mink_rt_gc_push_frame"),
            0,
            "RunZeroFrameGlobalSwap must omit MinkGcFrame (0 mink_rt_gc_push_frame calls), got: {swap_relocs:?}"
        );
        assert!(
            count_reloc_symbol(&swap_relocs, "mink_rt_gc_safepoint") >= 1,
            "RunZeroFrameGlobalSwap loop headers must emit >= 1 mink_rt_gc_safepoint call, got: {swap_relocs:?}"
        );

        let prog = compile_jit_from_source(src);
        prog.call_void("SetupGlobals");
        prog.call_void("SpawnGcWorker");
        assert_eq!(prog.call_i64("RunZeroFrameGlobalSwap"), 1);
        assert_eq!(
            prog.call_i64("StopAndVerify"),
            0,
            "zero-GC-frame global swap must suffer 0/1000 GC corruptions under concurrent gc()"
        );
    }
}

#[test]
fn aot_c_main_wrapper_brackets_pkg_init_and_main_with_mutator_scope() {
    let src = r#"
        package main

        var gCounter int = 41

        fn main() int {
            gCounter += 1
            return gCounter
        }
    "#;

    let obj_bytes = compile_object_from_source(src);
    let obj_file = object::File::parse(obj_bytes.as_slice()).expect("valid native object file");
    let calls = object_fn_reloc_symbols(&obj_file, "main");
    let names: Vec<&str> = calls.iter().map(String::as_str).collect();

    let pos = |target: &str| {
        names
            .iter()
            .position(|&n| n == target)
            .unwrap_or_else(|| panic!("expected `{target}` relocation in C `main`, got: {names:?}"))
    };
    let init_args_pos = pos("mink_rt_init_args");
    let thunk_pos = pos("__mink_main_thunk");
    let run_main_pos = pos("mink_rt_run_main");
    let flush_pos = pos("mink_rt_flush_stdio");

    assert!(
        init_args_pos < thunk_pos && thunk_pos < run_main_pos && run_main_pos < flush_pos,
        "unexpected C `main` call ordering in AOT .o relocations: {names:?}"
    );

    let thunk_calls = object_fn_reloc_symbols(&obj_file, "__mink_main_thunk");
    let thunk_names: Vec<&str> = thunk_calls.iter().map(String::as_str).collect();
    let tpos = |target: &str| {
        thunk_names
            .iter()
            .position(|&n| n == target)
            .unwrap_or_else(|| {
                panic!(
                    "expected `{target}` relocation in `__mink_main_thunk`, got: {thunk_names:?}"
                )
            })
    };
    assert!(
        tpos("mink_pkg_init") < tpos("mink_fn_main"),
        "expected `mink_pkg_init` before `mink_fn_main` in `__mink_main_thunk`, got: {thunk_names:?}"
    );

    // Also verify AOT link against `libmink_rt.a` resolves `mink_rt_run_main` cleanly
    // (strictly without executing the linked binary).
    let rt_lib = mink_codegen::find_runtime_staticlib()
        .expect("libmink_rt.a should exist; build with `cargo build -p mink-rt`");
    let exe_path = unique_temp_path("m3a_aot_mutator_scope_bin");
    let link_res = mink_codegen::link_executable(&obj_bytes, &exe_path, &rt_lib);
    let _ = std::fs::remove_file(&exe_path);
    assert!(
        link_res.is_ok(),
        "AOT link failed to resolve mink_rt_run_main: {:?}",
        link_res.err()
    );

    // Also verify the no-globals path (`pkg_init == None`) still runs `mink_fn_main` via `mink_rt_run_main`.
    let no_globals_src = r#"
        package main

        fn main() {
            x := 1 + 2
            if x < 0 {
                panic("unreachable")
            }
        }
    "#;
    let obj_no_glob = compile_object_from_source(no_globals_src);
    let obj_file_no_glob =
        object::File::parse(obj_no_glob.as_slice()).expect("valid native object file");
    let calls_no_glob = object_fn_reloc_symbols(&obj_file_no_glob, "main");
    let pos_ng = |target: &str| {
        calls_no_glob
            .iter()
            .position(|n| n == target)
            .unwrap_or_else(|| {
                panic!(
                    "expected `{target}` relocation in no-globals C `main`, got: {calls_no_glob:?}"
                )
            })
    };
    assert!(
        pos_ng("mink_rt_init_args") < pos_ng("__mink_main_thunk")
            && pos_ng("__mink_main_thunk") < pos_ng("mink_rt_run_main")
            && pos_ng("mink_rt_run_main") < pos_ng("mink_rt_flush_stdio"),
        "unexpected no-globals C `main` call ordering: {calls_no_glob:?}"
    );
    let thunk_no_glob = object_fn_reloc_symbols(&obj_file_no_glob, "__mink_main_thunk");
    assert_eq!(count_reloc_symbol(&thunk_no_glob, "mink_pkg_init"), 0);
    assert_eq!(count_reloc_symbol(&thunk_no_glob, "mink_fn_main"), 1);
}
