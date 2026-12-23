use std::os::unix::fs::PermissionsExt;
use std::sync::atomic::{AtomicU64, Ordering};

use mink_test_support::{compile_aot_object, jit, snapshot_clif, snapshot_diag, snapshot_mir};

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

fn unique_temp_path(label: &str) -> std::path::PathBuf {
    let n = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!(
        "mink_slice9_{}_{}_{}",
        std::process::id(),
        label,
        n
    ))
}

#[test]
fn diag_std_intrinsic_and_fmt_stringer_errors() {
    snapshot_diag!(
        "diag_std_intrinsic_and_fmt_stringer_errors",
        r#"
            package main

            import "std/fmt"
            import "std/nope"

            type Plain struct {
                x int
            }

            fn Bad() {
                __mink_fmt_print("forbidden")
                p := Plain{x: 1}
                fmt.Println(p)
                _ := fmt.Sprintf("%v", p)
            }
        "#
    );
}

#[test]
fn mir_std_fmt_and_strings() {
    snapshot_mir!(
        "mir_std_fmt_and_strings",
        r#"
            package main

            import "std/fmt"
            import "std/strings"

            type Point struct {
                x int
                y int
            }

            impl fmt.Stringer for Point {
                fn String(self) string {
                    return fmt.Sprintf("(%d,%d)", self.x, self.y)
                }
            }

            fn Greet(p Point) string {
                parts := strings.Split("a,b", ",")
                joined := strings.Join(parts, "-")
                return fmt.Sprintf("%s:%v", joined, p)
            }
        "#
    );
}

#[test]
fn clif_std_fmt_and_time() {
    snapshot_clif!(
        "clif_std_fmt_and_time",
        r#"
            package main

            import "std/fmt"
            import "std/time"

            fn Tick() int {
                t := time.Now()
                fmt.Println("now", t)
                return t
            }
        "#
    );
}

#[test]
fn exec_std_fmt_print_println_sprintf_and_stringer() {
    let prog = jit!(
        r#"
            package main

            import "std/fmt"

            type Point struct {
                x int
                y int
            }

            impl fmt.Stringer for Point {
                fn String(self) string {
                    return fmt.Sprintf("(%d,%d)", self.x, self.y)
                }
            }

            type Boxed struct {
                tag string
            }

            impl fmt.Stringer for Boxed {
                fn String(self) string {
                    return "[" + self.tag + "]"
                }
            }

            fn ShowGeneric[T fmt.Stringer](v T) string {
                return fmt.Sprintf("gen=%v", v)
            }

            fn ShowDynamic(s fmt.Stringer) string {
                return fmt.Sprintf("dyn=%v", s)
            }

            fn Run() int {
                defer fmt.Println("deferred")
                fmt.Print("A", 1, true)
                fmt.Println()
                p := Point{x: 3, y: 4}
                b := Boxed{tag: "ok"}
                var u uint = 42
                var small i32 = -7
                var f f64 = 1.5
                fmt.Println("vals:", p, &b, u, small, f, false)
                s1 := fmt.Sprintf("100%% %s=%d/%v/%t/%f", "k", 9, p, true, 2.25)
                s2 := fmt.Sprintf("%s+%s", []string{"x", "y"})
                s3 := ShowGeneric(p)
                s4 := ShowDynamic(p)
                fmt.Println(s1)
                fmt.Println(s2, s3, s4)
                return 1
            }
        "#
    );

    let (ret, stdout) = mink_rt::capture_stdout_during(|| prog.call_i64("Run"));
    assert_eq!(ret, 1);
    assert_eq!(
        stdout,
        concat!(
            "A1true\n",
            "vals: (3,4) [ok] 42 -7 1.5 false\n",
            "100% k=9/(3,4)/true/2.25\n",
            "x+y gen=(3,4) dyn=(3,4)\n",
            "deferred\n",
        )
    );
}

#[test]
fn exec_std_time_now_sleep_and_select_after_timeout() {
    let prog = jit!(
        r#"
            package main

            import "std/time"

            fn TestNowAndConsts() int {
                t := time.Now()
                if t > 1700000000000 && time.Millisecond == 1 && time.Second == 1000 && time.Minute == 60000 {
                    return 1
                }
                return 0
            }

            fn TestSleepAndSince() int {
                start := time.Now()
                time.Sleep(15)
                elapsed := time.Since(start)
                if elapsed >= 10 {
                    return 1
                }
                return 0
            }

            fn TestSelectTimeoutWithGc() int {
                never := make(chan int)
                timer := time.After(20)
                gc()
                gc()
                fired := 0
                select {
                    v := <-never => {
                        match v {
                            Some(n) => { fired = n }
                            None => { fired = -1 }
                        }
                    }
                    ts := <-timer => {
                        match ts {
                            Some(t) => {
                                if t > 1700000000000 {
                                    fired = 42
                                }
                            }
                            None => {}
                        }
                    }
                }
                return fired
            }
        "#
    );

    assert_eq!(prog.call_i64("TestNowAndConsts"), 1);
    assert_eq!(prog.call_i64("TestSleepAndSince"), 1);
    assert_eq!(prog.call_i64("TestSelectTimeoutWithGc"), 42);
}

#[test]
fn exec_std_sync_mutex_and_waitgroup() {
    let prog = jit!(
        r#"
            package main

            import "std/sync"

            type Counter struct {
                mu sync.Mutex
                n  int
            }

            fn Worker(c *Counter, wg *sync.WaitGroup, iters int) {
                defer wg.Done()
                for i := 0; i < iters; i += 1 {
                    c.mu.Lock()
                    c.n += 1
                    c.mu.Unlock()
                }
            }

            fn TestMutexAndWaitGroup() int {
                c := Counter{mu: sync.NewMutex(), n: 0}
                wg := sync.NewWaitGroup()
                for g := 0; g < 8; g += 1 {
                    wg.Add(1)
                    go Worker(&c, &wg, 50)
                }
                wg.Wait()
                return c.n
            }
        "#
    );

    assert_eq!(prog.call_i64("TestMutexAndWaitGroup"), 400);
}

#[test]
fn exec_std_os_and_io_args_env_files_and_streams() {
    let tmp_path = unique_temp_path("file_io.txt");
    let tmp_str = tmp_path.to_string_lossy().replace('\\', "\\\\");
    let missing_path = unique_temp_path("does_not_exist.txt");
    let missing_str = missing_path.to_string_lossy().replace('\\', "\\\\");

    let src = format!(
        r#"
            package main

            import "std/fmt"
            import "std/io"
            import "std/os"
            import "std/strings"

            fn TestOsAndIo() int {{
                args := os.Args()
                if len(args) != 3 || strings.Join(args, "|") != "prog|--flag|value" {{
                    return 1
                }}

                match os.Getenv("PATH") {{
                    Some(v) => {{
                        if len(v) == 0 {{
                            return 2
                        }}
                    }}
                    None => {{ return 3 }}
                }}
                match os.Getenv("__MINK_DEFINITELY_UNSET_999__") {{
                    Some(_) => {{ return 4 }}
                    None => {{}}
                }}

                path := "{tmp_str}"
                match os.WriteFile(path, "hello mink\n") {{
                    Ok(n) => {{
                        if n != 11 {{
                            return 5
                        }}
                    }}
                    Err(_) => {{ return 6 }}
                }}
                match io.ReadFile(path) {{
                    Ok(body) => {{
                        if body != "hello mink\n" {{
                            return 7
                        }}
                    }}
                    Err(_) => {{ return 8 }}
                }}
                match os.Remove(path) {{
                    Ok(_) => {{}}
                    Err(_) => {{ return 9 }}
                }}
                match os.ReadFile("{missing_str}") {{
                    Ok(_) => {{ return 10 }}
                    Err(msg) => {{
                        if len(msg) == 0 {{
                            return 11
                        }}
                    }}
                }}

                sr := io.NewStringReader("streamed-payload")
                sw := io.NewStringWriter()
                match io.ReadAll(&sr) {{
                    Ok(all) => {{
                        match io.WriteString(&sw, all + "!") {{
                            Ok(written) => {{
                                if written != 17 || sw.String() != "streamed-payload!" {{
                                    return 12
                                }}
                            }}
                            Err(_) => {{ return 13 }}
                        }}
                    }}
                    Err(_) => {{ return 14 }}
                }}
                fmt.Println(sw.String())
                return 0
            }}
        "#
    );

    let mut out = mink_driver::check_source("test.mink", &src);
    assert!(
        !out.has_errors(),
        "unexpected errors:\n{}",
        out.render_diagnostics_plain()
    );
    let prog = out.compile_jit().expect("JIT compilation failed");

    mink_rt::set_program_args(vec![
        "prog".to_owned(),
        "--flag".to_owned(),
        "value".to_owned(),
    ]);
    let (code, stdout) = mink_rt::capture_stdout_during(|| prog.call_i64("TestOsAndIo"));
    mink_rt::clear_program_args();
    let _ = std::fs::remove_file(&tmp_path);

    assert_eq!(code, 0);
    assert_eq!(stdout, "streamed-payload!\n");
}

#[test]
fn exec_std_strings_operations() {
    let prog = jit!(
        r#"
            package main

            import "std/strings"

            fn TestStrings() int {
                parts := strings.Split("alpha,beta,gamma", ",")
                if len(parts) != 3 || parts[0] != "alpha" || parts[1] != "beta" || parts[2] != "gamma" {
                    return 1
                }
                if strings.Join(parts, ":") != "alpha:beta:gamma" {
                    return 2
                }
                chars := strings.Split("abc", "")
                if len(chars) != 3 || strings.Join(chars, "-") != "a-b-c" {
                    return 3
                }
                if !strings.Contains("hello world", "world") || strings.Contains("hello", "xyz") {
                    return 4
                }
                if strings.Index("banana", "nan") != 2 || strings.Index("banana", "zzz") != -1 {
                    return 5
                }
                if !strings.HasPrefix("mink-lang", "mink") || strings.HasPrefix("mink", "mink-lang") {
                    return 6
                }
                if !strings.HasSuffix("mink-lang", "lang") || strings.HasSuffix("lang", "mink-lang") {
                    return 7
                }
                if strings.Trim("  \t\nhello mink \r\n ") != "hello mink" {
                    return 8
                }
                if strings.TrimSpace("   ") != "" {
                    return 9
                }
                if strings.Replace("one-two-one", "one", "1") != "1-two-1" {
                    return 10
                }
                if strings.Repeat("ha", 3) != "hahaha" {
                    return 11
                }
                if strings.ToUpper("Mink 9!") != "MINK 9!" || strings.ToLower("MiNk 9!") != "mink 9!" {
                    return 12
                }
                return 0
            }
        "#
    );

    assert_eq!(prog.call_i64("TestStrings"), 0);
}

#[test]
fn exec_run_main_entry_point_and_program_args() {
    let mut out = mink_driver::check_source(
        "app.mink",
        r#"
            package main

            import "std/fmt"
            import "std/os"
            import "std/strings"

            fn main() int {
                args := os.Args()
                fmt.Println("run:", strings.Join(args, ","))
                return len(args)
            }
        "#,
    );
    assert!(
        !out.has_errors(),
        "unexpected errors:\n{}",
        out.render_diagnostics_plain()
    );

    let (res, stdout) = mink_rt::capture_stdout_during(|| {
        out.run_main(vec![
            "app.mink".to_owned(),
            "hello".to_owned(),
            "world".to_owned(),
        ])
    });
    assert_eq!(res.expect("run_main failed"), 3);
    assert_eq!(stdout, "run: app.mink,hello,world\n");
}

#[test]
fn aot_links_standalone_elf_executable_with_std() {
    let obj_bytes = compile_aot_object!(
        r#"
            package main

            import "std/fmt"
            import "std/os"
            import "std/strings"
            import "std/sync"
            import "std/time"

            fn main() {
                mu := sync.NewMutex()
                mu.Lock()
                args := os.Args()
                joined := strings.Join(args, " ")
                mu.Unlock()
                fmt.Println("standalone", time.Now(), joined)
            }
        "#
    );
    assert!(obj_bytes.len() > 256);

    let rt_lib = mink_codegen::find_runtime_staticlib()
        .expect("libmink_rt.a should exist; build with `cargo build -p mink-rt`");
    let exe_path = unique_temp_path("standalone_bin");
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
