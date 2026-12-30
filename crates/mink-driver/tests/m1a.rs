use std::collections::HashSet;
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use mink_ast::{TypeId, TypeKind};
use mink_sema::{TyId, TyKind, TypeResolution};
use mink_test_support::{compile_aot_object_packages, jit_packages, snapshot_diag_packages};

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(label: &str) -> Self {
        let n = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let path =
            std::env::temp_dir().join(format!("mink_m1a_{}_{}_{}", std::process::id(), label, n));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("failed to create temp test directory");
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }

    fn write(&self, rel: &str, contents: &str) -> PathBuf {
        let full = self.path.join(rel);
        if let Some(parent) = full.parent() {
            fs::create_dir_all(parent).expect("failed to create parent directory");
        }
        fs::write(&full, contents).expect("failed to write temp test file");
        full
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

// ============================================================================
// 1. Per-file import scoping (mink-sema + mink-macro + Ast expansion origins)
// ============================================================================

#[test]
fn exec_per_file_imports_shared_across_sibling_files() {
    let jit = jit_packages!([
        "helper/helper.mink" => r#"
            package helper

            fn Base() int {
                return 10
            }
        "#,
        "pkg/p1.mink" => r#"
            package pkg

            import "std/strings"
            import h "helper"

            fn Part1() int {
                parts := strings.Split("a,b,c", ",")
                return h.Base() + len(parts)
            }
        "#,
        "pkg/p2.mink" => r#"
            package pkg

            import "std/strings"
            import h "helper"

            fn Part2() int {
                joined := strings.Join(strings.Split("x-y", "-"), "::")
                return Part1() + h.Base() + len(joined)
            }
        "#,
        "a.mink" => r#"
            package main

            import "std/strings"
            import "helper"
            import "pkg"

            fn FromA() int {
                parts := strings.Split("1:2", ":")
                return helper.Base() + len(parts) + pkg.Part2()
            }
        "#,
        "b.mink" => r#"
            package main

            import "std/strings"
            import "helper"

            fn Run() int {
                s := strings.Join(strings.Split("p,q", ","), "+")
                return FromA() + helper.Base() + len(s)
            }
        "#,
    ]);

    // Part1: 10 + 3 = 13
    // Part2: 13 + 10 + len("x::y") (4) = 27
    // FromA: 10 + 2 + 27 = 39
    // Run:   39 + 10 + len("p+q") (3) = 52
    assert_eq!(jit.call_i64("Run"), 52);
}

#[test]
fn exec_per_file_imports_same_alias_different_targets() {
    let jit = jit_packages!([
        "alpha/alpha.mink" => r#"
            package alpha

            fn Val() int {
                return 100
            }
        "#,
        "beta/beta.mink" => r#"
            package beta

            fn Val() int {
                return 7
            }
        "#,
        "a.mink" => r#"
            package main

            import x "alpha"

            fn FromA() int {
                return x.Val()
            }
        "#,
        "b.mink" => r#"
            package main

            import x "beta"

            fn Run() int {
                return FromA() + x.Val()
            }
        "#,
    ]);

    assert_eq!(jit.call_i64("Run"), 107);
}

#[test]
fn diag_duplicate_import_in_same_file() {
    snapshot_diag_packages!(
        "diag_duplicate_import_in_same_file",
        [
            "alpha/alpha.mink" => r#"
                package alpha

                fn Val() int { return 1 }
            "#,
            "beta/beta.mink" => r#"
                package beta

                fn Val() int { return 2 }
            "#,
            "main.mink" => r#"
                package main

                import "alpha"
                import "alpha"
                import alpha "beta"

                fn Run() int {
                    return alpha.Val()
                }
            "#,
        ]
    );
}

#[test]
fn diag_import_does_not_leak_to_sibling_file() {
    snapshot_diag_packages!(
        "diag_import_does_not_leak_to_sibling_file",
        [
            "helper/helper.mink" => r#"
                package helper

                const Magic int = 42

                type Box struct {
                    V int
                }

                type Wrap[T] struct {
                    Item T
                }

                type Flag enum {
                    On
                    Off
                }

                type Show interface {
                    fn Code(self) int
                }

                fn Val() int {
                    return 9
                }
            "#,
            "a.mink" => r#"
                package main

                import "helper"

                fn OkFlag() helper.Flag {
                    return helper.Flag.On
                }
            "#,
            "b.mink" => r#"
                package main

                type Local struct {
                    x int
                }

                impl helper.Show for Local {
                    fn Code(self) int { return self.x }
                }

                fn Leak(b helper.Box, w helper.Wrap[int]) int {
                    c := helper.Box{V: helper.Magic}
                    f := OkFlag()
                    m := 0
                    match f {
                        helper.Flag.On => { m = 1 }
                        _ => { m = 0 }
                    }
                    return helper.Val() + b.V + w.Item + c.V + m
                }
            "#,
        ]
    );
}

#[test]
fn exec_per_file_imports_in_macros_and_derives() {
    let jit = jit_packages!([
        "api/api.mink" => r#"
            package api

            type Copyable interface {
                fn Tag(self) int
            }
        "#,
        "mac/mac.mink" => r#"
            package mac

            macro Inner() Ast {
                return ast_parse_expr("21")
            }

            macro Outer() Ast {
                return ast_parse_expr("m.Inner!() + len(fmt.Sprintf(\"%d\", 100))")
            }

            #[derive_macro]
            macro AddStringer(item Ast) Ast {
                name := ast_name(item)
                src := "impl fmt.Stringer for " + name + " { fn String(self) string { return fmt.Sprintf(\"item:%d\", self.v) } }"
                return ast_parse_decls(src)
            }
        "#,
        "a.mink" => r#"
            package main

            import "std/fmt"
            import "api"
            import m "mac"

            type Num struct {
                n int
            }

            impl api.Copyable for Num {
                fn Tag(self) int { return self.n }
            }

            impl Num {
                fn Clone(self) Num { return Num{n: self.n} }
            }

            #[derive(Clone)]
            type Wrap[T api.Copyable] struct {
                inner T
            }

            #[derive(m.AddStringer)]
            type Item struct {
                v int
            }

            fn RunA() int {
                w := Wrap[Num]{inner: Num{n: 5}}
                w2 := w.Clone()
                it := Item{v: 7}
                s := fmt.Sprintf("%v", it)
                return w2.inner.Tag() + len(s) + m.Outer!()
            }
        "#,
        "b.mink" => r#"
            package main

            fn Run() int {
                return RunA()
            }
        "#,
    ]);

    // w2.inner.Tag() (5) + len("item:7") (6) + (21 + len("100") (3)) = 35
    assert_eq!(jit.call_i64("Run"), 35);
}

#[test]
fn exec_per_file_macro_imports_same_alias_and_isolation() {
    // Sibling files using the same alias `m` for two different macro packages resolve
    // independently without overwriting each other.
    let jit = jit_packages!([
        "a/mac/mac.mink" => r#"
            package mac

            macro Tag() Ast {
                return ast_parse_expr("1000")
            }
        "#,
        "b/mac/mac.mink" => r#"
            package mac

            macro Tag() Ast {
                return ast_parse_expr("23")
            }
        "#,
        "a.mink" => r#"
            package main

            import m "a/mac"

            fn FromA() int {
                return m.Tag!()
            }
        "#,
        "b.mink" => r#"
            package main

            import m "b/mac"

            fn Run() int {
                return FromA() + m.Tag!()
            }
        "#,
    ]);
    assert_eq!(jit.call_i64("Run"), 1023);

    // Macro alias imported only in `a.mink` must NOT leak into sibling `b.mink`.
    let out = mink_driver::check_packages(&[
        (
            "mac/mac.mink",
            "package mac\nmacro Tag() Ast { return ast_parse_expr(\"1\") }\n",
        ),
        (
            "a.mink",
            "package main\nimport m \"mac\"\nfn A() int { return m.Tag!() }\n",
        ),
        ("b.mink", "package main\nfn B() int { return m.Tag!() }\n"),
    ]);
    assert!(out.has_errors());
    assert!(
        out.diagnostics
            .iter()
            .any(|d| d.code.as_deref() == Some("E0260")),
        "expected E0260 for non-imported macro alias in sibling file, got:\n{}",
        out.render_diagnostics_plain()
    );
}

// ============================================================================
// 2. Injective import_path-qualified link_name mangling
// ============================================================================

#[test]
fn exec_colliding_short_package_names_jit() {
    let jit = jit_packages!([
        "a/util/util.mink" => r#"
            package util

            type Widget struct {
                X int
            }

            impl Widget {
                fn Get(self) int { return self.X + 10 }
            }

            type Talker interface {
                fn Base(self) int
                fn Speak(self) int { return self.Base() + 1 }
            }

            impl Talker for Widget {
                fn Base(self) int { return self.X }
            }

            fn Val() int { return 100 }

            fn ClosureVal(k int) int {
                f := fn(n int) int { return n + k + 1 }
                return f(5)
            }
        "#,
        "b/util/util.mink" => r#"
            package util

            type Widget struct {
                X int
            }

            impl Widget {
                fn Get(self) int { return self.X + 20 }
            }

            type Talker interface {
                fn Base(self) int
                fn Speak(self) int { return self.Base() + 2 }
            }

            impl Talker for Widget {
                fn Base(self) int { return self.X * 2 }
            }

            fn Val() int { return 200 }

            fn ClosureVal(k int) int {
                f := fn(n int) int { return n + k + 2 }
                return f(5)
            }
        "#,
        "a_b/c/c.mink" => r#"
            package c

            fn Tag() int { return 1000 }
        "#,
        "a/b_c/c.mink" => r#"
            package c

            fn Tag() int { return 2000 }
        "#,
        "util/util.mink" => r#"
            package util

            fn Val() int { return 300 }
        "#,
        "user/strings/strings.mink" => r#"
            package strings

            fn LenTag() int { return 400 }
        "#,
        "main.mink" => r#"
            package main

            import "std/strings"
            import ustr "user/strings"
            import au "a/util"
            import bu "b/util"
            import ru "util"
            import c1 "a_b/c"
            import c2 "a/b_c"

            type util struct {
                n int
            }

            impl util {
                fn Val(self) int { return self.n }
            }

            fn Id[T](x T) T { return x }

            fn Run() int {
                aw := Id[au.Widget](au.Widget{X: 3})
                bw := Id[bu.Widget](bu.Widget{X: 3})
                var at au.Talker = aw
                var bt bu.Talker = bw
                loc := util{n: 4}
                parts := strings.Split("a,b", ",")
                return au.Val() +
                    bu.Val() +
                    ru.Val() +
                    loc.Val() +
                    aw.Get() +
                    bw.Get() +
                    at.Speak() +
                    bt.Speak() +
                    au.ClosureVal(1) +
                    bu.ClosureVal(1) +
                    c1.Tag() +
                    c2.Tag() +
                    ustr.LenTag() +
                    len(parts)
            }
        "#,
    ]);

    // 100 + 200 + 300 + 4 + 13 + 23 + (3+1=4) + (6+2=8) + 7 + 8 + 1000 + 2000 + 400 + 2 = 4069
    assert_eq!(jit.call_i64("Run"), 4069);
}

#[test]
fn exec_colliding_short_package_names_macros() {
    let jit = jit_packages!([
        "a/mac/mac.mink" => r#"
            package mac

            macro Tag() Ast {
                return ast_parse_expr("111")
            }
        "#,
        "b/mac/mac.mink" => r#"
            package mac

            macro Tag() Ast {
                return ast_parse_expr("222")
            }
        "#,
        "main.mink" => r#"
            package main

            import m1 "a/mac"
            import m2 "b/mac"

            fn Run() int {
                return m1.Tag!() + m2.Tag!()
            }
        "#,
    ]);

    assert_eq!(jit.call_i64("Run"), 333);
}

#[test]
fn aot_links_colliding_short_package_names() {
    let obj_bytes = compile_aot_object_packages!([
        "a/util/util.mink" => r#"
            package util

            type Widget struct { V int }
            impl Widget { fn Get(self) int { return self.V + 1 } }
            fn Val() int { return 10 }
        "#,
        "b/util/util.mink" => r#"
            package util

            type Widget struct { V int }
            impl Widget { fn Get(self) int { return self.V + 2 } }
            fn Val() int { return 20 }
        "#,
        "a_b/c/c.mink" => r#"
            package c

            fn Tag() int { return 30 }
        "#,
        "a/b_c/c.mink" => r#"
            package c

            fn Tag() int { return 40 }
        "#,
        "main.mink" => r#"
            package main

            import "std/fmt"
            import au "a/util"
            import bu "b/util"
            import c1 "a_b/c"
            import c2 "a/b_c"

            fn main() {
                a := au.Widget{V: 1}
                b := bu.Widget{V: 2}
                total := au.Val() + bu.Val() + a.Get() + b.Get() + c1.Tag() + c2.Tag()
                fmt.Println("sum", total)
            }
        "#,
    ]);
    assert!(obj_bytes.len() > 256);

    let rt_lib = mink_codegen::find_runtime_staticlib()
        .expect("libmink_rt.a should exist; build with `cargo build -p mink-rt`");
    let tmp = TempDir::new("aot_colliding");
    let exe_path = tmp.path().join("colliding_bin");
    let link_res = mink_codegen::link_executable(&obj_bytes, &exe_path, &rt_lib);
    assert!(
        link_res.is_ok(),
        "linking colliding packages executable failed: {:?}",
        link_res.err()
    );

    let bytes = fs::read(&exe_path).expect("linked executable should exist on disk");
    let mode = fs::metadata(&exe_path)
        .expect("metadata")
        .permissions()
        .mode();

    assert!(bytes.starts_with(b"\x7fELF"), "expected ELF header");
    assert_ne!(mode & 0o111, 0, "expected executable permission bits");
}

#[test]
fn typed_functions_have_unique_link_names_across_colliding_pkgs() {
    let out = mink_driver::check_packages(&[
        (
            "a/util/util.mink",
            "package util\nfn Val() int { return 1 }\n",
        ),
        (
            "b/util/util.mink",
            "package util\nfn Val() int { return 2 }\n",
        ),
        ("a_b/c/c.mink", "package c\nfn Tag() int { return 3 }\n"),
        ("a/b_c/c.mink", "package c\nfn Tag() int { return 4 }\n"),
        (
            "main.mink",
            "package main\nimport au \"a/util\"\nimport bu \"b/util\"\nimport c1 \"a_b/c\"\nimport c2 \"a/b_c\"\nfn Run() int { return au.Val() + bu.Val() + c1.Tag() + c2.Tag() }\n",
        ),
    ]);
    assert!(
        !out.has_errors(),
        "unexpected errors:\n{}",
        out.render_diagnostics_plain()
    );

    let typed = out.typed.as_ref().expect("typed package missing");
    let mut seen = HashSet::new();
    for sig in &typed.functions {
        assert!(
            seen.insert(sig.link_name.as_str()),
            "duplicate link_name `{}` in typed.functions",
            sig.link_name
        );
    }
    assert!(seen.contains("__pkg_a_Sutil__Val"));
    assert!(seen.contains("__pkg_b_Sutil__Val"));
    assert!(seen.contains("__pkg_a_Ub_Sc__Tag"));
    assert!(seen.contains("__pkg_a_Sb_Uc__Tag"));
    assert!(seen.contains("Run"));
}

// ============================================================================
// 3. include_tests: bool filtering in collect_mink_files & check_path
// ============================================================================

#[test]
fn collect_mink_files_filters_test_files_deterministically() {
    let tmp = TempDir::new("collect_filter");
    tmp.write("main.mink", "package main\n");
    tmp.write("helper.mink", "package main\n");
    tmp.write("test.mink", "package main\n");
    tmp.write("main_test.mink", "package main_test\n");
    tmp.write("_test.mink", "package main_test\n");
    tmp.write("README.md", "# ignore\n");
    fs::create_dir_all(tmp.path().join("nested_test.mink")).expect("mkdir");

    let non_test: Vec<String> = mink_driver::collect_mink_files(tmp.path(), false)
        .expect("collect non-test")
        .into_iter()
        .map(|p| p.file_name().unwrap().to_string_lossy().into_owned())
        .collect();
    assert_eq!(non_test, vec!["helper.mink", "main.mink", "test.mink"]);

    let all: Vec<String> = mink_driver::collect_mink_files(tmp.path(), true)
        .expect("collect all")
        .into_iter()
        .map(|p| p.file_name().unwrap().to_string_lossy().into_owned())
        .collect();
    assert_eq!(
        all,
        vec![
            "_test.mink",
            "helper.mink",
            "main.mink",
            "main_test.mink",
            "test.mink"
        ]
    );
}

#[test]
fn check_path_excludes_test_files_in_root_and_imported_pkgs() {
    let tmp = TempDir::new("exclude_tests");
    tmp.write(
        "main.mink",
        "package main\nimport \"dep\"\nfn Run() int { return dep.Answer() }\n",
    );
    // Deliberately different package name + broken syntax in *_test.mink files:
    // if not excluded, parsing would emit E0115 or parse errors.
    tmp.write(
        "main_test.mink",
        "package main_test\nfn TestBroken() { @@@ }\n",
    );
    tmp.write("_test.mink", "this is not valid mink syntax @@@\n");
    tmp.write(
        "dep/dep.mink",
        "package dep\nfn Answer() int { return 42 }\n",
    );
    tmp.write("dep/dep_test.mink", "package dep_test\n@@@ invalid @@@\n");

    let mut out = mink_driver::check_path(tmp.path());
    assert!(
        !out.has_errors(),
        "unexpected errors when *_test.mink files should be excluded:\n{}",
        out.render_diagnostics_plain()
    );
    let jit = out.compile_jit().expect("JIT compile failed");
    assert_eq!(jit.call_i64("Run"), 42);
}

#[test]
fn check_path_explicit_single_test_file_still_loads() {
    let tmp = TempDir::new("explicit_test_file");
    let test_file = tmp.write(
        "solo_test.mink",
        "package main\nimport \"dep\"\nfn Run() int { return dep.Val() + 1 }\n",
    );
    tmp.write("dep/dep.mink", "package dep\nfn Val() int { return 77 }\n");
    // Imported package's *_test.mink must still be excluded!
    tmp.write("dep/dep_test.mink", "package dep_test\n@@@ invalid @@@\n");

    let mut out = mink_driver::check_path(&test_file);
    assert!(
        !out.has_errors(),
        "explicit single *_test.mink file should compile:\n{}",
        out.render_diagnostics_plain()
    );
    let jit = out.compile_jit().expect("JIT compile failed");
    assert_eq!(jit.call_i64("Run"), 78);
}

#[test]
fn check_path_only_test_files_and_empty_dir_diagnostics() {
    // 1. Directory containing ONLY *_test.mink files -> helpful E0001
    let only_tests = TempDir::new("only_tests");
    only_tests.write("a_test.mink", "package main\nfn TestA() {}\n");
    let out1 = mink_driver::check_path(only_tests.path());
    assert!(out1.has_errors());
    let diag1 = out1.diagnostics.iter().next().expect("expected diagnostic");
    assert_eq!(diag1.code.as_deref(), Some("E0001"));
    assert!(
        diag1.message.contains("no non-test") && diag1.message.contains("*_test.mink"),
        "unexpected test-only dir message: {}",
        diag1.message
    );
    assert!(diag1.help.is_some(), "expected help text for test-only dir");

    // 2. Truly empty directory -> E0001
    let empty = TempDir::new("empty_dir");
    let out2 = mink_driver::check_path(empty.path());
    assert!(out2.has_errors());
    let diag2 = out2.diagnostics.iter().next().expect("expected diagnostic");
    assert_eq!(diag2.code.as_deref(), Some("E0001"));
    assert!(
        diag2.message.contains("contains no `.mink` source files"),
        "unexpected empty dir message: {}",
        diag2.message
    );

    // 3. Importing a local package directory that contains ONLY *_test.mink -> E0260
    let imp_test_only = TempDir::new("import_test_only");
    imp_test_only.write(
        "main.mink",
        "package main\nimport \"ghost\"\nfn main() {}\n",
    );
    imp_test_only.write("ghost/ghost_test.mink", "package ghost\nfn TestOnly() {}\n");
    let out3 = mink_driver::check_path(imp_test_only.path());
    assert!(out3.has_errors());
    assert!(
        out3.diagnostics
            .iter()
            .any(|d| d.code.as_deref() == Some("E0260")),
        "expected E0260 when imported dir has only *_test.mink, got:\n{}",
        out3.render_diagnostics_plain()
    );
}

#[test]
fn check_packages_in_memory_keeps_explicit_test_files() {
    let jit = jit_packages!([
        "main.mink" => r#"
            package main

            fn helper() int { return 12 }
        "#,
        "main_test.mink" => r#"
            package main

            fn RunTest() int { return helper() + 30 }
        "#,
    ]);

    assert_eq!(jit.call_i64("RunTest"), 42);
}

// ============================================================================
// 4. Multi-file lookup_std_package integration across all embedded std/* pkgs
// ============================================================================

#[test]
fn exec_all_embedded_std_packages_including_transitive_io() {
    let jit = jit_packages!([
        "main.mink" => r#"
            package main

            import "std/fmt"
            import "std/io"
            import "std/os"
            import "std/strings"
            import "std/sync"
            import "std/time"

            fn Run() int {
                mu := sync.NewMutex()
                mu.Lock()
                parts := strings.Split(fmt.Sprintf("%d,%d", 1, 2), ",")
                t := time.Now()
                args := os.Args()
                sr := io.NewStringReader("ok")
                read_res := io.ReadAll(&sr)
                mu.Unlock()
                extra := 0
                match read_res {
                    Ok(s) => { extra = len(s) }
                    Err(_) => {}
                }
                if t >= 0 && len(args) >= 0 {
                    return len(parts) + extra
                }
                return 0
            }
        "#,
    ]);

    assert_eq!(jit.call_i64("Run"), 4);
}

// ============================================================================
// 5. TypedPackage LSP side-tables (type_resolutions, type_tys, file_imports)
// ============================================================================

#[test]
fn typed_package_retains_type_resolutions_and_file_imports() {
    let out = mink_driver::check_packages(&[
        (
            "dep1/dep.mink",
            r#"
package dep1

type Box struct {
    V int
}

type Pair[T] struct {
    First T
}

type Flag enum {
    On
    Off
}

type Show interface {
    fn Code(self) int
}
"#,
        ),
        (
            "dep2/dep.mink",
            r#"
package dep2

type Marker struct {
    M int
}
"#,
        ),
        (
            "a.mink",
            r#"
package main

import d "dep1"
import only_a "dep2"

type Container interface {
    type Item
    fn Get(self) Self.Item
    fn CloneRef(self) *Self
}

type Holder struct {
    v int
}

impl Container for Holder {
    type Item = int
    fn Get(self) Self.Item { return self.v }
    fn CloneRef(self) *Self { return &self }
}

impl d.Show for Holder {
    fn Code(self) int { return self.v }
}

fn Generic[T d.Show, C Container](
    x T,
    c C,
    item C.Item,
    concrete Holder.Item,
    bx d.Box,
    pr d.Pair[int],
    fl d.Flag,
    sh d.Show,
    m only_a.Marker,
    opt Option[int],
    res Result[int, string],
    sl []int,
    mp map[string]int,
    ch chan int,
    f fn(int) int,
    tup (int, bool),
) int {
    return x.Code() + sh.Code() + bx.V + pr.First + m.M + concrete + len(sl) + len(mp) + f(1)
}
"#,
        ),
        (
            "b.mink",
            r#"
package main

import d "dep2"

fn UseB(m d.Marker) int {
    return m.M
}
"#,
        ),
    ]);

    assert!(
        !out.has_errors(),
        "unexpected errors:\n{}",
        out.render_diagnostics_plain()
    );

    let typed = out.typed.as_ref().expect("typed package missing");
    assert_eq!(typed.type_resolutions.len(), out.ast.types.len());
    assert_eq!(typed.type_tys.len(), out.ast.types.len());

    // Locate FileIds and PkgIds for assertions
    let file_a = out
        .sources
        .files()
        .iter()
        .find(|f| f.name == "a.mink")
        .expect("a.mink missing")
        .id;
    let file_b = out
        .sources
        .files()
        .iter()
        .find(|f| f.name == "b.mink")
        .expect("b.mink missing")
        .id;
    let file_dep1 = out
        .sources
        .files()
        .iter()
        .find(|f| f.name == "dep1/dep.mink")
        .expect("dep1/dep.mink missing")
        .id;
    let dep1_pkg = out
        .ast
        .packages
        .iter()
        .find(|p| p.import_path == "dep1")
        .expect("dep1 pkg missing")
        .id;
    let dep2_pkg = out
        .ast
        .packages
        .iter()
        .find(|p| p.import_path == "dep2")
        .expect("dep2 pkg missing")
        .id;

    // Verify per-file import tables (zero cross-file leakage; same alias `d` -> distinct targets)
    let sym_d = out.interner.lookup("d").expect("symbol `d`");
    let sym_only_a = out.interner.lookup("only_a").expect("symbol `only_a`");
    assert_eq!(typed.lookup_import(&out.ast, file_a, sym_d), Some(dep1_pkg));
    assert_eq!(
        typed.lookup_import(&out.ast, file_a, sym_only_a),
        Some(dep2_pkg)
    );
    assert_eq!(typed.lookup_import(&out.ast, file_b, sym_d), Some(dep2_pkg));
    assert_eq!(typed.lookup_import(&out.ast, file_b, sym_only_a), None);
    assert!(typed.imports_for_file(&out.ast, file_a).is_some());
    assert!(!typed.pkg_imports.is_empty());

    // Verify every single TypeResolution variant is populated accurately across AST TypeIds
    let mut saw_builtin = false;
    let mut saw_struct = false;
    let mut saw_generic_struct = false;
    let mut saw_enum = false;
    let mut saw_interface = false;
    let mut saw_type_param = false;
    let mut saw_self = false;
    let mut saw_assoc_iface = false;
    let mut saw_assoc_impl = false;
    let mut saw_assoc_param = false;
    let mut saw_assoc_concrete = false;
    let mut saw_pkg_dep1 = false;
    let mut saw_pkg_dep2 = false;

    for idx in 0..out.ast.types.len() {
        let tid = TypeId(idx as u32);
        let res = typed.type_resolutions[idx];
        let ty = typed.type_tys[idx];
        let kind = out.ast.type_kind(tid);

        match res {
            Some(TypeResolution::Builtin(bty)) => {
                assert_eq!(bty, ty);
                assert_ne!(ty, TyId::ERROR);
                saw_builtin = true;
            }
            Some(TypeResolution::Struct(sid)) => {
                assert!(matches!(typed.types.kind(ty), TyKind::Struct(s, _) if *s == sid));
                saw_struct = true;
                if matches!(kind, TypeKind::Qualified { .. }) {
                    saw_generic_struct = true;
                }
            }
            Some(TypeResolution::Enum(eid)) => {
                assert!(matches!(typed.types.kind(ty), TyKind::Enum(e, _) if *e == eid));
                saw_enum = true;
            }
            Some(TypeResolution::Newtype(nid)) => {
                assert!(matches!(typed.types.kind(ty), TyKind::Newtype(n, _) if *n == nid));
            }
            Some(TypeResolution::TypeAlias(_)) => {
                assert_ne!(ty, TyId::ERROR);
            }
            Some(TypeResolution::Interface(iid)) => {
                assert!(matches!(typed.types.kind(ty), TyKind::Interface(i) if *i == iid));
                saw_interface = true;
            }
            Some(TypeResolution::TypeParam {
                index,
                name,
                decl_span,
            }) => {
                assert!(
                    matches!(typed.types.kind(ty), TyKind::Param(i, n) if *i == index && *n == name)
                );
                assert!(
                    decl_span.file == file_a || decl_span.file == file_dep1,
                    "unexpected TypeParam decl_span.file: {:?}",
                    decl_span.file
                );
                if decl_span.file == file_a {
                    saw_type_param = true;
                }
            }
            Some(TypeResolution::SelfType(sty)) => {
                assert_eq!(sty, ty);
                assert_ne!(ty, TyId::ERROR);
                saw_self = true;
            }
            Some(TypeResolution::Assoc {
                base,
                interface,
                name,
            }) => {
                assert_eq!(out.interner.resolve(name), "Item");
                assert_eq!(
                    out.interner
                        .resolve(typed.interfaces[interface.index()].name),
                    "Container"
                );
                match typed.types.kind(base) {
                    TyKind::Param(_, sym) if out.interner.resolve(*sym) == "Self" => {
                        saw_assoc_iface = true;
                    }
                    TyKind::Param(_, sym) if out.interner.resolve(*sym) == "C" => {
                        saw_assoc_param = true;
                    }
                    TyKind::Struct(_, _) => {
                        assert_eq!(ty, TyId::INT);
                        if matches!(kind, TypeKind::Assoc { base: b_id, .. } if matches!(out.ast.type_kind(b_id), TypeKind::SelfType))
                        {
                            saw_assoc_impl = true;
                        } else {
                            saw_assoc_concrete = true;
                        }
                    }
                    other => panic!("unexpected assoc base ty: {other:?}"),
                }
            }
            Some(TypeResolution::Package(pid)) => {
                if pid == dep1_pkg {
                    saw_pkg_dep1 = true;
                } else if pid == dep2_pkg {
                    saw_pkg_dep2 = true;
                }
            }
            None => {
                panic!(
                    "expected every semantic TypeId in valid program to resolve, missing at idx={idx}, kind={kind:?}"
                );
            }
        }
    }

    assert!(saw_builtin, "missing TypeResolution::Builtin");
    assert!(saw_struct, "missing TypeResolution::Struct");
    assert!(
        saw_generic_struct,
        "missing qualified generic Struct resolution"
    );
    assert!(saw_enum, "missing TypeResolution::Enum");
    assert!(saw_interface, "missing TypeResolution::Interface");
    assert!(saw_type_param, "missing TypeResolution::TypeParam");
    assert!(saw_self, "missing TypeResolution::SelfType");
    assert!(
        saw_assoc_iface,
        "missing interface Self.Item Assoc resolution"
    );
    assert!(saw_assoc_impl, "missing impl Self.Item Assoc resolution");
    assert!(saw_assoc_param, "missing bounded C.Item Assoc resolution");
    assert!(
        saw_assoc_concrete,
        "missing concrete Holder.Item Assoc resolution"
    );
    assert!(saw_pkg_dep1, "missing TypeResolution::Package(dep1)");
    assert!(saw_pkg_dep2, "missing TypeResolution::Package(dep2)");
}

// ============================================================================
// 6. Regression tests for M1a verifier defects (D1, D2, D3, D4)
// ============================================================================

#[test]
fn exec_and_aot_d1_colliding_interface_impl_methods_and_inherent_method() {
    let jit = jit_packages!([
        "a/api/api.mink" => r#"
            package api

            type Show interface {
                fn Render(self) int
            }
        "#,
        "b/api/api.mink" => r#"
            package api

            type Show interface {
                fn Render(self) int
            }
        "#,
        "main.mink" => r#"
            package main

            import a_api "a/api"
            import b_api "b/api"

            type Show1 interface {
                fn Render(self) int
            }

            type Show2 interface {
                fn Render(self) int
            }

            type Thing struct {
                V int
            }

            impl Thing {
                fn Render(self) int {
                    return self.V + 1
                }
            }

            impl a_api.Show for Thing {
                fn Render(self) int {
                    return self.V + 100
                }
            }

            impl b_api.Show for Thing {
                fn Render(self) int {
                    return self.V + 200
                }
            }

            impl Show1 for Thing {
                fn Render(self) int {
                    return self.V + 300
                }
            }

            impl Show2 for Thing {
                fn Render(self) int {
                    return self.V + 400
                }
            }

            // Separator-boundary collision check (`__` inside user names)
            type A__B interface {
                fn C(self) int
            }
            type D struct {
                V int
            }
            impl A__B for D {
                fn C(self) int {
                    return self.V + 10
                }
            }

            type A interface {
                fn C(self) int
            }
            type B__D struct {
                V int
            }
            impl A for B__D {
                fn C(self) int {
                    return self.V + 20
                }
            }

            // Root top-level function literally colliding with `__impl_` prefix
            fn __impl_Show1__Thing__Render() int {
                return 50
            }

            fn Run() int {
                t := Thing{V: 5}
                var s1 a_api.Show = t
                var s2 b_api.Show = t
                var r1 Show1 = t
                var r2 Show2 = t
                var x1 A__B = D{V: 2}
                var x2 A = B__D{V: 3}
                return t.Render() + s1.Render() + s2.Render() + r1.Render() + r2.Render() + x1.C() + x2.C() + __impl_Show1__Thing__Render()
            }
        "#,
    ]);

    // (5+1) + (5+100) + (5+200) + (5+300) + (5+400) + (2+10) + (3+20) + 50 = 1111
    assert_eq!(jit.call_i64("Run"), 1111);

    let obj = compile_aot_object_packages!([
        "a/api/api.mink" => r#"
            package api

            type Show interface {
                fn Render(self) int
            }
        "#,
        "b/api/api.mink" => r#"
            package api

            type Show interface {
                fn Render(self) int
            }
        "#,
        "main.mink" => r#"
            package main

            import a_api "a/api"
            import b_api "b/api"

            type Show1 interface { fn Render(self) int }
            type Show2 interface { fn Render(self) int }
            type Thing struct { V int }

            impl Thing { fn Render(self) int { return self.V + 1 } }
            impl a_api.Show for Thing { fn Render(self) int { return self.V + 100 } }
            impl b_api.Show for Thing { fn Render(self) int { return self.V + 200 } }
            impl Show1 for Thing { fn Render(self) int { return self.V + 300 } }
            impl Show2 for Thing { fn Render(self) int { return self.V + 400 } }

            type A__B interface { fn C(self) int }
            type D struct { V int }
            impl A__B for D { fn C(self) int { return self.V + 10 } }

            type A interface { fn C(self) int }
            type B__D struct { V int }
            impl A for B__D { fn C(self) int { return self.V + 20 } }

            fn __impl_Show1__Thing__Render() int { return 50 }

            fn main() {
                t := Thing{V: 5}
                var s1 a_api.Show = t
                var s2 b_api.Show = t
                var r1 Show1 = t
                var r2 Show2 = t
                var x1 A__B = D{V: 2}
                var x2 A = B__D{V: 3}
                total := t.Render() + s1.Render() + s2.Render() + r1.Render() + r2.Render() + x1.C() + x2.C() + __impl_Show1__Thing__Render()
                if total != 1111 { panic("bad d1") }
            }
        "#,
    ]);
    assert!(obj.len() > 256);

    let rt_lib = mink_codegen::find_runtime_staticlib()
        .expect("libmink_rt.a should exist; build with `cargo build -p mink-rt`");
    let tmp = TempDir::new("aot_d1_impls");
    let exe_path = tmp.path().join("d1_impls_bin");
    mink_codegen::link_executable(&obj, &exe_path, &rt_lib)
        .expect("linking D1 colliding impls binary should succeed");
    assert!(fs::read(&exe_path).expect("exe").starts_with(b"\x7fELF"));
}

#[test]
fn exec_and_aot_d1_colliding_interface_impls_in_sibling_files() {
    let jit = jit_packages!([
        "a/api/api.mink" => r#"
            package api

            type Show interface {
                fn Render(self) int
            }
        "#,
        "b/api/api.mink" => r#"
            package api

            type Show interface {
                fn Render(self) int
            }
        "#,
        "thing.mink" => r#"
            package main

            type Thing struct {
                V int
            }
        "#,
        "a.mink" => r#"
            package main

            import api "a/api"

            impl api.Show for Thing {
                fn Render(self) int {
                    return self.V + 10
                }
            }

            fn CallA(t Thing) int {
                var s api.Show = t
                return s.Render()
            }
        "#,
        "b.mink" => r#"
            package main

            import api "b/api"

            impl api.Show for Thing {
                fn Render(self) int {
                    return self.V + 20
                }
            }

            fn CallB(t Thing) int {
                var s api.Show = t
                return s.Render()
            }
        "#,
        "main.mink" => r#"
            package main

            fn Run() int {
                t := Thing{V: 5}
                return CallA(t) + CallB(t)
            }
        "#,
    ]);

    // (5 + 10) + (5 + 20) = 40
    assert_eq!(jit.call_i64("Run"), 40);

    let obj = compile_aot_object_packages!([
        "a/api/api.mink" => r#"
            package api
            type Show interface { fn Render(self) int }
        "#,
        "b/api/api.mink" => r#"
            package api
            type Show interface { fn Render(self) int }
        "#,
        "thing.mink" => r#"
            package main
            type Thing struct { V int }
        "#,
        "a.mink" => r#"
            package main
            import api "a/api"
            impl api.Show for Thing { fn Render(self) int { return self.V + 10 } }
            fn CallA(t Thing) int { var s api.Show = t; return s.Render() }
        "#,
        "b.mink" => r#"
            package main
            import api "b/api"
            impl api.Show for Thing { fn Render(self) int { return self.V + 20 } }
            fn CallB(t Thing) int { var s api.Show = t; return s.Render() }
        "#,
        "main.mink" => r#"
            package main
            fn main() {
                t := Thing{V: 5}
                total := CallA(t) + CallB(t)
                if total != 40 { panic("bad d1 sibling") }
            }
        "#,
    ]);
    assert!(obj.len() > 256);
}

#[test]
fn exec_and_aot_d2_root_pkg_and_reserved_prefix_collision_immunity() {
    let jit = jit_packages!([
        "util/u.mink" => r#"
            package util

            type Box struct {
                V int
            }

            fn Val() int {
                return 1
            }
        "#,
        "a/api/api.mink" => r#"
            package api

            type Show interface {
                fn Render(self) int
            }
        "#,
        "main.mink" => r#"
            package main

            import ru "util"
            import a_api "a/api"

            type pkg_util__Box struct { V int }
            type __pkg_util__Box struct { V int }
            type __r___pkg_util__Box struct { V int }

            fn __pkg_util__Val() int { return 2 }
            fn __r___pkg_util__Val() int { return 3 }

            type pkg_a_Sapi__Show interface { fn Render(self) int }
            type __pkg_a_Sapi__Show interface { fn Render(self) int }
            type __r___pkg_a_Sapi__Show interface { fn Render(self) int }

            type Thing struct { V int }

            impl a_api.Show for Thing { fn Render(self) int { return self.V + 10 } }
            impl pkg_a_Sapi__Show for Thing { fn Render(self) int { return self.V + 20 } }
            impl __pkg_a_Sapi__Show for Thing { fn Render(self) int { return self.V + 30 } }
            impl __r___pkg_a_Sapi__Show for Thing { fn Render(self) int { return self.V + 40 } }

            fn Id[T](x T) T {
                return x
            }

            fn Run() int {
                b1 := Id[ru.Box](ru.Box{V: 100})
                b2 := Id[pkg_util__Box](pkg_util__Box{V: 200})
                b3 := Id[__pkg_util__Box](__pkg_util__Box{V: 300})
                b4 := Id[__r___pkg_util__Box](__r___pkg_util__Box{V: 400})
                t := Thing{V: 1}
                var s1 a_api.Show = t
                var s2 pkg_a_Sapi__Show = t
                var s3 __pkg_a_Sapi__Show = t
                var s4 __r___pkg_a_Sapi__Show = t
                return b1.V + b2.V + b3.V + b4.V +
                    s1.Render() + s2.Render() + s3.Render() + s4.Render() +
                    ru.Val() + __pkg_util__Val() + __r___pkg_util__Val()
            }
        "#,
    ]);

    // (100+200+300+400) + (11+21+31+41) + (1+2+3) = 1000 + 104 + 6 = 1110
    assert_eq!(jit.call_i64("Run"), 1110);

    let obj = compile_aot_object_packages!([
        "util/u.mink" => r#"
            package util
            type Box struct { V int }
            fn Val() int { return 1 }
        "#,
        "a/api/api.mink" => r#"
            package api
            type Show interface { fn Render(self) int }
        "#,
        "main.mink" => r#"
            package main

            import ru "util"
            import a_api "a/api"

            type pkg_util__Box struct { V int }
            type __pkg_util__Box struct { V int }
            type __r___pkg_util__Box struct { V int }

            fn __pkg_util__Val() int { return 2 }
            fn __r___pkg_util__Val() int { return 3 }

            type pkg_a_Sapi__Show interface { fn Render(self) int }
            type __pkg_a_Sapi__Show interface { fn Render(self) int }
            type __r___pkg_a_Sapi__Show interface { fn Render(self) int }

            type Thing struct { V int }
            impl a_api.Show for Thing { fn Render(self) int { return self.V + 10 } }
            impl pkg_a_Sapi__Show for Thing { fn Render(self) int { return self.V + 20 } }
            impl __pkg_a_Sapi__Show for Thing { fn Render(self) int { return self.V + 30 } }
            impl __r___pkg_a_Sapi__Show for Thing { fn Render(self) int { return self.V + 40 } }

            fn Id[T](x T) T { return x }

            fn main() {
                b1 := Id[ru.Box](ru.Box{V: 100})
                b2 := Id[pkg_util__Box](pkg_util__Box{V: 200})
                b3 := Id[__pkg_util__Box](__pkg_util__Box{V: 300})
                b4 := Id[__r___pkg_util__Box](__r___pkg_util__Box{V: 400})
                t := Thing{V: 1}
                var s1 a_api.Show = t
                var s2 pkg_a_Sapi__Show = t
                var s3 __pkg_a_Sapi__Show = t
                var s4 __r___pkg_a_Sapi__Show = t
                total := b1.V + b2.V + b3.V + b4.V +
                    s1.Render() + s2.Render() + s3.Render() + s4.Render() +
                    ru.Val() + __pkg_util__Val() + __r___pkg_util__Val()
                if total != 1110 { panic("bad d2") }
            }
        "#,
    ]);
    assert!(obj.len() > 256);

    let rt_lib = mink_codegen::find_runtime_staticlib()
        .expect("libmink_rt.a should exist; build with `cargo build -p mink-rt`");
    let tmp = TempDir::new("aot_d2_prefix");
    let exe_path = tmp.path().join("d2_prefix_bin");
    mink_codegen::link_executable(&obj, &exe_path, &rt_lib)
        .expect("linking D2 prefix collision binary should succeed");
    assert!(fs::read(&exe_path).expect("exe").starts_with(b"\x7fELF"));
}

#[test]
fn exec_and_aot_d3_top_level_consts_in_dependency_order() {
    let jit = jit_packages!([
        "leaf/leaf.mink" => r#"
            package leaf

            const Base int = 40
        "#,
        "mid/mid.mink" => r#"
            package mid

            import l "leaf"

            const Plus int = l.Base + 2
        "#,
        "a/util/util.mink" => r#"
            package util

            const C int = 10
        "#,
        "b/util/util.mink" => r#"
            package util

            const C int = 20
        "#,
        "a.mink" => r#"
            package main

            import u "a/util"
            import m "mid"

            const X = u.C + m.Plus
        "#,
        "b.mink" => r#"
            package main

            import u "b/util"

            const Y = u.C

            fn Run() int {
                return X + Y
            }
        "#,
    ]);

    // (10 + 42) + 20 = 72
    assert_eq!(jit.call_i64("Run"), 72);

    let obj = compile_aot_object_packages!([
        "leaf/leaf.mink" => r#"
            package leaf
            const Base int = 40
        "#,
        "mid/mid.mink" => r#"
            package mid
            import l "leaf"
            const Plus int = l.Base + 2
        "#,
        "a/util/util.mink" => r#"
            package util
            const C int = 10
        "#,
        "b/util/util.mink" => r#"
            package util
            const C int = 20
        "#,
        "a.mink" => r#"
            package main
            import u "a/util"
            import m "mid"
            const X = u.C + m.Plus
        "#,
        "b.mink" => r#"
            package main
            import u "b/util"
            const Y = u.C
            fn main() {
                total := X + Y
                if total != 72 { panic("bad d3") }
            }
        "#,
    ]);
    assert!(obj.len() > 256);
}

#[test]
fn exec_and_aot_d4_generic_imported_struct_fields_and_impl_assoc_types() {
    let jit = jit_packages!([
        "dep/dep.mink" => r#"
            package dep

            type T struct {
                Val int
            }

            type Pair[A, B] struct {
                Left A
                Right B
            }

            type Opt[A] enum {
                Just(A)
                Empty
            }

            type Iter interface {
                type Item
                fn First(self) Self.Item
            }

            impl[A, B] Iter for Pair[A, B] {
                type Item = A

                fn First(self) Self.Item {
                    return self.Left
                }
            }
        "#,
        "a.mink" => r#"
            package main

            import d "dep"

            type Wrap struct {
                P d.Pair[int, d.T]
                O d.Opt[int]
            }

            // Function declared BEFORE same-package `impl` referencing both
            // imported `d.Pair[int, d.T].Item` and forward same-package `Local.Item`.
            fn TakeAssoc(x d.Pair[int, d.T].Item, y Local.Item) int {
                return x + y
            }

            type Local struct {
                V int
            }

            impl d.Iter for Local {
                type Item = int

                fn First(self) Self.Item {
                    return self.V
                }
            }

            fn MakeWrap() Wrap {
                return Wrap{
                    P: d.Pair[int, d.T]{Left: 10, Right: d.T{Val: 20}},
                    O: d.Opt[int].Just(5),
                }
            }
        "#,
        "b.mink" => r#"
            package main

            fn Run() int {
                w := MakeWrap()
                opt_v := 0
                match w.O {
                    Just(v) => { opt_v = v }
                    Empty => { opt_v = 0 }
                }
                loc := Local{V: 7}
                return w.P.Left + w.P.Right.Val + opt_v + TakeAssoc(w.P.First(), loc.First())
            }
        "#,
    ]);

    // 10 + 20 + 5 + (10 + 7) = 52
    assert_eq!(jit.call_i64("Run"), 52);

    let obj = compile_aot_object_packages!([
        "dep/dep.mink" => r#"
            package dep
            type T struct { Val int }
            type Pair[A, B] struct { Left A; Right B }
            type Opt[A] enum { Just(A); Empty }
            type Iter interface { type Item; fn First(self) Self.Item }
            impl[A, B] Iter for Pair[A, B] {
                type Item = A
                fn First(self) Self.Item { return self.Left }
            }
        "#,
        "a.mink" => r#"
            package main
            import d "dep"
            type Wrap struct { P d.Pair[int, d.T]; O d.Opt[int] }
            fn TakeAssoc(x d.Pair[int, d.T].Item, y Local.Item) int { return x + y }
            type Local struct { V int }
            impl d.Iter for Local { type Item = int; fn First(self) Self.Item { return self.V } }
            fn MakeWrap() Wrap {
                return Wrap{
                    P: d.Pair[int, d.T]{Left: 10, Right: d.T{Val: 20}},
                    O: d.Opt[int].Just(5),
                }
            }
        "#,
        "b.mink" => r#"
            package main
            fn main() {
                w := MakeWrap()
                opt_v := 0
                match w.O {
                    Just(v) => { opt_v = v }
                    Empty => { opt_v = 0 }
                }
                loc := Local{V: 7}
                total := w.P.Left + w.P.Right.Val + opt_v + TakeAssoc(w.P.First(), loc.First())
                if total != 52 { panic("bad d4") }
            }
        "#,
    ]);
    assert!(obj.len() > 256);
}

// ============================================================================
// 8. Iteration 2 regression tests (R1/D6, R2/D5, D7, Chal4-D5, Chal4-D7)
// ============================================================================

#[test]
fn exec_and_aot_r1_d6_mono_func_and_type_mangle_collisions() {
    let util_src = r#"
        package util
        type Box struct { V int }
    "#;
    let a_util_src = r#"
        package util
        type Wrap[T] struct { V T }
        type Wrap_int struct { V int }
    "#;
    let a_api_src = r#"
        package api
        type Show interface {
            fn Render(self) int
        }
    "#;
    let main_body = r#"
        package main

        import ru "util"
        import au "a/util"
        import a_api "a/api"

        type pkg_util__Box struct { V int }
        type P struct { V int }
        type P__ struct { V int }
        type P__B struct { V int }
        type B__D struct { V int }
        type D struct { V int }
        type iface___pkg_a_Sapi__Show struct { V int }

        type A_int struct { V int }
        type A[T] struct { V T }
        type slice_int struct { V int }

        type RootShow interface {
            fn Render(self) int
        }

        impl RootShow for A_int {
            fn Render(self) int { return self.V + 100 }
        }
        impl RootShow for A[int] {
            fn Render(self) int { return self.V + 200 }
        }
        impl RootShow for slice_int {
            fn Render(self) int { return self.V + 300 }
        }
        impl RootShow for []int {
            fn Render(self) int { return len(self) + 400 }
        }

        type ApiImpl struct { V int }
        impl a_api.Show for ApiImpl {
            fn Render(self) int { return self.V + 500 }
        }

        fn Id[T](x T) T { return x }
        fn Id__[T](x T) T { return x }
        fn Id____pkg_util__Box() int { return 77 }
        fn Pair[X, Y](x X, y Y) (X, Y) { return (x, y) }
        fn CallShow[T RootShow](x T) int { return x.Render() }

        fn Run() int {
            v1 := Id[ru.Box](ru.Box{V: 1}).V
            v2 := Id__[pkg_util__Box](pkg_util__Box{V: 2}).V
            v3 := Id____pkg_util__Box()
            p1 := Pair[P, ru.Box](P{V: 3}, ru.Box{V: 4})
            p2 := Pair[P__, pkg_util__Box](P__{V: 5}, pkg_util__Box{V: 6})
            p3 := Pair[P__B, D](P__B{V: 7}, D{V: 8})
            p4 := Pair[P, B__D](P{V: 9}, B__D{V: 10})
            var s a_api.Show = ApiImpl{V: 11}
            v4 := Id[a_api.Show](s).Render()
            v5 := Id[iface___pkg_a_Sapi__Show](iface___pkg_a_Sapi__Show{V: 12}).V
            v6 := Id[au.Wrap[int]](au.Wrap[int]{V: 13}).V
            v7 := Id[au.Wrap_int](au.Wrap_int{V: 14}).V

            ai := A_int{V: 1}
            ag := A[int]{V: 2}
            si := slice_int{V: 3}
            sl := []int{1, 2, 3, 4}
            var d1 RootShow = ai
            var d2 RootShow = ag
            var d3 RootShow = si
            var d4 RootShow = sl

            return v1 + v2 + v3 +
                p1.0.V + p1.1.V +
                p2.0.V + p2.1.V +
                p3.0.V + p3.1.V +
                p4.0.V + p4.1.V +
                v4 + v5 + v6 + v7 +
                CallShow(ai) + d1.Render() +
                CallShow(ag) + d2.Render() +
                CallShow(si) + d3.Render() +
                CallShow(sl) + d4.Render()
        }
    "#;

    let jit = mink_test_support::compile_jit_from_packages(&[
        ("util/u.mink", util_src),
        ("a/util/u.mink", a_util_src),
        ("a/api/api.mink", a_api_src),
        ("main.mink", main_body),
    ]);
    assert_eq!(jit.call_i64("Id____pkg_util__Box"), 77);
    assert_eq!(jit.call_i64("Run"), 2702);

    let main_aot =
        format!("{main_body}\nfn main() {{ if Run() != 2702 {{ panic(\"bad r1/d6\") }} }}\n");
    let obj = mink_test_support::compile_object_from_packages(&[
        ("util/u.mink", util_src),
        ("a/util/u.mink", a_util_src),
        ("a/api/api.mink", a_api_src),
        ("main.mink", &main_aot),
    ]);
    assert!(obj.len() > 256);
}

#[test]
fn exec_and_aot_r2_d5_default_and_inherent_method_collisions() {
    let util_src = r#"
        package util
        fn Val() int { return 1 }
    "#;
    let api_src = r#"
        package api
        type A__B interface {
            fn C(self) int { return 10 }
        }
        type A interface {
            fn B__C(self) int { return 20 }
        }
        type Greet interface {
            fn Hello(self) int { return 30 }
        }
        fn Greet__Hello[T](x T) int { return 40 }
    "#;
    let main_body = r#"
        package main

        import u "util"
        import api "a/api"

        type A__B interface {
            fn C(self) int { return 100 }
        }
        type A interface {
            fn B__C(self) int { return 200 }
        }
        type Greet interface {
            fn Hello(self) int { return 300 }
        }
        type Show interface {
            fn Render(self) int { return 400 }
        }

        type Thing struct { V int }
        // Declared BEFORE top-level `fn Thing__Render()` to verify top-level reservation.
        impl Thing {
            fn Render(self) int { return self.V + 500 }
        }
        fn Thing__Render() int { return 600 }
        fn Thing__Render__m0() int { return 700 }

        type Show__Render struct { V int }
        impl Show__Render {
            fn Thing(self) int { return self.V + 800 }
        }
        fn Greet__Hello__Thing() int { return 900 }

        type IA__B struct { V int }
        impl IA__B {
            fn C(self) int { return self.V + 1000 }
        }
        type IA struct { V int }
        impl IA {
            fn B__C(self) int { return self.V + 2000 }
        }
        fn IA__B__C() int { return 3000 }

        type __pkg_util struct { V int }
        impl __pkg_util {
            fn Val(self) int { return self.V + 4000 }
        }
        fn __pkg_util__Val() int { return 5000 }

        impl A__B for Thing {}
        impl A for Thing {}
        impl api.A__B for Thing {}
        impl api.A for Thing {}
        impl Greet for Thing {}
        impl api.Greet for Thing {}
        impl Show for Thing {}

        fn Run() int {
            t := Thing{V: 1}
            var r1 A__B = t
            var r2 A = t
            var r3 api.A__B = t
            var r4 api.A = t
            var r5 Greet = t
            var r6 api.Greet = t
            var r7 Show = t
            sr := Show__Render{V: 2}
            iab := IA__B{V: 3}
            ia := IA{V: 4}
            pu := __pkg_util{V: 5}
            return r1.C() + r2.B__C() + r3.C() + r4.B__C() +
                r5.Hello() + r6.Hello() + api.Greet__Hello[Thing](t) +
                r7.Render() + t.Render() +
                Thing__Render() + Thing__Render__m0() +
                sr.Thing() + Greet__Hello__Thing() +
                iab.C() + ia.B__C() + IA__B__C() +
                pu.Val() + __pkg_util__Val() + u.Val()
        }
    "#;

    let jit = mink_test_support::compile_jit_from_packages(&[
        ("util/u.mink", util_src),
        ("a/api/api.mink", api_src),
        ("main.mink", main_body),
    ]);
    assert_eq!(jit.call_i64("Thing__Render"), 600);
    assert_eq!(jit.call_i64("Thing__Render__m0"), 700);
    assert_eq!(jit.call_i64("IA__B__C"), 3000);
    assert_eq!(jit.call_i64("Greet__Hello__Thing"), 900);
    assert_eq!(jit.call_i64("Run"), 19616);

    let main_aot =
        format!("{main_body}\nfn main() {{ if Run() != 19616 {{ panic(\"bad r2/d5\") }} }}\n");
    let obj = mink_test_support::compile_object_from_packages(&[
        ("util/u.mink", util_src),
        ("a/api/api.mink", api_src),
        ("main.mink", &main_aot),
    ]);
    assert!(obj.len() > 256);
}

#[test]
fn diag_d7_resolve_interfaces_non_object_safe_imported_and_forward() {
    // 1. Imported non-object-safe interface used directly and inside compound types
    //    within a root interface must emit E0255.
    let imported_bad = mink_driver::check_packages(&[
        (
            "dep/dep.mink",
            r#"
                package dep
                type NonObjSafe interface {
                    fn CloneSelf(self) Self
                }
            "#,
        ),
        (
            "main.mink",
            r#"
                package main
                import d "dep"

                type WrapIface interface {
                    fn Bad(self) d.NonObjSafe
                    fn BadSlice(self, xs []d.NonObjSafe) Option[d.NonObjSafe]
                }

                fn Run() int { return 0 }
            "#,
        ),
    ]);
    assert!(
        imported_bad.has_errors(),
        "expected E0255 for root interface referencing imported non-object-safe interface"
    );
    let e0255_count = imported_bad
        .diagnostics
        .iter()
        .filter(|d| d.code.as_deref() == Some("E0255"))
        .count();
    assert_eq!(
        e0255_count, 3,
        "expected 3 E0255 diagnostics (direct, slice, option), got: {:?}",
        imported_bad.diagnostics
    );

    // 2. Same-package forward non-object-safe interface and self-referencing
    //    non-object-safe interface must both emit E0255.
    let forward_bad = mink_driver::check_packages(&[(
        "main.mink",
        r#"
            package main

            type WrapForward interface {
                fn Bad(self) LaterNonObjSafe
                fn BadPtr(self) *LaterNonObjSafe
            }

            type LaterNonObjSafe interface {
                fn CloneSelf(self) Self
            }

            type SelfBad interface {
                fn CloneSelf(self) Self
                fn Make(self) SelfBad
            }

            fn Run() int { return 0 }
        "#,
    )]);
    assert!(
        forward_bad.has_errors(),
        "expected E0255 for forward and self-referencing non-object-safe interfaces"
    );
    let fwd_e0255 = forward_bad
        .diagnostics
        .iter()
        .filter(|d| d.code.as_deref() == Some("E0255"))
        .count();
    assert_eq!(
        fwd_e0255, 3,
        "expected 3 E0255 diagnostics for forward/self non-object-safe refs, got: {:?}",
        forward_bad.diagnostics
    );

    // 3. Valid imported object-safe interface, forward object-safe interface,
    //    and non-object-safe interface used as a generic bound `[T d.NonObjSafe]`
    //    must all pass with zero errors and execute cleanly.
    let jit = jit_packages!([
        "dep/dep.mink" => r#"
            package dep
            type NonObjSafe interface {
                fn CloneSelf(self) Self
                fn Val(self) int
            }
            type ObjSafe interface {
                fn Read(self) int
            }
        "#,
        "main.mink" => r#"
            package main
            import d "dep"

            type WrapGood interface {
                fn GetDep(self) d.ObjSafe
                fn GetFwd(self) LaterObjSafe
            }

            type LaterObjSafe interface {
                fn Num(self) int
            }

            type Box[T d.NonObjSafe] struct {
                Item T
            }

            type Cell struct { V int }
            impl d.NonObjSafe for Cell {
                fn CloneSelf(self) Cell { return Cell{V: self.V} }
                fn Val(self) int { return self.V }
            }
            impl d.ObjSafe for Cell {
                fn Read(self) int { return self.V + 10 }
            }
            impl LaterObjSafe for Cell {
                fn Num(self) int { return self.V + 20 }
            }

            type Holder struct { C Cell }
            impl WrapGood for Holder {
                fn GetDep(self) d.ObjSafe { return self.C }
                fn GetFwd(self) LaterObjSafe { return self.C }
            }

            fn UseBound[T d.NonObjSafe](b Box[T]) int {
                return b.Item.CloneSelf().Val()
            }

            fn Run() int {
                c := Cell{V: 5}
                b := Box[Cell]{Item: c}
                var w WrapGood = Holder{C: c}
                return UseBound(b) + w.GetDep().Read() + w.GetFwd().Num()
            }
        "#,
    ]);
    // 5 + 15 + 25 = 45
    assert_eq!(jit.call_i64("Run"), 45);
}

#[test]
fn exec_and_aot_chal4_d5_macro_jit_package_filtering() {
    // Case 1 (p7b): root `const K = m.Val!()` collides by name with helper `const K`
    let helper_src = r#"
        package helper
        const K int = 7
    "#;
    let mac_const_src = r#"
        package mac
        import h "helper"
        macro Val() Ast {
            return ast_parse_expr(int_to_string(h.K + 1))
        }
    "#;
    let main_const_src = r#"
        package main
        import m "mac"
        const K = m.Val!()
        fn Run() int { return K }
    "#;
    let jit1 = mink_test_support::compile_jit_from_packages(&[
        ("helper/helper.mink", helper_src),
        ("mac/mac.mink", mac_const_src),
        ("main.mink", main_const_src),
    ]);
    assert_eq!(jit1.call_i64("Run"), 8);

    let main_const_aot =
        format!("{main_const_src}\nfn main() {{ if Run() != 8 {{ panic(\"bad\") }} }}\n");
    let obj1 = mink_test_support::compile_object_from_packages(&[
        ("helper/helper.mink", helper_src),
        ("mac/mac.mink", mac_const_src),
        ("main.mink", &main_const_aot),
    ]);
    assert!(obj1.len() > 256);

    // Case 2 (p7d + root also declares its own macro): root runtime `fn Helper()`
    // calls derived `l.Get()` while imported `a/mac` also has `fn Helper()` used
    // by `#[derive_macro] macro AddGet`.
    let a_mac_src = r#"
        package mac
        fn Helper() int { return 42 }
        #[derive_macro]
        macro AddGet(item Ast) Ast {
            name := ast_name(item)
            src := "impl " + name + " { fn Get(self) int { return self.V + " + int_to_string(Helper()) + " } }"
            return ast_parse_decls(src)
        }
    "#;
    let main_derive_src = r#"
        package main
        import m "a/mac"

        macro LocalTag() Ast {
            return ast_parse_expr("100")
        }

        #[derive(m.AddGet)]
        type Local struct { V int }

        fn Helper() int {
            l := Local{V: 5}
            return l.Get() + LocalTag!()
        }

        fn Run() int {
            return Helper()
        }
    "#;
    let jit2 = mink_test_support::compile_jit_from_packages(&[
        ("a/mac/mac.mink", a_mac_src),
        ("main.mink", main_derive_src),
    ]);
    assert_eq!(jit2.call_i64("Run"), 147);

    let main_derive_aot =
        format!("{main_derive_src}\nfn main() {{ if Run() != 147 {{ panic(\"bad\") }} }}\n");
    let obj2 = mink_test_support::compile_object_from_packages(&[
        ("a/mac/mac.mink", a_mac_src),
        ("main.mink", &main_derive_aot),
    ]);
    assert!(obj2.len() > 256);
}

#[test]
fn exec_and_aot_chal4_d7_intra_pkg_forward_const_and_impl_assoc() {
    let dep_a = r#"
        package dep
        const Base = Leaf + 3
    "#;
    let dep_b = r#"
        package dep
        const Leaf = 4
    "#;
    let root_a = r#"
        package main
        import d "dep"

        const A = B + 1
        const TotalConst = A + d.Base

        type I1 interface {
            type Out
            fn Get(self) Self.Out
        }
        type T1 struct { V int }
        impl I1 for T1 {
            type Out = T2.Out
            fn Get(self) Self.Out { return self.V + 1 }
        }

        type Wrap[T I3] struct { Inner T }
        impl[T I3] I1 for Wrap[T] {
            type Out = T.Out
            fn Get(self) Self.Out { return self.Inner.Get3() }
        }
        type T4 struct { V int }
        impl I1 for T4 {
            type Out = Wrap[T3].Out
            fn Get(self) Self.Out { return self.V + 4 }
        }
    "#;
    let root_b = r#"
        package main

        const B = C * 2

        type I2 interface {
            type Out
            fn Get2(self) Self.Out
        }
        type T2 struct { V int }
        impl I2 for T2 {
            type Out = T3.Out
            fn Get2(self) Self.Out { return self.V + 2 }
        }
    "#;
    let root_c = r#"
        package main

        const C = 5

        type I3 interface {
            type Out
            fn Get3(self) Self.Out
        }
        type T3 struct { V int }
        impl I3 for T3 {
            type Out = int
            fn Get3(self) Self.Out { return self.V + 3 }
        }

        fn TakeFwd(x T1.Out, y T4.Out) int {
            return x + y
        }

        fn Run() int {
            t1 := T1{V: 10}
            t2 := T2{V: 20}
            t3 := T3{V: 30}
            t4 := T4{V: 40}
            // C=5, B=10, A=11, d.Base=7 -> TotalConst=18
            // t1.Get()=11, t2.Get2()=22, t3.Get3()=33, t4.Get()=44
            // TakeFwd(11, 44) = 55
            return TotalConst + t2.Get2() + t3.Get3() + TakeFwd(t1.Get(), t4.Get())
        }
    "#;

    let jit = mink_test_support::compile_jit_from_packages(&[
        ("dep/a.mink", dep_a),
        ("dep/b.mink", dep_b),
        ("a.mink", root_a),
        ("b.mink", root_b),
        ("c.mink", root_c),
    ]);
    // 18 + 22 + 33 + 55 = 128
    assert_eq!(jit.call_i64("Run"), 128);

    let root_c_aot = format!("{root_c}\nfn main() {{ if Run() != 128 {{ panic(\"bad d7\") }} }}\n");
    let obj = mink_test_support::compile_object_from_packages(&[
        ("dep/a.mink", dep_a),
        ("dep/b.mink", dep_b),
        ("a.mink", root_a),
        ("b.mink", root_b),
        ("c.mink", &root_c_aot),
    ]);
    assert!(obj.len() > 256);

    // Negative cycle checks: must terminate cleanly with E0291 / E0257 and never hang/panic.
    let const_cycle = mink_driver::check_packages(&[
        (
            "a.mink",
            "package main\nconst A = B + 1\nconst SelfRef = SelfRef + 1\n",
        ),
        (
            "b.mink",
            "package main\nconst B = A + 1\nfn Run() int { return 0 }\n",
        ),
    ]);
    assert!(const_cycle.has_errors());
    assert!(
        const_cycle
            .diagnostics
            .iter()
            .filter(|d| d.code.as_deref() == Some("E0291"))
            .count()
            >= 2,
        "expected E0291 for cyclic and self-referencing consts, got: {:?}",
        const_cycle.diagnostics
    );

    let assoc_cycle = mink_driver::check_packages(&[
        (
            "a.mink",
            r#"
                package main
                type I1 interface { type Out; fn Get(self) Self.Out }
                type T1 struct { V int }
                impl I1 for T1 {
                    type Out = T2.Out
                    fn Get(self) Self.Out { return self.V }
                }
            "#,
        ),
        (
            "b.mink",
            r#"
                package main
                type I2 interface { type Out; fn Get(self) Self.Out }
                type T2 struct { V int }
                impl I2 for T2 {
                    type Out = T1.Out
                    fn Get(self) Self.Out { return self.V }
                }
                fn Run() int { return 0 }
            "#,
        ),
    ]);
    assert!(assoc_cycle.has_errors());
    assert!(
        assoc_cycle
            .diagnostics
            .iter()
            .any(|d| d.code.as_deref() == Some("E0257")),
        "expected E0257 for cyclic impl assoc types, got: {:?}",
        assoc_cycle.diagnostics
    );
}

// ============================================================================
// 9. Iteration 4 regression tests (Fix A: B1/R3/D8/D9, Fix B: R4/Chal5-D2, Fix C: Chal5-D3)
// ============================================================================

#[test]
fn diag_fix_a_generic_mediated_cyclic_and_unsatisfied_assoc_types() {
    // 1. Concrete self-cycle through generic wrapper (with AND without extra caller).
    let self_cycle_with_fn = mink_driver::check_packages(&[(
        "main.mink",
        r#"
            package main

            type I interface {
                type Out
                fn Get(self) Self.Out
            }
            type Wrap[T I] struct { Inner T }
            impl[T I] I for Wrap[T] {
                type Out = T.Out
                fn Get(self) Self.Out { return self.Inner.Get() }
            }
            type Bad struct { V int }
            impl I for Bad {
                type Out = Wrap[Bad].Out
                fn Get(self) Self.Out { return self.Get() }
            }
            fn UseBad(x Bad.Out) int { return 0 }
            fn Run() int { return 0 }
        "#,
    )]);
    assert!(self_cycle_with_fn.has_errors());
    assert!(self_cycle_with_fn.mir.is_none());
    assert!(
        self_cycle_with_fn
            .diagnostics
            .iter()
            .any(|d| d.code.as_deref() == Some("E0257")),
        "expected E0257 for Wrap[Bad].Out self-cycle, got: {:?}",
        self_cycle_with_fn.diagnostics
    );

    let self_cycle_minimal = mink_driver::check_packages(&[(
        "main.mink",
        r#"
            package main

            type I interface {
                type Out
                fn Get(self) Self.Out
            }
            type Wrap[T I] struct { Inner T }
            impl[T I] I for Wrap[T] {
                type Out = T.Out
                fn Get(self) Self.Out { return self.Inner.Get() }
            }
            type Bad struct { V int }
            impl I for Bad {
                type Out = Wrap[Bad].Out
                fn Get(self) Self.Out { return self.Get() }
            }
            fn Run() int { return 0 }
        "#,
    )]);
    assert!(self_cycle_minimal.has_errors());
    assert!(self_cycle_minimal.mir.is_none());
    assert!(
        self_cycle_minimal
            .diagnostics
            .iter()
            .any(|d| d.code.as_deref() == Some("E0257")),
        "expected E0257 for minimal Wrap[Bad].Out self-cycle, got: {:?}",
        self_cycle_minimal.diagnostics
    );

    // 2. Sibling-file mutual cycle through generic wrapper: T1 -> Wrap[T2].Out <-> T2 -> Wrap[T1].Out.
    let mutual_cycle = mink_driver::check_packages(&[
        (
            "a.mink",
            r#"
                package main

                type I interface {
                    type Out
                    fn Get(self) Self.Out
                }
                type Wrap[T I] struct { Inner T }
                impl[T I] I for Wrap[T] {
                    type Out = T.Out
                    fn Get(self) Self.Out { return self.Inner.Get() }
                }
                type T1 struct { V int }
                impl I for T1 {
                    type Out = Wrap[T2].Out
                    fn Get(self) Self.Out { return self.Get() }
                }
            "#,
        ),
        (
            "b.mink",
            r#"
                package main

                type T2 struct { V int }
                impl I for T2 {
                    type Out = Wrap[T1].Out
                    fn Get(self) Self.Out { return self.Get() }
                }
                fn Use(x T1.Out) int { return 0 }
                fn Run() int { return 0 }
            "#,
        ),
    ]);
    assert!(mutual_cycle.has_errors());
    assert!(mutual_cycle.mir.is_none());
    assert!(
        mutual_cycle
            .diagnostics
            .iter()
            .filter(|d| d.code.as_deref() == Some("E0257"))
            .count()
            >= 2,
        "expected >=2 E0257 diagnostics for mutual Wrap cycle, got: {:?}",
        mutual_cycle.diagnostics
    );

    // 3. Parametric generic-to-generic cycle: Wrap2[T].Out = Wrap[Wrap2[T]].Out.
    let generic_cycle = mink_driver::check_packages(&[(
        "main.mink",
        r#"
            package main

            type I interface {
                type Out
                fn Get(self) Self.Out
            }
            type Wrap[T I] struct { Inner T }
            impl[T I] I for Wrap[T] {
                type Out = T.Out
                fn Get(self) Self.Out { return self.Inner.Get() }
            }
            type Wrap2[T I] struct { Inner T }
            impl[T I] I for Wrap2[T] {
                type Out = Wrap[Wrap2[T]].Out
                fn Get(self) Self.Out { return self.Get() }
            }
            type T3 struct { V int }
            impl I for T3 {
                type Out = int
                fn Get(self) Self.Out { return self.V }
            }
            fn Take(x Wrap2[T3].Out) int { return 0 }
            fn Run() int { return 0 }
        "#,
    )]);
    assert!(generic_cycle.has_errors());
    assert!(generic_cycle.mir.is_none());
    assert!(
        generic_cycle
            .diagnostics
            .iter()
            .any(|d| d.code.as_deref() == Some("E0257")),
        "expected E0257 for generic-to-generic Wrap2 cycle, got: {:?}",
        generic_cycle.diagnostics
    );

    // 4. Unsatisfied generic projections `Wrap[NoImpl].Out` in impl assoc, fn signature,
    //    fn body, and unconstrained generic fn must all emit E0257 and never reach MIR.
    let unsatisfied_impl = mink_driver::check_packages(&[(
        "main.mink",
        r#"
            package main

            type I interface {
                type Out
                fn Get(self) Self.Out
            }
            type Wrap[T I] struct { Inner T }
            impl[T I] I for Wrap[T] {
                type Out = T.Out
                fn Get(self) Self.Out { return self.Inner.Get() }
            }
            type NoImpl struct { V int }
            type Good struct { V int }
            impl I for Good {
                type Out = Wrap[NoImpl].Out
                fn Get(self) Self.Out { return self.Get() }
            }
            fn Take(x Good.Out) int { return 0 }
            fn Run() int { return 0 }
        "#,
    )]);
    assert!(unsatisfied_impl.has_errors());
    assert!(unsatisfied_impl.mir.is_none());
    assert!(
        unsatisfied_impl
            .diagnostics
            .iter()
            .any(|d| d.code.as_deref() == Some("E0257")),
        "expected E0257 for impl Wrap[NoImpl].Out, got: {:?}",
        unsatisfied_impl.diagnostics
    );

    let unsatisfied_sig_and_body = mink_driver::check_packages(&[(
        "main.mink",
        r#"
            package main

            type I interface {
                type Out
                fn Get(self) Self.Out
            }
            type Wrap[T I] struct { Inner T }
            impl[T I] I for Wrap[T] {
                type Out = T.Out
                fn Get(self) Self.Out { return self.Inner.Get() }
            }
            type WrapConst[T I] struct { Inner T }
            impl[T I] I for WrapConst[T] {
                type Out = int
                fn Get(self) Self.Out { return 0 }
            }
            type NoImpl struct { V int }

            fn BadSig(x Wrap[NoImpl].Out) WrapConst[NoImpl].Out {
                var y Wrap[NoImpl].Out = x
                _ = y
                return 0
            }
            fn BadUnbounded[T](x T) Wrap[T].Out {
                panic("unreachable")
            }
            fn Run() int { return 0 }
        "#,
    )]);
    assert!(unsatisfied_sig_and_body.has_errors());
    assert!(unsatisfied_sig_and_body.mir.is_none());
    assert!(
        unsatisfied_sig_and_body
            .diagnostics
            .iter()
            .filter(|d| d.code.as_deref() == Some("E0257"))
            .count()
            >= 4,
        "expected >=4 E0257 diagnostics across sig/body/const-wrap/unbounded-generic, got: {:?}",
        unsatisfied_sig_and_body.diagnostics
    );

    // 5. Multi-interface self-cycle `impl I2 for T { type A = Self.A }` must emit E0257
    //    rather than silently resolving `Self.A` from an earlier `impl I1 for T`.
    let multi_iface_self_cycle = mink_driver::check_packages(&[(
        "main.mink",
        r#"
            package main

            type I1 interface {
                type A
                fn F1(self) Self.A
            }
            type I2 interface {
                type A
                fn F2(self) Self.A
            }
            type T struct { V int }
            impl I1 for T {
                type A = int
                fn F1(self) Self.A { return self.V }
            }
            impl I2 for T {
                type A = Self.A
                fn F2(self) Self.A { return self.F2() }
            }
            fn Run() int { return 0 }
        "#,
    )]);
    assert!(multi_iface_self_cycle.has_errors());
    assert!(multi_iface_self_cycle.mir.is_none());
    assert!(
        multi_iface_self_cycle
            .diagnostics
            .iter()
            .any(|d| d.code.as_deref() == Some("E0257")),
        "expected E0257 for cyclic Self.A in multi-interface impl, got: {:?}",
        multi_iface_self_cycle.diagnostics
    );
}

#[test]
fn exec_and_aot_fix_a_forward_generic_assoc_and_multi_iface_self_assoc() {
    let root_a = r#"
        package main

        type I interface {
            type Out
            fn Get(self) Self.Out
        }

        type Wrap[T I] struct { Inner T }
        impl[T I] I for Wrap[T] {
            type Out = T.Out
            fn Get(self) Self.Out { return self.Inner.Get() }
        }

        // Valid forward generic chain: `Inner[T]` is declared in later sibling file `b.mink`.
        type Outer[T I] struct { W Wrap[Inner[T]] }
        impl[T I] I for Outer[T] {
            type Out = Wrap[Inner[T]].Out
            fn Get(self) Self.Out { return self.W.Get() }
        }

        // Multi-interface forward `Self.<Assoc>`: I2's `A = Self.B` must resolve to
        // I2's `B` (`string`), NOT I1's earlier `B` (`int`).
        type I1 interface {
            type B
            fn F1(self) Self.B
        }
        type I2 interface {
            type A
            type B
            fn F2(self) Self.A
            fn F3(self) Self.B
        }
        type Dual struct { V int }
        impl I1 for Dual {
            type B = int
            fn F1(self) Self.B { return self.V }
        }
        impl I2 for Dual {
            type A = Self.B
            type B = string
            fn F2(self) Self.A { return "hello" }
            fn F3(self) Self.B { return "world" }
        }
    "#;
    let root_b = r#"
        package main

        type Inner[T I] struct { V T }
        impl[T I] I for Inner[T] {
            type Out = T.Out
            fn Get(self) Self.Out { return self.V.Get() }
        }

        type Leaf struct { V int }
        impl I for Leaf {
            type Out = int
            fn Get(self) Self.Out { return self.V + 7 }
        }

        fn TakeOuter(x Outer[Leaf].Out) int {
            return x * 2
        }

        fn TakeDualA(s Dual.A) int {
            return len(s)
        }

        fn Run() int {
            o := Outer[Leaf]{W: Wrap[Inner[Leaf]]{Inner: Inner[Leaf]{V: Leaf{V: 13}}}}
            d := Dual{V: 9}
            // TakeOuter(20)=40, d.F1()=9, TakeDualA("hello")=5, len("world")=5 -> 59
            return TakeOuter(o.Get()) + d.F1() + TakeDualA(d.F2()) + len(d.F3())
        }
    "#;

    let jit =
        mink_test_support::compile_jit_from_packages(&[("a.mink", root_a), ("b.mink", root_b)]);
    assert_eq!(jit.call_i64("Run"), 59);

    let root_b_aot =
        format!("{root_b}\nfn main() {{ if Run() != 59 {{ panic(\"bad fix a\") }} }}\n");
    let obj = mink_test_support::compile_object_from_packages(&[
        ("a.mink", root_a),
        ("b.mink", &root_b_aot),
    ]);
    assert!(obj.len() > 256);
}

#[test]
fn exec_and_aot_fix_b_exact_macro_jit_scoping_g4_04_05_06_08() {
    // 1. g4_04: root macro calls qualified `m.Helper()` while root defines runtime `fn Helper()`
    //    calling derived `l.Get()`.
    let g4_04_mac = r#"
        package mac
        fn Helper() int { return 42 }
        #[derive_macro]
        macro AddGet(item Ast) Ast {
            name := ast_name(item)
            src := "impl " + name + " { fn Get(self) int { return self.V + " + int_to_string(Helper()) + " } }"
            return ast_parse_decls(src)
        }
    "#;
    let g4_04_main = r#"
        package main
        import m "a/mac"

        macro LocalTag() Ast {
            return ast_parse_expr(int_to_string(m.Helper() + 100))
        }

        #[derive(m.AddGet)]
        type Local struct { V int }

        fn Helper() int {
            l := Local{V: 5}
            return l.Get()
        }

        fn Run() int {
            return Helper() + LocalTag!()
        }
    "#;
    let jit1 = mink_test_support::compile_jit_from_packages(&[
        ("a/mac/mac.mink", g4_04_mac),
        ("main.mink", g4_04_main),
    ]);
    assert_eq!(jit1.call_i64("Run"), 189);
    let g4_04_aot =
        format!("{g4_04_main}\nfn main() {{ if Run() != 189 {{ panic(\"bad g4_04\") }} }}\n");
    assert!(
        mink_test_support::compile_object_from_packages(&[
            ("a/mac/mac.mink", g4_04_mac),
            ("main.mink", &g4_04_aot),
        ])
        .len()
            > 256
    );

    // 2. g4_05: root macro reads qualified `m.K` while root has `const K = Other + 1; const Other = m.Val!()`.
    let g4_05_mac = r#"
        package mac
        const K int = 30
        macro Val() Ast { return ast_parse_expr("11") }
    "#;
    let g4_05_main = r#"
        package main
        import m "a/mac"

        macro LocalTag() Ast {
            return ast_parse_expr(int_to_string(m.K + 1))
        }

        const K = Other + 1
        const Other = m.Val!()

        fn Run() int {
            return K + LocalTag!()
        }
    "#;
    let jit2 = mink_test_support::compile_jit_from_packages(&[
        ("a/mac/mac.mink", g4_05_mac),
        ("main.mink", g4_05_main),
    ]);
    assert_eq!(jit2.call_i64("Run"), 43);
    let g4_05_aot =
        format!("{g4_05_main}\nfn main() {{ if Run() != 43 {{ panic(\"bad g4_05\") }} }}\n");
    assert!(
        mink_test_support::compile_object_from_packages(&[
            ("a/mac/mac.mink", g4_05_mac),
            ("main.mink", &g4_05_aot),
        ])
        .len()
            > 256
    );

    // 3. g4_06: root `macro LocalTag()` with zero external refs must not broadcast `LocalTag`
    //    to unrelated runtime import `dep_other`.
    let g4_06_mac = r#"
        package mac
        #[derive_macro]
        macro AddGet(item Ast) Ast {
            name := ast_name(item)
            src := "impl " + name + " { fn Get(self) int { return self.V + 10 } }"
            return ast_parse_decls(src)
        }
    "#;
    let g4_06_dep = r#"
        package dep_other
        import m "a/mac"
        #[derive(m.AddGet)]
        type Other struct { V int }
        fn LocalTag() int {
            o := Other{V: 5}
            return o.Get()
        }
    "#;
    let g4_06_main = r#"
        package main
        import d "dep_other"

        macro LocalTag() Ast {
            return ast_parse_expr("100")
        }

        fn Run() int {
            return LocalTag!() + d.LocalTag()
        }
    "#;
    let jit3 = mink_test_support::compile_jit_from_packages(&[
        ("a/mac/mac.mink", g4_06_mac),
        ("dep_other/d.mink", g4_06_dep),
        ("main.mink", g4_06_main),
    ]);
    assert_eq!(jit3.call_i64("Run"), 115);

    // 4. g4_08: non-root `a/mac` `macro Tag()` must not broadcast `Tag` to unrelated
    //    runtime import `dep_other`.
    let g4_08_dm = r#"
        package dm
        #[derive_macro]
        macro AddGet(item Ast) Ast {
            name := ast_name(item)
            src := "impl " + name + " { fn Get(self) int { return self.V + 20 } }"
            return ast_parse_decls(src)
        }
    "#;
    let g4_08_dep = r#"
        package dep_other
        import dm "dm"
        #[derive(dm.AddGet)]
        type Other struct { V int }
        fn Tag() int {
            o := Other{V: 7}
            return o.Get()
        }
    "#;
    let g4_08_mac = r#"
        package mac
        import d "dep_other"
        fn RuntimeHelper() int { return d.Tag() }
        macro Tag() Ast { return ast_parse_expr("200") }
    "#;
    let g4_08_main = r#"
        package main
        import m "a/mac"
        fn Run() int {
            return m.Tag!() + m.RuntimeHelper()
        }
    "#;
    let jit4 = mink_test_support::compile_jit_from_packages(&[
        ("dm/dm.mink", g4_08_dm),
        ("dep_other/d.mink", g4_08_dep),
        ("a/mac/mac.mink", g4_08_mac),
        ("main.mink", g4_08_main),
    ]);
    assert_eq!(jit4.call_i64("Run"), 227);
    let g4_08_aot =
        format!("{g4_08_main}\nfn main() {{ if Run() != 227 {{ panic(\"bad g4_08\") }} }}\n");
    assert!(
        mink_test_support::compile_object_from_packages(&[
            ("dm/dm.mink", g4_08_dm),
            ("dep_other/d.mink", g4_08_dep),
            ("a/mac/mac.mink", g4_08_mac),
            ("main.mink", &g4_08_aot),
        ])
        .len()
            > 256
    );
}

#[test]
fn exec_and_aot_fix_b_r4_impl_head_scoping_and_helper_impls() {
    // Positive coverage: 3-pkg transitive macro chain `a/mac -> h1 -> h2` using inherent impl,
    // nominal interface impl, and primitive interface impl inside helper packages.
    // Negative coverage (R4): unrelated runtime `impl m.Iface for Local`, `impl Show for Wrap[int]`,
    // `impl Show for int`, and `impl LocalIface for m.MacStruct` (all calling derived `l.Get()`)
    // must NOT be pulled into macro JIT even when `m.Helper()` actively uses `m.Iface` & `m.MacStruct`.
    let h2_src = r#"
        package h2
        type Scale interface { fn Mul(self) int }
        type Leaf struct { V int }
        impl Leaf {
            fn Base(self) int { return self.V + 3 }
        }
        impl Scale for Leaf {
            fn Mul(self) int { return self.Base() * 2 }
        }
        type PrimShow interface { fn Bonus(self) int }
        impl PrimShow for int {
            fn Bonus(self) int { return self + 1 }
        }
        fn UsePrim(p PrimShow) int { return p.Bonus() }
    "#;
    let h1_src = r#"
        package h1
        import h2 "h2"
        type Box struct { L h2.Leaf }
        impl Box {
            fn Compute(self) int {
                var p h2.PrimShow = 4
                return self.L.Mul() + h2.UsePrim(p)
            }
        }
        fn Make(v int) Box {
            return Box{L: h2.Leaf{V: v}}
        }
    "#;
    let mac_src = r#"
        package mac
        import h1 "h1"

        type Iface interface { fn Val(self) int }
        type MacStruct struct { V int }
        impl Iface for MacStruct {
            fn Val(self) int { return self.V + 5 }
        }
        fn Helper() int {
            var x Iface = MacStruct{V: 10}
            return x.Val() + h1.Make(6).Compute()
        }
        #[derive_macro]
        macro AddGet(item Ast) Ast {
            name := ast_name(item)
            src := "impl " + name + " { fn Get(self) int { return self.V + 50 } }"
            return ast_parse_decls(src)
        }
    "#;
    let main_src = r#"
        package main
        import m "a/mac"

        macro LocalTag() Ast {
            return ast_parse_expr(int_to_string(m.Helper() + 100))
        }

        #[derive(m.AddGet)]
        type Local struct { V int }

        type Wrap[T] struct { V T }
        type Show interface { fn Render(self) int }
        type LocalIface interface { fn ReadLocal(self) int }

        impl m.Iface for Local {
            fn Val(self) int { return self.Get() }
        }
        impl Show for Wrap[int] {
            fn Render(self) int {
                l := Local{V: self.V}
                return l.Get()
            }
        }
        impl Show for int {
            fn Render(self) int {
                l := Local{V: self}
                return l.Get()
            }
        }
        impl LocalIface for m.MacStruct {
            fn ReadLocal(self) int {
                l := Local{V: self.V}
                return l.Get()
            }
        }

        fn Run() int {
            l := Local{V: 1}
            w := Wrap[int]{V: 2}
            var si Show = 3
            ms := m.MacStruct{V: 4}
            // 51 + 52 + 53 + 54 + 138 = 348
            return l.Val() + w.Render() + si.Render() + ms.ReadLocal() + LocalTag!()
        }
    "#;

    let jit = mink_test_support::compile_jit_from_packages(&[
        ("h2/h2.mink", h2_src),
        ("h1/h1.mink", h1_src),
        ("a/mac/mac.mink", mac_src),
        ("main.mink", main_src),
    ]);
    assert_eq!(jit.call_i64("Run"), 348);

    let main_aot = format!("{main_src}\nfn main() {{ if Run() != 348 {{ panic(\"bad r4\") }} }}\n");
    let obj = mink_test_support::compile_object_from_packages(&[
        ("h2/h2.mink", h2_src),
        ("h1/h1.mink", h1_src),
        ("a/mac/mac.mink", mac_src),
        ("main.mink", &main_aot),
    ]);
    assert!(obj.len() > 256);
}

#[test]
fn diag_fix_c_object_safety_fn_type_mentioning_self() {
    let out = mink_driver::check_packages(&[
        (
            "dep/dep.mink",
            r#"
                package dep
                type BadFnSelf interface {
                    fn Apply(self, f fn(Self) int) int
                }
                type BadRetFnSelf interface {
                    fn Maker(self) fn() Self
                }
            "#,
        ),
        (
            "main.mink",
            r#"
                package main
                import d "dep"

                type Wrap interface {
                    fn Get(self) d.BadFnSelf
                    fn GetRet(self) d.BadRetFnSelf
                }

                fn Use(x d.BadFnSelf, y d.BadRetFnSelf) int {
                    return 0
                }

                fn Run() int { return 0 }
            "#,
        ),
    ]);
    assert!(out.has_errors());
    assert!(out.mir.is_none());
    let e0255_count = out
        .diagnostics
        .iter()
        .filter(|d| d.code.as_deref() == Some("E0255"))
        .count();
    assert_eq!(
        e0255_count, 4,
        "expected 4 E0255 diagnostics (Wrap.Get, Wrap.GetRet, Use x, Use y), got: {:?}",
        out.diagnostics
    );
}

// ============================================================================
// 10. Iteration 5 regression tests:
//     Cluster 1 (memoized subst.rs, overflow propagation, Chal7-D1/D2)
//     Cluster 2 (unified Layer 1 AST reachability + Layer 2 demand-driven JIT)
// ============================================================================

fn assert_elf_obj(obj: &[u8]) {
    assert!(
        obj.len() > 256 && obj.starts_with(b"\x7fELF"),
        "expected non-trivial ELF object, got {} bytes",
        obj.len()
    );
}

#[test]
fn exec_and_aot_cluster1_dag_assoc_fan10_dup11_d16_and_generic_body() {
    // 1. Fan10^3[Leaf].Out (d_subst_03), d_subst_06 (body.rs generic call),
    //    and d_subst_07 (mink-mir hidden local) — all shallow DAG projections
    //    that resolve in linear steps under memoization with zero TyId::ERROR.
    let fan_src = r#"
        package main

        type I interface {
            type Out
            fn Get(self) Self.Out
        }
        type Leaf struct { V int }
        impl I for Leaf {
            type Out = int
            fn Get(self) Self.Out { return self.V }
        }
        type Fan10[T I] struct { Inner T }
        impl[T I] I for Fan10[T] {
            type Out = fn(T.Out, T.Out, T.Out, T.Out, T.Out, T.Out, T.Out, T.Out, T.Out, T.Out) T.Out
            fn Get(self) Self.Out {
                return fn(a T.Out, b T.Out, c T.Out, d T.Out, e T.Out, f T.Out, g T.Out, h T.Out, i T.Out, j T.Out) T.Out {
                    return a
                }
            }
        }

        fn ApplyFan3(f Fan10[Fan10[Fan10[Leaf]]].Out, a Fan10[Fan10[Leaf]].Out, b Fan10[Leaf].Out, leaf int) int {
            r1 := f(a, a, a, a, a, a, a, a, a, a)
            r2 := r1(b, b, b, b, b, b, b, b, b, b)
            return r2(leaf, leaf, leaf, leaf, leaf, leaf, leaf, leaf, leaf, leaf)
        }

        fn GetOut[T I](x T) T.Out {
            return x.Get()
        }

        fn Hidden[T I](w Fan10[T], a T.Out) T.Out {
            var f Fan10[T].Out = w.Get()
            return f(a, a, a, a, a, a, a, a, a, a)
        }

        fn Run() int {
            l := Leaf{V: 11}
            w1 := Fan10[Leaf]{Inner: l}
            w2 := Fan10[Fan10[Leaf]]{Inner: w1}
            w3 := Fan10[Fan10[Fan10[Leaf]]]{Inner: w2}

            f1 := w1.Get()
            f2 := w2.Get()
            f3 := GetOut[Fan10[Fan10[Fan10[Leaf]]]](w3)

            // d_subst_03 + d_subst_06
            v1 := ApplyFan3(f3, f2, f1, 14)

            // d_subst_07: hidden `var f Fan10[T].Out` inside generic body instantiated with Fan10[Fan10[Leaf]]
            r2 := Hidden[Fan10[Fan10[Leaf]]](w3, f2)
            r1 := r2(f1, f1, f1, f1, f1, f1, f1, f1, f1, f1)
            v2 := r1(28, 28, 28, 28, 28, 28, 28, 28, 28, 28)
            return v1 + v2
        }
    "#;
    let fan_check = mink_driver::check_packages(&[("main.mink", fan_src)]);
    assert!(
        !fan_check.has_errors(),
        "Fan10^3 + d_subst_06/07 failed: {:?}",
        fan_check.diagnostics
    );
    let fan_mir = fan_check.mir.as_ref().expect("expected MIR for Fan10^3");
    for f in &fan_mir.functions {
        assert_ne!(f.return_ty, TyId::ERROR, "ERROR return_ty in {}", f.name);
        for l in &f.locals {
            assert_ne!(l.ty, TyId::ERROR, "ERROR local {} in {}", l.name, f.name);
        }
    }
    let jit_fan = mink_test_support::compile_jit_from_packages(&[("main.mink", fan_src)]);
    assert_eq!(jit_fan.call_i64("Run"), 42);
    let fan_aot = format!("{fan_src}\nfn main() {{ if Run() != 42 {{ panic(\"bad fan10\") }} }}\n");
    assert_elf_obj(&mink_test_support::compile_object_from_packages(&[(
        "main.mink",
        &fan_aot,
    )]));

    // 2. D16 (d_subst_04): 5 structs with 16-ary function repetition (16^4 = 65,536 unmemoized
    //    steps -> 5 memoized steps in Pass 1b), zero TyId::ERROR, JIT + AOT succeed.
    let d16_src = r#"
        package main

        type I interface {
            type Out
            fn Get(self) Self.Out
        }
        type D0 struct { V int }
        impl I for D0 {
            type Out = int
            fn Get(self) Self.Out { return self.V }
        }
        type D1 struct {}
        impl I for D1 {
            type Out = fn(D0.Out, D0.Out, D0.Out, D0.Out, D0.Out, D0.Out, D0.Out, D0.Out, D0.Out, D0.Out, D0.Out, D0.Out, D0.Out, D0.Out, D0.Out, D0.Out) D0.Out
            fn Get(self) Self.Out {
                return fn(a1 int, a2 int, a3 int, a4 int, a5 int, a6 int, a7 int, a8 int, a9 int, a10 int, a11 int, a12 int, a13 int, a14 int, a15 int, a16 int) int {
                    return a1 + a16
                }
            }
        }
        type D2 struct {}
        impl I for D2 {
            type Out = fn(D1.Out, D1.Out, D1.Out, D1.Out, D1.Out, D1.Out, D1.Out, D1.Out, D1.Out, D1.Out, D1.Out, D1.Out, D1.Out, D1.Out, D1.Out, D1.Out) D1.Out
            fn Get(self) Self.Out {
                return fn(a1 D1.Out, a2 D1.Out, a3 D1.Out, a4 D1.Out, a5 D1.Out, a6 D1.Out, a7 D1.Out, a8 D1.Out, a9 D1.Out, a10 D1.Out, a11 D1.Out, a12 D1.Out, a13 D1.Out, a14 D1.Out, a15 D1.Out, a16 D1.Out) D1.Out {
                    return a1
                }
            }
        }
        type D3 struct {}
        impl I for D3 {
            type Out = fn(D2.Out, D2.Out, D2.Out, D2.Out, D2.Out, D2.Out, D2.Out, D2.Out, D2.Out, D2.Out, D2.Out, D2.Out, D2.Out, D2.Out, D2.Out, D2.Out) D2.Out
            fn Get(self) Self.Out {
                return fn(a1 D2.Out, a2 D2.Out, a3 D2.Out, a4 D2.Out, a5 D2.Out, a6 D2.Out, a7 D2.Out, a8 D2.Out, a9 D2.Out, a10 D2.Out, a11 D2.Out, a12 D2.Out, a13 D2.Out, a14 D2.Out, a15 D2.Out, a16 D2.Out) D2.Out {
                    return a1
                }
            }
        }
        type D4 struct {}
        impl I for D4 {
            type Out = fn(D3.Out, D3.Out, D3.Out, D3.Out, D3.Out, D3.Out, D3.Out, D3.Out, D3.Out, D3.Out, D3.Out, D3.Out, D3.Out, D3.Out, D3.Out, D3.Out) D3.Out
            fn Get(self) Self.Out {
                return fn(a1 D3.Out, a2 D3.Out, a3 D3.Out, a4 D3.Out, a5 D3.Out, a6 D3.Out, a7 D3.Out, a8 D3.Out, a9 D3.Out, a10 D3.Out, a11 D3.Out, a12 D3.Out, a13 D3.Out, a14 D3.Out, a15 D3.Out, a16 D3.Out) D3.Out {
                    return a1
                }
            }
        }

        fn Run() int {
            f1 := (D1{}).Get()
            f2 := (D2{}).Get()
            f3 := (D3{}).Get()
            f4 := (D4{}).Get()
            r3 := f4(f3, f3, f3, f3, f3, f3, f3, f3, f3, f3, f3, f3, f3, f3, f3, f3)
            r2 := r3(f2, f2, f2, f2, f2, f2, f2, f2, f2, f2, f2, f2, f2, f2, f2, f2)
            r1 := r2(f1, f1, f1, f1, f1, f1, f1, f1, f1, f1, f1, f1, f1, f1, f1, f1)
            return r1(10, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 23)
        }
    "#;
    let d16_check = mink_driver::check_packages(&[("main.mink", d16_src)]);
    assert!(
        !d16_check.has_errors(),
        "D16 failed: {:?}",
        d16_check.diagnostics
    );
    let d16_mir = d16_check.mir.as_ref().expect("expected MIR for D16");
    for f in &d16_mir.functions {
        assert_ne!(f.return_ty, TyId::ERROR);
        for l in &f.locals {
            assert_ne!(l.ty, TyId::ERROR);
        }
    }
    let jit_d16 = mink_test_support::compile_jit_from_packages(&[("main.mink", d16_src)]);
    assert_eq!(jit_d16.call_i64("Run"), 33);
    let d16_aot = format!("{d16_src}\nfn main() {{ if Run() != 33 {{ panic(\"bad d16\") }} }}\n");
    assert_elf_obj(&mink_test_support::compile_object_from_packages(&[(
        "main.mink",
        &d16_aot,
    )]));

    // 3. Dup^11[Leaf].Out (d_subst_05 valid): 2^11 = 2,048 unmemoized paths -> 12 memoized steps,
    //    indexing 11 tuple levels yields concrete `int` cleanly in JIT + AOT.
    let dup11_src = r#"
        package main

        type I interface {
            type Out
            fn Get(self) Self.Out
        }
        type Leaf struct { V int }
        impl I for Leaf {
            type Out = int
            fn Get(self) Self.Out { return self.V }
        }
        type Dup[T I] struct { Inner T }
        impl[T I] I for Dup[T] {
            type Out = (T.Out, T.Out)
            fn Get(self) Self.Out {
                v := self.Inner.Get()
                return (v, v)
            }
        }

        fn Extract11(x Dup[Dup[Dup[Dup[Dup[Dup[Dup[Dup[Dup[Dup[Dup[Leaf]]]]]]]]]]].Out) int {
            return ((((((((((x.1).1).1).1).1).1).1).1).1).1).1
        }

        fn Run() int {
            d0 := Leaf{V: 77}
            d1 := Dup[Leaf]{Inner: d0}
            d2 := Dup[Dup[Leaf]]{Inner: d1}
            d3 := Dup[Dup[Dup[Leaf]]]{Inner: d2}
            d4 := Dup[Dup[Dup[Dup[Leaf]]]]{Inner: d3}
            d5 := Dup[Dup[Dup[Dup[Dup[Leaf]]]]]{Inner: d4}
            d6 := Dup[Dup[Dup[Dup[Dup[Dup[Leaf]]]]]]{Inner: d5}
            d7 := Dup[Dup[Dup[Dup[Dup[Dup[Dup[Leaf]]]]]]]{Inner: d6}
            d8 := Dup[Dup[Dup[Dup[Dup[Dup[Dup[Dup[Leaf]]]]]]]]{Inner: d7}
            d9 := Dup[Dup[Dup[Dup[Dup[Dup[Dup[Dup[Dup[Leaf]]]]]]]]]{Inner: d8}
            d10 := Dup[Dup[Dup[Dup[Dup[Dup[Dup[Dup[Dup[Dup[Leaf]]]]]]]]]]{Inner: d9}
            d11 := Dup[Dup[Dup[Dup[Dup[Dup[Dup[Dup[Dup[Dup[Dup[Leaf]]]]]]]]]]]{Inner: d10}
            return Extract11(d11.Get())
        }
    "#;
    let jit_dup = mink_test_support::compile_jit_from_packages(&[("main.mink", dup11_src)]);
    assert_eq!(jit_dup.call_i64("Run"), 77);
    let dup_aot =
        format!("{dup11_src}\nfn main() {{ if Run() != 77 {{ panic(\"bad dup11\") }} }}\n");
    assert_elf_obj(&mink_test_support::compile_object_from_packages(&[(
        "main.mink",
        &dup_aot,
    )]));
}

#[test]
fn diag_cluster1_dag_assoc_type_confusion_e0206_and_genuine_overflows_e0257() {
    // 1. Fan10^3 type confusion (d_subst_02 + d_subst_08): assigning fn result to string/int/bool
    //    must reject with >= 3 E0206 diagnostics and mir.is_none() (never silent TyId::ERROR).
    let fan_confuse = mink_driver::check_packages(&[(
        "main.mink",
        r#"
            package main

            type I interface {
                type Out
                fn Get(self) Self.Out
            }
            type Leaf struct { V int }
            impl I for Leaf {
                type Out = int
                fn Get(self) Self.Out { return self.V }
            }
            type Fan10[T I] struct { Inner T }
            impl[T I] I for Fan10[T] {
                type Out = fn(T.Out, T.Out, T.Out, T.Out, T.Out, T.Out, T.Out, T.Out, T.Out, T.Out) T.Out
                fn Get(self) Self.Out {
                    return fn(a T.Out, b T.Out, c T.Out, d T.Out, e T.Out, f T.Out, g T.Out, h T.Out, i T.Out, j T.Out) T.Out {
                        return a
                    }
                }
            }

            fn Bad(f Fan10[Fan10[Fan10[Leaf]]].Out, a Fan10[Fan10[Leaf]].Out) int {
                r := f(a, a, a, a, a, a, a, a, a, a)
                var as_str string = r
                var as_int int = r
                var as_bool bool = r
                return as_int
            }
            fn Run() int { return 0 }
        "#,
    )]);
    assert!(fan_confuse.has_errors());
    assert!(fan_confuse.mir.is_none());
    let fan_e0206 = fan_confuse
        .diagnostics
        .iter()
        .filter(|d| d.code.as_deref() == Some("E0206"))
        .count();
    assert!(
        fan_e0206 >= 3,
        "expected >= 3 E0206 diagnostics on Fan10^3 type confusion, got: {:?}",
        fan_confuse.diagnostics
    );

    // 2. Dup^11 tuple type confusion (d_subst_05 invalid): assigning indexed `int` to `string`
    //    must emit E0206 and never panic in mink-mir.
    let dup_confuse = mink_driver::check_packages(&[(
        "main.mink",
        r#"
            package main

            type I interface {
                type Out
                fn Get(self) Self.Out
            }
            type Leaf struct { V int }
            impl I for Leaf {
                type Out = int
                fn Get(self) Self.Out { return self.V }
            }
            type Dup[T I] struct { Inner T }
            impl[T I] I for Dup[T] {
                type Out = (T.Out, T.Out)
                fn Get(self) Self.Out {
                    v := self.Inner.Get()
                    return (v, v)
                }
            }

            fn Bad(x Dup[Dup[Dup[Dup[Dup[Dup[Dup[Dup[Dup[Dup[Dup[Leaf]]]]]]]]]]].Out) int {
                e := ((((((((((x.1).1).1).1).1).1).1).1).1).1).1
                var s string = e
                return len(s)
            }
            fn Run() int { return 0 }
        "#,
    )]);
    assert!(dup_confuse.has_errors());
    assert!(dup_confuse.mir.is_none());
    assert!(
        dup_confuse
            .diagnostics
            .iter()
            .any(|d| d.code.as_deref() == Some("E0206")),
        "expected E0206 on Dup^11 type confusion, got: {:?}",
        dup_confuse.diagnostics
    );

    // 3. Genuine depth > find_interface_impl limit (W^35[Leaf].Out) in direct signature AND
    //    body generic call, plus non-repeating growth (`Grow[T].Out = Grow[Grow[T]].Out`)
    //    must emit E0257/E0256 cleanly with mir.is_none().
    fn wrap_ty(inner: &str, n: usize) -> String {
        let mut s = inner.to_owned();
        for _ in 0..n {
            s = format!("W[{s}]");
        }
        s
    }
    fn wrap_val(base_var: &str, base_ty: &str, n: usize) -> String {
        let mut val = base_var.to_owned();
        let mut ty = base_ty.to_owned();
        for _ in 0..n {
            ty = format!("W[{ty}]");
            val = format!("{ty}{{Inner: {val}}}");
        }
        val
    }
    let w35_leaf = wrap_ty("Leaf", 35);
    let too_deep_sig_src = format!(
        r#"
        package main

        type I interface {{
            type Out
            fn Get(self) Self.Out
        }}
        type Leaf struct {{ V int }}
        impl I for Leaf {{
            type Out = int
            fn Get(self) Self.Out {{ return self.V }}
        }}
        type W[T I] struct {{ Inner T }}
        impl[T I] I for W[T] {{
            type Out = T.Out
            fn Get(self) Self.Out {{ return self.Inner.Get() }}
        }}

        fn TooDeep(x {w35_leaf}.Out) int {{ return 0 }}
        fn Run() int {{ return 0 }}
        "#
    );
    let too_deep_sig = mink_driver::check_packages(&[("main.mink", &too_deep_sig_src)]);
    assert!(too_deep_sig.has_errors());
    assert!(too_deep_sig.mir.is_none());
    assert!(
        too_deep_sig
            .diagnostics
            .iter()
            .any(|d| d.code.as_deref() == Some("E0257")),
        "expected E0257 for W^35[Leaf].Out signature, got: {:?}",
        too_deep_sig.diagnostics
    );

    // 4. Chained generic depth amplification exceeding MAX_ASSOC_SUBST_DEPTH (64) inside
    //    `mink-mir` hidden local (each hop is depth 25 < 32 in sema, reaching W^75[Leaf] in MIR)
    //    must cleanly emit E0257 with mir.is_none() and zero panics!
    let w25_t = wrap_ty("T", 25);
    let w25_leaf = wrap_ty("Leaf", 25);
    let mk_w25_t = wrap_val("x", "T", 25);
    let mk_w25_leaf = wrap_val("l", "Leaf", 25);
    let chained_mir_src = format!(
        r#"
        package main

        type I interface {{
            type Out
            fn Get(self) Self.Out
        }}
        type Leaf struct {{ V int }}
        impl I for Leaf {{
            type Out = int
            fn Get(self) Self.Out {{ return self.V }}
        }}
        type W[T I] struct {{ Inner T }}
        impl[T I] I for W[T] {{
            type Out = T.Out
            fn Get(self) Self.Out {{ return self.Inner.Get() }}
        }}

        fn F3[T I](x T) int {{
            var y T.Out = x.Get()
            return 0
        }}

        fn F2[T I](x T) int {{
            w := {mk_w25_t}
            return F3[{w25_t}](w)
        }}

        fn F1[T I](x T) int {{
            w := {mk_w25_t}
            return F2[{w25_t}](w)
        }}

        fn Run() int {{
            l := Leaf{{V: 1}}
            w := {mk_w25_leaf}
            return F1[{w25_leaf}](w)
        }}
        "#
    );
    let chained_out = mink_driver::check_packages(&[("main.mink", &chained_mir_src)]);
    assert!(
        chained_out.has_errors(),
        "expected chained W^75[Leaf] hidden local to fail with E0257"
    );
    assert!(chained_out.mir.is_none());
    assert!(
        chained_out
            .diagnostics
            .iter()
            .any(|d| d.code.as_deref() == Some("E0257")),
        "expected E0257 from mink-mir assoc overflow, got: {:?}",
        chained_out.diagnostics
    );
}

#[test]
fn diag_and_exec_cluster1_chal7_d2_blanket_impl_cycles_and_valid() {
    // Negative 1: Direct blanket self-cycle `impl[T I] I for T { type Out = T.Out }`.
    let direct_cycle = mink_driver::check_packages(&[(
        "main.mink",
        r#"
            package main

            type I interface {
                type Out
                fn Get(self) Self.Out
            }
            impl[T I] I for T {
                type Out = T.Out
                fn Get(self) Self.Out { return self.Get() }
            }
            fn Run() int { return 0 }
        "#,
    )]);
    assert!(direct_cycle.has_errors());
    assert!(direct_cycle.mir.is_none());
    assert!(
        direct_cycle
            .diagnostics
            .iter()
            .any(|d| d.code.as_deref() == Some("E0257")),
        "expected E0257 for direct blanket self-cycle, got: {:?}",
        direct_cycle.diagnostics
    );

    // Negative 2: Mutual blanket cycle `impl[T I] I for T { type A = T.B; type B = T.A }`.
    let mutual_cycle = mink_driver::check_packages(&[(
        "main.mink",
        r#"
            package main

            type I interface {
                type A
                type B
                fn GetA(self) Self.A
            }
            impl[T I] I for T {
                type A = T.B
                type B = T.A
                fn GetA(self) Self.A { return self.GetA() }
            }
            fn Run() int { return 0 }
        "#,
    )]);
    assert!(mutual_cycle.has_errors());
    assert!(mutual_cycle.mir.is_none());
    assert!(
        mutual_cycle
            .diagnostics
            .iter()
            .filter(|d| d.code.as_deref() == Some("E0257"))
            .count()
            >= 2,
        "expected >= 2 E0257 for mutual blanket cycle, got: {:?}",
        mutual_cycle.diagnostics
    );

    // Negative 3: Compound blanket self-cycle `type Out = (T.Out, int)`.
    let compound_cycle = mink_driver::check_packages(&[(
        "main.mink",
        r#"
            package main

            type I interface {
                type Out
                fn Get(self) Self.Out
            }
            impl[T I] I for T {
                type Out = (T.Out, int)
                fn Get(self) Self.Out { return self.Get() }
            }
            fn Run() int { return 0 }
        "#,
    )]);
    assert!(compound_cycle.has_errors());
    assert!(compound_cycle.mir.is_none());
    assert!(
        compound_cycle
            .diagnostics
            .iter()
            .any(|d| d.code.as_deref() == Some("E0257")),
        "expected E0257 for compound blanket cycle, got: {:?}",
        compound_cycle.diagnostics
    );

    // Negative 4: Wrapper-mediated blanket self-cycle `type Out = Wrap[T].Out` where `Wrap[U].Out = U.Out`.
    let wrapper_cycle = mink_driver::check_packages(&[(
        "main.mink",
        r#"
            package main

            type I interface {
                type Out
                fn Get(self) Self.Out
            }
            type J interface {
                type Out
                fn GetJ(self) Self.Out
            }
            type Wrap[U I] struct { Inner U }
            impl[U I] J for Wrap[U] {
                type Out = U.Out
                fn GetJ(self) Self.Out { return self.Inner.Get() }
            }
            impl[T I] I for T {
                type Out = Wrap[T].Out
                fn Get(self) Self.Out { return self.Get() }
            }
            fn Run() int { return 0 }
        "#,
    )]);
    assert!(wrapper_cycle.has_errors());
    assert!(wrapper_cycle.mir.is_none());
    assert!(
        wrapper_cycle
            .diagnostics
            .iter()
            .any(|d| d.code.as_deref() == Some("E0257")),
        "expected E0257 for wrapper-mediated blanket cycle, got: {:?}",
        wrapper_cycle.diagnostics
    );

    // Positive 1a: Valid forward same-interface blanket `impl[T I] I for T { type A = T.B; type B = int }`
    // (Round 1 defers `A = T.B` and resolves `B = int`; Round 2 resolves `A = int` via `scope.assoc_map`).
    let forward_same_iface = mink_driver::check_packages(&[(
        "main.mink",
        r#"
            package main

            type I interface {
                type A
                type B
                fn GetA(self) Self.A
            }
            impl[T I] I for T {
                type A = T.B
                type B = int
                fn GetA(self) Self.A { return 42 }
            }
            fn Run() int { return 0 }
        "#,
    )]);
    assert!(
        !forward_same_iface.has_errors(),
        "valid forward blanket `impl[T I] I for T {{ type A = T.B; type B = int }}` should compile cleanly, got: {:?}",
        forward_same_iface.diagnostics
    );
    assert!(forward_same_iface.mir.is_some());

    // Positive 1b: Executable forward sibling blanket `impl[T Base] I for T { type A = Self.B; type B = int }` (JIT + AOT).
    let forward_src = r#"
        package main

        type Base interface {
            fn Val(self) int
        }
        type I interface {
            type A
            type B
            fn GetA(self) Self.A
        }
        type Num struct { V int }
        impl Base for Num {
            fn Val(self) int { return self.V }
        }
        impl[T Base] I for T {
            type A = Self.B
            type B = int
            fn GetA(self) Self.A { return self.Val() + 7 }
        }

        fn Run() int {
            n := Num{V: 35}
            return n.GetA()
        }
    "#;
    let jit_fwd = mink_test_support::compile_jit_from_packages(&[("main.mink", forward_src)]);
    assert_eq!(jit_fwd.call_i64("Run"), 42);
    let fwd_aot =
        format!("{forward_src}\nfn main() {{ if Run() != 42 {{ panic(\"bad fwd\") }} }}\n");
    assert_elf_obj(&mink_test_support::compile_object_from_packages(&[(
        "main.mink",
        &fwd_aot,
    )]));

    // Positive 2: Valid cross-interface blanket `impl[T I1] I2 for T` with BOTH distinct name
    // (`type A = T.B`) and identical assoc name (`type Out = T.Out`) across distinct interfaces.
    let cross_src = r#"
        package main

        type I1 interface {
            type B
            type Out
            fn GetB(self) Self.B
            fn GetOut(self) Self.Out
        }
        type I2 interface {
            type A
            type Out
            fn FromI2(self) (Self.A, Self.Out)
        }
        type Box struct { V int }
        impl I1 for Box {
            type B = int
            type Out = int
            fn GetB(self) Self.B { return self.V + 10 }
            fn GetOut(self) Self.Out { return self.V + 20 }
        }
        impl[T I1] I2 for T {
            type A = T.B
            type Out = T.Out
            fn FromI2(self) (Self.A, Self.Out) {
                return (self.GetB(), self.GetOut())
            }
        }

        fn Run() int {
            b := Box{V: 6}
            pair := b.FromI2()
            return pair.0 + pair.1
        }
    "#;
    let jit_cross = mink_test_support::compile_jit_from_packages(&[("main.mink", cross_src)]);
    assert_eq!(jit_cross.call_i64("Run"), 42);
    let cross_aot =
        format!("{cross_src}\nfn main() {{ if Run() != 42 {{ panic(\"bad cross\") }} }}\n");
    assert_elf_obj(&mink_test_support::compile_object_from_packages(&[(
        "main.mink",
        &cross_aot,
    )]));
}

#[test]
fn exec_and_aot_cluster2_macro_helper_impls_b1_r5_chal8_d1_and_fmt_stringer() {
    // Covers p1_05 (primitive/slice/Option dot methods + cross-pkg h1->h2 prim impl),
    // p1_05b (primitive assoc `int.Out`), p1_06 (foreign-target helper return value),
    // p1_07 (foreign-target assoc `h1.Item.Out`), p1_08 (foreign-target default method),
    // p1_09 + p1_09b (cross-pkg `impl Ext for h1.Item` in otherwise-inactive `h2`),
    // transitive `main -> h3 -> h2`, and p1_11 (`std/fmt.Stringer` + unrelated RuntimeOnlyIface).
    let dm_src = r#"
        package dm
        #[derive_macro]
        macro AddGet(item Ast) Ast {
            name := ast_name(item)
            src := "impl " + name + " { fn Get(self) int { return self.V + 100 } }"
            return ast_parse_decls(src)
        }
    "#;
    let h1_src = r#"
        package h1

        type Item struct { V int }
        fn MakeItem(v int) Item {
            return Item{V: v}
        }
    "#;
    // h2 defines `impl PrimShow for int` AND `impl Ext for h1.Item` (with default method)
    // and is NOT directly referenced by name from `main` (tests p1_09b + transitive h3 -> h2!).
    let h2_src = r#"
        package h2
        import h1 "h1"

        type PrimShow interface {
            type Out
            fn Bonus(self) Self.Out
        }
        impl PrimShow for int {
            type Out = int
            fn Bonus(self) Self.Out { return self + 3 }
        }

        type Ext interface {
            fn ExtBase(self) int
            fn ExtDef(self) int { return self.ExtBase() + 4 }
        }
        impl Ext for h1.Item {
            fn ExtBase(self) int { return self.V + 2 }
        }
    "#;
    // h3 imports h2 so `main -> h3 -> h2` transitively reaches h2 without `main` importing h2!
    let h3_src = r#"
        package h3
        import h2 "h2"

        fn UsePrimDirect(n int) int {
            return n.Bonus()
        }
        fn TakePrimAssoc(x int.Out) int {
            return x + 1
        }
    "#;
    let main_src = r#"
        package main

        import "std/fmt"
        import dm "dm"
        import h1 "h1"
        import h3 "h3"

        type SliceShow interface { fn SumLen(self) int }
        impl SliceShow for []int {
            fn SumLen(self) int { return len(self) + 10 }
        }

        type OptShow interface { fn OptVal(self) int }
        impl OptShow for Option[int] {
            fn OptVal(self) int {
                match self {
                    Some(v) => { return v + 5 }
                    None => { return 0 }
                }
            }
        }

        type LocalIface interface {
            type Out
            fn Score(self) int
            fn Def(self) int { return self.Score() + 6 }
        }
        impl LocalIface for h1.Item {
            type Out = int
            fn Score(self) int { return self.V * 2 }
        }

        fn TakeForeignAssoc(x h1.Item.Out) int {
            return x + 7
        }

        #[derive(dm.AddGet)]
        type Derived struct { V int }

        type MyVal struct { V int }
        impl fmt.Stringer for MyVal {
            fn String(self) string { return "ok" }
        }

        type RuntimeOnlyIface interface { fn RtOnly(self) int }
        impl RuntimeOnlyIface for MyVal {
            fn RtOnly(self) int {
                d := Derived{V: self.V}
                return d.Get()
            }
        }

        macro Compute() Ast {
            n := 4
            p1 := h3.UsePrimDirect(n)          // 4 + 3 = 7 (p1_05 cross-pkg prim)
            p2 := h3.TakePrimAssoc(5)          // 5 + 1 = 6 (p1_05b prim assoc)
            xs := []int{1, 2, 3}
            p3 := xs.SumLen()                  // 3 + 10 = 13 (p1_05 slice)
            var o Option[int] = Some(8)
            p4 := o.OptVal()                   // 8 + 5 = 13 (p1_05 Option)
            it := h1.MakeItem(5)
            p5 := it.Score()                   // 5 * 2 = 10 (p1_06 foreign helper ret)
            p6 := it.Def()                     // 10 + 6 = 16 (p1_08 foreign default method)
            p7 := TakeForeignAssoc(3)          // 3 + 7 = 10 (p1_07 foreign assoc)
            p8 := it.ExtDef()                  // (5 + 2) + 4 = 11 (p1_09b + transitive h3->h2)
            s := fmt.Sprintf("%v", MyVal{V: 1})
            p9 := len(s)                       // 2 (p1_11 std/fmt.Stringer)
            // Total = 7 + 6 + 13 + 13 + 10 + 16 + 10 + 11 + 2 = 88
            total := p1 + p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9
            return ast_parse_expr(int_to_string(total))
        }

        fn Run() int {
            mv := MyVal{V: 12}
            // 88 + (12 + 100) = 200
            return Compute!() + mv.RtOnly()
        }
    "#;

    let pkgs = [
        ("dm/dm.mink", dm_src),
        ("h1/h1.mink", h1_src),
        ("h2/h2.mink", h2_src),
        ("h3/h3.mink", h3_src),
        ("main.mink", main_src),
    ];
    let jit = mink_test_support::compile_jit_from_packages(&pkgs);
    assert_eq!(jit.call_i64("Run"), 200);

    let main_aot = format!("{main_src}\nfn main() {{ if Run() != 200 {{ panic(\"bad d1\") }} }}\n");
    assert_elf_obj(&mink_test_support::compile_object_from_packages(&[
        ("dm/dm.mink", dm_src),
        ("h1/h1.mink", h1_src),
        ("h2/h2.mink", h2_src),
        ("h3/h3.mink", h3_src),
        ("main.mink", &main_aot),
    ]));

    // Also verify `p1_09` direct (non-transitive) import of otherwise-inactive `h2` (`main -> h2`)
    // AND `std/fmt.Print` / `fmt.Println` implicit Stringer emission.
    let p1_09b_main = r#"
        package main
        import "std/fmt"
        import h1 "h1"
        import h2 "h2"

        type SVal struct { V int }
        impl fmt.Stringer for SVal {
            fn String(self) string { return "hi" }
        }

        macro DirectH2() Ast {
            it := h1.MakeItem(10)
            s := fmt.Sprintf("%v", SVal{V: 1})
            // it.ExtDef() = (10 + 2) + 4 = 16; len(s) = 2 -> 18
            return ast_parse_expr(int_to_string(it.ExtDef() + len(s)))
        }

        fn Run() int { return DirectH2!() }
    "#;
    let jit_09b = mink_test_support::compile_jit_from_packages(&[
        ("h1/h1.mink", h1_src),
        ("h2/h2.mink", h2_src),
        ("main.mink", p1_09b_main),
    ]);
    assert_eq!(jit_09b.call_i64("Run"), 18);
}

#[test]
fn exec_and_aot_cluster2_chal8_d2_pattern_ident_unit_variants_and_tparam_bounds() {
    // Covers p1_13 (local unit variants shadowing helper fn and import alias),
    // Option `None` arm, foreign exported unit variant (top-level + nested inside Some),
    // push_type_params bound scoping `fn Foo[m m.Iface](x m)`, AND lowercase shadow control
    // verifying `match b { m => { return m.V } }` does NOT pull in `import m "dep_bad"`.
    let dm_src = r#"
        package dm
        #[derive_macro]
        macro AddGet(item Ast) Ast {
            name := ast_name(item)
            src := "impl " + name + " { fn Get(self) int { return self.V + 50 } }"
            return ast_parse_decls(src)
        }
    "#;
    let dep_blue_src = r#"
        package blue
        fn Val() int { return 20 }
    "#;
    let dep_iface_src = r#"
        package ifacepkg
        type Iface interface { fn Val(self) int }
        type Box struct { V int }
        impl Iface for Box {
            fn Val(self) int { return self.V + 1 }
        }
    "#;
    let dep_enum_src = r#"
        package foreign_enum
        type FColor enum { FRed; FGreen }
        fn MakeRed() FColor { return FColor.FRed }
    "#;
    // Unrelated package defining a lowercase unit variant `m` (unexported) AND
    // a runtime function using unexpanded `#[derive(dm.AddGet)]`.
    let dep_bad_src = r#"
        package dep_bad
        import dm "dm"
        type PrivEnum enum { m }
        #[derive(dm.AddGet)]
        type BadDerived struct { V int }
        fn V() int {
            b := BadDerived{V: 1}
            return b.Get()
        }
    "#;
    let main_src = r#"
        package main

        import Blue "blue"
        import ip "ifacepkg"
        import fe "foreign_enum"
        import m "dep_bad"

        type Color enum { Red; Blue }

        fn Red() int { return 10 }
        fn None() int { return 5 }
        fn FRed() int { return 7 }

        fn PickLocal(c Color) int {
            match c {
                Red => { return Red() }
                Blue => { return Blue.Val() }
            }
        }

        fn PickOpt(o Option[int]) int {
            match o {
                Some(v) => { return v }
                None => { return None() }
            }
        }

        fn PickForeignDirect(c fe.FColor) int {
            match c {
                FRed => { return FRed() }
                FGreen => { return 0 }
            }
        }

        fn PickForeignNested(o Option[fe.FColor]) int {
            match o {
                Some(FRed) => { return FRed() }
                Some(_) => { return 0 }
                None => { return 0 }
            }
        }

        // Type param `ip` shadows `import ip "ifacepkg"` in parameter/body scope,
        // while bound `ip.Iface` resolves in import scope!
        fn UseBound[ip ip.Iface](x ip) int {
            return x.Val()
        }

        type Holder struct { V int }
        fn ShadowLocal(h Holder) int {
            match h {
                m => { return m.V }
            }
        }

        macro Compute() Ast {
            a := PickLocal(Color.Red)                      // 10
            b := PickLocal(Color.Blue)                     // 20
            c := PickOpt(None)                             // 5
            d1 := PickForeignDirect(fe.MakeRed())          // 7
            d2 := PickForeignNested(Some(fe.MakeRed()))    // 7
            e := UseBound[ip.Box](ip.Box{V: 9})            // 10
            f := ShadowLocal(Holder{V: 8})                 // 8
            // 10 + 20 + 5 + 7 + 7 + 10 + 8 = 67
            return ast_parse_expr(int_to_string(a + b + c + d1 + d2 + e + f))
        }

        fn Run() int {
            // Runtime calls dep_bad.V() (1 + 50 = 51) + Compute!() (67) = 118
            return Compute!() + m.V()
        }
    "#;

    let pkgs = [
        ("dm/dm.mink", dm_src),
        ("blue/blue.mink", dep_blue_src),
        ("ifacepkg/ip.mink", dep_iface_src),
        ("foreign_enum/fe.mink", dep_enum_src),
        ("dep_bad/bad.mink", dep_bad_src),
        ("main.mink", main_src),
    ];
    let jit = mink_test_support::compile_jit_from_packages(&pkgs);
    assert_eq!(jit.call_i64("Run"), 118);

    let main_aot = format!("{main_src}\nfn main() {{ if Run() != 118 {{ panic(\"bad d2\") }} }}\n");
    assert_elf_obj(&mink_test_support::compile_object_from_packages(&[
        ("dm/dm.mink", dm_src),
        ("blue/blue.mink", dep_blue_src),
        ("ifacepkg/ip.mink", dep_iface_src),
        ("foreign_enum/fe.mink", dep_enum_src),
        ("dep_bad/bad.mink", dep_bad_src),
        ("main.mink", &main_aot),
    ]));
}

#[test]
fn exec_and_aot_cluster2_chal8_d3_d4_isolation_and_negative_control() {
    // 1. Positive isolation test covering ALL of:
    //    - Chal8-D3 (`p2_02` & `p2_02b`): `impl RuntimeOnlyIface for Shared` / `[]Shared` calling `d.Get()`
    //    - Same-block inherent `impl Shared` mixing pure `Ok`, runtime `BadRt` (`d.Get()`), and `BadMac` (`UseAll!()`)
    //    - Cross-pkg method-name isolation (`a/mac` calls `.Val()`, `main` defines `impl MainOnlyIface for m.MacStruct { fn Val ... }`)
    //    - Control: macro constructs `#[derive(Clone)]` struct `DerivedClone`, reads `.V` and calls pure `.Pure()`
    //    - Chal8-D4a (`p2_03`): `impl LocalIface for m.MacStruct { fn Compute ... d.Get() }` while macro calls `m.Other.Compute()`
    //    - Chal8-D4b (`p2_04`): `impl Show for int { fn Render ... use_derived(self) }` (1-hop helper + colliding hand-written `fn Get`) while macro uses `Show` only on `MacBox`
    let dm_src = r#"
        package dm
        #[derive_macro]
        macro AddGet(item Ast) Ast {
            name := ast_name(item)
            src := "impl " + name + " { fn Get(self) int { return self.V + 30 } }"
            return ast_parse_decls(src)
        }
    "#;
    let mac_src = r#"
        package mac

        type Iface interface { fn Val(self) int }
        type MacStruct struct { V int }
        impl Iface for MacStruct {
            fn Val(self) int { return self.V + 1 }
        }
        type Other struct { V int }
        fn HelperVal() int {
            ms := MacStruct{V: 9}
            return ms.Val()
        }
    "#;
    let main_src = r#"
        package main

        import dm "dm"
        import m "a/mac"

        #[derive(dm.AddGet)]
        type Derived struct { V int }

        // Colliding hand-written `fn Get` on an unrelated struct proves Layer 2
        // does not rely on any fragile untyped unknown-method heuristic.
        type HandGet struct { V int }
        impl HandGet {
            fn Get(self) int { return self.V + 2 }
        }

        // Control: macro constructs a `#[derive(Clone)]` struct and reads fields / pure method.
        #[derive(Clone)]
        type DerivedClone struct { V int }
        impl DerivedClone {
            fn Pure(self) int { return self.V + 3 }
        }

        type Shared struct { V int }
        impl Shared {
            fn Ok(self) int { return self.V + 4 }
            fn BadRt(self) int {
                d := Derived{V: self.V}
                return d.Get()
            }
            fn BadMac(self) int {
                return UseAll!()
            }
        }

        type RuntimeOnlyIface interface { fn RuntimeMethod(self) int }
        impl RuntimeOnlyIface for Shared {
            fn RuntimeMethod(self) int {
                d := Derived{V: self.V}
                return d.Get()
            }
        }
        impl RuntimeOnlyIface for []Shared {
            fn RuntimeMethod(self) int {
                d := Derived{V: len(self)}
                return d.Get()
            }
        }

        // Cross-package method-name isolation (`a/mac` calls `.Val()`, main's macro does NOT).
        type MainOnlyIface interface { fn Val(self) int }
        impl MainOnlyIface for m.Other {
            fn Val(self) int {
                d := Derived{V: self.V}
                return d.Get()
            }
        }

        // p2_03: macro uses `m.MacStruct.V` and `m.Other.Compute()`, never `m.MacStruct.Compute()`.
        type LocalIface interface { fn Compute(self) int }
        impl LocalIface for m.Other {
            fn Compute(self) int { return self.V + 5 }
        }
        impl LocalIface for m.MacStruct {
            fn Compute(self) int {
                d := Derived{V: self.V}
                return d.Get()
            }
        }

        // p2_04 with 1-hop helper indirection: macro uses `Show` ONLY on `MacBox`, never `int`.
        fn use_derived(n int) int {
            d := Derived{V: n}
            return d.Get()
        }
        type Show interface { fn Render(self) int }
        type MacBox struct { V int }
        impl Show for MacBox {
            fn Render(self) int { return self.V + 6 }
        }
        impl Show for int {
            fn Render(self) int { return use_derived(self) }
        }

        macro UseAll() Ast {
            s := Shared{V: 10}
            dc := DerivedClone{V: 7}
            ms := m.MacStruct{V: 2}
            o := m.Other{V: 8}
            var sh Show = MacBox{V: 4}
            hg := HandGet{V: 1}
            // s.Ok()=14, dc.V+dc.Pure()=7+10=17, ms.V=2, o.Compute()=13,
            // sh.Render()=10, m.HelperVal()=10, hg.Get()=3 -> sum = 69
            total := s.Ok() + dc.V + dc.Pure() + ms.V + o.Compute() + sh.Render() + m.HelperVal() + hg.Get()
            return ast_parse_expr(int_to_string(total))
        }

        fn Run() int {
            s := Shared{V: 1}
            xs := []Shared{s, s}
            dc := DerivedClone{V: 5}
            dc2 := dc.Clone()
            ms := m.MacStruct{V: 3}
            o := m.Other{V: 2}
            var si Show = 4
            // UseAll!()=69, s.BadRt()=31, s.BadMac()=69, s.RuntimeMethod()=31,
            // xs.RuntimeMethod()=32, dc2.V=5, ms.Compute()=33, o.Val()=32, si.Render()=34
            // total = 69 + 31 + 69 + 31 + 32 + 5 + 33 + 32 + 34 = 336
            return UseAll!() + s.BadRt() + s.BadMac() + s.RuntimeMethod() + xs.RuntimeMethod() + dc2.V + ms.Compute() + o.Val() + si.Render()
        }
    "#;

    let pkgs = [
        ("dm/dm.mink", dm_src),
        ("a/mac/mac.mink", mac_src),
        ("main.mink", main_src),
    ];
    let jit = mink_test_support::compile_jit_from_packages(&pkgs);
    assert_eq!(jit.call_i64("Run"), 336);

    let main_aot =
        format!("{main_src}\nfn main() {{ if Run() != 336 {{ panic(\"bad d3d4\") }} }}\n");
    assert_elf_obj(&mink_test_support::compile_object_from_packages(&[
        ("dm/dm.mink", dm_src),
        ("a/mac/mac.mink", mac_src),
        ("main.mink", &main_aot),
    ]));

    // 2. Negative controls proving Layer 2 NEVER suppresses a real error when a macro
    //    actually invokes `42.Render()` or coerces `var s Show = 42; s.Render()`.
    let bad_direct = mink_driver::check_packages(&[
        ("dm/dm.mink", dm_src),
        (
            "main.mink",
            r#"
                package main
                import dm "dm"

                #[derive(dm.AddGet)]
                type Derived struct { V int }

                fn use_derived(n int) int {
                    d := Derived{V: n}
                    return d.Get()
                }
                type Show interface { fn Render(self) int }
                impl Show for int {
                    fn Render(self) int { return use_derived(self) }
                }

                macro BadDirect() Ast {
                    n := 42
                    return ast_parse_expr(int_to_string(n.Render()))
                }
                fn Run() int { return BadDirect!() }
            "#,
        ),
    ]);
    assert!(bad_direct.has_errors());
    assert!(bad_direct.mir.is_none());
    assert!(
        bad_direct
            .diagnostics
            .iter()
            .any(|d| d.code.as_deref() == Some("E0233")),
        "expected E0233 when macro directly invokes 42.Render() -> d.Get(), got: {:?}",
        bad_direct.diagnostics
    );

    let bad_coerced = mink_driver::check_packages(&[
        ("dm/dm.mink", dm_src),
        (
            "main.mink",
            r#"
                package main
                import dm "dm"

                #[derive(dm.AddGet)]
                type Derived struct { V int }

                type Show interface { fn Render(self) int }
                impl Show for int {
                    fn Render(self) int {
                        d := Derived{V: self}
                        return d.Get()
                    }
                }

                macro BadCoerced() Ast {
                    var s Show = 42
                    return ast_parse_expr(int_to_string(s.Render()))
                }
                fn Run() int { return BadCoerced!() }
            "#,
        ),
    ]);
    assert!(bad_coerced.has_errors());
    assert!(bad_coerced.mir.is_none());
    assert!(
        bad_coerced
            .diagnostics
            .iter()
            .any(|d| d.code.as_deref() == Some("E0233")),
        "expected E0233 when macro coerces `var s Show = 42` -> d.Get(), got: {:?}",
        bad_coerced.diagnostics
    );
}

#[test]
fn exec_and_aot_cluster1_chal9_d1_d2_deep_dag_escape_display_mangle_mir() {
    use std::time::Instant;

    // 1. Chal9-D1: `Dup^25[Leaf].Out` in `check_packages` completes in O(|DAG|) (< 1s)
    //    instead of O(2^25) hang in `EscapeAnalyzer::ty_can_hold_ptr` & `layout_of`.
    let mut dup25_ty = String::from("Leaf");
    for _ in 0..25 {
        dup25_ty = format!("Dup[{dup25_ty}]");
    }
    let mut extract_expr = String::from("x");
    for _ in 0..25 {
        extract_expr = format!("({extract_expr}).1");
    }
    let dup25_src = format!(
        r#"
            package main

            type I interface {{
                type Out
                fn Get(self) Self.Out
            }}
            type Leaf struct {{ V int }}
            impl I for Leaf {{
                type Out = int
                fn Get(self) Self.Out {{ return self.V }}
            }}
            type Dup[T I] struct {{ Inner T }}
            impl[T I] I for Dup[T] {{
                type Out = (T.Out, T.Out)
                fn Get(self) Self.Out {{
                    v := self.Inner.Get()
                    return (v, v)
                }}
            }}
            fn Extract(x {dup25_ty}.Out) int {{
                return {extract_expr}
            }}
            fn Run() int {{ return 7 }}
        "#
    );
    let t_dup = Instant::now();
    let dup_res = mink_driver::check_packages(&[("main.mink", &dup25_src)]);
    let dup_elapsed = t_dup.elapsed();
    assert!(
        !dup_res.has_errors(),
        "Dup^25 check_packages failed: {:?}",
        dup_res.diagnostics
    );
    assert!(
        dup_elapsed.as_secs_f64() < 1.0,
        "Dup^25 check_packages should complete in < 1s, took {dup_elapsed:?}"
    );
    let dup_mir = dup_res.mir.as_ref().expect("Dup^25 MIR expected");
    let dup_mir_text = mink_mir::format_package(dup_mir);
    assert!(
        dup_mir_text.len() < 16_384,
        "format_mir on Dup^25 must stay bounded, got {} bytes",
        dup_mir_text.len()
    );

    // 2. Chal9-D2: `Fan10^10[Leaf].Out` direct `E0206` (`display`) stays bounded & fast,
    //    and valid `Id[Fan10^10[Leaf].Out](f)` (`mangle` + `format_mir` + JIT + AOT) stays compact & fast.
    let mut fan10_ty = String::from("Leaf");
    for _ in 0..10 {
        fan10_ty = format!("Fan10[{fan10_ty}]");
    }
    let fan_header = r#"
        package main

        type I interface {
            type Out
            fn Dummy(self) int
        }
        type Leaf struct { V int }
        impl I for Leaf {
            type Out = int
            fn Dummy(self) int { return self.V }
        }
        type Fan10[T I] struct { Inner T }
        impl[T I] I for Fan10[T] {
            type Out = fn(T.Out, T.Out, T.Out, T.Out, T.Out, T.Out, T.Out, T.Out, T.Out, T.Out) T.Out
            fn Dummy(self) int { return 0 }
        }
    "#;

    let fan_bad_src = format!(
        r#"{fan_header}
        fn Bad(f {fan10_ty}.Out) int {{
            var x int = f
            return x
        }}
        fn Run() int {{ return 0 }}
        "#
    );
    let t_bad = Instant::now();
    let bad_res = mink_driver::check_packages(&[("main.mink", &fan_bad_src)]);
    let bad_elapsed = t_bad.elapsed();
    assert!(bad_res.has_errors());
    assert!(bad_res.mir.is_none());
    assert!(
        bad_elapsed.as_secs_f64() < 1.0,
        "Fan10^10 E0206 display should complete in < 1s, took {bad_elapsed:?}"
    );
    let e0206 = bad_res
        .diagnostics
        .iter()
        .find(|d| d.code.as_deref() == Some("E0206"))
        .expect("expected E0206 on Fan10^10 type mismatch");
    assert!(
        e0206.message.len() <= 4096,
        "E0206 display message must stay <= 4096 bytes, got {}",
        e0206.message.len()
    );
    assert!(
        e0206.message.contains("..."),
        "expected truncated `...` in Fan10^10 E0206 message, got: {}",
        e0206.message
    );

    let fan_ok_src = format!(
        r#"{fan_header}
        fn Id[T](x T) T {{ return x }}
        fn Use(f {fan10_ty}.Out) {fan10_ty}.Out {{
            return Id[{fan10_ty}.Out](f)
        }}
        fn Run() int {{ return 42 }}
        "#
    );
    let t_ok = Instant::now();
    let ok_res = mink_driver::check_packages(&[("main.mink", &fan_ok_src)]);
    let ok_elapsed = t_ok.elapsed();
    assert!(
        !ok_res.has_errors(),
        "valid Id[Fan10^10] failed: {:?}",
        ok_res.diagnostics
    );
    assert!(
        ok_elapsed.as_secs_f64() < 1.0,
        "valid Id[Fan10^10] should complete in < 1s, took {ok_elapsed:?}"
    );
    let ok_mir = ok_res.mir.as_ref().expect("Fan10^10 MIR expected");
    let id_fn = ok_mir
        .functions
        .iter()
        .find(|f| f.name.starts_with("Id__"))
        .expect("expected monomorphized Id__ function");
    assert!(
        id_fn.name.starts_with("Id__dag_") && id_fn.name.len() <= 128,
        "expected compact DAG-hashed mangled symbol, got `{}`",
        id_fn.name
    );
    assert!(
        id_fn
            .name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_'),
        "mangled symbol `{}` must be identifier-safe",
        id_fn.name
    );
    let ok_mir_text = mink_mir::format_package(ok_mir);
    assert!(
        ok_mir_text.len() < 16_384,
        "format_mir on Fan10^10 must stay bounded, got {} bytes",
        ok_mir_text.len()
    );

    let jit = mink_test_support::compile_jit_from_packages(&[("main.mink", &fan_ok_src)]);
    assert_eq!(jit.call_i64("Run"), 42);

    let fan_aot =
        format!("{fan_ok_src}\nfn main() {{ if Run() != 42 {{ panic(\"bad fan10\") }} }}\n");
    assert_elf_obj(&mink_test_support::compile_object_from_packages(&[(
        "main.mink",
        &fan_aot,
    )]));
}

#[test]
fn exec_and_aot_cluster1_chal9_d4_generic_struct_and_enum_assoc_fields() {
    let src = r#"
        package main

        type I interface {
            type Out
            fn Get(self) Self.Out
        }
        type Leaf struct { V int }
        impl I for Leaf {
            type Out = int
            fn Get(self) Self.Out { return self.V }
        }
        type PairLeaf struct { A int; B int }
        impl I for PairLeaf {
            type Out = (int, int)
            fn Get(self) Self.Out { return (self.A, self.B) }
        }

        type Solo[T I] struct { F T.Out }
        type Holder[T I] struct { F T.Out; Tag int }
        type BoxEnum[T I] enum {
            Val(T.Out, int)
            Empty
        }

        fn RunSolo() int {
            s := Solo[Leaf]{F: 42}
            return s.F
        }

        fn RunHolder() int {
            h := Holder[Leaf]{F: 5, Tag: 100}
            return h.F + h.Tag
        }

        fn RunPairHolder() int {
            h := Holder[PairLeaf]{F: (100, 40), Tag: 200}
            return h.F.0 + h.F.1 + h.Tag
        }

        fn RunEnum() int {
            e := BoxEnum[Leaf].Val(5, 200)
            match e {
                Val(a, b) => { return a + b }
                Empty => { return -1 }
            }
        }

        fn RunPairEnum() int {
            e := BoxEnum[PairLeaf].Val((10, 20), 300)
            match e {
                Val(p, b) => { return p.0 + p.1 + b }
                Empty => { return -1 }
            }
        }
    "#;

    let jit = mink_test_support::compile_jit_from_packages(&[("main.mink", src)]);
    assert_eq!(jit.call_i64("RunSolo"), 42);
    assert_eq!(jit.call_i64("RunHolder"), 105);
    assert_eq!(jit.call_i64("RunPairHolder"), 340);
    assert_eq!(jit.call_i64("RunEnum"), 205);
    assert_eq!(jit.call_i64("RunPairEnum"), 330);

    let aot_src = format!(
        "{src}\nfn main() {{ if RunSolo() != 42 || RunHolder() != 105 || RunPairHolder() != 340 || RunEnum() != 205 || RunPairEnum() != 330 {{ panic(\"bad d4\") }} }}\n"
    );
    assert_elf_obj(&mink_test_support::compile_object_from_packages(&[(
        "main.mink",
        &aot_src,
    )]));
}

#[test]
fn exec_and_aot_cluster2_chal10_d1_ambiguous_pat_binding_vs_import_alias() {
    let h_src = r#"
        package h
        fn Unused() int { return 999 }
    "#;

    // a09: local private unit enum variant `h` + `import h "h"` + `Some(h) => h.Score()`
    let a09_main = r#"
        package main
        import h "h"

        type dummy enum { h }
        type Box struct { V int }
        impl Box { fn Score(self) int { return self.V + 7 } }

        fn eval(o Option[Box]) int {
            match o {
                Some(h) => { return h.Score() }
                None => { return 0 }
            }
        }
        macro Eval() Ast {
            return ast_parse_expr(int_to_string(eval(Some(Box{V: 10}))))
        }
        fn Run() int { return Eval!() }
    "#;
    let jit_a09 = mink_test_support::compile_jit_from_packages(&[
        ("h/h.mink", h_src),
        ("main.mink", a09_main),
    ]);
    assert_eq!(jit_a09.call_i64("Run"), 17);
    let a09_aot = format!("{a09_main}\nfn main() {{ if Run() != 17 {{ panic(\"bad a09\") }} }}\n");
    assert_elf_obj(&mink_test_support::compile_object_from_packages(&[
        ("h/h.mink", h_src),
        ("main.mink", &a09_aot),
    ]));

    // a17: imported exported unit enum variant `Tag` + `import Tag "h"` + `Some(Tag) => Tag.Score()`
    let dep_enum_src = r#"
        package dep_enum
        type Marker enum { Tag; Other }
    "#;
    let a17_main = r#"
        package main
        import Tag "h"
        import de "dep_enum"

        type Box struct { V int }
        impl Box { fn Score(self) int { return self.V + 8 } }

        fn eval(o Option[Box]) int {
            match o {
                Some(Tag) => { return Tag.Score() }
                None => { return 0 }
            }
        }
        fn keep_dep(m de.Marker) int {
            match m {
                Tag => { return 1 }
                Other => { return 2 }
            }
        }
        macro Eval() Ast {
            return ast_parse_expr(int_to_string(eval(Some(Box{V: 10}))))
        }
        fn Run() int { return Eval!() + keep_dep(de.Marker.Tag) - 1 }
    "#;
    let jit_a17 = mink_test_support::compile_jit_from_packages(&[
        ("h/h.mink", h_src),
        ("dep_enum/de.mink", dep_enum_src),
        ("main.mink", a17_main),
    ]);
    assert_eq!(jit_a17.call_i64("Run"), 18);
    let a17_aot = format!("{a17_main}\nfn main() {{ if Run() != 18 {{ panic(\"bad a17\") }} }}\n");
    assert_elf_obj(&mink_test_support::compile_object_from_packages(&[
        ("h/h.mink", h_src),
        ("dep_enum/de.mink", dep_enum_src),
        ("main.mink", &a17_aot),
    ]));
}

#[test]
fn exec_and_aot_cluster2_chal10_d2_program_wide_active_pkg_interface_impls() {
    let h1_src = r#"
        package h1
        type Item struct { V int }
    "#;

    // a08a: sibling pkg `h3` calls `x.ExtVal()` implemented in `h2` (`impl Ext for h1.Item`)
    let h2_a08a = r#"
        package h2
        import h1 "h1"
        type Ext interface { fn ExtVal(self) int }
        impl Ext for h1.Item { fn ExtVal(self) int { return self.V + 9 } }
    "#;
    let h3_a08a = r#"
        package h3
        import h1 "h1"
        fn UseExt(x h1.Item) int { return x.ExtVal() }
    "#;
    let main_a08a = r#"
        package main
        import h1 "h1"
        import h2 "h2"
        import h3 "h3"
        macro Eval() Ast {
            return ast_parse_expr(int_to_string(h3.UseExt(h1.Item{V: 10})))
        }
        fn Run() int {
            var e h2.Ext = h1.Item{V: 1}
            return Eval!() + e.ExtVal() - 10
        }
    "#;
    let jit_a08a = mink_test_support::compile_jit_from_packages(&[
        ("h1/h1.mink", h1_src),
        ("h2/h2.mink", h2_a08a),
        ("h3/h3.mink", h3_a08a),
        ("main.mink", main_a08a),
    ]);
    assert_eq!(jit_a08a.call_i64("Run"), 19);
    let aot_a08a =
        format!("{main_a08a}\nfn main() {{ if Run() != 19 {{ panic(\"bad a08a\") }} }}\n");
    assert_elf_obj(&mink_test_support::compile_object_from_packages(&[
        ("h1/h1.mink", h1_src),
        ("h2/h2.mink", h2_a08a),
        ("h3/h3.mink", h3_a08a),
        ("main.mink", &aot_a08a),
    ]));

    // a08b: sibling pkg `h3` projects `h1.Item.Out` implemented in `h2`
    let h2_a08b = r#"
        package h2
        import h1 "h1"
        type Ext interface {
            type Out
            fn Make(self) Self.Out
        }
        impl Ext for h1.Item {
            type Out = int
            fn Make(self) Self.Out { return self.V }
        }
    "#;
    let h3_a08b = r#"
        package h3
        import h1 "h1"
        fn UseAssoc(x h1.Item.Out) int { return x + 2 }
    "#;
    let main_a08b = r#"
        package main
        import h1 "h1"
        import h2 "h2"
        import h3 "h3"
        macro Eval() Ast {
            return ast_parse_expr(int_to_string(h3.UseAssoc(40)))
        }
        fn Run() int {
            it := h1.Item{V: 1}
            return Eval!() + it.Make() - 1
        }
    "#;
    let jit_a08b = mink_test_support::compile_jit_from_packages(&[
        ("h1/h1.mink", h1_src),
        ("h2/h2.mink", h2_a08b),
        ("h3/h3.mink", h3_a08b),
        ("main.mink", main_a08b),
    ]);
    assert_eq!(jit_a08b.call_i64("Run"), 42);
    let aot_a08b =
        format!("{main_a08b}\nfn main() {{ if Run() != 42 {{ panic(\"bad a08b\") }} }}\n");
    assert_elf_obj(&mink_test_support::compile_object_from_packages(&[
        ("h1/h1.mink", h1_src),
        ("h2/h2.mink", h2_a08b),
        ("h3/h3.mink", h3_a08b),
        ("main.mink", &aot_a08b),
    ]));

    // a18: helper `h1.UseItem(x)` calls `x.Score()` implemented in `main` (`impl Ext for h1.Item`)
    let h1_a18 = r#"
        package h1
        type Item struct { V int }
        fn UseItem(x Item) int { return x.Score() }
    "#;
    let main_a18 = r#"
        package main
        import h1 "h1"
        type Ext interface { fn Score(self) int }
        impl Ext for h1.Item { fn Score(self) int { return self.V + 5 } }
        macro Eval() Ast {
            return ast_parse_expr(int_to_string(h1.UseItem(h1.Item{V: 10})))
        }
        fn Run() int { return Eval!() }
    "#;
    let jit_a18 = mink_test_support::compile_jit_from_packages(&[
        ("h1/h1.mink", h1_a18),
        ("main.mink", main_a18),
    ]);
    assert_eq!(jit_a18.call_i64("Run"), 15);
    let aot_a18 = format!("{main_a18}\nfn main() {{ if Run() != 15 {{ panic(\"bad a18\") }} }}\n");
    assert_elf_obj(&mink_test_support::compile_object_from_packages(&[
        ("h1/h1.mink", h1_a18),
        ("main.mink", &aot_a18),
    ]));
}

#[test]
fn exec_and_aot_cluster2_chal10_d3_direct_non_default_iface_call_per_method_discovery() {
    let dm_src = r#"
        package dm
        #[derive_macro]
        macro AddGet(item Ast) Ast {
            name := ast_name(item)
            src := "impl " + name + " { fn Get(self) int { return self.V + 30 } }"
            return ast_parse_decls(src)
        }
    "#;
    let main_src = r#"
        package main
        import dm "dm"

        #[derive(dm.AddGet)]
        type Derived struct { V int }

        type Base interface { fn BaseVal(self) int }
        type Leaf struct { V int }
        impl Base for Leaf { fn BaseVal(self) int { return self.V + 2 } }

        type Dual interface {
            fn Pure(self) int
            fn RuntimeOnly(self) int
        }

        // Non-generic multi-method impl (`a11`)
        type Thing struct { V int }
        impl Dual for Thing {
            fn Pure(self) int { return self.V + 1 }
            fn RuntimeOnly(self) int {
                d := Derived{V: self.V}
                return d.Get()
            }
        }

        // Generic multi-method impl verifying sub-proof `(Leaf, Base)` IS still discovered
        // on direct `w.Pure()` while unused sibling `RuntimeOnly` stays unchecked.
        type Wrap[U Base] struct { Inner U }
        impl[U Base] Dual for Wrap[U] {
            fn Pure(self) int { return self.Inner.BaseVal() + 3 }
            fn RuntimeOnly(self) int {
                d := Derived{V: self.Inner.BaseVal()}
                return d.Get()
            }
        }

        macro Eval() Ast {
            t := Thing{V: 9}
            w := Wrap[Leaf]{Inner: Leaf{V: 5}}
            // t.Pure()=10, w.Pure()=(5+2)+3=10 -> 20
            return ast_parse_expr(int_to_string(t.Pure() + w.Pure()))
        }

        fn Run() int {
            t := Thing{V: 4}
            w := Wrap[Leaf]{Inner: Leaf{V: 3}}
            // Eval!()=20, t.RuntimeOnly()=34, w.RuntimeOnly()=35 -> 89
            return Eval!() + t.RuntimeOnly() + w.RuntimeOnly()
        }
    "#;
    let jit = mink_test_support::compile_jit_from_packages(&[
        ("dm/dm.mink", dm_src),
        ("main.mink", main_src),
    ]);
    assert_eq!(jit.call_i64("Run"), 89);

    let aot_src = format!("{main_src}\nfn main() {{ if Run() != 89 {{ panic(\"bad a11\") }} }}\n");
    assert_elf_obj(&mink_test_support::compile_object_from_packages(&[
        ("dm/dm.mink", dm_src),
        ("main.mink", &aot_src),
    ]));
}

#[test]
fn exec_and_aot_cluster2_chal10_d4_pre_expansion_impl_signature_filter() {
    // 1. a10a: `MakeGen!()` generates `Generated` + `impl Show for int { type Out = Generated }`
    let a10a_src = r#"
        package main

        macro MakeGen() Ast {
            return ast_parse_decls("type Generated struct { X int }")
        }
        MakeGen!()

        type Show interface {
            type Out
            fn Render(self) Self.Out
        }
        type MacBox struct { V int }
        impl Show for MacBox {
            type Out = int
            fn Render(self) Self.Out { return self.V + 5 }
        }
        impl Show for int {
            type Out = Generated
            fn Render(self) Self.Out { return Generated{X: self + 10} }
        }

        macro Eval() Ast {
            m := MacBox{V: 7}
            return ast_parse_expr(int_to_string(m.Render()))
        }
        fn Run() int {
            var n int = 4
            g := n.Render()
            return Eval!() + g.X
        }
    "#;
    let jit_a10a = mink_test_support::compile_jit_from_packages(&[("main.mink", a10a_src)]);
    assert_eq!(jit_a10a.call_i64("Run"), 26);
    let aot_a10a =
        format!("{a10a_src}\nfn main() {{ if Run() != 26 {{ panic(\"bad a10a\") }} }}\n");
    assert_elf_obj(&mink_test_support::compile_object_from_packages(&[(
        "main.mink",
        &aot_a10a,
    )]));

    // 2. a10b: `MakeGen!()` generates `Generated` + `impl Shared { fn Render(self) Generated }`
    let a10b_src = r#"
        package main

        macro MakeGen() Ast {
            return ast_parse_decls("type Generated struct { X int }")
        }
        MakeGen!()

        type Shared struct { V int }
        impl Shared {
            fn Ok(self) int { return self.V + 1 }
            fn Render(self) Generated { return Generated{X: self.V + 10} }
        }
        type Other struct { V int }
        impl Other {
            fn Render(self) int { return self.V * 2 }
        }

        macro Eval() Ast {
            s := Shared{V: 5}
            o := Other{V: 10}
            return ast_parse_expr(int_to_string(s.Ok() + o.Render()))
        }
        fn Run() int {
            s := Shared{V: 4}
            g := s.Render()
            return Eval!() + g.X
        }
    "#;
    let jit_a10b = mink_test_support::compile_jit_from_packages(&[("main.mink", a10b_src)]);
    assert_eq!(jit_a10b.call_i64("Run"), 40);
    let aot_a10b =
        format!("{a10b_src}\nfn main() {{ if Run() != 40 {{ panic(\"bad a10b\") }} }}\n");
    assert_elf_obj(&mink_test_support::compile_object_from_packages(&[(
        "main.mink",
        &aot_a10b,
    )]));

    // 3. Negative controls: a macro calling a skipped method OR using an undefined type in its own
    //    body MUST still fail cleanly with diagnostics.
    let bad_call_src = r#"
        package main
        macro MakeGen() Ast {
            return ast_parse_decls("type Generated struct { X int }")
        }
        MakeGen!()
        type Shared struct { V int }
        impl Shared {
            fn Render(self) Generated { return Generated{X: self.V} }
        }
        macro BadEval() Ast {
            s := Shared{V: 5}
            g := s.Render()
            return ast_parse_expr(int_to_string(g.X))
        }
        fn Run() int { return BadEval!() }
    "#;
    let bad_call = mink_driver::check_packages(&[("main.mink", bad_call_src)]);
    assert!(bad_call.has_errors());
    assert!(bad_call.mir.is_none());

    let bad_body_src = r#"
        package main
        macro MakeGen() Ast {
            return ast_parse_decls("type Generated struct { X int }")
        }
        MakeGen!()
        macro BadBody() Ast {
            var x NonExistent = 1
            return ast_parse_expr("0")
        }
        fn Run() int { return BadBody!() }
    "#;
    let bad_body = mink_driver::check_packages(&[("main.mink", bad_body_src)]);
    assert!(bad_body.has_errors());
    assert!(bad_body.mir.is_none());
    assert!(
        bad_body
            .diagnostics
            .iter()
            .any(|d| d.code.as_deref() == Some("E0202")),
        "expected E0202 for undefined type in macro body, got: {:?}",
        bad_body.diagnostics
    );
}

// ============================================================================
// 13. Iteration 7 regression tests (Chal11-D1, Chal11-D2, Chal12-D1, Chal12-D2)
// ============================================================================

fn nest_generic_type(wrapper: &str, leaf: &str, depth: usize) -> String {
    let mut s = leaf.to_owned();
    for _ in 0..depth {
        s = format!("{wrapper}[{s}]");
    }
    s
}

#[test]
fn diag_cluster1_chal11_d1_body_unify_memoization_and_var_soundness() {
    // 1. Fan10^10[Leaf].Out unified against Fan10^10[BadLeaf].Out (E0202 error leaf)
    let fan10_leaf = nest_generic_type("Fan10", "Leaf", 10);
    let fan10_bad = nest_generic_type("Fan10", "BadLeaf", 10);
    let fan10_e0202_src = format!(
        r#"
        package main
        type I interface {{ type Out; fn Dummy(self) int }}
        type Leaf struct {{ V int }}
        impl I for Leaf {{ type Out = int; fn Dummy(self) int {{ return self.V }} }}
        type BadLeaf struct {{ V int }}
        impl I for BadLeaf {{ type Out = NonExistentType; fn Dummy(self) int {{ return self.V }} }}
        type Fan10[T I] struct {{ Inner T }}
        impl[T I] I for Fan10[T] {{
            type Out = fn(T.Out, T.Out, T.Out, T.Out, T.Out, T.Out, T.Out, T.Out, T.Out, T.Out) T.Out
            fn Dummy(self) int {{ return 0 }}
        }}
        fn Mix(a {fan10_bad}.Out) int {{
            var x {fan10_leaf}.Out = a
            return 0
        }}
        fn Run() int {{ return 0 }}
    "#
    );
    let t0 = std::time::Instant::now();
    let out_e0202 = mink_driver::check_packages(&[("main.mink", &fan10_e0202_src)]);
    let elapsed_e0202 = t0.elapsed();
    assert!(out_e0202.has_errors());
    assert!(out_e0202.mir.is_none());
    assert!(
        out_e0202
            .diagnostics
            .iter()
            .any(|d| d.code.as_deref() == Some("E0202")),
        "expected E0202 for BadLeaf, got: {:?}",
        out_e0202.diagnostics
    );
    assert!(
        elapsed_e0202.as_millis() < 500,
        "Fan10^10 unify against E0202 leaf took {elapsed_e0202:?} (expected < 500 ms)"
    );

    // 2. Fan10^10[Leaf].Out unified against Fan10^10[CycLeaf].Out (E0257 cyclic leaf)
    let fan10_cyc = nest_generic_type("Fan10", "CycLeaf", 10);
    let fan10_e0257_src = format!(
        r#"
        package main
        type I interface {{ type Out; fn Dummy(self) int }}
        type Leaf struct {{ V int }}
        impl I for Leaf {{ type Out = int; fn Dummy(self) int {{ return self.V }} }}
        type CycLeaf struct {{ V int }}
        impl I for CycLeaf {{ type Out = CycLeaf.Out; fn Dummy(self) int {{ return self.V }} }}
        type Fan10[T I] struct {{ Inner T }}
        impl[T I] I for Fan10[T] {{
            type Out = fn(T.Out, T.Out, T.Out, T.Out, T.Out, T.Out, T.Out, T.Out, T.Out, T.Out) T.Out
            fn Dummy(self) int {{ return 0 }}
        }}
        fn Mix(a {fan10_cyc}.Out) int {{
            var x {fan10_leaf}.Out = a
            return 0
        }}
        fn Run() int {{ return 0 }}
    "#
    );
    let t1 = std::time::Instant::now();
    let out_e0257 = mink_driver::check_packages(&[("main.mink", &fan10_e0257_src)]);
    let elapsed_e0257 = t1.elapsed();
    assert!(out_e0257.has_errors());
    assert!(out_e0257.mir.is_none());
    assert!(
        out_e0257
            .diagnostics
            .iter()
            .any(|d| d.code.as_deref() == Some("E0257")),
        "expected E0257 for CycLeaf, got: {:?}",
        out_e0257.diagnostics
    );
    assert!(
        elapsed_e0257.as_millis() < 500,
        "Fan10^10 unify against E0257 cyclic leaf took {elapsed_e0257:?} (expected < 500 ms)"
    );

    // 3. Dup^25[Leaf].Out unified against Dup^25[BadLeaf].Out (E0202 error leaf)
    let dup25_leaf = nest_generic_type("Dup", "Leaf", 25);
    let dup25_bad = nest_generic_type("Dup", "BadLeaf", 25);
    let dup25_src = format!(
        r#"
        package main
        type I interface {{ type Out; fn Dummy(self) int }}
        type Leaf struct {{ V int }}
        impl I for Leaf {{ type Out = int; fn Dummy(self) int {{ return self.V }} }}
        type BadLeaf struct {{ V int }}
        impl I for BadLeaf {{ type Out = NonExistentType; fn Dummy(self) int {{ return self.V }} }}
        type Dup[T I] struct {{ Inner T }}
        impl[T I] I for Dup[T] {{
            type Out = (T.Out, T.Out)
            fn Dummy(self) int {{ return 0 }}
        }}
        fn Mix(a {dup25_bad}.Out) int {{
            var x {dup25_leaf}.Out = a
            return 0
        }}
        fn Run() int {{ return 0 }}
    "#
    );
    let t2 = std::time::Instant::now();
    let out_dup25 = mink_driver::check_packages(&[("main.mink", &dup25_src)]);
    let elapsed_dup25 = t2.elapsed();
    assert!(out_dup25.has_errors());
    assert!(out_dup25.mir.is_none());
    assert!(
        out_dup25
            .diagnostics
            .iter()
            .any(|d| d.code.as_deref() == Some("E0202")),
        "expected E0202 for Dup^25 BadLeaf, got: {:?}",
        out_dup25.diagnostics
    );
    assert!(
        elapsed_dup25.as_millis() < 500,
        "Dup^25 unify against E0202 leaf took {elapsed_dup25:?} (expected < 500 ms)"
    );

    // 4. Soundness with inference variables: `(T, T)` vs `(int, string)` MUST reject cleanly.
    let var_conflict_src = r#"
        package main
        fn Same[T](p (T, T)) int { return 0 }
        fn Run() int {
            return Same((1, "bad"))
        }
    "#;
    let out_conflict = mink_driver::check_packages(&[("main.mink", var_conflict_src)]);
    assert!(out_conflict.has_errors());
    assert!(out_conflict.mir.is_none());
    assert!(
        out_conflict
            .diagnostics
            .iter()
            .any(|d| d.code.as_deref() == Some("E0206")),
        "expected E0206 for (T, T) vs (int, string), got: {:?}",
        out_conflict.diagnostics
    );

    // Nested repeated pair `(T, T)` conflict across compound elements
    let var_nested_conflict_src = r#"
        package main
        fn SameNested[T](p ((T, T), (T, T))) int { return 0 }
        fn Run() int {
            return SameNested(((1, 2), (3, "bad")))
        }
    "#;
    let out_nested = mink_driver::check_packages(&[("main.mink", var_nested_conflict_src)]);
    assert!(out_nested.has_errors());
    assert!(out_nested.mir.is_none());
    assert!(
        out_nested
            .diagnostics
            .iter()
            .any(|d| d.code.as_deref() == Some("E0206")),
        "expected E0206 for nested (T, T) conflict, got: {:?}",
        out_nested.diagnostics
    );

    // Positive control: matching `(T, T)` inference still succeeds cleanly
    let var_ok_src = r#"
        package main
        fn Same[T](p (T, T)) int { return 7 }
        fn Run() int {
            return Same((1, 2))
        }
    "#;
    let jit_ok = mink_test_support::compile_jit_from_packages(&[("main.mink", var_ok_src)]);
    assert_eq!(jit_ok.call_i64("Run"), 7);

    // 5. Inference variable inside a Dup^25 DAG: conflicting binding must reject cleanly and fast
    let dup25_wrap_t = nest_generic_type("Dup", "Wrap[T]", 25);
    let dup25_wrap_int = nest_generic_type("Dup", "Wrap[int]", 25);
    let dag_var_conflict_src = format!(
        r#"
        package main
        type I interface {{ type Out; fn Dummy(self) int }}
        type Wrap[X] struct {{ V X }}
        impl[X] I for Wrap[X] {{ type Out = X; fn Dummy(self) int {{ return 0 }} }}
        type Dup[T I] struct {{ Inner T }}
        impl[T I] I for Dup[T] {{
            type Out = (T.Out, T.Out)
            fn Dummy(self) int {{ return 0 }}
        }}
        fn CheckPair[T](a {dup25_wrap_t}.Out, b T) int {{ return 0 }}
        fn CallBad(a {dup25_wrap_int}.Out) int {{
            return CheckPair(a, "mismatch")
        }}
        fn Run() int {{ return 0 }}
    "#
    );
    let t3 = std::time::Instant::now();
    let out_dag_var = mink_driver::check_packages(&[("main.mink", &dag_var_conflict_src)]);
    let elapsed_dag_var = t3.elapsed();
    assert!(out_dag_var.has_errors());
    assert!(out_dag_var.mir.is_none());
    assert!(
        out_dag_var
            .diagnostics
            .iter()
            .any(|d| d.code.as_deref() == Some("E0206")),
        "expected E0206 for Dup^25[Wrap[T]] vs (Dup^25[Wrap[int]], string), got: {:?}",
        out_dag_var.diagnostics
    );
    assert!(
        elapsed_dag_var.as_millis() < 500,
        "Dup^25[Wrap[T]] unification took {elapsed_dag_var:?} (expected < 500 ms)"
    );
}

#[test]
fn diag_cluster1_chal11_d2_nominal_field_overflow_propagation() {
    let w25_t = nest_generic_type("W", "T", 25);
    let w25_leaf = nest_generic_type("W", "Leaf", 25);

    // Case A: `BoxEnum[W^75[Leaf]].Empty` via F1 -> F2 -> F3 (overflow inside unused variant payload)
    let case_a_src = format!(
        r#"
        package main
        type I interface {{ type Out; fn Dummy(self) int }}
        type Leaf struct {{ V int }}
        impl I for Leaf {{ type Out = string; fn Dummy(self) int {{ return self.V }} }}
        type W[T I] struct {{ Inner T }}
        impl[T I] I for W[T] {{ type Out = T.Out; fn Dummy(self) int {{ return 0 }} }}
        type BoxEnum[T I] enum {{ Val(T.Out, int); Empty }}
        fn F3[U I]() int {{
            e := BoxEnum[U].Empty
            match e {{
                Empty => {{ return 42 }}
                _ => {{ return 1 }}
            }}
        }}
        fn F2[T I]() int {{ return F3[{w25_t}]() }}
        fn F1[T I]() int {{ return F2[{w25_t}]() }}
        fn Run() int {{ return F1[{w25_leaf}]() }}
    "#
    );
    let out_a = mink_driver::check_packages(&[("main.mink", &case_a_src)]);
    assert!(
        out_a.has_errors(),
        "Case A (BoxEnum[W^75[Leaf]].Empty) must report E0257"
    );
    assert!(out_a.mir.is_none());
    assert!(
        out_a
            .diagnostics
            .iter()
            .any(|d| d.code.as_deref() == Some("E0257")),
        "expected E0257 for Case A, got: {:?}",
        out_a.diagnostics
    );

    // Case B: `make([]Holder[W^75[Leaf]], 4)` via F1 -> F2 -> F3 (overflow inside slice elem struct field)
    let case_b_src = format!(
        r#"
        package main
        type I interface {{ type Out; fn Dummy(self) int }}
        type Leaf struct {{ V int }}
        impl I for Leaf {{ type Out = string; fn Dummy(self) int {{ return self.V }} }}
        type W[T I] struct {{ Inner T }}
        impl[T I] I for W[T] {{ type Out = T.Out; fn Dummy(self) int {{ return 0 }} }}
        type Holder[T I] struct {{ F T.Out; Tag int }}
        fn F3[U I]() int {{
            xs := make([]Holder[U], 4)
            return cap(xs)
        }}
        fn F2[T I]() int {{ return F3[{w25_t}]() }}
        fn F1[T I]() int {{ return F2[{w25_t}]() }}
        fn Run() int {{ return F1[{w25_leaf}]() }}
    "#
    );
    let out_b = mink_driver::check_packages(&[("main.mink", &case_b_src)]);
    assert!(
        out_b.has_errors(),
        "Case B (make([]Holder[W^75[Leaf]], 4)) must report E0257"
    );
    assert!(out_b.mir.is_none());
    assert!(
        out_b
            .diagnostics
            .iter()
            .any(|d| d.code.as_deref() == Some("E0257")),
        "expected E0257 for Case B, got: {:?}",
        out_b.diagnostics
    );

    // Case C: nested wrapper struct `Outer[U] { H Holder[U] }` + unnamed expression `cap(make([]Outer[U], 2))`
    let case_c_src = format!(
        r#"
        package main
        type I interface {{ type Out; fn Dummy(self) int }}
        type Leaf struct {{ V int }}
        impl I for Leaf {{ type Out = string; fn Dummy(self) int {{ return self.V }} }}
        type W[T I] struct {{ Inner T }}
        impl[T I] I for W[T] {{ type Out = T.Out; fn Dummy(self) int {{ return 0 }} }}
        type Holder[T I] struct {{ F T.Out; Tag int }}
        type Outer[U I] struct {{ H Holder[U] }}
        fn F3[U I]() int {{
            return cap(make([]Outer[U], 2))
        }}
        fn F2[T I]() int {{ return F3[{w25_t}]() }}
        fn F1[T I]() int {{ return F2[{w25_t}]() }}
        fn Run() int {{ return F1[{w25_leaf}]() }}
    "#
    );
    let out_c = mink_driver::check_packages(&[("main.mink", &case_c_src)]);
    assert!(
        out_c.has_errors(),
        "Case C (Outer[U] wrapping Holder[U]) must report E0257"
    );
    assert!(out_c.mir.is_none());
    assert!(
        out_c
            .diagnostics
            .iter()
            .any(|d| d.code.as_deref() == Some("E0257")),
        "expected E0257 for Case C, got: {:?}",
        out_c.diagnostics
    );

    // Case D: recursive generic struct cycle safety (valid leaf succeeds; overflowing W^75 rejects with E0257)
    let rec_ok_src = r#"
        package main
        type I interface { type Out; fn Dummy(self) int }
        type Leaf struct { V int }
        impl I for Leaf { type Out = int; fn Dummy(self) int { return self.V } }
        type RecNode[T I] struct { Next Option[*RecNode[T]]; Val T.Out }
        fn Run() int {
            n := RecNode[Leaf]{Next: None, Val: 33}
            return n.Val
        }
    "#;
    let jit_rec = mink_test_support::compile_jit_from_packages(&[("main.mink", rec_ok_src)]);
    assert_eq!(jit_rec.call_i64("Run"), 33);

    let rec_ov_src = format!(
        r#"
        package main
        type I interface {{ type Out; fn Dummy(self) int }}
        type Leaf struct {{ V int }}
        impl I for Leaf {{ type Out = int; fn Dummy(self) int {{ return self.V }} }}
        type W[T I] struct {{ Inner T }}
        impl[T I] I for W[T] {{ type Out = T.Out; fn Dummy(self) int {{ return 0 }} }}
        type RecNode[T I] struct {{ Next Option[*RecNode[T]]; Val T.Out }}
        fn F3[U I]() int {{
            xs := make([]RecNode[U], 2)
            return cap(xs)
        }}
        fn F2[T I]() int {{ return F3[{w25_t}]() }}
        fn F1[T I]() int {{ return F2[{w25_t}]() }}
        fn Run() int {{ return F1[{w25_leaf}]() }}
    "#
    );
    let out_rec_ov = mink_driver::check_packages(&[("main.mink", &rec_ov_src)]);
    assert!(out_rec_ov.has_errors());
    assert!(out_rec_ov.mir.is_none());
    assert!(
        out_rec_ov
            .diagnostics
            .iter()
            .any(|d| d.code.as_deref() == Some("E0257")),
        "expected E0257 for overflowing RecNode, got: {:?}",
        out_rec_ov.diagnostics
    );
}

#[test]
fn exec_and_aot_cluster2_chal12_d1_external_macro_pkg_cross_pkg_interface_impls() {
    let h1_src = r#"
        package h1
        type Item struct { V int }
    "#;

    // 1. External macro pkg `m` calls `x.ExtVal()` on `h1.Item`; sibling `h2` implements `Ext for h1.Item`;
    //    `main` defines NO macro of its own and invokes `m.Eval!()`.
    let h2_method_src = r#"
        package h2
        import h1 "h1"
        type Ext interface { fn ExtVal(self) int }
        impl Ext for h1.Item { fn ExtVal(self) int { return self.V + 9 } }
    "#;
    let m_method_src = r#"
        package m
        import h1 "h1"
        macro Eval() Ast {
            x := h1.Item{V: 10}
            return ast_parse_expr(int_to_string(x.ExtVal()))
        }
    "#;
    let main_sibling_src = r#"
        package main
        import m "m"
        import h2 "h2"
        import h1 "h1"
        fn Run() int {
            var e h2.Ext = h1.Item{V: 1}
            return m.Eval!() + e.ExtVal() - 10
        }
    "#;
    let jit_sib = mink_test_support::compile_jit_from_packages(&[
        ("h1/h1.mink", h1_src),
        ("h2/h2.mink", h2_method_src),
        ("m/m.mink", m_method_src),
        ("main.mink", main_sibling_src),
    ]);
    assert_eq!(jit_sib.call_i64("Run"), 19);
    let aot_sib = format!(
        "{main_sibling_src}\nfn main() {{ if Run() != 19 {{ panic(\"bad chal12-d1 sibling\") }} }}\n"
    );
    assert_elf_obj(&mink_test_support::compile_object_from_packages(&[
        ("h1/h1.mink", h1_src),
        ("h2/h2.mink", h2_method_src),
        ("m/m.mink", m_method_src),
        ("main.mink", &aot_sib),
    ]));

    // 2. External macro pkg `m` calls `x.ExtVal()` AND projects `h1.Item.Out`;
    //    `main` (defining NO macro) implements `Ext for h1.Item` and invokes `m.Eval!()`.
    let m_assoc_src = r#"
        package m
        import h1 "h1"
        macro Eval() Ast {
            x := h1.Item{V: 10}
            var out h1.Item.Out = x.ExtVal()
            return ast_parse_expr(int_to_string(out + 2))
        }
    "#;
    let main_impl_src = r#"
        package main
        import m "m"
        import h1 "h1"
        type Ext interface {
            type Out
            fn ExtVal(self) Self.Out
        }
        impl Ext for h1.Item {
            type Out = int
            fn ExtVal(self) Self.Out { return self.V + 9 }
        }
        fn Run() int {
            var y h1.Item.Out = h1.Item{V: 11}.ExtVal()
            return m.Eval!() + y
        }
    "#;
    let jit_main = mink_test_support::compile_jit_from_packages(&[
        ("h1/h1.mink", h1_src),
        ("m/m.mink", m_assoc_src),
        ("main.mink", main_impl_src),
    ]);
    // Eval!() = (10 + 9) + 2 = 21; y = 11 + 9 = 20; total = 41
    assert_eq!(jit_main.call_i64("Run"), 41);
    let aot_main = format!(
        "{main_impl_src}\nfn main() {{ if Run() != 41 {{ panic(\"bad chal12-d1 main\") }} }}\n"
    );
    assert_elf_obj(&mink_test_support::compile_object_from_packages(&[
        ("h1/h1.mink", h1_src),
        ("m/m.mink", m_assoc_src),
        ("main.mink", &aot_main),
    ]));

    // 3. External macro pkg `m` calls default interface method `x.ExtDef()` on `h1.Item`;
    //    sibling `h2` implements `Ext for h1.Item` (inheriting default `ExtDef`).
    let h2_def_src = r#"
        package h2
        import h1 "h1"
        type Ext interface {
            fn Base(self) int
            fn ExtDef(self) int { return self.Base() + 1 }
        }
        impl Ext for h1.Item {
            fn Base(self) int { return self.V + 5 }
        }
    "#;
    let m_def_src = r#"
        package m
        import h1 "h1"
        macro Eval() Ast {
            x := h1.Item{V: 10}
            return ast_parse_expr(int_to_string(x.ExtDef()))
        }
    "#;
    let main_def_src = r#"
        package main
        import m "m"
        import h2 "h2"
        import h1 "h1"
        fn Run() int {
            var e h2.Ext = h1.Item{V: 0}
            return m.Eval!() + e.ExtDef() - 6
        }
    "#;
    let jit_def = mink_test_support::compile_jit_from_packages(&[
        ("h1/h1.mink", h1_src),
        ("h2/h2.mink", h2_def_src),
        ("m/m.mink", m_def_src),
        ("main.mink", main_def_src),
    ]);
    // Eval!() = (10 + 5) + 1 = 16; e.ExtDef() = (0 + 5) + 1 = 6; 16 + 6 - 6 = 16
    assert_eq!(jit_def.call_i64("Run"), 16);
    let aot_def = format!(
        "{main_def_src}\nfn main() {{ if Run() != 16 {{ panic(\"bad chal12-d1 default\") }} }}\n"
    );
    assert_elf_obj(&mink_test_support::compile_object_from_packages(&[
        ("h1/h1.mink", h1_src),
        ("h2/h2.mink", h2_def_src),
        ("m/m.mink", m_def_src),
        ("main.mink", &aot_def),
    ]));
}

#[test]
fn exec_and_aot_cluster2_chal12_d2_custom_derive_macro_generating_type_filter() {
    let dm_src = r#"
        package dm
        #[derive_macro]
        macro MakeGen(item Ast) Ast {
            name := ast_name(item)
            if len(name) > 0 {
                return ast_parse_decls("type Generated struct { X int }")
            }
            return ast_parse_decls("")
        }
    "#;

    // 1. Custom `#[derive(dm.MakeGen)]` on struct generating `type Generated struct { X int }`
    //    with NO `DeclKind::MacroCall` anywhere, alongside a10a + a10b leaked impls.
    let main_struct_src = r#"
        package main
        import dm "dm"

        #[derive(dm.MakeGen)]
        type Seed struct { V int }

        type Show interface {
            type Out
            fn Render(self) Self.Out
        }
        type MacBox struct { V int }
        impl Show for MacBox {
            type Out = int
            fn Render(self) Self.Out { return self.V + 5 }
        }
        impl Show for int {
            type Out = Generated
            fn Render(self) Self.Out { return Generated{X: self + 10} }
        }

        type Shared struct { V int }
        impl Shared {
            fn Ok(self) int { return self.V + 1 }
            fn Render(self) Generated { return Generated{X: self.V + 20} }
        }

        macro Eval() Ast {
            m := MacBox{V: 7}
            s := Shared{V: 3}
            return ast_parse_expr(int_to_string(m.Render() + s.Ok()))
        }

        fn Run() int {
            var n int = 4
            g1 := n.Render()
            s := Shared{V: 2}
            g2 := s.Render()
            return Eval!() + g1.X + g2.X
        }
    "#;
    let jit_struct = mink_test_support::compile_jit_from_packages(&[
        ("dm/dm.mink", dm_src),
        ("main.mink", main_struct_src),
    ]);
    // Eval!() = (7 + 5) + (3 + 1) = 16; g1.X = 14; g2.X = 22; total = 52
    assert_eq!(jit_struct.call_i64("Run"), 52);
    let aot_struct = format!(
        "{main_struct_src}\nfn main() {{ if Run() != 52 {{ panic(\"bad chal12-d2 struct\") }} }}\n"
    );
    assert_elf_obj(&mink_test_support::compile_object_from_packages(&[
        ("dm/dm.mink", dm_src),
        ("main.mink", &aot_struct),
    ]));

    // 2. Custom `#[derive(dm.MakeGen)]` on enum generating `Generated` with NO `DeclKind::MacroCall`
    let main_enum_src = r#"
        package main
        import dm "dm"

        #[derive(dm.MakeGen)]
        type SeedEnum enum { A; B }

        type Shared struct { V int }
        impl Shared {
            fn Ok(self) int { return self.V + 2 }
            fn Render(self) Generated { return Generated{X: self.V + 30} }
        }

        macro Eval() Ast {
            s := Shared{V: 5}
            return ast_parse_expr(int_to_string(s.Ok()))
        }

        fn Run() int {
            s := Shared{V: 3}
            g := s.Render()
            return Eval!() + g.X
        }
    "#;
    let jit_enum = mink_test_support::compile_jit_from_packages(&[
        ("dm/dm.mink", dm_src),
        ("main.mink", main_enum_src),
    ]);
    // Eval!() = 7; g.X = 33; total = 40
    assert_eq!(jit_enum.call_i64("Run"), 40);
    let aot_enum = format!(
        "{main_enum_src}\nfn main() {{ if Run() != 40 {{ panic(\"bad chal12-d2 enum\") }} }}\n"
    );
    assert_elf_obj(&mink_test_support::compile_object_from_packages(&[
        ("dm/dm.mink", dm_src),
        ("main.mink", &aot_enum),
    ]));

    // 3. Demand-driven Pass 1-3 isolation vs pre-expansion macro-reached failure:
    //    (a) Uncalled runtime method `Shared.Render(self) NoSuchType` does not abort macro JIT
    //        (macro expansion succeeds cleanly), and post-expansion `check_package` still rejects
    //        the program with E0202 (`typed.is_some()`, `mir.is_none()`).
    let builtin_only_bad_src = r#"
        package main
        #[derive(Clone, Eq)]
        type Plain struct { V int }

        type Shared struct { V int }
        impl Shared {
            fn Ok(self) int { return self.V + 1 }
            fn Render(self) NoSuchType { return NoSuchType{} }
        }
        type Other struct { V int }
        impl Other {
            fn Render(self) int { return self.V * 2 }
        }
        macro Eval() Ast {
            s := Shared{V: 5}
            o := Other{V: 10}
            return ast_parse_expr(int_to_string(s.Ok() + o.Render()))
        }
        fn Run() int {
            p := Plain{V: 1}
            q := p.Clone()
            if p.Eq(q) { return Eval!() }
            return 0
        }
    "#;
    let bad_out = mink_driver::check_packages(&[("main.mink", builtin_only_bad_src)]);
    assert!(bad_out.has_errors());
    assert!(
        bad_out.typed.is_some(),
        "uncalled runtime method should be deferred in macro JIT and rejected post-expansion"
    );
    assert!(bad_out.mir.is_none());
    assert!(
        bad_out
            .diagnostics
            .iter()
            .any(|d| d.code.as_deref() == Some("E0202")),
        "expected E0202 for uncalled runtime NoSuchType post-expansion, got: {:?}",
        bad_out.diagnostics
    );

    //    (b) Pre-expansion negative control: when `macro BadEval()` actually calls `s.Render()`,
    //        demand-driven `check_macro_package` flushes `Shared.Render`'s deferred E0202
    //        pre-expansion (`typed.is_none()` and `mir.is_none()`).
    let macro_reached_bad_src = r#"
        package main
        #[derive(Clone, Eq)]
        type Plain struct { V int }

        type Shared struct { V int }
        impl Shared {
            fn Ok(self) int { return self.V + 1 }
            fn Render(self) NoSuchType { return NoSuchType{} }
        }
        macro BadEval() Ast {
            s := Shared{V: 5}
            s.Render()
            return ast_parse_expr(int_to_string(s.Ok()))
        }
        fn Run() int {
            return BadEval!()
        }
    "#;
    let reached_out = mink_driver::check_packages(&[("main.mink", macro_reached_bad_src)]);
    assert!(reached_out.has_errors());
    assert!(
        reached_out.typed.is_none(),
        "expected pre-expansion macro JIT failure when macro actually calls s.Render()"
    );
    assert!(reached_out.mir.is_none());
    assert!(
        reached_out
            .diagnostics
            .iter()
            .any(|d| d.code.as_deref() == Some("E0202")),
        "expected E0202 when macro calls Shared.Render(), got: {:?}",
        reached_out.diagnostics
    );
}

#[test]
fn diag_and_exec_cluster1_chal13_d1_interface_layout_closure_and_tarjan_scc() {
    let w75_leaf = nest_generic_type("W", "Leaf", 75);
    let w25_t = nest_generic_type("W", "T", 25);
    let w25_leaf = nest_generic_type("W", "Leaf", 25);

    let assoc_prelude = r#"
        type I interface { type Out; fn Dummy(self) int }
        type Leaf struct { V int }
        impl I for Leaf { type Out = string; fn Dummy(self) int { return self.V } }
        type W[T I] struct { Inner T }
        impl[T I] I for W[T] { type Out = T.Out; fn Dummy(self) int { return 0 } }
        type Holder[T I] struct { F T.Out; Tag int }
        type BoxEnum[T I] enum { Val(T.Out, int); Empty }
    "#;

    // Vector A: `go d.Get()` returning `Holder[W^75[Leaf]]` -> E0257, mir.is_none()
    let vec_a_src = format!(
        r#"
        package main
        {assoc_prelude}
        type Dyn interface {{ fn Get(self) Holder[{w75_leaf}] }}
        fn Use(d Dyn) int {{
            go d.Get()
            return 1
        }}
        fn Run() int {{ return 0 }}
    "#
    );
    let out_a = mink_driver::check_packages(&[("main.mink", &vec_a_src)]);
    assert!(
        out_a.has_errors()
            && out_a.mir.is_none()
            && out_a
                .diagnostics
                .iter()
                .any(|d| d.code.as_deref() == Some("E0257")),
        "Chal13-D1 Vector A (go d.Get()) expected E0257, got: {:?}",
        out_a.diagnostics
    );

    // Vector B: `defer d.Get()` returning `Holder[W^75[Leaf]]` -> E0257, mir.is_none()
    let vec_b_src = format!(
        r#"
        package main
        {assoc_prelude}
        type Dyn interface {{ fn Get(self) Holder[{w75_leaf}] }}
        fn Use(d Dyn) int {{
            defer d.Get()
            return 1
        }}
        fn Run() int {{ return 0 }}
    "#
    );
    let out_b = mink_driver::check_packages(&[("main.mink", &vec_b_src)]);
    assert!(
        out_b.has_errors()
            && out_b.mir.is_none()
            && out_b
                .diagnostics
                .iter()
                .any(|d| d.code.as_deref() == Some("E0257")),
        "Chal13-D1 Vector B (defer d.Get()) expected E0257, got: {:?}",
        out_b.diagnostics
    );

    // Vector C: unreachable `defer d.Take(None)` taking `Option[Holder[W^75[Leaf]]]` -> E0257
    let vec_c_src = format!(
        r#"
        package main
        {assoc_prelude}
        type Dyn interface {{ fn Take(self, x Option[Holder[{w75_leaf}]]) }}
        fn Use(d Dyn) int {{
            return 1
            defer d.Take(None)
        }}
        fn Run() int {{ return 0 }}
    "#
    );
    let out_c = mink_driver::check_packages(&[("main.mink", &vec_c_src)]);
    assert!(
        out_c.has_errors()
            && out_c.mir.is_none()
            && out_c
                .diagnostics
                .iter()
                .any(|d| d.code.as_deref() == Some("E0257")),
        "Chal13-D1 Vector C (unreachable defer d.Take(None)) expected E0257, got: {:?}",
        out_c.diagnostics
    );

    // Vector D: `go d.Get()` returning `BoxEnum[W^75[Leaf]]` -> E0257
    let vec_d_src = format!(
        r#"
        package main
        {assoc_prelude}
        type Dyn interface {{ fn Get(self) BoxEnum[{w75_leaf}] }}
        fn Use(d Dyn) int {{
            go d.Get()
            return 1
        }}
        fn Run() int {{ return 0 }}
    "#
    );
    let out_d = mink_driver::check_packages(&[("main.mink", &vec_d_src)]);
    assert!(
        out_d.has_errors()
            && out_d.mir.is_none()
            && out_d
                .diagnostics
                .iter()
                .any(|d| d.code.as_deref() == Some("E0257")),
        "Chal13-D1 Vector D (go d.Get() BoxEnum) expected E0257, got: {:?}",
        out_d.diagnostics
    );

    // Vector E: Macro-JIT `defer d.Get()` returning `Holder[W^75[Leaf]]` -> E0257 pre-expansion
    let vec_e_src = format!(
        r#"
        package main
        {assoc_prelude}
        type Dyn interface {{ fn Get(self) Holder[{w75_leaf}] }}
        fn helper(d Dyn) int {{
            defer d.Get()
            return 7
        }}
        macro M() Ast {{
            var f fn(Dyn) int = helper
            return ast_parse_expr("1")
        }}
        fn Run() int {{ return M!() }}
    "#
    );
    let out_e = mink_driver::check_packages(&[("main.mink", &vec_e_src)]);
    assert!(
        out_e.has_errors()
            && out_e.typed.is_none()
            && out_e.mir.is_none()
            && out_e
                .diagnostics
                .iter()
                .any(|d| d.code.as_deref() == Some("E0257")),
        "Chal13-D1 Vector E (macro JIT defer d.Get()) expected pre-expansion E0257, got: {:?}",
        out_e.diagnostics
    );

    // Positive control 1: valid recursive interface `RecI <-> Option[RecI]` (JIT + AOT ELF)
    let rec_i_src = r#"
        package main
        type RecI interface {
            fn Next(self) Option[RecI]
            fn Val(self) int
        }
        type Node struct {
            V int
            Rest Option[RecI]
        }
        impl RecI for Node {
            fn Next(self) Option[RecI] { return self.Rest }
            fn Val(self) int { return self.V }
        }
        fn Sum(head RecI) int {
            total := head.Val()
            cur := head.Next()
            for {
                match cur {
                    Some(n) => {
                        total = total + n.Val()
                        cur = n.Next()
                    }
                    None => { break }
                }
            }
            return total
        }
        fn Run() int {
            var n2 RecI = Node{V: 30, Rest: None}
            var n1 RecI = Node{V: 12, Rest: Some(n2)}
            return Sum(n1)
        }
    "#;
    let jit_rec_i = mink_test_support::compile_jit_from_packages(&[("main.mink", rec_i_src)]);
    assert_eq!(jit_rec_i.call_i64("Run"), 42);
    let aot_rec_i =
        format!("{rec_i_src}\nfn main() {{ if Run() != 42 {{ panic(\"bad RecI\") }} }}\n");
    assert_elf_obj(&mink_test_support::compile_object_from_packages(&[(
        "main.mink",
        &aot_rec_i,
    )]));

    // Positive control 2: mutually recursive `RecI <-> RecStruct` with valid Leaf (JIT + AOT ELF)
    let rec_mut_ok_src = r#"
        package main
        type RecI interface {
            fn Wrap(self) *RecStruct
            fn Val(self) int
        }
        type RecStruct struct {
            Inner Option[RecI]
            Extra int
        }
        type Leaf struct { V int }
        impl RecI for Leaf {
            fn Wrap(self) *RecStruct {
                s := RecStruct{Inner: None, Extra: self.V + 5}
                return &s
            }
            fn Val(self) int { return self.V }
        }
        fn Run() int {
            var r RecI = Leaf{V: 17}
            w := r.Wrap()
            return r.Val() + w.Extra
        }
    "#;
    let jit_mut_ok = mink_test_support::compile_jit_from_packages(&[("main.mink", rec_mut_ok_src)]);
    assert_eq!(jit_mut_ok.call_i64("Run"), 39);
    let aot_mut_ok =
        format!("{rec_mut_ok_src}\nfn main() {{ if Run() != 39 {{ panic(\"bad RecMut\") }} }}\n");
    assert_elf_obj(&mink_test_support::compile_object_from_packages(&[(
        "main.mink",
        &aot_mut_ok,
    )]));

    // Negative control 3: mutually recursive `RecI <-> RecStruct` where `RecStruct` holds
    // `Holder[W^75[Leaf]]` — both visit orders (`RecI` first vs `RecStruct` first) -> E0257.
    for order in 0..2 {
        let fns = if order == 0 {
            r#"
            fn UseI(r RecI) int {
                defer r.Wrap()
                return 1
            }
            fn UseS(s *RecStruct) int {
                return 2
            }
            "#
        } else {
            r#"
            fn UseS(s *RecStruct) int {
                return 2
            }
            fn UseI(r RecI) int {
                defer r.Wrap()
                return 1
            }
            "#
        };
        let mut_bad_src = format!(
            r#"
            package main
            {assoc_prelude}
            type RecI interface {{ fn Wrap(self) *RecStruct }}
            type RecStruct struct {{
                Inner Option[RecI]
                Bad Holder[{w75_leaf}]
            }}
            {fns}
            fn Run() int {{ return 0 }}
        "#
        );
        let out_mut = mink_driver::check_packages(&[("main.mink", &mut_bad_src)]);
        assert!(
            out_mut.has_errors()
                && out_mut.mir.is_none()
                && out_mut
                    .diagnostics
                    .iter()
                    .any(|d| d.code.as_deref() == Some("E0257")),
            "RecI <-> RecStruct overflow (order {order}) expected E0257, got: {:?}",
            out_mut.diagnostics
        );
    }

    // Negative control 4: `RecA[U] <-> *RecB[U]` Order-2 two-function test (visiting RecB first in
    // fn1, then fn2 mentioning ONLY RecA and heap-allocating it via `&a`) -> E0257, zero panic.
    let rec_ab_src = format!(
        r#"
        package main
        {assoc_prelude}
        type RecA[U I] struct {{ B *RecB[U]; Tag int }}
        type RecB[U I] struct {{ A *RecA[U]; Bad Holder[U] }}
        fn Fn1[U I](p Option[*RecB[U]]) int {{
            return 1
        }}
        fn Fn2[U I](p Option[*RecA[U]]) *Option[*RecA[U]] {{
            q := p
            return &q
        }}
        fn F3[U I]() int {{
            Fn1[U](None)
            Fn2[U](None)
            return 0
        }}
        fn F2[T I]() int {{ return F3[{w25_t}]() }}
        fn F1[T I]() int {{ return F2[{w25_t}]() }}
        fn Run() int {{ return F1[{w25_leaf}]() }}
    "#
    );
    let out_ab = mink_driver::check_packages(&[("main.mink", &rec_ab_src)]);
    assert!(
        out_ab.has_errors()
            && out_ab.mir.is_none()
            && out_ab
                .diagnostics
                .iter()
                .any(|d| d.code.as_deref() == Some("E0257")),
        "RecA <-> *RecB Order-2 two-function test expected E0257, got: {:?}",
        out_ab.diagnostics
    );

    // Performance control 5: depth-30 sharing DAG above valid recursive `Rec` completes < 200ms
    let mut dag_defs = String::from("package main\ntype Rec struct { Next *Rec; V int }\n");
    dag_defs.push_str("type D1 struct { A *Rec; B *Rec }\n");
    for i in 2..=30 {
        dag_defs.push_str(&format!(
            "type D{i} struct {{ A *D{}; B *D{} }}\n",
            i - 1,
            i - 1
        ));
    }
    dag_defs.push_str(
        r#"
        fn Touch(x Option[*D30]) int {
            match x {
                Some(_) => { return 1 }
                None => { return 77 }
            }
        }
        fn Run() int { return Touch(None) }
    "#,
    );
    let t0 = std::time::Instant::now();
    let jit_dag = mink_test_support::compile_jit_from_packages(&[("main.mink", &dag_defs)]);
    let elapsed = t0.elapsed();
    assert_eq!(jit_dag.call_i64("Run"), 77);
    assert!(
        elapsed < std::time::Duration::from_millis(500),
        "depth-30 DAG above recursive Rec took {elapsed:?} (possible exponential regression)"
    );
}

#[test]
fn exec_and_aot_cluster2_chal14_d1_interface_default_method_macro_call() {
    let m_src = r#"
        package m
        type MacShow interface { fn Render(self) int }
        type MacBox struct { V int }
        impl MacShow for MacBox { fn Render(self) int { return self.V + 10 } }
        macro Num() Ast { return ast_parse_expr("40") }
        macro Eval() Ast {
            b := MacBox{V: 5}
            return ast_parse_expr(int_to_string(b.Render()))
        }
    "#;
    let dead_src = r#"
        package dead
        import "m"
        type DeadIface interface {
            fn Render(self) int { return m.Num!() + 2 }
        }
        impl DeadIface for int {}
        fn UseDead() int {
            var z int = 0
            return z.Render()
        }
    "#;
    let main_src = r#"
        package main
        import "m"
        import "dead"

        type Dual interface {
            fn Pure(self) int
            fn RuntimeMacro(self) int
        }
        type Thing struct { V int }
        impl Dual for Thing {
            fn Pure(self) int { return self.V * 2 }
            fn RuntimeMacro(self) int {
                v := self.V
                f := fn() int { return m.Num!() + v }
                return f()
            }
        }
        macro LocalEval() Ast {
            t := Thing{V: 6}
            return ast_parse_expr(int_to_string(t.Pure()))
        }
        fn Run() int {
            t := Thing{V: 1}
            return m.Eval!() + LocalEval!() + dead.UseDead() + t.RuntimeMacro()
        }
    "#;
    // m.Eval!() = 15, LocalEval!() = 12, dead.UseDead() = 42, t.RuntimeMacro() = 41 => 110
    let jit = mink_test_support::compile_jit_from_packages(&[
        ("m/m.mink", m_src),
        ("dead/dead.mink", dead_src),
        ("main.mink", main_src),
    ]);
    assert_eq!(jit.call_i64("Run"), 110);
    let aot_main = format!("{main_src}\nfn main() {{ if Run() != 110 {{ panic(\"bad d1\") }} }}\n");
    assert_elf_obj(&mink_test_support::compile_object_from_packages(&[
        ("m/m.mink", m_src),
        ("dead/dead.mink", dead_src),
        ("main.mink", &aot_main),
    ]));

    // Sub-case g2_12: `MainIface` default method in `main` itself calling `m.Num!()` with empty `impl MainIface for int {}`
    let main_iface_src = r#"
        package main
        import "m"
        type MainIface interface {
            fn Render(self) int { return m.Num!() + 3 }
        }
        impl MainIface for int {}
        fn Run() int {
            var z int = 0
            return m.Eval!() + z.Render()
        }
    "#;
    let jit_main_iface = mink_test_support::compile_jit_from_packages(&[
        ("m/m.mink", m_src),
        ("main.mink", main_iface_src),
    ]);
    // m.Eval!() = 15, z.Render() = 43 => 58
    assert_eq!(jit_main_iface.call_i64("Run"), 58);
    let aot_main_iface =
        format!("{main_iface_src}\nfn main() {{ if Run() != 58 {{ panic(\"bad g2_12\") }} }}\n");
    assert_elf_obj(&mink_test_support::compile_object_from_packages(&[
        ("m/m.mink", m_src),
        ("main.mink", &aot_main_iface),
    ]));

    // Negative control: macro directly calling an interface default method containing `m.Num!()` -> E0270
    let bad_main_src = r#"
        package main
        import "m"
        type BadIface interface {
            fn Render(self) int { return m.Num!() + 1 }
        }
        impl BadIface for int {}
        macro CallBad() Ast {
            var z int = 0
            return ast_parse_expr(int_to_string(z.Render()))
        }
        fn Run() int { return CallBad!() }
    "#;
    let bad_out = mink_driver::check_packages(&[("m/m.mink", m_src), ("main.mink", bad_main_src)]);
    assert!(
        bad_out.has_errors()
            && bad_out.typed.is_none()
            && bad_out.mir.is_none()
            && bad_out
                .diagnostics
                .iter()
                .any(|d| d.code.as_deref() == Some("E0270")),
        "expected pre-expansion E0270 when macro calls default method with MacroCall, got: {:?}",
        bad_out.diagnostics
    );
}

#[test]
fn exec_and_aot_cluster2_chal14_d2_lazy_consts_and_private_assoc() {
    let m_src = r#"
        package m
        type MacShow interface { fn Render(self) int }
        type MacBox struct { V int }
        impl MacShow for MacBox { fn Render(self) int { return self.V + 1 } }
        type localPriv interface {
            type secret
            fn get(self) Self.secret
        }
        type Local struct { V int }
        impl localPriv for Local {
            type secret = int
            fn get(self) int { return self.V }
        }
        macro Num() Ast { return ast_parse_expr("10") }
        macro Eval() Ast {
            var x Local.secret = 7
            b := MacBox{V: x}
            return ast_parse_expr(int_to_string(b.Render()))
        }
    "#;
    let chain_src = r#"
        package chain
        import "m"
        const C0 = m.Num!()
        const C1 = C0 + 1
        const C2 = C1 + 1
        const C3 = C2 + 1
        const C4 = C3 + 1
        const C5 = C4 + 1
    "#;
    let dead_src = r#"
        package dead
        import "m"
        import "chain"
        const Base = m.Num!()
        const Derived = Base + chain.C5
        type DeadBound interface { fn Tag(self) int }
        type DeadShow interface { fn Render(self) int }
        impl[T DeadBound] DeadShow for T {
            fn Render(self) int { return Derived + self.Tag() }
        }
        type deadPriv interface {
            type secret
            fn poke(self) Self.secret
        }
        impl deadPriv for int {
            type secret = int
            fn poke(self) int { return Derived }
        }
        fn ReadDerived() int {
            var z int = 0
            return z.poke()
        }
    "#;
    let main_src = r#"
        package main
        import "m"
        import "dead"
        fn Run() int {
            return m.Eval!() + dead.ReadDerived()
        }
    "#;
    // m.Eval!() = 8; Base = 10, C5 = 15, Derived = 25 => 33
    let jit = mink_test_support::compile_jit_from_packages(&[
        ("m/m.mink", m_src),
        ("chain/chain.mink", chain_src),
        ("dead/dead.mink", dead_src),
        ("main.mink", main_src),
    ]);
    assert_eq!(jit.call_i64("Run"), 33);
    let aot_main = format!("{main_src}\nfn main() {{ if Run() != 33 {{ panic(\"bad d2\") }} }}\n");
    assert_elf_obj(&mink_test_support::compile_object_from_packages(&[
        ("m/m.mink", m_src),
        ("chain/chain.mink", chain_src),
        ("dead/dead.mink", dead_src),
        ("main.mink", &aot_main),
    ]));

    // Negative control: macro directly references transitive macro-dependent const -> pre-expansion E0270
    let bad_main_src = r#"
        package main
        import "m"
        const Base = m.Num!()
        const Derived = Base + 1
        macro BadConst() Ast {
            return ast_parse_expr(int_to_string(Derived))
        }
        fn Run() int { return BadConst!() }
    "#;
    let bad_out = mink_driver::check_packages(&[("m/m.mink", m_src), ("main.mink", bad_main_src)]);
    assert!(
        bad_out.has_errors()
            && bad_out.typed.is_none()
            && bad_out.mir.is_none()
            && bad_out
                .diagnostics
                .iter()
                .any(|d| d.code.as_deref() == Some("E0270")),
        "expected pre-expansion E0270 when macro reads transitive macro-const, got: {:?}",
        bad_out.diagnostics
    );
}

#[test]
fn exec_and_aot_cluster2_chal14_d3_d4_unreached_generated_types_and_derive_assocs() {
    let dm_src = r#"
        package dm
        #[derive_macro]
        macro MakeGen(target Ast) Ast {
            name := ast_name(target)
            if len(name) > 0 {
                return ast_parse_decls("type Generated struct { X int }")
            }
            return ast_parse_decls("")
        }
        #[derive_macro]
        macro DeriveHasOut(target Ast) Ast {
            name := ast_name(target)
            return ast_parse_decls("impl HasOut for " + name + " { type Out = int; fn Dummy(self) int { return 0 } }")
        }
        type MacShow interface { fn Render(self) int }
        type MacBox struct { V int }
        impl MacShow for MacBox { fn Render(self) int { return self.V + 2 } }
        macro Eval() Ast {
            b := MacBox{V: 9}
            return ast_parse_expr(int_to_string(b.Render()))
        }
    "#;
    let h_src = r#"
        package h
        import "dm"
        type HasOut interface { type Out; fn Dummy(self) int }
        #[derive(dm.DeriveHasOut)]
        type Seed struct { V int }
    "#;
    let main_src = r#"
        package main
        import "dm"
        import "h"

        type HasOut interface { type Out; fn Dummy(self) int }
        #[derive(dm.MakeGen)]
        #[derive(dm.DeriveHasOut)]
        type Seed struct { V int }

        // Chal14-D3: helper & holder mentioning derive-generated `Generated`
        type GenHolder struct { G Generated }
        fn UseGen(g Generated) int {
            gh := GenHolder{G: g}
            return gh.G.X + 1
        }
        type Dual interface {
            fn Pure(self) int
            fn RuntimeOnly(self) int
        }
        type Thing struct { V int }
        impl Dual for Thing {
            fn Pure(self) int { return self.V + 3 }
            fn RuntimeOnly(self) int { return UseGen(Generated{X: self.V}) }
        }

        // Chal14-D4: impls mentioning derive-generated `Seed.Out` and `h.Seed.Out`
        type Show interface {
            type Out
            fn Render(self) Self.Out
        }
        impl Show for int {
            type Out = Seed.Out
            fn Render(self) Seed.Out { return self + 4 }
        }
        type Shared struct { V int }
        impl Shared {
            fn Ok(self) int { return self.V + 5 }
            fn Render(self) h.Seed.Out { return self.V + 6 }
        }

        macro LocalEval() Ast {
            t := Thing{V: 4}
            s := Shared{V: 5}
            return ast_parse_expr(int_to_string(t.Pure() + s.Ok()))
        }
        fn Run() int {
            t := Thing{V: 2}
            s := Shared{V: 3}
            var n int = 10
            return dm.Eval!() + LocalEval!() + t.RuntimeOnly() + n.Render() + s.Render()
        }
    "#;
    // dm.Eval!() = 11, LocalEval!() = 7 + 10 = 17, t.RuntimeOnly() = 3, n.Render() = 14, s.Render() = 9 => 54
    let jit = mink_test_support::compile_jit_from_packages(&[
        ("dm/dm.mink", dm_src),
        ("h/h.mink", h_src),
        ("main.mink", main_src),
    ]);
    assert_eq!(jit.call_i64("Run"), 54);
    let aot_main =
        format!("{main_src}\nfn main() {{ if Run() != 54 {{ panic(\"bad d3/d4\") }} }}\n");
    assert_elf_obj(&mink_test_support::compile_object_from_packages(&[
        ("dm/dm.mink", dm_src),
        ("h/h.mink", h_src),
        ("main.mink", &aot_main),
    ]));

    // Negative control D3: macro references `UseGen` -> pre-expansion E0202
    let bad_d3_src = r#"
        package main
        import "dm"
        #[derive(dm.MakeGen)]
        type Seed struct { V int }
        fn UseGen(g Generated) int { return g.X }
        macro BadCall() Ast {
            f := UseGen
            return ast_parse_expr("1")
        }
        fn Run() int { return BadCall!() }
    "#;
    let out_d3 = mink_driver::check_packages(&[("dm/dm.mink", dm_src), ("main.mink", bad_d3_src)]);
    assert!(
        out_d3.has_errors()
            && out_d3.typed.is_none()
            && out_d3.mir.is_none()
            && out_d3
                .diagnostics
                .iter()
                .any(|d| d.code.as_deref() == Some("E0202")),
        "expected pre-expansion E0202 when macro references UseGen, got: {:?}",
        out_d3.diagnostics
    );

    // Negative control D4: macro calls `n.Render()` on unexpanded `Seed.Out` -> pre-expansion E0257
    let bad_d4_src = r#"
        package main
        import "dm"
        type HasOut interface { type Out; fn Dummy(self) int }
        #[derive(dm.DeriveHasOut)]
        type Seed struct { V int }
        type Show interface { type Out; fn Render(self) Self.Out }
        impl Show for int {
            type Out = Seed.Out
            fn Render(self) Seed.Out { return self + 1 }
        }
        macro BadAssoc() Ast {
            var n int = 4
            return ast_parse_expr(int_to_string(n.Render()))
        }
        fn Run() int { return BadAssoc!() }
    "#;
    let out_d4 = mink_driver::check_packages(&[("dm/dm.mink", dm_src), ("main.mink", bad_d4_src)]);
    assert!(
        out_d4.has_errors()
            && out_d4.typed.is_none()
            && out_d4.mir.is_none()
            && out_d4
                .diagnostics
                .iter()
                .any(|d| d.code.as_deref() == Some("E0257")),
        "expected pre-expansion E0257 when macro calls n.Render() on unexpanded Seed.Out, got: {:?}",
        out_d4.diagnostics
    );
}

#[test]
fn exec_and_aot_cluster2_iter8_adv_edge_cases() {
    // 1. Adv-1: Unreached cyclic runtime struct `CycleA <-> CycleB` in `dead` does NOT abort macro
    //    JIT (`typed.is_some()`, post-expansion rejects with `E0220`), whereas reaching `CycleA`
    //    in a macro rejects pre-expansion (`typed.is_none()`, `E0220`).
    let dead_cycle_src = r#"
        package dead
        type CycleA struct { B CycleB }
        type CycleB struct { A CycleA }
    "#;
    let main_unreached_cycle = r#"
        package main
        import "dead"
        macro M() Ast { return ast_parse_expr("7") }
        fn UseCycle(c *dead.CycleA) int { return M!() }
        fn Run() int { return M!() }
    "#;
    let out_unreached = mink_driver::check_packages(&[
        ("dead/dead.mink", dead_cycle_src),
        ("main.mink", main_unreached_cycle),
    ]);
    assert!(
        out_unreached.has_errors()
            && out_unreached.typed.is_some()
            && out_unreached.mir.is_none()
            && out_unreached
                .diagnostics
                .iter()
                .any(|d| d.code.as_deref() == Some("E0220")),
        "unreached cycle in dead must succeed macro JIT and fail post-expansion with E0220, got: {:?}",
        out_unreached.diagnostics
    );

    let main_reached_cycle = r#"
        package main
        import "dead"
        macro M() Ast {
            var x Option[*dead.CycleA] = None
            return ast_parse_expr("7")
        }
        fn Run() int { return M!() }
    "#;
    let out_reached_cycle = mink_driver::check_packages(&[
        ("dead/dead.mink", dead_cycle_src),
        ("main.mink", main_reached_cycle),
    ]);
    assert!(
        out_reached_cycle.has_errors()
            && out_reached_cycle.typed.is_none()
            && out_reached_cycle.mir.is_none()
            && out_reached_cycle
                .diagnostics
                .iter()
                .any(|d| d.code.as_deref() == Some("E0220")),
        "macro touching dead.CycleA must fail pre-expansion with E0220, got: {:?}",
        out_reached_cycle.diagnostics
    );

    // 2. Adv-2: Same-package `macro Foo` + runtime helper `fn Foo` in BOTH declaration orders
    //    (JIT + AOT ELF).
    for macro_first in [true, false] {
        let decls = if macro_first {
            r#"
            macro Foo() Ast { return ast_parse_expr(int_to_string(Foo() + 1)) }
            fn Foo() int { return 20 }
            "#
        } else {
            r#"
            fn Foo() int { return 20 }
            macro Foo() Ast { return ast_parse_expr(int_to_string(Foo() + 1)) }
            "#
        };
        let src = format!(
            r#"
            package main
            {decls}
            fn Run() int {{ return Foo!() + Foo() }}
        "#
        );
        let jit = mink_test_support::compile_jit_from_packages(&[("main.mink", &src)]);
        assert_eq!(jit.call_i64("Run"), 41);
        let aot = format!("{src}\nfn main() {{ if Run() != 41 {{ panic(\"bad adv2\") }} }}\n");
        assert_elf_obj(&mink_test_support::compile_object_from_packages(&[(
            "main.mink",
            &aot,
        )]));
    }

    // 3. Adv-3: Invalid-bound blanket `impl[T GenIface] DeadShow for T` where `GenIface` is
    //    generated by custom derive must NOT turn into unconstrained blanket impl or collide
    //    (`E0258`) with macro's `impl MacShow for MacBox { fn Render(self) int }`.
    let dm_iface_src = r#"
        package dm
        #[derive_macro]
        macro MakeGenIface(target Ast) Ast {
            name := ast_name(target)
            if len(name) > 0 {
                return ast_parse_decls("type GenIface interface { fn Tag(self) int }")
            }
            return ast_parse_decls("")
        }
        type MacShow interface { fn Render(self) int }
        type MacBox struct { V int }
        impl MacShow for MacBox { fn Render(self) int { return self.V + 100 } }
        macro Eval() Ast {
            b := MacBox{V: 23}
            return ast_parse_expr(int_to_string(b.Render()))
        }
    "#;
    let main_adv3 = r#"
        package main
        import "dm"
        #[derive(dm.MakeGenIface)]
        type Seed struct { V int }
        type DeadShow interface { fn Render(self) int }
        impl[T GenIface] DeadShow for T {
            fn Render(self) int { return self.Tag() + 1 }
        }
        impl GenIface for Seed { fn Tag(self) int { return self.V } }
        fn Run() int {
            s := Seed{V: 9}
            return dm.Eval!() + s.Render()
        }
    "#;
    let jit_adv3 = mink_test_support::compile_jit_from_packages(&[
        ("dm/dm.mink", dm_iface_src),
        ("main.mink", main_adv3),
    ]);
    assert_eq!(jit_adv3.call_i64("Run"), 133);
    let aot_adv3 =
        format!("{main_adv3}\nfn main() {{ if Run() != 133 {{ panic(\"bad adv3\") }} }}\n");
    assert_elf_obj(&mink_test_support::compile_object_from_packages(&[
        ("dm/dm.mink", dm_iface_src),
        ("main.mink", &aot_adv3),
    ]));

    // 4. Adv-8: Same-target private method & private assoc collision on `int` across `dead` & `m`,
    //    plus `E0261` negative control, plus non-importing sibling inherent call + assoc-target impl.
    let dead_priv_src = r#"
        package dead
        type deadPriv interface {
            type secret
            fn secret_fn(self) Self.secret
        }
        impl deadPriv for int {
            type secret = bool
            fn secret_fn(self) bool { return true }
        }
        fn callDead[T deadPriv](x T) T.secret { return x.secret_fn() }
        fn UseDead() int {
            var n int = 1
            if callDead(n) { return 5 }
            return 0
        }
    "#;
    let m_priv_src = r#"
        package m
        type myPriv interface {
            type secret
            fn secret_fn(self) Self.secret
        }
        impl myPriv for int {
            type secret = int
            fn secret_fn(self) int { return self + 10 }
        }
        macro Eval() Ast {
            var n int = 5
            var x int.secret = n.secret_fn()
            return ast_parse_expr(int_to_string(x))
        }
    "#;
    let main_priv_src = r#"
        package main
        import "dead"
        import "m"
        fn Run() int { return m.Eval!() + dead.UseDead() }
    "#;
    let jit_priv = mink_test_support::compile_jit_from_packages(&[
        ("dead/dead.mink", dead_priv_src),
        ("m/m.mink", m_priv_src),
        ("main.mink", main_priv_src),
    ]);
    assert_eq!(jit_priv.call_i64("Run"), 20);
    let aot_priv =
        format!("{main_priv_src}\nfn main() {{ if Run() != 20 {{ panic(\"bad adv8\") }} }}\n");
    assert_elf_obj(&mink_test_support::compile_object_from_packages(&[
        ("dead/dead.mink", dead_priv_src),
        ("m/m.mink", m_priv_src),
        ("main.mink", &aot_priv),
    ]));

    // Negative control: calling foreign private `secret_fn` with only 1 inaccessible candidate -> E0261
    let main_priv_bad = r#"
        package main
        import "dead"
        macro BadPriv() Ast {
            var n int = 1
            if n.secret_fn() { return ast_parse_expr("1") }
            return ast_parse_expr("0")
        }
        fn Run() int { return BadPriv!() + dead.UseDead() }
    "#;
    let out_priv_bad = mink_driver::check_packages(&[
        ("dead/dead.mink", dead_priv_src),
        ("main.mink", main_priv_bad),
    ]);
    assert!(
        out_priv_bad.has_errors()
            && out_priv_bad.typed.is_none()
            && out_priv_bad
                .diagnostics
                .iter()
                .any(|d| d.code.as_deref() == Some("E0261")),
        "expected E0261 when macro calls single foreign private method on int, got: {:?}",
        out_priv_bad.diagnostics
    );

    // 5. Generic nominal bound-proof closure (`Option[*Holder[Bad]]` in macro without constructing
    //    `Holder[Bad]` flushes `impl I for Bad`'s deferred E0202 pre-expansion).
    let holder_bad_src = r#"
        package main
        type I interface { type Out; fn Dummy(self) int }
        type Bad struct { V int }
        impl I for Bad {
            type Out = NoSuchType
            fn Dummy(self) int { return self.V }
        }
        type Holder[T I] struct { F T.Out }
        macro Eval() Ast {
            var x Option[*Holder[Bad]] = None
            return ast_parse_expr("1")
        }
        fn Run() int { return Eval!() }
    "#;
    let out_holder_bad = mink_driver::check_packages(&[("main.mink", holder_bad_src)]);
    assert!(
        out_holder_bad.has_errors()
            && out_holder_bad.typed.is_none()
            && out_holder_bad.mir.is_none()
            && out_holder_bad
                .diagnostics
                .iter()
                .any(|d| d.code.as_deref() == Some("E0202")),
        "Option[*Holder[Bad]] in macro must flush Impl(Bad for I) E0202 pre-expansion, got: {:?}",
        out_holder_bad.diagnostics
    );

    // 6. Option 1 non-pruning guarantees (Explorer 2 New Bug #1 + assoc-projected receiver):
    //    non-importing sibling `h3` calling inherent `Item.SecretVal()` returned via program-wide
    //    interface impl, AND `impl Ext for h1.OutBox` called on `h1.MakeOut(s)` (returning
    //    `h1.Seed.Out`) when the macro NEVER names `h1.OutBox` syntactically!
    let h0_src = r#"
        package h0
        type Tag struct { V int }
    "#;
    let h1_src = r#"
        package h1
        type Item struct { V int }
        impl Item {
            fn SecretVal(self) int { return self.V + 7 }
        }
        type HasBox interface { type Out; fn Tag(self) int }
        type Seed struct { V int }
        type OutBox struct { V int }
        impl HasBox for Seed {
            type Out = OutBox
            fn Tag(self) int { return self.V }
        }
        fn MakeOut(s Seed) Seed.Out {
            return OutBox{V: s.V}
        }
    "#;
    let h3_src = r#"
        package h3
        import "h0"
        fn CallFromSibling(t h0.Tag) int {
            x := t.Make()
            return x.SecretVal()
        }
    "#;
    let main_opt1_src = r#"
        package main
        import "h0"
        import "h1"
        import "h3"
        type Prod interface {
            type Out
            fn Make(self) Self.Out
        }
        impl Prod for h0.Tag {
            type Out = h1.Item
            fn Make(self) h1.Item { return h1.Item{V: self.V} }
        }
        type Ext interface { fn Score(self) int }
        impl Ext for h1.OutBox {
            fn Score(self) int { return self.V * 3 }
        }
        macro Eval() Ast {
            t := h0.Tag{V: 5}
            ob := h1.MakeOut(h1.Seed{V: 4})
            return ast_parse_expr(int_to_string(h3.CallFromSibling(t) + ob.Score()))
        }
        fn Run() int { return Eval!() }
    "#;
    // h3.CallFromSibling(t) = 12, ob.Score() = 12 => 24
    let jit_opt1 = mink_test_support::compile_jit_from_packages(&[
        ("h0/h0.mink", h0_src),
        ("h1/h1.mink", h1_src),
        ("h3/h3.mink", h3_src),
        ("main.mink", main_opt1_src),
    ]);
    assert_eq!(jit_opt1.call_i64("Run"), 24);
    let aot_opt1 =
        format!("{main_opt1_src}\nfn main() {{ if Run() != 24 {{ panic(\"bad opt1\") }} }}\n");
    assert_elf_obj(&mink_test_support::compile_object_from_packages(&[
        ("h0/h0.mink", h0_src),
        ("h1/h1.mink", h1_src),
        ("h3/h3.mink", h3_src),
        ("main.mink", &aot_opt1),
    ]));
}

// ============================================================================
// Iteration 9: Chal15-D1 (Polymorphic Recursion + sweep_place) &
//              Rev16 / Chal16-D1/D2/D3 (Demand-Driven Macro Closure Soundness)
// ============================================================================

#[test]
fn exec_and_aot_and_diag_cluster1_chal15_d1_poly_recursion_and_sweep_place() {
    let run_jit_and_aot = |label: &str, src: &str, expected: i64| {
        let jit = mink_test_support::compile_jit_from_packages(&[("main.mink", src)]);
        assert_eq!(jit.call_i64("Run"), expected, "{label}: JIT mismatch");
        let aot =
            format!("{src}\nfn main() {{ if Run() != {expected} {{ panic(\"bad {label}\") }} }}\n");
        assert_elf_obj(&mink_test_support::compile_object_from_packages(&[(
            "main.mink",
            &aot,
        )]));
    };

    // 1. All 10 valid finite polymorphic recursion patterns (JIT + AOT ELF):
    // poly_01: 2-level pointer traversal on `Poly[T]`
    run_jit_and_aot(
        "poly_01",
        r#"
            package main
            type Poly[T] struct {
                Next Option[*Poly[*T]]
                Val T
            }
            fn Run() int {
                x := 10
                p1 := Poly[*int]{ Next: None, Val: &x }
                p0 := Poly[int]{ Next: Some(&p1), Val: 32 }
                match p0.Next {
                    Some(n) => { return p0.Val + *n.Val }
                    None => { return 0 }
                }
            }
        "#,
        42,
    );

    // poly_02: Okasaki FingerTree `Nest[T]`
    run_jit_and_aot(
        "poly_02",
        r#"
            package main
            type Nest[T] struct {
                Next Option[*Nest[(T, T)]]
                Val T
            }
            fn Run() int {
                n1 := Nest[(int, int)]{ Next: None, Val: (40, 50) }
                n0 := Nest[int]{ Next: Some(&n1), Val: 9 }
                match n0.Next {
                    Some(n) => { return n0.Val + n.Val.0 + n.Val.1 }
                    None => { return 0 }
                }
            }
        "#,
        99,
    );

    // poly_03: Polymorphically recursive enum `PolyEnum[T]`
    run_jit_and_aot(
        "poly_03",
        r#"
            package main
            type PolyEnum[T] enum {
                Leaf(T)
                Node(*PolyEnum[*T])
            }
            fn Run() int {
                x := 55
                var inner PolyEnum[*int] = PolyEnum.Leaf(&x)
                var outer PolyEnum[int] = PolyEnum.Node(&inner)
                match outer {
                    PolyEnum.Leaf(v) => { return v }
                    PolyEnum.Node(p) => {
                        match *p {
                            PolyEnum.Leaf(ptr) => { return *ptr }
                            PolyEnum.Node(_) => { return 0 }
                        }
                    }
                }
            }
        "#,
        55,
    );

    // poly_04: Slice indirection `PolySlice[T]`
    run_jit_and_aot(
        "poly_04",
        r#"
            package main
            type PolySlice[T] struct {
                Kids []PolySlice[*T]
                Val T
            }
            fn Run() int {
                x := 7
                k := PolySlice[*int]{ Kids: []PolySlice[**int]{}, Val: &x }
                root := PolySlice[int]{ Kids: []PolySlice[*int]{k}, Val: 10 }
                return root.Val + *root.Kids[0].Val
            }
        "#,
        17,
    );

    // poly_05: Function-pointer indirection `PolyFn[T]`
    run_jit_and_aot(
        "poly_05",
        r#"
            package main
            type PolyFn[T] struct {
                Step Option[fn(*PolyFn[*T]) int]
                Val T
            }
            fn read_ptr(p *PolyFn[*int]) int { return *p.Val }
            fn Run() int {
                x := 13
                p1 := PolyFn[*int]{ Step: None, Val: &x }
                p0 := PolyFn[int]{ Step: Some(read_ptr), Val: 10 }
                match p0.Step {
                    Some(f) => { return p0.Val + f(&p1) }
                    None => { return 0 }
                }
            }
        "#,
        23,
    );

    // poly_06: Associated-type polymorphic recursion `PolyAssoc[Leaf]`
    run_jit_and_aot(
        "poly_06",
        r#"
            package main
            type I interface { type Out; fn Tag(self) int }
            type Leaf struct { V int }
            impl I for Leaf { type Out = int; fn Tag(self) int { return self.V } }
            type W[T I] struct { Inner T }
            impl[T I] I for W[T] { type Out = T.Out; fn Tag(self) int { return 0 } }
            type PolyAssoc[T I] struct {
                Next Option[*PolyAssoc[W[T]]]
                Val T.Out
            }
            fn Run() int {
                p1 := PolyAssoc[W[Leaf]]{ Next: None, Val: 37 }
                p0 := PolyAssoc[Leaf]{ Next: Some(&p1), Val: 40 }
                match p0.Next {
                    Some(n) => { return p0.Val + n.Val }
                    None => { return 0 }
                }
            }
        "#,
        77,
    );

    // poly_07: Macro-JIT `Poly[int]`
    run_jit_and_aot(
        "poly_07",
        r#"
            package main
            type Poly[T] struct {
                Next Option[*Poly[*T]]
                Val T
            }
            macro M() Ast {
                x := 12
                p1 := Poly[*int]{ Next: None, Val: &x }
                p0 := Poly[int]{ Next: Some(&p1), Val: 30 }
                match p0.Next {
                    Some(n) => { return ast_parse_expr(int_to_string(p0.Val + *n.Val)) }
                    None => { return ast_parse_expr("0") }
                }
            }
            fn Run() int { return M!() }
        "#,
        42,
    );

    // poly_08: Channel indirection `PolyChan[T]`
    run_jit_and_aot(
        "poly_08",
        r#"
            package main
            type PolyChan[T] struct {
                Ch chan PolyChan[*T]
                Val T
            }
            fn Run() int {
                ch := make(chan PolyChan[*int], 1)
                x := 11
                ch <- PolyChan[*int]{ Ch: make(chan PolyChan[**int], 1), Val: &x }
                root := PolyChan[int]{ Ch: ch, Val: 20 }
                match <-root.Ch {
                    Some(recv) => { return root.Val + *recv.Val }
                    None => { return 0 }
                }
            }
        "#,
        31,
    );

    // poly_09: Map indirection `PolyMap[T]`
    run_jit_and_aot(
        "poly_09",
        r#"
            package main
            type PolyMap[T] struct {
                M map[int]PolyMap[*T]
                Val T
            }
            fn Run() int {
                m := make(map[int]PolyMap[*int])
                x := 21
                m[1] = PolyMap[*int]{ M: make(map[int]PolyMap[**int]), Val: &x }
                root := PolyMap[int]{ M: m, Val: 40 }
                match root.M[1] {
                    Some(v) => { return root.Val + *v.Val }
                    None => { return 0 }
                }
            }
        "#,
        61,
    );

    // poly_10: Mutual polymorphic recursion `PolyA[T] <-> PolyB[*T]`
    run_jit_and_aot(
        "poly_10",
        r#"
            package main
            type PolyA[T] struct {
                B Option[*PolyB[*T]]
                Val T
            }
            type PolyB[T] struct {
                A Option[*PolyA[T]]
                Val T
            }
            fn Run() int {
                x := 44
                b := PolyB[*int]{ A: None, Val: &x }
                a := PolyA[int]{ B: Some(&b), Val: 40 }
                match a.B {
                    Some(bp) => { return a.Val + *bp.Val }
                    None => { return 0 }
                }
            }
        "#,
        84,
    );

    // Depth-30 sharing DAG above `Poly[int]` must stay O(|V| + |E|) (< 500 ms).
    let mut dag_defs = String::from(
        "package main\ntype Poly[T] struct { Next Option[*Poly[*T]]; Val T }\ntype D0 struct { P *Poly[int] }\n",
    );
    for i in 1..=30 {
        dag_defs.push_str(&format!(
            "type D{i} struct {{ A *D{prev}; B *D{prev} }}\n",
            prev = i - 1
        ));
    }
    dag_defs.push_str(
        "fn UseDag(d *D30) int { return 88 }\nfn Run() int { var x Option[*D30] = None; match x { Some(p) => { return UseDag(p) } None => { return 88 } } }\n",
    );
    let t_dag = std::time::Instant::now();
    run_jit_and_aot("dag30_above_poly", &dag_defs, 88);
    let dag_elapsed = t_dag.elapsed();
    assert!(
        dag_elapsed < std::time::Duration::from_millis(500),
        "D30 above Poly[int] took {dag_elapsed:?} (expected < 500 ms)"
    );

    // 2. Negative controls (`E0257`, `mir.is_none()`):
    let w75_leaf = nest_generic_type("W", "Leaf", 75);
    let w63_leaf = nest_generic_type("W", "Leaf", 63);
    let w64_leaf = nest_generic_type("W", "Leaf", 64);
    let assoc_prelude = r#"
        type I interface { type Out; fn Dummy(self) int }
        type Leaf struct { V int }
        impl I for Leaf { type Out = string; fn Dummy(self) int { return self.V } }
        type W[T I] struct { Inner T }
        impl[T I] I for W[T] { type Out = T.Out; fn Dummy(self) int { return 0 } }
        type Holder[T I] struct { F T.Out; Tag int }
    "#;

    let assert_e0257_mir_none = |label: &str, src: &str| {
        let out = mink_driver::check_packages(&[("main.mink", src)]);
        assert!(
            out.has_errors()
                && out.mir.is_none()
                && out
                    .diagnostics
                    .iter()
                    .any(|d| d.code.as_deref() == Some("E0257")),
            "{label}: expected E0257 + mir.is_none(), got mir={}, diags={:?}",
            out.mir.is_some(),
            out.diagnostics
        );
    };

    // Neg 1: `Poly[Holder[W^75[Leaf]]]`
    assert_e0257_mir_none(
        "poly_overflow_arg",
        &format!(
            r#"
            package main
            {assoc_prelude}
            type Poly[T] struct {{ Next Option[*Poly[*T]]; Val T }}
            fn Run() int {{
                var p Option[*Poly[Holder[{w75_leaf}]]] = None
                return 0
            }}
        "#
        ),
    );

    // Neg 2: `PolyAssoc[W^75[Leaf]]`
    assert_e0257_mir_none(
        "poly_assoc_overflow",
        &format!(
            r#"
            package main
            {assoc_prelude}
            type PolyAssoc[T I] struct {{ Next Option[*PolyAssoc[W[T]]]; Val T.Out }}
            fn Run() int {{
                var p Option[*PolyAssoc[{w75_leaf}]] = None
                return 0
            }}
        "#
        ),
    );

    // Neg 3: Nested non-recursive `Box[Box[Holder[W^75[Leaf]]]]` (verifies `args` visited BEFORE inserting `active_owners`)
    assert_e0257_mir_none(
        "nested_box_overflow",
        &format!(
            r#"
            package main
            {assoc_prelude}
            type Box[T] struct {{ Inner T }}
            fn Run() int {{
                var b Option[*Box[Box[Holder[{w75_leaf}]]]] = None
                return 0
            }}
        "#
        ),
    );

    // Neg 4: Chained projection `p.Next.Tag` on `PolyBad[W^63[Leaf]]` -> `sweep_place` catches `PolyBad[W^64[Leaf]]`!
    assert_e0257_mir_none(
        "sweep_place_chained_projection_w63_to_w64",
        &format!(
            r#"
            package main
            {assoc_prelude}
            type PolyBad[T I] struct {{
                Next *PolyBad[W[T]]
                Bad Holder[T]
                Tag int
            }}
            fn Step(p *PolyBad[{w63_leaf}]) int {{
                return p.Next.Tag
            }}
            fn Run() int {{
                var x Option[*PolyBad[{w63_leaf}]] = None
                match x {{
                    Some(p) => {{ return Step(p) }}
                    None => {{ return 0 }}
                }}
            }}
        "#
        ),
    );

    // Neg 5: Truncated `PolyBad[W^63[Leaf]]` walk must NOT poison `Option[*PolyBad[W^64[Leaf]]]` in `done`!
    assert_e0257_mir_none(
        "unpoisoned_done_cache_w63_then_w64",
        &format!(
            r#"
            package main
            {assoc_prelude}
            type PolyBad[T I] struct {{
                Next Option[*PolyBad[W[T]]]
                Bad Holder[T]
                Tag int
            }}
            fn Run() int {{
                var p Option[PolyBad[{w63_leaf}]] = None
                var q Option[*PolyBad[{w64_leaf}]] = None
                return 0
            }}
        "#
        ),
    );
}

#[test]
fn diag_and_exec_cluster2_rev16_and_chal16_d1_d2_d3_demand_closure() {
    let assert_pre_exp_error = |label: &str, src: &str, expected_code: &str| {
        let out = mink_driver::check_packages(&[("main.mink", src)]);
        assert!(
            out.has_errors()
                && out.typed.is_none()
                && out.mir.is_none()
                && out
                    .diagnostics
                    .iter()
                    .any(|d| d.code.as_deref() == Some(expected_code)),
            "{label}: expected pre-expansion {expected_code} with typed=None & mir=None, got typed={}, mir={}, diags={:?}",
            out.typed.is_some(),
            out.mir.is_some(),
            out.diagnostics
        );
    };

    // ------------------------------------------------------------------------
    // Rev16 Counterexamples 1A, 1B, 1C (+ Param(0, "T") shadowing corner case)
    // ------------------------------------------------------------------------

    // Rev16 Counterexample 1A: well-bounded `fn Helper[A J]` with `Option[Holder[Box[A]]]`
    assert_pre_exp_error(
        "rev16_1a",
        r#"
            package main
            type J interface { fn Jm(self) int }
            type I interface { type Out }
            type Box[U J] struct { V U }
            impl[U J] I for Box[U] { type Out = NoSuchType }
            type Holder[T I] struct { F T.Out }
            type Good struct { V int }
            impl J for Good { fn Jm(self) int { return self.V } }
            fn Helper[A J](g A) int {
                var x Option[Holder[Box[A]]] = None
                return g.Jm()
            }
            macro Eval() Ast {
                return ast_parse_expr(int_to_string(Helper(Good{V: 7})))
            }
            fn Run() int { return Eval!() }
        "#,
        "E0202",
    );

    // Rev16 Counterexample 1B (struct `Wrap[A J]` + blanket `impl[U J] I for U`)
    assert_pre_exp_error(
        "rev16_1b_struct",
        r#"
            package main
            type J interface { fn Jm(self) int }
            type I interface { type Out }
            impl[U J] I for U { type Out = NoSuchType }
            type Holder[T I] struct { F T.Out }
            type Wrap[A J] struct { H Holder[A] }
            type Good struct { V int }
            impl J for Good { fn Jm(self) int { return self.V } }
            macro Eval() Ast {
                var x Option[Wrap[Good]] = None
                return ast_parse_expr("1")
            }
            fn Run() int { return Eval!() }
        "#,
        "E0202",
    );

    // Rev16 Counterexample 1B (generic fn `Helper[A J]` + blanket `impl[U J] I for U`)
    assert_pre_exp_error(
        "rev16_1b_fn",
        r#"
            package main
            type J interface { fn Jm(self) int }
            type I interface { type Out }
            impl[U J] I for U { type Out = NoSuchType }
            type Holder[T I] struct { F T.Out }
            type Good struct { V int }
            impl J for Good { fn Jm(self) int { return self.V } }
            fn Helper[A J](g A) int {
                var x Option[Holder[A]] = None
                return g.Jm()
            }
            macro Eval() Ast {
                return ast_parse_expr(int_to_string(Helper(Good{V: 7})))
            }
            fn Run() int { return Eval!() }
        "#,
        "E0202",
    );

    // Rev16 Counterexample 1C: unbounded `Wrap[A] { H Holder[A] }` with `Option[Wrap[Bad]]`
    assert_pre_exp_error(
        "rev16_1c",
        r#"
            package main
            type I interface { type Out }
            type Bad struct { V int }
            impl I for Bad { type Out = NoSuchType }
            type Holder[T I] struct { F T.Out }
            type Wrap[A] struct { H Holder[A] }
            macro Eval() Ast {
                var x Option[Wrap[Bad]] = None
                return ast_parse_expr("1")
            }
            fn Run() int { return Eval!() }
        "#,
        "E0202",
    );

    // Param(0, "T") shadowing corner case: unbounded `Wrap[T]` instantiated with bounded `T J`
    assert_pre_exp_error(
        "rev16_param_shadowing",
        r#"
            package main
            type J interface { fn Jm(self) int }
            type I interface { type Out }
            impl[U J] I for U { type Out = NoSuchType }
            type Holder[T I] struct { F T.Out }
            type Wrap[T] struct { H Holder[T] }
            type Good struct { V int }
            impl J for Good { fn Jm(self) int { return self.V } }
            fn Foo[T J](g T) int {
                var x Option[Wrap[T]] = None
                return g.Jm()
            }
            macro Eval() Ast {
                return ast_parse_expr(int_to_string(Foo(Good{V: 3})))
            }
            fn Run() int { return Eval!() }
        "#,
        "E0202",
    );

    // ------------------------------------------------------------------------
    // Chal16-D1 Probes (g2_02c, g2_02d, g2_02f, g2_02h, g2_02i_a, g2_02j, g2_02k)
    // ------------------------------------------------------------------------

    // g2_02c: `Wrap[X] { H Option[*Holder[X]] }`
    assert_pre_exp_error(
        "chal16_d1_g2_02c",
        r#"
            package main
            type I interface { type Out }
            type Bad struct {}
            impl I for Bad { type Out = NoSuchType }
            type Holder[T I] struct { F T.Out }
            type Wrap[X] struct { H Option[*Holder[X]] }
            macro Eval() Ast {
                var w Option[*Wrap[Bad]] = None
                return ast_parse_expr("1")
            }
            fn Run() int { return Eval!() }
        "#,
        "E0202",
    );

    // g2_02f: `Outer[T I1] { F Option[Inner[T.Out]] }`
    assert_pre_exp_error(
        "chal16_d1_g2_02f",
        r#"
            package main
            type I1 interface { type Out }
            type I2 interface { type Val }
            type Seed struct {}
            type Bad struct {}
            impl I1 for Seed { type Out = Bad }
            impl I2 for Bad { type Val = NoSuchType }
            type Inner[U I2] struct { G U.Val }
            type Outer[T I1] struct { F Option[Inner[T.Out]] }
            macro Eval() Ast {
                var o Option[Outer[Seed]] = None
                return ast_parse_expr("1")
            }
            fn Run() int { return Eval!() }
        "#,
        "E0202",
    );

    // g2_02d: `OuterEnum[T I1] { A(Inner[T.Out]); B }`
    assert_pre_exp_error(
        "chal16_d1_g2_02d",
        r#"
            package main
            type I1 interface { type Out }
            type I2 interface { type Val }
            type Seed struct {}
            type Bad struct {}
            impl I1 for Seed { type Out = Bad }
            impl I2 for Bad { type Val = NoSuchType }
            type Inner[U I2] struct { G U.Val }
            type OuterEnum[T I1] enum { A(Inner[T.Out]); B }
            macro Eval() Ast {
                e := OuterEnum[Seed].B
                match e {
                    OuterEnum.A(_) => { return ast_parse_expr("999") }
                    OuterEnum.B => { return ast_parse_expr("7") }
                }
            }
            fn Run() int { return Eval!() }
        "#,
        "E0202",
    );

    // g2_02h: Zero-diagnostic silent JIT corruption attack with `Bad.Val = Generated` + `MakeGen!()`
    assert_pre_exp_error(
        "chal16_d1_g2_02h_zero_diag",
        r#"
            package main
            type I1 interface { type Out }
            type I2 interface { type Val }
            type Seed struct {}
            type Bad struct {}
            impl I1 for Seed { type Out = Bad }
            impl I2 for Bad { type Val = Generated }
            type Inner[U I2] struct { G U.Val }
            type OuterEnum[T I1] enum { A(Inner[T.Out]); B }
            macro MakeGen() Ast { return ast_parse_decls("type Generated struct { A int; B int; C int }") }
            macro Eval() Ast {
                e := OuterEnum[Seed].B
                match e {
                    OuterEnum.A(_) => { return ast_parse_expr("999") }
                    OuterEnum.B => { return ast_parse_expr("7") }
                }
            }
            MakeGen!()
            fn Run() int { return Eval!() }
        "#,
        "E0202",
    );

    // g2_02i_a: Hidden `E0220` value cycle `CycleA <-> CycleB` in `OuterEnum[Seed].B`
    assert_pre_exp_error(
        "chal16_d1_g2_02i_a_cycle",
        r#"
            package main
            type I1 interface { type Out }
            type I2 interface { type Val }
            type Seed struct {}
            type Bad struct {}
            type CycleA struct { B CycleB }
            type CycleB struct { A CycleA }
            impl I1 for Seed { type Out = Bad }
            impl I2 for Bad { type Val = CycleA }
            type Inner[U I2] struct { G U.Val }
            type OuterEnum[T I1] enum { A(Inner[T.Out]); B }
            macro Eval() Ast {
                e := OuterEnum[Seed].B
                match e {
                    OuterEnum.A(_) => { return ast_parse_expr("999") }
                    OuterEnum.B => { return ast_parse_expr("7") }
                }
            }
            fn Run() int { return Eval!() }
        "#,
        "E0220",
    );

    // g2_02j: Hidden `E0257` cyclic assoc `Bad.Val = Bad.Val` in `OuterEnum[Seed].B`
    assert_pre_exp_error(
        "chal16_d1_g2_02j_cyclic_assoc",
        r#"
            package main
            type I1 interface { type Out }
            type I2 interface { type Val }
            type Seed struct {}
            type Bad struct {}
            impl I1 for Seed { type Out = Bad }
            impl I2 for Bad { type Val = Bad.Val }
            type Inner[U I2] struct { G U.Val }
            type OuterEnum[T I1] enum { A(Inner[T.Out]); B }
            macro Eval() Ast {
                e := OuterEnum[Seed].B
                match e {
                    OuterEnum.A(_) => { return ast_parse_expr("999") }
                    OuterEnum.B => { return ast_parse_expr("7") }
                }
            }
            fn Run() int { return Eval!() }
        "#,
        "E0257",
    );

    // g2_02k: `DynIface` param `Option[*Wrap[Bad]]`
    assert_pre_exp_error(
        "chal16_d1_g2_02k_dyn_iface",
        r#"
            package main
            type I interface { type Out }
            type Bad struct {}
            impl I for Bad { type Out = NoSuchType }
            type Holder[T I] struct { F T.Out }
            type Wrap[X] struct { H Option[*Holder[X]] }
            type DynIface interface { fn Take(self, w Option[*Wrap[Bad]]) int }
            macro Eval() Ast {
                var d Option[DynIface] = None
                return ast_parse_expr("1")
            }
            fn Run() int { return Eval!() }
        "#,
        "E0202",
    );

    // ------------------------------------------------------------------------
    // Chal16-D2 Probes (g2_02e, g2_02l, g2_02i_b, generic vtable/bound, valid control, poly fn)
    // ------------------------------------------------------------------------

    // g2_02e: `helper[Seed]()` local `Option[Inner[T.Out]]`
    assert_pre_exp_error(
        "chal16_d2_g2_02e",
        r#"
            package main
            type I1 interface { type Out }
            type I2 interface { type Val }
            type Seed struct {}
            type Bad struct {}
            impl I1 for Seed { type Out = Bad }
            impl I2 for Bad { type Val = NoSuchType }
            type Inner[U I2] struct { G U.Val }
            fn helper[T I1]() int {
                var x Option[Inner[T.Out]] = None
                match x {
                    Option.None => { return 7 }
                    Option.Some(_) => { return 999 }
                }
            }
            macro Eval() Ast { return ast_parse_expr(int_to_string(helper[Seed]())) }
            fn Run() int { return Eval!() }
        "#,
        "E0202",
    );

    // g2_02l: Zero-diagnostic silent JIT corruption attack via `helper[Seed]()` + `MakeGen!()`
    assert_pre_exp_error(
        "chal16_d2_g2_02l_zero_diag",
        r#"
            package main
            type I1 interface { type Out }
            type I2 interface { type Val }
            type Seed struct {}
            type Bad struct {}
            impl I1 for Seed { type Out = Bad }
            impl I2 for Bad { type Val = Generated }
            type Inner[U I2] struct { G U.Val }
            fn helper[T I1]() int {
                var x Option[Inner[T.Out]] = None
                match x {
                    Option.None => { return 7 }
                    Option.Some(_) => { return 999 }
                }
            }
            macro MakeGen() Ast { return ast_parse_decls("type Generated struct { A int; B int; C int }") }
            macro Eval() Ast { return ast_parse_expr(int_to_string(helper[Seed]())) }
            MakeGen!()
            fn Run() int { return Eval!() }
        "#,
        "E0202",
    );

    // g2_02i_b: Hidden `E0220` value cycle in `helper[Seed]()`
    assert_pre_exp_error(
        "chal16_d2_g2_02i_b_cycle",
        r#"
            package main
            type I1 interface { type Out }
            type I2 interface { type Val }
            type Seed struct {}
            type Bad struct {}
            type CycleA struct { B CycleB }
            type CycleB struct { A CycleA }
            impl I1 for Seed { type Out = Bad }
            impl I2 for Bad { type Val = CycleA }
            type Inner[U I2] struct { G U.Val }
            fn helper[T I1]() int {
                var x Option[Inner[T.Out]] = None
                match x {
                    Option.None => { return 7 }
                    Option.Some(_) => { return 999 }
                }
            }
            macro Eval() Ast { return ast_parse_expr(int_to_string(helper[Seed]())) }
            fn Run() int { return Eval!() }
        "#,
        "E0220",
    );

    // Generic `InterfaceCoercion` inside macro: `var d Dyn = Box[Bad]{}` instantiates `Box[T].M` with `[Bad]`
    assert_pre_exp_error(
        "chal16_d2_generic_coercion_vtable",
        r#"
            package main
            type I interface { type Out }
            type Bad struct {}
            impl I for Bad { type Out = NoSuchType }
            type Holder[T I] struct { F T.Out }
            type Dyn interface { fn M(self) int }
            type Box[X] struct { V int }
            impl[X] Dyn for Box[X] {
                fn M(self) int {
                    var h Option[Holder[X]] = None
                    return self.V
                }
            }
            macro Eval() Ast {
                var d Dyn = Box[Bad]{ V: 1 }
                return ast_parse_expr("1")
            }
            fn Run() int { return Eval!() }
        "#,
        "E0202",
    );

    // Valid control (`g2_02b`): `Outer[Seed]`, `Wrap[Good]`, `OuterEnum[Seed].B`, `helper[Seed]()` == 12 (JIT + AOT ELF)
    let valid_ctrl_src = r#"
        package main
        type I1 interface { type Out }
        type I2 interface { type Val }
        type Seed struct {}
        type Good struct {}
        impl I1 for Seed { type Out = Good }
        impl I2 for Good { type Val = int }
        type Inner[U I2] struct { G U.Val }
        type Wrap[X I2] struct { H Option[*Inner[X]] }
        type Outer[T I1] struct { F Option[Inner[T.Out]] }
        type OuterEnum[T I1] enum { A(Inner[T.Out]); B }
        fn helper[T I1]() int {
            var x Option[Inner[T.Out]] = None
            match x {
                Option.None => { return 12 }
                Option.Some(_) => { return 0 }
            }
        }
        macro Eval() Ast {
            var w Option[*Wrap[Good]] = None
            var o Option[Outer[Seed]] = None
            e := OuterEnum[Seed].B
            match e {
                OuterEnum.A(_) => { return ast_parse_expr("0") }
                OuterEnum.B => { return ast_parse_expr(int_to_string(helper[Seed]())) }
            }
        }
        fn Run() int { return Eval!() }
    "#;
    let jit_ctrl = mink_test_support::compile_jit_from_packages(&[("main.mink", valid_ctrl_src)]);
    assert_eq!(jit_ctrl.call_i64("Run"), 12);
    let aot_ctrl =
        format!("{valid_ctrl_src}\nfn main() {{ if Run() != 12 {{ panic(\"bad g2_02b\") }} }}\n");
    assert_elf_obj(&mink_test_support::compile_object_from_packages(&[(
        "main.mink",
        &aot_ctrl,
    )]));

    // Polymorphically recursive generic fn inside macro terminates cleanly at `MAX_INSTS_PER_FUNC`
    // (both with pre-expansion error via `check_packages` AND clean termination in `check_macro_package`).
    let t_poly_fn = std::time::Instant::now();
    assert_pre_exp_error(
        "chal16_d2_poly_recursive_generic_fn_terminates",
        r#"
            package main
            type I interface { type Out }
            type Bad struct {}
            impl I for Bad { type Out = NoSuchType }
            type Holder[T I] struct { F T.Out }
            fn poly_fn[T](n int, v T) int {
                var h Option[Holder[Bad]] = None
                if n <= 0 { return 1 }
                return poly_fn[*T](n - 1, &v) + 1
            }
            macro Eval() Ast {
                return ast_parse_expr(int_to_string(poly_fn(2, 0)))
            }
            fn Run() int { return Eval!() }
        "#,
        "E0202",
    );
    let poly_fn_elapsed = t_poly_fn.elapsed();
    assert!(
        poly_fn_elapsed < std::time::Duration::from_millis(500),
        "polymorphically recursive generic fn in macro took {poly_fn_elapsed:?} (expected < 500 ms)"
    );

    // Valid polymorphically recursive generic fn inside macro: verify `mink_sema::check_macro_package`
    // terminates cleanly in < 500 ms with 0 errors (bounded by `MAX_INSTS_PER_FUNC`).
    let poly_fn_valid_src = r#"
        package main
        fn poly_fn[T](n int, v T) int {
            if n <= 0 { return 1 }
            return poly_fn[*T](n - 1, &v) + 1
        }
        macro Eval() Ast {
            return ast_parse_expr(int_to_string(poly_fn(2, 0)))
        }
        fn Run() int { return Eval!() }
    "#;
    let t_poly_sema = std::time::Instant::now();
    let mut interner = mink_span::Interner::new();
    let mut diags = mink_diagnostics::DiagnosticBag::new();
    let fid = mink_span::FileId(0);
    let mut ast = mink_parser::parse_file(fid, poly_fn_valid_src, &mut interner, &mut diags);
    assert!(!diags.has_errors(), "parse errors: {:?}", diags);
    let mut macro_roots = HashSet::new();
    for &did in &ast.top_level {
        if let mink_ast::DeclKind::Macro {
            name,
            name_span,
            params,
            return_type,
            body,
            kind: _,
        } = ast.decl_kind(did)
        {
            ast.decls.kind_mut()[did.index()] = mink_ast::DeclKind::Func {
                name,
                name_span,
                type_params: mink_ast::IdxRange::new(0, 0),
                receiver: mink_ast::ReceiverKind::None,
                params,
                return_type,
                body: Some(body),
            };
            macro_roots.insert(did);
        }
    }
    let _typed = mink_sema::check_macro_package(&ast, &macro_roots, &mut interner, &mut diags);
    let poly_sema_elapsed = t_poly_sema.elapsed();
    assert!(
        !diags.has_errors() && poly_sema_elapsed < std::time::Duration::from_millis(500),
        "valid poly_fn check_macro_package failed or timed out ({poly_sema_elapsed:?}): {:?}",
        diags
    );

    // ------------------------------------------------------------------------
    // Chal16-D3 Probe (g2_02g: Pass 2 assoc-simplified signature hiding `Holder[Bad]`)
    // ------------------------------------------------------------------------
    assert_pre_exp_error(
        "chal16_d3_g2_02g",
        r#"
            package main
            type I interface { type Out }
            type Bad struct {}
            impl I for Bad { type Out = NoSuchType }
            type Holder[T I] struct { F T.Out }
            type Ignore interface { type Unit }
            impl[X] Ignore for X { type Unit = int }
            fn helper() Holder[Bad].Unit { return 42 }
            macro Eval() Ast { return ast_parse_expr(int_to_string(helper())) }
            fn Run() int { return Eval!() }
        "#,
        "E0202",
    );

    // Bonus Chal16-D2/D3 combined probe: Pass-4 assoc-simplified local inside generic fn body
    assert_pre_exp_error(
        "chal16_d2_d3_generic_body_assoc_simplified_local",
        r#"
            package main
            type I1 interface { type Out }
            type I2 interface { type Val }
            type Seed struct {}
            type Bad struct {}
            impl I1 for Seed { type Out = Bad }
            impl I2 for Bad { type Val = NoSuchType }
            type Inner[U I2] struct { G U.Val }
            type Ignore interface { type Unit }
            impl[X] Ignore for X { type Unit = int }
            fn helper[T I1]() int {
                var x Inner[T.Out].Unit = 1
                return x
            }
            macro Eval() Ast { return ast_parse_expr(int_to_string(helper[Seed]())) }
            fn Run() int { return Eval!() }
        "#,
        "E0202",
    );

    // Bonus Chal16-D2 InterfaceBound probe: bounded call `x.Do()` inside generic fn instantiating
    // generic impl `impl[X] Runner for Box[X]` with `[Bad]`.
    assert_pre_exp_error(
        "chal16_d2_interface_bound_generic_impl_method",
        r#"
            package main
            type I interface { type Out }
            type Bad struct {}
            impl I for Bad { type Out = NoSuchType }
            type Holder[T I] struct { F T.Out }
            type Runner interface { fn Do(self) int }
            type Box[X] struct { V int }
            impl[X] Runner for Box[X] {
                fn Do(self) int {
                    var h Option[Holder[X]] = None
                    return self.V
                }
            }
            fn invoke[R Runner](r R) int { return r.Do() }
            macro Eval() Ast {
                return ast_parse_expr(int_to_string(invoke(Box[Bad]{ V: 5 })))
            }
            fn Run() int { return Eval!() }
        "#,
        "E0202",
    );
}

/// Iteration 10 Cluster 1 (`NominalValidator`) regression suite:
/// - `Rev18` #1: by-value vs behind-indirection same-owner checking (`Step[Mid] -> Step[W^75[Leaf]]`,
///   enum counterpart, `*Wrap` then by-value `Wrap` `req_indir` guard, infinite linear & branching
///   by-value assoc chains capped cleanly at `E0257`, and valid pointer-wrapped `WrapPtr[Poly[*T]]`).
/// - `Rev18` #2 / `Chal17-D1`: multi-node polymorphic SCC root-only finalization (`D30 -> *LoopPoly`,
///   `D30 -> *SelfArg`, `D30 -> *PairA <-> PairB`, `D30 -> PolyIface <-> PolyImpl` all `< 200 ms`),
///   plus non-poisoning negative controls (`SelfArgBad[W^63]` -> `W^64`, `PolyImpl[W^63] <-> PolyIface`).
/// - `Chal17-D2`: scoped `trunc_memo` inside `active_owners` (`Poly[T] -> *D30 -> *Poly[*int]`,
///   `Poly[T] -> *D30[T] -> *Poly[*T]`, and by-value `Poly[T] -> D30 -> *Poly[*int]` all `< 200 ms`,
///   JIT + AOT ELF).
#[test]
fn diag_and_exec_cluster1_iter10_by_val_poly_scc_and_scoped_trunc_memo() {
    let wrap_w = |n: usize, inner: &str| -> String {
        let mut s = inner.to_owned();
        for _ in 0..n {
            s = format!("W[{s}]");
        }
        s
    };

    let assert_e0257_fast = |label: &str, src: &str| {
        let t = std::time::Instant::now();
        let res = mink_driver::check_packages(&[("main.mink", src)]);
        let elapsed = t.elapsed();
        let codes: Vec<&str> = res
            .diagnostics
            .iter()
            .filter_map(|d| d.code.as_deref())
            .collect();
        assert!(
            res.has_errors()
                && codes.contains(&"E0257")
                && res.mir.is_none()
                && elapsed < std::time::Duration::from_millis(500),
            "{label}: expected E0257 with mir=None in < 500 ms; got elapsed={elapsed:?}, codes={codes:?}, mir_some={}, diags={:?}",
            res.mir.is_some(),
            res.diagnostics,
        );
    };

    let assert_fast_jit_and_aot = |label: &str, src: &str, expected: i64| {
        let t = std::time::Instant::now();
        let res = mink_driver::check_packages(&[("main.mink", src)]);
        let elapsed = t.elapsed();
        assert!(
            !res.has_errors()
                && res.mir.is_some()
                && elapsed < std::time::Duration::from_millis(200),
            "{label}: expected clean check+MIR in < 200 ms; got elapsed={elapsed:?}, diags={:?}",
            res.diagnostics,
        );
        let jit = mink_test_support::compile_jit_from_packages(&[("main.mink", src)]);
        assert_eq!(jit.call_i64("Run"), expected, "{label}: bad JIT result");
        let aot_src =
            format!("{src}\nfn main() {{ if Run() != {expected} {{ panic(\"bad {label}\") }} }}\n");
        assert_elf_obj(&mink_test_support::compile_object_from_packages(&[(
            "main.mink",
            &aot_src,
        )]));
    };

    // 1a. `Rev18` #1 Counterexample A: direct by-value same-owner overflow `Step[Mid] -> Step[W^75[Leaf]]`
    let w75 = wrap_w(75, "Leaf");
    assert_e0257_fast(
        "rev18_1_by_val_step_mid_struct",
        &format!(
            r#"
                package main
                type I interface {{ type Out; fn Dummy(self) int }}
                type Leaf struct {{ V int }}
                impl I for Leaf {{ type Out = string; fn Dummy(self) int {{ return self.V }} }}
                type W[T I] struct {{ Inner T }}
                impl[T I] I for W[T] {{ type Out = T.Out; fn Dummy(self) int {{ return 0 }} }}
                type Step[T I] struct {{ Val T.Out }}
                type Mid struct {{ V int }}
                impl I for Mid {{
                    type Out = Step[{w75}]
                    fn Dummy(self) int {{ return self.V }}
                }}
                fn Run() int {{
                    var x Option[Step[Mid]] = None
                    return 0
                }}
            "#
        ),
    );

    // 1b. Enum counterpart: `StepE[Mid]` -> by-value `StepE[W^75[Leaf]]`
    assert_e0257_fast(
        "rev18_1_by_val_step_mid_enum",
        &format!(
            r#"
                package main
                type I interface {{ type Out; fn Dummy(self) int }}
                type Leaf struct {{ V int }}
                impl I for Leaf {{ type Out = string; fn Dummy(self) int {{ return self.V }} }}
                type W[T I] struct {{ Inner T }}
                impl[T I] I for W[T] {{ type Out = T.Out; fn Dummy(self) int {{ return 0 }} }}
                type StepE[T I] enum {{ A(T.Out); B }}
                type Mid struct {{ V int }}
                impl I for Mid {{
                    type Out = StepE[{w75}]
                    fn Dummy(self) int {{ return self.V }}
                }}
                fn Run() int {{
                    var x Option[StepE[Mid]] = None
                    return 0
                }}
            "#
        ),
    );

    // 1c. Exact `req_indir` guard on `trunc_memo`: `*Wrap` (indir=1, caches Wrap with req_indir=1)
    //     followed by by-value sibling `Wrap` (indir=0 < req_indir=1, MUST miss trunc_memo and catch E0257).
    assert_e0257_fast(
        "rev18_1_trunc_memo_req_indir_ptr_then_by_val",
        &format!(
            r#"
                package main
                type I interface {{ type Out; fn Dummy(self) int }}
                type Leaf struct {{ V int }}
                impl I for Leaf {{ type Out = string; fn Dummy(self) int {{ return self.V }} }}
                type W[T I] struct {{ Inner T }}
                impl[T I] I for W[T] {{ type Out = T.Out; fn Dummy(self) int {{ return 0 }} }}
                type Step[T I] struct {{
                    PtrWrap Option[*Wrap]
                    Val     T.Out
                }}
                type Wrap struct {{ F Step[{w75}] }}
                type Mid struct {{ V int }}
                impl I for Mid {{
                    type Out = Wrap
                    fn Dummy(self) int {{ return self.V }}
                }}
                fn Run() int {{
                    var x Option[Step[Mid]] = None
                    return 0
                }}
            "#
        ),
    );

    // 1d. `Rev18` #1 Counterexample B: infinite linear by-value assoc chain (`E0257`, no SIGABRT!)
    assert_e0257_fast(
        "rev18_1_infinite_by_val_linear",
        r#"
            package main
            type I interface { type Out; fn Dummy(self) int }
            type Leaf struct { V int }
            impl I for Leaf { type Out = int; fn Dummy(self) int { return self.V } }
            type W[T I] struct { Inner T }
            type Step[T I] struct { Val T.Out }
            impl[T I] I for W[T] {
                type Out = Step[W[W[T]]]
                fn Dummy(self) int { return 0 }
            }
            fn Run() int {
                var x Option[Step[W[Leaf]]] = None
                return 0
            }
        "#,
    );

    // 1e. Branching infinite binary by-value assoc tree (`E0257`, < 500 ms, no 2^64 blowup!)
    assert_e0257_fast(
        "rev18_1_infinite_by_val_binary_tree",
        r#"
            package main
            type I interface { type OutA; type OutB }
            type Leaf struct { V int }
            impl I for Leaf { type OutA = int; type OutB = int }
            type W[T I] struct { Inner T }
            type V[T I] struct { Inner T }
            type Step[T I] struct { A T.OutA; B T.OutB }
            impl[T I] I for W[T] {
                type OutA = Step[W[W[T]]]
                type OutB = Step[V[T]]
            }
            impl[T I] I for V[T] {
                type OutA = Step[W[T]]
                type OutB = Step[V[V[T]]]
            }
            fn Run() int {
                var x Option[Step[W[Leaf]]] = None
                return 0
            }
        "#,
    );

    // 1f. Valid pointer-wrapped polymorphic recursion positive control (zero false positive!)
    assert_fast_jit_and_aot(
        "rev18_1_valid_wrap_ptr_poly",
        r#"
            package main
            type WrapPtr[T] struct { P Option[*T] }
            type Poly[T] struct { Next WrapPtr[Poly[*T]]; Val T }
            fn Run() int {
                var x Option[*Poly[int]] = None
                match x {
                    Option.Some(p) => { return p.Val }
                    Option.None => { return 42 }
                }
            }
        "#,
        42,
    );

    // Helper to build a 30-level pointer DAG `D30 -> *D29 -> ... -> *D0 -> <leaf_ty>`.
    let build_outer_dag30 = |leaf_field_ty: &str| -> String {
        let mut s = format!("type D0 struct {{ A {leaf_field_ty}; B {leaf_field_ty} }}\n");
        for i in 1..=30 {
            s.push_str(&format!(
                "type D{i} struct {{ A *D{}; B *D{} }}\n",
                i - 1,
                i - 1
            ));
        }
        s
    };

    // 2a. `Rev18` #2 / `Chal17-D1`: `D30 -> *LoopPoly[int]` (< 200 ms, JIT + AOT ELF)
    assert_fast_jit_and_aot(
        "chal17_d1_d30_loop_poly",
        &format!(
            r#"
                package main
                type LoopPoly[T] struct {{
                    Same Option[*LoopPoly[T]]
                    Next Option[*LoopPoly[*T]]
                    Val  T
                }}
                {}
                fn Run() int {{
                    var x Option[*D30] = None
                    match x {{
                        Option.Some(_) => {{ return 0 }}
                        Option.None => {{ return 42 }}
                    }}
                }}
            "#,
            build_outer_dag30("*LoopPoly[int]")
        ),
        42,
    );

    // 2b. `Chal17-D1`: `D30 -> *SelfArg[int]` (< 200 ms, JIT + AOT ELF)
    assert_fast_jit_and_aot(
        "chal17_d1_d30_self_arg",
        &format!(
            r#"
                package main
                type SelfArg[T] struct {{
                    Next Option[*SelfArg[*SelfArg[T]]]
                    Val  T
                }}
                {}
                fn Run() int {{
                    var x Option[*D30] = None
                    match x {{
                        Option.Some(_) => {{ return 0 }}
                        Option.None => {{ return 43 }}
                    }}
                }}
            "#,
            build_outer_dag30("*SelfArg[int]")
        ),
        43,
    );

    // 2c. `Chal17-D1`: `D30 -> *PairA[int] <-> PairB[int]` (< 200 ms, JIT + AOT ELF)
    assert_fast_jit_and_aot(
        "chal17_d1_d30_pair_ab",
        &format!(
            r#"
                package main
                type PairA[T] struct {{
                    B    Option[*PairB[T]]
                    Next Option[*PairA[*T]]
                    Val  T
                }}
                type PairB[T] struct {{
                    A Option[*PairA[T]]
                }}
                {}
                fn Run() int {{
                    var x Option[*D30] = None
                    match x {{
                        Option.Some(_) => {{ return 0 }}
                        Option.None => {{ return 44 }}
                    }}
                }}
            "#,
            build_outer_dag30("*PairA[int]")
        ),
        44,
    );

    // 2d. `Chal17-D1`: `D30 -> PolyIface <-> PolyImpl[int]` (< 200 ms, JIT + AOT ELF)
    assert_fast_jit_and_aot(
        "chal17_d1_d30_poly_iface",
        &format!(
            r#"
                package main
                type PolyIface interface {{
                    fn Ping(self) Option[*PolyImpl[int]]
                }}
                type PolyImpl[T] struct {{
                    I    Option[PolyIface]
                    Next Option[*PolyImpl[*T]]
                    Val  T
                }}
                {}
                fn Run() int {{
                    var x Option[*D30] = None
                    match x {{
                        Option.Some(_) => {{ return 0 }}
                        Option.None => {{ return 45 }}
                    }}
                }}
            "#,
            build_outer_dag30("Option[PolyIface]")
        ),
        45,
    );

    // 3a. `Chal17-D2`: `Poly[T] -> *D30 -> *Poly[*int]` (< 200 ms, JIT + AOT ELF)
    assert_fast_jit_and_aot(
        "chal17_d2_poly_to_concrete_d30",
        &format!(
            r#"
                package main
                type Poly[T] struct {{ Root *D30; Val T }}
                {}
                fn Run() int {{
                    var x Option[*Poly[int]] = None
                    match x {{
                        Option.Some(p) => {{ return p.Val }}
                        Option.None => {{ return 46 }}
                    }}
                }}
            "#,
            build_outer_dag30("*Poly[*int]")
        ),
        46,
    );

    // 3b. `Chal17-D2`: `Poly[T] -> *D30[T] -> *Poly[*T]` (< 200 ms, JIT + AOT ELF)
    let mut gen_dag30 = String::from("type D0[T] struct { A *Poly[*T]; B *Poly[*T] }\n");
    for i in 1..=30 {
        gen_dag30.push_str(&format!(
            "type D{i}[T] struct {{ A *D{}[T]; B *D{}[T] }}\n",
            i - 1,
            i - 1
        ));
    }
    assert_fast_jit_and_aot(
        "chal17_d2_poly_to_generic_d30",
        &format!(
            r#"
                package main
                type Poly[T] struct {{ Root *D30[T]; Val T }}
                {gen_dag30}
                fn Run() int {{
                    var x Option[*Poly[int]] = None
                    match x {{
                        Option.Some(p) => {{ return p.Val }}
                        Option.None => {{ return 47 }}
                    }}
                }}
            "#
        ),
        47,
    );

    // 3c. `Chal17-D2` by-value DAG inside Poly: `Poly[T] -> D30 -> *Poly[*int]` (< 200 ms, JIT + AOT ELF)
    let mut by_val_dag30 =
        String::from("type D0 struct { A Option[*Poly[*int]]; B Option[*Poly[*int]] }\n");
    for i in 1..=12 {
        by_val_dag30.push_str(&format!(
            "type D{i} struct {{ A D{}; B D{} }}\n",
            i - 1,
            i - 1
        ));
    }
    assert_fast_jit_and_aot(
        "chal17_d2_poly_to_by_val_dag12",
        &format!(
            r#"
                package main
                type Poly[T] struct {{ Root *D12; Val T }}
                {by_val_dag30}
                fn Run() int {{
                    var x Option[*Poly[int]] = None
                    match x {{
                        Option.Some(p) => {{ return p.Val }}
                        Option.None => {{ return 48 }}
                    }}
                }}
            "#
        ),
        48,
    );

    // 4a. Non-poisoning negative control: `SelfArgBad[W^63, int]` followed by `Option[*SelfArgBad[W^64, ...]]`
    let w63 = wrap_w(63, "Leaf");
    let w64 = wrap_w(64, "Leaf");
    assert_e0257_fast(
        "chal17_d1_non_poisoning_self_arg_bad",
        &format!(
            r#"
                package main
                type I interface {{ type Out; fn Dummy(self) int }}
                type Leaf struct {{ V int }}
                impl I for Leaf {{ type Out = int; fn Dummy(self) int {{ return self.V }} }}
                type W[T I] struct {{ Inner T }}
                impl[T I] I for W[T] {{ type Out = T.Out; fn Dummy(self) int {{ return 0 }} }}
                type SelfArgBad[T I, U] struct {{
                    Next Option[*SelfArgBad[W[T], *SelfArgBad[T, U]]]
                    Tag  T.Out
                    Val  U
                }}
                fn Run() int {{
                    var a Option[*SelfArgBad[{w63}, int]] = None
                    var b Option[*SelfArgBad[{w64}, *SelfArgBad[{w63}, int]]] = None
                    return 0
                }}
            "#
        ),
    );

    // 4b. Non-poisoning negative control: `PolyImpl[W^63] <-> PolyIface` with `Boom() *PolyImpl[W^64]`
    assert_e0257_fast(
        "chal17_d1_non_poisoning_poly_iface_impl_first",
        &format!(
            r#"
                package main
                type I interface {{ type Out; fn Dummy(self) int }}
                type Leaf struct {{ V int }}
                impl I for Leaf {{ type Out = int; fn Dummy(self) int {{ return self.V }} }}
                type W[T I] struct {{ Inner T }}
                impl[T I] I for W[T] {{ type Out = T.Out; fn Dummy(self) int {{ return 0 }} }}
                type PolyIface interface {{
                    fn SelfRef(self) Option[*PolyImpl[{w63}]]
                    fn Boom(self) Option[*PolyImpl[{w64}]]
                }}
                type PolyImpl[T I] struct {{
                    Iface Option[PolyIface]
                    Next  Option[*PolyImpl[W[T]]]
                    Tag   T.Out
                }}
                fn Run() int {{
                    var a Option[*PolyImpl[{w63}]] = None
                    var b Option[PolyIface] = None
                    return 0
                }}
            "#
        ),
    );
}

/// Iteration 10 Cluster 2 (`mink-sema` `demand_ty_inner` + generic `item_ty_deps`) regression suite:
/// - Fix 2 (`Rev17-D1/D3`, `Rev18` #3A/#3B, `Chal18-D1/D2`):
///   sibling non-poisoning (`Top[Good, Bad]`, `TopE`, `MidB`, `Wrap[Seed]`, `Outer[Seed]`),
///   by-value same-owner demand (`Step[Box[Tag[Seed]]]`), 35-deep acyclic chains (`W1..W35 -> Holder[Bad]`),
///   and fast polymorphic DAGs / self-referencing `item_ty_deps` inside macros.
/// - Fix 3 (`Rev17-D2`, `Rev18` #4, `Chal18-D3`):
///   generic `item_ty_deps` propagation across generic functions, generic inherent methods,
///   generic structs, generic enums, and generic impls (direct projection, bound proofs, nested
///   bound proofs, and impl method calls).
#[test]
fn diag_and_exec_cluster2_iter10_demand_tarjan_and_generic_item_ty_deps() {
    let assert_pre_exp_error = |label: &str, src: &str, expected_code: &str| {
        let res = mink_driver::check_packages(&[("main.mink", src)]);
        let codes: Vec<&str> = res
            .diagnostics
            .iter()
            .filter_map(|d| d.code.as_deref())
            .collect();
        assert!(
            res.has_errors()
                && codes.contains(&expected_code)
                && res.typed.is_none()
                && res.mir.is_none(),
            "{label}: expected pre-expansion {expected_code} with typed=None & mir=None; got codes={codes:?}, typed_some={}, mir_some={}, diags={:?}",
            res.typed.is_some(),
            res.mir.is_some(),
            res.diagnostics,
        );
    };

    // ------------------------------------------------------------------------
    // Fix 2: Sibling non-poisoning (`Chal18-D1` wb_08b/c/d/e, `Rev17-D1`, `Rev18` #3A)
    // ------------------------------------------------------------------------

    // wb_08b: `Top[Good, Bad]` struct by-value sibling + `Generated` + `MakeGen!()`
    assert_pre_exp_error(
        "chal18_d1_wb_08b_top_struct_gen",
        r#"
            package main
            type I interface { type Out }
            type Good struct { V int }
            impl I for Good { type Out = int }
            type Bad struct {}
            impl I for Bad { type Out = Generated }
            type Holder[T I] struct { F T.Out }
            type MidA[A, B] struct {
                ToB Option[*MidA[B, A]]
                H   Option[Holder[A]]
            }
            type Top[G, B] struct {
                First  Option[*MidA[G, B]]
                Second MidA[B, G]
            }
            macro MakeGen() Ast { return ast_parse_decls("type Generated struct { A int; B int; C int }") }
            macro Eval() Ast {
                var t Option[Top[Good, Bad]] = None
                match t {
                    Option.None => { return ast_parse_expr("7") }
                    Option.Some(_) => { return ast_parse_expr("999") }
                }
            }
            MakeGen!()
            fn Run() int { return Eval!() }
        "#,
        "E0202",
    );

    // wb_08c: `Top[Good, Bad]` hidden `E0220` value cycle
    assert_pre_exp_error(
        "chal18_d1_wb_08c_top_struct_cycle",
        r#"
            package main
            type I interface { type Out }
            type Good struct { V int }
            impl I for Good { type Out = int }
            type CycleA struct { B CycleB }
            type CycleB struct { A CycleA }
            type Bad struct {}
            impl I for Bad { type Out = CycleA }
            type Holder[T I] struct { F T.Out }
            type MidA[A, B] struct {
                ToB Option[*MidA[B, A]]
                H   Option[Holder[A]]
            }
            type Top[G, B] struct {
                First  Option[*MidA[G, B]]
                Second MidA[B, G]
            }
            macro Eval() Ast {
                var t Option[Top[Good, Bad]] = None
                match t {
                    Option.None => { return ast_parse_expr("7") }
                    Option.Some(_) => { return ast_parse_expr("999") }
                }
            }
            fn Run() int { return Eval!() }
        "#,
        "E0220",
    );

    // wb_08d: Enum `TopE[Good, Bad]` + `Generated` + `MakeGen!()`
    assert_pre_exp_error(
        "chal18_d1_wb_08d_top_enum_gen",
        r#"
            package main
            type I interface { type Out }
            type Good struct { V int }
            impl I for Good { type Out = int }
            type Bad struct {}
            impl I for Bad { type Out = Generated }
            type Holder[T I] struct { F T.Out }
            type MidE[A, B] enum {
                ToB(*MidE[B, A])
                H(Holder[A])
            }
            type TopE[G, B] enum {
                First(*MidE[G, B])
                Second(MidE[B, G])
                Empty
            }
            macro MakeGen() Ast { return ast_parse_decls("type Generated struct { A int; B int; C int }") }
            macro Eval() Ast {
                var t TopE[Good, Bad] = TopE[Good, Bad].Empty
                match t {
                    TopE.Empty => { return ast_parse_expr("7") }
                    TopE.First(_) => { return ast_parse_expr("1") }
                    TopE.Second(_) => { return ast_parse_expr("2") }
                }
            }
            MakeGen!()
            fn Run() int { return Eval!() }
        "#,
        "E0202",
    );

    // wb_08e: Intermediate wrapper `MidB[G, B]` + `Generated` + `MakeGen!()`
    assert_pre_exp_error(
        "chal18_d1_wb_08e_midb_wrapper_gen",
        r#"
            package main
            type I interface { type Out }
            type Good struct { V int }
            impl I for Good { type Out = int }
            type Bad struct {}
            impl I for Bad { type Out = Generated }
            type Holder[T I] struct { F T.Out }
            type MidA[A, B] struct {
                ToB Option[*MidB[A, B]]
                H   Option[Holder[A]]
            }
            type MidB[A, B] struct { Inner MidA[B, A] }
            type Top[G, B] struct {
                First  Option[*MidA[G, B]]
                Second MidB[G, B]
            }
            macro MakeGen() Ast { return ast_parse_decls("type Generated struct { A int; B int; C int }") }
            macro Eval() Ast {
                var t Option[Top[Good, Bad]] = None
                return ast_parse_expr("7")
            }
            MakeGen!()
            fn Run() int { return Eval!() }
        "#,
        "E0202",
    );

    // `Rev17-D1`: `Wrap[Seed] { First: Outer[Good, S]; Second: Mid[S] }` + `Generated` + `MakeGen!()`
    assert_pre_exp_error(
        "rev17_d1_wrap_seed_sibling",
        r#"
            package main
            type I1 interface { type Out }
            type I2 interface { type Val }
            type Seed struct {}
            type Good struct {}
            type Bad struct {}
            impl I1 for Seed { type Out = Bad }
            impl I2 for Good { type Val = int }
            impl I2 for Bad { type Val = Generated }
            type Holder[U I2] struct { F U.Val }
            type Mid[S I1] struct { M Outer[S.Out, S] }
            type Outer[X, S I1] struct { Next *Mid[S]; H Holder[X] }
            type Wrap[S I1] struct { First Outer[Good, S]; Second Mid[S] }
            macro MakeGen() Ast { return ast_parse_decls("type Generated struct { A int; B int; C int }") }
            macro Eval() Ast {
                var w Option[Wrap[Seed]] = None
                return ast_parse_expr("7")
            }
            MakeGen!()
            fn Run() int { return Eval!() }
        "#,
        "E0202",
    );

    // `Rev18` #3A: `Outer[Seed] { F1: Wrap[int, T.Out]; F2: Wrap[T.Out, T.Out] }` + `Generated` + `MakeGen!()`
    assert_pre_exp_error(
        "rev18_3a_outer_seed_wrap_sibling",
        r#"
            package main
            type I1 interface { type Out }
            type I2 interface { type Val }
            type Seed struct {}
            type Bad struct {}
            impl I1 for Seed { type Out = Bad }
            impl I2 for Bad { type Val = Generated }
            type Inner[U I2] struct { G U.Val }
            type Wrap[A, B] struct {
                Next Option[*Wrap[B, B]]
                H    Option[*Inner[A]]
            }
            type Outer[T I1] struct {
                F1 Wrap[int, T.Out]
                F2 Wrap[T.Out, T.Out]
            }
            macro MakeGen() Ast { return ast_parse_decls("type Generated struct { A int; B int; C int }") }
            macro Eval() Ast {
                var o Option[Outer[Seed]] = None
                return ast_parse_expr("7")
            }
            MakeGen!()
            fn Run() int { return Eval!() }
        "#,
        "E0202",
    );

    // ------------------------------------------------------------------------
    // Fix 2: By-value same-owner demand (`Rev18` #3B)
    // ------------------------------------------------------------------------
    assert_pre_exp_error(
        "rev18_3b_by_val_step_box_tag_seed",
        r#"
            package main
            type I1 interface { type Out }
            type I2 interface { type Val }
            type Seed struct {}
            type Bad struct {}
            type Box[X I1] struct {}
            type Tag[Y I1] struct {}
            type Inner[U I2] struct { G U.Val }
            type Step[T I1] struct { F T.Out }
            impl I1 for Seed { type Out = Bad }
            impl[Y I1] I1 for Tag[Y] { type Out = Inner[Y.Out] }
            impl[X I1] I1 for Box[X] { type Out = Step[X] }
            impl I2 for Bad { type Val = Generated }
            macro MakeGen() Ast { return ast_parse_decls("type Generated struct { A int; B int; C int }") }
            macro Eval() Ast {
                var x Option[Step[Box[Tag[Seed]]]] = None
                return ast_parse_expr("7")
            }
            MakeGen!()
            fn Run() int { return Eval!() }
        "#,
        "E0202",
    );

    // ------------------------------------------------------------------------
    // Fix 2: Deep acyclic generic wrapper chain > 32 (`Rev17-D3` / `Chal18-D2`)
    // ------------------------------------------------------------------------
    let mut chain35 = String::new();
    for i in 1..35 {
        chain35.push_str(&format!("type W{i}[T I] struct {{ F W{}[T] }}\n", i + 1));
    }
    chain35.push_str("type W35[T I] struct { F Option[Holder[T]] }\n");

    assert_pre_exp_error(
        "chal18_d2_chain35_gen",
        &format!(
            r#"
                package main
                type I interface {{ type Out }}
                type Bad struct {{}}
                impl I for Bad {{ type Out = Generated }}
                type Holder[T I] struct {{ F T.Out }}
                {chain35}
                macro MakeGen() Ast {{ return ast_parse_decls("type Generated struct {{ A int; B int; C int }}") }}
                macro Eval() Ast {{
                    var w Option[W1[Bad]] = None
                    return ast_parse_expr("7")
                }}
                MakeGen!()
                fn Run() int {{ return Eval!() }}
            "#
        ),
        "E0202",
    );

    assert_pre_exp_error(
        "chal18_d2_chain35_cycle",
        &format!(
            r#"
                package main
                type I interface {{ type Out }}
                type CycleA struct {{ B CycleB }}
                type CycleB struct {{ A CycleA }}
                type Bad struct {{}}
                impl I for Bad {{ type Out = CycleA }}
                type Holder[T I] struct {{ F T.Out }}
                {chain35}
                macro Eval() Ast {{
                    var w Option[W1[Bad]] = None
                    return ast_parse_expr("7")
                }}
                fn Run() int {{ return Eval!() }}
            "#
        ),
        "E0220",
    );

    // Positive control for 35-deep acyclic chain + polymorphic DAG + self-ref `item_ty_deps` in macro
    let valid_chain35_src = format!(
        r#"
            package main
            type I interface {{ type Out }}
            type Good struct {{}}
            impl I for Good {{ type Out = int }}
            type Holder[T I] struct {{ F T.Out }}
            {chain35}
            macro Eval() Ast {{
                var w Option[W1[Good]] = None
                return ast_parse_expr("7")
            }}
            fn Run() int {{ return Eval!() }}
        "#
    );
    let jit_chain35 =
        mink_test_support::compile_jit_from_packages(&[("main.mink", &valid_chain35_src)]);
    assert_eq!(jit_chain35.call_i64("Run"), 7);

    // Speed check: `Poly[T] -> *D30[T] -> *Poly[*T]` + self-ref `PolySelf` impl `item_ty_deps` in macro
    let mut gen_dag30 = String::from("type D0[T] struct { A *Poly[*T]; B *Poly[*T] }\n");
    for i in 1..=30 {
        gen_dag30.push_str(&format!(
            "type D{i}[T] struct {{ A *D{}[T]; B *D{}[T] }}\n",
            i - 1,
            i - 1
        ));
    }
    let poly_macro_src = format!(
        r#"
            package main
            type Ignore interface {{ type Unit }}
            impl[X] Ignore for X {{ type Unit = int }}
            type I3 interface {{ type Res }}
            type Holder3[U I3] struct {{ F U.Res }}
            type PolySelf[T] struct {{ V T }}
            impl[T] I3 for PolySelf[T] {{
                type Res = (Holder3[PolySelf[*T]].Unit, Holder3[PolySelf[[]T]].Unit)
            }}
            type Poly[T] struct {{ Root *D30[T]; Val T }}
            {gen_dag30}
            macro Eval() Ast {{
                var p Option[*Poly[int]] = None
                var q Option[Holder3[PolySelf[int]]] = None
                return ast_parse_expr("42")
            }}
            fn Run() int {{ return Eval!() }}
        "#
    );
    let t_poly_macro = std::time::Instant::now();
    let res_poly_macro = mink_driver::check_packages(&[("main.mink", &poly_macro_src)]);
    let poly_macro_elapsed = t_poly_macro.elapsed();
    assert!(
        !res_poly_macro.has_errors()
            && res_poly_macro.mir.is_some()
            && poly_macro_elapsed < std::time::Duration::from_millis(500),
        "poly_macro_src failed or slow ({poly_macro_elapsed:?}): {:?}",
        res_poly_macro.diagnostics
    );
    let jit_poly_macro =
        mink_test_support::compile_jit_from_packages(&[("main.mink", &poly_macro_src)]);
    assert_eq!(jit_poly_macro.call_i64("Run"), 42);

    // ------------------------------------------------------------------------
    // Fix 3: Generic `item_ty_deps` propagation (`Rev17-D2`, `Rev18` #4, `Chal18-D3`)
    // ------------------------------------------------------------------------
    let shared_prelude = r#"
        package main
        type I1 interface { type Out }
        type I2 interface { type Val }
        type Seed struct {}
        type Bad struct {}
        impl I1 for Seed { type Out = Bad }
        impl I2 for Bad { type Val = Generated }
        type Inner[U I2] struct { G U.Val }
        type Ignore interface { type Unit }
        impl[X] Ignore for X { type Unit = int }
        macro MakeGen() Ast { return ast_parse_decls("type Generated struct { A int; B int; C int }") }
    "#;

    // 3a. Generic free function: `fn helper[T I1]() Inner[T.Out].Unit`
    assert_pre_exp_error(
        "fix3_generic_func_item_ty_deps",
        &format!(
            r#"
                {shared_prelude}
                fn helper[T I1]() Inner[T.Out].Unit {{ return 42 }}
                macro Eval() Ast {{ return ast_parse_expr(int_to_string(helper[Seed]())) }}
                MakeGen!()
                fn Run() int {{ return Eval!() }}
            "#
        ),
        "E0202",
    );

    // 3b. Generic inherent method: `impl[T I1] Box[T] { fn M(self) Inner[T.Out].Unit }`
    assert_pre_exp_error(
        "fix3_generic_inherent_method_item_ty_deps",
        &format!(
            r#"
                {shared_prelude}
                type Box[T I1] struct {{ V int }}
                impl[T I1] Box[T] {{
                    fn M(self) Inner[T.Out].Unit {{ return self.V }}
                }}
                macro Eval() Ast {{
                    b := Box[Seed]{{ V: 42 }}
                    return ast_parse_expr(int_to_string(b.M()))
                }}
                MakeGen!()
                fn Run() int {{ return Eval!() }}
            "#
        ),
        "E0202",
    );

    // 3c. Generic struct field: `type Outer[T I1] struct { F Inner[T.Out].Unit }`
    assert_pre_exp_error(
        "fix3_generic_struct_item_ty_deps",
        &format!(
            r#"
                {shared_prelude}
                type Outer[T I1] struct {{ F Inner[T.Out].Unit }}
                macro Eval() Ast {{
                    var o Option[Outer[Seed]] = None
                    return ast_parse_expr("7")
                }}
                MakeGen!()
                fn Run() int {{ return Eval!() }}
            "#
        ),
        "E0202",
    );

    // 3d. Generic enum variant: `type OuterE[T I1] enum { A(Inner[T.Out].Unit); B }`
    assert_pre_exp_error(
        "fix3_generic_enum_item_ty_deps",
        &format!(
            r#"
                {shared_prelude}
                type OuterE[T I1] enum {{ A(Inner[T.Out].Unit); B }}
                macro Eval() Ast {{
                    e := OuterE[Seed].B
                    match e {{
                        OuterE.A(_) => {{ return ast_parse_expr("1") }}
                        OuterE.B => {{ return ast_parse_expr("7") }}
                    }}
                }}
                MakeGen!()
                fn Run() int {{ return Eval!() }}
            "#
        ),
        "E0202",
    );

    // 3e. Generic impl assoc direct projection: `var x Box[Seed].Res = 7`
    assert_pre_exp_error(
        "fix3_generic_impl_assoc_direct",
        &format!(
            r#"
                {shared_prelude}
                type I3 interface {{ type Res }}
                type Box[T I1] struct {{ V int }}
                impl[T I1] I3 for Box[T] {{ type Res = Inner[T.Out].Unit }}
                macro Eval() Ast {{
                    var x Box[Seed].Res = 7
                    return ast_parse_expr(int_to_string(x))
                }}
                MakeGen!()
                fn Run() int {{ return Eval!() }}
            "#
        ),
        "E0202",
    );

    // 3f. Generic impl assoc via bound proof `Holder3[Box[Seed]]` AND nested bound proof `Holder4[Pair[Box[Seed]]]`
    assert_pre_exp_error(
        "fix3_generic_impl_assoc_via_bound_proof",
        &format!(
            r#"
                {shared_prelude}
                type I3 interface {{ type Res }}
                type I4 interface {{ type Next }}
                type Box[T I1] struct {{ V int }}
                type Pair[X] struct {{ V int }}
                impl[T I1] I3 for Box[T] {{ type Res = Inner[T.Out].Unit }}
                impl[X I3] I4 for Pair[X] {{ type Next = X.Res }}
                type Holder4[V I4] struct {{ F V.Next }}
                macro Eval() Ast {{
                    var h Option[Holder4[Pair[Box[Seed]]]] = None
                    return ast_parse_expr("7")
                }}
                MakeGen!()
                fn Run() int {{ return Eval!() }}
            "#
        ),
        "E0202",
    );

    // 3g. Generic impl method call on `Box[Seed]` where `impl[T I1] I3 for Box[T]` hides `Inner[T.Out].Unit`
    assert_pre_exp_error(
        "fix3_generic_impl_method_call",
        &format!(
            r#"
                {shared_prelude}
                type I3 interface {{
                    type Res
                    fn Do(self) int
                }}
                type Box[T I1] struct {{ V int }}
                impl[T I1] I3 for Box[T] {{
                    type Res = Inner[T.Out].Unit
                    fn Do(self) int {{ return self.V }}
                }}
                macro Eval() Ast {{
                    b := Box[Seed]{{ V: 7 }}
                    return ast_parse_expr(int_to_string(b.Do()))
                }}
                MakeGen!()
                fn Run() int {{ return Eval!() }}
            "#
        ),
        "E0202",
    );

    // 3h. Positive control for Fix 3 (generic fn + inherent method + generic impl assoc + nested bound proof -> JIT + AOT ELF)
    let fix3_valid_src = r#"
        package main
        type I1 interface { type Out }
        type I2 interface { type Val }
        type I3 interface { type Res; fn Do(self) int }
        type I4 interface { type Next }
        type Seed struct {}
        type Good struct {}
        impl I1 for Seed { type Out = Good }
        impl I2 for Good { type Val = int }
        type Inner[U I2] struct { G U.Val }
        type Ignore interface { type Unit }
        impl[X] Ignore for X { type Unit = int }
        type Box[T I1] struct { V int }
        type Pair[X] struct { V int }
        impl[T I1] Box[T] {
            fn M(self) Inner[T.Out].Unit { return self.V }
        }
        impl[T I1] I3 for Box[T] {
            type Res = Inner[T.Out].Unit
            fn Do(self) int { return self.V + 1 }
        }
        impl[X I3] I4 for Pair[X] { type Next = X.Res }
        type Holder4[V I4] struct { F V.Next }
        fn helper[T I1]() Inner[T.Out].Unit { return 10 }
        macro Eval() Ast {
            var h Option[Holder4[Pair[Box[Seed]]]] = None
            var x Box[Seed].Res = 5
            b := Box[Seed]{ V: 13 }
            total := helper[Seed]() + b.M() + b.Do() + x
            return ast_parse_expr(int_to_string(total))
        }
        fn Run() int { return Eval!() }
    "#;
    let jit_fix3 = mink_test_support::compile_jit_from_packages(&[("main.mink", fix3_valid_src)]);
    assert_eq!(jit_fix3.call_i64("Run"), 42);
    let aot_fix3 =
        format!("{fix3_valid_src}\nfn main() {{ if Run() != 42 {{ panic(\"bad fix3\") }} }}\n");
    assert_elf_obj(&mink_test_support::compile_object_from_packages(&[(
        "main.mink",
        &aot_fix3,
    )]));
}

/// Iteration 11 Cluster 1 (`mink-mir` decoupled 2-phase `NominalValidator`) regression suite:
/// - `Chal19-D1a..e`: all 5 by-value indirect/SCC/infinite/interface shapes (`E0257`, `mir=None`, no SIGABRT)
/// - `Rev19-1A/1B/1C`, `Rev20-1A/1B`, pointer depth-aliasing, and non-owner `Tuple` cycle (`E0257`, `mir=None`)
/// - `Chal19-D2`: closed-SCC `N=30`, open-SCC `N=30`, and sibling-truncation open-SCC `N=30` (`< 200 ms`, JIT `42`, ELF)
/// - `Chal19-D3`: `W^46` and `W^65` (`< 200 ms`, JIT `42`, ELF)
/// - `Chal19-D4`: `Bad()` (`Step[C65]`) + `Good()` (`Step[C2]`) in BOTH orders (exact 1 `E0257` on `Bad()` span only)
/// - Zero-assoc infinite (`A[T] { X W[A[*T]] }`) + direct assoc cycle (`Step[Loop] -> Step[Loop]`) (`E0257`, no SIGABRT)
/// - Phase 1 -> Phase 2 coupling (`Step[Start] -> Step[Next] -> Tail -> *Evil[W^75]` & `Top { F1 *X[Leaf]; F2 Step[Start] }`)
/// - Mixed pointer+by-value clean SCC `D30` + Fibonacci clean SCC `D30` (`< 200 ms`, JIT + ELF)
#[test]
fn diag_and_exec_cluster1_iter11_decoupled_nominal_validator() {
    let wrap_w = |n: usize, inner: &str| -> String {
        let mut s = inner.to_string();
        for _ in 0..n {
            s = format!("W[{s}]");
        }
        s
    };

    let assert_e0257_fast = |label: &str, src: &str| {
        let t0 = std::time::Instant::now();
        let res = mink_driver::check_packages(&[("main.mink", src)]);
        let elapsed = t0.elapsed();
        let codes: Vec<&str> = res
            .diagnostics
            .iter()
            .filter_map(|d| d.code.as_deref())
            .collect();
        assert!(
            res.has_errors()
                && codes.contains(&"E0257")
                && res.mir.is_none()
                && elapsed < std::time::Duration::from_millis(500),
            "{label}: expected fast E0257 with mir=None (elapsed={elapsed:?}); codes={codes:?}, mir_some={}, diags={:?}",
            res.mir.is_some(),
            res.diagnostics,
        );
    };

    let assert_fast_jit_and_aot = |label: &str, src: &str, expected: i64, limit_ms: u64| {
        let t0 = std::time::Instant::now();
        let res = mink_driver::check_packages(&[("main.mink", src)]);
        let elapsed = t0.elapsed();
        assert!(
            !res.has_errors()
                && res.mir.is_some()
                && elapsed < std::time::Duration::from_millis(limit_ms),
            "{label}: expected fast clean compile < {limit_ms}ms (elapsed={elapsed:?}); diags={:?}",
            res.diagnostics,
        );
        let jit = mink_test_support::compile_jit_from_packages(&[("main.mink", src)]);
        assert_eq!(jit.call_i64("Run"), expected, "{label}: JIT mismatch");
        let aot_src =
            format!("{src}\nfn main() {{ if Run() != {expected} {{ panic(\"{label}\") }} }}\n");
        assert_elf_obj(&mink_test_support::compile_object_from_packages(&[(
            "main.mink",
            &aot_src,
        )]));
    };

    let w75 = wrap_w(75, "Leaf");
    let assoc_prelude = r#"
        package main
        type I interface { type Out; fn Dummy(self) int }
        type Leaf struct { V int }
        impl I for Leaf { type Out = int; fn Dummy(self) int { return self.V } }
        type W[T I] struct { Inner T }
        impl[T I] I for W[T] { type Out = T.Out; fn Dummy(self) int { return 0 } }
    "#;

    // 1. Chal19-D1a..e (all 5 shapes)
    assert_e0257_fast(
        "chal19_d1a_wrap_mid",
        &format!(
            r#"
                {assoc_prelude}
                type Wrap[T] struct {{ F T }}
                type Mid struct {{ Back *Step[Start]; Boom Step[{w75}] }}
                type Start struct {{}}
                impl I for Start {{ type Out = Wrap[Mid]; fn Dummy(self) int {{ return 0 }} }}
                type Step[T I] struct {{ Val T.Out }}
                fn Run() int {{
                    var x Option[Step[Start]] = None
                    return 0
                }}
            "#
        ),
    );

    assert_e0257_fast(
        "chal19_d1b_outer_ptr_and_val_mid",
        &format!(
            r#"
                {assoc_prelude}
                type Step[T I] struct {{ Val T.Out }}
                type Mid struct {{ Back *Outer; Boom Step[{w75}] }}
                type Outer struct {{ P1 *Mid; P2 Mid }}
                fn Run() int {{
                    var x Option[Outer] = None
                    return 0
                }}
            "#
        ),
    );

    assert_e0257_fast(
        "chal19_d1c_trunc_memo_scc_holder_wrap",
        &format!(
            r#"
                {assoc_prelude}
                type Step[T I] struct {{ Val T.Out }}
                type Wrap struct {{ Back *Outer; Boom Step[{w75}] }}
                type Holder struct {{ Val Wrap }}
                type Outer struct {{ P1 *Holder; P2 *Wrap }}
                fn Run() int {{
                    var x Option[Outer] = None
                    return 0
                }}
            "#
        ),
    );

    assert_e0257_fast(
        "chal19_d1d_infinite_wrap_mid",
        r#"
            package main
            type I interface { type Out }
            type Leaf struct { V int }
            impl I for Leaf { type Out = int }
            type W[T I] struct { Inner T }
            type Wrap[T] struct { F T }
            type Mid[T I] struct { Next Step[W[W[T]]] }
            type Step[T I] struct { Val T.Out }
            impl[T I] I for W[T] { type Out = Wrap[Mid[T]] }
            fn Run() int {
                var x Option[Step[W[Leaf]]] = None
                return 0
            }
        "#,
    );

    assert_e0257_fast(
        "chal19_d1e_interface_and_mid",
        &format!(
            r#"
                {assoc_prelude}
                type Step[T I] struct {{ Val T.Out }}
                type MyIface interface {{ fn Get(self) *Mid }}
                type Mid struct {{ If Option[MyIface]; Boom Step[{w75}] }}
                type Outer struct {{ I Option[MyIface]; P2 Mid }}
                fn Run() int {{
                    var x Option[Outer] = None
                    return 0
                }}
            "#
        ),
    );

    // 2. Rev19-1A / Rev20-1B owner-pop cross-edge (by-val & pure-pointer) + depth-aliasing + Tuple cycle
    assert_e0257_fast(
        "rev19_1a_by_val_sibling_owner_pop",
        &format!(
            r#"
                {assoc_prelude}
                type X[T I] struct {{ Next Option[*V]; Tag T.Out }}
                type V struct {{ Back Option[*U]; Boom *X[{w75}] }}
                type U struct {{ F1 Option[*X[Leaf]]; F2 V }}
                fn Run() int {{
                    var u Option[U] = None
                    return 0
                }}
            "#
        ),
    );

    assert_e0257_fast(
        "rev20_1b_pure_ptr_owner_pop_cross_edge",
        &format!(
            r#"
                {assoc_prelude}
                type X[T I] struct {{ Next Option[*V]; Tag T.Out }}
                type V struct {{ Back Option[*U]; Boom *X[{w75}] }}
                type U struct {{ F1 Option[*X[Leaf]]; F2 *V }}
                fn Run() int {{
                    var u Option[U] = None
                    return 0
                }}
            "#
        ),
    );

    assert_e0257_fast(
        "iter11_depth_aliasing_sibling_owner",
        &format!(
            r#"
                {assoc_prelude}
                type Step[T I] struct {{ Next Option[*Node]; Tag T.Out }}
                type Mid[T] struct {{ N *Node; V T }}
                type Node struct {{ BackA *A; Boom *Step[{w75}] }}
                type A struct {{ F1 *Step[Leaf]; F2 *Mid[int] }}
                fn Run() int {{
                    var a Option[A] = None
                    return 0
                }}
            "#
        ),
    );

    assert_e0257_fast(
        "iter11_non_owner_tuple_cycle",
        &format!(
            r#"
                {assoc_prelude}
                type Step[T I] struct {{ Tag T.Out }}
                type WrapNode struct {{ Back (Option[*WrapNode], Step[{w75}], Option[*U]) }}
                type U struct {{ F1 *(Option[*WrapNode], Step[{w75}], Option[*U]); F2 WrapNode }}
                fn Run() int {{
                    var u Option[U] = None
                    return 0
                }}
            "#
        ),
    );

    // 3. Chal19-D2: closed-SCC N=30, open-SCC N=30, and sibling-truncation open-SCC N=30
    let build_chal19_d2 = |open_scc: bool| -> String {
        let mut defs = String::new();
        if open_scc {
            defs.push_str("type D0[T] struct { BackRoot *Poly[int]; Grow *D0[*T]; V T }\n");
        } else {
            defs.push_str("type D0[T] struct { Back *Poly[*int]; Grow *D0[*T]; V T }\n");
        }
        for k in 1..=30 {
            let prev = if k == 1 {
                "D0[int]".to_string()
            } else {
                format!("D{}", k - 1)
            };
            defs.push_str(&format!(
                "type L{k} struct {{ Next *{prev} }}\ntype D{k} struct {{ L *L{k}; R *{prev} }}\n"
            ));
        }
        format!(
            r#"
                package main
                type Poly[T] struct {{ Root *D30; Val T }}
                {defs}
                fn Run() int {{
                    var x Option[*Poly[int]] = None
                    match x {{
                        Option.Some(p) => {{ return p.Val }}
                        Option.None => {{ return 42 }}
                    }}
                }}
            "#
        )
    };
    assert_fast_jit_and_aot("chal19_d2_closed_scc_n30", &build_chal19_d2(false), 42, 200);
    assert_fast_jit_and_aot("chal19_d2_open_scc_n30", &build_chal19_d2(true), 42, 200);

    let mut sib_defs = String::from("type D0 struct { BackRoot *Poly[int] }\n");
    for k in 1..=30 {
        let prev = format!("D{}", k - 1);
        sib_defs.push_str(&format!(
            "type L{k}[T] struct {{ Rec *L{k}[*T]; Next *{prev}; V T }}\ntype D{k} struct {{ L *L{k}[int]; R *{prev} }}\n"
        ));
    }
    let sib_open_scc_src = format!(
        r#"
            package main
            type Poly[T] struct {{ Root *D30; Val T }}
            {sib_defs}
            fn Run() int {{
                var x Option[*Poly[int]] = None
                match x {{
                    Option.Some(p) => {{ return p.Val }}
                    Option.None => {{ return 42 }}
                }}
            }}
        "#
    );
    assert_fast_jit_and_aot(
        "iter11_sibling_trunc_open_scc_n30",
        &sib_open_scc_src,
        42,
        200,
    );

    // 4. Chal19-D3: W^46 and W^65 zero-assoc nested wrappers inside Poly
    for depth in [46usize, 65usize] {
        let nested = wrap_w(depth, "*Poly[*T]");
        let d3_src = format!(
            r#"
                package main
                type W[T] struct {{ Inner T; Grow *W[*T] }}
                type Poly[T] struct {{ Root {nested}; Val T }}
                fn Run() int {{
                    var x Option[*Poly[int]] = None
                    match x {{
                        Option.Some(p) => {{ return p.Val }}
                        Option.None => {{ return 42 }}
                    }}
                }}
            "#
        );
        assert_fast_jit_and_aot(&format!("chal19_d3_w{depth}"), &d3_src, 42, 200);
    }

    // 5. Chal19-D4: Bad() (`Step[C65]`) + Good() (`Step[C2]`) in BOTH orders -> single E0257 on Bad() span only
    let mut chain65 = String::from(
        "package main\ntype I interface { type Out }\ntype Step[T I] struct { F T.Out }\ntype C0 struct {}\nimpl I for C0 { type Out = int }\n",
    );
    for k in 1..=65 {
        chain65.push_str(&format!(
            "type C{k} struct {{}}\nimpl I for C{k} {{ type Out = Step[C{}] }}\n",
            k - 1
        ));
    }
    let bad_fn = "fn Bad() int {\n    var b Option[Step[C65]] = None\n    return 0\n}\n";
    let good_fn = "fn Good() int {\n    var g Option[Step[C2]] = None\n    return 0\n}\n";
    for (label, fns) in [
        ("chal19_d4_bad_then_good", format!("{bad_fn}{good_fn}")),
        ("chal19_d4_good_then_bad", format!("{good_fn}{bad_fn}")),
    ] {
        let src = format!("{chain65}{fns}fn Run() int {{ return Bad() + Good() }}\n");
        let bad_start = src.find("fn Bad()").unwrap();
        let bad_end = bad_start + bad_fn.len();
        let good_start = src.find("fn Good()").unwrap();
        let good_end = good_start + good_fn.len();
        let res = mink_driver::check_packages(&[("main.mink", &src)]);
        let e0257: Vec<_> = res
            .diagnostics
            .iter()
            .filter(|d| d.code.as_deref() == Some("E0257"))
            .collect();
        assert_eq!(
            e0257.len(),
            1,
            "{label}: expected exact 1 E0257 diagnostic, got {:?}",
            res.diagnostics
        );
        let span_start = e0257[0].labels[0].span.start as usize;
        assert!(
            span_start >= bad_start
                && span_start < bad_end
                && !(span_start >= good_start && span_start < good_end),
            "{label}: E0257 span {span_start} must lie inside Bad [{bad_start}..{bad_end}), not Good [{good_start}..{good_end}); diags={:?}",
            res.diagnostics
        );
    }

    // 6. Zero-assoc infinite polymorphic by-value recursion + direct assoc cycle (E0257, no SIGABRT)
    assert_e0257_fast(
        "iter11_zero_assoc_infinite_by_val",
        r#"
            package main
            type W[T] struct { F T }
            type A[T] struct { X W[A[*T]] }
            fn Run() int {
                var a Option[A[int]] = None
                return 0
            }
        "#,
    );

    assert_e0257_fast(
        "iter11_direct_assoc_cycle_step_loop",
        r#"
            package main
            type I interface { type Out }
            type Step[T I] struct { F T.Out }
            type Loop struct {}
            impl I for Loop { type Out = Step[Loop] }
            fn Run() int {
                var a Option[Step[Loop]] = None
                return 0
            }
        "#,
    );

    // 7. Phase 1 -> Phase 2 coupling escapes
    assert_e0257_fast(
        "iter11_p1_to_p2_step_next_tail_evil",
        &format!(
            r#"
                {assoc_prelude}
                type Evil[T I] struct {{ Tag T.Out }}
                type Tail struct {{ P *Evil[{w75}] }}
                type Start struct {{}}
                type Next struct {{}}
                type Step[T I] struct {{ F T.Out }}
                impl I for Start {{ type Out = Step[Next]; fn Dummy(self) int {{ return 0 }} }}
                impl I for Next {{ type Out = Tail; fn Dummy(self) int {{ return 0 }} }}
                fn Run() int {{
                    var s Option[Step[Start]] = None
                    return 0
                }}
            "#
        ),
    );

    assert_e0257_fast(
        "iter11_p1_to_p2_top_outer_owner_evict",
        &format!(
            r#"
                {assoc_prelude}
                type X[T I] struct {{ Back *Step[Start]; Tag T.Out }}
                type Tail struct {{ P *X[{w75}] }}
                type Start struct {{}}
                type Next struct {{}}
                type Step[T I] struct {{ F T.Out }}
                impl I for Start {{ type Out = Step[Next]; fn Dummy(self) int {{ return 0 }} }}
                impl I for Next {{ type Out = Tail; fn Dummy(self) int {{ return 0 }} }}
                type Top struct {{ F1 *X[Leaf]; F2 Step[Start] }}
                fn Run() int {{
                    var t Option[Top] = None
                    return 0
                }}
            "#
        ),
    );

    // 8. Mixed pointer+by-value clean SCC D30 + Fibonacci clean SCC D30 (< 200 ms, JIT + ELF)
    let mut fib_defs =
        String::from("type D0 struct { Back *D30 }\ntype D1 struct { A *D0; B *D30 }\n");
    for k in 2..=30 {
        fib_defs.push_str(&format!(
            "type D{k} struct {{ A *D{}; B *D{} }}\n",
            k - 1,
            k - 2
        ));
    }
    let fib_src = format!(
        r#"
            package main
            {fib_defs}
            fn Run() int {{
                var d Option[*D30] = None
                return 42
            }}
        "#
    );
    assert_fast_jit_and_aot("iter11_fib_clean_scc_d30", &fib_src, 42, 200);

    assert_e0257_fast(
        "rev19_1b_step_mid_u_v_scc",
        &format!(
            r#"
                {assoc_prelude}
                type Step[T I] struct {{ Val T.Out }}
                type V struct {{ Back Option[*U]; Boom Step[{w75}] }}
                type U struct {{ F1 Option[*V]; F2 V }}
                type Mid struct {{}}
                impl I for Mid {{ type Out = U; fn Dummy(self) int {{ return 0 }} }}
                fn Run() int {{
                    var s Option[Step[Mid]] = None
                    return 0
                }}
            "#
        ),
    );

    let mut mixed_defs = String::from("type M0 struct { Back *M10 }\n");
    for k in 1..=10 {
        mixed_defs.push_str(&format!(
            "type M{k} struct {{ P *M{}; V M{} }}\n",
            k - 1,
            k - 1
        ));
    }
    let mixed_src = format!(
        r#"
            package main
            {mixed_defs}
            fn Run() int {{
                var m Option[*M10] = None
                return 42
            }}
        "#
    );
    assert_fast_jit_and_aot("iter11_mixed_ptr_and_by_val_clean_scc", &mixed_src, 42, 200);
}

/// Iteration 11 Cluster 2 (`mink-sema` decoupled 2-phase `demand_ty_in_scope`) regression suite:
/// - `Rev19-D2` 2A & 2B + `Rev20` #2 (by-val & pure-ptr siblings, `Generated` -> `E0202`, `CycleA` -> `E0220`, `typed=None`)
/// - `Chal20-D1` (`wb_01b_{gen,nosuch,cycle}` + positive control `wb_01b_ctrl_valid`)
/// - Macro-side `Chal19-D2` (`N=30` cyclic generic `L_k`, `< 500 ms`, JIT `42`, ELF) & `Chal19-D3` (`W^65`, `< 500 ms`, JIT `42`, ELF)
/// - Zero-assoc polymorphic value cycle in macro (`Bad[T] { Next Bad[*T] }` -> `E0220`, `Bad[T] { Next Wrap[Bad[*T]] }` -> `E0257`, no SO)
/// - Phase 1 -> Phase 2 indirect/arg/extra-deps escape on `Step[Box[Tag[Seed]]]`
#[test]
fn diag_and_exec_cluster2_iter11_decoupled_demand_ty() {
    let assert_pre_exp_error = |label: &str, src: &str, expected_code: &str| {
        let t0 = std::time::Instant::now();
        let res = mink_driver::check_packages(&[("main.mink", src)]);
        let elapsed = t0.elapsed();
        let codes: Vec<&str> = res
            .diagnostics
            .iter()
            .filter_map(|d| d.code.as_deref())
            .collect();
        assert!(
            res.has_errors()
                && codes.contains(&expected_code)
                && res.typed.is_none()
                && res.mir.is_none()
                && elapsed < std::time::Duration::from_millis(500),
            "{label}: expected fast pre-exp {expected_code} with typed=None & mir=None (elapsed={elapsed:?}); codes={codes:?}, typed_some={}, mir_some={}, diags={:?}",
            res.typed.is_some(),
            res.mir.is_some(),
            res.diagnostics,
        );
    };

    // 1. Rev19-D2 2A (by-val `F2: V[S]` AND pure-ptr `F2: *V[S]`, Generated & CycleA)
    for (suffix, f2_ty) in [("byval", "V[S]"), ("ptr", "*V[S]")] {
        assert_pre_exp_error(
            &format!("rev19_d2_2a_{suffix}_gen"),
            &format!(
                r#"
                    package main
                    type I1 interface {{ type Out }}
                    type I2 interface {{ type Val }}
                    type Seed struct {{}}
                    type Good struct {{}}
                    type Bad struct {{}}
                    impl I1 for Seed {{ type Out = Bad }}
                    impl I2 for Good {{ type Val = int }}
                    impl I2 for Bad {{ type Val = Generated }}
                    type Holder[U I2] struct {{ F U.Val }}
                    type X[A I2, S I1] struct {{ Next Option[*V[S]]; H Holder[A] }}
                    type V[S I1] struct {{ Back Option[*U[S]]; Reach *X[S.Out, S] }}
                    type U[S I1] struct {{ F1 Option[*X[Good, S]]; F2 {f2_ty} }}
                    macro MakeGen() Ast {{ return ast_parse_decls("type Generated struct {{ A int }}") }}
                    macro Eval() Ast {{
                        var u Option[U[Seed]] = None
                        return ast_parse_expr("7")
                    }}
                    MakeGen!()
                    fn Run() int {{ return Eval!() }}
                "#
            ),
            "E0202",
        );

        assert_pre_exp_error(
            &format!("rev19_d2_2a_{suffix}_cycle"),
            &format!(
                r#"
                    package main
                    type I1 interface {{ type Out }}
                    type I2 interface {{ type Val }}
                    type Seed struct {{}}
                    type Good struct {{}}
                    type CycleA struct {{ B CycleB }}
                    type CycleB struct {{ A CycleA }}
                    type Bad struct {{}}
                    impl I1 for Seed {{ type Out = Bad }}
                    impl I2 for Good {{ type Val = int }}
                    impl I2 for Bad {{ type Val = CycleA }}
                    type Holder[U I2] struct {{ F U.Val }}
                    type X[A I2, S I1] struct {{ Next Option[*V[S]]; H Holder[A] }}
                    type V[S I1] struct {{ Back Option[*U[S]]; Reach *X[S.Out, S] }}
                    type U[S I1] struct {{ F1 Option[*X[Good, S]]; F2 {f2_ty} }}
                    macro Eval() Ast {{
                        var u Option[U[Seed]] = None
                        return ast_parse_expr("7")
                    }}
                    fn Run() int {{ return Eval!() }}
                "#
            ),
            "E0220",
        );
    }

    // 2. Rev19-D2 2B (`Step[Box[Tag[Seed]]] -> U[Tag[Seed]] { F1: Option[*V]; F2: V }`)
    assert_pre_exp_error(
        "rev19_d2_2b_step_u_v_scc",
        r#"
            package main
            type I1 interface { type Out }
            type I2 interface { type Val }
            type Seed struct {}
            type Bad struct {}
            type Box[X I1] struct {}
            type Tag[Y I1] struct {}
            type Inner[U I2] struct { G U.Val }
            type Step[T I1] struct { F T.Out }
            type V[X I1] struct { Back Option[*U[X]]; S Step[X] }
            type U[X I1] struct { F1 Option[*V[X]]; F2 V[X] }
            impl I1 for Seed { type Out = Bad }
            impl[Y I1] I1 for Tag[Y] { type Out = Inner[Y.Out] }
            impl[X I1] I1 for Box[X] { type Out = U[X] }
            impl I2 for Bad { type Val = Generated }
            macro MakeGen() Ast { return ast_parse_decls("type Generated struct { A int }") }
            macro Eval() Ast {
                var s Option[Step[Box[Tag[Seed]]]] = None
                return ast_parse_expr("7")
            }
            MakeGen!()
            fn Run() int { return Eval!() }
        "#,
        "E0202",
    );

    // 3. Rev20 #2 (`Option[A[Good, Bad]]`, both by-val `Y: Node` and pure-ptr `Y: *Node`)
    for (suffix, y_ty) in [("byval", "Node[G, B]"), ("ptr", "*Node[G, B]")] {
        assert_pre_exp_error(
            &format!("rev20_2_{suffix}_gen"),
            &format!(
                r#"
                    package main
                    type I interface {{ type Val }}
                    type Good struct {{}}
                    type Bad struct {{}}
                    impl I for Good {{ type Val = int }}
                    impl I for Bad {{ type Val = Generated }}
                    type Holder[T I] struct {{ F T.Val }}
                    type Step[P I, Q I] struct {{ Next Option[*Node[P, Q]]; H Holder[P] }}
                    type Node[G I, B I] struct {{ Back Option[*A[G, B]]; Reach *Step[B, B] }}
                    type A[G I, B I] struct {{ X Option[*Step[G, B]]; Y {y_ty} }}
                    macro MakeGen() Ast {{ return ast_parse_decls("type Generated struct {{ A int }}") }}
                    macro Eval() Ast {{
                        var a Option[A[Good, Bad]] = None
                        return ast_parse_expr("7")
                    }}
                    MakeGen!()
                    fn Run() int {{ return Eval!() }}
                "#
            ),
            "E0202",
        );

        assert_pre_exp_error(
            &format!("rev20_2_{suffix}_cycle"),
            &format!(
                r#"
                    package main
                    type I interface {{ type Val }}
                    type Good struct {{}}
                    type CycleA struct {{ B CycleB }}
                    type CycleB struct {{ A CycleA }}
                    type Bad struct {{}}
                    impl I for Good {{ type Val = int }}
                    impl I for Bad {{ type Val = CycleA }}
                    type Holder[T I] struct {{ F T.Val }}
                    type Step[P I, Q I] struct {{ Next Option[*Node[P, Q]]; H Holder[P] }}
                    type Node[G I, B I] struct {{ Back Option[*A[G, B]]; Reach *Step[B, B] }}
                    type A[G I, B I] struct {{ X Option[*Step[G, B]]; Y {y_ty} }}
                    macro Eval() Ast {{
                        var a Option[A[Good, Bad]] = None
                        return ast_parse_expr("7")
                    }}
                    fn Run() int {{ return Eval!() }}
                "#
            ),
            "E0220",
        );
    }

    // 4. Chal20-D1 (`wb_01b_{gen,nosuch,cycle}` + `wb_01b_ctrl_valid`)
    let build_wb_01b = |bad_target: &str, with_make_gen: bool| -> String {
        let mut succ11 = String::from("Z");
        for _ in 0..11 {
            succ11 = format!("S[{succ11}]");
        }
        let make_gen_decl = if with_make_gen {
            "macro MakeGen() Ast { return ast_parse_decls(\"type Generated struct { A int }\") }\nMakeGen!()\n"
        } else {
            ""
        };
        format!(
            r#"
                package main
                type Ignore interface {{ type Unit }}
                impl[X] Ignore for X {{ type Unit = int }}
                type Nat interface {{ type Left; type Right }}
                type Z struct {{}}
                type S[N Nat] struct {{}}
                type Both[N Nat] struct {{ L N.Left; R N.Right }}
                impl Nat for Z {{ type Left = int; type Right = int }}
                impl[N Nat] Nat for S[N] {{ type Left = Both[N]; type Right = Both[N] }}
                type I interface {{ type Val }}
                type Bad struct {{}}
                impl I for Bad {{ type Val = {bad_target} }}
                type Holder[U I] struct {{ F U.Val }}
                type Countdown interface {{ type Next }}
                type Stop struct {{}}
                type Dec[C Countdown] struct {{}}
                type Step[C Countdown] struct {{ F C.Next }}
                impl Countdown for Stop {{ type Next = Holder[Bad] }}
                impl[C Countdown] Countdown for Dec[C] {{ type Next = Step[C] }}
                {make_gen_decl}
                macro Eval() Ast {{
                    var a Both[{succ11}].Unit = 7
                    var b Option[Step[Dec[Dec[Stop]]]] = None
                    return ast_parse_expr(int_to_string(a))
                }}
                fn Run() int {{ return Eval!() }}
            "#
        )
    };
    assert_pre_exp_error(
        "chal20_d1_wb_01b_gen",
        &build_wb_01b("Generated", true),
        "E0202",
    );
    assert_pre_exp_error(
        "chal20_d1_wb_01b_nosuch",
        &build_wb_01b("NoSuchType", false),
        "E0202",
    );
    let wb_01b_cycle = format!(
        "package main\ntype CycleA struct {{ B CycleB }}\ntype CycleB struct {{ A CycleA }}\n{}",
        build_wb_01b("CycleA", false)
            .trim_start()
            .trim_start_matches("package main")
    );
    assert_pre_exp_error("chal20_d1_wb_01b_cycle", &wb_01b_cycle, "E0220");
    let wb_01b_valid = build_wb_01b("int", false);
    let jit_wb01b = mink_test_support::compile_jit_from_packages(&[("main.mink", &wb_01b_valid)]);
    assert_eq!(jit_wb01b.call_i64("Run"), 7);
    let aot_wb01b =
        format!("{wb_01b_valid}\nfn main() {{ if Run() != 7 {{ panic(\"wb01b\") }} }}\n");
    assert_elf_obj(&mink_test_support::compile_object_from_packages(&[(
        "main.mink",
        &aot_wb01b,
    )]));

    // 5. Macro-side Chal19-D2 (`N=30` cyclic + generic `L_k[T] { Self *L_k[*T] }`, < 500 ms, JIT 42 + ELF)
    let mut m_d2_defs = String::from("type D0 struct { BackRoot *Poly[int] }\n");
    for k in 1..=30 {
        let prev = format!("D{}", k - 1);
        m_d2_defs.push_str(&format!(
            "type L{k}[T] struct {{ Rec *L{k}[*T]; Next *{prev}; V T }}\ntype D{k} struct {{ L *L{k}[int]; R *{prev} }}\n"
        ));
    }
    let macro_d2_src = format!(
        r#"
            package main
            type Poly[T] struct {{ Root *D30; Val T }}
            {m_d2_defs}
            macro Eval() Ast {{
                var p Option[*Poly[int]] = None
                return ast_parse_expr("42")
            }}
            fn Run() int {{ return Eval!() }}
        "#
    );
    let t_md2 = std::time::Instant::now();
    let res_md2 = mink_driver::check_packages(&[("main.mink", &macro_d2_src)]);
    assert!(
        !res_md2.has_errors()
            && res_md2.mir.is_some()
            && t_md2.elapsed() < std::time::Duration::from_millis(500),
        "macro_chal19_d2 failed or slow ({:?}): {:?}",
        t_md2.elapsed(),
        res_md2.diagnostics
    );
    let jit_md2 = mink_test_support::compile_jit_from_packages(&[("main.mink", &macro_d2_src)]);
    assert_eq!(jit_md2.call_i64("Run"), 42);
    let aot_md2 = format!("{macro_d2_src}\nfn main() {{ if Run() != 42 {{ panic(\"md2\") }} }}\n");
    assert_elf_obj(&mink_test_support::compile_object_from_packages(&[(
        "main.mink",
        &aot_md2,
    )]));

    // 6. Macro-side Chal19-D3 (`W^65[*Poly[*T]]`, < 500 ms, JIT 42 + ELF) + `W[T] { Inner Box[T] }` control
    let mut w65_poly = String::from("*Poly[*T]");
    for _ in 0..65 {
        w65_poly = format!("W[{w65_poly}]");
    }
    let macro_d3_src = format!(
        r#"
            package main
            type Box[T] struct {{ V T }}
            type W[T] struct {{ Inner T; Grow *W[*T] }}
            type WB[T] struct {{ Inner Box[T]; Grow *WB[*T] }}
            type Poly[T] struct {{ Root {w65_poly}; Alt WB[WB[*Poly[*T]]]; Val T }}
            macro Eval() Ast {{
                var p Option[*Poly[int]] = None
                return ast_parse_expr("42")
            }}
            fn Run() int {{ return Eval!() }}
        "#
    );
    let t_md3 = std::time::Instant::now();
    let res_md3 = mink_driver::check_packages(&[("main.mink", &macro_d3_src)]);
    assert!(
        !res_md3.has_errors()
            && res_md3.mir.is_some()
            && t_md3.elapsed() < std::time::Duration::from_millis(500),
        "macro_chal19_d3 failed or slow ({:?}): {:?}",
        t_md3.elapsed(),
        res_md3.diagnostics
    );
    let jit_md3 = mink_test_support::compile_jit_from_packages(&[("main.mink", &macro_d3_src)]);
    assert_eq!(jit_md3.call_i64("Run"), 42);
    let aot_md3 = format!("{macro_d3_src}\nfn main() {{ if Run() != 42 {{ panic(\"md3\") }} }}\n");
    assert_elf_obj(&mink_test_support::compile_object_from_packages(&[(
        "main.mink",
        &aot_md3,
    )]));

    // 7. Zero-assoc polymorphic value cycle in macro (direct `E0220` + wrapper-mediated `E0257`, no SO)
    assert_pre_exp_error(
        "iter11_macro_zero_assoc_direct_poly_cycle",
        r#"
            package main
            type Bad[T] struct { Next Bad[*T] }
            macro Eval() Ast {
                var b Option[Bad[int]] = None
                return ast_parse_expr("7")
            }
            fn Run() int { return Eval!() }
        "#,
        "E0220",
    );

    let t_wrap_cyc = std::time::Instant::now();
    let res_wrap_cyc = mink_driver::check_packages(&[(
        "main.mink",
        r#"
            package main
            type Wrap[T] struct { F T }
            type Bad[T] struct { Next Wrap[Bad[*T]] }
            macro Eval() Ast {
                var b Option[Bad[int]] = None
                return ast_parse_expr("7")
            }
            fn Run() int { return Eval!() }
        "#,
    )]);
    let wrap_cyc_codes: Vec<&str> = res_wrap_cyc
        .diagnostics
        .iter()
        .filter_map(|d| d.code.as_deref())
        .collect();
    assert!(
        res_wrap_cyc.has_errors()
            && (wrap_cyc_codes.contains(&"E0220") || wrap_cyc_codes.contains(&"E0257"))
            && res_wrap_cyc.mir.is_none()
            && t_wrap_cyc.elapsed() < std::time::Duration::from_millis(500),
        "iter11_macro_zero_assoc_wrapped_poly_cycle: expected fast E0220/E0257 with mir=None, got {wrap_cyc_codes:?}",
    );

    // 8. Phase 1 -> Phase 2 indirect / bound-arg / extra-deps escape on `Step[Box[Tag[Seed]]]`
    assert_pre_exp_error(
        "iter11_macro_p1_to_p2_indirect_escape",
        r#"
            package main
            type I1 interface { type Out }
            type I2 interface { type Val }
            type Seed struct {}
            type Bad struct {}
            type Box[X I1] struct {}
            type Tag[Y I1] struct {}
            type Holder[U I2] struct { G U.Val }
            type Tail[U I2] struct { P *Holder[U] }
            type Step[T I1] struct { F T.Out }
            impl I1 for Seed { type Out = Bad }
            impl[Y I1] I1 for Tag[Y] { type Out = Tail[Y.Out] }
            impl[X I1] I1 for Box[X] { type Out = Step[X] }
            impl I2 for Bad { type Val = Generated }
            macro MakeGen() Ast { return ast_parse_decls("type Generated struct { A int }") }
            macro Eval() Ast {
                var x Option[Step[Box[Tag[Seed]]]] = None
                return ast_parse_expr("7")
            }
            MakeGen!()
            fn Run() int { return Eval!() }
        "#,
        "E0202",
    );

    assert_pre_exp_error(
        "iter11_macro_p1_to_p2_arg_bound_and_extra_deps",
        r#"
            package main
            type I1 interface { type Out }
            type I2 interface { type Val }
            type Ignore interface { type Unit }
            impl[X] Ignore for X { type Unit = int }
            type Seed struct {}
            type Bad struct {}
            type Box[X I1] struct {}
            type Tag[Y I1] struct {}
            type Inner[U I2] struct { G U.Val }
            type Step[T I1] struct { F T.Out; U Inner[T.Out].Unit }
            impl I1 for Seed { type Out = Bad }
            impl[Y I1] I1 for Tag[Y] { type Out = Y.Out }
            impl[X I1] I1 for Box[X] { type Out = Step[X] }
            impl I2 for Bad { type Val = Generated }
            macro MakeGen() Ast { return ast_parse_decls("type Generated struct { A int }") }
            macro Eval() Ast {
                var x Option[Step[Box[Tag[Seed]]]] = None
                return ast_parse_expr("7")
            }
            MakeGen!()
            fn Run() int { return Eval!() }
        "#,
        "E0202",
    );
}

/// Iteration 11 Cluster 3 (`mink-sema` order-independent `item_impl_deps` + `func_body_impl_deps`) regression suite:
/// - `Chal20-D2` (`wb_02a..d` concrete/generic/multi-assoc/cross-file + controls)
/// - Generic fn body `Tag[Box[T]].Other` + closure + local `const` (`func_body_impl_deps`)
/// - Empty `item_ty_deps` + non-empty `item_impl_deps` (`Option[T].Res`)
/// - 3-hop generic & concrete->concrete->generic chains
/// - Inherent `impl` header & Pass 1c impl method signature `item_impl_deps`
/// - Self-cyclic, mutually cyclic, and 25-level 2-branch distinct-impl `(A_k, B_k)` diamond (`< 500 ms`)
/// - By-value same-owner chain through `item_impl_deps`
#[test]
fn diag_and_exec_cluster3_iter11_order_independent_item_impl_deps() {
    let assert_pre_exp_pkgs = |label: &str, files: &[(&str, &str)], expected_code: &str| {
        let t0 = std::time::Instant::now();
        let res = mink_driver::check_packages(files);
        let elapsed = t0.elapsed();
        let codes: Vec<&str> = res
            .diagnostics
            .iter()
            .filter_map(|d| d.code.as_deref())
            .collect();
        assert!(
            res.has_errors()
                && codes.contains(&expected_code)
                && res.typed.is_none()
                && res.mir.is_none()
                && elapsed < std::time::Duration::from_millis(500),
            "{label}: expected fast pre-exp {expected_code} with typed=None & mir=None (elapsed={elapsed:?}); codes={codes:?}, typed_some={}, mir_some={}, diags={:?}",
            res.typed.is_some(),
            res.mir.is_some(),
            res.diagnostics,
        );
    };

    let assert_jit_and_aot_7 = |label: &str, src: &str, with_elf: bool| {
        let t0 = std::time::Instant::now();
        let res = mink_driver::check_packages(&[("main.mink", src)]);
        assert!(
            !res.has_errors()
                && res.mir.is_some()
                && t0.elapsed() < std::time::Duration::from_millis(500),
            "{label}: expected clean fast compile ({:?}); diags={:?}",
            t0.elapsed(),
            res.diagnostics
        );
        let jit = mink_test_support::compile_jit_from_packages(&[("main.mink", src)]);
        assert_eq!(jit.call_i64("Run"), 7, "{label}: JIT mismatch");
        if with_elf {
            let aot = format!("{src}\nfn main() {{ if Run() != 7 {{ panic(\"{label}\") }} }}\n");
            assert_elf_obj(&mink_test_support::compile_object_from_packages(&[(
                "main.mink",
                &aot,
            )]));
        }
    };

    let base_decls = |bad_val: &str, extra_types: &str, make_gen: bool| -> String {
        let mg = if make_gen {
            "macro MakeGen() Ast { return ast_parse_decls(\"type Generated struct { A int }\") }\nMakeGen!()\n"
        } else {
            ""
        };
        format!(
            r#"
                package main
                type Ignore interface {{ type Unit }}
                impl[X] Ignore for X {{ type Unit = int }}
                type I1 interface {{ type Out }}
                type I2 interface {{ type Val }}
                type I3 interface {{ type Res }}
                type I4 interface {{ type Other }}
                type I5 interface {{ type Final }}
                type Seed struct {{}}
                type Bad struct {{}}
                {extra_types}
                impl I1 for Seed {{ type Out = Bad }}
                impl I2 for Bad {{ type Val = {bad_val} }}
                type Inner[U I2] struct {{ G U.Val }}
                type Box[T I1] struct {{}}
                type Tag[X] struct {{}}
                impl[X I3] I4 for Tag[X] {{ type Other = X.Res }}
                {mg}
            "#
        )
    };

    // 1. wb_02a: concrete `impl I5 for Main` declared BEFORE generic `impl[T I1] I3 for Box[T]`
    let wb_02a = |bad_val: &str, extra: &str, mg: bool| -> String {
        format!(
            r#"
                {}
                type Main struct {{}}
                impl I5 for Main {{ type Final = Tag[Box[Seed]].Other }}
                impl[T I1] I3 for Box[T] {{ type Res = Inner[T.Out].Unit }}
                macro Eval() Ast {{
                    var x Main.Final = 7
                    return ast_parse_expr(int_to_string(x))
                }}
                fn Run() int {{ return Eval!() }}
            "#,
            base_decls(bad_val, extra, mg)
        )
    };
    assert_pre_exp_pkgs(
        "chal20_d2_wb_02a_gen",
        &[("main.mink", &wb_02a("Generated", "", true))],
        "E0202",
    );
    assert_pre_exp_pkgs(
        "chal20_d2_wb_02a_nosuch",
        &[("main.mink", &wb_02a("NoSuchType", "", false))],
        "E0202",
    );
    assert_pre_exp_pkgs(
        "chal20_d2_wb_02a_cycle",
        &[(
            "main.mink",
            &wb_02a(
                "CycleA",
                "type CycleA struct { B CycleB }\ntype CycleB struct { A CycleA }",
                false,
            ),
        )],
        "E0220",
    );
    assert_jit_and_aot_7("chal20_d2_wb_02a_ctrl", &wb_02a("int", "", false), true);

    // 2. wb_02b: generic `impl[T I1] I5 for Wrap[T]` declared BEFORE `impl[T I1] I3 for Box[T]`
    let wb_02b = |bad_val: &str, mg: bool| -> String {
        format!(
            r#"
                {}
                type Wrap[T I1] struct {{}}
                impl[T I1] I5 for Wrap[T] {{ type Final = Tag[Box[T]].Other }}
                impl[T I1] I3 for Box[T] {{ type Res = Inner[T.Out].Unit }}
                macro Eval() Ast {{
                    var x Wrap[Seed].Final = 7
                    return ast_parse_expr(int_to_string(x))
                }}
                fn Run() int {{ return Eval!() }}
            "#,
            base_decls(bad_val, "", mg)
        )
    };
    assert_pre_exp_pkgs(
        "chal20_d2_wb_02b_gen",
        &[("main.mink", &wb_02b("Generated", true))],
        "E0202",
    );
    assert_jit_and_aot_7("chal20_d2_wb_02b_ctrl", &wb_02b("int", false), true);

    // 3. wb_02c: multi-assoc `I3 for Box[T]` (`Ok` resolves Round 1, `Boom` defers to Round 2)
    let wb_02c = |bad_val: &str, extra: &str, mg: bool| -> String {
        let mg_decl = if mg {
            "macro MakeGen() Ast { return ast_parse_decls(\"type Generated struct { A int }\") }\nMakeGen!()\n"
        } else {
            ""
        };
        format!(
            r#"
                package main
                type Ignore interface {{ type Unit }}
                impl[X] Ignore for X {{ type Unit = int }}
                type I1 interface {{ type Out }}
                type I2 interface {{ type Val }}
                type I3 interface {{ type Ok; type Boom }}
                type I5 interface {{ type Final }}
                type ILate interface {{ type L }}
                type Seed struct {{}}
                type Bad struct {{}}
                {extra}
                impl I1 for Seed {{ type Out = Bad }}
                impl I2 for Bad {{ type Val = {bad_val} }}
                type Inner[U I2] struct {{ G U.Val }}
                type Box[T I1] struct {{}}
                type Wrap[T I1] struct {{}}
                type Late[X] struct {{}}
                impl[T I1] I5 for Wrap[T] {{ type Final = Box[T].Ok }}
                impl[T I1] I3 for Box[T] {{
                    type Ok = int
                    type Boom = Late[Inner[T.Out]].L
                }}
                impl[X Ignore] ILate for Late[X] {{ type L = X.Unit }}
                {mg_decl}
                macro Eval() Ast {{
                    var x Wrap[Seed].Final = 7
                    return ast_parse_expr(int_to_string(x))
                }}
                fn Run() int {{ return Eval!() }}
            "#
        )
    };
    assert_pre_exp_pkgs(
        "chal20_d2_wb_02c_gen",
        &[("main.mink", &wb_02c("Generated", "", true))],
        "E0202",
    );
    assert_pre_exp_pkgs(
        "chal20_d2_wb_02c_cycle",
        &[(
            "main.mink",
            &wb_02c(
                "CycleA",
                "type CycleA struct { B CycleB }\ntype CycleB struct { A CycleA }",
                false,
            ),
        )],
        "E0220",
    );
    assert_jit_and_aot_7("chal20_d2_wb_02c_ctrl", &wb_02c("int", "", false), true);

    // 4. wb_02d: cross-file same-package (`a.mink` has `I5 for Wrap[T]`, `z.mink` has `I3 for Box[T]`)
    let wb_02d_a = r#"
        package main
        type Wrap[T I1] struct {}
        impl[T I1] I5 for Wrap[T] { type Final = Tag[Box[T]].Other }
        macro Eval() Ast {
            var x Wrap[Seed].Final = 7
            return ast_parse_expr(int_to_string(x))
        }
        MakeGen!()
        fn Run() int { return Eval!() }
    "#;
    let wb_02d_z = r#"
        package main
        type Ignore interface { type Unit }
        impl[X] Ignore for X { type Unit = int }
        type I1 interface { type Out }
        type I2 interface { type Val }
        type I3 interface { type Res }
        type I4 interface { type Other }
        type I5 interface { type Final }
        type Seed struct {}
        type Bad struct {}
        impl I1 for Seed { type Out = Bad }
        impl I2 for Bad { type Val = Generated }
        type Inner[U I2] struct { G U.Val }
        type Box[T I1] struct {}
        type Tag[X] struct {}
        impl[X I3] I4 for Tag[X] { type Other = X.Res }
        impl[T I1] I3 for Box[T] { type Res = Inner[T.Out].Unit }
        macro MakeGen() Ast { return ast_parse_decls("type Generated struct { A int }") }
    "#;
    assert_pre_exp_pkgs(
        "chal20_d2_wb_02d_cross_file",
        &[("a.mink", wb_02d_a), ("z.mink", wb_02d_z)],
        "E0202",
    );

    // 5. Generic fn body `func_body_impl_deps` (1-hop, closure, local const, + valid ctrl)
    let fn_body_case = |bad_val: &str, mg: bool, helper_body: &str| -> String {
        format!(
            r#"
                {}
                impl[T I1] I3 for Box[T] {{ type Res = Inner[T.Out].Unit }}
                fn helper[T I1]() int {{ {helper_body} }}
                macro Eval() Ast {{ return ast_parse_expr(int_to_string(helper[Seed]())) }}
                fn Run() int {{ return Eval!() }}
            "#,
            base_decls(bad_val, "", mg)
        )
    };
    assert_pre_exp_pkgs(
        "chal20_d2_generic_fn_body_var",
        &[(
            "main.mink",
            &fn_body_case("Generated", true, "var x Tag[Box[T]].Other = 7; return x"),
        )],
        "E0202",
    );
    assert_pre_exp_pkgs(
        "chal20_d2_generic_fn_body_closure",
        &[(
            "main.mink",
            &fn_body_case(
                "Generated",
                true,
                "f := fn() int { var x Tag[Box[T]].Other = 7; return x }; return f()",
            ),
        )],
        "E0202",
    );
    assert_pre_exp_pkgs(
        "chal20_d2_generic_fn_body_local_const",
        &[(
            "main.mink",
            &fn_body_case("Generated", true, "const X Tag[Box[T]].Other = 7; return X"),
        )],
        "E0202",
    );
    assert_jit_and_aot_7(
        "chal20_d2_generic_fn_body_ctrl",
        &fn_body_case(
            "int",
            false,
            "const X Tag[Box[T]].Other = 7; f := fn() int { var y Tag[Box[T]].Other = X; return y }; return f()",
        ),
        false,
    );

    // 6. Empty `item_ty_deps` + non-empty `item_impl_deps` (`Option[T].Res`)
    let empty_ty_deps_case = |bad_val: &str, mg: bool| -> String {
        format!(
            r#"
                {}
                type Wrap[T I1] struct {{}}
                impl[T I1] I5 for Wrap[T] {{ type Final = Option[T].Res }}
                impl[T I1] I3 for Option[T] {{ type Res = Inner[T.Out].Unit }}
                macro Eval() Ast {{
                    var x Wrap[Seed].Final = 7
                    return ast_parse_expr(int_to_string(x))
                }}
                fn Run() int {{ return Eval!() }}
            "#,
            base_decls(bad_val, "", mg)
        )
    };
    assert_pre_exp_pkgs(
        "chal20_d2_empty_ty_deps_gen",
        &[("main.mink", &empty_ty_deps_case("Generated", true))],
        "E0202",
    );
    assert_jit_and_aot_7(
        "chal20_d2_empty_ty_deps_ctrl",
        &empty_ty_deps_case("int", false),
        false,
    );

    // 7. Multi-hop 3-hop generic chain (reverse order) + concrete->concrete->generic chain
    assert_pre_exp_pkgs(
        "chal20_d2_multi_hop_generic3",
        &[(
            "main.mink",
            &format!(
                r#"
                    {}
                    type I6 interface {{ type F6 }}
                    type Outer[T I1] struct {{}}
                    type Mid[T I1] struct {{}}
                    impl[T I1] I6 for Outer[T] {{ type F6 = Mid[T].Final }}
                    impl[T I1] I5 for Mid[T] {{ type Final = Tag[Box[T]].Other }}
                    impl[T I1] I3 for Box[T] {{ type Res = Inner[T.Out].Unit }}
                    macro Eval() Ast {{
                        var x Outer[Seed].F6 = 7
                        return ast_parse_expr(int_to_string(x))
                    }}
                    fn Run() int {{ return Eval!() }}
                "#,
                base_decls("Generated", "", true)
            ),
        )],
        "E0202",
    );

    assert_pre_exp_pkgs(
        "chal20_d2_multi_hop_concrete_chain",
        &[(
            "main.mink",
            &format!(
                r#"
                    {}
                    type I6 interface {{ type Top }}
                    type Super struct {{}}
                    type Main struct {{}}
                    impl I6 for Super {{ type Top = Main.Final }}
                    impl I5 for Main {{ type Final = Tag[Box[Seed]].Other }}
                    impl[T I1] I3 for Box[T] {{ type Res = Inner[T.Out].Unit }}
                    macro Eval() Ast {{
                        var x Super.Top = 7
                        return ast_parse_expr(int_to_string(x))
                    }}
                    fn Run() int {{ return Eval!() }}
                "#,
                base_decls("Generated", "", true)
            ),
        )],
        "E0202",
    );

    // 8. Inherent impl header & Pass 1c impl method signature `item_impl_deps`
    assert_pre_exp_pkgs(
        "chal20_d2_inherent_hdr_impl_deps",
        &[(
            "main.mink",
            &format!(
                r#"
                    {}
                    type Pair[A, B] struct {{ V int }}
                    impl[T I1] Pair[T, Tag[Box[T]].Other] {{
                        fn Ping(self) int {{ return self.V }}
                    }}
                    impl[T I1] I3 for Box[T] {{ type Res = Inner[T.Out].Unit }}
                    macro Eval() Ast {{
                        p := Pair[Seed, int]{{ V: 7 }}
                        return ast_parse_expr(int_to_string(p.Ping()))
                    }}
                    fn Run() int {{ return Eval!() }}
                "#,
                base_decls("Generated", "", true)
            ),
        )],
        "E0202",
    );

    assert_pre_exp_pkgs(
        "chal20_d2_impl_method_sig_impl_deps",
        &[(
            "main.mink",
            &format!(
                r#"
                    {}
                    type IMethod interface {{ fn Ping(self) int }}
                    type Wrap[T I1] struct {{}}
                    impl[T I1] IMethod for Wrap[T] {{
                        fn Ping(self) Tag[Box[T]].Other {{ return 7 }}
                    }}
                    impl[T I1] I3 for Box[T] {{ type Res = Inner[T.Out].Unit }}
                    macro Eval() Ast {{
                        w := Wrap[Seed]{{}}
                        return ast_parse_expr(int_to_string(w.Ping()))
                    }}
                    fn Run() int {{ return Eval!() }}
                "#,
                base_decls("Generated", "", true)
            ),
        )],
        "E0202",
    );

    // 9. Self-cyclic, mutually cyclic, and 25-level 2-branch distinct-impl `(A_k, B_k)` diamond
    let self_cyclic_src = r#"
        package main
        type I3 interface { type Ok; type Boom }
        impl[T] I3 for Option[T] {
            type Ok = int
            type Boom = Option[*T].Ok
        }
        macro Eval() Ast {
            var x Option[int].Ok = 7
            return ast_parse_expr(int_to_string(x))
        }
        fn Run() int { return Eval!() }
    "#;
    assert_jit_and_aot_7("chal20_d2_self_cyclic_impl_deps", self_cyclic_src, true);

    let mutual_cyclic_src = r#"
        package main
        type IA interface { type OkA; type CrossA }
        type IB interface { type OkB; type CrossB }
        type List[T] struct { V T }
        impl[T] IA for Option[T] {
            type OkA = int
            type CrossA = List[T].OkB
        }
        impl[T] IB for List[T] {
            type OkB = int
            type CrossB = Option[*T].OkA
        }
        macro Eval() Ast {
            var x Option[int].OkA = 7
            return ast_parse_expr(int_to_string(x))
        }
        fn Run() int { return Eval!() }
    "#;
    assert_jit_and_aot_7(
        "chal20_d2_mutual_cyclic_impl_deps",
        mutual_cyclic_src,
        false,
    );

    let build_diamond25 = |bad_val: &str, mg: bool| -> String {
        let mut defs = String::from("type Pair[A, B] struct {}\n");
        for k in 0..=25 {
            defs.push_str(&format!(
                "type IA{k} interface {{ type A{k} }}\ntype IB{k} interface {{ type B{k} }}\n"
            ));
        }
        for k in (1..=25).rev() {
            let p = k - 1;
            defs.push_str(&format!(
                "impl[T I1] IA{k} for Wrap[T] {{ type A{k} = Pair[Wrap[T].A{p}, Wrap[T].B{p}].Unit }}\nimpl[T I1] IB{k} for Wrap[T] {{ type B{k} = Pair[Wrap[T].A{p}, Wrap[T].B{p}].Unit }}\n"
            ));
        }
        defs.push_str(
            "impl[T I1] IA0 for Wrap[T] { type A0 = Inner[T.Out].Unit }\nimpl[T I1] IB0 for Wrap[T] { type B0 = Inner[T.Out].Unit }\n",
        );
        format!(
            r#"
                {}
                type Wrap[T I1] struct {{}}
                {defs}
                macro Eval() Ast {{
                    var x Wrap[Seed].A25 = 7
                    return ast_parse_expr(int_to_string(x))
                }}
                fn Run() int {{ return Eval!() }}
            "#,
            base_decls(bad_val, "", mg)
        )
    };
    assert_jit_and_aot_7(
        "chal20_d2_diamond25_ctrl",
        &build_diamond25("int", false),
        false,
    );
    assert_pre_exp_pkgs(
        "chal20_d2_diamond25_gen",
        &[("main.mink", &build_diamond25("Generated", true))],
        "E0202",
    );

    // 10. By-value same-owner chain through `item_impl_deps`
    assert_pre_exp_pkgs(
        "chal20_d2_by_val_chain_through_impl_deps",
        &[(
            "main.mink",
            &format!(
                r#"
                    {}
                    type IChain interface {{ type Next }}
                    type Box2[X IChain] struct {{}}
                    type Tag2[Y I1] struct {{}}
                    type Step[T IChain] struct {{ F T.Next }}
                    impl[Y I1] IChain for Tag2[Y] {{ type Next = Inner[Y.Out] }}
                    impl[X IChain] IChain for Box2[X] {{ type Next = Step[X] }}
                    type Wrap[T I1] struct {{}}
                    impl[T I1] I5 for Wrap[T] {{ type Final = Tag[Box[T]].Other }}
                    impl[T I1] I3 for Box[T] {{ type Res = Step[Box2[Tag2[T]]].Unit }}
                    macro Eval() Ast {{
                        var x Wrap[Seed].Final = 7
                        return ast_parse_expr(int_to_string(x))
                    }}
                    fn Run() int {{ return Eval!() }}
                "#,
                base_decls("Generated", "", true)
            ),
        )],
        "E0202",
    );
}

/// Iteration 12 (`Chal22-D1` iterative demand-scope trampoline) regression test:
/// - Plain non-generic 2-branch cyclic struct DAG `N=30` inside a macro (< 500 ms, JIT 42, ELF)
/// - Macro-side `Chal19-D2` sibling-truncation open-SCC `N=30` (`L_k[T]` & `R_k[T]`, < 500 ms, JIT 42, ELF)
/// - Cyclic-SCC 25-level 2-branch distinct-impl diamond (`d08_cyclic_scc_diamond_25`,
///   `Root <-> Mid` exercising `scc_impl_memo` + `drain_scc_impl_stack`: ctrl JIT 7 + ELF,
///   `Generated` + `MakeGen!()` -> pre-expansion `E0202` with `typed=None, mir=None`)
#[test]
fn diag_and_exec_iter12_demand_scope_trampoline_no_stack_overflow() {
    let assert_fast_jit_and_aot = |label: &str, src: &str, expected: i64| {
        let t0 = std::time::Instant::now();
        let res = mink_driver::check_packages(&[("main.mink", src)]);
        let elapsed = t0.elapsed();
        assert!(
            !res.has_errors()
                && res.mir.is_some()
                && elapsed < std::time::Duration::from_millis(500),
            "{label}: expected clean fast compile (< 500ms, got {elapsed:?}); diags={:?}",
            res.diagnostics,
        );
        let jit = mink_test_support::compile_jit_from_packages(&[("main.mink", src)]);
        assert_eq!(jit.call_i64("Run"), expected, "{label}: JIT mismatch");
        let aot =
            format!("{src}\nfn main() {{ if Run() != {expected} {{ panic(\"{label}\") }} }}\n");
        assert_elf_obj(&mink_test_support::compile_object_from_packages(&[(
            "main.mink",
            &aot,
        )]));
    };

    // 1. Plain non-generic 2-branch cyclic struct DAG N=30 inside a macro
    let mut plain_defs = String::from("type D0 struct { Back *D30 }\n");
    for k in 1..=30 {
        let prev = k - 1;
        plain_defs.push_str(&format!(
            "type L{k} struct {{ Next *D{prev} }}\ntype R{k} struct {{ Next *D{prev} }}\ntype D{k} struct {{ L *L{k}; R *R{k} }}\n"
        ));
    }
    let plain_src = format!(
        r#"
            package main
            {plain_defs}
            macro Eval() Ast {{
                var p Option[*D30] = None
                return ast_parse_expr("42")
            }}
            fn Run() int {{ return Eval!() }}
        "#
    );
    assert_fast_jit_and_aot("chal22_d1_plain_cyclic_dag_n30", &plain_src, 42);

    // 2. Macro-side Chal19-D2 sibling-truncation open-SCC N=30 (`L_k[T]` & `R_k[T]` per level)
    let mut sib_defs = String::from("type D0 struct { BackRoot *Poly[int] }\n");
    for k in 1..=30 {
        let prev = k - 1;
        sib_defs.push_str(&format!(
            "type L{k}[T] struct {{ Rec *L{k}[*T]; Next *D{prev}; V T }}\ntype R{k}[T] struct {{ Rec *R{k}[*T]; Next *D{prev}; V T }}\ntype D{k} struct {{ L *L{k}[int]; R *R{k}[int] }}\n"
        ));
    }
    let sib_open_src = format!(
        r#"
            package main
            type Poly[T] struct {{ Root *D30; Val T }}
            {sib_defs}
            macro Eval() Ast {{
                var p Option[*Poly[int]] = None
                return ast_parse_expr("42")
            }}
            fn Run() int {{ return Eval!() }}
        "#
    );
    assert_fast_jit_and_aot("chal22_d1_macro_sib_trunc_open_scc_n30", &sib_open_src, 42);

    // 3. Cyclic-SCC 25-level 2-branch distinct-impl diamond (`d08_cyclic_scc_diamond_25`)
    let build_cyc_scc_diamond25 = |bad_val: &str, make_gen: bool| -> String {
        let mg = if make_gen {
            "macro MakeGen() Ast { return ast_parse_decls(\"type Generated struct { A int }\") }\nMakeGen!()\n"
        } else {
            ""
        };
        let mut defs = String::new();
        for k in 0..=25 {
            defs.push_str(&format!(
                "type IA{k} interface {{ type A{k} }}\ntype IB{k} interface {{ type B{k} }}\n"
            ));
        }
        for k in (1..=25).rev() {
            let p = k - 1;
            defs.push_str(&format!(
                "impl[T I1] IA{k} for Wrap[T] {{ type A{k} = Pair[Wrap[T].A{p}, Wrap[T].B{p}].Unit }}\nimpl[T I1] IB{k} for Wrap[T] {{ type B{k} = Pair[Wrap[T].A{p}, Wrap[T].B{p}].Unit }}\n"
            ));
        }
        defs.push_str(
            "impl[T I1] IA0 for Wrap[T] { type A0 = Pair[*Root, Inner[T.Out].Unit].Unit }\nimpl[T I1] IB0 for Wrap[T] { type B0 = Pair[*Root, Inner[T.Out].Unit].Unit }\n",
        );
        format!(
            r#"
                package main
                type Ignore interface {{ type Unit }}
                impl[X] Ignore for X {{ type Unit = int }}
                type I1 interface {{ type Out }}
                type I2 interface {{ type Val }}
                type Seed struct {{}}
                type Bad struct {{}}
                impl I1 for Seed {{ type Out = Bad }}
                impl I2 for Bad {{ type Val = {bad_val} }}
                type Inner[U I2] struct {{ G U.Val }}
                type Pair[A, B] struct {{}}
                type Wrap[T I1] struct {{}}
                type Root struct {{ M *Mid[Wrap[Seed]] }}
                type Mid[T IA25] struct {{ R *Root; Top T.A25 }}
                {defs}
                {mg}
                macro Eval() Ast {{
                    var p Option[*Root] = None
                    return ast_parse_expr("7")
                }}
                fn Run() int {{ return Eval!() }}
            "#
        )
    };
    assert_fast_jit_and_aot(
        "d08_cyclic_scc_diamond_25_ctrl",
        &build_cyc_scc_diamond25("int", false),
        7,
    );

    let t_neg = std::time::Instant::now();
    let res_neg =
        mink_driver::check_packages(&[("main.mink", &build_cyc_scc_diamond25("Generated", true))]);
    let neg_elapsed = t_neg.elapsed();
    let neg_codes: Vec<&str> = res_neg
        .diagnostics
        .iter()
        .filter_map(|d| d.code.as_deref())
        .collect();
    assert!(
        res_neg.has_errors()
            && neg_codes.contains(&"E0202")
            && res_neg.typed.is_none()
            && res_neg.mir.is_none()
            && neg_elapsed < std::time::Duration::from_millis(500),
        "d08_cyclic_scc_diamond_25_gen: expected fast pre-exp E0202 with typed=None & mir=None (elapsed={neg_elapsed:?}); codes={neg_codes:?}, typed_some={}, mir_some={}, diags={:?}",
        res_neg.typed.is_some(),
        res_neg.mir.is_some(),
        res_neg.diagnostics,
    );
}
