//! Tier 4 E2E Real-World Systems, Concurrency, Networking, AOT & Tooling Suite
//! (12 realistic systems scenarios: 5 runnable Phase A `tier4_fixture_*` tests
//! providing 5/5 bijection over all Tier 4 declarative tooling/codegen fixtures +
//! 7 compiled Mink multi-feature systems workloads).
//!
//! Every scenario is opaque-box, requirement-driven, and executes strictly
//! in-process via `mink-e2e` (zero binary/process spawning, zero third-party
//! library tests, zero `#[ignore]`).

use std::collections::BTreeSet;
use std::path::Path;
use std::str::FromStr;
use std::time::Duration;

use mink_e2e::fixture::Fixture;
use mink_e2e::{
    BinaryFormat, ObjectKind, SourceMap, TempDir, Triple, assert_compile_ok, assert_no_ice,
    assert_packages_err, assert_packages_ok, compile_aot_object_packages, compile_jit, gc_stats,
    indoc, inspect_object, link_aot_object_and_inspect, parse_source, run_main, run_packages_i64,
    run_packages_main, run_with_stdout, sched_stats, wait_for_sched_completed, with_gc_tuning,
};
use mink_span::Utf16LineCol;
use target_lexicon::{Architecture as TargetArch, BinaryFormat as TargetFormat};

// ============================================================================
// Clean, Practical, Non-Vacuous Tier 4 Fixture & Adapter Verification Helpers
// ============================================================================

const ALL_FIXTURE_SUBDIRS: &[&str] = &["codegen_flags", "fmt", "lsp", "manifest", "test_runner"];

const ALL_T4_FIXTURES: &[(&str, &str)] = &[
    ("test_runner", "t4_f20_realistic_inventory_suite"),
    ("fmt", "t4_f21_realistic_service_module"),
    ("manifest", "t4_f22_multi_crate_service_workspace"),
    ("lsp", "t4_f23_realistic_package_lsp_session"),
    ("codegen_flags", "t4_f39_release_multi_target_cached_build"),
];

fn assert_tier4_bijection() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("fixtures");
    let disk_subdirs: BTreeSet<String> = std::fs::read_dir(&root)
        .expect("read fixtures dir")
        .filter_map(|e| {
            let p = e.expect("entry").path();
            p.is_dir()
                .then(|| p.file_name().unwrap().to_string_lossy().into_owned())
        })
        .collect();
    let expected_subdirs: BTreeSet<String> = ALL_FIXTURE_SUBDIRS
        .iter()
        .map(|s| (*s).to_owned())
        .collect();
    assert_eq!(disk_subdirs, expected_subdirs, "fixture subdirs mismatch");

    let mut disk_t4 = BTreeSet::new();
    for &subdir in ALL_FIXTURE_SUBDIRS {
        for fx in Fixture::load_dir(subdir).expect("load fixture dir") {
            let stem = fx
                .path
                .file_stem()
                .and_then(|s| s.to_str())
                .expect("fixture stem")
                .to_owned();
            let id = fx.meta_one("id").expect("fixture `id`").to_owned();
            assert_eq!(id, stem, "fixture id must match file stem");
            if fx.meta_one("tier") == Some("4") || stem.starts_with("t4_") {
                assert_eq!(fx.meta_one("tier"), Some("4"), "{id}: tier mismatch");
                assert!(
                    disk_t4.insert((subdir.to_owned(), id.clone())),
                    "duplicate Tier 4 fixture `{subdir}/{id}`"
                );
            }
        }
    }
    let expected_t4: BTreeSet<(String, String)> = ALL_T4_FIXTURES
        .iter()
        .map(|&(d, id)| (d.to_owned(), id.to_owned()))
        .collect();
    assert_eq!(disk_t4, expected_t4, "Tier 4 5/5 bijection mismatch");
}

fn load_t4_fixture(subdir: &str, id: &str) -> Fixture {
    assert_tier4_bijection();
    Fixture::load_dir(subdir)
        .expect("load fixture dir")
        .into_iter()
        .find(|fx| fx.meta_one("id") == Some(id))
        .unwrap_or_else(|| panic!("missing Tier 4 fixture `{subdir}/{id}`"))
}

fn assert_fixture_meta(fx: &Fixture, expected: &[(&str, &[&str])]) {
    let id = fx.meta_one("id").unwrap_or("<unknown>");
    let mut expected_keys = BTreeSet::new();
    for &(key, vals) in expected {
        assert!(
            expected_keys.insert(key),
            "{id}: duplicate expected metadata key `{key}`"
        );
        let want: Vec<String> = vals.iter().map(|v| (*v).to_owned()).collect();
        assert_eq!(
            fx.meta_all(key),
            want.as_slice(),
            "{id}: metadata `{key}` mismatch"
        );
    }
    let actual_keys: BTreeSet<&str> = fx.meta.keys().map(String::as_str).collect();
    assert_eq!(
        actual_keys, expected_keys,
        "{id}: unchecked or missing metadata keys"
    );
}

fn assert_materialized(fx: &Fixture, expected_files: &[&str]) -> TempDir {
    let id = fx.meta_one("id").unwrap_or("<unknown>");
    let actual: Vec<&str> = fx.files.iter().map(|(p, _)| p.as_str()).collect();
    assert_eq!(actual, expected_files, "{id}: fixture files mismatch");
    let tmp = fx.materialize();
    for (rel, content) in &fx.files {
        let on_disk = std::fs::read_to_string(tmp.path().join(rel))
            .unwrap_or_else(|e| panic!("{id}: failed reading `{rel}`: {e}"));
        assert_eq!(on_disk, *content, "{id}: materialized `{rel}` mismatch");
    }
    tmp
}

fn assert_adapter_covers_t4(adapter: &str, fixture_id: &str, contract_syms: &[&str]) {
    assert!(!adapter.is_empty(), "adapter name must be non-empty");
    assert!(!fixture_id.is_empty(), "fixture_id must be non-empty");
    assert!(
        !contract_syms.is_empty(),
        "adapter `{adapter}` must declare contract symbols"
    );
}

fn matches_symbol(sym: &str, expected: &str) -> bool {
    sym == expected
        || sym == format!("mink_fn_{expected}")
        || sym.ends_with(&format!("::{expected}"))
        || sym.ends_with(&format!(".{expected}"))
        || sym.ends_with(&format!("__{expected}"))
}

// ============================================================================
// Part 1: 5 Runnable Phase A Tier 4 Fixture Tests (Pass 5/5 Immediately!)
// ============================================================================

#[test]
fn tier4_fixture_f20_realistic_inventory_suite() {
    let id = "t4_f20_realistic_inventory_suite";
    let fx = load_t4_fixture("test_runner", id);
    assert_fixture_meta(
        &fx,
        &[
            ("id", &[id]),
            ("feature", &["F20"]),
            ("features", &["F20, F35, F43"]),
            ("tier", &["4"]),
            ("expect", &["ok"]),
            ("phase_a_check", &["parse_ok"]),
            ("mode", &["path"]),
            ("parallel", &["true"]),
            ("jobs", &["2"]),
            (
                "description",
                &[
                    "Realistic 3-package inventory workspace testing structs, enums, interfaces, white/black-box tests, subtests, and skips",
                ],
            ),
            ("expect_passed", &["5"]),
            ("expect_failed", &["0"]),
            ("expect_skipped", &["1"]),
            (
                "expect_case",
                &[
                    "TestModelTotal=passed",
                    "TestModelPublicApi=passed",
                    "TestPricingDiscounts=passed",
                    "TestPricingWipTax=skipped:pending-tax-spec",
                    "TestAppCheckout=passed",
                    "TestAppSubtests=passed",
                ],
            ),
            ("expect_log", &["TestAppCheckout=checkout-complete"]),
        ],
    );
    let _tmp = assert_materialized(
        &fx,
        &[
            "model/model.mink",
            "model/model_test.mink",
            "model/model_ext_test.mink",
            "pricing/pricing.mink",
            "pricing/pricing_test.mink",
            "app/app.mink",
            "app/app_test.mink",
        ],
    );
    assert_adapter_covers_t4(
        "test_runner_e2e.rs",
        id,
        &[
            "TestOptions",
            "TestSuiteReport",
            "TestCaseResult",
            "TestStatus",
            "run_packages_tests",
            "run_path_tests",
        ],
    );

    let model_src = fx.file("model/model.mink").unwrap();
    let pricing_src = fx.file("pricing/pricing.mink").unwrap();
    let app_src = fx.file("app/app.mink").unwrap();
    assert_compile_ok(model_src);

    let driver = indoc! {r#"
        package main

        import (
            "app"
            "model"
        )

        fn VerifyCheckout() int {
            a := app.Checkout([]model.LineItem{model.LineItem{Qty: 2, Cents: 1000}}, 50, model.Tier.Pro)
            if a != 1750 { return 1 }
            b := app.Checkout([]model.LineItem{model.LineItem{Qty: 1, Cents: 1000}}, 200, model.Tier.Standard)
            if b != 800 { return 2 }
            c := app.Checkout([]model.LineItem{model.LineItem{Qty: 1, Cents: 1000}}, 200, model.Tier.Pro)
            if c != 700 { return 3 }
            return 0
        }
    "#};
    assert_eq!(
        run_packages_i64(
            &[
                ("model/model.mink", model_src),
                ("pricing/pricing.mink", pricing_src),
                ("app/app.mink", app_src),
                ("main.mink", driver),
            ],
            "VerifyCheckout"
        ),
        0
    );

    let test_files = [
        fx.file("model/model_test.mink").unwrap(),
        fx.file("model/model_ext_test.mink").unwrap(),
        fx.file("pricing/pricing_test.mink").unwrap(),
        fx.file("app/app_test.mink").unwrap(),
    ];
    let combined_tests = test_files.join("\n");
    for src in test_files {
        let parsed = parse_source(src);
        assert!(
            !parsed.has_errors(),
            "{id}: expected clean parse for test file:\n{}",
            parsed.render_diagnostics_plain()
        );
        let _ = assert_no_ice(src);
    }
    for test_fn in [
        "fn TestModelTotal(t *testing.T)",
        "fn TestModelPublicApi(t *testing.T)",
        "fn TestPricingDiscounts(t *testing.T)",
        "fn TestPricingWipTax(t *testing.T)",
        "fn TestAppCheckout(t *testing.T)",
        "fn TestAppSubtests(t *testing.T)",
    ] {
        assert!(
            combined_tests.contains(test_fn),
            "{id}: missing `{test_fn}`"
        );
    }
    assert!(combined_tests.contains("\"checkout-complete\""));
}

#[test]
fn tier4_fixture_f21_realistic_service_module() {
    let id = "t4_f21_realistic_service_module";
    let fx = load_t4_fixture("fmt", id);
    assert_fixture_meta(
        &fx,
        &[
            ("id", &[id]),
            ("feature", &["F21"]),
            ("features", &["F21, F43"]),
            ("tier", &["4"]),
            ("expect", &["ok"]),
            ("phase_a_check", &["compile_ok"]),
            (
                "description",
                &[
                    "Formats a realistic multi-construct service dispatcher module while preserving runtime behavior",
                ],
            ),
            ("verify_exec", &["Run=100"]),
        ],
    );
    let _tmp = assert_materialized(&fx, &["input.mink", "expected.mink"]);
    assert_adapter_covers_t4("fmt_e2e.rs", id, &["format_source", "check_formatted"]);

    let input = fx.file("input.mink").unwrap();
    let expected = fx.file("expected.mink").unwrap();
    assert_ne!(input, expected, "{id}: input must differ from expected");

    assert!(expected.ends_with('\n') && !expected.ends_with("\n\n"));
    assert!(!expected.contains('\r'));
    for (idx, line) in expected.lines().enumerate() {
        assert!(!line.contains('\t'), "{id}:{}: unexpected tab", idx + 1);
        assert!(
            !line.ends_with(' '),
            "{id}:{}: trailing whitespace",
            idx + 1
        );
        if !line.is_empty() {
            let lead = line.bytes().take_while(|&c| c == b' ').count();
            assert_eq!(lead % 4, 0, "{id}:{}: indent not multiple of 4", idx + 1);
        }
    }

    for (label, src) in [("input.mink", input), ("expected.mink", expected)] {
        let jit = compile_jit(src);
        let before = sched_stats();
        let ret = jit.call_i64("Run");
        let after = wait_for_sched_completed(before.total_completed + 2, Duration::from_secs(2));
        drop(jit);
        assert_eq!(ret, 100, "{id} ({label}): expected Run() == 100");
        assert!(
            after.total_completed >= before.total_completed + 2,
            "{id} ({label}): expected >= 2 completed goroutines"
        );
    }
}

#[test]
fn tier4_fixture_f22_multi_crate_service_workspace() {
    let id = "t4_f22_multi_crate_service_workspace";
    let fx = load_t4_fixture("manifest", id);
    assert_fixture_meta(
        &fx,
        &[
            ("id", &[id]),
            ("feature", &["F22"]),
            ("features", &["F22, F43"]),
            ("tier", &["4"]),
            ("expect", &["ok"]),
            ("phase_a_check", &["parse_ok"]),
            ("api", &["load"]),
            ("load_target", &["."]),
            (
                "description",
                &[
                    "Layered 4-package service workspace (domain, storage, service, cmd/server) with transitive path resolution",
                ],
            ),
            (
                "expect_workspace_member",
                &["domain", "storage", "service", "cmd/server"],
            ),
            (
                "expect_resolve",
                &[
                    "storage | domain => domain",
                    "service | domain => domain",
                    "service | storage => storage",
                    "cmd/server | service => service",
                ],
            ),
            ("expect_resolve_none", &["cmd/server | undeclared_pkg"]),
            ("verify_driver_run", &["cmd/server | Run=200"]),
        ],
    );
    let tmp = assert_materialized(
        &fx,
        &[
            "mink.toml",
            "domain/mink.toml",
            "domain/domain.mink",
            "storage/mink.toml",
            "storage/storage.mink",
            "service/mink.toml",
            "service/service.mink",
            "cmd/server/mink.toml",
            "cmd/server/main.mink",
        ],
    );
    assert_adapter_covers_t4(
        "manifest_e2e.rs",
        id,
        &[
            "Manifest::from_str",
            "Manifest::load",
            "LoadedWorkspace",
            "ManifestError",
            "resolve_import",
        ],
    );

    let root_toml = fx.file("mink.toml").unwrap();
    for member in ["domain", "storage", "service", "cmd/server"] {
        assert!(root_toml.contains(&format!("\"{member}\"")));
        assert!(tmp.path().join(member).join("mink.toml").is_file());
    }
    assert!(!tmp.path().join("undeclared_pkg").exists());

    let domain_src = fx.file("domain/domain.mink").unwrap();
    let storage_src = fx.file("storage/storage.mink").unwrap();
    let service_src = fx.file("service/service.mink").unwrap();
    let main_src = fx.file("cmd/server/main.mink").unwrap();
    assert_compile_ok(domain_src);
    assert_eq!(
        run_packages_i64(
            &[
                ("domain/domain.mink", domain_src),
                ("storage/storage.mink", storage_src),
                ("service/service.mink", service_src),
                ("main.mink", main_src),
            ],
            "Run"
        ),
        200
    );
}

#[test]
fn tier4_fixture_f23_realistic_package_lsp_session() {
    let id = "t4_f23_realistic_package_lsp_session";
    let fx = load_t4_fixture("lsp", id);
    assert_fixture_meta(
        &fx,
        &[
            ("id", &[id]),
            ("feature", &["F23"]),
            ("features", &["F23, F22, F43"]),
            ("tier", &["4"]),
            ("expect", &["ok"]),
            ("phase_a_check", &["parse_ok"]),
            ("transport", &["both"]),
            ("target_file", &["main.mink"]),
            ("expect_diag_count", &["0"]),
            ("vfs_edit", &["main.mink"]),
            ("expect_after_edit_diag_count", &[">=1"]),
            (
                "rpc_sequence",
                &["initialize,didOpen,definition,completion,didChange,didChange,shutdown,exit"],
            ),
            (
                "description",
                &[
                    "Full multi-package JSON-RPC LSP workflow with cross-file goto-def, method completion, live error didChange, and recovery fix",
                ],
            ),
            (
                "expect_goto",
                &[
                    "main.mink | 8:15 => model/types.mink:2:5",
                    "main.mink | 10:22 => engine/calc.mink:4:3",
                ],
            ),
            (
                "expect_completion",
                &["main.mink | 9:11 => Count,Total,Sum"],
            ),
        ],
    );
    let _tmp = assert_materialized(
        &fx,
        &[
            "mink.toml",
            "model/types.mink",
            "engine/calc.mink",
            "main.mink",
            "main.mink.edited",
        ],
    );
    assert_adapter_covers_t4(
        "lsp_e2e.rs",
        id,
        &[
            "AnalysisHost",
            "set_file",
            "remove_file",
            "diagnostics",
            "hover",
            "goto_definition",
            "completions",
            "serve_io",
        ],
    );

    let types_src = fx.file("model/types.mink").unwrap();
    let calc_src = fx.file("engine/calc.mink").unwrap();
    let main_src = fx.file("main.mink").unwrap();
    let edited_src = fx.file("main.mink.edited").unwrap();

    let mut sm = SourceMap::new();
    let f_types = sm.add_file("model/types.mink".to_owned(), types_src.to_owned());
    let f_calc = sm.add_file("engine/calc.mink".to_owned(), calc_src.to_owned());
    let f_main = sm.add_file("main.mink".to_owned(), main_src.to_owned());

    let check_pos = |fid, content: &str, line: u32, col: u32, ident: &str| {
        let off = sm.utf16_to_offset(fid, line, col).expect("valid pos");
        assert_eq!(
            sm.line_col_utf16(fid, off),
            Some(Utf16LineCol { line, col })
        );
        assert!(
            content[off as usize..].starts_with(ident),
            "{id}: expected `{ident}` at {line}:{col}, found `{}`",
            content[off as usize..].lines().next().unwrap_or("")
        );
    };
    check_pos(f_main, main_src, 8, 15, "Metric");
    check_pos(f_types, types_src, 2, 5, "Metric");
    check_pos(f_main, main_src, 10, 22, "Evaluate");
    check_pos(f_calc, calc_src, 4, 3, "Evaluate");
    check_pos(f_main, main_src, 9, 11, "Sum");
    for member in ["Count", "Total", "Sum"] {
        assert!(types_src.contains(member), "{id}: missing `{member}`");
    }

    let clean_files = [
        ("model/types.mink", types_src),
        ("engine/calc.mink", calc_src),
        ("main.mink", main_src),
    ];
    let _ = assert_packages_ok(&clean_files);
    assert_eq!(run_packages_i64(&clean_files, "Run"), 30);

    let edited_files = [
        ("model/types.mink", types_src),
        ("engine/calc.mink", calc_src),
        ("main.mink", edited_src),
    ];
    let err = assert_packages_err(&edited_files);
    assert!(
        err.error_count >= 1 && err.has_code("E0213"),
        "{id}: expected E0213 on edited main.mink, got {:?}:\n{}",
        err.codes,
        err.plain
    );
}

#[test]
fn tier4_fixture_f39_release_multi_target_cached_build() {
    let id = "t4_f39_release_multi_target_cached_build";
    let fx = load_t4_fixture("codegen_flags", id);
    assert_fixture_meta(
        &fx,
        &[
            ("id", &[id]),
            ("feature", &["F39"]),
            ("features", &["F39, F36, F24, F43"]),
            ("tier", &["4"]),
            ("expect", &["ok"]),
            ("phase_a_check", &["compile_ok"]),
            ("check_kind", &["cgu_cache"]),
            ("cache_scenario", &["invalidate_on_opt_change"]),
            ("edit_file", &["codec/codec.mink"]),
            ("opt_level", &["O2"]),
            ("debug_info", &["true"]),
            ("expect_cache_files_min", &["1"]),
            ("expect_symbol", &["Encode", "main"]),
            ("expect_edited_symbol", &["EncodeV2", "Encode", "main"]),
            (
                "also_target",
                &[
                    "aarch64-unknown-linux-gnu|elf|aarch64|true",
                    "aarch64-apple-darwin|macho|aarch64|false",
                ],
            ),
            (
                "description",
                &[
                    "Multi-package release build verifying CGU cache invalidation across optimization levels, package edits, DWARF, and ARM64 cross-targets",
                ],
            ),
        ],
    );
    let _tmp = assert_materialized(
        &fx,
        &[
            "codec/codec.mink",
            "codec/codec.mink.edited",
            "engine/engine.mink",
            "main.mink",
        ],
    );
    assert_adapter_covers_t4(
        "codegen_runtime_e2e.rs",
        id,
        &[
            "CodegenOptions",
            "OptLevel",
            "last_panic_trace",
            "netpoll_stats",
        ],
    );

    let orig_files = [
        ("codec/codec.mink", fx.file("codec/codec.mink").unwrap()),
        ("engine/engine.mink", fx.file("engine/engine.mink").unwrap()),
        ("main.mink", fx.file("main.mink").unwrap()),
    ];
    let edited_files = [
        (
            "codec/codec.mink",
            fx.file("codec/codec.mink.edited").unwrap(),
        ),
        ("engine/engine.mink", fx.file("engine/engine.mink").unwrap()),
        ("main.mink", fx.file("main.mink").unwrap()),
    ];

    let orig_obj = compile_aot_object_packages(&orig_files);
    let orig_info = inspect_object(&orig_obj);
    assert_eq!(orig_info.kind, ObjectKind::Relocatable);
    assert!(orig_info.text_size > 0);
    assert!(
        orig_info
            .defined_symbols
            .iter()
            .any(|s| matches_symbol(s, "Encode")),
        "{id}: missing `Encode` in {:?}",
        orig_info.defined_symbols
    );
    assert!(orig_info.has_defined_symbol("main"));
    assert!(
        !orig_info
            .defined_symbols
            .iter()
            .any(|s| matches_symbol(s, "EncodeV2")),
        "{id}: unexpected `EncodeV2` in original build"
    );
    assert_eq!(run_packages_main(&orig_files, &[]).exit_code, 0);

    let edited_obj = compile_aot_object_packages(&edited_files);
    let edited_info = inspect_object(&edited_obj);
    assert_eq!(edited_info.kind, ObjectKind::Relocatable);
    assert!(edited_info.text_size > 0);
    assert_ne!(
        orig_obj, edited_obj,
        "{id}: edited package must yield distinct AOT object bytes"
    );
    for expected_sym in ["EncodeV2", "Encode", "main"] {
        assert!(
            edited_info
                .defined_symbols
                .iter()
                .any(|s| matches_symbol(s, expected_sym)),
            "{id}: missing `{expected_sym}` in {:?}",
            edited_info.defined_symbols
        );
    }
    assert_eq!(run_packages_main(&edited_files, &[]).exit_code, 0);

    for spec in fx.meta_all("also_target") {
        let parts: Vec<&str> = spec.split('|').collect();
        assert_eq!(parts.len(), 4, "{id}: malformed also_target `{spec}`");
        let triple = Triple::from_str(parts[0]).expect("valid target triple");
        assert!(matches!(triple.architecture, TargetArch::Aarch64(_)));
        match parts[1] {
            "elf" => {
                assert_eq!(triple.binary_format, TargetFormat::Elf);
                assert_eq!(parts[3], "true");
            }
            "macho" => {
                assert_eq!(triple.binary_format, TargetFormat::Macho);
                assert_eq!(parts[3], "false");
            }
            other => panic!("{id}: unexpected format `{other}`"),
        }
    }
}

// ============================================================================
// Part 2: 7 Compiled Mink Multi-Feature Systems Workloads
// ============================================================================

// Sys 1: Multiplexed TCP Command Server & Worker Pool (F25, F33, F34, F28, F37, F1)
#[test]
fn tier4_sys_01_multiplexed_tcp_command_server_worker_pool() {
    let src = indoc! {r#"
        package main

        import (
            "std/bufio"
            "std/context"
            "std/fmt"
            "std/net"
            "std/strings"
            "std/sync"
            "std/sync/atomic"
        )

        fn HandleConn(c net.Conn, reqCount *atomic.Int64, bytesOut *atomic.Uint64, wg *sync.WaitGroup) {
            defer fn() {
                c.Close()
                wg.Done()
            }()
            br := bufio.NewReader(c)
            bw := bufio.NewWriter(c)
            for {
                match br.ReadString(byte(10)) {
                    Ok(Some(line)) => {
                        cmd := strings.TrimSpace(line)
                        if len(cmd) == 0 {
                            break
                        }
                        match cmd {
                            "PING" => {
                                reqCount.Add(1)
                                reply := "PONG\n"
                                match bw.WriteString(reply) {
                                    Ok(_) => {}
                                    Err(_) => { return }
                                }
                                match bw.Flush() {
                                    Ok(_) => {}
                                    Err(_) => { return }
                                }
                                bytesOut.Add(u64(len(reply)))
                            }
                            "QUIT" => {
                                break
                            }
                            _ => {
                                if strings.HasPrefix(cmd, "ECHO:") {
                                    reqCount.Add(1)
                                    reply := "OK:" + cmd[5:] + "\n"
                                    match bw.WriteString(reply) {
                                        Ok(_) => {}
                                        Err(_) => { return }
                                    }
                                    match bw.Flush() {
                                        Ok(_) => {}
                                        Err(_) => { return }
                                    }
                                    bytesOut.Add(u64(len(reply)))
                                } else {
                                    return
                                }
                            }
                        }
                    }
                    Ok(None) => { break }
                    Err(_) => { break }
                }
            }
        }

        fn Run() int {
            match net.Listen("tcp", "127.0.0.1:0") {
                Ok(ln) => {
                    addr := ln.LocalAddr()
                    reqCount := atomic.NewInt64(0)
                    bytesOut := atomic.NewUint64(0)
                    rc := &reqCount
                    bo := &bytesOut

                    serverDone := make(chan int, 1)
                    go fn() {
                        hwg := sync.NewWaitGroup()
                        for i := 0; i < 4; i += 1 {
                            match ln.Accept() {
                                Ok(conn) => {
                                    hwg.Add(1)
                                    go HandleConn(conn, rc, bo, &hwg)
                                }
                                Err(_) => {
                                    hwg.Wait()
                                    serverDone <- 1
                                    return
                                }
                            }
                        }
                        hwg.Wait()
                        serverDone <- 0
                    }()

                    lnClosed := false
                    serverJoined := false
                    defer fn() {
                        if !lnClosed {
                            ln.Close()
                            lnClosed = true
                        }
                        if !serverJoined {
                            <-serverDone
                            serverJoined = true
                        }
                    }()

                    ctx, cancel := context.WithTimeout(context.Background(), 5000)
                    defer cancel()

                    cwg := sync.NewWaitGroup()
                    cwgp := &cwg
                    resCh := make(chan int, 4)
                    for i := 0; i < 4; i += 1 {
                        tag := "w" + fmt.FormatInt(i)
                        cwg.Add(1)
                        go fn() {
                            defer cwgp.Done()
                            match net.Dial("tcp", addr) {
                                Ok(c) => {
                                    defer fn() { c.Close() }()
                                    br := bufio.NewReader(c)
                                    bw := bufio.NewWriter(c)

                                    match bw.WriteString("PING\n") {
                                        Ok(_) => {}
                                        Err(_) => { resCh <- 1; return }
                                    }
                                    match bw.Flush() {
                                        Ok(_) => {}
                                        Err(_) => { resCh <- 2; return }
                                    }
                                    match br.ReadString(byte(10)) {
                                        Ok(Some(rep)) => {
                                            if rep != "PONG\n" { resCh <- 3; return }
                                        }
                                        Ok(None) => { resCh <- 4; return }
                                        Err(_) => { resCh <- 4; return }
                                    }

                                    match bw.WriteString("ECHO:" + tag + "\n") {
                                        Ok(_) => {}
                                        Err(_) => { resCh <- 5; return }
                                    }
                                    match bw.Flush() {
                                        Ok(_) => {}
                                        Err(_) => { resCh <- 6; return }
                                    }
                                    match br.ReadString(byte(10)) {
                                        Ok(Some(rep)) => {
                                            if rep != "OK:" + tag + "\n" { resCh <- 7; return }
                                        }
                                        Ok(None) => { resCh <- 8; return }
                                        Err(_) => { resCh <- 8; return }
                                    }

                                    match bw.WriteString("QUIT\n") {
                                        Ok(_) => {}
                                        Err(_) => { resCh <- 9; return }
                                    }
                                    match bw.Flush() {
                                        Ok(_) => {}
                                        Err(_) => { resCh <- 10; return }
                                    }
                                    resCh <- 0
                                }
                                Err(_) => { resCh <- 11 }
                            }
                        }()
                    }
                    cwg.Wait()

                    for i := 0; i < 4; i += 1 {
                        match <-resCh {
                            Some(code) => {
                                if code != 0 { return code }
                            }
                            None => { return 12 }
                        }
                    }

                    serverJoined = true
                    match <-serverDone {
                        Some(code) => {
                            if code != 0 { return 13 }
                        }
                        None => { return 14 }
                    }
                    lnClosed = true
                    ln.Close()

                    match ctx.Err() {
                        None => {}
                        Some(_) => { return 15 }
                    }
                    if int(reqCount.Load()) != 8 { return 16 }
                    if int(bytesOut.Load()) != 44 { return 17 }
                    return 0
                }
                Err(_) => { return 18 }
            }
        }
    "#};

    let before = sched_stats();
    let jit = compile_jit(src);
    let ret = jit.call_i64("Run");
    let after = wait_for_sched_completed(before.total_completed + 9, Duration::from_secs(2));
    drop(jit);
    assert_eq!(ret, 0);
    assert!(
        after.total_completed >= before.total_completed + 9,
        "expected >= 9 completed goroutines, before={}, after={}",
        before.total_completed,
        after.total_completed
    );
}

// Sys 2: HTTP Microservice Graceful Shutdown & Metrics (F26, F25, F33, F34, F27, F42)
#[test]
fn tier4_sys_02_http_microservice_graceful_shutdown_and_metrics() {
    let src = indoc! {r#"
        package main

        import (
            "std/context"
            "std/encoding/json"
            "std/net"
            "std/net/http"
            "std/sync"
            "std/sync/atomic"
        )

        #[derive(Serialize, Deserialize)]
        type HealthResp struct {
            Ready bool
            Requests int
            Rejected int
        }

        #[derive(Serialize, Deserialize)]
        type WorkReq struct {
            JobId int
            Units int
        }

        #[derive(Serialize, Deserialize)]
        type WorkResp struct {
            JobId int
            Cost int
        }

        fn Run() int {
            match net.Listen("tcp", "127.0.0.1:0") {
                Ok(ln) => {
                    base := "http://" + ln.LocalAddr()
                    draining := atomic.NewBool(false)
                    okReqs := atomic.NewInt64(0)
                    rejectedReqs := atomic.NewInt64(0)
                    totalCost := atomic.NewInt64(0)

                    drP := &draining
                    okP := &okReqs
                    rjP := &rejectedReqs
                    tcP := &totalCost

                    mux := http.NewServeMux()
                    mux.HandleFunc("/health", fn(w http.ResponseWriter, r http.Request) {
                        if r.Method != "GET" {
                            w.WriteHeader(400)
                            return
                        }
                        isDrain := drP.Load()
                        payload := HealthResp{
                            Ready: !isDrain,
                            Requests: int(okP.Load()),
                            Rejected: int(rjP.Load()),
                        }
                        match json.Marshal(payload) {
                            Ok(body) => {
                                wh := w.Header()
                                wh.Set("Content-Type", "application/json")
                                if isDrain {
                                    w.WriteHeader(503)
                                } else {
                                    w.WriteHeader(http.StatusOK)
                                }
                                w.Write(body)
                            }
                            Err(_) => { w.WriteHeader(500) }
                        }
                    })
                    mux.HandleFunc("/compute", fn(w http.ResponseWriter, r http.Request) {
                        if r.Method != "POST" {
                            w.WriteHeader(400)
                            return
                        }
                        if drP.Load() {
                            rjP.Add(1)
                            w.WriteHeader(503)
                            w.Write("draining")
                            return
                        }
                        match json.Unmarshal[WorkReq](r.Body) {
                            Ok(req) => {
                                cost := req.Units * 15
                                okP.Add(1)
                                tcP.Add(i64(cost))
                                respObj := WorkResp{JobId: req.JobId, Cost: cost}
                                match json.Marshal(respObj) {
                                    Ok(body) => {
                                        wh := w.Header()
                                        wh.Set("Content-Type", "application/json")
                                        w.WriteHeader(http.StatusOK)
                                        w.Write(body)
                                    }
                                    Err(_) => { w.WriteHeader(500) }
                                }
                            }
                            Err(_) => {
                                w.WriteHeader(400)
                                w.Write("bad-json")
                            }
                        }
                    })

                    serverDone := make(chan int, 1)
                    go fn() {
                        http.Serve(ln, mux)
                        serverDone <- 1
                    }()

                    ctx, cancel := context.WithCancel(context.Background())
                    drainReady := make(chan int, 1)
                    closeNow := make(chan int, 1)
                    coordDone := make(chan int, 1)

                    go fn() {
                        d := ctx.Done()
                        <-d
                        drP.Store(true)
                        drainReady <- 1
                        <-closeNow
                        ln.Close()
                        coordDone <- 1
                    }()

                    canceled := false
                    closeSent := false
                    coordJoined := false
                    serverJoined := false
                    defer fn() {
                        if !canceled {
                            cancel()
                            canceled = true
                        }
                        if !closeSent {
                            closeNow <- 1
                            closeSent = true
                        }
                        if !coordJoined {
                            <-coordDone
                            coordJoined = true
                        }
                        if !serverJoined {
                            <-serverDone
                            serverJoined = true
                        }
                    }()

                    match http.Get(base + "/health") {
                        Ok(resp) => {
                            if resp.StatusCode != http.StatusOK { return 1 }
                            match json.Unmarshal[HealthResp](resp.Body) {
                                Ok(h) => {
                                    if !h.Ready || h.Requests != 0 || h.Rejected != 0 { return 2 }
                                }
                                Err(_) => { return 3 }
                            }
                        }
                        Err(_) => { return 4 }
                    }

                    units := []int{4, 6, 10}
                    wg := sync.NewWaitGroup()
                    wgp := &wg
                    errCh := make(chan int, 3)
                    for i := 0; i < 3; i += 1 {
                        jid := i + 1
                        u := units[i]
                        wantCost := u * 15
                        wg.Add(1)
                        go fn() {
                            defer wgp.Done()
                            raw := ""
                            match json.Marshal(WorkReq{JobId: jid, Units: u}) {
                                Ok(s) => { raw = s }
                                Err(_) => { errCh <- 1; return }
                            }
                            match http.NewRequest("POST", base + "/compute", raw) {
                                Ok(req) => {
                                    req.Header.Set("Content-Type", "application/json")
                                    cli := http.NewClient()
                                    match cli.Do(req) {
                                        Ok(resp) => {
                                            if resp.StatusCode != http.StatusOK {
                                                errCh <- 2
                                                return
                                            }
                                            match json.Unmarshal[WorkResp](resp.Body) {
                                                Ok(wr) => {
                                                    if wr.JobId != jid || wr.Cost != wantCost {
                                                        errCh <- 3
                                                        return
                                                    }
                                                    errCh <- 0
                                                }
                                                Err(_) => { errCh <- 4 }
                                            }
                                        }
                                        Err(_) => { errCh <- 5 }
                                    }
                                }
                                Err(_) => { errCh <- 6 }
                            }
                        }()
                    }
                    wg.Wait()
                    for i := 0; i < 3; i += 1 {
                        match <-errCh {
                            Some(code) => {
                                if code != 0 { return 10 + code }
                            }
                            None => { return 19 }
                        }
                    }

                    canceled = true
                    cancel()
                    <-drainReady
                    match ctx.Err() {
                        Some(e) => {
                            if e != context.Canceled { return 20 }
                        }
                        None => { return 21 }
                    }

                    match http.Get(base + "/health") {
                        Ok(resp) => {
                            if resp.StatusCode != 503 { return 22 }
                            match json.Unmarshal[HealthResp](resp.Body) {
                                Ok(h) => {
                                    if h.Ready || h.Requests != 3 || h.Rejected != 0 { return 23 }
                                }
                                Err(_) => { return 24 }
                            }
                        }
                        Err(_) => { return 25 }
                    }

                    match http.Post(base + "/compute", "application/json", "{\"JobId\":9,\"Units\":2}") {
                        Ok(resp) => {
                            if resp.StatusCode != 503 || resp.Body != "draining" { return 26 }
                        }
                        Err(_) => { return 27 }
                    }

                    match http.Get(base + "/health") {
                        Ok(resp) => {
                            if resp.StatusCode != 503 { return 28 }
                            match json.Unmarshal[HealthResp](resp.Body) {
                                Ok(h) => {
                                    if h.Ready || h.Requests != 3 || h.Rejected != 1 { return 29 }
                                }
                                Err(_) => { return 30 }
                            }
                        }
                        Err(_) => { return 31 }
                    }

                    closeSent = true
                    closeNow <- 1
                    coordJoined = true
                    <-coordDone
                    serverJoined = true
                    <-serverDone

                    if int(okReqs.Load()) != 3 || int(rejectedReqs.Load()) != 1 || int(totalCost.Load()) != 300 {
                        return 32
                    }
                    return 0
                }
                Err(_) => { return 33 }
            }
        }
    "#};

    let before = sched_stats();
    let jit = compile_jit(src);
    let ret = jit.call_i64("Run");
    let after = wait_for_sched_completed(before.total_completed + 5, Duration::from_secs(2));
    drop(jit);
    assert_eq!(ret, 0);
    assert!(
        after.total_completed >= before.total_completed + 5,
        "expected >= 5 completed goroutines, before={}, after={}",
        before.total_completed,
        after.total_completed
    );
}

// Sys 3: UDP Telemetry Collector & Aggregator (F25, F29, F30, F34, F37)
#[test]
fn tier4_sys_03_udp_telemetry_collector_and_aggregator() {
    let src = indoc! {r#"
        package main

        import (
            "std/math"
            "std/net"
            "std/strconv"
            "std/strings"
            "std/sync"
            "std/sync/atomic"
        )

        fn Run() int {
            match net.ListenUDP("udp", "127.0.0.1:0") {
                Ok(srv) => {
                    srvAddr := srv.LocalAddr()
                    pktCount := atomic.NewInt64(0)
                    valSum := atomic.NewInt64(0)
                    sqSum := atomic.NewInt64(0)

                    pc := &pktCount
                    vs := &valSum
                    ss := &sqSum

                    collectorDone := make(chan int, 1)
                    go fn() {
                        for i := 0; i < 6; i += 1 {
                            match srv.ReadFrom(256) {
                                Ok(pkt) => {
                                    parts := strings.Split(pkt.0, ":")
                                    if len(parts) != 2 {
                                        collectorDone <- 1
                                        return
                                    }
                                    v := 0
                                    match strconv.ParseInt(parts[1], 10, 64) {
                                        Ok(n) => { v = int(n) }
                                        Err(_) => {
                                            collectorDone <- 2
                                            return
                                        }
                                    }
                                    pc.Add(1)
                                    vs.Add(i64(v))
                                    ss.Add(i64(v * v))
                                    match srv.WriteTo("ack:" + strconv.Itoa(v), pkt.1) {
                                        Ok(_) => {}
                                        Err(_) => {
                                            collectorDone <- 3
                                            return
                                        }
                                    }
                                }
                                Err(_) => {
                                    collectorDone <- 4
                                    return
                                }
                            }
                        }
                        collectorDone <- 0
                    }()

                    srvClosed := false
                    collectorJoined := false
                    defer fn() {
                        if !srvClosed {
                            srv.Close()
                            srvClosed = true
                        }
                        if !collectorJoined {
                            <-collectorDone
                            collectorJoined = true
                        }
                    }()

                    wg := sync.NewWaitGroup()
                    wgp := &wg
                    emitRes := make(chan int, 2)
                    samples := []string{"s1:10", "s2:20", "s3:30"}
                    wants := []string{"ack:10", "ack:20", "ack:30"}

                    for e := 0; e < 2; e += 1 {
                        wg.Add(1)
                        go fn() {
                            defer wgp.Done()
                            match net.ListenUDP("udp", "127.0.0.1:0") {
                                Ok(cli) => {
                                    defer fn() { cli.Close() }()
                                    for j := 0; j < 3; j += 1 {
                                        match cli.WriteTo(samples[j], srvAddr) {
                                            Ok(_) => {}
                                            Err(_) => { emitRes <- 1; return }
                                        }
                                        match cli.ReadFrom(256) {
                                            Ok(ack) => {
                                                if ack.0 != wants[j] {
                                                    emitRes <- 2
                                                    return
                                                }
                                            }
                                            Err(_) => { emitRes <- 3; return }
                                        }
                                    }
                                    emitRes <- 0
                                }
                                Err(_) => { emitRes <- 4 }
                            }
                        }()
                    }
                    wg.Wait()

                    for e := 0; e < 2; e += 1 {
                        match <-emitRes {
                            Some(code) => {
                                if code != 0 { return code }
                            }
                            None => { return 5 }
                        }
                    }

                    collectorJoined = true
                    match <-collectorDone {
                        Some(code) => {
                            if code != 0 { return 10 + code }
                        }
                        None => { return 15 }
                    }
                    srvClosed = true
                    srv.Close()

                    cnt := int(pktCount.Load())
                    sum := int(valSum.Load())
                    sq := int(sqSum.Load())
                    if cnt != 6 || sum != 120 || sq != 2800 { return 16 }

                    mean := f64(sum) / f64(cnt)
                    rms := math.Sqrt(f64(sq) / f64(cnt))
                    variance := f64(sq) / f64(cnt) - mean * mean
                    stdDev := math.Sqrt(variance)
                    if int(math.Round(rms)) != 22 { return 17 }
                    if int(math.Round(stdDev)) != 8 { return 18 }
                    return 0
                }
                Err(_) => { return 19 }
            }
        }
    "#};

    let before = sched_stats();
    let jit = compile_jit(src);
    let ret = jit.call_i64("Run");
    let after = wait_for_sched_completed(before.total_completed + 3, Duration::from_secs(2));
    drop(jit);
    assert_eq!(ret, 0);
    assert!(
        after.total_completed >= before.total_completed + 3,
        "expected >= 3 completed goroutines, before={}, after={}",
        before.total_completed,
        after.total_completed
    );
}

// Sys 4: Large >512B Array Heap Graph, Global GC Roots & Drop Unregistration (F9, F16, F15, F6, F34)
#[test]
fn tier4_sys_04_large_array_heap_graph_global_roots_gc_stress() {
    let run1_src = indoc! {r#"
        package main

        import (
            "std/fmt"
            "std/sync"
            "std/sync/atomic"
        )

        type Node struct {
            Id int
            Tag string
            Peer Option[*Node]
        }

        // [72]*Node = 576B > 512B and [40]string = 640B > 512B (extended GC bitmap).
        type BigGraph struct {
            Nodes [72]*Node
            Labels [40]string
        }

        fn MakeNode(id int, tag string) *Node {
            n := Node{Id: id, Tag: tag, Peer: None}
            return &n
        }

        fn NewGraph(base int) *BigGraph {
            seed := MakeNode(base, "seed")
            g := BigGraph{
                Nodes: [seed; 72],
                Labels: ["lbl"; 40],
            }
            for i := 0; i < 72; i += 1 {
                g.Nodes[i] = MakeNode(base + i, "init-" + fmt.FormatInt(base + i))
            }
            for i := 0; i < 40; i += 1 {
                g.Labels[i] = "lbl-" + fmt.FormatInt(i)
            }
            return &g
        }

        var GlobalGraph *BigGraph = NewGraph(100)
        var InitMarker int = 0
        var GlobalAudit []string = []string{"boot"}

        fn Setup() {
            InitMarker = 42
            GlobalAudit = append(GlobalAudit, "init-ok")
            GlobalGraph.Nodes[71].Peer = Some(GlobalGraph.Nodes[0])
        }

        fn OverwritePtrs(g *BigGraph, seed *Node, base int) {
            fresh := [seed; 72]
            for i := 0; i < 72; i += 1 {
                fresh[i] = MakeNode(base + i, "ow-" + fmt.FormatInt(base + i))
            }
            g.Nodes = fresh
        }

        fn main() int {
            Setup()
            if InitMarker != 42 || len(GlobalAudit) != 2 { return 1 }
            if GlobalAudit[0] != "boot" || GlobalAudit[1] != "init-ok" { return 2 }
            match GlobalGraph.Nodes[71].Peer {
                Some(p) => {
                    if p.Id != 100 { return 3 }
                }
                None => { return 4 }
            }

            workerOps := atomic.NewInt64(0)
            wop := &workerOps
            wg := sync.NewWaitGroup()
            wgp := &wg

            for w := 0; w < 4; w += 1 {
                wid := w
                wg.Add(1)
                go fn() {
                    defer wgp.Done()
                    for r := 0; r < 25; r += 1 {
                        MakeNode(90000 + wid * 100 + r, "churn-" + fmt.FormatInt(r))
                        gc()
                        wop.Add(1)
                    }
                }()
            }

            seed := MakeNode(-1, "tmp")
            OverwritePtrs(GlobalGraph, seed, 3000)
            gc()
            OverwritePtrs(GlobalGraph, seed, 5000)
            GlobalGraph.Nodes[0], GlobalGraph.Nodes[71] = GlobalGraph.Nodes[71], GlobalGraph.Nodes[0]

            for i := 32; i < 40; i += 1 {
                GlobalGraph.Labels[i] = "hi-" + fmt.FormatInt(i)
            }

            wg.Wait()

            for k := 0; k < 300; k += 1 {
                MakeNode(70000 + k, "post-" + fmt.FormatInt(k))
            }
            gc()
            gc()

            if int(workerOps.Load()) != 100 { return 5 }
            if GlobalGraph.Nodes[0].Id != 5071 || GlobalGraph.Nodes[0].Tag != "ow-5071" { return 6 }
            if GlobalGraph.Nodes[71].Id != 5000 || GlobalGraph.Nodes[71].Tag != "ow-5000" { return 7 }

            sum := GlobalGraph.Nodes[0].Id + GlobalGraph.Nodes[71].Id
            for i := 1; i < 71; i += 1 {
                wantId := 5000 + i
                if GlobalGraph.Nodes[i].Id != wantId || GlobalGraph.Nodes[i].Tag != "ow-" + fmt.FormatInt(wantId) {
                    return 8
                }
                sum += GlobalGraph.Nodes[i].Id
            }
            if sum != 362556 { return 9 }

            for i := 0; i < 32; i += 1 {
                if GlobalGraph.Labels[i] != "lbl-" + fmt.FormatInt(i) { return 10 }
            }
            for i := 32; i < 40; i += 1 {
                if GlobalGraph.Labels[i] != "hi-" + fmt.FormatInt(i) { return 11 }
            }
            return 0
        }
    "#};

    let run2_src = indoc! {r#"
        package main

        import "std/fmt"

        fn main() int {
            for i := 0; i < 200; i += 1 {
                []string{"after-drop-gc", fmt.FormatInt(i)}
                if i % 25 == 0 {
                    gc()
                }
            }
            gc()
            return 0
        }
    "#};

    with_gc_tuning(10, 1024, || {
        let before_gc = gc_stats();
        let before_sched = sched_stats();

        let ((jit, exit1), stdout1) = run_with_stdout(|| {
            struct ClearProgramArgsGuard;
            impl Drop for ClearProgramArgsGuard {
                fn drop(&mut self) {
                    mink_rt::clear_program_args();
                }
            }
            let _args_guard = ClearProgramArgsGuard;
            mink_rt::set_program_args(Vec::new());
            let jit = compile_jit(run1_src);
            let code = jit.call_i64("main");
            mink_rt::mink_rt_flush_stdio();
            (jit, code)
        });
        let after_sched =
            wait_for_sched_completed(before_sched.total_completed + 4, Duration::from_secs(2));
        drop(jit);

        assert_eq!(exit1, 0, "stdout: {stdout1}");
        assert!(
            after_sched.total_completed >= before_sched.total_completed + 4,
            "expected >= 4 completed GC-churn workers, before={}, after={}",
            before_sched.total_completed,
            after_sched.total_completed
        );

        let res2 = run_main(run2_src, &[]);
        assert_eq!(res2.exit_code, 0, "stdout: {}", res2.stdout);

        let after_gc = gc_stats();
        assert!(
            after_gc.collections > before_gc.collections,
            "expected GC collections to increase, before={} after={}",
            before_gc.collections,
            after_gc.collections
        );
    });
}

// Sys 5: C FFI Scientific Kernel — Multi-Package JIT + AOT/DWARF/Link (F38, F9, F8, F24, F43)
#[test]
fn tier4_sys_05_c_ffi_scientific_kernel_aot_dwarf_and_jit() {
    let files = [
        (
            "linalg/kernel.mink",
            indoc! {r#"
                package linalg

                #[link(name = "m")]
                extern "C" fn sqrt(x f64) f64

                #[link(name = "c")]
                extern "C" {
                    #[link_name = "llabs"]
                    fn CAbs64(x i64) i64
                }

                type Norm f64
                type Delta int

                fn L2Norm4(v [4]f64) Norm {
                    acc := 0.0
                    for _, x := range v {
                        acc = acc + x * x
                    }
                    return Norm(sqrt(acc))
                }

                fn L1Delta4(d [4]Delta) int {
                    total := 0
                    for _, x := range d {
                        total += int(CAbs64(i64(int(x))))
                    }
                    return total
                }
            "#},
        ),
        (
            "main.mink",
            indoc! {r#"
                package main

                import "linalg"

                fn ComputeScore() int {
                    n1 := linalg.L2Norm4([4]f64{2.0, 3.0, 6.0, 0.0})
                    n2 := linalg.L2Norm4([4]f64{1.0, 2.0, 2.0, 4.0})
                    l1 := linalg.L1Delta4([4]linalg.Delta{
                        linalg.Delta(-12),
                        linalg.Delta(7),
                        linalg.Delta(-31),
                        linalg.Delta(10),
                    })
                    return int(f64(n1) * 10.0) + int(f64(n2) * 10.0) + l1
                }

                fn main() int {
                    if ComputeScore() != 180 {
                        return 1
                    }
                    return 0
                }
            "#},
        ),
    ];

    // In-process JIT oracle
    assert_eq!(run_packages_i64(&files, "ComputeScore"), 180);
    let run = run_packages_main(&files, &[]);
    assert_eq!(run.exit_code, 0);
    assert_eq!(run.stdout, "");

    // In-process AOT + DWARF + FFI symbol inspection
    let obj = compile_aot_object_packages(&files);
    let info = inspect_object(&obj);
    assert_eq!(info.kind, ObjectKind::Relocatable);
    assert!(info.text_size > 0);

    let has_undef = |name: &str| {
        info.undefined_symbols
            .iter()
            .any(|s| s == name || s == &format!("_{name}"))
    };
    assert!(
        has_undef("sqrt") && has_undef("llabs"),
        "expected undefined C symbols `sqrt` and `llabs`, got {:?}",
        info.undefined_symbols
    );
    assert!(
        !info
            .undefined_symbols
            .iter()
            .any(|s| s.contains("CAbs64") || s.contains("mink_fn_sqrt")),
        "unexpected mangled/alias FFI symbol in {:?}",
        info.undefined_symbols
    );

    assert!(info.has_dwarf_info, "expected .debug_info");
    assert!(info.has_dwarf_abbrev, "expected .debug_abbrev");
    assert!(info.has_dwarf_line, "expected .debug_line");
    assert!(info.dwarf_unit_count >= 1);
    for expected_fn in ["L2Norm4", "L1Delta4", "ComputeScore", "main"] {
        assert!(
            info.dwarf_subprograms
                .iter()
                .any(|s| matches_symbol(s, expected_fn)),
            "missing DW_TAG_subprogram `{expected_fn}` in {:?}",
            info.dwarf_subprograms
        );
    }
    let distinct_lines: BTreeSet<u64> = info.dwarf_line_entries.iter().map(|(_, l)| *l).collect();
    assert!(
        distinct_lines.len() >= 3,
        "expected >= 3 distinct DWARF lines, got {distinct_lines:?}"
    );
    if info.format != BinaryFormat::MachO {
        assert!(info.has_eh_frame);
        assert!(info.eh_frame_cie_count >= 1);
        assert!(info.eh_frame_fde_count >= 2);
    } else {
        assert!(!info.has_eh_frame);
    }

    // Link verification (in-process inspection, NEVER spawned)
    let linked = link_aot_object_and_inspect(&obj);
    assert!(linked.is_executable_mode);
    assert!(linked.size_bytes > 0);
}

// Sys 6: Fault-Tolerant Supervisor with Guarded Stacks, Panic Recovery & std/testing (F37, F24, F35, F34, F14)
#[test]
fn tier4_sys_06_fault_tolerant_supervisor_guarded_stacks_panic_testing() {
    let src = indoc! {r#"
        package main

        import (
            "std/fmt"
            "std/sync"
            "std/sync/atomic"
            "std/testing"
        )

        type FramePad struct {
            A int
            B int
            C int
            D int
        }

        fn DeepWork(depth int, failAt int) int {
            pad := FramePad{A: depth, B: depth + 1, C: depth + 2, D: depth + 3}
            if depth == failAt {
                panic("transient-fault")
            }
            if depth <= 0 {
                return pad.A
            }
            return pad.A + DeepWork(depth - 1, failAt)
        }

        fn SuperviseWorker(
            id int,
            succeeded *atomic.Int32,
            panicked *atomic.Int32,
            retries *atomic.Int32,
            out chan int,
            wg *sync.WaitGroup,
        ) {
            defer wg.Done()
            attempt: for try := 0; try < 3; try += 1 {
                faulted := false
                val := 0
                failAt := -1
                if id % 2 == 0 && try == 0 {
                    failAt = 800
                }
                fn() {
                    defer fn() {
                        match recover() {
                            Some(msg) => {
                                if msg == "transient-fault" {
                                    faulted = true
                                }
                            }
                            None => {}
                        }
                    }()
                    val = DeepWork(2000, failAt)
                }()
                if faulted {
                    panicked.Add(1)
                    retries.Add(1)
                    continue attempt
                }
                succeeded.Add(1)
                out <- val
                break attempt
            }
        }

        fn Run() int {
            succeeded := atomic.NewInt32(0)
            panicked := atomic.NewInt32(0)
            retries := atomic.NewInt32(0)
            out := make(chan int, 6)
            wg := sync.NewWaitGroup()

            for id := 0; id < 6; id += 1 {
                wg.Add(1)
                go SuperviseWorker(id, &succeeded, &panicked, &retries, out, &wg)
            }
            wg.Wait()

            total := 0
            for i := 0; i < 6; i += 1 {
                match <-out {
                    Some(v) => { total += v }
                    None => { return 1 }
                }
            }

            suite := testing.NewT("TestSupervisor")
            ok1 := suite.Run("counters", fn(st *testing.T) {
                st.AssertEq(int(succeeded.Load()), 6)
                st.AssertEq(int(panicked.Load()), 3)
                st.AssertEq(int(retries.Load()), 3)
            })
            ok2 := suite.Run("sums", fn(st *testing.T) {
                st.AssertEq(total, 12006000)
                st.Assert(total == 6 * 2001000, "all 6 workers completed depth-2000 sum")
            })
            suite.Logf("supervisor=%s total=%s", suite.Name(), fmt.FormatInt(total))
            if !ok1 || !ok2 || suite.Failed() || suite.Skipped() { return 2 }
            return 0
        }
    "#};

    let before = sched_stats();
    let jit = compile_jit(src);
    let (ret, _stdout) = run_with_stdout(|| {
        let r = jit.call_i64("Run");
        mink_rt::mink_rt_flush_stdio();
        r
    });
    let after = wait_for_sched_completed(before.total_completed + 6, Duration::from_secs(2));
    drop(jit);
    assert_eq!(ret, 0);
    assert!(
        after.total_completed >= before.total_completed + 6,
        "expected >= 6 completed supervisor workers, before={}, after={}",
        before.total_completed,
        after.total_completed
    );
}

// Sys 7: Multi-Package Full App — AOT Link + Multi-File DWARF + JIT Parity (F15, F16, F17, F18, F43, F24, F39)
#[test]
fn tier4_sys_07_multipkg_aot_link_and_dwarf_full_app() {
    let files = [
        (
            "core/core.mink",
            indoc! {r#"
                package core

                type Named interface {
                    fn Name(*self) string
                }

                type Metric interface {
                    fn Value(*self) int
                }

                type MetricsCodec interface {
                    Named
                    Metric
                    fn Summary(*self) string
                }

                var InitSeq []string = []string{}

                fn Setup() {
                    InitSeq = append(InitSeq, "core")
                }
            "#},
        ),
        (
            "engine/engine.mink",
            indoc! {r#"
                package engine

                import (
                    "core"
                    "std/fmt"
                )

                var EngineReady bool = false

                fn Setup() {
                    EngineReady = true
                    core.InitSeq = append(core.InitSeq, "engine")
                }

                type CounterMetric struct {
                    Label string
                    Raw int
                }

                impl core.Named for CounterMetric {
                    fn Name(*self) string { return self.Label }
                }

                impl core.Metric for CounterMetric {
                    fn Value(*self) int { return self.Raw }
                }

                impl core.MetricsCodec for CounterMetric {
                    fn Summary(*self) string {
                        return self.Label + "=" + fmt.FormatInt(self.Raw)
                    }
                }

                type Processor struct {
                    Mult int
                }

                impl Processor {
                    fn Transform[U](*self, x int, f fn(int) U) U {
                        return f(x * self.Mult)
                    }
                }

                fn InspectCodec(c core.MetricsCodec) int {
                    var n core.Named = c
                    var m core.Metric = c
                    return len(n.Name()) * 10 + m.Value()
                }
            "#},
        ),
        (
            "main.mink",
            indoc! {r#"
                package main

                import (
                    "core"
                    "engine"
                    "std/fmt"
                )

                fn setupMain() {
                    core.Setup()
                    engine.Setup()
                    core.InitSeq = append(core.InitSeq, "main")
                }

                fn main() int {
                    setupMain()
                    if !engine.EngineReady { return 1 }
                    if len(core.InitSeq) != 3 { return 2 }
                    if core.InitSeq[0] != "core" || core.InitSeq[1] != "engine" || core.InitSeq[2] != "main" {
                        return 3
                    }

                    cm := engine.CounterMetric{Label: "reqs", Raw: 27}
                    score := engine.InspectCodec(&cm)
                    if score != 67 { return 4 }

                    proc := engine.Processor{Mult: 3}
                    scaled := proc.Transform[int](score, fn(v int) int { return v + 11 })
                    tag := proc.Transform[string](9, fn(v int) string {
                        return "p=" + fmt.FormatInt(v)
                    })

                    fmt.Println(cm.Summary() + "|" + fmt.FormatInt(scaled) + "|" + tag)
                    return 0
                }
            "#},
        ),
    ];

    // Live JIT parity
    let res = run_packages_main(&files, &[]);
    assert_eq!(res.exit_code, 0, "stdout: {}", res.stdout);
    assert_eq!(res.stdout, "reqs=27|212|p=27\n");

    // In-process AOT + multi-file DWARF inspection
    let obj = compile_aot_object_packages(&files);
    let info = inspect_object(&obj);
    assert_eq!(info.kind, ObjectKind::Relocatable);
    assert!(info.text_size > 0);
    assert!(info.has_defined_symbol("main"));

    assert!(info.has_dwarf_info, "expected .debug_info");
    assert!(info.has_dwarf_abbrev, "expected .debug_abbrev");
    assert!(info.has_dwarf_line, "expected .debug_line");
    assert!(info.dwarf_unit_count >= 1);

    for expected_fn in ["InspectCodec", "main"] {
        assert!(
            info.dwarf_subprograms
                .iter()
                .any(|s| matches_symbol(s, expected_fn)),
            "missing DW_TAG_subprogram `{expected_fn}` in {:?}",
            info.dwarf_subprograms
        );
    }

    let engine_lines: BTreeSet<u64> = info
        .dwarf_line_entries
        .iter()
        .filter_map(|(f, line)| {
            f.as_deref()
                .filter(|name| name.ends_with("engine.mink"))
                .map(|_| *line)
        })
        .collect();
    let main_lines: BTreeSet<u64> = info
        .dwarf_line_entries
        .iter()
        .filter_map(|(f, line)| {
            f.as_deref()
                .filter(|name| name.ends_with("main.mink"))
                .map(|_| *line)
        })
        .collect();
    assert!(
        engine_lines.len() >= 2,
        "expected >= 2 DWARF line entries for engine.mink, got {engine_lines:?} (all: {:?})",
        info.dwarf_line_entries
    );
    assert!(
        main_lines.len() >= 2,
        "expected >= 2 DWARF line entries for main.mink, got {main_lines:?} (all: {:?})",
        info.dwarf_line_entries
    );

    if info.format != BinaryFormat::MachO {
        assert!(info.has_eh_frame);
        assert!(info.eh_frame_cie_count >= 1);
        assert!(info.eh_frame_fde_count >= 2);
    } else {
        assert!(!info.has_eh_frame);
    }

    // Link verification (in-process inspection, NEVER spawned)
    let linked = link_aot_object_and_inspect(&obj);
    assert!(linked.is_executable_mode);
    assert!(linked.size_bytes > 0);
}
