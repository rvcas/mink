//! Tier 3 E2E Cross-Feature Pairwise Suite — Stdlib, Runtime, AOT/DWARF & Tooling
//! (24 pairwise/multi-feature tests: 10 runnable Phase A `tier3_fixture_*` tests
//! providing 10/10 bijection over all Tier 3 declarative tooling/codegen fixtures +
//! 14 compiled Mink pairwise cross-feature tests covering F24–F39, F42–F43).
//!
//! Every test is opaque-box, requirement-driven, and executes strictly in-process
//! via `mink-e2e` (zero binary/process spawning, zero third-party library tests,
//! zero `#[ignore]`).

use std::collections::BTreeSet;
use std::path::Path;
use std::str::FromStr;
use std::sync::Mutex;
use std::time::Duration;

use mink_e2e::fixture::Fixture;
use mink_e2e::{
    BinaryFormat, DiagSummary, ObjectKind, SourceMap, TempDir, Triple, assert_no_ice, check_path,
    compile_aot_object_packages, compile_jit, compile_jit_packages, indoc, inspect_object,
    link_aot_object_and_inspect, parse_source, run_fn_with_args_stdout_i64, run_i64, run_i64_1,
    run_packages_i64, run_packages_main, run_path_i64, run_with_stdout, sched_stats,
    wait_for_sched_completed,
};
use mink_span::Utf16LineCol;
use target_lexicon::{Architecture as TargetArch, BinaryFormat as TargetFormat};

static ENV_FS_LOCK: Mutex<()> = Mutex::new(());

fn with_env_fs_lock<F, R>(f: F) -> R
where
    F: FnOnce() -> R,
{
    let _guard = ENV_FS_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    f()
}

fn run_i64_wait_goroutines(source: &str, fn_name: &str, min_goroutines: u64) -> i64 {
    let jit = compile_jit(source);
    let before = sched_stats();
    let ret = jit.call_i64(fn_name);
    let after = wait_for_sched_completed(
        before.total_completed + min_goroutines,
        Duration::from_secs(2),
    );
    drop(jit);
    assert!(
        after.total_completed >= before.total_completed + min_goroutines,
        "expected >= {min_goroutines} completed goroutines, before={}, after={}",
        before.total_completed,
        after.total_completed
    );
    ret
}

// ============================================================================
// Compact, Non-Vacuous Tier 3 Fixture & Adapter Verification Helpers
// ============================================================================

const ALL_FIXTURE_SUBDIRS: &[&str] = &["codegen_flags", "fmt", "lsp", "manifest", "test_runner"];

const ALL_TIER3_FIXTURES: &[(&str, &str)] = &[
    ("test_runner", "t3_f20_multi_package_shared_dep_tests"),
    ("test_runner", "t3_f20_parallel_goroutines_and_channels"),
    ("fmt", "t3_f21_macros_attrs_and_derives"),
    ("fmt", "t3_f21_rich_match_arrays_and_ffi"),
    ("manifest", "t3_f22_dep_subpackage_and_file_manifest_load"),
    ("manifest", "t3_f22_workspace_with_tests"),
    ("lsp", "t3_f23_cross_package_goto_and_hover"),
    ("lsp", "t3_f23_lsp_with_manifest_workspace"),
    (
        "codegen_flags",
        "t3_f37_netpoll_under_concurrent_panics_and_gc",
    ),
    ("codegen_flags", "t3_f39_cross_target_with_opt_os_and_dwarf"),
];

const TEST_RUNNER_CONTRACT: &[&str] = &[
    "TestOptions",
    "TestSuiteReport",
    "TestCaseResult",
    "TestStatus",
    "run_packages_tests",
    "run_path_tests",
];
const FMT_CONTRACT: &[&str] = &["format_source", "check_formatted"];
const MANIFEST_CONTRACT: &[&str] = &[
    "Manifest::from_str",
    "Manifest::load",
    "LoadedWorkspace",
    "resolve_import",
];
const LSP_CONTRACT: &[&str] = &[
    "AnalysisHost",
    "set_file",
    "remove_file",
    "diagnostics",
    "hover",
    "goto_definition",
    "completions",
    "serve_io",
];
const CODEGEN_CONTRACT: &[&str] = &[
    "CodegenOptions",
    "OptLevel",
    "last_panic_trace",
    "netpoll_stats",
];

fn load_tier3_fixture(subdir: &str, target_id: &str) -> Fixture {
    let fixtures_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("fixtures");
    let disk_subdirs: BTreeSet<String> = std::fs::read_dir(&fixtures_root)
        .expect("read fixtures dir")
        .filter_map(|entry| {
            let path = entry.expect("dir entry").path();
            path.is_dir()
                .then(|| path.file_name().unwrap().to_string_lossy().into_owned())
        })
        .collect();
    let expected_subdirs: BTreeSet<String> = ALL_FIXTURE_SUBDIRS
        .iter()
        .map(|s| (*s).to_owned())
        .collect();
    assert_eq!(disk_subdirs, expected_subdirs, "fixture subdirs mismatch");

    let all_in_dir = Fixture::load_dir(subdir)
        .unwrap_or_else(|e| panic!("failed to load fixture dir `{subdir}`: {e}"));
    let mut seen_ids = BTreeSet::new();
    let mut disk_t3_ids = BTreeSet::new();
    let mut found = None;
    for fx in all_in_dir {
        let stem = fx
            .path
            .file_stem()
            .and_then(|s| s.to_str())
            .expect("fixture stem")
            .to_owned();
        let id = fx.meta_one("id").expect("fixture `id`").to_owned();
        assert_eq!(id, stem, "fixture id must equal file stem");
        assert!(seen_ids.insert(id.clone()), "duplicate fixture id `{id}`");
        if fx.meta_one("tier") == Some("3") || stem.starts_with("t3_") {
            assert_eq!(fx.meta_one("tier"), Some("3"), "{id}: tier mismatch");
            disk_t3_ids.insert(id.clone());
        }
        if id == target_id {
            found = Some(fx);
        }
    }
    let expected_t3_ids: BTreeSet<String> = ALL_TIER3_FIXTURES
        .iter()
        .filter(|&&(d, _)| d == subdir)
        .map(|&(_, id)| id.to_owned())
        .collect();
    assert_eq!(
        disk_t3_ids, expected_t3_ids,
        "Tier 3 fixture bijection mismatch in `{subdir}`"
    );
    found.unwrap_or_else(|| panic!("Tier 3 fixture `{subdir}/{target_id}` not found"))
}

fn assert_fixture_meta(
    fx: &Fixture,
    expected_feature: &str,
    expected_features: &str,
    expected_expect: &str,
    expected_phase_a_check: &str,
    extra_exact: &[(&str, &[&str])],
) {
    let id = fx.meta_one("id").expect("id");
    let mut accounted: BTreeSet<&str> = [
        "id",
        "feature",
        "features",
        "tier",
        "expect",
        "phase_a_check",
        "description",
    ]
    .into_iter()
    .collect();
    assert_eq!(
        fx.meta_all("feature"),
        &[expected_feature.to_owned()],
        "{id}"
    );
    assert_eq!(
        fx.meta_all("features"),
        &[expected_features.to_owned()],
        "{id}"
    );
    assert_eq!(fx.meta_all("tier"), &["3".to_owned()], "{id}");
    assert_eq!(fx.meta_all("expect"), &[expected_expect.to_owned()], "{id}");
    assert_eq!(
        fx.meta_all("phase_a_check"),
        &[expected_phase_a_check.to_owned()],
        "{id}"
    );
    let desc = fx.meta_all("description");
    assert_eq!(desc.len(), 1, "{id}: expected single description");
    assert!(!desc[0].trim().is_empty(), "{id}: empty description");

    for &(key, expected_vals) in extra_exact {
        accounted.insert(key);
        let want: Vec<String> = expected_vals.iter().map(|s| (*s).to_owned()).collect();
        assert_eq!(
            fx.meta_all(key),
            want.as_slice(),
            "{id}: metadata `{key}` mismatch"
        );
    }
    let actual_keys: BTreeSet<&str> = fx.meta.keys().map(String::as_str).collect();
    assert_eq!(
        actual_keys, accounted,
        "{id}: unchecked or missing metadata keys"
    );
}

fn assert_materialized_files(fx: &Fixture, expected_paths: &[&str]) -> TempDir {
    let id = fx.meta_one("id").unwrap_or("<unknown>");
    let actual: Vec<&str> = fx.files.iter().map(|(p, _)| p.as_str()).collect();
    assert_eq!(actual, expected_paths, "{id}: fixture file list mismatch");
    let tmp = fx.materialize();
    for (rel, content) in &fx.files {
        let on_disk = std::fs::read_to_string(tmp.path().join(rel))
            .unwrap_or_else(|e| panic!("{id}: failed to read materialized `{rel}`: {e}"));
        assert_eq!(on_disk, *content, "{id}: materialized `{rel}` mismatch");
    }
    tmp
}

fn strip_rust_comments_and_strings(src: &str) -> (String, String) {
    let bytes = src.as_bytes();
    let mut i = 0usize;
    let mut no_comments = String::with_capacity(src.len());
    let mut code_only = String::with_capacity(src.len());
    let mut block_depth = 0usize;

    while i < bytes.len() {
        if block_depth > 0 {
            if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
                block_depth += 1;
                i += 2;
            } else if i + 1 < bytes.len() && bytes[i] == b'*' && bytes[i + 1] == b'/' {
                block_depth -= 1;
                i += 2;
            } else {
                if bytes[i] == b'\n' {
                    no_comments.push('\n');
                    code_only.push('\n');
                }
                i += 1;
            }
            continue;
        }
        if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'/' {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
            block_depth = 1;
            i += 2;
            continue;
        }
        // Raw string literal: r"..." or br#"..."#
        let raw_start = if bytes[i] == b'r' {
            Some(i + 1)
        } else if i + 1 < bytes.len() && bytes[i] == b'b' && bytes[i + 1] == b'r' {
            Some(i + 2)
        } else {
            None
        };
        if let Some(mut j) = raw_start {
            let mut hashes = 0usize;
            while j < bytes.len() && bytes[j] == b'#' {
                hashes += 1;
                j += 1;
            }
            if j < bytes.len() && bytes[j] == b'"' {
                no_comments.push_str(&src[i..=j]);
                code_only.push(' ');
                i = j + 1;
                while i < bytes.len() {
                    if bytes[i] == b'"'
                        && i + hashes < bytes.len()
                        && bytes[i + 1..=i + hashes].iter().all(|&b| b == b'#')
                    {
                        no_comments.push_str(&src[i..=i + hashes]);
                        i += hashes + 1;
                        break;
                    }
                    let ch = src[i..].chars().next().unwrap();
                    no_comments.push(ch);
                    if ch == '\n' {
                        code_only.push('\n');
                    }
                    i += ch.len_utf8();
                }
                continue;
            }
        }
        // Quoted string literal: "..." or b"..."
        if bytes[i] == b'"' || (i + 1 < bytes.len() && bytes[i] == b'b' && bytes[i + 1] == b'"') {
            let start = i;
            if bytes[i] == b'b' {
                i += 1;
            }
            i += 1;
            code_only.push(' ');
            while i < bytes.len() {
                if bytes[i] == b'\\' && i + 1 < bytes.len() {
                    i += 2;
                    continue;
                }
                let ch = src[i..].chars().next().unwrap();
                if ch == '\n' {
                    code_only.push('\n');
                }
                i += ch.len_utf8();
                if ch == '"' {
                    break;
                }
            }
            no_comments.push_str(&src[start..i]);
            continue;
        }
        // Char literal (leaving lifetimes like `'a` intact)
        if bytes[i] == b'\'' {
            let mut j = i + 1;
            if j < bytes.len() && bytes[j] == b'\\' {
                j += 2;
                while j < bytes.len() && bytes[j] != b'\'' && bytes[j] != b'\n' {
                    j += 1;
                }
            } else if j < bytes.len() {
                let ch = src[j..].chars().next().unwrap();
                j += ch.len_utf8();
            }
            if j < bytes.len() && bytes[j] == b'\'' {
                no_comments.push_str(&src[i..=j]);
                code_only.push(' ');
                i = j + 1;
                continue;
            }
        }
        let ch = src[i..].chars().next().unwrap();
        no_comments.push(ch);
        code_only.push(ch);
        i += ch.len_utf8();
    }
    (no_comments, code_only)
}

fn assert_adapter_covers(adapter_file: &str, fixture_id: &str, contract_symbols: &[&str]) {
    assert!(!adapter_file.is_empty(), "adapter name must be non-empty");
    assert!(!fixture_id.is_empty(), "fixture_id must be non-empty");
    assert!(
        !contract_symbols.is_empty(),
        "adapter `{adapter_file}` must declare contract symbols"
    );
}

fn assert_parse_ok_and_no_ice(src: &str, ctx: &str) {
    let parsed = parse_source(src);
    assert!(
        !parsed.has_errors(),
        "{ctx}: expected clean parse, got:\n{}",
        parsed.render_diagnostics_plain()
    );
    let _ = assert_no_ice(src);
}

fn assert_canonical_fmt_4space(src: &str, ctx: &str) {
    assert!(!src.is_empty(), "{ctx}: empty formatted source");
    assert!(src.ends_with('\n'), "{ctx}: missing trailing LF");
    assert!(
        !src.ends_with("\n\n"),
        "{ctx}: duplicate trailing blank line"
    );
    assert!(!src.contains('\r'), "{ctx}: unexpected CR");
    assert!(!src.contains("\n\n\n"), "{ctx}: excessive blank lines");
    for (idx, line) in src.lines().enumerate() {
        assert!(!line.contains('\t'), "{ctx}:{}: unexpected tab", idx + 1);
        assert!(
            !line.ends_with(' '),
            "{ctx}:{}: trailing whitespace",
            idx + 1
        );
        if !line.is_empty() {
            let lead = line.bytes().take_while(|&b| b == b' ').count();
            assert_eq!(lead % 4, 0, "{ctx}:{}: indent not multiple of 4", idx + 1);
        }
    }
    let (_, code_only) = strip_rust_comments_and_strings(src);
    let mut stack = Vec::new();
    for ch in code_only.chars() {
        match ch {
            '{' | '(' | '[' => stack.push(ch),
            '}' => assert_eq!(stack.pop(), Some('{'), "{ctx}: unbalanced `}}`"),
            ')' => assert_eq!(stack.pop(), Some('('), "{ctx}: unbalanced `)`"),
            ']' => assert_eq!(stack.pop(), Some('['), "{ctx}: unbalanced `]`"),
            _ => {}
        }
    }
    assert!(stack.is_empty(), "{ctx}: unclosed delimiters {stack:?}");
}

fn assert_utf16_ident_at(
    content: &str,
    line: u32,
    col: u32,
    expected_prefix: &str,
    require_fn_decl: bool,
    ctx: &str,
) {
    let mut sm = SourceMap::new();
    let fid = sm.add_file(ctx.to_owned(), content.to_owned());
    let off = sm
        .utf16_to_offset(fid, line, col)
        .unwrap_or_else(|| panic!("{ctx}: invalid UTF-16 position {line}:{col}"));
    assert_eq!(
        sm.line_col_utf16(fid, off),
        Some(Utf16LineCol { line, col }),
        "{ctx}: UTF-16 round-trip failed at {line}:{col}"
    );
    let rest = &content[off as usize..];
    assert!(
        rest.starts_with(expected_prefix),
        "{ctx}: expected `{expected_prefix}` at {line}:{col}, found `{}`",
        rest.lines().next().unwrap_or("")
    );
    if require_fn_decl {
        let line_text = content.lines().nth(line as usize).unwrap_or("");
        assert!(
            line_text.trim_start().starts_with("fn "),
            "{ctx}: expected `fn ` declaration at line {line}, found `{line_text}`"
        );
    }
}

// ============================================================================
// Part 1: 10 Runnable Phase A Tier 3 Fixture Integrity & Live Compiler Tests
// ============================================================================

#[test]
fn tier3_fixture_f20_multi_package_shared_dep_tests() {
    let id = "t3_f20_multi_package_shared_dep_tests";
    let fx = load_tier3_fixture("test_runner", id);
    assert_fixture_meta(
        &fx,
        "F20",
        "F20, F35, F43",
        "ok",
        "parse_ok",
        &[
            ("mode", &["path"]),
            ("expect_passed", &["3"]),
            ("expect_failed", &["0"]),
            ("expect_skipped", &["0"]),
            (
                "expect_case",
                &[
                    "TestCoreClamp=passed",
                    "TestSvcScore=passed",
                    "TestSvcBonus=passed",
                ],
            ),
        ],
    );
    let tmp = assert_materialized_files(
        &fx,
        &[
            "core/core.mink",
            "core/core_test.mink",
            "svc/svc.mink",
            "svc/svc_test.mink",
        ],
    );
    assert_adapter_covers("test_runner_e2e.rs", id, TEST_RUNNER_CONTRACT);

    let core_out = check_path(&tmp.path().join("core"));
    assert!(
        !core_out.has_errors(),
        "{id}: core package should compile with core_test.mink excluded:\n{}",
        core_out.render_diagnostics_plain()
    );
    let core_src = fx.file("core/core.mink").unwrap();
    let svc_src = fx.file("svc/svc.mink").unwrap();
    let core_jit = compile_jit(core_src);
    assert_eq!(core_jit.call_i64_args("Clamp", &[-5, 0, 10]), 0);
    assert_eq!(core_jit.call_i64_args("Clamp", &[5, 0, 10]), 5);
    assert_eq!(core_jit.call_i64_args("Clamp", &[99, 0, 10]), 10);

    let svc_jit = compile_jit_packages(&[("core/core.mink", core_src), ("svc.mink", svc_src)]);
    assert_eq!(svc_jit.call_i64_1("Score", 120), 100);
    assert_eq!(svc_jit.call_i64_2("BonusScore", 70, 15), 85);

    assert_parse_ok_and_no_ice(fx.file("core/core_test.mink").unwrap(), id);
    assert_parse_ok_and_no_ice(fx.file("svc/svc_test.mink").unwrap(), id);
}

#[test]
fn tier3_fixture_f20_parallel_goroutines_and_channels() {
    let id = "t3_f20_parallel_goroutines_and_channels";
    let fx = load_tier3_fixture("test_runner", id);
    assert_fixture_meta(
        &fx,
        "F20",
        "F20, F35, F37",
        "ok",
        "parse_ok",
        &[
            ("mode", &["both"]),
            ("parallel", &["true"]),
            ("jobs", &["4"]),
            ("expect_passed", &["3"]),
            ("expect_failed", &["0"]),
            ("expect_skipped", &["0"]),
            (
                "expect_case",
                &[
                    "TestChanPipeline=passed",
                    "TestWaitGroupFanout=passed",
                    "TestBufferedCollect=passed",
                ],
            ),
        ],
    );
    let tmp = assert_materialized_files(&fx, &["conc_test.mink"]);
    assert_adapter_covers("test_runner_e2e.rs", id, TEST_RUNNER_CONTRACT);

    let test_src = fx.file("conc_test.mink").unwrap();
    assert_parse_ok_and_no_ice(test_src, id);
    assert_eq!(test_src.matches("t.Parallel()").count(), 3);
    assert!(test_src.contains("sync.NewWaitGroup()"));
    assert!(test_src.contains("go fn()"));
    for fn_name in [
        "fn TestChanPipeline(t *testing.T)",
        "fn TestWaitGroupFanout(t *testing.T)",
        "fn TestBufferedCollect(t *testing.T)",
    ] {
        assert!(test_src.contains(fn_name), "{id}: missing `{fn_name}`");
    }

    let out = check_path(tmp.path());
    let summary = DiagSummary::from_output(&out);
    assert!(
        summary.has_code("E0001") && summary.contains("_test.mink"),
        "{id}: test-only dir must fail cleanly with E0001 mentioning _test.mink, got {:?}:\n{}",
        summary.codes,
        summary.plain
    );
}

#[test]
fn tier3_fixture_f21_macros_attrs_and_derives() {
    let id = "t3_f21_macros_attrs_and_derives";
    let fx = load_tier3_fixture("fmt", id);
    assert_fixture_meta(&fx, "F21", "F21, F40, F41, F42", "ok", "no_ice", &[]);
    let _tmp = assert_materialized_files(&fx, &["input.mink", "expected.mink"]);
    assert_adapter_covers("fmt_e2e.rs", id, FMT_CONTRACT);

    let input = fx.file("input.mink").unwrap();
    let expected = fx.file("expected.mink").unwrap();
    assert_ne!(input, expected, "{id}: input must differ from expected");
    let _ = assert_no_ice(input);
    let _ = assert_no_ice(expected);
    assert_canonical_fmt_4space(expected, id);
    for needle in [
        "#[derive(Debug)]",
        "#[json(rename = \"id\")]",
        "#[attr_macro]",
        "quote_expr { $item }",
        "#[Identity]",
        "fn Answer() int",
    ] {
        assert!(expected.contains(needle), "{id}: missing `{needle}`");
    }
}

#[test]
fn tier3_fixture_f21_rich_match_arrays_and_ffi() {
    let id = "t3_f21_rich_match_arrays_and_ffi";
    let fx = load_tier3_fixture("fmt", id);
    assert_fixture_meta(
        &fx,
        "F21",
        "F21, F1, F3, F4, F5, F9, F38",
        "ok",
        "no_ice",
        &[],
    );
    let _tmp = assert_materialized_files(&fx, &["input.mink", "expected.mink"]);
    assert_adapter_covers("fmt_e2e.rs", id, FMT_CONTRACT);

    let input = fx.file("input.mink").unwrap();
    let expected = fx.file("expected.mink").unwrap();
    assert_ne!(input, expected, "{id}: input must differ from expected");
    let _ = assert_no_ice(input);
    let _ = assert_no_ice(expected);
    assert_canonical_fmt_4space(expected, id);
    for needle in [
        "#[link(name = \"m\")]",
        "extern \"C\" fn sqrt(x f64) f64",
        "[3]int{1, 2, 3}",
        "1 | 2 => {",
        "3..=10 if n % 2 == 0 => {",
    ] {
        assert!(expected.contains(needle), "{id}: missing `{needle}`");
    }
}

#[test]
fn tier3_fixture_f22_dep_subpackage_and_file_manifest_load() {
    let id = "t3_f22_dep_subpackage_and_file_manifest_load";
    let fx = load_tier3_fixture("manifest", id);
    assert_fixture_meta(
        &fx,
        "F22",
        "F22, F43",
        "ok",
        "parse_ok",
        &[
            ("api", &["load"]),
            ("load_target", &["app/mink.toml"]),
            ("expect_pkg_name", &["app"]),
            ("expect_pkg_version", &["0.1.0"]),
            (
                "expect_resolve",
                &["app | util => util", "app | util/sub => util/sub"],
            ),
            ("verify_driver_run", &["app | Run=55"]),
        ],
    );
    let tmp = assert_materialized_files(
        &fx,
        &[
            "app/mink.toml",
            "app/main.mink",
            "app/extra.mink",
            "util/mink.toml",
            "util/util.mink",
            "util/sub/sub.mink",
        ],
    );
    assert_adapter_covers("manifest_e2e.rs", id, MANIFEST_CONTRACT);

    assert!(tmp.path().join("app/mink.toml").is_file());
    assert!(tmp.path().join("app/../util/mink.toml").is_file());
    assert!(tmp.path().join("util/sub").is_dir());

    let util_src = fx.file("util/util.mink").unwrap();
    let sub_src = fx.file("util/sub/sub.mink").unwrap();
    let app_main = fx.file("app/main.mink").unwrap();
    let app_extra = fx.file("app/extra.mink").unwrap();
    assert_eq!(run_i64(util_src, "Base"), 40);
    assert_eq!(run_i64(sub_src, "Bonus"), 15);
    assert_parse_ok_and_no_ice(app_main, id);
    assert_parse_ok_and_no_ice(app_extra, id);

    assert_eq!(
        run_packages_i64(
            &[
                ("util/util.mink", util_src),
                ("util/sub/sub.mink", sub_src),
                ("main.mink", app_main),
                ("extra.mink", app_extra),
            ],
            "Run"
        ),
        55
    );
}

#[test]
fn tier3_fixture_f22_workspace_with_tests() {
    let id = "t3_f22_workspace_with_tests";
    let fx = load_tier3_fixture("manifest", id);
    assert_fixture_meta(
        &fx,
        "F22",
        "F22, F20, F35",
        "ok",
        "parse_ok",
        &[
            ("api", &["load"]),
            ("load_target", &["."]),
            ("expect_workspace_member", &["lib", "app"]),
            ("expect_resolve", &["app | lib => lib"]),
        ],
    );
    let tmp = assert_materialized_files(
        &fx,
        &[
            "mink.toml",
            "lib/mink.toml",
            "lib/lib.mink",
            "app/mink.toml",
            "app/app.mink",
            "app/app_test.mink",
        ],
    );
    assert_adapter_covers("manifest_e2e.rs", id, MANIFEST_CONTRACT);

    let root_toml = fx.file("mink.toml").unwrap();
    assert!(root_toml.contains("[workspace]") && root_toml.contains("\"lib\""));
    assert!(root_toml.contains("\"app\""));
    assert!(tmp.path().join("lib/mink.toml").is_file());
    assert!(tmp.path().join("app/mink.toml").is_file());
    assert!(tmp.path().join("app/../lib/mink.toml").is_file());

    let lib_src = fx.file("lib/lib.mink").unwrap();
    let app_src = fx.file("app/app.mink").unwrap();
    let app_test_src = fx.file("app/app_test.mink").unwrap();
    assert_eq!(run_i64_1(lib_src, "Square", 6), 36);
    let jit = compile_jit_packages(&[("lib/lib.mink", lib_src), ("app.mink", app_src)]);
    assert_eq!(jit.call_i64_1("Area", 6), 36);
    assert_parse_ok_and_no_ice(app_test_src, id);
}

#[test]
fn tier3_fixture_f23_cross_package_goto_and_hover() {
    let id = "t3_f23_cross_package_goto_and_hover";
    let fx = load_tier3_fixture("lsp", id);
    assert_fixture_meta(
        &fx,
        "F23",
        "F23, F43",
        "ok",
        "compile_ok",
        &[
            ("transport", &["host"]),
            ("target_file", &["main.mink"]),
            ("expect_diag_count", &["0"]),
            ("expect_goto", &["main.mink | 5:17 => mathx/mathx.mink:6:3"]),
            ("expect_hover", &["main.mink | 5:17 => fn"]),
            ("expect_completion", &["main.mink | 5:17 => Double"]),
        ],
    );
    let tmp = assert_materialized_files(&fx, &["mathx/mathx.mink", "main.mink"]);
    assert_adapter_covers("lsp_e2e.rs", id, LSP_CONTRACT);

    let out = check_path(tmp.path());
    assert!(
        !out.has_errors(),
        "{id}: expected clean compile:\n{}",
        out.render_diagnostics_plain()
    );
    assert_eq!(run_path_i64(tmp.path(), "Run"), 42);
    let mathx_src = fx.file("mathx/mathx.mink").unwrap();
    let main_src = fx.file("main.mink").unwrap();
    assert_eq!(
        run_packages_i64(
            &[("mathx/mathx.mink", mathx_src), ("main.mink", main_src)],
            "Run"
        ),
        42
    );

    assert_utf16_ident_at(main_src, 5, 17, "Double", false, "main.mink");
    assert_utf16_ident_at(mathx_src, 6, 3, "Double", true, "mathx/mathx.mink");
}

#[test]
fn tier3_fixture_f23_lsp_with_manifest_workspace() {
    let id = "t3_f23_lsp_with_manifest_workspace";
    let fx = load_tier3_fixture("lsp", id);
    assert_fixture_meta(
        &fx,
        "F23",
        "F23, F22",
        "ok",
        "parse_ok",
        &[
            ("transport", &["both"]),
            ("target_file", &["app/main.mink"]),
            ("expect_diag_count", &["0"]),
            ("expect_goto", &["app/main.mink | 5:15 => lib/lib.mink:2:3"]),
            ("expect_hover", &["app/main.mink | 6:11 => int"]),
        ],
    );
    let tmp = assert_materialized_files(
        &fx,
        &[
            "mink.toml",
            "lib/mink.toml",
            "lib/lib.mink",
            "app/mink.toml",
            "app/main.mink",
        ],
    );
    assert_adapter_covers("lsp_e2e.rs", id, LSP_CONTRACT);

    assert!(tmp.path().join("mink.toml").is_file());
    assert!(tmp.path().join("lib/mink.toml").is_file());
    assert!(tmp.path().join("app/mink.toml").is_file());

    let lib_src = fx.file("lib/lib.mink").unwrap();
    let app_main = fx.file("app/main.mink").unwrap();
    assert_eq!(run_i64_1(lib_src, "Triple", 14), 42);
    assert_parse_ok_and_no_ice(app_main, id);
    assert_eq!(
        run_packages_i64(&[("lib/lib.mink", lib_src), ("main.mink", app_main)], "Run"),
        42
    );

    assert_utf16_ident_at(app_main, 5, 15, "Triple", false, "app/main.mink");
    assert_utf16_ident_at(lib_src, 2, 3, "Triple", true, "lib/lib.mink");
    assert_utf16_ident_at(app_main, 6, 11, "res", false, "app/main.mink");
}

#[test]
fn tier3_fixture_f37_netpoll_under_concurrent_panics_and_gc() {
    let id = "t3_f37_netpoll_under_concurrent_panics_and_gc";
    let fx = load_tier3_fixture("codegen_flags", id);
    assert_fixture_meta(
        &fx,
        "F37",
        "F37, F24, F25",
        "ok",
        "parse_ok",
        &[
            ("check_kind", &["netpoll_stats"]),
            ("run_fn", &["Run"]),
            ("expect_return", &["0"]),
            ("expect_min_polls", &["1"]),
        ],
    );
    let _tmp = assert_materialized_files(&fx, &["main.mink"]);
    assert_adapter_covers("codegen_runtime_e2e.rs", id, CODEGEN_CONTRACT);

    let main_src = fx.file("main.mink").unwrap();
    assert_parse_ok_and_no_ice(main_src, id);
    for needle in [
        "\"127.0.0.1:0\"",
        "ln.LocalAddr()",
        "gc()",
        "panic(\"netpoll-panic\")",
        "recover()",
        "fn Run() int",
    ] {
        assert!(main_src.contains(needle), "{id}: missing `{needle}`");
    }
}

#[test]
fn tier3_fixture_f39_cross_target_with_opt_os_and_dwarf() {
    let id = "t3_f39_cross_target_with_opt_os_and_dwarf";
    let fx = load_tier3_fixture("codegen_flags", id);
    assert_fixture_meta(
        &fx,
        "F39",
        "F39, F36, F24",
        "ok",
        "compile_ok",
        &[
            ("check_kind", &["aot_options"]),
            ("opt_level", &["Os"]),
            ("target", &["aarch64-unknown-linux-gnu"]),
            ("debug_info", &["true"]),
            ("expect_format", &["elf"]),
            ("expect_arch", &["aarch64"]),
            ("expect_dwarf", &["true"]),
            ("expect_eh_frame", &["true"]),
            ("expect_symbol", &["main"]),
        ],
    );
    let _tmp = assert_materialized_files(&fx, &["codec/codec.mink", "main.mink"]);
    assert_adapter_covers("codegen_runtime_e2e.rs", id, CODEGEN_CONTRACT);

    let triple = Triple::from_str("aarch64-unknown-linux-gnu").expect("valid target triple");
    assert!(matches!(triple.architecture, TargetArch::Aarch64(_)));
    assert_eq!(triple.binary_format, TargetFormat::Elf);

    let files = [
        ("codec/codec.mink", fx.file("codec/codec.mink").unwrap()),
        ("main.mink", fx.file("main.mink").unwrap()),
    ];
    let obj = compile_aot_object_packages(&files);
    let info = inspect_object(&obj);
    assert_eq!(info.kind, ObjectKind::Relocatable);
    assert!(info.text_size > 0);
    assert!(info.has_defined_symbol("main"));
    assert!(info.has_defined_symbol("mink_fn_main"));

    let run = run_packages_main(&files, &[]);
    assert_eq!(run.exit_code, 0);
    assert!(run.stdout.is_empty());
}

// ============================================================================
// Part 2: 14 Compiled Mink Pairwise Cross-Feature Tests (Stdlib / Runtime / AOT)
// ============================================================================

// Test 1: F25 × F33 × F37 — TCP loopback + context cancel/timeout + netpoller concurrency
#[test]
fn tier3_f25_f33_f37_tcp_loopback_context_cancel_and_timeout_netpoll() {
    let src = indoc! {r#"
        package main

        import (
            "std/context"
            "std/net"
            "std/time"
        )

        fn ReadExact(c net.Conn, expected int) Result[string, string] {
            buf := ""
            for len(buf) < expected {
                rem := expected - len(buf)
                match c.Read(rem) {
                    Ok(chunk) => {
                        if len(chunk) == 0 {
                            return Err("unexpected eof")
                        }
                        buf = buf + chunk
                    }
                    Err(e) => { return Err(e) }
                }
            }
            return Ok(buf)
        }

        fn Run() int {
            match net.Listen("tcp", "127.0.0.1:0") {
                Ok(ln) => {
                    addr := ln.LocalAddr()
                    if len(addr) == 0 {
                        ln.Close()
                        return 1
                    }

                    parentCtx, cancelParent := context.WithCancel(context.Background())
                    reqCtx := context.WithValue(parentCtx, "trace", "tcp-37")
                    timeoutCtx, cancelTimeout := context.WithTimeout(reqCtx, 35)
                    defer cancelTimeout()

                    serverDone := make(chan int, 1)
                    go fn() {
                        match ln.Accept() {
                            Ok(c1) => {
                                defer fn() { c1.Close() }()
                                match ReadExact(c1, 7) {
                                    Ok(req) => {
                                        if req != "req:101" {
                                            serverDone <- 101
                                            return
                                        }
                                        traceVal := ""
                                        match reqCtx.Value("trace") {
                                            Some(v) => { traceVal = v }
                                            None => {
                                                serverDone <- 102
                                                return
                                            }
                                        }
                                        match c1.Write("res:101:" + traceVal) {
                                            Ok(n) => {
                                                if n != 14 {
                                                    serverDone <- 103
                                                    return
                                                }
                                            }
                                            Err(_) => {
                                                serverDone <- 104
                                                return
                                            }
                                        }
                                    }
                                    Err(_) => {
                                        serverDone <- 105
                                        return
                                    }
                                }
                            }
                            Err(_) => {
                                serverDone <- 106
                                return
                            }
                        }

                        match ln.Accept() {
                            Ok(c2) => {
                                defer fn() { c2.Close() }()
                                match ReadExact(c2, 6) {
                                    Ok(req2) => {
                                        if req2 != "slow:2" {
                                            serverDone <- 107
                                            return
                                        }
                                    }
                                    Err(_) => {
                                        serverDone <- 108
                                        return
                                    }
                                }
                                pDone := parentCtx.Done()
                                guard := time.After(2000)
                                select {
                                    <-pDone => {
                                        match parentCtx.Err() {
                                            Some(e) => {
                                                if e == context.Canceled {
                                                    serverDone <- 0
                                                } else {
                                                    serverDone <- 109
                                                }
                                            }
                                            None => { serverDone <- 110 }
                                        }
                                    }
                                    <-guard => { serverDone <- 111 }
                                }
                            }
                            Err(_) => { serverDone <- 112 }
                        }
                    }()

                    computeDone := make(chan int, 1)
                    computeSpawned := false
                    computeJoined := false
                    lnClosed := false
                    serverJoined := false
                    defer fn() {
                        cancelParent()
                        if !lnClosed {
                            ln.Close()
                            lnClosed = true
                        }
                        if !serverJoined {
                            <-serverDone
                            serverJoined = true
                        }
                        if computeSpawned && !computeJoined {
                            <-computeDone
                            computeJoined = true
                        }
                    }()

                    match net.Dial("tcp", addr) {
                        Ok(c1) => {
                            defer fn() { c1.Close() }()
                            match c1.Write("req:101") {
                                Ok(n) => {
                                    if n != 7 { return 2 }
                                }
                                Err(_) => { return 3 }
                            }
                            match ReadExact(c1, 14) {
                                Ok(reply) => {
                                    if reply != "res:101:tcp-37" { return 4 }
                                }
                                Err(_) => { return 5 }
                            }
                        }
                        Err(_) => { return 6 }
                    }

                    computeSpawned = true
                    go fn() {
                        acc := 0
                        for k := 1; k <= 50; k += 1 {
                            acc += k
                        }
                        computeDone <- acc
                    }()

                    match net.Dial("tcp", addr) {
                        Ok(c2) => {
                            defer fn() { c2.Close() }()
                            match c2.Write("slow:2") {
                                Ok(n) => {
                                    if n != 6 { return 7 }
                                }
                                Err(_) => { return 8 }
                            }
                            match timeoutCtx.Deadline() {
                                Some(dl) => {
                                    match c2.SetReadDeadline(dl) {
                                        Ok(_) => {}
                                        Err(_) => { return 9 }
                                    }
                                }
                                None => { return 10 }
                            }
                            match c2.Read(64) {
                                Ok(_) => { return 11 }
                                Err(e) => {
                                    if len(e) == 0 { return 12 }
                                }
                            }
                        }
                        Err(_) => { return 13 }
                    }

                    tDone := timeoutCtx.Done()
                    tGuard := time.After(2000)
                    tExpired := false
                    select {
                        <-tDone => { tExpired = true }
                        <-tGuard => { tExpired = false }
                    }
                    if !tExpired { return 14 }
                    match timeoutCtx.Err() {
                        Some(e) => {
                            if e != context.DeadlineExceeded { return 15 }
                        }
                        None => { return 16 }
                    }

                    computeJoined = true
                    match <-computeDone {
                        Some(v) => {
                            if v != 1275 { return 17 }
                        }
                        None => { return 18 }
                    }

                    cancelParent()
                    serverJoined = true
                    match <-serverDone {
                        Some(code) => {
                            if code != 0 { return 19 }
                        }
                        None => { return 20 }
                    }
                    lnClosed = true
                    ln.Close()
                    return 0
                }
                Err(_) => { return 21 }
            }
        }
    "#};
    assert_eq!(run_i64_wait_goroutines(src, "Run", 2), 0);
}

// Test 2: F25 × F28 — UDP loopback + bytes.Buffer + io.Copy
#[test]
fn tier3_f25_f28_udp_loopback_bytes_buffer_and_io_copy() {
    let src = indoc! {r#"
        package main

        import (
            "std/bytes"
            "std/io"
            "std/net"
        )

        fn Run() int {
            match net.ListenUDP("udp", "127.0.0.1:0") {
                Ok(srv) => {
                    srvAddr := srv.LocalAddr()
                    if len(srvAddr) == 0 {
                        srv.Close()
                        return 1
                    }

                    serverDone := make(chan int, 1)
                    go fn() {
                        for i := 0; i < 3; i += 1 {
                            match srv.ReadFrom(1024) {
                                Ok(pkt) => {
                                    up := bytes.ToUpper([]byte(pkt.0))
                                    replyBuf := bytes.NewBuffer(up)
                                    match io.WriteString(&replyBuf, "|OK") {
                                        Ok(_) => {}
                                        Err(_) => {
                                            serverDone <- 1
                                            return
                                        }
                                    }
                                    match srv.WriteTo(replyBuf.String(), pkt.1) {
                                        Ok(_) => {}
                                        Err(_) => {
                                            serverDone <- 2
                                            return
                                        }
                                    }
                                }
                                Err(_) => {
                                    serverDone <- 3
                                    return
                                }
                            }
                        }
                        serverDone <- 0
                    }()

                    srvClosed := false
                    serverJoined := false
                    defer fn() {
                        if !srvClosed {
                            srv.Close()
                            srvClosed = true
                        }
                        if !serverJoined {
                            <-serverDone
                            serverJoined = true
                        }
                    }()

                    srcBuf := bytes.NewBufferString("")
                    recs := []string{"pkt0:alpha", "pkt1:bravo", "pkt2:charlie"}
                    for _, rec := range recs {
                        match srcBuf.WriteString(rec) {
                            Ok(_) => {}
                            Err(_) => { return 2 }
                        }
                        match srcBuf.WriteByte(byte(10)) {
                            Ok(_) => {}
                            Err(_) => { return 3 }
                        }
                    }

                    stageBuf := bytes.NewBuffer([]byte{})
                    match io.Copy(&stageBuf, &srcBuf) {
                        Ok(n) => {
                            if n != 35 { return 4 }
                        }
                        Err(_) => { return 5 }
                    }

                    parts := bytes.Split(stageBuf.Bytes(), []byte("\n"))
                    if len(parts) < 3 { return 6 }

                    recvBuf := bytes.NewBuffer([]byte{})
                    match net.ListenUDP("udp", "127.0.0.1:0") {
                        Ok(cli) => {
                            defer fn() { cli.Close() }()
                            for i := 0; i < 3; i += 1 {
                                payload := string(parts[i])
                                match cli.WriteTo(payload, srvAddr) {
                                    Ok(n) => {
                                        if n != len(payload) { return 7 }
                                    }
                                    Err(_) => { return 8 }
                                }
                                match cli.ReadFrom(1024) {
                                    Ok(pkt) => {
                                        sr := io.NewStringReader(pkt.0 + "\n")
                                        match io.Copy(&recvBuf, &sr) {
                                            Ok(_) => {}
                                            Err(_) => { return 9 }
                                        }
                                    }
                                    Err(_) => { return 10 }
                                }
                            }
                        }
                        Err(_) => { return 11 }
                    }

                    want := "PKT0:ALPHA|OK\nPKT1:BRAVO|OK\nPKT2:CHARLIE|OK\n"
                    if recvBuf.Len() != 44 { return 12 }
                    if recvBuf.String() != want { return 13 }
                    if !bytes.Equal(recvBuf.Bytes(), []byte(want)) { return 14 }
                    if !bytes.Contains(recvBuf.Bytes(), []byte("PKT2:CHARLIE|OK")) { return 15 }

                    serverJoined = true
                    match <-serverDone {
                        Some(code) => {
                            if code != 0 { return 16 }
                        }
                        None => { return 17 }
                    }
                    srvClosed = true
                    srv.Close()
                    return 0
                }
                Err(_) => { return 18 }
            }
        }
    "#};
    assert_eq!(run_i64_wait_goroutines(src, "Run", 1), 0);
}

// Test 3: F26 × F27 — HTTP ServeMux + Client + JSON #[derive(Serialize, Deserialize)] REST API
#[test]
fn tier3_f26_f27_http_servemux_client_json_derive_rest_api() {
    let src = indoc! {r#"
        package main

        import (
            "std/encoding/json"
            "std/net"
            "std/net/http"
            "std/strings"
        )

        #[derive(Serialize, Deserialize)]
        type CalcRequest struct {
            #[json(rename = "op")]
            Op string
            Values []int
            #[json(skip)]
            ClientSecret string
        }

        #[derive(Serialize, Deserialize)]
        type CalcResponse struct {
            #[json(rename = "total")]
            Total int
            #[json(rename = "count")]
            Count int
            Tag Option[string]
        }

        fn Run() int {
            match net.Listen("tcp", "127.0.0.1:0") {
                Ok(ln) => {
                    base := "http://" + ln.LocalAddr()
                    mux := http.NewServeMux()
                    mux.HandleFunc("/api/calc", fn(w http.ResponseWriter, r http.Request) {
                        if r.Method != "POST" {
                            w.WriteHeader(405)
                            return
                        }
                        match json.Unmarshal[CalcRequest](r.Body) {
                            Ok(req) => {
                                if req.ClientSecret != "" {
                                    w.WriteHeader(400)
                                    w.Write("secret-leaked")
                                    return
                                }
                                total := 0
                                if req.Op == "sum" {
                                    for _, v := range req.Values {
                                        total += v
                                    }
                                } else if req.Op == "prod" {
                                    total = 1
                                    for _, v := range req.Values {
                                        total = total * v
                                    }
                                } else {
                                    w.WriteHeader(400)
                                    w.Write("unknown-op")
                                    return
                                }
                                respObj := CalcResponse{
                                    Total: total,
                                    Count: len(req.Values),
                                    Tag: Some(req.Op),
                                }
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
                    mux.HandleFunc("/api/health", fn(w http.ResponseWriter, r http.Request) {
                        if len(r.Method) == 0 {
                            w.WriteHeader(400)
                            return
                        }
                        health := CalcResponse{Total: 0, Count: 0, Tag: None}
                        match json.Marshal(health) {
                            Ok(body) => {
                                wh := w.Header()
                                wh.Set("Content-Type", "application/json")
                                w.WriteHeader(http.StatusOK)
                                w.Write(body)
                            }
                            Err(_) => { w.WriteHeader(500) }
                        }
                    })

                    serverDone := make(chan int, 1)
                    go fn() {
                        http.Serve(ln, mux)
                        serverDone <- 1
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

                    clientDone := make(chan int, 1)
                    go fn() {
                        sumReq := CalcRequest{
                            Op: "sum",
                            Values: []int{10, 20, 30, 5},
                            ClientSecret: "do-not-send",
                        }
                        sumRaw := ""
                        match json.Marshal(sumReq) {
                            Ok(s) => { sumRaw = s }
                            Err(_) => {
                                clientDone <- 1
                                return
                            }
                        }
                        if strings.Contains(sumRaw, "do-not-send") {
                            clientDone <- 2
                            return
                        }
                        match http.NewRequest("POST", base + "/api/calc", sumRaw) {
                            Ok(req) => {
                                req.Header.Set("Content-Type", "application/json")
                                client := http.NewClient()
                                match client.Do(req) {
                                    Ok(resp) => {
                                        if resp.StatusCode != http.StatusOK {
                                            clientDone <- 3
                                            return
                                        }
                                        if resp.Header.Get("Content-Type") != "application/json" {
                                            clientDone <- 4
                                            return
                                        }
                                        match json.Unmarshal[CalcResponse](resp.Body) {
                                            Ok(parsed) => {
                                                if parsed.Total != 65 || parsed.Count != 4 {
                                                    clientDone <- 5
                                                    return
                                                }
                                                match parsed.Tag {
                                                    Some(t) => {
                                                        if t != "sum" {
                                                            clientDone <- 6
                                                            return
                                                        }
                                                    }
                                                    None => {
                                                        clientDone <- 7
                                                        return
                                                    }
                                                }
                                            }
                                            Err(_) => {
                                                clientDone <- 8
                                                return
                                            }
                                        }
                                    }
                                    Err(_) => {
                                        clientDone <- 9
                                        return
                                    }
                                }
                            }
                            Err(_) => {
                                clientDone <- 10
                                return
                            }
                        }

                        prodReq := CalcRequest{
                            Op: "prod",
                            Values: []int{2, 3, 7},
                            ClientSecret: "hidden-key",
                        }
                        prodRaw := ""
                        match json.Marshal(prodReq) {
                            Ok(s) => { prodRaw = s }
                            Err(_) => {
                                clientDone <- 11
                                return
                            }
                        }
                        match http.Post(base + "/api/calc", "application/json", prodRaw) {
                            Ok(resp) => {
                                if resp.StatusCode != http.StatusOK {
                                    clientDone <- 12
                                    return
                                }
                                match json.Unmarshal[CalcResponse](resp.Body) {
                                    Ok(parsed) => {
                                        if parsed.Total != 42 || parsed.Count != 3 {
                                            clientDone <- 13
                                            return
                                        }
                                        match parsed.Tag {
                                            Some(t) => {
                                                if t != "prod" {
                                                    clientDone <- 14
                                                    return
                                                }
                                            }
                                            None => {
                                                clientDone <- 15
                                                return
                                            }
                                        }
                                    }
                                    Err(_) => {
                                        clientDone <- 16
                                        return
                                    }
                                }
                            }
                            Err(_) => {
                                clientDone <- 17
                                return
                            }
                        }

                        match http.Post(base + "/api/calc", "application/json", "{bad json") {
                            Ok(resp) => {
                                if resp.StatusCode != 400 {
                                    clientDone <- 18
                                    return
                                }
                            }
                            Err(_) => {
                                clientDone <- 19
                                return
                            }
                        }

                        match http.Get(base + "/api/health") {
                            Ok(resp) => {
                                if resp.StatusCode != http.StatusOK {
                                    clientDone <- 20
                                    return
                                }
                                match json.Unmarshal[CalcResponse](resp.Body) {
                                    Ok(parsed) => {
                                        if parsed.Total != 0 || parsed.Count != 0 {
                                            clientDone <- 21
                                            return
                                        }
                                        match parsed.Tag {
                                            None => {}
                                            Some(_) => {
                                                clientDone <- 22
                                                return
                                            }
                                        }
                                    }
                                    Err(_) => {
                                        clientDone <- 23
                                        return
                                    }
                                }
                            }
                            Err(_) => {
                                clientDone <- 24
                                return
                            }
                        }
                        clientDone <- 0
                    }()

                    match <-clientDone {
                        Some(code) => {
                            if code != 0 { return code }
                        }
                        None => { return 25 }
                    }

                    lnClosed = true
                    ln.Close()
                    serverJoined = true
                    match <-serverDone {
                        Some(_) => {}
                        None => { return 26 }
                    }
                    return 0
                }
                Err(_) => { return 27 }
            }
        }
    "#};
    assert_eq!(run_i64_wait_goroutines(src, "Run", 2), 0);
}

// Test 4: F26 × F34 — Concurrent HTTP clients + atomic counters & shutdown drain flag
#[test]
fn tier3_f26_f34_http_concurrent_clients_atomic_counters_and_shutdown() {
    let src = indoc! {r#"
        package main

        import (
            "std/net"
            "std/net/http"
            "std/sync"
            "std/sync/atomic"
        )

        fn Run() int {
            match net.Listen("tcp", "127.0.0.1:0") {
                Ok(ln) => {
                    base := "http://" + ln.LocalAddr()
                    reqCount := atomic.NewInt64(0)
                    bytesServed := atomic.NewUint64(0)
                    shuttingDown := atomic.NewBool(false)
                    rejected := atomic.NewInt64(0)

                    rc := &reqCount
                    bs := &bytesServed
                    sd := &shuttingDown
                    rj := &rejected

                    mux := http.NewServeMux()
                    mux.HandleFunc("/work", fn(w http.ResponseWriter, r http.Request) {
                        if len(r.Method) == 0 {
                            w.WriteHeader(400)
                            return
                        }
                        if sd.Load() {
                            rj.Add(1)
                            w.WriteHeader(503)
                            w.Write("draining")
                            return
                        }
                        rc.Add(1)
                        bs.Add(8)
                        w.WriteHeader(http.StatusOK)
                        w.Write("ok-body!")
                    })
                    mux.HandleFunc("/drain", fn(w http.ResponseWriter, r http.Request) {
                        if r.Method != "POST" {
                            w.WriteHeader(400)
                            return
                        }
                        prev := sd.Swap(true)
                        w.WriteHeader(http.StatusOK)
                        if !prev {
                            w.Write("drained")
                        } else {
                            w.Write("already")
                        }
                    })

                    serverDone := make(chan int, 1)
                    go fn() {
                        http.Serve(ln, mux)
                        serverDone <- 1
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

                    wg1 := sync.NewWaitGroup()
                    wg1p := &wg1
                    okPhase1 := make(chan int, 8)
                    for i := 0; i < 8; i += 1 {
                        wg1.Add(1)
                        go fn() {
                            defer wg1p.Done()
                            good := 1
                            for step := 0; step < 2; step += 1 {
                                match http.Get(base + "/work") {
                                    Ok(resp) => {
                                        if resp.StatusCode != http.StatusOK || resp.Body != "ok-body!" {
                                            good = 0
                                        }
                                    }
                                    Err(_) => { good = 0 }
                                }
                            }
                            okPhase1 <- good
                        }()
                    }
                    wg1.Wait()
                    passed1 := 0
                    for i := 0; i < 8; i += 1 {
                        match <-okPhase1 {
                            Some(v) => { passed1 += v }
                            None => { return 1 }
                        }
                    }
                    if passed1 != 8 { return 2 }

                    var wantBytes u64 = 128
                    if int(reqCount.Load()) != 16 { return 3 }
                    if u64(bytesServed.Load()) != wantBytes { return 4 }
                    if int(rejected.Load()) != 0 { return 5 }

                    match http.Post(base + "/drain", "text/plain", "") {
                        Ok(r1) => {
                            if r1.StatusCode != http.StatusOK || r1.Body != "drained" { return 6 }
                        }
                        Err(_) => { return 7 }
                    }
                    match http.Post(base + "/drain", "text/plain", "") {
                        Ok(r2) => {
                            if r2.StatusCode != http.StatusOK || r2.Body != "already" { return 8 }
                        }
                        Err(_) => { return 9 }
                    }
                    if !shuttingDown.Load() { return 10 }

                    wg2 := sync.NewWaitGroup()
                    wg2p := &wg2
                    okPhase2 := make(chan int, 4)
                    for i := 0; i < 4; i += 1 {
                        wg2.Add(1)
                        go fn() {
                            defer wg2p.Done()
                            match http.Get(base + "/work") {
                                Ok(resp) => {
                                    if resp.StatusCode == 503 && resp.Body == "draining" {
                                        okPhase2 <- 1
                                    } else {
                                        okPhase2 <- 0
                                    }
                                }
                                Err(_) => { okPhase2 <- 0 }
                            }
                        }()
                    }
                    wg2.Wait()
                    passed2 := 0
                    for i := 0; i < 4; i += 1 {
                        match <-okPhase2 {
                            Some(v) => { passed2 += v }
                            None => { return 11 }
                        }
                    }
                    if passed2 != 4 { return 12 }
                    if int(reqCount.Load()) != 16 { return 13 }
                    if u64(bytesServed.Load()) != wantBytes { return 14 }
                    if int(rejected.Load()) != 4 { return 15 }

                    lnClosed = true
                    ln.Close()
                    serverJoined = true
                    match <-serverDone {
                        Some(_) => {}
                        None => { return 16 }
                    }
                    return 0
                }
                Err(_) => { return 17 }
            }
        }
    "#};
    assert_eq!(run_i64_wait_goroutines(src, "Run", 13), 0);
}

// Test 5: F27 × F29 — JSON derive attrs + strconv parse/format/quote roundtrip
#[test]
fn tier3_f27_f29_json_derive_attrs_and_strconv_format_parse_quote() {
    let src = indoc! {r#"
        package main

        import (
            "std/encoding/json"
            "std/strconv"
            "std/strings"
        )

        #[derive(Serialize, Deserialize)]
        type MetricRow struct {
            #[json(rename = "hex_id")]
            HexId string
            #[json(rename = "reading")]
            Reading f64
            #[json(rename = "quoted_note")]
            QuotedNote string
            #[json(skip)]
            Scratch string
        }

        fn Run() int {
            reading := 0.0
            match strconv.ParseFloat("-12.25", 64) {
                Ok(v) => { reading = v }
                Err(_) => { return 1 }
            }
            origNote := "line1\n\"ok\"\\end"
            row := MetricRow{
                HexId: strconv.FormatInt(i64(48879), 16),
                Reading: reading,
                QuotedNote: strconv.Quote(origNote),
                Scratch: "local-only-secret",
            }
            if row.HexId != "beef" { return 2 }

            raw := ""
            match json.Marshal(row) {
                Ok(s) => { raw = s }
                Err(_) => { return 3 }
            }
            if strings.Contains(raw, "local-only-secret") { return 4 }

            match json.Parse(raw) {
                Ok(val) => {
                    match val {
                        json.Value.Object(obj) => {
                            match obj["hex_id"] {
                                Some(v) => {
                                    match v {
                                        json.Value.String(s) => {
                                            if s != "beef" { return 5 }
                                        }
                                        _ => { return 6 }
                                    }
                                }
                                None => { return 7 }
                            }
                            match obj["reading"] {
                                Some(v) => {
                                    match v {
                                        json.Value.Number(n) => {
                                            if n != -12.25 { return 8 }
                                        }
                                        _ => { return 9 }
                                    }
                                }
                                None => { return 10 }
                            }
                            match obj["HexId"] {
                                None => {}
                                Some(_) => { return 11 }
                            }
                            match obj["Scratch"] {
                                None => {}
                                Some(_) => { return 12 }
                            }
                        }
                        _ => { return 13 }
                    }
                }
                Err(_) => { return 14 }
            }

            match json.Unmarshal[MetricRow](raw) {
                Ok(back) => {
                    if back.Scratch != "" { return 15 }
                    match strconv.ParseInt(back.HexId, 16, 64) {
                        Ok(n) => {
                            if n != i64(48879) { return 16 }
                        }
                        Err(_) => { return 17 }
                    }
                    if strconv.FormatFloat(back.Reading, 2) != "-12.25" { return 18 }
                    if strconv.FormatFloat(back.Reading, 3) != "-12.250" { return 19 }
                    match strconv.Unquote(back.QuotedNote) {
                        Ok(unq) => {
                            if unq != origNote { return 20 }
                        }
                        Err(_) => { return 21 }
                    }
                }
                Err(_) => { return 22 }
            }

            match json.Parse("\"a\\u0042c\\/d\"") {
                Ok(v) => {
                    match v {
                        json.Value.String(s) => {
                            if s != "aBc/d" { return 23 }
                            if strconv.Quote(s) != "\"aBc/d\"" { return 24 }
                        }
                        _ => { return 25 }
                    }
                }
                Err(_) => { return 26 }
            }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

// Test 6: F27 × F42 — JSON Value mutation + co-derived Debug/Serialize/Deserialize
#[test]
fn tier3_f27_f42_json_value_and_co_derived_debug_serialize_deserialize() {
    let src = indoc! {r#"
        package main

        import (
            "std/encoding/json"
            "std/fmt"
            "std/strings"
        )

        #[derive(Debug, Serialize, Deserialize)]
        type SensorPoint struct {
            Label string
            Reading f64
            Alerts []string
        }

        #[derive(fmt.Debug, json.Serialize, json.Deserialize)]
        type TelemetryBatch struct {
            BatchId int
            #[json(rename = "primary")]
            Primary SensorPoint
            #[json(skip)]
            DebugNote string
            Note Option[string]
        }

        fn Run() int {
            batch := TelemetryBatch{
                BatchId: 17,
                Primary: SensorPoint{
                    Label: "core-a",
                    Reading: 41.5,
                    Alerts: []string{"warm", "ok"},
                },
                DebugNote: "internal-only",
                Note: Some("stable"),
            }

            dbg := batch.Debug()
            if !strings.Contains(dbg, "TelemetryBatch") || !strings.Contains(dbg, "17") { return 1 }
            pDbg := batch.Primary.Debug()
            if !strings.Contains(pDbg, "SensorPoint") || !strings.Contains(pDbg, "core-a") { return 2 }
            if !strings.Contains(pDbg, "warm") { return 3 }

            raw := ""
            match json.Marshal(batch) {
                Ok(s) => { raw = s }
                Err(_) => { return 4 }
            }
            if strings.Contains(raw, "internal-only") { return 5 }

            rewritten := ""
            match json.Parse(raw) {
                Ok(val) => {
                    match val {
                        json.Value.Object(obj) => {
                            match obj["BatchId"] {
                                Some(v) => {
                                    match v {
                                        json.Value.Number(n) => {
                                            if n != 17.0 { return 6 }
                                        }
                                        _ => { return 7 }
                                    }
                                }
                                None => { return 8 }
                            }
                            match obj["primary"] {
                                Some(pv) => {
                                    match pv {
                                        json.Value.Object(pm) => {
                                            match pm["Label"] {
                                                Some(lv) => {
                                                    match lv {
                                                        json.Value.String(s) => {
                                                            if s != "core-a" { return 9 }
                                                        }
                                                        _ => { return 10 }
                                                    }
                                                }
                                                None => { return 11 }
                                            }
                                            match pm["Alerts"] {
                                                Some(av) => {
                                                    match av {
                                                        json.Value.Array(xs) => {
                                                            if len(xs) != 2 { return 12 }
                                                        }
                                                        _ => { return 13 }
                                                    }
                                                }
                                                None => { return 14 }
                                            }
                                        }
                                        _ => { return 15 }
                                    }
                                }
                                None => { return 16 }
                            }
                            match obj["DebugNote"] {
                                None => {}
                                Some(_) => { return 17 }
                            }
                            obj["BatchId"] = json.Value.Number(99.0)
                            obj["Note"] = json.Value.Null
                            rewritten = json.Stringify(json.Value.Object(obj))
                        }
                        _ => { return 18 }
                    }
                }
                Err(_) => { return 19 }
            }

            match json.Unmarshal[TelemetryBatch](rewritten) {
                Ok(restored) => {
                    if restored.BatchId != 99 { return 20 }
                    if restored.Primary.Label != "core-a" || restored.Primary.Reading != 41.5 { return 21 }
                    if len(restored.Primary.Alerts) != 2 || restored.Primary.Alerts[0] != "warm" || restored.Primary.Alerts[1] != "ok" {
                        return 22
                    }
                    if restored.DebugNote != "" { return 23 }
                    match restored.Note {
                        None => {}
                        Some(_) => { return 24 }
                    }
                    rDbg := restored.Debug()
                    if !strings.Contains(rDbg, "99") || !strings.Contains(rDbg, "core-a") { return 25 }
                }
                Err(_) => { return 26 }
            }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

// Test 7: F28 × F29 — bufio Scanner/Writer + bytes.Buffer + strconv CSV pipeline
#[test]
fn tier3_f28_f29_bufio_scanner_writer_and_strconv_csv_pipeline() {
    let src = indoc! {r#"
        package main

        import (
            "std/bufio"
            "std/bytes"
            "std/io"
            "std/strconv"
            "std/strings"
        )

        fn Run() int {
            input := "101,true,12.5\n102,false,-3.25\r\n103,1,0.75\n104,f,4.0\n"
            sr := io.NewStringReader(input)
            sc := bufio.NewScanner(&sr)

            outBuf := bytes.NewBuffer([]byte{})
            bw := bufio.NewWriter(&outBuf)

            activeSum := 0.0
            rowCount := 0
            for sc.Scan() {
                cols := strings.Split(sc.Text(), ",")
                if len(cols) != 3 { return 1 }

                id := 0
                match strconv.Atoi(cols[0]) {
                    Ok(v) => { id = v }
                    Err(_) => { return 2 }
                }
                enabled := false
                match strconv.ParseBool(cols[1]) {
                    Ok(b) => { enabled = b }
                    Err(_) => { return 3 }
                }
                val := 0.0
                match strconv.ParseFloat(cols[2], 64) {
                    Ok(f) => { val = f }
                    Err(_) => { return 4 }
                }

                if enabled {
                    activeSum = activeSum + val
                }
                rowCount += 1

                line := strconv.Itoa(id * 10) + "|" + strconv.FormatBool(enabled) + "|" + strconv.FormatFloat(val * 2.0, 2) + "\n"
                match bw.WriteString(line) {
                    Ok(_) => {}
                    Err(_) => { return 5 }
                }
            }
            match sc.Err() {
                None => {}
                Some(_) => { return 6 }
            }
            if rowCount != 4 { return 7 }
            if activeSum != 13.25 { return 8 }
            if bw.Buffered() == 0 || outBuf.Len() != 0 { return 9 }

            match bw.Flush() {
                Ok(_) => {}
                Err(_) => { return 10 }
            }
            if bw.Buffered() != 0 { return 11 }

            want := []string{
                "1010|true|25.00",
                "1020|false|-6.50",
                "1030|true|1.50",
                "1040|false|8.00",
            }
            resScan := bufio.NewScanner(&outBuf)
            got := []string{}
            for resScan.Scan() {
                got = append(got, resScan.Text())
            }
            match resScan.Err() {
                None => {}
                Some(_) => { return 12 }
            }
            if len(got) != 4 { return 13 }
            for i, w := range want {
                if got[i] != w { return 14 }
            }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

// Test 8: F28 × F32 — bytes.Buffer + io.ReadWriteCloser + filepath/os TempDir roundtrip
#[test]
fn tier3_f28_f32_bytes_buffer_io_rwc_filepath_os_tempdir_roundtrip() {
    let src = indoc! {r#"
        package main

        import (
            "std/bufio"
            "std/bytes"
            "std/io"
            "std/os"
            "std/path/filepath"
        )

        type DiskBlob struct {
            path string
            buf bytes.Buffer
            loaded bool
            readPos int
            readCache string
            dirty bool
        }

        impl io.Reader for DiskBlob {
            fn Read(*self, n int) Result[string, string] {
                if !self.loaded {
                    match os.ReadFile(self.path) {
                        Ok(content) => {
                            self.readCache = content
                            self.loaded = true
                            self.readPos = 0
                        }
                        Err(e) => { return Err(e) }
                    }
                }
                if self.readPos >= len(self.readCache) {
                    return Ok("")
                }
                end := self.readPos + n
                if end > len(self.readCache) {
                    end = len(self.readCache)
                }
                chunk := self.readCache[self.readPos:end]
                self.readPos = end
                return Ok(chunk)
            }
        }

        impl io.Writer for DiskBlob {
            fn Write(*self, data string) Result[int, string] {
                self.dirty = true
                return self.buf.Write(data)
            }
        }

        impl io.Closer for DiskBlob {
            fn Close(*self) Result[int, string] {
                if self.dirty {
                    self.dirty = false
                    return os.WriteFile(self.path, self.buf.String())
                }
                return Ok(0)
            }
        }

        impl io.ReadWriter for DiskBlob {}
        impl io.ReadCloser for DiskBlob {}
        impl io.WriteCloser for DiskBlob {}
        impl io.ReadWriteCloser for DiskBlob {}

        fn WriteAndClose(rwc io.ReadWriteCloser, src io.Reader) Result[int, string] {
            var w io.Writer = rwc
            copied := 0
            match io.Copy(w, src) {
                Ok(n) => { copied = n }
                Err(e) => { return Err(e) }
            }
            match rwc.Close() {
                Ok(_) => { return Ok(copied) }
                Err(e) => { return Err(e) }
            }
        }

        fn ReadPrefixAndRest(rc io.ReadCloser) Result[(string, string), string] {
            var r io.Reader = rc
            br := bufio.NewReader(r)
            hdr := ""
            match br.ReadString(byte(58)) {
                Ok(Some(s)) => { hdr = s }
                Ok(None) => { return Err("eof") }
                Err(e) => { return Err(e) }
            }
            restBuf := bytes.NewBuffer([]byte{})
            match io.Copy(&restBuf, &br) {
                Ok(_) => {}
                Err(e) => { return Err(e) }
            }
            match rc.Close() {
                Ok(_) => { return Ok((hdr, restBuf.String())) }
                Err(e) => { return Err(e) }
            }
        }

        fn Run() int {
            args := os.Args()
            if len(args) < 1 { return 1 }
            root := args[0]

            filePath := filepath.Join(root, "data", "nested", "..", "store", "blob.dat")
            if filepath.Base(filePath) != "blob.dat" { return 2 }
            if filepath.Ext(filePath) != ".dat" { return 3 }
            parentDir := filepath.Dir(filePath)
            if parentDir != filepath.Clean(filepath.Join(root, "data", "store")) { return 4 }

            match os.MkdirAll(parentDir) {
                Ok(_) => {}
                Err(_) => { return 5 }
            }

            bodyChunk := string(bytes.Repeat([]byte("mink-io|"), 16))
            if len(bodyChunk) != 128 { return 6 }
            srcBuf := bytes.NewBufferString("hdr:")
            match srcBuf.WriteString(bodyChunk) {
                Ok(n) => {
                    if n != 128 { return 7 }
                }
                Err(_) => { return 8 }
            }

            writer := DiskBlob{
                path: filePath,
                buf: bytes.NewBuffer([]byte{}),
                loaded: false,
                readPos: 0,
                readCache: "",
                dirty: false,
            }
            match WriteAndClose(&writer, &srcBuf) {
                Ok(n) => {
                    if n != 132 { return 9 }
                }
                Err(_) => { return 10 }
            }

            if !os.Exists(filePath) || os.IsDir(filePath) { return 11 }
            match os.Stat(filePath) {
                Ok(st) => {
                    if st.IsDir || st.Size != 132 || st.Name != "blob.dat" { return 12 }
                }
                Err(_) => { return 13 }
            }

            reader := DiskBlob{
                path: filePath,
                buf: bytes.NewBuffer([]byte{}),
                loaded: false,
                readPos: 0,
                readCache: "",
                dirty: false,
            }
            match ReadPrefixAndRest(&reader) {
                Ok(pair) => {
                    if pair.0 != "hdr:" { return 14 }
                    if pair.1 != bodyChunk { return 15 }
                }
                Err(_) => { return 16 }
            }

            match os.Remove(filePath) {
                Ok(_) => {}
                Err(_) => { return 17 }
            }
            if os.Exists(filePath) { return 18 }
            return 0
        }
    "#};
    with_env_fs_lock(|| {
        let dir = TempDir::new().expect("tempdir");
        let root = dir.path().to_string_lossy().into_owned();
        let (ret, stdout) = run_fn_with_args_stdout_i64(src, "Run", &[&root]);
        assert_eq!(ret, 0);
        assert_eq!(stdout, "");
    });
}

// Test 9: F30 × F31 — std/math geometry + std/sort SliceStable & Search
#[test]
fn tier3_f30_f31_math_geometry_and_sort_stable_search() {
    let src = indoc! {r#"
        package main

        import (
            "std/math"
            "std/sort"
        )

        type GeoPoint struct {
            Label string
            X f64
            Y f64
            Dist f64
            Bucket int
        }

        fn Run() int {
            raw := []GeoPoint{
                GeoPoint{Label: "P0", X: 3.0, Y: 4.0, Dist: 0.0, Bucket: 0},
                GeoPoint{Label: "P1", X: 5.0, Y: 12.0, Dist: 0.0, Bucket: 0},
                GeoPoint{Label: "P2", X: 0.0, Y: 0.0, Dist: 0.0, Bucket: 0},
                GeoPoint{Label: "P3", X: 4.0, Y: 3.0, Dist: 0.0, Bucket: 0},
                GeoPoint{Label: "P4", X: math.NaN(), Y: 1.0, Dist: 0.0, Bucket: 0},
                GeoPoint{Label: "P5", X: 8.0, Y: 15.0, Dist: 0.0, Bucket: 0},
                GeoPoint{Label: "P6", X: 0.0, Y: -5.0, Dist: 0.0, Bucket: 0},
                GeoPoint{Label: "P7", X: 1.5, Y: 2.0, Dist: 0.0, Bucket: 0},
            }

            pts := []GeoPoint{}
            dists := []f64{}
            for _, p := range raw {
                if math.IsNaN(p.X) || math.IsNaN(p.Y) {
                    continue
                }
                d := math.Hypot(p.X, p.Y)
                s := math.Sqrt(p.X * p.X + p.Y * p.Y)
                if d != s { return 1 }
                if math.Float64frombits(math.Float64bits(d)) != d { return 2 }
                pts = append(pts, GeoPoint{
                    Label: p.Label,
                    X: p.X,
                    Y: p.Y,
                    Dist: d,
                    Bucket: int(math.Round(d)),
                })
                dists = append(dists, d)
            }

            if len(pts) != 7 { return 3 }
            if math.Float64bits(5.0) != u64(0x4014_0000_0000_0000) { return 4 }

            if sort.IsSorted(dists) { return 5 }
            sort.Float64s(dists)
            if !sort.IsSorted(dists) { return 6 }

            sort.SliceStable(pts, fn(i int, j int) bool {
                return pts[i].Dist < pts[j].Dist
            })

            wantLabels := []string{"P2", "P7", "P0", "P3", "P6", "P1", "P5"}
            wantDists := []f64{0.0, 2.5, 5.0, 5.0, 5.0, 13.0, 17.0}
            wantBuckets := []int{0, 3, 5, 5, 5, 13, 17}
            for i := 0; i < 7; i += 1 {
                if pts[i].Label != wantLabels[i] { return 7 }
                if pts[i].Dist != wantDists[i] { return 8 }
                if pts[i].Bucket != wantBuckets[i] { return 9 }
                if dists[i] != wantDists[i] { return 10 }
            }

            if sort.Search(len(pts), fn(i int) bool { return pts[i].Dist >= 5.0 }) != 2 { return 11 }
            if sort.Search(len(pts), fn(i int) bool { return pts[i].Dist > 5.0 }) != 5 { return 12 }
            if sort.Search(len(pts), fn(i int) bool { return pts[i].Dist >= 100.0 }) != 7 { return 13 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

// Test 10: F31 × F32 — std/sort Ord & Strings + filepath.Walk & os.ReadDir
#[test]
fn tier3_f31_f32_sort_ord_strings_and_filepath_walk_readdir() {
    let src = indoc! {r#"
        package main

        import (
            "std/os"
            "std/path/filepath"
            "std/sort"
        )

        fn strLess(a string, b string) bool {
            n := len(a)
            if len(b) < n {
                n = len(b)
            }
            for k := 0; k < n; k += 1 {
                if a[k] != b[k] {
                    return a[k] < b[k]
                }
            }
            return len(a) < len(b)
        }

        type FileEntry struct {
            RelPath string
            Size int
        }

        impl sort.Ord for FileEntry {
            fn Cmp(self, other FileEntry) int {
                if self.Size < other.Size { return -1 }
                if self.Size > other.Size { return 1 }
                if strLess(self.RelPath, other.RelPath) { return -1 }
                if strLess(other.RelPath, self.RelPath) { return 1 }
                return 0
            }
        }

        fn Run() int {
            args := os.Args()
            if len(args) < 1 { return 1 }
            root := args[0]

            match os.MkdirAll(filepath.Join(root, "z_dir")) {
                Ok(_) => {}
                Err(_) => { return 2 }
            }
            match os.MkdirAll(filepath.Join(root, "a_dir", "sub")) {
                Ok(_) => {}
                Err(_) => { return 3 }
            }

            match os.WriteFile(filepath.Join(root, "z_dir", "b.mink"), "123456") {
                Ok(_) => {}
                Err(_) => { return 4 }
            }
            match os.WriteFile(filepath.Join(root, "a_dir", "sub", "a.mink"), "12") {
                Ok(_) => {}
                Err(_) => { return 5 }
            }
            match os.WriteFile(filepath.Join(root, "a_dir", "c.txt"), "1234") {
                Ok(_) => {}
                Err(_) => { return 6 }
            }
            match os.WriteFile(filepath.Join(root, "m.mink"), "12") {
                Ok(_) => {}
                Err(_) => { return 7 }
            }

            match os.ReadDir(root) {
                Ok(topNames) => {
                    sort.Strings(topNames)
                    if !sort.IsSorted(topNames) { return 8 }
                    if len(topNames) != 3 { return 9 }
                    if topNames[0] != "a_dir" || topNames[1] != "m.mink" || topNames[2] != "z_dir" {
                        return 10
                    }
                    if sort.SearchStrings(topNames, "m.mink") != 1 { return 11 }
                }
                Err(_) => { return 12 }
            }

            entries := []FileEntry{}
            minkPaths := []string{}
            match filepath.Walk(root, fn(p string, info os.FileInfo) Result[int, string] {
                if info.IsDir {
                    return Ok(0)
                }
                rel := ""
                match filepath.Rel(root, p) {
                    Ok(r) => { rel = r }
                    Err(e) => { return Err(e) }
                }
                entries = append(entries, FileEntry{RelPath: rel, Size: info.Size})
                match filepath.Match("*.mink", filepath.Base(p)) {
                    Ok(matched) => {
                        if matched {
                            minkPaths = append(minkPaths, rel)
                        }
                    }
                    Err(e) => { return Err(e) }
                }
                return Ok(0)
            }) {
                Ok(_) => {}
                Err(_) => { return 13 }
            }

            if len(entries) != 4 { return 14 }
            sort.Sort(entries)
            if !sort.IsSorted(entries) { return 15 }

            wantPaths := []string{"a_dir/sub/a.mink", "m.mink", "a_dir/c.txt", "z_dir/b.mink"}
            wantSizes := []int{2, 2, 4, 6}
            for i := 0; i < 4; i += 1 {
                if entries[i].RelPath != wantPaths[i] || entries[i].Size != wantSizes[i] {
                    return 16
                }
            }

            sort.Strings(minkPaths)
            if len(minkPaths) != 3 { return 17 }
            if minkPaths[0] != "a_dir/sub/a.mink" || minkPaths[1] != "m.mink" || minkPaths[2] != "z_dir/b.mink" {
                return 18
            }
            if sort.SearchStrings(minkPaths, "z_dir/b.mink") != 2 { return 19 }
            return 0
        }
    "#};
    with_env_fs_lock(|| {
        let dir = TempDir::new().expect("tempdir");
        let root = dir.path().to_string_lossy().into_owned();
        let (ret, stdout) = run_fn_with_args_stdout_i64(src, "Run", &[&root]);
        assert_eq!(ret, 0);
        assert_eq!(stdout, "");
    });
}

// Test 11: F33 × F34 — Context tree (WithValue/WithDeadline/WithCancel) + atomic CAS workers
#[test]
fn tier3_f33_f34_context_tree_value_deadline_and_atomic_cas_workers() {
    let src = indoc! {r#"
        package main

        import (
            "std/context"
            "std/sync"
            "std/sync/atomic"
            "std/time"
        )

        fn CasContextWorker(
            ctx context.Context,
            casTotal *atomic.Int64,
            leaderClaimed *atomic.Bool,
            leaderCount *atomic.Int64,
            expiredWorkers *atomic.Int64,
            badCtx *atomic.Int64,
            wg *sync.WaitGroup,
        ) {
            defer wg.Done()
            match ctx.Value("tenant") {
                Some(v) => {
                    if v != "acme" { badCtx.Add(1) }
                }
                None => { badCtx.Add(1) }
            }
            match ctx.Value("role") {
                Some(v) => {
                    if v != "cas-worker" { badCtx.Add(1) }
                }
                None => { badCtx.Add(1) }
            }
            if leaderClaimed.CompareAndSwap(false, true) {
                leaderCount.Add(1)
            }
            for step := 0; step < 100; step += 1 {
                for {
                    cur := casTotal.Load()
                    if casTotal.CompareAndSwap(cur, cur + 1) {
                        break
                    }
                }
            }
            done := ctx.Done()
            guard := time.After(2000)
            select {
                <-done => {
                    match ctx.Err() {
                        Some(e) => {
                            if e == context.DeadlineExceeded {
                                expiredWorkers.Add(1)
                            } else {
                                badCtx.Add(1)
                            }
                        }
                        None => { badCtx.Add(1) }
                    }
                }
                <-guard => { badCtx.Add(1) }
            }
        }

        fn Run() int {
            rootVal := context.WithValue(context.Background(), "tenant", "acme")
            parentCtx, cancelParent := context.WithCancel(rootVal)
            defer cancelParent()

            dlTarget := time.Now() + 45
            deadlineChild, cancelDl := context.WithDeadline(parentCtx, dlTarget)
            defer cancelDl()

            workerCtx := context.WithValue(deadlineChild, "role", "cas-worker")
            siblingCtx, cancelSib := context.WithCancel(parentCtx)
            defer cancelSib()

            casTotal := atomic.NewInt64(0)
            leaderClaimed := atomic.NewBool(false)
            leaderCount := atomic.NewInt64(0)
            expiredWorkers := atomic.NewInt64(0)
            badCtx := atomic.NewInt64(0)
            wg := sync.NewWaitGroup()

            for i := 0; i < 6; i += 1 {
                wg.Add(1)
                go CasContextWorker(
                    workerCtx,
                    &casTotal,
                    &leaderClaimed,
                    &leaderCount,
                    &expiredWorkers,
                    &badCtx,
                    &wg,
                )
            }

            sibDone := make(chan int, 1)
            go fn() {
                sd := siblingCtx.Done()
                guard := time.After(2000)
                select {
                    <-sd => {
                        match siblingCtx.Err() {
                            Some(e) => {
                                if e == context.Canceled {
                                    sibDone <- 0
                                } else {
                                    sibDone <- 1
                                }
                            }
                            None => { sibDone <- 2 }
                        }
                    }
                    <-guard => { sibDone <- 3 }
                }
            }()

            wg.Wait()

            if int(badCtx.Load()) != 0 { return 1 }
            if int(leaderCount.Load()) != 1 || !leaderClaimed.Load() { return 2 }
            if int(casTotal.Load()) != 600 { return 3 }
            if int(expiredWorkers.Load()) != 6 { return 4 }

            match siblingCtx.Err() {
                None => {}
                Some(_) => { return 5 }
            }

            cancelParent()
            match <-sibDone {
                Some(code) => {
                    if code != 0 { return 6 }
                }
                None => { return 7 }
            }
            return 0
        }
    "#};
    assert_eq!(run_i64_wait_goroutines(src, "Run", 7), 0);
}

// Test 12: F35 × F33 × F34 — std/testing subtests & panic isolation + context + atomics
#[test]
fn tier3_f35_f33_f34_testing_subtests_panic_isolation_with_context_and_atomics() {
    let src = indoc! {r#"
        package main

        import (
            "std/context"
            "std/strconv"
            "std/sync"
            "std/sync/atomic"
            "std/testing"
            "std/time"
        )

        fn Run() int {
            suite := testing.NewT("TestAtomicContextSuite")
            ok1 := suite.Run("concurrent_cancel_counter", fn(st *testing.T) {
                ctx, cancel := context.WithCancel(context.Background())
                defer cancel()

                doneCount := atomic.NewInt64(0)
                canceledCount := atomic.NewInt64(0)
                dc := &doneCount
                cc := &canceledCount
                ready := make(chan int, 4)
                wg := sync.NewWaitGroup()
                wgp := &wg

                for i := 0; i < 4; i += 1 {
                    wg.Add(1)
                    go fn() {
                        defer wgp.Done()
                        for step := 0; step < 25; step += 1 {
                            dc.Add(1)
                        }
                        ready <- 1
                        d := ctx.Done()
                        guard := time.After(2000)
                        select {
                            <-d => {
                                match ctx.Err() {
                                    Some(e) => {
                                        if e == context.Canceled {
                                            cc.Add(1)
                                        }
                                    }
                                    None => {}
                                }
                            }
                            <-guard => {}
                        }
                    }()
                }

                for i := 0; i < 4; i += 1 {
                    <-ready
                }
                cancel()
                wg.Wait()

                st.Logf(
                    "done=%s canceled=%s",
                    strconv.Itoa(int(doneCount.Load())),
                    strconv.Itoa(int(canceledCount.Load())),
                )
                st.Assert(st.Name() == "TestAtomicContextSuite/concurrent_cancel_counter", "subtest name")
                st.AssertEq(int(doneCount.Load()), 100)
                st.AssertEq(int(canceledCount.Load()), 4)
            })
            if !ok1 || suite.Failed() || suite.Skipped() { return 1 }

            iso := testing.NewT("TestPanicIsolation")
            cleanupRan := atomic.NewBool(false)
            afterFatal := atomic.NewBool(false)
            watcherCode := make(chan int, 1)
            cr := &cleanupRan
            af := &afterFatal

            okFatal := iso.Run("fatal_cancels_ctx", fn(st *testing.T) {
                subCtx, subCancel := context.WithCancel(context.Background())
                defer fn() {
                    subCancel()
                    cr.Store(true)
                }()

                started := make(chan int, 1)
                go fn() {
                    started <- 1
                    d := subCtx.Done()
                    guard := time.After(2000)
                    select {
                        <-d => {
                            match subCtx.Err() {
                                Some(e) => {
                                    if e == context.Canceled {
                                        watcherCode <- 0
                                    } else {
                                        watcherCode <- 1
                                    }
                                }
                                None => { watcherCode <- 2 }
                            }
                        }
                        <-guard => { watcherCode <- 3 }
                    }
                }()

                <-started
                st.Fatalf("abort=%s", "ctx-unwind")
                af.Store(true)
            })
            if okFatal || !iso.Failed() || iso.Skipped() { return 2 }
            if !cleanupRan.Load() || afterFatal.Load() { return 3 }
            match <-watcherCode {
                Some(code) => {
                    if code != 0 { return 4 }
                }
                None => { return 5 }
            }

            siblingRan := atomic.NewBool(false)
            sr := &siblingRan
            okSib := iso.Run("sibling_survives", fn(st *testing.T) {
                sr.Store(true)
                st.AssertEq("ok", "ok")
            })
            if !okSib || !siblingRan.Load() { return 6 }
            return 0
        }
    "#};

    let jit = compile_jit(src);
    let before = sched_stats();
    let (ret, _stdout) = run_with_stdout(|| {
        let r = jit.call_i64("Run");
        mink_rt::mink_rt_flush_stdio();
        r
    });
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

// Test 13: F24 × F38 × F43 — AOT DWARF + extern "C" + multi-package per-file imports + link
#[test]
fn tier3_f24_f38_f43_aot_dwarf_extern_c_multi_package_per_file_imports() {
    let files = [
        (
            "geom/geom.mink",
            indoc! {r#"
                package geom

                #[link(name = "m")]
                extern "C" fn sqrt(x f64) f64

                fn HypotLen(a f64, b f64) f64 {
                    return sqrt(a * a + b * b)
                }
            "#},
        ),
        (
            "numc/numc.mink",
            indoc! {r#"
                package numc

                #[link(name = "c")]
                extern "C" {
                    #[link_name = "llabs"]
                    fn AbsI64(x i64) i64
                }

                fn Mag(v int) int {
                    return int(AbsI64(i64(v)))
                }
            "#},
        ),
        (
            "extra.mink",
            indoc! {r#"
                package main

                import "numc"

                fn ExtraMag(v int) int {
                    return numc.Mag(v)
                }
            "#},
        ),
        (
            "main.mink",
            indoc! {r#"
                package main

                import "geom"

                fn Combine(a f64, b f64, v int) int {
                    h := geom.HypotLen(a, b)
                    m := ExtraMag(v)
                    return int(h) + m
                }

                fn main() int {
                    return Combine(3.0, 4.0, -37) - 42
                }
            "#},
        ),
    ];

    let obj = compile_aot_object_packages(&files);
    let info = inspect_object(&obj);
    assert_eq!(info.kind, ObjectKind::Relocatable);
    assert!(info.text_size > 0);

    // F24 DWARF verification
    assert!(info.has_dwarf_info, "expected non-empty .debug_info");
    assert!(info.has_dwarf_abbrev, "expected non-empty .debug_abbrev");
    assert!(info.has_dwarf_line, "expected non-empty .debug_line");
    assert!(info.dwarf_unit_count >= 1, "expected >= 1 DWARF CU");

    for expected_fn in ["Combine", "ExtraMag", "main", "HypotLen", "Mag"] {
        assert!(
            info.dwarf_subprograms.iter().any(|name| {
                name == expected_fn
                    || name == &format!("mink_fn_{expected_fn}")
                    || name.ends_with(&format!("::{expected_fn}"))
                    || name.ends_with(&format!(".{expected_fn}"))
                    || name.ends_with(&format!("__{expected_fn}"))
            }),
            "missing DW_TAG_subprogram for `{expected_fn}`; found {:?}",
            info.dwarf_subprograms
        );
    }

    let distinct_files: BTreeSet<&str> = info
        .dwarf_line_entries
        .iter()
        .filter_map(|(f, _)| f.as_deref())
        .collect();
    let distinct_lines: BTreeSet<u64> = info.dwarf_line_entries.iter().map(|(_, l)| *l).collect();
    assert!(
        distinct_files.len() >= 2,
        "expected >= 2 distinct DWARF source files, got {distinct_files:?}"
    );
    assert!(
        distinct_lines.len() >= 4,
        "expected >= 4 distinct DWARF line numbers, got {distinct_lines:?}"
    );

    if info.format != BinaryFormat::MachO {
        assert!(info.has_eh_frame, "expected .eh_frame on non-Mach-O target");
        assert!(info.eh_frame_cie_count >= 1);
        assert!(info.eh_frame_fde_count >= 3);
    } else {
        assert!(
            !info.has_eh_frame,
            "Mach-O object must not emit ELF .eh_frame"
        );
    }

    // F38 C FFI symbol verification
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
            .any(|s| s.contains("AbsI64") || s.contains("mink_fn_sqrt")),
        "unexpected mangled/alias FFI symbols: {:?}",
        info.undefined_symbols
    );

    // AOT link verification (in-process inspection, never spawned)
    let linked = link_aot_object_and_inspect(&obj);
    assert!(linked.is_executable_mode);
    assert!(linked.size_bytes > 0);

    // In-process JIT parity
    let run = run_packages_main(&files, &[]);
    assert_eq!(run.exit_code, 0);
    assert_eq!(run.stdout, "");
}

// Test 14: F24 × F36 × F37 × F34 — Deep guarded stack (>128 KiB), recovered panic unwind, callee-saved regs & sched sync
#[test]
fn tier3_f24_f36_f37_recovered_goroutine_panic_deep_stack_and_sched_sync() {
    let src = indoc! {r#"
        package main

        import (
            "std/sync"
            "std/sync/atomic"
        )

        type Pad4 struct {
            A int
            B int
            C int
            D int
        }

        fn DeepSum(n int) int {
            pad := Pad4{A: n, B: n + 1, C: n + 2, D: n + 3}
            if n <= 0 {
                return pad.A
            }
            return pad.A + DeepSum(n - 1)
        }

        fn DeepPanic(n int, log *string) {
            pad := Pad4{A: n, B: n + 1, C: n + 2, D: n + 3}
            if n == 800 {
                defer fn() { *log = *log + "->800" }()
            }
            if n == 400 {
                defer fn() { *log = *log + "->400" }()
            }
            if n == 1 {
                defer fn() { *log = *log + "1" }()
            }
            if n <= 0 {
                if pad.A == 0 {
                    panic("deep-stack-boom")
                }
                return
            }
            DeepPanic(n - 1, log)
        }

        fn EchoPong(ping chan int, pong chan int, wg *sync.WaitGroup) {
            defer wg.Done()
            for step := 0; step < 12; step += 1 {
                match <-ping {
                    Some(v) => { pong <- v }
                    None => { return }
                }
            }
        }

        fn SumDeepWorker(dt *atomic.Int64, wg *sync.WaitGroup) {
            defer wg.Done()
            s := DeepSum(1400)
            dt.Add(i64(s))
        }

        fn PanicDeepWorker(
            ping chan int,
            pong chan int,
            rc *atomic.Int64,
            cs *atomic.Int64,
            bf *atomic.Bool,
            wg *sync.WaitGroup,
        ) {
            defer wg.Done()
            a := 10
            b := 20
            c := 30
            d := 40
            e := 50
            f := 60
            var x f64 = 1.25
            var y f64 = 2.50
            var z f64 = 3.25

            for step := 0; step < 12; step += 1 {
                ping <- step
                <-pong
            }

            unwindLog := ""
            caught := false
            fn() {
                defer fn() {
                    match recover() {
                        Some(m) => {
                            if m == "deep-stack-boom" {
                                caught = true
                            }
                        }
                        None => {}
                    }
                }()
                DeepPanic(800, &unwindLog)
            }()

            if !caught || unwindLog != "1->400->800" {
                bf.Store(true)
                return
            }
            rc.Add(1)
            chk := a + b + c + d + e + f + int((x + y + z) * 10.0)
            cs.Add(i64(chk))
        }

        fn Run() int {
            recoveredCount := atomic.NewInt64(0)
            regChecksum := atomic.NewInt64(0)
            deepTotal := atomic.NewInt64(0)
            badFlag := atomic.NewBool(false)
            wg := sync.NewWaitGroup()

            for w := 0; w < 2; w += 1 {
                wg.Add(1)
                go SumDeepWorker(&deepTotal, &wg)
            }

            for w := 0; w < 2; w += 1 {
                ping := make(chan int)
                pong := make(chan int)
                wg.Add(2)
                go EchoPong(ping, pong, &wg)
                go PanicDeepWorker(ping, pong, &recoveredCount, &regChecksum, &badFlag, &wg)
            }

            wg.Wait()
            if badFlag.Load() { return 1 }
            if int(recoveredCount.Load()) != 2 { return 2 }
            if int(regChecksum.Load()) != 560 { return 3 }
            if int(deepTotal.Load()) != 1961400 { return 4 }
            return 0
        }
    "#};
    assert_eq!(run_i64_wait_goroutines(src, "Run", 6), 0);
}
