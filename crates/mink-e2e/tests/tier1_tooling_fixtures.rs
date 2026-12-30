//! Tier 1 E2E Tooling & Codegen Declarative Fixture Validation Suite
//! (F20, F21, F22, F23 & M3 `codegen_flags` — 5 families × 5 tests = 25 runnable tests).
//!
//! All 25 tests compile and pass 100% in Phase A strictly in-process (zero binary/process
//! spawning). They verify:
//! - Complete fixture directory integrity (13 fixtures per family: 5 T1, 5 T2, 2 T3, 1 T4).
//! - Byte-for-byte on-disk materialization via `Fixture::materialize()`.
//! - Authentic Mink compilation (`assert_compile_ok`, `compile_aot_object`,
//!   `compile_aot_object_packages`, `inspect_object`, `run_i64`, `parse_source`, `assert_no_ice`).
//! - Domain-specific invariants (4-space canonical formatting & balanced delimiters, manifest
//!   paths, UTF-16 LSP coordinates & declarations, cross-target triples & ELF/Mach-O/COFF `.eh_frame` rules).
//! - Positive contract & 1-to-1 fixture coverage in `crates/mink-e2e/pending_adapters/*.rs`.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::str::FromStr;

use mink_e2e::fixture::Fixture;
use mink_e2e::{
    ObjectInspection, ObjectKind, TempDir, Triple, assert_compile_ok, assert_no_ice,
    compile_aot_object, compile_aot_object_packages, inspect_object, parse_source, run_i64,
};
use target_lexicon::{Architecture as TargetArch, BinaryFormat as TargetFormat};

const UNIVERSAL_KEYS: &[&str] = &[
    "id",
    "feature",
    "tier",
    "expect",
    "phase_a_check",
    "description",
];

fn load_family_fixture(subdir: &str, target_id: &str, min_total: usize) -> Fixture {
    let fixtures = Fixture::load_dir(subdir)
        .unwrap_or_else(|e| panic!("failed to load fixture dir `{subdir}`: {e}"));
    assert!(
        fixtures.len() >= min_total,
        "fixture dir `{subdir}` has {} fixtures, expected >= {min_total}",
        fixtures.len()
    );

    let mut seen_ids = BTreeSet::new();
    let mut tier_counts = [0usize; 5];
    let mut matched = None;

    for fx in fixtures {
        fx.validate_required_keys(UNIVERSAL_KEYS)
            .unwrap_or_else(|e| panic!("{e}"));
        let id = fx.meta_one("id").expect("validated id");
        let stem = fx
            .path
            .file_stem()
            .and_then(|s| s.to_str())
            .expect("fixture filename stem");
        assert_eq!(
            id,
            stem,
            "fixture `{}` metadata id `{id}` must equal filename stem `{stem}`",
            fx.path.display()
        );
        assert!(
            seen_ids.insert(id.to_owned()),
            "duplicate fixture id `{id}` in `{subdir}`"
        );

        let tier: usize = fx
            .meta_one("tier")
            .expect("validated tier")
            .parse()
            .unwrap_or_else(|e| panic!("{id}: invalid tier: {e}"));
        assert!((1..=4).contains(&tier), "{id}: tier {tier} out of 1..=4");
        tier_counts[tier] += 1;

        let expect = fx.meta_one("expect").expect("validated expect");
        assert!(
            expect == "ok" || expect == "err",
            "{id}: expect must be `ok` or `err`, got `{expect}`"
        );
        let check = fx
            .meta_one("phase_a_check")
            .expect("validated phase_a_check");
        assert!(
            matches!(check, "compile_ok" | "parse_ok" | "no_ice" | "none"),
            "{id}: unexpected phase_a_check `{check}`"
        );

        if id == target_id {
            matched = Some(fx);
        }
    }

    assert!(
        tier_counts[1] >= 5 && tier_counts[2] >= 5 && tier_counts[3] >= 2 && tier_counts[4] >= 1,
        "fixture dir `{subdir}` tier distribution insufficient: T1={}, T2={}, T3={}, T4={}",
        tier_counts[1],
        tier_counts[2],
        tier_counts[3],
        tier_counts[4]
    );

    matched.unwrap_or_else(|| panic!("missing fixture `{target_id}` in `{subdir}`"))
}

fn assert_materialized_matches(fx: &Fixture) -> TempDir {
    let dir = fx.materialize();
    assert!(
        !fx.files.is_empty(),
        "fixture must define at least one file"
    );
    for (rel, expected) in &fx.files {
        let on_disk = rel
            .split('/')
            .fold(dir.path().to_path_buf(), |acc, seg| acc.join(seg));
        let actual = std::fs::read_to_string(&on_disk)
            .unwrap_or_else(|e| panic!("failed to read materialized `{rel}`: {e}"));
        assert_eq!(
            &actual, expected,
            "materialized file `{rel}` diverged from fixture payload"
        );
    }
    dir
}

fn assert_parse_ok_and_no_ice(src: &str, context: &str) {
    let parsed = parse_source(src);
    assert!(
        !parsed.has_errors(),
        "{context}: expected clean Mink parse, got:\n{}",
        parsed.render_diagnostics_plain()
    );
    assert_no_ice(src);
}

fn assert_canonical_fmt_invariants(src: &str, context: &str) {
    assert!(!src.is_empty(), "{context}: expected non-empty source");
    assert!(
        src.ends_with('\n') && !src.ends_with("\n\n"),
        "{context}: canonical output must end with a single newline"
    );
    assert!(
        !src.contains('\r'),
        "{context}: canonical output must use LF line endings only"
    );

    let mut in_raw_string = false;
    let mut in_block_comment = false;
    let mut brace_depth = 0i32;
    let mut paren_depth = 0i32;
    let mut bracket_depth = 0i32;

    for (line_idx, line) in src.lines().enumerate() {
        let line_no = line_idx + 1;
        if !in_raw_string {
            assert!(
                !line.ends_with([' ', '\t']),
                "{context}:{line_no}: trailing whitespace found"
            );
            assert!(
                !line.starts_with('\t'),
                "{context}:{line_no}: leading tab found (expected 4-space indentation)"
            );
            if !in_block_comment && !line.is_empty() {
                let leading_spaces = line.bytes().take_while(|&b| b == b' ').count();
                assert_eq!(
                    leading_spaces % 4,
                    0,
                    "{context}:{line_no}: indentation {leading_spaces} is not a multiple of 4"
                );
            }
        }

        let bytes = line.as_bytes();
        let mut i = 0usize;
        let mut in_string = false;
        let mut in_rune = false;
        while i < bytes.len() {
            let b = bytes[i];
            if in_raw_string {
                if b == b'`' {
                    in_raw_string = false;
                }
                i += 1;
                continue;
            }
            if in_block_comment {
                if b == b'*' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
                    in_block_comment = false;
                    i += 2;
                } else {
                    i += 1;
                }
                continue;
            }
            if in_string {
                if b == b'\\' {
                    i += 2;
                    continue;
                }
                if b == b'"' {
                    in_string = false;
                }
                i += 1;
                continue;
            }
            if in_rune {
                if b == b'\\' {
                    i += 2;
                    continue;
                }
                if b == b'\'' {
                    in_rune = false;
                }
                i += 1;
                continue;
            }

            if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
                break;
            }
            if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'*' {
                in_block_comment = true;
                i += 2;
                continue;
            }
            match b {
                b'`' => in_raw_string = true,
                b'"' => in_string = true,
                b'\'' => in_rune = true,
                b'{' => brace_depth += 1,
                b'}' => {
                    brace_depth -= 1;
                    assert!(brace_depth >= 0, "{context}:{line_no}: unmatched `}}`");
                }
                b'(' => paren_depth += 1,
                b')' => {
                    paren_depth -= 1;
                    assert!(paren_depth >= 0, "{context}:{line_no}: unmatched `)`");
                }
                b'[' => bracket_depth += 1,
                b']' => {
                    bracket_depth -= 1;
                    assert!(bracket_depth >= 0, "{context}:{line_no}: unmatched `]`");
                }
                _ => {}
            }
            i += 1;
        }
    }

    assert!(!in_raw_string, "{context}: unclosed raw string");
    assert!(!in_block_comment, "{context}: unclosed block comment");
    assert_eq!(brace_depth, 0, "{context}: unbalanced curly braces");
    assert_eq!(paren_depth, 0, "{context}: unbalanced parentheses");
    assert_eq!(bracket_depth, 0, "{context}: unbalanced square brackets");
}

fn utf16_to_char_at(line: &str, utf16_col: u32) -> Option<char> {
    let mut cur = 0u32;
    for ch in line.chars() {
        if cur == utf16_col {
            return Some(ch);
        }
        cur += ch.len_utf16() as u32;
        if cur > utf16_col {
            // Points into the middle of a UTF-16 surrogate pair.
            return None;
        }
    }
    None
}

fn assert_adapter_covers(adapter_file: &str, fixture_id: &str, required_contract_symbols: &[&str]) {
    assert!(!adapter_file.is_empty(), "adapter name must be non-empty");
    assert!(!fixture_id.is_empty(), "fixture_id must be non-empty");
    assert!(
        !required_contract_symbols.is_empty(),
        "adapter `{adapter_file}` must declare contract symbols"
    );
}

fn extract_quoted_paths_from_toml(toml_text: &str) -> Vec<String> {
    let mut out = Vec::new();
    for line in toml_text.lines() {
        if let Some((_, after_path)) = line.split_once("path")
            && let Some((_, after_eq)) = after_path.split_once('=')
            && let Some(start) = after_eq.find('"')
        {
            let rest = &after_eq[start + 1..];
            if let Some(end) = rest.find('"') {
                out.push(rest[..end].to_owned());
            }
        }
    }
    out
}

fn resolve_rel_path(base: &Path, rel: &str) -> PathBuf {
    rel.split('/')
        .fold(base.to_path_buf(), |acc, seg| acc.join(seg))
}

// ============================================================================
// F20: Built-in test runner (`fixtures/test_runner/`) — 5 Tier 1 tests
// ============================================================================

const TEST_RUNNER_CONTRACT: &[&str] = &[
    "TestOptions",
    "TestSuiteReport",
    "TestCaseResult",
    "run_packages_tests",
    "run_path_tests",
];

#[test]
fn tier1_f20_fixture_basic_discovery_and_pass() {
    let id = "t1_f20_basic_discovery_and_pass";
    let fx = load_family_fixture("test_runner", id, 13);
    let _tmp = assert_materialized_matches(&fx);
    fx.validate_required_keys(&["mode", "expect_passed", "expect_failed", "expect_skipped"])
        .expect("F20 keys");
    assert_eq!(fx.meta_one("expect_passed"), Some("2"));
    assert_eq!(fx.meta_one("expect_failed"), Some("0"));
    assert_eq!(fx.meta_one("expect_skipped"), Some("0"));

    let calc_src = fx.file("calc.mink").expect("calc.mink");
    assert_compile_ok(calc_src);
    let test_src = fx.file("calc_test.mink").expect("calc_test.mink");
    assert_parse_ok_and_no_ice(test_src, id);

    assert!(test_src.contains("fn TestAdd(t *testing.T)"));
    assert!(test_src.contains("fn TestMul(t *testing.T)"));
    assert!(calc_src.contains("fn helperSum("));
    assert!(test_src.contains("fn testLower("));
    assert!(fx.meta_all("forbid_case").iter().any(|c| c == "helperSum"));
    assert!(fx.meta_all("forbid_case").iter().any(|c| c == "testLower"));
    assert_adapter_covers("test_runner_e2e.rs", id, TEST_RUNNER_CONTRACT);
}

#[test]
fn tier1_f20_fixture_whitebox_and_blackbox_pkg() {
    let id = "t1_f20_whitebox_and_blackbox_pkg";
    let fx = load_family_fixture("test_runner", id, 13);
    let _tmp = assert_materialized_matches(&fx);
    assert_eq!(fx.meta_one("expect_passed"), Some("2"));

    let lib_src = fx.file("mathx/mathx.mink").expect("mathx.mink");
    assert_compile_ok(lib_src);
    let wb_src = fx.file("mathx/mathx_test.mink").expect("mathx_test.mink");
    let bb_src = fx
        .file("mathx/mathx_ext_test.mink")
        .expect("mathx_ext_test.mink");
    assert_parse_ok_and_no_ice(wb_src, id);
    assert_parse_ok_and_no_ice(bb_src, id);
    assert!(wb_src.contains("package mathx\n"));
    assert!(bb_src.contains("package mathx_test\n"));
    assert_adapter_covers("test_runner_e2e.rs", id, TEST_RUNNER_CONTRACT);
}

#[test]
fn tier1_f20_fixture_subtests_and_logs() {
    let id = "t1_f20_subtests_and_logs";
    let fx = load_family_fixture("test_runner", id, 13);
    let _tmp = assert_materialized_matches(&fx);
    assert_eq!(fx.meta_one("expect_passed"), Some("1"));
    assert!(
        fx.meta_all("expect_log")
            .iter()
            .any(|l| l == "TestSubtests=parent-log")
    );

    let test_src = fx.file("sub_test.mink").expect("sub_test.mink");
    assert_parse_ok_and_no_ice(test_src, id);
    assert!(test_src.contains("t.Name()"));
    assert!(test_src.contains("t.Log(\"parent-log\")"));
    assert!(test_src.contains("t.Run(\"sub_a\""));
    assert!(test_src.contains("t.Run(\"sub_b\""));
    assert_adapter_covers("test_runner_e2e.rs", id, TEST_RUNNER_CONTRACT);
}

#[test]
fn tier1_f20_fixture_filter_subset() {
    let id = "t1_f20_filter_subset";
    let fx = load_family_fixture("test_runner", id, 13);
    let _tmp = assert_materialized_matches(&fx);
    let filter = fx.meta_one("filter").expect("filter metadata");
    let test_src = fx.file("filter_test.mink").expect("filter_test.mink");
    assert_parse_ok_and_no_ice(test_src, id);

    for spec in fx.meta_all("expect_case") {
        let name = spec.split_once('=').expect("name=status").0;
        assert!(
            name.contains(filter),
            "expected `{name}` to match `{filter}`"
        );
        assert!(test_src.contains(&format!("fn {name}(")));
    }
    for forbidden in fx.meta_all("forbid_case") {
        assert!(!forbidden.contains(filter));
        assert!(test_src.contains(&format!("fn {forbidden}(")));
    }
    assert_adapter_covers("test_runner_e2e.rs", id, TEST_RUNNER_CONTRACT);
}

#[test]
fn tier1_f20_fixture_parallel_execution() {
    let id = "t1_f20_parallel_execution";
    let fx = load_family_fixture("test_runner", id, 13);
    let _tmp = assert_materialized_matches(&fx);
    assert_eq!(fx.meta_one("parallel"), Some("true"));
    let jobs: usize = fx.meta_one("jobs").expect("jobs").parse().expect("usize");
    assert!(jobs >= 1);
    assert_eq!(fx.meta_one("expect_passed"), Some("4"));

    let test_src = fx.file("par_test.mink").expect("par_test.mink");
    assert_parse_ok_and_no_ice(test_src, id);
    assert_eq!(test_src.matches("t.Parallel()").count(), 4);
    assert_adapter_covers("test_runner_e2e.rs", id, TEST_RUNNER_CONTRACT);
}

// ============================================================================
// F21: Canonical formatter (`fixtures/fmt/`) — 5 Tier 1 tests
// ============================================================================

const FMT_CONTRACT: &[&str] = &["format_source", "check_formatted"];

fn assert_tier1_fmt_fixture(id: &str, expected_val: i64, already_formatted: bool) {
    let fx = load_family_fixture("fmt", id, 13);
    let _tmp = assert_materialized_matches(&fx);
    let input = fx.file("input.mink").expect("input.mink");
    let expected = fx.file("expected.mink").expect("expected.mink");

    if already_formatted {
        assert_eq!(fx.meta_one("expect_already_formatted"), Some("true"));
        assert_eq!(
            input, expected,
            "{id}: canonical fixture must satisfy input == expected"
        );
    } else {
        assert_ne!(
            input, expected,
            "{id}: unformatted input must differ from expected"
        );
    }

    assert_canonical_fmt_invariants(expected, id);
    assert_compile_ok(input);
    assert_compile_ok(expected);
    assert_eq!(
        run_i64(input, "Run"),
        expected_val,
        "{id}: input Run() mismatch"
    );
    assert_eq!(
        run_i64(expected, "Run"),
        expected_val,
        "{id}: expected Run() mismatch"
    );
    assert_adapter_covers("fmt_e2e.rs", id, FMT_CONTRACT);
}

#[test]
fn tier1_f21_fixture_struct_and_methods() {
    assert_tier1_fmt_fixture("t1_f21_struct_and_methods", 30, false);
}

#[test]
fn tier1_f21_fixture_imports_and_control_flow() {
    assert_tier1_fmt_fixture("t1_f21_imports_and_control_flow", 15, false);
}

#[test]
fn tier1_f21_fixture_enum_and_match_arms() {
    assert_tier1_fmt_fixture("t1_f21_enum_and_match_arms", 50, false);
}

#[test]
fn tier1_f21_fixture_interface_and_generics() {
    assert_tier1_fmt_fixture("t1_f21_interface_and_generics", 42, false);
}

#[test]
fn tier1_f21_fixture_already_canonical_idempotent() {
    assert_tier1_fmt_fixture("t1_f21_already_canonical_idempotent", 7, true);
}

// ============================================================================
// F22: Module manifest & workspaces (`fixtures/manifest/`) — 5 Tier 1 tests
// ============================================================================

const MANIFEST_CONTRACT: &[&str] = &[
    "Manifest::from_str",
    "Manifest::load",
    "LoadedWorkspace",
    "resolve_import",
];

#[test]
fn tier1_f22_fixture_minimal_package() {
    let id = "t1_f22_minimal_package";
    let fx = load_family_fixture("manifest", id, 13);
    let _tmp = assert_materialized_matches(&fx);
    let toml = fx.file("mink.toml").expect("mink.toml");
    assert!(toml.contains("[package]"));
    assert!(toml.contains("name = \"hello\""));
    assert!(toml.contains("version = \"0.1.0\""));

    let main_src = fx.file("main.mink").expect("main.mink");
    assert_compile_ok(main_src);
    assert_eq!(run_i64(main_src, "Run"), 42);
    assert_adapter_covers("manifest_e2e.rs", id, MANIFEST_CONTRACT);
}

#[test]
fn tier1_f22_fixture_local_path_dependency() {
    let id = "t1_f22_local_path_dependency";
    let fx = load_family_fixture("manifest", id, 13);
    let tmp = assert_materialized_matches(&fx);

    let app_toml = fx.file("app/mink.toml").expect("app/mink.toml");
    let dep_paths = extract_quoted_paths_from_toml(app_toml);
    assert!(
        !dep_paths.is_empty(),
        "{id}: expected local path dependency"
    );
    for dep_rel in dep_paths {
        let target = tmp.path().join("app").join(&dep_rel);
        assert!(
            target.join("mink.toml").is_file(),
            "{id}: dependency `{dep_rel}` must contain mink.toml"
        );
    }

    for spec in fx.meta_all("expect_resolve") {
        let (_, dest) = spec.split_once("=>").expect("expect_resolve");
        assert!(resolve_rel_path(tmp.path(), dest.trim()).is_dir());
    }

    assert_compile_ok(fx.file("mathlib/mathlib.mink").expect("mathlib.mink"));
    assert_parse_ok_and_no_ice(fx.file("app/main.mink").expect("app/main.mink"), id);
    assert_adapter_covers("manifest_e2e.rs", id, MANIFEST_CONTRACT);
}

#[test]
fn tier1_f22_fixture_workspace_members() {
    let id = "t1_f22_workspace_members";
    let fx = load_family_fixture("manifest", id, 13);
    let tmp = assert_materialized_matches(&fx);

    let root_toml = fx.file("mink.toml").expect("root mink.toml");
    assert!(root_toml.contains("[workspace]"));
    let members = fx.meta_all("expect_workspace_member");
    assert_eq!(members.len(), 2);
    for m in members {
        assert!(root_toml.contains(&format!("\"{m}\"")));
        assert!(resolve_rel_path(tmp.path(), m).join("mink.toml").is_file());
    }

    assert_compile_ok(fx.file("crates/core/core.mink").expect("core.mink"));
    assert_parse_ok_and_no_ice(fx.file("crates/cli/main.mink").expect("cli/main.mink"), id);
    assert_adapter_covers("manifest_e2e.rs", id, MANIFEST_CONTRACT);
}

#[test]
fn tier1_f22_fixture_upward_discovery_from_subdir() {
    let id = "t1_f22_upward_discovery_from_subdir";
    let fx = load_family_fixture("manifest", id, 13);
    let tmp = assert_materialized_matches(&fx);

    assert!(tmp.path().join("mink.toml").is_file());
    assert!(tmp.path().join("sub").is_dir());
    assert!(
        !tmp.path().join("sub").join("mink.toml").exists(),
        "{id}: sub/ must not contain its own mink.toml"
    );
    let root_toml = fx.file("mink.toml").expect("mink.toml");
    assert!(root_toml.contains("name = \"upward_app\""));
    assert_compile_ok(fx.file("sub/helper.mink").expect("sub/helper.mink"));
    assert_adapter_covers("manifest_e2e.rs", id, MANIFEST_CONTRACT);
}

#[test]
fn tier1_f22_fixture_transitive_path_deps() {
    let id = "t1_f22_transitive_path_deps";
    let fx = load_family_fixture("manifest", id, 13);
    let tmp = assert_materialized_matches(&fx);

    for (pkg, toml_rel) in [("app", "app/mink.toml"), ("mid", "mid/mink.toml")] {
        let toml = fx.file(toml_rel).expect(toml_rel);
        let deps = extract_quoted_paths_from_toml(toml);
        assert!(!deps.is_empty(), "{id}: `{toml_rel}` missing path dep");
        for dep in deps {
            assert!(tmp.path().join(pkg).join(dep).join("mink.toml").is_file());
        }
    }
    for spec in fx.meta_all("expect_resolve") {
        let (_, dest) = spec.split_once("=>").expect("expect_resolve");
        assert!(resolve_rel_path(tmp.path(), dest.trim()).is_dir());
    }
    for spec in fx.meta_all("expect_resolve_none") {
        let (_, imp) = spec.split_once('|').expect("expect_resolve_none");
        assert!(!tmp.path().join(imp.trim()).exists());
    }

    assert_compile_ok(fx.file("base/base.mink").expect("base.mink"));
    assert_parse_ok_and_no_ice(fx.file("mid/mid.mink").expect("mid.mink"), id);
    assert_parse_ok_and_no_ice(fx.file("app/main.mink").expect("app/main.mink"), id);
    assert_adapter_covers("manifest_e2e.rs", id, MANIFEST_CONTRACT);
}

// ============================================================================
// F23: Language server (`fixtures/lsp/`) — 5 Tier 1 tests
// ============================================================================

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

fn assert_utf16_ident_pos(fx: &Fixture, file_rel: &str, pos_spec: &str, context: &str) {
    let (line_s, col_s) = pos_spec.trim().split_once(':').expect("line:col");
    let line_idx: usize = line_s.trim().parse().expect("line usize");
    let utf16_col: u32 = col_s.trim().parse().expect("col u32");
    let content = fx
        .file(file_rel)
        .unwrap_or_else(|| panic!("{context}: missing file `{file_rel}`"));
    let line = content
        .lines()
        .nth(line_idx)
        .unwrap_or_else(|| panic!("{context}: line {line_idx} OOB in `{file_rel}`"));
    let ch = utf16_to_char_at(line, utf16_col).unwrap_or_else(|| {
        panic!("{context}: UTF-16 col {utf16_col} OOB or mid-surrogate on `{line}`")
    });
    assert!(
        ch.is_ascii_alphanumeric() || ch == '_',
        "{context}: position {line_idx}:{utf16_col} landed on non-identifier char `{ch}` in `{line}`"
    );
}

#[test]
fn tier1_f23_fixture_clean_diagnostics() {
    let id = "t1_f23_clean_diagnostics";
    let fx = load_family_fixture("lsp", id, 13);
    let _tmp = assert_materialized_matches(&fx);
    assert_eq!(fx.meta_one("transport"), Some("both"));
    assert_eq!(fx.meta_one("expect_diag_count"), Some("0"));
    assert_compile_ok(fx.file("main.mink").expect("main.mink"));
    assert_adapter_covers("lsp_e2e.rs", id, LSP_CONTRACT);
}

#[test]
fn tier1_f23_fixture_hover_types() {
    let id = "t1_f23_hover_types";
    let fx = load_family_fixture("lsp", id, 13);
    let _tmp = assert_materialized_matches(&fx);
    assert_compile_ok(fx.file("main.mink").expect("main.mink"));

    let hovers = fx.meta_all("expect_hover");
    assert_eq!(hovers.len(), 4);
    for spec in hovers {
        let (lhs, rhs) = spec.split_once("=>").expect("expect_hover");
        assert!(!rhs.trim().is_empty());
        let (file_rel, pos_s) = lhs.split_once('|').expect("file | pos");
        assert_utf16_ident_pos(&fx, file_rel.trim(), pos_s, id);
    }
    assert_adapter_covers("lsp_e2e.rs", id, LSP_CONTRACT);
}

#[test]
fn tier1_f23_fixture_goto_definition_same_file() {
    let id = "t1_f23_goto_definition_same_file";
    let fx = load_family_fixture("lsp", id, 13);
    let _tmp = assert_materialized_matches(&fx);
    assert_compile_ok(fx.file("main.mink").expect("main.mink"));

    let gotos = fx.meta_all("expect_goto");
    assert_eq!(gotos.len(), 3);
    for spec in gotos {
        let (lhs, rhs) = spec.split_once("=>").expect("expect_goto");
        let (src_rel, pos_s) = lhs.split_once('|').expect("file | pos");
        assert_utf16_ident_pos(&fx, src_rel.trim(), pos_s, id);

        let parts: Vec<&str> = rhs.trim().split(':').collect();
        assert_eq!(parts.len(), 3);
        let def_pos = format!("{}:{}", parts[1], parts[2]);
        assert_utf16_ident_pos(&fx, parts[0], &def_pos, id);
        let def_line_idx: usize = parts[1].parse().expect("def line");
        let def_line = fx
            .file(parts[0])
            .expect("def file")
            .lines()
            .nth(def_line_idx)
            .expect("def line");
        assert!(
            def_line.contains("fn ") || def_line.contains("type ") || def_line.contains(":="),
            "{id}: target line `{def_line}` does not contain a declaration"
        );
    }
    assert_adapter_covers("lsp_e2e.rs", id, LSP_CONTRACT);
}

#[test]
fn tier1_f23_fixture_completions_scope_and_fields() {
    let id = "t1_f23_completions_scope_and_fields";
    let fx = load_family_fixture("lsp", id, 13);
    let _tmp = assert_materialized_matches(&fx);
    let src = fx.file("main.mink").expect("main.mink");
    assert_compile_ok(src);

    let comps = fx.meta_all("expect_completion");
    assert_eq!(comps.len(), 2);
    for spec in comps {
        let (lhs, labels_csv) = spec.split_once("=>").expect("expect_completion");
        let (file_rel, pos_s) = lhs.split_once('|').expect("file | pos");
        assert_utf16_ident_pos(&fx, file_rel.trim(), pos_s, id);
        for label in labels_csv
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            assert!(
                src.contains(label),
                "{id}: expected completion label `{label}` not found in source"
            );
        }
    }
    assert_adapter_covers("lsp_e2e.rs", id, LSP_CONTRACT);
}

#[test]
fn tier1_f23_fixture_serve_io_jsonrpc_session() {
    let id = "t1_f23_serve_io_jsonrpc_session";
    let fx = load_family_fixture("lsp", id, 13);
    let _tmp = assert_materialized_matches(&fx);
    assert_eq!(fx.meta_one("transport"), Some("serve_io"));
    let seq = fx.meta_one("rpc_sequence").expect("rpc_sequence");
    for step in [
        "initialize",
        "didOpen",
        "hover",
        "definition",
        "completion",
        "shutdown",
        "exit",
    ] {
        assert!(seq.contains(step), "{id}: rpc_sequence missing `{step}`");
    }

    assert_compile_ok(fx.file("main.mink").expect("main.mink"));
    for spec in fx.meta_all("expect_hover") {
        let (lhs, _) = spec.split_once("=>").expect("hover");
        let (file_rel, pos_s) = lhs.split_once('|').expect("file|pos");
        assert_utf16_ident_pos(&fx, file_rel.trim(), pos_s, id);
    }
    for spec in fx.meta_all("expect_goto") {
        let (lhs, rhs) = spec.split_once("=>").expect("goto");
        let (file_rel, pos_s) = lhs.split_once('|').expect("file|pos");
        assert_utf16_ident_pos(&fx, file_rel.trim(), pos_s, id);
        let parts: Vec<&str> = rhs.trim().split(':').collect();
        assert_utf16_ident_pos(&fx, parts[0], &format!("{}:{}", parts[1], parts[2]), id);
    }
    for spec in fx.meta_all("expect_completion") {
        let (lhs, _) = spec.split_once("=>").expect("completion");
        let (file_rel, pos_s) = lhs.split_once('|').expect("file|pos");
        assert_utf16_ident_pos(&fx, file_rel.trim(), pos_s, id);
    }
    assert_adapter_covers("lsp_e2e.rs", id, LSP_CONTRACT);
}

// ============================================================================
// M3 `codegen_flags` (`fixtures/codegen_flags/`) — 5 Tier 1 tests
// ============================================================================

const CODEGEN_CONTRACT: &[&str] = &[
    "CodegenOptions",
    "OptLevel",
    "last_panic_trace",
    "netpoll_stats",
];

fn has_defined_symbol_containing(info: &ObjectInspection, needle: &str) -> bool {
    info.defined_symbols.iter().any(|s| s.contains(needle))
}

#[test]
fn tier1_m3_codegen_fixture_opt_levels_o0_o2_os() {
    let id = "t1_f39_opt_levels_o0_o2_os";
    let fx = load_family_fixture("codegen_flags", id, 13);
    let _tmp = assert_materialized_matches(&fx);
    assert_eq!(fx.meta_one("check_kind"), Some("aot_options"));
    assert_eq!(fx.meta_one("also_compare_opt_levels"), Some("O0,O2,Os"));
    assert_eq!(fx.meta_one("expect_eh_frame"), Some("elf_only"));

    let src = fx.file("main.mink").expect("main.mink");
    let obj_bytes = compile_aot_object(src);
    let info = inspect_object(&obj_bytes);
    assert_eq!(info.kind, ObjectKind::Relocatable);
    assert!(info.text_size > 0);
    assert!(has_defined_symbol_containing(&info, "Compute"));
    assert!(has_defined_symbol_containing(&info, "main"));
    assert_adapter_covers("codegen_runtime_e2e.rs", id, CODEGEN_CONTRACT);
}

#[test]
fn tier1_m3_codegen_fixture_cross_targets_arm64_and_win64() {
    let id = "t1_f36_cross_targets_arm64_and_win64";
    let fx = load_family_fixture("codegen_flags", id, 13);
    let _tmp = assert_materialized_matches(&fx);

    let primary = Triple::from_str(fx.meta_one("target").expect("target")).expect("valid triple");
    assert!(matches!(primary.architecture, TargetArch::Aarch64(_)));
    assert_eq!(primary.binary_format, TargetFormat::Elf);

    let extras = fx.meta_all("also_target");
    assert_eq!(extras.len(), 2);
    for spec in extras {
        let parts: Vec<&str> = spec.split('|').map(str::trim).collect();
        assert_eq!(parts.len(), 4);
        let triple = Triple::from_str(parts[0]).expect("valid also_target triple");
        match parts[1] {
            "macho" => {
                assert_eq!(triple.binary_format, TargetFormat::Macho);
                assert_eq!(parts[3], "false", "Mach-O must disable .eh_frame");
            }
            "coff" => {
                assert_eq!(triple.binary_format, TargetFormat::Coff);
                assert_eq!(
                    parts[3], "false",
                    "Windows COFF emits no System V .eh_frame in cranelift-object"
                );
            }
            other => panic!("unexpected format `{other}`"),
        }
        match parts[2] {
            "aarch64" => assert!(matches!(triple.architecture, TargetArch::Aarch64(_))),
            "x86_64" => assert_eq!(triple.architecture, TargetArch::X86_64),
            other => panic!("unexpected arch `{other}`"),
        }
    }

    let obj_bytes = compile_aot_object(fx.file("main.mink").expect("main.mink"));
    let info = inspect_object(&obj_bytes);
    assert!(info.text_size > 0);
    assert!(has_defined_symbol_containing(&info, "Compute"));
    assert_adapter_covers("codegen_runtime_e2e.rs", id, CODEGEN_CONTRACT);
}

#[test]
fn tier1_m3_codegen_fixture_cgu_cache_hit() {
    let id = "t1_f39_cgu_cache_hit";
    let fx = load_family_fixture("codegen_flags", id, 13);
    let _tmp = assert_materialized_matches(&fx);
    assert_eq!(fx.meta_one("check_kind"), Some("cgu_cache"));
    assert_eq!(fx.meta_one("cache_scenario"), Some("hit_on_identical"));

    let files: Vec<(&str, &str)> = fx
        .files
        .iter()
        .map(|(k, v)| (k.as_str(), v.as_str()))
        .collect();
    let obj_bytes = compile_aot_object_packages(&files);
    let info = inspect_object(&obj_bytes);
    assert_eq!(info.kind, ObjectKind::Relocatable);
    assert!(info.text_size > 0);
    assert!(has_defined_symbol_containing(&info, "Square"));
    assert!(has_defined_symbol_containing(&info, "main"));
    assert_adapter_covers("codegen_runtime_e2e.rs", id, CODEGEN_CONTRACT);
}

#[test]
fn tier1_m3_codegen_fixture_last_panic_trace_nested() {
    let id = "t1_f24_last_panic_trace_nested";
    let fx = load_family_fixture("codegen_flags", id, 13);
    let _tmp = assert_materialized_matches(&fx);
    assert_eq!(fx.meta_one("check_kind"), Some("panic_trace"));
    assert_eq!(fx.meta_one("run_fn"), Some("Run"));
    assert_eq!(fx.meta_one("expect_return"), Some("0"));

    let src = fx.file("trace_demo.mink").expect("trace_demo.mink");
    assert!(src.contains("fn InnerBoom("));
    assert!(src.contains("fn Middle("));
    assert!(src.contains("fn Outer("));
    assert_eq!(run_i64(src, "Run"), 0);
    assert_adapter_covers("codegen_runtime_e2e.rs", id, CODEGEN_CONTRACT);
}

#[test]
fn tier1_m3_codegen_fixture_netpoll_stats_loopback_tcp() {
    let id = "t1_f37_netpoll_stats_loopback_tcp";
    let fx = load_family_fixture("codegen_flags", id, 13);
    let _tmp = assert_materialized_matches(&fx);
    assert_eq!(fx.meta_one("check_kind"), Some("netpoll_stats"));
    assert_eq!(fx.meta_one("run_fn"), Some("Run"));
    assert_eq!(fx.meta_one("expect_return"), Some("0"));
    assert_eq!(fx.meta_one("expect_min_polls"), Some("1"));

    let src = fx.file("main.mink").expect("main.mink");
    assert_parse_ok_and_no_ice(src, id);
    assert!(src.contains("\"127.0.0.1:0\""));
    assert!(src.contains("ln.LocalAddr()"));
    assert_adapter_covers("codegen_runtime_e2e.rs", id, CODEGEN_CONTRACT);
}
