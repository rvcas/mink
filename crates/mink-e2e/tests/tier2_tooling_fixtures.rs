//! Tier 2 E2E Tooling & Codegen Declarative Fixture Validation Suite
//! (F20, F21, F22, F23 & M3 `codegen_flags` — 5 families × 5 tests = 25 runnable tests).
//!
//! All 25 tests compile and pass 100% in Phase A strictly in-process (zero binary/process
//! spawning, zero third-party library tests). They verify:
//! - Complete fixture directory integrity (13 fixtures per family: 5 T1, 5 T2, 2 T3, 1 T4)
//!   and Tier 2 negative/boundary metadata contracts.
//! - Byte-for-byte on-disk materialization via `Fixture::materialize()`.
//! - Live Mink compiler, parser, sema, driver, `mink_span::SourceMap`/`LineIndex`, JIT,
//!   and AOT (`object` + `gimli`) behavior on Tier 2 boundary & error inputs.
//! - 1-to-1 fixture registration (`COVERED_FIXTURES`) and contracted symbol coverage in
//!   `crates/mink-e2e/pending_adapters/*.rs`.

use std::collections::BTreeSet;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::time::Duration;

use mink_e2e::fixture::Fixture;
use mink_e2e::{
    CompileOutput, DiagSummary, FileId, ObjectInspection, ObjectKind, Severity, TempDir, Triple,
    assert_compile_ok, assert_diag_code, assert_diag_contains, assert_no_ice, assert_packages_err,
    check_path, check_source_named, compile_aot_object, compile_aot_object_packages,
    inspect_object, parse_source, run_i64, run_i64_1, run_i64_2, run_packages_main, sched_stats,
    wait_for_sched_completed,
};
use mink_span::{LineCol, Utf16LineCol};
use target_lexicon::{Architecture as TargetArch, BinaryFormat as TargetFormat};

const UNIVERSAL_KEYS: &[&str] = &[
    "id",
    "feature",
    "tier",
    "expect",
    "phase_a_check",
    "description",
];

fn load_tier2_fixture(subdir: &str, target_id: &str, min_total: usize) -> Fixture {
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
            assert_eq!(
                tier, 2,
                "{id}: expected tier 2 fixture in `{subdir}`, got tier {tier}"
            );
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

fn assert_test_only_dir_excluded_by_driver(dir: &Path, context: &str) {
    let out = catch_unwind(AssertUnwindSafe(|| check_path(dir)))
        .unwrap_or_else(|_| panic!("{context}: compiler ICE in check_path({})", dir.display()));
    assert!(
        out.has_errors(),
        "{context}: expected check_path on *_test.mink-only dir to fail"
    );
    let summary = DiagSummary::from_output(&out);
    assert!(
        summary.has_code("E0001"),
        "{context}: expected E0001 for *_test.mink-only dir, got {:?}\n{}",
        summary.codes,
        summary.plain
    );
    assert!(
        summary.contains("_test.mink"),
        "{context}: expected diagnostic to mention `_test.mink`, got:\n{}",
        summary.plain
    );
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
    assert!(
        !src.contains("\n\n\n"),
        "{context}: canonical output must collapse consecutive blank lines"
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
                    i += 1;
                    if i < bytes.len() {
                        i += line[i..].chars().next().map_or(1, char::len_utf8);
                    }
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
                    i += 1;
                    if i < bytes.len() {
                        i += line[i..].chars().next().map_or(1, char::len_utf8);
                    }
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
        assert!(!in_string, "{context}:{line_no}: unclosed string literal");
        assert!(!in_rune, "{context}:{line_no}: unclosed rune literal");
    }

    assert!(!in_raw_string, "{context}: unclosed raw string");
    assert!(!in_block_comment, "{context}: unclosed block comment");
    assert_eq!(brace_depth, 0, "{context}: unbalanced curly braces");
    assert_eq!(paren_depth, 0, "{context}: unbalanced parentheses");
    assert_eq!(bracket_depth, 0, "{context}: unbalanced square brackets");
}

fn assert_live_diag_matches_spec(
    out: &CompileOutput,
    spec: &str,
    expected_code: &str,
    context: &str,
) {
    let parts: Vec<&str> = spec.split('|').map(str::trim).collect();
    assert_eq!(
        parts.len(),
        3,
        "{context}: expect_diag must be `line | severity | needle`, got `{spec}`"
    );
    let expected_line: u32 = parts[0]
        .parse()
        .unwrap_or_else(|e| panic!("{context}: invalid diag line `{}`: {e}", parts[0]));
    let expected_sev = match parts[1] {
        "error" => Severity::Error,
        "warning" => Severity::Warning,
        other => panic!("{context}: unexpected severity `{other}`"),
    };
    let needle_lower = parts[2].to_ascii_lowercase();
    assert!(
        !needle_lower.is_empty(),
        "{context}: expect_diag needle must be non-empty"
    );

    let matched = out.diagnostics.iter().any(|diag| {
        let code_ok = diag.code.as_deref() == Some(expected_code);
        let sev_ok = diag.severity == expected_sev;
        let msg_ok = diag.message.to_ascii_lowercase().contains(&needle_lower)
            || diag
                .labels
                .iter()
                .any(|l| l.message.to_ascii_lowercase().contains(&needle_lower));
        let line_ok = diag.labels.iter().any(|l| {
            out.sources
                .line_col_utf16(l.span.file, l.span.start)
                .is_some_and(|lc| lc.line == expected_line)
        });
        code_ok && sev_ok && msg_ok && line_ok
    });

    assert!(
        matched,
        "{context}: expected diagnostic code `{expected_code}` ({expected_sev:?}) containing `{}` on 0-based line {expected_line}, got:\n{}",
        parts[2],
        out.render_diagnostics_plain()
    );
}

/// Asserts exact values for all universal metadata keys (`id`, `feature`, `tier`,
/// `expect`, `phase_a_check`, single non-empty `description`) AND every domain-specific
/// key/value slice in `extra_exact`, AND asserts that `fx.meta` contains NO other
/// unchecked keys.
fn assert_fixture_meta(
    fx: &Fixture,
    expected_feature: &str,
    expected_expect: &str,
    expected_phase_a_check: &str,
    extra_exact: &[(&str, &[&str])],
) {
    let id = fx.meta_one("id").expect("validated id");
    let check_key = |key: &str, want: &[&str]| {
        let actual: Vec<&str> = fx.meta_all(key).iter().map(String::as_str).collect();
        assert_eq!(
            actual.as_slice(),
            want,
            "{id}: metadata key `{key}` mismatch"
        );
    };

    check_key("id", &[id]);
    check_key("feature", &[expected_feature]);
    check_key("tier", &["2"]);
    check_key("expect", &[expected_expect]);
    check_key("phase_a_check", &[expected_phase_a_check]);

    let descriptions = fx.meta_all("description");
    assert_eq!(
        descriptions.len(),
        1,
        "{id}: expected exactly 1 description metadata entry"
    );
    assert!(
        !descriptions[0].trim().is_empty(),
        "{id}: description metadata must be non-empty"
    );

    let mut accounted: BTreeSet<&str> = UNIVERSAL_KEYS.iter().copied().collect();
    for &(key, want_vals) in extra_exact {
        assert!(
            accounted.insert(key),
            "{id}: duplicate metadata key `{key}` in test contract"
        );
        check_key(key, want_vals);
    }

    let actual_keys: BTreeSet<&str> = fx.meta.keys().map(String::as_str).collect();
    assert_eq!(
        actual_keys, accounted,
        "{id}: fixture metadata key set diverged from audited contract"
    );
}

fn parse_lsp_pos(spec: &str, context: &str) -> (u32, u32) {
    let (line_s, col_s) = spec
        .trim()
        .split_once(':')
        .unwrap_or_else(|| panic!("{context}: invalid `line:col` position `{spec}`"));
    let line: u32 = line_s
        .trim()
        .parse()
        .unwrap_or_else(|e| panic!("{context}: invalid line `{line_s}`: {e}"));
    let col: u32 = col_s
        .trim()
        .parse()
        .unwrap_or_else(|e| panic!("{context}: invalid col `{col_s}`: {e}"));
    (line, col)
}

fn assert_diag_count_matches(actual: usize, spec: &str, context: &str) {
    if let Some(min_s) = spec.strip_prefix(">=") {
        let min_v: usize = min_s
            .trim()
            .parse()
            .unwrap_or_else(|e| panic!("{context}: invalid `>=N` diag count `{spec}`: {e}"));
        assert!(
            actual >= min_v,
            "{context}: expected diagnostic count >= {min_v}, got {actual}"
        );
    } else {
        let exact: usize = spec
            .trim()
            .parse()
            .unwrap_or_else(|e| panic!("{context}: invalid exact diag count `{spec}`: {e}"));
        assert_eq!(
            actual, exact,
            "{context}: expected diagnostic count == {exact}, got {actual}"
        );
    }
}

fn parse_verify_exec<'a>(spec: &'a str, context: &str) -> (&'a str, i64) {
    let (fn_name, want_s) = spec
        .split_once('=')
        .unwrap_or_else(|| panic!("{context}: invalid verify_exec `{spec}` (expected `Fn=i64`)"));
    let fn_name = fn_name.trim();
    assert!(
        !fn_name.is_empty(),
        "{context}: verify_exec function name must be non-empty"
    );
    let want: i64 = want_s
        .trim()
        .parse()
        .unwrap_or_else(|e| panic!("{context}: invalid verify_exec i64 `{want_s}`: {e}"));
    (fn_name, want)
}

struct MinkLiterals<'a> {
    double_quoted: Vec<&'a str>,
    raw: Vec<&'a str>,
    runes: Vec<&'a str>,
}

fn strip_mink_lexical_impl<'a>(
    src: &'a str,
    mask_strings: bool,
    mut literals: Option<&mut MinkLiterals<'a>>,
) -> String {
    let bytes = src.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0usize;

    while i < bytes.len() {
        // Double-quoted string literal (`"..."`), single-line (stops before `\n`).
        if bytes[i] == b'"' {
            let start = i;
            i += 1;
            let mut closed = false;
            while i < bytes.len() && bytes[i] != b'\n' {
                if bytes[i] == b'\\' {
                    i += 1;
                    if i < bytes.len() && bytes[i] != b'\n' {
                        i += src[i..].chars().next().map_or(1, char::len_utf8);
                    }
                    continue;
                }
                let b = bytes[i];
                i += 1;
                if b == b'"' {
                    closed = true;
                    break;
                }
            }
            if closed && let Some(lits) = literals.as_deref_mut() {
                lits.double_quoted.push(&src[start + 1..i - 1]);
            }
            if mask_strings {
                mask_span_preserving_newlines(&mut out, &bytes[start..i]);
            } else {
                out.extend_from_slice(&bytes[start..i]);
            }
            continue;
        }
        // Raw backtick string literal (`` `...` ``), multi-line, no backslash escapes.
        if bytes[i] == b'`' {
            let start = i;
            i += 1;
            let mut closed = false;
            while i < bytes.len() {
                let b = bytes[i];
                i += 1;
                if b == b'`' {
                    closed = true;
                    break;
                }
            }
            if closed && let Some(lits) = literals.as_deref_mut() {
                lits.raw.push(&src[start + 1..i - 1]);
            }
            if mask_strings {
                mask_span_preserving_newlines(&mut out, &bytes[start..i]);
            } else {
                out.extend_from_slice(&bytes[start..i]);
            }
            continue;
        }
        // Rune literal (`'...'`), single-line (stops before `\n`).
        if bytes[i] == b'\'' {
            let start = i;
            i += 1;
            let mut closed = false;
            while i < bytes.len() && bytes[i] != b'\n' {
                if bytes[i] == b'\\' {
                    i += 1;
                    if i < bytes.len() && bytes[i] != b'\n' {
                        i += src[i..].chars().next().map_or(1, char::len_utf8);
                    }
                    continue;
                }
                let b = bytes[i];
                i += 1;
                if b == b'\'' {
                    closed = true;
                    break;
                }
            }
            if closed && let Some(lits) = literals.as_deref_mut() {
                lits.runes.push(&src[start..i]);
            }
            if mask_strings {
                mask_span_preserving_newlines(&mut out, &bytes[start..i]);
            } else {
                out.extend_from_slice(&bytes[start..i]);
            }
            continue;
        }
        // Mink line comments (`// ...`).
        if bytes[i] == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
            let start = i;
            i += 2;
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            mask_span_preserving_newlines(&mut out, &bytes[start..i]);
            continue;
        }
        // Go/Mink non-nested block comments (`/* ... */`).
        if bytes[i] == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'*' {
            let start = i;
            i += 2;
            while i < bytes.len() {
                if bytes[i] == b'*' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
                    i += 2;
                    break;
                }
                i += 1;
            }
            mask_span_preserving_newlines(&mut out, &bytes[start..i]);
            continue;
        }

        out.push(bytes[i]);
        i += 1;
    }

    debug_assert_eq!(out.len(), bytes.len());
    String::from_utf8(out).expect("byte-aligned Mink lexical stripping preserves UTF-8")
}

fn strip_mink_lexical(src: &str, mask_strings: bool) -> String {
    strip_mink_lexical_impl(src, mask_strings, None)
}

fn strip_mink_comments(src: &str) -> String {
    strip_mink_lexical(src, false)
}

fn strip_mink_comments_and_strings(src: &str) -> String {
    strip_mink_lexical(src, true)
}

fn extract_mink_literals(src: &str) -> MinkLiterals<'_> {
    let mut lits = MinkLiterals {
        double_quoted: Vec::new(),
        raw: Vec::new(),
        runes: Vec::new(),
    };
    let _ = strip_mink_lexical_impl(src, false, Some(&mut lits));
    lits
}

fn assert_f20_cases_and_counts(fx: &Fixture, src: &str, context: &str) {
    let code_no_strings = strip_mink_comments_and_strings(src);
    let lits = extract_mink_literals(src);
    let want_passed: usize = fx
        .meta_one("expect_passed")
        .expect("expect_passed")
        .parse()
        .expect("valid expect_passed");
    let want_failed: usize = fx
        .meta_one("expect_failed")
        .expect("expect_failed")
        .parse()
        .expect("valid expect_failed");
    let want_skipped: usize = fx
        .meta_one("expect_skipped")
        .expect("expect_skipped")
        .parse()
        .expect("valid expect_skipped");

    let mut tallied_passed = 0usize;
    let mut tallied_failed = 0usize;
    let mut tallied_skipped = 0usize;
    let mut seen_names = BTreeSet::new();

    for spec in fx.meta_all("expect_case") {
        let (name, rhs) = spec
            .split_once('=')
            .unwrap_or_else(|| panic!("{context}: invalid expect_case `{spec}`"));
        assert!(
            seen_names.insert(name),
            "{context}: duplicate expect_case `{name}`"
        );
        assert!(
            code_no_strings.contains(&format!("fn {name}(t *testing.T)")),
            "{context}: missing test function `fn {name}(t *testing.T)` in active non-string code"
        );
        let (status, needle) = match rhs.split_once(':') {
            Some((s, n)) => {
                assert!(
                    !n.is_empty(),
                    "{context}: empty status needle in expect_case `{spec}`"
                );
                (s, Some(n))
            }
            None => (rhs, None),
        };
        match status {
            "passed" => {
                assert!(
                    needle.is_none(),
                    "{context}: `passed` expect_case must not carry a needle: `{spec}`"
                );
                tallied_passed += 1;
            }
            "failed" => {
                tallied_failed += 1;
            }
            "skipped" => {
                tallied_skipped += 1;
            }
            other => panic!("{context}: invalid expect_case status `{other}` in `{spec}`"),
        }
        if let Some(needle_str) = needle {
            assert!(
                lits.double_quoted.contains(&needle_str),
                "{context}: active source missing double-quoted status literal `\"{needle_str}\"` for `{spec}`"
            );
        }
    }

    assert_eq!(
        tallied_passed, want_passed,
        "{context}: expect_case passed tally mismatch against expect_passed"
    );
    assert_eq!(
        tallied_failed, want_failed,
        "{context}: expect_case failed tally mismatch against expect_failed"
    );
    assert_eq!(
        tallied_skipped, want_skipped,
        "{context}: expect_case skipped tally mismatch against expect_skipped"
    );

    for log_spec in fx.meta_all("expect_log") {
        let (log_fn, log_needle) = log_spec
            .split_once('=')
            .unwrap_or_else(|| panic!("{context}: invalid expect_log `{log_spec}`"));
        assert!(
            seen_names.contains(log_fn),
            "{context}: expect_log references unknown test `{log_fn}`"
        );
        assert!(
            code_no_strings.contains(&format!("fn {log_fn}(t *testing.T)")),
            "{context}: missing test function `fn {log_fn}(t *testing.T)` for expect_log in active non-string code"
        );
        assert!(
            lits.double_quoted.contains(&log_needle),
            "{context}: active source missing double-quoted log literal `\"{log_needle}\"` for `{log_spec}`"
        );
    }
}

fn is_ident_char(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

fn is_ident_boundary_before(text: &str, idx: usize) -> bool {
    text[..idx]
        .chars()
        .next_back()
        .is_none_or(|c| !is_ident_char(c))
}

fn is_ident_boundary_after(text: &str, idx: usize) -> bool {
    text[idx..].chars().next().is_none_or(|c| !is_ident_char(c))
}

fn mask_span_preserving_newlines(out: &mut Vec<u8>, span: &[u8]) {
    out.extend(span.iter().map(|&b| if b == b'\n' { b'\n' } else { b' ' }));
}

fn assert_adapter_covers(adapter_file: &str, fixture_id: &str, required_contract_symbols: &[&str]) {
    assert!(!adapter_file.is_empty(), "adapter name must be non-empty");
    assert!(!fixture_id.is_empty(), "fixture_id must be non-empty");
    assert!(
        !required_contract_symbols.is_empty(),
        "adapter `{adapter_file}` must specify at least one required contract symbol"
    );
}

/// Scans a TOML string literal (`"""..."""`, `"..."`, `'''...'''`, `'...'`) starting at `start`.
/// Returns `(end_idx, Some(decoded))` when cleanly closed, or `(end_idx, None)` if unclosed.
/// Supports TOML v1.0.0 4/5-quote multiline endings (`""""`, `"""""`, `''''`, `'''''`) and
/// never allows a trailing `\` in a single-line `"..."` string to consume `\n`.
fn scan_toml_string(toml_text: &str, start: usize) -> (usize, Option<String>) {
    let bytes = toml_text.as_bytes();
    if bytes[start..].starts_with(b"\"\"\"") {
        let mut i = start + 3;
        if bytes.get(i) == Some(&b'\n') {
            i += 1;
        } else if bytes[i..].starts_with(b"\r\n") {
            i += 2;
        }
        let mut val = String::new();
        while i < bytes.len() {
            if bytes[i] == b'\\' {
                i += 1;
                if i < bytes.len() {
                    if matches!(bytes[i], b' ' | b'\t' | b'\r' | b'\n') {
                        let mut ws = i;
                        while ws < bytes.len() && matches!(bytes[ws], b' ' | b'\t' | b'\r') {
                            ws += 1;
                        }
                        if ws < bytes.len() && bytes[ws] == b'\n' {
                            ws += 1;
                            while ws < bytes.len()
                                && matches!(bytes[ws], b' ' | b'\t' | b'\r' | b'\n')
                            {
                                ws += 1;
                            }
                            i = ws;
                            continue;
                        }
                    }
                    let ch = toml_text[i..].chars().next().unwrap();
                    val.push(match ch {
                        'n' => '\n',
                        'r' => '\r',
                        't' => '\t',
                        '\\' => '\\',
                        '"' => '"',
                        other => other,
                    });
                    i += ch.len_utf8();
                }
                continue;
            }
            if bytes[i..].starts_with(b"\"\"\"") {
                let mut q = 3;
                while q < 5 && i + q < bytes.len() && bytes[i + q] == b'"' {
                    q += 1;
                }
                for _ in 0..(q - 3) {
                    val.push('"');
                }
                return (i + q, Some(val));
            }
            let ch = toml_text[i..].chars().next().unwrap();
            val.push(ch);
            i += ch.len_utf8();
        }
        return (i, None);
    }

    if bytes[start] == b'"' {
        let mut i = start + 1;
        let mut val = String::new();
        while i < bytes.len() && bytes[i] != b'\n' {
            if bytes[i] == b'\\' {
                i += 1;
                if i < bytes.len() && bytes[i] != b'\n' {
                    let ch = toml_text[i..].chars().next().unwrap();
                    val.push(match ch {
                        'n' => '\n',
                        'r' => '\r',
                        't' => '\t',
                        '\\' => '\\',
                        '"' => '"',
                        other => other,
                    });
                    i += ch.len_utf8();
                }
                continue;
            }
            if bytes[i] == b'"' {
                return (i + 1, Some(val));
            }
            let ch = toml_text[i..].chars().next().unwrap();
            val.push(ch);
            i += ch.len_utf8();
        }
        return (i, None);
    }

    if bytes[start..].starts_with(b"'''") {
        let mut i = start + 3;
        if bytes.get(i) == Some(&b'\n') {
            i += 1;
        } else if bytes[i..].starts_with(b"\r\n") {
            i += 2;
        }
        let mut val = String::new();
        while i < bytes.len() {
            if bytes[i..].starts_with(b"'''") {
                let mut q = 3;
                while q < 5 && i + q < bytes.len() && bytes[i + q] == b'\'' {
                    q += 1;
                }
                for _ in 0..(q - 3) {
                    val.push('\'');
                }
                return (i + q, Some(val));
            }
            let ch = toml_text[i..].chars().next().unwrap();
            val.push(ch);
            i += ch.len_utf8();
        }
        return (i, None);
    }

    debug_assert_eq!(bytes[start], b'\'');
    let mut i = start + 1;
    let mut val = String::new();
    while i < bytes.len() && bytes[i] != b'\n' {
        if bytes[i] == b'\'' {
            return (i + 1, Some(val));
        }
        let ch = toml_text[i..].chars().next().unwrap();
        val.push(ch);
        i += ch.len_utf8();
    }
    (i, None)
}

fn strip_toml_comments_and_strings(toml_text: &str) -> String {
    let bytes = toml_text.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0usize;

    while i < bytes.len() {
        if bytes[i] == b'"' || bytes[i] == b'\'' {
            let (end, _) = scan_toml_string(toml_text, i);
            mask_span_preserving_newlines(&mut out, &bytes[i..end]);
            i = end;
            continue;
        }
        if bytes[i] == b'#' {
            let start = i;
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            mask_span_preserving_newlines(&mut out, &bytes[start..i]);
            continue;
        }
        out.push(bytes[i]);
        i += 1;
    }

    debug_assert_eq!(out.len(), bytes.len());
    String::from_utf8(out).expect("byte-aligned TOML masking preserves UTF-8")
}

fn has_unclosed_toml_table_header(toml_text: &str) -> bool {
    let masked = strip_toml_comments_and_strings(toml_text);
    let mut bracket_depth = 0usize;
    let mut brace_depth = 0usize;
    for line in masked.lines() {
        let trimmed = line.trim();
        if bracket_depth == 0
            && brace_depth == 0
            && let Some(rest) = trimmed
                .strip_prefix("[[")
                .or_else(|| trimmed.strip_prefix('['))
            && !rest.contains(']')
        {
            let key = rest.trim();
            if !key.is_empty()
                && key != "true"
                && key != "false"
                && key
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.' | b' '))
            {
                return true;
            }
        }
        for b in line.bytes() {
            match b {
                b'[' => bracket_depth += 1,
                b']' => bracket_depth = bracket_depth.saturating_sub(1),
                b'{' => brace_depth += 1,
                b'}' => brace_depth = brace_depth.saturating_sub(1),
                _ => {}
            }
        }
    }
    false
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum TomlTok<'a> {
    Bare(&'a str),
    Str(String),
    LBracket,
    RBracket,
    LBrace,
    RBrace,
    Eq,
    Comma,
    Dot,
    Newline,
    Other,
}

fn tokenize_toml(toml_text: &str) -> Vec<TomlTok<'_>> {
    let bytes = toml_text.as_bytes();
    let mut tokens = Vec::new();
    let mut i = 0usize;

    while i < bytes.len() {
        match bytes[i] {
            b' ' | b'\t' | b'\r' => {
                i += 1;
            }
            b'\n' => {
                tokens.push(TomlTok::Newline);
                i += 1;
            }
            b'#' => {
                while i < bytes.len() && bytes[i] != b'\n' {
                    i += 1;
                }
            }
            b'"' | b'\'' => {
                let (end, decoded) = scan_toml_string(toml_text, i);
                tokens.push(decoded.map_or(TomlTok::Other, TomlTok::Str));
                i = end;
            }
            b'[' => {
                tokens.push(TomlTok::LBracket);
                i += 1;
            }
            b']' => {
                tokens.push(TomlTok::RBracket);
                i += 1;
            }
            b'{' => {
                tokens.push(TomlTok::LBrace);
                i += 1;
            }
            b'}' => {
                tokens.push(TomlTok::RBrace);
                i += 1;
            }
            b'=' => {
                tokens.push(TomlTok::Eq);
                i += 1;
            }
            b',' => {
                tokens.push(TomlTok::Comma);
                i += 1;
            }
            b'.' => {
                tokens.push(TomlTok::Dot);
                i += 1;
            }
            b if b.is_ascii_alphanumeric() || b == b'_' || b == b'-' => {
                let start = i;
                i += 1;
                while i < bytes.len()
                    && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_' || bytes[i] == b'-')
                {
                    i += 1;
                }
                tokens.push(TomlTok::Bare(&toml_text[start..i]));
            }
            _ => {
                let ch = toml_text[i..].chars().next().unwrap();
                i += ch.len_utf8();
                tokens.push(TomlTok::Other);
            }
        }
    }

    tokens
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum TomlValue {
    Str(String),
    StrArray(Vec<String>),
    Other,
}

struct TomlDoc {
    table_headers: Vec<Vec<String>>,
    entries: Vec<(Vec<String>, TomlValue)>,
}

impl TomlDoc {
    fn has_table(&self, path: &[&str]) -> bool {
        self.table_headers
            .iter()
            .any(|h| h.len() == path.len() && h.iter().zip(path).all(|(a, b)| a == b))
    }

    fn has_key(&self, path: &[&str]) -> bool {
        self.entries
            .iter()
            .any(|(k, _)| k.len() == path.len() && k.iter().zip(path).all(|(a, b)| a == b))
    }

    fn has_any_leaf_key(&self, leaf: &str) -> bool {
        self.entries
            .iter()
            .any(|(k, _)| k.last().map(String::as_str) == Some(leaf))
    }

    fn str_array(&self, path: &[&str]) -> Option<&[String]> {
        let mut matched = None;
        for (k, v) in &self.entries {
            if k.len() == path.len() && k.iter().zip(path).all(|(a, b)| a == b) {
                if matched.is_some() {
                    return None;
                }
                if let TomlValue::StrArray(items) = v {
                    matched = Some(items.as_slice());
                } else {
                    return None;
                }
            }
        }
        matched
    }
}

fn parse_toml_key_path(tokens: &[TomlTok<'_>], i: &mut usize) -> Option<Vec<String>> {
    let mut segs = Vec::new();
    loop {
        match tokens.get(*i) {
            Some(TomlTok::Bare(s)) => {
                segs.push((*s).to_owned());
                *i += 1;
            }
            Some(TomlTok::Str(s)) => {
                segs.push(s.clone());
                *i += 1;
            }
            _ => return None,
        }
        if tokens.get(*i) == Some(&TomlTok::Dot) {
            *i += 1;
        } else {
            break;
        }
    }
    Some(segs)
}

fn skip_balanced_toml_until_close(
    tokens: &[TomlTok<'_>],
    i: &mut usize,
    open: TomlTok<'static>,
    close: TomlTok<'static>,
) {
    let mut depth = 1usize;
    while *i < tokens.len() && depth > 0 {
        if tokens[*i] == open {
            depth += 1;
        } else if tokens[*i] == close {
            depth -= 1;
        }
        *i += 1;
    }
}

fn parse_toml_value(
    tokens: &[TomlTok<'_>],
    i: &mut usize,
    full_path: Vec<String>,
    entries: &mut Vec<(Vec<String>, TomlValue)>,
) {
    match tokens.get(*i) {
        Some(TomlTok::Str(s)) => {
            *i += 1;
            entries.push((full_path, TomlValue::Str(s.clone())));
        }
        Some(TomlTok::LBracket) => {
            *i += 1;
            let mut items = Vec::new();
            let mut all_strings = true;
            let mut expect_comma = false;
            let mut closed = false;
            while *i < tokens.len() {
                if tokens[*i] == TomlTok::Newline {
                    *i += 1;
                    continue;
                }
                if tokens[*i] == TomlTok::RBracket {
                    *i += 1;
                    closed = true;
                    break;
                }
                if expect_comma {
                    if tokens[*i] == TomlTok::Comma {
                        *i += 1;
                        expect_comma = false;
                        continue;
                    }
                    all_strings = false;
                    skip_balanced_toml_until_close(tokens, i, TomlTok::LBracket, TomlTok::RBracket);
                    break;
                }
                if let TomlTok::Str(s) = &tokens[*i] {
                    items.push(s.clone());
                    *i += 1;
                    expect_comma = true;
                } else {
                    all_strings = false;
                    skip_balanced_toml_until_close(tokens, i, TomlTok::LBracket, TomlTok::RBracket);
                    break;
                }
            }
            entries.push((
                full_path,
                if closed && all_strings {
                    TomlValue::StrArray(items)
                } else {
                    TomlValue::Other
                },
            ));
        }
        Some(TomlTok::LBrace) => {
            *i += 1;
            let mut sub_entries = Vec::new();
            let mut expect_comma = false;
            let mut closed_cleanly = false;
            while *i < tokens.len() {
                if tokens[*i] == TomlTok::RBrace {
                    *i += 1;
                    closed_cleanly = true;
                    break;
                }
                if tokens[*i] == TomlTok::Newline {
                    break;
                }
                if expect_comma {
                    if tokens[*i] == TomlTok::Comma {
                        *i += 1;
                        expect_comma = false;
                        continue;
                    }
                    skip_balanced_toml_until_close(tokens, i, TomlTok::LBrace, TomlTok::RBrace);
                    break;
                }
                if let Some(sub_key) = parse_toml_key_path(tokens, i)
                    && tokens.get(*i) == Some(&TomlTok::Eq)
                {
                    *i += 1;
                    let mut nested = full_path.clone();
                    nested.extend(sub_key);
                    parse_toml_value(tokens, i, nested, &mut sub_entries);
                    expect_comma = true;
                } else {
                    skip_balanced_toml_until_close(tokens, i, TomlTok::LBrace, TomlTok::RBrace);
                    break;
                }
            }
            if closed_cleanly {
                entries.extend(sub_entries);
            }
        }
        _ => {
            let mut bracket = 0usize;
            let mut brace = 0usize;
            while *i < tokens.len() {
                match tokens[*i] {
                    TomlTok::LBracket => bracket += 1,
                    TomlTok::RBracket if bracket > 0 => bracket -= 1,
                    TomlTok::LBrace => brace += 1,
                    TomlTok::RBrace if brace > 0 => brace -= 1,
                    TomlTok::Newline | TomlTok::Comma | TomlTok::RBracket | TomlTok::RBrace
                        if bracket == 0 && brace == 0 =>
                    {
                        break;
                    }
                    _ => {}
                }
                *i += 1;
            }
            entries.push((full_path, TomlValue::Other));
        }
    }
}

fn parse_toml_entries(toml_text: &str) -> TomlDoc {
    let tokens = tokenize_toml(toml_text);
    let mut current_section: Vec<String> = Vec::new();
    let mut table_headers: Vec<Vec<String>> = Vec::new();
    let mut entries: Vec<(Vec<String>, TomlValue)> = Vec::new();
    let mut i = 0usize;

    while i < tokens.len() {
        while i < tokens.len() && tokens[i] == TomlTok::Newline {
            i += 1;
        }
        if i >= tokens.len() {
            break;
        }

        if tokens[i] == TomlTok::LBracket {
            let is_array_table = tokens.get(i + 1) == Some(&TomlTok::LBracket);
            i += if is_array_table { 2 } else { 1 };
            if let Some(segs) = parse_toml_key_path(&tokens, &mut i) {
                let closed = if is_array_table {
                    if tokens.get(i..i + 2) == Some(&[TomlTok::RBracket, TomlTok::RBracket]) {
                        i += 2;
                        true
                    } else {
                        false
                    }
                } else if tokens.get(i) == Some(&TomlTok::RBracket) {
                    i += 1;
                    true
                } else {
                    false
                };
                let at_eol = i >= tokens.len() || tokens[i] == TomlTok::Newline;
                if closed && at_eol {
                    current_section = segs.clone();
                    if !is_array_table {
                        table_headers.push(segs);
                    }
                    continue;
                }
            }
            while i < tokens.len() && tokens[i] != TomlTok::Newline {
                i += 1;
            }
            continue;
        }

        if let Some(key_segs) = parse_toml_key_path(&tokens, &mut i)
            && tokens.get(i) == Some(&TomlTok::Eq)
        {
            i += 1;
            let mut full_path = current_section.clone();
            full_path.extend(key_segs);
            let mut line_entries = Vec::new();
            parse_toml_value(&tokens, &mut i, full_path, &mut line_entries);
            if i >= tokens.len() || tokens[i] == TomlTok::Newline {
                entries.extend(line_entries);
            } else {
                while i < tokens.len() && tokens[i] != TomlTok::Newline {
                    i += 1;
                }
            }
            continue;
        }

        while i < tokens.len() && tokens[i] != TomlTok::Newline {
            i += 1;
        }
    }

    TomlDoc {
        table_headers,
        entries,
    }
}

fn extract_quoted_paths_from_toml(toml_text: &str) -> Vec<String> {
    parse_toml_entries(toml_text)
        .entries
        .into_iter()
        .filter_map(|(path, val)| match (path.as_slice(), val) {
            ([sec, _dep, key], TomlValue::Str(s)) if sec == "dependencies" && key == "path" => {
                Some(s)
            }
            _ => None,
        })
        .collect()
}

fn resolve_rel_path(base: &Path, rel: &str) -> PathBuf {
    rel.split('/')
        .fold(base.to_path_buf(), |acc, seg| acc.join(seg))
}

fn manifest_key_for_load_target(load_target: &str) -> String {
    if load_target == "." {
        "mink.toml".to_owned()
    } else {
        format!("{load_target}/mink.toml")
    }
}

fn resolve_load_target_dir(base: &Path, load_target: &str) -> PathBuf {
    if load_target == "." {
        base.to_path_buf()
    } else {
        resolve_rel_path(base, load_target)
    }
}

fn has_defined_symbol_containing(info: &ObjectInspection, needle: &str) -> bool {
    info.defined_symbols.iter().any(|s| s.contains(needle))
}

fn extract_first_backtick_payload<'a>(src: &'a str, context: &str) -> &'a str {
    extract_mink_literals(src)
        .raw
        .into_iter()
        .next()
        .unwrap_or_else(|| panic!("{context}: missing active backtick raw string literal"))
}

// ============================================================================
// F20: Built-in test runner (`fixtures/test_runner/`) — 5 Tier 2 tests
// ============================================================================

const TEST_RUNNER_CONTRACT: &[&str] = &[
    "TestOptions",
    "TestSuiteReport",
    "TestCaseResult",
    "run_packages_tests",
    "run_path_tests",
];

#[test]
fn tier2_f20_fixture_error_fatal_and_skip_statuses() {
    let id = "t2_f20_error_fatal_and_skip_statuses";
    let fx = load_tier2_fixture("test_runner", id, 13);
    let tmp = assert_materialized_matches(&fx);
    assert_fixture_meta(
        &fx,
        "F20",
        "ok",
        "parse_ok",
        &[
            ("mode", &["both"]),
            ("expect_passed", &["1"]),
            ("expect_failed", &["2"]),
            ("expect_skipped", &["1"]),
            (
                "expect_case",
                &[
                    "TestOk=passed",
                    "TestErrorContinues=failed:nonfatal",
                    "TestFatalStops=failed:hard-stop",
                    "TestSkipped=skipped:not-applicable",
                ],
            ),
            ("expect_log", &["TestErrorContinues=after-error"]),
        ],
    );

    let src = fx.file("status_test.mink").expect("status_test.mink");
    assert_f20_cases_and_counts(&fx, src, id);
    let code_no_strings = strip_mink_comments_and_strings(src);
    for needle in [
        "t.Assert(",
        "t.Error(",
        "t.Failed()",
        "t.Log(",
        "t.Fatal(",
        "t.Skip(",
    ] {
        assert!(
            code_no_strings.contains(needle),
            "{id}: missing `{needle}` in active non-string test src"
        );
    }

    assert_parse_ok_and_no_ice(src, id);
    assert_test_only_dir_excluded_by_driver(tmp.path(), id);
    assert_adapter_covers("test_runner_e2e.rs", id, TEST_RUNNER_CONTRACT);
}

#[test]
fn tier2_f20_fixture_panic_isolation() {
    let id = "t2_f20_panic_isolation";
    let fx = load_tier2_fixture("test_runner", id, 13);
    let tmp = assert_materialized_matches(&fx);
    assert_fixture_meta(
        &fx,
        "F20",
        "ok",
        "parse_ok",
        &[
            ("mode", &["both"]),
            ("expect_passed", &["1"]),
            ("expect_failed", &["1"]),
            ("expect_skipped", &["0"]),
            (
                "expect_case",
                &["TestPanics=failed:boom-in-test", "TestSurvives=passed"],
            ),
        ],
    );

    let src = fx.file("panic_test.mink").expect("panic_test.mink");
    assert_f20_cases_and_counts(&fx, src, id);
    let code_no_comments = strip_mink_comments(src);
    let code_no_strings = strip_mink_comments_and_strings(src);
    assert!(
        code_no_strings.match_indices("panic(").any(|(idx, _)| {
            is_ident_boundary_before(&code_no_strings, idx)
                && code_no_comments[idx..].starts_with("panic(\"boom-in-test\")")
        }),
        "{id}: missing active `panic(\"boom-in-test\")` call outside comments/strings"
    );
    assert!(
        code_no_strings.contains("t.Assert("),
        "{id}: missing active `t.Assert(` call outside comments/strings"
    );

    assert_parse_ok_and_no_ice(src, id);
    assert_test_only_dir_excluded_by_driver(tmp.path(), id);
    assert_adapter_covers("test_runner_e2e.rs", id, TEST_RUNNER_CONTRACT);
}

#[test]
fn tier2_f20_fixture_zero_tests_and_filter_miss() {
    let id = "t2_f20_zero_tests_and_filter_miss";
    let fx = load_tier2_fixture("test_runner", id, 13);
    let tmp = assert_materialized_matches(&fx);
    assert_fixture_meta(
        &fx,
        "F20",
        "ok",
        "parse_ok",
        &[
            ("mode", &["both"]),
            ("filter", &["NoMatchingTestXYZ"]),
            ("expect_passed", &["0"]),
            ("expect_failed", &["0"]),
            ("expect_skipped", &["0"]),
            ("forbid_case", &["TestOnly"]),
        ],
    );

    let filter = fx.meta_one("filter").expect("filter metadata");
    let forbidden = fx.meta_all("forbid_case");
    let src = fx.file("only_test.mink").expect("only_test.mink");
    let code_no_strings = strip_mink_comments_and_strings(src);
    for name in forbidden {
        assert!(
            !name.contains(filter),
            "{id}: forbidden case `{name}` must not match filter `{filter}`"
        );
        assert!(
            code_no_strings.contains(&format!("fn {name}(t *testing.T)")),
            "{id}: missing forbidden test function `fn {name}(t *testing.T)` in active non-string code"
        );
    }

    assert_parse_ok_and_no_ice(src, id);
    assert_test_only_dir_excluded_by_driver(tmp.path(), id);
    assert_adapter_covers("test_runner_e2e.rs", id, TEST_RUNNER_CONTRACT);
}

#[test]
fn tier2_f20_fixture_invalid_test_signature() {
    let id = "t2_f20_invalid_test_signature";
    let fx = load_tier2_fixture("test_runner", id, 13);
    let tmp = assert_materialized_matches(&fx);
    assert_fixture_meta(
        &fx,
        "F20",
        "err",
        "parse_ok",
        &[("mode", &["both"]), ("expect_diag_contains", &["testing"])],
    );

    let src = fx.file("bad_sig_test.mink").expect("bad_sig_test.mink");
    let code_no_strings = strip_mink_comments_and_strings(src);
    assert!(
        code_no_strings.contains("fn TestWrongParam(x int)"),
        "{id}: missing `fn TestWrongParam(x int)` in active non-string code"
    );
    assert!(!src.contains("*testing.T"));
    assert_compile_ok(src);
    assert_test_only_dir_excluded_by_driver(tmp.path(), id);
    assert_adapter_covers("test_runner_e2e.rs", id, TEST_RUNNER_CONTRACT);
}

#[test]
fn tier2_f20_fixture_compile_error_in_test_file() {
    let id = "t2_f20_compile_error_in_test_file";
    let fx = load_tier2_fixture("test_runner", id, 13);
    let tmp = assert_materialized_matches(&fx);
    assert_fixture_meta(
        &fx,
        "F20",
        "err",
        "parse_ok",
        &[("mode", &["both"]), ("expect_diag_contains", &["type"])],
    );

    let src = fx.file("broken_test.mink").expect("broken_test.mink");
    let parsed = parse_source(src);
    assert!(
        !parsed.has_errors(),
        "{id}: broken_test.mink should parse cleanly before sema type error:\n{}",
        parsed.render_diagnostics_plain()
    );
    let summary = assert_diag_code(src, "E0206");
    for needle in fx.meta_all("expect_diag_contains") {
        assert!(
            summary.contains(needle),
            "{id}: expected E0206 diagnostic to contain `{needle}`, got:\n{}",
            summary.plain
        );
    }
    assert_test_only_dir_excluded_by_driver(tmp.path(), id);
    assert_adapter_covers("test_runner_e2e.rs", id, TEST_RUNNER_CONTRACT);
}

// ============================================================================
// F21: Canonical formatter (`fixtures/fmt/`) — 5 Tier 2 tests
// ============================================================================

const FMT_CONTRACT: &[&str] = &["format_source", "check_formatted"];

#[test]
fn tier2_f21_fixture_comments_and_blank_lines() {
    let id = "t2_f21_comments_and_blank_lines";
    let fx = load_tier2_fixture("fmt", id, 13);
    let _tmp = assert_materialized_matches(&fx);
    assert_fixture_meta(
        &fx,
        "F21",
        "ok",
        "compile_ok",
        &[("verify_exec", &["Run=9"])],
    );

    let (exec_fn, exec_want) =
        parse_verify_exec(fx.meta_one("verify_exec").expect("verify_exec"), id);
    let input = fx.file("input.mink").expect("input.mink");
    let expected = fx.file("expected.mink").expect("expected.mink");
    assert_ne!(input, expected);
    assert!(input.contains("\n\n\n"));
    assert!(!expected.contains("\n\n\n"));

    let input_no_comments = strip_mink_comments(input);
    let expected_no_comments = strip_mink_comments(expected);
    for comment in [
        "// Doc comment describing Compute.",
        "/* block comment inside function */",
        "// inline trailing comment",
    ] {
        assert!(
            input.contains(comment) && !input_no_comments.contains(comment),
            "{id}: input fixture must contain real comment `{comment}` (not inside a string)"
        );
        assert!(
            expected.contains(comment) && !expected_no_comments.contains(comment),
            "{id}: expected formatted output to preserve real comment `{comment}`"
        );
    }

    assert_canonical_fmt_invariants(expected, id);
    assert_compile_ok(input);
    assert_compile_ok(expected);
    assert_eq!(run_i64(input, exec_fn), exec_want);
    assert_eq!(run_i64(expected, exec_fn), exec_want);
    assert_adapter_covers("fmt_e2e.rs", id, FMT_CONTRACT);
}

#[test]
fn tier2_f21_fixture_raw_strings_and_runes() {
    let id = "t2_f21_raw_strings_and_runes";
    let fx = load_tier2_fixture("fmt", id, 13);
    let _tmp = assert_materialized_matches(&fx);
    assert_fixture_meta(&fx, "F21", "ok", "no_ice", &[]);

    let input = fx.file("input.mink").expect("input.mink");
    let expected = fx.file("expected.mink").expect("expected.mink");
    assert_ne!(input, expected);
    assert_canonical_fmt_invariants(expected, id);

    let in_raw = extract_first_backtick_payload(input, id);
    let exp_raw = extract_first_backtick_payload(expected, id);
    assert_eq!(in_raw, exp_raw);
    assert_eq!(in_raw, "line1\n  two_space_indent\nline3");
    let in_lits = extract_mink_literals(input);
    let exp_lits = extract_mink_literals(expected);
    for rune_lit in ["'a'", "'\\n'"] {
        assert!(
            in_lits.runes.contains(&rune_lit),
            "{id}: input missing active rune literal `{rune_lit}`"
        );
        assert!(
            exp_lits.runes.contains(&rune_lit),
            "{id}: expected missing active rune literal `{rune_lit}`"
        );
    }

    assert_no_ice(input);
    assert_no_ice(expected);
    assert_adapter_covers("fmt_e2e.rs", id, FMT_CONTRACT);
}

#[test]
fn tier2_f21_fixture_missing_trailing_newline_and_tabs() {
    let id = "t2_f21_missing_trailing_newline_and_tabs";
    let fx = load_tier2_fixture("fmt", id, 13);
    let _tmp = assert_materialized_matches(&fx);
    assert_fixture_meta(
        &fx,
        "F21",
        "ok",
        "compile_ok",
        &[
            ("strip_input_trailing_newline", &["true"]),
            ("verify_exec", &["Run=12"]),
        ],
    );

    let strip_nl = fx.meta_one("strip_input_trailing_newline") == Some("true");
    let (exec_fn, exec_want) =
        parse_verify_exec(fx.meta_one("verify_exec").expect("verify_exec"), id);
    let raw_input = fx.file("input.mink").expect("input.mink");
    let input = if strip_nl {
        raw_input.strip_suffix('\n').unwrap_or(raw_input)
    } else {
        raw_input
    };
    let expected = fx.file("expected.mink").expect("expected.mink");
    assert!(!input.ends_with('\n'));
    assert!(input.contains('\t'));
    assert!(
        input.lines().any(|l| l.starts_with('\t')),
        "{id}: input fixture must contain leading tab indentation"
    );
    assert!(input.lines().any(|l| l.ends_with(' ')));

    assert_canonical_fmt_invariants(expected, id);
    assert_compile_ok(input);
    assert_compile_ok(expected);
    assert_eq!(run_i64(input, exec_fn), exec_want);
    assert_eq!(run_i64(expected, exec_fn), exec_want);
    assert_adapter_covers("fmt_e2e.rs", id, FMT_CONTRACT);
}

#[test]
fn tier2_f21_fixture_syntax_error_unclosed_brace() {
    let id = "t2_f21_syntax_error_unclosed_brace";
    let fx = load_tier2_fixture("fmt", id, 13);
    let _tmp = assert_materialized_matches(&fx);
    assert_fixture_meta(
        &fx,
        "F21",
        "err",
        "no_ice",
        &[("expect_diag_contains", &["unclosed"])],
    );
    assert!(fx.file("expected.mink").is_none());

    let input = fx.file("input.mink").expect("input.mink");
    let parsed = parse_source(input);
    assert!(parsed.has_errors());
    let summary = assert_diag_code(input, "E0107");
    for needle in fx.meta_all("expect_diag_contains") {
        assert!(
            summary.contains(needle),
            "{id}: expected E0107 diagnostic to contain `{needle}`, got:\n{}",
            summary.plain
        );
        assert_diag_contains(input, needle);
    }
    assert_adapter_covers("fmt_e2e.rs", id, FMT_CONTRACT);
}

#[test]
fn tier2_f21_fixture_syntax_error_invalid_tokens() {
    let id = "t2_f21_syntax_error_invalid_tokens";
    let fx = load_tier2_fixture("fmt", id, 13);
    let _tmp = assert_materialized_matches(&fx);
    assert_fixture_meta(
        &fx,
        "F21",
        "err",
        "no_ice",
        &[("expect_diag_contains", &["unterminated"])],
    );
    assert!(fx.file("expected.mink").is_none());

    let input = fx.file("input.mink").expect("input.mink");
    let parsed = parse_source(input);
    assert!(parsed.has_errors());
    let summary = assert_diag_code(input, "E0004");
    for needle in fx.meta_all("expect_diag_contains") {
        assert!(
            summary.contains(needle),
            "{id}: expected E0004 diagnostic to contain `{needle}`, got:\n{}",
            summary.plain
        );
        assert_diag_contains(input, needle);
    }
    assert_adapter_covers("fmt_e2e.rs", id, FMT_CONTRACT);
}

// ============================================================================
// F22: Module manifest & workspaces (`fixtures/manifest/`) — 5 Tier 2 tests
// ============================================================================

const MANIFEST_CONTRACT: &[&str] = &[
    "Manifest::from_str",
    "Manifest::load",
    "LoadedWorkspace",
    "resolve_import",
];

#[test]
fn tier2_f22_fixture_invalid_toml_syntax() {
    let id = "t2_f22_invalid_toml_syntax";
    let fx = load_tier2_fixture("manifest", id, 13);
    let tmp = assert_materialized_matches(&fx);
    assert_fixture_meta(
        &fx,
        "F22",
        "err",
        "none",
        &[
            ("api", &["both"]),
            ("load_target", &["."]),
            ("expect_err_contains", &["toml"]),
        ],
    );

    let load_target = fx.meta_one("load_target").expect("load_target");
    assert!(
        resolve_load_target_dir(tmp.path(), load_target)
            .join("mink.toml")
            .is_file()
    );
    let toml = fx
        .file(&manifest_key_for_load_target(load_target))
        .expect("mink.toml");
    assert!(
        has_unclosed_toml_table_header(toml),
        "{id}: expected malformed unclosed table header in mink.toml"
    );
    assert_adapter_covers("manifest_e2e.rs", id, MANIFEST_CONTRACT);
}

#[test]
fn tier2_f22_fixture_missing_package_name() {
    let id = "t2_f22_missing_package_name";
    let fx = load_tier2_fixture("manifest", id, 13);
    let tmp = assert_materialized_matches(&fx);
    assert_fixture_meta(
        &fx,
        "F22",
        "err",
        "none",
        &[
            ("api", &["both"]),
            ("load_target", &["."]),
            ("expect_err_contains", &["name"]),
        ],
    );

    let load_target = fx.meta_one("load_target").expect("load_target");
    let err_needles = fx.meta_all("expect_err_contains");
    assert!(
        resolve_load_target_dir(tmp.path(), load_target)
            .join("mink.toml")
            .is_file()
    );
    let toml = fx
        .file(&manifest_key_for_load_target(load_target))
        .expect("mink.toml");
    let doc = parse_toml_entries(toml);
    assert!(
        doc.has_table(&["package"]),
        "{id}: mink.toml missing `[package]` table header"
    );
    assert!(
        doc.has_key(&["package", "version"]),
        "{id}: mink.toml missing `[package].version` key"
    );
    assert!(
        !doc.has_key(&["package", err_needles[0].as_str()])
            && !doc.has_any_leaf_key(err_needles[0].as_str()),
        "{id}: mink.toml must omit `{}` key",
        err_needles[0]
    );
    assert_adapter_covers("manifest_e2e.rs", id, MANIFEST_CONTRACT);
}

#[test]
fn tier2_f22_fixture_missing_dep_path() {
    let id = "t2_f22_missing_dep_path";
    let fx = load_tier2_fixture("manifest", id, 13);
    let tmp = assert_materialized_matches(&fx);
    assert_fixture_meta(
        &fx,
        "F22",
        "err",
        "none",
        &[
            ("api", &["load"]),
            ("load_target", &["app"]),
            ("expect_err_contains", &["ghost"]),
        ],
    );

    let load_target = fx.meta_one("load_target").expect("load_target");
    let err_needles = fx.meta_all("expect_err_contains");
    let target_dir = resolve_load_target_dir(tmp.path(), load_target);
    assert!(target_dir.join("mink.toml").is_file());
    let app_toml = fx
        .file(&manifest_key_for_load_target(load_target))
        .expect("load_target mink.toml");
    let dep_paths = extract_quoted_paths_from_toml(app_toml);
    assert_eq!(dep_paths, vec!["../ghost_missing"]);
    for dep_rel in dep_paths {
        for needle in err_needles {
            assert!(
                dep_rel.contains(needle),
                "{id}: expected missing dep path `{dep_rel}` to contain `{needle}`"
            );
        }
        let missing_dir = target_dir.join(&dep_rel);
        assert!(
            !missing_dir.exists(),
            "{id}: expected missing dependency target `{dep_rel}` to not exist"
        );
    }
    assert_adapter_covers("manifest_e2e.rs", id, MANIFEST_CONTRACT);
}

#[test]
fn tier2_f22_fixture_dependency_cycle() {
    let id = "t2_f22_dependency_cycle";
    let fx = load_tier2_fixture("manifest", id, 13);
    let tmp = assert_materialized_matches(&fx);
    assert_fixture_meta(
        &fx,
        "F22",
        "err",
        "parse_ok",
        &[
            ("api", &["load"]),
            ("load_target", &["pkg_a"]),
            ("expect_err_contains", &["cycle"]),
        ],
    );

    let load_target = fx.meta_one("load_target").expect("load_target");
    let err_needles = fx.meta_all("expect_err_contains");
    let a_deps = extract_quoted_paths_from_toml(
        fx.file(&manifest_key_for_load_target(load_target))
            .expect("load_target toml"),
    );
    let b_deps = extract_quoted_paths_from_toml(fx.file("pkg_b/mink.toml").expect("pkg_b toml"));
    assert_eq!(a_deps, vec!["../pkg_b"]);
    assert_eq!(b_deps, vec!["../pkg_a"]);
    assert!(
        resolve_load_target_dir(tmp.path(), load_target)
            .join("mink.toml")
            .is_file()
    );
    assert!(tmp.path().join("pkg_b").join("mink.toml").is_file());

    let a_src = fx.file("pkg_a/a.mink").expect("pkg_a/a.mink");
    let b_src = fx.file("pkg_b/b.mink").expect("pkg_b/b.mink");
    assert_parse_ok_and_no_ice(a_src, id);
    assert_parse_ok_and_no_ice(b_src, id);

    let summary = assert_packages_err(&[("pkg_a/a.mink", a_src), ("pkg_b/b.mink", b_src)]);
    assert!(
        summary.has_code("E0265"),
        "{id}: expected E0265 import cycle diagnostic, got {:?}\n{}",
        summary.codes,
        summary.plain
    );
    for needle in err_needles {
        assert!(
            summary.contains(needle),
            "{id}: cycle diagnostic missing expected needle `{needle}`:\n{}",
            summary.plain
        );
    }
    assert!(
        summary.contains("pkg_a") && summary.contains("pkg_b"),
        "{id}: cycle diagnostic missing expected package names:\n{}",
        summary.plain
    );
    assert_adapter_covers("manifest_e2e.rs", id, MANIFEST_CONTRACT);
}

#[test]
fn tier2_f22_fixture_unknown_workspace_member() {
    let id = "t2_f22_unknown_workspace_member";
    let fx = load_tier2_fixture("manifest", id, 13);
    let tmp = assert_materialized_matches(&fx);
    assert_fixture_meta(
        &fx,
        "F22",
        "err",
        "parse_ok",
        &[
            ("api", &["load"]),
            ("load_target", &["."]),
            ("expect_err_contains", &["missing"]),
        ],
    );

    let load_target = fx.meta_one("load_target").expect("load_target");
    let err_needles = fx.meta_all("expect_err_contains");
    assert!(
        resolve_load_target_dir(tmp.path(), load_target)
            .join("mink.toml")
            .is_file()
    );
    let root_toml = fx
        .file(&manifest_key_for_load_target(load_target))
        .expect("root mink.toml");
    let root_doc = parse_toml_entries(root_toml);
    assert!(
        root_doc.has_table(&["workspace"]),
        "{id}: root mink.toml missing `[workspace]` table header"
    );
    let members = root_doc
        .str_array(&["workspace", "members"])
        .unwrap_or_else(|| {
            panic!("{id}: root mink.toml missing `[workspace].members` string array")
        });
    assert_eq!(members, &["packages/real", "packages/missing"]);
    for needle in err_needles {
        assert!(
            members.iter().any(|m| m.contains(needle)),
            "{id}: `[workspace].members` missing expected error needle `{needle}`: {members:?}"
        );
    }
    assert!(
        resolve_rel_path(tmp.path(), "packages/real")
            .join("mink.toml")
            .is_file()
    );
    assert!(!resolve_rel_path(tmp.path(), "packages/missing").exists());

    let real_src = fx
        .file("packages/real/real.mink")
        .expect("packages/real/real.mink");
    assert_compile_ok(real_src);
    assert_eq!(run_i64(real_src, "One"), 1);
    assert_adapter_covers("manifest_e2e.rs", id, MANIFEST_CONTRACT);
}

// ============================================================================
// F23: Language server (`fixtures/lsp/`) — 5 Tier 2 tests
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

#[test]
fn tier2_f23_fixture_syntax_error_diagnostics() {
    let id = "t2_f23_syntax_error_diagnostics";
    let fx = load_tier2_fixture("lsp", id, 13);
    let _tmp = assert_materialized_matches(&fx);
    assert_fixture_meta(
        &fx,
        "F23",
        "ok",
        "no_ice",
        &[
            ("transport", &["both"]),
            ("target_file", &["main.mink"]),
            ("expect_diag_count", &[">=1"]),
            ("expect_diag", &["2 | error | parameter"]),
        ],
    );

    let target_file = fx.meta_one("target_file").expect("target_file");
    let diag_count_spec = fx.meta_one("expect_diag_count").expect("expect_diag_count");
    let diag_specs = fx.meta_all("expect_diag");

    let src = fx.file(target_file).expect("target_file payload");
    let out = catch_unwind(AssertUnwindSafe(|| check_source_named(target_file, src)))
        .unwrap_or_else(|_| panic!("{id}: compiler ICE on `{target_file}`"));
    assert_diag_count_matches(out.error_count(), diag_count_spec, id);
    assert_live_diag_matches_spec(&out, &diag_specs[0], "E0105", id);
    assert_adapter_covers("lsp_e2e.rs", id, LSP_CONTRACT);
}

#[test]
fn tier2_f23_fixture_type_error_and_live_vfs_fix() {
    let id = "t2_f23_type_error_and_live_vfs_fix";
    let fx = load_tier2_fixture("lsp", id, 13);
    let _tmp = assert_materialized_matches(&fx);
    assert_fixture_meta(
        &fx,
        "F23",
        "ok",
        "no_ice",
        &[
            ("transport", &["both"]),
            ("target_file", &["main.mink"]),
            ("expect_diag_count", &[">=1"]),
            ("vfs_edit", &["main.mink"]),
            ("expect_after_edit_diag_count", &["0"]),
            ("expect_diag", &["3 | error | type"]),
        ],
    );

    let target_file = fx.meta_one("target_file").expect("target_file");
    let diag_count_spec = fx.meta_one("expect_diag_count").expect("expect_diag_count");
    let vfs_edit = fx.meta_one("vfs_edit").expect("vfs_edit");
    let after_edit_spec = fx
        .meta_one("expect_after_edit_diag_count")
        .expect("expect_after_edit_diag_count");
    let diag_specs = fx.meta_all("expect_diag");

    let broken = fx.file(target_file).expect("target_file payload");
    assert!(!parse_source(broken).has_errors());
    let broken_out = catch_unwind(AssertUnwindSafe(|| check_source_named(target_file, broken)))
        .unwrap_or_else(|_| panic!("{id}: compiler ICE on `{target_file}`"));
    assert_diag_count_matches(broken_out.error_count(), diag_count_spec, id);
    assert_live_diag_matches_spec(&broken_out, &diag_specs[0], "E0206", id);

    let edited_key = format!("{vfs_edit}.edited");
    let edited = fx.file(&edited_key).expect("edited file payload");
    let fixed_out = check_source_named(vfs_edit, edited);
    assert!(
        !fixed_out.has_errors(),
        "{id}: expected edited `{vfs_edit}` to compile cleanly, got:\n{}",
        fixed_out.render_diagnostics_plain()
    );
    assert_diag_count_matches(fixed_out.error_count(), after_edit_spec, id);
    assert_eq!(run_i64(edited, "Run"), 42);
    assert_adapter_covers("lsp_e2e.rs", id, LSP_CONTRACT);
}

#[test]
fn tier2_f23_fixture_utf16_unicode_positions() {
    let id = "t2_f23_utf16_unicode_positions";
    let fx = load_tier2_fixture("lsp", id, 13);
    let _tmp = assert_materialized_matches(&fx);
    assert_fixture_meta(
        &fx,
        "F23",
        "ok",
        "compile_ok",
        &[
            ("transport", &["host"]),
            ("target_file", &["main.mink"]),
            ("expect_diag_count", &["0"]),
            ("expect_hover", &["main.mink | 4:29 => int"]),
            ("expect_goto", &["main.mink | 4:29 => main.mink:3:4"]),
        ],
    );

    let target_file = fx.meta_one("target_file").expect("target_file");
    let diag_count_spec = fx.meta_one("expect_diag_count").expect("expect_diag_count");

    // Parse & strictly validate `expect_hover: file | line:col => expected_type`
    // using the exact grammar consumed by `pending_adapters/lsp_e2e.rs`.
    let hover_specs = fx.meta_all("expect_hover");
    assert_eq!(
        hover_specs.len(),
        1,
        "{id}: expected exactly 1 expect_hover entry, got {hover_specs:?}"
    );
    let (hover_lhs, hover_ty_raw) = hover_specs[0]
        .split_once("=>")
        .unwrap_or_else(|| panic!("{id}: invalid expect_hover `{}`", hover_specs[0]));
    let (hover_file_raw, hover_pos_s) = hover_lhs
        .split_once('|')
        .unwrap_or_else(|| panic!("{id}: invalid expect_hover LHS `{hover_lhs}`"));
    let hover_file = hover_file_raw.trim();
    let (hover_line, hover_col) = parse_lsp_pos(hover_pos_s, id);
    let hover_ty = hover_ty_raw.trim();
    assert_eq!(hover_file, target_file);
    assert_eq!(hover_ty, "int");
    assert_eq!(
        (hover_line, hover_col),
        (4, 29),
        "{id}: expect_hover UTF-16 position must target `base` at 4:29"
    );

    // Parse & strictly validate `expect_goto: file | line:col => def_file:def_line:def_col`.
    let goto_specs = fx.meta_all("expect_goto");
    assert_eq!(
        goto_specs.len(),
        1,
        "{id}: expected exactly 1 expect_goto entry, got {goto_specs:?}"
    );
    let (goto_lhs, goto_rhs) = goto_specs[0]
        .split_once("=>")
        .unwrap_or_else(|| panic!("{id}: invalid expect_goto `{}`", goto_specs[0]));
    let (goto_src_file_raw, goto_src_pos_s) = goto_lhs
        .split_once('|')
        .unwrap_or_else(|| panic!("{id}: invalid expect_goto LHS `{goto_lhs}`"));
    let goto_src_file = goto_src_file_raw.trim();
    let (goto_src_line, goto_src_col) = parse_lsp_pos(goto_src_pos_s, id);
    let goto_rhs_parts: Vec<&str> = goto_rhs.trim().split(':').collect();
    assert_eq!(
        goto_rhs_parts.len(),
        3,
        "{id}: invalid expect_goto RHS `{goto_rhs}`"
    );
    let def_file = goto_rhs_parts[0];
    let def_line: u32 = goto_rhs_parts[1]
        .parse()
        .unwrap_or_else(|e| panic!("{id}: invalid goto def line `{}`: {e}", goto_rhs_parts[1]));
    let def_col: u32 = goto_rhs_parts[2]
        .parse()
        .unwrap_or_else(|e| panic!("{id}: invalid goto def col `{}`: {e}", goto_rhs_parts[2]));
    assert_eq!(goto_src_file, target_file);
    assert_eq!(
        (goto_src_line, goto_src_col),
        (hover_line, hover_col),
        "{id}: expect_goto source position must match expect_hover position"
    );
    assert_eq!(def_file, target_file);
    assert_eq!(
        (def_line, def_col),
        (3, 4),
        "{id}: expect_goto target must point to `base := 10` at 3:4"
    );

    let src = fx.file(target_file).expect("target_file payload");
    let code_no_comments = strip_mink_comments(src);
    let code_no_strings = strip_mink_comments_and_strings(src);
    let out = check_source_named(target_file, src);
    assert!(
        !out.has_errors(),
        "{id}: expected clean compile, got:\n{}",
        out.render_diagnostics_plain()
    );
    assert_diag_count_matches(out.error_count(), diag_count_spec, id);
    assert_eq!(run_i64(src, "Run"), 19);

    let fid = FileId(0);
    assert_eq!(
        out.sources.get(fid).map(|sf| sf.name.as_str()),
        Some(target_file)
    );

    // Drive `SourceMap` directly from parsed `expect_hover` coordinates.
    let use_off = out
        .sources
        .utf16_to_offset(fid, hover_line, hover_col)
        .unwrap_or_else(|| {
            panic!("{id}: UTF-16 offset missing for expect_hover {hover_line}:{hover_col}")
        });
    assert!(
        code_no_strings[use_off as usize..].starts_with("base")
            && is_ident_boundary_after(&code_no_strings, use_off as usize + "base".len()),
        "{id}: expect_hover {hover_line}:{hover_col} did not land on active identifier `base`, got `{}`",
        &code_no_strings[use_off as usize..]
    );
    assert!(
        use_off > 0 && is_ident_boundary_before(&code_no_strings, use_off as usize),
        "{id}: expect_hover {hover_line}:{hover_col} landed mid-identifier"
    );
    assert_eq!(
        out.sources.line_col_utf16(fid, use_off),
        Some(Utf16LineCol {
            line: hover_line,
            col: hover_col,
        })
    );
    // `😀` (4 UTF-8 bytes / 2 UTF-16 units, +2) and `é` (2 UTF-8 bytes / 1 UTF-16 unit, +1)
    // shift UTF-16 column 29 to UTF-8 byte column 32 (`hover_col + 3`).
    assert_eq!(
        out.sources.line_col(fid, use_off),
        Some(LineCol {
            line: hover_line,
            col: hover_col + 3,
        })
    );

    // Drive `SourceMap` directly from parsed `expect_goto` source & target coordinates.
    let goto_src_off = out
        .sources
        .utf16_to_offset(fid, goto_src_line, goto_src_col)
        .unwrap_or_else(|| {
            panic!("{id}: UTF-16 offset missing for goto source {goto_src_line}:{goto_src_col}")
        });
    assert_eq!(
        goto_src_off, use_off,
        "{id}: expect_goto source position must resolve to the same `base` offset as expect_hover"
    );

    let def_off = out
        .sources
        .utf16_to_offset(fid, def_line, def_col)
        .unwrap_or_else(|| {
            panic!("{id}: UTF-16 offset missing for goto target {def_file}:{def_line}:{def_col}")
        });
    assert!(
        code_no_strings[def_off as usize..].starts_with("base := 10"),
        "{id}: expect_goto target {def_file}:{def_line}:{def_col} did not land on active `base := 10`, got `{}`",
        &code_no_strings[def_off as usize..]
    );
    assert_eq!(
        out.sources.line_col_utf16(fid, def_off),
        Some(Utf16LineCol {
            line: def_line,
            col: def_col,
        })
    );
    assert_eq!(
        out.sources.line_col(fid, def_off),
        Some(LineCol {
            line: def_line,
            col: def_col,
        })
    );

    // Preserve low-surrogate clamping check at (4, 19) -> (4, 18) for non-BMP `😀`.
    let emoji_byte = code_no_comments
        .find('😀')
        .expect("fixture main.mink must contain non-BMP emoji `😀` outside comments")
        as u32;
    let emoji_u16 = out
        .sources
        .line_col_utf16(fid, emoji_byte)
        .expect("UTF-16 position for emoji");
    assert_eq!(
        emoji_u16,
        Utf16LineCol {
            line: hover_line,
            col: 18,
        }
    );
    let emoji_off = out
        .sources
        .utf16_to_offset(fid, emoji_u16.line, emoji_u16.col)
        .expect("UTF-16 offset for emoji start");
    assert_eq!(emoji_off, emoji_byte);
    assert!(code_no_comments[emoji_off as usize..].starts_with('😀'));
    assert_eq!(
        out.sources
            .utf16_to_offset(fid, emoji_u16.line, emoji_u16.col + 1),
        Some(emoji_off),
        "{id}: low-surrogate column {}:{} must clamp to start of non-BMP emoji at {}:{}",
        emoji_u16.line,
        emoji_u16.col + 1,
        emoji_u16.line,
        emoji_u16.col
    );
    assert_adapter_covers("lsp_e2e.rs", id, LSP_CONTRACT);
}

#[test]
fn tier2_f23_fixture_oob_and_empty_positions() {
    let id = "t2_f23_oob_and_empty_positions";
    let fx = load_tier2_fixture("lsp", id, 13);
    let _tmp = assert_materialized_matches(&fx);
    assert_fixture_meta(
        &fx,
        "F23",
        "ok",
        "compile_ok",
        &[
            ("transport", &["host"]),
            ("target_file", &["main.mink"]),
            ("expect_diag_count", &["0"]),
            ("expect_oob", &["true"]),
            (
                "expect_hover_none",
                &[
                    "main.mink | 9999:0",
                    "main.mink | 0:9999",
                    "main.mink | 1:0",
                    "main.mink | 2:4",
                ],
            ),
            (
                "expect_goto_none",
                &[
                    "main.mink | 9999:0",
                    "main.mink | 0:9999",
                    "main.mink | 1:0",
                ],
            ),
        ],
    );

    let target_file = fx.meta_one("target_file").expect("target_file");
    let diag_count_spec = fx.meta_one("expect_diag_count").expect("expect_diag_count");
    let hover_none = fx.meta_all("expect_hover_none");
    let goto_none = fx.meta_all("expect_goto_none");

    let src = fx.file(target_file).expect("target_file payload");
    let src_no_comments = strip_mink_comments(src);
    let out = check_source_named(target_file, src);
    assert!(
        !out.has_errors(),
        "{id}: expected clean compile, got:\n{}",
        out.render_diagnostics_plain()
    );
    assert_diag_count_matches(out.error_count(), diag_count_spec, id);
    assert_eq!(run_i64(src, "Run"), 1);

    let sf = out.sources.get(FileId(0)).expect("target_file SourceFile");
    let (mut saw_oob_line, mut saw_oob_col, mut saw_blank, mut saw_comment) =
        (false, false, false, false);
    for spec in hover_none.iter().chain(goto_none.iter()) {
        let (file_rel, pos_s) = spec.split_once('|').expect("file | line:col");
        assert_eq!(file_rel.trim(), target_file);
        let (line, col) = parse_lsp_pos(pos_s, id);

        let off = sf.utf16_to_offset(line, col);
        assert!(
            src.is_char_boundary(off as usize),
            "{id}: clamped offset {off} for {line}:{col} must be a UTF-8 char boundary"
        );
        match sf.line_text(line) {
            None => {
                saw_oob_line = true;
                assert_eq!(
                    off,
                    src.len() as u32,
                    "{id}: OOB line {line} must clamp to EOF"
                );
            }
            Some(line_text) => {
                let utf16_len = line_text.encode_utf16().count() as u32;
                let range = sf.line_index().line_range(line).expect("line range");
                if col > utf16_len {
                    saw_oob_col = true;
                    assert_eq!(
                        off, range.end,
                        "{id}: OOB col {col} on line {line} must clamp to line content end"
                    );
                } else {
                    let trimmed = line_text.trim();
                    if trimmed.is_empty() {
                        saw_blank = true;
                    } else if trimmed.starts_with("//") {
                        assert!(
                            src_no_comments
                                .lines()
                                .nth(line as usize)
                                .unwrap_or("")
                                .trim()
                                .is_empty(),
                            "{id}: line {line} must be a real comment (not inside a raw string)"
                        );
                        saw_comment = true;
                    } else {
                        panic!(
                            "{id}: expected blank or comment line at {line}:{col}, got `{line_text}`"
                        );
                    }
                }
            }
        }
    }
    assert!(saw_oob_line, "{id}: expected at least one OOB-line query");
    assert!(saw_oob_col, "{id}: expected at least one OOB-column query");
    assert!(saw_blank, "{id}: expected at least one blank-line query");
    assert!(
        saw_comment,
        "{id}: expected at least one comment-line query"
    );
    assert_adapter_covers("lsp_e2e.rs", id, LSP_CONTRACT);
}

#[test]
fn tier2_f23_fixture_vfs_overlay_remove_file() {
    let id = "t2_f23_vfs_overlay_remove_file";
    let fx = load_tier2_fixture("lsp", id, 13);
    let _tmp = assert_materialized_matches(&fx);
    assert_fixture_meta(
        &fx,
        "F23",
        "ok",
        "no_ice",
        &[
            ("transport", &["host"]),
            ("target_file", &["unsaved.mink"]),
            ("vfs_remove", &["unsaved.mink"]),
            ("expect_diag_count", &[">=1"]),
            ("expect_diag", &["3 | error | type"]),
        ],
    );

    let target_file = fx.meta_one("target_file").expect("target_file");
    assert_eq!(fx.meta_one("vfs_remove"), Some(target_file));
    let diag_count_spec = fx.meta_one("expect_diag_count").expect("expect_diag_count");
    let diag_specs = fx.meta_all("expect_diag");

    let src = fx.file(target_file).expect("target_file payload");
    assert!(!parse_source(src).has_errors());
    let out = catch_unwind(AssertUnwindSafe(|| check_source_named(target_file, src)))
        .unwrap_or_else(|_| panic!("{id}: no compiler ICE on `{target_file}`"));
    assert_eq!(
        out.sources.get(FileId(0)).map(|sf| sf.name.as_str()),
        Some(target_file)
    );
    assert_diag_count_matches(out.error_count(), diag_count_spec, id);
    assert_live_diag_matches_spec(&out, &diag_specs[0], "E0206", id);

    // Validates `pending_adapters/lsp_e2e.rs:317` post-removal `Position::new(2, 3)` hover probe.
    let probe_off = out
        .sources
        .utf16_to_offset(FileId(0), 2, 3)
        .expect("UTF-16 offset for 2:3");
    assert!(
        strip_mink_comments_and_strings(src)[probe_off as usize..].starts_with("Bad"),
        "{id}: expected post-removal probe 2:3 to land on active identifier `Bad`"
    );
    assert_adapter_covers("lsp_e2e.rs", id, LSP_CONTRACT);
}

// ============================================================================
// M3 `codegen_flags` (`fixtures/codegen_flags/`) — 5 Tier 2 tests
// ============================================================================

const CODEGEN_CONTRACT: &[&str] = &[
    "CodegenOptions",
    "OptLevel",
    "last_panic_trace",
    "netpoll_stats",
];

#[test]
fn tier2_m3_codegen_fixture_invalid_target_triple() {
    let id = "t2_f39_invalid_target_triple";
    let fx = load_tier2_fixture("codegen_flags", id, 13);
    let _tmp = assert_materialized_matches(&fx);
    assert_fixture_meta(
        &fx,
        "F39",
        "err",
        "compile_ok",
        &[
            ("check_kind", &["aot_options"]),
            ("opt_level", &["O0"]),
            ("target", &["sparc-unknown-linux-gnu"]),
            ("debug_info", &["true"]),
            ("expect_err_contains", &["target"]),
        ],
    );

    let target_str = fx.meta_one("target").expect("target metadata");
    let triple = Triple::from_str(target_str).expect("valid target_lexicon triple");
    assert_eq!(triple.architecture, TargetArch::Sparc);
    assert_eq!(triple.binary_format, TargetFormat::Elf);

    let src = fx.file("main.mink").expect("main.mink");
    assert_compile_ok(src);
    assert_eq!(run_i64_2(src, "Add", 20, 22), 42);
    let obj_bytes = compile_aot_object(src);
    let info = inspect_object(&obj_bytes);
    assert_eq!(info.kind, ObjectKind::Relocatable);
    assert!(info.text_size > 0);
    assert!(has_defined_symbol_containing(&info, "Add"));
    assert!(has_defined_symbol_containing(&info, "main"));
    assert_adapter_covers("codegen_runtime_e2e.rs", id, CODEGEN_CONTRACT);
}

#[test]
fn tier2_m3_codegen_fixture_debug_info_false_strips_dwarf() {
    let id = "t2_f24_debug_info_false_strips_dwarf";
    let fx = load_tier2_fixture("codegen_flags", id, 13);
    let _tmp = assert_materialized_matches(&fx);
    assert_fixture_meta(
        &fx,
        "F24",
        "ok",
        "compile_ok",
        &[
            ("check_kind", &["aot_options"]),
            ("opt_level", &["O2"]),
            ("target", &["host"]),
            ("debug_info", &["false"]),
            ("expect_format", &["host"]),
            ("expect_arch", &["host"]),
            ("expect_dwarf", &["false"]),
            ("expect_eh_frame", &["elf_only"]),
            ("expect_symbol", &["main"]),
        ],
    );

    let syms = fx.meta_all("expect_symbol");
    let src = fx.file("main.mink").expect("main.mink");
    assert_compile_ok(src);
    assert_eq!(run_i64_1(src, "Helper", 14), 42);
    let obj_bytes = compile_aot_object(src);
    let info = inspect_object(&obj_bytes);
    assert_eq!(info.kind, ObjectKind::Relocatable);
    assert!(info.text_size > 0);
    assert!(has_defined_symbol_containing(&info, "Helper"));
    for sym in syms {
        assert!(
            has_defined_symbol_containing(&info, sym),
            "{id}: AOT object missing expected symbol `{sym}` in {:?}",
            info.defined_symbols
        );
    }
    assert_adapter_covers("codegen_runtime_e2e.rs", id, CODEGEN_CONTRACT);
}

#[test]
fn tier2_m3_codegen_fixture_stale_cache_invalidation() {
    let id = "t2_f39_stale_cache_invalidation";
    let fx = load_tier2_fixture("codegen_flags", id, 13);
    let _tmp = assert_materialized_matches(&fx);
    assert_fixture_meta(
        &fx,
        "F39",
        "ok",
        "compile_ok",
        &[
            ("check_kind", &["cgu_cache"]),
            ("cache_scenario", &["invalidate_on_edit"]),
            ("edit_file", &["mathx/mathx.mink"]),
            ("opt_level", &["O0"]),
            ("debug_info", &["true"]),
            ("expect_cache_files_min", &["1"]),
            ("expect_symbol", &["Cube", "main"]),
        ],
    );

    let edit_file = fx.meta_one("edit_file").expect("edit_file");
    let syms = fx.meta_all("expect_symbol");
    let orig_mathx = fx.file(edit_file).expect("edit_file payload");
    let edited_key = format!("{edit_file}.edited");
    let edited_mathx = fx.file(&edited_key).expect("edited payload");
    let main_src = fx.file("main.mink").expect("main.mink");

    assert_eq!(run_i64_1(orig_mathx, "Calc", 3), 9);
    assert_eq!(run_i64_1(edited_mathx, "Calc", 3), 27);

    let orig_files = [(edit_file, orig_mathx), ("main.mink", main_src)];
    let edited_files = [(edit_file, edited_mathx), ("main.mink", main_src)];

    let obj1 = compile_aot_object_packages(&orig_files);
    let info1 = inspect_object(&obj1);
    assert_eq!(info1.kind, ObjectKind::Relocatable);
    assert!(info1.text_size > 0);
    assert!(has_defined_symbol_containing(&info1, "Square"));
    assert!(has_defined_symbol_containing(&info1, "Calc"));
    assert!(has_defined_symbol_containing(&info1, "main"));
    assert!(!has_defined_symbol_containing(&info1, "Cube"));

    let obj2 = compile_aot_object_packages(&edited_files);
    let info2 = inspect_object(&obj2);
    assert_eq!(info2.kind, ObjectKind::Relocatable);
    assert!(info2.text_size > 0);
    assert!(has_defined_symbol_containing(&info2, "Calc"));
    for sym in syms {
        assert!(
            has_defined_symbol_containing(&info2, sym),
            "{id}: edited AOT object missing expected symbol `{sym}` in {:?}",
            info2.defined_symbols
        );
    }
    assert!(!has_defined_symbol_containing(&info2, "Square"));
    assert_ne!(obj1, obj2);

    let run1 = run_packages_main(&orig_files, &[]);
    assert_eq!(run1.exit_code, 0);
    assert_eq!(run1.stdout, "");
    let run2 = run_packages_main(&edited_files, &[]);
    assert_eq!(run2.exit_code, 0);
    assert_eq!(run2.stdout, "");
    assert_adapter_covers("codegen_runtime_e2e.rs", id, CODEGEN_CONTRACT);
}

#[test]
fn tier2_m3_codegen_fixture_macho_no_eh_frame_regression() {
    let id = "t2_f36_macho_no_eh_frame_regression";
    let fx = load_tier2_fixture("codegen_flags", id, 13);
    let _tmp = assert_materialized_matches(&fx);
    assert_fixture_meta(
        &fx,
        "F36",
        "ok",
        "compile_ok",
        &[
            ("check_kind", &["aot_options"]),
            ("opt_level", &["O2"]),
            ("target", &["aarch64-apple-darwin"]),
            ("debug_info", &["true"]),
            ("expect_format", &["macho"]),
            ("expect_arch", &["aarch64"]),
            ("expect_dwarf", &["true"]),
            ("expect_eh_frame", &["false"]),
            ("also_target", &["x86_64-apple-darwin|macho|x86_64|false"]),
            ("expect_symbol", &["main"]),
        ],
    );

    let syms = fx.meta_all("expect_symbol");
    let primary = Triple::from_str(fx.meta_one("target").expect("target")).expect("valid triple");
    assert!(matches!(primary.architecture, TargetArch::Aarch64(_)));
    assert_eq!(primary.binary_format, TargetFormat::Macho);

    let extras = fx.meta_all("also_target");
    assert_eq!(extras.len(), 1);
    let parts: Vec<&str> = extras[0].split('|').map(str::trim).collect();
    assert_eq!(parts.len(), 4);
    let extra_triple = Triple::from_str(parts[0]).expect("valid also_target triple");
    assert_eq!(extra_triple.architecture, TargetArch::X86_64);
    assert_eq!(extra_triple.binary_format, TargetFormat::Macho);
    assert_eq!(parts[1], "macho");
    assert_eq!(parts[2], "x86_64");
    assert_eq!(parts[3], "false", "Mach-O must disable .eh_frame");

    let src = fx.file("main.mink").expect("main.mink");
    assert_compile_ok(src);
    assert_eq!(run_i64_2(src, "Sum", 10, 20), 30);
    let obj_bytes = compile_aot_object(src);
    let info = inspect_object(&obj_bytes);
    assert_eq!(info.kind, ObjectKind::Relocatable);
    assert!(info.text_size > 0);
    assert!(has_defined_symbol_containing(&info, "Sum"));
    for sym in syms {
        assert!(
            has_defined_symbol_containing(&info, sym),
            "{id}: AOT object missing expected symbol `{sym}` in {:?}",
            info.defined_symbols
        );
    }
    assert_adapter_covers("codegen_runtime_e2e.rs", id, CODEGEN_CONTRACT);
}

#[test]
fn tier2_m3_codegen_fixture_panic_trace_across_goroutine_and_defer() {
    let id = "t2_f24_panic_trace_across_goroutine_and_defer";
    let fx = load_tier2_fixture("codegen_flags", id, 13);
    let _tmp = assert_materialized_matches(&fx);
    assert_fixture_meta(
        &fx,
        "F24",
        "ok",
        "compile_ok",
        &[
            ("check_kind", &["panic_trace"]),
            ("run_fn", &["Run"]),
            ("expect_return", &["0"]),
            (
                "expect_trace_contains",
                &["WorkerLeaf", "goroutine_trace.mink:"],
            ),
        ],
    );

    let run_fn = fx.meta_one("run_fn").expect("run_fn");
    let expect_return: i64 = fx
        .meta_one("expect_return")
        .expect("expect_return")
        .parse()
        .expect("valid expect_return");
    let (filename, src) = fx
        .files
        .iter()
        .find(|(k, _)| k.ends_with(".mink"))
        .map(|(k, v)| (k.as_str(), v.as_str()))
        .expect("mink source file");
    assert_eq!(filename, "goroutine_trace.mink");

    let code_no_comments = strip_mink_comments(src);
    let code_no_strings = strip_mink_comments_and_strings(src);
    let traces = fx.meta_all("expect_trace_contains");
    assert!(
        code_no_strings.contains(&format!("fn {}()", traces[0])),
        "{id}: active non-string source missing traced function `fn {}()`",
        traces[0]
    );
    assert_eq!(traces[1], format!("{filename}:"));

    for needle in [
        "fn WorkerLeaf()",
        "fn WorkerOuter()",
        "go fn()",
        "defer fn()",
        "recover()",
        "panic(",
    ] {
        assert!(
            code_no_strings.contains(needle),
            "{id}: active non-string source missing `{needle}`"
        );
    }
    assert!(
        code_no_strings.match_indices("panic(").any(|(idx, _)| {
            is_ident_boundary_before(&code_no_strings, idx)
                && code_no_comments[idx..].starts_with("panic(\"g-boom\")")
        }),
        "{id}: missing active `panic(\"g-boom\")` call"
    );

    let mut out = check_source_named(filename, src);
    assert!(
        !out.has_errors(),
        "{id}: unexpected compile errors:\n{}",
        out.render_diagnostics_plain()
    );
    let jit = out.compile_jit().expect("JIT compile goroutine_trace.mink");
    let before = sched_stats();
    let ret = jit.call_i64(run_fn);
    let after = wait_for_sched_completed(before.total_completed + 1, Duration::from_secs(2));
    drop(jit);

    assert_eq!(
        ret, expect_return,
        "{id}: recovered goroutine panic {run_fn}() must return {expect_return}"
    );
    assert!(
        after.total_completed > before.total_completed,
        "{id}: expected >= 1 completed goroutine before dropping JitProgram, before={}, after={}",
        before.total_completed,
        after.total_completed
    );
    assert_adapter_covers("codegen_runtime_e2e.rs", id, CODEGEN_CONTRACT);
}
