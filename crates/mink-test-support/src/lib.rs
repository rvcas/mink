pub use indoc;
pub use insta;

use mink_codegen::JitProgram;

pub fn render_ast(source: &str) -> String {
    let out = mink_driver::parse_source("test.mink", source);
    assert!(
        !out.has_errors(),
        "unexpected parse errors:\n{}",
        out.render_diagnostics_plain()
    );
    out.format_ast()
}

pub fn render_expanded_ast(source: &str) -> String {
    let out = mink_driver::check_source("test.mink", source);
    assert!(
        !out.has_errors(),
        "unexpected compile errors:\n{}",
        out.render_diagnostics_plain()
    );
    out.format_ast()
}

pub fn render_diagnostics(source: &str) -> String {
    let out = mink_driver::check_source("test.mink", source);
    assert!(
        out.has_errors(),
        "expected compiler diagnostics, but source compiled cleanly"
    );
    out.render_diagnostics_plain()
}

pub fn render_mir(source: &str) -> String {
    let out = mink_driver::check_source("test.mink", source);
    assert!(
        !out.has_errors(),
        "unexpected compile errors:\n{}",
        out.render_diagnostics_plain()
    );
    out.format_mir().expect("MIR missing despite no errors")
}

pub fn render_clif(source: &str) -> String {
    let mut out = mink_driver::check_source("test.mink", source);
    assert!(
        !out.has_errors(),
        "unexpected compile errors:\n{}",
        out.render_diagnostics_plain()
    );
    out.emit_clif_text()
        .unwrap_or_else(|| panic!("CLIF lowering failed:\n{}", out.render_diagnostics_plain()))
}

pub fn compile_jit_from_source(source: &str) -> JitProgram {
    let mut out = mink_driver::check_source("test.mink", source);
    assert!(
        !out.has_errors(),
        "unexpected compile errors:\n{}",
        out.render_diagnostics_plain()
    );
    out.compile_jit().unwrap_or_else(|| {
        panic!(
            "JIT compilation failed:\n{}",
            out.render_diagnostics_plain()
        )
    })
}

pub fn compile_object_from_source(source: &str) -> Vec<u8> {
    let mut out = mink_driver::check_source("test.mink", source);
    assert!(
        !out.has_errors(),
        "unexpected compile errors:\n{}",
        out.render_diagnostics_plain()
    );
    out.compile_to_object().unwrap_or_else(|| {
        panic!(
            "AOT compilation failed:\n{}",
            out.render_diagnostics_plain()
        )
    })
}

/// Formats a clean multi-line snapshot containing the Mink source text and output.
pub fn format_snapshot(section: &str, source: &str, output: &str) -> String {
    format!(
        "=== source ===\n{}\n\n=== {section} ===\n{}",
        source.trim_end(),
        output.trim_end()
    )
}

/// Snapshots the parsed SoA AST, embedding the dedented Mink source text directly
/// in the snapshot and omitting inline Rust expressions.
#[macro_export]
macro_rules! snapshot_ast {
    ($name:expr, $source:literal) => {{
        let source = $crate::indoc::indoc!($source);
        let rendered = $crate::format_snapshot("ast", source, &$crate::render_ast(source));
        $crate::insta::with_settings!({
            omit_expression => true,
        }, {
            $crate::insta::assert_snapshot!($name, rendered);
        });
    }};
}

/// Snapshots the post-macro-expansion SoA AST, embedding the dedented Mink source text.
#[macro_export]
macro_rules! snapshot_expanded_ast {
    ($name:expr, $source:literal) => {{
        let source = $crate::indoc::indoc!($source);
        let rendered =
            $crate::format_snapshot("expanded_ast", source, &$crate::render_expanded_ast(source));
        $crate::insta::with_settings!({
            omit_expression => true,
        }, {
            $crate::insta::assert_snapshot!($name, rendered);
        });
    }};
}

/// Snapshots miette-rendered compiler diagnostics, embedding the Mink source text.
#[macro_export]
macro_rules! snapshot_diag {
    ($name:expr, $source:literal) => {{
        let source = $crate::indoc::indoc!($source);
        let rendered =
            $crate::format_snapshot("diagnostics", source, &$crate::render_diagnostics(source));
        $crate::insta::with_settings!({
            omit_expression => true,
        }, {
            $crate::insta::assert_snapshot!($name, rendered);
        });
    }};
}

/// Snapshots the lowered MIR, embedding the Mink source text.
#[macro_export]
macro_rules! snapshot_mir {
    ($name:expr, $source:literal) => {{
        let source = $crate::indoc::indoc!($source);
        let rendered = $crate::format_snapshot("mir", source, &$crate::render_mir(source));
        $crate::insta::with_settings!({
            omit_expression => true,
        }, {
            $crate::insta::assert_snapshot!($name, rendered);
        });
    }};
}

/// Snapshots the lowered Cranelift CLIF IR, embedding the Mink source text.
#[macro_export]
macro_rules! snapshot_clif {
    ($name:expr, $source:literal) => {{
        let source = $crate::indoc::indoc!($source);
        let rendered = $crate::format_snapshot("clif", source, &$crate::render_clif(source));
        $crate::insta::with_settings!({
            omit_expression => true,
        }, {
            $crate::insta::assert_snapshot!($name, rendered);
        });
    }};
}

pub fn render_status_check(source: &str, verbosity: mink_status::Verbosity) -> String {
    let mut reporter = mink_status::Reporter::new(Vec::new(), verbosity, false)
        .with_fixed_elapsed(std::time::Duration::from_micros(14_200));
    let out = mink_driver::check_source_with_status("main.mink", source, &mut reporter);
    if !out.has_errors() {
        reporter.finished(out.package_name(), std::time::Duration::from_micros(14_200));
    }
    String::from_utf8(reporter.into_inner()).expect("status output must be valid utf-8")
}

pub fn render_status_build(source: &str, verbosity: mink_status::Verbosity) -> String {
    let mut reporter = mink_status::Reporter::new(Vec::new(), verbosity, false)
        .with_fixed_elapsed(std::time::Duration::from_micros(14_200));
    let mut out = mink_driver::check_source_with_status("main.mink", source, &mut reporter);
    if !out.has_errors() && out.compile_to_object_with_status(&mut reporter).is_some() {
        let pkg = out.package_name().to_owned();
        reporter.linking(&pkg, "target/main");
        reporter.finished(&pkg, std::time::Duration::from_micros(14_200));
    }
    String::from_utf8(reporter.into_inner()).expect("status output must be valid utf-8")
}

/// Snapshots status reporter output for a `check` run, embedding Mink source text.
#[macro_export]
macro_rules! snapshot_status_check {
    ($name:expr, $verbosity:expr, $source:literal) => {{
        let source = $crate::indoc::indoc!($source);
        let rendered = $crate::format_snapshot(
            "status",
            source,
            &$crate::render_status_check(source, $verbosity),
        );
        $crate::insta::with_settings!({
            omit_expression => true,
        }, {
            $crate::insta::assert_snapshot!($name, rendered);
        });
    }};
}

/// Snapshots status reporter output for a full `build` run, embedding Mink source text.
#[macro_export]
macro_rules! snapshot_status_build {
    ($name:expr, $verbosity:expr, $source:literal) => {{
        let source = $crate::indoc::indoc!($source);
        let rendered = $crate::format_snapshot(
            "status",
            source,
            &$crate::render_status_build(source, $verbosity),
        );
        $crate::insta::with_settings!({
            omit_expression => true,
        }, {
            $crate::insta::assert_snapshot!($name, rendered);
        });
    }};
}

/// Compiles dedented Mink source via the in-process Cranelift JIT runner.
#[macro_export]
macro_rules! jit {
    ($source:literal) => {{
        let source = $crate::indoc::indoc!($source);
        $crate::compile_jit_from_source(source)
    }};
}

/// Compiles dedented Mink source to native relocatable object bytes via Cranelift AOT.
#[macro_export]
macro_rules! compile_aot_object {
    ($source:literal) => {{
        let source = $crate::indoc::indoc!($source);
        $crate::compile_object_from_source(source)
    }};
}

pub fn format_package_sources(files: &[(&str, &str)]) -> String {
    let mut out = String::new();
    for (i, (path, src)) in files.iter().enumerate() {
        if i > 0 {
            out.push_str("\n\n");
        }
        out.push_str(&format!("// --- {path} ---\n{}", src.trim_end()));
    }
    out
}

pub fn render_diagnostics_packages(files: &[(&str, &str)]) -> String {
    let out = mink_driver::check_packages(files);
    assert!(
        out.has_errors(),
        "expected compiler diagnostics, but packages compiled cleanly"
    );
    out.render_diagnostics_plain()
}

pub fn compile_jit_from_packages(files: &[(&str, &str)]) -> JitProgram {
    let mut out = mink_driver::check_packages(files);
    assert!(
        !out.has_errors(),
        "unexpected compile errors:\n{}",
        out.render_diagnostics_plain()
    );
    out.compile_jit().unwrap_or_else(|| {
        panic!(
            "JIT compilation failed:\n{}",
            out.render_diagnostics_plain()
        )
    })
}

pub fn compile_object_from_packages(files: &[(&str, &str)]) -> Vec<u8> {
    let mut out = mink_driver::check_packages(files);
    assert!(
        !out.has_errors(),
        "unexpected compile errors:\n{}",
        out.render_diagnostics_plain()
    );
    out.compile_to_object().unwrap_or_else(|| {
        panic!(
            "AOT compilation failed:\n{}",
            out.render_diagnostics_plain()
        )
    })
}

/// Snapshots miette-rendered diagnostics across multiple Mink files/packages,
/// embedding every dedented source file directly in the snapshot.
#[macro_export]
macro_rules! snapshot_diag_packages {
    ($name:expr, [ $( $path:literal => $source:literal ),+ $(,)? ]) => {{
        let files: &[(&str, &str)] = &[
            $( ($path, $crate::indoc::indoc!($source)) ),+
        ];
        let sources_text = $crate::format_package_sources(files);
        let rendered = $crate::format_snapshot(
            "diagnostics",
            &sources_text,
            &$crate::render_diagnostics_packages(files),
        );
        $crate::insta::with_settings!({
            omit_expression => true,
        }, {
            $crate::insta::assert_snapshot!($name, rendered);
        });
    }};
}

/// Compiles a multi-file / multi-package Mink project via the in-process Cranelift JIT runner.
#[macro_export]
macro_rules! jit_packages {
    ([ $( $path:literal => $source:literal ),+ $(,)? ]) => {{
        let files: &[(&str, &str)] = &[
            $( ($path, $crate::indoc::indoc!($source)) ),+
        ];
        $crate::compile_jit_from_packages(files)
    }};
}

/// Compiles a multi-file / multi-package Mink project to native ELF object bytes via Cranelift AOT.
#[macro_export]
macro_rules! compile_aot_object_packages {
    ([ $( $path:literal => $source:literal ),+ $(,)? ]) => {{
        let files: &[(&str, &str)] = &[
            $( ($path, $crate::indoc::indoc!($source)) ),+
        ];
        $crate::compile_object_from_packages(files)
    }};
}
