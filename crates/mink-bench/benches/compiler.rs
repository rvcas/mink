//! Compiler pipeline throughput benchmarks (`cargo bench -p mink-bench --bench compiler`).

use std::hint::black_box;

use mink_bench::{BenchConfig, BenchSuite, Throughput, generate_synthetic_mink_source};
use mink_codegen::{CodegenOptions, OptLevel};
use mink_diagnostics::DiagnosticBag;
use mink_span::{FileId, Interner};

fn main() {
    let cfg = BenchConfig::from_env();
    let mut suite = BenchSuite::new("Mink Compiler Pipeline Benchmarks", cfg);

    let (src_1k, lines_1k) = generate_synthetic_mink_source(1_000);
    let (src_5k, lines_5k) = generate_synthetic_mink_source(5_000);

    suite.bench("lex_1k", 3, 25, Some(Throughput::Lines(lines_1k)), || {
        let mut interner = Interner::new();
        let mut diags = DiagnosticBag::new();
        let tokens = mink_lexer::lex(FileId(0), &src_1k, &mut interner, &mut diags);
        assert!(!diags.has_errors());
        black_box(tokens.len())
    });

    suite.bench("lex_5k", 2, 15, Some(Throughput::Lines(lines_5k)), || {
        let mut interner = Interner::new();
        let mut diags = DiagnosticBag::new();
        let tokens = mink_lexer::lex(FileId(0), &src_5k, &mut interner, &mut diags);
        assert!(!diags.has_errors());
        black_box(tokens.len())
    });

    suite.bench("parse_1k", 3, 20, Some(Throughput::Lines(lines_1k)), || {
        let mut interner = Interner::new();
        let mut diags = DiagnosticBag::new();
        let ast = mink_parser::parse_file(FileId(0), &src_1k, &mut interner, &mut diags);
        assert!(!diags.has_errors());
        black_box(ast.top_level.len())
    });

    suite.bench("parse_5k", 2, 10, Some(Throughput::Lines(lines_5k)), || {
        let mut interner = Interner::new();
        let mut diags = DiagnosticBag::new();
        let ast = mink_parser::parse_file(FileId(0), &src_5k, &mut interner, &mut diags);
        assert!(!diags.has_errors());
        black_box(ast.top_level.len())
    });

    suite.bench("fmt_1k", 2, 15, Some(Throughput::Lines(lines_1k)), || {
        let formatted = mink_fmt::format_source(&src_1k).expect("format_source");
        black_box(formatted.len())
    });

    suite.bench(
        "check_mir_1k",
        2,
        10,
        Some(Throughput::Lines(lines_1k)),
        || {
            let out = mink_driver::check_source("bench.mink", &src_1k);
            assert!(!out.has_errors());
            black_box(out.mir.as_ref().map_or(0, |m| m.functions.len()))
        },
    );

    suite.bench(
        "check_mir_5k",
        1,
        5,
        Some(Throughput::Lines(lines_5k)),
        || {
            let out = mink_driver::check_source("bench.mink", &src_5k);
            assert!(!out.has_errors());
            black_box(out.mir.as_ref().map_or(0, |m| m.functions.len()))
        },
    );

    let o0 = CodegenOptions {
        opt_level: OptLevel::O0,
        debug_info: false,
        ..CodegenOptions::default()
    };
    let o2 = CodegenOptions {
        opt_level: OptLevel::O2,
        debug_info: false,
        ..CodegenOptions::default()
    };

    suite.bench(
        "aot_obj_o0_1k",
        1,
        5,
        Some(Throughput::Lines(lines_1k)),
        || {
            let mut out = mink_driver::check_source_with_opt("bench.mink", &src_1k, OptLevel::O0);
            assert!(!out.has_errors());
            let obj = out
                .compile_to_object_with_options(&o0)
                .expect("compile_to_object O0");
            black_box(obj.len())
        },
    );

    suite.bench(
        "aot_obj_o2_1k",
        1,
        5,
        Some(Throughput::Lines(lines_1k)),
        || {
            let mut out = mink_driver::check_source_with_opt("bench.mink", &src_1k, OptLevel::O2);
            assert!(!out.has_errors());
            let obj = out
                .compile_to_object_with_options(&o2)
                .expect("compile_to_object O2");
            black_box(obj.len())
        },
    );

    suite.print_report();
}
