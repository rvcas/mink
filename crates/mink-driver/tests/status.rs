use std::time::Duration;

use mink_status::{Reporter, Verbosity, format_duration};
use mink_test_support::{snapshot_status_build, snapshot_status_check};

#[test]
fn status_build_normal() {
    snapshot_status_build!(
        "status_build_normal",
        Verbosity::Normal,
        r#"
        package main

        fn Add(a int, b int) int {
            return a + b
        }

        fn main() int {
            return Add(20, 22)
        }
    "#
    );
}

#[test]
fn status_check_verbose() {
    snapshot_status_check!(
        "status_check_verbose",
        Verbosity::Verbose,
        r#"
        package main

        fn Fib(n int) int {
            if n <= 1 {
                return n
            }
            return Fib(n - 1) + Fib(n - 2)
        }
    "#
    );
}

#[test]
fn status_check_failed() {
    snapshot_status_check!(
        "status_check_failed",
        Verbosity::Normal,
        r#"
        package main

        fn Bad(x int) bool {
            y := 1
            y := 2
            return x
        }
    "#
    );
}

#[test]
fn status_quiet_suppresses_progress_but_keeps_failures() {
    let ok_out = mink_test_support::render_status_check(
        mink_test_support::indoc::indoc! {r#"
            package main

            fn main() int {
                return 0
            }
        "#},
        Verbosity::Quiet,
    );
    assert!(
        ok_out.is_empty(),
        "expected no output in quiet mode on success, got:\n{ok_out}"
    );

    snapshot_status_check!(
        "status_quiet_failed",
        Verbosity::Quiet,
        r#"
        package main

        fn main() bool {
            return 42
        }
    "#
    );
}

#[test]
fn status_styled_ansi_and_durations() {
    let mut reporter = Reporter::new(Vec::new(), Verbosity::Normal, true);
    reporter.parsing("main", "main.mink");
    reporter.warning("main", Some("unused variable `x`"));
    reporter.finished("main", Duration::from_millis(14));

    let rendered = String::from_utf8(reporter.into_inner()).unwrap();
    assert!(rendered.contains("\x1b[1;36m◆  Parsing\x1b[0m"));
    assert!(rendered.contains("\x1b[1;33m▲  Warning\x1b[0m"));
    assert!(rendered.contains("\x1b[1;32m✓ Finished\x1b[0m"));
    assert!(rendered.contains("\x1b[2m│\x1b[0m"));

    assert_eq!(
        format_duration(Duration::from_nanos(750)).to_string(),
        "750ns"
    );
    assert_eq!(
        format_duration(Duration::from_micros(420)).to_string(),
        "420µs"
    );
    assert_eq!(
        format_duration(Duration::from_micros(14_250)).to_string(),
        "14.2ms"
    );
    assert_eq!(
        format_duration(Duration::from_millis(1_420)).to_string(),
        "1.42s"
    );
}
