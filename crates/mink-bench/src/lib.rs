//! Lightweight, zero-external-dependency benchmark runner and synthetic Mink
//! corpus generator for measuring Mink compiler throughput and runtime speed.

use std::fmt::Write as _;
use std::hint::black_box;
use std::time::{Duration, Instant};

/// CLI configuration parsed from benchmark harness arguments.
#[derive(Debug, Clone)]
pub struct BenchConfig {
    /// Optional substring filter (matches benchmark names containing the filter).
    pub filter: Option<String>,
    /// Override sample count per benchmark (`--samples N` or `--quick`).
    pub samples_override: Option<usize>,
}

impl BenchConfig {
    pub fn from_env() -> Self {
        let mut filter = None;
        let mut samples_override = None;
        let mut args = std::env::args().skip(1);
        while let Some(arg) = args.next() {
            match arg.as_str() {
                "--bench" => {}
                "--quick" => samples_override = Some(3),
                "--samples" => {
                    if let Some(n) = args.next().and_then(|s| s.parse::<usize>().ok()) {
                        samples_override = Some(n.max(1));
                    }
                }
                s if s.starts_with("--") => {}
                other => filter = Some(other.to_owned()),
            }
        }
        Self {
            filter,
            samples_override,
        }
    }

    pub fn matches(&self, name: &str) -> bool {
        match &self.filter {
            Some(f) => name.contains(f.as_str()),
            None => true,
        }
    }
}

/// Optional throughput unit displayed alongside latency statistics.
#[derive(Debug, Clone, Copy)]
pub enum Throughput {
    Lines(usize),
    Ops(u64),
}

/// Summary statistics computed from sorted duration samples (in nanoseconds).
#[derive(Debug, Clone, Copy)]
pub struct BenchStats {
    pub samples: usize,
    pub min: Duration,
    pub median: Duration,
    pub mean: Duration,
    pub p95: Duration,
    pub throughput: Option<Throughput>,
}

impl BenchStats {
    pub fn from_durations(mut raw: Vec<Duration>, throughput: Option<Throughput>) -> Self {
        assert!(!raw.is_empty(), "benchmark must record at least one sample");
        raw.sort_unstable();
        let n = raw.len();
        let min = raw[0];
        let median = if n % 2 == 1 {
            raw[n / 2]
        } else {
            (raw[n / 2 - 1] + raw[n / 2]) / 2
        };
        let total_ns: u128 = raw.iter().map(Duration::as_nanos).sum();
        let mean = Duration::from_nanos((total_ns / n as u128) as u64);
        let p95_idx = ((n.saturating_sub(1)) * 95) / 100;
        let p95 = raw[p95_idx];
        Self {
            samples: n,
            min,
            median,
            mean,
            p95,
            throughput,
        }
    }

    pub fn format_throughput(&self) -> String {
        let secs = self.median.as_secs_f64();
        if secs <= 0.0 {
            return "-".to_owned();
        }
        match self.throughput {
            Some(Throughput::Lines(lines)) => {
                let kloc_s = (lines as f64 / 1_000.0) / secs;
                format!("{kloc_s:>8.1} kLOC/s")
            }
            Some(Throughput::Ops(ops)) => {
                let rate = ops as f64 / secs;
                if rate >= 1_000_000.0 {
                    format!("{:>8.2} Mops/s", rate / 1_000_000.0)
                } else if rate >= 1_000.0 {
                    format!("{:>8.1} kops/s", rate / 1_000.0)
                } else {
                    format!("{rate:>8.1}  ops/s")
                }
            }
            None => "-".to_owned(),
        }
    }
}

pub fn format_duration(d: Duration) -> String {
    let ns = d.as_nanos();
    if ns >= 1_000_000_000 {
        format!("{:.3} s", d.as_secs_f64())
    } else if ns >= 1_000_000 {
        format!("{:.2} ms", ns as f64 / 1_000_000.0)
    } else if ns >= 1_000 {
        format!("{:.2} us", ns as f64 / 1_000.0)
    } else {
        format!("{ns} ns")
    }
}

/// Executes a benchmark group and prints an aligned summary table.
pub struct BenchSuite {
    title: String,
    cfg: BenchConfig,
    rows: Vec<(String, BenchStats)>,
}

impl BenchSuite {
    pub fn new(title: impl Into<String>, cfg: BenchConfig) -> Self {
        Self {
            title: title.into(),
            cfg,
            rows: Vec::new(),
        }
    }

    pub fn bench<R, F>(
        &mut self,
        name: &str,
        warmup: usize,
        samples: usize,
        throughput: Option<Throughput>,
        mut f: F,
    ) where
        F: FnMut() -> R,
    {
        if !self.cfg.matches(name) {
            return;
        }
        let samples = self.cfg.samples_override.unwrap_or(samples);
        for _ in 0..warmup {
            black_box(f());
        }
        let mut recorded = Vec::with_capacity(samples);
        for _ in 0..samples {
            let t0 = Instant::now();
            black_box(f());
            recorded.push(t0.elapsed());
        }
        let stats = BenchStats::from_durations(recorded, throughput);
        self.rows.push((name.to_owned(), stats));
    }

    pub fn print_report(&self) {
        println!("\n=== {} ===", self.title);
        println!(
            "{:<26} {:>10} {:>10} {:>10} {:>10} {:>16}",
            "benchmark", "min", "median", "mean", "p95", "throughput"
        );
        println!("{}", "-".repeat(87));
        for (name, st) in &self.rows {
            println!(
                "{:<26} {:>10} {:>10} {:>10} {:>10} {:>16}",
                name,
                format_duration(st.min),
                format_duration(st.median),
                format_duration(st.mean),
                format_duration(st.p95),
                st.format_throughput()
            );
        }
    }
}

/// Generates a valid, type-checking synthetic Mink source file of roughly `target_lines`
/// lines exercising structs, enums, interfaces, impl blocks, match arms, slices, and loops.
pub fn generate_synthetic_mink_source(target_lines: usize) -> (String, usize) {
    let mut out = String::with_capacity(target_lines * 36);
    out.push_str(
        "package main\n\n\
         type Metric interface {\n\
             fn Score(self) int\n\
         }\n\n\
         type Kind enum {\n\
             Fast(int)\n\
             Slow(int, int)\n\
             Idle\n\
         }\n\n",
    );

    let mut idx = 0usize;
    while out.lines().count() + 34 <= target_lines {
        let _ = writeln!(
            out,
            "type Record{idx} struct {{\n\
                 Id    int\n\
                 Scale int\n\
                 Tag   string\n\
             }}\n\n\
             impl Metric for Record{idx} {{\n\
                 fn Score(self) int {{\n\
                     acc := self.Id * self.Scale\n\
                     if acc < 0 {{\n\
                         return -acc\n\
                     }}\n\
                     return acc + len(self.Tag)\n\
                 }}\n\
             }}\n\n\
             fn Eval{idx}(n int, k Kind) int {{\n\
                 r := Record{idx}{{Id: n, Scale: {scale}, Tag: \"rec-{idx}\"}}\n\
                 base := r.Score()\n\
                 match k {{\n\
                     Kind.Fast(v) => {{ base += v * 2 }}\n\
                     Kind.Slow(a, b) => {{ base += a + b }}\n\
                     Kind.Idle => {{ base += 1 }}\n\
                 }}\n\
                 xs := []int{{base, base + 1, base + 2}}\n\
                 total := 0\n\
                 for _, v := range xs {{\n\
                     total += v\n\
                 }}\n\
                 return total\n\
             }}\n",
            scale = (idx % 7) + 1
        );
        idx += 1;
    }

    out.push_str("fn Entry() int {\n    acc := 0\n");
    for i in 0..idx.min(16) {
        let _ = writeln!(out, "    acc += Eval{i}({i}, Kind.Fast({i}))");
    }
    out.push_str("    return acc\n}\n");

    let line_count = out.lines().count();
    (out, line_count)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stats_compute_min_median_mean_and_p95() {
        let samples = vec![
            Duration::from_millis(50),
            Duration::from_millis(10),
            Duration::from_millis(30),
            Duration::from_millis(20),
            Duration::from_millis(40),
        ];
        let st = BenchStats::from_durations(samples, Some(Throughput::Lines(1000)));
        assert_eq!(st.min, Duration::from_millis(10));
        assert_eq!(st.median, Duration::from_millis(30));
        assert_eq!(st.mean, Duration::from_millis(30));
        assert_eq!(st.p95, Duration::from_millis(40));
    }

    #[test]
    fn synthetic_corpus_type_checks_cleanly() {
        let (src, lines) = generate_synthetic_mink_source(200);
        assert!(lines >= 150, "expected >= 150 lines, got {lines}");
        let out = mink_driver::check_source("bench.mink", &src);
        assert!(
            !out.has_errors(),
            "synthetic corpus failed to type-check:\n{}",
            out.render_diagnostics_plain()
        );
    }
}
