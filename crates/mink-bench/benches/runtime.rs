//! In-process Mink runtime execution benchmarks (`cargo bench -p mink-bench --bench runtime`).
//!
//! Each workload is compiled once via Cranelift JIT at `-O2` and invoked directly
//! in-process without spawning external binaries.

use mink_bench::{BenchConfig, BenchSuite, Throughput};
use mink_codegen::{CodegenOptions, JitProgram, OptLevel};

const WORKLOADS_SRC: &str = r#"
package main

import (
    "std/encoding/json"
    "std/sync"
)

fn fib(n int) int {
    if n <= 1 {
        return n
    }
    return fib(n - 1) + fib(n - 2)
}

fn BenchFib35() int {
    return fib(35)
}

fn BenchSieve500k() int {
    limit := 500000
    flags := make([]byte, 0)
    for i := 0; i <= limit; i += 1 {
        flags = append(flags, byte(1))
    }
    flags[0] = byte(0)
    flags[1] = byte(0)
    p := 2
    for p * p <= limit {
        if flags[p] != byte(0) {
            m := p * p
            for m <= limit {
                flags[m] = byte(0)
                m += p
            }
        }
        p += 1
    }
    count := 0
    for i := 2; i <= limit; i += 1 {
        if flags[i] != byte(0) {
            count += 1
        }
    }
    return count
}

type Node struct {
    left  Option[*Node]
    right Option[*Node]
    val   int
}

fn makeTree(depth int) *Node {
    if depth == 0 {
        n := Node{left: None, right: None, val: 1}
        return &n
    }
    l := makeTree(depth - 1)
    r := makeTree(depth - 1)
    n := Node{left: Some(l), right: Some(r), val: 1}
    return &n
}

fn checkTree(n *Node) int {
    total := n.val
    match n.left {
        Some(l) => { total += checkTree(l) }
        None => {}
    }
    match n.right {
        Some(r) => { total += checkTree(r) }
        None => {}
    }
    return total
}

fn BenchTrees13x10() int {
    sum := 0
    for i := 0; i < 10; i += 1 {
        t := makeTree(13)
        sum += checkTree(t)
    }
    return sum
}

fn BenchFanout2k() int {
    n := 2000
    ch := make(chan int, 256)
    wg := sync.NewWaitGroup()
    for i := 0; i < n; i += 1 {
        wg.Add(1)
        v := i
        go fn() {
            defer wg.Done()
            ch <- v * 2 + 1
        }()
    }
    sum := 0
    for i := 0; i < n; i += 1 {
        match <-ch {
            Some(x) => { sum += x }
            None => {}
        }
    }
    wg.Wait()
    return sum
}

fn BenchPingPong20k() int {
    rounds := 20000
    ping := make(chan int)
    pong := make(chan int)
    done := make(chan int, 1)
    go fn() {
        for i := 0; i < rounds; i += 1 {
            match <-ping {
                Some(v) => { pong <- v + 1 }
                None => { return }
            }
        }
        done <- 1
    }()
    acc := 0
    for i := 0; i < rounds; i += 1 {
        ping <- i
        match <-pong {
            Some(v) => { acc += v }
            None => {}
        }
    }
    _ = <-done
    return acc
}

fn BenchMap100k() int {
    n := 100000
    m := make(map[int]int)
    for i := 0; i < n; i += 1 {
        m[i] = i * 3 + 7
    }
    sum := 0
    for i := 0; i < n; i += 1 {
        match m[i] {
            Some(v) => { sum += v }
            None => {}
        }
    }
    for i := 0; i < n; i += 2 {
        delete(m, i)
    }
    return sum + len(m)
}

#[derive(Serialize, Deserialize)]
type Item struct {
    Id    int
    Name  string
    Price f64
}

#[derive(Serialize, Deserialize)]
type Order struct {
    OrderId int
    User    string
    Active  bool
    Tags    []string
    Items   []Item
}

fn BenchJson500() int {
    ord := Order{
        OrderId: 9001,
        User:    "ada-lovelace",
        Active:  true,
        Tags:    []string{"priority", "eu-west", "v2"},
        Items: []Item{
            Item{Id: 1, Name: "widget-alpha", Price: 19.5},
            Item{Id: 2, Name: "gadget-beta", Price: 42.25},
        },
    }
    acc := 0
    for i := 0; i < 500; i += 1 {
        match json.Marshal(ord) {
            Ok(raw) => {
                match json.Unmarshal[Order](raw) {
                    Ok(back) => { acc += back.OrderId + len(back.Items) }
                    Err(_) => { panic("unmarshal failed") }
                }
            }
            Err(_) => { panic("marshal failed") }
        }
    }
    return acc
}
"#;

fn compile_workloads() -> JitProgram {
    let opts = CodegenOptions {
        opt_level: OptLevel::O2,
        debug_info: false,
        ..CodegenOptions::default()
    };
    let mut out =
        mink_driver::check_source_with_opt("runtime_bench.mink", WORKLOADS_SRC, OptLevel::O2);
    assert!(
        !out.has_errors(),
        "runtime bench failed to compile:\n{}",
        out.render_diagnostics_plain()
    );
    out.compile_jit_with_options(&opts)
        .expect("JIT compilation failed")
}

fn main() {
    let cfg = BenchConfig::from_env();
    let jit = compile_workloads();
    let mut suite = BenchSuite::new("Mink Runtime Execution Benchmarks (JIT -O2)", cfg);

    suite.bench("fib35", 1, 5, None, || {
        let got = jit.call_i64("BenchFib35");
        assert_eq!(got, 9_227_465);
        got
    });

    suite.bench("sieve500k", 1, 5, Some(Throughput::Ops(500_000)), || {
        let got = jit.call_i64("BenchSieve500k");
        assert_eq!(got, 41_538);
        got
    });

    suite.bench("trees13x10", 1, 5, Some(Throughput::Ops(163_830)), || {
        let got = jit.call_i64("BenchTrees13x10");
        assert_eq!(got, 163_830);
        got
    });

    suite.bench("fanout2k", 1, 5, Some(Throughput::Ops(2_000)), || {
        let got = jit.call_i64("BenchFanout2k");
        assert_eq!(got, 4_000_000);
        got
    });

    suite.bench("pingpong20k", 1, 3, Some(Throughput::Ops(40_000)), || {
        let got = jit.call_i64("BenchPingPong20k");
        assert_eq!(got, 200_010_000);
        got
    });

    suite.bench("map100k", 1, 5, Some(Throughput::Ops(250_000)), || {
        let got = jit.call_i64("BenchMap100k");
        assert_eq!(got, 15_000_600_000);
        got
    });

    suite.bench("json500", 1, 5, Some(Throughput::Ops(500)), || {
        let got = jit.call_i64("BenchJson500");
        assert_eq!(got, 4_501_500);
        got
    });

    suite.print_report();
}
