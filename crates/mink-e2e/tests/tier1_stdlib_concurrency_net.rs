//! Tier 1 E2E Stdlib Concurrency, Networking, JSON & Testing Suite
//! (F25–F27, F33–F35 — 6 features × 5 tests = 30 tests).
//!
//! Every test is opaque-box, requirement-driven, parallel-safe (ephemeral loopback
//! `127.0.0.1:0`, zero hardcoded ports, panic-safe stdout capture), and runs strictly
//! in-process via Cranelift JIT (zero binary/process spawning, zero third-party library tests).

use std::time::Duration;

use mink_e2e::{indoc, run_fn_stdout_i64, run_i64, sched_stats, wait_for_sched_completed};

// ============================================================================
// F25: `std/net` (non-blocking TCP/UDP) (5 tests)
// ============================================================================

#[test]
fn tier1_f25_tcp_loopback_echo_and_addresses() {
    let src = indoc! {r#"
        package main

        import (
            "std/net"
            "std/strings"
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
                    if !strings.HasPrefix(addr, "127.0.0.1:") {
                        ln.Close()
                        return 1
                    }
                    if addr == "127.0.0.1:0" {
                        ln.Close()
                        return 2
                    }

                    serverDone := make(chan int, 1)
                    go fn() {
                        match ln.Accept() {
                            Ok(conn) => {
                                defer fn() { conn.Close() }()
                                match ReadExact(conn, 9) {
                                    Ok(req) => {
                                        if req != "ping-mink" {
                                            serverDone <- 101
                                            return
                                        }
                                        match conn.Write("echo:" + req) {
                                            Ok(n) => {
                                                if n != 14 {
                                                    serverDone <- 102
                                                    return
                                                }
                                                serverDone <- 0
                                            }
                                            Err(_) => { serverDone <- 103 }
                                        }
                                    }
                                    Err(_) => { serverDone <- 104 }
                                }
                            }
                            Err(_) => { serverDone <- 105 }
                        }
                    }()

                    serverJoined := false
                    defer fn() {
                        ln.Close()
                        if !serverJoined {
                            <-serverDone
                        }
                    }()

                    match net.Dial("tcp", addr) {
                        Ok(conn) => {
                            defer fn() { conn.Close() }()
                            if len(conn.LocalAddr()) == 0 { return 3 }
                            if conn.RemoteAddr() != addr { return 4 }

                            match conn.Write("ping-mink") {
                                Ok(n) => {
                                    if n != 9 { return 5 }
                                }
                                Err(_) => { return 6 }
                            }
                            match ReadExact(conn, 14) {
                                Ok(reply) => {
                                    if reply != "echo:ping-mink" { return 7 }
                                }
                                Err(_) => { return 8 }
                            }
                        }
                        Err(_) => { return 9 }
                    }

                    serverJoined = true
                    match <-serverDone {
                        Some(code) => {
                            if code != 0 { return 10 }
                        }
                        None => { return 11 }
                    }
                    return 0
                }
                Err(_) => { return 12 }
            }
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier1_f25_tcp_multi_client_concurrent_goroutines() {
    let src = indoc! {r#"
        package main

        import (
            "std/fmt"
            "std/net"
            "std/sync"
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

        fn HandleTcpEcho(conn net.Conn, wg *sync.WaitGroup) {
            defer wg.Done()
            defer fn() { conn.Close() }()
            match ReadExact(conn, 5) {
                Ok(req) => {
                    conn.Write("ok:" + req)
                }
                Err(_) => {}
            }
        }

        fn Run() int {
            match net.Listen("tcp", "127.0.0.1:0") {
                Ok(ln) => {
                    addr := ln.LocalAddr()
                    if len(addr) == 0 {
                        ln.Close()
                        return 1
                    }

                    serverDone := make(chan int, 1)
                    go fn() {
                        srvWg := sync.NewWaitGroup()
                        for i := 0; i < 6; i += 1 {
                            match ln.Accept() {
                                Ok(conn) => {
                                    srvWg.Add(1)
                                    go HandleTcpEcho(conn, &srvWg)
                                }
                                Err(_) => {
                                    srvWg.Wait()
                                    serverDone <- 1
                                    return
                                }
                            }
                        }
                        srvWg.Wait()
                        serverDone <- 0
                    }()

                    serverJoined := false
                    defer fn() {
                        ln.Close()
                        if !serverJoined {
                            <-serverDone
                        }
                    }()

                    clientWg := sync.NewWaitGroup()
                    clientRes := make(chan int, 6)
                    for i := 0; i < 6; i += 1 {
                        idx := i
                        clientWg.Add(1)
                        go fn() {
                            defer clientWg.Done()
                            tag := "cli-" + fmt.FormatInt(idx)
                            want := "ok:" + tag
                            match net.Dial("tcp", addr) {
                                Ok(conn) => {
                                    defer fn() { conn.Close() }()
                                    match conn.Write(tag) {
                                        Ok(n) => {
                                            if n != 5 {
                                                clientRes <- 0
                                                return
                                            }
                                        }
                                        Err(_) => {
                                            clientRes <- 0
                                            return
                                        }
                                    }
                                    match ReadExact(conn, 8) {
                                        Ok(reply) => {
                                            if reply == want {
                                                clientRes <- 1
                                            } else {
                                                clientRes <- 0
                                            }
                                        }
                                        Err(_) => { clientRes <- 0 }
                                    }
                                }
                                Err(_) => { clientRes <- 0 }
                            }
                        }()
                    }

                    clientWg.Wait()
                    passed := 0
                    recvErr := false
                    for i := 0; i < 6; i += 1 {
                        match <-clientRes {
                            Some(v) => { passed += v }
                            None => { recvErr = true }
                        }
                    }
                    if recvErr { return 2 }
                    if passed != 6 { return 3 }

                    serverJoined = true
                    match <-serverDone {
                        Some(code) => {
                            if code != 0 { return 4 }
                        }
                        None => { return 5 }
                    }
                    return 0
                }
                Err(_) => { return 6 }
            }
        }
    "#};

    let before = sched_stats();
    assert_eq!(run_i64(src, "Run"), 0);
    let after = wait_for_sched_completed(before.total_completed + 13, Duration::from_millis(500));
    assert!(
        after.total_completed >= before.total_completed + 13,
        "expected >= 13 completed goroutines (1 server + 6 handlers + 6 clients), before={}, after={}",
        before.total_completed,
        after.total_completed
    );
}

#[test]
fn tier1_f25_tcp_conn_as_io_read_write_closer() {
    let src = indoc! {r#"
        package main

        import (
            "std/io"
            "std/net"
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

        fn ExchangeViaRWC(rwc io.ReadWriteCloser, msg string) Result[string, string] {
            defer fn() { rwc.Close() }()
            match io.WriteString(rwc, msg) {
                Ok(_) => {}
                Err(e) => { return Err(e) }
            }
            return io.ReadAll(rwc)
        }

        fn Run() int {
            match net.Listen("tcp", "127.0.0.1:0") {
                Ok(ln) => {
                    addr := ln.LocalAddr()
                    if len(addr) == 0 {
                        ln.Close()
                        return 1
                    }

                    serverDone := make(chan int, 1)
                    go fn() {
                        match ln.Accept() {
                            Ok(conn) => {
                                defer fn() { conn.Close() }()
                                match ReadExact(conn, 12) {
                                    Ok(req) => {
                                        if req != "stream-check" {
                                            serverDone <- 1
                                            return
                                        }
                                        match conn.Write("ACK:" + req) {
                                            Ok(_) => { serverDone <- 0 }
                                            Err(_) => { serverDone <- 2 }
                                        }
                                    }
                                    Err(_) => { serverDone <- 3 }
                                }
                            }
                            Err(_) => { serverDone <- 4 }
                        }
                    }()

                    serverJoined := false
                    defer fn() {
                        ln.Close()
                        if !serverJoined {
                            <-serverDone
                        }
                    }()

                    match net.Dial("tcp", addr) {
                        Ok(conn) => {
                            match ExchangeViaRWC(conn, "stream-check") {
                                Ok(reply) => {
                                    if reply != "ACK:stream-check" { return 2 }
                                }
                                Err(_) => { return 3 }
                            }
                        }
                        Err(_) => { return 4 }
                    }

                    serverJoined = true
                    match <-serverDone {
                        Some(code) => {
                            if code != 0 { return 5 }
                        }
                        None => { return 6 }
                    }
                    return 0
                }
                Err(_) => { return 7 }
            }
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier1_f25_udp_loopback_datagrams_listen_udp() {
    let src = indoc! {r#"
        package main

        import (
            "std/net"
            "std/strings"
        )

        fn Run() int {
            match net.ListenUDP("udp", "127.0.0.1:0") {
                Ok(srv) => {
                    serverAddr := srv.LocalAddr()
                    if !strings.HasPrefix(serverAddr, "127.0.0.1:") {
                        srv.Close()
                        return 1
                    }

                    serverDone := make(chan int, 1)
                    go fn() {
                        for i := 0; i < 3; i += 1 {
                            match srv.ReadFrom(1024) {
                                Ok(pkt) => {
                                    msg := pkt.0
                                    peer := pkt.1
                                    match srv.WriteTo("udp:" + msg, peer) {
                                        Ok(_) => {}
                                        Err(_) => {
                                            serverDone <- 1
                                            return
                                        }
                                    }
                                }
                                Err(_) => {
                                    serverDone <- 2
                                    return
                                }
                            }
                        }
                        serverDone <- 0
                    }()

                    serverJoined := false
                    defer fn() {
                        srv.Close()
                        if !serverJoined {
                            <-serverDone
                        }
                    }()

                    match net.ListenUDP("udp", "127.0.0.1:0") {
                        Ok(cli) => {
                            defer fn() { cli.Close() }()
                            if !strings.HasPrefix(cli.LocalAddr(), "127.0.0.1:") { return 2 }
                            if cli.LocalAddr() == serverAddr { return 3 }

                            msgs := []string{"one", "two", "three"}
                            for _, m := range msgs {
                                match cli.WriteTo(m, serverAddr) {
                                    Ok(n) => {
                                        if n != len(m) { return 4 }
                                    }
                                    Err(_) => { return 5 }
                                }
                                match cli.ReadFrom(1024) {
                                    Ok(pkt) => {
                                        reply := pkt.0
                                        from := pkt.1
                                        if reply != "udp:" + m { return 6 }
                                        if len(from) == 0 { return 7 }
                                    }
                                    Err(_) => { return 8 }
                                }
                            }
                        }
                        Err(_) => { return 9 }
                    }

                    serverJoined = true
                    match <-serverDone {
                        Some(code) => {
                            if code != 0 { return 10 }
                        }
                        None => { return 11 }
                    }
                    return 0
                }
                Err(_) => { return 12 }
            }
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier1_f25_tcp_active_deadlines_set_read_write_deadline() {
    let src = indoc! {r#"
        package main

        import (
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

                    serverDone := make(chan int, 1)
                    go fn() {
                        match ln.Accept() {
                            Ok(conn) => {
                                defer fn() { conn.Close() }()
                                match conn.SetDeadline(time.Now() + 5000) {
                                    Ok(_) => {}
                                    Err(_) => {
                                        serverDone <- 1
                                        return
                                    }
                                }
                                match ReadExact(conn, 8) {
                                    Ok(req) => {
                                        if req != "deadline" {
                                            serverDone <- 2
                                            return
                                        }
                                    }
                                    Err(_) => {
                                        serverDone <- 3
                                        return
                                    }
                                }
                                match conn.SetWriteDeadline(time.Now() + 5000) {
                                    Ok(_) => {}
                                    Err(_) => {
                                        serverDone <- 4
                                        return
                                    }
                                }
                                match conn.Write("ok-timed") {
                                    Ok(_) => { serverDone <- 0 }
                                    Err(_) => { serverDone <- 5 }
                                }
                            }
                            Err(_) => { serverDone <- 6 }
                        }
                    }()

                    serverJoined := false
                    defer fn() {
                        ln.Close()
                        if !serverJoined {
                            <-serverDone
                        }
                    }()

                    match net.Dial("tcp", addr) {
                        Ok(conn) => {
                            defer fn() { conn.Close() }()
                            match conn.SetWriteDeadline(time.Now() + 5000) {
                                Ok(_) => {}
                                Err(_) => { return 2 }
                            }
                            match conn.Write("deadline") {
                                Ok(n) => {
                                    if n != 8 { return 3 }
                                }
                                Err(_) => { return 4 }
                            }
                            match conn.SetReadDeadline(time.Now() + 5000) {
                                Ok(_) => {}
                                Err(_) => { return 5 }
                            }
                            match ReadExact(conn, 8) {
                                Ok(reply) => {
                                    if reply != "ok-timed" { return 6 }
                                }
                                Err(_) => { return 7 }
                            }
                            match conn.SetDeadline(0) {
                                Ok(_) => {}
                                Err(_) => { return 8 }
                            }
                        }
                        Err(_) => { return 9 }
                    }

                    serverJoined = true
                    match <-serverDone {
                        Some(code) => {
                            if code != 0 { return 10 }
                        }
                        None => { return 11 }
                    }
                    return 0
                }
                Err(_) => { return 12 }
            }
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

// ============================================================================
// F26: `std/net/http` (5 tests)
// ============================================================================

#[test]
fn tier1_f26_http_get_status_and_body() {
    let src = indoc! {r#"
        package main

        import (
            "std/net"
            "std/net/http"
        )

        fn Run() int {
            match net.Listen("tcp", "127.0.0.1:0") {
                Ok(ln) => {
                    addr := ln.LocalAddr()
                    mux := http.NewServeMux()
                    mux.HandleFunc("/hello", fn(w http.ResponseWriter, r http.Request) {
                        if r.Method != "GET" {
                            w.WriteHeader(http.StatusNotFound)
                            return
                        }
                        w.WriteHeader(http.StatusOK)
                        w.Write("hello-http")
                    })

                    serverDone := make(chan int, 1)
                    go fn() {
                        http.Serve(ln, mux)
                        serverDone <- 1
                    }()
                    defer fn() {
                        ln.Close()
                        <-serverDone
                    }()

                    clientDone := make(chan int, 1)
                    go fn() {
                        match http.Get("http://" + addr + "/hello") {
                            Ok(resp) => {
                                if resp.StatusCode != http.StatusOK {
                                    clientDone <- 1
                                    return
                                }
                                if resp.Body != "hello-http" {
                                    clientDone <- 2
                                    return
                                }
                                clientDone <- 0
                            }
                            Err(_) => { clientDone <- 3 }
                        }
                    }()

                    match <-clientDone {
                        Some(code) => { return code }
                        None => { return 4 }
                    }
                }
                Err(_) => { return 5 }
            }
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier1_f26_http_post_body_echo_and_custom_headers() {
    let src = indoc! {r#"
        package main

        import (
            "std/net"
            "std/net/http"
        )

        fn Run() int {
            match net.Listen("tcp", "127.0.0.1:0") {
                Ok(ln) => {
                    addr := ln.LocalAddr()
                    base := "http://" + addr

                    mux := http.NewServeMux()
                    mux.HandleFunc("/echo", fn(w http.ResponseWriter, r http.Request) {
                        if r.Method != "POST" {
                            w.WriteHeader(http.StatusNotFound)
                            return
                        }
                        ct := r.Header.Get("Content-Type")
                        tok := r.Header.Get("X-Client-Token")
                        wh := w.Header()
                        wh.Set("X-Echo-Token", tok)
                        wh.Set("Content-Type", ct)
                        w.WriteHeader(http.StatusCreated)
                        w.Write("posted:" + r.Body)
                    })

                    serverDone := make(chan int, 1)
                    go fn() {
                        http.Serve(ln, mux)
                        serverDone <- 1
                    }()
                    defer fn() {
                        ln.Close()
                        <-serverDone
                    }()

                    c1Done := make(chan int, 1)
                    go fn() {
                        match http.NewRequest("POST", base + "/echo", "payload-42") {
                            Ok(req) => {
                                req.Header.Set("Content-Type", "text/plain")
                                req.Header.Set("X-Client-Token", "tok-99")
                                client := http.NewClient()
                                match client.Do(req) {
                                    Ok(resp) => {
                                        if resp.StatusCode != http.StatusCreated {
                                            c1Done <- 1
                                            return
                                        }
                                        if resp.Body != "posted:payload-42" {
                                            c1Done <- 2
                                            return
                                        }
                                        if resp.Header.Get("X-Echo-Token") != "tok-99" {
                                            c1Done <- 3
                                            return
                                        }
                                        if resp.Header.Get("Content-Type") != "text/plain" {
                                            c1Done <- 4
                                            return
                                        }
                                        c1Done <- 0
                                    }
                                    Err(_) => { c1Done <- 5 }
                                }
                            }
                            Err(_) => { c1Done <- 6 }
                        }
                    }()

                    c2Done := make(chan int, 1)
                    go fn() {
                        match http.Post(base + "/echo", "text/plain", "direct-post") {
                            Ok(resp) => {
                                if resp.StatusCode != http.StatusCreated {
                                    c2Done <- 7
                                    return
                                }
                                if resp.Body != "posted:direct-post" {
                                    c2Done <- 8
                                    return
                                }
                                c2Done <- 0
                            }
                            Err(_) => { c2Done <- 9 }
                        }
                    }()

                    r1 := <-c1Done
                    r2 := <-c2Done
                    match r1 {
                        Some(code) => {
                            if code != 0 { return code }
                        }
                        None => { return 10 }
                    }
                    match r2 {
                        Some(code) => {
                            if code != 0 { return code }
                        }
                        None => { return 11 }
                    }
                    return 0
                }
                Err(_) => { return 12 }
            }
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier1_f26_servemux_multi_route_dispatch_and_handler_func() {
    let src = indoc! {r#"
        package main

        import (
            "std/net"
            "std/net/http"
        )

        fn Run() int {
            match net.Listen("tcp", "127.0.0.1:0") {
                Ok(ln) => {
                    addr := ln.LocalAddr()
                    base := "http://" + addr

                    mux := http.NewServeMux()
                    mux.HandleFunc("/ping", fn(w http.ResponseWriter, r http.Request) {
                        w.WriteHeader(http.StatusOK)
                        w.Write("pong")
                    })
                    verHandler := http.NewHandlerFunc(fn(w http.ResponseWriter, r http.Request) {
                        w.WriteHeader(http.StatusOK)
                        w.Write("v1.0")
                    })
                    mux.Handle("/version", verHandler)
                    mux.HandleFunc("/api/items", fn(w http.ResponseWriter, r http.Request) {
                        w.WriteHeader(http.StatusOK)
                        w.Write("items-list")
                    })

                    serverDone := make(chan int, 1)
                    go fn() {
                        http.Serve(ln, mux)
                        serverDone <- 1
                    }()
                    defer fn() {
                        ln.Close()
                        <-serverDone
                    }()

                    clientDone := make(chan int, 1)
                    go fn() {
                        match http.Get(base + "/ping") {
                            Ok(r1) => {
                                if r1.StatusCode != http.StatusOK || r1.Body != "pong" {
                                    clientDone <- 1
                                    return
                                }
                            }
                            Err(_) => {
                                clientDone <- 2
                                return
                            }
                        }
                        match http.Get(base + "/version") {
                            Ok(r2) => {
                                if r2.StatusCode != http.StatusOK || r2.Body != "v1.0" {
                                    clientDone <- 3
                                    return
                                }
                            }
                            Err(_) => {
                                clientDone <- 4
                                return
                            }
                        }
                        match http.Get(base + "/api/items") {
                            Ok(r3) => {
                                if r3.StatusCode != http.StatusOK || r3.Body != "items-list" {
                                    clientDone <- 5
                                    return
                                }
                            }
                            Err(_) => {
                                clientDone <- 6
                                return
                            }
                        }
                        clientDone <- 0
                    }()

                    match <-clientDone {
                        Some(code) => { return code }
                        None => { return 7 }
                    }
                }
                Err(_) => { return 8 }
            }
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier1_f26_concurrent_parallel_http_clients() {
    let src = indoc! {r#"
        package main

        import (
            "std/fmt"
            "std/net"
            "std/net/http"
            "std/sync"
        )

        fn Run() int {
            match net.Listen("tcp", "127.0.0.1:0") {
                Ok(ln) => {
                    addr := ln.LocalAddr()
                    base := "http://" + addr

                    mux := http.NewServeMux()
                    mux.HandleFunc("/work", fn(w http.ResponseWriter, r http.Request) {
                        id := r.Header.Get("X-Worker-Id")
                        wh := w.Header()
                        wh.Set("X-Ack", id)
                        w.WriteHeader(http.StatusOK)
                        w.Write("done:" + id)
                    })

                    serverDone := make(chan int, 1)
                    go fn() {
                        http.Serve(ln, mux)
                        serverDone <- 1
                    }()
                    defer fn() {
                        ln.Close()
                        <-serverDone
                    }()

                    wg := sync.NewWaitGroup()
                    results := make(chan int, 6)
                    for i := 0; i < 6; i += 1 {
                        idx := i
                        wg.Add(1)
                        go fn() {
                            defer wg.Done()
                            id := fmt.FormatInt(idx)
                            match http.NewRequest("GET", base + "/work", "") {
                                Ok(req) => {
                                    req.Header.Set("X-Worker-Id", id)
                                    client := http.NewClient()
                                    match client.Do(req) {
                                        Ok(resp) => {
                                            if resp.StatusCode == http.StatusOK && resp.Body == "done:" + id && resp.Header.Get("X-Ack") == id {
                                                results <- 1
                                            } else {
                                                results <- 0
                                            }
                                        }
                                        Err(_) => { results <- 0 }
                                    }
                                }
                                Err(_) => { results <- 0 }
                            }
                        }()
                    }

                    wg.Wait()
                    passed := 0
                    for i := 0; i < 6; i += 1 {
                        match <-results {
                            Some(v) => { passed += v }
                            None => { return 1 }
                        }
                    }
                    if passed != 6 { return 2 }
                    return 0
                }
                Err(_) => { return 3 }
            }
        }
    "#};

    let before = sched_stats();
    assert_eq!(run_i64(src, "Run"), 0);
    let after = wait_for_sched_completed(before.total_completed + 7, Duration::from_millis(500));
    assert!(
        after.total_completed >= before.total_completed + 7,
        "expected >= 7 completed goroutines (1 server + 6 clients), before={}, after={}",
        before.total_completed,
        after.total_completed
    );
}

#[test]
fn tier1_f26_custom_handler_struct_and_header_read_write() {
    let src = indoc! {r#"
        package main

        import (
            "std/net"
            "std/net/http"
        )

        type GreetingHandler struct {
            Prefix string
            Tag string
        }

        impl http.Handler for GreetingHandler {
            fn ServeHTTP(self, w http.ResponseWriter, r http.Request) {
                user := r.Header.Get("X-User")
                wh := w.Header()
                wh.Set("X-Service", self.Tag)
                wh.Set("X-Greeted", user)
                w.WriteHeader(http.StatusOK)
                w.Write(self.Prefix + user + "@" + r.URL.Path)
            }
        }

        fn Run() int {
            match net.Listen("tcp", "127.0.0.1:0") {
                Ok(ln) => {
                    addr := ln.LocalAddr()
                    handler := GreetingHandler{Prefix: "hi:", Tag: "mink-api"}

                    serverDone := make(chan int, 1)
                    go fn() {
                        http.Serve(ln, handler)
                        serverDone <- 1
                    }()
                    defer fn() {
                        ln.Close()
                        <-serverDone
                    }()

                    clientDone := make(chan int, 1)
                    go fn() {
                        match http.NewRequest("GET", "http://" + addr + "/greet", "") {
                            Ok(req) => {
                                req.Header.Set("X-User", "ada")
                                client := http.NewClient()
                                match client.Do(req) {
                                    Ok(resp) => {
                                        if resp.StatusCode != http.StatusOK {
                                            clientDone <- 1
                                            return
                                        }
                                        if resp.Header.Get("X-Service") != "mink-api" {
                                            clientDone <- 2
                                            return
                                        }
                                        if resp.Header.Get("X-Greeted") != "ada" {
                                            clientDone <- 3
                                            return
                                        }
                                        if resp.Body != "hi:ada@/greet" {
                                            clientDone <- 4
                                            return
                                        }
                                        clientDone <- 0
                                    }
                                    Err(_) => { clientDone <- 5 }
                                }
                            }
                            Err(_) => { clientDone <- 6 }
                        }
                    }()

                    match <-clientDone {
                        Some(code) => { return code }
                        None => { return 7 }
                    }
                }
                Err(_) => { return 8 }
            }
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

// ============================================================================
// F27: `std/encoding/json` + `#[derive(Serialize, Deserialize)]` (5 tests)
// ============================================================================

#[test]
fn tier1_f27_parse_value_primitives_array_and_object() {
    let src = indoc! {r#"
        package main

        import "std/encoding/json"

        fn Run() int {
            match json.Parse("null") {
                Ok(v) => {
                    match v {
                        json.Value.Null => {}
                        _ => { return 1 }
                    }
                }
                Err(_) => { return 2 }
            }
            match json.Parse("true") {
                Ok(v) => {
                    match v {
                        json.Value.Bool(b) => {
                            if !b { return 3 }
                        }
                        _ => { return 4 }
                    }
                }
                Err(_) => { return 5 }
            }
            match json.Parse("false") {
                Ok(v) => {
                    match v {
                        json.Value.Bool(b) => {
                            if b { return 6 }
                        }
                        _ => { return 7 }
                    }
                }
                Err(_) => { return 8 }
            }
            match json.Parse("42.5") {
                Ok(v) => {
                    match v {
                        json.Value.Number(n) => {
                            if n != 42.5 { return 9 }
                        }
                        _ => { return 10 }
                    }
                }
                Err(_) => { return 11 }
            }
            match json.Parse("\"hello\\nmink\"") {
                Ok(v) => {
                    match v {
                        json.Value.String(s) => {
                            if s != "hello\nmink" { return 12 }
                        }
                        _ => { return 13 }
                    }
                }
                Err(_) => { return 14 }
            }

            raw := "{\"name\":\"mink\",\"nums\":[1,2,3],\"ok\":true,\"empty\":null}"
            match json.Parse(raw) {
                Ok(root) => {
                    match root {
                        json.Value.Object(m) => {
                            match m["name"] {
                                Some(nv) => {
                                    match nv {
                                        json.Value.String(s) => {
                                            if s != "mink" { return 15 }
                                        }
                                        _ => { return 16 }
                                    }
                                }
                                None => { return 17 }
                            }
                            match m["nums"] {
                                Some(av) => {
                                    match av {
                                        json.Value.Array(xs) => {
                                            if len(xs) != 3 { return 18 }
                                            for i := 0; i < 3; i += 1 {
                                                want := f64(i + 1)
                                                match xs[i] {
                                                    json.Value.Number(n) => {
                                                        if n != want { return 19 }
                                                    }
                                                    _ => { return 20 }
                                                }
                                            }
                                        }
                                        _ => { return 21 }
                                    }
                                }
                                None => { return 22 }
                            }
                            match m["ok"] {
                                Some(bv) => {
                                    match bv {
                                        json.Value.Bool(b) => {
                                            if !b { return 23 }
                                        }
                                        _ => { return 24 }
                                    }
                                }
                                None => { return 25 }
                            }
                            match m["empty"] {
                                Some(ev) => {
                                    match ev {
                                        json.Value.Null => {}
                                        _ => { return 26 }
                                    }
                                }
                                None => { return 27 }
                            }
                            match m["missing"] {
                                None => {}
                                Some(_) => { return 28 }
                            }
                        }
                        _ => { return 29 }
                    }
                }
                Err(_) => { return 30 }
            }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier1_f27_stringify_value_and_parse_roundtrip() {
    let src = indoc! {r#"
        package main

        import "std/encoding/json"

        fn Run() int {
            arr := []json.Value{
                json.Value.Number(1.0),
                json.Value.String("x"),
            }
            obj := make(map[string]json.Value)
            obj["nil"] = json.Value.Null
            obj["flag"] = json.Value.Bool(true)
            obj["score"] = json.Value.Number(12.5)
            obj["escaped"] = json.Value.String("a\"b\\c")
            obj["items"] = json.Value.Array(arr)

            encoded := json.Stringify(json.Value.Object(obj))
            if len(encoded) == 0 { return 1 }

            match json.Parse(encoded) {
                Ok(parsed) => {
                    match parsed {
                        json.Value.Object(m) => {
                            match m["nil"] {
                                Some(v) => {
                                    match v {
                                        json.Value.Null => {}
                                        _ => { return 2 }
                                    }
                                }
                                None => { return 3 }
                            }
                            match m["flag"] {
                                Some(v) => {
                                    match v {
                                        json.Value.Bool(b) => {
                                            if !b { return 4 }
                                        }
                                        _ => { return 5 }
                                    }
                                }
                                None => { return 6 }
                            }
                            match m["score"] {
                                Some(v) => {
                                    match v {
                                        json.Value.Number(n) => {
                                            if n != 12.5 { return 7 }
                                        }
                                        _ => { return 8 }
                                    }
                                }
                                None => { return 9 }
                            }
                            match m["escaped"] {
                                Some(v) => {
                                    match v {
                                        json.Value.String(s) => {
                                            if s != "a\"b\\c" { return 10 }
                                        }
                                        _ => { return 11 }
                                    }
                                }
                                None => { return 12 }
                            }
                            match m["items"] {
                                Some(v) => {
                                    match v {
                                        json.Value.Array(xs) => {
                                            if len(xs) != 2 { return 13 }
                                            match xs[0] {
                                                json.Value.Number(n) => {
                                                    if n != 1.0 { return 14 }
                                                }
                                                _ => { return 15 }
                                            }
                                            match xs[1] {
                                                json.Value.String(s) => {
                                                    if s != "x" { return 16 }
                                                }
                                                _ => { return 17 }
                                            }
                                        }
                                        _ => { return 18 }
                                    }
                                }
                                None => { return 19 }
                            }
                        }
                        _ => { return 20 }
                    }
                }
                Err(_) => { return 21 }
            }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier1_f27_marshal_and_unmarshal_builtin_types() {
    let src = indoc! {r#"
        package main

        import "std/encoding/json"

        fn Run() int {
            match json.Marshal(-42) {
                Ok(raw) => {
                    match json.Unmarshal[int](raw) {
                        Ok(v) => {
                            if v != -42 { return 1 }
                        }
                        Err(_) => { return 2 }
                    }
                }
                Err(_) => { return 3 }
            }

            match json.Marshal(true) {
                Ok(raw) => {
                    match json.Unmarshal[bool](raw) {
                        Ok(v) => {
                            if !v { return 4 }
                        }
                        Err(_) => { return 5 }
                    }
                }
                Err(_) => { return 6 }
            }

            match json.Marshal(3.5) {
                Ok(raw) => {
                    match json.Unmarshal[f64](raw) {
                        Ok(v) => {
                            if v != 3.5 { return 7 }
                        }
                        Err(_) => { return 8 }
                    }
                }
                Err(_) => { return 9 }
            }

            match json.Marshal("mink\"json") {
                Ok(raw) => {
                    match json.Unmarshal[string](raw) {
                        Ok(v) => {
                            if v != "mink\"json" { return 10 }
                        }
                        Err(_) => { return 11 }
                    }
                }
                Err(_) => { return 12 }
            }

            nums := []int{10, 20, 30}
            match json.Marshal(nums) {
                Ok(raw) => {
                    match json.Unmarshal[[]int](raw) {
                        Ok(xs) => {
                            if len(xs) != 3 || xs[0] != 10 || xs[1] != 20 || xs[2] != 30 {
                                return 13
                            }
                        }
                        Err(_) => { return 14 }
                    }
                }
                Err(_) => { return 15 }
            }

            m := make(map[string]int)
            m["a"] = 1
            m["b"] = 2
            match json.Marshal(m) {
                Ok(raw) => {
                    match json.Unmarshal[map[string]int](raw) {
                        Ok(back) => {
                            if len(back) != 2 { return 16 }
                            match back["a"] {
                                Some(v) => {
                                    if v != 1 { return 17 }
                                }
                                None => { return 18 }
                            }
                            match back["b"] {
                                Some(v) => {
                                    if v != 2 { return 19 }
                                }
                                None => { return 20 }
                            }
                        }
                        Err(_) => { return 21 }
                    }
                }
                Err(_) => { return 22 }
            }

            var someOpt Option[int] = Some(7)
            match json.Marshal(someOpt) {
                Ok(raw) => {
                    match json.Unmarshal[Option[int]](raw) {
                        Ok(back) => {
                            match back {
                                Some(v) => {
                                    if v != 7 { return 23 }
                                }
                                None => { return 24 }
                            }
                        }
                        Err(_) => { return 25 }
                    }
                }
                Err(_) => { return 26 }
            }

            var noneOpt Option[int] = None
            match json.Marshal(noneOpt) {
                Ok(raw) => {
                    match json.Unmarshal[Option[int]](raw) {
                        Ok(back) => {
                            match back {
                                None => {}
                                Some(_) => { return 27 }
                            }
                        }
                        Err(_) => { return 28 }
                    }
                }
                Err(_) => { return 29 }
            }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier1_f27_derive_nested_structs_slices_and_option_fields() {
    let src = indoc! {r#"
        package main

        import "std/encoding/json"

        #[derive(Serialize, Deserialize)]
        type Meta struct {
            Version int
            Label Option[string]
        }

        #[derive(Serialize, Deserialize)]
        type Order struct {
            Id int
            Meta Meta
            Items []string
            Note Option[string]
            Active bool
        }

        fn Run() int {
            ord1 := Order{
                Id: 101,
                Meta: Meta{Version: 1, Label: Some("v1")},
                Items: []string{"book", "pen"},
                Note: Some("rush"),
                Active: true,
            }
            match json.Marshal(ord1) {
                Ok(raw) => {
                    match json.Unmarshal[Order](raw) {
                        Ok(back) => {
                            if back.Id != 101 { return 1 }
                            if back.Meta.Version != 1 { return 2 }
                            match back.Meta.Label {
                                Some(l) => {
                                    if l != "v1" { return 3 }
                                }
                                None => { return 4 }
                            }
                            if len(back.Items) != 2 || back.Items[0] != "book" || back.Items[1] != "pen" {
                                return 5
                            }
                            match back.Note {
                                Some(n) => {
                                    if n != "rush" { return 6 }
                                }
                                None => { return 7 }
                            }
                            if !back.Active { return 8 }
                        }
                        Err(_) => { return 9 }
                    }
                }
                Err(_) => { return 10 }
            }

            ord2 := Order{
                Id: 102,
                Meta: Meta{Version: 3, Label: None},
                Items: []string{},
                Note: None,
                Active: false,
            }
            match json.Marshal(ord2) {
                Ok(raw) => {
                    match json.Unmarshal[Order](raw) {
                        Ok(back) => {
                            if back.Id != 102 || back.Meta.Version != 3 || back.Active { return 11 }
                            match back.Meta.Label {
                                None => {}
                                Some(_) => { return 12 }
                            }
                            match back.Note {
                                None => {}
                                Some(_) => { return 13 }
                            }
                            if len(back.Items) != 0 { return 14 }
                        }
                        Err(_) => { return 15 }
                    }
                }
                Err(_) => { return 16 }
            }

            hand := "{ \"Active\": true, \"Id\": 99, \"Items\": [\"a\", \"b\"], \"Meta\": { \"Label\": null, \"Version\": 2 }, \"Note\": \"ok\" }"
            match json.Unmarshal[Order](hand) {
                Ok(parsed) => {
                    if parsed.Id != 99 || !parsed.Active || parsed.Meta.Version != 2 { return 17 }
                    if len(parsed.Items) != 2 || parsed.Items[0] != "a" || parsed.Items[1] != "b" {
                        return 18
                    }
                    match parsed.Meta.Label {
                        None => {}
                        Some(_) => { return 19 }
                    }
                    match parsed.Note {
                        Some(n) => {
                            if n != "ok" { return 20 }
                        }
                        None => { return 21 }
                    }
                }
                Err(_) => { return 22 }
            }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier1_f27_derive_qualified_rename_and_skip_field_attrs() {
    let src = indoc! {r#"
        package main

        import (
            "std/encoding/json"
            "std/strings"
        )

        #[derive(json.Serialize, json.Deserialize)]
        type Profile struct {
            #[json(rename = "user_id")]
            Id int
            #[json(rename = "display_name")]
            Name string
            #[json(skip)]
            InternalToken string
            Role string
        }

        fn Run() int {
            prof := Profile{
                Id: 7,
                Name: "linus",
                InternalToken: "sec-xyz",
                Role: "admin",
            }
            raw := ""
            match json.Marshal(prof) {
                Ok(s) => { raw = s }
                Err(_) => { return 1 }
            }
            if strings.Contains(raw, "sec-xyz") { return 2 }

            match json.Parse(raw) {
                Ok(val) => {
                    match val {
                        json.Value.Object(obj) => {
                            match obj["user_id"] {
                                Some(v) => {
                                    match v {
                                        json.Value.Number(n) => {
                                            if n != 7.0 { return 3 }
                                        }
                                        _ => { return 4 }
                                    }
                                }
                                None => { return 5 }
                            }
                            match obj["display_name"] {
                                Some(v) => {
                                    match v {
                                        json.Value.String(s) => {
                                            if s != "linus" { return 6 }
                                        }
                                        _ => { return 7 }
                                    }
                                }
                                None => { return 8 }
                            }
                            match obj["Role"] {
                                Some(v) => {
                                    match v {
                                        json.Value.String(s) => {
                                            if s != "admin" { return 9 }
                                        }
                                        _ => { return 10 }
                                    }
                                }
                                None => { return 11 }
                            }
                            match obj["Id"] {
                                None => {}
                                Some(_) => { return 12 }
                            }
                            match obj["Name"] {
                                None => {}
                                Some(_) => { return 13 }
                            }
                            match obj["InternalToken"] {
                                None => {}
                                Some(_) => { return 14 }
                            }
                        }
                        _ => { return 15 }
                    }
                }
                Err(_) => { return 16 }
            }

            incoming := "{\"user_id\": 55, \"display_name\": \"ada\", \"InternalToken\": \"leaked-secret\", \"Role\": \"owner\"}"
            match json.Unmarshal[Profile](incoming) {
                Ok(p2) => {
                    if p2.Id != 55 { return 17 }
                    if p2.Name != "ada" { return 18 }
                    if p2.Role != "owner" { return 19 }
                    if p2.InternalToken == "leaked-secret" { return 20 }
                    if p2.InternalToken != "" { return 21 }
                }
                Err(_) => { return 22 }
            }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

// ============================================================================
// F33: `std/context` (5 tests)
// ============================================================================

#[test]
fn tier1_f33_background_and_todo_baseline_invariants() {
    let src = indoc! {r#"
        package main

        import "std/context"

        fn CheckBase(ctx context.Context) int {
            match ctx.Deadline() {
                None => {}
                Some(_) => { return 1 }
            }
            match ctx.Err() {
                None => {}
                Some(_) => { return 2 }
            }
            match ctx.Value("k") {
                None => {}
                Some(_) => { return 3 }
            }
            done := ctx.Done()
            closed := false
            select {
                <-done => { closed = true }
                default => {}
            }
            if closed { return 4 }
            return 0
        }

        fn Run() int {
            bg := context.Background()
            rc1 := CheckBase(bg)
            if rc1 != 0 { return rc1 }

            td := context.TODO()
            rc2 := CheckBase(td)
            if rc2 != 0 { return 10 + rc2 }

            if len(context.Canceled) == 0 { return 20 }
            if len(context.DeadlineExceeded) == 0 { return 21 }
            if context.Canceled == context.DeadlineExceeded { return 22 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier1_f33_with_cancel_propagates_to_goroutine_and_child() {
    let src = indoc! {r#"
        package main

        import (
            "std/context"
            "std/time"
        )

        fn Run() int {
            parent, cancelParent := context.WithCancel(context.Background())
            defer cancelParent()
            child, cancelChild := context.WithCancel(parent)
            defer cancelChild()

            match parent.Err() {
                None => {}
                Some(_) => { return 1 }
            }
            match child.Err() {
                None => {}
                Some(_) => { return 2 }
            }

            cdoneCheck := child.Done()
            premature := false
            select {
                <-cdoneCheck => { premature = true }
                default => {}
            }
            if premature { return 3 }

            started := make(chan int, 1)
            finished := make(chan int, 1)

            go fn() {
                cdone := child.Done()
                guard := time.After(2000)
                started <- 1
                select {
                    <-cdone => {
                        match child.Err() {
                            Some(e) => {
                                if e == context.Canceled {
                                    finished <- 1
                                } else {
                                    finished <- 2
                                }
                            }
                            None => { finished <- 3 }
                        }
                    }
                    <-guard => { finished <- 4 }
                }
            }()

            match <-started {
                Some(_) => {}
                None => { return 4 }
            }
            cancelParent()

            match <-finished {
                Some(v) => {
                    if v != 1 { return 5 }
                }
                None => { return 6 }
            }

            match parent.Err() {
                Some(e) => {
                    if e != context.Canceled { return 7 }
                }
                None => { return 8 }
            }
            match child.Err() {
                Some(e) => {
                    if e != context.Canceled { return 9 }
                }
                None => { return 10 }
            }

            cancelParent()
            match parent.Err() {
                Some(e) => {
                    if e != context.Canceled { return 11 }
                }
                None => { return 12 }
            }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier1_f33_with_timeout_auto_expiration() {
    let src = indoc! {r#"
        package main

        import (
            "std/context"
            "std/time"
        )

        fn Run() int {
            start := time.Now()
            ctx, cancel := context.WithTimeout(context.Background(), 30)
            defer cancel()

            match ctx.Deadline() {
                Some(dl) => {
                    if dl < start { return 1 }
                }
                None => { return 2 }
            }
            match ctx.Err() {
                None => {}
                Some(_) => { return 3 }
            }

            done := ctx.Done()
            guard := time.After(2000)
            expired := false
            select {
                <-done => { expired = true }
                <-guard => { expired = false }
            }
            if !expired { return 4 }
            if time.Since(start) < 15 { return 5 }

            match ctx.Err() {
                Some(e) => {
                    if e != context.DeadlineExceeded { return 6 }
                }
                None => { return 7 }
            }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier1_f33_with_deadline_and_deadline_inheritance() {
    let src = indoc! {r#"
        package main

        import (
            "std/context"
            "std/time"
        )

        fn Run() int {
            target := time.Now() + 35
            parent, cancelParent := context.WithDeadline(context.Background(), target)
            defer cancelParent()

            match parent.Deadline() {
                Some(pd) => {
                    if pd != target { return 1 }
                }
                None => { return 2 }
            }

            child, cancelChild := context.WithDeadline(parent, target + 5000)
            defer cancelChild()

            match child.Deadline() {
                Some(cd) => {
                    if cd > target { return 3 }
                    if cd != target { return 4 }
                }
                None => { return 5 }
            }

            cdone := child.Done()
            guard := time.After(2000)
            expired := false
            select {
                <-cdone => { expired = true }
                <-guard => { expired = false }
            }
            if !expired { return 6 }

            match parent.Err() {
                Some(e) => {
                    if e != context.DeadlineExceeded { return 7 }
                }
                None => { return 8 }
            }
            match child.Err() {
                Some(e) => {
                    if e != context.DeadlineExceeded { return 9 }
                }
                None => { return 10 }
            }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier1_f33_with_value_parent_child_lookup_and_shadowing() {
    let src = indoc! {r#"
        package main

        import "std/context"

        fn Run() int {
            root := context.WithValue(context.Background(), "req_id", "r-100")
            mid := context.WithValue(root, "user", "ada")
            child := context.WithValue(mid, "user", "grace")
            leaf, cancel := context.WithCancel(child)
            defer cancel()

            match root.Value("req_id") {
                Some(v) => {
                    if v != "r-100" { return 1 }
                }
                None => { return 2 }
            }
            match root.Value("user") {
                None => {}
                Some(_) => { return 3 }
            }

            match mid.Value("user") {
                Some(v) => {
                    if v != "ada" { return 4 }
                }
                None => { return 5 }
            }

            match child.Value("user") {
                Some(v) => {
                    if v != "grace" { return 6 }
                }
                None => { return 7 }
            }
            match child.Value("req_id") {
                Some(v) => {
                    if v != "r-100" { return 8 }
                }
                None => { return 9 }
            }

            match leaf.Value("req_id") {
                Some(v) => {
                    if v != "r-100" { return 10 }
                }
                None => { return 11 }
            }
            match leaf.Value("user") {
                Some(v) => {
                    if v != "grace" { return 12 }
                }
                None => { return 13 }
            }
            match leaf.Value("missing") {
                None => {}
                Some(_) => { return 14 }
            }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

// ============================================================================
// F34: `std/sync/atomic` (5 tests)
// ============================================================================

#[test]
fn tier1_f34_int64_load_store_add_swap_cas() {
    let src = indoc! {r#"
        package main

        import "std/sync/atomic"

        fn Run() int {
            a := atomic.NewInt64(10)
            if int(a.Load()) != 10 { return 1 }

            a.Store(25)
            if int(a.Load()) != 25 { return 2 }

            if int(a.Add(17)) != 42 { return 3 }
            if int(a.Load()) != 42 { return 4 }

            if int(a.Add(-12)) != 30 { return 5 }
            if int(a.Load()) != 30 { return 6 }

            if int(a.Swap(100)) != 30 { return 7 }
            if int(a.Load()) != 100 { return 8 }

            if !a.CompareAndSwap(100, 250) { return 9 }
            if int(a.Load()) != 250 { return 10 }

            if a.CompareAndSwap(100, 999) { return 11 }
            if int(a.Load()) != 250 { return 12 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier1_f34_uint64_load_store_add_swap_cas() {
    let src = indoc! {r#"
        package main

        import "std/sync/atomic"

        fn Run() int {
            u := atomic.NewUint64(0)
            if int(u.Load()) != 0 { return 1 }

            u.Store(1000)
            if int(u.Load()) != 1000 { return 2 }

            if int(u.Add(500)) != 1500 { return 3 }
            if int(u.Load()) != 1500 { return 4 }

            if int(u.Swap(75)) != 1500 { return 5 }
            if int(u.Load()) != 75 { return 6 }

            if !u.CompareAndSwap(75, 420) { return 7 }
            if int(u.Load()) != 420 { return 8 }

            if u.CompareAndSwap(75, 999) { return 9 }
            if int(u.Load()) != 420 { return 10 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier1_f34_int32_load_store_add_swap_cas() {
    let src = indoc! {r#"
        package main

        import "std/sync/atomic"

        fn Run() int {
            x := atomic.NewInt32(-5)
            if int(x.Load()) != -5 { return 1 }

            x.Store(12)
            if int(x.Load()) != 12 { return 2 }

            if int(x.Add(8)) != 20 { return 3 }
            if int(x.Load()) != 20 { return 4 }

            if int(x.Add(-30)) != -10 { return 5 }
            if int(x.Load()) != -10 { return 6 }

            if int(x.Swap(64)) != -10 { return 7 }
            if int(x.Load()) != 64 { return 8 }

            if !x.CompareAndSwap(64, 128) { return 9 }
            if int(x.Load()) != 128 { return 10 }

            if x.CompareAndSwap(64, 0) { return 11 }
            if int(x.Load()) != 128 { return 12 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier1_f34_bool_load_store_swap_cas() {
    let src = indoc! {r#"
        package main

        import "std/sync/atomic"

        fn Run() int {
            b := atomic.NewBool(false)
            if b.Load() { return 1 }

            b.Store(true)
            if !b.Load() { return 2 }

            if !b.Swap(false) { return 3 }
            if b.Load() { return 4 }

            if b.Swap(true) { return 5 }
            if !b.Load() { return 6 }

            if !b.CompareAndSwap(true, false) { return 7 }
            if b.Load() { return 8 }

            if b.CompareAndSwap(true, true) { return 9 }
            if b.Load() { return 10 }

            if !b.CompareAndSwap(false, true) { return 11 }
            if !b.Load() { return 12 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier1_f34_multi_goroutine_lock_free_add_and_cas_convergence() {
    let src = indoc! {r#"
        package main

        import (
            "std/sync"
            "std/sync/atomic"
        )

        fn Worker(
            addCounter *atomic.Int64,
            casCounter *atomic.Int64,
            claimFlag *atomic.Bool,
            winners *atomic.Int64,
            wg *sync.WaitGroup,
        ) {
            defer wg.Done()
            if claimFlag.CompareAndSwap(false, true) {
                winners.Add(1)
            }
            for step := 0; step < 250; step += 1 {
                addCounter.Add(1)
                for {
                    cur := casCounter.Load()
                    if casCounter.CompareAndSwap(cur, cur + 1) {
                        break
                    }
                }
            }
        }

        fn Run() int {
            addCounter := atomic.NewInt64(0)
            casCounter := atomic.NewInt64(0)
            claimFlag := atomic.NewBool(false)
            winners := atomic.NewInt64(0)
            wg := sync.NewWaitGroup()

            for i := 0; i < 8; i += 1 {
                wg.Add(1)
                go Worker(&addCounter, &casCounter, &claimFlag, &winners, &wg)
            }
            wg.Wait()

            if int(addCounter.Load()) != 2000 { return 1 }
            if int(casCounter.Load()) != 2000 { return 2 }
            if int(winners.Load()) != 1 { return 3 }
            if !claimFlag.Load() { return 4 }
            return 0
        }
    "#};

    let before = sched_stats();
    assert_eq!(run_i64(src, "Run"), 0);
    let after = wait_for_sched_completed(before.total_completed + 8, Duration::from_millis(500));
    assert!(
        after.total_completed >= before.total_completed + 8,
        "expected >= 8 completed worker goroutines, before={}, after={}",
        before.total_completed,
        after.total_completed
    );
}

// ============================================================================
// F35: `std/testing` (5 tests — ALL run via `run_fn_stdout_i64` for parallel stdout safety)
// ============================================================================

#[test]
fn tier1_f35_new_t_name_log_and_logf() {
    let src = indoc! {r#"
        package main

        import "std/testing"

        fn Run() int {
            t := testing.NewT("TestSample")
            if t.Name() != "TestSample" { return 1 }
            if t.Failed() { return 2 }
            if t.Skipped() { return 3 }

            t.Log("starting sample")
            t.Logf("phase=%s status=%s", "init", "ok")

            if t.Failed() { return 4 }
            if t.Skipped() { return 5 }
            if t.Name() != "TestSample" { return 6 }
            return 0
        }
    "#};
    let (ret, _stdout) = run_fn_stdout_i64(src, "Run");
    assert_eq!(ret, 0);
}

#[test]
fn tier1_f35_assert_and_assert_eq_pass_and_fail_recording() {
    let src = indoc! {r#"
        package main

        import "std/testing"

        fn Run() int {
            tPass := testing.NewT("TestPass")
            tPass.Assert(true, "ok")
            tPass.AssertEq(2 + 2, 4)
            tPass.AssertEq("mink", "mi" + "nk")
            if tPass.Failed() { return 1 }
            if tPass.Skipped() { return 2 }

            tFail1 := testing.NewT("TestFailAssert")
            tFail1.Assert(false, "broken")
            if !tFail1.Failed() { return 3 }
            if tFail1.Skipped() { return 4 }

            tFail2 := testing.NewT("TestFailEq")
            tFail2.AssertEq(10, 20)
            if !tFail2.Failed() { return 5 }
            if tFail2.Skipped() { return 6 }
            return 0
        }
    "#};
    let (ret, _stdout) = run_fn_stdout_i64(src, "Run");
    assert_eq!(ret, 0);
}

#[test]
fn tier1_f35_error_errorf_and_fail_non_aborting() {
    let src = indoc! {r#"
        package main

        import "std/testing"

        fn Run() int {
            t1 := testing.NewT("TestError")
            if t1.Failed() { return 1 }
            t1.Error("first")
            if !t1.Failed() { return 2 }
            t1.Errorf("second: %s", "detail")
            if !t1.Failed() || t1.Skipped() { return 3 }

            t2 := testing.NewT("TestFail")
            if t2.Failed() { return 4 }
            t2.Fail()
            if !t2.Failed() || t2.Skipped() { return 5 }
            return 0
        }
    "#};
    let (ret, _stdout) = run_fn_stdout_i64(src, "Run");
    assert_eq!(ret, 0);
}

#[test]
fn tier1_f35_run_subtests_hierarchy_and_failure_propagation() {
    let src = indoc! {r#"
        package main

        import "std/testing"

        fn Run() int {
            parent := testing.NewT("TestSuite")
            ok1 := parent.Run("alpha", fn(st *testing.T) {
                if st.Name() != "TestSuite/alpha" {
                    st.Error("bad subtest name")
                }
                st.AssertEq(3 * 7, 21)
                nestedOk := st.Run("nested", fn(nt *testing.T) {
                    if nt.Name() != "TestSuite/alpha/nested" {
                        nt.Error("bad nested name")
                    }
                })
                if !nestedOk {
                    st.Error("nested subtest failed")
                }
            })
            if !ok1 || parent.Failed() { return 1 }

            ok2 := parent.Run("beta", fn(st *testing.T) {
                st.Error("beta failed")
            })
            if ok2 || !parent.Failed() { return 2 }
            return 0
        }
    "#};
    let (ret, _stdout) = run_fn_stdout_i64(src, "Run");
    assert_eq!(ret, 0);
}

#[test]
fn tier1_f35_parallel_and_skip_isolated() {
    let src = indoc! {r#"
        package main

        import "std/testing"

        fn Run() int {
            tPar := testing.NewT("TestParallel")
            tPar.Parallel()
            tPar.Log("parallel enabled")
            tPar.Assert(true, "ok")
            if tPar.Failed() || tPar.Skipped() { return 1 }

            tSkip := testing.NewT("TestDirectSkip")
            afterSkip := false
            fn() {
                defer fn() { recover() }()
                tSkip.Skip("not applicable")
                afterSkip = true
            }()
            if afterSkip || !tSkip.Skipped() || tSkip.Failed() { return 2 }

            parent := testing.NewT("TestSkipParent")
            reached := false
            ok := parent.Run("sub_skip", fn(st *testing.T) {
                st.SkipNow()
                reached = true
            })
            if !ok || reached || parent.Failed() { return 3 }
            return 0
        }
    "#};
    let (ret, _stdout) = run_fn_stdout_i64(src, "Run");
    assert_eq!(ret, 0);
}
