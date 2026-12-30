//! Tier 2 E2E Stdlib Concurrency, Networking, JSON, Context, Atomic & Testing Suite
//! — Boundary, Corner & Error Cases (F25–F27, F33–F35 — 6 features × 5 tests = 30 tests).
//!
//! Every test is opaque-box, requirement-driven, parallel-safe (ephemeral loopback
//! `127.0.0.1:0`, zero hardcoded ports, LIFO-safe single-`defer` teardown + scheduler
//! completion synchronization, panic-safe stdout capture on all `std/testing` tests),
//! and runs strictly in-process via Cranelift JIT (zero binary/process spawning,
//! zero third-party library tests).

use std::time::Duration;

use mink_e2e::{indoc, run_fn_stdout_i64, run_i64, sched_stats, wait_for_sched_completed};

// ============================================================================
// F25: `std/net` (non-blocking TCP/UDP) (5 tests)
// ============================================================================

#[test]
fn tier2_f25_tcp_dial_refused_on_closed_ephemeral_port() {
    let src = indoc! {r#"
        package main

        import (
            "std/net"
            "std/strings"
        )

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
                    match ln.Close() {
                        Ok(_) => {}
                        Err(_) => { return 3 }
                    }

                    match net.Dial("tcp", addr) {
                        Ok(c) => {
                            c.Close()
                            return 4
                        }
                        Err(e) => {
                            if len(e) == 0 { return 5 }
                        }
                    }

                    match ln.Accept() {
                        Ok(c) => {
                            c.Close()
                            return 6
                        }
                        Err(e2) => {
                            if len(e2) == 0 { return 7 }
                        }
                    }
                    return 0
                }
                Err(_) => { return 8 }
            }
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier2_f25_tcp_expired_and_short_read_deadline_timeout() {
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

                    releaseServer := make(chan int, 1)
                    serverDone := make(chan int, 1)
                    go fn() {
                        match ln.Accept() {
                            Ok(conn) => {
                                defer fn() { conn.Close() }()
                                match <-releaseServer {
                                    Some(_) => {}
                                    None => {
                                        serverDone <- 101
                                        return
                                    }
                                }
                                match conn.Write("after-timeout") {
                                    Ok(n) => {
                                        if n != 13 {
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
                    }()

                    lnClosed := false
                    serverReleased := false
                    serverJoined := false
                    defer fn() {
                        if !lnClosed {
                            ln.Close()
                            lnClosed = true
                        }
                        if !serverReleased {
                            releaseServer <- 1
                            serverReleased = true
                        }
                        if !serverJoined {
                            <-serverDone
                            serverJoined = true
                        }
                    }()

                    match net.Dial("tcp", addr) {
                        Ok(conn) => {
                            defer fn() { conn.Close() }()

                            match conn.SetReadDeadline(time.Now() - 1000) {
                                Ok(_) => {}
                                Err(_) => { return 2 }
                            }
                            t0 := time.Now()
                            match conn.Read(64) {
                                Ok(_) => { return 3 }
                                Err(e) => {
                                    if len(e) == 0 { return 4 }
                                }
                            }
                            if time.Since(t0) >= 1000 { return 5 }

                            match conn.SetReadDeadline(time.Now() + 30) {
                                Ok(_) => {}
                                Err(_) => { return 6 }
                            }
                            t1 := time.Now()
                            match conn.Read(64) {
                                Ok(_) => { return 7 }
                                Err(e2) => {
                                    if len(e2) == 0 { return 8 }
                                }
                            }
                            if time.Since(t1) >= 2000 { return 9 }

                            match conn.SetReadDeadline(0) {
                                Ok(_) => {}
                                Err(_) => { return 10 }
                            }
                            serverReleased = true
                            releaseServer <- 1

                            match ReadExact(conn, 13) {
                                Ok(msg) => {
                                    if msg != "after-timeout" { return 11 }
                                }
                                Err(_) => { return 12 }
                            }
                        }
                        Err(_) => { return 15 }
                    }

                    serverJoined = true
                    match <-serverDone {
                        Some(code) => {
                            if code != 0 { return 13 }
                        }
                        None => { return 14 }
                    }
                    return 0
                }
                Err(_) => { return 16 }
            }
        }
    "#};

    let before = sched_stats();
    assert_eq!(run_i64(src, "Run"), 0);
    let after = wait_for_sched_completed(before.total_completed + 1, Duration::from_millis(500));
    assert!(
        after.total_completed > before.total_completed,
        "expected >= 1 completed goroutine (deadline server), before={}, after={}",
        before.total_completed,
        after.total_completed
    );
}

#[test]
fn tier2_f25_tcp_read_write_on_closed_conn_errors() {
    let src = indoc! {r#"
        package main

        import "std/net"

        fn Run() int {
            match net.Listen("tcp", "127.0.0.1:0") {
                Ok(ln) => {
                    addr := ln.LocalAddr()
                    if len(addr) == 0 {
                        ln.Close()
                        return 1
                    }

                    releaseServer := make(chan int, 1)
                    serverDone := make(chan int, 1)
                    go fn() {
                        match ln.Accept() {
                            Ok(conn) => {
                                defer fn() { conn.Close() }()
                                <-releaseServer
                                serverDone <- 0
                            }
                            Err(_) => { serverDone <- 1 }
                        }
                    }()

                    lnClosed := false
                    serverReleased := false
                    serverJoined := false
                    defer fn() {
                        if !lnClosed {
                            ln.Close()
                            lnClosed = true
                        }
                        if !serverReleased {
                            releaseServer <- 1
                            serverReleased = true
                        }
                        if !serverJoined {
                            <-serverDone
                            serverJoined = true
                        }
                    }()

                    match net.Dial("tcp", addr) {
                        Ok(conn) => {
                            match conn.Close() {
                                Ok(_) => {}
                                Err(_) => { return 2 }
                            }
                            match conn.Read(32) {
                                Ok(_) => { return 3 }
                                Err(e1) => {
                                    if len(e1) == 0 { return 4 }
                                }
                            }
                            match conn.Write("after-close") {
                                Ok(_) => { return 5 }
                                Err(e2) => {
                                    if len(e2) == 0 { return 6 }
                                }
                            }
                        }
                        Err(_) => { return 9 }
                    }

                    serverReleased = true
                    releaseServer <- 1
                    serverJoined = true
                    match <-serverDone {
                        Some(code) => {
                            if code != 0 { return 7 }
                        }
                        None => { return 8 }
                    }
                    return 0
                }
                Err(_) => { return 10 }
            }
        }
    "#};

    let before = sched_stats();
    assert_eq!(run_i64(src, "Run"), 0);
    let after = wait_for_sched_completed(before.total_completed + 1, Duration::from_millis(500));
    assert!(
        after.total_completed > before.total_completed,
        "expected >= 1 completed goroutine (closed-conn server), before={}, after={}",
        before.total_completed,
        after.total_completed
    );
}

#[test]
fn tier2_f25_tcp_zero_byte_write_and_clean_eof_on_peer_close() {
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
                            Ok(c1) => {
                                match ReadExact(c1, 4) {
                                    Ok(req) => {
                                        if req != "ping" {
                                            c1.Close()
                                            serverDone <- 101
                                            return
                                        }
                                    }
                                    Err(_) => {
                                        c1.Close()
                                        serverDone <- 102
                                        return
                                    }
                                }
                                match c1.Write("") {
                                    Ok(n0) => {
                                        if n0 != 0 {
                                            c1.Close()
                                            serverDone <- 103
                                            return
                                        }
                                    }
                                    Err(_) => {
                                        c1.Close()
                                        serverDone <- 104
                                        return
                                    }
                                }
                                match c1.Write("pong") {
                                    Ok(n) => {
                                        if n != 4 {
                                            c1.Close()
                                            serverDone <- 105
                                            return
                                        }
                                    }
                                    Err(_) => {
                                        c1.Close()
                                        serverDone <- 106
                                        return
                                    }
                                }
                                c1.Close()
                            }
                            Err(_) => {
                                serverDone <- 107
                                return
                            }
                        }

                        match ln.Accept() {
                            Ok(c2) => {
                                c2.Close()
                                serverDone <- 0
                            }
                            Err(_) => { serverDone <- 108 }
                        }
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

                    match net.Dial("tcp", addr) {
                        Ok(conn1) => {
                            defer fn() { conn1.Close() }()
                            match conn1.Write("") {
                                Ok(n0) => {
                                    if n0 != 0 { return 2 }
                                }
                                Err(_) => { return 3 }
                            }
                            match conn1.Write("ping") {
                                Ok(n) => {
                                    if n != 4 { return 4 }
                                }
                                Err(_) => { return 5 }
                            }
                            match ReadExact(conn1, 4) {
                                Ok(reply) => {
                                    if reply != "pong" { return 6 }
                                }
                                Err(_) => { return 7 }
                            }
                            match conn1.Read(64) {
                                Ok(eof1) => {
                                    if len(eof1) != 0 { return 8 }
                                }
                                Err(_) => { return 9 }
                            }
                            match conn1.Read(64) {
                                Ok(eof2) => {
                                    if len(eof2) != 0 { return 10 }
                                }
                                Err(_) => { return 11 }
                            }
                        }
                        Err(_) => { return 16 }
                    }

                    match net.Dial("tcp", addr) {
                        Ok(conn2) => {
                            defer fn() { conn2.Close() }()
                            match io.ReadAll(conn2) {
                                Ok(empty) => {
                                    if empty != "" { return 12 }
                                }
                                Err(_) => { return 13 }
                            }
                        }
                        Err(_) => { return 17 }
                    }

                    serverJoined = true
                    match <-serverDone {
                        Some(code) => {
                            if code != 0 { return 14 }
                        }
                        None => { return 15 }
                    }
                    return 0
                }
                Err(_) => { return 18 }
            }
        }
    "#};

    let before = sched_stats();
    assert_eq!(run_i64(src, "Run"), 0);
    let after = wait_for_sched_completed(before.total_completed + 1, Duration::from_millis(500));
    assert!(
        after.total_completed > before.total_completed,
        "expected >= 1 completed goroutine (eof server), before={}, after={}",
        before.total_completed,
        after.total_completed
    );
}

#[test]
fn tier2_f25_invalid_addresses_unsupported_networks_and_closed_udp() {
    let src = indoc! {r#"
        package main

        import (
            "std/net"
            "std/time"
        )

        fn Run() int {
            match net.Listen("tcp", "") {
                Ok(ln) => {
                    ln.Close()
                    return 1
                }
                Err(e) => {
                    if len(e) == 0 { return 2 }
                }
            }
            match net.Listen("tcp", "127.0.0.1:99999") {
                Ok(ln) => {
                    ln.Close()
                    return 3
                }
                Err(e) => {
                    if len(e) == 0 { return 4 }
                }
            }
            match net.Listen("invalidnet", "127.0.0.1:0") {
                Ok(ln) => {
                    ln.Close()
                    return 5
                }
                Err(e) => {
                    if len(e) == 0 { return 6 }
                }
            }
            match net.Dial("tcp", "missing-port") {
                Ok(c) => {
                    c.Close()
                    return 7
                }
                Err(e) => {
                    if len(e) == 0 { return 8 }
                }
            }
            match net.Dial("invalidnet", "127.0.0.1:80") {
                Ok(c) => {
                    c.Close()
                    return 9
                }
                Err(e) => {
                    if len(e) == 0 { return 10 }
                }
            }
            match net.ListenUDP("udp", "127.0.0.1:99999") {
                Ok(u) => {
                    u.Close()
                    return 11
                }
                Err(e) => {
                    if len(e) == 0 { return 12 }
                }
            }
            match net.ListenUDP("invalidnet", "127.0.0.1:0") {
                Ok(u) => {
                    u.Close()
                    return 13
                }
                Err(e) => {
                    if len(e) == 0 { return 14 }
                }
            }

            match net.ListenUDP("udp", "127.0.0.1:0") {
                Ok(udp) => {
                    udpAddr := udp.LocalAddr()
                    match udp.WriteTo("bad-dest", "not-a-valid-addr") {
                        Ok(_) => {
                            udp.Close()
                            return 16
                        }
                        Err(e) => {
                            if len(e) == 0 {
                                udp.Close()
                                return 17
                            }
                        }
                    }

                    readerDone := make(chan int, 1)
                    go fn() {
                        match udp.ReadFrom(256) {
                            Ok(_) => { readerDone <- 1 }
                            Err(e) => {
                                if len(e) == 0 {
                                    readerDone <- 2
                                } else {
                                    readerDone <- 0
                                }
                            }
                        }
                    }()

                    udpClosed := false
                    readerJoined := false
                    defer fn() {
                        if !udpClosed {
                            udp.Close()
                            udpClosed = true
                        }
                        if !readerJoined {
                            <-readerDone
                            readerJoined = true
                        }
                    }()

                    time.Sleep(20)
                    udpClosed = true
                    match udp.Close() {
                        Ok(_) => {}
                        Err(_) => { return 18 }
                    }

                    readerJoined = true
                    match <-readerDone {
                        Some(code) => {
                            if code != 0 { return 19 }
                        }
                        None => { return 20 }
                    }

                    match udp.ReadFrom(64) {
                        Ok(_) => { return 21 }
                        Err(e) => {
                            if len(e) == 0 { return 22 }
                        }
                    }
                    match udp.WriteTo("after-close", udpAddr) {
                        Ok(_) => { return 23 }
                        Err(e) => {
                            if len(e) == 0 { return 24 }
                        }
                    }
                    return 0
                }
                Err(_) => { return 15 }
            }
        }
    "#};

    let before = sched_stats();
    assert_eq!(run_i64(src, "Run"), 0);
    let after = wait_for_sched_completed(before.total_completed + 1, Duration::from_millis(500));
    assert!(
        after.total_completed > before.total_completed,
        "expected >= 1 completed goroutine (udp reader), before={}, after={}",
        before.total_completed,
        after.total_completed
    );
}

// ============================================================================
// F26: `std/net/http` (5 tests)
// ============================================================================

#[test]
fn tier2_f26_http_404_not_found_on_unmatched_routes() {
    let src = indoc! {r#"
        package main

        import (
            "std/net"
            "std/net/http"
        )

        fn Run() int {
            match net.Listen("tcp", "127.0.0.1:0") {
                Ok(ln) => {
                    base := "http://" + ln.LocalAddr()
                    mux := http.NewServeMux()
                    mux.HandleFunc("/known", fn(w http.ResponseWriter, r http.Request) {
                        if len(r.Method) == 0 {
                            w.WriteHeader(http.StatusNotFound)
                            return
                        }
                        w.WriteHeader(http.StatusOK)
                        w.Write("exists")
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
                        match http.Get(base + "/known") {
                            Ok(r1) => {
                                if r1.StatusCode != http.StatusOK || r1.Body != "exists" {
                                    clientDone <- 1
                                    return
                                }
                            }
                            Err(_) => {
                                clientDone <- 2
                                return
                            }
                        }
                        match http.Get(base + "/does-not-exist") {
                            Ok(r2) => {
                                if r2.StatusCode != http.StatusNotFound {
                                    clientDone <- 3
                                    return
                                }
                            }
                            Err(_) => {
                                clientDone <- 4
                                return
                            }
                        }
                        match http.Get(base + "/known/nested-missing") {
                            Ok(r3) => {
                                if r3.StatusCode != http.StatusNotFound {
                                    clientDone <- 5
                                    return
                                }
                            }
                            Err(_) => {
                                clientDone <- 6
                                return
                            }
                        }
                        match http.Post(base + "/no-such-endpoint", "text/plain", "body") {
                            Ok(r4) => {
                                if r4.StatusCode != http.StatusNotFound {
                                    clientDone <- 7
                                    return
                                }
                            }
                            Err(_) => {
                                clientDone <- 8
                                return
                            }
                        }
                        clientDone <- 0
                    }()

                    match <-clientDone {
                        Some(code) => {
                            if code != 0 { return code }
                        }
                        None => { return 90 }
                    }

                    lnClosed = true
                    ln.Close()
                    serverJoined = true
                    match <-serverDone {
                        Some(_) => {}
                        None => { return 91 }
                    }
                    return 0
                }
                Err(_) => { return 92 }
            }
        }
    "#};

    let before = sched_stats();
    assert_eq!(run_i64(src, "Run"), 0);
    let after = wait_for_sched_completed(before.total_completed + 2, Duration::from_millis(500));
    assert!(
        after.total_completed >= before.total_completed + 2,
        "expected >= 2 completed goroutines (http server + client), before={}, after={}",
        before.total_completed,
        after.total_completed
    );
}

#[test]
fn tier2_f26_http_empty_body_204_and_201_status_codes() {
    let src = indoc! {r#"
        package main

        import (
            "std/net"
            "std/net/http"
        )

        fn Run() int {
            match net.Listen("tcp", "127.0.0.1:0") {
                Ok(ln) => {
                    base := "http://" + ln.LocalAddr()
                    mux := http.NewServeMux()
                    mux.HandleFunc("/no-content", fn(w http.ResponseWriter, r http.Request) {
                        if len(r.Method) == 0 { return }
                        wh := w.Header()
                        wh.Set("X-State", "deleted")
                        w.WriteHeader(204)
                    })
                    mux.HandleFunc("/empty-ok", fn(w http.ResponseWriter, r http.Request) {
                        if len(r.Method) == 0 { return }
                        w.WriteHeader(http.StatusOK)
                        w.Write("")
                    })
                    mux.HandleFunc("/created-empty", fn(w http.ResponseWriter, r http.Request) {
                        if len(r.Method) == 0 { return }
                        wh := w.Header()
                        wh.Set("Location", "/items/9")
                        w.WriteHeader(http.StatusCreated)
                    })
                    mux.HandleFunc("/created-echo", fn(w http.ResponseWriter, r http.Request) {
                        w.WriteHeader(http.StatusCreated)
                        w.Write("created:" + r.Body)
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
                        match http.Get(base + "/no-content") {
                            Ok(r1) => {
                                if r1.StatusCode != 204 {
                                    clientDone <- 1
                                    return
                                }
                                if r1.Body != "" {
                                    clientDone <- 2
                                    return
                                }
                                if r1.Header.Get("X-State") != "deleted" {
                                    clientDone <- 3
                                    return
                                }
                            }
                            Err(_) => {
                                clientDone <- 4
                                return
                            }
                        }

                        match http.Get(base + "/empty-ok") {
                            Ok(r2) => {
                                if r2.StatusCode != http.StatusOK {
                                    clientDone <- 5
                                    return
                                }
                                if r2.Body != "" {
                                    clientDone <- 6
                                    return
                                }
                            }
                            Err(_) => {
                                clientDone <- 7
                                return
                            }
                        }

                        match http.Get(base + "/created-empty") {
                            Ok(r3) => {
                                if r3.StatusCode != http.StatusCreated {
                                    clientDone <- 8
                                    return
                                }
                                if r3.Body != "" {
                                    clientDone <- 9
                                    return
                                }
                                if r3.Header.Get("Location") != "/items/9" {
                                    clientDone <- 10
                                    return
                                }
                            }
                            Err(_) => {
                                clientDone <- 11
                                return
                            }
                        }

                        match http.Post(base + "/created-echo", "text/plain", "") {
                            Ok(r4) => {
                                if r4.StatusCode != http.StatusCreated {
                                    clientDone <- 12
                                    return
                                }
                                if r4.Body != "created:" {
                                    clientDone <- 13
                                    return
                                }
                            }
                            Err(_) => {
                                clientDone <- 14
                                return
                            }
                        }
                        clientDone <- 0
                    }()

                    match <-clientDone {
                        Some(code) => {
                            if code != 0 { return code }
                        }
                        None => { return 90 }
                    }

                    lnClosed = true
                    ln.Close()
                    serverJoined = true
                    match <-serverDone {
                        Some(_) => {}
                        None => { return 91 }
                    }
                    return 0
                }
                Err(_) => { return 92 }
            }
        }
    "#};

    let before = sched_stats();
    assert_eq!(run_i64(src, "Run"), 0);
    let after = wait_for_sched_completed(before.total_completed + 2, Duration::from_millis(500));
    assert!(
        after.total_completed >= before.total_completed + 2,
        "expected >= 2 completed goroutines (http 204/201 server + client), before={}, after={}",
        before.total_completed,
        after.total_completed
    );
}

#[test]
fn tier2_f26_http_large_body_streaming_roundtrip_32kib() {
    let src = indoc! {r#"
        package main

        import (
            "std/net"
            "std/net/http"
        )

        fn Run() int {
            chunk := "0123456789abcdef"
            for i := 0; i < 11; i += 1 {
                chunk = chunk + chunk
            }
            payload := "BEGIN:" + chunk + ":END"
            if len(payload) != 32778 { return 1 }

            match net.Listen("tcp", "127.0.0.1:0") {
                Ok(ln) => {
                    base := "http://" + ln.LocalAddr()
                    mux := http.NewServeMux()
                    mux.HandleFunc("/bulk", fn(w http.ResponseWriter, r http.Request) {
                        if len(r.Body) != 32778 || r.Body != payload {
                            w.WriteHeader(http.StatusNotFound)
                            return
                        }
                        w.WriteHeader(http.StatusOK)
                        w.Write(r.Body[0:16389])
                        w.Write(r.Body[16389:32778])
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
                        match http.Post(base + "/bulk", "application/octet-stream", payload) {
                            Ok(resp) => {
                                if resp.StatusCode != http.StatusOK {
                                    clientDone <- 2
                                    return
                                }
                                if len(resp.Body) != 32778 {
                                    clientDone <- 3
                                    return
                                }
                                if resp.Body != payload {
                                    clientDone <- 4
                                    return
                                }
                                clientDone <- 0
                            }
                            Err(_) => { clientDone <- 5 }
                        }
                    }()

                    match <-clientDone {
                        Some(code) => {
                            if code != 0 { return code }
                        }
                        None => { return 90 }
                    }

                    lnClosed = true
                    ln.Close()
                    serverJoined = true
                    match <-serverDone {
                        Some(_) => {}
                        None => { return 91 }
                    }
                    return 0
                }
                Err(_) => { return 92 }
            }
        }
    "#};

    let before = sched_stats();
    assert_eq!(run_i64(src, "Run"), 0);
    let after = wait_for_sched_completed(before.total_completed + 2, Duration::from_millis(500));
    assert!(
        after.total_completed >= before.total_completed + 2,
        "expected >= 2 completed goroutines (http 32KiB server + client), before={}, after={}",
        before.total_completed,
        after.total_completed
    );
}

#[test]
fn tier2_f26_http_multiple_headers_case_insensitive_and_overwrite() {
    let src = indoc! {r#"
        package main

        import (
            "std/net"
            "std/net/http"
        )

        fn Run() int {
            match net.Listen("tcp", "127.0.0.1:0") {
                Ok(ln) => {
                    base := "http://" + ln.LocalAddr()
                    mux := http.NewServeMux()
                    mux.HandleFunc("/headers", fn(w http.ResponseWriter, r http.Request) {
                        if r.Header.Get("x-trace-id") != "final-trace" ||
                            r.Header.Get("X-TRACE-ID") != "final-trace" ||
                            r.Header.Get("X-Alpha") != "one" ||
                            r.Header.Get("x-beta") != "two" ||
                            r.Header.Get("X-GAMMA") != "three" ||
                            r.Header.Get("X-Absent") != "" {
                            w.WriteHeader(http.StatusNotFound)
                            return
                        }
                        wh := w.Header()
                        wh.Set("X-Resp-One", "stale")
                        wh.Set("x-resp-one", "fresh")
                        wh.Set("X-Resp-Two", "beta-ok")
                        wh.Set("X-Resp-Three", "gamma-ok")
                        w.WriteHeader(http.StatusOK)
                        w.Write("headers-ok")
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
                        match http.NewRequest("GET", base + "/headers", "") {
                            Ok(req) => {
                                req.Header.Set("X-Trace-Id", "old-val")
                                req.Header.Set("x-trace-id", "final-trace")
                                if req.Header.Get("X-TRACE-ID") != "final-trace" {
                                    clientDone <- 1
                                    return
                                }
                                if req.Header.Get("X-Missing") != "" {
                                    clientDone <- 2
                                    return
                                }
                                req.Header.Set("X-Alpha", "one")
                                req.Header.Set("X-Beta", "two")
                                req.Header.Set("X-Gamma", "three")

                                client := http.NewClient()
                                match client.Do(req) {
                                    Ok(resp) => {
                                        if resp.StatusCode != http.StatusOK {
                                            clientDone <- 3
                                            return
                                        }
                                        if resp.Body != "headers-ok" {
                                            clientDone <- 4
                                            return
                                        }
                                        if resp.Header.Get("X-Resp-One") != "fresh" ||
                                            resp.Header.Get("x-resp-one") != "fresh" ||
                                            resp.Header.Get("X-RESP-ONE") != "fresh" {
                                            clientDone <- 5
                                            return
                                        }
                                        if resp.Header.Get("x-resp-two") != "beta-ok" ||
                                            resp.Header.Get("X-RESP-THREE") != "gamma-ok" ||
                                            resp.Header.Get("X-No-Such") != "" {
                                            clientDone <- 6
                                            return
                                        }
                                        clientDone <- 0
                                    }
                                    Err(_) => { clientDone <- 7 }
                                }
                            }
                            Err(_) => { clientDone <- 8 }
                        }
                    }()

                    match <-clientDone {
                        Some(code) => {
                            if code != 0 { return code }
                        }
                        None => { return 90 }
                    }

                    lnClosed = true
                    ln.Close()
                    serverJoined = true
                    match <-serverDone {
                        Some(_) => {}
                        None => { return 91 }
                    }
                    return 0
                }
                Err(_) => { return 92 }
            }
        }
    "#};

    let before = sched_stats();
    assert_eq!(run_i64(src, "Run"), 0);
    let after = wait_for_sched_completed(before.total_completed + 2, Duration::from_millis(500));
    assert!(
        after.total_completed >= before.total_completed + 2,
        "expected >= 2 completed goroutines (http headers server + client), before={}, after={}",
        before.total_completed,
        after.total_completed
    );
}

#[test]
fn tier2_f26_http_get_and_post_connection_refused_on_closed_port() {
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
                    match ln.Close() {
                        Ok(_) => {}
                        Err(_) => { return 1 }
                    }

                    match http.Get("http://" + addr + "/ping") {
                        Ok(_) => { return 2 }
                        Err(e1) => {
                            if len(e1) == 0 { return 3 }
                        }
                    }
                    match http.Post("http://" + addr + "/submit", "text/plain", "data") {
                        Ok(_) => { return 4 }
                        Err(e2) => {
                            if len(e2) == 0 { return 5 }
                        }
                    }
                    match http.Get("://bad-url") {
                        Ok(_) => { return 6 }
                        Err(e3) => {
                            if len(e3) == 0 { return 7 }
                        }
                    }
                    return 0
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
fn tier2_f27_malformed_json_syntax_errors() {
    let src = indoc! {r#"
        package main

        import "std/encoding/json"

        fn Run() int {
            cases := []string{
                "",
                "   \t\n  ",
                "{bad",
                "{\"a\":}",
                "{\"a\":1,}",
                "{\"a\":1 2}",
                "[1, 2,",
                "[1, 2,]",
                "tru",
                "fals",
                "nul",
                "\"unterminated",
                "\"bad\\q\"",
                "-",
                "]",
                "}",
            }
            for i, bad := range cases {
                match json.Parse(bad) {
                    Ok(_) => { return 10 + i }
                    Err(msg) => {
                        if len(msg) == 0 { return 50 + i }
                    }
                }
            }

            match json.Unmarshal[int]("{bad") {
                Ok(_) => { return 90 }
                Err(msg) => {
                    if len(msg) == 0 { return 91 }
                }
            }
            match json.Unmarshal[string]("\"unterminated") {
                Ok(_) => { return 92 }
                Err(msg) => {
                    if len(msg) == 0 { return 93 }
                }
            }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier2_f27_trailing_garbage_after_valid_json_rejected() {
    let src = indoc! {r#"
        package main

        import "std/encoding/json"

        fn Run() int {
            cases := []string{
                "123 extra",
                "{} []",
                "true false",
                "null 0",
                "\"a\" \"b\"",
                "[1, 2] 3",
                "{\"k\":1},",
            }
            for i, bad := range cases {
                match json.Parse(bad) {
                    Ok(_) => { return 10 + i }
                    Err(msg) => {
                        if len(msg) == 0 { return 30 + i }
                    }
                }
            }

            match json.Unmarshal[int]("123 extra") {
                Ok(_) => { return 50 }
                Err(msg) => {
                    if len(msg) == 0 { return 51 }
                }
            }
            match json.Unmarshal[[]int]("[1,2] tail") {
                Ok(_) => { return 52 }
                Err(msg) => {
                    if len(msg) == 0 { return 53 }
                }
            }

            match json.Parse(" \t\n 42 \r\n ") {
                Ok(v) => {
                    match v {
                        json.Value.Number(n) => {
                            if n != 42.0 { return 60 }
                        }
                        _ => { return 61 }
                    }
                }
                Err(_) => { return 62 }
            }
            match json.Parse("  {\"k\":true}  ") {
                Ok(v) => {
                    match v {
                        json.Value.Object(_) => {}
                        _ => { return 63 }
                    }
                }
                Err(_) => { return 64 }
            }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier2_f27_unmarshal_type_mismatches_rejected() {
    let src = indoc! {r#"
        package main

        import "std/encoding/json"

        #[derive(Serialize, Deserialize)]
        type Item struct {
            Id int
            Name string
            Active bool
            Tags []string
        }

        fn Run() int {
            badInts := []string{"\"not-int\"", "true", "null", "[1]"}
            for i, s := range badInts {
                match json.Unmarshal[int](s) {
                    Ok(_) => { return 10 + i }
                    Err(e) => {
                        if len(e) == 0 { return 20 + i }
                    }
                }
            }

            badStrs := []string{"true", "42", "null"}
            for i, s := range badStrs {
                match json.Unmarshal[string](s) {
                    Ok(_) => { return 30 + i }
                    Err(e) => {
                        if len(e) == 0 { return 40 + i }
                    }
                }
            }

            badBools := []string{"\"true\"", "1", "null"}
            for i, s := range badBools {
                match json.Unmarshal[bool](s) {
                    Ok(_) => { return 50 + i }
                    Err(e) => {
                        if len(e) == 0 { return 60 + i }
                    }
                }
            }

            badSlices := []string{"{}", "[1, \"two\"]"}
            for i, s := range badSlices {
                match json.Unmarshal[[]int](s) {
                    Ok(_) => { return 70 + i }
                    Err(e) => {
                        if len(e) == 0 { return 75 + i }
                    }
                }
            }

            badItems := []string{
                "{\"Id\":\"not-int\",\"Name\":\"a\",\"Active\":true,\"Tags\":[]}",
                "{\"Id\":1,\"Name\":true,\"Active\":true,\"Tags\":[]}",
                "{\"Id\":1,\"Name\":\"a\",\"Active\":\"yes\",\"Tags\":[]}",
                "{\"Id\":1,\"Name\":\"a\",\"Active\":true,\"Tags\":\"not-arr\"}",
                "{\"Id\":1,\"Name\":\"a\",\"Active\":true,\"Tags\":[1,2]}",
                "[1,2,3]",
                "null",
            }
            for i, s := range badItems {
                match json.Unmarshal[Item](s) {
                    Ok(_) => { return 80 + i }
                    Err(e) => {
                        if len(e) == 0 { return 90 + i }
                    }
                }
            }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier2_f27_missing_field_error_empty_containers_and_unicode_escapes() {
    let src = indoc! {r#"
        package main

        import (
            "std/encoding/json"
            "std/strings"
        )

        #[derive(Serialize, Deserialize)]
        type Config struct {
            Host string
            Port int
            Label Option[string]
        }

        fn Run() int {
            match json.Unmarshal[Config]("{\"Host\":\"localhost\"}") {
                Ok(_) => { return 1 }
                Err(e) => {
                    if len(e) == 0 { return 2 }
                }
            }
            match json.Unmarshal[Config]("{\"Port\":8080}") {
                Ok(_) => { return 3 }
                Err(e) => {
                    if len(e) == 0 { return 4 }
                }
            }
            match json.Unmarshal[Config]("{}") {
                Ok(_) => { return 5 }
                Err(e) => {
                    if len(e) == 0 { return 6 }
                }
            }
            match json.Unmarshal[Config]("{\"Host\":\"localhost\",\"Port\":8080,\"Label\":null}") {
                Ok(cfg) => {
                    if cfg.Host != "localhost" || cfg.Port != 8080 { return 7 }
                    match cfg.Label {
                        None => {}
                        Some(_) => { return 8 }
                    }
                }
                Err(_) => { return 9 }
            }

            match json.Parse("null") {
                Ok(v) => {
                    match v {
                        json.Value.Null => {}
                        _ => { return 10 }
                    }
                    if json.Stringify(v) != "null" { return 11 }
                }
                Err(_) => { return 12 }
            }

            match json.Parse("{}") {
                Ok(v) => {
                    match v {
                        json.Value.Object(m) => {
                            if len(m) != 0 { return 13 }
                        }
                        _ => { return 14 }
                    }
                    rawObj := json.Stringify(v)
                    match json.Parse(rawObj) {
                        Ok(back) => {
                            match back {
                                json.Value.Object(m2) => {
                                    if len(m2) != 0 { return 15 }
                                }
                                _ => { return 16 }
                            }
                        }
                        Err(_) => { return 17 }
                    }
                }
                Err(_) => { return 18 }
            }

            match json.Parse("[]") {
                Ok(v) => {
                    match v {
                        json.Value.Array(xs) => {
                            if len(xs) != 0 { return 19 }
                        }
                        _ => { return 20 }
                    }
                    rawArr := json.Stringify(v)
                    match json.Parse(rawArr) {
                        Ok(back) => {
                            match back {
                                json.Value.Array(xs2) => {
                                    if len(xs2) != 0 { return 21 }
                                }
                                _ => { return 22 }
                            }
                        }
                        Err(_) => { return 23 }
                    }
                }
                Err(_) => { return 24 }
            }

            match json.Marshal([]int{}) {
                Ok(raw) => {
                    match json.Unmarshal[[]int](raw) {
                        Ok(xs) => {
                            if len(xs) != 0 { return 25 }
                        }
                        Err(_) => { return 26 }
                    }
                }
                Err(_) => { return 27 }
            }

            emptyMap := make(map[string]int)
            match json.Marshal(emptyMap) {
                Ok(raw) => {
                    match json.Unmarshal[map[string]int](raw) {
                        Ok(m) => {
                            if len(m) != 0 { return 28 }
                        }
                        Err(_) => { return 29 }
                    }
                }
                Err(_) => { return 30 }
            }

            match json.Marshal("") {
                Ok(raw) => {
                    match json.Unmarshal[string](raw) {
                        Ok(s) => {
                            if s != "" { return 31 }
                        }
                        Err(_) => { return 32 }
                    }
                }
                Err(_) => { return 33 }
            }

            match json.Unmarshal[string]("\"\\u0041\\u00e9\\u2603\\n\\r\\t\\\"\\\\\\/\"") {
                Ok(s) => {
                    if s != "Aé☃\n\r\t\"\\/" { return 34 }
                }
                Err(_) => { return 35 }
            }

            match json.Unmarshal[string]("\"\\b\\f\"") {
                Ok(s) => {
                    if len(s) != 2 || s[0] != 0x08 || s[1] != 0x0C { return 36 }
                }
                Err(_) => { return 37 }
            }

            orig := "line1\nline2\t\"quoted\"\\slash\rcafé-日本語-🚀"
            match json.Marshal(orig) {
                Ok(raw) => {
                    if strings.Contains(raw, "\n") || strings.Contains(raw, "\t") { return 38 }
                    match json.Unmarshal[string](raw) {
                        Ok(back) => {
                            if back != orig { return 39 }
                        }
                        Err(_) => { return 40 }
                    }
                }
                Err(_) => { return 41 }
            }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier2_f27_deep_nested_json_and_missing_renamed_key_error() {
    let src = indoc! {r#"
        package main

        import "std/encoding/json"

        #[derive(Serialize, Deserialize)]
        type Account struct {
            #[json(rename = "account_id")]
            Id int
            #[json(rename = "full_name")]
            Name string
        }

        fn CheckNestedObj(raw string, depth int, want f64) int {
            match json.Parse(raw) {
                Ok(parsed) => {
                    cur := parsed
                    for i := 0; i < depth; i += 1 {
                        match cur {
                            json.Value.Object(m) => {
                                match m["v"] {
                                    Some(next) => { cur = next }
                                    None => { return 1 }
                                }
                            }
                            _ => { return 2 }
                        }
                    }
                    match cur {
                        json.Value.Number(n) => {
                            if n != want { return 3 }
                            return 0
                        }
                        _ => { return 4 }
                    }
                }
                Err(_) => { return 5 }
            }
        }

        fn CheckNestedArr(raw string, depth int, want f64) int {
            match json.Parse(raw) {
                Ok(parsed) => {
                    cur := parsed
                    for i := 0; i < depth; i += 1 {
                        match cur {
                            json.Value.Array(xs) => {
                                if len(xs) != 1 { return 1 }
                                cur = xs[0]
                            }
                            _ => { return 2 }
                        }
                    }
                    match cur {
                        json.Value.Number(n) => {
                            if n != want { return 3 }
                            return 0
                        }
                        _ => { return 4 }
                    }
                }
                Err(_) => { return 5 }
            }
        }

        fn Run() int {
            depth := 20
            nestedObj := "99"
            for i := 0; i < depth; i += 1 {
                nestedObj = "{\"v\":" + nestedObj + "}"
            }
            if CheckNestedObj(nestedObj, depth, 99.0) != 0 { return 1 }
            match json.Parse(nestedObj) {
                Ok(v) => {
                    rt := json.Stringify(v)
                    if CheckNestedObj(rt, depth, 99.0) != 0 { return 2 }
                }
                Err(_) => { return 3 }
            }

            nestedArr := "42"
            for i := 0; i < depth; i += 1 {
                nestedArr = "[" + nestedArr + "]"
            }
            if CheckNestedArr(nestedArr, depth, 42.0) != 0 { return 4 }
            match json.Parse(nestedArr) {
                Ok(v) => {
                    rt := json.Stringify(v)
                    if CheckNestedArr(rt, depth, 42.0) != 0 { return 5 }
                }
                Err(_) => { return 6 }
            }

            match json.Unmarshal[Account]("{\"Id\":10,\"Name\":\"ada\"}") {
                Ok(_) => { return 7 }
                Err(e) => {
                    if len(e) == 0 { return 8 }
                }
            }
            match json.Unmarshal[Account]("{\"account_id\":10,\"Name\":\"ada\"}") {
                Ok(_) => { return 9 }
                Err(e) => {
                    if len(e) == 0 { return 10 }
                }
            }
            match json.Unmarshal[Account]("{\"account_id\":10,\"full_name\":\"ada\"}") {
                Ok(acc) => {
                    if acc.Id != 10 || acc.Name != "ada" { return 11 }
                }
                Err(_) => { return 12 }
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
fn tier2_f33_parent_cancel_cascades_to_child_grandchild_and_siblings() {
    let src = indoc! {r#"
        package main

        import (
            "std/context"
            "std/time"
        )

        fn IsClosedNow(ctx context.Context) bool {
            ch := ctx.Done()
            closed := false
            select {
                <-ch => { closed = true }
                default => {}
            }
            return closed
        }

        fn WaitClosed(ctx context.Context) bool {
            ch := ctx.Done()
            guard := time.After(2000)
            closed := false
            select {
                <-ch => { closed = true }
                <-guard => { closed = false }
            }
            return closed
        }

        fn HasCanceledErr(ctx context.Context) bool {
            match ctx.Err() {
                Some(e) => { return e == context.Canceled }
                None => { return false }
            }
        }

        fn Run() int {
            root, cancelRoot := context.WithCancel(context.Background())
            defer cancelRoot()
            childA, cancelA := context.WithCancel(root)
            defer cancelA()
            wrapped := context.WithValue(childA, "layer", "mid")
            grandchild, cancelGrand := context.WithCancel(wrapped)
            defer cancelGrand()
            childB, cancelB := context.WithTimeout(root, 60000)
            defer cancelB()

            all := []context.Context{root, childA, wrapped, grandchild, childB}
            for i, c := range all {
                match c.Err() {
                    None => {}
                    Some(_) => { return 10 + i }
                }
                if IsClosedNow(c) { return 20 + i }
            }

            cancelRoot()

            if !WaitClosed(grandchild) { return 30 }
            if !WaitClosed(childB) { return 31 }

            for i, c := range all {
                if !IsClosedNow(c) { return 40 + i }
                if !HasCanceledErr(c) { return 50 + i }
            }

            cancelRoot()
            if !HasCanceledErr(root) || !HasCanceledErr(grandchild) { return 60 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier2_f33_child_cancel_does_not_cancel_parent_or_sibling() {
    let src = indoc! {r#"
        package main

        import (
            "std/context"
            "std/time"
        )

        fn IsClosedNow(ctx context.Context) bool {
            ch := ctx.Done()
            closed := false
            select {
                <-ch => { closed = true }
                default => {}
            }
            return closed
        }

        fn WaitClosed(ctx context.Context) bool {
            ch := ctx.Done()
            guard := time.After(2000)
            closed := false
            select {
                <-ch => { closed = true }
                <-guard => { closed = false }
            }
            return closed
        }

        fn Run() int {
            parent, cancelParent := context.WithCancel(context.Background())
            defer cancelParent()
            child1, cancelChild1 := context.WithCancel(parent)
            defer cancelChild1()
            child2, cancelChild2 := context.WithCancel(parent)
            defer cancelChild2()
            grand1, cancelGrand1 := context.WithCancel(child1)
            defer cancelGrand1()

            cancelChild1()

            if !WaitClosed(child1) { return 1 }
            if !WaitClosed(grand1) { return 2 }

            match child1.Err() {
                Some(e) => {
                    if e != context.Canceled { return 3 }
                }
                None => { return 4 }
            }
            match grand1.Err() {
                Some(e) => {
                    if e != context.Canceled { return 5 }
                }
                None => { return 6 }
            }

            match parent.Err() {
                None => {}
                Some(_) => { return 7 }
            }
            if IsClosedNow(parent) { return 8 }

            match child2.Err() {
                None => {}
                Some(_) => { return 9 }
            }
            if IsClosedNow(child2) { return 10 }

            time.Sleep(15)
            match parent.Err() {
                None => {}
                Some(_) => { return 11 }
            }
            if IsClosedNow(parent) { return 12 }
            match child2.Err() {
                None => {}
                Some(_) => { return 13 }
            }
            if IsClosedNow(child2) { return 14 }

            cancelParent()
            if !WaitClosed(parent) { return 15 }
            if !WaitClosed(child2) { return 16 }
            match parent.Err() {
                Some(e) => {
                    if e != context.Canceled { return 17 }
                }
                None => { return 18 }
            }
            match child2.Err() {
                Some(e) => {
                    if e != context.Canceled { return 19 }
                }
                None => { return 20 }
            }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier2_f33_already_canceled_parent_produces_immediately_done_children() {
    let src = indoc! {r#"
        package main

        import (
            "std/context"
            "std/time"
        )

        fn IsClosedNow(ctx context.Context) bool {
            ch := ctx.Done()
            closed := false
            select {
                <-ch => { closed = true }
                default => {}
            }
            return closed
        }

        fn Run() int {
            parent, cancelParent := context.WithCancel(context.Background())
            cancelParent()

            cCancel, stop1 := context.WithCancel(parent)
            defer stop1()
            cTimeout, stop2 := context.WithTimeout(parent, 60000)
            defer stop2()
            cDeadline, stop3 := context.WithDeadline(parent, time.Now() + 60000)
            defer stop3()

            children := []context.Context{cCancel, cTimeout, cDeadline}
            for i, c := range children {
                if !IsClosedNow(c) { return 10 + i }
                match c.Err() {
                    Some(e) => {
                        if e != context.Canceled { return 20 + i }
                    }
                    None => { return 30 + i }
                }
            }

            expiredParent, stopExp := context.WithDeadline(context.Background(), time.Now() - 1000)
            defer stopExp()
            cFromExp, stopChild := context.WithCancel(expiredParent)
            defer stopChild()

            if !IsClosedNow(cFromExp) { return 40 }
            match cFromExp.Err() {
                Some(e) => {
                    if e != context.DeadlineExceeded { return 41 }
                }
                None => { return 42 }
            }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier2_f33_past_deadline_and_zero_timeout_immediately_expire() {
    let src = indoc! {r#"
        package main

        import (
            "std/context"
            "std/time"
        )

        fn IsClosedNow(ctx context.Context) bool {
            ch := ctx.Done()
            closed := false
            select {
                <-ch => { closed = true }
                default => {}
            }
            return closed
        }

        fn Run() int {
            pastMs := time.Now() - 5000
            ctxPast, cancelPast := context.WithDeadline(context.Background(), pastMs)
            defer cancelPast()

            match ctxPast.Deadline() {
                Some(dl) => {
                    if dl != pastMs { return 1 }
                }
                None => { return 2 }
            }
            if !IsClosedNow(ctxPast) { return 3 }
            match ctxPast.Err() {
                Some(e) => {
                    if e != context.DeadlineExceeded { return 4 }
                }
                None => { return 5 }
            }

            cancelPast()
            match ctxPast.Err() {
                Some(e) => {
                    if e != context.DeadlineExceeded { return 6 }
                }
                None => { return 7 }
            }

            ctxNeg, cancelNeg := context.WithTimeout(context.Background(), -50)
            defer cancelNeg()
            if !IsClosedNow(ctxNeg) { return 8 }
            match ctxNeg.Err() {
                Some(e) => {
                    if e != context.DeadlineExceeded { return 9 }
                }
                None => { return 10 }
            }

            ctxZero, cancelZero := context.WithTimeout(context.Background(), 0)
            defer cancelZero()
            zDone := ctxZero.Done()
            zGuard := time.After(1000)
            zClosed := false
            select {
                <-zDone => { zClosed = true }
                <-zGuard => { zClosed = false }
            }
            if !zClosed { return 11 }
            match ctxZero.Err() {
                Some(e) => {
                    if e != context.DeadlineExceeded { return 12 }
                }
                None => { return 13 }
            }

            p, cp := context.WithDeadline(context.Background(), time.Now() + 60000)
            defer cp()
            c, cc := context.WithDeadline(p, time.Now() - 100)
            defer cc()

            if !IsClosedNow(c) { return 14 }
            match c.Err() {
                Some(e) => {
                    if e != context.DeadlineExceeded { return 15 }
                }
                None => { return 16 }
            }
            match p.Err() {
                None => {}
                Some(_) => { return 17 }
            }
            if IsClosedNow(p) { return 18 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier2_f33_with_value_missing_key_empty_values_and_non_mutating_shadow() {
    let src = indoc! {r#"
        package main

        import "std/context"

        fn Run() int {
            cEmptyVal := context.WithValue(context.Background(), "empty_val", "")
            match cEmptyVal.Value("empty_val") {
                Some(v) => {
                    if v != "" { return 1 }
                }
                None => { return 2 }
            }

            cEmptyKey := context.WithValue(cEmptyVal, "", "empty_key_val")
            match cEmptyKey.Value("") {
                Some(v) => {
                    if v != "empty_key_val" { return 3 }
                }
                None => { return 4 }
            }
            match cEmptyKey.Value("empty_val") {
                Some(v) => {
                    if v != "" { return 5 }
                }
                None => { return 6 }
            }

            base := context.WithValue(cEmptyKey, "role", "guest")
            sibA := context.WithValue(base, "role", "reader")
            sibB := context.WithValue(base, "role", "writer")

            match base.Value("role") {
                Some(v) => {
                    if v != "guest" { return 7 }
                }
                None => { return 8 }
            }
            match sibA.Value("role") {
                Some(v) => {
                    if v != "reader" { return 9 }
                }
                None => { return 10 }
            }
            match sibB.Value("role") {
                Some(v) => {
                    if v != "writer" { return 11 }
                }
                None => { return 12 }
            }

            ctxs := []context.Context{cEmptyVal, cEmptyKey, base, sibA, sibB}
            for i, c := range ctxs {
                match c.Value("missing") {
                    None => {}
                    Some(_) => { return 20 + i }
                }
                match c.Value("ROLE") {
                    None => {}
                    Some(_) => { return 30 + i }
                }
            }

            cancellable, cancel := context.WithCancel(sibA)
            cancel()
            match cancellable.Value("role") {
                Some(v) => {
                    if v != "reader" { return 40 }
                }
                None => { return 41 }
            }
            match cancellable.Value("empty_val") {
                Some(v) => {
                    if v != "" { return 42 }
                }
                None => { return 43 }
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
fn tier2_f34_cas_failure_preserves_value_across_all_types() {
    let src = indoc! {r#"
        package main

        import "std/sync/atomic"

        fn Run() int {
            a := atomic.NewInt64(-777)
            if a.CompareAndSwap(777, 1) { return 1 }
            if a.CompareAndSwap(0, 2) { return 2 }
            if a.CompareAndSwap(-778, 3) { return 3 }
            if a.CompareAndSwap(9223372036854775807, 4) { return 4 }
            if a.CompareAndSwap(-9223372036854775807 - 1, 5) { return 5 }
            if int(a.Load()) != -777 { return 6 }
            if !a.CompareAndSwap(-777, 0) { return 7 }
            if int(a.Load()) != 0 { return 8 }
            if !a.CompareAndSwap(0, 0) { return 9 }
            if int(a.Load()) != 0 { return 10 }

            var expect42 u64 = 42
            var expect99 u64 = 99
            u := atomic.NewUint64(42)
            if u.CompareAndSwap(0, 1) { return 11 }
            if u.CompareAndSwap(41, 2) { return 12 }
            if u.CompareAndSwap(43, 3) { return 13 }
            if u.CompareAndSwap(0xFFFF_FFFF_FFFF_FFFF, 4) { return 14 }
            if u64(u.Load()) != expect42 { return 15 }
            if !u.CompareAndSwap(42, 42) { return 16 }
            if u64(u.Load()) != expect42 { return 17 }
            if !u.CompareAndSwap(42, 99) { return 18 }
            if u64(u.Load()) != expect99 { return 19 }

            x := atomic.NewInt32(-1024)
            if x.CompareAndSwap(1024, 1) { return 20 }
            if x.CompareAndSwap(0, 2) { return 21 }
            if x.CompareAndSwap(2147483647, 3) { return 22 }
            if x.CompareAndSwap(-2147483647 - 1, 4) { return 23 }
            if int(x.Load()) != -1024 { return 24 }
            if !x.CompareAndSwap(-1024, 2147483647) { return 25 }
            if int(x.Load()) != 2147483647 { return 26 }

            b := atomic.NewBool(false)
            if b.CompareAndSwap(true, false) { return 27 }
            if b.CompareAndSwap(true, true) { return 28 }
            if b.Load() { return 29 }
            if !b.CompareAndSwap(false, false) { return 30 }
            if b.Load() { return 31 }
            if !b.CompareAndSwap(false, true) { return 32 }
            if !b.Load() { return 33 }
            if b.CompareAndSwap(false, true) { return 34 }
            if !b.Load() { return 35 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier2_f34_int64_signed_min_max_wraparound() {
    let src = indoc! {r#"
        package main

        import "std/sync/atomic"

        const MaxI64 int = 9223372036854775807
        const MinI64 int = -9223372036854775807 - 1

        fn Run() int {
            a := atomic.NewInt64(9223372036854775807)
            if int(a.Load()) != MaxI64 { return 1 }

            if int(a.Add(1)) != MinI64 { return 2 }
            if int(a.Load()) != MinI64 { return 3 }

            if int(a.Add(-1)) != MaxI64 { return 4 }
            if int(a.Load()) != MaxI64 { return 5 }

            a.Store(-9223372036854775807 - 1)
            if int(a.Load()) != MinI64 { return 6 }

            if int(a.Add(9223372036854775807)) != -1 { return 7 }
            if int(a.Load()) != -1 { return 8 }

            if int(a.Add(1)) != 0 { return 9 }
            if int(a.Add(0)) != 0 { return 10 }

            if !a.CompareAndSwap(0, -9223372036854775807 - 1) { return 11 }
            if int(a.Load()) != MinI64 { return 12 }
            if a.CompareAndSwap(9223372036854775807, 0) { return 13 }
            if !a.CompareAndSwap(-9223372036854775807 - 1, 9223372036854775807) { return 14 }
            if int(a.Load()) != MaxI64 { return 15 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier2_f34_uint64_unsigned_wraparound_and_int32_boundaries() {
    let src = indoc! {r#"
        package main

        import "std/sync/atomic"

        const MaxI32 int = 2147483647
        const MinI32 int = -2147483647 - 1

        fn Run() int {
            var maxU u64 = 0xFFFF_FFFF_FFFF_FFFF
            var maxUMinus1 u64 = 0xFFFF_FFFF_FFFF_FFFE
            var zeroU u64 = 0

            u := atomic.NewUint64(0xFFFF_FFFF_FFFF_FFFF)
            if u64(u.Load()) != maxU { return 1 }

            if u64(u.Add(1)) != zeroU { return 2 }
            if u64(u.Load()) != zeroU { return 3 }

            if u64(u.Add(0xFFFF_FFFF_FFFF_FFFF)) != maxU { return 4 }
            if u64(u.Load()) != maxU { return 5 }

            u.Store(0xFFFF_FFFF_FFFF_FFFE)
            if u64(u.Load()) != maxUMinus1 { return 6 }
            if u64(u.Add(2)) != zeroU { return 7 }
            if u64(u.Load()) != zeroU { return 8 }

            if !u.CompareAndSwap(0, 0xFFFF_FFFF_FFFF_FFFF) { return 9 }
            if u64(u.Load()) != maxU { return 10 }

            x := atomic.NewInt32(2147483647)
            if int(x.Load()) != MaxI32 { return 11 }

            if int(x.Add(1)) != MinI32 { return 12 }
            if int(x.Load()) != MinI32 { return 13 }

            if int(x.Add(-1)) != MaxI32 { return 14 }
            if int(x.Load()) != MaxI32 { return 15 }

            x.Store(-2147483647 - 1)
            if int(x.Load()) != MinI32 { return 16 }
            if int(x.Add(2147483647)) != -1 { return 17 }
            if !x.CompareAndSwap(-1, -2147483647 - 1) { return 18 }
            if int(x.Load()) != MinI32 { return 19 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier2_f34_swap_previous_value_across_extreme_transitions() {
    let src = indoc! {r#"
        package main

        import "std/sync/atomic"

        const MaxI64 int = 9223372036854775807
        const MinI64 int = -9223372036854775807 - 1
        const MaxI32 int = 2147483647
        const MinI32 int = -2147483647 - 1

        fn Run() int {
            a := atomic.NewInt64(0)
            if int(a.Swap(-1)) != 0 { return 1 }
            if int(a.Swap(-9223372036854775807 - 1)) != -1 { return 2 }
            if int(a.Swap(9223372036854775807)) != MinI64 { return 3 }
            if int(a.Swap(9223372036854775807)) != MaxI64 { return 4 }
            if int(a.Swap(0)) != MaxI64 { return 5 }
            if int(a.Load()) != 0 { return 6 }

            var zeroU u64 = 0
            var maxU u64 = 0xFFFF_FFFF_FFFF_FFFF
            var hiBit u64 = 0x8000_0000_0000_0000

            u := atomic.NewUint64(0)
            if u64(u.Swap(0xFFFF_FFFF_FFFF_FFFF)) != zeroU { return 7 }
            if u64(u.Swap(0x8000_0000_0000_0000)) != maxU { return 8 }
            if u64(u.Swap(0x8000_0000_0000_0000)) != hiBit { return 9 }
            if u64(u.Swap(0)) != hiBit { return 10 }
            if u64(u.Load()) != zeroU { return 11 }

            x := atomic.NewInt32(0)
            if int(x.Swap(-1)) != 0 { return 12 }
            if int(x.Swap(-2147483647 - 1)) != -1 { return 13 }
            if int(x.Swap(2147483647)) != MinI32 { return 14 }
            if int(x.Swap(-2147483647 - 1)) != MaxI32 { return 15 }
            if int(x.Swap(0)) != MinI32 { return 16 }
            if int(x.Load()) != 0 { return 17 }

            b := atomic.NewBool(false)
            if b.Swap(false) { return 18 }
            if b.Swap(true) { return 19 }
            if !b.Swap(true) { return 20 }
            if !b.Swap(false) { return 21 }
            if b.Swap(true) { return 22 }
            if !b.Load() { return 23 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier2_f34_high_contention_cas_retry_loop_8_goroutines() {
    let src = indoc! {r#"
        package main

        import (
            "std/sync"
            "std/sync/atomic"
        )

        fn CasWorker(
            id int,
            i64Sum *atomic.Int64,
            u64Sum *atomic.Uint64,
            i32Sum *atomic.Int32,
            retries *atomic.Int64,
            wg *sync.WaitGroup,
        ) {
            defer wg.Done()
            isEven := id % 2 == 0
            for step := 0; step < 400; step += 1 {
                for {
                    cur := i64Sum.Load()
                    if isEven {
                        if i64Sum.CompareAndSwap(cur, cur + 2) {
                            break
                        }
                    } else {
                        if i64Sum.CompareAndSwap(cur, cur + 5) {
                            break
                        }
                    }
                    retries.Add(1)
                }

                for {
                    cur := u64Sum.Load()
                    if u64Sum.CompareAndSwap(cur, cur + 7) {
                        break
                    }
                    retries.Add(1)
                }

                for {
                    cur := i32Sum.Load()
                    if i32Sum.CompareAndSwap(cur, cur + 3) {
                        break
                    }
                    retries.Add(1)
                }
                for {
                    cur := i32Sum.Load()
                    if i32Sum.CompareAndSwap(cur, cur - 1) {
                        break
                    }
                    retries.Add(1)
                }
            }
        }

        fn Run() int {
            i64Sum := atomic.NewInt64(0)
            u64Sum := atomic.NewUint64(0)
            i32Sum := atomic.NewInt32(0)
            retries := atomic.NewInt64(0)
            wg := sync.NewWaitGroup()

            for id := 0; id < 8; id += 1 {
                wg.Add(1)
                go CasWorker(id, &i64Sum, &u64Sum, &i32Sum, &retries, &wg)
            }
            wg.Wait()

            var expectU64 u64 = 22400
            if int(i64Sum.Load()) != 11200 { return 1 }
            if u64(u64Sum.Load()) != expectU64 { return 2 }
            if int(i32Sum.Load()) != 6400 { return 3 }
            if int(retries.Load()) < 0 { return 4 }
            return 0
        }
    "#};

    let before = sched_stats();
    assert_eq!(run_i64(src, "Run"), 0);
    let after = wait_for_sched_completed(before.total_completed + 8, Duration::from_millis(500));
    assert!(
        after.total_completed >= before.total_completed + 8,
        "expected >= 8 completed goroutines (CAS workers), before={}, after={}",
        before.total_completed,
        after.total_completed
    );
}

// ============================================================================
// F35: `std/testing` (5 tests — ALL run via `run_fn_stdout_i64` for parallel stdout safety)
// ============================================================================

#[test]
fn tier2_f35_fail_now_fatal_and_fatalf_abort_via_isolated_panic() {
    let src = indoc! {r#"
        package main

        import "std/testing"

        fn Run() int {
            t1 := testing.NewT("TestFailNow")
            p1 := false
            cleanup1 := false
            after1 := false
            fn() {
                defer fn() {
                    match recover() {
                        Some(_) => { p1 = true }
                        None => {}
                    }
                }()
                defer fn() { cleanup1 = true }()
                t1.FailNow()
                after1 = true
            }()
            if !p1 || !cleanup1 || after1 || !t1.Failed() || t1.Skipped() { return 1 }

            t2 := testing.NewT("TestFatal")
            p2 := false
            after2 := false
            fn() {
                defer fn() {
                    match recover() {
                        Some(_) => { p2 = true }
                        None => {}
                    }
                }()
                t2.Fatal("boom")
                after2 = true
            }()
            if !p2 || after2 || !t2.Failed() || t2.Skipped() { return 2 }

            parent := testing.NewT("TestFatalfSub")
            cleanup3 := false
            after3 := false
            ok := parent.Run("fatal_sub", fn(st *testing.T) {
                defer fn() { cleanup3 = true }()
                st.Fatalf("bad=%s", "state")
                after3 = true
            })
            if ok || !cleanup3 || after3 || !parent.Failed() || parent.Skipped() { return 3 }

            ranAfter := false
            okAfter := parent.Run("after_fatal", fn(st *testing.T) {
                ranAfter = true
                st.Assert(true, "survives sibling fatal")
            })
            if !okAfter || !ranAfter { return 4 }
            return 0
        }
    "#};
    let (ret, _stdout) = run_fn_stdout_i64(src, "Run");
    assert_eq!(ret, 0);
}

#[test]
fn tier2_f35_skip_now_and_skip_abort_without_marking_failed() {
    let src = indoc! {r#"
        package main

        import "std/testing"

        fn Run() int {
            t1 := testing.NewT("TestSkipNow")
            p1 := false
            cleanup1 := false
            after1 := false
            fn() {
                defer fn() {
                    match recover() {
                        Some(_) => { p1 = true }
                        None => {}
                    }
                }()
                defer fn() { cleanup1 = true }()
                t1.SkipNow()
                after1 = true
            }()
            if !p1 || !cleanup1 || after1 || !t1.Skipped() || t1.Failed() { return 1 }

            parent := testing.NewT("TestSkipSub")
            afterSub := false
            subSkippedInDefer := false
            subFailedInDefer := true
            ok := parent.Run("sub_skip", fn(st *testing.T) {
                defer fn() {
                    subSkippedInDefer = st.Skipped()
                    subFailedInDefer = st.Failed()
                }()
                st.Log("before skip")
                st.Skip("unsupported")
                afterSub = true
                st.Error("must never run")
            })
            if !ok || afterSub || !subSkippedInDefer || subFailedInDefer { return 2 }
            if parent.Failed() || parent.Skipped() { return 3 }

            ranSibling := false
            ok2 := parent.Run("after_skip", fn(st *testing.T) {
                ranSibling = true
                st.AssertEq(1, 1)
            })
            if !ok2 || !ranSibling || parent.Failed() { return 4 }
            return 0
        }
    "#};
    let (ret, _stdout) = run_fn_stdout_i64(src, "Run");
    assert_eq!(ret, 0);
}

#[test]
fn tier2_f35_error_and_errorf_continue_execution_past_failure() {
    let src = indoc! {r#"
        package main

        import "std/testing"

        fn Run() int {
            t := testing.NewT("TestNonAbortError")
            sawPanic := false
            steps := 0
            failedMid := false
            fn() {
                defer fn() {
                    match recover() {
                        Some(_) => { sawPanic = true }
                        None => {}
                    }
                }()
                t.Error("first")
                steps += 1
                failedMid = t.Failed()
                steps += 1
                t.Errorf("second=%s", "ctx")
                steps += 1
                t.Fail()
                steps += 1
                t.Log("post-error log")
                steps += 1
            }()
            if sawPanic || steps != 5 || !failedMid || !t.Failed() || t.Skipped() { return 1 }

            parent := testing.NewT("TestNonAbortSub")
            subSteps := 0
            ok := parent.Run("multi_err", fn(st *testing.T) {
                st.Error("a")
                subSteps += 1
                st.Errorf("b=%s", "2")
                subSteps += 1
                st.Fail()
                subSteps += 1
            })
            if subSteps != 3 || ok || !parent.Failed() || parent.Skipped() { return 2 }
            return 0
        }
    "#};
    let (ret, _stdout) = run_fn_stdout_i64(src, "Run");
    assert_eq!(ret, 0);
}

#[test]
fn tier2_f35_assert_and_assert_eq_non_aborting_pass_and_fail_boundaries() {
    let src = indoc! {r#"
        package main

        import "std/testing"

        fn Run() int {
            tOk := testing.NewT("TestAssertPass")
            tOk.Assert(true, "")
            tOk.AssertEq(42, 42)
            tOk.AssertEq(0, 0)
            tOk.AssertEq(-1, -1)
            tOk.AssertEq("", "")
            tOk.AssertEq("mink", "mink")
            if tOk.Failed() || tOk.Skipped() { return 1 }

            tBad := testing.NewT("TestAssertNonAbort")
            sawPanic := false
            steps := 0
            failedAfterFirst := false
            fn() {
                defer fn() {
                    match recover() {
                        Some(_) => { sawPanic = true }
                        None => {}
                    }
                }()
                tBad.Assert(false, "broken")
                steps += 1
                failedAfterFirst = tBad.Failed()
                tBad.AssertEq(1, 2)
                steps += 1
                tBad.Assert(true, "pass does not clear failure")
                tBad.AssertEq(42, 42)
                steps += 1
            }()
            if sawPanic || steps != 3 || !failedAfterFirst || !tBad.Failed() || tBad.Skipped() {
                return 2
            }

            tStr := testing.NewT("TestAssertEqStr")
            tStr.AssertEq("foo", "bar")
            if !tStr.Failed() || tStr.Skipped() { return 3 }
            return 0
        }
    "#};
    let (ret, _stdout) = run_fn_stdout_i64(src, "Run");
    assert_eq!(ret, 0);
}

#[test]
fn tier2_f35_nested_failing_subtest_propagates_while_siblings_run() {
    let src = indoc! {r#"
        package main

        import "std/testing"

        fn Run() int {
            root := testing.NewT("TestTree")

            passBeforeRan := false
            sib1Ok := root.Run("pass_before", fn(st *testing.T) {
                passBeforeRan = true
                st.AssertEq(10, 10)
            })
            if !sib1Ok || !passBeforeRan || root.Failed() { return 1 }

            innerPassRan := false
            innerFatalRan := false
            innerFatalAfter := false
            innerAfterRan := false
            innerOk1 := false
            innerOk2 := true
            innerOk3 := false
            branchSawFailedAfterFatal := false

            branchOk := root.Run("branch", fn(st *testing.T) {
                innerOk1 = st.Run("inner_pass", fn(nt *testing.T) {
                    if nt.Name() != "TestTree/branch/inner_pass" {
                        nt.Error("unexpected nested name")
                    }
                    innerPassRan = true
                })
                innerOk2 = st.Run("inner_fatal", fn(nt *testing.T) {
                    innerFatalRan = true
                    nt.Fatal("deep fail")
                    innerFatalAfter = true
                })
                branchSawFailedAfterFatal = st.Failed()
                innerOk3 = st.Run("inner_after", fn(nt *testing.T) {
                    innerAfterRan = true
                    nt.Assert(true, "ok")
                })
            })
            if branchOk || !root.Failed() { return 2 }
            if !innerPassRan || !innerOk1 { return 3 }
            if !innerFatalRan || innerFatalAfter || innerOk2 || !branchSawFailedAfterFatal {
                return 4
            }
            if !innerAfterRan || !innerOk3 { return 5 }

            passAfterRan := false
            sib3Clean := false
            sib3Ok := root.Run("pass_after", fn(st *testing.T) {
                if st.Name() != "TestTree/pass_after" {
                    st.Error("unexpected sibling name")
                }
                passAfterRan = true
                st.AssertEq("ok", "ok")
                sib3Clean = !st.Failed()
            })
            if !sib3Ok || !passAfterRan || !sib3Clean { return 6 }
            if !root.Failed() || root.Skipped() { return 7 }
            return 0
        }
    "#};
    let (ret, _stdout) = run_fn_stdout_i64(src, "Run");
    assert_eq!(ret, 0);
}
