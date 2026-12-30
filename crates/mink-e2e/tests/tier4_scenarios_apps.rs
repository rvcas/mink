//! Tier 4 E2E Real-World Application Scenarios Suite (12 realistic end-user
//! application workloads, each combining 5–6 distinct Mink features across
//! language, type system, macros, concurrency, networking, filesystem, and stdlib).
//!
//! Every scenario is opaque-box, requirement-driven, and executes strictly
//! in-process via `mink-e2e` (zero binary/process spawning, zero third-party
//! library tests, zero `#[ignore]`).

use std::sync::Mutex;
use std::time::Duration;

use mink_e2e::{
    TempDir, compile_jit, indoc, run_fn_with_args_stdout_i64, run_i64, run_packages_i64,
    run_packages_main, run_with_stdout, sched_stats, wait_for_sched_completed,
};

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

// ============================================================================
// App 1: JSON REST Order Microservice (F26, F27, F25, F34, F1/F2/F3/F5, F42)
// ============================================================================

#[test]
fn tier4_app_01_json_rest_order_microservice() {
    let src = indoc! {r#"
        package main

        import (
            "std/encoding/json"
            "std/fmt"
            "std/net"
            "std/net/http"
            "std/strings"
            "std/sync"
            "std/sync/atomic"
        )

        #[derive(Serialize, Deserialize)]
        type OrderRequest struct {
            #[json(rename = "sku_code")]
            Sku string
            #[json(rename = "unit_cents")]
            UnitCents int
            Qty int
            Tier string
            #[json(skip)]
            AuditNote string
        }

        #[derive(Serialize, Deserialize)]
        type OrderReceipt struct {
            #[json(rename = "order_id")]
            OrderId int
            #[json(rename = "sku_code")]
            Sku string
            #[json(rename = "total_cents")]
            TotalCents int
            Status string
        }

        fn PriceOrder(req OrderRequest) Result[int, string] {
            match req {
                OrderRequest{Qty: q, ..} if q <= 0 => { return Err("bad-qty") }
                OrderRequest{UnitCents: u, ..} if u <= 0 => { return Err("bad-price") }
                OrderRequest{Tier: "vip", UnitCents: u, Qty: q, ..} => {
                    return Ok((u * q * 85) / 100)
                }
                OrderRequest{Tier: "bulk", UnitCents: u, Qty: q, ..} if q >= 10 => {
                    return Ok((u * q * 90) / 100)
                }
                OrderRequest{Tier: "bulk" | "standard", UnitCents: u, Qty: q, ..} => {
                    return Ok(u * q)
                }
                _ => { return Err("bad-tier") }
            }
        }

        fn Run() int {
            match net.Listen("tcp", "127.0.0.1:0") {
                Ok(ln) => {
                    base := "http://" + ln.LocalAddr()
                    nextId := atomic.NewInt64(1000)
                    totalRevenue := atomic.NewInt64(0)
                    acceptedCount := atomic.NewInt64(0)

                    nextIdP := &nextId
                    revP := &totalRevenue
                    cntP := &acceptedCount

                    mux := http.NewServeMux()
                    mux.HandleFunc("/orders", fn(w http.ResponseWriter, r http.Request) {
                        if r.Method != "POST" {
                            w.WriteHeader(http.StatusNotFound)
                            return
                        }
                        match json.Unmarshal[OrderRequest](r.Body) {
                            Ok(req) => {
                                if req.AuditNote != "" {
                                    w.WriteHeader(400)
                                    w.Write("audit-leaked")
                                    return
                                }
                                match PriceOrder(req) {
                                    Ok(total) => {
                                        id := int(nextIdP.Add(1))
                                        revP.Add(i64(total))
                                        cntP.Add(1)
                                        receipt := OrderReceipt{
                                            OrderId: id,
                                            Sku: req.Sku,
                                            TotalCents: total,
                                            Status: "confirmed",
                                        }
                                        match json.Marshal(receipt) {
                                            Ok(body) => {
                                                wh := w.Header()
                                                wh.Set("Content-Type", "application/json")
                                                w.WriteHeader(http.StatusCreated)
                                                w.Write(body)
                                            }
                                            Err(_) => { w.WriteHeader(500) }
                                        }
                                    }
                                    Err(msg) => {
                                        w.WriteHeader(400)
                                        w.Write(msg)
                                    }
                                }
                            }
                            Err(_) => {
                                w.WriteHeader(400)
                                w.Write("bad-json")
                            }
                        }
                    })
                    mux.HandleFunc("/stats", fn(w http.ResponseWriter, r http.Request) {
                        if r.Method != "GET" {
                            w.WriteHeader(http.StatusNotFound)
                            return
                        }
                        body := "count=" + fmt.FormatInt(int(cntP.Load())) + ",rev=" + fmt.FormatInt(int(revP.Load()))
                        w.WriteHeader(http.StatusOK)
                        w.Write(body)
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

                    orders := []OrderRequest{
                        OrderRequest{Sku: "KEYBOARD", UnitCents: 10000, Qty: 2, Tier: "vip", AuditNote: "secret-audit"},
                        OrderRequest{Sku: "CABLE", UnitCents: 500, Qty: 10, Tier: "bulk", AuditNote: "secret-audit"},
                        OrderRequest{Sku: "MOUSE", UnitCents: 2500, Qty: 3, Tier: "standard", AuditNote: "secret-audit"},
                    }
                    wantTotals := []int{17000, 4500, 7500}

                    wg := sync.NewWaitGroup()
                    wgp := &wg
                    idCh := make(chan int, 3)
                    errCh := make(chan int, 3)

                    for i := 0; i < 3; i += 1 {
                        order := orders[i]
                        wantTot := wantTotals[i]
                        checkWire := i == 0
                        wg.Add(1)
                        go fn() {
                            defer wgp.Done()
                            raw := ""
                            match json.Marshal(order) {
                                Ok(s) => { raw = s }
                                Err(_) => {
                                    errCh <- 1
                                    return
                                }
                            }
                            if checkWire {
                                if !strings.Contains(raw, "sku_code") || !strings.Contains(raw, "unit_cents") {
                                    errCh <- 2
                                    return
                                }
                                if strings.Contains(raw, "secret-audit") || strings.Contains(raw, "AuditNote") {
                                    errCh <- 3
                                    return
                                }
                            }
                            match http.NewRequest("POST", base + "/orders", raw) {
                                Ok(req) => {
                                    req.Header.Set("Content-Type", "application/json")
                                    client := http.NewClient()
                                    match client.Do(req) {
                                        Ok(resp) => {
                                            if resp.StatusCode != http.StatusCreated {
                                                errCh <- 4
                                                return
                                            }
                                            match json.Unmarshal[OrderReceipt](resp.Body) {
                                                Ok(rec) => {
                                                    if rec.Sku != order.Sku || rec.TotalCents != wantTot || rec.Status != "confirmed" {
                                                        errCh <- 5
                                                        return
                                                    }
                                                    idCh <- rec.OrderId
                                                    errCh <- 0
                                                }
                                                Err(_) => { errCh <- 6 }
                                            }
                                        }
                                        Err(_) => { errCh <- 7 }
                                    }
                                }
                                Err(_) => { errCh <- 8 }
                            }
                        }()
                    }
                    wg.Wait()

                    for i := 0; i < 3; i += 1 {
                        match <-errCh {
                            Some(code) => {
                                if code != 0 { return code }
                            }
                            None => { return 9 }
                        }
                    }
                    idSum := 0
                    for i := 0; i < 3; i += 1 {
                        match <-idCh {
                            Some(oid) => {
                                if oid < 1001 || oid > 1003 { return 10 }
                                idSum += oid
                            }
                            None => { return 11 }
                        }
                    }
                    if idSum != 3006 { return 12 }
                    if int(nextId.Load()) != 1003 || int(acceptedCount.Load()) != 3 { return 13 }

                    badOrder := OrderRequest{Sku: "ZERO", UnitCents: 100, Qty: 0, Tier: "standard", AuditNote: "ignored"}
                    badRaw := ""
                    match json.Marshal(badOrder) {
                        Ok(s) => { badRaw = s }
                        Err(_) => { return 14 }
                    }
                    match http.Post(base + "/orders", "application/json", badRaw) {
                        Ok(resp) => {
                            if resp.StatusCode != 400 || resp.Body != "bad-qty" { return 15 }
                        }
                        Err(_) => { return 16 }
                    }

                    match http.Get(base + "/stats") {
                        Ok(resp) => {
                            if resp.StatusCode != http.StatusOK || resp.Body != "count=3,rev=29000" {
                                return 17
                            }
                        }
                        Err(_) => { return 18 }
                    }

                    lnClosed = true
                    ln.Close()
                    serverJoined = true
                    <-serverDone
                    return 0
                }
                Err(_) => { return 19 }
            }
        }
    "#};

    let before = sched_stats();
    let jit = compile_jit(src);
    let ret = jit.call_i64("Run");
    let after = wait_for_sched_completed(before.total_completed + 4, Duration::from_secs(2));
    drop(jit);
    assert_eq!(ret, 0);
    assert!(
        after.total_completed >= before.total_completed + 4,
        "expected >= 4 completed goroutines, before={}, after={}",
        before.total_completed,
        after.total_completed
    );
}

// ============================================================================
// App 2: Multi-Package Streaming Log Metrics ETL (F43, F28, F29, F30, F31, F11)
// ============================================================================

#[test]
fn tier4_app_02_multipkg_streaming_log_metrics_etl() {
    let files = [
        (
            "ingest/parser.mink",
            indoc! {r##"
                package ingest

                import (
                    "std/bufio"
                    "std/io"
                    "std/strconv"
                    "std/strings"
                )

                type LogEntry struct {
                    Seq int
                    Service string
                    Status int
                    LatencyMs f64
                }

                fn ParseStream(raw string) Result[[]LogEntry, string] {
                    sr := io.NewStringReader(raw)
                    sc := bufio.NewScanner(&sr)
                    entries := []LogEntry{}
                    seq := 0
                    for sc.Scan() {
                        line := strings.TrimSpace(sc.Text())
                        if len(line) == 0 || strings.HasPrefix(line, "#") {
                            continue
                        }
                        parts := strings.Split(line, "|")
                        if len(parts) != 3 {
                            return Err("malformed log line")
                        }
                        status := 0
                        match strconv.Atoi(strings.TrimSpace(parts[1])) {
                            Ok(s) => { status = s }
                            Err(e) => { return Err(e) }
                        }
                        lat := 0.0
                        match strconv.ParseFloat(strings.TrimSpace(parts[2]), 64) {
                            Ok(v) => { lat = v }
                            Err(e) => { return Err(e) }
                        }
                        seq += 1
                        entries = append(entries, LogEntry{
                            Seq: seq,
                            Service: strings.TrimSpace(parts[0]),
                            Status: status,
                            LatencyMs: lat,
                        })
                    }
                    match sc.Err() {
                        Some(e) => { return Err(e) }
                        None => { return Ok(entries) }
                    }
                }
            "##},
        ),
        (
            "ingest/filter.mink",
            indoc! {r#"
                package ingest

                import "std/strings"

                fn FilterOk(entries []LogEntry) []LogEntry {
                    out := []LogEntry{}
                    for _, e := range entries {
                        if e.Status >= 200 && e.Status < 400 && len(strings.TrimSpace(e.Service)) > 0 {
                            out = append(out, e)
                        }
                    }
                    return out
                }
            "#},
        ),
        (
            "stats/report.mink",
            indoc! {r#"
                package stats

                import (
                    "ingest"
                    "std/bytes"
                    "std/math"
                    "std/sort"
                    "std/strconv"
                )

                type ServiceMetric struct {
                    Service string
                    Count int
                    MeanMs f64
                    StdDevMs f64
                }

                fn BuildReport(entries []ingest.LogEntry) Result[string, string] {
                    order := []string{}
                    buckets := make(map[string][]f64)
                    for _, e := range entries {
                        match buckets[e.Service] {
                            Some(xs) => {
                                buckets[e.Service] = append(xs, e.LatencyMs)
                            }
                            None => {
                                order = append(order, e.Service)
                                buckets[e.Service] = []f64{e.LatencyMs}
                            }
                        }
                    }

                    metrics := []ServiceMetric{}
                    for _, svc := range order {
                        vals := []f64{}
                        match buckets[svc] {
                            Some(xs) => { vals = xs }
                            None => {}
                        }
                        n := len(vals)
                        sum := 0.0
                        for _, v := range vals {
                            sum = sum + v
                        }
                        mean := sum / f64(n)
                        varSum := 0.0
                        for _, v := range vals {
                            d := v - mean
                            varSum = varSum + d * d
                        }
                        sd := math.Sqrt(varSum / f64(n))
                        if math.Abs(sd) < 0.000001 {
                            sd = 0.0
                        }
                        metrics = append(metrics, ServiceMetric{
                            Service: svc,
                            Count: n,
                            MeanMs: mean,
                            StdDevMs: sd,
                        })
                    }

                    sort.SliceStable(metrics, fn(i int, j int) bool {
                        return math.Round(metrics[i].MeanMs) > math.Round(metrics[j].MeanMs)
                    })

                    buf := bytes.NewBufferString("")
                    for _, m := range metrics {
                        row := m.Service +
                            ":n=" + strconv.Itoa(m.Count) +
                            ",mean=" + strconv.FormatFloat(m.MeanMs, 1) +
                            ",sd=" + strconv.FormatFloat(m.StdDevMs, 1) +
                            "\n"
                        match buf.WriteString(row) {
                            Ok(_) => {}
                            Err(e) => { return Err(e) }
                        }
                    }
                    return Ok(buf.String())
                }
            "#},
        ),
        (
            "main.mink",
            indoc! {r#"
                package main

                import (
                    "ingest"
                    "stats"
                )

                fn Run() int {
                    corpus := `
                        # raw access log
                        auth|200|10.0
                        billing|200|30.0
                        auth|200|20.0
                        search|500|999.0
                        cache|201|15.0
                        billing|200|30.0
                        cache|200|15.0
                        auth|503|400.0
                    `
                    parsed := []ingest.LogEntry{}
                    match ingest.ParseStream(corpus) {
                        Ok(xs) => { parsed = xs }
                        Err(_) => { return 1 }
                    }
                    if len(parsed) != 8 { return 2 }

                    okEntries := ingest.FilterOk(parsed)
                    if len(okEntries) != 6 { return 3 }

                    want := "billing:n=2,mean=30.0,sd=0.0\nauth:n=2,mean=15.0,sd=5.0\ncache:n=2,mean=15.0,sd=0.0\n"
                    match stats.BuildReport(okEntries) {
                        Ok(rep) => {
                            if rep != want { return 4 }
                        }
                        Err(_) => { return 5 }
                    }
                    return 0
                }
            "#},
        ),
    ];

    assert_eq!(run_packages_i64(&files, "Run"), 0);
}

// ============================================================================
// App 3: Hygienic AST Macro Rule Engine DSL (F40, F41, F42, F1-F5, F8, F43)
// ============================================================================

#[test]
fn tier4_app_03_hygienic_ast_macro_rule_engine_dsl() {
    let files = [
        (
            "dsl/rules.mink",
            indoc! {r#"
                package dsl

                #[attr_macro]
                macro AuditedRule(args []Ast, item Ast) Ast {
                    if len(args) != 1 {
                        ast_error("AuditedRule expects 1 weight argument")
                        return ast_parse_decls("")
                    }
                    orig := ast_splice(item)
                    name := ast_name(item)
                    w := ast_splice(args[0])
                    extra := "\nfn " + name + "Weight() int { return " + w + " }"
                    return ast_parse_decls(orig + extra)
                }

                macro MakeThreshold(fnName Ast, base Ast) Ast {
                    bonus := 5
                    return quote_decls {
                        fn $fnName() int {
                            return ($base) + $(bonus * 2)
                        }
                    }
                }

                macro ClampScore(v Ast, lo Ast, hi Ast) Ast {
                    return quote_expr {
                        fn() int {
                            tmp := $v
                            if tmp < $lo { return $lo }
                            if tmp > $hi { return $hi }
                            return tmp
                        }()
                    }
                }
            "#},
        ),
        (
            "main.mink",
            indoc! {r#"
                package main

                import (
                    "dsl"
                    "std/fmt"
                    "std/strings"
                )

                type RiskScore int
                type RuleId int

                dsl.MakeThreshold!(AlertCutoff, 60)

                #[derive(Debug)]
                type TxEvent struct {
                    Kind string
                    Amount int
                    Country string
                    Velocity int
                }

                #[dsl.AuditedRule(25)]
                fn ScoreBase(ev TxEvent) RiskScore {
                    match ev {
                        TxEvent{Kind: "wire", Amount: a, ..} if a >= 10000 => {
                            return RiskScore(90)
                        }
                        TxEvent{Kind: "wire" | "crypto", Velocity: 5..=10, ..} => {
                            return RiskScore(75)
                        }
                        TxEvent{Country: "US" | "CA", Amount: 0..1000, ..} => {
                            return RiskScore(10)
                        }
                        TxEvent{Amount: a, Velocity: v, ..} if v > 10 => {
                            return RiskScore(60 + a / 1000)
                        }
                        _ => { return RiskScore(35) }
                    }
                }

                #[dsl.AuditedRule(15)]
                fn ScoreBonus(ev TxEvent) RiskScore {
                    if ev.Velocity >= 4 {
                        return RiskScore(10)
                    }
                    return RiskScore(0)
                }

                fn Run() int {
                    tmp := 999
                    rule := RuleId(1)
                    if int(rule) != 1 { return 1 }

                    events := []TxEvent{
                        TxEvent{Kind: "wire", Amount: 15000, Country: "UK", Velocity: 2},
                        TxEvent{Kind: "crypto", Amount: 500, Country: "DE", Velocity: 7},
                        TxEvent{Kind: "card", Amount: 250, Country: "CA", Velocity: 1},
                        TxEvent{Kind: "card", Amount: 55000, Country: "JP", Velocity: 12},
                        TxEvent{Kind: "ach", Amount: 2000, Country: "FR", Velocity: 3},
                    }
                    wantScores := []int{90, 85, 10, 100, 35}

                    cutoff := AlertCutoff()
                    if cutoff != 70 { return 2 }

                    sum := 0
                    alerts := 0
                    for i, ev := range events {
                        raw := int(ScoreBase(ev) + ScoreBonus(ev))
                        clamped := dsl.ClampScore!(raw, 0, 100)
                        if clamped != wantScores[i] { return 3 }
                        if clamped >= cutoff {
                            alerts += 1
                        }
                        sum += clamped
                    }

                    if tmp != 999 { return 4 }
                    if sum != 320 || alerts != 3 { return 5 }
                    if ScoreBaseWeight() + ScoreBonusWeight() != 40 { return 6 }

                    dbg := events[0].Debug()
                    if !strings.Contains(dbg, "TxEvent") || !strings.Contains(dbg, "wire") || !strings.Contains(dbg, "15000") {
                        return 7
                    }
                    return 0
                }
            "#},
        ),
    ];

    assert_eq!(run_packages_i64(&files, "Run"), 0);
}

// ============================================================================
// App 4: UTF-8 Lexer & Expression Interpreter (F10, F11, F12, F3-F5, F14, F6)
// ============================================================================

#[test]
fn tier4_app_04_utf8_lexer_and_expr_interpreter() {
    let src = indoc! {r#"
        package main

        type Tok enum {
            Ident(string)
            Num(int)
            Plus
            Minus
            Star
            Eq
            Semi
            Eof
        }

        fn ScanNext(rs []rune, start int) (Tok, int) {
            i := start
            scan: for i < len(rs) {
                match rs[i] {
                    ' ' | '\t' | '\n' | '\r' => {
                        i += 1
                        continue scan
                    }
                    '#' => {
                        for i < len(rs) && rs[i] != '\n' {
                            i += 1
                        }
                        continue scan
                    }
                    '0'..='9' => {
                        val := 0
                        for i < len(rs) {
                            match rs[i] {
                                '0'..='9' => {
                                    val = val * 10 + int(rs[i] - '0')
                                    i += 1
                                }
                                _ => { break }
                            }
                        }
                        return (Tok.Num(val), i)
                    }
                    'a'..='z' | '\u03B1'..='\u03B3' => {
                        return (Tok.Ident(string(rs[i])), i + 1)
                    }
                    '+' => { return (Tok.Plus, i + 1) }
                    '-' => { return (Tok.Minus, i + 1) }
                    '*' => { return (Tok.Star, i + 1) }
                    '=' => { return (Tok.Eq, i + 1) }
                    ';' => { return (Tok.Semi, i + 1) }
                    _ => { return (Tok.Eof, i + 1) }
                }
            }
            return (Tok.Eof, i)
        }

        fn EvalAtom(rs []rune, pos int, env map[string]int) (int, int) {
            tok, next := ScanNext(rs, pos)
            match tok {
                Tok.Num(v) => { return (v, next) }
                Tok.Ident(name) => {
                    match env[name] {
                        Some(v) => { return (v, next) }
                        None => { return (-999999, next) }
                    }
                }
                _ => { return (-999999, next) }
            }
        }

        fn EvalTerm(rs []rune, pos int, env map[string]int) (int, int) {
            val, cur := EvalAtom(rs, pos, env)
            for {
                tok, next := ScanNext(rs, cur)
                match tok {
                    Tok.Star => {
                        rhs, after := EvalAtom(rs, next, env)
                        val = val * rhs
                        cur = after
                    }
                    _ => { return (val, cur) }
                }
            }
        }

        fn EvalExpr(rs []rune, pos int, env map[string]int) (int, int) {
            val, cur := EvalTerm(rs, pos, env)
            for {
                tok, next := ScanNext(rs, cur)
                match tok {
                    Tok.Plus => {
                        rhs, after := EvalTerm(rs, next, env)
                        val = val + rhs
                        cur = after
                    }
                    Tok.Minus => {
                        rhs, after := EvalTerm(rs, next, env)
                        val = val - rhs
                        cur = after
                    }
                    _ => { return (val, cur) }
                }
            }
        }

        fn Run() int {
            wantOffs := []int{0, 2, 4}
            wantRunes := []rune{'\u03B1', '\u03B2', '\u03B3'}
            idx := 0
            for off, r := range "αβγ" {
                if idx >= 3 || off != wantOffs[idx] || r != wantRunes[idx] { return 1 }
                idx += 1
            }
            if idx != 3 { return 2 }

            prog := `
                # compute Greek vars
                α = 12 + 3 * 4;
                β = α - 5 + 2 * 6;
                γ = β * 2 - α;
            `
            rs := []rune(prog)
            env := make(map[string]int)
            pos := 0

            exec: for {
                tok, next := ScanNext(rs, pos)
                match tok {
                    Tok.Eof => { break exec }
                    Tok.Ident(varName) => {
                        eqTok, afterEq := ScanNext(rs, next)
                        match eqTok {
                            Tok.Eq => {}
                            _ => { return 3 }
                        }
                        val, afterExpr := EvalExpr(rs, afterEq, env)
                        semiTok, afterSemi := ScanNext(rs, afterExpr)
                        match semiTok {
                            Tok.Semi => {}
                            _ => { return 4 }
                        }
                        env[varName] = val
                        pos = afterSemi
                    }
                    _ => { return 5 }
                }
            }

            a := 0
            b := 0
            g := 0
            match env["α"] {
                Some(v) => { a = v }
                None => { return 6 }
            }
            match env["β"] {
                Some(v) => { b = v }
                None => { return 7 }
            }
            match env["γ"] {
                Some(v) => { g = v }
                None => { return 8 }
            }
            if a != 24 || b != 31 || g != 38 || a + b + g != 93 { return 9 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

// ============================================================================
// App 5: Hierarchical FS Config Inventory Indexer (F32, F27, F31, F28, F42)
// ============================================================================

#[test]
fn tier4_app_05_hierarchical_fs_config_inventory_indexer() {
    let src = indoc! {r#"
        package main

        import (
            "std/bytes"
            "std/encoding/json"
            "std/fmt"
            "std/os"
            "std/path/filepath"
            "std/sort"
        )

        #[derive(Serialize, Deserialize)]
        type ServiceCfg struct {
            Name string
            Port int
            Weight int
        }

        #[derive(Serialize, Deserialize)]
        type IndexSummary struct {
            Count int
            TotalWeight int
            Order []string
        }

        type IndexRecord struct {
            RelPath string
            Cfg ServiceCfg
            Bytes int
        }

        impl sort.Ord for IndexRecord {
            fn Cmp(self, other IndexRecord) int {
                if self.Cfg.Weight < other.Cfg.Weight { return -1 }
                if self.Cfg.Weight > other.Cfg.Weight { return 1 }
                if self.Cfg.Port < other.Cfg.Port { return -1 }
                if self.Cfg.Port > other.Cfg.Port { return 1 }
                return 0
            }
        }

        fn Run() int {
            args := os.Args()
            if len(args) < 1 { return 1 }
            root := args[0]

            dirs := []string{
                filepath.Join(root, "services", "auth"),
                filepath.Join(root, "services", "billing"),
                filepath.Join(root, "services", "gateway", "edge"),
                filepath.Join(root, "notes"),
            }
            for _, d := range dirs {
                match os.MkdirAll(d) {
                    Ok(_) => {}
                    Err(_) => { return 2 }
                }
            }

            match os.WriteFile(filepath.Join(root, "services", "auth", "config.json"), "{\"Name\":\"auth\",\"Port\":8081,\"Weight\":30}") {
                Ok(_) => {}
                Err(_) => { return 3 }
            }
            match os.WriteFile(filepath.Join(root, "services", "billing", "config.json"), "{\"Name\":\"billing\",\"Port\":8082,\"Weight\":10}") {
                Ok(_) => {}
                Err(_) => { return 4 }
            }
            match os.WriteFile(filepath.Join(root, "services", "gateway", "edge", "config.json"), "{\"Name\":\"edge\",\"Port\":8443,\"Weight\":20}") {
                Ok(_) => {}
                Err(_) => { return 5 }
            }
            match os.WriteFile(filepath.Join(root, "services", "auth", "README.md"), "docs") {
                Ok(_) => {}
                Err(_) => { return 6 }
            }
            match os.WriteFile(filepath.Join(root, "notes", "scratch.txt"), "skip") {
                Ok(_) => {}
                Err(_) => { return 7 }
            }

            match os.ReadDir(root) {
                Ok(top) => {
                    if len(top) != 2 { return 8 }
                }
                Err(_) => { return 9 }
            }

            nonDirCount := 0
            records := []IndexRecord{}
            match filepath.Walk(root, fn(p string, info os.FileInfo) Result[int, string] {
                if info.IsDir {
                    return Ok(0)
                }
                nonDirCount += 1
                if filepath.Ext(p) != ".json" {
                    return Ok(0)
                }
                if filepath.Base(p) != "config.json" {
                    return Ok(0)
                }
                raw := ""
                match os.ReadFile(p) {
                    Ok(s) => { raw = s }
                    Err(e) => { return Err(e) }
                }
                cfg := ServiceCfg{Name: "", Port: 0, Weight: 0}
                match json.Unmarshal[ServiceCfg](raw) {
                    Ok(c) => { cfg = c }
                    Err(e) => { return Err(e) }
                }
                rel := ""
                match filepath.Rel(root, p) {
                    Ok(r) => { rel = r }
                    Err(e) => { return Err(e) }
                }
                records = append(records, IndexRecord{RelPath: rel, Cfg: cfg, Bytes: info.Size})
                return Ok(0)
            }) {
                Ok(_) => {}
                Err(_) => { return 10 }
            }

            if nonDirCount != 5 || len(records) != 3 { return 11 }
            sort.Sort(records)
            if !sort.IsSorted(records) { return 12 }

            wantNames := []string{"billing", "edge", "auth"}
            wantPorts := []int{8082, 8443, 8081}
            wantRels := []string{
                "services/billing/config.json",
                "services/gateway/edge/config.json",
                "services/auth/config.json",
            }
            totalWeight := 0
            portSum := 0
            orderNames := []string{}
            tsvBuf := bytes.NewBufferString("")
            for i := 0; i < 3; i += 1 {
                r := records[i]
                if r.Cfg.Name != wantNames[i] || r.Cfg.Port != wantPorts[i] || r.RelPath != wantRels[i] {
                    return 13
                }
                if r.Bytes <= 0 { return 14 }
                totalWeight += r.Cfg.Weight
                portSum += r.Cfg.Port
                orderNames = append(orderNames, r.Cfg.Name)
                match tsvBuf.WriteString(r.Cfg.Name + ":" + fmt.FormatInt(r.Cfg.Port) + ";") {
                    Ok(_) => {}
                    Err(_) => { return 15 }
                }
            }
            if totalWeight != 60 || portSum != 24606 { return 16 }
            if tsvBuf.String() != "billing:8082;edge:8443;auth:8081;" { return 17 }

            summary := IndexSummary{
                Count: len(records),
                TotalWeight: totalWeight,
                Order: orderNames,
            }
            summaryRaw := ""
            match json.Marshal(summary) {
                Ok(s) => { summaryRaw = s }
                Err(_) => { return 18 }
            }
            indexPath := filepath.Join(root, "index.json")
            match os.WriteFile(indexPath, summaryRaw) {
                Ok(_) => {}
                Err(_) => { return 19 }
            }
            if !os.Exists(indexPath) { return 20 }
            match os.Stat(indexPath) {
                Ok(st) => {
                    if st.IsDir || st.Size != len(summaryRaw) { return 21 }
                }
                Err(_) => { return 22 }
            }
            match os.ReadFile(indexPath) {
                Ok(onDisk) => {
                    match json.Unmarshal[IndexSummary](onDisk) {
                        Ok(back) => {
                            if back.Count != 3 || back.TotalWeight != 60 || len(back.Order) != 3 {
                                return 23
                            }
                            if back.Order[0] != "billing" || back.Order[1] != "edge" || back.Order[2] != "auth" {
                                return 24
                            }
                        }
                        Err(_) => { return 25 }
                    }
                }
                Err(_) => { return 26 }
            }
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

// ============================================================================
// App 6: Plugin Registry with init(), Globals & Superinterfaces (F15, F16, F18, F17, F43)
// ============================================================================

#[test]
fn tier4_app_07_financial_ledger_newtypes_arrays_variadics() {
    let src = indoc! {r#"
        package main

        const MaxLimit int = 1_000_000
        const BucketMask int = 0b0000_1111
        const AuditHex int = 0x00_FF

        type Cents int
        type AccountId int
        type LedgerRow = (AccountId, Cents)

        type Tx struct {
            From AccountId
            To AccountId
            Amount Cents
            Fee Cents
        }

        type Ledger struct {
            Balances [16]Cents
            FeesCollected Cents
            Posted int
        }

        impl Ledger {
            fn PostBatch(*self, txs ...Tx) (int, Cents) {
                posted := 0
                batchFees := Cents(0)
                for _, tx := range txs {
                    fromIdx := int(tx.From) & BucketMask
                    toIdx := int(tx.To) & BucketMask
                    if fromIdx == toIdx || int(tx.Amount) <= 0 || int(tx.Amount) > MaxLimit {
                        continue
                    }
                    debit := tx.Amount + tx.Fee
                    if int(self.Balances[fromIdx]) < int(debit) {
                        continue
                    }
                    self.Balances[fromIdx] = self.Balances[fromIdx] - debit
                    self.Balances[toIdx] = self.Balances[toIdx] + tx.Amount
                    self.FeesCollected = self.FeesCollected + tx.Fee
                    self.Posted += 1
                    posted += 1
                    batchFees = batchFees + tx.Fee
                }
                return (posted, batchFees)
            }
        }

        fn Run() int {
            if AuditHex != 255 { return 1 }
            ledger := Ledger{
                Balances: [Cents(0); 16],
                FeesCollected: Cents(0),
                Posted: 0,
            }
            seed := []LedgerRow{
                (AccountId(0), Cents(100_000)),
                (AccountId(1), Cents(50_000)),
                (AccountId(2), Cents(25_000)),
                (AccountId(3), Cents(10_000)),
            }
            for _, row := range seed {
                id, amt := row
                ledger.Balances[int(id)] = amt
            }

            posted1, fees1 := ledger.PostBatch(
                Tx{From: AccountId(0), To: AccountId(1), Amount: Cents(20_000), Fee: Cents(100)},
                Tx{From: AccountId(1), To: AccountId(2), Amount: Cents(15_000), Fee: Cents(50)},
                Tx{From: AccountId(3), To: AccountId(0), Amount: Cents(50_000), Fee: Cents(10)},
            )
            if posted1 != 2 || fees1 != Cents(150) { return 2 }

            snap := ledger.Balances
            if snap[1] != Cents(54_950) || snap[2] != Cents(40_000) { return 3 }

            pending := []Tx{
                Tx{From: AccountId(2), To: AccountId(3), Amount: Cents(12_000), Fee: Cents(40)},
                Tx{From: AccountId(0), To: AccountId(3), Amount: Cents(5_000), Fee: Cents(25)},
            }
            posted2, fees2 := ledger.PostBatch(pending...)
            if posted2 != 2 || fees2 != Cents(65) { return 4 }

            ledger.Balances[1], ledger.Balances[2] = ledger.Balances[2], ledger.Balances[1]

            if ledger.Balances[0] != Cents(74_875) { return 5 }
            if ledger.Balances[1] != Cents(27_960) { return 6 }
            if ledger.Balances[2] != Cents(54_950) { return 7 }
            if ledger.Balances[3] != Cents(27_000) { return 8 }
            if ledger.FeesCollected != Cents(215) || ledger.Posted != 4 { return 9 }

            total := ledger.FeesCollected
            for _, bal := range ledger.Balances {
                total = total + bal
            }
            if total != Cents(185_000) { return 10 }

            if snap[1] != Cents(54_950) || snap[2] != Cents(40_000) { return 11 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

// ============================================================================
// App 8: Generic Graph Shortest-Path Analytics (F17, F19, F18, F9, F14, F31)
// ============================================================================

#[test]
fn tier4_app_08_generic_graph_shortest_path_analytics() {
    let src = indoc! {r#"
        package main

        import "std/sort"

        type NodeKey interface {
            fn Key(*self) int
        }

        type Weighted interface {
            fn Priority(*self) int
        }

        type GraphNode interface {
            NodeKey
            Weighted
            fn Label(*self) string
        }

        type RouterNode struct {
            Id int
            Prio int
            Name string
        }

        impl NodeKey for RouterNode {
            fn Key(*self) int { return self.Id }
        }

        impl Weighted for RouterNode {
            fn Priority(*self) int { return self.Prio }
        }

        impl GraphNode for RouterNode {
            fn Label(*self) string { return self.Name }
        }

        fn NodeMetric[T NodeKey + Weighted](n *T, dist int) int {
            return dist * 100 + n.Priority() * 10 + n.Key()
        }

        fn CheckSuperUpcast(g GraphNode) int {
            var k NodeKey = g
            var w Weighted = g
            return k.Key() + w.Priority() + len(g.Label())
        }

        type RankRow struct {
            NodeId int
            Dist int
            Score int
        }

        type NetGraph struct {
            Count int
            Adj [8][8]int
        }

        impl NetGraph {
            fn AddEdge(*self, u int, v int, weight int) {
                self.Adj[u][v] = weight
            }

            fn ShortestPaths(*self, src int, inf int) [8]int {
                dist := [inf; 8]
                visited := [false; 8]
                dist[src] = 0

                relax: for step := 0; step < self.Count; step += 1 {
                    best := -1
                    bestDist := inf
                    for i := 0; i < self.Count; i += 1 {
                        if visited[i] {
                            continue
                        }
                        if dist[i] < bestDist {
                            bestDist = dist[i]
                            best = i
                        }
                    }
                    if best == -1 {
                        break relax
                    }
                    visited[best] = true
                    for nxt := 0; nxt < self.Count; nxt += 1 {
                        w := self.Adj[best][nxt]
                        if w <= 0 || visited[nxt] {
                            continue
                        }
                        cand := dist[best] + w
                        if cand < dist[nxt] {
                            dist[nxt] = cand
                        }
                    }
                }
                return dist
            }

            fn MapReachable[U](*self, dist [8]int, inf int, f fn(int, int) U) []U {
                out := []U{}
                for i := 0; i < self.Count; i += 1 {
                    if dist[i] < inf {
                        out = append(out, f(i, dist[i]))
                    }
                }
                return out
            }
        }

        fn Run() int {
            inf := 999999
            g := NetGraph{
                Count: 6,
                Adj: [[0; 8]; 8],
            }
            g.AddEdge(0, 1, 4)
            g.AddEdge(0, 2, 2)
            g.AddEdge(2, 1, 1)
            g.AddEdge(2, 3, 8)
            g.AddEdge(2, 4, 10)
            g.AddEdge(1, 3, 5)
            g.AddEdge(3, 4, 2)

            routers := [6]RouterNode{
                RouterNode{Id: 0, Prio: 1, Name: "r0"},
                RouterNode{Id: 1, Prio: 2, Name: "r1"},
                RouterNode{Id: 2, Prio: 3, Name: "r2"},
                RouterNode{Id: 3, Prio: 4, Name: "r3"},
                RouterNode{Id: 4, Prio: 5, Name: "r4"},
                RouterNode{Id: 5, Prio: 6, Name: "r5"},
            }
            if CheckSuperUpcast(&routers[4]) != 11 { return 1 }

            dist := g.ShortestPaths(0, inf)
            if dist[0] != 0 || dist[1] != 3 || dist[2] != 2 || dist[3] != 8 || dist[4] != 10 || dist[5] != inf {
                return 2
            }

            rows := g.MapReachable[RankRow](dist, inf, fn(idx int, d int) RankRow {
                r := routers[idx]
                return RankRow{
                    NodeId: idx,
                    Dist: d,
                    Score: NodeMetric(&r, d),
                }
            })
            if len(rows) != 5 { return 3 }

            sort.Slice(rows, fn(i int, j int) bool {
                if rows[i].Dist != rows[j].Dist {
                    return rows[i].Dist < rows[j].Dist
                }
                return rows[i].NodeId < rows[j].NodeId
            })

            wantIds := []int{0, 2, 1, 3, 4}
            wantDists := []int{0, 2, 3, 8, 10}
            distSum := 0
            for i := 0; i < 5; i += 1 {
                if rows[i].NodeId != wantIds[i] || rows[i].Dist != wantDists[i] {
                    return 4
                }
                distSum += rows[i].Dist
            }
            if distSum != 23 { return 5 }
            if rows[4].Score != 1054 { return 6 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

// ============================================================================
// App 9: CSV to JSON Report Generator (F11, F28, F29, F30, F27)
// ============================================================================

#[test]
fn tier4_app_09_csv_to_json_report_generator() {
    let src = indoc! {r#"
        package main

        import (
            "std/bufio"
            "std/encoding/json"
            "std/io"
            "std/math"
            "std/strconv"
            "std/strings"
        )

        fn Run() int {
            csvRaw := `
                id_hex,quoted_label,dx,dy
                0a,"sensor \"alpha\"",3.0,4.0
                14,"sensor \"beta\"",5.0,12.0
                1e,"sensor \"gamma\"",8.0,15.0
            `
            sr := io.NewStringReader(csvRaw)
            sc := bufio.NewScanner(&sr)

            headerSkipped := false
            idSum := 0
            sumDist := 0.0
            minDist := 1000000.0
            maxDist := 0.0
            labels := []json.Value{}
            rowCount := 0

            for sc.Scan() {
                line := strings.TrimSpace(sc.Text())
                if len(line) == 0 {
                    continue
                }
                if !headerSkipped {
                    headerSkipped = true
                    continue
                }
                cols := strings.Split(line, ",")
                if len(cols) != 4 { return 1 }

                idVal := 0
                match strconv.ParseInt(cols[0], 16, 64) {
                    Ok(n) => { idVal = int(n) }
                    Err(_) => { return 2 }
                }
                label := ""
                match strconv.Unquote(cols[1]) {
                    Ok(s) => { label = s }
                    Err(_) => { return 3 }
                }
                if strconv.Quote(label) != cols[1] { return 4 }

                dx := 0.0
                match strconv.ParseFloat(cols[2], 64) {
                    Ok(v) => { dx = v }
                    Err(_) => { return 5 }
                }
                dy := 0.0
                match strconv.ParseFloat(cols[3], 64) {
                    Ok(v) => { dy = v }
                    Err(_) => { return 6 }
                }

                d := math.Hypot(dx, dy)
                minDist = math.Min(minDist, d)
                maxDist = math.Max(maxDist, d)
                sumDist = sumDist + d
                idSum += idVal
                labels = append(labels, json.Value.String(label))
                rowCount += 1
            }
            match sc.Err() {
                None => {}
                Some(_) => { return 7 }
            }

            if rowCount != 3 || idSum != 60 { return 8 }
            if minDist != 5.0 || maxDist != 17.0 || sumDist != 35.0 { return 9 }
            avgFloor := math.Floor(sumDist / 3.0)
            if avgFloor != 11.0 { return 10 }
            if strconv.FormatFloat(maxDist, 1) != "17.0" { return 11 }

            report := make(map[string]json.Value)
            report["id_sum"] = json.Value.Number(f64(idSum))
            report["min_dist"] = json.Value.Number(minDist)
            report["max_dist"] = json.Value.Number(maxDist)
            report["avg_floor"] = json.Value.Number(avgFloor)
            report["labels"] = json.Value.Array(labels)
            encoded := json.Stringify(json.Value.Object(report))

            sw := io.NewStringWriter()
            bw := bufio.NewWriter(&sw)
            match bw.WriteString(encoded) {
                Ok(_) => {}
                Err(_) => { return 12 }
            }
            match bw.Flush() {
                Ok(_) => {}
                Err(_) => { return 13 }
            }

            match json.Parse(sw.String()) {
                Ok(val) => {
                    match val {
                        json.Value.Object(obj) => {
                            match obj["id_sum"] {
                                Some(v) => {
                                    match v {
                                        json.Value.Number(n) => {
                                            if n != 60.0 { return 14 }
                                        }
                                        _ => { return 15 }
                                    }
                                }
                                None => { return 16 }
                            }
                            match obj["max_dist"] {
                                Some(v) => {
                                    match v {
                                        json.Value.Number(n) => {
                                            if n != 17.0 { return 17 }
                                        }
                                        _ => { return 18 }
                                    }
                                }
                                None => { return 19 }
                            }
                            match obj["avg_floor"] {
                                Some(v) => {
                                    match v {
                                        json.Value.Number(n) => {
                                            if n != 11.0 { return 20 }
                                        }
                                        _ => { return 21 }
                                    }
                                }
                                None => { return 22 }
                            }
                            match obj["labels"] {
                                Some(v) => {
                                    match v {
                                        json.Value.Array(xs) => {
                                            if len(xs) != 3 { return 23 }
                                            want := []string{
                                                "sensor \"alpha\"",
                                                "sensor \"beta\"",
                                                "sensor \"gamma\"",
                                            }
                                            for i := 0; i < 3; i += 1 {
                                                match xs[i] {
                                                    json.Value.String(s) => {
                                                        if s != want[i] { return 24 }
                                                    }
                                                    _ => { return 25 }
                                                }
                                            }
                                        }
                                        _ => { return 26 }
                                    }
                                }
                                None => { return 27 }
                            }
                        }
                        _ => { return 28 }
                    }
                }
                Err(_) => { return 29 }
            }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

// ============================================================================
// App 10: Concurrent Job Queue & std/testing Suite (F35, F33, F34, F7, F6)
// ============================================================================

#[test]
fn tier4_app_10_concurrent_job_queue_and_std_testing_suite() {
    let src = indoc! {r#"
        package main

        import (
            "std/context"
            "std/sync"
            "std/sync/atomic"
            "std/testing"
            "std/time"
        )

        type Job struct {
            Id int
            Weight int
        }

        fn MakeJobs(weights ...int) []Job {
            out := []Job{}
            for i, w := range weights {
                out = append(out, Job{Id: i + 1, Weight: w})
            }
            return out
        }

        fn MakeBatch(weights ...int) []Job {
            return MakeJobs(weights...)
        }

        fn Run() int {
            suite := testing.NewT("TestJobQueue")

            ok1 := suite.Run("batch_processing", fn(st *testing.T) {
                valCtx := context.WithValue(context.Background(), "queue", "batch-1")
                jobs := MakeBatch(10, 20, 30, 40, 50)
                q := make(chan Job, 8)
                for _, j := range jobs {
                    q <- j
                }
                close(q)

                processed := atomic.NewInt64(0)
                weightSum := atomic.NewInt64(0)
                pp := &processed
                wp := &weightSum

                wg := sync.NewWaitGroup()
                wgp := &wg
                for i := 0; i < 3; i += 1 {
                    wg.Add(1)
                    go fn() {
                        defer wgp.Done()
                        for {
                            match <-q {
                                Some(job) => {
                                    pp.Add(1)
                                    wp.Add(i64(job.Weight))
                                }
                                None => { return }
                            }
                        }
                    }()
                }
                wg.Wait()

                st.AssertEq(int(processed.Load()), 5)
                st.AssertEq(int(weightSum.Load()), 150)
                match valCtx.Value("queue") {
                    Some(v) => { st.AssertEq(v, "batch-1") }
                    None => { st.Error("missing context value") }
                }
            })
            if !ok1 { return 1 }

            ok2 := suite.Run("cancel_propagation", fn(st *testing.T) {
                ctx, cancel := context.WithCancel(context.Background())
                canceledFlag := atomic.NewBool(false)
                cf := &canceledFlag
                watched := make(chan int, 1)
                started := make(chan int, 1)

                go fn() {
                    started <- 1
                    d := ctx.Done()
                    guard := time.After(2000)
                    select {
                        <-d => {
                            cf.Store(true)
                            watched <- 1
                        }
                        <-guard => { watched <- 0 }
                    }
                }()

                <-started
                cancel()
                match <-watched {
                    Some(v) => { st.AssertEq(v, 1) }
                    None => { st.Error("watcher channel closed") }
                }
                st.Assert(canceledFlag.Load(), "canceled flag must be set")
                match ctx.Err() {
                    Some(e) => { st.AssertEq(e, context.Canceled) }
                    None => { st.Error("expected Canceled") }
                }
            })
            if !ok2 { return 2 }

            ok3 := suite.Run("timeout_expiration", fn(st *testing.T) {
                tctx, tcancel := context.WithTimeout(context.Background(), 25)
                defer tcancel()
                d := tctx.Done()
                guard := time.After(2000)
                timedOut := false
                select {
                    <-d => { timedOut = true }
                    <-guard => { timedOut = false }
                }
                st.Assert(timedOut, "expected timeout done signal")
                match tctx.Err() {
                    Some(e) => { st.AssertEq(e, context.DeadlineExceeded) }
                    None => { st.Error("expected DeadlineExceeded") }
                }
            })
            if !ok3 { return 3 }

            suite.Logf("suite=%s status=%s", suite.Name(), "ok")
            if suite.Failed() || suite.Skipped() { return 4 }
            return 0
        }
    "#};

    let before = sched_stats();
    let jit = compile_jit(src);
    let (ret, _stdout) = run_with_stdout(|| {
        let r = jit.call_i64("Run");
        mink_rt::mink_rt_flush_stdio();
        r
    });
    let after = wait_for_sched_completed(before.total_completed + 4, Duration::from_secs(2));
    drop(jit);
    assert_eq!(ret, 0);
    assert!(
        after.total_completed >= before.total_completed + 4,
        "expected >= 4 completed goroutines, before={}, after={}",
        before.total_completed,
        after.total_completed
    );
}

// ============================================================================
// App 11: Multi-Stage Text Search & Binary Index (F12, F1/F3, F28, F31, F6)
// ============================================================================

#[test]
fn tier4_app_11_multistage_text_search_and_binary_index() {
    let src = indoc! {r#"
        package main

        import (
            "std/bytes"
            "std/sort"
        )

        fn BuildIndex(doc string) ([]string, int) {
            raw := []byte(doc)
            raw = bytes.ReplaceAll(raw, []byte(","), []byte(""))
            raw = bytes.ReplaceAll(raw, []byte(";"), []byte(""))
            raw = bytes.ReplaceAll(raw, []byte("!"), []byte(""))
            raw = bytes.ReplaceAll(raw, []byte("."), []byte(""))
            raw = bytes.ToLower(raw)

            parts := bytes.Split(raw, []byte(" "))
            seen := make(map[string]bool)
            terms := []string{}
            stopCount := 0

            for _, part := range parts {
                trimmed := bytes.TrimSpace(part)
                if len(trimmed) == 0 {
                    continue
                }
                word := string(trimmed)
                match word {
                    "the" | "and" | "of" | "in" => {
                        stopCount += 1
                        continue
                    }
                    _ => {}
                }
                match seen[word] {
                    Some(_) => {}
                    None => {
                        seen[word] = true
                        terms = append(terms, word)
                    }
                }
            }
            sort.Strings(terms)
            return (terms, stopCount)
        }

        fn Run() int {
            doc := "  The Quick, brown FOX; and the café in Zürich! Quick fox, naïve café of Rust and Mink.  "
            terms, stopCount := BuildIndex(doc)

            if stopCount != 6 { return 1 }
            if !sort.IsSorted(terms) { return 2 }
            if len(terms) != 8 { return 3 }

            want := []string{"brown", "café", "fox", "mink", "naïve", "quick", "rust", "zürich"}
            for i := 0; i < 8; i += 1 {
                if terms[i] != want[i] { return 4 }
                if !bytes.Equal([]byte(terms[i]), []byte(want[i])) { return 5 }
            }

            totalRunes := 0
            totalBytes := 0
            nonAscii := 0
            for _, term := range terms {
                totalBytes += len(term)
                rs := []rune(term)
                runeCnt := 0
                for _, r := range term {
                    runeCnt += 1
                    if int(r) > 127 {
                        nonAscii += 1
                    }
                }
                if runeCnt != len(rs) { return 6 }
                totalRunes += runeCnt
            }
            if totalRunes != 36 || totalBytes != 39 || nonAscii != 3 { return 7 }

            if sort.SearchStrings(terms, "café") != 1 { return 8 }
            if sort.SearchStrings(terms, "mink") != 3 { return 9 }
            if sort.SearchStrings(terms, "zürich") != 7 { return 10 }
            if sort.SearchStrings(terms, "aaa") != 0 { return 11 }
            if sort.SearchStrings(terms, "zzz") != 7 { return 12 }
            if sort.SearchStrings(terms, "{end") != 8 { return 13 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

// ============================================================================
// App 12: Event Sourcing State Machine with Triple Derive (F42, F27, F1/F2/F5, F15, F16, F43)
// ============================================================================

#[test]
fn tier4_app_12_event_sourcing_state_machine_triple_derive() {
    let files = [
        (
            "events/events.mink",
            indoc! {r#"
                package events

                import (
                    "std/encoding/json"
                    "std/fmt"
                )

                #[derive(Debug, Serialize, Deserialize)]
                type Event struct {
                    Seq int
                    Kind string
                    Delta int
                    Note string
                }

                var Journal []string = []string{}
                var NextSeq int = 1

                fn Append(kind string, delta int, note string) Result[int, string] {
                    ev := Event{
                        Seq: NextSeq,
                        Kind: kind,
                        Delta: delta,
                        Note: note,
                    }
                    match json.Marshal(ev) {
                        Ok(raw) => {
                            Journal = append(Journal, raw)
                            seq := NextSeq
                            NextSeq += 1
                            return Ok(seq)
                        }
                        Err(e) => { return Err(e) }
                    }
                }
            "#},
        ),
        (
            "machine/machine.mink",
            indoc! {r#"
                package machine

                import (
                    "events"
                    "std/encoding/json"
                    "std/fmt"
                )

                #[derive(Debug, Serialize, Deserialize)]
                type AccountState struct {
                    Status string
                    Balance int
                    Applied int
                }

                fn Apply(st AccountState, ev events.Event) Result[AccountState, string] {
                    pair := (st.Status, ev)
                    match pair {
                        ("open", events.Event{Kind: "deposit", Delta: d, ..}) if d > 0 => {
                            return Ok(AccountState{
                                Status: "open",
                                Balance: st.Balance + d,
                                Applied: st.Applied + 1,
                            })
                        }
                        ("open", events.Event{Kind: "withdraw", Delta: d, ..}) if d > 0 && d <= st.Balance => {
                            return Ok(AccountState{
                                Status: "open",
                                Balance: st.Balance - d,
                                Applied: st.Applied + 1,
                            })
                        }
                        ("open", events.Event{Kind: "freeze", ..}) => {
                            return Ok(AccountState{
                                Status: "frozen",
                                Balance: st.Balance,
                                Applied: st.Applied + 1,
                            })
                        }
                        ("frozen", events.Event{Kind: "unfreeze", ..}) => {
                            return Ok(AccountState{
                                Status: "open",
                                Balance: st.Balance,
                                Applied: st.Applied + 1,
                            })
                        }
                        ("open", events.Event{Kind: "close", ..}) if st.Balance == 0 => {
                            return Ok(AccountState{
                                Status: "closed",
                                Balance: 0,
                                Applied: st.Applied + 1,
                            })
                        }
                        _ => { return Err("invalid:" + st.Status + ":" + ev.Kind) }
                    }
                }

                fn Replay(journal []string) Result[AccountState, string] {
                    st := AccountState{Status: "open", Balance: 0, Applied: 0}
                    for _, raw := range journal {
                        match json.Unmarshal[events.Event](raw) {
                            Ok(ev) => {
                                match Apply(st, ev) {
                                    Ok(next) => { st = next }
                                    Err(e) => { return Err(e) }
                                }
                            }
                            Err(e) => { return Err(e) }
                        }
                    }
                    return Ok(st)
                }
            "#},
        ),
        (
            "main.mink",
            indoc! {r#"
                package main

                import (
                    "events"
                    "machine"
                    "std/encoding/json"
                    "std/fmt"
                    "std/strings"
                )

                fn main() int {
                    match events.Append("deposit", 500, "opening") {
                        Ok(seq) => {
                            if seq != 1 { return 1 }
                        }
                        Err(_) => { return 2 }
                    }
                    match events.Append("withdraw", 120, "rent") {
                        Ok(_) => {}
                        Err(_) => { return 3 }
                    }
                    match events.Append("freeze", 0, "review") {
                        Ok(_) => {}
                        Err(_) => { return 4 }
                    }
                    match events.Append("unfreeze", 0, "cleared") {
                        Ok(_) => {}
                        Err(_) => { return 5 }
                    }
                    match events.Append("deposit", 70, "refund") {
                        Ok(_) => {}
                        Err(_) => { return 6 }
                    }

                    for i := 0; i < 300; i += 1 {
                        []string{"gc-journal-churn", fmt.FormatInt(i)}
                    }
                    gc()
                    gc()

                    if events.NextSeq != 6 || len(events.Journal) != 5 { return 7 }

                    st := machine.AccountState{Status: "", Balance: 0, Applied: 0}
                    match machine.Replay(events.Journal) {
                        Ok(s) => { st = s }
                        Err(_) => { return 8 }
                    }
                    if st.Status != "open" || st.Balance != 450 || st.Applied != 5 { return 9 }

                    overdraft := events.Event{Seq: 6, Kind: "withdraw", Delta: 999, Note: "too-much"}
                    match machine.Apply(st, overdraft) {
                        Ok(_) => { return 10 }
                        Err(msg) => {
                            if msg != "invalid:open:withdraw" { return 11 }
                        }
                    }

                    dbg := st.Debug()
                    if !strings.Contains(dbg, "AccountState") || !strings.Contains(dbg, "open") || !strings.Contains(dbg, "450") {
                        return 12
                    }

                    match json.Marshal(st) {
                        Ok(raw) => {
                            match json.Unmarshal[machine.AccountState](raw) {
                                Ok(back) => {
                                    if back.Status != "open" || back.Balance != 450 || back.Applied != 5 {
                                        return 13
                                    }
                                }
                                Err(_) => { return 14 }
                            }
                        }
                        Err(_) => { return 15 }
                    }

                    fmt.Println("replayed:" + st.Status + ":" + fmt.FormatInt(st.Balance) + ":" + fmt.FormatInt(st.Applied))
                    return 0
                }
            "#},
        ),
    ];

    let res = run_packages_main(&files, &[]);
    assert_eq!(res.exit_code, 0, "stdout: {}", res.stdout);
    assert_eq!(res.stdout, "replayed:open:450:5\n");
}
