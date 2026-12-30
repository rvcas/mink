//! Slice 13 end-to-end integration tests:
//! `std/net` (TCP/UDP over M3 netpoller, DNS lookup, deadlines),
//! `std/net/http` (HTTP/1.1 Server, ServeMux, Client, chunked encoding, URL/Header),
//! and `std/encoding/json` (RFC 8259 parser/stringifier + `#[derive(Serialize, Deserialize)]`).

use mink_test_support::{compile_aot_object, jit};

#[test]
fn exec_std_net_tcp_echo_deadlines_and_helpers() {
    let jit = jit!(
        r#"
        package main

        import "std/bufio"
        import "std/io"
        import "std/net"
        import "std/strconv"
        import "std/sync"

        fn Check() Result[int, string] {
            // Host/port helpers
            match net.SplitHostPort("127.0.0.1:8080") {
                Ok(hp) => {
                    if hp.0 != "127.0.0.1" || hp.1 != "8080" { return Ok(1) }
                }
                Err(_) => { return Ok(2) }
            }
            match net.SplitHostPort("[::1]:9000") {
                Ok(hp) => {
                    if hp.0 != "::1" || hp.1 != "9000" { return Ok(3) }
                }
                Err(_) => { return Ok(4) }
            }
            if net.JoinHostPort("::1", "443") != "[::1]:443" { return Ok(5) }
            if net.JoinHostPort("127.0.0.1", "80") != "127.0.0.1:80" { return Ok(6) }

            // DNS lookup for localhost
            match net.LookupHost("localhost") {
                Ok(ips) => {
                    if len(ips) == 0 { return Ok(7) }
                }
                Err(_) => { return Ok(8) }
            }

            // Concurrent TCP echo server over M3 netpoller
            var ln net.Listener = net.Listen("tcp", "127.0.0.1:0")?
            addr := ln.Addr()
            done := make(chan int, 1)

            go fn() {
                for i := 0; i < 4; i += 1 {
                    match ln.Accept() {
                        Ok(conn) => {
                            go fn() {
                                defer fn() { _ = conn.Close() }()
                                var r io.Reader = conn
                                br := bufio.NewReader(r)
                                match br.ReadLine() {
                                    Ok(lineOpt) => {
                                        match lineOpt {
                                            Some(line) => {
                                                _ = conn.Write("echo:" + line + "\n")
                                            }
                                            None => {}
                                        }
                                    }
                                    Err(_) => {}
                                }
                            }()
                        }
                        Err(_) => { break }
                    }
                }
                done <- 1
            }()

            wg := sync.NewWaitGroup()
            okCh := make(chan int, 4)
            for idx := 0; idx < 4; idx += 1 {
                id := idx
                wg.Add(1)
                go fn() {
                    defer wg.Done()
                    match net.Dial("tcp", addr) {
                        Ok(conn) => {
                            defer fn() { _ = conn.Close() }()
                            if len(conn.LocalAddr()) == 0 || conn.RemoteAddr() != addr {
                                okCh <- 0
                                return
                            }
                            msg := "hello-" + strconv.Itoa(id)
                            match conn.Write(msg + "\n") {
                                Ok(_) => {}
                                Err(_) => { okCh <- 0; return }
                            }
                            var r io.Reader = conn
                            br := bufio.NewReader(r)
                            match br.ReadLine() {
                                Ok(lo) => {
                                    match lo {
                                        Some(reply) => {
                                            if reply == "echo:" + msg {
                                                okCh <- 1
                                            } else {
                                                okCh <- 0
                                            }
                                        }
                                        None => { okCh <- 0 }
                                    }
                                }
                                Err(_) => { okCh <- 0 }
                            }
                        }
                        Err(_) => { okCh <- 0 }
                    }
                }()
            }
            wg.Wait()
            <-done
            totalOk := 0
            for i := 0; i < 4; i += 1 {
                match <-okCh {
                    Some(v) => { totalOk += v }
                    None => {}
                }
            }
            if totalOk != 4 { return Ok(9) }

            // Test listener accept deadline timeout
            match net.ListenTCP("127.0.0.1:0") {
                Ok(tln) => {
                    defer fn() { _ = tln.Close() }()
                    _ = tln.SetDeadline(15)
                    match tln.AcceptTCP() {
                        Ok(_) => { return Ok(10) }
                        Err(_) => {}
                    }
                }
                Err(_) => { return Ok(11) }
            }

            _ = ln.Close()
            return Ok(0)
        }

        fn Run() int {
            match Check() {
                Ok(v) => { return v }
                Err(_) => { return 99 }
            }
        }
    "#
    );
    assert_eq!(jit.call_i64("Run"), 0);
}

#[test]
fn exec_std_net_udp_datagrams_and_timeout() {
    let jit = jit!(
        r#"
        package main

        import "std/net"

        fn Check() Result[int, string] {
            srv := net.ListenUDP("udp", "127.0.0.1:0")?
            defer fn() { _ = srv.Close() }()
            srvAddr := srv.LocalAddr()

            cli := net.ListenPacket("udp", "127.0.0.1:0")?
            defer fn() { _ = cli.Close() }()

            go fn() {
                match srv.ReadFrom(1024) {
                    Ok(pkt) => {
                        _ = srv.WriteTo("pong:" + pkt.0, pkt.1)
                    }
                    Err(_) => {}
                }
            }()

            _ = cli.WriteTo("ping", srvAddr)?
            pkt := cli.ReadFrom(1024)?
            if pkt.0 != "pong:ping" || pkt.1 != srvAddr {
                return Ok(1)
            }

            // Read deadline timeout on idle UDP socket
            _ = cli.SetReadDeadline(15)?
            match cli.ReadFrom(64) {
                Ok(_) => { return Ok(2) }
                Err(_) => {}
            }
            return Ok(0)
        }

        fn Run() int {
            match Check() {
                Ok(v) => { return v }
                Err(_) => { return 99 }
            }
        }
    "#
    );
    assert_eq!(jit.call_i64("Run"), 0);
}

#[test]
fn exec_std_http_server_mux_client_and_chunked() {
    let jit = jit!(
        r#"
        package main

        import "std/net"
        import "std/net/http"
        import "std/sync"

        fn Check() Result[int, string] {
            mux := http.NewServeMux()
            mux.HandleFunc("/hello", fn(w http.ResponseWriter, r http.Request) {
                q := r.URL.Query()
                who := "world"
                match q["name"] {
                    Some(v) => { who = v }
                    None => {}
                }
                h := w.Header()
                h.Set("X-Greeting", "yes")
                w.WriteHeader(http.StatusOK)
                _ = w.WriteString("hello " + who)
            })
            mux.HandleFunc("/echo", fn(w http.ResponseWriter, r http.Request) {
                h := w.Header()
                h.Set("X-Method", r.Method)
                h.Set("X-Custom", r.Header.Get("X-Client"))
                w.WriteHeader(http.StatusCreated)
                _ = w.WriteString(r.Body)
            })
            mux.HandleFunc("/api/", fn(w http.ResponseWriter, r http.Request) {
                _ = w.WriteString("prefix:" + r.URL.Path)
            })

            var h http.Handler = mux
            ln := net.Listen("tcp", "127.0.0.1:0")?
            addr := ln.Addr()
            srv := http.NewServer(addr, h)
            srvDone := make(chan int, 1)
            go fn() {
                _ = srv.Serve(ln)
                srvDone <- 1
            }()

            // 1. GET with query string & percent-decoding
            r1 := http.Get("http://" + addr + "/hello?name=mink+lang%21")?
            if r1.StatusCode != 200 || r1.Body != "hello mink lang!" || r1.Header.Get("x-greeting") != "yes" {
                _ = srv.Close()
                <-srvDone
                return Ok(1)
            }

            // 2. POST with custom header and body
            cli := http.NewClient()
            req := http.NewRequest("POST", "http://" + addr + "/echo", "payload-123")?
            req.Header.Set("X-Client", "mink-test")
            r2 := cli.Do(req)?
            if r2.StatusCode != 201 || r2.Body != "payload-123" || r2.Header.Get("X-Method") != "POST" || r2.Header.Get("X-Custom") != "mink-test" {
                _ = srv.Close()
                <-srvDone
                return Ok(2)
            }

            // 3. Prefix routing + 404 NotFound
            r3 := http.Get("http://" + addr + "/api/v1/users")?
            if r3.StatusCode != 200 || r3.Body != "prefix:/api/v1/users" {
                _ = srv.Close()
                <-srvDone
                return Ok(3)
            }
            r4 := http.Get("http://" + addr + "/missing")?
            if r4.StatusCode != 404 {
                _ = srv.Close()
                <-srvDone
                return Ok(4)
            }

            // 4. Concurrent client requests
            wg := sync.NewWaitGroup()
            okCh := make(chan int, 4)
            for i := 0; i < 4; i += 1 {
                wg.Add(1)
                go fn() {
                    defer wg.Done()
                    match http.Get("http://" + addr + "/hello?name=goroutine") {
                        Ok(res) => {
                            if res.StatusCode == 200 && res.Body == "hello goroutine" {
                                okCh <- 1
                            } else {
                                okCh <- 0
                            }
                        }
                        Err(_) => { okCh <- 0 }
                    }
                }()
            }
            wg.Wait()
            hits := 0
            for i := 0; i < 4; i += 1 {
                match <-okCh {
                    Some(v) => { hits += v }
                    None => {}
                }
            }
            _ = srv.Close()
            <-srvDone
            if hits != 4 { return Ok(5) }

            // 5. Transfer-Encoding: chunked response decoding
            cln := net.Listen("tcp", "127.0.0.1:0")?
            caddr := cln.Addr()
            go fn() {
                defer fn() { _ = cln.Close() }()
                match cln.Accept() {
                    Ok(conn) => {
                        defer fn() { _ = conn.Close() }()
                        _ = conn.Read(1024)
                        raw := "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n5\r\nhello\r\n6\r\n world\r\n0\r\n\r\n"
                        _ = conn.Write(raw)
                    }
                    Err(_) => {}
                }
            }()
            r5 := http.Get("http://" + caddr + "/chunked")?
            if r5.StatusCode != 200 || r5.Body != "hello world" {
                return Ok(6)
            }

            return Ok(0)
        }

        fn Run() int {
            match Check() {
                Ok(v) => { return v }
                Err(_) => { return 99 }
            }
        }
    "#
    );
    assert_eq!(jit.call_i64("Run"), 0);
}

#[test]
fn exec_std_json_parse_stringify_and_validation() {
    let jit = jit!(
        r#"
        package main

        import "std/encoding/json"

        fn Check() Result[int, string] {
            raw := `{"b": [1, true, null, "hi\n\"\\\"\u0041\uD83D\uDE00"], "a": -3.5}`
            val := json.Parse(raw)?

            // Deterministic sorted keys on stringify
            compact := json.Stringify(val)
            match json.Parse(compact) {
                Ok(roundtrip) => {
                    match roundtrip.Get("a") {
                        Some(av) => {
                            match av.AsNumber() {
                                Some(x) => {
                                    if x != -3.5 { return Ok(1) }
                                }
                                None => { return Ok(2) }
                            }
                        }
                        None => { return Ok(3) }
                    }
                    match roundtrip.Get("b") {
                        Some(bv) => {
                            match bv.Index(0) {
                                Some(n0) => {
                                    match n0.AsInt() {
                                        Some(n) => { if n != 1 { return Ok(4) } }
                                        None => { return Ok(5) }
                                    }
                                }
                                None => { return Ok(6) }
                            }
                            match bv.Index(1) {
                                Some(b1) => {
                                    match b1.AsBool() {
                                        Some(flag) => { if !flag { return Ok(7) } }
                                        None => { return Ok(8) }
                                    }
                                }
                                None => { return Ok(9) }
                            }
                            match bv.Index(2) {
                                Some(n2) => {
                                    if !n2.IsNull() { return Ok(10) }
                                }
                                None => { return Ok(11) }
                            }
                            match bv.Index(3) {
                                Some(s3) => {
                                    match s3.AsString() {
                                        Some(s) => {
                                            if s != "hi\n\"\\\"A😀" { return Ok(12) }
                                        }
                                        None => { return Ok(13) }
                                    }
                                }
                                None => { return Ok(14) }
                            }
                        }
                        None => { return Ok(15) }
                    }
                }
                Err(_) => { return Ok(16) }
            }

            // Pretty stringify produces valid JSON
            pretty := json.StringifyIndent(val, "  ")
            _ = json.Parse(pretty)?

            // Invalid JSON rejections
            match json.Parse("[1, 2,]") {
                Ok(_) => { return Ok(17) }
                Err(_) => {}
            }
            match json.Parse("01") {
                Ok(_) => { return Ok(18) }
                Err(_) => {}
            }
            match json.Parse("true false") {
                Ok(_) => { return Ok(19) }
                Err(_) => {}
            }
            return Ok(0)
        }

        fn Run() int {
            match Check() {
                Ok(v) => { return v }
                Err(_) => { return 99 }
            }
        }
    "#
    );
    assert_eq!(jit.call_i64("Run"), 0);
}

#[test]
fn exec_std_json_derive_serialize_deserialize_and_http_roundtrip() {
    let jit = jit!(
        r#"
        package main

        import "std/encoding/json"
        import "std/net"
        import "std/net/http"

        #[derive(Serialize, Deserialize)]
        type Address struct {
            City string
            Zip  int
        }

        #[derive(Serialize, Deserialize)]
        type Status enum {
            Active
            Pending(string)
            Moved(int, int)
        }

        #[derive(Serialize, Deserialize)]
        type User struct {
            #[json(rename = "user_name")]
            Name   string
            Age    int
            #[json(omitempty)]
            Bio    Option[string]
            Tags   []string
            Scores map[string]int
            Addr   Address
            State  Status
        }

        #[derive(json.Serialize, json.Deserialize)]
        type Envelope[T] struct {
            Ok   bool
            Data T
        }

        fn Check() Result[int, string] {
            scores := make(map[string]int)
            scores["math"] = 98
            scores["cs"] = 100
            tags := make([]string, 0)
            tags = append(tags, "admin")
            tags = append(tags, "dev")

            u := User{
                Name:   "Alice",
                Age:    31,
                Bio:    None,
                Tags:   tags,
                Scores: scores,
                Addr:   Address{City: "Seattle", Zip: 98101},
                State:  Status.Moved(10, 20),
            }

            wire := json.Marshal(u)?
            // Bio is None with omitempty -> omitted from JSON object
            parsed := json.Parse(wire)?
            match parsed.Get("Bio") {
                Some(_) => { return Ok(1) }
                None => {}
            }
            match parsed.Get("user_name") {
                Some(nv) => {
                    match nv.AsString() {
                        Some(ns) => { if ns != "Alice" { return Ok(2) } }
                        None => { return Ok(3) }
                    }
                }
                None => { return Ok(4) }
            }

            // Round-trip deserialize User (missing Bio defaults to None)
            u2 := json.Unmarshal[User](wire)?
            if u2.Name != "Alice" || u2.Age != 31 || len(u2.Tags) != 2 || u2.Tags[1] != "dev" {
                return Ok(5)
            }
            if u2.Addr.City != "Seattle" || u2.Addr.Zip != 98101 {
                return Ok(6)
            }
            match u2.Bio {
                None => {}
                Some(_) => { return Ok(7) }
            }
            match u2.Scores["cs"] {
                Some(v) => { if v != 100 { return Ok(8) } }
                None => { return Ok(9) }
            }
            match u2.State {
                Status.Moved(x, y) => {
                    if x != 10 || y != 20 { return Ok(10) }
                }
                _ => { return Ok(11) }
            }

            // Unit & single-payload enum variants + generic Envelope[T]
            e1 := Envelope[Status]{Ok: true, Data: Status.Active}
            e1Wire := json.Marshal(e1)?
            e1Out := json.Unmarshal[Envelope[Status]](e1Wire)?
            if !e1Out.Ok { return Ok(12) }
            match e1Out.Data {
                Status.Active => {}
                _ => { return Ok(13) }
            }

            e2 := Envelope[Status]{Ok: false, Data: Status.Pending("review")}
            e2Wire := json.Marshal(e2)?
            e2Out := json.Unmarshal[Envelope[Status]](e2Wire)?
            match e2Out.Data {
                Status.Pending(reason) => {
                    if reason != "review" { return Ok(14) }
                }
                _ => { return Ok(15) }
            }

            // Full end-to-end JSON-over-HTTP RPC round-trip
            mux := http.NewServeMux()
            mux.HandleFunc("/user", fn(w http.ResponseWriter, r http.Request) {
                match json.Unmarshal[User](r.Body) {
                    Ok(inUser) => {
                        inUser.Age += 1
                        inUser.Bio = Some("verified")
                        env := Envelope[User]{Ok: true, Data: inUser}
                        h := w.Header()
                        h.Set("Content-Type", "application/json")
                        w.WriteHeader(http.StatusOK)
                        match json.Marshal(env) {
                            Ok(encoded) => { _ = w.WriteString(encoded) }
                            Err(e) => { http.Error(w, e, http.StatusInternalServerError) }
                        }
                    }
                    Err(e) => {
                        http.Error(w, e, http.StatusBadRequest)
                    }
                }
            })

            var handler http.Handler = mux
            ln := net.Listen("tcp", "127.0.0.1:0")?
            addr := ln.Addr()
            srv := http.NewServer(addr, handler)
            srvDone := make(chan int, 1)
            go fn() {
                _ = srv.Serve(ln)
                srvDone <- 1
            }()

            resp := http.Post("http://" + addr + "/user", "application/json", wire)?
            _ = srv.Close()
            <-srvDone

            if resp.StatusCode != 200 { return Ok(16) }
            envResp := json.Unmarshal[Envelope[User]](resp.Body)?
            if !envResp.Ok || envResp.Data.Age != 32 { return Ok(17) }
            match envResp.Data.Bio {
                Some(b) => { if b != "verified" { return Ok(18) } }
                None => { return Ok(19) }
            }

            return Ok(0)
        }

        fn Run() int {
            match Check() {
                Ok(v) => { return v }
                Err(_) => { return 99 }
            }
        }
    "#
    );
    assert_eq!(jit.call_i64("Run"), 0);
}

#[test]
fn exec_std_json_unqualified_derive_without_import_and_aot() {
    // Verify unqualified `#[derive(Serialize, Deserialize)]` works even when user does NOT import `std/encoding/json`!
    let jit = jit!(
        r#"
        package main

        #[derive(Serialize, Deserialize)]
        type Point struct {
            X int
            Y int
        }

        fn Check() int {
            p := Point{X: 7, Y: 9}
            v := p.ToJSON()
            match Point.FromJSON(v) {
                Ok(p2) => {
                    if p2.X == 7 && p2.Y == 9 { return 0 }
                    return 1
                }
                Err(_) => { return 2 }
            }
        }
    "#
    );
    assert_eq!(jit.call_i64("Check"), 0);

    // Verify clean AOT object compilation linking against net/http/json.
    let obj = compile_aot_object!(
        r#"
        package main

        import "std/encoding/json"
        import "std/net"
        import "std/net/http"

        #[derive(Serialize, Deserialize)]
        type Ping struct {
            Msg string
        }

        fn Main() int {
            p := Ping{Msg: "ok"}
            s := ""
            match json.Marshal(p) {
                Ok(v) => { s = v }
                Err(_) => { return 1 }
            }
            _ = net.JoinHostPort("127.0.0.1", "8080")
            _ = http.StatusText(http.StatusOK)
            return len(s)
        }
        "#
    );
    assert!(!obj.is_empty());
}

#[test]
fn exec_for_range_map() {
    let jit = jit!(
        r#"
        package main

        fn Check() int {
            // Empty map
            empty := make(map[string]int)
            count := 0
            for k, v := range empty {
                _ = k
                _ = v
                count += 1
            }
            if count != 0 { return 1 }

            // 2-var string-keyed map + mutation during snapshot iteration
            m := make(map[string]int)
            m["a"] = 10
            m["b"] = 20
            m["c"] = 30
            sum := 0
            keysSeen := 0
            for k, v := range m {
                sum += v
                keysSeen += 1
                if k == "b" {
                    delete(m, "b")
                }
            }
            if sum != 60 || keysSeen != 3 { return 2 }
            if len(m) != 2 { return 3 }

            // 1-var int-keyed map
            im := make(map[int]string)
            im[1] = "one"
            im[2] = "two"
            im[4] = "four"
            kSum := 0
            for k := range im {
                kSum += k
            }
            if kSum != 7 { return 4 }

            return 0
        }
    "#
    );
    assert_eq!(jit.call_i64("Check"), 0);
}
