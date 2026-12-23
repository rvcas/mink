use mink_test_support::{
    compile_aot_object, jit, snapshot_ast, snapshot_clif, snapshot_diag, snapshot_mir,
};

#[test]
fn ast_goroutines_channels_and_select() {
    snapshot_ast!(
        "ast_goroutines_channels_and_select",
        r#"
        package main

        fn Worker(inCh chan int, outCh chan int) {
            for v := range inCh {
                outCh <- v * 2
            }
            close(outCh)
        }

        fn Demo() int {
            a := make(chan int)
            b := make(chan int, 4)
            go Worker(a, b)
            a <- 21
            close(a)
            got := <-b
            for range b {
                gc()
            }
            select {
                v := <-b => {
                    match v {
                        Some(x) => { return x }
                        None => { return 0 }
                    }
                }
                <-a => { return 1 }
                b <- 9 => { return 2 }
                default => {
                    match got {
                        Some(x) => { return x }
                        None => { return -1 }
                    }
                }
            }
        }
    "#
    );
}

#[test]
fn diag_concurrency_and_channel_errors() {
    snapshot_diag!(
        "diag_concurrency_and_channel_errors",
        r#"
        package main

        fn Bad(ch chan int, n int) int {
            go 42
            n <- 1
            ch <- "wrong"
            x := <-n
            close(n)
            gc(1)
            return 0
        }
    "#
    );
}

#[test]
fn diag_select_and_range_chan_errors() {
    snapshot_diag!(
        "diag_select_and_range_chan_errors",
        r#"
        package main

        fn BadSelect(ch chan int, n int) int {
            for i, v := range ch {
                n = i + v
            }
            select {
                v := <-n => { return 1 }
                ch <- "oops" => { return 2 }
                default => { return 3 }
                default => { return 4 }
            }
        }
    "#
    );
}

#[test]
fn mir_goroutines_channels_and_select() {
    snapshot_mir!(
        "mir_goroutines_channels_and_select",
        r#"
        package main

        fn Ping(ch chan int, v int) {
            ch <- v
        }

        fn Run() int {
            ch := make(chan int, 1)
            go Ping(ch, 7)
            select {
                v := <-ch => {
                    close(ch)
                    gc()
                    match v {
                        Some(x) => { return x }
                        None => { return 0 }
                    }
                }
                default => { return -1 }
            }
        }
    "#
    );
}

#[test]
fn clif_gc_write_barrier_and_chan() {
    snapshot_clif!(
        "clif_gc_write_barrier_and_chan",
        r#"
        package main

        type BoxNode struct {
            Val int
            Next *BoxNode
        }

        fn LinkAndSend(head *BoxNode, tail *BoxNode, ch chan *BoxNode) {
            head.Next = tail
            ch <- head
        }
    "#
    );
}

#[test]
fn exec_gc_collects_unreachable_cycles_and_preserves_roots() {
    let prog = jit!(
        r#"
        package main

        type Node struct {
            Val int
            Next Option[*Node]
        }

        fn MakeNode(v int) *Node {
            n := Node{Val: v, Next: None}
            return &n
        }

        fn MakeGarbageCycles(count int) {
            i := 0
            for i < count {
                a := MakeNode(i)
                b := MakeNode(i + 1)
                a.Next = Some(b)
                b.Next = Some(a)
                i = i + 1
            }
        }

        fn BuildChain(n int) *Node {
            head := MakeNode(1)
            cur := head
            i := 2
            for i <= n {
                nxt := MakeNode(i)
                cur.Next = Some(nxt)
                cur = nxt
                i = i + 1
            }
            return head
        }

        fn SumChain(head *Node) int {
            total := 0
            cur := Some(head)
            for {
                match cur {
                    Some(node) => {
                        total = total + node.Val
                        cur = node.Next
                    }
                    None => { break }
                }
            }
            return total
        }

        fn Run() int {
            // Live rooted linked list: 1 + 2 + ... + 10 = 55
            live := BuildChain(10)

            // Live rooted slice of heap pointers: 100 + 200 + 300 = 600
            roots := make([]*Node, 0)
            roots = append(roots, MakeNode(100))
            roots = append(roots, MakeNode(200))
            roots = append(roots, MakeNode(300))

            // Live rooted map holding heap pointers: 40 + 5 = 45
            m := make(map[string]*Node)
            m["alpha"] = MakeNode(40)
            m["beta"] = MakeNode(5)

            // Allocate 200 unreachable 2-node reference cycles (400 objects).
            MakeGarbageCycles(200)
            gc()
            MakeGarbageCycles(200)
            gc()

            sum := SumChain(live)
            for _, p := range roots {
                sum = sum + p.Val
            }
            match m["alpha"] {
                Some(p) => { sum = sum + p.Val }
                None => { return -1 }
            }
            match m["beta"] {
                Some(p) => { sum = sum + p.Val }
                None => { return -2 }
            }
            return sum
        }
    "#
    );

    let before = mink_rt::gc_stats();
    let res = prog.call_i64("Run");
    let after = mink_rt::gc_stats();

    assert_eq!(res, 55 + 600 + 45);
    assert!(
        after.collections >= before.collections + 2,
        "expected at least 2 GC collections, before={before:?}, after={after:?}"
    );
    assert!(
        after.total_freed >= before.total_freed + 200,
        "expected unreachable cycles to be collected, before={before:?}, after={after:?}"
    );
}

#[test]
fn exec_gc_concurrent_stress_with_goroutines_and_write_barrier() {
    let prog = jit!(
        r#"
        package main

        type Link struct {
            Val int
            Next Option[*Link]
        }

        fn NewLink(v int) *Link {
            n := Link{Val: v, Next: None}
            return &n
        }

        fn AllocWorker(id int, out chan *Link) {
            // Allocate temporary garbage + build a live chain while mutating Next pointers
            // (exercising Yuasa + Dijkstra hybrid write barriers under concurrent GC).
            g := 0
            for g < 30 {
                a := NewLink(g)
                b := NewLink(g)
                a.Next = Some(b)
                b.Next = Some(a)
                g = g + 1
            }

            head := NewLink(id * 10 + 1)
            cur := head
            k := 2
            for k <= 5 {
                nxt := NewLink(id * 10 + k)
                cur.Next = Some(nxt)
                cur = nxt
                k = k + 1
            }
            // Overwrite a pointer field and restore it to stress write barriers.
            temp := NewLink(999)
            saved := head.Next
            head.Next = Some(temp)
            head.Next = saved

            out <- head
        }

        fn GcDriver(stop chan int) {
            i := 0
            for i < 4 {
                gc()
                i = i + 1
            }
            stop <- 1
        }

        fn SumLinks(head *Link) int {
            acc := 0
            cur := Some(head)
            for {
                match cur {
                    Some(n) => {
                        acc = acc + n.Val
                        cur = n.Next
                    }
                    None => { break }
                }
            }
            return acc
        }

        fn Run() int {
            out := make(chan *Link)
            stop := make(chan int)
            go GcDriver(stop)

            w := 1
            for w <= 8 {
                go AllocWorker(w, out)
                w = w + 1
            }

            total := 0
            got := 0
            for got < 8 {
                match <-out {
                    Some(chain) => {
                        total = total + SumLinks(chain)
                    }
                    None => { return -1 }
                }
                got = got + 1
            }
            _ := <-stop
            return total
        }
    "#
    );

    let before = mink_rt::gc_stats();
    let res = prog.call_i64("Run");
    let after = mink_rt::gc_stats();

    // For each worker w in 1..=8: sum_{k=1..=5} (w*10 + k) = 50*w + 15.
    // Total across w=1..=8: 50 * 36 + 8 * 15 = 1800 + 120 = 1920.
    assert_eq!(res, 1920);
    assert!(
        after.collections > before.collections,
        "expected concurrent GC cycles during stress run"
    );
}

#[test]
fn exec_unbuffered_and_buffered_channels_close_and_range() {
    let prog = jit!(
        r#"
        package main

        type Packet struct {
            Id int
            Label string
        }

        fn Producer(ch chan Packet) {
            ch <- Packet{Id: 10, Label: "a"}
            ch <- Packet{Id: 20, Label: "bb"}
            ch <- Packet{Id: 30, Label: "ccc"}
            close(ch)
        }

        fn PullTwo(ch chan int) Option[int] {
            a := (<-ch)?
            b := (<-ch)?
            return Some(a + b)
        }

        fn Run() int {
            // Buffered channel len/cap + Option receive + closed channel -> None
            buf := make(chan int, 4)
            if cap(buf) != 4 || len(buf) != 0 {
                return -1
            }
            buf <- 11
            buf <- 22
            if len(buf) != 2 {
                return -2
            }
            close(buf)

            pairSum := 0
            match PullTwo(buf) {
                Some(s) => { pairSum = s }
                None => { return -3 }
            }
            // Drained closed channel must yield None.
            match <-buf {
                Some(_) => { return -4 }
                None => {}
            }

            // Unbuffered channel of aggregate structs + `for v := range ch`
            unbuf := make(chan Packet)
            if cap(unbuf) != 0 {
                return -5
            }
            go Producer(unbuf)

            pktSum := 0
            for p := range unbuf {
                pktSum = pktSum + p.Id + len(p.Label)
            }

            // Bare `for range ch` draining a buffered channel
            drain := make(chan int, 3)
            drain <- 1
            drain <- 2
            drain <- 3
            close(drain)
            ticks := 0
            for range drain {
                ticks = ticks + 1
            }

            // pairSum = 33, pktSum = (10+1) + (20+2) + (30+3) = 66, ticks = 3 => 102
            return pairSum + pktSum + ticks
        }
    "#
    );

    assert_eq!(prog.call_i64("Run"), 102);
}

#[test]
fn exec_many_goroutines_m_to_n_pipeline_and_work_stealing() {
    let prog = jit!(
        r#"
        package main

        type Runner interface {
            fn Send(*self, ch chan int)
        }

        type Adder struct {
            Delta int
        }

        impl Adder {
            fn SendDirect(*self, ch chan int) {
                ch <- self.Delta
            }
        }

        impl Runner for Adder {
            fn Send(*self, ch chan int) {
                ch <- self.Delta * 2
            }
        }

        fn GenericEmit[T](ch chan T, val T) {
            ch <- val
        }

        fn AsRunner(a Adder) Runner {
            return a
        }

        fn Stage(left chan int, right chan int) {
            match <-left {
                Some(v) => { right <- v + 1 }
                None => {}
            }
        }

        fn Run() int {
            // 120-goroutine daisy-chain pipeline on unbuffered channels:
            // far more concurrently alive goroutines than M worker OS threads (<= 4).
            first := make(chan int)
            prev := first
            i := 0
            for i < 120 {
                next := make(chan int)
                go Stage(prev, next)
                prev = next
                i = i + 1
            }

            first <- 5
            chainVal := 0
            match <-prev {
                Some(v) => { chainVal = v }
                None => { return -1 }
            }

            // Also verify `go obj.Method(...)`, `go GenericFn[T](...)`, and `go iface.Method(...)`.
            extra := make(chan int, 3)
            a := Adder{Delta: 7}
            go a.SendDirect(extra)
            go GenericEmit[int](extra, 100)
            r := AsRunner(a)
            go r.Send(extra)

            extraSum := 0
            k := 0
            for k < 3 {
                match <-extra {
                    Some(v) => { extraSum = extraSum + v }
                    None => { return -2 }
                }
                k = k + 1
            }

            // chainVal = 5 + 120 = 125; extraSum = 7 + 100 + 14 = 121 => 246
            return chainVal + extraSum
        }
    "#
    );

    let before = mink_rt::sched_stats();
    let res = prog.call_i64("Run");
    let after = mink_rt::sched_stats();

    assert_eq!(res, 246);
    assert!(
        after.worker_threads >= 2 && after.worker_threads <= 4,
        "expected M:N scheduler to use 2..=4 OS worker threads, got {after:?}"
    );
    assert!(
        after.total_spawned >= before.total_spawned + 123,
        "expected at least 123 goroutines spawned, before={before:?}, after={after:?}"
    );
}

#[test]
fn exec_select_blocking_default_send_recv_and_closed() {
    let prog = jit!(
        r#"
        package main

        fn DelayedSend(ch chan int, val int) {
            // Do a little work so the receiver enters blocking select first.
            i := 0
            acc := 0
            for i < 5000 {
                acc = acc + i
                i = i + 1
            }
            if acc >= 0 {
                ch <- val
            }
        }

        fn Run() int {
            score := 0

            // 1. Non-blocking select with `default` when no channel is ready.
            empty := make(chan int)
            select {
                v := <-empty => { return -1 }
                default => { score = score + 10 }
            }

            // 2. Blocking select waiting for a goroutine to send on one of two channels.
            ch1 := make(chan int)
            ch2 := make(chan int)
            go DelayedSend(ch2, 30)
            select {
                v := <-ch1 => { return -2 }
                v := <-ch2 => {
                    match v {
                        Some(x) => { score = score + x }
                        None => { return -3 }
                    }
                }
            }

            // 3. Select with a ready send arm.
            out := make(chan int, 1)
            select {
                out <- 50 => { score = score + 1 }
                v := <-empty => { return -4 }
            }
            match <-out {
                Some(x) => { score = score + x }
                None => { return -5 }
            }

            // 4. Select receiving from a closed channel yields None.
            closedCh := make(chan int)
            close(closedCh)
            select {
                v := <-closedCh => {
                    match v {
                        Some(_) => { return -6 }
                        None => { score = score + 9 }
                    }
                }
                v := <-empty => { return -7 }
            }

            // 5. Fair randomized multi-channel select: both ready channels should win at least once.
            a := make(chan int, 1)
            b := make(chan int, 1)
            aWins := 0
            bWins := 0
            iter := 0
            for iter < 64 {
                a <- 1
                b <- 2
                select {
                    v := <-a => {
                        match v {
                            Some(_) => { aWins = aWins + 1 }
                            None => { return -8 }
                        }
                        _ := <-b
                    }
                    v := <-b => {
                        match v {
                            Some(_) => { bWins = bWins + 1 }
                            None => { return -9 }
                        }
                        _ := <-a
                    }
                }
                iter = iter + 1
            }
            if aWins == 0 || bWins == 0 {
                return -10
            }

            // score = 10 + 30 + 1 + 50 + 9 = 100
            return score
        }
    "#
    );

    assert_eq!(prog.call_i64("Run"), 100);
}

#[test]
fn aot_emits_valid_object_for_gc_goroutines_and_channels() {
    let bytes = compile_aot_object!(
        r#"
        package main

        type Cell struct {
            Val int
            Next Option[*Cell]
        }

        fn Worker(ch chan *Cell) {
            c := Cell{Val: 42, Next: None}
            ch <- &c
        }

        fn main() int {
            ch := make(chan *Cell, 1)
            go Worker(ch)
            gc()
            select {
                v := <-ch => {
                    match v {
                        Some(p) => { return p.Val }
                        None => { return 0 }
                    }
                }
                default => { return 1 }
            }
        }
    "#
    );
    assert!(bytes.len() > 64, "object file unexpectedly small");
    assert_eq!(&bytes[..4], b"\x7fELF", "expected ELF object header");
}
