use mink_test_support::{compile_aot_object, jit};

#[test]
fn exec_std_io_and_bytes() {
    let jit = jit!(
        r#"
        package main

        import "std/io"
        import "std/bytes"

        fn Check() int {
            // io.Copy + io.CopyN + ByteReader/ByteWriter + bytes.Buffer as io.ReadWriter
            src := io.NewStringReader("hello mink world")
            dst := bytes.NewBufferString("")
            match io.Copy(&dst, &src) {
                Ok(n) => {
                    if n != 16 {
                        return 1
                    }
                }
                Err(_) => { return 2 }
            }
            if dst.String() != "hello mink world" {
                return 3
            }

            // CopyN
            src2 := io.NewStringReader("abcdef")
            dst2 := io.NewStringWriter()
            match io.CopyN(&dst2, &src2, 4) {
                Ok(n) => {
                    if n != 4 {
                        return 4
                    }
                }
                Err(_) => { return 5 }
            }
            if dst2.String() != "abcd" {
                return 6
            }

            // Buffer ReadByte / WriteByte / ReadBytes / Reset
            buf := bytes.NewBuffer([]byte("AB"))
            _ = buf.WriteByte(67)
            if buf.Len() != 3 || buf.String() != "ABC" {
                return 7
            }
            match buf.ReadByte() {
                Ok(Some(b)) => {
                    if b != 65 {
                        return 8
                    }
                }
                _ => { return 9 }
            }
            rest := buf.ReadBytes(10)
            if !bytes.Equal(rest, []byte("BC")) || buf.Len() != 0 {
                return 10
            }
            buf.Reset()

            // Byte slice operations
            if bytes.Compare([]byte("abc"), []byte("abd")) >= 0 {
                return 11
            }
            if !bytes.HasPrefix([]byte("foobar"), []byte("foo")) {
                return 12
            }
            if !bytes.HasSuffix([]byte("foobar"), []byte("bar")) {
                return 13
            }
            if !bytes.Contains([]byte("foobar"), []byte("oba")) {
                return 14
            }
            if bytes.IndexByte([]byte("foobar"), 98) != 3 {
                return 15
            }
            if bytes.Count([]byte("banana"), []byte("an")) != 2 {
                return 16
            }
            parts := bytes.Split([]byte("a,b,c"), []byte(","))
            if len(parts) != 3 || !bytes.Equal(bytes.Join(parts, []byte("-")), []byte("a-b-c")) {
                return 17
            }
            if !bytes.Equal(bytes.TrimSpace([]byte("  \t hi \n ")), []byte("hi")) {
                return 18
            }
            if !bytes.Equal(bytes.Repeat([]byte("ab"), 3), []byte("ababab")) {
                return 19
            }
            if !bytes.Equal(bytes.ReplaceAll([]byte("a-b-a"), []byte("a"), []byte("x")), []byte("x-b-x")) {
                return 20
            }
            if !bytes.Equal(bytes.ToUpper([]byte("hi")), []byte("HI")) {
                return 21
            }
            if !bytes.Equal(bytes.ToLower([]byte("HI")), []byte("hi")) {
                return 22
            }
            return 0
        }
    "#
    );
    assert_eq!(jit.call_i64("Check"), 0);
}

#[test]
fn exec_std_bufio_reader_writer_scanner() {
    let jit = jit!(
        r#"
        package main

        import "std/io"
        import "std/bufio"

        fn Check() int {
            // bufio.Reader Peek, ReadString, ReadLine
            sr := io.NewStringReader("line1\r\nline2\nline3")
            br := bufio.NewReaderSize(&sr, 16)
            match br.Peek(5) {
                Ok(p) => {
                    if p != "line1" {
                        return 1
                    }
                }
                Err(_) => { return 2 }
            }
            match br.ReadLine() {
                Ok(Some(l)) => {
                    if l != "line1" {
                        return 3
                    }
                }
                _ => { return 4 }
            }
            match br.ReadLine() {
                Ok(Some(l)) => {
                    if l != "line2" {
                        return 5
                    }
                }
                _ => { return 6 }
            }
            match br.ReadLine() {
                Ok(Some(l)) => {
                    if l != "line3" {
                        return 7
                    }
                }
                _ => { return 8 }
            }
            match br.ReadLine() {
                Ok(None) => {}
                _ => { return 9 }
            }

            // bufio.Writer buffering + Flush
            sw := io.NewStringWriter()
            bw := bufio.NewWriterSize(&sw, 32)
            _ = bw.WriteString("hello ")
            if bw.Buffered() != 6 || sw.String() != "" {
                return 10
            }
            _ = bw.WriteByte(33)
            _ = bw.Flush()
            if bw.Buffered() != 0 || sw.String() != "hello !" {
                return 11
            }

            // bufio.Scanner lines
            sr2 := io.NewStringReader("alpha\nbeta\r\ngamma")
            sc := bufio.NewScanner(&sr2)
            lines := []string{}
            for sc.Scan() {
                lines = append(lines, sc.Text())
            }
            if len(lines) != 3 || lines[0] != "alpha" || lines[1] != "beta" || lines[2] != "gamma" {
                return 12
            }

            // bufio.Scanner words
            sr3 := io.NewStringReader("  one\t two\nthree  ")
            sc2 := bufio.NewScanner(&sr3)
            sc2.SplitWords()
            words := []string{}
            for sc2.Scan() {
                words = append(words, sc2.Text())
            }
            if len(words) != 3 || words[0] != "one" || words[1] != "two" || words[2] != "three" {
                return 13
            }
            return 0
        }
    "#
    );
    assert_eq!(jit.call_i64("Check"), 0);
}

#[test]
fn exec_std_strconv() {
    let jit = jit!(
        r#"
        package main

        import "std/strconv"

        fn Check() int {
            if strconv.Itoa(-42) != "-42" {
                return 1
            }
            match strconv.Atoi("-12345") {
                Ok(v) => {
                    if v != -12345 {
                        return 2
                    }
                }
                Err(_) => { return 3 }
            }
            match strconv.Atoi("nope") {
                Err(_) => {}
                Ok(_) => { return 4 }
            }
            match strconv.ParseInt("0xff", 0, 64) {
                Ok(v) => {
                    if v != i64(255) {
                        return 5
                    }
                }
                Err(_) => { return 6 }
            }
            match strconv.ParseInt("-128", 10, 8) {
                Ok(v) => {
                    if v != i64(-128) {
                        return 7
                    }
                }
                Err(_) => { return 8 }
            }
            match strconv.ParseInt("128", 10, 8) {
                Err(_) => {}
                Ok(_) => { return 9 }
            }
            match strconv.ParseUint("101010", 2, 64) {
                Ok(v) => {
                    if v != u64(42) {
                        return 10
                    }
                }
                Err(_) => { return 11 }
            }
            if strconv.FormatInt(i64(-255), 16) != "-ff" {
                return 12
            }
            if strconv.FormatUint(u64(42), 2) != "101010" {
                return 13
            }
            match strconv.ParseFloat("3.25", 64) {
                Ok(f) => {
                    if f != 3.25 {
                        return 14
                    }
                }
                Err(_) => { return 15 }
            }
            match strconv.ParseFloat("bad", 64) {
                Err(_) => {}
                Ok(_) => { return 16 }
            }
            if strconv.FormatBool(true) != "true" || strconv.FormatBool(false) != "false" {
                return 17
            }
            match strconv.ParseBool("TRUE") {
                Ok(b) => {
                    if !b {
                        return 18
                    }
                }
                Err(_) => { return 19 }
            }
            match strconv.ParseBool("0") {
                Ok(b) => {
                    if b {
                        return 20
                    }
                }
                Err(_) => { return 21 }
            }
            q := strconv.Quote("a\"b\nc")
            if q != "\"a\\\"b\\nc\"" {
                return 22
            }
            match strconv.Unquote(q) {
                Ok(s) => {
                    if s != "a\"b\nc" {
                        return 23
                    }
                }
                Err(_) => { return 24 }
            }
            return 0
        }
    "#
    );
    assert_eq!(jit.call_i64("Check"), 0);
}

#[test]
fn exec_std_math() {
    let jit = jit!(
        r#"
        package main

        import "std/math"

        fn approx(a f64, b f64) bool {
            return math.Abs(a - b) < 1e-9
        }

        fn Check() int {
            if !approx(math.Abs(-3.5), 3.5) { return 1 }
            if math.Min(2.0, -5.0) != -5.0 { return 2 }
            if math.Max(2.0, -5.0) != 2.0 { return 3 }
            if math.Floor(2.9) != 2.0 || math.Ceil(2.1) != 3.0 { return 4 }
            if math.Round(2.6) != 3.0 || math.Trunc(-2.9) != -2.0 { return 5 }
            if !approx(math.Sqrt(9.0), 3.0) { return 6 }
            if !approx(math.Cbrt(27.0), 3.0) { return 7 }
            if !approx(math.Pow(2.0, 10.0), 1024.0) { return 8 }
            if !approx(math.Log(math.E), 1.0) { return 9 }
            if !approx(math.Log2(8.0), 3.0) { return 10 }
            if !approx(math.Log10(1000.0), 3.0) { return 11 }
            if !approx(math.Exp(0.0), 1.0) { return 12 }
            if !approx(math.Sin(math.Pi / 2.0), 1.0) { return 13 }
            if !approx(math.Cos(0.0), 1.0) { return 14 }
            if !approx(math.Tan(0.0), 0.0) { return 15 }
            if !approx(math.Atan2(1.0, 1.0), math.Pi / 4.0) { return 16 }
            if !approx(math.Hypot(3.0, 4.0), 5.0) { return 17 }
            if !approx(math.Mod(7.5, 2.0), 1.5) { return 18 }
            if !math.IsNaN(math.NaN()) { return 19 }
            if !math.IsInf(math.Inf(1), 1) || !math.IsInf(math.Inf(-1), -1) { return 20 }
            bits := math.Float64bits(1.5)
            if math.Float64frombits(bits) != 1.5 { return 21 }
            return 0
        }
    "#
    );
    assert_eq!(jit.call_i64("Check"), 0);
}

#[test]
fn exec_std_sort() {
    let jit = jit!(
        r#"
        package main

        import "std/sort"

        type Item struct {
            Key int
            Seq int
        }

        impl sort.Ord for Item {
            fn Cmp(self, other Item) int {
                if self.Key < other.Key {
                    return -1
                }
                if self.Key > other.Key {
                    return 1
                }
                return 0
            }
        }

        fn Check() int {
            nums := []int{5, 1, 4, 2, 8, 5, 3}
            if sort.IntsAreSorted(nums) { return 1 }
            sort.Ints(nums)
            if !sort.IntsAreSorted(nums) { return 2 }
            if nums[0] != 1 || nums[6] != 8 { return 3 }
            if sort.SearchInts(nums, 4) != 3 { return 4 }

            fs := []f64{3.5, -1.2, 2.0, 0.0}
            sort.Float64s(fs)
            if !sort.Float64sAreSorted(fs) || fs[0] != -1.2 || fs[3] != 3.5 { return 5 }
            if sort.SearchFloat64s(fs, 2.0) != 2 { return 6 }

            ss := []string{"pear", "apple", "banana", "apricot"}
            sort.Strings(ss)
            if !sort.StringsAreSorted(ss) || ss[0] != "apple" || ss[1] != "apricot" || ss[3] != "pear" {
                return 7
            }
            if sort.SearchStrings(ss, "banana") != 2 { return 8 }

            // Generic Sort[T Ord] + stability verification
            items := []Item{
                Item{Key: 2, Seq: 1},
                Item{Key: 1, Seq: 2},
                Item{Key: 2, Seq: 3},
                Item{Key: 1, Seq: 4},
            }
            sort.Sort[Item](items)
            if !sort.IsSorted[Item](items) { return 9 }
            if items[0].Seq != 2 || items[1].Seq != 4 || items[2].Seq != 1 || items[3].Seq != 3 {
                return 10
            }

            // Custom Slice descending comparator
            desc := []int{1, 4, 2, 3}
            sort.Slice[int](desc, fn(i int, j int) bool {
                return desc[i] > desc[j]
            })
            if desc[0] != 4 || desc[3] != 1 { return 11 }
            return 0
        }
    "#
    );
    assert_eq!(jit.call_i64("Check"), 0);
}

#[test]
fn exec_std_os_and_filepath() {
    let jit = jit!(
        r#"
        package main

        import "std/os"
        import "std/path/filepath"

        fn Check() int {
            // Pure filepath operations
            if filepath.Clean("/a/b/../c/./d/") != "/a/c/d" { return 1 }
            if filepath.Join("a", "b", "../c") != "a/c" { return 2 }
            if filepath.Base("/a/b/file.mink") != "file.mink" { return 3 }
            if filepath.Dir("/a/b/file.mink") != "/a/b" { return 4 }
            if filepath.Ext("/a/b/file.mink") != ".mink" { return 5 }
            if !filepath.IsAbs("/tmp") || filepath.IsAbs("rel/path") { return 6 }
            d, f := filepath.Split("/a/b/c.txt")
            if d != "/a/b/" || f != "c.txt" { return 7 }
            match filepath.Rel("/a/b", "/a/c/d") {
                Ok(r) => {
                    if r != "../c/d" { return 8 }
                }
                Err(_) => { return 9 }
            }
            match filepath.Match("*.mink", "hello.mink") {
                Ok(ok) => {
                    if !ok { return 10 }
                }
                Err(_) => { return 11 }
            }
            match filepath.Match("a/[0-9]?.txt", "a/5x.txt") {
                Ok(ok) => {
                    if !ok { return 12 }
                }
                Err(_) => { return 13 }
            }

            // OS env + getwd + tempdir + mkdirall + stat + readdir + walk + removeall
            _ = os.Setenv("MINK_SLICE12_ENV", "ok_val")
            match os.Getenv("MINK_SLICE12_ENV") {
                Some(v) => {
                    if v != "ok_val" { return 14 }
                }
                None => { return 15 }
            }
            _ = os.Unsetenv("MINK_SLICE12_ENV")
            match os.Getenv("MINK_SLICE12_ENV") {
                None => {}
                Some(_) => { return 16 }
            }

            match os.Getwd() {
                Ok(wd) => {
                    if len(wd) == 0 { return 17 }
                }
                Err(_) => { return 18 }
            }

            root := filepath.Join(os.TempDir(), "mink_slice12_test_dir")
            _ = os.RemoveAll(root)
            sub := filepath.Join(root, "nested")
            match os.MkdirAll(sub) {
                Ok(_) => {}
                Err(_) => { return 19 }
            }
            if !os.Exists(sub) || !os.IsDir(sub) { return 20 }
            f1 := filepath.Join(sub, "hello.txt")
            match os.WriteFile(f1, "hello") {
                Ok(n) => {
                    if n != 5 { return 21 }
                }
                Err(_) => { return 22 }
            }
            match os.Stat(f1) {
                Ok(info) => {
                    if info.Name != "hello.txt" || info.Size != 5 || info.IsDir { return 23 }
                }
                Err(_) => { return 24 }
            }
            match os.ReadDir(sub) {
                Ok(entries) => {
                    if len(entries) != 1 || entries[0] != "hello.txt" { return 25 }
                }
                Err(_) => { return 26 }
            }

            visited := 0
            match filepath.Walk(root, fn(p string, info os.FileInfo) Result[int, string] {
                _ = p
                _ = info
                visited += 1
                return Ok(0)
            }) {
                Ok(_) => {}
                Err(_) => { return 27 }
            }
            // root + nested + hello.txt = 3
            if visited != 3 { return 28 }

            match os.RemoveAll(root) {
                Ok(_) => {}
                Err(_) => { return 29 }
            }
            if os.Exists(root) { return 30 }
            return 0
        }
    "#
    );
    assert_eq!(jit.call_i64("Check"), 0);
}

#[test]
fn exec_std_atomic_and_context() {
    let jit = jit!(
        r#"
        package main

        import "std/sync"
        import "std/sync/atomic"
        import "std/context"

        fn Check() int {
            // Hardware atomics across concurrent goroutines
            counter := atomic.NewInt64(0)
            wg := sync.NewWaitGroup()
            for g := 0; g < 8; g += 1 {
                wg.Add(1)
                go fn() {
                    for i := 0; i < 100; i += 1 {
                        _ = counter.Add(1)
                    }
                    wg.Done()
                }()
            }
            wg.Wait()
            if counter.Load() != i64(800) { return 1 }
            if !counter.CompareAndSwap(i64(800), i64(900)) { return 2 }
            if counter.Swap(i64(42)) != i64(900) || counter.Load() != i64(42) { return 3 }

            u := atomic.NewUint64(10)
            if u.Add(u64(5)) != u64(15) { return 4 }

            i32v := atomic.NewInt32(3)
            if i32v.Add(i32(4)) != i32(7) { return 5 }

            flag := atomic.NewBool(false)
            if !flag.CompareAndSwap(false, true) || !flag.Load() { return 6 }

            // Context: WithValue + WithCancel + parent-to-child propagation
            bg := context.Background()
            vctx := context.WithValue(bg, "req_id", "abc-123")
            match vctx.Value("req_id") {
                Some(v) => {
                    if v != "abc-123" { return 7 }
                }
                None => { return 8 }
            }

            parent, cancelParent := context.WithCancel(vctx)
            child, cancelChild := context.WithCancel(parent)
            defer cancelChild()
            match child.Value("req_id") {
                Some(v) => {
                    if v != "abc-123" { return 9 }
                }
                None => { return 10 }
            }
            cancelParent()
            <-child.Done()
            match child.Err() {
                Some(e) => {
                    if e != context.Canceled { return 11 }
                }
                None => { return 12 }
            }

            // Context: WithTimeout -> DeadlineExceeded
            tctx, cancelTimeout := context.WithTimeout(bg, 15)
            defer cancelTimeout()
            <-tctx.Done()
            match tctx.Err() {
                Some(e) => {
                    if e != context.DeadlineExceeded { return 13 }
                }
                None => { return 14 }
            }
            return 0
        }
    "#
    );
    assert_eq!(jit.call_i64("Check"), 0);
}

#[test]
fn exec_std_testing_and_aot() {
    let jit = jit!(
        r#"
        package main

        import "std/testing"

        fn Check() int {
            t := testing.NewT("TestDemo")
            if t.Name() != "TestDemo" || t.Failed() || t.Skipped() {
                return 1
            }

            ok1 := t.Run("pass", fn(st *testing.T) {
                st.Log("running")
                st.Logf("value=%s", "42")
                st.Assert(true, "must hold")
                st.AssertEq(2 + 2, 4)
                st.AssertEq("hi", "hi")
            })
            if !ok1 || t.Failed() {
                return 2
            }

            ok2 := t.Run("skip", fn(st *testing.T) {
                st.Skip("not applicable")
                st.Error("unreachable after Skip")
            })
            if !ok2 || t.Failed() {
                return 3
            }

            ok3 := t.Run("fatal", fn(st *testing.T) {
                st.Fatal("boom")
                st.Log("unreachable after Fatal")
            })
            if ok3 || !t.Failed() {
                return 4
            }
            return 0
        }
    "#
    );
    assert_eq!(jit.call_i64("Check"), 0);

    // Verify clean AOT object compilation linking against new math/atomic/os intrinsics.
    let obj = compile_aot_object!(
        r#"
        package main
        import "std/math"
        import "std/sync/atomic"
        fn Main() int {
            a := atomic.NewInt64(i64(math.Sqrt(16.0)))
            return int(a.Add(i64(2)))
        }
        "#
    );
    assert!(!obj.is_empty());
}
