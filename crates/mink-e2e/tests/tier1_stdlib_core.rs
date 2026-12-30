//! Tier 1 E2E Stdlib Core Suite (F28–F32 — 5 features × 5 tests = 25 tests).
//!
//! Every test is opaque-box, requirement-driven, parallel-safe, and runs strictly in-process
//! via Cranelift JIT (zero binary/process spawning, zero third-party library tests).

use std::sync::Mutex;

use mink_e2e::{TempDir, indoc, run_fn_with_args_stdout_i64, run_i64};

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
// F28: `std/bytes`, `std/bufio` & `std/io` upgrades (5 tests)
// ============================================================================

#[test]
fn tier1_f28_bytes_slice_search_compare_and_clone() {
    let src = indoc! {r#"
        package main

        import "std/bytes"

        fn Run() int {
            a := []byte("abc")
            a2 := []byte("abc")
            b := []byte("abd")
            short := []byte("ab")

            if !bytes.Equal(a, a2) { return 1 }
            if bytes.Equal(a, b) { return 2 }
            if bytes.Equal(a, short) { return 3 }

            if bytes.Compare(a, b) >= 0 { return 4 }
            if bytes.Compare(a, a2) != 0 { return 5 }
            if bytes.Compare(b, a) <= 0 { return 6 }
            if bytes.Compare(short, a) >= 0 { return 7 }

            hay := []byte("banana")
            if !bytes.Contains(hay, []byte("nan")) { return 8 }
            if bytes.Contains(hay, []byte("xyz")) { return 9 }
            if bytes.Index(hay, []byte("nan")) != 2 { return 10 }
            if bytes.Index(hay, []byte("zzz")) != -1 { return 11 }
            if bytes.IndexByte(hay, byte(110)) != 2 { return 12 }
            if bytes.IndexByte(hay, byte(122)) != -1 { return 13 }

            if !bytes.HasPrefix(hay, []byte("ban")) { return 14 }
            if bytes.HasPrefix(hay, []byte("nan")) { return 15 }
            if !bytes.HasSuffix(hay, []byte("ana")) { return 16 }
            if bytes.HasSuffix(hay, []byte("ban")) { return 17 }

            orig := []byte("mink-bytes")
            cloned := bytes.Clone(orig)
            if !bytes.Equal(orig, cloned) { return 18 }
            cloned[0] = byte(88)
            if string(orig) != "mink-bytes" { return 19 }
            if string(cloned) != "Xink-bytes" { return 20 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier1_f28_bytes_slice_split_join_transform() {
    let src = indoc! {r#"
        package main

        import "std/bytes"

        fn Run() int {
            parts := bytes.Split([]byte("alpha,beta,gamma"), []byte(","))
            if len(parts) != 3 { return 1 }
            if string(parts[0]) != "alpha" { return 2 }
            if string(parts[1]) != "beta" { return 3 }
            if string(parts[2]) != "gamma" { return 4 }

            joined := bytes.Join(parts, []byte("::"))
            if string(joined) != "alpha::beta::gamma" { return 5 }

            trimmed := bytes.TrimSpace([]byte("  \t\nhello mink \r\n "))
            if string(trimmed) != "hello mink" { return 6 }

            replaced := bytes.ReplaceAll([]byte("one-two-one"), []byte("one"), []byte("1"))
            if string(replaced) != "1-two-1" { return 7 }

            rep := bytes.Repeat([]byte("ab"), 3)
            if string(rep) != "ababab" { return 8 }

            up := bytes.ToUpper([]byte("Mink 28!"))
            if string(up) != "MINK 28!" { return 9 }

            low := bytes.ToLower([]byte("MiNk 28!"))
            if string(low) != "mink 28!" { return 10 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier1_f28_bytes_buffer_read_write_reset_and_grow() {
    let src = indoc! {r#"
        package main

        import "std/bytes"

        fn Run() int {
            b := bytes.NewBufferString("hi")
            b.Grow(64)

            match b.WriteString(" mink") {
                Ok(n) => {
                    if n != 5 { return 1 }
                }
                Err(_) => { return 2 }
            }
            match b.WriteByte(byte(33)) {
                Ok(_) => {}
                Err(_) => { return 3 }
            }
            match b.Write(" ok") {
                Ok(n) => {
                    if n != 3 { return 4 }
                }
                Err(_) => { return 5 }
            }

            if b.Len() != 11 { return 6 }
            if b.String() != "hi mink! ok" { return 7 }
            if string(b.Bytes()) != "hi mink! ok" { return 8 }

            match b.Read(3) {
                Ok(chunk) => {
                    if chunk != "hi " { return 9 }
                }
                Err(_) => { return 10 }
            }
            if b.Len() != 8 { return 11 }

            match b.ReadByte() {
                Ok(Some(ch)) => {
                    if ch != byte(109) { return 12 }
                }
                Ok(None) => { return 12 }
                Err(_) => { return 13 }
            }
            if b.Len() != 7 { return 14 }

            b.Reset()
            if b.Len() != 0 { return 15 }
            if b.String() != "" { return 16 }

            match b.WriteString("fresh") {
                Ok(n) => {
                    if n != 5 { return 17 }
                }
                Err(_) => { return 18 }
            }
            if b.String() != "fresh" { return 19 }

            b2 := bytes.NewBuffer([]byte("seed"))
            if b2.Len() != 4 { return 20 }
            if b2.String() != "seed" { return 21 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier1_f28_io_embedded_interfaces_and_copy() {
    let src = indoc! {r#"
        package main

        import (
            "std/bytes"
            "std/io"
        )

        type MemPipe struct {
            data string
            pos int
            closed bool
        }

        impl io.Reader for MemPipe {
            fn Read(*self, n int) Result[string, string] {
                if self.pos >= len(self.data) {
                    return Ok("")
                }
                end := self.pos + n
                if end > len(self.data) {
                    end = len(self.data)
                }
                out := self.data[self.pos:end]
                self.pos = end
                return Ok(out)
            }
        }

        impl io.Writer for MemPipe {
            fn Write(*self, data string) Result[int, string] {
                if self.closed {
                    return Err("closed")
                }
                self.data = self.data + data
                return Ok(len(data))
            }
        }

        impl io.Closer for MemPipe {
            fn Close(*self) Result[int, string] {
                self.closed = true
                return Ok(0)
            }
        }

        impl io.ReadWriter for MemPipe {}
        impl io.ReadCloser for MemPipe {}
        impl io.WriteCloser for MemPipe {}
        impl io.ReadWriteCloser for MemPipe {}

        impl io.ByteReader for MemPipe {
            fn ReadByte(*self) Result[Option[byte], string] {
                if self.pos >= len(self.data) {
                    return Ok(None)
                }
                raw := []byte(self.data)
                ch := raw[self.pos]
                self.pos += 1
                return Ok(Some(ch))
            }
        }

        impl io.ByteWriter for MemPipe {
            fn WriteByte(*self, b byte) Result[int, string] {
                if self.closed {
                    return Err("closed")
                }
                self.data = self.data + string([]byte{b})
                return Ok(1)
            }
        }

        fn WriteViaWC(wc io.WriteCloser, msg string) Result[int, string] {
            return io.WriteString(wc, msg)
        }

        fn ReadViaRC(rc io.ReadCloser) Result[string, string] {
            return io.ReadAll(rc)
        }

        fn PushByte(bw io.ByteWriter, b byte) Result[int, string] {
            return bw.WriteByte(b)
        }

        fn PullByte(br io.ByteReader) Result[Option[byte], string] {
            return br.ReadByte()
        }

        fn DrivePipe(rwc io.ReadWriteCloser) int {
            var rw io.ReadWriter = rwc
            var wc io.WriteCloser = rwc
            var rc io.ReadCloser = rwc
            var c io.Closer = rwc

            match io.WriteString(rw, "hel") {
                Ok(n) => {
                    if n != 3 { return 1 }
                }
                Err(_) => { return 2 }
            }
            match WriteViaWC(wc, "lo-") {
                Ok(n) => {
                    if n != 3 { return 3 }
                }
                Err(_) => { return 4 }
            }
            match ReadViaRC(rc) {
                Ok(got) => {
                    if got != "hello-" { return 5 }
                }
                Err(_) => { return 6 }
            }
            match c.Close() {
                Ok(_) => {}
                Err(_) => { return 7 }
            }
            return 0
        }

        fn Run() int {
            pipe := MemPipe{data: "", pos: 0, closed: false}
            rc := DrivePipe(&pipe)
            if rc != 0 { return rc }
            if !pipe.closed { return 8 }

            bp := MemPipe{data: "", pos: 0, closed: false}
            match PushByte(&bp, byte(88)) {
                Ok(_) => {}
                Err(_) => { return 9 }
            }
            match PullByte(&bp) {
                Ok(Some(ch)) => {
                    if ch != byte(88) { return 10 }
                }
                Ok(None) => { return 10 }
                Err(_) => { return 11 }
            }

            payload := string(bytes.Repeat([]byte("0123456789abcdef"), 160))
            if len(payload) != 2560 { return 12 }
            src := io.NewStringReader(payload)
            dst := bytes.NewBuffer([]byte{})
            match io.Copy(&dst, &src) {
                Ok(copied) => {
                    if copied != 2560 { return 13 }
                }
                Err(_) => { return 14 }
            }
            if dst.Len() != 2560 { return 15 }
            if dst.String() != payload { return 16 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier1_f28_bufio_reader_writer_and_scanner() {
    let src = indoc! {r#"
        package main

        import (
            "std/bufio"
            "std/io"
        )

        fn Run() int {
            sw := io.NewStringWriter()
            bw := bufio.NewWriter(&sw)

            match bw.WriteString("head:") {
                Ok(n) => {
                    if n != 5 { return 1 }
                }
                Err(_) => { return 2 }
            }
            match bw.WriteByte(byte(65)) {
                Ok(_) => {}
                Err(_) => { return 3 }
            }
            match bw.Write("-tail") {
                Ok(n) => {
                    if n != 5 { return 4 }
                }
                Err(_) => { return 5 }
            }

            if bw.Buffered() != 11 { return 6 }
            if sw.String() != "" { return 7 }

            match bw.Flush() {
                Ok(_) => {}
                Err(_) => { return 8 }
            }
            if bw.Buffered() != 0 { return 9 }
            if sw.String() != "head:A-tail" { return 10 }

            sr := io.NewStringReader("line1\nline2\nrest")
            br := bufio.NewReader(&sr)

            match br.Peek(5) {
                Ok(peeked) => {
                    if peeked != "line1" { return 11 }
                }
                Err(_) => { return 12 }
            }
            match br.ReadByte() {
                Ok(Some(ch)) => {
                    if ch != byte(108) { return 13 }
                }
                Ok(None) => { return 13 }
                Err(_) => { return 14 }
            }
            match br.ReadString(byte(10)) {
                Ok(Some(s)) => {
                    if s != "ine1\n" { return 15 }
                }
                Ok(None) => { return 15 }
                Err(_) => { return 16 }
            }
            match br.ReadBytes(byte(10)) {
                Ok(Some(bs)) => {
                    if string(bs) != "line2\n" { return 17 }
                }
                Ok(None) => { return 17 }
                Err(_) => { return 18 }
            }
            match br.Read(16) {
                Ok(rem) => {
                    if rem != "rest" { return 19 }
                }
                Err(_) => { return 20 }
            }

            lineSrc := io.NewStringReader("alpha\nbeta\r\ngamma\n")
            sc := bufio.NewScanner(&lineSrc)
            lines := []string{}
            for sc.Scan() {
                txt := sc.Text()
                if string(sc.Bytes()) != txt { return 21 }
                lines = append(lines, txt)
            }
            match sc.Err() {
                None => {}
                Some(_) => { return 22 }
            }
            if len(lines) != 3 { return 23 }
            if lines[0] != "alpha" || lines[1] != "beta" || lines[2] != "gamma" { return 24 }

            wordSrc := io.NewStringReader("  one   two\tthree\nfour  ")
            sc2 := bufio.NewScanner(&wordSrc)
            sc2.Split(bufio.SplitWords)
            words := []string{}
            for sc2.Scan() {
                words = append(words, sc2.Text())
            }
            match sc2.Err() {
                None => {}
                Some(_) => { return 25 }
            }
            if len(words) != 4 { return 26 }
            if words[0] != "one" || words[1] != "two" || words[2] != "three" || words[3] != "four" {
                return 27
            }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

// ============================================================================
// F29: `std/strconv` (5 tests)
// ============================================================================

#[test]
fn tier1_f29_atoi_and_itoa_roundtrip() {
    let src = indoc! {r#"
        package main

        import "std/strconv"

        fn Run() int {
            if strconv.Itoa(0) != "0" { return 1 }
            if strconv.Itoa(42) != "42" { return 2 }
            if strconv.Itoa(-1) != "-1" { return 3 }
            if strconv.Itoa(1234567890) != "1234567890" { return 4 }
            if strconv.Itoa(-987654321) != "-987654321" { return 5 }

            match strconv.Atoi("0") {
                Ok(v) => {
                    if v != 0 { return 6 }
                }
                Err(_) => { return 7 }
            }
            match strconv.Atoi("+77") {
                Ok(v) => {
                    if v != 77 { return 8 }
                }
                Err(_) => { return 9 }
            }
            match strconv.Atoi("-4096") {
                Ok(v) => {
                    if v != -4096 { return 10 }
                }
                Err(_) => { return 11 }
            }

            samples := []int{0, 1, -1, 10, -10, 999999, -999999, 1000000000000}
            for _, v := range samples {
                s := strconv.Itoa(v)
                match strconv.Atoi(s) {
                    Ok(back) => {
                        if back != v { return 12 }
                    }
                    Err(_) => { return 13 }
                }
            }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier1_f29_parse_and_format_int_bases() {
    let src = indoc! {r#"
        package main

        import "std/strconv"

        fn Run() int {
            if strconv.FormatInt(i64(255), 16) != "ff" { return 1 }
            if strconv.FormatInt(i64(-255), 16) != "-ff" { return 2 }
            if strconv.FormatInt(i64(42), 2) != "101010" { return 3 }
            if strconv.FormatInt(i64(493), 8) != "755" { return 4 }
            if strconv.FormatInt(i64(1295), 36) != "zz" { return 5 }
            if strconv.FormatInt(i64(0), 16) != "0" { return 6 }

            match strconv.ParseInt("ff", 16, 64) {
                Ok(v) => {
                    if v != i64(255) { return 7 }
                }
                Err(_) => { return 8 }
            }
            match strconv.ParseInt("DEADbeef", 16, 64) {
                Ok(v) => {
                    if v != i64(3735928559) { return 9 }
                }
                Err(_) => { return 10 }
            }
            match strconv.ParseInt("-101010", 2, 64) {
                Ok(v) => {
                    if v != i64(-42) { return 11 }
                }
                Err(_) => { return 12 }
            }
            match strconv.ParseInt("755", 8, 64) {
                Ok(v) => {
                    if v != i64(493) { return 13 }
                }
                Err(_) => { return 14 }
            }
            match strconv.ParseInt("zz", 36, 64) {
                Ok(v) => {
                    if v != i64(1295) { return 15 }
                }
                Err(_) => { return 16 }
            }
            match strconv.ParseInt("-zz", 36, 64) {
                Ok(v) => {
                    if v != i64(-1295) { return 17 }
                }
                Err(_) => { return 18 }
            }

            bases := []int{2, 8, 10, 16, 36}
            vals := []i64{i64(-1048576), i64(-37), i64(0), i64(19), i64(65537)}
            for _, b := range bases {
                for _, n := range vals {
                    encoded := strconv.FormatInt(n, b)
                    match strconv.ParseInt(encoded, b, 64) {
                        Ok(back) => {
                            if back != n { return 19 }
                        }
                        Err(_) => { return 20 }
                    }
                }
            }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier1_f29_parse_and_format_uint_bases() {
    let src = indoc! {r#"
        package main

        import "std/strconv"

        fn Run() int {
            var z u64 = 0
            var mid u64 = 65535
            var high u64 = 10000000000000000000
            var maxu u64 = 18446744073709551615

            if strconv.FormatUint(z, 10) != "0" { return 1 }
            if strconv.FormatUint(mid, 16) != "ffff" { return 2 }
            if strconv.FormatUint(mid, 2) != "1111111111111111" { return 3 }
            if strconv.FormatUint(maxu, 16) != "ffffffffffffffff" { return 4 }
            if strconv.FormatUint(maxu, 10) != "18446744073709551615" { return 5 }

            match strconv.ParseUint("18446744073709551615", 10, 64) {
                Ok(v) => {
                    if v != maxu { return 6 }
                }
                Err(_) => { return 7 }
            }
            match strconv.ParseUint("FFFFFFFFFFFFFFFF", 16, 64) {
                Ok(v) => {
                    if v != maxu { return 8 }
                }
                Err(_) => { return 9 }
            }
            match strconv.ParseUint("10000000000000000000", 10, 64) {
                Ok(v) => {
                    if v != high { return 10 }
                }
                Err(_) => { return 11 }
            }
            match strconv.ParseUint("777", 8, 64) {
                Ok(v) => {
                    if v != u64(511) { return 12 }
                }
                Err(_) => { return 13 }
            }
            match strconv.ParseUint("10110", 2, 64) {
                Ok(v) => {
                    if v != u64(22) { return 14 }
                }
                Err(_) => { return 15 }
            }

            bases := []int{2, 8, 10, 16}
            uvals := []u64{z, mid, high, maxu}
            for _, b := range bases {
                for _, u := range uvals {
                    encoded := strconv.FormatUint(u, b)
                    match strconv.ParseUint(encoded, b, 64) {
                        Ok(back) => {
                            if back != u { return 16 }
                        }
                        Err(_) => { return 17 }
                    }
                }
            }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier1_f29_parse_and_format_float() {
    let src = indoc! {r#"
        package main

        import "std/strconv"

        fn absF64(x f64) f64 {
            if x < 0.0 {
                return -x
            }
            return x
        }

        fn Run() int {
            match strconv.ParseFloat("0.0", 64) {
                Ok(v) => {
                    if v != 0.0 { return 1 }
                }
                Err(_) => { return 2 }
            }
            match strconv.ParseFloat("42", 64) {
                Ok(v) => {
                    if v != 42.0 { return 3 }
                }
                Err(_) => { return 4 }
            }
            match strconv.ParseFloat("-0.125", 64) {
                Ok(v) => {
                    if v != -0.125 { return 5 }
                }
                Err(_) => { return 6 }
            }
            match strconv.ParseFloat("3.14159", 64) {
                Ok(v) => {
                    if absF64(v - 3.14159) > 1e-9 { return 7 }
                }
                Err(_) => { return 8 }
            }
            match strconv.ParseFloat("1.5e3", 64) {
                Ok(v) => {
                    if v != 1500.0 { return 9 }
                }
                Err(_) => { return 10 }
            }
            match strconv.ParseFloat("-2.5e-2", 64) {
                Ok(v) => {
                    if absF64(v - (-0.025)) > 1e-12 { return 11 }
                }
                Err(_) => { return 12 }
            }

            if strconv.FormatFloat(3.14159, 2) != "3.14" { return 13 }
            if strconv.FormatFloat(-2.5, 3) != "-2.500" { return 14 }
            if strconv.FormatFloat(10.0, 0) != "10" { return 15 }
            if strconv.FormatFloat(0.0, 2) != "0.00" { return 16 }

            samples := []f64{0.1, -123.456, 1e-7, 3.141592653589793}
            for _, x := range samples {
                s := strconv.FormatFloat(x, -1)
                match strconv.ParseFloat(s, 64) {
                    Ok(back) => {
                        if absF64(back - x) > 1e-15 { return 17 }
                    }
                    Err(_) => { return 18 }
                }
            }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier1_f29_bool_and_quote_unquote_roundtrip() {
    let src = indoc! {r#"
        package main

        import "std/strconv"

        fn Run() int {
            if strconv.FormatBool(true) != "true" { return 1 }
            if strconv.FormatBool(false) != "false" { return 2 }

            trues := []string{"1", "t", "T", "true", "TRUE", "True"}
            for _, s := range trues {
                match strconv.ParseBool(s) {
                    Ok(v) => {
                        if !v { return 3 }
                    }
                    Err(_) => { return 4 }
                }
            }

            falses := []string{"0", "f", "F", "false", "FALSE", "False"}
            for _, s := range falses {
                match strconv.ParseBool(s) {
                    Ok(v) => {
                        if v { return 5 }
                    }
                    Err(_) => { return 6 }
                }
            }

            if strconv.Quote("") != "\"\"" { return 7 }
            if strconv.Quote("hello") != "\"hello\"" { return 8 }
            if strconv.Quote("a\"b\\c\nd\te") != "\"a\\\"b\\\\c\\nd\\te\"" { return 9 }

            samples := []string{
                "",
                "plain-ascii-123",
                "a\"b\\c\nd\te",
                "line1\r\nline2\tend",
                "quotes: \"mink\" and slash: \\",
            }
            for _, orig := range samples {
                q := strconv.Quote(orig)
                match strconv.Unquote(q) {
                    Ok(back) => {
                        if back != orig { return 10 }
                    }
                    Err(_) => { return 11 }
                }
            }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

// ============================================================================
// F30: `std/math` (5 tests)
// ============================================================================

#[test]
fn tier1_f30_math_constants_and_basic_ops() {
    let src = indoc! {r#"
        package main

        import "std/math"

        fn Run() int {
            if math.Abs(math.Pi - 3.141592653589793) > 1e-12 { return 1 }
            if math.Abs(math.E - 2.718281828459045) > 1e-12 { return 2 }
            if math.Abs(math.Sqrt2 * math.Sqrt2 - 2.0) > 1e-12 { return 3 }

            if math.MaxInt != 9223372036854775807 { return 4 }
            if math.MinInt != -9223372036854775807 - 1 { return 5 }
            if math.MaxInt + math.MinInt != -1 { return 6 }

            if math.MaxFloat64 <= 1.7e308 { return 7 }
            if math.SmallestNonzeroFloat64 <= 0.0 { return 8 }
            if math.SmallestNonzeroFloat64 >= 1e-300 { return 9 }

            if math.Abs(-42.5) != 42.5 { return 10 }
            if math.Abs(42.5) != 42.5 { return 11 }
            if math.Abs(0.0) != 0.0 { return 12 }

            if math.Min(3.5, -1.2) != -1.2 { return 13 }
            if math.Min(-5.0, -2.0) != -5.0 { return 14 }
            if math.Max(3.5, -1.2) != 3.5 { return 15 }
            if math.Max(-5.0, -2.0) != -2.0 { return 16 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier1_f30_math_rounding_and_mod() {
    let src = indoc! {r#"
        package main

        import "std/math"

        fn Run() int {
            if math.Floor(2.7) != 2.0 { return 1 }
            if math.Floor(-2.3) != -3.0 { return 2 }
            if math.Floor(3.0) != 3.0 { return 3 }

            if math.Ceil(2.3) != 3.0 { return 4 }
            if math.Ceil(-2.7) != -2.0 { return 5 }
            if math.Ceil(-3.0) != -3.0 { return 6 }

            if math.Trunc(2.9) != 2.0 { return 7 }
            if math.Trunc(-2.9) != -2.0 { return 8 }

            if math.Round(2.4) != 2.0 { return 9 }
            if math.Round(2.5) != 3.0 { return 10 }
            if math.Round(-2.4) != -2.0 { return 11 }
            if math.Round(-2.5) != -3.0 { return 12 }

            if math.Mod(7.5, 2.0) != 1.5 { return 13 }
            if math.Mod(-7.5, 2.0) != -1.5 { return 14 }
            if math.Mod(9.0, 3.0) != 0.0 { return 15 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier1_f30_math_roots_powers_exp_log_hypot() {
    let src = indoc! {r#"
        package main

        import "std/math"

        fn Run() int {
            if math.Sqrt(0.0) != 0.0 { return 1 }
            if math.Sqrt(9.0) != 3.0 { return 2 }
            if math.Abs(math.Sqrt(2.0) - math.Sqrt2) > 1e-12 { return 3 }

            if math.Abs(math.Cbrt(27.0) - 3.0) > 1e-12 { return 4 }
            if math.Abs(math.Cbrt(-27.0) - (-3.0)) > 1e-12 { return 5 }

            if math.Pow(2.0, 10.0) != 1024.0 { return 6 }
            if math.Pow(9.0, 0.5) != 3.0 { return 7 }
            if math.Pow(5.0, 0.0) != 1.0 { return 8 }

            if math.Exp(0.0) != 1.0 { return 9 }
            if math.Abs(math.Exp(1.0) - math.E) > 1e-12 { return 10 }
            if math.Abs(math.Log(math.E) - 1.0) > 1e-12 { return 11 }
            if math.Abs(math.Log(math.Exp(3.5)) - 3.5) > 1e-12 { return 12 }

            if math.Log2(1024.0) != 10.0 { return 13 }
            if math.Abs(math.Log10(1000.0) - 3.0) > 1e-12 { return 14 }

            if math.Hypot(3.0, 4.0) != 5.0 { return 15 }
            if math.Hypot(5.0, 12.0) != 13.0 { return 16 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier1_f30_math_trigonometry_and_inverse() {
    let src = indoc! {r#"
        package main

        import "std/math"

        fn approx(a f64, b f64, eps f64) bool {
            return math.Abs(a - b) <= eps
        }

        fn Run() int {
            if math.Sin(0.0) != 0.0 { return 1 }
            if math.Cos(0.0) != 1.0 { return 2 }
            if !approx(math.Sin(math.Pi / 2.0), 1.0, 1e-12) { return 3 }
            if !approx(math.Cos(math.Pi), -1.0, 1e-12) { return 4 }
            if !approx(math.Tan(math.Pi / 4.0), 1.0, 1e-12) { return 5 }

            s := math.Sin(0.7)
            c := math.Cos(0.7)
            if !approx(s * s + c * c, 1.0, 1e-12) { return 6 }

            if !approx(math.Asin(1.0), math.Pi / 2.0, 1e-12) { return 7 }
            if !approx(math.Acos(-1.0), math.Pi, 1e-12) { return 8 }
            if !approx(math.Atan(1.0), math.Pi / 4.0, 1e-12) { return 9 }

            if !approx(math.Atan2(1.0, 1.0), math.Pi / 4.0, 1e-12) { return 10 }
            if !approx(math.Atan2(1.0, -1.0), 3.0 * math.Pi / 4.0, 1e-12) { return 11 }
            if !approx(math.Atan2(-1.0, -1.0), -3.0 * math.Pi / 4.0, 1e-12) { return 12 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier1_f30_math_ieee754_specials_and_bits() {
    let src = indoc! {r#"
        package main

        import "std/math"

        fn Run() int {
            nan := math.NaN()
            if !math.IsNaN(nan) { return 1 }
            if math.IsNaN(1.0) { return 2 }
            if nan == nan { return 3 }

            pinf := math.Inf(1)
            ninf := math.Inf(-1)
            if !math.IsInf(pinf, 1) { return 4 }
            if math.IsInf(pinf, -1) { return 5 }
            if !math.IsInf(pinf, 0) { return 6 }
            if !math.IsInf(ninf, -1) { return 7 }
            if math.IsInf(ninf, 1) { return 8 }
            if !math.IsInf(ninf, 0) { return 9 }
            if math.IsInf(42.0, 0) { return 10 }
            if pinf <= 1.0e300 { return 11 }
            if ninf >= -1.0e300 { return 12 }

            if math.Float64bits(1.0) != u64(0x3FF0_0000_0000_0000) { return 13 }
            if math.Float64bits(-2.0) != u64(0xC000_0000_0000_0000) { return 14 }
            if math.Float64bits(pinf) != u64(0x7FF0_0000_0000_0000) { return 15 }
            if math.Float64frombits(u64(0x3FE0_0000_0000_0000)) != 0.5 { return 16 }

            var piBits u64 = 0x4009_21FB_5444_2D18
            piVal := math.Float64frombits(piBits)
            if math.Float64bits(piVal) != piBits { return 17 }
            if math.Abs(piVal - math.Pi) > 1e-15 { return 18 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

// ============================================================================
// F31: `std/sort` (5 tests)
// ============================================================================

#[test]
fn tier1_f31_sort_ints_float64s_and_strings() {
    let src = indoc! {r#"
        package main

        import "std/sort"

        fn Run() int {
            nums := []int{42, -7, 0, 19, -100, 19, 3}
            if sort.IsSorted(nums) { return 1 }
            sort.Ints(nums)
            if !sort.IsSorted(nums) { return 2 }
            wantInts := []int{-100, -7, 0, 3, 19, 19, 42}
            for i, w := range wantInts {
                if nums[i] != w { return 3 }
            }

            fs := []f64{3.5, -1.25, 0.0, 2.0, -10.5}
            if sort.IsSorted(fs) { return 4 }
            sort.Float64s(fs)
            if !sort.IsSorted(fs) { return 5 }
            wantFs := []f64{-10.5, -1.25, 0.0, 2.0, 3.5}
            for i, w := range wantFs {
                if fs[i] != w { return 6 }
            }

            ss := []string{"delta", "alpha", "charlie", "bravo", "alp"}
            if sort.IsSorted(ss) { return 7 }
            sort.Strings(ss)
            if !sort.IsSorted(ss) { return 8 }
            wantSs := []string{"alp", "alpha", "bravo", "charlie", "delta"}
            for i, w := range wantSs {
                if ss[i] != w { return 9 }
            }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier1_f31_sort_slice_custom_comparator() {
    let src = indoc! {r#"
        package main

        import "std/sort"

        type Item struct {
            Key int
            Name string
        }

        fn strLess(a string, b string) bool {
            n := len(a)
            if len(b) < n {
                n = len(b)
            }
            for k := 0; k < n; k += 1 {
                if a[k] != b[k] {
                    return a[k] < b[k]
                }
            }
            return len(a) < len(b)
        }

        fn Run() int {
            items := []Item{
                Item{Key: 30, Name: "delta"},
                Item{Key: 10, Name: "charlie"},
                Item{Key: 50, Name: "alpha"},
                Item{Key: 20, Name: "echo"},
                Item{Key: 40, Name: "bravo"},
            }

            sort.Slice(items, fn(i int, j int) bool {
                return items[i].Key < items[j].Key
            })
            wantAsc := []int{10, 20, 30, 40, 50}
            for i, k := range wantAsc {
                if items[i].Key != k { return 1 }
            }

            sort.Slice(items, fn(i int, j int) bool {
                return items[i].Key > items[j].Key
            })
            wantDesc := []int{50, 40, 30, 20, 10}
            for i, k := range wantDesc {
                if items[i].Key != k { return 2 }
            }

            sort.Slice(items, fn(i int, j int) bool {
                return strLess(items[i].Name, items[j].Name)
            })
            wantNames := []string{"alpha", "bravo", "charlie", "delta", "echo"}
            for i, name := range wantNames {
                if items[i].Name != name { return 3 }
            }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier1_f31_sort_slice_stable_preserves_equal_order() {
    let src = indoc! {r#"
        package main

        import "std/sort"

        type Record struct {
            Group int
            Seq int
        }

        fn Run() int {
            groups := []int{3, 1, 2, 1, 3, 2, 1, 2, 3, 1, 2, 3, 1, 3, 2}
            recs := []Record{}
            for i, g := range groups {
                recs = append(recs, Record{Group: g, Seq: i})
            }

            sort.SliceStable(recs, fn(i int, j int) bool {
                return recs[i].Group < recs[j].Group
            })

            if len(recs) != 15 { return 1 }
            wantGroups := []int{1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3}
            wantSeqs := []int{1, 3, 6, 9, 12, 2, 5, 7, 10, 14, 0, 4, 8, 11, 13}
            for i := 0; i < 15; i += 1 {
                if recs[i].Group != wantGroups[i] { return 2 }
                if recs[i].Seq != wantSeqs[i] { return 3 }
                if i > 0 && recs[i].Group == recs[i - 1].Group {
                    if recs[i].Seq <= recs[i - 1].Seq { return 4 }
                }
            }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier1_f31_sort_search_generic_ints_and_strings() {
    let src = indoc! {r#"
        package main

        import "std/sort"

        fn Run() int {
            nums := []int{10, 20, 20, 30, 50, 80}
            if sort.Search(len(nums), fn(i int) bool { return nums[i] >= 20 }) != 1 { return 1 }
            if sort.Search(len(nums), fn(i int) bool { return nums[i] >= 35 }) != 4 { return 2 }
            if sort.Search(len(nums), fn(i int) bool { return nums[i] >= 1 }) != 0 { return 3 }
            if sort.Search(len(nums), fn(i int) bool { return nums[i] >= 999 }) != 6 { return 4 }

            if sort.SearchInts(nums, 30) != 3 { return 5 }
            if sort.SearchInts(nums, 25) != 3 { return 6 }
            if sort.SearchInts(nums, 5) != 0 { return 7 }
            if sort.SearchInts(nums, 100) != 6 { return 8 }

            words := []string{"ant", "bat", "cat", "dog"}
            if sort.SearchStrings(words, "cat") != 2 { return 9 }
            if sort.SearchStrings(words, "car") != 2 { return 10 }
            if sort.SearchStrings(words, "aaa") != 0 { return 11 }
            if sort.SearchStrings(words, "zoo") != 4 { return 12 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier1_f31_sort_ord_interface_and_generic_sort() {
    let src = indoc! {r#"
        package main

        import "std/sort"

        type SemVer struct {
            Major int
            Minor int
            Patch int
        }

        impl sort.Ord for SemVer {
            fn Cmp(self, other SemVer) int {
                if self.Major < other.Major { return -1 }
                if self.Major > other.Major { return 1 }
                if self.Minor < other.Minor { return -1 }
                if self.Minor > other.Minor { return 1 }
                if self.Patch < other.Patch { return -1 }
                if self.Patch > other.Patch { return 1 }
                return 0
            }
        }

        fn Run() int {
            vs := []SemVer{
                SemVer{Major: 1, Minor: 10, Patch: 0},
                SemVer{Major: 0, Minor: 9, Patch: 9},
                SemVer{Major: 2, Minor: 0, Patch: 0},
                SemVer{Major: 1, Minor: 2, Patch: 3},
                SemVer{Major: 1, Minor: 0, Patch: 0},
                SemVer{Major: 1, Minor: 2, Patch: 0},
            }

            if sort.IsSorted(vs) { return 1 }
            sort.Sort(vs)
            if !sort.IsSorted(vs) { return 2 }

            want := []SemVer{
                SemVer{Major: 0, Minor: 9, Patch: 9},
                SemVer{Major: 1, Minor: 0, Patch: 0},
                SemVer{Major: 1, Minor: 2, Patch: 0},
                SemVer{Major: 1, Minor: 2, Patch: 3},
                SemVer{Major: 1, Minor: 10, Patch: 0},
                SemVer{Major: 2, Minor: 0, Patch: 0},
            }
            for i, w := range want {
                if vs[i].Major != w.Major || vs[i].Minor != w.Minor || vs[i].Patch != w.Patch {
                    return 3
                }
            }

            ints := []int{5, 1, 4, 2, 3}
            sort.Sort(ints)
            if !sort.IsSorted(ints) { return 4 }
            for i := 0; i < 5; i += 1 {
                if ints[i] != i + 1 { return 5 }
            }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

// ============================================================================
// F32: `std/path/filepath` & `std/os` upgrades (5 tests)
// ============================================================================

#[test]
fn tier1_f32_filepath_join_clean_base_dir_ext_isabs_split() {
    let src = indoc! {r#"
        package main

        import "std/path/filepath"

        fn Run() int {
            if filepath.Join("a", "b", "c") != "a/b/c" { return 1 }
            if filepath.Join("/a/", "b", "..", "c") != "/a/c" { return 2 }
            if filepath.Join("a", "", "b") != "a/b" { return 3 }

            if filepath.Clean("/a/b/../c/./d") != "/a/c/d" { return 4 }
            if filepath.Clean("a//b///c/") != "a/b/c" { return 5 }
            if filepath.Clean("") != "." { return 6 }
            if filepath.Clean("/") != "/" { return 7 }

            if filepath.Base("/a/b/file.mink") != "file.mink" { return 8 }
            if filepath.Base("/a/b/") != "b" { return 9 }
            if filepath.Base("/") != "/" { return 10 }

            if filepath.Dir("/a/b/file.mink") != "/a/b" { return 11 }
            if filepath.Dir("file.mink") != "." { return 12 }
            if filepath.Dir("/") != "/" { return 13 }

            if filepath.Ext("/a/b/archive.tar.gz") != ".gz" { return 14 }
            if filepath.Ext("main.mink") != ".mink" { return 15 }
            if filepath.Ext("README") != "" { return 16 }
            if filepath.Ext("/a.b/file") != "" { return 17 }

            if !filepath.IsAbs("/usr/local") { return 18 }
            if filepath.IsAbs("rel/path") { return 19 }

            d1, f1 := filepath.Split("/a/b/c.txt")
            if d1 != "/a/b/" || f1 != "c.txt" { return 20 }
            d2, f2 := filepath.Split("only.mink")
            if d2 != "" || f2 != "only.mink" { return 21 }
            d3, f3 := filepath.Split("/a/b/")
            if d3 != "/a/b/" || f3 != "" { return 22 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier1_f32_filepath_abs_rel_and_match() {
    let src = indoc! {r#"
        package main

        import (
            "std/os"
            "std/path/filepath"
        )

        fn Run() int {
            args := os.Args()
            if len(args) < 2 { return 1 }
            root := args[0]
            cwd := args[1]

            match filepath.Abs("sub/file.mink") {
                Ok(absPath) => {
                    if !filepath.IsAbs(absPath) { return 2 }
                    if absPath != filepath.Join(cwd, "sub/file.mink") { return 3 }
                }
                Err(_) => { return 4 }
            }

            unclean := filepath.Join(root, "x", "..", "y.mink")
            match filepath.Abs(unclean) {
                Ok(absClean) => {
                    if absClean != filepath.Join(root, "y.mink") { return 5 }
                }
                Err(_) => { return 6 }
            }

            match filepath.Rel("/a/b", "/a/b/c/d.mink") {
                Ok(r) => {
                    if r != "c/d.mink" { return 7 }
                }
                Err(_) => { return 8 }
            }
            match filepath.Rel("/a/b/c", "/a/d") {
                Ok(r) => {
                    if r != "../../d" { return 9 }
                }
                Err(_) => { return 10 }
            }
            match filepath.Rel("/a/b", "/a/b") {
                Ok(r) => {
                    if r != "." { return 11 }
                }
                Err(_) => { return 12 }
            }

            match filepath.Match("*.mink", "main.mink") {
                Ok(m) => {
                    if !m { return 13 }
                }
                Err(_) => { return 14 }
            }
            match filepath.Match("*.mink", "dir/main.mink") {
                Ok(m) => {
                    if m { return 15 }
                }
                Err(_) => { return 16 }
            }
            match filepath.Match("item_?.txt", "item_7.txt") {
                Ok(m) => {
                    if !m { return 17 }
                }
                Err(_) => { return 18 }
            }
            match filepath.Match("item_?.txt", "item_12.txt") {
                Ok(m) => {
                    if m { return 19 }
                }
                Err(_) => { return 20 }
            }
            match filepath.Match("pkg_[a-c].mink", "pkg_b.mink") {
                Ok(m) => {
                    if !m { return 21 }
                }
                Err(_) => { return 22 }
            }
            match filepath.Match("pkg_[a-c].mink", "pkg_z.mink") {
                Ok(m) => {
                    if m { return 23 }
                }
                Err(_) => { return 24 }
            }
            return 0
        }
    "#};

    with_env_fs_lock(|| {
        let dir = TempDir::new().expect("create temp dir");
        let root = dir.path().to_string_lossy().into_owned();
        let cwd = std::env::current_dir()
            .expect("read current_dir")
            .to_string_lossy()
            .into_owned();
        let (ret, stdout) = run_fn_with_args_stdout_i64(src, "Run", &[&root, &cwd]);
        assert_eq!(ret, 0);
        assert_eq!(stdout, "");
    });
}

#[test]
fn tier1_f32_os_mkdir_mkdirall_exists_isdir_stat() {
    let src = indoc! {r#"
        package main

        import (
            "std/os"
            "std/path/filepath"
        )

        fn Run() int {
            args := os.Args()
            if len(args) < 1 { return 1 }
            root := args[0]

            single := filepath.Join(root, "one")
            if os.Exists(single) { return 2 }
            if os.IsDir(single) { return 3 }
            match os.Mkdir(single) {
                Ok(_) => {}
                Err(_) => { return 4 }
            }
            if !os.Exists(single) { return 5 }
            if !os.IsDir(single) { return 6 }

            deep := filepath.Join(root, "a", "b", "c")
            match os.MkdirAll(deep) {
                Ok(_) => {}
                Err(_) => { return 7 }
            }
            match os.MkdirAll(deep) {
                Ok(_) => {}
                Err(_) => { return 8 }
            }
            if !os.Exists(deep) { return 9 }
            if !os.IsDir(deep) { return 10 }

            file := filepath.Join(deep, "note.txt")
            match os.WriteFile(file, "hello-mink-f32") {
                Ok(n) => {
                    if n != 14 { return 11 }
                }
                Err(_) => { return 12 }
            }
            if !os.Exists(file) { return 13 }
            if os.IsDir(file) { return 14 }

            match os.Stat(deep) {
                Ok(di) => {
                    if !di.IsDir || di.Name != "c" { return 15 }
                }
                Err(_) => { return 16 }
            }
            match os.Stat(file) {
                Ok(fi) => {
                    if fi.IsDir || fi.Size != 14 || fi.Name != "note.txt" { return 17 }
                }
                Err(_) => { return 18 }
            }

            match os.ReadFile(file) {
                Ok(body) => {
                    if body != "hello-mink-f32" { return 19 }
                }
                Err(_) => { return 20 }
            }
            match os.Remove(file) {
                Ok(_) => {}
                Err(_) => { return 21 }
            }
            if os.Exists(file) { return 22 }
            return 0
        }
    "#};

    with_env_fs_lock(|| {
        let dir = TempDir::new().expect("create temp dir");
        let root = dir.path().to_string_lossy().into_owned();
        let (ret, stdout) = run_fn_with_args_stdout_i64(src, "Run", &[&root]);
        assert_eq!(ret, 0);
        assert_eq!(stdout, "");
    });
}

#[test]
fn tier1_f32_os_readdir_and_filepath_walk() {
    let src = indoc! {r#"
        package main

        import (
            "std/os"
            "std/path/filepath"
        )

        fn Run() int {
            args := os.Args()
            if len(args) < 1 { return 1 }
            root := args[0]

            sub1Deep := filepath.Join(root, "sub1", "deep")
            sub2 := filepath.Join(root, "sub2")
            match os.MkdirAll(sub1Deep) {
                Ok(_) => {}
                Err(_) => { return 2 }
            }
            match os.MkdirAll(sub2) {
                Ok(_) => {}
                Err(_) => { return 3 }
            }

            match os.WriteFile(filepath.Join(root, "alpha.txt"), "12345") {
                Ok(_) => {}
                Err(_) => { return 4 }
            }
            match os.WriteFile(filepath.Join(root, "sub1", "beta.mink"), "0123456789") {
                Ok(_) => {}
                Err(_) => { return 5 }
            }
            match os.WriteFile(filepath.Join(sub1Deep, "gamma.mink"), "abcdefg") {
                Ok(_) => {}
                Err(_) => { return 6 }
            }
            match os.WriteFile(filepath.Join(sub2, "delta.txt"), "xyz") {
                Ok(_) => {}
                Err(_) => { return 7 }
            }

            match os.ReadDir(root) {
                Ok(entries) => {
                    if len(entries) != 3 { return 8 }
                    sawAlpha := false
                    sawSub1 := false
                    sawSub2 := false
                    for _, name := range entries {
                        if name == "alpha.txt" { sawAlpha = true }
                        if name == "sub1" { sawSub1 = true }
                        if name == "sub2" { sawSub2 = true }
                    }
                    if !sawAlpha || !sawSub1 || !sawSub2 { return 9 }
                }
                Err(_) => { return 10 }
            }

            dirCount := 0
            fileCount := 0
            minkCount := 0
            totalBytes := 0
            sawBeta := false
            sawGamma := false

            match filepath.Walk(root, fn(p string, info os.FileInfo) Result[int, string] {
                if info.IsDir {
                    dirCount += 1
                } else {
                    fileCount += 1
                    totalBytes += info.Size
                    if filepath.Ext(p) == ".mink" {
                        minkCount += 1
                        base := filepath.Base(p)
                        if base == "beta.mink" { sawBeta = true }
                        if base == "gamma.mink" { sawGamma = true }
                    }
                }
                return Ok(0)
            }) {
                Ok(_) => {}
                Err(_) => { return 11 }
            }

            if dirCount != 4 { return 12 }
            if fileCount != 4 { return 13 }
            if minkCount != 2 { return 14 }
            if totalBytes != 25 { return 15 }
            if !sawBeta || !sawGamma { return 16 }
            return 0
        }
    "#};

    with_env_fs_lock(|| {
        let dir = TempDir::new().expect("create temp dir");
        let root = dir.path().to_string_lossy().into_owned();
        let (ret, stdout) = run_fn_with_args_stdout_i64(src, "Run", &[&root]);
        assert_eq!(ret, 0);
        assert_eq!(stdout, "");
    });
}

#[test]
fn tier1_f32_os_getwd_tempdir_and_setenv() {
    let src = indoc! {r#"
        package main

        import (
            "std/os"
            "std/path/filepath"
        )

        fn Run() int {
            args := os.Args()
            if len(args) < 1 { return 1 }
            expectedCwd := args[0]

            match os.Getwd() {
                Ok(wd) => {
                    if wd != expectedCwd { return 2 }
                    if !filepath.IsAbs(wd) { return 3 }
                    if !os.IsDir(wd) { return 4 }
                }
                Err(_) => { return 5 }
            }

            td := os.TempDir()
            if len(td) == 0 { return 6 }
            if !os.Exists(td) { return 7 }
            if !os.IsDir(td) { return 8 }

            key := "MINK_E2E_TIER1_F32_ENV_KEY"
            match os.Setenv(key, "mink-alpha") {
                Ok(_) => {}
                Err(_) => { return 9 }
            }
            match os.Getenv(key) {
                Some(v) => {
                    if v != "mink-alpha" { return 10 }
                }
                None => { return 11 }
            }

            match os.Setenv(key, "mink-beta") {
                Ok(_) => {}
                Err(_) => { return 12 }
            }
            match os.Getenv(key) {
                Some(v) => {
                    if v != "mink-beta" { return 13 }
                }
                None => { return 14 }
            }

            match os.Setenv(key, "") {
                Ok(_) => {}
                Err(_) => { return 15 }
            }
            match os.Getenv(key) {
                Some(v) => {
                    if v != "" { return 16 }
                }
                None => { return 17 }
            }

            match os.Getenv("__MINK_E2E_TIER1_F32_NEVER_SET__") {
                None => {}
                Some(_) => { return 18 }
            }
            return 0
        }
    "#};

    with_env_fs_lock(|| {
        let cwd = std::env::current_dir()
            .expect("read current_dir")
            .to_string_lossy()
            .into_owned();
        let (ret, stdout) = run_fn_with_args_stdout_i64(src, "Run", &[&cwd]);
        assert_eq!(ret, 0);
        assert_eq!(stdout, "");
    });
}
