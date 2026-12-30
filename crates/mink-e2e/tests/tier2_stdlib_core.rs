//! Tier 2 E2E Stdlib Core Suite — Boundary, Corner & Error Cases
//! (F28–F32 — 5 features × 5 tests = 25 tests).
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
fn tier2_f28_bytes_buffer_empty_eof_and_zero_reads() {
    let src = indoc! {r#"
        package main

        import (
            "std/bytes"
            "std/io"
        )

        fn Run() int {
            b := bytes.NewBuffer([]byte{})
            if b.Len() != 0 { return 1 }
            if b.String() != "" { return 2 }
            if len(b.Bytes()) != 0 { return 3 }

            match b.Read(16) {
                Ok(s) => {
                    if s != "" { return 4 }
                }
                Err(_) => { return 5 }
            }
            match b.Read(0) {
                Ok(s) => {
                    if s != "" { return 6 }
                }
                Err(_) => { return 7 }
            }
            match b.ReadByte() {
                Ok(None) => {}
                Ok(Some(_)) => { return 8 }
                Err(_) => { return 9 }
            }
            match io.ReadAll(&b) {
                Ok(all) => {
                    if all != "" { return 10 }
                }
                Err(_) => { return 11 }
            }

            b2 := bytes.NewBufferString("xy")
            match b2.Read(0) {
                Ok(s) => {
                    if s != "" || b2.Len() != 2 { return 12 }
                }
                Err(_) => { return 13 }
            }
            match b2.Read(100) {
                Ok(s) => {
                    if s != "xy" || b2.Len() != 0 { return 14 }
                }
                Err(_) => { return 15 }
            }
            match b2.Read(1) {
                Ok(s) => {
                    if s != "" { return 16 }
                }
                Err(_) => { return 16 }
            }
            match b2.ReadByte() {
                Ok(None) => {}
                Ok(Some(_)) => { return 17 }
                Err(_) => { return 17 }
            }

            match b2.WriteString("") {
                Ok(n) => {
                    if n != 0 || b2.Len() != 0 { return 18 }
                }
                Err(_) => { return 18 }
            }
            match b2.WriteString("z") {
                Ok(n) => {
                    if n != 1 { return 19 }
                }
                Err(_) => { return 19 }
            }
            b2.Reset()
            if b2.Len() != 0 { return 19 }
            match b2.Read(4) {
                Ok(s) => {
                    if s != "" { return 19 }
                }
                Err(_) => { return 19 }
            }
            match b2.ReadByte() {
                Ok(None) => {}
                Ok(Some(_)) => { return 19 }
                Err(_) => { return 19 }
            }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier2_f28_bytes_replace_empty_old_nomatch_overlapping_and_corners() {
    let src = indoc! {r#"
        package main

        import "std/bytes"

        fn Run() int {
            if string(bytes.Replace([]byte("abc"), []byte{}, []byte("X"), 0)) != "abc" { return 1 }
            if string(bytes.Replace([]byte{}, []byte{}, []byte("X"), 0)) != "" { return 2 }
            if string(bytes.ReplaceAll([]byte{}, []byte("a"), []byte("b"))) != "" { return 3 }

            if string(bytes.ReplaceAll([]byte("hello"), []byte("zzz"), []byte("!"))) != "hello" {
                return 4
            }

            if string(bytes.ReplaceAll([]byte("aaaa"), []byte("aa"), []byte("b"))) != "bb" { return 5 }
            if string(bytes.ReplaceAll([]byte("aaaaa"), []byte("aa"), []byte("b"))) != "bba" {
                return 6
            }
            if string(bytes.ReplaceAll([]byte("ababa"), []byte("aba"), []byte("X"))) != "Xba" {
                return 7
            }

            if string(bytes.ReplaceAll([]byte("a--b--c"), []byte("--"), []byte{})) != "abc" {
                return 8
            }
            if string(bytes.ReplaceAll([]byte("x,y"), []byte(","), []byte("<==>"))) != "x<==>y" {
                return 9
            }

            if !bytes.Equal([]byte{}, []byte{}) { return 10 }
            if bytes.Compare([]byte{}, []byte{}) != 0 { return 11 }
            if bytes.Compare([]byte{}, []byte("a")) >= 0 { return 12 }
            if bytes.Compare([]byte("a"), []byte{}) <= 0 { return 13 }

            if !bytes.Contains([]byte("abc"), []byte{}) { return 14 }
            if bytes.Contains([]byte{}, []byte("a")) { return 15 }
            if bytes.Index([]byte("abc"), []byte{}) != 0 { return 16 }
            if bytes.Index([]byte("ab"), []byte("abc")) != -1 { return 17 }
            if bytes.IndexByte([]byte{}, byte(97)) != -1 { return 18 }

            if !bytes.HasPrefix([]byte("abc"), []byte{}) ||
                !bytes.HasSuffix([]byte("abc"), []byte{}) ||
                bytes.HasPrefix([]byte("a"), []byte("ab")) ||
                bytes.HasSuffix([]byte("a"), []byte("ab")) {
                return 19
            }

            if len(bytes.Repeat([]byte("ab"), 0)) != 0 || len(bytes.Repeat([]byte{}, 5)) != 0 {
                return 20
            }
            if len(bytes.Join([][]byte{}, []byte(","))) != 0 ||
                string(bytes.Join([][]byte{[]byte("solo")}, []byte(","))) != "solo" {
                return 21
            }

            p1 := bytes.Split([]byte("a,,b"), []byte(","))
            if len(p1) != 3 || string(p1[0]) != "a" || string(p1[1]) != "" || string(p1[2]) != "b" {
                return 22
            }
            p2 := bytes.Split([]byte{}, []byte(","))
            if len(p2) != 1 || len(p2[0]) != 0 { return 23 }

            if len(bytes.TrimSpace([]byte("  \t\r\n  "))) != 0 || len(bytes.Clone([]byte{})) != 0 {
                return 24
            }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier2_f28_bufio_reader_partial_chunks_eof_and_missing_delim() {
    let src = indoc! {r#"
        package main

        import (
            "std/bufio"
            "std/io"
        )

        type ChunkReader struct {
            data string
            pos int
            step int
        }

        impl io.Reader for ChunkReader {
            fn Read(*self, n int) Result[string, string] {
                if n <= 0 || self.pos >= len(self.data) {
                    return Ok("")
                }
                take := n
                if take > self.step {
                    take = self.step
                }
                end := self.pos + take
                if end > len(self.data) {
                    end = len(self.data)
                }
                out := self.data[self.pos:end]
                self.pos = end
                return Ok(out)
            }
        }

        type FailReader struct {
            msg string
        }

        impl io.Reader for FailReader {
            fn Read(*self, n int) Result[string, string] {
                if n < 0 {
                    return Err("negative")
                }
                return Err(self.msg)
            }
        }

        fn Run() int {
            cr := ChunkReader{data: "hello,world", pos: 0, step: 2}
            br := bufio.NewReader(&cr)

            match br.ReadString(byte(44)) {
                Ok(Some(s)) => {
                    if s != "hello," { return 1 }
                }
                Ok(None) => { return 1 }
                Err(_) => { return 2 }
            }
            match br.Peek(3) {
                Ok(p) => {
                    if p != "wor" { return 3 }
                }
                Err(_) => { return 4 }
            }
            match br.Peek(0) {
                Ok(p) => {
                    if p != "" { return 5 }
                }
                Err(_) => { return 6 }
            }
            match br.Read(2) {
                Ok(s) => {
                    if s != "wo" { return 7 }
                }
                Err(_) => { return 8 }
            }
            match br.Peek(10) {
                Ok(p) => {
                    if p != "rld" { return 9 }
                }
                Err(_) => { return 9 }
            }
            match br.ReadString(byte(10)) {
                Ok(Some(s)) => {
                    if s != "rld" { return 10 }
                }
                Ok(None) => { return 10 }
                Err(_) => { return 10 }
            }

            sr2 := io.NewStringReader("no-delim-here")
            br2 := bufio.NewReader(&sr2)
            match br2.ReadBytes(byte(10)) {
                Ok(Some(bs)) => {
                    if string(bs) != "no-delim-here" { return 11 }
                }
                Ok(None) => { return 11 }
                Err(_) => { return 11 }
            }

            srEmpty := io.NewStringReader("")
            brEmpty := bufio.NewReader(&srEmpty)
            match brEmpty.Read(8) {
                Ok(s) => {
                    if s != "" { return 12 }
                }
                Err(_) => { return 13 }
            }
            match brEmpty.ReadByte() {
                Ok(None) => {}
                Ok(Some(_)) => { return 14 }
                Err(_) => { return 14 }
            }
            match brEmpty.ReadString(byte(10)) {
                Ok(None) => {}
                Ok(Some(_)) => { return 15 }
                Err(_) => { return 15 }
            }
            match brEmpty.ReadBytes(byte(10)) {
                Ok(None) => {}
                Ok(Some(_)) => { return 16 }
                Err(_) => { return 16 }
            }
            match brEmpty.Peek(1) {
                Ok(p) => {
                    if p != "" { return 17 }
                }
                Err(_) => { return 17 }
            }

            fr := FailReader{msg: "disk-io-err"}
            brFail := bufio.NewReader(&fr)
            match brFail.Read(8) {
                Ok(_) => { return 18 }
                Err(_) => {}
            }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier2_f28_bufio_writer_auto_flush_empty_flush_and_error() {
    let src = indoc! {r#"
        package main

        import (
            "std/bufio"
            "std/bytes"
            "std/io"
        )

        type CountingWriter struct {
            buf string
            writes int
        }

        impl io.Writer for CountingWriter {
            fn Write(*self, data string) Result[int, string] {
                self.writes += 1
                self.buf = self.buf + data
                return Ok(len(data))
            }
        }

        type FailWriter struct {
            msg string
        }

        impl io.Writer for FailWriter {
            fn Write(*self, data string) Result[int, string] {
                if len(data) == 0 {
                    return Ok(0)
                }
                return Err(self.msg)
            }
        }

        fn Run() int {
            cw := CountingWriter{buf: "", writes: 0}
            bw := bufio.NewWriter(&cw)
            if bw.Buffered() != 0 { return 1 }

            match bw.Flush() {
                Ok(_) => {}
                Err(_) => { return 2 }
            }
            if bw.Buffered() != 0 || len(cw.buf) != 0 { return 3 }

            match bw.Write("") {
                Ok(n) => {
                    if n != 0 { return 4 }
                }
                Err(_) => { return 4 }
            }
            match bw.WriteString("") {
                Ok(n) => {
                    if n != 0 { return 5 }
                }
                Err(_) => { return 5 }
            }
            if bw.Buffered() != 0 { return 6 }

            chunk := string(bytes.Repeat([]byte("0123456789abcdef"), 4))
            for i := 0; i < 256; i += 1 {
                match bw.WriteString(chunk) {
                    Ok(n) => {
                        if n != 64 { return 7 }
                    }
                    Err(_) => { return 8 }
                }
            }

            if cw.writes <= 0 { return 9 }
            if len(cw.buf) <= 0 { return 10 }
            if len(cw.buf) + bw.Buffered() != 16384 { return 11 }

            match bw.Flush() {
                Ok(_) => {}
                Err(_) => { return 12 }
            }
            if bw.Buffered() != 0 { return 13 }
            if len(cw.buf) != 16384 { return 14 }
            if cw.buf != string(bytes.Repeat([]byte(chunk), 256)) { return 15 }

            match bw.Flush() {
                Ok(_) => {}
                Err(_) => { return 16 }
            }
            if len(cw.buf) != 16384 { return 16 }

            fw := FailWriter{msg: "broken-pipe"}
            bwFail := bufio.NewWriter(&fw)
            match bwFail.WriteString("hello") {
                Ok(n) => {
                    if n != 5 { return 17 }
                }
                Err(_) => { return 17 }
            }
            match bwFail.Flush() {
                Ok(_) => { return 18 }
                Err(msg) => {
                    if len(msg) == 0 { return 18 }
                }
            }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier2_f28_bufio_scanner_empty_no_trailing_nl_err_and_io_copy_empty() {
    let src = indoc! {r#"
        package main

        import (
            "std/bufio"
            "std/bytes"
            "std/io"
        )

        type ErrReader struct {
            msg string
        }

        impl io.Reader for ErrReader {
            fn Read(*self, n int) Result[string, string] {
                if n < 0 {
                    return Err("neg")
                }
                return Err(self.msg)
            }
        }

        type ErrWriter struct {
            msg string
        }

        impl io.Writer for ErrWriter {
            fn Write(*self, data string) Result[int, string] {
                if len(data) < 0 {
                    return Ok(0)
                }
                return Err(self.msg)
            }
        }

        fn Run() int {
            sr0 := io.NewStringReader("")
            sc0 := bufio.NewScanner(&sr0)
            if sc0.Scan() { return 1 }
            match sc0.Err() {
                None => {}
                Some(_) => { return 2 }
            }

            sr1 := io.NewStringReader("single-line-no-nl")
            sc1 := bufio.NewScanner(&sr1)
            if !sc1.Scan() { return 3 }
            if sc1.Text() != "single-line-no-nl" { return 4 }
            if string(sc1.Bytes()) != "single-line-no-nl" { return 5 }
            if sc1.Scan() { return 6 }
            match sc1.Err() {
                None => {}
                Some(_) => { return 7 }
            }

            sr2 := io.NewStringReader("first\nsecond\nlast")
            sc2 := bufio.NewScanner(&sr2)
            lines := []string{}
            for sc2.Scan() {
                lines = append(lines, sc2.Text())
            }
            if len(lines) != 3 { return 8 }
            if lines[0] != "first" || lines[1] != "second" || lines[2] != "last" { return 9 }
            match sc2.Err() {
                None => {}
                Some(_) => { return 10 }
            }

            srBlank := io.NewStringReader("\n\nx")
            scBlank := bufio.NewScanner(&srBlank)
            blanks := []string{}
            for scBlank.Scan() {
                blanks = append(blanks, scBlank.Text())
            }
            if len(blanks) != 3 { return 11 }
            if blanks[0] != "" || blanks[1] != "" || blanks[2] != "x" { return 12 }
            match scBlank.Err() {
                None => {}
                Some(_) => { return 13 }
            }

            srWs := io.NewStringReader("   \t\r\n  ")
            scWs := bufio.NewScanner(&srWs)
            scWs.Split(bufio.SplitWords)
            if scWs.Scan() { return 14 }
            match scWs.Err() {
                None => {}
                Some(_) => { return 15 }
            }

            er := ErrReader{msg: "stream-fault"}
            scErr := bufio.NewScanner(&er)
            if scErr.Scan() { return 16 }
            match scErr.Err() {
                Some(msg) => {
                    if len(msg) == 0 { return 17 }
                }
                None => { return 18 }
            }

            emptySrc := io.NewStringReader("")
            dst := bytes.NewBuffer([]byte{})
            match io.Copy(&dst, &emptySrc) {
                Ok(n) => {
                    if n != 0 || dst.Len() != 0 { return 19 }
                }
                Err(_) => { return 19 }
            }

            er2 := ErrReader{msg: "copy-read-err"}
            match io.Copy(&dst, &er2) {
                Ok(_) => { return 20 }
                Err(_) => {}
            }

            nonEmpty := io.NewStringReader("payload")
            ew := ErrWriter{msg: "copy-write-err"}
            match io.Copy(&ew, &nonEmpty) {
                Ok(_) => { return 21 }
                Err(_) => {}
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
fn tier2_f29_atoi_invalid_overflow_and_i64_endpoints() {
    let src = indoc! {r#"
        package main

        import "std/strconv"

        fn Run() int {
            bad := []string{
                "",
                "abc",
                "12abc",
                " 42",
                "42 ",
                "+",
                "-",
                "--1",
                "+-1",
                "1.5",
                "0x10",
            }
            for _, s := range bad {
                match strconv.Atoi(s) {
                    Ok(_) => { return 1 }
                    Err(msg) => {
                        if len(msg) == 0 { return 2 }
                    }
                }
            }

            overflows := []string{
                "9223372036854775808",
                "-9223372036854775809",
                "99999999999999999999999999",
                "-99999999999999999999999999",
            }
            for _, s := range overflows {
                match strconv.Atoi(s) {
                    Ok(_) => { return 3 }
                    Err(_) => {}
                }
            }

            maxI := 9223372036854775807
            minI := -9223372036854775807 - 1

            match strconv.Atoi("9223372036854775807") {
                Ok(v) => {
                    if v != maxI { return 4 }
                }
                Err(_) => { return 5 }
            }
            match strconv.Atoi("-9223372036854775808") {
                Ok(v) => {
                    if v != minI { return 6 }
                }
                Err(_) => { return 7 }
            }
            if strconv.Itoa(maxI) != "9223372036854775807" { return 8 }
            if strconv.Itoa(minI) != "-9223372036854775808" { return 9 }

            match strconv.Atoi("-0") {
                Ok(v) => {
                    if v != 0 { return 10 }
                }
                Err(_) => { return 11 }
            }
            match strconv.Atoi("+0") {
                Ok(v) => {
                    if v != 0 { return 12 }
                }
                Err(_) => { return 13 }
            }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier2_f29_parse_format_int_uint_bad_radix_neg_uint_and_extremes() {
    let src = indoc! {r#"
        package main

        import "std/strconv"

        fn Run() int {
            badBases := []int{1, 37, -1, 64}
            for _, b := range badBases {
                match strconv.ParseInt("10", b, 64) {
                    Ok(_) => { return 1 }
                    Err(_) => {}
                }
                match strconv.ParseUint("10", b, 64) {
                    Ok(_) => { return 2 }
                    Err(_) => {}
                }
            }

            match strconv.ParseInt("2", 2, 64) {
                Ok(_) => { return 3 }
                Err(_) => {}
            }
            match strconv.ParseInt("8", 8, 64) {
                Ok(_) => { return 4 }
                Err(_) => {}
            }
            match strconv.ParseInt("g", 16, 64) {
                Ok(_) => { return 5 }
                Err(_) => {}
            }
            match strconv.ParseInt("", 10, 64) {
                Ok(_) => { return 6 }
                Err(_) => {}
            }
            match strconv.ParseUint("2", 2, 64) {
                Ok(_) => { return 7 }
                Err(_) => {}
            }
            match strconv.ParseUint("g", 16, 64) {
                Ok(_) => { return 8 }
                Err(_) => {}
            }
            match strconv.ParseUint("", 10, 64) {
                Ok(_) => { return 9 }
                Err(_) => {}
            }

            match strconv.ParseUint("-1", 10, 64) {
                Ok(_) => { return 10 }
                Err(_) => {}
            }
            match strconv.ParseUint("-0", 10, 64) {
                Ok(_) => { return 11 }
                Err(_) => {}
            }
            match strconv.ParseUint("-ff", 16, 64) {
                Ok(_) => { return 12 }
                Err(_) => {}
            }

            match strconv.ParseInt("8000000000000000", 16, 64) {
                Ok(_) => { return 13 }
                Err(_) => {}
            }
            match strconv.ParseInt("-8000000000000001", 16, 64) {
                Ok(_) => { return 14 }
                Err(_) => {}
            }
            match strconv.ParseUint("18446744073709551616", 10, 64) {
                Ok(_) => { return 15 }
                Err(_) => {}
            }
            match strconv.ParseUint("10000000000000000", 16, 64) {
                Ok(_) => { return 16 }
                Err(_) => {}
            }

            var minI i64 = -9223372036854775807 - 1
            var maxI i64 = 9223372036854775807
            if strconv.FormatInt(minI, 10) != "-9223372036854775808" ||
                strconv.FormatInt(minI, 16) != "-8000000000000000" ||
                strconv.FormatInt(minI, 2) != "-1000000000000000000000000000000000000000000000000000000000000000" {
                return 17
            }

            bases := []int{2, 8, 10, 16, 36}
            for _, b := range bases {
                match strconv.ParseInt(strconv.FormatInt(minI, b), b, 64) {
                    Ok(v) => {
                        if v != minI { return 18 }
                    }
                    Err(_) => { return 18 }
                }
                match strconv.ParseInt(strconv.FormatInt(maxI, b), b, 64) {
                    Ok(v) => {
                        if v != maxI { return 19 }
                    }
                    Err(_) => { return 19 }
                }
            }

            var maxU u64 = 18446744073709551615
            var zeroU u64 = 0
            if strconv.FormatUint(maxU, 8) != "1777777777777777777777" ||
                strconv.FormatUint(maxU, 2) != "1111111111111111111111111111111111111111111111111111111111111111" {
                return 20
            }
            for _, b := range bases {
                match strconv.ParseUint(strconv.FormatUint(maxU, b), b, 64) {
                    Ok(v) => {
                        if v != maxU { return 21 }
                    }
                    Err(_) => { return 21 }
                }
                match strconv.ParseUint(strconv.FormatUint(zeroU, b), b, 64) {
                    Ok(v) => {
                        if v != zeroU { return 22 }
                    }
                    Err(_) => { return 22 }
                }
            }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier2_f29_parse_format_float_invalid_prec_and_neg_zero() {
    let src = indoc! {r#"
        package main

        import "std/strconv"

        fn Run() int {
            bad := []string{
                "",
                "xyz",
                "1.2.3",
                "--1.0",
                "1e",
                "1e+",
                " 1.0",
                "1.0 ",
                ".",
            }
            for _, s := range bad {
                match strconv.ParseFloat(s, 64) {
                    Ok(_) => { return 1 }
                    Err(_) => {}
                }
            }

            match strconv.ParseFloat("+0.0", 64) {
                Ok(v) => {
                    if v != 0.0 { return 2 }
                }
                Err(_) => { return 3 }
            }
            match strconv.ParseFloat("-0.0", 64) {
                Ok(v) => {
                    if v != 0.0 || 1.0 / v >= 0.0 { return 4 }
                }
                Err(_) => { return 5 }
            }
            match strconv.ParseFloat("+3.25e+2", 64) {
                Ok(v) => {
                    if v != 325.0 { return 6 }
                }
                Err(_) => { return 7 }
            }
            match strconv.ParseFloat("-1e-300", 64) {
                Ok(v) => {
                    if v >= 0.0 || v <= -2e-300 { return 8 }
                }
                Err(_) => { return 9 }
            }

            if strconv.FormatFloat(0.0, 0) != "0" { return 10 }
            if strconv.FormatFloat(-0.0, 0) != "-0" { return 11 }
            if strconv.FormatFloat(-0.0, 2) != "-0.00" { return 12 }
            if strconv.FormatFloat(-123.7, 0) != "-124" { return 13 }
            if strconv.FormatFloat(9.999, 2) != "10.00" ||
                strconv.FormatFloat(-9.999, 2) != "-10.00" {
                return 14
            }

            sNegZero := strconv.FormatFloat(-0.0, -1)
            if sNegZero != "-0" && sNegZero != "-0.0" { return 15 }
            match strconv.ParseFloat(sNegZero, 64) {
                Ok(back) => {
                    if back != 0.0 || 1.0 / back >= 0.0 { return 16 }
                }
                Err(_) => { return 17 }
            }

            extremes := []f64{
                -1e-12,
                1e-12,
                -1e20,
                1e20,
                -1.7976931348623157e308,
                1.7976931348623157e308,
            }
            for _, x := range extremes {
                s := strconv.FormatFloat(x, -1)
                match strconv.ParseFloat(s, 64) {
                    Ok(back) => {
                        if back != x {
                            diff := back - x
                            if diff < 0.0 {
                                diff = -diff
                            }
                            scale := x
                            if scale < 0.0 {
                                scale = -scale
                            }
                            if diff > scale * 1e-15 { return 18 }
                        }
                    }
                    Err(_) => { return 19 }
                }
            }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier2_f29_parse_bool_invalid_inputs_and_case_variants() {
    let src = indoc! {r#"
        package main

        import "std/strconv"

        fn Run() int {
            badCase := []string{"tRue", "TrUe", "trUE", "fAlse", "FaLsE", "fALSe"}
            for _, s := range badCase {
                match strconv.ParseBool(s) {
                    Ok(_) => { return 1 }
                    Err(_) => {}
                }
            }

            badSyn := []string{
                "yes",
                "no",
                "YES",
                "NO",
                "y",
                "n",
                "on",
                "off",
                "2",
                "-1",
                "01",
                "00",
                "+1",
                "-0",
            }
            for _, s := range badSyn {
                match strconv.ParseBool(s) {
                    Ok(_) => { return 2 }
                    Err(_) => {}
                }
            }

            badPad := []string{
                "",
                " ",
                " true",
                "true ",
                "\tfalse",
                "1\n",
                "0 ",
                "true!",
                "false.",
                "tt",
                "ff",
            }
            for _, s := range badPad {
                match strconv.ParseBool(s) {
                    Ok(_) => { return 3 }
                    Err(_) => {}
                }
            }

            tStr := strconv.FormatBool(true)
            fStr := strconv.FormatBool(false)
            match strconv.ParseBool(tStr) {
                Ok(v) => {
                    if !v { return 4 }
                }
                Err(_) => { return 5 }
            }
            match strconv.ParseBool(fStr) {
                Ok(v) => {
                    if v { return 6 }
                }
                Err(_) => { return 7 }
            }
            match strconv.ParseBool(" " + tStr) {
                Ok(_) => { return 8 }
                Err(_) => {}
            }
            match strconv.ParseBool(fStr + " ") {
                Ok(_) => { return 9 }
                Err(_) => {}
            }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier2_f29_unquote_malformed_errors_and_quote_escapes() {
    let src = indoc! {r#"
        package main

        import "std/strconv"

        fn Run() int {
            if strconv.Quote("\"") != "\"\\\"\"" { return 1 }
            if strconv.Quote("\\") != "\"\\\\\"" { return 2 }
            if strconv.Quote("\n\r\t") != "\"\\n\\r\\t\"" { return 3 }

            complex := "\"quoted\"\n\t\\path\\to\\file\r\n"
            match strconv.Unquote(strconv.Quote(complex)) {
                Ok(back) => {
                    if back != complex { return 4 }
                }
                Err(_) => { return 5 }
            }

            match strconv.Unquote("\"a\\nb\\tc\\rd\\\\e\\\"f\"") {
                Ok(s) => {
                    if s != "a\nb\tc\rd\\e\"f" { return 6 }
                }
                Err(_) => { return 7 }
            }
            match strconv.Unquote("\"\"") {
                Ok(s) => {
                    if s != "" { return 8 }
                }
                Err(_) => { return 9 }
            }

            bad := []string{
                "",
                "\"",
                "hello",
                "\"unclosed",
                "unopened\"",
                "\"trailing\"extra",
                "\"unescaped\"quote\"",
                "\"raw\nnewline\"",
                "\"dangling\\",
                "\"bad\\qescape\"",
                "\"bad\\x\"",
                "\"bad\\u12\"",
            }
            for _, s := range bad {
                match strconv.Unquote(s) {
                    Ok(_) => { return 10 }
                    Err(msg) => {
                        if len(msg) == 0 { return 11 }
                    }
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
fn tier2_f30_math_nan_comparisons_and_propagation() {
    let src = indoc! {r#"
        package main

        import "std/math"

        fn Run() int {
            nan := math.NaN()
            if !math.IsNaN(nan) { return 1 }
            if !(nan != nan) { return 2 }
            if nan == nan { return 3 }
            if nan < 0.0 { return 4 }
            if nan <= 0.0 { return 5 }
            if nan > 0.0 { return 6 }
            if nan >= 0.0 { return 7 }
            if nan < nan { return 8 }
            if nan <= nan { return 9 }

            if math.IsNaN(0.0) ||
                math.IsNaN(-0.0) ||
                math.IsNaN(math.Inf(1)) ||
                math.IsNaN(math.Inf(-1)) ||
                math.IsNaN(math.MaxFloat64) {
                return 10
            }

            var qnanBits u64 = 0x7FF8_0000_0000_0001
            if !math.IsNaN(math.Float64frombits(qnanBits)) { return 11 }
            if !math.IsNaN(0.0 / 0.0) { return 12 }

            pinf := math.Inf(1)
            if !math.IsNaN(pinf - pinf) { return 13 }
            if !math.IsNaN(pinf * 0.0) { return 14 }
            if !math.IsNaN(nan + 1.0) { return 15 }
            if !math.IsNaN(nan * 0.0) { return 16 }
            if !math.IsNaN(math.Abs(nan)) { return 17 }
            if !math.IsNaN(math.Sqrt(nan)) { return 18 }
            if !math.IsNaN(math.Sin(nan)) { return 19 }
            if !math.IsNaN(math.Hypot(nan, 3.0)) { return 20 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier2_f30_math_inf_signs_isinf_and_arithmetic() {
    let src = indoc! {r#"
        package main

        import "std/math"

        fn Run() int {
            pinf := math.Inf(1)
            pinf0 := math.Inf(0)
            pinfBig := math.Inf(42)

            if !math.IsInf(pinf, 1) || math.IsInf(pinf, -1) || !math.IsInf(pinf, 0) { return 1 }
            if !math.IsInf(pinf, 7) { return 2 }
            if !math.IsInf(pinf0, 1) || math.IsInf(pinf0, -1) || !math.IsInf(pinf0, 0) { return 3 }
            if !math.IsInf(pinfBig, 1) || math.IsInf(pinfBig, -1) { return 4 }
            if !math.IsInf(pinfBig, 0) || !math.IsInf(pinfBig, 7) { return 5 }

            ninf := math.Inf(-1)
            ninfBig := math.Inf(-99)
            if !math.IsInf(ninf, -1) || math.IsInf(ninf, 1) { return 6 }
            if !math.IsInf(ninf, 0) || !math.IsInf(ninf, -7) { return 7 }
            if !math.IsInf(ninfBig, -1) || math.IsInf(ninfBig, 1) { return 8 }
            if !math.IsInf(ninfBig, 0) || !math.IsInf(ninfBig, -7) { return 9 }

            if math.IsInf(math.NaN(), 0) ||
                math.IsInf(math.MaxFloat64, 0) ||
                math.IsInf(-math.MaxFloat64, 0) ||
                math.IsInf(0.0, 0) {
                return 10
            }

            var pinfBits u64 = 0x7FF0_0000_0000_0000
            var ninfBits u64 = 0xFFF0_0000_0000_0000
            if math.Float64bits(pinf) != pinfBits { return 11 }
            if math.Float64bits(ninf) != ninfBits { return 12 }
            if !(pinf == pinf && ninf == ninf && ninf < pinf) { return 13 }

            if 1.0 / pinf != 0.0 { return 14 }
            if !math.IsInf(pinf + 1.0, 1) { return 15 }
            if !math.IsInf(ninf - 1.0, -1) { return 16 }
            if !math.IsInf(-pinf, -1) { return 17 }
            if !math.IsInf(-ninf, 1) { return 18 }
            if !math.IsInf(math.Abs(ninf), 1) { return 19 }
            if !math.IsInf(math.Exp(1000.0), 1) { return 20 }
            if math.Exp(-1000.0) != 0.0 { return 21 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier2_f30_math_domain_errors_sqrt_log_mod_trig_pow() {
    let src = indoc! {r#"
        package main

        import "std/math"

        fn Run() int {
            if !math.IsNaN(math.Sqrt(-1.0)) { return 1 }
            if !math.IsNaN(math.Sqrt(-1e-300)) { return 2 }
            if !math.IsNaN(math.Sqrt(math.Inf(-1))) { return 3 }
            if !math.IsInf(math.Sqrt(math.Inf(1)), 1) { return 4 }

            if !math.IsNaN(math.Log(-1.0)) { return 5 }
            if !math.IsNaN(math.Log2(-1.0)) { return 6 }
            if !math.IsNaN(math.Log10(-1.0)) { return 7 }
            if !math.IsInf(math.Log(0.0), -1) { return 8 }
            if !math.IsInf(math.Log2(0.0), -1) { return 9 }
            if !math.IsInf(math.Log10(0.0), -1) { return 10 }

            if !math.IsNaN(math.Mod(1.0, 0.0)) { return 11 }
            if !math.IsNaN(math.Mod(-1.0, -0.0)) { return 12 }
            if !math.IsNaN(math.Mod(math.Inf(1), 2.0)) { return 13 }
            if math.Mod(3.5, math.Inf(1)) != 3.5 { return 14 }

            if !math.IsNaN(math.Asin(1.5)) || !math.IsNaN(math.Asin(-1.5)) { return 15 }
            if !math.IsNaN(math.Acos(1.5)) || !math.IsNaN(math.Acos(-1.5)) { return 16 }
            if !math.IsNaN(math.Pow(-2.0, 0.5)) { return 17 }
            if math.Pow(0.0, 0.0) != 1.0 || !math.IsInf(math.Pow(0.0, -1.0), 1) { return 18 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier2_f30_math_neg_zero_bits_abs_and_min_max_nan() {
    let src = indoc! {r#"
        package main

        import "std/math"

        fn Run() int {
            var posZeroBits u64 = 0x0000_0000_0000_0000
            var negZeroBits u64 = 0x8000_0000_0000_0000

            nzLit := -0.0
            nzBits := math.Float64frombits(negZeroBits)
            if nzLit != 0.0 || nzBits != 0.0 { return 1 }
            if math.Float64bits(nzLit) != negZeroBits { return 2 }
            if math.Float64bits(nzBits) != negZeroBits { return 3 }
            if math.Float64bits(0.0) != posZeroBits { return 4 }
            if !math.IsInf(1.0 / nzLit, -1) { return 5 }
            if !math.IsInf(1.0 / 0.0, 1) { return 6 }

            if math.Float64bits(math.Abs(nzLit)) != posZeroBits { return 7 }
            if math.Float64bits(math.Abs(nzBits)) != posZeroBits { return 8 }

            if math.Float64bits(math.Min(nzLit, 0.0)) != negZeroBits { return 9 }
            if math.Float64bits(math.Min(0.0, nzLit)) != negZeroBits { return 10 }
            if math.Float64bits(math.Max(nzLit, 0.0)) != posZeroBits { return 11 }
            if math.Float64bits(math.Max(0.0, nzLit)) != posZeroBits { return 12 }

            nan := math.NaN()
            if !math.IsNaN(math.Min(nan, 1.0)) { return 13 }
            if !math.IsNaN(math.Min(1.0, nan)) { return 14 }
            if !math.IsNaN(math.Min(nan, nan)) { return 15 }
            if !math.IsNaN(math.Max(nan, 1.0)) { return 16 }
            if !math.IsNaN(math.Max(1.0, nan)) { return 17 }
            if !math.IsNaN(math.Max(nan, nan)) { return 18 }

            var minSubBits u64 = 1
            if math.Float64frombits(minSubBits) != math.SmallestNonzeroFloat64 ||
                math.Float64bits(math.SmallestNonzeroFloat64) != minSubBits {
                return 19
            }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier2_f30_math_rounding_half_away_ties_and_specials() {
    let src = indoc! {r#"
        package main

        import "std/math"

        fn Run() int {
            if math.Round(0.5) != 1.0 { return 1 }
            if math.Round(-0.5) != -1.0 { return 2 }
            if math.Round(1.5) != 2.0 { return 3 }
            if math.Round(-1.5) != -2.0 { return 4 }
            if math.Round(2.5) != 3.0 { return 5 }
            if math.Round(-2.5) != -3.0 { return 6 }
            if math.Round(3.5) != 4.0 { return 7 }
            if math.Round(-3.5) != -4.0 { return 8 }
            if math.Round(0.49999999999999994) != 0.0 ||
                math.Round(-0.49999999999999994) != 0.0 {
                return 9
            }

            if math.Floor(0.5) != 0.0 ||
                math.Floor(-0.5) != -1.0 ||
                math.Floor(2.5) != 2.0 ||
                math.Floor(-2.5) != -3.0 {
                return 10
            }
            if math.Ceil(0.5) != 1.0 ||
                math.Ceil(-0.5) != 0.0 ||
                math.Ceil(2.5) != 3.0 ||
                math.Ceil(-2.5) != -2.0 {
                return 11
            }
            if math.Trunc(0.5) != 0.0 ||
                math.Trunc(-0.5) != 0.0 ||
                math.Trunc(2.5) != 2.0 ||
                math.Trunc(-2.5) != -2.0 {
                return 12
            }

            var negZeroBits u64 = 0x8000_0000_0000_0000
            if math.Float64bits(math.Trunc(-0.5)) != negZeroBits { return 13 }
            if math.Float64bits(math.Ceil(-0.5)) != negZeroBits { return 14 }
            if math.Float64bits(math.Floor(-0.0)) != negZeroBits { return 15 }
            if math.Float64bits(math.Round(-0.4)) != negZeroBits { return 16 }

            nan := math.NaN()
            pinf := math.Inf(1)
            ninf := math.Inf(-1)
            if !math.IsNaN(math.Round(nan)) ||
                !math.IsNaN(math.Floor(nan)) ||
                !math.IsNaN(math.Ceil(nan)) ||
                !math.IsNaN(math.Trunc(nan)) {
                return 17
            }
            if !math.IsInf(math.Round(pinf), 1) ||
                !math.IsInf(math.Floor(pinf), 1) ||
                !math.IsInf(math.Ceil(pinf), 1) ||
                !math.IsInf(math.Trunc(pinf), 1) {
                return 18
            }
            if !math.IsInf(math.Round(ninf), -1) ||
                !math.IsInf(math.Floor(ninf), -1) ||
                !math.IsInf(math.Ceil(ninf), -1) ||
                !math.IsInf(math.Trunc(ninf), -1) {
                return 19
            }

            big := 4503599627370496.0
            if math.Round(big) != big ||
                math.Floor(big) != big ||
                math.Ceil(big) != big ||
                math.Trunc(big) != big {
                return 20
            }
            nbig := -4503599627370496.0
            if math.Round(nbig) != nbig ||
                math.Floor(nbig) != nbig ||
                math.Ceil(nbig) != nbig ||
                math.Trunc(nbig) != nbig {
                return 21
            }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

// ============================================================================
// F31: `std/sort` (5 tests)
// ============================================================================

#[test]
fn tier2_f31_sort_empty_and_single_element_slices() {
    let src = indoc! {r#"
        package main

        import "std/sort"

        fn Run() int {
            ei := []int{}
            if !sort.IsSorted(ei) { return 1 }
            sort.Ints(ei)
            if len(ei) != 0 || !sort.IsSorted(ei) { return 2 }
            sort.Sort(ei)
            sort.Slice(ei, fn(i int, j int) bool { return ei[i] < ei[j] })
            sort.SliceStable(ei, fn(i int, j int) bool { return ei[i] < ei[j] })
            if len(ei) != 0 { return 3 }

            ef := []f64{}
            if !sort.IsSorted(ef) { return 4 }
            sort.Float64s(ef)
            if len(ef) != 0 || !sort.IsSorted(ef) { return 5 }

            es := []string{}
            if !sort.IsSorted(es) { return 6 }
            sort.Strings(es)
            if len(es) != 0 || !sort.IsSorted(es) { return 7 }

            si := []int{-999}
            if !sort.IsSorted(si) { return 8 }
            sort.Ints(si)
            sort.Sort(si)
            sort.Slice(si, fn(i int, j int) bool { return si[i] < si[j] })
            sort.SliceStable(si, fn(i int, j int) bool { return si[i] < si[j] })
            if len(si) != 1 || si[0] != -999 || !sort.IsSorted(si) { return 9 }

            sf := []f64{-3.5}
            if !sort.IsSorted(sf) { return 10 }
            sort.Float64s(sf)
            sort.Sort(sf)
            if len(sf) != 1 || sf[0] != -3.5 || !sort.IsSorted(sf) { return 11 }

            ss := []string{"solo"}
            if !sort.IsSorted(ss) { return 12 }
            sort.Strings(ss)
            sort.Sort(ss)
            if len(ss) != 1 || ss[0] != "solo" || !sort.IsSorted(ss) { return 13 }

            if !sort.IsSorted(si) || !sort.IsSorted(sf) || !sort.IsSorted(ss) { return 14 }

            twoI := []int{2, 1}
            sort.Ints(twoI)
            if twoI[0] != 1 || twoI[1] != 2 { return 15 }

            twoS := []string{"z", ""}
            sort.Strings(twoS)
            if twoS[0] != "" || twoS[1] != "z" { return 16 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier2_f31_sort_presorted_reversed_and_all_equal() {
    let src = indoc! {r#"
        package main

        import "std/sort"

        fn Run() int {
            asc := []int{}
            for i := -16; i < 16; i += 1 {
                asc = append(asc, i)
            }
            if !sort.IsSorted(asc) { return 1 }
            sort.Ints(asc)
            for i := 0; i < 32; i += 1 {
                if asc[i] != i - 16 { return 2 }
            }

            rev := []int{}
            for i := 15; i >= -16; i -= 1 {
                rev = append(rev, i)
            }
            if sort.IsSorted(rev) { return 3 }
            sort.Ints(rev)
            if !sort.IsSorted(rev) { return 4 }
            for i := 0; i < 32; i += 1 {
                if rev[i] != i - 16 { return 5 }
            }

            eq := []int{}
            for i := 0; i < 24; i += 1 {
                eq = append(eq, 7)
            }
            if !sort.IsSorted(eq) { return 6 }
            sort.Ints(eq)
            for i := 0; i < 24; i += 1 {
                if eq[i] != 7 { return 7 }
            }

            fRev := []f64{5.5, 2.25, 0.0, -0.5, -10.0, -100.25}
            if sort.IsSorted(fRev) { return 8 }
            sort.Float64s(fRev)
            fWant := []f64{-100.25, -10.0, -0.5, 0.0, 2.25, 5.5}
            for i, w := range fWant {
                if fRev[i] != w { return 9 }
            }

            fEq := []f64{1.25, 1.25, 1.25, 1.25}
            sort.Float64s(fEq)
            for _, v := range fEq {
                if v != 1.25 { return 10 }
            }

            sRev := []string{"zebra", "mango", "banana", "apple", "app", ""}
            if sort.IsSorted(sRev) { return 11 }
            sort.Strings(sRev)
            sWant := []string{"", "app", "apple", "banana", "mango", "zebra"}
            for i, w := range sWant {
                if sRev[i] != w { return 12 }
            }

            sEq := []string{"dup", "dup", "dup", "dup"}
            sort.Strings(sEq)
            for _, v := range sEq {
                if v != "dup" { return 13 }
            }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier2_f31_sort_slice_stable_string_key_tie_preservation() {
    let src = indoc! {r#"
        package main

        import "std/sort"

        type Entry struct {
            Tag string
            Order int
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
            tags := []string{
                "b", "aa", "", "a", "b", "ab",
                "", "c", "a", "aa", "b", "ab",
                "a", "c", "", "aa", "ab", "b",
            }
            entries := []Entry{}
            for i, tag := range tags {
                entries = append(entries, Entry{Tag: tag, Order: i})
            }

            sort.SliceStable(entries, fn(i int, j int) bool {
                return strLess(entries[i].Tag, entries[j].Tag)
            })

            if len(entries) != 18 { return 1 }
            wantTags := []string{
                "", "", "",
                "a", "a", "a",
                "aa", "aa", "aa",
                "ab", "ab", "ab",
                "b", "b", "b", "b",
                "c", "c",
            }
            wantOrders := []int{
                2, 6, 14,
                3, 8, 12,
                1, 9, 15,
                5, 11, 16,
                0, 4, 10, 17,
                7, 13,
            }
            for i := 0; i < 18; i += 1 {
                if entries[i].Tag != wantTags[i] { return 2 }
                if entries[i].Order != wantOrders[i] { return 3 }
                if i > 0 && entries[i].Tag == entries[i - 1].Tag {
                    if entries[i].Order <= entries[i - 1].Order { return 4 }
                }
            }

            ties := []Entry{}
            for i := 0; i < 10; i += 1 {
                ties = append(ties, Entry{Tag: "same", Order: i})
            }
            sort.SliceStable(ties, fn(i int, j int) bool {
                if i < 0 && j < 0 {
                    return true
                }
                return false
            })
            if len(ties) != 10 { return 5 }
            for i := 0; i < 10; i += 1 {
                if ties[i].Tag != "same" { return 6 }
                if ties[i].Order != i { return 7 }
            }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier2_f31_sort_search_zero_len_duplicates_and_empty() {
    let src = indoc! {r#"
        package main

        import "std/sort"

        fn Run() int {
            if sort.Search(0, fn(i int) bool { return i >= 0 }) != 0 { return 1 }
            if sort.Search(0, fn(i int) bool { return i < 0 }) != 0 { return 2 }
            if sort.SearchInts([]int{}, 42) != 0 { return 3 }
            if sort.SearchStrings([]string{}, "a") != 0 { return 4 }

            one := []int{10}
            if sort.SearchInts(one, 5) != 0 { return 5 }
            if sort.SearchInts(one, 10) != 0 { return 6 }
            if sort.SearchInts(one, 15) != 1 { return 7 }

            oneS := []string{"mid"}
            if sort.SearchStrings(oneS, "aaa") != 0 { return 8 }
            if sort.SearchStrings(oneS, "mid") != 0 { return 9 }
            if sort.SearchStrings(oneS, "zzz") != 1 { return 10 }

            dups := []int{-10, -10, 0, 5, 5, 5, 5, 20, 20}
            if sort.SearchInts(dups, -99) != 0 { return 11 }
            if sort.SearchInts(dups, -10) != 0 { return 12 }
            if sort.SearchInts(dups, -5) != 2 { return 13 }
            if sort.SearchInts(dups, 5) != 3 { return 14 }
            if sort.SearchInts(dups, 6) != 7 { return 15 }
            if sort.SearchInts(dups, 20) != 7 { return 16 }
            if sort.SearchInts(dups, 21) != 9 { return 17 }

            sdups := []string{"", "", "b", "b", "b", "d"}
            if sort.SearchStrings(sdups, "") != 0 { return 18 }
            if sort.SearchStrings(sdups, "a") != 2 { return 19 }
            if sort.SearchStrings(sdups, "b") != 2 { return 20 }
            if sort.SearchStrings(sdups, "d") != 5 { return 21 }
            if sort.SearchStrings(sdups, "e") != 6 { return 22 }

            if sort.Search(10, fn(i int) bool { return i >= 0 }) != 0 ||
                sort.Search(10, fn(i int) bool { return i > 100 }) != 10 ||
                sort.Search(10, fn(i int) bool { return i >= 9 }) != 9 ||
                sort.Search(len(dups), fn(i int) bool { return dups[i] > 5 }) != 7 {
                return 23
            }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier2_f31_sort_generic_ord_extreme_and_negative_values() {
    let src = indoc! {r#"
        package main

        import "std/sort"

        type Score struct {
            Priority int
            Tie int
        }

        impl sort.Ord for Score {
            fn Cmp(self, other Score) int {
                if self.Priority < other.Priority { return -1 }
                if self.Priority > other.Priority { return 1 }
                if self.Tie < other.Tie { return -1 }
                if self.Tie > other.Tie { return 1 }
                return 0
            }
        }

        fn Run() int {
            minI := -9223372036854775807 - 1
            maxI := 9223372036854775807

            scores := []Score{
                Score{Priority: maxI, Tie: 0},
                Score{Priority: minI, Tie: maxI},
                Score{Priority: 0, Tie: 1},
                Score{Priority: -1, Tie: maxI},
                Score{Priority: minI, Tie: minI},
                Score{Priority: maxI, Tie: minI},
                Score{Priority: 0, Tie: -1},
                Score{Priority: maxI - 1, Tie: 0},
                Score{Priority: minI + 1, Tie: 0},
                Score{Priority: 0, Tie: 0},
            }

            if sort.IsSorted(scores) { return 1 }
            sort.Sort(scores)
            if !sort.IsSorted(scores) { return 2 }

            want := []Score{
                Score{Priority: minI, Tie: minI},
                Score{Priority: minI, Tie: maxI},
                Score{Priority: minI + 1, Tie: 0},
                Score{Priority: -1, Tie: maxI},
                Score{Priority: 0, Tie: -1},
                Score{Priority: 0, Tie: 0},
                Score{Priority: 0, Tie: 1},
                Score{Priority: maxI - 1, Tie: 0},
                Score{Priority: maxI, Tie: minI},
                Score{Priority: maxI, Tie: 0},
            }
            for i, w := range want {
                if scores[i].Priority != w.Priority || scores[i].Tie != w.Tie { return 3 }
            }

            empty := []Score{}
            if !sort.IsSorted(empty) { return 4 }
            sort.Sort(empty)
            if len(empty) != 0 { return 5 }

            single := []Score{Score{Priority: minI, Tie: maxI}}
            if !sort.IsSorted(single) { return 6 }
            sort.Sort(single)
            if single[0].Priority != minI || single[0].Tie != maxI { return 7 }

            xs := []int{maxI, 0, minI, -1, 1, minI + 1, maxI - 1}
            if sort.IsSorted(xs) { return 8 }
            sort.Ints(xs)
            if !sort.IsSorted(xs) { return 9 }
            wantXs := []int{minI, minI + 1, -1, 0, 1, maxI - 1, maxI}
            for i, w := range wantXs {
                if xs[i] != w { return 10 }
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
fn tier2_f32_filepath_clean_join_base_dir_ext_corners() {
    let src = indoc! {r#"
        package main

        import "std/path/filepath"

        fn Run() int {
            if filepath.Clean("") != "." { return 1 }
            if filepath.Clean(".") != "." { return 2 }
            if filepath.Clean("./") != "." { return 3 }
            if filepath.Clean("/") != "/" { return 4 }
            if filepath.Clean("///") != "/" { return 5 }
            if filepath.Clean("/..") != "/" { return 6 }
            if filepath.Clean("/../../a/./b/..") != "/a" { return 7 }
            if filepath.Clean("../../a/./b/..") != "../../a" { return 8 }
            if filepath.Clean("a/b/../..") != "." { return 9 }
            if filepath.Clean("a/b/../../..") != ".." { return 10 }
            if filepath.Clean("a/b/c///") != "a/b/c" { return 11 }
            if filepath.Clean("/a/b/c///") != "/a/b/c" { return 12 }
            if filepath.Clean("./a/./b/.") != "a/b" { return 13 }

            if filepath.Join() != "" { return 14 }
            if filepath.Join("", "") != "" { return 15 }
            if filepath.Join("/", "..", "x") != "/x" { return 16 }

            if filepath.Base("") != "." { return 17 }
            if filepath.Base("///") != "/" { return 18 }
            if filepath.Dir("") != "." { return 19 }
            if filepath.Dir("///") != "/" { return 20 }

            if filepath.Ext("") != "" ||
                filepath.Ext("/") != "" ||
                filepath.Ext("noext") != "" ||
                filepath.Ext("dir.d/file") != "" {
                return 21
            }
            if filepath.IsAbs("") { return 22 }

            d1, f1 := filepath.Split("")
            if d1 != "" || f1 != "" { return 23 }
            d2, f2 := filepath.Split("/")
            if d2 != "/" || f2 != "" { return 24 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier2_f32_filepath_rel_mixed_abs_rel_error_and_identity() {
    let src = indoc! {r#"
        package main

        import "std/path/filepath"

        fn Run() int {
            match filepath.Rel("/a/b", "c/d") {
                Ok(_) => { return 1 }
                Err(_) => {}
            }
            match filepath.Rel("a/b", "/c/d") {
                Ok(_) => { return 2 }
                Err(_) => {}
            }
            match filepath.Rel("/", "rel") {
                Ok(_) => { return 3 }
                Err(_) => {}
            }
            match filepath.Rel(".", "/abs") {
                Ok(_) => { return 4 }
                Err(_) => {}
            }
            match filepath.Rel("../a", "b") {
                Ok(_) => { return 5 }
                Err(_) => {}
            }

            match filepath.Rel("/a/b", "/a/b") {
                Ok(r) => {
                    if r != "." { return 6 }
                }
                Err(_) => { return 7 }
            }
            match filepath.Rel("/a/b/", "/a/./b") {
                Ok(r) => {
                    if r != "." { return 8 }
                }
                Err(_) => { return 9 }
            }
            match filepath.Rel("/", "/") {
                Ok(r) => {
                    if r != "." { return 10 }
                }
                Err(_) => { return 11 }
            }
            match filepath.Rel("a/b", "a/b") {
                Ok(r) => {
                    if r != "." { return 12 }
                }
                Err(_) => { return 13 }
            }
            match filepath.Rel(".", "./a/..") {
                Ok(r) => {
                    if r != "." { return 14 }
                }
                Err(_) => { return 15 }
            }

            match filepath.Rel("a/b", "a/b/c/d") {
                Ok(r) => {
                    if r != "c/d" { return 16 }
                }
                Err(_) => { return 16 }
            }
            match filepath.Rel("a/b/c", "a/d") {
                Ok(r) => {
                    if r != "../../d" { return 17 }
                }
                Err(_) => { return 17 }
            }
            match filepath.Rel("a", "b") {
                Ok(r) => {
                    if r != "../b" { return 18 }
                }
                Err(_) => { return 18 }
            }
            match filepath.Rel(".", "a/b") {
                Ok(r) => {
                    if r != "a/b" { return 19 }
                }
                Err(_) => { return 19 }
            }
            match filepath.Rel("/", "/a/b") {
                Ok(r) => {
                    if r != "a/b" { return 20 }
                }
                Err(_) => { return 20 }
            }
            match filepath.Rel("/a/b", "/") {
                Ok(r) => {
                    if r != "../.." { return 21 }
                }
                Err(_) => { return 21 }
            }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier2_f32_filepath_match_invalid_glob_and_wildcard_corners() {
    let src = indoc! {r#"
        package main

        import "std/path/filepath"

        fn Run() int {
            match filepath.Match("[", "a") {
                Ok(_) => { return 1 }
                Err(_) => {}
            }
            match filepath.Match("[", "") {
                Ok(_) => { return 2 }
                Err(_) => {}
            }
            match filepath.Match("[a-", "a") {
                Ok(_) => { return 3 }
                Err(_) => {}
            }
            match filepath.Match("[a-z", "m") {
                Ok(_) => { return 4 }
                Err(_) => {}
            }
            match filepath.Match("\\", "a") {
                Ok(_) => { return 5 }
                Err(_) => {}
            }
            match filepath.Match("foo\\", "foo") {
                Ok(_) => { return 6 }
                Err(_) => {}
            }

            match filepath.Match("", "") {
                Ok(m) => {
                    if !m { return 7 }
                }
                Err(_) => { return 8 }
            }
            match filepath.Match("", "a") {
                Ok(m) => {
                    if m { return 9 }
                }
                Err(_) => { return 9 }
            }
            match filepath.Match("a", "") {
                Ok(m) => {
                    if m { return 10 }
                }
                Err(_) => { return 10 }
            }

            match filepath.Match("*", "") {
                Ok(m) => {
                    if !m { return 11 }
                }
                Err(_) => { return 11 }
            }
            match filepath.Match("*", "anything") {
                Ok(m) => {
                    if !m { return 12 }
                }
                Err(_) => { return 12 }
            }
            match filepath.Match("*", "a/b") {
                Ok(m) => {
                    if m { return 13 }
                }
                Err(_) => { return 13 }
            }
            match filepath.Match("**", "abc") {
                Ok(m) => {
                    if !m { return 14 }
                }
                Err(_) => { return 14 }
            }
            match filepath.Match("**", "a/b") {
                Ok(m) => {
                    if m { return 15 }
                }
                Err(_) => { return 15 }
            }

            match filepath.Match("?", "") {
                Ok(m) => {
                    if m { return 16 }
                }
                Err(_) => { return 16 }
            }
            match filepath.Match("?", "/") {
                Ok(m) => {
                    if m { return 17 }
                }
                Err(_) => { return 17 }
            }
            match filepath.Match("?", "x") {
                Ok(m) => {
                    if !m { return 18 }
                }
                Err(_) => { return 18 }
            }

            match filepath.Match("a/*/c", "a/b/c") {
                Ok(m) => {
                    if !m { return 19 }
                }
                Err(_) => { return 19 }
            }
            match filepath.Match("a/*/c", "a//c") {
                Ok(m) => {
                    if !m { return 20 }
                }
                Err(_) => { return 20 }
            }
            match filepath.Match("a/*/c", "a/b/d/c") {
                Ok(m) => {
                    if m { return 21 }
                }
                Err(_) => { return 21 }
            }

            match filepath.Match("[^a-c]", "z") {
                Ok(m) => {
                    if !m { return 22 }
                }
                Err(_) => { return 22 }
            }
            match filepath.Match("[^a-c]", "b") {
                Ok(m) => {
                    if m { return 22 }
                }
                Err(_) => { return 22 }
            }

            match filepath.Match("\\*", "*") {
                Ok(m) => {
                    if !m { return 23 }
                }
                Err(_) => { return 23 }
            }
            match filepath.Match("\\*", "abc") {
                Ok(m) => {
                    if m { return 23 }
                }
                Err(_) => { return 23 }
            }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

#[test]
fn tier2_f32_os_missing_paths_and_fs_operation_errors() {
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

            missing := filepath.Join(root, "does_not_exist")
            if os.Exists(missing) { return 2 }
            if os.IsDir(missing) { return 3 }

            match os.Stat(missing) {
                Ok(_) => { return 4 }
                Err(msg) => {
                    if len(msg) == 0 { return 5 }
                }
            }
            match os.ReadDir(missing) {
                Ok(_) => { return 6 }
                Err(msg) => {
                    if len(msg) == 0 { return 7 }
                }
            }
            match os.ReadFile(missing) {
                Ok(_) => { return 8 }
                Err(_) => {}
            }
            match os.Remove(missing) {
                Ok(_) => { return 9 }
                Err(_) => {}
            }

            match os.Mkdir(filepath.Join(root, "no_parent", "child")) {
                Ok(_) => { return 10 }
                Err(_) => {}
            }

            existing := filepath.Join(root, "existing")
            match os.Mkdir(existing) {
                Ok(_) => {}
                Err(_) => { return 11 }
            }
            match os.Mkdir(existing) {
                Ok(_) => { return 12 }
                Err(_) => {}
            }

            match os.ReadDir(existing) {
                Ok(entries) => {
                    if len(entries) != 0 { return 13 }
                }
                Err(_) => { return 14 }
            }

            regFile := filepath.Join(root, "plain.txt")
            match os.WriteFile(regFile, "hi") {
                Ok(n) => {
                    if n != 2 { return 15 }
                }
                Err(_) => { return 15 }
            }
            match os.ReadDir(regFile) {
                Ok(_) => { return 16 }
                Err(_) => {}
            }
            match os.Mkdir(regFile) {
                Ok(_) => { return 17 }
                Err(_) => {}
            }
            match os.ReadFile(existing) {
                Ok(_) => { return 18 }
                Err(_) => {}
            }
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
fn tier2_f32_filepath_walk_empty_dir_and_visitor_error_abort() {
    let src = indoc! {r#"
        package main

        import (
            "std/os"
            "std/path/filepath"
            "std/strings"
        )

        fn Run() int {
            args := os.Args()
            if len(args) < 1 { return 1 }
            root := args[0]

            emptyDir := filepath.Join(root, "empty")
            match os.Mkdir(emptyDir) {
                Ok(_) => {}
                Err(_) => { return 2 }
            }

            emptyCalls := 0
            emptyMatched := false
            match filepath.Walk(emptyDir, fn(p string, info os.FileInfo) Result[int, string] {
                emptyCalls += 1
                if p == emptyDir && info.IsDir && info.Name == "empty" {
                    emptyMatched = true
                }
                return Ok(0)
            }) {
                Ok(_) => {}
                Err(_) => { return 3 }
            }
            if emptyCalls != 1 { return 4 }
            if !emptyMatched { return 5 }

            tree := filepath.Join(root, "tree")
            sub := filepath.Join(tree, "sub")
            match os.MkdirAll(sub) {
                Ok(_) => {}
                Err(_) => { return 6 }
            }
            match os.WriteFile(filepath.Join(tree, "a.txt"), "1") {
                Ok(_) => {}
                Err(_) => { return 7 }
            }
            match os.WriteFile(filepath.Join(tree, "b.txt"), "2") {
                Ok(_) => {}
                Err(_) => { return 8 }
            }
            match os.WriteFile(filepath.Join(tree, "c.txt"), "3") {
                Ok(_) => {}
                Err(_) => { return 9 }
            }
            match os.WriteFile(filepath.Join(sub, "d.txt"), "4") {
                Ok(_) => {}
                Err(_) => { return 10 }
            }
            match os.WriteFile(filepath.Join(sub, "e.txt"), "5") {
                Ok(_) => {}
                Err(_) => { return 11 }
            }

            visited := 0
            match filepath.Walk(tree, fn(p string, info os.FileInfo) Result[int, string] {
                if len(p) == 0 && info.Size < 0 {
                    return Err("impossible")
                }
                visited += 1
                if visited == 2 {
                    return Err("abort-walk-sentinel")
                }
                return Ok(0)
            }) {
                Ok(_) => { return 12 }
                Err(errMsg) => {
                    if !strings.Contains(errMsg, "abort-walk-sentinel") { return 13 }
                }
            }
            if visited != 2 { return 14 }

            rootCalls := 0
            match filepath.Walk(emptyDir, fn(p string, info os.FileInfo) Result[int, string] {
                if len(p) == 0 && info.IsDir {
                    return Ok(0)
                }
                rootCalls += 1
                return Err("root-abort")
            }) {
                Ok(_) => { return 15 }
                Err(msg) => {
                    if !strings.Contains(msg, "root-abort") { return 16 }
                }
            }
            if rootCalls != 1 { return 17 }

            match filepath.Walk(
                filepath.Join(root, "ghost_dir"),
                fn(p string, info os.FileInfo) Result[int, string] {
                    if len(p) > 0 || info.IsDir {
                        return Ok(0)
                    }
                    return Ok(0)
                },
            ) {
                Ok(_) => { return 18 }
                Err(_) => {}
            }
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
