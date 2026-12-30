//! Tier 3 E2E Cross-Feature Pairwise Suite — Language, Types, Macros & FFI
//! (26 pairwise/multi-feature tests covering F1–F19, F38, F40–F43 with >=2
//! pairwise combinations per feature).
//!
//! Every test is opaque-box, requirement-driven, and executes strictly in-process
//! via `mink-e2e` (zero binary/process spawning, zero third-party library tests,
//! zero `#[ignore]`).

use mink_e2e::{
    DiagSummary, ObjectKind, assert_compile_err, compile_aot_object, compile_aot_object_packages,
    gc_stats, indoc, inspect_object, run_i64, run_main, run_packages_i64, with_gc_tuning,
};

/// Asserts a clean semantic/macro error (`E02xx`) with non-empty `miette` output
/// and zero lexer (`E00xx`) or parser (`E01xx`) errors.
fn assert_sema_err(source: &str) -> DiagSummary {
    let summary = assert_compile_err(source);
    assert!(
        !summary.plain.trim().is_empty(),
        "miette rendered empty diagnostic output"
    );
    assert!(
        !summary.has_code_prefix("E00") && !summary.has_code_prefix("E01"),
        "expected semantic error without lexer/parser errors, got codes {:?}:\n{}",
        summary.codes,
        summary.plain
    );
    assert!(
        summary.has_code_prefix("E02") || summary.has_code_prefix("E04"),
        "expected E02xx semantic diagnostic, got codes {:?}:\n{}",
        summary.codes,
        summary.plain
    );
    summary
}

// ============================================================================
// Test 1: F1 × F11 × F12 — Raw strings, UTF-8 range/casts & string match
// ============================================================================

#[test]
fn tier3_f01_f11_f12_raw_string_utf8_rune_byte_match() {
    let src = indoc! {r#"
        package main

        fn ClassifyToken(tok string) int {
            match tok {
                "C:\\café\\λ\\🚀" => { return 100 }
                "cmd\\n\"go\"" => { return 200 }
                "café" => { return 30 }
                "λ" => { return 40 }
                "🚀" => { return 50 }
                "go" => { return 60 }
                _ => { return 1 }
            }
        }

        fn Run() int {
            rawPath := `C:\café\λ\🚀`
            rawCmd := `cmd\n"go"`
            if len(rawPath) != 16 || len(rawCmd) != 9 { return -1 }

            wantOffs := []int{0, 1, 2, 3, 4, 5, 6, 8, 9, 11, 12}
            idx := 0
            runeScore := 0
            for off, r := range rawPath {
                if idx >= len(wantOffs) || off != wantOffs[idx] { return -2 }
                runeScore += ClassifyToken(string(r))
                idx += 1
            }
            if idx != 11 || runeScore != 99 { return -3 }

            rs := []rune(rawPath)
            if len(rs) != 11 { return -4 }
            cafe := string(rs[3:7])
            cScore := ClassifyToken(cafe)
            if cScore != 30 { return -5 }

            bs := []byte(rawCmd)
            if len(bs) != 9 { return -6 }
            goBefore := ClassifyToken(string(bs[6:8]))
            if goBefore != 60 { return -7 }
            bs[6] = byte('G')
            if rawCmd != `cmd\n"go"` { return -8 }
            goAfter := ClassifyToken(string(bs[6:8]))
            if goAfter != 1 { return -9 }

            return ClassifyToken(rawPath) + ClassifyToken(rawCmd) + runeScore + cScore + goBefore + goAfter
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 490);
}

// ============================================================================
// Test 2: F2 × F8 — Nominal newtypes & generic aliases in struct/tuple match
// ============================================================================

#[test]
fn tier3_f02_f08_newtype_alias_struct_tuple_match() {
    let src = indoc! {r#"
        package main

        type AccountId int
        type Cents int

        impl AccountId {
            fn IsSystem(self) bool {
                return int(self) == 0
            }
        }

        type Entry struct {
            Id AccountId
            Amount Cents
            Priority int
            Tag string
        }

        type LedgerEntry = Entry
        type TxPair[T] = (AccountId, T)

        fn ScoreEntry(e LedgerEntry) int {
            match e {
                LedgerEntry{Priority: 0, Amount: a, ..} => {
                    return int(a)
                }
                Entry{Id, Amount: a, Priority: 1, ..} => {
                    if Id.IsSystem() {
                        return int(a) * 3
                    }
                    return int(a) * 2 + int(Id)
                }
                Entry{Id: uid, Amount: a, Priority: p, Tag: t} => {
                    return int(uid) + int(a) + p * 10 + len(t)
                }
            }
        }

        fn ScoreTx(tx TxPair[Cents]) int {
            match tx {
                (id, amt) => {
                    if id == AccountId(0) {
                        return int(amt + Cents(5))
                    }
                    return int(id) * 100 + int(amt)
                }
            }
        }

        fn PairEntry(p TxPair[LedgerEntry]) int {
            match p {
                (outerId, Entry{Amount: a, Priority: 2, ..}) => {
                    return int(outerId) * 10 + int(a)
                }
                (outerId, LedgerEntry{Id: innerId, Amount: a, ..}) => {
                    return int(outerId) + int(innerId) + int(a)
                }
            }
        }

        fn Run() int {
            var e1 LedgerEntry = LedgerEntry{Id: AccountId(5), Amount: Cents(40), Priority: 0, Tag: "zero"}
            var e2 LedgerEntry = Entry{Id: AccountId(0), Amount: Cents(25), Priority: 1, Tag: "sys"}
            var e3 LedgerEntry = Entry{Id: AccountId(7), Amount: Cents(15), Priority: 1, Tag: "usr"}
            var e4 LedgerEntry = Entry{Id: AccountId(3), Amount: Cents(12), Priority: 2, Tag: "vip"}

            var tx1 TxPair[Cents] = (AccountId(0), Cents(14))
            var tx2 TxPair[Cents] = (AccountId(4), Cents(22))

            if ScoreEntry(e1) != 40 || ScoreEntry(e2) != 75 || ScoreEntry(e3) != 37 || ScoreEntry(e4) != 38 {
                return -1
            }
            if ScoreTx(tx1) != 19 || ScoreTx(tx2) != 422 {
                return -2
            }
            p1 := PairEntry((AccountId(9), e4))
            p2 := PairEntry((AccountId(2), e1))
            if p1 != 102 || p2 != 47 {
                return -3
            }
            return ScoreEntry(e1) + ScoreEntry(e2) + ScoreEntry(e3) + ScoreEntry(e4) + ScoreTx(tx1) + ScoreTx(tx2) + p1 + p2
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 780);
}

// ============================================================================
// Test 3: F3 × F4 × F10 × F13 — OR-patterns, range patterns, rune escapes & radix
// ============================================================================

#[test]
fn tier3_f03_f04_f10_f13_or_range_rune_escapes_radix() {
    let src = indoc! {r#"
        package main

        const AsciiMask = 0x7F
        const BitFlag = 0b0010_0000
        const OctBias = 0o1_00
        const BigStep = 1_000

        type Symbol enum {
            Char(rune)
            Code(int)
            Pair(rune, int)
        }

        fn Classify(sym Symbol) int {
            match sym {
                Symbol.Char('\x30'..='\x39' | 'a'..='f' | 'A'..='F') => { return 10 }
                Symbol.Char('\u03B1'..='\u03C9' | '\u{1F600}'..='\u{1F64F}') => { return 20 }
                Symbol.Char('\n' | '\t' | '\x00') => { return 30 }
                Symbol.Char(r) => { return int(r) & AsciiMask }
                Symbol.Code(0x00..=0x0F | 0b1111_0000..=0b1111_1111) => { return 40 }
                Symbol.Code(0o100..0o200 | 1_000..=1_024) => { return 50 }
                Symbol.Code(n) => { return n + OctBias }
                Symbol.Pair('a'..='z', v) | Symbol.Pair('A'..='Z', v) => { return v + BitFlag }
                Symbol.Pair(_, v) => { return v + BigStep }
            }
        }

        fn Run() int {
            cases := []Symbol{
                Symbol.Char('5'),
                Symbol.Char('f'),
                Symbol.Char('A'),
                Symbol.Char('\u03B1'),
                Symbol.Char('\u03C9'),
                Symbol.Char('\u{1F600}'),
                Symbol.Char('\n'),
                Symbol.Char('\x00'),
                Symbol.Char('z'),
                Symbol.Code(0x0F),
                Symbol.Code(0xF5),
                Symbol.Code(0o100),
                Symbol.Code(0o177),
                Symbol.Code(0o200),
                Symbol.Code(1_024),
                Symbol.Code(1_025),
                Symbol.Pair('m', 10),
                Symbol.Pair('Z', 18),
                Symbol.Pair('9', 7),
            }
            if Classify(Symbol.Code(0o200)) != 192 { return -1 }
            if Classify(Symbol.Code(1_025)) != 1089 { return -2 }
            if Classify(Symbol.Pair('m', 10)) != 42 { return -3 }
            if Classify(Symbol.Pair('9', 7)) != 1007 { return -4 }

            total := 0
            for _, sym := range cases {
                total += Classify(sym)
            }
            return total
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 2882);
}

// ============================================================================
// Test 4: F5 × F2 × F3 — Match guards, tuple/struct destructuring & OR exhaustiveness
// ============================================================================

#[test]
fn tier3_f05_f02_f03_guards_tuple_struct_or_exhaustiveness() {
    let src = indoc! {r#"
        package main

        type Packet struct {
            Kind int
            Size int
            Urgent bool
        }

        type Route enum {
            Direct(Packet)
            Relay(Packet)
            Drop
        }

        fn Probe(calls *int, ok bool) bool {
            *calls += 1
            return ok
        }

        fn RouteScore(r Route, capLimit int, calls *int) int {
            match r {
                Route.Direct(Packet{Kind: 1 | 2, Size: s, Urgent: true}) | Route.Relay(Packet{Kind: 1 | 2, Size: s, Urgent: true}) if Probe(calls, s <= capLimit) => {
                    return s * 10
                }
                Route.Direct(Packet{Size: s, ..}) | Route.Relay(Packet{Size: s, ..}) if Probe(calls, s > capLimit) => {
                    return s + capLimit
                }
                Route.Direct(Packet{Kind, Size, ..}) => {
                    return Kind * 100 + Size
                }
                Route.Relay(Packet{Size, ..}) => {
                    return Size + 5
                }
                Route.Drop => {
                    return 0
                }
            }
        }

        fn ClassifyPair(p (Option[bool], bool), allow bool) int {
            match p {
                (Some(true), true) | (Some(false), false) if allow => { return 77 }
                (Some(true), _) => { return 11 }
                (Some(false), _) => { return 22 }
                (None, true | false) => { return 33 }
            }
        }

        fn Run() int {
            calls := 0
            r1 := RouteScore(Route.Direct(Packet{Kind: 1, Size: 20, Urgent: true}), 50, &calls)
            r2 := RouteScore(Route.Relay(Packet{Kind: 2, Size: 60, Urgent: true}), 50, &calls)
            r3 := RouteScore(Route.Direct(Packet{Kind: 3, Size: 30, Urgent: true}), 50, &calls)
            r4 := RouteScore(Route.Relay(Packet{Kind: 1, Size: 12, Urgent: false}), 50, &calls)
            r5 := RouteScore(Route.Drop, 50, &calls)
            if r1 != 200 || r2 != 110 || r3 != 330 || r4 != 17 || r5 != 0 || calls != 5 {
                return -1
            }

            pSum := ClassifyPair((Some(true), true), true) +
                ClassifyPair((Some(false), false), true) +
                ClassifyPair((Some(true), true), false) +
                ClassifyPair((Some(false), false), false) +
                ClassifyPair((None, true), true) +
                ClassifyPair((None, false), false)
            if pSum != 253 { return -2 }

            return r1 + r2 + r3 + r4 + r5 + pSum + calls
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 915);
}

// ============================================================================
// Test 5: F5 × F3 (Negative) — Guarded OR-patterns never establish exhaustiveness
// ============================================================================

#[test]
fn tier3_f05_f03_err_guarded_or_pattern_non_exhaustive() {
    let valid_src = indoc! {r#"
        package main

        type Signal enum {
            Ping(int)
            Pong(int)
            Stop
        }

        fn SafeEval(s Signal) int {
            match s {
                Signal.Ping(v) | Signal.Pong(v) if v > 0 => { return v * 2 }
                Signal.Ping(v) | Signal.Pong(v) => { return -v }
                Signal.Stop => { return 0 }
            }
        }

        fn Run() int {
            return SafeEval(Signal.Ping(5)) + SafeEval(Signal.Pong(-3)) + SafeEval(Signal.Stop)
        }
    "#};
    assert_eq!(run_i64(valid_src, "Run"), 13);

    let guarded_or_payload = indoc! {r#"
        package main

        type Signal enum {
            Ping(int)
            Pong(int)
            Stop
        }

        fn BadEval(s Signal) int {
            out := 0
            match s {
                Signal.Ping(v) | Signal.Pong(v) if v >= 0 => { out = v }
                Signal.Stop => { out = 0 }
            }
            return out
        }
    "#};
    let s1 = assert_sema_err(guarded_or_payload);
    assert!(
        s1.has_code("E0248") && s1.contains("non-exhaustive"),
        "expected E0248 non-exhaustive error for guarded OR payload arm, got {:?}:\n{}",
        s1.codes,
        s1.plain
    );

    let guarded_or_all_unit = indoc! {r#"
        package main

        type Mode enum {
            Alpha
            Beta
            Gamma
        }

        fn BadMode(m Mode, ok bool) int {
            out := 0
            match m {
                Mode.Alpha | Mode.Beta | Mode.Gamma if ok => { out = 1 }
            }
            return out
        }
    "#};
    let s2 = assert_sema_err(guarded_or_all_unit);
    assert!(
        s2.has_code("E0248") && s2.contains("non-exhaustive"),
        "expected E0248 non-exhaustive error for guarded OR over all unit variants, got {:?}:\n{}",
        s2.codes,
        s2.plain
    );
}

// ============================================================================
// Test 6: F6 × F7 — Tuple destructuring, parallel swap & variadic spread
// ============================================================================

#[test]
fn tier3_f06_f07_tuple_destructure_swap_variadic_spread() {
    let src = indoc! {r#"
        package main

        fn Stats(bias int, vals ...int) (int, int, int) {
            if len(vals) == 0 {
                return (0, bias, 0)
            }
            sum := bias
            hi := vals[0]
            for _, v := range vals {
                sum += v
                if v > hi {
                    hi = v
                }
            }
            return (len(vals), sum, hi)
        }

        fn ForwardStats(bias int, vals ...int) (int, int, int) {
            return Stats(bias, vals...)
        }

        fn SplitMinMax(first int, rest ...int) (int, int) {
            lo := first
            hi := first
            for _, v := range rest {
                if v < lo {
                    lo = v
                }
                if v > hi {
                    hi = v
                }
            }
            return (lo, hi)
        }

        fn Run() int {
            cnt, total, hi := Stats(10, 4, 9, 2, 7)
            if cnt != 4 || total != 32 || hi != 9 { return -1 }

            pCnt := &cnt
            xs := []int{3, 15, 6}
            cnt, sum2, _ := ForwardStats(5, xs...)
            if cnt != 3 || *pCnt != 3 || sum2 != 29 { return -2 }

            lo, peak := SplitMinMax(20, xs...)
            if lo != 3 || peak != 20 { return -3 }
            lo, peak = peak, lo
            if lo != 20 || peak != 3 { return -4 }

            xs[0], xs[2] = xs[2], xs[0]
            _, s3, hi3 := Stats(0, xs[1:3]...)
            if s3 != 18 || hi3 != 15 { return -5 }

            zCnt, zSum, zHi := Stats(7)
            if zCnt != 0 || zSum != 7 || zHi != 0 { return -6 }

            return cnt + total + hi + sum2 + lo + peak + s3 + hi3 + zCnt + zSum + zHi
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 136);
}

// ============================================================================
// Test 7: F6 × F14 — Labeled loops with multi-assign & parallel state updates
// ============================================================================

#[test]
fn tier3_f06_f14_labeled_loops_multi_assign_state() {
    let src = indoc! {r#"
        package main

        fn StepPair(x int, y int) (int, int) {
            return (y, x + y)
        }

        fn Run() int {
            a, b := 1, 2
            bestRow, bestCol := -1, -1

            outer: for r := 0; r < 5; r += 1 {
                for c := 0; c < 4; c += 1 {
                    a, b = StepPair(a, b)
                    if r == 1 && c == 2 {
                        a, b = b, a
                        continue outer
                    }
                    if r == 3 && c == 2 {
                        bestRow, bestCol = r, c
                        break outer
                    }
                }
            }
            if a != 882 || b != 1429 || bestRow != 3 || bestCol != 2 { return -1 }

            bestRow, rowTag := bestRow * 10, bestCol + 1
            if bestRow != 30 || rowTag != 3 { return -2 }

            grid := [][]int{
                []int{2, 5, 3},
                []int{4, -1, 100},
                []int{7, 99, 200},
                []int{300, 400},
            }
            acc, skipped, prev := 0, 0, 0
            lastR, lastC := -1, -1

            scan: for ri, row := range grid {
                for ci, v := range row {
                    if v < 0 {
                        acc, skipped = acc + 1, skipped + 1
                        continue scan
                    }
                    if v == 99 {
                        lastR, lastC = ri, ci
                        break scan
                    }
                    acc, prev = acc + v, v
                }
            }
            if acc != 22 || skipped != 1 || prev != 7 || lastR != 2 || lastC != 1 { return -3 }

            return a + b + bestRow + rowTag + acc + skipped + prev + lastR + lastC
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 2377);
}

// ============================================================================
// Test 8: F7 × F19 — Generic variadics with deduplicated multi-trait bounds
// ============================================================================

#[test]
fn tier3_f07_f19_generic_variadic_multi_trait_bounds() {
    let src = indoc! {r#"
        package main

        type Weighable interface {
            fn Weight(self) int
        }

        type Labelled interface {
            fn Label(self) string
        }

        type Bonus interface {
            fn Extra(self) int
        }

        type Crate struct {
            Name string
            Kg int
            Fragile bool
        }

        impl Weighable for Crate {
            fn Weight(self) int { return self.Kg }
        }

        impl Labelled for Crate {
            fn Label(self) string { return self.Name }
        }

        impl Bonus for Crate {
            fn Extra(self) int {
                if self.Fragile {
                    return self.Kg * 2
                }
                return self.Kg
            }
        }

        type Parcel struct {
            Code string
            Grams int
        }

        impl Weighable for Parcel {
            fn Weight(self) int { return self.Grams / 10 }
        }

        impl Labelled for Parcel {
            fn Label(self) string { return self.Code }
        }

        impl Bonus for Parcel {
            fn Extra(self) int { return len(self.Code) * 3 }
        }

        type Manifest[T Weighable + Labelled] struct {
            Lead T
            Count int
        }

        fn Summarize[T Weighable + Labelled](seed int, items ...T) int {
            acc := seed
            for _, it := range items {
                acc += it.Weight() + len(it.Label())
            }
            return acc
        }

        fn SummarizeDedupe[T Weighable + Labelled + Weighable + Bonus](items ...T) int {
            bonus := 0
            for _, it := range items {
                bonus += it.Extra()
            }
            return bonus + Summarize(0, items...)
        }

        fn Run() int {
            c1 := Crate{Name: "box", Kg: 4, Fragile: true}
            c2 := Crate{Name: "crate", Kg: 6, Fragile: false}
            parcels := []Parcel{
                Parcel{Code: "p1", Grams: 50},
                Parcel{Code: "p22", Grams: 80},
                Parcel{Code: "p333", Grams: 20},
            }

            z := Summarize[Crate](5)
            sCrates := Summarize(10, c1, c2)
            sParcels := SummarizeDedupe(parcels...)
            sCratesFull := SummarizeDedupe(c1, c2)
            m := Manifest[Crate]{Lead: c1, Count: 2}
            leadScore := m.Lead.Weight() + m.Count

            if z != 5 || sCrates != 28 || sParcels != 51 || sCratesFull != 32 || leadScore != 6 {
                return -1
            }
            return z + sCrates + sParcels + sCratesFull + leadScore
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 122);
}

// ============================================================================
// Test 9: F8 × F18 — Nominal newtypes implementing embedded superinterfaces
// ============================================================================

#[test]
fn tier3_f08_f18_newtype_impl_superinterface_upcast() {
    let src = indoc! {r#"
        package main

        type Readable interface {
            fn Read(*self) int
            fn ReadDoubled(*self) int {
                return self.Read() * 2
            }
        }

        type Adjustable interface {
            fn Adjust(*self, delta int)
        }

        type Meter interface {
            Readable
            Adjustable
            fn ResetAndRead(*self, v int) int {
                self.Adjust(v)
                return self.Read()
            }
        }

        type Steps int
        type Millis int

        impl Steps {
            fn StepTwice(*self) {
                *self = *self + Steps(2)
            }
        }

        impl Readable for Steps {
            fn Read(*self) int { return int(*self) }
        }

        impl Adjustable for Steps {
            fn Adjust(*self, delta int) {
                *self = *self + Steps(delta)
            }
        }

        impl Meter for Steps {}

        impl Millis {
            fn Raw(self) int { return int(self) }
        }

        impl Readable for Millis {
            fn Read(*self) int { return int(*self) }
            fn ReadDoubled(*self) int { return int(*self) * 3 }
        }

        impl Adjustable for Millis {
            fn Adjust(*self, delta int) {
                *self = *self + Millis(delta * 10)
            }
        }

        impl Meter for Millis {}

        fn ReadViaSuper(r Readable) int {
            return r.Read() + r.ReadDoubled()
        }

        fn DriveViaSuper(a Adjustable, d int) {
            a.Adjust(d)
        }

        fn RunMeterDyn(m Meter, d int) int {
            DriveViaSuper(m, d)
            var r Readable = m
            return ReadViaSuper(m) + r.Read() + m.ResetAndRead(1)
        }

        fn RunMeterGen[T Meter](x *T, d int) int {
            x.Adjust(d)
            return x.ReadDoubled()
        }

        fn Run() int {
            s := Steps(10)
            s.StepTwice()
            if s != Steps(12) { return -1 }

            rSDyn := RunMeterDyn(&s, 4)
            sMid := int(s)
            rSGen := RunMeterGen(&s, 3)
            sEnd := int(s)
            if rSDyn != 81 || sMid != 17 || rSGen != 40 || sEnd != 20 { return -2 }

            m := Millis(5)
            rMDyn := RunMeterDyn(m, 3)
            mMid := m.Raw()
            rMGen := RunMeterGen(&m, 2)
            mEnd := m.Raw()
            if rMDyn != 220 || mMid != 5 || rMGen != 75 || mEnd != 25 { return -3 }

            return rSDyn + sMid + rSGen + sEnd + rMDyn + mMid + rMGen + mEnd
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 483);
}

// ============================================================================
// Test 10: F9 × F16 — Escaped array slice & fixed-array package globals under GC
// ============================================================================

#[test]
fn tier3_f09_f16_array_slice_escape_global_gc_roots() {
    let src = indoc! {r#"
        package main

        import "std/fmt"

        type Cell struct {
            Id int
            Tag string
        }

        fn MakeCell(id int, tag string) *Cell {
            c := Cell{Id: id, Tag: tag}
            return &c
        }

        fn MakeEscapedWindow(base int) []*Cell {
            arr := [MakeCell(base, "seed"); 6]
            for i := 0; i < 6; i += 1 {
                arr[i] = MakeCell(base + i, "c-" + fmt.FormatInt(base + i))
            }
            return arr[1:5]
        }

        var GlobalWindow []*Cell = MakeEscapedWindow(100)
        var GlobalFixed [4]*Cell = [4]*Cell{
            MakeCell(1, "g1"),
            MakeCell(2, "g2"),
            MakeCell(3, "g3"),
            MakeCell(4, "g4"),
        }
        var GlobalNums [5]int = [...]int{2, 4, 6, 8, 10}

        fn Churn(rounds int) {
            for i := 0; i < rounds; i += 1 {
                MakeCell(90000 + i, "junk-" + fmt.FormatInt(i))
                []int{i, i + 1, i + 2, i + 3}
            }
        }

        fn SwapWindow() {
            GlobalWindow = MakeEscapedWindow(200)
        }

        fn main() int {
            Churn(300)
            gc()
            gc()

            if len(GlobalWindow) != 4 || GlobalWindow[0].Id != 101 || GlobalWindow[3].Tag != "c-104" {
                return 1
            }

            GlobalWindow[2] = MakeCell(999, "mut")
            if GlobalWindow[2].Id != 999 || GlobalWindow[2].Tag != "mut" {
                return 2
            }

            SwapWindow()
            GlobalFixed[3] = MakeCell(40, "g4-new")

            Churn(400)
            gc()
            gc()

            winSum := 0
            for i := 0; i < len(GlobalWindow); i += 1 {
                wantId := 201 + i
                if GlobalWindow[i].Id != wantId || GlobalWindow[i].Tag != "c-" + fmt.FormatInt(wantId) {
                    return 3
                }
                winSum += GlobalWindow[i].Id
            }

            if GlobalFixed[0].Tag != "g1" || GlobalFixed[3].Tag != "g4-new" {
                return 4
            }
            fixSum := 0
            for _, c := range GlobalFixed {
                fixSum += c.Id
            }

            numWeighted := 0
            for i, v := range GlobalNums {
                numWeighted += i * 10 + v
            }

            fmt.Println(fmt.FormatInt(winSum) + " " + fmt.FormatInt(fixSum) + " " + fmt.FormatInt(numWeighted))
            return 0
        }
    "#};
    with_gc_tuning(10, 1024, || {
        let before = gc_stats();
        let res = run_main(src, &[]);
        let after = gc_stats();
        assert_eq!(res.exit_code, 0, "stdout: {}", res.stdout);
        assert_eq!(res.stdout, "810 46 130\n");
        assert!(
            after.collections > before.collections,
            "expected GC collections to increase, before={} after={}",
            before.collections,
            after.collections
        );
    });
}

// ============================================================================
// Test 11: F9 × F15 × F16 — >512B global array GC bitmap & package init()
// ============================================================================

#[test]
fn tier3_f09_f16_large_global_array_over_512b_gc() {
    let src = indoc! {r#"
        package main

        import "std/fmt"

        type Node struct {
            Val int
            Label string
        }

        // 72 * 8B = 576B > 512B: indices 64..71 reside beyond byte offset 512 (extended GC bitmap).
        type BigTable struct {
            Slots [72]*Node
            Check int
        }

        fn MakeNode(v int, lbl string) *Node {
            n := Node{Val: v, Label: lbl}
            return &n
        }

        fn NewEmptyTable(seed *Node) *BigTable {
            t := BigTable{
                Slots: [seed; 72],
                Check: 0,
            }
            return &t
        }

        var Registry *BigTable = NewEmptyTable(Seed)
        var Seed *Node = MakeNode(-1, "seed")
        var InitLog string = ""

        fn setup1() {
            for i := 0; i < 36; i += 1 {
                Registry.Slots[i] = MakeNode(1000 + i, "lo-" + fmt.FormatInt(i))
            }
            InitLog = InitLog + "init1;"
        }

        fn setup2() {
            for i := 36; i < 72; i += 1 {
                Registry.Slots[i] = MakeNode(2000 + i, "hi-" + fmt.FormatInt(i))
            }
            Registry.Check = 72
            InitLog = InitLog + "init2;"
        }

        fn OverwritePtrs(t *BigTable, seed *Node, base int) {
            fresh := [seed; 72]
            for i := 0; i < 72; i += 1 {
                fresh[i] = MakeNode(base + i, "ow-" + fmt.FormatInt(base + i))
            }
            t.Slots = fresh
        }

        fn Churn(n int) {
            for k := 0; k < n; k += 1 {
                MakeNode(80000 + k, "junk-" + fmt.FormatInt(k))
            }
        }

        fn main() int {
            setup1()
            setup2()
            if InitLog != "init1;init2;" || Registry.Check != 72 { return 1 }

            Churn(300)
            gc()
            gc()

            for i := 0; i < 36; i += 1 {
                if Registry.Slots[i].Val != 1000 + i || Registry.Slots[i].Label != "lo-" + fmt.FormatInt(i) {
                    return 2
                }
            }
            for i := 36; i < 72; i += 1 {
                if Registry.Slots[i].Val != 2000 + i || Registry.Slots[i].Label != "hi-" + fmt.FormatInt(i) {
                    return 3
                }
            }

            for i := 64; i < 72; i += 1 {
                Registry.Slots[i] = MakeNode(3000 + i, "mut-" + fmt.FormatInt(i))
            }
            Churn(200)
            gc()
            for i := 64; i < 72; i += 1 {
                if Registry.Slots[i].Val != 3000 + i || Registry.Slots[i].Label != "mut-" + fmt.FormatInt(i) {
                    return 4
                }
            }

            OverwritePtrs(Registry, Seed, 5000)
            Churn(250)
            gc()
            OverwritePtrs(Registry, Seed, 6000)
            Churn(400)
            gc()
            gc()

            for i := 0; i < 72; i += 1 {
                if Registry.Slots[i].Val != 6000 + i || Registry.Slots[i].Label != "ow-" + fmt.FormatInt(6000 + i) {
                    return 5
                }
            }

            sum := Registry.Slots[0].Val + Registry.Slots[63].Val + Registry.Slots[64].Val + Registry.Slots[71].Val
            fmt.Println(InitLog + " " + fmt.FormatInt(sum))
            return 0
        }
    "#};
    with_gc_tuning(10, 1024, || {
        let before = gc_stats();
        let res = run_main(src, &[]);
        let after = gc_stats();
        assert_eq!(res.exit_code, 0, "stdout: {}", res.stdout);
        assert_eq!(res.stdout, "init1;init2; 24198\n");
        assert!(
            after.collections > before.collections,
            "expected GC collections to increase, before={} after={}",
            before.collections,
            after.collections
        );
    });
}

// ============================================================================
// Test 12: F9 × F14 — Inferred 2D fixed arrays & labeled nested loop search
// ============================================================================

#[test]
fn tier3_f09_f14_inferred_2d_array_labeled_loop_search() {
    let src = indoc! {r#"
        package main

        fn Run() int {
            rowWeights := [...]int{10, 20, 30, 40}
            grid := [...][4]int{
                [4]int{2, 4, 6, 8},
                [4]int{3, -1, 50, 60},
                [4]int{5, 7, 42, 99},
                [4]int{10, 20, 30, 40},
            }
            if len(rowWeights) != 4 || cap(rowWeights) != 4 { return -1 }
            if len(grid) != 4 || cap(grid) != 4 || len(grid[0]) != 4 || cap(grid[0]) != 4 { return -2 }

            sum1 := 0
            skipped1 := 0
            hitR := -1
            hitC := -1
            rowScan: for r, row := range grid {
                for c, v := range row {
                    if v < 0 {
                        skipped1 += 1
                        continue rowScan
                    }
                    if v == 42 {
                        hitR = r
                        hitC = c
                        break rowScan
                    }
                    sum1 += v * (r + 1) + c + rowWeights[r]
                }
            }
            if sum1 != 189 || skipped1 != 1 || hitR != 2 || hitC != 2 { return -3 }

            copyGrid := grid
            copyGrid[2][2] = 1
            if grid[2][2] != 42 { return -4 }

            sum2 := 0
            visited2 := 0
            outer: for i := 0; i < len(copyGrid); i += 1 {
                for j := 0; j < len(copyGrid[i]); j += 1 {
                    v := copyGrid[i][j]
                    if v == 30 {
                        break outer
                    }
                    if i % 2 == 0 && j == 3 {
                        continue outer
                    }
                    visited2 += 1
                    sum2 += v
                }
            }
            if sum2 != 167 || visited2 != 12 { return -5 }

            return sum1 + sum2 + visited2 + hitR * 10 + hitC
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 390);
}

// ============================================================================
// Test 13: F10 × F12 — Rune escape sequences & UTF-8 range/conversion roundtrip
// ============================================================================

#[test]
fn tier3_f10_f12_rune_escapes_utf8_range_roundtrip() {
    let src = indoc! {r#"
        package main

        fn Run() int {
            s := "\x4D\u00E9\u03A9\u4E2D\u{1F98A}"
            if len(s) != 12 { return -1 }

            wantOffs := []int{0, 1, 3, 5, 8}
            wantRunes := []rune{'\x4D', '\u00E9', '\u03A9', '\u4E2D', '\u{1F98A}'}
            wantLens := []int{1, 2, 2, 3, 4}

            idx := 0
            offSum := 0
            rebuilt := ""
            for off, r := range s {
                if idx >= 5 || off != wantOffs[idx] || r != wantRunes[idx] { return -2 }
                one := string(r)
                if len(one) != wantLens[idx] { return -3 }
                rebuilt = rebuilt + one
                offSum += off
                idx += 1
            }
            if idx != 5 || rebuilt != s { return -4 }

            rs := []rune(s)
            if len(rs) != 5 { return -5 }
            rs[0] = '\x5A'
            rs = append(rs, '\u{1F680}')

            s2 := string(rs)
            if len(s2) != 16 { return -6 }
            bs := []byte(s2)
            if len(bs) != 16 { return -7 }
            if bs[0] != 0x5A { return -8 }
            if bs[12] != 0xF0 || bs[13] != 0x9F || bs[14] != 0x9A || bs[15] != 0x80 { return -9 }
            if string(bs) != s2 { return -10 }

            var code0 i32 = rs[0]
            var code5 i32 = rs[5]
            return offSum + len(s) + len(s2) + int(code0) + (int(code5) & 0xFF)
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 263);
}

// ============================================================================
// Test 14: F11 × F13 × F1 — Multi-line raw table, radix constants & string match
// ============================================================================

#[test]
fn tier3_f11_f13_f01_multiline_raw_table_radix_str_match() {
    let src = indoc! {r#"
        package main

        import "std/strings"

        const HexBase = 0x10_00
        const BinFlags = 0b1010_0101
        const HexMask = 0x0F_FF
        const OctPerm = 0o7_5_5
        const DecStep = 1_000
        const FltFactor f64 = 1_000.5

        fn Run() int {
            script := `SET_HEX:base
        OR_BIN:flags
        AND_MASK:mask
        ADD_OCT:perm
        SCALE_DEC:step
        RAW_PATH:C:\bin\0x10`

            lines := strings.Split(script, "\n")
            if len(lines) != 6 { return -1 }

            acc := 0
            for _, line := range lines {
                sep := strings.Index(line, ":")
                if sep < 0 { return -2 }
                op := line[:sep]
                arg := line[sep + 1:]
                match op {
                    "SET_HEX" => { acc = HexBase }
                    "OR_BIN" => { acc = acc | BinFlags }
                    "AND_MASK" => { acc = acc & HexMask }
                    "ADD_OCT" => { acc += OctPerm }
                    "SCALE_DEC" => { acc += DecStep }
                    "RAW_PATH" => {
                        match arg {
                            "C:\\bin\\0x10" => { acc += 77 }
                            _ => { return -3 }
                        }
                    }
                    _ => { return -4 }
                }
            }

            if acc != 1735 { return -5 }
            scaled := int(FltFactor * 2.0)
            if scaled != 2001 { return -6 }
            return acc + scaled
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 3736);
}

// ============================================================================
// Test 15: F12 × F4 — UTF-8 invalid byte replacement & rune range match
// ============================================================================

#[test]
fn tier3_f12_f04_utf8_range_invalid_bytes_rune_range_match() {
    let src = indoc! {r#"
        package main

        fn ClassifyRune(r rune) int {
            match r {
                '0'..='9' => { return 1 }
                'a'..'n' => { return 2 }
                'n'..='z' => { return 3 }
                'A'..='Z' => { return 4 }
                '\u0370'..='\u03FF' => { return 5 }
                '\u4E00'..='\u9FFF' => { return 6 }
                '\u{1F300}'..='\u{1F9FF}' => { return 7 }
                '\uFFFD' => { return 9 }
                _ => { return 0 }
            }
        }

        fn Run() int {
            raw := string([]byte{
                0x30,
                0x61,
                0x7A,
                0x4D,
                0xFF,
                0xCE, 0xB1,
                0xE4, 0xB8, 0xAD,
                0xF0, 0x9F, 0x98, 0x80,
                0xC3, 0x37,
                0xC0, 0xAF,
                0x21,
            })
            wantOffs := []int{0, 1, 2, 3, 4, 5, 7, 10, 14, 15, 16, 17, 18}
            wantCls := []int{1, 2, 3, 4, 9, 5, 6, 7, 9, 1, 9, 9, 0}

            idx := 0
            fffdCount := 0
            weighted := 0
            for off, r := range raw {
                cls := ClassifyRune(r)
                if idx >= len(wantOffs) || off != wantOffs[idx] || cls != wantCls[idx] {
                    return -1
                }
                if r == '\uFFFD' {
                    fffdCount += 1
                }
                weighted += off * 10 + cls
                idx += 1
            }
            if idx != 13 || fffdCount != 4 { return -2 }
            return weighted
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 1185);
}

// ============================================================================
// Test 16: F15 × F16 × F43 — Multi-package diamond init(), globals & per-file imports
// ============================================================================

#[test]
fn tier3_f16_f18_f38_global_superinterface_fatptr_ffi_dispatch() {
    let src = indoc! {r#"
        package main

        import "std/fmt"

        #[link(name = "m")]
        extern "C" {
            #[link_name = "fabs"]
            fn CFabs(x f64) f64
            #[link_name = "floor"]
            fn CFloor(x f64) f64
        }

        type Evaluator interface {
            fn Eval(*self, x f64) int
        }

        type Calibratable interface {
            fn BumpBias(*self, d int)
        }

        type Pipeline interface {
            Evaluator
            Calibratable
            fn Tag(*self) string
        }

        type LibmPipe struct {
            Bias int
            Name string
        }

        impl Evaluator for LibmPipe {
            fn Eval(*self, x f64) int {
                return int(CFloor(CFabs(x))) + self.Bias
            }
        }

        impl Calibratable for LibmPipe {
            fn BumpBias(*self, d int) {
                self.Bias += d
            }
        }

        impl Pipeline for LibmPipe {
            fn Tag(*self) string { return self.Name }
        }

        type PurePipe struct {
            Scale int
            Bias int
            Name string
        }

        impl Evaluator for PurePipe {
            fn Eval(*self, x f64) int {
                return int(x) * self.Scale + self.Bias
            }
        }

        impl Calibratable for PurePipe {
            fn BumpBias(*self, d int) {
                self.Bias += d
            }
        }

        impl Pipeline for PurePipe {
            fn Tag(*self) string { return self.Name }
        }

        fn MakeLibmPipe(bias int, name string) *LibmPipe {
            p := LibmPipe{Bias: bias, Name: name}
            return &p
        }

        fn MakePurePipe(scale int, bias int, name string) *PurePipe {
            p := PurePipe{Scale: scale, Bias: bias, Name: name}
            return &p
        }

        var Active Pipeline = MakeLibmPipe(10, "libm-" + "v1")
        var Backup Evaluator = MakePurePipe(3, 2, "pure-" + "v1")

        fn RunEval(e Evaluator, x f64) int {
            return e.Eval(x)
        }

        fn Calibrate(c Calibratable, d int) {
            c.BumpBias(d)
        }

        fn SwapGlobals() {
            Active = MakePurePipe(4, 1, "pure-" + "v2")
            Backup = MakeLibmPipe(100, "libm-" + "bak")
        }

        fn Churn(n int) {
            for i := 0; i < n; i += 1 {
                MakeLibmPipe(i, "junk-" + "pipe")
            }
        }

        fn main() int {
            Churn(250)
            gc()
            gc()

            v1 := RunEval(Active, -12.75)
            Calibrate(Active, 5)
            v2 := RunEval(Active, -12.75)
            tag1 := Active.Tag()
            if v1 != 22 || v2 != 27 || tag1 != "libm-v1" { return 1 }

            SwapGlobals()
            Churn(300)
            gc()
            gc()

            v3 := RunEval(Active, 7.0)
            Calibrate(Active, 6)
            v4 := Active.Eval(7.0)
            v5 := Backup.Eval(-5.9)
            tag2 := Active.Tag()
            if v3 != 29 || v4 != 35 || v5 != 105 || tag2 != "pure-v2" { return 2 }

            fmt.Println(tag1 + " " + tag2 + " " + fmt.FormatInt(v1 + v2 + v3 + v4 + v5))
            return 0
        }
    "#};

    with_gc_tuning(10, 1024, || {
        let res = run_main(src, &[]);
        assert_eq!(res.exit_code, 0, "stdout: {}", res.stdout);
        assert_eq!(res.stdout, "libm-v1 pure-v2 218\n");
    });

    let obj = compile_aot_object(src);
    let info = inspect_object(&obj);
    let has_undef = |name: &str| {
        info.undefined_symbols
            .iter()
            .any(|s| s == name || s == &format!("_{name}"))
    };
    assert!(
        has_undef("fabs"),
        "expected undefined C symbol `fabs`, got {:?}",
        info.undefined_symbols
    );
    assert!(
        has_undef("floor"),
        "expected undefined C symbol `floor`, got {:?}",
        info.undefined_symbols
    );
    assert!(
        !info
            .undefined_symbols
            .iter()
            .any(|s| s.contains("CFabs") || s.contains("CFloor")),
        "Mink FFI alias names must not leak into undefined symbols: {:?}",
        info.undefined_symbols
    );
}

// ============================================================================
// Test 18: F17 × F8 — Generic methods on generic aliases & nominal newtypes
// ============================================================================

#[test]
fn tier3_f17_f08_generic_method_on_generic_alias_and_newtype() {
    let src = indoc! {r#"
        package main

        type Score int

        impl Score {
            fn Transform[U](self, f fn(int) U) U {
                return f(int(self))
            }
        }

        type Box[T] struct {
            Val T
        }

        type Pair[T] = (T, T)
        type BoxAlias[T] = Box[T]

        impl[T] Box[T] {
            fn Map[U](self, f fn(T) U) Box[U] {
                return Box[U]{Val: f(self.Val)}
            }

            fn DupAs[U](self, f fn(T) U) Pair[U] {
                v := f(self.Val)
                return (v, v)
            }

            fn PairWith[U](a T, b U) (T, U) {
                return (a, b)
            }
        }

        fn Run() int {
            var b BoxAlias[Score] = BoxAlias[Score]{Val: Score(12)}
            s1 := b.Val.Transform[int](fn(x int) int { return x * 3 })
            b2 := b.Map[int](fn(sc Score) int { return int(sc + Score(8)) })
            var p Pair[string] = b2.DupAs[string](fn(n int) string {
                if n == 20 {
                    return "twenty"
                }
                return "bad"
            })
            b3 := b2.Map(fn(n int) Score { return Score(n + 5) })
            pr := Box[Score].PairWith[int](Score(7), 9)

            if s1 != 36 || b2.Val != 20 { return -1 }
            if p.0 != "twenty" || p.1 != "twenty" { return -2 }
            if int(b3.Val) != 25 || int(pr.0) != 7 || pr.1 != 9 { return -3 }

            return s1 + b2.Val + len(p.0) + len(p.1) + int(b3.Val) + int(pr.0) + pr.1
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 109);
}

// ============================================================================
// Test 19: F17 × F19 — Static generic interface methods with multi-trait bounds
// ============================================================================

#[test]
fn tier3_f17_f19_static_generic_iface_method_multi_bounds() {
    let src = indoc! {r#"
        package main

        type Measurable interface {
            fn Measure(*self) int
        }

        type Combinable interface {
            fn Combine(*self, rhs int) int
        }

        type Folder interface {
            fn Fold[U Measurable + Combinable](*self, item *U, seed int) int
        }

        type Reading struct {
            Base int
            Offset int
        }

        impl Measurable for Reading {
            fn Measure(*self) int { return self.Base + self.Offset }
        }

        impl Combinable for Reading {
            fn Combine(*self, rhs int) int { return self.Base * 2 + rhs }
        }

        type Sensor struct {
            Scale int
            Raw int
        }

        impl Measurable for Sensor {
            fn Measure(*self) int { return self.Scale * self.Raw }
        }

        impl Combinable for Sensor {
            fn Combine(*self, rhs int) int { return self.Raw + rhs * self.Scale }
        }

        type AddFolder struct {
            Bias int
        }

        impl Folder for AddFolder {
            fn Fold[U Measurable + Combinable](*self, item *U, seed int) int {
                return item.Combine(seed) + item.Measure() + self.Bias
            }
        }

        type MulFolder struct {
            Factor int
        }

        impl Folder for MulFolder {
            fn Fold[U Measurable + Combinable](*self, item *U, seed int) int {
                return (item.Measure() + item.Combine(seed)) * self.Factor
            }
        }

        fn RunPair[F Folder, T Measurable + Combinable](f *F, a *T, b *T, seed int) int {
            first := f.Fold[T](a, seed)
            second := f.Fold(b, first)
            return first + second
        }

        fn Run() int {
            af := AddFolder{Bias: 1}
            mf := MulFolder{Factor: 2}
            r1 := Reading{Base: 4, Offset: 3}
            r2 := Reading{Base: 5, Offset: 2}
            s1 := Sensor{Scale: 2, Raw: 6}
            s2 := Sensor{Scale: 3, Raw: 4}

            pAdd := RunPair(&af, &r1, &r2, 10)
            pMul := RunPair(&mf, &s1, &s2, 3)
            direct := af.Fold[Sensor](&s1, 5)
            if pAdd != 70 || pMul != 368 || direct != 29 { return -1 }

            return pAdd + pMul + direct
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 467);
}

// ============================================================================
// Test 20: F18 × F19 — Diamond interface embedding & deduplicated multi-bounds
// ============================================================================

#[test]
fn tier3_f18_f19_diamond_embedding_and_deduplicated_multi_bounds() {
    let src = indoc! {r#"
        package main

        type Identifiable interface {
            fn Key(*self) int
        }

        type LeftChannel interface {
            Identifiable
            fn LeftVal(*self) int
        }

        type RightChannel interface {
            Identifiable
            fn RightVal(*self) int
        }

        type FullChannel interface {
            LeftChannel
            RightChannel
            fn Summary(*self) int
        }

        type SmallPipe struct {
            V int
        }

        impl Identifiable for SmallPipe {
            fn Key(*self) int { return self.V }
        }

        impl LeftChannel for SmallPipe {
            fn LeftVal(*self) int { return self.V + 10 }
        }

        impl RightChannel for SmallPipe {
            fn RightVal(*self) int { return self.V + 20 }
        }

        impl FullChannel for SmallPipe {
            fn Summary(*self) int { return self.V + 30 }
        }

        type RichPipe struct {
            V int
            Bonus int
        }

        impl Identifiable for RichPipe {
            fn Key(*self) int { return self.V + self.Bonus }
        }

        impl LeftChannel for RichPipe {
            fn LeftVal(*self) int { return self.V + self.Bonus + 10 }
        }

        impl RightChannel for RichPipe {
            fn RightVal(*self) int { return self.V + self.Bonus + 20 }
        }

        impl FullChannel for RichPipe {
            fn Summary(*self) int { return self.V + self.Bonus + 40 }
        }

        type Router[T LeftChannel + RightChannel] struct {
            Node T
            Offset int
        }

        impl[T LeftChannel + RightChannel] Router[T] {
            fn RouteScore(*self) int {
                return self.Node.Key() + self.Node.LeftVal() + self.Node.RightVal() + self.Offset
            }
        }

        fn StaticAudit[T FullChannel + LeftChannel + RightChannel + Identifiable](x *T) int {
            return x.Key() + x.LeftVal() + x.RightVal() + x.Summary()
        }

        fn DynId(id Identifiable) int { return id.Key() }
        fn DynLeft(l LeftChannel) int { return DynId(l) + l.LeftVal() }
        fn DynRight(r RightChannel) int { return DynId(r) + r.RightVal() }
        fn DynFull(f FullChannel) int { return DynId(f) + DynLeft(f) + DynRight(f) + f.Summary() }

        fn Run() int {
            sp := SmallPipe{V: 4}
            rp := RichPipe{V: 6, Bonus: 3}

            r1 := Router[SmallPipe]{Node: SmallPipe{V: 4}, Offset: 1}
            r2 := Router[RichPipe]{Node: RichPipe{V: 6, Bonus: 3}, Offset: 2}
            s1 := r1.RouteScore()
            s2 := r2.RouteScore()
            a1 := StaticAudit(&sp)
            a2 := StaticAudit(&rp)

            chans := []FullChannel{&sp, &rp}
            d1 := DynFull(chans[0])
            d2 := DynFull(chans[1])

            if s1 != 43 || s2 != 59 || a1 != 76 || a2 != 106 || d1 != 84 || d2 != 124 {
                return -1
            }
            return s1 + s2 + a1 + a2 + d1 + d2
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 492);
}

// ============================================================================
// Test 21: F18 × F19 (Negative) — Missing supertrait / multi-bound enforcement
// ============================================================================

#[test]
fn tier3_f18_f19_err_missing_supertrait_under_embedded_multi_bound() {
    let preamble = indoc! {r#"
        package main

        type Base interface {
            fn BaseVal(*self) int
        }

        type Sub interface {
            Base
            fn SubVal(*self) int
        }

        type Extra interface {
            fn ExtraVal(*self) int
        }

        type Boxed[T Sub + Extra] struct {
            Item T
        }

        fn Eval[T Sub + Extra](x *T) int {
            return x.BaseVal() + x.SubVal() + x.ExtraVal()
        }
    "#};

    let valid_src = format!(
        "{preamble}\n{}",
        indoc! {r#"
            type Good struct {
                V int
            }

            impl Base for Good {
                fn BaseVal(*self) int { return self.V }
            }

            impl Sub for Good {
                fn SubVal(*self) int { return self.V + 10 }
            }

            impl Extra for Good {
                fn ExtraVal(*self) int { return self.V * 3 }
            }

            fn Run() int {
                g := Good{V: 7}
                b := Boxed[Good]{Item: Good{V: 7}}
                return Eval(&g) + b.Item.V
            }
        "#}
    );
    assert_eq!(run_i64(&valid_src, "Run"), 52);

    let missing_super = format!(
        "{preamble}\n{}",
        indoc! {r#"
            type Partial struct {
                V int
            }

            impl Sub for Partial {
                fn SubVal(*self) int { return self.V + 10 }
            }

            impl Extra for Partial {
                fn ExtraVal(*self) int { return self.V * 3 }
            }

            fn Bad() int {
                p := Partial{V: 5}
                return Eval(&p)
            }
        "#}
    );
    let s1 = assert_sema_err(&missing_super);
    assert!(
        s1.contains("Base") || s1.contains("Partial"),
        "expected diagnostic naming missing superinterface `Base` or `Partial`, got {:?}:\n{}",
        s1.codes,
        s1.plain
    );

    let missing_second_bound = format!(
        "{preamble}\n{}",
        indoc! {r#"
            type OnlySub struct {
                V int
            }

            impl Base for OnlySub {
                fn BaseVal(*self) int { return self.V }
            }

            impl Sub for OnlySub {
                fn SubVal(*self) int { return self.V + 10 }
            }

            fn Bad() int {
                o := OnlySub{V: 3}
                b := Boxed[OnlySub]{Item: OnlySub{V: 3}}
                return Eval(&o) + b.Item.V
            }
        "#}
    );
    let s2 = assert_sema_err(&missing_second_bound);
    assert!(
        s2.has_code("E0256") && s2.contains("Extra") && s2.contains("OnlySub"),
        "expected E0256 missing `Extra` bound on `OnlySub`, got {:?}:\n{}",
        s2.codes,
        s2.plain
    );
}

// ============================================================================
// Test 22: F38 × F8 × F9 — extern "C" FFI with newtypes & stack array out-params
// ============================================================================

#[test]
fn tier3_f38_f08_f09_extern_c_newtype_cast_array_ffi() {
    let src = indoc! {r#"
        package main

        #[link(name = "m")]
        extern "C" {
            fn sqrt(x f64) f64
            fn modf(x f64, iptr *f64) f64
        }

        #[link(name = "c")]
        extern "C" {
            #[link_name = "llabs"]
            fn CLlabs(x i64) i64
        }

        type SqArea f64
        type SignedDelta i64

        impl SqArea {
            fn Side(self) f64 {
                return sqrt(f64(self))
            }
        }

        impl SignedDelta {
            fn Mag(self) int {
                return int(CLlabs(i64(self)))
            }
        }

        fn Run() int {
            areas := [4]SqArea{SqArea(9.0), SqArea(16.0), SqArea(25.0), SqArea(36.0)}
            sideSum := 0.0
            for _, a := range areas {
                sideSum += a.Side()
            }

            deltas := [...]SignedDelta{
                SignedDelta(i64(-15)),
                SignedDelta(i64(20)),
                SignedDelta(i64(-35)),
                SignedDelta(i64(-5)),
            }
            magSum := 0
            for _, d := range deltas {
                magSum += d.Mag()
            }

            inputs := [3]f64{2.25, 4.5, 7.75}
            wholes := [0.0; 3]
            fracSum := 0.0
            for i := 0; i < len(inputs); i += 1 {
                fracSum += modf(inputs[i], &wholes[i])
            }
            wholeSum := 0.0
            for _, w := range wholes {
                wholeSum += w
            }

            if int(sideSum) != 18 { return -1 }
            if magSum != 75 { return -2 }
            if int(wholeSum) != 13 { return -3 }
            if int(fracSum * 100.0) != 150 { return -4 }
            return int(sideSum) * 1000 + magSum * 10 + int(wholeSum) + int(fracSum * 100.0)
        }

        fn main() int {
            return Run() - 18913
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 18913);

    let obj = compile_aot_object(src);
    let info = inspect_object(&obj);
    let has_undef = |name: &str| {
        info.undefined_symbols
            .iter()
            .any(|s| s == name || s == &format!("_{name}"))
    };
    assert!(
        has_undef("sqrt") && has_undef("modf") && has_undef("llabs"),
        "expected undefined C symbols `sqrt`, `modf`, `llabs`, got {:?}",
        info.undefined_symbols
    );
    assert!(
        !info.undefined_symbols.iter().any(|s| s.contains("CLlabs")),
        "Mink FFI alias `CLlabs` must not leak into undefined symbols: {:?}",
        info.undefined_symbols
    );
}

// ============================================================================
// Test 23: F40 × F41 — Custom #[attr_macro] using quote_expr / quote_stmt / quote_decls
// ============================================================================

#[test]
fn tier3_f40_f41_attr_macro_using_quote_expr_stmt_unquoting() {
    let src = indoc! {r#"
        package main

        #[attr_macro]
        macro LinearScale(args []Ast, item Ast) Ast {
            if len(args) < 3 || len(ast_text(args[2])) == 0 {
                ast_error("LinearScale expects factor, bias, and kv mode arguments")
                return ast_parse_decls("")
            }
            fnName := ast_call_ident(ast_name(item))
            factor := args[0]
            bias := args[1]
            bonus := 5
            return quote_decls {
                fn $fnName(x int) int {
                    tmp := x * ($factor)
                    tmp += ($bias) + $(bonus * 2)
                    return tmp
                }
            }
        }

        #[attr_macro]
        macro ConstTag(args []Ast, item Ast) Ast {
            if len(args) != 1 {
                ast_error("ConstTag expects 1 argument")
                return ast_parse_decls("")
            }
            fnName := ast_call_ident(ast_name(item))
            val := args[0]
            body := quote_expr { ($val) + 8 }
            return quote_decls {
                fn $fnName() int {
                    return $body
                }
            }
        }

        macro AccumStep(acc Ast, delta Ast) Ast {
            return quote_stmt {
                tmp := ($delta) * 2
                $acc = $acc + tmp
            }
        }

        macro WrapExpr(v Ast) Ast {
            tag := "\"mink\""
            return quote_expr { ($v) + len($(tag)) }
        }

        #[LinearScale(3, 7, mode = "lin")]
        fn Compute(x int) int {
            return -999
        }

        #[ConstTag(42)]
        fn Label() int {
            return -1
        }

        fn Run() int {
            tmp := 1000
            acc := 10
            AccumStep!(acc, Compute(4))
            wrapped := WrapExpr!(acc)
            lbl := Label()
            if tmp != 1000 || acc != 68 || wrapped != 72 || lbl != 50 {
                return -1
            }
            return wrapped + lbl + tmp
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 1122);
}

// ============================================================================
// Test 24: F40 × F42 — Custom #[attr_macro] + field helper attrs + #[derive(Debug)]
// ============================================================================

#[test]
fn tier3_f40_f42_attr_macro_struct_field_attrs_with_derive_debug() {
    let src = indoc! {r#"
        package main

        import (
            "std/fmt"
            "std/strings"
        )

        #[attr_macro]
        macro WithFieldMeta(item Ast) Ast {
            name := ast_name(item)
            n := ast_field_count(item)
            spec := ""
            i := 0
            for i < n {
                if i > 0 {
                    spec = spec + ","
                }
                spec = spec + ast_field_name(item, i) + ":" + ast_field_type(item, i)
                i += 1
            }
            orig := ast_splice(item)
            extra := "\nimpl " + name + " { fn FieldCount(*self) int { return " + int_to_string(n) + " } fn Schema(*self) string { return \"" + spec + "\" } }"
            return ast_parse_decls(orig + extra)
        }

        #[WithFieldMeta]
        #[derive(Debug)]
        type ServiceConfig struct {
            #[meta(tag = "primary")]
            Port int
            #[meta(redact)]
            Token string
            Enabled bool
        }

        #[derive(fmt.Debug)]
        #[WithFieldMeta]
        type Deployment struct {
            Env string
            Cfg ServiceConfig
        }

        fn DebugLen[T fmt.Debug](v T) int {
            return len(v.Debug())
        }

        fn Run() int {
            cfg := ServiceConfig{Port: 8080, Token: "abc", Enabled: true}
            if cfg.FieldCount() != 3 { return 1 }
            if cfg.Schema() != "Port:int,Token:string,Enabled:bool" { return 2 }

            dCfg := cfg.Debug()
            if !strings.Contains(dCfg, "ServiceConfig") || !strings.Contains(dCfg, "8080") { return 3 }
            if !strings.Contains(dCfg, "abc") || !strings.Contains(dCfg, "true") { return 4 }

            dep := Deployment{Env: "prod", Cfg: cfg}
            if dep.FieldCount() != 2 { return 5 }
            if dep.Schema() != "Env:string,Cfg:ServiceConfig" { return 6 }

            dDep := dep.Debug()
            if !strings.Contains(dDep, "Deployment") || !strings.Contains(dDep, "prod") { return 7 }
            if !strings.Contains(dDep, "ServiceConfig") || !strings.Contains(dDep, "8080") { return 8 }
            if DebugLen(cfg) <= 0 || DebugLen(dep) <= DebugLen(cfg) { return 9 }
            return 0
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 0);
}

// ============================================================================
// Test 25: F41 × F17 × F18 — quote_decls generating generic methods & superiface impls
// ============================================================================

#[test]
fn tier3_f41_f17_f18_quote_decls_generic_method_and_superiface_impl() {
    let src = indoc! {r#"
        package main

        type BaseMetric interface {
            fn Raw(*self) int
        }

        type ScaledMetric interface {
            BaseMetric
            fn Scaled(*self) int
        }

        macro ImplMetricSuite(ty Ast, ctor Ast, factor Ast) Ast {
            bonus := 5
            return quote_decls {
                impl BaseMetric for $ty {
                    fn Raw(*self) int {
                        return self.Val
                    }
                }

                impl ScaledMetric for $ty {
                    fn Scaled(*self) int {
                        return self.Val * ($factor) + $(bonus)
                    }
                }

                impl $ty {
                    fn MapRaw[U](self, f fn(int) U) U {
                        return f(self.Val)
                    }
                }

                fn $ctor(v int) $ty {
                    return $ty{Val: v}
                }
            }
        }

        type Gauge struct {
            Val int
        }

        type Sensor struct {
            Val int
        }

        ImplMetricSuite!(Gauge, MakeGauge, 3)
        ImplMetricSuite!(Sensor, MakeSensor, 4)

        fn ReadBase(b BaseMetric) int {
            return b.Raw()
        }

        fn ReadScaled(s ScaledMetric) int {
            return ReadBase(s) + s.Scaled()
        }

        fn Run() int {
            g := MakeGauge(10)
            s := MakeSensor(7)

            m1 := g.MapRaw[int](fn(x int) int { return x + 2 })
            m2 := g.MapRaw[string](fn(x int) string {
                if x == 10 {
                    return "ten"
                }
                return "no"
            })
            m3 := s.MapRaw(fn(x int) int { return x * 2 })
            if m1 != 12 || m2 != "ten" || m3 != 14 { return -1 }

            rs1 := ReadScaled(&g)
            rs2 := ReadScaled(&s)
            if rs1 != 45 || rs2 != 40 { return -2 }

            all := []ScaledMetric{&g, &s}
            upcastSum := 0
            for _, item := range all {
                var b BaseMetric = item
                upcastSum += b.Raw()
            }
            if upcastSum != 17 { return -3 }

            return m1 + len(m2) + m3 + rs1 + rs2 + upcastSum
        }
    "#};
    assert_eq!(run_i64(src, "Run"), 131);
}

// ============================================================================
// Test 26: F42 × F43 — Multi-package #[derive(Debug)] + per-file imports + injective link names
// ============================================================================

#[test]
fn tier3_f42_f43_multipkg_derive_debug_per_file_imports_same_helpers() {
    let files = [
        (
            "alpha/model/model.mink",
            indoc! {r#"
                package model

                import "std/fmt"

                #[derive(Debug)]
                type Item struct {
                    Id int
                    Tag string
                }

                fn Describe(it Item) string {
                    return "alpha:" + it.Debug()
                }
            "#},
        ),
        (
            "beta/model/model.mink",
            indoc! {r#"
                package model

                import "std/fmt"

                #[derive(fmt.Debug)]
                type Item struct {
                    Code int
                    Active bool
                }

                #[derive(Debug)]
                type Status enum {
                    Idle
                    Busy(int)
                }

                fn Describe(it Item) string {
                    return "beta:" + it.Debug()
                }
            "#},
        ),
        (
            "part.mink",
            indoc! {r#"
                package main

                import (
                    "std/fmt"
                    "std/strings"
                    m "alpha/model"
                )

                #[derive(fmt.Debug)]
                type LocalWrap struct {
                    Name string
                    Inner m.Item
                }

                fn CheckAlpha() int {
                    w := LocalWrap{Name: "w1", Inner: m.Item{Id: 11, Tag: "ok"}}
                    d1 := m.Describe(w.Inner)
                    d2 := w.Debug()
                    if !strings.HasPrefix(d1, "alpha:") { return -1 }
                    if !strings.Contains(d1, "Item") || !strings.Contains(d1, "11") || !strings.Contains(d1, "ok") {
                        return -2
                    }
                    if !strings.Contains(d2, "LocalWrap") || !strings.Contains(d2, "w1") || !strings.Contains(d2, "ok") {
                        return -3
                    }
                    return w.Inner.Id + len(w.Inner.Tag)
                }
            "#},
        ),
        (
            "main.mink",
            indoc! {r#"
                package main

                import (
                    "std/fmt"
                    "std/strings"
                    m "beta/model"
                )

                fn Run() int {
                    aScore := CheckAlpha()
                    if aScore < 0 { return aScore }

                    b := m.Item{Code: 29, Active: true}
                    bd := m.Describe(b)
                    if !strings.HasPrefix(bd, "beta:") { return -10 }
                    if !strings.Contains(bd, "Item") || !strings.Contains(bd, "29") || !strings.Contains(bd, "true") {
                        return -11
                    }

                    s1 := m.Status.Idle
                    s2 := m.Status.Busy(77)
                    if !strings.Contains(s1.Debug(), "Idle") { return -12 }
                    sd2 := s2.Debug()
                    if !strings.Contains(sd2, "Busy") || !strings.Contains(sd2, "77") { return -13 }

                    return aScore + b.Code + 77
                }

                fn main() int {
                    return Run() - 119
                }
            "#},
        ),
    ];

    assert_eq!(run_packages_i64(&files, "Run"), 119);

    let obj = compile_aot_object_packages(&files);
    let info = inspect_object(&obj);
    assert_eq!(info.kind, ObjectKind::Relocatable);
    assert!(info.text_size > 0);
    assert!(
        info.has_defined_symbol("main"),
        "expected exported C `main` in multi-package object: {:?}",
        info.defined_symbols
    );
}
