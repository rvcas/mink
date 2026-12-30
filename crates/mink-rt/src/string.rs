//! Runtime helpers for Mink `string` values (`{ ptr: *const u8, len: i64 }`).

use std::ptr;
use std::slice;

use crate::gc::{ActiveMutatorGuard, mink_rt_write_barrier};
use crate::heap::{alloc_array_bytes, mink_rt_alloc};
use crate::slice::MinkSlice;

const RUNE_ERROR: i32 = 0xFFFD;

/// C-ABI layout matching Mink's 16-byte immutable `string` fat value.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct MinkString {
    pub ptr: *const u8,
    pub len: i64,
}

impl MinkString {
    /// Returns the string's byte slice.
    ///
    /// # Safety
    /// `self.ptr` must be valid for reads of `self.len` bytes when `self.len > 0`.
    pub unsafe fn as_bytes(&self) -> &[u8] {
        if self.len <= 0 || self.ptr.is_null() {
            &[]
        } else {
            // SAFETY: Caller upholds validity of `(self.ptr, self.len)`.
            unsafe { slice::from_raw_parts(self.ptr, self.len as usize) }
        }
    }
}

#[inline]
fn rune_to_char(r: i32) -> char {
    u32::try_from(r)
        .ok()
        .and_then(char::from_u32)
        .unwrap_or('\u{FFFD}')
}

/// Decodes one UTF-8 rune from non-empty `bytes` strictly per RFC 3629 Table 3-7 / Go `utf8.DecodeRune`.
/// Every invalid byte sequence returns `(0xFFFD, 1)`.
fn decode_utf8_one(bytes: &[u8]) -> (i32, usize) {
    let b0 = bytes[0];
    // 1-byte ASCII: 0x00..=0x7F
    if b0 < 0x80 {
        return (i32::from(b0), 1);
    }
    // 2-byte: C2..=DF, 80..=BF (C0..=C1 are overlong; 80..=BF are lone continuations)
    if (0xC2..=0xDF).contains(&b0) {
        if bytes.len() < 2 {
            return (RUNE_ERROR, 1);
        }
        let b1 = bytes[1];
        if (b1 & 0xC0) != 0x80 {
            return (RUNE_ERROR, 1);
        }
        let cp = ((u32::from(b0 & 0x1F)) << 6) | u32::from(b1 & 0x3F);
        return (cp as i32, 2);
    }
    // 3-byte: E0..=EF
    if (0xE0..=0xEF).contains(&b0) {
        if bytes.len() < 3 {
            return (RUNE_ERROR, 1);
        }
        let b1 = bytes[1];
        let b2 = bytes[2];
        let b1_ok = match b0 {
            0xE0 => (0xA0..=0xBF).contains(&b1), // reject overlong < U+0800
            0xED => (0x80..=0x9F).contains(&b1), // reject UTF-16 surrogates U+D800..=U+DFFF
            _ => (b1 & 0xC0) == 0x80,
        };
        if !b1_ok || (b2 & 0xC0) != 0x80 {
            return (RUNE_ERROR, 1);
        }
        let cp =
            ((u32::from(b0 & 0x0F)) << 12) | ((u32::from(b1 & 0x3F)) << 6) | u32::from(b2 & 0x3F);
        return (cp as i32, 3);
    }
    // 4-byte: F0..=F4 (F5..=FF exceed U+10FFFF)
    if (0xF0..=0xF4).contains(&b0) {
        if bytes.len() < 4 {
            return (RUNE_ERROR, 1);
        }
        let b1 = bytes[1];
        let b2 = bytes[2];
        let b3 = bytes[3];
        let b1_ok = match b0 {
            0xF0 => (0x90..=0xBF).contains(&b1), // reject overlong < U+10000
            0xF4 => (0x80..=0x8F).contains(&b1), // reject > U+10FFFF
            _ => (b1 & 0xC0) == 0x80,
        };
        if !b1_ok || (b2 & 0xC0) != 0x80 || (b3 & 0xC0) != 0x80 {
            return (RUNE_ERROR, 1);
        }
        let cp = ((u32::from(b0 & 0x07)) << 18)
            | ((u32::from(b1 & 0x3F)) << 12)
            | ((u32::from(b2 & 0x3F)) << 6)
            | u32::from(b3 & 0x3F);
        return (cp as i32, 4);
    }
    // Lone continuation (0x80..=0xBF), overlong lead (0xC0..=0xC1), or invalid lead (0xF5..=0xFF)
    (RUNE_ERROR, 1)
}

/// Compares two Mink strings for byte equality. Returns `1` if equal, `0` otherwise.
///
/// # Safety
/// `a` and `b` must be valid pointers to initialized [`MinkString`] headers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mink_rt_str_eq(a: *const MinkString, b: *const MinkString) -> u8 {
    // SAFETY: Caller guarantees valid string headers.
    let sa = unsafe { (*a).as_bytes() };
    let sb = unsafe { (*b).as_bytes() };
    u8::from(sa == sb)
}

#[inline]
unsafe fn write_mink_string_out(out: *mut MinkString, s: MinkString) {
    if out.is_null() {
        return;
    }
    // SAFETY: `out` points to a valid `MinkString` whose first word is `ptr`.
    unsafe {
        mink_rt_write_barrier(out as *mut *mut u8, s.ptr as *mut u8);
        *out = s;
    }
}

#[inline]
unsafe fn write_mink_slice_out(out: *mut MinkSlice, slice: MinkSlice) {
    if out.is_null() {
        return;
    }
    // SAFETY: `out` points to a valid `MinkSlice` whose first word is `ptr`.
    unsafe {
        mink_rt_write_barrier(out as *mut *mut u8, slice.ptr);
        *out = slice;
    }
}

/// Concatenates two Mink strings into a newly heap-allocated string written to `*out`.
///
/// # Safety
/// `a`, `b`, and `out` must be valid pointers to [`MinkString`] headers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mink_rt_str_concat(
    a: *const MinkString,
    b: *const MinkString,
    out: *mut MinkString,
) {
    let _mutator = ActiveMutatorGuard::enter();
    // SAFETY: Caller guarantees valid string headers.
    let sa = unsafe { (*a).as_bytes() };
    let sb = unsafe { (*b).as_bytes() };
    let total = sa.len() + sb.len();
    if total == 0 {
        unsafe {
            write_mink_string_out(
                out,
                MinkString {
                    ptr: ptr::null(),
                    len: 0,
                },
            );
        }
        return;
    }
    let buf = mink_rt_alloc(total, 1, ptr::null());
    unsafe {
        if !sa.is_empty() {
            ptr::copy_nonoverlapping(sa.as_ptr(), buf, sa.len());
        }
        if !sb.is_empty() {
            ptr::copy_nonoverlapping(sb.as_ptr(), buf.add(sa.len()), sb.len());
        }
        write_mink_string_out(
            out,
            MinkString {
                ptr: buf,
                len: total as i64,
            },
        );
    }
}

/// Decodes one UTF-8 rune starting at byte `offset` in `*s`, returning
/// `(rune as u32 as u64) | ((width as u64) << 32)`.
/// Returns `(0xFFFD, 0)` on null/empty/out-of-bounds offset, and `(0xFFFD, 1)` on invalid UTF-8.
///
/// # Safety
/// When non-null, `s` must point to an initialized [`MinkString`] header.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mink_rt_str_decode_rune(s: *const MinkString, offset: i64) -> u64 {
    if s.is_null() || offset < 0 {
        return RUNE_ERROR as u32 as u64;
    }
    // SAFETY: Caller guarantees valid string header when non-null.
    let bytes = unsafe { (*s).as_bytes() };
    let off = offset as usize;
    if off >= bytes.len() {
        return RUNE_ERROR as u32 as u64;
    }
    let (r, w) = decode_utf8_one(&bytes[off..]);
    (r as u32 as u64) | ((w as u64) << 32)
}

/// Encodes a single `rune` (`i32`) into a freshly GC-allocated UTF-8 [`MinkString`] written to `*out`.
/// Invalid Unicode scalar values (negative, surrogates, `> U+10FFFF`) encode as `U+FFFD`.
///
/// # Safety
/// `out` must be a valid writable pointer to a [`MinkString`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mink_rt_str_from_rune(r: i32, out: *mut MinkString) {
    let _mutator = ActiveMutatorGuard::enter();
    let ch = rune_to_char(r);
    let mut tmp = [0u8; 4];
    let encoded = ch.encode_utf8(&mut tmp).as_bytes();
    let buf = mink_rt_alloc(encoded.len(), 1, ptr::null());
    // SAFETY: `buf` has `encoded.len()` freshly allocated writable bytes and `out` is valid.
    unsafe {
        ptr::copy_nonoverlapping(encoded.as_ptr(), buf, encoded.len());
        write_mink_string_out(
            out,
            MinkString {
                ptr: buf,
                len: encoded.len() as i64,
            },
        );
    }
}

/// Copies the bytes of `*s` into a freshly GC-allocated `[]byte` [`MinkSlice`] written to `*out`.
///
/// # Safety
/// `s` must point to an initialized [`MinkString`] and `out` must be a valid writable [`MinkSlice`] pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mink_rt_str_to_bytes(s: *const MinkString, out: *mut MinkSlice) {
    let _mutator = ActiveMutatorGuard::enter();
    // SAFETY: Caller guarantees valid string header.
    let bytes = unsafe { (*s).as_bytes() };
    if bytes.is_empty() {
        unsafe {
            write_mink_slice_out(
                out,
                MinkSlice {
                    ptr: ptr::null_mut(),
                    len: 0,
                    cap: 0,
                },
            );
        }
        return;
    }
    let n = bytes.len();
    let buf = alloc_array_bytes(n, 1, 1, crate::heap::PtrBitmap::None);
    // SAFETY: `buf` has `n` writable bytes and `out` is valid.
    unsafe {
        ptr::copy_nonoverlapping(bytes.as_ptr(), buf, n);
        write_mink_slice_out(
            out,
            MinkSlice {
                ptr: buf,
                len: n as i64,
                cap: n as i64,
            },
        );
    }
}

/// Copies the raw bytes of `[]byte` `*bs` into a freshly GC-allocated [`MinkString`] written to `*out`.
///
/// # Safety
/// `bs` must point to an initialized [`MinkSlice`] and `out` must be a valid writable [`MinkString`] pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mink_rt_bytes_to_str(bs: *const MinkSlice, out: *mut MinkString) {
    let _mutator = ActiveMutatorGuard::enter();
    // SAFETY: Caller guarantees valid slice header.
    let slice = unsafe { *bs };
    if slice.len <= 0 || slice.ptr.is_null() {
        unsafe {
            write_mink_string_out(
                out,
                MinkString {
                    ptr: ptr::null(),
                    len: 0,
                },
            );
        }
        return;
    }
    let n = slice.len as usize;
    let buf = mink_rt_alloc(n, 1, ptr::null());
    // SAFETY: `slice.ptr` is readable for `n` bytes, `buf` is writable for `n` bytes, `out` is valid.
    unsafe {
        ptr::copy_nonoverlapping(slice.ptr, buf, n);
        write_mink_string_out(
            out,
            MinkString {
                ptr: buf,
                len: n as i64,
            },
        );
    }
}

/// Decodes `*s` into a freshly GC-allocated `[]rune` (`[]i32`) [`MinkSlice`] written to `*out`.
/// Uses [`decode_utf8_one`] so invalid UTF-8 matches `for range` over `string` 1-to-1.
///
/// # Safety
/// `s` must point to an initialized [`MinkString`] and `out` must be a valid writable [`MinkSlice`] pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mink_rt_str_to_runes(s: *const MinkString, out: *mut MinkSlice) {
    let _mutator = ActiveMutatorGuard::enter();
    // SAFETY: Caller guarantees valid string header.
    let bytes = unsafe { (*s).as_bytes() };
    if bytes.is_empty() {
        unsafe {
            write_mink_slice_out(
                out,
                MinkSlice {
                    ptr: ptr::null_mut(),
                    len: 0,
                    cap: 0,
                },
            );
        }
        return;
    }
    let mut count = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        let (_, w) = decode_utf8_one(&bytes[i..]);
        count += 1;
        i += w;
    }
    let total_bytes = count
        .checked_mul(4)
        .expect("rune slice allocation overflow");
    let buf = alloc_array_bytes(total_bytes, 4, 4, crate::heap::PtrBitmap::None);
    let dst = buf as *mut i32;
    let mut k = 0usize;
    let mut off = 0usize;
    while off < bytes.len() {
        let (r, w) = decode_utf8_one(&bytes[off..]);
        // SAFETY: `dst` has space for `count` `i32`s with >= 4-byte alignment and `k < count`.
        unsafe {
            *dst.add(k) = r;
        }
        k += 1;
        off += w;
    }
    // SAFETY: `out` is valid.
    unsafe {
        write_mink_slice_out(
            out,
            MinkSlice {
                ptr: buf,
                len: count as i64,
                cap: count as i64,
            },
        );
    }
}

/// Encodes `[]rune` (`[]i32`) `*rs` into a freshly GC-allocated UTF-8 [`MinkString`] written to `*out`.
/// Invalid Unicode scalar values encode as `U+FFFD`.
///
/// # Safety
/// `rs` must point to an initialized [`MinkSlice`] of `i32`s and `out` must be a valid writable [`MinkString`] pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mink_rt_runes_to_str(rs: *const MinkSlice, out: *mut MinkString) {
    let _mutator = ActiveMutatorGuard::enter();
    // SAFETY: Caller guarantees valid slice header.
    let slice = unsafe { *rs };
    if slice.len <= 0 || slice.ptr.is_null() {
        unsafe {
            write_mink_string_out(
                out,
                MinkString {
                    ptr: ptr::null(),
                    len: 0,
                },
            );
        }
        return;
    }
    let n = slice.len as usize;
    let src = slice.ptr as *const i32;
    let mut total_bytes = 0usize;
    for i in 0..n {
        // SAFETY: `src` is valid for `n` `i32` elements.
        let r = unsafe { ptr::read_unaligned(src.add(i)) };
        total_bytes = total_bytes
            .checked_add(rune_to_char(r).len_utf8())
            .expect("rune string allocation overflow");
    }
    let buf = mink_rt_alloc(total_bytes, 1, ptr::null());
    let mut pos = 0usize;
    let mut tmp = [0u8; 4];
    for i in 0..n {
        // SAFETY: `src` is valid for `n` elements and `pos + encoded.len() <= total_bytes`.
        unsafe {
            let r = ptr::read_unaligned(src.add(i));
            let encoded = rune_to_char(r).encode_utf8(&mut tmp).as_bytes();
            ptr::copy_nonoverlapping(encoded.as_ptr(), buf.add(pos), encoded.len());
            pos += encoded.len();
        }
    }
    // SAFETY: `out` is valid.
    unsafe {
        write_mink_string_out(
            out,
            MinkString {
                ptr: buf,
                len: total_bytes as i64,
            },
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_str(bytes: &[u8]) -> MinkString {
        MinkString {
            ptr: if bytes.is_empty() {
                ptr::null()
            } else {
                bytes.as_ptr()
            },
            len: bytes.len() as i64,
        }
    }

    fn unpack(packed: u64) -> (i32, usize) {
        (packed as u32 as i32, (packed >> 32) as usize)
    }

    #[test]
    fn decode_rune_valid_utf8_boundaries() {
        let cases: &[(&[u8], i32, usize)] = &[
            // 1-byte ASCII boundaries
            (&[0x00], 0x0000, 1),
            (b"A", b'A' as i32, 1),
            (&[0x7F], 0x007F, 1),
            // 2-byte boundaries: U+0080, 'é' (U+00E9), U+07FF
            (&[0xC2, 0x80], 0x0080, 2),
            ("é".as_bytes(), 'é' as i32, 2),
            (&[0xDF, 0xBF], 0x07FF, 2),
            // 3-byte boundaries: U+0800, '中' (U+4E2D), U+D7FF, U+E000, U+FFFD, U+FFFF
            (&[0xE0, 0xA0, 0x80], 0x0800, 3),
            ("中".as_bytes(), '中' as i32, 3),
            (&[0xED, 0x9F, 0xBF], 0xD7FF, 3),
            (&[0xEE, 0x80, 0x80], 0xE000, 3),
            ("\u{FFFD}".as_bytes(), 0xFFFD, 3),
            (&[0xEF, 0xBF, 0xBF], 0xFFFF, 3),
            // 4-byte boundaries: U+10000, '🦀' (U+1F980), U+10FFFF
            (&[0xF0, 0x90, 0x80, 0x80], 0x10000, 4),
            ("🦀".as_bytes(), '🦀' as i32, 4),
            (&[0xF4, 0x8F, 0xBF, 0xBF], 0x10FFFF, 4),
        ];

        for &(bytes, expected_cp, expected_w) in cases {
            let s = mk_str(bytes);
            let got = unsafe { unpack(mink_rt_str_decode_rune(&s, 0)) };
            assert_eq!(got, (expected_cp, expected_w), "bytes={bytes:02X?}");
        }

        // Non-zero offsets across mixed widths: "aé中🦀!"
        let mixed = "aé中🦀!".as_bytes();
        let s = mk_str(mixed);
        let mut off = 0i64;
        let mut decoded = Vec::new();
        while off < s.len {
            let (r, w) = unsafe { unpack(mink_rt_str_decode_rune(&s, off)) };
            decoded.push((off, r, w));
            off += w as i64;
        }
        assert_eq!(
            decoded,
            vec![
                (0, 'a' as i32, 1),
                (1, 'é' as i32, 2),
                (3, '中' as i32, 3),
                (6, '🦀' as i32, 4),
                (10, '!' as i32, 1),
            ]
        );
    }

    #[test]
    fn decode_rune_invalid_utf8_rfc3629() {
        let invalid_cases: &[&[u8]] = &[
            // Overlong 2-byte
            &[0xC0, 0x80],
            &[0xC0, 0xAF],
            &[0xC1, 0xBF],
            // Overlong 3-byte
            &[0xE0, 0x80, 0x80],
            &[0xE0, 0x9F, 0xBF],
            // Overlong 4-byte
            &[0xF0, 0x80, 0x80, 0x80],
            &[0xF0, 0x8F, 0xBF, 0xBF],
            // UTF-16 surrogates U+D800..=U+DFFF
            &[0xED, 0xA0, 0x80],
            &[0xED, 0xAD, 0xBF],
            &[0xED, 0xBF, 0xBF],
            // Beyond U+10FFFF and invalid lead bytes
            &[0xF4, 0x90, 0x80, 0x80],
            &[0xF5, 0x80, 0x80, 0x80],
            &[0xFE],
            &[0xFF],
            // Truncated at EOF
            &[0xC2],
            &[0xE2],
            &[0xE2, 0x82],
            &[0xF0],
            &[0xF0, 0x9F],
            &[0xF0, 0x9F, 0xA6],
            // Non-continuation byte following valid lead
            &[0xC2, b'A'],
            &[0xE2, b'A', 0x82],
            &[0xE2, 0x82, b'A'],
            &[0xF0, 0x9F, b'A', 0x80],
            &[0xF0, 0x9F, 0xA6, b'A'],
            // Lone continuation bytes
            &[0x80],
            &[0xBF],
        ];

        for &bytes in invalid_cases {
            let s = mk_str(bytes);
            let got = unsafe { unpack(mink_rt_str_decode_rune(&s, 0)) };
            assert_eq!(got, (RUNE_ERROR, 1), "invalid seq {bytes:02X?}");
        }

        // Truncated 3-byte sequence followed by ASCII 'A': byte-by-byte invalid recovery
        let seq = [0xE2, 0x82, b'A'];
        let s = mk_str(&seq);
        assert_eq!(
            unsafe { unpack(mink_rt_str_decode_rune(&s, 0)) },
            (RUNE_ERROR, 1)
        );
        assert_eq!(
            unsafe { unpack(mink_rt_str_decode_rune(&s, 1)) },
            (RUNE_ERROR, 1)
        );
        assert_eq!(
            unsafe { unpack(mink_rt_str_decode_rune(&s, 2)) },
            (b'A' as i32, 1)
        );
    }

    #[test]
    fn decode_rune_oob_and_empty() {
        // Null MinkString pointer
        assert_eq!(
            unsafe { unpack(mink_rt_str_decode_rune(ptr::null(), 0)) },
            (RUNE_ERROR, 0)
        );

        // Empty null string
        let empty = MinkString {
            ptr: ptr::null(),
            len: 0,
        };
        assert_eq!(
            unsafe { unpack(mink_rt_str_decode_rune(&empty, 0)) },
            (RUNE_ERROR, 0)
        );

        // Empty non-null subslice
        let buf = b"hello";
        let empty_non_null = MinkString {
            ptr: buf.as_ptr(),
            len: 0,
        };
        assert_eq!(
            unsafe { unpack(mink_rt_str_decode_rune(&empty_non_null, 0)) },
            (RUNE_ERROR, 0)
        );

        // Negative, equal-to-len, and beyond-len offsets
        let s = mk_str(buf);
        assert_eq!(
            unsafe { unpack(mink_rt_str_decode_rune(&s, -1)) },
            (RUNE_ERROR, 0)
        );
        assert_eq!(
            unsafe { unpack(mink_rt_str_decode_rune(&s, 5)) },
            (RUNE_ERROR, 0)
        );
        assert_eq!(
            unsafe { unpack(mink_rt_str_decode_rune(&s, 100)) },
            (RUNE_ERROR, 0)
        );
    }

    #[test]
    fn str_conversions_roundtrip_and_isolation() {
        let _gc_guard = crate::gc::gc_cycle_lock()
            .lock()
            .expect("gc cycle lock poisoned");
        // 1. str_from_rune: valid, NUL, negative, surrogate, > U+10FFFF
        let rune_cases: &[(i32, &[u8])] = &[
            ('A' as i32, b"A"),
            (0, &[0x00]),
            ('é' as i32, "é".as_bytes()),
            ('中' as i32, "中".as_bytes()),
            ('🦀' as i32, "🦀".as_bytes()),
            (-1, "\u{FFFD}".as_bytes()),
            (0xD800, "\u{FFFD}".as_bytes()),
            (0xDFFF, "\u{FFFD}".as_bytes()),
            (0x11_0000, "\u{FFFD}".as_bytes()),
        ];
        for &(r, expected) in rune_cases {
            let mut out = MinkString {
                ptr: ptr::null(),
                len: 0,
            };
            unsafe {
                mink_rt_str_from_rune(r, &mut out);
                assert_eq!(out.as_bytes(), expected, "rune={r:#X}");
            }
        }

        // 2. str_to_bytes & bytes_to_str: empty, isolation, raw invalid UTF-8 preservation
        let empty_s = mk_str(&[]);
        let mut bs = MinkSlice {
            ptr: ptr::null_mut(),
            len: 99,
            cap: 99,
        };
        unsafe {
            mink_rt_str_to_bytes(&empty_s, &mut bs);
        }
        assert!(bs.ptr.is_null());
        assert_eq!(bs.len, 0);
        assert_eq!(bs.cap, 0);

        let mut empty_back = MinkString {
            ptr: ptr::null(),
            len: 99,
        };
        unsafe {
            mink_rt_bytes_to_str(&bs, &mut empty_back);
        }
        assert!(empty_back.ptr.is_null());
        assert_eq!(empty_back.len, 0);

        let orig_buf = [b'A', 0x00, 0xFF, 0x80, b'Z'];
        let orig_s = mk_str(&orig_buf);
        unsafe {
            mink_rt_str_to_bytes(&orig_s, &mut bs);
            assert_eq!(bs.len, orig_buf.len() as i64);
            assert_eq!(bs.cap, orig_buf.len() as i64);
            assert_ne!(bs.ptr as *const u8, orig_s.ptr);
            assert_eq!(slice::from_raw_parts(bs.ptr, bs.len as usize), &orig_buf);
            // Mutate returned bytes -> original string unchanged
            *bs.ptr = b'X';
            assert_eq!(orig_s.as_bytes(), &orig_buf);

            // Convert mutated bytes back to string, then mutate bytes again -> string unchanged
            let mut s2 = MinkString {
                ptr: ptr::null(),
                len: 0,
            };
            mink_rt_bytes_to_str(&bs, &mut s2);
            assert_eq!(s2.as_bytes(), &[b'X', 0x00, 0xFF, 0x80, b'Z']);
            *bs.ptr = b'Y';
            assert_eq!(s2.as_bytes(), &[b'X', 0x00, 0xFF, 0x80, b'Z']);
        }

        // 3. str_to_runes & runes_to_str: empty, invalid UTF-8 1-to-1 with decode_rune, invalid runes
        let mut rs = MinkSlice {
            ptr: ptr::null_mut(),
            len: 99,
            cap: 99,
        };
        unsafe {
            mink_rt_str_to_runes(&empty_s, &mut rs);
        }
        assert!(rs.ptr.is_null());
        assert_eq!(rs.len, 0);
        assert_eq!(rs.cap, 0);

        let mut s_from_empty_rs = MinkString {
            ptr: ptr::null(),
            len: 99,
        };
        unsafe {
            mink_rt_runes_to_str(&rs, &mut s_from_empty_rs);
        }
        assert!(s_from_empty_rs.ptr.is_null());
        assert_eq!(s_from_empty_rs.len, 0);

        // Mixed valid + invalid UTF-8 bytes: verify 1-to-1 agreement between str_to_runes and decode_rune loop
        let mixed_invalid: &[u8] = &[
            b'a', 0xE2, 0x82, b'A', // truncated 3-byte before 'A'
            0xED, 0xA0, 0x80, // surrogate U+D800
            0xF0, 0x9F, 0xA6, 0x80, // valid '🦀'
            0xFF, // invalid lead
        ];
        let s_mixed = mk_str(mixed_invalid);
        let mut expected_runes = Vec::new();
        let mut off = 0i64;
        while off < s_mixed.len {
            let (r, w) = unsafe { unpack(mink_rt_str_decode_rune(&s_mixed, off)) };
            expected_runes.push(r);
            off += w as i64;
        }
        unsafe {
            mink_rt_str_to_runes(&s_mixed, &mut rs);
            let got_runes = slice::from_raw_parts(rs.ptr as *const i32, rs.len as usize);
            assert_eq!(got_runes, expected_runes.as_slice());
            assert_eq!(
                got_runes,
                &[
                    'a' as i32,
                    RUNE_ERROR,
                    RUNE_ERROR,
                    'A' as i32,
                    RUNE_ERROR,
                    RUNE_ERROR,
                    RUNE_ERROR,
                    '🦀' as i32,
                    RUNE_ERROR,
                ]
            );
        }

        // runes_to_str with valid + invalid runes
        let rune_vals: [i32; 5] = ['a' as i32, -5, 0xD800, '🦀' as i32, 0x11_0000];
        let rs_in = MinkSlice {
            ptr: rune_vals.as_ptr() as *mut u8,
            len: rune_vals.len() as i64,
            cap: rune_vals.len() as i64,
        };
        let mut s_out = MinkString {
            ptr: ptr::null(),
            len: 0,
        };
        unsafe {
            mink_rt_runes_to_str(&rs_in, &mut s_out);
            assert_eq!(s_out.as_bytes(), "a\u{FFFD}\u{FFFD}🦀\u{FFFD}".as_bytes());
        }
    }
}
