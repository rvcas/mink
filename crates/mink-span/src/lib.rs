use std::collections::HashMap;
use std::ops::Range;

/// Identifier for a source file registered in a [`SourceMap`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct FileId(pub u32);

impl FileId {
    pub const DUMMY: Self = Self(u32::MAX);

    #[inline]
    pub const fn index(self) -> usize {
        self.0 as usize
    }
}

/// Identifier for a Mink package in a multi-package compilation unit.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct PkgId(pub u32);

impl PkgId {
    pub const ROOT: Self = Self(0);

    #[inline]
    pub const fn index(self) -> usize {
        self.0 as usize
    }
}

/// Byte-offset span within a specific source file.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Span {
    pub file: FileId,
    pub start: u32,
    pub end: u32,
}

impl Span {
    pub const DUMMY: Self = Self {
        file: FileId::DUMMY,
        start: 0,
        end: 0,
    };

    #[inline]
    pub const fn new(file: FileId, start: u32, end: u32) -> Self {
        Self { file, start, end }
    }

    #[inline]
    pub const fn len(self) -> u32 {
        self.end.saturating_sub(self.start)
    }

    #[inline]
    pub const fn is_empty(self) -> bool {
        self.start >= self.end
    }

    #[inline]
    pub const fn is_dummy(self) -> bool {
        self.file.0 == FileId::DUMMY.0
    }

    /// Returns `self` if non-dummy, otherwise `fallback`.
    #[inline]
    pub const fn or(self, fallback: Self) -> Self {
        if self.is_dummy() { fallback } else { self }
    }

    /// Returns a point span targeting the end of `self` (e.g. closing `}` of a block
    /// for implicit function epilogue / unwind return locations), or [`Span::DUMMY`].
    #[inline]
    pub const fn end_point(self) -> Self {
        if self.is_dummy() {
            Self::DUMMY
        } else {
            let pos = if self.end > self.start {
                self.end - 1
            } else {
                self.start
            };
            Self {
                file: self.file,
                start: pos,
                end: self.end,
            }
        }
    }

    #[inline]
    pub const fn merge(self, other: Self) -> Self {
        if self.is_dummy() {
            return other;
        }
        if other.is_dummy() || self.file.0 != other.file.0 {
            return self;
        }
        let start = if self.start < other.start {
            self.start
        } else {
            other.start
        };
        let end = if self.end > other.end {
            self.end
        } else {
            other.end
        };
        Self {
            file: self.file,
            start,
            end,
        }
    }
}

/// Hygiene context attached to AST nodes and identifiers for pure hygienic macros.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct SyntaxContext(pub u32);

impl SyntaxContext {
    pub const ROOT: Self = Self(0);
}

/// Interned identifier or string symbol.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Symbol(pub u32);

impl Symbol {
    #[inline]
    pub const fn index(self) -> usize {
        self.0 as usize
    }
}

/// Compact string interner backing identifiers and names across compiler passes.
#[derive(Debug, Default, Clone)]
pub struct Interner {
    map: HashMap<Box<str>, Symbol>,
    strings: Vec<Box<str>>,
}

impl Interner {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn intern(&mut self, text: &str) -> Symbol {
        if let Some(&sym) = self.map.get(text) {
            return sym;
        }
        let id = Symbol(self.strings.len() as u32);
        let boxed: Box<str> = text.into();
        self.strings.push(boxed.clone());
        self.map.insert(boxed, id);
        id
    }

    pub fn lookup(&self, text: &str) -> Option<Symbol> {
        self.map.get(text).copied()
    }

    #[inline]
    pub fn resolve(&self, sym: Symbol) -> &str {
        &self.strings[sym.index()]
    }
}

/// 0-based line and UTF-8 byte column within a source file.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct LineCol {
    /// 0-based line index.
    pub line: u32,
    /// 0-based UTF-8 byte offset from the start of the line.
    pub col: u32,
}

impl LineCol {
    /// Converts this 0-based position into 1-based `(line, col)` coordinates
    /// for human-readable locations, stack traces, and DWARF line tables.
    #[inline]
    pub const fn one_based(self) -> (u32, u32) {
        (self.line.saturating_add(1), self.col.saturating_add(1))
    }
}

/// 0-based line and UTF-16 code-unit column (matching LSP `Position`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Utf16LineCol {
    /// 0-based line index.
    pub line: u32,
    /// 0-based UTF-16 code-unit offset from the start of the line.
    pub col: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct WideChar {
    /// Byte offset of start of char relative to its line start.
    start: u32,
    /// Byte offset of end of char relative to its line start.
    end: u32,
}

impl WideChar {
    #[inline]
    const fn len_utf8(self) -> u32 {
        self.end - self.start
    }

    #[inline]
    const fn len_utf16(self) -> u32 {
        // All 2-byte (U+0080..=U+07FF) and 3-byte (U+0800..=U+FFFF) UTF-8 chars are BMP (1 UTF-16 unit);
        // all 4-byte (U+10000..=U+10FFFF) UTF-8 chars are astral surrogate pairs (2 UTF-16 units).
        if self.len_utf8() == 4 { 2 } else { 1 }
    }
}

/// Precomputed line-start and multi-byte UTF-8 index for O(log L) byte-offset
/// <-> line/column and UTF-16 (LSP) coordinate conversions.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LineIndex {
    /// Byte offset of the start of each line (`line_starts[0] == 0`).
    line_starts: Vec<u32>,
    /// Byte offset of the content end of each line (excluding trailing `\n` or `\r\n`).
    line_content_ends: Vec<u32>,
    /// Non-ASCII characters grouped by 0-based line index (sparse: empty for ASCII files).
    wide_chars: HashMap<u32, Vec<WideChar>>,
    /// Total byte length of the indexed source text.
    text_len: u32,
}

impl LineIndex {
    /// Builds a [`LineIndex`] for `source` in a single linear pass.
    pub fn new(source: &str) -> Self {
        let bytes = source.as_bytes();
        let mut line_starts = vec![0u32];
        let mut line_content_ends = Vec::new();
        let mut wide_chars: HashMap<u32, Vec<WideChar>> = HashMap::new();
        let mut line = 0u32;
        let mut line_start = 0usize;
        let mut i = 0usize;

        while i < bytes.len() {
            let b = bytes[i];
            if b == b'\n' {
                let content_end = if i > line_start && bytes[i - 1] == b'\r' {
                    (i - 1) as u32
                } else {
                    i as u32
                };
                line_content_ends.push(content_end);
                line_start = i + 1;
                line_starts.push(line_start as u32);
                line += 1;
                i += 1;
            } else if b < 0x80 {
                i += 1;
            } else {
                let ch = source[i..].chars().next().unwrap();
                let len = ch.len_utf8();
                wide_chars.entry(line).or_default().push(WideChar {
                    start: (i - line_start) as u32,
                    end: (i - line_start + len) as u32,
                });
                i += len;
            }
        }
        line_content_ends.push(bytes.len() as u32);

        Self {
            line_starts,
            line_content_ends,
            wide_chars,
            text_len: bytes.len() as u32,
        }
    }

    /// Number of lines in the source file (always at least `1`, even for empty text).
    #[inline]
    pub fn line_count(&self) -> u32 {
        self.line_starts.len() as u32
    }

    /// Total byte length of the indexed source text.
    #[inline]
    pub fn text_len(&self) -> u32 {
        self.text_len
    }

    /// Returns the byte range of `line`'s content, excluding any trailing `\n` or `\r\n`.
    pub fn line_range(&self, line: u32) -> Option<Range<u32>> {
        let idx = line as usize;
        let &start = self.line_starts.get(idx)?;
        let end = self.line_content_ends[idx];
        Some(start..end)
    }

    /// Returns the full byte range of `line`, including its trailing `\n` or `\r\n` if present.
    pub fn line_range_with_newline(&self, line: u32) -> Option<Range<u32>> {
        let idx = line as usize;
        let &start = self.line_starts.get(idx)?;
        let end = self
            .line_starts
            .get(idx + 1)
            .copied()
            .unwrap_or(self.text_len);
        Some(start..end)
    }

    #[inline]
    fn line_of_offset(&self, offset: u32) -> u32 {
        (self.line_starts.partition_point(|&s| s <= offset) - 1) as u32
    }

    fn floor_char_boundary_in_line(&self, line: u32, rel_byte: u32) -> u32 {
        let Some(chars) = self.wide_chars.get(&line) else {
            return rel_byte;
        };
        let idx = chars.partition_point(|wc| wc.end <= rel_byte);
        if let Some(wc) = chars.get(idx)
            && wc.start < rel_byte
            && rel_byte < wc.end
        {
            return wc.start;
        }
        rel_byte
    }

    /// Maps a byte offset to its 0-based [`LineCol`] (clamping past EOF and
    /// floor-clamping mid-codepoint offsets to the enclosing UTF-8 char boundary).
    pub fn line_col(&self, offset: u32) -> LineCol {
        let clamped = offset.min(self.text_len);
        let line = self.line_of_offset(clamped);
        let rel_byte = clamped - self.line_starts[line as usize];
        let col = self.floor_char_boundary_in_line(line, rel_byte);
        LineCol { line, col }
    }

    /// Maps a 0-based [`LineCol`] back to a valid UTF-8 char-boundary byte offset
    /// (clamping out-of-bounds lines to EOF and columns to the line's content end).
    pub fn offset(&self, pos: LineCol) -> u32 {
        let idx = pos.line as usize;
        let Some(&line_start) = self.line_starts.get(idx) else {
            return self.text_len;
        };
        let content_len = self.line_content_ends[idx] - line_start;
        let rel_byte = self.floor_char_boundary_in_line(pos.line, pos.col.min(content_len));
        line_start + rel_byte
    }

    /// Maps a byte offset to its 0-based UTF-16 [`Utf16LineCol`] (LSP `Position` semantics,
    /// clamping past EOF, clamping `\r|\n` to line content end, and floor-clamping mid-char offsets).
    pub fn line_col_utf16(&self, offset: u32) -> Utf16LineCol {
        let clamped = offset.min(self.text_len);
        let line = self.line_of_offset(clamped);
        let line_start = self.line_starts[line as usize];
        let content_end = self.line_content_ends[line as usize];
        let rel_byte = clamped.min(content_end) - line_start;
        let mut col = rel_byte;
        if let Some(chars) = self.wide_chars.get(&line) {
            for wc in chars {
                if rel_byte <= wc.start {
                    break;
                }
                if rel_byte < wc.end {
                    col -= rel_byte - wc.start;
                    break;
                }
                col -= wc.len_utf8() - wc.len_utf16();
            }
        }
        Utf16LineCol { line, col }
    }

    /// Maps a 0-based UTF-16 `(line, col)` coordinate back to a valid UTF-8 char-boundary
    /// byte offset (clamping out-of-bounds lines to EOF, columns to line content end, and
    /// low-surrogate positions to the start of the enclosing astral scalar).
    pub fn utf16_to_offset(&self, line: u32, col: u32) -> u32 {
        let idx = line as usize;
        let Some(&line_start) = self.line_starts.get(idx) else {
            return self.text_len;
        };
        let content_len = self.line_content_ends[idx] - line_start;
        let mut byte_col = col;
        if let Some(chars) = self.wide_chars.get(&line) {
            for wc in chars {
                if byte_col <= wc.start {
                    break;
                }
                if wc.len_utf16() == 2 && byte_col == wc.start + 1 {
                    byte_col = wc.start;
                    break;
                }
                byte_col = byte_col.saturating_add(wc.len_utf8() - wc.len_utf16());
            }
        }
        line_start + byte_col.min(content_len)
    }
}

/// A single source file stored in a [`SourceMap`].
#[derive(Debug, Clone)]
pub struct SourceFile {
    pub id: FileId,
    pub name: String,
    pub source: String,
    line_index: LineIndex,
}

impl SourceFile {
    #[inline]
    pub fn line_index(&self) -> &LineIndex {
        &self.line_index
    }

    #[inline]
    pub fn line_col(&self, offset: u32) -> LineCol {
        self.line_index.line_col(offset)
    }

    #[inline]
    pub fn line_col_utf16(&self, offset: u32) -> Utf16LineCol {
        self.line_index.line_col_utf16(offset)
    }

    #[inline]
    pub fn utf16_to_offset(&self, line: u32, col: u32) -> u32 {
        self.line_index.utf16_to_offset(line, col)
    }

    pub fn line_text(&self, line: u32) -> Option<&str> {
        let range = self.line_index.line_range(line)?;
        Some(&self.source[range.start as usize..range.end as usize])
    }
}

/// Registry of all source files participating in a compilation unit.
#[derive(Debug, Default, Clone)]
pub struct SourceMap {
    files: Vec<SourceFile>,
}

impl SourceMap {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add_file(&mut self, name: impl Into<String>, source: impl Into<String>) -> FileId {
        let id = FileId(self.files.len() as u32);
        let source = source.into();
        let line_index = LineIndex::new(&source);
        self.files.push(SourceFile {
            id,
            name: name.into(),
            source,
            line_index,
        });
        id
    }

    pub fn files(&self) -> &[SourceFile] {
        &self.files
    }

    pub fn get(&self, id: FileId) -> Option<&SourceFile> {
        self.files.get(id.index())
    }

    /// Returns the registered display name/path of `id`, or `None` for unknown/[`FileId::DUMMY`].
    #[inline]
    pub fn file_name(&self, id: FileId) -> Option<&str> {
        self.get(id).map(|f| f.name.as_str())
    }

    /// Resolves `span.start` into `(FileId, file_name, line_1based, col_1based)`.
    ///
    /// Returns `None` for [`Span::DUMMY`] or any unregistered [`FileId`].
    /// Byte offsets at or past EOF clamp cleanly to EOF via [`LineIndex::line_col`].
    pub fn resolve_span(&self, span: Span) -> Option<(FileId, &str, u32, u32)> {
        if span.is_dummy() {
            return None;
        }
        let file = self.get(span.file)?;
        let (line, col) = file.line_col(span.start).one_based();
        Some((span.file, file.name.as_str(), line, col))
    }

    pub fn line_index(&self, file: FileId) -> Option<&LineIndex> {
        Some(&self.get(file)?.line_index)
    }

    pub fn line_col(&self, file: FileId, offset: u32) -> Option<LineCol> {
        Some(self.get(file)?.line_col(offset))
    }

    pub fn line_col_1based(&self, file: FileId, offset: u32) -> Option<(u32, u32)> {
        Some(self.get(file)?.line_col(offset).one_based())
    }

    pub fn line_col_utf16(&self, file: FileId, offset: u32) -> Option<Utf16LineCol> {
        Some(self.get(file)?.line_col_utf16(offset))
    }

    pub fn utf16_to_offset(&self, file: FileId, line: u32, col: u32) -> Option<u32> {
        Some(self.get(file)?.utf16_to_offset(line, col))
    }

    pub fn slice(&self, span: Span) -> &str {
        match self.get(span.file) {
            Some(file) => {
                let start = (span.start as usize).min(file.source.len());
                let end = (span.end as usize).min(file.source.len());
                &file.source[start..end]
            }
            None => "",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_source() {
        let idx = LineIndex::new("");
        assert_eq!(idx.line_count(), 1);
        assert_eq!(idx.text_len(), 0);
        assert_eq!(idx.line_range(0), Some(0..0));
        assert_eq!(idx.line_range_with_newline(0), Some(0..0));
        assert_eq!(idx.line_range(1), None);
        assert_eq!(idx.line_col(0), LineCol { line: 0, col: 0 });
        assert_eq!(idx.line_col(0).one_based(), (1, 1));
        assert_eq!(idx.line_col(99), LineCol { line: 0, col: 0 });
        assert_eq!(idx.line_col_utf16(0), Utf16LineCol { line: 0, col: 0 });
        assert_eq!(
            idx.line_col_utf16(u32::MAX),
            Utf16LineCol { line: 0, col: 0 }
        );
        assert_eq!(idx.offset(LineCol { line: 0, col: 0 }), 0);
        assert_eq!(idx.offset(LineCol { line: 5, col: 10 }), 0);
        assert_eq!(idx.utf16_to_offset(0, 0), 0);
        assert_eq!(idx.utf16_to_offset(5, 10), 0);
        assert_eq!(idx.utf16_to_offset(0, u32::MAX), 0);
    }

    #[test]
    fn ascii_lf_and_trailing_newline() {
        let no_nl = LineIndex::new("abc");
        assert_eq!(no_nl.line_count(), 1);
        assert_eq!(no_nl.line_range(0), Some(0..3));
        assert_eq!(no_nl.line_col(3), LineCol { line: 0, col: 3 });
        assert_eq!(no_nl.utf16_to_offset(0, 3), 3);
        assert_eq!(no_nl.utf16_to_offset(0, 99), 3);

        let with_nl = LineIndex::new("abc\n");
        assert_eq!(with_nl.line_count(), 2);
        assert_eq!(with_nl.line_range(0), Some(0..3));
        assert_eq!(with_nl.line_range_with_newline(0), Some(0..4));
        assert_eq!(with_nl.line_range(1), Some(4..4));
        assert_eq!(with_nl.line_col(3), LineCol { line: 0, col: 3 });
        assert_eq!(with_nl.line_col(4), LineCol { line: 1, col: 0 });
        assert_eq!(with_nl.utf16_to_offset(0, 99), 3);
        assert_eq!(with_nl.utf16_to_offset(1, 0), 4);
        assert_eq!(with_nl.utf16_to_offset(2, 0), 4);

        let bare_nl = LineIndex::new("\n");
        assert_eq!(bare_nl.line_count(), 2);
        assert_eq!(bare_nl.line_range(0), Some(0..0));
        assert_eq!(bare_nl.line_range_with_newline(0), Some(0..1));
        assert_eq!(bare_nl.line_range(1), Some(1..1));
    }

    #[test]
    fn crlf_and_standalone_cr() {
        let src = "ab\r\ncd\ne\rf\r\n";
        let idx = LineIndex::new(src);
        assert_eq!(idx.line_count(), 4);
        assert_eq!(idx.line_range(0), Some(0..2));
        assert_eq!(idx.line_range_with_newline(0), Some(0..4));
        assert_eq!(idx.line_range(1), Some(4..6));
        assert_eq!(idx.line_range_with_newline(1), Some(4..7));
        // Standalone `\r` stays in content: `"e\rf"` at 7..10
        assert_eq!(idx.line_range(2), Some(7..10));
        assert_eq!(idx.line_range_with_newline(2), Some(7..12));
        assert_eq!(idx.line_range(3), Some(12..12));

        // Byte line_col preserves exact offset distance within CRLF line
        assert_eq!(idx.line_col(2), LineCol { line: 0, col: 2 });
        assert_eq!(idx.line_col(3), LineCol { line: 0, col: 3 });
        assert_eq!(idx.line_col(4), LineCol { line: 1, col: 0 });

        // LSP UTF-16 clamps `\r|\n` cleanly to content end (col 2), never splitting CRLF
        assert_eq!(idx.line_col_utf16(2), Utf16LineCol { line: 0, col: 2 });
        assert_eq!(idx.line_col_utf16(3), Utf16LineCol { line: 0, col: 2 });
        assert_eq!(idx.line_col_utf16(4), Utf16LineCol { line: 1, col: 0 });
        assert_eq!(idx.utf16_to_offset(0, 2), 2);
        assert_eq!(idx.utf16_to_offset(0, 3), 2);
        assert_eq!(idx.utf16_to_offset(0, 99), 2);
        assert_eq!(idx.utf16_to_offset(1, 0), 4);
        assert_eq!(idx.offset(LineCol { line: 0, col: 99 }), 2);

        let bare_crlf = LineIndex::new("\r\n");
        assert_eq!(bare_crlf.line_count(), 2);
        assert_eq!(bare_crlf.line_range(0), Some(0..0));
        assert_eq!(bare_crlf.line_range_with_newline(0), Some(0..2));
        assert_eq!(
            bare_crlf.line_col_utf16(1),
            Utf16LineCol { line: 0, col: 0 }
        );
        assert_eq!(
            bare_crlf.line_col_utf16(2),
            Utf16LineCol { line: 1, col: 0 }
        );
    }

    #[test]
    fn multibyte_utf8_bmp_and_astral_roundtrip() {
        // 'a' (1B, 1 u16), 'é' (2B, 1 u16), '中' (3B, 1 u16), '🦀' (4B, 2 u16), 'b' (1B, 1 u16)
        let src = "aé中🦀b\r\n🦀🦀\nplain";
        let idx = LineIndex::new(src);
        assert_eq!(idx.line_count(), 3);
        assert_eq!(idx.line_range(0), Some(0..11));
        assert_eq!(idx.line_range(1), Some(13..21));
        assert_eq!(idx.line_range(2), Some(22..27));

        // Exhaustive check across every valid char boundary in line 0
        let line0_expected: &[(u32, u32, u32)] = &[
            (0, 0, 0),   // 'a'
            (1, 1, 1),   // 'é'
            (3, 3, 2),   // '中'
            (6, 6, 3),   // '🦀'
            (10, 10, 5), // 'b'
            (11, 11, 6), // EOL before \r\n
        ];
        for &(off, byte_col, utf16_col) in line0_expected {
            assert!(src.is_char_boundary(off as usize));
            assert_eq!(
                idx.line_col(off),
                LineCol {
                    line: 0,
                    col: byte_col
                }
            );
            assert_eq!(
                idx.line_col_utf16(off),
                Utf16LineCol {
                    line: 0,
                    col: utf16_col
                }
            );
            assert_eq!(
                idx.offset(LineCol {
                    line: 0,
                    col: byte_col
                }),
                off
            );
            assert_eq!(idx.utf16_to_offset(0, utf16_col), off);
        }

        // Mid-char UTF-8 byte offsets floor-clamp to char start
        // Inside 'é' (1..3): byte 2 -> col 1 (byte) / 1 (utf16)
        assert_eq!(idx.line_col(2), LineCol { line: 0, col: 1 });
        assert_eq!(idx.line_col_utf16(2), Utf16LineCol { line: 0, col: 1 });
        // Inside '中' (3..6): bytes 4, 5 -> col 3 (byte) / 2 (utf16)
        for mid in [4, 5] {
            assert_eq!(idx.line_col(mid), LineCol { line: 0, col: 3 });
            assert_eq!(idx.line_col_utf16(mid), Utf16LineCol { line: 0, col: 2 });
        }
        // Inside '🦀' (6..10): bytes 7, 8, 9 -> col 6 (byte) / 3 (utf16)
        for mid in [7, 8, 9] {
            assert_eq!(idx.line_col(mid), LineCol { line: 0, col: 6 });
            assert_eq!(idx.line_col_utf16(mid), Utf16LineCol { line: 0, col: 3 });
        }

        // Low-surrogate UTF-16 column inside '🦀' (col 4) floor-clamps to byte 6 (start of '🦀')
        assert_eq!(idx.utf16_to_offset(0, 4), 6);

        // Consecutive astral chars on line 1 ("🦀🦀" at 13..21)
        assert_eq!(idx.utf16_to_offset(1, 0), 13);
        assert_eq!(idx.utf16_to_offset(1, 1), 13); // low surrogate of 1st 🦀
        assert_eq!(idx.utf16_to_offset(1, 2), 17);
        assert_eq!(idx.utf16_to_offset(1, 3), 17); // low surrogate of 2nd 🦀
        assert_eq!(idx.utf16_to_offset(1, 4), 21);
        assert_eq!(idx.utf16_to_offset(1, u32::MAX), 21);

        // Every byte offset 0..=src.len() produces a valid char boundary through round-trip
        for off in 0..=(src.len() as u32) {
            let lc = idx.line_col(off);
            let back_lc = idx.offset(lc);
            assert!(src.is_char_boundary(back_lc as usize));
            let u16 = idx.line_col_utf16(off);
            let back_u16 = idx.utf16_to_offset(u16.line, u16.col);
            assert!(src.is_char_boundary(back_u16 as usize));
        }
    }

    #[test]
    fn source_map_and_source_file_helpers() {
        let mut sm = SourceMap::new();
        let fid = sm.add_file("demo.mink", "package main\r\n// 🦀\nfn main() {}");
        assert_eq!(sm.files().len(), 1);
        let file = sm.get(fid).unwrap();
        assert_eq!(file.line_text(0), Some("package main"));
        assert_eq!(file.line_text(1), Some("// 🦀"));
        assert_eq!(file.line_text(2), Some("fn main() {}"));
        assert_eq!(file.line_text(3), None);

        assert_eq!(sm.line_col(fid, 14), Some(LineCol { line: 1, col: 0 }));
        assert_eq!(sm.line_col_1based(fid, 14), Some((2, 1)));
        // "// 🦀" has 3 ASCII bytes + 4 UTF-8 bytes (= 2 UTF-16 units) -> EOL at byte 21, utf16 col 5
        assert_eq!(
            sm.line_col_utf16(fid, 21),
            Some(Utf16LineCol { line: 1, col: 5 })
        );
        assert_eq!(sm.utf16_to_offset(fid, 1, 5), Some(21));
        assert_eq!(sm.utf16_to_offset(fid, 1, 4), Some(17)); // low surrogate clamps to '🦀'
        assert!(sm.line_index(fid).is_some());

        // FileId::DUMMY returns None cleanly
        assert_eq!(sm.line_index(FileId::DUMMY), None);
        assert_eq!(sm.line_col(FileId::DUMMY, 0), None);
        assert_eq!(sm.line_col_1based(FileId::DUMMY, 0), None);
        assert_eq!(sm.line_col_utf16(FileId::DUMMY, 0), None);
        assert_eq!(sm.utf16_to_offset(FileId::DUMMY, 0, 0), None);
        assert_eq!(
            LineCol {
                line: u32::MAX,
                col: u32::MAX,
            }
            .one_based(),
            (u32::MAX, u32::MAX)
        );
    }

    #[test]
    fn span_helpers_and_resolve_span() {
        let mut sm = SourceMap::new();
        let empty_id = sm.add_file("empty.mink", "");
        let fid = sm.add_file("src/demo.mink", "package main\r\n// 🦀\nfn main() {}");

        assert!(Span::DUMMY.is_dummy());
        assert_eq!(Span::DUMMY.end_point(), Span::DUMMY);

        let real = Span::new(fid, 14, 21);
        assert!(!real.is_dummy());
        assert_eq!(Span::DUMMY.or(real), real);
        assert_eq!(real.or(Span::DUMMY), real);
        assert_eq!(real.end_point(), Span::new(fid, 20, 21));

        let point = Span::new(fid, 14, 14);
        assert_eq!(point.end_point(), Span::new(fid, 14, 14));
        let single = Span::new(fid, 14, 15);
        assert_eq!(single.end_point(), Span::new(fid, 14, 15));

        assert_eq!(sm.file_name(fid), Some("src/demo.mink"));
        assert_eq!(sm.file_name(FileId::DUMMY), None);
        assert_eq!(sm.file_name(FileId(999)), None);

        assert_eq!(sm.resolve_span(Span::DUMMY), None);
        assert_eq!(sm.resolve_span(Span::new(FileId(999), 0, 1)), None);

        // Empty file clamps cleanly to (1, 1) even at u32::MAX
        assert_eq!(
            sm.resolve_span(Span::new(empty_id, 0, 0)),
            Some((empty_id, "empty.mink", 1, 1))
        );
        assert_eq!(
            sm.resolve_span(Span::new(empty_id, u32::MAX, u32::MAX)),
            Some((empty_id, "empty.mink", 1, 1))
        );

        // Exact line/col after CRLF and mid-UTF-8 byte floor clamping
        assert_eq!(
            sm.resolve_span(Span::new(fid, 14, 17)),
            Some((fid, "src/demo.mink", 2, 1))
        );
        // Byte 19 is inside 4-byte '🦀' (bytes 17..21) -> floor-clamps to byte 17 -> 1-based col 4
        assert_eq!(
            sm.resolve_span(Span::new(fid, 19, 21)),
            Some((fid, "src/demo.mink", 2, 4))
        );
        // Past EOF clamps to EOF on line 3 ("fn main() {}" len 12 -> col 13)
        assert_eq!(
            sm.resolve_span(Span::new(fid, u32::MAX, u32::MAX)),
            Some((fid, "src/demo.mink", 3, 13))
        );
    }
}
