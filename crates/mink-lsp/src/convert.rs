//! Conversions between Mink byte spans/diagnostics/paths and LSP UTF-16 positions/ranges/URIs.

use std::path::{Path, PathBuf};
use std::str::FromStr;

use lsp_types::{
    Diagnostic as LspDiagnostic, DiagnosticRelatedInformation, DiagnosticSeverity, Location,
    NumberOrString, Position, Range, Uri,
};
use mink_diagnostics::{Diagnostic, DiagnosticBag, Severity};
use mink_span::{FileId, SourceMap, Span};

/// Converts a byte offset in `text` to an LSP UTF-16 `(line, character)` [`Position`].
pub fn offset_to_position(text: &str, byte_offset: usize) -> Position {
    let clamped = clamp_to_char_boundary(text, byte_offset);
    let mut line: u32 = 0;
    let mut col_utf16: u32 = 0;
    for ch in text[..clamped].chars() {
        if ch == '\n' {
            line += 1;
            col_utf16 = 0;
        } else {
            col_utf16 += ch.len_utf16() as u32;
        }
    }
    Position::new(line, col_utf16)
}

/// Converts an LSP UTF-16 [`Position`] to a byte offset in `text`.
pub fn position_to_offset(text: &str, pos: Position) -> usize {
    let mut cur_line: u32 = 0;
    let mut cur_col_utf16: u32 = 0;
    for (byte_idx, ch) in text.char_indices() {
        if cur_line == pos.line && cur_col_utf16 >= pos.character {
            return byte_idx;
        }
        if ch == '\n' {
            if cur_line == pos.line {
                return byte_idx;
            }
            cur_line += 1;
            cur_col_utf16 = 0;
        } else {
            cur_col_utf16 += ch.len_utf16() as u32;
        }
    }
    text.len()
}

/// Converts a Mink [`Span`] to an LSP [`Range`] using the file's source text in `sources`.
pub fn span_to_range(sources: &SourceMap, span: Span) -> Option<Range> {
    if span.is_dummy() {
        return None;
    }
    let file = sources.get(span.file)?;
    let text = &file.source;
    let start = offset_to_position(text, span.start as usize);
    let end = offset_to_position(text, span.end as usize);
    Some(Range::new(start, end))
}

/// Converts a Mink [`Span`] to an LSP [`Location`] (resolving disk paths or `file://` URIs).
pub fn span_to_location(sources: &SourceMap, span: Span) -> Option<Location> {
    let range = span_to_range(sources, span)?;
    let name = &sources.get(span.file)?.name;
    let uri = name_to_uri(name)?;
    Some(Location::new(uri, range))
}

/// Parses a `file://` LSP [`Uri`] into a local filesystem [`PathBuf`].
pub fn uri_to_path(uri: &Uri) -> Option<PathBuf> {
    let raw = uri.as_str();
    let stripped = raw.strip_prefix("file://")?;
    let path_str = stripped.strip_prefix("localhost").unwrap_or(stripped);
    Some(PathBuf::from(percent_decode(path_str)))
}

/// Formats a filesystem [`Path`] into a `file://` LSP [`Uri`].
pub fn path_to_uri(path: &Path) -> Option<Uri> {
    let abs = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir().ok()?.join(path)
    };
    let s = abs.to_string_lossy();
    let encoded = percent_encode_path(&s);
    let raw = if encoded.starts_with('/') {
        format!("file://{encoded}")
    } else {
        format!("file:///{encoded}")
    };
    Uri::from_str(&raw).ok()
}

/// Converts a `SourceMap` file name (either a disk path or virtual `std/...` path) to a [`Uri`].
pub fn name_to_uri(name: &str) -> Option<Uri> {
    if name.starts_with("file://") {
        return Uri::from_str(name).ok();
    }
    let path = Path::new(name);
    if path.is_absolute() {
        return path_to_uri(path);
    }
    // Virtual file such as `std/fmt/fmt.mink`
    let encoded = percent_encode_path(name);
    Uri::from_str(&format!("file:///mink-virtual/{encoded}")).ok()
}

/// Collects all LSP diagnostics belonging to `target_file` from a Mink [`DiagnosticBag`].
pub fn diagnostics_for_file(
    bag: &DiagnosticBag,
    sources: &SourceMap,
    target_file: FileId,
) -> Vec<LspDiagnostic> {
    let mut out = Vec::new();
    for diag in bag.iter() {
        if let Some(lsp_diag) = convert_diagnostic(diag, sources, target_file) {
            out.push(lsp_diag);
        }
    }
    out
}

fn convert_diagnostic(
    diag: &Diagnostic,
    sources: &SourceMap,
    target_file: FileId,
) -> Option<LspDiagnostic> {
    let primary = diag.labels.first()?;
    if primary.span.file != target_file {
        return None;
    }
    let range = span_to_range(sources, primary.span)?;
    let severity = Some(match diag.severity {
        Severity::Error => DiagnosticSeverity::ERROR,
        Severity::Warning => DiagnosticSeverity::WARNING,
        Severity::Advice => DiagnosticSeverity::INFORMATION,
    });
    let code = diag
        .code
        .as_ref()
        .map(|c| NumberOrString::String(c.clone()));

    let mut message = diag.message.clone();
    if !primary.message.is_empty() && primary.message != diag.message {
        message.push_str(&format!("\n{}", primary.message));
    }
    if let Some(help) = &diag.help {
        message.push_str(&format!("\nhelp: {help}"));
    }
    for note in &diag.notes {
        message.push_str(&format!("\nnote: {note}"));
    }

    let related: Vec<DiagnosticRelatedInformation> = diag
        .labels
        .iter()
        .skip(1)
        .filter_map(|lbl| {
            let loc = span_to_location(sources, lbl.span)?;
            Some(DiagnosticRelatedInformation {
                location: loc,
                message: lbl.message.clone(),
            })
        })
        .collect();

    Some(LspDiagnostic {
        range,
        severity,
        code,
        code_description: None,
        source: Some("mink".to_owned()),
        message,
        related_information: if related.is_empty() {
            None
        } else {
            Some(related)
        },
        tags: None,
        data: None,
    })
}

fn clamp_to_char_boundary(s: &str, mut idx: usize) -> usize {
    if idx >= s.len() {
        return s.len();
    }
    while idx > 0 && !s.is_char_boundary(idx) {
        idx -= 1;
    }
    idx
}

fn percent_decode(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%'
            && i + 2 < bytes.len()
            && let (Some(hi), Some(lo)) = (hex_val(bytes[i + 1]), hex_val(bytes[i + 2]))
        {
            out.push((hi << 4) | lo);
            i += 3;
            continue;
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn percent_encode_path(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for &b in s.as_bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'/' | b'-' | b'_' | b'.' | b'~' | b':') {
            out.push(b as char);
        } else {
            out.push('%');
            out.push(hex_upper(b >> 4));
            out.push(hex_upper(b & 0x0f));
        }
    }
    out
}

fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn hex_upper(v: u8) -> char {
    match v {
        0..=9 => (b'0' + v) as char,
        _ => (b'A' + (v - 10)) as char,
    }
}
