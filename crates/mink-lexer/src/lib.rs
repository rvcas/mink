use mink_diagnostics::{Diagnostic, DiagnosticBag};
use mink_span::{FileId, Interner, Span, Symbol};
use soa_rs::{Soa, Soars};

/// Lexical token kind for Mink source code.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenKind {
    // Keywords
    Package,
    Import,
    Type,
    Struct,
    Enum,
    Interface,
    Impl,
    For,
    Fn,
    Macro,
    If,
    Else,
    Match,
    Return,
    Break,
    Continue,
    Go,
    Defer,
    Select,
    Chan,
    Map,
    Range,
    Var,
    True,
    False,
    SelfLower,
    SelfUpper,

    // Identifiers and literals
    Ident(Symbol),
    Int(u64),
    Str(Symbol),

    // Operators and punctuation
    ColonEq,
    Eq,
    EqEq,
    BangEq,
    Lt,
    LtEq,
    Gt,
    GtEq,
    Plus,
    Minus,
    Star,
    Slash,
    Percent,
    AmpAmp,
    PipePipe,
    Bang,
    Amp,
    LArrow,
    FatArrow,
    Question,
    LParen,
    RParen,
    LBrace,
    RBrace,
    LBracket,
    RBracket,
    Comma,
    Colon,
    Dot,
    Semi,
    Hash,

    Eof,
}

impl TokenKind {
    /// Returns whether a newline or EOF immediately following this token
    /// triggers Go-style automatic semicolon insertion (ASI).
    pub const fn ends_statement(self) -> bool {
        matches!(
            self,
            Self::Ident(_)
                | Self::Int(_)
                | Self::Str(_)
                | Self::True
                | Self::False
                | Self::SelfLower
                | Self::SelfUpper
                | Self::Return
                | Self::Break
                | Self::Continue
                | Self::RParen
                | Self::RBracket
                | Self::RBrace
                | Self::Question
        )
    }

    pub const fn description(self) -> &'static str {
        match self {
            Self::Package => "`package`",
            Self::Import => "`import`",
            Self::Type => "`type`",
            Self::Struct => "`struct`",
            Self::Enum => "`enum`",
            Self::Interface => "`interface`",
            Self::Impl => "`impl`",
            Self::For => "`for`",
            Self::Fn => "`fn`",
            Self::Macro => "`macro`",
            Self::If => "`if`",
            Self::Else => "`else`",
            Self::Match => "`match`",
            Self::Return => "`return`",
            Self::Break => "`break`",
            Self::Continue => "`continue`",
            Self::Go => "`go`",
            Self::Defer => "`defer`",
            Self::Select => "`select`",
            Self::Chan => "`chan`",
            Self::Map => "`map`",
            Self::Range => "`range`",
            Self::Var => "`var`",
            Self::True => "`true`",
            Self::False => "`false`",
            Self::SelfLower => "`self`",
            Self::SelfUpper => "`Self`",
            Self::Ident(_) => "identifier",
            Self::Int(_) => "integer literal",
            Self::Str(_) => "string literal",
            Self::ColonEq => "`:=`",
            Self::Eq => "`=`",
            Self::EqEq => "`==`",
            Self::BangEq => "`!=`",
            Self::Lt => "`<`",
            Self::LtEq => "`<=`",
            Self::Gt => "`>`",
            Self::GtEq => "`>=`",
            Self::Plus => "`+`",
            Self::Minus => "`-`",
            Self::Star => "`*`",
            Self::Slash => "`/`",
            Self::Percent => "`%`",
            Self::AmpAmp => "`&&`",
            Self::PipePipe => "`||`",
            Self::Bang => "`!`",
            Self::Amp => "`&`",
            Self::LArrow => "`<-`",
            Self::FatArrow => "`=>`",
            Self::Question => "`?`",
            Self::LParen => "`(`",
            Self::RParen => "`)`",
            Self::LBrace => "`{`",
            Self::RBrace => "`}`",
            Self::LBracket => "`[`",
            Self::RBracket => "`]`",
            Self::Comma => "`,`",
            Self::Colon => "`:`",
            Self::Dot => "`.`",
            Self::Semi => "`;`",
            Self::Hash => "`#`",
            Self::Eof => "end of file",
        }
    }
}

/// Structure-of-Arrays token stored in `Soa<Token>`.
#[derive(Soars, Debug, Clone, Copy, PartialEq, Eq)]
#[soa_derive(Debug, PartialEq, Eq)]
pub struct Token {
    pub kind: TokenKind,
    pub span: Span,
}

/// Lexes `source` into a Struct-of-Arrays token buffer with Go-style ASI.
pub fn lex(
    file: FileId,
    source: &str,
    interner: &mut Interner,
    diagnostics: &mut DiagnosticBag,
) -> Soa<Token> {
    let mut lexer = Lexer {
        file,
        src: source,
        bytes: source.as_bytes(),
        pos: 0,
        insert_semi: false,
        tokens: Soa::new(),
        interner,
        diagnostics,
    };
    lexer.run();
    lexer.tokens
}

struct Lexer<'a> {
    file: FileId,
    src: &'a str,
    bytes: &'a [u8],
    pos: usize,
    insert_semi: bool,
    tokens: Soa<Token>,
    interner: &'a mut Interner,
    diagnostics: &'a mut DiagnosticBag,
}

impl<'a> Lexer<'a> {
    fn run(&mut self) {
        loop {
            if let Some(nl_span) = self.skip_whitespace_and_comments() {
                if self.insert_semi {
                    self.emit(TokenKind::Semi, nl_span);
                }
                continue;
            }

            if self.pos >= self.bytes.len() {
                let eof_pos = self.pos as u32;
                let eof_span = Span::new(self.file, eof_pos, eof_pos);
                if self.insert_semi {
                    self.emit(TokenKind::Semi, eof_span);
                }
                self.emit(TokenKind::Eof, eof_span);
                break;
            }

            let start = self.pos;
            let b = self.bytes[self.pos];

            if is_ident_start(b) {
                self.lex_ident(start);
                continue;
            }

            if b.is_ascii_digit() {
                self.lex_int(start);
                continue;
            }

            if b == b'"' {
                self.lex_string(start);
                continue;
            }

            self.pos += 1;
            let kind = match b {
                b'+' => TokenKind::Plus,
                b'-' => TokenKind::Minus,
                b'*' => TokenKind::Star,
                b'/' => TokenKind::Slash,
                b'%' => TokenKind::Percent,
                b'(' => TokenKind::LParen,
                b')' => TokenKind::RParen,
                b'{' => TokenKind::LBrace,
                b'}' => TokenKind::RBrace,
                b'[' => TokenKind::LBracket,
                b']' => TokenKind::RBracket,
                b',' => TokenKind::Comma,
                b'.' => TokenKind::Dot,
                b';' => TokenKind::Semi,
                b'?' => TokenKind::Question,
                b'#' => TokenKind::Hash,
                b':' => {
                    if self.eat(b'=') {
                        TokenKind::ColonEq
                    } else {
                        TokenKind::Colon
                    }
                }
                b'=' => {
                    if self.eat(b'=') {
                        TokenKind::EqEq
                    } else if self.eat(b'>') {
                        TokenKind::FatArrow
                    } else {
                        TokenKind::Eq
                    }
                }
                b'!' => {
                    if self.eat(b'=') {
                        TokenKind::BangEq
                    } else {
                        TokenKind::Bang
                    }
                }
                b'<' => {
                    if self.eat(b'=') {
                        TokenKind::LtEq
                    } else if self.eat(b'-') {
                        TokenKind::LArrow
                    } else {
                        TokenKind::Lt
                    }
                }
                b'>' => {
                    if self.eat(b'=') {
                        TokenKind::GtEq
                    } else {
                        TokenKind::Gt
                    }
                }
                b'&' => {
                    if self.eat(b'&') {
                        TokenKind::AmpAmp
                    } else {
                        TokenKind::Amp
                    }
                }
                b'|' => {
                    if self.eat(b'|') {
                        TokenKind::PipePipe
                    } else {
                        let span = self.span_from(start);
                        self.diagnostics.push(
                            Diagnostic::error("unexpected character `|`")
                                .with_code("E0001")
                                .with_label(span, "expected `||` for logical OR"),
                        );
                        continue;
                    }
                }
                _ => {
                    // Advance past a full UTF-8 char if multi-byte.
                    if b >= 0x80 {
                        while self.pos < self.bytes.len() && (self.bytes[self.pos] & 0xC0) == 0x80 {
                            self.pos += 1;
                        }
                    }
                    let span = self.span_from(start);
                    let bad = &self.src[start..self.pos];
                    self.diagnostics.push(
                        Diagnostic::error(format!("unexpected character `{bad}`"))
                            .with_code("E0001")
                            .with_label(span, "unrecognized token"),
                    );
                    continue;
                }
            };

            let span = self.span_from(start);
            self.emit(kind, span);
        }
    }

    /// Skips spaces, tabs, CRs, newlines, and comments.
    /// Returns `Some(span)` if a newline (or newline-containing block comment) was
    /// encountered so the caller can perform Go-style ASI.
    fn skip_whitespace_and_comments(&mut self) -> Option<Span> {
        while self.pos < self.bytes.len() {
            match self.bytes[self.pos] {
                b' ' | b'\t' | b'\r' => {
                    self.pos += 1;
                }
                b'\n' => {
                    let start = self.pos;
                    self.pos += 1;
                    return Some(self.span_from(start));
                }
                b'/' if self.peek_at(1) == Some(b'/') => {
                    self.pos += 2;
                    while self.pos < self.bytes.len() && self.bytes[self.pos] != b'\n' {
                        self.pos += 1;
                    }
                }
                b'/' if self.peek_at(1) == Some(b'*') => {
                    let start = self.pos;
                    self.pos += 2;
                    let mut saw_newline = false;
                    let mut closed = false;
                    while self.pos < self.bytes.len() {
                        if self.bytes[self.pos] == b'\n' {
                            saw_newline = true;
                        }
                        if self.bytes[self.pos] == b'*' && self.peek_at(1) == Some(b'/') {
                            self.pos += 2;
                            closed = true;
                            break;
                        }
                        self.pos += 1;
                    }
                    if !closed {
                        let span = self.span_from(start);
                        self.diagnostics.push(
                            Diagnostic::error("unterminated block comment")
                                .with_code("E0002")
                                .with_label(span, "block comment starts here and is never closed"),
                        );
                    }
                    if saw_newline {
                        return Some(self.span_from(start));
                    }
                }
                _ => break,
            }
        }
        None
    }

    fn lex_ident(&mut self, start: usize) {
        while self.pos < self.bytes.len() && is_ident_continue(self.bytes[self.pos]) {
            self.pos += 1;
        }
        let text = &self.src[start..self.pos];
        let kind = match text {
            "package" => TokenKind::Package,
            "import" => TokenKind::Import,
            "type" => TokenKind::Type,
            "struct" => TokenKind::Struct,
            "enum" => TokenKind::Enum,
            "interface" => TokenKind::Interface,
            "impl" => TokenKind::Impl,
            "for" => TokenKind::For,
            "fn" => TokenKind::Fn,
            "macro" => TokenKind::Macro,
            "if" => TokenKind::If,
            "else" => TokenKind::Else,
            "match" => TokenKind::Match,
            "return" => TokenKind::Return,
            "break" => TokenKind::Break,
            "continue" => TokenKind::Continue,
            "go" => TokenKind::Go,
            "defer" => TokenKind::Defer,
            "select" => TokenKind::Select,
            "chan" => TokenKind::Chan,
            "map" => TokenKind::Map,
            "range" => TokenKind::Range,
            "var" => TokenKind::Var,
            "true" => TokenKind::True,
            "false" => TokenKind::False,
            "self" => TokenKind::SelfLower,
            "Self" => TokenKind::SelfUpper,
            _ => TokenKind::Ident(self.interner.intern(text)),
        };
        let span = self.span_from(start);
        self.emit(kind, span);
    }

    fn lex_int(&mut self, start: usize) {
        while self.pos < self.bytes.len()
            && (self.bytes[self.pos].is_ascii_digit() || self.bytes[self.pos] == b'_')
        {
            self.pos += 1;
        }
        let span = self.span_from(start);
        let raw = &self.src[start..self.pos];
        let cleaned: String = raw.chars().filter(|&c| c != '_').collect();
        match cleaned.parse::<u64>() {
            Ok(val) => self.emit(TokenKind::Int(val), span),
            Err(_) => {
                self.diagnostics.push(
                    Diagnostic::error(format!("integer literal `{raw}` is out of range"))
                        .with_code("E0003")
                        .with_label(span, "literal does not fit in 64 bits"),
                );
                self.emit(TokenKind::Int(0), span);
            }
        }
    }

    fn lex_string(&mut self, start: usize) {
        // Consume opening `"`.
        self.pos += 1;
        let mut out = String::new();
        let mut closed = false;
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'"' {
                self.pos += 1;
                closed = true;
                break;
            }
            if b == b'\n' {
                break;
            }
            if b == b'\\' {
                let esc_start = self.pos;
                self.pos += 1;
                if self.pos >= self.bytes.len() {
                    break;
                }
                let esc = self.bytes[self.pos];
                self.pos += 1;
                match esc {
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'\\' => out.push('\\'),
                    b'"' => out.push('"'),
                    b'0' => out.push('\0'),
                    other => {
                        let span = self.span_from(esc_start);
                        self.diagnostics.push(
                            Diagnostic::error(format!(
                                "unknown escape sequence `\\{}`",
                                other as char
                            ))
                            .with_code("E0005")
                            .with_label(span, "invalid escape in string literal"),
                        );
                    }
                }
            } else {
                let ch = self.src[self.pos..].chars().next().unwrap();
                out.push(ch);
                self.pos += ch.len_utf8();
            }
        }
        let span = self.span_from(start);
        if !closed {
            self.diagnostics.push(
                Diagnostic::error("unterminated string literal")
                    .with_code("E0004")
                    .with_label(span, "string starts here and is never closed"),
            );
        }
        let sym = self.interner.intern(&out);
        self.emit(TokenKind::Str(sym), span);
    }

    #[inline]
    fn eat(&mut self, expected: u8) -> bool {
        if self.pos < self.bytes.len() && self.bytes[self.pos] == expected {
            self.pos += 1;
            true
        } else {
            false
        }
    }

    #[inline]
    fn peek_at(&self, offset: usize) -> Option<u8> {
        self.bytes.get(self.pos + offset).copied()
    }

    #[inline]
    fn span_from(&self, start: usize) -> Span {
        Span::new(self.file, start as u32, self.pos as u32)
    }

    #[inline]
    fn emit(&mut self, kind: TokenKind, span: Span) {
        self.insert_semi = kind.ends_statement();
        self.tokens.push(Token { kind, span });
    }
}

#[inline]
const fn is_ident_start(b: u8) -> bool {
    b.is_ascii_alphabetic() || b == b'_'
}

#[inline]
const fn is_ident_continue(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}
