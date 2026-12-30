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
    Extern,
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
    Const,
    True,
    False,
    SelfLower,
    SelfUpper,

    // Identifiers and literals
    Ident(Symbol),
    Int(u64),
    Float(u64),
    Rune(u32),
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
    PlusEq,
    MinusEq,
    StarEq,
    SlashEq,
    PercentEq,
    AmpAmp,
    PipePipe,
    Bang,
    Amp,
    Pipe,
    Caret,
    Shl,
    Shr,
    AmpEq,
    PipeEq,
    CaretEq,
    ShlEq,
    ShrEq,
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
    DotDot,
    DotDotEq,
    DotDotDot,
    Semi,
    Hash,
    Dollar,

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
                | Self::Float(_)
                | Self::Rune(_)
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
            Self::Extern => "`extern`",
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
            Self::Const => "`const`",
            Self::True => "`true`",
            Self::False => "`false`",
            Self::SelfLower => "`self`",
            Self::SelfUpper => "`Self`",
            Self::Ident(_) => "identifier",
            Self::Int(_) => "integer literal",
            Self::Float(_) => "float literal",
            Self::Rune(_) => "rune literal",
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
            Self::PlusEq => "`+=`",
            Self::MinusEq => "`-=`",
            Self::StarEq => "`*=`",
            Self::SlashEq => "`/=`",
            Self::PercentEq => "`%=`",
            Self::AmpAmp => "`&&`",
            Self::PipePipe => "`||`",
            Self::Bang => "`!`",
            Self::Amp => "`&`",
            Self::Pipe => "`|`",
            Self::Caret => "`^`",
            Self::Shl => "`<<`",
            Self::Shr => "`>>`",
            Self::AmpEq => "`&=`",
            Self::PipeEq => "`|=`",
            Self::CaretEq => "`^=`",
            Self::ShlEq => "`<<=`",
            Self::ShrEq => "`>>=`",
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
            Self::DotDot => "`..`",
            Self::DotDotEq => "`..=`",
            Self::DotDotDot => "`...`",
            Self::Semi => "`;`",
            Self::Hash => "`#`",
            Self::Dollar => "`$`",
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
    /// `true` when this token is a synthetic semicolon inserted by Go-style ASI
    /// rather than an explicit `;` written in source.
    pub is_asi: bool,
}

impl Token {
    /// Returns `true` if this token is a synthetic semicolon inserted by Go-style ASI
    /// rather than an explicit `;` written in `source`.
    #[inline]
    pub fn is_asi_semi(self, source: &str) -> bool {
        self.kind == TokenKind::Semi
            && (self.is_asi || source.as_bytes().get(self.span.start as usize) != Some(&b';'))
    }
}

/// Kind of non-semantic lexical trivia preserved by [`lex_with_trivia`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TriviaKind {
    /// Contiguous horizontal whitespace (`' '`, `'\t'`, or standalone `'\r'` not followed by `'\n'`).
    Whitespace,
    /// Single line break (`"\n"` or `"\r\n"`).
    Newline,
    /// Line comment (`// ...`), excluding its terminating `\n` or `\r\n`.
    LineComment,
    /// Block comment (`/* ... */`, Go-style non-nested; runs to EOF if unterminated).
    BlockComment,
}

/// Structure-of-Arrays trivia entry stored in `Soa<Trivia>`.
#[derive(Soars, Debug, Clone, Copy, PartialEq, Eq)]
#[soa_derive(Debug, PartialEq, Eq)]
pub struct Trivia {
    pub kind: TriviaKind,
    pub span: Span,
}

/// Output of [`lex_with_trivia`]: the standard SoA token stream (identical to [`lex`])
/// paired with the source-ordered SoA trivia stream.
#[derive(Debug, PartialEq, Eq)]
pub struct LexedWithTrivia {
    pub tokens: Soa<Token>,
    pub trivia: Soa<Trivia>,
}

/// Lexes `source` into a Struct-of-Arrays token buffer with Go-style ASI.
pub fn lex(
    file: FileId,
    source: &str,
    interner: &mut Interner,
    diagnostics: &mut DiagnosticBag,
) -> Soa<Token> {
    let mut lexer = Lexer::<false> {
        file,
        src: source,
        bytes: source.as_bytes(),
        pos: 0,
        insert_semi: false,
        tokens: Soa::new(),
        trivia: Soa::new(),
        interner,
        diagnostics,
    };
    lexer.run();
    lexer.tokens
}

/// Lexes `source` into both the standard SoA token buffer (identical to [`lex`])
/// and a source-ordered SoA trivia buffer preserving comments, whitespace, and newlines.
pub fn lex_with_trivia(
    file: FileId,
    source: &str,
    interner: &mut Interner,
    diagnostics: &mut DiagnosticBag,
) -> LexedWithTrivia {
    let mut lexer = Lexer::<true> {
        file,
        src: source,
        bytes: source.as_bytes(),
        pos: 0,
        insert_semi: false,
        tokens: Soa::new(),
        trivia: Soa::new(),
        interner,
        diagnostics,
    };
    lexer.run();
    LexedWithTrivia {
        tokens: lexer.tokens,
        trivia: lexer.trivia,
    }
}

struct Lexer<'a, const TRACK_TRIVIA: bool> {
    file: FileId,
    src: &'a str,
    bytes: &'a [u8],
    pos: usize,
    insert_semi: bool,
    tokens: Soa<Token>,
    trivia: Soa<Trivia>,
    interner: &'a mut Interner,
    diagnostics: &'a mut DiagnosticBag,
}

impl<'a, const TRACK_TRIVIA: bool> Lexer<'a, TRACK_TRIVIA> {
    fn run(&mut self) {
        loop {
            if let Some(nl_span) = self.skip_whitespace_and_comments() {
                if self.insert_semi {
                    self.emit_asi_semi(nl_span);
                }
                continue;
            }

            if self.pos >= self.bytes.len() {
                let eof_pos = self.pos as u32;
                let eof_span = Span::new(self.file, eof_pos, eof_pos);
                if self.insert_semi {
                    self.emit_asi_semi(eof_span);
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
                self.lex_number(start);
                continue;
            }

            if b == b'"' {
                self.lex_string(start);
                continue;
            }

            if b == b'\'' {
                self.lex_rune(start);
                continue;
            }

            if b == b'`' {
                self.lex_raw_string(start);
                continue;
            }

            self.pos += 1;
            let kind = match b {
                b'+' => {
                    if self.eat(b'=') {
                        TokenKind::PlusEq
                    } else {
                        TokenKind::Plus
                    }
                }
                b'-' => {
                    if self.eat(b'=') {
                        TokenKind::MinusEq
                    } else {
                        TokenKind::Minus
                    }
                }
                b'*' => {
                    if self.eat(b'=') {
                        TokenKind::StarEq
                    } else {
                        TokenKind::Star
                    }
                }
                b'/' => {
                    if self.eat(b'=') {
                        TokenKind::SlashEq
                    } else {
                        TokenKind::Slash
                    }
                }
                b'%' => {
                    if self.eat(b'=') {
                        TokenKind::PercentEq
                    } else {
                        TokenKind::Percent
                    }
                }
                b'^' => {
                    if self.eat(b'=') {
                        TokenKind::CaretEq
                    } else {
                        TokenKind::Caret
                    }
                }
                b'(' => TokenKind::LParen,
                b')' => TokenKind::RParen,
                b'{' => TokenKind::LBrace,
                b'}' => TokenKind::RBrace,
                b'[' => TokenKind::LBracket,
                b']' => TokenKind::RBracket,
                b',' => TokenKind::Comma,
                b'.' => {
                    if self.peek_at(0) == Some(b'.') {
                        if self.peek_at(1) == Some(b'.') {
                            self.pos += 2;
                            TokenKind::DotDotDot
                        } else if self.peek_at(1) == Some(b'=') {
                            self.pos += 2;
                            TokenKind::DotDotEq
                        } else {
                            self.pos += 1;
                            TokenKind::DotDot
                        }
                    } else {
                        TokenKind::Dot
                    }
                }
                b';' => TokenKind::Semi,
                b'?' => TokenKind::Question,
                b'#' => TokenKind::Hash,
                b'$' => TokenKind::Dollar,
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
                    } else if self.eat(b'<') {
                        if self.eat(b'=') {
                            TokenKind::ShlEq
                        } else {
                            TokenKind::Shl
                        }
                    } else {
                        TokenKind::Lt
                    }
                }
                b'>' => {
                    if self.eat(b'=') {
                        TokenKind::GtEq
                    } else if self.eat(b'>') {
                        if self.eat(b'=') {
                            TokenKind::ShrEq
                        } else {
                            TokenKind::Shr
                        }
                    } else {
                        TokenKind::Gt
                    }
                }
                b'&' => {
                    if self.eat(b'&') {
                        TokenKind::AmpAmp
                    } else if self.eat(b'=') {
                        TokenKind::AmpEq
                    } else {
                        TokenKind::Amp
                    }
                }
                b'|' => {
                    if self.eat(b'|') {
                        TokenKind::PipePipe
                    } else if self.eat(b'=') {
                        TokenKind::PipeEq
                    } else {
                        TokenKind::Pipe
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
                b'\r' if self.peek_at(1) == Some(b'\n') => {
                    let start = self.pos;
                    self.pos += 2;
                    let span = self.span_from(start);
                    if TRACK_TRIVIA {
                        self.emit_trivia(TriviaKind::Newline, span);
                    }
                    return Some(span);
                }
                b' ' | b'\t' | b'\r' => {
                    let start = self.pos;
                    self.pos += 1;
                    while self.pos < self.bytes.len() {
                        match self.bytes[self.pos] {
                            b' ' | b'\t' => self.pos += 1,
                            b'\r' if self.peek_at(1) != Some(b'\n') => self.pos += 1,
                            _ => break,
                        }
                    }
                    if TRACK_TRIVIA {
                        let span = self.span_from(start);
                        self.emit_trivia(TriviaKind::Whitespace, span);
                    }
                }
                b'\n' => {
                    let start = self.pos;
                    self.pos += 1;
                    let span = self.span_from(start);
                    if TRACK_TRIVIA {
                        self.emit_trivia(TriviaKind::Newline, span);
                    }
                    return Some(span);
                }
                b'/' if self.peek_at(1) == Some(b'/') => {
                    let start = self.pos;
                    self.pos += 2;
                    while self.pos < self.bytes.len()
                        && self.bytes[self.pos] != b'\n'
                        && !(self.bytes[self.pos] == b'\r' && self.peek_at(1) == Some(b'\n'))
                    {
                        self.pos += 1;
                    }
                    if TRACK_TRIVIA {
                        let span = self.span_from(start);
                        self.emit_trivia(TriviaKind::LineComment, span);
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
                    let span = self.span_from(start);
                    if !closed {
                        self.diagnostics.push(
                            Diagnostic::error("unterminated block comment")
                                .with_code("E0002")
                                .with_label(span, "block comment starts here and is never closed"),
                        );
                    }
                    if TRACK_TRIVIA {
                        self.emit_trivia(TriviaKind::BlockComment, span);
                    }
                    if saw_newline {
                        return Some(span);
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
            "extern" => TokenKind::Extern,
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
            "const" => TokenKind::Const,
            "true" => TokenKind::True,
            "false" => TokenKind::False,
            "self" => TokenKind::SelfLower,
            "Self" => TokenKind::SelfUpper,
            _ => TokenKind::Ident(self.interner.intern(text)),
        };
        let span = self.span_from(start);
        self.emit(kind, span);
    }

    fn lex_number(&mut self, start: usize) {
        // Radix-prefixed integer literals: 0x..., 0b..., 0o...
        if self.bytes[start] == b'0' && self.pos + 1 < self.bytes.len() {
            let prefix = self.bytes[start + 1];
            let radix = match prefix {
                b'x' | b'X' => Some(16u32),
                b'b' | b'B' => Some(2u32),
                b'o' | b'O' => Some(8u32),
                _ => None,
            };
            if let Some(radix) = radix {
                self.pos += 2;
                let digits_start = self.pos;
                while self.pos < self.bytes.len()
                    && (self.bytes[self.pos].is_ascii_alphanumeric()
                        || self.bytes[self.pos] == b'_')
                {
                    self.pos += 1;
                }
                let span = self.span_from(start);
                let raw = &self.src[start..self.pos];
                let digits = &self.src[digits_start..self.pos];
                if !is_valid_digit_group(digits) {
                    let label = if !digits.bytes().any(|b| b.is_ascii_alphanumeric()) {
                        "expected digits after radix prefix"
                    } else {
                        "misplaced `_` separator in numeric literal"
                    };
                    self.diagnostics.push(
                        Diagnostic::error(format!("invalid integer literal `{raw}`"))
                            .with_code("E0003")
                            .with_label(span, label),
                    );
                    self.emit(TokenKind::Int(0), span);
                    return;
                }
                let cleaned: String = digits.chars().filter(|&c| c != '_').collect();
                match u64::from_str_radix(&cleaned, radix) {
                    Ok(val) => self.emit(TokenKind::Int(val), span),
                    Err(_) => {
                        self.diagnostics.push(
                            Diagnostic::error(format!("invalid integer literal `{raw}`"))
                                .with_code("E0003")
                                .with_label(span, "invalid digits or out of 64-bit range"),
                        );
                        self.emit(TokenKind::Int(0), span);
                    }
                }
                return;
            }
        }

        while self.pos < self.bytes.len()
            && (self.bytes[self.pos].is_ascii_digit() || self.bytes[self.pos] == b'_')
        {
            self.pos += 1;
        }
        let int_part = &self.src[start..self.pos];

        let mut is_float = false;
        let mut frac_part: Option<&str> = None;
        let mut exp_part: Option<&str> = None;

        // Decimal point followed by optional `_`s and at least one digit (e.g. `3.14` or malformed `1._5`).
        // Preserves `1.Foo()`, `1._foo()`, and `0..10` as non-floats.
        if self.pos < self.bytes.len() && self.bytes[self.pos] == b'.' {
            let mut k = 1usize;
            while self.peek_at(k) == Some(b'_') {
                k += 1;
            }
            if self.peek_at(k).is_some_and(|c| c.is_ascii_digit()) {
                is_float = true;
                self.pos += 1; // consume `.`
                let frac_start = self.pos;
                while self.pos < self.bytes.len()
                    && (self.bytes[self.pos].is_ascii_digit() || self.bytes[self.pos] == b'_')
                {
                    self.pos += 1;
                }
                frac_part = Some(&self.src[frac_start..self.pos]);
            }
        }

        // Optional scientific exponent: `1e5`, `2.5e-3`, `1E+9` (also catches malformed `1e_5`, `1e+`, `1e`).
        if self.pos < self.bytes.len() && matches!(self.bytes[self.pos], b'e' | b'E') {
            is_float = true;
            self.pos += 1; // consume `e`/`E`
            if self.pos < self.bytes.len() && matches!(self.bytes[self.pos], b'+' | b'-') {
                self.pos += 1;
            }
            let exp_start = self.pos;
            while self.pos < self.bytes.len()
                && (self.bytes[self.pos].is_ascii_digit() || self.bytes[self.pos] == b'_')
            {
                self.pos += 1;
            }
            exp_part = Some(&self.src[exp_start..self.pos]);
        }

        let span = self.span_from(start);
        let raw = &self.src[start..self.pos];
        let groups_valid = is_valid_digit_group(int_part)
            && frac_part.is_none_or(is_valid_digit_group)
            && exp_part.is_none_or(is_valid_digit_group);
        if !groups_valid {
            let label = if exp_part.is_some_and(|e| !e.bytes().any(|b| b.is_ascii_digit())) {
                "exponent has no digits"
            } else {
                "misplaced `_` separator in numeric literal"
            };
            let kind_word = if is_float { "float" } else { "integer" };
            self.diagnostics.push(
                Diagnostic::error(format!("invalid {kind_word} literal `{raw}`"))
                    .with_code("E0003")
                    .with_label(span, label),
            );
            if is_float {
                self.emit(TokenKind::Float(0.0f64.to_bits()), span);
            } else {
                self.emit(TokenKind::Int(0), span);
            }
            return;
        }

        let cleaned: String = raw.chars().filter(|&c| c != '_').collect();
        if is_float {
            match cleaned.parse::<f64>() {
                Ok(val) => self.emit(TokenKind::Float(val.to_bits()), span),
                Err(_) => {
                    self.diagnostics.push(
                        Diagnostic::error(format!("invalid float literal `{raw}`"))
                            .with_code("E0003")
                            .with_label(span, "float literal could not be parsed"),
                    );
                    self.emit(TokenKind::Float(0.0f64.to_bits()), span);
                }
            }
        } else {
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
    }

    fn lex_escape(&mut self, esc_start: usize, in_rune: bool) -> Option<char> {
        let ch = self.src[self.pos..].chars().next()?;
        self.pos += ch.len_utf8();
        match ch {
            'n' => Some('\n'),
            'r' => Some('\r'),
            't' => Some('\t'),
            '\\' => Some('\\'),
            '"' => Some('"'),
            '\'' => Some('\''),
            '0' => Some('\0'),
            'x' => {
                let mut val = 0u32;
                let mut count = 0usize;
                while count < 2
                    && self.pos < self.bytes.len()
                    && self.bytes[self.pos].is_ascii_hexdigit()
                {
                    val = (val << 4) | hex_digit(self.bytes[self.pos]);
                    self.pos += 1;
                    count += 1;
                }
                let span = self.span_from(esc_start);
                if count < 2 {
                    self.diagnostics.push(
                        Diagnostic::error("invalid hex escape: expected 2 hex digits")
                            .with_code("E0005")
                            .with_label(span, "expected two hexadecimal digits after `\\x`"),
                    );
                    return None;
                }
                if !in_rune && val > 0x7F {
                    self.diagnostics.push(
                        Diagnostic::error(format!(
                            "hex escape `\\x{val:02X}` is out of ASCII range (0x00..=0x7F) in string literal"
                        ))
                        .with_code("E0005")
                        .with_label(span, "out-of-range hex escape in UTF-8 string literal")
                        .with_help(
                            "use `\\u00HH` or `\\u{HH}` for Unicode code points above U+007F, or `string([]byte{0xHH})` for raw bytes",
                        ),
                    );
                    return None;
                }
                char::from_u32(val)
            }
            'u' => {
                if self.pos < self.bytes.len() && self.bytes[self.pos] == b'{' {
                    self.pos += 1; // consume `{`
                    let mut digits = 0usize;
                    let mut val = 0u32;
                    while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_hexdigit() {
                        digits += 1;
                        if digits <= 6 {
                            val = (val << 4) | hex_digit(self.bytes[self.pos]);
                        }
                        self.pos += 1;
                    }
                    if self.pos < self.bytes.len() && self.bytes[self.pos] == b'}' {
                        self.pos += 1; // consume `}`
                        let span = self.span_from(esc_start);
                        if digits == 0 {
                            self.diagnostics.push(
                                Diagnostic::error("empty Unicode escape `\\u{}`")
                                    .with_code("E0005")
                                    .with_label(
                                        span,
                                        "expected 1 to 6 hex digits inside `\\u{...}`",
                                    ),
                            );
                            return None;
                        }
                        if digits > 6 {
                            self.diagnostics.push(
                                Diagnostic::error("Unicode escape must have at most 6 hex digits")
                                    .with_code("E0005")
                                    .with_label(span, "too many hex digits in `\\u{...}`"),
                            );
                            return None;
                        }
                        if val > 0x10_FFFF {
                            self.diagnostics.push(
                                Diagnostic::error("Unicode escape out of range (max U+10FFFF)")
                                    .with_code("E0005")
                                    .with_label(span, "code point exceeds U+10FFFF"),
                            );
                            return None;
                        }
                        match char::from_u32(val) {
                            Some(c) => Some(c),
                            None => {
                                self.diagnostics.push(
                                    Diagnostic::error(
                                        "invalid Unicode scalar value (surrogate code point)",
                                    )
                                    .with_code("E0005")
                                    .with_label(span, "surrogate code points (U+D800..=U+DFFF) are not valid Unicode scalars"),
                                );
                                None
                            }
                        }
                    } else {
                        let delim = if in_rune { b'\'' } else { b'"' };
                        let mut found_close = false;
                        while self.pos < self.bytes.len() {
                            let b = self.bytes[self.pos];
                            if b == b'}' {
                                self.pos += 1;
                                found_close = true;
                                break;
                            }
                            if b == delim || b == b'\n' || b == b'\r' {
                                break;
                            }
                            let c = self.src[self.pos..].chars().next().unwrap();
                            self.pos += c.len_utf8();
                        }
                        let span = self.span_from(esc_start);
                        if found_close {
                            self.diagnostics.push(
                                Diagnostic::error("invalid character in Unicode escape")
                                    .with_code("E0005")
                                    .with_label(
                                        span,
                                        "expected hexadecimal digits inside `\\u{...}`",
                                    ),
                            );
                        } else {
                            self.diagnostics.push(
                                Diagnostic::error("unterminated Unicode escape (expected `}`)")
                                    .with_code("E0005")
                                    .with_label(span, "missing closing `}` for Unicode escape"),
                            );
                        }
                        None
                    }
                } else {
                    let mut val = 0u32;
                    let mut count = 0usize;
                    while count < 4
                        && self.pos < self.bytes.len()
                        && self.bytes[self.pos].is_ascii_hexdigit()
                    {
                        val = (val << 4) | hex_digit(self.bytes[self.pos]);
                        self.pos += 1;
                        count += 1;
                    }
                    let span = self.span_from(esc_start);
                    if count < 4 {
                        self.diagnostics.push(
                            Diagnostic::error(
                                "invalid Unicode escape: expected 4 hex digits or `\\u{...}`",
                            )
                            .with_code("E0005")
                            .with_label(span, "expected 4 hex digits after `\\u`"),
                        );
                        return None;
                    }
                    match char::from_u32(val) {
                        Some(c) => Some(c),
                        None => {
                            self.diagnostics.push(
                                Diagnostic::error(
                                    "invalid Unicode scalar value (surrogate code point)",
                                )
                                .with_code("E0005")
                                .with_label(span, "surrogate code points (U+D800..=U+DFFF) are not valid Unicode scalars"),
                            );
                            None
                        }
                    }
                }
            }
            other => {
                let span = self.span_from(esc_start);
                let label = if in_rune {
                    "invalid escape in rune literal"
                } else {
                    "invalid escape in string literal"
                };
                self.diagnostics.push(
                    Diagnostic::error(format!("unknown escape sequence `\\{other}`"))
                        .with_code("E0005")
                        .with_label(span, label),
                );
                None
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
            if b == b'\n' || (b == b'\r' && self.peek_at(1) == Some(b'\n')) {
                break;
            }
            if b == b'\\' {
                let esc_start = self.pos;
                self.pos += 1;
                if self.pos >= self.bytes.len()
                    || self.bytes[self.pos] == b'\n'
                    || (self.bytes[self.pos] == b'\r' && self.peek_at(1) == Some(b'\n'))
                {
                    break;
                }
                if let Some(ch) = self.lex_escape(esc_start, false) {
                    out.push(ch);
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

    fn lex_rune(&mut self, start: usize) {
        // Consume opening `'`.
        self.pos += 1;
        let mut value: Option<char> = None;
        let mut count: usize = 0;
        let mut had_escape_error = false;
        let mut closed = false;
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'\'' {
                self.pos += 1;
                closed = true;
                break;
            }
            if b == b'\n' || b == b'\r' {
                break;
            }
            if b == b'\\' {
                let esc_start = self.pos;
                self.pos += 1;
                if self.pos >= self.bytes.len()
                    || self.bytes[self.pos] == b'\n'
                    || self.bytes[self.pos] == b'\r'
                {
                    break;
                }
                match self.lex_escape(esc_start, true) {
                    Some(ch) => {
                        if count == 0 {
                            value = Some(ch);
                        }
                        count += 1;
                    }
                    None => {
                        had_escape_error = true;
                        count += 1;
                    }
                }
            } else {
                let ch = self.src[self.pos..].chars().next().unwrap();
                if count == 0 {
                    value = Some(ch);
                }
                count += 1;
                self.pos += ch.len_utf8();
            }
        }
        let span = self.span_from(start);
        if !closed {
            self.diagnostics.push(
                Diagnostic::error("unterminated rune literal")
                    .with_code("E0006")
                    .with_label(span, "rune literal starts here and is never closed"),
            );
        } else if !had_escape_error {
            if count == 0 {
                self.diagnostics.push(
                    Diagnostic::error("empty rune literal")
                        .with_code("E0006")
                        .with_label(span, "rune literal must contain a single character"),
                );
            } else if count > 1 {
                self.diagnostics.push(
                    Diagnostic::error("rune literal may only contain one character")
                        .with_code("E0006")
                        .with_label(span, format!("found {count} characters in rune literal")),
                );
            }
        }
        self.emit(TokenKind::Rune(value.map_or(0, |c| c as u32)), span);
    }

    fn lex_raw_string(&mut self, start: usize) {
        // Consume opening `` ` ``.
        self.pos += 1;
        let mut out = String::new();
        let mut chunk_start = self.pos;
        let mut closed = false;
        while self.pos < self.bytes.len() {
            match self.bytes[self.pos] {
                b'`' => {
                    out.push_str(&self.src[chunk_start..self.pos]);
                    self.pos += 1;
                    closed = true;
                    break;
                }
                b'\r' => {
                    out.push_str(&self.src[chunk_start..self.pos]);
                    self.pos += 1;
                    chunk_start = self.pos;
                }
                _ => {
                    self.pos += 1;
                }
            }
        }
        if !closed {
            out.push_str(&self.src[chunk_start..self.pos]);
        }
        let span = self.span_from(start);
        if !closed {
            self.diagnostics.push(
                Diagnostic::error("unterminated raw string literal")
                    .with_code("E0004")
                    .with_label(span, "raw string starts here and is never closed"),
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
        self.tokens.push(Token {
            kind,
            span,
            is_asi: false,
        });
    }

    #[inline]
    fn emit_asi_semi(&mut self, span: Span) {
        self.insert_semi = false;
        self.tokens.push(Token {
            kind: TokenKind::Semi,
            span,
            is_asi: true,
        });
    }

    #[inline]
    fn emit_trivia(&mut self, kind: TriviaKind, span: Span) {
        self.trivia.push(Trivia { kind, span });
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

#[inline]
fn is_valid_digit_group(s: &str) -> bool {
    let bytes = s.as_bytes();
    if bytes.is_empty() || bytes[0] == b'_' || bytes[bytes.len() - 1] == b'_' {
        return false;
    }
    !bytes.windows(2).any(|w| w == b"__")
}

#[inline]
fn hex_digit(b: u8) -> u32 {
    match b {
        b'0'..=b'9' => u32::from(b - b'0'),
        b'a'..=b'f' => u32::from(b - b'a') + 10,
        b'A'..=b'F' => u32::from(b - b'A') + 10,
        _ => unreachable!(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_lex_equivalence(src: &str) -> LexedWithTrivia {
        let mut int_a = Interner::new();
        let mut diag_a = DiagnosticBag::new();
        let plain = lex(FileId(0), src, &mut int_a, &mut diag_a);

        let mut int_b = Interner::new();
        let mut diag_b = DiagnosticBag::new();
        let with_trivia = lex_with_trivia(FileId(0), src, &mut int_b, &mut diag_b);

        assert_eq!(
            plain, with_trivia.tokens,
            "token stream mismatch for: {src:?}"
        );
        assert_eq!(
            diag_a.len(),
            diag_b.len(),
            "diagnostic count mismatch for: {src:?}"
        );
        for (a, b) in diag_a.iter().zip(diag_b.iter()) {
            assert_eq!(a.code, b.code);
            assert_eq!(a.message, b.message);
            assert_eq!(a.labels.len(), b.labels.len());
            for (la, lb) in a.labels.iter().zip(b.labels.iter()) {
                assert_eq!(la.span, lb.span);
            }
        }
        with_trivia
    }

    fn assert_byte_partition(src: &str, lexed: &LexedWithTrivia) {
        let mut spans: Vec<(u32, u32)> = Vec::new();
        for ((&kind, &span), &is_asi) in lexed
            .tokens
            .kind()
            .iter()
            .zip(lexed.tokens.span().iter())
            .zip(lexed.tokens.is_asi().iter())
        {
            if kind == TokenKind::Eof {
                continue;
            }
            let tok = Token { kind, span, is_asi };
            assert_eq!(is_asi, tok.is_asi_semi(src));
            if is_asi {
                continue;
            }
            spans.push((span.start, span.end));
        }
        for &span in lexed.trivia.span() {
            spans.push((span.start, span.end));
        }
        spans.sort_unstable();
        let mut cursor = 0u32;
        for (start, end) in spans {
            assert_eq!(start, cursor, "gap or overlap at byte {cursor} in {src:?}");
            assert!(
                end > start,
                "empty non-ASI/non-EOF span at {start} in {src:?}"
            );
            cursor = end;
        }
        assert_eq!(
            cursor,
            src.len() as u32,
            "spans did not cover entire source {src:?}"
        );
    }

    fn trivia_pairs<'a>(src: &'a str, lexed: &LexedWithTrivia) -> Vec<(TriviaKind, &'a str)> {
        lexed
            .trivia
            .kind()
            .iter()
            .zip(lexed.trivia.span().iter())
            .map(|(&k, &s)| (k, &src[s.start as usize..s.end as usize]))
            .collect()
    }

    #[test]
    fn equivalence_and_partition_across_corpus() {
        let corpus = [
            "",
            "package main\n\nimport \"std/fmt\"\n\nfn main() {\n    x := 1 // inline\n    /* block */ y := 2\n}\n",
            "package main\r\n\r\nfn Add(a int, b int) int {\r\n    return a + b // sum\r\n}\r\n",
            "x := 1; y := 2\nz := 3",
            "x := 1 /* multi\nline */ y := 2",
            "x := 1 // comment at eof without newline",
            "// café 🦀\n/* 中文\nblock */\na := \"hi\"",
            "a := 1\r\r\nb := 2\rc := 3",
            "/**/\n//\n/* a /* b */ c",
        ];
        for src in corpus {
            let lexed = assert_lex_equivalence(src);
            assert_byte_partition(src, &lexed);
        }
    }

    #[test]
    fn crlf_line_comment_does_not_swallow_cr() {
        let src = "x := 1 // note\r\ny := 2";
        let lexed = assert_lex_equivalence(src);
        assert_byte_partition(src, &lexed);

        assert_eq!(
            trivia_pairs(src, &lexed),
            vec![
                (TriviaKind::Whitespace, " "),
                (TriviaKind::Whitespace, " "),
                (TriviaKind::Whitespace, " "),
                (TriviaKind::LineComment, "// note"),
                (TriviaKind::Newline, "\r\n"),
                (TriviaKind::Whitespace, " "),
                (TriviaKind::Whitespace, " "),
            ]
        );

        // Verify ASI semi after `1` covers `\r\n` and is flagged as ASI
        let semis: Vec<Token> = lexed
            .tokens
            .kind()
            .iter()
            .zip(lexed.tokens.span().iter())
            .zip(lexed.tokens.is_asi().iter())
            .filter_map(|((&kind, &span), &is_asi)| {
                (kind == TokenKind::Semi).then_some(Token { kind, span, is_asi })
            })
            .collect();
        assert_eq!(semis.len(), 2);
        assert!(semis[0].is_asi);
        assert!(semis[0].is_asi_semi(src));
        assert_eq!(
            &src[semis[0].span.start as usize..semis[0].span.end as usize],
            "\r\n"
        );
        assert!(semis[1].is_asi);
        assert!(semis[1].is_asi_semi(src));
        assert!(semis[1].span.is_empty()); // EOF ASI semi
    }

    #[test]
    fn explicit_vs_asi_semicolons() {
        let src = "a := 1; b := 2\nc := 3\r\nd := 4 /* a\nb */ e := 5";
        let lexed = assert_lex_equivalence(src);
        assert_byte_partition(src, &lexed);

        let semi_flags: Vec<(bool, &str)> = lexed
            .tokens
            .kind()
            .iter()
            .zip(lexed.tokens.span().iter())
            .zip(lexed.tokens.is_asi().iter())
            .filter(|&((&k, _), _)| k == TokenKind::Semi)
            .map(|((&kind, &span), &is_asi)| {
                let tok = Token { kind, span, is_asi };
                assert_eq!(tok.is_asi, tok.is_asi_semi(src));
                (tok.is_asi, &src[span.start as usize..span.end as usize])
            })
            .collect();

        assert_eq!(
            semi_flags,
            vec![
                (false, ";"),         // explicit semicolon
                (true, "\n"),         // LF ASI
                (true, "\r\n"),       // CRLF ASI
                (true, "/* a\nb */"), // multi-line block comment ASI
                (true, ""),           // EOF ASI
            ]
        );
    }

    #[test]
    fn comments_blank_lines_and_whitespace_edge_cases() {
        let src = "x := 1 // inline\n\n// leading\ny := 2";
        let lexed = assert_lex_equivalence(src);
        assert_byte_partition(src, &lexed);

        let filtered: Vec<(TriviaKind, &str)> = trivia_pairs(src, &lexed)
            .into_iter()
            .filter(|(k, _)| *k != TriviaKind::Whitespace)
            .collect();
        assert_eq!(
            filtered,
            vec![
                (TriviaKind::LineComment, "// inline"),
                (TriviaKind::Newline, "\n"),
                (TriviaKind::Newline, "\n"),
                (TriviaKind::LineComment, "// leading"),
                (TriviaKind::Newline, "\n"),
            ]
        );

        // `\r\r\n` splits into lone `\r` whitespace + `\r\n` newline
        let cr_src = "a\r\r\nb";
        let cr_lexed = assert_lex_equivalence(cr_src);
        assert_byte_partition(cr_src, &cr_lexed);
        assert_eq!(
            trivia_pairs(cr_src, &cr_lexed),
            vec![
                (TriviaKind::Whitespace, "\r"),
                (TriviaKind::Newline, "\r\n"),
            ]
        );
    }

    #[test]
    fn unterminated_block_comments_and_invalid_chars() {
        // Single-line unterminated block comment
        let s1 = "x := 1 /* oops";
        let l1 = assert_lex_equivalence(s1);
        assert_byte_partition(s1, &l1);
        assert_eq!(
            trivia_pairs(s1, &l1).last().copied(),
            Some((TriviaKind::BlockComment, "/* oops"))
        );

        // Multi-line unterminated block comment: emits E0002, triggers ASI once (no duplicate at EOF)
        let s2 = "x := 1 /* a\nb";
        let l2 = assert_lex_equivalence(s2);
        assert_byte_partition(s2, &l2);
        let semi_count = l2
            .tokens
            .kind()
            .iter()
            .filter(|&&k| k == TokenKind::Semi)
            .count();
        assert_eq!(semi_count, 1);

        // `/*/` is unterminated
        let s3 = "/*/";
        let mut int = Interner::new();
        let mut diags = DiagnosticBag::new();
        let l3 = lex_with_trivia(FileId(0), s3, &mut int, &mut diags);
        assert!(diags.has_errors());
        assert_eq!(
            trivia_pairs(s3, &l3),
            vec![(TriviaKind::BlockComment, "/*/")]
        );
        assert_lex_equivalence(s3);

        // Unexpected characters match lex() identically
        assert_lex_equivalence("x := @ 1");
    }

    fn lex_all(src: &str) -> (Interner, DiagnosticBag, LexedWithTrivia) {
        let mut interner = Interner::new();
        let mut diags = DiagnosticBag::new();
        let lexed = lex_with_trivia(FileId(0), src, &mut interner, &mut diags);
        // Verify lex() and lex_with_trivia() agree identically and partition bytes losslessly.
        assert_lex_equivalence(src);
        assert_byte_partition(src, &lexed);
        // Verify every diagnostic label span lies on UTF-8 char boundaries.
        for d in diags.iter() {
            for lbl in &d.labels {
                assert!(
                    src.is_char_boundary(lbl.span.start as usize),
                    "non-char-boundary start {} in {src:?}",
                    lbl.span.start
                );
                assert!(
                    src.is_char_boundary(lbl.span.end as usize),
                    "non-char-boundary end {} in {src:?}",
                    lbl.span.end
                );
            }
        }
        (interner, diags, lexed)
    }

    #[test]
    fn non_ascii_and_broken_escapes_never_panic() {
        let cases = [
            r#""\🦀""#,
            r#""\é""#,
            r#"'\🦀'"#,
            r#"'\é'"#,
            r#""\x🦀""#,
            r#""\u🦀""#,
            r#""\u{🦀}""#,
            r#""\u{1🦀}""#,
            "\"abc\\\n",
            "\"abc\\\r\n",
            "\"abc\\",
            "'a\n",
            "'a\r\n",
            "'\\",
            "'\\\n'",
            "'\\\r\n'",
        ];
        for src in cases {
            let (_int, diags, _lexed) = lex_all(src);
            assert!(diags.has_errors(), "expected error for {src:?}");
        }
    }

    #[test]
    fn rune_literals_escapes_and_asi() {
        let valid_runes: &[(&str, u32)] = &[
            ("'a'", 'a' as u32),
            ("'é'", 'é' as u32),
            ("'中'", '中' as u32),
            ("'🦀'", '🦀' as u32),
            (r"'\''", '\'' as u32),
            (r#"'\"'"#, '"' as u32),
            (r#"'"'"#, '"' as u32),
            (r"'\\'", '\\' as u32),
            (r"'\0'", '\0' as u32),
            (r"'\n'", '\n' as u32),
            (r"'\r'", '\r' as u32),
            (r"'\t'", '\t' as u32),
            (r"'\x41'", 0x41),
            (r"'\xFF'", 0xFF),
            (r"'\u0041'", 0x41),
            (r"'\u00e9'", 0xE9),
            (r"'\u{1F600}'", 0x1F600),
            (r"'\u{0}'", 0),
            (r"'\u{10FFFF}'", 0x10_FFFF),
        ];
        for &(src, expected) in valid_runes {
            let (_int, diags, lexed) = lex_all(src);
            assert!(
                !diags.has_errors(),
                "unexpected diagnostics for {src:?}: {:?}",
                diags.iter().map(|d| &d.message).collect::<Vec<_>>()
            );
            // TokenKind::Rune ends a statement -> ASI Semi before Eof.
            assert_eq!(
                lexed.tokens.kind(),
                &[TokenKind::Rune(expected), TokenKind::Semi, TokenKind::Eof],
                "src={src:?}"
            );
        }

        // ASI across newline after rune literal
        let (_int, diags, lexed) = lex_all("r := 'a'\nx := 'b'");
        assert!(!diags.has_errors());
        assert_eq!(
            lexed
                .tokens
                .kind()
                .iter()
                .filter(|&&k| k == TokenKind::Semi)
                .count(),
            2
        );

        // Valid string escapes: \x00..=7F, \uHHHH, \u{...}, \'
        let (int, diags, lexed) =
            lex_all(r#""\x00\x41\x7F\u0041\u03B1\u{1F600}\u{000041}\'\"\\\n\r\t\0""#);
        assert!(!diags.has_errors());
        let TokenKind::Str(sym) = lexed.tokens.kind()[0] else {
            panic!("expected string token");
        };
        assert_eq!(
            int.resolve(sym),
            "\x00A\x7FA\u{03B1}\u{1F600}A'\"\\\n\r\t\0"
        );

        // Invalid rune literals (E0006)
        let bad_runes = [
            "''",
            "'ab'",
            "'🦀🦀'",
            r"'\n\t'",
            "'",
            "'a",
            "'\n'",
            "'\r\n'",
        ];
        for src in bad_runes {
            let (_int, diags, _lexed) = lex_all(src);
            assert!(
                diags.iter().any(|d| d.code.as_deref() == Some("E0006")),
                "expected E0006 for {src:?}"
            );
        }

        // Invalid escape sequences (E0005)
        let bad_escapes = [
            r#""\x80""#,
            r#""\xFF""#,
            r#""\x4""#,
            r#""\x""#,
            r#""\u12""#,
            r#""\uD800""#,
            r#""\uDFFF""#,
            r#""\u{}""#,
            r#""\u{0000041}""#,
            r#""\u{110000}""#,
            r#""\u{D800}""#,
            r#""\u{1234""#,
            r#""\u{12G4}""#,
            r"'\x4G'",
            r"'\uD800'",
            r"'\u{110000}'",
        ];
        for src in bad_escapes {
            let (_int, diags, _lexed) = lex_all(src);
            assert!(
                diags.iter().any(|d| d.code.as_deref() == Some("E0005")),
                "expected E0005 for {src:?}"
            );
            // Ensure malformed escape inside a closed rune does not also emit spurious E0006
            assert!(
                !diags.iter().any(|d| d.code.as_deref() == Some("E0006")),
                "unexpected E0006 alongside E0005 for {src:?}"
            );
        }
    }

    #[test]
    fn raw_string_literals_and_trivia() {
        // Empty raw string
        let (int, diags, lexed) = lex_all("``");
        assert!(!diags.has_errors());
        assert_eq!(lexed.trivia.len(), 0);
        let TokenKind::Str(sym) = lexed.tokens.kind()[0] else {
            panic!("expected Str");
        };
        assert_eq!(int.resolve(sym), "");
        assert_eq!(lexed.tokens.kind()[1], TokenKind::Semi);

        // Multi-line CRLF raw string: \r stripped from value, raw bytes preserved in span, zero internal trivia, ASI only after closing `
        let src =
            "s := `line1\\n\"'\\x41\\u0041\\\\\r\n// not a comment\r\n/* block */ 🦀`\nx := 1";
        let (int, diags, lexed) = lex_all(src);
        assert!(!diags.has_errors());
        let TokenKind::Str(sym) = lexed.tokens.kind()[2] else {
            panic!("expected raw string token at index 2");
        };
        assert_eq!(
            int.resolve(sym),
            "line1\\n\"'\\x41\\u0041\\\\\n// not a comment\n/* block */ 🦀"
        );
        // Only trivia outside raw string: whitespace around :=, newline after `, whitespace around :=
        assert!(
            !trivia_pairs(src, &lexed)
                .iter()
                .any(|(k, _)| matches!(k, TriviaKind::LineComment | TriviaKind::BlockComment))
        );
        // Exactly 2 semicolons (after closing ` and at EOF)
        assert_eq!(
            lexed
                .tokens
                .kind()
                .iter()
                .filter(|&&k| k == TokenKind::Semi)
                .count(),
            2
        );

        // Unterminated raw string -> E0004 + lossless byte partition
        let (_int, diags, _lexed) = lex_all("s := `unterminated\nline2");
        assert!(diags.iter().any(|d| d.code.as_deref() == Some("E0004")));
    }

    #[test]
    fn numeric_literal_underscore_validation() {
        let malformed = [
            "0x_1", "0X_1", "0b_1", "0B_1", "0o_1", "0O_1", "0x", "0b", "0o", "0x_", "0b_", "0o_",
            "1_", "1__2", "0x1__2", "0x1_", "0b1__0", "0b1_", "0o7__5", "0o7_", "1._5", "1.__5",
            "1_.5", "1.5_", "1.5__0", "1.5_e2", "1_e5", "1e_5", "1e+_5", "1e-_5", "1e5_", "1e5__0",
            "1e", "1e+", "1e-", "1e_", "1.5e", "1.5e+", "1.5e-", "0_x1",
        ];
        for src in malformed {
            let (_int, diags, _lexed) = lex_all(src);
            assert!(
                diags.iter().any(|d| d.code.as_deref() == Some("E0003")),
                "expected E0003 for malformed numeric literal {src:?}"
            );
            assert_eq!(
                diags.len(),
                1,
                "expected single E0003 for {src:?}, got {:?}",
                diags.iter().map(|d| &d.message).collect::<Vec<_>>()
            );
        }

        // Valid numeric literals
        let valid_ints: &[(&str, u64)] = &[
            ("0", 0),
            ("0_0", 0),
            ("1_000_000", 1_000_000),
            ("0xFF_00", 0xFF00),
            ("0X0F", 0x0F),
            ("0b1010_0101", 0b1010_0101),
            ("0B10_01", 0b1001),
            ("0o7_5_5", 0o755),
            ("0O755", 0o755),
            ("0x1e5", 0x1e5),
        ];
        for &(src, expected) in valid_ints {
            let (_int, diags, lexed) = lex_all(src);
            assert!(!diags.has_errors(), "unexpected error for {src:?}");
            assert_eq!(lexed.tokens.kind()[0], TokenKind::Int(expected));
        }

        let valid_floats: &[(&str, f64)] = &[
            ("2.75_25", 2.7525),
            ("1_000.5_0", 1000.5),
            ("1_0e+2_0", 10e20),
            ("1e-1_0", 1e-10),
            ("1.5e1", 15.0),
        ];
        for &(src, expected) in valid_floats {
            let (_int, diags, lexed) = lex_all(src);
            assert!(!diags.has_errors(), "unexpected error for {src:?}");
            assert_eq!(lexed.tokens.kind()[0], TokenKind::Float(expected.to_bits()));
        }

        // Non-float dot/plus tokenizations preserved
        let (_int, diags, lexed) = lex_all("0x1e+5");
        assert!(!diags.has_errors());
        assert_eq!(
            lexed.tokens.kind(),
            &[
                TokenKind::Int(0x1e),
                TokenKind::Plus,
                TokenKind::Int(5),
                TokenKind::Semi,
                TokenKind::Eof,
            ]
        );

        let (int, diags, lexed) = lex_all("1.Foo()");
        assert!(!diags.has_errors());
        assert_eq!(lexed.tokens.kind()[0], TokenKind::Int(1));
        assert_eq!(lexed.tokens.kind()[1], TokenKind::Dot);
        assert!(matches!(lexed.tokens.kind()[2], TokenKind::Ident(s) if int.resolve(s) == "Foo"));

        let (int, diags, lexed) = lex_all("1._foo()");
        assert!(!diags.has_errors());
        assert_eq!(lexed.tokens.kind()[0], TokenKind::Int(1));
        assert_eq!(lexed.tokens.kind()[1], TokenKind::Dot);
        assert!(matches!(lexed.tokens.kind()[2], TokenKind::Ident(s) if int.resolve(s) == "_foo"));

        let (_int, diags, lexed) = lex_all("0..10");
        assert!(!diags.has_errors());
        assert_eq!(
            lexed.tokens.kind(),
            &[
                TokenKind::Int(0),
                TokenKind::DotDot,
                TokenKind::Int(10),
                TokenKind::Semi,
                TokenKind::Eof,
            ]
        );
    }

    #[test]
    fn dot_dot_dot_and_asi() {
        let (_int, diags, lexed) = lex_all("...");
        assert!(!diags.has_errors());
        assert_eq!(lexed.tokens.kind(), &[TokenKind::DotDotDot, TokenKind::Eof]);
        assert_eq!(lexed.tokens.span()[0], Span::new(FileId(0), 0, 3));
        assert!(!TokenKind::DotDotDot.ends_statement());

        let (int, diags, lexed) = lex_all("xs...");
        assert!(!diags.has_errors());
        assert_eq!(lexed.tokens.kind().len(), 3);
        assert!(matches!(lexed.tokens.kind()[0], TokenKind::Ident(s) if int.resolve(s) == "xs"));
        assert_eq!(lexed.tokens.kind()[1], TokenKind::DotDotDot);
        assert_eq!(lexed.tokens.span()[1], Span::new(FileId(0), 2, 5));
        assert_eq!(lexed.tokens.kind()[2], TokenKind::Eof);

        // Multi-line spread call and variadic param must NOT insert ASI `;` after `...`.
        let (_int, diags, lexed) = lex_all("Foo(\n    a,\n    xs...\n)");
        assert!(!diags.has_errors());
        assert_eq!(
            lexed
                .tokens
                .kind()
                .iter()
                .filter(|k| **k == TokenKind::Semi)
                .count(),
            1 // only after `)` at EOF
        );
        assert!(lexed.tokens.kind().contains(&TokenKind::DotDotDot));

        let (_int, diags, lexed) = lex_all("fn F(a ...\n    int)");
        assert!(!diags.has_errors());
        assert!(!lexed.tokens.kind()[..lexed.tokens.kind().len() - 2].contains(&TokenKind::Semi));

        // Edge cases around dots and EOF boundaries.
        let (_int, diags, lexed) = lex_all("....");
        assert!(!diags.has_errors());
        assert_eq!(
            lexed.tokens.kind(),
            &[TokenKind::DotDotDot, TokenKind::Dot, TokenKind::Eof]
        );
        assert_eq!(lexed.tokens.span()[0], Span::new(FileId(0), 0, 3));
        assert_eq!(lexed.tokens.span()[1], Span::new(FileId(0), 3, 4));

        let (_int, diags, lexed) = lex_all("..");
        assert!(!diags.has_errors());
        assert_eq!(lexed.tokens.kind(), &[TokenKind::DotDot, TokenKind::Eof]);
        assert_eq!(lexed.tokens.span()[0], Span::new(FileId(0), 0, 2));
        assert!(!TokenKind::DotDot.ends_statement());

        let (_int, diags, lexed) = lex_all(".");
        assert!(!diags.has_errors());
        assert_eq!(lexed.tokens.kind(), &[TokenKind::Dot, TokenKind::Eof]);

        let (_int, diags, lexed) = lex_all("0...10");
        assert!(!diags.has_errors());
        assert_eq!(
            lexed.tokens.kind(),
            &[
                TokenKind::Int(0),
                TokenKind::DotDotDot,
                TokenKind::Int(10),
                TokenKind::Semi,
                TokenKind::Eof,
            ]
        );

        let (_int, diags, lexed) = lex_all(".5");
        assert!(!diags.has_errors());
        assert_eq!(
            lexed.tokens.kind(),
            &[
                TokenKind::Dot,
                TokenKind::Int(5),
                TokenKind::Semi,
                TokenKind::Eof
            ]
        );
    }

    #[test]
    fn dot_dot_and_range_tokens() {
        assert!(!TokenKind::DotDot.ends_statement());
        assert!(!TokenKind::DotDotEq.ends_statement());
        assert_eq!(TokenKind::DotDot.description(), "`..`");
        assert_eq!(TokenKind::DotDotEq.description(), "`..=`");

        let (_int, diags, lexed) = lex_all("..=");
        assert!(!diags.has_errors());
        assert_eq!(lexed.tokens.kind(), &[TokenKind::DotDotEq, TokenKind::Eof]);
        assert_eq!(lexed.tokens.span()[0], Span::new(FileId(0), 0, 3));
        assert!(!lexed.tokens.is_asi()[0]);

        let (_int, diags, lexed) = lex_all("..==");
        assert!(!diags.has_errors());
        assert_eq!(
            lexed.tokens.kind(),
            &[TokenKind::DotDotEq, TokenKind::Eq, TokenKind::Eof]
        );

        let (_int, diags, lexed) = lex_all("...=");
        assert!(!diags.has_errors());
        assert_eq!(
            lexed.tokens.kind(),
            &[TokenKind::DotDotDot, TokenKind::Eq, TokenKind::Eof]
        );

        let (_int, diags, lexed) = lex_all(".=");
        assert!(!diags.has_errors());
        assert_eq!(
            lexed.tokens.kind(),
            &[TokenKind::Dot, TokenKind::Eq, TokenKind::Eof]
        );

        // Numeric and rune range literals must never greedily lex as floats.
        let (_int, diags, lexed) = lex_all("0..=10");
        assert!(!diags.has_errors());
        assert_eq!(
            lexed.tokens.kind(),
            &[
                TokenKind::Int(0),
                TokenKind::DotDotEq,
                TokenKind::Int(10),
                TokenKind::Semi,
                TokenKind::Eof,
            ]
        );

        let (_int, diags, lexed) = lex_all("-10..=10");
        assert!(!diags.has_errors());
        assert_eq!(
            lexed.tokens.kind(),
            &[
                TokenKind::Minus,
                TokenKind::Int(10),
                TokenKind::DotDotEq,
                TokenKind::Int(10),
                TokenKind::Semi,
                TokenKind::Eof,
            ]
        );

        let (_int, diags, lexed) = lex_all("-5..-1");
        assert!(!diags.has_errors());
        assert_eq!(
            lexed.tokens.kind(),
            &[
                TokenKind::Minus,
                TokenKind::Int(5),
                TokenKind::DotDot,
                TokenKind::Minus,
                TokenKind::Int(1),
                TokenKind::Semi,
                TokenKind::Eof,
            ]
        );

        let (_int, diags, lexed) = lex_all("0x00..=0xFF");
        assert!(!diags.has_errors());
        assert_eq!(
            lexed.tokens.kind(),
            &[
                TokenKind::Int(0),
                TokenKind::DotDotEq,
                TokenKind::Int(255),
                TokenKind::Semi,
                TokenKind::Eof,
            ]
        );

        let (_int, diags, lexed) = lex_all("0b0..=0b11");
        assert!(!diags.has_errors());
        assert_eq!(
            lexed.tokens.kind(),
            &[
                TokenKind::Int(0),
                TokenKind::DotDotEq,
                TokenKind::Int(3),
                TokenKind::Semi,
                TokenKind::Eof,
            ]
        );

        let (_int, diags, lexed) = lex_all("0o0..=0o77");
        assert!(!diags.has_errors());
        assert_eq!(
            lexed.tokens.kind(),
            &[
                TokenKind::Int(0),
                TokenKind::DotDotEq,
                TokenKind::Int(63),
                TokenKind::Semi,
                TokenKind::Eof,
            ]
        );

        let (_int, diags, lexed) = lex_all("1_000..=2_000");
        assert!(!diags.has_errors());
        assert_eq!(
            lexed.tokens.kind(),
            &[
                TokenKind::Int(1000),
                TokenKind::DotDotEq,
                TokenKind::Int(2000),
                TokenKind::Semi,
                TokenKind::Eof,
            ]
        );

        let (_int, diags, lexed) = lex_all("'a'..='z'");
        assert!(!diags.has_errors());
        assert_eq!(
            lexed.tokens.kind(),
            &[
                TokenKind::Rune('a' as u32),
                TokenKind::DotDotEq,
                TokenKind::Rune('z' as u32),
                TokenKind::Semi,
                TokenKind::Eof,
            ]
        );

        // Floats still lex as Float.
        let (_int, diags, lexed) = lex_all("0.5");
        assert!(!diags.has_errors());
        assert_eq!(
            lexed.tokens.kind(),
            &[
                TokenKind::Float(0.5_f64.to_bits()),
                TokenKind::Semi,
                TokenKind::Eof
            ]
        );

        // Multi-line ASI non-insertion after `..` and `..=`.
        let (_int, diags, lexed) = lex_all("0..\n10");
        assert!(!diags.has_errors());
        assert_eq!(
            lexed.tokens.kind(),
            &[
                TokenKind::Int(0),
                TokenKind::DotDot,
                TokenKind::Int(10),
                TokenKind::Semi,
                TokenKind::Eof,
            ]
        );

        let (_int, diags, lexed) = lex_all("0..=\n10");
        assert!(!diags.has_errors());
        assert_eq!(
            lexed.tokens.kind(),
            &[
                TokenKind::Int(0),
                TokenKind::DotDotEq,
                TokenKind::Int(10),
                TokenKind::Semi,
                TokenKind::Eof,
            ]
        );

        let (_int, diags, lexed) = lex_all("Point{\n    X: a,\n    ..\n}");
        assert!(!diags.has_errors());
        // Only the final `}` at EOF triggers an ASI semicolon.
        assert_eq!(
            lexed
                .tokens
                .kind()
                .iter()
                .filter(|k| **k == TokenKind::Semi)
                .count(),
            1
        );
        assert!(lexed.tokens.kind().contains(&TokenKind::DotDot));
    }

    #[test]
    fn extern_keyword_and_asi() {
        assert_eq!(TokenKind::Extern.description(), "`extern`");
        assert!(!TokenKind::Extern.ends_statement());

        // `extern\n"C" fn foo()` inserts NO ASI semicolon after `extern`.
        let (int, diags, lexed) = lex_all("extern\n\"C\" fn foo()");
        assert!(!diags.has_errors());
        assert_eq!(
            lexed.tokens.kind(),
            &[
                TokenKind::Extern,
                TokenKind::Str(int.lookup("C").unwrap()),
                TokenKind::Fn,
                TokenKind::Ident(int.lookup("foo").unwrap()),
                TokenKind::LParen,
                TokenKind::RParen,
                TokenKind::Semi,
                TokenKind::Eof,
            ]
        );
        assert!(!lexed.tokens.is_asi()[0]);
        assert!(lexed.tokens.is_asi()[6]);

        // `extern "C"\nfn foo()` DOES insert ASI semicolon after `"C"`.
        let (int, diags, lexed) = lex_all("extern \"C\"\nfn foo()");
        assert!(!diags.has_errors());
        assert_eq!(
            lexed.tokens.kind(),
            &[
                TokenKind::Extern,
                TokenKind::Str(int.lookup("C").unwrap()),
                TokenKind::Semi,
                TokenKind::Fn,
                TokenKind::Ident(int.lookup("foo").unwrap()),
                TokenKind::LParen,
                TokenKind::RParen,
                TokenKind::Semi,
                TokenKind::Eof,
            ]
        );
        assert!(lexed.tokens.is_asi()[2]);

        // `extern "C" {\n fn a() i32\n}\n` inserts ASI semis after `i32` and `}` (not `{`).
        let (int, diags, lexed) = lex_all("extern \"C\" {\n    fn a() i32\n}\n");
        assert!(!diags.has_errors());
        assert_eq!(
            lexed.tokens.kind(),
            &[
                TokenKind::Extern,
                TokenKind::Str(int.lookup("C").unwrap()),
                TokenKind::LBrace,
                TokenKind::Fn,
                TokenKind::Ident(int.lookup("a").unwrap()),
                TokenKind::LParen,
                TokenKind::RParen,
                TokenKind::Ident(int.lookup("i32").unwrap()),
                TokenKind::Semi,
                TokenKind::RBrace,
                TokenKind::Semi,
                TokenKind::Eof,
            ]
        );
        assert!(lexed.tokens.is_asi()[8]);
        assert!(lexed.tokens.is_asi()[10]);

        // Identifiers prefixed with `extern` remain identifiers.
        let (int, diags, lexed) = lex_all("external extern_fn _extern");
        assert!(!diags.has_errors());
        assert_eq!(
            lexed.tokens.kind(),
            &[
                TokenKind::Ident(int.lookup("external").unwrap()),
                TokenKind::Ident(int.lookup("extern_fn").unwrap()),
                TokenKind::Ident(int.lookup("_extern").unwrap()),
                TokenKind::Semi,
                TokenKind::Eof,
            ]
        );
    }

    #[test]
    fn dollar_token_asi_and_unquote_forms() {
        assert_eq!(TokenKind::Dollar.description(), "`$`");
        assert!(!TokenKind::Dollar.ends_statement());

        let (_int, diags, lexed) = lex_all("$");
        assert!(!diags.has_errors());
        assert_eq!(lexed.tokens.kind(), &[TokenKind::Dollar, TokenKind::Eof]);
        assert!(!lexed.tokens.is_asi()[0]);

        let (int, diags, lexed) = lex_all("$x\n$(a + b)\n$$");
        assert!(!diags.has_errors());
        assert_eq!(
            lexed.tokens.kind(),
            &[
                TokenKind::Dollar,
                TokenKind::Ident(int.lookup("x").unwrap()),
                TokenKind::Semi,
                TokenKind::Dollar,
                TokenKind::LParen,
                TokenKind::Ident(int.lookup("a").unwrap()),
                TokenKind::Plus,
                TokenKind::Ident(int.lookup("b").unwrap()),
                TokenKind::RParen,
                TokenKind::Semi,
                TokenKind::Dollar,
                TokenKind::Dollar,
                TokenKind::Eof,
            ]
        );
        assert_eq!(lexed.tokens.span()[0].end, lexed.tokens.span()[1].start);
        assert_eq!(lexed.tokens.span()[3].end, lexed.tokens.span()[4].start);
        assert_eq!(lexed.tokens.span()[10].end, lexed.tokens.span()[11].start);

        let (int, diags, lexed) = lex_all("quote quote_expr quote_stmt quote_decls \"$x\" `$y`");
        assert!(!diags.has_errors());
        assert_eq!(
            lexed.tokens.kind(),
            &[
                TokenKind::Ident(int.lookup("quote").unwrap()),
                TokenKind::Ident(int.lookup("quote_expr").unwrap()),
                TokenKind::Ident(int.lookup("quote_stmt").unwrap()),
                TokenKind::Ident(int.lookup("quote_decls").unwrap()),
                TokenKind::Str(int.lookup("$x").unwrap()),
                TokenKind::Str(int.lookup("$y").unwrap()),
                TokenKind::Semi,
                TokenKind::Eof,
            ]
        );
    }
}
