//! Canonical, comment-preserving source formatter for the Mink programming language.
//!
//! Uses `mink-parser` to validate syntax before formatting (refusing to mangle files
//! with syntax errors) and `mink_lexer::lex_with_trivia` to preserve 100% of comments,
//! raw strings, literals, and intentional paragraph breaks while enforcing canonical
//! 4-space indentation, operator/punctuation spacing, and grouped/sorted `import` blocks.

use std::fs;
use std::path::{Path, PathBuf};

use mink_ast::{Ast, PackageUnit};
use mink_diagnostics::DiagnosticBag;
use mink_lexer::{Token, TokenKind, TriviaKind, lex_with_trivia};
use mink_span::{Interner, PkgId, SourceMap, Span};

/// Formatting configuration for [`format_source_with_options`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FormatOptions {
    /// Number of spaces per indentation level (default: `4`).
    pub indent_width: usize,
    /// Sort and group consecutive top-level `import` declarations (`std/*` first).
    pub sort_imports: bool,
}

impl Default for FormatOptions {
    fn default() -> Self {
        Self {
            indent_width: 4,
            sort_imports: true,
        }
    }
}

/// Errors produced while formatting Mink source code.
#[derive(Debug)]
pub enum FormatError {
    /// Input had lexical or syntax errors and was not modified.
    Syntax {
        sources: SourceMap,
        diagnostics: DiagnosticBag,
    },
    /// I/O error reading or writing a file on disk.
    Io {
        path: PathBuf,
        source: std::io::Error,
    },
}

/// Result of formatting a single file on disk via [`format_file`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FormatFileOutcome {
    /// File was already in canonical format.
    Unchanged,
    /// File needed formatting (and was rewritten unless `check_only` was `true`).
    Changed,
}

/// Formats `source` using [`FormatOptions::default`].
pub fn format_source(source: &str) -> Result<String, FormatError> {
    format_source_with_options(source, &FormatOptions::default())
}

/// Returns `true` if `source` is already canonically formatted.
pub fn check_formatted(source: &str) -> Result<bool, FormatError> {
    let formatted = format_source(source)?;
    Ok(formatted == source)
}

/// Formats `source` with explicit [`FormatOptions`].
pub fn format_source_with_options(
    source: &str,
    opts: &FormatOptions,
) -> Result<String, FormatError> {
    let mut sources = SourceMap::new();
    let file_id = sources.add_file("<format>", source);
    let mut interner = Interner::new();
    let mut diagnostics = DiagnosticBag::new();

    // Validate syntax before formatting so broken files are never mangled.
    let mut ast = Ast::new();
    ast.packages.push(PackageUnit {
        id: PkgId::ROOT,
        name: None,
        name_span: Span::DUMMY,
        import_path: String::new(),
        imports: Vec::new(),
        decls: Vec::new(),
    });
    mink_parser::parse_file_into_package(
        file_id,
        source,
        PkgId::ROOT,
        &mut ast,
        &mut interner,
        &mut diagnostics,
    );
    if diagnostics.has_errors() {
        return Err(FormatError::Syntax {
            sources,
            diagnostics,
        });
    }

    let mut lex_interner = Interner::new();
    let mut lex_diags = DiagnosticBag::new();
    let lexed = lex_with_trivia(file_id, source, &mut lex_interner, &mut lex_diags);

    let items = merge_tokens_and_trivia(source, &lexed);
    let formatted = emit_formatted(&items, opts);
    if opts.sort_imports {
        Ok(sort_top_level_imports(&formatted))
    } else {
        Ok(formatted)
    }
}

/// Formats a `.mink` file on disk (or checks if already formatted when `check_only` is `true`).
pub fn format_file(
    path: &Path,
    check_only: bool,
    opts: &FormatOptions,
) -> Result<FormatFileOutcome, FormatError> {
    let src = fs::read_to_string(path).map_err(|source| FormatError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let formatted = format_source_with_options(&src, opts)?;
    if formatted == src {
        return Ok(FormatFileOutcome::Unchanged);
    }
    if !check_only {
        fs::write(path, formatted).map_err(|source| FormatError::Io {
            path: path.to_path_buf(),
            source,
        })?;
    }
    Ok(FormatFileOutcome::Changed)
}

/// Recursively collects `.mink` files from the provided file/directory paths in sorted order.
pub fn collect_format_targets(paths: &[PathBuf]) -> std::io::Result<Vec<PathBuf>> {
    let mut out = Vec::new();
    for path in paths {
        if path.is_file() {
            out.push(path.clone());
        } else if path.is_dir() {
            walk_mink_files(path, &mut out)?;
        } else {
            // Preserve non-existent paths so caller gets a clean I/O error.
            out.push(path.clone());
        }
    }
    out.sort();
    out.dedup();
    Ok(out)
}

fn walk_mink_files(dir: &Path, out: &mut Vec<PathBuf>) -> std::io::Result<()> {
    let mut entries: Vec<PathBuf> = fs::read_dir(dir)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .collect();
    entries.sort();
    for p in entries {
        if p.is_dir() {
            let skip = p
                .file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with('.') || n == "target" || n == "node_modules");
            if !skip {
                walk_mink_files(&p, out)?;
            }
        } else if p.is_file() && p.extension().is_some_and(|e| e == "mink") {
            out.push(p);
        }
    }
    Ok(())
}

// ============================================================================
// Merged Token + Trivia Representation
// ============================================================================

#[derive(Debug, Clone)]
enum StreamItem<'a> {
    Tok { kind: TokenKind, text: &'a str },
    LineComment(&'a str),
    BlockComment(&'a str),
    Newline,
}

fn merge_tokens_and_trivia<'a>(
    source: &'a str,
    lexed: &mink_lexer::LexedWithTrivia,
) -> Vec<StreamItem<'a>> {
    let mut items = Vec::with_capacity(lexed.tokens.len() + lexed.trivia.len());
    let mut ti = 0usize;
    let mut vi = 0usize;

    let tok_kinds = lexed.tokens.kind();
    let tok_spans = lexed.tokens.span();
    let tok_asi = lexed.tokens.is_asi();

    let triv_kinds = lexed.trivia.kind();
    let triv_spans = lexed.trivia.span();

    loop {
        while ti < tok_kinds.len() {
            let k = tok_kinds[ti];
            let sp = tok_spans[ti];
            let tok = Token {
                kind: k,
                span: sp,
                is_asi: tok_asi[ti],
            };
            if k == TokenKind::Eof || tok.is_asi_semi(source) {
                ti += 1;
            } else {
                break;
            }
        }
        while vi < triv_kinds.len() && triv_kinds[vi] == TriviaKind::Whitespace {
            vi += 1;
        }

        let next_tok_pos = if ti < tok_kinds.len() {
            Some(tok_spans[ti].start)
        } else {
            None
        };
        let next_triv_pos = if vi < triv_kinds.len() {
            Some(triv_spans[vi].start)
        } else {
            None
        };

        match (next_tok_pos, next_triv_pos) {
            (None, None) => break,
            (Some(tp), Some(vp)) if tp <= vp => {
                let sp = tok_spans[ti];
                items.push(StreamItem::Tok {
                    kind: tok_kinds[ti],
                    text: &source[sp.start as usize..sp.end as usize],
                });
                ti += 1;
            }
            (Some(_), None) => {
                let sp = tok_spans[ti];
                items.push(StreamItem::Tok {
                    kind: tok_kinds[ti],
                    text: &source[sp.start as usize..sp.end as usize],
                });
                ti += 1;
            }
            (_, Some(_)) => {
                let sp = triv_spans[vi];
                match triv_kinds[vi] {
                    TriviaKind::Newline => items.push(StreamItem::Newline),
                    TriviaKind::LineComment => {
                        items.push(StreamItem::LineComment(
                            source[sp.start as usize..sp.end as usize].trim_end(),
                        ));
                    }
                    TriviaKind::BlockComment => {
                        items.push(StreamItem::BlockComment(
                            &source[sp.start as usize..sp.end as usize],
                        ));
                    }
                    TriviaKind::Whitespace => {}
                }
                vi += 1;
            }
        }
    }
    items
}

// ============================================================================
// Context-Aware Token & Trivia Emitter
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DelimKind {
    BlockBrace,
    StructDefBrace,
    LiteralBrace,
    FnParamParen,
    ExprParen,
    Bracket,
}

fn is_quote_ident(kind: TokenKind, text: &str) -> bool {
    matches!(kind, TokenKind::Ident(_))
        && matches!(text, "quote" | "quote_expr" | "quote_stmt" | "quote_decls")
}

fn prev_can_end_expr(kind: TokenKind) -> bool {
    matches!(
        kind,
        TokenKind::Ident(_)
            | TokenKind::Int(_)
            | TokenKind::Float(_)
            | TokenKind::Rune(_)
            | TokenKind::Str(_)
            | TokenKind::True
            | TokenKind::False
            | TokenKind::SelfLower
            | TokenKind::SelfUpper
            | TokenKind::RParen
            | TokenKind::RBracket
            | TokenKind::RBrace
            | TokenKind::Question
    )
}

fn is_always_binary_op(kind: TokenKind) -> bool {
    matches!(
        kind,
        TokenKind::ColonEq
            | TokenKind::Eq
            | TokenKind::EqEq
            | TokenKind::BangEq
            | TokenKind::Lt
            | TokenKind::LtEq
            | TokenKind::Gt
            | TokenKind::GtEq
            | TokenKind::Slash
            | TokenKind::Percent
            | TokenKind::PlusEq
            | TokenKind::MinusEq
            | TokenKind::StarEq
            | TokenKind::SlashEq
            | TokenKind::PercentEq
            | TokenKind::AmpAmp
            | TokenKind::PipePipe
            | TokenKind::Pipe
            | TokenKind::Caret
            | TokenKind::Shl
            | TokenKind::Shr
            | TokenKind::AmpEq
            | TokenKind::PipeEq
            | TokenKind::CaretEq
            | TokenKind::ShlEq
            | TokenKind::ShrEq
            | TokenKind::FatArrow
    )
}

fn is_keyword_followed_by_space(kind: TokenKind) -> bool {
    matches!(
        kind,
        TokenKind::Package
            | TokenKind::Import
            | TokenKind::Type
            | TokenKind::Struct
            | TokenKind::Enum
            | TokenKind::Interface
            | TokenKind::Impl
            | TokenKind::For
            | TokenKind::Fn
            | TokenKind::Extern
            | TokenKind::Macro
            | TokenKind::If
            | TokenKind::Else
            | TokenKind::Match
            | TokenKind::Return
            | TokenKind::Break
            | TokenKind::Continue
            | TokenKind::Go
            | TokenKind::Defer
            | TokenKind::Select
            | TokenKind::Chan
            | TokenKind::Range
            | TokenKind::Var
            | TokenKind::Const
    )
}

fn emit_formatted(items: &[StreamItem<'_>], opts: &FormatOptions) -> String {
    let mut out = String::new();
    let mut delims: Vec<DelimKind> = Vec::new();
    let mut line_start = true;
    let mut consecutive_blank_lines = 0usize;

    // Context flags for spacing disambiguation.
    let mut prev_tok: Option<(TokenKind, &str)> = None;
    let mut prev_was_unary_op = false;
    let mut prev_was_comment = false;
    let mut in_stmt_header = false; // true after if/for/match/impl/fn/macro/type/select until its `{`
    let mut pending_struct_def = false; // true after `struct` keyword until `{`
    let mut pending_fn_params = false; // true after `fn`/`macro` (and optional name/generics) until `(`
    let mut in_type_after_var = false; // true in `var name <type> = ...`

    let mut i = 0usize;
    while i < items.len() {
        match &items[i] {
            StreamItem::Newline => {
                if line_start {
                    if !out.is_empty() && consecutive_blank_lines == 0 {
                        out.push('\n');
                        consecutive_blank_lines = 1;
                    }
                } else {
                    trim_trailing_spaces(&mut out);
                    out.push('\n');
                    line_start = true;
                    consecutive_blank_lines = 0;
                }
                prev_was_comment = false;
                if matches!(prev_tok.map(|(k, _)| k), Some(TokenKind::Semi)) {
                    in_type_after_var = false;
                }
                i += 1;
            }
            StreamItem::LineComment(text) => {
                if line_start {
                    push_indent(&mut out, delims.len(), opts.indent_width);
                    line_start = false;
                    consecutive_blank_lines = 0;
                } else {
                    out.push(' ');
                }
                out.push_str(text);
                prev_was_comment = true;
                i += 1;
            }
            StreamItem::BlockComment(text) => {
                if line_start {
                    push_indent(&mut out, delims.len(), opts.indent_width);
                    line_start = false;
                    consecutive_blank_lines = 0;
                } else {
                    out.push(' ');
                }
                out.push_str(text);
                prev_was_comment = true;
                i += 1;
            }
            StreamItem::Tok { kind, text } => {
                let kind = *kind;
                let text = *text;

                // Pop matching closing delimiter BEFORE computing indentation for a new line.
                let closed_delim = match kind {
                    TokenKind::RBrace => {
                        let d = delims.pop();
                        if matches!(d, Some(DelimKind::BlockBrace | DelimKind::StructDefBrace)) {
                            in_stmt_header = false;
                            in_type_after_var = false;
                        }
                        d
                    }
                    TokenKind::RParen => delims.pop(),
                    TokenKind::RBracket => delims.pop(),
                    _ => None,
                };

                let next_tok = find_next_tok(items, i + 1);
                let prev_kind = prev_tok.map(|(k, _)| k);
                let prev_text = prev_tok.map(|(_, t)| t).unwrap_or("");

                // Determine if current token is a unary operator.
                let in_fn_param_paren = matches!(delims.last(), Some(DelimKind::FnParamParen));
                let in_struct_def = matches!(delims.last(), Some(DelimKind::StructDefBrace));
                let is_unary_here = match kind {
                    TokenKind::Bang | TokenKind::Dollar | TokenKind::Hash => true,
                    TokenKind::Plus | TokenKind::Minus => {
                        line_start || !prev_kind.is_some_and(prev_can_end_expr)
                    }
                    TokenKind::Star => {
                        if in_fn_param_paren || in_struct_def || in_type_after_var {
                            true
                        } else if matches!(prev_kind, Some(TokenKind::RParen)) && in_stmt_header {
                            // Return type pointer: `fn Foo() *Bar`
                            true
                        } else {
                            line_start || !prev_kind.is_some_and(prev_can_end_expr)
                        }
                    }
                    TokenKind::Amp => line_start || !prev_kind.is_some_and(prev_can_end_expr),
                    TokenKind::LArrow => line_start || !prev_kind.is_some_and(prev_can_end_expr),
                    TokenKind::DotDotDot => {
                        // Prefix variadic `...int` vs postfix spread `xs...`
                        !prev_kind.is_some_and(prev_can_end_expr)
                    }
                    _ => false,
                };

                // Determine if `{` is a block/declaration brace or struct literal brace.
                let is_lbrace_block = if kind == TokenKind::LBrace {
                    in_stmt_header
                        || pending_struct_def
                        || prev_kind.is_none()
                        || matches!(
                            prev_kind,
                            Some(
                                TokenKind::RParen
                                    | TokenKind::RBrace
                                    | TokenKind::FatArrow
                                    | TokenKind::Struct
                                    | TokenKind::Enum
                                    | TokenKind::Interface
                                    | TokenKind::Else
                                    | TokenKind::For
                                    | TokenKind::Select
                                    | TokenKind::Defer
                            )
                        )
                        || is_quote_ident(prev_kind.unwrap_or(TokenKind::Eof), prev_text)
                } else {
                    false
                };

                if line_start {
                    push_indent(&mut out, delims.len(), opts.indent_width);
                    line_start = false;
                    consecutive_blank_lines = 0;
                } else if prev_was_comment {
                    out.push(' ');
                } else if let Some(pk) = prev_kind {
                    let space = needs_space_between(
                        pk,
                        prev_text,
                        prev_was_unary_op,
                        kind,
                        text,
                        is_unary_here,
                        is_lbrace_block,
                        &delims,
                        closed_delim,
                        in_stmt_header,
                    );
                    if space {
                        out.push(' ');
                    }
                }

                out.push_str(text);

                // Update delimiter stack and context flags after emitting token.
                match kind {
                    TokenKind::If
                    | TokenKind::Else
                    | TokenKind::For
                    | TokenKind::Match
                    | TokenKind::Impl
                    | TokenKind::Select
                    | TokenKind::Type => {
                        in_stmt_header = true;
                        in_type_after_var = false;
                    }
                    TokenKind::Fn | TokenKind::Macro => {
                        in_stmt_header = true;
                        pending_fn_params = true;
                        in_type_after_var = false;
                    }
                    TokenKind::Struct => {
                        pending_struct_def = true;
                        in_stmt_header = true;
                    }
                    TokenKind::Var => {
                        in_type_after_var = true;
                    }
                    TokenKind::Eq | TokenKind::ColonEq | TokenKind::Semi => {
                        in_type_after_var = false;
                    }
                    TokenKind::LBrace => {
                        let dkind = if pending_struct_def {
                            DelimKind::StructDefBrace
                        } else if is_lbrace_block {
                            DelimKind::BlockBrace
                        } else {
                            DelimKind::LiteralBrace
                        };
                        delims.push(dkind);
                        pending_struct_def = false;
                        pending_fn_params = false;
                        if dkind != DelimKind::LiteralBrace {
                            in_stmt_header = false;
                        }
                    }
                    TokenKind::LParen => {
                        if pending_fn_params {
                            delims.push(DelimKind::FnParamParen);
                            pending_fn_params = false;
                        } else {
                            delims.push(DelimKind::ExprParen);
                        }
                    }
                    TokenKind::LBracket => {
                        delims.push(DelimKind::Bracket);
                    }
                    TokenKind::Ident(_)
                        if is_quote_ident(kind, text)
                            && matches!(next_tok, Some((TokenKind::LBrace, _))) =>
                    {
                        in_stmt_header = true;
                    }
                    _ => {}
                }

                prev_tok = Some((kind, text));
                prev_was_unary_op = is_unary_here;
                prev_was_comment = false;
                i += 1;
            }
        }
    }

    trim_trailing_spaces(&mut out);
    while out.ends_with("\n\n") {
        out.pop();
    }
    if !out.is_empty() && !out.ends_with('\n') {
        out.push('\n');
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn needs_space_between(
    pk: TokenKind,
    prev_text: &str,
    prev_was_unary: bool,
    ck: TokenKind,
    curr_text: &str,
    curr_is_unary: bool,
    curr_is_lbrace_block: bool,
    delims: &[DelimKind],
    closed_delim: Option<DelimKind>,
    in_stmt_header: bool,
) -> bool {
    let in_bracket = matches!(delims.last(), Some(DelimKind::Bracket));

    // Never put space immediately after opening `(`, `[`, or unary prefix ops.
    if matches!(
        pk,
        TokenKind::LParen | TokenKind::LBracket | TokenKind::Hash | TokenKind::Dollar
    ) {
        return false;
    }
    if prev_was_unary {
        // After unary `!`, `-`, `+`, `*`, `&`, `<-`, `...` there is no space before operand.
        // Exception: `impl` receiver or weird token? No, `*self`, `&x`, `!ok`, `<-ch`, `...int`.
        return false;
    }
    // Never put space immediately before closing `)`, `]`, `,`, `;`, `?`, `.`
    if matches!(
        ck,
        TokenKind::RParen
            | TokenKind::RBracket
            | TokenKind::Comma
            | TokenKind::Semi
            | TokenKind::Question
            | TokenKind::Dot
            | TokenKind::DotDot
            | TokenKind::DotDotEq
    ) {
        return false;
    }
    // Never put space right after `.`, `..`, `..=`
    if matches!(pk, TokenKind::Dot | TokenKind::DotDot | TokenKind::DotDotEq) {
        return false;
    }
    // Postfix spread `xs...`
    if ck == TokenKind::DotDotDot && !curr_is_unary {
        return false;
    }
    // Inside `{ ... }` single-line block vs empty `{}`:
    if pk == TokenKind::LBrace {
        if ck == TokenKind::RBrace {
            return false;
        }
        return matches!(delims.last(), Some(DelimKind::BlockBrace));
    }
    if ck == TokenKind::RBrace {
        return matches!(closed_delim, Some(DelimKind::BlockBrace));
    }
    // `:` in slice index `a[1:3]` has no spaces; elsewhere `key: val` has space after `:`.
    if ck == TokenKind::Colon {
        return false;
    }
    if pk == TokenKind::Colon {
        return !in_bracket;
    }
    // Comma and semicolon always take a following space on the same line.
    if matches!(pk, TokenKind::Comma | TokenKind::Semi) {
        return true;
    }
    // `(` after function/call/type name has no space, EXCEPT after control keywords (`if (x)`, `for (x)`, `return (a, b)`),
    // or `fn(` anonymous closure vs `fn Foo(`.
    if ck == TokenKind::LParen {
        if pk == TokenKind::Fn {
            // Anonymous closure `fn(x int)` has no space before `(`.
            return false;
        }
        if is_keyword_followed_by_space(pk)
            || is_always_binary_op(pk)
            || matches!(
                pk,
                TokenKind::Plus
                    | TokenKind::Minus
                    | TokenKind::Star
                    | TokenKind::Amp
                    | TokenKind::LArrow
            )
        {
            return true;
        }
        return false;
    }
    // `[` after generic name `Option[int]`, `map[string]int`, `arr[0]`, `impl[T]` has no space;
    // after keywords/operators/type-prefix (`x []int`, `fn Foo() []int`, `var a []int`, `return []int`) takes space!
    if ck == TokenKind::LBracket {
        if matches!(pk, TokenKind::Map | TokenKind::Impl | TokenKind::RBracket) {
            return false;
        }
        if matches!(
            pk,
            TokenKind::Ident(_) | TokenKind::SelfUpper | TokenKind::RParen
        ) {
            // Distinguish `Option[T]` / `arr[0]` from `x []int` / `fn Foo() []int`!
            // If `curr` is `[` in `x []int` (param/field/return type), the next token is `]` or size:
            // Wait: in `fn Foo() []int`, `pk` is `RParen`! In `fn Foo(x []int)`, `pk` is `Ident("x")`,
            // which inside `FnParamParen` or `StructDefBrace` is a parameter/field name followed by a slice/array type!
            if pk == TokenKind::RParen && in_stmt_header {
                return true;
            }
            if matches!(
                delims.last(),
                Some(DelimKind::FnParamParen | DelimKind::StructDefBrace)
            ) && prev_text != "Option"
                && prev_text != "Result"
                && !prev_text
                    .chars()
                    .next()
                    .is_some_and(|c| c.is_ascii_uppercase())
            {
                return true;
            }
            return false;
        }
        return true;
    }
    // After `]`: `[]int`, `[4]int`, `map[string]int` have NO space before element type,
    // UNLESS in generic decl `impl[T] Foo` or `fn Foo[T](...)` or `type Box[T] struct` or `a[0] + b`!
    if pk == TokenKind::RBracket {
        if ck == TokenKind::LBrace {
            return curr_is_lbrace_block;
        }
        if is_always_binary_op(ck)
            || matches!(
                ck,
                TokenKind::Plus
                    | TokenKind::Minus
                    | TokenKind::Star
                    | TokenKind::Amp
                    | TokenKind::LArrow
                    | TokenKind::Struct
                    | TokenKind::Enum
                    | TokenKind::Interface
                    | TokenKind::For
            )
        {
            return true;
        }
        if in_stmt_header && matches!(ck, TokenKind::Ident(_) | TokenKind::SelfUpper) {
            // `impl[T] Foo` or `fn Foo[T] ...` (wait: `[]byte` inside fn params is NOT in_stmt_header if inside FnParamParen)
            if !matches!(delims.last(), Some(DelimKind::FnParamParen)) {
                return true;
            }
        }
        // `[]byte`, `map[string]int`, `[]string`
        return false;
    }
    // `{` spacing
    if ck == TokenKind::LBrace {
        return curr_is_lbrace_block;
    }
    // Binary operators always have spaces around them
    if is_always_binary_op(pk) || is_always_binary_op(ck) {
        return true;
    }
    // Binary `+`, `-`, `*`, `&`, `<-` (when not unary)
    if matches!(
        pk,
        TokenKind::Plus | TokenKind::Minus | TokenKind::Star | TokenKind::Amp | TokenKind::LArrow
    ) {
        return true;
    }
    if matches!(
        ck,
        TokenKind::Plus | TokenKind::Minus | TokenKind::Star | TokenKind::Amp | TokenKind::LArrow
    ) {
        return !curr_is_unary
            || is_keyword_followed_by_space(pk)
            || prev_can_end_expr(pk)
            || matches!(pk, TokenKind::RBracket);
    }
    // Macro invocation `MyMacro!(...)`: no space before `!` when `!` follows an ident
    if ck == TokenKind::Bang && matches!(pk, TokenKind::Ident(_)) {
        return false;
    }
    // `$ident` inside quote blocks: `impl$tp_decl` or `$name$tp_use` — preserve no space before `$`
    // only when `$` immediately follows `impl` or an identifier in quote templates? Better: space after keywords except `quote` templates.
    if ck == TokenKind::Dollar {
        return is_keyword_followed_by_space(pk) && pk != TokenKind::Impl;
    }
    // `else`, keywords, identifiers, literals next to each other need a space
    let _ = curr_text;
    true
}

fn find_next_tok<'a>(items: &[StreamItem<'a>], start: usize) -> Option<(TokenKind, &'a str)> {
    for item in &items[start..] {
        if let StreamItem::Tok { kind, text } = item {
            return Some((*kind, *text));
        }
    }
    None
}

fn push_indent(out: &mut String, depth: usize, width: usize) {
    for _ in 0..(depth * width) {
        out.push(' ');
    }
}

fn trim_trailing_spaces(out: &mut String) {
    while out.ends_with(' ') || out.ends_with('\t') {
        out.pop();
    }
}

// ============================================================================
// Top-Level Import Grouping & Sorting
// ============================================================================

fn sort_top_level_imports(src: &str) -> String {
    let lines: Vec<&str> = src.lines().collect();
    let mut out: Vec<String> = Vec::with_capacity(lines.len());
    let mut i = 0usize;

    while i < lines.len() {
        if is_plain_import_line(lines[i]) {
            let mut std_imports: Vec<String> = Vec::new();
            let mut other_imports: Vec<String> = Vec::new();
            let mut j = i;
            while j < lines.len() {
                let line = lines[j];
                if is_plain_import_line(line) {
                    if import_path_of(line).is_some_and(|p| p.starts_with("std/")) {
                        std_imports.push(line.to_owned());
                    } else {
                        other_imports.push(line.to_owned());
                    }
                    j += 1;
                } else if line.trim().is_empty()
                    && j + 1 < lines.len()
                    && is_plain_import_line(lines[j + 1])
                {
                    j += 1;
                } else {
                    break;
                }
            }
            std_imports.sort_by(|a, b| import_path_of(a).cmp(&import_path_of(b)));
            std_imports.dedup();
            other_imports.sort_by(|a, b| import_path_of(a).cmp(&import_path_of(b)));
            other_imports.dedup();

            out.extend(std_imports.iter().cloned());
            if !std_imports.is_empty() && !other_imports.is_empty() {
                out.push(String::new());
            }
            out.extend(other_imports.iter().cloned());
            i = j;
        } else {
            out.push(lines[i].to_owned());
            i += 1;
        }
    }

    let mut result = out.join("\n");
    if !result.is_empty() {
        result.push('\n');
    }
    result
}

fn is_plain_import_line(line: &str) -> bool {
    let trimmed = line.trim();
    if !line.starts_with("import ") || trimmed.contains("//") || trimmed.contains("/*") {
        return false;
    }
    import_path_of(trimmed).is_some()
}

fn import_path_of(line: &str) -> Option<&str> {
    let first = line.find('"')?;
    let rest = &line[first + 1..];
    let end = rest.find('"')?;
    if first + 1 + end + 1 != line.len() {
        return None;
    }
    Some(&rest[..end])
}

#[cfg(test)]
mod tests {
    use indoc::indoc;

    use super::*;

    #[test]
    fn formats_messy_mink_file_canonically_and_idempotently() {
        let messy = indoc! {r#"
            package   main

            import "myapp/util"
            import "std/strings"
            import "std/fmt"


            // Leading doc comment
            #[derive(Debug,Serialize)]
            type Point struct{
            X int
            Y int
            }

            impl Point{
            fn Add(*self,dx int,dy int) int{
            self.X+=dx
            self.Y+=dy
            return self.X+self.Y // inline comment
            }
            }

            fn Main(){
            p:=Point{X:1,Y:2}
            xs:=make([]int,0)
            xs=append(xs,p.Add(3,4))
            if len(xs)>0&&!false{
            fmt.Println(strings.ToUpper("ok"))
            }
            }
        "#};

        let formatted = format_source(messy).expect("valid mink");
        insta::assert_snapshot!(formatted);

        // Formatting must be strictly idempotent!
        let formatted_again = format_source(&formatted).expect("idempotent reformat");
        assert_eq!(formatted_again, formatted);
        assert!(check_formatted(&formatted).expect("check_formatted"));
    }

    #[test]
    fn refuses_to_format_syntax_errors() {
        let broken = "package main\nfn Broken( {\n";
        let err = format_source(broken).expect_err("expected syntax error");
        assert!(matches!(err, FormatError::Syntax { .. }));
    }

    #[test]
    fn formats_all_embedded_stdlib_files_idempotently() {
        for &pkg_path in mink_std::std_package_paths() {
            let files = mink_std::lookup_std_package(pkg_path).expect("std package exists");
            for &(filename, src) in files {
                let first = format_source(src)
                    .unwrap_or_else(|e| panic!("failed to format `{filename}`: {e:?}"));
                let second = format_source(&first)
                    .unwrap_or_else(|e| panic!("formatted `{filename}` failed to re-parse: {e:?}"));
                assert_eq!(
                    second, first,
                    "formatting `{filename}` was not idempotent on second pass"
                );
            }
        }
    }
}
