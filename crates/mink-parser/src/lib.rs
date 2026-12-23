use mink_ast::{
    Ast, BinaryOp, DeclId, DeclKind, ExprId, ExprKind, IdxRange, ParamId, StmtId, StmtKind, TypeId,
    TypeKind, UnaryOp,
};
use mink_diagnostics::{Diagnostic, DiagnosticBag};
use mink_lexer::{Token, TokenKind};
use mink_span::{FileId, Interner, Span, SyntaxContext};
use soa_rs::Soa;

/// Lexes and parses a single Mink source file into a Data-Oriented [`Ast`].
pub fn parse_file(
    file: FileId,
    source: &str,
    interner: &mut Interner,
    diagnostics: &mut DiagnosticBag,
) -> Ast {
    let tokens = mink_lexer::lex(file, source, interner, diagnostics);
    parse_tokens(&tokens, diagnostics)
}

/// Parses a pre-lexed SoA token buffer into a Data-Oriented [`Ast`].
pub fn parse_tokens(tokens: &Soa<Token>, diagnostics: &mut DiagnosticBag) -> Ast {
    let mut parser = Parser {
        kinds: tokens.kind(),
        spans: tokens.span(),
        pos: 0,
        ast: Ast::new(),
        diagnostics,
    };
    parser.parse_source_file();
    parser.ast
}

struct Parser<'a> {
    kinds: &'a [TokenKind],
    spans: &'a [Span],
    pos: usize,
    ast: Ast,
    diagnostics: &'a mut DiagnosticBag,
}

impl<'a> Parser<'a> {
    fn parse_source_file(&mut self) {
        self.skip_semis();

        if self.at(TokenKind::Package) {
            let start = self.bump_span();
            match self.peek() {
                TokenKind::Ident(name) => {
                    let end = self.bump_span();
                    self.ast.package_name = Some(name);
                    self.ast.package_span = start.merge(end);
                }
                other => {
                    let span = self.current_span();
                    self.diagnostics.push(
                        Diagnostic::error(format!(
                            "expected package name, found {}",
                            other.description()
                        ))
                        .with_code("E0100")
                        .with_label(span, "expected an identifier after `package`"),
                    );
                }
            }
            self.expect_semi();
        } else if !self.at(TokenKind::Eof) {
            let span = self.current_span();
            self.diagnostics.push(
                Diagnostic::error("expected `package` declaration at start of file")
                    .with_code("E0101")
                    .with_label(span, "file must begin with `package <name>`"),
            );
        }

        loop {
            self.skip_semis();
            if self.at(TokenKind::Eof) {
                break;
            }
            let decl = self.parse_decl();
            self.ast.top_level.push(decl);
        }
    }

    fn parse_decl(&mut self) -> DeclId {
        match self.peek() {
            TokenKind::Fn => self.parse_fn_decl(),
            other => {
                let span = self.current_span();
                self.diagnostics.push(
                    Diagnostic::error(format!(
                        "expected top-level declaration, found {}",
                        other.description()
                    ))
                    .with_code("E0102")
                    .with_label(span, "expected `fn` declaration"),
                );
                self.recover_top_level();
                self.ast
                    .push_decl(DeclKind::Error, span, SyntaxContext::ROOT)
            }
        }
    }

    fn parse_fn_decl(&mut self) -> DeclId {
        let start = self.bump_span(); // `fn`

        let (name, name_span) = match self.peek() {
            TokenKind::Ident(sym) => {
                let span = self.bump_span();
                (sym, span)
            }
            other => {
                let span = self.current_span();
                self.diagnostics.push(
                    Diagnostic::error(format!(
                        "expected function name, found {}",
                        other.description()
                    ))
                    .with_code("E0103")
                    .with_label(span, "expected an identifier after `fn`"),
                );
                self.recover_top_level();
                return self
                    .ast
                    .push_decl(DeclKind::Error, start.merge(span), SyntaxContext::ROOT);
            }
        };

        let params = self.parse_param_list();

        let return_type = if self.at(TokenKind::LBrace) || self.at(TokenKind::Semi) || self.at(TokenKind::Eof) {
            None
        } else {
            Some(self.parse_type())
        };

        let body = self.parse_block();
        let end = self.ast.stmt_span(body);
        self.skip_semis();

        self.ast.push_decl(
            DeclKind::Func {
                name,
                name_span,
                params,
                return_type,
                body,
            },
            start.merge(end),
            SyntaxContext::ROOT,
        )
    }

    fn parse_param_list(&mut self) -> IdxRange<ParamId> {
        if !self.expect(TokenKind::LParen, "expected `(` to start parameter list") {
            return IdxRange::EMPTY;
        }

        let mut collected = Vec::new();
        while !self.at(TokenKind::RParen) && !self.at(TokenKind::Eof) {
            let (param_name, name_span) = match self.peek() {
                TokenKind::Ident(sym) => {
                    let span = self.bump_span();
                    (sym, span)
                }
                other => {
                    let span = self.current_span();
                    self.diagnostics.push(
                        Diagnostic::error(format!(
                            "expected parameter name, found {}",
                            other.description()
                        ))
                        .with_code("E0104")
                        .with_label(span, "expected parameter name"),
                    );
                    self.recover_until(&[TokenKind::Comma, TokenKind::RParen]);
                    if self.eat(TokenKind::Comma) {
                        continue;
                    }
                    break;
                }
            };

            if self.at(TokenKind::Comma) || self.at(TokenKind::RParen) {
                self.diagnostics.push(
                    Diagnostic::error("function parameter requires an explicit type annotation")
                        .with_code("E0105")
                        .with_label(name_span, "missing type annotation for this parameter")
                        .with_help("add a type after the parameter name, e.g. `x int`"),
                );
                let err_ty = self
                    .ast
                    .push_type(TypeKind::Error, name_span, SyntaxContext::ROOT);
                let pid = self.ast.push_param(
                    param_name,
                    name_span,
                    err_ty,
                    name_span,
                    SyntaxContext::ROOT,
                );
                collected.push(pid);
            } else {
                let ty = self.parse_type();
                let ty_span = self.ast.type_span(ty);
                let pid = self.ast.push_param(
                    param_name,
                    name_span,
                    ty,
                    name_span.merge(ty_span),
                    SyntaxContext::ROOT,
                );
                collected.push(pid);
            }

            if !self.eat(TokenKind::Comma) {
                break;
            }
        }

        self.expect(TokenKind::RParen, "expected `)` after parameter list");
        self.ast.push_param_list(&collected)
    }

    fn parse_type(&mut self) -> TypeId {
        match self.peek() {
            TokenKind::Ident(sym) => {
                let span = self.bump_span();
                self.ast
                    .push_type(TypeKind::Named(sym), span, SyntaxContext::ROOT)
            }
            other => {
                let span = self.current_span();
                self.diagnostics.push(
                    Diagnostic::error(format!(
                        "expected type name, found {}",
                        other.description()
                    ))
                    .with_code("E0106")
                    .with_label(span, "expected a type"),
                );
                self.ast
                    .push_type(TypeKind::Error, span, SyntaxContext::ROOT)
            }
        }
    }

    fn parse_block(&mut self) -> StmtId {
        let start = self.current_span();
        if !self.expect(TokenKind::LBrace, "expected `{` to start block") {
            return self
                .ast
                .push_stmt(StmtKind::Error, start, SyntaxContext::ROOT);
        }

        let mut stmts = Vec::new();
        loop {
            self.skip_semis();
            if self.at(TokenKind::RBrace) || self.at(TokenKind::Eof) {
                break;
            }
            let stmt = self.parse_stmt();
            stmts.push(stmt);
        }

        let end = if self.at(TokenKind::RBrace) {
            self.bump_span()
        } else {
            let eof_span = self.current_span();
            self.diagnostics.push(
                Diagnostic::error("unclosed block")
                    .with_code("E0107")
                    .with_label(eof_span, "expected `}` before end of file")
                    .with_secondary_label(start, "block opened here"),
            );
            eof_span
        };

        let range = self.ast.push_stmt_list(&stmts);
        self.ast
            .push_stmt(StmtKind::Block(range), start.merge(end), SyntaxContext::ROOT)
    }

    fn parse_stmt(&mut self) -> StmtId {
        match self.peek() {
            TokenKind::If => self.parse_if_stmt(),
            TokenKind::For => self.parse_for_stmt(),
            TokenKind::Return => self.parse_return_stmt(),
            TokenKind::Break => {
                let span = self.bump_span();
                self.expect_stmt_end();
                self.ast
                    .push_stmt(StmtKind::Break, span, SyntaxContext::ROOT)
            }
            TokenKind::Continue => {
                let span = self.bump_span();
                self.expect_stmt_end();
                self.ast
                    .push_stmt(StmtKind::Continue, span, SyntaxContext::ROOT)
            }
            TokenKind::LBrace => {
                let block = self.parse_block();
                self.skip_semis();
                block
            }
            TokenKind::Ident(sym) if self.peek_nth(1) == TokenKind::ColonEq => {
                let name_span = self.bump_span();
                self.bump_span(); // `:=`
                let init = self.parse_expr(0);
                let end = self.ast.expr_span(init);
                self.expect_stmt_end();
                self.ast.push_stmt(
                    StmtKind::ShortVarDecl {
                        name: sym,
                        name_span,
                        init,
                    },
                    name_span.merge(end),
                    SyntaxContext::ROOT,
                )
            }
            TokenKind::Ident(sym) if self.peek_nth(1) == TokenKind::Eq => {
                let target_span = self.bump_span();
                self.bump_span(); // `=`
                let value = self.parse_expr(0);
                let end = self.ast.expr_span(value);
                self.expect_stmt_end();
                self.ast.push_stmt(
                    StmtKind::Assign {
                        target: sym,
                        target_span,
                        value,
                    },
                    target_span.merge(end),
                    SyntaxContext::ROOT,
                )
            }
            _ => {
                let expr = self.parse_expr(0);
                let span = self.ast.expr_span(expr);
                self.expect_stmt_end();
                self.ast
                    .push_stmt(StmtKind::Expr(expr), span, SyntaxContext::ROOT)
            }
        }
    }

    fn parse_if_stmt(&mut self) -> StmtId {
        let start = self.bump_span(); // `if`
        let cond = self.parse_expr(0);
        let then_block = self.parse_block();
        let mut end = self.ast.stmt_span(then_block);

        let else_branch = if self.eat(TokenKind::Else) {
            let eb = if self.at(TokenKind::If) {
                self.parse_if_stmt()
            } else {
                self.parse_block()
            };
            end = self.ast.stmt_span(eb);
            Some(eb)
        } else {
            None
        };
        self.skip_semis();

        self.ast.push_stmt(
            StmtKind::If {
                cond,
                then_block,
                else_branch,
            },
            start.merge(end),
            SyntaxContext::ROOT,
        )
    }

    fn parse_for_stmt(&mut self) -> StmtId {
        let start = self.bump_span(); // `for`
        let cond = if self.at(TokenKind::LBrace) {
            None
        } else {
            Some(self.parse_expr(0))
        };
        let body = self.parse_block();
        let end = self.ast.stmt_span(body);
        self.skip_semis();

        self.ast.push_stmt(
            StmtKind::For { cond, body },
            start.merge(end),
            SyntaxContext::ROOT,
        )
    }

    fn parse_return_stmt(&mut self) -> StmtId {
        let start = self.bump_span(); // `return`
        let (value, end) = if self.at(TokenKind::Semi)
            || self.at(TokenKind::RBrace)
            || self.at(TokenKind::Eof)
        {
            (None, start)
        } else {
            let expr = self.parse_expr(0);
            let span = self.ast.expr_span(expr);
            (Some(expr), span)
        };
        self.expect_stmt_end();
        self.ast
            .push_stmt(StmtKind::Return(value), start.merge(end), SyntaxContext::ROOT)
    }

    fn parse_expr(&mut self, min_bp: u8) -> ExprId {
        let mut lhs = self.parse_prefix();

        loop {
            if self.at(TokenKind::LParen) {
                lhs = self.parse_call(lhs);
                continue;
            }

            let Some((op, l_bp, r_bp)) = infix_binding_power(self.peek()) else {
                break;
            };
            if l_bp < min_bp {
                break;
            }

            self.bump_span();
            let rhs = self.parse_expr(r_bp);
            let span = self.ast.expr_span(lhs).merge(self.ast.expr_span(rhs));
            lhs = self.ast.push_expr(
                ExprKind::Binary { op, lhs, rhs },
                span,
                SyntaxContext::ROOT,
            );
        }

        lhs
    }

    fn parse_prefix(&mut self) -> ExprId {
        match self.peek() {
            TokenKind::Int(val) => {
                let span = self.bump_span();
                self.ast
                    .push_expr(ExprKind::IntLit(val), span, SyntaxContext::ROOT)
            }
            TokenKind::True => {
                let span = self.bump_span();
                self.ast
                    .push_expr(ExprKind::BoolLit(true), span, SyntaxContext::ROOT)
            }
            TokenKind::False => {
                let span = self.bump_span();
                self.ast
                    .push_expr(ExprKind::BoolLit(false), span, SyntaxContext::ROOT)
            }
            TokenKind::Ident(sym) => {
                let span = self.bump_span();
                self.ast
                    .push_expr(ExprKind::Ident(sym), span, SyntaxContext::ROOT)
            }
            TokenKind::Minus => {
                let start = self.bump_span();
                let operand = self.parse_expr(11);
                let end = self.ast.expr_span(operand);
                self.ast.push_expr(
                    ExprKind::Unary {
                        op: UnaryOp::Neg,
                        operand,
                    },
                    start.merge(end),
                    SyntaxContext::ROOT,
                )
            }
            TokenKind::Bang => {
                let start = self.bump_span();
                let operand = self.parse_expr(11);
                let end = self.ast.expr_span(operand);
                self.ast.push_expr(
                    ExprKind::Unary {
                        op: UnaryOp::Not,
                        operand,
                    },
                    start.merge(end),
                    SyntaxContext::ROOT,
                )
            }
            TokenKind::LParen => {
                let start = self.bump_span();
                let inner = self.parse_expr(0);
                if !self.expect(TokenKind::RParen, "expected `)` after parenthesized expression") {
                    let _ = start;
                }
                inner
            }
            other => {
                let span = self.current_span();
                self.diagnostics.push(
                    Diagnostic::error(format!(
                        "expected expression, found {}",
                        other.description()
                    ))
                    .with_code("E0108")
                    .with_label(span, "expected an expression here"),
                );
                if !matches!(
                    other,
                    TokenKind::Semi | TokenKind::RBrace | TokenKind::RParen | TokenKind::Eof
                ) {
                    self.bump_span();
                }
                self.ast
                    .push_expr(ExprKind::Error, span, SyntaxContext::ROOT)
            }
        }
    }

    fn parse_call(&mut self, callee: ExprId) -> ExprId {
        let start = self.ast.expr_span(callee);
        self.bump_span(); // `(`
        let mut args = Vec::new();
        while !self.at(TokenKind::RParen) && !self.at(TokenKind::Eof) {
            args.push(self.parse_expr(0));
            if !self.eat(TokenKind::Comma) {
                break;
            }
        }
        let end = if self.at(TokenKind::RParen) {
            self.bump_span()
        } else {
            let span = self.current_span();
            self.diagnostics.push(
                Diagnostic::error("expected `)` after call arguments")
                    .with_code("E0109")
                    .with_label(span, "expected `)`"),
            );
            span
        };
        let range = self.ast.push_expr_list(&args);
        self.ast.push_expr(
            ExprKind::Call { callee, args: range },
            start.merge(end),
            SyntaxContext::ROOT,
        )
    }

    fn expect_stmt_end(&mut self) {
        if self.eat(TokenKind::Semi) || self.at(TokenKind::RBrace) || self.at(TokenKind::Eof) {
            return;
        }
        let span = self.current_span();
        self.diagnostics.push(
            Diagnostic::error(format!(
                "expected newline or `;` after statement, found {}",
                self.peek().description()
            ))
            .with_code("E0110")
            .with_label(span, "unexpected token after statement"),
        );
        self.recover_until(&[TokenKind::Semi, TokenKind::RBrace]);
        self.eat(TokenKind::Semi);
    }

    fn expect_semi(&mut self) {
        if self.eat(TokenKind::Semi) || self.at(TokenKind::Eof) {
            return;
        }
        let span = self.current_span();
        self.diagnostics.push(
            Diagnostic::error(format!(
                "expected newline or `;`, found {}",
                self.peek().description()
            ))
            .with_code("E0110")
            .with_label(span, "expected statement terminator"),
        );
    }

    fn expect(&mut self, expected: TokenKind, message: &str) -> bool {
        if self.at(expected) {
            self.bump_span();
            true
        } else {
            let span = self.current_span();
            self.diagnostics.push(
                Diagnostic::error(format!(
                    "{message}, found {}",
                    self.peek().description()
                ))
                .with_code("E0111")
                .with_label(span, message),
            );
            false
        }
    }

    fn recover_top_level(&mut self) {
        while !self.at(TokenKind::Eof) {
            if matches!(self.peek(), TokenKind::Fn | TokenKind::Type | TokenKind::Impl) {
                break;
            }
            self.bump_span();
        }
    }

    fn recover_until(&mut self, stop: &[TokenKind]) {
        while !self.at(TokenKind::Eof) && !stop.contains(&self.peek()) {
            self.bump_span();
        }
    }

    fn skip_semis(&mut self) {
        while self.eat(TokenKind::Semi) {}
    }

    #[inline]
    fn peek(&self) -> TokenKind {
        self.kinds.get(self.pos).copied().unwrap_or(TokenKind::Eof)
    }

    #[inline]
    fn peek_nth(&self, n: usize) -> TokenKind {
        self.kinds
            .get(self.pos + n)
            .copied()
            .unwrap_or(TokenKind::Eof)
    }

    #[inline]
    fn current_span(&self) -> Span {
        self.spans
            .get(self.pos)
            .copied()
            .unwrap_or_else(|| *self.spans.last().unwrap_or(&Span::DUMMY))
    }

    #[inline]
    fn at(&self, kind: TokenKind) -> bool {
        self.peek() == kind
    }

    #[inline]
    fn eat(&mut self, kind: TokenKind) -> bool {
        if self.at(kind) {
            self.pos += 1;
            true
        } else {
            false
        }
    }

    #[inline]
    fn bump_span(&mut self) -> Span {
        let span = self.current_span();
        if self.pos < self.kinds.len() {
            self.pos += 1;
        }
        span
    }
}

fn infix_binding_power(kind: TokenKind) -> Option<(BinaryOp, u8, u8)> {
    let pair = match kind {
        TokenKind::PipePipe => (BinaryOp::Or, 1, 2),
        TokenKind::AmpAmp => (BinaryOp::And, 3, 4),
        TokenKind::EqEq => (BinaryOp::Eq, 5, 6),
        TokenKind::BangEq => (BinaryOp::NotEq, 5, 6),
        TokenKind::Lt => (BinaryOp::Lt, 5, 6),
        TokenKind::LtEq => (BinaryOp::LtEq, 5, 6),
        TokenKind::Gt => (BinaryOp::Gt, 5, 6),
        TokenKind::GtEq => (BinaryOp::GtEq, 5, 6),
        TokenKind::Plus => (BinaryOp::Add, 7, 8),
        TokenKind::Minus => (BinaryOp::Sub, 7, 8),
        TokenKind::Star => (BinaryOp::Mul, 9, 10),
        TokenKind::Slash => (BinaryOp::Div, 9, 10),
        TokenKind::Percent => (BinaryOp::Mod, 9, 10),
        _ => return None,
    };
    Some(pair)
}
