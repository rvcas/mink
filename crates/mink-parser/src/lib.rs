use mink_ast::{
    Ast, BinaryOp, DeclId, DeclKind, ExprId, ExprKind, IdxRange, PackageUnit, ParamId, PatternId,
    PatternKind, ReceiverKind, StmtId, StmtKind, TypeId, TypeKind, TypeParamId, UnaryOp,
};
use mink_diagnostics::{Diagnostic, DiagnosticBag};
use mink_lexer::{Token, TokenKind};
use mink_span::{FileId, Interner, PkgId, Span, Symbol, SyntaxContext};
use soa_rs::Soa;

/// Lexes and parses a single Mink source file into a Data-Oriented [`Ast`].
pub fn parse_file(
    file: FileId,
    source: &str,
    interner: &mut Interner,
    diagnostics: &mut DiagnosticBag,
) -> Ast {
    let mut ast = Ast::new();
    let pkg_id = PkgId::ROOT;
    ast.packages.push(PackageUnit {
        id: pkg_id,
        name: None,
        name_span: Span::DUMMY,
        import_path: String::new(),
        imports: Vec::new(),
        decls: Vec::new(),
    });
    parse_file_into_package(file, source, pkg_id, &mut ast, interner, diagnostics);
    if let Some(root) = ast.packages.first() {
        ast.package_name = root.name;
        ast.package_span = root.name_span;
        ast.top_level = root.decls.clone();
    }
    ast
}

/// Lexes and parses `source` and appends its imports and top-level declarations
/// into `ast.packages[pkg_id]`.
pub fn parse_file_into_package(
    file: FileId,
    source: &str,
    pkg_id: PkgId,
    ast: &mut Ast,
    interner: &mut Interner,
    diagnostics: &mut DiagnosticBag,
) {
    let tokens = mink_lexer::lex(file, source, interner, diagnostics);
    let underscore = interner.intern("_");
    parse_tokens_into_package(&tokens, pkg_id, underscore, interner, ast, diagnostics);
}

/// Parses a pre-lexed SoA token buffer into a fresh single-package [`Ast`].
pub fn parse_tokens(
    tokens: &Soa<Token>,
    underscore: Symbol,
    interner: &Interner,
    diagnostics: &mut DiagnosticBag,
) -> Ast {
    let mut ast = Ast::new();
    ast.packages.push(PackageUnit {
        id: PkgId::ROOT,
        name: None,
        name_span: Span::DUMMY,
        import_path: String::new(),
        imports: Vec::new(),
        decls: Vec::new(),
    });
    parse_tokens_into_package(tokens, PkgId::ROOT, underscore, interner, &mut ast, diagnostics);
    if let Some(root) = ast.packages.first() {
        ast.package_name = root.name;
        ast.package_span = root.name_span;
        ast.top_level = root.decls.clone();
    }
    ast
}

pub fn parse_tokens_into_package(
    tokens: &Soa<Token>,
    pkg_id: PkgId,
    underscore: Symbol,
    interner: &Interner,
    ast: &mut Ast,
    diagnostics: &mut DiagnosticBag,
) {
    let mut parser = Parser {
        kinds: tokens.kind(),
        spans: tokens.span(),
        pos: 0,
        allow_struct_lit: true,
        underscore,
        interner,
        pkg_id,
        ast,
        diagnostics,
    };
    parser.parse_source_file();
}

struct Parser<'a> {
    kinds: &'a [TokenKind],
    spans: &'a [Span],
    pos: usize,
    allow_struct_lit: bool,
    underscore: Symbol,
    interner: &'a Interner,
    pkg_id: PkgId,
    ast: &'a mut Ast,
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
                    let span = start.merge(end);
                    let pkg = &mut self.ast.packages[self.pkg_id.index()];
                    match pkg.name {
                        None => {
                            pkg.name = Some(name);
                            pkg.name_span = span;
                        }
                        Some(existing) if existing != name => {
                            let existing_s = self.interner.resolve(existing);
                            let got_s = self.interner.resolve(name);
                            let prev_span = pkg.name_span;
                            self.diagnostics.push(
                                Diagnostic::error(format!(
                                    "mismatched package name `{got_s}` in directory (expected `{existing_s}`)"
                                ))
                                .with_code("E0115")
                                .with_label(end, format!("found package `{got_s}`"))
                                .with_secondary_label(
                                    prev_span,
                                    format!("package `{existing_s}` declared here"),
                                ),
                            );
                        }
                        Some(_) => {}
                    }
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

        // Optional `import` declarations (`import "math"`, `import m "math"`, `import ( ... )`).
        loop {
            self.skip_semis();
            if self.at(TokenKind::Import) {
                self.parse_import_decl();
            } else {
                break;
            }
        }

        loop {
            self.skip_semis();
            if self.at(TokenKind::Eof) {
                break;
            }
            let decl = self.parse_decl();
            self.ast.packages[self.pkg_id.index()].decls.push(decl);
        }
    }

    fn parse_import_decl(&mut self) {
        let start = self.bump_span(); // `import`
        if self.eat(TokenKind::LParen) {
            loop {
                self.skip_semis();
                if self.at(TokenKind::RParen) || self.at(TokenKind::Eof) {
                    break;
                }
                self.parse_import_spec(start);
                self.expect_semi();
            }
            self.expect(TokenKind::RParen, "expected `)` to close import group");
            self.expect_semi();
        } else {
            self.parse_import_spec(start);
            self.expect_semi();
        }
    }

    fn parse_import_spec(&mut self, fallback_start: Span) {
        let (alias, alias_span) = if let TokenKind::Ident(sym) = self.peek() {
            let sp = self.bump_span();
            (Some(sym), sp)
        } else {
            (None, Span::DUMMY)
        };
        match self.peek() {
            TokenKind::Str(path) => {
                let path_span = self.bump_span();
                let full_span = if alias.is_some() {
                    alias_span.merge(path_span)
                } else {
                    fallback_start.merge(path_span)
                };
                let id = self.ast.push_import(
                    alias,
                    alias_span,
                    path,
                    path_span,
                    full_span,
                    SyntaxContext::ROOT,
                );
                self.ast.packages[self.pkg_id.index()].imports.push(id);
            }
            other => {
                let span = self.current_span();
                self.diagnostics.push(
                    Diagnostic::error(format!(
                        "expected string import path, found {}",
                        other.description()
                    ))
                    .with_code("E0116")
                    .with_label(span, "expected import path string literal, e.g. `\"math\"`"),
                );
                self.recover_until(&[TokenKind::Semi, TokenKind::RParen]);
            }
        }
    }

    fn parse_decl(&mut self) -> DeclId {
        match self.peek() {
            TokenKind::Fn => self.parse_fn_decl(false, false),
            TokenKind::Type => self.parse_type_decl(),
            TokenKind::Impl => self.parse_impl_decl(),
            other => {
                let span = self.current_span();
                self.diagnostics.push(
                    Diagnostic::error(format!(
                        "expected top-level declaration, found {}",
                        other.description()
                    ))
                    .with_code("E0102")
                    .with_label(span, "expected `fn`, `type`, or `impl` declaration"),
                );
                self.recover_top_level();
                self.ast
                    .push_decl(DeclKind::Error, span, SyntaxContext::ROOT)
            }
        }
    }

    fn parse_opt_type_params(&mut self) -> IdxRange<TypeParamId> {
        if !self.eat(TokenKind::LBracket) {
            return IdxRange::EMPTY;
        }
        let mut params = Vec::new();
        while !self.at(TokenKind::RBracket) && !self.at(TokenKind::Eof) {
            let (name, name_span) = match self.peek() {
                TokenKind::Ident(sym) => {
                    let sp = self.bump_span();
                    (sym, sp)
                }
                other => {
                    let span = self.current_span();
                    self.diagnostics.push(
                        Diagnostic::error(format!(
                            "expected type parameter name, found {}",
                            other.description()
                        ))
                        .with_code("E0122")
                        .with_label(span, "expected identifier"),
                    );
                    self.recover_until(&[TokenKind::Comma, TokenKind::RBracket]);
                    if self.eat(TokenKind::Comma) {
                        continue;
                    }
                    break;
                }
            };

            let mut bounds = Vec::new();
            let mut end_span = name_span;
            if !self.at(TokenKind::Comma) && !self.at(TokenKind::RBracket) && !self.at(TokenKind::Eof) {
                loop {
                    let b = self.parse_type();
                    end_span = self.ast.type_span(b);
                    bounds.push(b);
                    if !self.eat(TokenKind::Plus) {
                        break;
                    }
                }
            }

            let bound_range = self.ast.push_type_list(&bounds);
            let tpid = self.ast.push_type_param(
                name,
                name_span,
                bound_range,
                name_span.merge(end_span),
                SyntaxContext::ROOT,
            );
            params.push(tpid);

            if !self.eat(TokenKind::Comma) {
                break;
            }
        }
        self.expect(TokenKind::RBracket, "expected `]` after type parameters");
        self.ast.push_type_param_list(&params)
    }

    fn parse_type_decl(&mut self) -> DeclId {
        let start = self.bump_span(); // `type`

        let (name, name_span) = match self.peek() {
            TokenKind::Ident(sym) => {
                let span = self.bump_span();
                (sym, span)
            }
            other => {
                let span = self.current_span();
                self.diagnostics.push(
                    Diagnostic::error(format!(
                        "expected type name after `type`, found {}",
                        other.description()
                    ))
                    .with_code("E0112")
                    .with_label(span, "expected an identifier"),
                );
                self.recover_top_level();
                return self
                    .ast
                    .push_decl(DeclKind::Error, start.merge(span), SyntaxContext::ROOT);
            }
        };

        let type_params = self.parse_opt_type_params();

        match self.peek() {
            TokenKind::Struct => self.parse_struct_body(start, name, name_span, type_params),
            TokenKind::Enum => self.parse_enum_body(start, name, name_span, type_params),
            TokenKind::Interface => self.parse_interface_body(start, name, name_span),
            other => {
                let span = self.current_span();
                self.diagnostics.push(
                    Diagnostic::error(format!(
                        "expected `struct`, `enum`, or `interface` after type name, found {}",
                        other.description()
                    ))
                    .with_code("E0114")
                    .with_label(span, "expected `struct`, `enum`, or `interface`"),
                );
                self.recover_top_level();
                self.ast
                    .push_decl(DeclKind::Error, start.merge(span), SyntaxContext::ROOT)
            }
        }
    }

    fn parse_struct_body(
        &mut self,
        start: Span,
        name: Symbol,
        name_span: Span,
        type_params: IdxRange<TypeParamId>,
    ) -> DeclId {
        self.bump_span(); // `struct`
        let lbrace = self.current_span();
        if !self.expect(TokenKind::LBrace, "expected `{` to start struct body") {
            self.recover_top_level();
            return self
                .ast
                .push_decl(DeclKind::Error, start.merge(lbrace), SyntaxContext::ROOT);
        }

        let mut fields = Vec::new();
        loop {
            self.skip_semis();
            if self.at(TokenKind::RBrace) || self.at(TokenKind::Eof) {
                break;
            }
            let (field_name, field_name_span) = match self.peek() {
                TokenKind::Ident(sym) => {
                    let span = self.bump_span();
                    (sym, span)
                }
                other => {
                    let span = self.current_span();
                    self.diagnostics.push(
                        Diagnostic::error(format!(
                            "expected struct field name, found {}",
                            other.description()
                        ))
                        .with_code("E0113")
                        .with_label(span, "expected field name"),
                    );
                    self.recover_until(&[TokenKind::Semi, TokenKind::RBrace]);
                    self.eat(TokenKind::Semi);
                    continue;
                }
            };

            let ty = self.parse_type();
            let ty_span = self.ast.type_span(ty);
            let fid = self.ast.push_field(
                field_name,
                field_name_span,
                ty,
                field_name_span.merge(ty_span),
                SyntaxContext::ROOT,
            );
            fields.push(fid);
            self.expect_stmt_end();
        }

        let end = if self.at(TokenKind::RBrace) {
            self.bump_span()
        } else {
            let eof = self.current_span();
            self.diagnostics.push(
                Diagnostic::error("unclosed struct declaration")
                    .with_code("E0107")
                    .with_label(eof, "expected `}` before end of file")
                    .with_secondary_label(lbrace, "struct body opened here"),
            );
            eof
        };
        self.skip_semis();

        let field_range = self.ast.push_field_list(&fields);
        self.ast.push_decl(
            DeclKind::Struct {
                name,
                name_span,
                type_params,
                fields: field_range,
            },
            start.merge(end),
            SyntaxContext::ROOT,
        )
    }

    fn parse_enum_body(
        &mut self,
        start: Span,
        name: Symbol,
        name_span: Span,
        type_params: IdxRange<TypeParamId>,
    ) -> DeclId {
        self.bump_span(); // `enum`
        let lbrace = self.current_span();
        if !self.expect(TokenKind::LBrace, "expected `{` to start enum body") {
            self.recover_top_level();
            return self
                .ast
                .push_decl(DeclKind::Error, start.merge(lbrace), SyntaxContext::ROOT);
        }

        let mut variants = Vec::new();
        loop {
            self.skip_semis();
            if self.at(TokenKind::RBrace) || self.at(TokenKind::Eof) {
                break;
            }
            let (var_name, var_name_span) = match self.peek() {
                TokenKind::Ident(sym) => {
                    let span = self.bump_span();
                    (sym, span)
                }
                other => {
                    let span = self.current_span();
                    self.diagnostics.push(
                        Diagnostic::error(format!(
                            "expected enum variant name, found {}",
                            other.description()
                        ))
                        .with_code("E0120")
                        .with_label(span, "expected variant name"),
                    );
                    self.recover_until(&[TokenKind::Semi, TokenKind::RBrace]);
                    self.eat(TokenKind::Semi);
                    continue;
                }
            };

            let (fields, end_span) = if self.eat(TokenKind::LParen) {
                let mut payload = Vec::new();
                while !self.at(TokenKind::RParen) && !self.at(TokenKind::Eof) {
                    payload.push(self.parse_type());
                    if !self.eat(TokenKind::Comma) {
                        break;
                    }
                }
                let rparen = if self.at(TokenKind::RParen) {
                    self.bump_span()
                } else {
                    let span = self.current_span();
                    self.diagnostics.push(
                        Diagnostic::error("expected `)` after enum variant payload types")
                            .with_code("E0111")
                            .with_label(span, "expected `)`"),
                    );
                    span
                };
                (self.ast.push_type_list(&payload), rparen)
            } else {
                (IdxRange::EMPTY, var_name_span)
            };

            let vid = self.ast.push_variant(
                var_name,
                var_name_span,
                fields,
                var_name_span.merge(end_span),
                SyntaxContext::ROOT,
            );
            variants.push(vid);
            let _ = self.eat(TokenKind::Comma);
            self.expect_stmt_end();
        }

        let end = if self.at(TokenKind::RBrace) {
            self.bump_span()
        } else {
            let eof = self.current_span();
            self.diagnostics.push(
                Diagnostic::error("unclosed enum declaration")
                    .with_code("E0107")
                    .with_label(eof, "expected `}` before end of file")
                    .with_secondary_label(lbrace, "enum body opened here"),
            );
            eof
        };
        self.skip_semis();

        let range = self.ast.push_variant_list(&variants);
        self.ast.push_decl(
            DeclKind::Enum {
                name,
                name_span,
                type_params,
                variants: range,
            },
            start.merge(end),
            SyntaxContext::ROOT,
        )
    }

    fn parse_interface_body(&mut self, start: Span, name: Symbol, name_span: Span) -> DeclId {
        self.bump_span(); // `interface`
        let lbrace = self.current_span();
        if !self.expect(TokenKind::LBrace, "expected `{` to start interface body") {
            self.recover_top_level();
            return self
                .ast
                .push_decl(DeclKind::Error, start.merge(lbrace), SyntaxContext::ROOT);
        }

        let mut assoc_types = Vec::new();
        let mut methods = Vec::new();
        loop {
            self.skip_semis();
            if self.at(TokenKind::RBrace) || self.at(TokenKind::Eof) {
                break;
            }
            match self.peek() {
                TokenKind::Type => {
                    let tstart = self.bump_span();
                    match self.peek() {
                        TokenKind::Ident(aname) => {
                            let aspan = self.bump_span();
                            let aid = self.ast.push_assoc_type_decl(
                                aname,
                                aspan,
                                tstart.merge(aspan),
                                SyntaxContext::ROOT,
                            );
                            assoc_types.push(aid);
                            self.expect_stmt_end();
                        }
                        other => {
                            let span = self.current_span();
                            self.diagnostics.push(
                                Diagnostic::error(format!(
                                    "expected associated type name after `type`, found {}",
                                    other.description()
                                ))
                                .with_code("E0123")
                                .with_label(span, "expected identifier"),
                            );
                            self.recover_until(&[TokenKind::Semi, TokenKind::RBrace]);
                            self.eat(TokenKind::Semi);
                        }
                    }
                }
                TokenKind::Fn => {
                    methods.push(self.parse_fn_decl(true, true));
                }
                other => {
                    let span = self.current_span();
                    self.diagnostics.push(
                        Diagnostic::error(format!(
                            "expected `type` or `fn` inside `interface`, found {}",
                            other.description()
                        ))
                        .with_code("E0124")
                        .with_label(span, "only associated types and methods allowed in `interface`"),
                    );
                    self.recover_until(&[TokenKind::Type, TokenKind::Fn, TokenKind::RBrace]);
                }
            }
        }

        let end = if self.at(TokenKind::RBrace) {
            self.bump_span()
        } else {
            let eof = self.current_span();
            self.diagnostics.push(
                Diagnostic::error("unclosed interface declaration")
                    .with_code("E0107")
                    .with_label(eof, "expected `}` before end of file")
                    .with_secondary_label(lbrace, "interface opened here"),
            );
            eof
        };
        self.skip_semis();

        let assoc_range = self.ast.push_assoc_type_decl_list(&assoc_types);
        let method_range = self.ast.push_decl_list(&methods);
        self.ast.push_decl(
            DeclKind::Interface {
                name,
                name_span,
                assoc_types: assoc_range,
                methods: method_range,
            },
            start.merge(end),
            SyntaxContext::ROOT,
        )
    }

    fn parse_impl_decl(&mut self) -> DeclId {
        let start = self.bump_span(); // `impl`
        let type_params = self.parse_opt_type_params();

        let first_type = self.parse_type();
        let (interface, target_type) = if self.eat(TokenKind::For) {
            let target = self.parse_type();
            (Some(first_type), target)
        } else {
            (None, first_type)
        };

        let lbrace = self.current_span();
        if !self.expect(TokenKind::LBrace, "expected `{` to start impl block") {
            self.recover_top_level();
            return self
                .ast
                .push_decl(DeclKind::Error, start.merge(lbrace), SyntaxContext::ROOT);
        }

        let mut assoc_bindings = Vec::new();
        let mut methods = Vec::new();
        loop {
            self.skip_semis();
            if self.at(TokenKind::RBrace) || self.at(TokenKind::Eof) {
                break;
            }
            match self.peek() {
                TokenKind::Type => {
                    let tstart = self.bump_span();
                    match self.peek() {
                        TokenKind::Ident(bname) => {
                            let bspan = self.bump_span();
                            self.expect(TokenKind::Eq, "expected `=` in associated type binding");
                            let bty = self.parse_type();
                            let bty_span = self.ast.type_span(bty);
                            let bid = self.ast.push_assoc_type_bind(
                                bname,
                                bspan,
                                bty,
                                tstart.merge(bty_span),
                                SyntaxContext::ROOT,
                            );
                            assoc_bindings.push(bid);
                            self.expect_stmt_end();
                        }
                        other => {
                            let span = self.current_span();
                            self.diagnostics.push(
                                Diagnostic::error(format!(
                                    "expected associated type name, found {}",
                                    other.description()
                                ))
                                .with_code("E0123")
                                .with_label(span, "expected identifier"),
                            );
                            self.recover_until(&[TokenKind::Semi, TokenKind::RBrace]);
                            self.eat(TokenKind::Semi);
                        }
                    }
                }
                TokenKind::Fn => {
                    methods.push(self.parse_fn_decl(true, false));
                }
                other => {
                    let span = self.current_span();
                    self.diagnostics.push(
                        Diagnostic::error(format!(
                            "expected method `fn` or `type` binding inside `impl` block, found {}",
                            other.description()
                        ))
                        .with_code("E0116")
                        .with_label(span, "unexpected item in `impl`"),
                    );
                    self.recover_until(&[TokenKind::Fn, TokenKind::Type, TokenKind::RBrace]);
                }
            }
        }

        let end = if self.at(TokenKind::RBrace) {
            self.bump_span()
        } else {
            let eof = self.current_span();
            self.diagnostics.push(
                Diagnostic::error("unclosed `impl` block")
                    .with_code("E0107")
                    .with_label(eof, "expected `}` before end of file")
                    .with_secondary_label(lbrace, "`impl` block opened here"),
            );
            eof
        };
        self.skip_semis();

        let assoc_range = self.ast.push_assoc_type_bind_list(&assoc_bindings);
        let method_range = self.ast.push_decl_list(&methods);
        self.ast.push_decl(
            DeclKind::Impl {
                type_params,
                interface,
                target_type,
                assoc_bindings: assoc_range,
                methods: method_range,
            },
            start.merge(end),
            SyntaxContext::ROOT,
        )
    }

    fn parse_fn_decl(&mut self, allow_receiver: bool, allow_bodyless: bool) -> DeclId {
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

        let type_params = self.parse_opt_type_params();
        let (receiver, params) = self.parse_param_list(allow_receiver);

        let return_type = if self.at(TokenKind::LBrace)
            || self.at(TokenKind::Semi)
            || self.at(TokenKind::RBrace)
            || self.at(TokenKind::Eof)
        {
            None
        } else {
            Some(self.parse_type())
        };

        let (body, end) = if allow_bodyless && !self.at(TokenKind::LBrace) {
            let end_sp = return_type
                .map(|t| self.ast.type_span(t))
                .unwrap_or(name_span);
            self.expect_stmt_end();
            (None, end_sp)
        } else {
            let block = self.parse_block();
            let block_end = self.ast.stmt_span(block);
            self.skip_semis();
            (Some(block), block_end)
        };

        self.ast.push_decl(
            DeclKind::Func {
                name,
                name_span,
                type_params,
                receiver,
                params,
                return_type,
                body,
            },
            start.merge(end),
            SyntaxContext::ROOT,
        )
    }

    fn parse_param_list(&mut self, allow_receiver: bool) -> (ReceiverKind, IdxRange<ParamId>) {
        if !self.expect(TokenKind::LParen, "expected `(` to start parameter list") {
            return (ReceiverKind::None, IdxRange::EMPTY);
        }

        let mut receiver = ReceiverKind::None;
        if self.at(TokenKind::SelfLower) {
            let span = self.bump_span();
            if !allow_receiver {
                self.diagnostics.push(
                    Diagnostic::error("`self` receiver is only allowed inside an `impl` block")
                        .with_code("E0117")
                        .with_label(span, "unexpected `self` outside `impl`"),
                );
            } else {
                receiver = ReceiverKind::Value(span);
            }
            let _ = self.eat(TokenKind::Comma);
        } else if self.at(TokenKind::Star) && self.peek_nth(1) == TokenKind::SelfLower {
            let star_span = self.bump_span();
            let self_span = self.bump_span();
            let span = star_span.merge(self_span);
            if !allow_receiver {
                self.diagnostics.push(
                    Diagnostic::error("`*self` receiver is only allowed inside an `impl` block")
                        .with_code("E0117")
                        .with_label(span, "unexpected `*self` outside `impl`"),
                );
            } else {
                receiver = ReceiverKind::Ptr(span);
            }
            let _ = self.eat(TokenKind::Comma);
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
        (receiver, self.ast.push_param_list(&collected))
    }

    fn parse_type(&mut self) -> TypeId {
        let mut ty = match self.peek() {
            TokenKind::Star => {
                let start = self.bump_span();
                let inner = self.parse_type();
                let end = self.ast.type_span(inner);
                return self
                    .ast
                    .push_type(TypeKind::Ptr(inner), start.merge(end), SyntaxContext::ROOT);
            }
            TokenKind::LBracket => {
                let start = self.bump_span();
                self.expect(TokenKind::RBracket, "expected `]` in slice type `[]T`");
                let elem = self.parse_type();
                let end = self.ast.type_span(elem);
                return self
                    .ast
                    .push_type(TypeKind::Slice(elem), start.merge(end), SyntaxContext::ROOT);
            }
            TokenKind::Map => {
                let start = self.bump_span();
                self.expect(TokenKind::LBracket, "expected `[` after `map`");
                let key = self.parse_type();
                self.expect(TokenKind::RBracket, "expected `]` after map key type");
                let val = self.parse_type();
                let end = self.ast.type_span(val);
                return self.ast.push_type(
                    TypeKind::Map { key, val },
                    start.merge(end),
                    SyntaxContext::ROOT,
                );
            }
            TokenKind::LParen => {
                let start = self.bump_span();
                let mut elems = Vec::new();
                while !self.at(TokenKind::RParen) && !self.at(TokenKind::Eof) {
                    elems.push(self.parse_type());
                    if !self.eat(TokenKind::Comma) {
                        break;
                    }
                }
                let end = if self.at(TokenKind::RParen) {
                    self.bump_span()
                } else {
                    let span = self.current_span();
                    self.diagnostics.push(
                        Diagnostic::error("expected `)` to close tuple type")
                            .with_code("E0111")
                            .with_label(span, "expected `)`"),
                    );
                    span
                };
                if elems.len() == 1 {
                    return elems[0];
                }
                let range = self.ast.push_type_list(&elems);
                return self
                    .ast
                    .push_type(TypeKind::Tuple(range), start.merge(end), SyntaxContext::ROOT);
            }
            TokenKind::SelfUpper => {
                let span = self.bump_span();
                self.ast
                    .push_type(TypeKind::SelfType, span, SyntaxContext::ROOT)
            }
            TokenKind::Ident(sym) => {
                let start = self.bump_span();
                if self.eat(TokenKind::LBracket) {
                    let mut args = Vec::new();
                    while !self.at(TokenKind::RBracket) && !self.at(TokenKind::Eof) {
                        args.push(self.parse_type());
                        if !self.eat(TokenKind::Comma) {
                            break;
                        }
                    }
                    let end = if self.at(TokenKind::RBracket) {
                        self.bump_span()
                    } else {
                        let span = self.current_span();
                        self.diagnostics.push(
                            Diagnostic::error("expected `]` after generic type arguments")
                                .with_code("E0111")
                                .with_label(span, "expected `]`"),
                        );
                        span
                    };
                    let range = self.ast.push_type_list(&args);
                    self.ast.push_type(
                        TypeKind::Generic {
                            name: sym,
                            args: range,
                        },
                        start.merge(end),
                        SyntaxContext::ROOT,
                    )
                } else {
                    self.ast
                        .push_type(TypeKind::Named(sym), start, SyntaxContext::ROOT)
                }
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
                return self
                    .ast
                    .push_type(TypeKind::Error, span, SyntaxContext::ROOT);
            }
        };

        // Associated type projection (`Self.Scalar`, `T.Item`) OR package-qualified type (`math.Point`, `math.Box[int]`).
        while self.eat(TokenKind::Dot) {
            let base_span = self.ast.type_span(ty);
            match self.peek() {
                TokenKind::Ident(assoc_name) => {
                    let nspan = self.bump_span();
                    if self.at(TokenKind::LBracket)
                        && let TypeKind::Named(pkg_sym) = self.ast.type_kind(ty)
                    {
                        let (args, end) = self.parse_type_arg_list();
                        ty = self.ast.push_type(
                            TypeKind::Qualified {
                                pkg: pkg_sym,
                                pkg_span: base_span,
                                name: assoc_name,
                                name_span: nspan,
                                args,
                            },
                            base_span.merge(end),
                            SyntaxContext::ROOT,
                        );
                    } else {
                        ty = self.ast.push_type(
                            TypeKind::Assoc {
                                base: ty,
                                name: assoc_name,
                                name_span: nspan,
                            },
                            base_span.merge(nspan),
                            SyntaxContext::ROOT,
                        );
                    }
                }
                other => {
                    let span = self.current_span();
                    self.diagnostics.push(
                        Diagnostic::error(format!(
                            "expected type name after `.`, found {}",
                            other.description()
                        ))
                        .with_code("E0123")
                        .with_label(span, "expected identifier"),
                    );
                    break;
                }
            }
        }

        ty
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
            TokenKind::Match => self.parse_match_stmt(),
            TokenKind::For => self.parse_for_stmt(),
            TokenKind::Defer => self.parse_defer_stmt(),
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
            _ => {
                let lhs = self.parse_expr(0);
                if self.eat(TokenKind::Eq) {
                    let value = self.parse_expr(0);
                    let span = self.ast.expr_span(lhs).merge(self.ast.expr_span(value));
                    self.expect_stmt_end();
                    self.ast.push_stmt(
                        StmtKind::Assign { target: lhs, value },
                        span,
                        SyntaxContext::ROOT,
                    )
                } else {
                    let span = self.ast.expr_span(lhs);
                    self.expect_stmt_end();
                    self.ast
                        .push_stmt(StmtKind::Expr(lhs), span, SyntaxContext::ROOT)
                }
            }
        }
    }

    fn parse_if_stmt(&mut self) -> StmtId {
        let start = self.bump_span(); // `if`
        let prev = self.allow_struct_lit;
        self.allow_struct_lit = false;
        let cond = self.parse_expr(0);
        self.allow_struct_lit = prev;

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

    fn parse_match_stmt(&mut self) -> StmtId {
        let start = self.bump_span(); // `match`
        let prev = self.allow_struct_lit;
        self.allow_struct_lit = false;
        let scrutinee = self.parse_expr(0);
        self.allow_struct_lit = prev;

        let lbrace = self.current_span();
        if !self.expect(TokenKind::LBrace, "expected `{` to start `match` arms") {
            return self
                .ast
                .push_stmt(StmtKind::Error, start.merge(lbrace), SyntaxContext::ROOT);
        }

        let mut arms = Vec::new();
        loop {
            self.skip_semis();
            if self.at(TokenKind::RBrace) || self.at(TokenKind::Eof) {
                break;
            }
            let pat = self.parse_pattern();
            let pat_span = self.ast.pattern_span(pat);
            if !self.expect(TokenKind::FatArrow, "expected `=>` after match pattern") {
                self.recover_until(&[TokenKind::LBrace, TokenKind::RBrace]);
                if !self.at(TokenKind::LBrace) {
                    continue;
                }
            }
            let body = self.parse_block();
            let body_span = self.ast.stmt_span(body);
            let aid = self.ast.push_match_arm(
                pat,
                body,
                pat_span.merge(body_span),
                SyntaxContext::ROOT,
            );
            arms.push(aid);
            let _ = self.eat(TokenKind::Comma);
            self.skip_semis();
        }

        let end = if self.at(TokenKind::RBrace) {
            self.bump_span()
        } else {
            let eof = self.current_span();
            self.diagnostics.push(
                Diagnostic::error("unclosed `match` statement")
                    .with_code("E0107")
                    .with_label(eof, "expected `}` before end of file")
                    .with_secondary_label(lbrace, "`match` opened here"),
            );
            eof
        };
        self.skip_semis();

        let range = self.ast.push_match_arm_list(&arms);
        self.ast.push_stmt(
            StmtKind::Match {
                scrutinee,
                arms: range,
            },
            start.merge(end),
            SyntaxContext::ROOT,
        )
    }

    fn parse_pattern(&mut self) -> PatternId {
        match self.peek() {
            TokenKind::True => {
                let span = self.bump_span();
                self.ast
                    .push_pattern(PatternKind::BoolLit(true), span, SyntaxContext::ROOT)
            }
            TokenKind::False => {
                let span = self.bump_span();
                self.ast
                    .push_pattern(PatternKind::BoolLit(false), span, SyntaxContext::ROOT)
            }
            TokenKind::Int(v) => {
                let span = self.bump_span();
                self.ast
                    .push_pattern(PatternKind::IntLit(v as i64), span, SyntaxContext::ROOT)
            }
            TokenKind::Minus => {
                let start = self.bump_span();
                if let TokenKind::Int(v) = self.peek() {
                    let end = self.bump_span();
                    self.ast.push_pattern(
                        PatternKind::IntLit((v as i64).wrapping_neg()),
                        start.merge(end),
                        SyntaxContext::ROOT,
                    )
                } else {
                    let span = self.current_span();
                    self.diagnostics.push(
                        Diagnostic::error("expected integer literal after `-` in pattern")
                            .with_code("E0121")
                            .with_label(span, "expected integer literal"),
                    );
                    self.ast.push_pattern(
                        PatternKind::Error,
                        start.merge(span),
                        SyntaxContext::ROOT,
                    )
                }
            }
            TokenKind::Ident(sym) => {
                let start = self.bump_span();
                if sym == self.underscore && !self.at(TokenKind::Dot) && !self.at(TokenKind::LParen)
                {
                    return self
                        .ast
                        .push_pattern(PatternKind::Wildcard, start, SyntaxContext::ROOT);
                }

                if self.eat(TokenKind::Dot) {
                    let (second_name, second_span) = match self.peek() {
                        TokenKind::Ident(vsym) => {
                            let sp = self.bump_span();
                            (vsym, sp)
                        }
                        other => {
                            let span = self.current_span();
                            self.diagnostics.push(
                                Diagnostic::error(format!(
                                    "expected variant name after `.`, found {}",
                                    other.description()
                                ))
                                .with_code("E0121")
                                .with_label(span, "expected variant name"),
                            );
                            return self.ast.push_pattern(
                                PatternKind::Error,
                                start.merge(span),
                                SyntaxContext::ROOT,
                            );
                        }
                    };
                    let (pkg_name, enum_name, variant_name, variant_span) =
                        if self.eat(TokenKind::Dot) {
                            match self.peek() {
                                TokenKind::Ident(vsym) => {
                                    let sp = self.bump_span();
                                    (Some(sym), Some(second_name), vsym, sp)
                                }
                                other => {
                                    let span = self.current_span();
                                    self.diagnostics.push(
                                        Diagnostic::error(format!(
                                            "expected variant name after `.`, found {}",
                                            other.description()
                                        ))
                                        .with_code("E0121")
                                        .with_label(span, "expected variant name"),
                                    );
                                    return self.ast.push_pattern(
                                        PatternKind::Error,
                                        start.merge(span),
                                        SyntaxContext::ROOT,
                                    );
                                }
                            }
                        } else {
                            (None, Some(sym), second_name, second_span)
                        };
                    let (args, end) = if self.at(TokenKind::LParen) {
                        self.parse_pattern_args()
                    } else {
                        (IdxRange::EMPTY, variant_span)
                    };
                    return self.ast.push_pattern(
                        PatternKind::Variant {
                            pkg_name,
                            enum_name,
                            variant_name,
                            variant_span,
                            args,
                        },
                        start.merge(end),
                        SyntaxContext::ROOT,
                    );
                }

                if self.at(TokenKind::LParen) {
                    let (args, end) = self.parse_pattern_args();
                    return self.ast.push_pattern(
                        PatternKind::Variant {
                            pkg_name: None,
                            enum_name: None,
                            variant_name: sym,
                            variant_span: start,
                            args,
                        },
                        start.merge(end),
                        SyntaxContext::ROOT,
                    );
                }

                self.ast
                    .push_pattern(PatternKind::Ident(sym), start, SyntaxContext::ROOT)
            }
            other => {
                let span = self.current_span();
                self.diagnostics.push(
                    Diagnostic::error(format!(
                        "expected match pattern, found {}",
                        other.description()
                    ))
                    .with_code("E0121")
                    .with_label(span, "expected pattern"),
                );
                if !matches!(other, TokenKind::FatArrow | TokenKind::RBrace | TokenKind::Eof) {
                    self.bump_span();
                }
                self.ast
                    .push_pattern(PatternKind::Error, span, SyntaxContext::ROOT)
            }
        }
    }

    fn parse_pattern_args(&mut self) -> (IdxRange<PatternId>, Span) {
        self.bump_span(); // `(`
        let mut args = Vec::new();
        while !self.at(TokenKind::RParen) && !self.at(TokenKind::Eof) {
            args.push(self.parse_pattern());
            if !self.eat(TokenKind::Comma) {
                break;
            }
        }
        let end = if self.at(TokenKind::RParen) {
            self.bump_span()
        } else {
            let span = self.current_span();
            self.diagnostics.push(
                Diagnostic::error("expected `)` after variant pattern bindings")
                    .with_code("E0111")
                    .with_label(span, "expected `)`"),
            );
            span
        };
        (self.ast.push_pattern_list(&args), end)
    }

    fn parse_for_stmt(&mut self) -> StmtId {
        let start = self.bump_span(); // `for`

        // Check for Go-style `for i, v := range xs { ... }` or `for i := range xs { ... }`.
        if let TokenKind::Ident(first_sym) = self.peek() {
            let is_two_var = self.peek_nth(1) == TokenKind::Comma
                && matches!(self.peek_nth(2), TokenKind::Ident(_))
                && self.peek_nth(3) == TokenKind::ColonEq
                && self.peek_nth(4) == TokenKind::Range;
            let is_one_var = self.peek_nth(1) == TokenKind::ColonEq
                && self.peek_nth(2) == TokenKind::Range;
            if is_two_var || is_one_var {
                let first_span = self.bump_span();
                let index_name = if first_sym == self.underscore {
                    None
                } else {
                    Some((first_sym, first_span))
                };
                let value_name = if is_two_var {
                    self.bump_span(); // `,`
                    let TokenKind::Ident(second_sym) = self.peek() else {
                        unreachable!()
                    };
                    let second_span = self.bump_span();
                    if second_sym == self.underscore {
                        None
                    } else {
                        Some((second_sym, second_span))
                    }
                } else {
                    None
                };
                self.bump_span(); // `:=`
                self.bump_span(); // `range`
                let prev = self.allow_struct_lit;
                self.allow_struct_lit = false;
                let iter = self.parse_expr(0);
                self.allow_struct_lit = prev;
                let body = self.parse_block();
                let end = self.ast.stmt_span(body);
                self.skip_semis();
                return self.ast.push_stmt(
                    StmtKind::ForRange {
                        index_name,
                        value_name,
                        iter,
                        body,
                    },
                    start.merge(end),
                    SyntaxContext::ROOT,
                );
            }
        }

        let cond = if self.at(TokenKind::LBrace) {
            None
        } else {
            let prev = self.allow_struct_lit;
            self.allow_struct_lit = false;
            let c = self.parse_expr(0);
            self.allow_struct_lit = prev;
            Some(c)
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

    fn parse_defer_stmt(&mut self) -> StmtId {
        let start = self.bump_span(); // `defer`
        let expr = self.parse_expr(0);
        let end = self.ast.expr_span(expr);
        self.expect_stmt_end();
        self.ast
            .push_stmt(StmtKind::Defer { expr }, start.merge(end), SyntaxContext::ROOT)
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
            match self.peek() {
                TokenKind::LParen => {
                    lhs = self.parse_call(lhs);
                    continue;
                }
                TokenKind::Dot => {
                    lhs = self.parse_member(lhs);
                    continue;
                }
                TokenKind::LBracket => {
                    lhs = self.parse_bracket_postfix(lhs);
                    continue;
                }
                TokenKind::Question => {
                    let q_span = self.bump_span();
                    let span = self.ast.expr_span(lhs).merge(q_span);
                    lhs = self
                        .ast
                        .push_expr(ExprKind::Try(lhs), span, SyntaxContext::ROOT);
                    continue;
                }
                _ => {}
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

    fn classify_bracket_postfix(&self, lhs_can_be_generic: bool) -> BracketKind {
        let mut depth = 0usize;
        let mut i = self.pos;
        let mut has_colon = false;
        let mut has_comma = false;
        let mut elem_count = 0usize;
        while i < self.kinds.len() {
            match self.kinds[i] {
                TokenKind::LBracket | TokenKind::LParen => {
                    depth += 1;
                }
                TokenKind::RBracket | TokenKind::RParen => {
                    depth = depth.saturating_sub(1);
                    if depth == 0 {
                        let after = self.kinds.get(i + 1).copied().unwrap_or(TokenKind::Eof);
                        if has_colon {
                            return BracketKind::Slice;
                        }
                        if lhs_can_be_generic {
                            if self.allow_struct_lit && after == TokenKind::LBrace {
                                return BracketKind::GenericStructLit;
                            }
                            if has_comma || after == TokenKind::LParen {
                                return BracketKind::GenericInst;
                            }
                            let first = self.kinds.get(self.pos + 1).copied().unwrap_or(TokenKind::Eof);
                            let starts_with_type = matches!(
                                first,
                                TokenKind::LBracket | TokenKind::Map | TokenKind::SelfUpper
                            ) || matches!(first, TokenKind::Ident(s) if is_builtin_type_name(self.interner.resolve(s)));
                            if starts_with_type {
                                return BracketKind::GenericInst;
                            }
                            if after == TokenKind::Dot
                                && elem_count == 1
                                && let TokenKind::Ident(s) = first
                                && self.interner.resolve(s).starts_with(|c: char| c.is_ascii_uppercase())
                            {
                                return BracketKind::GenericInst;
                            }
                        }
                        return BracketKind::Index;
                    }
                }
                TokenKind::Colon if depth == 1 => {
                    has_colon = true;
                }
                TokenKind::Comma if depth == 1 => {
                    has_comma = true;
                }
                _ if depth == 1 => {
                    elem_count += 1;
                }
                _ => {}
            }
            i += 1;
        }
        BracketKind::Index
    }

    fn parse_bracket_postfix(&mut self, lhs: ExprId) -> ExprId {
        let start = self.ast.expr_span(lhs);
        let lhs_can_be_generic = matches!(
            self.ast.expr_kind(lhs),
            ExprKind::Ident(_) | ExprKind::Field { .. }
        );
        match self.classify_bracket_postfix(lhs_can_be_generic) {
            BracketKind::GenericStructLit => {
                let (type_args, _end) = self.parse_type_arg_list();
                match self.ast.expr_kind(lhs) {
                    ExprKind::Ident(sym) => self.parse_struct_lit(None, sym, start, type_args),
                    ExprKind::Field {
                        base,
                        field,
                        field_span,
                    } => {
                        if let ExprKind::Ident(pkg_sym) = self.ast.expr_kind(base) {
                            let pkg_span = self.ast.expr_span(base);
                            self.parse_struct_lit(
                                Some((pkg_sym, pkg_span)),
                                field,
                                field_span,
                                type_args,
                            )
                        } else {
                            self.parse_struct_lit(None, field, field_span, type_args)
                        }
                    }
                    _ => unreachable!(),
                }
            }
            BracketKind::GenericInst => {
                let (type_args, end) = self.parse_type_arg_list();
                self.ast.push_expr(
                    ExprKind::GenericInst {
                        base: lhs,
                        args: type_args,
                    },
                    start.merge(end),
                    SyntaxContext::ROOT,
                )
            }
            BracketKind::Slice => {
                self.bump_span(); // `[`
                let prev = self.allow_struct_lit;
                self.allow_struct_lit = true;
                let low = if self.at(TokenKind::Colon) {
                    None
                } else {
                    Some(self.parse_expr(0))
                };
                self.expect(TokenKind::Colon, "expected `:` in slice expression");
                let high = if self.at(TokenKind::RBracket) {
                    None
                } else {
                    Some(self.parse_expr(0))
                };
                self.allow_struct_lit = prev;
                let end = if self.at(TokenKind::RBracket) {
                    self.bump_span()
                } else {
                    let span = self.current_span();
                    self.diagnostics.push(
                        Diagnostic::error("expected `]` after slice bounds")
                            .with_code("E0111")
                            .with_label(span, "expected `]`"),
                    );
                    span
                };
                self.ast.push_expr(
                    ExprKind::Slice {
                        base: lhs,
                        low,
                        high,
                    },
                    start.merge(end),
                    SyntaxContext::ROOT,
                )
            }
            BracketKind::Index => {
                self.bump_span(); // `[`
                let prev = self.allow_struct_lit;
                self.allow_struct_lit = true;
                let index = self.parse_expr(0);
                self.allow_struct_lit = prev;
                let end = if self.at(TokenKind::RBracket) {
                    self.bump_span()
                } else {
                    let span = self.current_span();
                    self.diagnostics.push(
                        Diagnostic::error("expected `]` after index expression")
                            .with_code("E0111")
                            .with_label(span, "expected `]`"),
                    );
                    span
                };
                self.ast.push_expr(
                    ExprKind::Index { base: lhs, index },
                    start.merge(end),
                    SyntaxContext::ROOT,
                )
            }
        }
    }

    fn parse_type_arg_list(&mut self) -> (IdxRange<TypeId>, Span) {
        self.bump_span(); // `[`
        let mut args = Vec::new();
        while !self.at(TokenKind::RBracket) && !self.at(TokenKind::Eof) {
            args.push(self.parse_type());
            if !self.eat(TokenKind::Comma) {
                break;
            }
        }
        let end = if self.at(TokenKind::RBracket) {
            self.bump_span()
        } else {
            let span = self.current_span();
            self.diagnostics.push(
                Diagnostic::error("expected `]` after type arguments")
                    .with_code("E0111")
                    .with_label(span, "expected `]`"),
            );
            span
        };
        (self.ast.push_type_list(&args), end)
    }

    fn parse_prefix(&mut self) -> ExprId {
        match self.peek() {
            TokenKind::Int(val) => {
                let span = self.bump_span();
                self.ast
                    .push_expr(ExprKind::IntLit(val), span, SyntaxContext::ROOT)
            }
            TokenKind::Str(sym) => {
                let span = self.bump_span();
                self.ast
                    .push_expr(ExprKind::StrLit(sym), span, SyntaxContext::ROOT)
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
            TokenKind::SelfLower => {
                let span = self.bump_span();
                self.ast
                    .push_expr(ExprKind::SelfValue, span, SyntaxContext::ROOT)
            }
            TokenKind::LBracket if self.peek_nth(1) == TokenKind::RBracket => {
                self.parse_slice_lit()
            }
            TokenKind::Map => self.parse_map_lit(),
            TokenKind::Ident(sym)
                if self.interner.resolve(sym) == "make" && self.peek_nth(1) == TokenKind::LParen =>
            {
                self.parse_make_expr()
            }
            TokenKind::Ident(sym) => {
                let name_span = self.bump_span();
                if self.allow_struct_lit && self.at(TokenKind::LBrace) {
                    self.parse_struct_lit(None, sym, name_span, IdxRange::EMPTY)
                } else {
                    self.ast
                        .push_expr(ExprKind::Ident(sym), name_span, SyntaxContext::ROOT)
                }
            }
            TokenKind::Minus => self.parse_unary(UnaryOp::Neg),
            TokenKind::Bang => self.parse_unary(UnaryOp::Not),
            TokenKind::Amp => self.parse_unary(UnaryOp::AddrOf),
            TokenKind::Star => self.parse_unary(UnaryOp::Deref),
            TokenKind::LParen => self.parse_paren_or_tuple(),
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

    fn parse_slice_lit(&mut self) -> ExprId {
        let start = self.bump_span(); // `[`
        self.bump_span(); // `]`
        let elem_ty = self.parse_type();
        let lbrace = self.current_span();
        if !self.expect(TokenKind::LBrace, "expected `{` to start slice literal") {
            return self
                .ast
                .push_expr(ExprKind::Error, start.merge(lbrace), SyntaxContext::ROOT);
        }
        let prev = self.allow_struct_lit;
        self.allow_struct_lit = true;
        let mut elems = Vec::new();
        while !self.at(TokenKind::RBrace) && !self.at(TokenKind::Eof) {
            self.skip_semis();
            if self.at(TokenKind::RBrace) || self.at(TokenKind::Eof) {
                break;
            }
            elems.push(self.parse_expr(0));
            if !self.eat(TokenKind::Comma) {
                self.skip_semis();
                break;
            }
        }
        self.allow_struct_lit = prev;
        let end = if self.at(TokenKind::RBrace) {
            self.bump_span()
        } else {
            let eof = self.current_span();
            self.diagnostics.push(
                Diagnostic::error("unclosed slice literal")
                    .with_code("E0107")
                    .with_label(eof, "expected `}` to close slice literal")
                    .with_secondary_label(lbrace, "slice literal opened here"),
            );
            eof
        };
        let range = self.ast.push_expr_list(&elems);
        self.ast.push_expr(
            ExprKind::SliceLit {
                elem_ty,
                elems: range,
            },
            start.merge(end),
            SyntaxContext::ROOT,
        )
    }

    fn parse_map_lit(&mut self) -> ExprId {
        let start = self.bump_span(); // `map`
        self.expect(TokenKind::LBracket, "expected `[` after `map`");
        let key_ty = self.parse_type();
        self.expect(TokenKind::RBracket, "expected `]` after map key type");
        let val_ty = self.parse_type();
        let lbrace = self.current_span();
        if !self.expect(TokenKind::LBrace, "expected `{` to start map literal") {
            return self
                .ast
                .push_expr(ExprKind::Error, start.merge(lbrace), SyntaxContext::ROOT);
        }
        let prev = self.allow_struct_lit;
        self.allow_struct_lit = true;
        let mut entries = Vec::new();
        while !self.at(TokenKind::RBrace) && !self.at(TokenKind::Eof) {
            self.skip_semis();
            if self.at(TokenKind::RBrace) || self.at(TokenKind::Eof) {
                break;
            }
            let key = self.parse_expr(0);
            let kspan = self.ast.expr_span(key);
            self.expect(TokenKind::Colon, "expected `:` after map key");
            let value = self.parse_expr(0);
            let vspan = self.ast.expr_span(value);
            entries.push(
                self.ast
                    .push_map_entry(key, value, kspan.merge(vspan), SyntaxContext::ROOT),
            );
            if !self.eat(TokenKind::Comma) {
                self.skip_semis();
                break;
            }
        }
        self.allow_struct_lit = prev;
        let end = if self.at(TokenKind::RBrace) {
            self.bump_span()
        } else {
            let eof = self.current_span();
            self.diagnostics.push(
                Diagnostic::error("unclosed map literal")
                    .with_code("E0107")
                    .with_label(eof, "expected `}` to close map literal")
                    .with_secondary_label(lbrace, "map literal opened here"),
            );
            eof
        };
        let range = self.ast.push_map_entry_list(&entries);
        self.ast.push_expr(
            ExprKind::MapLit {
                key_ty,
                val_ty,
                entries: range,
            },
            start.merge(end),
            SyntaxContext::ROOT,
        )
    }

    fn parse_make_expr(&mut self) -> ExprId {
        let start = self.bump_span(); // `make`
        self.bump_span(); // `(`
        let prev = self.allow_struct_lit;
        self.allow_struct_lit = true;
        let ty = self.parse_type();
        let cap = if self.eat(TokenKind::Comma) {
            Some(self.parse_expr(0))
        } else {
            None
        };
        self.allow_struct_lit = prev;
        let end = if self.at(TokenKind::RParen) {
            self.bump_span()
        } else {
            let span = self.current_span();
            self.diagnostics.push(
                Diagnostic::error("expected `)` after `make` arguments")
                    .with_code("E0109")
                    .with_label(span, "expected `)`"),
            );
            span
        };
        self.ast.push_expr(
            ExprKind::Make { ty, cap },
            start.merge(end),
            SyntaxContext::ROOT,
        )
    }

    fn parse_unary(&mut self, op: UnaryOp) -> ExprId {
        let start = self.bump_span();
        let operand = self.parse_expr(11);
        let end = self.ast.expr_span(operand);
        self.ast.push_expr(
            ExprKind::Unary { op, operand },
            start.merge(end),
            SyntaxContext::ROOT,
        )
    }

    fn parse_paren_or_tuple(&mut self) -> ExprId {
        let start = self.bump_span(); // `(`
        let prev = self.allow_struct_lit;
        self.allow_struct_lit = true;

        if self.at(TokenKind::RParen) {
            let end = self.bump_span();
            self.allow_struct_lit = prev;
            let range = self.ast.push_expr_list(&[]);
            return self
                .ast
                .push_expr(ExprKind::Tuple(range), start.merge(end), SyntaxContext::ROOT);
        }

        let first = self.parse_expr(0);
        if self.eat(TokenKind::Comma) {
            let mut elems = vec![first];
            while !self.at(TokenKind::RParen) && !self.at(TokenKind::Eof) {
                elems.push(self.parse_expr(0));
                if !self.eat(TokenKind::Comma) {
                    break;
                }
            }
            self.allow_struct_lit = prev;
            let end = if self.at(TokenKind::RParen) {
                self.bump_span()
            } else {
                let span = self.current_span();
                self.diagnostics.push(
                    Diagnostic::error("expected `)` after tuple literal")
                        .with_code("E0111")
                        .with_label(span, "expected `)`"),
                );
                span
            };
            let range = self.ast.push_expr_list(&elems);
            self.ast
                .push_expr(ExprKind::Tuple(range), start.merge(end), SyntaxContext::ROOT)
        } else {
            self.allow_struct_lit = prev;
            self.expect(TokenKind::RParen, "expected `)` after parenthesized expression");
            first
        }
    }

    fn parse_struct_lit(
        &mut self,
        pkg: Option<(Symbol, Span)>,
        name: Symbol,
        name_span: Span,
        type_args: IdxRange<TypeId>,
    ) -> ExprId {
        let lbrace = self.bump_span(); // `{`
        let prev = self.allow_struct_lit;
        self.allow_struct_lit = true;

        let mut inits = Vec::new();
        while !self.at(TokenKind::RBrace) && !self.at(TokenKind::Eof) {
            self.skip_semis();
            if self.at(TokenKind::RBrace) || self.at(TokenKind::Eof) {
                break;
            }
            let (field_name, field_span) = match self.peek() {
                TokenKind::Ident(sym) => {
                    let span = self.bump_span();
                    (sym, span)
                }
                other => {
                    let span = self.current_span();
                    self.diagnostics.push(
                        Diagnostic::error(format!(
                            "expected field name in struct literal, found {}",
                            other.description()
                        ))
                        .with_code("E0118")
                        .with_label(span, "expected field name"),
                    );
                    self.recover_until(&[TokenKind::Comma, TokenKind::RBrace]);
                    let _ = self.eat(TokenKind::Comma);
                    continue;
                }
            };

            self.expect(TokenKind::Colon, "expected `:` after struct field name");
            let value = self.parse_expr(0);
            let val_span = self.ast.expr_span(value);
            let init_id = self.ast.push_field_init(
                field_name,
                field_span,
                value,
                field_span.merge(val_span),
                SyntaxContext::ROOT,
            );
            inits.push(init_id);

            if !self.eat(TokenKind::Comma) {
                self.skip_semis();
                break;
            }
        }

        self.allow_struct_lit = prev;
        let end = if self.at(TokenKind::RBrace) {
            self.bump_span()
        } else {
            let eof = self.current_span();
            self.diagnostics.push(
                Diagnostic::error("unclosed struct literal")
                    .with_code("E0107")
                    .with_label(eof, "expected `}` to close struct literal")
                    .with_secondary_label(lbrace, "struct literal opened here"),
            );
            eof
        };

        let start = pkg.map(|(_, s)| s).unwrap_or(name_span);
        let range = self.ast.push_field_init_list(&inits);
        self.ast.push_expr(
            ExprKind::StructLit {
                pkg,
                name,
                name_span,
                type_args,
                fields: range,
            },
            start.merge(end),
            SyntaxContext::ROOT,
        )
    }

    fn parse_member(&mut self, base: ExprId) -> ExprId {
        let base_span = self.ast.expr_span(base);
        self.bump_span(); // `.`

        match self.peek() {
            TokenKind::Ident(sym) => {
                let member_span = self.bump_span();
                if self.allow_struct_lit
                    && self.at(TokenKind::LBrace)
                    && let ExprKind::Ident(pkg_sym) = self.ast.expr_kind(base)
                {
                    return self.parse_struct_lit(
                        Some((pkg_sym, base_span)),
                        sym,
                        member_span,
                        IdxRange::EMPTY,
                    );
                }
                if self.at(TokenKind::LParen) {
                    let (args, rparen) = self.parse_arg_list();
                    self.ast.push_expr(
                        ExprKind::MethodCall {
                            receiver: base,
                            method: sym,
                            method_span: member_span,
                            args,
                        },
                        base_span.merge(rparen),
                        SyntaxContext::ROOT,
                    )
                } else {
                    self.ast.push_expr(
                        ExprKind::Field {
                            base,
                            field: sym,
                            field_span: member_span,
                        },
                        base_span.merge(member_span),
                        SyntaxContext::ROOT,
                    )
                }
            }
            TokenKind::Int(val) => {
                let idx_span = self.bump_span();
                let index = u32::try_from(val).unwrap_or(u32::MAX);
                self.ast.push_expr(
                    ExprKind::TupleIndex {
                        base,
                        index,
                        index_span: idx_span,
                    },
                    base_span.merge(idx_span),
                    SyntaxContext::ROOT,
                )
            }
            other => {
                let span = self.current_span();
                self.diagnostics.push(
                    Diagnostic::error(format!(
                        "expected field name or tuple index after `.`, found {}",
                        other.description()
                    ))
                    .with_code("E0119")
                    .with_label(span, "expected identifier or integer index"),
                );
                self.ast
                    .push_expr(ExprKind::Error, base_span.merge(span), SyntaxContext::ROOT)
            }
        }
    }

    fn parse_call(&mut self, callee: ExprId) -> ExprId {
        let start = self.ast.expr_span(callee);
        let (args, end) = self.parse_arg_list();
        self.ast.push_expr(
            ExprKind::Call { callee, args },
            start.merge(end),
            SyntaxContext::ROOT,
        )
    }

    fn parse_arg_list(&mut self) -> (IdxRange<ExprId>, Span) {
        self.bump_span(); // `(`
        let prev = self.allow_struct_lit;
        self.allow_struct_lit = true;

        let mut args = Vec::new();
        while !self.at(TokenKind::RParen) && !self.at(TokenKind::Eof) {
            args.push(self.parse_expr(0));
            if !self.eat(TokenKind::Comma) {
                break;
            }
        }
        self.allow_struct_lit = prev;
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
        (self.ast.push_expr_list(&args), end)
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
                Diagnostic::error(format!("{message}, found {}", self.peek().description()))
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BracketKind {
    Index,
    Slice,
    GenericInst,
    GenericStructLit,
}

fn is_builtin_type_name(name: &str) -> bool {
    matches!(
        name,
        "bool"
            | "int"
            | "uint"
            | "i8"
            | "i16"
            | "i32"
            | "i64"
            | "u8"
            | "byte"
            | "u16"
            | "u32"
            | "u64"
            | "f32"
            | "f64"
            | "string"
            | "Option"
            | "Result"
    )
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
