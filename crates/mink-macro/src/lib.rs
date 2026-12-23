//! Compile-time pure, hygienic, untyped AST macro expansion via Cranelift JIT.
//!
//! Runs between `mink-parser` and `mink-sema`:
//! 1. Compiles user `macro` definitions (and their reachable pure helpers) in an
//!    isolated `macro_mode` pass (`mink-sema -> mink-mono -> mink-mir -> Cranelift JIT`)
//!    with only pure heap/string/slice/map runtime helpers and the compile-time
//!    `ast_*` host API registered.
//! 2. Expands built-in `#[derive(Clone, Eq)]`, custom `#[derive_macro]` derives,
//!    top-level item macros, statement macros, and expression macros in a fixed-point
//!    loop with fresh [`SyntaxContext`] hygiene tokens per expansion.
//! 3. Strips compile-time-only macro definitions before handing the expanded AST to
//!    the normal semantic checker and AOT/JIT compiler.

mod clone_ast;
mod derive;
pub mod host;

use std::collections::HashMap;

use mink_ast::{Ast, DeclId, DeclKind, ExprId, ExprKind, IdxRange, StmtId, StmtKind, TypeKind};
use mink_codegen::JitProgram;
use mink_diagnostics::{Diagnostic, DiagnosticBag};
use mink_rt::MinkSlice;
use mink_span::{Interner, PkgId, SourceMap, Span, Symbol, SyntaxContext};
use mink_types::is_exported;

use crate::clone_ast::{build_macro_jit_ast, decl_uses_ast_type};
use crate::host::{HostNode, host_jit_symbols, report_macro_errors, with_host_state};

const MAX_EXPANSION_ROUNDS: usize = 64;

/// Summary statistics from compile-time macro expansion.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct ExpandStats {
    pub jit_macros: usize,
    pub expansions: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ParamShape {
    Fixed(usize),
    VariadicSlice,
}

#[derive(Debug, Clone)]
struct MacroDef {
    name: Symbol,
    name_span: Span,
    link_name: String,
    is_derive: bool,
    shape: ParamShape,
}

/// Expands all built-in derives, custom `#[derive_macro]` attributes, and `Macro!(...)`
/// invocations in `ast` in-place.
pub fn expand_macros(
    ast: &mut Ast,
    sources: &mut SourceMap,
    interner: &mut Interner,
    diagnostics: &mut DiagnosticBag,
) -> ExpandStats {
    if !has_macro_work(ast, interner) {
        return ExpandStats::default();
    }

    let pkg_count = ast.packages.len().max(1);
    let mut pkg_names: Vec<Symbol> = Vec::with_capacity(pkg_count);
    for p in &ast.packages {
        let sym = p
            .name
            .unwrap_or_else(|| interner.intern(p.import_path.rsplit('/').next().unwrap_or("main")));
        pkg_names.push(sym);
    }
    if pkg_names.is_empty() {
        pkg_names.push(ast.package_name.unwrap_or_else(|| interner.intern("main")));
    }

    let mut path_to_pkg: HashMap<String, PkgId> = HashMap::new();
    for p in &ast.packages {
        if !p.import_path.is_empty() {
            path_to_pkg.insert(p.import_path.clone(), p.id);
        }
    }
    let mut pkg_imports: Vec<HashMap<Symbol, PkgId>> = vec![HashMap::new(); pkg_count];
    for p in &ast.packages {
        for &imp_id in &p.imports {
            let path_str = interner.resolve(ast.imports.path()[imp_id.index()]);
            if let Some(&target) = path_to_pkg.get(path_str) {
                let alias = ast.imports.alias()[imp_id.index()]
                    .unwrap_or_else(|| pkg_names[target.index()]);
                pkg_imports[p.id.index()].insert(alias, target);
            }
        }
    }

    // Collect and validate all user-defined `macro` declarations.
    let mut macro_defs: HashMap<(PkgId, Symbol), MacroDef> = HashMap::new();
    for p_idx in 0..ast.packages.len() {
        let pkg_id = ast.packages[p_idx].id;
        let decls = ast.packages[p_idx].decls.clone();
        for did in decls {
            if let DeclKind::Macro {
                name,
                name_span,
                params,
                return_type,
                is_derive,
                ..
            } = ast.decl_kind(did)
            {
                let name_str = interner.resolve(name).to_owned();
                let Some(shape) = validate_macro_sig(
                    ast,
                    name_span,
                    &name_str,
                    params,
                    return_type,
                    is_derive,
                    interner,
                    diagnostics,
                ) else {
                    continue;
                };
                let link_name = if pkg_id == PkgId::ROOT {
                    name_str.clone()
                } else {
                    format!(
                        "{}__{name_str}",
                        interner.resolve(pkg_names[pkg_id.index()])
                    )
                };
                let def = MacroDef {
                    name,
                    name_span,
                    link_name,
                    is_derive,
                    shape,
                };
                if let Some(prev) = macro_defs.insert((pkg_id, name), def) {
                    diagnostics.push(
                        Diagnostic::error(format!("duplicate macro `{name_str}`"))
                            .with_code("E0271")
                            .with_label(name_span, "redefined here")
                            .with_secondary_label(prev.name_span, "first defined here"),
                    );
                }
            }
        }
    }

    if diagnostics.has_errors() {
        return ExpandStats::default();
    }

    // Compile all user macros once into an isolated pure Cranelift JIT sandbox.
    let jit_macros = macro_defs.len();
    let jit = if !macro_defs.is_empty() {
        match compile_macro_jit(ast, interner, diagnostics) {
            Some(j) => Some(j),
            None => return ExpandStats::default(),
        }
    } else {
        None
    };

    let mut expander = Expander {
        ast,
        sources,
        interner,
        diagnostics,
        pkg_names: &pkg_names,
        pkg_imports: &pkg_imports,
        macro_defs: &macro_defs,
        jit: jit.as_ref(),
        next_ctx: 1,
        total_expansions: 0,
    };

    for round in 0..MAX_EXPANSION_ROUNDS {
        let before = expander.total_expansions;
        expander.expand_round();
        if expander.diagnostics.has_errors() {
            break;
        }
        if expander.total_expansions == before {
            break;
        }
        if round + 1 == MAX_EXPANSION_ROUNDS {
            let span = expander.first_unexpanded_span().unwrap_or(Span::DUMMY);
            expander.diagnostics.push(
                Diagnostic::error(format!(
                    "macro expansion recursion limit ({MAX_EXPANSION_ROUNDS}) exceeded"
                ))
                .with_code("E0273")
                .with_label(span, "macro keeps expanding recursively"),
            );
        }
    }

    let total_expansions = expander.total_expansions;

    // Strip compile-time macro declarations and Ast-typed compile-time helper functions
    // so the final runtime sema/codegen pass only sees expanded runtime Mink code.
    for p_idx in 0..ast.packages.len() {
        let decls = std::mem::take(&mut ast.packages[p_idx].decls);
        let kept: Vec<DeclId> = decls
            .into_iter()
            .filter(|&did| {
                !matches!(ast.decl_kind(did), DeclKind::Macro { .. })
                    && !decl_uses_ast_type(ast, did, interner)
            })
            .collect();
        ast.packages[p_idx].decls = kept;
    }
    if let Some(root) = ast.packages.first() {
        ast.top_level = root.decls.clone();
    }

    ExpandStats {
        jit_macros,
        expansions: total_expansions,
    }
}

fn has_macro_work(ast: &Ast, interner: &Interner) -> bool {
    for p in &ast.packages {
        for &did in &p.decls {
            if matches!(
                ast.decl_kind(did),
                DeclKind::Macro { .. } | DeclKind::MacroCall { .. }
            ) {
                return true;
            }
            if !ast.decl_attrs(did).is_empty() {
                for &aid in ast.attr_slice(ast.decl_attrs(did)) {
                    if interner.resolve(ast.attrs.name()[aid.index()]) == "derive" {
                        return true;
                    }
                }
            }
        }
    }
    for &sk in ast.stmts.kind() {
        if matches!(sk, StmtKind::MacroCall { .. }) {
            return true;
        }
    }
    for &ek in ast.exprs.kind() {
        if matches!(ek, ExprKind::MacroCall { .. }) {
            return true;
        }
    }
    false
}

#[allow(clippy::too_many_arguments)]
fn validate_macro_sig(
    ast: &Ast,
    name_span: Span,
    name: &str,
    params: IdxRange<mink_ast::ParamId>,
    return_type: Option<mink_ast::TypeId>,
    is_derive: bool,
    interner: &Interner,
    diagnostics: &mut DiagnosticBag,
) -> Option<ParamShape> {
    let ret_ok = return_type.is_some_and(
        |rt| matches!(ast.type_kind(rt), TypeKind::Named(s) if interner.resolve(s) == "Ast"),
    );
    if !ret_ok {
        diagnostics.push(
            Diagnostic::error(format!("macro `{name}` must declare return type `Ast`"))
                .with_code("E0271")
                .with_label(name_span, "expected `-> Ast` (i.e. `macro Name(...) Ast`)"),
        );
        return None;
    }

    let pslice = ast.param_slice(params);
    if pslice.len() == 1 {
        let pty = ast.params.ty()[pslice[0].index()];
        if let TypeKind::Slice(elem) = ast.type_kind(pty)
            && let TypeKind::Named(esym) = ast.type_kind(elem)
            && interner.resolve(esym) == "Ast"
        {
            if is_derive {
                diagnostics.push(
                    Diagnostic::error(format!(
                        "`#[derive_macro]` `{name}` must take a single `Ast` item parameter, not `[]Ast`"
                    ))
                    .with_code("E0271")
                    .with_label(ast.type_span(pty), "expected `Ast`"),
                );
                return None;
            }
            return Some(ParamShape::VariadicSlice);
        }
    }

    if is_derive && pslice.len() != 1 {
        diagnostics.push(
            Diagnostic::error(format!(
                "`#[derive_macro]` `{name}` must take exactly 1 `Ast` parameter, found {}",
                pslice.len()
            ))
            .with_code("E0271")
            .with_label(name_span, "expected `macro Name(item Ast) Ast`"),
        );
        return None;
    }

    if pslice.len() > 8 {
        diagnostics.push(
            Diagnostic::error(format!(
                "macro `{name}` has too many fixed parameters ({}; max 8, or use `args []Ast`)",
                pslice.len()
            ))
            .with_code("E0271")
            .with_label(name_span, "use `args []Ast` for variadic macros"),
        );
        return None;
    }

    for &pid in pslice {
        let pty = ast.params.ty()[pid.index()];
        let is_ast =
            matches!(ast.type_kind(pty), TypeKind::Named(s) if interner.resolve(s) == "Ast");
        if !is_ast {
            let got = ast.format_type(pty, interner);
            diagnostics.push(
                Diagnostic::error(format!(
                    "macro `{name}` parameters must have type `Ast` or `[]Ast`, found `{got}`"
                ))
                .with_code("E0271")
                .with_label(ast.type_span(pty), "expected `Ast`"),
            );
            return None;
        }
    }

    Some(ParamShape::Fixed(pslice.len()))
}

fn compile_macro_jit(
    ast: &Ast,
    interner: &mut Interner,
    diagnostics: &mut DiagnosticBag,
) -> Option<JitProgram> {
    let jit_ast = build_macro_jit_ast(ast);
    let mut typed = mink_sema::check_package_with_mode(&jit_ast, interner, diagnostics, true);
    if diagnostics.has_errors() {
        return None;
    }
    let plan = mink_mono::monomorphize(&jit_ast, &mut typed, interner);
    let mut mir = mink_mir::lower_package(&jit_ast, &typed, &plan, interner);
    let symbols = host_jit_symbols();
    JitProgram::compile_with_symbols(&mut mir, &symbols, diagnostics)
}

struct Expander<'a> {
    ast: &'a mut Ast,
    sources: &'a mut SourceMap,
    interner: &'a mut Interner,
    diagnostics: &'a mut DiagnosticBag,
    pkg_names: &'a [Symbol],
    pkg_imports: &'a [HashMap<Symbol, PkgId>],
    macro_defs: &'a HashMap<(PkgId, Symbol), MacroDef>,
    jit: Option<&'a JitProgram>,
    next_ctx: u32,
    total_expansions: usize,
}

impl<'a> Expander<'a> {
    fn fresh_ctx(&mut self) -> SyntaxContext {
        let ctx = SyntaxContext(self.next_ctx);
        self.next_ctx += 1;
        ctx
    }

    fn resolve_macro(
        &mut self,
        from_pkg: PkgId,
        pkg_alias: Option<(Symbol, Span)>,
        name: Symbol,
        name_span: Span,
    ) -> Option<MacroDef> {
        let target_pkg = if let Some((alias, alias_span)) = pkg_alias {
            match self.pkg_imports[from_pkg.index()].get(&alias).copied() {
                Some(p) => p,
                None => {
                    let alias_s = self.interner.resolve(alias);
                    self.diagnostics.push(
                        Diagnostic::error(format!("cannot find imported package `{alias_s}`"))
                            .with_code("E0260")
                            .with_label(alias_span, "unknown package alias"),
                    );
                    return None;
                }
            }
        } else {
            from_pkg
        };

        let Some(def) = self.macro_defs.get(&(target_pkg, name)).cloned() else {
            let mname = self.interner.resolve(name);
            self.diagnostics.push(
                Diagnostic::error(format!("cannot find macro `{mname}!` in this scope"))
                    .with_code("E0270")
                    .with_label(name_span, "unknown macro"),
            );
            return None;
        };

        if from_pkg != target_pkg {
            let mname = self.interner.resolve(name);
            if !is_exported(mname) {
                let pkg_s = self.interner.resolve(self.pkg_names[target_pkg.index()]);
                self.diagnostics.push(
                    Diagnostic::error(format!("macro `{mname}` is private to package `{pkg_s}`"))
                        .with_code("E0261")
                        .with_label(
                            name_span,
                            "unexported item cannot be accessed from another package",
                        )
                        .with_help("in Mink, exported symbols begin with an uppercase letter"),
                );
                return None;
            }
        }

        Some(def)
    }

    fn expand_round(&mut self) {
        let pkg_count = self.ast.packages.len();
        for p_idx in 0..pkg_count {
            let pkg_id = self.ast.packages[p_idx].id;
            let orig_decls = self.ast.packages[p_idx].decls.clone();
            let mut new_decls = Vec::with_capacity(orig_decls.len());

            for did in orig_decls {
                if self.diagnostics.has_errors() {
                    new_decls.push(did);
                    continue;
                }

                // 1. Expand top-level `MacroCall` declarations.
                if let DeclKind::MacroCall {
                    pkg,
                    name,
                    name_span,
                    args,
                } = self.ast.decl_kind(did)
                {
                    let call_span = self.ast.decl_span(did);
                    let call_ctx = self.ast.decl_context(did);
                    let arg_ids = self.ast.expr_slice(args).to_vec();
                    if let Some(generated) = self.expand_decl_macro(
                        pkg_id, pkg, name, name_span, call_span, call_ctx, &arg_ids,
                    ) {
                        new_decls.extend(generated);
                        self.total_expansions += 1;
                    }
                    continue;
                }

                new_decls.push(did);

                // 2. Expand `#[derive(...)]` attributes on this declaration.
                let attrs = self.ast.decl_attrs(did);
                if !attrs.is_empty() && !matches!(self.ast.decl_kind(did), DeclKind::Macro { .. }) {
                    let attr_ids = self.ast.attr_slice(attrs).to_vec();
                    let mut had_derive = false;
                    for aid in attr_ids {
                        let aname = self
                            .interner
                            .resolve(self.ast.attrs.name()[aid.index()])
                            .to_owned();
                        if aname != "derive" {
                            continue;
                        }
                        had_derive = true;
                        let attr_span = self.ast.attrs.span()[aid.index()];
                        let arg_ids = self
                            .ast
                            .attr_arg_slice(self.ast.attrs.args()[aid.index()])
                            .to_vec();
                        for arg_id in arg_ids {
                            let dpkg = self.ast.attr_args.pkg()[arg_id.index()];
                            let dname_sym = self.ast.attr_args.name()[arg_id.index()];
                            let dname_span = self.ast.attr_args.name_span()[arg_id.index()];
                            let dname = self.interner.resolve(dname_sym).to_owned();

                            // Built-in `#[derive(Clone)]` / `#[derive(Eq)]` when unqualified and not shadowed.
                            if dpkg.is_none()
                                && matches!(dname.as_str(), "Clone" | "Eq")
                                && !self.macro_defs.contains_key(&(pkg_id, dname_sym))
                            {
                                let ctx = self.fresh_ctx();
                                if let Some(gen_decls) = derive::expand_builtin_derive(
                                    &dname,
                                    did,
                                    attr_span,
                                    ctx,
                                    self.ast,
                                    self.sources,
                                    self.interner,
                                    self.diagnostics,
                                ) {
                                    new_decls.extend(gen_decls);
                                    self.total_expansions += 1;
                                }
                                continue;
                            }

                            // Custom JIT-compiled `#[derive_macro]`.
                            if let Some(gen_decls) = self.expand_custom_derive(
                                pkg_id, did, dpkg, dname_sym, dname_span, attr_span,
                            ) {
                                new_decls.extend(gen_decls);
                                self.total_expansions += 1;
                            }
                        }
                    }
                    if had_derive {
                        // Clear attributes once derives have expanded so subsequent rounds skip them.
                        self.ast.decls.attrs_mut()[did.index()] = IdxRange::EMPTY;
                    }
                }
            }

            self.ast.packages[p_idx].decls = new_decls;

            // 3. Expand statement and expression macro calls inside all function and impl bodies.
            let cur_decls = self.ast.packages[p_idx].decls.clone();
            for did in cur_decls {
                match self.ast.decl_kind(did) {
                    DeclKind::Func { body: Some(b), .. } => {
                        self.expand_stmt(pkg_id, b);
                    }
                    DeclKind::Impl { methods, .. } => {
                        let mids = self.ast.decl_slice(methods).to_vec();
                        for mid in mids {
                            if let DeclKind::Func { body: Some(b), .. } = self.ast.decl_kind(mid) {
                                self.expand_stmt(pkg_id, b);
                            }
                        }
                    }
                    DeclKind::Const { value, .. } => {
                        self.expand_expr(pkg_id, value);
                    }
                    _ => {}
                }
            }
        }
    }

    fn invoke_macro_jit(
        &mut self,
        def: &MacroDef,
        call_span: Span,
        call_ctx: SyntaxContext,
        initial_nodes: Vec<HostNode>,
        arg_handles: &[i64],
    ) -> Option<HostNode> {
        let jit = self.jit?;
        let exp_ctx = self.fresh_ctx();

        let (result_handle, nodes, errors) = with_host_state(
            self.ast,
            self.interner,
            self.sources,
            self.diagnostics,
            call_span,
            call_ctx,
            exp_ctx,
            initial_nodes,
            || match def.shape {
                ParamShape::Fixed(_) => jit.call_i64_args(&def.link_name, arg_handles),
                ParamShape::VariadicSlice => {
                    let mut buf: Vec<i64> = arg_handles.to_vec();
                    let slice = MinkSlice {
                        ptr: if buf.is_empty() {
                            std::ptr::null_mut()
                        } else {
                            buf.as_mut_ptr() as *mut u8
                        },
                        len: buf.len() as i64,
                        cap: buf.capacity() as i64,
                    };
                    jit.call_i64_slice_1(&def.link_name, &slice)
                }
            },
        );

        if !errors.is_empty() {
            report_macro_errors(errors, call_span, self.diagnostics);
            return None;
        }
        if self.diagnostics.has_errors() {
            return None;
        }
        if result_handle <= 0 || (result_handle as usize) > nodes.len() {
            let mname = self.interner.resolve(def.name);
            self.diagnostics.push(
                Diagnostic::error(format!("macro `{mname}!` returned an invalid `Ast` handle"))
                    .with_code("E0272")
                    .with_label(call_span, "macro failed to produce a valid AST node"),
            );
            return None;
        }
        Some(nodes[(result_handle - 1) as usize].clone())
    }

    fn check_arity(&mut self, def: &MacroDef, got: usize, call_span: Span) -> bool {
        match def.shape {
            ParamShape::Fixed(expected) if got != expected => {
                let mname = self.interner.resolve(def.name);
                self.diagnostics.push(
                    Diagnostic::error(format!(
                        "macro `{mname}!` expects {expected} argument(s), found {got}"
                    ))
                    .with_code("E0271")
                    .with_label(call_span, format!("expected {expected} argument(s)")),
                );
                false
            }
            _ => true,
        }
    }

    fn expand_custom_derive(
        &mut self,
        from_pkg: PkgId,
        item_decl: DeclId,
        pkg_alias: Option<(Symbol, Span)>,
        name: Symbol,
        name_span: Span,
        attr_span: Span,
    ) -> Option<Vec<DeclId>> {
        if !matches!(
            self.ast.decl_kind(item_decl),
            DeclKind::Struct { .. } | DeclKind::Enum { .. }
        ) {
            let dname = self.interner.resolve(name);
            self.diagnostics.push(
                Diagnostic::error(format!(
                    "`#[derive({dname})]` can only be applied to a `struct` or `enum`"
                ))
                .with_code("E0275")
                .with_label(attr_span, "expected `struct` or `enum` declaration"),
            );
            return None;
        }

        let def = self.resolve_macro(from_pkg, pkg_alias, name, name_span)?;
        if !def.is_derive {
            let dname = self.interner.resolve(name);
            self.diagnostics.push(
                Diagnostic::error(format!(
                    "macro `{dname}` is not marked with `#[derive_macro]`"
                ))
                .with_code("E0275")
                .with_label(name_span, "cannot be used in `#[derive(...)]`")
                .with_secondary_label(
                    def.name_span,
                    "macro defined here without `#[derive_macro]`",
                ),
            );
            return None;
        }

        let call_ctx = self.ast.decl_context(item_decl);
        let node = self.invoke_macro_jit(
            &def,
            attr_span,
            call_ctx,
            vec![HostNode::Decl(item_decl)],
            &[1],
        )?;
        match node {
            HostNode::Decls(decls) => Some(decls),
            HostNode::Decl(d) => Some(vec![d]),
            _ => {
                let dname = self.interner.resolve(name);
                self.diagnostics.push(
                    Diagnostic::error(format!(
                        "derive macro `{dname}` must return declarations via `ast_parse_decls`"
                    ))
                    .with_code("E0272")
                    .with_label(attr_span, "expected declarations AST"),
                );
                None
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn expand_decl_macro(
        &mut self,
        from_pkg: PkgId,
        pkg_alias: Option<(Symbol, Span)>,
        name: Symbol,
        name_span: Span,
        call_span: Span,
        call_ctx: SyntaxContext,
        args: &[ExprId],
    ) -> Option<Vec<DeclId>> {
        let def = self.resolve_macro(from_pkg, pkg_alias, name, name_span)?;
        if !self.check_arity(&def, args.len(), call_span) {
            return None;
        }
        let initial: Vec<HostNode> = args.iter().map(|&e| HostNode::Expr(e)).collect();
        let handles: Vec<i64> = (1..=args.len() as i64).collect();
        let node = self.invoke_macro_jit(&def, call_span, call_ctx, initial, &handles)?;
        match node {
            HostNode::Decls(decls) => Some(decls),
            HostNode::Decl(d) => Some(vec![d]),
            _ => {
                let mname = self.interner.resolve(name);
                self.diagnostics.push(
                    Diagnostic::error(format!(
                        "top-level macro `{mname}!` must return declarations via `ast_parse_decls`"
                    ))
                    .with_code("E0272")
                    .with_label(call_span, "expected declarations AST"),
                );
                None
            }
        }
    }

    fn expand_stmt(&mut self, pkg_id: PkgId, stmt_id: StmtId) {
        match self.ast.stmt_kind(stmt_id) {
            StmtKind::MacroCall {
                pkg,
                name,
                name_span,
                args,
            } => {
                let call_span = self.ast.stmt_span(stmt_id);
                let call_ctx = self.ast.stmt_context(stmt_id);
                let arg_ids = self.ast.expr_slice(args).to_vec();
                let Some(def) = self.resolve_macro(pkg_id, pkg, name, name_span) else {
                    return;
                };
                if !self.check_arity(&def, arg_ids.len(), call_span) {
                    return;
                }
                let initial: Vec<HostNode> = arg_ids.iter().map(|&e| HostNode::Expr(e)).collect();
                let handles: Vec<i64> = (1..=arg_ids.len() as i64).collect();
                let Some(node) =
                    self.invoke_macro_jit(&def, call_span, call_ctx, initial, &handles)
                else {
                    return;
                };
                match node {
                    HostNode::Stmt(new_sid) => {
                        let k = self.ast.stmt_kind(new_sid);
                        let sp = self.ast.stmt_span(new_sid);
                        let cx = self.ast.stmt_context(new_sid);
                        self.ast.stmts.kind_mut()[stmt_id.index()] = k;
                        self.ast.stmts.span_mut()[stmt_id.index()] = sp;
                        self.ast.stmts.context_mut()[stmt_id.index()] = cx;
                        self.total_expansions += 1;
                    }
                    HostNode::Expr(new_eid) => {
                        let sp = self.ast.expr_span(new_eid);
                        let cx = self.ast.expr_context(new_eid);
                        self.ast.stmts.kind_mut()[stmt_id.index()] = StmtKind::Expr(new_eid);
                        self.ast.stmts.span_mut()[stmt_id.index()] = sp;
                        self.ast.stmts.context_mut()[stmt_id.index()] = cx;
                        self.total_expansions += 1;
                    }
                    _ => {
                        let mname = self.interner.resolve(name);
                        self.diagnostics.push(
                            Diagnostic::error(format!(
                                "statement macro `{mname}!` must return a statement or expression AST"
                            ))
                            .with_code("E0272")
                            .with_label(call_span, "expected statement AST"),
                        );
                    }
                }
            }
            StmtKind::Block(range) => {
                let sids = self.ast.stmt_slice(range).to_vec();
                for s in sids {
                    self.expand_stmt(pkg_id, s);
                }
            }
            StmtKind::ShortVarDecl { init, .. } => self.expand_expr(pkg_id, init),
            StmtKind::VarDecl { init, .. } => {
                if let Some(e) = init {
                    self.expand_expr(pkg_id, e);
                }
            }
            StmtKind::Const { value, .. } => self.expand_expr(pkg_id, value),
            StmtKind::Assign { target, value } | StmtKind::CompoundAssign { target, value, .. } => {
                self.expand_expr(pkg_id, target);
                self.expand_expr(pkg_id, value);
            }
            StmtKind::Expr(e) | StmtKind::Defer { expr: e } | StmtKind::Go { expr: e } => {
                self.expand_expr(pkg_id, e)
            }
            StmtKind::Send { chan, value } => {
                self.expand_expr(pkg_id, chan);
                self.expand_expr(pkg_id, value);
            }
            StmtKind::Select { arms } => {
                let arm_ids: Vec<_> = self.ast.select_arm_slice(arms).to_vec();
                for aid in arm_ids {
                    match self.ast.select_arms.kind()[aid.index()] {
                        mink_ast::SelectArmKind::Recv { chan, .. } => {
                            self.expand_expr(pkg_id, chan);
                        }
                        mink_ast::SelectArmKind::Send { chan, value } => {
                            self.expand_expr(pkg_id, chan);
                            self.expand_expr(pkg_id, value);
                        }
                        mink_ast::SelectArmKind::Default => {}
                    }
                    let body = self.ast.select_arms.body()[aid.index()];
                    self.expand_stmt(pkg_id, body);
                }
            }
            StmtKind::If {
                cond,
                then_block,
                else_branch,
            } => {
                self.expand_expr(pkg_id, cond);
                self.expand_stmt(pkg_id, then_block);
                if let Some(eb) = else_branch {
                    self.expand_stmt(pkg_id, eb);
                }
            }
            StmtKind::Match { scrutinee, arms } => {
                self.expand_expr(pkg_id, scrutinee);
                let arm_ids = self.ast.match_arm_slice(arms).to_vec();
                for aid in arm_ids {
                    let body = self.ast.match_arms.body()[aid.index()];
                    self.expand_stmt(pkg_id, body);
                }
            }
            StmtKind::For {
                init,
                cond,
                post,
                body,
            } => {
                if let Some(i) = init {
                    self.expand_stmt(pkg_id, i);
                }
                if let Some(c) = cond {
                    self.expand_expr(pkg_id, c);
                }
                if let Some(p) = post {
                    self.expand_stmt(pkg_id, p);
                }
                self.expand_stmt(pkg_id, body);
            }
            StmtKind::ForRange { iter, body, .. } => {
                self.expand_expr(pkg_id, iter);
                self.expand_stmt(pkg_id, body);
            }
            StmtKind::Return(expr) => {
                if let Some(e) = expr {
                    self.expand_expr(pkg_id, e);
                }
            }
            StmtKind::Break | StmtKind::Continue | StmtKind::Error => {}
        }
    }

    fn expand_expr(&mut self, pkg_id: PkgId, expr_id: ExprId) {
        match self.ast.expr_kind(expr_id) {
            ExprKind::MacroCall {
                pkg,
                name,
                name_span,
                args,
            } => {
                let call_span = self.ast.expr_span(expr_id);
                let call_ctx = self.ast.expr_context(expr_id);
                let arg_ids = self.ast.expr_slice(args).to_vec();
                let Some(def) = self.resolve_macro(pkg_id, pkg, name, name_span) else {
                    return;
                };
                if !self.check_arity(&def, arg_ids.len(), call_span) {
                    return;
                }
                let initial: Vec<HostNode> = arg_ids.iter().map(|&e| HostNode::Expr(e)).collect();
                let handles: Vec<i64> = (1..=arg_ids.len() as i64).collect();
                let Some(node) =
                    self.invoke_macro_jit(&def, call_span, call_ctx, initial, &handles)
                else {
                    return;
                };
                match node {
                    HostNode::Expr(new_eid) => {
                        let k = self.ast.expr_kind(new_eid);
                        let sp = self.ast.expr_span(new_eid);
                        let cx = self.ast.expr_context(new_eid);
                        self.ast.exprs.kind_mut()[expr_id.index()] = k;
                        self.ast.exprs.span_mut()[expr_id.index()] = sp;
                        self.ast.exprs.context_mut()[expr_id.index()] = cx;
                        self.total_expansions += 1;
                    }
                    _ => {
                        let mname = self.interner.resolve(name);
                        self.diagnostics.push(
                            Diagnostic::error(format!(
                                "expression macro `{mname}!` must return an expression AST via `ast_parse_expr`"
                            ))
                            .with_code("E0272")
                            .with_label(call_span, "expected expression AST"),
                        );
                    }
                }
            }
            ExprKind::GenericInst { base, .. }
            | ExprKind::Field { base, .. }
            | ExprKind::TupleIndex { base, .. }
            | ExprKind::Unary { operand: base, .. }
            | ExprKind::Recv(base)
            | ExprKind::Try(base) => self.expand_expr(pkg_id, base),
            ExprKind::Tuple(range) | ExprKind::SliceLit { elems: range, .. } => {
                let ids = self.ast.expr_slice(range).to_vec();
                for e in ids {
                    self.expand_expr(pkg_id, e);
                }
            }
            ExprKind::StructLit { fields, .. } => {
                let fids = self.ast.field_init_slice(fields).to_vec();
                for fid in fids {
                    let val = self.ast.field_inits.value()[fid.index()];
                    self.expand_expr(pkg_id, val);
                }
            }
            ExprKind::MapLit { entries, .. } => {
                let eids = self.ast.map_entry_slice(entries).to_vec();
                for eid in eids {
                    let k = self.ast.map_entries.key()[eid.index()];
                    let v = self.ast.map_entries.value()[eid.index()];
                    self.expand_expr(pkg_id, k);
                    self.expand_expr(pkg_id, v);
                }
            }
            ExprKind::Make { cap, .. } => {
                if let Some(c) = cap {
                    self.expand_expr(pkg_id, c);
                }
            }
            ExprKind::Index { base, index } => {
                self.expand_expr(pkg_id, base);
                self.expand_expr(pkg_id, index);
            }
            ExprKind::Slice { base, low, high } => {
                self.expand_expr(pkg_id, base);
                if let Some(l) = low {
                    self.expand_expr(pkg_id, l);
                }
                if let Some(h) = high {
                    self.expand_expr(pkg_id, h);
                }
            }
            ExprKind::MethodCall { receiver, args, .. } => {
                self.expand_expr(pkg_id, receiver);
                let aids = self.ast.expr_slice(args).to_vec();
                for a in aids {
                    self.expand_expr(pkg_id, a);
                }
            }
            ExprKind::Binary { lhs, rhs, .. } => {
                self.expand_expr(pkg_id, lhs);
                self.expand_expr(pkg_id, rhs);
            }
            ExprKind::Call { callee, args } => {
                self.expand_expr(pkg_id, callee);
                let aids = self.ast.expr_slice(args).to_vec();
                for a in aids {
                    self.expand_expr(pkg_id, a);
                }
            }
            ExprKind::Closure { body, .. } => {
                self.expand_stmt(pkg_id, body);
            }
            ExprKind::IntLit(_)
            | ExprKind::FloatLit(_)
            | ExprKind::BoolLit(_)
            | ExprKind::StrLit(_)
            | ExprKind::Ident(_)
            | ExprKind::SelfValue
            | ExprKind::Error => {}
        }
    }

    fn first_unexpanded_span(&self) -> Option<Span> {
        for p in &self.ast.packages {
            for &did in &p.decls {
                if matches!(self.ast.decl_kind(did), DeclKind::MacroCall { .. }) {
                    return Some(self.ast.decl_span(did));
                }
            }
        }
        for i in 0..self.ast.stmts.len() {
            if matches!(self.ast.stmts.kind()[i], StmtKind::MacroCall { .. }) {
                return Some(self.ast.stmts.span()[i]);
            }
        }
        for i in 0..self.ast.exprs.len() {
            if matches!(self.ast.exprs.kind()[i], ExprKind::MacroCall { .. }) {
                return Some(self.ast.exprs.span()[i]);
            }
        }
        None
    }
}
