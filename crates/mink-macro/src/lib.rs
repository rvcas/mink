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
mod ct_graph;
mod ct_peel;
mod ct_solver;
mod decl_spans;
mod derive;
pub mod host;

use std::collections::HashMap;

use mink_ast::{
    Ast, AttrId, AttrKind, DeclId, DeclKind, ExprId, ExprKind, IdxRange, MacroKind, PatternId,
    PatternKind, StmtId, StmtKind, TypeKind,
};
use mink_codegen::JitProgram;
use mink_diagnostics::{Diagnostic, DiagnosticBag};
use mink_span::{FileId, Interner, PkgId, SourceMap, Span, Symbol, SyntaxContext};
use mink_types::is_exported;

use crate::clone_ast::{build_macro_jit_ast, strip_compile_time_decls, strip_macro_decls_only};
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
    /// `0..=8` scalar `Ast` params (`FuncLike` fixed-arity, `Derive` `Fixed(1)`, 1-arg `Attr` `Fixed(1)`).
    Fixed(usize),
    /// `macro Name(args []Ast) Ast` (`FuncLike` variadic).
    VariadicSlice,
    /// `#[attr_macro] macro Name(args []Ast, item Ast) Ast` (2-arg attribute macro).
    AttrArgsAndItem,
}

#[derive(Debug, Clone)]
struct MacroDef {
    def_pkg: PkgId,
    name: Symbol,
    name_span: Span,
    link_name: String,
    kind: MacroKind,
    shape: ParamShape,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum InvokeContext {
    FuncLike,
    Derive,
    Attr,
}

/// Expands all built-in derives, custom `#[derive_macro]` attributes, custom `#[attr_macro]`
/// attributes, and `Macro!(...)` invocations in `ast` in-place.
pub fn expand_macros(
    ast: &mut Ast,
    sources: &mut SourceMap,
    interner: &mut Interner,
    diagnostics: &mut DiagnosticBag,
) -> ExpandStats {
    let work = classify_macro_work(ast, interner);
    if !work.any_macros && !work.any_non_builtin_uses && !work.any_builtin_derives {
        return ExpandStats::default();
    }

    // Zero-cost fast path: only `std/*` packages define macros and nothing in the
    // compilation unit invokes any macro, custom derive, attribute, or built-in derive.
    if !work.has_user_macros && !work.any_non_builtin_uses && !work.any_builtin_derives {
        strip_macro_decls_only(ast);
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
    let mut file_imports: HashMap<FileId, HashMap<Symbol, PkgId>> = HashMap::new();
    for p in &ast.packages {
        for &imp_id in &p.imports {
            let file = ast.imports.span()[imp_id.index()].file;
            let path_str = interner.resolve(ast.imports.path()[imp_id.index()]);
            if let Some(&target) = path_to_pkg.get(path_str) {
                let alias = ast.imports.alias()[imp_id.index()]
                    .unwrap_or_else(|| pkg_names[target.index()]);
                file_imports
                    .entry(file)
                    .or_default()
                    .entry(alias)
                    .or_insert(target);
            }
        }
    }

    // Collect and validate all `macro` declarations (only compile JIT if user macros
    // exist OR non-builtin macro/derive/attribute invocations actually need them).
    let needs_jit = work.has_user_macros || work.any_non_builtin_uses;
    let mut macro_defs: HashMap<(PkgId, Symbol), MacroDef> = HashMap::new();
    if needs_jit {
        for p_idx in 0..ast.packages.len() {
            let pkg_id = ast.packages[p_idx].id;
            let decls = ast.packages[p_idx].decls.clone();
            for did in decls {
                if let DeclKind::Macro {
                    name,
                    name_span,
                    params,
                    return_type,
                    kind,
                    ..
                } = ast.decl_kind(did)
                {
                    let name_str = interner.resolve(name).to_owned();
                    if !validate_macro_decl_attrs(ast, did, &name_str, interner, diagnostics) {
                        continue;
                    }
                    let Some(shape) = validate_macro_sig(
                        ast,
                        name_span,
                        &name_str,
                        params,
                        return_type,
                        kind,
                        interner,
                        diagnostics,
                    ) else {
                        continue;
                    };
                    let link_name = mink_types::qualify_link_name(
                        pkg_id,
                        &ast.packages[p_idx].import_path,
                        &name_str,
                    );
                    let def = MacroDef {
                        def_pkg: pkg_id,
                        name,
                        name_span,
                        link_name,
                        kind,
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
    }

    if diagnostics.has_errors() {
        return ExpandStats::default();
    }

    // Compile all macros once into an isolated pure Cranelift JIT sandbox.
    let jit_macros = macro_defs.len();
    let jit = if !macro_defs.is_empty() {
        match compile_macro_jit(ast, sources, interner, diagnostics) {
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
        file_imports: &file_imports,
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
        if round + 1 == MAX_EXPANSION_ROUNDS
            && let Some(span) = expander.first_unexpanded_span()
        {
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
    let had_errors = expander.diagnostics.has_errors();

    // Strip compile-time macro declarations and Ast-typed compile-time helper declarations
    // only when user-defined macros exist in the compilation unit (Tier 1 fast path:
    // built-in `#[derive]`-only and `std/*`-only files strip `DeclKind::Macro` directly
    // and preserve `E0276` on stray user code).
    if work.has_user_macros {
        if had_errors {
            strip_macro_decls_only(ast);
        } else {
            strip_compile_time_decls(ast, interner);
        }
    } else if work.any_macros {
        strip_macro_decls_only(ast);
    } else if let Some(root) = ast.packages.first() {
        ast.top_level = root.decls.clone();
    }

    ExpandStats {
        jit_macros,
        expansions: total_expansions,
    }
}

fn is_ffi_attr(ast: &Ast, aid: AttrId, interner: &Interner) -> bool {
    if ast.attrs.pkg()[aid.index()].is_some() {
        return false;
    }
    let name = interner.resolve(ast.attrs.name()[aid.index()]);
    matches!(name, "link" | "link_name")
        || (name == "test" && matches!(ast.attrs.kind()[aid.index()], mink_ast::AttrKind::Marker))
}

#[derive(Default)]
struct MacroWorkSummary {
    any_macros: bool,
    has_user_macros: bool,
    any_non_builtin_uses: bool,
    any_builtin_derives: bool,
}

fn classify_macro_work(ast: &Ast, interner: &Interner) -> MacroWorkSummary {
    let mut work = MacroWorkSummary::default();
    for p in &ast.packages {
        let is_std = p.import_path.starts_with("std/");
        for &did in &p.decls {
            match ast.decl_kind(did) {
                DeclKind::Macro { .. } => {
                    work.any_macros = true;
                    if !is_std {
                        work.has_user_macros = true;
                    }
                    continue;
                }
                DeclKind::MacroCall { .. } => {
                    work.any_non_builtin_uses = true;
                }
                _ => {}
            }
            for &aid in ast.attr_slice(ast.decl_attrs(did)) {
                if is_ffi_attr(ast, aid, interner) {
                    continue;
                }
                let apkg = ast.attrs.pkg()[aid.index()];
                let aname = interner.resolve(ast.attrs.name()[aid.index()]);
                if apkg.is_none() && aname == "derive" {
                    if let AttrKind::List(arg_range) = ast.attrs.kind()[aid.index()] {
                        for &arg_id in ast.attr_arg_slice(arg_range) {
                            if let Some((dpkg, dname_sym, _)) = ast.attr_arg_as_path(arg_id)
                                && dpkg.is_none()
                                && matches!(interner.resolve(dname_sym), "Clone" | "Eq")
                            {
                                work.any_builtin_derives = true;
                            } else {
                                work.any_non_builtin_uses = true;
                            }
                        }
                    } else {
                        work.any_non_builtin_uses = true;
                    }
                } else {
                    work.any_non_builtin_uses = true;
                }
            }
            if let DeclKind::ExternBlock { items, .. } = ast.decl_kind(did) {
                for &item_id in ast.decl_slice(items) {
                    for &aid in ast.attr_slice(ast.decl_attrs(item_id)) {
                        if !is_ffi_attr(ast, aid, interner) {
                            work.any_non_builtin_uses = true;
                        }
                    }
                }
            }
        }
    }
    for &sk in ast.stmts.kind() {
        if matches!(sk, StmtKind::MacroCall { .. }) {
            work.any_non_builtin_uses = true;
            break;
        }
    }
    for &ek in ast.exprs.kind() {
        if matches!(ek, ExprKind::MacroCall { .. }) {
            work.any_non_builtin_uses = true;
            break;
        }
    }
    work
}

fn validate_macro_decl_attrs(
    ast: &Ast,
    did: DeclId,
    name: &str,
    interner: &Interner,
    diagnostics: &mut DiagnosticBag,
) -> bool {
    let mut ok = true;
    let mut derive_macro_span: Option<Span> = None;
    let mut attr_macro_span: Option<Span> = None;
    for &aid in ast.attr_slice(ast.decl_attrs(did)) {
        if is_ffi_attr(ast, aid, interner) {
            continue;
        }
        let pkg = ast.attrs.pkg()[aid.index()];
        let aname = interner.resolve(ast.attrs.name()[aid.index()]);
        let aspan = ast.attrs.span()[aid.index()];
        let akind = ast.attrs.kind()[aid.index()];
        if pkg.is_none() && matches!(aname, "derive_macro" | "attr_macro") {
            if !matches!(akind, AttrKind::Marker) {
                diagnostics.push(
                    Diagnostic::error(format!("`#[{aname}]` does not take arguments"))
                        .with_code("E0277")
                        .with_label(aspan, format!("use bare `#[{aname}]`")),
                );
                ok = false;
            }
            if aname == "derive_macro" && derive_macro_span.is_none() {
                derive_macro_span = Some(aspan);
            } else if aname == "attr_macro" && attr_macro_span.is_none() {
                attr_macro_span = Some(aspan);
            }
        } else {
            let qname = match pkg {
                Some((ps, _)) => format!("{}.{aname}", interner.resolve(ps)),
                None => aname.to_owned(),
            };
            diagnostics.push(
                Diagnostic::error(format!(
                    "attribute `#[{qname}]` cannot be applied to a `macro` declaration"
                ))
                .with_code("E0277")
                .with_label(aspan, "invalid attribute on `macro` declaration"),
            );
            ok = false;
        }
    }
    if let (Some(d_sp), Some(a_sp)) = (derive_macro_span, attr_macro_span) {
        diagnostics.push(
            Diagnostic::error(format!(
                "macro `{name}` cannot be marked with both `#[derive_macro]` and `#[attr_macro]`"
            ))
            .with_code("E0277")
            .with_label(a_sp, "conflicting `#[attr_macro]` attribute")
            .with_secondary_label(d_sp, "`#[derive_macro]` specified here"),
        );
        ok = false;
    }
    ok
}

fn is_ast_type(ast: &Ast, ty: mink_ast::TypeId, interner: &Interner) -> bool {
    matches!(ast.type_kind(ty), TypeKind::Named(s) if interner.resolve(s) == "Ast")
}

fn is_ast_slice_type(ast: &Ast, ty: mink_ast::TypeId, interner: &Interner) -> bool {
    matches!(ast.type_kind(ty), TypeKind::Slice(elem) if is_ast_type(ast, elem, interner))
}

#[allow(clippy::too_many_arguments)]
fn validate_macro_sig(
    ast: &Ast,
    name_span: Span,
    name: &str,
    params: IdxRange<mink_ast::ParamId>,
    return_type: Option<mink_ast::TypeId>,
    kind: MacroKind,
    interner: &Interner,
    diagnostics: &mut DiagnosticBag,
) -> Option<ParamShape> {
    if kind == MacroKind::Attr
        && matches!(
            name,
            "derive" | "derive_macro" | "attr_macro" | "link" | "link_name"
        )
    {
        diagnostics.push(
            Diagnostic::error(format!(
                "cannot define `#[attr_macro]` with reserved attribute name `{name}`"
            ))
            .with_code("E0271")
            .with_label(name_span, "reserved compiler attribute name"),
        );
        return None;
    }

    let ret_ok = return_type.is_some_and(|rt| is_ast_type(ast, rt, interner));
    if !ret_ok {
        diagnostics.push(
            Diagnostic::error(format!("macro `{name}` must declare return type `Ast`"))
                .with_code("E0271")
                .with_label(name_span, "expected `-> Ast` (i.e. `macro Name(...) Ast`)"),
        );
        return None;
    }

    let pslice = ast.param_slice(params);
    for &pid in pslice {
        if ast.params.is_variadic()[pid.index()] {
            diagnostics.push(
                Diagnostic::error(format!(
                    "macro `{name}` cannot use variadic `...` parameters"
                ))
                .with_code("E0271")
                .with_label(
                    ast.params.span()[pid.index()],
                    "use `args []Ast` for variadic macros",
                ),
            );
            return None;
        }
    }

    match kind {
        MacroKind::Attr => match pslice.len() {
            1 => {
                let pty0 = ast.params.ty()[pslice[0].index()];
                if is_ast_type(ast, pty0, interner) {
                    Some(ParamShape::Fixed(1))
                } else {
                    let got = ast.format_type(pty0, interner);
                    diagnostics.push(
                        Diagnostic::error(format!(
                            "`#[attr_macro]` `{name}` single parameter must have type `Ast`, found `{got}`"
                        ))
                        .with_code("E0271")
                        .with_label(ast.type_span(pty0), "expected `Ast`")
                        .with_help(
                            "use `macro Name(item Ast) Ast` or `macro Name(args []Ast, item Ast) Ast`",
                        ),
                    );
                    None
                }
            }
            2 => {
                let pty0 = ast.params.ty()[pslice[0].index()];
                let pty1 = ast.params.ty()[pslice[1].index()];
                let ok0 = is_ast_slice_type(ast, pty0, interner);
                let ok1 = is_ast_type(ast, pty1, interner);
                if ok0 && ok1 {
                    return Some(ParamShape::AttrArgsAndItem);
                }
                if !ok0 {
                    let got = ast.format_type(pty0, interner);
                    diagnostics.push(
                        Diagnostic::error(format!(
                            "`#[attr_macro]` `{name}` first parameter must have type `[]Ast`, found `{got}`"
                        ))
                        .with_code("E0271")
                        .with_label(ast.type_span(pty0), "expected `[]Ast` for attribute arguments")
                        .with_help("use `macro Name(args []Ast, item Ast) Ast`"),
                    );
                }
                if !ok1 {
                    let got = ast.format_type(pty1, interner);
                    diagnostics.push(
                        Diagnostic::error(format!(
                            "`#[attr_macro]` `{name}` second parameter must have type `Ast`, found `{got}`"
                        ))
                        .with_code("E0271")
                        .with_label(ast.type_span(pty1), "expected `Ast` for target item")
                        .with_help("use `macro Name(args []Ast, item Ast) Ast`"),
                    );
                }
                None
            }
            len => {
                diagnostics.push(
                    Diagnostic::error(format!(
                        "`#[attr_macro]` `{name}` must take 1 parameter `(item Ast)` or 2 parameters `(args []Ast, item Ast)`, found {len}"
                    ))
                    .with_code("E0271")
                    .with_label(name_span, "invalid `#[attr_macro]` parameter count"),
                );
                None
            }
        },
        MacroKind::Derive => {
            if pslice.len() == 1 {
                let pty = ast.params.ty()[pslice[0].index()];
                if is_ast_slice_type(ast, pty, interner) {
                    diagnostics.push(
                        Diagnostic::error(format!(
                            "`#[derive_macro]` `{name}` must take a single `Ast` item parameter, not `[]Ast`"
                        ))
                        .with_code("E0271")
                        .with_label(ast.type_span(pty), "expected `Ast`"),
                    );
                    return None;
                }
                if !is_ast_type(ast, pty, interner) {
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
                Some(ParamShape::Fixed(1))
            } else {
                diagnostics.push(
                    Diagnostic::error(format!(
                        "`#[derive_macro]` `{name}` must take exactly 1 `Ast` parameter, found {}",
                        pslice.len()
                    ))
                    .with_code("E0271")
                    .with_label(name_span, "expected `macro Name(item Ast) Ast`"),
                );
                None
            }
        }
        MacroKind::FuncLike => {
            if pslice.len() == 1 {
                let pty = ast.params.ty()[pslice[0].index()];
                if is_ast_slice_type(ast, pty, interner) {
                    return Some(ParamShape::VariadicSlice);
                }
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
                if !is_ast_type(ast, pty, interner) {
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
    }
}

fn compile_macro_jit(
    ast: &Ast,
    sources: &SourceMap,
    interner: &mut Interner,
    diagnostics: &mut DiagnosticBag,
) -> Option<JitProgram> {
    let (jit_ast, macro_roots) = build_macro_jit_ast(ast);
    let mut typed = mink_sema::check_macro_package(&jit_ast, &macro_roots, interner, diagnostics);
    if diagnostics.has_errors() {
        return None;
    }
    let plan = mink_mono::monomorphize_roots(&jit_ast, &mut typed, interner, &macro_roots);
    if !plan.assoc_overflows.is_empty() {
        for &span in &plan.assoc_overflows {
            diagnostics.push(
                Diagnostic::error(
                    "associated type exceeded substitution limit during monomorphization",
                )
                .with_code("E0257")
                .with_label(span, "cyclic or excessively deep associated type"),
            );
        }
        return None;
    }
    if !plan.inst_overflows.is_empty() {
        for (name, span) in &plan.inst_overflows {
            diagnostics.push(
                Diagnostic::error(format!(
                    "monomorphization instantiation limit exceeded for `{name}`"
                ))
                .with_code("E0417")
                .with_label(*span, "polymorphic recursion or excessive generic nesting"),
            );
        }
        return None;
    }
    let mut mir = mink_mir::lower_package(&jit_ast, &typed, &plan, interner);
    if !mir.assoc_overflows.is_empty() {
        for &span in &mir.assoc_overflows {
            diagnostics.push(
                Diagnostic::error("associated type exceeded substitution limit during lowering")
                    .with_code("E0257")
                    .with_label(span, "cyclic or excessively deep associated type"),
            );
        }
        return None;
    }
    if !mir.array_size_overflows.is_empty() {
        for ov in &mir.array_size_overflows {
            let (msg, label) = if ov.layout_aborted {
                match ov.kind {
                    mink_mir::LayoutOverflowKind::GoPack => (
                        format!(
                            "goroutine argument pack `{}` exceeds maximum layout recursion depth",
                            ov.ty_name
                        ),
                        "layout recursion limit exceeded",
                    ),
                    mink_mir::LayoutOverflowKind::Array | mink_mir::LayoutOverflowKind::Type => (
                        format!(
                            "type `{}` exceeds maximum layout recursion depth",
                            ov.ty_name
                        ),
                        "layout recursion limit exceeded",
                    ),
                }
            } else {
                match (ov.kind, ov.gc_limit) {
                    (mink_mir::LayoutOverflowKind::Array, true) => (
                        format!(
                            "pointer-bearing array type `{}` exceeds maximum GC-traceable size ({} bytes)",
                            ov.ty_name,
                            mink_types::MAX_GC_TRACEABLE_BYTES
                        ),
                        "exceeds maximum GC bitmap coverage",
                    ),
                    (mink_mir::LayoutOverflowKind::Array, false) => (
                        format!(
                            "array type `{}` exceeds maximum supported size ({} bytes)",
                            ov.ty_name,
                            i32::MAX
                        ),
                        "array byte size overflow",
                    ),
                    (mink_mir::LayoutOverflowKind::Type, true) => (
                        format!(
                            "pointer-bearing type `{}` exceeds maximum GC-traceable size ({} bytes)",
                            ov.ty_name,
                            mink_types::MAX_GC_TRACEABLE_BYTES
                        ),
                        "exceeds maximum GC bitmap coverage",
                    ),
                    (mink_mir::LayoutOverflowKind::Type, false) => (
                        format!(
                            "type `{}` exceeds maximum supported size ({} bytes)",
                            ov.ty_name,
                            i32::MAX
                        ),
                        "type byte size overflow",
                    ),
                    (mink_mir::LayoutOverflowKind::GoPack, true) => (
                        format!(
                            "pointer-bearing goroutine argument pack `{}` exceeds maximum GC-traceable size ({} bytes)",
                            ov.ty_name,
                            mink_types::MAX_GC_TRACEABLE_BYTES
                        ),
                        "exceeds maximum GC bitmap coverage",
                    ),
                    (mink_mir::LayoutOverflowKind::GoPack, false) => (
                        format!(
                            "goroutine argument pack `{}` exceeds maximum supported size ({} bytes)",
                            ov.ty_name,
                            i32::MAX
                        ),
                        "goroutine argument pack byte size overflow",
                    ),
                }
            };
            diagnostics.push(
                Diagnostic::error(msg)
                    .with_code("E0403")
                    .with_label(ov.span, label),
            );
        }
        return None;
    }
    let symbols = host_jit_symbols();
    JitProgram::compile_with_symbols_and_sources(&mut mir, &symbols, Some(sources), diagnostics)
}

struct Expander<'a> {
    ast: &'a mut Ast,
    sources: &'a mut SourceMap,
    interner: &'a mut Interner,
    diagnostics: &'a mut DiagnosticBag,
    pkg_names: &'a [Symbol],
    file_imports: &'a HashMap<FileId, HashMap<Symbol, PkgId>>,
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

    fn is_ffi_attr(&self, aid: AttrId) -> bool {
        is_ffi_attr(self.ast, aid, self.interner)
    }

    /// Returns `(index_in_decl_attrs, AttrId)` of the FIRST (outermost) non-FFI attribute on `did`.
    fn first_expandable_attr(&self, did: DeclId) -> Option<(usize, AttrId)> {
        let slice = self.ast.attr_slice(self.ast.decl_attrs(did));
        slice
            .iter()
            .copied()
            .enumerate()
            .find(|&(_, aid)| !self.is_ffi_attr(aid))
    }

    /// Removes ONLY the attribute at `remove_idx` from `did.attrs`, preserving all other
    /// attributes (remaining `#[Attr]`, `#[derive(...)]`, `#[link]`, `#[link_name]`) in order.
    fn strip_attr_at(&mut self, did: DeclId, remove_idx: usize) {
        let slice = self.ast.attr_slice(self.ast.decl_attrs(did));
        let kept: Vec<AttrId> = slice
            .iter()
            .enumerate()
            .filter_map(|(i, &aid)| (i != remove_idx).then_some(aid))
            .collect();
        let new_range = if kept.is_empty() {
            IdxRange::EMPTY
        } else {
            self.ast.push_attr_list(&kept)
        };
        self.ast.decls.attrs_mut()[did.index()] = new_range;
    }

    fn resolve_macro(
        &mut self,
        from_pkg: PkgId,
        pkg_alias: Option<(Symbol, Span)>,
        name: Symbol,
        name_span: Span,
        ctx: InvokeContext,
    ) -> Option<MacroDef> {
        let target_pkg = if let Some((alias, alias_span)) = pkg_alias {
            let origin = self.ast.resolve_origin_file(alias_span.file);
            match self
                .file_imports
                .get(&origin)
                .and_then(|m| m.get(&alias).copied())
            {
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
        } else if self.macro_defs.contains_key(&(from_pkg, name)) {
            from_pkg
        } else if ctx == InvokeContext::Derive && is_exported(self.interner.resolve(name)) {
            // Unqualified `#[derive(Name)]`: if not shadowed locally, check imported `std/*`
            // packages first, then any loaded `std/*` package (e.g. auto-loaded `std/fmt`).
            let origin = self.ast.resolve_origin_file(name_span.file);
            let mut found_std: Option<PkgId> = None;
            if let Some(imports) = self.file_imports.get(&origin) {
                for &imp_pkg in imports.values() {
                    if self.ast.packages[imp_pkg.index()]
                        .import_path
                        .starts_with("std/")
                        && let Some(def) = self.macro_defs.get(&(imp_pkg, name))
                        && def.kind == MacroKind::Derive
                    {
                        found_std = Some(imp_pkg);
                        break;
                    }
                }
            }
            if found_std.is_none() {
                for p in &self.ast.packages {
                    if p.import_path.starts_with("std/")
                        && let Some(def) = self.macro_defs.get(&(p.id, name))
                        && def.kind == MacroKind::Derive
                    {
                        found_std = Some(p.id);
                        break;
                    }
                }
            }
            found_std.unwrap_or(from_pkg)
        } else {
            from_pkg
        };

        let Some(def) = self.macro_defs.get(&(target_pkg, name)).cloned() else {
            let mname = self.interner.resolve(name);
            let (msg, label) = match ctx {
                InvokeContext::FuncLike => (
                    format!("cannot find macro `{mname}!` in this scope"),
                    "unknown macro",
                ),
                InvokeContext::Derive => (
                    format!("cannot find derive macro `{mname}` in this scope"),
                    "unknown derive macro",
                ),
                InvokeContext::Attr => (
                    format!("cannot find attribute macro `#[{mname}]` in this scope"),
                    "unknown attribute macro",
                ),
            };
            self.diagnostics.push(
                Diagnostic::error(msg)
                    .with_code("E0270")
                    .with_label(name_span, label),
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

    fn check_funclike_kind(&mut self, def: &MacroDef, name_span: Span) -> bool {
        match def.kind {
            MacroKind::FuncLike => true,
            MacroKind::Derive => {
                let mname = self.interner.resolve(def.name);
                self.diagnostics.push(
                    Diagnostic::error(format!(
                        "derive macro `{mname}` cannot be invoked as `{mname}!(...)`; use `#[derive({mname})]`"
                    ))
                    .with_code("E0275")
                    .with_label(name_span, "derive macros must be invoked via `#[derive(...)]`")
                    .with_secondary_label(def.name_span, "derive macro defined here"),
                );
                false
            }
            MacroKind::Attr => {
                let mname = self.interner.resolve(def.name);
                self.diagnostics.push(
                    Diagnostic::error(format!(
                        "attribute macro `{mname}` cannot be invoked as `{mname}!(...)`; use `#[{mname}]`"
                    ))
                    .with_code("E0277")
                    .with_label(name_span, "attribute macros must be invoked via `#[...]`")
                    .with_secondary_label(def.name_span, "attribute macro defined here"),
                );
                false
            }
        }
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

                // 1. Expand top-level `MacroCall` declarations (reject non-FFI attrs on macro calls).
                if let DeclKind::MacroCall {
                    pkg,
                    name,
                    name_span,
                    args,
                } = self.ast.decl_kind(did)
                {
                    if let Some((_, aid)) = self.first_expandable_attr(did) {
                        let aspan = self.ast.attrs.span()[aid.index()];
                        self.diagnostics.push(
                            Diagnostic::error("attributes cannot be applied to macro invocations")
                                .with_code("E0277")
                                .with_label(aspan, "unexpected attribute on macro call"),
                        );
                        new_decls.push(did);
                        continue;
                    }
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

                // 2. Skip `DeclKind::Macro` (validated during collection; stripped after loop)
                //    and `DeclKind::Error` (parser already reported syntax error).
                if matches!(
                    self.ast.decl_kind(did),
                    DeclKind::Macro { .. } | DeclKind::Error
                ) {
                    new_decls.push(did);
                    continue;
                }

                // 3. Outer-to-inner expansion of the FIRST (outermost) non-FFI attribute on `did`.
                if let Some((attr_pos, aid)) = self.first_expandable_attr(did) {
                    let attr_pkg = self.ast.attrs.pkg()[aid.index()];
                    let attr_name_sym = self.ast.attrs.name()[aid.index()];
                    let attr_name = self.interner.resolve(attr_name_sym).to_owned();
                    let attr_span = self.ast.attrs.span()[aid.index()];

                    // Strip ONLY `aid` before invoking so remaining inner attributes stay on `did`.
                    self.strip_attr_at(did, attr_pos);

                    if attr_pkg.is_none() && attr_name == "derive" {
                        // Additive semantics: keep `did` (with remaining attrs intact) + append generated impls.
                        new_decls.push(did);
                        self.expand_derive_attr(pkg_id, did, aid, attr_span, &mut new_decls);
                        continue;
                    }

                    if attr_pkg.is_none()
                        && matches!(attr_name.as_str(), "derive_macro" | "attr_macro")
                    {
                        self.diagnostics.push(
                            Diagnostic::error(format!(
                                "`#[{attr_name}]` can only be applied to a `macro` declaration"
                            ))
                            .with_code("E0277")
                            .with_label(attr_span, "expected a `macro` declaration"),
                        );
                        new_decls.push(did);
                        continue;
                    }

                    // Transforming semantics for custom `#[Attr]` / `#[pkg.Attr]`:
                    // replaces `did` with 0, 1, or N returned declarations.
                    if let Some(replacement) = self.expand_attr_macro(pkg_id, did, aid) {
                        new_decls.extend(replacement);
                        self.total_expansions += 1;
                    } else {
                        // Retain original on error so diagnostics don't cascade into missing-item errors.
                        new_decls.push(did);
                    }
                    continue;
                }

                new_decls.push(did);
            }

            self.ast.packages[p_idx].decls = new_decls;

            // 4. Validate `extern "C" { ... }` item attributes (covering declarations emitted
            //    on any round, including round 64) and expand statement/expression/type-level
            //    macro calls inside declarations with no pending outer attributes (strict
            //    outer-to-inner ordering).
            let cur_decls = self.ast.packages[p_idx].decls.clone();
            for did in cur_decls {
                if self.first_expandable_attr(did).is_none() {
                    self.validate_extern_block_item_attrs(did);
                    self.expand_decl_contents(pkg_id, did);
                }
            }
        }
    }

    /// Rejects non-FFI attributes inside `extern "C" { ... }` items.
    fn validate_extern_block_item_attrs(&mut self, did: DeclId) {
        if let DeclKind::ExternBlock { items, .. } = self.ast.decl_kind(did) {
            let item_ids = self.ast.decl_slice(items).to_vec();
            for item_id in item_ids {
                if let Some((_, aid)) = self.first_expandable_attr(item_id) {
                    let aname = match self.ast.attrs.pkg()[aid.index()] {
                        Some((pkg_sym, _)) => format!(
                            "{}.{}",
                            self.interner.resolve(pkg_sym),
                            self.interner.resolve(self.ast.attrs.name()[aid.index()])
                        ),
                        None => self
                            .interner
                            .resolve(self.ast.attrs.name()[aid.index()])
                            .to_owned(),
                    };
                    let aspan = self.ast.attrs.span()[aid.index()];
                    self.diagnostics.push(
                        Diagnostic::error(format!(
                            "attribute `#[{aname}]` cannot be applied to an `extern \"C\"` declaration"
                        ))
                        .with_code("E0277")
                        .with_label(aspan, "invalid attribute inside `extern` block"),
                    );
                }
            }
        }
    }

    fn expand_derive_attr(
        &mut self,
        pkg_id: PkgId,
        did: DeclId,
        aid: AttrId,
        attr_span: Span,
        new_decls: &mut Vec<DeclId>,
    ) {
        let AttrKind::List(arg_range) = self.ast.attrs.kind()[aid.index()] else {
            self.diagnostics.push(
                Diagnostic::error(
                    "`#[derive]` requires a parenthesized list of derive macros, e.g. `#[derive(Clone)]`",
                )
                .with_code("E0275")
                .with_label(attr_span, "expected `#[derive(...)]`"),
            );
            return;
        };
        if arg_range.is_empty() {
            self.total_expansions += 1;
            return;
        }
        let arg_ids = self.ast.attr_arg_slice(arg_range).to_vec();
        for arg_id in arg_ids {
            let Some((dpkg, dname_sym, dname_span)) = self.ast.attr_arg_as_path(arg_id) else {
                let arg_span = self.ast.attr_args.span()[arg_id.index()];
                self.diagnostics.push(
                    Diagnostic::error("expected identifier or `pkg.Name` in `#[derive(...)]`")
                        .with_code("E0275")
                        .with_label(arg_span, "expected derive macro name"),
                );
                continue;
            };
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
            if let Some(gen_decls) =
                self.expand_custom_derive(pkg_id, did, dpkg, dname_sym, dname_span, attr_span)
            {
                new_decls.extend(gen_decls);
                self.total_expansions += 1;
            }
        }
    }

    fn expand_type_params(&mut self, pkg_id: PkgId, type_params: IdxRange<mink_ast::TypeParamId>) {
        let tp_ids = self.ast.type_param_slice(type_params).to_vec();
        for tpid in tp_ids {
            let bounds = self.ast.type_params.bounds()[tpid.index()];
            let b_ids = self.ast.type_slice(bounds).to_vec();
            for b in b_ids {
                self.expand_type(pkg_id, b);
            }
        }
    }

    fn expand_decl_contents(&mut self, pkg_id: PkgId, did: DeclId) {
        match self.ast.decl_kind(did) {
            DeclKind::Func {
                type_params,
                params,
                return_type,
                body,
                ..
            } => {
                self.expand_type_params(pkg_id, type_params);
                let pids = self.ast.param_slice(params).to_vec();
                for pid in pids {
                    let pty = self.ast.params.ty()[pid.index()];
                    self.expand_type(pkg_id, pty);
                }
                if let Some(rt) = return_type {
                    self.expand_type(pkg_id, rt);
                }
                if let Some(b) = body {
                    self.expand_stmt(pkg_id, b);
                }
            }
            DeclKind::ExternFunc {
                params,
                return_type,
                ..
            } => {
                let pids = self.ast.param_slice(params).to_vec();
                for pid in pids {
                    let pty = self.ast.params.ty()[pid.index()];
                    self.expand_type(pkg_id, pty);
                }
                if let Some(rt) = return_type {
                    self.expand_type(pkg_id, rt);
                }
            }
            DeclKind::ExternBlock { items, .. } => {
                let item_ids = self.ast.decl_slice(items).to_vec();
                for item_id in item_ids {
                    self.expand_decl_contents(pkg_id, item_id);
                }
            }
            DeclKind::Struct {
                type_params,
                fields,
                ..
            } => {
                self.expand_type_params(pkg_id, type_params);
                let fids = self.ast.field_slice(fields).to_vec();
                for fid in fids {
                    let fty = self.ast.fields.ty()[fid.index()];
                    self.expand_type(pkg_id, fty);
                }
            }
            DeclKind::Enum {
                type_params,
                variants,
                ..
            } => {
                self.expand_type_params(pkg_id, type_params);
                let vids = self.ast.variant_slice(variants).to_vec();
                for vid in vids {
                    let fields = self.ast.variants.fields()[vid.index()];
                    let ftys = self.ast.type_slice(fields).to_vec();
                    for t in ftys {
                        self.expand_type(pkg_id, t);
                    }
                }
            }
            DeclKind::TypeAlias {
                type_params,
                target,
                ..
            } => {
                self.expand_type_params(pkg_id, type_params);
                self.expand_type(pkg_id, target);
            }
            DeclKind::Newtype {
                type_params,
                underlying,
                ..
            } => {
                self.expand_type_params(pkg_id, type_params);
                self.expand_type(pkg_id, underlying);
            }
            DeclKind::Impl {
                type_params,
                interface,
                target_type,
                assoc_bindings,
                methods,
            } => {
                self.expand_type_params(pkg_id, type_params);
                if let Some(iface) = interface {
                    self.expand_type(pkg_id, iface);
                }
                self.expand_type(pkg_id, target_type);
                let bids = self.ast.assoc_type_bind_slice(assoc_bindings).to_vec();
                for bid in bids {
                    let bty = self.ast.assoc_type_binds.ty()[bid.index()];
                    self.expand_type(pkg_id, bty);
                }
                let mids = self.ast.decl_slice(methods).to_vec();
                for mid in mids {
                    self.expand_decl_contents(pkg_id, mid);
                }
            }
            DeclKind::Interface {
                embedded, methods, ..
            } => {
                let eids = self.ast.type_slice(embedded).to_vec();
                for eid in eids {
                    self.expand_type(pkg_id, eid);
                }
                let mids = self.ast.decl_slice(methods).to_vec();
                for mid in mids {
                    self.expand_decl_contents(pkg_id, mid);
                }
            }
            DeclKind::Const { ty, value, .. } => {
                if let Some(t) = ty {
                    self.expand_type(pkg_id, t);
                }
                self.expand_expr(pkg_id, value);
            }
            DeclKind::Var { ty, init, .. } => {
                if let Some(t) = ty {
                    self.expand_type(pkg_id, t);
                }
                if let Some(e) = init {
                    self.expand_expr(pkg_id, e);
                }
            }
            DeclKind::Macro { .. } | DeclKind::MacroCall { .. } | DeclKind::Error => {}
        }
    }

    fn expand_type(&mut self, pkg_id: PkgId, ty_id: mink_ast::TypeId) {
        match self.ast.type_kind(ty_id) {
            mink_ast::TypeKind::Array { len, elem } => {
                self.expand_expr(pkg_id, len);
                self.expand_type(pkg_id, elem);
            }
            mink_ast::TypeKind::Slice(inner)
            | mink_ast::TypeKind::Chan(inner)
            | mink_ast::TypeKind::Ptr(inner)
            | mink_ast::TypeKind::Assoc { base: inner, .. } => {
                self.expand_type(pkg_id, inner);
            }
            mink_ast::TypeKind::Map { key, val } => {
                self.expand_type(pkg_id, key);
                self.expand_type(pkg_id, val);
            }
            mink_ast::TypeKind::Generic { args, .. }
            | mink_ast::TypeKind::Qualified { args, .. }
            | mink_ast::TypeKind::Tuple(args) => {
                let tids = self.ast.type_slice(args).to_vec();
                for t in tids {
                    self.expand_type(pkg_id, t);
                }
            }
            mink_ast::TypeKind::Func {
                params,
                return_type,
                ..
            } => {
                let tids = self.ast.type_slice(params).to_vec();
                for t in tids {
                    self.expand_type(pkg_id, t);
                }
                if let Some(rt) = return_type {
                    self.expand_type(pkg_id, rt);
                }
            }
            mink_ast::TypeKind::Named(_)
            | mink_ast::TypeKind::SelfType
            | mink_ast::TypeKind::Error => {}
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn invoke_macro_jit(
        &mut self,
        def: &MacroDef,
        call_span: Span,
        call_ctx: SyntaxContext,
        current_attr_item: Option<DeclId>,
        initial_nodes: Vec<HostNode>,
        arg_handles: &[i64],
        item_handle: Option<i64>,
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
            current_attr_item,
            initial_nodes,
            || match def.shape {
                ParamShape::Fixed(_) => jit.call_i64_args(&def.link_name, arg_handles),
                ParamShape::VariadicSlice => jit.call_i64_slice_elems(&def.link_name, arg_handles),
                ParamShape::AttrArgsAndItem => jit.call_i64_slice_i64(
                    &def.link_name,
                    arg_handles,
                    item_handle.expect("AttrArgsAndItem requires item_handle"),
                ),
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
            let msg = match def.kind {
                MacroKind::FuncLike => format!("macro `{mname}!` returned an invalid `Ast` handle"),
                MacroKind::Derive => {
                    format!("derive macro `{mname}` returned an invalid `Ast` handle")
                }
                MacroKind::Attr => {
                    format!("attribute macro `#[{mname}]` returned an invalid `Ast` handle")
                }
            };
            self.diagnostics.push(
                Diagnostic::error(msg)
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

    fn expand_attr_macro(
        &mut self,
        from_pkg: PkgId,
        item_decl: DeclId,
        aid: AttrId,
    ) -> Option<Vec<DeclId>> {
        let attr_pkg = self.ast.attrs.pkg()[aid.index()];
        let attr_name = self.ast.attrs.name()[aid.index()];
        let attr_name_span = self.ast.attrs.name_span()[aid.index()];
        let attr_span = self.ast.attrs.span()[aid.index()];
        let attr_kind = self.ast.attrs.kind()[aid.index()];

        let def = self.resolve_macro(
            from_pkg,
            attr_pkg,
            attr_name,
            attr_name_span,
            InvokeContext::Attr,
        )?;

        match def.kind {
            MacroKind::Attr => {}
            MacroKind::FuncLike => {
                let name_s = self.interner.resolve(attr_name);
                self.diagnostics.push(
                    Diagnostic::error(format!(
                        "macro `{name_s}` is not marked with `#[attr_macro]`"
                    ))
                    .with_code("E0277")
                    .with_label(attr_name_span, "cannot be used as an attribute macro")
                    .with_secondary_label(
                        def.name_span,
                        "macro defined here without `#[attr_macro]`",
                    ),
                );
                return None;
            }
            MacroKind::Derive => {
                let name_s = self.interner.resolve(attr_name);
                self.diagnostics.push(
                    Diagnostic::error(format!(
                        "macro `{name_s}` is marked with `#[derive_macro]`, not `#[attr_macro]`"
                    ))
                    .with_code("E0277")
                    .with_label(
                        attr_name_span,
                        "cannot be used as a standalone attribute macro",
                    )
                    .with_secondary_label(def.name_span, "derive macro defined here")
                    .with_help(format!("use `#[derive({name_s})]`")),
                );
                return None;
            }
        }

        if !matches!(
            self.ast.decl_kind(item_decl),
            DeclKind::Func { .. } | DeclKind::Struct { .. } | DeclKind::Enum { .. }
        ) {
            let name_s = self.interner.resolve(attr_name);
            self.diagnostics.push(
                Diagnostic::error(format!(
                    "attribute macro `#[{name_s}]` can only be applied to a `fn`, `struct`, or `enum` declaration"
                ))
                .with_code("E0277")
                .with_label(attr_span, "expected `fn`, `struct`, or `enum` declaration"),
            );
            return None;
        }

        let call_ctx = self.ast.attrs.context()[aid.index()];
        let node = match def.shape {
            ParamShape::Fixed(1) => {
                match attr_kind {
                    AttrKind::Marker => {}
                    AttrKind::List(r) if r.is_empty() => {}
                    AttrKind::List(r) => {
                        let name_s = self.interner.resolve(attr_name);
                        self.diagnostics.push(
                            Diagnostic::error(format!(
                                "attribute macro `#[{name_s}]` does not accept arguments, found {}",
                                r.len()
                            ))
                            .with_code("E0271")
                            .with_label(attr_span, "unexpected attribute arguments")
                            .with_help(format!(
                                "declare `macro {name_s}(args []Ast, item Ast) Ast` to accept attribute arguments"
                            )),
                        );
                        return None;
                    }
                    AttrKind::NameValue(_) => {
                        let name_s = self.interner.resolve(attr_name);
                        self.diagnostics.push(
                            Diagnostic::error(format!(
                                "attribute macro `#[{name_s}]` does not accept a value argument"
                            ))
                            .with_code("E0271")
                            .with_label(attr_span, "unexpected attribute value")
                            .with_help(format!(
                                "declare `macro {name_s}(args []Ast, item Ast) Ast` to accept attribute arguments"
                            )),
                        );
                        return None;
                    }
                }
                self.invoke_macro_jit(
                    &def,
                    attr_span,
                    call_ctx,
                    Some(item_decl),
                    vec![HostNode::Decl(item_decl)],
                    &[1],
                    None,
                )?
            }
            ParamShape::AttrArgsAndItem => {
                let mut initial_nodes = Vec::new();
                match attr_kind {
                    AttrKind::Marker => {}
                    AttrKind::NameValue(expr_id) => {
                        initial_nodes.push(HostNode::Expr(expr_id));
                    }
                    AttrKind::List(r) => {
                        let arg_ids = self.ast.attr_arg_slice(r).to_vec();
                        for arg_id in arg_ids {
                            let val_expr = self.ast.attr_args.value()[arg_id.index()];
                            if let Some((key, _)) = self.ast.attr_args.key()[arg_id.index()] {
                                initial_nodes.push(HostNode::AttrKv {
                                    key,
                                    value: val_expr,
                                });
                            } else {
                                initial_nodes.push(HostNode::Expr(val_expr));
                            }
                        }
                    }
                }
                let arg_count = initial_nodes.len();
                initial_nodes.push(HostNode::Decl(item_decl));
                let item_handle = (arg_count + 1) as i64;
                let arg_handles: Vec<i64> = (1..=arg_count as i64).collect();
                self.invoke_macro_jit(
                    &def,
                    attr_span,
                    call_ctx,
                    Some(item_decl),
                    initial_nodes,
                    &arg_handles,
                    Some(item_handle),
                )?
            }
            _ => unreachable!("validated #[attr_macro] must have Fixed(1) or AttrArgsAndItem"),
        };

        match node {
            HostNode::Decls(decls)
            | HostNode::Multi {
                decls: Some(decls), ..
            } => Some(decls),
            HostNode::Decl(d) => Some(vec![d]),
            _ => {
                let name_s = self.interner.resolve(attr_name);
                self.diagnostics.push(
                    Diagnostic::error(format!(
                        "attribute macro `#[{name_s}]` must return declarations via `ast_parse_decls` or the input `item`"
                    ))
                    .with_code("E0272")
                    .with_label(attr_span, "expected declarations AST"),
                );
                None
            }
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

        let def =
            self.resolve_macro(from_pkg, pkg_alias, name, name_span, InvokeContext::Derive)?;
        if def.kind != MacroKind::Derive {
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
            None,
            vec![HostNode::Decl(item_decl)],
            &[1],
            None,
        )?;
        let decls = match node {
            HostNode::Decls(decls)
            | HostNode::Multi {
                decls: Some(decls), ..
            } => decls,
            HostNode::Decl(d) => vec![d],
            _ => {
                let dname = self.interner.resolve(name);
                self.diagnostics.push(
                    Diagnostic::error(format!(
                        "derive macro `{dname}` must return declarations via `ast_parse_decls`"
                    ))
                    .with_code("E0272")
                    .with_label(attr_span, "expected declarations AST"),
                );
                return None;
            }
        };

        // When a `std/*` derive macro (e.g. `std/fmt.Debug`) expands into another package,
        // attach a synthetic per-file import scoped to each generated expansion `FileId` so
        // generated code like `impl fmt.Debug` resolves cleanly without polluting the user file.
        if from_pkg != def.def_pkg
            && self.ast.packages[def.def_pkg.index()]
                .import_path
                .starts_with("std/")
        {
            let std_path = self.ast.packages[def.def_pkg.index()].import_path.clone();
            let std_alias = self.pkg_names[def.def_pkg.index()];
            let path_sym = self.interner.intern(&std_path);
            let mut seen_files = std::collections::HashSet::new();
            for &gdid in &decls {
                let exp_file = self.ast.decl_span(gdid).file;
                if seen_files.insert(exp_file) {
                    let sp = Span::new(exp_file, 0, 0);
                    let imp_id = self.ast.push_import(
                        Some(std_alias),
                        sp,
                        path_sym,
                        sp,
                        sp,
                        SyntaxContext::ROOT,
                    );
                    self.ast.packages[from_pkg.index()].imports.push(imp_id);
                }
            }
        }

        Some(decls)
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
        let def = self.resolve_macro(
            from_pkg,
            pkg_alias,
            name,
            name_span,
            InvokeContext::FuncLike,
        )?;
        if !self.check_funclike_kind(&def, name_span) {
            return None;
        }
        if !self.check_arity(&def, args.len(), call_span) {
            return None;
        }
        let initial: Vec<HostNode> = args.iter().map(|&e| HostNode::Expr(e)).collect();
        let handles: Vec<i64> = (1..=args.len() as i64).collect();
        let node =
            self.invoke_macro_jit(&def, call_span, call_ctx, None, initial, &handles, None)?;
        match node {
            HostNode::Decls(decls)
            | HostNode::Multi {
                decls: Some(decls), ..
            } => Some(decls),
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
                let Some(def) =
                    self.resolve_macro(pkg_id, pkg, name, name_span, InvokeContext::FuncLike)
                else {
                    return;
                };
                if !self.check_funclike_kind(&def, name_span) {
                    return;
                }
                if !self.check_arity(&def, arg_ids.len(), call_span) {
                    return;
                }
                let initial: Vec<HostNode> = arg_ids.iter().map(|&e| HostNode::Expr(e)).collect();
                let handles: Vec<i64> = (1..=arg_ids.len() as i64).collect();
                let Some(node) =
                    self.invoke_macro_jit(&def, call_span, call_ctx, None, initial, &handles, None)
                else {
                    return;
                };
                match node {
                    HostNode::Stmt(new_sid)
                    | HostNode::Multi {
                        stmt: Some(new_sid),
                        ..
                    } => {
                        let k = self.ast.stmt_kind(new_sid);
                        let sp = self.ast.stmt_span(new_sid);
                        let cx = self.ast.stmt_context(new_sid);
                        self.ast.stmts.kind_mut()[stmt_id.index()] = k;
                        self.ast.stmts.span_mut()[stmt_id.index()] = sp;
                        self.ast.stmts.context_mut()[stmt_id.index()] = cx;
                        self.total_expansions += 1;
                    }
                    HostNode::Expr(new_eid)
                    | HostNode::Multi {
                        stmt: None,
                        expr: Some(new_eid),
                        ..
                    } => {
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
            StmtKind::MultiShortVarDecl { values, .. } => {
                let ids = self.ast.expr_slice(values).to_vec();
                for v in ids {
                    self.expand_expr(pkg_id, v);
                }
            }
            StmtKind::VarDecl { ty, init, .. } => {
                self.expand_type(pkg_id, ty);
                if let Some(e) = init {
                    self.expand_expr(pkg_id, e);
                }
            }
            StmtKind::Const { ty, value, .. } => {
                if let Some(t) = ty {
                    self.expand_type(pkg_id, t);
                }
                self.expand_expr(pkg_id, value);
            }
            StmtKind::Assign { target, value } | StmtKind::CompoundAssign { target, value, .. } => {
                self.expand_expr(pkg_id, target);
                self.expand_expr(pkg_id, value);
            }
            StmtKind::MultiAssign { targets, values } => {
                let tids = self.ast.expr_slice(targets).to_vec();
                for t in tids {
                    self.expand_expr(pkg_id, t);
                }
                let vids = self.ast.expr_slice(values).to_vec();
                for v in vids {
                    self.expand_expr(pkg_id, v);
                }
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
                    let pat = self.ast.match_arms.pattern()[aid.index()];
                    self.expand_pattern(pkg_id, pat);
                    if let Some(guard) = self.ast.match_arms.guard()[aid.index()] {
                        self.expand_expr(pkg_id, guard);
                    }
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
            StmtKind::Labeled { body, .. } => self.expand_stmt(pkg_id, body),
            StmtKind::Return(expr) => {
                if let Some(e) = expr {
                    self.expand_expr(pkg_id, e);
                }
            }
            StmtKind::Break(_) | StmtKind::Continue(_) | StmtKind::Error => {}
        }
    }

    fn expand_pattern(&mut self, pkg_id: PkgId, pat_id: PatternId) {
        match self.ast.pattern_kind(pat_id) {
            PatternKind::Variant { args, .. }
            | PatternKind::Tuple(args)
            | PatternKind::Or(args) => {
                let subs = self.ast.pattern_slice(args).to_vec();
                for sub in subs {
                    self.expand_pattern(pkg_id, sub);
                }
            }
            PatternKind::Range { lo, hi, .. } => {
                self.expand_pattern(pkg_id, lo);
                self.expand_pattern(pkg_id, hi);
            }
            PatternKind::Struct {
                type_args, fields, ..
            } => {
                let targs = self.ast.type_slice(type_args).to_vec();
                for t in targs {
                    self.expand_type(pkg_id, t);
                }
                let fids = self.ast.field_pat_slice(fields).to_vec();
                for fid in fids {
                    let sub = self.ast.field_pats.pat()[fid.index()];
                    self.expand_pattern(pkg_id, sub);
                }
            }
            PatternKind::Wildcard
            | PatternKind::IntLit { .. }
            | PatternKind::RuneLit(_)
            | PatternKind::BoolLit(_)
            | PatternKind::StrLit(_)
            | PatternKind::Ident(_)
            | PatternKind::Error => {}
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
                let Some(def) =
                    self.resolve_macro(pkg_id, pkg, name, name_span, InvokeContext::FuncLike)
                else {
                    return;
                };
                if !self.check_funclike_kind(&def, name_span) {
                    return;
                }
                if !self.check_arity(&def, arg_ids.len(), call_span) {
                    return;
                }
                let initial: Vec<HostNode> = arg_ids.iter().map(|&e| HostNode::Expr(e)).collect();
                let handles: Vec<i64> = (1..=arg_ids.len() as i64).collect();
                let Some(node) =
                    self.invoke_macro_jit(&def, call_span, call_ctx, None, initial, &handles, None)
                else {
                    return;
                };
                match node {
                    HostNode::Expr(new_eid)
                    | HostNode::Multi {
                        expr: Some(new_eid),
                        ..
                    } => {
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
            ExprKind::GenericInst { base, args } => {
                self.expand_expr(pkg_id, base);
                let tids = self.ast.type_slice(args).to_vec();
                for t in tids {
                    self.expand_type(pkg_id, t);
                }
            }
            ExprKind::Field { base, .. }
            | ExprKind::TupleIndex { base, .. }
            | ExprKind::Unary { operand: base, .. }
            | ExprKind::Recv(base)
            | ExprKind::Try(base)
            | ExprKind::Spread(base) => self.expand_expr(pkg_id, base),
            ExprKind::Tuple(range) => {
                let ids = self.ast.expr_slice(range).to_vec();
                for e in ids {
                    self.expand_expr(pkg_id, e);
                }
            }
            ExprKind::SliceLit { elem_ty, elems } => {
                self.expand_type(pkg_id, elem_ty);
                let ids = self.ast.expr_slice(elems).to_vec();
                for e in ids {
                    self.expand_expr(pkg_id, e);
                }
            }
            ExprKind::ArrayLit {
                len,
                elem_ty,
                elems,
            } => {
                if let Some(n) = len {
                    self.expand_expr(pkg_id, n);
                }
                self.expand_type(pkg_id, elem_ty);
                let ids = self.ast.expr_slice(elems).to_vec();
                for e in ids {
                    self.expand_expr(pkg_id, e);
                }
            }
            ExprKind::ArrayRepeat { value, len } => {
                self.expand_expr(pkg_id, value);
                self.expand_expr(pkg_id, len);
            }
            ExprKind::TypeConv { ty, args } => {
                self.expand_type(pkg_id, ty);
                let ids = self.ast.expr_slice(args).to_vec();
                for e in ids {
                    self.expand_expr(pkg_id, e);
                }
            }
            ExprKind::StructLit {
                type_args, fields, ..
            } => {
                let tids = self.ast.type_slice(type_args).to_vec();
                for t in tids {
                    self.expand_type(pkg_id, t);
                }
                let fids = self.ast.field_init_slice(fields).to_vec();
                for fid in fids {
                    let val = self.ast.field_inits.value()[fid.index()];
                    self.expand_expr(pkg_id, val);
                }
            }
            ExprKind::MapLit {
                key_ty,
                val_ty,
                entries,
            } => {
                self.expand_type(pkg_id, key_ty);
                self.expand_type(pkg_id, val_ty);
                let eids = self.ast.map_entry_slice(entries).to_vec();
                for eid in eids {
                    let k = self.ast.map_entries.key()[eid.index()];
                    let v = self.ast.map_entries.value()[eid.index()];
                    self.expand_expr(pkg_id, k);
                    self.expand_expr(pkg_id, v);
                }
            }
            ExprKind::Make { ty, cap } => {
                self.expand_type(pkg_id, ty);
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
            ExprKind::MethodCall {
                receiver,
                type_args,
                args,
                ..
            } => {
                self.expand_expr(pkg_id, receiver);
                let tids = self.ast.type_slice(type_args).to_vec();
                for t in tids {
                    self.expand_type(pkg_id, t);
                }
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
            ExprKind::Closure {
                params,
                return_type,
                body,
            } => {
                let pids = self.ast.param_slice(params).to_vec();
                for pid in pids {
                    let pty = self.ast.params.ty()[pid.index()];
                    self.expand_type(pkg_id, pty);
                }
                if let Some(rt) = return_type {
                    self.expand_type(pkg_id, rt);
                }
                self.expand_stmt(pkg_id, body);
            }
            ExprKind::Quote { parts, .. } => {
                let pids = self.ast.quote_part_slice(parts).to_vec();
                for pid in pids {
                    if let mink_ast::QuotePartKind::Unquote(expr) = self.ast.quote_part_kind(pid) {
                        self.expand_expr(pkg_id, expr);
                    }
                }
            }
            ExprKind::IntLit(_)
            | ExprKind::FloatLit(_)
            | ExprKind::BoolLit(_)
            | ExprKind::RuneLit(_)
            | ExprKind::StrLit(_)
            | ExprKind::Ident(_)
            | ExprKind::SelfValue
            | ExprKind::SelfType
            | ExprKind::Error => {}
        }
    }

    fn first_unexpanded_span(&self) -> Option<Span> {
        for p in &self.ast.packages {
            for &did in &p.decls {
                if matches!(self.ast.decl_kind(did), DeclKind::MacroCall { .. }) {
                    return Some(self.ast.decl_span(did));
                }
                if matches!(
                    self.ast.decl_kind(did),
                    DeclKind::Macro { .. } | DeclKind::Error
                ) {
                    continue;
                }
                if let Some((_, aid)) = self.first_expandable_attr(did) {
                    return Some(self.ast.attrs.span()[aid.index()]);
                }
                if let Some(sp) = self.first_unexpanded_in_decl(did) {
                    return Some(sp);
                }
            }
        }
        None
    }

    fn first_unexpanded_in_decl(&self, did: DeclId) -> Option<Span> {
        match self.ast.decl_kind(did) {
            DeclKind::Func {
                type_params,
                params,
                return_type,
                body,
                ..
            } => {
                if let Some(sp) = self.first_unexpanded_in_type_params(type_params) {
                    return Some(sp);
                }
                for &pid in self.ast.param_slice(params) {
                    if let Some(sp) =
                        self.first_unexpanded_in_type(self.ast.params.ty()[pid.index()])
                    {
                        return Some(sp);
                    }
                }
                if let Some(rt) = return_type
                    && let Some(sp) = self.first_unexpanded_in_type(rt)
                {
                    return Some(sp);
                }
                body.and_then(|b| self.first_unexpanded_in_stmt(b))
            }
            DeclKind::ExternFunc {
                params,
                return_type,
                ..
            } => {
                for &pid in self.ast.param_slice(params) {
                    if let Some(sp) =
                        self.first_unexpanded_in_type(self.ast.params.ty()[pid.index()])
                    {
                        return Some(sp);
                    }
                }
                return_type.and_then(|rt| self.first_unexpanded_in_type(rt))
            }
            DeclKind::ExternBlock { items, .. } => {
                self.ast.decl_slice(items).iter().find_map(|&item| {
                    self.first_expandable_attr(item)
                        .map(|(_, aid)| self.ast.attrs.span()[aid.index()])
                        .or_else(|| self.first_unexpanded_in_decl(item))
                })
            }
            DeclKind::Struct {
                type_params,
                fields,
                ..
            } => self
                .first_unexpanded_in_type_params(type_params)
                .or_else(|| {
                    self.ast.field_slice(fields).iter().find_map(|&fid| {
                        self.first_unexpanded_in_type(self.ast.fields.ty()[fid.index()])
                    })
                }),
            DeclKind::Enum {
                type_params,
                variants,
                ..
            } => self
                .first_unexpanded_in_type_params(type_params)
                .or_else(|| {
                    self.ast.variant_slice(variants).iter().find_map(|&vid| {
                        self.ast
                            .type_slice(self.ast.variants.fields()[vid.index()])
                            .iter()
                            .find_map(|&tid| self.first_unexpanded_in_type(tid))
                    })
                }),
            DeclKind::TypeAlias {
                type_params,
                target,
                ..
            }
            | DeclKind::Newtype {
                type_params,
                underlying: target,
                ..
            } => self
                .first_unexpanded_in_type_params(type_params)
                .or_else(|| self.first_unexpanded_in_type(target)),
            DeclKind::Interface {
                embedded, methods, ..
            } => self
                .ast
                .type_slice(embedded)
                .iter()
                .find_map(|&tid| self.first_unexpanded_in_type(tid))
                .or_else(|| {
                    self.ast
                        .decl_slice(methods)
                        .iter()
                        .find_map(|&mid| self.first_unexpanded_in_decl(mid))
                }),
            DeclKind::Impl {
                type_params,
                interface,
                target_type,
                assoc_bindings,
                methods,
            } => self
                .first_unexpanded_in_type_params(type_params)
                .or_else(|| interface.and_then(|i| self.first_unexpanded_in_type(i)))
                .or_else(|| self.first_unexpanded_in_type(target_type))
                .or_else(|| {
                    self.ast
                        .assoc_type_bind_slice(assoc_bindings)
                        .iter()
                        .find_map(|&bid| {
                            self.first_unexpanded_in_type(
                                self.ast.assoc_type_binds.ty()[bid.index()],
                            )
                        })
                })
                .or_else(|| {
                    self.ast
                        .decl_slice(methods)
                        .iter()
                        .find_map(|&mid| self.first_unexpanded_in_decl(mid))
                }),
            DeclKind::Const { ty, value, .. } => ty
                .and_then(|t| self.first_unexpanded_in_type(t))
                .or_else(|| self.first_unexpanded_in_expr(value)),
            DeclKind::Var { ty, init, .. } => ty
                .and_then(|t| self.first_unexpanded_in_type(t))
                .or_else(|| init.and_then(|e| self.first_unexpanded_in_expr(e))),
            DeclKind::MacroCall { .. } => Some(self.ast.decl_span(did)),
            DeclKind::Macro { .. } | DeclKind::Error => None,
        }
    }

    fn first_unexpanded_in_type_params(
        &self,
        type_params: IdxRange<mink_ast::TypeParamId>,
    ) -> Option<Span> {
        self.ast
            .type_param_slice(type_params)
            .iter()
            .find_map(|&tp| {
                self.ast
                    .type_slice(self.ast.type_params.bounds()[tp.index()])
                    .iter()
                    .find_map(|&b| self.first_unexpanded_in_type(b))
            })
    }

    fn first_unexpanded_in_type(&self, tid: mink_ast::TypeId) -> Option<Span> {
        match self.ast.type_kind(tid) {
            TypeKind::Ptr(inner) | TypeKind::Slice(inner) | TypeKind::Chan(inner) => {
                self.first_unexpanded_in_type(inner)
            }
            TypeKind::Array { len, elem } => self
                .first_unexpanded_in_expr(len)
                .or_else(|| self.first_unexpanded_in_type(elem)),
            TypeKind::Map { key, val } => self
                .first_unexpanded_in_type(key)
                .or_else(|| self.first_unexpanded_in_type(val)),
            TypeKind::Generic { args, .. }
            | TypeKind::Qualified { args, .. }
            | TypeKind::Tuple(args) => self
                .ast
                .type_slice(args)
                .iter()
                .find_map(|&t| self.first_unexpanded_in_type(t)),
            TypeKind::Func {
                params,
                return_type,
                ..
            } => self
                .ast
                .type_slice(params)
                .iter()
                .find_map(|&t| self.first_unexpanded_in_type(t))
                .or_else(|| return_type.and_then(|rt| self.first_unexpanded_in_type(rt))),
            TypeKind::Assoc { base, .. } => self.first_unexpanded_in_type(base),
            TypeKind::Named(_) | TypeKind::SelfType | TypeKind::Error => None,
        }
    }

    fn first_unexpanded_in_stmt(&self, sid: StmtId) -> Option<Span> {
        match self.ast.stmt_kind(sid) {
            StmtKind::MacroCall { .. } => Some(self.ast.stmt_span(sid)),
            StmtKind::Block(stmts) => self
                .ast
                .stmt_slice(stmts)
                .iter()
                .find_map(|&s| self.first_unexpanded_in_stmt(s)),
            StmtKind::ShortVarDecl { init, .. } => self.first_unexpanded_in_expr(init),
            StmtKind::MultiShortVarDecl { values, .. } => self
                .ast
                .expr_slice(values)
                .iter()
                .find_map(|&e| self.first_unexpanded_in_expr(e)),
            StmtKind::VarDecl { ty, init, .. } => self
                .first_unexpanded_in_type(ty)
                .or_else(|| init.and_then(|e| self.first_unexpanded_in_expr(e))),
            StmtKind::Const { ty, value, .. } => ty
                .and_then(|t| self.first_unexpanded_in_type(t))
                .or_else(|| self.first_unexpanded_in_expr(value)),
            StmtKind::Assign { target, value } | StmtKind::CompoundAssign { target, value, .. } => {
                self.first_unexpanded_in_expr(target)
                    .or_else(|| self.first_unexpanded_in_expr(value))
            }
            StmtKind::MultiAssign { targets, values } => self
                .ast
                .expr_slice(targets)
                .iter()
                .chain(self.ast.expr_slice(values).iter())
                .find_map(|&e| self.first_unexpanded_in_expr(e)),
            StmtKind::Expr(e) | StmtKind::Go { expr: e } | StmtKind::Defer { expr: e } => {
                self.first_unexpanded_in_expr(e)
            }
            StmtKind::Send { chan, value } => self
                .first_unexpanded_in_expr(chan)
                .or_else(|| self.first_unexpanded_in_expr(value)),
            StmtKind::If {
                cond,
                then_block,
                else_branch,
            } => self
                .first_unexpanded_in_expr(cond)
                .or_else(|| self.first_unexpanded_in_stmt(then_block))
                .or_else(|| else_branch.and_then(|eb| self.first_unexpanded_in_stmt(eb))),
            StmtKind::Match { scrutinee, arms } => {
                self.first_unexpanded_in_expr(scrutinee).or_else(|| {
                    self.ast.match_arm_slice(arms).iter().find_map(|&aid| {
                        self.first_unexpanded_in_pattern(self.ast.match_arms.pattern()[aid.index()])
                            .or_else(|| {
                                self.ast.match_arms.guard()[aid.index()]
                                    .and_then(|g| self.first_unexpanded_in_expr(g))
                            })
                            .or_else(|| {
                                self.first_unexpanded_in_stmt(
                                    self.ast.match_arms.body()[aid.index()],
                                )
                            })
                    })
                })
            }
            StmtKind::Select { arms } => self.ast.select_arm_slice(arms).iter().find_map(|&aid| {
                let arm_expr = match self.ast.select_arms.kind()[aid.index()] {
                    mink_ast::SelectArmKind::Recv { chan, .. } => {
                        self.first_unexpanded_in_expr(chan)
                    }
                    mink_ast::SelectArmKind::Send { chan, value } => self
                        .first_unexpanded_in_expr(chan)
                        .or_else(|| self.first_unexpanded_in_expr(value)),
                    mink_ast::SelectArmKind::Default => None,
                };
                arm_expr.or_else(|| {
                    self.first_unexpanded_in_stmt(self.ast.select_arms.body()[aid.index()])
                })
            }),
            StmtKind::For {
                init,
                cond,
                post,
                body,
            } => init
                .and_then(|i| self.first_unexpanded_in_stmt(i))
                .or_else(|| cond.and_then(|c| self.first_unexpanded_in_expr(c)))
                .or_else(|| post.and_then(|p| self.first_unexpanded_in_stmt(p)))
                .or_else(|| self.first_unexpanded_in_stmt(body)),
            StmtKind::ForRange { iter, body, .. } => self
                .first_unexpanded_in_expr(iter)
                .or_else(|| self.first_unexpanded_in_stmt(body)),
            StmtKind::Labeled { body, .. } => self.first_unexpanded_in_stmt(body),
            StmtKind::Return(opt) => opt.and_then(|e| self.first_unexpanded_in_expr(e)),
            StmtKind::Break(_) | StmtKind::Continue(_) | StmtKind::Error => None,
        }
    }

    fn first_unexpanded_in_pattern(&self, pat_id: PatternId) -> Option<Span> {
        match self.ast.pattern_kind(pat_id) {
            PatternKind::Variant { args, .. }
            | PatternKind::Tuple(args)
            | PatternKind::Or(args) => self
                .ast
                .pattern_slice(args)
                .iter()
                .find_map(|&p| self.first_unexpanded_in_pattern(p)),
            PatternKind::Range { lo, hi, .. } => self
                .first_unexpanded_in_pattern(lo)
                .or_else(|| self.first_unexpanded_in_pattern(hi)),
            PatternKind::Struct {
                type_args, fields, ..
            } => self
                .ast
                .type_slice(type_args)
                .iter()
                .find_map(|&t| self.first_unexpanded_in_type(t))
                .or_else(|| {
                    self.ast.field_pat_slice(fields).iter().find_map(|&fid| {
                        self.first_unexpanded_in_pattern(self.ast.field_pats.pat()[fid.index()])
                    })
                }),
            PatternKind::Wildcard
            | PatternKind::IntLit { .. }
            | PatternKind::RuneLit(_)
            | PatternKind::BoolLit(_)
            | PatternKind::StrLit(_)
            | PatternKind::Ident(_)
            | PatternKind::Error => None,
        }
    }

    fn first_unexpanded_in_expr(&self, eid: ExprId) -> Option<Span> {
        match self.ast.expr_kind(eid) {
            ExprKind::MacroCall { .. } => Some(self.ast.expr_span(eid)),
            ExprKind::GenericInst { base, args } => {
                self.first_unexpanded_in_expr(base).or_else(|| {
                    self.ast
                        .type_slice(args)
                        .iter()
                        .find_map(|&t| self.first_unexpanded_in_type(t))
                })
            }
            ExprKind::Tuple(elems) => self
                .ast
                .expr_slice(elems)
                .iter()
                .find_map(|&e| self.first_unexpanded_in_expr(e)),
            ExprKind::StructLit {
                type_args, fields, ..
            } => self
                .ast
                .type_slice(type_args)
                .iter()
                .find_map(|&t| self.first_unexpanded_in_type(t))
                .or_else(|| {
                    self.ast.field_init_slice(fields).iter().find_map(|&fid| {
                        self.first_unexpanded_in_expr(self.ast.field_inits.value()[fid.index()])
                    })
                }),
            ExprKind::SliceLit { elem_ty, elems } => {
                self.first_unexpanded_in_type(elem_ty).or_else(|| {
                    self.ast
                        .expr_slice(elems)
                        .iter()
                        .find_map(|&e| self.first_unexpanded_in_expr(e))
                })
            }
            ExprKind::ArrayLit {
                len,
                elem_ty,
                elems,
            } => len
                .and_then(|n| self.first_unexpanded_in_expr(n))
                .or_else(|| self.first_unexpanded_in_type(elem_ty))
                .or_else(|| {
                    self.ast
                        .expr_slice(elems)
                        .iter()
                        .find_map(|&e| self.first_unexpanded_in_expr(e))
                }),
            ExprKind::ArrayRepeat { value, len } => self
                .first_unexpanded_in_expr(value)
                .or_else(|| self.first_unexpanded_in_expr(len)),
            ExprKind::MapLit {
                key_ty,
                val_ty,
                entries,
            } => self
                .first_unexpanded_in_type(key_ty)
                .or_else(|| self.first_unexpanded_in_type(val_ty))
                .or_else(|| {
                    self.ast.map_entry_slice(entries).iter().find_map(|&mid| {
                        self.first_unexpanded_in_expr(self.ast.map_entries.key()[mid.index()])
                            .or_else(|| {
                                self.first_unexpanded_in_expr(
                                    self.ast.map_entries.value()[mid.index()],
                                )
                            })
                    })
                }),
            ExprKind::Make { ty, cap } => self
                .first_unexpanded_in_type(ty)
                .or_else(|| cap.and_then(|c| self.first_unexpanded_in_expr(c))),
            ExprKind::Index { base, index } => self
                .first_unexpanded_in_expr(base)
                .or_else(|| self.first_unexpanded_in_expr(index)),
            ExprKind::Slice { base, low, high } => self
                .first_unexpanded_in_expr(base)
                .or_else(|| low.and_then(|e| self.first_unexpanded_in_expr(e)))
                .or_else(|| high.and_then(|e| self.first_unexpanded_in_expr(e))),
            ExprKind::Field { base, .. }
            | ExprKind::TupleIndex { base, .. }
            | ExprKind::Unary { operand: base, .. }
            | ExprKind::Recv(base)
            | ExprKind::Try(base)
            | ExprKind::Spread(base) => self.first_unexpanded_in_expr(base),
            ExprKind::MethodCall {
                receiver,
                type_args,
                args,
                ..
            } => self
                .first_unexpanded_in_expr(receiver)
                .or_else(|| {
                    self.ast
                        .type_slice(type_args)
                        .iter()
                        .find_map(|&t| self.first_unexpanded_in_type(t))
                })
                .or_else(|| {
                    self.ast
                        .expr_slice(args)
                        .iter()
                        .find_map(|&a| self.first_unexpanded_in_expr(a))
                }),
            ExprKind::Binary { lhs, rhs, .. } => self
                .first_unexpanded_in_expr(lhs)
                .or_else(|| self.first_unexpanded_in_expr(rhs)),
            ExprKind::Call { callee, args } => {
                self.first_unexpanded_in_expr(callee).or_else(|| {
                    self.ast
                        .expr_slice(args)
                        .iter()
                        .find_map(|&a| self.first_unexpanded_in_expr(a))
                })
            }
            ExprKind::TypeConv { ty, args } => self.first_unexpanded_in_type(ty).or_else(|| {
                self.ast
                    .expr_slice(args)
                    .iter()
                    .find_map(|&a| self.first_unexpanded_in_expr(a))
            }),
            ExprKind::Closure {
                params,
                return_type,
                body,
            } => self
                .ast
                .param_slice(params)
                .iter()
                .find_map(|&pid| self.first_unexpanded_in_type(self.ast.params.ty()[pid.index()]))
                .or_else(|| return_type.and_then(|rt| self.first_unexpanded_in_type(rt)))
                .or_else(|| self.first_unexpanded_in_stmt(body)),
            ExprKind::Quote { parts, .. } => {
                self.ast.quote_part_slice(parts).iter().find_map(|&pid| {
                    match self.ast.quote_part_kind(pid) {
                        mink_ast::QuotePartKind::Unquote(e) => self.first_unexpanded_in_expr(e),
                        mink_ast::QuotePartKind::Literal(_) => None,
                    }
                })
            }
            ExprKind::IntLit(_)
            | ExprKind::FloatLit(_)
            | ExprKind::BoolLit(_)
            | ExprKind::RuneLit(_)
            | ExprKind::StrLit(_)
            | ExprKind::Ident(_)
            | ExprKind::SelfValue
            | ExprKind::SelfType
            | ExprKind::Error => None,
        }
    }
}
