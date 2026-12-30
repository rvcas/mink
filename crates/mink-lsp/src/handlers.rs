//! LSP request handlers backed by Mink's AST, `TypedPackage` semantic tables, and `mink-fmt`.

use std::collections::HashSet;

use lsp_types::{
    CompletionItem, CompletionItemKind, DocumentSymbol, DocumentSymbolResponse,
    GotoDefinitionResponse, Hover, HoverContents, Location, MarkupContent, MarkupKind, Position,
    Range, SymbolKind, TextEdit,
};
use mink_ast::{Ast, DeclKind, ExprId, ExprKind, ReceiverKind, TypeId};
use mink_sema::{ConstId, MethodDispatch, Resolution, TypeAliasId, TypeResolution, TypedPackage};
use mink_span::{FileId, Interner, PkgId, SourceMap, Span};
use mink_types::{
    EnumId, FuncId, GlobalId, InterfaceId, LocalId, NewtypeId, StructId, TyId, TyKind, is_exported,
};

use crate::convert::{offset_to_position, position_to_offset, span_to_location, span_to_range};
use crate::state::AnalyzedDocument;

// ============================================================================
// Hover (`textDocument/hover`)
// ============================================================================

pub fn hover(doc: &AnalyzedDocument, pos: Position) -> Option<Hover> {
    let typed = doc.output.typed.as_ref()?;
    let ast = &doc.output.ast;
    let interner = &doc.output.interner;
    let sources = &doc.output.sources;
    let offset = position_to_offset(&doc.text, pos) as u32;

    // 1. Tightest resolved expression at cursor
    if let Some((eid, span)) = tightest_expr_at(ast, doc.file_id, offset)
        && let Some(md) = hover_for_expr(ast, typed, interner, eid)
    {
        return Some(Hover {
            contents: HoverContents::Markup(MarkupContent {
                kind: MarkupKind::Markdown,
                value: format!("```mink\n{md}\n```"),
            }),
            range: span_to_range(sources, span),
        });
    }

    // 2. Tightest resolved type annotation at cursor
    if let Some((tid, span)) = tightest_type_at(ast, doc.file_id, offset)
        && let Some(md) = hover_for_type(typed, interner, tid)
    {
        return Some(Hover {
            contents: HoverContents::Markup(MarkupContent {
                kind: MarkupKind::Markdown,
                value: format!("```mink\n{md}\n```"),
            }),
            range: span_to_range(sources, span),
        });
    }

    // 3. Declaration name at cursor
    if let Some((md, span)) = hover_for_decl_at(ast, typed, interner, doc.file_id, offset) {
        return Some(Hover {
            contents: HoverContents::Markup(MarkupContent {
                kind: MarkupKind::Markdown,
                value: format!("```mink\n{md}\n```"),
            }),
            range: span_to_range(sources, span),
        });
    }

    None
}

fn hover_for_expr(
    ast: &Ast,
    typed: &TypedPackage,
    interner: &Interner,
    eid: ExprId,
) -> Option<String> {
    if let Some(mc) = typed.expr_method_calls.get(eid.index()).and_then(|x| *x) {
        match mc.dispatch {
            MethodDispatch::Direct(fid) => return Some(format_func_sig(typed, interner, fid)),
            MethodDispatch::InterfaceBound {
                interface,
                method_idx,
                ..
            }
            | MethodDispatch::Dynamic {
                interface,
                method_idx,
                ..
            } => {
                let idef = &typed.interfaces[interface.index()];
                if let Some(m) = idef.methods.get(method_idx as usize) {
                    let iname = interner.resolve(idef.name);
                    let mname = interner.resolve(m.name);
                    let ret = fmt_ty(typed, interner, m.return_ty);
                    return Some(format!("(interface {iname}) fn {mname}(...) -> {ret}"));
                }
            }
        }
    }

    if let Some(fi) = typed.expr_fields.get(eid.index()).and_then(|x| *x) {
        let sdef = &typed.structs[fi.struct_id.index()];
        if let Some(field) = sdef.fields.get(fi.field_idx as usize) {
            let sname = interner.resolve(sdef.name);
            let fname = interner.resolve(field.name);
            let fty = fmt_ty(typed, interner, field.ty);
            return Some(format!("(field) {sname}.{fname} {fty}"));
        }
    }

    if let Some(res) = typed.expr_resolutions.get(eid.index()).and_then(|x| *x) {
        match res {
            Resolution::Func(fid) => return Some(format_func_sig(typed, interner, fid)),
            Resolution::Struct(sid) => {
                let name = interner.resolve(typed.structs[sid.index()].name);
                return Some(format!("type {name} struct"));
            }
            Resolution::Enum(enid) => {
                let name = interner.resolve(typed.enums[enid.index()].name);
                return Some(format!("type {name} enum"));
            }
            Resolution::Newtype(nid) => {
                let ndef = &typed.newtypes[nid.index()];
                let name = interner.resolve(ndef.name);
                let under = fmt_ty(typed, interner, ndef.underlying);
                return Some(format!("type {name} {under}"));
            }
            Resolution::TypeAlias(aid) => {
                let adef = &typed.type_aliases[aid.index()];
                let name = interner.resolve(adef.name);
                let target = fmt_ty(typed, interner, adef.target);
                return Some(format!("type {name} = {target}"));
            }
            Resolution::Interface(iid) => {
                let name = interner.resolve(typed.interfaces[iid.index()].name);
                return Some(format!("type {name} interface"));
            }
            Resolution::Const(cid) => {
                let cdef = &typed.consts[cid.index()];
                let name = interner.resolve(cdef.name);
                let ty = fmt_ty(typed, interner, cdef.ty);
                return Some(format!("const {name} {ty}"));
            }
            Resolution::Global(gid) => {
                let gdef = &typed.globals[gid.index()];
                let name = interner.resolve(gdef.name);
                let ty = fmt_ty(typed, interner, gdef.ty);
                return Some(format!("var {name} {ty}"));
            }
            Resolution::Package(pid) => {
                let p = &ast.packages[pid.index()];
                let pname = p
                    .name
                    .map(|s| interner.resolve(s))
                    .unwrap_or(&p.import_path);
                return Some(format!("package {pname} (\"{}\")", p.import_path));
            }
            Resolution::Local(_) | Resolution::Capture { .. } => {
                if let ExprKind::Ident(sym) = ast.expr_kind(eid) {
                    let name = interner.resolve(sym);
                    let ty = typed
                        .expr_types
                        .get(eid.index())
                        .copied()
                        .unwrap_or(TyId::ERROR);
                    if ty != TyId::ERROR {
                        return Some(format!("{name} {}", fmt_ty(typed, interner, ty)));
                    }
                }
            }
        }
    }

    let ty = typed
        .expr_types
        .get(eid.index())
        .copied()
        .unwrap_or(TyId::ERROR);
    if ty != TyId::ERROR {
        return Some(fmt_ty(typed, interner, ty));
    }
    None
}

fn hover_for_type(typed: &TypedPackage, interner: &Interner, tid: TypeId) -> Option<String> {
    if let Some(tres) = typed.type_resolutions.get(tid.index()).and_then(|x| *x) {
        match tres {
            TypeResolution::Struct(sid) => {
                let name = interner.resolve(typed.structs[sid.index()].name);
                return Some(format!("type {name} struct"));
            }
            TypeResolution::Enum(enid) => {
                let name = interner.resolve(typed.enums[enid.index()].name);
                return Some(format!("type {name} enum"));
            }
            TypeResolution::Newtype(nid) => {
                let ndef = &typed.newtypes[nid.index()];
                let name = interner.resolve(ndef.name);
                let under = fmt_ty(typed, interner, ndef.underlying);
                return Some(format!("type {name} {under}"));
            }
            TypeResolution::TypeAlias(aid) => {
                let adef = &typed.type_aliases[aid.index()];
                let name = interner.resolve(adef.name);
                let target = fmt_ty(typed, interner, adef.target);
                return Some(format!("type {name} = {target}"));
            }
            TypeResolution::Interface(iid) => {
                let name = interner.resolve(typed.interfaces[iid.index()].name);
                return Some(format!("type {name} interface"));
            }
            TypeResolution::TypeParam { name, .. } => {
                return Some(format!("type param {}", interner.resolve(name)));
            }
            TypeResolution::Builtin(ty) | TypeResolution::SelfType(ty) => {
                if ty != TyId::ERROR {
                    return Some(fmt_ty(typed, interner, ty));
                }
            }
            TypeResolution::Assoc { name, .. } => {
                return Some(format!("type {}", interner.resolve(name)));
            }
            TypeResolution::Package(_) => {}
        }
    }
    let ty = typed
        .type_tys
        .get(tid.index())
        .copied()
        .unwrap_or(TyId::ERROR);
    if ty != TyId::ERROR {
        return Some(fmt_ty(typed, interner, ty));
    }
    None
}

fn hover_for_decl_at(
    ast: &Ast,
    typed: &TypedPackage,
    interner: &Interner,
    file: FileId,
    offset: u32,
) -> Option<(String, Span)> {
    for (idx, fsig) in typed.functions.iter().enumerate() {
        if span_contains(fsig.name_span, file, offset) {
            return Some((
                format_func_sig(typed, interner, FuncId(idx as u32)),
                fsig.name_span,
            ));
        }
        for (psym, pty, psp) in &fsig.params {
            if span_contains(*psp, file, offset) {
                let pname = interner.resolve(*psym);
                return Some((format!("{pname} {}", fmt_ty(typed, interner, *pty)), *psp));
            }
        }
    }
    for sdef in &typed.structs {
        if span_contains(sdef.name_span, file, offset) {
            return Some((
                format!("type {} struct", interner.resolve(sdef.name)),
                sdef.name_span,
            ));
        }
        for f in &sdef.fields {
            if span_contains(f.name_span, file, offset) {
                let fname = interner.resolve(f.name);
                return Some((
                    format!("(field) {fname} {}", fmt_ty(typed, interner, f.ty)),
                    f.name_span,
                ));
            }
        }
    }
    for edef in &typed.enums {
        if span_contains(edef.name_span, file, offset) {
            return Some((
                format!("type {} enum", interner.resolve(edef.name)),
                edef.name_span,
            ));
        }
    }
    for idef in &typed.interfaces {
        if span_contains(idef.name_span, file, offset) {
            return Some((
                format!("type {} interface", interner.resolve(idef.name)),
                idef.name_span,
            ));
        }
    }
    for cdef in &typed.consts {
        if span_contains(cdef.name_span, file, offset) {
            let name = interner.resolve(cdef.name);
            return Some((
                format!("const {name} {}", fmt_ty(typed, interner, cdef.ty)),
                cdef.name_span,
            ));
        }
    }
    for gdef in &typed.globals {
        if span_contains(gdef.name_span, file, offset) {
            let name = interner.resolve(gdef.name);
            return Some((
                format!("var {name} {}", fmt_ty(typed, interner, gdef.ty)),
                gdef.name_span,
            ));
        }
    }
    // Check locals defined by statements (e.g. `x := 1`)
    for locals in &typed.func_locals {
        for loc in locals {
            if span_contains(loc.span, file, offset) && loc.ty != TyId::ERROR {
                let name = interner.resolve(loc.name);
                return Some((
                    format!("{name} {}", fmt_ty(typed, interner, loc.ty)),
                    loc.span,
                ));
            }
        }
    }
    let _ = ast;
    None
}

// ============================================================================
// Go-to-Definition (`textDocument/definition`)
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum SymbolTarget {
    Func(FuncId),
    Struct(StructId),
    Field(StructId, u32),
    Enum(EnumId),
    Newtype(NewtypeId),
    TypeAlias(TypeAliasId),
    Interface(InterfaceId),
    InterfaceMethod(InterfaceId, u32),
    Const(ConstId),
    Global(GlobalId),
    Local(FuncId, LocalId),
}

pub fn goto_definition(doc: &AnalyzedDocument, pos: Position) -> Option<GotoDefinitionResponse> {
    let typed = doc.output.typed.as_ref()?;
    let ast = &doc.output.ast;
    let sources = &doc.output.sources;
    let offset = position_to_offset(&doc.text, pos) as u32;

    let target = resolve_target_at(ast, typed, doc.file_id, offset)?;
    let def_span = definition_span_of(typed, target)?;
    let loc = span_to_location(sources, def_span)?;
    Some(GotoDefinitionResponse::Scalar(loc))
}

fn definition_span_of(typed: &TypedPackage, target: SymbolTarget) -> Option<Span> {
    let sp = match target {
        SymbolTarget::Func(fid) => typed.functions.get(fid.index())?.name_span,
        SymbolTarget::Struct(sid) => typed.structs.get(sid.index())?.name_span,
        SymbolTarget::Field(sid, fidx) => {
            typed
                .structs
                .get(sid.index())?
                .fields
                .get(fidx as usize)?
                .name_span
        }
        SymbolTarget::Enum(eid) => typed.enums.get(eid.index())?.name_span,
        SymbolTarget::Newtype(nid) => typed.newtypes.get(nid.index())?.name_span,
        SymbolTarget::TypeAlias(aid) => typed.type_aliases.get(aid.index())?.name_span,
        SymbolTarget::Interface(iid) => typed.interfaces.get(iid.index())?.name_span,
        SymbolTarget::InterfaceMethod(iid, midx) => {
            typed
                .interfaces
                .get(iid.index())?
                .methods
                .get(midx as usize)?
                .name_span
        }
        SymbolTarget::Const(cid) => typed.consts.get(cid.index())?.name_span,
        SymbolTarget::Global(gid) => typed.globals.get(gid.index())?.name_span,
        SymbolTarget::Local(fid, lid) => typed.func_locals.get(fid.index())?.get(lid.index())?.span,
    };
    if sp.is_dummy() { None } else { Some(sp) }
}

fn resolve_target_at(
    ast: &Ast,
    typed: &TypedPackage,
    file: FileId,
    offset: u32,
) -> Option<SymbolTarget> {
    // 1. Tightest expression at cursor
    if let Some((eid, _)) = tightest_expr_at(ast, file, offset) {
        if let Some(mc) = typed.expr_method_calls.get(eid.index()).and_then(|x| *x) {
            match mc.dispatch {
                MethodDispatch::Direct(fid) => return Some(SymbolTarget::Func(fid)),
                MethodDispatch::InterfaceBound {
                    interface,
                    method_idx,
                    ..
                }
                | MethodDispatch::Dynamic {
                    interface,
                    method_idx,
                    ..
                } => return Some(SymbolTarget::InterfaceMethod(interface, method_idx)),
            }
        }
        if let Some(fi) = typed.expr_fields.get(eid.index()).and_then(|x| *x) {
            return Some(SymbolTarget::Field(fi.struct_id, fi.field_idx));
        }
        if let Some(res) = typed.expr_resolutions.get(eid.index()).and_then(|x| *x) {
            match res {
                Resolution::Func(fid) => return Some(SymbolTarget::Func(fid)),
                Resolution::Struct(sid) => return Some(SymbolTarget::Struct(sid)),
                Resolution::Enum(eid) => return Some(SymbolTarget::Enum(eid)),
                Resolution::Newtype(nid) => return Some(SymbolTarget::Newtype(nid)),
                Resolution::TypeAlias(aid) => return Some(SymbolTarget::TypeAlias(aid)),
                Resolution::Interface(iid) => return Some(SymbolTarget::Interface(iid)),
                Resolution::Const(cid) => return Some(SymbolTarget::Const(cid)),
                Resolution::Global(gid) => return Some(SymbolTarget::Global(gid)),
                Resolution::Local(lid) => {
                    if let Some(fid) = enclosing_func_at(ast, typed, file, offset) {
                        return Some(SymbolTarget::Local(fid, lid));
                    }
                }
                Resolution::Capture { .. } | Resolution::Package(_) => {}
            }
        }
    }

    // 2. Tightest type annotation at cursor
    if let Some((tid, _)) = tightest_type_at(ast, file, offset)
        && let Some(tres) = typed.type_resolutions.get(tid.index()).and_then(|x| *x)
    {
        match tres {
            TypeResolution::Struct(sid) => return Some(SymbolTarget::Struct(sid)),
            TypeResolution::Enum(eid) => return Some(SymbolTarget::Enum(eid)),
            TypeResolution::Newtype(nid) => return Some(SymbolTarget::Newtype(nid)),
            TypeResolution::TypeAlias(aid) => return Some(SymbolTarget::TypeAlias(aid)),
            TypeResolution::Interface(iid) => return Some(SymbolTarget::Interface(iid)),
            _ => {}
        }
    }

    // 3. Cursor directly on a declaration name
    for (idx, fsig) in typed.functions.iter().enumerate() {
        if span_contains(fsig.name_span, file, offset) {
            return Some(SymbolTarget::Func(FuncId(idx as u32)));
        }
    }
    for (idx, sdef) in typed.structs.iter().enumerate() {
        if span_contains(sdef.name_span, file, offset) {
            return Some(SymbolTarget::Struct(StructId(idx as u32)));
        }
        for (fidx, f) in sdef.fields.iter().enumerate() {
            if span_contains(f.name_span, file, offset) {
                return Some(SymbolTarget::Field(StructId(idx as u32), fidx as u32));
            }
        }
    }
    for (idx, edef) in typed.enums.iter().enumerate() {
        if span_contains(edef.name_span, file, offset) {
            return Some(SymbolTarget::Enum(EnumId(idx as u32)));
        }
    }
    for (idx, ndef) in typed.newtypes.iter().enumerate() {
        if span_contains(ndef.name_span, file, offset) {
            return Some(SymbolTarget::Newtype(NewtypeId(idx as u32)));
        }
    }
    for (idx, adef) in typed.type_aliases.iter().enumerate() {
        if span_contains(adef.name_span, file, offset) {
            return Some(SymbolTarget::TypeAlias(TypeAliasId(idx as u32)));
        }
    }
    for (idx, idef) in typed.interfaces.iter().enumerate() {
        if span_contains(idef.name_span, file, offset) {
            return Some(SymbolTarget::Interface(InterfaceId(idx as u32)));
        }
        for (midx, m) in idef.methods.iter().enumerate() {
            if span_contains(m.name_span, file, offset) {
                return Some(SymbolTarget::InterfaceMethod(
                    InterfaceId(idx as u32),
                    midx as u32,
                ));
            }
        }
    }
    for (idx, cdef) in typed.consts.iter().enumerate() {
        if span_contains(cdef.name_span, file, offset) {
            return Some(SymbolTarget::Const(ConstId(idx as u32)));
        }
    }
    for (idx, gdef) in typed.globals.iter().enumerate() {
        if span_contains(gdef.name_span, file, offset) {
            return Some(SymbolTarget::Global(GlobalId(idx as u32)));
        }
    }
    if let Some(fid) = enclosing_func_at(ast, typed, file, offset)
        && let Some(locals) = typed.func_locals.get(fid.index())
    {
        for loc in locals {
            if span_contains(loc.span, file, offset) {
                return Some(SymbolTarget::Local(fid, loc.id));
            }
        }
    }

    None
}

// ============================================================================
// Find References (`textDocument/references`)
// ============================================================================

pub fn references(
    doc: &AnalyzedDocument,
    pos: Position,
    include_declaration: bool,
) -> Option<Vec<Location>> {
    let typed = doc.output.typed.as_ref()?;
    let ast = &doc.output.ast;
    let sources = &doc.output.sources;
    let offset = position_to_offset(&doc.text, pos) as u32;

    let target = resolve_target_at(ast, typed, doc.file_id, offset)?;
    let mut spans: Vec<Span> = Vec::new();
    let mut seen: HashSet<Span> = HashSet::new();

    if include_declaration
        && let Some(def_sp) = definition_span_of(typed, target)
        && seen.insert(def_sp)
    {
        spans.push(def_sp);
    }

    // Scan expression references
    for idx in 0..ast.exprs.len() {
        let eid = ExprId(idx as u32);
        let sp = ast.expr_span(eid);
        if sp.is_dummy() {
            continue;
        }
        let matched = match target {
            SymbolTarget::Func(fid) => {
                matches!(
                    typed.expr_resolutions.get(idx).and_then(|x| *x),
                    Some(Resolution::Func(f)) if f == fid
                ) || matches!(
                    typed.expr_method_calls.get(idx).and_then(|x| *x),
                    Some(mc) if matches!(mc.dispatch, MethodDispatch::Direct(f) if f == fid)
                )
            }
            SymbolTarget::InterfaceMethod(iid, midx) => matches!(
                typed.expr_method_calls.get(idx).and_then(|x| *x),
                Some(mc)
                    if matches!(
                        mc.dispatch,
                        MethodDispatch::Dynamic { interface, method_idx, .. }
                        | MethodDispatch::InterfaceBound { interface, method_idx, .. }
                        if interface == iid && method_idx == midx
                    )
            ),
            SymbolTarget::Field(sid, fidx) => matches!(
                typed.expr_fields.get(idx).and_then(|x| *x),
                Some(fi) if fi.struct_id == sid && fi.field_idx == fidx
            ),
            SymbolTarget::Struct(sid) => matches!(
                typed.expr_resolutions.get(idx).and_then(|x| *x),
                Some(Resolution::Struct(s)) if s == sid
            ),
            SymbolTarget::Enum(enid) => matches!(
                typed.expr_resolutions.get(idx).and_then(|x| *x),
                Some(Resolution::Enum(e)) if e == enid
            ),
            SymbolTarget::Newtype(nid) => matches!(
                typed.expr_resolutions.get(idx).and_then(|x| *x),
                Some(Resolution::Newtype(n)) if n == nid
            ),
            SymbolTarget::TypeAlias(aid) => matches!(
                typed.expr_resolutions.get(idx).and_then(|x| *x),
                Some(Resolution::TypeAlias(a)) if a == aid
            ),
            SymbolTarget::Interface(iid) => matches!(
                typed.expr_resolutions.get(idx).and_then(|x| *x),
                Some(Resolution::Interface(i)) if i == iid
            ),
            SymbolTarget::Const(cid) => matches!(
                typed.expr_resolutions.get(idx).and_then(|x| *x),
                Some(Resolution::Const(c)) if c == cid
            ),
            SymbolTarget::Global(gid) => matches!(
                typed.expr_resolutions.get(idx).and_then(|x| *x),
                Some(Resolution::Global(g)) if g == gid
            ),
            SymbolTarget::Local(fid, lid) => {
                matches!(
                    typed.expr_resolutions.get(idx).and_then(|x| *x),
                    Some(Resolution::Local(l)) if l == lid
                ) && enclosing_func_at(ast, typed, sp.file, sp.start) == Some(fid)
            }
        };
        if matched && seen.insert(sp) {
            spans.push(sp);
        }
    }

    // Scan type annotation references
    for idx in 0..ast.types.len() {
        let tid = TypeId(idx as u32);
        let sp = ast.type_span(tid);
        if sp.is_dummy() {
            continue;
        }
        let matched = match (target, typed.type_resolutions.get(idx).and_then(|x| *x)) {
            (SymbolTarget::Struct(a), Some(TypeResolution::Struct(b))) => a == b,
            (SymbolTarget::Enum(a), Some(TypeResolution::Enum(b))) => a == b,
            (SymbolTarget::Newtype(a), Some(TypeResolution::Newtype(b))) => a == b,
            (SymbolTarget::TypeAlias(a), Some(TypeResolution::TypeAlias(b))) => a == b,
            (SymbolTarget::Interface(a), Some(TypeResolution::Interface(b))) => a == b,
            _ => false,
        };
        if matched && seen.insert(sp) {
            spans.push(sp);
        }
    }

    let locs: Vec<Location> = spans
        .into_iter()
        .filter_map(|sp| span_to_location(sources, sp))
        .collect();
    Some(locs)
}

// ============================================================================
// Document Symbols (`textDocument/documentSymbol`)
// ============================================================================

#[allow(deprecated)]
pub fn document_symbols(doc: &AnalyzedDocument) -> Option<DocumentSymbolResponse> {
    let ast = &doc.output.ast;
    let interner = &doc.output.interner;
    let sources = &doc.output.sources;
    let mut symbols = Vec::new();

    for &did in &ast.packages[PkgId::ROOT.index()].decls {
        let full_span = ast.decl_span(did);
        if full_span.file != doc.file_id {
            continue;
        }
        let Some(range) = span_to_range(sources, full_span) else {
            continue;
        };
        match ast.decl_kind(did) {
            DeclKind::Func {
                name, name_span, ..
            }
            | DeclKind::ExternFunc {
                name, name_span, ..
            } => {
                let sel = span_to_range(sources, name_span).unwrap_or(range);
                symbols.push(DocumentSymbol {
                    name: interner.resolve(name).to_owned(),
                    detail: None,
                    kind: SymbolKind::FUNCTION,
                    tags: None,
                    deprecated: None,
                    range,
                    selection_range: sel,
                    children: None,
                });
            }
            DeclKind::Macro {
                name, name_span, ..
            } => {
                let sel = span_to_range(sources, name_span).unwrap_or(range);
                symbols.push(DocumentSymbol {
                    name: interner.resolve(name).to_owned(),
                    detail: Some("macro".to_owned()),
                    kind: SymbolKind::FUNCTION,
                    tags: None,
                    deprecated: None,
                    range,
                    selection_range: sel,
                    children: None,
                });
            }
            DeclKind::Struct {
                name,
                name_span,
                fields,
                ..
            } => {
                let sel = span_to_range(sources, name_span).unwrap_or(range);
                let children: Vec<DocumentSymbol> = ast
                    .field_slice(fields)
                    .iter()
                    .filter_map(|&fid| {
                        let fsp = ast.fields.span()[fid.index()];
                        let fr = span_to_range(sources, fsp)?;
                        let fname = interner.resolve(ast.fields.name()[fid.index()]);
                        Some(DocumentSymbol {
                            name: fname.to_owned(),
                            detail: None,
                            kind: SymbolKind::FIELD,
                            tags: None,
                            deprecated: None,
                            range: fr,
                            selection_range: fr,
                            children: None,
                        })
                    })
                    .collect();
                symbols.push(DocumentSymbol {
                    name: interner.resolve(name).to_owned(),
                    detail: Some("struct".to_owned()),
                    kind: SymbolKind::STRUCT,
                    tags: None,
                    deprecated: None,
                    range,
                    selection_range: sel,
                    children: Some(children),
                });
            }
            DeclKind::Enum {
                name,
                name_span,
                variants,
                ..
            } => {
                let sel = span_to_range(sources, name_span).unwrap_or(range);
                let children: Vec<DocumentSymbol> = ast
                    .variant_slice(variants)
                    .iter()
                    .filter_map(|&vid| {
                        let vsp = ast.variants.span()[vid.index()];
                        let vr = span_to_range(sources, vsp)?;
                        let vname = interner.resolve(ast.variants.name()[vid.index()]);
                        Some(DocumentSymbol {
                            name: vname.to_owned(),
                            detail: None,
                            kind: SymbolKind::ENUM_MEMBER,
                            tags: None,
                            deprecated: None,
                            range: vr,
                            selection_range: vr,
                            children: None,
                        })
                    })
                    .collect();
                symbols.push(DocumentSymbol {
                    name: interner.resolve(name).to_owned(),
                    detail: Some("enum".to_owned()),
                    kind: SymbolKind::ENUM,
                    tags: None,
                    deprecated: None,
                    range,
                    selection_range: sel,
                    children: Some(children),
                });
            }
            DeclKind::Interface {
                name,
                name_span,
                methods,
                ..
            } => {
                let sel = span_to_range(sources, name_span).unwrap_or(range);
                let children: Vec<DocumentSymbol> = ast
                    .decl_slice(methods)
                    .iter()
                    .filter_map(|&mdid| {
                        if let DeclKind::Func {
                            name: mname,
                            name_span: msp,
                            ..
                        } = ast.decl_kind(mdid)
                        {
                            let mr = span_to_range(sources, ast.decl_span(mdid))?;
                            let msel = span_to_range(sources, msp).unwrap_or(mr);
                            Some(DocumentSymbol {
                                name: interner.resolve(mname).to_owned(),
                                detail: None,
                                kind: SymbolKind::METHOD,
                                tags: None,
                                deprecated: None,
                                range: mr,
                                selection_range: msel,
                                children: None,
                            })
                        } else {
                            None
                        }
                    })
                    .collect();
                symbols.push(DocumentSymbol {
                    name: interner.resolve(name).to_owned(),
                    detail: Some("interface".to_owned()),
                    kind: SymbolKind::INTERFACE,
                    tags: None,
                    deprecated: None,
                    range,
                    selection_range: sel,
                    children: Some(children),
                });
            }
            DeclKind::Impl {
                target_type,
                interface,
                methods,
                ..
            } => {
                let target_src = ast.format_type(target_type, interner);
                let label = match interface {
                    Some(iface) => {
                        format!("impl {} for {target_src}", ast.format_type(iface, interner))
                    }
                    None => format!("impl {target_src}"),
                };
                let children: Vec<DocumentSymbol> = ast
                    .decl_slice(methods)
                    .iter()
                    .filter_map(|&mdid| {
                        if let DeclKind::Func {
                            name: mname,
                            name_span: msp,
                            ..
                        } = ast.decl_kind(mdid)
                        {
                            let mr = span_to_range(sources, ast.decl_span(mdid))?;
                            let msel = span_to_range(sources, msp).unwrap_or(mr);
                            Some(DocumentSymbol {
                                name: interner.resolve(mname).to_owned(),
                                detail: None,
                                kind: SymbolKind::METHOD,
                                tags: None,
                                deprecated: None,
                                range: mr,
                                selection_range: msel,
                                children: None,
                            })
                        } else {
                            None
                        }
                    })
                    .collect();
                symbols.push(DocumentSymbol {
                    name: label,
                    detail: None,
                    kind: SymbolKind::NAMESPACE,
                    tags: None,
                    deprecated: None,
                    range,
                    selection_range: range,
                    children: Some(children),
                });
            }
            DeclKind::Const {
                name, name_span, ..
            } => {
                let sel = span_to_range(sources, name_span).unwrap_or(range);
                symbols.push(DocumentSymbol {
                    name: interner.resolve(name).to_owned(),
                    detail: Some("const".to_owned()),
                    kind: SymbolKind::CONSTANT,
                    tags: None,
                    deprecated: None,
                    range,
                    selection_range: sel,
                    children: None,
                });
            }
            DeclKind::Var {
                name, name_span, ..
            } => {
                let sel = span_to_range(sources, name_span).unwrap_or(range);
                symbols.push(DocumentSymbol {
                    name: interner.resolve(name).to_owned(),
                    detail: Some("var".to_owned()),
                    kind: SymbolKind::VARIABLE,
                    tags: None,
                    deprecated: None,
                    range,
                    selection_range: sel,
                    children: None,
                });
            }
            DeclKind::TypeAlias {
                name, name_span, ..
            }
            | DeclKind::Newtype {
                name, name_span, ..
            } => {
                let sel = span_to_range(sources, name_span).unwrap_or(range);
                symbols.push(DocumentSymbol {
                    name: interner.resolve(name).to_owned(),
                    detail: None,
                    kind: SymbolKind::TYPE_PARAMETER,
                    tags: None,
                    deprecated: None,
                    range,
                    selection_range: sel,
                    children: None,
                });
            }
            _ => {}
        }
    }

    Some(DocumentSymbolResponse::Nested(symbols))
}

// ============================================================================
// Completion (`textDocument/completion`)
// ============================================================================

pub fn completion(doc: &AnalyzedDocument, pos: Position) -> Option<Vec<CompletionItem>> {
    let typed = doc.output.typed.as_ref()?;
    let ast = &doc.output.ast;
    let interner = &doc.output.interner;
    let offset = position_to_offset(&doc.text, pos);

    // Detect dot-completion: `<ident>.<prefix>` right before cursor.
    if let Some((base_offset, prefix)) = dot_completion_context(&doc.text, offset) {
        let mut items = Vec::new();
        let mut seen = HashSet::new();

        if let Some((eid, _)) = tightest_expr_at(ast, doc.file_id, base_offset as u32) {
            // Case 1: Package qualifier (`fmt.` / `strings.`)
            if let Some(Resolution::Package(pkg_id)) =
                typed.expr_resolutions.get(eid.index()).and_then(|x| *x)
            {
                collect_package_completions(
                    typed, interner, pkg_id, true, prefix, &mut items, &mut seen,
                );
                return Some(items);
            }
            // Case 2: Value receiver (`p.` -> struct fields + methods)
            if let Some(&ty) = typed.expr_types.get(eid.index())
                && ty != TyId::ERROR
            {
                collect_member_completions(typed, interner, ty, prefix, &mut items, &mut seen);
                return Some(items);
            }
        }
    }

    // General scope completion (locals + current package declarations + imported packages).
    let prefix = ident_prefix_at(&doc.text, offset);
    let mut items = Vec::new();
    let mut seen = HashSet::new();

    if let Some(fid) = enclosing_func_at(ast, typed, doc.file_id, offset as u32)
        && let Some(locals) = typed.func_locals.get(fid.index())
    {
        for loc in locals {
            let name = interner.resolve(loc.name);
            if !name.is_empty()
                && !name.starts_with('_')
                && name.starts_with(prefix)
                && seen.insert(name.to_owned())
            {
                items.push(CompletionItem {
                    label: name.to_owned(),
                    kind: Some(CompletionItemKind::VARIABLE),
                    detail: Some(fmt_ty(typed, interner, loc.ty)),
                    ..Default::default()
                });
            }
        }
    }

    collect_package_completions(
        typed,
        interner,
        PkgId::ROOT,
        false,
        prefix,
        &mut items,
        &mut seen,
    );

    if let Some(imports) = typed.imports_for_file(ast, doc.file_id) {
        for &alias_sym in imports.keys() {
            let alias = interner.resolve(alias_sym);
            if alias.starts_with(prefix) && seen.insert(alias.to_owned()) {
                items.push(CompletionItem {
                    label: alias.to_owned(),
                    kind: Some(CompletionItemKind::MODULE),
                    detail: Some("package".to_owned()),
                    ..Default::default()
                });
            }
        }
    }

    items.sort_by(|a, b| a.label.cmp(&b.label));
    Some(items)
}

fn collect_member_completions(
    typed: &TypedPackage,
    interner: &Interner,
    ty: TyId,
    prefix: &str,
    items: &mut Vec<CompletionItem>,
    seen: &mut HashSet<String>,
) {
    let base_ty = peel_pointers(&typed.types, ty);
    match *typed.types.kind(base_ty) {
        TyKind::Struct(sid, _) => {
            let sdef = &typed.structs[sid.index()];
            for f in &sdef.fields {
                let name = interner.resolve(f.name);
                if name.starts_with(prefix) && seen.insert(name.to_owned()) {
                    items.push(CompletionItem {
                        label: name.to_owned(),
                        kind: Some(CompletionItemKind::FIELD),
                        detail: Some(fmt_ty(typed, interner, f.ty)),
                        ..Default::default()
                    });
                }
            }
            for (idx, fsig) in typed.functions.iter().enumerate() {
                if fsig.owner_ty == Some(base_ty) && fsig.receiver != ReceiverKind::None {
                    let name = interner.resolve(fsig.name);
                    if name.starts_with(prefix) && seen.insert(name.to_owned()) {
                        items.push(CompletionItem {
                            label: name.to_owned(),
                            kind: Some(CompletionItemKind::METHOD),
                            detail: Some(format_func_sig(typed, interner, FuncId(idx as u32))),
                            ..Default::default()
                        });
                    }
                }
            }
        }
        TyKind::Interface(iid) => {
            let idef = &typed.interfaces[iid.index()];
            for m in &idef.methods {
                let name = interner.resolve(m.name);
                if name.starts_with(prefix) && seen.insert(name.to_owned()) {
                    items.push(CompletionItem {
                        label: name.to_owned(),
                        kind: Some(CompletionItemKind::METHOD),
                        detail: Some(fmt_ty(typed, interner, m.return_ty)),
                        ..Default::default()
                    });
                }
            }
        }
        _ => {
            for (idx, fsig) in typed.functions.iter().enumerate() {
                if fsig.owner_ty == Some(base_ty) && fsig.receiver != ReceiverKind::None {
                    let name = interner.resolve(fsig.name);
                    if name.starts_with(prefix) && seen.insert(name.to_owned()) {
                        items.push(CompletionItem {
                            label: name.to_owned(),
                            kind: Some(CompletionItemKind::METHOD),
                            detail: Some(format_func_sig(typed, interner, FuncId(idx as u32))),
                            ..Default::default()
                        });
                    }
                }
            }
        }
    }
}

fn collect_package_completions(
    typed: &TypedPackage,
    interner: &Interner,
    pkg: PkgId,
    exported_only: bool,
    prefix: &str,
    items: &mut Vec<CompletionItem>,
    seen: &mut HashSet<String>,
) {
    for (idx, fsig) in typed.functions.iter().enumerate() {
        if fsig.pkg != pkg || fsig.owner_ty.is_some() || fsig.is_closure {
            continue;
        }
        let name = interner.resolve(fsig.name);
        if (exported_only && !is_exported(name)) || !name.starts_with(prefix) {
            continue;
        }
        if seen.insert(name.to_owned()) {
            items.push(CompletionItem {
                label: name.to_owned(),
                kind: Some(CompletionItemKind::FUNCTION),
                detail: Some(format_func_sig(typed, interner, FuncId(idx as u32))),
                ..Default::default()
            });
        }
    }
    for sdef in &typed.structs {
        if sdef.pkg != pkg {
            continue;
        }
        let name = interner.resolve(sdef.name);
        if (exported_only && !is_exported(name)) || !name.starts_with(prefix) {
            continue;
        }
        if seen.insert(name.to_owned()) {
            items.push(CompletionItem {
                label: name.to_owned(),
                kind: Some(CompletionItemKind::STRUCT),
                detail: Some("struct".to_owned()),
                ..Default::default()
            });
        }
    }
    for edef in &typed.enums {
        if edef.pkg != pkg {
            continue;
        }
        let name = interner.resolve(edef.name);
        if (exported_only && !is_exported(name)) || !name.starts_with(prefix) {
            continue;
        }
        if seen.insert(name.to_owned()) {
            items.push(CompletionItem {
                label: name.to_owned(),
                kind: Some(CompletionItemKind::ENUM),
                detail: Some("enum".to_owned()),
                ..Default::default()
            });
        }
    }
    for idef in &typed.interfaces {
        if idef.pkg != pkg {
            continue;
        }
        let name = interner.resolve(idef.name);
        if (exported_only && !is_exported(name)) || !name.starts_with(prefix) {
            continue;
        }
        if seen.insert(name.to_owned()) {
            items.push(CompletionItem {
                label: name.to_owned(),
                kind: Some(CompletionItemKind::INTERFACE),
                detail: Some("interface".to_owned()),
                ..Default::default()
            });
        }
    }
    for cdef in &typed.consts {
        if cdef.pkg != pkg {
            continue;
        }
        let name = interner.resolve(cdef.name);
        if (exported_only && !is_exported(name)) || !name.starts_with(prefix) {
            continue;
        }
        if seen.insert(name.to_owned()) {
            items.push(CompletionItem {
                label: name.to_owned(),
                kind: Some(CompletionItemKind::CONSTANT),
                detail: Some(fmt_ty(typed, interner, cdef.ty)),
                ..Default::default()
            });
        }
    }
    for gdef in &typed.globals {
        if gdef.pkg != pkg {
            continue;
        }
        let name = interner.resolve(gdef.name);
        if (exported_only && !is_exported(name)) || !name.starts_with(prefix) {
            continue;
        }
        if seen.insert(name.to_owned()) {
            items.push(CompletionItem {
                label: name.to_owned(),
                kind: Some(CompletionItemKind::VARIABLE),
                detail: Some(fmt_ty(typed, interner, gdef.ty)),
                ..Default::default()
            });
        }
    }
}

// ============================================================================
// Formatting (`textDocument/formatting`)
// ============================================================================

pub fn formatting(text: &str) -> Option<Vec<TextEdit>> {
    let formatted = mink_fmt::format_source(text).ok()?;
    if formatted == text {
        return Some(Vec::new());
    }
    let end = offset_to_position(text, text.len());
    Some(vec![TextEdit {
        range: Range::new(Position::new(0, 0), end),
        new_text: formatted,
    }])
}

// ============================================================================
// Helpers
// ============================================================================

fn fmt_ty(typed: &TypedPackage, interner: &Interner, ty: TyId) -> String {
    typed.types.display(
        ty,
        &typed.structs,
        &typed.enums,
        &typed.newtypes,
        &typed.interfaces,
        interner,
    )
}

fn format_func_sig(typed: &TypedPackage, interner: &Interner, fid: FuncId) -> String {
    let fsig = &typed.functions[fid.index()];
    let name = interner.resolve(fsig.name);
    let mut params = Vec::new();
    match fsig.receiver {
        ReceiverKind::None => {}
        ReceiverKind::Value(_) => params.push("self".to_owned()),
        ReceiverKind::Ptr(_) => params.push("*self".to_owned()),
    }
    for (psym, pty, _) in &fsig.params {
        params.push(format!(
            "{} {}",
            interner.resolve(*psym),
            fmt_ty(typed, interner, *pty)
        ));
    }
    let ret = if fsig.return_ty == TyId::UNIT {
        String::new()
    } else {
        format!(" {}", fmt_ty(typed, interner, fsig.return_ty))
    };
    format!("fn {name}({}){ret}", params.join(", "))
}

fn peel_pointers(types: &mink_types::TypeArena, mut ty: TyId) -> TyId {
    for _ in 0..8 {
        match *types.kind(ty) {
            TyKind::Ptr(inner) => ty = inner,
            _ => break,
        }
    }
    ty
}

fn span_contains(span: Span, file: FileId, offset: u32) -> bool {
    !span.is_dummy() && span.file == file && offset >= span.start && offset <= span.end
}

fn tightest_expr_at(ast: &Ast, file: FileId, offset: u32) -> Option<(ExprId, Span)> {
    let mut best: Option<(ExprId, Span)> = None;
    for idx in 0..ast.exprs.len() {
        let eid = ExprId(idx as u32);
        let sp = ast.expr_span(eid);
        if span_contains(sp, file, offset) && best.is_none_or(|(_, bsp)| sp.len() <= bsp.len()) {
            best = Some((eid, sp));
        }
    }
    best
}

fn tightest_type_at(ast: &Ast, file: FileId, offset: u32) -> Option<(TypeId, Span)> {
    let mut best: Option<(TypeId, Span)> = None;
    for idx in 0..ast.types.len() {
        let tid = TypeId(idx as u32);
        let sp = ast.type_span(tid);
        if span_contains(sp, file, offset) && best.is_none_or(|(_, bsp)| sp.len() <= bsp.len()) {
            best = Some((tid, sp));
        }
    }
    best
}

fn enclosing_func_at(ast: &Ast, typed: &TypedPackage, file: FileId, offset: u32) -> Option<FuncId> {
    let mut best: Option<(FuncId, Span)> = None;
    for (idx, fsig) in typed.functions.iter().enumerate() {
        let Some(body) = fsig.body else {
            continue;
        };
        let sp = ast.stmt_span(body).merge(fsig.name_span);
        if span_contains(sp, file, offset) && best.is_none_or(|(_, bsp)| sp.len() <= bsp.len()) {
            best = Some((FuncId(idx as u32), sp));
        }
    }
    best.map(|(fid, _)| fid)
}

fn ident_prefix_at(text: &str, offset: usize) -> &str {
    let bytes = text.as_bytes();
    let end = offset.min(bytes.len());
    let mut start = end;
    while start > 0 && is_ident_byte(bytes[start - 1]) {
        start -= 1;
    }
    &text[start..end]
}

fn dot_completion_context(text: &str, offset: usize) -> Option<(usize, &str)> {
    let bytes = text.as_bytes();
    let end = offset.min(bytes.len());
    let mut start = end;
    while start > 0 && is_ident_byte(bytes[start - 1]) {
        start -= 1;
    }
    let prefix = &text[start..end];
    if start > 0 && bytes[start - 1] == b'.' {
        let dot_pos = start - 1;
        if dot_pos > 0 {
            return Some((dot_pos - 1, prefix));
        }
    }
    None
}

fn is_ident_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

/// Ensures `SourceMap` import stays used even if future refactors rearrange helpers.
#[allow(dead_code)]
fn _source_map_marker(_: &SourceMap) {}
