//! Untyped AST deep-cloning (for multi-use hygienic `ast_splice`) and reachable
//! helper extraction for isolated compile-time macro JIT compilation.

use std::collections::HashSet;

use mink_ast::{
    Ast, DeclId, DeclKind, ExprId, ExprKind, FieldInitId, IdxRange, MapEntryId, PatternId,
    PatternKind, ReceiverKind, StmtId, StmtKind, TypeId, TypeKind,
};
use mink_span::{Interner, Symbol};

/// Deep-clones an expression subtree in `ast`, allocating fresh `ExprId`s while
/// preserving every node's original `Span` and `SyntaxContext` (essential when a
/// macro splices the same caller argument more than once).
pub(crate) fn clone_expr(ast: &mut Ast, id: ExprId) -> ExprId {
    let kind = ast.expr_kind(id);
    let span = ast.expr_span(id);
    let ctx = ast.expr_context(id);

    let new_kind = match kind {
        ExprKind::IntLit(v) => ExprKind::IntLit(v),
        ExprKind::FloatLit(v) => ExprKind::FloatLit(v),
        ExprKind::BoolLit(v) => ExprKind::BoolLit(v),
        ExprKind::StrLit(s) => ExprKind::StrLit(s),
        ExprKind::Ident(s) => ExprKind::Ident(s),
        ExprKind::SelfValue => ExprKind::SelfValue,
        ExprKind::Error => ExprKind::Error,
        ExprKind::GenericInst { base, args } => {
            let new_base = clone_expr(ast, base);
            ExprKind::GenericInst {
                base: new_base,
                args,
            }
        }
        ExprKind::Tuple(range) => {
            let elems: Vec<ExprId> = ast.expr_slice(range).to_vec();
            let cloned: Vec<ExprId> = elems.into_iter().map(|e| clone_expr(ast, e)).collect();
            let new_range = ast.push_expr_list(&cloned);
            ExprKind::Tuple(new_range)
        }
        ExprKind::StructLit {
            pkg,
            name,
            name_span,
            type_args,
            fields,
        } => {
            let fids: Vec<FieldInitId> = ast.field_init_slice(fields).to_vec();
            let mut new_fids = Vec::with_capacity(fids.len());
            for fid in fids {
                let fnm = ast.field_inits.name()[fid.index()];
                let fnm_span = ast.field_inits.name_span()[fid.index()];
                let fval = ast.field_inits.value()[fid.index()];
                let fspan = ast.field_inits.span()[fid.index()];
                let fctx = ast.field_inits.context()[fid.index()];
                let new_val = clone_expr(ast, fval);
                new_fids.push(ast.push_field_init(fnm, fnm_span, new_val, fspan, fctx));
            }
            let new_fields = ast.push_field_init_list(&new_fids);
            ExprKind::StructLit {
                pkg,
                name,
                name_span,
                type_args,
                fields: new_fields,
            }
        }
        ExprKind::SliceLit { elem_ty, elems } => {
            let ids: Vec<ExprId> = ast.expr_slice(elems).to_vec();
            let cloned: Vec<ExprId> = ids.into_iter().map(|e| clone_expr(ast, e)).collect();
            let new_elems = ast.push_expr_list(&cloned);
            ExprKind::SliceLit {
                elem_ty,
                elems: new_elems,
            }
        }
        ExprKind::MapLit {
            key_ty,
            val_ty,
            entries,
        } => {
            let eids: Vec<MapEntryId> = ast.map_entry_slice(entries).to_vec();
            let mut new_eids = Vec::with_capacity(eids.len());
            for eid in eids {
                let k = ast.map_entries.key()[eid.index()];
                let v = ast.map_entries.value()[eid.index()];
                let espan = ast.map_entries.span()[eid.index()];
                let ectx = ast.map_entries.context()[eid.index()];
                let nk = clone_expr(ast, k);
                let nv = clone_expr(ast, v);
                new_eids.push(ast.push_map_entry(nk, nv, espan, ectx));
            }
            let new_entries = ast.push_map_entry_list(&new_eids);
            ExprKind::MapLit {
                key_ty,
                val_ty,
                entries: new_entries,
            }
        }
        ExprKind::Make { ty, cap } => {
            let new_cap = cap.map(|c| clone_expr(ast, c));
            ExprKind::Make { ty, cap: new_cap }
        }
        ExprKind::Index { base, index } => {
            let nb = clone_expr(ast, base);
            let ni = clone_expr(ast, index);
            ExprKind::Index {
                base: nb,
                index: ni,
            }
        }
        ExprKind::Slice { base, low, high } => {
            let nb = clone_expr(ast, base);
            let nl = low.map(|e| clone_expr(ast, e));
            let nh = high.map(|e| clone_expr(ast, e));
            ExprKind::Slice {
                base: nb,
                low: nl,
                high: nh,
            }
        }
        ExprKind::Field {
            base,
            field,
            field_span,
        } => {
            let nb = clone_expr(ast, base);
            ExprKind::Field {
                base: nb,
                field,
                field_span,
            }
        }
        ExprKind::TupleIndex {
            base,
            index,
            index_span,
        } => {
            let nb = clone_expr(ast, base);
            ExprKind::TupleIndex {
                base: nb,
                index,
                index_span,
            }
        }
        ExprKind::MethodCall {
            receiver,
            method,
            method_span,
            args,
        } => {
            let nr = clone_expr(ast, receiver);
            let arg_ids: Vec<ExprId> = ast.expr_slice(args).to_vec();
            let cloned: Vec<ExprId> = arg_ids.into_iter().map(|a| clone_expr(ast, a)).collect();
            let new_args = ast.push_expr_list(&cloned);
            ExprKind::MethodCall {
                receiver: nr,
                method,
                method_span,
                args: new_args,
            }
        }
        ExprKind::Unary { op, operand } => {
            let no = clone_expr(ast, operand);
            ExprKind::Unary { op, operand: no }
        }
        ExprKind::Binary { op, lhs, rhs } => {
            let nl = clone_expr(ast, lhs);
            let nr = clone_expr(ast, rhs);
            ExprKind::Binary {
                op,
                lhs: nl,
                rhs: nr,
            }
        }
        ExprKind::Call { callee, args } => {
            let nc = clone_expr(ast, callee);
            let arg_ids: Vec<ExprId> = ast.expr_slice(args).to_vec();
            let cloned: Vec<ExprId> = arg_ids.into_iter().map(|a| clone_expr(ast, a)).collect();
            let new_args = ast.push_expr_list(&cloned);
            ExprKind::Call {
                callee: nc,
                args: new_args,
            }
        }
        ExprKind::MacroCall {
            pkg,
            name,
            name_span,
            args,
        } => {
            let arg_ids: Vec<ExprId> = ast.expr_slice(args).to_vec();
            let cloned: Vec<ExprId> = arg_ids.into_iter().map(|a| clone_expr(ast, a)).collect();
            let new_args = ast.push_expr_list(&cloned);
            ExprKind::MacroCall {
                pkg,
                name,
                name_span,
                args: new_args,
            }
        }
        ExprKind::Recv(inner) => {
            let ni = clone_expr(ast, inner);
            ExprKind::Recv(ni)
        }
        ExprKind::Try(inner) => {
            let ni = clone_expr(ast, inner);
            ExprKind::Try(ni)
        }
        ExprKind::Closure {
            params,
            return_type,
            body,
        } => ExprKind::Closure {
            params,
            return_type,
            body,
        },
    };

    ast.push_expr(new_kind, span, ctx)
}

/// Builds a filtered clone of `src_ast` containing ONLY all `DeclKind::Macro`
/// declarations (rewritten as `DeclKind::Func`) plus any helper functions/types/impls
/// transitively referenced by name from those macro bodies.
pub(crate) fn build_macro_jit_ast(src_ast: &Ast) -> Ast {
    let mut jit_ast = src_ast.clone();

    let mut referenced_names: HashSet<Symbol> = HashSet::new();
    let mut macro_decls: HashSet<DeclId> = HashSet::new();

    for pkg in &jit_ast.packages {
        for &did in &pkg.decls {
            if let DeclKind::Macro {
                name,
                name_span,
                params,
                return_type,
                body,
                ..
            } = jit_ast.decl_kind(did)
            {
                macro_decls.insert(did);
                referenced_names.insert(name);
                collect_stmt_names(&jit_ast, body, &mut referenced_names);
                for &pid in jit_ast.param_slice(params) {
                    collect_type_names(
                        &jit_ast,
                        jit_ast.params.ty()[pid.index()],
                        &mut referenced_names,
                    );
                }
                if let Some(rt) = return_type {
                    collect_type_names(&jit_ast, rt, &mut referenced_names);
                }
                // Rewrite `DeclKind::Macro` -> `DeclKind::Func` in the macro-JIT AST.
                jit_ast.decls.kind_mut()[did.index()] = DeclKind::Func {
                    name,
                    name_span,
                    type_params: IdxRange::EMPTY,
                    receiver: ReceiverKind::None,
                    params,
                    return_type,
                    body: Some(body),
                };
            }
        }
    }

    // Transitively include helper functions, structs, enums, interfaces, and impls
    // referenced by name from macro bodies (excluding any decl with unexpanded MacroCalls).
    let mut keep_decls: HashSet<DeclId> = macro_decls.clone();
    loop {
        let prev_count = keep_decls.len();
        for pkg in &jit_ast.packages {
            for &did in &pkg.decls {
                if keep_decls.contains(&did) {
                    continue;
                }
                if decl_contains_macro_call(&jit_ast, did) {
                    continue;
                }
                let matches_ref = match jit_ast.decl_kind(did) {
                    DeclKind::Func { name, .. }
                    | DeclKind::Struct { name, .. }
                    | DeclKind::Enum { name, .. }
                    | DeclKind::Interface { name, .. }
                    | DeclKind::Const { name, .. } => referenced_names.contains(&name),
                    DeclKind::Impl {
                        interface,
                        target_type,
                        ..
                    } => {
                        let mut impl_heads = HashSet::new();
                        collect_type_names(&jit_ast, target_type, &mut impl_heads);
                        if let Some(if_ty) = interface {
                            collect_type_names(&jit_ast, if_ty, &mut impl_heads);
                        }
                        impl_heads.iter().any(|n| referenced_names.contains(n))
                    }
                    DeclKind::Macro { .. } | DeclKind::MacroCall { .. } | DeclKind::Error => false,
                };
                if matches_ref {
                    keep_decls.insert(did);
                    collect_decl_names(&jit_ast, did, &mut referenced_names);
                }
            }
        }
        if keep_decls.len() == prev_count {
            break;
        }
    }

    for pkg in &mut jit_ast.packages {
        pkg.decls.retain(|did| keep_decls.contains(did));
    }
    if let Some(root) = jit_ast.packages.first() {
        jit_ast.top_level = root.decls.clone();
    }

    jit_ast
}

/// Returns `true` if a `DeclKind::Func` mentions `Ast` in its parameter or return types
/// (meaning it is a compile-time-only macro helper that should be omitted from runtime code).
pub(crate) fn decl_uses_ast_type(ast: &Ast, decl_id: DeclId, interner: &Interner) -> bool {
    let DeclKind::Func {
        params,
        return_type,
        ..
    } = ast.decl_kind(decl_id)
    else {
        return false;
    };
    if return_type.is_some_and(|t| type_mentions_ast(ast, t, interner)) {
        return true;
    }
    ast.param_slice(params)
        .iter()
        .any(|&pid| type_mentions_ast(ast, ast.params.ty()[pid.index()], interner))
}

fn type_mentions_ast(ast: &Ast, ty: TypeId, interner: &Interner) -> bool {
    match ast.type_kind(ty) {
        TypeKind::Named(sym) => interner.resolve(sym) == "Ast",
        TypeKind::Ptr(inner) | TypeKind::Slice(inner) | TypeKind::Chan(inner) => {
            type_mentions_ast(ast, inner, interner)
        }
        TypeKind::Map { key, val } => {
            type_mentions_ast(ast, key, interner) || type_mentions_ast(ast, val, interner)
        }
        TypeKind::Tuple(range)
        | TypeKind::Generic { args: range, .. }
        | TypeKind::Qualified { args: range, .. } => ast
            .type_slice(range)
            .iter()
            .any(|&t| type_mentions_ast(ast, t, interner)),
        TypeKind::Func {
            params,
            return_type,
        } => {
            ast.type_slice(params)
                .iter()
                .any(|&t| type_mentions_ast(ast, t, interner))
                || return_type.is_some_and(|rt| type_mentions_ast(ast, rt, interner))
        }
        TypeKind::Assoc { base, .. } => type_mentions_ast(ast, base, interner),
        TypeKind::SelfType | TypeKind::Error => false,
    }
}

fn collect_decl_names(ast: &Ast, did: DeclId, out: &mut HashSet<Symbol>) {
    match ast.decl_kind(did) {
        DeclKind::Func {
            params,
            return_type,
            body,
            ..
        } => {
            for &pid in ast.param_slice(params) {
                collect_type_names(ast, ast.params.ty()[pid.index()], out);
            }
            if let Some(rt) = return_type {
                collect_type_names(ast, rt, out);
            }
            if let Some(b) = body {
                collect_stmt_names(ast, b, out);
            }
        }
        DeclKind::Struct { fields, .. } => {
            for &fid in ast.field_slice(fields) {
                collect_type_names(ast, ast.fields.ty()[fid.index()], out);
            }
        }
        DeclKind::Enum { variants, .. } => {
            for &vid in ast.variant_slice(variants) {
                for &t in ast.type_slice(ast.variants.fields()[vid.index()]) {
                    collect_type_names(ast, t, out);
                }
            }
        }
        DeclKind::Interface { methods, .. } => {
            for &mid in ast.decl_slice(methods) {
                collect_decl_names(ast, mid, out);
            }
        }
        DeclKind::Impl {
            interface,
            target_type,
            assoc_bindings,
            methods,
            ..
        } => {
            collect_type_names(ast, target_type, out);
            if let Some(if_ty) = interface {
                collect_type_names(ast, if_ty, out);
            }
            for &bid in ast.assoc_type_bind_slice(assoc_bindings) {
                collect_type_names(ast, ast.assoc_type_binds.ty()[bid.index()], out);
            }
            for &mid in ast.decl_slice(methods) {
                collect_decl_names(ast, mid, out);
            }
        }
        DeclKind::Const { ty, value, .. } => {
            if let Some(t) = ty {
                collect_type_names(ast, t, out);
            }
            collect_expr_names(ast, value, out);
        }
        DeclKind::Macro { .. } | DeclKind::MacroCall { .. } | DeclKind::Error => {}
    }
}

fn collect_type_names(ast: &Ast, ty: TypeId, out: &mut HashSet<Symbol>) {
    match ast.type_kind(ty) {
        TypeKind::Named(sym) => {
            out.insert(sym);
        }
        TypeKind::Qualified { name, args, .. } => {
            out.insert(name);
            for &t in ast.type_slice(args) {
                collect_type_names(ast, t, out);
            }
        }
        TypeKind::Generic { name, args } => {
            out.insert(name);
            for &t in ast.type_slice(args) {
                collect_type_names(ast, t, out);
            }
        }
        TypeKind::Assoc { base, name, .. } => {
            collect_type_names(ast, base, out);
            out.insert(name);
        }
        TypeKind::Ptr(inner) | TypeKind::Slice(inner) | TypeKind::Chan(inner) => {
            collect_type_names(ast, inner, out)
        }
        TypeKind::Map { key, val } => {
            collect_type_names(ast, key, out);
            collect_type_names(ast, val, out);
        }
        TypeKind::Tuple(elems) => {
            for &t in ast.type_slice(elems) {
                collect_type_names(ast, t, out);
            }
        }
        TypeKind::Func {
            params,
            return_type,
        } => {
            for &t in ast.type_slice(params) {
                collect_type_names(ast, t, out);
            }
            if let Some(rt) = return_type {
                collect_type_names(ast, rt, out);
            }
        }
        TypeKind::SelfType | TypeKind::Error => {}
    }
}

fn collect_stmt_names(ast: &Ast, id: StmtId, out: &mut HashSet<Symbol>) {
    match ast.stmt_kind(id) {
        StmtKind::Block(range) => {
            for &s in ast.stmt_slice(range) {
                collect_stmt_names(ast, s, out);
            }
        }
        StmtKind::ShortVarDecl { init, .. } => collect_expr_names(ast, init, out),
        StmtKind::VarDecl { ty, init, .. } => {
            collect_type_names(ast, ty, out);
            if let Some(e) = init {
                collect_expr_names(ast, e, out);
            }
        }
        StmtKind::Const { ty, value, .. } => {
            if let Some(t) = ty {
                collect_type_names(ast, t, out);
            }
            collect_expr_names(ast, value, out);
        }
        StmtKind::Assign { target, value } | StmtKind::CompoundAssign { target, value, .. } => {
            collect_expr_names(ast, target, out);
            collect_expr_names(ast, value, out);
        }
        StmtKind::Expr(e) | StmtKind::Defer { expr: e } | StmtKind::Go { expr: e } => {
            collect_expr_names(ast, e, out)
        }
        StmtKind::Send { chan, value } => {
            collect_expr_names(ast, chan, out);
            collect_expr_names(ast, value, out);
        }
        StmtKind::Select { arms } => {
            for &aid in ast.select_arm_slice(arms) {
                match ast.select_arms.kind()[aid.index()] {
                    mink_ast::SelectArmKind::Recv { chan, .. } => {
                        collect_expr_names(ast, chan, out);
                    }
                    mink_ast::SelectArmKind::Send { chan, value } => {
                        collect_expr_names(ast, chan, out);
                        collect_expr_names(ast, value, out);
                    }
                    mink_ast::SelectArmKind::Default => {}
                }
                collect_stmt_names(ast, ast.select_arms.body()[aid.index()], out);
            }
        }
        StmtKind::If {
            cond,
            then_block,
            else_branch,
        } => {
            collect_expr_names(ast, cond, out);
            collect_stmt_names(ast, then_block, out);
            if let Some(eb) = else_branch {
                collect_stmt_names(ast, eb, out);
            }
        }
        StmtKind::Match { scrutinee, arms } => {
            collect_expr_names(ast, scrutinee, out);
            for &aid in ast.match_arm_slice(arms) {
                collect_pat_names(ast, ast.match_arms.pattern()[aid.index()], out);
                collect_stmt_names(ast, ast.match_arms.body()[aid.index()], out);
            }
        }
        StmtKind::For {
            init,
            cond,
            post,
            body,
        } => {
            if let Some(i) = init {
                collect_stmt_names(ast, i, out);
            }
            if let Some(c) = cond {
                collect_expr_names(ast, c, out);
            }
            collect_stmt_names(ast, body, out);
            if let Some(p) = post {
                collect_stmt_names(ast, p, out);
            }
        }
        StmtKind::ForRange { iter, body, .. } => {
            collect_expr_names(ast, iter, out);
            collect_stmt_names(ast, body, out);
        }
        StmtKind::Return(e) => {
            if let Some(expr) = e {
                collect_expr_names(ast, expr, out);
            }
        }
        StmtKind::MacroCall { args, .. } => {
            for &a in ast.expr_slice(args) {
                collect_expr_names(ast, a, out);
            }
        }
        StmtKind::Break | StmtKind::Continue | StmtKind::Error => {}
    }
}

fn collect_pat_names(ast: &Ast, id: PatternId, out: &mut HashSet<Symbol>) {
    if let PatternKind::Variant {
        enum_name, args, ..
    } = ast.pattern_kind(id)
    {
        if let Some(en) = enum_name {
            out.insert(en);
        }
        for &p in ast.pattern_slice(args) {
            collect_pat_names(ast, p, out);
        }
    }
}

fn collect_expr_names(ast: &Ast, id: ExprId, out: &mut HashSet<Symbol>) {
    match ast.expr_kind(id) {
        ExprKind::Ident(sym) => {
            out.insert(sym);
        }
        ExprKind::StructLit {
            name,
            type_args,
            fields,
            ..
        } => {
            out.insert(name);
            for &t in ast.type_slice(type_args) {
                collect_type_names(ast, t, out);
            }
            for &fid in ast.field_init_slice(fields) {
                collect_expr_names(ast, ast.field_inits.value()[fid.index()], out);
            }
        }
        ExprKind::GenericInst { base, args } => {
            collect_expr_names(ast, base, out);
            for &t in ast.type_slice(args) {
                collect_type_names(ast, t, out);
            }
        }
        ExprKind::Tuple(elems) => {
            for &e in ast.expr_slice(elems) {
                collect_expr_names(ast, e, out);
            }
        }
        ExprKind::SliceLit { elem_ty, elems } => {
            collect_type_names(ast, elem_ty, out);
            for &e in ast.expr_slice(elems) {
                collect_expr_names(ast, e, out);
            }
        }
        ExprKind::MapLit {
            key_ty,
            val_ty,
            entries,
        } => {
            collect_type_names(ast, key_ty, out);
            collect_type_names(ast, val_ty, out);
            for &eid in ast.map_entry_slice(entries) {
                collect_expr_names(ast, ast.map_entries.key()[eid.index()], out);
                collect_expr_names(ast, ast.map_entries.value()[eid.index()], out);
            }
        }
        ExprKind::Make { ty, cap } => {
            collect_type_names(ast, ty, out);
            if let Some(c) = cap {
                collect_expr_names(ast, c, out);
            }
        }
        ExprKind::Index { base, index } => {
            collect_expr_names(ast, base, out);
            collect_expr_names(ast, index, out);
        }
        ExprKind::Slice { base, low, high } => {
            collect_expr_names(ast, base, out);
            if let Some(l) = low {
                collect_expr_names(ast, l, out);
            }
            if let Some(h) = high {
                collect_expr_names(ast, h, out);
            }
        }
        ExprKind::Field { base, field, .. } => {
            collect_expr_names(ast, base, out);
            out.insert(field);
        }
        ExprKind::TupleIndex { base, .. }
        | ExprKind::Unary { operand: base, .. }
        | ExprKind::Recv(base)
        | ExprKind::Try(base) => collect_expr_names(ast, base, out),
        ExprKind::MethodCall {
            receiver,
            method,
            args,
            ..
        } => {
            collect_expr_names(ast, receiver, out);
            out.insert(method);
            for &a in ast.expr_slice(args) {
                collect_expr_names(ast, a, out);
            }
        }
        ExprKind::Binary { lhs, rhs, .. } => {
            collect_expr_names(ast, lhs, out);
            collect_expr_names(ast, rhs, out);
        }
        ExprKind::Call { callee, args } => {
            collect_expr_names(ast, callee, out);
            for &a in ast.expr_slice(args) {
                collect_expr_names(ast, a, out);
            }
        }
        ExprKind::Closure {
            params,
            return_type,
            body,
        } => {
            for &pid in ast.param_slice(params) {
                collect_type_names(ast, ast.params.ty()[pid.index()], out);
            }
            if let Some(rt) = return_type {
                collect_type_names(ast, rt, out);
            }
            collect_stmt_names(ast, body, out);
        }
        ExprKind::MacroCall { args, .. } => {
            for &a in ast.expr_slice(args) {
                collect_expr_names(ast, a, out);
            }
        }
        ExprKind::IntLit(_)
        | ExprKind::FloatLit(_)
        | ExprKind::BoolLit(_)
        | ExprKind::StrLit(_)
        | ExprKind::SelfValue
        | ExprKind::Error => {}
    }
}

fn decl_contains_macro_call(ast: &Ast, did: DeclId) -> bool {
    match ast.decl_kind(did) {
        DeclKind::MacroCall { .. } => true,
        DeclKind::Func { body: Some(b), .. } => stmt_contains_macro_call(ast, b),
        DeclKind::Impl { methods, .. } => ast
            .decl_slice(methods)
            .iter()
            .any(|&m| decl_contains_macro_call(ast, m)),
        _ => false,
    }
}

fn stmt_contains_macro_call(ast: &Ast, id: StmtId) -> bool {
    match ast.stmt_kind(id) {
        StmtKind::MacroCall { .. } => true,
        StmtKind::Block(range) => ast
            .stmt_slice(range)
            .iter()
            .any(|&s| stmt_contains_macro_call(ast, s)),
        StmtKind::ShortVarDecl { init, .. } => expr_contains_macro_call(ast, init),
        StmtKind::VarDecl { init, .. } => init.is_some_and(|e| expr_contains_macro_call(ast, e)),
        StmtKind::Const { value, .. } => expr_contains_macro_call(ast, value),
        StmtKind::Assign { target, value } | StmtKind::CompoundAssign { target, value, .. } => {
            expr_contains_macro_call(ast, target) || expr_contains_macro_call(ast, value)
        }
        StmtKind::Expr(e) | StmtKind::Defer { expr: e } | StmtKind::Go { expr: e } => {
            expr_contains_macro_call(ast, e)
        }
        StmtKind::Send { chan, value } => {
            expr_contains_macro_call(ast, chan) || expr_contains_macro_call(ast, value)
        }
        StmtKind::Select { arms } => ast.select_arm_slice(arms).iter().any(|&a| {
            let arm_hit = match ast.select_arms.kind()[a.index()] {
                mink_ast::SelectArmKind::Recv { chan, .. } => expr_contains_macro_call(ast, chan),
                mink_ast::SelectArmKind::Send { chan, value } => {
                    expr_contains_macro_call(ast, chan) || expr_contains_macro_call(ast, value)
                }
                mink_ast::SelectArmKind::Default => false,
            };
            arm_hit || stmt_contains_macro_call(ast, ast.select_arms.body()[a.index()])
        }),
        StmtKind::If {
            cond,
            then_block,
            else_branch,
        } => {
            expr_contains_macro_call(ast, cond)
                || stmt_contains_macro_call(ast, then_block)
                || else_branch.is_some_and(|eb| stmt_contains_macro_call(ast, eb))
        }
        StmtKind::Match { scrutinee, arms } => {
            expr_contains_macro_call(ast, scrutinee)
                || ast
                    .match_arm_slice(arms)
                    .iter()
                    .any(|&a| stmt_contains_macro_call(ast, ast.match_arms.body()[a.index()]))
        }
        StmtKind::For {
            init,
            cond,
            post,
            body,
        } => {
            init.is_some_and(|i| stmt_contains_macro_call(ast, i))
                || cond.is_some_and(|c| expr_contains_macro_call(ast, c))
                || stmt_contains_macro_call(ast, body)
                || post.is_some_and(|p| stmt_contains_macro_call(ast, p))
        }
        StmtKind::ForRange { iter, body, .. } => {
            expr_contains_macro_call(ast, iter) || stmt_contains_macro_call(ast, body)
        }
        StmtKind::Return(e) => e.is_some_and(|x| expr_contains_macro_call(ast, x)),
        StmtKind::Break | StmtKind::Continue | StmtKind::Error => false,
    }
}

fn expr_contains_macro_call(ast: &Ast, id: ExprId) -> bool {
    match ast.expr_kind(id) {
        ExprKind::MacroCall { .. } => true,
        ExprKind::GenericInst { base, .. }
        | ExprKind::Field { base, .. }
        | ExprKind::TupleIndex { base, .. }
        | ExprKind::Unary { operand: base, .. }
        | ExprKind::Recv(base)
        | ExprKind::Try(base) => expr_contains_macro_call(ast, base),
        ExprKind::Tuple(r) | ExprKind::SliceLit { elems: r, .. } => ast
            .expr_slice(r)
            .iter()
            .any(|&e| expr_contains_macro_call(ast, e)),
        ExprKind::StructLit { fields, .. } => ast
            .field_init_slice(fields)
            .iter()
            .any(|&fid| expr_contains_macro_call(ast, ast.field_inits.value()[fid.index()])),
        ExprKind::MapLit { entries, .. } => ast.map_entry_slice(entries).iter().any(|&eid| {
            expr_contains_macro_call(ast, ast.map_entries.key()[eid.index()])
                || expr_contains_macro_call(ast, ast.map_entries.value()[eid.index()])
        }),
        ExprKind::Make { cap, .. } => cap.is_some_and(|c| expr_contains_macro_call(ast, c)),
        ExprKind::Index { base, index } => {
            expr_contains_macro_call(ast, base) || expr_contains_macro_call(ast, index)
        }
        ExprKind::Slice { base, low, high } => {
            expr_contains_macro_call(ast, base)
                || low.is_some_and(|l| expr_contains_macro_call(ast, l))
                || high.is_some_and(|h| expr_contains_macro_call(ast, h))
        }
        ExprKind::MethodCall { receiver, args, .. } => {
            expr_contains_macro_call(ast, receiver)
                || ast
                    .expr_slice(args)
                    .iter()
                    .any(|&a| expr_contains_macro_call(ast, a))
        }
        ExprKind::Binary { lhs, rhs, .. } => {
            expr_contains_macro_call(ast, lhs) || expr_contains_macro_call(ast, rhs)
        }
        ExprKind::Call { callee, args } => {
            expr_contains_macro_call(ast, callee)
                || ast
                    .expr_slice(args)
                    .iter()
                    .any(|&a| expr_contains_macro_call(ast, a))
        }
        ExprKind::Closure { body, .. } => stmt_contains_macro_call(ast, body),
        ExprKind::IntLit(_)
        | ExprKind::FloatLit(_)
        | ExprKind::BoolLit(_)
        | ExprKind::StrLit(_)
        | ExprKind::Ident(_)
        | ExprKind::SelfValue
        | ExprKind::Error => false,
    }
}
