use std::collections::{HashMap, HashSet};

use mink_span::Symbol;

use crate::{ImplId, InterfaceId, InterfaceImpl, TyId, TyKind, TypeArena};

/// 2x `mink-sema::find_interface_impl`'s recursion limit (32) so valid chained
/// generic instantiations in `mink-mono`/`mink-mir` resolve cleanly while
/// non-repeating infinite expansions (`Grow[Grow[T]].Out`) still halt rapidly.
const MAX_ASSOC_SUBST_DEPTH: usize = 64;
/// Caps total distinct `(base, interface, name)` expansions per top-level call
/// to stop non-memoizable exponential unique-key blowups (`(TagA[T].Out, TagB[T].Out)`).
const MAX_ASSOC_SUBST_STEPS: usize = 4096;

type AssocKey = (TyId, InterfaceId, Symbol);

struct SubstCtx<'a> {
    impls: &'a [InterfaceImpl],
    assoc_memo: HashMap<AssocKey, Option<TyId>>,
    active: HashSet<AssocKey>,
    steps: usize,
    overflowed: bool,
    used_impls: Option<&'a mut Vec<ImplId>>,
}

impl<'a> SubstCtx<'a> {
    fn new(impls: &'a [InterfaceImpl], used_impls: Option<&'a mut Vec<ImplId>>) -> Self {
        Self {
            impls,
            assoc_memo: HashMap::new(),
            active: HashSet::new(),
            steps: 0,
            overflowed: false,
            used_impls,
        }
    }
}

/// Substitutes generic `TyKind::Param(idx, _)` with `type_args[idx]` and resolves
/// `TyKind::Assoc { base, interface, name }` when `base` matches an `InterfaceImpl`.
///
/// Returns `(resolved_ty, overflowed)`. When an associated-type cycle or depth/step
/// limit is hit, collapses the entire result immediately to `(TyId::ERROR, true)`
/// without allocating partial compound types.
pub fn substitute_ty_checked(
    types: &mut TypeArena,
    ty: TyId,
    type_args: &[TyId],
    impls: &[InterfaceImpl],
) -> (TyId, bool) {
    substitute_ty_checked_inner(types, ty, type_args, impls, None)
}

/// Like [`substitute_ty_checked`], also appending every [`ImplId`] whose associated
/// types were consulted into `used_impls`.
pub fn substitute_ty_checked_with_impls(
    types: &mut TypeArena,
    ty: TyId,
    type_args: &[TyId],
    impls: &[InterfaceImpl],
    used_impls: &mut Vec<ImplId>,
) -> (TyId, bool) {
    substitute_ty_checked_inner(types, ty, type_args, impls, Some(used_impls))
}

fn substitute_ty_checked_inner(
    types: &mut TypeArena,
    ty: TyId,
    type_args: &[TyId],
    impls: &[InterfaceImpl],
    used_impls: Option<&mut Vec<ImplId>>,
) -> (TyId, bool) {
    match types.kind(ty) {
        TyKind::Param(idx, _) => {
            let idx = *idx as usize;
            return (type_args.get(idx).copied().unwrap_or(ty), false);
        }
        TyKind::Unit
        | TyKind::Bool
        | TyKind::Int
        | TyKind::Uint
        | TyKind::I8
        | TyKind::I16
        | TyKind::I32
        | TyKind::I64
        | TyKind::U8
        | TyKind::U16
        | TyKind::U32
        | TyKind::U64
        | TyKind::F32
        | TyKind::F64
        | TyKind::String
        | TyKind::Ast
        | TyKind::Interface(_)
        | TyKind::IntVar(_)
        | TyKind::FloatVar(_)
        | TyKind::TypeVar(_)
        | TyKind::Error => return (ty, false),
        _ => {}
    }

    let mut ctx = SubstCtx::new(impls, used_impls);
    let mut sub_memo = HashMap::new();
    let res = substitute_ty_inner(types, ty, type_args, &mut ctx, &mut sub_memo, 0);
    if ctx.overflowed {
        (TyId::ERROR, true)
    } else {
        (res, false)
    }
}

/// Substitutes generic `TyKind::Param(idx, _)` with `type_args[idx]` and resolves
/// `TyKind::Assoc { base, interface, name }` when `base` matches an `InterfaceImpl`.
pub fn substitute_ty(
    types: &mut TypeArena,
    ty: TyId,
    type_args: &[TyId],
    impls: &[InterfaceImpl],
) -> TyId {
    substitute_ty_checked(types, ty, type_args, impls).0
}

fn substitute_ty_inner(
    types: &mut TypeArena,
    ty: TyId,
    type_args: &[TyId],
    ctx: &mut SubstCtx<'_>,
    sub_memo: &mut HashMap<TyId, TyId>,
    depth: usize,
) -> TyId {
    if ctx.overflowed {
        return TyId::ERROR;
    }
    if let Some(&cached) = sub_memo.get(&ty) {
        return cached;
    }

    let res = match types.kind(ty).clone() {
        TyKind::Param(idx, _) => type_args.get(idx as usize).copied().unwrap_or(ty),
        TyKind::Ptr(inner) => {
            let s = substitute_ty_inner(types, inner, type_args, ctx, sub_memo, depth);
            if ctx.overflowed {
                return TyId::ERROR;
            }
            if s == inner { ty } else { types.ptr(s) }
        }
        TyKind::Slice(elem) => {
            let s = substitute_ty_inner(types, elem, type_args, ctx, sub_memo, depth);
            if ctx.overflowed {
                return TyId::ERROR;
            }
            if s == elem { ty } else { types.slice_ty(s) }
        }
        TyKind::Array(elem, len) => {
            let s = substitute_ty_inner(types, elem, type_args, ctx, sub_memo, depth);
            if ctx.overflowed {
                return TyId::ERROR;
            }
            if s == elem {
                ty
            } else {
                types.array_ty(s, len)
            }
        }
        TyKind::Map(k, v) => {
            let sk = substitute_ty_inner(types, k, type_args, ctx, sub_memo, depth);
            if ctx.overflowed {
                return TyId::ERROR;
            }
            let sv = substitute_ty_inner(types, v, type_args, ctx, sub_memo, depth);
            if ctx.overflowed {
                return TyId::ERROR;
            }
            if sk == k && sv == v {
                ty
            } else {
                types.map_ty(sk, sv)
            }
        }
        TyKind::Chan(elem) => {
            let s = substitute_ty_inner(types, elem, type_args, ctx, sub_memo, depth);
            if ctx.overflowed {
                return TyId::ERROR;
            }
            if s == elem { ty } else { types.chan_ty(s) }
        }
        TyKind::Option(inner) => {
            let s = substitute_ty_inner(types, inner, type_args, ctx, sub_memo, depth);
            if ctx.overflowed {
                return TyId::ERROR;
            }
            if s == inner { ty } else { types.option_ty(s) }
        }
        TyKind::Result(ok, err) => {
            let so = substitute_ty_inner(types, ok, type_args, ctx, sub_memo, depth);
            if ctx.overflowed {
                return TyId::ERROR;
            }
            let se = substitute_ty_inner(types, err, type_args, ctx, sub_memo, depth);
            if ctx.overflowed {
                return TyId::ERROR;
            }
            if so == ok && se == err {
                ty
            } else {
                types.result_ty(so, se)
            }
        }
        TyKind::Struct(sid, args) => {
            let mut changed = false;
            let mut new_args = Vec::with_capacity(args.len());
            for a in args {
                let s = substitute_ty_inner(types, a, type_args, ctx, sub_memo, depth);
                if ctx.overflowed {
                    return TyId::ERROR;
                }
                if s != a {
                    changed = true;
                }
                new_args.push(s);
            }
            if changed {
                types.struct_ty(sid, new_args)
            } else {
                ty
            }
        }
        TyKind::Enum(eid, args) => {
            let mut changed = false;
            let mut new_args = Vec::with_capacity(args.len());
            for a in args {
                let s = substitute_ty_inner(types, a, type_args, ctx, sub_memo, depth);
                if ctx.overflowed {
                    return TyId::ERROR;
                }
                if s != a {
                    changed = true;
                }
                new_args.push(s);
            }
            if changed {
                types.enum_ty(eid, new_args)
            } else {
                ty
            }
        }
        TyKind::Newtype(nid, args) => {
            let mut changed = false;
            let mut new_args = Vec::with_capacity(args.len());
            for a in args {
                let s = substitute_ty_inner(types, a, type_args, ctx, sub_memo, depth);
                if ctx.overflowed {
                    return TyId::ERROR;
                }
                if s != a {
                    changed = true;
                }
                new_args.push(s);
            }
            if changed {
                types.newtype_ty(nid, new_args)
            } else {
                ty
            }
        }
        TyKind::Tuple(elems) => {
            let mut changed = false;
            let mut new_elems = Vec::with_capacity(elems.len());
            for e in elems {
                let s = substitute_ty_inner(types, e, type_args, ctx, sub_memo, depth);
                if ctx.overflowed {
                    return TyId::ERROR;
                }
                if s != e {
                    changed = true;
                }
                new_elems.push(s);
            }
            if changed { types.tuple(new_elems) } else { ty }
        }
        TyKind::Func {
            params,
            ret,
            variadic,
        } => {
            let mut changed = false;
            let mut new_params = Vec::with_capacity(params.len());
            for p in params {
                let s = substitute_ty_inner(types, p, type_args, ctx, sub_memo, depth);
                if ctx.overflowed {
                    return TyId::ERROR;
                }
                if s != p {
                    changed = true;
                }
                new_params.push(s);
            }
            let new_ret = substitute_ty_inner(types, ret, type_args, ctx, sub_memo, depth);
            if ctx.overflowed {
                return TyId::ERROR;
            }
            if new_ret != ret {
                changed = true;
            }
            if changed {
                types.func_ty_variadic(new_params, new_ret, variadic)
            } else {
                ty
            }
        }
        TyKind::Assoc {
            base,
            interface,
            name,
        } => {
            let sub_base = substitute_ty_inner(types, base, type_args, ctx, sub_memo, depth);
            if ctx.overflowed || sub_base == TyId::ERROR {
                return TyId::ERROR;
            }
            let resolved = resolve_assoc_type_inner(types, sub_base, interface, name, ctx, depth);
            if ctx.overflowed {
                return TyId::ERROR;
            }
            match resolved {
                Some(r) => r,
                None if sub_base == base => ty,
                None => types.assoc(sub_base, interface, name),
            }
        }
        _ => ty,
    };

    if !ctx.overflowed {
        sub_memo.insert(ty, res);
    }
    res
}

/// Attempts to match a concrete `concrete_ty` against a possibly-generic `pattern_ty`
/// (from an `impl[T] Interface for Box[T]`) and returns the matched `type_args` on success.
pub fn match_impl_target(
    types: &TypeArena,
    pattern_ty: TyId,
    concrete_ty: TyId,
    param_count: usize,
) -> Option<Vec<TyId>> {
    if param_count == 0 {
        return (pattern_ty == concrete_ty).then(Vec::new);
    }
    let mut bindings: Vec<Option<TyId>> = vec![None; param_count];
    let mut visited: HashSet<(TyId, TyId)> = HashSet::new();
    if match_ty_inner(types, pattern_ty, concrete_ty, &mut bindings, &mut visited) {
        bindings.into_iter().collect()
    } else {
        None
    }
}

fn match_ty_inner(
    types: &TypeArena,
    pattern: TyId,
    concrete: TyId,
    bindings: &mut [Option<TyId>],
    visited: &mut HashSet<(TyId, TyId)>,
) -> bool {
    if bindings.is_empty() {
        return pattern == concrete;
    }
    if let TyKind::Param(idx, _) = types.kind(pattern) {
        let slot = &mut bindings[*idx as usize];
        return match *slot {
            Some(existing) => existing == concrete,
            None => {
                *slot = Some(concrete);
                true
            }
        };
    }
    if visited.contains(&(pattern, concrete)) {
        return true;
    }
    let matched = match (types.kind(pattern), types.kind(concrete)) {
        (TyKind::Ptr(pa), TyKind::Ptr(pb))
        | (TyKind::Slice(pa), TyKind::Slice(pb))
        | (TyKind::Chan(pa), TyKind::Chan(pb))
        | (TyKind::Option(pa), TyKind::Option(pb)) => {
            match_ty_inner(types, *pa, *pb, bindings, visited)
        }
        (TyKind::Array(ea, la), TyKind::Array(eb, lb)) if la == lb => {
            match_ty_inner(types, *ea, *eb, bindings, visited)
        }
        (TyKind::Map(ka, va), TyKind::Map(kb, vb))
        | (TyKind::Result(ka, va), TyKind::Result(kb, vb)) => {
            match_ty_inner(types, *ka, *kb, bindings, visited)
                && match_ty_inner(types, *va, *vb, bindings, visited)
        }
        (TyKind::Struct(sa, aa), TyKind::Struct(sb, ab)) if sa == sb && aa.len() == ab.len() => aa
            .iter()
            .zip(ab)
            .all(|(&x, &y)| match_ty_inner(types, x, y, bindings, visited)),
        (TyKind::Enum(ea, aa), TyKind::Enum(eb, ab)) if ea == eb && aa.len() == ab.len() => aa
            .iter()
            .zip(ab)
            .all(|(&x, &y)| match_ty_inner(types, x, y, bindings, visited)),
        (TyKind::Newtype(na, aa), TyKind::Newtype(nb, ab)) if na == nb && aa.len() == ab.len() => {
            aa.iter()
                .zip(ab)
                .all(|(&x, &y)| match_ty_inner(types, x, y, bindings, visited))
        }
        (TyKind::Tuple(aa), TyKind::Tuple(ab)) if aa.len() == ab.len() => aa
            .iter()
            .zip(ab)
            .all(|(&x, &y)| match_ty_inner(types, x, y, bindings, visited)),
        (
            TyKind::Func {
                params: pa,
                ret: ra,
                variadic: va,
            },
            TyKind::Func {
                params: pb,
                ret: rb,
                variadic: vb,
            },
        ) if pa.len() == pb.len() && va == vb => {
            pa.iter()
                .zip(pb)
                .all(|(&x, &y)| match_ty_inner(types, x, y, bindings, visited))
                && match_ty_inner(types, *ra, *rb, bindings, visited)
        }
        _ => pattern == concrete,
    };
    if matched {
        visited.insert((pattern, concrete));
    }
    matched
}

/// Resolves `base.name` for a given `interface` using registered `InterfaceImpl`s,
/// signaling whether cycle detection or depth/step limits were exceeded.
pub fn resolve_assoc_type_checked(
    types: &mut TypeArena,
    base: TyId,
    interface: InterfaceId,
    name: Symbol,
    impls: &[InterfaceImpl],
) -> (Option<TyId>, bool) {
    resolve_assoc_type_checked_inner(types, base, interface, name, impls, None)
}

/// Like [`resolve_assoc_type_checked`], also appending every [`ImplId`] whose associated
/// types were consulted into `used_impls`.
pub fn resolve_assoc_type_checked_with_impls(
    types: &mut TypeArena,
    base: TyId,
    interface: InterfaceId,
    name: Symbol,
    impls: &[InterfaceImpl],
    used_impls: &mut Vec<ImplId>,
) -> (Option<TyId>, bool) {
    resolve_assoc_type_checked_inner(types, base, interface, name, impls, Some(used_impls))
}

fn resolve_assoc_type_checked_inner(
    types: &mut TypeArena,
    base: TyId,
    interface: InterfaceId,
    name: Symbol,
    impls: &[InterfaceImpl],
    used_impls: Option<&mut Vec<ImplId>>,
) -> (Option<TyId>, bool) {
    let mut ctx = SubstCtx::new(impls, used_impls);
    let res = resolve_assoc_type_inner(types, base, interface, name, &mut ctx, 0);
    if ctx.overflowed {
        (Some(TyId::ERROR), true)
    } else {
        (res, false)
    }
}

/// Resolves `base.name` for a given `interface` using registered `InterfaceImpl`s.
pub fn resolve_assoc_type(
    types: &mut TypeArena,
    base: TyId,
    interface: InterfaceId,
    name: Symbol,
    impls: &[InterfaceImpl],
) -> Option<TyId> {
    resolve_assoc_type_checked(types, base, interface, name, impls).0
}

fn resolve_assoc_type_inner(
    types: &mut TypeArena,
    base: TyId,
    interface: InterfaceId,
    name: Symbol,
    ctx: &mut SubstCtx<'_>,
    depth: usize,
) -> Option<TyId> {
    if ctx.overflowed {
        return Some(TyId::ERROR);
    }
    let key: AssocKey = (base, interface, name);
    if let Some(&cached) = ctx.assoc_memo.get(&key) {
        return cached;
    }
    if ctx.active.contains(&key) {
        ctx.overflowed = true;
        return Some(TyId::ERROR);
    }
    if depth >= MAX_ASSOC_SUBST_DEPTH || ctx.steps >= MAX_ASSOC_SUBST_STEPS {
        ctx.overflowed = true;
        return Some(TyId::ERROR);
    }

    for imp in ctx.impls {
        if imp.interface != interface || imp.target_ty == TyId::ERROR {
            continue;
        }
        if let Some(matched_args) =
            match_impl_target(types, imp.target_ty, base, imp.type_params.len())
            && let Some(&raw_assoc) = imp.assoc_types.get(&name)
        {
            if let Some(used) = ctx.used_impls.as_deref_mut() {
                used.push(imp.id);
            }
            ctx.steps += 1;
            ctx.active.insert(key);
            let mut inner_sub_memo = HashMap::new();
            let resolved = substitute_ty_inner(
                types,
                raw_assoc,
                &matched_args,
                ctx,
                &mut inner_sub_memo,
                depth + 1,
            );
            ctx.active.remove(&key);
            if ctx.overflowed {
                return Some(TyId::ERROR);
            }
            ctx.assoc_memo.insert(key, Some(resolved));
            return Some(resolved);
        }
    }
    ctx.assoc_memo.insert(key, None);
    None
}

/// Substitutes an interface signature's `Self` (`Param(0, _)`) with `target_ty`, and
/// replaces `Self.Assoc` (`Assoc { base: Param(0, _), interface, name }`) using `assoc_map`
/// (or re-projects `Assoc { base: target_ty, interface, name }` when `assoc_map` does not bind it).
pub fn substitute_self_and_assoc(
    types: &mut TypeArena,
    ty: TyId,
    target_ty: TyId,
    interface: InterfaceId,
    assoc_map: &HashMap<Symbol, TyId>,
) -> TyId {
    substitute_self_assoc_and_method_params(types, ty, target_ty, interface, assoc_map, &[])
}

/// Substitutes an interface method signature's `Self` (`Param(0, _)`) with `target_ty`,
/// method-local type parameters (`Param(idx >= 1, _)`) with `method_param_subst[idx - 1]`,
/// and `Self.Assoc` (`Assoc { base: Param(0, _), interface, name }`) using `assoc_map`
/// (recursing into superinterface `Self.SuperAssoc` and method-param `U.Assoc` projections).
pub fn substitute_self_assoc_and_method_params(
    types: &mut TypeArena,
    ty: TyId,
    target_ty: TyId,
    interface: InterfaceId,
    assoc_map: &HashMap<Symbol, TyId>,
    method_param_subst: &[TyId],
) -> TyId {
    match types.kind(ty) {
        TyKind::Param(0, _) => return target_ty,
        TyKind::Param(idx, _) => {
            return method_param_subst
                .get((*idx - 1) as usize)
                .copied()
                .unwrap_or(ty);
        }
        TyKind::Unit
        | TyKind::Bool
        | TyKind::Int
        | TyKind::Uint
        | TyKind::I8
        | TyKind::I16
        | TyKind::I32
        | TyKind::I64
        | TyKind::U8
        | TyKind::U16
        | TyKind::U32
        | TyKind::U64
        | TyKind::F32
        | TyKind::F64
        | TyKind::String
        | TyKind::Ast
        | TyKind::Interface(_)
        | TyKind::IntVar(_)
        | TyKind::FloatVar(_)
        | TyKind::TypeVar(_)
        | TyKind::Error => return ty,
        _ => {}
    }
    let mut memo = HashMap::new();
    substitute_self_assoc_and_method_params_inner(
        types,
        ty,
        target_ty,
        interface,
        assoc_map,
        method_param_subst,
        &mut memo,
    )
}

fn substitute_self_assoc_and_method_params_inner(
    types: &mut TypeArena,
    ty: TyId,
    target_ty: TyId,
    interface: InterfaceId,
    assoc_map: &HashMap<Symbol, TyId>,
    method_param_subst: &[TyId],
    memo: &mut HashMap<TyId, TyId>,
) -> TyId {
    if let Some(&cached) = memo.get(&ty) {
        return cached;
    }
    let res = match types.kind(ty).clone() {
        TyKind::Param(0, _) => target_ty,
        TyKind::Param(idx, _) => method_param_subst
            .get((idx - 1) as usize)
            .copied()
            .unwrap_or(ty),
        TyKind::Assoc {
            base,
            interface: iid,
            name,
        } => {
            if iid == interface && matches!(types.kind(base), TyKind::Param(0, _)) {
                if let Some(&bound) = assoc_map.get(&name) {
                    bound
                } else {
                    types.assoc(target_ty, iid, name)
                }
            } else {
                let sub_base = substitute_self_assoc_and_method_params_inner(
                    types,
                    base,
                    target_ty,
                    interface,
                    assoc_map,
                    method_param_subst,
                    memo,
                );
                if sub_base == base {
                    ty
                } else {
                    types.assoc(sub_base, iid, name)
                }
            }
        }
        TyKind::Ptr(inner) => {
            let s = substitute_self_assoc_and_method_params_inner(
                types,
                inner,
                target_ty,
                interface,
                assoc_map,
                method_param_subst,
                memo,
            );
            if s == inner { ty } else { types.ptr(s) }
        }
        TyKind::Slice(elem) => {
            let s = substitute_self_assoc_and_method_params_inner(
                types,
                elem,
                target_ty,
                interface,
                assoc_map,
                method_param_subst,
                memo,
            );
            if s == elem { ty } else { types.slice_ty(s) }
        }
        TyKind::Array(elem, len) => {
            let s = substitute_self_assoc_and_method_params_inner(
                types,
                elem,
                target_ty,
                interface,
                assoc_map,
                method_param_subst,
                memo,
            );
            if s == elem {
                ty
            } else {
                types.array_ty(s, len)
            }
        }
        TyKind::Map(k, v) => {
            let sk = substitute_self_assoc_and_method_params_inner(
                types,
                k,
                target_ty,
                interface,
                assoc_map,
                method_param_subst,
                memo,
            );
            let sv = substitute_self_assoc_and_method_params_inner(
                types,
                v,
                target_ty,
                interface,
                assoc_map,
                method_param_subst,
                memo,
            );
            if sk == k && sv == v {
                ty
            } else {
                types.map_ty(sk, sv)
            }
        }
        TyKind::Chan(elem) => {
            let s = substitute_self_assoc_and_method_params_inner(
                types,
                elem,
                target_ty,
                interface,
                assoc_map,
                method_param_subst,
                memo,
            );
            if s == elem { ty } else { types.chan_ty(s) }
        }
        TyKind::Option(inner) => {
            let s = substitute_self_assoc_and_method_params_inner(
                types,
                inner,
                target_ty,
                interface,
                assoc_map,
                method_param_subst,
                memo,
            );
            if s == inner { ty } else { types.option_ty(s) }
        }
        TyKind::Result(ok, err) => {
            let so = substitute_self_assoc_and_method_params_inner(
                types,
                ok,
                target_ty,
                interface,
                assoc_map,
                method_param_subst,
                memo,
            );
            let se = substitute_self_assoc_and_method_params_inner(
                types,
                err,
                target_ty,
                interface,
                assoc_map,
                method_param_subst,
                memo,
            );
            if so == ok && se == err {
                ty
            } else {
                types.result_ty(so, se)
            }
        }
        TyKind::Struct(sid, args) => {
            let mut changed = false;
            let mut new_args = Vec::with_capacity(args.len());
            for a in args {
                let s = substitute_self_assoc_and_method_params_inner(
                    types,
                    a,
                    target_ty,
                    interface,
                    assoc_map,
                    method_param_subst,
                    memo,
                );
                if s != a {
                    changed = true;
                }
                new_args.push(s);
            }
            if changed {
                types.struct_ty(sid, new_args)
            } else {
                ty
            }
        }
        TyKind::Enum(eid, args) => {
            let mut changed = false;
            let mut new_args = Vec::with_capacity(args.len());
            for a in args {
                let s = substitute_self_assoc_and_method_params_inner(
                    types,
                    a,
                    target_ty,
                    interface,
                    assoc_map,
                    method_param_subst,
                    memo,
                );
                if s != a {
                    changed = true;
                }
                new_args.push(s);
            }
            if changed {
                types.enum_ty(eid, new_args)
            } else {
                ty
            }
        }
        TyKind::Newtype(nid, args) => {
            let mut changed = false;
            let mut new_args = Vec::with_capacity(args.len());
            for a in args {
                let s = substitute_self_assoc_and_method_params_inner(
                    types,
                    a,
                    target_ty,
                    interface,
                    assoc_map,
                    method_param_subst,
                    memo,
                );
                if s != a {
                    changed = true;
                }
                new_args.push(s);
            }
            if changed {
                types.newtype_ty(nid, new_args)
            } else {
                ty
            }
        }
        TyKind::Tuple(elems) => {
            let mut changed = false;
            let mut new_elems = Vec::with_capacity(elems.len());
            for e in elems {
                let s = substitute_self_assoc_and_method_params_inner(
                    types,
                    e,
                    target_ty,
                    interface,
                    assoc_map,
                    method_param_subst,
                    memo,
                );
                if s != e {
                    changed = true;
                }
                new_elems.push(s);
            }
            if changed { types.tuple(new_elems) } else { ty }
        }
        TyKind::Func {
            params,
            ret,
            variadic,
        } => {
            let mut changed = false;
            let mut new_params = Vec::with_capacity(params.len());
            for p in params {
                let s = substitute_self_assoc_and_method_params_inner(
                    types,
                    p,
                    target_ty,
                    interface,
                    assoc_map,
                    method_param_subst,
                    memo,
                );
                if s != p {
                    changed = true;
                }
                new_params.push(s);
            }
            let new_ret = substitute_self_assoc_and_method_params_inner(
                types,
                ret,
                target_ty,
                interface,
                assoc_map,
                method_param_subst,
                memo,
            );
            if new_ret != ret {
                changed = true;
            }
            if changed {
                types.func_ty_variadic(new_params, new_ret, variadic)
            } else {
                ty
            }
        }
        _ => ty,
    };
    memo.insert(ty, res);
    res
}

#[cfg(test)]
mod tests {
    use std::collections::{HashMap, HashSet};

    use mink_ast::DeclId;
    use mink_span::{Interner, PkgId, Span};

    use super::*;
    use crate::{ImplId, InterfaceId, StructId, TypeParamDef};

    fn make_impl(
        id: u32,
        interface: InterfaceId,
        type_params: Vec<TypeParamDef>,
        target_ty: TyId,
        out_sym: Symbol,
        out_ty: TyId,
    ) -> InterfaceImpl {
        let mut assoc_types = HashMap::new();
        assoc_types.insert(out_sym, out_ty);
        InterfaceImpl {
            id: ImplId(id),
            pkg: PkgId::ROOT,
            decl: DeclId(id),
            interface,
            type_params,
            target_ty,
            target_span: Span::DUMMY,
            assoc_types,
            method_funcs: Vec::new(),
            method_is_default: Vec::new(),
        }
    }

    fn ty_contains_error_or_assoc(types: &TypeArena, ty: TyId) -> bool {
        fn inner(types: &TypeArena, ty: TyId, visited: &mut HashSet<TyId>) -> bool {
            if !visited.insert(ty) {
                return false;
            }
            match types.kind(ty) {
                TyKind::Error | TyKind::Assoc { .. } => true,
                TyKind::Ptr(i)
                | TyKind::Slice(i)
                | TyKind::Array(i, _)
                | TyKind::Chan(i)
                | TyKind::Option(i) => inner(types, *i, visited),
                TyKind::Map(a, b) | TyKind::Result(a, b) => {
                    inner(types, *a, visited) || inner(types, *b, visited)
                }
                TyKind::Struct(_, args)
                | TyKind::Enum(_, args)
                | TyKind::Newtype(_, args)
                | TyKind::Tuple(args) => args.iter().any(|&a| inner(types, a, visited)),
                TyKind::Func { params, ret, .. } => {
                    params.iter().any(|&p| inner(types, p, visited)) || inner(types, *ret, visited)
                }
                _ => false,
            }
        }
        let mut visited = HashSet::new();
        inner(types, ty, &mut visited)
    }

    #[test]
    fn cyclic_assoc_substitution_terminates_cleanly_without_overflow() {
        let mut interner = Interner::new();
        let out_sym = interner.intern("Out");
        let mut types = TypeArena::new();
        let iface = InterfaceId(0);

        // Direct self-cycle: T1.Out = T1.Out.
        let t1 = types.struct_ty(StructId(0), Vec::new());
        let t1_out = types.assoc(t1, iface, out_sym);

        // Branching cycle: T2.Out = (T2.Out, T2.Out).
        let t2 = types.struct_ty(StructId(1), Vec::new());
        let t2_out = types.assoc(t2, iface, out_sym);
        let t2_pair = types.tuple(vec![t2_out, t2_out]);

        let impls = vec![
            make_impl(0, iface, Vec::new(), t1, out_sym, t1_out),
            make_impl(1, iface, Vec::new(), t2, out_sym, t2_pair),
        ];

        let types_len_before = types.len();
        assert_eq!(
            resolve_assoc_type_checked(&mut types, t1, iface, out_sym, &impls),
            (Some(TyId::ERROR), true)
        );
        assert_eq!(
            substitute_ty_checked(&mut types, t1_out, &[], &impls),
            (TyId::ERROR, true)
        );

        // Branching cycle must immediately collapse to (TyId::ERROR, true) without
        // allocating any partial Tuple nodes in the arena.
        let (branch_checked, overflowed) = substitute_ty_checked(&mut types, t2_out, &[], &impls);
        assert_eq!(branch_checked, TyId::ERROR);
        assert!(overflowed);
        let branch_res = substitute_ty(&mut types, t2_out, &[], &impls);
        assert_eq!(branch_res, TyId::ERROR);
        assert_eq!(
            types.len(),
            types_len_before,
            "cyclic substitution must not allocate partial compound types"
        );
    }

    #[test]
    fn memoized_dag_assoc_substitution_resolves_in_linear_steps() {
        let mut interner = Interner::new();
        let out_sym = interner.intern("Out");
        let t_sym = interner.intern("T");
        let mut types = TypeArena::new();
        let iface = InterfaceId(0);

        let tp_t = TypeParamDef {
            index: 0,
            name: t_sym,
            span: Span::DUMMY,
            bounds: vec![iface],
        };
        let param_t = types.param(0, t_sym);
        let param_t_out = types.assoc(param_t, iface, out_sym);

        // Leaf.Out = int
        let leaf = types.struct_ty(StructId(0), Vec::new());
        // Fan10[T].Out = fn(T.Out x 10) T.Out
        let fan10_pat = types.struct_ty(StructId(1), vec![param_t]);
        let fan10_out = types.func_ty(vec![param_t_out; 10], param_t_out);
        // Dup[T].Out = (T.Out, T.Out)
        let dup_pat = types.struct_ty(StructId(2), vec![param_t]);
        let dup_out = types.tuple(vec![param_t_out, param_t_out]);

        let impls = vec![
            make_impl(0, iface, Vec::new(), leaf, out_sym, TyId::INT),
            make_impl(1, iface, vec![tp_t.clone()], fan10_pat, out_sym, fan10_out),
            make_impl(2, iface, vec![tp_t], dup_pat, out_sym, dup_out),
        ];

        // 1. Fan10^3[Leaf].Out (depth 3, 11^3 = 1,331 unmemoized paths -> 4 memoized steps).
        let mut cur_fan = leaf;
        let mut expected_fan = TyId::INT;
        for _ in 0..3 {
            cur_fan = types.struct_ty(StructId(1), vec![cur_fan]);
            expected_fan = types.func_ty(vec![expected_fan; 10], expected_fan);
        }
        let fan3_proj = types.assoc(cur_fan, iface, out_sym);
        let (fan_res, fan_ov) = substitute_ty_checked(&mut types, fan3_proj, &[], &impls);
        assert!(!fan_ov);
        assert_eq!(fan_res, expected_fan);
        assert!(!ty_contains_error_or_assoc(&types, fan_res));

        // 2. Dup^11[Leaf].Out (2,047 unmemoized steps -> 12 memoized steps).
        let mut cur_dup11 = leaf;
        let mut expected_dup11 = TyId::INT;
        for _ in 0..11 {
            cur_dup11 = types.struct_ty(StructId(2), vec![cur_dup11]);
            expected_dup11 = types.tuple(vec![expected_dup11, expected_dup11]);
        }
        let dup11_proj = types.assoc(cur_dup11, iface, out_sym);
        let (dup11_res, dup11_ov) = substitute_ty_checked(&mut types, dup11_proj, &[], &impls);
        assert!(!dup11_ov);
        assert_eq!(dup11_res, expected_dup11);
        assert!(!ty_contains_error_or_assoc(&types, dup11_res));

        // 3. Dup^25[Param(0, T)].Out substituted with &[Leaf]: exercises per-frame `sub_memo`
        //    over a 26-node DAG with 2^25 (~33M) tree paths; must complete instantaneously.
        let mut cur_dag_param = param_t_out;
        let mut expected_dup25 = TyId::INT;
        for _ in 0..25 {
            cur_dag_param = types.tuple(vec![cur_dag_param, cur_dag_param]);
            expected_dup25 = types.tuple(vec![expected_dup25, expected_dup25]);
        }
        let (dup25_res, dup25_ov) =
            substitute_ty_checked(&mut types, cur_dag_param, &[leaf], &impls);
        assert!(!dup25_ov);
        assert_eq!(dup25_res, expected_dup25);
        assert!(!ty_contains_error_or_assoc(&types, dup25_res));
    }

    #[test]
    fn assoc_substitution_cycles_and_overflows_collapse_to_error() {
        let mut interner = Interner::new();
        let out_sym = interner.intern("Out");
        let t_sym = interner.intern("T");
        let mut types = TypeArena::new();
        let iface = InterfaceId(0);

        let tp_t = TypeParamDef {
            index: 0,
            name: t_sym,
            span: Span::DUMMY,
            bounds: vec![iface],
        };
        let param_t = types.param(0, t_sym);
        let param_t_out = types.assoc(param_t, iface, out_sym);

        // 1. 3-way mutual cycle: A -> B -> C -> (A.Out, int)
        let a = types.struct_ty(StructId(0), Vec::new());
        let b = types.struct_ty(StructId(1), Vec::new());
        let c = types.struct_ty(StructId(2), Vec::new());
        let a_out = types.assoc(a, iface, out_sym);
        let b_out = types.assoc(b, iface, out_sym);
        let c_out = types.assoc(c, iface, out_sym);
        let c_rhs = types.tuple(vec![a_out, TyId::INT]);

        // 2. Nested-base cycle: Bad.Out = Wrap[Bad.Out].Out where Wrap[T].Out = T.Out
        let wrap_pat = types.struct_ty(StructId(3), vec![param_t]);
        let bad = types.struct_ty(StructId(4), Vec::new());
        let bad_out = types.assoc(bad, iface, out_sym);
        let wrap_bad_out = types.struct_ty(StructId(3), vec![bad_out]);
        let bad_rhs = types.assoc(wrap_bad_out, iface, out_sym);

        // 3. Non-repeating infinite growth: Grow[T].Out = Grow[Grow[T]].Out
        let grow_pat = types.struct_ty(StructId(5), vec![param_t]);
        let grow_grow = types.struct_ty(StructId(5), vec![grow_pat]);
        let grow_rhs = types.assoc(grow_grow, iface, out_sym);

        // 4. Finite unique-key explosion exceeding MAX_ASSOC_SUBST_STEPS (4096) at shallow depth 14 (< 64):
        //    Level0[T].Out = int
        //    Level_k[T].Out = (Level_{k-1}[TagA[T]].Out, Level_{k-1}[TagB[T]].Out) for k = 1..=13
        //    Total unique keys = 2^14 - 1 = 16,383 > 4,096; max depth = 14 < 64.
        let tag_a_t = types.struct_ty(StructId(7), vec![param_t]);
        let tag_b_t = types.struct_ty(StructId(8), vec![param_t]);

        // 5. Deep chain exceeding MAX_ASSOC_SUBST_DEPTH (64): W^65[Leaf].Out
        let leaf = types.struct_ty(StructId(9), Vec::new());

        let mut impls = vec![
            make_impl(0, iface, Vec::new(), a, out_sym, b_out),
            make_impl(1, iface, Vec::new(), b, out_sym, c_out),
            make_impl(2, iface, Vec::new(), c, out_sym, c_rhs),
            make_impl(3, iface, vec![tp_t.clone()], wrap_pat, out_sym, param_t_out),
            make_impl(4, iface, Vec::new(), bad, out_sym, bad_rhs),
            make_impl(5, iface, vec![tp_t.clone()], grow_pat, out_sym, grow_rhs),
            make_impl(6, iface, Vec::new(), leaf, out_sym, TyId::INT),
        ];

        // Level0 (StructId(10)) .. Level13 (StructId(23))
        let level0_pat = types.struct_ty(StructId(10), vec![param_t]);
        impls.push(make_impl(
            7,
            iface,
            vec![tp_t.clone()],
            level0_pat,
            out_sym,
            TyId::INT,
        ));
        for k in 1u32..=13 {
            let level_pat = types.struct_ty(StructId(10 + k), vec![param_t]);
            let prev_a = types.struct_ty(StructId(10 + k - 1), vec![tag_a_t]);
            let prev_b = types.struct_ty(StructId(10 + k - 1), vec![tag_b_t]);
            let prev_a_out = types.assoc(prev_a, iface, out_sym);
            let prev_b_out = types.assoc(prev_b, iface, out_sym);
            let rhs = types.tuple(vec![prev_a_out, prev_b_out]);
            impls.push(make_impl(
                7 + k,
                iface,
                vec![tp_t.clone()],
                level_pat,
                out_sym,
                rhs,
            ));
        }

        // Compound wrappers around cyclic projection must ALL collapse to (TyId::ERROR, true).
        let wrapped_compounds = vec![
            a_out,
            types.ptr(a_out),
            types.slice_ty(a_out),
            types.map_ty(TyId::STRING, a_out),
            types.chan_ty(a_out),
            types.option_ty(a_out),
            types.result_ty(TyId::INT, a_out),
            types.struct_ty(StructId(3), vec![a_out]),
            types.tuple(vec![TyId::INT, a_out]),
            types.func_ty(vec![TyId::INT], a_out),
            bad_out,
        ];
        let len_before_compounds = types.len();
        for ty in wrapped_compounds {
            assert_eq!(
                substitute_ty_checked(&mut types, ty, &[], &impls),
                (TyId::ERROR, true)
            );
        }
        assert_eq!(
            types.len(),
            len_before_compounds,
            "compound-wrapped cycles must not allocate partial types on collapse"
        );

        // Non-repeating Grow[Leaf].Out hits MAX_ASSOC_SUBST_DEPTH and collapses.
        let grow_leaf = types.struct_ty(StructId(5), vec![leaf]);
        let grow_leaf_out = types.assoc(grow_leaf, iface, out_sym);
        assert_eq!(
            substitute_ty_checked(&mut types, grow_leaf_out, &[], &impls),
            (TyId::ERROR, true)
        );

        // Unique-key Level13[Leaf].Out hits MAX_ASSOC_SUBST_STEPS (4096) at depth <= 14 and collapses.
        let explode_leaf = types.struct_ty(StructId(23), vec![leaf]);
        let explode_leaf_out = types.assoc(explode_leaf, iface, out_sym);
        assert_eq!(
            substitute_ty_checked(&mut types, explode_leaf_out, &[], &impls),
            (TyId::ERROR, true)
        );

        // Finite chain of depth 65 > MAX_ASSOC_SUBST_DEPTH (64) collapses to (TyId::ERROR, true).
        let mut w65 = leaf;
        for _ in 0..65 {
            w65 = types.struct_ty(StructId(3), vec![w65]);
        }
        let w65_out = types.assoc(w65, iface, out_sym);
        assert_eq!(
            substitute_ty_checked(&mut types, w65_out, &[], &impls),
            (TyId::ERROR, true)
        );
    }

    #[test]
    fn match_impl_target_is_linear_on_deep_fan10_and_dup_dags() {
        use std::time::Instant;

        let mut interner = Interner::new();
        let mut types = TypeArena::new();
        let t_sym = interner.intern("T");
        let t_param = types.param(0, t_sym);

        // Build concrete Fan10^10 (11^10 tree leaves) and generic Fan10^10[T].
        let mut fan_int = TyId::INT;
        let mut fan_bool = TyId::BOOL;
        let mut fan_pat = t_param;
        for _ in 0..10 {
            fan_int = types.func_ty(vec![fan_int; 10], fan_int);
            fan_bool = types.func_ty(vec![fan_bool; 10], fan_bool);
            fan_pat = types.func_ty(vec![fan_pat; 10], fan_pat);
        }

        // Build concrete Dup^25 (2^25 tree leaves) and generic Dup^25[T].
        let mut dup_int = TyId::INT;
        let mut dup_pat = t_param;
        for _ in 0..25 {
            dup_int = types.tuple(vec![dup_int, dup_int]);
            dup_pat = types.tuple(vec![dup_pat, dup_pat]);
        }

        // Build mismatched concrete DAG (one branch has bool instead of int) to verify conflict rejection.
        let mut dup_bool = TyId::BOOL;
        for _ in 0..25 {
            dup_bool = types.tuple(vec![dup_bool, dup_bool]);
        }
        let dup_conflict = types.tuple(vec![dup_int, dup_bool]);
        let dup_pat_26 = types.tuple(vec![dup_pat, dup_pat]);

        let start = Instant::now();
        assert_eq!(match_impl_target(&types, fan_int, fan_int, 0), Some(vec![]));
        assert_eq!(match_impl_target(&types, fan_int, fan_bool, 0), None);
        assert_eq!(
            match_impl_target(&types, fan_pat, fan_int, 1),
            Some(vec![TyId::INT])
        );
        assert_eq!(match_impl_target(&types, dup_int, dup_int, 0), Some(vec![]));
        assert_eq!(
            match_impl_target(&types, dup_pat, dup_int, 1),
            Some(vec![TyId::INT])
        );
        assert_eq!(match_impl_target(&types, dup_pat_26, dup_conflict, 1), None);
        let elapsed = start.elapsed();
        assert!(
            elapsed.as_millis() < 250,
            "match_impl_target on Fan10^10 and Dup^25 DAGs should be instant, took {elapsed:?}"
        );
    }

    #[test]
    fn substitute_self_assoc_and_method_params_remaps_and_projects() {
        let mut interner = Interner::new();
        let self_sym = interner.intern("Self");
        let u_sym = interner.intern("U");
        let v_sym = interner.intern("V");
        let own_assoc = interner.intern("OwnItem");
        let super_assoc = interner.intern("SuperItem");

        let mut types = TypeArena::new();
        let sub_iface = InterfaceId(1);
        let super_iface = InterfaceId(0);
        let self_ty = types.param(0, self_sym);
        let u_ty = types.param(1, u_sym);
        let target_pair = types.struct_ty(StructId(0), vec![TyId::INT, TyId::STRING]);

        // fn(Self.OwnItem, Self.SuperItem, U.OwnItem, U) -> (Self, U)
        let self_own = types.assoc(self_ty, sub_iface, own_assoc);
        let self_super = types.assoc(self_ty, super_iface, super_assoc);
        let u_assoc = types.assoc(u_ty, sub_iface, own_assoc);
        let ret_tup = types.tuple(vec![self_ty, u_ty]);
        let fn_ty = types.func_ty(vec![self_own, self_super, u_assoc, u_ty], ret_tup);

        // Case 1: Impl conformance with impl_type_param_count = 2 and alpha-renamed V (Param(2, "V")).
        let v_remapped = types.param(2, v_sym);
        let mut assoc_map = HashMap::new();
        assoc_map.insert(own_assoc, TyId::BOOL);
        let remapped = substitute_self_assoc_and_method_params(
            &mut types,
            fn_ty,
            target_pair,
            sub_iface,
            &assoc_map,
            &[v_remapped],
        );
        let expected_super = types.assoc(target_pair, super_iface, super_assoc);
        let expected_v_assoc = types.assoc(v_remapped, sub_iface, own_assoc);
        let expected_ret = types.tuple(vec![target_pair, v_remapped]);
        let expected_fn = types.func_ty(
            vec![TyId::BOOL, expected_super, expected_v_assoc, v_remapped],
            expected_ret,
        );
        assert_eq!(remapped, expected_fn);

        // Case 2: Impl conformance with impl_type_param_count = 0 (U remapped to Param(0, "V")
        // while Self maps to concrete target_pair — verifies no collision between Param(0) and Param(1)).
        let v_zero = types.param(0, v_sym);
        let remapped_k0 = substitute_self_assoc_and_method_params(
            &mut types,
            ret_tup,
            target_pair,
            sub_iface,
            &assoc_map,
            &[v_zero],
        );
        let expected_k0 = types.tuple(vec![target_pair, v_zero]);
        assert_eq!(remapped_k0, expected_k0);

        // Case 3: Bounded call substitution with empty assoc_map and concrete method arg U = f64.
        let empty = HashMap::new();
        let called = substitute_self_assoc_and_method_params(
            &mut types,
            fn_ty,
            target_pair,
            sub_iface,
            &empty,
            &[TyId::F64],
        );
        let exp_own_proj = types.assoc(target_pair, sub_iface, own_assoc);
        let exp_u_proj = types.assoc(TyId::F64, sub_iface, own_assoc);
        let exp_called_ret = types.tuple(vec![target_pair, TyId::F64]);
        let exp_called_fn = types.func_ty(
            vec![exp_own_proj, expected_super, exp_u_proj, TyId::F64],
            exp_called_ret,
        );
        assert_eq!(called, exp_called_fn);
    }
}
