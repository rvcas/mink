use crate::{InterfaceImpl, TyId, TyKind, TypeArena};

/// Substitutes generic `TyKind::Param(idx, _)` with `type_args[idx]` and resolves
/// `TyKind::Assoc { base, interface, name }` when `base` matches an `InterfaceImpl`.
pub fn substitute_ty(
    types: &mut TypeArena,
    ty: TyId,
    type_args: &[TyId],
    impls: &[InterfaceImpl],
) -> TyId {
    match types.kind(ty).clone() {
        TyKind::Param(idx, _) => type_args.get(idx as usize).copied().unwrap_or(ty),
        TyKind::Ptr(inner) => {
            let s = substitute_ty(types, inner, type_args, impls);
            types.ptr(s)
        }
        TyKind::Slice(elem) => {
            let s = substitute_ty(types, elem, type_args, impls);
            types.slice_ty(s)
        }
        TyKind::Map(k, v) => {
            let sk = substitute_ty(types, k, type_args, impls);
            let sv = substitute_ty(types, v, type_args, impls);
            types.map_ty(sk, sv)
        }
        TyKind::Chan(elem) => {
            let s = substitute_ty(types, elem, type_args, impls);
            types.chan_ty(s)
        }
        TyKind::Option(inner) => {
            let s = substitute_ty(types, inner, type_args, impls);
            types.option_ty(s)
        }
        TyKind::Result(ok, err) => {
            let so = substitute_ty(types, ok, type_args, impls);
            let se = substitute_ty(types, err, type_args, impls);
            types.result_ty(so, se)
        }
        TyKind::Struct(sid, args) => {
            let new_args = args
                .into_iter()
                .map(|a| substitute_ty(types, a, type_args, impls))
                .collect();
            types.struct_ty(sid, new_args)
        }
        TyKind::Enum(eid, args) => {
            let new_args = args
                .into_iter()
                .map(|a| substitute_ty(types, a, type_args, impls))
                .collect();
            types.enum_ty(eid, new_args)
        }
        TyKind::Tuple(elems) => {
            let new_elems = elems
                .into_iter()
                .map(|e| substitute_ty(types, e, type_args, impls))
                .collect();
            types.tuple(new_elems)
        }
        TyKind::Func { params, ret } => {
            let new_params = params
                .into_iter()
                .map(|p| substitute_ty(types, p, type_args, impls))
                .collect();
            let new_ret = substitute_ty(types, ret, type_args, impls);
            types.func_ty(new_params, new_ret)
        }
        TyKind::Assoc {
            base,
            interface,
            name,
        } => {
            let sub_base = substitute_ty(types, base, type_args, impls);
            if let Some(resolved) = resolve_assoc_type(types, sub_base, interface, name, impls) {
                resolved
            } else {
                types.assoc(sub_base, interface, name)
            }
        }
        _ => ty,
    }
}

/// Attempts to match a concrete `concrete_ty` against a possibly-generic `pattern_ty`
/// (from an `impl[T] Interface for Box[T]`) and returns the matched `type_args` on success.
pub fn match_impl_target(
    types: &TypeArena,
    pattern_ty: TyId,
    concrete_ty: TyId,
    param_count: usize,
) -> Option<Vec<TyId>> {
    let mut bindings: Vec<Option<TyId>> = vec![None; param_count];
    if match_ty_inner(types, pattern_ty, concrete_ty, &mut bindings) {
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
) -> bool {
    match (types.kind(pattern), types.kind(concrete)) {
        (TyKind::Param(idx, _), _) => {
            let slot = &mut bindings[*idx as usize];
            match *slot {
                Some(existing) => existing == concrete,
                None => {
                    *slot = Some(concrete);
                    true
                }
            }
        }
        (TyKind::Ptr(pa), TyKind::Ptr(pb))
        | (TyKind::Slice(pa), TyKind::Slice(pb))
        | (TyKind::Chan(pa), TyKind::Chan(pb))
        | (TyKind::Option(pa), TyKind::Option(pb)) => match_ty_inner(types, *pa, *pb, bindings),
        (TyKind::Map(ka, va), TyKind::Map(kb, vb))
        | (TyKind::Result(ka, va), TyKind::Result(kb, vb)) => {
            match_ty_inner(types, *ka, *kb, bindings) && match_ty_inner(types, *va, *vb, bindings)
        }
        (TyKind::Struct(sa, aa), TyKind::Struct(sb, ab)) if sa == sb && aa.len() == ab.len() => {
            aa.iter()
                .zip(ab)
                .all(|(&x, &y)| match_ty_inner(types, x, y, bindings))
        }
        (TyKind::Enum(ea, aa), TyKind::Enum(eb, ab)) if ea == eb && aa.len() == ab.len() => aa
            .iter()
            .zip(ab)
            .all(|(&x, &y)| match_ty_inner(types, x, y, bindings)),
        (TyKind::Tuple(aa), TyKind::Tuple(ab)) if aa.len() == ab.len() => aa
            .iter()
            .zip(ab)
            .all(|(&x, &y)| match_ty_inner(types, x, y, bindings)),
        (
            TyKind::Func {
                params: pa,
                ret: ra,
            },
            TyKind::Func {
                params: pb,
                ret: rb,
            },
        ) if pa.len() == pb.len() => {
            pa.iter()
                .zip(pb)
                .all(|(&x, &y)| match_ty_inner(types, x, y, bindings))
                && match_ty_inner(types, *ra, *rb, bindings)
        }
        _ => pattern == concrete,
    }
}

/// Resolves `base.name` for a given `interface` using registered `InterfaceImpl`s.
pub fn resolve_assoc_type(
    types: &mut TypeArena,
    base: TyId,
    interface: crate::InterfaceId,
    name: mink_span::Symbol,
    impls: &[InterfaceImpl],
) -> Option<TyId> {
    for imp in impls {
        if imp.interface != interface {
            continue;
        }
        if let Some(matched_args) =
            match_impl_target(types, imp.target_ty, base, imp.type_params.len())
            && let Some(&raw_assoc) = imp.assoc_types.get(&name)
        {
            return Some(substitute_ty(types, raw_assoc, &matched_args, impls));
        }
    }
    None
}

/// Substitutes an interface signature's `Self` (`Param(0, _)`) with `target_ty`, and
/// replaces `Self.Assoc` (`Assoc { base: Param(0, _), interface, name }`) using `assoc_map`
/// (or re-projects `Assoc { base: target_ty, interface, name }` when `assoc_map` does not bind it).
pub fn substitute_self_and_assoc(
    types: &mut TypeArena,
    ty: TyId,
    target_ty: TyId,
    interface: crate::InterfaceId,
    assoc_map: &std::collections::HashMap<mink_span::Symbol, TyId>,
) -> TyId {
    match types.kind(ty).clone() {
        TyKind::Param(0, _) => target_ty,
        TyKind::Assoc {
            base,
            interface: iid,
            name,
        } => {
            if iid == interface && matches!(types.kind(base), TyKind::Param(0, _)) {
                if let Some(&bound) = assoc_map.get(&name) {
                    return bound;
                }
                return types.assoc(target_ty, iid, name);
            }
            let sub_base = substitute_self_and_assoc(types, base, target_ty, interface, assoc_map);
            types.assoc(sub_base, iid, name)
        }
        TyKind::Ptr(inner) => {
            let s = substitute_self_and_assoc(types, inner, target_ty, interface, assoc_map);
            types.ptr(s)
        }
        TyKind::Slice(elem) => {
            let s = substitute_self_and_assoc(types, elem, target_ty, interface, assoc_map);
            types.slice_ty(s)
        }
        TyKind::Map(k, v) => {
            let sk = substitute_self_and_assoc(types, k, target_ty, interface, assoc_map);
            let sv = substitute_self_and_assoc(types, v, target_ty, interface, assoc_map);
            types.map_ty(sk, sv)
        }
        TyKind::Chan(elem) => {
            let s = substitute_self_and_assoc(types, elem, target_ty, interface, assoc_map);
            types.chan_ty(s)
        }
        TyKind::Option(inner) => {
            let s = substitute_self_and_assoc(types, inner, target_ty, interface, assoc_map);
            types.option_ty(s)
        }
        TyKind::Result(ok, err) => {
            let so = substitute_self_and_assoc(types, ok, target_ty, interface, assoc_map);
            let se = substitute_self_and_assoc(types, err, target_ty, interface, assoc_map);
            types.result_ty(so, se)
        }
        TyKind::Struct(sid, args) => {
            let new_args = args
                .into_iter()
                .map(|a| substitute_self_and_assoc(types, a, target_ty, interface, assoc_map))
                .collect();
            types.struct_ty(sid, new_args)
        }
        TyKind::Enum(eid, args) => {
            let new_args = args
                .into_iter()
                .map(|a| substitute_self_and_assoc(types, a, target_ty, interface, assoc_map))
                .collect();
            types.enum_ty(eid, new_args)
        }
        TyKind::Tuple(elems) => {
            let new_elems = elems
                .into_iter()
                .map(|e| substitute_self_and_assoc(types, e, target_ty, interface, assoc_map))
                .collect();
            types.tuple(new_elems)
        }
        TyKind::Func { params, ret } => {
            let new_params = params
                .into_iter()
                .map(|p| substitute_self_and_assoc(types, p, target_ty, interface, assoc_map))
                .collect();
            let new_ret = substitute_self_and_assoc(types, ret, target_ty, interface, assoc_map);
            types.func_ty(new_params, new_ret)
        }
        _ => ty,
    }
}
