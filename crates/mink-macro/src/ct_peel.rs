//! Static forward taint-peeling of unconditional header failers (`CtOne`s and
//! chains thereof) over `hdr_0` (`keep = ∅`), plus overflow-free `k`-combinations.

use std::collections::{HashMap, HashSet};
use std::slice;

use mink_ast::{Ast, DeclId, DeclKind, TypeId, TypeKind};
use mink_sema::{HeaderConstDep, PackageHeaders, TypeResolution};
use mink_span::Symbol;
use mink_types::{InterfaceId, InterfaceImpl, TyId, TyKind, subst::match_impl_target};

use crate::clone_ast::{any_header_type_id, idx_slice};

enum AssocSite {
    Resolved(TyId, InterfaceId, Symbol),
    Unresolved(Symbol),
}

struct DeclDepInfo {
    decl: DeclId,
    trait_impl_iface: Option<Option<InterfaceId>>,
    impl_assoc_names: Vec<Symbol>,
    assoc_sites: Vec<AssocSite>,
    dep_decls: HashSet<DeclId>,
}

/// Advances `comb` (strictly increasing indices in `0..n`) to the next lexicographic
/// `k`-combination in-place. Returns `false` after the last combination.
pub(crate) fn next_combination(comb: &mut [usize], n: usize) -> bool {
    let k = comb.len();
    let mut i = if k <= n { k } else { 0 };
    while i > 0 {
        i -= 1;
        if let Some(&cur) = comb.get(i)
            && cur < n - k + i
        {
            for (off, slot) in comb.iter_mut().skip(i).enumerate() {
                *slot = cur + 1 + off;
            }
            return true;
        }
    }
    false
}

fn add_ty_deps(
    h: &PackageHeaders,
    root: TyId,
    vis: &mut HashSet<TyId>,
    decls: &mut HashSet<DeclId>,
) {
    if root == TyId::ERROR || !vis.insert(root) {
        return;
    }
    let mut st = vec![root];
    while let Some(ty) = st.pop() {
        let mut add = |d: Option<DeclId>, xs: &[TyId]| {
            decls.extend(d);
            st.extend(xs.iter().copied().filter(|&t| vis.insert(t)));
        };
        let iface_d = |i: InterfaceId| h.interfaces.get(i.index()).map(|x| x.decl);
        match h.types.kind(ty) {
            TyKind::Struct(id, a) => add(h.structs.get(id.index()).map(|s| s.decl), a),
            TyKind::Enum(id, a) => add(h.enums.get(id.index()).map(|e| e.decl), a),
            TyKind::Newtype(id, a) => add(h.newtypes.get(id.index()).map(|n| n.decl), a),
            TyKind::Interface(i) => add(iface_d(*i), &[]),
            TyKind::Assoc {
                base, interface, ..
            } => add(iface_d(*interface), slice::from_ref(base)),
            TyKind::Ptr(a)
            | TyKind::Slice(a)
            | TyKind::Array(a, _)
            | TyKind::Chan(a)
            | TyKind::Option(a) => add(None, slice::from_ref(a)),
            TyKind::Map(a, b) | TyKind::Result(a, b) => add(None, &[*a, *b]),
            TyKind::Tuple(es) => add(None, es),
            TyKind::Func { params, ret, .. } => {
                add(None, params);
                add(None, slice::from_ref(ret));
            }
            _ => {}
        }
    }
}

fn iface_from_hdr(hdr: &PackageHeaders, ty: TypeId) -> Option<InterfaceId> {
    match hdr.type_resolutions.get(ty.index()).copied().flatten()? {
        TypeResolution::Interface(iid) => Some(iid),
        TypeResolution::TypeAlias(aid) => {
            match *hdr.types.kind(hdr.type_aliases.get(aid.index())?.target) {
                TyKind::Interface(iid) => Some(iid),
                _ => None,
            }
        }
        _ => None,
    }
}

fn build_info(
    ast: &Ast,
    hdrs: (&PackageHeaders, &PackageHeaders),
    did: DeclId,
    impl_by: &HashMap<DeclId, usize>,
) -> DeclDepInfo {
    let (h, orig) = hdrs;
    let (mut assoc_sites, mut dep_decls, mut vis) = (Vec::new(), HashSet::new(), HashSet::new());
    let iface_d = |i: InterfaceId| h.interfaces.get(i.index()).map(|x| x.decl);
    let (mut trait_impl_iface, mut impl_assoc_names) = (None, Vec::new());
    if let DeclKind::Impl {
        interface: Some(ity),
        assoc_bindings,
        ..
    } = ast.decl_kind(did)
    {
        let iid = impl_by
            .get(&did)
            .and_then(|&i| h.impls.get(i))
            .map(|x| x.interface)
            .or_else(|| iface_from_hdr(h, ity))
            .or_else(|| {
                let d = orig
                    .interfaces
                    .get(iface_from_hdr(orig, ity)?.index())?
                    .decl;
                h.interfaces.iter().find(|i| i.decl == d).map(|i| i.id)
            });
        dep_decls.extend(iid.and_then(iface_d));
        if !impl_by.contains_key(&did) {
            impl_assoc_names = idx_slice(&ast.assoc_type_bind_lists, assoc_bindings)
                .iter()
                .filter_map(|&b| ast.assoc_type_binds.name().get(b.index()).copied())
                .collect();
        }
        trait_impl_iface = Some(iid);
    }
    let res_at = |id: TypeId| h.type_resolutions.get(id.index()).copied().flatten();
    let _ = any_header_type_id(ast, did, &mut |tid| {
        let d = match res_at(tid) {
            Some(TypeResolution::Struct(id)) => h.structs.get(id.index()).map(|s| s.decl),
            Some(TypeResolution::Enum(id)) => h.enums.get(id.index()).map(|e| e.decl),
            Some(TypeResolution::Newtype(id)) => h.newtypes.get(id.index()).map(|n| n.decl),
            Some(TypeResolution::TypeAlias(id)) => h.type_aliases.get(id.index()).map(|a| a.decl),
            Some(TypeResolution::Interface(i)) => iface_d(i),
            Some(TypeResolution::Assoc {
                base,
                interface: i,
                name,
            }) => {
                add_ty_deps(h, base, &mut vis, &mut dep_decls);
                assoc_sites.push(AssocSite::Resolved(base, i, name));
                iface_d(i)
            }
            None => {
                if let TypeKind::Assoc { base, name, .. } = ast.type_kind(tid)
                    && !matches!(res_at(base), Some(TypeResolution::Package(_)))
                {
                    assoc_sites.push(AssocSite::Unresolved(name));
                }
                None
            }
            _ => None,
        };
        dep_decls.extend(d);
        if let Some(&ty) = h.type_tys.get(tid.index()) {
            add_ty_deps(h, ty, &mut vis, &mut dep_decls);
        }
        false
    });
    if let Some(cdeps) = h.const_deps.get(&did) {
        dep_decls.extend(cdeps.iter().filter_map(|&dep| match dep {
            HeaderConstDep::Const(d) => Some(d),
            HeaderConstDep::TypeAlias(id) => h.type_aliases.get(id.index()).map(|a| a.decl),
            HeaderConstDep::Newtype(id) => h.newtypes.get(id.index()).map(|n| n.decl),
        }));
    }
    let decl = did;
    DeclDepInfo {
        decl,
        trait_impl_iface,
        impl_assoc_names,
        assoc_sites,
        dep_decls,
    }
}

fn site_tainted(
    h: &PackageHeaders,
    infos: &[DeclDepInfo],
    live_x: &HashSet<DeclId>,
    tainted: (&HashSet<DeclId>, &HashSet<InterfaceId>),
    site: &AssocSite,
) -> bool {
    let (td, ti) = tainted;
    let name = match *site {
        AssocSite::Resolved(base, iface, n) => {
            if ti.contains(&iface) {
                return true;
            }
            if matches!(h.types.kind(base), TyKind::Param(_, _)) {
                return false;
            }
            n
        }
        AssocSite::Unresolved(n) => n,
    };
    if infos.iter().any(|o| {
        (live_x.contains(&o.decl) || td.contains(&o.decl)) && o.impl_assoc_names.contains(&name)
    }) {
        return true;
    }
    let has_assoc = |imp: &InterfaceImpl| {
        imp.assoc_types.contains_key(&name)
            || h.interfaces
                .get(imp.interface.index())
                .is_some_and(|i| i.assoc_types.iter().any(|a| a.name == name))
    };
    match *site {
        AssocSite::Resolved(base, _, _) => h.impls.iter().any(|imp| {
            let mt = || {
                match_impl_target(&h.types, imp.target_ty, base, imp.type_params.len()).is_some()
            };
            has_assoc(imp)
                && (td.contains(&imp.decl)
                    || (live_x.contains(&imp.decl)
                        && (base == TyId::ERROR || imp.target_ty == TyId::ERROR || mt())))
        }),
        AssocSite::Unresolved(_) => {
            h.impls
                .iter()
                .any(|imp| (live_x.contains(&imp.decl) || td.contains(&imp.decl)) && has_assoc(imp))
                || h.interfaces
                    .iter()
                    .any(|i| ti.contains(&i.id) && i.assoc_types.iter().any(|a| a.name == name))
        }
    }
}

/// Peels provably unconditional header failers (`CtOne`s and arbitrary chains thereof)
/// out of `res` using exact forward taint propagation over `hdr_0` (`keep = ∅`),
/// returning the reduced `res_live ⊆ res` in original order.
pub(crate) fn peel_unconditional_residual(
    ast: &Ast,
    orig: &PackageHeaders,
    h: &PackageHeaders,
    base: &HashSet<DeclId>,
    snap: &[DeclId],
    res: &[DeclId],
) -> Vec<DeclId> {
    if res.is_empty() {
        return Vec::new();
    }
    let impl_by: HashMap<_, _> = h
        .impls
        .iter()
        .enumerate()
        .map(|(i, x)| (x.decl, i))
        .collect();
    let mut infos = Vec::new();
    let mut add = |did: DeclId| {
        if base.contains(&did) {
            return;
        }
        let mut push = |d| infos.push(build_info(ast, (h, orig), d, &impl_by));
        match ast.decl_kind(did) {
            DeclKind::Impl {
                interface: None,
                methods,
                ..
            } => {
                push(did);
                idx_slice(&ast.decl_lists, methods)
                    .iter()
                    .copied()
                    .filter(|m| !base.contains(m))
                    .for_each(push);
            }
            DeclKind::ExternFunc { .. }
            | DeclKind::ExternBlock { .. }
            | DeclKind::Macro { .. }
            | DeclKind::MacroCall { .. }
            | DeclKind::Var { .. }
            | DeclKind::Error => {}
            _ => push(did),
        }
    };
    if ast.packages.is_empty() {
        ast.top_level.iter().copied().for_each(&mut add);
    } else {
        for p in &ast.packages {
            p.decls.iter().copied().for_each(&mut add);
        }
    }
    let (mut live_x, mut res_live): (HashSet<_>, Vec<_>) =
        (snap.iter().copied().collect(), res.to_vec());

    loop {
        let (mut td, mut ti) = (HashSet::new(), HashSet::new());
        loop {
            let mut changed = false;
            for info in &infos {
                if td.contains(&info.decl) {
                    continue;
                }
                let hit = info.dep_decls.iter().any(|d| td.contains(d))
                    || info
                        .assoc_sites
                        .iter()
                        .any(|s| site_tainted(h, &infos, &live_x, (&td, &ti), s));
                if hit {
                    td.insert(info.decl);
                    changed = true;
                    if let Some(opt_i) = info.trait_impl_iface {
                        let Some(iid) = opt_i else {
                            return res.to_vec();
                        };
                        ti.insert(iid);
                    }
                }
            }
            for i in &h.interfaces {
                if td.contains(&i.decl)
                    || ti.contains(&i.id)
                    || i.all_super_interfaces.iter().any(|s| ti.contains(s))
                {
                    changed |= ti.insert(i.id);
                    changed |= td.insert(i.decl);
                }
            }
            if !changed {
                break;
            }
        }
        let before = res_live.len();
        res_live.retain(|u| {
            let peel =
                h.error_decls.contains(u) && !h.duplicate_decls.contains(u) && !td.contains(u);
            if peel {
                live_x.remove(u);
            }
            !peel
        });
        if res_live.len() == before || res_live.is_empty() {
            break;
        }
    }
    res_live
}
