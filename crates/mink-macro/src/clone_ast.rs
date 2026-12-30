//! Untyped AST deep-cloning delegates (to [`mink_ast::Ast`]), isolated macro JIT AST
//! preparation, and real `mink-sema`-backed compile-time declaration stripping.

use std::collections::HashSet;

use mink_ast::{
    AssocTypeBindId, Ast, DeclId, DeclKind, ExprId, IdxRange, ReceiverKind, StmtId, TypeId,
    TypeKind, TypeParamId,
};
use mink_sema::{HeaderConstDep, PackageHeaders, TypeResolution};
use mink_span::{Interner, Symbol};
use mink_types::TyId;

use crate::ct_solver::verify_ct_candidates;

pub(crate) fn clone_expr(ast: &mut Ast, id: ExprId) -> ExprId {
    ast.clone_expr(id)
}
pub(crate) fn clone_stmt(ast: &mut Ast, id: StmtId) -> StmtId {
    ast.clone_stmt(id)
}
pub(crate) fn clone_decl(ast: &mut Ast, id: DeclId) -> DeclId {
    ast.clone_decl(id)
}

/// Builds an isolated clone of `src_ast` for compile-time macro JIT compilation.
pub(crate) fn build_macro_jit_ast(src_ast: &Ast) -> (Ast, HashSet<DeclId>) {
    let mut jit = src_ast.clone();
    let mut roots = HashSet::new();
    for p_idx in 0..jit.packages.len() {
        let Some(decls) = jit.packages.get(p_idx).map(|p| p.decls.clone()) else {
            continue;
        };
        for did in decls {
            if let DeclKind::Macro {
                name,
                name_span,
                params,
                return_type,
                body,
                ..
            } = jit.decl_kind(did)
            {
                roots.insert(did);
                if let Some(s) = jit.decls.attrs_mut().get_mut(did.index()) {
                    *s = IdxRange::EMPTY;
                }
                if let Some(s) = jit.decls.kind_mut().get_mut(did.index()) {
                    *s = DeclKind::Func {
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
    }
    for pkg in &mut jit.packages {
        pkg.decls.retain(|&d| {
            !matches!(
                jit.decls.kind().get(d.index()),
                Some(DeclKind::MacroCall { .. })
            )
        });
    }
    if let Some(root) = jit.packages.first() {
        jit.top_level = root.decls.clone();
    }
    (jit, roots)
}

/// Removes only `DeclKind::Macro` items from `ast` without running semantic header analysis.
pub(crate) fn strip_macro_decls_only(ast: &mut Ast) {
    let keep = |k: Option<&DeclKind>| !matches!(k, Some(DeclKind::Macro { .. }));
    for pkg in &mut ast.packages {
        pkg.decls.retain(|&d| keep(ast.decls.kind().get(d.index())));
    }
    if let Some(root) = ast.packages.first() {
        ast.top_level = root.decls.clone();
    } else {
        ast.top_level
            .retain(|&d| keep(ast.decls.kind().get(d.index())));
    }
}

pub(crate) fn idx_slice<T>(pool: &[T], r: IdxRange<T>) -> &[T] {
    pool.get(r.as_range()).unwrap_or(&[])
}
pub(crate) fn filter_decls(xs: &[DeclId], f: impl Fn(DeclId) -> bool) -> Vec<DeclId> {
    xs.iter().copied().filter(|&d| f(d)).collect()
}
pub(crate) fn sorted_key(decls: &[DeclId]) -> Vec<DeclId> {
    let mut k = decls.to_vec();
    k.sort_by_key(|d| d.index());
    k
}
pub(crate) fn bit(m: &[Vec<bool>], i: usize, j: usize) -> bool {
    m.get(i).and_then(|r| r.get(j)).copied().unwrap_or(false)
}
pub(crate) fn has_undir_edge(adj: &[Vec<usize>], a: usize, b: usize) -> bool {
    adj.get(a).is_some_and(|v| v.contains(&b)) || adj.get(b).is_some_and(|v| v.contains(&a))
}

// ============================================================================
// Baseline Stripping Environment & Pinned Candidate Discovery
// ============================================================================

pub(crate) struct StripEnv<'a> {
    pub(crate) ast: &'a Ast,
    pub(crate) orig: &'a PackageHeaders,
    pub(crate) macros_only: &'a HashSet<DeclId>,
    strippable_top: &'a [DeclId],
    pub(crate) inherent_methods_by_impl: &'a [(DeclId, Vec<DeclId>)],
}

pub(crate) struct StripBaseline {
    pub(crate) deprioritized_impls: HashSet<DeclId>,
    pub(crate) effective_orig_errors: HashSet<DeclId>,
    pub(crate) pinned_inherent_impls: HashSet<DeclId>,
    pub(crate) tracked_ambiguous_winners: HashSet<DeclId>,
    pub(crate) latest_orig_deprio: Option<PackageHeaders>,
}

impl StripEnv<'_> {
    pub(crate) fn check_hdr(
        &self,
        skip: &HashSet<DeclId>,
        dep: Option<&HashSet<DeclId>>,
        interner: &mut Interner,
    ) -> PackageHeaders {
        mink_sema::check_package_headers_for_stripping(self.ast, skip, dep, interner)
    }

    fn seed_direct_ast(
        &self,
        hdr: &PackageHeaders,
        st: &StripBaseline,
        stripped: &mut HashSet<DeclId>,
    ) {
        for &did in self.strippable_top {
            if !hdr.duplicate_decls.contains(&did)
                && !st.effective_orig_errors.contains(&did)
                && !st.pinned_inherent_impls.contains(&did)
                && decl_header_has_direct_ast(self.ast, did, hdr)
            {
                stripped.insert(did);
            }
        }
        for (impl_did, methods) in self.inherent_methods_by_impl {
            if stripped.contains(impl_did) || st.effective_orig_errors.contains(impl_did) {
                continue;
            }
            for &mid in methods {
                if !hdr.duplicate_decls.contains(&mid)
                    && !st.effective_orig_errors.contains(&mid)
                    && decl_header_has_direct_ast(self.ast, mid, hdr)
                {
                    stripped.insert(mid);
                }
            }
        }
    }

    fn propagate_in_memory(
        &self,
        hdr: &PackageHeaders,
        st: &StripBaseline,
        stripped: &mut HashSet<DeclId>,
        pinned: Option<&HashSet<DeclId>>,
    ) {
        let is_blocked = |stripped: &HashSet<DeclId>, d: DeclId, check_inh: bool| {
            stripped.contains(&d)
                || st.effective_orig_errors.contains(&d)
                || hdr.duplicate_decls.contains(&d)
                || (check_inh && st.pinned_inherent_impls.contains(&d))
                || pinned.is_some_and(|p| p.contains(&d))
        };
        loop {
            let mut changed = false;
            for &did in self.strippable_top {
                if !is_blocked(stripped, did, true)
                    && decl_depends_unconditionally(self.ast, did, hdr, stripped)
                {
                    stripped.insert(did);
                    changed = true;
                }
            }
            for imp in &hdr.impls {
                if !is_blocked(stripped, imp.decl, false)
                    && hdr
                        .interfaces
                        .get(imp.interface.index())
                        .is_some_and(|i| stripped.contains(&i.decl))
                {
                    stripped.insert(imp.decl);
                    changed = true;
                }
            }
            for (impl_did, methods) in self.inherent_methods_by_impl {
                if stripped.contains(impl_did) || st.effective_orig_errors.contains(impl_did) {
                    continue;
                }
                for &mid in methods {
                    if !is_blocked(stripped, mid, false)
                        && decl_depends_unconditionally(self.ast, mid, hdr, stripped)
                    {
                        stripped.insert(mid);
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
        }
    }

    pub(crate) fn propagate_both(
        &self,
        st: &StripBaseline,
        stripped: &mut HashSet<DeclId>,
        pinned: Option<&HashSet<DeclId>>,
    ) {
        loop {
            let before = stripped.len();
            if let Some(od) = &st.latest_orig_deprio {
                self.propagate_in_memory(od, st, stripped, pinned);
            }
            self.propagate_in_memory(self.orig, st, stripped, pinned);
            if stripped.len() == before || st.latest_orig_deprio.is_none() {
                break;
            }
        }
    }

    pub(crate) fn build_base_stripped(&self, st: &StripBaseline) -> HashSet<DeclId> {
        let mut stripped = self.macros_only.clone();
        stripped.extend(st.deprioritized_impls.iter().copied());
        self.seed_direct_ast(self.orig, st, &mut stripped);
        if let Some(od) = &st.latest_orig_deprio {
            self.seed_direct_ast(od, st, &mut stripped);
        }
        self.propagate_both(st, &mut stripped, None);
        stripped
    }

    fn rebaseline(
        &self,
        st: &mut StripBaseline,
        stripped: &mut HashSet<DeclId>,
        interner: &mut Interner,
    ) {
        let od = self.check_hdr(self.macros_only, Some(&st.deprioritized_impls), interner);
        st.effective_orig_errors
            .retain(|d| od.error_decls.contains(d));
        st.pinned_inherent_impls = compute_pinned_inherent_impls(
            self.inherent_methods_by_impl,
            &st.effective_orig_errors,
            &self.orig.duplicate_decls,
        );
        st.tracked_ambiguous_winners
            .extend(od.ambiguous_winner_impls.iter().copied());
        st.latest_orig_deprio = Some(od);
        *stripped = self.build_base_stripped(st);
    }

    fn absorb_base_winners(
        &self,
        st: &mut StripBaseline,
        stripped: &mut HashSet<DeclId>,
        interner: &mut Interner,
    ) {
        loop {
            let mut newly = false;
            for &d in &st.tracked_ambiguous_winners {
                if stripped.contains(&d) && st.deprioritized_impls.insert(d) {
                    newly = true;
                }
            }
            if !newly {
                break;
            }
            self.rebaseline(st, stripped, interner);
        }
    }

    pub(crate) fn run_step5(
        &self,
        st: &StripBaseline,
        stripped: &mut HashSet<DeclId>,
        tracked: &mut HashSet<DeclId>,
        pinned: Option<&HashSet<DeclId>>,
        interner: &mut Interner,
    ) {
        loop {
            let cur = self.check_hdr(stripped, None, interner);
            tracked.extend(cur.ambiguous_winner_impls.iter().copied());
            let mut added = false;
            for &did in &cur.error_decls {
                if !st.effective_orig_errors.contains(&did)
                    && !self.orig.duplicate_decls.contains(&did)
                    && !st.pinned_inherent_impls.contains(&did)
                    && !pinned.is_some_and(|p| p.contains(&did))
                    && is_strippable_decl(self.ast, did)
                    && stripped.insert(did)
                {
                    added = true;
                }
            }
            if added {
                self.propagate_both(st, stripped, pinned);
            } else {
                break;
            }
        }
    }

    fn discover_pinned_candidates(
        &self,
        st: &mut StripBaseline,
        base: &HashSet<DeclId>,
        candidates: &mut Vec<DeclId>,
        interner: &mut Interner,
    ) {
        let mut cand_set: HashSet<DeclId> = candidates.iter().copied().collect();
        let mut seen_probes = HashSet::new();

        let mut run_probe = |skip: &[DeclId],
                             pinned: &HashSet<DeclId>,
                             cset: &HashSet<DeclId>,
                             st: &mut StripBaseline,
                             int: &mut Interner|
         -> Vec<DeclId> {
            let mut pk: Vec<DeclId> = pinned.iter().copied().collect();
            pk.sort_by_key(|d| d.index());
            if !seen_probes.insert((sorted_key(skip), pk)) {
                return Vec::new();
            }
            let mut probe = base.clone();
            probe.extend(skip.iter().copied());
            self.propagate_both(st, &mut probe, Some(pinned));
            let mut extra = HashSet::new();
            self.run_step5(st, &mut probe, &mut extra, Some(pinned), int);
            st.tracked_ambiguous_winners.extend(extra);
            let mut found: Vec<DeclId> = st
                .tracked_ambiguous_winners
                .iter()
                .copied()
                .filter(|d| {
                    probe.contains(d) && !st.deprioritized_impls.contains(d) && !cset.contains(d)
                })
                .collect();
            found.sort_by_key(|d| d.index());
            found
        };

        loop {
            let mut found = run_probe(&[], &cand_set, &cand_set, st, interner);

            // Probe B2a / B2b: isolate barriers under `hidden_ambig`.
            if found.is_empty() && cand_set.len() >= 2 {
                let mut hidden = st.deprioritized_impls.clone();
                hidden.extend(
                    st.tracked_ambiguous_winners
                        .iter()
                        .copied()
                        .filter(|w| !cand_set.contains(w)),
                );
                let mut b_strip = base.clone();
                loop {
                    let cur = self.check_hdr(&b_strip, Some(&hidden), interner);
                    st.tracked_ambiguous_winners
                        .extend(cur.ambiguous_winner_impls.iter().copied());
                    let mut added = false;
                    for &d in &cur.error_decls {
                        if !st.effective_orig_errors.contains(&d)
                            && !self.orig.duplicate_decls.contains(&d)
                            && !st.pinned_inherent_impls.contains(&d)
                            && is_strippable_decl(self.ast, d)
                            && b_strip.insert(d)
                        {
                            added = true;
                        }
                    }
                    if added {
                        self.propagate_both(st, &mut b_strip, None);
                    } else {
                        break;
                    }
                }
                let mut barriers: Vec<DeclId> = cand_set
                    .iter()
                    .copied()
                    .filter(|d| b_strip.contains(d))
                    .collect();
                barriers.sort_by_key(|d| d.index());

                let targets = if !barriers.is_empty() && barriers.len() < cand_set.len() {
                    barriers
                } else if barriers.len() == cand_set.len() {
                    // Probe B2b: barriers also poisoned victims under `hidden` — separate them.
                    let mut dep_all = hidden.clone();
                    dep_all.extend(cand_set.iter().copied());
                    let err_h = self.check_hdr(base, Some(&dep_all), interner).error_decls;
                    let base_h = self.check_hdr(base, Some(&hidden), interner).error_decls;
                    let mut sc: Vec<DeclId> = cand_set.iter().copied().collect();
                    sc.sort_by_key(|d| d.index());
                    sc.into_iter()
                        .filter(|&c| {
                            if err_h.contains(&c) {
                                return true;
                            }
                            let mut dep_c = hidden.clone();
                            dep_c.insert(c);
                            let err_c = self.check_hdr(base, Some(&dep_c), interner).error_decls;
                            cand_set
                                .iter()
                                .any(|&v| v != c && base_h.contains(&v) && !err_c.contains(&v))
                        })
                        .collect()
                } else {
                    Vec::new()
                };
                if !targets.is_empty() && targets.len() < cand_set.len() {
                    let bset: HashSet<DeclId> = targets.iter().copied().collect();
                    let pin_rest: HashSet<DeclId> = cand_set
                        .iter()
                        .copied()
                        .filter(|d| !bset.contains(d))
                        .collect();
                    found = run_probe(&targets, &pin_rest, &cand_set, st, interner);
                }
            }

            // Probe C: leave-one-unpinned.
            if found.is_empty() && cand_set.len() >= 2 {
                let mut sc: Vec<DeclId> = cand_set.iter().copied().collect();
                sc.sort_by_key(|d| d.index());
                for c in sc {
                    let mut pin_wo = cand_set.clone();
                    pin_wo.remove(&c);
                    for w in run_probe(&[c], &pin_wo, &cand_set, st, interner) {
                        if !found.contains(&w) {
                            found.push(w);
                        }
                    }
                }
                found.sort_by_key(|d| d.index());
            }

            if found.is_empty() {
                break;
            }
            for w in found {
                if cand_set.insert(w) {
                    candidates.push(w);
                }
            }
        }
        candidates.sort_by_key(|d| d.index());
    }
}

/// Strips compile-time `macro` declarations and compile-time-only helpers using `mink-sema`.
pub(crate) fn strip_compile_time_decls(ast: &mut Ast, interner: &mut Interner) {
    let (mut stripped, mut top, mut inh) = (HashSet::new(), Vec::new(), Vec::new());
    collect_strippable_inventory(ast, &mut stripped, &mut top, &mut inh);
    let macro_count = stripped.len();

    let Some(ast_sym) = interner.lookup("Ast") else {
        apply_stripped_decls(ast, &stripped);
        return;
    };
    let mentions_ast = top
        .iter()
        .any(|&d| decl_header_mentions_sym(ast, d, ast_sym))
        || inh.iter().any(|(_, ms)| {
            ms.iter()
                .any(|&m| decl_header_mentions_sym(ast, m, ast_sym))
        });
    if !mentions_ast {
        apply_stripped_decls(ast, &stripped);
        return;
    }

    let macros_only = stripped.clone();
    let orig = mink_sema::check_package_headers_for_stripping(ast, &macros_only, None, interner);
    let env = StripEnv {
        ast,
        orig: &orig,
        macros_only: &macros_only,
        strippable_top: &top,
        inherent_methods_by_impl: &inh,
    };
    let mut st = StripBaseline {
        deprioritized_impls: HashSet::new(),
        effective_orig_errors: orig.error_decls.clone(),
        pinned_inherent_impls: compute_pinned_inherent_impls(
            &inh,
            &orig.error_decls,
            &orig.duplicate_decls,
        ),
        tracked_ambiguous_winners: orig.ambiguous_winner_impls.clone(),
        latest_orig_deprio: None,
    };

    env.seed_direct_ast(&orig, &st, &mut stripped);
    if stripped.len() > macro_count {
        env.propagate_in_memory(&orig, &st, &mut stripped, None);
        env.absorb_base_winners(&mut st, &mut stripped, interner);

        loop {
            let base = stripped.clone();
            let mut extra = HashSet::new();
            env.run_step5(&st, &mut stripped, &mut extra, None, interner);
            st.tracked_ambiguous_winners.extend(extra);

            let mut cands: Vec<DeclId> = st
                .tracked_ambiguous_winners
                .iter()
                .copied()
                .filter(|d| stripped.contains(d) && !st.deprioritized_impls.contains(d))
                .collect();
            cands.sort_by_key(|d| d.index());
            if cands.is_empty() {
                break;
            }

            env.discover_pinned_candidates(&mut st, &base, &mut cands, interner);
            let promoted = if cands.len() == 1 {
                cands
            } else {
                verify_ct_candidates(&env, &mut st, &base, &cands, interner)
            };
            let mut any_new = false;
            for d in promoted {
                any_new |= st.deprioritized_impls.insert(d);
            }
            if !any_new {
                break;
            }

            env.rebaseline(&mut st, &mut stripped, interner);
            env.absorb_base_winners(&mut st, &mut stripped, interner);
        }
    }
    apply_stripped_decls(ast, &stripped);
}

// ============================================================================
// Stripping Inventory, Header Type Walker & AST Decl Application
// ============================================================================

fn is_strippable_decl(ast: &Ast, did: DeclId) -> bool {
    match ast.decl_kind(did) {
        DeclKind::Func { .. }
        | DeclKind::Struct { .. }
        | DeclKind::Enum { .. }
        | DeclKind::Newtype { .. }
        | DeclKind::TypeAlias { .. }
        | DeclKind::Interface { .. }
        | DeclKind::Const { .. }
        | DeclKind::Impl {
            interface: Some(_), ..
        } => true,
        DeclKind::Impl {
            interface: None,
            assoc_bindings,
            ..
        } => assoc_bindings.is_empty(),
        _ => false,
    }
}

fn collect_strippable_inventory(
    ast: &Ast,
    stripped: &mut HashSet<DeclId>,
    top: &mut Vec<DeclId>,
    inh: &mut Vec<(DeclId, Vec<DeclId>)>,
) {
    let mut visit = |did: DeclId| match ast.decl_kind(did) {
        DeclKind::Macro { .. } => {
            stripped.insert(did);
        }
        DeclKind::Impl {
            interface: None,
            assoc_bindings,
            methods,
            ..
        } if assoc_bindings.is_empty() => {
            top.push(did);
            inh.push((did, idx_slice(&ast.decl_lists, methods).to_vec()));
        }
        DeclKind::Struct { .. }
        | DeclKind::Enum { .. }
        | DeclKind::Newtype { .. }
        | DeclKind::TypeAlias { .. }
        | DeclKind::Interface { .. }
        | DeclKind::Impl {
            interface: Some(_), ..
        }
        | DeclKind::Func { .. }
        | DeclKind::Const { .. } => top.push(did),
        _ => {}
    };
    if ast.packages.is_empty() {
        for &d in &ast.top_level {
            visit(d);
        }
    } else {
        for pkg in &ast.packages {
            for &d in &pkg.decls {
                visit(d);
            }
        }
    }
}

pub(crate) fn any_header_type_id(
    ast: &Ast,
    did: DeclId,
    f: &mut impl FnMut(TypeId) -> bool,
) -> bool {
    fn walk_ty(ast: &Ast, tid: TypeId, f: &mut impl FnMut(TypeId) -> bool) -> bool {
        if f(tid) {
            return true;
        }
        match ast.type_kind(tid) {
            TypeKind::Named(_) | TypeKind::SelfType | TypeKind::Error => false,
            TypeKind::Generic { args, .. }
            | TypeKind::Qualified { args, .. }
            | TypeKind::Tuple(args) => idx_slice(&ast.type_lists, args)
                .iter()
                .any(|&a| walk_ty(ast, a, f)),
            TypeKind::Assoc { base: t, .. }
            | TypeKind::Ptr(t)
            | TypeKind::Slice(t)
            | TypeKind::Chan(t)
            | TypeKind::Array { elem: t, .. } => walk_ty(ast, t, f),
            TypeKind::Map { key, val } => walk_ty(ast, key, f) || walk_ty(ast, val, f),
            TypeKind::Func {
                params,
                return_type,
                ..
            } => {
                idx_slice(&ast.type_lists, params)
                    .iter()
                    .any(|&p| walk_ty(ast, p, f))
                    || return_type.is_some_and(|rt| walk_ty(ast, rt, f))
            }
        }
    }
    fn walk_tp(ast: &Ast, r: IdxRange<TypeParamId>, f: &mut impl FnMut(TypeId) -> bool) -> bool {
        idx_slice(&ast.type_param_lists, r).iter().any(|&id| {
            ast.type_params.bounds().get(id.index()).is_some_and(|&b| {
                idx_slice(&ast.type_lists, b)
                    .iter()
                    .any(|&t| walk_ty(ast, t, f))
            })
        })
    }
    fn walk_ab(
        ast: &Ast,
        r: IdxRange<AssocTypeBindId>,
        f: &mut impl FnMut(TypeId) -> bool,
    ) -> bool {
        idx_slice(&ast.assoc_type_bind_lists, r).iter().any(|&id| {
            ast.assoc_type_binds
                .ty()
                .get(id.index())
                .is_some_and(|&t| walk_ty(ast, t, f))
        })
    }
    fn walk_fn(ast: &Ast, fid: DeclId, f: &mut impl FnMut(TypeId) -> bool) -> bool {
        let DeclKind::Func {
            type_params,
            params,
            return_type,
            ..
        } = ast.decl_kind(fid)
        else {
            return false;
        };
        walk_tp(ast, type_params, f)
            || idx_slice(&ast.param_lists, params).iter().any(|&id| {
                ast.params
                    .ty()
                    .get(id.index())
                    .is_some_and(|&t| walk_ty(ast, t, f))
            })
            || return_type.is_some_and(|rt| walk_ty(ast, rt, f))
    }
    match ast.decl_kind(did) {
        DeclKind::Struct {
            type_params,
            fields,
            ..
        } => {
            walk_tp(ast, type_params, f)
                || idx_slice(&ast.field_lists, fields).iter().any(|&id| {
                    ast.fields
                        .ty()
                        .get(id.index())
                        .is_some_and(|&t| walk_ty(ast, t, f))
                })
        }
        DeclKind::Enum {
            type_params,
            variants,
            ..
        } => {
            walk_tp(ast, type_params, f)
                || idx_slice(&ast.variant_lists, variants).iter().any(|&id| {
                    ast.variants.fields().get(id.index()).is_some_and(|&vf| {
                        idx_slice(&ast.type_lists, vf)
                            .iter()
                            .any(|&t| walk_ty(ast, t, f))
                    })
                })
        }
        DeclKind::Newtype {
            type_params,
            underlying: t,
            ..
        }
        | DeclKind::TypeAlias {
            type_params,
            target: t,
            ..
        } => walk_tp(ast, type_params, f) || walk_ty(ast, t, f),
        DeclKind::Interface {
            embedded, methods, ..
        } => {
            idx_slice(&ast.type_lists, embedded)
                .iter()
                .any(|&t| walk_ty(ast, t, f))
                || idx_slice(&ast.decl_lists, methods)
                    .iter()
                    .any(|&m| walk_fn(ast, m, f))
        }
        DeclKind::Impl {
            type_params,
            interface: Some(it),
            target_type,
            assoc_bindings,
            methods,
        } => {
            walk_tp(ast, type_params, f)
                || walk_ty(ast, it, f)
                || walk_ty(ast, target_type, f)
                || walk_ab(ast, assoc_bindings, f)
                || idx_slice(&ast.decl_lists, methods)
                    .iter()
                    .any(|&m| walk_fn(ast, m, f))
        }
        DeclKind::Impl {
            type_params,
            interface: None,
            target_type,
            ..
        } => walk_tp(ast, type_params, f) || walk_ty(ast, target_type, f),
        DeclKind::Func { .. } => walk_fn(ast, did, f),
        DeclKind::Const { ty, .. } => ty.is_some_and(|t| walk_ty(ast, t, f)),
        _ => false,
    }
}

fn decl_header_mentions_sym(ast: &Ast, did: DeclId, target: Symbol) -> bool {
    any_header_type_id(
        ast,
        did,
        &mut |tid| matches!(ast.type_kind(tid), TypeKind::Named(s) if s == target),
    )
}

fn decl_header_has_direct_ast(ast: &Ast, did: DeclId, orig: &PackageHeaders) -> bool {
    any_header_type_id(ast, did, &mut |tid| {
        matches!(ast.type_kind(tid), TypeKind::Named(_))
            && orig.type_resolutions.get(tid.index()).copied().flatten()
                == Some(TypeResolution::Builtin(TyId::AST))
    })
}

pub(crate) fn compute_pinned_inherent_impls(
    inh: &[(DeclId, Vec<DeclId>)],
    eff: &HashSet<DeclId>,
    dup: &HashSet<DeclId>,
) -> HashSet<DeclId> {
    inh.iter()
        .filter(|(_, ms)| ms.iter().any(|m| eff.contains(m) || dup.contains(m)))
        .map(|(id, _)| *id)
        .collect()
}

fn decl_depends_unconditionally(
    ast: &Ast,
    did: DeclId,
    orig: &PackageHeaders,
    stripped: &HashSet<DeclId>,
) -> bool {
    let ty_hit = any_header_type_id(ast, did, &mut |tid| {
        let decl = match orig.type_resolutions.get(tid.index()).copied().flatten() {
            Some(TypeResolution::Struct(id)) => orig.structs.get(id.index()).map(|x| x.decl),
            Some(TypeResolution::Enum(id)) => orig.enums.get(id.index()).map(|x| x.decl),
            Some(TypeResolution::Newtype(id)) => orig.newtypes.get(id.index()).map(|x| x.decl),
            Some(TypeResolution::TypeAlias(id)) => {
                orig.type_aliases.get(id.index()).map(|x| x.decl)
            }
            Some(TypeResolution::Interface(id)) => orig.interfaces.get(id.index()).map(|x| x.decl),
            _ => None,
        };
        decl.is_some_and(|d| stripped.contains(&d))
    });
    ty_hit
        || orig.const_deps.get(&did).is_some_and(|deps| {
            deps.iter().any(|&dep| {
                let decl = match dep {
                    HeaderConstDep::Const(d) => Some(d),
                    HeaderConstDep::TypeAlias(id) => {
                        orig.type_aliases.get(id.index()).map(|a| a.decl)
                    }
                    HeaderConstDep::Newtype(id) => orig.newtypes.get(id.index()).map(|n| n.decl),
                };
                decl.is_some_and(|d| stripped.contains(&d))
            })
        })
}

pub(crate) fn apply_stripped_decls(ast: &mut Ast, stripped: &HashSet<DeclId>) {
    let filter = |ast: &mut Ast, decls: Vec<DeclId>| -> Vec<DeclId> {
        let mut kept = Vec::with_capacity(decls.len());
        for did in decls {
            if stripped.contains(&did) {
                continue;
            }
            if let DeclKind::Impl {
                type_params,
                interface: None,
                target_type,
                assoc_bindings,
                methods,
            } = ast.decl_kind(did)
                && assoc_bindings.is_empty()
            {
                let orig_ms = idx_slice(&ast.decl_lists, methods).to_vec();
                let kept_ms = filter_decls(&orig_ms, |m| !stripped.contains(&m));
                if !orig_ms.is_empty() && kept_ms.is_empty() {
                    continue;
                }
                if kept_ms.len() != orig_ms.len() {
                    let new_ms = ast.push_decl_list(&kept_ms);
                    if let Some(slot) = ast.decls.kind_mut().get_mut(did.index()) {
                        *slot = DeclKind::Impl {
                            type_params,
                            interface: None,
                            target_type,
                            assoc_bindings,
                            methods: new_ms,
                        };
                    }
                }
            }
            kept.push(did);
        }
        kept
    };
    if ast.packages.is_empty() {
        let decls = std::mem::take(&mut ast.top_level);
        ast.top_level = filter(ast, decls);
    } else {
        for p_idx in 0..ast.packages.len() {
            if let Some(decls) = ast
                .packages
                .get_mut(p_idx)
                .map(|p| std::mem::take(&mut p.decls))
            {
                let filtered = filter(ast, decls);
                if let Some(pkg) = ast.packages.get_mut(p_idx) {
                    pkg.decls = filtered;
                }
            }
        }
        if let Some(root) = ast.packages.first() {
            ast.top_level = root.decls.clone();
        }
    }
}
