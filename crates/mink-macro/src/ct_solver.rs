//! Exact 3-phase ambiguous-winner compile-time candidate solver.

use std::borrow::Cow;
use std::cmp::Reverse as R;
use std::collections::{HashMap, HashSet};

use mink_ast::{Ast, DeclId, DeclKind, TypeId, TypeKind};
use mink_diagnostics::{DiagnosticBag, Severity};
use mink_sema::{
    HeaderConstDep, MethodDispatch, PackageHeaders, Resolution, TypeResolution, TypedPackage,
};
use mink_span::{Interner, Span, Symbol};
use mink_types::{InterfaceId, InterfaceImpl, TyId, TyKind, TypeArena};

use crate::clone_ast::{
    StripBaseline, StripEnv, any_header_type_id, apply_stripped_decls, bit,
    compute_pinned_inherent_impls, filter_decls, has_undir_edge, idx_slice, sorted_key,
};
use crate::ct_graph::{
    add_undir_edge, bfs_from, cartesian_bfs_tuples, induced_components, mis_or_singletons,
    multi_bridge_sccs, scc_indices, transitive_closure_bfs,
};
use crate::ct_peel::{next_combination, peel_unconditional_residual};
use crate::decl_spans::{
    DiagSig, ExtScore, RuntimeEval, ScoredWorld, WorldMetrics, alters_baseline_new_error,
    collect_runtime_eval, compute_orig_runtime_errors,
};

const MAX_CONJ: usize = 64;
const MAX_RES: usize = 256;
const MAX_MASK: usize = 256;
const MAX_MIS: usize = 64;
const MAX_PICKS: usize = 16;
const MAX_EXT: ExtScore = ExtScore {
    new_errors: usize::MAX,
    swallowed: usize::MAX,
    external_reappeared: usize::MAX,
};

type Adj = [Vec<usize>];
type AdjVec = Vec<Vec<usize>>;
type Idx = HashMap<DeclId, usize>;
type DeclSet = HashSet<DeclId>;
type DiagSet = HashSet<DiagSig>;
type DPair<'a> = (&'a DeclSet, &'a DeclSet);
type Rev = R<usize>;
type Void = Result<(), ()>;
type StepRes = Result<bool, ()>;
type ScoredEval = (RuntimeEval, WorldMetrics);
type CGraphs<'a> = (&'a Adj, Option<&'a Adj>, &'a Adj);
type CompIn<'a> = (&'a [usize], &'a Idx, CGraphs<'a>);
type ConjCtx<'a> = (&'a Heal, &'a DeclSet, Option<&'a Adj>);
type C2Step = (Vec<DeclId>, RuntimeEval, WorldMetrics);
type OptStep = Result<Option<C2Step>, ()>;
type OptC2 = Result<Option<(Vec<DeclId>, RuntimeEval, WorldMetrics, DeclSet)>, ()>;
type EvalCache = HashMap<Vec<DeclId>, ScoredEval>;
type ChoiceRank = (usize, Rev, Rev, Rev, Rev, ExtScore, Vec<usize>);
type C2Best = ((Rev, usize, Rev, Rev, Rev), Vec<usize>, Vec<DeclId>);
type HBases = (Vec<DeclSet>, Vec<Vec<DeclId>>, Vec<DeclId>, Vec<DeclId>);
type AssocSite = (Option<TyId>, Option<InterfaceId>, Symbol);
type ReachEnv<'a> = (&'a Ast, &'a PackageHeaders, &'a DeclSet, &'a [DeclId]);
type ReachIn = (Vec<DeclId>, HashSet<InterfaceId>, Vec<AssocSite>);
type RBase<'a> = (RuntimeEval, ExtScore, &'a DiagSet);
type RBest = (DeclSet, RuntimeEval, WorldMetrics);
type ResIn<'a> = (&'a DeclSet, usize, &'a [DeclId], &'a DeclSet);
type SolEnv<'a> = (&'a StripEnv<'a>, &'a StripBaseline, &'a DeclSet);
type CoreIn<'a> = (&'a DeclSet, &'a DeclSet, &'a [DeclId]);
type SubSeen<'a> = (&'a DeclSet, &'a mut HashSet<Vec<DeclId>>);
type SubLim = (usize, usize, Option<usize>);
type SeedList = Vec<(DeclId, DeclSet)>;
type HdrRes = (DeclSet, PackageHeaders);
type WSet<'a> = (&'a ScoredWorld, &'a DeclSet);

struct Heal(AdjVec, SeedList, (DeclSet, DeclSet), Vec<Vec<DeclId>>);
struct PH(PackageHeaders, AdjVec, AdjVec, AdjVec);
#[derive(Default)]
struct P2S(HashMap<Vec<DeclId>, DeclSet>, DeclSet, Vec<DeclSet>);
struct P2<'a>(&'a [DeclId], Idx, &'a PH, &'a mut P2S, usize);
struct ResC<'a>(ResIn<'a>, (usize, usize), &'a mut HashSet<Vec<DeclId>>);
struct C2<'a>(&'a DeclSet, &'a RS<'a>, &'a mut EvalCache);
struct Solver<'a>(
    SolEnv<'a>,
    &'a mut Interner,
    Vec<DeclId>,
    (DeclSet, DeclSet, DeclSet),
);
struct RS<'a>(RBase<'a>, Vec<ScoredWorld>, HashSet<Vec<DeclId>>, RBest);
impl RS<'_> {
    fn alt_e(&self, w: &ScoredWorld) -> bool {
        alters_baseline_new_error(&self.0.0, &w.eval, self.0.2)
    }
    fn idx_if(&self, f: impl Fn(&ScoredWorld) -> bool) -> Vec<usize> {
        let it = self.1.iter().enumerate();
        it.filter_map(|(i, w)| f(w).then_some(i)).collect()
    }
    fn u_if(&self, p: Option<&[usize]>, f: impl Fn(&ScoredWorld) -> bool) -> DeclSet {
        let mut out = DeclSet::new();
        for (i, w) in self.1.iter().enumerate() {
            if p.is_none_or(|x| x.contains(&i)) && f(w) {
                out.extend(&w.kept);
            }
        }
        out
    }
    fn better(&self, m: WorldMetrics, k: &DeclSet, cyc: &DeclSet) -> bool {
        let (bk, _, bm) = &self.3;
        let a = (m.ext, cnt_in(k, cyc), R(k.len()));
        let b = (bm.ext, cnt_in(bk, cyc), R(bk.len()));
        let ok = m.ext.swallowed == 0 && !(bk.is_empty() && m.ext >= bm.ext);
        ok && a
            .cmp(&b)
            .then_with(|| ids_of(&s_set(k)).cmp(&ids_of(&s_set(bk))))
            .is_lt()
    }
    fn ch_rank(&self, ch: &[usize], cyc: &DeclSet, nc: &DeclSet) -> ChoiceRank {
        let (mut cc, mut n, mut ac, mut kl, mut b, mut ids) = (0, 0, 0, 0, MAX_EXT, Vec::new());
        for w in ch.iter().filter_map(|&i| self.1.get(i)) {
            cc += cnt_in(&w.kept, cyc);
            n += cnt_in(&w.kept, nc);
            ac += usize::from(w.eval.new_errors != self.0.0.new_errors || self.alt_e(w));
            kl += w.kept.len();
            b = b.min(w.metrics.ext);
            ids.extend(w.kept.iter().map(|d| d.index()));
        }
        ids.sort_unstable();
        (cc, R(n), R(ac), R(ch.len()), R(kl), b, ids)
    }
}

const fn rt_key(m: WorldMetrics) -> (usize, usize, usize) {
    (m.ext.swallowed, m.ext.new_errors, m.ext.external_reappeared)
}
fn rt_bet(n: WorldMetrics, o: WorldMetrics) -> bool {
    n.ext.swallowed <= o.ext.swallowed && rt_key(n) < rt_key(o)
}
fn push_u<T: PartialEq>(v: &mut Vec<T>, x: T) {
    if !v.contains(&x) {
        v.push(x);
    }
}
fn push_at(g: &mut Adj, i: usize, x: usize) {
    if let Some(r) = g.get_mut(i) {
        r.push(x);
    }
}
fn ins_push<T: Copy + Eq + std::hash::Hash>(s: &mut HashSet<T>, v: &mut Vec<T>, x: T) {
    if s.insert(x) {
        v.push(x);
    }
}
fn add_opt(s: &mut DeclSet, v: &mut Vec<DeclId>, x: Option<DeclId>) {
    if let Some(d) = x {
        ins_push(s, v, d);
    }
}
fn idx_map(ds: &[DeclId]) -> Idx {
    ds.iter().enumerate().map(|(i, &d)| (d, i)).collect()
}
fn to_set(xs: &[DeclId]) -> DeclSet {
    xs.iter().copied().collect()
}
fn u_sets(a: &DeclSet, b: &DeclSet) -> DeclSet {
    a.union(b).copied().collect()
}
fn ch_set(a: &DeclSet, b: &[DeclId]) -> DeclSet {
    a.iter().chain(b).copied().collect()
}
fn cnt_in<'a>(xs: impl IntoIterator<Item = &'a DeclId>, s: &DeclSet) -> usize {
    xs.into_iter().filter(|d| s.contains(d)).count()
}
fn any_in(xs: &[DeclId], s: &DeclSet) -> bool {
    xs.iter().any(|d| s.contains(d))
}
fn all_in(xs: &[DeclId], s: &DeclSet) -> bool {
    xs.iter().all(|d| s.contains(d))
}
fn ids_of(xs: &[DeclId]) -> Vec<usize> {
    xs.iter().map(|d| d.index()).collect()
}
fn f_set(xs: &[DeclId], f: impl Fn(DeclId) -> bool) -> DeclSet {
    xs.iter().copied().filter(|&d| f(d)).collect()
}
fn s_set(s: &DeclSet) -> Vec<DeclId> {
    sorted_key(&s.iter().copied().collect::<Vec<_>>())
}
fn sub_of(a: &[DeclId], b: &[DeclId]) -> bool {
    a.len() < b.len() && a.iter().all(|x| b.contains(x))
}
fn pois_by(u: DeclId, src: &DeclSet, cx: &P2<'_>) -> bool {
    let Some(&ui) = cx.1.get(&u) else {
        return false;
    };
    src.iter()
        .filter_map(|d| cx.1.get(d))
        .any(|&p| cx.2.1.get(p).is_some_and(|r| r.contains(&ui)))
}
fn pois_conf(u: DeclId, s: &DeclSet, cx: &P2<'_>) -> bool {
    let Some(&ui) = cx.1.get(&u) else { return true };
    s.iter()
        .filter_map(|x| cx.1.get(x))
        .any(|&xi| has_undir_edge(&cx.2.1, ui, xi))
}
fn is_q(u: DeclId, cx: &P2<'_>) -> bool {
    cx.1.get(&u)
        .is_some_and(|&i| cx.2.1.get(i).is_some_and(Vec::is_empty))
}
fn map_mis<T: Copy>(adj: &Adj, lids: &[usize], vals: &[T], cap: usize) -> (Vec<Vec<T>>, bool) {
    let (raw, clq) = mis_or_singletons(adj, lids, cap);
    let chs = raw
        .into_iter()
        .map(|c| c.into_iter().filter_map(|i| vals.get(i).copied()).collect())
        .collect();
    (chs, clq)
}
fn pick_t<T: Copy>(chs: &[Vec<Vec<T>>], t: &[usize]) -> Vec<T> {
    let mut v = Vec::new();
    for (c, &i) in chs.iter().zip(t) {
        v.extend(c.get(i).into_iter().flatten());
    }
    v
}
fn each_comb(
    p: &[DeclId],
    r: std::ops::RangeInclusive<usize>,
    (n, max): (&mut usize, usize),
    mut f: impl FnMut(&[DeclId]) -> StepRes,
) -> StepRes {
    for sz in r {
        let mut c: Vec<usize> = (0..sz).collect();
        while *n < max {
            *n += 1;
            let sub: Vec<_> = c.iter().filter_map(|&i| p.get(i).copied()).collect();
            if f(&sub)? {
                return Ok(true);
            }
            if !next_combination(&mut c, p.len()) {
                break;
            }
        }
    }
    Ok(false)
}
fn conflict_adj(sub: &[usize], ws: &[ScoredWorld], im: &Idx, (h1, ah, p): CGraphs<'_>) -> AdjVec {
    let mut adj = vec![Vec::new(); sub.len()];
    let kept = |k: usize| sub.get(k).and_then(|&i| ws.get(i)).map(|w| &w.kept);
    for (a, ga) in (0..sub.len()).filter_map(|a| Some((a, kept(a)?))) {
        for (b, gb) in ((a + 1)..sub.len()).filter_map(|b| Some((b, kept(b)?))) {
            let e = |x: &DeclId, y: &DeclId| {
                let Some((&xi, &yi)) = im.get(x).zip(im.get(y)) else {
                    return false;
                };
                has_undir_edge(h1, xi, yi)
                    || ah.is_some_and(|h| has_undir_edge(h, xi, yi))
                    || has_undir_edge(p, xi, yi)
            };
            if ga.iter().any(|x| gb.iter().any(|y| x == y || e(x, y))) {
                add_undir_edge(&mut adj, a, b);
            }
        }
    }
    adj
}
fn helper_bases((base, pois, safe): CoreIn<'_>, cx: &P2<'_>, cap: usize) -> HBases {
    let mut adj = vec![Vec::new(); safe.len()];
    for (a, da) in safe.iter().enumerate() {
        let Some(&ai) = cx.1.get(da) else { continue };
        for (b, db) in safe.iter().enumerate().skip(a + 1) {
            if cx
                .1
                .get(db)
                .is_some_and(|&bi| has_undir_edge(&cx.2.1, ai, bi))
            {
                add_undir_edge(&mut adj, a, b);
            }
        }
    }
    let prio = |d: DeclId| (!pois_by(d, pois, cx), !is_q(d, cx), d.index());
    let (mut iso, mut c_chs, mut nclq) = (Vec::new(), Vec::new(), Vec::new());
    for mut comp in induced_components(&adj, None) {
        if comp.len() == 1 {
            iso.extend(comp.first().and_then(|&a| safe.get(a)).copied());
            continue;
        }
        comp.sort_by_key(|&a| safe.get(a).map_or((true, true, usize::MAX), |&d| prio(d)));
        let vals: Vec<_> = comp.iter().filter_map(|&a| safe.get(a).copied()).collect();
        let (mut chs, clq) = map_mis(&adj, &comp, &vals, cap);
        if !clq {
            chs.sort_by_key(|ch| {
                let mut ids = ids_of(ch);
                ids.sort_unstable();
                let v = ch.iter().filter(|&&d| !prio(d).0).count();
                let q = ch.iter().filter(|&&d| !prio(d).1).count();
                (R(v), R(q), R(ch.len()), ids)
            });
        }
        if !chs.is_empty() {
            c_chs.push(chs);
            nclq.push(!clq);
        }
    }
    iso.sort_by_key(|&d| prio(d));
    let lens: Vec<_> = c_chs.iter().map(Vec::len).collect();
    let picks: Vec<_> = cartesian_bfs_tuples(&lens, &nclq, cap)
        .into_iter()
        .map(|t| pick_t(&c_chs, &t))
        .collect();
    let (q_iso, v_iso) = (
        filter_decls(&iso, |u| is_q(u, cx)),
        filter_decls(&iso, |u| pois_by(u, pois, cx)),
    );
    let (mut bases, mut seen) = (Vec::new(), HashSet::new());
    let mut push = |ex: &[DeclId]| {
        let b = ch_set(base, ex);
        bases.extend(seen.insert(s_set(&b)).then_some(b));
    };
    if !v_iso.is_empty() && v_iso.len() < iso.len() {
        push(&v_iso);
    }
    for ex in [q_iso.as_slice(), &[], iso.as_slice()] {
        push(ex);
    }
    (bases, picks, q_iso, iso)
}
fn hdr_ty_d(h: &PackageHeaders, ty: TyId) -> Option<DeclId> {
    match h.types.kind(ty) {
        TyKind::Struct(i, _) => h.structs.get(i.index()).map(|x| x.decl),
        TyKind::Enum(i, _) => h.enums.get(i.index()).map(|x| x.decl),
        TyKind::Newtype(i, _) => h.newtypes.get(i.index()).map(|x| x.decl),
        TyKind::Interface(i) => h.interfaces.get(i.index()).map(|x| x.decl),
        _ => None,
    }
}
fn hdr_res_d(h: &PackageHeaders, r: TypeResolution) -> Option<DeclId> {
    use TypeResolution as TR;
    match r {
        TR::Struct(i) => h.structs.get(i.index()).map(|x| x.decl),
        TR::Enum(i) => h.enums.get(i.index()).map(|x| x.decl),
        TR::Newtype(i) => h.newtypes.get(i.index()).map(|x| x.decl),
        TR::TypeAlias(i) => h.type_aliases.get(i.index()).map(|x| x.decl),
        TR::Interface(i) | TR::Assoc { interface: i, .. } => {
            h.interfaces.get(i.index()).map(|x| x.decl)
        }
        TR::SelfType(ty) => hdr_ty_d(h, ty),
        _ => None,
    }
}
fn is_wild(t: &TypeArena, ty: TyId) -> bool {
    ty == TyId::ERROR
        || matches!(
            t.kind(ty),
            TyKind::Param(_, _) | TyKind::Assoc { .. } | TyKind::TypeVar(_)
        )
}
fn matches_site(h: &PackageHeaders, imp: &InterfaceImpl, (ob, oi, nm): AssocSite) -> bool {
    use TyKind as K;
    let i_has = h
        .interfaces
        .get(imp.interface.index())
        .is_some_and(|i| i.assoc_types.iter().any(|x| x.name == nm));
    let sup = |i: InterfaceId| {
        h.interfaces
            .get(i.index())
            .is_some_and(|x| x.all_super_interfaces.contains(&imp.interface))
    };
    let if_ok = |i: InterfaceId| imp.interface == i || sup(i);
    if !(imp.assoc_types.contains_key(&nm) || i_has) {
        return false;
    }
    let Some(b) = ob.filter(|&b| !matches!(h.types.kind(b), K::Param(_, _))) else {
        return oi.is_none_or(if_ok);
    };
    let (t, a) = (&h.types, imp.target_ty);
    a == b
        || is_wild(t, a)
        || is_wild(t, b)
        || match (t.kind(a), t.kind(b)) {
            (K::Struct(x, _), K::Struct(y, _)) => x == y,
            (K::Enum(x, _), K::Enum(y, _)) => x == y,
            (K::Newtype(x, _), K::Newtype(y, _)) => x == y,
            (K::Interface(x), K::Interface(y)) => x == y,
            (K::Tuple(x), K::Tuple(y)) => x.len() == y.len(),
            (k1, k2) => std::mem::discriminant(k1) == std::mem::discriminant(k2),
        }
}
fn assoc_rhs(ast: &Ast, decl: DeclId, nm: Symbol) -> Option<TypeId> {
    let DeclKind::Impl { assoc_bindings, .. } = ast.decl_kind(decl) else {
        return None;
    };
    let bs = idx_slice(&ast.assoc_type_bind_lists, assoc_bindings);
    let b = *bs
        .iter()
        .find(|&&b| ast.assoc_type_binds.name().get(b.index()) == Some(&nm))?;
    ast.assoc_type_binds.ty().get(b.index()).copied()
}
struct BaseCtx<'a>(&'a ReachEnv<'a>, HashSet<TypeId>, usize);
impl BaseCtx<'_> {
    fn res(&self, id: TypeId) -> Option<TypeResolution> {
        self.0.1.type_resolutions.get(id.index()).copied().flatten()
    }
    fn sub_dyn(&mut self, root: TypeId) -> bool {
        use {TypeKind as K, TypeResolution as TR};
        let (a, h, mut st) = (self.0.0, self.0.1, vec![root]);
        while let Some(t) = st.pop() {
            let is_a = matches!(a.type_kind(t), K::Assoc { base, .. } if !matches!(self.res(base), Some(TR::Package(_))));
            let d = is_a || matches!(self.res(t), Some(TR::TypeAlias(_)));
            if h.type_tys.get(t.index()) == Some(&TyId::ERROR)
                || (d && !self.go(t, false).is_some_and(|v| v.is_empty()))
            {
                return true;
            }
            match a.type_kind(t) {
                K::Named(_) | K::SelfType | K::Error => {}
                K::Generic { args, .. } | K::Qualified { args, .. } | K::Tuple(args) => {
                    st.extend(idx_slice(&a.type_lists, args))
                }
                K::Assoc { base: x, .. }
                | K::Ptr(x)
                | K::Slice(x)
                | K::Chan(x)
                | K::Array { elem: x, .. } => st.push(x),
                K::Map { key, val } => st.extend([key, val]),
                K::Func {
                    params,
                    return_type,
                    ..
                } => {
                    st.extend(idx_slice(&a.type_lists, params));
                    st.extend(return_type);
                }
            }
        }
        false
    }
    fn go(&mut self, tid: TypeId, ad: bool) -> Option<Vec<TyId>> {
        if self.2 >= 64 || !self.1.insert(tid) {
            return None;
        }
        self.2 += 1;
        let out = self.inner(tid, ad);
        self.1.remove(&tid);
        out
    }
    fn inner(&mut self, tid: TypeId, ad: bool) -> Option<Vec<TyId>> {
        use TypeResolution as TR;
        let &(a, h, tgts, rej) = self.0;
        if let TypeKind::Assoc { base: ib_t, .. } = a.type_kind(tid)
            && !matches!(self.res(ib_t), Some(TR::Package(_)))
        {
            let TR::Assoc {
                base: ib,
                interface: ii,
                name: nm,
            } = self.res(tid)?
            else {
                return Some(Vec::new());
            };
            if ib == TyId::ERROR || rej.iter().any(|&rd| assoc_rhs(a, rd, nm).is_some()) {
                return None;
            }
            let it = self.go(ib_t, ad)?;
            let db = !it.is_empty() || (ad && matches!(h.types.kind(ib), TyKind::Param(_, _)));
            let mut cs = vec![(Some(ib), Some(ii), nm)];
            cs.extend(it.into_iter().map(|ty| (Some(ty), None, nm)));
            let (mut tys, mut idyn) = (Vec::new(), None);
            for im in &h.impls {
                if !cs.iter().any(|&s| matches_site(h, im, s)) {
                    continue;
                }
                let act = db || tgts.contains(&im.decl);
                if act {
                    let t = im
                        .assoc_types
                        .get(&nm)
                        .copied()
                        .filter(|&t| !is_wild(&h.types, t))?;
                    push_u(&mut tys, t);
                } else if !im.type_params.is_empty()
                    && *idyn.get_or_insert_with(|| self.sub_dyn(ib_t))
                {
                    return None;
                }
                if let Some(rhs) = assoc_rhs(a, im.decl, nm) {
                    self.go(rhs, false)?
                        .into_iter()
                        .for_each(|t| push_u(&mut tys, t));
                } else if !act && im.assoc_types.contains_key(&nm) {
                    return None;
                }
            }
            return Some(tys);
        }
        match self.res(tid)? {
            TR::TypeAlias(aid) => {
                let DeclKind::TypeAlias { target, .. } =
                    a.decl_kind(h.type_aliases.get(aid.index())?.decl)
                else {
                    return None;
                };
                let args = match a.type_kind(tid) {
                    TypeKind::Generic { args, .. } | TypeKind::Qualified { args, .. } => {
                        idx_slice(&a.type_lists, args)
                    }
                    _ => &[],
                };
                if let Some(TR::TypeParam { index, .. }) = self.res(target) {
                    return args
                        .get(index as usize)
                        .map_or((!ad).then(Vec::new), |&x| self.go(x, ad));
                }
                let sd = ad || args.iter().any(|&x| self.sub_dyn(x));
                self.go(target, sd)
            }
            TR::TypeParam { .. } if ad => None,
            TR::Builtin(ty) if ty == TyId::ERROR => None,
            _ => Some(Vec::new()),
        }
    }
}
fn reach_decls(
    env: ReachEnv<'_>,
    (mut wk, mut vi, mut sites): ReachIn,
    (dyn_b, rec): (bool, bool),
) -> (Vec<DeclId>, HashSet<InterfaceId>) {
    use {HeaderConstDep as CD, TypeResolution as TR};
    let (ast, h, tgts, rej) = env;
    let (mut vd, mut si, mut found, mut hit) = (to_set(&wk), 0, DeclSet::new(), Vec::new());
    let res = |id: TypeId| h.type_resolutions.get(id.index()).copied().flatten();
    let emit = |sites: &mut Vec<AssocSite>, ob: Option<TyId>, oi, b_tid, name| {
        let bs = ob
            .filter(|&t| t != TyId::ERROR)
            .map(|t| (Some(t), oi, name));
        if !dyn_b {
            sites.push(bs.unwrap_or((None, None, name)));
            return;
        }
        match bs.and_then(|_| BaseCtx(&env, HashSet::new(), 0).go(b_tid, false)) {
            None => sites.push((None, None, name)),
            Some(tys) => {
                sites.extend(bs);
                sites.extend(tys.into_iter().map(|t| (Some(t), None, name)));
            }
        }
    };
    let mut visit = |d: DeclId, allow_t: bool, vd: &mut DeclSet, wk: &mut Vec<DeclId>| {
        if !tgts.contains(&d) {
            ins_push(vd, wk, d);
        } else if allow_t {
            ins_push(&mut found, &mut hit, d);
            add_opt(vd, wk, rec.then_some(d));
        }
    };
    let ok_d = |d: &DeclId| rec || !tgts.contains(d);
    while !wk.is_empty() || si < sites.len() {
        while let Some(cur) = wk.pop() {
            let _ = any_header_type_id(ast, cur, &mut |tid| {
                if let Some(r) = res(tid) {
                    add_opt(&mut vd, &mut wk, hdr_res_d(h, r).filter(ok_d));
                    match r {
                        TR::Interface(i) => _ = vi.insert(i),
                        TR::Assoc {
                            base,
                            interface: i,
                            name,
                        } => {
                            vi.insert(i);
                            if let TypeKind::Assoc { base: b, .. } = ast.type_kind(tid) {
                                emit(&mut sites, Some(base), Some(i), b, name);
                            } else {
                                sites.push((Some(base), Some(i), name));
                            }
                        }
                        _ => {}
                    }
                } else if let TypeKind::Assoc { base: b, name, .. } = ast.type_kind(tid)
                    && !matches!(res(b), Some(TR::Package(_)))
                {
                    let ty = h
                        .type_tys
                        .get(b.index())
                        .copied()
                        .filter(|&t| !is_wild(&h.types, t));
                    emit(&mut sites, ty, None, b, name);
                }
                false
            });
            for &dep in h.const_deps.get(&cur).into_iter().flatten() {
                let d = match dep {
                    CD::Const(x) => Some(x),
                    CD::TypeAlias(i) => hdr_res_d(h, TR::TypeAlias(i)),
                    CD::Newtype(i) => hdr_res_d(h, TR::Newtype(i)),
                };
                add_opt(&mut vd, &mut wk, d.filter(ok_d));
            }
        }
        while let Some(&site) = sites.get(si) {
            si += 1;
            for imp in h.impls.iter().filter(|imp| matches_site(h, imp, site)) {
                visit(imp.decl, true, &mut vd, &mut wk);
            }
            for &rd in rej
                .iter()
                .filter(|&&rd| assoc_rhs(ast, rd, site.2).is_some())
            {
                visit(rd, true, &mut vd, &mut wk);
            }
        }
        for imp in &h.impls {
            if vi.contains(&imp.interface)
                && hdr_ty_d(h, imp.target_ty).is_none_or(|d| vd.contains(&d))
            {
                visit(imp.decl, rec, &mut vd, &mut wk);
            }
        }
    }
    (hit, vi)
}
fn rel_compat(ast: &Ast, cx: &P2<'_>, sub: &DeclSet, compat: &[DeclId]) -> Vec<DeclId> {
    let (h, cset) = (&cx.2.0, to_set(compat));
    let reg: DeclSet = h.impls.iter().map(|i| i.decl).collect();
    let rej = filter_decls(compat, |d| !reg.contains(&d));
    let (mut found, mut q, mut all_vi) = (DeclSet::new(), Vec::new(), HashSet::new());
    while !compat.is_empty() {
        let mut grew = false;
        for idx in 0.. {
            let (wk, src) = if idx == 0 {
                (s_set(sub), None)
            } else if let Some(&c) = q.get(idx - 1) {
                (vec![c], cx.1.get(&c).copied())
            } else {
                break;
            };
            let r_in = (wk, all_vi.clone(), Vec::new());
            let (hits, vi) = reach_decls((ast, h, &cset, &rej), r_in, (true, false));
            for d in hits {
                if src
                    .zip(cx.1.get(&d))
                    .is_none_or(|(x, &y)| !has_undir_edge(&cx.2.1, x, y))
                {
                    ins_push(&mut found, &mut q, d);
                }
            }
            let prev = all_vi.len();
            all_vi.extend(vi);
            grew |= idx > 0 && all_vi.len() > prev;
        }
        if !grew {
            break;
        }
    }
    filter_decls(compat, |d| found.contains(&d))
}
fn span_in(o: Span, i: Span) -> bool {
    !o.is_dummy() && !i.is_dummy() && o.file == i.file && o.start <= i.start && i.end <= o.end
}
fn c2_body_rel(
    e: &StripEnv<'_>,
    (tp, dg): (&TypedPackage, &DiagnosticBag),
    (cur, rem, oe): (&C2Step, &[DeclId], &DiagSet),
) -> DeclSet {
    use {MethodDispatch as MD, Resolution as Res, TypeResolution as TR};
    let (ast, o, mut all_d, mut seeds) = (e.ast, e.orig, Vec::new(), Vec::new());
    let ds = ast.decls.span();
    let tops: &[DeclId] = if ast.packages.is_empty() {
        &ast.top_level
    } else {
        &[]
    };
    for &d in tops
        .iter()
        .chain(ast.packages.iter().flat_map(|p| &p.decls))
    {
        all_d.push(d);
        if let DeclKind::Impl {
            interface: None,
            methods,
            ..
        } = ast.decl_kind(d)
        {
            all_d.extend(idx_slice(&ast.decl_lists, methods));
        }
    }
    for d in dg.iter().filter(|d| d.severity == Severity::Error) {
        let lp = d.labels.iter().find(|l| l.primary && !l.span.is_dummy());
        let Some(esp) = lp
            .or_else(|| d.labels.iter().find(|l| !l.span.is_dummy()))
            .map(|l| l.span)
        else {
            continue;
        };
        let (c, m) = (d.code.clone(), d.message.clone());
        let is_o = oe.contains(&(c, esp.file.0, esp.start, esp.end, m));
        if is_o && cur.2.ext.external_reappeared == 0 {
            continue;
        }
        let sp_of = |did: DeclId| {
            let dsp = *ds.get(did.index())?;
            span_in(dsp, esp).then_some((dsp.end.saturating_sub(dsp.start), did))
        };
        let best = all_d
            .iter()
            .copied()
            .filter_map(sp_of)
            .min_by_key(|&(l, d)| (l, d.index()));
        seeds.extend(best.map(|(_, d)| d).filter(|x| !is_o || !cur.0.contains(x)));
    }
    if seeds.is_empty() {
        return DeclSet::new();
    }
    let (rset, reg) = (
        to_set(rem),
        o.impls.iter().map(|i| i.decl).collect::<DeclSet>(),
    );
    let rej = filter_decls(rem, |d| !reg.contains(&d));
    let fi = |(i, x): (usize, &mink_types::InterfaceDef)| {
        Some((x.decl, InterfaceId(u32::try_from(i).ok()?)))
    };
    let ft = |i: &InterfaceImpl| Some((hdr_ty_d(o, i.target_ty)?, i.target_ty));
    let o_if: HashMap<_, _> = o.interfaces.iter().enumerate().filter_map(fi).collect();
    let o_ty: HashMap<_, _> = o.impls.iter().filter_map(ft).collect();
    let tp_td = |ty| match tp.types.kind(ty) {
        TyKind::Struct(i, _) => tp.structs.get(i.index()).map(|x| x.decl),
        TyKind::Enum(i, _) => tp.enums.get(i.index()).map(|x| x.decl),
        TyKind::Newtype(i, _) => tp.newtypes.get(i.index()).map(|x| x.decl),
        TyKind::Interface(i) => tp.interfaces.get(i.index()).map(|x| x.decl),
        _ => None,
    };
    let (mut bseen, mut vi, mut sites, mut bi) = (to_set(&seeds), HashSet::new(), Vec::new(), 0);
    let tp_if = |i: InterfaceId, vi: &mut HashSet<InterfaceId>| {
        let d = tp.interfaces.get(i.index()).map(|x| x.decl);
        vi.extend(d.and_then(|x| o_if.get(&x).copied()));
        d
    };
    let tp_tr = |r: TypeResolution, vi: &mut HashSet<InterfaceId>| match r {
        TR::Struct(i) => tp.structs.get(i.index()).map(|x| x.decl),
        TR::Enum(i) => tp.enums.get(i.index()).map(|x| x.decl),
        TR::Newtype(i) => tp.newtypes.get(i.index()).map(|x| x.decl),
        TR::TypeAlias(i) => tp.type_aliases.get(i.index()).map(|x| x.decl),
        TR::Interface(i) | TR::Assoc { interface: i, .. } => tp_if(i, vi),
        TR::SelfType(ty) => tp_td(ty),
        _ => None,
    };
    let (tsp, esp) = (ast.types.span(), ast.exprs.span());
    let map_t = |t| tp_td(t).and_then(|d| o_ty.get(&d).copied());
    let map_i = |i: InterfaceId| {
        tp.interfaces
            .get(i.index())
            .and_then(|x| o_if.get(&x.decl).copied())
    };
    while let Some(&d) = seeds.get(bi) {
        bi += 1;
        let Some(&dsp) = (!rset.contains(&d)).then(|| ds.get(d.index())).flatten() else {
            continue;
        };
        for (ti, &s) in tsp.iter().enumerate() {
            if !span_in(dsp, s) {
                continue;
            }
            if let Some(r) = tp.type_resolutions.get(ti).copied().flatten() {
                add_opt(&mut bseen, &mut seeds, tp_tr(r, &mut vi));
                if let TR::Assoc {
                    base: b,
                    interface: i,
                    name: n,
                } = r
                {
                    let p = matches!(tp.types.kind(b), TyKind::Param(_, _));
                    let s = if p {
                        (None, map_i(i), n)
                    } else {
                        (map_t(b), None, n)
                    };
                    sites.push(s);
                }
            } else if let Ok(u) = u32::try_from(ti)
                && let TypeKind::Assoc {
                    base: b, name: n, ..
                } = ast.type_kind(TypeId(u))
                && !matches!(
                    tp.type_resolutions.get(b.index()).copied().flatten(),
                    Some(TR::Package(_))
                )
            {
                sites.push((tp.type_tys.get(b.index()).copied().and_then(map_t), None, n));
            }
        }
        for (ei, &s) in esp.iter().enumerate() {
            if !span_in(dsp, s) {
                continue;
            }
            let ed = tp
                .expr_resolutions
                .get(ei)
                .copied()
                .flatten()
                .and_then(|res| match res {
                    Res::Func(x) => tp.functions.get(x.index()).map(|f| f.decl),
                    Res::Const(x) => tp.consts.get(x.index()).map(|c| c.decl),
                    Res::Global(x) => tp.globals.get(x.index()).map(|g| g.decl),
                    Res::Struct(x) => tp_tr(TR::Struct(x), &mut vi),
                    Res::Enum(x) => tp_tr(TR::Enum(x), &mut vi),
                    Res::Newtype(x) => tp_tr(TR::Newtype(x), &mut vi),
                    Res::TypeAlias(x) => tp_tr(TR::TypeAlias(x), &mut vi),
                    Res::Interface(x) => tp_if(x, &mut vi),
                    _ => None,
                });
            add_opt(&mut bseen, &mut seeds, ed);
            let mc = tp.expr_method_calls.get(ei).and_then(|x| x.as_ref());
            let md = mc.and_then(|mc| match mc.dispatch {
                MD::Direct(fid) => tp.functions.get(fid.index()).map(|f| f.decl),
                MD::InterfaceBound { interface, .. } | MD::Dynamic { interface, .. } => {
                    tp_if(interface, &mut vi)
                }
            });
            add_opt(&mut bseen, &mut seeds, md);
        }
    }
    to_set(&reach_decls((ast, o, &rset, &rej), (seeds, vi, sites), (false, true)).0)
}

impl Solver<'_> {
    fn fa(&self, f: impl Fn(DeclId) -> bool) -> Vec<DeclId> {
        filter_decls(&self.2, f)
    }
    fn exonerate(&mut self, ds: impl IntoIterator<Item = DeclId>) -> bool {
        let mut any = false;
        for d in ds.into_iter().filter(|d| self.3.0.remove(d)) {
            any |= self.3.1.insert(d);
        }
        self.2.retain(|d| self.3.0.contains(d));
        any
    }
    fn kept_in(&self, t: &DeclSet) -> Vec<DeclId> {
        sorted_key(&self.fa(|d| !t.contains(&d)))
    }
    fn orig_errs<'b>(&mut self, c: &'b mut Option<DiagSet>) -> &'b DiagSet {
        let (e, d) = (self.0.0, &self.0.1.deprioritized_impls);
        c.get_or_insert_with(|| compute_orig_runtime_errors(e.ast, e.macros_only, d, self.1))
    }
    fn trial_pin(&mut self, skip: &[DeclId], pin: Option<&DeclSet>) -> (DeclSet, DeclSet) {
        let (mut t, mut a) = (ch_set(self.0.2, skip), HashSet::new());
        self.0.0.propagate_both(self.0.1, &mut t, pin);
        self.0.0.run_step5(self.0.1, &mut t, &mut a, pin, self.1);
        self.3.2.extend(a.iter().copied());
        (t, a)
    }
    fn trial_ok(&mut self, skip: &[DeclId], pin: Option<&DeclSet>) -> Result<DeclSet, ()> {
        let (t, a) = self.trial_pin(skip, pin);
        (!self.absorb(&t, &a)).then_some(t).ok_or(())
    }
    fn trial_keep(&mut self, keep: &[DeclId]) -> Result<DeclSet, ()> {
        self.trial_ok(&self.fa(|d| !keep.contains(&d)), None)
    }
    fn absorb(&mut self, t: &DeclSet, a: &DeclSet) -> bool {
        let (dep, s) = (&self.0.1.deprioritized_impls, &self.3);
        let ok =
            |d: &DeclId| t.contains(d) && !dep.contains(d) && !s.0.contains(d) && !s.1.contains(d);
        let f: Vec<_> = s_set(a).into_iter().filter(ok).collect();
        self.3.0.extend(f.iter().copied());
        self.2.extend(&f);
        !f.is_empty()
    }
    fn hdr_skip(&mut self, rb: &DeclSet, ex: impl IntoIterator<Item = DeclId>) -> HdrRes {
        let mut s = rb.clone();
        s.extend(ex);
        self.0.0.propagate_both(self.0.1, &mut s, None);
        let h = self.0.0.check_hdr(&s, None, self.1);
        (s, h)
    }
    fn hdr_keep(&mut self, u: &[DeclId], k: &DeclSet) -> PackageHeaders {
        let mut dep = self.0.1.deprioritized_impls.clone();
        dep.extend(u.iter().copied().filter(|d| !k.contains(d)));
        self.0.0.check_hdr(self.0.2, Some(&dep), self.1)
    }
    fn hdr_errs(&mut self, u: &[DeclId], k: &DeclSet) -> DeclSet {
        self.hdr_keep(u, k).error_decls
    }
    fn eval_m(&mut self, t: &DeclSet, rs: &RS<'_>) -> ScoredEval {
        let (fs, _, dg) = self.rt_sema(t);
        let ev = collect_runtime_eval(&dg, rs.0.2, fs);
        let m = ev.metrics_vs(&rs.0.0, self.0.0.ast);
        (ev, m)
    }
    fn eval_all(&mut self, c: &mut Option<DiagSet>) -> Result<(RuntimeEval, ExtScore), ()> {
        let ta = self.trial_ok(&self.2.clone(), None)?;
        let (fs, _, dg) = self.rt_sema(&ta);
        let ev = collect_runtime_eval(&dg, self.orig_errs(c), fs);
        let bx = ExtScore::from_new(ev.new_errors);
        Ok((ev, bx))
    }
    fn poison_help(&mut self, nodes: &[DeclId]) -> PH {
        let h0 = self.hdr_keep(nodes, &HashSet::new());
        let [mut p, mut h, mut r] = std::array::from_fn(|_| vec![Vec::new(); nodes.len()]);
        for (ui, &u) in nodes.iter().enumerate() {
            let eu = self.hdr_errs(nodes, &HashSet::from([u]));
            for (vi, &v) in nodes.iter().enumerate().filter(|&(vi, _)| vi != ui) {
                if !h0.error_decls.contains(&v) && eu.contains(&v) {
                    push_at(&mut p, ui, vi);
                } else if h0.error_decls.contains(&v) && !eu.contains(&v) {
                    push_at(&mut h, ui, vi);
                    push_at(&mut r, vi, ui);
                }
            }
        }
        PH(h0, p, h, r)
    }
    fn one_step(&mut self, (rb, ra): DPair<'_>, seeds: &[DeclId]) -> HdrRes {
        let (mut ss, eff) = (to_set(seeds), &self.0.1.effective_orig_errors);
        let cur = loop {
            let (_, c) = self.hdr_skip(rb, ss.iter().copied());
            let (prev, ce, a) = (ss.len(), &c.error_decls, &self.3.0);
            let ok =
                |w: &DeclId| a.contains(w) && !ra.contains(w) && ce.contains(w) && !eff.contains(w);
            ss.extend(c.ambiguous_winner_impls.iter().copied().filter(ok));
            if ss.len() == prev {
                break c;
            }
        };
        (ss, cur)
    }
    fn healing(&mut self, excl: &DeclSet, (rb, re, ra): (&DeclSet, &DeclSet, &DeclSet)) -> Heal {
        let (im, act) = (idx_map(&self.2), self.2.clone());
        let (mut heals, mut seeds, mut healers) =
            (vec![Vec::new(); act.len()], Vec::new(), HashSet::new());
        for &sd in act.iter().filter(|&&d| !excl.contains(&d)) {
            let (ss, c1) = self.one_step((rb, ra), &[sd]);
            let ce = &c1.error_decls;
            let ok = |x: &DeclId| {
                re.contains(x) && !ce.contains(x) && !excl.contains(x) && !ss.contains(x)
            };
            let ts: Vec<_> = act
                .iter()
                .enumerate()
                .filter_map(|(v, x)| ok(x).then_some(v))
                .collect();
            if !ts.is_empty() {
                healers.extend(ss.iter().copied());
                for &si in ss.iter().filter_map(|s| im.get(s)) {
                    if let Some(a) = heals.get_mut(si) {
                        a.extend(&ts);
                        a.sort_unstable();
                        a.dedup();
                    }
                }
            }
            seeds.push((sd, ss));
        }
        let reach = transitive_closure_bfs(&heals);
        let (mut cyc, mut sccs, mut seen) = (HashSet::new(), Vec::new(), HashSet::new());
        for (i, &di) in act.iter().enumerate() {
            let mut scc: Vec<_> = scc_indices(&reach, i)
                .into_iter()
                .filter_map(|j| act.get(j).copied())
                .collect();
            if scc.len() >= 2 {
                scc.sort_by_key(|d| d.index());
                cyc.insert(di);
                sccs.extend((scc.len() < act.len() && seen.insert(scc.clone())).then_some(scc));
            }
        }
        Heal(heals, seeds, (healers, cyc), sccs)
    }
    fn rt_sema(&mut self, trial: &DeclSet) -> (DeclSet, TypedPackage, DiagnosticBag) {
        let (mut fs, (e, st, _)): (Cow<'_, DeclSet>, _) = (Cow::Borrowed(trial), self.0);
        if !st.effective_orig_errors.is_empty() {
            let mut sd = st.deprioritized_impls.clone();
            sd.extend(self.2.iter().copied().filter(|d| trial.contains(d)));
            let od = e.check_hdr(e.macros_only, Some(&sd), self.1);
            let mut se = st.effective_orig_errors.clone();
            se.retain(|d| od.error_decls.contains(d));
            if se.len() < st.effective_orig_errors.len() {
                let im = e.inherent_methods_by_impl;
                let pin = compute_pinned_inherent_impls(im, &se, &e.orig.duplicate_decls);
                let sst = StripBaseline {
                    pinned_inherent_impls: pin,
                    deprioritized_impls: sd,
                    effective_orig_errors: se,
                    tracked_ambiguous_winners: HashSet::new(),
                    latest_orig_deprio: Some(od),
                };
                let mut sim = e.build_base_stripped(&sst);
                e.run_step5(&sst, &mut sim, &mut HashSet::new(), None, self.1);
                fs = Cow::Owned(sim);
            }
        }
        let mut ast = e.ast.clone();
        apply_stripped_decls(&mut ast, fs.as_ref());
        let mut dg = DiagnosticBag::new();
        let tp = mink_sema::check_package(&ast, self.1, &mut dg);
        (fs.into_owned(), tp, dg)
    }
    fn stage2_keep(&mut self, cx: &mut P2<'_>, keep: &DeclSet) -> Result<Option<DeclSet>, ()> {
        let skip = filter_decls(cx.0, |d| !keep.contains(&d));
        let key = sorted_key(&skip);
        if cx.3.0.contains_key(&key) {
            return Ok(None);
        }
        let t = self.trial_ok(&skip, None)?;
        let surv = filter_decls(cx.0, |w| !t.contains(&w));
        if !surv.is_empty() {
            cx.3.1.extend(surv);
            cx.3.2.push(t.clone());
        }
        cx.3.0.insert(key, t.clone());
        if keep.iter().any(|k| t.contains(k)) {
            let _ = self.trial_ok(&skip, Some(keep))?;
        }
        Ok(Some(t))
    }
    fn expand_core(&mut self, cx: &mut P2<'_>, ci: CoreIn<'_>, stop: Option<DeclId>) -> StepRes {
        let ((core, ec, pool), n, prev) = (ci, cx.0.len(), cx.3.1.len());
        let (c_err, c_ok): (Vec<_>, Vec<_>) = core.iter().copied().partition(|d| ec.contains(d));
        let (mut c_p, mut dir_h) = (HashSet::new(), HashSet::new());
        for &u in pool.iter().filter(|&&u| !core.contains(&u)) {
            if pois_conf(u, core, cx) {
                c_p.insert(u);
                continue;
            }
            let e = self.hdr_errs(cx.0, &ch_set(core, &[u]));
            if any_in(&c_ok, &e) {
                c_p.insert(u);
            } else if !all_in(&c_err, &e) {
                dir_h.insert(u);
            }
        }
        let safe = filter_decls(pool, |d| {
            cx.3.1.contains(&d) && !core.contains(&d) && !c_p.contains(&d)
        });
        let pois = f_set(cx.0, |d| !cx.3.1.contains(&d) || c_p.contains(&d));
        let b_core = u_sets(core, &dir_h);
        let (bases, picks, _, _) = helper_bases((&b_core, &pois, &safe), cx, MAX_PICKS);
        let try_ks = |sv: &mut Self, cx: &mut P2<'_>, ks: &DeclSet| {
            if ks.len() <= 1 || ks.len() >= n {
                return Ok(false);
            }
            let t = sv.stage2_keep(cx, ks)?;
            Ok(t.is_some_and(|t| stop.map_or_else(|| cx.3.1.len() > prev, |v| !t.contains(&v))))
        };
        if !dir_h.is_empty() && try_ks(self, cx, &b_core)? {
            return Ok(true);
        }
        for b in &bases {
            if try_ks(self, cx, b)? {
                return Ok(true);
            }
        }
        let mut seen = HashSet::new();
        for (pi, pick) in picks.iter().enumerate() {
            for (bi, b) in bases.iter().enumerate() {
                let ks = ch_set(b, pick);
                if ks.len() <= 1 || ks.len() >= n || !seen.insert(s_set(&ks)) {
                    continue;
                }
                let run = (pi == 0 && bi == 0) || {
                    let e = self.hdr_errs(cx.0, &ks);
                    let ok_c = core.is_disjoint(&e) || !all_in(&c_err, &e);
                    stop.map_or(ok_c, |v| !e.contains(&v))
                };
                if run && try_ks(self, cx, &ks)? {
                    return Ok(true);
                }
            }
        }
        Ok((!picks.is_empty() && try_ks(self, cx, &ch_set(core, &safe))?) || cx.3.1.len() > prev)
    }
    fn probe_res_pool(&mut self, cx: &mut P2<'_>, rc: &mut ResC<'_>, pool: &[DeclId]) -> StepRes {
        let (bases, picks, q_iso, iso) = helper_bases((rc.0.0, rc.0.3, pool), cx, rc.1.0);
        let try_e =
            |sv: &mut Self, cx: &mut P2<'_>, rc: &mut ResC<'_>, b: &DeclSet, ex: &[DeclId]| {
                let aug = ch_set(b, ex);
                if aug.len() <= rc.0.0.len() || aug.len() >= cx.0.len() || !rc.2.insert(s_set(&aug))
                {
                    return Ok(false);
                }
                let (prev, err) = (cx.3.1.len(), sv.hdr_errs(cx.0, &aug));
                let ok = rc.0.0.iter().filter(|s| !err.contains(s)).count();
                if ok == rc.0.0.len() {
                    sv.stage2_keep(cx, &aug)?;
                    Ok(cx.3.1.len() > prev)
                } else if ok > rc.0.1 {
                    sv.expand_core(cx, (&aug, &err, rc.0.2), None)
                } else {
                    Ok(false)
                }
            };
        for b in &bases {
            if try_e(self, cx, rc, b, &[])? {
                return Ok(true);
            }
        }
        for p in &picks {
            for b in std::iter::once(rc.0.0).chain(&bases) {
                if try_e(self, cx, rc, b, p)? {
                    return Ok(true);
                }
            }
        }
        let q_pool = filter_decls(pool, |u| is_q(u, cx));
        if try_e(self, cx, rc, rc.0.0, &q_pool)? {
            return Ok(true);
        }
        let srem = cx.4.min(rc.1.1);
        if srem == 0 {
            return Ok(false);
        }
        let (mut cands, mut sc) = (Vec::new(), HashSet::new());
        let mut push_c = |xs: Vec<DeclId>, df: Vec<DeclId>| {
            cands.extend((xs.len() >= 2 && sc.insert(sorted_key(&xs))).then_some((xs, df)));
        };
        let mg = |a: &[DeclId], b: &[DeclId]| {
            let s: DeclSet = a.iter().chain(b).copied().collect();
            filter_decls(pool, |u| s.contains(&u))
        };
        picks
            .iter()
            .for_each(|p| push_c(mg(p, &q_iso), q_iso.clone()));
        let nq = iso.len() > q_iso.len();
        if nq {
            push_c(iso.clone(), iso.clone());
        }
        push_c(q_pool.clone(), q_pool);
        if nq {
            picks.iter().for_each(|p| push_c(mg(p, &iso), iso.clone()));
        }
        let (mut lrem, mut found) = (srem, false);
        for (mode, k) in [(0u8, 1usize), (0, 2), (0, 3), (1, 1), (2, 2), (3, 0)] {
            for (c, df) in &cands {
                if found || lrem == 0 {
                    break;
                }
                let (drop, rest) = (
                    mode != 3,
                    (mode == 1).then(|| filter_decls(c, |x| !df.contains(&x))),
                );
                let src: &[DeclId] = match mode {
                    0 => df,
                    1 => rest.as_deref().unwrap_or(&[]),
                    _ => c,
                };
                let hi = 3.min(c.len().saturating_sub(2));
                let r = if drop { k..=k } else { 1..=hi };
                if (!drop || (c.len() > k && src.len() >= k)) && !r.is_empty() {
                    let mut hit = false;
                    let _ = each_comb(src, r, (&mut 0, 192), |cb| {
                        if lrem == 0 {
                            return Ok(true);
                        }
                        let owned = drop.then(|| filter_decls(c, |x| !cb.contains(&x)));
                        let ex = owned.as_deref().unwrap_or(cb);
                        let b4 = rc.2.len();
                        let h = try_e(self, cx, rc, rc.0.0, ex)?;
                        lrem = lrem.saturating_sub(rc.2.len().saturating_sub(b4));
                        hit |= h;
                        Ok(h || lrem == 0)
                    })?;
                    found = hit;
                }
            }
        }
        cx.4 = cx.4.saturating_sub(srem.saturating_sub(lrem));
        Ok(found)
    }
    fn probe_res_sub(&mut self, cx: &mut P2<'_>, ss: SubSeen<'_>, lim: SubLim) -> StepRes {
        let ((sub, seen), (prev, rl, cov)) = (ss, lim);
        if sub.is_empty() || sub.len() >= cx.0.len() {
            return Ok(false);
        }
        let esub = self.hdr_errs(cx.0, sub);
        let sok: DeclSet = sub.difference(&esub).copied().collect();
        if !sok.is_empty() {
            let full = sok.len() == sub.len();
            self.stage2_keep(cx, if full { sub } else { &sok })?;
            if cx.3.1.len() > prev || full {
                return Ok(cx.3.1.len() > prev);
            }
        }
        let compat = filter_decls(cx.0, |d| cx.3.1.contains(&d) && !pois_conf(d, sub, cx));
        if compat.is_empty() {
            return Ok(false);
        }
        if !sok.is_empty() && self.expand_core(cx, (sub, &esub, &compat), None)? {
            return Ok(true);
        }
        let pois = f_set(cx.0, |d| !cx.3.1.contains(&d));
        let big = sub.len() + 1 >= rl || rl <= 6;
        let cap = if big { MAX_PICKS } else { 8 };
        let bmc = match (rl, sub.len()) {
            (..=2, _) => 96,
            (r, s) if s + 1 >= r => 64,
            (..=6, ..=2) => 32,
            _ => 16,
        };
        let mut rc = ResC(
            (sub, sok.len(), &compat, &pois),
            (cap, cov.unwrap_or(bmc)),
            seen,
        );
        let rel = rel_compat(self.0.0.ast, cx, sub, &compat);
        if !rel.is_empty() && self.probe_res_pool(cx, &mut rc, &rel)? {
            return Ok(true);
        }
        if rel.len() < compat.len() {
            rc.1.1 = 0;
            return self.probe_res_pool(cx, &mut rc, &compat);
        }
        Ok(false)
    }
    fn phase2_residual(&mut self, cx: &mut P2<'_>, prev: usize) -> Void {
        let (e, res) = (self.0.0, filter_decls(cx.0, |d| !cx.3.1.contains(&d)));
        let live = peel_unconditional_residual(e.ast, e.orig, &cx.2.0, self.0.2, cx.0, &res);
        let rl = live.len();
        if rl == 0 {
            return Ok(());
        }
        cx.4 = MAX_MASK;
        let (all_l, mut probes) = (to_set(&live), 0usize);
        let mut top = vec![(all_l.clone(), HashSet::new())];
        if rl >= 3 {
            top.extend(live.iter().map(|d| {
                let mut s = all_l.clone();
                s.remove(d);
                (s, HashSet::new())
            }));
        }
        let (waves, cov) = if rl >= 5 { (2, Some(32)) } else { (1, None) };
        for w in 0..waves {
            for (i, (sub, seen)) in top.iter_mut().enumerate() {
                if w == 0 && i > 0 {
                    if probes >= MAX_RES {
                        return Ok(());
                    }
                    probes += 1;
                }
                if self.probe_res_sub(cx, (sub, seen), (prev, rl, cov))? {
                    return Ok(());
                }
            }
            if cx.4 == 0 {
                break;
            }
        }
        if rl >= 2 {
            let mc = if rl == 2 { 1 } else { rl - 2 };
            each_comb(&live, 1..=mc, (&mut probes, MAX_RES), |s| {
                self.probe_res_sub(cx, (&to_set(s), &mut HashSet::new()), (prev, rl, None))
            })?;
        }
        Ok(())
    }
    fn phase2_discover(&mut self, sn: &[DeclId], ph: &PH, p2: &mut P2S) -> Void {
        let mut cx = P2(sn, idx_map(sn), ph, p2, 0);
        let (n, reach, mut sg) = (sn.len(), transitive_closure_bfs(&cx.2.3), HashSet::new());
        for i in 0..n {
            if sn.get(i).is_some_and(|d| cx.3.1.contains(d)) {
                continue;
            }
            let dep: Vec<_> = (0..n).filter(|&j| bit(&reach, i, j)).collect();
            for xs in [dep, scc_indices(&reach, i)] {
                let mut g: Vec<_> = xs.into_iter().filter_map(|j| sn.get(j).copied()).collect();
                g.sort_by_key(|d| d.index());
                if g.len() > 1 && g.len() < n && sg.insert(g.clone()) {
                    self.stage2_keep(&mut cx, &to_set(&g))?;
                }
            }
        }
        while cx.3.1.len() < n {
            let prev = cx.3.1.len();
            for v in filter_decls(sn, |d| !cx.3.1.contains(&d)) {
                let Some(&vi) = cx.1.get(&v).filter(|_| !cx.3.1.contains(&v)) else {
                    continue;
                };
                let vs = bfs_from(&[&cx.2.2, &cx.2.3], n, vi);
                let c: DeclSet = sn
                    .iter()
                    .zip(vs)
                    .filter_map(|(&d, b)| b.then_some(d))
                    .collect();
                let ec = self.hdr_errs(sn, &c);
                self.expand_core(&mut cx, (&c, &ec, sn), Some(v))?;
            }
            if cx.3.1.len() == prev {
                self.phase2_residual(&mut cx, prev)?;
                if cx.3.1.len() == prev {
                    break;
                }
            }
        }
        Ok(())
    }
    fn try_keep(
        &mut self,
        c: &DeclSet,
        dd: bool,
        rs: &mut RS<'_>,
        acc: impl Fn(&RS<'_>, &DeclSet, WorldMetrics) -> bool,
    ) -> StepRes {
        if c.is_empty() || c.len() >= self.2.len() || (dd && !rs.2.insert(s_set(c))) {
            return Ok(false);
        }
        let t = self.trial_ok(&self.fa(|d| !c.contains(&d)), None)?;
        let k = f_set(&self.2, |d| !t.contains(&d));
        if k.is_empty() || k.len() >= self.2.len() {
            return Ok(false);
        }
        let (ev, m) = self.eval_m(&t, rs);
        if acc(rs, &k, m) {
            rs.3 = (k, ev, m);
        }
        Ok(true)
    }
    fn search_comps(&mut self, ci: CompIn<'_>, cs: DPair<'_>, rs: &mut RS<'_>) -> Void {
        let ((sub, im, g), (cyc, nc), ws) = (ci, cs, &rs.1);
        let adj = conflict_adj(sub, ws, im, g);
        let mut comps = Vec::new();
        for rc in induced_components(&adj, None) {
            let loc: Vec<_> = rc
                .into_iter()
                .filter_map(|l| Some((l, *sub.get(l)?)))
                .collect();
            let dom = |i: usize, j: usize| {
                j != i
                    && ws.get(i).zip(ws.get(j)).is_some_and(|(a, b)| {
                        cnt_in(&b.kept, cyc) < cnt_in(&a.kept, cyc) && sub_of(&b.kept, &a.kept)
                    })
            };
            let ok_l = |&(_, i): &(usize, usize)| {
                ws.get(i).is_some() && !loc.iter().any(|&(_, j)| dom(i, j))
            };
            let pr: Vec<_> = loc.iter().copied().filter(ok_l).collect();
            let mut comp = if pr.is_empty() { loc } else { pr };
            let ck = |w: &ScoredWorld| {
                let k = &w.kept;
                let a = (cnt_in(k, cyc), !any_in(k, nc), w.metrics.ext);
                (a, R(k.len()), ids_of(k))
            };
            let d = ((usize::MAX, true, MAX_EXT), R(0), Vec::new());
            comp.sort_by_key(|&(_, i)| ws.get(i).map_or_else(|| d.clone(), ck));
            if comp.is_empty() {
                continue;
            }
            let (lids, vals): (Vec<_>, Vec<_>) = comp.into_iter().unzip();
            let (mut chs, clq) = map_mis(&adj, &lids, &vals, MAX_MIS);
            if !clq {
                chs.sort_by_key(|ch| rs.ch_rank(ch, cyc, nc));
            }
            comps.extend((!chs.is_empty()).then_some((chs, !clq)));
        }
        comps.sort_by_key(|(chs, _)| {
            let wi = || chs.iter().flatten().filter_map(|&i| ws.get(i));
            let f = wi()
                .next()
                .and_then(|w| w.kept.first())
                .map_or(usize::MAX, |d| d.index());
            let alt = wi().any(|w| w.eval.new_errors != rs.0.0.new_errors || rs.alt_e(w));
            (!alt, wi().all(|w| all_in(&w.kept, cyc)), f)
        });
        let (c_chs, nclq): (Vec<_>, Vec<_>) = comps.into_iter().unzip();
        let cc = c_chs.len();
        if cc == 0 || (cc < 2 && !c_chs.iter().flatten().any(|ch| ch.len() >= 2)) {
            return Ok(());
        }
        let mut bud = MAX_CONJ;
        let step = |sv: &mut Self, r: &mut RS<'_>, b: &mut usize, ids: &[usize]| {
            if *b == 0 || r.3.2.ext == ExtScore::ZERO {
                return Ok(false);
            }
            let u = r.u_if(Some(ids), |_| true);
            *b = b.saturating_sub(usize::from(
                sv.try_keep(&u, true, r, |r, k, m| r.better(m, k, cyc))?,
            ));
            Ok(true)
        };
        let lens: Vec<_> = c_chs.iter().map(Vec::len).collect();
        for t in cartesian_bfs_tuples(&lens, &nclq, MAX_CONJ * 4) {
            if !step(self, rs, &mut bud, &pick_t(&c_chs, &t))? {
                break;
            }
        }
        if bud > 0 && rs.3.1.new_errors > 0 && cc >= 2 {
            'nc: for (chs, &nf) in c_chs.iter().zip(&nclq) {
                for ch in chs.iter().filter(|ch| nf && ch.len() >= 2).take(4) {
                    if !step(self, rs, &mut bud, ch)? {
                        break 'nc;
                    }
                }
            }
            'pr: for (c1, a) in c_chs.iter().enumerate() {
                let tail = c_chs.get(c1 + 1..).unwrap_or(&[]);
                for (b, x) in tail
                    .iter()
                    .flat_map(|b| a.iter().take(2).map(move |x| (b, x)))
                {
                    for y in b.iter().take(2) {
                        let ids: Vec<_> = x.iter().chain(y).copied().collect();
                        if !step(self, rs, &mut bud, &ids)? {
                            break 'pr;
                        }
                    }
                }
            }
        }
        Ok(())
    }
    fn search_conj(
        &mut self,
        (pool, ctx): (&[usize], ConjCtx<'_>),
        ph_c: &mut Option<PH>,
        rs: &mut RS<'_>,
    ) -> Void {
        let ((s3, hc, ah), cyc) = (ctx, &ctx.0.2.1);
        let nc: DeclSet = s3.2.0.difference(cyc).copied().collect();
        let im = idx_map(&self.2);
        let h_it = nc.iter().filter_map(|d| s3.0.get(*im.get(d)?)).flatten();
        let h_nc: DeclSet = h_it.filter_map(|&i| self.2.get(i).copied()).collect();
        let (p, ok2) = (Some(pool), u_sets(&nc, hc));
        let s1 = rs.u_if(p, |w| !any_in(&w.kept, &s3.2.0));
        let s2 = rs.u_if(p, |w| all_in(&w.kept, &ok2));
        let s3u = rs.u_if(p, |w| !any_in(&w.kept, cyc) && !any_in(&w.kept, &h_nc));
        let s4 = rs.u_if(p, |w| !any_in(&w.kept, cyc) && !any_in(&w.kept, &s2));
        for u in [s1, s2, s3u, s4] {
            if rs.3.2.ext == ExtScore::ZERO {
                break;
            }
            self.try_keep(&u, true, rs, |r, k, m| r.better(m, k, cyc))?;
        }
        if rs.3.1.new_errors == 0 {
            return Ok(());
        }
        let act = self.2.clone();
        let ph = ph_c.get_or_insert_with(|| self.poison_help(&act));
        let (ws, nts) = (&rs.1, &s3.3);
        let cov = |k: &[DeclId], i| {
            let sub = |d: &DeclId| {
                let hit = |&j: &usize| {
                    j != i
                        && ws
                            .get(j)
                            .is_some_and(|w| w.kept.contains(d) && sub_of(&w.kept, k))
                };
                pool.iter().any(hit)
            };
            k.len() > 1 && k.iter().all(sub)
        };
        let keep_at = |&i: &usize| ws.get(i).is_some_and(|w| !cov(&w.kept, i));
        let at: Vec<_> = pool.iter().copied().filter(keep_at).collect();
        let bp: &[usize] = if at.len() >= 2 { &at } else { pool };
        let g = (s3.0.as_slice(), ah, ph.1.as_slice());
        let (mut views, mut sv) = (Vec::new(), HashSet::new());
        if !nts.is_empty() {
            let fa = conflict_adj(bp, ws, &im, g);
            let cc = |k: Option<&[bool]>, nt: bool| {
                let cs = induced_components(&fa, k);
                cs.iter().filter(|c| !nt || c.len() >= 2).count()
            };
            let (b_nt, b_all) = (cc(None, true), cc(None, false));
            let (mut b1, mut b2, mut hits) = (DeclSet::new(), DeclSet::new(), Vec::new());
            for scc in nts {
                let ss = to_set(scc);
                let ok_s = |&i: &usize| ws.get(i).is_some_and(|w| !any_in(&w.kept, &ss));
                let m: Vec<_> = bp.iter().map(ok_s).collect();
                hits.push((0..m.len()).filter(|&l| m.get(l) == Some(&false)).collect());
                if cc(Some(&m), true) > b_nt {
                    b1.extend(scc);
                }
                if cc(Some(&m), false) > b_all {
                    b2.extend(scc);
                }
            }
            let (ni, ai) = multi_bridge_sccs(&fa, &hits);
            let su = |is: &[usize]| -> DeclSet {
                is.iter()
                    .filter_map(|&i| nts.get(i))
                    .flatten()
                    .copied()
                    .collect()
            };
            for ex in [b1, b2, su(&ni), su(&ai)] {
                if !ex.is_empty() {
                    let ok = |i: &usize| ws.get(*i).is_some_and(|w| !any_in(&w.kept, &ex));
                    let v: Vec<_> = bp.iter().copied().filter(ok).collect();
                    views.extend((v.len() >= 2 && sv.insert(v.clone())).then_some(v));
                }
            }
        }
        views.extend(sv.insert(bp.to_vec()).then(|| bp.to_vec()));
        for v in views {
            if rs.3.1.new_errors == 0 {
                break;
            }
            self.search_comps((&v, &im, g), (cyc, &nc), rs)?;
        }
        Ok(())
    }
    fn keep_c2(&mut self, k: &[DeclId], p: &DeclSet) -> Result<Option<(Vec<DeclId>, DeclSet)>, ()> {
        let t = self.trial_keep(k)?;
        Ok(p.iter()
            .all(|d| !t.contains(d))
            .then(|| (self.kept_in(&t), t)))
    }
    fn eval_c2(&mut self, k: &[DeclId], t: &DeclSet, c2: &mut C2<'_>) -> ScoredEval {
        if let Some(h) = c2.2.get(k) {
            return h.clone();
        }
        if let Some(w) = c2.1.1.iter().find(|w| w.kept == k) {
            return (w.eval.clone(), w.metrics);
        }
        c2.2.entry(k.to_vec())
            .or_insert_with(|| self.eval_m(t, c2.1))
            .clone()
    }
    fn c2_step(&mut self, k: &[DeclId], req: &[DeclId], c2: &mut C2<'_>) -> OptStep {
        let Some((nk, t)) = self.keep_c2(k, c2.0)? else {
            return Ok(None);
        };
        if nk.is_empty() || nk.len() >= self.2.len() || !req.iter().all(|d| nk.contains(d)) {
            return Ok(None);
        }
        let (ev, m) = self.eval_c2(&nk, &t, c2);
        Ok(Some((nk, ev, m)))
    }
    fn restore_c2(&mut self, cur: &mut C2Step, wk: &[DeclId], c2: &mut C2<'_>) -> Void {
        let mut probes = 0usize;
        for _ in 0..wk.len() {
            let ck = rt_key(cur.2);
            if ck == (0, 0, 0) || cur.0.len() >= wk.len() {
                break;
            }
            let rem = filter_decls(wk, |d| !cur.0.contains(&d));
            let (mut b1, mut s1) = (None, Vec::with_capacity(rem.len()));
            for &u in &rem {
                let nx: Vec<_> = cur.0.iter().copied().chain([u]).collect();
                let (mut r, mut si) = (ck, cur.2.internal_reappeared);
                if let Some(st) = self.c2_step(&nx, &[u], c2)? {
                    (r, si) = (rt_key(st.2), st.2.internal_reappeared);
                    let sc = (r, si, u);
                    if rt_bet(st.2, cur.2) && b1.as_ref().is_none_or(|(bs, _)| sc < *bs) {
                        b1 = Some((sc, st));
                        if r == (0, 0, 0) && si <= cur.2.internal_reappeared {
                            break;
                        }
                    }
                }
                s1.push((r, si, u));
            }
            if let Some((_, st)) = b1 {
                *cur = st;
                continue;
            }
            if rem.len() < 2 || probes >= MAX_CONJ {
                break;
            }
            let ct = self.trial_keep(&cur.0)?;
            let (_, tp, dg) = self.rt_sema(&ct);
            let er = c2_body_rel(self.0.0, (&tp, &dg), (cur, &rem, c2.1.0.2));
            let ci = cur.2.internal_reappeared;
            let rk = |(r, si, u)| (!er.contains(&u), r > ck, si > ci, r, u);
            let mut rks: Vec<_> = s1.into_iter().map(rk).collect();
            rks.sort_unstable();
            let (mut found, mut tried) = (None, HashSet::new());
            for ti in 0..4u8 {
                let ok = |&&(nr, w, ig, _, _): &&(bool, bool, bool, _, _)| {
                    ti == 3 || (!nr && ti == 1) || (!w && !ig && (ti == 2 || !nr))
                };
                let pool: Vec<_> = rks.iter().filter(ok).map(|x| x.4).collect();
                if found.is_some() || pool.len() < 2 || probes >= MAX_CONJ {
                    continue;
                }
                let _ = each_comb(&pool, 2..=pool.len().min(3), (&mut 0, usize::MAX), |add| {
                    if probes >= MAX_CONJ {
                        return Ok(true);
                    }
                    if !tried.insert(sorted_key(add)) {
                        return Ok(false);
                    }
                    probes += 1;
                    let nx: Vec<_> = cur.0.iter().chain(add).copied().collect();
                    if let Some(st) = self.c2_step(&nx, add, c2)?
                        && rt_bet(st.2, cur.2)
                    {
                        found = Some(st);
                        return Ok(true);
                    }
                    Ok(false)
                })?;
            }
            let Some(st) = found else { break };
            *cur = st;
        }
        Ok(())
    }
    fn min_c2(&mut self, (w, bcp): WSet<'_>, rs: &RS<'_>, ec: &mut EvalCache) -> OptC2 {
        let wk = &w.kept;
        let pt = self.trial_ok(
            &self.fa(|d| !wk.contains(&d) && !bcp.contains(&d)),
            Some(bcp),
        )?;
        let pv = filter_decls(wk, |d| pt.contains(&d));
        let pois = to_set(&pv);
        if pois.is_empty() {
            return Ok(None);
        }
        let unp = filter_decls(wk, |d| !pt.contains(&d));
        let (mut ch, mut ct) = (wk.clone(), None);
        if !unp.is_empty() {
            if let Some((nk, tp)) = self.keep_c2(&pv, &pois)? {
                (ch, ct) = (nk, Some(tp));
            } else {
                for &u in &unp {
                    if ch.contains(&u)
                        && let Some((nk, tu)) =
                            self.keep_c2(&filter_decls(&ch, |d| d != u), &pois)?
                    {
                        (ch, ct) = (nk, Some(tu));
                    }
                }
            }
        }
        let mut c2 = C2(&pois, rs, ec);
        let rt_ok = |m: WorldMetrics| m.ext.new_errors <= rs.0.1.new_errors && m.ext.swallowed == 0;
        let mut cur = match ct {
            Some(tp) => {
                let (ev, m) = self.eval_c2(&ch, &tp, &mut c2);
                (ch, ev, m)
            }
            None => (wk.clone(), w.eval.clone(), w.metrics),
        };
        if rt_key(cur.2) != (0, 0, 0) && cur.0.len() < wk.len() {
            self.restore_c2(&mut cur, wk, &mut c2)?;
        }
        if !rt_ok(cur.2) && cur.0.len() < wk.len() {
            let (mut rt, i_ok) = ((wk.clone(), w.eval.clone(), w.metrics), rt_ok(w.metrics));
            let ok_s = |r: WorldMetrics, s: WorldMetrics| {
                if rt_ok(r) {
                    rt_ok(s) && rt_key(s) <= rt_key(r)
                } else {
                    rt_ok(s) || rt_bet(s, r)
                }
            };
            for pass in 0..2 {
                if pass == 1 && (i_ok || !rt_ok(rt.2)) {
                    break;
                }
                for &u in &unp {
                    if !rt.0.contains(&u) {
                        continue;
                    }
                    if let Some(st) =
                        self.c2_step(&filter_decls(&rt.0, |d| d != u), &[], &mut c2)?
                        && ok_s(rt.2, st.2)
                    {
                        rt = st;
                    }
                }
            }
            cur = rt;
        }
        let (ch, ev, m) = cur;
        if ch.is_empty() || ch.len() >= self.2.len() || any_in(&ch, bcp) || !rt_ok(m) {
            return Ok(None);
        }
        let ptm = (ch.len() < wk.len())
            .then(|| {
                let sk = self.fa(|d| !ch.contains(&d) && !bcp.contains(&d));
                self.trial_ok(&sk, Some(bcp))
            })
            .transpose()?
            .unwrap_or(pt);
        Ok(Some((ch, ev, m, ptm)))
    }
    fn solve_round(&mut self, (be, ba): DPair<'_>, oec: &mut Option<DiagSet>) -> StepRes {
        let empty = HashSet::new();
        // Phase 1: Leave-One-Out + pinned-LOO discovery.
        let (snap, mut p2, mut casc) = (self.2.clone(), P2S::default(), false);
        for &c in &snap {
            let skip = filter_decls(&snap, |x| x != c);
            let (t, a) = self.trial_pin(&skip, None);
            casc |= self.absorb(&t, &a);
            p2.0.insert(sorted_key(&skip), t.clone());
            if !t.contains(&c) {
                p2.1.insert(c);
                p2.2.push(t);
            } else {
                let (pt, pa) = self.trial_pin(&skip, Some(&HashSet::from([c])));
                casc |= self.absorb(&pt, &pa);
            }
        }
        if casc {
            return Err(());
        }
        // Phase 2: Exact Support/Poison World Discovery.
        let mut ph_c = (p2.1.len() < snap.len())
            .then(|| {
                let ph = self.poison_help(&snap);
                self.phase2_discover(&snap, &ph, &mut p2).map(|()| ph)
            })
            .transpose()?;
        // Airtight 3-Lock Permanent Exoneration.
        let must = filter_decls(&snap, |d| !p2.1.contains(&d));
        let (mset, mut r_ea) = (to_set(&must), None);
        if !must.is_empty() && !p2.1.is_empty() {
            let vt = self.trial_ok(&must, None)?;
            let mut safe = false;
            if p2.1.iter().all(|v| !vt.contains(v)) && self.3.1.iter().all(|e| !vt.contains(e)) {
                let ph = ph_c.get_or_insert_with(|| self.poison_help(&snap));
                let ed = self.hdr_errs(&snap, &mset);
                let is_m = |&mi: &usize| snap.get(mi).is_some_and(|m| mset.contains(m));
                let m_bad = must
                    .iter()
                    .any(|m| !ph.0.error_decls.contains(m) || !ed.contains(m));
                let p_hit = snap
                    .iter()
                    .zip(&ph.1)
                    .any(|(x, vs)| p2.1.contains(x) && vs.iter().any(is_m));
                let mut rev = m_bad || p_hit;
                let hm = |sv: &mut Self, ex: &[DeclId]| {
                    let (_, c) = sv.hdr_skip(sv.0.2, ex.iter().copied());
                    must.iter()
                        .any(|m| be.contains(m) && !c.error_decls.contains(m))
                };
                if !rev {
                    let cs = filter_decls(&snap, |d| p2.1.contains(&d));
                    rev = hm(self, &cs) || cs.iter().any(|&x| hm(self, &[x]));
                }
                if !rev {
                    let (ea, bx) = self.eval_all(oec)?;
                    let (fs, _, dg) = self.rt_sema(&vt);
                    let ev = collect_runtime_eval(&dg, self.orig_errs(oec), fs);
                    let ext = ev.metrics_vs(&ea, self.0.0.ast).ext;
                    safe = ext.le_all(bx) && ext.new_errors == 0;
                    r_ea = Some((ea, bx));
                }
            }
            if safe {
                if self.exonerate(filter_decls(&snap, |v| p2.1.contains(&v))) {
                    return Ok(true);
                }
            } else {
                p2.2.extend(self.2.iter().any(|v| !vt.contains(v)).then_some(vt));
            }
        }
        // Phase 3A: Baseline, Both Healing Graphs & Cached World Scoring.
        let (mut dedup, mut tested) = (Vec::new(), HashSet::new());
        for t in p2.2 {
            let k = self.kept_in(&t);
            dedup.extend(
                (!k.is_empty() && k.len() < self.2.len() && tested.insert(k.clone()))
                    .then_some((k, t)),
            );
        }
        let (ea, bx) = r_ea.map_or_else(|| self.eval_all(oec), Ok)?;
        let oe = self.orig_errs(oec);
        let bh = self.healing(&empty, (self.0.2, be, ba));
        let bcp = u_sets(&mset, &bh.2.1);
        let m_opt = (!must.is_empty()).then(|| {
            let (mb, mc) = self.hdr_skip(self.0.2, must.iter().copied());
            let sh = self.healing(&mset, (&mb, &mc.error_decls, &mc.ambiguous_winner_impls));
            (mb, mc.error_decls, mc.ambiguous_winner_impls, sh)
        });
        let (mb, me, ma, s3) = m_opt
            .as_ref()
            .map_or((self.0.2, be, ba, &bh), |(b, e, a, s)| (b, e, a, s));
        let cyc = &s3.2.1;
        let bm = WorldMetrics {
            ext: bx,
            internal_reappeared: 0,
        };
        let (ws, rbest) = (
            Vec::with_capacity(dedup.len()),
            (HashSet::new(), ea.clone(), bm),
        );
        let mut rs = RS((ea, bx, oe), ws, tested, rbest);
        for (kept, trial) in dedup {
            let (eval, metrics) = self.eval_m(&trial, &rs);
            let ks = to_set(&kept);
            if rs.better(metrics, &ks, cyc) {
                rs.3 = (ks, eval.clone(), metrics);
            }
            rs.1.push(ScoredWorld {
                kept,
                eval,
                metrics,
            });
        }
        // Phase 3B Part 1: Simultaneous Unions + Greedy Accumulation.
        let imp = |w: &ScoredWorld| w.metrics.ext.swallowed == 0 && w.metrics.ext < bx;
        let u1 = rs.u_if(None, imp);
        let u2 = rs.u_if(None, |w| w.metrics.ext.le_all(bx) && rs.alt_e(w));
        let u3 = rs.u_if(None, |w| rs.alt_e(w));
        for u in [u1, u2, u3] {
            if !(rs.3.2.ext == ExtScore::ZERO && u.is_subset(&rs.3.0)) {
                self.try_keep(&u, true, &mut rs, |r, k, m| r.better(m, k, cyc))?;
            }
        }
        if rs.3.2.ext > ExtScore::ZERO {
            let mut ord = rs.idx_if(|w| imp(w) || rs.alt_e(w));
            let ok_s = |w: &ScoredWorld| (w.metrics.ext, R(w.kept.len()), ids_of(&w.kept));
            ord.sort_by_key(|&i| rs.1.get(i).map_or((MAX_EXT, R(0), Vec::new()), ok_s));
            for i in ord {
                let Some(w) = rs.1.get(i).filter(|w| !all_in(&w.kept, &rs.3.0)) else {
                    continue;
                };
                let kv = w.kept.clone();
                let cand = ch_set(&rs.3.0, &kv);
                self.try_keep(&cand, true, &mut rs, |r, k, m| {
                    r.3.0.is_subset(k) && all_in(&kv, k) && r.better(m, k, cyc)
                })?;
                if rs.3.2.ext == ExtScore::ZERO {
                    break;
                }
            }
        }
        let mut ac: Option<(DeclSet, Heal)> = None;
        let ens_ac = |c: &mut Option<(DeclSet, Heal)>, sv: &mut Self| {
            if c.is_none() && !cyc.is_empty() {
                let (cb, cc) = sv.hdr_skip(mb, cyc.iter().copied());
                let (ce, ca) = (&cc.error_decls, &cc.ambiguous_winner_impls);
                let ok = |d: DeclId| {
                    !mset.contains(&d) && !cyc.contains(&d) && me.contains(&d) && !ce.contains(&d)
                };
                *c = Some((
                    f_set(&sv.2, ok),
                    sv.healing(&u_sets(&mset, cyc), (&cb, ce, ca)),
                ));
            }
        };
        // Phase 3B Part 2: Exact Articulation-SCC & Non-Clique MIS Conjunctive Resolver.
        if rs.3.1.new_errors > 0 {
            let p1 = rs.idx_if(|w| w.metrics.ext.le_all(bx));
            let p2 = rs.idx_if(|w| {
                w.metrics.ext.new_errors <= rs.0.0.new_errors && w.metrics.ext.swallowed == 0
            });
            let p3 = rs.idx_if(|w| w.metrics.ext.swallowed == 0);
            let mut pl = 1usize;
            for p in [p1, p2, p3] {
                if rs.3.1.new_errors == 0 {
                    break;
                }
                if p.len() > pl {
                    pl = p.len();
                    ens_ac(&mut ac, self);
                    let hc = ac.as_ref().map_or(&empty, |(h, _)| h);
                    let ah = ac.as_ref().map(|(_, g)| g.0.as_slice());
                    self.search_conj((&p, (s3, hc, ah)), &mut ph_c, &mut rs)?;
                }
            }
        }
        // Phase 3B Part 3: Post-Polish.
        if !rs.3.0.is_empty() && rs.3.0.len() < self.2.len() {
            ens_ac(&mut ac, self);
            let mut all_c = cyc.clone();
            all_c.extend(ac.iter().flat_map(|(_, ag)| &ag.2.1));
            let cb: Vec<_> = rs.3.0.intersection(&all_c).copied().collect();
            for c in sorted_key(&cb) {
                if rs.3.0.len() > 1 && rs.3.0.contains(&c) {
                    let cand: DeclSet = rs.3.0.iter().copied().filter(|&d| d != c).collect();
                    self.try_keep(&cand, false, &mut rs, |r, k, m| {
                        k.len() < r.3.0.len() && m.ext.le_all(r.3.2.ext)
                    })?;
                }
            }
            for wi in 0..rs.1.len() {
                let Some(w) = rs.1.get(wi).filter(|w| !all_in(&w.kept, &rs.3.0)) else {
                    continue;
                };
                let kv = w.kept.clone();
                let cand = ch_set(&rs.3.0, &kv);
                if cand.len() >= self.2.len() {
                    continue;
                }
                let (ss, c1) = self.one_step((mb, ma), &kv);
                let (bk, ce) = (&rs.3.0, &c1.error_decls);
                let dead = |x: &DeclId| bk.contains(x) || ss.contains(x) || mset.contains(x);
                if !self
                    .2
                    .iter()
                    .any(|x| me.contains(x) && !ce.contains(x) && !dead(x))
                {
                    let ok_p = |r: &RS<'_>, k: &DeclSet, m: WorldMetrics| {
                        let c_ok = cnt_in(k, &all_c) <= cnt_in(&r.3.0, &all_c);
                        r.3.0.is_subset(k) && all_in(&kv, k) && c_ok && m.ext.le_all(r.3.2.ext)
                    };
                    self.try_keep(&cand, false, &mut rs, ok_p)?;
                }
            }
            let bk = std::mem::take(&mut rs.3.0);
            if self.exonerate(bk) {
                return Ok(true);
            }
        }
        // Phase 3C Rule C1a: `s_mc` Immune Survivors.
        let s_mc = self.fa(|d| mset.contains(&d) || cyc.contains(&d));
        if !s_mc.is_empty() && s_mc.len() < self.2.len() {
            let (tmc, smcs) = (self.trial_ok(&s_mc, None)?, to_set(&s_mc));
            let ks = self.fa(|d| !smcs.contains(&d) && !tmc.contains(&d));
            let sr = f_set(&self.2, |d| !smcs.contains(&d) && tmc.contains(&d));
            let imm = if ks.is_empty() || sr.is_empty() {
                ks.clone()
            } else {
                let pm = self.trial_ok(&s_mc, Some(&sr))?;
                filter_decls(&ks, |d| !pm.contains(&d))
            };
            let ti = if imm.is_empty() {
                None
            } else if imm.len() == ks.len() {
                Some(tmc)
            } else {
                let t = self.trial_keep(&imm)?;
                imm.iter().all(|d| !t.contains(d)).then_some(t)
            };
            if let Some(t) = ti
                && self.eval_m(&t, &rs).1.ext.le_all(bx)
                && self.exonerate(imm)
            {
                return Ok(true);
            }
        }
        // Phase 3C Rule C2 (BEFORE Rule C1b): Exact Poisoned Internal Error Preservation.
        if !bcp.is_empty() {
            let (mut bi, mut ce): (Option<C2Best>, _) = (None, EvalCache::new());
            for w in &rs.1 {
                let mc = w.metrics.internal_reappeared == 0 && w.metrics.ext.le_all(bx);
                let skip_w =
                    w.kept.is_empty() || w.kept.len() >= self.2.len() || any_in(&w.kept, &bcp);
                if skip_w || (mc && (w.metrics.ext.new_errors == 0 || !rs.alt_e(w))) {
                    continue;
                }
                let Some((k, ev, m, ptm)) = self.min_c2((w, &bcp), &rs, &mut ce)? else {
                    continue;
                };
                let pi = ev.reappeared_in_decls(&rs.0.0, self.0.0.ast, &ptm);
                if (mc && m.ext >= w.metrics.ext) || pi == 0 {
                    continue;
                }
                let (ne, ir) = (
                    R(m.ext.new_errors),
                    R(m.internal_reappeared.saturating_sub(pi)),
                );
                let (sc, ids) = (
                    (ne, pi, ir, R(m.ext.external_reappeared), R(k.len())),
                    ids_of(&k),
                );
                if bi
                    .as_ref()
                    .is_none_or(|(ps, pids, _)| sc > *ps || (sc == *ps && ids < *pids))
                {
                    bi = Some((sc, ids, k));
                }
            }
            if let Some((_, _, k)) = bi
                && self.exonerate(k)
            {
                return Ok(true);
            }
        }
        // Phase 3C Rule C1b: Unified Clean-Survivor Strip-Set Loop.
        ens_ac(&mut ac, self);
        let mut hf = s3.2.0.clone();
        hf.extend(ac.iter().flat_map(|(_, ag)| &ag.2.0));
        let is_bad = |w: &ScoredWorld| {
            w.kept.len() == 1
                && (w.metrics.ext.new_errors > bx.new_errors || w.metrics.ext.swallowed > 0)
        };
        let bad = rs.u_if(None, is_bad);
        let try_u = |sv: &mut Self, ex: &DeclSet| {
            let skip = sv.fa(|d| mset.contains(&d) || ex.contains(&d));
            if skip.is_empty() || skip.len() >= sv.2.len() {
                return false;
            }
            let Ok(t) = sv.trial_ok(&skip, None) else {
                return true;
            };
            let k = sv.fa(|d| !t.contains(&d));
            let ok =
                !k.is_empty() && k.len() < sv.2.len() && sv.eval_m(&t, &rs).1.ext.le_all(rs.0.1);
            ok && sv.exonerate(k)
        };
        Ok((!hf.is_empty() && try_u(self, &hf))
            || (!bad.is_empty() && try_u(self, &u_sets(&bad, cyc)))
            || (hf.is_empty() && s3.1.iter().any(|(_, ss)| try_u(self, ss))))
    }
}

pub(crate) fn verify_ct_candidates(
    env: &StripEnv<'_>,
    st: &mut StripBaseline,
    base: &DeclSet,
    init: &[DeclId],
    int: &mut Interner,
) -> Vec<DeclId> {
    let bc = env.check_hdr(base, None, int);
    let (be, ba, mut oec) = (bc.error_decls, bc.ambiguous_winner_impls, None);
    let sets = (to_set(init), HashSet::new(), HashSet::new());
    let mut sv = Solver((env, st, base), int, init.to_vec(), sets);
    while sv.2.len() > 1 && !matches!(sv.solve_round((&be, &ba), &mut oec), Ok(false)) {}
    let (ex, act) = (sv.3.2, sv.2);
    st.tracked_ambiguous_winners.extend(ex);
    act
}
