//! Maranget matrix exhaustiveness checking for statement-only `match`.

use std::collections::{HashMap, HashSet};

use mink_ast::{Ast, IdxRange, MatchArmId, PatternId};
use mink_diagnostics::{Diagnostic, DiagnosticBag};
use mink_span::{Interner, Span, Symbol};

use crate::{
    EnumDef, InterfaceImpl, NewtypeDef, ResolvedPattern, StructDef, TyId, TyKind, TypeArena,
};

const MAX_MATRIX_DEPTH: usize = 64;
const MAX_MATRIX_STEPS: usize = 100_000;
const MAX_UNINHABITED_DEPTH: usize = 256;
const MAX_UNINHABITED_STEPS: usize = 50_000;

#[derive(Debug, Clone)]
enum Pat {
    Wild,
    Bool(bool),
    /// Closed non-empty integer interval `[lo, hi]` in `i128` (`lo <= hi`).
    IntRange(i128, i128),
    Str(#[allow(dead_code)] Symbol),
    Variant {
        idx: u32,
        subs: Vec<Pat>,
    },
    /// Unified product for `Unit` (arity 0), `Tuple` (arity N), and `Struct` (arity N).
    Product(Vec<Pat>),
    Or(Vec<Pat>),
}

#[derive(Debug, Clone)]
enum Witness {
    Wild,
    Bool(bool),
    Variant {
        ty: TyId,
        idx: u32,
        fields: Vec<Witness>,
    },
    Product {
        ty: TyId,
        fields: Vec<Witness>,
    },
}

enum ColDomain {
    Error,
    Bool,
    Enum(Vec<Vec<TyId>>),
    Product(Vec<TyId>),
    Int { min: i128, max: i128 },
    Open,
}

struct ExhaustCtx<'a> {
    pattern_resolutions: &'a [Option<ResolvedPattern>],
    types: &'a mut TypeArena,
    structs: &'a [StructDef],
    enums: &'a [EnumDef],
    newtypes: &'a [NewtypeDef],
    impls: &'a [InterfaceImpl],
    interner: &'a Interner,
    uninhabited_cache: HashMap<TyId, bool>,
    uninhabited_steps: usize,
}

impl<'a> ExhaustCtx<'a> {
    fn classify_col(&mut self, ty: TyId) -> ColDomain {
        if ty == TyId::ERROR {
            return ColDomain::Error;
        }
        let eff_ty = if matches!(self.types.kind(ty), TyKind::Newtype(_, _)) {
            let (peeled, _ov) = self
                .types
                .peel_newtypes_checked(ty, self.newtypes, self.impls);
            if peeled == TyId::ERROR {
                return ColDomain::Error;
            }
            match self.types.kind(peeled) {
                TyKind::Bool | TyKind::Unit | TyKind::Tuple(_) | TyKind::Struct(_, _) => peeled,
                _ if self.types.int_bounds(peeled).is_some() => peeled,
                _ => return ColDomain::Open,
            }
        } else {
            ty
        };

        match self.types.kind(eff_ty).clone() {
            TyKind::Error => ColDomain::Error,
            TyKind::Bool => ColDomain::Bool,
            TyKind::Enum(_, _) => {
                let variants = self
                    .types
                    .variant_payloads_checked(eff_ty, self.enums, self.impls)
                    .map(|(v, _)| v)
                    .unwrap_or_default();
                ColDomain::Enum(variants)
            }
            TyKind::Option(inner) => ColDomain::Enum(vec![Vec::new(), vec![inner]]),
            TyKind::Result(ok, err) => ColDomain::Enum(vec![vec![ok], vec![err]]),
            TyKind::Unit => ColDomain::Product(Vec::new()),
            TyKind::Tuple(elems) => ColDomain::Product(elems),
            TyKind::Struct(_, _) => {
                let fields = self
                    .types
                    .struct_field_types_checked(eff_ty, self.structs, self.impls)
                    .map(|(f, _)| f)
                    .unwrap_or_default();
                ColDomain::Product(fields)
            }
            _ => {
                if let Some((min, max)) = self.types.int_bounds(eff_ty) {
                    ColDomain::Int { min, max }
                } else {
                    ColDomain::Open
                }
            }
        }
    }

    /// Returns `(is_uninhabited, hit_cycle_or_cap)`. Cycle-free, uncapped
    /// results are memoized globally in `uninhabited_cache`; within a single
    /// root query, nodes that conservatively return `(false, true)` are also
    /// memoized in `call_failed_depth` keyed by `(min_failed_depth, true_epoch)`
    /// so exponential re-traversal on cyclic/over-depth DAGs is eliminated
    /// without falsely poisoning shallower visits or post-proof cyclic diamonds.
    fn is_uninhabited(
        &mut self,
        ty: TyId,
        visiting: &mut HashSet<TyId>,
        call_failed_depth: &mut HashMap<TyId, (usize, usize)>,
        true_epoch: &mut usize,
        depth: usize,
    ) -> (bool, bool) {
        if let Some(&cached) = self.uninhabited_cache.get(&ty) {
            return (cached, false);
        }
        if call_failed_depth
            .get(&ty)
            .is_some_and(|&(min_d, ep)| ep == *true_epoch && depth >= min_d)
        {
            return (false, true);
        }
        if depth > MAX_UNINHABITED_DEPTH || self.uninhabited_steps == 0 || !visiting.insert(ty) {
            return (false, true);
        }
        self.uninhabited_steps -= 1;
        let entry_epoch = *true_epoch;

        let (result, hit_cycle) = match self.classify_col(ty) {
            ColDomain::Enum(variants) => {
                let mut any_cycle = false;
                let mut all_uninhabited = true;
                for ftys in &variants {
                    let mut var_uninhabited = false;
                    let mut var_cycle = false;
                    for &ft in ftys {
                        let (u, c) = self.is_uninhabited(
                            ft,
                            visiting,
                            call_failed_depth,
                            true_epoch,
                            depth + 1,
                        );
                        if u {
                            var_uninhabited = true;
                            var_cycle = c;
                            break;
                        }
                        var_cycle |= c;
                    }
                    if !var_uninhabited {
                        all_uninhabited = false;
                        if !var_cycle {
                            any_cycle = false;
                            break;
                        }
                        any_cycle = true;
                    } else {
                        any_cycle |= var_cycle;
                    }
                }
                (all_uninhabited, any_cycle)
            }
            ColDomain::Product(fields) => {
                let mut any_cycle = false;
                let mut any_uninhabited = false;
                for &ft in &fields {
                    let (u, c) =
                        self.is_uninhabited(ft, visiting, call_failed_depth, true_epoch, depth + 1);
                    if u {
                        any_uninhabited = true;
                        any_cycle = c;
                        break;
                    }
                    any_cycle |= c;
                }
                (any_uninhabited, any_cycle)
            }
            _ => (false, false),
        };

        visiting.remove(&ty);
        if !hit_cycle {
            self.uninhabited_cache.insert(ty, result);
            if result {
                *true_epoch += 1;
            }
        } else if !result && *true_epoch == entry_epoch {
            call_failed_depth
                .entry(ty)
                .and_modify(|entry| {
                    if entry.1 == entry_epoch {
                        entry.0 = entry.0.min(depth);
                    } else {
                        *entry = (depth, entry_epoch);
                    }
                })
                .or_insert((depth, entry_epoch));
        }
        (result, hit_cycle)
    }

    fn is_ty_uninhabited(&mut self, ty: TyId) -> bool {
        if let Some(&cached) = self.uninhabited_cache.get(&ty) {
            return cached;
        }
        let mut visiting = HashSet::new();
        let mut call_failed_depth = HashMap::new();
        let mut true_epoch = 0usize;
        let res = loop {
            visiting.clear();
            let prev_epoch = true_epoch;
            let (res, hit_cycle) = self.is_uninhabited(
                ty,
                &mut visiting,
                &mut call_failed_depth,
                &mut true_epoch,
                0,
            );
            if res || !hit_cycle || true_epoch == prev_epoch || self.uninhabited_steps == 0 {
                break res;
            }
        };
        // At depth == 0 with an empty initial `visiting` set and converged `true_epoch`,
        // the root result is context-independent (even if a cycle or cap was hit inside).
        self.uninhabited_cache.insert(ty, res);
        res
    }

    fn variant_is_inhabited(&mut self, field_tys: &[TyId]) -> bool {
        !field_tys.iter().any(|&ft| self.is_ty_uninhabited(ft))
    }

    fn lower_pat(&mut self, pat_id: PatternId, ty: TyId) -> Option<Pat> {
        let res = self.pattern_resolutions[pat_id.index()].as_ref()?.clone();
        match res {
            ResolvedPattern::Wildcard | ResolvedPattern::Binding(_) => Some(Pat::Wild),
            ResolvedPattern::BoolLit(b) => Some(Pat::Bool(b)),
            ResolvedPattern::IntLit(v) => Some(Pat::IntRange(v, v)),
            ResolvedPattern::StrLit(s) => Some(Pat::Str(s)),
            ResolvedPattern::Range { lo, hi, inclusive } => {
                let hi_incl = if inclusive { hi } else { hi - 1 };
                if lo > hi_incl {
                    None
                } else {
                    Some(Pat::IntRange(lo, hi_incl))
                }
            }
            ResolvedPattern::Variant {
                variant_idx,
                sub_patterns,
            } => {
                let vtys = match self.classify_col(ty) {
                    ColDomain::Enum(mut vs) if (variant_idx as usize) < vs.len() => {
                        vs.swap_remove(variant_idx as usize)
                    }
                    _ => Vec::new(),
                };
                let mut subs = vec![Pat::Wild; vtys.len()];
                for (i, &sub_id) in sub_patterns.iter().enumerate() {
                    if i < subs.len() {
                        subs[i] = self.lower_pat(sub_id, vtys[i])?;
                    }
                }
                Some(Pat::Variant {
                    idx: variant_idx,
                    subs,
                })
            }
            ResolvedPattern::Tuple(elems) => {
                let etys = match self.classify_col(ty) {
                    ColDomain::Product(es) => es,
                    _ => Vec::new(),
                };
                let mut subs = vec![Pat::Wild; etys.len()];
                for (i, &sub_id) in elems.iter().enumerate() {
                    if i < subs.len() {
                        subs[i] = self.lower_pat(sub_id, etys[i])?;
                    }
                }
                Some(Pat::Product(subs))
            }
            ResolvedPattern::Struct { fields, .. } => {
                let ftys = match self.classify_col(ty) {
                    ColDomain::Product(fs) => fs,
                    _ => Vec::new(),
                };
                let mut subs = vec![Pat::Wild; ftys.len()];
                for (fidx, sub_id) in fields {
                    let idx = fidx as usize;
                    if idx < subs.len() {
                        subs[idx] = self.lower_pat(sub_id, ftys[idx])?;
                    }
                }
                Some(Pat::Product(subs))
            }
            ResolvedPattern::Or { alts, .. } => {
                let mut lowered = Vec::with_capacity(alts.len());
                for alt in alts {
                    if let Some(p) = self.lower_pat(alt, ty) {
                        lowered.push(p);
                    }
                }
                match lowered.len() {
                    0 => None,
                    1 => lowered.into_iter().next(),
                    _ => Some(Pat::Or(lowered)),
                }
            }
        }
    }

    fn expand_col0(matrix: &[Vec<Pat>]) -> Vec<Vec<Pat>> {
        let mut out = Vec::with_capacity(matrix.len());
        for row in matrix {
            if let Some(first) = row.first() {
                Self::push_expanded_col0(first, &row[1..], &mut out);
            }
        }
        out
    }

    fn push_expanded_col0(head: &Pat, tail: &[Pat], out: &mut Vec<Vec<Pat>>) {
        match head {
            Pat::Or(alts) => {
                for alt in alts {
                    Self::push_expanded_col0(alt, tail, out);
                }
            }
            _ => {
                let mut row = Vec::with_capacity(1 + tail.len());
                row.push(head.clone());
                row.extend_from_slice(tail);
                out.push(row);
            }
        }
    }

    fn specialize_product(expanded: &[Vec<Pat>], arity: usize) -> Vec<Vec<Pat>> {
        let mut out = Vec::new();
        for row in expanded {
            match &row[0] {
                Pat::Wild => {
                    let mut r = Vec::with_capacity(arity + row.len() - 1);
                    r.extend(std::iter::repeat_n(Pat::Wild, arity));
                    r.extend_from_slice(&row[1..]);
                    out.push(r);
                }
                Pat::Product(subs) => {
                    let mut r = Vec::with_capacity(arity + row.len() - 1);
                    for i in 0..arity {
                        r.push(subs.get(i).cloned().unwrap_or(Pat::Wild));
                    }
                    r.extend_from_slice(&row[1..]);
                    out.push(r);
                }
                _ => {}
            }
        }
        out
    }

    fn specialize_bool(expanded: &[Vec<Pat>], val: bool) -> Vec<Vec<Pat>> {
        let mut out = Vec::new();
        for row in expanded {
            match &row[0] {
                Pat::Wild => out.push(row[1..].to_vec()),
                Pat::Bool(b) if *b == val => out.push(row[1..].to_vec()),
                _ => {}
            }
        }
        out
    }

    fn specialize_variant(expanded: &[Vec<Pat>], idx: u32, arity: usize) -> Vec<Vec<Pat>> {
        let mut out = Vec::new();
        for row in expanded {
            match &row[0] {
                Pat::Wild => {
                    let mut r = Vec::with_capacity(arity + row.len() - 1);
                    r.extend(std::iter::repeat_n(Pat::Wild, arity));
                    r.extend_from_slice(&row[1..]);
                    out.push(r);
                }
                Pat::Variant { idx: i, subs } if *i == idx => {
                    let mut r = Vec::with_capacity(arity + row.len() - 1);
                    for k in 0..arity {
                        r.push(subs.get(k).cloned().unwrap_or(Pat::Wild));
                    }
                    r.extend_from_slice(&row[1..]);
                    out.push(r);
                }
                _ => {}
            }
        }
        out
    }

    fn default_matrix(expanded: &[Vec<Pat>]) -> Vec<Vec<Pat>> {
        let mut out = Vec::new();
        for row in expanded {
            if matches!(row[0], Pat::Wild) {
                out.push(row[1..].to_vec());
            }
        }
        out
    }

    /// Returns `None` if `matrix` exhaustively covers `col_tys`, or `Some(witness)`
    /// containing an uncovered counterexample tuple of length `col_tys.len()`.
    fn find_witness(
        &mut self,
        matrix: &[Vec<Pat>],
        col_tys: &[TyId],
        depth: usize,
        budget: &mut usize,
    ) -> Option<Vec<Witness>> {
        if depth > MAX_MATRIX_DEPTH || *budget == 0 {
            // Sound conservative fallback: NEVER falsely report exhaustive.
            return Some(vec![Witness::Wild; col_tys.len()]);
        }
        *budget -= 1;

        if col_tys.is_empty() {
            return if matrix.is_empty() {
                Some(Vec::new())
            } else {
                None
            };
        }

        if matrix.is_empty() {
            if col_tys.iter().any(|&t| self.is_ty_uninhabited(t)) {
                return None;
            }
            return Some(vec![Witness::Wild; col_tys.len()]);
        }

        if matrix
            .iter()
            .any(|row| row.iter().all(|p| matches!(p, Pat::Wild)))
        {
            return None;
        }

        let expanded = Self::expand_col0(matrix);
        let first_ty = col_tys[0];
        let rest_tys = &col_tys[1..];

        match self.classify_col(first_ty) {
            ColDomain::Error => None,
            ColDomain::Product(field_tys) => {
                let arity = field_tys.len();
                let spec = Self::specialize_product(&expanded, arity);
                let mut next_cols = Vec::with_capacity(arity + rest_tys.len());
                next_cols.extend_from_slice(&field_tys);
                next_cols.extend_from_slice(rest_tys);
                if let Some(mut w) = self.find_witness(&spec, &next_cols, depth + 1, budget) {
                    let tail = w.split_off(arity);
                    let mut out = Vec::with_capacity(1 + tail.len());
                    out.push(Witness::Product {
                        ty: first_ty,
                        fields: w,
                    });
                    out.extend(tail);
                    Some(out)
                } else {
                    None
                }
            }
            ColDomain::Bool => {
                for b in [true, false] {
                    let spec = Self::specialize_bool(&expanded, b);
                    if let Some(tw) = self.find_witness(&spec, rest_tys, depth + 1, budget) {
                        let mut out = Vec::with_capacity(1 + tw.len());
                        out.push(Witness::Bool(b));
                        out.extend(tw);
                        return Some(out);
                    }
                }
                None
            }
            ColDomain::Enum(variants) => {
                if variants.is_empty() {
                    return None;
                }
                let mut present: HashSet<u32> = HashSet::new();
                for row in &expanded {
                    if let Pat::Variant { idx, .. } = row[0] {
                        present.insert(idx);
                    }
                }
                let missing_idx = (0..variants.len()).find(|&idx| {
                    !present.contains(&(idx as u32)) && self.variant_is_inhabited(&variants[idx])
                });
                if let Some(m) = missing_idx {
                    let def_mat = Self::default_matrix(&expanded);
                    if let Some(tw) = self.find_witness(&def_mat, rest_tys, depth + 1, budget) {
                        let mut out = Vec::with_capacity(1 + tw.len());
                        out.push(Witness::Variant {
                            ty: first_ty,
                            idx: m as u32,
                            fields: vec![Witness::Wild; variants[m].len()],
                        });
                        out.extend(tw);
                        Some(out)
                    } else {
                        None
                    }
                } else {
                    for (idx, vfields) in variants.iter().enumerate() {
                        if !self.variant_is_inhabited(vfields) {
                            continue;
                        }
                        let arity = vfields.len();
                        let spec = Self::specialize_variant(&expanded, idx as u32, arity);
                        let mut next_cols = Vec::with_capacity(arity + rest_tys.len());
                        next_cols.extend_from_slice(vfields);
                        next_cols.extend_from_slice(rest_tys);
                        if let Some(mut w) = self.find_witness(&spec, &next_cols, depth + 1, budget)
                        {
                            let tail = w.split_off(arity);
                            let mut out = Vec::with_capacity(1 + tail.len());
                            out.push(Witness::Variant {
                                ty: first_ty,
                                idx: idx as u32,
                                fields: w,
                            });
                            out.extend(tail);
                            return Some(out);
                        }
                    }
                    None
                }
            }
            ColDomain::Int { min, max } => {
                let mut pts = Vec::with_capacity(2 + expanded.len() * 2);
                pts.push(min);
                pts.push(max + 1);
                for row in &expanded {
                    if let Pat::IntRange(lo, hi) = row[0]
                        && lo <= max
                        && hi >= min
                    {
                        pts.push(lo.max(min));
                        pts.push(hi.min(max) + 1);
                    }
                }
                pts.sort_unstable();
                pts.dedup();

                let mut gap_checked = false;
                for win in pts.windows(2) {
                    let a = win[0];
                    let b = win[1] - 1;
                    let mut spec = Vec::new();
                    let mut any_range_matched = false;
                    for row in &expanded {
                        match row[0] {
                            Pat::Wild => spec.push(row[1..].to_vec()),
                            Pat::IntRange(lo, hi) if lo <= a && b <= hi => {
                                any_range_matched = true;
                                spec.push(row[1..].to_vec());
                            }
                            _ => {}
                        }
                    }
                    if !any_range_matched {
                        if gap_checked {
                            continue;
                        }
                        gap_checked = true;
                    }
                    if let Some(tw) = self.find_witness(&spec, rest_tys, depth + 1, budget) {
                        let mut out = Vec::with_capacity(1 + tw.len());
                        out.push(Witness::Wild);
                        out.extend(tw);
                        return Some(out);
                    }
                }
                None
            }
            ColDomain::Open => {
                let def_mat = Self::default_matrix(&expanded);
                if let Some(tw) = self.find_witness(&def_mat, rest_tys, depth + 1, budget) {
                    let mut out = Vec::with_capacity(1 + tw.len());
                    out.push(Witness::Wild);
                    out.extend(tw);
                    Some(out)
                } else {
                    None
                }
            }
        }
    }

    fn format_witness(&mut self, w: &Witness) -> String {
        match w {
            Witness::Wild => "_".to_owned(),
            Witness::Bool(b) => b.to_string(),
            Witness::Variant { ty, idx, fields } => match self.types.kind(*ty).clone() {
                TyKind::Option(_) => {
                    if *idx == 0 {
                        "None".to_owned()
                    } else {
                        let inner = fields
                            .first()
                            .map(|f| self.format_witness(f))
                            .unwrap_or_else(|| "_".to_owned());
                        format!("Some({inner})")
                    }
                }
                TyKind::Result(_, _) => {
                    let inner = fields
                        .first()
                        .map(|f| self.format_witness(f))
                        .unwrap_or_else(|| "_".to_owned());
                    if *idx == 0 {
                        format!("Ok({inner})")
                    } else {
                        format!("Err({inner})")
                    }
                }
                TyKind::Enum(eid, _) => {
                    let def = &self.enums[eid.index()];
                    let ename = self.interner.resolve(def.name);
                    let vname = self.interner.resolve(def.variants[*idx as usize].name);
                    if fields.is_empty() {
                        format!("{ename}.{vname}")
                    } else {
                        let parts: Vec<String> =
                            fields.iter().map(|f| self.format_witness(f)).collect();
                        format!("{ename}.{vname}({})", parts.join(", "))
                    }
                }
                _ => "_".to_owned(),
            },
            Witness::Product { ty, fields } => {
                let (eff_ty, outer_name) = match self.types.kind(*ty).clone() {
                    TyKind::Newtype(nid, _) => {
                        let nname = self
                            .interner
                            .resolve(self.newtypes[nid.index()].name)
                            .to_owned();
                        let (peeled, _) =
                            self.types
                                .peel_newtypes_checked(*ty, self.newtypes, self.impls);
                        (peeled, Some(nname))
                    }
                    _ => (*ty, None),
                };
                match self.types.kind(eff_ty).clone() {
                    TyKind::Unit => "()".to_owned(),
                    TyKind::Tuple(_) => match fields.len() {
                        0 => "()".to_owned(),
                        1 => format!("({},)", self.format_witness(&fields[0])),
                        _ => {
                            let parts: Vec<String> =
                                fields.iter().map(|f| self.format_witness(f)).collect();
                            format!("({})", parts.join(", "))
                        }
                    },
                    TyKind::Struct(sid, _) => {
                        let def = &self.structs[sid.index()];
                        let sname = outer_name
                            .unwrap_or_else(|| self.interner.resolve(def.name).to_owned());
                        if fields.is_empty() {
                            format!("{sname}{{}}")
                        } else if fields.iter().all(|f| matches!(f, Witness::Wild)) {
                            format!("{sname}{{..}}")
                        } else {
                            let parts: Vec<String> = def
                                .fields
                                .iter()
                                .enumerate()
                                .map(|(i, fdef)| {
                                    let fname = self.interner.resolve(fdef.name);
                                    let fw = fields
                                        .get(i)
                                        .map(|f| self.format_witness(f))
                                        .unwrap_or_else(|| "_".to_owned());
                                    format!("{fname}: {fw}")
                                })
                                .collect();
                            format!("{sname}{{{}}}", parts.join(", "))
                        }
                    }
                    _ => "_".to_owned(),
                }
            }
        }
    }
}

/// Verifies that `arms` cover every possible value of `scrutinee_ty`.
/// Returns `true` when the `match` is exhaustive (used by definite-return analysis).
#[allow(clippy::too_many_arguments)]
pub fn check_exhaustiveness(
    ast: &Ast,
    scrutinee_ty: TyId,
    match_span: Span,
    arms: IdxRange<MatchArmId>,
    pattern_resolutions: &[Option<ResolvedPattern>],
    types: &mut TypeArena,
    structs: &[StructDef],
    enums: &[EnumDef],
    newtypes: &[NewtypeDef],
    impls: &[InterfaceImpl],
    interner: &Interner,
    diagnostics: &mut DiagnosticBag,
) -> bool {
    if scrutinee_ty == TyId::ERROR {
        return true;
    }

    let mut ctx = ExhaustCtx {
        pattern_resolutions,
        types,
        structs,
        enums,
        newtypes,
        impls,
        interner,
        uninhabited_cache: HashMap::new(),
        uninhabited_steps: MAX_UNINHABITED_STEPS,
    };

    let mut matrix: Vec<Vec<Pat>> = Vec::new();
    for &aid in ast.match_arm_slice(arms) {
        // Guarded arms cannot guarantee coverage for exhaustiveness.
        if ast.match_arms.guard()[aid.index()].is_some() {
            continue;
        }
        let pat_id = ast.match_arms.pattern()[aid.index()];
        if let Some(pat) = ctx.lower_pat(pat_id, scrutinee_ty) {
            matrix.push(vec![pat]);
        }
    }

    let mut budget = MAX_MATRIX_STEPS;
    let Some(witness) = ctx.find_witness(&matrix, &[scrutinee_ty], 0, &mut budget) else {
        return true;
    };

    let expanded = ExhaustCtx::expand_col0(&matrix);
    let top_kind = ctx.types.kind(scrutinee_ty).clone();
    match top_kind {
        TyKind::Enum(eid, _) => {
            let variants = ctx
                .types
                .variant_payloads_checked(scrutinee_ty, ctx.enums, ctx.impls)
                .map(|(v, _)| v)
                .unwrap_or_default();
            let def = &ctx.enums[eid.index()];
            let enum_name = ctx.interner.resolve(def.name).to_owned();
            let mut missing = Vec::new();
            for (idx, vfields) in variants.iter().enumerate() {
                if !ctx.variant_is_inhabited(vfields) {
                    continue;
                }
                let spec = ExhaustCtx::specialize_variant(&expanded, idx as u32, vfields.len());
                let mut vbudget = MAX_MATRIX_STEPS;
                if let Some(ws) = ctx.find_witness(&spec, vfields, 1, &mut vbudget) {
                    let vname = ctx.interner.resolve(def.variants[idx].name);
                    if ws.is_empty() {
                        missing.push(format!("{enum_name}.{vname}"));
                    } else {
                        let parts: Vec<String> = ws.iter().map(|w| ctx.format_witness(w)).collect();
                        missing.push(format!("{enum_name}.{vname}({})", parts.join(", ")));
                    }
                }
            }
            if !missing.is_empty() {
                diagnostics.push(
                    Diagnostic::error(format!(
                        "non-exhaustive `match`: missing {}",
                        missing.join(", ")
                    ))
                    .with_code("E0248")
                    .with_label(match_span, format!("not covered: {}", missing.join(", ")))
                    .with_help(
                        "handle the missing variant(s) or add a wildcard arm `_ => { ... }`",
                    ),
                );
                return false;
            }
        }
        TyKind::Option(inner) => {
            let mut missing = Vec::new();
            let spec_none = ExhaustCtx::specialize_variant(&expanded, 0, 0);
            let mut b0 = MAX_MATRIX_STEPS;
            if ctx.find_witness(&spec_none, &[], 1, &mut b0).is_some() {
                missing.push("None".to_owned());
            }
            if !ctx.is_ty_uninhabited(inner) {
                let spec_some = ExhaustCtx::specialize_variant(&expanded, 1, 1);
                let mut b1 = MAX_MATRIX_STEPS;
                if let Some(ws) = ctx.find_witness(&spec_some, &[inner], 1, &mut b1) {
                    let inner_s = ws
                        .first()
                        .map(|w| ctx.format_witness(w))
                        .unwrap_or_else(|| "_".to_owned());
                    missing.push(format!("Some({inner_s})"));
                }
            }
            if !missing.is_empty() {
                diagnostics.push(
                    Diagnostic::error(format!(
                        "non-exhaustive `match` on `Option`: missing {}",
                        missing.join(", ")
                    ))
                    .with_code("E0248")
                    .with_label(match_span, format!("not covered: {}", missing.join(", "))),
                );
                return false;
            }
        }
        TyKind::Result(ok, err) => {
            let mut missing = Vec::new();
            if !ctx.is_ty_uninhabited(ok) {
                let spec_ok = ExhaustCtx::specialize_variant(&expanded, 0, 1);
                let mut b0 = MAX_MATRIX_STEPS;
                if let Some(ws) = ctx.find_witness(&spec_ok, &[ok], 1, &mut b0) {
                    let s = ws
                        .first()
                        .map(|w| ctx.format_witness(w))
                        .unwrap_or_else(|| "_".to_owned());
                    missing.push(format!("Ok({s})"));
                }
            }
            if !ctx.is_ty_uninhabited(err) {
                let spec_err = ExhaustCtx::specialize_variant(&expanded, 1, 1);
                let mut b1 = MAX_MATRIX_STEPS;
                if let Some(ws) = ctx.find_witness(&spec_err, &[err], 1, &mut b1) {
                    let s = ws
                        .first()
                        .map(|w| ctx.format_witness(w))
                        .unwrap_or_else(|| "_".to_owned());
                    missing.push(format!("Err({s})"));
                }
            }
            if !missing.is_empty() {
                diagnostics.push(
                    Diagnostic::error(format!(
                        "non-exhaustive `match` on `Result`: missing {}",
                        missing.join(", ")
                    ))
                    .with_code("E0248")
                    .with_label(match_span, format!("not covered: {}", missing.join(", "))),
                );
                return false;
            }
        }
        _ => match ctx.classify_col(scrutinee_ty) {
            ColDomain::Bool => {
                let mut missing = Vec::new();
                for (val, label) in [(true, "true"), (false, "false")] {
                    let spec = ExhaustCtx::specialize_bool(&expanded, val);
                    let mut b = MAX_MATRIX_STEPS;
                    if ctx.find_witness(&spec, &[], 1, &mut b).is_some() {
                        missing.push(label);
                    }
                }
                if !missing.is_empty() {
                    diagnostics.push(
                        Diagnostic::error(format!(
                            "non-exhaustive `match` on `bool`: missing {}",
                            missing.join(", ")
                        ))
                        .with_code("E0248")
                        .with_label(match_span, format!("not covered: {}", missing.join(", "))),
                    );
                    return false;
                }
            }
            ColDomain::Product(_) => {
                if let Some(w) = witness.first() {
                    let w_str = ctx.format_witness(w);
                    diagnostics.push(
                        Diagnostic::error(format!("non-exhaustive `match`: missing {w_str}"))
                            .with_code("E0248")
                            .with_label(match_span, format!("not covered: {w_str}"))
                            .with_help(
                                "handle the missing pattern(s) or add a wildcard arm `_ => { ... }`",
                            ),
                    );
                    return false;
                }
            }
            _ => {}
        },
    }

    diagnostics.push(
        Diagnostic::error("non-exhaustive `match`: wildcard arm `_ => { ... }` required")
            .with_code("E0248")
            .with_label(match_span, "missing catch-all arm"),
    );
    false
}
