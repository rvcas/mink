//! Pattern type checking, struct/tuple destructuring, OR-pattern binding unification,
//! duplicate-binding checks, and range-pattern bounds validation.

use std::collections::{HashMap, HashSet};

use mink_ast::{IdxRange, PatternId, PatternKind, TypeId};
use mink_diagnostics::Diagnostic;
use mink_span::{Span, Symbol, SyntaxContext};
use mink_types::{LocalId, OwnerType, TyId, TyKind};

use crate::body::{DeferredMatchArm, EarlyCheckedArm, FnChecker, PendingBoundCheck};
use crate::{FuncId, MacroItemKey, ResolvedPattern, check_rune_fits_ty};

/// Maximum number of overlapping OR-pattern backtracking splits allowed in a
/// single guarded `match` arm. Shared verbatim between `mink-sema` (which
/// rejects arms exceeding this cap with `E0413`) and `mink-mir` (which lowers
/// guard backtracking).
pub const MAX_GUARD_OR_BACKTRACK_BUDGET: usize = 64;

/// Returns `true` if two resolved patterns cannot both match the same runtime
/// value (conservatively returning `false` when uncertain or depth > 64).
pub fn patterns_disjoint(
    pattern_resolutions: &[Option<ResolvedPattern>],
    p1: PatternId,
    p2: PatternId,
    depth: usize,
) -> bool {
    if depth > 64 {
        return false;
    }
    let (Some(r1), Some(r2)) = (
        pattern_resolutions[p1.index()].as_ref(),
        pattern_resolutions[p2.index()].as_ref(),
    ) else {
        return false;
    };

    let as_interval = |r: &ResolvedPattern| -> Option<(i128, i128)> {
        match *r {
            ResolvedPattern::IntLit(v) => Some((v, v)),
            ResolvedPattern::Range { lo, hi, inclusive } => {
                Some((lo, if inclusive { hi } else { hi - 1 }))
            }
            _ => None,
        }
    };

    if let (Some((l1, h1)), Some((l2, h2))) = (as_interval(r1), as_interval(r2)) {
        return l1 > h1 || l2 > h2 || h1 < l2 || h2 < l1;
    }

    match (r1, r2) {
        (ResolvedPattern::Or { alts, .. }, _) => alts
            .iter()
            .all(|&a| patterns_disjoint(pattern_resolutions, a, p2, depth + 1)),
        (_, ResolvedPattern::Or { alts, .. }) => alts
            .iter()
            .all(|&b| patterns_disjoint(pattern_resolutions, p1, b, depth + 1)),
        (ResolvedPattern::BoolLit(a), ResolvedPattern::BoolLit(b)) => a != b,
        (ResolvedPattern::StrLit(a), ResolvedPattern::StrLit(b)) => a != b,
        (
            ResolvedPattern::Variant {
                variant_idx: v1,
                sub_patterns: s1,
            },
            ResolvedPattern::Variant {
                variant_idx: v2,
                sub_patterns: s2,
            },
        ) => {
            v1 != v2
                || s1
                    .iter()
                    .zip(s2)
                    .any(|(&a, &b)| patterns_disjoint(pattern_resolutions, a, b, depth + 1))
        }
        (ResolvedPattern::Tuple(s1), ResolvedPattern::Tuple(s2)) => s1
            .iter()
            .zip(s2)
            .any(|(&a, &b)| patterns_disjoint(pattern_resolutions, a, b, depth + 1)),
        (
            ResolvedPattern::Struct { fields: f1, .. },
            ResolvedPattern::Struct { fields: f2, .. },
        ) => f1.iter().any(|&(idx1, sub1)| {
            f2.iter().any(|&(idx2, sub2)| {
                idx1 == idx2 && patterns_disjoint(pattern_resolutions, sub1, sub2, depth + 1)
            })
        }),
        _ => false,
    }
}

/// Returns `true` if every pair of alternatives in `alts` is provably disjoint.
pub fn alts_are_pairwise_disjoint(
    pattern_resolutions: &[Option<ResolvedPattern>],
    alts: &[PatternId],
) -> bool {
    for i in 0..alts.len() {
        for j in (i + 1)..alts.len() {
            if !patterns_disjoint(pattern_resolutions, alts[i], alts[j], 0) {
                return false;
            }
        }
    }
    true
}

/// Returns `true` if `pat_id` or any nested sub-pattern contains an OR-pattern
/// whose alternatives are not pairwise disjoint.
pub fn pattern_has_overlapping_or(
    pattern_resolutions: &[Option<ResolvedPattern>],
    pat_id: PatternId,
) -> bool {
    let Some(res) = pattern_resolutions[pat_id.index()].as_ref() else {
        return false;
    };
    match res {
        ResolvedPattern::Or { alts, .. } => {
            !alts_are_pairwise_disjoint(pattern_resolutions, alts)
                || alts
                    .iter()
                    .any(|&a| pattern_has_overlapping_or(pattern_resolutions, a))
        }
        ResolvedPattern::Variant { sub_patterns, .. } | ResolvedPattern::Tuple(sub_patterns) => {
            sub_patterns
                .iter()
                .any(|&sub| pattern_has_overlapping_or(pattern_resolutions, sub))
        }
        ResolvedPattern::Struct { fields, .. } => fields
            .iter()
            .any(|&(_, sub)| pattern_has_overlapping_or(pattern_resolutions, sub)),
        ResolvedPattern::Wildcard
        | ResolvedPattern::Binding(_)
        | ResolvedPattern::IntLit(_)
        | ResolvedPattern::BoolLit(_)
        | ResolvedPattern::StrLit(_)
        | ResolvedPattern::Range { .. } => false,
    }
}

/// Simulates MIR guarded-arm backtracking obligation splitting and returns
/// `true` iff `pat_id` fits within [`MAX_GUARD_OR_BACKTRACK_BUDGET`].
/// Purely disjoint ORs without nested overlap do not split (0 cost); every
/// split that duplicates continuations charges `alts.len() - 1`.
pub fn check_guard_or_backtrack_budget(
    pattern_resolutions: &[Option<ResolvedPattern>],
    pat_id: PatternId,
) -> bool {
    if !pattern_has_overlapping_or(pattern_resolutions, pat_id) {
        return true;
    }
    let mut budget = MAX_GUARD_OR_BACKTRACK_BUDGET;
    simulate_guard_obligations_budget(pattern_resolutions, &[pat_id], &mut budget)
}

fn simulate_guard_obligations_budget(
    pattern_resolutions: &[Option<ResolvedPattern>],
    obligations: &[PatternId],
    budget: &mut usize,
) -> bool {
    let Some((&head, rest)) = obligations.split_first() else {
        return true;
    };
    let Some(res) = pattern_resolutions[head.index()].as_ref() else {
        return simulate_guard_obligations_budget(pattern_resolutions, rest, budget);
    };
    match res {
        ResolvedPattern::Or { alts, .. } => {
            if alts.is_empty() {
                return simulate_guard_obligations_budget(pattern_resolutions, rest, budget);
            }
            let disjoint = alts_are_pairwise_disjoint(pattern_resolutions, alts);
            let has_nested_overlap = alts
                .iter()
                .any(|&a| pattern_has_overlapping_or(pattern_resolutions, a));
            if disjoint && !has_nested_overlap {
                return simulate_guard_obligations_budget(pattern_resolutions, rest, budget);
            }
            let cost = alts.len().saturating_sub(1);
            if cost > *budget {
                return false;
            }
            *budget -= cost;
            for &alt in alts {
                let mut sub_obls = Vec::with_capacity(1 + rest.len());
                sub_obls.push(alt);
                sub_obls.extend_from_slice(rest);
                if !simulate_guard_obligations_budget(pattern_resolutions, &sub_obls, budget) {
                    return false;
                }
            }
            true
        }
        ResolvedPattern::Tuple(sub_patterns) | ResolvedPattern::Variant { sub_patterns, .. } => {
            if sub_patterns.is_empty() {
                return simulate_guard_obligations_budget(pattern_resolutions, rest, budget);
            }
            let mut sub_obls = Vec::with_capacity(sub_patterns.len() + rest.len());
            sub_obls.extend_from_slice(sub_patterns);
            sub_obls.extend_from_slice(rest);
            simulate_guard_obligations_budget(pattern_resolutions, &sub_obls, budget)
        }
        ResolvedPattern::Struct { fields, .. } => {
            if fields.is_empty() {
                return simulate_guard_obligations_budget(pattern_resolutions, rest, budget);
            }
            let mut sub_obls = Vec::with_capacity(fields.len() + rest.len());
            for &(_, sub_pat) in fields {
                sub_obls.push(sub_pat);
            }
            sub_obls.extend_from_slice(rest);
            simulate_guard_obligations_budget(pattern_resolutions, &sub_obls, budget)
        }
        ResolvedPattern::Wildcard
        | ResolvedPattern::Binding(_)
        | ResolvedPattern::BoolLit(_)
        | ResolvedPattern::IntLit(_)
        | ResolvedPattern::StrLit(_)
        | ResolvedPattern::Range { .. } => {
            simulate_guard_obligations_budget(pattern_resolutions, rest, budget)
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct DeferredIntLitPat {
    pub pat_id: PatternId,
    pub value: i128,
    pub raw_ty: TyId,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct DeferredRangePat {
    pub pat_id: PatternId,
    pub lo: i128,
    pub hi: i128,
    pub lo_is_rune: bool,
    pub hi_is_rune: bool,
    pub lo_span: Span,
    pub hi_span: Span,
    pub raw_ty: TyId,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct DeferredIdentPat {
    pub pat_id: PatternId,
    pub sym: Symbol,
    pub span: Span,
    pub raw_ty: TyId,
    pub func_id: FuncId,
    pub local: LocalId,
    pub diag_pos: usize,
    pub seq: usize,
}

pub(crate) struct DeferredPatCheck {
    pub pat_id: PatternId,
    pub deferred_idents: HashSet<PatternId>,
    pub deferred_ors: HashSet<PatternId>,
    pub pat_tys: HashMap<PatternId, TyId>,
}

struct ArmPatState {
    deferred_idents: HashSet<PatternId>,
    deferred_ors: HashSet<PatternId>,
    pat_tys: HashMap<PatternId, TyId>,
}

#[derive(Debug, Clone, Copy)]
struct PatBindInfo {
    local: LocalId,
    ty: TyId,
    span: Span,
    deferred: bool,
    multi_deferred: bool,
}

/// Keyed by `(Symbol, SyntaxContext)` for full macro hygiene (matching `FnChecker.scopes`).
type BindMap = HashMap<(Symbol, SyntaxContext), PatBindInfo>;

fn sorted_bindings(map: &BindMap) -> Vec<((Symbol, SyntaxContext), PatBindInfo)> {
    let mut items: Vec<_> = map.iter().map(|(&k, &v)| (k, v)).collect();
    items.sort_by_key(|(_, info)| (info.span.start, info.local));
    items
}

fn format_range_bound(val: i128, is_rune: bool) -> String {
    if is_rune {
        if let Some(ch) = u32::try_from(val).ok().and_then(char::from_u32) {
            return format!("{ch:?}");
        }
        return format!("U+{val:04X}");
    }
    val.to_string()
}

pub(crate) enum AliasPatternCheck {
    Matched,
    NotAnAlias,
    Mismatch { found_desc: String },
    UnknownPkg,
}

impl<'a, 'b> FnChecker<'a, 'b> {
    #[inline(never)]
    fn emit_dup_binding_error(&mut self, sym: Symbol, span: Span, prev_span: Span) {
        let name = self.pkg.interner.resolve(sym);
        self.pkg.diagnostics.push(
            Diagnostic::error(format!(
                "identifier `{name}` is bound more than once in the same pattern"
            ))
            .with_code("E0408")
            .with_label(span, "bound more than once in this pattern")
            .with_secondary_label(prev_span, "first binding here"),
        );
    }

    #[inline(never)]
    fn emit_or_type_mismatch_error(
        &mut self,
        sym: Symbol,
        exp: TyId,
        got: TyId,
        alt_span: Span,
        first_span: Span,
    ) {
        let name = self.pkg.interner.resolve(sym);
        let exp_s = self.pkg.ty_name(exp);
        let got_s = self.pkg.ty_name(got);
        self.pkg.diagnostics.push(
            Diagnostic::error(format!(
                "variable `{name}` has type `{exp_s}` in one alternative, but `{got_s}` in another"
            ))
            .with_code("E0410")
            .with_label(alt_span, format!("expected `{exp_s}`, found `{got_s}`"))
            .with_secondary_label(first_span, format!("first bound with type `{exp_s}` here")),
        );
    }

    #[inline(never)]
    fn emit_or_missing_in_alt_error(&mut self, sym: Symbol, alt_span: Span, first_span: Span) {
        let name = self.pkg.interner.resolve(sym);
        self.pkg.diagnostics.push(
            Diagnostic::error(format!(
                "variable `{name}` is not bound in all OR-pattern alternatives"
            ))
            .with_code("E0409")
            .with_label(alt_span, format!("pattern does not bind `{name}`"))
            .with_secondary_label(first_span, format!("`{name}` is bound here")),
        );
    }

    #[inline(never)]
    fn emit_or_missing_in_first_error(&mut self, sym: Symbol, alt_span: Span, first_span: Span) {
        let name = self.pkg.interner.resolve(sym);
        self.pkg.diagnostics.push(
            Diagnostic::error(format!(
                "variable `{name}` is not bound in all OR-pattern alternatives"
            ))
            .with_code("E0409")
            .with_label(
                alt_span,
                format!("`{name}` is not bound in all alternatives"),
            )
            .with_secondary_label(first_span, format!("missing `{name}` in this alternative")),
        );
    }

    fn is_unresolved_ident_pat_ty(&mut self, ty: TyId) -> bool {
        let ty = self.resolve_ty(ty);
        match self.pkg.types.kind(ty) {
            TyKind::TypeVar(_) => true,
            TyKind::Assoc { .. } => self.ty_contains_infer_var(ty, true),
            _ => false,
        }
    }

    fn is_blocked_only_on_num_var_assoc(&mut self, ty: TyId) -> bool {
        let ty = self.resolve_ty(ty);
        matches!(self.pkg.types.kind(ty), TyKind::Assoc { .. })
            && self.ty_contains_infer_var(ty, true)
            && !self.ty_contains_infer_var(ty, false)
    }

    fn ident_matches_variant(&mut self, sym: Symbol, ty: TyId) -> bool {
        let ty = self.resolve_ty(ty);
        if self.pkg.interner.resolve(sym) == "None"
            && matches!(self.pkg.types.kind(ty), TyKind::Option(_))
        {
            return true;
        }
        if let TyKind::Enum(eid, _) = *self.pkg.types.kind(ty) {
            self.pkg.demand_item(MacroItemKey::Enum(eid));
            return self.pkg.enums[eid.index()]
                .variants
                .iter()
                .any(|v| v.name == sym);
        }
        false
    }

    /// Checks `pat_id` against `expected_ty`.
    ///
    /// Returns `None` when all pattern identifiers are already resolved (fast path
    /// or resolved eagerly via OR-pattern unification) and inserts all bindings into
    /// `self.scopes.last_mut()`. Returns `Some(DeferredPatCheck)` when one or more
    /// `PatternKind::Ident` subpatterns still have an unresolved `TypeVar`/`Assoc`
    /// type, leaving `self.scopes` untouched so the caller defers checking the arm's
    /// guard and body until pattern types settle.
    pub(crate) fn check_pattern(
        &mut self,
        pat_id: PatternId,
        expected_ty: TyId,
    ) -> Option<DeferredPatCheck> {
        let ident_start = self.deferred_ident_pats.len();
        let mut arm_bound = BindMap::new();
        let empty_reuse = BindMap::new();
        let mut state = ArmPatState {
            deferred_idents: HashSet::new(),
            deferred_ors: HashSet::new(),
            pat_tys: HashMap::new(),
        };
        let has_deferred = self.check_pattern_inner(
            pat_id,
            expected_ty,
            &mut arm_bound,
            &empty_reuse,
            &mut state,
        );
        if !has_deferred {
            if let Some(scope) = self.scopes.last_mut() {
                for (key, info) in arm_bound {
                    scope.insert(key, info.local);
                }
            }
            return None;
        }

        // Check whether eager OR-pattern unification (or later tuple/variant elements)
        // already resolved every deferred ident in this arm to a concrete type.
        let all_resolved = (ident_start..self.deferred_ident_pats.len()).all(|idx| {
            let raw_ty = self.deferred_ident_pats[idx].raw_ty;
            !self.is_unresolved_ident_pat_ty(raw_ty)
        });
        let pat_check = DeferredPatCheck {
            pat_id,
            deferred_idents: state.deferred_idents,
            deferred_ors: state.deferred_ors,
            pat_tys: state.pat_tys,
        };
        if all_resolved {
            let items: Vec<_> = self.deferred_ident_pats.drain(ident_start..).collect();
            for item in items {
                let final_ty = self.resolve_ty(item.raw_ty);
                self.resolve_concrete_deferred_ident(item, final_ty, false);
            }
            let mut final_bound = BindMap::new();
            self.revalidate_deferred_pattern(pat_id, &pat_check, &mut final_bound);
            if let Some(scope) = self.scopes.last_mut() {
                for (key, info) in final_bound {
                    scope.insert(key, info.local);
                }
            }
            return None;
        }

        Some(pat_check)
    }

    #[allow(clippy::too_many_arguments)]
    fn bind_pattern_var(
        &mut self,
        pat_id: PatternId,
        sym: Symbol,
        ctx: SyntaxContext,
        ty: TyId,
        span: Span,
        is_deferred: bool,
        bound: &mut BindMap,
        reuse: &BindMap,
        state: &mut ArmPatState,
    ) -> LocalId {
        state.pat_tys.insert(pat_id, ty);
        if let Some(&prev) = bound.get(&(sym, ctx)) {
            if !prev.deferred && !is_deferred {
                self.emit_dup_binding_error(sym, span, prev.span);
                return prev.local;
            }
            let lid = if !is_deferred
                && let Some(&canon) = reuse.get(&(sym, ctx))
                && !canon.deferred
            {
                canon.local
            } else {
                self.define_local(sym, ty, span)
            };
            if prev.deferred && !is_deferred {
                bound.insert(
                    (sym, ctx),
                    PatBindInfo {
                        local: lid,
                        ty,
                        span,
                        deferred: false,
                        multi_deferred: false,
                    },
                );
            } else if prev.deferred
                && is_deferred
                && let Some(entry) = bound.get_mut(&(sym, ctx))
            {
                entry.multi_deferred = true;
            }
            return lid;
        }
        let lid = if !is_deferred
            && let Some(&canon) = reuse.get(&(sym, ctx))
            && !canon.deferred
        {
            canon.local
        } else {
            self.define_local(sym, ty, span)
        };
        bound.insert(
            (sym, ctx),
            PatBindInfo {
                local: lid,
                ty,
                span,
                deferred: is_deferred,
                multi_deferred: false,
            },
        );
        lid
    }

    fn check_pattern_inner(
        &mut self,
        pat_id: PatternId,
        expected_ty: TyId,
        bound: &mut BindMap,
        reuse: &BindMap,
        state: &mut ArmPatState,
    ) -> bool {
        let expected_ty = self.resolve_ty(expected_ty);
        let span = self.pkg.ast.pattern_span(pat_id);
        match self.pkg.ast.pattern_kind(pat_id) {
            PatternKind::Wildcard => {
                self.pkg.pattern_resolutions[pat_id.index()] = Some(ResolvedPattern::Wildcard);
                false
            }
            PatternKind::BoolLit(v) => {
                self.check_bool_lit_pattern(pat_id, v, expected_ty, span);
                false
            }
            PatternKind::StrLit(sym) => {
                self.check_str_lit_pattern(pat_id, sym, expected_ty, span);
                false
            }
            PatternKind::IntLit { value, neg } => {
                self.check_int_lit_pattern(pat_id, value, neg, expected_ty, span);
                false
            }
            PatternKind::RuneLit(cp) => {
                self.check_rune_lit_pattern(pat_id, cp, expected_ty, span);
                false
            }
            PatternKind::Ident(sym) => {
                self.check_ident_pattern(pat_id, sym, expected_ty, span, bound, reuse, state)
            }
            PatternKind::Tuple(elems) => {
                self.check_tuple_pattern(pat_id, elems, expected_ty, span, bound, reuse, state)
            }
            PatternKind::Struct {
                pkg,
                name,
                name_span,
                type_args,
                fields,
                has_rest,
            } => self.check_struct_pattern(
                pat_id,
                pkg,
                name,
                name_span,
                type_args,
                fields,
                has_rest,
                expected_ty,
                span,
                bound,
                reuse,
                state,
            ),
            PatternKind::Variant {
                pkg_name,
                enum_name,
                variant_name,
                variant_span,
                args,
            } => self.check_variant_pattern(
                pat_id,
                pkg_name,
                enum_name,
                variant_name,
                variant_span,
                args,
                expected_ty,
                span,
                bound,
                reuse,
                state,
            ),
            PatternKind::Or(alt_range) => {
                self.check_or_pattern(pat_id, alt_range, expected_ty, bound, reuse, state)
            }
            PatternKind::Range { lo, hi, inclusive } => {
                self.check_range_pattern(pat_id, lo, hi, inclusive, expected_ty, span);
                false
            }
            PatternKind::Error => false,
        }
    }

    #[inline(never)]
    fn check_bool_lit_pattern(
        &mut self,
        pat_id: PatternId,
        v: bool,
        expected_ty: TyId,
        span: Span,
    ) {
        if matches!(self.pkg.types.kind(expected_ty), TyKind::TypeVar(_)) {
            let _ = self.unify(expected_ty, TyId::BOOL);
        } else {
            let exp_p = self.peel_ty(expected_ty);
            if exp_p != TyId::BOOL && exp_p != TyId::ERROR {
                let exp_s = self.pkg.ty_name(expected_ty);
                self.pkg.diagnostics.push(
                    Diagnostic::error(format!(
                        "mismatched pattern type: expected `{exp_s}`, found `bool`"
                    ))
                    .with_code("E0206")
                    .with_label(span, format!("expected `{exp_s}`")),
                );
            }
        }
        self.pkg.pattern_resolutions[pat_id.index()] = Some(ResolvedPattern::BoolLit(v));
    }

    #[inline(never)]
    fn check_str_lit_pattern(
        &mut self,
        pat_id: PatternId,
        sym: Symbol,
        expected_ty: TyId,
        span: Span,
    ) {
        if matches!(self.pkg.types.kind(expected_ty), TyKind::TypeVar(_)) {
            let _ = self.unify(expected_ty, TyId::STRING);
        } else {
            let exp_p = self.peel_ty(expected_ty);
            if exp_p != TyId::STRING && exp_p != TyId::ERROR {
                let exp_s = self.pkg.ty_name(expected_ty);
                self.pkg.diagnostics.push(
                    Diagnostic::error(format!(
                        "mismatched pattern type: expected `{exp_s}`, found `string`"
                    ))
                    .with_code("E0206")
                    .with_label(span, format!("expected `{exp_s}`")),
                );
            }
        }
        self.pkg.pattern_resolutions[pat_id.index()] = Some(ResolvedPattern::StrLit(sym));
    }

    #[inline(never)]
    fn check_int_lit_pattern(
        &mut self,
        pat_id: PatternId,
        value: u64,
        neg: bool,
        expected_ty: TyId,
        span: Span,
    ) {
        let val = PatternKind::int_value(value, neg);
        let lit_ty = self.fresh_int_var();
        if let Err((exp, got)) = self.unify(expected_ty, lit_ty) {
            let exp_s = self.pkg.ty_name(exp);
            let got_s = self.pkg.ty_name(got);
            self.pkg.diagnostics.push(
                Diagnostic::error(format!(
                    "mismatched pattern type: expected `{exp_s}`, found `{got_s}`"
                ))
                .with_code("E0206")
                .with_label(span, format!("expected `{exp_s}`")),
            );
            return;
        }
        let resolved = self.resolve_ty(expected_ty);
        let peeled = self.peel_ty(resolved);
        if self.pkg.types.int_bounds(peeled).is_some() {
            if self.validate_int_lit_bound(val, resolved, peeled, span) {
                self.pkg.pattern_resolutions[pat_id.index()] = Some(ResolvedPattern::IntLit(val));
            }
        } else if matches!(
            self.pkg.types.kind(peeled),
            TyKind::IntVar(_) | TyKind::TypeVar(_)
        ) {
            self.int_lit_pats.push(DeferredIntLitPat {
                pat_id,
                value: val,
                raw_ty: expected_ty,
            });
            self.pkg.pattern_resolutions[pat_id.index()] = Some(ResolvedPattern::IntLit(val));
        } else {
            self.pkg.pattern_resolutions[pat_id.index()] = Some(ResolvedPattern::IntLit(val));
        }
    }

    #[inline(never)]
    fn check_rune_lit_pattern(
        &mut self,
        pat_id: PatternId,
        cp: u32,
        expected_ty: TyId,
        span: Span,
    ) {
        let lit_ty = self.fresh_rune_var();
        if let Err((exp, got)) = self.unify(expected_ty, lit_ty) {
            let exp_s = self.pkg.ty_name(exp);
            let got_s = self.pkg.ty_name(got);
            self.pkg.diagnostics.push(
                Diagnostic::error(format!(
                    "mismatched pattern type: expected `{exp_s}`, found `{got_s}`"
                ))
                .with_code("E0206")
                .with_label(span, format!("expected `{exp_s}`")),
            );
        } else {
            self.rune_lit_pats.push((pat_id, cp, expected_ty));
        }
        self.pkg.pattern_resolutions[pat_id.index()] =
            Some(ResolvedPattern::IntLit(i128::from(cp)));
    }

    #[allow(clippy::too_many_arguments)]
    #[inline(never)]
    fn check_ident_pattern(
        &mut self,
        pat_id: PatternId,
        sym: Symbol,
        expected_ty: TyId,
        span: Span,
        bound: &mut BindMap,
        reuse: &BindMap,
        state: &mut ArmPatState,
    ) -> bool {
        let name = self.pkg.interner.resolve(sym);
        if name == "None" && matches!(self.pkg.types.kind(expected_ty), TyKind::Option(_)) {
            self.pkg.pattern_resolutions[pat_id.index()] = Some(ResolvedPattern::Variant {
                variant_idx: 0,
                sub_patterns: Vec::new(),
            });
            return false;
        }
        if let TyKind::Enum(eid, _) = *self.pkg.types.kind(expected_ty) {
            self.pkg.demand_item(MacroItemKey::Enum(eid));
            if let Some((vidx, vdef)) = self.pkg.enums[eid.index()]
                .variants
                .iter()
                .enumerate()
                .find(|(_, v)| v.name == sym)
            {
                let epkg = self.pkg.enums[eid.index()].pkg;
                let vfields = vdef.fields.len();
                self.pkg
                    .check_exported(self.cur_pkg(), epkg, sym, span, "enum variant");
                if vfields > 0 {
                    self.pkg.diagnostics.push(
                        Diagnostic::error(format!(
                            "variant `{name}` expects {vfields} payload binding(s)"
                        ))
                        .with_code("E0243")
                        .with_label(span, format!("expected `{name}(...)`")),
                    );
                }
                self.pkg.pattern_resolutions[pat_id.index()] = Some(ResolvedPattern::Variant {
                    variant_idx: vidx as u32,
                    sub_patterns: Vec::new(),
                });
                return false;
            }
        }

        let is_deferred = self.is_unresolved_ident_pat_ty(expected_ty);
        let pat_ctx = self.pkg.ast.pattern_context(pat_id);
        let lid = self.bind_pattern_var(
            pat_id,
            sym,
            pat_ctx,
            expected_ty,
            span,
            is_deferred,
            bound,
            reuse,
            state,
        );
        self.pkg.pattern_resolutions[pat_id.index()] = Some(ResolvedPattern::Binding(lid));
        if is_deferred {
            let seq = self.alloc_deferred_seq();
            let diag_pos = self.current_deferred_diag_pos();
            let func_id = self.cur_func_id;
            self.deferred_ident_pats.push(DeferredIdentPat {
                pat_id,
                sym,
                span,
                raw_ty: expected_ty,
                func_id,
                local: lid,
                diag_pos,
                seq,
            });
            state.deferred_idents.insert(pat_id);
        }
        is_deferred
    }

    #[allow(clippy::too_many_arguments)]
    #[inline(never)]
    fn check_tuple_pattern(
        &mut self,
        pat_id: PatternId,
        elems: IdxRange<PatternId>,
        expected_ty: TyId,
        span: Span,
        bound: &mut BindMap,
        reuse: &BindMap,
        state: &mut ArmPatState,
    ) -> bool {
        let sub_ids: Vec<PatternId> = self.pkg.ast.pattern_slice(elems).to_vec();
        if matches!(self.pkg.types.kind(expected_ty), TyKind::TypeVar(_)) {
            let fresh_elems: Vec<TyId> = sub_ids
                .iter()
                .map(|&sub| self.fresh_type_var(self.pkg.ast.pattern_span(sub)))
                .collect();
            let tuple_ty = self.pkg.types.tuple(fresh_elems);
            let _ = self.unify(expected_ty, tuple_ty);
        }
        let resolved_exp = self.resolve_ty(expected_ty);
        let peeled = self.peel_ty(resolved_exp);
        let mut any_deferred = false;
        match self.pkg.types.kind(peeled).clone() {
            TyKind::Unit => {
                if sub_ids.is_empty() {
                    self.pkg.pattern_resolutions[pat_id.index()] =
                        Some(ResolvedPattern::Tuple(Vec::new()));
                } else {
                    self.pkg.diagnostics.push(
                        Diagnostic::error(format!(
                            "mismatched tuple pattern arity: expected 0 element(s), found {}",
                            sub_ids.len()
                        ))
                        .with_code("E0406")
                        .with_label(span, "expected 0 element(s)"),
                    );
                    for &sub in &sub_ids {
                        any_deferred |=
                            self.check_pattern_inner(sub, TyId::ERROR, bound, reuse, state);
                    }
                }
            }
            TyKind::Tuple(elem_tys) => {
                if sub_ids.len() != elem_tys.len() {
                    self.pkg.diagnostics.push(
                        Diagnostic::error(format!(
                            "mismatched tuple pattern arity: expected {} element(s), found {}",
                            elem_tys.len(),
                            sub_ids.len()
                        ))
                        .with_code("E0406")
                        .with_label(span, format!("expected {} element(s)", elem_tys.len())),
                    );
                    for (i, &sub) in sub_ids.iter().enumerate() {
                        let ety = elem_tys.get(i).copied().unwrap_or(TyId::ERROR);
                        any_deferred |= self.check_pattern_inner(sub, ety, bound, reuse, state);
                    }
                } else {
                    for (i, &sub) in sub_ids.iter().enumerate() {
                        any_deferred |=
                            self.check_pattern_inner(sub, elem_tys[i], bound, reuse, state);
                    }
                    self.pkg.pattern_resolutions[pat_id.index()] =
                        Some(ResolvedPattern::Tuple(sub_ids));
                }
            }
            TyKind::Error => {
                for &sub in &sub_ids {
                    any_deferred |= self.check_pattern_inner(sub, TyId::ERROR, bound, reuse, state);
                }
            }
            _ => {
                let exp_s = self.pkg.ty_name(resolved_exp);
                self.pkg.diagnostics.push(
                    Diagnostic::error(format!(
                        "mismatched pattern type: expected `{exp_s}`, found tuple pattern"
                    ))
                    .with_code("E0206")
                    .with_label(span, format!("expected `{exp_s}`")),
                );
                for &sub in &sub_ids {
                    any_deferred |= self.check_pattern_inner(sub, TyId::ERROR, bound, reuse, state);
                }
            }
        }
        any_deferred
    }

    #[allow(clippy::too_many_arguments)]
    #[inline(never)]
    fn check_variant_pattern(
        &mut self,
        pat_id: PatternId,
        pkg_name: Option<Symbol>,
        enum_name: Option<Symbol>,
        variant_name: Symbol,
        variant_span: Span,
        args: IdxRange<PatternId>,
        expected_ty: TyId,
        span: Span,
        bound: &mut BindMap,
        reuse: &BindMap,
        state: &mut ArmPatState,
    ) -> bool {
        let sub_ids: Vec<PatternId> = self.pkg.ast.pattern_slice(args).to_vec();
        let vname_str = self.pkg.interner.resolve(variant_name).to_owned();

        let resolved = match self.pkg.types.kind(expected_ty).clone() {
            TyKind::Option(inner) => {
                let name_ok = match enum_name {
                    None => true,
                    Some(en)
                        if pkg_name.is_none()
                            && !self.has_type_param(en)
                            && !self.pkg.has_pkg_type_decl(self.cur_pkg(), en)
                            && self.pkg.interner.resolve(en) == "Option" =>
                    {
                        true
                    }
                    Some(en) => {
                        match self.check_alias_pattern_match(pkg_name, en, expected_ty, span) {
                            AliasPatternCheck::Matched => true,
                            AliasPatternCheck::UnknownPkg => {
                                let ps = self.pkg.interner.resolve(pkg_name.unwrap());
                                self.pkg.diagnostics.push(
                                    Diagnostic::error(format!("unknown imported package `{ps}`"))
                                        .with_code("E0260")
                                        .with_label(span, "package not imported"),
                                );
                                false
                            }
                            AliasPatternCheck::Mismatch { found_desc } => {
                                let exp_s = self.pkg.ty_name(expected_ty);
                                self.pkg.diagnostics.push(
                                Diagnostic::error(format!(
                                    "mismatched pattern: expected `{exp_s}`, found `{found_desc}`"
                                ))
                                .with_code("E0206")
                                .with_label(span, format!("expected `{exp_s}`")),
                            );
                                false
                            }
                            AliasPatternCheck::NotAnAlias => {
                                self.pkg.diagnostics.push(
                                    Diagnostic::error(format!(
                                        "mismatched pattern: expected `Option`, found `{}`",
                                        self.pkg.interner.resolve(en)
                                    ))
                                    .with_code("E0206")
                                    .with_label(span, "expected an `Option` variant"),
                                );
                                false
                            }
                        }
                    }
                };
                if !name_ok {
                    None
                } else {
                    match vname_str.as_str() {
                        "None" => Some((0u32, vec![])),
                        "Some" => Some((1u32, vec![inner])),
                        _ => {
                            self.pkg.diagnostics.push(
                                Diagnostic::error(format!("`Option` has no variant `{vname_str}`"))
                                    .with_code("E0244")
                                    .with_label(variant_span, "expected `Some` or `None`"),
                            );
                            None
                        }
                    }
                }
            }
            TyKind::Result(ok, err) => {
                let name_ok = match enum_name {
                    None => true,
                    Some(en)
                        if pkg_name.is_none()
                            && !self.has_type_param(en)
                            && !self.pkg.has_pkg_type_decl(self.cur_pkg(), en)
                            && self.pkg.interner.resolve(en) == "Result" =>
                    {
                        true
                    }
                    Some(en) => {
                        match self.check_alias_pattern_match(pkg_name, en, expected_ty, span) {
                            AliasPatternCheck::Matched => true,
                            AliasPatternCheck::UnknownPkg => {
                                let ps = self.pkg.interner.resolve(pkg_name.unwrap());
                                self.pkg.diagnostics.push(
                                    Diagnostic::error(format!("unknown imported package `{ps}`"))
                                        .with_code("E0260")
                                        .with_label(span, "package not imported"),
                                );
                                false
                            }
                            AliasPatternCheck::Mismatch { found_desc } => {
                                let exp_s = self.pkg.ty_name(expected_ty);
                                self.pkg.diagnostics.push(
                                Diagnostic::error(format!(
                                    "mismatched pattern: expected `{exp_s}`, found `{found_desc}`"
                                ))
                                .with_code("E0206")
                                .with_label(span, format!("expected `{exp_s}`")),
                            );
                                false
                            }
                            AliasPatternCheck::NotAnAlias => {
                                self.pkg.diagnostics.push(
                                    Diagnostic::error(format!(
                                        "mismatched pattern: expected `Result`, found `{}`",
                                        self.pkg.interner.resolve(en)
                                    ))
                                    .with_code("E0206")
                                    .with_label(span, "expected a `Result` variant"),
                                );
                                false
                            }
                        }
                    }
                };
                if !name_ok {
                    None
                } else {
                    match vname_str.as_str() {
                        "Ok" => Some((0u32, vec![ok])),
                        "Err" => Some((1u32, vec![err])),
                        _ => {
                            self.pkg.diagnostics.push(
                                Diagnostic::error(format!("`Result` has no variant `{vname_str}`"))
                                    .with_code("E0244")
                                    .with_label(variant_span, "expected `Ok` or `Err`"),
                            );
                            None
                        }
                    }
                }
            }
            TyKind::Enum(eid, eargs) => {
                self.pkg.demand_item(MacroItemKey::Enum(eid));
                let def = self.pkg.enums[eid.index()].clone();
                let alias_check = enum_name
                    .map(|en| self.check_alias_pattern_match(pkg_name, en, expected_ty, span));
                let alias_matches = matches!(alias_check, Some(AliasPatternCheck::Matched));
                if let Some(AliasPatternCheck::Mismatch { found_desc }) = alias_check {
                    let exp_s = self.pkg.ty_name(expected_ty);
                    self.pkg.diagnostics.push(
                        Diagnostic::error(format!(
                            "mismatched pattern: expected `{exp_s}`, found `{found_desc}`"
                        ))
                        .with_code("E0206")
                        .with_label(span, format!("expected `{exp_s}`")),
                    );
                    None
                } else {
                    let pkg_mismatch = if alias_matches {
                        false
                    } else if let Some(pn) = pkg_name {
                        self.has_type_param(pn)
                            || self.pkg.lookup_import(span.file, pn) != Some(def.pkg)
                    } else {
                        false
                    };
                    if pkg_mismatch {
                        self.pkg.diagnostics.push(
                            Diagnostic::error("mismatched package qualifier in enum pattern")
                                .with_code("E0206")
                                .with_label(span, "enum belongs to a different package"),
                        );
                        None
                    } else if pkg_name.is_none()
                        && let Some(en) = enum_name
                        && self.has_type_param(en)
                    {
                        let got_s = self.pkg.interner.resolve(en);
                        self.pkg.diagnostics.push(
                            Diagnostic::error(format!(
                                "type parameter `{got_s}` cannot be used as an enum in pattern"
                            ))
                            .with_code("E0206")
                            .with_label(span, "type parameter shadows enum name"),
                        );
                        None
                    } else if let Some(en) = enum_name
                        && en != def.name
                        && !alias_matches
                    {
                        let exp_s = self.pkg.interner.resolve(def.name);
                        let got_s = self.pkg.interner.resolve(en);
                        self.pkg.diagnostics.push(
                            Diagnostic::error(format!(
                                "mismatched enum in pattern: expected `{exp_s}`, found `{got_s}`"
                            ))
                            .with_code("E0206")
                            .with_label(span, format!("expected variant of `{exp_s}`")),
                        );
                        None
                    } else if let Some((idx, vdef)) = def
                        .variants
                        .iter()
                        .enumerate()
                        .find(|(_, v)| v.name == variant_name)
                    {
                        self.pkg.check_exported(
                            self.cur_pkg(),
                            def.pkg,
                            variant_name,
                            variant_span,
                            "enum variant",
                        );
                        let fields: Vec<TyId> = vdef
                            .fields
                            .iter()
                            .map(|&f| {
                                if eargs.is_empty() {
                                    f
                                } else {
                                    self.sub_ty_checked(f, &eargs, span)
                                }
                            })
                            .collect();
                        Some((idx as u32, fields))
                    } else {
                        let ename = self.pkg.interner.resolve(def.name);
                        self.pkg.diagnostics.push(
                            Diagnostic::error(format!(
                                "enum `{ename}` has no variant `{vname_str}`"
                            ))
                            .with_code("E0244")
                            .with_label(variant_span, "unknown variant"),
                        );
                        None
                    }
                }
            }
            TyKind::Error => None,
            _ => {
                let exp_s = self.pkg.ty_name(expected_ty);
                self.pkg.diagnostics.push(
                    Diagnostic::error(format!(
                        "cannot match variant `{vname_str}` against type `{exp_s}`"
                    ))
                    .with_code("E0206")
                    .with_label(span, format!("scrutinee has type `{exp_s}`")),
                );
                None
            }
        };

        let mut any_deferred = false;
        if let Some((variant_idx, field_tys)) = resolved {
            if sub_ids.len() != field_tys.len() {
                self.pkg.diagnostics.push(
                    Diagnostic::error(format!(
                        "variant `{vname_str}` has {} field(s), but pattern has {}",
                        field_tys.len(),
                        sub_ids.len()
                    ))
                    .with_code("E0243")
                    .with_label(span, format!("expected {} binding(s)", field_tys.len())),
                );
            }
            for (i, &sub) in sub_ids.iter().enumerate() {
                let fty = field_tys.get(i).copied().unwrap_or(TyId::ERROR);
                any_deferred |= self.check_pattern_inner(sub, fty, bound, reuse, state);
            }
            self.pkg.pattern_resolutions[pat_id.index()] = Some(ResolvedPattern::Variant {
                variant_idx,
                sub_patterns: sub_ids,
            });
        }
        any_deferred
    }

    #[allow(clippy::too_many_arguments)]
    #[inline(never)]
    fn check_struct_pattern(
        &mut self,
        pat_id: PatternId,
        pkg: Option<(Symbol, Span)>,
        name: Symbol,
        name_span: Span,
        type_args: IdxRange<TypeId>,
        fields: IdxRange<mink_ast::FieldPatId>,
        has_rest: bool,
        expected_ty: TyId,
        span: Span,
        bound: &mut BindMap,
        reuse: &BindMap,
        state: &mut ArmPatState,
    ) -> bool {
        let field_ids: Vec<_> = self.pkg.ast.field_pat_slice(fields).to_vec();
        let recover_fields = |this: &mut Self, bound: &mut BindMap, state: &mut ArmPatState| {
            let mut any_def = false;
            for &fid in &field_ids {
                if !this.pkg.ast.field_pats.shorthand()[fid.index()] {
                    let sub = this.pkg.ast.field_pats.pat()[fid.index()];
                    any_def |= this.check_pattern_inner(sub, TyId::ERROR, bound, reuse, state);
                }
            }
            any_def
        };

        let target_pkg = match pkg {
            Some((pkg_alias, pkg_span)) => {
                if !self.has_type_param(pkg_alias)
                    && let Some(pid) = self.pkg.lookup_import(pkg_span.file, pkg_alias)
                {
                    pid
                } else {
                    let ps = self.pkg.interner.resolve(pkg_alias);
                    self.pkg.diagnostics.push(
                        Diagnostic::error(format!("unknown imported package `{ps}`"))
                            .with_code("E0260")
                            .with_label(pkg_span, "package not imported"),
                    );
                    return recover_fields(self, bound, state);
                }
            }
            None => self.cur_pkg(),
        };

        let explicit_opt = if type_args.is_empty() {
            None
        } else {
            Some(type_args)
        };

        let tv_start = self.type_vars.len();
        let pb_start = self.pending_bounds.len();

        let clear_fresh_vars = |this: &mut Self, tv_start: usize, pb_start: usize| {
            for tv in &mut this.type_vars[tv_start..] {
                if tv.is_none() {
                    *tv = Some(TyId::ERROR);
                }
            }
            this.pending_bounds.truncate(pb_start);
        };

        let resolved_struct: Option<(mink_types::StructId, Vec<TyId>)> = if pkg.is_none()
            && self.has_type_param(name)
        {
            let s = self.pkg.interner.resolve(name);
            self.pkg.diagnostics.push(
                Diagnostic::error(format!("unknown struct `{s}`"))
                    .with_code("E0226")
                    .with_label(name_span, "struct not found in this scope"),
            );
            None
        } else {
            match self.pkg.type_by_name.get(&(target_pkg, name)).copied() {
                Some(OwnerType::Struct(sid)) => {
                    self.pkg
                        .check_exported(self.cur_pkg(), target_pkg, name, name_span, "struct");
                    self.pkg.demand_item(MacroItemKey::Struct(sid));
                    let struct_def = self.pkg.structs[sid.index()].clone();
                    let struct_name = self.pkg.interner.resolve(struct_def.name).to_owned();
                    let resolved_targs = self.resolve_explicit_or_inferred_type_args(
                        &struct_def.type_params,
                        explicit_opt,
                        name_span,
                        &format!("struct `{struct_name}`"),
                    );
                    let pat_ty = self.pkg.types.struct_ty(sid, resolved_targs.clone());
                    if expected_ty == TyId::ERROR {
                        clear_fresh_vars(self, tv_start, pb_start);
                        let resolved_pat = self.resolve_ty(pat_ty);
                        let final_sargs = match self.pkg.types.kind(resolved_pat).clone() {
                            TyKind::Struct(_, a) => a,
                            _ => resolved_targs,
                        };
                        Some((sid, final_sargs))
                    } else if let Err((exp, got)) = self.unify(expected_ty, pat_ty) {
                        clear_fresh_vars(self, tv_start, pb_start);
                        let exp_s = self.pkg.ty_name(exp);
                        let got_s = self.pkg.ty_name(got);
                        self.pkg.diagnostics.push(
                            Diagnostic::error(format!(
                                "mismatched pattern type: expected `{exp_s}`, found `{got_s}`"
                            ))
                            .with_code("E0206")
                            .with_label(span, format!("expected `{exp_s}`")),
                        );
                        None
                    } else {
                        let final_st = self.resolve_ty(pat_ty);
                        let final_sargs = match self.pkg.types.kind(final_st).clone() {
                            TyKind::Struct(_, a) => a,
                            _ => resolved_targs,
                        };
                        Some((sid, final_sargs))
                    }
                }
                Some(OwnerType::Newtype(nid)) => {
                    self.pkg
                        .check_exported(self.cur_pkg(), target_pkg, name, name_span, "type");
                    self.pkg.demand_item(MacroItemKey::Newtype(nid));
                    let nt_def = self.pkg.newtypes[nid.index()].clone();
                    let nt_name = self.pkg.interner.resolve(nt_def.name).to_owned();
                    let nt_args = self.resolve_explicit_or_inferred_type_args(
                        &nt_def.type_params,
                        explicit_opt,
                        name_span,
                        &format!("type `{nt_name}`"),
                    );
                    let nt_ty = self.pkg.types.newtype_ty(nid, nt_args);
                    let unified_ok = if expected_ty == TyId::ERROR {
                        clear_fresh_vars(self, tv_start, pb_start);
                        true
                    } else if let Err((exp, got)) = self.unify(expected_ty, nt_ty) {
                        clear_fresh_vars(self, tv_start, pb_start);
                        let exp_s = self.pkg.ty_name(exp);
                        let got_s = self.pkg.ty_name(got);
                        self.pkg.diagnostics.push(
                            Diagnostic::error(format!(
                                "mismatched pattern type: expected `{exp_s}`, found `{got_s}`"
                            ))
                            .with_code("E0206")
                            .with_label(span, format!("expected `{exp_s}`")),
                        );
                        false
                    } else {
                        true
                    };
                    if !unified_ok {
                        None
                    } else {
                        let resolved_nt = self.resolve_ty(nt_ty);
                        let peeled = self.peel_ty(resolved_nt);
                        match self.pkg.types.kind(peeled).clone() {
                            TyKind::Struct(sid, sargs) => {
                                self.pkg.demand_item(MacroItemKey::Struct(sid));
                                Some((sid, sargs))
                            }
                            _ => {
                                clear_fresh_vars(self, tv_start, pb_start);
                                self.pkg.diagnostics.push(
                                    Diagnostic::error(format!(
                                        "cannot use struct pattern on type `{nt_name}`"
                                    ))
                                    .with_code("E0206")
                                    .with_label(name_span, "underlying type is not a struct"),
                                );
                                None
                            }
                        }
                    }
                }
                Some(OwnerType::Enum(_)) => {
                    let s = self.pkg.interner.resolve(name);
                    self.pkg.diagnostics.push(
                        Diagnostic::error(format!("cannot use struct pattern on enum `{s}`"))
                            .with_code("E0206")
                            .with_label(name_span, "expected a struct type"),
                    );
                    None
                }
                None => {
                    if let Some(&aid) = self.pkg.alias_by_name.get(&(target_pkg, name)) {
                        self.pkg.check_exported(
                            self.cur_pkg(),
                            target_pkg,
                            name,
                            name_span,
                            "type alias",
                        );
                        self.pkg.demand_item(MacroItemKey::TypeAlias(aid));
                        let alias_def = self.pkg.type_aliases[aid.index()].clone();
                        let aname = self.pkg.interner.resolve(alias_def.name).to_owned();
                        let alias_args = self.resolve_explicit_or_inferred_type_args(
                            &alias_def.type_params,
                            explicit_opt,
                            name_span,
                            &format!("type alias `{aname}`"),
                        );
                        if !alias_args.contains(&TyId::ERROR) {
                            self.replay_alias_bound_proofs(aid, &alias_args, name_span);
                        }
                        let expanded = if alias_args.is_empty() {
                            alias_def.target
                        } else {
                            self.sub_ty_checked(alias_def.target, &alias_args, name_span)
                        };
                        let unified_ok = if expected_ty == TyId::ERROR {
                            clear_fresh_vars(self, tv_start, pb_start);
                            true
                        } else if let Err((exp, got)) = self.unify(expected_ty, expanded) {
                            clear_fresh_vars(self, tv_start, pb_start);
                            let exp_s = self.pkg.ty_name(exp);
                            let got_s = self.pkg.ty_name(got);
                            self.pkg.diagnostics.push(
                                Diagnostic::error(format!(
                                    "mismatched pattern type: expected `{exp_s}`, found `{got_s}`"
                                ))
                                .with_code("E0206")
                                .with_label(span, format!("expected `{exp_s}`")),
                            );
                            false
                        } else {
                            true
                        };
                        if !unified_ok {
                            None
                        } else {
                            let resolved_exp = self.resolve_ty(expanded);
                            let peeled = self.peel_ty(resolved_exp);
                            match self.pkg.types.kind(peeled).clone() {
                                TyKind::Struct(sid, sargs) => {
                                    self.pkg.demand_item(MacroItemKey::Struct(sid));
                                    Some((sid, sargs))
                                }
                                _ => {
                                    clear_fresh_vars(self, tv_start, pb_start);
                                    self.pkg.diagnostics.push(
                                        Diagnostic::error(format!(
                                            "cannot use struct pattern on type `{aname}`"
                                        ))
                                        .with_code("E0206")
                                        .with_label(name_span, "aliased type is not a struct"),
                                    );
                                    None
                                }
                            }
                        }
                    } else {
                        let s = self.pkg.interner.resolve(name);
                        self.pkg.diagnostics.push(
                            Diagnostic::error(format!("unknown struct `{s}`"))
                                .with_code("E0226")
                                .with_label(name_span, "struct not found in this scope"),
                        );
                        None
                    }
                }
            }
        };

        let Some((sid, final_sargs)) = resolved_struct else {
            return recover_fields(self, bound, state);
        };

        let struct_def = self.pkg.structs[sid.index()].clone();
        let struct_name = self.pkg.interner.resolve(struct_def.name).to_owned();

        let mut seen_fields: HashMap<Symbol, Span> = HashMap::new();
        let mut resolved_fields: Vec<(u32, PatternId)> = Vec::with_capacity(field_ids.len());
        let mut any_deferred = false;

        for fid in field_ids {
            let fname = self.pkg.ast.field_pats.name()[fid.index()];
            let fname_span = self.pkg.ast.field_pats.name_span()[fid.index()];
            let sub_pat = self.pkg.ast.field_pats.pat()[fid.index()];
            let shorthand = self.pkg.ast.field_pats.shorthand()[fid.index()];
            let field_ctx = self.pkg.ast.field_pats.context()[fid.index()];

            if let Some(prev_span) = seen_fields.insert(fname, fname_span) {
                let fs = self.pkg.interner.resolve(fname);
                self.pkg.diagnostics.push(
                    Diagnostic::error(format!("duplicate field `{fs}` in struct pattern"))
                        .with_code("E0227")
                        .with_label(fname_span, "duplicate field")
                        .with_secondary_label(prev_span, "first mentioned here"),
                );
                if !shorthand {
                    any_deferred |=
                        self.check_pattern_inner(sub_pat, TyId::ERROR, bound, reuse, state);
                }
                continue;
            }

            let Some((fidx, fdef)) = struct_def
                .fields
                .iter()
                .enumerate()
                .find(|(_, f)| f.name == fname)
            else {
                let fs = self.pkg.interner.resolve(fname);
                self.pkg.diagnostics.push(
                    Diagnostic::error(format!("struct `{struct_name}` has no field named `{fs}`"))
                        .with_code("E0228")
                        .with_label(fname_span, "unknown field"),
                );
                if !shorthand {
                    any_deferred |=
                        self.check_pattern_inner(sub_pat, TyId::ERROR, bound, reuse, state);
                }
                continue;
            };

            self.pkg
                .check_exported(self.cur_pkg(), struct_def.pkg, fname, fname_span, "field");

            let fty = if final_sargs.is_empty() {
                fdef.ty
            } else {
                self.sub_ty_checked(fdef.ty, &final_sargs, fname_span)
            };
            let fty = self.resolve_ty(fty);

            if shorthand {
                // Shorthand `Point{X}` ALWAYS binds a local variable (bypassing enum-variant
                // lookup so `Pixel{Red}` / `Wrap{None}` binds local `Red`/`None`).
                if fname == self.pkg.underscore_sym {
                    self.pkg.pattern_resolutions[sub_pat.index()] = Some(ResolvedPattern::Wildcard);
                } else {
                    let lid = self.bind_pattern_var(
                        sub_pat, fname, field_ctx, fty, fname_span, false, bound, reuse, state,
                    );
                    self.pkg.pattern_resolutions[sub_pat.index()] =
                        Some(ResolvedPattern::Binding(lid));
                }
            } else {
                any_deferred |= self.check_pattern_inner(sub_pat, fty, bound, reuse, state);
            }
            resolved_fields.push((fidx as u32, sub_pat));
        }

        if !has_rest {
            let missing: Vec<String> = struct_def
                .fields
                .iter()
                .filter(|f| !seen_fields.contains_key(&f.name))
                .map(|f| format!("`{}`", self.pkg.interner.resolve(f.name)))
                .collect();
            if !missing.is_empty() {
                self.pkg.diagnostics.push(
                    Diagnostic::error(format!(
                        "pattern does not mention field(s) of `{struct_name}`: {}",
                        missing.join(", ")
                    ))
                    .with_code("E0407")
                    .with_label(span, format!("missing field(s): {}", missing.join(", ")))
                    .with_help("add the missing field(s) or `..` to ignore remaining fields"),
                );
            }
        }

        self.pkg.pattern_resolutions[pat_id.index()] = Some(ResolvedPattern::Struct {
            struct_id: sid,
            fields: resolved_fields,
            has_rest,
        });
        any_deferred
    }

    #[inline(never)]
    fn eagerly_unify_deferred_or_bindings(
        &mut self,
        first_sorted: &[((Symbol, SyntaxContext), PatBindInfo)],
        alt_results: &[(Span, bool, BindMap)],
    ) {
        for &(key, first_info) in first_sorted {
            let mut in_all = true;
            let mut concrete_ty: Option<TyId> = None;

            if !first_info.deferred {
                concrete_ty = Some(first_info.ty);
            } else if !first_info.multi_deferred {
                let rty = self.resolve_ty(first_info.ty);
                if !self.is_unresolved_ident_pat_ty(rty) && !self.ident_matches_variant(key.0, rty)
                {
                    concrete_ty = Some(rty);
                }
            }

            for &(_, alt_is_err, ref alt_bound) in alt_results {
                if alt_is_err {
                    continue;
                }
                let Some(&alt_info) = alt_bound.get(&key) else {
                    in_all = false;
                    break;
                };
                if concrete_ty.is_none() {
                    if !alt_info.deferred {
                        concrete_ty = Some(alt_info.ty);
                    } else if !alt_info.multi_deferred {
                        let rty = self.resolve_ty(alt_info.ty);
                        if !self.is_unresolved_ident_pat_ty(rty)
                            && !self.ident_matches_variant(key.0, rty)
                        {
                            concrete_ty = Some(rty);
                        }
                    }
                }
            }

            if !in_all {
                continue;
            }
            let Some(target_ty) = concrete_ty else {
                continue;
            };

            let can_unify = |this: &mut Self, info: PatBindInfo| -> bool {
                if !info.deferred {
                    return true;
                }
                if info.multi_deferred {
                    return false;
                }
                let rty = this.resolve_ty(info.ty);
                this.is_unresolved_ident_pat_ty(rty) || !this.ident_matches_variant(key.0, rty)
            };

            if can_unify(self, first_info) {
                let _ = self.unify(first_info.ty, target_ty);
            }
            for &(_, alt_is_err, ref alt_bound) in alt_results {
                if alt_is_err {
                    continue;
                }
                if let Some(&alt_info) = alt_bound.get(&key)
                    && can_unify(self, alt_info)
                {
                    let _ = self.unify(alt_info.ty, target_ty);
                }
            }
        }
    }

    #[inline(never)]
    fn check_or_pattern(
        &mut self,
        pat_id: PatternId,
        alt_range: IdxRange<PatternId>,
        expected_ty: TyId,
        bound: &mut BindMap,
        reuse: &BindMap,
        state: &mut ArmPatState,
    ) -> bool {
        let alts: Vec<PatternId> = self.pkg.ast.pattern_slice(alt_range).to_vec();
        if alts.is_empty() {
            return false;
        }
        if alts.len() == 1 {
            let any_deferred = self.check_pattern_inner(alts[0], expected_ty, bound, reuse, state);
            self.pkg.pattern_resolutions[pat_id.index()] =
                self.pkg.pattern_resolutions[alts[0].index()].clone();
            return any_deferred;
        }

        let mut first_bound = BindMap::new();
        let mut any_deferred =
            self.check_pattern_inner(alts[0], expected_ty, &mut first_bound, reuse, state);
        let first_sorted = sorted_bindings(&first_bound);
        let first_is_err = matches!(self.pkg.ast.pattern_kind(alts[0]), PatternKind::Error);

        let mut combined_reuse = reuse.clone();
        for &(key, info) in &first_sorted {
            if combined_reuse.get(&key).is_none_or(|prev| prev.deferred) {
                combined_reuse.insert(key, info);
            }
        }

        let first_span = self.pkg.ast.pattern_span(alts[0]);
        let mut alt_results: Vec<(Span, bool, BindMap)> = Vec::with_capacity(alts.len() - 1);
        for &alt_pat in &alts[1..] {
            let mut alt_bound = BindMap::new();
            any_deferred |= self.check_pattern_inner(
                alt_pat,
                expected_ty,
                &mut alt_bound,
                &combined_reuse,
                state,
            );
            let alt_span = self.pkg.ast.pattern_span(alt_pat);
            let alt_is_err = matches!(self.pkg.ast.pattern_kind(alt_pat), PatternKind::Error);
            alt_results.push((alt_span, alt_is_err, alt_bound));
        }

        if any_deferred {
            if !first_is_err {
                self.eagerly_unify_deferred_or_bindings(&first_sorted, &alt_results);
            }
            state.deferred_ors.insert(pat_id);
        } else {
            for (alt_span, alt_is_err, alt_bound) in alt_results {
                if !first_is_err && !alt_is_err {
                    for &(key, first_info) in &first_sorted {
                        if let Some(&alt_info) = alt_bound.get(&key) {
                            if let Err((exp, got)) = self.unify(first_info.ty, alt_info.ty) {
                                self.emit_or_type_mismatch_error(
                                    key.0,
                                    exp,
                                    got,
                                    alt_info.span,
                                    first_info.span,
                                );
                            }
                        } else {
                            self.emit_or_missing_in_alt_error(key.0, alt_span, first_info.span);
                        }
                    }

                    for (key, alt_info) in sorted_bindings(&alt_bound) {
                        if !first_bound.contains_key(&key) {
                            self.emit_or_missing_in_first_error(key.0, alt_info.span, first_span);
                        }
                    }
                }
            }
        }

        let mut canonical_locals = Vec::with_capacity(first_sorted.len());
        for (key, info) in first_sorted {
            if let Some(&prev) = bound.get(&key) {
                if !prev.deferred && !info.deferred {
                    self.emit_dup_binding_error(key.0, info.span, prev.span);
                } else {
                    if prev.deferred && !info.deferred {
                        bound.insert(key, info);
                    } else if prev.deferred
                        && info.deferred
                        && let Some(entry) = bound.get_mut(&key)
                    {
                        entry.multi_deferred = true;
                    }
                    canonical_locals.push(info.local);
                }
            } else {
                bound.insert(key, info);
                canonical_locals.push(info.local);
            }
        }
        canonical_locals.sort_unstable();
        self.pkg.pattern_resolutions[pat_id.index()] = Some(ResolvedPattern::Or {
            alts,
            bindings: canonical_locals,
        });
        any_deferred
    }

    #[inline(never)]
    fn check_range_pattern(
        &mut self,
        pat_id: PatternId,
        lo_id: PatternId,
        hi_id: PatternId,
        inclusive: bool,
        expected_ty: TyId,
        span: Span,
    ) {
        let extract = |id: PatternId| -> Option<(i128, bool, Span)> {
            let sp = self.pkg.ast.pattern_span(id);
            match self.pkg.ast.pattern_kind(id) {
                PatternKind::IntLit { value, neg } => {
                    Some((PatternKind::int_value(value, neg), false, sp))
                }
                PatternKind::RuneLit(cp) => Some((i128::from(cp), true, sp)),
                _ => None,
            }
        };
        let (Some((lo, lo_is_rune, lo_span)), Some((hi, hi_is_rune, hi_span))) =
            (extract(lo_id), extract(hi_id))
        else {
            return;
        };

        let mut order_invalid = false;
        if inclusive && lo > hi {
            let lo_s = format_range_bound(lo, lo_is_rune);
            let hi_s = format_range_bound(hi, hi_is_rune);
            self.pkg.diagnostics.push(
                Diagnostic::error(format!(
                    "inverted range pattern: lower bound `{lo_s}` is greater than upper bound `{hi_s}`"
                ))
                .with_code("E0411")
                .with_label(span, "lower bound exceeds upper bound"),
            );
            order_invalid = true;
        } else if !inclusive && lo >= hi {
            let lo_s = format_range_bound(lo, lo_is_rune);
            let hi_s = format_range_bound(hi, hi_is_rune);
            if lo == hi {
                self.pkg.diagnostics.push(
                    Diagnostic::error(format!(
                        "empty range pattern: exclusive range `{lo_s}..{hi_s}` matches no values"
                    ))
                    .with_code("E0411")
                    .with_label(span, "empty range")
                    .with_help(format!(
                        "use `{lo_s}..={hi_s}` or `{lo_s}` to match a single value"
                    )),
                );
            } else {
                self.pkg.diagnostics.push(
                    Diagnostic::error(format!(
                        "inverted range pattern: lower bound `{lo_s}` is greater than upper bound `{hi_s}`"
                    ))
                    .with_code("E0411")
                    .with_label(span, "lower bound exceeds upper bound"),
                );
            }
            order_invalid = true;
        }

        let lit_ty = if lo_is_rune || hi_is_rune {
            self.fresh_rune_var()
        } else {
            self.fresh_int_var()
        };
        if let Err((exp, got)) = self.unify(expected_ty, lit_ty) {
            let exp_s = self.pkg.ty_name(exp);
            let got_s = self.pkg.ty_name(got);
            self.pkg.diagnostics.push(
                Diagnostic::error(format!(
                    "mismatched pattern type: expected `{exp_s}`, found `{got_s}`"
                ))
                .with_code("E0206")
                .with_label(span, format!("expected `{exp_s}`")),
            );
            return;
        }

        if order_invalid {
            return;
        }

        let resolved = self.resolve_ty(expected_ty);
        let peeled = self.peel_ty(resolved);
        if self.pkg.types.int_bounds(peeled).is_some() {
            let lo_ok = self.validate_range_bound(lo, lo_is_rune, resolved, peeled, lo_span);
            let hi_ok = self.validate_range_bound(hi, hi_is_rune, resolved, peeled, hi_span);
            if lo_ok && hi_ok {
                self.pkg.pattern_resolutions[pat_id.index()] =
                    Some(ResolvedPattern::Range { lo, hi, inclusive });
            }
        } else if matches!(
            self.pkg.types.kind(peeled),
            TyKind::IntVar(_) | TyKind::TypeVar(_)
        ) {
            self.range_pats.push(DeferredRangePat {
                pat_id,
                lo,
                hi,
                lo_is_rune,
                hi_is_rune,
                lo_span,
                hi_span,
                raw_ty: expected_ty,
            });
            self.pkg.pattern_resolutions[pat_id.index()] =
                Some(ResolvedPattern::Range { lo, hi, inclusive });
        }
    }

    fn validate_int_lit_bound(
        &mut self,
        val: i128,
        resolved_ty: TyId,
        peeled_ty: TyId,
        span: Span,
    ) -> bool {
        let Some((min, max)) = self.pkg.types.int_bounds(peeled_ty) else {
            return true;
        };
        if val < min || val > max {
            let ty_s = self.pkg.ty_name(resolved_ty);
            self.pkg.diagnostics.push(
                Diagnostic::error(format!(
                    "integer literal pattern `{val}` is out of range for type `{ty_s}` ({min}..={max})"
                ))
                .with_code("E0412")
                .with_label(span, format!("must be in `{min}..={max}`")),
            );
            false
        } else {
            true
        }
    }

    fn validate_range_bound(
        &mut self,
        val: i128,
        is_rune: bool,
        resolved_ty: TyId,
        peeled_ty: TyId,
        span: Span,
    ) -> bool {
        if is_rune
            && let Ok(cp) = u32::try_from(val)
            && let Err(max) = check_rune_fits_ty(&self.pkg.types, cp, peeled_ty)
        {
            self.pkg.emit_rune_overflow(cp, resolved_ty, max, span);
            return false;
        }
        let Some((min, max)) = self.pkg.types.int_bounds(peeled_ty) else {
            return true;
        };
        if val < min || val > max {
            let ty_s = self.pkg.ty_name(resolved_ty);
            let val_s = format_range_bound(val, is_rune);
            self.pkg.diagnostics.push(
                Diagnostic::error(format!(
                    "range pattern bound `{val_s}` is out of range for type `{ty_s}` ({min}..={max})"
                ))
                .with_code("E0412")
                .with_label(span, format!("must be in `{min}..={max}`")),
            );
            false
        } else {
            true
        }
    }

    fn resolve_concrete_deferred_ident(
        &mut self,
        item: DeferredIdentPat,
        final_ty: TyId,
        splice: bool,
    ) -> bool {
        self.current_span = item.span;
        let name = self.pkg.interner.resolve(item.sym).to_owned();

        let variant_match: Option<(u32, Option<(mink_span::PkgId, usize)>)> =
            if name == "None" && matches!(self.pkg.types.kind(final_ty), TyKind::Option(_)) {
                Some((0, None))
            } else if let TyKind::Enum(eid, _) = *self.pkg.types.kind(final_ty) {
                self.pkg.demand_item(MacroItemKey::Enum(eid));
                self.pkg.enums[eid.index()]
                    .variants
                    .iter()
                    .enumerate()
                    .find(|(_, v)| v.name == item.sym)
                    .map(|(vidx, vdef)| {
                        let epkg = self.pkg.enums[eid.index()].pkg;
                        (vidx as u32, Some((epkg, vdef.fields.len())))
                    })
            } else {
                None
            };

        let Some((variant_idx, enum_check)) = variant_match else {
            return false;
        };

        if let Some((epkg, vfields)) = enum_check {
            let before = self.pkg.diagnostics.len();
            self.pkg
                .check_exported(self.cur_pkg(), epkg, item.sym, item.span, "enum variant");
            if splice {
                for diag in self.pkg.diagnostics.drain_from(before) {
                    self.pending_spliced_diags
                        .push((item.diag_pos, item.seq, diag));
                }
            }
            if vfields > 0 {
                let diag = Diagnostic::error(format!(
                    "variant `{name}` expects {vfields} payload binding(s)"
                ))
                .with_code("E0243")
                .with_label(item.span, format!("expected `{name}(...)`"));
                if splice {
                    self.pending_spliced_diags
                        .push((item.diag_pos, item.seq, diag));
                } else {
                    self.pkg.diagnostics.push(diag);
                }
            }
        }

        self.pkg.pattern_resolutions[item.pat_id.index()] = Some(ResolvedPattern::Variant {
            variant_idx,
            sub_patterns: Vec::new(),
        });
        self.set_local_ty(item.func_id, item.local, TyId::UNIT);
        true
    }

    fn strip_local_from_or_bindings(&mut self, pat_id: PatternId, dead_local: LocalId) {
        let Some(res) = self.pkg.pattern_resolutions[pat_id.index()].clone() else {
            return;
        };
        match res {
            ResolvedPattern::Tuple(subs)
            | ResolvedPattern::Variant {
                sub_patterns: subs, ..
            } => {
                for sub in subs {
                    self.strip_local_from_or_bindings(sub, dead_local);
                }
            }
            ResolvedPattern::Struct { fields, .. } => {
                for (_, sub) in fields {
                    self.strip_local_from_or_bindings(sub, dead_local);
                }
            }
            ResolvedPattern::Or { alts, mut bindings } => {
                for &alt in &alts {
                    self.strip_local_from_or_bindings(alt, dead_local);
                }
                let before = bindings.len();
                bindings.retain(|&b| b != dead_local);
                if bindings.len() != before {
                    self.pkg.pattern_resolutions[pat_id.index()] =
                        Some(ResolvedPattern::Or { alts, bindings });
                }
            }
            _ => {}
        }
    }

    /// Speculatively unifies OR-pattern bindings inside pending deferred match arms
    /// whenever a key appears in all non-error alternatives and at least one alt
    /// already has a resolved non-variant binding type. Returns `true` if any
    /// `TypeVar`/`Assoc` progressed.
    fn unify_ready_pending_or_patterns(&mut self, unresolved_pats: &HashSet<PatternId>) -> bool {
        let mut progress = false;
        let arm_count = self.deferred_match_arms.len();
        for idx in 0..arm_count {
            if self.deferred_match_arms[idx]
                .pat_check
                .deferred_ors
                .is_empty()
            {
                continue;
            }
            let pat_id = self.deferred_match_arms[idx].pat;
            let pat_tys = self.deferred_match_arms[idx].pat_check.pat_tys.clone();
            let mut bound = BindMap::new();
            progress |= self.speculatively_unify_or(pat_id, &pat_tys, unresolved_pats, &mut bound);
        }
        progress
    }

    #[inline(never)]
    fn speculatively_unify_or(
        &mut self,
        pat_id: PatternId,
        pat_tys: &HashMap<PatternId, TyId>,
        unresolved_pats: &HashSet<PatternId>,
        bound: &mut BindMap,
    ) -> bool {
        let Some(res) = self.pkg.pattern_resolutions[pat_id.index()].clone() else {
            return false;
        };
        let record = |key: (Symbol, SyntaxContext), info: PatBindInfo, bound: &mut BindMap| {
            if let Some(&prev) = bound.get(&key) {
                if prev.deferred && !info.deferred {
                    bound.insert(key, info);
                } else if prev.deferred
                    && info.deferred
                    && let Some(entry) = bound.get_mut(&key)
                {
                    entry.multi_deferred = true;
                }
            } else {
                bound.insert(key, info);
            }
        };

        match self.pkg.ast.pattern_kind(pat_id) {
            PatternKind::Ident(sym) => {
                let ResolvedPattern::Binding(lid) = res else {
                    return false;
                };
                let ctx = self.pkg.ast.pattern_context(pat_id);
                let span = self.pkg.ast.pattern_span(pat_id);
                let ty = pat_tys.get(&pat_id).copied().unwrap_or(TyId::ERROR);
                let is_unresolved = unresolved_pats.contains(&pat_id);
                record(
                    (sym, ctx),
                    PatBindInfo {
                        local: lid,
                        ty,
                        span,
                        deferred: is_unresolved,
                        multi_deferred: false,
                    },
                    bound,
                );
                false
            }
            PatternKind::Tuple(_) | PatternKind::Variant { .. } => {
                let subs = match res {
                    ResolvedPattern::Tuple(s)
                    | ResolvedPattern::Variant {
                        sub_patterns: s, ..
                    } => s,
                    _ => return false,
                };
                let mut progress = false;
                for sub in subs {
                    progress |= self.speculatively_unify_or(sub, pat_tys, unresolved_pats, bound);
                }
                progress
            }
            PatternKind::Struct { fields, .. } => {
                let field_ids: Vec<_> = self.pkg.ast.field_pat_slice(fields).to_vec();
                let mut progress = false;
                for fid in field_ids {
                    let sub_pat = self.pkg.ast.field_pats.pat()[fid.index()];
                    let shorthand = self.pkg.ast.field_pats.shorthand()[fid.index()];
                    if shorthand {
                        if let Some(ResolvedPattern::Binding(lid)) =
                            self.pkg.pattern_resolutions[sub_pat.index()]
                        {
                            let fname = self.pkg.ast.field_pats.name()[fid.index()];
                            let fname_span = self.pkg.ast.field_pats.name_span()[fid.index()];
                            let field_ctx = self.pkg.ast.field_pats.context()[fid.index()];
                            let ty = pat_tys.get(&sub_pat).copied().unwrap_or(TyId::ERROR);
                            record(
                                (fname, field_ctx),
                                PatBindInfo {
                                    local: lid,
                                    ty,
                                    span: fname_span,
                                    deferred: false,
                                    multi_deferred: false,
                                },
                                bound,
                            );
                        }
                    } else {
                        progress |=
                            self.speculatively_unify_or(sub_pat, pat_tys, unresolved_pats, bound);
                    }
                }
                progress
            }
            PatternKind::Or(alt_range) => {
                let alts: Vec<PatternId> = self.pkg.ast.pattern_slice(alt_range).to_vec();
                if alts.is_empty() {
                    return false;
                }
                if alts.len() == 1 {
                    return self.speculatively_unify_or(alts[0], pat_tys, unresolved_pats, bound);
                }
                let mut progress = false;
                let mut first_bound = BindMap::new();
                progress |= self.speculatively_unify_or(
                    alts[0],
                    pat_tys,
                    unresolved_pats,
                    &mut first_bound,
                );
                let first_sorted = sorted_bindings(&first_bound);
                let first_is_err = matches!(self.pkg.ast.pattern_kind(alts[0]), PatternKind::Error);

                let mut alt_bounds: Vec<(bool, BindMap)> = Vec::with_capacity(alts.len() - 1);
                for &alt_pat in &alts[1..] {
                    let mut alt_bound = BindMap::new();
                    progress |= self.speculatively_unify_or(
                        alt_pat,
                        pat_tys,
                        unresolved_pats,
                        &mut alt_bound,
                    );
                    let alt_is_err =
                        matches!(self.pkg.ast.pattern_kind(alt_pat), PatternKind::Error);
                    alt_bounds.push((alt_is_err, alt_bound));
                }

                if !first_is_err {
                    for &(key, first_info) in &first_sorted {
                        let mut in_all = true;
                        let mut concrete_ty: Option<TyId> = if !first_info.deferred {
                            Some(first_info.ty)
                        } else {
                            None
                        };
                        for &(alt_is_err, ref alt_bound) in &alt_bounds {
                            if alt_is_err {
                                continue;
                            }
                            let Some(&alt_info) = alt_bound.get(&key) else {
                                in_all = false;
                                break;
                            };
                            if concrete_ty.is_none() && !alt_info.deferred {
                                concrete_ty = Some(alt_info.ty);
                            }
                        }
                        if !in_all {
                            continue;
                        }
                        let Some(target_ty) = concrete_ty else {
                            continue;
                        };
                        let can_unify = |this: &mut Self, info: PatBindInfo| -> bool {
                            if !info.deferred {
                                return true;
                            }
                            if info.multi_deferred {
                                return false;
                            }
                            let rty = this.resolve_ty(info.ty);
                            this.is_unresolved_ident_pat_ty(rty)
                                || !this.ident_matches_variant(key.0, rty)
                        };
                        if can_unify(self, first_info) {
                            progress |= self.try_unify_for_progress(first_info.ty, target_ty);
                        }
                        for &(alt_is_err, ref alt_bound) in &alt_bounds {
                            if alt_is_err {
                                continue;
                            }
                            if let Some(&alt_info) = alt_bound.get(&key)
                                && can_unify(self, alt_info)
                            {
                                progress |= self.try_unify_for_progress(alt_info.ty, target_ty);
                            }
                        }
                    }
                }

                for (key, info) in first_sorted {
                    record(key, info, bound);
                }
                progress
            }
            _ => false,
        }
    }

    fn try_unify_for_progress(&mut self, lhs_ty: TyId, rhs_ty: TyId) -> bool {
        let before_lhs = self.resolve_ty(lhs_ty);
        let before_rhs = self.resolve_ty(rhs_ty);
        if before_lhs == before_rhs {
            return false;
        }
        let unresolved_before = self.unresolved_infer_var_count();
        let _ = self.unify(before_lhs, before_rhs);
        self.unresolved_infer_var_count() < unresolved_before
            || self.resolve_ty(lhs_ty) != before_lhs
            || self.resolve_ty(rhs_ty) != before_rhs
    }

    fn check_early_checked_arms(&mut self) -> bool {
        let mut progress = false;
        let early_arms = std::mem::take(&mut self.early_checked_arms);
        let mut remaining_arms = Vec::with_capacity(early_arms.len());
        for mut arm in early_arms {
            let mut still_unresolved = Vec::new();
            for item in std::mem::take(&mut arm.idents) {
                let final_ty = self.resolve_ty(item.raw_ty);
                if self.is_unresolved_ident_pat_ty(final_ty) {
                    still_unresolved.push(item);
                    continue;
                }
                progress = true;
                let key = (item.func_id, item.local);
                if self.ident_matches_variant(item.sym, final_ty) {
                    if self.early_used_locals.contains(&key)
                        || !arm.pat_check.deferred_ors.is_empty()
                    {
                        self.early_provisional_locals.remove(&key);
                        let name = self.pkg.interner.resolve(item.sym);
                        self.pending_spliced_diags.push((
                            item.diag_pos,
                            item.seq,
                            Diagnostic::error(format!(
                                "cannot infer type to disambiguate pattern `{name}`"
                            ))
                            .with_code("E0245")
                            .with_label(
                                item.span,
                                format!(
                                    "type annotation needed because `{name}` resolves to a variant"
                                ),
                            )
                            .with_help("annotate the matched value's type before matching on it"),
                        ));
                    } else {
                        self.resolve_concrete_deferred_ident(item, final_ty, true);
                        self.strip_local_from_or_bindings(arm.pat_check.pat_id, item.local);
                        self.purge_rewritten_early_local(item.func_id, item.local);
                    }
                } else {
                    self.early_provisional_locals.remove(&key);
                }
            }
            if !still_unresolved.is_empty() {
                arm.idents = still_unresolved;
                remaining_arms.push(arm);
            }
        }
        self.early_checked_arms = remaining_arms;
        progress
    }

    fn arm_has_early_prov(&self, arm: &DeferredMatchArm) -> bool {
        if self.early_provisional_locals.is_empty() {
            return false;
        }
        let frame_has = |frame: &crate::body::LexicalFrameSnapshot| {
            frame.scopes.iter().any(|scope| {
                scope.values().any(|&lid| {
                    self.early_provisional_locals
                        .contains(&(frame.func_id, lid))
                })
            })
        };
        frame_has(&arm.cur_frame) || arm.outer_frames.iter().any(frame_has)
    }

    pub(crate) fn finalize_deferred_ident_patterns_and_arms(
        &mut self,
        allow_assoc_infer_fallback: bool,
    ) {
        if self.deferred_ident_pats.is_empty()
            && self.deferred_match_arms.is_empty()
            && self.early_checked_arms.is_empty()
        {
            return;
        }

        let top_frame = self.park_top_frame();

        loop {
            // (a) Inner fixpoint: resolve all newly concrete DeferredIdentPats,
            //     speculatively unify ready pending OR-pattern bindings, and verify
            //     any early-checked arms whose types have since resolved.
            loop {
                let mut progress = false;

                let pending = std::mem::take(&mut self.deferred_ident_pats);
                let mut still_pending = Vec::with_capacity(pending.len());
                for item in pending {
                    let final_ty = self.resolve_ty(item.raw_ty);
                    if self.is_unresolved_ident_pat_ty(final_ty) {
                        still_pending.push(item);
                    } else {
                        self.resolve_concrete_deferred_ident(item, final_ty, true);
                        progress = true;
                    }
                }
                self.deferred_ident_pats = still_pending;

                let unresolved_pats: HashSet<PatternId> =
                    self.deferred_ident_pats.iter().map(|d| d.pat_id).collect();
                if self.unify_ready_pending_or_patterns(&unresolved_pats) {
                    progress = true;
                }
                if self.check_early_checked_arms() {
                    progress = true;
                }

                if !progress {
                    break;
                }
            }

            if self.deferred_match_arms.is_empty() {
                break;
            }

            let unresolved_pats: HashSet<PatternId> =
                self.deferred_ident_pats.iter().map(|d| d.pat_id).collect();

            // (b) Prefer any pending DeferredMatchArm whose deferred idents are ALL resolved
            //     and whose snapshotted scopes do not depend on unresolved early-checked
            //     provisional locals.
            if let Some(ready_idx) = self.deferred_match_arms.iter().position(|arm| {
                !self.arm_has_early_prov(arm)
                    && arm
                        .pat_check
                        .deferred_idents
                        .iter()
                        .all(|pid| !unresolved_pats.contains(pid))
            }) {
                let arm = self.deferred_match_arms.remove(ready_idx);
                let _ = self.execute_deferred_arm(arm);
                continue;
            }

            // (b-fallback) No clean arm is fully resolved yet (e.g., an arm body itself
            // constrains the scrutinee TypeVar, or remaining ready arms sit inside unresolved
            // early-checked provisional scopes). Pick the best eligible arm: prefer arms
            // outside unresolved early-checked provisional scopes, then already-resolved
            // arms, then non-OR arms, then arms without duplicate bindings (unresolved-vs-
            // unresolved or unresolved-vs-resolved), then lowercase binding-like identifiers
            // over uppercase variant-like identifiers.
            type FallbackRank = (bool, bool, bool, bool, bool, bool, usize);
            let mut best: Option<(usize, FallbackRank)> = None;
            let has_unresolved_num_var = self.has_unresolved_num_var();
            let wait_for_num_assoc = !allow_assoc_infer_fallback || has_unresolved_num_var;
            let mut any_waiting_on_num_assoc = false;
            for idx in 0..self.deferred_match_arms.len() {
                let arm_ident_tys: Vec<(Symbol, SyntaxContext, TyId)> = self
                    .deferred_ident_pats
                    .iter()
                    .filter(|d| {
                        self.deferred_match_arms[idx]
                            .pat_check
                            .deferred_idents
                            .contains(&d.pat_id)
                    })
                    .map(|d| (d.sym, self.pkg.ast.pattern_context(d.pat_id), d.raw_ty))
                    .collect();
                if wait_for_num_assoc {
                    let waiting_on_num_assoc = arm_ident_tys
                        .iter()
                        .any(|&(_, _, raw_ty)| self.is_blocked_only_on_num_var_assoc(raw_ty));
                    if waiting_on_num_assoc {
                        any_waiting_on_num_assoc = true;
                        continue;
                    }
                }
                let arm_has_early_prov = self.arm_has_early_prov(&self.deferred_match_arms[idx]);
                let all_resolved = arm_ident_tys.is_empty();
                let has_or = !self.deferred_match_arms[idx]
                    .pat_check
                    .deferred_ors
                    .is_empty();
                let mut has_dup_ident = false;
                if !has_or && !all_resolved {
                    let mut seen_idents: HashSet<(Symbol, SyntaxContext)> =
                        HashSet::with_capacity(arm_ident_tys.len());
                    for &(sym, ctx, _) in &arm_ident_tys {
                        if !seen_idents.insert((sym, ctx)) {
                            has_dup_ident = true;
                            break;
                        }
                    }
                    if !has_dup_ident {
                        for &pid in self.deferred_match_arms[idx].pat_check.pat_tys.keys() {
                            if unresolved_pats.contains(&pid) {
                                continue;
                            }
                            if matches!(
                                self.pkg.pattern_resolutions[pid.index()],
                                Some(ResolvedPattern::Binding(_))
                            ) && let PatternKind::Ident(sym) = self.pkg.ast.pattern_kind(pid)
                            {
                                let ctx = self.pkg.ast.pattern_context(pid);
                                if seen_idents.contains(&(sym, ctx)) {
                                    has_dup_ident = true;
                                    break;
                                }
                            }
                        }
                    }
                }
                let has_any_upper = arm_ident_tys.iter().any(|&(sym, _, _)| {
                    self.pkg
                        .interner
                        .resolve(sym)
                        .chars()
                        .next()
                        .is_some_and(|c| c.is_ascii_uppercase())
                });
                let all_upper = !all_resolved
                    && arm_ident_tys.iter().all(|&(sym, _, _)| {
                        self.pkg
                            .interner
                            .resolve(sym)
                            .chars()
                            .next()
                            .is_some_and(|c| c.is_ascii_uppercase())
                    });
                let key = (
                    arm_has_early_prov,
                    !all_resolved,
                    has_or,
                    has_dup_ident,
                    has_any_upper,
                    all_upper,
                    idx,
                );
                if best.is_none_or(|(_, best_key)| key < best_key) {
                    best = Some((idx, key));
                }
            }

            if any_waiting_on_num_assoc && best.is_some_and(|(_, rank)| rank.0) {
                // Only early-provisional arms are eligible while sibling arms wait on
                // IntVar/FloatVar defaulting; yield to default numeric vars first.
                break;
            }

            let Some((pick_idx, _)) = best else {
                // Remaining arms are waiting for IntVar/FloatVar defaulting.
                break;
            };

            let arm = self.deferred_match_arms.remove(pick_idx);
            let mut early_idents = Vec::new();
            let mut kept_idents = Vec::with_capacity(self.deferred_ident_pats.len());
            for d in std::mem::take(&mut self.deferred_ident_pats) {
                if arm.pat_check.deferred_idents.contains(&d.pat_id) {
                    self.early_provisional_locals.insert((d.func_id, d.local));
                    early_idents.push(d);
                } else {
                    kept_idents.push(d);
                }
            }
            self.deferred_ident_pats = kept_idents;

            let pat_check = self.execute_deferred_arm(arm);
            if !early_idents.is_empty() {
                self.early_checked_arms.push(EarlyCheckedArm {
                    pat_check,
                    idents: early_idents,
                });
            }
        }

        self.unpark_top_frame(top_frame);
    }

    pub(crate) fn revalidate_and_collect_arm_scope(
        &mut self,
        pat_id: PatternId,
        check: &DeferredPatCheck,
    ) -> HashMap<(Symbol, SyntaxContext), LocalId> {
        let mut arm_bound = BindMap::new();
        self.revalidate_deferred_pattern(pat_id, check, &mut arm_bound);
        let mut scope = HashMap::with_capacity(arm_bound.len());
        for (key, info) in arm_bound {
            scope.insert(key, info.local);
        }
        scope
    }

    fn record_revalidated_binding(
        &mut self,
        key: (Symbol, SyntaxContext),
        info: PatBindInfo,
        bound: &mut BindMap,
    ) {
        if let Some(&prev) = bound.get(&key) {
            if prev.deferred || info.deferred {
                self.emit_dup_binding_error(key.0, info.span, prev.span);
            }
            if prev.deferred && !info.deferred {
                bound.insert(key, info);
            }
        } else {
            bound.insert(key, info);
        }
    }

    fn remap_pattern_local(&mut self, pat_id: PatternId, old_lid: LocalId, new_lid: LocalId) {
        let Some(res) = self.pkg.pattern_resolutions[pat_id.index()].clone() else {
            return;
        };
        match res {
            ResolvedPattern::Binding(lid) if lid == old_lid => {
                self.pkg.pattern_resolutions[pat_id.index()] =
                    Some(ResolvedPattern::Binding(new_lid));
            }
            ResolvedPattern::Tuple(subs)
            | ResolvedPattern::Variant {
                sub_patterns: subs, ..
            } => {
                for sub in subs {
                    self.remap_pattern_local(sub, old_lid, new_lid);
                }
            }
            ResolvedPattern::Struct { fields, .. } => {
                for (_, sub) in fields {
                    self.remap_pattern_local(sub, old_lid, new_lid);
                }
            }
            ResolvedPattern::Or { alts, mut bindings } => {
                for &alt in &alts {
                    self.remap_pattern_local(alt, old_lid, new_lid);
                }
                let mut changed = false;
                for b in &mut bindings {
                    if *b == old_lid {
                        *b = new_lid;
                        changed = true;
                    }
                }
                if changed {
                    bindings.sort_unstable();
                    bindings.dedup();
                    self.pkg.pattern_resolutions[pat_id.index()] =
                        Some(ResolvedPattern::Or { alts, bindings });
                }
            }
            _ => {}
        }
    }

    fn revalidate_deferred_pattern(
        &mut self,
        pat_id: PatternId,
        check: &DeferredPatCheck,
        bound: &mut BindMap,
    ) {
        let Some(res) = self.pkg.pattern_resolutions[pat_id.index()].clone() else {
            return;
        };
        match self.pkg.ast.pattern_kind(pat_id) {
            PatternKind::Ident(sym) => {
                let ResolvedPattern::Binding(lid) = res else {
                    return;
                };
                let ctx = self.pkg.ast.pattern_context(pat_id);
                let span = self.pkg.ast.pattern_span(pat_id);
                let ty = check.pat_tys.get(&pat_id).copied().unwrap_or(TyId::ERROR);
                let was_deferred = check.deferred_idents.contains(&pat_id);
                self.record_revalidated_binding(
                    (sym, ctx),
                    PatBindInfo {
                        local: lid,
                        ty,
                        span,
                        deferred: was_deferred,
                        multi_deferred: false,
                    },
                    bound,
                );
            }
            PatternKind::Tuple(_) | PatternKind::Variant { .. } => {
                let subs = match res {
                    ResolvedPattern::Tuple(s)
                    | ResolvedPattern::Variant {
                        sub_patterns: s, ..
                    } => s,
                    _ => return,
                };
                for sub in subs {
                    self.revalidate_deferred_pattern(sub, check, bound);
                }
            }
            PatternKind::Struct { fields, .. } => {
                let field_ids: Vec<_> = self.pkg.ast.field_pat_slice(fields).to_vec();
                for fid in field_ids {
                    let sub_pat = self.pkg.ast.field_pats.pat()[fid.index()];
                    let shorthand = self.pkg.ast.field_pats.shorthand()[fid.index()];
                    if shorthand {
                        if let Some(ResolvedPattern::Binding(lid)) =
                            self.pkg.pattern_resolutions[sub_pat.index()]
                        {
                            let fname = self.pkg.ast.field_pats.name()[fid.index()];
                            let fname_span = self.pkg.ast.field_pats.name_span()[fid.index()];
                            let field_ctx = self.pkg.ast.field_pats.context()[fid.index()];
                            let ty = check.pat_tys.get(&sub_pat).copied().unwrap_or(TyId::ERROR);
                            self.record_revalidated_binding(
                                (fname, field_ctx),
                                PatBindInfo {
                                    local: lid,
                                    ty,
                                    span: fname_span,
                                    deferred: false,
                                    multi_deferred: false,
                                },
                                bound,
                            );
                        }
                    } else {
                        self.revalidate_deferred_pattern(sub_pat, check, bound);
                    }
                }
            }
            PatternKind::Or(alt_range) => {
                self.revalidate_or_pattern(pat_id, alt_range, check, bound);
            }
            PatternKind::Wildcard
            | PatternKind::BoolLit(_)
            | PatternKind::StrLit(_)
            | PatternKind::IntLit { .. }
            | PatternKind::RuneLit(_)
            | PatternKind::Range { .. }
            | PatternKind::Error => {}
        }
    }

    #[inline(never)]
    fn revalidate_or_pattern(
        &mut self,
        pat_id: PatternId,
        alt_range: IdxRange<PatternId>,
        check: &DeferredPatCheck,
        bound: &mut BindMap,
    ) {
        let alts: Vec<PatternId> = self.pkg.ast.pattern_slice(alt_range).to_vec();
        if alts.is_empty() {
            return;
        }
        if alts.len() == 1 {
            self.revalidate_deferred_pattern(alts[0], check, bound);
            self.pkg.pattern_resolutions[pat_id.index()] =
                self.pkg.pattern_resolutions[alts[0].index()].clone();
            return;
        }

        let mut first_bound = BindMap::new();
        self.revalidate_deferred_pattern(alts[0], check, &mut first_bound);
        let first_sorted = sorted_bindings(&first_bound);
        let first_is_err = matches!(self.pkg.ast.pattern_kind(alts[0]), PatternKind::Error);
        let first_span = self.pkg.ast.pattern_span(alts[0]);

        let is_deferred_or = check.deferred_ors.contains(&pat_id);
        let mut remapped_any = false;

        for &alt_pat in &alts[1..] {
            let mut alt_bound = BindMap::new();
            self.revalidate_deferred_pattern(alt_pat, check, &mut alt_bound);
            let alt_span = self.pkg.ast.pattern_span(alt_pat);
            let alt_is_err = matches!(self.pkg.ast.pattern_kind(alt_pat), PatternKind::Error);

            if !is_deferred_or {
                // Defense-in-depth: remap any differing alternative locals even inside
                // non-deferred inner ORs nested beneath a deferred outer OR.
                if !first_is_err && !alt_is_err {
                    for &(key, first_info) in &first_sorted {
                        if let Some(&alt_info) = alt_bound.get(&key)
                            && alt_info.local != first_info.local
                        {
                            self.remap_pattern_local(alt_pat, alt_info.local, first_info.local);
                            remapped_any = true;
                        }
                    }
                }
                continue;
            }

            if !first_is_err && !alt_is_err {
                for &(key, first_info) in &first_sorted {
                    if let Some(&alt_info) = alt_bound.get(&key) {
                        if let Err((exp, got)) = self.unify(first_info.ty, alt_info.ty) {
                            self.emit_or_type_mismatch_error(
                                key.0,
                                exp,
                                got,
                                alt_info.span,
                                first_info.span,
                            );
                        } else if alt_info.local != first_info.local {
                            self.remap_pattern_local(alt_pat, alt_info.local, first_info.local);
                            remapped_any = true;
                        }
                    } else {
                        self.emit_or_missing_in_alt_error(key.0, alt_span, first_info.span);
                    }
                }

                for (key, alt_info) in sorted_bindings(&alt_bound) {
                    if !first_bound.contains_key(&key) {
                        self.emit_or_missing_in_first_error(key.0, alt_info.span, first_span);
                    }
                }
            }
        }

        let mut canonical_locals = Vec::with_capacity(first_sorted.len());
        for (key, info) in first_sorted {
            self.record_revalidated_binding(key, info, bound);
            canonical_locals.push(info.local);
        }
        if is_deferred_or || remapped_any {
            canonical_locals.sort_unstable();
            canonical_locals.dedup();
            self.pkg.pattern_resolutions[pat_id.index()] = Some(ResolvedPattern::Or {
                alts,
                bindings: canonical_locals,
            });
        }
    }

    pub(crate) fn finalize_deferred_pattern_bounds(&mut self) {
        for item in std::mem::take(&mut self.int_lit_pats) {
            let final_ty = self.resolve_ty(item.raw_ty);
            let final_peeled = self.peel_ty(final_ty);
            let span = self.pkg.ast.pattern_span(item.pat_id);
            if !self.validate_int_lit_bound(item.value, final_ty, final_peeled, span) {
                self.pkg.pattern_resolutions[item.pat_id.index()] = None;
            }
        }
        for item in std::mem::take(&mut self.range_pats) {
            let final_ty = self.resolve_ty(item.raw_ty);
            let final_peeled = self.peel_ty(final_ty);
            let lo_ok = self.validate_range_bound(
                item.lo,
                item.lo_is_rune,
                final_ty,
                final_peeled,
                item.lo_span,
            );
            let hi_ok = self.validate_range_bound(
                item.hi,
                item.hi_is_rune,
                final_ty,
                final_peeled,
                item.hi_span,
            );
            if !lo_ok || !hi_ok {
                self.pkg.pattern_resolutions[item.pat_id.index()] = None;
            }
        }
    }

    pub(crate) fn check_alias_pattern_match(
        &mut self,
        pkg_name: Option<Symbol>,
        en: Symbol,
        expected_ty: TyId,
        span: Span,
    ) -> AliasPatternCheck {
        let lp = match pkg_name {
            Some(pn) => {
                if self.has_type_param(pn) {
                    return AliasPatternCheck::UnknownPkg;
                }
                match self.pkg.lookup_import(span.file, pn) {
                    Some(p) => p,
                    None => return AliasPatternCheck::UnknownPkg,
                }
            }
            None => {
                if self.has_type_param(en) {
                    return AliasPatternCheck::NotAnAlias;
                }
                self.cur_pkg()
            }
        };
        let Some(&aid) = self.pkg.alias_by_name.get(&(lp, en)) else {
            return AliasPatternCheck::NotAnAlias;
        };
        self.pkg.demand_item(MacroItemKey::TypeAlias(aid));
        self.pkg
            .check_exported(self.cur_pkg(), lp, en, span, "type alias");
        let alias_def = self.pkg.type_aliases[aid.index()].clone();
        let mut fresh_tvs = Vec::with_capacity(alias_def.type_params.len());
        let mut fresh_args = Vec::with_capacity(alias_def.type_params.len());
        for _ in &alias_def.type_params {
            fresh_tvs.push(self.type_vars.len());
            fresh_args.push(self.fresh_type_var(span));
        }
        let inst_target = if fresh_args.is_empty() {
            alias_def.target
        } else {
            self.sub_ty_checked(alias_def.target, &fresh_args, span)
        };
        if self.unify(expected_ty, inst_target).is_ok() {
            for (tp, &arg_ty) in alias_def.type_params.iter().zip(&fresh_args) {
                for &bound_iid in &tp.bounds {
                    self.pending_bounds.push(PendingBoundCheck {
                        ty: arg_ty,
                        interface: bound_iid,
                        span,
                        defer_if_assoc: false,
                    });
                }
            }
            self.replay_alias_bound_proofs(aid, &fresh_args, span);
            AliasPatternCheck::Matched
        } else {
            for tv_idx in fresh_tvs {
                if self.type_vars[tv_idx].is_none() {
                    self.type_vars[tv_idx] = Some(TyId::ERROR);
                }
            }
            let found_ty = self.resolve_ty(inst_target);
            AliasPatternCheck::Mismatch {
                found_desc: self.pkg.ty_name(found_ty),
            }
        }
    }
}
