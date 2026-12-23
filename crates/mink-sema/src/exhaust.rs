//! Exhaustiveness checking for statement-only `match`.

use mink_ast::{Ast, IdxRange, MatchArmId};
use mink_diagnostics::{Diagnostic, DiagnosticBag};
use mink_span::{Interner, Span};

use crate::{EnumDef, ResolvedPattern, TyId, TyKind, TypeArena};

/// Verifies that `arms` cover every possible value of `scrutinee_ty`.
/// Returns `true` when the `match` is exhaustive (used by definite-return analysis).
#[allow(clippy::too_many_arguments)]
pub fn check_exhaustiveness(
    ast: &Ast,
    scrutinee_ty: TyId,
    match_span: Span,
    arms: IdxRange<MatchArmId>,
    pattern_resolutions: &[Option<ResolvedPattern>],
    types: &TypeArena,
    enums: &[EnumDef],
    interner: &Interner,
    diagnostics: &mut DiagnosticBag,
) -> bool {
    if scrutinee_ty == TyId::ERROR {
        return true;
    }

    let arm_ids = ast.match_arm_slice(arms);
    let mut has_wildcard = false;
    let mut covered_variants: Vec<bool> = match *types.kind(scrutinee_ty) {
        TyKind::Enum(eid, _) => vec![false; enums[eid.index()].variants.len()],
        TyKind::Option(_) | TyKind::Result(_, _) => vec![false; 2],
        _ => Vec::new(),
    };
    let mut covered_true = false;
    let mut covered_false = false;

    for &aid in arm_ids {
        let pat_id = ast.match_arms.pattern()[aid.index()];
        let Some(res) = pattern_resolutions[pat_id.index()].as_ref() else {
            continue;
        };
        match res {
            ResolvedPattern::Wildcard | ResolvedPattern::Binding(_) => {
                has_wildcard = true;
            }
            ResolvedPattern::BoolLit(true) => covered_true = true,
            ResolvedPattern::BoolLit(false) => covered_false = true,
            ResolvedPattern::IntLit(_) => {}
            ResolvedPattern::Variant {
                variant_idx,
                sub_patterns,
            } => {
                // A variant arm fully covers that variant only if all sub-patterns are irrefutable.
                let all_irrefutable = sub_patterns.iter().all(|&sub_id| {
                    matches!(
                        pattern_resolutions[sub_id.index()],
                        Some(ResolvedPattern::Wildcard | ResolvedPattern::Binding(_))
                    )
                });
                if all_irrefutable
                    && let Some(slot) = covered_variants.get_mut(*variant_idx as usize)
                {
                    *slot = true;
                }
            }
        }
    }

    if has_wildcard {
        return true;
    }

    match *types.kind(scrutinee_ty) {
        TyKind::Enum(eid, _) => {
            let def = &enums[eid.index()];
            let enum_name = interner.resolve(def.name);
            let missing: Vec<String> = def
                .variants
                .iter()
                .enumerate()
                .filter(|(i, _)| !covered_variants[*i])
                .map(|(_, v)| format!("{enum_name}.{}", interner.resolve(v.name)))
                .collect();
            if missing.is_empty() {
                true
            } else {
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
                false
            }
        }
        TyKind::Option(_) => {
            let mut missing = Vec::new();
            if !covered_variants[0] {
                missing.push("None");
            }
            if !covered_variants[1] {
                missing.push("Some(_)");
            }
            if missing.is_empty() {
                true
            } else {
                diagnostics.push(
                    Diagnostic::error(format!(
                        "non-exhaustive `match` on `Option`: missing {}",
                        missing.join(", ")
                    ))
                    .with_code("E0248")
                    .with_label(match_span, format!("not covered: {}", missing.join(", "))),
                );
                false
            }
        }
        TyKind::Result(_, _) => {
            let mut missing = Vec::new();
            if !covered_variants[0] {
                missing.push("Ok(_)");
            }
            if !covered_variants[1] {
                missing.push("Err(_)");
            }
            if missing.is_empty() {
                true
            } else {
                diagnostics.push(
                    Diagnostic::error(format!(
                        "non-exhaustive `match` on `Result`: missing {}",
                        missing.join(", ")
                    ))
                    .with_code("E0248")
                    .with_label(match_span, format!("not covered: {}", missing.join(", "))),
                );
                false
            }
        }
        TyKind::Bool => {
            let mut missing = Vec::new();
            if !covered_true {
                missing.push("true");
            }
            if !covered_false {
                missing.push("false");
            }
            if missing.is_empty() {
                true
            } else {
                diagnostics.push(
                    Diagnostic::error(format!(
                        "non-exhaustive `match` on `bool`: missing {}",
                        missing.join(", ")
                    ))
                    .with_code("E0248")
                    .with_label(match_span, format!("not covered: {}", missing.join(", "))),
                );
                false
            }
        }
        _ => {
            diagnostics.push(
                Diagnostic::error("non-exhaustive `match`: wildcard arm `_ => { ... }` required")
                    .with_code("E0248")
                    .with_label(match_span, "missing catch-all arm"),
            );
            false
        }
    }
}
