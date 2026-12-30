//! Function body type checking: local HM/bidirectional inference, generic instantiation,
//! bound checking, interface coercions, cross-package visibility, strings, slices, and maps.

use std::collections::{HashMap, HashSet};

use mink_ast::{
    BinaryOp, ExprId, ExprKind, IdxRange, MatchArmId, PatternId, ReceiverKind, StmtId, StmtKind,
    TypeId, TypeKind, UnaryOp,
};
use mink_diagnostics::{Diagnostic, DiagnosticBag};
use mink_span::{PkgId, Span, Symbol, SyntaxContext};
use mink_types::{
    InterfaceId, LocalId, MacroIntrinsic, OwnerType, StdIntrinsic, Storage, TyId, TyKind,
    TypeParamDef,
    subst::{
        match_impl_target, resolve_assoc_type_checked, resolve_assoc_type_checked_with_impls,
        substitute_self_assoc_and_method_params, substitute_ty_checked,
        substitute_ty_checked_with_impls,
    },
};

use crate::iface::{self, ImplMatch};
use crate::patterns::{DeferredIdentPat, DeferredIntLitPat, DeferredPatCheck, DeferredRangePat};
use crate::{
    BuiltinCall, CaptureInfo, CaptureSource, ConstLookup, ConstValue, EnumInitInfo,
    FieldAccessInfo, FieldIndexCallInfo, FmtArgConv, FmtCallInfo, FmtCallKind, FuncId,
    FuncInstEdge, FuncSig, GlobalId, IndexInstInfo, InterfaceCoercion, LocalInfo, MacroItemKey,
    MethodCallInfo, MethodDispatch, MultiDeclBinding, PackageChecker, ReceiverMode, Resolution,
    TryInfo, TupleIndexInfo, TypeAliasId, TypeScope, ValueIndexExpr, ValueIndexOpKind,
    VariadicCallInfo, check_rune_fits_ty, collect_arrays_in_ty, exhaust,
};

pub(crate) struct PendingBoundCheck {
    pub(crate) ty: TyId,
    pub(crate) interface: InterfaceId,
    pub(crate) span: Span,
    pub(crate) defer_if_assoc: bool,
}

struct DeferredExhaustCheck {
    stmt_id: StmtId,
    scrutinee_ty: TyId,
    match_span: Span,
    arms: IdxRange<MatchArmId>,
    diag_pos: usize,
    seq: usize,
}

struct DeferredReturnCheck {
    body: StmtId,
    return_ty: TyId,
    return_span: Span,
    fn_name: Option<Symbol>,
    diag_pos: usize,
    seq: usize,
}

struct DeferredGuardBudgetCheck {
    pat: PatternId,
    guard_expr: ExprId,
    diag_pos: usize,
    seq: usize,
}

pub(crate) struct LexicalFrameSnapshot {
    pub(crate) func_id: FuncId,
    pub(crate) scopes: Vec<HashMap<(Symbol, SyntaxContext), LocalId>>,
    pub(crate) local_consts: Vec<HashMap<(Symbol, SyntaxContext), (TyId, ConstValue)>>,
    pub(crate) self_local: Option<LocalId>,
    pub(crate) loop_stack: Vec<LoopEntry>,
    pub(crate) return_ty: TyId,
    pub(crate) return_span: Span,
}

pub(crate) struct DeferredMatchArm {
    pub(crate) pat: PatternId,
    pub(crate) guard: Option<ExprId>,
    pub(crate) body: StmtId,
    pub(crate) pat_check: DeferredPatCheck,
    pub(crate) outer_frames: Vec<LexicalFrameSnapshot>,
    pub(crate) cur_frame: LexicalFrameSnapshot,
    pub(crate) diag_pos: usize,
    pub(crate) seq: usize,
}

pub(crate) struct EarlyCheckedArm {
    pub(crate) pat_check: DeferredPatCheck,
    pub(crate) idents: Vec<DeferredIdentPat>,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct LoopEntry {
    label: Option<(Symbol, Span)>,
    ctx: SyntaxContext,
}

type CaptureMapEntry = (u32, LocalId, TyId, (FuncId, LocalId));

struct SavedFrame {
    func_id: FuncId,
    scopes: Vec<HashMap<(Symbol, SyntaxContext), LocalId>>,
    local_consts: Vec<HashMap<(Symbol, SyntaxContext), (TyId, ConstValue)>>,
    self_local: Option<LocalId>,
    locals: Vec<LocalInfo>,
    captures: Vec<CaptureInfo>,
    capture_map: HashMap<(Symbol, SyntaxContext), CaptureMapEntry>,
    loop_stack: Vec<LoopEntry>,
    return_ty: TyId,
    return_span: Span,
}

enum FoundLexical {
    Local(LocalId, TyId),
    Capture {
        cap_ptr_local: LocalId,
        capture_idx: u32,
        ty: TyId,
    },
    LocalConst(TyId, ConstValue),
}

enum AssignTargetKind {
    Blank,
    MapIndex { val_ty: TyId },
    Place { ty: TyId },
    Invalid,
}

pub(crate) fn check_func_body(pkg: &mut PackageChecker<'_>, func: &FuncSig) -> Vec<FuncId> {
    let track_body = !func.type_params.is_empty();
    let prev_body_func = if track_body {
        pkg.active_body_func.replace(func.id)
    } else {
        None
    };
    let checker = FnChecker::new(pkg, func);
    let res = checker.check();
    if track_body {
        pkg.active_body_func = prev_body_func;
    }
    res
}

pub(crate) fn check_global_init(
    pkg: &mut PackageChecker<'_>,
    gid: GlobalId,
) -> (TyId, Vec<FuncId>, Vec<FuncInstEdge>) {
    let global = pkg.globals[gid.index()].clone();
    let has_type_ann = pkg.global_has_type_annotation[gid.index()];
    let dummy_func = FuncSig {
        id: FuncId(u32::MAX),
        pkg: global.pkg,
        decl: global.decl,
        link_name: global.link_name.clone(),
        name: global.name,
        name_span: global.name_span,
        type_params: Vec::new(),
        impl_type_param_count: 0,
        owner_ty: None,
        impl_id: None,
        receiver: ReceiverKind::None,
        params: Vec::new(),
        variadic_elem: None,
        return_ty: TyId::UNIT,
        return_span: global.name_span,
        body: None,
        extern_info: None,
        is_closure: false,
        captures: Vec::new(),
    };
    let mut checker = FnChecker::new(pkg, &dummy_func);

    let raw_ty = if has_type_ann {
        let decl_ty = global.ty;
        if decl_ty == TyId::UNIT {
            checker.pkg.diagnostics.push(
                Diagnostic::error("cannot declare a global variable with void type")
                    .with_code("E0203")
                    .with_label(global.ty_span, "void is not a value type"),
            );
        }
        if let Some(init_expr) = global.init {
            let expected = if decl_ty == TyId::ERROR || decl_ty == TyId::UNIT {
                None
            } else {
                Some(decl_ty)
            };
            let actual = checker.check_expr(init_expr, expected);
            if decl_ty != TyId::ERROR
                && decl_ty != TyId::UNIT
                && let Err((exp, got)) = checker.check_assignable(init_expr, decl_ty, actual)
            {
                let init_span = checker.pkg.ast.expr_span(init_expr);
                let exp_s = checker.pkg.ty_name(exp);
                let got_s = checker.pkg.ty_name(got);
                checker.pkg.diagnostics.push(
                    Diagnostic::error(format!(
                        "mismatched types: expected `{exp_s}`, found `{got_s}`"
                    ))
                    .with_code("E0206")
                    .with_label(init_span, format!("expected `{exp_s}`, found `{got_s}`"))
                    .with_secondary_label(
                        global.ty_span,
                        format!("expected `{exp_s}` due to this"),
                    ),
                );
            }
        } else {
            let vname = checker.pkg.interner.resolve(global.name);
            let decl_span = checker.pkg.ast.decl_span(global.decl);
            checker.pkg.diagnostics.push(
                Diagnostic::error(format!(
                    "global variable `{vname}` must be initialized at declaration"
                ))
                .with_code("E0290")
                .with_label(decl_span, "missing `= <expr>` initializer")
                .with_help("Mink has no zero initialization; use `Option[T]` with `None` if empty"),
            );
        }
        if decl_ty == TyId::UNIT {
            TyId::ERROR
        } else {
            decl_ty
        }
    } else if let Some(init_expr) = global.init {
        let actual = checker.check_expr(init_expr, None);
        let actual_resolved = checker.resolve_ty(actual);
        if actual_resolved == TyId::UNIT {
            let init_span = checker.pkg.ast.expr_span(init_expr);
            checker.pkg.diagnostics.push(
                Diagnostic::error("cannot bind a void expression to a variable")
                    .with_code("E0203")
                    .with_label(init_span, "expression has no value"),
            );
            TyId::ERROR
        } else {
            actual
        }
    } else {
        TyId::ERROR
    };

    let (discovered_funcs, inst_edges) = checker.finalize_common();
    let final_ty = checker.resolve_ty(raw_ty);
    (final_ty, discovered_funcs, inst_edges)
}

pub(crate) struct FnChecker<'a, 'b> {
    pub(crate) pkg: &'a mut PackageChecker<'b>,
    func: &'a FuncSig,
    pub(crate) cur_func_id: FuncId,
    pub(crate) scopes: Vec<HashMap<(Symbol, SyntaxContext), LocalId>>,
    local_consts: Vec<HashMap<(Symbol, SyntaxContext), (TyId, ConstValue)>>,
    self_local: Option<LocalId>,
    pub(crate) locals: Vec<LocalInfo>,
    captures: Vec<CaptureInfo>,
    capture_map: HashMap<(Symbol, SyntaxContext), CaptureMapEntry>,
    outer_frames: Vec<SavedFrame>,
    closure_func_ids: Vec<FuncId>,
    closure_capture_maps: HashMap<FuncId, HashMap<(Symbol, SyntaxContext), CaptureMapEntry>>,
    cur_return_ty: TyId,
    cur_return_span: Span,
    int_vars: Vec<Option<TyId>>,
    int_var_defaults: Vec<TyId>,
    float_vars: Vec<Option<TyId>>,
    pub(crate) type_vars: Vec<Option<TyId>>,
    type_var_spans: Vec<Span>,
    loop_stack: Vec<LoopEntry>,
    touched_exprs: Vec<ExprId>,
    quote_exprs: Vec<ExprId>,
    rune_lit_exprs: Vec<(ExprId, u32)>,
    pub(crate) rune_lit_pats: Vec<(PatternId, u32, TyId)>,
    pub(crate) int_lit_pats: Vec<DeferredIntLitPat>,
    pub(crate) range_pats: Vec<DeferredRangePat>,
    pub(crate) deferred_ident_pats: Vec<DeferredIdentPat>,
    pub(crate) deferred_match_arms: Vec<DeferredMatchArm>,
    pub(crate) early_checked_arms: Vec<EarlyCheckedArm>,
    deferred_guard_budget_checks: Vec<DeferredGuardBudgetCheck>,
    pub(crate) early_provisional_locals: HashSet<(FuncId, LocalId)>,
    pub(crate) early_used_locals: HashSet<(FuncId, LocalId)>,
    pub(crate) active_deferred_diag_pos: Option<usize>,
    pub(crate) pending_spliced_diags: Vec<(usize, usize, Diagnostic)>,
    deferred_exhaust_checks: Vec<DeferredExhaustCheck>,
    deferred_return_checks: Vec<DeferredReturnCheck>,
    next_deferred_seq: usize,
    body_array_checks: Vec<(Option<MacroItemKey>, TyId, Span)>,
    pub(crate) pending_bounds: Vec<PendingBoundCheck>,
    pub(crate) current_span: Span,
    reported_overflow_spans: HashSet<Span>,
    reported_resolve_overflows: HashSet<(TyId, InterfaceId, Symbol)>,
    used_impl_proofs: Vec<(TyId, InterfaceId)>,
}

impl<'a, 'b> FnChecker<'a, 'b> {
    fn new(pkg: &'a mut PackageChecker<'b>, func: &'a FuncSig) -> Self {
        Self {
            pkg,
            func,
            cur_func_id: func.id,
            scopes: vec![HashMap::new()],
            local_consts: vec![HashMap::new()],
            self_local: None,
            locals: Vec::new(),
            captures: Vec::new(),
            capture_map: HashMap::new(),
            outer_frames: Vec::new(),
            closure_func_ids: Vec::new(),
            closure_capture_maps: HashMap::new(),
            cur_return_ty: func.return_ty,
            cur_return_span: func.return_span,
            int_vars: Vec::new(),
            int_var_defaults: Vec::new(),
            float_vars: Vec::new(),
            type_vars: Vec::new(),
            type_var_spans: Vec::new(),
            loop_stack: Vec::new(),
            touched_exprs: Vec::new(),
            quote_exprs: Vec::new(),
            rune_lit_exprs: Vec::new(),
            rune_lit_pats: Vec::new(),
            int_lit_pats: Vec::new(),
            range_pats: Vec::new(),
            deferred_ident_pats: Vec::new(),
            deferred_match_arms: Vec::new(),
            early_checked_arms: Vec::new(),
            deferred_guard_budget_checks: Vec::new(),
            early_provisional_locals: HashSet::new(),
            early_used_locals: HashSet::new(),
            active_deferred_diag_pos: None,
            pending_spliced_diags: Vec::new(),
            deferred_exhaust_checks: Vec::new(),
            deferred_return_checks: Vec::new(),
            next_deferred_seq: 0,
            body_array_checks: Vec::new(),
            pending_bounds: Vec::new(),
            current_span: func.name_span,
            reported_overflow_spans: HashSet::new(),
            reported_resolve_overflows: HashSet::new(),
            used_impl_proofs: Vec::new(),
        }
    }

    /// Compile-time macros are pure and cannot read or mutate package-level `var` globals.
    fn reject_macro_global_access(&mut self, gid: GlobalId, span: Span) -> bool {
        if !self.pkg.macro_mode {
            return false;
        }
        let gname = self
            .pkg
            .interner
            .resolve(self.pkg.globals[gid.index()].name);
        self.pkg.diagnostics.push(
            Diagnostic::error(format!(
                "compile-time macros are pure and cannot access mutable package variable `{gname}`"
            ))
            .with_code("E0419")
            .with_label(span, "mutable package global accessed in macro")
            .with_help("use a `const` instead of `var` for compile-time constants"),
        );
        true
    }

    /// Compile-time macros are pure and cannot call or reference `extern "C"` functions.
    fn reject_macro_extern_access(&mut self, fid: FuncId, span: Span) -> bool {
        if !self.pkg.macro_mode || !self.pkg.functions[fid.index()].is_extern() {
            return false;
        }
        let fname = self
            .pkg
            .interner
            .resolve(self.pkg.functions[fid.index()].name);
        self.pkg.diagnostics.push(
            Diagnostic::error(format!(
                "compile-time macros are pure and cannot call `extern \"C\"` function `{fname}`"
            ))
            .with_code("E0423")
            .with_label(span, "`extern \"C\"` function referenced in macro"),
        );
        true
    }

    #[inline]
    pub(crate) fn cur_pkg(&self) -> PkgId {
        self.func.pkg
    }

    #[inline]
    pub(crate) fn alloc_deferred_seq(&mut self) -> usize {
        let seq = self.next_deferred_seq;
        self.next_deferred_seq += 1;
        seq
    }

    #[inline]
    pub(crate) fn current_deferred_diag_pos(&self) -> usize {
        self.active_deferred_diag_pos
            .unwrap_or_else(|| self.pkg.diagnostics.len())
    }

    fn fn_type_scope(&self) -> TypeScope {
        let assoc_map = self
            .func
            .impl_id
            .map(|iid| self.pkg.impls[iid.index()].assoc_types.clone())
            .unwrap_or_default();
        let impl_interface = self
            .func
            .impl_id
            .map(|iid| self.pkg.impls[iid.index()].interface);
        let local_consts = self.visible_local_consts_map();
        TypeScope {
            pkg: self.cur_pkg(),
            params: self.func.type_params.clone(),
            self_ty: self.func.owner_ty,
            impl_interface,
            assoc_map,
            local_consts,
        }
    }

    pub(crate) fn peel_ty(&mut self, ty: TyId) -> TyId {
        let resolved = self.resolve_ty(ty);
        self.pkg.peel_ty(resolved)
    }

    fn is_int_like(&mut self, ty: TyId) -> bool {
        let p = self.peel_ty(ty);
        self.pkg.types.is_integer(p)
    }

    fn is_float_like(&mut self, ty: TyId) -> bool {
        let p = self.peel_ty(ty);
        self.pkg.types.is_float(p)
    }

    fn is_comparable_array_elem(&mut self, ty: TyId) -> bool {
        let p = self.peel_ty(ty);
        match self.pkg.types.kind(p).clone() {
            TyKind::Bool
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
            | TyKind::Ptr(_)
            | TyKind::Chan(_)
            | TyKind::IntVar(_)
            | TyKind::FloatVar(_)
            | TyKind::Error => true,
            TyKind::Array(elem, _) => self.is_comparable_array_elem(elem),
            _ => false,
        }
    }

    fn check(mut self) -> Vec<FuncId> {
        if let Some(recv_ty) = self.func.receiver_ty(&mut self.pkg.types) {
            let recv_span = match self.func.receiver {
                ReceiverKind::Value(s) | ReceiverKind::Ptr(s) => s,
                ReceiverKind::None => self.func.name_span,
            };
            let lid = self.define_local(self.func.name, recv_ty, recv_span);
            self.self_local = Some(lid);
        }

        let decl_ctx = self.pkg.ast.decl_context(self.func.decl);
        let ast_params = match self.pkg.ast.decl_kind(self.func.decl) {
            mink_ast::DeclKind::Func { params, .. } => self.pkg.ast.param_slice(params),
            _ => &[],
        };
        for (i, &(name, ty, span)) in self.func.params.iter().enumerate() {
            let param_ctx = ast_params
                .get(i)
                .map_or(decl_ctx, |&pid| self.pkg.ast.params.context()[pid.index()]);
            let lid = self.define_local(name, ty, span);
            self.scopes[0].insert((name, param_ctx), lid);
        }

        let Some(body) = self.func.body else {
            return Vec::new();
        };

        self.check_stmt(body);
        if self.func.return_ty != TyId::UNIT && self.func.return_ty != TyId::ERROR {
            let seq = self.next_deferred_seq;
            self.next_deferred_seq += 1;
            self.deferred_return_checks.push(DeferredReturnCheck {
                body,
                return_ty: self.func.return_ty,
                return_span: self.func.return_span,
                fn_name: Some(self.func.name),
                diag_pos: self.pkg.diagnostics.len(),
                seq,
            });
        }

        let (discovered_funcs, inst_edges) = self.finalize_common();
        if !inst_edges.is_empty() {
            self.pkg
                .func_inst_edges
                .entry(self.func.id)
                .or_default()
                .extend(inst_edges);
        }

        self.pkg.func_locals[self.func.id.index()] = self.locals;
        discovered_funcs
    }

    fn finalize_common(&mut self) -> (Vec<FuncId>, Vec<FuncInstEdge>) {
        // Converge deferred ident patterns and deferred match arms across
        // arbitrarily nested numeric-var defaulting rounds: resolve and run
        // arms BEFORE defaulting IntVars/FloatVars so narrowing still works,
        // default any unresolved numeric vars, and loop until every numeric
        // var is defaulted, no deferred match arms remain, and early-checked
        // arms have been re-verified after the final defaulting round.
        loop {
            self.finalize_deferred_ident_patterns_and_arms(false);
            let mut defaulted_any = false;
            for i in 0..self.int_vars.len() {
                if self.int_vars[i].is_none() {
                    self.int_vars[i] = Some(self.int_var_defaults[i]);
                    defaulted_any = true;
                }
            }
            for i in 0..self.float_vars.len() {
                if self.float_vars[i].is_none() {
                    self.float_vars[i] = Some(TyId::F64);
                    defaulted_any = true;
                }
            }
            if !defaulted_any {
                if self.deferred_match_arms.is_empty() {
                    break;
                }
                self.finalize_deferred_ident_patterns_and_arms(true);
            }
        }
        for i in 0..self.type_vars.len() {
            if self.type_vars[i].is_none() {
                let span = self.type_var_spans[i];
                self.pkg.diagnostics.push(
                    Diagnostic::error("cannot infer type")
                        .with_code("E0245")
                        .with_label(span, "type cannot be determined without more context")
                        .with_help(
                            "use this value in a typed return, parameter, or annotated context",
                        ),
                );
                self.type_vars[i] = Some(TyId::ERROR);
            }
        }

        for i in 0..self.locals.len() {
            self.current_span = self.locals[i].span;
            let resolved = self.resolve_ty(self.locals[i].ty);
            self.locals[i].ty = resolved;
        }
        let closures = self.closure_func_ids.clone();
        for cfid in closures {
            let clocals_len = self.pkg.func_locals[cfid.index()].len();
            for j in 0..clocals_len {
                self.current_span = self.pkg.func_locals[cfid.index()][j].span;
                let raw = self.pkg.func_locals[cfid.index()][j].ty;
                let resolved = self.resolve_ty(raw);
                self.pkg.func_locals[cfid.index()][j].ty = resolved;
            }
            let cap_len = self.pkg.functions[cfid.index()].captures.len();
            for j in 0..cap_len {
                self.current_span = self.pkg.functions[cfid.index()].name_span;
                let raw = self.pkg.functions[cfid.index()].captures[j].ty;
                let resolved = self.resolve_ty(raw);
                self.pkg.functions[cfid.index()].captures[j].ty = resolved;
            }
        }

        let mut discovered_funcs = Vec::new();
        let mut used_impls = Vec::new();
        let mut inst_edges = Vec::new();

        for i in 0..self.touched_exprs.len() {
            let eid = self.touched_exprs[i];
            self.current_span = self.pkg.ast.expr_span(eid);
            let resolved = self.resolve_ty(self.pkg.expr_types[eid.index()]);
            self.pkg.expr_types[eid.index()] = resolved;

            if !self.pkg.expr_call_type_args[eid.index()].is_empty() {
                let raw_args = self.pkg.expr_call_type_args[eid.index()].clone();
                let resolved_args: Vec<TyId> =
                    raw_args.into_iter().map(|t| self.resolve_ty(t)).collect();
                self.pkg.expr_call_type_args[eid.index()] = resolved_args;
            }
            if let Some(bc) = self.pkg.expr_builtins[eid.index()] {
                match bc {
                    BuiltinCall::Cast(t) => {
                        let r = self.resolve_ty(t);
                        self.pkg.expr_builtins[eid.index()] = Some(BuiltinCall::Cast(r));
                    }
                    BuiltinCall::IdentityCast(t) => {
                        let r = self.resolve_ty(t);
                        self.pkg.expr_builtins[eid.index()] = Some(BuiltinCall::IdentityCast(r));
                    }
                    _ => {}
                }
            }
            if let Some(mut vinfo) = self.pkg.expr_variadic_calls[eid.index()] {
                vinfo.elem_ty = self.resolve_ty(vinfo.elem_ty);
                self.pkg.expr_variadic_calls[eid.index()] = Some(vinfo);
            }
            if let Some(mut fic) = self.pkg.expr_field_index_calls[eid.index()].clone() {
                fic.field_ty = self.resolve_ty(fic.field_ty);
                fic.index_expr.map_tys(&mut |t| self.resolve_ty(t));
                fic.index_ty = self.resolve_ty(fic.index_ty);
                fic.elem_ty = self.resolve_ty(fic.elem_ty);
                self.pkg.expr_field_index_calls[eid.index()] = Some(fic);
            }
            if let Some(mut idx_inst) = self.pkg.expr_index_insts[eid.index()].clone() {
                idx_inst.index_expr.map_tys(&mut |t| self.resolve_ty(t));
                idx_inst.index_ty = self.resolve_ty(idx_inst.index_ty);
                self.pkg.expr_index_insts[eid.index()] = Some(idx_inst);
            }
            if let Some(mut coercion) = self.pkg.expr_interface_coercions[eid.index()] {
                match &mut coercion {
                    InterfaceCoercion::Box {
                        interface,
                        concrete_ty,
                        ..
                    } => {
                        let iface = *interface;
                        self.pkg.demand_item(MacroItemKey::Interface(iface));
                        *concrete_ty = self.resolve_ty(*concrete_ty);
                        let cty = *concrete_ty;
                        self.pkg.demand_ty_in_scope(cty, &self.func.type_params);
                        let _ = self.pkg.collect_interface_impl_proof(
                            cty,
                            iface,
                            &self.func.type_params,
                            &mut used_impls,
                        );
                        let all_supers = self.pkg.interfaces[iface.index()]
                            .all_super_interfaces
                            .clone();
                        for sup in all_supers {
                            self.pkg.demand_item(MacroItemKey::Interface(sup));
                            let _ = self.pkg.collect_interface_impl_proof(
                                cty,
                                sup,
                                &self.func.type_params,
                                &mut used_impls,
                            );
                        }
                        inst_edges.push(FuncInstEdge::InterfaceCoercion {
                            concrete_ty: cty,
                            interface: iface,
                        });
                    }
                    InterfaceCoercion::Upcast {
                        from_interface,
                        to_interface,
                        ..
                    } => {
                        self.pkg
                            .demand_item(MacroItemKey::Interface(*from_interface));
                        self.pkg.demand_item(MacroItemKey::Interface(*to_interface));
                    }
                }
                self.pkg.expr_interface_coercions[eid.index()] = Some(coercion);
            }
            if let Some(Resolution::Func(fid)) = self.pkg.expr_resolutions[eid.index()] {
                discovered_funcs.push(fid);
                if self.pkg.expr_enum_inits[eid.index()].is_none()
                    && self.pkg.expr_builtins[eid.index()].is_none()
                {
                    let raw_targs = self.pkg.expr_call_type_args[eid.index()].clone();
                    if raw_targs.len() == self.pkg.functions[fid.index()].type_params.len()
                        && (self.pkg.demand_driven || !raw_targs.is_empty())
                    {
                        inst_edges.push(FuncInstEdge::Direct {
                            callee: fid,
                            raw_targs,
                        });
                    }
                }
            }
            if let Some(mc) = self.pkg.expr_method_calls[eid.index()] {
                match mc.dispatch {
                    MethodDispatch::Direct(fid) => {
                        discovered_funcs.push(fid);
                        let raw_targs = self.pkg.expr_call_type_args[eid.index()].clone();
                        if raw_targs.len() == self.pkg.functions[fid.index()].type_params.len()
                            && (self.pkg.demand_driven || !raw_targs.is_empty())
                        {
                            inst_edges.push(FuncInstEdge::Direct {
                                callee: fid,
                                raw_targs,
                            });
                        }
                    }
                    MethodDispatch::InterfaceBound {
                        param_ty,
                        interface,
                        method_idx,
                    } => {
                        let resolved_param = self.resolve_ty(param_ty);
                        let raw_method_targs = self.pkg.expr_call_type_args[eid.index()].clone();
                        inst_edges.push(FuncInstEdge::InterfaceBound {
                            param_ty: resolved_param,
                            interface,
                            method_idx: method_idx as usize,
                            raw_method_targs,
                        });
                    }
                    MethodDispatch::Dynamic {
                        interface,
                        upcast_from,
                        ..
                    } => {
                        self.pkg.demand_item(MacroItemKey::Interface(interface));
                        if let Some(src_iface) = upcast_from {
                            self.pkg.demand_item(MacroItemKey::Interface(src_iface));
                        }
                    }
                }
            }
            if let Some(fmt_info) = self.pkg.expr_fmt_calls[eid.index()].clone() {
                for conv in fmt_info.arg_convs {
                    match conv {
                        FmtArgConv::StringerDirect {
                            func, type_args, ..
                        } => {
                            discovered_funcs.push(func);
                            let resolved_targs: Vec<TyId> =
                                type_args.into_iter().map(|t| self.resolve_ty(t)).collect();
                            if resolved_targs.len()
                                == self.pkg.functions[func.index()].type_params.len()
                                && (self.pkg.demand_driven || !resolved_targs.is_empty())
                            {
                                inst_edges.push(FuncInstEdge::Direct {
                                    callee: func,
                                    raw_targs: resolved_targs,
                                });
                            }
                        }
                        FmtArgConv::StringerBound {
                            param_ty,
                            interface,
                            ..
                        } => {
                            let resolved_param = self.resolve_ty(param_ty);
                            inst_edges.push(FuncInstEdge::InterfaceBound {
                                param_ty: resolved_param,
                                interface,
                                method_idx: 0,
                                raw_method_targs: Vec::new(),
                            });
                        }
                        FmtArgConv::StringerDynamic {
                            src_interface,
                            interface,
                            ..
                        } if self.pkg.demand_driven => {
                            self.pkg.demand_item(MacroItemKey::Interface(src_interface));
                            self.pkg.demand_item(MacroItemKey::Interface(interface));
                        }
                        _ => {}
                    }
                }
            }
        }

        for qid in std::mem::take(&mut self.quote_exprs) {
            let mink_ast::ExprKind::Quote { parts, .. } = self.pkg.ast.expr_kind(qid) else {
                continue;
            };
            let part_ids = self.pkg.ast.quote_part_slice(parts);
            let mut convs = Vec::new();
            for &pid in part_ids {
                let mink_ast::QuotePartKind::Unquote(uexpr) = self.pkg.ast.quote_part_kind(pid)
                else {
                    continue;
                };
                let final_ty = self.pkg.expr_types[uexpr.index()];
                let peeled = self.peel_ty(final_ty);
                let peeled_kind = self.pkg.types.kind(peeled).clone();
                let conv = match peeled_kind {
                    TyKind::Ast => crate::QuoteSpliceConv::Ast,
                    TyKind::Slice(elem) if self.peel_ty(elem) == TyId::AST => {
                        crate::QuoteSpliceConv::AstSlice
                    }
                    TyKind::String => crate::QuoteSpliceConv::String,
                    TyKind::Bool => crate::QuoteSpliceConv::Bool,
                    TyKind::Int | TyKind::I8 | TyKind::I16 | TyKind::I32 | TyKind::I64 => {
                        crate::QuoteSpliceConv::SignedInt
                    }
                    TyKind::Uint | TyKind::U8 | TyKind::U16 | TyKind::U32 | TyKind::U64 => {
                        crate::QuoteSpliceConv::UnsignedInt
                    }
                    TyKind::F32 | TyKind::F64 => crate::QuoteSpliceConv::Float,
                    TyKind::Error => crate::QuoteSpliceConv::String,
                    _ => {
                        let uspan = self.pkg.ast.expr_span(uexpr);
                        let ts = self.pkg.ty_name(final_ty);
                        self.pkg.diagnostics.push(
                            Diagnostic::error(format!(
                                "cannot unquote value of type `{ts}` inside `quote` block"
                            ))
                            .with_code("E0278")
                            .with_label(
                                uspan,
                                "unquote supports `Ast`, `[]Ast`, `string`, `bool`, integer, and float values",
                            ),
                        );
                        crate::QuoteSpliceConv::String
                    }
                };
                convs.push(conv);
            }
            self.pkg.expr_quote_splices[qid.index()] = Some(convs);
        }

        for (eid, cp) in std::mem::take(&mut self.rune_lit_exprs) {
            let final_ty = self.pkg.expr_types[eid.index()];
            let final_peeled = self.peel_ty(final_ty);
            if let Err(max) = check_rune_fits_ty(&self.pkg.types, cp, final_peeled) {
                let span = self.pkg.ast.expr_span(eid);
                self.pkg.emit_rune_overflow(cp, final_ty, max, span);
            }
        }
        for (pat_id, cp, raw_ty) in std::mem::take(&mut self.rune_lit_pats) {
            let final_ty = self.resolve_ty(raw_ty);
            let final_peeled = self.peel_ty(final_ty);
            if let Err(max) = check_rune_fits_ty(&self.pkg.types, cp, final_peeled) {
                let span = self.pkg.ast.pattern_span(pat_id);
                self.pkg.emit_rune_overflow(cp, final_ty, max, span);
            }
        }
        self.finalize_deferred_pattern_bounds();
        self.finalize_deferred_guard_budgets();
        self.finalize_deferred_exhaust_and_returns();
        for (item_key, raw_arr_ty, span) in std::mem::take(&mut self.body_array_checks) {
            let resolved = self.resolve_ty(raw_arr_ty);
            self.pkg.array_type_checks.push(crate::ArrayTypeCheck {
                item_key,
                ty: resolved,
                span,
                trial_id: 0,
            });
        }

        let pending = std::mem::take(&mut self.pending_bounds);
        for check in pending {
            self.current_span = check.span;
            self.pkg
                .demand_item(MacroItemKey::Interface(check.interface));
            let resolved = self.resolve_ty(check.ty);
            if resolved == TyId::ERROR {
                continue;
            }
            if check.defer_if_assoc
                && !self.func.type_params.is_empty()
                && iface::ty_contains_any_assoc(&self.pkg.types, resolved)
            {
                self.pkg.saw_assoc_type_bound = true;
                self.pkg
                    .func_bound_checks
                    .entry(self.func.id)
                    .or_default()
                    .push((resolved, check.interface, check.span));
                continue;
            }
            match self.pkg.collect_interface_impl_proof(
                resolved,
                check.interface,
                &self.func.type_params,
                &mut used_impls,
            ) {
                None => {
                    let ty_s = self.pkg.ty_name(resolved);
                    let iface_s = self
                        .pkg
                        .interner
                        .resolve(self.pkg.interfaces[check.interface.index()].name);
                    self.pkg.diagnostics.push(
                        Diagnostic::error(format!(
                            "type `{ty_s}` does not implement interface `{iface_s}`"
                        ))
                        .with_code("E0256")
                        .with_label(
                            check.span,
                            format!("required by interface bound `{iface_s}`"),
                        )
                        .with_help(format!(
                            "implement `{iface_s}` with `impl {iface_s} for {ty_s} {{ ... }}`"
                        )),
                    );
                }
                Some(ImplMatch::Impl { .. }) => {
                    if !matches!(self.pkg.types.kind(resolved), TyKind::Param(_, _)) {
                        let mut all_ifaces = vec![check.interface];
                        all_ifaces.extend(
                            self.pkg.interfaces[check.interface.index()]
                                .all_super_interfaces
                                .iter()
                                .copied(),
                        );
                        for target_iface in all_ifaces {
                            let assoc_names: Vec<Symbol> = self.pkg.interfaces
                                [target_iface.index()]
                            .assoc_types
                            .iter()
                            .map(|a| a.name)
                            .collect();
                            for aname in assoc_names {
                                let mut subst_used = Vec::new();
                                let (resolved_assoc, overflowed) = if self.pkg.demand_driven {
                                    resolve_assoc_type_checked_with_impls(
                                        &mut self.pkg.types,
                                        resolved,
                                        target_iface,
                                        aname,
                                        &self.pkg.impls,
                                        &mut subst_used,
                                    )
                                } else {
                                    resolve_assoc_type_checked(
                                        &mut self.pkg.types,
                                        resolved,
                                        target_iface,
                                        aname,
                                        &self.pkg.impls,
                                    )
                                };
                                for u in subst_used {
                                    self.pkg.demand_item(MacroItemKey::Impl(u));
                                }
                                if overflowed {
                                    self.report_assoc_overflow(check.span);
                                } else if let Some(aty) = resolved_assoc
                                    && aty != TyId::ERROR
                                {
                                    if self.func.type_params.is_empty()
                                        && !self.pkg.types.contains_param(aty)
                                    {
                                        self.pkg.checked_bound_assoc_tys.push((aty, check.span));
                                    } else if !self.func.type_params.is_empty() {
                                        self.pkg
                                            .func_body_tys
                                            .entry(self.func.id)
                                            .or_default()
                                            .push(aty);
                                    }
                                }
                            }
                        }
                    }
                    if self.func.type_params.is_empty() && !self.pkg.types.contains_param(resolved)
                    {
                        self.pkg
                            .concrete_type_bound_proofs
                            .push(crate::ConcreteTypeBoundProof {
                                item_key: self.pkg.active_macro_item,
                                ty: resolved,
                                iface: check.interface,
                                span: check.span,
                                trial_id: 0,
                            });
                    } else if !self.func.type_params.is_empty() {
                        self.pkg
                            .func_bound_checks
                            .entry(self.func.id)
                            .or_default()
                            .push((resolved, check.interface, check.span));
                    }
                }
                Some(ImplMatch::ParamBound) => {
                    if !self.func.type_params.is_empty() {
                        self.pkg
                            .func_bound_checks
                            .entry(self.func.id)
                            .or_default()
                            .push((resolved, check.interface, check.span));
                    }
                }
            }
        }

        let used_proofs = std::mem::take(&mut self.used_impl_proofs);
        for (raw_ty, iid) in used_proofs {
            self.current_span = self.func.name_span;
            let resolved = self.resolve_ty(raw_ty);
            if resolved != TyId::ERROR {
                let _ = self.pkg.collect_interface_impl_proof(
                    resolved,
                    iid,
                    &self.func.type_params,
                    &mut used_impls,
                );
                if self.func.type_params.is_empty() && !self.pkg.types.contains_param(resolved) {
                    self.pkg
                        .concrete_type_bound_proofs
                        .push(crate::ConcreteTypeBoundProof {
                            item_key: self.pkg.active_macro_item,
                            ty: resolved,
                            iface: iid,
                            span: self.func.name_span,
                            trial_id: 0,
                        });
                } else if !self.func.type_params.is_empty() {
                    self.pkg
                        .func_bound_checks
                        .entry(self.func.id)
                        .or_default()
                        .push((resolved, iid, self.func.name_span));
                }
            }
        }

        for impl_id in used_impls {
            self.pkg.demand_item(MacroItemKey::Impl(impl_id));
            let iface_id = self.pkg.impls[impl_id.index()].interface;
            let method_count = self.pkg.impls[impl_id.index()].method_funcs.len();
            for m_idx in 0..method_count {
                let fid = self.pkg.impls[impl_id.index()].method_funcs[m_idx];
                let is_default = self.pkg.impls[impl_id.index()]
                    .method_is_default
                    .get(m_idx)
                    .copied()
                    .unwrap_or(false);
                let expected_name = self.pkg.interfaces[iface_id.index()]
                    .methods
                    .get(m_idx)
                    .map(|m| m.name);
                if fid.index() < self.pkg.functions.len()
                    && expected_name.is_some_and(|n| self.pkg.functions[fid.index()].name == n)
                    && (is_default || self.pkg.functions[fid.index()].impl_id == Some(impl_id))
                {
                    self.pkg.demand_item(MacroItemKey::Func(fid));
                    discovered_funcs.push(fid);
                }
            }
        }

        let record_body_tys = !self.func.type_params.is_empty();
        if self.pkg.demand_driven || record_body_tys {
            let mut body_ty_set: HashSet<TyId> = HashSet::new();
            let mut body_tys: Vec<TyId> = Vec::new();
            let mut record_ty = |pkg: &PackageChecker<'_>, ty: TyId| {
                if record_body_tys
                    && ty != TyId::ERROR
                    && pkg.types.contains_param(ty)
                    && body_ty_set.insert(ty)
                {
                    body_tys.push(ty);
                }
            };

            for l in &self.locals {
                if self.pkg.demand_driven {
                    self.pkg.demand_ty_in_scope(l.ty, &self.func.type_params);
                }
                record_ty(self.pkg, l.ty);
            }
            for &cfid in &self.closure_func_ids {
                let clocals: Vec<TyId> = self.pkg.func_locals[cfid.index()]
                    .iter()
                    .map(|l| l.ty)
                    .collect();
                let ccaps: Vec<TyId> = self.pkg.functions[cfid.index()]
                    .captures
                    .iter()
                    .map(|c| c.ty)
                    .collect();
                let cret = self.pkg.functions[cfid.index()].return_ty;
                for ty in clocals {
                    if self.pkg.demand_driven {
                        self.pkg.demand_ty_in_scope(ty, &self.func.type_params);
                    }
                    record_ty(self.pkg, ty);
                }
                for ty in ccaps {
                    if self.pkg.demand_driven {
                        self.pkg.demand_ty_in_scope(ty, &self.func.type_params);
                    }
                    record_ty(self.pkg, ty);
                }
                if self.pkg.demand_driven {
                    self.pkg.demand_ty_in_scope(cret, &self.func.type_params);
                }
                record_ty(self.pkg, cret);
            }
            for &eid in &self.touched_exprs {
                let ety = self.pkg.expr_types[eid.index()];
                if self.pkg.demand_driven {
                    self.pkg.demand_ty_in_scope(ety, &self.func.type_params);
                }
                record_ty(self.pkg, ety);
                if !self.pkg.expr_call_type_args[eid.index()].is_empty() {
                    let args = self.pkg.expr_call_type_args[eid.index()].clone();
                    for a in args {
                        if self.pkg.demand_driven {
                            self.pkg.demand_ty_in_scope(a, &self.func.type_params);
                        }
                        record_ty(self.pkg, a);
                    }
                }
                if let Some(vinfo) = self.pkg.expr_variadic_calls[eid.index()] {
                    if self.pkg.demand_driven {
                        self.pkg
                            .demand_ty_in_scope(vinfo.elem_ty, &self.func.type_params);
                    }
                    record_ty(self.pkg, vinfo.elem_ty);
                }
                if let Some(fic) = self.pkg.expr_field_index_calls[eid.index()].clone() {
                    let mut all_tys = vec![fic.field_ty, fic.index_ty, fic.elem_ty];
                    fic.index_expr.visit_tys(&mut |t| all_tys.push(t));
                    for t in all_tys {
                        if self.pkg.demand_driven {
                            self.pkg.demand_ty_in_scope(t, &self.func.type_params);
                        }
                        record_ty(self.pkg, t);
                    }
                }
                if let Some(idx_inst) = self.pkg.expr_index_insts[eid.index()].clone() {
                    let mut all_tys = vec![idx_inst.index_ty];
                    idx_inst.index_expr.visit_tys(&mut |t| all_tys.push(t));
                    for t in all_tys {
                        if self.pkg.demand_driven {
                            self.pkg.demand_ty_in_scope(t, &self.func.type_params);
                        }
                        record_ty(self.pkg, t);
                    }
                }
            }
            if record_body_tys && !body_tys.is_empty() {
                let entry = self.pkg.func_body_tys.entry(self.func.id).or_default();
                for ty in body_tys {
                    if !entry.contains(&ty) {
                        entry.push(ty);
                    }
                }
            }
        }
        (discovered_funcs, inst_edges)
    }

    pub(crate) fn define_local(&mut self, name: Symbol, ty: TyId, span: Span) -> LocalId {
        let id = LocalId(self.locals.len() as u32);
        self.locals.push(LocalInfo {
            id,
            name,
            ty,
            span,
            storage: Storage::Register,
            addr_taken: false,
        });
        id
    }

    fn lookup_local(&self, name: Symbol, ctx: SyntaxContext) -> Option<LocalId> {
        for scope in self.scopes.iter().rev() {
            if let Some(&id) = scope.get(&(name, ctx)) {
                return Some(id);
            }
        }
        None
    }

    /// Read-only check whether `name` resolves to any in-scope value binding (local, capture,
    /// enclosing closure local, or local `const`) without mutating closure capture lists.
    fn has_value_binding(&self, name: Symbol, ctx: SyntaxContext) -> bool {
        if self.lookup_local(name, ctx).is_some()
            || self.capture_map.contains_key(&(name, ctx))
            || self.lookup_local_const(name, ctx).is_some()
        {
            return true;
        }
        for frame in self.outer_frames.iter().rev() {
            if frame
                .scopes
                .iter()
                .rev()
                .any(|sc| sc.contains_key(&(name, ctx)))
                || frame.capture_map.contains_key(&(name, ctx))
            {
                return true;
            }
        }
        false
    }

    #[inline]
    pub(crate) fn has_type_param(&self, name: Symbol) -> bool {
        self.func.type_params.iter().any(|p| p.name == name)
    }

    fn is_pkg_const_ident(&mut self, expr: ExprId) -> bool {
        let pkg = self.cur_pkg();
        matches!(
            self.pkg.ast.expr_kind(expr),
            ExprKind::Ident(sym)
                if !self.has_value_binding(sym, self.pkg.ast.expr_context(expr))
                    && !self.has_type_param(sym)
                    && !matches!(
                        self.pkg.lookup_or_eval_const(pkg, sym, None),
                        ConstLookup::NotFound
                    )
        )
    }

    fn lookup_local_const(&self, name: Symbol, ctx: SyntaxContext) -> Option<(TyId, ConstValue)> {
        for map in self.local_consts.iter().rev() {
            if let Some(found) = map.get(&(name, ctx)) {
                return Some(found.clone());
            }
        }
        for frame in self.outer_frames.iter().rev() {
            for map in frame.local_consts.iter().rev() {
                if let Some(found) = map.get(&(name, ctx)) {
                    return Some(found.clone());
                }
            }
        }
        None
    }

    fn visible_local_consts_map(&self) -> HashMap<(Symbol, SyntaxContext), crate::LocalConstEntry> {
        let mut out = HashMap::new();
        for frame in &self.outer_frames {
            debug_assert_eq!(frame.scopes.len(), frame.local_consts.len());
            for (sc, lc) in frame.scopes.iter().zip(&frame.local_consts) {
                for (&k, v) in lc {
                    out.insert(k, crate::LocalConstEntry::Const(v.0, v.1.clone()));
                }
                for &k in sc.keys() {
                    out.insert(k, crate::LocalConstEntry::ShadowedByVar);
                }
            }
        }
        debug_assert_eq!(self.scopes.len(), self.local_consts.len());
        for (sc, lc) in self.scopes.iter().zip(&self.local_consts) {
            for (&k, v) in lc {
                out.insert(k, crate::LocalConstEntry::Const(v.0, v.1.clone()));
            }
            for &k in sc.keys() {
                out.insert(k, crate::LocalConstEntry::ShadowedByVar);
            }
        }
        out
    }

    fn lookup_local_or_const(
        &mut self,
        name: Symbol,
        ctx: SyntaxContext,
        span: Span,
    ) -> Option<FoundLexical> {
        debug_assert_eq!(self.scopes.len(), self.local_consts.len());
        for (sc, lc) in self.scopes.iter().zip(&self.local_consts).rev() {
            if let Some(&lid) = sc.get(&(name, ctx)) {
                if !self.early_provisional_locals.is_empty()
                    && self
                        .early_provisional_locals
                        .contains(&(self.cur_func_id, lid))
                {
                    self.early_used_locals.insert((self.cur_func_id, lid));
                }
                let ty = self.resolve_ty(self.locals[lid.index()].ty);
                return Some(FoundLexical::Local(lid, ty));
            }
            if let Some((cty, cval)) = lc.get(&(name, ctx)) {
                return Some(FoundLexical::LocalConst(*cty, cval.clone()));
            }
        }
        if let Some(&(cap_idx, cap_ptr_local, ty, origin)) = self.capture_map.get(&(name, ctx)) {
            if !self.early_provisional_locals.is_empty()
                && self.early_provisional_locals.contains(&origin)
            {
                self.early_used_locals.insert(origin);
            }
            let rty = self.resolve_ty(ty);
            return Some(FoundLexical::Capture {
                cap_ptr_local,
                capture_idx: cap_idx,
                ty: rty,
            });
        }
        // Search enclosing function/closure frames for lexical local, local const, or capture.
        let mut found_owner: Option<(usize, CaptureSource, TyId, (FuncId, LocalId))> = None;
        for f_idx in (0..self.outer_frames.len()).rev() {
            let frame = &self.outer_frames[f_idx];
            debug_assert_eq!(frame.scopes.len(), frame.local_consts.len());
            for (sc, lc) in frame.scopes.iter().zip(&frame.local_consts).rev() {
                if let Some(&lid) = sc.get(&(name, ctx)) {
                    let ty = frame.locals[lid.index()].ty;
                    found_owner =
                        Some((f_idx, CaptureSource::Local(lid), ty, (frame.func_id, lid)));
                    break;
                }
                if let Some((cty, cval)) = lc.get(&(name, ctx)) {
                    return Some(FoundLexical::LocalConst(*cty, cval.clone()));
                }
            }
            if found_owner.is_some() {
                break;
            }
            if let Some(&(cidx, _, ty, origin)) = frame.capture_map.get(&(name, ctx)) {
                found_owner = Some((f_idx, CaptureSource::OuterCapture(cidx), ty, origin));
                break;
            }
        }
        let (owner_idx, mut cur_source, raw_ty, origin) = found_owner?;
        let ty = self.resolve_ty(raw_ty);
        let ptr_ty = self.pkg.types.ptr(ty);

        // Thread capture through any intermediate enclosing closures between `owner_idx` and `self`.
        for mid_idx in (owner_idx + 1)..self.outer_frames.len() {
            let frame = &mut self.outer_frames[mid_idx];
            let next_idx =
                if let Some(&(existing_idx, _, _, _)) = frame.capture_map.get(&(name, ctx)) {
                    existing_idx
                } else {
                    let cap_local = LocalId(frame.locals.len() as u32);
                    frame.locals.push(LocalInfo {
                        id: cap_local,
                        name,
                        ty: ptr_ty,
                        span,
                        storage: Storage::Register,
                        addr_taken: false,
                    });
                    let cidx = frame.captures.len() as u32;
                    frame.captures.push(CaptureInfo {
                        source: cur_source,
                        ty,
                        local_in_closure: cap_local,
                        by_val: false,
                    });
                    frame
                        .capture_map
                        .insert((name, ctx), (cidx, cap_local, ty, origin));
                    cidx
                };
            cur_source = CaptureSource::OuterCapture(next_idx);
        }

        // Finally capture into the current (innermost) closure frame.
        let cap_ptr_local = self.define_local(name, ptr_ty, span);
        let capture_idx = self.captures.len() as u32;
        self.captures.push(CaptureInfo {
            source: cur_source,
            ty,
            local_in_closure: cap_ptr_local,
            by_val: false,
        });
        self.capture_map
            .insert((name, ctx), (capture_idx, cap_ptr_local, ty, origin));
        if !self.early_provisional_locals.is_empty()
            && self.early_provisional_locals.contains(&origin)
        {
            self.early_used_locals.insert(origin);
        }
        Some(FoundLexical::Capture {
            cap_ptr_local,
            capture_idx,
            ty,
        })
    }

    fn snapshot_lexical_frames(&self) -> (Vec<LexicalFrameSnapshot>, LexicalFrameSnapshot) {
        let outer = self
            .outer_frames
            .iter()
            .map(|f| LexicalFrameSnapshot {
                func_id: f.func_id,
                scopes: f.scopes.clone(),
                local_consts: f.local_consts.clone(),
                self_local: f.self_local,
                loop_stack: f.loop_stack.clone(),
                return_ty: f.return_ty,
                return_span: f.return_span,
            })
            .collect();
        let cur = LexicalFrameSnapshot {
            func_id: self.cur_func_id,
            scopes: self.scopes.clone(),
            local_consts: self.local_consts.clone(),
            self_local: self.self_local,
            loop_stack: self.loop_stack.clone(),
            return_ty: self.cur_return_ty,
            return_span: self.cur_return_span,
        };
        (outer, cur)
    }

    pub(crate) fn park_top_frame(&mut self) -> LexicalFrameSnapshot {
        let fid = self.cur_func_id;
        self.pkg.func_locals[fid.index()] = std::mem::take(&mut self.locals);
        self.pkg.functions[fid.index()].captures = std::mem::take(&mut self.captures);
        self.closure_capture_maps
            .insert(fid, std::mem::take(&mut self.capture_map));
        LexicalFrameSnapshot {
            func_id: fid,
            scopes: std::mem::take(&mut self.scopes),
            local_consts: std::mem::take(&mut self.local_consts),
            self_local: self.self_local.take(),
            loop_stack: std::mem::take(&mut self.loop_stack),
            return_ty: self.cur_return_ty,
            return_span: self.cur_return_span,
        }
    }

    pub(crate) fn unpark_top_frame(&mut self, top: LexicalFrameSnapshot) {
        let fid = top.func_id;
        self.cur_func_id = fid;
        self.scopes = top.scopes;
        self.local_consts = top.local_consts;
        self.self_local = top.self_local;
        self.loop_stack = top.loop_stack;
        self.cur_return_ty = top.return_ty;
        self.cur_return_span = top.return_span;
        self.locals = std::mem::take(&mut self.pkg.func_locals[fid.index()]);
        self.captures = std::mem::take(&mut self.pkg.functions[fid.index()].captures);
        self.capture_map = self.closure_capture_maps.remove(&fid).unwrap_or_default();
        self.outer_frames.clear();
    }

    pub(crate) fn set_local_ty(&mut self, func_id: FuncId, local: LocalId, ty: TyId) {
        if self.cur_func_id == func_id && local.index() < self.locals.len() {
            self.locals[local.index()].ty = ty;
        } else if let Some(frame) = self.outer_frames.iter_mut().find(|f| f.func_id == func_id)
            && local.index() < frame.locals.len()
        {
            frame.locals[local.index()].ty = ty;
        } else if local.index() < self.pkg.func_locals[func_id.index()].len() {
            self.pkg.func_locals[func_id.index()][local.index()].ty = ty;
        }
    }

    pub(crate) fn purge_rewritten_early_local(&mut self, func_id: FuncId, local: LocalId) {
        for arm in &mut self.deferred_match_arms {
            if arm.cur_frame.func_id == func_id {
                for scope in &mut arm.cur_frame.scopes {
                    scope.retain(|_, &mut lid| lid != local);
                }
            }
            for frame in &mut arm.outer_frames {
                if frame.func_id == func_id {
                    for scope in &mut frame.scopes {
                        scope.retain(|_, &mut lid| lid != local);
                    }
                }
            }
        }
        if self.cur_func_id == func_id {
            for scope in &mut self.scopes {
                scope.retain(|_, &mut lid| lid != local);
            }
        }
        for frame in &mut self.outer_frames {
            if frame.func_id == func_id {
                for scope in &mut frame.scopes {
                    scope.retain(|_, &mut lid| lid != local);
                }
            }
        }
        self.early_provisional_locals.remove(&(func_id, local));
    }

    pub(crate) fn has_unresolved_num_var(&self) -> bool {
        self.int_vars.iter().any(Option::is_none) || self.float_vars.iter().any(Option::is_none)
    }

    pub(crate) fn unresolved_infer_var_count(&self) -> usize {
        self.type_vars.iter().filter(|v| v.is_none()).count()
            + self.int_vars.iter().filter(|v| v.is_none()).count()
            + self.float_vars.iter().filter(|v| v.is_none()).count()
    }

    pub(crate) fn check_match_guard(&mut self, pat: PatternId, guard_expr: ExprId) {
        let guard_ty = self.check_expr(guard_expr, Some(TyId::BOOL));
        let guard_p = self.peel_ty(guard_ty);
        if guard_p != TyId::BOOL && guard_p != TyId::ERROR {
            let span = self.pkg.ast.expr_span(guard_expr);
            let got_s = self.pkg.ty_name(guard_ty);
            self.pkg.diagnostics.push(
                Diagnostic::error(format!(
                    "`match` guard condition must be `bool`, found `{got_s}`"
                ))
                .with_code("E0207")
                .with_label(span, format!("expected `bool`, found `{got_s}`")),
            );
        }
        let seq = self.alloc_deferred_seq();
        let diag_pos = self.current_deferred_diag_pos();
        self.deferred_guard_budget_checks
            .push(DeferredGuardBudgetCheck {
                pat,
                guard_expr,
                diag_pos,
                seq,
            });
    }

    /// Mounts a deferred match arm's full lexical/closure frame stack using live per-function
    /// `locals`/`captures`/`capture_map`, revalidates its finalized pattern, binds only surviving
    /// bindings into a fresh arm scope, typechecks its guard and body, splices any diagnostics at
    /// `(arm.diag_pos, arm.seq)`, and writes live per-function state back cleanly.
    pub(crate) fn execute_deferred_arm(&mut self, arm: DeferredMatchArm) -> DeferredPatCheck {
        let DeferredMatchArm {
            pat,
            guard,
            body,
            pat_check,
            outer_frames,
            cur_frame,
            diag_pos,
            seq,
        } = arm;

        debug_assert!(self.outer_frames.is_empty());
        for snap in outer_frames {
            let fid = snap.func_id;
            let locals = std::mem::take(&mut self.pkg.func_locals[fid.index()]);
            let captures = std::mem::take(&mut self.pkg.functions[fid.index()].captures);
            let capture_map = self.closure_capture_maps.remove(&fid).unwrap_or_default();
            self.outer_frames.push(SavedFrame {
                func_id: fid,
                scopes: snap.scopes,
                local_consts: snap.local_consts,
                self_local: snap.self_local,
                locals,
                captures,
                capture_map,
                loop_stack: snap.loop_stack,
                return_ty: snap.return_ty,
                return_span: snap.return_span,
            });
        }

        let cur_fid = cur_frame.func_id;
        self.cur_func_id = cur_fid;
        self.scopes = cur_frame.scopes;
        self.local_consts = cur_frame.local_consts;
        self.self_local = cur_frame.self_local;
        self.loop_stack = cur_frame.loop_stack;
        self.cur_return_ty = cur_frame.return_ty;
        self.cur_return_span = cur_frame.return_span;
        self.locals = std::mem::take(&mut self.pkg.func_locals[cur_fid.index()]);
        self.captures = std::mem::take(&mut self.pkg.functions[cur_fid.index()].captures);
        self.capture_map = self
            .closure_capture_maps
            .remove(&cur_fid)
            .unwrap_or_default();

        let prev_diag_pos = self.active_deferred_diag_pos.replace(diag_pos);
        let diag_before = self.pkg.diagnostics.len();

        let arm_scope = self.revalidate_and_collect_arm_scope(pat, &pat_check);
        self.scopes.push(arm_scope);
        self.local_consts.push(HashMap::new());
        if let Some(guard_expr) = guard {
            self.check_match_guard(pat, guard_expr);
        }
        let _ = self.check_stmt(body);
        self.local_consts.pop();
        self.scopes.pop();

        for diag in self.pkg.diagnostics.drain_from(diag_before) {
            self.pending_spliced_diags.push((diag_pos, seq, diag));
        }
        self.active_deferred_diag_pos = prev_diag_pos;

        // Write live per-function state back cleanly.
        self.pkg.func_locals[cur_fid.index()] = std::mem::take(&mut self.locals);
        self.pkg.functions[cur_fid.index()].captures = std::mem::take(&mut self.captures);
        self.closure_capture_maps
            .insert(cur_fid, std::mem::take(&mut self.capture_map));
        self.scopes.clear();
        self.local_consts.clear();
        self.self_local = None;
        self.loop_stack.clear();

        for frame in self.outer_frames.drain(..) {
            let fid = frame.func_id;
            self.pkg.func_locals[fid.index()] = frame.locals;
            self.pkg.functions[fid.index()].captures = frame.captures;
            self.closure_capture_maps.insert(fid, frame.capture_map);
        }

        pat_check
    }

    pub(crate) fn ty_contains_infer_var(&mut self, ty: TyId, include_num_vars: bool) -> bool {
        let ty = self.resolve_ty(ty);
        match self.pkg.types.kind(ty).clone() {
            TyKind::TypeVar(_) => true,
            TyKind::IntVar(_) | TyKind::FloatVar(_) => include_num_vars,
            TyKind::Ptr(inner)
            | TyKind::Slice(inner)
            | TyKind::Array(inner, _)
            | TyKind::Chan(inner)
            | TyKind::Option(inner) => self.ty_contains_infer_var(inner, include_num_vars),
            TyKind::Map(k, v) | TyKind::Result(k, v) => {
                self.ty_contains_infer_var(k, include_num_vars)
                    || self.ty_contains_infer_var(v, include_num_vars)
            }
            TyKind::Struct(_, args)
            | TyKind::Enum(_, args)
            | TyKind::Newtype(_, args)
            | TyKind::Tuple(args) => args
                .into_iter()
                .any(|a| self.ty_contains_infer_var(a, include_num_vars)),
            TyKind::Func { params, ret, .. } => {
                params
                    .into_iter()
                    .any(|p| self.ty_contains_infer_var(p, include_num_vars))
                    || self.ty_contains_infer_var(ret, include_num_vars)
            }
            TyKind::Assoc { base, .. } => self.ty_contains_infer_var(base, include_num_vars),
            _ => false,
        }
    }

    pub(crate) fn fresh_int_var(&mut self) -> TyId {
        let id = self.int_vars.len() as u32;
        self.int_vars.push(None);
        self.int_var_defaults.push(TyId::INT);
        self.pkg.types.int_var(id)
    }

    pub(crate) fn fresh_rune_var(&mut self) -> TyId {
        let id = self.int_vars.len() as u32;
        self.int_vars.push(None);
        self.int_var_defaults.push(TyId::I32);
        self.pkg.types.int_var(id)
    }

    fn fresh_float_var(&mut self) -> TyId {
        let id = self.float_vars.len() as u32;
        self.float_vars.push(None);
        self.pkg.types.float_var(id)
    }

    pub(crate) fn fresh_type_var(&mut self, span: Span) -> TyId {
        let id = self.type_vars.len() as u32;
        self.type_vars.push(None);
        self.type_var_spans.push(span);
        self.pkg.types.type_var(id)
    }

    fn report_assoc_overflow(&mut self, span: Span) {
        let span = if span == Span::DUMMY {
            self.func.name_span
        } else {
            span
        };
        if self.reported_overflow_spans.insert(span) {
            self.pkg.diagnostics.push(
                Diagnostic::error("associated type exceeded substitution limit")
                    .with_code("E0257")
                    .with_label(span, "cyclic or excessively deep associated type"),
            );
        }
    }

    pub(crate) fn sub_ty_checked(&mut self, ty: TyId, type_args: &[TyId], span: Span) -> TyId {
        let mut used = Vec::new();
        let (res, overflowed) = if self.pkg.demand_driven {
            substitute_ty_checked_with_impls(
                &mut self.pkg.types,
                ty,
                type_args,
                &self.pkg.impls,
                &mut used,
            )
        } else {
            substitute_ty_checked(&mut self.pkg.types, ty, type_args, &self.pkg.impls)
        };
        for u in used {
            self.pkg.demand_item(MacroItemKey::Impl(u));
        }
        if overflowed {
            self.report_assoc_overflow(span);
            TyId::ERROR
        } else {
            res
        }
    }

    pub(crate) fn resolve_ty(&mut self, ty: TyId) -> TyId {
        match self.pkg.types.kind(ty) {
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
            | TyKind::Param(_, _)
            | TyKind::Error => return ty,
            _ => {}
        }
        let mut memo = HashMap::new();
        let mut overflowed = false;
        let res = self.resolve_ty_inner(ty, &mut memo, &mut overflowed);
        if overflowed { TyId::ERROR } else { res }
    }

    fn resolve_ty_inner(
        &mut self,
        ty: TyId,
        memo: &mut HashMap<TyId, TyId>,
        overflowed: &mut bool,
    ) -> TyId {
        if *overflowed {
            return TyId::ERROR;
        }
        if let Some(&cached) = memo.get(&ty) {
            return cached;
        }
        let res = match self.pkg.types.kind(ty).clone() {
            TyKind::IntVar(v) => match self.int_vars[v as usize] {
                Some(next) if next != ty => self.resolve_ty_inner(next, memo, overflowed),
                _ => ty,
            },
            TyKind::FloatVar(v) => match self.float_vars[v as usize] {
                Some(next) if next != ty => self.resolve_ty_inner(next, memo, overflowed),
                _ => ty,
            },
            TyKind::TypeVar(v) => match self.type_vars[v as usize] {
                Some(next) if next != ty => self.resolve_ty_inner(next, memo, overflowed),
                _ => ty,
            },
            TyKind::Ptr(inner) => {
                let r = self.resolve_ty_inner(inner, memo, overflowed);
                if *overflowed {
                    return TyId::ERROR;
                }
                if r == inner {
                    ty
                } else {
                    self.pkg.types.ptr(r)
                }
            }
            TyKind::Slice(elem) => {
                let r = self.resolve_ty_inner(elem, memo, overflowed);
                if *overflowed {
                    return TyId::ERROR;
                }
                if r == elem {
                    ty
                } else {
                    self.pkg.types.slice_ty(r)
                }
            }
            TyKind::Array(elem, len) => {
                let r = self.resolve_ty_inner(elem, memo, overflowed);
                if *overflowed {
                    return TyId::ERROR;
                }
                if r == elem {
                    ty
                } else {
                    self.pkg.types.array_ty(r, len)
                }
            }
            TyKind::Map(k, v) => {
                let rk = self.resolve_ty_inner(k, memo, overflowed);
                if *overflowed {
                    return TyId::ERROR;
                }
                let rv = self.resolve_ty_inner(v, memo, overflowed);
                if *overflowed {
                    return TyId::ERROR;
                }
                if rk == k && rv == v {
                    ty
                } else {
                    self.pkg.types.map_ty(rk, rv)
                }
            }
            TyKind::Chan(elem) => {
                let r = self.resolve_ty_inner(elem, memo, overflowed);
                if *overflowed {
                    return TyId::ERROR;
                }
                if r == elem {
                    ty
                } else {
                    self.pkg.types.chan_ty(r)
                }
            }
            TyKind::Option(inner) => {
                let r = self.resolve_ty_inner(inner, memo, overflowed);
                if *overflowed {
                    return TyId::ERROR;
                }
                if r == inner {
                    ty
                } else {
                    self.pkg.types.option_ty(r)
                }
            }
            TyKind::Result(ok, err) => {
                let ro = self.resolve_ty_inner(ok, memo, overflowed);
                if *overflowed {
                    return TyId::ERROR;
                }
                let re = self.resolve_ty_inner(err, memo, overflowed);
                if *overflowed {
                    return TyId::ERROR;
                }
                if ro == ok && re == err {
                    ty
                } else {
                    self.pkg.types.result_ty(ro, re)
                }
            }
            TyKind::Struct(sid, args) => {
                let mut changed = false;
                let mut out = Vec::with_capacity(args.len());
                for a in args {
                    let r = self.resolve_ty_inner(a, memo, overflowed);
                    if *overflowed {
                        return TyId::ERROR;
                    }
                    if r != a {
                        changed = true;
                    }
                    out.push(r);
                }
                if changed {
                    self.pkg.types.struct_ty(sid, out)
                } else {
                    ty
                }
            }
            TyKind::Enum(eid, args) => {
                let mut changed = false;
                let mut out = Vec::with_capacity(args.len());
                for a in args {
                    let r = self.resolve_ty_inner(a, memo, overflowed);
                    if *overflowed {
                        return TyId::ERROR;
                    }
                    if r != a {
                        changed = true;
                    }
                    out.push(r);
                }
                if changed {
                    self.pkg.types.enum_ty(eid, out)
                } else {
                    ty
                }
            }
            TyKind::Newtype(nid, args) => {
                let mut changed = false;
                let mut out = Vec::with_capacity(args.len());
                for a in args {
                    let r = self.resolve_ty_inner(a, memo, overflowed);
                    if *overflowed {
                        return TyId::ERROR;
                    }
                    if r != a {
                        changed = true;
                    }
                    out.push(r);
                }
                if changed {
                    self.pkg.types.newtype_ty(nid, out)
                } else {
                    ty
                }
            }
            TyKind::Tuple(elems) => {
                let mut changed = false;
                let mut out = Vec::with_capacity(elems.len());
                for e in elems {
                    let r = self.resolve_ty_inner(e, memo, overflowed);
                    if *overflowed {
                        return TyId::ERROR;
                    }
                    if r != e {
                        changed = true;
                    }
                    out.push(r);
                }
                if changed {
                    self.pkg.types.tuple(out)
                } else {
                    ty
                }
            }
            TyKind::Func {
                params,
                ret,
                variadic,
            } => {
                let mut changed = false;
                let mut out = Vec::with_capacity(params.len());
                for p in params {
                    let r = self.resolve_ty_inner(p, memo, overflowed);
                    if *overflowed {
                        return TyId::ERROR;
                    }
                    if r != p {
                        changed = true;
                    }
                    out.push(r);
                }
                let rr = self.resolve_ty_inner(ret, memo, overflowed);
                if *overflowed {
                    return TyId::ERROR;
                }
                if rr != ret {
                    changed = true;
                }
                if changed {
                    self.pkg.types.func_ty_variadic(out, rr, variadic)
                } else {
                    ty
                }
            }
            TyKind::Assoc {
                base,
                interface,
                name,
            } => {
                let rbase = self.resolve_ty_inner(base, memo, overflowed);
                if *overflowed || rbase == TyId::ERROR {
                    return TyId::ERROR;
                }
                let mut used = Vec::new();
                let (resolved, ov) = if self.pkg.demand_driven {
                    resolve_assoc_type_checked_with_impls(
                        &mut self.pkg.types,
                        rbase,
                        interface,
                        name,
                        &self.pkg.impls,
                        &mut used,
                    )
                } else {
                    resolve_assoc_type_checked(
                        &mut self.pkg.types,
                        rbase,
                        interface,
                        name,
                        &self.pkg.impls,
                    )
                };
                for u in used {
                    self.pkg.demand_item(MacroItemKey::Impl(u));
                }
                if ov {
                    *overflowed = true;
                    if self
                        .reported_resolve_overflows
                        .insert((rbase, interface, name))
                    {
                        self.report_assoc_overflow(self.current_span);
                    }
                    return TyId::ERROR;
                }
                if let Some(resolved) = resolved {
                    if resolved == ty {
                        ty
                    } else {
                        self.resolve_ty_inner(resolved, memo, overflowed)
                    }
                } else if rbase == base {
                    ty
                } else {
                    self.pkg.types.assoc(rbase, interface, name)
                }
            }
            _ => ty,
        };
        if !*overflowed {
            memo.insert(ty, res);
        }
        res
    }

    fn resolve_unify_head(&mut self, mut ty: TyId) -> TyId {
        let max_steps = self.type_vars.len() + self.int_vars.len() + self.float_vars.len() + 2;
        for _ in 0..max_steps {
            match *self.pkg.types.kind(ty) {
                TyKind::TypeVar(v) => match self.type_vars[v as usize] {
                    Some(next) if next != ty => ty = next,
                    _ => break,
                },
                TyKind::IntVar(v) => match self.int_vars[v as usize] {
                    Some(next) if next != ty => ty = next,
                    _ => break,
                },
                TyKind::FloatVar(v) => match self.float_vars[v as usize] {
                    Some(next) if next != ty => ty = next,
                    _ => break,
                },
                TyKind::Assoc { .. } => {
                    let resolved = self.resolve_ty(ty);
                    if resolved == ty {
                        break;
                    }
                    ty = resolved;
                }
                _ => break,
            }
        }
        ty
    }

    pub(crate) fn unify(&mut self, expected: TyId, actual: TyId) -> Result<TyId, (TyId, TyId)> {
        let a = self.resolve_ty(expected);
        let b = self.resolve_ty(actual);
        if a == b {
            return Ok(a);
        }
        if a == TyId::ERROR || b == TyId::ERROR {
            return Ok(TyId::ERROR);
        }
        let mut memo: HashMap<(TyId, TyId), TyId> = HashMap::new();
        self.unify_inner(a, b, &mut memo)
            .map(|(ty, _)| ty)
            .map_err(|()| (a, b))
    }

    /// Recursively unifies `expected` and `actual`, returning `(unified_ty, did_bind)`.
    ///
    /// Inference-variable bindings in `self.{type,int,float}_vars` are strictly monotonic
    /// (`None -> Some`), so any compound pair whose subtree succeeds with `did_bind == false`
    /// is invariant under all future bindings in this `unify` call and safe to memoize in `memo`.
    fn unify_inner(
        &mut self,
        expected: TyId,
        actual: TyId,
        memo: &mut HashMap<(TyId, TyId), TyId>,
    ) -> Result<(TyId, bool), ()> {
        if let Some(&cached) = memo.get(&(expected, actual)) {
            return Ok((cached, false));
        }
        let a = self.resolve_unify_head(expected);
        let b = self.resolve_unify_head(actual);
        if a == b {
            return Ok((a, false));
        }
        if a == TyId::ERROR || b == TyId::ERROR {
            return Ok((TyId::ERROR, false));
        }
        if (a, b) != (expected, actual)
            && let Some(&cached) = memo.get(&(a, b))
        {
            return Ok((cached, false));
        }
        let (res, did_bind) = match (
            self.pkg.types.kind(a).clone(),
            self.pkg.types.kind(b).clone(),
        ) {
            (TyKind::TypeVar(v), _) => {
                self.type_vars[v as usize] = Some(b);
                return Ok((b, true));
            }
            (_, TyKind::TypeVar(v)) => {
                self.type_vars[v as usize] = Some(a);
                return Ok((a, true));
            }
            (TyKind::IntVar(va), TyKind::IntVar(vb)) => {
                // Both `a` and `b` are distinct (`a != b`) unbound chain roots.
                // Preserve rune (`I32`) default when unifying an int-default var with a rune-default var.
                if self.int_var_defaults[va as usize] == TyId::I32
                    && self.int_var_defaults[vb as usize] != TyId::I32
                {
                    self.int_vars[vb as usize] = Some(a);
                    return Ok((a, true));
                } else {
                    self.int_vars[va as usize] = Some(b);
                    return Ok((b, true));
                }
            }
            (TyKind::IntVar(v), _) if self.is_int_like(b) => {
                self.int_vars[v as usize] = Some(b);
                return Ok((b, true));
            }
            (_, TyKind::IntVar(v)) if self.is_int_like(a) => {
                self.int_vars[v as usize] = Some(a);
                return Ok((a, true));
            }
            (TyKind::FloatVar(v), _) if self.is_float_like(b) => {
                self.float_vars[v as usize] = Some(b);
                return Ok((b, true));
            }
            (_, TyKind::FloatVar(v)) if self.is_float_like(a) => {
                self.float_vars[v as usize] = Some(a);
                return Ok((a, true));
            }
            (TyKind::Ptr(pa), TyKind::Ptr(pb)) => {
                let (inner, bound) = self.unify_inner(pa, pb, memo)?;
                (self.pkg.types.ptr(inner), bound)
            }
            (TyKind::Slice(ea), TyKind::Slice(eb)) => {
                let (inner, bound) = self.unify_inner(ea, eb, memo)?;
                (self.pkg.types.slice_ty(inner), bound)
            }
            (TyKind::Array(ea, la), TyKind::Array(eb, lb)) if la == lb => {
                let (inner, bound) = self.unify_inner(ea, eb, memo)?;
                (self.pkg.types.array_ty(inner, la), bound)
            }
            (TyKind::Map(ka, va), TyKind::Map(kb, vb)) => {
                let (k, b1) = self.unify_inner(ka, kb, memo)?;
                let (v, b2) = self.unify_inner(va, vb, memo)?;
                (self.pkg.types.map_ty(k, v), b1 || b2)
            }
            (TyKind::Chan(ea), TyKind::Chan(eb)) => {
                let (inner, bound) = self.unify_inner(ea, eb, memo)?;
                (self.pkg.types.chan_ty(inner), bound)
            }
            (TyKind::Option(oa), TyKind::Option(ob)) => {
                let (inner, bound) = self.unify_inner(oa, ob, memo)?;
                (self.pkg.types.option_ty(inner), bound)
            }
            (TyKind::Result(oa, ea), TyKind::Result(ob, eb)) => {
                let (ok, b1) = self.unify_inner(oa, ob, memo)?;
                let (err, b2) = self.unify_inner(ea, eb, memo)?;
                (self.pkg.types.result_ty(ok, err), b1 || b2)
            }
            (TyKind::Struct(sa, aa), TyKind::Struct(sb, ab))
                if sa == sb && aa.len() == ab.len() =>
            {
                let mut args = Vec::with_capacity(aa.len());
                let mut bound = false;
                for (xa, xb) in aa.into_iter().zip(ab) {
                    let (u, b_child) = self.unify_inner(xa, xb, memo)?;
                    args.push(u);
                    bound |= b_child;
                }
                (self.pkg.types.struct_ty(sa, args), bound)
            }
            (TyKind::Enum(ea, aa), TyKind::Enum(eb, ab)) if ea == eb && aa.len() == ab.len() => {
                let mut args = Vec::with_capacity(aa.len());
                let mut bound = false;
                for (xa, xb) in aa.into_iter().zip(ab) {
                    let (u, b_child) = self.unify_inner(xa, xb, memo)?;
                    args.push(u);
                    bound |= b_child;
                }
                (self.pkg.types.enum_ty(ea, args), bound)
            }
            (TyKind::Newtype(na, aa), TyKind::Newtype(nb, ab))
                if na == nb && aa.len() == ab.len() =>
            {
                let mut args = Vec::with_capacity(aa.len());
                let mut bound = false;
                for (xa, xb) in aa.into_iter().zip(ab) {
                    let (u, b_child) = self.unify_inner(xa, xb, memo)?;
                    args.push(u);
                    bound |= b_child;
                }
                (self.pkg.types.newtype_ty(na, args), bound)
            }
            (TyKind::Tuple(ea), TyKind::Tuple(eb)) if ea.len() == eb.len() => {
                let mut elems = Vec::with_capacity(ea.len());
                let mut bound = false;
                for (xa, xb) in ea.into_iter().zip(eb) {
                    let (u, b_child) = self.unify_inner(xa, xb, memo)?;
                    elems.push(u);
                    bound |= b_child;
                }
                (self.pkg.types.tuple(elems), bound)
            }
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
                let mut params = Vec::with_capacity(pa.len());
                let mut bound = false;
                for (xa, xb) in pa.into_iter().zip(pb) {
                    let (u, b_child) = self.unify_inner(xa, xb, memo)?;
                    params.push(u);
                    bound |= b_child;
                }
                let (ret, b_ret) = self.unify_inner(ra, rb, memo)?;
                bound |= b_ret;
                (self.pkg.types.func_ty_variadic(params, ret, va), bound)
            }
            _ => return Err(()),
        };
        if !did_bind {
            memo.insert((expected, actual), res);
            if (a, b) != (expected, actual) {
                memo.insert((a, b), res);
            }
        }
        Ok((res, did_bind))
    }

    fn check_assignable(
        &mut self,
        expr_id: ExprId,
        expected: TyId,
        actual: TyId,
    ) -> Result<TyId, (TyId, TyId)> {
        let exp = self.resolve_ty(expected);
        let mut act = self.resolve_ty(actual);
        if exp == act || exp == TyId::ERROR || act == TyId::ERROR {
            return Ok(exp);
        }

        if let TyKind::Interface(iid) = *self.pkg.types.kind(exp) {
            if let TyKind::Interface(sub_iid) = *self.pkg.types.kind(act) {
                if let Some(super_slot) = self.pkg.super_vtable_slot(sub_iid, iid) {
                    self.pkg.expr_interface_coercions[expr_id.index()] =
                        Some(InterfaceCoercion::Upcast {
                            from_interface: sub_iid,
                            to_interface: iid,
                            super_slot,
                        });
                    return Ok(exp);
                }
                return Err((exp, act));
            }
            if let TyKind::IntVar(v) = *self.pkg.types.kind(act) {
                let def = self.int_var_defaults[v as usize];
                if self
                    .pkg
                    .find_interface_impl(def, iid, &self.func.type_params)
                    .is_some()
                {
                    let _ = self.unify(act, def);
                    act = def;
                }
            }
            if let Some(inner) = self.pkg.types.pointee(act)
                && !self.pkg.types.is_interface(inner)
                && self
                    .pkg
                    .find_interface_impl(inner, iid, &self.func.type_params)
                    .is_some()
            {
                self.pkg.expr_interface_coercions[expr_id.index()] = Some(InterfaceCoercion::Box {
                    interface: iid,
                    concrete_ty: inner,
                    via_ptr: true,
                });
                return Ok(exp);
            }
            if !self.pkg.types.is_interface(act)
                && self
                    .pkg
                    .find_interface_impl(act, iid, &self.func.type_params)
                    .is_some()
            {
                self.pkg.expr_interface_coercions[expr_id.index()] = Some(InterfaceCoercion::Box {
                    interface: iid,
                    concrete_ty: act,
                    via_ptr: false,
                });
                return Ok(exp);
            }
            return Err((exp, act));
        }

        self.unify(exp, act)
    }

    fn check_stmt(&mut self, id: StmtId) -> bool {
        let prev_span = self.current_span;
        self.current_span = self.pkg.ast.stmt_span(id);
        let res = self.check_stmt_inner(id);
        self.current_span = prev_span;
        res
    }

    fn check_stmt_inner(&mut self, id: StmtId) -> bool {
        match self.pkg.ast.stmt_kind(id) {
            StmtKind::Block(range) => {
                self.scopes.push(HashMap::new());
                self.local_consts.push(HashMap::new());
                let stmts: Vec<StmtId> = self.pkg.ast.stmt_slice(range).to_vec();
                let mut definitely_returns = false;
                for sid in stmts {
                    if self.check_stmt(sid) {
                        definitely_returns = true;
                    }
                }
                self.local_consts.pop();
                self.scopes.pop();
                definitely_returns
            }
            StmtKind::ShortVarDecl {
                name,
                name_span,
                init,
            } => {
                let init_ty = self.check_expr(init, None);
                if init_ty == TyId::UNIT {
                    let init_span = self.pkg.ast.expr_span(init);
                    self.pkg.diagnostics.push(
                        Diagnostic::error("cannot bind a void expression to a variable")
                            .with_code("E0203")
                            .with_label(init_span, "expression has no value"),
                    );
                }

                let stmt_ctx = self.pkg.ast.stmt_context(id);
                if name == self.pkg.underscore_sym {
                    let stmt_span = self.pkg.ast.stmt_span(id);
                    self.pkg.diagnostics.push(
                        Diagnostic::error("no new variables on left side of `:=`")
                            .with_code("E0204")
                            .with_label(
                                stmt_span,
                                "at least one non-`_` variable must be newly declared in this block",
                            )
                            .with_help("use `_ = ...` instead of `_ := ...`"),
                    );
                } else if let Some(&prev_id) =
                    self.scopes.last().and_then(|s| s.get(&(name, stmt_ctx)))
                {
                    let prev_span = self.locals[prev_id.index()].span;
                    let s = self.pkg.interner.resolve(name);
                    self.pkg.diagnostics.push(
                        Diagnostic::error(format!("`{s}` is already declared in this block"))
                            .with_code("E0204")
                            .with_label(name_span, "redeclared here")
                            .with_secondary_label(prev_span, "first declared here")
                            .with_help(format!(
                                "use `{s} = ...` to assign to the existing variable"
                            )),
                    );
                } else if self
                    .local_consts
                    .last()
                    .is_some_and(|m| m.contains_key(&(name, stmt_ctx)))
                {
                    let s = self.pkg.interner.resolve(name);
                    self.pkg.diagnostics.push(
                        Diagnostic::error(format!("`{s}` is already declared in this block"))
                            .with_code("E0204")
                            .with_label(name_span, "redeclared here"),
                    );
                }

                let lid = self.define_local(name, init_ty, name_span);
                if name != self.pkg.underscore_sym
                    && let Some(scope) = self.scopes.last_mut()
                {
                    scope.insert((name, stmt_ctx), lid);
                }
                self.pkg.stmt_locals[id.index()] = Some(lid);
                false
            }
            StmtKind::MultiShortVarDecl { names, values } => {
                self.check_multi_short_var_decl(id, names, values)
            }
            StmtKind::VarDecl {
                name,
                name_span,
                ty,
                init,
            } => {
                let scope = self.fn_type_scope();
                let decl_ty = self.pkg.resolve_type(ty, &scope);
                let stmt_ctx = self.pkg.ast.stmt_context(id);
                if let Some(&prev_id) = self.scopes.last().and_then(|s| s.get(&(name, stmt_ctx))) {
                    let prev_span = self.locals[prev_id.index()].span;
                    let s = self.pkg.interner.resolve(name);
                    self.pkg.diagnostics.push(
                        Diagnostic::error(format!("`{s}` is already declared in this block"))
                            .with_code("E0204")
                            .with_label(name_span, "redeclared here")
                            .with_secondary_label(prev_span, "first declared here"),
                    );
                } else if self
                    .local_consts
                    .last()
                    .is_some_and(|m| m.contains_key(&(name, stmt_ctx)))
                {
                    let s = self.pkg.interner.resolve(name);
                    self.pkg.diagnostics.push(
                        Diagnostic::error(format!("`{s}` is already declared in this block"))
                            .with_code("E0204")
                            .with_label(name_span, "redeclared here"),
                    );
                }
                match init {
                    Some(init_expr) => {
                        let actual = self.check_expr(init_expr, Some(decl_ty));
                        if let Err((exp, got)) = self.check_assignable(init_expr, decl_ty, actual) {
                            let ispan = self.pkg.ast.expr_span(init_expr);
                            let exp_s = self.pkg.ty_name(exp);
                            let got_s = self.pkg.ty_name(got);
                            self.pkg.diagnostics.push(
                                Diagnostic::error(format!(
                                    "mismatched types: expected `{exp_s}`, found `{got_s}`"
                                ))
                                .with_code("E0206")
                                .with_label(ispan, format!("expected `{exp_s}`, found `{got_s}`")),
                            );
                        }
                    }
                    None => {
                        let s = self.pkg.interner.resolve(name);
                        let stmt_span = self.pkg.ast.stmt_span(id);
                        self.pkg.diagnostics.push(
                            Diagnostic::error(format!(
                                "variable `{s}` must be initialized at declaration"
                            ))
                            .with_code("E0290")
                            .with_label(stmt_span, "missing `= <expr>` initializer")
                            .with_help("Mink has no zero initialization; use `Option[T]` with `None` if empty"),
                        );
                    }
                }
                let lid = self.define_local(name, decl_ty, name_span);
                if let Some(scope) = self.scopes.last_mut() {
                    scope.insert((name, stmt_ctx), lid);
                }
                self.pkg.stmt_locals[id.index()] = Some(lid);
                false
            }
            StmtKind::Const {
                name,
                name_span,
                ty,
                value,
            } => {
                let stmt_ctx = self.pkg.ast.stmt_context(id);
                let scope = self.fn_type_scope();
                let annotated_ty = ty.map(|t| self.pkg.resolve_type(t, &scope));
                let visible = self.visible_local_consts_map();
                if let Some((cty, cval)) = self.pkg.eval_const_expr(
                    self.cur_pkg(),
                    value,
                    annotated_ty,
                    &visible,
                    &scope.params,
                ) {
                    if let Some(prev_id) = self
                        .scopes
                        .last()
                        .and_then(|s| s.get(&(name, stmt_ctx)))
                        .copied()
                    {
                        let s = self.pkg.interner.resolve(name);
                        let prev_span = self.locals[prev_id.index()].span;
                        self.pkg.diagnostics.push(
                            Diagnostic::error(format!("`{s}` is already declared in this block"))
                                .with_code("E0204")
                                .with_label(name_span, "redeclared here")
                                .with_secondary_label(prev_span, "first declared here"),
                        );
                    } else if let Some(map) = self.local_consts.last_mut() {
                        if let std::collections::hash_map::Entry::Vacant(e) =
                            map.entry((name, stmt_ctx))
                        {
                            e.insert((cty, cval));
                        } else {
                            let s = self.pkg.interner.resolve(name);
                            self.pkg.diagnostics.push(
                                Diagnostic::error(format!(
                                    "constant `{s}` is already declared in this block"
                                ))
                                .with_code("E0204")
                                .with_label(name_span, "redeclared here"),
                            );
                        }
                    }
                }
                false
            }
            StmtKind::Assign { target, value } => {
                match self.check_assign_target(target) {
                    AssignTargetKind::Blank => {
                        let _ = self.check_expr(value, None);
                    }
                    AssignTargetKind::Invalid => {
                        let _ = self.check_expr(value, None);
                    }
                    AssignTargetKind::MapIndex { val_ty } => {
                        let val_ty_actual = self.check_expr(value, Some(val_ty));
                        if let Err((exp, got)) = self.check_assignable(value, val_ty, val_ty_actual)
                        {
                            let val_span = self.pkg.ast.expr_span(value);
                            let exp_s = self.pkg.ty_name(exp);
                            let got_s = self.pkg.ty_name(got);
                            self.pkg.diagnostics.push(
                                Diagnostic::error(format!(
                                    "mismatched map value type: expected `{exp_s}`, found `{got_s}`"
                                ))
                                .with_code("E0206")
                                .with_label(
                                    val_span,
                                    format!("expected `{exp_s}`, found `{got_s}`"),
                                ),
                            );
                        }
                    }
                    AssignTargetKind::Place { ty: expected } => {
                        if let Some(Resolution::Local(lid)) =
                            self.pkg.expr_resolutions[target.index()]
                        {
                            self.pkg.stmt_locals[id.index()] = Some(lid);
                        }
                        let val_ty = self.check_expr(value, Some(expected));
                        if let Err((exp, got)) = self.check_assignable(value, expected, val_ty) {
                            let val_span = self.pkg.ast.expr_span(value);
                            let target_span = self.pkg.ast.expr_span(target);
                            let exp_s = self.pkg.ty_name(exp);
                            let got_s = self.pkg.ty_name(got);
                            self.pkg.diagnostics.push(
                                Diagnostic::error(format!(
                                    "mismatched types: expected `{exp_s}`, found `{got_s}`"
                                ))
                                .with_code("E0206")
                                .with_label(
                                    val_span,
                                    format!("expected `{exp_s}`, found `{got_s}`"),
                                )
                                .with_secondary_label(
                                    target_span,
                                    format!("assignment target has type `{exp_s}`"),
                                ),
                            );
                        }
                    }
                }
                false
            }
            StmtKind::MultiAssign { targets, values } => {
                self.check_multi_assign(id, targets, values)
            }
            StmtKind::CompoundAssign { op, target, value } => {
                let target_ty = self.check_expr(target, None);
                let target_ty = self.resolve_ty(target_ty);
                if target_ty != TyId::ERROR && !self.is_addressable(target) {
                    let span = self.pkg.ast.expr_span(target);
                    self.pkg.diagnostics.push(
                        Diagnostic::error("invalid assignment target")
                            .with_code("E0224")
                            .with_label(span, "cannot assign to this expression"),
                    );
                    self.check_expr(value, None);
                    return false;
                }
                let stmt_span = self.pkg.ast.stmt_span(id);
                if matches!(op, BinaryOp::Shl | BinaryOp::Shr) {
                    let val_ty = self.check_expr(value, None);
                    let val_ty = self.resolve_ty(val_ty);
                    let target_p = self.peel_ty(target_ty);
                    let val_p = self.peel_ty(val_ty);
                    if target_ty != TyId::ERROR && !self.pkg.types.is_integer(target_p) {
                        let s = self.pkg.ty_name(target_ty);
                        self.pkg.diagnostics.push(
                            Diagnostic::error(format!("cannot apply `{}=` to `{s}`", op.as_str()))
                                .with_code("E0213")
                                .with_label(stmt_span, "expected integer target"),
                        );
                    }
                    if val_ty != TyId::ERROR && !self.pkg.types.is_integer(val_p) {
                        let s = self.pkg.ty_name(val_ty);
                        self.pkg.diagnostics.push(
                            Diagnostic::error(format!(
                                "shift amount must be an integer, found `{s}`"
                            ))
                            .with_code("E0213")
                            .with_label(
                                self.pkg.ast.expr_span(value),
                                "expected integer shift count",
                            ),
                        );
                    }
                } else {
                    let val_ty = self.check_expr(value, Some(target_ty));
                    match self.unify(target_ty, val_ty) {
                        Ok(unified) => {
                            let unified = self.resolve_ty(unified);
                            let unified_p = self.peel_ty(unified);
                            let ok = match op {
                                BinaryOp::Add => {
                                    unified_p == TyId::STRING
                                        || self.pkg.types.is_numeric(unified_p)
                                }
                                BinaryOp::Sub | BinaryOp::Mul | BinaryOp::Div => {
                                    self.pkg.types.is_numeric(unified_p)
                                }
                                BinaryOp::Mod
                                | BinaryOp::BitAnd
                                | BinaryOp::BitOr
                                | BinaryOp::BitXor => self.pkg.types.is_integer(unified_p),
                                _ => false,
                            };
                            if unified != TyId::ERROR && !ok {
                                let s = self.pkg.ty_name(unified);
                                self.pkg.diagnostics.push(
                                    Diagnostic::error(format!(
                                        "cannot apply `{}=` to `{s}`",
                                        op.as_str()
                                    ))
                                    .with_code("E0213")
                                    .with_label(
                                        stmt_span,
                                        "invalid operand type for compound assignment",
                                    ),
                                );
                            }
                        }
                        Err((exp, got)) => {
                            let exp_s = self.pkg.ty_name(exp);
                            let got_s = self.pkg.ty_name(got);
                            self.pkg.diagnostics.push(
                                Diagnostic::error(format!(
                                    "mismatched types: expected `{exp_s}`, found `{got_s}`"
                                ))
                                .with_code("E0206")
                                .with_label(
                                    self.pkg.ast.expr_span(value),
                                    format!("expected `{exp_s}`, found `{got_s}`"),
                                ),
                            );
                        }
                    }
                }
                false
            }
            StmtKind::Expr(expr) => {
                self.check_expr(expr, None);
                self.pkg.expr_builtins[expr.index()] == Some(BuiltinCall::Panic)
            }
            StmtKind::Go { expr } => {
                let is_call = matches!(
                    self.pkg.ast.expr_kind(expr),
                    ExprKind::Call { .. } | ExprKind::MethodCall { .. }
                );
                self.check_expr(expr, None);
                if !is_call
                    || self.pkg.expr_enum_inits[expr.index()].is_some()
                    || self.pkg.expr_builtins[expr.index()].is_some()
                {
                    let span = self.pkg.ast.expr_span(expr);
                    self.pkg.diagnostics.push(
                        Diagnostic::error("`go` requires a function or method call")
                            .with_code("E0280")
                            .with_label(span, "expected a function or method call"),
                    );
                }
                false
            }
            StmtKind::Send { chan, value } => {
                let chan_ty = self.check_expr(chan, None);
                let chan_ty = self.resolve_ty(chan_ty);
                let chan_p = self.peel_ty(chan_ty);
                match *self.pkg.types.kind(chan_p) {
                    TyKind::Chan(elem_ty) => {
                        let actual = self.check_expr(value, Some(elem_ty));
                        if let Err((exp, got)) = self.check_assignable(value, elem_ty, actual) {
                            let vspan = self.pkg.ast.expr_span(value);
                            let exp_s = self.pkg.ty_name(exp);
                            let got_s = self.pkg.ty_name(got);
                            self.pkg.diagnostics.push(
                                Diagnostic::error(format!(
                                    "cannot send `{got_s}` on channel of type `chan {exp_s}`"
                                ))
                                .with_code("E0206")
                                .with_label(vspan, format!("expected `{exp_s}`, found `{got_s}`")),
                            );
                        }
                    }
                    TyKind::Error => {
                        let _ = self.check_expr(value, None);
                    }
                    _ => {
                        let _ = self.check_expr(value, None);
                        let cspan = self.pkg.ast.expr_span(chan);
                        let ts = self.pkg.ty_name(chan_ty);
                        self.pkg.diagnostics.push(
                            Diagnostic::error(format!("cannot send to non-channel type `{ts}`"))
                                .with_code("E0281")
                                .with_label(cspan, "expected a channel `chan T`"),
                        );
                    }
                }
                false
            }
            StmtKind::Select { arms } => {
                let arm_ids: Vec<_> = self.pkg.ast.select_arm_slice(arms).to_vec();
                let mut all_arms_return = !arm_ids.is_empty();
                let mut default_span: Option<Span> = None;

                for aid in arm_ids {
                    let kind = self.pkg.ast.select_arms.kind()[aid.index()];
                    let body = self.pkg.ast.select_arms.body()[aid.index()];
                    let arm_span = self.pkg.ast.select_arms.span()[aid.index()];
                    let arm_ctx = self.pkg.ast.select_arms.context()[aid.index()];
                    self.scopes.push(HashMap::new());
                    self.local_consts.push(HashMap::new());
                    match kind {
                        mink_ast::SelectArmKind::Recv { binding, chan } => {
                            let chan_ty = self.check_expr(chan, None);
                            let chan_ty = self.resolve_ty(chan_ty);
                            let chan_p = self.peel_ty(chan_ty);
                            let recv_ty = match *self.pkg.types.kind(chan_p) {
                                TyKind::Chan(elem_ty) => self.pkg.types.option_ty(elem_ty),
                                TyKind::Error => TyId::ERROR,
                                _ => {
                                    let cspan = self.pkg.ast.expr_span(chan);
                                    let ts = self.pkg.ty_name(chan_ty);
                                    self.pkg.diagnostics.push(
                                        Diagnostic::error(format!(
                                            "cannot receive from non-channel type `{ts}`"
                                        ))
                                        .with_code("E0281")
                                        .with_label(cspan, "expected a channel `chan T`"),
                                    );
                                    TyId::ERROR
                                }
                            };
                            if let Some((sym, bspan)) = binding {
                                let lid = self.define_local(sym, recv_ty, bspan);
                                if let Some(scope) = self.scopes.last_mut() {
                                    scope.insert((sym, arm_ctx), lid);
                                }
                                self.pkg.select_arm_locals[aid.index()] = Some(lid);
                            }
                        }
                        mink_ast::SelectArmKind::Send { chan, value } => {
                            let chan_ty = self.check_expr(chan, None);
                            let chan_ty = self.resolve_ty(chan_ty);
                            let chan_p = self.peel_ty(chan_ty);
                            match *self.pkg.types.kind(chan_p) {
                                TyKind::Chan(elem_ty) => {
                                    let actual = self.check_expr(value, Some(elem_ty));
                                    if let Err((exp, got)) =
                                        self.check_assignable(value, elem_ty, actual)
                                    {
                                        let vspan = self.pkg.ast.expr_span(value);
                                        let exp_s = self.pkg.ty_name(exp);
                                        let got_s = self.pkg.ty_name(got);
                                        self.pkg.diagnostics.push(
                                            Diagnostic::error(format!(
                                                "cannot send `{got_s}` on channel of type `chan {exp_s}`"
                                            ))
                                            .with_code("E0206")
                                            .with_label(
                                                vspan,
                                                format!("expected `{exp_s}`, found `{got_s}`"),
                                            ),
                                        );
                                    }
                                }
                                TyKind::Error => {
                                    let _ = self.check_expr(value, None);
                                }
                                _ => {
                                    let _ = self.check_expr(value, None);
                                    let cspan = self.pkg.ast.expr_span(chan);
                                    let ts = self.pkg.ty_name(chan_ty);
                                    self.pkg.diagnostics.push(
                                        Diagnostic::error(format!(
                                            "cannot send to non-channel type `{ts}`"
                                        ))
                                        .with_code("E0281")
                                        .with_label(cspan, "expected a channel `chan T`"),
                                    );
                                }
                            }
                        }
                        mink_ast::SelectArmKind::Default => {
                            if let Some(prev) = default_span {
                                self.pkg.diagnostics.push(
                                    Diagnostic::error("duplicate `default` arm in `select`")
                                        .with_code("E0283")
                                        .with_label(arm_span, "duplicate `default` arm")
                                        .with_secondary_label(prev, "first `default` arm here"),
                                );
                            } else {
                                default_span = Some(arm_span);
                            }
                        }
                    }
                    let arm_returns = self.check_stmt(body);
                    if !arm_returns {
                        all_arms_return = false;
                    }
                    self.local_consts.pop();
                    self.scopes.pop();
                }

                all_arms_return
            }
            StmtKind::Defer { expr } => {
                let is_call = matches!(
                    self.pkg.ast.expr_kind(expr),
                    ExprKind::Call { .. } | ExprKind::MethodCall { .. }
                );
                self.check_expr(expr, None);
                if !is_call
                    || self.pkg.expr_enum_inits[expr.index()].is_some()
                    || self.pkg.expr_builtins[expr.index()].is_some()
                {
                    let span = self.pkg.ast.expr_span(expr);
                    self.pkg.diagnostics.push(
                        Diagnostic::error("`defer` requires a function or method call")
                            .with_code("E0249")
                            .with_label(span, "expected a function or method call"),
                    );
                }
                false
            }
            StmtKind::If {
                cond,
                then_block,
                else_branch,
            } => {
                let cond_ty = self.check_expr(cond, Some(TyId::BOOL));
                let cond_p = self.peel_ty(cond_ty);
                if cond_p != TyId::BOOL && cond_p != TyId::ERROR {
                    let span = self.pkg.ast.expr_span(cond);
                    let got_s = self.pkg.ty_name(cond_ty);
                    self.pkg.diagnostics.push(
                        Diagnostic::error(format!(
                            "`if` condition must be `bool`, found `{got_s}`"
                        ))
                        .with_code("E0207")
                        .with_label(span, format!("expected `bool`, found `{got_s}`")),
                    );
                }
                let then_returns = self.check_stmt(then_block);
                let else_returns = match else_branch {
                    Some(eb) => self.check_stmt(eb),
                    None => false,
                };
                then_returns && else_returns
            }
            StmtKind::Match { scrutinee, arms } => {
                let scrutinee_ty = self.check_expr(scrutinee, None);
                let scrutinee_ty = self.resolve_ty(scrutinee_ty);
                let arm_ids: Vec<_> = self.pkg.ast.match_arm_slice(arms).to_vec();
                let mut all_arms_return = true;

                for aid in arm_ids {
                    let pat = self.pkg.ast.match_arms.pattern()[aid.index()];
                    let guard = self.pkg.ast.match_arms.guard()[aid.index()];
                    let body = self.pkg.ast.match_arms.body()[aid.index()];
                    self.scopes.push(HashMap::new());
                    self.local_consts.push(HashMap::new());
                    if let Some(pat_check) = self.check_pattern(pat, scrutinee_ty) {
                        self.local_consts.pop();
                        self.scopes.pop();
                        let diag_pos = self.current_deferred_diag_pos();
                        let seq = self.alloc_deferred_seq();
                        let (outer_frames, cur_frame) = self.snapshot_lexical_frames();
                        self.deferred_match_arms.push(DeferredMatchArm {
                            pat,
                            guard,
                            body,
                            pat_check,
                            outer_frames,
                            cur_frame,
                            diag_pos,
                            seq,
                        });
                        all_arms_return = false;
                        continue;
                    }
                    if let Some(guard_expr) = guard {
                        self.check_match_guard(pat, guard_expr);
                    }
                    let arm_returns = self.check_stmt(body);
                    if !arm_returns {
                        all_arms_return = false;
                    }
                    self.local_consts.pop();
                    self.scopes.pop();
                }

                let match_span = self.pkg.ast.stmt_span(id);
                let seq = self.alloc_deferred_seq();
                let diag_pos = self.current_deferred_diag_pos();
                self.deferred_exhaust_checks.push(DeferredExhaustCheck {
                    stmt_id: id,
                    scrutinee_ty,
                    match_span,
                    arms,
                    diag_pos,
                    seq,
                });
                all_arms_return
            }
            StmtKind::For {
                init,
                cond,
                post,
                body,
            } => self.check_for_stmt(id, init, cond, post, body, None),
            StmtKind::ForRange {
                index_binding,
                value_binding,
                iter,
                body,
            } => self.check_for_range_stmt(id, index_binding, value_binding, iter, body, None),
            StmtKind::Labeled {
                label,
                label_span,
                body,
            } => self.check_labeled_stmt(id, label, label_span, body),
            StmtKind::MacroCall {
                name, name_span, ..
            } => {
                let mname = self.pkg.interner.resolve(name);
                self.pkg.diagnostics.push(
                    Diagnostic::error(format!("unexpanded macro invocation `{mname}!`"))
                        .with_code("E0270")
                        .with_label(name_span, "macro was not expanded"),
                );
                false
            }
            StmtKind::Return(expr) => {
                let expected = self.cur_return_ty;
                let ret_span = self.cur_return_span;
                let stmt_span = self.pkg.ast.stmt_span(id);
                match (expected, expr) {
                    (TyId::UNIT, None) => {}
                    (TyId::UNIT, Some(e)) => {
                        let actual = self.check_expr(e, None);
                        let e_span = self.pkg.ast.expr_span(e);
                        let got_s = self.pkg.ty_name(actual);
                        self.pkg.diagnostics.push(
                            Diagnostic::error(format!(
                                "cannot return value of type `{got_s}` from a function with no return type"
                            ))
                            .with_code("E0208")
                            .with_label(e_span, "unexpected return value")
                            .with_secondary_label(
                                ret_span,
                                "function has no declared return type",
                            ),
                        );
                    }
                    (TyId::ERROR, None) => {}
                    (exp, None) => {
                        let exp_s = self.pkg.ty_name(exp);
                        self.pkg.diagnostics.push(
                            Diagnostic::error(format!("missing return value: expected `{exp_s}`"))
                                .with_code("E0209")
                                .with_label(
                                    stmt_span,
                                    format!("expected a value of type `{exp_s}`"),
                                )
                                .with_secondary_label(
                                    ret_span,
                                    format!("return type `{exp_s}` declared here"),
                                ),
                        );
                    }
                    (exp, Some(e)) => {
                        let actual = self.check_expr(e, Some(exp));
                        if let Err((exp, got)) = self.check_assignable(e, exp, actual) {
                            let e_span = self.pkg.ast.expr_span(e);
                            let exp_s = self.pkg.ty_name(exp);
                            let got_s = self.pkg.ty_name(got);
                            self.pkg.diagnostics.push(
                                Diagnostic::error(format!(
                                    "mismatched return type: expected `{exp_s}`, found `{got_s}`"
                                ))
                                .with_code("E0206")
                                .with_label(e_span, format!("expected `{exp_s}`, found `{got_s}`"))
                                .with_secondary_label(
                                    ret_span,
                                    format!("return type `{exp_s}` declared here"),
                                ),
                            );
                        }
                    }
                }
                true
            }
            StmtKind::Break(label) => {
                self.check_loop_jump(id, "break", label);
                false
            }
            StmtKind::Continue(label) => {
                self.check_loop_jump(id, "continue", label);
                false
            }
            StmtKind::Error => false,
        }
    }

    fn check_labeled_stmt(
        &mut self,
        id: StmtId,
        label: Symbol,
        label_span: Span,
        body: StmtId,
    ) -> bool {
        let label_ctx = self.pkg.ast.stmt_context(id);
        let check_dup = |this: &mut Self| -> Option<(Symbol, Span, SyntaxContext)> {
            if label == this.pkg.underscore_sym {
                this.pkg.diagnostics.push(
                    Diagnostic::error("cannot use `_` as a loop label")
                        .with_code("E0295")
                        .with_label(label_span, "blank identifier is not a valid label"),
                );
                return None;
            }
            if let Some(prev) = this
                .loop_stack
                .iter()
                .rev()
                .find(|e| e.ctx == label_ctx && e.label.is_some_and(|(s, _)| s == label))
            {
                let s = this.pkg.interner.resolve(label);
                let prev_span = prev.label.unwrap().1;
                this.pkg.diagnostics.push(
                    Diagnostic::error(format!("duplicate loop label `{s}`"))
                        .with_code("E0296")
                        .with_label(label_span, "label already in scope")
                        .with_secondary_label(prev_span, "first defined here"),
                );
            }
            Some((label, label_span, label_ctx))
        };

        match self.pkg.ast.stmt_kind(body) {
            StmtKind::For {
                init,
                cond,
                post,
                body: loop_body,
            } => {
                let lbl = check_dup(self);
                self.check_for_stmt(body, init, cond, post, loop_body, lbl)
            }
            StmtKind::ForRange {
                index_binding,
                value_binding,
                iter,
                body: loop_body,
            } => {
                let lbl = check_dup(self);
                self.check_for_range_stmt(body, index_binding, value_binding, iter, loop_body, lbl)
            }
            _ => {
                self.pkg.diagnostics.push(
                    Diagnostic::error("label can only be attached to a `for` loop")
                        .with_code("E0295")
                        .with_label(label_span, "expected a `for` loop after this label"),
                );
                self.check_stmt(body)
            }
        }
    }

    fn check_for_stmt(
        &mut self,
        _id: StmtId,
        init: Option<StmtId>,
        cond: Option<ExprId>,
        post: Option<StmtId>,
        body: StmtId,
        label: Option<(Symbol, Span, SyntaxContext)>,
    ) -> bool {
        self.scopes.push(HashMap::new());
        self.local_consts.push(HashMap::new());
        if let Some(init_stmt) = init {
            self.check_stmt(init_stmt);
        }
        if let Some(c) = cond {
            let cond_ty = self.check_expr(c, Some(TyId::BOOL));
            let cond_p = self.peel_ty(cond_ty);
            if cond_p != TyId::BOOL && cond_p != TyId::ERROR {
                let span = self.pkg.ast.expr_span(c);
                let got_s = self.pkg.ty_name(cond_ty);
                self.pkg.diagnostics.push(
                    Diagnostic::error(format!("`for` condition must be `bool`, found `{got_s}`"))
                        .with_code("E0207")
                        .with_label(span, format!("expected `bool`, found `{got_s}`")),
                );
            }
        }
        self.loop_stack.push(LoopEntry {
            label: label.map(|(s, sp, _)| (s, sp)),
            ctx: label.map_or(SyntaxContext::ROOT, |(_, _, c)| c),
        });
        self.check_stmt(body);
        if let Some(post_stmt) = post {
            self.check_stmt(post_stmt);
        }
        self.loop_stack.pop();
        self.local_consts.pop();
        self.scopes.pop();
        let target_label = label.map(|(sym, _, ctx)| (sym, ctx));
        cond.is_none() && !self.contains_break_for(body, target_label, 0)
    }

    fn check_for_range_stmt(
        &mut self,
        id: StmtId,
        index_binding: Option<mink_ast::BindingId>,
        value_binding: Option<mink_ast::BindingId>,
        iter: ExprId,
        body: StmtId,
        label: Option<(Symbol, Span, SyntaxContext)>,
    ) -> bool {
        let iter_ty = self.check_expr(iter, None);
        let iter_ty = self.resolve_ty(iter_ty);
        let iter_p = self.peel_ty(iter_ty);
        let index_info = index_binding.map(|bid| {
            (
                self.pkg.ast.bindings.name()[bid.index()],
                self.pkg.ast.bindings.span()[bid.index()],
                self.pkg.ast.bindings.context()[bid.index()],
            )
        });
        let value_info = value_binding.map(|bid| {
            (
                self.pkg.ast.bindings.name()[bid.index()],
                self.pkg.ast.bindings.span()[bid.index()],
                self.pkg.ast.bindings.context()[bid.index()],
            )
        });
        self.scopes.push(HashMap::new());
        self.local_consts.push(HashMap::new());
        let (idx_lid, val_lid) = match *self.pkg.types.kind(iter_p) {
            TyKind::Chan(elem_ty) => {
                if let Some((_, vspan, _)) = value_info {
                    self.pkg.diagnostics.push(
                        Diagnostic::error(
                            "`for ... range` over a channel takes at most one variable",
                        )
                        .with_code("E0284")
                        .with_label(vspan, "unexpected second iteration variable"),
                    );
                }
                let v_lid = index_info.map(|(sym, sp, ctx)| {
                    let lid = self.define_local(sym, elem_ty, sp);
                    if let Some(scope) = self.scopes.last_mut() {
                        scope.insert((sym, ctx), lid);
                    }
                    lid
                });
                (v_lid, None)
            }
            TyKind::Slice(elem) | TyKind::Array(elem, _) => {
                if let (Some((isym, ispan, ictx)), Some((vsym, vspan, vctx))) =
                    (index_info, value_info)
                    && (isym, ictx) == (vsym, vctx)
                {
                    let s = self.pkg.interner.resolve(vsym);
                    self.pkg.diagnostics.push(
                        Diagnostic::error(format!("`{s}` is already declared in this block"))
                            .with_code("E0204")
                            .with_label(vspan, "redeclared here")
                            .with_secondary_label(ispan, "first declared here"),
                    );
                }
                let i_lid = index_info.map(|(sym, sp, ctx)| {
                    let lid = self.define_local(sym, TyId::INT, sp);
                    if let Some(scope) = self.scopes.last_mut() {
                        scope.insert((sym, ctx), lid);
                    }
                    lid
                });
                let v_lid = value_info.map(|(sym, sp, ctx)| {
                    let lid = self.define_local(sym, elem, sp);
                    if let Some(scope) = self.scopes.last_mut() {
                        scope.insert((sym, ctx), lid);
                    }
                    lid
                });
                (i_lid, v_lid)
            }
            TyKind::String => {
                if let (Some((isym, ispan, ictx)), Some((vsym, vspan, vctx))) =
                    (index_info, value_info)
                    && (isym, ictx) == (vsym, vctx)
                {
                    let s = self.pkg.interner.resolve(vsym);
                    self.pkg.diagnostics.push(
                        Diagnostic::error(format!("`{s}` is already declared in this block"))
                            .with_code("E0204")
                            .with_label(vspan, "redeclared here")
                            .with_secondary_label(ispan, "first declared here"),
                    );
                }
                let i_lid = index_info.map(|(sym, sp, ctx)| {
                    let lid = self.define_local(sym, TyId::INT, sp);
                    if let Some(scope) = self.scopes.last_mut() {
                        scope.insert((sym, ctx), lid);
                    }
                    lid
                });
                let v_lid = value_info.map(|(sym, sp, ctx)| {
                    let lid = self.define_local(sym, TyId::I32, sp);
                    if let Some(scope) = self.scopes.last_mut() {
                        scope.insert((sym, ctx), lid);
                    }
                    lid
                });
                (i_lid, v_lid)
            }
            TyKind::Map(key_ty, val_ty) => {
                if let (Some((isym, ispan, ictx)), Some((vsym, vspan, vctx))) =
                    (index_info, value_info)
                    && (isym, ictx) == (vsym, vctx)
                {
                    let s = self.pkg.interner.resolve(vsym);
                    self.pkg.diagnostics.push(
                        Diagnostic::error(format!("`{s}` is already declared in this block"))
                            .with_code("E0204")
                            .with_label(vspan, "redeclared here")
                            .with_secondary_label(ispan, "first declared here"),
                    );
                }
                let k_lid = index_info.map(|(sym, sp, ctx)| {
                    let lid = self.define_local(sym, key_ty, sp);
                    if let Some(scope) = self.scopes.last_mut() {
                        scope.insert((sym, ctx), lid);
                    }
                    lid
                });
                let v_lid = value_info.map(|(sym, sp, ctx)| {
                    let lid = self.define_local(sym, val_ty, sp);
                    if let Some(scope) = self.scopes.last_mut() {
                        scope.insert((sym, ctx), lid);
                    }
                    lid
                });
                (k_lid, v_lid)
            }
            TyKind::Error => {
                let i_lid = index_info.map(|(sym, sp, ctx)| {
                    let lid = self.define_local(sym, TyId::ERROR, sp);
                    if let Some(scope) = self.scopes.last_mut() {
                        scope.insert((sym, ctx), lid);
                    }
                    lid
                });
                let v_lid = value_info.map(|(sym, sp, ctx)| {
                    let lid = self.define_local(sym, TyId::ERROR, sp);
                    if let Some(scope) = self.scopes.last_mut() {
                        scope.insert((sym, ctx), lid);
                    }
                    lid
                });
                (i_lid, v_lid)
            }
            _ => {
                let span = self.pkg.ast.expr_span(iter);
                let ts = self.pkg.ty_name(iter_ty);
                self.pkg.diagnostics.push(
                    Diagnostic::error(format!("cannot `range` over type `{ts}`"))
                        .with_code("E0264")
                        .with_label(
                            span,
                            "expected a slice `[]T`, array `[N]T`, `string`, or `chan T`",
                        ),
                );
                (None, None)
            }
        };
        self.pkg.stmt_for_range_locals[id.index()] = Some((idx_lid, val_lid));
        self.loop_stack.push(LoopEntry {
            label: label.map(|(s, sp, _)| (s, sp)),
            ctx: label.map_or(SyntaxContext::ROOT, |(_, _, c)| c),
        });
        self.check_stmt(body);
        self.loop_stack.pop();
        self.local_consts.pop();
        self.scopes.pop();
        false
    }

    fn check_loop_jump(&mut self, id: StmtId, kw: &str, label: Option<(Symbol, Span)>) {
        match label {
            None => {
                if self.loop_stack.is_empty() {
                    let span = self.pkg.ast.stmt_span(id);
                    self.pkg.diagnostics.push(
                        Diagnostic::error(format!("`{kw}` used outside of a `for` loop"))
                            .with_code("E0211")
                            .with_label(span, "not inside a loop"),
                    );
                }
            }
            Some((sym, lspan)) => {
                let stmt_ctx = self.pkg.ast.stmt_context(id);
                let found = self
                    .loop_stack
                    .iter()
                    .rev()
                    .any(|e| e.ctx == stmt_ctx && e.label.is_some_and(|(s, _)| s == sym));
                if !found {
                    let in_outer_fn = self.outer_frames.iter().any(|f| {
                        f.loop_stack
                            .iter()
                            .any(|e| e.ctx == stmt_ctx && e.label.is_some_and(|(s, _)| s == sym))
                    });
                    let name = self.pkg.interner.resolve(sym);
                    let mut diag =
                        Diagnostic::error(format!("use of undefined loop label `{name}`"))
                            .with_code("E0297")
                            .with_label(
                                lspan,
                                if in_outer_fn {
                                    format!("label `{name}` is outside this closure")
                                } else {
                                    format!("no enclosing loop labeled `{name}`")
                                },
                            );
                    if in_outer_fn {
                        diag = diag.with_help(format!("cannot `{kw}` across a closure boundary"));
                    }
                    self.pkg.diagnostics.push(diag);
                }
            }
        }
    }

    fn check_multi_short_var_decl(
        &mut self,
        id: StmtId,
        names: IdxRange<mink_ast::BindingId>,
        values: IdxRange<ExprId>,
    ) -> bool {
        enum MultiDeclSlot {
            Blank,
            DuplicateInLhs,
            Redeclare(LocalId),
            New,
        }

        let bindings: Vec<(Symbol, Span, SyntaxContext)> = self
            .pkg
            .ast
            .binding_slice(names)
            .iter()
            .map(|&bid| {
                (
                    self.pkg.ast.bindings.name()[bid.index()],
                    self.pkg.ast.bindings.span()[bid.index()],
                    self.pkg.ast.bindings.context()[bid.index()],
                )
            })
            .collect();
        let init_exprs: Vec<ExprId> = self.pkg.ast.expr_slice(values).to_vec();
        let n = bindings.len();
        let m = init_exprs.len();
        let stmt_span = self.pkg.ast.stmt_span(id);

        let mut seen_in_lhs: HashMap<(Symbol, SyntaxContext), Span> = HashMap::new();
        let mut slots = Vec::with_capacity(n);
        let mut new_var_count = 0usize;
        let mut had_dup_lhs = false;

        for &(name, name_span, bctx) in &bindings {
            if name == self.pkg.underscore_sym {
                slots.push(MultiDeclSlot::Blank);
            } else if let Some(&prev_span) = seen_in_lhs.get(&(name, bctx)) {
                let s = self.pkg.interner.resolve(name);
                self.pkg.diagnostics.push(
                    Diagnostic::error(format!("`{s}` repeated on left side of `:=`"))
                        .with_code("E0204")
                        .with_label(name_span, "repeated variable name")
                        .with_secondary_label(prev_span, "first declared here"),
                );
                had_dup_lhs = true;
                slots.push(MultiDeclSlot::DuplicateInLhs);
            } else {
                seen_in_lhs.insert((name, bctx), name_span);
                if self
                    .local_consts
                    .last()
                    .is_some_and(|m| m.contains_key(&(name, bctx)))
                {
                    let s = self.pkg.interner.resolve(name);
                    self.pkg.diagnostics.push(
                        Diagnostic::error(format!("`{s}` is already declared in this block"))
                            .with_code("E0204")
                            .with_label(name_span, "redeclared here"),
                    );
                    had_dup_lhs = true;
                    slots.push(MultiDeclSlot::DuplicateInLhs);
                } else if let Some(prev_lid) = self
                    .scopes
                    .last()
                    .and_then(|s| s.get(&(name, bctx)))
                    .copied()
                {
                    slots.push(MultiDeclSlot::Redeclare(prev_lid));
                } else {
                    new_var_count += 1;
                    slots.push(MultiDeclSlot::New);
                }
            }
        }

        if new_var_count == 0 && !had_dup_lhs && (m == 1 || m == n) {
            self.pkg.diagnostics.push(
                Diagnostic::error("no new variables on left side of `:=`")
                    .with_code("E0204")
                    .with_label(
                        stmt_span,
                        "at least one non-`_` variable must be newly declared in this block",
                    )
                    .with_help("use `=` instead of `:=` to assign to existing variables"),
            );
        }

        // Check RHS BEFORE adding any `New` variables to the current scope.
        let slot_tys: Vec<TyId> = if m == 1 && n >= 2 {
            let rhs = init_exprs[0];
            let rhs_span = self.pkg.ast.expr_span(rhs);
            let rhs_ty = self.check_expr(rhs, None);
            let rhs_ty = self.resolve_ty(rhs_ty);
            let rhs_p = self.peel_ty(rhs_ty);
            match self.pkg.types.kind(rhs_p).clone() {
                TyKind::Tuple(elems) if elems.len() == n => {
                    for (i, &elem_ty) in elems.iter().enumerate() {
                        if elem_ty == TyId::UNIT {
                            self.pkg.diagnostics.push(
                                Diagnostic::error("cannot bind a void expression to a variable")
                                    .with_code("E0203")
                                    .with_label(rhs_span, "tuple element has no value"),
                            );
                        }
                        if let MultiDeclSlot::Redeclare(prev_lid) = slots[i] {
                            let existing_ty = self.resolve_ty(self.locals[prev_lid.index()].ty);
                            if let Err((exp, got)) = self.unify(existing_ty, elem_ty) {
                                let name_span = bindings[i].1;
                                let prev_span = self.locals[prev_lid.index()].span;
                                let exp_s = self.pkg.ty_name(exp);
                                let got_s = self.pkg.ty_name(got);
                                self.pkg.diagnostics.push(
                                    Diagnostic::error(format!(
                                        "mismatched types: expected `{exp_s}`, found `{got_s}`"
                                    ))
                                    .with_code("E0206")
                                    .with_label(
                                        name_span,
                                        format!("expected `{exp_s}`, found `{got_s}`"),
                                    )
                                    .with_secondary_label(
                                        prev_span,
                                        format!("variable declared here with type `{exp_s}`"),
                                    ),
                                );
                            }
                        }
                    }
                    elems
                }
                TyKind::Tuple(elems) => {
                    self.pkg.diagnostics.push(
                        Diagnostic::error(format!(
                            "cannot unpack {}-element tuple into {n} variables",
                            elems.len()
                        ))
                        .with_code("E0298")
                        .with_label(
                            rhs_span,
                            format!(
                                "expected a {n}-element tuple, found {} elements",
                                elems.len()
                            ),
                        ),
                    );
                    (0..n)
                        .map(|i| elems.get(i).copied().unwrap_or(TyId::ERROR))
                        .collect()
                }
                TyKind::Error => vec![TyId::ERROR; n],
                _ => {
                    let ty_s = self.pkg.ty_name(rhs_ty);
                    self.pkg.diagnostics.push(
                        Diagnostic::error(format!(
                            "cannot destructure non-tuple type `{ty_s}` into {n} variables"
                        ))
                        .with_code("E0298")
                        .with_label(rhs_span, format!("expected a {n}-element tuple")),
                    );
                    vec![TyId::ERROR; n]
                }
            }
        } else if m == n {
            let mut tys = Vec::with_capacity(n);
            for (i, &rhs_i) in init_exprs.iter().enumerate() {
                match slots[i] {
                    MultiDeclSlot::Redeclare(prev_lid) => {
                        let existing_ty = self.resolve_ty(self.locals[prev_lid.index()].ty);
                        let actual = self.check_expr(rhs_i, Some(existing_ty));
                        if let Err((exp, got)) = self.check_assignable(rhs_i, existing_ty, actual) {
                            let rspan = self.pkg.ast.expr_span(rhs_i);
                            let prev_span = self.locals[prev_lid.index()].span;
                            let exp_s = self.pkg.ty_name(exp);
                            let got_s = self.pkg.ty_name(got);
                            self.pkg.diagnostics.push(
                                Diagnostic::error(format!(
                                    "mismatched types: expected `{exp_s}`, found `{got_s}`"
                                ))
                                .with_code("E0206")
                                .with_label(rspan, format!("expected `{exp_s}`, found `{got_s}`"))
                                .with_secondary_label(
                                    prev_span,
                                    format!("variable declared here with type `{exp_s}`"),
                                ),
                            );
                        }
                        tys.push(existing_ty);
                    }
                    MultiDeclSlot::New | MultiDeclSlot::DuplicateInLhs | MultiDeclSlot::Blank => {
                        let actual = self.check_expr(rhs_i, None);
                        if actual == TyId::UNIT {
                            let rspan = self.pkg.ast.expr_span(rhs_i);
                            self.pkg.diagnostics.push(
                                Diagnostic::error("cannot bind a void expression to a variable")
                                    .with_code("E0203")
                                    .with_label(rspan, "expression has no value"),
                            );
                        }
                        tys.push(actual);
                    }
                }
            }
            tys
        } else {
            self.pkg.diagnostics.push(
                Diagnostic::error(format!(
                    "assignment mismatch: {n} variable(s) but {m} value(s)"
                ))
                .with_code("E0298")
                .with_label(
                    stmt_span,
                    if n == 1 {
                        "expected 1 value".to_owned()
                    } else {
                        format!("expected {n} value(s) or a {n}-element tuple")
                    },
                ),
            );
            for &e in &init_exprs {
                let _ = self.check_expr(e, None);
            }
            vec![TyId::ERROR; n]
        };

        let mut resolved_locals = Vec::with_capacity(n);
        for i in 0..n {
            match slots[i] {
                MultiDeclSlot::Blank | MultiDeclSlot::DuplicateInLhs => {
                    resolved_locals.push(None);
                }
                MultiDeclSlot::Redeclare(prev_lid) => {
                    resolved_locals.push(Some(MultiDeclBinding {
                        local: prev_lid,
                        is_new: false,
                    }));
                }
                MultiDeclSlot::New => {
                    let (name, name_span, bctx) = bindings[i];
                    let lid = self.define_local(name, slot_tys[i], name_span);
                    if let Some(scope) = self.scopes.last_mut() {
                        scope.insert((name, bctx), lid);
                    }
                    resolved_locals.push(Some(MultiDeclBinding {
                        local: lid,
                        is_new: true,
                    }));
                }
            }
        }
        self.pkg.stmt_multi_locals[id.index()] = Some(resolved_locals);
        false
    }

    fn check_assign_target(&mut self, target: ExprId) -> AssignTargetKind {
        if matches!(
            self.pkg.ast.expr_kind(target),
            ExprKind::Ident(sym) if sym == self.pkg.underscore_sym
        ) {
            return AssignTargetKind::Blank;
        }
        if let ExprKind::Index { base, index } = self.pkg.ast.expr_kind(target) {
            let base_ty = self.check_expr(base, None);
            let base_ty = self.resolve_ty(base_ty);
            let base_p = self.peel_ty(base_ty);
            return match *self.pkg.types.kind(base_p) {
                TyKind::Map(k_ty, v_ty) => {
                    let actual_k = self.check_expr(index, Some(k_ty));
                    if let Err((exp, got)) = self.unify(k_ty, actual_k) {
                        let idx_span = self.pkg.ast.expr_span(index);
                        let exp_s = self.pkg.ty_name(exp);
                        let got_s = self.pkg.ty_name(got);
                        self.pkg.diagnostics.push(
                            Diagnostic::error(format!(
                                "mismatched map key type: expected `{exp_s}`, found `{got_s}`"
                            ))
                            .with_code("E0206")
                            .with_label(idx_span, format!("expected `{exp_s}`, found `{got_s}`")),
                        );
                    }
                    self.pkg.expr_types[target.index()] = v_ty;
                    self.touched_exprs.push(target);
                    AssignTargetKind::MapIndex { val_ty: v_ty }
                }
                TyKind::Slice(elem_ty) => {
                    let idx_ty = self.check_expr(index, Some(TyId::INT));
                    if let Err((exp, got)) = self.unify(TyId::INT, idx_ty) {
                        let idx_span = self.pkg.ast.expr_span(index);
                        let exp_s = self.pkg.ty_name(exp);
                        let got_s = self.pkg.ty_name(got);
                        self.pkg.diagnostics.push(
                            Diagnostic::error(format!(
                                "slice index must be `int`, found `{got_s}`"
                            ))
                            .with_code("E0206")
                            .with_label(idx_span, format!("expected `{exp_s}`, found `{got_s}`")),
                        );
                    }
                    self.pkg.expr_types[target.index()] = elem_ty;
                    self.touched_exprs.push(target);
                    AssignTargetKind::Place { ty: elem_ty }
                }
                TyKind::Array(elem_ty, _) => {
                    let idx_ty = self.check_expr(index, Some(TyId::INT));
                    if let Err((exp, got)) = self.unify(TyId::INT, idx_ty) {
                        let idx_span = self.pkg.ast.expr_span(index);
                        let exp_s = self.pkg.ty_name(exp);
                        let got_s = self.pkg.ty_name(got);
                        self.pkg.diagnostics.push(
                            Diagnostic::error(format!(
                                "array index must be `int`, found `{got_s}`"
                            ))
                            .with_code("E0206")
                            .with_label(idx_span, format!("expected `{exp_s}`, found `{got_s}`")),
                        );
                    }
                    if !self.is_addressable(base) {
                        let span = self.pkg.ast.expr_span(target);
                        self.pkg.diagnostics.push(
                            Diagnostic::error("invalid assignment target")
                                .with_code("E0224")
                                .with_label(
                                    span,
                                    "cannot assign to element of non-addressable array",
                                ),
                        );
                        return AssignTargetKind::Invalid;
                    }
                    self.pkg.expr_types[target.index()] = elem_ty;
                    self.touched_exprs.push(target);
                    AssignTargetKind::Place { ty: elem_ty }
                }
                TyKind::String => {
                    let idx_ty = self.check_expr(index, Some(TyId::INT));
                    if let Err((exp, got)) = self.unify(TyId::INT, idx_ty) {
                        let idx_span = self.pkg.ast.expr_span(index);
                        let exp_s = self.pkg.ty_name(exp);
                        let got_s = self.pkg.ty_name(got);
                        self.pkg.diagnostics.push(
                            Diagnostic::error(format!(
                                "string index must be `int`, found `{got_s}`"
                            ))
                            .with_code("E0206")
                            .with_label(idx_span, format!("expected `{exp_s}`, found `{got_s}`")),
                        );
                    }
                    let span = self.pkg.ast.expr_span(target);
                    self.pkg.diagnostics.push(
                        Diagnostic::error("invalid assignment target")
                            .with_code("E0224")
                            .with_label(span, "cannot assign to this expression"),
                    );
                    AssignTargetKind::Invalid
                }
                TyKind::Error => {
                    let _ = self.check_expr(index, None);
                    AssignTargetKind::Invalid
                }
                _ => {
                    let _ = self.check_expr(index, None);
                    let ts = self.pkg.ty_name(base_ty);
                    let span = self.pkg.ast.expr_span(target);
                    self.pkg.diagnostics.push(
                        Diagnostic::error(format!("cannot index into type `{ts}`"))
                            .with_code("E0264")
                            .with_label(
                                span,
                                "expected a slice `[]T`, array `[N]T`, `string`, or `map[K]V`",
                            ),
                    );
                    AssignTargetKind::Invalid
                }
            };
        }

        if let ExprKind::GenericInst { base, args } = self.pkg.ast.expr_kind(target)
            && args.len() == 1
            && !self.is_generic_inst_func_base(base)
            && self.extract_type_receiver(base).is_none()
        {
            let base_ty = self.check_expr(base, None);
            let base_ty = self.resolve_ty(base_ty);
            let base_p = self.peel_ty(base_ty);
            return match *self.pkg.types.kind(base_p) {
                TyKind::Map(_, v_ty) => {
                    if self
                        .try_check_generic_inst_as_index(target, base_ty, args)
                        .is_some()
                    {
                        self.pkg.expr_types[target.index()] = v_ty;
                        self.touched_exprs.push(target);
                        AssignTargetKind::MapIndex { val_ty: v_ty }
                    } else {
                        let span = self.pkg.ast.expr_span(target);
                        self.pkg.diagnostics.push(
                            Diagnostic::error(
                                "generic instantiation cannot be used as a value by itself",
                            )
                            .with_code("E0214")
                            .with_label(span, "call this function or construct a variant/struct"),
                        );
                        AssignTargetKind::Invalid
                    }
                }
                TyKind::Slice(elem_ty) => {
                    if self
                        .try_check_generic_inst_as_index(target, base_ty, args)
                        .is_some()
                    {
                        self.pkg.expr_types[target.index()] = elem_ty;
                        self.touched_exprs.push(target);
                        AssignTargetKind::Place { ty: elem_ty }
                    } else {
                        let span = self.pkg.ast.expr_span(target);
                        self.pkg.diagnostics.push(
                            Diagnostic::error(
                                "generic instantiation cannot be used as a value by itself",
                            )
                            .with_code("E0214")
                            .with_label(span, "call this function or construct a variant/struct"),
                        );
                        AssignTargetKind::Invalid
                    }
                }
                TyKind::Array(elem_ty, _) => {
                    if self
                        .try_check_generic_inst_as_index(target, base_ty, args)
                        .is_some()
                    {
                        if !self.is_addressable(base) {
                            let span = self.pkg.ast.expr_span(target);
                            self.pkg.diagnostics.push(
                                Diagnostic::error("invalid assignment target")
                                    .with_code("E0224")
                                    .with_label(
                                        span,
                                        "cannot assign to element of non-addressable array",
                                    ),
                            );
                            return AssignTargetKind::Invalid;
                        }
                        self.pkg.expr_types[target.index()] = elem_ty;
                        self.touched_exprs.push(target);
                        AssignTargetKind::Place { ty: elem_ty }
                    } else {
                        let span = self.pkg.ast.expr_span(target);
                        self.pkg.diagnostics.push(
                            Diagnostic::error(
                                "generic instantiation cannot be used as a value by itself",
                            )
                            .with_code("E0214")
                            .with_label(span, "call this function or construct a variant/struct"),
                        );
                        AssignTargetKind::Invalid
                    }
                }
                TyKind::String => {
                    let _ = self.try_check_generic_inst_as_index(target, base_ty, args);
                    let span = self.pkg.ast.expr_span(target);
                    self.pkg.diagnostics.push(
                        Diagnostic::error("invalid assignment target")
                            .with_code("E0224")
                            .with_label(span, "cannot assign to this expression"),
                    );
                    AssignTargetKind::Invalid
                }
                TyKind::Error => {
                    self.recover_error_generic_inst_as_index(target, args);
                    AssignTargetKind::Invalid
                }
                _ => {
                    let span = self.pkg.ast.expr_span(target);
                    self.pkg.diagnostics.push(
                        Diagnostic::error(
                            "generic instantiation cannot be used as a value by itself",
                        )
                        .with_code("E0214")
                        .with_label(span, "call this function or construct a variant/struct"),
                    );
                    AssignTargetKind::Invalid
                }
            };
        }

        let target_ty = self.check_expr(target, None);
        if target_ty == TyId::ERROR {
            return AssignTargetKind::Invalid;
        }
        if !self.is_addressable(target) {
            let span = self.pkg.ast.expr_span(target);
            self.pkg.diagnostics.push(
                Diagnostic::error("invalid assignment target")
                    .with_code("E0224")
                    .with_label(span, "cannot assign to this expression"),
            );
            return AssignTargetKind::Invalid;
        }
        AssignTargetKind::Place {
            ty: self.resolve_ty(target_ty),
        }
    }

    fn is_generic_inst_func_base(&self, base: ExprId) -> bool {
        match self.pkg.ast.expr_kind(base) {
            ExprKind::Ident(sym)
                if !self.has_value_binding(sym, self.pkg.ast.expr_context(base)) =>
            {
                self.pkg.func_by_name.contains_key(&(self.cur_pkg(), sym))
            }
            ExprKind::Field {
                base: pkg_base,
                field,
                ..
            } => {
                if let ExprKind::Ident(pkg_alias) = self.pkg.ast.expr_kind(pkg_base)
                    && !self.has_value_binding(pkg_alias, self.pkg.ast.expr_context(pkg_base))
                    && !self.has_type_param(pkg_alias)
                    && let Some(target_pkg) = self
                        .pkg
                        .lookup_import(self.pkg.ast.expr_span(pkg_base).file, pkg_alias)
                {
                    self.pkg.func_by_name.contains_key(&(target_pkg, field))
                } else {
                    false
                }
            }
            _ => false,
        }
    }

    fn check_multi_assign(
        &mut self,
        id: StmtId,
        targets: IdxRange<ExprId>,
        values: IdxRange<ExprId>,
    ) -> bool {
        let target_exprs: Vec<ExprId> = self.pkg.ast.expr_slice(targets).to_vec();
        let value_exprs: Vec<ExprId> = self.pkg.ast.expr_slice(values).to_vec();
        let n = target_exprs.len();
        let m = value_exprs.len();
        let stmt_span = self.pkg.ast.stmt_span(id);

        let target_infos: Vec<AssignTargetKind> = target_exprs
            .iter()
            .map(|&t| self.check_assign_target(t))
            .collect();

        if m == 1 && n >= 2 {
            let rhs = value_exprs[0];
            let rhs_span = self.pkg.ast.expr_span(rhs);
            let rhs_ty = self.check_expr(rhs, None);
            let rhs_ty = self.resolve_ty(rhs_ty);
            let rhs_p = self.peel_ty(rhs_ty);
            match self.pkg.types.kind(rhs_p).clone() {
                TyKind::Tuple(elems) if elems.len() == n => {
                    for (i, &elem_ty) in elems.iter().enumerate() {
                        let tspan = self.pkg.ast.expr_span(target_exprs[i]);
                        match target_infos[i] {
                            AssignTargetKind::Blank | AssignTargetKind::Invalid => {}
                            AssignTargetKind::MapIndex { val_ty } => {
                                if let Err((exp, got)) = self.unify(val_ty, elem_ty) {
                                    let exp_s = self.pkg.ty_name(exp);
                                    let got_s = self.pkg.ty_name(got);
                                    self.pkg.diagnostics.push(
                                        Diagnostic::error(format!(
                                            "mismatched map value type: expected `{exp_s}`, found `{got_s}`"
                                        ))
                                        .with_code("E0206")
                                        .with_label(
                                            rhs_span,
                                            format!("expected `{exp_s}`, found `{got_s}`"),
                                        )
                                        .with_secondary_label(
                                            tspan,
                                            format!("map value has type `{exp_s}`"),
                                        ),
                                    );
                                }
                            }
                            AssignTargetKind::Place { ty } => {
                                if let Err((exp, got)) = self.unify(ty, elem_ty) {
                                    let exp_s = self.pkg.ty_name(exp);
                                    let got_s = self.pkg.ty_name(got);
                                    self.pkg.diagnostics.push(
                                        Diagnostic::error(format!(
                                            "mismatched types: expected `{exp_s}`, found `{got_s}`"
                                        ))
                                        .with_code("E0206")
                                        .with_label(
                                            rhs_span,
                                            format!("expected `{exp_s}`, found `{got_s}`"),
                                        )
                                        .with_secondary_label(
                                            tspan,
                                            format!("assignment target has type `{exp_s}`"),
                                        ),
                                    );
                                }
                            }
                        }
                    }
                }
                TyKind::Tuple(elems) => {
                    self.pkg.diagnostics.push(
                        Diagnostic::error(format!(
                            "cannot unpack {}-element tuple into {n} targets",
                            elems.len()
                        ))
                        .with_code("E0298")
                        .with_label(
                            rhs_span,
                            format!(
                                "expected a {n}-element tuple, found {} elements",
                                elems.len()
                            ),
                        ),
                    );
                }
                TyKind::Error => {}
                _ => {
                    let ty_s = self.pkg.ty_name(rhs_ty);
                    self.pkg.diagnostics.push(
                        Diagnostic::error(format!(
                            "cannot unpack non-tuple type `{ty_s}` into {n} targets"
                        ))
                        .with_code("E0298")
                        .with_label(rhs_span, format!("expected a {n}-element tuple")),
                    );
                }
            }
        } else if m == n {
            for (i, &rhs_i) in value_exprs.iter().enumerate() {
                match target_infos[i] {
                    AssignTargetKind::Blank | AssignTargetKind::Invalid => {
                        let _ = self.check_expr(rhs_i, None);
                    }
                    AssignTargetKind::MapIndex { val_ty } => {
                        let actual = self.check_expr(rhs_i, Some(val_ty));
                        if let Err((exp, got)) = self.check_assignable(rhs_i, val_ty, actual) {
                            let val_span = self.pkg.ast.expr_span(rhs_i);
                            let exp_s = self.pkg.ty_name(exp);
                            let got_s = self.pkg.ty_name(got);
                            self.pkg.diagnostics.push(
                                Diagnostic::error(format!(
                                    "mismatched map value type: expected `{exp_s}`, found `{got_s}`"
                                ))
                                .with_code("E0206")
                                .with_label(
                                    val_span,
                                    format!("expected `{exp_s}`, found `{got_s}`"),
                                ),
                            );
                        }
                    }
                    AssignTargetKind::Place { ty } => {
                        let actual = self.check_expr(rhs_i, Some(ty));
                        if let Err((exp, got)) = self.check_assignable(rhs_i, ty, actual) {
                            let val_span = self.pkg.ast.expr_span(rhs_i);
                            let target_span = self.pkg.ast.expr_span(target_exprs[i]);
                            let exp_s = self.pkg.ty_name(exp);
                            let got_s = self.pkg.ty_name(got);
                            self.pkg.diagnostics.push(
                                Diagnostic::error(format!(
                                    "mismatched types: expected `{exp_s}`, found `{got_s}`"
                                ))
                                .with_code("E0206")
                                .with_label(
                                    val_span,
                                    format!("expected `{exp_s}`, found `{got_s}`"),
                                )
                                .with_secondary_label(
                                    target_span,
                                    format!("assignment target has type `{exp_s}`"),
                                ),
                            );
                        }
                    }
                }
            }
        } else {
            self.pkg.diagnostics.push(
                Diagnostic::error(format!(
                    "assignment mismatch: {n} target(s) but {m} value(s)"
                ))
                .with_code("E0298")
                .with_label(
                    stmt_span,
                    if n == 1 {
                        "expected 1 value".to_owned()
                    } else {
                        format!("expected {n} value(s) or a {n}-element tuple")
                    },
                ),
            );
            for &v in &value_exprs {
                let _ = self.check_expr(v, None);
            }
        }
        false
    }

    fn contains_break_for(
        &self,
        id: StmtId,
        target_label: Option<(Symbol, SyntaxContext)>,
        nesting: u32,
    ) -> bool {
        match self.pkg.ast.stmt_kind(id) {
            StmtKind::Break(None) => nesting == 0,
            StmtKind::Break(Some((sym, _))) => {
                target_label == Some((sym, self.pkg.ast.stmt_context(id)))
            }
            StmtKind::Continue(_) => false,
            StmtKind::Block(range) => self
                .pkg
                .ast
                .stmt_slice(range)
                .iter()
                .any(|&s| self.contains_break_for(s, target_label, nesting)),
            StmtKind::If {
                then_block,
                else_branch,
                ..
            } => {
                self.contains_break_for(then_block, target_label, nesting)
                    || else_branch
                        .is_some_and(|eb| self.contains_break_for(eb, target_label, nesting))
            }
            StmtKind::Match { arms, .. } => self.pkg.ast.match_arm_slice(arms).iter().any(|&a| {
                self.contains_break_for(
                    self.pkg.ast.match_arms.body()[a.index()],
                    target_label,
                    nesting,
                )
            }),
            StmtKind::Select { arms } => self.pkg.ast.select_arm_slice(arms).iter().any(|&a| {
                self.contains_break_for(
                    self.pkg.ast.select_arms.body()[a.index()],
                    target_label,
                    nesting,
                )
            }),
            StmtKind::For { body, .. } | StmtKind::ForRange { body, .. } => {
                target_label.is_some() && self.contains_break_for(body, target_label, nesting + 1)
            }
            StmtKind::Labeled { label, body, .. } => {
                if target_label == Some((label, self.pkg.ast.stmt_context(id))) {
                    return false;
                }
                self.contains_break_for(body, target_label, nesting)
            }
            _ => false,
        }
    }

    fn finalize_deferred_guard_budgets(&mut self) {
        for check in std::mem::take(&mut self.deferred_guard_budget_checks) {
            if !crate::patterns::check_guard_or_backtrack_budget(
                &self.pkg.pattern_resolutions,
                check.pat,
            ) {
                let pat_span = self.pkg.ast.pattern_span(check.pat);
                let guard_span = self.pkg.ast.expr_span(check.guard_expr);
                self.pending_spliced_diags.push((
                    check.diag_pos,
                    check.seq,
                    Diagnostic::error(
                        "guarded match arm exceeds overlapping OR-pattern backtracking limit",
                    )
                    .with_code("E0413")
                    .with_label(
                        pat_span,
                        format!(
                            "overlapping OR-patterns require more than {} backtracking splits",
                            crate::patterns::MAX_GUARD_OR_BACKTRACK_BUDGET
                        ),
                    )
                    .with_secondary_label(
                        guard_span,
                        "guard requires backtracking across overlapping alternatives",
                    )
                    .with_help(
                        "split this arm into separate match arms or make OR-pattern alternatives disjoint",
                    ),
                ));
            }
        }
    }

    fn finalize_deferred_exhaust_and_returns(&mut self) {
        let mut deferred_diags = std::mem::take(&mut self.pending_spliced_diags);
        let mut match_exhaustive: HashMap<StmtId, bool> = HashMap::new();

        for check in std::mem::take(&mut self.deferred_exhaust_checks) {
            self.current_span = check.match_span;
            let final_scrutinee = self.resolve_ty(check.scrutinee_ty);
            let mut local_diags = DiagnosticBag::new();
            let exhaustive = exhaust::check_exhaustiveness(
                self.pkg.ast,
                final_scrutinee,
                check.match_span,
                check.arms,
                &self.pkg.pattern_resolutions,
                &mut self.pkg.types,
                &self.pkg.structs,
                &self.pkg.enums,
                &self.pkg.newtypes,
                &self.pkg.impls,
                self.pkg.interner,
                &mut local_diags,
            );
            match_exhaustive.insert(check.stmt_id, exhaustive);
            for d in local_diags.into_diagnostics() {
                deferred_diags.push((check.diag_pos, check.seq, d));
            }
        }

        for check in std::mem::take(&mut self.deferred_return_checks) {
            let ret_ty = self.resolve_ty(check.return_ty);
            if ret_ty == TyId::UNIT || ret_ty == TyId::ERROR {
                continue;
            }
            if !self.stmt_definitely_returns(check.body, &match_exhaustive) {
                let ret_name = self.pkg.ty_name(ret_ty);
                let body_span = self.pkg.ast.stmt_span(check.body);
                let diag = match check.fn_name {
                    Some(fn_sym) => {
                        let fn_name = self.pkg.interner.resolve(fn_sym);
                        Diagnostic::error(format!(
                            "function `{fn_name}` does not return a value on all paths"
                        ))
                        .with_code("E0210")
                        .with_label(
                            check.return_span,
                            format!("expected return type `{ret_name}`"),
                        )
                        .with_secondary_label(
                            body_span,
                            "control flow can reach end of function body",
                        )
                        .with_help(
                            "add an explicit `return` statement (Mink has no implicit returns)",
                        )
                    }
                    None => Diagnostic::error("closure does not return a value on all paths")
                        .with_code("E0210")
                        .with_label(
                            check.return_span,
                            format!("expected return type `{ret_name}`"),
                        )
                        .with_secondary_label(
                            body_span,
                            "control flow can reach end of closure body",
                        )
                        .with_help(
                            "add an explicit `return` statement (Mink has no implicit returns)",
                        ),
                };
                deferred_diags.push((check.diag_pos, check.seq, diag));
            }
        }

        if !deferred_diags.is_empty() {
            deferred_diags.sort_by_key(|(pos, seq, _)| (*pos, *seq));
            for (offset, (pos, _, diag)) in deferred_diags.into_iter().enumerate() {
                let idx = (pos + offset).min(self.pkg.diagnostics.len());
                self.pkg.diagnostics.insert(idx, diag);
            }
        }
    }

    fn stmt_definitely_returns(
        &self,
        id: StmtId,
        match_exhaustive: &HashMap<StmtId, bool>,
    ) -> bool {
        match self.pkg.ast.stmt_kind(id) {
            StmtKind::Block(range) => self
                .pkg
                .ast
                .stmt_slice(range)
                .iter()
                .any(|&sid| self.stmt_definitely_returns(sid, match_exhaustive)),
            StmtKind::Expr(expr) => {
                self.pkg.expr_builtins[expr.index()] == Some(BuiltinCall::Panic)
            }
            StmtKind::Select { arms } => {
                let arm_ids = self.pkg.ast.select_arm_slice(arms);
                !arm_ids.is_empty()
                    && arm_ids.iter().all(|&aid| {
                        let body = self.pkg.ast.select_arms.body()[aid.index()];
                        self.stmt_definitely_returns(body, match_exhaustive)
                    })
            }
            StmtKind::If {
                then_block,
                else_branch,
                ..
            } => {
                self.stmt_definitely_returns(then_block, match_exhaustive)
                    && else_branch
                        .is_some_and(|eb| self.stmt_definitely_returns(eb, match_exhaustive))
            }
            StmtKind::Match { arms, .. } => {
                let exhaustive = match_exhaustive.get(&id).copied().unwrap_or(false);
                exhaustive
                    && self.pkg.ast.match_arm_slice(arms).iter().all(|&aid| {
                        let body = self.pkg.ast.match_arms.body()[aid.index()];
                        self.stmt_definitely_returns(body, match_exhaustive)
                    })
            }
            StmtKind::For { cond, body, .. } => {
                cond.is_none() && !self.contains_break_for(body, None, 0)
            }
            StmtKind::Labeled { label, body, .. } => match self.pkg.ast.stmt_kind(body) {
                StmtKind::For {
                    cond,
                    body: loop_body,
                    ..
                } => {
                    let target_label = if label == self.pkg.underscore_sym {
                        None
                    } else {
                        Some((label, self.pkg.ast.stmt_context(id)))
                    };
                    cond.is_none() && !self.contains_break_for(loop_body, target_label, 0)
                }
                StmtKind::ForRange { .. } => false,
                _ => self.stmt_definitely_returns(body, match_exhaustive),
            },
            StmtKind::Return(_) => true,
            _ => false,
        }
    }

    fn is_addressable(&mut self, id: ExprId) -> bool {
        match self.pkg.ast.expr_kind(id) {
            ExprKind::Ident(_) | ExprKind::SelfValue => {
                matches!(
                    self.pkg.expr_resolutions[id.index()],
                    Some(Resolution::Local(_) | Resolution::Capture { .. } | Resolution::Global(_))
                )
            }
            ExprKind::Unary {
                op: UnaryOp::Deref, ..
            } => true,
            ExprKind::Index { base, .. } => {
                let bty = self.pkg.expr_types[base.index()];
                let bp = self.peel_ty(bty);
                match *self.pkg.types.kind(bp) {
                    TyKind::Slice(_) => true,
                    TyKind::Array(_, _) => self.is_addressable(base),
                    _ => false,
                }
            }
            ExprKind::GenericInst { base, .. }
                if self.pkg.expr_index_insts[id.index()].is_some() =>
            {
                let bty = self.pkg.expr_types[base.index()];
                let bp = self.peel_ty(bty);
                match *self.pkg.types.kind(bp) {
                    TyKind::Slice(_) => true,
                    TyKind::Array(_, _) => self.is_addressable(base),
                    _ => false,
                }
            }
            ExprKind::Field { base, .. } => {
                matches!(
                    self.pkg.expr_resolutions[id.index()],
                    Some(Resolution::Global(_))
                ) || self.pkg.expr_fields[id.index()].is_some_and(|f| f.auto_deref_count > 0)
                    || self.is_addressable(base)
            }
            ExprKind::TupleIndex { base, .. } => {
                self.pkg.expr_tuple_indices[id.index()].is_some_and(|t| t.auto_deref_count > 0)
                    || self.is_addressable(base)
            }
            _ => false,
        }
    }

    fn check_expr(&mut self, id: ExprId, expected: Option<TyId>) -> TyId {
        let prev_span = self.current_span;
        self.current_span = self.pkg.ast.expr_span(id);
        let ty = self.check_expr_inner(id, expected);
        self.current_span = prev_span;
        self.pkg.expr_types[id.index()] = ty;
        self.touched_exprs.push(id);
        ty
    }

    fn check_expr_inner(&mut self, id: ExprId, expected: Option<TyId>) -> TyId {
        match self.pkg.ast.expr_kind(id) {
            ExprKind::IntLit(_) => match expected.map(|t| self.resolve_ty(t)) {
                Some(t) if self.is_int_like(t) => t,
                _ => self.fresh_int_var(),
            },
            ExprKind::RuneLit(cp) => {
                self.rune_lit_exprs.push((id, cp));
                match expected.map(|t| self.resolve_ty(t)) {
                    Some(t)
                        if self.is_int_like(t)
                            && !matches!(self.pkg.types.kind(t), TyKind::IntVar(_)) =>
                    {
                        t
                    }
                    _ => self.fresh_rune_var(),
                }
            }
            ExprKind::FloatLit(_) => match expected.map(|t| self.resolve_ty(t)) {
                Some(t) if self.is_float_like(t) => t,
                _ => self.fresh_float_var(),
            },
            ExprKind::BoolLit(_) => match expected.map(|t| self.resolve_ty(t)) {
                Some(t) if self.peel_ty(t) == TyId::BOOL => t,
                _ => TyId::BOOL,
            },
            ExprKind::StrLit(_) => match expected.map(|t| self.resolve_ty(t)) {
                Some(t) if self.peel_ty(t) == TyId::STRING => t,
                _ => TyId::STRING,
            },
            ExprKind::SelfValue => match self.self_local {
                Some(lid) => {
                    self.pkg.expr_resolutions[id.index()] = Some(Resolution::Local(lid));
                    self.resolve_ty(self.locals[lid.index()].ty)
                }
                None => {
                    let span = self.pkg.ast.expr_span(id);
                    self.pkg.diagnostics.push(
                        Diagnostic::error("`self` is not available in this function")
                            .with_code("E0225")
                            .with_label(span, "function has no `self` receiver"),
                    );
                    TyId::ERROR
                }
            },
            ExprKind::SelfType => {
                let span = self.pkg.ast.expr_span(id);
                self.pkg.diagnostics.push(
                    Diagnostic::error("`Self` is a type and cannot be used as a value")
                        .with_code("E0214")
                        .with_label(span, "expected a value, found type `Self`"),
                );
                TyId::ERROR
            }
            ExprKind::Ident(sym) => self.check_ident(id, sym, expected),
            ExprKind::GenericInst { base, args } => {
                let span = self.pkg.ast.expr_span(id);
                // Allow explicitly instantiated generic function as a first-class function value: `f := Id[int]`.
                let fn_res = match self.pkg.ast.expr_kind(base) {
                    ExprKind::Ident(sym)
                        if !self.has_value_binding(sym, self.pkg.ast.expr_context(base))
                            && !self.has_type_param(sym) =>
                    {
                        self.pkg.func_by_name.get(&(self.cur_pkg(), sym)).copied()
                    }
                    ExprKind::Field {
                        base: pkg_base,
                        field,
                        field_span,
                    } => {
                        if let ExprKind::Ident(pkg_alias) = self.pkg.ast.expr_kind(pkg_base)
                            && !self
                                .has_value_binding(pkg_alias, self.pkg.ast.expr_context(pkg_base))
                            && !self.has_type_param(pkg_alias)
                            && let Some(target_pkg) = self
                                .pkg
                                .lookup_import(self.pkg.ast.expr_span(pkg_base).file, pkg_alias)
                            && let Some(&fid) = self.pkg.func_by_name.get(&(target_pkg, field))
                        {
                            self.pkg.check_exported(
                                self.cur_pkg(),
                                target_pkg,
                                field,
                                field_span,
                                "function",
                            );
                            Some(fid)
                        } else {
                            None
                        }
                    }
                    _ => None,
                };
                if let Some(fid) = fn_res {
                    if self.reject_macro_extern_access(fid, span) {
                        return TyId::ERROR;
                    }
                    self.pkg.demand_item(MacroItemKey::Func(fid));
                    let target = self.pkg.functions[fid.index()].clone();
                    let fn_name = self.pkg.interner.resolve(target.name).to_owned();
                    let targs = self.resolve_explicit_or_inferred_type_args(
                        &target.type_params,
                        Some(args),
                        span,
                        &format!("function `{fn_name}`"),
                    );
                    self.pkg.expr_resolutions[id.index()] = Some(Resolution::Func(fid));
                    self.pkg.expr_call_type_args[id.index()] = targs.clone();
                    let mut overflowed = false;
                    let mut used_impls = Vec::new();
                    let mut param_tys = Vec::with_capacity(target.params.len());
                    for &(_, pty, _) in &target.params {
                        let (sub, ov) = if self.pkg.demand_driven {
                            substitute_ty_checked_with_impls(
                                &mut self.pkg.types,
                                pty,
                                &targs,
                                &self.pkg.impls,
                                &mut used_impls,
                            )
                        } else {
                            substitute_ty_checked(&mut self.pkg.types, pty, &targs, &self.pkg.impls)
                        };
                        if ov {
                            overflowed = true;
                            break;
                        }
                        param_tys.push(sub);
                    }
                    let (ret_ty, ret_ov) = if overflowed {
                        (TyId::ERROR, true)
                    } else if self.pkg.demand_driven {
                        substitute_ty_checked_with_impls(
                            &mut self.pkg.types,
                            target.return_ty,
                            &targs,
                            &self.pkg.impls,
                            &mut used_impls,
                        )
                    } else {
                        substitute_ty_checked(
                            &mut self.pkg.types,
                            target.return_ty,
                            &targs,
                            &self.pkg.impls,
                        )
                    };
                    for u in used_impls {
                        self.pkg.demand_item(MacroItemKey::Impl(u));
                    }
                    if overflowed || ret_ov {
                        self.report_assoc_overflow(span);
                        TyId::ERROR
                    } else {
                        self.pkg.types.func_ty_variadic(
                            param_tys,
                            ret_ty,
                            target.variadic_elem.is_some(),
                        )
                    }
                } else {
                    if self.extract_type_receiver(base).is_none() {
                        let base_ty = self.check_expr(base, None);
                        if let Some(elem_ty) =
                            self.try_check_generic_inst_as_index(id, base_ty, args)
                        {
                            return elem_ty;
                        }
                        if self.resolve_ty(base_ty) == TyId::ERROR {
                            self.recover_error_generic_inst_as_index(id, args);
                            return TyId::ERROR;
                        }
                    }
                    self.pkg.diagnostics.push(
                        Diagnostic::error(
                            "generic instantiation cannot be used as a value by itself",
                        )
                        .with_code("E0214")
                        .with_label(span, "call this function or construct a variant/struct"),
                    );
                    TyId::ERROR
                }
            }
            ExprKind::Tuple(range) => {
                let elem_exprs: Vec<ExprId> = self.pkg.ast.expr_slice(range).to_vec();
                let expected_elems = expected.and_then(|e| {
                    let r = self.resolve_ty(e);
                    match self.pkg.types.kind(r) {
                        TyKind::Tuple(es) if es.len() == elem_exprs.len() => Some(es.clone()),
                        _ => None,
                    }
                });
                let mut elem_tys = Vec::with_capacity(elem_exprs.len());
                for (i, eid) in elem_exprs.into_iter().enumerate() {
                    let exp_i = expected_elems.as_ref().map(|v| v[i]);
                    let actual_i = self.check_expr(eid, exp_i);
                    let final_i = if let Some(exp) = exp_i {
                        match self.check_assignable(eid, exp, actual_i) {
                            Ok(t) => t,
                            Err(_) => actual_i,
                        }
                    } else {
                        actual_i
                    };
                    elem_tys.push(final_i);
                }
                if elem_tys.contains(&TyId::ERROR) {
                    TyId::ERROR
                } else {
                    self.pkg.types.tuple(elem_tys)
                }
            }
            ExprKind::StructLit {
                pkg,
                name,
                name_span,
                type_args,
                fields,
            } => self.check_struct_lit(id, pkg, name, name_span, type_args, fields, expected),
            ExprKind::SliceLit { elem_ty, elems } => self.check_slice_lit(elem_ty, elems),
            ExprKind::ArrayLit {
                len,
                elem_ty,
                elems,
            } => self.check_array_lit(id, len, elem_ty, elems),
            ExprKind::ArrayRepeat { value, len } => {
                self.check_array_repeat(id, value, len, expected)
            }
            ExprKind::MapLit {
                key_ty,
                val_ty,
                entries,
            } => self.check_map_lit(key_ty, val_ty, entries),
            ExprKind::Make { ty, cap } => self.check_make(id, ty, cap),
            ExprKind::Index { base, index } => self.check_index(id, base, index),
            ExprKind::Slice { base, low, high } => self.check_slice_expr(id, base, low, high),
            ExprKind::Field {
                base,
                field,
                field_span,
            } => self.check_field_access(id, base, field, field_span, expected),
            ExprKind::TupleIndex {
                base,
                index,
                index_span,
            } => self.check_tuple_index(id, base, index, index_span),
            ExprKind::MethodCall {
                receiver,
                method,
                method_span,
                type_args,
                args,
            } => {
                self.check_method_call(id, receiver, method, method_span, type_args, args, expected)
            }
            ExprKind::Unary { op, operand } => self.check_unary(op, operand, expected),
            ExprKind::Binary { op, lhs, rhs } => self.check_binary(id, op, lhs, rhs, expected),
            ExprKind::Call { callee, args } => self.check_call(id, callee, args, expected),
            ExprKind::TypeConv { ty, args } => self.check_type_conv(id, ty, args),
            ExprKind::Closure {
                params,
                return_type,
                body,
            } => self.check_closure(id, params, return_type, body),
            ExprKind::MacroCall {
                name, name_span, ..
            } => {
                let mname = self.pkg.interner.resolve(name);
                self.pkg.diagnostics.push(
                    Diagnostic::error(format!("unexpanded macro invocation `{mname}!`"))
                        .with_code("E0270")
                        .with_label(name_span, "macro was not expanded"),
                );
                TyId::ERROR
            }
            ExprKind::Quote { kind, parts } => {
                let span = self.pkg.ast.expr_span(id);
                let unquotes: Vec<ExprId> = self
                    .pkg
                    .ast
                    .quote_part_slice(parts)
                    .iter()
                    .filter_map(|&pid| match self.pkg.ast.quote_part_kind(pid) {
                        mink_ast::QuotePartKind::Unquote(e) => Some(e),
                        mink_ast::QuotePartKind::Literal(_) => None,
                    })
                    .collect();
                if !self.pkg.macro_mode {
                    self.pkg.diagnostics.push(
                        Diagnostic::error(format!(
                            "`{}` expression can only be used inside a `macro`",
                            kind.as_str()
                        ))
                        .with_code("E0276")
                        .with_label(span, "not available at runtime"),
                    );
                    for uexpr in unquotes {
                        let _ = self.check_expr(uexpr, None);
                    }
                    return TyId::ERROR;
                }
                for uexpr in unquotes {
                    let _ = self.check_expr(uexpr, None);
                }
                self.quote_exprs.push(id);
                TyId::AST
            }
            ExprKind::Recv(inner) => {
                let ch_ty = self.check_expr(inner, None);
                let ch_ty = self.resolve_ty(ch_ty);
                let ch_p = self.peel_ty(ch_ty);
                match *self.pkg.types.kind(ch_p) {
                    TyKind::Chan(elem_ty) => self.pkg.types.option_ty(elem_ty),
                    TyKind::Error => TyId::ERROR,
                    _ => {
                        let span = self.pkg.ast.expr_span(inner);
                        let ts = self.pkg.ty_name(ch_ty);
                        self.pkg.diagnostics.push(
                            Diagnostic::error(format!(
                                "cannot receive from non-channel type `{ts}`"
                            ))
                            .with_code("E0281")
                            .with_label(span, "expected a channel `chan T`"),
                        );
                        TyId::ERROR
                    }
                }
            }
            ExprKind::Try(inner) => self.check_try(id, inner),
            ExprKind::Spread(inner) => {
                let _ = self.check_expr(inner, None);
                let span = self.pkg.ast.expr_span(id);
                self.pkg.diagnostics.push(
                    Diagnostic::error(
                        "`...` spread is only allowed as the final argument to a variadic function",
                    )
                    .with_code("E0299")
                    .with_label(span, "unexpected `...` spread here"),
                );
                TyId::ERROR
            }
            ExprKind::Error => TyId::ERROR,
        }
    }

    fn check_slice_lit(&mut self, elem_ty_id: TypeId, elems: IdxRange<ExprId>) -> TyId {
        let scope = self.fn_type_scope();
        let elem_ty = self.pkg.resolve_type(elem_ty_id, &scope);
        let elem_ids: Vec<ExprId> = self.pkg.ast.expr_slice(elems).to_vec();
        for eid in elem_ids {
            let actual = self.check_expr(eid, Some(elem_ty));
            if let Err((exp, got)) = self.check_assignable(eid, elem_ty, actual) {
                let span = self.pkg.ast.expr_span(eid);
                let exp_s = self.pkg.ty_name(exp);
                let got_s = self.pkg.ty_name(got);
                self.pkg.diagnostics.push(
                    Diagnostic::error(format!(
                        "mismatched slice element type: expected `{exp_s}`, found `{got_s}`"
                    ))
                    .with_code("E0206")
                    .with_label(span, format!("expected `{exp_s}`, found `{got_s}`")),
                );
            }
        }
        if elem_ty == TyId::ERROR {
            TyId::ERROR
        } else {
            self.pkg.types.slice_ty(elem_ty)
        }
    }

    fn check_array_lit(
        &mut self,
        expr_id: ExprId,
        len_expr: Option<ExprId>,
        elem_ty_id: TypeId,
        elems: IdxRange<ExprId>,
    ) -> TyId {
        let scope = self.fn_type_scope();
        let elem_ty = self.pkg.resolve_type(elem_ty_id, &scope);
        let elem_ids: Vec<ExprId> = self.pkg.ast.expr_slice(elems).to_vec();
        for &eid in &elem_ids {
            let actual = self.check_expr(eid, Some(elem_ty));
            if let Err((exp, got)) = self.check_assignable(eid, elem_ty, actual) {
                let span = self.pkg.ast.expr_span(eid);
                let exp_s = self.pkg.ty_name(exp);
                let got_s = self.pkg.ty_name(got);
                self.pkg.diagnostics.push(
                    Diagnostic::error(format!(
                        "mismatched array element type: expected `{exp_s}`, found `{got_s}`"
                    ))
                    .with_code("E0206")
                    .with_label(span, format!("expected `{exp_s}`, found `{got_s}`")),
                );
            }
        }
        let span = self.pkg.ast.expr_span(expr_id);
        let n = match len_expr {
            Some(le) => {
                let Some(expected_n) =
                    self.pkg
                        .eval_array_len(self.cur_pkg(), le, &scope.local_consts, &scope.params)
                else {
                    return TyId::ERROR;
                };
                if elem_ids.len() as u64 != expected_n {
                    self.pkg.diagnostics.push(
                        Diagnostic::error(format!(
                            "array literal expects {expected_n} element(s), found {}",
                            elem_ids.len()
                        ))
                        .with_code("E0404")
                        .with_label(span, format!("expected exactly {expected_n} element(s)"))
                        .with_help(
                            "Mink does not zero-initialize arrays; specify every element or use `[val; N]`",
                        ),
                    );
                }
                expected_n
            }
            None => elem_ids.len() as u64,
        };
        if elem_ty == TyId::ERROR {
            TyId::ERROR
        } else {
            let arr_ty = self.pkg.types.array_ty(elem_ty, n);
            self.body_array_checks
                .push((self.pkg.active_macro_item, arr_ty, span));
            arr_ty
        }
    }

    fn check_array_repeat(
        &mut self,
        expr_id: ExprId,
        value: ExprId,
        count: ExprId,
        expected: Option<TyId>,
    ) -> TyId {
        let local_consts = self.visible_local_consts_map();
        let len_opt =
            self.pkg
                .eval_array_len(self.cur_pkg(), count, &local_consts, &self.func.type_params);
        let exp_elem = expected.and_then(|e| {
            let ep = self.peel_ty(e);
            match *self.pkg.types.kind(ep) {
                TyKind::Array(elem, _) => Some(elem),
                _ => None,
            }
        });
        let actual_elem = self.check_expr(value, exp_elem);
        let elem_ty = if let Some(exp) = exp_elem {
            match self.check_assignable(value, exp, actual_elem) {
                Ok(t) => t,
                Err((e, got)) => {
                    let vspan = self.pkg.ast.expr_span(value);
                    let exp_s = self.pkg.ty_name(e);
                    let got_s = self.pkg.ty_name(got);
                    self.pkg.diagnostics.push(
                        Diagnostic::error(format!(
                            "mismatched array element type: expected `{exp_s}`, found `{got_s}`"
                        ))
                        .with_code("E0206")
                        .with_label(vspan, format!("expected `{exp_s}`, found `{got_s}`")),
                    );
                    e
                }
            }
        } else {
            actual_elem
        };
        let Some(n) = len_opt else {
            return TyId::ERROR;
        };
        if elem_ty == TyId::ERROR {
            TyId::ERROR
        } else {
            let span = self.pkg.ast.expr_span(expr_id);
            let arr_ty = self.pkg.types.array_ty(elem_ty, n);
            self.body_array_checks
                .push((self.pkg.active_macro_item, arr_ty, span));
            arr_ty
        }
    }

    fn check_map_lit(
        &mut self,
        key_ty_id: TypeId,
        val_ty_id: TypeId,
        entries: IdxRange<mink_ast::MapEntryId>,
    ) -> TyId {
        let scope = self.fn_type_scope();
        let key_ty = self.pkg.resolve_type(key_ty_id, &scope);
        let val_ty = self.pkg.resolve_type(val_ty_id, &scope);
        let key_p = self.peel_ty(key_ty);
        if key_ty != TyId::ERROR && !self.pkg.types.is_map_key(key_p) {
            let ks = self.pkg.ty_name(key_ty);
            let kspan = self.pkg.ast.type_span(key_ty_id);
            self.pkg.diagnostics.push(
                Diagnostic::error(format!("type `{ks}` cannot be used as a map key"))
                    .with_code("E0262")
                    .with_label(kspan, "map keys must be integer, `bool`, or `string`"),
            );
        }
        let entry_ids: Vec<_> = self.pkg.ast.map_entry_slice(entries).to_vec();
        for eid in entry_ids {
            let k_expr = self.pkg.ast.map_entries.key()[eid.index()];
            let v_expr = self.pkg.ast.map_entries.value()[eid.index()];
            let ak = self.check_expr(k_expr, Some(key_ty));
            if let Err((exp, got)) = self.unify(key_ty, ak) {
                let span = self.pkg.ast.expr_span(k_expr);
                let exp_s = self.pkg.ty_name(exp);
                let got_s = self.pkg.ty_name(got);
                self.pkg.diagnostics.push(
                    Diagnostic::error(format!(
                        "mismatched map key type: expected `{exp_s}`, found `{got_s}`"
                    ))
                    .with_code("E0206")
                    .with_label(span, format!("expected `{exp_s}`, found `{got_s}`")),
                );
            }
            let av = self.check_expr(v_expr, Some(val_ty));
            if let Err((exp, got)) = self.check_assignable(v_expr, val_ty, av) {
                let span = self.pkg.ast.expr_span(v_expr);
                let exp_s = self.pkg.ty_name(exp);
                let got_s = self.pkg.ty_name(got);
                self.pkg.diagnostics.push(
                    Diagnostic::error(format!(
                        "mismatched map value type: expected `{exp_s}`, found `{got_s}`"
                    ))
                    .with_code("E0206")
                    .with_label(span, format!("expected `{exp_s}`, found `{got_s}`")),
                );
            }
        }
        if key_ty == TyId::ERROR || val_ty == TyId::ERROR {
            TyId::ERROR
        } else {
            self.pkg.types.map_ty(key_ty, val_ty)
        }
    }

    fn check_make(&mut self, expr_id: ExprId, ty_id: TypeId, cap: Option<ExprId>) -> TyId {
        let scope = self.fn_type_scope();
        let ty = self.pkg.resolve_type(ty_id, &scope);
        let ty_p = self.peel_ty(ty);
        let span = self.pkg.ast.expr_span(expr_id);
        match self.pkg.types.kind(ty_p).clone() {
            TyKind::Slice(_) => {
                if let Some(cap_expr) = cap {
                    let cap_ty = self.check_expr(cap_expr, Some(TyId::INT));
                    if let Err((exp, got)) = self.unify(TyId::INT, cap_ty) {
                        let cspan = self.pkg.ast.expr_span(cap_expr);
                        let exp_s = self.pkg.ty_name(exp);
                        let got_s = self.pkg.ty_name(got);
                        self.pkg.diagnostics.push(
                            Diagnostic::error(format!(
                                "`make` slice capacity must be `int`, found `{got_s}`"
                            ))
                            .with_code("E0206")
                            .with_label(cspan, format!("expected `{exp_s}`, found `{got_s}`")),
                        );
                    }
                } else {
                    self.pkg.diagnostics.push(
                        Diagnostic::error("`make` for a slice requires a capacity argument")
                            .with_code("E0263")
                            .with_label(span, "expected `make([]T, cap)`")
                            .with_help(
                                "Mink does not zero-initialize elements; `make([]T, cap)` creates a slice with length 0 and capacity `cap`",
                            ),
                    );
                }
                ty
            }
            TyKind::Map(_, _) => {
                if let Some(cap_expr) = cap {
                    let cspan = self.pkg.ast.expr_span(cap_expr);
                    let _ = self.check_expr(cap_expr, None);
                    self.pkg.diagnostics.push(
                        Diagnostic::error("`make(map[K]V)` takes no extra arguments")
                            .with_code("E0263")
                            .with_label(cspan, "unexpected argument"),
                    );
                }
                ty
            }
            TyKind::Chan(_) => {
                if let Some(cap_expr) = cap {
                    let cap_ty = self.check_expr(cap_expr, Some(TyId::INT));
                    if let Err((exp, got)) = self.unify(TyId::INT, cap_ty) {
                        let cspan = self.pkg.ast.expr_span(cap_expr);
                        let exp_s = self.pkg.ty_name(exp);
                        let got_s = self.pkg.ty_name(got);
                        self.pkg.diagnostics.push(
                            Diagnostic::error(format!(
                                "`make` channel buffer size must be `int`, found `{got_s}`"
                            ))
                            .with_code("E0206")
                            .with_label(cspan, format!("expected `{exp_s}`, found `{got_s}`")),
                        );
                    }
                }
                ty
            }
            TyKind::Error => TyId::ERROR,
            _ => {
                let ts = self.pkg.ty_name(ty);
                self.pkg.diagnostics.push(
                    Diagnostic::error(format!("cannot `make` type `{ts}`"))
                        .with_code("E0263")
                        .with_label(
                            self.pkg.ast.type_span(ty_id),
                            "expected a slice `[]T`, map `map[K]V`, or channel `chan T`",
                        ),
                );
                if let Some(c) = cap {
                    let _ = self.check_expr(c, None);
                }
                TyId::ERROR
            }
        }
    }

    fn check_index(&mut self, expr_id: ExprId, base: ExprId, index: ExprId) -> TyId {
        let base_ty = self.check_expr(base, None);
        let base_ty = self.resolve_ty(base_ty);
        if base_ty == TyId::ERROR {
            let _ = self.check_expr(index, None);
            return TyId::ERROR;
        }
        let base_p = self.peel_ty(base_ty);
        match self.pkg.types.kind(base_p).clone() {
            TyKind::Slice(elem_ty) => {
                let idx_ty = self.check_expr(index, Some(TyId::INT));
                if let Err((exp, got)) = self.unify(TyId::INT, idx_ty) {
                    let span = self.pkg.ast.expr_span(index);
                    let exp_s = self.pkg.ty_name(exp);
                    let got_s = self.pkg.ty_name(got);
                    self.pkg.diagnostics.push(
                        Diagnostic::error(format!("slice index must be `int`, found `{got_s}`"))
                            .with_code("E0206")
                            .with_label(span, format!("expected `{exp_s}`, found `{got_s}`")),
                    );
                }
                elem_ty
            }
            TyKind::Array(elem_ty, _) => {
                let idx_ty = self.check_expr(index, Some(TyId::INT));
                if let Err((exp, got)) = self.unify(TyId::INT, idx_ty) {
                    let span = self.pkg.ast.expr_span(index);
                    let exp_s = self.pkg.ty_name(exp);
                    let got_s = self.pkg.ty_name(got);
                    self.pkg.diagnostics.push(
                        Diagnostic::error(format!("array index must be `int`, found `{got_s}`"))
                            .with_code("E0206")
                            .with_label(span, format!("expected `{exp_s}`, found `{got_s}`")),
                    );
                }
                elem_ty
            }
            TyKind::String => {
                let idx_ty = self.check_expr(index, Some(TyId::INT));
                if let Err((exp, got)) = self.unify(TyId::INT, idx_ty) {
                    let span = self.pkg.ast.expr_span(index);
                    let exp_s = self.pkg.ty_name(exp);
                    let got_s = self.pkg.ty_name(got);
                    self.pkg.diagnostics.push(
                        Diagnostic::error(format!("string index must be `int`, found `{got_s}`"))
                            .with_code("E0206")
                            .with_label(span, format!("expected `{exp_s}`, found `{got_s}`")),
                    );
                }
                TyId::U8
            }
            TyKind::Map(k_ty, v_ty) => {
                let idx_ty = self.check_expr(index, Some(k_ty));
                if let Err((exp, got)) = self.unify(k_ty, idx_ty) {
                    let span = self.pkg.ast.expr_span(index);
                    let exp_s = self.pkg.ty_name(exp);
                    let got_s = self.pkg.ty_name(got);
                    self.pkg.diagnostics.push(
                        Diagnostic::error(format!(
                            "mismatched map key type: expected `{exp_s}`, found `{got_s}`"
                        ))
                        .with_code("E0206")
                        .with_label(span, format!("expected `{exp_s}`, found `{got_s}`")),
                    );
                }
                // Map lookup in Mink returns `Option[V]` (no zero values, no `nil`).
                self.pkg.types.option_ty(v_ty)
            }
            _ => {
                let _ = self.check_expr(index, None);
                let ts = self.pkg.ty_name(base_ty);
                let span = self.pkg.ast.expr_span(expr_id);
                self.pkg.diagnostics.push(
                    Diagnostic::error(format!("cannot index into type `{ts}`"))
                        .with_code("E0264")
                        .with_label(
                            span,
                            "expected a slice `[]T`, array `[N]T`, `string`, or `map[K]V`",
                        ),
                );
                TyId::ERROR
            }
        }
    }

    fn check_slice_expr(
        &mut self,
        expr_id: ExprId,
        base: ExprId,
        low: Option<ExprId>,
        high: Option<ExprId>,
    ) -> TyId {
        let base_ty = self.check_expr(base, None);
        let base_ty = self.resolve_ty(base_ty);
        if let Some(lo) = low {
            let lt = self.check_expr(lo, Some(TyId::INT));
            if let Err((exp, got)) = self.unify(TyId::INT, lt) {
                let span = self.pkg.ast.expr_span(lo);
                let exp_s = self.pkg.ty_name(exp);
                let got_s = self.pkg.ty_name(got);
                self.pkg.diagnostics.push(
                    Diagnostic::error(format!("slice lower bound must be `int`, found `{got_s}`"))
                        .with_code("E0206")
                        .with_label(span, format!("expected `{exp_s}`, found `{got_s}`")),
                );
            }
        }
        if let Some(hi) = high {
            let ht = self.check_expr(hi, Some(TyId::INT));
            if let Err((exp, got)) = self.unify(TyId::INT, ht) {
                let span = self.pkg.ast.expr_span(hi);
                let exp_s = self.pkg.ty_name(exp);
                let got_s = self.pkg.ty_name(got);
                self.pkg.diagnostics.push(
                    Diagnostic::error(format!("slice upper bound must be `int`, found `{got_s}`"))
                        .with_code("E0206")
                        .with_label(span, format!("expected `{exp_s}`, found `{got_s}`")),
                );
            }
        }
        if base_ty == TyId::ERROR {
            return TyId::ERROR;
        }
        let base_p = self.peel_ty(base_ty);
        match *self.pkg.types.kind(base_p) {
            TyKind::Slice(_) | TyKind::String => base_ty,
            TyKind::Array(elem, _) => {
                if !self.is_addressable(base) {
                    let bspan = self.pkg.ast.expr_span(base);
                    self.pkg.diagnostics.push(
                        Diagnostic::error("cannot slice non-addressable array expression")
                            .with_code("E0405")
                            .with_label(bspan, "array must be addressable to take a slice")
                            .with_help("bind the array to a local variable first"),
                    );
                }
                self.pkg.types.slice_ty(elem)
            }
            _ => {
                let ts = self.pkg.ty_name(base_ty);
                let span = self.pkg.ast.expr_span(expr_id);
                self.pkg.diagnostics.push(
                    Diagnostic::error(format!("cannot slice type `{ts}`"))
                        .with_code("E0264")
                        .with_label(span, "expected a slice `[]T`, array `[N]T`, or `string`"),
                );
                TyId::ERROR
            }
        }
    }

    fn check_closure(
        &mut self,
        expr_id: ExprId,
        params: IdxRange<mink_ast::ParamId>,
        return_type: Option<TypeId>,
        body: StmtId,
    ) -> TyId {
        let span = self.pkg.ast.expr_span(expr_id);
        let scope = self.fn_type_scope();
        let param_ids: Vec<_> = self.pkg.ast.param_slice(params).to_vec();
        let param_len = param_ids.len();
        let mut seen_params: HashMap<(Symbol, SyntaxContext), Span> = HashMap::new();
        let mut param_sigs = Vec::with_capacity(param_len);
        let mut param_tys = Vec::with_capacity(param_len);
        let mut variadic_elem: Option<TyId> = None;
        for (i, pid) in param_ids.into_iter().enumerate() {
            let pname = self.pkg.ast.params.name()[pid.index()];
            let pspan = self.pkg.ast.params.name_span()[pid.index()];
            let pctx = self.pkg.ast.params.context()[pid.index()];
            let pty_id = self.pkg.ast.params.ty()[pid.index()];
            let is_var = self.pkg.ast.params.is_variadic()[pid.index()];
            let raw_ty = self.pkg.resolve_type(pty_id, &scope);
            let pty = if is_var {
                if i + 1 != param_len {
                    self.pkg.diagnostics.push(
                        Diagnostic::error(
                            "variadic parameter must be the last parameter in a function signature",
                        )
                        .with_code("E0299")
                        .with_label(
                            self.pkg.ast.params.span()[pid.index()],
                            "variadic parameter must be last",
                        ),
                    );
                } else {
                    variadic_elem = Some(raw_ty);
                }
                if raw_ty == TyId::ERROR {
                    TyId::ERROR
                } else {
                    self.pkg.types.slice_ty(raw_ty)
                }
            } else {
                raw_ty
            };
            if pname != self.pkg.underscore_sym {
                if let Some(&prev_span) = seen_params.get(&(pname, pctx)) {
                    let s = self.pkg.interner.resolve(pname);
                    self.pkg.diagnostics.push(
                        Diagnostic::error(format!("duplicate parameter `{s}`"))
                            .with_code("E0201")
                            .with_label(pspan, "duplicate parameter name")
                            .with_secondary_label(prev_span, "first declared here"),
                    );
                } else {
                    seen_params.insert((pname, pctx), pspan);
                }
            }
            param_sigs.push((pname, pty, pspan));
            param_tys.push(pty);
        }
        let (ret_ty, ret_span) = match return_type {
            Some(rt) => (
                self.pkg.resolve_type(rt, &scope),
                self.pkg.ast.type_span(rt),
            ),
            None => (TyId::UNIT, span),
        };

        let closure_fid = FuncId(self.pkg.functions.len() as u32);
        let link_name = format!("{}__closure_{}", self.func.link_name, closure_fid.0);
        self.pkg.functions.push(FuncSig {
            id: closure_fid,
            pkg: self.cur_pkg(),
            decl: self.func.decl,
            link_name,
            name: self.func.name,
            name_span: span,
            type_params: self.func.type_params.clone(),
            impl_type_param_count: self.func.impl_type_param_count,
            owner_ty: self.func.owner_ty,
            impl_id: self.func.impl_id,
            receiver: ReceiverKind::None,
            params: param_sigs.clone(),
            variadic_elem,
            return_ty: ret_ty,
            return_span: ret_span,
            body: Some(body),
            extern_info: None,
            is_closure: true,
            captures: Vec::new(),
        });
        self.pkg.func_locals.push(Vec::new());
        self.pkg.expr_closures[expr_id.index()] = Some(closure_fid);
        self.closure_func_ids.push(closure_fid);

        // Push enclosing frame onto `outer_frames` and switch to closure's frame.
        let saved = SavedFrame {
            func_id: std::mem::replace(&mut self.cur_func_id, closure_fid),
            scopes: std::mem::replace(&mut self.scopes, vec![HashMap::new()]),
            local_consts: std::mem::replace(&mut self.local_consts, vec![HashMap::new()]),
            self_local: self.self_local.take(),
            locals: std::mem::take(&mut self.locals),
            captures: std::mem::take(&mut self.captures),
            capture_map: std::mem::take(&mut self.capture_map),
            loop_stack: std::mem::take(&mut self.loop_stack),
            return_ty: std::mem::replace(&mut self.cur_return_ty, ret_ty),
            return_span: std::mem::replace(&mut self.cur_return_span, ret_span),
        };
        self.outer_frames.push(saved);

        let expr_ctx = self.pkg.ast.expr_context(expr_id);
        let ast_params = self.pkg.ast.param_slice(params);
        for (i, &(pname, pty, pspan)) in param_sigs.iter().enumerate() {
            let param_ctx = ast_params
                .get(i)
                .map_or(expr_ctx, |&pid| self.pkg.ast.params.context()[pid.index()]);
            let lid = self.define_local(pname, pty, pspan);
            self.scopes[0].insert((pname, param_ctx), lid);
        }

        self.check_stmt(body);
        if ret_ty != TyId::UNIT && ret_ty != TyId::ERROR {
            let seq = self.alloc_deferred_seq();
            let diag_pos = self.current_deferred_diag_pos();
            self.deferred_return_checks.push(DeferredReturnCheck {
                body,
                return_ty: ret_ty,
                return_span: ret_span,
                fn_name: None,
                diag_pos,
                seq,
            });
        }

        let closure_locals = std::mem::take(&mut self.locals);
        let closure_captures = std::mem::take(&mut self.captures);
        let closure_capture_map = std::mem::take(&mut self.capture_map);
        self.pkg.func_locals[closure_fid.index()] = closure_locals;
        self.pkg.functions[closure_fid.index()].captures = closure_captures;
        self.closure_capture_maps
            .insert(closure_fid, closure_capture_map);

        // Restore enclosing frame.
        let restored = self
            .outer_frames
            .pop()
            .expect("balanced closure frame stack");
        self.cur_func_id = restored.func_id;
        self.scopes = restored.scopes;
        self.local_consts = restored.local_consts;
        self.self_local = restored.self_local;
        self.locals = restored.locals;
        self.captures = restored.captures;
        self.capture_map = restored.capture_map;
        self.loop_stack = restored.loop_stack;
        self.cur_return_ty = restored.return_ty;
        self.cur_return_span = restored.return_span;

        if param_tys.contains(&TyId::ERROR) || ret_ty == TyId::ERROR {
            TyId::ERROR
        } else {
            self.pkg
                .types
                .func_ty_variadic(param_tys, ret_ty, variadic_elem.is_some())
        }
    }

    fn check_ident(&mut self, id: ExprId, sym: Symbol, expected: Option<TyId>) -> TyId {
        let ctx = self.pkg.ast.expr_context(id);
        let span = self.pkg.ast.expr_span(id);
        if let Some(found) = self.lookup_local_or_const(sym, ctx, span) {
            return match found {
                FoundLexical::Local(lid, ty) => {
                    self.pkg.expr_resolutions[id.index()] = Some(Resolution::Local(lid));
                    ty
                }
                FoundLexical::Capture {
                    cap_ptr_local,
                    capture_idx,
                    ty,
                } => {
                    self.pkg.expr_resolutions[id.index()] = Some(Resolution::Capture {
                        cap_ptr_local,
                        capture_idx,
                    });
                    ty
                }
                FoundLexical::LocalConst(cty, cval) => {
                    self.pkg.expr_const_values[id.index()] = Some(cval);
                    cty
                }
            };
        }

        if self.has_type_param(sym) {
            let name = self.pkg.interner.resolve(sym);
            self.pkg.diagnostics.push(
                Diagnostic::error(format!("type parameter `{name}` cannot be used as a value"))
                    .with_code("E0214")
                    .with_label(span, "expected a value, found a type parameter"),
            );
            return TyId::ERROR;
        }

        let pkg = self.cur_pkg();
        match self.pkg.lookup_or_eval_const(pkg, sym, Some(span)) {
            ConstLookup::Found(cid) => {
                let cdef = self.pkg.consts[cid.index()].clone();
                self.pkg.expr_resolutions[id.index()] = Some(Resolution::Const(cid));
                self.pkg.expr_const_values[id.index()] = Some(cdef.value);
                return cdef.ty;
            }
            ConstLookup::Failed => return TyId::ERROR,
            ConstLookup::NotFound => {}
        }
        if !self.has_type_param(sym)
            && let Some(target_pkg) = self.pkg.lookup_import(span.file, sym)
        {
            self.pkg.expr_resolutions[id.index()] = Some(Resolution::Package(target_pkg));
            return TyId::ERROR;
        }
        if let Some(&gid) = self.pkg.global_by_name.get(&(pkg, sym)) {
            if self.reject_macro_global_access(gid, span) {
                return TyId::ERROR;
            }
            self.pkg.demand_item(MacroItemKey::Global(gid));
            let gty = self.pkg.resolve_global_ty(gid);
            self.pkg.expr_resolutions[id.index()] = Some(Resolution::Global(gid));
            return gty;
        }
        if self.pkg.interner.resolve(sym) == "None"
            && !(self.pkg.func_by_name.contains_key(&(pkg, sym))
                && expected.is_some_and(|e| {
                    let r = self.resolve_ty(e);
                    let p = self.peel_ty(r);
                    matches!(self.pkg.types.kind(p), TyKind::Func { .. })
                }))
        {
            self.pkg.expr_enum_inits[id.index()] = Some(EnumInitInfo { variant_idx: 0 });
            let inner = match expected.map(|e| self.resolve_ty(e)) {
                Some(exp) => match *self.pkg.types.kind(exp) {
                    TyKind::Option(t) => t,
                    _ => self.fresh_type_var(span),
                },
                None => self.fresh_type_var(span),
            };
            return self.pkg.types.option_ty(inner);
        }
        if let Some(&fid) = self.pkg.func_by_name.get(&(pkg, sym)) {
            if self.reject_macro_extern_access(fid, span) {
                return TyId::ERROR;
            }
            self.pkg.demand_item(MacroItemKey::Func(fid));
            self.pkg.expr_resolutions[id.index()] = Some(Resolution::Func(fid));
            let sig = self.pkg.functions[fid.index()].clone();
            if sig.type_params.is_empty() {
                let param_tys: Vec<TyId> = sig.params.iter().map(|&(_, t, _)| t).collect();
                return self.pkg.types.func_ty_variadic(
                    param_tys,
                    sig.return_ty,
                    sig.variadic_elem.is_some(),
                );
            }
            return TyId::ERROR;
        }
        if let Some(&ow) = self.pkg.type_by_name.get(&(pkg, sym)) {
            self.pkg.demand_item(match ow {
                OwnerType::Struct(sid) => MacroItemKey::Struct(sid),
                OwnerType::Enum(eid) => MacroItemKey::Enum(eid),
                OwnerType::Newtype(nid) => MacroItemKey::Newtype(nid),
            });
            self.pkg.expr_resolutions[id.index()] = Some(match ow {
                OwnerType::Struct(sid) => Resolution::Struct(sid),
                OwnerType::Enum(eid) => Resolution::Enum(eid),
                OwnerType::Newtype(nid) => Resolution::Newtype(nid),
            });
            let name = self.pkg.interner.resolve(sym);
            self.pkg.diagnostics.push(
                Diagnostic::error(format!("type `{name}` cannot be used as a value"))
                    .with_code("E0214")
                    .with_label(span, "expected a value, found a type"),
            );
            return TyId::ERROR;
        }
        if let Some(&aid) = self.pkg.alias_by_name.get(&(pkg, sym)) {
            self.pkg.demand_item(MacroItemKey::TypeAlias(aid));
            self.pkg.expr_resolutions[id.index()] = Some(Resolution::TypeAlias(aid));
            let name = self.pkg.interner.resolve(sym);
            self.pkg.diagnostics.push(
                Diagnostic::error(format!("type alias `{name}` cannot be used as a value"))
                    .with_code("E0214")
                    .with_label(span, "expected a value, found a type alias"),
            );
            return TyId::ERROR;
        }
        if let Some(&iid) = self.pkg.interface_by_name.get(&(pkg, sym)) {
            self.pkg.demand_item(MacroItemKey::Interface(iid));
            let name = self.pkg.interner.resolve(sym);
            self.pkg.diagnostics.push(
                Diagnostic::error(format!("interface `{name}` cannot be used as a value"))
                    .with_code("E0214")
                    .with_label(span, "expected a value, found an interface"),
            );
            return TyId::ERROR;
        }

        let name = self.pkg.interner.resolve(sym);
        self.pkg.diagnostics.push(
            Diagnostic::error(format!("cannot find `{name}` in this scope"))
                .with_code("E0205")
                .with_label(span, "not found in this scope"),
        );
        TyId::ERROR
    }

    pub(crate) fn resolve_explicit_or_inferred_type_args(
        &mut self,
        params: &[TypeParamDef],
        explicit: Option<IdxRange<TypeId>>,
        span: Span,
        item_desc: &str,
    ) -> Vec<TyId> {
        let expected_n = params.len();
        let scope = self.fn_type_scope();
        let resolved: Vec<TyId> = match explicit {
            Some(range) if !range.is_empty() => {
                let ids: Vec<TypeId> = self.pkg.ast.type_slice(range).to_vec();
                if ids.len() != expected_n {
                    self.pkg.diagnostics.push(
                        Diagnostic::error(format!(
                            "{item_desc} expects {expected_n} type argument(s), found {}",
                            ids.len()
                        ))
                        .with_code("E0242")
                        .with_label(span, format!("expected {expected_n} type argument(s)")),
                    );
                    (0..expected_n).map(|_| TyId::ERROR).collect()
                } else {
                    ids.into_iter()
                        .map(|t| self.pkg.resolve_type(t, &scope))
                        .collect()
                }
            }
            _ => (0..expected_n).map(|_| self.fresh_type_var(span)).collect(),
        };

        for (tp, &ty_arg) in params.iter().zip(&resolved) {
            for &bound_iid in &tp.bounds {
                self.pending_bounds.push(PendingBoundCheck {
                    ty: ty_arg,
                    interface: bound_iid,
                    span,
                    defer_if_assoc: false,
                });
            }
        }
        resolved
    }

    fn check_try(&mut self, expr_id: ExprId, inner: ExprId) -> TyId {
        let inner_ty = self.check_expr(inner, None);
        let inner_ty = self.resolve_ty(inner_ty);
        let span = self.pkg.ast.expr_span(expr_id);
        let fn_ret = self.cur_return_ty;
        let ret_span = self.cur_return_span;

        if inner_ty == TyId::ERROR {
            return TyId::ERROR;
        }

        let inner_p = self.peel_ty(inner_ty);
        let fn_ret_p = self.peel_ty(fn_ret);
        match self.pkg.types.kind(inner_p).clone() {
            TyKind::Option(ok_ty) => {
                if !matches!(
                    self.pkg.types.kind(fn_ret_p),
                    TyKind::Option(_) | TyKind::Error
                ) {
                    let ret_s = self.pkg.ty_name(fn_ret);
                    self.pkg.diagnostics.push(
                        Diagnostic::error(format!(
                            "cannot use `?` on `Option` in a function returning `{ret_s}`"
                        ))
                        .with_code("E0247")
                        .with_label(
                            span,
                            "`?` requires enclosing function to return `Option[...]`",
                        )
                        .with_secondary_label(ret_span, format!("function returns `{ret_s}`")),
                    );
                    return TyId::ERROR;
                }
                self.pkg.expr_try[expr_id.index()] = Some(TryInfo { is_option: true });
                ok_ty
            }
            TyKind::Result(ok_ty, err_ty) => match self.pkg.types.kind(fn_ret_p).clone() {
                TyKind::Result(_, fn_err_ty) => {
                    if let Err((exp, got)) = self.unify(fn_err_ty, err_ty) {
                        let exp_s = self.pkg.ty_name(exp);
                        let got_s = self.pkg.ty_name(got);
                        self.pkg.diagnostics.push(
                            Diagnostic::error(format!(
                                "incompatible error type for `?`: expected `{exp_s}`, found `{got_s}`"
                            ))
                            .with_code("E0247")
                            .with_label(
                                span,
                                format!("error type `{got_s}` does not match `{exp_s}`"),
                            )
                            .with_secondary_label(
                                ret_span,
                                format!("enclosing function expects error type `{exp_s}`"),
                            ),
                        );
                        return TyId::ERROR;
                    }
                    self.pkg.expr_try[expr_id.index()] = Some(TryInfo { is_option: false });
                    ok_ty
                }
                TyKind::Error => ok_ty,
                _ => {
                    let ret_s = self.pkg.ty_name(fn_ret);
                    self.pkg.diagnostics.push(
                        Diagnostic::error(format!(
                            "cannot use `?` on `Result` in a function returning `{ret_s}`"
                        ))
                        .with_code("E0247")
                        .with_label(
                            span,
                            "`?` requires enclosing function to return `Result[..., E]`",
                        )
                        .with_secondary_label(ret_span, format!("function returns `{ret_s}`")),
                    );
                    TyId::ERROR
                }
            },
            _ => {
                let got_s = self.pkg.ty_name(inner_ty);
                self.pkg.diagnostics.push(
                    Diagnostic::error(format!(
                        "`?` can only be applied to `Option` or `Result`, found `{got_s}`"
                    ))
                    .with_code("E0246")
                    .with_label(
                        span,
                        format!("expected `Option[T]` or `Result[T, E]`, found `{got_s}`"),
                    ),
                );
                TyId::ERROR
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn check_struct_lit(
        &mut self,
        expr_id: ExprId,
        pkg_qual: Option<(Symbol, Span)>,
        name: Symbol,
        name_span: Span,
        type_args: IdxRange<TypeId>,
        fields: IdxRange<mink_ast::FieldInitId>,
        expected: Option<TyId>,
    ) -> TyId {
        let init_ids: Vec<_> = self.pkg.ast.field_init_slice(fields).to_vec();
        let target_pkg = match pkg_qual {
            Some((pkg_alias, pkg_span)) => {
                let Some(tp) = (!self.has_type_param(pkg_alias))
                    .then(|| self.pkg.lookup_import(pkg_span.file, pkg_alias))
                    .flatten()
                else {
                    let ps = self.pkg.interner.resolve(pkg_alias);
                    self.pkg.diagnostics.push(
                        Diagnostic::error(format!("unknown imported package `{ps}`"))
                            .with_code("E0260")
                            .with_label(pkg_span, "package not imported"),
                    );
                    for fid in init_ids {
                        let val = self.pkg.ast.field_inits.value()[fid.index()];
                        self.check_expr(val, None);
                    }
                    return TyId::ERROR;
                };
                tp
            }
            None => self.cur_pkg(),
        };

        let explicit_opt = if type_args.is_empty() {
            None
        } else {
            Some(type_args)
        };
        let resolved_lit: Option<(TyId, mink_types::StructId, Vec<TyId>)> = if pkg_qual.is_none()
            && self.has_type_param(name)
        {
            None
        } else {
            match self.pkg.type_by_name.get(&(target_pkg, name)).copied() {
                Some(OwnerType::Struct(sid)) => {
                    self.pkg
                        .check_exported(self.cur_pkg(), target_pkg, name, name_span, "struct");
                    self.pkg.demand_item(MacroItemKey::Struct(sid));
                    let struct_def = self.pkg.structs[sid.index()].clone();
                    let struct_name = self.pkg.interner.resolve(struct_def.name).to_owned();
                    let resolved_type_args = self.resolve_explicit_or_inferred_type_args(
                        &struct_def.type_params,
                        explicit_opt,
                        name_span,
                        &format!("struct `{struct_name}`"),
                    );
                    let struct_ty = self.pkg.types.struct_ty(sid, resolved_type_args.clone());
                    if let Some(exp) = expected {
                        let exp_r = self.resolve_ty(exp);
                        if matches!(self.pkg.types.kind(exp_r), TyKind::Struct(esid, _) if *esid == sid)
                        {
                            let _ = self.unify(exp_r, struct_ty);
                        }
                    }
                    let resolved_st = self.resolve_ty(struct_ty);
                    let final_sargs = match self.pkg.types.kind(resolved_st).clone() {
                        TyKind::Struct(_, a) => a,
                        _ => resolved_type_args,
                    };
                    Some((struct_ty, sid, final_sargs))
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
                    if let Some(exp) = expected {
                        let exp_r = self.resolve_ty(exp);
                        if matches!(self.pkg.types.kind(exp_r), TyKind::Newtype(enid, _) if *enid == nid)
                        {
                            let _ = self.unify(exp_r, nt_ty);
                        }
                    }
                    let peeled = self.peel_ty(nt_ty);
                    match self.pkg.types.kind(peeled).clone() {
                        TyKind::Struct(sid, sargs) => {
                            self.pkg.demand_item(MacroItemKey::Struct(sid));
                            Some((nt_ty, sid, sargs))
                        }
                        _ => None,
                    }
                }
                Some(OwnerType::Enum(_)) => None,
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
                        self.replay_alias_bound_proofs(aid, &alias_args, name_span);
                        let expanded = if alias_args.is_empty() {
                            alias_def.target
                        } else {
                            self.sub_ty_checked(alias_def.target, &alias_args, name_span)
                        };
                        if let Some(exp) = expected {
                            let exp_r = self.resolve_ty(exp);
                            let _ = self.unify(exp_r, expanded);
                        }
                        let expanded = self.resolve_ty(expanded);
                        let peeled = self.peel_ty(expanded);
                        match self.pkg.types.kind(peeled).clone() {
                            TyKind::Struct(sid, sargs) => {
                                self.pkg.demand_item(MacroItemKey::Struct(sid));
                                Some((expanded, sid, sargs))
                            }
                            _ => None,
                        }
                    } else {
                        None
                    }
                }
            }
        };

        let Some((lit_ty, sid, resolved_type_args)) = resolved_lit else {
            let s = self.pkg.interner.resolve(name);
            self.pkg.diagnostics.push(
                Diagnostic::error(format!("unknown struct `{s}`"))
                    .with_code("E0226")
                    .with_label(name_span, "struct not found in this scope"),
            );
            for fid in init_ids {
                let val = self.pkg.ast.field_inits.value()[fid.index()];
                self.check_expr(val, None);
            }
            return TyId::ERROR;
        };

        self.pkg.expr_resolutions[expr_id.index()] = Some(Resolution::Struct(sid));
        let struct_def = self.pkg.structs[sid.index()].clone();

        let mut provided: HashSet<Symbol> = HashSet::new();

        for fid in init_ids {
            let fname = self.pkg.ast.field_inits.name()[fid.index()];
            let fname_span = self.pkg.ast.field_inits.name_span()[fid.index()];
            let val_expr = self.pkg.ast.field_inits.value()[fid.index()];

            if !provided.insert(fname) {
                let fs = self.pkg.interner.resolve(fname);
                self.pkg.diagnostics.push(
                    Diagnostic::error(format!("duplicate field `{fs}` in struct literal"))
                        .with_code("E0227")
                        .with_label(fname_span, "field specified more than once"),
                );
                self.check_expr(val_expr, None);
                continue;
            }

            if let Some(fdef) = struct_def.fields.iter().find(|f| f.name == fname) {
                self.pkg
                    .check_exported(self.cur_pkg(), struct_def.pkg, fname, fname_span, "field");
                let expected_fty = if resolved_type_args.is_empty() {
                    fdef.ty
                } else {
                    self.sub_ty_checked(fdef.ty, &resolved_type_args, fname_span)
                };
                let expected_fty = self.resolve_ty(expected_fty);
                let actual = self.check_expr(val_expr, Some(expected_fty));
                if let Err((exp, got)) = self.check_assignable(val_expr, expected_fty, actual) {
                    let val_span = self.pkg.ast.expr_span(val_expr);
                    let exp_s = self.pkg.ty_name(exp);
                    let got_s = self.pkg.ty_name(got);
                    self.pkg.diagnostics.push(
                        Diagnostic::error(format!(
                            "mismatched field type: expected `{exp_s}`, found `{got_s}`"
                        ))
                        .with_code("E0206")
                        .with_label(val_span, format!("expected `{exp_s}`, found `{got_s}`"))
                        .with_secondary_label(
                            fdef.name_span,
                            format!("field declared with type `{exp_s}`"),
                        ),
                    );
                }
            } else {
                let fs = self.pkg.interner.resolve(fname);
                let ss = self.pkg.interner.resolve(struct_def.name);
                self.pkg.diagnostics.push(
                    Diagnostic::error(format!("struct `{ss}` has no field named `{fs}`"))
                        .with_code("E0228")
                        .with_label(fname_span, "unknown field")
                        .with_secondary_label(struct_def.name_span, "struct defined here"),
                );
                self.check_expr(val_expr, None);
            }
        }

        let missing: Vec<&str> = struct_def
            .fields
            .iter()
            .filter(|f| !provided.contains(&f.name))
            .map(|f| self.pkg.interner.resolve(f.name))
            .collect();
        if !missing.is_empty() {
            let ss = self.pkg.interner.resolve(struct_def.name);
            let span = self.pkg.ast.expr_span(expr_id);
            self.pkg.diagnostics.push(
                Diagnostic::error(format!(
                    "missing field(s) in `{ss}` literal: {}",
                    missing.join(", ")
                ))
                .with_code("E0229")
                .with_label(span, format!("missing: {}", missing.join(", ")))
                .with_help("Mink does not zero-initialize structs; every field must be set"),
            );
        }

        self.resolve_ty(lit_ty)
    }

    fn extract_type_receiver(&self, expr: ExprId) -> Option<TypeReceiver> {
        let pkg = self.cur_pkg();
        match self.pkg.ast.expr_kind(expr) {
            ExprKind::SelfType => {
                let oty = self.func.owner_ty?;
                if let TyKind::Param(index, name) = *self.pkg.types.kind(oty) {
                    Some(TypeReceiver::TypeParam { index, name })
                } else {
                    Some(TypeReceiver::SelfType { ty: oty })
                }
            }
            ExprKind::Ident(sym) => {
                if !self.has_value_binding(sym, self.pkg.ast.expr_context(expr)) {
                    let sp = self.pkg.ast.expr_span(expr);
                    if sym == self.pkg.self_sym
                        && let Some(oty) = self.func.owner_ty
                    {
                        if let TyKind::Param(index, name) = *self.pkg.types.kind(oty) {
                            return Some(TypeReceiver::TypeParam { index, name });
                        }
                        return Some(TypeReceiver::SelfType { ty: oty });
                    }
                    if let Some(tp) = self.func.type_params.iter().find(|p| p.name == sym) {
                        return Some(TypeReceiver::TypeParam {
                            index: tp.index,
                            name: tp.name,
                        });
                    }
                    if let Some(&owner) = self.pkg.type_by_name.get(&(pkg, sym)) {
                        return Some(TypeReceiver::Nominal {
                            owner,
                            explicit_args: None,
                            explicit_index_arg: None,
                            span: sp,
                        });
                    }
                    if let Some(&alias_id) = self.pkg.alias_by_name.get(&(pkg, sym)) {
                        return Some(TypeReceiver::Alias {
                            alias_id,
                            explicit_args: None,
                            explicit_index_arg: None,
                            span: sp,
                        });
                    }
                    if !self.pkg.interface_by_name.contains_key(&(pkg, sym))
                        && !self.pkg.global_by_name.contains_key(&(pkg, sym))
                        && !self.pkg.func_by_name.contains_key(&(pkg, sym))
                        && !self.pkg.has_pkg_const(pkg, sym)
                    {
                        match self.pkg.interner.resolve(sym) {
                            "bool" => return Some(TypeReceiver::Primitive { ty: TyId::BOOL }),
                            "string" => return Some(TypeReceiver::Primitive { ty: TyId::STRING }),
                            "int" => return Some(TypeReceiver::Primitive { ty: TyId::INT }),
                            "uint" => return Some(TypeReceiver::Primitive { ty: TyId::UINT }),
                            "i8" => return Some(TypeReceiver::Primitive { ty: TyId::I8 }),
                            "i16" => return Some(TypeReceiver::Primitive { ty: TyId::I16 }),
                            "i32" | "rune" => {
                                return Some(TypeReceiver::Primitive { ty: TyId::I32 });
                            }
                            "i64" => return Some(TypeReceiver::Primitive { ty: TyId::I64 }),
                            "u8" | "byte" => {
                                return Some(TypeReceiver::Primitive { ty: TyId::U8 });
                            }
                            "u16" => return Some(TypeReceiver::Primitive { ty: TyId::U16 }),
                            "u32" => return Some(TypeReceiver::Primitive { ty: TyId::U32 }),
                            "u64" => return Some(TypeReceiver::Primitive { ty: TyId::U64 }),
                            "f32" => return Some(TypeReceiver::Primitive { ty: TyId::F32 }),
                            "f64" => return Some(TypeReceiver::Primitive { ty: TyId::F64 }),
                            "Ast" if self.pkg.macro_mode => {
                                return Some(TypeReceiver::Primitive { ty: TyId::AST });
                            }
                            "Option" => {
                                return Some(TypeReceiver::BuiltinGeneric {
                                    kind: BuiltinGenericRecv::Option,
                                    explicit_args: None,
                                    explicit_index_arg: None,
                                    span: sp,
                                });
                            }
                            "Result" => {
                                return Some(TypeReceiver::BuiltinGeneric {
                                    kind: BuiltinGenericRecv::Result,
                                    explicit_args: None,
                                    explicit_index_arg: None,
                                    span: sp,
                                });
                            }
                            _ => {}
                        }
                    }
                }
                None
            }
            ExprKind::Field {
                base,
                field,
                field_span,
            } => {
                if let ExprKind::Ident(pkg_alias) = self.pkg.ast.expr_kind(base)
                    && !self.has_value_binding(pkg_alias, self.pkg.ast.expr_context(base))
                    && !self.has_type_param(pkg_alias)
                    && let Some(target_pkg) = self
                        .pkg
                        .lookup_import(self.pkg.ast.expr_span(base).file, pkg_alias)
                {
                    if let Some(&owner) = self.pkg.type_by_name.get(&(target_pkg, field)) {
                        return Some(TypeReceiver::Nominal {
                            owner,
                            explicit_args: None,
                            explicit_index_arg: None,
                            span: field_span,
                        });
                    }
                    if let Some(&alias_id) = self.pkg.alias_by_name.get(&(target_pkg, field)) {
                        return Some(TypeReceiver::Alias {
                            alias_id,
                            explicit_args: None,
                            explicit_index_arg: None,
                            span: field_span,
                        });
                    }
                    return None;
                }
                if let Some(base_tr) = self.extract_type_receiver(base) {
                    let is_enum_variant = match base_tr {
                        TypeReceiver::Nominal {
                            owner: OwnerType::Enum(eid),
                            ..
                        } => self.pkg.enums[eid.index()]
                            .variants
                            .iter()
                            .any(|v| v.name == field),
                        TypeReceiver::BuiltinGeneric {
                            kind: BuiltinGenericRecv::Option,
                            ..
                        } => self.pkg.interner.resolve(field) == "None",
                        TypeReceiver::Alias { alias_id, .. } => {
                            match *self
                                .pkg
                                .types
                                .kind(self.pkg.type_aliases[alias_id.index()].target)
                            {
                                TyKind::Enum(eid, _) => self.pkg.enums[eid.index()]
                                    .variants
                                    .iter()
                                    .any(|v| v.name == field),
                                TyKind::Option(_) => self.pkg.interner.resolve(field) == "None",
                                _ => false,
                            }
                        }
                        TypeReceiver::SelfType { ty } => match *self.pkg.types.kind(ty) {
                            TyKind::Enum(eid, _) => self.pkg.enums[eid.index()]
                                .variants
                                .iter()
                                .any(|v| v.name == field),
                            TyKind::Option(_) => self.pkg.interner.resolve(field) == "None",
                            _ => false,
                        },
                        _ => false,
                    };
                    if !is_enum_variant {
                        return Some(TypeReceiver::AssocExpr { expr });
                    }
                }
                None
            }
            ExprKind::GenericInst { base, args } => {
                self.extract_type_receiver(base).and_then(|tr| match tr {
                    TypeReceiver::Nominal { owner, span, .. } => Some(TypeReceiver::Nominal {
                        owner,
                        explicit_args: Some(args),
                        explicit_index_arg: None,
                        span,
                    }),
                    TypeReceiver::Alias { alias_id, span, .. } => Some(TypeReceiver::Alias {
                        alias_id,
                        explicit_args: Some(args),
                        explicit_index_arg: None,
                        span,
                    }),
                    TypeReceiver::BuiltinGeneric { kind, span, .. } => {
                        Some(TypeReceiver::BuiltinGeneric {
                            kind,
                            explicit_args: Some(args),
                            explicit_index_arg: None,
                            span,
                        })
                    }
                    _ => None,
                })
            }
            ExprKind::Index { base, index } => {
                // `Box[pkg.Point].New(x)`, `p.Box[p.Box[p.Point]].Default()`, and
                // `Box[T.Item].Default()` parse `[...]` as `ExprKind::Index` so
                // `arr[s.Field].Method()` stays an index expression. When `base` is ALREADY a
                // `TypeReceiver` AND `index` is a valid nested type-arg expression (package-qualified
                // type, associated-type projection, or recursive generic instantiation), treat
                // `index` as the single explicit type argument. Bare lowercase `Box[my_alias]`
                // stays `ExprKind::Index` to preserve the `E0214` contract in `m2a` Fix 6.
                if !self.is_index_type_arg_expr(index, false) {
                    return None;
                }
                self.extract_type_receiver(base).and_then(|tr| match tr {
                    TypeReceiver::Nominal {
                        owner,
                        explicit_args: None,
                        explicit_index_arg: None,
                        span,
                    } => Some(TypeReceiver::Nominal {
                        owner,
                        explicit_args: None,
                        explicit_index_arg: Some(index),
                        span,
                    }),
                    TypeReceiver::Alias {
                        alias_id,
                        explicit_args: None,
                        explicit_index_arg: None,
                        span,
                    } => Some(TypeReceiver::Alias {
                        alias_id,
                        explicit_args: None,
                        explicit_index_arg: Some(index),
                        span,
                    }),
                    TypeReceiver::BuiltinGeneric {
                        kind,
                        explicit_args: None,
                        explicit_index_arg: None,
                        span,
                    } => Some(TypeReceiver::BuiltinGeneric {
                        kind,
                        explicit_args: None,
                        explicit_index_arg: Some(index),
                        span,
                    }),
                    _ => None,
                })
            }
            _ => None,
        }
    }

    fn is_generic_type_receiver(&self, expr: ExprId) -> bool {
        matches!(
            self.extract_type_receiver(expr),
            Some(
                TypeReceiver::Nominal { .. }
                    | TypeReceiver::Alias { .. }
                    | TypeReceiver::BuiltinGeneric { .. }
            )
        )
    }

    fn is_index_type_arg_expr(&self, expr: ExprId, allow_bare_ident: bool) -> bool {
        match self.pkg.ast.expr_kind(expr) {
            ExprKind::SelfType if allow_bare_ident => true,
            ExprKind::Ident(sym) if allow_bare_ident => {
                if self.has_value_binding(sym, self.pkg.ast.expr_context(expr)) {
                    return false;
                }
                self.func.type_params.iter().any(|p| p.name == sym)
                    || self.extract_type_receiver(expr).is_some()
                    || self
                        .pkg
                        .interface_by_name
                        .contains_key(&(self.cur_pkg(), sym))
            }
            ExprKind::Field { base, field, .. } => match self.pkg.ast.expr_kind(base) {
                ExprKind::SelfType => true,
                ExprKind::Ident(sym) => {
                    if self.has_value_binding(sym, self.pkg.ast.expr_context(base)) {
                        return false;
                    }
                    if !self.has_type_param(sym)
                        && let Some(target_pkg) = self
                            .pkg
                            .lookup_import(self.pkg.ast.expr_span(base).file, sym)
                    {
                        self.pkg.type_by_name.contains_key(&(target_pkg, field))
                            || self.pkg.alias_by_name.contains_key(&(target_pkg, field))
                            || self
                                .pkg
                                .interface_by_name
                                .contains_key(&(target_pkg, field))
                    } else {
                        self.func.type_params.iter().any(|p| p.name == sym)
                            || self.extract_type_receiver(base).is_some()
                    }
                }
                ExprKind::Field { .. } | ExprKind::GenericInst { .. } | ExprKind::Index { .. } => {
                    self.is_index_type_arg_expr(base, true)
                }
                _ => false,
            },
            ExprKind::GenericInst { base: inner, .. } => {
                self.extract_type_receiver(inner).is_some()
                    || self.is_index_type_arg_expr(inner, true)
            }
            ExprKind::Index {
                base: inner,
                index: inner_idx,
            } => {
                self.is_generic_type_receiver(inner) && self.is_index_type_arg_expr(inner_idx, true)
            }
            ExprKind::Unary {
                op: UnaryOp::Deref,
                operand,
            } => self.is_index_type_arg_expr(operand, true),
            _ => false,
        }
    }

    fn resolve_expr_as_type_arg(&mut self, expr: ExprId) -> TyId {
        let diag_count_before = self.pkg.diagnostics.len();
        let ty = self.resolve_expr_as_type_arg_inner(expr);
        if ty == TyId::ERROR
            && self.pkg.diagnostics.len() == diag_count_before
            && !self.pkg.diagnostics.has_errors()
        {
            self.pkg.diagnostics.push(
                Diagnostic::error("expected a valid type argument")
                    .with_code("E0202")
                    .with_label(self.pkg.ast.expr_span(expr), "not a valid type"),
            );
        }
        ty
    }

    fn resolve_expr_as_type_arg_inner(&mut self, expr: ExprId) -> TyId {
        let span = self.pkg.ast.expr_span(expr);
        let cur_pkg = self.cur_pkg();
        match self.pkg.ast.expr_kind(expr) {
            ExprKind::SelfType => self.func.owner_ty.unwrap_or_else(|| {
                self.pkg.diagnostics.push(
                    Diagnostic::error("`Self` is not available in this context")
                        .with_code("E0202")
                        .with_label(span, "unknown type `Self`"),
                );
                TyId::ERROR
            }),
            ExprKind::Ident(sym) => {
                if let Some(tp) = self.func.type_params.iter().find(|p| p.name == sym) {
                    return self.pkg.types.param(tp.index, tp.name);
                }
                if self.pkg.has_pkg_type_decl(cur_pkg, sym)
                    && let Some(ty) = self.resolve_call_conv_target(cur_pkg, sym, span, None)
                {
                    return ty;
                }
                match self.pkg.interner.resolve(sym) {
                    "bool" => return TyId::BOOL,
                    "string" => return TyId::STRING,
                    "int" => return TyId::INT,
                    "uint" => return TyId::UINT,
                    "i8" => return TyId::I8,
                    "i16" => return TyId::I16,
                    "i32" | "rune" => return TyId::I32,
                    "i64" => return TyId::I64,
                    "u8" | "byte" => return TyId::U8,
                    "u16" => return TyId::U16,
                    "u32" => return TyId::U32,
                    "u64" => return TyId::U64,
                    "f32" => return TyId::F32,
                    "f64" => return TyId::F64,
                    "Ast" if self.pkg.macro_mode => return TyId::AST,
                    _ => {}
                }
                self.resolve_call_conv_target(cur_pkg, sym, span, None)
                    .unwrap_or_else(|| {
                        let s = self.pkg.interner.resolve(sym);
                        self.pkg.diagnostics.push(
                            Diagnostic::error(format!("unknown type `{s}`"))
                                .with_code("E0202")
                                .with_label(span, "not found in this scope"),
                        );
                        TyId::ERROR
                    })
            }
            ExprKind::Field {
                base,
                field,
                field_span,
            } => {
                if let ExprKind::Ident(pkg_alias) = self.pkg.ast.expr_kind(base)
                    && !self.has_type_param(pkg_alias)
                    && let Some(target_pkg) = self
                        .pkg
                        .lookup_import(self.pkg.ast.expr_span(base).file, pkg_alias)
                {
                    return self
                        .resolve_call_conv_target(target_pkg, field, field_span, None)
                        .unwrap_or_else(|| {
                            let s = self.pkg.interner.resolve(field);
                            let ps = self.pkg.pkg_name_str(target_pkg).to_owned();
                            self.pkg.diagnostics.push(
                                Diagnostic::error(format!(
                                    "type `{s}` not found in package `{ps}`"
                                ))
                                .with_code("E0202")
                                .with_label(field_span, format!("not found in package `{ps}`")),
                            );
                            TyId::ERROR
                        });
                }
                let base_ty = self.resolve_expr_as_type_arg(base);
                if base_ty == TyId::ERROR {
                    return TyId::ERROR;
                }
                let is_self_base = matches!(self.pkg.ast.expr_kind(base), ExprKind::SelfType);
                let scope = self.fn_type_scope();
                self.pkg.resolve_assoc_projection(
                    None,
                    base_ty,
                    is_self_base,
                    field,
                    field_span,
                    &scope,
                )
            }
            ExprKind::Unary {
                op: UnaryOp::Deref,
                operand,
            } => {
                let inner = self.resolve_expr_as_type_arg(operand);
                if inner == TyId::ERROR {
                    TyId::ERROR
                } else {
                    self.pkg.types.ptr(inner)
                }
            }
            ExprKind::Index { base, index } => match self.extract_type_receiver(base) {
                Some(TypeReceiver::Nominal {
                    owner,
                    explicit_args: None,
                    explicit_index_arg: None,
                    span: base_span,
                }) => {
                    let owner_pkg = self.pkg.owner_pkg(owner);
                    let owner_name = self.pkg.owner_name(owner);
                    self.pkg
                        .check_exported(cur_pkg, owner_pkg, owner_name, base_span, "type");
                    let ts = self.pkg.interner.resolve(owner_name).to_owned();
                    let tparams = match owner {
                        OwnerType::Struct(sid) => {
                            self.pkg.demand_item(MacroItemKey::Struct(sid));
                            self.pkg.structs[sid.index()].type_params.clone()
                        }
                        OwnerType::Enum(eid) => {
                            self.pkg.demand_item(MacroItemKey::Enum(eid));
                            self.pkg.enums[eid.index()].type_params.clone()
                        }
                        OwnerType::Newtype(nid) => {
                            self.pkg.demand_item(MacroItemKey::Newtype(nid));
                            self.pkg.newtypes[nid.index()].type_params.clone()
                        }
                    };
                    let args = self.resolve_receiver_type_args(
                        &tparams,
                        None,
                        Some(index),
                        span,
                        &format!("type `{ts}`"),
                    );
                    if args.contains(&TyId::ERROR) {
                        return TyId::ERROR;
                    }
                    match owner {
                        OwnerType::Struct(sid) => self.pkg.types.struct_ty(sid, args),
                        OwnerType::Enum(eid) => self.pkg.types.enum_ty(eid, args),
                        OwnerType::Newtype(nid) => self.pkg.types.newtype_ty(nid, args),
                    }
                }
                Some(TypeReceiver::Alias {
                    alias_id,
                    explicit_args: None,
                    explicit_index_arg: None,
                    span: base_span,
                }) => self.resolve_alias_receiver(base, alias_id, None, Some(index), base_span),
                Some(TypeReceiver::BuiltinGeneric {
                    kind: BuiltinGenericRecv::Option,
                    explicit_args: None,
                    explicit_index_arg: None,
                    ..
                }) => {
                    let inner = self.resolve_expr_as_type_arg(index);
                    if inner == TyId::ERROR {
                        TyId::ERROR
                    } else {
                        self.pkg.types.option_ty(inner)
                    }
                }
                _ => {
                    self.pkg.diagnostics.push(
                        Diagnostic::error("expected a type argument")
                            .with_code("E0202")
                            .with_label(span, "not a valid type"),
                    );
                    TyId::ERROR
                }
            },
            ExprKind::GenericInst { base, args } => match self.pkg.ast.expr_kind(base) {
                ExprKind::SelfType => {
                    self.pkg.diagnostics.push(
                        Diagnostic::error("`Self` does not take type arguments")
                            .with_code("E0242")
                            .with_label(
                                span,
                                format!("expected 0 type arguments, found {}", args.len()),
                            ),
                    );
                    TyId::ERROR
                }
                ExprKind::Ident(sym) => {
                    if self.has_type_param(sym) {
                        let s = self.pkg.interner.resolve(sym);
                        self.pkg.diagnostics.push(
                            Diagnostic::error(format!(
                                "type parameter `{s}` does not take type arguments"
                            ))
                            .with_code("E0242")
                            .with_label(
                                span,
                                format!("expected 0 type arguments, found {}", args.len()),
                            ),
                        );
                        return TyId::ERROR;
                    }
                    self.resolve_call_conv_target(cur_pkg, sym, span, Some(args))
                        .unwrap_or_else(|| {
                            let s = self.pkg.interner.resolve(sym);
                            self.pkg.diagnostics.push(
                                Diagnostic::error(format!("unknown type `{s}`"))
                                    .with_code("E0202")
                                    .with_label(span, "not a valid generic type"),
                            );
                            TyId::ERROR
                        })
                }
                ExprKind::Field {
                    base: pkg_base,
                    field,
                    field_span,
                } => {
                    if let ExprKind::Ident(pkg_alias) = self.pkg.ast.expr_kind(pkg_base)
                        && !self.has_value_binding(pkg_alias, self.pkg.ast.expr_context(pkg_base))
                        && !self.has_type_param(pkg_alias)
                        && let Some(target_pkg) = self
                            .pkg
                            .lookup_import(self.pkg.ast.expr_span(pkg_base).file, pkg_alias)
                    {
                        return self
                            .resolve_call_conv_target(target_pkg, field, field_span, Some(args))
                            .unwrap_or_else(|| {
                                let s = self.pkg.interner.resolve(field);
                                let ps = self.pkg.pkg_name_str(target_pkg).to_owned();
                                self.pkg.diagnostics.push(
                                    Diagnostic::error(format!(
                                        "type `{s}` not found in package `{ps}`"
                                    ))
                                    .with_code("E0202")
                                    .with_label(field_span, format!("not found in package `{ps}`")),
                                );
                                TyId::ERROR
                            });
                    }
                    self.pkg.diagnostics.push(
                        Diagnostic::error("expected a generic type")
                            .with_code("E0202")
                            .with_label(span, "not a valid generic type"),
                    );
                    TyId::ERROR
                }
                _ => {
                    self.pkg.diagnostics.push(
                        Diagnostic::error("expected a generic type")
                            .with_code("E0202")
                            .with_label(span, "not a valid generic type"),
                    );
                    TyId::ERROR
                }
            },
            _ => {
                self.pkg.diagnostics.push(
                    Diagnostic::error("expected a type argument")
                        .with_code("E0202")
                        .with_label(span, "not a valid type"),
                );
                TyId::ERROR
            }
        }
    }

    fn resolve_receiver_type_args(
        &mut self,
        params: &[TypeParamDef],
        explicit: Option<IdxRange<TypeId>>,
        explicit_index_arg: Option<ExprId>,
        span: Span,
        item_desc: &str,
    ) -> Vec<TyId> {
        if let Some(idx_expr) = explicit_index_arg {
            let expected_n = params.len();
            if expected_n != 1 {
                self.pkg.diagnostics.push(
                    Diagnostic::error(format!(
                        "{item_desc} expects {expected_n} type argument(s), found 1"
                    ))
                    .with_code("E0242")
                    .with_label(span, format!("expected {expected_n} type argument(s)")),
                );
                return (0..expected_n).map(|_| TyId::ERROR).collect();
            }
            let arg_ty = self.resolve_expr_as_type_arg(idx_expr);
            for &bound_iid in &params[0].bounds {
                self.pending_bounds.push(PendingBoundCheck {
                    ty: arg_ty,
                    interface: bound_iid,
                    span,
                    defer_if_assoc: false,
                });
            }
            return vec![arg_ty];
        }
        self.resolve_explicit_or_inferred_type_args(params, explicit, span, item_desc)
    }

    fn resolve_alias_receiver(
        &mut self,
        receiver: ExprId,
        alias_id: TypeAliasId,
        explicit_args: Option<IdxRange<TypeId>>,
        explicit_index_arg: Option<ExprId>,
        type_span: Span,
    ) -> TyId {
        self.pkg.demand_item(MacroItemKey::TypeAlias(alias_id));
        let alias_def = self.pkg.type_aliases[alias_id.index()].clone();
        self.pkg.check_exported(
            self.cur_pkg(),
            alias_def.pkg,
            alias_def.name,
            type_span,
            "type alias",
        );
        self.pkg.expr_resolutions[receiver.index()] = Some(Resolution::TypeAlias(alias_id));
        let aname = self.pkg.interner.resolve(alias_def.name).to_owned();
        let recv_span = self.pkg.ast.expr_span(receiver);
        let alias_args = self.resolve_receiver_type_args(
            &alias_def.type_params,
            explicit_args,
            explicit_index_arg,
            recv_span,
            &format!("type alias `{aname}`"),
        );
        if alias_args.contains(&TyId::ERROR) {
            return TyId::ERROR;
        }
        self.replay_alias_bound_proofs(alias_id, &alias_args, recv_span);
        if alias_args.is_empty() {
            alias_def.target
        } else {
            self.sub_ty_checked(alias_def.target, &alias_args, recv_span)
        }
    }

    pub(crate) fn replay_alias_bound_proofs(
        &mut self,
        aid: TypeAliasId,
        args: &[TyId],
        span: Span,
    ) {
        let Some(proofs) = self.pkg.alias_bound_proofs.get(&aid).cloned() else {
            return;
        };
        for (raw_base, dep_iface, _) in proofs {
            let sub_base = if args.is_empty() {
                raw_base
            } else {
                self.sub_ty_checked(raw_base, args, span)
            };
            if sub_base != TyId::ERROR {
                self.pending_bounds.push(PendingBoundCheck {
                    ty: sub_base,
                    interface: dep_iface,
                    span,
                    defer_if_assoc: true,
                });
            }
        }
    }

    fn check_enum_unit_variant_field(
        &mut self,
        expr_id: ExprId,
        enum_ty: TyId,
        eid: mink_types::EnumId,
        field: Symbol,
        field_span: Span,
    ) -> TyId {
        self.pkg.demand_item(MacroItemKey::Enum(eid));
        let def = self.pkg.enums[eid.index()].clone();
        let ename = self.pkg.interner.resolve(def.name).to_owned();
        if let Some((idx, vdef)) = def
            .variants
            .iter()
            .enumerate()
            .find(|(_, v)| v.name == field)
        {
            self.pkg
                .check_exported(self.cur_pkg(), def.pkg, field, field_span, "enum variant");
            if !vdef.fields.is_empty() {
                let vn = self.pkg.interner.resolve(field);
                self.pkg.diagnostics.push(
                    Diagnostic::error(format!(
                        "variant `{vn}` expects {} argument(s)",
                        vdef.fields.len()
                    ))
                    .with_code("E0243")
                    .with_label(field_span, format!("expected `{vn}(...)`")),
                );
            }
            self.pkg.expr_enum_inits[expr_id.index()] = Some(EnumInitInfo {
                variant_idx: idx as u32,
            });
            enum_ty
        } else {
            let vn = self.pkg.interner.resolve(field);
            self.pkg.diagnostics.push(
                Diagnostic::error(format!("enum `{ename}` has no variant `{vn}`"))
                    .with_code("E0244")
                    .with_label(field_span, "unknown variant")
                    .with_secondary_label(def.name_span, "enum defined here"),
            );
            TyId::ERROR
        }
    }

    fn check_field_access(
        &mut self,
        expr_id: ExprId,
        base: ExprId,
        field: Symbol,
        field_span: Span,
        expected: Option<TyId>,
    ) -> TyId {
        // Check imported package constants, globals, and first-class functions (`pkg.Const`, `pkg.Var`, `pkg.Func`).
        if let ExprKind::Ident(pkg_alias) = self.pkg.ast.expr_kind(base)
            && !self.has_value_binding(pkg_alias, self.pkg.ast.expr_context(base))
            && !self.has_type_param(pkg_alias)
            && let Some(target_pkg) = self
                .pkg
                .lookup_import(self.pkg.ast.expr_span(base).file, pkg_alias)
        {
            self.pkg.expr_resolutions[base.index()] = Some(Resolution::Package(target_pkg));
            match self
                .pkg
                .lookup_or_eval_const(target_pkg, field, Some(field_span))
            {
                ConstLookup::Found(cid) => {
                    self.pkg.check_exported(
                        self.cur_pkg(),
                        target_pkg,
                        field,
                        field_span,
                        "constant",
                    );
                    let cdef = self.pkg.consts[cid.index()].clone();
                    self.pkg.expr_resolutions[expr_id.index()] = Some(Resolution::Const(cid));
                    self.pkg.expr_const_values[expr_id.index()] = Some(cdef.value);
                    return cdef.ty;
                }
                ConstLookup::Failed => {
                    self.pkg.check_exported(
                        self.cur_pkg(),
                        target_pkg,
                        field,
                        field_span,
                        "constant",
                    );
                    return TyId::ERROR;
                }
                ConstLookup::NotFound => {}
            }
            if let Some(&gid) = self.pkg.global_by_name.get(&(target_pkg, field)) {
                if self.reject_macro_global_access(gid, field_span) {
                    return TyId::ERROR;
                }
                self.pkg.demand_item(MacroItemKey::Global(gid));
                self.pkg.check_exported(
                    self.cur_pkg(),
                    target_pkg,
                    field,
                    field_span,
                    "global variable",
                );
                let gty = self.pkg.resolve_global_ty(gid);
                self.pkg.expr_resolutions[expr_id.index()] = Some(Resolution::Global(gid));
                return gty;
            }
            if let Some(&fid) = self.pkg.func_by_name.get(&(target_pkg, field)) {
                if self.reject_macro_extern_access(fid, field_span) {
                    return TyId::ERROR;
                }
                self.pkg.demand_item(MacroItemKey::Func(fid));
                self.pkg
                    .check_exported(self.cur_pkg(), target_pkg, field, field_span, "function");
                self.pkg.expr_resolutions[expr_id.index()] = Some(Resolution::Func(fid));
                let sig = self.pkg.functions[fid.index()].clone();
                if sig.type_params.is_empty() {
                    let param_tys: Vec<TyId> = sig.params.iter().map(|&(_, t, _)| t).collect();
                    return self.pkg.types.func_ty_variadic(
                        param_tys,
                        sig.return_ty,
                        sig.variadic_elem.is_some(),
                    );
                }
                return TyId::ERROR;
            }
            let ps = self.pkg.pkg_name_str(target_pkg).to_owned();
            let fs = self.pkg.interner.resolve(field);
            self.pkg.diagnostics.push(
                Diagnostic::error(format!("item `{fs}` not found in package `{ps}`"))
                    .with_code("E0205")
                    .with_label(field_span, format!("not found in package `{ps}`")),
            );
            return TyId::ERROR;
        }

        if !self.is_pkg_const_ident(base)
            && let Some(tr) = self.extract_type_receiver(base)
        {
            match tr {
                TypeReceiver::Nominal {
                    owner: OwnerType::Enum(eid),
                    explicit_args,
                    explicit_index_arg,
                    span: type_span,
                } => {
                    self.pkg.demand_item(MacroItemKey::Enum(eid));
                    let def = self.pkg.enums[eid.index()].clone();
                    self.pkg
                        .check_exported(self.cur_pkg(), def.pkg, def.name, type_span, "enum");
                    self.pkg.expr_resolutions[base.index()] = Some(Resolution::Enum(eid));
                    let ename = self.pkg.interner.resolve(def.name).to_owned();
                    let base_span = self.pkg.ast.expr_span(base);
                    let resolved_args = self.resolve_receiver_type_args(
                        &def.type_params,
                        explicit_args,
                        explicit_index_arg,
                        base_span,
                        &format!("enum `{ename}`"),
                    );
                    if resolved_args.contains(&TyId::ERROR) {
                        return TyId::ERROR;
                    }
                    let enum_ty = self.pkg.types.enum_ty(eid, resolved_args);
                    if let Some(exp) = expected {
                        let exp_r = self.resolve_ty(exp);
                        if matches!(self.pkg.types.kind(exp_r), TyKind::Enum(eeid, _) if *eeid == eid)
                        {
                            let _ = self.unify(exp_r, enum_ty);
                        }
                    }
                    if let Some((idx, vdef)) = def
                        .variants
                        .iter()
                        .enumerate()
                        .find(|(_, v)| v.name == field)
                    {
                        self.pkg.check_exported(
                            self.cur_pkg(),
                            def.pkg,
                            field,
                            field_span,
                            "enum variant",
                        );
                        if !vdef.fields.is_empty() {
                            let vn = self.pkg.interner.resolve(field);
                            self.pkg.diagnostics.push(
                                Diagnostic::error(format!(
                                    "variant `{vn}` expects {} argument(s)",
                                    vdef.fields.len()
                                ))
                                .with_code("E0243")
                                .with_label(field_span, format!("expected `{vn}(...)`")),
                            );
                        }
                        self.pkg.expr_enum_inits[expr_id.index()] = Some(EnumInitInfo {
                            variant_idx: idx as u32,
                        });
                        return self.resolve_ty(enum_ty);
                    } else {
                        let vn = self.pkg.interner.resolve(field);
                        self.pkg.diagnostics.push(
                            Diagnostic::error(format!("enum `{ename}` has no variant `{vn}`"))
                                .with_code("E0244")
                                .with_label(field_span, "unknown variant")
                                .with_secondary_label(def.name_span, "enum defined here"),
                        );
                        return TyId::ERROR;
                    }
                }
                TypeReceiver::Alias {
                    alias_id,
                    explicit_args,
                    explicit_index_arg,
                    span: type_span,
                } => {
                    let expanded = self.resolve_alias_receiver(
                        base,
                        alias_id,
                        explicit_args,
                        explicit_index_arg,
                        type_span,
                    );
                    if let Some(exp) = expected {
                        let exp_r = self.resolve_ty(exp);
                        let _ = self.unify(exp_r, expanded);
                    }
                    let expanded = self.resolve_ty(expanded);
                    if expanded == TyId::ERROR {
                        return TyId::ERROR;
                    }
                    match *self.pkg.types.kind(expanded) {
                        TyKind::Enum(eid, _) => {
                            return self.check_enum_unit_variant_field(
                                expr_id, expanded, eid, field, field_span,
                            );
                        }
                        TyKind::Option(_) if self.pkg.interner.resolve(field) == "None" => {
                            self.pkg.expr_enum_inits[expr_id.index()] =
                                Some(EnumInitInfo { variant_idx: 0 });
                            return expanded;
                        }
                        _ => {}
                    }
                }
                TypeReceiver::BuiltinGeneric {
                    kind: BuiltinGenericRecv::Option,
                    explicit_args,
                    explicit_index_arg,
                    span: type_span,
                } if self.pkg.interner.resolve(field) == "None" => {
                    let opt_ty = self.resolve_builtin_generic_receiver(
                        BuiltinGenericRecv::Option,
                        explicit_args,
                        explicit_index_arg,
                        type_span,
                        expected,
                    );
                    if opt_ty == TyId::ERROR {
                        return TyId::ERROR;
                    }
                    self.pkg.expr_enum_inits[expr_id.index()] =
                        Some(EnumInitInfo { variant_idx: 0 });
                    return self.resolve_ty(opt_ty);
                }
                TypeReceiver::SelfType { ty, .. } => match *self.pkg.types.kind(ty) {
                    TyKind::Enum(eid, _) => {
                        self.pkg.demand_item(MacroItemKey::Enum(eid));
                        let def = self.pkg.enums[eid.index()].clone();
                        if let Some((idx, vdef)) = def
                            .variants
                            .iter()
                            .enumerate()
                            .find(|(_, v)| v.name == field)
                        {
                            if !vdef.fields.is_empty() {
                                let vn = self.pkg.interner.resolve(field);
                                self.pkg.diagnostics.push(
                                    Diagnostic::error(format!(
                                        "variant `{vn}` expects {} argument(s)",
                                        vdef.fields.len()
                                    ))
                                    .with_code("E0243")
                                    .with_label(field_span, format!("expected `{vn}(...)`")),
                                );
                            }
                            self.pkg.expr_enum_inits[expr_id.index()] = Some(EnumInitInfo {
                                variant_idx: idx as u32,
                            });
                            return ty;
                        }
                    }
                    TyKind::Option(_) if self.pkg.interner.resolve(field) == "None" => {
                        self.pkg.expr_enum_inits[expr_id.index()] =
                            Some(EnumInitInfo { variant_idx: 0 });
                        return ty;
                    }
                    _ => {}
                },
                TypeReceiver::AssocExpr { expr: assoc_expr } => {
                    let resolved = self.resolve_expr_as_type_arg(assoc_expr);
                    if let Some(exp) = expected {
                        let exp_r = self.resolve_ty(exp);
                        let _ = self.unify(exp_r, resolved);
                    }
                    let resolved = self.resolve_ty(resolved);
                    if resolved == TyId::ERROR {
                        return TyId::ERROR;
                    }
                    match *self.pkg.types.kind(resolved) {
                        TyKind::Enum(eid, _) => {
                            return self.check_enum_unit_variant_field(
                                expr_id, resolved, eid, field, field_span,
                            );
                        }
                        TyKind::Option(_) if self.pkg.interner.resolve(field) == "None" => {
                            self.pkg.expr_enum_inits[expr_id.index()] =
                                Some(EnumInitInfo { variant_idx: 0 });
                            return resolved;
                        }
                        _ => {
                            let cur_s = self.pkg.ty_name(resolved);
                            let assoc_span = self.pkg.ast.expr_span(assoc_expr);
                            self.pkg.diagnostics.push(
                                Diagnostic::error(format!(
                                    "type `{cur_s}` cannot be used as a value"
                                ))
                                .with_code("E0214")
                                .with_label(assoc_span, "expected a value, found a type"),
                            );
                            return TyId::ERROR;
                        }
                    }
                }
                _ => {}
            }
        }

        let base_ty = self.check_expr(base, None);
        let mut cur = self.resolve_ty(base_ty);
        if cur == TyId::ERROR {
            return TyId::ERROR;
        }

        let mut derefs = 0u8;
        loop {
            cur = self.peel_ty(cur);
            if let Some(inner) = self.pkg.types.pointee(cur) {
                derefs += 1;
                cur = self.resolve_ty(inner);
            } else {
                break;
            }
        }

        let TyKind::Struct(sid, sargs) = self.pkg.types.kind(cur).clone() else {
            let cur_s = self.pkg.ty_name(base_ty);
            let fs = self.pkg.interner.resolve(field);
            self.pkg.diagnostics.push(
                Diagnostic::error(format!("cannot access field `{fs}` on type `{cur_s}`"))
                    .with_code("E0230")
                    .with_label(field_span, "not a struct or pointer to struct"),
            );
            return TyId::ERROR;
        };

        self.pkg.demand_item(MacroItemKey::Struct(sid));
        let def = self.pkg.structs[sid.index()].clone();
        if let Some((idx, fdef)) = def.fields.iter().enumerate().find(|(_, f)| f.name == field) {
            self.pkg
                .check_exported(self.cur_pkg(), def.pkg, field, field_span, "field");
            self.pkg.expr_fields[expr_id.index()] = Some(FieldAccessInfo {
                struct_id: sid,
                field_idx: idx as u32,
                auto_deref_count: derefs,
            });
            if sargs.is_empty() {
                fdef.ty
            } else {
                self.sub_ty_checked(fdef.ty, &sargs, field_span)
            }
        } else {
            let fs = self.pkg.interner.resolve(field);
            let ss = self.pkg.interner.resolve(def.name);
            self.pkg.diagnostics.push(
                Diagnostic::error(format!("no field `{fs}` on struct `{ss}`"))
                    .with_code("E0228")
                    .with_label(field_span, "unknown field")
                    .with_secondary_label(def.name_span, "struct defined here"),
            );
            TyId::ERROR
        }
    }

    fn check_tuple_index(
        &mut self,
        expr_id: ExprId,
        base: ExprId,
        index: u32,
        index_span: Span,
    ) -> TyId {
        let base_ty = self.check_expr(base, None);
        let mut cur = self.resolve_ty(base_ty);
        if cur == TyId::ERROR {
            return TyId::ERROR;
        }

        let mut derefs = 0u8;
        loop {
            cur = self.peel_ty(cur);
            if let Some(inner) = self.pkg.types.pointee(cur) {
                derefs += 1;
                cur = self.resolve_ty(inner);
            } else {
                break;
            }
        }

        let TyKind::Tuple(elems) = self.pkg.types.kind(cur).clone() else {
            let cur_s = self.pkg.ty_name(base_ty);
            self.pkg.diagnostics.push(
                Diagnostic::error(format!(
                    "cannot tuple-index `.{index}` on non-tuple type `{cur_s}`"
                ))
                .with_code("E0231")
                .with_label(index_span, "expected a tuple"),
            );
            return TyId::ERROR;
        };

        if let Some(&elem_ty) = elems.get(index as usize) {
            self.pkg.expr_tuple_indices[expr_id.index()] = Some(TupleIndexInfo {
                index,
                auto_deref_count: derefs,
            });
            elem_ty
        } else {
            let cur_s = self.pkg.ty_name(cur);
            self.pkg.diagnostics.push(
                Diagnostic::error(format!("tuple index `{index}` out of bounds for `{cur_s}`"))
                    .with_code("E0232")
                    .with_label(
                        index_span,
                        format!("tuple has only {} element(s)", elems.len()),
                    ),
            );
            TyId::ERROR
        }
    }

    fn resolve_builtin_generic_receiver(
        &mut self,
        kind: BuiltinGenericRecv,
        explicit_args: Option<IdxRange<TypeId>>,
        explicit_index_arg: Option<ExprId>,
        span: Span,
        expected: Option<TyId>,
    ) -> TyId {
        let scope = self.fn_type_scope();
        let (expected_n, name_desc) = match kind {
            BuiltinGenericRecv::Option => (1, "Option"),
            BuiltinGenericRecv::Result => (2, "Result"),
        };
        let resolved: Vec<TyId> = if let Some(idx_expr) = explicit_index_arg {
            if expected_n != 1 {
                self.pkg.diagnostics.push(
                    Diagnostic::error(format!(
                        "`{name_desc}` expects {expected_n} type argument(s), found 1"
                    ))
                    .with_code("E0242")
                    .with_label(span, format!("expected {expected_n} type argument(s)")),
                );
                vec![TyId::ERROR; expected_n]
            } else {
                vec![self.resolve_expr_as_type_arg(idx_expr)]
            }
        } else if let Some(range) = explicit_args
            && !range.is_empty()
        {
            let ids: Vec<TypeId> = self.pkg.ast.type_slice(range).to_vec();
            if ids.len() != expected_n {
                self.pkg.diagnostics.push(
                    Diagnostic::error(format!(
                        "`{name_desc}` expects {expected_n} type argument(s), found {}",
                        ids.len()
                    ))
                    .with_code("E0242")
                    .with_label(span, format!("expected {expected_n} type argument(s)")),
                );
                vec![TyId::ERROR; expected_n]
            } else {
                ids.into_iter()
                    .map(|t| self.pkg.resolve_type(t, &scope))
                    .collect()
            }
        } else {
            (0..expected_n).map(|_| self.fresh_type_var(span)).collect()
        };
        if resolved.contains(&TyId::ERROR) {
            return TyId::ERROR;
        }
        let ty = match kind {
            BuiltinGenericRecv::Option => self.pkg.types.option_ty(resolved[0]),
            BuiltinGenericRecv::Result => self.pkg.types.result_ty(resolved[0], resolved[1]),
        };
        if let Some(exp) = expected {
            let exp_r = self.resolve_ty(exp);
            let same_ctor = matches!(
                (kind, self.pkg.types.kind(exp_r)),
                (BuiltinGenericRecv::Option, TyKind::Option(_))
                    | (BuiltinGenericRecv::Result, TyKind::Result(_, _))
            );
            if same_ctor {
                let _ = self.unify(exp_r, ty);
            }
        }
        self.resolve_ty(ty)
    }

    fn ty_has_infer_var_ro(&self, ty: TyId) -> bool {
        let r = self.resolve_ty_readonly(ty);
        match self.pkg.types.kind(r) {
            TyKind::TypeVar(_) | TyKind::IntVar(_) | TyKind::FloatVar(_) => true,
            TyKind::Ptr(a)
            | TyKind::Slice(a)
            | TyKind::Array(a, _)
            | TyKind::Chan(a)
            | TyKind::Option(a) => self.ty_has_infer_var_ro(*a),
            TyKind::Map(a, b) | TyKind::Result(a, b) => {
                self.ty_has_infer_var_ro(*a) || self.ty_has_infer_var_ro(*b)
            }
            TyKind::Struct(_, args)
            | TyKind::Enum(_, args)
            | TyKind::Newtype(_, args)
            | TyKind::Tuple(args) => args.iter().any(|&a| self.ty_has_infer_var_ro(a)),
            TyKind::Func { params, ret, .. } => {
                params.iter().any(|&p| self.ty_has_infer_var_ro(p))
                    || self.ty_has_infer_var_ro(*ret)
            }
            TyKind::Assoc { base, .. } => self.ty_has_infer_var_ro(*base),
            _ => false,
        }
    }

    fn resolve_ty_readonly(&self, ty: TyId) -> TyId {
        match *self.pkg.types.kind(ty) {
            TyKind::TypeVar(v) => match self.type_vars.get(v as usize).and_then(|o| *o) {
                Some(bound) if bound != ty => self.resolve_ty_readonly(bound),
                _ => ty,
            },
            TyKind::IntVar(v) => match self.int_vars.get(v as usize).and_then(|o| *o) {
                Some(bound) if bound != ty => self.resolve_ty_readonly(bound),
                _ => ty,
            },
            TyKind::FloatVar(v) => match self.float_vars.get(v as usize).and_then(|o| *o) {
                Some(bound) if bound != ty => self.resolve_ty_readonly(bound),
                _ => ty,
            },
            _ => ty,
        }
    }

    fn lookup_assoc_type_on(
        &self,
        base_ty: TyId,
        is_self_base: bool,
        name: Symbol,
        scope: &TypeScope,
    ) -> AssocTypeLookup {
        if base_ty == TyId::ERROR {
            return AssocTypeLookup::NotFound;
        }
        if scope.self_ty == Some(base_ty) && scope.assoc_map.contains_key(&name) {
            return AssocTypeLookup::Accessible;
        }
        let assoc_is_exported = mink_types::is_exported(self.pkg.interner.resolve(name));
        if let TyKind::Param(idx, _) = *self.pkg.types.kind(base_ty)
            && let Some(tp) = scope.params.iter().find(|p| p.index == idx)
        {
            let mut found_inaccessible = false;
            for iid in self.pkg.expand_bounds_transitive(&tp.bounds) {
                let iface_def = &self.pkg.interfaces[iid.index()];
                if iface_def.assoc_types.iter().any(|a| a.name == name) {
                    if iface_def.pkg == scope.pkg || assoc_is_exported {
                        return AssocTypeLookup::Accessible;
                    }
                    found_inaccessible = true;
                }
            }
            return if found_inaccessible {
                AssocTypeLookup::Inaccessible
            } else {
                AssocTypeLookup::NotFound
            };
        }
        if self.ty_has_infer_var_ro(base_ty) {
            return AssocTypeLookup::NotFound;
        }
        let required_super_iface: Option<InterfaceId> =
            if is_self_base && let Some(impl_iface) = scope.impl_interface {
                self.pkg.interfaces[impl_iface.index()]
                    .all_super_interfaces
                    .iter()
                    .copied()
                    .find(|&sup| {
                        self.pkg.interfaces[sup.index()]
                            .assoc_types
                            .iter()
                            .any(|a| a.name == name)
                    })
            } else {
                None
            };
        let mut found_inaccessible = false;
        for imp in &self.pkg.impls {
            let iface = imp.interface;
            if let Some(req_sup) = required_super_iface
                && iface != req_sup
            {
                continue;
            }
            if !imp.assoc_types.contains_key(&name) {
                continue;
            }
            let Some(matched) = match_impl_target(
                &self.pkg.types,
                imp.target_ty,
                base_ty,
                imp.type_params.len(),
            ) else {
                continue;
            };
            let bounds_ok = imp.type_params.iter().enumerate().all(|(i, tp)| {
                tp.bounds.iter().all(|&req_iid| {
                    self.pkg
                        .find_interface_impl(matched[i], req_iid, &scope.params)
                        .is_some()
                })
            });
            if bounds_ok {
                let iface_def = &self.pkg.interfaces[iface.index()];
                let iface_is_exported =
                    mink_types::is_exported(self.pkg.interner.resolve(iface_def.name));
                if iface_def.pkg == scope.pkg || (iface_is_exported && assoc_is_exported) {
                    return AssocTypeLookup::Accessible;
                }
                found_inaccessible = true;
            }
        }
        if found_inaccessible {
            AssocTypeLookup::Inaccessible
        } else {
            AssocTypeLookup::NotFound
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn check_type_param_static_call(
        &mut self,
        call_id: ExprId,
        param_ty: TyId,
        index: u32,
        is_self_base: bool,
        method: Symbol,
        method_span: Span,
        explicit_method_targs: Option<IdxRange<TypeId>>,
        arg_ids: Vec<ExprId>,
        expected: Option<TyId>,
    ) -> TyId {
        let call_span = self.pkg.ast.expr_span(call_id);
        let bounds = self
            .func
            .type_params
            .iter()
            .find(|p| p.index == index)
            .map(|tp| tp.bounds.clone())
            .unwrap_or_default();
        let mut static_found: Vec<(InterfaceId, usize)> = Vec::new();
        let mut non_static_found: Vec<(InterfaceId, usize)> = Vec::new();
        for iid in self.pkg.expand_bounds_transitive(&bounds) {
            if let Some((m_idx, im)) = self.pkg.interfaces[iid.index()]
                .methods
                .iter()
                .enumerate()
                .find(|(_, m)| m.name == method)
            {
                if matches!(im.receiver, ReceiverKind::None) {
                    static_found.push((iid, m_idx));
                } else {
                    non_static_found.push((iid, m_idx));
                }
            }
        }
        if static_found.is_empty() {
            let scope = self.fn_type_scope();
            let assoc_lookup = self.lookup_assoc_type_on(param_ty, is_self_base, method, &scope);
            if assoc_lookup == AssocTypeLookup::Accessible
                || (assoc_lookup == AssocTypeLookup::Inaccessible && non_static_found.is_empty())
            {
                if let Some(targs) = explicit_method_targs {
                    let ms = self.pkg.interner.resolve(method);
                    self.pkg.diagnostics.push(
                        Diagnostic::error(format!(
                            "associated type `{ms}` does not take type arguments"
                        ))
                        .with_code("E0242")
                        .with_label(
                            call_span,
                            format!("expected 0 type arguments, found {}", targs.len()),
                        ),
                    );
                    for a in arg_ids {
                        self.check_expr(a, None);
                    }
                    return TyId::ERROR;
                }
                let assoc_ty = self.pkg.resolve_assoc_projection(
                    None,
                    param_ty,
                    is_self_base,
                    method,
                    method_span,
                    &scope,
                );
                let dst_ty = self.finalize_expr_conv_ty(assoc_ty, method_span);
                return self.check_conversion_to_ty(call_id, dst_ty, None, call_span, &arg_ids);
            }
        }
        let found: Vec<(InterfaceId, usize, bool)> = if !static_found.is_empty() {
            static_found
                .into_iter()
                .map(|(iid, m)| (iid, m, true))
                .collect()
        } else {
            non_static_found
                .into_iter()
                .map(|(iid, m)| (iid, m, false))
                .collect()
        };
        if found.len() == 1 {
            let (iid, m_idx, is_static) = found[0];
            self.pkg.demand_item(MacroItemKey::Interface(iid));
            let iface_pkg = self.pkg.interfaces[iid.index()].pkg;
            self.pkg
                .check_exported(self.cur_pkg(), iface_pkg, method, method_span, "method");
            let im = self.pkg.interfaces[iid.index()].methods[m_idx].clone();
            let ms = self.pkg.interner.resolve(method).to_owned();
            if !is_static {
                self.pkg.diagnostics.push(
                    Diagnostic::error(format!(
                        "method `{ms}` requires a receiver and cannot be called statically"
                    ))
                    .with_code("E0234")
                    .with_label(method_span, "requires a value or pointer receiver"),
                );
            }
            let method_type_args = self.resolve_explicit_or_inferred_type_args(
                &im.type_params,
                explicit_method_targs,
                call_span,
                &format!("method `{ms}`"),
            );
            let empty_assoc = HashMap::new();
            let sub_params: Vec<(Symbol, TyId, Span)> = im
                .params
                .iter()
                .map(|&(pn, pty, ps)| {
                    let sub = substitute_self_assoc_and_method_params(
                        &mut self.pkg.types,
                        pty,
                        param_ty,
                        iid,
                        &empty_assoc,
                        &method_type_args,
                    );
                    (pn, sub, ps)
                })
                .collect();
            let sub_variadic_elem = im.variadic_elem.map(|ve| {
                substitute_self_assoc_and_method_params(
                    &mut self.pkg.types,
                    ve,
                    param_ty,
                    iid,
                    &empty_assoc,
                    &method_type_args,
                )
            });
            let sub_ret = substitute_self_assoc_and_method_params(
                &mut self.pkg.types,
                im.return_ty,
                param_ty,
                iid,
                &empty_assoc,
                &method_type_args,
            );
            self.pkg.expr_method_calls[call_id.index()] = Some(MethodCallInfo {
                dispatch: MethodDispatch::InterfaceBound {
                    param_ty,
                    interface: iid,
                    method_idx: m_idx as u32,
                },
                receiver_mode: ReceiverMode::Static,
            });
            self.pkg.expr_call_type_args[call_id.index()] = method_type_args;
            let ret = self.check_raw_call_args(
                call_id,
                Some(im.name),
                im.name_span,
                &sub_params,
                sub_variadic_elem,
                sub_ret,
                arg_ids,
            );
            let ret = self.resolve_ty(ret);
            if let Some(exp) = expected {
                let exp_r = self.resolve_ty(exp);
                if !self.pkg.types.is_interface(exp_r) {
                    let _ = self.unify(exp_r, ret);
                }
            }
            return self.resolve_ty(ret);
        }
        let ts = self.pkg.ty_name(param_ty);
        let ms = self.pkg.interner.resolve(method);
        if found.is_empty() {
            self.pkg.diagnostics.push(
                Diagnostic::error(format!(
                    "no associated function `{ms}` found for type parameter `{ts}`"
                ))
                .with_code("E0233")
                .with_label(
                    method_span,
                    format!("add an interface bound to `{ts}` providing `{ms}`"),
                ),
            );
        } else {
            self.pkg.diagnostics.push(
                Diagnostic::error(format!(
                    "ambiguous associated function `{ms}` on type parameter `{ts}`"
                ))
                .with_code("E0258")
                .with_label(method_span, "multiple interface bounds define this method"),
            );
        }
        for a in arg_ids {
            self.check_expr(a, None);
        }
        TyId::ERROR
    }

    #[allow(clippy::too_many_arguments)]
    fn check_static_interface_method_call(
        &mut self,
        call_id: ExprId,
        target_ty: TyId,
        is_self_base: bool,
        method: Symbol,
        method_span: Span,
        explicit_method_targs: Option<IdxRange<TypeId>>,
        arg_ids: Vec<ExprId>,
        expected: Option<TyId>,
    ) -> TyId {
        let call_span = self.pkg.ast.expr_span(call_id);
        let target_ty = self.resolve_ty(target_ty);
        if target_ty == TyId::ERROR {
            for a in arg_ids {
                self.check_expr(a, None);
            }
            return TyId::ERROR;
        }
        if let TyKind::Param(index, _) = *self.pkg.types.kind(target_ty) {
            return self.check_type_param_static_call(
                call_id,
                target_ty,
                index,
                is_self_base,
                method,
                method_span,
                explicit_method_targs,
                arg_ids,
                expected,
            );
        }
        let cur_pkg = self.cur_pkg();
        let origin_file = self.pkg.ast.resolve_origin_file(call_span.file);
        let imported_pkgs: HashSet<PkgId> = self
            .pkg
            .file_imports
            .get(&origin_file)
            .map(|m| m.values().copied().collect())
            .unwrap_or_default();
        let method_exported = mink_types::is_exported(self.pkg.interner.resolve(method));
        let has_infer = self.ty_has_infer_var_ro(target_ty);

        let mut accessible_static: Vec<(mink_types::ImplId, usize, Vec<TyId>)> = Vec::new();
        let mut accessible_non_static: Vec<(mink_types::ImplId, usize)> = Vec::new();
        let mut inaccessible_private: Vec<(PkgId, Symbol, bool)> = Vec::new();

        for imp in &self.pkg.impls {
            if imp.target_ty == TyId::ERROR {
                continue;
            }
            let iface = &self.pkg.interfaces[imp.interface.index()];
            let Some((m_idx, im)) = iface
                .methods
                .iter()
                .enumerate()
                .find(|(_, m)| m.name == method)
            else {
                continue;
            };
            let matched_opt: Option<Vec<TyId>> = if has_infer {
                let matched = match_impl_target(
                    &self.pkg.types,
                    imp.target_ty,
                    target_ty,
                    imp.type_params.len(),
                );
                matched.filter(|m_args| {
                    for (i, tp) in imp.type_params.iter().enumerate() {
                        if self.ty_has_infer_var_ro(m_args[i]) {
                            continue;
                        }
                        for &req_iid in &tp.bounds {
                            if self
                                .pkg
                                .find_interface_impl(m_args[i], req_iid, &self.func.type_params)
                                .is_none()
                            {
                                return false;
                            }
                        }
                    }
                    true
                })
            } else {
                match self
                    .pkg
                    .find_interface_impl(target_ty, imp.interface, &self.func.type_params)
                {
                    Some(ImplMatch::Impl { impl_id, type_args }) if impl_id == imp.id => {
                        Some(type_args)
                    }
                    _ => None,
                }
            };
            let Some(matched_args) = matched_opt else {
                continue;
            };

            let iface_exported = mink_types::is_exported(self.pkg.interner.resolve(iface.name));
            let pkg_in_scope = imp.pkg == cur_pkg
                || imported_pkgs.contains(&iface.pkg)
                || imported_pkgs.contains(&imp.pkg);
            let is_accessible =
                iface.pkg == cur_pkg || (pkg_in_scope && iface_exported && method_exported);

            if is_accessible {
                if matches!(im.receiver, ReceiverKind::None) {
                    accessible_static.push((imp.id, m_idx, matched_args));
                } else {
                    accessible_non_static.push((imp.id, m_idx));
                }
            } else if pkg_in_scope {
                inaccessible_private.push((iface.pkg, iface.name, method_exported));
            }
        }

        if accessible_static.len() == 1 {
            let (imp_id, m_idx, matched_impl_args) = accessible_static.pop().unwrap();
            self.pkg.demand_item(MacroItemKey::Impl(imp_id));
            let imp = self.pkg.impls[imp_id.index()].clone();
            let iface_pkg = self.pkg.interfaces[imp.interface.index()].pkg;
            self.pkg
                .check_exported(cur_pkg, iface_pkg, method, method_span, "method");
            let fid = imp.method_funcs[m_idx];
            let is_default = imp.method_is_default[m_idx];
            let valid_fid = fid.index() < self.pkg.functions.len()
                && self.pkg.functions[fid.index()].name == method
                && (is_default || self.pkg.functions[fid.index()].impl_id == Some(imp_id));
            if !valid_fid {
                for a in arg_ids {
                    self.check_expr(a, None);
                }
                return TyId::ERROR;
            }
            self.pkg.demand_item(MacroItemKey::Func(fid));
            if is_default {
                self.used_impl_proofs.push((target_ty, imp.interface));
            }
            for (tp, &matched_arg) in imp.type_params.iter().zip(&matched_impl_args) {
                for &req_iid in &tp.bounds {
                    if self.ty_has_infer_var_ro(matched_arg) {
                        self.pending_bounds.push(PendingBoundCheck {
                            ty: matched_arg,
                            interface: req_iid,
                            span: call_span,
                            defer_if_assoc: false,
                        });
                    } else {
                        self.used_impl_proofs.push((matched_arg, req_iid));
                    }
                }
            }
            let target = self.pkg.functions[fid.index()].clone();
            let ms = self.pkg.interner.resolve(method).to_owned();
            let method_tparams = &target.type_params[target.impl_type_param_count..];
            let method_args = self.resolve_explicit_or_inferred_type_args(
                method_tparams,
                explicit_method_targs,
                call_span,
                &format!("method `{ms}`"),
            );
            let mut call_type_args = if is_default {
                vec![target_ty]
            } else {
                matched_impl_args
            };
            call_type_args.extend(method_args);
            self.pkg.expr_method_calls[call_id.index()] = Some(MethodCallInfo {
                dispatch: MethodDispatch::Direct(fid),
                receiver_mode: ReceiverMode::Static,
            });
            self.pkg.expr_call_type_args[call_id.index()] = call_type_args.clone();
            return self.check_call_args_instantiated(
                call_id,
                &target,
                &call_type_args,
                arg_ids,
                expected,
            );
        }

        if accessible_static.is_empty() {
            let scope = self.fn_type_scope();
            let assoc_lookup = self.lookup_assoc_type_on(target_ty, is_self_base, method, &scope);
            if assoc_lookup == AssocTypeLookup::Accessible
                || (assoc_lookup == AssocTypeLookup::Inaccessible
                    && accessible_non_static.is_empty()
                    && inaccessible_private.is_empty())
            {
                if let Some(targs) = explicit_method_targs {
                    let ms = self.pkg.interner.resolve(method);
                    self.pkg.diagnostics.push(
                        Diagnostic::error(format!(
                            "associated type `{ms}` does not take type arguments"
                        ))
                        .with_code("E0242")
                        .with_label(
                            call_span,
                            format!("expected 0 type arguments, found {}", targs.len()),
                        ),
                    );
                    for a in arg_ids {
                        self.check_expr(a, None);
                    }
                    return TyId::ERROR;
                }
                let assoc_ty = self.pkg.resolve_assoc_projection(
                    None,
                    target_ty,
                    is_self_base,
                    method,
                    method_span,
                    &scope,
                );
                let dst_ty = self.finalize_expr_conv_ty(assoc_ty, method_span);
                return self.check_conversion_to_ty(call_id, dst_ty, None, call_span, &arg_ids);
            }
        }

        let ts = self.pkg.ty_name(target_ty);
        let ms = self.pkg.interner.resolve(method).to_owned();
        if accessible_static.len() > 1 {
            self.pkg.diagnostics.push(
                Diagnostic::error(format!(
                    "ambiguous associated function `{ms}` on type `{ts}`"
                ))
                .with_code("E0258")
                .with_label(method_span, "defined by multiple implemented interfaces"),
            );
        } else if !accessible_non_static.is_empty() {
            self.pkg.diagnostics.push(
                Diagnostic::error(format!(
                    "method `{ms}` requires a receiver and cannot be called statically"
                ))
                .with_code("E0234")
                .with_label(method_span, "requires a value or pointer receiver"),
            );
        } else if let Some(&(iface_pkg, iface_name, m_exp)) = inaccessible_private.first() {
            let ps = self.pkg.pkg_name_str(iface_pkg).to_owned();
            if !m_exp {
                self.pkg.diagnostics.push(
                    Diagnostic::error(format!("method `{ms}` is private to package `{ps}`"))
                        .with_code("E0261")
                        .with_label(
                            method_span,
                            format!("cannot access unexported method `{ms}`"),
                        ),
                );
            } else {
                let is_s = self.pkg.interner.resolve(iface_name);
                self.pkg.diagnostics.push(
                    Diagnostic::error(format!("interface `{is_s}` is private to package `{ps}`"))
                        .with_code("E0261")
                        .with_label(
                            method_span,
                            format!("cannot access method through unexported interface `{is_s}`"),
                        ),
                );
            }
        } else {
            self.pkg.diagnostics.push(
                Diagnostic::error(format!(
                    "no associated function or variant `{ms}` on `{ts}`"
                ))
                .with_code("E0233")
                .with_label(method_span, "not found on this type"),
            );
        }
        for a in arg_ids {
            self.check_expr(a, None);
        }
        TyId::ERROR
    }

    /// Fallback for `s.FnSlice[i](x)` or `s.FnSlice[h.Idx](x)` when parsed as
    /// `MethodCall { receiver: s, method: FnSlice, type_args: [Named(i) | Assoc(...)], args: [x] }`:
    /// if `s` is a struct (or pointer/newtype to struct) with a callable container field `FnSlice`
    /// (`[]fn(...)` or `[N]fn(...)`) AND the bracket index resolves to a local, capture, constant,
    /// or field-access chain, type-checks as field-index + indirect call.
    #[allow(clippy::too_many_arguments)]
    fn try_check_field_index_call(
        &mut self,
        call_id: ExprId,
        recv_ty: TyId,
        field: Symbol,
        field_span: Span,
        idx_type_id: TypeId,
        arg_ids: &[ExprId],
    ) -> Option<TyId> {
        let mut cur = self.resolve_ty(recv_ty);
        let mut derefs = 0u8;
        loop {
            cur = self.peel_ty(cur);
            if let Some(inner) = self.pkg.types.pointee(cur) {
                derefs += 1;
                cur = self.resolve_ty(inner);
            } else {
                break;
            }
        }
        let TyKind::Struct(sid, sargs) = self.pkg.types.kind(cur).clone() else {
            return None;
        };
        let def = self.pkg.structs[sid.index()].clone();
        let (fidx, fdef) = def
            .fields
            .iter()
            .enumerate()
            .find(|(_, f)| f.name == field)?;
        let field_ty = if sargs.is_empty() {
            fdef.ty
        } else {
            self.sub_ty_checked(fdef.ty, &sargs, field_span)
        };
        let field_peeled = self.peel_ty(field_ty);
        let (elem_ty, is_array) = match *self.pkg.types.kind(field_peeled) {
            TyKind::Slice(elem) => (elem, false),
            TyKind::Array(elem, _) => (elem, true),
            _ => return None,
        };
        let elem_peeled = self.peel_ty(elem_ty);
        let TyKind::Func {
            params,
            ret,
            variadic,
        } = self.pkg.types.kind(elem_peeled).clone()
        else {
            return None;
        };

        let idx_span = self.pkg.ast.type_span(idx_type_id);
        let (index_expr, index_ty) = self.resolve_type_arg_as_value_index(idx_type_id)?;

        self.pkg.demand_item(MacroItemKey::Struct(sid));
        self.pkg
            .check_exported(self.cur_pkg(), def.pkg, field, field_span, "field");

        let index_ty = self.resolve_ty(index_ty);
        if let Err((exp, got)) = self.unify(TyId::INT, index_ty) {
            let exp_s = self.pkg.ty_name(exp);
            let got_s = self.pkg.ty_name(got);
            let container = if is_array { "array" } else { "slice" };
            self.pkg.diagnostics.push(
                Diagnostic::error(format!("{container} index must be `int`, found `{got_s}`"))
                    .with_code("E0206")
                    .with_label(idx_span, format!("expected `{exp_s}`, found `{got_s}`")),
            );
        }

        let resolved_idx_ty = self.resolve_ty(index_ty);
        self.pkg.expr_field_index_calls[call_id.index()] = Some(FieldIndexCallInfo {
            field: FieldAccessInfo {
                struct_id: sid,
                field_idx: fidx as u32,
                auto_deref_count: derefs,
            },
            field_ty,
            index_expr,
            index_ty: resolved_idx_ty,
            elem_ty,
        });

        let variadic_elem = if variadic {
            params
                .last()
                .and_then(|&last_ty| match *self.pkg.types.kind(last_ty) {
                    TyKind::Slice(el) => Some(el),
                    _ => None,
                })
        } else {
            None
        };
        let param_tuples: Vec<(Symbol, TyId, Span)> = params
            .into_iter()
            .map(|t| (self.pkg.underscore_sym, t, field_span))
            .collect();
        Some(self.check_raw_call_args(
            call_id,
            None,
            field_span,
            &param_tuples,
            variadic_elem,
            ret,
            arg_ids.to_vec(),
        ))
    }

    fn resolve_named_value_index(
        &mut self,
        sym: Symbol,
        span: Span,
        ctx: SyntaxContext,
    ) -> Option<(ValueIndexExpr, TyId)> {
        if let Some(found) = self.lookup_local_or_const(sym, ctx, span) {
            return Some(match found {
                FoundLexical::Local(lid, lty) => (
                    ValueIndexExpr::Var {
                        res: Resolution::Local(lid),
                        ty: lty,
                    },
                    lty,
                ),
                FoundLexical::Capture {
                    cap_ptr_local,
                    capture_idx,
                    ty: cty,
                } => (
                    ValueIndexExpr::Var {
                        res: Resolution::Capture {
                            cap_ptr_local,
                            capture_idx,
                        },
                        ty: cty,
                    },
                    cty,
                ),
                FoundLexical::LocalConst(cty, cval) => (
                    ValueIndexExpr::Const {
                        res: None,
                        value: cval,
                        ty: cty,
                    },
                    cty,
                ),
            });
        }
        if self.has_type_param(sym) {
            return None;
        }
        match self
            .pkg
            .lookup_or_eval_const(self.cur_pkg(), sym, Some(span))
        {
            ConstLookup::Found(cid) => {
                let cdef = self.pkg.consts[cid.index()].clone();
                Some((
                    ValueIndexExpr::Const {
                        res: Some(Resolution::Const(cid)),
                        value: cdef.value,
                        ty: cdef.ty,
                    },
                    cdef.ty,
                ))
            }
            ConstLookup::Failed => Some((ValueIndexExpr::Error, TyId::ERROR)),
            ConstLookup::NotFound => {
                if let Some(&gid) = self.pkg.global_by_name.get(&(self.cur_pkg(), sym)) {
                    if self.reject_macro_global_access(gid, span) {
                        Some((
                            ValueIndexExpr::Var {
                                res: Resolution::Global(gid),
                                ty: TyId::ERROR,
                            },
                            TyId::ERROR,
                        ))
                    } else {
                        self.pkg.demand_item(MacroItemKey::Global(gid));
                        let gty = self.pkg.resolve_global_ty(gid);
                        Some((
                            ValueIndexExpr::Var {
                                res: Resolution::Global(gid),
                                ty: gty,
                            },
                            gty,
                        ))
                    }
                } else {
                    None
                }
            }
        }
    }

    fn resolve_pkg_value_index(
        &mut self,
        target_pkg: PkgId,
        name: Symbol,
        span: Span,
    ) -> Option<(ValueIndexExpr, TyId)> {
        match self.pkg.lookup_or_eval_const(target_pkg, name, Some(span)) {
            ConstLookup::Found(cid) => {
                self.pkg
                    .check_exported(self.cur_pkg(), target_pkg, name, span, "constant");
                let cdef = self.pkg.consts[cid.index()].clone();
                Some((
                    ValueIndexExpr::Const {
                        res: Some(Resolution::Const(cid)),
                        value: cdef.value,
                        ty: cdef.ty,
                    },
                    cdef.ty,
                ))
            }
            ConstLookup::Failed => {
                self.pkg
                    .check_exported(self.cur_pkg(), target_pkg, name, span, "constant");
                Some((ValueIndexExpr::Error, TyId::ERROR))
            }
            ConstLookup::NotFound => {
                let &gid = self.pkg.global_by_name.get(&(target_pkg, name))?;
                if self.reject_macro_global_access(gid, span) {
                    Some((
                        ValueIndexExpr::Var {
                            res: Resolution::Global(gid),
                            ty: TyId::ERROR,
                        },
                        TyId::ERROR,
                    ))
                } else {
                    self.pkg.demand_item(MacroItemKey::Global(gid));
                    self.pkg.check_exported(
                        self.cur_pkg(),
                        target_pkg,
                        name,
                        span,
                        "global variable",
                    );
                    let gty = self.pkg.resolve_global_ty(gid);
                    Some((
                        ValueIndexExpr::Var {
                            res: Resolution::Global(gid),
                            ty: gty,
                        },
                        gty,
                    ))
                }
            }
        }
    }

    fn resolve_value_index_field(
        &mut self,
        base_expr: ValueIndexExpr,
        base_ty: TyId,
        fname: Symbol,
        fspan: Span,
    ) -> Option<(ValueIndexExpr, TyId)> {
        let base_ty = self.resolve_ty(base_ty);
        if base_ty == TyId::ERROR {
            return Some((ValueIndexExpr::Error, TyId::ERROR));
        }
        let mut cur = base_ty;
        let mut hderefs = 0u8;
        loop {
            cur = self.peel_ty(cur);
            if let Some(inner) = self.pkg.types.pointee(cur) {
                hderefs = hderefs.saturating_add(1);
                cur = self.resolve_ty(inner);
            } else {
                break;
            }
        }
        let TyKind::Struct(hsid, hsargs) = self.pkg.types.kind(cur).clone() else {
            let fs = self.pkg.interner.resolve(fname);
            let ts = self.pkg.ty_name(base_ty);
            self.pkg.diagnostics.push(
                Diagnostic::error(format!("cannot access field `{fs}` on type `{ts}`"))
                    .with_code("E0230")
                    .with_label(fspan, "not a struct"),
            );
            return Some((ValueIndexExpr::Error, TyId::ERROR));
        };
        let hdef = self.pkg.structs[hsid.index()].clone();
        let Some((hfidx, hfdef)) = hdef
            .fields
            .iter()
            .enumerate()
            .find(|(_, f)| f.name == fname)
        else {
            let fs = self.pkg.interner.resolve(fname);
            let ss = self.pkg.interner.resolve(hdef.name);
            self.pkg.diagnostics.push(
                Diagnostic::error(format!("no field `{fs}` on struct `{ss}`"))
                    .with_code("E0228")
                    .with_label(fspan, "unknown field"),
            );
            return Some((ValueIndexExpr::Error, TyId::ERROR));
        };
        self.pkg.demand_item(MacroItemKey::Struct(hsid));
        self.pkg
            .check_exported(self.cur_pkg(), hdef.pkg, fname, fspan, "field");
        let field_ty = if hsargs.is_empty() {
            hfdef.ty
        } else {
            self.sub_ty_checked(hfdef.ty, &hsargs, fspan)
        };
        let field_ty = self.resolve_ty(field_ty);
        Some((
            ValueIndexExpr::Field {
                base: Box::new(base_expr),
                base_ty,
                field: FieldAccessInfo {
                    struct_id: hsid,
                    field_idx: hfidx as u32,
                    auto_deref_count: hderefs,
                },
                field_ty,
            },
            field_ty,
        ))
    }

    fn resolve_value_index_op(
        &mut self,
        base_expr: ValueIndexExpr,
        base_ty: TyId,
        idx_tid: TypeId,
        outer_span: Span,
    ) -> Option<(ValueIndexExpr, TyId)> {
        let (idx_expr, idx_ty) = self.resolve_type_arg_as_value_index(idx_tid)?;
        let base_ty = self.resolve_ty(base_ty);
        if base_ty == TyId::ERROR {
            return Some((ValueIndexExpr::Error, TyId::ERROR));
        }
        let base_p = self.peel_ty(base_ty);
        let (expected_idx_ty, result_ty, kind, err_prefix) =
            match self.pkg.types.kind(base_p).clone() {
                TyKind::Slice(elem_ty) => (
                    TyId::INT,
                    elem_ty,
                    ValueIndexOpKind::SliceOrArray { elem_ty },
                    "slice index must be `int`",
                ),
                TyKind::Array(elem_ty, _) => (
                    TyId::INT,
                    elem_ty,
                    ValueIndexOpKind::SliceOrArray { elem_ty },
                    "array index must be `int`",
                ),
                TyKind::String => (
                    TyId::INT,
                    TyId::U8,
                    ValueIndexOpKind::String,
                    "string index must be `int`",
                ),
                TyKind::Map(k_ty, v_ty) => (
                    k_ty,
                    self.pkg.types.option_ty(v_ty),
                    ValueIndexOpKind::Map {
                        key_ty: k_ty,
                        val_ty: v_ty,
                    },
                    "mismatched map key type",
                ),
                _ => {
                    let ts = self.pkg.ty_name(base_ty);
                    self.pkg.diagnostics.push(
                        Diagnostic::error(format!("cannot index into type `{ts}`"))
                            .with_code("E0264")
                            .with_label(
                                outer_span,
                                "expected a slice `[]T`, array `[N]T`, `string`, or `map[K]V`",
                            ),
                    );
                    return Some((ValueIndexExpr::Error, TyId::ERROR));
                }
            };
        let idx_ty = self.resolve_ty(idx_ty);
        let idx_span = self.pkg.ast.type_span(idx_tid);
        if let Err((exp, got)) = self.unify(expected_idx_ty, idx_ty) {
            let exp_s = self.pkg.ty_name(exp);
            let got_s = self.pkg.ty_name(got);
            let msg = if expected_idx_ty == TyId::INT {
                format!("{err_prefix}, found `{got_s}`")
            } else {
                format!("{err_prefix}: expected `{exp_s}`, found `{got_s}`")
            };
            self.pkg.diagnostics.push(
                Diagnostic::error(msg)
                    .with_code("E0206")
                    .with_label(idx_span, format!("expected `{exp_s}`, found `{got_s}`")),
            );
        }
        let resolved_idx_ty = self.resolve_ty(idx_ty);
        Some((
            ValueIndexExpr::Index {
                base: Box::new(base_expr),
                base_ty,
                index: Box::new(idx_expr),
                index_ty: resolved_idx_ty,
                kind,
            },
            result_ty,
        ))
    }

    fn resolve_type_arg_as_value_index(
        &mut self,
        idx_type_id: TypeId,
    ) -> Option<(ValueIndexExpr, TyId)> {
        let span = self.pkg.ast.type_span(idx_type_id);
        let ctx = self.pkg.ast.type_context(idx_type_id);
        match self.pkg.ast.type_kind(idx_type_id) {
            TypeKind::Named(sym) => self.resolve_named_value_index(sym, span, ctx),
            TypeKind::Ptr(inner) => {
                let (inner_expr, raw_inner_ty) = self.resolve_type_arg_as_value_index(inner)?;
                let inner_ty = self.resolve_ty(raw_inner_ty);
                if inner_ty == TyId::ERROR {
                    return Some((ValueIndexExpr::Error, TyId::ERROR));
                }
                let peeled = self.peel_ty(inner_ty);
                if let Some(pointee) = self.pkg.types.pointee(peeled) {
                    Some((
                        ValueIndexExpr::Deref {
                            operand: Box::new(inner_expr),
                            operand_ty: inner_ty,
                            pointee_ty: pointee,
                        },
                        pointee,
                    ))
                } else {
                    let s = self.pkg.ty_name(inner_ty);
                    let op_span = self.pkg.ast.type_span(inner);
                    self.pkg.diagnostics.push(
                        Diagnostic::error(format!("cannot dereference non-pointer type `{s}`"))
                            .with_code("E0237")
                            .with_label(op_span, "expected a pointer `*T`"),
                    );
                    Some((ValueIndexExpr::Error, TyId::ERROR))
                }
            }
            TypeKind::Assoc {
                base,
                name,
                name_span,
            } => {
                if let TypeKind::Named(pkg_sym) = self.pkg.ast.type_kind(base)
                    && !self.has_value_binding(pkg_sym, self.pkg.ast.type_context(base))
                    && !self.has_type_param(pkg_sym)
                    && let Some(target_pkg) = self
                        .pkg
                        .lookup_import(self.pkg.ast.type_span(base).file, pkg_sym)
                {
                    return self.resolve_pkg_value_index(target_pkg, name, name_span);
                }
                let (base_expr, base_ty) = self.resolve_type_arg_as_value_index(base)?;
                self.resolve_value_index_field(base_expr, base_ty, name, name_span)
            }
            TypeKind::Generic { name, args } => {
                let tids = self.pkg.ast.type_slice(args);
                if tids.len() != 1 {
                    return None;
                }
                let idx_tid = tids[0];
                let (base_expr, base_ty) = self.resolve_named_value_index(name, span, ctx)?;
                self.resolve_value_index_op(base_expr, base_ty, idx_tid, span)
            }
            TypeKind::Qualified {
                pkg,
                pkg_span,
                name,
                name_span,
                args,
            } => {
                let tids = self.pkg.ast.type_slice(args);
                if tids.len() != 1 {
                    return None;
                }
                let idx_tid = tids[0];
                // Case A: cross-package global/const container (`dep.IdxSlice[int]`).
                let (qual_expr, qual_ty) = if !self.has_value_binding(pkg, ctx)
                    && !self.has_type_param(pkg)
                    && let Some(target_pkg) = self.pkg.lookup_import(pkg_span.file, pkg)
                {
                    self.resolve_pkg_value_index(target_pkg, name, name_span)?
                } else {
                    // Case B: local/capture/global struct field container (`s.A[int]`).
                    let (root_expr, root_ty) =
                        self.resolve_named_value_index(pkg, pkg_span, ctx)?;
                    self.resolve_value_index_field(root_expr, root_ty, name, name_span)?
                };
                self.resolve_value_index_op(qual_expr, qual_ty, idx_tid, span)
            }
            TypeKind::Error => Some((ValueIndexExpr::Error, TyId::ERROR)),
            _ => None,
        }
    }

    fn try_check_generic_inst_as_index(
        &mut self,
        expr_id: ExprId,
        base_ty: TyId,
        args: IdxRange<TypeId>,
    ) -> Option<TyId> {
        let tids = self.pkg.ast.type_slice(args);
        if tids.len() != 1 {
            return None;
        }
        let idx_type_id = tids[0];
        let base_ty = self.resolve_ty(base_ty);
        if base_ty == TyId::ERROR {
            return None;
        }
        let base_p = self.peel_ty(base_ty);
        let (expected_idx_ty, ret_ty, err_prefix) = match self.pkg.types.kind(base_p).clone() {
            TyKind::Slice(elem_ty) => (TyId::INT, elem_ty, "slice index must be `int`"),
            TyKind::Array(elem_ty, _) => (TyId::INT, elem_ty, "array index must be `int`"),
            TyKind::String => (TyId::INT, TyId::U8, "string index must be `int`"),
            TyKind::Map(k_ty, v_ty) => (
                k_ty,
                self.pkg.types.option_ty(v_ty),
                "mismatched map key type",
            ),
            _ => return None,
        };
        let (index_expr, index_ty) = self.resolve_type_arg_as_value_index(idx_type_id)?;
        let index_ty = self.resolve_ty(index_ty);
        let idx_span = self.pkg.ast.type_span(idx_type_id);
        if let Err((exp, got)) = self.unify(expected_idx_ty, index_ty) {
            let exp_s = self.pkg.ty_name(exp);
            let got_s = self.pkg.ty_name(got);
            let msg = if expected_idx_ty == TyId::INT {
                format!("{err_prefix}, found `{got_s}`")
            } else {
                format!("{err_prefix}: expected `{exp_s}`, found `{got_s}`")
            };
            self.pkg.diagnostics.push(
                Diagnostic::error(msg)
                    .with_code("E0206")
                    .with_label(idx_span, format!("expected `{exp_s}`, found `{got_s}`")),
            );
        }
        let resolved_idx_ty = self.resolve_ty(index_ty);
        self.pkg.expr_index_insts[expr_id.index()] = Some(IndexInstInfo {
            index_expr,
            index_ty: resolved_idx_ty,
        });
        Some(ret_ty)
    }

    fn recover_error_generic_inst_as_index(&mut self, expr_id: ExprId, args: IdxRange<TypeId>) {
        let tids = self.pkg.ast.type_slice(args);
        if tids.len() == 1
            && let Some((index_expr, index_ty)) = self.resolve_type_arg_as_value_index(tids[0])
        {
            let resolved_idx_ty = self.resolve_ty(index_ty);
            self.pkg.expr_index_insts[expr_id.index()] = Some(IndexInstInfo {
                index_expr,
                index_ty: resolved_idx_ty,
            });
            self.touched_exprs.push(expr_id);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn try_check_builtin_enum_variant_call(
        &mut self,
        call_id: ExprId,
        expanded: TyId,
        method: Symbol,
        explicit_method_targs: Option<IdxRange<TypeId>>,
        arg_ids: &[ExprId],
        call_span: Span,
    ) -> Option<TyId> {
        let mstr = self.pkg.interner.resolve(method);
        match self.pkg.types.kind(expanded).clone() {
            TyKind::Option(inner) if mstr == "Some" => {
                if let Some(targs) = explicit_method_targs {
                    self.pkg.diagnostics.push(
                        Diagnostic::error("enum variant `Some` does not take type arguments")
                            .with_code("E0242")
                            .with_label(
                                call_span,
                                format!("expected 0 type arguments, found {}", targs.len()),
                            ),
                    );
                }
                if arg_ids.len() != 1 {
                    self.pkg.diagnostics.push(
                        Diagnostic::error(format!(
                            "`Some` expects 1 argument, found {}",
                            arg_ids.len()
                        ))
                        .with_code("E0243")
                        .with_label(call_span, "expected 1 argument"),
                    );
                    for &a in arg_ids {
                        self.check_expr(a, None);
                    }
                    return Some(TyId::ERROR);
                }
                let actual = self.check_expr(arg_ids[0], Some(inner));
                if let Err((exp, got)) = self.check_assignable(arg_ids[0], inner, actual) {
                    let aspan = self.pkg.ast.expr_span(arg_ids[0]);
                    let exp_s = self.pkg.ty_name(exp);
                    let got_s = self.pkg.ty_name(got);
                    self.pkg.diagnostics.push(
                        Diagnostic::error(format!(
                            "mismatched variant argument type: expected `{exp_s}`, found `{got_s}`"
                        ))
                        .with_code("E0206")
                        .with_label(aspan, format!("expected `{exp_s}`, found `{got_s}`")),
                    );
                }
                self.pkg.expr_enum_inits[call_id.index()] = Some(EnumInitInfo { variant_idx: 1 });
                Some(self.resolve_ty(expanded))
            }
            TyKind::Result(ok_ty, err_ty) if matches!(mstr, "Ok" | "Err") => {
                let is_ok = mstr == "Ok";
                let mname = if is_ok { "Ok" } else { "Err" };
                if let Some(targs) = explicit_method_targs {
                    self.pkg.diagnostics.push(
                        Diagnostic::error(format!(
                            "enum variant `{mname}` does not take type arguments"
                        ))
                        .with_code("E0242")
                        .with_label(
                            call_span,
                            format!("expected 0 type arguments, found {}", targs.len()),
                        ),
                    );
                }
                if arg_ids.len() != 1 {
                    self.pkg.diagnostics.push(
                        Diagnostic::error(format!(
                            "`{mname}` expects 1 argument, found {}",
                            arg_ids.len()
                        ))
                        .with_code("E0243")
                        .with_label(call_span, "expected 1 argument"),
                    );
                    for &a in arg_ids {
                        self.check_expr(a, None);
                    }
                    return Some(TyId::ERROR);
                }
                let target_field = if is_ok { ok_ty } else { err_ty };
                let actual = self.check_expr(arg_ids[0], Some(target_field));
                if let Err((exp, got)) = self.check_assignable(arg_ids[0], target_field, actual) {
                    let aspan = self.pkg.ast.expr_span(arg_ids[0]);
                    let exp_s = self.pkg.ty_name(exp);
                    let got_s = self.pkg.ty_name(got);
                    self.pkg.diagnostics.push(
                        Diagnostic::error(format!(
                            "mismatched variant argument type: expected `{exp_s}`, found `{got_s}`"
                        ))
                        .with_code("E0206")
                        .with_label(aspan, format!("expected `{exp_s}`, found `{got_s}`")),
                    );
                }
                self.pkg.expr_enum_inits[call_id.index()] = Some(EnumInitInfo {
                    variant_idx: if is_ok { 0 } else { 1 },
                });
                Some(self.resolve_ty(expanded))
            }
            _ => None,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn check_method_call(
        &mut self,
        call_id: ExprId,
        receiver: ExprId,
        method: Symbol,
        method_span: Span,
        type_args: IdxRange<TypeId>,
        args: IdxRange<ExprId>,
        expected: Option<TyId>,
    ) -> TyId {
        let arg_ids: Vec<ExprId> = self.pkg.ast.expr_slice(args).to_vec();
        let call_span = self.pkg.ast.expr_span(call_id);
        let explicit_method_targs = (!type_args.is_empty()).then_some(type_args);

        // 0. Package-qualified function call or type conversion: `math.Add(1, 2)`, `math.Id[int](100)`.
        if let ExprKind::Ident(pkg_alias) = self.pkg.ast.expr_kind(receiver)
            && !self.has_value_binding(pkg_alias, self.pkg.ast.expr_context(receiver))
            && !self.has_type_param(pkg_alias)
            && let Some(target_pkg) = self
                .pkg
                .lookup_import(self.pkg.ast.expr_span(receiver).file, pkg_alias)
        {
            self.pkg.expr_resolutions[receiver.index()] = Some(Resolution::Package(target_pkg));
            if explicit_method_targs.is_none()
                && self.pkg.ast.packages[target_pkg.index()].import_path == "std/fmt"
            {
                let mname = self.pkg.interner.resolve(method);
                let fmt_kind = match mname {
                    "Print" => Some(FmtCallKind::Print),
                    "Println" => Some(FmtCallKind::Println),
                    "Sprintf" => Some(FmtCallKind::Sprintf),
                    _ => None,
                };
                if let Some(kind) = fmt_kind
                    && let Some(ret_ty) =
                        self.try_check_std_fmt_call(call_id, target_pkg, kind, &arg_ids, call_span)
                {
                    return ret_ty;
                }
            }
            let Some(&fid) = self.pkg.func_by_name.get(&(target_pkg, method)) else {
                // Cross-package indirect call to a global function value (`pkg.Callback(args)`)
                // or indexed global callable slice/array (`pkg.Handlers[GlobalIdx](args)`).
                if let Some(&gid) = self.pkg.global_by_name.get(&(target_pkg, method)) {
                    if self.reject_macro_global_access(gid, method_span) {
                        for a in arg_ids {
                            self.check_expr(a, None);
                        }
                        return TyId::ERROR;
                    }
                    self.pkg.demand_item(MacroItemKey::Global(gid));
                    self.pkg.check_exported(
                        self.cur_pkg(),
                        target_pkg,
                        method,
                        method_span,
                        "global variable",
                    );
                    self.pkg.expr_resolutions[call_id.index()] = Some(Resolution::Global(gid));
                    let gty = self.pkg.resolve_global_ty(gid);
                    if let Some(targs) = explicit_method_targs {
                        if let Some(elem_ty) =
                            self.try_check_generic_inst_as_index(call_id, gty, targs)
                        {
                            self.touched_exprs.push(call_id);
                            return self.check_indirect_call_with_ty(
                                call_id,
                                elem_ty,
                                method_span,
                                arg_ids,
                            );
                        }
                        if self.resolve_ty(gty) == TyId::ERROR && targs.len() == 1 {
                            self.recover_error_generic_inst_as_index(call_id, targs);
                            for a in arg_ids {
                                self.check_expr(a, None);
                            }
                            return TyId::ERROR;
                        }
                        let ms = self.pkg.interner.resolve(method);
                        self.pkg.diagnostics.push(
                            Diagnostic::error(format!(
                                "cannot pass type arguments to global variable `{ms}`"
                            ))
                            .with_code("E0242")
                            .with_label(method_span, "not a generic function"),
                        );
                        for a in arg_ids {
                            self.check_expr(a, None);
                        }
                        return TyId::ERROR;
                    }
                    return self.check_indirect_call_with_ty(call_id, gty, method_span, arg_ids);
                }
                // Cross-package explicit type conversion: `pkg.UserId(x)`, `pkg.Box[int](x)`, `pkg.Reader(rw)`.
                if let Some(dst_ty) = self.resolve_call_conv_target(
                    target_pkg,
                    method,
                    method_span,
                    explicit_method_targs,
                ) {
                    return self.check_conversion_to_ty(call_id, dst_ty, None, call_span, &arg_ids);
                }
                let ps = self.pkg.pkg_name_str(target_pkg).to_owned();
                let ms = self.pkg.interner.resolve(method);
                self.pkg.diagnostics.push(
                    Diagnostic::error(format!("function `{ms}` not found in package `{ps}`"))
                        .with_code("E0205")
                        .with_label(method_span, format!("not found in package `{ps}`")),
                );
                for a in arg_ids {
                    self.check_expr(a, None);
                }
                return TyId::ERROR;
            };
            if self.reject_macro_extern_access(fid, method_span) {
                for a in arg_ids {
                    self.check_expr(a, None);
                }
                return TyId::ERROR;
            }
            self.pkg.demand_item(MacroItemKey::Func(fid));
            self.pkg
                .check_exported(self.cur_pkg(), target_pkg, method, method_span, "function");
            let target = self.pkg.functions[fid.index()].clone();
            let fn_name = self.pkg.interner.resolve(target.name).to_owned();
            let call_type_args = self.resolve_explicit_or_inferred_type_args(
                &target.type_params,
                explicit_method_targs,
                call_span,
                &format!("function `{fn_name}`"),
            );
            self.pkg.expr_method_calls[call_id.index()] = Some(MethodCallInfo {
                dispatch: MethodDispatch::Direct(fid),
                receiver_mode: ReceiverMode::Static,
            });
            self.pkg.expr_call_type_args[call_id.index()] = call_type_args.clone();
            return self.check_call_args_instantiated(
                call_id,
                &target,
                &call_type_args,
                arg_ids,
                expected,
            );
        }

        // 1. Static associated call or enum payload constructor (`TypeName.Method(...)`,
        //    `T.FromJson(s)`, `int.Default()`, `Self.Default()`, `pkg.Type.Method(...)`, `Alias.Method(...)`).
        let mut prechecked_instance_recv_ty: Option<TyId> = None;
        'static_dispatch: {
            if !self.is_pkg_const_ident(receiver)
                && let Some(tr) = self.extract_type_receiver(receiver)
            {
                let is_self_base = matches!(self.pkg.ast.expr_kind(receiver), ExprKind::SelfType);
                let (owner, pre_resolved_args, explicit_args, explicit_index_arg) = match tr {
                    TypeReceiver::TypeParam { index, name, .. } => {
                        let param_ty = self.pkg.types.param(index, name);
                        return self.check_type_param_static_call(
                            call_id,
                            param_ty,
                            index,
                            is_self_base,
                            method,
                            method_span,
                            explicit_method_targs,
                            arg_ids,
                            expected,
                        );
                    }
                    TypeReceiver::Primitive { ty, .. } => {
                        return self.check_static_interface_method_call(
                            call_id,
                            ty,
                            false,
                            method,
                            method_span,
                            explicit_method_targs,
                            arg_ids,
                            expected,
                        );
                    }
                    TypeReceiver::SelfType { ty, .. } => match self.pkg.types.kind(ty).clone() {
                        TyKind::Struct(sid, sargs) => {
                            (OwnerType::Struct(sid), Some(sargs), None, None)
                        }
                        TyKind::Enum(eid, eargs) => (OwnerType::Enum(eid), Some(eargs), None, None),
                        TyKind::Newtype(nid, nargs) => {
                            (OwnerType::Newtype(nid), Some(nargs), None, None)
                        }
                        _ => {
                            if let Some(ret) = self.try_check_builtin_enum_variant_call(
                                call_id,
                                ty,
                                method,
                                explicit_method_targs,
                                &arg_ids,
                                call_span,
                            ) {
                                return ret;
                            }
                            return self.check_static_interface_method_call(
                                call_id,
                                ty,
                                true,
                                method,
                                method_span,
                                explicit_method_targs,
                                arg_ids,
                                expected,
                            );
                        }
                    },
                    TypeReceiver::BuiltinGeneric {
                        kind,
                        explicit_args,
                        explicit_index_arg,
                        span: type_span,
                    } => {
                        let expanded = self.resolve_builtin_generic_receiver(
                            kind,
                            explicit_args,
                            explicit_index_arg,
                            type_span,
                            expected,
                        );
                        if let Some(ret) = self.try_check_builtin_enum_variant_call(
                            call_id,
                            expanded,
                            method,
                            explicit_method_targs,
                            &arg_ids,
                            call_span,
                        ) {
                            return ret;
                        }
                        return self.check_static_interface_method_call(
                            call_id,
                            expanded,
                            false,
                            method,
                            method_span,
                            explicit_method_targs,
                            arg_ids,
                            expected,
                        );
                    }
                    TypeReceiver::Nominal {
                        owner,
                        explicit_args,
                        explicit_index_arg,
                        span: type_span,
                    } => {
                        let owner_pkg = self.pkg.owner_pkg(owner);
                        let owner_name = self.pkg.owner_name(owner);
                        self.pkg.check_exported(
                            self.cur_pkg(),
                            owner_pkg,
                            owner_name,
                            type_span,
                            "type",
                        );
                        self.pkg.expr_resolutions[receiver.index()] = Some(match owner {
                            OwnerType::Struct(sid) => Resolution::Struct(sid),
                            OwnerType::Enum(eid) => Resolution::Enum(eid),
                            OwnerType::Newtype(nid) => Resolution::Newtype(nid),
                        });
                        (owner, None, explicit_args, explicit_index_arg)
                    }
                    TypeReceiver::Alias {
                        alias_id,
                        explicit_args,
                        explicit_index_arg,
                        span: type_span,
                    } => {
                        let expanded = self.resolve_alias_receiver(
                            receiver,
                            alias_id,
                            explicit_args,
                            explicit_index_arg,
                            type_span,
                        );
                        if let Some(exp) = expected {
                            let exp_r = self.resolve_ty(exp);
                            let _ = self.unify(exp_r, expanded);
                        }
                        let expanded = self.resolve_ty(expanded);
                        match self.pkg.types.kind(expanded).clone() {
                            TyKind::Struct(sid, sargs) => {
                                (OwnerType::Struct(sid), Some(sargs), None, None)
                            }
                            TyKind::Enum(eid, eargs) => {
                                (OwnerType::Enum(eid), Some(eargs), None, None)
                            }
                            TyKind::Newtype(nid, nargs) => {
                                (OwnerType::Newtype(nid), Some(nargs), None, None)
                            }
                            _ => {
                                if let Some(ret) = self.try_check_builtin_enum_variant_call(
                                    call_id,
                                    expanded,
                                    method,
                                    explicit_method_targs,
                                    &arg_ids,
                                    call_span,
                                ) {
                                    return ret;
                                }
                                return self.check_static_interface_method_call(
                                    call_id,
                                    expanded,
                                    false,
                                    method,
                                    method_span,
                                    explicit_method_targs,
                                    arg_ids,
                                    expected,
                                );
                            }
                        }
                    }
                    TypeReceiver::AssocExpr { expr: assoc_expr } => {
                        let assoc_span = self.pkg.ast.expr_span(assoc_expr);
                        let raw_ty = if let ExprKind::Field {
                            base,
                            field,
                            field_span,
                        } = self.pkg.ast.expr_kind(assoc_expr)
                        {
                            let base_ty = self.resolve_expr_as_type_arg(base);
                            let base_ty = self.resolve_ty(base_ty);
                            if base_ty == TyId::ERROR {
                                TyId::ERROR
                            } else {
                                match *self.pkg.types.kind(base_ty) {
                                    TyKind::Enum(eid, _)
                                        if self.pkg.enums[eid.index()]
                                            .variants
                                            .iter()
                                            .any(|v| v.name == field) =>
                                    {
                                        let vty = self.check_enum_unit_variant_field(
                                            assoc_expr, base_ty, eid, field, field_span,
                                        );
                                        self.pkg.expr_types[assoc_expr.index()] = vty;
                                        self.touched_exprs.push(assoc_expr);
                                        prechecked_instance_recv_ty = Some(vty);
                                        break 'static_dispatch;
                                    }
                                    TyKind::Option(_)
                                        if self.pkg.interner.resolve(field) == "None" =>
                                    {
                                        self.pkg.expr_enum_inits[assoc_expr.index()] =
                                            Some(EnumInitInfo { variant_idx: 0 });
                                        self.pkg.expr_types[assoc_expr.index()] = base_ty;
                                        self.touched_exprs.push(assoc_expr);
                                        prechecked_instance_recv_ty = Some(base_ty);
                                        break 'static_dispatch;
                                    }
                                    _ => {
                                        let is_self_inner = matches!(
                                            self.pkg.ast.expr_kind(base),
                                            ExprKind::SelfType
                                        );
                                        let scope = self.fn_type_scope();
                                        self.pkg.resolve_assoc_projection(
                                            None,
                                            base_ty,
                                            is_self_inner,
                                            field,
                                            field_span,
                                            &scope,
                                        )
                                    }
                                }
                            }
                        } else {
                            self.resolve_expr_as_type_arg(assoc_expr)
                        };
                        let resolved = self.finalize_expr_conv_ty(raw_ty, assoc_span);
                        let resolved = self.resolve_ty(resolved);
                        match self.pkg.types.kind(resolved).clone() {
                            TyKind::Struct(sid, sargs) => {
                                (OwnerType::Struct(sid), Some(sargs), None, None)
                            }
                            TyKind::Enum(eid, eargs) => {
                                (OwnerType::Enum(eid), Some(eargs), None, None)
                            }
                            TyKind::Newtype(nid, nargs) => {
                                (OwnerType::Newtype(nid), Some(nargs), None, None)
                            }
                            _ => {
                                if let Some(ret) = self.try_check_builtin_enum_variant_call(
                                    call_id,
                                    resolved,
                                    method,
                                    explicit_method_targs,
                                    &arg_ids,
                                    call_span,
                                ) {
                                    return ret;
                                }
                                return self.check_static_interface_method_call(
                                    call_id,
                                    resolved,
                                    false,
                                    method,
                                    method_span,
                                    explicit_method_targs,
                                    arg_ids,
                                    expected,
                                );
                            }
                        }
                    }
                };
                let owner_pkg = self.pkg.owner_pkg(owner);

                // Priority 1: Enum variant constructor.
                if let OwnerType::Enum(eid) = owner {
                    self.pkg.demand_item(MacroItemKey::Enum(eid));
                    let def = self.pkg.enums[eid.index()].clone();
                    if let Some((vidx, vdef)) = def
                        .variants
                        .iter()
                        .enumerate()
                        .find(|(_, v)| v.name == method)
                    {
                        if let Some(targs) = explicit_method_targs {
                            let vn = self.pkg.interner.resolve(method);
                            self.pkg.diagnostics.push(
                                Diagnostic::error(format!(
                                    "enum variant `{vn}` does not take type arguments"
                                ))
                                .with_code("E0242")
                                .with_label(
                                    call_span,
                                    format!("expected 0 type arguments, found {}", targs.len()),
                                ),
                            );
                        }
                        self.pkg.check_exported(
                            self.cur_pkg(),
                            def.pkg,
                            method,
                            method_span,
                            "enum variant",
                        );
                        let ename = self.pkg.interner.resolve(def.name).to_owned();
                        let recv_span = self.pkg.ast.expr_span(receiver);
                        let resolved_args = match pre_resolved_args {
                            Some(args) => args,
                            None => self.resolve_receiver_type_args(
                                &def.type_params,
                                explicit_args,
                                explicit_index_arg,
                                recv_span,
                                &format!("enum `{ename}`"),
                            ),
                        };
                        if resolved_args.contains(&TyId::ERROR) {
                            for a in arg_ids {
                                self.check_expr(a, None);
                            }
                            return TyId::ERROR;
                        }
                        let enum_ty = self.pkg.types.enum_ty(eid, resolved_args.clone());
                        if let Some(exp) = expected {
                            let exp_r = self.resolve_ty(exp);
                            if matches!(self.pkg.types.kind(exp_r), TyKind::Enum(eeid, _) if *eeid == eid)
                            {
                                let _ = self.unify(exp_r, enum_ty);
                            }
                        }

                        if arg_ids.len() != vdef.fields.len() {
                            let vn = self.pkg.interner.resolve(method);
                            self.pkg.diagnostics.push(
                                Diagnostic::error(format!(
                                    "variant `{vn}` expects {} argument(s), found {}",
                                    vdef.fields.len(),
                                    arg_ids.len()
                                ))
                                .with_code("E0243")
                                .with_label(
                                    call_span,
                                    format!("expected {} argument(s)", vdef.fields.len()),
                                )
                                .with_secondary_label(vdef.name_span, "variant defined here"),
                            );
                        }
                        for (i, arg_id) in arg_ids.into_iter().enumerate() {
                            let expected_arg = vdef.fields.get(i).map(|&f| {
                                let sub = if resolved_args.is_empty() {
                                    f
                                } else {
                                    let arg_span = self.pkg.ast.expr_span(arg_id);
                                    self.sub_ty_checked(f, &resolved_args, arg_span)
                                };
                                self.resolve_ty(sub)
                            });
                            let actual = self.check_expr(arg_id, expected_arg);
                            if let Some(exp) = expected_arg
                                && let Err((exp, got)) = self.check_assignable(arg_id, exp, actual)
                            {
                                let arg_span = self.pkg.ast.expr_span(arg_id);
                                let exp_s = self.pkg.ty_name(exp);
                                let got_s = self.pkg.ty_name(got);
                                self.pkg.diagnostics.push(
                                Diagnostic::error(format!(
                                    "mismatched variant argument type: expected `{exp_s}`, found `{got_s}`"
                                ))
                                .with_code("E0206")
                                .with_label(arg_span, format!("expected `{exp_s}`, found `{got_s}`")),
                            );
                            }
                        }
                        self.pkg.expr_enum_inits[call_id.index()] = Some(EnumInitInfo {
                            variant_idx: vidx as u32,
                        });
                        return self.resolve_ty(enum_ty);
                    }
                }

                // Resolve owner type parameters once so both specialized inherent impls
                // (`impl[T] Pair[T, T]`, `impl Box[int]`) and Priority 3 static interface calls
                // validate explicit receiver type arguments against the owner's own arity.
                let recv_span = self.pkg.ast.expr_span(receiver);
                let ts = self
                    .pkg
                    .interner
                    .resolve(self.pkg.owner_name(owner))
                    .to_owned();
                let owner_tparams = match owner {
                    OwnerType::Struct(sid) => {
                        self.pkg.demand_item(MacroItemKey::Struct(sid));
                        self.pkg.structs[sid.index()].type_params.clone()
                    }
                    OwnerType::Enum(eid) => {
                        self.pkg.demand_item(MacroItemKey::Enum(eid));
                        self.pkg.enums[eid.index()].type_params.clone()
                    }
                    OwnerType::Newtype(nid) => {
                        self.pkg.demand_item(MacroItemKey::Newtype(nid));
                        self.pkg.newtypes[nid.index()].type_params.clone()
                    }
                };
                let mut pushed_owner_bounds: Vec<(TyId, InterfaceId)> = Vec::new();
                let has_known_owner_args = pre_resolved_args.is_some()
                    || explicit_args.is_some()
                    || explicit_index_arg.is_some()
                    || owner_tparams.is_empty();
                let resolved_target_ty: Option<TyId> = if has_known_owner_args {
                    let owner_args = match pre_resolved_args {
                        Some(pre) => {
                            for (tp, &arg_ty) in owner_tparams.iter().zip(&pre) {
                                for &b in &tp.bounds {
                                    pushed_owner_bounds.push((arg_ty, b));
                                }
                            }
                            pre
                        }
                        None => {
                            let args = self.resolve_receiver_type_args(
                                &owner_tparams,
                                explicit_args,
                                explicit_index_arg,
                                recv_span,
                                &format!("type `{ts}`"),
                            );
                            for (tp, &arg_ty) in owner_tparams.iter().zip(&args) {
                                for &b in &tp.bounds {
                                    pushed_owner_bounds.push((arg_ty, b));
                                }
                            }
                            args
                        }
                    };
                    if owner_args.contains(&TyId::ERROR) {
                        for a in arg_ids {
                            self.check_expr(a, None);
                        }
                        return TyId::ERROR;
                    }
                    Some(match owner {
                        OwnerType::Struct(sid) => self.pkg.types.struct_ty(sid, owner_args),
                        OwnerType::Enum(eid) => self.pkg.types.enum_ty(eid, owner_args),
                        OwnerType::Newtype(nid) => self.pkg.types.newtype_ty(nid, owner_args),
                    })
                } else {
                    None
                };

                // Priority 2: Inherent static method (supports concrete and partially-specialized impls).
                if let Some(fids) = self.pkg.inherent_methods.get(&(owner, method)).cloned() {
                    let matched_opt: Option<(FuncId, Vec<TyId>)> =
                        if let Some(concrete_owner_ty) = resolved_target_ty {
                            let mut matches: Vec<(FuncId, Vec<TyId>)> = Vec::new();
                            for fid in fids {
                                let target = &self.pkg.functions[fid.index()];
                                let matched_args = if let Some(owner_ty) = target.owner_ty {
                                    match_impl_target(
                                        &self.pkg.types,
                                        owner_ty,
                                        concrete_owner_ty,
                                        target.impl_type_param_count,
                                    )
                                } else {
                                    Some(Vec::new())
                                };
                                if let Some(args) = matched_args {
                                    matches.push((fid, args));
                                }
                            }
                            if matches.len() > 1 {
                                let static_only: Vec<_> = matches
                                    .iter()
                                    .filter(|&&(fid, _)| {
                                        matches!(
                                            self.pkg.functions[fid.index()].receiver,
                                            ReceiverKind::None
                                        )
                                    })
                                    .cloned()
                                    .collect();
                                if !static_only.is_empty() {
                                    matches = static_only;
                                }
                            }
                            if matches.len() > 1 {
                                let ms = self.pkg.interner.resolve(method);
                                let target_s = self.pkg.ty_name(concrete_owner_ty);
                                self.pkg.diagnostics.push(
                                    Diagnostic::error(format!(
                                        "ambiguous associated function `{ms}` on `{target_s}`"
                                    ))
                                    .with_code("E0258")
                                    .with_label(method_span, "matches multiple `impl` blocks"),
                                );
                                for a in arg_ids {
                                    self.check_expr(a, None);
                                }
                                return TyId::ERROR;
                            }
                            matches.pop()
                        } else {
                            // Omitted receiver type arguments on a generic owner (e.g. `Box.New(42)`).
                            let mut chosen_fids = fids;
                            if chosen_fids.len() > 1 {
                                let static_only: Vec<FuncId> = chosen_fids
                                    .iter()
                                    .copied()
                                    .filter(|&fid| {
                                        matches!(
                                            self.pkg.functions[fid.index()].receiver,
                                            ReceiverKind::None
                                        )
                                    })
                                    .collect();
                                if !static_only.is_empty() {
                                    chosen_fids = static_only;
                                }
                            }
                            if chosen_fids.len() > 1
                                && let Some(exp) = expected
                            {
                                let exp_r = self.resolve_ty(exp);
                                let by_exp: Vec<FuncId> = chosen_fids
                                    .iter()
                                    .copied()
                                    .filter(|&fid| {
                                        let t = &self.pkg.functions[fid.index()];
                                        t.owner_ty.is_some_and(|oty| {
                                            match_impl_target(
                                                &self.pkg.types,
                                                oty,
                                                exp_r,
                                                t.impl_type_param_count,
                                            )
                                            .is_some()
                                        })
                                    })
                                    .collect();
                                if !by_exp.is_empty() {
                                    chosen_fids = by_exp;
                                }
                            }
                            if chosen_fids.len() > 1 {
                                let ms = self.pkg.interner.resolve(method);
                                self.pkg.diagnostics.push(
                                    Diagnostic::error(format!(
                                        "ambiguous associated function `{ms}` on `{ts}`"
                                    ))
                                    .with_code("E0258")
                                    .with_label(
                                        method_span,
                                        "specify explicit type arguments to disambiguate",
                                    ),
                                );
                                for a in arg_ids {
                                    self.check_expr(a, None);
                                }
                                return TyId::ERROR;
                            }
                            let fid = chosen_fids[0];
                            let target = self.pkg.functions[fid.index()].clone();
                            let impl_tparams = &target.type_params[..target.impl_type_param_count];
                            let impl_args = self.resolve_explicit_or_inferred_type_args(
                                impl_tparams,
                                None,
                                call_span,
                                &format!("type `{ts}`"),
                            );
                            if let Some(oty) = target.owner_ty {
                                let inst_owner = if impl_args.is_empty() {
                                    oty
                                } else {
                                    self.sub_ty_checked(oty, &impl_args, call_span)
                                };
                                let inst_args = match self.pkg.types.kind(inst_owner).clone() {
                                    TyKind::Struct(_, a)
                                    | TyKind::Enum(_, a)
                                    | TyKind::Newtype(_, a) => a,
                                    _ => Vec::new(),
                                };
                                for (tp, &arg_ty) in owner_tparams.iter().zip(&inst_args) {
                                    for &b in &tp.bounds {
                                        if !pushed_owner_bounds.contains(&(arg_ty, b)) {
                                            pushed_owner_bounds.push((arg_ty, b));
                                            self.pending_bounds.push(PendingBoundCheck {
                                                ty: arg_ty,
                                                interface: b,
                                                span: call_span,
                                                defer_if_assoc: false,
                                            });
                                        }
                                    }
                                }
                            }
                            Some((fid, impl_args))
                        };

                    if let Some((fid, mut call_type_args)) = matched_opt {
                        self.pkg.demand_item(MacroItemKey::Func(fid));
                        self.pkg.check_exported(
                            self.cur_pkg(),
                            owner_pkg,
                            method,
                            method_span,
                            "method",
                        );
                        let target = self.pkg.functions[fid.index()].clone();
                        if !matches!(target.receiver, ReceiverKind::None) {
                            let ms = self.pkg.interner.resolve(method);
                            self.pkg.diagnostics.push(
                            Diagnostic::error(format!(
                                "method `{ms}` requires a receiver and cannot be called statically"
                            ))
                            .with_code("E0234")
                            .with_label(method_span, "requires a value or pointer receiver"),
                        );
                        }
                        if resolved_target_ty.is_some() {
                            for (tp, &arg_ty) in target
                                .type_params
                                .iter()
                                .take(target.impl_type_param_count)
                                .zip(&call_type_args)
                            {
                                for &b in &tp.bounds {
                                    if !pushed_owner_bounds.contains(&(arg_ty, b)) {
                                        self.pending_bounds.push(PendingBoundCheck {
                                            ty: arg_ty,
                                            interface: b,
                                            span: call_span,
                                            defer_if_assoc: false,
                                        });
                                    }
                                }
                            }
                        }
                        let ms = self.pkg.interner.resolve(method).to_owned();
                        let method_args = self.resolve_explicit_or_inferred_type_args(
                            &target.type_params[target.impl_type_param_count..],
                            explicit_method_targs,
                            call_span,
                            &format!("method `{ms}`"),
                        );
                        call_type_args.extend(method_args);
                        self.pkg.expr_method_calls[call_id.index()] = Some(MethodCallInfo {
                            dispatch: MethodDispatch::Direct(fid),
                            receiver_mode: ReceiverMode::Static,
                        });
                        self.pkg.expr_call_type_args[call_id.index()] = call_type_args.clone();
                        return self.check_call_args_instantiated(
                            call_id,
                            &target,
                            &call_type_args,
                            arg_ids,
                            expected,
                        );
                    }
                }

                // Priority 3: Static interface method on nominal type (`Point.Deserialize(s)`, `Box[int].From(x)`, `Box.From(42)`).
                let target_ty = resolved_target_ty.unwrap_or_else(|| {
                    let resolved_owner_args = self.resolve_receiver_type_args(
                        &owner_tparams,
                        None,
                        None,
                        recv_span,
                        &format!("type `{ts}`"),
                    );
                    match owner {
                        OwnerType::Struct(sid) => {
                            self.pkg.types.struct_ty(sid, resolved_owner_args)
                        }
                        OwnerType::Enum(eid) => self.pkg.types.enum_ty(eid, resolved_owner_args),
                        OwnerType::Newtype(nid) => {
                            self.pkg.types.newtype_ty(nid, resolved_owner_args)
                        }
                    }
                });
                if let Some(exp) = expected {
                    let exp_r = self.resolve_ty(exp);
                    let same_nominal = match (owner, self.pkg.types.kind(exp_r)) {
                        (OwnerType::Struct(sid), TyKind::Struct(esid, _)) => sid == *esid,
                        (OwnerType::Enum(eid), TyKind::Enum(eeid, _)) => eid == *eeid,
                        (OwnerType::Newtype(nid), TyKind::Newtype(enid, _)) => nid == *enid,
                        _ => false,
                    };
                    if same_nominal {
                        let _ = self.unify(exp_r, target_ty);
                    }
                }
                return self.check_static_interface_method_call(
                    call_id,
                    target_ty,
                    is_self_base,
                    method,
                    method_span,
                    explicit_method_targs,
                    arg_ids,
                    expected,
                );
            }
        }

        // 2. Instance method call.
        let recv_ty = match prechecked_instance_recv_ty {
            Some(ty) => ty,
            None => self.check_expr(receiver, None),
        };
        let recv_ty = self.resolve_ty(recv_ty);
        if recv_ty == TyId::ERROR {
            if let Some(targs) = explicit_method_targs {
                self.recover_error_generic_inst_as_index(call_id, targs);
            }
            for a in arg_ids {
                self.check_expr(a, None);
            }
            return TyId::ERROR;
        }

        let (base_ty, recv_is_ptr) = match *self.pkg.types.kind(recv_ty) {
            TyKind::Ptr(inner) => (self.resolve_ty(inner), true),
            _ => (recv_ty, false),
        };
        let base_ty = match *self.pkg.types.kind(base_ty) {
            TyKind::IntVar(v) => {
                let def = self.int_var_defaults[v as usize];
                let _ = self.unify(base_ty, def);
                def
            }
            TyKind::FloatVar(_) => {
                let _ = self.unify(base_ty, TyId::F64);
                TyId::F64
            }
            _ => base_ty,
        };

        // 2a. Dynamic dispatch on an interface value (`s Shape`, `rw ReadWriter`).
        if let TyKind::Interface(iid) = *self.pkg.types.kind(base_ty) {
            self.pkg.demand_item(MacroItemKey::Interface(iid));
            let iface = self.pkg.interfaces[iid.index()].clone();
            let direct_hit = iface
                .methods
                .iter()
                .enumerate()
                .find(|(_, m)| m.name == method)
                .map(|(m_idx, im)| (iid, iface.pkg, m_idx, im.clone(), None, None));
            let found = direct_hit.or_else(|| {
                for (slot, &sup_iid) in iface.all_super_interfaces.iter().enumerate() {
                    let sup = &self.pkg.interfaces[sup_iid.index()];
                    if let Some((m_idx, im)) = sup
                        .methods
                        .iter()
                        .enumerate()
                        .find(|(_, m)| m.name == method)
                    {
                        return Some((
                            sup_iid,
                            sup.pkg,
                            m_idx,
                            im.clone(),
                            Some(iid),
                            Some(slot as u32),
                        ));
                    }
                }
                None
            });
            let Some((def_iid, def_pkg, m_idx, im, upcast_from, super_slot)) = found else {
                let is_s = self.pkg.interner.resolve(iface.name);
                let ms = self.pkg.interner.resolve(method);
                self.pkg.diagnostics.push(
                    Diagnostic::error(format!("interface `{is_s}` has no method `{ms}`"))
                        .with_code("E0233")
                        .with_label(method_span, "method not found on interface"),
                );
                for a in arg_ids {
                    self.check_expr(a, None);
                }
                return TyId::ERROR;
            };
            if let Some(targs) = explicit_method_targs {
                let ms = self.pkg.interner.resolve(method);
                self.pkg.diagnostics.push(
                    Diagnostic::error(format!(
                        "method `{ms}` expects 0 type argument(s), found {}",
                        targs.len()
                    ))
                    .with_code("E0242")
                    .with_label(call_span, "expected 0 type arguments"),
                );
            }
            self.pkg.demand_item(MacroItemKey::Interface(def_iid));
            self.pkg
                .check_exported(self.cur_pkg(), def_pkg, method, method_span, "method");
            let receiver_mode = if recv_is_ptr {
                ReceiverMode::AutoDeref
            } else {
                ReceiverMode::PassDirect
            };
            self.pkg.expr_method_calls[call_id.index()] = Some(MethodCallInfo {
                dispatch: MethodDispatch::Dynamic {
                    interface: def_iid,
                    method_idx: m_idx as u32,
                    upcast_from,
                    super_slot,
                },
                receiver_mode,
            });
            return self.check_raw_call_args(
                call_id,
                Some(im.name),
                im.name_span,
                &im.params,
                im.variadic_elem,
                im.return_ty,
                arg_ids,
            );
        }

        // 2b. Static interface-bound dispatch on a generic type parameter (`[T Ord]`, `[T ReadWriter]`).
        if let TyKind::Param(pidx, _) = *self.pkg.types.kind(base_ty)
            && let Some(tp) = self.func.type_params.iter().find(|p| p.index == pidx)
        {
            let bounds = tp.bounds.clone();
            let mut found: Vec<(InterfaceId, usize, bool)> = Vec::new();
            for iid in self.pkg.expand_bounds_transitive(&bounds) {
                if let Some((m_idx, im)) = self.pkg.interfaces[iid.index()]
                    .methods
                    .iter()
                    .enumerate()
                    .find(|(_, m)| m.name == method)
                {
                    found.push((iid, m_idx, !matches!(im.receiver, ReceiverKind::None)));
                }
            }
            if found.len() > 1 {
                let inst_only: Vec<_> = found
                    .iter()
                    .copied()
                    .filter(|&(_, _, is_inst)| is_inst)
                    .collect();
                if !inst_only.is_empty() {
                    found = inst_only;
                }
            }
            if found.len() == 1 {
                let (iid, m_idx, _) = found[0];
                self.pkg.demand_item(MacroItemKey::Interface(iid));
                let iface_pkg = self.pkg.interfaces[iid.index()].pkg;
                self.pkg
                    .check_exported(self.cur_pkg(), iface_pkg, method, method_span, "method");
                let im = self.pkg.interfaces[iid.index()].methods[m_idx].clone();
                let receiver_mode = self.compute_receiver_mode(
                    receiver,
                    method,
                    method_span,
                    im.receiver,
                    recv_is_ptr,
                    base_ty,
                );
                let ms = self.pkg.interner.resolve(method).to_owned();
                let method_type_args = self.resolve_explicit_or_inferred_type_args(
                    &im.type_params,
                    explicit_method_targs,
                    call_span,
                    &format!("method `{ms}`"),
                );
                let empty_assoc = HashMap::new();
                let sub_params: Vec<(Symbol, TyId, Span)> = im
                    .params
                    .iter()
                    .map(|&(pn, pty, ps)| {
                        let sub = substitute_self_assoc_and_method_params(
                            &mut self.pkg.types,
                            pty,
                            base_ty,
                            iid,
                            &empty_assoc,
                            &method_type_args,
                        );
                        (pn, sub, ps)
                    })
                    .collect();
                let sub_variadic_elem = im.variadic_elem.map(|ve| {
                    substitute_self_assoc_and_method_params(
                        &mut self.pkg.types,
                        ve,
                        base_ty,
                        iid,
                        &empty_assoc,
                        &method_type_args,
                    )
                });
                let sub_ret = substitute_self_assoc_and_method_params(
                    &mut self.pkg.types,
                    im.return_ty,
                    base_ty,
                    iid,
                    &empty_assoc,
                    &method_type_args,
                );
                self.pkg.expr_method_calls[call_id.index()] = Some(MethodCallInfo {
                    dispatch: MethodDispatch::InterfaceBound {
                        param_ty: base_ty,
                        interface: iid,
                        method_idx: m_idx as u32,
                    },
                    receiver_mode,
                });
                self.pkg.expr_call_type_args[call_id.index()] = method_type_args;
                let ret = self.check_raw_call_args(
                    call_id,
                    Some(im.name),
                    im.name_span,
                    &sub_params,
                    sub_variadic_elem,
                    sub_ret,
                    arg_ids,
                );
                let ret = self.resolve_ty(ret);
                if let Some(exp) = expected {
                    let exp_r = self.resolve_ty(exp);
                    if !self.pkg.types.is_interface(exp_r) {
                        let _ = self.unify(exp_r, ret);
                    }
                }
                return self.resolve_ty(ret);
            }
            let ts = self.pkg.ty_name(base_ty);
            let ms = self.pkg.interner.resolve(method);
            if found.is_empty() {
                self.pkg.diagnostics.push(
                    Diagnostic::error(format!(
                        "no method named `{ms}` found for type parameter `{ts}`"
                    ))
                    .with_code("E0233")
                    .with_label(
                        method_span,
                        format!("add an interface bound to `{ts}` providing `{ms}`"),
                    ),
                );
            } else {
                self.pkg.diagnostics.push(
                    Diagnostic::error(format!("ambiguous method `{ms}` on type parameter `{ts}`"))
                        .with_code("E0258")
                        .with_label(method_span, "multiple interface bounds define this method"),
                );
            }
            for a in arg_ids {
                self.check_expr(a, None);
            }
            return TyId::ERROR;
        }

        // 2c. Inherent method on a struct, enum, or newtype (deliberately does NOT peel newtype).
        let mut base_ty = base_ty;
        let owner_opt = match *self.pkg.types.kind(base_ty) {
            TyKind::Struct(sid, _) => Some(OwnerType::Struct(sid)),
            TyKind::Enum(eid, _) => Some(OwnerType::Enum(eid)),
            TyKind::Newtype(nid, _) => Some(OwnerType::Newtype(nid)),
            _ => None,
        };
        if let Some(owner) = owner_opt
            && let Some(fids) = self.pkg.inherent_methods.get(&(owner, method)).cloned()
        {
            let match_inherent_for = |this: &FnChecker<'_, '_>, target_ty: TyId| {
                let mut matched: Vec<(FuncId, Vec<TyId>)> = Vec::new();
                for &fid in &fids {
                    let target = &this.pkg.functions[fid.index()];
                    let matched_args = if let Some(owner_ty) = target.owner_ty {
                        match_impl_target(
                            &this.pkg.types,
                            owner_ty,
                            target_ty,
                            target.impl_type_param_count,
                        )
                    } else {
                        Some(Vec::new())
                    };
                    if let Some(args) = matched_args {
                        matched.push((fid, args));
                    }
                }
                matched
            };
            let mut matched_inherent = match_inherent_for(self, base_ty);
            let has_inst = matched_inherent.iter().any(|&(fid, _)| {
                !matches!(self.pkg.functions[fid.index()].receiver, ReceiverKind::None)
            });
            if !has_inst {
                let defaulted_ty = self.default_num_vars_preview(base_ty);
                if defaulted_ty != base_ty {
                    let defaulted_inst: Vec<(FuncId, Vec<TyId>)> =
                        match_inherent_for(self, defaulted_ty)
                            .into_iter()
                            .filter(|&(fid, _)| {
                                !matches!(
                                    self.pkg.functions[fid.index()].receiver,
                                    ReceiverKind::None
                                )
                            })
                            .collect();
                    if !defaulted_inst.is_empty() {
                        let _ = self.unify(base_ty, defaulted_ty);
                        base_ty = defaulted_ty;
                        matched_inherent = defaulted_inst;
                    }
                }
            }
            if matched_inherent.len() > 1 {
                let inst_only: Vec<_> = matched_inherent
                    .iter()
                    .filter(|&&(fid, _)| {
                        !matches!(self.pkg.functions[fid.index()].receiver, ReceiverKind::None)
                    })
                    .cloned()
                    .collect();
                if !inst_only.is_empty() {
                    matched_inherent = inst_only;
                }
            }
            if matched_inherent.len() > 1 {
                let ms = self.pkg.interner.resolve(method);
                let ts = self.pkg.ty_name(base_ty);
                self.pkg.diagnostics.push(
                    Diagnostic::error(format!("ambiguous inherent method `{ms}` on type `{ts}`"))
                        .with_code("E0258")
                        .with_label(method_span, "matches multiple `impl` blocks"),
                );
                for a in arg_ids {
                    self.check_expr(a, None);
                }
                return TyId::ERROR;
            }
            if let Some((fid, mut call_type_args)) = matched_inherent.pop() {
                self.pkg.demand_item(MacroItemKey::Func(fid));
                let owner_pkg = self.pkg.owner_pkg(owner);
                self.pkg
                    .check_exported(self.cur_pkg(), owner_pkg, method, method_span, "method");
                let target = self.pkg.functions[fid.index()].clone();
                let receiver_mode = self.compute_receiver_mode(
                    receiver,
                    method,
                    method_span,
                    target.receiver,
                    recv_is_ptr,
                    base_ty,
                );
                let ms = self.pkg.interner.resolve(method).to_owned();
                let method_args = self.resolve_explicit_or_inferred_type_args(
                    &target.type_params[target.impl_type_param_count..],
                    explicit_method_targs,
                    call_span,
                    &format!("method `{ms}`"),
                );
                call_type_args.extend(method_args);
                for (tp, &arg_ty) in target
                    .type_params
                    .iter()
                    .take(target.impl_type_param_count)
                    .zip(&call_type_args)
                {
                    for &b in &tp.bounds {
                        self.pending_bounds.push(PendingBoundCheck {
                            ty: arg_ty,
                            interface: b,
                            span: call_span,
                            defer_if_assoc: false,
                        });
                    }
                }
                self.pkg.expr_method_calls[call_id.index()] = Some(MethodCallInfo {
                    dispatch: MethodDispatch::Direct(fid),
                    receiver_mode,
                });
                self.pkg.expr_call_type_args[call_id.index()] = call_type_args.clone();
                return self.check_call_args_instantiated(
                    call_id,
                    &target,
                    &call_type_args,
                    arg_ids,
                    expected,
                );
            }
        }

        // 2d. Interface impl method on any concrete/generic type.
        let collect_iface_candidates = |this: &FnChecker<'_, '_>, target_ty: TyId| {
            let mut cands: Vec<(mink_types::ImplId, usize, Vec<TyId>, bool)> = Vec::new();
            for imp in &this.pkg.impls {
                let iface = &this.pkg.interfaces[imp.interface.index()];
                let Some((m_idx, im)) = iface
                    .methods
                    .iter()
                    .enumerate()
                    .find(|(_, m)| m.name == method)
                else {
                    continue;
                };
                let is_inst = !matches!(im.receiver, ReceiverKind::None);
                if let Some(ImplMatch::Impl { impl_id, type_args }) =
                    this.pkg
                        .find_interface_impl(target_ty, imp.interface, &this.func.type_params)
                    && impl_id == imp.id
                {
                    cands.push((impl_id, m_idx, type_args, is_inst));
                }
            }
            cands
        };
        let mut iface_candidates = collect_iface_candidates(self, base_ty);
        if !iface_candidates.iter().any(|&(_, _, _, is_inst)| is_inst) {
            let defaulted_ty = self.default_num_vars_preview(base_ty);
            if defaulted_ty != base_ty {
                let defaulted_inst: Vec<_> = collect_iface_candidates(self, defaulted_ty)
                    .into_iter()
                    .filter(|&(_, _, _, is_inst)| is_inst)
                    .collect();
                if !defaulted_inst.is_empty() {
                    let _ = self.unify(base_ty, defaulted_ty);
                    base_ty = defaulted_ty;
                    iface_candidates = defaulted_inst;
                }
            }
        }

        if iface_candidates.len() > 1 {
            let inst_only: Vec<_> = iface_candidates
                .iter()
                .filter(|&&(_, _, _, is_inst)| is_inst)
                .cloned()
                .collect();
            if !inst_only.is_empty() {
                iface_candidates = inst_only;
            }
        }

        if self.pkg.demand_driven && iface_candidates.len() > 1 {
            let cur_pkg = self.cur_pkg();
            let method_exported = mink_types::is_exported(self.pkg.interner.resolve(method));
            let accessible: Vec<_> = iface_candidates
                .iter()
                .filter(|&&(imp_id, _, _, _)| {
                    let iface_pkg =
                        self.pkg.interfaces[self.pkg.impls[imp_id.index()].interface.index()].pkg;
                    iface_pkg == cur_pkg || method_exported
                })
                .cloned()
                .collect();
            if !accessible.is_empty() {
                iface_candidates = accessible;
            }
        }

        if iface_candidates.len() == 1 {
            let (imp_id, m_idx, matched_impl_args, _) = iface_candidates.pop().unwrap();
            self.pkg.demand_item(MacroItemKey::Impl(imp_id));
            let imp = self.pkg.impls[imp_id.index()].clone();
            let iface_pkg = self.pkg.interfaces[imp.interface.index()].pkg;
            self.pkg
                .check_exported(self.cur_pkg(), iface_pkg, method, method_span, "method");
            let fid = imp.method_funcs[m_idx];
            let is_default = imp.method_is_default[m_idx];
            let valid_fid = fid.index() < self.pkg.functions.len()
                && self.pkg.functions[fid.index()].name == method
                && (is_default || self.pkg.functions[fid.index()].impl_id == Some(imp_id));
            if !valid_fid {
                for a in arg_ids {
                    self.check_expr(a, None);
                }
                return TyId::ERROR;
            }
            self.pkg.demand_item(MacroItemKey::Func(fid));
            if is_default {
                self.used_impl_proofs.push((base_ty, imp.interface));
            } else {
                for (tp, &matched_arg) in imp.type_params.iter().zip(&matched_impl_args) {
                    for &req_iid in &tp.bounds {
                        self.used_impl_proofs.push((matched_arg, req_iid));
                    }
                }
            }
            let target = self.pkg.functions[fid.index()].clone();
            let receiver_mode = self.compute_receiver_mode(
                receiver,
                method,
                method_span,
                target.receiver,
                recv_is_ptr,
                base_ty,
            );
            let ms = self.pkg.interner.resolve(method).to_owned();
            let method_tparams = &target.type_params[target.impl_type_param_count..];
            let method_args = self.resolve_explicit_or_inferred_type_args(
                method_tparams,
                explicit_method_targs,
                call_span,
                &format!("method `{ms}`"),
            );
            let mut call_type_args = if is_default {
                vec![base_ty]
            } else {
                matched_impl_args
            };
            call_type_args.extend(method_args);
            self.pkg.expr_method_calls[call_id.index()] = Some(MethodCallInfo {
                dispatch: MethodDispatch::Direct(fid),
                receiver_mode,
            });
            self.pkg.expr_call_type_args[call_id.index()] = call_type_args.clone();
            return self.check_call_args_instantiated(
                call_id,
                &target,
                &call_type_args,
                arg_ids,
                expected,
            );
        }

        // 2e. Disambiguate `s.FnSlice[i](x)` when `s` has no method `FnSlice` and `[i]` is a
        //     single value index into a callable struct field (`[]fn(...)` or `[N]fn(...)`).
        if iface_candidates.is_empty()
            && let Some(targs_range) = explicit_method_targs
            && targs_range.len() == 1
        {
            let idx_ty_id = self.pkg.ast.type_slice(targs_range)[0];
            if let Some(ret_ty) = self.try_check_field_index_call(
                call_id,
                recv_ty,
                method,
                method_span,
                idx_ty_id,
                &arg_ids,
            ) {
                return ret_ty;
            }
        }

        let ts = self.pkg.ty_name(base_ty);
        let ms = self.pkg.interner.resolve(method);
        if iface_candidates.len() > 1 {
            self.pkg.diagnostics.push(
                Diagnostic::error(format!("ambiguous method `{ms}` on type `{ts}`"))
                    .with_code("E0258")
                    .with_label(method_span, "defined by multiple implemented interfaces"),
            );
        } else {
            self.pkg.diagnostics.push(
                Diagnostic::error(format!("no method named `{ms}` found for type `{ts}`"))
                    .with_code("E0233")
                    .with_label(method_span, "method not found"),
            );
        }
        for a in arg_ids {
            self.check_expr(a, None);
        }
        TyId::ERROR
    }

    /// Returns a preview of `ty` with unresolved `IntVar`/`FloatVar` replaced by their defaults
    /// (`int`/`f64`) without mutating unification state, used to retry specialized method dispatch
    /// on inferred generic receivers like `Box[{integer}]`.
    fn default_num_vars_preview(&mut self, ty: TyId) -> TyId {
        let r = self.resolve_ty(ty);
        match self.pkg.types.kind(r).clone() {
            TyKind::IntVar(v) => self.int_var_defaults[v as usize],
            TyKind::FloatVar(_) => TyId::F64,
            TyKind::Ptr(a) => {
                let da = self.default_num_vars_preview(a);
                if da == a { r } else { self.pkg.types.ptr(da) }
            }
            TyKind::Slice(a) => {
                let da = self.default_num_vars_preview(a);
                if da == a {
                    r
                } else {
                    self.pkg.types.slice_ty(da)
                }
            }
            TyKind::Array(a, n) => {
                let da = self.default_num_vars_preview(a);
                if da == a {
                    r
                } else {
                    self.pkg.types.array_ty(da, n)
                }
            }
            TyKind::Chan(a) => {
                let da = self.default_num_vars_preview(a);
                if da == a {
                    r
                } else {
                    self.pkg.types.chan_ty(da)
                }
            }
            TyKind::Option(a) => {
                let da = self.default_num_vars_preview(a);
                if da == a {
                    r
                } else {
                    self.pkg.types.option_ty(da)
                }
            }
            TyKind::Map(k, v) => {
                let dk = self.default_num_vars_preview(k);
                let dv = self.default_num_vars_preview(v);
                if dk == k && dv == v {
                    r
                } else {
                    self.pkg.types.map_ty(dk, dv)
                }
            }
            TyKind::Result(ok, err) => {
                let dok = self.default_num_vars_preview(ok);
                let derr = self.default_num_vars_preview(err);
                if dok == ok && derr == err {
                    r
                } else {
                    self.pkg.types.result_ty(dok, derr)
                }
            }
            TyKind::Struct(sid, args) => {
                let dargs: Vec<TyId> = args
                    .iter()
                    .map(|&a| self.default_num_vars_preview(a))
                    .collect();
                if dargs == args {
                    r
                } else {
                    self.pkg.types.struct_ty(sid, dargs)
                }
            }
            TyKind::Enum(eid, args) => {
                let dargs: Vec<TyId> = args
                    .iter()
                    .map(|&a| self.default_num_vars_preview(a))
                    .collect();
                if dargs == args {
                    r
                } else {
                    self.pkg.types.enum_ty(eid, dargs)
                }
            }
            TyKind::Newtype(nid, args) => {
                let dargs: Vec<TyId> = args
                    .iter()
                    .map(|&a| self.default_num_vars_preview(a))
                    .collect();
                if dargs == args {
                    r
                } else {
                    self.pkg.types.newtype_ty(nid, dargs)
                }
            }
            TyKind::Tuple(elems) => {
                let delems: Vec<TyId> = elems
                    .iter()
                    .map(|&e| self.default_num_vars_preview(e))
                    .collect();
                if delems == elems {
                    r
                } else {
                    self.pkg.types.tuple(delems)
                }
            }
            _ => r,
        }
    }

    fn compute_receiver_mode(
        &mut self,
        receiver: ExprId,
        method: Symbol,
        method_span: Span,
        target_receiver: ReceiverKind,
        recv_is_ptr: bool,
        base_ty: TyId,
    ) -> ReceiverMode {
        match (target_receiver, recv_is_ptr) {
            (ReceiverKind::None, _) => {
                let ms = self.pkg.interner.resolve(method);
                let ts = self.pkg.ty_name(base_ty);
                self.pkg.diagnostics.push(
                    Diagnostic::error(format!(
                        "`{ts}.{ms}` is an associated function, not a method"
                    ))
                    .with_code("E0234")
                    .with_label(method_span, "has no `self` receiver")
                    .with_help(format!("call it as `{ts}.{ms}(...)`")),
                );
                ReceiverMode::Static
            }
            (ReceiverKind::Value(_), false) | (ReceiverKind::Ptr(_), true) => {
                ReceiverMode::PassDirect
            }
            (ReceiverKind::Value(_), true) => ReceiverMode::AutoDeref,
            (ReceiverKind::Ptr(_), false) => {
                if !self.is_addressable(receiver) {
                    let span = self.pkg.ast.expr_span(receiver);
                    let ms = self.pkg.interner.resolve(method);
                    self.pkg.diagnostics.push(
                        Diagnostic::error(format!(
                            "cannot call pointer-receiver method `{ms}` on non-addressable value"
                        ))
                        .with_code("E0235")
                        .with_label(span, "value is not addressable")
                        .with_help("bind the value to a local variable first"),
                    );
                }
                ReceiverMode::AutoAddrOf
            }
        }
    }

    fn check_unary(&mut self, op: UnaryOp, operand: ExprId, expected: Option<TyId>) -> TyId {
        match op {
            UnaryOp::Neg => {
                let inner = self.check_expr(operand, expected);
                let inner = self.resolve_ty(inner);
                let inner_p = self.peel_ty(inner);
                if inner != TyId::ERROR
                    && !self.pkg.types.is_signed_int(inner_p)
                    && !self.pkg.types.is_float(inner_p)
                {
                    let span = self.pkg.ast.expr_span(operand);
                    let s = self.pkg.ty_name(inner);
                    self.pkg.diagnostics.push(
                        Diagnostic::error(format!("cannot apply unary `-` to type `{s}`"))
                            .with_code("E0212")
                            .with_label(span, "expected a signed integer or floating-point number"),
                    );
                    TyId::ERROR
                } else {
                    inner
                }
            }
            UnaryOp::Not => {
                let exp_bool = expected
                    .filter(|&e| self.peel_ty(e) == TyId::BOOL)
                    .or(Some(TyId::BOOL));
                let inner = self.check_expr(operand, exp_bool);
                let inner = self.resolve_ty(inner);
                let inner_p = self.peel_ty(inner);
                if inner != TyId::ERROR && inner_p != TyId::BOOL {
                    let span = self.pkg.ast.expr_span(operand);
                    let got_s = self.pkg.ty_name(inner);
                    self.pkg.diagnostics.push(
                        Diagnostic::error(format!("cannot apply unary `!` to type `{got_s}`"))
                            .with_code("E0212")
                            .with_label(span, format!("expected `bool`, found `{got_s}`")),
                    );
                    TyId::ERROR
                } else {
                    inner
                }
            }
            UnaryOp::BitNot => {
                let inner = self.check_expr(operand, expected);
                let inner = self.resolve_ty(inner);
                let inner_p = self.peel_ty(inner);
                if inner != TyId::ERROR && !self.pkg.types.is_integer(inner_p) {
                    let span = self.pkg.ast.expr_span(operand);
                    let s = self.pkg.ty_name(inner);
                    self.pkg.diagnostics.push(
                        Diagnostic::error(format!("cannot apply unary `^` to type `{s}`"))
                            .with_code("E0212")
                            .with_label(span, "expected an integer operand"),
                    );
                    TyId::ERROR
                } else {
                    inner
                }
            }
            UnaryOp::AddrOf => {
                let expected_inner = expected.and_then(|e| {
                    let ep = self.peel_ty(e);
                    self.pkg.types.pointee(ep)
                });
                let inner = self.check_expr(operand, expected_inner);
                if inner == TyId::ERROR {
                    return TyId::ERROR;
                }
                if !self.is_addressable(operand) {
                    let span = self.pkg.ast.expr_span(operand);
                    self.pkg.diagnostics.push(
                        Diagnostic::error("cannot take address of non-addressable expression")
                            .with_code("E0236")
                            .with_label(span, "expected a variable, field, or dereference"),
                    );
                    return TyId::ERROR;
                }
                self.pkg.types.ptr(inner)
            }
            UnaryOp::Deref => {
                let inner = self.check_expr(operand, None);
                let inner = self.resolve_ty(inner);
                if inner == TyId::ERROR {
                    return TyId::ERROR;
                }
                let inner_p = self.peel_ty(inner);
                if let Some(pointee) = self.pkg.types.pointee(inner_p) {
                    pointee
                } else {
                    let span = self.pkg.ast.expr_span(operand);
                    let s = self.pkg.ty_name(inner);
                    self.pkg.diagnostics.push(
                        Diagnostic::error(format!("cannot dereference non-pointer type `{s}`"))
                            .with_code("E0237")
                            .with_label(span, "expected a pointer `*T`"),
                    );
                    TyId::ERROR
                }
            }
        }
    }

    fn check_binary(
        &mut self,
        expr_id: ExprId,
        op: BinaryOp,
        lhs: ExprId,
        rhs: ExprId,
        expected: Option<TyId>,
    ) -> TyId {
        let span = self.pkg.ast.expr_span(expr_id);
        match op {
            BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul | BinaryOp::Div | BinaryOp::Mod => {
                let lt = self.check_expr(lhs, expected);
                let l_res = self.resolve_ty(lt);
                let rt = self.check_expr(rhs, Some(l_res));
                let r_res = self.resolve_ty(rt);
                let lt = if op == BinaryOp::Add
                    && matches!(self.pkg.ast.expr_kind(lhs), ExprKind::StrLit(_))
                    && l_res == TyId::STRING
                    && r_res != TyId::STRING
                    && self.peel_ty(r_res) == TyId::STRING
                {
                    self.pkg.expr_types[lhs.index()] = r_res;
                    r_res
                } else {
                    lt
                };
                match self.unify(lt, rt) {
                    Ok(unified) => {
                        let unified = self.resolve_ty(unified);
                        let unified_p = self.peel_ty(unified);
                        if op == BinaryOp::Add && unified_p == TyId::STRING {
                            return unified;
                        }
                        let valid = if op == BinaryOp::Mod {
                            self.pkg.types.is_integer(unified_p)
                        } else {
                            self.pkg.types.is_numeric(unified_p)
                        };
                        if unified != TyId::ERROR && !valid {
                            let s = self.pkg.ty_name(unified);
                            let hint = if op == BinaryOp::Mod {
                                "expected integer operands"
                            } else {
                                "expected numeric operands"
                            };
                            self.pkg.diagnostics.push(
                                Diagnostic::error(format!(
                                    "cannot apply `{}` to `{s}`",
                                    op.as_str()
                                ))
                                .with_code("E0213")
                                .with_label(span, hint),
                            );
                            TyId::ERROR
                        } else {
                            unified
                        }
                    }
                    Err((a, b)) => {
                        let as_s = self.pkg.ty_name(a);
                        let bs_s = self.pkg.ty_name(b);
                        self.pkg.diagnostics.push(
                            Diagnostic::error(format!(
                                "cannot apply `{}` to `{as_s}` and `{bs_s}`",
                                op.as_str()
                            ))
                            .with_code("E0213")
                            .with_label(self.pkg.ast.expr_span(lhs), format!("has type `{as_s}`"))
                            .with_secondary_label(
                                self.pkg.ast.expr_span(rhs),
                                format!("has type `{bs_s}`"),
                            ),
                        );
                        TyId::ERROR
                    }
                }
            }
            BinaryOp::BitAnd | BinaryOp::BitOr | BinaryOp::BitXor => {
                let lt = self.check_expr(lhs, expected);
                let l_res = self.resolve_ty(lt);
                let rt = self.check_expr(rhs, Some(l_res));
                match self.unify(lt, rt) {
                    Ok(unified) => {
                        let unified = self.resolve_ty(unified);
                        let unified_p = self.peel_ty(unified);
                        if unified != TyId::ERROR && !self.pkg.types.is_integer(unified_p) {
                            let s = self.pkg.ty_name(unified);
                            self.pkg.diagnostics.push(
                                Diagnostic::error(format!(
                                    "cannot apply bitwise `{}` to `{s}`",
                                    op.as_str()
                                ))
                                .with_code("E0213")
                                .with_label(span, "expected integer operands"),
                            );
                            TyId::ERROR
                        } else {
                            unified
                        }
                    }
                    Err((a, b)) => {
                        let as_s = self.pkg.ty_name(a);
                        let bs_s = self.pkg.ty_name(b);
                        self.pkg.diagnostics.push(
                            Diagnostic::error(format!(
                                "cannot apply `{}` to `{as_s}` and `{bs_s}`",
                                op.as_str()
                            ))
                            .with_code("E0213")
                            .with_label(self.pkg.ast.expr_span(lhs), format!("has type `{as_s}`"))
                            .with_secondary_label(
                                self.pkg.ast.expr_span(rhs),
                                format!("has type `{bs_s}`"),
                            ),
                        );
                        TyId::ERROR
                    }
                }
            }
            BinaryOp::Shl | BinaryOp::Shr => {
                let lt = self.check_expr(lhs, expected);
                let l_res = self.resolve_ty(lt);
                let rt = self.check_expr(rhs, None);
                let r_res = self.resolve_ty(rt);
                let l_p = self.peel_ty(l_res);
                let r_p = self.peel_ty(r_res);
                if l_res != TyId::ERROR && !self.pkg.types.is_integer(l_p) {
                    let s = self.pkg.ty_name(l_res);
                    self.pkg.diagnostics.push(
                        Diagnostic::error(format!("cannot shift non-integer type `{s}`"))
                            .with_code("E0213")
                            .with_label(self.pkg.ast.expr_span(lhs), "expected an integer"),
                    );
                    return TyId::ERROR;
                }
                if r_res != TyId::ERROR && !self.pkg.types.is_integer(r_p) {
                    let s = self.pkg.ty_name(r_res);
                    self.pkg.diagnostics.push(
                        Diagnostic::error(format!("shift count must be an integer, found `{s}`"))
                            .with_code("E0213")
                            .with_label(self.pkg.ast.expr_span(rhs), "expected an integer"),
                    );
                    return TyId::ERROR;
                }
                l_res
            }
            BinaryOp::Lt | BinaryOp::LtEq | BinaryOp::Gt | BinaryOp::GtEq => {
                let lt = self.check_expr(lhs, None);
                let l_res = self.resolve_ty(lt);
                let rt = self.check_expr(rhs, Some(l_res));
                match self.unify(lt, rt) {
                    Ok(unified) => {
                        let unified = self.resolve_ty(unified);
                        let unified_p = self.peel_ty(unified);
                        if unified != TyId::ERROR && !self.pkg.types.is_numeric(unified_p) {
                            let s = self.pkg.ty_name(unified);
                            self.pkg.diagnostics.push(
                                Diagnostic::error(format!(
                                    "cannot compare `{s}` with `{}`",
                                    op.as_str()
                                ))
                                .with_code("E0213")
                                .with_label(span, "expected ordered numeric operands"),
                            );
                        }
                    }
                    Err((a, b)) => {
                        let as_s = self.pkg.ty_name(a);
                        let bs_s = self.pkg.ty_name(b);
                        self.pkg.diagnostics.push(
                            Diagnostic::error(format!(
                                "cannot compare `{as_s}` and `{bs_s}` with `{}`",
                                op.as_str()
                            ))
                            .with_code("E0213")
                            .with_label(self.pkg.ast.expr_span(lhs), format!("has type `{as_s}`"))
                            .with_secondary_label(
                                self.pkg.ast.expr_span(rhs),
                                format!("has type `{bs_s}`"),
                            ),
                        );
                    }
                }
                TyId::BOOL
            }
            BinaryOp::Eq | BinaryOp::NotEq => {
                let lt = self.check_expr(lhs, None);
                let l_res = self.resolve_ty(lt);
                let rt = self.check_expr(rhs, Some(l_res));
                let r_res = self.resolve_ty(rt);
                let adopt_str_lhs = matches!(self.pkg.ast.expr_kind(lhs), ExprKind::StrLit(_))
                    && l_res == TyId::STRING
                    && r_res != TyId::STRING
                    && self.peel_ty(r_res) == TyId::STRING;
                let adopt_bool_lhs = matches!(self.pkg.ast.expr_kind(lhs), ExprKind::BoolLit(_))
                    && l_res == TyId::BOOL
                    && r_res != TyId::BOOL
                    && self.peel_ty(r_res) == TyId::BOOL;
                let lt = if adopt_str_lhs || adopt_bool_lhs {
                    self.pkg.expr_types[lhs.index()] = r_res;
                    r_res
                } else {
                    lt
                };
                match self.unify(lt, rt) {
                    Ok(unified) => {
                        let unified = self.resolve_ty(unified);
                        let unified_p = self.peel_ty(unified);
                        if let TyKind::Array(elem, _) = *self.pkg.types.kind(unified_p)
                            && !self.is_comparable_array_elem(elem)
                        {
                            let s = self.pkg.ty_name(unified);
                            self.pkg.diagnostics.push(
                                Diagnostic::error(format!(
                                    "cannot compare `{s}` with `{}`",
                                    op.as_str()
                                ))
                                .with_code("E0213")
                                .with_label(span, "array element type is not comparable"),
                            );
                        }
                    }
                    Err((a, b)) => {
                        let as_s = self.pkg.ty_name(a);
                        let bs_s = self.pkg.ty_name(b);
                        self.pkg.diagnostics.push(
                            Diagnostic::error(format!(
                                "cannot compare `{as_s}` and `{bs_s}` with `{}`",
                                op.as_str()
                            ))
                            .with_code("E0213")
                            .with_label(self.pkg.ast.expr_span(lhs), format!("has type `{as_s}`"))
                            .with_secondary_label(
                                self.pkg.ast.expr_span(rhs),
                                format!("has type `{bs_s}`"),
                            ),
                        );
                    }
                }
                TyId::BOOL
            }
            BinaryOp::And | BinaryOp::Or => {
                let exp_bool = expected
                    .filter(|&e| self.peel_ty(e) == TyId::BOOL)
                    .or(Some(TyId::BOOL));
                let lt = self.check_expr(lhs, exp_bool);
                let l_res = self.resolve_ty(lt);
                let rhs_exp = if self.peel_ty(l_res) == TyId::BOOL {
                    Some(l_res)
                } else {
                    Some(TyId::BOOL)
                };
                let rt = self.check_expr(rhs, rhs_exp);
                let r_res = self.resolve_ty(rt);
                let lt = if matches!(self.pkg.ast.expr_kind(lhs), ExprKind::BoolLit(_))
                    && l_res == TyId::BOOL
                    && r_res != TyId::BOOL
                    && self.peel_ty(r_res) == TyId::BOOL
                {
                    self.pkg.expr_types[lhs.index()] = r_res;
                    r_res
                } else {
                    l_res
                };
                let l_p = self.peel_ty(lt);
                let r_p = self.peel_ty(r_res);
                let mut had_err = false;
                if lt != TyId::ERROR && l_p != TyId::BOOL {
                    let got_s = self.pkg.ty_name(lt);
                    self.pkg.diagnostics.push(
                        Diagnostic::error(format!(
                            "logical `{}` requires `bool`, found `{got_s}`",
                            op.as_str()
                        ))
                        .with_code("E0213")
                        .with_label(
                            self.pkg.ast.expr_span(lhs),
                            format!("expected `bool`, found `{got_s}`"),
                        ),
                    );
                    had_err = true;
                }
                if r_res != TyId::ERROR && r_p != TyId::BOOL {
                    let got_s = self.pkg.ty_name(r_res);
                    self.pkg.diagnostics.push(
                        Diagnostic::error(format!(
                            "logical `{}` requires `bool`, found `{got_s}`",
                            op.as_str()
                        ))
                        .with_code("E0213")
                        .with_label(
                            self.pkg.ast.expr_span(rhs),
                            format!("expected `bool`, found `{got_s}`"),
                        ),
                    );
                    had_err = true;
                }
                if had_err {
                    return TyId::BOOL;
                }
                match self.unify(lt, r_res) {
                    Ok(unified) => self.resolve_ty(unified),
                    Err((a, b)) => {
                        let as_s = self.pkg.ty_name(a);
                        let bs_s = self.pkg.ty_name(b);
                        self.pkg.diagnostics.push(
                            Diagnostic::error(format!(
                                "cannot apply `{}` to `{as_s}` and `{bs_s}`",
                                op.as_str()
                            ))
                            .with_code("E0213")
                            .with_label(self.pkg.ast.expr_span(lhs), format!("has type `{as_s}`"))
                            .with_secondary_label(
                                self.pkg.ast.expr_span(rhs),
                                format!("has type `{bs_s}`"),
                            ),
                        );
                        TyId::BOOL
                    }
                }
            }
        }
    }

    fn check_call(
        &mut self,
        call_id: ExprId,
        callee: ExprId,
        args: IdxRange<ExprId>,
        expected: Option<TyId>,
    ) -> TyId {
        let arg_ids: Vec<ExprId> = self.pkg.ast.expr_slice(args).to_vec();
        let callee_span = self.pkg.ast.expr_span(callee);
        let call_span = self.pkg.ast.expr_span(call_id);
        let pkg = self.cur_pkg();

        // Universe prelude constructors & builtins (`Some`, `Ok`, `Err`, `len`, `cap`, `append`, `delete`).
        if let ExprKind::Ident(sym) = self.pkg.ast.expr_kind(callee)
            && !self.has_value_binding(sym, self.pkg.ast.expr_context(callee))
            && !self.pkg.func_by_name.contains_key(&(pkg, sym))
            && !self.pkg.global_by_name.contains_key(&(pkg, sym))
            && matches!(
                self.pkg.lookup_or_eval_const(pkg, sym, None),
                ConstLookup::NotFound
            )
            && !self.has_type_param(sym)
            && !self.pkg.type_by_name.contains_key(&(pkg, sym))
            && !self.pkg.alias_by_name.contains_key(&(pkg, sym))
            && !self.pkg.interface_by_name.contains_key(&(pkg, sym))
        {
            let name = self.pkg.interner.resolve(sym);
            match name {
                "Some" => {
                    if arg_ids.len() != 1 {
                        self.pkg.diagnostics.push(
                            Diagnostic::error(format!(
                                "`Some` expects 1 argument, found {}",
                                arg_ids.len()
                            ))
                            .with_code("E0243")
                            .with_label(call_span, "expected 1 argument"),
                        );
                        for a in arg_ids {
                            self.check_expr(a, None);
                        }
                        return TyId::ERROR;
                    }
                    let exp_inner = expected.and_then(|e| {
                        let resolved = self.resolve_ty(e);
                        match *self.pkg.types.kind(resolved) {
                            TyKind::Option(t) => Some(t),
                            _ => None,
                        }
                    });
                    let actual_inner = self.check_expr(arg_ids[0], exp_inner);
                    let inner = if let Some(exp) = exp_inner {
                        self.check_assignable(arg_ids[0], exp, actual_inner)
                            .unwrap_or(actual_inner)
                    } else {
                        actual_inner
                    };
                    self.pkg.expr_enum_inits[call_id.index()] =
                        Some(EnumInitInfo { variant_idx: 1 });
                    return self.pkg.types.option_ty(inner);
                }
                "Ok" => {
                    if arg_ids.len() != 1 {
                        self.pkg.diagnostics.push(
                            Diagnostic::error(format!(
                                "`Ok` expects 1 argument, found {}",
                                arg_ids.len()
                            ))
                            .with_code("E0243")
                            .with_label(call_span, "expected 1 argument"),
                        );
                        for a in arg_ids {
                            self.check_expr(a, None);
                        }
                        return TyId::ERROR;
                    }
                    let (exp_ok, exp_err) = match expected.map(|e| self.resolve_ty(e)) {
                        Some(exp) => match *self.pkg.types.kind(exp) {
                            TyKind::Result(o, e) => (Some(o), Some(e)),
                            _ => (None, None),
                        },
                        None => (None, None),
                    };
                    let actual_ok = self.check_expr(arg_ids[0], exp_ok);
                    let ok = if let Some(exp) = exp_ok {
                        self.check_assignable(arg_ids[0], exp, actual_ok)
                            .unwrap_or(actual_ok)
                    } else {
                        actual_ok
                    };
                    let err = exp_err.unwrap_or_else(|| self.fresh_type_var(call_span));
                    self.pkg.expr_enum_inits[call_id.index()] =
                        Some(EnumInitInfo { variant_idx: 0 });
                    return self.pkg.types.result_ty(ok, err);
                }
                "Err" => {
                    if arg_ids.len() != 1 {
                        self.pkg.diagnostics.push(
                            Diagnostic::error(format!(
                                "`Err` expects 1 argument, found {}",
                                arg_ids.len()
                            ))
                            .with_code("E0243")
                            .with_label(call_span, "expected 1 argument"),
                        );
                        for a in arg_ids {
                            self.check_expr(a, None);
                        }
                        return TyId::ERROR;
                    }
                    let (exp_ok, exp_err) = match expected.map(|e| self.resolve_ty(e)) {
                        Some(exp) => match *self.pkg.types.kind(exp) {
                            TyKind::Result(o, e) => (Some(o), Some(e)),
                            _ => (None, None),
                        },
                        None => (None, None),
                    };
                    let actual_err = self.check_expr(arg_ids[0], exp_err);
                    let err = if let Some(exp) = exp_err {
                        self.check_assignable(arg_ids[0], exp, actual_err)
                            .unwrap_or(actual_err)
                    } else {
                        actual_err
                    };
                    let ok = exp_ok.unwrap_or_else(|| self.fresh_type_var(call_span));
                    self.pkg.expr_enum_inits[call_id.index()] =
                        Some(EnumInitInfo { variant_idx: 1 });
                    return self.pkg.types.result_ty(ok, err);
                }
                "len" => {
                    if arg_ids.len() != 1 {
                        self.pkg.diagnostics.push(
                            Diagnostic::error(format!(
                                "`len` expects 1 argument, found {}",
                                arg_ids.len()
                            ))
                            .with_code("E0215")
                            .with_label(call_span, "expected 1 argument"),
                        );
                        for a in arg_ids {
                            self.check_expr(a, None);
                        }
                        return TyId::ERROR;
                    }
                    let arg_ty = self.check_expr(arg_ids[0], None);
                    let arg_ty = self.resolve_ty(arg_ty);
                    let arg_p = self.peel_ty(arg_ty);
                    if arg_ty != TyId::ERROR
                        && !matches!(
                            self.pkg.types.kind(arg_p),
                            TyKind::Slice(_)
                                | TyKind::Array(_, _)
                                | TyKind::String
                                | TyKind::Map(_, _)
                                | TyKind::Chan(_)
                        )
                    {
                        let s = self.pkg.ty_name(arg_ty);
                        self.pkg.diagnostics.push(
                            Diagnostic::error(format!("invalid argument type `{s}` for `len`"))
                                .with_code("E0263")
                                .with_label(
                                    self.pkg.ast.expr_span(arg_ids[0]),
                                    "expected a slice, array, `string`, map, or channel",
                                ),
                        );
                    }
                    self.pkg.expr_builtins[call_id.index()] = Some(BuiltinCall::Len);
                    return TyId::INT;
                }
                "cap" => {
                    if arg_ids.len() != 1 {
                        self.pkg.diagnostics.push(
                            Diagnostic::error(format!(
                                "`cap` expects 1 argument, found {}",
                                arg_ids.len()
                            ))
                            .with_code("E0215")
                            .with_label(call_span, "expected 1 argument"),
                        );
                        for a in arg_ids {
                            self.check_expr(a, None);
                        }
                        return TyId::ERROR;
                    }
                    let arg_ty = self.check_expr(arg_ids[0], None);
                    let arg_ty = self.resolve_ty(arg_ty);
                    let arg_p = self.peel_ty(arg_ty);
                    if arg_ty != TyId::ERROR
                        && !matches!(
                            self.pkg.types.kind(arg_p),
                            TyKind::Slice(_) | TyKind::Array(_, _) | TyKind::Chan(_)
                        )
                    {
                        let s = self.pkg.ty_name(arg_ty);
                        self.pkg.diagnostics.push(
                            Diagnostic::error(format!("invalid argument type `{s}` for `cap`"))
                                .with_code("E0263")
                                .with_label(
                                    self.pkg.ast.expr_span(arg_ids[0]),
                                    "expected a slice `[]T`, array `[N]T`, or channel `chan T`",
                                ),
                        );
                    }
                    self.pkg.expr_builtins[call_id.index()] = Some(BuiltinCall::Cap);
                    return TyId::INT;
                }
                "close" => {
                    if arg_ids.len() != 1 {
                        self.pkg.diagnostics.push(
                            Diagnostic::error(format!(
                                "`close` expects 1 argument, found {}",
                                arg_ids.len()
                            ))
                            .with_code("E0215")
                            .with_label(call_span, "expected `close(ch)`"),
                        );
                        for a in arg_ids {
                            self.check_expr(a, None);
                        }
                        return TyId::ERROR;
                    }
                    let arg_ty = self.check_expr(arg_ids[0], None);
                    let arg_ty = self.resolve_ty(arg_ty);
                    let arg_p = self.peel_ty(arg_ty);
                    if arg_ty != TyId::ERROR
                        && !matches!(self.pkg.types.kind(arg_p), TyKind::Chan(_))
                    {
                        let s = self.pkg.ty_name(arg_ty);
                        self.pkg.diagnostics.push(
                            Diagnostic::error(format!("cannot `close` non-channel type `{s}`"))
                                .with_code("E0282")
                                .with_label(
                                    self.pkg.ast.expr_span(arg_ids[0]),
                                    "expected a channel `chan T`",
                                ),
                        );
                    }
                    self.pkg.expr_builtins[call_id.index()] = Some(BuiltinCall::Close);
                    return TyId::UNIT;
                }
                "gc" => {
                    if !arg_ids.is_empty() {
                        self.pkg.diagnostics.push(
                            Diagnostic::error(format!(
                                "`gc` expects 0 arguments, found {}",
                                arg_ids.len()
                            ))
                            .with_code("E0285")
                            .with_label(call_span, "expected `gc()`"),
                        );
                        for a in arg_ids {
                            self.check_expr(a, None);
                        }
                        return TyId::ERROR;
                    }
                    self.pkg.expr_builtins[call_id.index()] = Some(BuiltinCall::Gc);
                    return TyId::UNIT;
                }
                "panic" => {
                    if arg_ids.len() != 1 {
                        self.pkg.diagnostics.push(
                            Diagnostic::error(format!(
                                "`panic` expects 1 argument, found {}",
                                arg_ids.len()
                            ))
                            .with_code("E0286")
                            .with_label(call_span, "expected `panic(msg)`"),
                        );
                        for a in arg_ids {
                            self.check_expr(a, None);
                        }
                        return TyId::ERROR;
                    }
                    let msg_ty = self.check_expr(arg_ids[0], Some(TyId::STRING));
                    if let Err((exp, got)) = self.unify(TyId::STRING, msg_ty) {
                        let exp_s = self.pkg.ty_name(exp);
                        let got_s = self.pkg.ty_name(got);
                        self.pkg.diagnostics.push(
                            Diagnostic::error(format!(
                                "`panic` message must be `{exp_s}`, found `{got_s}`"
                            ))
                            .with_code("E0286")
                            .with_label(
                                self.pkg.ast.expr_span(arg_ids[0]),
                                format!("expected `{exp_s}`, found `{got_s}`"),
                            ),
                        );
                    }
                    self.pkg.expr_builtins[call_id.index()] = Some(BuiltinCall::Panic);
                    return TyId::UNIT;
                }
                "recover" => {
                    if !arg_ids.is_empty() {
                        self.pkg.diagnostics.push(
                            Diagnostic::error(format!(
                                "`recover` expects 0 arguments, found {}",
                                arg_ids.len()
                            ))
                            .with_code("E0287")
                            .with_label(call_span, "expected `recover()`"),
                        );
                        for a in arg_ids {
                            self.check_expr(a, None);
                        }
                        return TyId::ERROR;
                    }
                    self.pkg.expr_builtins[call_id.index()] = Some(BuiltinCall::Recover);
                    return self.pkg.types.option_ty(TyId::STRING);
                }
                "append" => {
                    if arg_ids.len() < 2 {
                        self.pkg.diagnostics.push(
                            Diagnostic::error(format!(
                                "`append` expects at least 2 arguments, found {}",
                                arg_ids.len()
                            ))
                            .with_code("E0215")
                            .with_label(call_span, "expected `append(slice, elem, ...)`"),
                        );
                        for a in arg_ids {
                            self.check_expr(a, None);
                        }
                        return TyId::ERROR;
                    }
                    let slice_ty = self.check_expr(arg_ids[0], expected);
                    let slice_ty = self.resolve_ty(slice_ty);
                    let slice_p = self.peel_ty(slice_ty);
                    let elem_ty = match *self.pkg.types.kind(slice_p) {
                        TyKind::Slice(e) => e,
                        TyKind::Error => TyId::ERROR,
                        _ => {
                            let s = self.pkg.ty_name(slice_ty);
                            self.pkg.diagnostics.push(
                                Diagnostic::error(format!(
                                    "first argument to `append` must be a slice, found `{s}`"
                                ))
                                .with_code("E0263")
                                .with_label(
                                    self.pkg.ast.expr_span(arg_ids[0]),
                                    "expected a slice `[]T`",
                                ),
                            );
                            TyId::ERROR
                        }
                    };
                    for &elem_expr in &arg_ids[1..] {
                        let actual = self.check_expr(elem_expr, Some(elem_ty));
                        if let Err((exp, got)) = self.check_assignable(elem_expr, elem_ty, actual) {
                            let espan = self.pkg.ast.expr_span(elem_expr);
                            let exp_s = self.pkg.ty_name(exp);
                            let got_s = self.pkg.ty_name(got);
                            self.pkg.diagnostics.push(
                                Diagnostic::error(format!(
                                    "mismatched element type for `append`: expected `{exp_s}`, found `{got_s}`"
                                ))
                                .with_code("E0206")
                                .with_label(espan, format!("expected `{exp_s}`, found `{got_s}`")),
                            );
                        }
                    }
                    self.pkg.expr_builtins[call_id.index()] = Some(BuiltinCall::Append);
                    return slice_ty;
                }
                "delete" => {
                    if arg_ids.len() != 2 {
                        self.pkg.diagnostics.push(
                            Diagnostic::error(format!(
                                "`delete` expects 2 arguments, found {}",
                                arg_ids.len()
                            ))
                            .with_code("E0215")
                            .with_label(call_span, "expected `delete(map, key)`"),
                        );
                        for a in arg_ids {
                            self.check_expr(a, None);
                        }
                        return TyId::ERROR;
                    }
                    let map_ty = self.check_expr(arg_ids[0], None);
                    let map_ty = self.resolve_ty(map_ty);
                    let map_p = self.peel_ty(map_ty);
                    let key_ty = match *self.pkg.types.kind(map_p) {
                        TyKind::Map(k, _) => k,
                        TyKind::Error => TyId::ERROR,
                        _ => {
                            let s = self.pkg.ty_name(map_ty);
                            self.pkg.diagnostics.push(
                                Diagnostic::error(format!(
                                    "first argument to `delete` must be a map, found `{s}`"
                                ))
                                .with_code("E0263")
                                .with_label(
                                    self.pkg.ast.expr_span(arg_ids[0]),
                                    "expected a map `map[K]V`",
                                ),
                            );
                            TyId::ERROR
                        }
                    };
                    let ak = self.check_expr(arg_ids[1], Some(key_ty));
                    if let Err((exp, got)) = self.unify(key_ty, ak) {
                        let kspan = self.pkg.ast.expr_span(arg_ids[1]);
                        let exp_s = self.pkg.ty_name(exp);
                        let got_s = self.pkg.ty_name(got);
                        self.pkg.diagnostics.push(
                            Diagnostic::error(format!(
                                "mismatched key type for `delete`: expected `{exp_s}`, found `{got_s}`"
                            ))
                            .with_code("E0206")
                            .with_label(kspan, format!("expected `{exp_s}`, found `{got_s}`")),
                        );
                    }
                    self.pkg.expr_builtins[call_id.index()] = Some(BuiltinCall::Delete);
                    return TyId::UNIT;
                }
                "string" => {
                    return self.check_conversion_to_ty(
                        call_id,
                        TyId::STRING,
                        Some("string"),
                        call_span,
                        &arg_ids,
                    );
                }
                "bool" => {
                    return self.check_conversion_to_ty(
                        call_id,
                        TyId::BOOL,
                        Some("bool"),
                        call_span,
                        &arg_ids,
                    );
                }
                _ => {
                    if let Some(target_ty) = self.pkg.primitive_numeric_ty(sym) {
                        let cname = self.pkg.interner.resolve(sym).to_owned();
                        return self.check_conversion_to_ty(
                            call_id,
                            target_ty,
                            Some(&cname),
                            call_span,
                            &arg_ids,
                        );
                    }
                    if let Some(intrinsic) = MacroIntrinsic::from_name(name) {
                        if !self.pkg.macro_mode {
                            self.pkg.diagnostics.push(
                                Diagnostic::error(format!(
                                    "compile-time macro intrinsic `{name}` can only be called inside a `macro`"
                                ))
                                .with_code("E0276")
                                .with_label(callee_span, "not available at runtime"),
                            );
                            for a in arg_ids {
                                self.check_expr(a, None);
                            }
                            return TyId::ERROR;
                        }
                        let param_tys = intrinsic.param_tys(&mut self.pkg.types);
                        if arg_ids.len() != param_tys.len() {
                            self.pkg.diagnostics.push(
                                Diagnostic::error(format!(
                                    "`{name}` expects {} argument(s), found {}",
                                    param_tys.len(),
                                    arg_ids.len()
                                ))
                                .with_code("E0207")
                                .with_label(call_span, "wrong number of arguments"),
                            );
                            for a in arg_ids {
                                self.check_expr(a, None);
                            }
                            return TyId::ERROR;
                        }
                        for (i, &arg_id) in arg_ids.iter().enumerate() {
                            let expected_ty = param_tys[i];
                            let actual = self.check_expr(arg_id, Some(expected_ty));
                            if let Err((exp, got)) = self.unify(expected_ty, actual) {
                                let aspan = self.pkg.ast.expr_span(arg_id);
                                let exp_s = self.pkg.ty_name(exp);
                                let got_s = self.pkg.ty_name(got);
                                self.pkg.diagnostics.push(
                                    Diagnostic::error(format!(
                                        "mismatched argument type for `{name}`: expected `{exp_s}`, found `{got_s}`"
                                    ))
                                    .with_code("E0206")
                                    .with_label(aspan, format!("expected `{exp_s}`, found `{got_s}`")),
                                );
                            }
                        }
                        self.pkg.expr_builtins[call_id.index()] =
                            Some(BuiltinCall::MacroIntrinsic(intrinsic));
                        return intrinsic.return_ty();
                    }
                    if let Some(intrinsic) = StdIntrinsic::from_name(name) {
                        if !self.pkg.ast.packages[pkg.index()]
                            .import_path
                            .starts_with("std/")
                        {
                            self.pkg.diagnostics.push(
                                Diagnostic::error(format!(
                                    "standard library runtime intrinsic `{name}` is internal to `std/*` packages"
                                ))
                                .with_code("E0292")
                                .with_label(callee_span, "not accessible outside `std/*`"),
                            );
                            for a in arg_ids {
                                self.check_expr(a, None);
                            }
                            return TyId::ERROR;
                        }
                        let param_tys = intrinsic.param_tys(&mut self.pkg.types);
                        if arg_ids.len() != param_tys.len() {
                            self.pkg.diagnostics.push(
                                Diagnostic::error(format!(
                                    "`{name}` expects {} argument(s), found {}",
                                    param_tys.len(),
                                    arg_ids.len()
                                ))
                                .with_code("E0207")
                                .with_label(call_span, "wrong number of arguments"),
                            );
                            for a in arg_ids {
                                self.check_expr(a, None);
                            }
                            return TyId::ERROR;
                        }
                        for (i, &arg_id) in arg_ids.iter().enumerate() {
                            let expected_ty = param_tys[i];
                            let actual = self.check_expr(arg_id, Some(expected_ty));
                            if let Err((exp, got)) = self.unify(expected_ty, actual) {
                                let aspan = self.pkg.ast.expr_span(arg_id);
                                let exp_s = self.pkg.ty_name(exp);
                                let got_s = self.pkg.ty_name(got);
                                self.pkg.diagnostics.push(
                                    Diagnostic::error(format!(
                                        "mismatched argument type for `{name}`: expected `{exp_s}`, found `{got_s}`"
                                    ))
                                    .with_code("E0206")
                                    .with_label(aspan, format!("expected `{exp_s}`, found `{got_s}`")),
                                );
                            }
                        }
                        self.pkg.expr_builtins[call_id.index()] =
                            Some(BuiltinCall::StdIntrinsic(intrinsic));
                        return intrinsic.return_ty(&mut self.pkg.types);
                    }
                }
            }
        }

        // Unwrap optional explicit generic arguments: `Id[int](42)` or `util.Id[int](42)`.
        let (base_callee, explicit_type_args) = match self.pkg.ast.expr_kind(callee) {
            ExprKind::GenericInst { base, args } => (base, Some(args)),
            _ => (callee, None),
        };

        // Direct call to a local/captured `fn(...)` variable (or indexed local slice/array of
        // functions like `handlers[i](5)`) takes precedence over top-level functions.
        if let ExprKind::Ident(sym) = self.pkg.ast.expr_kind(base_callee)
            && self.has_value_binding(sym, self.pkg.ast.expr_context(base_callee))
        {
            if let Some(targs) = explicit_type_args {
                let base_ty = self.check_expr(base_callee, None);
                if let Some(elem_ty) = self.try_check_generic_inst_as_index(callee, base_ty, targs)
                {
                    self.pkg.expr_types[callee.index()] = elem_ty;
                    self.touched_exprs.push(callee);
                    return self.check_indirect_call_with_ty(
                        call_id,
                        elem_ty,
                        callee_span,
                        arg_ids,
                    );
                }
                if self.resolve_ty(base_ty) == TyId::ERROR && targs.len() == 1 {
                    self.recover_error_generic_inst_as_index(callee, targs);
                    self.pkg.expr_types[callee.index()] = TyId::ERROR;
                    for arg in arg_ids {
                        self.check_expr(arg, None);
                    }
                    return TyId::ERROR;
                }
                let name = self.pkg.interner.resolve(sym);
                self.pkg.diagnostics.push(
                    Diagnostic::error(format!(
                        "cannot pass type arguments to local variable `{name}`"
                    ))
                    .with_code("E0242")
                    .with_label(callee_span, "not a generic function"),
                );
                for arg in arg_ids {
                    self.check_expr(arg, None);
                }
                return TyId::ERROR;
            }
            return self.check_indirect_call(call_id, callee, callee_span, arg_ids);
        }

        let func_id = match self.pkg.ast.expr_kind(base_callee) {
            ExprKind::Ident(sym) => {
                if let Some(tp) = self.func.type_params.iter().find(|p| p.name == sym) {
                    if let Some(targs) = explicit_type_args {
                        let name = self.pkg.interner.resolve(sym);
                        self.pkg.diagnostics.push(
                            Diagnostic::error(format!(
                                "type parameter `{name}` does not take type arguments"
                            ))
                            .with_code("E0242")
                            .with_label(
                                callee_span,
                                format!("expected 0 type arguments, found {}", targs.len()),
                            ),
                        );
                        for arg in arg_ids {
                            self.check_expr(arg, None);
                        }
                        return TyId::ERROR;
                    }
                    let dst_ty = self.pkg.types.param(tp.index, tp.name);
                    return self.check_conversion_to_ty(call_id, dst_ty, None, call_span, &arg_ids);
                }
                match self.pkg.func_by_name.get(&(pkg, sym)).copied() {
                    Some(fid) => {
                        if self.reject_macro_extern_access(fid, callee_span) {
                            for arg in arg_ids {
                                self.check_expr(arg, None);
                            }
                            return TyId::ERROR;
                        }
                        self.pkg.expr_resolutions[base_callee.index()] =
                            Some(Resolution::Func(fid));
                        fid
                    }
                    None => {
                        if let Some(&gid) = self.pkg.global_by_name.get(&(pkg, sym)) {
                            if let Some(targs) = explicit_type_args {
                                if self.reject_macro_global_access(gid, callee_span) {
                                    for arg in arg_ids {
                                        self.check_expr(arg, None);
                                    }
                                    return TyId::ERROR;
                                }
                                self.pkg.demand_item(MacroItemKey::Global(gid));
                                self.pkg.expr_resolutions[base_callee.index()] =
                                    Some(Resolution::Global(gid));
                                let gty = self.pkg.resolve_global_ty(gid);
                                self.pkg.expr_types[base_callee.index()] = gty;
                                self.touched_exprs.push(base_callee);
                                if let Some(elem_ty) =
                                    self.try_check_generic_inst_as_index(callee, gty, targs)
                                {
                                    self.pkg.expr_types[callee.index()] = elem_ty;
                                    self.touched_exprs.push(callee);
                                    return self.check_indirect_call_with_ty(
                                        call_id,
                                        elem_ty,
                                        callee_span,
                                        arg_ids,
                                    );
                                }
                                if self.resolve_ty(gty) == TyId::ERROR && targs.len() == 1 {
                                    self.recover_error_generic_inst_as_index(callee, targs);
                                    self.pkg.expr_types[callee.index()] = TyId::ERROR;
                                    for arg in arg_ids {
                                        self.check_expr(arg, None);
                                    }
                                    return TyId::ERROR;
                                }
                                let name = self.pkg.interner.resolve(sym);
                                self.pkg.diagnostics.push(
                                    Diagnostic::error(format!(
                                        "cannot pass type arguments to global variable `{name}`"
                                    ))
                                    .with_code("E0242")
                                    .with_label(callee_span, "not a generic function"),
                                );
                                for arg in arg_ids {
                                    self.check_expr(arg, None);
                                }
                                return TyId::ERROR;
                            }
                            return self.check_indirect_call(call_id, callee, callee_span, arg_ids);
                        }
                        if !matches!(
                            self.pkg.lookup_or_eval_const(pkg, sym, None),
                            ConstLookup::NotFound
                        ) {
                            if explicit_type_args.is_some() {
                                let name = self.pkg.interner.resolve(sym);
                                self.pkg.diagnostics.push(
                                    Diagnostic::error(format!(
                                        "cannot pass type arguments to constant `{name}`"
                                    ))
                                    .with_code("E0242")
                                    .with_label(callee_span, "not a generic function"),
                                );
                                for arg in arg_ids {
                                    self.check_expr(arg, None);
                                }
                                return TyId::ERROR;
                            }
                            return self.check_indirect_call(call_id, callee, callee_span, arg_ids);
                        }
                        if let Some(dst_ty) =
                            self.resolve_call_conv_target(pkg, sym, callee_span, explicit_type_args)
                        {
                            return self.check_conversion_to_ty(
                                call_id, dst_ty, None, call_span, &arg_ids,
                            );
                        }
                        let name = self.pkg.interner.resolve(sym);
                        self.pkg.diagnostics.push(
                            Diagnostic::error(format!(
                                "cannot find function `{name}` in this scope"
                            ))
                            .with_code("E0205")
                            .with_label(callee_span, "not found in this scope"),
                        );
                        for arg in arg_ids {
                            self.check_expr(arg, None);
                        }
                        return TyId::ERROR;
                    }
                }
            }
            ExprKind::Field {
                base,
                field,
                field_span,
            } => {
                if let ExprKind::Ident(pkg_alias) = self.pkg.ast.expr_kind(base)
                    && !self.has_value_binding(pkg_alias, self.pkg.ast.expr_context(base))
                    && !self.has_type_param(pkg_alias)
                    && let Some(target_pkg) = self
                        .pkg
                        .lookup_import(self.pkg.ast.expr_span(base).file, pkg_alias)
                {
                    self.pkg.expr_resolutions[base.index()] = Some(Resolution::Package(target_pkg));
                    match self.pkg.func_by_name.get(&(target_pkg, field)).copied() {
                        Some(fid) => {
                            if self.reject_macro_extern_access(fid, field_span) {
                                for arg in arg_ids {
                                    self.check_expr(arg, None);
                                }
                                return TyId::ERROR;
                            }
                            self.pkg
                                .check_exported(pkg, target_pkg, field, field_span, "function");
                            self.pkg.expr_resolutions[base_callee.index()] =
                                Some(Resolution::Func(fid));
                            fid
                        }
                        None => {
                            if let Some(&gid) = self.pkg.global_by_name.get(&(target_pkg, field)) {
                                if let Some(targs) = explicit_type_args {
                                    if self.reject_macro_global_access(gid, field_span) {
                                        for arg in arg_ids {
                                            self.check_expr(arg, None);
                                        }
                                        return TyId::ERROR;
                                    }
                                    self.pkg.demand_item(MacroItemKey::Global(gid));
                                    self.pkg.check_exported(
                                        pkg,
                                        target_pkg,
                                        field,
                                        field_span,
                                        "global variable",
                                    );
                                    self.pkg.expr_resolutions[base_callee.index()] =
                                        Some(Resolution::Global(gid));
                                    let gty = self.pkg.resolve_global_ty(gid);
                                    self.pkg.expr_types[base_callee.index()] = gty;
                                    self.touched_exprs.push(base_callee);
                                    if let Some(elem_ty) =
                                        self.try_check_generic_inst_as_index(callee, gty, targs)
                                    {
                                        self.pkg.expr_types[callee.index()] = elem_ty;
                                        self.touched_exprs.push(callee);
                                        return self.check_indirect_call_with_ty(
                                            call_id,
                                            elem_ty,
                                            callee_span,
                                            arg_ids,
                                        );
                                    }
                                    if self.resolve_ty(gty) == TyId::ERROR && targs.len() == 1 {
                                        self.recover_error_generic_inst_as_index(callee, targs);
                                        self.pkg.expr_types[callee.index()] = TyId::ERROR;
                                        for arg in arg_ids {
                                            self.check_expr(arg, None);
                                        }
                                        return TyId::ERROR;
                                    }
                                    let name = self.pkg.interner.resolve(field);
                                    self.pkg.diagnostics.push(
                                        Diagnostic::error(format!(
                                            "cannot pass type arguments to global variable `{name}`"
                                        ))
                                        .with_code("E0242")
                                        .with_label(field_span, "not a generic function"),
                                    );
                                    for arg in arg_ids {
                                        self.check_expr(arg, None);
                                    }
                                    return TyId::ERROR;
                                }
                                return self.check_indirect_call(
                                    call_id,
                                    callee,
                                    callee_span,
                                    arg_ids,
                                );
                            }
                            if let Some(dst_ty) = self.resolve_call_conv_target(
                                target_pkg,
                                field,
                                field_span,
                                explicit_type_args,
                            ) {
                                return self.check_conversion_to_ty(
                                    call_id, dst_ty, None, call_span, &arg_ids,
                                );
                            }
                            let ps = self.pkg.pkg_name_str(target_pkg).to_owned();
                            let name = self.pkg.interner.resolve(field);
                            self.pkg.diagnostics.push(
                                Diagnostic::error(format!(
                                    "function `{name}` not found in package `{ps}`"
                                ))
                                .with_code("E0205")
                                .with_label(field_span, format!("not found in package `{ps}`")),
                            );
                            for arg in arg_ids {
                                self.check_expr(arg, None);
                            }
                            return TyId::ERROR;
                        }
                    }
                } else if explicit_type_args.is_none()
                    && self.is_index_type_arg_expr(base_callee, true)
                {
                    let dst_ty = self.resolve_expr_as_type_arg(base_callee);
                    let dst_ty = self.finalize_expr_conv_ty(dst_ty, callee_span);
                    return self.check_conversion_to_ty(call_id, dst_ty, None, call_span, &arg_ids);
                } else {
                    return self.check_indirect_call(call_id, callee, callee_span, arg_ids);
                }
            }
            ExprKind::Error => {
                for arg in arg_ids {
                    self.check_expr(arg, None);
                }
                return TyId::ERROR;
            }
            ExprKind::SelfType => {
                if let Some(targs) = explicit_type_args {
                    self.pkg.diagnostics.push(
                        Diagnostic::error("`Self` does not take type arguments")
                            .with_code("E0242")
                            .with_label(
                                callee_span,
                                format!("expected 0 type arguments, found {}", targs.len()),
                            ),
                    );
                    for arg in arg_ids {
                        self.check_expr(arg, None);
                    }
                    return TyId::ERROR;
                }
                let Some(dst_ty) = self.func.owner_ty else {
                    self.pkg.diagnostics.push(
                        Diagnostic::error(
                            "`Self` is only valid inside `interface` or `impl` blocks",
                        )
                        .with_code("E0202")
                        .with_label(callee_span, "`Self` not in scope here"),
                    );
                    for arg in arg_ids {
                        self.check_expr(arg, None);
                    }
                    return TyId::ERROR;
                };
                return self.check_conversion_to_ty(call_id, dst_ty, None, call_span, &arg_ids);
            }
            ExprKind::Unary {
                op: UnaryOp::Deref, ..
            } if explicit_type_args.is_none() => {
                // Disambiguate `(*int)(p)`, `((*int))(p)`, `(*(int))(p)`, `(*(*int))(pp)`,
                // `(*MyStruct)(p)`, `(**MyStruct)(p)`, `(*pkg.MyStruct)(p)`, `(*Box[int])(p)`,
                // `(*Box[A])(p)`, `(*Option[A])(p)`, `(*Result[A, B])(p)`, `(*Alias[A])(p)`,
                // `(*dep.Box[dep.A])(p)`, `(*T)(p)`, `(*T.Item)(p)`, and `(*Box[int].Assoc)(p)`
                // pointer type conversions from runtime deref-calls `(*fn_ptr)(x)` /
                // shadowed `(*int)(x)` / `(*arr[int])(x)` / `(*s.Arr[int])(x)` /
                // `(*dep.GlobalArr[int])(x)` / `(*Option[A])(x)`.
                // Note: `parse_paren_or_tuple` strips non-tuple parentheses without emitting a
                // `Paren` AST node, so `(*(int))(p)` / `((*(int)))(p)` / `(*(*int))(pp)` all
                // arrive as nested `UnaryOp::Deref` chains counted cleanly by `deref_depth`.
                let mut inner = base_callee;
                let mut deref_depth = 0usize;
                while let ExprKind::Unary {
                    op: UnaryOp::Deref,
                    operand,
                } = self.pkg.ast.expr_kind(inner)
                {
                    deref_depth += 1;
                    inner = operand;
                }
                let conv_target = if let ExprKind::Index { base, index } =
                    self.pkg.ast.expr_kind(inner)
                    && !self.is_pkg_const_ident(base)
                    && self.is_generic_type_receiver(base)
                    && self.is_index_type_arg_expr(index, true)
                {
                    let inner_span = self.pkg.ast.expr_span(inner);
                    let ty = self.resolve_expr_as_type_arg(inner);
                    Some(self.finalize_expr_conv_ty(ty, inner_span))
                } else if let ExprKind::Index { base, index } = self.pkg.ast.expr_kind(inner)
                    && self.is_index_type_arg_expr(index, true)
                    && (matches!(self.pkg.ast.expr_kind(base), ExprKind::SelfType)
                        || matches!(
                            self.extract_type_receiver(base),
                            Some(TypeReceiver::TypeParam { .. })
                        ))
                {
                    let msg = if matches!(self.pkg.ast.expr_kind(base), ExprKind::SelfType) {
                        "`Self` does not take type arguments".to_owned()
                    } else if let Some(TypeReceiver::TypeParam { name, .. }) =
                        self.extract_type_receiver(base)
                    {
                        let ts = self.pkg.interner.resolve(name);
                        format!("type parameter `{ts}` does not take type arguments")
                    } else {
                        "`Self` does not take type arguments".to_owned()
                    };
                    self.pkg.diagnostics.push(
                        Diagnostic::error(msg).with_code("E0242").with_label(
                            self.pkg.ast.expr_span(inner),
                            "expected 0 type arguments, found 1",
                        ),
                    );
                    Some(TyId::ERROR)
                } else {
                    let (inner_base, inner_targs) = match self.pkg.ast.expr_kind(inner) {
                        ExprKind::GenericInst { base, args } => (base, Some(args)),
                        _ => (inner, None),
                    };
                    match self.pkg.ast.expr_kind(inner_base) {
                        ExprKind::Ident(sym)
                            if !self
                                .has_value_binding(sym, self.pkg.ast.expr_context(inner_base)) =>
                        {
                            if let Some(tp) = self.func.type_params.iter().find(|p| p.name == sym) {
                                if let Some(targs) = inner_targs {
                                    let name = self.pkg.interner.resolve(sym);
                                    self.pkg.diagnostics.push(
                                        Diagnostic::error(format!(
                                            "type parameter `{name}` does not take type arguments"
                                        ))
                                        .with_code("E0242")
                                        .with_label(
                                            self.pkg.ast.expr_span(inner),
                                            format!(
                                                "expected 0 type arguments, found {}",
                                                targs.len()
                                            ),
                                        ),
                                    );
                                    Some(TyId::ERROR)
                                } else {
                                    Some(self.pkg.types.param(tp.index, tp.name))
                                }
                            } else if !self.pkg.global_by_name.contains_key(&(pkg, sym))
                                && !self.pkg.func_by_name.contains_key(&(pkg, sym))
                                && matches!(
                                    self.pkg.lookup_or_eval_const(pkg, sym, None),
                                    ConstLookup::NotFound
                                )
                            {
                                if let Some(target) = self.resolve_call_conv_target(
                                    pkg,
                                    sym,
                                    self.pkg.ast.expr_span(inner_base),
                                    inner_targs,
                                ) {
                                    Some(target)
                                } else if inner_targs.is_none() {
                                    match self.pkg.interner.resolve(sym) {
                                        "bool" => Some(TyId::BOOL),
                                        "string" => Some(TyId::STRING),
                                        "int" => Some(TyId::INT),
                                        "uint" => Some(TyId::UINT),
                                        "i8" => Some(TyId::I8),
                                        "i16" => Some(TyId::I16),
                                        "i32" | "rune" => Some(TyId::I32),
                                        "i64" => Some(TyId::I64),
                                        "u8" | "byte" => Some(TyId::U8),
                                        "u16" => Some(TyId::U16),
                                        "u32" => Some(TyId::U32),
                                        "u64" => Some(TyId::U64),
                                        "f32" => Some(TyId::F32),
                                        "f64" => Some(TyId::F64),
                                        "Ast" if self.pkg.macro_mode => Some(TyId::AST),
                                        _ => None,
                                    }
                                } else {
                                    None
                                }
                            } else {
                                None
                            }
                        }
                        ExprKind::Field {
                            base,
                            field,
                            field_span,
                        } => {
                            if let ExprKind::Ident(pkg_alias) = self.pkg.ast.expr_kind(base)
                                && !self
                                    .has_value_binding(pkg_alias, self.pkg.ast.expr_context(base))
                                && !self.has_type_param(pkg_alias)
                                && let Some(target_pkg) = self
                                    .pkg
                                    .lookup_import(self.pkg.ast.expr_span(base).file, pkg_alias)
                            {
                                self.pkg.expr_resolutions[base.index()] =
                                    Some(Resolution::Package(target_pkg));
                                self.resolve_call_conv_target(
                                    target_pkg,
                                    field,
                                    field_span,
                                    inner_targs,
                                )
                            } else if inner_targs.is_none()
                                && self.is_index_type_arg_expr(inner_base, true)
                            {
                                let inner_span = self.pkg.ast.expr_span(inner_base);
                                let ty = self.resolve_expr_as_type_arg(inner_base);
                                Some(self.finalize_expr_conv_ty(ty, inner_span))
                            } else {
                                None
                            }
                        }
                        _ => None,
                    }
                };
                if let Some(mut dst_ty) = conv_target {
                    if dst_ty != TyId::ERROR {
                        for _ in 0..deref_depth {
                            dst_ty = self.pkg.types.ptr(dst_ty);
                        }
                    }
                    return self.check_conversion_to_ty(call_id, dst_ty, None, call_span, &arg_ids);
                }
                return self.check_indirect_call(call_id, callee, callee_span, arg_ids);
            }
            ExprKind::Index { base, index }
                if explicit_type_args.is_none()
                    && !self.is_pkg_const_ident(base)
                    && self.is_generic_type_receiver(base)
                    && self.is_index_type_arg_expr(index, true) =>
            {
                let dst_ty = self.resolve_expr_as_type_arg(base_callee);
                let dst_ty = self.finalize_expr_conv_ty(dst_ty, callee_span);
                return self.check_conversion_to_ty(call_id, dst_ty, None, call_span, &arg_ids);
            }
            ExprKind::Index { base, index }
                if explicit_type_args.is_none()
                    && self.is_index_type_arg_expr(index, true)
                    && (matches!(self.pkg.ast.expr_kind(base), ExprKind::SelfType)
                        || matches!(
                            self.extract_type_receiver(base),
                            Some(TypeReceiver::TypeParam { .. })
                        )) =>
            {
                let msg = if matches!(self.pkg.ast.expr_kind(base), ExprKind::SelfType) {
                    "`Self` does not take type arguments".to_owned()
                } else if let Some(TypeReceiver::TypeParam { name, .. }) =
                    self.extract_type_receiver(base)
                {
                    let ts = self.pkg.interner.resolve(name);
                    format!("type parameter `{ts}` does not take type arguments")
                } else {
                    "`Self` does not take type arguments".to_owned()
                };
                self.pkg.diagnostics.push(
                    Diagnostic::error(msg)
                        .with_code("E0242")
                        .with_label(callee_span, "expected 0 type arguments, found 1"),
                );
                for arg in arg_ids {
                    self.check_expr(arg, None);
                }
                return TyId::ERROR;
            }
            _ => {
                return self.check_indirect_call(call_id, callee, callee_span, arg_ids);
            }
        };

        self.pkg.demand_item(MacroItemKey::Func(func_id));
        let target = self.pkg.functions[func_id.index()].clone();
        let fn_name = self.pkg.interner.resolve(target.name).to_owned();
        let call_type_args = self.resolve_explicit_or_inferred_type_args(
            &target.type_params,
            explicit_type_args,
            call_span,
            &format!("function `{fn_name}`"),
        );

        self.pkg.expr_resolutions[call_id.index()] = Some(Resolution::Func(func_id));
        self.pkg.expr_call_type_args[call_id.index()] = call_type_args.clone();
        self.check_call_args_instantiated(call_id, &target, &call_type_args, arg_ids, expected)
    }

    fn check_indirect_call(
        &mut self,
        call_id: ExprId,
        callee: ExprId,
        callee_span: Span,
        arg_ids: Vec<ExprId>,
    ) -> TyId {
        let callee_ty = self.check_expr(callee, None);
        self.check_indirect_call_with_ty(call_id, callee_ty, callee_span, arg_ids)
    }

    fn check_indirect_call_with_ty(
        &mut self,
        call_id: ExprId,
        callee_ty: TyId,
        callee_span: Span,
        arg_ids: Vec<ExprId>,
    ) -> TyId {
        let callee_ty = self.resolve_ty(callee_ty);
        if callee_ty == TyId::ERROR {
            for arg in arg_ids {
                self.check_expr(arg, None);
            }
            return TyId::ERROR;
        }
        let callee_p = self.peel_ty(callee_ty);
        let TyKind::Func {
            params,
            ret,
            variadic,
        } = self.pkg.types.kind(callee_p).clone()
        else {
            let s = self.pkg.ty_name(callee_ty);
            self.pkg.diagnostics.push(
                Diagnostic::error(format!("expression of type `{s}` is not callable"))
                    .with_code("E0214")
                    .with_label(callee_span, "expected a function value `fn(...)`"),
            );
            for arg in arg_ids {
                self.check_expr(arg, None);
            }
            return TyId::ERROR;
        };
        let variadic_elem = if variadic {
            params.last().map(|&p| {
                let rp = self.resolve_ty(p);
                match *self.pkg.types.kind(rp) {
                    TyKind::Slice(elem) => elem,
                    _ => TyId::ERROR,
                }
            })
        } else {
            None
        };
        let param_tuples: Vec<(Symbol, TyId, Span)> = params
            .into_iter()
            .map(|t| (self.pkg.underscore_sym, t, callee_span))
            .collect();
        self.check_raw_call_args(
            call_id,
            None,
            callee_span,
            &param_tuples,
            variadic_elem,
            ret,
            arg_ids,
        )
    }

    fn check_call_args_instantiated(
        &mut self,
        call_id: ExprId,
        target: &FuncSig,
        type_args: &[TyId],
        arg_ids: Vec<ExprId>,
        expected_ret: Option<TyId>,
    ) -> TyId {
        let call_span = self.pkg.ast.expr_span(call_id);
        let sub_params: Vec<(Symbol, TyId, Span)> = target
            .params
            .iter()
            .map(|&(pn, pty, ps)| {
                let sub = if type_args.is_empty() {
                    pty
                } else {
                    self.sub_ty_checked(pty, type_args, call_span)
                };
                (pn, sub, ps)
            })
            .collect();
        let sub_variadic_elem = target.variadic_elem.map(|ve| {
            if type_args.is_empty() {
                ve
            } else {
                self.sub_ty_checked(ve, type_args, call_span)
            }
        });
        let sub_ret = if type_args.is_empty() {
            target.return_ty
        } else {
            self.sub_ty_checked(target.return_ty, type_args, call_span)
        };

        let ret = self.check_raw_call_args(
            call_id,
            Some(target.name),
            target.name_span,
            &sub_params,
            sub_variadic_elem,
            sub_ret,
            arg_ids,
        );
        let ret = self.resolve_ty(ret);
        if let Some(exp) = expected_ret {
            let exp_r = self.resolve_ty(exp);
            if !self.pkg.types.is_interface(exp_r) {
                let _ = self.unify(exp_r, ret);
            }
        }
        self.resolve_ty(ret)
    }

    #[allow(clippy::too_many_arguments)]
    fn check_raw_call_args(
        &mut self,
        call_id: ExprId,
        fn_sym: Option<Symbol>,
        fn_span: Span,
        params: &[(Symbol, TyId, Span)],
        variadic_elem: Option<TyId>,
        return_ty: TyId,
        arg_ids: Vec<ExprId>,
    ) -> TyId {
        let call_span = self.pkg.ast.expr_span(call_id);
        let mut spread_positions: Vec<(usize, ExprId, ExprId)> = Vec::new();
        for (i, &aid) in arg_ids.iter().enumerate() {
            if let ExprKind::Spread(inner) = self.pkg.ast.expr_kind(aid) {
                spread_positions.push((i, aid, inner));
            }
        }

        let Some(raw_elem_ty) = variadic_elem else {
            if !spread_positions.is_empty() {
                for &(_, spread_eid, inner_eid) in &spread_positions {
                    let spread_span = self.pkg.ast.expr_span(spread_eid);
                    let msg = match fn_sym {
                        Some(sym) => format!(
                            "cannot use `...` spread with non-variadic function `{}`",
                            self.pkg.interner.resolve(sym)
                        ),
                        None => "cannot use `...` spread with non-variadic function".to_owned(),
                    };
                    let mut diag = Diagnostic::error(msg)
                        .with_code("E0299")
                        .with_label(spread_span, "callee is not variadic");
                    if fn_sym.is_some() {
                        diag = diag.with_secondary_label(fn_span, "function defined here");
                    }
                    self.pkg.diagnostics.push(diag);
                    let _ = self.check_expr(inner_eid, None);
                    self.pkg.expr_types[spread_eid.index()] = TyId::ERROR;
                    self.touched_exprs.push(spread_eid);
                }
                for &a in &arg_ids {
                    if !matches!(self.pkg.ast.expr_kind(a), ExprKind::Spread(_)) {
                        let _ = self.check_expr(a, None);
                    }
                }
                return self.resolve_ty(return_ty);
            }

            if arg_ids.len() != params.len() {
                let msg = match fn_sym {
                    Some(sym) => format!(
                        "function `{}` expects {} argument(s), found {}",
                        self.pkg.interner.resolve(sym),
                        params.len(),
                        arg_ids.len()
                    ),
                    None => format!(
                        "function expects {} argument(s), found {}",
                        params.len(),
                        arg_ids.len()
                    ),
                };
                let mut diag = Diagnostic::error(msg)
                    .with_code("E0215")
                    .with_label(call_span, format!("expected {} argument(s)", params.len()));
                if fn_sym.is_some() {
                    diag = diag.with_secondary_label(fn_span, "function defined here");
                }
                self.pkg.diagnostics.push(diag);
            }

            for (i, arg_id) in arg_ids.into_iter().enumerate() {
                let expected = params.get(i).map(|(_, ty, _)| self.resolve_ty(*ty));
                let actual = self.check_expr(arg_id, expected);
                if let Some(exp) = expected
                    && let Err((exp, got)) = self.check_assignable(arg_id, exp, actual)
                {
                    let arg_span = self.pkg.ast.expr_span(arg_id);
                    let param_span = params[i].2;
                    let exp_s = self.pkg.ty_name(exp);
                    let got_s = self.pkg.ty_name(got);
                    let mut diag = Diagnostic::error(format!(
                        "mismatched argument type: expected `{exp_s}`, found `{got_s}`"
                    ))
                    .with_code("E0206")
                    .with_label(arg_span, format!("expected `{exp_s}`, found `{got_s}`"));
                    if fn_sym.is_some() {
                        diag = diag.with_secondary_label(
                            param_span,
                            format!("parameter expects `{exp_s}`"),
                        );
                    }
                    self.pkg.diagnostics.push(diag);
                }
            }

            return self.resolve_ty(return_ty);
        };

        // Variadic callee handling.
        let fixed_count = params.len().saturating_sub(1);
        let slice_param_ty = params.last().map(|p| p.1).unwrap_or(TyId::ERROR);
        let var_param_span = params.last().map(|p| p.2).unwrap_or(fn_span);

        let check_arg_unwrap = |this: &mut Self, aid: ExprId| {
            if let ExprKind::Spread(inner) = this.pkg.ast.expr_kind(aid) {
                let _ = this.check_expr(inner, None);
                this.pkg.expr_types[aid.index()] = TyId::ERROR;
                this.touched_exprs.push(aid);
            } else {
                let _ = this.check_expr(aid, None);
            }
        };

        // Subcase A: non-final or multiple spreads.
        if spread_positions.len() > 1
            || spread_positions
                .first()
                .is_some_and(|&(i, _, _)| i + 1 != arg_ids.len())
        {
            for &(i, spread_eid, _) in &spread_positions {
                if i + 1 != arg_ids.len() || spread_positions.len() > 1 {
                    let spread_span = self.pkg.ast.expr_span(spread_eid);
                    self.pkg.diagnostics.push(
                        Diagnostic::error("spread `...` can only be used on the final argument")
                            .with_code("E0299")
                            .with_label(
                                spread_span,
                                if spread_positions.len() > 1 {
                                    "multiple `...` spreads in one call"
                                } else {
                                    "spread argument must be last"
                                },
                            ),
                    );
                }
            }
            for &aid in &arg_ids {
                check_arg_unwrap(self, aid);
            }
            return self.resolve_ty(return_ty);
        }

        // Subcase B: single spread at final position.
        if let Some(&(_, spread_eid, inner_eid)) = spread_positions.first() {
            if arg_ids.len() < fixed_count + 1 {
                let msg = match fn_sym {
                    Some(sym) => format!(
                        "function `{}` expects at least {fixed_count} argument(s) before variadic spread, found {}",
                        self.pkg.interner.resolve(sym),
                        arg_ids.len().saturating_sub(1)
                    ),
                    None => format!(
                        "function expects at least {fixed_count} argument(s) before variadic spread, found {}",
                        arg_ids.len().saturating_sub(1)
                    ),
                };
                let mut diag = Diagnostic::error(msg).with_code("E0215").with_label(
                    call_span,
                    format!("expected at least {fixed_count} fixed argument(s)"),
                );
                if fn_sym.is_some() {
                    diag = diag.with_secondary_label(fn_span, "function defined here");
                }
                self.pkg.diagnostics.push(diag);
                for &aid in &arg_ids {
                    check_arg_unwrap(self, aid);
                }
            } else if arg_ids.len() > fixed_count + 1 {
                let spread_span = self.pkg.ast.expr_span(spread_eid);
                let mut diag = Diagnostic::error(
                    "cannot pass both individual arguments and `...` spread to variadic parameter",
                )
                .with_code("E0299")
                .with_label(spread_span, "unexpected `...` after variadic arguments");
                if fn_sym.is_some() {
                    diag = diag
                        .with_secondary_label(var_param_span, "variadic parameter defined here");
                }
                self.pkg.diagnostics.push(diag);
                for &aid in &arg_ids {
                    check_arg_unwrap(self, aid);
                }
            } else {
                for (i, &arg_id) in arg_ids[..fixed_count].iter().enumerate() {
                    let expected = self.resolve_ty(params[i].1);
                    let actual = self.check_expr(arg_id, Some(expected));
                    if let Err((exp, got)) = self.check_assignable(arg_id, expected, actual) {
                        let arg_span = self.pkg.ast.expr_span(arg_id);
                        let param_span = params[i].2;
                        let exp_s = self.pkg.ty_name(exp);
                        let got_s = self.pkg.ty_name(got);
                        let mut diag = Diagnostic::error(format!(
                            "mismatched argument type: expected `{exp_s}`, found `{got_s}`"
                        ))
                        .with_code("E0206")
                        .with_label(arg_span, format!("expected `{exp_s}`, found `{got_s}`"));
                        if fn_sym.is_some() {
                            diag = diag.with_secondary_label(
                                param_span,
                                format!("parameter expects `{exp_s}`"),
                            );
                        }
                        self.pkg.diagnostics.push(diag);
                    }
                }
                let expected_slice = self.resolve_ty(slice_param_ty);
                let actual_inner = self.check_expr(inner_eid, Some(expected_slice));
                let actual_inner = self.resolve_ty(actual_inner);
                self.pkg.expr_types[spread_eid.index()] = actual_inner;
                self.touched_exprs.push(spread_eid);
                if actual_inner != TyId::ERROR
                    && !matches!(
                        self.pkg.types.kind(actual_inner),
                        TyKind::Slice(_) | TyKind::TypeVar(_)
                    )
                {
                    let inner_span = self.pkg.ast.expr_span(inner_eid);
                    let got_s = self.pkg.ty_name(actual_inner);
                    self.pkg.diagnostics.push(
                        Diagnostic::error(format!(
                            "cannot use `...` with non-slice type `{got_s}`"
                        ))
                        .with_code("E0299")
                        .with_label(inner_span, format!("expected a slice, found `{got_s}`")),
                    );
                } else if let Err((exp, got)) = self.unify(expected_slice, actual_inner) {
                    let inner_span = self.pkg.ast.expr_span(inner_eid);
                    let exp_s = self.pkg.ty_name(exp);
                    let got_s = self.pkg.ty_name(got);
                    let mut diag = Diagnostic::error(format!(
                        "mismatched variadic spread type: expected `{exp_s}`, found `{got_s}`"
                    ))
                    .with_code("E0206")
                    .with_label(inner_span, format!("expected `{exp_s}`, found `{got_s}`"));
                    if fn_sym.is_some() {
                        diag = diag.with_secondary_label(
                            var_param_span,
                            format!("variadic parameter expects `{exp_s}`"),
                        );
                    }
                    self.pkg.diagnostics.push(diag);
                }
                let resolved_elem = self.resolve_ty(raw_elem_ty);
                self.pkg.expr_variadic_calls[call_id.index()] = Some(VariadicCallInfo {
                    fixed_arg_count: fixed_count as u32,
                    elem_ty: resolved_elem,
                    is_spread: true,
                });
            }
            return self.resolve_ty(return_ty);
        }

        // Subcase C: no spreads (0, 1, or K trailing variadic arguments).
        if arg_ids.len() < fixed_count {
            let msg = match fn_sym {
                Some(sym) => format!(
                    "function `{}` expects at least {fixed_count} argument(s), found {}",
                    self.pkg.interner.resolve(sym),
                    arg_ids.len()
                ),
                None => format!(
                    "function expects at least {fixed_count} argument(s), found {}",
                    arg_ids.len()
                ),
            };
            let mut diag = Diagnostic::error(msg).with_code("E0215").with_label(
                call_span,
                format!("expected at least {fixed_count} argument(s)"),
            );
            if fn_sym.is_some() {
                diag = diag.with_secondary_label(fn_span, "function defined here");
            }
            self.pkg.diagnostics.push(diag);
            for (i, arg_id) in arg_ids.into_iter().enumerate() {
                let expected = params.get(i).map(|(_, ty, _)| self.resolve_ty(*ty));
                let _ = self.check_expr(arg_id, expected);
            }
        } else {
            for (i, &arg_id) in arg_ids[..fixed_count].iter().enumerate() {
                let expected = self.resolve_ty(params[i].1);
                let actual = self.check_expr(arg_id, Some(expected));
                if let Err((exp, got)) = self.check_assignable(arg_id, expected, actual) {
                    let arg_span = self.pkg.ast.expr_span(arg_id);
                    let param_span = params[i].2;
                    let exp_s = self.pkg.ty_name(exp);
                    let got_s = self.pkg.ty_name(got);
                    let mut diag = Diagnostic::error(format!(
                        "mismatched argument type: expected `{exp_s}`, found `{got_s}`"
                    ))
                    .with_code("E0206")
                    .with_label(arg_span, format!("expected `{exp_s}`, found `{got_s}`"));
                    if fn_sym.is_some() {
                        diag = diag.with_secondary_label(
                            param_span,
                            format!("parameter expects `{exp_s}`"),
                        );
                    }
                    self.pkg.diagnostics.push(diag);
                }
            }
            for &arg_id in &arg_ids[fixed_count..] {
                let exp_elem = self.resolve_ty(raw_elem_ty);
                let actual = self.check_expr(arg_id, Some(exp_elem));
                if let Err((exp, got)) = self.check_assignable(arg_id, exp_elem, actual) {
                    let arg_span = self.pkg.ast.expr_span(arg_id);
                    let exp_s = self.pkg.ty_name(exp);
                    let got_s = self.pkg.ty_name(got);
                    let mut diag = Diagnostic::error(format!(
                        "mismatched variadic argument type: expected `{exp_s}`, found `{got_s}`"
                    ))
                    .with_code("E0206")
                    .with_label(arg_span, format!("expected `{exp_s}`, found `{got_s}`"));
                    if fn_sym.is_some() {
                        diag = diag.with_secondary_label(
                            var_param_span,
                            format!("variadic parameter expects `{exp_s}`"),
                        );
                    }
                    self.pkg.diagnostics.push(diag);
                }
            }
            let resolved_elem = self.resolve_ty(raw_elem_ty);
            self.pkg.expr_variadic_calls[call_id.index()] = Some(VariadicCallInfo {
                fixed_arg_count: fixed_count as u32,
                elem_ty: resolved_elem,
                is_spread: false,
            });
        }

        self.resolve_ty(return_ty)
    }

    fn try_check_std_fmt_call(
        &mut self,
        call_id: ExprId,
        fmt_pkg: PkgId,
        kind: FmtCallKind,
        arg_ids: &[ExprId],
        call_span: Span,
    ) -> Option<TyId> {
        let stringer_iface = self
            .pkg
            .interfaces
            .iter()
            .find(|iface| {
                iface.pkg == fmt_pkg && self.pkg.interner.resolve(iface.name) == "Stringer"
            })
            .map(|iface| iface.id);

        let value_args: &[ExprId] = match kind {
            FmtCallKind::Print | FmtCallKind::Println => arg_ids,
            FmtCallKind::Sprintf => {
                if arg_ids.is_empty() {
                    self.pkg.diagnostics.push(
                        Diagnostic::error("`fmt.Sprintf` requires a format string argument")
                            .with_code("E0215")
                            .with_label(call_span, "expected at least 1 argument"),
                    );
                    return Some(TyId::ERROR);
                }
                let fmt_ty = self.check_expr(arg_ids[0], Some(TyId::STRING));
                if let Err((exp, got)) = self.unify(TyId::STRING, fmt_ty) {
                    let aspan = self.pkg.ast.expr_span(arg_ids[0]);
                    let exp_s = self.pkg.ty_name(exp);
                    let got_s = self.pkg.ty_name(got);
                    self.pkg.diagnostics.push(
                        Diagnostic::error(format!(
                            "`fmt.Sprintf` format must be `{exp_s}`, found `{got_s}`"
                        ))
                        .with_code("E0206")
                        .with_label(aspan, format!("expected `{exp_s}`, found `{got_s}`")),
                    );
                }
                &arg_ids[1..]
            }
        };

        let mut checked_tys = Vec::with_capacity(value_args.len());
        for &aid in value_args {
            let mut ty = self.check_expr(aid, None);
            ty = self.resolve_ty(ty);
            if let TyKind::IntVar(v) = *self.pkg.types.kind(ty) {
                let def = self.int_var_defaults[v as usize];
                let _ = self.unify(ty, def);
                ty = def;
            } else if matches!(self.pkg.types.kind(ty), TyKind::FloatVar(_)) {
                let _ = self.unify(ty, TyId::F64);
                ty = TyId::F64;
            }
            checked_tys.push(ty);
        }

        // Fast-path: single `string` to `fmt.Print`/`fmt.Println` or `(string, []string)` to
        // `fmt.Sprintf` maps directly to the normal `std/fmt` function (also enabling `defer`/`go`).
        let direct_fn_name = match kind {
            FmtCallKind::Print if checked_tys.len() == 1 && checked_tys[0] == TyId::STRING => {
                Some("Print")
            }
            FmtCallKind::Println if checked_tys.len() == 1 && checked_tys[0] == TyId::STRING => {
                Some("Println")
            }
            FmtCallKind::Sprintf
                if checked_tys.len() == 1
                    && matches!(
                        self.pkg.types.kind(checked_tys[0]),
                        TyKind::Slice(elem) if *elem == TyId::STRING
                    ) =>
            {
                Some("Sprintf")
            }
            _ => None,
        };
        if let Some(fname) = direct_fn_name
            && let Some(fid) = self
                .pkg
                .functions
                .iter()
                .find(|f| f.pkg == fmt_pkg && self.pkg.interner.resolve(f.name) == fname)
                .map(|f| f.id)
        {
            self.pkg.demand_item(MacroItemKey::Func(fid));
            self.pkg.expr_method_calls[call_id.index()] = Some(MethodCallInfo {
                dispatch: MethodDispatch::Direct(fid),
                receiver_mode: ReceiverMode::Static,
            });
            return Some(if kind == FmtCallKind::Sprintf {
                TyId::STRING
            } else {
                TyId::UNIT
            });
        }

        let mut arg_convs = Vec::with_capacity(value_args.len());
        for (&aid, &ty) in value_args.iter().zip(checked_tys.iter()) {
            let conv = if ty == TyId::ERROR || ty == TyId::STRING {
                FmtArgConv::String
            } else if ty == TyId::BOOL {
                FmtArgConv::Bool
            } else if self.pkg.types.is_signed_int(ty) {
                FmtArgConv::SignedInt
            } else if self.pkg.types.is_unsigned_int(ty) {
                FmtArgConv::UnsignedInt
            } else if self.pkg.types.is_float(ty) {
                FmtArgConv::Float
            } else if let Some(siid) = stringer_iface {
                let (base_ty, was_ptr) = match self.pkg.types.pointee(ty) {
                    Some(inner) => (inner, true),
                    None => (ty, false),
                };
                if let TyKind::Interface(iid) = *self.pkg.types.kind(base_ty)
                    && self.pkg.interface_extends(iid, siid)
                {
                    self.pkg.demand_item(MacroItemKey::Interface(iid));
                    self.pkg.demand_item(MacroItemKey::Interface(siid));
                    FmtArgConv::StringerDynamic {
                        src_interface: iid,
                        interface: siid,
                        super_slot: self.pkg.super_vtable_slot(iid, siid),
                        receiver_mode: if was_ptr {
                            ReceiverMode::AutoDeref
                        } else {
                            ReceiverMode::PassDirect
                        },
                    }
                } else if let Some(imatch) =
                    self.pkg
                        .find_interface_impl(base_ty, siid, &self.func.type_params)
                {
                    match imatch {
                        ImplMatch::Impl { impl_id, type_args } => {
                            self.pkg.demand_item(MacroItemKey::Impl(impl_id));
                            let imp = &self.pkg.impls[impl_id.index()];
                            let fid_opt = imp.method_funcs.first().copied();
                            let is_default =
                                imp.method_is_default.first().copied().unwrap_or(false);
                            let expected_name = self.pkg.interfaces[siid.index()]
                                .methods
                                .first()
                                .map(|m| m.name);
                            if let (Some(fid), Some(expected_name)) = (fid_opt, expected_name)
                                && fid.index() < self.pkg.functions.len()
                                && self.pkg.functions[fid.index()].name == expected_name
                                && (is_default
                                    || self.pkg.functions[fid.index()].impl_id == Some(impl_id))
                            {
                                self.pkg.demand_item(MacroItemKey::Func(fid));
                                self.used_impl_proofs.push((base_ty, siid));
                                let recv_kind = self.pkg.functions[fid.index()].receiver;
                                let receiver_mode = match (was_ptr, recv_kind) {
                                    (true, ReceiverKind::Value(_)) => ReceiverMode::AutoDeref,
                                    (false, ReceiverKind::Ptr(_)) => ReceiverMode::AutoAddrOf,
                                    _ => ReceiverMode::PassDirect,
                                };
                                FmtArgConv::StringerDirect {
                                    func: fid,
                                    type_args,
                                    receiver_mode,
                                }
                            } else {
                                FmtArgConv::String
                            }
                        }
                        ImplMatch::ParamBound => {
                            self.pkg.demand_item(MacroItemKey::Interface(siid));
                            FmtArgConv::StringerBound {
                                param_ty: base_ty,
                                interface: siid,
                                receiver_mode: if was_ptr {
                                    ReceiverMode::AutoDeref
                                } else {
                                    ReceiverMode::PassDirect
                                },
                            }
                        }
                    }
                } else {
                    // For nominal newtypes without a custom `fmt.Stringer` impl, fall back to
                    // formatting their underlying primitive/string (matching Go).
                    let peeled = self.peel_ty(ty);
                    if peeled != ty && peeled == TyId::STRING {
                        FmtArgConv::String
                    } else if peeled != ty && peeled == TyId::BOOL {
                        FmtArgConv::Bool
                    } else if peeled != ty && self.pkg.types.is_signed_int(peeled) {
                        FmtArgConv::SignedInt
                    } else if peeled != ty && self.pkg.types.is_unsigned_int(peeled) {
                        FmtArgConv::UnsignedInt
                    } else if peeled != ty && self.pkg.types.is_float(peeled) {
                        FmtArgConv::Float
                    } else {
                        let ts = self.pkg.ty_name(ty);
                        let aspan = self.pkg.ast.expr_span(aid);
                        self.pkg.diagnostics.push(
                            Diagnostic::error(format!(
                                "cannot format value of type `{ts}`: does not implement `fmt.Stringer`"
                            ))
                            .with_code("E0293")
                            .with_label(aspan, "expected a primitive, `string`, or `fmt.Stringer`")
                            .with_help(
                                "implement `impl fmt.Stringer for ...` with `fn String(self) string`",
                            ),
                        );
                        FmtArgConv::String
                    }
                }
            } else {
                FmtArgConv::String
            };
            arg_convs.push(conv);
        }

        self.pkg.expr_fmt_calls[call_id.index()] = Some(FmtCallInfo { kind, arg_convs });
        Some(if kind == FmtCallKind::Sprintf {
            TyId::STRING
        } else {
            TyId::UNIT
        })
    }

    fn resolve_call_conv_target(
        &mut self,
        target_pkg: PkgId,
        sym: Symbol,
        span: Span,
        explicit_type_args: Option<IdxRange<TypeId>>,
    ) -> Option<TyId> {
        if let Some(owner) = self.pkg.type_by_name.get(&(target_pkg, sym)).copied() {
            self.pkg
                .check_exported(self.cur_pkg(), target_pkg, sym, span, "type");
            let name = self.pkg.interner.resolve(sym).to_owned();
            return Some(match owner {
                OwnerType::Newtype(nid) => {
                    self.pkg.demand_item(MacroItemKey::Newtype(nid));
                    let tparams = self.pkg.newtypes[nid.index()].type_params.clone();
                    let args = self.resolve_explicit_or_inferred_type_args(
                        &tparams,
                        explicit_type_args,
                        span,
                        &format!("type `{name}`"),
                    );
                    if args.contains(&TyId::ERROR) {
                        TyId::ERROR
                    } else {
                        self.pkg.types.newtype_ty(nid, args)
                    }
                }
                OwnerType::Struct(sid) => {
                    self.pkg.demand_item(MacroItemKey::Struct(sid));
                    let tparams = self.pkg.structs[sid.index()].type_params.clone();
                    let args = self.resolve_explicit_or_inferred_type_args(
                        &tparams,
                        explicit_type_args,
                        span,
                        &format!("struct `{name}`"),
                    );
                    if args.contains(&TyId::ERROR) {
                        TyId::ERROR
                    } else {
                        self.pkg.types.struct_ty(sid, args)
                    }
                }
                OwnerType::Enum(eid) => {
                    self.pkg.demand_item(MacroItemKey::Enum(eid));
                    let tparams = self.pkg.enums[eid.index()].type_params.clone();
                    let args = self.resolve_explicit_or_inferred_type_args(
                        &tparams,
                        explicit_type_args,
                        span,
                        &format!("enum `{name}`"),
                    );
                    if args.contains(&TyId::ERROR) {
                        TyId::ERROR
                    } else {
                        self.pkg.types.enum_ty(eid, args)
                    }
                }
            });
        }
        if let Some(&aid) = self.pkg.alias_by_name.get(&(target_pkg, sym)) {
            self.pkg
                .check_exported(self.cur_pkg(), target_pkg, sym, span, "type alias");
            self.pkg.demand_item(MacroItemKey::TypeAlias(aid));
            let alias_def = self.pkg.type_aliases[aid.index()].clone();
            let aname = self.pkg.interner.resolve(alias_def.name).to_owned();
            let args = self.resolve_explicit_or_inferred_type_args(
                &alias_def.type_params,
                explicit_type_args,
                span,
                &format!("type alias `{aname}`"),
            );
            if args.contains(&TyId::ERROR) {
                return Some(TyId::ERROR);
            }
            self.replay_alias_bound_proofs(aid, &args, span);
            let expanded = if args.is_empty() {
                alias_def.target
            } else {
                let sub = self.sub_ty_checked(alias_def.target, &args, span);
                let mut expanded_arrays = Vec::new();
                collect_arrays_in_ty(&self.pkg.types, sub, &mut expanded_arrays);
                for arr_ty in expanded_arrays {
                    self.body_array_checks
                        .push((self.pkg.active_macro_item, arr_ty, span));
                }
                sub
            };
            if let Some(bad_iid) = iface::find_non_object_safe_iface_in_ty(
                &self.pkg.types,
                expanded,
                &self.pkg.interfaces,
            ) {
                let other = self
                    .pkg
                    .interner
                    .resolve(self.pkg.interfaces[bad_iid.index()].name);
                let reason = self.pkg.interfaces[bad_iid.index()]
                    .object_safety_reason
                    .as_deref()
                    .unwrap_or("interface is not object-safe");
                self.pkg.diagnostics.push(
                    Diagnostic::error(format!(
                        "interface `{other}` cannot be used as a dynamic value type"
                    ))
                    .with_code("E0255")
                    .with_label(span, reason)
                    .with_help(format!(
                        "use a generic type parameter `[T {other}]` for static dispatch instead"
                    )),
                );
                return Some(TyId::ERROR);
            }
            return Some(expanded);
        }
        if let Some(&iid) = self.pkg.interface_by_name.get(&(target_pkg, sym)) {
            self.pkg
                .check_exported(self.cur_pkg(), target_pkg, sym, span, "interface");
            self.pkg.demand_item(MacroItemKey::Interface(iid));
            if explicit_type_args.is_some() {
                let s = self.pkg.interner.resolve(sym);
                self.pkg.diagnostics.push(
                    Diagnostic::error(format!("interface `{s}` does not take type arguments"))
                        .with_code("E0242")
                        .with_label(span, "unexpected type arguments"),
                );
                return Some(TyId::ERROR);
            }
            if !self.pkg.interfaces[iid.index()].object_safe {
                let other = self.pkg.interner.resolve(sym);
                let reason = self.pkg.interfaces[iid.index()]
                    .object_safety_reason
                    .as_deref()
                    .unwrap_or("interface is not object-safe");
                self.pkg.diagnostics.push(
                    Diagnostic::error(format!(
                        "interface `{other}` cannot be used as a dynamic value type"
                    ))
                    .with_code("E0255")
                    .with_label(span, reason)
                    .with_help(format!(
                        "use a generic type parameter `[T {other}]` for static dispatch instead"
                    )),
                );
                return Some(TyId::ERROR);
            }
            return Some(self.pkg.types.interface_ty(iid));
        }
        // Builtin generic types `Option[T](x)` and `Result[T, E](x)` (only unqualified in current pkg).
        if target_pkg == self.cur_pkg() {
            match self.pkg.interner.resolve(sym) {
                "Option" => {
                    let scope = self.fn_type_scope();
                    let arg_ty = if let Some(args) = explicit_type_args {
                        let list: Vec<TypeId> = self.pkg.ast.type_slice(args).to_vec();
                        if list.len() != 1 {
                            self.pkg.diagnostics.push(
                                Diagnostic::error(format!(
                                    "`Option` expects 1 type argument, found {}",
                                    list.len()
                                ))
                                .with_code("E0242")
                                .with_label(span, "expected 1 type argument"),
                            );
                            return Some(TyId::ERROR);
                        }
                        self.pkg.resolve_type(list[0], &scope)
                    } else {
                        self.fresh_type_var(span)
                    };
                    if arg_ty == TyId::ERROR {
                        return Some(TyId::ERROR);
                    }
                    return Some(self.pkg.types.option_ty(arg_ty));
                }
                "Result" => {
                    let scope = self.fn_type_scope();
                    let (ok_ty, err_ty) = if let Some(args) = explicit_type_args {
                        let list: Vec<TypeId> = self.pkg.ast.type_slice(args).to_vec();
                        if list.len() != 2 {
                            self.pkg.diagnostics.push(
                                Diagnostic::error(format!(
                                    "`Result` expects 2 type arguments, found {}",
                                    list.len()
                                ))
                                .with_code("E0242")
                                .with_label(span, "expected 2 type arguments"),
                            );
                            return Some(TyId::ERROR);
                        }
                        (
                            self.pkg.resolve_type(list[0], &scope),
                            self.pkg.resolve_type(list[1], &scope),
                        )
                    } else {
                        (self.fresh_type_var(span), self.fresh_type_var(span))
                    };
                    if ok_ty == TyId::ERROR || err_ty == TyId::ERROR {
                        return Some(TyId::ERROR);
                    }
                    return Some(self.pkg.types.result_ty(ok_ty, err_ty));
                }
                _ => {}
            }
        }
        None
    }

    fn finalize_expr_conv_ty(&mut self, ty: TyId, span: Span) -> TyId {
        if ty == TyId::ERROR {
            return TyId::ERROR;
        }
        let mut arrays = Vec::new();
        collect_arrays_in_ty(&self.pkg.types, ty, &mut arrays);
        for arr_ty in arrays {
            self.body_array_checks
                .push((self.pkg.active_macro_item, arr_ty, span));
        }
        if let Some(bad_iid) =
            iface::find_non_object_safe_iface_in_ty(&self.pkg.types, ty, &self.pkg.interfaces)
        {
            let other = self
                .pkg
                .interner
                .resolve(self.pkg.interfaces[bad_iid.index()].name);
            let reason = self.pkg.interfaces[bad_iid.index()]
                .object_safety_reason
                .as_deref()
                .unwrap_or("interface is not object-safe");
            self.pkg.diagnostics.push(
                Diagnostic::error(format!(
                    "interface `{other}` cannot be used as a dynamic value type"
                ))
                .with_code("E0255")
                .with_label(span, reason)
                .with_help(format!(
                    "use a generic type parameter `[T {other}]` for static dispatch instead"
                )),
            );
            return TyId::ERROR;
        }
        ty
    }

    fn check_conversion_to_ty(
        &mut self,
        call_id: ExprId,
        dst_ty: TyId,
        explicit_dst_name: Option<&str>,
        call_span: Span,
        arg_ids: &[ExprId],
    ) -> TyId {
        if arg_ids.len() != 1 {
            if dst_ty != TyId::ERROR {
                let dst_s = explicit_dst_name
                    .map(str::to_owned)
                    .unwrap_or_else(|| self.pkg.ty_name(dst_ty));
                self.pkg.diagnostics.push(
                    Diagnostic::error(format!(
                        "conversion `{dst_s}(...)` expects 1 argument, found {}",
                        arg_ids.len()
                    ))
                    .with_code("E0288")
                    .with_label(call_span, format!("expected `{dst_s}(x)`")),
                );
            }
            for &a in arg_ids {
                self.check_expr(a, None);
            }
            return TyId::ERROR;
        }

        let src_ty = self.check_expr(arg_ids[0], None);
        let src_ty = self.resolve_ty(src_ty);
        let dst_ty = self.resolve_ty(dst_ty);
        if dst_ty == TyId::ERROR || src_ty == TyId::ERROR {
            return TyId::ERROR;
        }

        let src_u = self.peel_ty(src_ty);
        let dst_u = self.peel_ty(dst_ty);

        // Rule 1: Identical types or identical underlying types (covers `UserId(x)`, `int(u)`,
        // `OtherId(u)`, `Boxed[int](xs)`, `[]int(b)`, `Point(mp)`, `[4]int(ma)`, `bool(flag)`).
        if src_ty == dst_ty || src_u == dst_u {
            self.pkg.expr_builtins[call_id.index()] = Some(BuiltinCall::IdentityCast(dst_ty));
            return dst_ty;
        }
        // Unify non-numeric composite underlying types (resolves `MyPtr(&target)` where `target`
        // is `{integer}`, `MyTuple((12, "ok"))`, `MyOpt(Some(21))`, and generic `Boxed([]int{1})`
        // without forcing numeric `IntVar(rune)` to narrow under Rule 2).
        if !(self.pkg.types.is_numeric(src_u) && self.pkg.types.is_numeric(dst_u))
            && self.unify(dst_u, src_u).is_ok()
        {
            let resolved_dst = self.resolve_ty(dst_ty);
            self.pkg.expr_builtins[call_id.index()] = Some(BuiltinCall::IdentityCast(resolved_dst));
            return resolved_dst;
        }

        // Rule 2: Numeric conversion between any two numeric (or numeric-newtype) types.
        if self.pkg.types.is_numeric(src_u) && self.pkg.types.is_numeric(dst_u) {
            self.pkg.expr_builtins[call_id.index()] = Some(BuiltinCall::Cast(dst_ty));
            return dst_ty;
        }

        // Rule 2.5: Explicit pointer conversions for C FFI interoperability:
        // - Pointer-to-pointer: `(*u8)(&s)`, `(*i32)(raw_ptr)`, `(**u8)(p)`
        // - Integer <-> pointer: `(*u8)(0)` (null pointer), `uint(ptr)` (null check / address)
        let src_is_ptr = matches!(self.pkg.types.kind(src_u), TyKind::Ptr(_));
        let dst_is_ptr = matches!(self.pkg.types.kind(dst_u), TyKind::Ptr(_));
        if (src_is_ptr && dst_is_ptr)
            || (src_is_ptr && self.pkg.types.is_integer(dst_u))
            || (self.pkg.types.is_integer(src_u) && dst_is_ptr)
        {
            self.pkg.expr_builtins[call_id.index()] = Some(BuiltinCall::Cast(dst_ty));
            return dst_ty;
        }

        // Rule 3: String / `[]byte` / `[]rune` / integer-rune conversions (peeling newtypes).
        if dst_u == TyId::STRING {
            let bc = match *self.pkg.types.kind(src_u) {
                TyKind::Slice(elem) if elem == TyId::U8 => Some(BuiltinCall::BytesToStr),
                TyKind::Slice(elem) if elem == TyId::I32 => Some(BuiltinCall::RunesToStr),
                _ if self.pkg.types.is_integer(src_u) => Some(BuiltinCall::RuneToStr),
                _ => None,
            };
            if let Some(bc) = bc {
                self.pkg.expr_builtins[call_id.index()] = Some(bc);
                return dst_ty;
            }
        }
        if src_u == TyId::STRING
            && let TyKind::Slice(elem) = *self.pkg.types.kind(dst_u)
        {
            if elem == TyId::U8 {
                self.pkg.expr_builtins[call_id.index()] = Some(BuiltinCall::StrToBytes);
                return dst_ty;
            }
            if elem == TyId::I32 {
                self.pkg.expr_builtins[call_id.index()] = Some(BuiltinCall::StrToRunes);
                return dst_ty;
            }
        }

        // Rule 3.5: Explicit conversion into an object-safe interface value (`Reader(rw)`,
        // `Reader(file)`, `Reader(&file)`), reusing `check_assignable` for boxing or O(1) upcasting.
        if matches!(self.pkg.types.kind(dst_ty), TyKind::Interface(_))
            && self.check_assignable(arg_ids[0], dst_ty, src_ty).is_ok()
        {
            self.pkg.expr_builtins[call_id.index()] = Some(BuiltinCall::IdentityCast(dst_ty));
            return dst_ty;
        }

        // Rule 4: Unsupported conversion — preserve clear, context-specific diagnostic hints.
        let got_s = self.pkg.ty_name(src_ty);
        let dst_s = explicit_dst_name
            .map(str::to_owned)
            .unwrap_or_else(|| self.pkg.ty_name(dst_ty));
        let label = if dst_ty == TyId::STRING {
            "expected `[]byte`, `[]rune`, an integer/`rune`, or `string`".to_owned()
        } else if let TyKind::Slice(elem) = *self.pkg.types.kind(dst_ty) {
            if src_ty == TyId::STRING {
                "only `[]byte` and `[]rune` can be converted from `string`".to_owned()
            } else if elem == TyId::U8 || elem == TyId::I32 {
                format!("expected `string` or `{dst_s}`")
            } else {
                format!("expected `{dst_s}`")
            }
        } else if matches!(self.pkg.types.kind(dst_u), TyKind::Ptr(_)) {
            "expected a pointer `*T` or integer".to_owned()
        } else if self.pkg.types.is_numeric(dst_ty) {
            "expected a numeric expression".to_owned()
        } else {
            "unsupported type conversion".to_owned()
        };
        self.pkg.diagnostics.push(
            Diagnostic::error(format!("cannot convert `{got_s}` to `{dst_s}`"))
                .with_code("E0288")
                .with_label(self.pkg.ast.expr_span(arg_ids[0]), label),
        );
        TyId::ERROR
    }

    fn check_type_conv(&mut self, id: ExprId, ty_id: TypeId, args: IdxRange<ExprId>) -> TyId {
        let span = self.pkg.ast.expr_span(id);
        let scope = self.fn_type_scope();
        let dst_ty = self.pkg.resolve_type(ty_id, &scope);
        let arg_ids: Vec<ExprId> = self.pkg.ast.expr_slice(args).to_vec();
        self.check_conversion_to_ty(id, dst_ty, None, span, &arg_ids)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum AssocTypeLookup {
    Accessible,
    Inaccessible,
    NotFound,
}

#[derive(Clone, Copy)]
enum BuiltinGenericRecv {
    Option,
    Result,
}

enum TypeReceiver {
    Nominal {
        owner: OwnerType,
        explicit_args: Option<IdxRange<TypeId>>,
        explicit_index_arg: Option<ExprId>,
        span: Span,
    },
    Alias {
        alias_id: TypeAliasId,
        explicit_args: Option<IdxRange<TypeId>>,
        explicit_index_arg: Option<ExprId>,
        span: Span,
    },
    TypeParam {
        index: u32,
        name: Symbol,
    },
    SelfType {
        ty: TyId,
    },
    Primitive {
        ty: TyId,
    },
    BuiltinGeneric {
        kind: BuiltinGenericRecv,
        explicit_args: Option<IdxRange<TypeId>>,
        explicit_index_arg: Option<ExprId>,
        span: Span,
    },
    AssocExpr {
        expr: ExprId,
    },
}
