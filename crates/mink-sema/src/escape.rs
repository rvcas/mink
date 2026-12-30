//! Intra-procedural + parameter-summary escape analysis for Mink locals.
//!
//! Classifies each local variable into:
//! - [`Storage::Register`] — scalar local whose address is never taken
//! - [`Storage::Stack`] — aggregate or address-taken local that does not escape its frame
//! - [`Storage::Heap`] — local whose address may outlive the frame (allocated via `mink_rt_alloc`)

use std::collections::{HashMap, HashSet};

use mink_ast::{Ast, ExprId, ExprKind, PatternId, StmtId, StmtKind, UnaryOp};
use mink_types::{LocalId, Storage, TyId, TyKind};

use crate::{
    BuiltinCall, CaptureSource, FmtArgConv, FmtCallKind, FuncSig, LocalInfo, MethodDispatch,
    ReceiverMode, Resolution, ResolvedPattern, TypedPackage,
};

/// Runs escape analysis across all functions in `typed` and fills `local.storage`
/// for every local variable.
pub fn analyze_escapes(ast: &Ast, typed: &mut TypedPackage) {
    analyze_escapes_filtered(ast, typed, None);
}

/// Runs escape analysis over either all functions (`checked_funcs == None`) or
/// strictly the subset marked `true` in `checked_funcs` (used by macro JIT mode
/// where unreachable runtime function bodies are not checked).
pub(crate) fn analyze_escapes_filtered(
    ast: &Ast,
    typed: &mut TypedPackage,
    checked_funcs: Option<&[bool]>,
) {
    compute_by_val_captures(ast, typed, checked_funcs);

    let fn_count = typed.functions.len();
    let mut param_escapes: Vec<Vec<bool>> = typed
        .functions
        .iter()
        .map(|f| {
            if f.is_extern() {
                vec![true; f.total_param_count()]
            } else {
                vec![false; f.total_param_count()]
            }
        })
        .collect();
    let mut param_returns: Vec<Vec<bool>> = typed
        .functions
        .iter()
        .map(|f| vec![false; f.total_param_count()])
        .collect();

    let mut ptr_cache: HashMap<TyId, bool> = HashMap::new();
    let initial_ty_len = typed.types.len();
    let is_array_ty: Vec<bool> = (0..initial_ty_len)
        .map(|i| {
            let peeled = typed
                .types
                .peel_newtypes(TyId(i as u32), &typed.newtypes, &typed.impls);
            matches!(typed.types.kind(peeled), TyKind::Array(_, _))
        })
        .collect();

    loop {
        let mut changed = false;
        for f_idx in 0..fn_count {
            if checked_funcs.is_some_and(|cf| !cf.get(f_idx).copied().unwrap_or(false)) {
                continue;
            }
            let sig = &typed.functions[f_idx];
            if sig.body.is_none() {
                continue;
            }
            let locals = &typed.func_locals[f_idx];
            let analysis = analyze_fn(
                ast,
                typed,
                sig,
                locals,
                &param_escapes,
                &param_returns,
                &is_array_ty,
                &mut ptr_cache,
            );
            let p_count = sig.total_param_count();
            for p in 0..p_count {
                if analysis.escaped[p] && !param_escapes[f_idx][p] {
                    param_escapes[f_idx][p] = true;
                    changed = true;
                }
                if analysis.returned[p] && !param_returns[f_idx][p] {
                    param_returns[f_idx][p] = true;
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }

    for f_idx in 0..fn_count {
        if checked_funcs.is_some_and(|cf| !cf.get(f_idx).copied().unwrap_or(false)) {
            continue;
        }
        let sig = &typed.functions[f_idx];
        if sig.body.is_none() {
            continue;
        }
        let analysis = analyze_fn(
            ast,
            typed,
            sig,
            &typed.func_locals[f_idx],
            &param_escapes,
            &param_returns,
            &is_array_ty,
            &mut ptr_cache,
        );
        for (l_idx, local) in typed.func_locals[f_idx].iter_mut().enumerate() {
            let is_agg = typed
                .types
                .is_aggregate_resolved(local.ty, &typed.newtypes, &typed.impls);
            let outlives_frame = analysis.escaped[l_idx] || analysis.returned[l_idx];
            local.addr_taken = analysis.addr_taken[l_idx];
            if analysis.addr_taken[l_idx] && outlives_frame {
                local.storage = Storage::Heap;
            } else if is_agg || analysis.addr_taken[l_idx] {
                local.storage = Storage::Stack;
            } else {
                local.storage = Storage::Register;
            }
        }
    }
}

struct FnEscapeResult {
    addr_taken: Vec<bool>,
    escaped: Vec<bool>,
    returned: Vec<bool>,
}

fn propagate_flags(points_to: &[Vec<usize>], flags: &mut [bool]) {
    let mut worklist: Vec<usize> = (0..flags.len()).filter(|&i| flags[i]).collect();
    while let Some(u) = worklist.pop() {
        for &src in &points_to[u] {
            if !flags[src] {
                flags[src] = true;
                worklist.push(src);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn analyze_fn(
    ast: &Ast,
    typed: &TypedPackage,
    sig: &FuncSig,
    locals: &[LocalInfo],
    param_escapes: &[Vec<bool>],
    param_returns: &[Vec<bool>],
    is_array_ty: &[bool],
    ptr_cache: &mut HashMap<TyId, bool>,
) -> FnEscapeResult {
    let n = locals.len();
    let mut addr_taken = vec![false; n];
    let mut points_to: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut escaped = vec![false; n];
    let mut returned = vec![false; n];

    let mut ctx = FnEscapeCtx {
        ast,
        typed,
        param_escapes,
        param_returns,
        is_array_ty,
        ptr_cache,
        addr_taken: &mut addr_taken,
        points_to: &mut points_to,
        escaped: &mut escaped,
        returned: &mut returned,
    };
    if let Some(body) = sig.body {
        ctx.walk_stmt(body);
    }

    propagate_flags(&points_to, &mut escaped);
    propagate_flags(&points_to, &mut returned);

    FnEscapeResult {
        addr_taken,
        escaped,
        returned,
    }
}

struct FnEscapeCtx<'a> {
    ast: &'a Ast,
    typed: &'a TypedPackage,
    param_escapes: &'a [Vec<bool>],
    param_returns: &'a [Vec<bool>],
    is_array_ty: &'a [bool],
    ptr_cache: &'a mut HashMap<TyId, bool>,
    addr_taken: &'a mut [bool],
    points_to: &'a mut [Vec<usize>],
    escaped: &'a mut [bool],
    returned: &'a mut [bool],
}

impl<'a> FnEscapeCtx<'a> {
    fn walk_stmt(&mut self, id: StmtId) {
        match self.ast.stmt_kind(id) {
            StmtKind::Block(range) => {
                for &s in self.ast.stmt_slice(range) {
                    self.walk_stmt(s);
                }
            }
            StmtKind::ShortVarDecl { init, .. } => {
                let srcs = self.walk_expr(init);
                if let Some(dst) = self.typed.stmt_locals[id.index()] {
                    self.points_to[dst.index()].extend(srcs);
                }
            }
            StmtKind::MultiShortVarDecl { values, .. } => {
                let inits = self.ast.expr_slice(values);
                let locals = self.typed.stmt_multi_locals[id.index()].as_deref();
                if inits.len() == 1 {
                    let srcs = self.walk_expr(inits[0]);
                    for b in locals.unwrap_or(&[]).iter().flatten() {
                        self.points_to[b.local.index()].extend_from_slice(&srcs);
                    }
                } else {
                    for (i, &init_expr) in inits.iter().enumerate() {
                        let srcs = self.walk_expr(init_expr);
                        if let Some(Some(b)) = locals.and_then(|ls| ls.get(i)) {
                            self.points_to[b.local.index()].extend(srcs);
                        }
                    }
                }
            }
            StmtKind::VarDecl { init, .. } => {
                if let Some(init_expr) = init {
                    let srcs = self.walk_expr(init_expr);
                    if let Some(dst) = self.typed.stmt_locals[id.index()] {
                        self.points_to[dst.index()].extend(srcs);
                    }
                }
            }
            StmtKind::Const { .. } => {}
            StmtKind::Assign { target, value } => {
                let srcs = self.walk_expr(value);
                self.assign_srcs_to_target(target, &srcs);
            }
            StmtKind::MultiAssign { targets, values } => {
                let target_slice = self.ast.expr_slice(targets);
                let value_slice = self.ast.expr_slice(values);
                if value_slice.len() == 1 {
                    let srcs = self.walk_expr(value_slice[0]);
                    for &t in target_slice {
                        self.assign_srcs_to_target(t, &srcs);
                    }
                } else {
                    for (i, &v) in value_slice.iter().enumerate() {
                        let srcs = self.walk_expr(v);
                        if let Some(&t) = target_slice.get(i) {
                            self.assign_srcs_to_target(t, &srcs);
                        }
                    }
                    for &t in target_slice.iter().skip(value_slice.len()) {
                        self.assign_srcs_to_target(t, &[]);
                    }
                }
            }
            StmtKind::CompoundAssign { target, value, .. } => {
                let _ = self.walk_expr(target);
                let _ = self.walk_expr(value);
            }
            StmtKind::Expr(expr) | StmtKind::Defer { expr } => {
                let _ = self.walk_expr(expr);
            }
            StmtKind::If {
                cond,
                then_block,
                else_branch,
            } => {
                let _ = self.walk_expr(cond);
                self.walk_stmt(then_block);
                if let Some(eb) = else_branch {
                    self.walk_stmt(eb);
                }
            }
            StmtKind::Match { scrutinee, arms } => {
                let srcs = self.walk_expr(scrutinee);
                for &aid in self.ast.match_arm_slice(arms) {
                    let pat = self.ast.match_arms.pattern()[aid.index()];
                    self.bind_pattern_sources(pat, &srcs);
                    if let Some(guard) = self.ast.match_arms.guard()[aid.index()] {
                        let _ = self.walk_expr(guard);
                    }
                    let body = self.ast.match_arms.body()[aid.index()];
                    self.walk_stmt(body);
                }
            }
            StmtKind::For {
                init,
                cond,
                post,
                body,
            } => {
                if let Some(i) = init {
                    self.walk_stmt(i);
                }
                if let Some(c) = cond {
                    let _ = self.walk_expr(c);
                }
                self.walk_stmt(body);
                if let Some(p) = post {
                    self.walk_stmt(p);
                }
            }
            StmtKind::ForRange { iter, body, .. } => {
                let srcs = self.walk_expr(iter);
                if let Some((idx_lid, val_lid)) = self.typed.stmt_for_range_locals[id.index()] {
                    if let Some(lid) = val_lid {
                        self.points_to[lid.index()].extend(srcs.iter().copied());
                    } else if let Some(lid) = idx_lid {
                        self.points_to[lid.index()].extend(srcs);
                    }
                }
                self.walk_stmt(body);
            }
            StmtKind::Go { expr } => {
                // Every pointer argument or receiver passed to a spawned goroutine escapes
                // the spawning function's stack frame because the goroutine may outlive it.
                match self.ast.expr_kind(expr) {
                    ExprKind::Call { callee, args } => {
                        let _ = self.walk_expr(callee);
                        for &arg in self.ast.expr_slice(args) {
                            for s in self.walk_expr(arg) {
                                self.escaped[s] = true;
                            }
                        }
                    }
                    ExprKind::MethodCall { receiver, args, .. } => {
                        let mut rsrcs = self.walk_expr(receiver);
                        if matches!(
                            self.typed.expr_method_calls[expr.index()].map(|m| m.receiver_mode),
                            Some(ReceiverMode::AutoAddrOf)
                        ) {
                            rsrcs.extend(self.place_backing_srcs(receiver));
                        }
                        for s in rsrcs {
                            self.escaped[s] = true;
                        }
                        for &arg in self.ast.expr_slice(args) {
                            for s in self.walk_expr(arg) {
                                self.escaped[s] = true;
                            }
                        }
                    }
                    _ => {
                        for s in self.walk_expr(expr) {
                            self.escaped[s] = true;
                        }
                    }
                }
            }
            StmtKind::Send { chan, value } => {
                let _ = self.walk_expr(chan);
                for s in self.walk_expr(value) {
                    self.escaped[s] = true;
                }
            }
            StmtKind::Select { arms } => {
                for &aid in self.ast.select_arm_slice(arms) {
                    match self.ast.select_arms.kind()[aid.index()] {
                        mink_ast::SelectArmKind::Recv { chan, .. } => {
                            let _ = self.walk_expr(chan);
                        }
                        mink_ast::SelectArmKind::Send { chan, value } => {
                            let _ = self.walk_expr(chan);
                            for s in self.walk_expr(value) {
                                self.escaped[s] = true;
                            }
                        }
                        mink_ast::SelectArmKind::Default => {}
                    }
                    let body = self.ast.select_arms.body()[aid.index()];
                    self.walk_stmt(body);
                }
            }
            StmtKind::Labeled { body, .. } => self.walk_stmt(body),
            StmtKind::Return(expr) => {
                if let Some(e) = expr {
                    let srcs = self.walk_expr(e);
                    for s in srcs {
                        self.returned[s] = true;
                    }
                }
            }
            StmtKind::Break(_)
            | StmtKind::Continue(_)
            | StmtKind::MacroCall { .. }
            | StmtKind::Error => {}
        }
    }

    fn assign_srcs_to_target(&mut self, target: ExprId, srcs: &[usize]) {
        if matches!(self.ast.expr_kind(target), ExprKind::Ident(_))
            && self.typed.expr_resolutions[target.index()].is_none()
        {
            return;
        }
        if let Some(dst_local) = self.direct_local(target) {
            self.points_to[dst_local.index()].extend_from_slice(srcs);
        } else {
            let _ = self.walk_expr(target);
            if self.place_escapes_rhs(target) {
                for &s in srcs {
                    self.escaped[s] = true;
                }
            } else if let Some(base_local) = self.root_local(target) {
                self.points_to[base_local.index()].extend_from_slice(srcs);
            }
        }
    }

    fn bind_pattern_sources(&mut self, pat_id: PatternId, srcs: &[usize]) {
        let Some(res) = self.typed.pattern_resolutions[pat_id.index()].as_ref() else {
            return;
        };
        match res {
            ResolvedPattern::Binding(lid) => {
                self.points_to[lid.index()].extend_from_slice(srcs);
            }
            ResolvedPattern::Variant { sub_patterns, .. }
            | ResolvedPattern::Tuple(sub_patterns) => {
                for &sub in sub_patterns {
                    self.bind_pattern_sources(sub, srcs);
                }
            }
            ResolvedPattern::Struct { fields, .. } => {
                for &(_, sub) in fields {
                    self.bind_pattern_sources(sub, srcs);
                }
            }
            ResolvedPattern::Or { alts, .. } => {
                // Escape analysis runs only when `!diagnostics.has_errors()`, so all
                // alternatives bind the exact same canonical `LocalId`s.
                if let Some(&first) = alts.first() {
                    self.bind_pattern_sources(first, srcs);
                }
            }
            ResolvedPattern::Wildcard
            | ResolvedPattern::IntLit(_)
            | ResolvedPattern::BoolLit(_)
            | ResolvedPattern::StrLit(_)
            | ResolvedPattern::Range { .. } => {}
        }
    }

    fn walk_expr(&mut self, id: ExprId) -> Vec<usize> {
        let ty = self.typed.expr_types[id.index()];
        let has_iface_coercion = self.typed.expr_interface_coercions[id.index()].is_some();
        let can_hold_ptr = has_iface_coercion || self.ty_can_hold_ptr(ty);

        let srcs = match self.ast.expr_kind(id) {
            ExprKind::IntLit(_)
            | ExprKind::FloatLit(_)
            | ExprKind::BoolLit(_)
            | ExprKind::RuneLit(_)
            | ExprKind::StrLit(_)
            | ExprKind::SelfType
            | ExprKind::Error => Vec::new(),
            ExprKind::GenericInst { base, .. } => self.walk_expr(base),
            ExprKind::Ident(_) | ExprKind::SelfValue => {
                if let Some(Resolution::Local(lid)) = self.typed.expr_resolutions[id.index()] {
                    vec![lid.index()]
                } else {
                    Vec::new()
                }
            }
            ExprKind::Unary {
                op: UnaryOp::AddrOf,
                operand,
            } => {
                let mut srcs = self.walk_expr(operand);
                srcs.extend(self.place_backing_srcs(operand));
                srcs
            }
            ExprKind::Unary { operand, .. } => self.walk_expr(operand),
            ExprKind::Try(inner) => {
                let srcs = self.walk_expr(inner);
                if self.typed.expr_try[id.index()].is_some_and(|t| !t.is_option) {
                    for &s in &srcs {
                        self.returned[s] = true;
                    }
                }
                srcs
            }
            ExprKind::Spread(inner) => self.walk_expr(inner),
            ExprKind::Binary { lhs, rhs, .. } => {
                let _ = self.walk_expr(lhs);
                let _ = self.walk_expr(rhs);
                Vec::new()
            }
            ExprKind::Field { base, .. } | ExprKind::TupleIndex { base, .. } => {
                self.walk_expr(base)
            }
            ExprKind::SliceLit { elems, .. } => {
                // Elements placed into a heap-backed slice escape.
                for &e in self.ast.expr_slice(elems) {
                    for s in self.walk_expr(e) {
                        self.escaped[s] = true;
                    }
                }
                Vec::new()
            }
            ExprKind::ArrayLit { elems, .. } => {
                let mut out = Vec::new();
                for &e in self.ast.expr_slice(elems) {
                    out.extend(self.walk_expr(e));
                }
                out
            }
            ExprKind::ArrayRepeat { value, .. } => self.walk_expr(value),
            ExprKind::MapLit { entries, .. } => {
                for &eid in self.ast.map_entry_slice(entries) {
                    let k = self.ast.map_entries.key()[eid.index()];
                    let v = self.ast.map_entries.value()[eid.index()];
                    for s in self.walk_expr(k) {
                        self.escaped[s] = true;
                    }
                    for s in self.walk_expr(v) {
                        self.escaped[s] = true;
                    }
                }
                Vec::new()
            }
            ExprKind::Make { cap, .. } => {
                if let Some(c) = cap {
                    let _ = self.walk_expr(c);
                }
                Vec::new()
            }
            ExprKind::Index { base, index } => {
                let srcs = self.walk_expr(base);
                let _ = self.walk_expr(index);
                srcs
            }
            ExprKind::Slice { base, low, high } => {
                let mut srcs = self.walk_expr(base);
                let base_ty = self.typed.expr_types[base.index()];
                if self.is_array_ty(base_ty) {
                    srcs.extend(self.place_backing_srcs(base));
                }
                if let Some(lo) = low {
                    let _ = self.walk_expr(lo);
                }
                if let Some(hi) = high {
                    let _ = self.walk_expr(hi);
                }
                srcs
            }
            ExprKind::Tuple(elems) => {
                let mut out = Vec::new();
                for &e in self.ast.expr_slice(elems) {
                    out.extend(self.walk_expr(e));
                }
                out
            }
            ExprKind::StructLit { fields, .. } => {
                let mut out = Vec::new();
                for &fid in self.ast.field_init_slice(fields) {
                    let val = self.ast.field_inits.value()[fid.index()];
                    out.extend(self.walk_expr(val));
                }
                out
            }
            ExprKind::Call { callee, args } => {
                let _ = self.walk_expr(callee);
                if self.typed.expr_enum_inits[id.index()].is_some() {
                    let mut out = Vec::new();
                    for &arg in self.ast.expr_slice(args) {
                        out.extend(self.walk_expr(arg));
                    }
                    out
                } else if let Some(builtin) = self.typed.expr_builtins[id.index()] {
                    match builtin {
                        BuiltinCall::Append => {
                            let arg_slice = self.ast.expr_slice(args);
                            if let Some((&first, rest)) = arg_slice.split_first() {
                                let slice_srcs = self.walk_expr(first);
                                for &elem in rest {
                                    for s in self.walk_expr(elem) {
                                        self.escaped[s] = true;
                                    }
                                }
                                slice_srcs
                            } else {
                                Vec::new()
                            }
                        }
                        BuiltinCall::IdentityCast(_) => {
                            let arg_slice = self.ast.expr_slice(args);
                            if arg_slice.len() == 1 {
                                self.walk_expr(arg_slice[0])
                            } else {
                                for &arg in arg_slice {
                                    let _ = self.walk_expr(arg);
                                }
                                Vec::new()
                            }
                        }
                        BuiltinCall::Cast(dst_ty) => {
                            let arg_slice = self.ast.expr_slice(args);
                            if arg_slice.len() == 1 {
                                let srcs = self.walk_expr(arg_slice[0]);
                                if self.ty_can_hold_ptr(dst_ty) {
                                    srcs
                                } else {
                                    for s in srcs {
                                        self.escaped[s] = true;
                                    }
                                    Vec::new()
                                }
                            } else {
                                for &arg in arg_slice {
                                    let _ = self.walk_expr(arg);
                                }
                                Vec::new()
                            }
                        }
                        BuiltinCall::Len
                        | BuiltinCall::Cap
                        | BuiltinCall::Delete
                        | BuiltinCall::Close
                        | BuiltinCall::Gc
                        | BuiltinCall::Panic
                        | BuiltinCall::Recover
                        | BuiltinCall::StrToBytes
                        | BuiltinCall::StrToRunes
                        | BuiltinCall::BytesToStr
                        | BuiltinCall::RunesToStr
                        | BuiltinCall::RuneToStr
                        | BuiltinCall::MacroIntrinsic(_)
                        | BuiltinCall::StdIntrinsic(_) => {
                            for &arg in self.ast.expr_slice(args) {
                                let _ = self.walk_expr(arg);
                            }
                            Vec::new()
                        }
                    }
                } else {
                    let callee_id = match self.typed.expr_resolutions[id.index()] {
                        Some(Resolution::Func(fid)) => Some(fid),
                        _ => None,
                    };
                    let variadic_pack_start = self.typed.expr_variadic_calls[id.index()]
                        .filter(|v| !v.is_spread)
                        .map(|v| v.fixed_arg_count as usize);
                    let mut ret_srcs = Vec::new();
                    for (i, &arg) in self.ast.expr_slice(args).iter().enumerate() {
                        let srcs = self.walk_expr(arg);
                        if variadic_pack_start.is_some_and(|start| i >= start) {
                            for s in srcs {
                                self.escaped[s] = true;
                            }
                            continue;
                        }
                        let escapes = callee_id
                            .and_then(|fid| self.param_escapes[fid.index()].get(i).copied())
                            .unwrap_or(true);
                        if escapes {
                            for s in srcs {
                                self.escaped[s] = true;
                            }
                        } else if callee_id
                            .and_then(|fid| self.param_returns[fid.index()].get(i).copied())
                            .unwrap_or(false)
                        {
                            ret_srcs.extend(srcs);
                        }
                    }
                    ret_srcs
                }
            }
            ExprKind::TypeConv { args, .. } => {
                let arg_slice = self.ast.expr_slice(args);
                match self.typed.expr_builtins[id.index()] {
                    Some(BuiltinCall::IdentityCast(_)) if arg_slice.len() == 1 => {
                        self.walk_expr(arg_slice[0])
                    }
                    Some(BuiltinCall::Cast(dst_ty)) if arg_slice.len() == 1 => {
                        let srcs = self.walk_expr(arg_slice[0]);
                        if self.ty_can_hold_ptr(dst_ty) {
                            srcs
                        } else {
                            for s in srcs {
                                self.escaped[s] = true;
                            }
                            Vec::new()
                        }
                    }
                    _ => {
                        for &arg in arg_slice {
                            let _ = self.walk_expr(arg);
                        }
                        Vec::new()
                    }
                }
            }
            ExprKind::Closure { .. } => {
                // Outer locals captured by pointer live in a shared GC-heap cell (`addr_taken` +
                // `escaped`). Read-only scalar/handle captures marked `by_val` stay unboxed
                // (`addr_taken == false`), while still setting `escaped[lid] = true` so any
                // pointers stored inside `lid` (e.g. `xp := &x`) propagate escape to their pointees.
                if let Some(cfid) = self.typed.expr_closures[id.index()] {
                    for cap in &self.typed.functions[cfid.index()].captures {
                        if let CaptureSource::Local(lid) = cap.source {
                            if !cap.by_val {
                                self.addr_taken[lid.index()] = true;
                            }
                            self.escaped[lid.index()] = true;
                        }
                    }
                }
                Vec::new()
            }
            ExprKind::MethodCall { receiver, args, .. } => {
                if let Some(builtin) = self.typed.expr_builtins[id.index()] {
                    let arg_slice = self.ast.expr_slice(args);
                    match builtin {
                        BuiltinCall::IdentityCast(_) if arg_slice.len() == 1 => {
                            self.walk_expr(arg_slice[0])
                        }
                        BuiltinCall::Cast(dst_ty) if arg_slice.len() == 1 => {
                            let srcs = self.walk_expr(arg_slice[0]);
                            if self.ty_can_hold_ptr(dst_ty) {
                                srcs
                            } else {
                                for s in srcs {
                                    self.escaped[s] = true;
                                }
                                Vec::new()
                            }
                        }
                        _ => {
                            for &arg in arg_slice {
                                let _ = self.walk_expr(arg);
                            }
                            Vec::new()
                        }
                    }
                } else if self.typed.expr_field_index_calls[id.index()].is_some() {
                    let _ = self.walk_expr(receiver);
                    for &arg in self.ast.expr_slice(args) {
                        for s in self.walk_expr(arg) {
                            self.escaped[s] = true;
                        }
                    }
                    Vec::new()
                } else if self.typed.expr_enum_inits[id.index()].is_some() {
                    let mut out = Vec::new();
                    for &arg in self.ast.expr_slice(args) {
                        out.extend(self.walk_expr(arg));
                    }
                    out
                } else if let Some(fmt_info) = self.typed.expr_fmt_calls[id.index()].as_ref() {
                    let arg_slice = self.ast.expr_slice(args);
                    let conv_args = if fmt_info.kind == FmtCallKind::Sprintf {
                        if let Some((&fmt_arg, rest)) = arg_slice.split_first() {
                            let _ = self.walk_expr(fmt_arg);
                            rest
                        } else {
                            &[]
                        }
                    } else {
                        arg_slice
                    };
                    for (&arg, conv) in conv_args.iter().zip(fmt_info.arg_convs.iter()) {
                        let srcs = self.walk_expr(arg);
                        let escapes = match conv {
                            FmtArgConv::String
                            | FmtArgConv::Bool
                            | FmtArgConv::SignedInt
                            | FmtArgConv::UnsignedInt
                            | FmtArgConv::Float => false,
                            FmtArgConv::StringerDirect { func, .. } => self.param_escapes
                                [func.index()]
                            .first()
                            .copied()
                            .unwrap_or(false),
                            FmtArgConv::StringerDynamic { .. }
                            | FmtArgConv::StringerBound { .. } => true,
                        };
                        if escapes {
                            for s in srcs {
                                self.escaped[s] = true;
                            }
                        }
                    }
                    Vec::new()
                } else {
                    let info = self.typed.expr_method_calls[id.index()];
                    let mut ret_srcs = Vec::new();
                    let (callee_id, param_offset) = match info {
                        Some(mc) => {
                            let direct_fid = match mc.dispatch {
                                MethodDispatch::Direct(fid) => Some(fid),
                                MethodDispatch::InterfaceBound { .. }
                                | MethodDispatch::Dynamic { .. } => None,
                            };
                            let recv_escapes = direct_fid
                                .and_then(|fid| self.param_escapes[fid.index()].first().copied())
                                .unwrap_or(true);
                            let recv_returns = direct_fid
                                .and_then(|fid| self.param_returns[fid.index()].first().copied())
                                .unwrap_or(false);
                            let offset = match mc.receiver_mode {
                                ReceiverMode::Static => 0,
                                ReceiverMode::PassDirect | ReceiverMode::AutoDeref => {
                                    let srcs = self.walk_expr(receiver);
                                    if recv_escapes {
                                        for s in srcs {
                                            self.escaped[s] = true;
                                        }
                                    } else if recv_returns {
                                        ret_srcs.extend(srcs);
                                    }
                                    1
                                }
                                ReceiverMode::AutoAddrOf => {
                                    let mut srcs = self.walk_expr(receiver);
                                    srcs.extend(self.place_backing_srcs(receiver));
                                    if recv_escapes {
                                        for s in srcs {
                                            self.escaped[s] = true;
                                        }
                                    } else if recv_returns {
                                        ret_srcs.extend(srcs);
                                    }
                                    1
                                }
                            };
                            (direct_fid, offset)
                        }
                        None => (None, 0),
                    };

                    let variadic_pack_start = self.typed.expr_variadic_calls[id.index()]
                        .filter(|v| !v.is_spread)
                        .map(|v| v.fixed_arg_count as usize);
                    for (i, &arg) in self.ast.expr_slice(args).iter().enumerate() {
                        let srcs = self.walk_expr(arg);
                        if variadic_pack_start.is_some_and(|start| i >= start) {
                            for s in srcs {
                                self.escaped[s] = true;
                            }
                            continue;
                        }
                        let escapes = callee_id
                            .and_then(|fid| {
                                self.param_escapes[fid.index()]
                                    .get(i + param_offset)
                                    .copied()
                            })
                            .unwrap_or(true);
                        if escapes {
                            for s in srcs {
                                self.escaped[s] = true;
                            }
                        } else if callee_id
                            .and_then(|fid| {
                                self.param_returns[fid.index()]
                                    .get(i + param_offset)
                                    .copied()
                            })
                            .unwrap_or(false)
                        {
                            ret_srcs.extend(srcs);
                        }
                    }
                    ret_srcs
                }
            }
            ExprKind::Recv(inner) => {
                let _ = self.walk_expr(inner);
                Vec::new()
            }
            ExprKind::MacroCall { .. } => Vec::new(),
            ExprKind::Quote { parts, .. } => {
                for &pid in self.ast.quote_part_slice(parts) {
                    if let mink_ast::QuotePartKind::Unquote(expr) = self.ast.quote_part_kind(pid) {
                        let _ = self.walk_expr(expr);
                    }
                }
                Vec::new()
            }
        };

        // Boxing a value into an interface allocates a heap copy; passing a pointer into an
        // interface fat pointer or O(1) upcasting an existing fat pointer retains the pointer
        // provenance without forcing a spurious heap copy.
        if matches!(
            self.typed.expr_interface_coercions[id.index()],
            Some(crate::InterfaceCoercion::Box { via_ptr: false, .. })
        ) {
            for &s in &srcs {
                self.escaped[s] = true;
            }
        }

        if can_hold_ptr { srcs } else { Vec::new() }
    }

    fn ty_can_hold_ptr(&mut self, ty: TyId) -> bool {
        if let Some(&cached) = self.ptr_cache.get(&ty) {
            return cached;
        }
        let mut visiting = HashSet::new();
        ty_can_hold_ptr_inner(self.typed, ty, self.ptr_cache, &mut visiting)
    }

    fn direct_local(&self, id: ExprId) -> Option<LocalId> {
        match self.ast.expr_kind(id) {
            ExprKind::Ident(_) | ExprKind::SelfValue => {
                match self.typed.expr_resolutions[id.index()] {
                    Some(Resolution::Local(lid)) => Some(lid),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    #[inline]
    fn is_array_ty(&self, ty: TyId) -> bool {
        self.is_array_ty.get(ty.index()).copied().unwrap_or(false)
    }

    fn root_local(&self, mut id: ExprId) -> Option<LocalId> {
        loop {
            if matches!(
                self.typed.expr_resolutions[id.index()],
                Some(Resolution::Global(_))
            ) {
                return None;
            }
            match self.ast.expr_kind(id) {
                ExprKind::Ident(_) | ExprKind::SelfValue => {
                    return match self.typed.expr_resolutions[id.index()] {
                        Some(Resolution::Local(lid)) => Some(lid),
                        _ => None,
                    };
                }
                ExprKind::Field { base, .. } => {
                    if self.typed.expr_fields[id.index()].is_some_and(|f| f.auto_deref_count > 0) {
                        return None;
                    }
                    id = base;
                }
                ExprKind::TupleIndex { base, .. } => {
                    if self.typed.expr_tuple_indices[id.index()]
                        .is_some_and(|t| t.auto_deref_count > 0)
                    {
                        return None;
                    }
                    id = base;
                }
                ExprKind::Index { base, .. } => {
                    let base_ty = self.typed.expr_types[base.index()];
                    if self.is_array_ty(base_ty) {
                        id = base;
                    } else {
                        return None;
                    }
                }
                ExprKind::GenericInst { base, .. }
                    if self.typed.expr_index_insts[id.index()].is_some() =>
                {
                    let base_ty = self.typed.expr_types[base.index()];
                    if self.is_array_ty(base_ty) {
                        id = base;
                    } else {
                        return None;
                    }
                }
                _ => return None,
            }
        }
    }

    /// Collects the backing local / pointer sources whose storage address is derived when taking
    /// the address of (or slicing an array at) place expression `id`.
    ///
    /// Unlike `walk_expr(id)` (which drops provenance when `id`'s value type cannot hold a
    /// pointer, e.g. `int` or `[10]int`), this walks through non-deref projections and recovers
    /// the underlying pointer/slice sources at dereferences, auto-deref field/tuple projections,
    /// and slice indexing.
    fn place_backing_srcs(&mut self, mut id: ExprId) -> Vec<usize> {
        loop {
            if matches!(
                self.typed.expr_resolutions[id.index()],
                Some(Resolution::Global(_))
            ) {
                return Vec::new();
            }
            match self.ast.expr_kind(id) {
                ExprKind::Ident(_) | ExprKind::SelfValue => {
                    return match self.typed.expr_resolutions[id.index()] {
                        Some(Resolution::Local(lid)) => {
                            self.addr_taken[lid.index()] = true;
                            vec![lid.index()]
                        }
                        _ => Vec::new(),
                    };
                }
                ExprKind::Unary {
                    op: UnaryOp::Deref,
                    operand,
                } => {
                    return self.walk_expr(operand);
                }
                ExprKind::Field { base, .. } => {
                    if self.typed.expr_fields[id.index()].is_some_and(|f| f.auto_deref_count > 0) {
                        return self.walk_expr(base);
                    }
                    id = base;
                }
                ExprKind::TupleIndex { base, .. } => {
                    if self.typed.expr_tuple_indices[id.index()]
                        .is_some_and(|t| t.auto_deref_count > 0)
                    {
                        return self.walk_expr(base);
                    }
                    id = base;
                }
                ExprKind::Index { base, .. } => {
                    let base_ty = self.typed.expr_types[base.index()];
                    if self.is_array_ty(base_ty) {
                        id = base;
                    } else {
                        return self.walk_expr(base);
                    }
                }
                ExprKind::GenericInst { base, .. }
                    if self.typed.expr_index_insts[id.index()].is_some() =>
                {
                    let base_ty = self.typed.expr_types[base.index()];
                    if self.is_array_ty(base_ty) {
                        id = base;
                    } else {
                        return self.walk_expr(base);
                    }
                }
                _ => return Vec::new(),
            }
        }
    }

    fn place_escapes_rhs(&self, mut id: ExprId) -> bool {
        loop {
            if matches!(
                self.typed.expr_resolutions[id.index()],
                Some(Resolution::Global(_))
            ) {
                return true;
            }
            match self.ast.expr_kind(id) {
                ExprKind::Ident(_) => {
                    return matches!(
                        self.typed.expr_resolutions[id.index()],
                        Some(Resolution::Capture { .. } | Resolution::Global(_))
                    );
                }
                ExprKind::Unary {
                    op: UnaryOp::Deref, ..
                } => return true,
                ExprKind::Index { base, .. } => {
                    let base_ty = self.typed.expr_types[base.index()];
                    if self.is_array_ty(base_ty) {
                        id = base;
                    } else {
                        return true;
                    }
                }
                ExprKind::GenericInst { base, .. }
                    if self.typed.expr_index_insts[id.index()].is_some() =>
                {
                    let base_ty = self.typed.expr_types[base.index()];
                    if self.is_array_ty(base_ty) {
                        id = base;
                    } else {
                        return true;
                    }
                }
                ExprKind::Field { base, .. } => {
                    if self.typed.expr_fields[id.index()].is_some_and(|f| f.auto_deref_count > 0) {
                        return true;
                    }
                    id = base;
                }
                ExprKind::TupleIndex { base, .. } => {
                    if self.typed.expr_tuple_indices[id.index()]
                        .is_some_and(|t| t.auto_deref_count > 0)
                    {
                        return true;
                    }
                    id = base;
                }
                _ => return false,
            }
        }
    }
}

fn ty_can_hold_ptr_inner(
    typed: &TypedPackage,
    ty: TyId,
    cache: &mut HashMap<TyId, bool>,
    visiting: &mut HashSet<TyId>,
) -> bool {
    if let Some(&cached) = cache.get(&ty) {
        return cached;
    }
    if !visiting.insert(ty) {
        return false;
    }
    let res = match typed.types.kind(ty) {
        TyKind::Ptr(_)
        | TyKind::Slice(_)
        | TyKind::Map(_, _)
        | TyKind::Chan(_)
        | TyKind::Interface(_)
        | TyKind::Param(_, _)
        | TyKind::Assoc { .. } => true,
        TyKind::Array(elem, _) => ty_can_hold_ptr_inner(typed, *elem, cache, visiting),
        TyKind::Newtype(nid, args) => {
            args.iter()
                .any(|&a| ty_can_hold_ptr_inner(typed, a, cache, visiting))
                || ty_can_hold_ptr_inner(
                    typed,
                    typed.newtypes[nid.index()].underlying,
                    cache,
                    visiting,
                )
        }
        TyKind::Struct(sid, args) => {
            args.iter()
                .any(|&a| ty_can_hold_ptr_inner(typed, a, cache, visiting))
                || typed.structs[sid.index()]
                    .fields
                    .iter()
                    .any(|f| ty_can_hold_ptr_inner(typed, f.ty, cache, visiting))
        }
        TyKind::Enum(eid, args) => {
            args.iter()
                .any(|&a| ty_can_hold_ptr_inner(typed, a, cache, visiting))
                || typed.enums[eid.index()].variants.iter().any(|v| {
                    v.fields
                        .iter()
                        .any(|&f| ty_can_hold_ptr_inner(typed, f, cache, visiting))
                })
        }
        TyKind::Option(inner) => ty_can_hold_ptr_inner(typed, *inner, cache, visiting),
        TyKind::Result(ok, err) => {
            ty_can_hold_ptr_inner(typed, *ok, cache, visiting)
                || ty_can_hold_ptr_inner(typed, *err, cache, visiting)
        }
        TyKind::Tuple(elems) => elems
            .iter()
            .any(|&e| ty_can_hold_ptr_inner(typed, e, cache, visiting)),
        _ => false,
    };
    visiting.remove(&ty);
    cache.insert(ty, res);
    res
}

/// Identifies captured scalar/handle locals that are never mutated and never address-taken
/// across their owning function and all transitive capturing closures, marking them `by_val`
/// so they are copied directly into the closure environment without heap-boxing.
fn compute_by_val_captures(ast: &Ast, typed: &mut TypedPackage, checked_funcs: Option<&[bool]>) {
    let fn_count = typed.functions.len();
    let has_any_captures = typed.functions.iter().any(|f| !f.captures.is_empty());
    if !has_any_captures {
        return;
    }

    let mut closure_parent: Vec<Option<usize>> = vec![None; fn_count];
    let mut local_mutated: HashSet<(usize, LocalId)> = HashSet::new();
    let mut cap_mutated: HashSet<(usize, u32)> = HashSet::new();
    let mut decl_counts: HashMap<(usize, LocalId), u32> = HashMap::new();

    struct ByValScan<'a> {
        ast: &'a Ast,
        typed: &'a TypedPackage,
        f_idx: usize,
        closure_parent: &'a mut [Option<usize>],
        local_mutated: &'a mut HashSet<(usize, LocalId)>,
        cap_mutated: &'a mut HashSet<(usize, u32)>,
        decl_counts: &'a mut HashMap<(usize, LocalId), u32>,
    }

    impl<'a> ByValScan<'a> {
        fn mark_expr_root_mutated(&mut self, mut id: ExprId) {
            loop {
                match self.ast.expr_kind(id) {
                    ExprKind::Ident(_) | ExprKind::SelfValue => {
                        match self.typed.expr_resolutions[id.index()] {
                            Some(Resolution::Local(lid)) => {
                                self.local_mutated.insert((self.f_idx, lid));
                            }
                            Some(Resolution::Capture { capture_idx, .. }) => {
                                self.cap_mutated.insert((self.f_idx, capture_idx));
                            }
                            _ => {}
                        }
                        return;
                    }
                    ExprKind::Field { base, .. } => {
                        // Dereferencing through a pointer field mutates the pointee, not the pointer variable itself.
                        if self.typed.expr_fields[id.index()]
                            .is_some_and(|f| f.auto_deref_count > 0)
                        {
                            return;
                        }
                        id = base;
                    }
                    ExprKind::TupleIndex { base, .. } => {
                        if self.typed.expr_tuple_indices[id.index()]
                            .is_some_and(|t| t.auto_deref_count > 0)
                        {
                            return;
                        }
                        id = base;
                    }
                    ExprKind::Index { base, .. } => {
                        let base_ty = self.typed.expr_types[base.index()];
                        if matches!(
                            self.typed.types.kind(base_ty),
                            TyKind::Slice(_) | TyKind::Map(_, _) | TyKind::Ptr(_)
                        ) {
                            return;
                        }
                        id = base;
                    }
                    _ => return,
                }
            }
        }

        fn note_decl(&mut self, lid: LocalId) {
            let count = self.decl_counts.entry((self.f_idx, lid)).or_insert(0);
            *count += 1;
            if *count > 1 {
                self.local_mutated.insert((self.f_idx, lid));
            }
        }

        fn walk_stmt(&mut self, id: StmtId) {
            match self.ast.stmt_kind(id) {
                StmtKind::Block(range) => {
                    for &s in self.ast.stmt_slice(range) {
                        self.walk_stmt(s);
                    }
                }
                StmtKind::ShortVarDecl { init, .. } => {
                    self.walk_expr(init);
                    if let Some(lid) = self.typed.stmt_locals[id.index()] {
                        self.note_decl(lid);
                    }
                }
                StmtKind::MultiShortVarDecl { values, .. } => {
                    for &v in self.ast.expr_slice(values) {
                        self.walk_expr(v);
                    }
                    if let Some(locals) = self.typed.stmt_multi_locals[id.index()].as_deref() {
                        for b in locals.iter().flatten() {
                            if !b.is_new {
                                self.local_mutated.insert((self.f_idx, b.local));
                            } else {
                                self.note_decl(b.local);
                            }
                        }
                    }
                }
                StmtKind::VarDecl { init, .. } => {
                    if let Some(e) = init {
                        self.walk_expr(e);
                        if let Some(lid) = self.typed.stmt_locals[id.index()] {
                            self.note_decl(lid);
                        }
                    } else if let Some(lid) = self.typed.stmt_locals[id.index()] {
                        self.local_mutated.insert((self.f_idx, lid));
                    }
                }
                StmtKind::Const { value, .. } => self.walk_expr(value),
                StmtKind::Assign { target, value } => {
                    self.mark_expr_root_mutated(target);
                    self.walk_expr(target);
                    self.walk_expr(value);
                }
                StmtKind::MultiAssign { targets, values } => {
                    for &t in self.ast.expr_slice(targets) {
                        self.mark_expr_root_mutated(t);
                        self.walk_expr(t);
                    }
                    for &v in self.ast.expr_slice(values) {
                        self.walk_expr(v);
                    }
                }
                StmtKind::CompoundAssign { target, value, .. } => {
                    self.mark_expr_root_mutated(target);
                    self.walk_expr(target);
                    self.walk_expr(value);
                }
                StmtKind::Expr(e) | StmtKind::Defer { expr: e } | StmtKind::Go { expr: e } => {
                    self.walk_expr(e);
                }
                StmtKind::If {
                    cond,
                    then_block,
                    else_branch,
                } => {
                    self.walk_expr(cond);
                    self.walk_stmt(then_block);
                    if let Some(eb) = else_branch {
                        self.walk_stmt(eb);
                    }
                }
                StmtKind::Match { scrutinee, arms } => {
                    self.walk_expr(scrutinee);
                    for &aid in self.ast.match_arm_slice(arms) {
                        if let Some(g) = self.ast.match_arms.guard()[aid.index()] {
                            self.walk_expr(g);
                        }
                        self.walk_stmt(self.ast.match_arms.body()[aid.index()]);
                    }
                }
                StmtKind::For {
                    init,
                    cond,
                    post,
                    body,
                } => {
                    if let Some(i) = init {
                        self.walk_stmt(i);
                    }
                    if let Some(c) = cond {
                        self.walk_expr(c);
                    }
                    self.walk_stmt(body);
                    if let Some(p) = post {
                        self.walk_stmt(p);
                    }
                }
                StmtKind::ForRange { iter, body, .. } => {
                    self.walk_expr(iter);
                    if let Some((idx_lid, val_lid)) = self.typed.stmt_for_range_locals[id.index()] {
                        if let Some(lid) = idx_lid {
                            self.local_mutated.insert((self.f_idx, lid));
                        }
                        if let Some(lid) = val_lid {
                            self.local_mutated.insert((self.f_idx, lid));
                        }
                    }
                    self.walk_stmt(body);
                }
                StmtKind::Send { chan, value } => {
                    self.walk_expr(chan);
                    self.walk_expr(value);
                }
                StmtKind::Select { arms } => {
                    for &aid in self.ast.select_arm_slice(arms) {
                        match self.ast.select_arms.kind()[aid.index()] {
                            mink_ast::SelectArmKind::Recv { chan, .. } => self.walk_expr(chan),
                            mink_ast::SelectArmKind::Send { chan, value } => {
                                self.walk_expr(chan);
                                self.walk_expr(value);
                            }
                            mink_ast::SelectArmKind::Default => {}
                        }
                        self.walk_stmt(self.ast.select_arms.body()[aid.index()]);
                    }
                }
                StmtKind::Labeled { body, .. } => self.walk_stmt(body),
                StmtKind::Return(e) => {
                    if let Some(expr) = e {
                        self.walk_expr(expr);
                    }
                }
                StmtKind::Break(_)
                | StmtKind::Continue(_)
                | StmtKind::MacroCall { .. }
                | StmtKind::Error => {}
            }
        }

        fn walk_expr(&mut self, id: ExprId) {
            match self.ast.expr_kind(id) {
                ExprKind::Unary { op, operand } => {
                    if op == UnaryOp::AddrOf {
                        self.mark_expr_root_mutated(operand);
                    }
                    self.walk_expr(operand);
                }
                ExprKind::MethodCall { receiver, args, .. } => {
                    if matches!(
                        self.typed.expr_method_calls[id.index()].map(|m| m.receiver_mode),
                        Some(ReceiverMode::AutoAddrOf)
                    ) {
                        self.mark_expr_root_mutated(receiver);
                    }
                    self.walk_expr(receiver);
                    for &a in self.ast.expr_slice(args) {
                        self.walk_expr(a);
                    }
                }
                ExprKind::Closure { .. } => {
                    if let Some(cfid) = self.typed.expr_closures[id.index()] {
                        self.closure_parent[cfid.index()] = Some(self.f_idx);
                    }
                }
                ExprKind::Tuple(r)
                | ExprKind::SliceLit { elems: r, .. }
                | ExprKind::TypeConv { args: r, .. }
                | ExprKind::MacroCall { args: r, .. } => {
                    for &e in self.ast.expr_slice(r) {
                        self.walk_expr(e);
                    }
                }
                ExprKind::ArrayLit { len, elems, .. } => {
                    if let Some(l) = len {
                        self.walk_expr(l);
                    }
                    for &e in self.ast.expr_slice(elems) {
                        self.walk_expr(e);
                    }
                }
                ExprKind::ArrayRepeat { value, len } => {
                    self.walk_expr(value);
                    self.walk_expr(len);
                }
                ExprKind::StructLit { fields, .. } => {
                    for &fi in self.ast.field_init_slice(fields) {
                        self.walk_expr(self.ast.field_inits.value()[fi.index()]);
                    }
                }
                ExprKind::MapLit { entries, .. } => {
                    for &me in self.ast.map_entry_slice(entries) {
                        self.walk_expr(self.ast.map_entries.key()[me.index()]);
                        self.walk_expr(self.ast.map_entries.value()[me.index()]);
                    }
                }
                ExprKind::Make { cap, .. } => {
                    if let Some(c) = cap {
                        self.walk_expr(c);
                    }
                }
                ExprKind::Index { base, index } => {
                    self.walk_expr(base);
                    self.walk_expr(index);
                }
                ExprKind::Slice { base, low, high } => {
                    self.walk_expr(base);
                    if let Some(l) = low {
                        self.walk_expr(l);
                    }
                    if let Some(h) = high {
                        self.walk_expr(h);
                    }
                }
                ExprKind::Field { base, .. }
                | ExprKind::TupleIndex { base, .. }
                | ExprKind::GenericInst { base, .. } => self.walk_expr(base),
                ExprKind::Binary { lhs, rhs, .. } => {
                    self.walk_expr(lhs);
                    self.walk_expr(rhs);
                }
                ExprKind::Call { callee, args } => {
                    self.walk_expr(callee);
                    for &a in self.ast.expr_slice(args) {
                        self.walk_expr(a);
                    }
                }
                ExprKind::Recv(e) | ExprKind::Try(e) | ExprKind::Spread(e) => self.walk_expr(e),
                ExprKind::Quote { parts, .. } => {
                    for &pid in self.ast.quote_part_slice(parts) {
                        if let mink_ast::QuotePartKind::Unquote(e) =
                            self.ast.quote_parts.kind()[pid.index()]
                        {
                            self.walk_expr(e);
                        }
                    }
                }
                ExprKind::IntLit(_)
                | ExprKind::FloatLit(_)
                | ExprKind::BoolLit(_)
                | ExprKind::RuneLit(_)
                | ExprKind::StrLit(_)
                | ExprKind::Ident(_)
                | ExprKind::SelfValue
                | ExprKind::SelfType
                | ExprKind::Error => {}
            }
        }
    }

    for f_idx in 0..fn_count {
        if checked_funcs.is_some_and(|cf| !cf.get(f_idx).copied().unwrap_or(false)) {
            continue;
        }
        let Some(body) = typed.functions[f_idx].body else {
            continue;
        };
        let mut scan = ByValScan {
            ast,
            typed,
            f_idx,
            closure_parent: &mut closure_parent,
            local_mutated: &mut local_mutated,
            cap_mutated: &mut cap_mutated,
            decl_counts: &mut decl_counts,
        };
        // Parameters already count as 1 declaration so any re-binding marks them mutated.
        for p in 0..typed.functions[f_idx].total_param_count() {
            scan.note_decl(LocalId(p as u32));
        }
        scan.walk_stmt(body);
    }

    let resolve_origin = |mut f_idx: usize, mut src: CaptureSource| -> Option<(usize, LocalId)> {
        for _ in 0..64 {
            let parent = closure_parent[f_idx]?;
            match src {
                CaptureSource::Local(lid) => return Some((parent, lid)),
                CaptureSource::OuterCapture(cidx) => {
                    let cap = typed.functions[parent].captures.get(cidx as usize)?;
                    f_idx = parent;
                    src = cap.source;
                }
            }
        }
        None
    };

    // Propagate any mutation/address-taking of a capture back to its originating `(owner_fn, lid)`.
    for &(cf_idx, cidx) in &cap_mutated {
        if let Some(cap) = typed.functions[cf_idx].captures.get(cidx as usize)
            && let Some(origin) = resolve_origin(cf_idx, cap.source)
        {
            local_mutated.insert(origin);
        }
    }

    let is_by_val_scalar_ty = |ty: TyId| -> bool {
        matches!(
            typed.types.kind(ty),
            TyKind::Int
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
                | TyKind::Bool
                | TyKind::Ptr(_)
                | TyKind::Chan(_)
                | TyKind::Map(_, _)
        )
    };

    // Decide `by_val` per `(cf_idx, cap_idx)` and update the closure's hidden local type `T` (from `*T`).
    let mut promote: Vec<(usize, usize, LocalId, TyId)> = Vec::new();
    for (cf_idx, func) in typed.functions.iter().enumerate() {
        if func.captures.is_empty() {
            continue;
        }
        for (cap_idx, cap) in func.captures.iter().enumerate() {
            if !is_by_val_scalar_ty(cap.ty) {
                continue;
            }
            if let Some(origin) = resolve_origin(cf_idx, cap.source)
                && !local_mutated.contains(&origin)
            {
                promote.push((cf_idx, cap_idx, cap.local_in_closure, cap.ty));
            }
        }
    }
    for (cf_idx, cap_idx, lid, ty) in promote {
        typed.functions[cf_idx].captures[cap_idx].by_val = true;
        typed.func_locals[cf_idx][lid.index()].ty = ty;
    }
}
