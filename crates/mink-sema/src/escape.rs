//! Intra-procedural + parameter-summary escape analysis for Mink locals.
//!
//! Classifies each local variable into:
//! - [`Storage::Register`] — scalar local whose address is never taken
//! - [`Storage::Stack`] — aggregate or address-taken local that does not escape its frame
//! - [`Storage::Heap`] — local whose address may outlive the frame (allocated via `mink_rt_alloc`)

use mink_ast::{Ast, ExprId, ExprKind, PatternId, StmtId, StmtKind, UnaryOp};
use mink_types::{LocalId, Storage, TyId, TyKind};

use crate::{
    BuiltinCall, CaptureSource, FmtArgConv, FmtCallKind, FuncSig, LocalInfo, MethodDispatch,
    ReceiverMode, Resolution, ResolvedPattern, TypedPackage,
};

/// Runs escape analysis across all functions in `typed` and fills `local.storage`
/// for every local variable.
pub fn analyze_escapes(ast: &Ast, typed: &mut TypedPackage) {
    let fn_count = typed.functions.len();
    let mut param_escapes: Vec<Vec<bool>> = typed
        .functions
        .iter()
        .map(|f| vec![false; f.total_param_count()])
        .collect();
    let mut param_returns: Vec<Vec<bool>> = typed
        .functions
        .iter()
        .map(|f| vec![false; f.total_param_count()])
        .collect();

    loop {
        let mut changed = false;
        for f_idx in 0..fn_count {
            let sig = &typed.functions[f_idx];
            let locals = &typed.func_locals[f_idx];
            let analysis = analyze_fn(ast, typed, sig, locals, &param_escapes, &param_returns);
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
        let sig = &typed.functions[f_idx];
        let analysis = analyze_fn(
            ast,
            typed,
            sig,
            &typed.func_locals[f_idx],
            &param_escapes,
            &param_returns,
        );
        for (l_idx, local) in typed.func_locals[f_idx].iter_mut().enumerate() {
            let is_agg = typed.types.is_aggregate(local.ty);
            let outlives_frame = analysis.escaped[l_idx] || analysis.returned[l_idx];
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

fn analyze_fn(
    ast: &Ast,
    typed: &TypedPackage,
    sig: &FuncSig,
    locals: &[LocalInfo],
    param_escapes: &[Vec<bool>],
    param_returns: &[Vec<bool>],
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
        addr_taken: &mut addr_taken,
        points_to: &mut points_to,
        escaped: &mut escaped,
        returned: &mut returned,
    };
    ctx.walk_stmt(sig.body);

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
                if let Some(dst_local) = self.direct_local(target) {
                    self.points_to[dst_local.index()].extend(srcs);
                } else {
                    let _ = self.walk_expr(target);
                    if self.place_involves_deref(target) {
                        for s in srcs {
                            self.escaped[s] = true;
                        }
                    } else if let Some(base_local) = self.root_local(target) {
                        self.points_to[base_local.index()].extend(srcs);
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
                        ) && let Some(root) = self.root_local(receiver)
                        {
                            self.addr_taken[root.index()] = true;
                            rsrcs.push(root.index());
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
            StmtKind::Return(expr) => {
                if let Some(e) = expr {
                    let srcs = self.walk_expr(e);
                    for s in srcs {
                        self.returned[s] = true;
                    }
                }
            }
            StmtKind::Break | StmtKind::Continue | StmtKind::MacroCall { .. } | StmtKind::Error => {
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
            ResolvedPattern::Variant { sub_patterns, .. } => {
                for &sub in sub_patterns {
                    self.bind_pattern_sources(sub, srcs);
                }
            }
            _ => {}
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
            | ExprKind::StrLit(_)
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
                if let Some(root) = self.root_local(operand) {
                    self.addr_taken[root.index()] = true;
                    srcs.push(root.index());
                }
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
                let srcs = self.walk_expr(base);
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
                        BuiltinCall::Len
                        | BuiltinCall::Cap
                        | BuiltinCall::Delete
                        | BuiltinCall::Close
                        | BuiltinCall::Gc
                        | BuiltinCall::Panic
                        | BuiltinCall::Recover
                        | BuiltinCall::Cast(_)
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
                    let mut ret_srcs = Vec::new();
                    for (i, &arg) in self.ast.expr_slice(args).iter().enumerate() {
                        let srcs = self.walk_expr(arg);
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
            ExprKind::Closure { .. } => {
                // Every outer local captured by a closure lives in a shared GC-heap cell
                // so the closure (and any nested closures / goroutines) can read & mutate it.
                if let Some(cfid) = self.typed.expr_closures[id.index()] {
                    for cap in &self.typed.functions[cfid.index()].captures {
                        if let CaptureSource::Local(lid) = cap.source {
                            self.addr_taken[lid.index()] = true;
                            self.escaped[lid.index()] = true;
                        }
                    }
                }
                Vec::new()
            }
            ExprKind::MethodCall { receiver, args, .. } => {
                if self.typed.expr_enum_inits[id.index()].is_some() {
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
                                    if let Some(root) = self.root_local(receiver) {
                                        self.addr_taken[root.index()] = true;
                                        srcs.push(root.index());
                                    }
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

                    for (i, &arg) in self.ast.expr_slice(args).iter().enumerate() {
                        let srcs = self.walk_expr(arg);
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
        };

        // Boxing a value into an interface allocates a heap copy; passing a pointer into an
        // interface fat pointer retains that pointer inside the fat pointer.
        if let Some(coercion) = self.typed.expr_interface_coercions[id.index()]
            && !coercion.via_ptr
        {
            for &s in &srcs {
                self.escaped[s] = true;
            }
        }

        if can_hold_ptr { srcs } else { Vec::new() }
    }

    fn ty_can_hold_ptr(&self, ty: TyId) -> bool {
        match self.typed.types.kind(ty) {
            TyKind::Ptr(_)
            | TyKind::Slice(_)
            | TyKind::Map(_, _)
            | TyKind::Chan(_)
            | TyKind::Interface(_)
            | TyKind::Param(_, _)
            | TyKind::Assoc { .. } => true,
            TyKind::Struct(sid, args) => {
                args.iter().any(|&a| self.ty_can_hold_ptr(a))
                    || self.typed.structs[sid.index()]
                        .fields
                        .iter()
                        .any(|f| self.ty_can_hold_ptr(f.ty))
            }
            TyKind::Enum(eid, args) => {
                args.iter().any(|&a| self.ty_can_hold_ptr(a))
                    || self.typed.enums[eid.index()]
                        .variants
                        .iter()
                        .any(|v| v.fields.iter().any(|&f| self.ty_can_hold_ptr(f)))
            }
            TyKind::Option(inner) => self.ty_can_hold_ptr(*inner),
            TyKind::Result(ok, err) => self.ty_can_hold_ptr(*ok) || self.ty_can_hold_ptr(*err),
            TyKind::Tuple(elems) => elems.iter().any(|&e| self.ty_can_hold_ptr(e)),
            _ => false,
        }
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

    fn root_local(&self, mut id: ExprId) -> Option<LocalId> {
        loop {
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
                _ => return None,
            }
        }
    }

    fn place_involves_deref(&self, mut id: ExprId) -> bool {
        loop {
            match self.ast.expr_kind(id) {
                ExprKind::Ident(_) => {
                    return matches!(
                        self.typed.expr_resolutions[id.index()],
                        Some(Resolution::Capture { .. })
                    );
                }
                ExprKind::Unary {
                    op: UnaryOp::Deref, ..
                }
                | ExprKind::Index { .. } => return true,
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
