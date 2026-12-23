//! Worklist-driven monomorphization and vtable collection pass for Mink.
//!
//! Collects all reachable concrete function instantiations (including generic functions,
//! generic methods, bounded static interface dispatches, and interface default methods)
//! as well as every concrete `(Interface, ConcreteType)` vtable required by dynamic
//! fat-pointer coercions.

use std::collections::HashMap;

use mink_ast::{Ast, ExprId, ExprKind, StmtId, StmtKind};
use mink_sema::{FmtArgConv, MethodDispatch, Resolution, TypedPackage};
use mink_span::Interner;
use mink_types::{
    FuncId, InterfaceId, TyId,
    subst::{match_impl_target, substitute_ty},
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct MonoFuncId(pub u32);

impl MonoFuncId {
    #[inline]
    pub const fn index(self) -> usize {
        self.0 as usize
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct VtableId(pub u32);

impl VtableId {
    #[inline]
    pub const fn index(self) -> usize {
        self.0 as usize
    }
}

#[derive(Debug, Clone)]
pub struct MonoFunc {
    pub id: MonoFuncId,
    pub orig_func: FuncId,
    pub type_args: Vec<TyId>,
    pub link_name: String,
}

#[derive(Debug, Clone)]
pub struct VtableSpec {
    pub id: VtableId,
    pub name: String,
    pub interface: InterfaceId,
    pub concrete_ty: TyId,
    /// Monomorphized method implementations in `InterfaceDef.methods` order.
    pub methods: Vec<MonoFuncId>,
}

#[derive(Debug)]
pub struct MonoPlan {
    pub functions: Vec<MonoFunc>,
    pub vtables: Vec<VtableSpec>,
    /// Concrete callee for each direct or statically-bound call inside a monomorphized function.
    pub call_targets: HashMap<(MonoFuncId, ExprId), MonoFuncId>,
    /// Vtable required by an interface coercion expression inside a monomorphized function.
    pub coercion_vtables: HashMap<(MonoFuncId, ExprId), VtableId>,
    /// Concrete `fmt.Stringer.String` method target for each formatted argument index.
    pub fmt_stringer_targets: HashMap<(MonoFuncId, ExprId, usize), MonoFuncId>,
}

/// Computes the complete [`MonoPlan`] for `typed`, starting from all non-generic functions
/// and transitively specializing generic calls, bounded interface calls, default methods,
/// and dynamic interface vtables.
pub fn monomorphize(ast: &Ast, typed: &mut TypedPackage, interner: &Interner) -> MonoPlan {
    let mut collector = Collector {
        ast,
        typed,
        interner,
        functions: Vec::new(),
        func_map: HashMap::new(),
        vtables: Vec::new(),
        vtable_map: HashMap::new(),
        call_targets: HashMap::new(),
        coercion_vtables: HashMap::new(),
        fmt_stringer_targets: HashMap::new(),
    };

    // Seed with all non-generic non-std functions in declaration order so user functions
    // preserve their exact link names and indices while unused `std/*` functions stay dead.
    let fn_count = collector.typed.functions.len();
    for idx in 0..fn_count {
        let sig = &collector.typed.functions[idx];
        let is_std = collector
            .ast
            .packages
            .get(sig.pkg.index())
            .is_some_and(|p| p.import_path.starts_with("std/"));
        if sig.type_params.is_empty() && !sig.is_closure && !is_std {
            collector.ensure_func(FuncId(idx as u32), Vec::new());
        }
    }

    let mut cursor = 0usize;
    while cursor < collector.functions.len() {
        let mono_id = MonoFuncId(cursor as u32);
        let orig_func = collector.functions[cursor].orig_func;
        let type_args = collector.functions[cursor].type_args.clone();
        let body = collector.typed.functions[orig_func.index()].body;
        collector.walk_stmt(mono_id, &type_args, body);
        cursor += 1;
    }

    MonoPlan {
        functions: collector.functions,
        vtables: collector.vtables,
        call_targets: collector.call_targets,
        coercion_vtables: collector.coercion_vtables,
        fmt_stringer_targets: collector.fmt_stringer_targets,
    }
}

struct Collector<'a> {
    ast: &'a Ast,
    typed: &'a mut TypedPackage,
    interner: &'a Interner,
    functions: Vec<MonoFunc>,
    func_map: HashMap<(FuncId, Vec<TyId>), MonoFuncId>,
    vtables: Vec<VtableSpec>,
    vtable_map: HashMap<(InterfaceId, TyId), VtableId>,
    call_targets: HashMap<(MonoFuncId, ExprId), MonoFuncId>,
    coercion_vtables: HashMap<(MonoFuncId, ExprId), VtableId>,
    fmt_stringer_targets: HashMap<(MonoFuncId, ExprId, usize), MonoFuncId>,
}

impl<'a> Collector<'a> {
    fn ensure_func(&mut self, orig_func: FuncId, type_args: Vec<TyId>) -> MonoFuncId {
        let key = (orig_func, type_args.clone());
        if let Some(&id) = self.func_map.get(&key) {
            return id;
        }
        let base_name = &self.typed.functions[orig_func.index()].link_name;
        let link_name = if type_args.is_empty() {
            base_name.clone()
        } else {
            let mangled_args: Vec<String> = type_args
                .iter()
                .map(|&t| {
                    self.typed.types.mangle(
                        t,
                        &self.typed.structs,
                        &self.typed.enums,
                        &self.typed.interfaces,
                        self.interner,
                    )
                })
                .collect();
            format!("{base_name}__{}", mangled_args.join("__"))
        };
        let id = MonoFuncId(self.functions.len() as u32);
        self.functions.push(MonoFunc {
            id,
            orig_func,
            type_args,
            link_name,
        });
        self.func_map.insert(key, id);
        id
    }

    fn ensure_vtable(&mut self, interface: InterfaceId, concrete_ty: TyId) -> VtableId {
        let key = (interface, concrete_ty);
        if let Some(&id) = self.vtable_map.get(&key) {
            return id;
        }
        let (method_funcs, method_is_default, matched_args) =
            self.resolve_impl_methods(interface, concrete_ty);
        let mut methods = Vec::with_capacity(method_funcs.len());
        for (idx, fid) in method_funcs.into_iter().enumerate() {
            let args = if method_is_default[idx] {
                vec![concrete_ty]
            } else {
                matched_args.clone()
            };
            methods.push(self.ensure_func(fid, args));
        }

        let iface_name = self
            .interner
            .resolve(self.typed.interfaces[interface.index()].name);
        let ty_mangled = self.typed.types.mangle(
            concrete_ty,
            &self.typed.structs,
            &self.typed.enums,
            &self.typed.interfaces,
            self.interner,
        );
        let name = format!("__vtable_{iface_name}__{ty_mangled}");
        let id = VtableId(self.vtables.len() as u32);
        self.vtables.push(VtableSpec {
            id,
            name,
            interface,
            concrete_ty,
            methods,
        });
        self.vtable_map.insert(key, id);
        id
    }

    fn resolve_impl_methods(
        &self,
        interface: InterfaceId,
        concrete_ty: TyId,
    ) -> (Vec<FuncId>, Vec<bool>, Vec<TyId>) {
        for imp in &self.typed.impls {
            if imp.interface != interface {
                continue;
            }
            if let Some(matched) = match_impl_target(
                &self.typed.types,
                imp.target_ty,
                concrete_ty,
                imp.type_params.len(),
            ) {
                return (
                    imp.method_funcs.clone(),
                    imp.method_is_default.clone(),
                    matched,
                );
            }
        }
        panic!(
            "mink-mono: missing impl of interface {:?} for concrete type {:?}",
            interface, concrete_ty
        );
    }

    fn walk_stmt(&mut self, mono_id: MonoFuncId, type_args: &[TyId], id: StmtId) {
        match self.ast.stmt_kind(id) {
            StmtKind::Block(range) => {
                let stmts: Vec<StmtId> = self.ast.stmt_slice(range).to_vec();
                for s in stmts {
                    self.walk_stmt(mono_id, type_args, s);
                }
            }
            StmtKind::ShortVarDecl { init, .. } => {
                self.walk_expr(mono_id, type_args, init);
            }
            StmtKind::VarDecl { init, .. } => {
                if let Some(init_expr) = init {
                    self.walk_expr(mono_id, type_args, init_expr);
                }
            }
            StmtKind::Const { .. } => {}
            StmtKind::Assign { target, value } | StmtKind::CompoundAssign { target, value, .. } => {
                self.walk_expr(mono_id, type_args, target);
                self.walk_expr(mono_id, type_args, value);
            }
            StmtKind::Expr(expr) | StmtKind::Defer { expr } | StmtKind::Go { expr } => {
                self.walk_expr(mono_id, type_args, expr);
            }
            StmtKind::Send { chan, value } => {
                self.walk_expr(mono_id, type_args, chan);
                self.walk_expr(mono_id, type_args, value);
            }
            StmtKind::If {
                cond,
                then_block,
                else_branch,
            } => {
                self.walk_expr(mono_id, type_args, cond);
                self.walk_stmt(mono_id, type_args, then_block);
                if let Some(eb) = else_branch {
                    self.walk_stmt(mono_id, type_args, eb);
                }
            }
            StmtKind::Match { scrutinee, arms } => {
                self.walk_expr(mono_id, type_args, scrutinee);
                let bodies: Vec<StmtId> = self
                    .ast
                    .match_arm_slice(arms)
                    .iter()
                    .map(|aid| self.ast.match_arms.body()[aid.index()])
                    .collect();
                for body in bodies {
                    self.walk_stmt(mono_id, type_args, body);
                }
            }
            StmtKind::Select { arms } => {
                let arm_ids: Vec<_> = self.ast.select_arm_slice(arms).to_vec();
                for aid in arm_ids {
                    match self.ast.select_arms.kind()[aid.index()] {
                        mink_ast::SelectArmKind::Recv { chan, .. } => {
                            self.walk_expr(mono_id, type_args, chan);
                        }
                        mink_ast::SelectArmKind::Send { chan, value } => {
                            self.walk_expr(mono_id, type_args, chan);
                            self.walk_expr(mono_id, type_args, value);
                        }
                        mink_ast::SelectArmKind::Default => {}
                    }
                    let body = self.ast.select_arms.body()[aid.index()];
                    self.walk_stmt(mono_id, type_args, body);
                }
            }
            StmtKind::For {
                init,
                cond,
                post,
                body,
            } => {
                if let Some(i) = init {
                    self.walk_stmt(mono_id, type_args, i);
                }
                if let Some(c) = cond {
                    self.walk_expr(mono_id, type_args, c);
                }
                self.walk_stmt(mono_id, type_args, body);
                if let Some(p) = post {
                    self.walk_stmt(mono_id, type_args, p);
                }
            }
            StmtKind::ForRange { iter, body, .. } => {
                self.walk_expr(mono_id, type_args, iter);
                self.walk_stmt(mono_id, type_args, body);
            }
            StmtKind::Return(expr) => {
                if let Some(e) = expr {
                    self.walk_expr(mono_id, type_args, e);
                }
            }
            StmtKind::Break | StmtKind::Continue | StmtKind::MacroCall { .. } | StmtKind::Error => {
            }
        }
    }

    fn walk_expr(&mut self, mono_id: MonoFuncId, type_args: &[TyId], id: ExprId) {
        if let Some(coercion) = self.typed.expr_interface_coercions[id.index()] {
            let concrete_ty = substitute_ty(
                &mut self.typed.types,
                coercion.concrete_ty,
                type_args,
                &self.typed.impls,
            );
            let vtable_id = self.ensure_vtable(coercion.interface, concrete_ty);
            self.coercion_vtables.insert((mono_id, id), vtable_id);
        }

        match self.ast.expr_kind(id) {
            ExprKind::IntLit(_)
            | ExprKind::FloatLit(_)
            | ExprKind::BoolLit(_)
            | ExprKind::StrLit(_)
            | ExprKind::SelfValue
            | ExprKind::MacroCall { .. }
            | ExprKind::Error => {}
            ExprKind::Ident(_) => {
                if let Some(Resolution::Func(fid)) = self.typed.expr_resolutions[id.index()]
                    && self.typed.functions[fid.index()].type_params.is_empty()
                {
                    let target = self.ensure_func(fid, Vec::new());
                    self.call_targets.insert((mono_id, id), target);
                }
            }
            ExprKind::GenericInst { base, .. } => {
                if let Some(Resolution::Func(fid)) = self.typed.expr_resolutions[id.index()] {
                    let raw_args = self.typed.expr_call_type_args[id.index()].clone();
                    let sub_args: Vec<TyId> = raw_args
                        .into_iter()
                        .map(|t| {
                            substitute_ty(&mut self.typed.types, t, type_args, &self.typed.impls)
                        })
                        .collect();
                    let target = self.ensure_func(fid, sub_args);
                    self.call_targets.insert((mono_id, id), target);
                } else {
                    self.walk_expr(mono_id, type_args, base);
                }
            }
            ExprKind::Unary { operand, .. } | ExprKind::Recv(operand) | ExprKind::Try(operand) => {
                self.walk_expr(mono_id, type_args, operand);
            }
            ExprKind::Binary { lhs, rhs, .. } => {
                self.walk_expr(mono_id, type_args, lhs);
                self.walk_expr(mono_id, type_args, rhs);
            }
            ExprKind::Field { base, .. } => {
                if let Some(Resolution::Func(fid)) = self.typed.expr_resolutions[id.index()]
                    && self.typed.functions[fid.index()].type_params.is_empty()
                {
                    let target = self.ensure_func(fid, Vec::new());
                    self.call_targets.insert((mono_id, id), target);
                } else {
                    self.walk_expr(mono_id, type_args, base);
                }
            }
            ExprKind::TupleIndex { base, .. } => {
                self.walk_expr(mono_id, type_args, base);
            }
            ExprKind::SliceLit { elems, .. } => {
                let ids: Vec<ExprId> = self.ast.expr_slice(elems).to_vec();
                for e in ids {
                    self.walk_expr(mono_id, type_args, e);
                }
            }
            ExprKind::MapLit { entries, .. } => {
                let pairs: Vec<(ExprId, ExprId)> = self
                    .ast
                    .map_entry_slice(entries)
                    .iter()
                    .map(|eid| {
                        (
                            self.ast.map_entries.key()[eid.index()],
                            self.ast.map_entries.value()[eid.index()],
                        )
                    })
                    .collect();
                for (k, v) in pairs {
                    self.walk_expr(mono_id, type_args, k);
                    self.walk_expr(mono_id, type_args, v);
                }
            }
            ExprKind::Make { cap, .. } => {
                if let Some(c) = cap {
                    self.walk_expr(mono_id, type_args, c);
                }
            }
            ExprKind::Index { base, index } => {
                self.walk_expr(mono_id, type_args, base);
                self.walk_expr(mono_id, type_args, index);
            }
            ExprKind::Slice { base, low, high } => {
                self.walk_expr(mono_id, type_args, base);
                if let Some(lo) = low {
                    self.walk_expr(mono_id, type_args, lo);
                }
                if let Some(hi) = high {
                    self.walk_expr(mono_id, type_args, hi);
                }
            }
            ExprKind::Tuple(elems) => {
                let ids: Vec<ExprId> = self.ast.expr_slice(elems).to_vec();
                for e in ids {
                    self.walk_expr(mono_id, type_args, e);
                }
            }
            ExprKind::StructLit { fields, .. } => {
                let vals: Vec<ExprId> = self
                    .ast
                    .field_init_slice(fields)
                    .iter()
                    .map(|fid| self.ast.field_inits.value()[fid.index()])
                    .collect();
                for v in vals {
                    self.walk_expr(mono_id, type_args, v);
                }
            }
            ExprKind::Call { callee, args } => {
                let is_direct_fn = self.typed.expr_enum_inits[id.index()].is_none()
                    && self.typed.expr_builtins[id.index()].is_none()
                    && matches!(
                        self.typed.expr_resolutions[id.index()],
                        Some(Resolution::Func(_))
                    );
                if !is_direct_fn
                    && self.typed.expr_enum_inits[id.index()].is_none()
                    && self.typed.expr_builtins[id.index()].is_none()
                {
                    self.walk_expr(mono_id, type_args, callee);
                }
                let arg_ids: Vec<ExprId> = self.ast.expr_slice(args).to_vec();
                for a in arg_ids {
                    self.walk_expr(mono_id, type_args, a);
                }
                if is_direct_fn
                    && let Some(Resolution::Func(callee_fid)) =
                        self.typed.expr_resolutions[id.index()]
                {
                    let raw_call_args = self.typed.expr_call_type_args[id.index()].clone();
                    let sub_call_args: Vec<TyId> = raw_call_args
                        .into_iter()
                        .map(|t| {
                            substitute_ty(&mut self.typed.types, t, type_args, &self.typed.impls)
                        })
                        .collect();
                    let target = self.ensure_func(callee_fid, sub_call_args);
                    self.call_targets.insert((mono_id, id), target);
                }
            }
            ExprKind::Closure { .. } => {
                if let Some(cfid) = self.typed.expr_closures[id.index()] {
                    let target = self.ensure_func(cfid, type_args.to_vec());
                    self.call_targets.insert((mono_id, id), target);
                }
            }
            ExprKind::MethodCall { receiver, args, .. } => {
                let is_enum_init = self.typed.expr_enum_inits[id.index()].is_some();
                let mc = self.typed.expr_method_calls[id.index()];
                if !is_enum_init
                    && mc.is_some_and(|m| m.receiver_mode != mink_sema::ReceiverMode::Static)
                {
                    self.walk_expr(mono_id, type_args, receiver);
                }
                let arg_ids: Vec<ExprId> = self.ast.expr_slice(args).to_vec();
                for a in arg_ids {
                    self.walk_expr(mono_id, type_args, a);
                }
                if let Some(fmt_info) = self.typed.expr_fmt_calls[id.index()].clone() {
                    for (arg_idx, conv) in fmt_info.arg_convs.into_iter().enumerate() {
                        match conv {
                            FmtArgConv::StringerDirect {
                                func,
                                type_args: raw_args,
                                ..
                            } => {
                                let sub_args: Vec<TyId> = raw_args
                                    .into_iter()
                                    .map(|t| {
                                        substitute_ty(
                                            &mut self.typed.types,
                                            t,
                                            type_args,
                                            &self.typed.impls,
                                        )
                                    })
                                    .collect();
                                let target = self.ensure_func(func, sub_args);
                                self.fmt_stringer_targets
                                    .insert((mono_id, id, arg_idx), target);
                            }
                            FmtArgConv::StringerBound {
                                param_ty,
                                interface,
                                ..
                            } => {
                                let concrete_recv = substitute_ty(
                                    &mut self.typed.types,
                                    param_ty,
                                    type_args,
                                    &self.typed.impls,
                                );
                                let (method_funcs, method_is_default, matched_args) =
                                    self.resolve_impl_methods(interface, concrete_recv);
                                let callee_fid = method_funcs[0];
                                let callee_args = if method_is_default[0] {
                                    vec![concrete_recv]
                                } else {
                                    matched_args
                                };
                                let target = self.ensure_func(callee_fid, callee_args);
                                self.fmt_stringer_targets
                                    .insert((mono_id, id, arg_idx), target);
                            }
                            _ => {}
                        }
                    }
                    return;
                }
                if !is_enum_init && let Some(mc) = mc {
                    match mc.dispatch {
                        MethodDispatch::Direct(callee_fid) => {
                            let raw_call_args = self.typed.expr_call_type_args[id.index()].clone();
                            let sub_call_args: Vec<TyId> = raw_call_args
                                .into_iter()
                                .map(|t| {
                                    substitute_ty(
                                        &mut self.typed.types,
                                        t,
                                        type_args,
                                        &self.typed.impls,
                                    )
                                })
                                .collect();
                            let target = self.ensure_func(callee_fid, sub_call_args);
                            self.call_targets.insert((mono_id, id), target);
                        }
                        MethodDispatch::InterfaceBound {
                            param_ty,
                            interface,
                            method_idx,
                        } => {
                            let concrete_recv = substitute_ty(
                                &mut self.typed.types,
                                param_ty,
                                type_args,
                                &self.typed.impls,
                            );
                            let (method_funcs, method_is_default, matched_args) =
                                self.resolve_impl_methods(interface, concrete_recv);
                            let idx = method_idx as usize;
                            let callee_fid = method_funcs[idx];
                            let callee_args = if method_is_default[idx] {
                                vec![concrete_recv]
                            } else {
                                matched_args
                            };
                            let target = self.ensure_func(callee_fid, callee_args);
                            self.call_targets.insert((mono_id, id), target);
                        }
                        MethodDispatch::Dynamic { .. } => {}
                    }
                }
            }
        }
    }
}
