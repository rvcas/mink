//! Worklist-driven monomorphization and vtable collection pass for Mink.
//!
//! Collects all reachable concrete function instantiations (including generic functions,
//! generic methods, bounded static interface dispatches, and interface default methods)
//! as well as every concrete `(Interface, ConcreteType)` vtable required by dynamic
//! fat-pointer coercions.

use std::collections::{HashMap, HashSet};

use mink_ast::{Ast, DeclId, ExprId, ExprKind, StmtId, StmtKind};
use mink_sema::{FmtArgConv, MethodDispatch, Resolution, TypedPackage};
use mink_span::{Interner, Span};
use mink_types::{
    FuncId, GlobalId, InterfaceId, TyId, TyKind,
    subst::{match_impl_target, substitute_ty_checked},
};

/// Maximum distinct monomorphizations allowed for any single generic function or method
/// before reporting an instantiation overflow (`E0417`) instead of diverging on polymorphic recursion.
const MAX_INSTS_PER_FUNC: usize = 2048;

/// Maximum type-nesting depth allowed in monomorphized type arguments or vtable concrete types
/// before reporting an instantiation overflow (`E0417`) instead of overflowing the stack.
const MAX_MONO_TYPE_DEPTH: usize = 128;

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

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ExternFuncId(pub u32);

impl ExternFuncId {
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
pub struct MonoExternFunc {
    pub id: ExternFuncId,
    pub orig_func: FuncId,
    pub name: String,
    pub c_link_name: String,
    pub link_libs: Vec<String>,
    pub params: Vec<TyId>,
    pub return_ty: TyId,
    pub span: Span,
}

#[derive(Debug, Clone)]
pub struct VtableSpec {
    pub id: VtableId,
    pub name: String,
    pub interface: InterfaceId,
    pub concrete_ty: TyId,
    /// Monomorphized own method implementations in `InterfaceDef.methods` order.
    pub methods: Vec<MonoFuncId>,
    /// Transitive super-vtable IDs in `InterfaceDef.all_super_interfaces` order.
    pub super_vtables: Vec<VtableId>,
}

/// Synthetic `MonoFuncId` key used in `MonoPlan::{call_targets, coercion_vtables, fmt_stringer_targets}`
/// for expressions lowered inside `__mink_pkg_init` (global initializers).
/// Never indexes into `MonoPlan.functions`.
pub const GLOBAL_INIT_MONO_ID: MonoFuncId = MonoFuncId(u32::MAX);

#[derive(Debug, Clone)]
pub struct MonoGlobal {
    pub id: GlobalId,
    pub orig_global: GlobalId,
    pub link_name: String,
    pub ty: TyId,
    pub init: ExprId,
    pub span: Span,
}

#[derive(Debug)]
pub struct MonoPlan {
    pub functions: Vec<MonoFunc>,
    pub extern_funcs: Vec<MonoExternFunc>,
    /// Deduplicated `#[link(name = "...")]` library names from all reachable `extern_funcs`
    /// (first-seen declaration order).
    pub link_libs: Vec<String>,
    pub globals: Vec<MonoGlobal>,
    /// Topological initialization order (indices into `MonoPlan.globals`).
    /// Empty whenever no globals are reachable/present (zero impact on macro JIT or global-free programs).
    pub global_init_order: Vec<GlobalId>,
    /// Maps `TypedPackage` `GlobalId` -> dense `MonoPlan` `GlobalId`.
    pub global_id_map: HashMap<GlobalId, GlobalId>,
    pub vtables: Vec<VtableSpec>,
    /// Concrete callee for each direct or statically-bound call inside a monomorphized function.
    pub call_targets: HashMap<(MonoFuncId, ExprId), MonoFuncId>,
    /// Reachable direct `Call` or static `MethodCall` (`pkg.CFn(...)`) targeting an `extern "C"` function.
    pub extern_call_targets: HashMap<(MonoFuncId, ExprId), ExternFuncId>,
    /// Reachable `Ident` / `Field` expression referencing an `extern "C"` function as a first-class fn value.
    pub extern_value_targets: HashMap<(MonoFuncId, ExprId), ExternFuncId>,
    /// Reachable `ExternFuncId`s requiring a synthetic MIR wrapper (used as fn value or `go` target),
    /// in deterministic first-seen order.
    pub extern_wrappers_needed: Vec<ExternFuncId>,
    /// Vtable required by an interface coercion expression inside a monomorphized function.
    pub coercion_vtables: HashMap<(MonoFuncId, ExprId), VtableId>,
    /// Concrete `fmt.Stringer.String` method target for each formatted argument index.
    pub fmt_stringer_targets: HashMap<(MonoFuncId, ExprId, usize), MonoFuncId>,
    /// Spans where associated type substitution exceeded cycle/depth/step limits during monomorphization.
    pub assoc_overflows: Vec<Span>,
    /// Functions or interfaces whose monomorphization exceeded instantiation or type-nesting limits
    /// (e.g. unbounded polymorphic recursion `self.Poly[*U](...)`).
    pub inst_overflows: Vec<(String, Span)>,
}

/// Computes the complete [`MonoPlan`] for `typed`, starting from all non-generic functions
/// and transitively specializing generic calls, bounded interface calls, default methods,
/// and dynamic interface vtables.
pub fn monomorphize(ast: &Ast, typed: &mut TypedPackage, interner: &Interner) -> MonoPlan {
    monomorphize_impl(ast, typed, interner, None)
}

/// Computes a [`MonoPlan`] seeded strictly from the top-level declarations in `root_decls`
/// (used by compile-time macro JIT so unreachable runtime functions/impls stay dead).
pub fn monomorphize_roots(
    ast: &Ast,
    typed: &mut TypedPackage,
    interner: &Interner,
    root_decls: &HashSet<DeclId>,
) -> MonoPlan {
    monomorphize_impl(ast, typed, interner, Some(root_decls))
}

fn monomorphize_impl(
    ast: &Ast,
    typed: &mut TypedPackage,
    interner: &Interner,
    root_decls: Option<&HashSet<DeclId>>,
) -> MonoPlan {
    let mut collector = Collector {
        ast,
        typed,
        interner,
        functions: Vec::new(),
        extern_funcs: Vec::new(),
        extern_map: HashMap::new(),
        link_libs: Vec::new(),
        seen_link_libs: HashSet::new(),
        globals: Vec::new(),
        global_init_order: Vec::new(),
        global_id_map: HashMap::new(),
        used_global_names: HashSet::new(),
        func_map: HashMap::new(),
        used_func_names: HashSet::new(),
        reserved_top_level: HashMap::new(),
        vtables: Vec::new(),
        vtable_map: HashMap::new(),
        used_vtable_names: HashSet::new(),
        call_targets: HashMap::new(),
        extern_call_targets: HashMap::new(),
        extern_value_targets: HashMap::new(),
        extern_wrappers_needed: Vec::new(),
        seen_extern_wrappers: HashSet::new(),
        coercion_vtables: HashMap::new(),
        fmt_stringer_targets: HashMap::new(),
        assoc_overflows: Vec::new(),
        inst_counts: HashMap::new(),
        overflowed_funcs: HashSet::new(),
        overflowed_ifaces: HashSet::new(),
        inst_overflows: Vec::new(),
        ty_depth_memo: HashMap::new(),
    };

    // Reserve exact un-suffixed link names for all non-generic, non-std top-level
    // functions (`main`, `Run`, `Test*`, macro entrypoints, etc.) so methods or
    // generic specializations sharing the same raw symbol name are disambiguated
    // without disturbing top-level entrypoints or existing MonoFuncId ordering.
    let fn_count = collector.typed.functions.len();
    for idx in 0..fn_count {
        let sig = &collector.typed.functions[idx];
        let should_reserve = if let Some(roots) = root_decls {
            !sig.is_closure && !sig.is_extern() && roots.contains(&sig.decl)
        } else {
            let is_std = collector
                .ast
                .packages
                .get(sig.pkg.index())
                .is_some_and(|p| p.import_path.starts_with("std/"));
            sig.type_params.is_empty()
                && !sig.is_closure
                && !sig.is_extern()
                && !is_std
                && sig.owner_ty.is_none()
                && sig.impl_id.is_none()
        };
        if should_reserve {
            collector
                .reserved_top_level
                .entry(sig.link_name.clone())
                .or_insert(FuncId(idx as u32));
        }
    }

    // Seed with either `root_decls` (macro JIT mode) or all non-generic non-std functions
    // in declaration order so user functions preserve their exact link names and indices
    // while unused `std/*` functions and unused `extern "C"` decls stay dead.
    for idx in 0..fn_count {
        let sig = &collector.typed.functions[idx];
        let should_seed = if let Some(roots) = root_decls {
            !sig.is_closure && !sig.is_extern() && roots.contains(&sig.decl)
        } else {
            let is_std = collector
                .ast
                .packages
                .get(sig.pkg.index())
                .is_some_and(|p| p.import_path.starts_with("std/"));
            sig.type_params.is_empty() && !sig.is_closure && !sig.is_extern() && !is_std
        };
        if should_seed {
            let name_span = collector.typed.functions[idx].name_span;
            collector.ensure_func(FuncId(idx as u32), Vec::new(), name_span);
        }
    }

    // In normal compilation mode, seed package global initializers BEFORE the worklist
    // so every generic callee, closure, std helper, or vtable reachable from a global
    // initializer is monomorphized even if `main()` only reads the global.
    // In macro JIT mode (`root_decls.is_some()`), globals are forbidden (`E0419`), so
    // we emit ZERO globals and ZERO `GLOBAL_ROOTS`.
    if root_decls.is_none() {
        let init_order = collector.typed.global_init_order.clone();
        for orig_gid in init_order {
            let (raw_link_name, g_ty, g_init, g_span) = {
                let g = &collector.typed.globals[orig_gid.index()];
                let Some(init_expr) = g.init else {
                    continue;
                };
                (g.link_name.clone(), g.ty, init_expr, g.name_span)
            };
            let mut link_name = raw_link_name;
            if !collector.used_global_names.insert(link_name.clone()) {
                let mut suffix = 1u32;
                loop {
                    let cand = format!("{link_name}__{suffix}");
                    if collector.used_global_names.insert(cand.clone()) {
                        link_name = cand;
                        break;
                    }
                    suffix += 1;
                }
            }
            let mono_gid = GlobalId(collector.globals.len() as u32);
            collector.global_id_map.insert(orig_gid, mono_gid);
            collector.globals.push(MonoGlobal {
                id: mono_gid,
                orig_global: orig_gid,
                link_name,
                ty: g_ty,
                init: g_init,
                span: g_span,
            });
            collector.global_init_order.push(mono_gid);
            collector.walk_expr(GLOBAL_INIT_MONO_ID, &[], g_init);
        }
    }

    let mut cursor = 0usize;
    while cursor < collector.functions.len() && collector.inst_overflows.is_empty() {
        let mono_id = MonoFuncId(cursor as u32);
        let orig_func = collector.functions[cursor].orig_func;
        let type_args = collector.functions[cursor].type_args.clone();
        let Some(body) = collector.typed.functions[orig_func.index()].body else {
            cursor += 1;
            continue;
        };
        collector.walk_stmt(mono_id, &type_args, body);
        cursor += 1;
    }

    MonoPlan {
        functions: collector.functions,
        extern_funcs: collector.extern_funcs,
        link_libs: collector.link_libs,
        globals: collector.globals,
        global_init_order: collector.global_init_order,
        global_id_map: collector.global_id_map,
        vtables: collector.vtables,
        call_targets: collector.call_targets,
        extern_call_targets: collector.extern_call_targets,
        extern_value_targets: collector.extern_value_targets,
        extern_wrappers_needed: collector.extern_wrappers_needed,
        coercion_vtables: collector.coercion_vtables,
        fmt_stringer_targets: collector.fmt_stringer_targets,
        assoc_overflows: collector.assoc_overflows,
        inst_overflows: collector.inst_overflows,
    }
}

struct Collector<'a> {
    ast: &'a Ast,
    typed: &'a mut TypedPackage,
    interner: &'a Interner,
    functions: Vec<MonoFunc>,
    extern_funcs: Vec<MonoExternFunc>,
    extern_map: HashMap<FuncId, ExternFuncId>,
    link_libs: Vec<String>,
    seen_link_libs: HashSet<String>,
    globals: Vec<MonoGlobal>,
    global_init_order: Vec<GlobalId>,
    global_id_map: HashMap<GlobalId, GlobalId>,
    used_global_names: HashSet<String>,
    func_map: HashMap<(FuncId, Vec<TyId>), MonoFuncId>,
    used_func_names: HashSet<String>,
    reserved_top_level: HashMap<String, FuncId>,
    vtables: Vec<VtableSpec>,
    vtable_map: HashMap<(InterfaceId, TyId), VtableId>,
    used_vtable_names: HashSet<String>,
    call_targets: HashMap<(MonoFuncId, ExprId), MonoFuncId>,
    extern_call_targets: HashMap<(MonoFuncId, ExprId), ExternFuncId>,
    extern_value_targets: HashMap<(MonoFuncId, ExprId), ExternFuncId>,
    extern_wrappers_needed: Vec<ExternFuncId>,
    seen_extern_wrappers: HashSet<ExternFuncId>,
    coercion_vtables: HashMap<(MonoFuncId, ExprId), VtableId>,
    fmt_stringer_targets: HashMap<(MonoFuncId, ExprId, usize), MonoFuncId>,
    assoc_overflows: Vec<Span>,
    inst_counts: HashMap<FuncId, usize>,
    overflowed_funcs: HashSet<FuncId>,
    overflowed_ifaces: HashSet<InterfaceId>,
    inst_overflows: Vec<(String, Span)>,
    ty_depth_memo: HashMap<TyId, usize>,
}

impl<'a> Collector<'a> {
    fn record_assoc_overflow(&mut self, span: Span) {
        if !self.assoc_overflows.contains(&span) {
            self.assoc_overflows.push(span);
        }
    }

    fn ensure_extern(&mut self, orig_func: FuncId) -> ExternFuncId {
        if let Some(&existing) = self.extern_map.get(&orig_func) {
            return existing;
        }
        let sig = &self.typed.functions[orig_func.index()];
        let ext = sig
            .extern_info
            .as_ref()
            .expect("ensure_extern called on non-extern function");
        let id = ExternFuncId(self.extern_funcs.len() as u32);
        let name = self.interner.resolve(sig.name).to_owned();
        let c_link_name = ext.c_link_name.clone();
        let link_libs = ext.link_libs.clone();
        for lib in &link_libs {
            if self.seen_link_libs.insert(lib.clone()) {
                self.link_libs.push(lib.clone());
            }
        }
        let params: Vec<TyId> = sig.params.iter().map(|&(_, t, _)| t).collect();
        let return_ty = sig.return_ty;
        let span = sig.name_span;
        self.extern_funcs.push(MonoExternFunc {
            id,
            orig_func,
            name,
            c_link_name,
            link_libs,
            params,
            return_ty,
            span,
        });
        self.extern_map.insert(orig_func, id);
        id
    }

    fn mark_extern_wrapper_needed(&mut self, id: ExternFuncId) {
        if self.seen_extern_wrappers.insert(id) {
            self.extern_wrappers_needed.push(id);
        }
    }

    fn ty_depth(&mut self, ty: TyId, remaining: usize) -> usize {
        if let Some(&d) = self.ty_depth_memo.get(&ty) {
            return d;
        }
        let max_child = match self.typed.types.kind(ty).clone() {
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
            | TyKind::IntVar(_)
            | TyKind::FloatVar(_)
            | TyKind::TypeVar(_)
            | TyKind::Error => {
                self.ty_depth_memo.insert(ty, 0);
                return 0;
            }
            _ if remaining == 0 => return MAX_MONO_TYPE_DEPTH + 1,
            TyKind::Ptr(a)
            | TyKind::Slice(a)
            | TyKind::Array(a, _)
            | TyKind::Chan(a)
            | TyKind::Option(a)
            | TyKind::Assoc { base: a, .. } => self.ty_depth(a, remaining - 1),
            TyKind::Map(a, b) | TyKind::Result(a, b) => {
                let da = self.ty_depth(a, remaining - 1);
                if da > MAX_MONO_TYPE_DEPTH {
                    da
                } else {
                    da.max(self.ty_depth(b, remaining - 1))
                }
            }
            TyKind::Struct(_, args)
            | TyKind::Enum(_, args)
            | TyKind::Newtype(_, args)
            | TyKind::Tuple(args) => {
                let mut m = 0usize;
                for a in args {
                    m = m.max(self.ty_depth(a, remaining - 1));
                    if m > MAX_MONO_TYPE_DEPTH {
                        break;
                    }
                }
                m
            }
            TyKind::Func { params, ret, .. } => {
                let mut m = self.ty_depth(ret, remaining - 1);
                for p in params {
                    if m > MAX_MONO_TYPE_DEPTH {
                        break;
                    }
                    m = m.max(self.ty_depth(p, remaining - 1));
                }
                m
            }
        };
        let depth = (max_child + 1).min(MAX_MONO_TYPE_DEPTH + 1);
        if depth <= MAX_MONO_TYPE_DEPTH || remaining == MAX_MONO_TYPE_DEPTH {
            self.ty_depth_memo.insert(ty, depth);
        }
        depth
    }

    fn ty_exceeds_depth(&mut self, ty: TyId) -> bool {
        self.ty_depth(ty, MAX_MONO_TYPE_DEPTH) > MAX_MONO_TYPE_DEPTH
    }

    fn sub_ty_args(
        &mut self,
        raw_args: Vec<TyId>,
        type_args: &[TyId],
        span: Span,
    ) -> Option<Vec<TyId>> {
        let mut out = Vec::with_capacity(raw_args.len());
        for t in raw_args {
            let (sub, overflowed) =
                substitute_ty_checked(&mut self.typed.types, t, type_args, &self.typed.impls);
            if overflowed {
                self.record_assoc_overflow(span);
                return None;
            }
            out.push(sub);
        }
        Some(out)
    }
    fn ensure_func(
        &mut self,
        orig_func: FuncId,
        type_args: Vec<TyId>,
        call_span: Span,
    ) -> Option<MonoFuncId> {
        debug_assert_eq!(
            type_args.len(),
            self.typed.functions[orig_func.index()].type_params.len(),
            "mink-mono: type arg arity mismatch for function `{}`",
            self.typed.functions[orig_func.index()].link_name
        );
        let key = (orig_func, type_args.clone());
        if let Some(&id) = self.func_map.get(&key) {
            return Some(id);
        }
        let count = self.inst_counts.get(&orig_func).copied().unwrap_or(0);
        let too_deep = type_args.iter().any(|&t| self.ty_exceeds_depth(t));
        if count >= MAX_INSTS_PER_FUNC || too_deep {
            if self.overflowed_funcs.insert(orig_func) {
                let name = self
                    .interner
                    .resolve(self.typed.functions[orig_func.index()].name)
                    .to_owned();
                self.inst_overflows.push((name, call_span));
            }
            return None;
        }
        *self.inst_counts.entry(orig_func).or_insert(0) += 1;

        let base_name = &self.typed.functions[orig_func.index()].link_name;
        let base_candidate = if type_args.is_empty() {
            base_name.clone()
        } else {
            let mangled_args: Vec<String> = type_args
                .iter()
                .map(|&t| {
                    self.typed.types.mangle(
                        t,
                        &self.typed.structs,
                        &self.typed.enums,
                        &self.typed.newtypes,
                        &self.typed.interfaces,
                        &self.ast.packages,
                        self.interner,
                    )
                })
                .collect();
            format!("{base_name}__{}", mangled_args.join("__"))
        };
        let id = MonoFuncId(self.functions.len() as u32);
        let mut link_name = base_candidate.clone();
        let mut disambig = 1u32;
        loop {
            let reserved_for_other = self
                .reserved_top_level
                .get(&link_name)
                .is_some_and(|&owner| owner != orig_func || !type_args.is_empty());
            if !reserved_for_other && self.used_func_names.insert(link_name.clone()) {
                break;
            }
            link_name = format!("{base_candidate}__m{disambig}");
            disambig += 1;
        }
        self.functions.push(MonoFunc {
            id,
            orig_func,
            type_args,
            link_name,
        });
        self.func_map.insert(key, id);
        Some(id)
    }

    fn ensure_vtable(
        &mut self,
        interface: InterfaceId,
        concrete_ty: TyId,
        span: Span,
    ) -> Option<VtableId> {
        let key = (interface, concrete_ty);
        if let Some(&id) = self.vtable_map.get(&key) {
            return Some(id);
        }
        if self.ty_exceeds_depth(concrete_ty) {
            if self.overflowed_ifaces.insert(interface) {
                let name = self
                    .interner
                    .resolve(self.typed.interfaces[interface.index()].name)
                    .to_owned();
                self.inst_overflows.push((name, span));
            }
            return None;
        }
        // Recursively instantiate all transitive super-vtables BEFORE allocating `id` so
        // `super_vt_id.index() < sub_vt_id.index()` always holds (topological order + diamond dedup).
        let all_supers: Vec<InterfaceId> = self.typed.interfaces[interface.index()]
            .all_super_interfaces
            .clone();
        let mut super_vtables = Vec::with_capacity(all_supers.len());
        for super_iid in all_supers {
            super_vtables.push(self.ensure_vtable(super_iid, concrete_ty, span)?);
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
            methods.push(self.ensure_func(fid, args, span)?);
        }

        let iface_def = &self.typed.interfaces[interface.index()];
        let raw_iface = self.interner.resolve(iface_def.name);
        let iface_ip = self
            .ast
            .packages
            .get(iface_def.pkg.index())
            .map(|p| p.import_path.as_str())
            .unwrap_or("");
        let iface_mangled = mink_types::qualify_nominal_name(iface_def.pkg, iface_ip, raw_iface);
        let ty_mangled = self.typed.types.mangle(
            concrete_ty,
            &self.typed.structs,
            &self.typed.enums,
            &self.typed.newtypes,
            &self.typed.interfaces,
            &self.ast.packages,
            self.interner,
        );
        let id = VtableId(self.vtables.len() as u32);
        let base_name = format!("__vtable_{iface_mangled}__{ty_mangled}");
        let mut name = base_name.clone();
        let mut disambig = 1u32;
        while !self.used_vtable_names.insert(name.clone()) {
            name = format!("{base_name}__v{disambig}");
            disambig += 1;
        }
        self.vtables.push(VtableSpec {
            id,
            name,
            interface,
            concrete_ty,
            methods,
            super_vtables,
        });
        self.vtable_map.insert(key, id);
        Some(id)
    }

    fn resolve_impl_methods(
        &self,
        interface: InterfaceId,
        concrete_ty: TyId,
    ) -> (Vec<FuncId>, Vec<bool>, Vec<TyId>) {
        for imp in &self.typed.impls {
            if imp.interface != interface || imp.target_ty == TyId::ERROR {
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
            StmtKind::MultiShortVarDecl { values, .. } => {
                let ids: Vec<ExprId> = self.ast.expr_slice(values).to_vec();
                for v in ids {
                    self.walk_expr(mono_id, type_args, v);
                }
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
            StmtKind::MultiAssign { targets, values } => {
                let tids: Vec<ExprId> = self.ast.expr_slice(targets).to_vec();
                for t in tids {
                    self.walk_expr(mono_id, type_args, t);
                }
                let vids: Vec<ExprId> = self.ast.expr_slice(values).to_vec();
                for v in vids {
                    self.walk_expr(mono_id, type_args, v);
                }
            }
            StmtKind::Expr(expr) | StmtKind::Defer { expr } => {
                self.walk_expr(mono_id, type_args, expr);
            }
            StmtKind::Go { expr } => {
                self.walk_expr(mono_id, type_args, expr);
                if let Some(&ext_id) = self.extern_call_targets.get(&(mono_id, expr)) {
                    self.mark_extern_wrapper_needed(ext_id);
                }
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
                let arm_items: Vec<(Option<ExprId>, StmtId)> = self
                    .ast
                    .match_arm_slice(arms)
                    .iter()
                    .map(|aid| {
                        (
                            self.ast.match_arms.guard()[aid.index()],
                            self.ast.match_arms.body()[aid.index()],
                        )
                    })
                    .collect();
                for (guard, body) in arm_items {
                    if let Some(guard_expr) = guard {
                        self.walk_expr(mono_id, type_args, guard_expr);
                    }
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
            StmtKind::Labeled { body, .. } => {
                self.walk_stmt(mono_id, type_args, body);
            }
            StmtKind::Return(expr) => {
                if let Some(e) = expr {
                    self.walk_expr(mono_id, type_args, e);
                }
            }
            StmtKind::Break(_)
            | StmtKind::Continue(_)
            | StmtKind::MacroCall { .. }
            | StmtKind::Error => {}
        }
    }

    fn walk_expr(&mut self, mono_id: MonoFuncId, type_args: &[TyId], id: ExprId) {
        if let Some(mink_sema::InterfaceCoercion::Box {
            interface,
            concrete_ty: raw_concrete_ty,
            ..
        }) = self.typed.expr_interface_coercions[id.index()]
        {
            let (concrete_ty, overflowed) = substitute_ty_checked(
                &mut self.typed.types,
                raw_concrete_ty,
                type_args,
                &self.typed.impls,
            );
            if overflowed {
                self.record_assoc_overflow(self.ast.expr_span(id));
            } else if let Some(vtable_id) =
                self.ensure_vtable(interface, concrete_ty, self.ast.expr_span(id))
            {
                self.coercion_vtables.insert((mono_id, id), vtable_id);
            }
        }
        if let Some(vinfo) = self.typed.expr_variadic_calls[id.index()] {
            let (_, overflowed) = substitute_ty_checked(
                &mut self.typed.types,
                vinfo.elem_ty,
                type_args,
                &self.typed.impls,
            );
            if overflowed {
                self.record_assoc_overflow(self.ast.expr_span(id));
            }
        }
        if let Some(idx_inst) = self.typed.expr_index_insts[id.index()].clone() {
            let span = self.ast.expr_span(id);
            let mut tys = vec![idx_inst.index_ty];
            idx_inst.index_expr.visit_tys(&mut |t| tys.push(t));
            for ty in tys {
                let (_, overflowed) =
                    substitute_ty_checked(&mut self.typed.types, ty, type_args, &self.typed.impls);
                if overflowed {
                    self.record_assoc_overflow(span);
                }
            }
        }
        if let Some(fic) = self.typed.expr_field_index_calls[id.index()].clone() {
            let span = self.ast.expr_span(id);
            let mut tys = vec![fic.field_ty, fic.index_ty, fic.elem_ty];
            fic.index_expr.visit_tys(&mut |t| tys.push(t));
            for ty in tys {
                let (_, overflowed) =
                    substitute_ty_checked(&mut self.typed.types, ty, type_args, &self.typed.impls);
                if overflowed {
                    self.record_assoc_overflow(span);
                }
            }
        }

        match self.ast.expr_kind(id) {
            ExprKind::IntLit(_)
            | ExprKind::FloatLit(_)
            | ExprKind::BoolLit(_)
            | ExprKind::RuneLit(_)
            | ExprKind::StrLit(_)
            | ExprKind::SelfValue
            | ExprKind::SelfType
            | ExprKind::MacroCall { .. }
            | ExprKind::Error => {}
            ExprKind::Quote { parts, .. } => {
                for &pid in self.ast.quote_part_slice(parts) {
                    if let mink_ast::QuotePartKind::Unquote(expr) = self.ast.quote_part_kind(pid) {
                        self.walk_expr(mono_id, type_args, expr);
                    }
                }
            }
            ExprKind::Ident(_) => {
                if let Some(Resolution::Func(fid)) = self.typed.expr_resolutions[id.index()] {
                    if self.typed.functions[fid.index()].is_extern() {
                        let ext_id = self.ensure_extern(fid);
                        self.extern_value_targets.insert((mono_id, id), ext_id);
                        self.mark_extern_wrapper_needed(ext_id);
                    } else if self.typed.functions[fid.index()].type_params.is_empty()
                        && let Some(target) =
                            self.ensure_func(fid, Vec::new(), self.ast.expr_span(id))
                    {
                        self.call_targets.insert((mono_id, id), target);
                    }
                }
            }
            ExprKind::GenericInst { base, .. } => {
                if let Some(Resolution::Func(fid)) = self.typed.expr_resolutions[id.index()]
                    && !self.typed.functions[fid.index()].is_extern()
                {
                    let raw_args = self.typed.expr_call_type_args[id.index()].clone();
                    let span = self.ast.expr_span(id);
                    if let Some(sub_args) = self.sub_ty_args(raw_args, type_args, span)
                        && let Some(target) = self.ensure_func(fid, sub_args, span)
                    {
                        self.call_targets.insert((mono_id, id), target);
                    }
                } else {
                    self.walk_expr(mono_id, type_args, base);
                }
            }
            ExprKind::Unary { operand, .. }
            | ExprKind::Recv(operand)
            | ExprKind::Try(operand)
            | ExprKind::Spread(operand) => {
                self.walk_expr(mono_id, type_args, operand);
            }
            ExprKind::Binary { lhs, rhs, .. } => {
                self.walk_expr(mono_id, type_args, lhs);
                self.walk_expr(mono_id, type_args, rhs);
            }
            ExprKind::Field { base, .. } => {
                if let Some(Resolution::Func(fid)) = self.typed.expr_resolutions[id.index()] {
                    if self.typed.functions[fid.index()].is_extern() {
                        let ext_id = self.ensure_extern(fid);
                        self.extern_value_targets.insert((mono_id, id), ext_id);
                        self.mark_extern_wrapper_needed(ext_id);
                    } else if self.typed.functions[fid.index()].type_params.is_empty()
                        && let Some(target) =
                            self.ensure_func(fid, Vec::new(), self.ast.expr_span(id))
                    {
                        self.call_targets.insert((mono_id, id), target);
                    }
                } else {
                    self.walk_expr(mono_id, type_args, base);
                }
            }
            ExprKind::TupleIndex { base, .. } => {
                self.walk_expr(mono_id, type_args, base);
            }
            ExprKind::SliceLit { elems, .. } | ExprKind::ArrayLit { elems, .. } => {
                let ids: Vec<ExprId> = self.ast.expr_slice(elems).to_vec();
                for e in ids {
                    self.walk_expr(mono_id, type_args, e);
                }
            }
            ExprKind::ArrayRepeat { value, .. } => {
                self.walk_expr(mono_id, type_args, value);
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
                    if self.typed.functions[callee_fid.index()].is_extern() {
                        let ext_id = self.ensure_extern(callee_fid);
                        self.extern_call_targets.insert((mono_id, id), ext_id);
                    } else {
                        let raw_call_args = self.typed.expr_call_type_args[id.index()].clone();
                        let span = self.ast.expr_span(id);
                        if let Some(sub_call_args) =
                            self.sub_ty_args(raw_call_args, type_args, span)
                            && let Some(target) = self.ensure_func(callee_fid, sub_call_args, span)
                        {
                            self.call_targets.insert((mono_id, id), target);
                        }
                    }
                }
            }
            ExprKind::TypeConv { args, .. } => {
                let arg_ids: Vec<ExprId> = self.ast.expr_slice(args).to_vec();
                for a in arg_ids {
                    self.walk_expr(mono_id, type_args, a);
                }
            }
            ExprKind::Closure { .. } => {
                if let Some(cfid) = self.typed.expr_closures[id.index()]
                    && let Some(target) =
                        self.ensure_func(cfid, type_args.to_vec(), self.ast.expr_span(id))
                {
                    self.call_targets.insert((mono_id, id), target);
                }
            }
            ExprKind::MethodCall { receiver, args, .. } => {
                let is_enum_init = self.typed.expr_enum_inits[id.index()].is_some();
                let is_field_index_call = self.typed.expr_field_index_calls[id.index()].is_some();
                let mc = self.typed.expr_method_calls[id.index()];
                if (!is_enum_init
                    && mc.is_some_and(|m| m.receiver_mode != mink_sema::ReceiverMode::Static))
                    || is_field_index_call
                {
                    self.walk_expr(mono_id, type_args, receiver);
                }
                let arg_ids: Vec<ExprId> = self.ast.expr_slice(args).to_vec();
                for a in arg_ids {
                    self.walk_expr(mono_id, type_args, a);
                }
                if let Some(fmt_info) = self.typed.expr_fmt_calls[id.index()].clone() {
                    let expr_span = self.ast.expr_span(id);
                    for (arg_idx, conv) in fmt_info.arg_convs.into_iter().enumerate() {
                        match conv {
                            FmtArgConv::StringerDirect {
                                func,
                                type_args: raw_args,
                                ..
                            } => {
                                if let Some(sub_args) =
                                    self.sub_ty_args(raw_args, type_args, expr_span)
                                    && let Some(target) =
                                        self.ensure_func(func, sub_args, expr_span)
                                {
                                    self.fmt_stringer_targets
                                        .insert((mono_id, id, arg_idx), target);
                                }
                            }
                            FmtArgConv::StringerBound {
                                param_ty,
                                interface,
                                ..
                            } => {
                                let (concrete_recv, overflowed) = substitute_ty_checked(
                                    &mut self.typed.types,
                                    param_ty,
                                    type_args,
                                    &self.typed.impls,
                                );
                                if overflowed {
                                    self.record_assoc_overflow(expr_span);
                                    continue;
                                }
                                let (method_funcs, method_is_default, matched_args) =
                                    self.resolve_impl_methods(interface, concrete_recv);
                                let callee_fid = method_funcs[0];
                                let callee_args = if method_is_default[0] {
                                    vec![concrete_recv]
                                } else {
                                    matched_args
                                };
                                if let Some(target) =
                                    self.ensure_func(callee_fid, callee_args, expr_span)
                                {
                                    self.fmt_stringer_targets
                                        .insert((mono_id, id, arg_idx), target);
                                }
                            }
                            _ => {}
                        }
                    }
                    return;
                }
                if !is_enum_init && let Some(mc) = mc {
                    let expr_span = self.ast.expr_span(id);
                    match mc.dispatch {
                        MethodDispatch::Direct(callee_fid) => {
                            if self.typed.functions[callee_fid.index()].is_extern() {
                                let ext_id = self.ensure_extern(callee_fid);
                                self.extern_call_targets.insert((mono_id, id), ext_id);
                            } else {
                                let raw_call_args =
                                    self.typed.expr_call_type_args[id.index()].clone();
                                if let Some(sub_call_args) =
                                    self.sub_ty_args(raw_call_args, type_args, expr_span)
                                    && let Some(target) =
                                        self.ensure_func(callee_fid, sub_call_args, expr_span)
                                {
                                    self.call_targets.insert((mono_id, id), target);
                                }
                            }
                        }
                        MethodDispatch::InterfaceBound {
                            param_ty,
                            interface,
                            method_idx,
                        } => {
                            let (concrete_recv, overflowed) = substitute_ty_checked(
                                &mut self.typed.types,
                                param_ty,
                                type_args,
                                &self.typed.impls,
                            );
                            if overflowed {
                                self.record_assoc_overflow(expr_span);
                            } else {
                                let raw_method_args =
                                    self.typed.expr_call_type_args[id.index()].clone();
                                if let Some(sub_method_args) =
                                    self.sub_ty_args(raw_method_args, type_args, expr_span)
                                {
                                    let (method_funcs, method_is_default, matched_args) =
                                        self.resolve_impl_methods(interface, concrete_recv);
                                    let idx = method_idx as usize;
                                    let callee_fid = method_funcs[idx];
                                    let mut callee_args = if method_is_default[idx] {
                                        vec![concrete_recv]
                                    } else {
                                        matched_args
                                    };
                                    callee_args.extend(sub_method_args);
                                    if let Some(target) =
                                        self.ensure_func(callee_fid, callee_args, expr_span)
                                    {
                                        self.call_targets.insert((mono_id, id), target);
                                    }
                                }
                            }
                        }
                        MethodDispatch::Dynamic { .. } => {}
                    }
                }
            }
        }
    }
}
