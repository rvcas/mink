//! Interface resolution, object-safety analysis, `impl Interface for Type` verification,
//! cross-package orphan rule checking, default method registration, and bound satisfaction queries.

use std::collections::{HashMap, HashSet, VecDeque};

use mink_ast::{
    AssocTypeBindId, DeclId, DeclKind, IdxRange, ReceiverKind, TypeId, TypeKind, TypeParamId,
};
use mink_diagnostics::Diagnostic;
use mink_span::{PkgId, Span, Symbol};
use mink_types::{
    AssocTypeDef, FuncId, ImplId, InterfaceDef, InterfaceId, InterfaceImpl, InterfaceMethodDef,
    TyId, TyKind, TypeParamDef,
    subst::{match_impl_target, substitute_self_assoc_and_method_params},
};

use crate::{FuncSig, MacroItemKey, PackageChecker, TypeResolution, TypeScope};

#[derive(Debug, Clone)]
pub(crate) enum ImplMatch {
    /// Satisfied by an in-scope generic type parameter bound (`[T Bound]`).
    ParamBound,
    /// Satisfied by a concrete or generic `impl Interface for Target`.
    Impl {
        impl_id: ImplId,
        type_args: Vec<TyId>,
    },
}

pub(crate) struct PendingImpl {
    pub(crate) impl_id: ImplId,
    pub(crate) pkg: PkgId,
    pub(crate) iface_id: InterfaceId,
    pub(crate) assoc_bindings: IdxRange<AssocTypeBindId>,
    pub(crate) methods: IdxRange<DeclId>,
}

pub(crate) struct PendingImplTargetCheck {
    pub(crate) impl_id: ImplId,
    pub(crate) pkg: PkgId,
    pub(crate) iface_id: InterfaceId,
    pub(crate) target_span: Span,
}

impl<'a> PackageChecker<'a> {
    pub(crate) fn resolve_interface_ref(
        &mut self,
        pkg: PkgId,
        ty_id: TypeId,
    ) -> Option<InterfaceId> {
        let span = self.ast.type_span(ty_id);
        match self.ast.type_kind(ty_id) {
            TypeKind::Named(sym) => {
                if let Some(&iid) = self.interface_by_name.get(&(pkg, sym)) {
                    self.record_macro_dep(MacroItemKey::Interface(iid));
                    let iface_ty = self.types.interface_ty(iid);
                    self.record_type_res(ty_id, TypeResolution::Interface(iid), iface_ty);
                    return Some(iid);
                }
                if let Some(&aid) = self.alias_by_name.get(&(pkg, sym)) {
                    self.record_macro_dep(MacroItemKey::TypeAlias(aid));
                    if self.alias_has_type_params(aid) {
                        let s = self.interner.resolve(sym);
                        self.diagnostics.push(
                            Diagnostic::error(format!("`{s}` is not an interface"))
                                .with_code("E0255")
                                .with_label(
                                    span,
                                    "generic type alias cannot be used as an interface",
                                ),
                        );
                        return None;
                    }
                    let prev_defer = self.defer_interface_object_safety;
                    self.defer_interface_object_safety = true;
                    let target = self.ensure_alias_resolved(aid);
                    self.defer_interface_object_safety = prev_defer;
                    if target == TyId::ERROR {
                        return None;
                    }
                    if let TyKind::Interface(iid) = *self.types.kind(target) {
                        self.record_macro_dep(MacroItemKey::Interface(iid));
                        self.record_type_res(ty_id, TypeResolution::TypeAlias(aid), target);
                        return Some(iid);
                    }
                }
                let s = self.interner.resolve(sym);
                self.diagnostics.push(
                    Diagnostic::error(format!("`{s}` is not an interface"))
                        .with_code("E0255")
                        .with_label(span, "expected an interface name"),
                );
                None
            }
            TypeKind::Assoc { base, name, .. } => {
                if let TypeKind::Named(pkg_alias) = self.ast.type_kind(base)
                    && let Some(target_pkg) =
                        self.lookup_import(self.ast.type_span(base).file, pkg_alias)
                {
                    self.type_resolutions[base.index()] = Some(TypeResolution::Package(target_pkg));
                    if let Some(&iid) = self.interface_by_name.get(&(target_pkg, name)) {
                        self.record_macro_dep(MacroItemKey::Interface(iid));
                        self.check_exported(pkg, target_pkg, name, span, "interface");
                        let iface_ty = self.types.interface_ty(iid);
                        self.record_type_res(ty_id, TypeResolution::Interface(iid), iface_ty);
                        return Some(iid);
                    }
                    if let Some(&aid) = self.alias_by_name.get(&(target_pkg, name)) {
                        self.record_macro_dep(MacroItemKey::TypeAlias(aid));
                        self.check_exported(pkg, target_pkg, name, span, "type alias");
                        if !self.alias_has_type_params(aid) {
                            let prev_defer = self.defer_interface_object_safety;
                            self.defer_interface_object_safety = true;
                            let target = self.ensure_alias_resolved(aid);
                            self.defer_interface_object_safety = prev_defer;
                            if target == TyId::ERROR {
                                return None;
                            }
                            if let TyKind::Interface(iid) = *self.types.kind(target) {
                                self.record_macro_dep(MacroItemKey::Interface(iid));
                                self.record_type_res(ty_id, TypeResolution::TypeAlias(aid), target);
                                return Some(iid);
                            }
                        }
                    }
                    let s = self.interner.resolve(name);
                    let ps = self.pkg_name_str(target_pkg).to_owned();
                    self.diagnostics.push(
                        Diagnostic::error(format!("`{s}` is not an interface in package `{ps}`"))
                            .with_code("E0255")
                            .with_label(span, "expected an interface"),
                    );
                    return None;
                }
                self.diagnostics.push(
                    Diagnostic::error("expected an interface name")
                        .with_code("E0255")
                        .with_label(span, "expected an interface"),
                );
                None
            }
            TypeKind::Error => None,
            _ => {
                self.diagnostics.push(
                    Diagnostic::error("expected an interface name")
                        .with_code("E0255")
                        .with_label(span, "expected an interface"),
                );
                None
            }
        }
    }

    /// Populates `interfaces[idx].assoc_types` (names and spans only; requires zero type
    /// resolution) before `resolve_type_aliases` runs so generic type aliases like
    /// `type AliasItem[T Iter] = T.Item` can resolve associated-type projections.
    /// Duplicate associated-type diagnostics (`E0251`) remain in `resolve_interfaces` so
    /// diagnostic ordering and demand-driven deferral are preserved verbatim.
    pub(crate) fn collect_interface_assoc_types(&mut self) {
        for idx in 0..self.interfaces.len() {
            let decl_id = self.interfaces[idx].decl;
            let DeclKind::Interface { assoc_types, .. } = self.ast.decl_kind(decl_id) else {
                continue;
            };
            let mut assoc_defs = Vec::new();
            let mut seen_assocs: HashSet<Symbol> = HashSet::new();
            for &aid in self.ast.assoc_type_decl_slice(assoc_types) {
                let aname = self.ast.assoc_type_decls.name()[aid.index()];
                let aspan = self.ast.assoc_type_decls.name_span()[aid.index()];
                if seen_assocs.insert(aname) {
                    assoc_defs.push(AssocTypeDef {
                        name: aname,
                        span: aspan,
                    });
                }
            }
            self.interfaces[idx].assoc_types = assoc_defs;
        }
    }

    /// Returns `true` if `sub == target` or `sub` transitively embeds `target`.
    #[inline]
    pub(crate) fn interface_extends(&self, sub: InterfaceId, target: InterfaceId) -> bool {
        sub == target
            || self.interfaces[sub.index()]
                .all_super_interfaces
                .contains(&target)
    }

    /// Returns the super-vtable slot index of strict superinterface `target` on `sub`.
    #[inline]
    pub(crate) fn super_vtable_slot(&self, sub: InterfaceId, target: InterfaceId) -> Option<u32> {
        self.interfaces[sub.index()].super_vtable_slot(target)
    }

    /// Expands `bounds` with all transitively embedded superinterfaces in deterministic,
    /// duplicate-free order.
    pub(crate) fn expand_bounds_transitive(&self, bounds: &[InterfaceId]) -> Vec<InterfaceId> {
        let mut out = Vec::with_capacity(bounds.len());
        let mut seen = HashSet::with_capacity(bounds.len());
        for &iid in bounds {
            if seen.insert(iid) {
                out.push(iid);
            }
            for &sup in &self.interfaces[iid.index()].all_super_interfaces {
                if seen.insert(sup) {
                    out.push(sup);
                }
            }
        }
        out
    }

    /// Resolves embedded superinterfaces on every `interface` declaration, detects and prunes
    /// embedding cycles (`E0414`) via 3-color DFS so the superinterface graph is a strict DAG,
    /// computes `iface_topo_order` (superinterfaces before subinterfaces), and populates
    /// `super_interfaces` and `all_super_interfaces` (BFS, duplicate-free).
    pub(crate) fn resolve_interface_embeddings(&mut self) {
        let count = self.interfaces.len();
        let mut pkg_rank: HashMap<PkgId, usize> = HashMap::new();
        for (rank, &pkg) in self.pkg_dep_order.iter().enumerate() {
            pkg_rank.insert(pkg, rank);
        }
        let mut order: Vec<usize> = (0..count).collect();
        order.sort_by_key(|&idx| {
            (
                pkg_rank
                    .get(&self.interfaces[idx].pkg)
                    .copied()
                    .unwrap_or(usize::MAX),
                idx,
            )
        });

        // Step 1: Resolve raw embedded interface references per interface.
        let mut raw_edges: Vec<Vec<(InterfaceId, Span)>> = vec![Vec::new(); count];
        for &idx in &order {
            let iid = InterfaceId(idx as u32);
            let pkg = self.interfaces[idx].pkg;
            let decl_id = self.interfaces[idx].decl;
            let DeclKind::Interface { embedded, .. } = self.ast.decl_kind(decl_id) else {
                continue;
            };
            let embed_tys: Vec<TypeId> = self.ast.type_slice(embedded).to_vec();
            if embed_tys.is_empty() {
                continue;
            }
            let edges = self.with_deferred_item(MacroItemKey::Interface(iid), |this| {
                let mut seen: HashSet<InterfaceId> = HashSet::new();
                let mut out = Vec::with_capacity(embed_tys.len());
                for ty_id in embed_tys {
                    let span = this.ast.type_span(ty_id);
                    if let Some(sup_iid) = this.resolve_interface_ref(pkg, ty_id)
                        && seen.insert(sup_iid)
                    {
                        out.push((sup_iid, span));
                    }
                }
                out
            });
            raw_edges[idx] = edges;
        }

        // Step 2: 3-color DFS cycle detection + back-edge pruning + topological ordering.
        let mut state: Vec<u8> = vec![0; count]; // 0 = Unvisited, 1 = Visiting, 2 = Done
        let mut pruned_supers: Vec<Vec<InterfaceId>> = vec![Vec::new(); count];
        let mut topo_order: Vec<InterfaceId> = Vec::with_capacity(count);
        let mut cycle_diags: Vec<(InterfaceId, InterfaceId, Span)> = Vec::new();

        #[allow(clippy::too_many_arguments)]
        fn dfs(
            idx: usize,
            raw_edges: &[Vec<(InterfaceId, Span)>],
            state: &mut [u8],
            pruned_supers: &mut [Vec<InterfaceId>],
            topo_order: &mut Vec<InterfaceId>,
            cycle_diags: &mut Vec<(InterfaceId, InterfaceId, Span)>,
        ) {
            state[idx] = 1;
            let mut valid = Vec::with_capacity(raw_edges[idx].len());
            for &(sup_iid, span) in &raw_edges[idx] {
                let s_idx = sup_iid.index();
                if state[s_idx] == 1 {
                    cycle_diags.push((InterfaceId(idx as u32), sup_iid, span));
                } else {
                    valid.push(sup_iid);
                    if state[s_idx] == 0 {
                        dfs(
                            s_idx,
                            raw_edges,
                            state,
                            pruned_supers,
                            topo_order,
                            cycle_diags,
                        );
                    }
                }
            }
            pruned_supers[idx] = valid;
            state[idx] = 2;
            topo_order.push(InterfaceId(idx as u32));
        }

        for &idx in &order {
            if state[idx] == 0 {
                dfs(
                    idx,
                    &raw_edges,
                    &mut state,
                    &mut pruned_supers,
                    &mut topo_order,
                    &mut cycle_diags,
                );
            }
        }

        for (iid, sup_iid, embed_span) in cycle_diags {
            self.with_deferred_item(MacroItemKey::Interface(iid), |this| {
                let name = this.interner.resolve(this.interfaces[iid.index()].name);
                let sup_name = this.interner.resolve(this.interfaces[sup_iid.index()].name);
                let def_span = this.interfaces[iid.index()].name_span;
                this.diagnostics.push(
                    Diagnostic::error(format!("cyclic interface embedding involving `{name}`"))
                        .with_code("E0414")
                        .with_label(
                            embed_span,
                            format!("embedding `{sup_name}` creates a cycle"),
                        )
                        .with_secondary_label(def_span, "interface defined here"),
                );
            });
        }

        for (idx, supers) in pruned_supers.into_iter().enumerate() {
            self.interfaces[idx].super_interfaces = supers;
        }
        self.iface_topo_order = topo_order;

        // Step 3: Deterministic BFS transitive flattening (`all_super_interfaces`).
        for idx in 0..count {
            let iid = InterfaceId(idx as u32);
            let mut seen: HashSet<InterfaceId> = HashSet::new();
            seen.insert(iid);
            let mut queue: VecDeque<InterfaceId> = VecDeque::new();
            let mut all_supers: Vec<InterfaceId> = Vec::new();
            for &direct in &self.interfaces[idx].super_interfaces {
                if seen.insert(direct) {
                    queue.push_back(direct);
                    all_supers.push(direct);
                }
            }
            while let Some(cur) = queue.pop_front() {
                for &next in &self.interfaces[cur.index()].super_interfaces {
                    if seen.insert(next) {
                        queue.push_back(next);
                        all_supers.push(next);
                    }
                }
            }
            self.interfaces[idx].all_super_interfaces = all_supers;
        }
    }

    pub(crate) fn resolve_interfaces(&mut self) {
        let topo_order = self.iface_topo_order.clone();

        self.deferred_iface_value_refs.clear();
        self.defer_interface_object_safety = true;

        for iid in topo_order {
            let idx = iid.index();
            let pkg = self.interfaces[idx].pkg;
            let decl_id = self.interfaces[idx].decl;
            let iface_name = self.interfaces[idx].name;
            let iface_name_span = self.interfaces[idx].name_span;
            let DeclKind::Interface {
                assoc_types,
                methods,
                ..
            } = self.ast.decl_kind(decl_id)
            else {
                continue;
            };

            let all_supers = self.interfaces[idx].all_super_interfaces.clone();
            let direct_supers = self.interfaces[idx].super_interfaces.clone();

            self.current_resolving_interface = Some(iid);
            self.with_deferred_item(MacroItemKey::Interface(iid), |this| {
                let self_ty = this.types.param(0, this.self_sym);
                let mut assoc_map: HashMap<Symbol, TyId> = HashMap::new();
                let mut seen_assocs: HashMap<Symbol, Span> = HashMap::new();

                // Gather inherited associated types and methods from all strict superinterfaces.
                // Because `all_super_interfaces` is deduplicated by `InterfaceId` and each
                // interface stores only its own members, diamond inheritance visits the shared
                // ancestor once (zero false conflict), whereas unrelated superinterfaces defining
                // the same name have `origins.len() > 1` -> `E0415`.
                let mut inherited_assocs: HashMap<Symbol, Vec<(InterfaceId, Span)>> =
                    HashMap::new();
                let mut inherited_methods: HashMap<Symbol, Vec<(InterfaceId, Span)>> =
                    HashMap::new();
                let mut inherited_assoc_order: Vec<Symbol> = Vec::new();
                let mut inherited_method_order: Vec<Symbol> = Vec::new();
                for &sup_iid in &all_supers {
                    let sup = &this.interfaces[sup_iid.index()];
                    for a in &sup.assoc_types {
                        let entry = inherited_assocs.entry(a.name).or_insert_with(|| {
                            inherited_assoc_order.push(a.name);
                            Vec::new()
                        });
                        entry.push((sup_iid, a.span));
                    }
                    for m in &sup.methods {
                        let entry = inherited_methods.entry(m.name).or_insert_with(|| {
                            inherited_method_order.push(m.name);
                            Vec::new()
                        });
                        entry.push((sup_iid, m.name_span));
                    }
                }

                let sub_s = this.interner.resolve(iface_name).to_owned();
                for aname in inherited_assoc_order {
                    let origins = &inherited_assocs[&aname];
                    if origins.len() > 1 {
                        let a_s = this.interner.resolve(aname);
                        let i1 = this.interner.resolve(this.interfaces[origins[0].0.index()].name);
                        let i2 = this.interner.resolve(this.interfaces[origins[1].0.index()].name);
                        this.diagnostics.push(
                            Diagnostic::error(format!(
                                "conflicting inherited associated type `{a_s}` in interface `{sub_s}`: defined in both `{i1}` and `{i2}`"
                            ))
                            .with_code("E0415")
                            .with_label(iface_name_span, "conflicting superinterface members")
                            .with_secondary_label(origins[0].1, format!("defined in `{i1}` here"))
                            .with_secondary_label(origins[1].1, format!("defined in `{i2}` here")),
                        );
                    } else {
                        let origin_iid = origins[0].0;
                        let proj = this.types.assoc(self_ty, origin_iid, aname);
                        assoc_map.insert(aname, proj);
                    }
                }
                for mname in inherited_method_order {
                    let origins = &inherited_methods[&mname];
                    if origins.len() > 1 {
                        let m_s = this.interner.resolve(mname);
                        let i1 = this.interner.resolve(this.interfaces[origins[0].0.index()].name);
                        let i2 = this.interner.resolve(this.interfaces[origins[1].0.index()].name);
                        this.diagnostics.push(
                            Diagnostic::error(format!(
                                "conflicting inherited method `{m_s}` in interface `{sub_s}`: defined in both `{i1}` and `{i2}`"
                            ))
                            .with_code("E0415")
                            .with_label(iface_name_span, "conflicting superinterface members")
                            .with_secondary_label(origins[0].1, format!("defined in `{i1}` here"))
                            .with_secondary_label(origins[1].1, format!("defined in `{i2}` here")),
                        );
                    }
                }

                let assoc_ids: Vec<_> = this.ast.assoc_type_decl_slice(assoc_types).to_vec();
                for aid in assoc_ids {
                    let aname = this.ast.assoc_type_decls.name()[aid.index()];
                    let aspan = this.ast.assoc_type_decls.name_span()[aid.index()];
                    if let Some(&prev) = seen_assocs.get(&aname) {
                        let s = this.interner.resolve(aname);
                        this.diagnostics.push(
                            Diagnostic::error(format!("duplicate associated type `{s}`"))
                                .with_code("E0251")
                                .with_label(aspan, "redefined here")
                                .with_secondary_label(prev, "first declared here"),
                        );
                        continue;
                    }
                    if let Some(origins) = inherited_assocs.get(&aname) {
                        let s = this.interner.resolve(aname);
                        let sup_s = this
                            .interner
                            .resolve(this.interfaces[origins[0].0.index()].name);
                        this.diagnostics.push(
                            Diagnostic::error(format!(
                                "associated type `{s}` in interface `{sub_s}` conflicts with superinterface `{sup_s}`"
                            ))
                            .with_code("E0415")
                            .with_label(aspan, "conflicts with inherited associated type")
                            .with_secondary_label(origins[0].1, format!("defined in `{sup_s}` here")),
                        );
                        seen_assocs.insert(aname, aspan);
                        continue;
                    }
                    seen_assocs.insert(aname, aspan);
                    let proj = this.types.assoc(self_ty, iid, aname);
                    assoc_map.insert(aname, proj);
                }

                let iface_scope = TypeScope {
                    pkg,
                    params: vec![TypeParamDef {
                        index: 0,
                        name: this.self_sym,
                        span: iface_name_span,
                        bounds: vec![iid],
                    }],
                    self_ty: Some(self_ty),
                    impl_interface: None,
                    assoc_map,
                    local_consts: HashMap::new(),
                };

                let method_ids: Vec<DeclId> = this.ast.decl_slice(methods).to_vec();
                let mut resolved_methods = Vec::with_capacity(method_ids.len());
                let mut seen_methods: HashMap<Symbol, Span> = HashMap::new();

                for mid in method_ids {
                    let DeclKind::Func {
                        name,
                        name_span,
                        type_params,
                        receiver,
                        params,
                        return_type,
                        body,
                    } = this.ast.decl_kind(mid)
                    else {
                        continue;
                    };

                    if let Some(&prev) = seen_methods.get(&name) {
                        let s = this.interner.resolve(name);
                        this.diagnostics.push(
                            Diagnostic::error(format!("duplicate interface method `{s}`"))
                                .with_code("E0200")
                                .with_label(name_span, "redefined here")
                                .with_secondary_label(prev, "first declared here"),
                        );
                        continue;
                    }
                    if let Some(origins) = inherited_methods.get(&name) {
                        let s = this.interner.resolve(name);
                        let sup_s = this
                            .interner
                            .resolve(this.interfaces[origins[0].0.index()].name);
                        this.diagnostics.push(
                            Diagnostic::error(format!(
                                "method `{s}` in interface `{sub_s}` conflicts with superinterface `{sup_s}`"
                            ))
                            .with_code("E0415")
                            .with_label(name_span, "conflicts with inherited method")
                            .with_secondary_label(origins[0].1, format!("defined in `{sup_s}` here")),
                        );
                    }
                    seen_methods.insert(name, name_span);

                    let method_tparams = this.resolve_type_params(pkg, type_params, 1);
                    for tp in &method_tparams {
                        if tp.name == this.self_sym {
                            this.diagnostics.push(
                                Diagnostic::error("type parameter cannot be named `Self`")
                                    .with_code("E0259")
                                    .with_label(tp.span, "`Self` is a reserved type name"),
                            );
                        }
                    }
                    let mut method_params_scope = iface_scope.params.clone();
                    method_params_scope.extend(method_tparams.clone());
                    let method_scope = TypeScope {
                        pkg,
                        params: method_params_scope.clone(),
                        self_ty: iface_scope.self_ty,
                        impl_interface: None,
                        assoc_map: iface_scope.assoc_map.clone(),
                        local_consts: HashMap::new(),
                    };

                    let prev_proof = this.active_proof_item.replace(MacroItemKey::Decl(mid));
                    let param_ids: Vec<_> = this.ast.param_slice(params).to_vec();
                    let param_len = param_ids.len();
                    let mut param_sigs = Vec::with_capacity(param_len);
                    let mut variadic_elem: Option<TyId> = None;
                    for (i, pid) in param_ids.into_iter().enumerate() {
                        let pname = this.ast.params.name()[pid.index()];
                        let pname_span = this.ast.params.name_span()[pid.index()];
                        let pty_id = this.ast.params.ty()[pid.index()];
                        let is_var = this.ast.params.is_variadic()[pid.index()];
                        let raw_ty = this.resolve_type(pty_id, &method_scope);
                        let pty = if is_var {
                            if i + 1 != param_len {
                                this.diagnostics.push(
                                    Diagnostic::error(
                                        "variadic parameter must be the last parameter in a method signature",
                                    )
                                    .with_code("E0299")
                                    .with_label(
                                        this.ast.params.span()[pid.index()],
                                        "variadic parameter must be last",
                                    ),
                                );
                            } else {
                                variadic_elem = Some(raw_ty);
                            }
                            if raw_ty == TyId::ERROR {
                                TyId::ERROR
                            } else {
                                this.types.slice_ty(raw_ty)
                            }
                        } else {
                            raw_ty
                        };
                        param_sigs.push((pname, pty, pname_span));
                    }

                    let (return_ty, return_span) = match return_type {
                        Some(ty_id) => (
                            this.resolve_type(ty_id, &method_scope),
                            this.ast.type_span(ty_id),
                        ),
                        None => (TyId::UNIT, name_span),
                    };
                    this.active_proof_item = prev_proof;
                    let method_proofs = this.decl_bound_checks.remove(&mid).unwrap_or_default();
                    if !method_proofs.is_empty() {
                        this.iface_method_bound_proofs
                            .insert((iid, name), method_proofs.clone());
                    }

                    let default_func = body.map(|body_stmt| {
                        let fid = FuncId(this.functions.len() as u32);
                        let link_name = mink_types::qualify_default_method_link_name(
                            pkg,
                            this.pkg_import_path(pkg),
                            this.interner.resolve(iface_name),
                            this.interner.resolve(name),
                        );
                        this.functions.push(FuncSig {
                            id: fid,
                            pkg,
                            decl: mid,
                            link_name,
                            name,
                            name_span,
                            type_params: method_params_scope,
                            impl_type_param_count: 1,
                            owner_ty: Some(self_ty),
                            impl_id: None,
                            receiver,
                            params: param_sigs.clone(),
                            variadic_elem,
                            return_ty,
                            return_span,
                            body: Some(body_stmt),
                            extern_info: None,
                            is_closure: false,
                            captures: Vec::new(),
                        });
                        this.decl_to_func[mid.index()] = Some(fid);
                        this.func_locals.push(Vec::new());
                        if !method_proofs.is_empty() {
                            this.func_bound_checks
                                .entry(fid)
                                .or_default()
                                .extend(method_proofs);
                        }
                        if this.demand_driven {
                            this.item_deps
                                .entry(MacroItemKey::Func(fid))
                                .or_default()
                                .push(MacroItemKey::Interface(iid));
                        }
                        fid
                    });

                    resolved_methods.push(InterfaceMethodDef {
                        name,
                        name_span,
                        decl: mid,
                        type_params: method_tparams,
                        receiver,
                        params: param_sigs,
                        variadic_elem,
                        return_ty,
                        return_span,
                        default_body: body,
                        default_func,
                    });
                }

                let super_non_obj_safe = direct_supers.iter().find_map(|&sup| {
                    let sdef = &this.interfaces[sup.index()];
                    if !sdef.object_safe {
                        let sname = this.interner.resolve(sdef.name);
                        let sreason = sdef
                            .object_safety_reason
                            .as_deref()
                            .unwrap_or("superinterface is not object-safe");
                        Some(format!(
                            "superinterface `{sname}` is not object-safe: {sreason}"
                        ))
                    } else {
                        None
                    }
                });
                let (object_safe, reason) = if let Some(super_reason) = super_non_obj_safe {
                    (false, Some(super_reason))
                } else {
                    compute_object_safety(&resolved_methods, &this.types, this.interner, true)
                };
                this.interfaces[idx].methods = resolved_methods;
                this.interfaces[idx].object_safe = object_safe;
                this.interfaces[idx].object_safety_reason = reason;
            });
            self.current_resolving_interface = None;
        }

        // Pass 2: validate object-safety of every interface type referenced in
        // value positions across all interface method signatures now that every
        // interface (imported and same-package forward) has its `object_safe` flag.
        self.defer_interface_object_safety = false;
        let deferred = std::mem::take(&mut self.deferred_iface_value_refs);
        let mut any_non_obj_safe = false;
        for entry in deferred {
            if !self.interfaces[entry.iface.index()].object_safe {
                any_non_obj_safe = true;
                self.with_deferred_item(entry.owner_key, |this| {
                    this.emit_non_object_safe_error(entry.ty_id, entry.iface, entry.name);
                });
                self.type_tys[entry.ty_id.index()] = TyId::ERROR;
                if let MacroItemKey::Newtype(nid) = entry.owner_key {
                    self.newtypes[nid.index()].underlying = TyId::ERROR;
                }
            }
        }
        if any_non_obj_safe {
            let obj_safe_flags: Vec<bool> = self.interfaces.iter().map(|i| i.object_safe).collect();
            for iface in &mut self.interfaces {
                for m in &mut iface.methods {
                    for (_, pty, _) in &mut m.params {
                        if ty_contains_non_object_safe_iface(&self.types, *pty, &obj_safe_flags) {
                            *pty = TyId::ERROR;
                        }
                    }
                    if let Some(ve) = m.variadic_elem
                        && ty_contains_non_object_safe_iface(&self.types, ve, &obj_safe_flags)
                    {
                        m.variadic_elem = Some(TyId::ERROR);
                    }
                    if ty_contains_non_object_safe_iface(&self.types, m.return_ty, &obj_safe_flags)
                    {
                        m.return_ty = TyId::ERROR;
                    }
                    if let Some(dfid) = m.default_func {
                        let sig = &mut self.functions[dfid.index()];
                        for (i, (_, pty, _)) in sig.params.iter_mut().enumerate() {
                            *pty = m.params[i].1;
                        }
                        sig.variadic_elem = m.variadic_elem;
                        sig.return_ty = m.return_ty;
                    }
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn register_interface_impl_shell(
        &mut self,
        pkg: PkgId,
        decl_id: DeclId,
        type_params: IdxRange<TypeParamId>,
        iface_ty_id: TypeId,
        target_ty_id: TypeId,
        assoc_bindings: IdxRange<AssocTypeBindId>,
        methods: IdxRange<DeclId>,
    ) -> Option<PendingImpl> {
        let iid = self.resolve_interface_ref(pkg, iface_ty_id)?;

        let (impl_tparams, had_invalid_bound) =
            self.resolve_type_params_checked(pkg, type_params, 0);
        if self.capture_item_diags() && had_invalid_bound {
            return None;
        }
        let base_scope = TypeScope {
            pkg,
            params: impl_tparams.clone(),
            self_ty: None,
            impl_interface: None,
            assoc_map: HashMap::new(),
            local_consts: HashMap::new(),
        };
        let target_ty = self.resolve_type(target_ty_id, &base_scope);
        let target_span = self.ast.type_span(target_ty_id);
        if target_ty == TyId::ERROR {
            return None;
        }

        let defer_target_checks = (!self.impls_collected || self.in_pre_impl_reresolve)
            && (ty_contains_any_assoc(&self.types, target_ty)
                || crate::ty_contains_deferred_array(&self.types, target_ty));

        if !defer_target_checks {
            // Cross-package orphan rule: either the interface or the target type must belong to `pkg`.
            if !self.check_orphan_rule(pkg, iid, target_ty) {
                let iface_s = self.interner.resolve(self.interfaces[iid.index()].name);
                let target_s = self.ty_name(target_ty);
                self.diagnostics.push(
                    Diagnostic::error(format!(
                        "cannot implement foreign interface `{iface_s}` for foreign type `{target_s}`"
                    ))
                    .with_code("E0254")
                    .with_label(
                        target_span,
                        "orphan rule: either the interface or target type must be defined in this package",
                    ),
                );
                return None;
            }

            if let Some(prev) = self.find_overlapping_impl(iid, target_ty, impl_tparams.len()) {
                let prev_id = prev.id;
                let prev_decl = prev.decl;
                let prev_span = prev.target_span;
                if self.header_stripping {
                    self.duplicate_decls.insert(prev_decl);
                    self.duplicate_decls.insert(decl_id);
                }
                self.with_deferred_item(MacroItemKey::Impl(prev_id), |this| {
                    let iface_s = this.interner.resolve(this.interfaces[iid.index()].name);
                    let target_s = this.ty_name(target_ty);
                    this.diagnostics.push(
                        Diagnostic::error(format!(
                            "conflicting implementations of interface `{iface_s}` for `{target_s}`"
                        ))
                        .with_code("E0253")
                        .with_label(target_span, "conflicting implementation here")
                        .with_secondary_label(prev_span, "previous implementation here"),
                    );
                });
                return None;
            }
        }

        let impl_id = ImplId(self.impls.len() as u32);
        self.impls.push(InterfaceImpl {
            id: impl_id,
            pkg,
            decl: decl_id,
            interface: iid,
            type_params: impl_tparams,
            target_ty,
            target_span,
            assoc_types: HashMap::new(),
            method_funcs: Vec::new(),
            method_is_default: Vec::new(),
        });
        if defer_target_checks {
            self.pending_impl_target_checks
                .push(PendingImplTargetCheck {
                    impl_id,
                    pkg,
                    iface_id: iid,
                    target_span,
                });
        }
        Some(PendingImpl {
            impl_id,
            pkg,
            iface_id: iid,
            assoc_bindings,
            methods,
        })
    }

    pub(crate) fn resolve_pending_impl_assocs(&mut self, pending: &[PendingImpl]) {
        struct PendingAssocBind {
            pidx: usize,
            name: Symbol,
            ty_id: TypeId,
        }

        let mut unresolved: Vec<PendingAssocBind> = Vec::new();
        let mut extra_rhs_to_resolve: Vec<(usize, TypeId)> = Vec::new();

        for (pidx, p) in pending.iter().enumerate() {
            let iface_def: InterfaceDef = self.interfaces[p.iface_id.index()].clone();
            self.with_deferred_item(MacroItemKey::Impl(p.impl_id), |this| {
                let mut seen_assocs: HashMap<Symbol, Span> = HashMap::new();
                let bind_ids: Vec<_> = this.ast.assoc_type_bind_slice(p.assoc_bindings).to_vec();
                for bid in bind_ids {
                    let aname = this.ast.assoc_type_binds.name()[bid.index()];
                    let aspan = this.ast.assoc_type_binds.name_span()[bid.index()];
                    let aty_id = this.ast.assoc_type_binds.ty()[bid.index()];

                    if !iface_def.assoc_types.iter().any(|a| a.name == aname) {
                        let as_s = this.interner.resolve(aname);
                        let is_s = this.interner.resolve(iface_def.name);
                        let super_owner = iface_def.all_super_interfaces.iter().copied().find(|&sup| {
                            this.interfaces[sup.index()]
                                .assoc_types
                                .iter()
                                .any(|a| a.name == aname)
                        });
                        let mut diag = Diagnostic::error(format!(
                            "interface `{is_s}` has no associated type `{as_s}`"
                        ))
                        .with_code("E0251")
                        .with_label(aspan, "unknown associated type")
                        .with_secondary_label(iface_def.name_span, "interface defined here");
                        if let Some(sup_iid) = super_owner {
                            let sup_s = this.interner.resolve(this.interfaces[sup_iid.index()].name);
                            let ts = this.ty_name(this.impls[p.impl_id.index()].target_ty);
                            diag = diag.with_help(format!(
                                "associated type `{as_s}` belongs to superinterface `{sup_s}`; bind it in `impl {sup_s} for {ts}` instead"
                            ));
                        }
                        this.diagnostics.push(diag);
                        extra_rhs_to_resolve.push((pidx, aty_id));
                        continue;
                    }
                    if let Some(&prev) = seen_assocs.get(&aname) {
                        let as_s = this.interner.resolve(aname);
                        this.diagnostics.push(
                            Diagnostic::error(format!(
                                "duplicate associated type binding `{as_s}`"
                            ))
                            .with_code("E0251")
                            .with_label(aspan, "bound more than once")
                            .with_secondary_label(prev, "first bound here"),
                        );
                        extra_rhs_to_resolve.push((pidx, aty_id));
                        continue;
                    }
                    seen_assocs.insert(aname, aspan);
                    unresolved.push(PendingAssocBind {
                        pidx,
                        name: aname,
                        ty_id: aty_id,
                    });
                }
            });
        }

        // Bounded fixed-point pass: each progressing round resolves at least one
        // binding (terminating in at most `unresolved.len()` rounds), enabling
        // forward intra-package `type Out = T2.Out` references across sibling files.
        self.defer_assoc_resolution = true;
        loop {
            let mut progressed = false;
            let mut next_unresolved = Vec::new();
            for bind in unresolved {
                let p = &pending[bind.pidx];
                let key = MacroItemKey::Impl(p.impl_id);
                let imp = &self.impls[p.impl_id.index()];
                let bind_scope = TypeScope {
                    pkg: p.pkg,
                    params: imp.type_params.clone(),
                    self_ty: Some(imp.target_ty),
                    impl_interface: Some(p.iface_id),
                    assoc_map: imp.assoc_types.clone(),
                    local_consts: HashMap::new(),
                };
                let prev_proof = self.active_proof_item.replace(key);
                let prev_item = if self.capture_item_diags() {
                    self.active_macro_item.replace(key)
                } else {
                    None
                };
                let trial_snap = self.begin_header_trial(Some(key), true);
                self.hit_deferred_assoc = false;
                if self.header_stripping {
                    self.hit_deferred_pre_impl_alias = false;
                }
                let aty = self.resolve_type(bind.ty_id, &bind_scope);
                let deferred = self.hit_deferred_assoc;
                let hit_pre_impl_alias = self.header_stripping && self.hit_deferred_pre_impl_alias;
                if self.capture_item_diags() {
                    self.active_macro_item = prev_item;
                }
                self.active_proof_item = prev_proof;
                if deferred {
                    self.rollback_header_trial(trial_snap);
                    next_unresolved.push(bind);
                } else {
                    if hit_pre_impl_alias {
                        self.deferred_pre_impl_assoc_binds
                            .insert((p.impl_id, bind.name));
                        self.rollback_header_trial(trial_snap);
                    } else {
                        let trial_diags = self.commit_header_trial(trial_snap);
                        if !trial_diags.is_empty() {
                            if self.capture_item_diags() {
                                self.deferred_diags
                                    .entry(key)
                                    .or_default()
                                    .extend(trial_diags);
                            } else {
                                self.diagnostics.extend(trial_diags);
                            }
                        }
                    }
                    let stored_aty = if hit_pre_impl_alias { TyId::ERROR } else { aty };
                    self.impls[p.impl_id.index()]
                        .assoc_types
                        .insert(bind.name, stored_aty);
                    progressed = true;
                }
            }
            unresolved = next_unresolved;
            if unresolved.is_empty() || !progressed {
                break;
            }
        }
        self.defer_assoc_resolution = false;
        self.hit_deferred_assoc = false;

        // Final pass on any bindings that remained unresolved (cycles or genuine
        // unknown associated types) so `E0257` is emitted cleanly once each.
        let mut final_results: Vec<(ImplId, Symbol, TyId)> = Vec::with_capacity(unresolved.len());
        for bind in unresolved {
            let p = &pending[bind.pidx];
            let imp = &self.impls[p.impl_id.index()];
            let bind_scope = TypeScope {
                pkg: p.pkg,
                params: imp.type_params.clone(),
                self_ty: Some(imp.target_ty),
                impl_interface: Some(p.iface_id),
                assoc_map: imp.assoc_types.clone(),
                local_consts: HashMap::new(),
            };
            let aty = if self.header_stripping {
                let key = MacroItemKey::Impl(p.impl_id);
                let trial_snap = self.begin_header_trial(Some(key), true);
                let prev_item = self.active_macro_item.replace(key);
                let prev_proof = self.active_proof_item.replace(key);
                self.hit_deferred_pre_impl_alias = false;
                let aty = self.resolve_type(bind.ty_id, &bind_scope);
                let hit_pre_impl_alias = self.hit_deferred_pre_impl_alias;
                self.active_proof_item = prev_proof;
                self.active_macro_item = prev_item;
                let defer_to_step_b2 = hit_pre_impl_alias
                    || (crate::headers::ty_contains_error(&self.types, aty)
                        && (!self.deferred_pre_impl_impl_decls.is_empty()
                            || !self.deferred_pre_impl_aliases.is_empty()));
                if defer_to_step_b2 {
                    self.deferred_pre_impl_assoc_binds
                        .insert((p.impl_id, bind.name));
                    self.rollback_header_trial(trial_snap);
                    TyId::ERROR
                } else {
                    let trial_diags = self.commit_header_trial(trial_snap);
                    if !trial_diags.is_empty() {
                        self.deferred_diags
                            .entry(key)
                            .or_default()
                            .extend(trial_diags);
                    }
                    aty
                }
            } else {
                self.with_deferred_item(MacroItemKey::Impl(p.impl_id), |this| {
                    this.resolve_type(bind.ty_id, &bind_scope)
                })
            };
            final_results.push((p.impl_id, bind.name, aty));
        }
        for (impl_id, name, aty) in final_results {
            self.impls[impl_id.index()].assoc_types.insert(name, aty);
        }

        for (pidx, aty_id) in extra_rhs_to_resolve {
            let p = &pending[pidx];
            let imp = &self.impls[p.impl_id.index()];
            let bind_scope = TypeScope {
                pkg: p.pkg,
                params: imp.type_params.clone(),
                self_ty: Some(imp.target_ty),
                impl_interface: Some(p.iface_id),
                assoc_map: imp.assoc_types.clone(),
                local_consts: HashMap::new(),
            };
            self.with_deferred_item(MacroItemKey::Impl(p.impl_id), |this| {
                let _ = this.resolve_type(aty_id, &bind_scope);
            });
        }

        for p in pending {
            let iface_def: InterfaceDef = self.interfaces[p.iface_id.index()].clone();
            let target_ty = self.impls[p.impl_id.index()].target_ty;
            let target_span = self.impls[p.impl_id.index()].target_span;
            self.with_deferred_item(MacroItemKey::Impl(p.impl_id), |this| {
                for req_assoc in &iface_def.assoc_types {
                    if !this.impls[p.impl_id.index()]
                        .assoc_types
                        .contains_key(&req_assoc.name)
                    {
                        let as_s = this.interner.resolve(req_assoc.name);
                        let is_s = this.interner.resolve(iface_def.name);
                        let ts = this.ty_name(target_ty);
                        this.diagnostics.push(
                            Diagnostic::error(format!(
                                "missing associated type `{as_s}` in implementation of `{is_s}` for `{ts}`"
                            ))
                            .with_code("E0251")
                            .with_label(target_span, format!("missing `type {as_s} = ...`"))
                            .with_secondary_label(req_assoc.span, "required by interface here"),
                        );
                        this.impls[p.impl_id.index()]
                            .assoc_types
                            .insert(req_assoc.name, TyId::ERROR);
                    }
                }
            });
        }
    }

    /// Pass 1b.5: Validates Rust-style supertrait impl requirements (`impl Sub for T` requires
    /// `impl Super for T` for every direct superinterface of `Sub`). Order-independent across
    /// files and packages, and handles parameterized impls (`impl[T Reader + Writer] ReadWriter for Buf[T]`).
    pub(crate) fn validate_impl_superinterfaces(&mut self, pending: &[PendingImpl]) {
        for p in pending {
            let target_ty = self.impls[p.impl_id.index()].target_ty;
            if target_ty == TyId::ERROR {
                continue;
            }
            let target_span = self.impls[p.impl_id.index()].target_span;
            let impl_tparams = self.impls[p.impl_id.index()].type_params.clone();
            let direct_supers = self.interfaces[p.iface_id.index()].super_interfaces.clone();
            for super_iid in direct_supers {
                let mut proof_impls: Vec<(ImplId, Vec<TyId>)> = Vec::new();
                let found = if self.demand_driven {
                    self.collect_interface_impl_proof_with_args(
                        target_ty,
                        super_iid,
                        &impl_tparams,
                        &mut proof_impls,
                    )
                } else {
                    self.find_interface_impl(target_ty, super_iid, &impl_tparams)
                };
                if found.is_none() {
                    let is_generic_impl = !impl_tparams.is_empty();
                    self.with_deferred_item(MacroItemKey::Impl(p.impl_id), |this| {
                        let iface_s = this.interner.resolve(this.interfaces[p.iface_id.index()].name);
                        let super_s = this.interner.resolve(this.interfaces[super_iid.index()].name);
                        let super_span = this.interfaces[super_iid.index()].name_span;
                        let target_s = this.ty_name(target_ty);
                        let help = if is_generic_impl {
                            format!(
                                "implement `{super_s}` for `{target_s}` or add `{super_s}` to the `impl` bounds"
                            )
                        } else {
                            format!("add `impl {super_s} for {target_s} {{ ... }}`")
                        };
                        this.diagnostics.push(
                            Diagnostic::error(format!(
                                "cannot implement interface `{iface_s}` for `{target_s}`: missing implementation of superinterface `{super_s}`"
                            ))
                            .with_code("E0416")
                            .with_label(
                                target_span,
                                format!("superinterface `{super_s}` is not implemented for `{target_s}`"),
                            )
                            .with_secondary_label(super_span, "superinterface defined here")
                            .with_help(help),
                        );
                    });
                } else if self.demand_driven {
                    let key = MacroItemKey::Impl(p.impl_id);
                    for (proof_imp_id, matched) in proof_impls {
                        self.item_deps
                            .entry(key)
                            .or_default()
                            .push(MacroItemKey::Impl(proof_imp_id));
                        if !matched.is_empty() {
                            self.item_impl_deps
                                .entry(key)
                                .or_default()
                                .push((proof_imp_id, matched));
                        }
                    }
                }
            }
        }
    }

    pub(crate) fn finish_interface_impl_methods(&mut self, pending: &PendingImpl) {
        let impl_id = pending.impl_id;
        let pkg = pending.pkg;
        let iid = pending.iface_id;
        let iface_def: InterfaceDef = self.interfaces[iid.index()].clone();
        let impl_tparams = self.impls[impl_id.index()].type_params.clone();
        let target_ty = self.impls[impl_id.index()].target_ty;
        if target_ty == TyId::ERROR {
            return;
        }
        let target_span = self.impls[impl_id.index()].target_span;
        let assoc_map = self.impls[impl_id.index()].assoc_types.clone();

        let method_scope = TypeScope {
            pkg,
            params: impl_tparams,
            self_ty: Some(target_ty),
            impl_interface: Some(iid),
            assoc_map: assoc_map.clone(),
            local_consts: HashMap::new(),
        };

        let method_ids: Vec<DeclId> = self.ast.decl_slice(pending.methods).to_vec();
        let mut provided: HashMap<Symbol, FuncId> = HashMap::new();
        let mut seen_provided: HashSet<Symbol> = HashSet::new();

        for mid in method_ids {
            let DeclKind::Func {
                name, name_span, ..
            } = self.ast.decl_kind(mid)
            else {
                continue;
            };
            if !seen_provided.insert(name) {
                self.with_deferred_item(MacroItemKey::Impl(impl_id), |this| {
                    let ms = this.interner.resolve(name);
                    this.diagnostics.push(
                        Diagnostic::error(format!("duplicate method `{ms}` in `impl` block"))
                            .with_code("E0200")
                            .with_label(name_span, "redefined here"),
                    );
                });
                continue;
            }

            let Some(iface_method) = iface_def.methods.iter().find(|m| m.name == name) else {
                self.with_deferred_item(MacroItemKey::Impl(impl_id), |this| {
                    let ms = this.interner.resolve(name);
                    let is_s = this.interner.resolve(iface_def.name);
                    let super_owner = iface_def.all_super_interfaces.iter().copied().find(|&sup| {
                        this.interfaces[sup.index()]
                            .methods
                            .iter()
                            .any(|m| m.name == name)
                    });
                    let mut diag = Diagnostic::error(format!(
                        "method `{ms}` is not a member of interface `{is_s}`"
                    ))
                    .with_code("E0252")
                    .with_label(name_span, "not declared in interface")
                    .with_secondary_label(iface_def.name_span, "interface defined here");
                    if let Some(sup_iid) = super_owner {
                        let sup_s = this.interner.resolve(this.interfaces[sup_iid.index()].name);
                        let ts = this.ty_name(target_ty);
                        diag = diag.with_help(format!(
                            "method `{ms}` belongs to superinterface `{sup_s}`; implement it in `impl {sup_s} for {ts}` instead"
                        ));
                    }
                    this.diagnostics.push(diag);
                });
                continue;
            };

            let registered = self.with_deferred_item(MacroItemKey::Decl(mid), |this| {
                let fid = this.register_func(
                    pkg,
                    mid,
                    None,
                    Some(target_ty),
                    Some(impl_id),
                    &method_scope,
                )?;

                let sig = this.functions[fid.index()].clone();
                let recv_matches = matches!(
                    (iface_method.receiver, sig.receiver),
                    (ReceiverKind::None, ReceiverKind::None)
                        | (ReceiverKind::Value(_), ReceiverKind::Value(_))
                        | (ReceiverKind::Ptr(_), ReceiverKind::Ptr(_))
                );
                if !recv_matches {
                    let ms = this.interner.resolve(name);
                    this.diagnostics.push(
                        Diagnostic::error(format!(
                            "method `{ms}` receiver does not match interface declaration"
                        ))
                        .with_code("E0252")
                        .with_label(sig.name_span, "mismatched receiver")
                        .with_secondary_label(
                            iface_method.name_span,
                            "interface requires this receiver",
                        ),
                    );
                }

                let sig_method_tparams = &sig.type_params[sig.impl_type_param_count..];
                if sig_method_tparams.len() != iface_method.type_params.len() {
                    let ms = this.interner.resolve(name);
                    this.diagnostics.push(
                        Diagnostic::error(format!(
                            "method `{ms}` has {} type parameter(s), but interface declares {}",
                            sig_method_tparams.len(),
                            iface_method.type_params.len()
                        ))
                        .with_code("E0252")
                        .with_label(sig.name_span, "wrong number of type parameters")
                        .with_secondary_label(
                            iface_method.name_span,
                            "interface declares method here",
                        ),
                    );
                    return Some(fid);
                }

                for (sig_tp, iface_tp) in sig_method_tparams.iter().zip(&iface_method.type_params) {
                    let iface_set: HashSet<InterfaceId> = this
                        .expand_bounds_transitive(&iface_tp.bounds)
                        .into_iter()
                        .collect();
                    let impl_set: HashSet<InterfaceId> = this
                        .expand_bounds_transitive(&sig_tp.bounds)
                        .into_iter()
                        .collect();
                    if impl_set != iface_set {
                        let ms = this.interner.resolve(name);
                        let tps = this.interner.resolve(sig_tp.name);
                        this.diagnostics.push(
                            Diagnostic::error(format!(
                                "method `{ms}` type parameter `{tps}` bounds do not match interface declaration"
                            ))
                            .with_code("E0252")
                            .with_label(sig_tp.span, "mismatched type parameter bounds")
                            .with_secondary_label(
                                iface_tp.span,
                                "interface declares bounds here",
                            ),
                        );
                    }
                }

                let method_param_subst: Vec<TyId> = sig_method_tparams
                    .iter()
                    .map(|tp| this.types.param(tp.index, tp.name))
                    .collect();

                if sig.params.len() != iface_method.params.len() {
                    let ms = this.interner.resolve(name);
                    this.diagnostics.push(
                        Diagnostic::error(format!(
                            "method `{ms}` has {} parameter(s), but interface declares {}",
                            sig.params.len(),
                            iface_method.params.len()
                        ))
                        .with_code("E0252")
                        .with_label(sig.name_span, "wrong number of parameters")
                        .with_secondary_label(
                            iface_method.name_span,
                            "interface declares method here",
                        ),
                    );
                } else {
                    if sig.variadic_elem.is_some() != iface_method.variadic_elem.is_some() {
                        let ms = this.interner.resolve(name);
                        let msg = if iface_method.variadic_elem.is_some() {
                            format!(
                                "method `{ms}` must be variadic to match interface declaration"
                            )
                        } else {
                            format!(
                                "method `{ms}` cannot be variadic because interface method is not variadic"
                            )
                        };
                        this.diagnostics.push(
                            Diagnostic::error(msg)
                                .with_code("E0252")
                                .with_label(sig.name_span, "variadic signature mismatch")
                                .with_secondary_label(
                                    iface_method.name_span,
                                    "interface declares method here",
                                ),
                        );
                    }
                    for (i, (_, actual_pty, pspan)) in sig.params.iter().enumerate() {
                        let raw_expected_pty = substitute_self_assoc_and_method_params(
                            &mut this.types,
                            iface_method.params[i].1,
                            target_ty,
                            iid,
                            &assoc_map,
                            &method_param_subst,
                        );
                        let expected_pty =
                            this.normalize_impl_expected_ty(raw_expected_pty, *pspan);
                        if expected_pty != TyId::ERROR
                            && *actual_pty != TyId::ERROR
                            && expected_pty != *actual_pty
                        {
                            let exp_s = this.ty_name(expected_pty);
                            let got_s = this.ty_name(*actual_pty);
                            let ms = this.interner.resolve(name);
                            this.diagnostics.push(
                                Diagnostic::error(format!(
                                    "method `{ms}` parameter type mismatch: expected `{exp_s}`, found `{got_s}`"
                                ))
                                .with_code("E0252")
                                .with_label(*pspan, format!("expected `{exp_s}`, found `{got_s}`"))
                                .with_secondary_label(
                                    iface_method.params[i].2,
                                    format!("interface expects `{exp_s}`"),
                                ),
                            );
                        }
                    }
                }

                let raw_expected_ret = substitute_self_assoc_and_method_params(
                    &mut this.types,
                    iface_method.return_ty,
                    target_ty,
                    iid,
                    &assoc_map,
                    &method_param_subst,
                );
                let expected_ret =
                    this.normalize_impl_expected_ty(raw_expected_ret, sig.return_span);
                if expected_ret != TyId::ERROR
                    && sig.return_ty != TyId::ERROR
                    && expected_ret != sig.return_ty
                {
                    let exp_s = this.ty_name(expected_ret);
                    let got_s = this.ty_name(sig.return_ty);
                    let ms = this.interner.resolve(name);
                    this.diagnostics.push(
                        Diagnostic::error(format!(
                            "method `{ms}` return type mismatch: expected `{exp_s}`, found `{got_s}`"
                        ))
                        .with_code("E0252")
                        .with_label(
                            sig.return_span,
                            format!("expected `{exp_s}`, found `{got_s}`"),
                        )
                        .with_secondary_label(
                            iface_method.return_span,
                            format!("interface expects `{exp_s}`"),
                        ),
                    );
                }

                if let Some(im_proofs) =
                    this.iface_method_bound_proofs.get(&(iid, name)).cloned()
                {
                    let impl_tp_count = this.impls[impl_id.index()].type_params.len() as u32;
                    for (raw_base, dep_iface, dep_span) in im_proofs {
                        let sub_base = substitute_self_assoc_and_method_params(
                            &mut this.types,
                            raw_base,
                            target_ty,
                            iid,
                            &assoc_map,
                            &method_param_subst,
                        );
                        if sub_base == TyId::ERROR {
                            continue;
                        }
                        if !ty_contains_param_ge(&this.types, sub_base, 0) {
                            this.concrete_type_bound_proofs
                                .push(crate::ConcreteTypeBoundProof {
                                    item_key: Some(MacroItemKey::Impl(impl_id)),
                                    ty: sub_base,
                                    iface: dep_iface,
                                    span: dep_span,
                                    trial_id: this.active_trial_id,
                                });
                        } else {
                            this.func_bound_checks
                                .entry(fid)
                                .or_default()
                                .push((sub_base, dep_iface, dep_span));
                            if !ty_contains_param_ge(&this.types, sub_base, impl_tp_count) {
                                this.impl_assoc_bound_proofs
                                    .entry(impl_id)
                                    .or_default()
                                    .push((sub_base, dep_iface, dep_span));
                            }
                        }
                    }
                }

                Some(fid)
            });

            if let Some(fid) = registered {
                self.move_deferred_item(MacroItemKey::Decl(mid), MacroItemKey::Func(fid));
                if self.demand_driven {
                    self.item_deps
                        .entry(MacroItemKey::Func(fid))
                        .or_default()
                        .push(MacroItemKey::Impl(impl_id));
                }
                provided.insert(name, fid);
            } else {
                self.move_deferred_item(MacroItemKey::Decl(mid), MacroItemKey::Impl(impl_id));
            }
        }

        let mut method_funcs = Vec::with_capacity(iface_def.methods.len());
        let mut method_is_default = Vec::with_capacity(iface_def.methods.len());
        for im in &iface_def.methods {
            if let Some(&fid) = provided.get(&im.name) {
                method_funcs.push(fid);
                method_is_default.push(false);
            } else if let Some(dfid) = im.default_func {
                if let Some(im_proofs) =
                    self.iface_method_bound_proofs.get(&(iid, im.name)).cloned()
                {
                    let impl_tp_count = self.impls[impl_id.index()].type_params.len() as u32;
                    for (raw_base, dep_iface, dep_span) in im_proofs {
                        if ty_contains_param_ge(&self.types, raw_base, 1) {
                            continue;
                        }
                        let sub_base = substitute_self_assoc_and_method_params(
                            &mut self.types,
                            raw_base,
                            target_ty,
                            iid,
                            &assoc_map,
                            &[],
                        );
                        if sub_base == TyId::ERROR {
                            continue;
                        }
                        if !ty_contains_param_ge(&self.types, sub_base, 0) {
                            self.concrete_type_bound_proofs
                                .push(crate::ConcreteTypeBoundProof {
                                    item_key: Some(MacroItemKey::Impl(impl_id)),
                                    ty: sub_base,
                                    iface: dep_iface,
                                    span: dep_span,
                                    trial_id: self.active_trial_id,
                                });
                        } else if !ty_contains_param_ge(&self.types, sub_base, impl_tp_count) {
                            self.impl_assoc_bound_proofs
                                .entry(impl_id)
                                .or_default()
                                .push((sub_base, dep_iface, dep_span));
                        }
                    }
                }
                method_funcs.push(dfid);
                method_is_default.push(true);
            } else {
                self.with_deferred_item(MacroItemKey::Impl(impl_id), |this| {
                    let ms = this.interner.resolve(im.name);
                    let is_s = this.interner.resolve(iface_def.name);
                    let ts = this.ty_name(target_ty);
                    this.diagnostics.push(
                        Diagnostic::error(format!(
                            "missing method `{ms}` in implementation of `{is_s}` for `{ts}`"
                        ))
                        .with_code("E0250")
                        .with_label(target_span, format!("missing `{ms}`"))
                        .with_secondary_label(im.name_span, "required by interface here"),
                    );
                });
                method_funcs.push(FuncId(0));
                method_is_default.push(false);
            }
        }

        self.impls[impl_id.index()].method_funcs = method_funcs;
        self.impls[impl_id.index()].method_is_default = method_is_default;
    }

    fn check_orphan_rule(&self, pkg: PkgId, iid: InterfaceId, target_ty: TyId) -> bool {
        let iface_is_local = self.interfaces[iid.index()].pkg == pkg;
        let target_is_local = match *self.types.kind(target_ty) {
            TyKind::Struct(sid, _) => self.structs[sid.index()].pkg == pkg,
            TyKind::Enum(eid, _) => self.enums[eid.index()].pkg == pkg,
            TyKind::Newtype(nid, _) => self.newtypes[nid.index()].pkg == pkg,
            _ => false,
        };
        iface_is_local || target_is_local
    }

    fn find_overlapping_impl(
        &self,
        iid: InterfaceId,
        target_ty: TyId,
        param_count: usize,
    ) -> Option<&InterfaceImpl> {
        if target_ty == TyId::ERROR {
            return None;
        }
        self.impls.iter().find(|existing| {
            existing.interface == iid
                && existing.target_ty != TyId::ERROR
                && (existing.target_ty == target_ty
                    || match_impl_target(
                        &self.types,
                        existing.target_ty,
                        target_ty,
                        existing.type_params.len(),
                    )
                    .is_some()
                    || match_impl_target(&self.types, target_ty, existing.target_ty, param_count)
                        .is_some())
        })
    }

    /// Post-substitution normalization for expected interface method parameter/return types in
    /// `finish_interface_impl_methods`, handling both concrete projections (`Box[Num].Item`)
    /// and generic impl projections (`Box[Wrapper[T]].Item`).
    fn normalize_impl_expected_ty(&mut self, ty: TyId, span: Span) -> TyId {
        if !ty_contains_any_assoc(&self.types, ty) {
            return ty;
        }
        let (norm, ov) = self.normalize_concrete_assoc_ty(ty, span, true, true, true);
        if ov || norm == TyId::ERROR {
            return TyId::ERROR;
        }
        if !ty_contains_any_assoc(&self.types, norm) {
            return norm;
        }
        let mut used_impls = Vec::new();
        let (sub, sub_ov) = if self.demand_driven {
            mink_types::subst::substitute_ty_checked_with_impls(
                &mut self.types,
                norm,
                &[],
                &self.impls,
                &mut used_impls,
            )
        } else {
            mink_types::subst::substitute_ty_checked(&mut self.types, norm, &[], &self.impls)
        };
        if self.demand_driven {
            for imp_id in used_impls {
                self.record_macro_dep(MacroItemKey::Impl(imp_id));
            }
        }
        if sub_ov {
            let ts = self.ty_name(norm);
            self.diagnostics.push(
                Diagnostic::error(format!(
                    "associated type exceeded substitution limit in `{ts}`"
                ))
                .with_code("E0257")
                .with_label(span, "cyclic or excessively deep associated type"),
            );
            TyId::ERROR
        } else {
            sub
        }
    }

    pub(crate) fn find_interface_impl(
        &self,
        ty: TyId,
        iid: InterfaceId,
        active_params: &[TypeParamDef],
    ) -> Option<ImplMatch> {
        let mut depth_exceeded = false;
        let mut steps = 0usize;
        self.find_interface_impl_inner(
            ty,
            iid,
            active_params,
            0,
            32,
            &mut steps,
            &mut depth_exceeded,
            None,
        )
    }

    pub(crate) fn find_interface_impl_with_depth_flag(
        &self,
        ty: TyId,
        iid: InterfaceId,
        active_params: &[TypeParamDef],
        out_impls: Option<&mut Vec<ImplId>>,
    ) -> (Option<ImplMatch>, bool) {
        let mut depth_exceeded = false;
        let mut steps = 0usize;
        let res = self.find_interface_impl_inner(
            ty,
            iid,
            active_params,
            0,
            128,
            &mut steps,
            &mut depth_exceeded,
            out_impls,
        );
        (res, depth_exceeded)
    }

    pub(crate) fn collect_interface_impl_proof(
        &self,
        ty: TyId,
        iid: InterfaceId,
        active_params: &[TypeParamDef],
        out: &mut Vec<ImplId>,
    ) -> Option<ImplMatch> {
        let mut depth_exceeded = false;
        let mut steps = 0usize;
        self.find_interface_impl_inner(
            ty,
            iid,
            active_params,
            0,
            32,
            &mut steps,
            &mut depth_exceeded,
            Some(out),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn find_interface_impl_inner(
        &self,
        ty: TyId,
        iid: InterfaceId,
        active_params: &[TypeParamDef],
        depth: usize,
        max_depth: usize,
        steps: &mut usize,
        depth_exceeded: &mut bool,
        mut out_impls: Option<&mut Vec<ImplId>>,
    ) -> Option<ImplMatch> {
        const MAX_IMPL_SEARCH_STEPS: usize = 4096;
        if depth >= max_depth || *steps >= MAX_IMPL_SEARCH_STEPS {
            *depth_exceeded = true;
            return None;
        }
        *steps += 1;
        if ty == TyId::ERROR {
            return Some(ImplMatch::ParamBound);
        }
        if let TyKind::Param(idx, _) = *self.types.kind(ty)
            && active_params
                .iter()
                .find(|p| p.index == idx)
                .is_some_and(|p| p.bounds.iter().any(|&b| self.interface_extends(b, iid)))
        {
            return Some(ImplMatch::ParamBound);
        }

        for imp in &self.impls {
            if imp.interface != iid || imp.target_ty == TyId::ERROR {
                continue;
            }
            if let Some(matched) =
                match_impl_target(&self.types, imp.target_ty, ty, imp.type_params.len())
            {
                let saved = out_impls.as_deref().map(Vec::len);
                let mut bounds_ok = true;
                'bounds: for (i, tp) in imp.type_params.iter().enumerate() {
                    for &req_iid in &tp.bounds {
                        if self
                            .find_interface_impl_inner(
                                matched[i],
                                req_iid,
                                active_params,
                                depth + 1,
                                max_depth,
                                steps,
                                depth_exceeded,
                                out_impls.as_deref_mut(),
                            )
                            .is_none()
                        {
                            bounds_ok = false;
                            break 'bounds;
                        }
                    }
                }
                if bounds_ok {
                    if let Some(out) = out_impls {
                        out.push(imp.id);
                    }
                    return Some(ImplMatch::Impl {
                        impl_id: imp.id,
                        type_args: matched,
                    });
                }
                if let (Some(out), Some(s)) = (out_impls.as_deref_mut(), saved) {
                    out.truncate(s);
                }
            }
        }
        None
    }
    /// Normalizes all concrete `TyKind::Assoc` projections inside `ty` against finalized
    /// `self.impls`, preserving generic projections (e.g. `Self.Item`, `T.Item`, `Wrap[T].Item`).
    /// When `collapse_unresolved` is `true`, unresolvable concrete projections collapse to
    /// `TyId::ERROR` so stale `TyKind::Assoc` nodes never leak into layouts or codegen.
    pub(crate) fn normalize_concrete_assoc_ty(
        &mut self,
        ty: TyId,
        span: Span,
        collapse_unresolved: bool,
        emit_diag: bool,
        record_deps: bool,
    ) -> (TyId, bool) {
        if !ty_contains_any_assoc(&self.types, ty) {
            return (ty, false);
        }
        let prev_suppress = self.suppress_macro_dep_recording;
        self.suppress_macro_dep_recording = !record_deps;
        let mut memo: HashMap<TyId, TyId> = HashMap::new();
        let mut active: HashSet<(TyId, InterfaceId, Symbol)> = HashSet::new();
        let mut concrete_memo: HashMap<TyId, bool> = HashMap::new();
        let mut overflowed = false;
        let res = self.normalize_concrete_assoc_inner(
            ty,
            span,
            collapse_unresolved,
            emit_diag,
            &mut memo,
            &mut active,
            &mut concrete_memo,
            &mut overflowed,
            0,
        );
        self.suppress_macro_dep_recording = prev_suppress;
        if overflowed {
            (TyId::ERROR, true)
        } else {
            (res, false)
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn normalize_concrete_assoc_inner(
        &mut self,
        ty: TyId,
        span: Span,
        collapse_unresolved: bool,
        emit_diag: bool,
        memo: &mut HashMap<TyId, TyId>,
        active: &mut HashSet<(TyId, InterfaceId, Symbol)>,
        concrete_memo: &mut HashMap<TyId, bool>,
        overflowed: &mut bool,
        depth: usize,
    ) -> TyId {
        if *overflowed {
            return TyId::ERROR;
        }
        if let Some(&cached) = memo.get(&ty) {
            return cached;
        }
        let res = match self.types.kind(ty).clone() {
            TyKind::Ptr(inner) => {
                let s = self.normalize_concrete_assoc_inner(
                    inner,
                    span,
                    collapse_unresolved,
                    emit_diag,
                    memo,
                    active,
                    concrete_memo,
                    overflowed,
                    depth,
                );
                if *overflowed {
                    return TyId::ERROR;
                }
                if s == inner { ty } else { self.types.ptr(s) }
            }
            TyKind::Slice(elem) => {
                let s = self.normalize_concrete_assoc_inner(
                    elem,
                    span,
                    collapse_unresolved,
                    emit_diag,
                    memo,
                    active,
                    concrete_memo,
                    overflowed,
                    depth,
                );
                if *overflowed {
                    return TyId::ERROR;
                }
                if s == elem {
                    ty
                } else {
                    self.types.slice_ty(s)
                }
            }
            TyKind::Array(elem, len) => {
                let s = self.normalize_concrete_assoc_inner(
                    elem,
                    span,
                    collapse_unresolved,
                    emit_diag,
                    memo,
                    active,
                    concrete_memo,
                    overflowed,
                    depth,
                );
                if *overflowed {
                    return TyId::ERROR;
                }
                if s == elem {
                    ty
                } else {
                    self.types.array_ty(s, len)
                }
            }
            TyKind::Map(k, v) => {
                let sk = self.normalize_concrete_assoc_inner(
                    k,
                    span,
                    collapse_unresolved,
                    emit_diag,
                    memo,
                    active,
                    concrete_memo,
                    overflowed,
                    depth,
                );
                if *overflowed {
                    return TyId::ERROR;
                }
                let sv = self.normalize_concrete_assoc_inner(
                    v,
                    span,
                    collapse_unresolved,
                    emit_diag,
                    memo,
                    active,
                    concrete_memo,
                    overflowed,
                    depth,
                );
                if *overflowed {
                    return TyId::ERROR;
                }
                if sk == k && sv == v {
                    ty
                } else {
                    self.types.map_ty(sk, sv)
                }
            }
            TyKind::Chan(elem) => {
                let s = self.normalize_concrete_assoc_inner(
                    elem,
                    span,
                    collapse_unresolved,
                    emit_diag,
                    memo,
                    active,
                    concrete_memo,
                    overflowed,
                    depth,
                );
                if *overflowed {
                    return TyId::ERROR;
                }
                if s == elem { ty } else { self.types.chan_ty(s) }
            }
            TyKind::Option(inner) => {
                let s = self.normalize_concrete_assoc_inner(
                    inner,
                    span,
                    collapse_unresolved,
                    emit_diag,
                    memo,
                    active,
                    concrete_memo,
                    overflowed,
                    depth,
                );
                if *overflowed {
                    return TyId::ERROR;
                }
                if s == inner {
                    ty
                } else {
                    self.types.option_ty(s)
                }
            }
            TyKind::Result(ok, err) => {
                let so = self.normalize_concrete_assoc_inner(
                    ok,
                    span,
                    collapse_unresolved,
                    emit_diag,
                    memo,
                    active,
                    concrete_memo,
                    overflowed,
                    depth,
                );
                if *overflowed {
                    return TyId::ERROR;
                }
                let se = self.normalize_concrete_assoc_inner(
                    err,
                    span,
                    collapse_unresolved,
                    emit_diag,
                    memo,
                    active,
                    concrete_memo,
                    overflowed,
                    depth,
                );
                if *overflowed {
                    return TyId::ERROR;
                }
                if so == ok && se == err {
                    ty
                } else {
                    self.types.result_ty(so, se)
                }
            }
            TyKind::Struct(sid, args) => {
                let mut changed = false;
                let mut new_args = Vec::with_capacity(args.len());
                for a in args {
                    let s = self.normalize_concrete_assoc_inner(
                        a,
                        span,
                        collapse_unresolved,
                        emit_diag,
                        memo,
                        active,
                        concrete_memo,
                        overflowed,
                        depth,
                    );
                    if *overflowed {
                        return TyId::ERROR;
                    }
                    if s != a {
                        changed = true;
                    }
                    new_args.push(s);
                }
                if changed {
                    self.types.struct_ty(sid, new_args)
                } else {
                    ty
                }
            }
            TyKind::Enum(eid, args) => {
                let mut changed = false;
                let mut new_args = Vec::with_capacity(args.len());
                for a in args {
                    let s = self.normalize_concrete_assoc_inner(
                        a,
                        span,
                        collapse_unresolved,
                        emit_diag,
                        memo,
                        active,
                        concrete_memo,
                        overflowed,
                        depth,
                    );
                    if *overflowed {
                        return TyId::ERROR;
                    }
                    if s != a {
                        changed = true;
                    }
                    new_args.push(s);
                }
                if changed {
                    self.types.enum_ty(eid, new_args)
                } else {
                    ty
                }
            }
            TyKind::Newtype(nid, args) => {
                let mut changed = false;
                let mut new_args = Vec::with_capacity(args.len());
                for a in args {
                    let s = self.normalize_concrete_assoc_inner(
                        a,
                        span,
                        collapse_unresolved,
                        emit_diag,
                        memo,
                        active,
                        concrete_memo,
                        overflowed,
                        depth,
                    );
                    if *overflowed {
                        return TyId::ERROR;
                    }
                    if s != a {
                        changed = true;
                    }
                    new_args.push(s);
                }
                if changed {
                    self.types.newtype_ty(nid, new_args)
                } else {
                    ty
                }
            }
            TyKind::Tuple(elems) => {
                let mut changed = false;
                let mut new_elems = Vec::with_capacity(elems.len());
                for e in elems {
                    let s = self.normalize_concrete_assoc_inner(
                        e,
                        span,
                        collapse_unresolved,
                        emit_diag,
                        memo,
                        active,
                        concrete_memo,
                        overflowed,
                        depth,
                    );
                    if *overflowed {
                        return TyId::ERROR;
                    }
                    if s != e {
                        changed = true;
                    }
                    new_elems.push(s);
                }
                if changed {
                    self.types.tuple(new_elems)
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
                let mut new_params = Vec::with_capacity(params.len());
                for p in params {
                    let s = self.normalize_concrete_assoc_inner(
                        p,
                        span,
                        collapse_unresolved,
                        emit_diag,
                        memo,
                        active,
                        concrete_memo,
                        overflowed,
                        depth,
                    );
                    if *overflowed {
                        return TyId::ERROR;
                    }
                    if s != p {
                        changed = true;
                    }
                    new_params.push(s);
                }
                let new_ret = self.normalize_concrete_assoc_inner(
                    ret,
                    span,
                    collapse_unresolved,
                    emit_diag,
                    memo,
                    active,
                    concrete_memo,
                    overflowed,
                    depth,
                );
                if *overflowed {
                    return TyId::ERROR;
                }
                if new_ret != ret {
                    changed = true;
                }
                if changed {
                    self.types.func_ty_variadic(new_params, new_ret, variadic)
                } else {
                    ty
                }
            }
            TyKind::Assoc {
                base,
                interface,
                name,
            } => {
                let norm_base = self.normalize_concrete_assoc_inner(
                    base,
                    span,
                    collapse_unresolved,
                    emit_diag,
                    memo,
                    active,
                    concrete_memo,
                    overflowed,
                    depth,
                );
                if *overflowed || norm_base == TyId::ERROR {
                    return TyId::ERROR;
                }
                if !crate::ty_is_concrete_cached(&self.types, norm_base, concrete_memo) {
                    return if norm_base == base {
                        ty
                    } else {
                        self.types.assoc(norm_base, interface, name)
                    };
                }
                if crate::ty_contains_deferred_array(&self.types, norm_base) {
                    if self.defer_const_assoc {
                        self.hit_deferred_const_assoc = true;
                        return TyId::ERROR;
                    }
                    if !collapse_unresolved {
                        return if norm_base == base {
                            ty
                        } else {
                            self.types.assoc(norm_base, interface, name)
                        };
                    }
                    if emit_diag {
                        let assoc_s = self.interner.resolve(name);
                        self.diagnostics.push(
                            Diagnostic::error(format!(
                                "associated type `{assoc_s}` depends on a cyclic or unresolved array length"
                            ))
                            .with_code("E0257")
                            .with_label(
                                span,
                                "cyclic or unresolved array length in associated type base",
                            ),
                        );
                    }
                    return TyId::ERROR;
                }
                let key = (norm_base, interface, name);
                if depth >= 64 || !active.insert(key) {
                    *overflowed = true;
                    if emit_diag {
                        let assoc_s = self.interner.resolve(name);
                        let base_s = self.ty_name(norm_base);
                        self.diagnostics.push(
                            Diagnostic::error(format!(
                                "associated type `{assoc_s}` exceeded substitution limit on `{base_s}`"
                            ))
                            .with_code("E0257")
                            .with_label(span, "cyclic or excessively deep associated type"),
                        );
                    }
                    return TyId::ERROR;
                }

                let mut proof_impls = Vec::new();
                let impl_found = if self.demand_driven {
                    self.collect_interface_impl_proof(norm_base, interface, &[], &mut proof_impls)
                } else {
                    self.find_interface_impl(norm_base, interface, &[])
                };
                if impl_found.is_none() {
                    active.remove(&key);
                    return if collapse_unresolved {
                        TyId::ERROR
                    } else if norm_base == base {
                        ty
                    } else {
                        self.types.assoc(norm_base, interface, name)
                    };
                }

                let mut used_impls = Vec::new();
                let (resolved_opt, assoc_ov) = if self.demand_driven {
                    mink_types::subst::resolve_assoc_type_checked_with_impls(
                        &mut self.types,
                        norm_base,
                        interface,
                        name,
                        &self.impls,
                        &mut used_impls,
                    )
                } else {
                    mink_types::subst::resolve_assoc_type_checked(
                        &mut self.types,
                        norm_base,
                        interface,
                        name,
                        &self.impls,
                    )
                };
                if assoc_ov {
                    active.remove(&key);
                    *overflowed = true;
                    if emit_diag {
                        let assoc_s = self.interner.resolve(name);
                        let base_s = self.ty_name(norm_base);
                        self.diagnostics.push(
                            Diagnostic::error(format!(
                                "associated type `{assoc_s}` exceeded substitution limit on `{base_s}`"
                            ))
                            .with_code("E0257")
                            .with_label(span, "cyclic or excessively deep associated type"),
                        );
                    }
                    return TyId::ERROR;
                }
                let Some(resolved) = resolved_opt else {
                    active.remove(&key);
                    return if collapse_unresolved {
                        TyId::ERROR
                    } else if norm_base == base {
                        ty
                    } else {
                        self.types.assoc(norm_base, interface, name)
                    };
                };

                if self.demand_driven && !self.suppress_macro_dep_recording {
                    for imp_id in proof_impls {
                        self.record_macro_dep(MacroItemKey::Impl(imp_id));
                    }
                    for imp_id in used_impls {
                        self.record_macro_dep(MacroItemKey::Impl(imp_id));
                    }
                }

                let final_ty = if resolved == TyId::ERROR {
                    TyId::ERROR
                } else {
                    self.normalize_concrete_assoc_inner(
                        resolved,
                        span,
                        collapse_unresolved,
                        emit_diag,
                        memo,
                        active,
                        concrete_memo,
                        overflowed,
                        depth + 1,
                    )
                };
                active.remove(&key);
                final_ty
            }
            _ => ty,
        };
        if !*overflowed {
            memo.insert(ty, res);
        }
        res
    }

    /// Runs a bounded fixed-point normalization over `self.impls[*].target_ty` and
    /// `self.impls[*].assoc_types`. When `finalize` is `true`, performs a final pass with
    /// `collapse_unresolved = true, emit_diag = true` to report cyclic/unresolved concrete assocs.
    pub(crate) fn normalize_impl_headers_and_assocs(&mut self, finalize: bool) {
        const MAX_IMPL_NORM_ITERS: usize = 16;
        for _ in 0..MAX_IMPL_NORM_ITERS {
            let mut changed = false;
            for idx in 0..self.impls.len() {
                let impl_id = self.impls[idx].id;
                let span = self.impls[idx].target_span;
                let raw_target = self.impls[idx].target_ty;
                if raw_target != TyId::ERROR && ty_contains_any_assoc(&self.types, raw_target) {
                    let (norm, ov) = self.with_deferred_item(MacroItemKey::Impl(impl_id), |this| {
                        this.normalize_concrete_assoc_ty(raw_target, span, false, false, true)
                    });
                    if !ov && norm != raw_target {
                        self.impls[idx].target_ty = norm;
                        changed = true;
                    }
                }
                let entries: Vec<(Symbol, TyId)> = self.impls[idx]
                    .assoc_types
                    .iter()
                    .map(|(&k, &v)| (k, v))
                    .collect();
                for (sym, raw_ty) in entries {
                    if ty_contains_any_assoc(&self.types, raw_ty) {
                        let (norm, ov) =
                            self.with_deferred_item(MacroItemKey::Impl(impl_id), |this| {
                                this.normalize_concrete_assoc_ty(raw_ty, span, false, false, true)
                            });
                        if !ov && norm != raw_ty {
                            self.impls[idx].assoc_types.insert(sym, norm);
                            changed = true;
                        }
                    }
                }
            }
            if !changed {
                break;
            }
        }
        if !finalize {
            return;
        }
        for idx in 0..self.impls.len() {
            let impl_id = self.impls[idx].id;
            let span = self.impls[idx].target_span;
            let raw_target = self.impls[idx].target_ty;
            if raw_target != TyId::ERROR && ty_contains_any_assoc(&self.types, raw_target) {
                let (norm, _) = self.with_deferred_item(MacroItemKey::Impl(impl_id), |this| {
                    this.normalize_concrete_assoc_ty(raw_target, span, true, true, true)
                });
                self.impls[idx].target_ty = norm;
            }
            let entries: Vec<(Symbol, TyId)> = self.impls[idx]
                .assoc_types
                .iter()
                .map(|(&k, &v)| (k, v))
                .collect();
            for (sym, raw_ty) in entries {
                if ty_contains_any_assoc(&self.types, raw_ty) {
                    let (norm, _) = self.with_deferred_item(MacroItemKey::Impl(impl_id), |this| {
                        this.normalize_concrete_assoc_ty(raw_ty, span, true, true, true)
                    });
                    if norm != raw_ty {
                        self.impls[idx].assoc_types.insert(sym, norm);
                    }
                }
            }
        }
    }

    /// Validates deferred cross-package orphan rules (`E0254`) and overlapping-impl checks
    /// (`E0253`) for any `impl` whose Pass-1a `target_ty` contained concrete `TyKind::Assoc`
    /// or a deferred pre-impl `[N]T` array length. Invalidated impls are marked
    /// `target_ty = TyId::ERROR` (with `assoc_types.clear()`) so Pass 1c and downstream lookups
    /// skip them cleanly.
    pub(crate) fn validate_pending_impl_targets(&mut self) {
        let pending = std::mem::take(&mut self.pending_impl_target_checks);
        if pending.is_empty() {
            return;
        }
        let pending_set: HashSet<ImplId> = pending.iter().map(|p| p.impl_id).collect();
        for check in pending {
            let idx = check.impl_id.index();
            let target_ty = self.impls[idx].target_ty;
            if target_ty == TyId::ERROR {
                self.impls[idx].assoc_types.clear();
                continue;
            }
            let iid = check.iface_id;
            let pkg = check.pkg;
            let target_span = check.target_span;

            // 1. Cross-package orphan rule on normalized target_ty.
            if !self.check_orphan_rule(pkg, iid, target_ty) {
                self.with_deferred_item(MacroItemKey::Impl(check.impl_id), |this| {
                    let iface_s = this.interner.resolve(this.interfaces[iid.index()].name);
                    let target_s = this.ty_name(target_ty);
                    this.diagnostics.push(
                        Diagnostic::error(format!(
                            "cannot implement foreign interface `{iface_s}` for foreign type `{target_s}`"
                        ))
                        .with_code("E0254")
                        .with_label(
                            target_span,
                            "orphan rule: either the interface or target type must be defined in this package",
                        ),
                    );
                });
                self.impls[idx].target_ty = TyId::ERROR;
                self.impls[idx].assoc_types.clear();
                continue;
            }

            // 2. Overlap check against earlier valid impls (`existing.id < check.impl_id`).
            let param_count = self.impls[idx].type_params.len();
            let earlier_conflict = self
                .impls
                .iter()
                .find(|existing| {
                    existing.id.0 < check.impl_id.0
                        && existing.interface == iid
                        && existing.target_ty != TyId::ERROR
                        && (existing.target_ty == target_ty
                            || match_impl_target(
                                &self.types,
                                existing.target_ty,
                                target_ty,
                                existing.type_params.len(),
                            )
                            .is_some()
                            || match_impl_target(
                                &self.types,
                                target_ty,
                                existing.target_ty,
                                param_count,
                            )
                            .is_some())
                })
                .map(|prev| (prev.id, prev.target_span));

            if let Some((prev_id, prev_span)) = earlier_conflict {
                if self.header_stripping {
                    self.duplicate_decls
                        .insert(self.impls[prev_id.index()].decl);
                    self.duplicate_decls.insert(self.impls[idx].decl);
                }
                self.with_deferred_item(MacroItemKey::Impl(prev_id), |this| {
                    let iface_s = this.interner.resolve(this.interfaces[iid.index()].name);
                    let target_s = this.ty_name(target_ty);
                    this.diagnostics.push(
                        Diagnostic::error(format!(
                            "conflicting implementations of interface `{iface_s}` for `{target_s}`"
                        ))
                        .with_code("E0253")
                        .with_label(target_span, "conflicting implementation here")
                        .with_secondary_label(prev_span, "previous implementation here"),
                    );
                });
                self.impls[idx].target_ty = TyId::ERROR;
                self.impls[idx].assoc_types.clear();
                continue;
            }

            // 3. Overlap check against later NON-deferred valid impls (which ran Pass 1a before
            //    `check.impl_id`'s target was normalized).
            let later_conflicts: Vec<(ImplId, TyId, Span)> = self
                .impls
                .iter()
                .filter(|existing| {
                    existing.id.0 > check.impl_id.0
                        && !pending_set.contains(&existing.id)
                        && existing.interface == iid
                        && existing.target_ty != TyId::ERROR
                        && (existing.target_ty == target_ty
                            || match_impl_target(
                                &self.types,
                                existing.target_ty,
                                target_ty,
                                existing.type_params.len(),
                            )
                            .is_some()
                            || match_impl_target(
                                &self.types,
                                target_ty,
                                existing.target_ty,
                                param_count,
                            )
                            .is_some())
                })
                .map(|later| (later.id, later.target_ty, later.target_span))
                .collect();

            for (later_id, later_ty, later_span) in later_conflicts {
                if self.header_stripping {
                    self.duplicate_decls
                        .insert(self.impls[check.impl_id.index()].decl);
                    self.duplicate_decls
                        .insert(self.impls[later_id.index()].decl);
                }
                self.with_deferred_item(MacroItemKey::Impl(check.impl_id), |this| {
                    let iface_s = this.interner.resolve(this.interfaces[iid.index()].name);
                    let target_s = this.ty_name(later_ty);
                    this.diagnostics.push(
                        Diagnostic::error(format!(
                            "conflicting implementations of interface `{iface_s}` for `{target_s}`"
                        ))
                        .with_code("E0253")
                        .with_label(later_span, "conflicting implementation here")
                        .with_secondary_label(target_span, "previous implementation here"),
                    );
                });
                self.impls[later_id.index()].target_ty = TyId::ERROR;
                self.impls[later_id.index()].assoc_types.clear();
            }
        }
    }

    pub(crate) fn normalize_aliases_and_newtypes_non_collapsing(&mut self) {
        for idx in 0..self.type_aliases.len() {
            let raw_ty = self.type_aliases[idx].target;
            if self.ty_has_any_assoc_cached(raw_ty) {
                let aid = crate::TypeAliasId(idx as u32);
                let span = self.type_aliases[idx].target_span;
                let (norm, ov) = self.with_deferred_item(MacroItemKey::TypeAlias(aid), |this| {
                    this.normalize_concrete_assoc_ty(raw_ty, span, false, false, true)
                });
                if !ov && norm != raw_ty {
                    self.type_aliases[idx].target = norm;
                }
            }
        }
        for idx in 0..self.newtypes.len() {
            let raw_ty = self.newtypes[idx].underlying;
            if self.ty_has_any_assoc_cached(raw_ty) {
                let nid = mink_types::NewtypeId(idx as u32);
                let span = self.newtypes[idx].underlying_span;
                let (norm, ov) = self.with_deferred_item(MacroItemKey::Newtype(nid), |this| {
                    this.normalize_concrete_assoc_ty(raw_ty, span, false, false, true)
                });
                if !ov && norm != raw_ty {
                    self.newtypes[idx].underlying = norm;
                }
            }
        }
    }

    /// Normalizes concrete `TyKind::Assoc` projections across all `impl` target types and assoc
    /// bindings, resolves deferred pre-`impl` `[N]T` array lengths, validates deferred impl
    /// orphan/overlap rules, and normalizes type aliases, interfaces (recomputing `object_safe`),
    /// newtypes, structs, enums, cached `type_tys`, pending bounds, map keys, and array checks
    /// right after Pass 1b finishes populating `self.impls[*].assoc_types`.
    pub(crate) fn normalize_nominal_assoc_types(&mut self) {
        let has_deferred_arrays = self.deferred_array_lens.iter().any(|e| !e.discarded);
        if !has_deferred_arrays {
            self.deferred_array_lens.clear();
        }

        // 1. Normalize `impl` target types & associated type values to a bounded fixed point.
        //    If deferred pre-impl `[N]T` array lengths exist, keep unresolved assocs intact until
        //    after Step 1b rewrites `[N]T` lengths.
        self.normalize_impl_headers_and_assocs(!has_deferred_arrays);

        // 1b. If any pre-impl `[N]T` array lengths referenced concrete associated types (via
        //     type annotations, aliases, or newtype conversions), normalize type aliases and
        //     newtypes first so those constants evaluate cleanly, resolve all deferred array
        //     lengths, and then finalize `impl` headers/assocs.
        if has_deferred_arrays {
            self.normalize_aliases_and_newtypes_non_collapsing();
            self.resolve_deferred_array_lens();
            self.normalize_impl_headers_and_assocs(true);
        }

        // 1c. Validate deferred orphan-rule (`E0254`) and overlap (`E0253`) checks for impls
        //     whose targets were normalized or rewritten above.
        self.validate_pending_impl_targets();

        // 2. Normalize type alias targets.
        for idx in 0..self.type_aliases.len() {
            let raw_ty = self.type_aliases[idx].target;
            if self.ty_has_any_assoc_cached(raw_ty) {
                let aid = crate::TypeAliasId(idx as u32);
                let span = self.type_aliases[idx].target_span;
                let (norm, _) = self.with_deferred_item(MacroItemKey::TypeAlias(aid), |this| {
                    this.normalize_concrete_assoc_ty(raw_ty, span, true, true, true)
                });
                self.type_aliases[idx].target = norm;
            }
        }

        // 3. Normalize interface method signatures (and default method FuncSigs), then
        //    recompute strict `object_safe` / `object_safety_reason` for every interface.
        let prev_obj_safe: Vec<bool> = self.interfaces.iter().map(|i| i.object_safe).collect();
        let topo_order = self.iface_topo_order.clone();
        for iid in topo_order {
            let idx = iid.index();
            let method_count = self.interfaces[idx].methods.len();
            let mut iface_changed = false;
            self.with_deferred_item(MacroItemKey::Interface(iid), |this| {
                for m_idx in 0..method_count {
                    let mut m_changed = false;
                    let param_count = this.interfaces[idx].methods[m_idx].params.len();
                    for p_idx in 0..param_count {
                        let (_, raw_pty, pspan) = this.interfaces[idx].methods[m_idx].params[p_idx];
                        if ty_contains_any_assoc(&this.types, raw_pty) {
                            let (norm_pty, _) =
                                this.normalize_concrete_assoc_ty(raw_pty, pspan, true, true, true);
                            if norm_pty != raw_pty {
                                this.interfaces[idx].methods[m_idx].params[p_idx].1 = norm_pty;
                                m_changed = true;
                            }
                        }
                    }
                    if let Some(raw_ve) = this.interfaces[idx].methods[m_idx].variadic_elem
                        && ty_contains_any_assoc(&this.types, raw_ve)
                    {
                        let mspan = this.interfaces[idx].methods[m_idx].name_span;
                        let (norm_ve, _) =
                            this.normalize_concrete_assoc_ty(raw_ve, mspan, true, true, true);
                        if norm_ve != raw_ve {
                            this.interfaces[idx].methods[m_idx].variadic_elem = Some(norm_ve);
                            m_changed = true;
                        }
                    }
                    let raw_ret = this.interfaces[idx].methods[m_idx].return_ty;
                    if ty_contains_any_assoc(&this.types, raw_ret) {
                        let rspan = this.interfaces[idx].methods[m_idx].return_span;
                        let (norm_ret, _) =
                            this.normalize_concrete_assoc_ty(raw_ret, rspan, true, true, true);
                        if norm_ret != raw_ret {
                            this.interfaces[idx].methods[m_idx].return_ty = norm_ret;
                            m_changed = true;
                        }
                    }
                    if m_changed {
                        iface_changed = true;
                        if let Some(dfid) = this.interfaces[idx].methods[m_idx].default_func {
                            let params_clone = this.interfaces[idx].methods[m_idx].params.clone();
                            let ve_clone = this.interfaces[idx].methods[m_idx].variadic_elem;
                            let ret_clone = this.interfaces[idx].methods[m_idx].return_ty;
                            let sig = &mut this.functions[dfid.index()];
                            for (i, (_, pty, _)) in sig.params.iter_mut().enumerate() {
                                *pty = params_clone[i].1;
                            }
                            sig.variadic_elem = ve_clone;
                            sig.return_ty = ret_clone;
                        }
                    }
                }
            });
            let super_non_obj_safe =
                self.interfaces[idx]
                    .super_interfaces
                    .iter()
                    .find_map(|&sup| {
                        let sdef = &self.interfaces[sup.index()];
                        if !sdef.object_safe {
                            let sname = self.interner.resolve(sdef.name);
                            let sreason = sdef
                                .object_safety_reason
                                .as_deref()
                                .unwrap_or("superinterface is not object-safe");
                            Some(format!(
                                "superinterface `{sname}` is not object-safe: {sreason}"
                            ))
                        } else {
                            None
                        }
                    });
            let (object_safe, reason) = if let Some(super_reason) = super_non_obj_safe {
                (false, Some(super_reason))
            } else {
                compute_object_safety(
                    &self.interfaces[idx].methods,
                    &self.types,
                    self.interner,
                    false,
                )
            };
            if iface_changed || object_safe != self.interfaces[idx].object_safe {
                self.interfaces[idx].object_safe = object_safe;
                self.interfaces[idx].object_safety_reason = reason;
            }
        }

        // 4. Normalize newtype underlying types.
        for idx in 0..self.newtypes.len() {
            let raw_ty = self.newtypes[idx].underlying;
            if self.ty_has_any_assoc_cached(raw_ty) {
                let nid = mink_types::NewtypeId(idx as u32);
                let span = self.newtypes[idx].underlying_span;
                let (norm, _) = self.with_deferred_item(MacroItemKey::Newtype(nid), |this| {
                    this.normalize_concrete_assoc_ty(raw_ty, span, true, true, true)
                });
                self.newtypes[idx].underlying = norm;
            }
        }

        // 5. Normalize struct fields.
        for idx in 0..self.structs.len() {
            let sid = mink_types::StructId(idx as u32);
            let field_count = self.structs[idx].fields.len();
            let any_assoc = self.structs[idx]
                .fields
                .iter()
                .any(|f| ty_contains_any_assoc(&self.types, f.ty));
            if any_assoc {
                self.with_deferred_item(MacroItemKey::Struct(sid), |this| {
                    for f_idx in 0..field_count {
                        let raw_ty = this.structs[idx].fields[f_idx].ty;
                        if ty_contains_any_assoc(&this.types, raw_ty) {
                            let span = this.structs[idx].fields[f_idx].name_span;
                            let (norm, _) =
                                this.normalize_concrete_assoc_ty(raw_ty, span, true, true, true);
                            this.structs[idx].fields[f_idx].ty = norm;
                        }
                    }
                });
            }
        }

        // 6. Normalize enum variant payload fields.
        for idx in 0..self.enums.len() {
            let eid = mink_types::EnumId(idx as u32);
            let var_count = self.enums[idx].variants.len();
            let any_assoc = self.enums[idx].variants.iter().any(|v| {
                v.fields
                    .iter()
                    .any(|&f| ty_contains_any_assoc(&self.types, f))
            });
            if any_assoc {
                self.with_deferred_item(MacroItemKey::Enum(eid), |this| {
                    for v_idx in 0..var_count {
                        let f_count = this.enums[idx].variants[v_idx].fields.len();
                        let span = this.enums[idx].variants[v_idx].name_span;
                        for f_idx in 0..f_count {
                            let raw_ty = this.enums[idx].variants[v_idx].fields[f_idx];
                            if ty_contains_any_assoc(&this.types, raw_ty) {
                                let (norm, _) = this
                                    .normalize_concrete_assoc_ty(raw_ty, span, true, true, true);
                                this.enums[idx].variants[v_idx].fields[f_idx] = norm;
                            }
                        }
                    }
                });
            }
        }

        // 7. Re-check object safety if any interface transitioned from provisionally object-safe
        //    to non-object-safe after normalization.
        if prev_obj_safe
            .iter()
            .enumerate()
            .any(|(i, &was)| was && !self.interfaces[i].object_safe)
        {
            self.recheck_newly_non_object_safe_ifaces(&prev_obj_safe);
        }

        // 7b. Validate deferred `map[K]V` key checks now that impls and newtypes are normalized.
        let map_key_checks = std::mem::take(&mut self.pending_map_key_checks);
        for crate::PendingMapKeyCheck {
            item_key,
            key_ty: raw_key,
            span: kspan,
            ..
        } in map_key_checks
        {
            let check_one = |this: &mut Self, record_deps: bool| {
                let norm_key = if ty_contains_any_assoc(&this.types, raw_key) {
                    this.normalize_concrete_assoc_ty(raw_key, kspan, true, false, record_deps)
                        .0
                } else {
                    raw_key
                };
                if norm_key == TyId::ERROR {
                    return;
                }
                let peeled = this.peel_ty(norm_key);
                if !this.types.is_map_key(peeled) {
                    let ks = this.ty_name(norm_key);
                    this.diagnostics.push(
                        Diagnostic::error(format!("type `{ks}` cannot be used as a map key"))
                            .with_code("E0262")
                            .with_label(kspan, "map keys must be integer, `bool`, or `string`"),
                    );
                }
            };
            if let Some(key) = item_key {
                self.with_deferred_item(key, |this| check_one(this, true));
            } else {
                check_one(self, false);
            }
        }

        // 8. Normalize collected array_type_checks, pending_type_bounds, type_tys, and item_ty_deps.
        //    NEVER record macro deps when `item_key == None` or for `self.type_tys` (LSP metadata),
        //    so demand-driven macro compilation never eagerly demands unrelated runtime impls.
        for idx in 0..self.array_type_checks.len() {
            let check = self.array_type_checks[idx];
            if self.ty_has_any_assoc_cached(check.ty) {
                let norm = if let Some(key) = check.item_key {
                    self.with_deferred_item(key, |this| {
                        this.normalize_concrete_assoc_ty(check.ty, check.span, true, false, true)
                            .0
                    })
                } else {
                    self.normalize_concrete_assoc_ty(check.ty, check.span, true, false, false)
                        .0
                };
                self.array_type_checks[idx].ty = norm;
            }
        }
        for idx in 0..self.pending_type_bounds.len() {
            let item_key = self.pending_type_bounds[idx].item_key;
            let raw_ty = self.pending_type_bounds[idx].ty;
            let span = self.pending_type_bounds[idx].span;
            if self.ty_has_any_assoc_cached(raw_ty) {
                let norm = if let Some(key) = item_key {
                    self.with_deferred_item(key, |this| {
                        this.normalize_concrete_assoc_ty(raw_ty, span, true, false, true)
                            .0
                    })
                } else {
                    self.normalize_concrete_assoc_ty(raw_ty, span, true, false, false)
                        .0
                };
                self.pending_type_bounds[idx].ty = norm;
            }
        }
        for idx in 0..self.type_tys.len() {
            let raw_ty = self.type_tys[idx];
            if self.ty_has_any_assoc_cached(raw_ty) {
                let norm = self
                    .normalize_concrete_assoc_ty(raw_ty, Span::DUMMY, true, false, false)
                    .0;
                self.type_tys[idx] = norm;
            }
        }
        if self.demand_driven {
            let dep_keys: Vec<MacroItemKey> = self.item_ty_deps.keys().copied().collect();
            for key in dep_keys {
                let tys = self.item_ty_deps.get(&key).cloned().unwrap_or_default();
                let mut changed = false;
                let mut new_tys = Vec::with_capacity(tys.len());
                for raw_ty in tys {
                    if ty_contains_any_assoc(&self.types, raw_ty) {
                        let norm = self.with_deferred_item(key, |this| {
                            this.normalize_concrete_assoc_ty(raw_ty, Span::DUMMY, true, false, true)
                                .0
                        });
                        if norm != raw_ty {
                            changed = true;
                        }
                        new_tys.push(norm);
                    } else {
                        new_tys.push(raw_ty);
                    }
                }
                if changed {
                    self.item_ty_deps.insert(key, new_tys);
                }
            }
        }
        #[cfg(debug_assertions)]
        self.assert_no_deferred_arrays();
    }

    pub(crate) fn recheck_newly_non_object_safe_ifaces(&mut self, prev_obj_safe: &[bool]) {
        let newly_bad = |iid: InterfaceId, ifaces: &[InterfaceDef]| {
            prev_obj_safe.get(iid.index()).copied().unwrap_or(false)
                && !ifaces[iid.index()].object_safe
        };
        let find_newly_bad = |types: &mink_types::TypeArena,
                              ty: TyId,
                              ifaces: &[InterfaceDef]|
         -> Option<InterfaceId> {
            let mut found = Vec::new();
            collect_ifaces_in_ty(types, ty, &mut found);
            found.into_iter().find(|&iid| newly_bad(iid, ifaces))
        };

        for idx in 0..self.structs.len() {
            let sid = mink_types::StructId(idx as u32);
            let decl_id = self.structs[idx].decl;
            let DeclKind::Struct { fields, .. } = self.ast.decl_kind(decl_id) else {
                continue;
            };
            let field_ids: Vec<_> = self.ast.field_slice(fields).to_vec();
            for (f_idx, fid) in field_ids.into_iter().enumerate() {
                let Some(fty) = self.structs[idx].fields.get(f_idx).map(|f| f.ty) else {
                    continue;
                };
                if let Some(bad_iid) = find_newly_bad(&self.types, fty, &self.interfaces) {
                    let fty_id = self.ast.fields.ty()[fid.index()];
                    let iname = self.interfaces[bad_iid.index()].name;
                    self.with_deferred_item(MacroItemKey::Struct(sid), |this| {
                        this.emit_non_object_safe_error(fty_id, bad_iid, iname);
                    });
                    self.structs[idx].fields[f_idx].ty = TyId::ERROR;
                }
            }
        }
        for idx in 0..self.enums.len() {
            let eid = mink_types::EnumId(idx as u32);
            let decl_id = self.enums[idx].decl;
            let DeclKind::Enum { variants, .. } = self.ast.decl_kind(decl_id) else {
                continue;
            };
            let var_ids: Vec<_> = self.ast.variant_slice(variants).to_vec();
            for (v_idx, vid) in var_ids.into_iter().enumerate() {
                let field_range = self.ast.variants.fields()[vid.index()];
                let field_type_ids: Vec<TypeId> = self.ast.type_slice(field_range).to_vec();
                for (f_idx, fty_id) in field_type_ids.into_iter().enumerate() {
                    let Some(&fty) = self.enums[idx]
                        .variants
                        .get(v_idx)
                        .and_then(|v| v.fields.get(f_idx))
                    else {
                        continue;
                    };
                    if let Some(bad_iid) = find_newly_bad(&self.types, fty, &self.interfaces) {
                        let iname = self.interfaces[bad_iid.index()].name;
                        self.with_deferred_item(MacroItemKey::Enum(eid), |this| {
                            this.emit_non_object_safe_error(fty_id, bad_iid, iname);
                        });
                        self.enums[idx].variants[v_idx].fields[f_idx] = TyId::ERROR;
                    }
                }
            }
        }
        for idx in 0..self.newtypes.len() {
            let nid = mink_types::NewtypeId(idx as u32);
            let underlying = self.newtypes[idx].underlying;
            if let Some(bad_iid) = find_newly_bad(&self.types, underlying, &self.interfaces) {
                let decl_id = self.newtypes[idx].decl;
                if let DeclKind::Newtype {
                    underlying: u_ty_id,
                    ..
                } = self.ast.decl_kind(decl_id)
                {
                    let iname = self.interfaces[bad_iid.index()].name;
                    self.with_deferred_item(MacroItemKey::Newtype(nid), |this| {
                        this.emit_non_object_safe_error(u_ty_id, bad_iid, iname);
                    });
                    self.newtypes[idx].underlying = TyId::ERROR;
                }
            }
        }
    }
}

pub(crate) fn ty_contains_any_assoc(types: &mink_types::TypeArena, root: TyId) -> bool {
    let mut stack = vec![root];
    let mut seen: Option<HashSet<TyId>> = None;
    let mut steps = 0usize;
    while let Some(ty) = stack.pop() {
        steps += 1;
        if steps > 16 {
            let set = seen.get_or_insert_with(HashSet::new);
            if !set.insert(ty) {
                continue;
            }
        }
        match types.kind(ty) {
            TyKind::Assoc { .. } => return true,
            TyKind::Ptr(i)
            | TyKind::Slice(i)
            | TyKind::Array(i, _)
            | TyKind::Chan(i)
            | TyKind::Option(i) => stack.push(*i),
            TyKind::Map(a, b) | TyKind::Result(a, b) => {
                stack.push(*a);
                stack.push(*b);
            }
            TyKind::Struct(_, args)
            | TyKind::Enum(_, args)
            | TyKind::Newtype(_, args)
            | TyKind::Tuple(args) => stack.extend(args.iter().copied()),
            TyKind::Func { params, ret, .. } => {
                stack.extend(params.iter().copied());
                stack.push(*ret);
            }
            _ => {}
        }
    }
    false
}

pub(crate) fn compute_object_safety(
    methods: &[InterfaceMethodDef],
    types: &mink_types::TypeArena,
    interner: &mink_span::Interner,
    allow_concrete_assoc: bool,
) -> (bool, Option<String>) {
    for m in methods {
        let mname = interner.resolve(m.name);
        if matches!(m.receiver, ReceiverKind::None) {
            return (
                false,
                Some(format!("method `{mname}` has no `self` receiver")),
            );
        }
        if !m.type_params.is_empty() {
            return (
                false,
                Some(format!("method `{mname}` has generic type parameters")),
            );
        }
        for (_, pty, _) in &m.params {
            if let Some(reason) =
                find_non_object_safe_ty(*pty, mname, types, interner, allow_concrete_assoc)
            {
                return (false, Some(reason));
            }
        }
        if let Some(reason) =
            find_non_object_safe_ty(m.return_ty, mname, types, interner, allow_concrete_assoc)
        {
            return (false, Some(reason));
        }
    }
    (true, None)
}

fn find_non_object_safe_ty(
    ty: TyId,
    method_name: &str,
    types: &mink_types::TypeArena,
    interner: &mink_span::Interner,
    allow_concrete_assoc: bool,
) -> Option<String> {
    fn inner(
        ty: TyId,
        method_name: &str,
        types: &mink_types::TypeArena,
        interner: &mink_span::Interner,
        allow_concrete_assoc: bool,
        visited: &mut HashSet<TyId>,
    ) -> Option<String> {
        if !visited.insert(ty) {
            return None;
        }
        match types.kind(ty) {
            TyKind::Param(_, _) => Some(format!(
                "method `{method_name}` mentions `Self` in its signature"
            )),
            TyKind::Assoc { base, name, .. } => {
                if !allow_concrete_assoc || assoc_base_is_param_rooted(types, *base) {
                    Some(format!(
                        "method `{method_name}` uses associated type `{}`",
                        interner.resolve(*name)
                    ))
                } else {
                    inner(
                        *base,
                        method_name,
                        types,
                        interner,
                        allow_concrete_assoc,
                        visited,
                    )
                }
            }
            TyKind::Ptr(i)
            | TyKind::Slice(i)
            | TyKind::Array(i, _)
            | TyKind::Chan(i)
            | TyKind::Option(i) => inner(
                *i,
                method_name,
                types,
                interner,
                allow_concrete_assoc,
                visited,
            ),
            TyKind::Map(k, v) | TyKind::Result(k, v) => inner(
                *k,
                method_name,
                types,
                interner,
                allow_concrete_assoc,
                visited,
            )
            .or_else(|| {
                inner(
                    *v,
                    method_name,
                    types,
                    interner,
                    allow_concrete_assoc,
                    visited,
                )
            }),
            TyKind::Struct(_, args)
            | TyKind::Enum(_, args)
            | TyKind::Newtype(_, args)
            | TyKind::Tuple(args) => args.iter().find_map(|&a| {
                inner(
                    a,
                    method_name,
                    types,
                    interner,
                    allow_concrete_assoc,
                    visited,
                )
            }),
            TyKind::Func { params, ret, .. } => params
                .iter()
                .find_map(|&p| {
                    inner(
                        p,
                        method_name,
                        types,
                        interner,
                        allow_concrete_assoc,
                        visited,
                    )
                })
                .or_else(|| {
                    inner(
                        *ret,
                        method_name,
                        types,
                        interner,
                        allow_concrete_assoc,
                        visited,
                    )
                }),
            _ => None,
        }
    }
    let mut visited = HashSet::new();
    inner(
        ty,
        method_name,
        types,
        interner,
        allow_concrete_assoc,
        &mut visited,
    )
}

pub(crate) fn collect_ifaces_in_ty(
    types: &mink_types::TypeArena,
    ty: TyId,
    out: &mut Vec<InterfaceId>,
) {
    fn inner(
        types: &mink_types::TypeArena,
        ty: TyId,
        visited: &mut HashSet<TyId>,
        out: &mut Vec<InterfaceId>,
    ) {
        if !visited.insert(ty) {
            return;
        }
        match types.kind(ty) {
            TyKind::Interface(iid) => out.push(*iid),
            TyKind::Ptr(i)
            | TyKind::Slice(i)
            | TyKind::Array(i, _)
            | TyKind::Chan(i)
            | TyKind::Option(i) => inner(types, *i, visited, out),
            TyKind::Map(k, v) | TyKind::Result(k, v) => {
                inner(types, *k, visited, out);
                inner(types, *v, visited, out);
            }
            TyKind::Struct(_, args)
            | TyKind::Enum(_, args)
            | TyKind::Newtype(_, args)
            | TyKind::Tuple(args) => {
                for &a in args {
                    inner(types, a, visited, out);
                }
            }
            TyKind::Func { params, ret, .. } => {
                for &p in params {
                    inner(types, p, visited, out);
                }
                inner(types, *ret, visited, out);
            }
            TyKind::Assoc { base, .. } => inner(types, *base, visited, out),
            _ => {}
        }
    }
    let mut visited = HashSet::new();
    inner(types, ty, &mut visited, out);
}

pub(crate) fn find_non_object_safe_iface_in_ty(
    types: &mink_types::TypeArena,
    ty: TyId,
    interfaces: &[InterfaceDef],
) -> Option<InterfaceId> {
    let mut ifaces = Vec::new();
    collect_ifaces_in_ty(types, ty, &mut ifaces);
    ifaces
        .into_iter()
        .find(|&iid| !interfaces[iid.index()].object_safe)
}

fn ty_contains_non_object_safe_iface(
    types: &mink_types::TypeArena,
    ty: TyId,
    obj_safe_flags: &[bool],
) -> bool {
    fn inner(
        types: &mink_types::TypeArena,
        ty: TyId,
        obj_safe_flags: &[bool],
        visited: &mut HashSet<TyId>,
    ) -> bool {
        if !visited.insert(ty) {
            return false;
        }
        match types.kind(ty) {
            TyKind::Interface(iid) => !obj_safe_flags.get(iid.index()).copied().unwrap_or(true),
            TyKind::Ptr(i)
            | TyKind::Slice(i)
            | TyKind::Array(i, _)
            | TyKind::Chan(i)
            | TyKind::Option(i) => inner(types, *i, obj_safe_flags, visited),
            TyKind::Map(k, v) | TyKind::Result(k, v) => {
                inner(types, *k, obj_safe_flags, visited)
                    || inner(types, *v, obj_safe_flags, visited)
            }
            TyKind::Struct(_, args)
            | TyKind::Enum(_, args)
            | TyKind::Newtype(_, args)
            | TyKind::Tuple(args) => args
                .iter()
                .any(|&a| inner(types, a, obj_safe_flags, visited)),
            TyKind::Func { params, ret, .. } => {
                params
                    .iter()
                    .any(|&p| inner(types, p, obj_safe_flags, visited))
                    || inner(types, *ret, obj_safe_flags, visited)
            }
            TyKind::Assoc { base, .. } => inner(types, *base, obj_safe_flags, visited),
            _ => false,
        }
    }
    let mut visited = HashSet::new();
    inner(types, ty, obj_safe_flags, &mut visited)
}

fn assoc_base_is_param_rooted(types: &mink_types::TypeArena, mut ty: TyId) -> bool {
    loop {
        match *types.kind(ty) {
            TyKind::Param(_, _) => return true,
            TyKind::Assoc { base, .. } => ty = base,
            _ => return false,
        }
    }
}

pub(crate) fn ty_contains_unresolved_assoc(
    types: &mink_types::TypeArena,
    ty: TyId,
    self_ty: Option<TyId>,
    impl_iface: Option<InterfaceId>,
) -> bool {
    match types.kind(ty) {
        TyKind::Assoc { .. }
        | TyKind::Ptr(_)
        | TyKind::Slice(_)
        | TyKind::Array(_, _)
        | TyKind::Chan(_)
        | TyKind::Option(_)
        | TyKind::Map(_, _)
        | TyKind::Result(_, _)
        | TyKind::Struct(_, _)
        | TyKind::Enum(_, _)
        | TyKind::Newtype(_, _)
        | TyKind::Tuple(_)
        | TyKind::Func { .. } => {}
        _ => return false,
    }
    let mut visited = HashSet::new();
    ty_contains_unresolved_assoc_inner(types, ty, self_ty, impl_iface, &mut visited)
}

fn ty_contains_unresolved_assoc_inner(
    types: &mink_types::TypeArena,
    ty: TyId,
    self_ty: Option<TyId>,
    impl_iface: Option<InterfaceId>,
    visited: &mut HashSet<TyId>,
) -> bool {
    if !visited.insert(ty) {
        return false;
    }
    match types.kind(ty) {
        TyKind::Assoc {
            base, interface, ..
        } => {
            if !assoc_base_is_param_rooted(types, *base) {
                return true;
            }
            if let (Some(st), Some(ii)) = (self_ty, impl_iface)
                && *base == st
                && *interface == ii
            {
                return true;
            }
            ty_contains_unresolved_assoc_inner(types, *base, self_ty, impl_iface, visited)
        }
        TyKind::Ptr(i)
        | TyKind::Slice(i)
        | TyKind::Array(i, _)
        | TyKind::Chan(i)
        | TyKind::Option(i) => {
            ty_contains_unresolved_assoc_inner(types, *i, self_ty, impl_iface, visited)
        }
        TyKind::Map(a, b) | TyKind::Result(a, b) => {
            ty_contains_unresolved_assoc_inner(types, *a, self_ty, impl_iface, visited)
                || ty_contains_unresolved_assoc_inner(types, *b, self_ty, impl_iface, visited)
        }
        TyKind::Struct(_, args)
        | TyKind::Enum(_, args)
        | TyKind::Newtype(_, args)
        | TyKind::Tuple(args) => args
            .iter()
            .any(|&a| ty_contains_unresolved_assoc_inner(types, a, self_ty, impl_iface, visited)),
        TyKind::Func { params, ret, .. } => {
            params.iter().any(|&p| {
                ty_contains_unresolved_assoc_inner(types, p, self_ty, impl_iface, visited)
            }) || ty_contains_unresolved_assoc_inner(types, *ret, self_ty, impl_iface, visited)
        }
        _ => false,
    }
}

pub(crate) fn ty_contains_param_ge(
    types: &mink_types::TypeArena,
    root: TyId,
    min_idx: u32,
) -> bool {
    let mut stack = vec![root];
    let mut seen = HashSet::new();
    while let Some(ty) = stack.pop() {
        if !seen.insert(ty) {
            continue;
        }
        match types.kind(ty) {
            TyKind::Param(idx, _) => {
                if *idx >= min_idx {
                    return true;
                }
            }
            TyKind::Ptr(a)
            | TyKind::Slice(a)
            | TyKind::Array(a, _)
            | TyKind::Chan(a)
            | TyKind::Option(a)
            | TyKind::Assoc { base: a, .. } => stack.push(*a),
            TyKind::Map(a, b) | TyKind::Result(a, b) => {
                stack.push(*a);
                stack.push(*b);
            }
            TyKind::Struct(_, args)
            | TyKind::Enum(_, args)
            | TyKind::Newtype(_, args)
            | TyKind::Tuple(args) => stack.extend(args.iter().copied()),
            TyKind::Func { params, ret, .. } => {
                stack.extend(params.iter().copied());
                stack.push(*ret);
            }
            _ => {}
        }
    }
    false
}
