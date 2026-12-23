//! Interface resolution, object-safety analysis, `impl Interface for Type` verification,
//! cross-package orphan rule checking, default method registration, and bound satisfaction queries.

use std::collections::{HashMap, HashSet};

use mink_ast::{
    AssocTypeBindId, DeclId, DeclKind, IdxRange, ReceiverKind, TypeId, TypeKind, TypeParamId,
};
use mink_diagnostics::Diagnostic;
use mink_span::{PkgId, Span, Symbol};
use mink_types::{
    AssocTypeDef, FuncId, ImplId, InterfaceDef, InterfaceId, InterfaceImpl, InterfaceMethodDef,
    TyId, TyKind, TypeParamDef,
    subst::{match_impl_target, substitute_self_and_assoc},
};

use crate::{FuncSig, PackageChecker, TypeScope};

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
                    Some(iid)
                } else {
                    let s = self.interner.resolve(sym);
                    self.diagnostics.push(
                        Diagnostic::error(format!("`{s}` is not an interface"))
                            .with_code("E0255")
                            .with_label(span, "expected an interface name"),
                    );
                    None
                }
            }
            TypeKind::Assoc { base, name, .. } => {
                if let TypeKind::Named(pkg_alias) = self.ast.type_kind(base)
                    && let Some(&target_pkg) = self.pkg_imports[pkg.index()].get(&pkg_alias)
                {
                    if let Some(&iid) = self.interface_by_name.get(&(target_pkg, name)) {
                        self.check_exported(pkg, target_pkg, name, span, "interface");
                        return Some(iid);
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

    pub(crate) fn resolve_interfaces(&mut self) {
        let count = self.interfaces.len();
        for idx in 0..count {
            let iid = InterfaceId(idx as u32);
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

            let self_ty = self.types.param(0, self.self_sym);
            let mut assoc_defs = Vec::new();
            let mut assoc_map: HashMap<Symbol, TyId> = HashMap::new();
            let mut seen_assocs: HashMap<Symbol, Span> = HashMap::new();

            let assoc_ids: Vec<_> = self.ast.assoc_type_decl_slice(assoc_types).to_vec();
            for aid in assoc_ids {
                let aname = self.ast.assoc_type_decls.name()[aid.index()];
                let aspan = self.ast.assoc_type_decls.name_span()[aid.index()];
                if let Some(&prev) = seen_assocs.get(&aname) {
                    let s = self.interner.resolve(aname);
                    self.diagnostics.push(
                        Diagnostic::error(format!("duplicate associated type `{s}`"))
                            .with_code("E0251")
                            .with_label(aspan, "redefined here")
                            .with_secondary_label(prev, "first declared here"),
                    );
                    continue;
                }
                seen_assocs.insert(aname, aspan);
                let proj = self.types.assoc(self_ty, iid, aname);
                assoc_map.insert(aname, proj);
                assoc_defs.push(AssocTypeDef {
                    name: aname,
                    span: aspan,
                });
            }
            self.interfaces[idx].assoc_types = assoc_defs;

            let iface_scope = TypeScope {
                pkg,
                params: vec![TypeParamDef {
                    index: 0,
                    name: self.self_sym,
                    span: iface_name_span,
                    bounds: vec![iid],
                }],
                self_ty: Some(self_ty),
                assoc_map,
            };

            let method_ids: Vec<DeclId> = self.ast.decl_slice(methods).to_vec();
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
                } = self.ast.decl_kind(mid)
                else {
                    continue;
                };

                if !type_params.is_empty() {
                    self.diagnostics.push(
                        Diagnostic::error(
                            "interface methods cannot declare their own type parameters",
                        )
                        .with_code("E0252")
                        .with_label(name_span, "generic interface methods are not supported"),
                    );
                }

                if let Some(&prev) = seen_methods.get(&name) {
                    let s = self.interner.resolve(name);
                    self.diagnostics.push(
                        Diagnostic::error(format!("duplicate interface method `{s}`"))
                            .with_code("E0200")
                            .with_label(name_span, "redefined here")
                            .with_secondary_label(prev, "first declared here"),
                    );
                    continue;
                }
                seen_methods.insert(name, name_span);

                let param_ids: Vec<_> = self.ast.param_slice(params).to_vec();
                let mut param_sigs = Vec::with_capacity(param_ids.len());
                for pid in param_ids {
                    let pname = self.ast.params.name()[pid.index()];
                    let pname_span = self.ast.params.name_span()[pid.index()];
                    let pty_id = self.ast.params.ty()[pid.index()];
                    let pty = self.resolve_type(pty_id, &iface_scope);
                    param_sigs.push((pname, pty, pname_span));
                }

                let (return_ty, return_span) = match return_type {
                    Some(ty_id) => (
                        self.resolve_type(ty_id, &iface_scope),
                        self.ast.type_span(ty_id),
                    ),
                    None => (TyId::UNIT, name_span),
                };

                let default_func = body.map(|body_stmt| {
                    let fid = FuncId(self.functions.len() as u32);
                    let base_name = format!(
                        "{}__{}",
                        self.interner.resolve(iface_name),
                        self.interner.resolve(name)
                    );
                    let link_name = if pkg == PkgId::ROOT {
                        base_name
                    } else {
                        format!("{}__{base_name}", self.pkg_name_str(pkg))
                    };
                    self.functions.push(FuncSig {
                        id: fid,
                        pkg,
                        decl: mid,
                        link_name,
                        name,
                        name_span,
                        type_params: vec![TypeParamDef {
                            index: 0,
                            name: self.self_sym,
                            span: iface_name_span,
                            bounds: vec![iid],
                        }],
                        impl_type_param_count: 1,
                        owner_ty: Some(self_ty),
                        impl_id: None,
                        receiver,
                        params: param_sigs.clone(),
                        return_ty,
                        return_span,
                        body: body_stmt,
                        is_closure: false,
                        captures: Vec::new(),
                    });
                    self.decl_to_func[mid.index()] = Some(fid);
                    self.func_locals.push(Vec::new());
                    fid
                });

                resolved_methods.push(InterfaceMethodDef {
                    name,
                    name_span,
                    decl: mid,
                    receiver,
                    params: param_sigs,
                    return_ty,
                    return_span,
                    default_body: body,
                    default_func,
                });
            }

            let (object_safe, reason) =
                compute_object_safety(&resolved_methods, &self.types, self.interner);
            self.interfaces[idx].methods = resolved_methods;
            self.interfaces[idx].object_safe = object_safe;
            self.interfaces[idx].object_safety_reason = reason;
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn register_interface_impl(
        &mut self,
        pkg: PkgId,
        decl_id: DeclId,
        type_params: IdxRange<TypeParamId>,
        iface_ty_id: TypeId,
        target_ty_id: TypeId,
        assoc_bindings: IdxRange<AssocTypeBindId>,
        methods: IdxRange<DeclId>,
    ) {
        let Some(iid) = self.resolve_interface_ref(pkg, iface_ty_id) else {
            return;
        };

        let impl_tparams = self.resolve_type_params(pkg, type_params, 0);
        let base_scope = TypeScope {
            pkg,
            params: impl_tparams.clone(),
            self_ty: None,
            assoc_map: HashMap::new(),
        };
        let target_ty = self.resolve_type(target_ty_id, &base_scope);
        let target_span = self.ast.type_span(target_ty_id);
        if target_ty == TyId::ERROR {
            return;
        }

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
            return;
        }

        if let Some(prev) = self.find_overlapping_impl(iid, target_ty, impl_tparams.len()) {
            let iface_s = self.interner.resolve(self.interfaces[iid.index()].name);
            let target_s = self.ty_name(target_ty);
            self.diagnostics.push(
                Diagnostic::error(format!(
                    "conflicting implementations of interface `{iface_s}` for `{target_s}`"
                ))
                .with_code("E0253")
                .with_label(target_span, "conflicting implementation here")
                .with_secondary_label(prev.target_span, "previous implementation here"),
            );
            return;
        }

        let iface_def: InterfaceDef = self.interfaces[iid.index()].clone();
        let mut assoc_map: HashMap<Symbol, TyId> = HashMap::new();
        let mut seen_assocs: HashMap<Symbol, Span> = HashMap::new();
        let bind_scope = TypeScope {
            pkg,
            params: impl_tparams.clone(),
            self_ty: Some(target_ty),
            assoc_map: HashMap::new(),
        };
        let bind_ids: Vec<_> = self.ast.assoc_type_bind_slice(assoc_bindings).to_vec();
        for bid in bind_ids {
            let aname = self.ast.assoc_type_binds.name()[bid.index()];
            let aspan = self.ast.assoc_type_binds.name_span()[bid.index()];
            let aty_id = self.ast.assoc_type_binds.ty()[bid.index()];
            let aty = self.resolve_type(aty_id, &bind_scope);

            if !iface_def.assoc_types.iter().any(|a| a.name == aname) {
                let as_s = self.interner.resolve(aname);
                let is_s = self.interner.resolve(iface_def.name);
                self.diagnostics.push(
                    Diagnostic::error(format!(
                        "interface `{is_s}` has no associated type `{as_s}`"
                    ))
                    .with_code("E0251")
                    .with_label(aspan, "unknown associated type")
                    .with_secondary_label(iface_def.name_span, "interface defined here"),
                );
                continue;
            }
            if let Some(&prev) = seen_assocs.get(&aname) {
                let as_s = self.interner.resolve(aname);
                self.diagnostics.push(
                    Diagnostic::error(format!("duplicate associated type binding `{as_s}`"))
                        .with_code("E0251")
                        .with_label(aspan, "bound more than once")
                        .with_secondary_label(prev, "first bound here"),
                );
                continue;
            }
            seen_assocs.insert(aname, aspan);
            assoc_map.insert(aname, aty);
        }

        for req_assoc in &iface_def.assoc_types {
            if let std::collections::hash_map::Entry::Vacant(e) = assoc_map.entry(req_assoc.name) {
                let as_s = self.interner.resolve(req_assoc.name);
                let is_s = self.interner.resolve(iface_def.name);
                let ts = self.ty_name(target_ty);
                self.diagnostics.push(
                    Diagnostic::error(format!(
                        "missing associated type `{as_s}` in implementation of `{is_s}` for `{ts}`"
                    ))
                    .with_code("E0251")
                    .with_label(target_span, format!("missing `type {as_s} = ...`"))
                    .with_secondary_label(req_assoc.span, "required by interface here"),
                );
                e.insert(TyId::ERROR);
            }
        }

        let impl_id = ImplId(self.impls.len() as u32);
        let method_scope = TypeScope {
            pkg,
            params: impl_tparams.clone(),
            self_ty: Some(target_ty),
            assoc_map: assoc_map.clone(),
        };

        let method_ids: Vec<DeclId> = self.ast.decl_slice(methods).to_vec();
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
                let ms = self.interner.resolve(name);
                self.diagnostics.push(
                    Diagnostic::error(format!("duplicate method `{ms}` in `impl` block"))
                        .with_code("E0200")
                        .with_label(name_span, "redefined here"),
                );
                continue;
            }

            let Some(iface_method) = iface_def.methods.iter().find(|m| m.name == name) else {
                let ms = self.interner.resolve(name);
                let is_s = self.interner.resolve(iface_def.name);
                self.diagnostics.push(
                    Diagnostic::error(format!(
                        "method `{ms}` is not a member of interface `{is_s}`"
                    ))
                    .with_code("E0252")
                    .with_label(name_span, "not declared in interface")
                    .with_secondary_label(iface_def.name_span, "interface defined here"),
                );
                continue;
            };

            let Some(fid) = self.register_func(
                pkg,
                mid,
                None,
                Some(target_ty),
                Some(impl_id),
                &method_scope,
            ) else {
                continue;
            };

            let sig = self.functions[fid.index()].clone();
            let recv_matches = matches!(
                (iface_method.receiver, sig.receiver),
                (ReceiverKind::None, ReceiverKind::None)
                    | (ReceiverKind::Value(_), ReceiverKind::Value(_))
                    | (ReceiverKind::Ptr(_), ReceiverKind::Ptr(_))
            );
            if !recv_matches {
                let ms = self.interner.resolve(name);
                self.diagnostics.push(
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

            if sig.params.len() != iface_method.params.len() {
                let ms = self.interner.resolve(name);
                self.diagnostics.push(
                    Diagnostic::error(format!(
                        "method `{ms}` has {} parameter(s), but interface declares {}",
                        sig.params.len(),
                        iface_method.params.len()
                    ))
                    .with_code("E0252")
                    .with_label(sig.name_span, "wrong number of parameters")
                    .with_secondary_label(iface_method.name_span, "interface declares method here"),
                );
            } else {
                for (i, (_, actual_pty, pspan)) in sig.params.iter().enumerate() {
                    let expected_pty = substitute_self_and_assoc(
                        &mut self.types,
                        iface_method.params[i].1,
                        target_ty,
                        iid,
                        &assoc_map,
                    );
                    if expected_pty != TyId::ERROR
                        && *actual_pty != TyId::ERROR
                        && expected_pty != *actual_pty
                    {
                        let exp_s = self.ty_name(expected_pty);
                        let got_s = self.ty_name(*actual_pty);
                        let ms = self.interner.resolve(name);
                        self.diagnostics.push(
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

            let expected_ret = substitute_self_and_assoc(
                &mut self.types,
                iface_method.return_ty,
                target_ty,
                iid,
                &assoc_map,
            );
            if expected_ret != TyId::ERROR
                && sig.return_ty != TyId::ERROR
                && expected_ret != sig.return_ty
            {
                let exp_s = self.ty_name(expected_ret);
                let got_s = self.ty_name(sig.return_ty);
                let ms = self.interner.resolve(name);
                self.diagnostics.push(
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

            provided.insert(name, fid);
        }

        let mut method_funcs = Vec::with_capacity(iface_def.methods.len());
        let mut method_is_default = Vec::with_capacity(iface_def.methods.len());
        for im in &iface_def.methods {
            if let Some(&fid) = provided.get(&im.name) {
                method_funcs.push(fid);
                method_is_default.push(false);
            } else if let Some(dfid) = im.default_func {
                method_funcs.push(dfid);
                method_is_default.push(true);
            } else {
                let ms = self.interner.resolve(im.name);
                let is_s = self.interner.resolve(iface_def.name);
                let ts = self.ty_name(target_ty);
                self.diagnostics.push(
                    Diagnostic::error(format!(
                        "missing method `{ms}` in implementation of `{is_s}` for `{ts}`"
                    ))
                    .with_code("E0250")
                    .with_label(target_span, format!("missing `{ms}`"))
                    .with_secondary_label(im.name_span, "required by interface here"),
                );
                method_funcs.push(FuncId(0));
                method_is_default.push(false);
            }
        }

        self.impls.push(InterfaceImpl {
            id: impl_id,
            pkg,
            decl: decl_id,
            interface: iid,
            type_params: impl_tparams,
            target_ty,
            target_span,
            assoc_types: assoc_map,
            method_funcs,
            method_is_default,
        });
    }

    fn check_orphan_rule(&self, pkg: PkgId, iid: InterfaceId, target_ty: TyId) -> bool {
        let iface_is_local = self.interfaces[iid.index()].pkg == pkg;
        let target_is_local = match *self.types.kind(target_ty) {
            TyKind::Struct(sid, _) => self.structs[sid.index()].pkg == pkg,
            TyKind::Enum(eid, _) => self.enums[eid.index()].pkg == pkg,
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
        self.impls.iter().find(|existing| {
            existing.interface == iid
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

    pub(crate) fn find_interface_impl(
        &self,
        ty: TyId,
        iid: InterfaceId,
        active_params: &[TypeParamDef],
    ) -> Option<ImplMatch> {
        if ty == TyId::ERROR {
            return Some(ImplMatch::ParamBound);
        }
        if let TyKind::Param(idx, _) = *self.types.kind(ty)
            && active_params
                .iter()
                .find(|p| p.index == idx)
                .is_some_and(|p| p.bounds.contains(&iid))
        {
            return Some(ImplMatch::ParamBound);
        }

        for imp in &self.impls {
            if imp.interface != iid {
                continue;
            }
            if let Some(matched) =
                match_impl_target(&self.types, imp.target_ty, ty, imp.type_params.len())
            {
                let bounds_ok = imp.type_params.iter().enumerate().all(|(i, tp)| {
                    tp.bounds.iter().all(|&req_iid| {
                        self.find_interface_impl(matched[i], req_iid, active_params)
                            .is_some()
                    })
                });
                if bounds_ok {
                    return Some(ImplMatch::Impl {
                        impl_id: imp.id,
                        type_args: matched,
                    });
                }
            }
        }
        None
    }
}

fn compute_object_safety(
    methods: &[InterfaceMethodDef],
    types: &mink_types::TypeArena,
    interner: &mink_span::Interner,
) -> (bool, Option<String>) {
    for m in methods {
        let mname = interner.resolve(m.name);
        if matches!(m.receiver, ReceiverKind::None) {
            return (
                false,
                Some(format!("method `{mname}` has no `self` receiver")),
            );
        }
        for (_, pty, _) in &m.params {
            if let Some(reason) = find_non_object_safe_ty(*pty, mname, types, interner) {
                return (false, Some(reason));
            }
        }
        if let Some(reason) = find_non_object_safe_ty(m.return_ty, mname, types, interner) {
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
) -> Option<String> {
    match types.kind(ty) {
        TyKind::Param(_, _) => Some(format!(
            "method `{method_name}` mentions `Self` in its signature"
        )),
        TyKind::Assoc { name, .. } => Some(format!(
            "method `{method_name}` uses associated type `{}`",
            interner.resolve(*name)
        )),
        TyKind::Ptr(inner) | TyKind::Slice(inner) | TyKind::Chan(inner) | TyKind::Option(inner) => {
            find_non_object_safe_ty(*inner, method_name, types, interner)
        }
        TyKind::Map(k, v) | TyKind::Result(k, v) => {
            find_non_object_safe_ty(*k, method_name, types, interner)
                .or_else(|| find_non_object_safe_ty(*v, method_name, types, interner))
        }
        TyKind::Struct(_, args) | TyKind::Enum(_, args) | TyKind::Tuple(args) => args
            .iter()
            .find_map(|&a| find_non_object_safe_ty(a, method_name, types, interner)),
        _ => None,
    }
}
