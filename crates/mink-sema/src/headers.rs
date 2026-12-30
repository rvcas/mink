//! Declaration-header-only semantic analysis for compile-time macro stripping.
//!
//! Runs `mink-sema`'s real `TypeArena`, alias expansion, interface/superinterface
//! resolution, associated-type projection/normalization, constant evaluation, and
//! nominal bound validation — skipping globals, function bodies, cycle checks,
//! layouts, and escape analysis — with an isolated throwaway `DiagnosticBag` and
//! an optional `skip_decls` exclusion set.

use std::collections::{HashMap, HashSet, VecDeque};

use mink_ast::{AssocTypeBindId, Ast, DeclId, DeclKind, IdxRange, TypeId, TypeKind, TypeParamId};
use mink_diagnostics::{Diagnostic, DiagnosticBag};
use mink_span::{Interner, PkgId, Span, Symbol};
use mink_types::{
    EnumDef, EnumId, FieldDef, ImplId, InterfaceDef, InterfaceId, InterfaceImpl, NewtypeDef,
    NewtypeId, OwnerType, StructDef, StructId, TyId, TyKind, TypeArena, TypeParamDef, VariantDef,
};

use crate::{
    ConstDef, FuncSig, MacroItemKey, PackageChecker, ResolveState, TypeAliasDef, TypeAliasId,
    TypeResolution, TypeScope, iface,
};

/// Constant / const-conversion dependency edge recorded during `lookup_or_eval_const`
/// and `resolve_const_conv_target` when resolving declaration headers for compile-time stripping.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum HeaderConstDep {
    Const(DeclId),
    TypeAlias(TypeAliasId),
    Newtype(NewtypeId),
}

/// Read-only result of running `mink-sema` declaration-header resolution (Passes 1–7
/// and header nominal bound validation, skipping bodies/globals/escape/layouts) with
/// `macro_mode = true` and `skip_decls` excluded.
#[derive(Debug)]
pub struct PackageHeaders {
    pub types: TypeArena,
    pub structs: Vec<StructDef>,
    pub enums: Vec<EnumDef>,
    pub newtypes: Vec<NewtypeDef>,
    pub type_aliases: Vec<TypeAliasDef>,
    pub interfaces: Vec<InterfaceDef>,
    pub impls: Vec<InterfaceImpl>,
    pub consts: Vec<ConstDef>,
    pub functions: Vec<FuncSig>,
    pub type_resolutions: Vec<Option<TypeResolution>>,
    pub type_tys: Vec<TyId>,
    /// Every `DeclId` (top-level decl, or individual inherent method `DeclId`) that
    /// experienced any header semantic error, failed const eval, or violated a header
    /// nominal bound in this pass. Errors on methods inside a trait `impl` map to the
    /// enclosing trait `impl`'s `DeclId`.
    pub error_decls: HashSet<DeclId>,
    /// Every `DeclId` (both first and duplicate) involved in duplicate declaration
    /// diagnostics (`E0221`, `E0200`, `E0201`, `E0253`). Neither duplicate may be stripped.
    pub duplicate_decls: HashSet<DeclId>,
    /// Constant and const-conversion dependencies keyed by owning declaration `DeclId`.
    pub const_deps: HashMap<DeclId, Vec<HeaderConstDep>>,
    /// Trait `impl` `DeclId`s that won a multi-candidate associated-type projection
    /// (`candidates.len() > 1`) while not already deprioritized. Used by `strip_compile_time_decls`
    /// to re-baseline `effective_orig_errors` cleanly whenever a winning CT `impl` is stripped.
    pub ambiguous_winner_impls: HashSet<DeclId>,
}

/// Runs `mink-sema` Passes 1–7 (`macro_mode = true`, `header_stripping = true`,
/// skipping `skip_decls`, bodies, globals, layouts, cycle checks, and escape analysis)
/// into a throwaway `DiagnosticBag`.
pub fn check_package_headers_for_stripping(
    ast: &Ast,
    skip_decls: &HashSet<DeclId>,
    deprioritized_impls: Option<&HashSet<DeclId>>,
    interner: &mut Interner,
) -> PackageHeaders {
    let mut diags = DiagnosticBag::new();
    let mut checker = PackageChecker::new(
        ast,
        interner,
        &mut diags,
        true,
        None,
        true,
        Some(skip_decls),
        deprioritized_impls,
    );

    checker.collect_types();
    checker.collect_const_shells();
    checker.resolve_nominal_type_params();
    checker.collect_interface_assoc_types();
    checker.resolve_interface_embeddings();
    checker.snapshot_deferred_error_decls();

    checker.defer_assoc_resolution = true;
    checker.defer_pre_impl_nominal = true;
    checker.resolve_type_aliases();
    checker.resolve_interfaces();
    checker.resolve_newtypes();
    checker.resolve_struct_fields();
    checker.resolve_enum_variants();
    checker.defer_assoc_resolution = false;
    checker.defer_pre_impl_nominal = false;
    checker.hit_deferred_assoc = false;

    checker.collect_functions_and_impls();
    checker.record_var_and_extern_name_collisions();
    checker.validate_pending_type_bounds();
    checker.validate_header_nominal_bounds();

    let mut error_decls = checker.header_error_decls.clone();
    error_decls.extend(checker.duplicate_decls.iter().copied());
    for (&key, bag) in &checker.deferred_diags {
        if bag.has_errors()
            && let Some(did) = checker.macro_item_to_decl_id(key)
        {
            error_decls.insert(did);
        }
    }

    let mut const_deps: HashMap<DeclId, Vec<HeaderConstDep>> = HashMap::new();
    for (&key, deps) in &checker.header_const_deps {
        if let Some(did) = checker.macro_item_to_decl_id(key) {
            const_deps
                .entry(did)
                .or_default()
                .extend(deps.iter().copied());
        }
    }

    PackageHeaders {
        types: checker.types,
        structs: checker.structs,
        enums: checker.enums,
        newtypes: checker.newtypes,
        type_aliases: checker.type_aliases,
        interfaces: checker.interfaces,
        impls: checker.impls,
        consts: checker.consts,
        functions: checker.functions,
        type_resolutions: checker.type_resolutions,
        type_tys: checker.type_tys,
        error_decls,
        duplicate_decls: checker.duplicate_decls,
        const_deps,
        ambiguous_winner_impls: checker.ambiguous_winner_impls,
    }
}

impl<'a> PackageChecker<'a> {
    pub(crate) fn macro_item_to_decl_id(&self, key: MacroItemKey) -> Option<DeclId> {
        match key {
            MacroItemKey::Struct(sid) => Some(self.structs[sid.index()].decl),
            MacroItemKey::Enum(eid) => Some(self.enums[eid.index()].decl),
            MacroItemKey::Newtype(nid) => Some(self.newtypes[nid.index()].decl),
            MacroItemKey::TypeAlias(aid) => Some(self.type_aliases[aid.index()].decl),
            MacroItemKey::Interface(iid) => Some(self.interfaces[iid.index()].decl),
            MacroItemKey::Impl(imp_id) => Some(self.impls[imp_id.index()].decl),
            MacroItemKey::Func(fid) => {
                let f = &self.functions[fid.index()];
                if let Some(imp_id) = f.impl_id {
                    // Trait `impl` methods map to the enclosing trait `impl` DeclId
                    // (trait impls are stripped atomically).
                    Some(self.impls[imp_id.index()].decl)
                } else if let Some(oty) = f.owner_ty
                    && matches!(self.types.kind(oty), TyKind::Param(_, _))
                {
                    // Interface default method: owned by the enclosing interface.
                    self.interfaces
                        .iter()
                        .find(|iface| iface.methods.iter().any(|m| m.default_func == Some(fid)))
                        .map(|iface| iface.decl)
                } else {
                    // Top-level fn OR inherent method (stripped individually).
                    Some(f.decl)
                }
            }
            MacroItemKey::Decl(did) => Some(did),
            MacroItemKey::Global(_) => None,
        }
    }

    #[inline]
    pub(crate) fn record_deferred_pre_impl_hit(&mut self) {
        self.hit_deferred_assoc = true;
        if self.defer_pre_impl_nominal
            && let Some(cur) = self.active_macro_item
        {
            self.deferred_pre_impl_items.insert(cur);
            if let MacroItemKey::TypeAlias(aid) = cur {
                self.deferred_pre_impl_aliases.insert(aid);
            }
        }
    }

    /// Snapshots all declarations currently having errors in `self.deferred_diags` into
    /// `self.header_error_decls` so later Step A/B/C `deferred_diags.remove(...)` retries
    /// can never erase Pass 1–3 or Pass 1a errors (e.g. `E0202` on `type_params` or
    /// unknown superinterfaces).
    pub(crate) fn snapshot_deferred_error_decls(&mut self) {
        let keys: Vec<MacroItemKey> = self
            .deferred_diags
            .iter()
            .filter_map(|(&key, bag)| bag.has_errors().then_some(key))
            .collect();
        for key in keys {
            if let Some(did) = self.macro_item_to_decl_id(key) {
                self.header_error_decls.insert(did);
            }
        }
    }

    /// Checks non-skipped package-level `var` and `extern "C"` declarations for name
    /// collisions with registered `type`/`const`/`fn` declarations in the same package
    /// (mirroring `collect_global_shells` `E0201` and `register_extern_func` `E0200`) so
    /// compile-time stripping never silently swallows genuine duplicate-name diagnostics.
    pub(crate) fn record_var_and_extern_name_collisions(&mut self) {
        let pkg_decls = self.package_decls_in_dep_order();
        for (pkg, decls) in pkg_decls {
            for decl_id in decls {
                match self.ast.decl_kind(decl_id) {
                    DeclKind::Var { name, .. } if name != self.underscore_sym => {
                        if let Some(&cidx) = self.lazy_const_map.get(&(pkg, name)) {
                            let cdecl = self.lazy_consts[cidx].decl;
                            self.duplicate_decls.insert(cdecl);
                            self.duplicate_decls.insert(decl_id);
                            self.header_error_decls.insert(cdecl);
                            self.header_error_decls.insert(decl_id);
                        }
                        if let Some(&fid) = self.func_by_name.get(&(pkg, name)) {
                            let fdecl = self.functions[fid.index()].decl;
                            self.duplicate_decls.insert(fdecl);
                            self.duplicate_decls.insert(decl_id);
                            self.header_error_decls.insert(fdecl);
                            self.header_error_decls.insert(decl_id);
                        }
                        if let Some((key, _)) = self.type_name_key_and_span(pkg, name)
                            && let Some(tdecl) = self.macro_item_to_decl_id(key)
                        {
                            self.duplicate_decls.insert(tdecl);
                            self.duplicate_decls.insert(decl_id);
                            self.header_error_decls.insert(tdecl);
                            self.header_error_decls.insert(decl_id);
                        }
                    }
                    DeclKind::ExternFunc { name, .. } => {
                        if let Some(&fid) = self.func_by_name.get(&(pkg, name)) {
                            let fdecl = self.functions[fid.index()].decl;
                            self.duplicate_decls.insert(fdecl);
                            self.duplicate_decls.insert(decl_id);
                            self.header_error_decls.insert(fdecl);
                            self.header_error_decls.insert(decl_id);
                        }
                    }
                    DeclKind::ExternBlock { items, .. } => {
                        let item_ids: Vec<DeclId> = self.ast.decl_slice(items).to_vec();
                        for item_id in item_ids {
                            if let DeclKind::ExternFunc { name, .. } = self.ast.decl_kind(item_id)
                                && let Some(&fid) = self.func_by_name.get(&(pkg, name))
                            {
                                let fdecl = self.functions[fid.index()].decl;
                                self.duplicate_decls.insert(fdecl);
                                self.duplicate_decls.insert(item_id);
                                self.header_error_decls.insert(fdecl);
                                self.header_error_decls.insert(item_id);
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    /// Re-resolves pre-`impl` deferred type aliases, deferred newtypes, and any `impl`
    /// shells / error associated-type bindings that depended on them, right after Pass 1b
    /// finishes and `self.impls_collected` becomes `true` (BEFORE `normalize_nominal_assoc_types()`
    /// resolves deferred `[N]T` array lengths).
    pub(crate) fn reresolve_deferred_pre_impl_aliases_and_impls(
        &mut self,
        pending_impls: &mut Vec<iface::PendingImpl>,
    ) {
        let mut newtype_ids: Vec<NewtypeId> = self
            .deferred_pre_impl_items
            .iter()
            .filter_map(|&key| match key {
                MacroItemKey::Newtype(nid) => Some(nid),
                _ => None,
            })
            .collect();
        newtype_ids.sort_by_key(|id| id.0);
        for &nid in &newtype_ids {
            self.deferred_pre_impl_items
                .remove(&MacroItemKey::Newtype(nid));
        }

        if self.deferred_pre_impl_aliases.is_empty()
            && newtype_ids.is_empty()
            && self.deferred_pre_impl_impl_decls.is_empty()
            && self.deferred_pre_impl_assoc_binds.is_empty()
        {
            return;
        }

        let mut alias_ids: Vec<TypeAliasId> =
            self.deferred_pre_impl_aliases.iter().copied().collect();
        alias_ids.sort_by_key(|a| a.0);

        let initial_deferred_impls = self.deferred_pre_impl_impl_decls.len();
        let mut rounds = 0usize;
        self.in_pre_impl_reresolve = true;
        loop {
            self.normalize_impl_headers_and_assocs(false);
            let mut any_progress = false;

            // Step A1: Re-resolve deferred aliases (all reset to `Unvisited` up front so
            // inter-alias order never sees stale `TyId::ERROR`).
            let unresolved_aliases: Vec<TypeAliasId> = alias_ids
                .iter()
                .copied()
                .filter(|&aid| {
                    ty_contains_error(&self.types, self.type_aliases[aid.index()].target)
                })
                .collect();
            if !unresolved_aliases.is_empty() {
                for &aid in &unresolved_aliases {
                    self.alias_state[aid.index()] = ResolveState::Unvisited;
                    self.deferred_diags.remove(&MacroItemKey::TypeAlias(aid));
                }
                let prev_defer_os = self.defer_interface_object_safety;
                self.defer_interface_object_safety = true;
                for &aid in &unresolved_aliases {
                    let resolved = self.ensure_alias_resolved(aid);
                    if !ty_contains_error(&self.types, resolved) {
                        self.deferred_pre_impl_aliases.remove(&aid);
                        any_progress = true;
                    }
                }
                self.defer_interface_object_safety = prev_defer_os;
            }

            // Step A2: Re-resolve deferred newtypes BEFORE `normalize_nominal_assoc_types()`
            // runs `resolve_deferred_array_lens()` so `const N = CtNew(4)` evaluates cleanly.
            let unresolved_newtypes: Vec<NewtypeId> = newtype_ids
                .iter()
                .copied()
                .filter(|&nid| {
                    ty_contains_error(&self.types, self.newtypes[nid.index()].underlying)
                })
                .collect();
            if !unresolved_newtypes.is_empty() {
                for &nid in &unresolved_newtypes {
                    self.newtype_state[nid.index()] = ResolveState::Unvisited;
                    self.deferred_diags.remove(&MacroItemKey::Newtype(nid));
                }
                for &nid in &unresolved_newtypes {
                    self.ensure_newtype_resolved(nid);
                    if !ty_contains_error(&self.types, self.newtypes[nid.index()].underlying) {
                        any_progress = true;
                    }
                }
            }

            // Step B1: Retry Pass 1a on any `impl` decls deferred due to a pre-`impl` alias target.
            let deferred_impl_decls = std::mem::take(&mut self.deferred_pre_impl_impl_decls);
            let mut newly_registered: Vec<iface::PendingImpl> = Vec::new();
            let mut still_deferred: Vec<(PkgId, DeclId)> = Vec::new();
            for (pkg, decl_id) in deferred_impl_decls {
                if let DeclKind::Impl {
                    type_params,
                    interface: Some(iface_ty),
                    target_type,
                    assoc_bindings,
                    methods,
                } = self.ast.decl_kind(decl_id)
                {
                    let key = MacroItemKey::Decl(decl_id);
                    self.deferred_diags.remove(&key);
                    self.hit_deferred_pre_impl_alias = false;
                    let trial_snap = self.begin_header_trial(Some(key), false);
                    let pending = self.with_deferred_item(key, |this| {
                        this.register_interface_impl_shell(
                            pkg,
                            decl_id,
                            type_params,
                            iface_ty,
                            target_type,
                            assoc_bindings,
                            methods,
                        )
                    });
                    if let Some(pending) = pending {
                        let _ = self.commit_header_trial(trial_snap);
                        self.move_deferred_item(key, MacroItemKey::Impl(pending.impl_id));
                        newly_registered.push(pending);
                        any_progress = true;
                    } else if self.hit_deferred_pre_impl_alias {
                        self.deferred_diags.remove(&key);
                        self.rollback_header_trial(trial_snap);
                        still_deferred.push((pkg, decl_id));
                    } else {
                        let _ = self.commit_header_trial(trial_snap);
                    }
                }
            }
            self.deferred_pre_impl_impl_decls = still_deferred;

            if !newly_registered.is_empty() {
                self.resolve_pending_impl_assocs(&newly_registered);
                pending_impls.extend(newly_registered);
            }

            // Step B2: Re-resolve any error-containing or deferred-alias assoc bindings on
            // `pending_impls` (including wrapped `[]OutAlias`, `*OutAlias`, `[Magic]OutAlias`).
            for p in pending_impls.iter() {
                let imp_id = p.impl_id;
                let bind_ids: Vec<_> = self.ast.assoc_type_bind_slice(p.assoc_bindings).to_vec();
                let to_retry: Vec<(Symbol, TypeId)> = bind_ids
                    .into_iter()
                    .filter_map(|bid| {
                        let aname = self.ast.assoc_type_binds.name()[bid.index()];
                        let aty_id = self.ast.assoc_type_binds.ty()[bid.index()];
                        let needs_retry = self
                            .deferred_pre_impl_assoc_binds
                            .contains(&(imp_id, aname))
                            || self.impls[imp_id.index()]
                                .assoc_types
                                .get(&aname)
                                .is_some_and(|&prev| ty_contains_error(&self.types, prev));
                        needs_retry.then_some((aname, aty_id))
                    })
                    .collect();
                if to_retry.is_empty() {
                    continue;
                }
                let imp = &self.impls[imp_id.index()];
                let mut bind_scope = TypeScope {
                    pkg: p.pkg,
                    params: imp.type_params.clone(),
                    self_ty: Some(imp.target_ty),
                    impl_interface: Some(p.iface_id),
                    assoc_map: imp.assoc_types.clone(),
                    local_consts: HashMap::new(),
                };
                let key = MacroItemKey::Impl(imp_id);
                for (aname, aty_id) in to_retry {
                    let trial_snap = self.begin_header_trial(Some(key), true);
                    let prev_item = self.active_macro_item.replace(key);
                    let prev_proof = self.active_proof_item.replace(key);
                    let aty = self.resolve_type(aty_id, &bind_scope);
                    self.active_proof_item = prev_proof;
                    self.active_macro_item = prev_item;
                    if !ty_contains_error(&self.types, aty) {
                        let trial = self.commit_header_trial(trial_snap);
                        self.impls[imp_id.index()].assoc_types.insert(aname, aty);
                        bind_scope.assoc_map.insert(aname, aty);
                        self.deferred_pre_impl_assoc_binds.remove(&(imp_id, aname));
                        if !trial.is_empty() {
                            self.deferred_diags.entry(key).or_default().extend(trial);
                        }
                        any_progress = true;
                    } else {
                        self.rollback_header_trial(trial_snap);
                    }
                }
            }

            rounds += 1;
            let total_binds: usize = pending_impls
                .iter()
                .map(|p| self.ast.assoc_type_bind_slice(p.assoc_bindings).len())
                .sum();
            let max_rounds =
                alias_ids.len() + newtype_ids.len() + initial_deferred_impls + total_binds + 8;
            let any_remaining_alias = alias_ids
                .iter()
                .any(|&aid| ty_contains_error(&self.types, self.type_aliases[aid.index()].target));
            let any_remaining_newtype = newtype_ids
                .iter()
                .any(|&nid| ty_contains_error(&self.types, self.newtypes[nid.index()].underlying));
            let any_remaining_bind = !self.deferred_pre_impl_assoc_binds.is_empty();
            if !any_progress
                || rounds >= max_rounds
                || (!any_remaining_alias
                    && !any_remaining_newtype
                    && self.deferred_pre_impl_impl_decls.is_empty()
                    && !any_remaining_bind)
            {
                break;
            }
        }
        self.in_pre_impl_reresolve = false;

        self.deferred_pre_impl_aliases.clear();

        // Finalize any assoc bindings that still contain `TyId::ERROR` or remained in
        // `deferred_pre_impl_assoc_binds` so genuine `E0257` / error diagnostics are NEVER
        // silently dropped after convergence.
        for p in pending_impls.iter() {
            let imp_id = p.impl_id;
            let bind_ids: Vec<_> = self.ast.assoc_type_bind_slice(p.assoc_bindings).to_vec();
            let unresolved_binds: Vec<(Symbol, TypeId)> = bind_ids
                .into_iter()
                .filter_map(|bid| {
                    let aname = self.ast.assoc_type_binds.name()[bid.index()];
                    let aty_id = self.ast.assoc_type_binds.ty()[bid.index()];
                    let was_deferred = self.deferred_pre_impl_assoc_binds.remove(&(imp_id, aname));
                    let still_err = self.impls[imp_id.index()]
                        .assoc_types
                        .get(&aname)
                        .is_some_and(|&t| ty_contains_error(&self.types, t));
                    (was_deferred || still_err).then_some((aname, aty_id))
                })
                .collect();
            if unresolved_binds.is_empty() {
                continue;
            }
            let imp = &self.impls[imp_id.index()];
            let bind_scope = TypeScope {
                pkg: p.pkg,
                params: imp.type_params.clone(),
                self_ty: Some(imp.target_ty),
                impl_interface: Some(p.iface_id),
                assoc_map: imp.assoc_types.clone(),
                local_consts: HashMap::new(),
            };
            let imp_decl = imp.decl;
            for (aname, aty_id) in unresolved_binds {
                let aty = self.with_deferred_item(MacroItemKey::Impl(imp_id), |this| {
                    this.resolve_type(aty_id, &bind_scope)
                });
                self.impls[imp_id.index()].assoc_types.insert(aname, aty);
                if ty_contains_error(&self.types, aty) {
                    self.header_error_decls.insert(imp_decl);
                }
            }
        }
        self.deferred_pre_impl_assoc_binds.clear();

        for aid in alias_ids {
            if ty_contains_error(&self.types, self.type_aliases[aid.index()].target) {
                self.header_error_decls
                    .insert(self.type_aliases[aid.index()].decl);
            }
        }
        for nid in newtype_ids {
            if ty_contains_error(&self.types, self.newtypes[nid.index()].underlying) {
                self.header_error_decls
                    .insert(self.newtypes[nid.index()].decl);
            }
        }
        for (_, imp_decl) in std::mem::take(&mut self.deferred_pre_impl_impl_decls) {
            self.header_error_decls.insert(imp_decl);
        }
    }

    /// Detects infinite-size value cycles across structs (`E0220`), enums (`E0240`), and
    /// newtypes (`E0401`) matching `mink_types::check_type_cycles` (traversing value
    /// containment through `Struct`/`Enum`/`Newtype`/`Array`/`Option`/`Result`/`Tuple` while
    /// `Ptr`/`Slice`/`Map`/`Chan`/`Func` break cycles) and records every participating
    /// nominal's `DeclId` into `header_error_decls` so `seed_direct_ast_decls` never
    /// silently strips cyclic direct-`Ast` declarations.
    pub(crate) fn record_value_cycle_decls(&mut self) {
        let ns = self.structs.len();
        let ne = self.enums.len();
        let nn = self.newtypes.len();
        let total = ns + ne + nn;
        if total == 0 {
            return;
        }

        fn collect_value_params(
            types: &TypeArena,
            root: TyId,
            ns: usize,
            ne: usize,
            uses: &[Vec<bool>],
            out: &mut [bool],
        ) -> bool {
            let mut changed = false;
            let mut stack = vec![root];
            let mut seen = HashSet::new();
            while let Some(ty) = stack.pop() {
                if !seen.insert(ty) {
                    continue;
                }
                match types.kind(ty) {
                    TyKind::Param(idx, _) => {
                        let p = *idx as usize;
                        if let Some(slot) = out.get_mut(p)
                            && !*slot
                        {
                            *slot = true;
                            changed = true;
                        }
                    }
                    TyKind::Struct(sid, args) => {
                        if let Some(row) = uses.get(sid.index()) {
                            for (i, &arg) in args.iter().enumerate() {
                                if row.get(i).copied().unwrap_or(false) {
                                    stack.push(arg);
                                }
                            }
                        }
                    }
                    TyKind::Enum(eid, args) => {
                        if let Some(row) = uses.get(ns + eid.index()) {
                            for (i, &arg) in args.iter().enumerate() {
                                if row.get(i).copied().unwrap_or(false) {
                                    stack.push(arg);
                                }
                            }
                        }
                    }
                    TyKind::Newtype(nid, args) => {
                        if let Some(row) = uses.get(ns + ne + nid.index()) {
                            for (i, &arg) in args.iter().enumerate() {
                                if row.get(i).copied().unwrap_or(false) {
                                    stack.push(arg);
                                }
                            }
                        }
                    }
                    TyKind::Array(elem, _) | TyKind::Option(elem) => stack.push(*elem),
                    TyKind::Result(ok, err) => {
                        stack.push(*ok);
                        stack.push(*err);
                    }
                    TyKind::Tuple(elems) => stack.extend(elems.iter().copied()),
                    _ => {}
                }
            }
            changed
        }

        // Fixed-point: mark which type-parameter positions each generic struct/enum/newtype
        // embeds by value (through `Array`/`Option`/`Result`/`Tuple`/nested value-wrappers,
        // strictly excluding `Ptr`/`Slice`/`Map`/`Chan`/`Func`).
        let mut owner_uses_param_by_value: Vec<Vec<bool>> = Vec::with_capacity(total);
        for s in &self.structs {
            owner_uses_param_by_value.push(vec![false; s.type_params.len()]);
        }
        for e in &self.enums {
            owner_uses_param_by_value.push(vec![false; e.type_params.len()]);
        }
        for nt in &self.newtypes {
            owner_uses_param_by_value.push(vec![false; nt.type_params.len()]);
        }
        loop {
            let mut changed = false;
            for (i, s) in self.structs.iter().enumerate() {
                if s.type_params.is_empty() {
                    continue;
                }
                let mut row = owner_uses_param_by_value[i].clone();
                let mut row_changed = false;
                for f in &s.fields {
                    row_changed |= collect_value_params(
                        &self.types,
                        f.ty,
                        ns,
                        ne,
                        &owner_uses_param_by_value,
                        &mut row,
                    );
                }
                if row_changed {
                    owner_uses_param_by_value[i] = row;
                    changed = true;
                }
            }
            for (i, e) in self.enums.iter().enumerate() {
                if e.type_params.is_empty() {
                    continue;
                }
                let node = ns + i;
                let mut row = owner_uses_param_by_value[node].clone();
                let mut row_changed = false;
                for v in &e.variants {
                    for &fty in &v.fields {
                        row_changed |= collect_value_params(
                            &self.types,
                            fty,
                            ns,
                            ne,
                            &owner_uses_param_by_value,
                            &mut row,
                        );
                    }
                }
                if row_changed {
                    owner_uses_param_by_value[node] = row;
                    changed = true;
                }
            }
            for (i, nt) in self.newtypes.iter().enumerate() {
                if nt.type_params.is_empty() {
                    continue;
                }
                let node = ns + ne + i;
                let mut row = owner_uses_param_by_value[node].clone();
                if collect_value_params(
                    &self.types,
                    nt.underlying,
                    ns,
                    ne,
                    &owner_uses_param_by_value,
                    &mut row,
                ) {
                    owner_uses_param_by_value[node] = row;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }

        fn ty_has_value_assoc(
            types: &TypeArena,
            root: TyId,
            ns: usize,
            ne: usize,
            uses: &[Vec<bool>],
            has_assoc: &[bool],
        ) -> bool {
            let mut stack = vec![root];
            let mut seen = HashSet::new();
            while let Some(ty) = stack.pop() {
                if !seen.insert(ty) {
                    continue;
                }
                match types.kind(ty) {
                    TyKind::Assoc { .. } => return true,
                    TyKind::Struct(sid, args) => {
                        let node = sid.index();
                        if has_assoc.get(node).copied().unwrap_or(false) {
                            return true;
                        }
                        if let Some(row) = uses.get(node) {
                            for (i, &arg) in args.iter().enumerate() {
                                if row.get(i).copied().unwrap_or(false) {
                                    stack.push(arg);
                                }
                            }
                        }
                    }
                    TyKind::Enum(eid, args) => {
                        let node = ns + eid.index();
                        if has_assoc.get(node).copied().unwrap_or(false) {
                            return true;
                        }
                        if let Some(row) = uses.get(node) {
                            for (i, &arg) in args.iter().enumerate() {
                                if row.get(i).copied().unwrap_or(false) {
                                    stack.push(arg);
                                }
                            }
                        }
                    }
                    TyKind::Newtype(nid, args) => {
                        let node = ns + ne + nid.index();
                        if has_assoc.get(node).copied().unwrap_or(false) {
                            return true;
                        }
                        if let Some(row) = uses.get(node) {
                            for (i, &arg) in args.iter().enumerate() {
                                if row.get(i).copied().unwrap_or(false) {
                                    stack.push(arg);
                                }
                            }
                        }
                    }
                    TyKind::Array(elem, _) | TyKind::Option(elem) => stack.push(*elem),
                    TyKind::Result(ok, err) => {
                        stack.push(*ok);
                        stack.push(*err);
                    }
                    TyKind::Tuple(elems) => stack.extend(elems.iter().copied()),
                    _ => {}
                }
            }
            false
        }

        // Fixed-point: mark every generic struct/enum/newtype that embeds a `TyKind::Assoc`
        // in a value position (through `Array`/`Option`/`Result`/`Tuple`/nested value-wrappers,
        // strictly excluding `Ptr`/`Slice`/`Map`/`Chan`/`Func`).
        let mut owner_has_value_assoc: Vec<bool> = vec![false; total];
        loop {
            let mut changed = false;
            for (i, s) in self.structs.iter().enumerate() {
                if s.type_params.is_empty() || owner_has_value_assoc[i] {
                    continue;
                }
                if s.fields.iter().any(|f| {
                    ty_has_value_assoc(
                        &self.types,
                        f.ty,
                        ns,
                        ne,
                        &owner_uses_param_by_value,
                        &owner_has_value_assoc,
                    )
                }) {
                    owner_has_value_assoc[i] = true;
                    changed = true;
                }
            }
            for (i, e) in self.enums.iter().enumerate() {
                let node = ns + i;
                if e.type_params.is_empty() || owner_has_value_assoc[node] {
                    continue;
                }
                if e.variants.iter().any(|v| {
                    v.fields.iter().any(|&fty| {
                        ty_has_value_assoc(
                            &self.types,
                            fty,
                            ns,
                            ne,
                            &owner_uses_param_by_value,
                            &owner_has_value_assoc,
                        )
                    })
                }) {
                    owner_has_value_assoc[node] = true;
                    changed = true;
                }
            }
            for (i, nt) in self.newtypes.iter().enumerate() {
                let node = ns + ne + i;
                if nt.type_params.is_empty() || owner_has_value_assoc[node] {
                    continue;
                }
                if ty_has_value_assoc(
                    &self.types,
                    nt.underlying,
                    ns,
                    ne,
                    &owner_uses_param_by_value,
                    &owner_has_value_assoc,
                ) {
                    owner_has_value_assoc[node] = true;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }

        let mut adj: Vec<Vec<usize>> = vec![Vec::new(); total];
        for i in 0..ns {
            let field_tys: Vec<TyId> = self.structs[i].fields.iter().map(|f| f.ty).collect();
            let decl = self.structs[i].decl;
            let mut found_cycle = false;
            for fty in field_tys {
                found_cycle |= self.collect_value_edges_for_root(
                    fty,
                    ns,
                    ne,
                    &owner_uses_param_by_value,
                    &owner_has_value_assoc,
                    &mut adj[i],
                );
            }
            if found_cycle {
                self.header_error_decls.insert(decl);
            }
        }
        for i in 0..ne {
            let variant_tys: Vec<TyId> = self.enums[i]
                .variants
                .iter()
                .flat_map(|v| v.fields.iter().copied())
                .collect();
            let decl = self.enums[i].decl;
            let mut found_cycle = false;
            for fty in variant_tys {
                found_cycle |= self.collect_value_edges_for_root(
                    fty,
                    ns,
                    ne,
                    &owner_uses_param_by_value,
                    &owner_has_value_assoc,
                    &mut adj[ns + i],
                );
            }
            if found_cycle {
                self.header_error_decls.insert(decl);
            }
        }
        for i in 0..nn {
            let underlying = self.newtypes[i].underlying;
            let decl = self.newtypes[i].decl;
            if self.collect_value_edges_for_root(
                underlying,
                ns,
                ne,
                &owner_uses_param_by_value,
                &owner_has_value_assoc,
                &mut adj[ns + ne + i],
            ) {
                self.header_error_decls.insert(decl);
            }
        }

        let mut index = vec![u32::MAX; total];
        let mut lowlink = vec![0u32; total];
        let mut on_stack = vec![false; total];
        let mut tarjan_stack: Vec<usize> = Vec::new();
        let mut call_stack: Vec<(usize, usize)> = Vec::new();
        let mut next_index = 0u32;

        for start in 0..total {
            if index[start] != u32::MAX {
                continue;
            }
            index[start] = next_index;
            lowlink[start] = next_index;
            next_index += 1;
            tarjan_stack.push(start);
            on_stack[start] = true;
            call_stack.push((start, 0));

            while let Some((u, edge_idx)) = call_stack.last_mut() {
                let u = *u;
                if *edge_idx < adj[u].len() {
                    let v = adj[u][*edge_idx];
                    *edge_idx += 1;
                    if index[v] == u32::MAX {
                        index[v] = next_index;
                        lowlink[v] = next_index;
                        next_index += 1;
                        tarjan_stack.push(v);
                        on_stack[v] = true;
                        call_stack.push((v, 0));
                    } else if on_stack[v] {
                        lowlink[u] = lowlink[u].min(index[v]);
                    }
                } else {
                    call_stack.pop();
                    if let Some(&(parent, _)) = call_stack.last() {
                        lowlink[parent] = lowlink[parent].min(lowlink[u]);
                    }
                    if lowlink[u] == index[u] {
                        let mut scc = Vec::new();
                        while let Some(w) = tarjan_stack.pop() {
                            on_stack[w] = false;
                            scc.push(w);
                            if w == u {
                                break;
                            }
                        }
                        if scc.len() > 1 || adj[u].contains(&u) {
                            for node in scc {
                                let decl = if node < ns {
                                    self.structs[node].decl
                                } else if node < ns + ne {
                                    self.enums[node - ns].decl
                                } else {
                                    self.newtypes[node - ns - ne].decl
                                };
                                self.header_error_decls.insert(decl);
                            }
                        }
                    }
                }
            }
        }
    }

    fn subst_and_norm_value_cycle_ty(
        &mut self,
        raw_ty: TyId,
        args: &[TyId],
        span: Span,
    ) -> ValueCycleAssocResult {
        let (sub, ov) =
            mink_types::subst::substitute_ty_checked(&mut self.types, raw_ty, args, &self.impls);
        if ov {
            return ValueCycleAssocResult::Overflow;
        }
        if sub == TyId::ERROR {
            return ValueCycleAssocResult::Error;
        }
        let norm = if iface::ty_contains_any_assoc(&self.types, sub) {
            let (n, nov) = self.normalize_concrete_assoc_ty(sub, span, true, false, false);
            if nov {
                return ValueCycleAssocResult::Overflow;
            }
            if n == TyId::ERROR {
                return ValueCycleAssocResult::Error;
            }
            n
        } else {
            sub
        };
        ValueCycleAssocResult::Ok(norm)
    }

    /// Walks value-containment positions reachable from `root`, appending nominal target node
    /// indices to `out` and performing bounded substituted-assoc expansion on generic value
    /// wrappers marked in `has_assoc`. Returns `true` if a direct instantiated value cycle,
    /// layout-depth overflow (`>= 128`), or associated-type substitution overflow is detected.
    fn collect_value_edges_for_root(
        &mut self,
        root: TyId,
        ns: usize,
        ne: usize,
        uses: &[Vec<bool>],
        has_assoc: &[bool],
        out: &mut Vec<usize>,
    ) -> bool {
        const MAX_ASSOC_EXPAND_DEPTH: usize = 128;
        const MAX_ASSOC_EXPAND_STEPS: usize = 1024;

        enum Step {
            Enter(TyId, usize),
            Exit(TyId),
        }

        let mut stack: Vec<Step> = vec![Step::Enter(root, 0)];
        let mut active_tys: HashSet<TyId> = HashSet::new();
        let mut done_tys: HashSet<TyId> = HashSet::new();
        let mut expanded_owners: HashSet<(OwnerType, Vec<TyId>)> = HashSet::new();
        let mut expand_steps: usize = 0;

        while let Some(step) = stack.pop() {
            match step {
                Step::Exit(ty) => {
                    active_tys.remove(&ty);
                    done_tys.insert(ty);
                }
                Step::Enter(ty, depth) => {
                    if active_tys.contains(&ty) {
                        return true;
                    }
                    if done_tys.contains(&ty) {
                        continue;
                    }
                    active_tys.insert(ty);
                    stack.push(Step::Exit(ty));

                    match self.types.kind(ty).clone() {
                        TyKind::Struct(sid, args) => {
                            let node = sid.index();
                            out.push(node);
                            if let Some(row) = uses.get(node) {
                                for (i, &arg) in args.iter().enumerate() {
                                    if row.get(i).copied().unwrap_or(false) {
                                        stack.push(Step::Enter(arg, depth));
                                    }
                                }
                            }
                            if !args.is_empty() && has_assoc.get(node).copied().unwrap_or(false) {
                                if depth >= MAX_ASSOC_EXPAND_DEPTH {
                                    return true;
                                }
                                if expand_steps < MAX_ASSOC_EXPAND_STEPS
                                    && expanded_owners
                                        .insert((OwnerType::Struct(sid), args.clone()))
                                {
                                    expand_steps += 1;
                                    let raw_fields: Vec<(TyId, Span)> = self.structs[node]
                                        .fields
                                        .iter()
                                        .map(|f| (f.ty, f.name_span))
                                        .collect();
                                    for (raw_ty, span) in raw_fields {
                                        match self
                                            .subst_and_norm_value_cycle_ty(raw_ty, &args, span)
                                        {
                                            ValueCycleAssocResult::Ok(norm) => {
                                                stack.push(Step::Enter(norm, depth + 1));
                                            }
                                            ValueCycleAssocResult::Overflow => return true,
                                            ValueCycleAssocResult::Error => {}
                                        }
                                    }
                                }
                            }
                        }
                        TyKind::Enum(eid, args) => {
                            let node = ns + eid.index();
                            out.push(node);
                            if let Some(row) = uses.get(node) {
                                for (i, &arg) in args.iter().enumerate() {
                                    if row.get(i).copied().unwrap_or(false) {
                                        stack.push(Step::Enter(arg, depth));
                                    }
                                }
                            }
                            if !args.is_empty() && has_assoc.get(node).copied().unwrap_or(false) {
                                if depth >= MAX_ASSOC_EXPAND_DEPTH {
                                    return true;
                                }
                                if expand_steps < MAX_ASSOC_EXPAND_STEPS
                                    && expanded_owners.insert((OwnerType::Enum(eid), args.clone()))
                                {
                                    expand_steps += 1;
                                    let raw_fields: Vec<(TyId, Span)> = self.enums[eid.index()]
                                        .variants
                                        .iter()
                                        .flat_map(|v| {
                                            v.fields.iter().map(move |&fty| (fty, v.name_span))
                                        })
                                        .collect();
                                    for (raw_ty, span) in raw_fields {
                                        match self
                                            .subst_and_norm_value_cycle_ty(raw_ty, &args, span)
                                        {
                                            ValueCycleAssocResult::Ok(norm) => {
                                                stack.push(Step::Enter(norm, depth + 1));
                                            }
                                            ValueCycleAssocResult::Overflow => return true,
                                            ValueCycleAssocResult::Error => {}
                                        }
                                    }
                                }
                            }
                        }
                        TyKind::Newtype(nid, args) => {
                            let node = ns + ne + nid.index();
                            out.push(node);
                            if let Some(row) = uses.get(node) {
                                for (i, &arg) in args.iter().enumerate() {
                                    if row.get(i).copied().unwrap_or(false) {
                                        stack.push(Step::Enter(arg, depth));
                                    }
                                }
                            }
                            if !args.is_empty() && has_assoc.get(node).copied().unwrap_or(false) {
                                if depth >= MAX_ASSOC_EXPAND_DEPTH {
                                    return true;
                                }
                                if expand_steps < MAX_ASSOC_EXPAND_STEPS
                                    && expanded_owners
                                        .insert((OwnerType::Newtype(nid), args.clone()))
                                {
                                    expand_steps += 1;
                                    let nt = &self.newtypes[nid.index()];
                                    let raw_ty = nt.underlying;
                                    let span = nt.underlying_span;
                                    match self.subst_and_norm_value_cycle_ty(raw_ty, &args, span) {
                                        ValueCycleAssocResult::Ok(norm) => {
                                            stack.push(Step::Enter(norm, depth + 1));
                                        }
                                        ValueCycleAssocResult::Overflow => return true,
                                        ValueCycleAssocResult::Error => {}
                                    }
                                }
                            }
                        }
                        TyKind::Array(elem, _) | TyKind::Option(elem) => {
                            stack.push(Step::Enter(elem, depth));
                        }
                        TyKind::Result(ok, err) => {
                            stack.push(Step::Enter(err, depth));
                            stack.push(Step::Enter(ok, depth));
                        }
                        TyKind::Tuple(elems) => {
                            for elem in elems.into_iter().rev() {
                                stack.push(Step::Enter(elem, depth));
                            }
                        }
                        // Ptr, Slice, Map, Chan, Func break value containment -> stop!
                        _ => {}
                    }
                }
            }
        }
        false
    }

    /// Re-resolves deferred `Newtype`, `Struct`, `Enum`, and `Interface` items after
    /// `normalize_nominal_assoc_types()` has finalized all impls, aliases, and array lengths.
    pub(crate) fn reresolve_deferred_pre_impl_nominals_step_c(&mut self) {
        if self.deferred_pre_impl_items.is_empty() {
            return;
        }
        let items: Vec<MacroItemKey> = self.deferred_pre_impl_items.drain().collect();

        let mut newtypes: Vec<NewtypeId> = Vec::new();
        let mut structs: Vec<StructId> = Vec::new();
        let mut enums: Vec<EnumId> = Vec::new();
        let mut ifaces: Vec<InterfaceId> = Vec::new();
        for key in items {
            match key {
                MacroItemKey::Newtype(nid) => newtypes.push(nid),
                MacroItemKey::Struct(sid) => structs.push(sid),
                MacroItemKey::Enum(eid) => enums.push(eid),
                MacroItemKey::Interface(iid) => ifaces.push(iid),
                _ => {}
            }
        }
        newtypes.sort_by_key(|id| id.0);
        structs.sort_by_key(|id| id.0);
        enums.sort_by_key(|id| id.0);
        ifaces.sort_by_key(|id| id.0);

        for nid in newtypes {
            let idx = nid.index();
            self.newtype_state[idx] = ResolveState::Unvisited;
            self.deferred_diags.remove(&MacroItemKey::Newtype(nid));
            self.ensure_newtype_resolved(nid);
        }

        for sid in structs {
            self.deferred_diags.remove(&MacroItemKey::Struct(sid));
            self.reresolve_single_struct(sid);
        }

        for eid in enums {
            self.deferred_diags.remove(&MacroItemKey::Enum(eid));
            self.reresolve_single_enum(eid);
        }

        if !ifaces.is_empty() {
            let prev_obj_safe: Vec<bool> = self.interfaces.iter().map(|i| i.object_safe).collect();
            for iid in ifaces {
                self.deferred_diags.remove(&MacroItemKey::Interface(iid));
                self.reresolve_single_interface_in_place(iid);
            }
            if prev_obj_safe
                .iter()
                .enumerate()
                .any(|(i, &was)| was && !self.interfaces[i].object_safe)
            {
                self.recheck_newly_non_object_safe_ifaces(&prev_obj_safe);
            }
        }
    }

    fn reresolve_single_struct(&mut self, sid: StructId) {
        let idx = sid.index();
        let pkg = self.structs[idx].pkg;
        let decl_id = self.structs[idx].decl;
        let DeclKind::Struct { fields, .. } = self.ast.decl_kind(decl_id) else {
            return;
        };
        let tparams = self.structs[idx].type_params.clone();
        let scope = TypeScope {
            pkg,
            params: tparams,
            self_ty: None,
            impl_interface: None,
            assoc_map: HashMap::new(),
            local_consts: HashMap::new(),
        };
        let resolved = self.with_deferred_item(MacroItemKey::Struct(sid), |this| {
            let field_ids: Vec<_> = this.ast.field_slice(fields).to_vec();
            let mut seen: HashMap<Symbol, Span> = HashMap::new();
            let mut resolved = Vec::with_capacity(field_ids.len());
            for fid in field_ids {
                let fname = this.ast.fields.name()[fid.index()];
                let fname_span = this.ast.fields.name_span()[fid.index()];
                let fty_id = this.ast.fields.ty()[fid.index()];
                let fty = this.resolve_type(fty_id, &scope);
                if let Some(&prev_span) = seen.get(&fname) {
                    let s = this.interner.resolve(fname);
                    this.diagnostics.push(
                        Diagnostic::error(format!("duplicate struct field `{s}`"))
                            .with_code("E0222")
                            .with_label(fname_span, "duplicate field")
                            .with_secondary_label(prev_span, "first declared here"),
                    );
                } else {
                    seen.insert(fname, fname_span);
                }
                resolved.push(FieldDef {
                    name: fname,
                    name_span: fname_span,
                    ty: fty,
                });
            }
            resolved
        });
        self.structs[idx].fields = resolved;
    }

    fn reresolve_single_enum(&mut self, eid: EnumId) {
        let idx = eid.index();
        let pkg = self.enums[idx].pkg;
        let decl_id = self.enums[idx].decl;
        let DeclKind::Enum { variants, .. } = self.ast.decl_kind(decl_id) else {
            return;
        };
        let tparams = self.enums[idx].type_params.clone();
        let scope = TypeScope {
            pkg,
            params: tparams,
            self_ty: None,
            impl_interface: None,
            assoc_map: HashMap::new(),
            local_consts: HashMap::new(),
        };
        let resolved = self.with_deferred_item(MacroItemKey::Enum(eid), |this| {
            let var_ids: Vec<_> = this.ast.variant_slice(variants).to_vec();
            let mut seen: HashMap<Symbol, Span> = HashMap::new();
            let mut resolved = Vec::with_capacity(var_ids.len());
            for vid in var_ids {
                let vname = this.ast.variants.name()[vid.index()];
                let vname_span = this.ast.variants.name_span()[vid.index()];
                let field_range = this.ast.variants.fields()[vid.index()];
                let field_type_ids: Vec<TypeId> = this.ast.type_slice(field_range).to_vec();
                let fields: Vec<TyId> = field_type_ids
                    .into_iter()
                    .map(|t| this.resolve_type(t, &scope))
                    .collect();
                if let Some(&prev_span) = seen.get(&vname) {
                    let s = this.interner.resolve(vname);
                    this.diagnostics.push(
                        Diagnostic::error(format!("duplicate enum variant `{s}`"))
                            .with_code("E0241")
                            .with_label(vname_span, "duplicate variant")
                            .with_secondary_label(prev_span, "first declared here"),
                    );
                } else {
                    seen.insert(vname, vname_span);
                }
                resolved.push(VariantDef {
                    name: vname,
                    name_span: vname_span,
                    fields,
                });
            }
            resolved
        });
        self.enums[idx].variants = resolved;
    }

    fn reresolve_single_interface_in_place(&mut self, iid: InterfaceId) {
        let idx = iid.index();
        let pkg = self.interfaces[idx].pkg;
        let iface_name_span = self.interfaces[idx].name_span;
        let self_ty = self.types.param(0, self.self_sym);
        let mut assoc_map: HashMap<Symbol, TyId> = HashMap::new();
        let all_supers = self.interfaces[idx].all_super_interfaces.clone();
        for sup in all_supers {
            let sup_assocs: Vec<Symbol> = self.interfaces[sup.index()]
                .assoc_types
                .iter()
                .map(|a| a.name)
                .collect();
            for aname in sup_assocs {
                assoc_map
                    .entry(aname)
                    .or_insert_with(|| self.types.assoc(self_ty, sup, aname));
            }
        }
        let own_assocs: Vec<Symbol> = self.interfaces[idx]
            .assoc_types
            .iter()
            .map(|a| a.name)
            .collect();
        for aname in own_assocs {
            assoc_map.insert(aname, self.types.assoc(self_ty, iid, aname));
        }
        let self_param = TypeParamDef {
            index: 0,
            name: self.self_sym,
            span: iface_name_span,
            bounds: vec![iid],
        };
        let method_count = self.interfaces[idx].methods.len();
        self.with_deferred_item(MacroItemKey::Interface(iid), |this| {
            for m_idx in 0..method_count {
                let mid = this.interfaces[idx].methods[m_idx].decl;
                let method_tparams = this.interfaces[idx].methods[m_idx].type_params.clone();
                let DeclKind::Func {
                    name_span,
                    params,
                    return_type,
                    ..
                } = this.ast.decl_kind(mid)
                else {
                    continue;
                };
                let mut method_params_scope = vec![self_param.clone()];
                method_params_scope.extend(method_tparams);
                let method_scope = TypeScope {
                    pkg,
                    params: method_params_scope,
                    self_ty: Some(self_ty),
                    impl_interface: None,
                    assoc_map: assoc_map.clone(),
                    local_consts: HashMap::new(),
                };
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
                        if i + 1 == param_len {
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
                this.interfaces[idx].methods[m_idx].params = param_sigs.clone();
                this.interfaces[idx].methods[m_idx].variadic_elem = variadic_elem;
                this.interfaces[idx].methods[m_idx].return_ty = return_ty;
                this.interfaces[idx].methods[m_idx].return_span = return_span;
                if let Some(dfid) = this.interfaces[idx].methods[m_idx].default_func {
                    let sig = &mut this.functions[dfid.index()];
                    for (i, (_, pty, _)) in sig.params.iter_mut().enumerate() {
                        *pty = param_sigs[i].1;
                    }
                    sig.variadic_elem = variadic_elem;
                    sig.return_ty = return_ty;
                }
            }
        });
        let super_non_obj_safe = self.interfaces[idx]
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
            iface::compute_object_safety(
                &self.interfaces[idx].methods,
                &self.types,
                self.interner,
                false,
            )
        };
        self.interfaces[idx].object_safe = object_safe;
        self.interfaces[idx].object_safety_reason = reason;
    }

    /// Post-order Tarjan-memoized DAG validation of all nominal type-parameter bounds,
    /// transitive generic-nominal body instantiations, `owner_bound_proofs`,
    /// `impl_assoc_bound_proofs`, and `concrete_type_bound_proofs` across ALL declaration
    /// headers (both generic and non-generic) in strictly $O(|\text{TypeArena}|)$ time.
    pub(crate) fn validate_header_nominal_bounds(&mut self) {
        let mut failed_decls: Vec<DeclId> = Vec::new();

        fn check_args(
            this: &PackageChecker<'_>,
            tparams: &[TypeParamDef],
            args: &[TyId],
            active_params: &[TypeParamDef],
        ) -> bool {
            for (tp, &arg_ty) in tparams.iter().zip(args) {
                if arg_ty == TyId::ERROR || iface::ty_contains_any_assoc(&this.types, arg_ty) {
                    continue;
                }
                for &bound_iid in &tp.bounds {
                    if this
                        .find_interface_impl(arg_ty, bound_iid, active_params)
                        .is_none()
                    {
                        return false;
                    }
                }
            }
            true
        }

        fn check_generic_ty(
            this: &PackageChecker<'_>,
            root: TyId,
            active_params: &[TypeParamDef],
            seen: &mut HashSet<TyId>,
        ) -> bool {
            let mut stack = vec![root];
            while let Some(ty) = stack.pop() {
                if !seen.insert(ty) {
                    continue;
                }
                match this.types.kind(ty) {
                    TyKind::Ptr(i)
                    | TyKind::Slice(i)
                    | TyKind::Array(i, _)
                    | TyKind::Chan(i)
                    | TyKind::Option(i) => stack.push(*i),
                    TyKind::Map(k, v) | TyKind::Result(k, v) => {
                        stack.push(*k);
                        stack.push(*v);
                    }
                    TyKind::Tuple(args) => stack.extend(args.iter().copied()),
                    TyKind::Func { params, ret, .. } => {
                        stack.extend(params.iter().copied());
                        stack.push(*ret);
                    }
                    TyKind::Assoc { base, .. } => stack.push(*base),
                    TyKind::Struct(sid, args) => {
                        if !check_args(
                            this,
                            &this.structs[sid.index()].type_params,
                            args,
                            active_params,
                        ) {
                            return false;
                        }
                        stack.extend(args.iter().copied());
                    }
                    TyKind::Enum(eid, args) => {
                        if !check_args(
                            this,
                            &this.enums[eid.index()].type_params,
                            args,
                            active_params,
                        ) {
                            return false;
                        }
                        stack.extend(args.iter().copied());
                    }
                    TyKind::Newtype(nid, args) => {
                        if !check_args(
                            this,
                            &this.newtypes[nid.index()].type_params,
                            args,
                            active_params,
                        ) {
                            return false;
                        }
                        stack.extend(args.iter().copied());
                    }
                    _ => {}
                }
            }
            true
        }

        // 1. Validate Param-containing generic header bounds against each decl's `active_params`,
        //    and collect ALL header roots (for BOTH generic and non-generic decls) for the
        //    unified post-order concrete validation pass below.
        let mut all_decl_roots: Vec<(DeclId, Vec<TyId>)> = Vec::new();
        let mut non_generic_impl_proofs: Vec<(DeclId, ImplId)> = Vec::new();
        let mut non_generic_impl_ifaces: Vec<(DeclId, TyId, InterfaceId)> = Vec::new();

        for s in &self.structs {
            let roots: Vec<TyId> = s.fields.iter().map(|f| f.ty).collect();
            if !s.type_params.is_empty() {
                let mut seen = HashSet::new();
                if roots
                    .iter()
                    .any(|&t| !check_generic_ty(self, t, &s.type_params, &mut seen))
                {
                    failed_decls.push(s.decl);
                }
            }
            all_decl_roots.push((s.decl, roots));
        }
        for e in &self.enums {
            let roots: Vec<TyId> = e
                .variants
                .iter()
                .flat_map(|v| v.fields.iter().copied())
                .collect();
            if !e.type_params.is_empty() {
                let mut seen = HashSet::new();
                if roots
                    .iter()
                    .any(|&t| !check_generic_ty(self, t, &e.type_params, &mut seen))
                {
                    failed_decls.push(e.decl);
                }
            }
            all_decl_roots.push((e.decl, roots));
        }
        for nt in &self.newtypes {
            if !nt.type_params.is_empty() {
                let mut seen = HashSet::new();
                if !check_generic_ty(self, nt.underlying, &nt.type_params, &mut seen) {
                    failed_decls.push(nt.decl);
                }
            }
            all_decl_roots.push((nt.decl, vec![nt.underlying]));
        }
        for idx in 0..self.type_aliases.len() {
            let target = self.type_aliases[idx].target;
            let decl = self.type_aliases[idx].decl;
            if !self.type_aliases[idx].type_params.is_empty()
                && self.ty_has_generic_nominal_cached(target)
            {
                let mut seen = HashSet::new();
                if !check_generic_ty(self, target, &self.type_aliases[idx].type_params, &mut seen) {
                    failed_decls.push(decl);
                }
            }
            all_decl_roots.push((decl, vec![target]));
        }
        for iface in &self.interfaces {
            let self_param = TypeParamDef {
                index: 0,
                name: self.self_sym,
                span: iface.name_span,
                bounds: vec![iface.id],
            };
            let mut iface_failed = false;
            let mut roots = Vec::new();
            for m in &iface.methods {
                let mut mparams = vec![self_param.clone()];
                mparams.extend(m.type_params.iter().cloned());
                let mut seen = HashSet::new();
                for &(_, pty, _) in &m.params {
                    roots.push(pty);
                    if !iface_failed && !check_generic_ty(self, pty, &mparams, &mut seen) {
                        iface_failed = true;
                    }
                }
                if let Some(ve) = m.variadic_elem {
                    roots.push(ve);
                    if !iface_failed && !check_generic_ty(self, ve, &mparams, &mut seen) {
                        iface_failed = true;
                    }
                }
                roots.push(m.return_ty);
                if !iface_failed && !check_generic_ty(self, m.return_ty, &mparams, &mut seen) {
                    iface_failed = true;
                }
            }
            if iface_failed {
                failed_decls.push(iface.decl);
            }
            all_decl_roots.push((iface.decl, roots));
        }
        for imp in &self.impls {
            let mut roots = Vec::with_capacity(1 + imp.assoc_types.len());
            roots.push(imp.target_ty);
            roots.extend(imp.assoc_types.values().copied());
            if !imp.type_params.is_empty() {
                let mut seen = HashSet::new();
                if roots
                    .iter()
                    .any(|&t| !check_generic_ty(self, t, &imp.type_params, &mut seen))
                {
                    failed_decls.push(imp.decl);
                }
            } else {
                if imp.target_ty != TyId::ERROR {
                    non_generic_impl_ifaces.push((imp.decl, imp.target_ty, imp.interface));
                }
                if self.impl_assoc_bound_proofs.contains_key(&imp.id) {
                    non_generic_impl_proofs.push((imp.decl, imp.id));
                }
            }
            all_decl_roots.push((imp.decl, roots));
        }
        for f in &self.functions {
            if f.is_extern() {
                continue;
            }
            if let Some(oty) = f.owner_ty
                && matches!(self.types.kind(oty), TyKind::Param(_, _))
            {
                continue;
            }
            let decl = if let Some(imp_id) = f.impl_id {
                self.impls[imp_id.index()].decl
            } else {
                f.decl
            };
            let mut roots = Vec::with_capacity(f.params.len() + 3);
            if let Some(oty) = f.owner_ty {
                roots.push(oty);
            }
            for &(_, pty, _) in &f.params {
                roots.push(pty);
            }
            if let Some(ve) = f.variadic_elem {
                roots.push(ve);
            }
            roots.push(f.return_ty);
            if !f.type_params.is_empty() {
                let mut seen = HashSet::new();
                if roots
                    .iter()
                    .any(|&t| !check_generic_ty(self, t, &f.type_params, &mut seen))
                {
                    failed_decls.push(decl);
                }
            }
            all_decl_roots.push((decl, roots));
        }
        for c in &self.consts {
            all_decl_roots.push((c.decl, vec![c.ty]));
        }
        // Also collect every resolved AST header `TypeId`'s `self.type_tys` entry (matching
        // `validate_post_body_concrete_bounds` in `lib.rs:4362-4367`), capturing empty inherent
        // `impl Holder[RtWrapper] {}` targets and phantom generic alias argument types like
        // `Ignore[Holder[RtWrapper]]`.
        self.collect_ast_header_type_tys(&mut all_decl_roots);

        // 2. Unified post-order Tarjan-memoized concrete validation across ALL decl headers.
        //    Precompute per-interface impl indices, universally satisfied blanket impls, and
        //    exact generic owners needing bounds or concrete body expansion.
        let mut state = ConcreteBoundsState::default();
        self.init_concrete_bounds_state(&mut state);

        let mut generic_ok_memo: Vec<u8> = Vec::new();
        let mut generic_walk_stack: Vec<TyWalkStep> = Vec::new();
        for (decl, roots) in all_decl_roots {
            for root in roots {
                if !self.check_header_root_concrete_bounds(
                    root,
                    &mut state,
                    &mut generic_ok_memo,
                    &mut generic_walk_stack,
                ) {
                    failed_decls.push(decl);
                    break;
                }
            }
        }

        for (decl, target_ty, iface_id) in non_generic_impl_ifaces {
            if ty_is_concrete_vec(
                &self.types,
                target_ty,
                &mut state.ty_pred_memo,
                &mut state.pred_stack,
            ) {
                let (ok, _) = self.check_concrete_bound_dfs(target_ty, iface_id, &mut state);
                if !ok {
                    failed_decls.push(decl);
                }
            }
        }

        for (decl, imp_id) in non_generic_impl_proofs {
            if let Some(proofs) = self.impl_assoc_bound_proofs.get(&imp_id).cloned() {
                for (raw_base, req_iid, span) in proofs {
                    if !self.check_single_concrete_proof(raw_base, &[], req_iid, span, &mut state) {
                        failed_decls.push(decl);
                        break;
                    }
                }
            }
        }

        // 3. Validate `concrete_type_bound_proofs` (captures `alias_bound_proofs` and
        //    `iface_method_bound_proofs` including default methods).
        let concrete_proofs = std::mem::take(&mut self.concrete_type_bound_proofs);
        for crate::ConcreteTypeBoundProof {
            item_key,
            ty: raw_ty,
            iface: req_iid,
            span,
            ..
        } in concrete_proofs
        {
            let Some(key) = item_key else {
                continue;
            };
            let raw_had_err = ty_contains_error_vec(
                &self.types,
                raw_ty,
                &mut state.ty_pred_memo,
                &mut state.pred_stack,
            );
            let norm_ty = if ty_contains_any_assoc_vec(
                &self.types,
                raw_ty,
                &mut state.ty_pred_memo,
                &mut state.pred_stack,
            ) {
                let (norm, ov) = self.normalize_concrete_assoc_ty(raw_ty, span, true, false, false);
                if ov { TyId::ERROR } else { norm }
            } else {
                raw_ty
            };
            if (!raw_had_err
                && ty_contains_error_vec(
                    &self.types,
                    norm_ty,
                    &mut state.ty_pred_memo,
                    &mut state.pred_stack,
                ))
                || norm_ty == TyId::ERROR
            {
                if let Some(did) = self.macro_item_to_decl_id(key) {
                    failed_decls.push(did);
                }
                continue;
            }
            if ty_is_concrete_vec(
                &self.types,
                norm_ty,
                &mut state.ty_pred_memo,
                &mut state.pred_stack,
            ) {
                let (bound_ok, _) = self.check_concrete_bound_dfs(norm_ty, req_iid, &mut state);
                let (ty_ok, _) = if bound_ok {
                    self.check_concrete_ty_dfs(norm_ty, &mut state)
                } else {
                    (false, usize::MAX)
                };
                if (!bound_ok || !ty_ok)
                    && let Some(did) = self.macro_item_to_decl_id(key)
                {
                    failed_decls.push(did);
                }
            }
        }

        self.header_error_decls.extend(failed_decls);
    }

    /// Walks every non-skipped declaration's header AST `TypeId`s (excluding function/method
    /// bodies) and appends every non-`ERROR` `self.type_tys[tid.index()]` to `all_decl_roots`
    /// under that declaration (mapping trait-`impl` methods to the enclosing `impl`, and
    /// inherent `impl` methods to each method `DeclId`).
    fn collect_ast_header_type_tys(&self, all_decl_roots: &mut Vec<(DeclId, Vec<TyId>)>) {
        fn push_ty_tree(ast: &Ast, type_tys: &[TyId], root: TypeId, out: &mut Vec<TyId>) {
            let mut stack = vec![root];
            while let Some(tid) = stack.pop() {
                let ty = type_tys[tid.index()];
                if ty != TyId::ERROR {
                    out.push(ty);
                }
                match ast.type_kind(tid) {
                    TypeKind::Named(_) | TypeKind::SelfType | TypeKind::Error => {}
                    TypeKind::Generic { args, .. } | TypeKind::Qualified { args, .. } => {
                        stack.extend(ast.type_slice(args).iter().copied());
                    }
                    TypeKind::Assoc { base, .. } => stack.push(base),
                    TypeKind::Ptr(inner) | TypeKind::Slice(inner) | TypeKind::Chan(inner) => {
                        stack.push(inner);
                    }
                    TypeKind::Array { elem, .. } => stack.push(elem),
                    TypeKind::Map { key, val } => {
                        stack.push(key);
                        stack.push(val);
                    }
                    TypeKind::Func {
                        params,
                        return_type,
                        ..
                    } => {
                        stack.extend(ast.type_slice(params).iter().copied());
                        if let Some(rt) = return_type {
                            stack.push(rt);
                        }
                    }
                    TypeKind::Tuple(elems) => stack.extend(ast.type_slice(elems).iter().copied()),
                }
            }
        }

        fn push_type_params(
            ast: &Ast,
            type_tys: &[TyId],
            range: IdxRange<TypeParamId>,
            out: &mut Vec<TyId>,
        ) {
            for &tpid in ast.type_param_slice(range) {
                let bounds = ast.type_params.bounds()[tpid.index()];
                for &b in ast.type_slice(bounds) {
                    push_ty_tree(ast, type_tys, b, out);
                }
            }
        }

        fn push_assoc_binds(
            ast: &Ast,
            type_tys: &[TyId],
            range: IdxRange<AssocTypeBindId>,
            out: &mut Vec<TyId>,
        ) {
            for &bid in ast.assoc_type_bind_slice(range) {
                push_ty_tree(ast, type_tys, ast.assoc_type_binds.ty()[bid.index()], out);
            }
        }

        fn push_fn_header(ast: &Ast, type_tys: &[TyId], fid: DeclId, out: &mut Vec<TyId>) {
            let DeclKind::Func {
                type_params,
                params,
                return_type,
                ..
            } = ast.decl_kind(fid)
            else {
                return;
            };
            push_type_params(ast, type_tys, type_params, out);
            for &pid in ast.param_slice(params) {
                push_ty_tree(ast, type_tys, ast.params.ty()[pid.index()], out);
            }
            if let Some(rt) = return_type {
                push_ty_tree(ast, type_tys, rt, out);
            }
        }

        let pkg_decls = self.package_decls_in_dep_order();
        for (_, decls) in pkg_decls {
            for decl_id in decls {
                let mut roots = Vec::new();
                match self.ast.decl_kind(decl_id) {
                    DeclKind::Struct {
                        type_params,
                        fields,
                        ..
                    } => {
                        push_type_params(self.ast, &self.type_tys, type_params, &mut roots);
                        for &fid in self.ast.field_slice(fields) {
                            push_ty_tree(
                                self.ast,
                                &self.type_tys,
                                self.ast.fields.ty()[fid.index()],
                                &mut roots,
                            );
                        }
                    }
                    DeclKind::Enum {
                        type_params,
                        variants,
                        ..
                    } => {
                        push_type_params(self.ast, &self.type_tys, type_params, &mut roots);
                        for &vid in self.ast.variant_slice(variants) {
                            let vfields = self.ast.variants.fields()[vid.index()];
                            for &ft in self.ast.type_slice(vfields) {
                                push_ty_tree(self.ast, &self.type_tys, ft, &mut roots);
                            }
                        }
                    }
                    DeclKind::Newtype {
                        type_params,
                        underlying,
                        ..
                    } => {
                        push_type_params(self.ast, &self.type_tys, type_params, &mut roots);
                        push_ty_tree(self.ast, &self.type_tys, underlying, &mut roots);
                    }
                    DeclKind::TypeAlias {
                        type_params,
                        target,
                        ..
                    } => {
                        push_type_params(self.ast, &self.type_tys, type_params, &mut roots);
                        push_ty_tree(self.ast, &self.type_tys, target, &mut roots);
                    }
                    DeclKind::Interface {
                        embedded, methods, ..
                    } => {
                        for &et in self.ast.type_slice(embedded) {
                            push_ty_tree(self.ast, &self.type_tys, et, &mut roots);
                        }
                        for &mid in self.ast.decl_slice(methods) {
                            push_fn_header(self.ast, &self.type_tys, mid, &mut roots);
                        }
                    }
                    DeclKind::Impl {
                        type_params,
                        interface: Some(iface_ty),
                        target_type,
                        assoc_bindings,
                        methods,
                    } => {
                        push_type_params(self.ast, &self.type_tys, type_params, &mut roots);
                        push_ty_tree(self.ast, &self.type_tys, iface_ty, &mut roots);
                        push_ty_tree(self.ast, &self.type_tys, target_type, &mut roots);
                        push_assoc_binds(self.ast, &self.type_tys, assoc_bindings, &mut roots);
                        for &mid in self.ast.decl_slice(methods) {
                            push_fn_header(self.ast, &self.type_tys, mid, &mut roots);
                        }
                    }
                    DeclKind::Impl {
                        type_params,
                        interface: None,
                        target_type,
                        assoc_bindings,
                        methods,
                    } => {
                        push_type_params(self.ast, &self.type_tys, type_params, &mut roots);
                        push_ty_tree(self.ast, &self.type_tys, target_type, &mut roots);
                        push_assoc_binds(self.ast, &self.type_tys, assoc_bindings, &mut roots);
                        for &mid in self.ast.decl_slice(methods) {
                            if self.skip_decls.is_some_and(|s| s.contains(&mid)) {
                                continue;
                            }
                            let mut mroots = Vec::new();
                            push_fn_header(self.ast, &self.type_tys, mid, &mut mroots);
                            if !mroots.is_empty() {
                                all_decl_roots.push((mid, mroots));
                            }
                        }
                    }
                    DeclKind::Func { .. } => {
                        push_fn_header(self.ast, &self.type_tys, decl_id, &mut roots);
                    }
                    DeclKind::Const { ty: Some(t), .. } => {
                        push_ty_tree(self.ast, &self.type_tys, t, &mut roots);
                    }
                    _ => {}
                }
                if !roots.is_empty() {
                    all_decl_roots.push((decl_id, roots));
                }
            }
        }
    }

    /// Initializes `state.impls_by_iface`, universally satisfied blanket impl tables
    /// (zero-assoc AND concrete constant-assoc), per-impl pre-validated constant-assoc flags,
    /// `direct_constrained`, and `owners_needing_concrete_body` in strictly $O(|V| + |E|)$ time.
    fn init_concrete_bounds_state(&mut self, state: &mut ConcreteBoundsState) {
        let iface_count = self.interfaces.len();
        let impl_count = self.impls.len();
        state.impls_by_iface = vec![Vec::new(); iface_count];
        state.impl_assocs_trivially_valid = vec![false; impl_count];
        let mut const_assoc_impls: Vec<ImplId> = Vec::new();
        for imp in &self.impls {
            if imp.target_ty != TyId::ERROR {
                state.impls_by_iface[imp.interface.index()].push(imp.id);
            }
            if imp.assoc_types.is_empty() {
                state.impl_assocs_trivially_valid[imp.id.index()] = true;
            } else if imp.assoc_types.values().all(|&aty| {
                ty_is_concrete_vec(
                    &self.types,
                    aty,
                    &mut state.ty_pred_memo,
                    &mut state.pred_stack,
                )
            }) {
                const_assoc_impls.push(imp.id);
            }
        }
        state.universal_trivial_ifaces = vec![false; iface_count];
        state.universal_sole_impl = vec![None; iface_count];

        let mut const_assoc_blanket_ifaces: Vec<(usize, ImplId)> = Vec::new();
        for iid_idx in 0..iface_count {
            if !self.interfaces[iid_idx].all_super_interfaces.is_empty() {
                continue;
            }
            if state.impls_by_iface[iid_idx].len() != 1 {
                continue;
            }
            let imp_id = state.impls_by_iface[iid_idx][0];
            let imp = &self.impls[imp_id.index()];
            if imp.type_params.len() != 1
                || !matches!(self.types.kind(imp.target_ty), TyKind::Param(0, _))
                || !imp.type_params[0].bounds.is_empty()
                || self
                    .impl_assoc_bound_proofs
                    .get(&imp_id)
                    .is_some_and(|ps| !ps.is_empty())
            {
                continue;
            }
            if imp.assoc_types.is_empty() {
                state.universal_trivial_ifaces[iid_idx] = true;
                state.universal_sole_impl[iid_idx] = Some(imp_id);
            } else if imp.assoc_types.values().all(|&aty| {
                ty_is_concrete_vec(
                    &self.types,
                    aty,
                    &mut state.ty_pred_memo,
                    &mut state.pred_stack,
                )
            }) {
                const_assoc_blanket_ifaces.push((iid_idx, imp_id));
            }
        }

        self.compute_concrete_body_owners(state);

        if !const_assoc_impls.is_empty() {
            let mut any_promoted = false;
            for imp_id in const_assoc_impls {
                let atys: Vec<TyId> = self.impls[imp_id.index()]
                    .assoc_types
                    .values()
                    .copied()
                    .collect();
                if atys
                    .into_iter()
                    .all(|aty| self.check_concrete_ty_dfs(aty, state).0)
                {
                    state.impl_assocs_trivially_valid[imp_id.index()] = true;
                    any_promoted = true;
                }
            }
            for (iid_idx, imp_id) in const_assoc_blanket_ifaces {
                if state.is_impl_assocs_trivially_valid(imp_id) {
                    state.universal_trivial_ifaces[iid_idx] = true;
                    state.universal_sole_impl[iid_idx] = Some(imp_id);
                    any_promoted = true;
                }
            }
            if any_promoted {
                self.compute_concrete_body_owners(state);
            }
        }
    }

    /// Returns `true` iff every concrete substitution of `arg_ty` (given `owner_tparams`'s
    /// own bounds have already passed) is mathematically guaranteed to satisfy `bound_iid`
    /// with zero superinterface, impl-bound, impl-proof, or assoc-type failures.
    fn ty_arg_discharges_bound(
        &self,
        arg_ty: TyId,
        bound_iid: InterfaceId,
        owner_tparams: &[TypeParamDef],
        state: &ConcreteBoundsState,
    ) -> bool {
        if state.is_universal_trivial_iface(bound_iid) {
            return true;
        }
        if let TyKind::Param(idx, _) = *self.types.kind(arg_ty) {
            return owner_tparams
                .get(idx as usize)
                .is_some_and(|tp| tp.bounds.contains(&bound_iid));
        }
        let arg_head = match self.types.kind(arg_ty) {
            TyKind::Struct(sid, args) if args.len() == 1 => ImplTargetHead::Struct(*sid),
            TyKind::Enum(eid, args) if args.len() == 1 => ImplTargetHead::Enum(*eid),
            TyKind::Newtype(nid, args) if args.len() == 1 => ImplTargetHead::Newtype(*nid),
            TyKind::Ptr(_) => ImplTargetHead::Ptr,
            TyKind::Slice(_) => ImplTargetHead::Slice,
            TyKind::Chan(_) => ImplTargetHead::Chan,
            TyKind::Option(_) => ImplTargetHead::Option,
            _ => return false,
        };
        if !self.interfaces[bound_iid.index()]
            .all_super_interfaces
            .iter()
            .all(|&sup| state.is_universal_trivial_iface(sup))
        {
            return false;
        }
        let Some(cands) = state.impls_by_iface.get(bound_iid.index()) else {
            return false;
        };
        let mut unique_match: Option<ImplId> = None;
        for &imp_id in cands {
            let imp_head = impl_target_head(&self.types, self.impls[imp_id.index()].target_ty);
            if imp_head == arg_head || imp_head == ImplTargetHead::Any {
                if unique_match.is_some() {
                    return false;
                }
                unique_match = Some(imp_id);
            }
        }
        let Some(imp_id) = unique_match else {
            return false;
        };
        let imp = &self.impls[imp_id.index()];
        imp.type_params.len() == 1
            && imp.type_params[0].bounds.is_empty()
            && target_is_single_param_wrapper(&self.types, imp.target_ty, arg_head)
            && self
                .impl_assoc_bound_proofs
                .get(&imp_id)
                .is_none_or(|ps| ps.is_empty())
            && state.is_impl_assocs_trivially_valid(imp_id)
    }

    /// Returns `true` iff `root` contains any `TyKind::Assoc` that cannot be proven
    /// unconditionally constant-safe via `state.universal_trivial_ifaces` or via an
    /// already-checked parameter bound whose impls all have pre-validated constant assocs.
    fn ty_has_non_universal_assoc(
        &self,
        root: TyId,
        owner_tparams: &[TypeParamDef],
        state: &mut ConcreteBoundsState,
        seen: &mut Vec<u32>,
        seen_epoch: &mut u32,
        stack: &mut Vec<TyId>,
    ) -> bool {
        if !ty_contains_any_assoc_vec(
            &self.types,
            root,
            &mut state.ty_pred_memo,
            &mut state.pred_stack,
        ) {
            return false;
        }
        *seen_epoch = seen_epoch.wrapping_add(1);
        if *seen_epoch == 0 {
            seen.clear();
            *seen_epoch = 1;
        }
        let cur_gen = *seen_epoch;
        stack.clear();
        stack.push(root);
        while let Some(ty) = stack.pop() {
            let idx = ty.index();
            if seen.get(idx).copied().unwrap_or(0) == cur_gen {
                continue;
            }
            ensure_vec_slot(seen, idx, 0);
            seen[idx] = cur_gen;
            match self.types.kind(ty) {
                TyKind::Assoc {
                    base,
                    interface,
                    name,
                } => {
                    let is_safe_universal = state.is_universal_trivial_iface(*interface)
                        && state
                            .universal_sole_impl
                            .get(interface.index())
                            .copied()
                            .flatten()
                            .is_some_and(|imp_id| {
                                self.impls[imp_id.index()].assoc_types.contains_key(name)
                            });
                    let is_safe_bounded_const = !is_safe_universal
                        && matches!(
                            self.types.kind(*base),
                            TyKind::Param(pidx, _)
                                if owner_tparams
                                    .get(*pidx as usize)
                                    .is_some_and(|tp| tp.bounds.contains(interface))
                        )
                        && state
                            .impls_by_iface
                            .get(interface.index())
                            .is_some_and(|cands| {
                                !cands.is_empty()
                                    && cands.iter().all(|&imp_id| {
                                        state.is_impl_assocs_trivially_valid(imp_id)
                                            && self.impls[imp_id.index()]
                                                .assoc_types
                                                .contains_key(name)
                                    })
                            });
                    if !is_safe_universal && !is_safe_bounded_const {
                        return true;
                    }
                    stack.push(*base);
                }
                TyKind::Ptr(a)
                | TyKind::Slice(a)
                | TyKind::Array(a, _)
                | TyKind::Chan(a)
                | TyKind::Option(a) => stack.push(*a),
                TyKind::Map(a, b) | TyKind::Result(a, b) => {
                    stack.push(*a);
                    stack.push(*b);
                }
                TyKind::Tuple(args)
                | TyKind::Struct(_, args)
                | TyKind::Enum(_, args)
                | TyKind::Newtype(_, args) => stack.extend(args.iter().copied()),
                TyKind::Func { params, ret, .. } => {
                    stack.extend(params.iter().copied());
                    stack.push(*ret);
                }
                _ => {}
            }
        }
        false
    }

    /// Precomputes two exact sets over generic nominal owners (`!type_params.is_empty()`):
    /// 1. `direct_constrained`: owners that have at least one non-universal bounded type
    ///    parameter OR non-empty `self.owner_bound_proofs`.
    /// 2. `owners_needing_concrete_body`: least fixed point of generic owners whose fields,
    ///    enum variant fields, or newtype underlying directly contain an error, a non-discharged
    ///    `TyKind::Assoc`, a generic nominal with undischarged bounds/proofs, OR reference any
    ///    generic nominal in `owners_needing_concrete_body`.
    ///
    /// Runs in strictly $O(|V| + |E|)$ time via a reverse-dependency worklist.
    fn compute_concrete_body_owners(&self, state: &mut ConcreteBoundsState) {
        let mut direct_constrained: FastHashSet<OwnerType> = FastHashSet::default();
        let mut owners_needing_concrete_body: FastHashSet<OwnerType> = FastHashSet::default();
        let mut dependents: FastHashMap<OwnerType, Vec<OwnerType>> = FastHashMap::default();

        let mut ty_stack: Vec<TyId> = Vec::new();
        let mut assoc_stack: Vec<TyId> = Vec::new();
        let mut ty_seen: Vec<u32> = Vec::new();
        let mut ty_gen: u32 = 0;
        let mut assoc_seen: Vec<u32> = Vec::new();
        let mut assoc_gen: u32 = 0;
        let mut child_owners: FastHashSet<OwnerType> = FastHashSet::default();

        let check_body_ty = |this: &Self,
                             root: TyId,
                             owner_tparams: &[TypeParamDef],
                             state: &mut ConcreteBoundsState,
                             ty_stack: &mut Vec<TyId>,
                             ty_seen: &mut Vec<u32>,
                             cur_gen: u32,
                             child_owners: &mut FastHashSet<OwnerType>|
         -> bool {
            let mut needs_direct = ty_contains_error_vec(
                &this.types,
                root,
                &mut state.ty_pred_memo,
                &mut state.pred_stack,
            );
            ty_stack.clear();
            ty_stack.push(root);
            while let Some(ty) = ty_stack.pop() {
                let idx = ty.index();
                if ty_seen.get(idx).copied().unwrap_or(0) == cur_gen {
                    continue;
                }
                ensure_vec_slot(ty_seen, idx, 0);
                ty_seen[idx] = cur_gen;
                match this.types.kind(ty) {
                    TyKind::Ptr(a)
                    | TyKind::Slice(a)
                    | TyKind::Array(a, _)
                    | TyKind::Chan(a)
                    | TyKind::Option(a)
                    | TyKind::Assoc { base: a, .. } => ty_stack.push(*a),
                    TyKind::Map(a, b) | TyKind::Result(a, b) => {
                        ty_stack.push(*a);
                        ty_stack.push(*b);
                    }
                    TyKind::Struct(sid, args) => {
                        if !args.is_empty() {
                            let child = OwnerType::Struct(*sid);
                            child_owners.insert(child);
                            if !needs_direct {
                                let child_tparams = &this.structs[sid.index()].type_params;
                                if args.len() != child_tparams.len()
                                    || this
                                        .owner_bound_proofs
                                        .get(&child)
                                        .is_some_and(|ps| !ps.is_empty())
                                    || child_tparams.iter().zip(args).any(|(tp, &arg_ty)| {
                                        tp.bounds.iter().any(|&b| {
                                            !this.ty_arg_discharges_bound(
                                                arg_ty,
                                                b,
                                                owner_tparams,
                                                state,
                                            )
                                        })
                                    })
                                {
                                    needs_direct = true;
                                }
                            }
                        }
                        ty_stack.extend(args.iter().copied());
                    }
                    TyKind::Enum(eid, args) => {
                        if !args.is_empty() {
                            let child = OwnerType::Enum(*eid);
                            child_owners.insert(child);
                            if !needs_direct {
                                let child_tparams = &this.enums[eid.index()].type_params;
                                if args.len() != child_tparams.len()
                                    || this
                                        .owner_bound_proofs
                                        .get(&child)
                                        .is_some_and(|ps| !ps.is_empty())
                                    || child_tparams.iter().zip(args).any(|(tp, &arg_ty)| {
                                        tp.bounds.iter().any(|&b| {
                                            !this.ty_arg_discharges_bound(
                                                arg_ty,
                                                b,
                                                owner_tparams,
                                                state,
                                            )
                                        })
                                    })
                                {
                                    needs_direct = true;
                                }
                            }
                        }
                        ty_stack.extend(args.iter().copied());
                    }
                    TyKind::Newtype(nid, args) => {
                        if !args.is_empty() {
                            let child = OwnerType::Newtype(*nid);
                            child_owners.insert(child);
                            if !needs_direct {
                                let child_tparams = &this.newtypes[nid.index()].type_params;
                                if args.len() != child_tparams.len()
                                    || this
                                        .owner_bound_proofs
                                        .get(&child)
                                        .is_some_and(|ps| !ps.is_empty())
                                    || child_tparams.iter().zip(args).any(|(tp, &arg_ty)| {
                                        tp.bounds.iter().any(|&b| {
                                            !this.ty_arg_discharges_bound(
                                                arg_ty,
                                                b,
                                                owner_tparams,
                                                state,
                                            )
                                        })
                                    })
                                {
                                    needs_direct = true;
                                }
                            }
                        }
                        ty_stack.extend(args.iter().copied());
                    }
                    TyKind::Tuple(args) => ty_stack.extend(args.iter().copied()),
                    TyKind::Func { params, ret, .. } => {
                        ty_stack.extend(params.iter().copied());
                        ty_stack.push(*ret);
                    }
                    _ => {}
                }
            }
            needs_direct
        };

        for (idx, s) in self.structs.iter().enumerate() {
            if s.type_params.is_empty() {
                continue;
            }
            let owner = OwnerType::Struct(StructId(idx as u32));
            if s.type_params.iter().any(|tp| {
                tp.bounds
                    .iter()
                    .any(|&b| !state.is_universal_trivial_iface(b))
            }) || self
                .owner_bound_proofs
                .get(&owner)
                .is_some_and(|ps| !ps.is_empty())
            {
                direct_constrained.insert(owner);
            }
            let mut needs_direct = false;
            ty_gen = ty_gen.wrapping_add(1);
            if ty_gen == 0 {
                ty_seen.clear();
                ty_gen = 1;
            }
            child_owners.clear();
            for f in &s.fields {
                if !needs_direct
                    && self.ty_has_non_universal_assoc(
                        f.ty,
                        &s.type_params,
                        state,
                        &mut assoc_seen,
                        &mut assoc_gen,
                        &mut assoc_stack,
                    )
                {
                    needs_direct = true;
                }
                if check_body_ty(
                    self,
                    f.ty,
                    &s.type_params,
                    state,
                    &mut ty_stack,
                    &mut ty_seen,
                    ty_gen,
                    &mut child_owners,
                ) {
                    needs_direct = true;
                }
            }
            if needs_direct {
                owners_needing_concrete_body.insert(owner);
            }
            for &child in &child_owners {
                dependents.entry(child).or_default().push(owner);
            }
        }

        for (idx, e) in self.enums.iter().enumerate() {
            if e.type_params.is_empty() {
                continue;
            }
            let owner = OwnerType::Enum(EnumId(idx as u32));
            if e.type_params.iter().any(|tp| {
                tp.bounds
                    .iter()
                    .any(|&b| !state.is_universal_trivial_iface(b))
            }) || self
                .owner_bound_proofs
                .get(&owner)
                .is_some_and(|ps| !ps.is_empty())
            {
                direct_constrained.insert(owner);
            }
            let mut needs_direct = false;
            ty_gen = ty_gen.wrapping_add(1);
            if ty_gen == 0 {
                ty_seen.clear();
                ty_gen = 1;
            }
            child_owners.clear();
            for v in &e.variants {
                for &fty in &v.fields {
                    if !needs_direct
                        && self.ty_has_non_universal_assoc(
                            fty,
                            &e.type_params,
                            state,
                            &mut assoc_seen,
                            &mut assoc_gen,
                            &mut assoc_stack,
                        )
                    {
                        needs_direct = true;
                    }
                    if check_body_ty(
                        self,
                        fty,
                        &e.type_params,
                        state,
                        &mut ty_stack,
                        &mut ty_seen,
                        ty_gen,
                        &mut child_owners,
                    ) {
                        needs_direct = true;
                    }
                }
            }
            if needs_direct {
                owners_needing_concrete_body.insert(owner);
            }
            for &child in &child_owners {
                dependents.entry(child).or_default().push(owner);
            }
        }

        for (idx, nt) in self.newtypes.iter().enumerate() {
            if nt.type_params.is_empty() {
                continue;
            }
            let owner = OwnerType::Newtype(NewtypeId(idx as u32));
            if nt.type_params.iter().any(|tp| {
                tp.bounds
                    .iter()
                    .any(|&b| !state.is_universal_trivial_iface(b))
            }) || self
                .owner_bound_proofs
                .get(&owner)
                .is_some_and(|ps| !ps.is_empty())
            {
                direct_constrained.insert(owner);
            }
            let mut needs_direct = self.ty_has_non_universal_assoc(
                nt.underlying,
                &nt.type_params,
                state,
                &mut assoc_seen,
                &mut assoc_gen,
                &mut assoc_stack,
            );
            ty_gen = ty_gen.wrapping_add(1);
            if ty_gen == 0 {
                ty_seen.clear();
                ty_gen = 1;
            }
            child_owners.clear();
            if check_body_ty(
                self,
                nt.underlying,
                &nt.type_params,
                state,
                &mut ty_stack,
                &mut ty_seen,
                ty_gen,
                &mut child_owners,
            ) {
                needs_direct = true;
            }
            if needs_direct {
                owners_needing_concrete_body.insert(owner);
            }
            for &child in &child_owners {
                dependents.entry(child).or_default().push(owner);
            }
        }

        let mut worklist: Vec<OwnerType> = owners_needing_concrete_body.iter().copied().collect();
        while let Some(child) = worklist.pop() {
            if let Some(parents) = dependents.get(&child) {
                for &parent in parents {
                    if owners_needing_concrete_body.insert(parent) {
                        worklist.push(parent);
                    }
                }
            }
        }

        state.direct_constrained = direct_constrained;
        state.owners_needing_concrete_body = owners_needing_concrete_body;
    }

    /// Walks `root` in iterative post-order to find every maximal concrete sub-`TyId`
    /// (memoizing non-concrete wrappers across declarations via dense `generic_ok_memo` so
    /// chained deep aliases like `P0..P500` run in strictly $O(|V|)$ total time) and validates
    /// each concrete sub-`TyId` through the post-order Tarjan-memoized BFS-wave DFS.
    fn check_header_root_concrete_bounds(
        &mut self,
        root: TyId,
        state: &mut ConcreteBoundsState,
        generic_ok_memo: &mut Vec<u8>,
        stack: &mut Vec<TyWalkStep>,
    ) -> bool {
        if ty_is_concrete_vec(
            &self.types,
            root,
            &mut state.ty_pred_memo,
            &mut state.pred_stack,
        ) {
            let (ok, _) = self.check_concrete_ty_dfs(root, state);
            return ok;
        }
        if let Some(ok) = ty_memo_get(generic_ok_memo, root) {
            return ok;
        }
        stack.clear();
        stack.push(TyWalkStep::Enter(root));
        while let Some(step) = stack.pop() {
            match step {
                TyWalkStep::Enter(ty) => {
                    if ty_is_concrete_vec(
                        &self.types,
                        ty,
                        &mut state.ty_pred_memo,
                        &mut state.pred_stack,
                    ) {
                        let _ = self.check_concrete_ty_dfs(ty, state);
                        continue;
                    }
                    if ty_memo_get(generic_ok_memo, ty).is_some() {
                        continue;
                    }
                    match self.types.kind(ty) {
                        TyKind::Ptr(i)
                        | TyKind::Slice(i)
                        | TyKind::Array(i, _)
                        | TyKind::Chan(i)
                        | TyKind::Option(i)
                        | TyKind::Assoc { base: i, .. } => {
                            stack.push(TyWalkStep::Exit(ty));
                            stack.push(TyWalkStep::Enter(*i));
                        }
                        TyKind::Map(k, v) | TyKind::Result(k, v) => {
                            stack.push(TyWalkStep::Exit(ty));
                            stack.push(TyWalkStep::Enter(*v));
                            stack.push(TyWalkStep::Enter(*k));
                        }
                        TyKind::Tuple(args)
                        | TyKind::Struct(_, args)
                        | TyKind::Enum(_, args)
                        | TyKind::Newtype(_, args) => {
                            if args.is_empty() {
                                ty_memo_set(generic_ok_memo, ty, true);
                            } else {
                                stack.push(TyWalkStep::Exit(ty));
                                for &a in args.iter().rev() {
                                    stack.push(TyWalkStep::Enter(a));
                                }
                            }
                        }
                        TyKind::Func { params, ret, .. } => {
                            stack.push(TyWalkStep::Exit(ty));
                            stack.push(TyWalkStep::Enter(*ret));
                            for &p in params.iter().rev() {
                                stack.push(TyWalkStep::Enter(p));
                            }
                        }
                        _ => {
                            ty_memo_set(generic_ok_memo, ty, true);
                        }
                    }
                }
                TyWalkStep::Exit(ty) => {
                    let child_ok = |c: TyId, ty_memo: &[u8], gen_memo: &[u8]| -> bool {
                        ty_memo_get(ty_memo, c)
                            .or_else(|| ty_memo_get(gen_memo, c))
                            .unwrap_or(true)
                    };
                    let ok = match self.types.kind(ty) {
                        TyKind::Ptr(i)
                        | TyKind::Slice(i)
                        | TyKind::Array(i, _)
                        | TyKind::Chan(i)
                        | TyKind::Option(i)
                        | TyKind::Assoc { base: i, .. } => {
                            child_ok(*i, &state.ty_memo, generic_ok_memo)
                        }
                        TyKind::Map(k, v) | TyKind::Result(k, v) => {
                            child_ok(*k, &state.ty_memo, generic_ok_memo)
                                && child_ok(*v, &state.ty_memo, generic_ok_memo)
                        }
                        TyKind::Tuple(args)
                        | TyKind::Struct(_, args)
                        | TyKind::Enum(_, args)
                        | TyKind::Newtype(_, args) => args
                            .iter()
                            .all(|&a| child_ok(a, &state.ty_memo, generic_ok_memo)),
                        TyKind::Func { params, ret, .. } => {
                            child_ok(*ret, &state.ty_memo, generic_ok_memo)
                                && params
                                    .iter()
                                    .all(|&p| child_ok(p, &state.ty_memo, generic_ok_memo))
                        }
                        _ => true,
                    };
                    ty_memo_set(generic_ok_memo, ty, ok);
                }
            }
        }
        ty_memo_get(generic_ok_memo, root).unwrap_or(true)
    }

    fn subst_and_norm_concrete(
        &mut self,
        raw_ty: TyId,
        args: &[TyId],
        span: Span,
        state: &mut ConcreteBoundsState,
    ) -> SubstNormResult {
        // Zero-allocation fast path + memoization for direct `Param(idx).Assoc` projections.
        if let TyKind::Assoc {
            base,
            interface,
            name,
        } = *self.types.kind(raw_ty)
            && let TyKind::Param(idx, _) = *self.types.kind(base)
            && let Some(&arg_ty) = args.get(idx as usize)
        {
            let key = (arg_ty, interface, name);
            if let Some(&cached) = state.assoc_res_memo.get(&key) {
                return cached;
            }
            if let Some(cands) = state.impls_by_iface.get(interface.index()) {
                for &imp_id in cands {
                    let imp = &self.impls[imp_id.index()];
                    if let Some(matched) = match_impl_target_fast(
                        &self.types,
                        imp.target_ty,
                        arg_ty,
                        imp.type_params.len(),
                    ) && let Some(&raw_assoc) = imp.assoc_types.get(&name)
                    {
                        if !ty_contains_any_assoc_vec(
                            &self.types,
                            raw_assoc,
                            &mut state.ty_pred_memo,
                            &mut state.pred_stack,
                        ) {
                            let res_ty = if matched.is_empty() {
                                raw_assoc
                            } else {
                                subst_ty_no_assoc(
                                    &mut self.types,
                                    raw_assoc,
                                    matched.as_slice(),
                                    &mut state.subst_stack,
                                    &mut state.subst_overflow,
                                    &mut state.subst_epoch,
                                )
                            };
                            let res = if ty_contains_error_vec(
                                &self.types,
                                res_ty,
                                &mut state.ty_pred_memo,
                                &mut state.pred_stack,
                            ) {
                                SubstNormResult::Error
                            } else {
                                SubstNormResult::Ok(res_ty)
                            };
                            state.assoc_res_memo.insert(key, res);
                            return res;
                        }
                        break;
                    }
                }
            }
            let (sub, ov) = mink_types::subst::substitute_ty_checked(
                &mut self.types,
                raw_ty,
                args,
                &self.impls,
            );
            let res = if ov {
                SubstNormResult::Overflow
            } else if ty_contains_error_vec(
                &self.types,
                sub,
                &mut state.ty_pred_memo,
                &mut state.pred_stack,
            ) {
                SubstNormResult::Error
            } else if ty_contains_any_assoc_vec(
                &self.types,
                sub,
                &mut state.ty_pred_memo,
                &mut state.pred_stack,
            ) {
                let (n, nov) = self.normalize_concrete_assoc_ty(sub, span, true, false, false);
                if nov {
                    SubstNormResult::Overflow
                } else if ty_contains_error_vec(
                    &self.types,
                    n,
                    &mut state.ty_pred_memo,
                    &mut state.pred_stack,
                ) {
                    SubstNormResult::Error
                } else {
                    SubstNormResult::Ok(n)
                }
            } else {
                SubstNormResult::Ok(sub)
            };
            state.assoc_res_memo.insert(key, res);
            return res;
        }

        let raw_had_err = ty_contains_error_vec(
            &self.types,
            raw_ty,
            &mut state.ty_pred_memo,
            &mut state.pred_stack,
        );
        let (sub, ov) = if args.is_empty() {
            (raw_ty, false)
        } else if ty_contains_any_assoc_vec(
            &self.types,
            raw_ty,
            &mut state.ty_pred_memo,
            &mut state.pred_stack,
        ) {
            mink_types::subst::substitute_ty_checked(&mut self.types, raw_ty, args, &self.impls)
        } else {
            (
                subst_ty_no_assoc(
                    &mut self.types,
                    raw_ty,
                    args,
                    &mut state.subst_stack,
                    &mut state.subst_overflow,
                    &mut state.subst_epoch,
                ),
                false,
            )
        };
        if ov {
            return SubstNormResult::Overflow;
        }
        if !raw_had_err
            && ty_contains_error_vec(
                &self.types,
                sub,
                &mut state.ty_pred_memo,
                &mut state.pred_stack,
            )
        {
            return SubstNormResult::Error;
        }
        if ty_contains_any_assoc_vec(
            &self.types,
            sub,
            &mut state.ty_pred_memo,
            &mut state.pred_stack,
        ) {
            let (n, nov) = self.normalize_concrete_assoc_ty(sub, span, true, false, false);
            if nov {
                return SubstNormResult::Overflow;
            }
            if !raw_had_err
                && ty_contains_error_vec(
                    &self.types,
                    n,
                    &mut state.ty_pred_memo,
                    &mut state.pred_stack,
                )
            {
                return SubstNormResult::Error;
            }
            SubstNormResult::Ok(n)
        } else {
            SubstNormResult::Ok(sub)
        }
    }

    fn find_interface_impl_fast(
        &self,
        arg_ty: TyId,
        bound_iid: InterfaceId,
        state: &ConcreteBoundsState,
    ) -> (Option<FastImplMatch>, bool) {
        if arg_ty == TyId::ERROR {
            return (Some(FastImplMatch::ParamBound), false);
        }
        if let Some(cands) = state.impls_by_iface.get(bound_iid.index()) {
            for &imp_id in cands {
                let imp = &self.impls[imp_id.index()];
                if let Some(matched) = match_impl_target_fast(
                    &self.types,
                    imp.target_ty,
                    arg_ty,
                    imp.type_params.len(),
                ) {
                    if imp.type_params.iter().all(|tp| tp.bounds.is_empty()) {
                        return (
                            Some(FastImplMatch::Impl {
                                impl_id: imp_id,
                                type_args: matched,
                            }),
                            false,
                        );
                    }
                    let (m, depth_exceeded) =
                        self.find_interface_impl_with_depth_flag(arg_ty, bound_iid, &[], None);
                    return (
                        m.map(|im| match im {
                            iface::ImplMatch::ParamBound => FastImplMatch::ParamBound,
                            iface::ImplMatch::Impl { impl_id, type_args } => FastImplMatch::Impl {
                                impl_id,
                                type_args: SmallArgs::from_vec(type_args),
                            },
                        }),
                        depth_exceeded,
                    );
                }
            }
            return (None, false);
        }
        let (m, depth_exceeded) =
            self.find_interface_impl_with_depth_flag(arg_ty, bound_iid, &[], None);
        (
            m.map(|im| match im {
                iface::ImplMatch::ParamBound => FastImplMatch::ParamBound,
                iface::ImplMatch::Impl { impl_id, type_args } => FastImplMatch::Impl {
                    impl_id,
                    type_args: SmallArgs::from_vec(type_args),
                },
            }),
            depth_exceeded,
        )
    }

    fn check_single_concrete_proof(
        &mut self,
        raw_base: TyId,
        args: &[TyId],
        req_iid: InterfaceId,
        span: Span,
        state: &mut ConcreteBoundsState,
    ) -> bool {
        let SubstNormResult::Ok(norm) = self.subst_and_norm_concrete(raw_base, args, span, state)
        else {
            return false;
        };
        if !ty_is_concrete_vec(
            &self.types,
            norm,
            &mut state.ty_pred_memo,
            &mut state.pred_stack,
        ) {
            return true;
        }
        let (bound_ok, _) = self.check_concrete_bound_dfs(norm, req_iid, state);
        if !bound_ok {
            return false;
        }
        let (ty_ok, _) = self.check_concrete_ty_dfs(norm, state);
        ty_ok
    }

    /// Post-order Tarjan-memoized BFS-wave concrete type validator (strictly iterative heap
    /// stack so arbitrarily deep chains like 500+ level `*S_k[T]` run in O(1) Rust stack space).
    /// Returns `(ok, min_back_id)` where `min_back_id == usize::MAX` means no
    /// unresolved ancestor back-edge. Caches `ty_memo[ty] = false` immediately on any
    /// failure, and caches `ty_memo[ty] = true` ONLY AFTER every child arg, bound, proof,
    /// and substituted nominal body succeeds with `min_back_id >= my_id`.
    fn check_concrete_ty_dfs(
        &mut self,
        ty: TyId,
        state: &mut ConcreteBoundsState,
    ) -> (bool, usize) {
        if let Some(ok) = ty_memo_get(&state.ty_memo, ty) {
            return (ok, usize::MAX);
        }
        self.run_concrete_bounds_dfs(ConcreteBoundsWork::EnterTy(ty), state)
    }

    fn check_concrete_bound_dfs(
        &mut self,
        arg_ty: TyId,
        bound_iid: InterfaceId,
        state: &mut ConcreteBoundsState,
    ) -> (bool, usize) {
        if state.is_universal_trivial_iface(bound_iid) {
            return (true, usize::MAX);
        }
        if let Some(&ok) = state.iface_memo.get(&(arg_ty, bound_iid)) {
            return (ok, usize::MAX);
        }
        self.run_concrete_bounds_dfs(ConcreteBoundsWork::EnterBound { arg_ty, bound_iid }, state)
    }

    fn run_concrete_bounds_dfs(
        &mut self,
        initial: ConcreteBoundsWork,
        state: &mut ConcreteBoundsState,
    ) -> (bool, usize) {
        // Exact budget parity with runtime `lib.rs::run_bounds_dfs`:
        const MAX_REL_DEPTH_GROWTH: usize = 128;
        const MAX_GROWING_REENTRY: usize = 256;
        const MAX_SUBTREE_GROWING_REENTRY: usize = 512;
        const MAX_NON_GROWING_REENTRY: usize = 2048;

        enum Frame {
            Ty {
                ty: TyId,
                my_id: usize,
                ok: bool,
                min_back: usize,
                max_back: usize,
                hit_path_cap: bool,
            },
            Bound {
                key: (TyId, InterfaceId),
                my_id: usize,
                ok: bool,
                min_back: usize,
                max_back: usize,
                hit_path_cap: bool,
            },
            Cycle {
                my_id: usize,
                ok: bool,
                min_back: usize,
                max_back: usize,
                hit_path_cap: bool,
            },
            Wave {
                my_id: usize,
                ok: bool,
                min_back: usize,
                max_back: usize,
                hit_path_cap: bool,
            },
        }

        impl Frame {
            #[inline]
            fn my_id(&self) -> usize {
                match self {
                    Frame::Ty { my_id, .. }
                    | Frame::Bound { my_id, .. }
                    | Frame::Cycle { my_id, .. }
                    | Frame::Wave { my_id, .. } => *my_id,
                }
            }

            #[inline]
            fn is_ok(&self) -> bool {
                match self {
                    Frame::Ty { ok, .. }
                    | Frame::Bound { ok, .. }
                    | Frame::Cycle { ok, .. }
                    | Frame::Wave { ok, .. } => *ok,
                }
            }

            #[inline]
            fn fail(&mut self) {
                match self {
                    Frame::Ty { ok, .. }
                    | Frame::Bound { ok, .. }
                    | Frame::Cycle { ok, .. }
                    | Frame::Wave { ok, .. } => *ok = false,
                }
            }

            #[inline]
            fn clamp_path_cap(&mut self, cap_id: usize) {
                match self {
                    Frame::Ty {
                        my_id,
                        min_back,
                        max_back,
                        hit_path_cap,
                        ..
                    }
                    | Frame::Bound {
                        my_id,
                        min_back,
                        max_back,
                        hit_path_cap,
                        ..
                    }
                    | Frame::Cycle {
                        my_id,
                        min_back,
                        max_back,
                        hit_path_cap,
                        ..
                    }
                    | Frame::Wave {
                        my_id,
                        min_back,
                        max_back,
                        hit_path_cap,
                        ..
                    } => {
                        *hit_path_cap = true;
                        if cap_id < *my_id {
                            *min_back = (*min_back).min(cap_id);
                            *max_back = (*max_back).max(cap_id);
                        }
                    }
                }
            }

            #[inline]
            fn absorb_child(
                &mut self,
                grand_id: Option<usize>,
                child_ok: bool,
                child_min: usize,
                child_max: usize,
                child_hit_path_cap: bool,
            ) {
                match self {
                    Frame::Ty {
                        my_id,
                        ok,
                        min_back,
                        max_back,
                        hit_path_cap,
                        ..
                    }
                    | Frame::Bound {
                        my_id,
                        ok,
                        min_back,
                        max_back,
                        hit_path_cap,
                        ..
                    }
                    | Frame::Cycle {
                        my_id,
                        ok,
                        min_back,
                        max_back,
                        hit_path_cap,
                        ..
                    }
                    | Frame::Wave {
                        my_id,
                        ok,
                        min_back,
                        max_back,
                        hit_path_cap,
                        ..
                    } => {
                        if !child_ok {
                            *ok = false;
                            return;
                        }
                        *hit_path_cap |= child_hit_path_cap;
                        if child_min < *my_id {
                            *min_back = (*min_back).min(child_min);
                            if child_max < *my_id {
                                *max_back = (*max_back).max(child_max);
                            } else if let Some(gid) = grand_id {
                                *max_back = (*max_back).max(gid);
                            }
                        }
                    }
                }
            }
        }

        // O(1) epoch bump resets `state.local_done_tys` with zero allocation.
        state.dfs_epoch = state.dfs_epoch.wrapping_add(1);
        if state.dfs_epoch == 0 {
            state.local_done_tys.clear();
            state.dfs_epoch = 1;
        }
        let mut local_done_ifaces: FastHashMap<(TyId, InterfaceId), (usize, usize)> =
            FastHashMap::default();

        let mut work: Vec<ConcreteBoundsWork> = vec![initial];
        let mut frames: Vec<Frame> = Vec::new();
        let mut next_frame_id: usize = 0;
        let mut root_result: (bool, usize) = (true, usize::MAX);

        // Reusable scratch vectors across loop iterations (zero per-step heap allocations).
        let mut bound_scratch: Vec<(TyId, InterfaceId)> = Vec::new();
        let mut raw_body_scratch: Vec<(TyId, Span)> = Vec::new();
        let mut raw_assocs_scratch: Vec<TyId> = Vec::new();
        let mut ty_work_scratch: Vec<TyId> = Vec::new();
        let mut args_scratch: Vec<TyId> = Vec::new();
        let mut proof_work_scratch: Vec<ConcreteBoundsWork> = Vec::new();

        let propagate = |frames: &mut [Frame],
                         root_result: &mut (bool, usize),
                         child_ok: bool,
                         child_min: usize,
                         child_max: usize,
                         child_hit_path_cap: bool| {
            let grand_id = (frames.len() >= 2).then(|| frames[frames.len() - 2].my_id());
            if let Some(parent) = frames.last_mut() {
                parent.absorb_child(grand_id, child_ok, child_min, child_max, child_hit_path_cap);
            } else {
                *root_result = (child_ok, child_min);
            }
        };

        while let Some(step) = work.pop() {
            match step {
                ConcreteBoundsWork::ExitTyFrame => {
                    let Some(Frame::Ty {
                        ty,
                        my_id,
                        ok,
                        min_back,
                        max_back,
                        hit_path_cap,
                    }) = frames.pop()
                    else {
                        continue;
                    };
                    visiting_ty_clear(&mut state.visiting_tys, ty);
                    let (res_ok, res_min, res_max, res_path_cap) = if !ok {
                        ty_memo_set(&mut state.ty_memo, ty, false);
                        local_done_ty_remove(&mut state.local_done_tys, ty);
                        (false, usize::MAX, 0, false)
                    } else if min_back >= my_id {
                        ty_memo_set(&mut state.ty_memo, ty, true);
                        local_done_ty_remove(&mut state.local_done_tys, ty);
                        (true, usize::MAX, 0, false)
                    } else {
                        if !hit_path_cap {
                            local_done_ty_set(
                                &mut state.local_done_tys,
                                state.dfs_epoch,
                                ty,
                                min_back,
                                max_back,
                            );
                        }
                        (true, min_back, max_back, hit_path_cap)
                    };
                    propagate(
                        &mut frames,
                        &mut root_result,
                        res_ok,
                        res_min,
                        res_max,
                        res_path_cap,
                    );
                }
                ConcreteBoundsWork::ExitBoundFrame => {
                    let Some(Frame::Bound {
                        key,
                        my_id,
                        ok,
                        min_back,
                        max_back,
                        hit_path_cap,
                    }) = frames.pop()
                    else {
                        continue;
                    };
                    state.visiting_ifaces.remove(&key);
                    let (res_ok, res_min, res_max, res_path_cap) = if !ok {
                        state.iface_memo.insert(key, false);
                        local_done_ifaces.remove(&key);
                        (false, usize::MAX, 0, false)
                    } else if min_back >= my_id {
                        state.iface_memo.insert(key, true);
                        local_done_ifaces.remove(&key);
                        (true, usize::MAX, 0, false)
                    } else {
                        if !hit_path_cap {
                            local_done_ifaces.insert(key, (min_back, max_back));
                        }
                        (true, min_back, max_back, hit_path_cap)
                    };
                    propagate(
                        &mut frames,
                        &mut root_result,
                        res_ok,
                        res_min,
                        res_max,
                        res_path_cap,
                    );
                }
                ConcreteBoundsWork::ExitOwnerFrame(owner) => {
                    state.active_owners.remove(&owner);
                    let Some(Frame::Cycle {
                        my_id,
                        ok,
                        min_back,
                        max_back,
                        hit_path_cap,
                    }) = frames.pop()
                    else {
                        continue;
                    };
                    let (res_ok, res_min, res_max, res_path_cap) = if !ok {
                        (false, usize::MAX, 0, false)
                    } else if min_back >= my_id {
                        (true, usize::MAX, 0, false)
                    } else {
                        (true, min_back, max_back, hit_path_cap)
                    };
                    propagate(
                        &mut frames,
                        &mut root_result,
                        res_ok,
                        res_min,
                        res_max,
                        res_path_cap,
                    );
                }
                ConcreteBoundsWork::ExitImplFrame(impl_id) => {
                    state.active_impls.remove(&impl_id);
                    let Some(Frame::Cycle {
                        my_id,
                        ok,
                        min_back,
                        max_back,
                        hit_path_cap,
                    }) = frames.pop()
                    else {
                        continue;
                    };
                    let (res_ok, res_min, res_max, res_path_cap) = if !ok {
                        (false, usize::MAX, 0, false)
                    } else if min_back >= my_id {
                        (true, usize::MAX, 0, false)
                    } else {
                        (true, min_back, max_back, hit_path_cap)
                    };
                    propagate(
                        &mut frames,
                        &mut root_result,
                        res_ok,
                        res_min,
                        res_max,
                        res_path_cap,
                    );
                }
                ConcreteBoundsWork::ExitWave => {
                    let Some(Frame::Wave {
                        my_id,
                        ok,
                        min_back,
                        max_back,
                        hit_path_cap,
                    }) = frames.pop()
                    else {
                        continue;
                    };
                    let (res_ok, res_min, res_max, res_path_cap) = if !ok {
                        (false, usize::MAX, 0, false)
                    } else if min_back >= my_id {
                        (true, usize::MAX, 0, false)
                    } else {
                        (true, min_back, max_back, hit_path_cap)
                    };
                    propagate(
                        &mut frames,
                        &mut root_result,
                        res_ok,
                        res_min,
                        res_max,
                        res_path_cap,
                    );
                }
                ConcreteBoundsWork::EnterTy(ty) => {
                    if frames.last().is_some_and(|f| !f.is_ok()) {
                        continue;
                    }
                    if let Some(ok) = ty_memo_get(&state.ty_memo, ty) {
                        propagate(&mut frames, &mut root_result, ok, usize::MAX, 0, false);
                        continue;
                    }
                    if let Some(back_id) = visiting_ty_get(&state.visiting_tys, ty) {
                        propagate(&mut frames, &mut root_result, true, back_id, back_id, false);
                        continue;
                    }
                    if let Some((min_dep, max_dep)) =
                        local_done_ty_get(&state.local_done_tys, state.dfs_epoch, ty)
                        && frames.binary_search_by_key(&max_dep, Frame::my_id).is_ok()
                    {
                        propagate(&mut frames, &mut root_result, true, min_dep, max_dep, false);
                        continue;
                    }

                    // BFS wave deferral for active generic nominal owners (exact parity with
                    // runtime `lib.rs::run_bounds_dfs`: at most 1 stack frame per active owner;
                    // Wave `w` finishes ALL non-self fields before Wave `w + 1` begins).
                    let active_owner_opt = match self.types.kind(ty) {
                        TyKind::Struct(sid, args) if !args.is_empty() => {
                            let ow = OwnerType::Struct(*sid);
                            state.owner_needs_work(ow).then_some(ow)
                        }
                        TyKind::Enum(eid, args) if !args.is_empty() => {
                            let ow = OwnerType::Enum(*eid);
                            state.owner_needs_work(ow).then_some(ow)
                        }
                        TyKind::Newtype(nid, args) if !args.is_empty() => {
                            let ow = OwnerType::Newtype(*nid);
                            state.owner_needs_work(ow).then_some(ow)
                        }
                        _ => None,
                    };
                    if let Some(owner) = active_owner_opt
                        && let Some(budget) = state.active_owners.get_mut(&owner)
                    {
                        let entry_id = budget.entry_frame_id;
                        let next_wave = budget.current_wave.saturating_add(1);
                        if budget.insert_queued(ty) {
                            budget.deferred_reentries.push_back((ty, next_wave));
                        }
                        propagate(
                            &mut frames,
                            &mut root_result,
                            true,
                            entry_id,
                            entry_id,
                            false,
                        );
                        continue;
                    }

                    let my_id = next_frame_id;
                    next_frame_id += 1;
                    visiting_ty_set(&mut state.visiting_tys, ty, my_id);
                    frames.push(Frame::Ty {
                        ty,
                        my_id,
                        ok: true,
                        min_back: usize::MAX,
                        max_back: 0,
                        hit_path_cap: false,
                    });
                    work.push(ConcreteBoundsWork::ExitTyFrame);

                    match self.types.kind(ty) {
                        TyKind::Ptr(i)
                        | TyKind::Slice(i)
                        | TyKind::Array(i, _)
                        | TyKind::Chan(i)
                        | TyKind::Option(i)
                        | TyKind::Assoc { base: i, .. } => {
                            work.push(ConcreteBoundsWork::EnterTy(*i));
                        }
                        TyKind::Map(k, v) | TyKind::Result(k, v) => {
                            work.push(ConcreteBoundsWork::EnterTy(*v));
                            work.push(ConcreteBoundsWork::EnterTy(*k));
                        }
                        TyKind::Tuple(args) => {
                            for &a in args.iter().rev() {
                                work.push(ConcreteBoundsWork::EnterTy(a));
                            }
                        }
                        TyKind::Func { params, ret, .. } => {
                            work.push(ConcreteBoundsWork::EnterTy(*ret));
                            for &p in params.iter().rev() {
                                work.push(ConcreteBoundsWork::EnterTy(p));
                            }
                        }
                        TyKind::Struct(_, args)
                        | TyKind::Enum(_, args)
                        | TyKind::Newtype(_, args) => {
                            if let Some(owner) = active_owner_opt {
                                work.push(ConcreteBoundsWork::NominalExpand {
                                    ty,
                                    owner,
                                    enter_cycle: true,
                                });
                            }
                            for &a in args.iter().rev() {
                                work.push(ConcreteBoundsWork::EnterTy(a));
                            }
                        }
                        _ => {}
                    }
                }
                ConcreteBoundsWork::NominalExpand {
                    ty,
                    owner,
                    enter_cycle,
                } => {
                    if frames.last().is_some_and(|f| !f.is_ok()) {
                        continue;
                    }
                    if enter_cycle {
                        if let Some(budget) = state.active_owners.get_mut(&owner) {
                            let entry_id = budget.entry_frame_id;
                            let next_wave = budget.current_wave.saturating_add(1);
                            if budget.insert_queued(ty) {
                                budget.deferred_reentries.push_back((ty, next_wave));
                            }
                            let grand_id =
                                (frames.len() >= 2).then(|| frames[frames.len() - 2].my_id());
                            if let Some(frame) = frames.last_mut() {
                                frame.absorb_child(grand_id, true, entry_id, entry_id, false);
                            }
                            continue;
                        }
                        let entry_depth = ty_depth_vec(
                            &self.types,
                            ty,
                            &mut state.ty_depth_memo,
                            &mut state.pred_stack,
                        );
                        let cycle_id = next_frame_id;
                        next_frame_id += 1;
                        frames.push(Frame::Cycle {
                            my_id: cycle_id,
                            ok: true,
                            min_back: usize::MAX,
                            max_back: 0,
                            hit_path_cap: false,
                        });
                        state.active_owners.insert(
                            owner,
                            OwnerCycleBudget {
                                entry_ty: ty,
                                entry_depth,
                                entry_frame_id: cycle_id,
                                current_wave_frame_id: cycle_id,
                                current_wave: 0,
                                current_is_growing: false,
                                growing_reentries: 0,
                                non_growing_reentries: 0,
                                subtree_growing_reentries: 0,
                                queued_extra: None,
                                deferred_reentries: VecDeque::new(),
                            },
                        );
                        work.push(ConcreteBoundsWork::ExitOwnerFrame(owner));
                        work.push(ConcreteBoundsWork::DrainOwner(owner));
                    }

                    let needs_body = state.owners_needing_concrete_body.contains(&owner);
                    let needs_proofs = self
                        .owner_bound_proofs
                        .get(&owner)
                        .is_some_and(|ps| !ps.is_empty());

                    bound_scratch.clear();
                    let args_slice: &[TyId] = match self.types.kind(ty) {
                        TyKind::Struct(_, a) | TyKind::Enum(_, a) | TyKind::Newtype(_, a) => {
                            a.as_slice()
                        }
                        _ => &[],
                    };
                    let tparams: &[TypeParamDef] = match owner {
                        OwnerType::Struct(sid) => &self.structs[sid.index()].type_params,
                        OwnerType::Enum(eid) => &self.enums[eid.index()].type_params,
                        OwnerType::Newtype(nid) => &self.newtypes[nid.index()].type_params,
                    };
                    for (tp, &arg_ty) in tparams.iter().zip(args_slice) {
                        if tp.bounds.is_empty()
                            || !ty_is_concrete_vec(
                                &self.types,
                                arg_ty,
                                &mut state.ty_pred_memo,
                                &mut state.pred_stack,
                            )
                        {
                            continue;
                        }
                        for &bound_iid in &tp.bounds {
                            if !state.is_universal_trivial_iface(bound_iid) {
                                bound_scratch.push((arg_ty, bound_iid));
                            }
                        }
                    }

                    // Reverse LIFO push order: own bounds -> NominalProofs -> NominalBody.
                    if needs_body {
                        work.push(ConcreteBoundsWork::NominalBody { ty, owner });
                    }
                    if needs_proofs {
                        work.push(ConcreteBoundsWork::NominalProofs { ty, owner });
                    }
                    for (arg_ty, bound_iid) in bound_scratch.drain(..).rev() {
                        work.push(ConcreteBoundsWork::EnterBound { arg_ty, bound_iid });
                    }
                }
                ConcreteBoundsWork::DrainOwner(owner) => {
                    if frames.last().is_some_and(|f| !f.is_ok()) {
                        continue;
                    }
                    let outer_growing = state.active_owners.get(&owner).and_then(|b| {
                        state.find_outermost_growing(ActiveCycleKey::Owner(owner), b.entry_frame_id)
                    });
                    let mut outer_subtree_used = outer_growing.map_or(0, |(_, _, _, used)| used);
                    let mut charged_outer_subtree = false;
                    let mut capped_outer_wave: Option<(usize, usize)> = None;
                    let mut failed_cached = false;
                    let mut next_to_expand: Option<TyId> = None;

                    let ConcreteBoundsState {
                        active_owners,
                        ty_memo,
                        visiting_tys,
                        local_done_tys,
                        dfs_epoch,
                        ty_pred_memo,
                        ty_depth_memo,
                        pred_stack,
                        ..
                    } = state;
                    let epoch = *dfs_epoch;

                    if let Some(budget) = active_owners.get_mut(&owner) {
                        while let Some((next_ty, next_wave)) = budget.deferred_reentries.pop_front()
                        {
                            if next_ty == TyId::ERROR
                                || !ty_is_concrete_vec(
                                    &self.types,
                                    next_ty,
                                    ty_pred_memo,
                                    pred_stack,
                                )
                            {
                                continue;
                            }
                            if let Some(ok) = ty_memo_get(ty_memo, next_ty) {
                                if !ok {
                                    failed_cached = true;
                                    budget.deferred_reentries.clear();
                                    break;
                                }
                                continue;
                            }
                            if let Some(back_id) = visiting_ty_get(visiting_tys, next_ty) {
                                let grand_id =
                                    (frames.len() >= 2).then(|| frames[frames.len() - 2].my_id());
                                if let Some(frame) = frames.last_mut() {
                                    frame.absorb_child(grand_id, true, back_id, back_id, false);
                                }
                                continue;
                            }
                            if let Some((min_dep, max_dep)) =
                                local_done_ty_get(local_done_tys, epoch, next_ty)
                                && frames.binary_search_by_key(&max_dep, Frame::my_id).is_ok()
                            {
                                let grand_id =
                                    (frames.len() >= 2).then(|| frames[frames.len() - 2].my_id());
                                if let Some(frame) = frames.last_mut() {
                                    frame.absorb_child(grand_id, true, min_dep, max_dep, false);
                                }
                                continue;
                            }
                            let cur_depth =
                                ty_depth_vec(&self.types, next_ty, ty_depth_memo, pred_stack);
                            let is_growing = cur_depth > budget.entry_depth;
                            let allowed = if is_growing {
                                if let Some((_, og_entry_id, og_wave_id, _)) = outer_growing
                                    && outer_subtree_used >= MAX_SUBTREE_GROWING_REENTRY
                                {
                                    capped_outer_wave = Some((og_entry_id, og_wave_id));
                                    false
                                } else if next_wave <= MAX_REL_DEPTH_GROWTH
                                    && budget.growing_reentries < MAX_GROWING_REENTRY
                                {
                                    budget.growing_reentries += 1;
                                    budget.current_wave = next_wave;
                                    budget.current_is_growing = true;
                                    if outer_growing.is_some() {
                                        outer_subtree_used += 1;
                                        charged_outer_subtree = true;
                                    }
                                    true
                                } else {
                                    false
                                }
                            } else if budget.non_growing_reentries < MAX_NON_GROWING_REENTRY {
                                budget.non_growing_reentries += 1;
                                budget.current_wave = next_wave;
                                budget.current_is_growing = false;
                                true
                            } else {
                                false
                            };
                            if allowed {
                                next_to_expand = Some(next_ty);
                                break;
                            }
                            let growing_exhausted = budget.growing_reentries >= MAX_GROWING_REENTRY
                                || (outer_growing.is_some()
                                    && outer_subtree_used >= MAX_SUBTREE_GROWING_REENTRY);
                            if growing_exhausted
                                && budget.non_growing_reentries >= MAX_NON_GROWING_REENTRY
                            {
                                if !budget.deferred_reentries.is_empty()
                                    && let Some((_, og_entry_id, og_wave_id, _)) = outer_growing
                                    && outer_subtree_used >= MAX_SUBTREE_GROWING_REENTRY
                                    && budget.growing_reentries < MAX_GROWING_REENTRY
                                {
                                    capped_outer_wave = Some((og_entry_id, og_wave_id));
                                }
                                budget.deferred_reentries.clear();
                                break;
                            }
                        }
                    }

                    if charged_outer_subtree && let Some((og_key, _, _, _)) = outer_growing {
                        state.charge_outer_subtree(og_key);
                    }
                    if failed_cached {
                        if let Some(frame) = frames.last_mut() {
                            frame.fail();
                        }
                        continue;
                    }
                    if let Some((og_entry_id, og_wave_id)) = capped_outer_wave {
                        let grand_id =
                            (frames.len() >= 2).then(|| frames[frames.len() - 2].my_id());
                        if let Some(frame) = frames.last_mut() {
                            frame.absorb_child(grand_id, true, og_entry_id, og_wave_id, false);
                        }
                    }
                    if let Some(next_ty) = next_to_expand {
                        let wave_id = next_frame_id;
                        next_frame_id += 1;
                        if let Some(budget) = state.active_owners.get_mut(&owner) {
                            budget.current_wave_frame_id = wave_id;
                        }
                        frames.push(Frame::Wave {
                            my_id: wave_id,
                            ok: true,
                            min_back: usize::MAX,
                            max_back: 0,
                            hit_path_cap: false,
                        });
                        work.push(ConcreteBoundsWork::DrainOwner(owner));
                        work.push(ConcreteBoundsWork::ExitWave);
                        work.push(ConcreteBoundsWork::NominalExpand {
                            ty: next_ty,
                            owner,
                            enter_cycle: false,
                        });
                        let args_slice: &[TyId] = match self.types.kind(next_ty) {
                            TyKind::Struct(_, a) | TyKind::Enum(_, a) | TyKind::Newtype(_, a) => {
                                a.as_slice()
                            }
                            _ => &[],
                        };
                        for &a in args_slice.iter().rev() {
                            work.push(ConcreteBoundsWork::EnterTy(a));
                        }
                    }
                }
                ConcreteBoundsWork::NominalProofs { ty, owner } => {
                    if frames.last().is_some_and(|f| !f.is_ok()) {
                        continue;
                    }
                    if let Some(proofs) = self.owner_bound_proofs.get(&owner).cloned() {
                        args_scratch.clear();
                        match self.types.kind(ty) {
                            TyKind::Struct(_, a) | TyKind::Enum(_, a) | TyKind::Newtype(_, a) => {
                                args_scratch.extend_from_slice(a);
                            }
                            _ => {}
                        }
                        proof_work_scratch.clear();
                        let mut failed = false;
                        for (raw_base, req_iid, span) in proofs {
                            match self.subst_and_norm_concrete(raw_base, &args_scratch, span, state)
                            {
                                SubstNormResult::Ok(norm) => {
                                    if ty_is_concrete_vec(
                                        &self.types,
                                        norm,
                                        &mut state.ty_pred_memo,
                                        &mut state.pred_stack,
                                    ) {
                                        if !state.is_universal_trivial_iface(req_iid) {
                                            proof_work_scratch.push(
                                                ConcreteBoundsWork::EnterBound {
                                                    arg_ty: norm,
                                                    bound_iid: req_iid,
                                                },
                                            );
                                        }
                                        proof_work_scratch.push(ConcreteBoundsWork::EnterTy(norm));
                                    }
                                }
                                SubstNormResult::Overflow => {
                                    if let Some(cap_id) = state.active_reentry_cap_id() {
                                        if let Some(frame) = frames.last_mut() {
                                            frame.clamp_path_cap(cap_id);
                                        }
                                    } else {
                                        failed = true;
                                        break;
                                    }
                                }
                                SubstNormResult::Error => {
                                    failed = true;
                                    break;
                                }
                            }
                        }
                        if failed {
                            if let Some(frame) = frames.last_mut() {
                                frame.fail();
                            }
                        } else {
                            for w in proof_work_scratch.drain(..).rev() {
                                work.push(w);
                            }
                        }
                    }
                }
                ConcreteBoundsWork::NominalBody { ty, owner } => {
                    if frames.last().is_some_and(|f| !f.is_ok()) {
                        continue;
                    }
                    args_scratch.clear();
                    match self.types.kind(ty) {
                        TyKind::Struct(_, a) | TyKind::Enum(_, a) | TyKind::Newtype(_, a) => {
                            args_scratch.extend_from_slice(a);
                        }
                        _ => {}
                    }
                    raw_body_scratch.clear();
                    match owner {
                        OwnerType::Struct(sid) => {
                            for f in &self.structs[sid.index()].fields {
                                raw_body_scratch.push((f.ty, f.name_span));
                            }
                        }
                        OwnerType::Enum(eid) => {
                            for v in &self.enums[eid.index()].variants {
                                for &fty in &v.fields {
                                    raw_body_scratch.push((fty, v.name_span));
                                }
                            }
                        }
                        OwnerType::Newtype(nid) => {
                            let nt = &self.newtypes[nid.index()];
                            raw_body_scratch.push((nt.underlying, nt.underlying_span));
                        }
                    }
                    ty_work_scratch.clear();
                    let mut failed = false;
                    for &(raw_ty, span) in &raw_body_scratch {
                        match self.subst_and_norm_concrete(raw_ty, &args_scratch, span, state) {
                            SubstNormResult::Ok(norm) => {
                                if ty_is_concrete_vec(
                                    &self.types,
                                    norm,
                                    &mut state.ty_pred_memo,
                                    &mut state.pred_stack,
                                ) {
                                    ty_work_scratch.push(norm);
                                }
                            }
                            SubstNormResult::Overflow => {
                                if let Some(cap_id) = state.active_reentry_cap_id() {
                                    if let Some(frame) = frames.last_mut() {
                                        frame.clamp_path_cap(cap_id);
                                    }
                                } else {
                                    failed = true;
                                    break;
                                }
                            }
                            SubstNormResult::Error => {
                                failed = true;
                                break;
                            }
                        }
                    }
                    if failed {
                        if let Some(frame) = frames.last_mut() {
                            frame.fail();
                        }
                    } else {
                        for norm in ty_work_scratch.drain(..).rev() {
                            work.push(ConcreteBoundsWork::EnterTy(norm));
                        }
                    }
                }
                ConcreteBoundsWork::EnterBound { arg_ty, bound_iid } => {
                    if frames.last().is_some_and(|f| !f.is_ok()) {
                        continue;
                    }
                    if state.is_universal_trivial_iface(bound_iid) {
                        propagate(&mut frames, &mut root_result, true, usize::MAX, 0, false);
                        continue;
                    }
                    let key = (arg_ty, bound_iid);
                    if let Some(&ok) = state.iface_memo.get(&key) {
                        propagate(&mut frames, &mut root_result, ok, usize::MAX, 0, false);
                        continue;
                    }
                    if let Some(&back_id) = state.visiting_ifaces.get(&key) {
                        propagate(&mut frames, &mut root_result, true, back_id, back_id, false);
                        continue;
                    }
                    if let Some(&(min_dep, max_dep)) = local_done_ifaces.get(&key)
                        && frames.binary_search_by_key(&max_dep, Frame::my_id).is_ok()
                    {
                        propagate(&mut frames, &mut root_result, true, min_dep, max_dep, false);
                        continue;
                    }

                    let (matched_opt, depth_exceeded) =
                        self.find_interface_impl_fast(arg_ty, bound_iid, state);
                    let Some(matched) = matched_opt else {
                        if depth_exceeded && let Some(cap_id) = state.active_reentry_cap_id() {
                            propagate(&mut frames, &mut root_result, true, cap_id, cap_id, true);
                        } else {
                            state.iface_memo.insert(key, false);
                            propagate(&mut frames, &mut root_result, false, usize::MAX, 0, false);
                        }
                        continue;
                    };

                    let FastImplMatch::Impl { impl_id, type_args } = matched else {
                        state.iface_memo.insert(key, true);
                        propagate(&mut frames, &mut root_result, true, usize::MAX, 0, false);
                        continue;
                    };

                    let imp_iface = self.impls[impl_id.index()].interface;
                    let has_supers = self.interfaces[imp_iface.index()]
                        .all_super_interfaces
                        .iter()
                        .any(|&sup| !state.is_universal_trivial_iface(sup));
                    let needs_assocs =
                        !type_args.is_empty() && !state.is_impl_assocs_trivially_valid(impl_id);
                    let needs_proofs = self
                        .impl_assoc_bound_proofs
                        .get(&impl_id)
                        .is_some_and(|ps| !ps.is_empty());
                    let has_tparam_bounds = !type_args.is_empty()
                        && self.impls[impl_id.index()].type_params.iter().any(|tp| {
                            tp.bounds
                                .iter()
                                .any(|&b| !state.is_universal_trivial_iface(b))
                        });

                    if !has_supers && !needs_assocs && !needs_proofs && !has_tparam_bounds {
                        state.iface_memo.insert(key, true);
                        propagate(&mut frames, &mut root_result, true, usize::MAX, 0, false);
                        continue;
                    }

                    // BFS wave deferral for active `ImplId` (at most 1 frame per active impl).
                    if let Some(budget) = state.active_impls.get_mut(&impl_id) {
                        let entry_id = budget.entry_frame_id;
                        let next_wave = budget.current_wave.saturating_add(1);
                        if budget.insert_queued(arg_ty) {
                            budget
                                .deferred_reentries
                                .push_back((arg_ty, type_args, next_wave));
                        }
                        propagate(
                            &mut frames,
                            &mut root_result,
                            true,
                            entry_id,
                            entry_id,
                            false,
                        );
                        continue;
                    }

                    let bound_id = next_frame_id;
                    next_frame_id += 1;
                    state.visiting_ifaces.insert(key, bound_id);
                    frames.push(Frame::Bound {
                        key,
                        my_id: bound_id,
                        ok: true,
                        min_back: usize::MAX,
                        max_back: 0,
                        hit_path_cap: false,
                    });
                    work.push(ConcreteBoundsWork::ExitBoundFrame);

                    let entry_depth = ty_depth_vec(
                        &self.types,
                        arg_ty,
                        &mut state.ty_depth_memo,
                        &mut state.pred_stack,
                    );
                    let cycle_id = next_frame_id;
                    next_frame_id += 1;
                    frames.push(Frame::Cycle {
                        my_id: cycle_id,
                        ok: true,
                        min_back: usize::MAX,
                        max_back: 0,
                        hit_path_cap: false,
                    });
                    state.active_impls.insert(
                        impl_id,
                        ImplCycleBudget {
                            entry_ty: arg_ty,
                            entry_depth,
                            entry_frame_id: cycle_id,
                            current_wave_frame_id: cycle_id,
                            current_wave: 0,
                            current_is_growing: false,
                            growing_reentries: 0,
                            non_growing_reentries: 0,
                            subtree_growing_reentries: 0,
                            queued_extra: None,
                            deferred_reentries: VecDeque::new(),
                        },
                    );
                    work.push(ConcreteBoundsWork::ExitImplFrame(impl_id));
                    work.push(ConcreteBoundsWork::DrainImpl(impl_id));
                    work.push(ConcreteBoundsWork::ImplExpand {
                        arg_ty,
                        impl_id,
                        type_args,
                    });
                }
                ConcreteBoundsWork::ImplExpand {
                    arg_ty,
                    impl_id,
                    type_args,
                } => {
                    if frames.last().is_some_and(|f| !f.is_ok()) {
                        continue;
                    }
                    let imp_iface = self.impls[impl_id.index()].interface;
                    let needs_assocs = !type_args.is_empty()
                        && !self.impls[impl_id.index()].assoc_types.is_empty();
                    let needs_proofs = self
                        .impl_assoc_bound_proofs
                        .get(&impl_id)
                        .is_some_and(|ps| !ps.is_empty());

                    bound_scratch.clear();
                    if !type_args.is_empty() {
                        let imp_tparams = &self.impls[impl_id.index()].type_params;
                        for (tp, &targ) in imp_tparams.iter().zip(type_args.as_slice()) {
                            if tp.bounds.is_empty()
                                || !ty_is_concrete_vec(
                                    &self.types,
                                    targ,
                                    &mut state.ty_pred_memo,
                                    &mut state.pred_stack,
                                )
                            {
                                continue;
                            }
                            for &req_iid in &tp.bounds {
                                if !state.is_universal_trivial_iface(req_iid) {
                                    bound_scratch.push((targ, req_iid));
                                }
                            }
                        }
                    }

                    // Reverse LIFO push order: superinterfaces -> impl tparam bounds ->
                    // ImplProofs -> ImplAssocs.
                    if needs_assocs && needs_proofs {
                        work.push(ConcreteBoundsWork::ImplAssocs {
                            impl_id,
                            type_args: type_args.clone(),
                        });
                        work.push(ConcreteBoundsWork::ImplProofs { impl_id, type_args });
                    } else if needs_assocs {
                        work.push(ConcreteBoundsWork::ImplAssocs { impl_id, type_args });
                    } else if needs_proofs {
                        work.push(ConcreteBoundsWork::ImplProofs { impl_id, type_args });
                    }
                    for (targ, req_iid) in bound_scratch.drain(..).rev() {
                        work.push(ConcreteBoundsWork::EnterBound {
                            arg_ty: targ,
                            bound_iid: req_iid,
                        });
                    }
                    for &sup in self.interfaces[imp_iface.index()]
                        .all_super_interfaces
                        .iter()
                        .rev()
                    {
                        if !state.is_universal_trivial_iface(sup) {
                            work.push(ConcreteBoundsWork::EnterBound {
                                arg_ty,
                                bound_iid: sup,
                            });
                        }
                    }
                }
                ConcreteBoundsWork::DrainImpl(impl_id) => {
                    if frames.last().is_some_and(|f| !f.is_ok()) {
                        continue;
                    }
                    let imp_iface = self.impls[impl_id.index()].interface;
                    let outer_growing = state.active_impls.get(&impl_id).and_then(|b| {
                        state
                            .find_outermost_growing(ActiveCycleKey::Impl(impl_id), b.entry_frame_id)
                    });
                    let mut outer_subtree_used = outer_growing.map_or(0, |(_, _, _, used)| used);
                    let mut charged_outer_subtree = false;
                    let mut capped_outer_wave: Option<(usize, usize)> = None;
                    let mut failed_cached = false;
                    let mut next_to_expand: Option<(TyId, SmallArgs)> = None;

                    let ConcreteBoundsState {
                        active_impls,
                        iface_memo,
                        visiting_ifaces,
                        ty_depth_memo,
                        pred_stack,
                        ..
                    } = state;

                    if let Some(budget) = active_impls.get_mut(&impl_id) {
                        while let Some((next_arg_ty, next_args, next_wave)) =
                            budget.deferred_reentries.pop_front()
                        {
                            let key = (next_arg_ty, imp_iface);
                            if let Some(&ok) = iface_memo.get(&key) {
                                if !ok {
                                    failed_cached = true;
                                    budget.deferred_reentries.clear();
                                    break;
                                }
                                continue;
                            }
                            if let Some(&back_id) = visiting_ifaces.get(&key) {
                                let grand_id =
                                    (frames.len() >= 2).then(|| frames[frames.len() - 2].my_id());
                                if let Some(frame) = frames.last_mut() {
                                    frame.absorb_child(grand_id, true, back_id, back_id, false);
                                }
                                continue;
                            }
                            if let Some(&(min_dep, max_dep)) = local_done_ifaces.get(&key)
                                && frames.binary_search_by_key(&max_dep, Frame::my_id).is_ok()
                            {
                                let grand_id =
                                    (frames.len() >= 2).then(|| frames[frames.len() - 2].my_id());
                                if let Some(frame) = frames.last_mut() {
                                    frame.absorb_child(grand_id, true, min_dep, max_dep, false);
                                }
                                continue;
                            }
                            let cur_depth =
                                ty_depth_vec(&self.types, next_arg_ty, ty_depth_memo, pred_stack);
                            let is_growing = cur_depth > budget.entry_depth;
                            let allowed = if is_growing {
                                if let Some((_, og_entry_id, og_wave_id, _)) = outer_growing
                                    && outer_subtree_used >= MAX_SUBTREE_GROWING_REENTRY
                                {
                                    capped_outer_wave = Some((og_entry_id, og_wave_id));
                                    false
                                } else if next_wave <= MAX_REL_DEPTH_GROWTH
                                    && budget.growing_reentries < MAX_GROWING_REENTRY
                                {
                                    budget.growing_reentries += 1;
                                    budget.current_wave = next_wave;
                                    budget.current_is_growing = true;
                                    if outer_growing.is_some() {
                                        outer_subtree_used += 1;
                                        charged_outer_subtree = true;
                                    }
                                    true
                                } else {
                                    false
                                }
                            } else if budget.non_growing_reentries < MAX_NON_GROWING_REENTRY {
                                budget.non_growing_reentries += 1;
                                budget.current_wave = next_wave;
                                budget.current_is_growing = false;
                                true
                            } else {
                                false
                            };
                            if allowed {
                                next_to_expand = Some((next_arg_ty, next_args));
                                break;
                            }
                            let growing_exhausted = budget.growing_reentries >= MAX_GROWING_REENTRY
                                || (outer_growing.is_some()
                                    && outer_subtree_used >= MAX_SUBTREE_GROWING_REENTRY);
                            if growing_exhausted
                                && budget.non_growing_reentries >= MAX_NON_GROWING_REENTRY
                            {
                                if !budget.deferred_reentries.is_empty()
                                    && let Some((_, og_entry_id, og_wave_id, _)) = outer_growing
                                    && outer_subtree_used >= MAX_SUBTREE_GROWING_REENTRY
                                    && budget.growing_reentries < MAX_GROWING_REENTRY
                                {
                                    capped_outer_wave = Some((og_entry_id, og_wave_id));
                                }
                                budget.deferred_reentries.clear();
                                break;
                            }
                        }
                    }

                    if charged_outer_subtree && let Some((og_key, _, _, _)) = outer_growing {
                        state.charge_outer_subtree(og_key);
                    }
                    if failed_cached {
                        if let Some(frame) = frames.last_mut() {
                            frame.fail();
                        }
                        continue;
                    }
                    if let Some((og_entry_id, og_wave_id)) = capped_outer_wave {
                        let grand_id =
                            (frames.len() >= 2).then(|| frames[frames.len() - 2].my_id());
                        if let Some(frame) = frames.last_mut() {
                            frame.absorb_child(grand_id, true, og_entry_id, og_wave_id, false);
                        }
                    }
                    if let Some((next_arg_ty, next_args)) = next_to_expand {
                        let wave_id = next_frame_id;
                        next_frame_id += 1;
                        if let Some(budget) = state.active_impls.get_mut(&impl_id) {
                            budget.current_wave_frame_id = wave_id;
                        }
                        frames.push(Frame::Wave {
                            my_id: wave_id,
                            ok: true,
                            min_back: usize::MAX,
                            max_back: 0,
                            hit_path_cap: false,
                        });
                        work.push(ConcreteBoundsWork::DrainImpl(impl_id));
                        work.push(ConcreteBoundsWork::ExitWave);
                        work.push(ConcreteBoundsWork::ImplExpand {
                            arg_ty: next_arg_ty,
                            impl_id,
                            type_args: next_args,
                        });
                    }
                }
                ConcreteBoundsWork::ImplProofs { impl_id, type_args } => {
                    if frames.last().is_some_and(|f| !f.is_ok()) {
                        continue;
                    }
                    if let Some(proofs) = self.impl_assoc_bound_proofs.get(&impl_id).cloned() {
                        proof_work_scratch.clear();
                        let mut failed = false;
                        for (raw_base, req_iid, span) in proofs {
                            match self.subst_and_norm_concrete(
                                raw_base,
                                type_args.as_slice(),
                                span,
                                state,
                            ) {
                                SubstNormResult::Ok(norm) => {
                                    if ty_is_concrete_vec(
                                        &self.types,
                                        norm,
                                        &mut state.ty_pred_memo,
                                        &mut state.pred_stack,
                                    ) {
                                        if !state.is_universal_trivial_iface(req_iid) {
                                            proof_work_scratch.push(
                                                ConcreteBoundsWork::EnterBound {
                                                    arg_ty: norm,
                                                    bound_iid: req_iid,
                                                },
                                            );
                                        }
                                        proof_work_scratch.push(ConcreteBoundsWork::EnterTy(norm));
                                    }
                                }
                                SubstNormResult::Overflow => {
                                    if let Some(cap_id) = state.active_reentry_cap_id() {
                                        if let Some(frame) = frames.last_mut() {
                                            frame.clamp_path_cap(cap_id);
                                        }
                                    } else {
                                        failed = true;
                                        break;
                                    }
                                }
                                SubstNormResult::Error => {
                                    failed = true;
                                    break;
                                }
                            }
                        }
                        if failed {
                            if let Some(frame) = frames.last_mut() {
                                frame.fail();
                            }
                        } else {
                            for w in proof_work_scratch.drain(..).rev() {
                                work.push(w);
                            }
                        }
                    }
                }
                ConcreteBoundsWork::ImplAssocs { impl_id, type_args } => {
                    if frames.last().is_some_and(|f| !f.is_ok()) {
                        continue;
                    }
                    let imp_span = self.ast.decl_span(self.impls[impl_id.index()].decl);
                    raw_assocs_scratch.clear();
                    raw_assocs_scratch
                        .extend(self.impls[impl_id.index()].assoc_types.values().copied());
                    ty_work_scratch.clear();
                    let mut failed = false;
                    for &raw_aty in &raw_assocs_scratch {
                        match self.subst_and_norm_concrete(
                            raw_aty,
                            type_args.as_slice(),
                            imp_span,
                            state,
                        ) {
                            SubstNormResult::Ok(norm) => {
                                if ty_is_concrete_vec(
                                    &self.types,
                                    norm,
                                    &mut state.ty_pred_memo,
                                    &mut state.pred_stack,
                                ) {
                                    ty_work_scratch.push(norm);
                                }
                            }
                            SubstNormResult::Overflow => {
                                if let Some(cap_id) = state.active_reentry_cap_id() {
                                    if let Some(frame) = frames.last_mut() {
                                        frame.clamp_path_cap(cap_id);
                                    }
                                } else {
                                    failed = true;
                                    break;
                                }
                            }
                            SubstNormResult::Error => {
                                failed = true;
                                break;
                            }
                        }
                    }
                    if failed {
                        if let Some(frame) = frames.last_mut() {
                            frame.fail();
                        }
                    } else {
                        for norm in ty_work_scratch.drain(..).rev() {
                            work.push(ConcreteBoundsWork::EnterTy(norm));
                        }
                    }
                }
            }
        }

        root_result
    }
}

#[derive(Default)]
struct FastHasher(u64);

impl std::hash::Hasher for FastHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut h = self.0;
        for &b in bytes {
            h = (h.rotate_left(5) ^ u64::from(b)).wrapping_mul(0x517cc1b727220a95);
        }
        self.0 = h;
    }

    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.0 = (self.0.rotate_left(5) ^ u64::from(i)).wrapping_mul(0x517cc1b727220a95);
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.0 = (self.0.rotate_left(5) ^ i).wrapping_mul(0x517cc1b727220a95);
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.0 = (self.0.rotate_left(5) ^ (i as u64)).wrapping_mul(0x517cc1b727220a95);
    }
}

type FastHashBuilder = std::hash::BuildHasherDefault<FastHasher>;
type FastHashMap<K, V> = HashMap<K, V, FastHashBuilder>;
type FastHashSet<K> = HashSet<K, FastHashBuilder>;

#[derive(Clone)]
enum SmallArgs {
    Empty,
    One(TyId),
    Many(Vec<TyId>),
}

impl SmallArgs {
    #[inline]
    fn from_vec(v: Vec<TyId>) -> Self {
        match v.len() {
            0 => Self::Empty,
            1 => Self::One(v[0]),
            _ => Self::Many(v),
        }
    }

    #[inline]
    fn as_slice(&self) -> &[TyId] {
        match self {
            Self::Empty => &[],
            Self::One(t) => std::slice::from_ref(t),
            Self::Many(v) => v.as_slice(),
        }
    }

    #[inline]
    fn is_empty(&self) -> bool {
        matches!(self, Self::Empty)
    }
}

enum FastImplMatch {
    ParamBound,
    Impl {
        impl_id: ImplId,
        type_args: SmallArgs,
    },
}

#[derive(Clone, Copy)]
enum SubstNormResult {
    Ok(TyId),
    Overflow,
    Error,
}

enum ConcreteBoundsWork {
    EnterTy(TyId),
    NominalExpand {
        ty: TyId,
        owner: OwnerType,
        enter_cycle: bool,
    },
    DrainOwner(OwnerType),
    NominalProofs {
        ty: TyId,
        owner: OwnerType,
    },
    NominalBody {
        ty: TyId,
        owner: OwnerType,
    },
    EnterBound {
        arg_ty: TyId,
        bound_iid: InterfaceId,
    },
    ImplExpand {
        arg_ty: TyId,
        impl_id: ImplId,
        type_args: SmallArgs,
    },
    DrainImpl(ImplId),
    ImplProofs {
        impl_id: ImplId,
        type_args: SmallArgs,
    },
    ImplAssocs {
        impl_id: ImplId,
        type_args: SmallArgs,
    },
    ExitTyFrame,
    ExitBoundFrame,
    ExitOwnerFrame(OwnerType),
    ExitImplFrame(ImplId),
    ExitWave,
}

enum ValueCycleAssocResult {
    Ok(TyId),
    Overflow,
    Error,
}

#[derive(Clone, Copy)]
enum TyWalkStep {
    Enter(TyId),
    Exit(TyId),
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ActiveCycleKey {
    Owner(OwnerType),
    Impl(ImplId),
}

struct OwnerCycleBudget {
    entry_ty: TyId,
    entry_depth: usize,
    entry_frame_id: usize,
    current_wave_frame_id: usize,
    current_wave: usize,
    current_is_growing: bool,
    growing_reentries: usize,
    non_growing_reentries: usize,
    subtree_growing_reentries: usize,
    queued_extra: Option<FastHashSet<TyId>>,
    deferred_reentries: VecDeque<(TyId, usize)>,
}

impl OwnerCycleBudget {
    #[inline]
    fn insert_queued(&mut self, ty: TyId) -> bool {
        if ty == self.entry_ty {
            return false;
        }
        self.queued_extra
            .get_or_insert_with(FastHashSet::default)
            .insert(ty)
    }
}

struct ImplCycleBudget {
    entry_ty: TyId,
    entry_depth: usize,
    entry_frame_id: usize,
    current_wave_frame_id: usize,
    current_wave: usize,
    current_is_growing: bool,
    growing_reentries: usize,
    non_growing_reentries: usize,
    subtree_growing_reentries: usize,
    queued_extra: Option<FastHashSet<TyId>>,
    deferred_reentries: VecDeque<(TyId, SmallArgs, usize)>,
}

impl ImplCycleBudget {
    #[inline]
    fn insert_queued(&mut self, ty: TyId) -> bool {
        if ty == self.entry_ty {
            return false;
        }
        self.queued_extra
            .get_or_insert_with(FastHashSet::default)
            .insert(ty)
    }
}

const TY_MEMO_UNKNOWN: u8 = 0;
const TY_MEMO_FALSE: u8 = 1;
const TY_MEMO_TRUE: u8 = 2;

const PRED_CONCRETE_KNOWN: u8 = 1 << 0;
const PRED_CONCRETE_VAL: u8 = 1 << 1;
const PRED_ERROR_KNOWN: u8 = 1 << 2;
const PRED_ERROR_VAL: u8 = 1 << 3;
const PRED_ASSOC_KNOWN: u8 = 1 << 4;
const PRED_ASSOC_VAL: u8 = 1 << 5;

#[inline]
fn ensure_vec_slot<T: Clone>(vec: &mut Vec<T>, idx: usize, default: T) {
    if idx >= vec.len() {
        let new_len = (idx + 1).max(vec.len().saturating_mul(2)).max(64);
        vec.resize(new_len, default);
    }
}

#[inline]
fn ty_memo_get(memo: &[u8], ty: TyId) -> Option<bool> {
    match memo.get(ty.index()).copied().unwrap_or(TY_MEMO_UNKNOWN) {
        TY_MEMO_FALSE => Some(false),
        TY_MEMO_TRUE => Some(true),
        _ => None,
    }
}

#[inline]
fn ty_memo_set(memo: &mut Vec<u8>, ty: TyId, ok: bool) {
    let idx = ty.index();
    ensure_vec_slot(memo, idx, TY_MEMO_UNKNOWN);
    memo[idx] = if ok { TY_MEMO_TRUE } else { TY_MEMO_FALSE };
}

#[inline]
fn visiting_ty_get(visiting: &[usize], ty: TyId) -> Option<usize> {
    visiting
        .get(ty.index())
        .copied()
        .filter(|&id| id != usize::MAX)
}

#[inline]
fn visiting_ty_set(visiting: &mut Vec<usize>, ty: TyId, id: usize) {
    let idx = ty.index();
    ensure_vec_slot(visiting, idx, usize::MAX);
    visiting[idx] = id;
}

#[inline]
fn visiting_ty_clear(visiting: &mut [usize], ty: TyId) {
    if let Some(slot) = visiting.get_mut(ty.index()) {
        *slot = usize::MAX;
    }
}

#[inline]
fn local_done_ty_get(
    table: &[(u32, usize, usize)],
    epoch: u32,
    ty: TyId,
) -> Option<(usize, usize)> {
    table
        .get(ty.index())
        .copied()
        .and_then(|(ep, min_d, max_d)| (ep == epoch).then_some((min_d, max_d)))
}

#[inline]
fn local_done_ty_set(
    table: &mut Vec<(u32, usize, usize)>,
    epoch: u32,
    ty: TyId,
    min_d: usize,
    max_d: usize,
) {
    let idx = ty.index();
    ensure_vec_slot(table, idx, (0, usize::MAX, 0));
    table[idx] = (epoch, min_d, max_d);
}

#[inline]
fn local_done_ty_remove(table: &mut [(u32, usize, usize)], ty: TyId) {
    if let Some(slot) = table.get_mut(ty.index()) {
        slot.0 = 0;
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ImplTargetHead {
    Any,
    Struct(StructId),
    Enum(EnumId),
    Newtype(NewtypeId),
    Ptr,
    Slice,
    Chan,
    Option,
    Other,
}

#[inline]
fn impl_target_head(types: &TypeArena, ty: TyId) -> ImplTargetHead {
    match types.kind(ty) {
        TyKind::Param(_, _) | TyKind::Assoc { .. } | TyKind::TypeVar(_) | TyKind::Error => {
            ImplTargetHead::Any
        }
        TyKind::Struct(sid, _) => ImplTargetHead::Struct(*sid),
        TyKind::Enum(eid, _) => ImplTargetHead::Enum(*eid),
        TyKind::Newtype(nid, _) => ImplTargetHead::Newtype(*nid),
        TyKind::Ptr(_) => ImplTargetHead::Ptr,
        TyKind::Slice(_) => ImplTargetHead::Slice,
        TyKind::Chan(_) => ImplTargetHead::Chan,
        TyKind::Option(_) => ImplTargetHead::Option,
        _ => ImplTargetHead::Other,
    }
}

#[inline]
fn target_is_single_param_wrapper(types: &TypeArena, ty: TyId, head: ImplTargetHead) -> bool {
    match (head, types.kind(ty)) {
        (ImplTargetHead::Struct(hs), TyKind::Struct(ts, args)) => {
            hs == *ts && args.len() == 1 && matches!(types.kind(args[0]), TyKind::Param(0, _))
        }
        (ImplTargetHead::Enum(he), TyKind::Enum(te, args)) => {
            he == *te && args.len() == 1 && matches!(types.kind(args[0]), TyKind::Param(0, _))
        }
        (ImplTargetHead::Newtype(hn), TyKind::Newtype(tn, args)) => {
            hn == *tn && args.len() == 1 && matches!(types.kind(args[0]), TyKind::Param(0, _))
        }
        (ImplTargetHead::Ptr, TyKind::Ptr(inner))
        | (ImplTargetHead::Slice, TyKind::Slice(inner))
        | (ImplTargetHead::Chan, TyKind::Chan(inner))
        | (ImplTargetHead::Option, TyKind::Option(inner)) => {
            matches!(types.kind(*inner), TyKind::Param(0, _))
        }
        _ => false,
    }
}

#[derive(Default)]
struct ConcreteBoundsState {
    impls_by_iface: Vec<Vec<ImplId>>,
    impl_assocs_trivially_valid: Vec<bool>,
    universal_trivial_ifaces: Vec<bool>,
    universal_sole_impl: Vec<Option<ImplId>>,
    direct_constrained: FastHashSet<OwnerType>,
    owners_needing_concrete_body: FastHashSet<OwnerType>,
    /// Dense `TyId`-indexed tables (zero SipHash overhead).
    ty_memo: Vec<u8>,
    ty_pred_memo: Vec<u8>,
    ty_depth_memo: Vec<u32>,
    visiting_tys: Vec<usize>,
    local_done_tys: Vec<(u32, usize, usize)>,
    dfs_epoch: u32,
    pred_stack: Vec<TyWalkStep>,
    /// Fast-hashed interface & active-cycle tables.
    iface_memo: FastHashMap<(TyId, InterfaceId), bool>,
    visiting_ifaces: FastHashMap<(TyId, InterfaceId), usize>,
    assoc_res_memo: FastHashMap<(TyId, InterfaceId, Symbol), SubstNormResult>,
    active_owners: FastHashMap<OwnerType, OwnerCycleBudget>,
    active_impls: FastHashMap<ImplId, ImplCycleBudget>,
    /// Reusable `subst_ty_no_assoc` scratch & epoch-indexed overflow table.
    subst_stack: Vec<TyWalkStep>,
    subst_overflow: Vec<(u32, TyId)>,
    subst_epoch: u32,
}

impl ConcreteBoundsState {
    #[inline]
    fn is_universal_trivial_iface(&self, iid: InterfaceId) -> bool {
        self.universal_trivial_ifaces
            .get(iid.index())
            .copied()
            .unwrap_or(false)
    }

    #[inline]
    fn is_impl_assocs_trivially_valid(&self, imp_id: ImplId) -> bool {
        self.impl_assocs_trivially_valid
            .get(imp_id.index())
            .copied()
            .unwrap_or(false)
    }

    #[inline]
    fn owner_needs_work(&self, owner: OwnerType) -> bool {
        self.direct_constrained.contains(&owner)
            || self.owners_needing_concrete_body.contains(&owner)
    }

    /// Finds the outermost strictly-outer active cycle (`entry_frame_id < self_entry_id`)
    /// currently executing a growing wave (`current_wave > 0 && current_is_growing`),
    /// returning `(key, entry_frame_id, current_wave_frame_id, subtree_growing_reentries)`.
    /// Exact parity with runtime `lib.rs::run_bounds_dfs::find_outermost_growing_cycle`.
    fn find_outermost_growing(
        &self,
        self_key: ActiveCycleKey,
        self_entry_id: usize,
    ) -> Option<(ActiveCycleKey, usize, usize, usize)> {
        let mut best: Option<(ActiveCycleKey, usize, usize, usize)> = None;
        for (&ow, b) in &self.active_owners {
            let key = ActiveCycleKey::Owner(ow);
            if key != self_key
                && b.entry_frame_id < self_entry_id
                && b.current_wave > 0
                && b.current_is_growing
                && best.is_none_or(|(_, best_id, _, _)| b.entry_frame_id < best_id)
            {
                best = Some((
                    key,
                    b.entry_frame_id,
                    b.current_wave_frame_id,
                    b.subtree_growing_reentries,
                ));
            }
        }
        for (&imp, b) in &self.active_impls {
            let key = ActiveCycleKey::Impl(imp);
            if key != self_key
                && b.entry_frame_id < self_entry_id
                && b.current_wave > 0
                && b.current_is_growing
                && best.is_none_or(|(_, best_id, _, _)| b.entry_frame_id < best_id)
            {
                best = Some((
                    key,
                    b.entry_frame_id,
                    b.current_wave_frame_id,
                    b.subtree_growing_reentries,
                ));
            }
        }
        best
    }

    #[inline]
    fn charge_outer_subtree(&mut self, key: ActiveCycleKey) {
        match key {
            ActiveCycleKey::Owner(ow) => {
                if let Some(b) = self.active_owners.get_mut(&ow) {
                    b.subtree_growing_reentries += 1;
                }
            }
            ActiveCycleKey::Impl(imp) => {
                if let Some(b) = self.active_impls.get_mut(&imp) {
                    b.subtree_growing_reentries += 1;
                }
            }
        }
    }

    /// Returns the minimum `entry_frame_id` of any active owner or impl currently in a
    /// re-entry wave (`current_wave > 0`), matching `lib.rs:5446-5461`.
    fn active_reentry_cap_id(&self) -> Option<usize> {
        let mut min_id: Option<usize> = None;
        for b in self.active_owners.values() {
            if b.current_wave > 0 {
                min_id = Some(min_id.map_or(b.entry_frame_id, |m| m.min(b.entry_frame_id)));
            }
        }
        for b in self.active_impls.values() {
            if b.current_wave > 0 {
                min_id = Some(min_id.map_or(b.entry_frame_id, |m| m.min(b.entry_frame_id)));
            }
        }
        min_id
    }
}

/// Zero-allocation fast impl target matcher for 0-param and common 1-param patterns,
/// falling back to `mink_types::subst::match_impl_target` for complex patterns.
fn match_impl_target_fast(
    types: &TypeArena,
    pattern_ty: TyId,
    concrete_ty: TyId,
    param_count: usize,
) -> Option<SmallArgs> {
    if param_count == 0 {
        return (pattern_ty == concrete_ty).then_some(SmallArgs::Empty);
    }
    if param_count == 1 {
        match types.kind(pattern_ty) {
            TyKind::Param(0, _) => return Some(SmallArgs::One(concrete_ty)),
            TyKind::Struct(sp, ap)
                if ap.len() == 1 && matches!(types.kind(ap[0]), TyKind::Param(0, _)) =>
            {
                return match types.kind(concrete_ty) {
                    TyKind::Struct(sc, ac) if sp == sc && ac.len() == 1 => {
                        Some(SmallArgs::One(ac[0]))
                    }
                    _ => None,
                };
            }
            TyKind::Enum(ep, ap)
                if ap.len() == 1 && matches!(types.kind(ap[0]), TyKind::Param(0, _)) =>
            {
                return match types.kind(concrete_ty) {
                    TyKind::Enum(ec, ac) if ep == ec && ac.len() == 1 => {
                        Some(SmallArgs::One(ac[0]))
                    }
                    _ => None,
                };
            }
            TyKind::Newtype(np, ap)
                if ap.len() == 1 && matches!(types.kind(ap[0]), TyKind::Param(0, _)) =>
            {
                return match types.kind(concrete_ty) {
                    TyKind::Newtype(nc, ac) if np == nc && ac.len() == 1 => {
                        Some(SmallArgs::One(ac[0]))
                    }
                    _ => None,
                };
            }
            TyKind::Ptr(p) if matches!(types.kind(*p), TyKind::Param(0, _)) => {
                return match types.kind(concrete_ty) {
                    TyKind::Ptr(c) => Some(SmallArgs::One(*c)),
                    _ => None,
                };
            }
            TyKind::Slice(p) if matches!(types.kind(*p), TyKind::Param(0, _)) => {
                return match types.kind(concrete_ty) {
                    TyKind::Slice(c) => Some(SmallArgs::One(*c)),
                    _ => None,
                };
            }
            TyKind::Chan(p) if matches!(types.kind(*p), TyKind::Param(0, _)) => {
                return match types.kind(concrete_ty) {
                    TyKind::Chan(c) => Some(SmallArgs::One(*c)),
                    _ => None,
                };
            }
            TyKind::Option(p) if matches!(types.kind(*p), TyKind::Param(0, _)) => {
                return match types.kind(concrete_ty) {
                    TyKind::Option(c) => Some(SmallArgs::One(*c)),
                    _ => None,
                };
            }
            TyKind::Array(p, lp) if matches!(types.kind(*p), TyKind::Param(0, _)) => {
                return match types.kind(concrete_ty) {
                    TyKind::Array(c, lc) if lp == lc => Some(SmallArgs::One(*c)),
                    _ => None,
                };
            }
            _ => {}
        }
    }
    mink_types::subst::match_impl_target(types, pattern_ty, concrete_ty, param_count)
        .map(SmallArgs::from_vec)
}

/// Stack-inline 16-entry map that spills lazily to a reusable dense epoch-indexed `Vec`
/// when a type DAG has more than 16 distinct nodes — zero heap allocation & zero SipHash.
struct SmallTyMap<'a> {
    inline: [(TyId, TyId); 16],
    inline_len: usize,
    overflow: &'a mut Vec<(u32, TyId)>,
    overflow_epoch: &'a mut u32,
    epoch: u32,
    use_overflow: bool,
}

impl<'a> SmallTyMap<'a> {
    #[inline]
    fn new(overflow: &'a mut Vec<(u32, TyId)>, overflow_epoch: &'a mut u32) -> Self {
        Self {
            inline: [(TyId::UNIT, TyId::UNIT); 16],
            inline_len: 0,
            overflow,
            overflow_epoch,
            epoch: 0,
            use_overflow: false,
        }
    }

    #[inline]
    fn get(&self, key: TyId) -> Option<TyId> {
        if self.use_overflow {
            self.overflow
                .get(key.index())
                .copied()
                .and_then(|(ep, v)| (ep == self.epoch).then_some(v))
        } else {
            for &(k, v) in &self.inline[..self.inline_len] {
                if k == key {
                    return Some(v);
                }
            }
            None
        }
    }

    #[inline]
    fn insert(&mut self, key: TyId, val: TyId) {
        if self.use_overflow {
            let idx = key.index();
            ensure_vec_slot(self.overflow, idx, (0, TyId::UNIT));
            self.overflow[idx] = (self.epoch, val);
            return;
        }
        for slot in &mut self.inline[..self.inline_len] {
            if slot.0 == key {
                slot.1 = val;
                return;
            }
        }
        if self.inline_len < self.inline.len() {
            self.inline[self.inline_len] = (key, val);
            self.inline_len += 1;
        } else {
            *self.overflow_epoch = self.overflow_epoch.wrapping_add(1);
            if *self.overflow_epoch == 0 {
                self.overflow.clear();
                *self.overflow_epoch = 1;
            }
            self.epoch = *self.overflow_epoch;
            self.use_overflow = true;
            for &(k, v) in &self.inline[..self.inline_len] {
                let idx = k.index();
                ensure_vec_slot(self.overflow, idx, (0, TyId::UNIT));
                self.overflow[idx] = (self.epoch, v);
            }
            let idx = key.index();
            ensure_vec_slot(self.overflow, idx, (0, TyId::UNIT));
            self.overflow[idx] = (self.epoch, val);
        }
    }
}

/// Iterative post-order DAG-memoized type-parameter substitution for raw syntactic types
/// known to contain no `TyKind::Assoc` ($O(1)$ Rust stack, $O(|V|)$ DAG, zero SipHash).
fn subst_ty_no_assoc(
    types: &mut TypeArena,
    root: TyId,
    args: &[TyId],
    stack: &mut Vec<TyWalkStep>,
    overflow: &mut Vec<(u32, TyId)>,
    overflow_epoch: &mut u32,
) -> TyId {
    if args.is_empty() {
        return root;
    }
    match types.kind(root) {
        TyKind::Param(idx, _) => return args.get(*idx as usize).copied().unwrap_or(root),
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
        | TyKind::IntVar(_)
        | TyKind::FloatVar(_)
        | TyKind::TypeVar(_)
        | TyKind::Error => return root,
        TyKind::Struct(_, sargs)
        | TyKind::Enum(_, sargs)
        | TyKind::Newtype(_, sargs)
        | TyKind::Tuple(sargs)
            if sargs.is_empty() =>
        {
            return root;
        }
        _ => {}
    }

    let mut memo = SmallTyMap::new(overflow, overflow_epoch);
    stack.clear();
    stack.push(TyWalkStep::Enter(root));

    while let Some(step) = stack.pop() {
        match step {
            TyWalkStep::Enter(ty) => {
                if memo.get(ty).is_some() {
                    continue;
                }
                match types.kind(ty) {
                    TyKind::Param(idx, _) => {
                        memo.insert(ty, args.get(*idx as usize).copied().unwrap_or(ty));
                    }
                    TyKind::Ptr(i)
                    | TyKind::Slice(i)
                    | TyKind::Array(i, _)
                    | TyKind::Chan(i)
                    | TyKind::Option(i) => {
                        stack.push(TyWalkStep::Exit(ty));
                        if memo.get(*i).is_none() {
                            stack.push(TyWalkStep::Enter(*i));
                        }
                    }
                    TyKind::Map(k, v) | TyKind::Result(k, v) => {
                        stack.push(TyWalkStep::Exit(ty));
                        if memo.get(*v).is_none() {
                            stack.push(TyWalkStep::Enter(*v));
                        }
                        if memo.get(*k).is_none() {
                            stack.push(TyWalkStep::Enter(*k));
                        }
                    }
                    TyKind::Tuple(elems) => {
                        if elems.is_empty() {
                            memo.insert(ty, ty);
                        } else {
                            stack.push(TyWalkStep::Exit(ty));
                            for &e in elems.iter().rev() {
                                if memo.get(e).is_none() {
                                    stack.push(TyWalkStep::Enter(e));
                                }
                            }
                        }
                    }
                    TyKind::Struct(_, sargs)
                    | TyKind::Enum(_, sargs)
                    | TyKind::Newtype(_, sargs) => {
                        if sargs.is_empty() {
                            memo.insert(ty, ty);
                        } else {
                            stack.push(TyWalkStep::Exit(ty));
                            for &a in sargs.iter().rev() {
                                if memo.get(a).is_none() {
                                    stack.push(TyWalkStep::Enter(a));
                                }
                            }
                        }
                    }
                    TyKind::Func { params, ret, .. } => {
                        stack.push(TyWalkStep::Exit(ty));
                        if memo.get(*ret).is_none() {
                            stack.push(TyWalkStep::Enter(*ret));
                        }
                        for &p in params.iter().rev() {
                            if memo.get(p).is_none() {
                                stack.push(TyWalkStep::Enter(p));
                            }
                        }
                    }
                    _ => {
                        memo.insert(ty, ty);
                    }
                }
            }
            TyWalkStep::Exit(ty) => {
                let new_ty = match types.kind(ty) {
                    TyKind::Ptr(i) => {
                        let i = *i;
                        let ni = memo.get(i).unwrap_or(i);
                        if ni == i { ty } else { types.ptr(ni) }
                    }
                    TyKind::Slice(i) => {
                        let i = *i;
                        let ni = memo.get(i).unwrap_or(i);
                        if ni == i { ty } else { types.slice_ty(ni) }
                    }
                    TyKind::Array(i, n) => {
                        let (i, n) = (*i, *n);
                        let ni = memo.get(i).unwrap_or(i);
                        if ni == i { ty } else { types.array_ty(ni, n) }
                    }
                    TyKind::Chan(i) => {
                        let i = *i;
                        let ni = memo.get(i).unwrap_or(i);
                        if ni == i { ty } else { types.chan_ty(ni) }
                    }
                    TyKind::Option(i) => {
                        let i = *i;
                        let ni = memo.get(i).unwrap_or(i);
                        if ni == i { ty } else { types.option_ty(ni) }
                    }
                    TyKind::Map(k, v) => {
                        let (k, v) = (*k, *v);
                        let nk = memo.get(k).unwrap_or(k);
                        let nv = memo.get(v).unwrap_or(v);
                        if nk == k && nv == v {
                            ty
                        } else {
                            types.map_ty(nk, nv)
                        }
                    }
                    TyKind::Result(ok, err) => {
                        let (ok, err) = (*ok, *err);
                        let nok = memo.get(ok).unwrap_or(ok);
                        let nerr = memo.get(err).unwrap_or(err);
                        if nok == ok && nerr == err {
                            ty
                        } else {
                            types.result_ty(nok, nerr)
                        }
                    }
                    TyKind::Tuple(elems) => {
                        if elems.iter().all(|&e| memo.get(e).unwrap_or(e) == e) {
                            ty
                        } else {
                            let next: Vec<TyId> =
                                elems.iter().map(|&e| memo.get(e).unwrap_or(e)).collect();
                            types.tuple(next)
                        }
                    }
                    TyKind::Struct(sid, sargs) => {
                        let sid = *sid;
                        if sargs.iter().all(|&a| memo.get(a).unwrap_or(a) == a) {
                            ty
                        } else {
                            let next: Vec<TyId> =
                                sargs.iter().map(|&a| memo.get(a).unwrap_or(a)).collect();
                            types.struct_ty(sid, next)
                        }
                    }
                    TyKind::Enum(eid, eargs) => {
                        let eid = *eid;
                        if eargs.iter().all(|&a| memo.get(a).unwrap_or(a) == a) {
                            ty
                        } else {
                            let next: Vec<TyId> =
                                eargs.iter().map(|&a| memo.get(a).unwrap_or(a)).collect();
                            types.enum_ty(eid, next)
                        }
                    }
                    TyKind::Newtype(nid, nargs) => {
                        let nid = *nid;
                        if nargs.iter().all(|&a| memo.get(a).unwrap_or(a) == a) {
                            ty
                        } else {
                            let next: Vec<TyId> =
                                nargs.iter().map(|&a| memo.get(a).unwrap_or(a)).collect();
                            types.newtype_ty(nid, next)
                        }
                    }
                    TyKind::Func {
                        params,
                        ret,
                        variadic,
                    } => {
                        let (ret, variadic) = (*ret, *variadic);
                        let nret = memo.get(ret).unwrap_or(ret);
                        if nret == ret && params.iter().all(|&p| memo.get(p).unwrap_or(p) == p) {
                            ty
                        } else {
                            let next: Vec<TyId> =
                                params.iter().map(|&p| memo.get(p).unwrap_or(p)).collect();
                            types.func_ty_variadic(next, nret, variadic)
                        }
                    }
                    _ => ty,
                };
                memo.insert(ty, new_ty);
            }
        }
    }

    memo.get(root).unwrap_or(root)
}

#[inline]
fn pred_get(memo: &[u8], ty: TyId, known_bit: u8, val_bit: u8) -> Option<bool> {
    let f = memo.get(ty.index()).copied().unwrap_or(0);
    ((f & known_bit) != 0).then_some((f & val_bit) != 0)
}

#[inline]
fn pred_set(memo: &mut Vec<u8>, ty: TyId, known_bit: u8, val_bit: u8, val: bool) {
    let idx = ty.index();
    ensure_vec_slot(memo, idx, 0);
    if val {
        memo[idx] |= known_bit | val_bit;
    } else {
        memo[idx] = (memo[idx] | known_bit) & !val_bit;
    }
}

/// Dense `Vec<u8>` iterative DAG-memoized concreteness predicate (zero SipHash, zero alloc
/// fast path on cached/1-level types, $O(1)$ Rust stack).
fn ty_is_concrete_vec(
    types: &TypeArena,
    root: TyId,
    memo: &mut Vec<u8>,
    stack: &mut Vec<TyWalkStep>,
) -> bool {
    if let Some(v) = pred_get(memo, root, PRED_CONCRETE_KNOWN, PRED_CONCRETE_VAL) {
        return v;
    }
    match types.kind(root) {
        TyKind::Param(_, _)
        | TyKind::Assoc { .. }
        | TyKind::TypeVar(_)
        | TyKind::IntVar(_)
        | TyKind::FloatVar(_)
        | TyKind::Error => {
            pred_set(memo, root, PRED_CONCRETE_KNOWN, PRED_CONCRETE_VAL, false);
            return false;
        }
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
        | TyKind::Interface(_) => {
            pred_set(memo, root, PRED_CONCRETE_KNOWN, PRED_CONCRETE_VAL, true);
            return true;
        }
        TyKind::Ptr(i)
        | TyKind::Slice(i)
        | TyKind::Array(i, _)
        | TyKind::Chan(i)
        | TyKind::Option(i) => {
            if let Some(v) = pred_get(memo, *i, PRED_CONCRETE_KNOWN, PRED_CONCRETE_VAL) {
                pred_set(memo, root, PRED_CONCRETE_KNOWN, PRED_CONCRETE_VAL, v);
                return v;
            }
        }
        TyKind::Map(k, v) | TyKind::Result(k, v) => match (
            pred_get(memo, *k, PRED_CONCRETE_KNOWN, PRED_CONCRETE_VAL),
            pred_get(memo, *v, PRED_CONCRETE_KNOWN, PRED_CONCRETE_VAL),
        ) {
            (Some(false), _) | (_, Some(false)) => {
                pred_set(memo, root, PRED_CONCRETE_KNOWN, PRED_CONCRETE_VAL, false);
                return false;
            }
            (Some(true), Some(true)) => {
                pred_set(memo, root, PRED_CONCRETE_KNOWN, PRED_CONCRETE_VAL, true);
                return true;
            }
            _ => {}
        },
        TyKind::Struct(_, args)
        | TyKind::Enum(_, args)
        | TyKind::Newtype(_, args)
        | TyKind::Tuple(args) => {
            if args.is_empty() {
                pred_set(memo, root, PRED_CONCRETE_KNOWN, PRED_CONCRETE_VAL, true);
                return true;
            }
            let mut all_cached = true;
            for &a in args {
                match pred_get(memo, a, PRED_CONCRETE_KNOWN, PRED_CONCRETE_VAL) {
                    Some(false) => {
                        pred_set(memo, root, PRED_CONCRETE_KNOWN, PRED_CONCRETE_VAL, false);
                        return false;
                    }
                    Some(true) => {}
                    None => all_cached = false,
                }
            }
            if all_cached {
                pred_set(memo, root, PRED_CONCRETE_KNOWN, PRED_CONCRETE_VAL, true);
                return true;
            }
        }
        TyKind::Func { params, ret, .. } => {
            let mut all_cached = true;
            match pred_get(memo, *ret, PRED_CONCRETE_KNOWN, PRED_CONCRETE_VAL) {
                Some(false) => {
                    pred_set(memo, root, PRED_CONCRETE_KNOWN, PRED_CONCRETE_VAL, false);
                    return false;
                }
                Some(true) => {}
                None => all_cached = false,
            }
            for &p in params {
                match pred_get(memo, p, PRED_CONCRETE_KNOWN, PRED_CONCRETE_VAL) {
                    Some(false) => {
                        pred_set(memo, root, PRED_CONCRETE_KNOWN, PRED_CONCRETE_VAL, false);
                        return false;
                    }
                    Some(true) => {}
                    None => all_cached = false,
                }
            }
            if all_cached {
                pred_set(memo, root, PRED_CONCRETE_KNOWN, PRED_CONCRETE_VAL, true);
                return true;
            }
        }
    }

    stack.clear();
    stack.push(TyWalkStep::Enter(root));
    while let Some(step) = stack.pop() {
        match step {
            TyWalkStep::Enter(ty) => {
                if pred_get(memo, ty, PRED_CONCRETE_KNOWN, PRED_CONCRETE_VAL).is_some() {
                    continue;
                }
                match types.kind(ty) {
                    TyKind::Param(_, _)
                    | TyKind::Assoc { .. }
                    | TyKind::TypeVar(_)
                    | TyKind::IntVar(_)
                    | TyKind::FloatVar(_)
                    | TyKind::Error => {
                        pred_set(memo, ty, PRED_CONCRETE_KNOWN, PRED_CONCRETE_VAL, false);
                    }
                    TyKind::Ptr(i)
                    | TyKind::Slice(i)
                    | TyKind::Array(i, _)
                    | TyKind::Chan(i)
                    | TyKind::Option(i) => {
                        stack.push(TyWalkStep::Exit(ty));
                        if pred_get(memo, *i, PRED_CONCRETE_KNOWN, PRED_CONCRETE_VAL).is_none() {
                            stack.push(TyWalkStep::Enter(*i));
                        }
                    }
                    TyKind::Map(k, v) | TyKind::Result(k, v) => {
                        stack.push(TyWalkStep::Exit(ty));
                        if pred_get(memo, *v, PRED_CONCRETE_KNOWN, PRED_CONCRETE_VAL).is_none() {
                            stack.push(TyWalkStep::Enter(*v));
                        }
                        if pred_get(memo, *k, PRED_CONCRETE_KNOWN, PRED_CONCRETE_VAL).is_none() {
                            stack.push(TyWalkStep::Enter(*k));
                        }
                    }
                    TyKind::Struct(_, args)
                    | TyKind::Enum(_, args)
                    | TyKind::Newtype(_, args)
                    | TyKind::Tuple(args) => {
                        if args.is_empty() {
                            pred_set(memo, ty, PRED_CONCRETE_KNOWN, PRED_CONCRETE_VAL, true);
                        } else {
                            stack.push(TyWalkStep::Exit(ty));
                            for &a in args.iter().rev() {
                                if pred_get(memo, a, PRED_CONCRETE_KNOWN, PRED_CONCRETE_VAL)
                                    .is_none()
                                {
                                    stack.push(TyWalkStep::Enter(a));
                                }
                            }
                        }
                    }
                    TyKind::Func { params, ret, .. } => {
                        stack.push(TyWalkStep::Exit(ty));
                        if pred_get(memo, *ret, PRED_CONCRETE_KNOWN, PRED_CONCRETE_VAL).is_none() {
                            stack.push(TyWalkStep::Enter(*ret));
                        }
                        for &p in params.iter().rev() {
                            if pred_get(memo, p, PRED_CONCRETE_KNOWN, PRED_CONCRETE_VAL).is_none() {
                                stack.push(TyWalkStep::Enter(p));
                            }
                        }
                    }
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
                    | TyKind::Interface(_) => {
                        pred_set(memo, ty, PRED_CONCRETE_KNOWN, PRED_CONCRETE_VAL, true);
                    }
                }
            }
            TyWalkStep::Exit(ty) => {
                let concrete = match types.kind(ty) {
                    TyKind::Ptr(i)
                    | TyKind::Slice(i)
                    | TyKind::Array(i, _)
                    | TyKind::Chan(i)
                    | TyKind::Option(i) => {
                        pred_get(memo, *i, PRED_CONCRETE_KNOWN, PRED_CONCRETE_VAL).unwrap_or(true)
                    }
                    TyKind::Map(k, v) | TyKind::Result(k, v) => {
                        pred_get(memo, *k, PRED_CONCRETE_KNOWN, PRED_CONCRETE_VAL).unwrap_or(true)
                            && pred_get(memo, *v, PRED_CONCRETE_KNOWN, PRED_CONCRETE_VAL)
                                .unwrap_or(true)
                    }
                    TyKind::Struct(_, args)
                    | TyKind::Enum(_, args)
                    | TyKind::Newtype(_, args)
                    | TyKind::Tuple(args) => args.iter().all(|&a| {
                        pred_get(memo, a, PRED_CONCRETE_KNOWN, PRED_CONCRETE_VAL).unwrap_or(true)
                    }),
                    TyKind::Func { params, ret, .. } => {
                        pred_get(memo, *ret, PRED_CONCRETE_KNOWN, PRED_CONCRETE_VAL).unwrap_or(true)
                            && params.iter().all(|&p| {
                                pred_get(memo, p, PRED_CONCRETE_KNOWN, PRED_CONCRETE_VAL)
                                    .unwrap_or(true)
                            })
                    }
                    _ => true,
                };
                pred_set(memo, ty, PRED_CONCRETE_KNOWN, PRED_CONCRETE_VAL, concrete);
            }
        }
    }
    pred_get(memo, root, PRED_CONCRETE_KNOWN, PRED_CONCRETE_VAL).unwrap_or(true)
}

fn ty_contains_error_vec(
    types: &TypeArena,
    root: TyId,
    memo: &mut Vec<u8>,
    stack: &mut Vec<TyWalkStep>,
) -> bool {
    if let Some(v) = pred_get(memo, root, PRED_ERROR_KNOWN, PRED_ERROR_VAL) {
        return v;
    }
    match types.kind(root) {
        TyKind::Error => {
            pred_set(memo, root, PRED_ERROR_KNOWN, PRED_ERROR_VAL, true);
            return true;
        }
        TyKind::Ptr(i)
        | TyKind::Slice(i)
        | TyKind::Array(i, _)
        | TyKind::Chan(i)
        | TyKind::Option(i)
        | TyKind::Assoc { base: i, .. } => {
            if let Some(v) = pred_get(memo, *i, PRED_ERROR_KNOWN, PRED_ERROR_VAL) {
                pred_set(memo, root, PRED_ERROR_KNOWN, PRED_ERROR_VAL, v);
                return v;
            }
        }
        TyKind::Map(k, v) | TyKind::Result(k, v) => match (
            pred_get(memo, *k, PRED_ERROR_KNOWN, PRED_ERROR_VAL),
            pred_get(memo, *v, PRED_ERROR_KNOWN, PRED_ERROR_VAL),
        ) {
            (Some(true), _) | (_, Some(true)) => {
                pred_set(memo, root, PRED_ERROR_KNOWN, PRED_ERROR_VAL, true);
                return true;
            }
            (Some(false), Some(false)) => {
                pred_set(memo, root, PRED_ERROR_KNOWN, PRED_ERROR_VAL, false);
                return false;
            }
            _ => {}
        },
        TyKind::Tuple(args)
        | TyKind::Struct(_, args)
        | TyKind::Enum(_, args)
        | TyKind::Newtype(_, args) => {
            if args.is_empty() {
                pred_set(memo, root, PRED_ERROR_KNOWN, PRED_ERROR_VAL, false);
                return false;
            }
            let mut all_cached = true;
            for &a in args {
                match pred_get(memo, a, PRED_ERROR_KNOWN, PRED_ERROR_VAL) {
                    Some(true) => {
                        pred_set(memo, root, PRED_ERROR_KNOWN, PRED_ERROR_VAL, true);
                        return true;
                    }
                    Some(false) => {}
                    None => all_cached = false,
                }
            }
            if all_cached {
                pred_set(memo, root, PRED_ERROR_KNOWN, PRED_ERROR_VAL, false);
                return false;
            }
        }
        TyKind::Func { params, ret, .. } => {
            let mut all_cached = true;
            match pred_get(memo, *ret, PRED_ERROR_KNOWN, PRED_ERROR_VAL) {
                Some(true) => {
                    pred_set(memo, root, PRED_ERROR_KNOWN, PRED_ERROR_VAL, true);
                    return true;
                }
                Some(false) => {}
                None => all_cached = false,
            }
            for &p in params {
                match pred_get(memo, p, PRED_ERROR_KNOWN, PRED_ERROR_VAL) {
                    Some(true) => {
                        pred_set(memo, root, PRED_ERROR_KNOWN, PRED_ERROR_VAL, true);
                        return true;
                    }
                    Some(false) => {}
                    None => all_cached = false,
                }
            }
            if all_cached {
                pred_set(memo, root, PRED_ERROR_KNOWN, PRED_ERROR_VAL, false);
                return false;
            }
        }
        _ => {
            pred_set(memo, root, PRED_ERROR_KNOWN, PRED_ERROR_VAL, false);
            return false;
        }
    }

    stack.clear();
    stack.push(TyWalkStep::Enter(root));
    while let Some(step) = stack.pop() {
        match step {
            TyWalkStep::Enter(ty) => {
                if pred_get(memo, ty, PRED_ERROR_KNOWN, PRED_ERROR_VAL).is_some() {
                    continue;
                }
                match types.kind(ty) {
                    TyKind::Error => {
                        pred_set(memo, ty, PRED_ERROR_KNOWN, PRED_ERROR_VAL, true);
                    }
                    TyKind::Ptr(i)
                    | TyKind::Slice(i)
                    | TyKind::Array(i, _)
                    | TyKind::Chan(i)
                    | TyKind::Option(i)
                    | TyKind::Assoc { base: i, .. } => {
                        stack.push(TyWalkStep::Exit(ty));
                        if pred_get(memo, *i, PRED_ERROR_KNOWN, PRED_ERROR_VAL).is_none() {
                            stack.push(TyWalkStep::Enter(*i));
                        }
                    }
                    TyKind::Map(k, v) | TyKind::Result(k, v) => {
                        stack.push(TyWalkStep::Exit(ty));
                        if pred_get(memo, *v, PRED_ERROR_KNOWN, PRED_ERROR_VAL).is_none() {
                            stack.push(TyWalkStep::Enter(*v));
                        }
                        if pred_get(memo, *k, PRED_ERROR_KNOWN, PRED_ERROR_VAL).is_none() {
                            stack.push(TyWalkStep::Enter(*k));
                        }
                    }
                    TyKind::Tuple(args)
                    | TyKind::Struct(_, args)
                    | TyKind::Enum(_, args)
                    | TyKind::Newtype(_, args) => {
                        if args.is_empty() {
                            pred_set(memo, ty, PRED_ERROR_KNOWN, PRED_ERROR_VAL, false);
                        } else {
                            stack.push(TyWalkStep::Exit(ty));
                            for &a in args.iter().rev() {
                                if pred_get(memo, a, PRED_ERROR_KNOWN, PRED_ERROR_VAL).is_none() {
                                    stack.push(TyWalkStep::Enter(a));
                                }
                            }
                        }
                    }
                    TyKind::Func { params, ret, .. } => {
                        stack.push(TyWalkStep::Exit(ty));
                        if pred_get(memo, *ret, PRED_ERROR_KNOWN, PRED_ERROR_VAL).is_none() {
                            stack.push(TyWalkStep::Enter(*ret));
                        }
                        for &p in params.iter().rev() {
                            if pred_get(memo, p, PRED_ERROR_KNOWN, PRED_ERROR_VAL).is_none() {
                                stack.push(TyWalkStep::Enter(p));
                            }
                        }
                    }
                    _ => {
                        pred_set(memo, ty, PRED_ERROR_KNOWN, PRED_ERROR_VAL, false);
                    }
                }
            }
            TyWalkStep::Exit(ty) => {
                let has_err = match types.kind(ty) {
                    TyKind::Error => true,
                    TyKind::Ptr(i)
                    | TyKind::Slice(i)
                    | TyKind::Array(i, _)
                    | TyKind::Chan(i)
                    | TyKind::Option(i)
                    | TyKind::Assoc { base: i, .. } => {
                        pred_get(memo, *i, PRED_ERROR_KNOWN, PRED_ERROR_VAL).unwrap_or(false)
                    }
                    TyKind::Map(k, v) | TyKind::Result(k, v) => {
                        pred_get(memo, *k, PRED_ERROR_KNOWN, PRED_ERROR_VAL).unwrap_or(false)
                            || pred_get(memo, *v, PRED_ERROR_KNOWN, PRED_ERROR_VAL).unwrap_or(false)
                    }
                    TyKind::Tuple(args)
                    | TyKind::Struct(_, args)
                    | TyKind::Enum(_, args)
                    | TyKind::Newtype(_, args) => args.iter().any(|&a| {
                        pred_get(memo, a, PRED_ERROR_KNOWN, PRED_ERROR_VAL).unwrap_or(false)
                    }),
                    TyKind::Func { params, ret, .. } => {
                        pred_get(memo, *ret, PRED_ERROR_KNOWN, PRED_ERROR_VAL).unwrap_or(false)
                            || params.iter().any(|&p| {
                                pred_get(memo, p, PRED_ERROR_KNOWN, PRED_ERROR_VAL).unwrap_or(false)
                            })
                    }
                    _ => false,
                };
                pred_set(memo, ty, PRED_ERROR_KNOWN, PRED_ERROR_VAL, has_err);
            }
        }
    }
    pred_get(memo, root, PRED_ERROR_KNOWN, PRED_ERROR_VAL).unwrap_or(false)
}

fn ty_contains_any_assoc_vec(
    types: &TypeArena,
    root: TyId,
    memo: &mut Vec<u8>,
    stack: &mut Vec<TyWalkStep>,
) -> bool {
    if let Some(v) = pred_get(memo, root, PRED_ASSOC_KNOWN, PRED_ASSOC_VAL) {
        return v;
    }
    match types.kind(root) {
        TyKind::Assoc { .. } => {
            pred_set(memo, root, PRED_ASSOC_KNOWN, PRED_ASSOC_VAL, true);
            return true;
        }
        TyKind::Ptr(i)
        | TyKind::Slice(i)
        | TyKind::Array(i, _)
        | TyKind::Chan(i)
        | TyKind::Option(i) => {
            if let Some(v) = pred_get(memo, *i, PRED_ASSOC_KNOWN, PRED_ASSOC_VAL) {
                pred_set(memo, root, PRED_ASSOC_KNOWN, PRED_ASSOC_VAL, v);
                return v;
            }
        }
        TyKind::Map(k, v) | TyKind::Result(k, v) => match (
            pred_get(memo, *k, PRED_ASSOC_KNOWN, PRED_ASSOC_VAL),
            pred_get(memo, *v, PRED_ASSOC_KNOWN, PRED_ASSOC_VAL),
        ) {
            (Some(true), _) | (_, Some(true)) => {
                pred_set(memo, root, PRED_ASSOC_KNOWN, PRED_ASSOC_VAL, true);
                return true;
            }
            (Some(false), Some(false)) => {
                pred_set(memo, root, PRED_ASSOC_KNOWN, PRED_ASSOC_VAL, false);
                return false;
            }
            _ => {}
        },
        TyKind::Tuple(args)
        | TyKind::Struct(_, args)
        | TyKind::Enum(_, args)
        | TyKind::Newtype(_, args) => {
            if args.is_empty() {
                pred_set(memo, root, PRED_ASSOC_KNOWN, PRED_ASSOC_VAL, false);
                return false;
            }
            let mut all_cached = true;
            for &a in args {
                match pred_get(memo, a, PRED_ASSOC_KNOWN, PRED_ASSOC_VAL) {
                    Some(true) => {
                        pred_set(memo, root, PRED_ASSOC_KNOWN, PRED_ASSOC_VAL, true);
                        return true;
                    }
                    Some(false) => {}
                    None => all_cached = false,
                }
            }
            if all_cached {
                pred_set(memo, root, PRED_ASSOC_KNOWN, PRED_ASSOC_VAL, false);
                return false;
            }
        }
        TyKind::Func { params, ret, .. } => {
            let mut all_cached = true;
            match pred_get(memo, *ret, PRED_ASSOC_KNOWN, PRED_ASSOC_VAL) {
                Some(true) => {
                    pred_set(memo, root, PRED_ASSOC_KNOWN, PRED_ASSOC_VAL, true);
                    return true;
                }
                Some(false) => {}
                None => all_cached = false,
            }
            for &p in params {
                match pred_get(memo, p, PRED_ASSOC_KNOWN, PRED_ASSOC_VAL) {
                    Some(true) => {
                        pred_set(memo, root, PRED_ASSOC_KNOWN, PRED_ASSOC_VAL, true);
                        return true;
                    }
                    Some(false) => {}
                    None => all_cached = false,
                }
            }
            if all_cached {
                pred_set(memo, root, PRED_ASSOC_KNOWN, PRED_ASSOC_VAL, false);
                return false;
            }
        }
        _ => {
            pred_set(memo, root, PRED_ASSOC_KNOWN, PRED_ASSOC_VAL, false);
            return false;
        }
    }

    stack.clear();
    stack.push(TyWalkStep::Enter(root));
    while let Some(step) = stack.pop() {
        match step {
            TyWalkStep::Enter(ty) => {
                if pred_get(memo, ty, PRED_ASSOC_KNOWN, PRED_ASSOC_VAL).is_some() {
                    continue;
                }
                match types.kind(ty) {
                    TyKind::Assoc { .. } => {
                        pred_set(memo, ty, PRED_ASSOC_KNOWN, PRED_ASSOC_VAL, true);
                    }
                    TyKind::Ptr(i)
                    | TyKind::Slice(i)
                    | TyKind::Array(i, _)
                    | TyKind::Chan(i)
                    | TyKind::Option(i) => {
                        stack.push(TyWalkStep::Exit(ty));
                        if pred_get(memo, *i, PRED_ASSOC_KNOWN, PRED_ASSOC_VAL).is_none() {
                            stack.push(TyWalkStep::Enter(*i));
                        }
                    }
                    TyKind::Map(k, v) | TyKind::Result(k, v) => {
                        stack.push(TyWalkStep::Exit(ty));
                        if pred_get(memo, *v, PRED_ASSOC_KNOWN, PRED_ASSOC_VAL).is_none() {
                            stack.push(TyWalkStep::Enter(*v));
                        }
                        if pred_get(memo, *k, PRED_ASSOC_KNOWN, PRED_ASSOC_VAL).is_none() {
                            stack.push(TyWalkStep::Enter(*k));
                        }
                    }
                    TyKind::Tuple(args)
                    | TyKind::Struct(_, args)
                    | TyKind::Enum(_, args)
                    | TyKind::Newtype(_, args) => {
                        if args.is_empty() {
                            pred_set(memo, ty, PRED_ASSOC_KNOWN, PRED_ASSOC_VAL, false);
                        } else {
                            stack.push(TyWalkStep::Exit(ty));
                            for &a in args.iter().rev() {
                                if pred_get(memo, a, PRED_ASSOC_KNOWN, PRED_ASSOC_VAL).is_none() {
                                    stack.push(TyWalkStep::Enter(a));
                                }
                            }
                        }
                    }
                    TyKind::Func { params, ret, .. } => {
                        stack.push(TyWalkStep::Exit(ty));
                        if pred_get(memo, *ret, PRED_ASSOC_KNOWN, PRED_ASSOC_VAL).is_none() {
                            stack.push(TyWalkStep::Enter(*ret));
                        }
                        for &p in params.iter().rev() {
                            if pred_get(memo, p, PRED_ASSOC_KNOWN, PRED_ASSOC_VAL).is_none() {
                                stack.push(TyWalkStep::Enter(p));
                            }
                        }
                    }
                    _ => {
                        pred_set(memo, ty, PRED_ASSOC_KNOWN, PRED_ASSOC_VAL, false);
                    }
                }
            }
            TyWalkStep::Exit(ty) => {
                let has_assoc = match types.kind(ty) {
                    TyKind::Assoc { .. } => true,
                    TyKind::Ptr(i)
                    | TyKind::Slice(i)
                    | TyKind::Array(i, _)
                    | TyKind::Chan(i)
                    | TyKind::Option(i) => {
                        pred_get(memo, *i, PRED_ASSOC_KNOWN, PRED_ASSOC_VAL).unwrap_or(false)
                    }
                    TyKind::Map(k, v) | TyKind::Result(k, v) => {
                        pred_get(memo, *k, PRED_ASSOC_KNOWN, PRED_ASSOC_VAL).unwrap_or(false)
                            || pred_get(memo, *v, PRED_ASSOC_KNOWN, PRED_ASSOC_VAL).unwrap_or(false)
                    }
                    TyKind::Tuple(args)
                    | TyKind::Struct(_, args)
                    | TyKind::Enum(_, args)
                    | TyKind::Newtype(_, args) => args.iter().any(|&a| {
                        pred_get(memo, a, PRED_ASSOC_KNOWN, PRED_ASSOC_VAL).unwrap_or(false)
                    }),
                    TyKind::Func { params, ret, .. } => {
                        pred_get(memo, *ret, PRED_ASSOC_KNOWN, PRED_ASSOC_VAL).unwrap_or(false)
                            || params.iter().any(|&p| {
                                pred_get(memo, p, PRED_ASSOC_KNOWN, PRED_ASSOC_VAL).unwrap_or(false)
                            })
                    }
                    _ => false,
                };
                pred_set(memo, ty, PRED_ASSOC_KNOWN, PRED_ASSOC_VAL, has_assoc);
            }
        }
    }
    pred_get(memo, root, PRED_ASSOC_KNOWN, PRED_ASSOC_VAL).unwrap_or(false)
}

#[inline]
fn depth_get(memo: &[u32], ty: TyId) -> Option<u32> {
    memo.get(ty.index()).copied().filter(|&d| d != u32::MAX)
}

#[inline]
fn depth_set(memo: &mut Vec<u32>, ty: TyId, d: u32) {
    let idx = ty.index();
    ensure_vec_slot(memo, idx, u32::MAX);
    memo[idx] = d;
}

/// Dense `Vec<u32>` iterative structural nesting depth matching `crate::ty_depth_memo` 1-for-1
/// (zero SipHash, zero alloc 1-level fast path, $O(1)$ Rust stack).
fn ty_depth_vec(
    types: &TypeArena,
    root: TyId,
    memo: &mut Vec<u32>,
    stack: &mut Vec<TyWalkStep>,
) -> usize {
    if let Some(d) = depth_get(memo, root) {
        return d as usize;
    }
    match types.kind(root) {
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
            depth_set(memo, root, 0);
            return 0;
        }
        TyKind::Ptr(a)
        | TyKind::Slice(a)
        | TyKind::Array(a, _)
        | TyKind::Chan(a)
        | TyKind::Option(a)
        | TyKind::Assoc { base: a, .. } => {
            if let Some(da) = depth_get(memo, *a) {
                let d = da.saturating_add(1).min(u32::MAX - 1);
                depth_set(memo, root, d);
                return d as usize;
            }
        }
        TyKind::Map(a, b) | TyKind::Result(a, b) => {
            if let (Some(da), Some(db)) = (depth_get(memo, *a), depth_get(memo, *b)) {
                let d = da.max(db).saturating_add(1).min(u32::MAX - 1);
                depth_set(memo, root, d);
                return d as usize;
            }
        }
        TyKind::Struct(_, args)
        | TyKind::Enum(_, args)
        | TyKind::Newtype(_, args)
        | TyKind::Tuple(args) => {
            let mut max_c = 0u32;
            let mut all_cached = true;
            for &a in args {
                if let Some(da) = depth_get(memo, a) {
                    max_c = max_c.max(da);
                } else {
                    all_cached = false;
                    break;
                }
            }
            if all_cached {
                let d = max_c.saturating_add(1).min(u32::MAX - 1);
                depth_set(memo, root, d);
                return d as usize;
            }
        }
        TyKind::Func { params, ret, .. } => {
            if let Some(mut max_c) = depth_get(memo, *ret) {
                let mut all_cached = true;
                for &p in params {
                    if let Some(dp) = depth_get(memo, p) {
                        max_c = max_c.max(dp);
                    } else {
                        all_cached = false;
                        break;
                    }
                }
                if all_cached {
                    let d = max_c.saturating_add(1).min(u32::MAX - 1);
                    depth_set(memo, root, d);
                    return d as usize;
                }
            }
        }
    }

    stack.clear();
    stack.push(TyWalkStep::Enter(root));
    while let Some(step) = stack.pop() {
        match step {
            TyWalkStep::Enter(ty) => {
                if depth_get(memo, ty).is_some() {
                    continue;
                }
                match types.kind(ty) {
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
                        depth_set(memo, ty, 0);
                    }
                    TyKind::Ptr(a)
                    | TyKind::Slice(a)
                    | TyKind::Array(a, _)
                    | TyKind::Chan(a)
                    | TyKind::Option(a)
                    | TyKind::Assoc { base: a, .. } => {
                        stack.push(TyWalkStep::Exit(ty));
                        if depth_get(memo, *a).is_none() {
                            stack.push(TyWalkStep::Enter(*a));
                        }
                    }
                    TyKind::Map(a, b) | TyKind::Result(a, b) => {
                        stack.push(TyWalkStep::Exit(ty));
                        if depth_get(memo, *b).is_none() {
                            stack.push(TyWalkStep::Enter(*b));
                        }
                        if depth_get(memo, *a).is_none() {
                            stack.push(TyWalkStep::Enter(*a));
                        }
                    }
                    TyKind::Struct(_, args)
                    | TyKind::Enum(_, args)
                    | TyKind::Newtype(_, args)
                    | TyKind::Tuple(args) => {
                        stack.push(TyWalkStep::Exit(ty));
                        for &a in args.iter().rev() {
                            if depth_get(memo, a).is_none() {
                                stack.push(TyWalkStep::Enter(a));
                            }
                        }
                    }
                    TyKind::Func { params, ret, .. } => {
                        stack.push(TyWalkStep::Exit(ty));
                        if depth_get(memo, *ret).is_none() {
                            stack.push(TyWalkStep::Enter(*ret));
                        }
                        for &p in params.iter().rev() {
                            if depth_get(memo, p).is_none() {
                                stack.push(TyWalkStep::Enter(p));
                            }
                        }
                    }
                }
            }
            TyWalkStep::Exit(ty) => {
                let max_child = match types.kind(ty) {
                    TyKind::Ptr(a)
                    | TyKind::Slice(a)
                    | TyKind::Array(a, _)
                    | TyKind::Chan(a)
                    | TyKind::Option(a)
                    | TyKind::Assoc { base: a, .. } => depth_get(memo, *a).unwrap_or(0),
                    TyKind::Map(a, b) | TyKind::Result(a, b) => depth_get(memo, *a)
                        .unwrap_or(0)
                        .max(depth_get(memo, *b).unwrap_or(0)),
                    TyKind::Struct(_, args)
                    | TyKind::Enum(_, args)
                    | TyKind::Newtype(_, args)
                    | TyKind::Tuple(args) => args
                        .iter()
                        .map(|&a| depth_get(memo, a).unwrap_or(0))
                        .max()
                        .unwrap_or(0),
                    TyKind::Func { params, ret, .. } => {
                        let mut m = depth_get(memo, *ret).unwrap_or(0);
                        for &p in params {
                            m = m.max(depth_get(memo, p).unwrap_or(0));
                        }
                        m
                    }
                    _ => 0,
                };
                depth_set(memo, ty, max_child.saturating_add(1).min(u32::MAX - 1));
            }
        }
    }
    depth_get(memo, root).unwrap_or(0) as usize
}

pub(crate) fn ty_contains_error(types: &TypeArena, root: TyId) -> bool {
    let mut stack = vec![root];
    let mut seen = HashSet::new();
    while let Some(ty) = stack.pop() {
        if !seen.insert(ty) {
            continue;
        }
        match types.kind(ty) {
            TyKind::Error => return true,
            TyKind::Ptr(i)
            | TyKind::Slice(i)
            | TyKind::Array(i, _)
            | TyKind::Chan(i)
            | TyKind::Option(i)
            | TyKind::Assoc { base: i, .. } => stack.push(*i),
            TyKind::Map(k, v) | TyKind::Result(k, v) => {
                stack.push(*k);
                stack.push(*v);
            }
            TyKind::Tuple(args)
            | TyKind::Struct(_, args)
            | TyKind::Enum(_, args)
            | TyKind::Newtype(_, args) => stack.extend(args.iter().copied()),
            TyKind::Func { params, ret, .. } => {
                stack.extend(params.iter().copied());
                stack.push(*ret);
            }
            _ => {}
        }
    }
    false
}
