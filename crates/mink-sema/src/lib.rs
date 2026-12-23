pub mod body;
pub mod escape;
pub mod exhaust;
pub mod iface;

use std::collections::HashMap;

use mink_ast::{
    Ast, DeclId, DeclKind, IdxRange, PatternId, ReceiverKind, StmtId, TypeId, TypeKind,
    TypeParamId,
};
use mink_diagnostics::{Diagnostic, DiagnosticBag};
use mink_span::{Interner, Span, Symbol};

pub use mink_types::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Resolution {
    Local(LocalId),
    Func(FuncId),
    Struct(StructId),
    Enum(EnumId),
    Interface(InterfaceId),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FieldAccessInfo {
    pub struct_id: StructId,
    pub field_idx: u32,
    pub auto_deref_count: u8,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TupleIndexInfo {
    pub index: u32,
    pub auto_deref_count: u8,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReceiverMode {
    Static,
    PassDirect,
    AutoAddrOf,
    AutoDeref,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MethodDispatch {
    /// Direct call to a known concrete or generic function.
    Direct(FuncId),
    /// Static dispatch through a generic type parameter bound (`[T Ord]`).
    InterfaceBound {
        param_ty: TyId,
        interface: InterfaceId,
        method_idx: u32,
    },
    /// Dynamic dispatch through a 16-byte fat-pointer interface value (`s Shape`).
    Dynamic {
        interface: InterfaceId,
        method_idx: u32,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MethodCallInfo {
    pub dispatch: MethodDispatch,
    pub receiver_mode: ReceiverMode,
}

/// Recorded on any expression whose concrete value (or `*T` pointer) is coerced
/// into a dynamic interface fat pointer `(data_ptr, vtable_ptr)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InterfaceCoercion {
    pub interface: InterfaceId,
    pub concrete_ty: TyId,
    pub via_ptr: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EnumInitInfo {
    pub variant_idx: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TryInfo {
    pub is_option: bool,
}

#[derive(Debug, Clone)]
pub enum ResolvedPattern {
    Wildcard,
    Binding(LocalId),
    IntLit(i64),
    BoolLit(bool),
    Variant {
        variant_idx: u32,
        sub_patterns: Vec<PatternId>,
    },
}

#[derive(Debug, Clone)]
pub struct FuncSig {
    pub id: FuncId,
    pub decl: DeclId,
    pub link_name: String,
    pub name: Symbol,
    pub name_span: Span,
    pub type_params: Vec<TypeParamDef>,
    /// Number of leading entries in `type_params` inherited from an enclosing `impl[...]` block.
    pub impl_type_param_count: usize,
    pub owner_ty: Option<TyId>,
    pub impl_id: Option<ImplId>,
    pub receiver: ReceiverKind,
    pub params: Vec<(Symbol, TyId, Span)>,
    pub return_ty: TyId,
    pub return_span: Span,
    pub body: StmtId,
}

impl FuncSig {
    pub fn total_param_count(&self) -> usize {
        self.params.len() + usize::from(!matches!(self.receiver, ReceiverKind::None))
    }

    pub fn receiver_ty(&self, types: &mut TypeArena) -> Option<TyId> {
        let base = self.owner_ty?;
        match self.receiver {
            ReceiverKind::None => None,
            ReceiverKind::Value(_) => Some(base),
            ReceiverKind::Ptr(_) => Some(types.ptr(base)),
        }
    }
}

#[derive(Debug, Clone)]
pub struct LocalInfo {
    pub id: LocalId,
    pub name: Symbol,
    pub ty: TyId,
    pub span: Span,
    pub storage: Storage,
}

/// Dense Data-Oriented side-tables produced by semantic analysis and indexed
/// directly by AST IDs (`DeclId`, `StmtId`, `ExprId`, `PatternId`).
#[derive(Debug)]
pub struct TypedPackage {
    pub types: TypeArena,
    pub structs: Vec<StructDef>,
    pub enums: Vec<EnumDef>,
    pub interfaces: Vec<InterfaceDef>,
    pub impls: Vec<InterfaceImpl>,
    pub functions: Vec<FuncSig>,
    pub decl_to_func: Vec<Option<FuncId>>,
    pub func_locals: Vec<Vec<LocalInfo>>,
    pub expr_types: Vec<TyId>,
    pub expr_resolutions: Vec<Option<Resolution>>,
    pub expr_fields: Vec<Option<FieldAccessInfo>>,
    pub expr_tuple_indices: Vec<Option<TupleIndexInfo>>,
    pub expr_method_calls: Vec<Option<MethodCallInfo>>,
    pub expr_call_type_args: Vec<Vec<TyId>>,
    pub expr_interface_coercions: Vec<Option<InterfaceCoercion>>,
    pub expr_enum_inits: Vec<Option<EnumInitInfo>>,
    pub expr_try: Vec<Option<TryInfo>>,
    pub pattern_resolutions: Vec<Option<ResolvedPattern>>,
    pub stmt_locals: Vec<Option<LocalId>>,
}

/// Runs name resolution, local HM/bidirectional type checking, interface/impl verification,
/// cycle checks, match exhaustiveness checks, and escape analysis over a parsed [`Ast`].
pub fn check_package(
    ast: &Ast,
    interner: &mut Interner,
    diagnostics: &mut DiagnosticBag,
) -> TypedPackage {
    let self_sym = interner.intern("Self");
    let mut checker = PackageChecker {
        ast,
        interner,
        diagnostics,
        self_sym,
        types: TypeArena::new(),
        structs: Vec::new(),
        enums: Vec::new(),
        interfaces: Vec::new(),
        impls: Vec::new(),
        type_by_name: HashMap::new(),
        interface_by_name: HashMap::new(),
        inherent_methods: HashMap::new(),
        functions: Vec::new(),
        func_by_name: HashMap::new(),
        decl_to_func: vec![None; ast.decls.len()],
        func_locals: Vec::new(),
        expr_types: vec![TyId::ERROR; ast.exprs.len()],
        expr_resolutions: vec![None; ast.exprs.len()],
        expr_fields: vec![None; ast.exprs.len()],
        expr_tuple_indices: vec![None; ast.exprs.len()],
        expr_method_calls: vec![None; ast.exprs.len()],
        expr_call_type_args: vec![Vec::new(); ast.exprs.len()],
        expr_interface_coercions: vec![None; ast.exprs.len()],
        expr_enum_inits: vec![None; ast.exprs.len()],
        expr_try: vec![None; ast.exprs.len()],
        pattern_resolutions: vec![None; ast.patterns.len()],
        stmt_locals: vec![None; ast.stmts.len()],
    };
    checker.collect_types();
    checker.resolve_interfaces();
    checker.resolve_struct_fields();
    checker.resolve_enum_variants();
    mink_types::check_type_cycles(
        &checker.types,
        &checker.structs,
        &checker.enums,
        checker.interner,
        checker.diagnostics,
    );
    checker.collect_functions_and_impls();
    checker.check_bodies();

    let mut pkg = TypedPackage {
        types: checker.types,
        structs: checker.structs,
        enums: checker.enums,
        interfaces: checker.interfaces,
        impls: checker.impls,
        functions: checker.functions,
        decl_to_func: checker.decl_to_func,
        func_locals: checker.func_locals,
        expr_types: checker.expr_types,
        expr_resolutions: checker.expr_resolutions,
        expr_fields: checker.expr_fields,
        expr_tuple_indices: checker.expr_tuple_indices,
        expr_method_calls: checker.expr_method_calls,
        expr_call_type_args: checker.expr_call_type_args,
        expr_interface_coercions: checker.expr_interface_coercions,
        expr_enum_inits: checker.expr_enum_inits,
        expr_try: checker.expr_try,
        pattern_resolutions: checker.pattern_resolutions,
        stmt_locals: checker.stmt_locals,
    };

    if !checker.diagnostics.has_errors() {
        escape::analyze_escapes(ast, &mut pkg);
    }

    pkg
}

#[derive(Debug, Clone, Default)]
pub(crate) struct TypeScope {
    pub(crate) params: Vec<TypeParamDef>,
    pub(crate) self_ty: Option<TyId>,
    pub(crate) assoc_map: HashMap<Symbol, TyId>,
}

pub(crate) struct PackageChecker<'a> {
    pub(crate) ast: &'a Ast,
    pub(crate) interner: &'a Interner,
    pub(crate) diagnostics: &'a mut DiagnosticBag,
    pub(crate) self_sym: Symbol,
    pub(crate) types: TypeArena,
    pub(crate) structs: Vec<StructDef>,
    pub(crate) enums: Vec<EnumDef>,
    pub(crate) interfaces: Vec<InterfaceDef>,
    pub(crate) impls: Vec<InterfaceImpl>,
    pub(crate) type_by_name: HashMap<Symbol, OwnerType>,
    pub(crate) interface_by_name: HashMap<Symbol, InterfaceId>,
    pub(crate) inherent_methods: HashMap<(OwnerType, Symbol), FuncId>,
    pub(crate) functions: Vec<FuncSig>,
    pub(crate) func_by_name: HashMap<Symbol, FuncId>,
    pub(crate) decl_to_func: Vec<Option<FuncId>>,
    pub(crate) func_locals: Vec<Vec<LocalInfo>>,
    pub(crate) expr_types: Vec<TyId>,
    pub(crate) expr_resolutions: Vec<Option<Resolution>>,
    pub(crate) expr_fields: Vec<Option<FieldAccessInfo>>,
    pub(crate) expr_tuple_indices: Vec<Option<TupleIndexInfo>>,
    pub(crate) expr_method_calls: Vec<Option<MethodCallInfo>>,
    pub(crate) expr_call_type_args: Vec<Vec<TyId>>,
    pub(crate) expr_interface_coercions: Vec<Option<InterfaceCoercion>>,
    pub(crate) expr_enum_inits: Vec<Option<EnumInitInfo>>,
    pub(crate) expr_try: Vec<Option<TryInfo>>,
    pub(crate) pattern_resolutions: Vec<Option<ResolvedPattern>>,
    pub(crate) stmt_locals: Vec<Option<LocalId>>,
}

impl<'a> PackageChecker<'a> {
    pub(crate) fn owner_name(&self, owner: OwnerType) -> Symbol {
        match owner {
            OwnerType::Struct(sid) => self.structs[sid.index()].name,
            OwnerType::Enum(eid) => self.enums[eid.index()].name,
        }
    }

    fn type_name_span(&self, name: Symbol) -> Option<Span> {
        if let Some(&ow) = self.type_by_name.get(&name) {
            return Some(match ow {
                OwnerType::Struct(sid) => self.structs[sid.index()].name_span,
                OwnerType::Enum(eid) => self.enums[eid.index()].name_span,
            });
        }
        if let Some(&iid) = self.interface_by_name.get(&name) {
            return Some(self.interfaces[iid.index()].name_span);
        }
        None
    }

    fn collect_types(&mut self) {
        let top_level = self.ast.top_level.clone();
        for decl_id in top_level {
            match self.ast.decl_kind(decl_id) {
                DeclKind::Struct {
                    name, name_span, ..
                } => {
                    if let Some(prev_span) = self.type_name_span(name) {
                        let s = self.interner.resolve(name);
                        self.diagnostics.push(
                            Diagnostic::error(format!("duplicate type `{s}`"))
                                .with_code("E0221")
                                .with_label(name_span, format!("`{s}` redefined here"))
                                .with_secondary_label(prev_span, "previous definition here"),
                        );
                        continue;
                    }
                    let id = StructId(self.structs.len() as u32);
                    self.structs.push(StructDef {
                        id,
                        decl: decl_id,
                        name,
                        name_span,
                        type_params: Vec::new(),
                        fields: Vec::new(),
                    });
                    self.type_by_name.insert(name, OwnerType::Struct(id));
                }
                DeclKind::Enum {
                    name, name_span, ..
                } => {
                    if let Some(prev_span) = self.type_name_span(name) {
                        let s = self.interner.resolve(name);
                        self.diagnostics.push(
                            Diagnostic::error(format!("duplicate type `{s}`"))
                                .with_code("E0221")
                                .with_label(name_span, format!("`{s}` redefined here"))
                                .with_secondary_label(prev_span, "previous definition here"),
                        );
                        continue;
                    }
                    let id = EnumId(self.enums.len() as u32);
                    self.enums.push(EnumDef {
                        id,
                        decl: decl_id,
                        name,
                        name_span,
                        type_params: Vec::new(),
                        variants: Vec::new(),
                    });
                    self.type_by_name.insert(name, OwnerType::Enum(id));
                }
                DeclKind::Interface {
                    name, name_span, ..
                } => {
                    if let Some(prev_span) = self.type_name_span(name) {
                        let s = self.interner.resolve(name);
                        self.diagnostics.push(
                            Diagnostic::error(format!("duplicate type `{s}`"))
                                .with_code("E0221")
                                .with_label(name_span, format!("`{s}` redefined here"))
                                .with_secondary_label(prev_span, "previous definition here"),
                        );
                        continue;
                    }
                    let id = InterfaceId(self.interfaces.len() as u32);
                    self.interfaces.push(InterfaceDef {
                        id,
                        decl: decl_id,
                        name,
                        name_span,
                        assoc_types: Vec::new(),
                        methods: Vec::new(),
                        object_safe: true,
                        object_safety_reason: None,
                    });
                    self.interface_by_name.insert(name, id);
                }
                _ => {}
            }
        }
    }

    pub(crate) fn resolve_type_params(
        &mut self,
        range: IdxRange<TypeParamId>,
        start_index: u32,
    ) -> Vec<TypeParamDef> {
        let ids: Vec<TypeParamId> = self.ast.type_param_slice(range).to_vec();
        let mut seen: HashMap<Symbol, Span> = HashMap::new();
        let mut out = Vec::with_capacity(ids.len());
        for (offset, tpid) in ids.into_iter().enumerate() {
            let name = self.ast.type_params.name()[tpid.index()];
            let name_span = self.ast.type_params.name_span()[tpid.index()];
            let bound_range = self.ast.type_params.bounds()[tpid.index()];
            let bound_type_ids: Vec<TypeId> = self.ast.type_slice(bound_range).to_vec();

            if let Some(&prev_span) = seen.get(&name) {
                let s = self.interner.resolve(name);
                self.diagnostics.push(
                    Diagnostic::error(format!("duplicate type parameter `{s}`"))
                        .with_code("E0259")
                        .with_label(name_span, "duplicate type parameter")
                        .with_secondary_label(prev_span, "first declared here"),
                );
            } else {
                seen.insert(name, name_span);
            }

            let mut bounds = Vec::new();
            for bty_id in bound_type_ids {
                if let Some(iid) = self.resolve_interface_ref(bty_id) {
                    bounds.push(iid);
                }
            }
            out.push(TypeParamDef {
                index: start_index + offset as u32,
                name,
                span: name_span,
                bounds,
            });
        }
        out
    }

    fn resolve_struct_fields(&mut self) {
        let count = self.structs.len();
        for idx in 0..count {
            let decl_id = self.structs[idx].decl;
            let DeclKind::Struct {
                type_params,
                fields,
                ..
            } = self.ast.decl_kind(decl_id)
            else {
                continue;
            };
            let tparams = self.resolve_type_params(type_params, 0);
            self.structs[idx].type_params = tparams.clone();
            let scope = TypeScope {
                params: tparams,
                self_ty: None,
                assoc_map: HashMap::new(),
            };

            let field_ids: Vec<_> = self.ast.field_slice(fields).to_vec();
            let mut seen: HashMap<Symbol, Span> = HashMap::new();
            let mut resolved = Vec::with_capacity(field_ids.len());

            for fid in field_ids {
                let fname = self.ast.fields.name()[fid.index()];
                let fname_span = self.ast.fields.name_span()[fid.index()];
                let fty_id = self.ast.fields.ty()[fid.index()];
                let fty = self.resolve_type(fty_id, &scope);

                if let Some(&prev_span) = seen.get(&fname) {
                    let s = self.interner.resolve(fname);
                    self.diagnostics.push(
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

            self.structs[idx].fields = resolved;
        }
    }

    fn resolve_enum_variants(&mut self) {
        let count = self.enums.len();
        for idx in 0..count {
            let decl_id = self.enums[idx].decl;
            let DeclKind::Enum {
                type_params,
                variants,
                ..
            } = self.ast.decl_kind(decl_id)
            else {
                continue;
            };
            let tparams = self.resolve_type_params(type_params, 0);
            self.enums[idx].type_params = tparams.clone();
            let scope = TypeScope {
                params: tparams,
                self_ty: None,
                assoc_map: HashMap::new(),
            };

            let var_ids: Vec<_> = self.ast.variant_slice(variants).to_vec();
            let mut seen: HashMap<Symbol, Span> = HashMap::new();
            let mut resolved = Vec::with_capacity(var_ids.len());

            for vid in var_ids {
                let vname = self.ast.variants.name()[vid.index()];
                let vname_span = self.ast.variants.name_span()[vid.index()];
                let field_range = self.ast.variants.fields()[vid.index()];
                let field_type_ids: Vec<TypeId> = self.ast.type_slice(field_range).to_vec();
                let fields: Vec<TyId> = field_type_ids
                    .into_iter()
                    .map(|t| self.resolve_type(t, &scope))
                    .collect();

                if let Some(&prev_span) = seen.get(&vname) {
                    let s = self.interner.resolve(vname);
                    self.diagnostics.push(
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

            self.enums[idx].variants = resolved;
        }
    }

    fn collect_functions_and_impls(&mut self) {
        let top_level = self.ast.top_level.clone();
        for decl_id in top_level {
            match self.ast.decl_kind(decl_id) {
                DeclKind::Func { .. } => {
                    let empty_scope = TypeScope::default();
                    self.register_func(decl_id, None, None, None, &empty_scope);
                }
                DeclKind::Impl {
                    type_params,
                    interface: None,
                    target_type,
                    assoc_bindings,
                    methods,
                } => {
                    if !assoc_bindings.is_empty() {
                        let first = self.ast.assoc_type_bind_slice(assoc_bindings)[0];
                        let span = self.ast.assoc_type_binds.span()[first.index()];
                        self.diagnostics.push(
                            Diagnostic::error(
                                "associated type bindings are only allowed in `impl Interface for Type`",
                            )
                            .with_code("E0251")
                            .with_label(span, "unexpected associated type in inherent `impl`"),
                        );
                    }
                    let impl_tparams = self.resolve_type_params(type_params, 0);
                    let scope = TypeScope {
                        params: impl_tparams,
                        self_ty: None,
                        assoc_map: HashMap::new(),
                    };
                    let target_ty = self.resolve_type(target_type, &scope);
                    if target_ty == TyId::ERROR {
                        continue;
                    }
                    let owner = match *self.types.kind(target_ty) {
                        TyKind::Struct(sid, _) => OwnerType::Struct(sid),
                        TyKind::Enum(eid, _) => OwnerType::Enum(eid),
                        _ => {
                            let target_span = self.ast.type_span(target_type);
                            let ts = self.ty_name(target_ty);
                            self.diagnostics.push(
                                Diagnostic::error(format!(
                                    "cannot define inherent `impl` on non-nominal type `{ts}`"
                                ))
                                .with_code("E0223")
                                .with_label(target_span, "expected a struct or enum type"),
                            );
                            continue;
                        }
                    };
                    let method_scope = TypeScope {
                        params: scope.params,
                        self_ty: Some(target_ty),
                        assoc_map: HashMap::new(),
                    };
                    let method_ids: Vec<DeclId> = self.ast.decl_slice(methods).to_vec();
                    for mid in method_ids {
                        self.register_func(mid, Some(owner), Some(target_ty), None, &method_scope);
                    }
                }
                DeclKind::Impl {
                    type_params,
                    interface: Some(iface_ty),
                    target_type,
                    assoc_bindings,
                    methods,
                } => {
                    self.register_interface_impl(
                        decl_id,
                        type_params,
                        iface_ty,
                        target_type,
                        assoc_bindings,
                        methods,
                    );
                }
                DeclKind::Struct { .. }
                | DeclKind::Enum { .. }
                | DeclKind::Interface { .. }
                | DeclKind::Error => {}
            }
        }
    }

    pub(crate) fn register_func(
        &mut self,
        decl_id: DeclId,
        inherent_owner: Option<OwnerType>,
        owner_ty: Option<TyId>,
        impl_id: Option<ImplId>,
        enclosing_scope: &TypeScope,
    ) -> Option<FuncId> {
        let DeclKind::Func {
            name,
            name_span,
            type_params,
            receiver,
            params,
            return_type,
            body,
        } = self.ast.decl_kind(decl_id)
        else {
            return None;
        };

        let Some(body_stmt) = body else {
            self.diagnostics.push(
                Diagnostic::error("function must have a body")
                    .with_code("E0200")
                    .with_label(name_span, "missing function body"),
            );
            return None;
        };

        if let Some(ow) = inherent_owner {
            if let Some(&prev_id) = self.inherent_methods.get(&(ow, name)) {
                let prev = &self.functions[prev_id.index()];
                let mname = self.interner.resolve(name);
                let tname = self.interner.resolve(self.owner_name(ow));
                self.diagnostics.push(
                    Diagnostic::error(format!("duplicate method `{mname}` on `{tname}`"))
                        .with_code("E0200")
                        .with_label(name_span, "redefined here")
                        .with_secondary_label(prev.name_span, "previous definition here"),
                );
                return None;
            }
        } else if impl_id.is_none()
            && let Some(&prev_id) = self.func_by_name.get(&name)
        {
            let prev = &self.functions[prev_id.index()];
            let fn_name = self.interner.resolve(name);
            self.diagnostics.push(
                Diagnostic::error(format!("duplicate function `{fn_name}`"))
                    .with_code("E0200")
                    .with_label(name_span, format!("`{fn_name}` redefined here"))
                    .with_secondary_label(prev.name_span, "previous definition here"),
            );
            return None;
        }

        let impl_type_param_count = enclosing_scope.params.len();
        let fn_tparams = self.resolve_type_params(type_params, impl_type_param_count as u32);
        let mut all_tparams = enclosing_scope.params.clone();
        all_tparams.extend(fn_tparams);

        let fn_scope = TypeScope {
            params: all_tparams.clone(),
            self_ty: enclosing_scope.self_ty,
            assoc_map: enclosing_scope.assoc_map.clone(),
        };

        let mut seen_params: HashMap<Symbol, Span> = HashMap::new();
        let mut param_sigs = Vec::new();
        let param_ids: Vec<_> = self.ast.param_slice(params).to_vec();
        for pid in param_ids {
            let pname = self.ast.params.name()[pid.index()];
            let pname_span = self.ast.params.name_span()[pid.index()];
            let pty_id = self.ast.params.ty()[pid.index()];
            let pty = self.resolve_type(pty_id, &fn_scope);

            if let Some(&prev_span) = seen_params.get(&pname) {
                let s = self.interner.resolve(pname);
                self.diagnostics.push(
                    Diagnostic::error(format!("duplicate parameter `{s}`"))
                        .with_code("E0201")
                        .with_label(pname_span, "duplicate parameter name")
                        .with_secondary_label(prev_span, "first declared here"),
                );
            } else {
                seen_params.insert(pname, pname_span);
            }
            param_sigs.push((pname, pty, pname_span));
        }

        let (return_ty, return_span) = match return_type {
            Some(ty_id) => (self.resolve_type(ty_id, &fn_scope), self.ast.type_span(ty_id)),
            None => (TyId::UNIT, name_span),
        };

        let link_name = if let Some(ow) = inherent_owner {
            format!(
                "{}__{}",
                self.interner.resolve(self.owner_name(ow)),
                self.interner.resolve(name)
            )
        } else if let Some(iid) = impl_id {
            let target_mangled = owner_ty
                .map(|t| {
                    self.types
                        .mangle(t, &self.structs, &self.enums, &self.interfaces, self.interner)
                })
                .unwrap_or_else(|| format!("impl{}", iid.0));
            format!("{target_mangled}__{}", self.interner.resolve(name))
        } else {
            self.interner.resolve(name).to_owned()
        };

        let id = FuncId(self.functions.len() as u32);
        self.functions.push(FuncSig {
            id,
            decl: decl_id,
            link_name,
            name,
            name_span,
            type_params: all_tparams,
            impl_type_param_count,
            owner_ty,
            impl_id,
            receiver,
            params: param_sigs,
            return_ty,
            return_span,
            body: body_stmt,
        });
        if let Some(ow) = inherent_owner {
            self.inherent_methods.insert((ow, name), id);
        } else if impl_id.is_none() {
            self.func_by_name.insert(name, id);
        }
        self.decl_to_func[decl_id.index()] = Some(id);
        self.func_locals.push(Vec::new());
        Some(id)
    }

    pub(crate) fn resolve_type(&mut self, id: TypeId, scope: &TypeScope) -> TyId {
        let span = self.ast.type_span(id);
        match self.ast.type_kind(id) {
            TypeKind::SelfType => match scope.self_ty {
                Some(t) => t,
                None => {
                    self.diagnostics.push(
                        Diagnostic::error("`Self` is only valid inside `interface` or `impl` blocks")
                            .with_code("E0202")
                            .with_label(span, "`Self` not in scope here"),
                    );
                    TyId::ERROR
                }
            },
            TypeKind::Assoc {
                base,
                name,
                name_span,
            } => {
                let base_ty = self.resolve_type(base, scope);
                if base_ty == TyId::ERROR {
                    return TyId::ERROR;
                }
                if scope.self_ty == Some(base_ty)
                    && let Some(&mapped) = scope.assoc_map.get(&name)
                {
                    return mapped;
                }
                if let TyKind::Param(idx, _) = *self.types.kind(base_ty)
                    && let Some(tp) = scope.params.iter().find(|p| p.index == idx)
                {
                    let mut matches: Vec<InterfaceId> = Vec::new();
                    for &iid in &tp.bounds {
                        if self.interfaces[iid.index()]
                            .assoc_types
                            .iter()
                            .any(|a| a.name == name)
                        {
                            matches.push(iid);
                        }
                    }
                    if matches.len() == 1 {
                        return self.types.assoc(base_ty, matches[0], name);
                    }
                    let assoc_s = self.interner.resolve(name);
                    let base_s = self.ty_name(base_ty);
                    if matches.is_empty() {
                        self.diagnostics.push(
                            Diagnostic::error(format!(
                                "no associated type `{assoc_s}` found on type parameter `{base_s}`"
                            ))
                            .with_code("E0257")
                            .with_label(
                                name_span,
                                format!("none of `{base_s}`'s interface bounds define `type {assoc_s}`"),
                            ),
                        );
                    } else {
                        self.diagnostics.push(
                            Diagnostic::error(format!(
                                "ambiguous associated type `{assoc_s}` on `{base_s}`"
                            ))
                            .with_code("E0257")
                            .with_label(name_span, "multiple interface bounds define this type"),
                        );
                    }
                    return TyId::ERROR;
                }
                // Try resolving directly against registered impls for concrete base types.
                for imp in &self.impls {
                    if let Some(matched) = mink_types::subst::match_impl_target(
                        &self.types,
                        imp.target_ty,
                        base_ty,
                        imp.type_params.len(),
                    ) && let Some(&raw) = imp.assoc_types.get(&name)
                    {
                        return mink_types::substitute_ty(&mut self.types, raw, &matched, &self.impls);
                    }
                }
                let assoc_s = self.interner.resolve(name);
                let base_s = self.ty_name(base_ty);
                self.diagnostics.push(
                    Diagnostic::error(format!(
                        "associated type `{assoc_s}` not found on `{base_s}`"
                    ))
                    .with_code("E0257")
                    .with_label(name_span, "unknown associated type"),
                );
                TyId::ERROR
            }
            TypeKind::Named(sym) => {
                if let Some(tp) = scope.params.iter().find(|p| p.name == sym) {
                    return self.types.param(tp.index, tp.name);
                }
                match self.interner.resolve(sym) {
                    "bool" => TyId::BOOL,
                    "int" => TyId::INT,
                    "uint" => TyId::UINT,
                    "i8" => TyId::I8,
                    "i16" => TyId::I16,
                    "i32" => TyId::I32,
                    "i64" => TyId::I64,
                    "u8" | "byte" => TyId::U8,
                    "u16" => TyId::U16,
                    "u32" => TyId::U32,
                    "u64" => TyId::U64,
                    "f32" => TyId::F32,
                    "f64" => TyId::F64,
                    "Option" => {
                        self.diagnostics.push(
                            Diagnostic::error("`Option` requires 1 type argument")
                                .with_code("E0242")
                                .with_label(span, "expected `Option[T]`"),
                        );
                        TyId::ERROR
                    }
                    "Result" => {
                        self.diagnostics.push(
                            Diagnostic::error("`Result` requires 2 type arguments")
                                .with_code("E0242")
                                .with_label(span, "expected `Result[T, E]`"),
                        );
                        TyId::ERROR
                    }
                    other => {
                        if let Some(&iid) = self.interface_by_name.get(&sym) {
                            let iface = &self.interfaces[iid.index()];
                            if !iface.object_safe {
                                let reason = iface
                                    .object_safety_reason
                                    .as_deref()
                                    .unwrap_or("interface is not object-safe");
                                self.diagnostics.push(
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
                            return self.types.interface_ty(iid);
                        }
                        match self.type_by_name.get(&sym).copied() {
                            Some(OwnerType::Struct(sid)) => {
                                let expected_n = self.structs[sid.index()].type_params.len();
                                if expected_n > 0 {
                                    self.diagnostics.push(
                                        Diagnostic::error(format!(
                                            "generic struct `{other}` requires {expected_n} type argument(s)"
                                        ))
                                        .with_code("E0242")
                                        .with_label(span, format!("expected `{other}[...]`")),
                                    );
                                    return TyId::ERROR;
                                }
                                self.types.struct_ty(sid, Vec::new())
                            }
                            Some(OwnerType::Enum(eid)) => {
                                let expected_n = self.enums[eid.index()].type_params.len();
                                if expected_n > 0 {
                                    self.diagnostics.push(
                                        Diagnostic::error(format!(
                                            "generic enum `{other}` requires {expected_n} type argument(s)"
                                        ))
                                        .with_code("E0242")
                                        .with_label(span, format!("expected `{other}[...]`")),
                                    );
                                    return TyId::ERROR;
                                }
                                self.types.enum_ty(eid, Vec::new())
                            }
                            None => {
                                self.diagnostics.push(
                                    Diagnostic::error(format!("unknown type `{other}`"))
                                        .with_code("E0202")
                                        .with_label(span, "not found in this scope"),
                                );
                                TyId::ERROR
                            }
                        }
                    }
                }
            }
            TypeKind::Generic { name, args } => {
                let arg_ids: Vec<TypeId> = self.ast.type_slice(args).to_vec();
                let resolved_args: Vec<TyId> = arg_ids
                    .into_iter()
                    .map(|t| self.resolve_type(t, scope))
                    .collect();
                match self.interner.resolve(name) {
                    "Option" => {
                        if resolved_args.len() != 1 {
                            self.diagnostics.push(
                                Diagnostic::error(format!(
                                    "`Option` expects 1 type argument, found {}",
                                    resolved_args.len()
                                ))
                                .with_code("E0242")
                                .with_label(span, "expected `Option[T]`"),
                            );
                            TyId::ERROR
                        } else if resolved_args[0] == TyId::ERROR {
                            TyId::ERROR
                        } else {
                            self.types.option_ty(resolved_args[0])
                        }
                    }
                    "Result" => {
                        if resolved_args.len() != 2 {
                            self.diagnostics.push(
                                Diagnostic::error(format!(
                                    "`Result` expects 2 type arguments, found {}",
                                    resolved_args.len()
                                ))
                                .with_code("E0242")
                                .with_label(span, "expected `Result[T, E]`"),
                            );
                            TyId::ERROR
                        } else if resolved_args.contains(&TyId::ERROR) {
                            TyId::ERROR
                        } else {
                            self.types.result_ty(resolved_args[0], resolved_args[1])
                        }
                    }
                    other => match self.type_by_name.get(&name).copied() {
                        Some(OwnerType::Struct(sid)) => {
                            let expected_n = self.structs[sid.index()].type_params.len();
                            if resolved_args.len() != expected_n {
                                self.diagnostics.push(
                                    Diagnostic::error(format!(
                                        "struct `{other}` expects {expected_n} type argument(s), found {}",
                                        resolved_args.len()
                                    ))
                                    .with_code("E0242")
                                    .with_label(span, format!("expected {expected_n} type argument(s)")),
                                );
                                TyId::ERROR
                            } else if resolved_args.contains(&TyId::ERROR) {
                                TyId::ERROR
                            } else {
                                self.types.struct_ty(sid, resolved_args)
                            }
                        }
                        Some(OwnerType::Enum(eid)) => {
                            let expected_n = self.enums[eid.index()].type_params.len();
                            if resolved_args.len() != expected_n {
                                self.diagnostics.push(
                                    Diagnostic::error(format!(
                                        "enum `{other}` expects {expected_n} type argument(s), found {}",
                                        resolved_args.len()
                                    ))
                                    .with_code("E0242")
                                    .with_label(span, format!("expected {expected_n} type argument(s)")),
                                );
                                TyId::ERROR
                            } else if resolved_args.contains(&TyId::ERROR) {
                                TyId::ERROR
                            } else {
                                self.types.enum_ty(eid, resolved_args)
                            }
                        }
                        None => {
                            self.diagnostics.push(
                                Diagnostic::error(format!("unknown generic type `{other}`"))
                                    .with_code("E0202")
                                    .with_label(span, "not a known generic type"),
                            );
                            TyId::ERROR
                        }
                    },
                }
            }
            TypeKind::Ptr(inner) => {
                let inner_ty = self.resolve_type(inner, scope);
                if inner_ty == TyId::ERROR {
                    TyId::ERROR
                } else {
                    self.types.ptr(inner_ty)
                }
            }
            TypeKind::Tuple(range) => {
                let ids: Vec<TypeId> = self.ast.type_slice(range).to_vec();
                let elems: Vec<TyId> = ids
                    .into_iter()
                    .map(|t| self.resolve_type(t, scope))
                    .collect();
                if elems.contains(&TyId::ERROR) {
                    TyId::ERROR
                } else {
                    self.types.tuple(elems)
                }
            }
            TypeKind::Error => TyId::ERROR,
        }
    }

    fn check_bodies(&mut self) {
        let count = self.functions.len();
        for idx in 0..count {
            let func = self.functions[idx].clone();
            body::check_func_body(self, &func);
        }
    }

    pub(crate) fn ty_name(&self, id: TyId) -> String {
        self.types.display(
            id,
            &self.structs,
            &self.enums,
            &self.interfaces,
            self.interner,
        )
    }
}
