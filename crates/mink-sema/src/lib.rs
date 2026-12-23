pub mod body;
pub mod escape;
pub mod exhaust;
pub mod iface;

use std::collections::HashMap;

use mink_ast::{
    Ast, DeclId, DeclKind, IdxRange, PatternId, ReceiverKind, StmtId, TypeId, TypeKind, TypeParamId,
};
use mink_diagnostics::{Diagnostic, DiagnosticBag};
use mink_span::{Interner, PkgId, Span, Symbol};

pub use mink_types::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ConstId(pub u32);

impl ConstId {
    #[inline]
    pub const fn index(self) -> usize {
        self.0 as usize
    }
}

/// Compile-time evaluated constant value.
#[derive(Debug, Clone, PartialEq)]
pub enum ConstValue {
    Int(i64),
    Uint(u64),
    Float(u64),
    Bool(bool),
    Str(String),
}

#[derive(Debug, Clone)]
pub struct ConstDef {
    pub id: ConstId,
    pub pkg: PkgId,
    pub name: Symbol,
    pub name_span: Span,
    pub ty: TyId,
    pub value: ConstValue,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CaptureSource {
    Local(LocalId),
    OuterCapture(u32),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CaptureInfo {
    pub source: CaptureSource,
    /// Value type `T` of the captured variable; the closure env stores a `*T` GC pointer.
    pub ty: TyId,
    /// Hidden pointer local (`*T`) in the closure's `func_locals` holding the loaded heap cell ptr.
    pub local_in_closure: LocalId,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Resolution {
    Local(LocalId),
    Capture {
        cap_ptr_local: LocalId,
        capture_idx: u32,
    },
    Const(ConstId),
    Func(FuncId),
    Struct(StructId),
    Enum(EnumId),
    Interface(InterfaceId),
    Package(PkgId),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BuiltinCall {
    Len,
    Cap,
    Append,
    Delete,
    Close,
    Gc,
    Panic,
    Recover,
    Cast(TyId),
    MacroIntrinsic(MacroIntrinsic),
    StdIntrinsic(StdIntrinsic),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FmtCallKind {
    Print,
    Println,
    Sprintf,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FmtArgConv {
    String,
    Bool,
    SignedInt,
    UnsignedInt,
    Float,
    StringerDirect {
        func: FuncId,
        type_args: Vec<TyId>,
        receiver_mode: ReceiverMode,
    },
    StringerDynamic {
        interface: InterfaceId,
        receiver_mode: ReceiverMode,
    },
    StringerBound {
        param_ty: TyId,
        interface: InterfaceId,
        receiver_mode: ReceiverMode,
    },
}

#[derive(Debug, Clone)]
pub struct FmtCallInfo {
    pub kind: FmtCallKind,
    pub arg_convs: Vec<FmtArgConv>,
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
    pub pkg: PkgId,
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
    pub is_closure: bool,
    pub captures: Vec<CaptureInfo>,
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
    pub consts: Vec<ConstDef>,
    pub functions: Vec<FuncSig>,
    pub decl_to_func: Vec<Option<FuncId>>,
    pub func_locals: Vec<Vec<LocalInfo>>,
    pub expr_types: Vec<TyId>,
    pub expr_resolutions: Vec<Option<Resolution>>,
    pub expr_builtins: Vec<Option<BuiltinCall>>,
    pub expr_fields: Vec<Option<FieldAccessInfo>>,
    pub expr_tuple_indices: Vec<Option<TupleIndexInfo>>,
    pub expr_method_calls: Vec<Option<MethodCallInfo>>,
    pub expr_call_type_args: Vec<Vec<TyId>>,
    pub expr_interface_coercions: Vec<Option<InterfaceCoercion>>,
    pub expr_enum_inits: Vec<Option<EnumInitInfo>>,
    pub expr_try: Vec<Option<TryInfo>>,
    pub expr_const_values: Vec<Option<ConstValue>>,
    pub expr_closures: Vec<Option<FuncId>>,
    pub expr_fmt_calls: Vec<Option<FmtCallInfo>>,
    pub pattern_resolutions: Vec<Option<ResolvedPattern>>,
    pub stmt_locals: Vec<Option<LocalId>>,
    pub stmt_for_range_locals: Vec<Option<(Option<LocalId>, Option<LocalId>)>>,
    pub select_arm_locals: Vec<Option<LocalId>>,
}

/// Runs name resolution, cross-package import & casing visibility checks, local
/// HM/bidirectional type checking, interface/impl verification, cycle checks,
/// match exhaustiveness checks, and escape analysis over a parsed [`Ast`].
pub fn check_package(
    ast: &Ast,
    interner: &mut Interner,
    diagnostics: &mut DiagnosticBag,
) -> TypedPackage {
    check_package_with_mode(ast, interner, diagnostics, false)
}

/// Runs semantic analysis with optional compile-time macro mode enabled (exposing
/// pure `ast_*` intrinsics exclusively when compiling macros for Cranelift JIT).
pub fn check_package_with_mode(
    ast: &Ast,
    interner: &mut Interner,
    diagnostics: &mut DiagnosticBag,
    macro_mode: bool,
) -> TypedPackage {
    let self_sym = interner.intern("Self");
    let pkg_count = ast.packages.len().max(1);
    let mut pkg_names = Vec::with_capacity(pkg_count);
    for p in &ast.packages {
        let sym = p
            .name
            .unwrap_or_else(|| interner.intern(p.import_path.rsplit('/').next().unwrap_or("main")));
        pkg_names.push(sym);
    }
    if pkg_names.is_empty() {
        pkg_names.push(ast.package_name.unwrap_or_else(|| interner.intern("main")));
    }

    // Resolve each package's import alias -> target `PkgId`.
    let mut path_to_pkg: HashMap<&str, PkgId> = HashMap::new();
    for p in &ast.packages {
        if !p.import_path.is_empty() {
            path_to_pkg.insert(p.import_path.as_str(), p.id);
        }
    }
    let mut pkg_imports: Vec<HashMap<Symbol, PkgId>> = vec![HashMap::new(); pkg_count];
    for p in &ast.packages {
        for &imp_id in &p.imports {
            let path_sym = ast.imports.path()[imp_id.index()];
            let path_span = ast.imports.path_span()[imp_id.index()];
            let path_str = interner.resolve(path_sym);
            let Some(&target_pkg) = path_to_pkg.get(path_str) else {
                diagnostics.push(
                    Diagnostic::error(format!("cannot find imported package `{path_str}`"))
                        .with_code("E0260")
                        .with_label(path_span, "package not found"),
                );
                continue;
            };
            let alias = match ast.imports.alias()[imp_id.index()] {
                Some(a) => a,
                None => pkg_names[target_pkg.index()],
            };
            if pkg_imports[p.id.index()]
                .insert(alias, target_pkg)
                .is_some()
            {
                let alias_s = interner.resolve(alias);
                diagnostics.push(
                    Diagnostic::error(format!("duplicate import name `{alias_s}`"))
                        .with_code("E0260")
                        .with_label(
                            path_span,
                            format!("`{alias_s}` already imported in this package"),
                        ),
                );
            }
        }
    }

    let mut checker = PackageChecker {
        ast,
        interner,
        diagnostics,
        macro_mode,
        self_sym,
        pkg_names,
        pkg_imports,
        types: TypeArena::new(),
        structs: Vec::new(),
        enums: Vec::new(),
        interfaces: Vec::new(),
        impls: Vec::new(),
        consts: Vec::new(),
        const_by_name: HashMap::new(),
        type_by_name: HashMap::new(),
        interface_by_name: HashMap::new(),
        inherent_methods: HashMap::new(),
        functions: Vec::new(),
        func_by_name: HashMap::new(),
        decl_to_func: vec![None; ast.decls.len()],
        func_locals: Vec::new(),
        expr_types: vec![TyId::ERROR; ast.exprs.len()],
        expr_resolutions: vec![None; ast.exprs.len()],
        expr_builtins: vec![None; ast.exprs.len()],
        expr_fields: vec![None; ast.exprs.len()],
        expr_tuple_indices: vec![None; ast.exprs.len()],
        expr_method_calls: vec![None; ast.exprs.len()],
        expr_call_type_args: vec![Vec::new(); ast.exprs.len()],
        expr_interface_coercions: vec![None; ast.exprs.len()],
        expr_enum_inits: vec![None; ast.exprs.len()],
        expr_try: vec![None; ast.exprs.len()],
        expr_const_values: vec![None; ast.exprs.len()],
        expr_closures: vec![None; ast.exprs.len()],
        expr_fmt_calls: vec![None; ast.exprs.len()],
        pattern_resolutions: vec![None; ast.patterns.len()],
        stmt_locals: vec![None; ast.stmts.len()],
        stmt_for_range_locals: vec![None; ast.stmts.len()],
        select_arm_locals: vec![None; ast.select_arms.len()],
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
    checker.collect_consts();
    checker.collect_functions_and_impls();
    checker.check_bodies();

    let mut pkg = TypedPackage {
        types: checker.types,
        structs: checker.structs,
        enums: checker.enums,
        interfaces: checker.interfaces,
        impls: checker.impls,
        consts: checker.consts,
        functions: checker.functions,
        decl_to_func: checker.decl_to_func,
        func_locals: checker.func_locals,
        expr_types: checker.expr_types,
        expr_resolutions: checker.expr_resolutions,
        expr_builtins: checker.expr_builtins,
        expr_fields: checker.expr_fields,
        expr_tuple_indices: checker.expr_tuple_indices,
        expr_method_calls: checker.expr_method_calls,
        expr_call_type_args: checker.expr_call_type_args,
        expr_interface_coercions: checker.expr_interface_coercions,
        expr_enum_inits: checker.expr_enum_inits,
        expr_try: checker.expr_try,
        expr_const_values: checker.expr_const_values,
        expr_closures: checker.expr_closures,
        expr_fmt_calls: checker.expr_fmt_calls,
        pattern_resolutions: checker.pattern_resolutions,
        stmt_locals: checker.stmt_locals,
        stmt_for_range_locals: checker.stmt_for_range_locals,
        select_arm_locals: checker.select_arm_locals,
    };

    if !checker.diagnostics.has_errors() {
        escape::analyze_escapes(ast, &mut pkg);
    }

    pkg
}

#[derive(Debug, Clone)]
pub(crate) struct TypeScope {
    pub(crate) pkg: PkgId,
    pub(crate) params: Vec<TypeParamDef>,
    pub(crate) self_ty: Option<TyId>,
    pub(crate) assoc_map: HashMap<Symbol, TyId>,
}

impl TypeScope {
    pub(crate) fn empty(pkg: PkgId) -> Self {
        Self {
            pkg,
            params: Vec::new(),
            self_ty: None,
            assoc_map: HashMap::new(),
        }
    }
}

pub(crate) struct PackageChecker<'a> {
    pub(crate) ast: &'a Ast,
    pub(crate) interner: &'a Interner,
    pub(crate) diagnostics: &'a mut DiagnosticBag,
    pub(crate) macro_mode: bool,
    pub(crate) self_sym: Symbol,
    pub(crate) pkg_names: Vec<Symbol>,
    pub(crate) pkg_imports: Vec<HashMap<Symbol, PkgId>>,
    pub(crate) types: TypeArena,
    pub(crate) structs: Vec<StructDef>,
    pub(crate) enums: Vec<EnumDef>,
    pub(crate) interfaces: Vec<InterfaceDef>,
    pub(crate) impls: Vec<InterfaceImpl>,
    pub(crate) consts: Vec<ConstDef>,
    pub(crate) const_by_name: HashMap<(PkgId, Symbol), ConstId>,
    pub(crate) type_by_name: HashMap<(PkgId, Symbol), OwnerType>,
    pub(crate) interface_by_name: HashMap<(PkgId, Symbol), InterfaceId>,
    pub(crate) inherent_methods: HashMap<(OwnerType, Symbol), FuncId>,
    pub(crate) functions: Vec<FuncSig>,
    pub(crate) func_by_name: HashMap<(PkgId, Symbol), FuncId>,
    pub(crate) decl_to_func: Vec<Option<FuncId>>,
    pub(crate) func_locals: Vec<Vec<LocalInfo>>,
    pub(crate) expr_types: Vec<TyId>,
    pub(crate) expr_resolutions: Vec<Option<Resolution>>,
    pub(crate) expr_builtins: Vec<Option<BuiltinCall>>,
    pub(crate) expr_fields: Vec<Option<FieldAccessInfo>>,
    pub(crate) expr_tuple_indices: Vec<Option<TupleIndexInfo>>,
    pub(crate) expr_method_calls: Vec<Option<MethodCallInfo>>,
    pub(crate) expr_call_type_args: Vec<Vec<TyId>>,
    pub(crate) expr_interface_coercions: Vec<Option<InterfaceCoercion>>,
    pub(crate) expr_enum_inits: Vec<Option<EnumInitInfo>>,
    pub(crate) expr_try: Vec<Option<TryInfo>>,
    pub(crate) expr_const_values: Vec<Option<ConstValue>>,
    pub(crate) expr_closures: Vec<Option<FuncId>>,
    pub(crate) expr_fmt_calls: Vec<Option<FmtCallInfo>>,
    pub(crate) pattern_resolutions: Vec<Option<ResolvedPattern>>,
    pub(crate) stmt_locals: Vec<Option<LocalId>>,
    pub(crate) stmt_for_range_locals: Vec<Option<(Option<LocalId>, Option<LocalId>)>>,
    pub(crate) select_arm_locals: Vec<Option<LocalId>>,
}

impl<'a> PackageChecker<'a> {
    pub(crate) fn owner_name(&self, owner: OwnerType) -> Symbol {
        match owner {
            OwnerType::Struct(sid) => self.structs[sid.index()].name,
            OwnerType::Enum(eid) => self.enums[eid.index()].name,
        }
    }

    pub(crate) fn owner_pkg(&self, owner: OwnerType) -> PkgId {
        match owner {
            OwnerType::Struct(sid) => self.structs[sid.index()].pkg,
            OwnerType::Enum(eid) => self.enums[eid.index()].pkg,
        }
    }

    pub(crate) fn pkg_name_str(&self, pkg: PkgId) -> &str {
        self.interner.resolve(self.pkg_names[pkg.index()])
    }

    pub(crate) fn check_exported(
        &mut self,
        from_pkg: PkgId,
        target_pkg: PkgId,
        name: Symbol,
        span: Span,
        kind: &str,
    ) -> bool {
        if from_pkg == target_pkg {
            return true;
        }
        let name_str = self.interner.resolve(name);
        if is_exported(name_str) {
            return true;
        }
        let pkg_s = self.pkg_name_str(target_pkg).to_owned();
        self.diagnostics.push(
            Diagnostic::error(format!(
                "{kind} `{name_str}` is private to package `{pkg_s}`"
            ))
            .with_code("E0261")
            .with_label(
                span,
                "unexported item cannot be accessed from another package",
            )
            .with_help("in Mink, exported symbols begin with an uppercase letter"),
        );
        false
    }

    fn type_name_span(&self, pkg: PkgId, name: Symbol) -> Option<Span> {
        if let Some(&ow) = self.type_by_name.get(&(pkg, name)) {
            return Some(match ow {
                OwnerType::Struct(sid) => self.structs[sid.index()].name_span,
                OwnerType::Enum(eid) => self.enums[eid.index()].name_span,
            });
        }
        if let Some(&iid) = self.interface_by_name.get(&(pkg, name)) {
            return Some(self.interfaces[iid.index()].name_span);
        }
        None
    }

    fn package_decls(&self) -> Vec<(PkgId, Vec<DeclId>)> {
        if self.ast.packages.is_empty() {
            vec![(PkgId::ROOT, self.ast.top_level.clone())]
        } else {
            self.ast
                .packages
                .iter()
                .map(|p| (p.id, p.decls.clone()))
                .collect()
        }
    }

    fn collect_types(&mut self) {
        for (pkg, decls) in self.package_decls() {
            for decl_id in decls {
                match self.ast.decl_kind(decl_id) {
                    DeclKind::Struct {
                        name, name_span, ..
                    } => {
                        if let Some(prev_span) = self.type_name_span(pkg, name) {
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
                            pkg,
                            decl: decl_id,
                            name,
                            name_span,
                            type_params: Vec::new(),
                            fields: Vec::new(),
                        });
                        self.type_by_name.insert((pkg, name), OwnerType::Struct(id));
                    }
                    DeclKind::Enum {
                        name, name_span, ..
                    } => {
                        if let Some(prev_span) = self.type_name_span(pkg, name) {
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
                            pkg,
                            decl: decl_id,
                            name,
                            name_span,
                            type_params: Vec::new(),
                            variants: Vec::new(),
                        });
                        self.type_by_name.insert((pkg, name), OwnerType::Enum(id));
                    }
                    DeclKind::Interface {
                        name, name_span, ..
                    } => {
                        if let Some(prev_span) = self.type_name_span(pkg, name) {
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
                            pkg,
                            decl: decl_id,
                            name,
                            name_span,
                            assoc_types: Vec::new(),
                            methods: Vec::new(),
                            object_safe: true,
                            object_safety_reason: None,
                        });
                        self.interface_by_name.insert((pkg, name), id);
                    }
                    _ => {}
                }
            }
        }
    }

    pub(crate) fn resolve_type_params(
        &mut self,
        pkg: PkgId,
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
                if let Some(iid) = self.resolve_interface_ref(pkg, bty_id) {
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
            let pkg = self.structs[idx].pkg;
            let decl_id = self.structs[idx].decl;
            let DeclKind::Struct {
                type_params,
                fields,
                ..
            } = self.ast.decl_kind(decl_id)
            else {
                continue;
            };
            let tparams = self.resolve_type_params(pkg, type_params, 0);
            self.structs[idx].type_params = tparams.clone();
            let scope = TypeScope {
                pkg,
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
            let pkg = self.enums[idx].pkg;
            let decl_id = self.enums[idx].decl;
            let DeclKind::Enum {
                type_params,
                variants,
                ..
            } = self.ast.decl_kind(decl_id)
            else {
                continue;
            };
            let tparams = self.resolve_type_params(pkg, type_params, 0);
            self.enums[idx].type_params = tparams.clone();
            let scope = TypeScope {
                pkg,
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
        for (pkg, decls) in self.package_decls() {
            for decl_id in decls {
                match self.ast.decl_kind(decl_id) {
                    DeclKind::Func { .. } => {
                        let empty_scope = TypeScope::empty(pkg);
                        self.register_func(pkg, decl_id, None, None, None, &empty_scope);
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
                        let impl_tparams = self.resolve_type_params(pkg, type_params, 0);
                        let scope = TypeScope {
                            pkg,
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
                        if self.owner_pkg(owner) != pkg {
                            let target_span = self.ast.type_span(target_type);
                            let ts = self.ty_name(target_ty);
                            self.diagnostics.push(
                                Diagnostic::error(format!(
                                    "cannot define inherent `impl` for foreign type `{ts}`"
                                ))
                                .with_code("E0254")
                                .with_label(
                                    target_span,
                                    "inherent methods must be declared in the same package as the type",
                                ),
                            );
                            continue;
                        }
                        let method_scope = TypeScope {
                            pkg,
                            params: scope.params,
                            self_ty: Some(target_ty),
                            assoc_map: HashMap::new(),
                        };
                        let method_ids: Vec<DeclId> = self.ast.decl_slice(methods).to_vec();
                        for mid in method_ids {
                            self.register_func(
                                pkg,
                                mid,
                                Some(owner),
                                Some(target_ty),
                                None,
                                &method_scope,
                            );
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
                            pkg,
                            decl_id,
                            type_params,
                            iface_ty,
                            target_type,
                            assoc_bindings,
                            methods,
                        );
                    }
                    DeclKind::Macro { .. } => {}
                    DeclKind::MacroCall {
                        name, name_span, ..
                    } => {
                        let mname = self.interner.resolve(name);
                        self.diagnostics.push(
                            Diagnostic::error(format!("unexpanded macro invocation `{mname}!`"))
                                .with_code("E0270")
                                .with_label(name_span, "macro was not expanded"),
                        );
                    }
                    DeclKind::Struct { .. }
                    | DeclKind::Enum { .. }
                    | DeclKind::Interface { .. }
                    | DeclKind::Const { .. }
                    | DeclKind::Error => {}
                }
            }
        }
    }

    pub(crate) fn register_func(
        &mut self,
        pkg: PkgId,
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
            && let Some(&prev_id) = self.func_by_name.get(&(pkg, name))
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
        let fn_tparams = self.resolve_type_params(pkg, type_params, impl_type_param_count as u32);
        let mut all_tparams = enclosing_scope.params.clone();
        all_tparams.extend(fn_tparams);

        let fn_scope = TypeScope {
            pkg,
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
            Some(ty_id) => (
                self.resolve_type(ty_id, &fn_scope),
                self.ast.type_span(ty_id),
            ),
            None => (TyId::UNIT, name_span),
        };

        let base_link = if let Some(ow) = inherent_owner {
            format!(
                "{}__{}",
                self.interner.resolve(self.owner_name(ow)),
                self.interner.resolve(name)
            )
        } else if let Some(iid) = impl_id {
            let target_mangled = owner_ty
                .map(|t| {
                    self.types.mangle(
                        t,
                        &self.structs,
                        &self.enums,
                        &self.interfaces,
                        self.interner,
                    )
                })
                .unwrap_or_else(|| format!("impl{}", iid.0));
            format!("{target_mangled}__{}", self.interner.resolve(name))
        } else {
            self.interner.resolve(name).to_owned()
        };
        let link_name = if pkg == PkgId::ROOT {
            base_link
        } else {
            format!("{}__{base_link}", self.pkg_name_str(pkg))
        };

        let id = FuncId(self.functions.len() as u32);
        self.functions.push(FuncSig {
            id,
            pkg,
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
            is_closure: false,
            captures: Vec::new(),
        });
        if let Some(ow) = inherent_owner {
            self.inherent_methods.insert((ow, name), id);
        } else if impl_id.is_none() {
            self.func_by_name.insert((pkg, name), id);
        }
        self.decl_to_func[decl_id.index()] = Some(id);
        self.func_locals.push(Vec::new());
        Some(id)
    }

    pub(crate) fn resolve_type_in_pkg(
        &mut self,
        from_pkg: PkgId,
        target_pkg: PkgId,
        name: Symbol,
        args: Vec<TyId>,
        span: Span,
    ) -> TyId {
        if let Some(&iid) = self.interface_by_name.get(&(target_pkg, name)) {
            self.check_exported(from_pkg, target_pkg, name, span, "interface");
            if !args.is_empty() {
                let s = self.interner.resolve(name);
                self.diagnostics.push(
                    Diagnostic::error(format!("interface `{s}` does not take type arguments"))
                        .with_code("E0242")
                        .with_label(span, "unexpected type arguments"),
                );
                return TyId::ERROR;
            }
            let iface = &self.interfaces[iid.index()];
            if !iface.object_safe {
                let other = self.interner.resolve(name);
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

        let other = self.interner.resolve(name);
        match self.type_by_name.get(&(target_pkg, name)).copied() {
            Some(OwnerType::Struct(sid)) => {
                self.check_exported(from_pkg, target_pkg, name, span, "type");
                let expected_n = self.structs[sid.index()].type_params.len();
                if args.len() != expected_n {
                    self.diagnostics.push(
                        Diagnostic::error(format!(
                            "struct `{other}` expects {expected_n} type argument(s), found {}",
                            args.len()
                        ))
                        .with_code("E0242")
                        .with_label(span, format!("expected {expected_n} type argument(s)")),
                    );
                    return TyId::ERROR;
                }
                if args.contains(&TyId::ERROR) {
                    return TyId::ERROR;
                }
                self.types.struct_ty(sid, args)
            }
            Some(OwnerType::Enum(eid)) => {
                self.check_exported(from_pkg, target_pkg, name, span, "type");
                let expected_n = self.enums[eid.index()].type_params.len();
                if args.len() != expected_n {
                    self.diagnostics.push(
                        Diagnostic::error(format!(
                            "enum `{other}` expects {expected_n} type argument(s), found {}",
                            args.len()
                        ))
                        .with_code("E0242")
                        .with_label(span, format!("expected {expected_n} type argument(s)")),
                    );
                    return TyId::ERROR;
                }
                if args.contains(&TyId::ERROR) {
                    return TyId::ERROR;
                }
                self.types.enum_ty(eid, args)
            }
            None => {
                if from_pkg == target_pkg {
                    self.diagnostics.push(
                        Diagnostic::error(format!("unknown type `{other}`"))
                            .with_code("E0202")
                            .with_label(span, "not found in this scope"),
                    );
                } else {
                    let pkg_s = self.pkg_name_str(target_pkg).to_owned();
                    self.diagnostics.push(
                        Diagnostic::error(format!("type `{other}` not found in package `{pkg_s}`"))
                            .with_code("E0202")
                            .with_label(span, format!("not found in package `{pkg_s}`")),
                    );
                }
                TyId::ERROR
            }
        }
    }

    pub(crate) fn resolve_type(&mut self, id: TypeId, scope: &TypeScope) -> TyId {
        let span = self.ast.type_span(id);
        match self.ast.type_kind(id) {
            TypeKind::SelfType => match scope.self_ty {
                Some(t) => t,
                None => {
                    self.diagnostics.push(
                        Diagnostic::error(
                            "`Self` is only valid inside `interface` or `impl` blocks",
                        )
                        .with_code("E0202")
                        .with_label(span, "`Self` not in scope here"),
                    );
                    TyId::ERROR
                }
            },
            TypeKind::Qualified {
                pkg,
                pkg_span,
                name,
                args,
                ..
            } => {
                let arg_ids: Vec<TypeId> = self.ast.type_slice(args).to_vec();
                let resolved_args: Vec<TyId> = arg_ids
                    .into_iter()
                    .map(|t| self.resolve_type(t, scope))
                    .collect();
                let Some(&target_pkg) = self.pkg_imports[scope.pkg.index()].get(&pkg) else {
                    let p_s = self.interner.resolve(pkg);
                    self.diagnostics.push(
                        Diagnostic::error(format!("unknown imported package `{p_s}`"))
                            .with_code("E0260")
                            .with_label(pkg_span, "package not imported"),
                    );
                    return TyId::ERROR;
                };
                self.resolve_type_in_pkg(scope.pkg, target_pkg, name, resolved_args, span)
            }
            TypeKind::Assoc {
                base,
                name,
                name_span,
            } => {
                // First check if `base` is an imported package alias (`math.Point`).
                if let TypeKind::Named(pkg_alias) = self.ast.type_kind(base)
                    && !scope.params.iter().any(|p| p.name == pkg_alias)
                    && let Some(&target_pkg) = self.pkg_imports[scope.pkg.index()].get(&pkg_alias)
                {
                    return self.resolve_type_in_pkg(scope.pkg, target_pkg, name, Vec::new(), span);
                }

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
                                format!(
                                    "none of `{base_s}`'s interface bounds define `type {assoc_s}`"
                                ),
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
                for imp in &self.impls {
                    if let Some(matched) = mink_types::subst::match_impl_target(
                        &self.types,
                        imp.target_ty,
                        base_ty,
                        imp.type_params.len(),
                    ) && let Some(&raw) = imp.assoc_types.get(&name)
                    {
                        return mink_types::substitute_ty(
                            &mut self.types,
                            raw,
                            &matched,
                            &self.impls,
                        );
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
                    "string" => TyId::STRING,
                    "Ast" => TyId::AST,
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
                    _ => self.resolve_type_in_pkg(scope.pkg, scope.pkg, sym, Vec::new(), span),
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
                    _ => self.resolve_type_in_pkg(scope.pkg, scope.pkg, name, resolved_args, span),
                }
            }
            TypeKind::Slice(elem) => {
                let elem_ty = self.resolve_type(elem, scope);
                if elem_ty == TyId::ERROR {
                    TyId::ERROR
                } else {
                    self.types.slice_ty(elem_ty)
                }
            }
            TypeKind::Map { key, val } => {
                let key_ty = self.resolve_type(key, scope);
                let val_ty = self.resolve_type(val, scope);
                if key_ty == TyId::ERROR || val_ty == TyId::ERROR {
                    TyId::ERROR
                } else {
                    if !self.types.is_map_key(key_ty) {
                        let ks = self.ty_name(key_ty);
                        let kspan = self.ast.type_span(key);
                        self.diagnostics.push(
                            Diagnostic::error(format!("type `{ks}` cannot be used as a map key"))
                                .with_code("E0262")
                                .with_label(kspan, "map keys must be integer, `bool`, or `string`"),
                        );
                    }
                    self.types.map_ty(key_ty, val_ty)
                }
            }
            TypeKind::Chan(elem) => {
                let elem_ty = self.resolve_type(elem, scope);
                if elem_ty == TyId::ERROR {
                    TyId::ERROR
                } else {
                    self.types.chan_ty(elem_ty)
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
            TypeKind::Func {
                params,
                return_type,
            } => {
                let param_ids: Vec<TypeId> = self.ast.type_slice(params).to_vec();
                let resolved_params: Vec<TyId> = param_ids
                    .into_iter()
                    .map(|t| self.resolve_type(t, scope))
                    .collect();
                let ret_ty = match return_type {
                    Some(rt) => self.resolve_type(rt, scope),
                    None => TyId::UNIT,
                };
                if resolved_params.contains(&TyId::ERROR) || ret_ty == TyId::ERROR {
                    TyId::ERROR
                } else {
                    self.types.func_ty(resolved_params, ret_ty)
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

    pub(crate) fn collect_consts(&mut self) {
        let pkg_decls = self.package_decls();
        for (pkg, decls) in pkg_decls {
            let scope = TypeScope::empty(pkg);
            for decl_id in decls {
                let DeclKind::Const {
                    name,
                    name_span,
                    ty,
                    value,
                } = self.ast.decl_kind(decl_id)
                else {
                    continue;
                };
                if let Some(&prev_id) = self.const_by_name.get(&(pkg, name)) {
                    let prev_span = self.consts[prev_id.index()].name_span;
                    let s = self.interner.resolve(name);
                    self.diagnostics.push(
                        Diagnostic::error(format!("duplicate constant `{s}`"))
                            .with_code("E0201")
                            .with_label(name_span, "redefined here")
                            .with_label(prev_span, "first defined here"),
                    );
                    continue;
                }
                let annotated_ty = ty.map(|t| self.resolve_type(t, &scope));
                if let Some((final_ty, val)) =
                    self.eval_const_expr(pkg, value, annotated_ty, &HashMap::new())
                {
                    let cid = ConstId(self.consts.len() as u32);
                    self.consts.push(ConstDef {
                        id: cid,
                        pkg,
                        name,
                        name_span,
                        ty: final_ty,
                        value: val,
                    });
                    self.const_by_name.insert((pkg, name), cid);
                }
            }
        }
    }

    pub(crate) fn eval_const_expr(
        &mut self,
        pkg: PkgId,
        expr_id: mink_ast::ExprId,
        expected: Option<TyId>,
        local_consts: &HashMap<Symbol, (TyId, ConstValue)>,
    ) -> Option<(TyId, ConstValue)> {
        use mink_ast::{BinaryOp, ExprKind, UnaryOp};
        let span = self.ast.expr_span(expr_id);
        let raw = match self.ast.expr_kind(expr_id) {
            ExprKind::IntLit(v) => {
                let ty = expected
                    .filter(|&t| self.types.is_integer(t))
                    .unwrap_or(TyId::INT);
                if self.types.is_unsigned_int(ty) {
                    (ty, ConstValue::Uint(v))
                } else {
                    (ty, ConstValue::Int(v as i64))
                }
            }
            ExprKind::FloatLit(bits) => {
                let ty = expected
                    .filter(|&t| self.types.is_float(t))
                    .unwrap_or(TyId::F64);
                (ty, ConstValue::Float(bits))
            }
            ExprKind::BoolLit(b) => (TyId::BOOL, ConstValue::Bool(b)),
            ExprKind::StrLit(sym) => (
                TyId::STRING,
                ConstValue::Str(self.interner.resolve(sym).to_owned()),
            ),
            ExprKind::Ident(sym) => {
                if let Some(found) = local_consts.get(&sym) {
                    found.clone()
                } else if let Some(&cid) = self.const_by_name.get(&(pkg, sym)) {
                    let c = &self.consts[cid.index()];
                    (c.ty, c.value.clone())
                } else {
                    let name = self.interner.resolve(sym);
                    self.diagnostics.push(
                        Diagnostic::error(format!("`{name}` is not a compile-time constant"))
                            .with_code("E0291")
                            .with_label(span, "expected a constant expression"),
                    );
                    return None;
                }
            }
            ExprKind::Field {
                base,
                field,
                field_span,
            } => {
                if let ExprKind::Ident(pkg_alias) = self.ast.expr_kind(base)
                    && let Some(&target_pkg) = self.pkg_imports[pkg.index()].get(&pkg_alias)
                    && let Some(&cid) = self.const_by_name.get(&(target_pkg, field))
                {
                    self.check_exported(pkg, target_pkg, field, field_span, "constant");
                    let c = &self.consts[cid.index()];
                    (c.ty, c.value.clone())
                } else {
                    self.diagnostics.push(
                        Diagnostic::error("expected a compile-time constant expression")
                            .with_code("E0291")
                            .with_label(span, "not a constant expression"),
                    );
                    return None;
                }
            }
            ExprKind::Unary { op, operand } => {
                let (ty, val) = self.eval_const_expr(pkg, operand, expected, local_consts)?;
                match (op, val) {
                    (UnaryOp::Neg, ConstValue::Int(v)) => (ty, ConstValue::Int(v.wrapping_neg())),
                    (UnaryOp::Neg, ConstValue::Float(bits)) => {
                        (ty, ConstValue::Float((-f64::from_bits(bits)).to_bits()))
                    }
                    (UnaryOp::Not, ConstValue::Bool(b)) => (TyId::BOOL, ConstValue::Bool(!b)),
                    (UnaryOp::BitNot, ConstValue::Int(v)) => (ty, ConstValue::Int(!v)),
                    (UnaryOp::BitNot, ConstValue::Uint(v)) => (ty, ConstValue::Uint(!v)),
                    _ => {
                        self.diagnostics.push(
                            Diagnostic::error("unsupported unary operation in constant expression")
                                .with_code("E0291")
                                .with_label(span, "cannot evaluate at compile time"),
                        );
                        return None;
                    }
                }
            }
            ExprKind::Binary { op, lhs, rhs } => {
                let is_cmp = matches!(
                    op,
                    BinaryOp::Eq
                        | BinaryOp::NotEq
                        | BinaryOp::Lt
                        | BinaryOp::LtEq
                        | BinaryOp::Gt
                        | BinaryOp::GtEq
                );
                let operand_exp = if is_cmp { None } else { expected };
                let (lty, lval) = self.eval_const_expr(pkg, lhs, operand_exp, local_consts)?;
                let (_rty, rval) = self.eval_const_expr(pkg, rhs, Some(lty), local_consts)?;
                match (lval, rval) {
                    (ConstValue::Int(a), ConstValue::Int(b)) => match op {
                        BinaryOp::Add => (lty, ConstValue::Int(a.wrapping_add(b))),
                        BinaryOp::Sub => (lty, ConstValue::Int(a.wrapping_sub(b))),
                        BinaryOp::Mul => (lty, ConstValue::Int(a.wrapping_mul(b))),
                        BinaryOp::Div if b != 0 => (lty, ConstValue::Int(a.wrapping_div(b))),
                        BinaryOp::Mod if b != 0 => (lty, ConstValue::Int(a.wrapping_rem(b))),
                        BinaryOp::BitAnd => (lty, ConstValue::Int(a & b)),
                        BinaryOp::BitOr => (lty, ConstValue::Int(a | b)),
                        BinaryOp::BitXor => (lty, ConstValue::Int(a ^ b)),
                        BinaryOp::Shl => (lty, ConstValue::Int(a.wrapping_shl(b as u32))),
                        BinaryOp::Shr => (lty, ConstValue::Int(a.wrapping_shr(b as u32))),
                        BinaryOp::Eq => (TyId::BOOL, ConstValue::Bool(a == b)),
                        BinaryOp::NotEq => (TyId::BOOL, ConstValue::Bool(a != b)),
                        BinaryOp::Lt => (TyId::BOOL, ConstValue::Bool(a < b)),
                        BinaryOp::LtEq => (TyId::BOOL, ConstValue::Bool(a <= b)),
                        BinaryOp::Gt => (TyId::BOOL, ConstValue::Bool(a > b)),
                        BinaryOp::GtEq => (TyId::BOOL, ConstValue::Bool(a >= b)),
                        _ => {
                            self.diagnostics.push(
                                Diagnostic::error("invalid constant integer operation")
                                    .with_code("E0291")
                                    .with_label(span, "cannot evaluate at compile time"),
                            );
                            return None;
                        }
                    },
                    (ConstValue::Uint(a), ConstValue::Uint(b)) => match op {
                        BinaryOp::Add => (lty, ConstValue::Uint(a.wrapping_add(b))),
                        BinaryOp::Sub => (lty, ConstValue::Uint(a.wrapping_sub(b))),
                        BinaryOp::Mul => (lty, ConstValue::Uint(a.wrapping_mul(b))),
                        BinaryOp::Div if b != 0 => (lty, ConstValue::Uint(a / b)),
                        BinaryOp::Mod if b != 0 => (lty, ConstValue::Uint(a % b)),
                        BinaryOp::BitAnd => (lty, ConstValue::Uint(a & b)),
                        BinaryOp::BitOr => (lty, ConstValue::Uint(a | b)),
                        BinaryOp::BitXor => (lty, ConstValue::Uint(a ^ b)),
                        BinaryOp::Shl => (lty, ConstValue::Uint(a.wrapping_shl(b as u32))),
                        BinaryOp::Shr => (lty, ConstValue::Uint(a.wrapping_shr(b as u32))),
                        BinaryOp::Eq => (TyId::BOOL, ConstValue::Bool(a == b)),
                        BinaryOp::NotEq => (TyId::BOOL, ConstValue::Bool(a != b)),
                        BinaryOp::Lt => (TyId::BOOL, ConstValue::Bool(a < b)),
                        BinaryOp::LtEq => (TyId::BOOL, ConstValue::Bool(a <= b)),
                        BinaryOp::Gt => (TyId::BOOL, ConstValue::Bool(a > b)),
                        BinaryOp::GtEq => (TyId::BOOL, ConstValue::Bool(a >= b)),
                        _ => {
                            self.diagnostics.push(
                                Diagnostic::error("invalid constant unsigned integer operation")
                                    .with_code("E0291")
                                    .with_label(span, "cannot evaluate at compile time"),
                            );
                            return None;
                        }
                    },
                    (ConstValue::Float(ab), ConstValue::Float(bb)) => {
                        let (a, b) = (f64::from_bits(ab), f64::from_bits(bb));
                        match op {
                            BinaryOp::Add => (lty, ConstValue::Float((a + b).to_bits())),
                            BinaryOp::Sub => (lty, ConstValue::Float((a - b).to_bits())),
                            BinaryOp::Mul => (lty, ConstValue::Float((a * b).to_bits())),
                            BinaryOp::Div => (lty, ConstValue::Float((a / b).to_bits())),
                            BinaryOp::Eq => (TyId::BOOL, ConstValue::Bool(a == b)),
                            BinaryOp::NotEq => (TyId::BOOL, ConstValue::Bool(a != b)),
                            BinaryOp::Lt => (TyId::BOOL, ConstValue::Bool(a < b)),
                            BinaryOp::LtEq => (TyId::BOOL, ConstValue::Bool(a <= b)),
                            BinaryOp::Gt => (TyId::BOOL, ConstValue::Bool(a > b)),
                            BinaryOp::GtEq => (TyId::BOOL, ConstValue::Bool(a >= b)),
                            _ => {
                                self.diagnostics.push(
                                    Diagnostic::error("invalid constant float operation")
                                        .with_code("E0291")
                                        .with_label(span, "cannot evaluate at compile time"),
                                );
                                return None;
                            }
                        }
                    }
                    (ConstValue::Bool(a), ConstValue::Bool(b)) => match op {
                        BinaryOp::And => (TyId::BOOL, ConstValue::Bool(a && b)),
                        BinaryOp::Or => (TyId::BOOL, ConstValue::Bool(a || b)),
                        BinaryOp::Eq => (TyId::BOOL, ConstValue::Bool(a == b)),
                        BinaryOp::NotEq => (TyId::BOOL, ConstValue::Bool(a != b)),
                        _ => {
                            self.diagnostics.push(
                                Diagnostic::error("invalid constant bool operation")
                                    .with_code("E0291")
                                    .with_label(span, "cannot evaluate at compile time"),
                            );
                            return None;
                        }
                    },
                    (ConstValue::Str(a), ConstValue::Str(b)) => match op {
                        BinaryOp::Add => (TyId::STRING, ConstValue::Str(format!("{a}{b}"))),
                        BinaryOp::Eq => (TyId::BOOL, ConstValue::Bool(a == b)),
                        BinaryOp::NotEq => (TyId::BOOL, ConstValue::Bool(a != b)),
                        _ => {
                            self.diagnostics.push(
                                Diagnostic::error("invalid constant string operation")
                                    .with_code("E0291")
                                    .with_label(span, "cannot evaluate at compile time"),
                            );
                            return None;
                        }
                    },
                    _ => {
                        self.diagnostics.push(
                            Diagnostic::error("mismatched operand types in constant expression")
                                .with_code("E0291")
                                .with_label(span, "incompatible constant operand types"),
                        );
                        return None;
                    }
                }
            }
            ExprKind::Call { callee, args } => {
                let arg_ids: Vec<_> = self.ast.expr_slice(args).to_vec();
                if let ExprKind::Ident(sym) = self.ast.expr_kind(callee)
                    && let Some(target_ty) = self.primitive_numeric_ty(sym)
                    && arg_ids.len() == 1
                {
                    let (_, val) = self.eval_const_expr(pkg, arg_ids[0], None, local_consts)?;
                    let casted = match val {
                        ConstValue::Int(v) => {
                            if self.types.is_float(target_ty) {
                                ConstValue::Float((v as f64).to_bits())
                            } else if self.types.is_unsigned_int(target_ty) {
                                ConstValue::Uint(v as u64)
                            } else {
                                ConstValue::Int(v)
                            }
                        }
                        ConstValue::Uint(v) => {
                            if self.types.is_float(target_ty) {
                                ConstValue::Float((v as f64).to_bits())
                            } else if self.types.is_unsigned_int(target_ty) {
                                ConstValue::Uint(v)
                            } else {
                                ConstValue::Int(v as i64)
                            }
                        }
                        ConstValue::Float(bits) => {
                            let f = f64::from_bits(bits);
                            if self.types.is_float(target_ty) {
                                ConstValue::Float(bits)
                            } else if self.types.is_unsigned_int(target_ty) {
                                ConstValue::Uint(f as u64)
                            } else {
                                ConstValue::Int(f as i64)
                            }
                        }
                        _ => {
                            self.diagnostics.push(
                                Diagnostic::error("cannot cast non-numeric value in constant")
                                    .with_code("E0291")
                                    .with_label(span, "expected numeric constant"),
                            );
                            return None;
                        }
                    };
                    (target_ty, casted)
                } else {
                    self.diagnostics.push(
                        Diagnostic::error("function call is not allowed in a constant expression")
                            .with_code("E0291")
                            .with_label(span, "expected a compile-time constant"),
                    );
                    return None;
                }
            }
            _ => {
                self.diagnostics.push(
                    Diagnostic::error("expected a compile-time constant expression")
                        .with_code("E0291")
                        .with_label(span, "cannot be evaluated at compile time"),
                );
                return None;
            }
        };

        if let Some(exp) = expected
            && exp != TyId::ERROR
            && raw.0 != exp
        {
            let exp_s = self.ty_name(exp);
            let got_s = self.ty_name(raw.0);
            self.diagnostics.push(
                Diagnostic::error(format!(
                    "mismatched constant type: expected `{exp_s}`, found `{got_s}`"
                ))
                .with_code("E0206")
                .with_label(span, format!("expected `{exp_s}`")),
            );
            return None;
        }
        Some(raw)
    }

    pub(crate) fn primitive_numeric_ty(&self, sym: Symbol) -> Option<TyId> {
        match self.interner.resolve(sym) {
            "int" => Some(TyId::INT),
            "uint" => Some(TyId::UINT),
            "i8" => Some(TyId::I8),
            "i16" => Some(TyId::I16),
            "i32" => Some(TyId::I32),
            "i64" => Some(TyId::I64),
            "u8" | "byte" => Some(TyId::U8),
            "u16" => Some(TyId::U16),
            "u32" => Some(TyId::U32),
            "u64" => Some(TyId::U64),
            "f32" => Some(TyId::F32),
            "f64" => Some(TyId::F64),
            _ => None,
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
