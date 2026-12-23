pub mod escape;
pub mod exhaust;
pub mod layout;
pub mod ty;

use std::collections::{HashMap, HashSet};

use mink_ast::{
    Ast, BinaryOp, DeclId, DeclKind, ExprId, ExprKind, IdxRange, PatternId, PatternKind,
    ReceiverKind, StmtId, StmtKind, TypeId, TypeKind, UnaryOp,
};
use mink_diagnostics::{Diagnostic, DiagnosticBag};
use mink_span::{Interner, Span, Symbol};

pub use escape::Storage;
pub use layout::{EnumLayout, TypeLayout, enum_layout_of, layout_of};
pub use ty::{
    EnumDef, EnumId, FieldDef, FuncId, LocalId, OwnerType, StructDef, StructId, TyId, TyKind,
    TypeArena, VariantDef,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Resolution {
    Local(LocalId),
    Func(FuncId),
    Struct(StructId),
    Enum(EnumId),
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
pub struct MethodCallInfo {
    pub func_id: FuncId,
    pub receiver_mode: ReceiverMode,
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
    pub owner: Option<OwnerType>,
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
        let base = match self.owner? {
            OwnerType::Struct(sid) => types.struct_ty(sid),
            OwnerType::Enum(eid) => types.enum_ty(eid),
        };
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
    pub functions: Vec<FuncSig>,
    pub decl_to_func: Vec<Option<FuncId>>,
    pub func_locals: Vec<Vec<LocalInfo>>,
    pub expr_types: Vec<TyId>,
    pub expr_resolutions: Vec<Option<Resolution>>,
    pub expr_fields: Vec<Option<FieldAccessInfo>>,
    pub expr_tuple_indices: Vec<Option<TupleIndexInfo>>,
    pub expr_method_calls: Vec<Option<MethodCallInfo>>,
    pub expr_enum_inits: Vec<Option<EnumInitInfo>>,
    pub expr_try: Vec<Option<TryInfo>>,
    pub pattern_resolutions: Vec<Option<ResolvedPattern>>,
    pub stmt_locals: Vec<Option<LocalId>>,
}

/// Runs name resolution, local HM/bidirectional type checking, cycle checks,
/// match exhaustiveness checks, and escape analysis over a parsed [`Ast`].
pub fn check_package(
    ast: &Ast,
    interner: &Interner,
    diagnostics: &mut DiagnosticBag,
) -> TypedPackage {
    let mut checker = PackageChecker {
        ast,
        interner,
        diagnostics,
        types: TypeArena::new(),
        structs: Vec::new(),
        enums: Vec::new(),
        type_by_name: HashMap::new(),
        methods: HashMap::new(),
        functions: Vec::new(),
        func_by_name: HashMap::new(),
        decl_to_func: vec![None; ast.decls.len()],
        func_locals: Vec::new(),
        expr_types: vec![TyId::ERROR; ast.exprs.len()],
        expr_resolutions: vec![None; ast.exprs.len()],
        expr_fields: vec![None; ast.exprs.len()],
        expr_tuple_indices: vec![None; ast.exprs.len()],
        expr_method_calls: vec![None; ast.exprs.len()],
        expr_enum_inits: vec![None; ast.exprs.len()],
        expr_try: vec![None; ast.exprs.len()],
        pattern_resolutions: vec![None; ast.patterns.len()],
        stmt_locals: vec![None; ast.stmts.len()],
    };
    checker.collect_types();
    checker.resolve_struct_fields();
    checker.resolve_enum_variants();
    layout::check_type_cycles(
        &checker.types,
        &checker.structs,
        &checker.enums,
        interner,
        checker.diagnostics,
    );
    checker.collect_functions_and_impls();
    checker.check_bodies();

    let mut pkg = TypedPackage {
        types: checker.types,
        structs: checker.structs,
        enums: checker.enums,
        functions: checker.functions,
        decl_to_func: checker.decl_to_func,
        func_locals: checker.func_locals,
        expr_types: checker.expr_types,
        expr_resolutions: checker.expr_resolutions,
        expr_fields: checker.expr_fields,
        expr_tuple_indices: checker.expr_tuple_indices,
        expr_method_calls: checker.expr_method_calls,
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

struct PackageChecker<'a> {
    ast: &'a Ast,
    interner: &'a Interner,
    diagnostics: &'a mut DiagnosticBag,
    types: TypeArena,
    structs: Vec<StructDef>,
    enums: Vec<EnumDef>,
    type_by_name: HashMap<Symbol, OwnerType>,
    methods: HashMap<(OwnerType, Symbol), FuncId>,
    functions: Vec<FuncSig>,
    func_by_name: HashMap<Symbol, FuncId>,
    decl_to_func: Vec<Option<FuncId>>,
    func_locals: Vec<Vec<LocalInfo>>,
    expr_types: Vec<TyId>,
    expr_resolutions: Vec<Option<Resolution>>,
    expr_fields: Vec<Option<FieldAccessInfo>>,
    expr_tuple_indices: Vec<Option<TupleIndexInfo>>,
    expr_method_calls: Vec<Option<MethodCallInfo>>,
    expr_enum_inits: Vec<Option<EnumInitInfo>>,
    expr_try: Vec<Option<TryInfo>>,
    pattern_resolutions: Vec<Option<ResolvedPattern>>,
    stmt_locals: Vec<Option<LocalId>>,
}

impl<'a> PackageChecker<'a> {
    fn owner_name(&self, owner: OwnerType) -> Symbol {
        match owner {
            OwnerType::Struct(sid) => self.structs[sid.index()].name,
            OwnerType::Enum(eid) => self.enums[eid.index()].name,
        }
    }

    fn owner_span(&self, owner: OwnerType) -> Span {
        match owner {
            OwnerType::Struct(sid) => self.structs[sid.index()].name_span,
            OwnerType::Enum(eid) => self.enums[eid.index()].name_span,
        }
    }

    fn collect_types(&mut self) {
        let top_level = self.ast.top_level.clone();
        for decl_id in top_level {
            match self.ast.decl_kind(decl_id) {
                DeclKind::Struct {
                    name, name_span, ..
                } => {
                    if let Some(&prev) = self.type_by_name.get(&name) {
                        let s = self.interner.resolve(name);
                        self.diagnostics.push(
                            Diagnostic::error(format!("duplicate type `{s}`"))
                                .with_code("E0221")
                                .with_label(name_span, format!("`{s}` redefined here"))
                                .with_secondary_label(
                                    self.owner_span(prev),
                                    "previous definition here",
                                ),
                        );
                        continue;
                    }
                    let id = StructId(self.structs.len() as u32);
                    self.structs.push(StructDef {
                        id,
                        decl: decl_id,
                        name,
                        name_span,
                        fields: Vec::new(),
                    });
                    self.type_by_name.insert(name, OwnerType::Struct(id));
                }
                DeclKind::Enum {
                    name, name_span, ..
                } => {
                    if let Some(&prev) = self.type_by_name.get(&name) {
                        let s = self.interner.resolve(name);
                        self.diagnostics.push(
                            Diagnostic::error(format!("duplicate type `{s}`"))
                                .with_code("E0221")
                                .with_label(name_span, format!("`{s}` redefined here"))
                                .with_secondary_label(
                                    self.owner_span(prev),
                                    "previous definition here",
                                ),
                        );
                        continue;
                    }
                    let id = EnumId(self.enums.len() as u32);
                    self.enums.push(EnumDef {
                        id,
                        decl: decl_id,
                        name,
                        name_span,
                        variants: Vec::new(),
                    });
                    self.type_by_name.insert(name, OwnerType::Enum(id));
                }
                _ => {}
            }
        }
    }

    fn resolve_struct_fields(&mut self) {
        let count = self.structs.len();
        for idx in 0..count {
            let decl_id = self.structs[idx].decl;
            let DeclKind::Struct { fields, .. } = self.ast.decl_kind(decl_id) else {
                continue;
            };
            let field_ids: Vec<_> = self.ast.field_slice(fields).to_vec();
            let mut seen: HashMap<Symbol, Span> = HashMap::new();
            let mut resolved = Vec::with_capacity(field_ids.len());

            for fid in field_ids {
                let fname = self.ast.fields.name()[fid.index()];
                let fname_span = self.ast.fields.name_span()[fid.index()];
                let fty_id = self.ast.fields.ty()[fid.index()];
                let fty = self.resolve_type(fty_id);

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
            let DeclKind::Enum { variants, .. } = self.ast.decl_kind(decl_id) else {
                continue;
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
                    .map(|t| self.resolve_type(t))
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
                    self.register_func(decl_id, None);
                }
                DeclKind::Impl {
                    target_name,
                    target_span,
                    methods,
                } => {
                    let Some(&owner) = self.type_by_name.get(&target_name) else {
                        let s = self.interner.resolve(target_name);
                        self.diagnostics.push(
                            Diagnostic::error(format!("cannot `impl` unknown type `{s}`"))
                                .with_code("E0223")
                                .with_label(target_span, "type not found in this package"),
                        );
                        continue;
                    };
                    let method_ids: Vec<DeclId> = self.ast.decl_slice(methods).to_vec();
                    for mid in method_ids {
                        self.register_func(mid, Some(owner));
                    }
                }
                DeclKind::Struct { .. } | DeclKind::Enum { .. } | DeclKind::Error => {}
            }
        }
    }

    fn register_func(&mut self, decl_id: DeclId, owner: Option<OwnerType>) {
        let DeclKind::Func {
            name,
            name_span,
            receiver,
            params,
            return_type,
            body,
        } = self.ast.decl_kind(decl_id)
        else {
            return;
        };

        if let Some(ow) = owner {
            if let Some(&prev_id) = self.methods.get(&(ow, name)) {
                let prev = &self.functions[prev_id.index()];
                let mname = self.interner.resolve(name);
                let tname = self.interner.resolve(self.owner_name(ow));
                self.diagnostics.push(
                    Diagnostic::error(format!("duplicate method `{mname}` on `{tname}`"))
                        .with_code("E0200")
                        .with_label(name_span, "redefined here")
                        .with_secondary_label(prev.name_span, "previous definition here"),
                );
                return;
            }
        } else if let Some(&prev_id) = self.func_by_name.get(&name) {
            let prev = &self.functions[prev_id.index()];
            let fn_name = self.interner.resolve(name);
            self.diagnostics.push(
                Diagnostic::error(format!("duplicate function `{fn_name}`"))
                    .with_code("E0200")
                    .with_label(name_span, format!("`{fn_name}` redefined here"))
                    .with_secondary_label(prev.name_span, "previous definition here"),
            );
            return;
        }

        let mut seen_params: HashMap<Symbol, Span> = HashMap::new();
        let mut param_sigs = Vec::new();
        let param_ids: Vec<_> = self.ast.param_slice(params).to_vec();
        for pid in param_ids {
            let pname = self.ast.params.name()[pid.index()];
            let pname_span = self.ast.params.name_span()[pid.index()];
            let pty_id = self.ast.params.ty()[pid.index()];
            let pty = self.resolve_type(pty_id);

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
            Some(ty_id) => (self.resolve_type(ty_id), self.ast.type_span(ty_id)),
            None => (TyId::UNIT, name_span),
        };

        let link_name = match owner {
            Some(ow) => format!(
                "{}__{}",
                self.interner.resolve(self.owner_name(ow)),
                self.interner.resolve(name)
            ),
            None => self.interner.resolve(name).to_owned(),
        };

        let id = FuncId(self.functions.len() as u32);
        self.functions.push(FuncSig {
            id,
            decl: decl_id,
            link_name,
            name,
            name_span,
            owner,
            receiver,
            params: param_sigs,
            return_ty,
            return_span,
            body,
        });
        if let Some(ow) = owner {
            self.methods.insert((ow, name), id);
        } else {
            self.func_by_name.insert(name, id);
        }
        self.decl_to_func[decl_id.index()] = Some(id);
        self.func_locals.push(Vec::new());
    }

    fn resolve_type(&mut self, id: TypeId) -> TyId {
        match self.ast.type_kind(id) {
            TypeKind::Named(sym) => match self.interner.resolve(sym) {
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
                    let span = self.ast.type_span(id);
                    self.diagnostics.push(
                        Diagnostic::error("`Option` requires 1 type argument")
                            .with_code("E0242")
                            .with_label(span, "expected `Option[T]`"),
                    );
                    TyId::ERROR
                }
                "Result" => {
                    let span = self.ast.type_span(id);
                    self.diagnostics.push(
                        Diagnostic::error("`Result` requires 2 type arguments")
                            .with_code("E0242")
                            .with_label(span, "expected `Result[T, E]`"),
                    );
                    TyId::ERROR
                }
                other => match self.type_by_name.get(&sym).copied() {
                    Some(OwnerType::Struct(sid)) => self.types.struct_ty(sid),
                    Some(OwnerType::Enum(eid)) => self.types.enum_ty(eid),
                    None => {
                        let span = self.ast.type_span(id);
                        self.diagnostics.push(
                            Diagnostic::error(format!("unknown type `{other}`"))
                                .with_code("E0202")
                                .with_label(span, "not found in this scope"),
                        );
                        TyId::ERROR
                    }
                },
            },
            TypeKind::Generic { name, args } => {
                let arg_ids: Vec<TypeId> = self.ast.type_slice(args).to_vec();
                let resolved_args: Vec<TyId> =
                    arg_ids.into_iter().map(|t| self.resolve_type(t)).collect();
                let span = self.ast.type_span(id);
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
                    other => {
                        self.diagnostics.push(
                            Diagnostic::error(format!("unknown generic type `{other}`"))
                                .with_code("E0202")
                                .with_label(span, "not a known generic type"),
                        );
                        TyId::ERROR
                    }
                }
            }
            TypeKind::Ptr(inner) => {
                let inner_ty = self.resolve_type(inner);
                if inner_ty == TyId::ERROR {
                    TyId::ERROR
                } else {
                    self.types.ptr(inner_ty)
                }
            }
            TypeKind::Tuple(range) => {
                let ids: Vec<TypeId> = self.ast.type_slice(range).to_vec();
                let elems: Vec<TyId> = ids.into_iter().map(|t| self.resolve_type(t)).collect();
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
            let body_checker = FnChecker {
                pkg: self,
                func: &func,
                scopes: vec![HashMap::new()],
                self_local: None,
                locals: Vec::new(),
                int_vars: Vec::new(),
                type_vars: Vec::new(),
                type_var_spans: Vec::new(),
                loop_depth: 0,
                touched_exprs: Vec::new(),
            };
            body_checker.check();
        }
    }

    fn ty_name(&self, id: TyId) -> String {
        self.types
            .display(id, &self.structs, &self.enums, self.interner)
    }
}

struct FnChecker<'a, 'b> {
    pkg: &'a mut PackageChecker<'b>,
    func: &'a FuncSig,
    scopes: Vec<HashMap<Symbol, LocalId>>,
    self_local: Option<LocalId>,
    locals: Vec<LocalInfo>,
    int_vars: Vec<Option<TyId>>,
    type_vars: Vec<Option<TyId>>,
    type_var_spans: Vec<Span>,
    loop_depth: u32,
    touched_exprs: Vec<ExprId>,
}

impl<'a, 'b> FnChecker<'a, 'b> {
    fn check(mut self) {
        if let Some(recv_ty) = self.func.receiver_ty(&mut self.pkg.types) {
            let recv_span = match self.func.receiver {
                ReceiverKind::Value(s) | ReceiverKind::Ptr(s) => s,
                ReceiverKind::None => self.func.name_span,
            };
            let lid = self.define_local(self.func.name, recv_ty, recv_span);
            self.self_local = Some(lid);
        }

        for &(name, ty, span) in &self.func.params {
            let lid = self.define_local(name, ty, span);
            self.scopes[0].insert(name, lid);
        }

        let returns = self.check_stmt(self.func.body);
        if self.func.return_ty != TyId::UNIT && self.func.return_ty != TyId::ERROR && !returns {
            let fn_name = self.pkg.interner.resolve(self.func.name);
            let ret_name = self.pkg.ty_name(self.func.return_ty);
            let body_span = self.pkg.ast.stmt_span(self.func.body);
            self.pkg.diagnostics.push(
                Diagnostic::error(format!(
                    "function `{fn_name}` does not return a value on all paths"
                ))
                .with_code("E0210")
                .with_label(
                    self.func.return_span,
                    format!("expected return type `{ret_name}`"),
                )
                .with_secondary_label(body_span, "control flow can reach end of function body")
                .with_help("add an explicit `return` statement (Mink has no implicit returns)"),
            );
        }

        // Default unconstrained integer literal vars to `int`.
        for i in 0..self.int_vars.len() {
            if self.int_vars[i].is_none() {
                self.int_vars[i] = Some(TyId::INT);
            }
        }
        // Check for unresolved general type variables (e.g. `x := None` with no type context).
        for i in 0..self.type_vars.len() {
            if self.type_vars[i].is_none() {
                let span = self.type_var_spans[i];
                self.pkg.diagnostics.push(
                    Diagnostic::error("cannot infer type")
                        .with_code("E0245")
                        .with_label(span, "type cannot be determined without more context")
                        .with_help("use this value in a typed return, parameter, or annotated context"),
                );
                self.type_vars[i] = Some(TyId::ERROR);
            }
        }
        for i in 0..self.locals.len() {
            let resolved = self.resolve_ty(self.locals[i].ty);
            self.locals[i].ty = resolved;
        }
        for i in 0..self.touched_exprs.len() {
            let eid = self.touched_exprs[i];
            let resolved = self.resolve_ty(self.pkg.expr_types[eid.index()]);
            self.pkg.expr_types[eid.index()] = resolved;
        }

        self.pkg.func_locals[self.func.id.index()] = self.locals;
    }

    fn define_local(&mut self, name: Symbol, ty: TyId, span: Span) -> LocalId {
        let id = LocalId(self.locals.len() as u32);
        self.locals.push(LocalInfo {
            id,
            name,
            ty,
            span,
            storage: Storage::Register,
        });
        id
    }

    fn lookup_local(&self, name: Symbol) -> Option<LocalId> {
        for scope in self.scopes.iter().rev() {
            if let Some(&id) = scope.get(&name) {
                return Some(id);
            }
        }
        None
    }

    fn fresh_int_var(&mut self) -> TyId {
        let id = self.int_vars.len() as u32;
        self.int_vars.push(None);
        self.pkg.types.int_var(id)
    }

    fn fresh_type_var(&mut self, span: Span) -> TyId {
        let id = self.type_vars.len() as u32;
        self.type_vars.push(None);
        self.type_var_spans.push(span);
        self.pkg.types.type_var(id)
    }

    fn resolve_ty(&mut self, ty: TyId) -> TyId {
        match self.pkg.types.kind(ty).clone() {
            TyKind::IntVar(v) => match self.int_vars[v as usize] {
                Some(next) if next != ty => self.resolve_ty(next),
                _ => ty,
            },
            TyKind::TypeVar(v) => match self.type_vars[v as usize] {
                Some(next) if next != ty => self.resolve_ty(next),
                _ => ty,
            },
            TyKind::Ptr(inner) => {
                let r = self.resolve_ty(inner);
                if r == inner {
                    ty
                } else {
                    self.pkg.types.ptr(r)
                }
            }
            TyKind::Option(inner) => {
                let r = self.resolve_ty(inner);
                if r == inner {
                    ty
                } else {
                    self.pkg.types.option_ty(r)
                }
            }
            TyKind::Result(ok, err) => {
                let ro = self.resolve_ty(ok);
                let re = self.resolve_ty(err);
                if ro == ok && re == err {
                    ty
                } else {
                    self.pkg.types.result_ty(ro, re)
                }
            }
            TyKind::Tuple(elems) => {
                let mut changed = false;
                let mut out = Vec::with_capacity(elems.len());
                for e in elems {
                    let r = self.resolve_ty(e);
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
            _ => ty,
        }
    }

    fn unify(&mut self, expected: TyId, actual: TyId) -> Result<TyId, (TyId, TyId)> {
        let a = self.resolve_ty(expected);
        let b = self.resolve_ty(actual);
        if a == b {
            return Ok(a);
        }
        if a == TyId::ERROR || b == TyId::ERROR {
            return Ok(TyId::ERROR);
        }
        match (self.pkg.types.kind(a).clone(), self.pkg.types.kind(b).clone()) {
            (TyKind::TypeVar(v), _) => {
                self.type_vars[v as usize] = Some(b);
                Ok(b)
            }
            (_, TyKind::TypeVar(v)) => {
                self.type_vars[v as usize] = Some(a);
                Ok(a)
            }
            (TyKind::IntVar(v), _) if self.pkg.types.is_integer(b) => {
                self.int_vars[v as usize] = Some(b);
                Ok(b)
            }
            (_, TyKind::IntVar(v)) if self.pkg.types.is_integer(a) => {
                self.int_vars[v as usize] = Some(a);
                Ok(a)
            }
            (TyKind::Ptr(pa), TyKind::Ptr(pb)) => {
                let inner = self.unify(pa, pb).map_err(|_| (a, b))?;
                Ok(self.pkg.types.ptr(inner))
            }
            (TyKind::Option(oa), TyKind::Option(ob)) => {
                let inner = self.unify(oa, ob).map_err(|_| (a, b))?;
                Ok(self.pkg.types.option_ty(inner))
            }
            (TyKind::Result(oa, ea), TyKind::Result(ob, eb)) => {
                let ok = self.unify(oa, ob).map_err(|_| (a, b))?;
                let err = self.unify(ea, eb).map_err(|_| (a, b))?;
                Ok(self.pkg.types.result_ty(ok, err))
            }
            (TyKind::Tuple(ea), TyKind::Tuple(eb)) if ea.len() == eb.len() => {
                let mut elems = Vec::with_capacity(ea.len());
                for (xa, xb) in ea.into_iter().zip(eb) {
                    elems.push(self.unify(xa, xb).map_err(|_| (a, b))?);
                }
                Ok(self.pkg.types.tuple(elems))
            }
            _ => Err((a, b)),
        }
    }

    fn check_stmt(&mut self, id: StmtId) -> bool {
        match self.pkg.ast.stmt_kind(id) {
            StmtKind::Block(range) => {
                self.scopes.push(HashMap::new());
                let stmts: Vec<StmtId> = self.pkg.ast.stmt_slice(range).to_vec();
                let mut definitely_returns = false;
                for sid in stmts {
                    if self.check_stmt(sid) {
                        definitely_returns = true;
                    }
                }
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

                if let Some(&prev_id) = self.scopes.last().and_then(|s| s.get(&name)) {
                    let prev_span = self.locals[prev_id.index()].span;
                    let s = self.pkg.interner.resolve(name);
                    self.pkg.diagnostics.push(
                        Diagnostic::error(format!("`{s}` is already declared in this block"))
                            .with_code("E0204")
                            .with_label(name_span, "redeclared here")
                            .with_secondary_label(prev_span, "first declared here")
                            .with_help(format!("use `{s} = ...` to assign to the existing variable")),
                    );
                }

                let lid = self.define_local(name, init_ty, name_span);
                if let Some(scope) = self.scopes.last_mut() {
                    scope.insert(name, lid);
                }
                self.pkg.stmt_locals[id.index()] = Some(lid);
                false
            }
            StmtKind::Assign { target, value } => {
                let target_ty = self.check_expr(target, None);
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
                if let Some(Resolution::Local(lid)) = self.pkg.expr_resolutions[target.index()] {
                    self.pkg.stmt_locals[id.index()] = Some(lid);
                }
                let expected = self.resolve_ty(target_ty);
                let val_ty = self.check_expr(value, Some(expected));
                if let Err((exp, got)) = self.unify(expected, val_ty) {
                    let val_span = self.pkg.ast.expr_span(value);
                    let target_span = self.pkg.ast.expr_span(target);
                    let exp_s = self.pkg.ty_name(exp);
                    let got_s = self.pkg.ty_name(got);
                    self.pkg.diagnostics.push(
                        Diagnostic::error(format!(
                            "mismatched types: expected `{exp_s}`, found `{got_s}`"
                        ))
                        .with_code("E0206")
                        .with_label(val_span, format!("expected `{exp_s}`, found `{got_s}`"))
                        .with_secondary_label(
                            target_span,
                            format!("assignment target has type `{exp_s}`"),
                        ),
                    );
                }
                false
            }
            StmtKind::Expr(expr) => {
                self.check_expr(expr, None);
                false
            }
            StmtKind::Defer { expr } => {
                let is_call = matches!(
                    self.pkg.ast.expr_kind(expr),
                    ExprKind::Call { .. } | ExprKind::MethodCall { .. }
                );
                self.check_expr(expr, None);
                if !is_call || self.pkg.expr_enum_inits[expr.index()].is_some() {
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
                if let Err((exp, got)) = self.unify(TyId::BOOL, cond_ty) {
                    let span = self.pkg.ast.expr_span(cond);
                    let exp_s = self.pkg.ty_name(exp);
                    let got_s = self.pkg.ty_name(got);
                    self.pkg.diagnostics.push(
                        Diagnostic::error(format!(
                            "`if` condition must be `bool`, found `{got_s}`"
                        ))
                        .with_code("E0207")
                        .with_label(span, format!("expected `{exp_s}`, found `{got_s}`")),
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
                let mut all_arms_return = !arm_ids.is_empty();

                for aid in arm_ids {
                    let pat = self.pkg.ast.match_arms.pattern()[aid.index()];
                    let body = self.pkg.ast.match_arms.body()[aid.index()];
                    self.scopes.push(HashMap::new());
                    self.check_pattern(pat, scrutinee_ty);
                    let arm_returns = self.check_stmt(body);
                    if !arm_returns {
                        all_arms_return = false;
                    }
                    self.scopes.pop();
                }

                let match_span = self.pkg.ast.stmt_span(id);
                let exhaustive = exhaust::check_exhaustiveness(
                    self.pkg.ast,
                    scrutinee_ty,
                    match_span,
                    arms,
                    &self.pkg.pattern_resolutions,
                    &self.pkg.types,
                    &self.pkg.enums,
                    self.pkg.interner,
                    self.pkg.diagnostics,
                );
                exhaustive && all_arms_return
            }
            StmtKind::For { cond, body } => {
                if let Some(c) = cond {
                    let cond_ty = self.check_expr(c, Some(TyId::BOOL));
                    if let Err((exp, got)) = self.unify(TyId::BOOL, cond_ty) {
                        let span = self.pkg.ast.expr_span(c);
                        let exp_s = self.pkg.ty_name(exp);
                        let got_s = self.pkg.ty_name(got);
                        self.pkg.diagnostics.push(
                            Diagnostic::error(format!(
                                "`for` condition must be `bool`, found `{got_s}`"
                            ))
                            .with_code("E0207")
                            .with_label(span, format!("expected `{exp_s}`, found `{got_s}`")),
                        );
                    }
                }
                self.loop_depth += 1;
                self.check_stmt(body);
                self.loop_depth -= 1;
                cond.is_none() && !self.contains_break(body)
            }
            StmtKind::Return(expr) => {
                let expected = self.func.return_ty;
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
                                self.func.name_span,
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
                                .with_label(stmt_span, format!("expected a value of type `{exp_s}`"))
                                .with_secondary_label(
                                    self.func.return_span,
                                    format!("return type `{exp_s}` declared here"),
                                ),
                        );
                    }
                    (exp, Some(e)) => {
                        let actual = self.check_expr(e, Some(exp));
                        if let Err((exp, got)) = self.unify(exp, actual) {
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
                                    self.func.return_span,
                                    format!("return type `{exp_s}` declared here"),
                                ),
                            );
                        }
                    }
                }
                true
            }
            StmtKind::Break => {
                if self.loop_depth == 0 {
                    let span = self.pkg.ast.stmt_span(id);
                    self.pkg.diagnostics.push(
                        Diagnostic::error("`break` used outside of a `for` loop")
                            .with_code("E0211")
                            .with_label(span, "not inside a loop"),
                    );
                }
                false
            }
            StmtKind::Continue => {
                if self.loop_depth == 0 {
                    let span = self.pkg.ast.stmt_span(id);
                    self.pkg.diagnostics.push(
                        Diagnostic::error("`continue` used outside of a `for` loop")
                            .with_code("E0211")
                            .with_label(span, "not inside a loop"),
                    );
                }
                false
            }
            StmtKind::Error => false,
        }
    }

    fn check_pattern(&mut self, pat_id: PatternId, expected_ty: TyId) {
        let expected_ty = self.resolve_ty(expected_ty);
        let span = self.pkg.ast.pattern_span(pat_id);
        match self.pkg.ast.pattern_kind(pat_id) {
            PatternKind::Wildcard => {
                self.pkg.pattern_resolutions[pat_id.index()] = Some(ResolvedPattern::Wildcard);
            }
            PatternKind::BoolLit(v) => {
                if let Err((exp, got)) = self.unify(expected_ty, TyId::BOOL) {
                    let exp_s = self.pkg.ty_name(exp);
                    let got_s = self.pkg.ty_name(got);
                    self.pkg.diagnostics.push(
                        Diagnostic::error(format!(
                            "mismatched pattern type: expected `{exp_s}`, found `{got_s}`"
                        ))
                        .with_code("E0206")
                        .with_label(span, format!("expected `{exp_s}`")),
                    );
                }
                self.pkg.pattern_resolutions[pat_id.index()] = Some(ResolvedPattern::BoolLit(v));
            }
            PatternKind::IntLit(v) => {
                let lit_ty = self.fresh_int_var();
                if let Err((exp, got)) = self.unify(expected_ty, lit_ty) {
                    let exp_s = self.pkg.ty_name(exp);
                    let got_s = self.pkg.ty_name(got);
                    self.pkg.diagnostics.push(
                        Diagnostic::error(format!(
                            "mismatched pattern type: expected `{exp_s}`, found `{got_s}`"
                        ))
                        .with_code("E0206")
                        .with_label(span, format!("expected `{exp_s}`")),
                    );
                }
                self.pkg.pattern_resolutions[pat_id.index()] = Some(ResolvedPattern::IntLit(v));
            }
            PatternKind::Ident(sym) => {
                // Disambiguate `None` (on `Option[T]`) vs variable binding.
                let name = self.pkg.interner.resolve(sym);
                if name == "None" && matches!(self.pkg.types.kind(expected_ty), TyKind::Option(_)) {
                    self.pkg.pattern_resolutions[pat_id.index()] = Some(ResolvedPattern::Variant {
                        variant_idx: 0,
                        sub_patterns: Vec::new(),
                    });
                    return;
                }
                // Also support matching unqualified unit variants of a user enum if matching that enum.
                if let TyKind::Enum(eid) = *self.pkg.types.kind(expected_ty)
                    && let Some((vidx, vdef)) = self.pkg.enums[eid.index()]
                        .variants
                        .iter()
                        .enumerate()
                        .find(|(_, v)| v.name == sym)
                {
                    if !vdef.fields.is_empty() {
                        let vfields = vdef.fields.len();
                        self.pkg.diagnostics.push(
                            Diagnostic::error(format!(
                                "variant `{name}` expects {vfields} payload binding(s)"
                            ))
                            .with_code("E0243")
                            .with_label(span, format!("expected `{name}(...)`")),
                        );
                    }
                    self.pkg.pattern_resolutions[pat_id.index()] = Some(ResolvedPattern::Variant {
                        variant_idx: vidx as u32,
                        sub_patterns: Vec::new(),
                    });
                    return;
                }

                let lid = self.define_local(sym, expected_ty, span);
                if let Some(scope) = self.scopes.last_mut() {
                    scope.insert(sym, lid);
                }
                self.pkg.pattern_resolutions[pat_id.index()] = Some(ResolvedPattern::Binding(lid));
            }
            PatternKind::Variant {
                enum_name,
                variant_name,
                variant_span,
                args,
            } => {
                let sub_ids: Vec<PatternId> = self.pkg.ast.pattern_slice(args).to_vec();
                let vname_str = self.pkg.interner.resolve(variant_name);

                let resolved = match self.pkg.types.kind(expected_ty).clone() {
                    TyKind::Option(inner) => {
                        if let Some(en) = enum_name
                            && self.pkg.interner.resolve(en) != "Option"
                        {
                            self.pkg.diagnostics.push(
                                Diagnostic::error(format!(
                                    "mismatched pattern: expected `Option`, found `{}`",
                                    self.pkg.interner.resolve(en)
                                ))
                                .with_code("E0206")
                                .with_label(span, "expected an `Option` variant"),
                            );
                            None
                        } else {
                            match vname_str {
                                "None" => Some((0u32, vec![])),
                                "Some" => Some((1u32, vec![inner])),
                                _ => {
                                    self.pkg.diagnostics.push(
                                        Diagnostic::error(format!(
                                            "`Option` has no variant `{vname_str}`"
                                        ))
                                        .with_code("E0244")
                                        .with_label(variant_span, "expected `Some` or `None`"),
                                    );
                                    None
                                }
                            }
                        }
                    }
                    TyKind::Result(ok, err) => {
                        if let Some(en) = enum_name
                            && self.pkg.interner.resolve(en) != "Result"
                        {
                            self.pkg.diagnostics.push(
                                Diagnostic::error(format!(
                                    "mismatched pattern: expected `Result`, found `{}`",
                                    self.pkg.interner.resolve(en)
                                ))
                                .with_code("E0206")
                                .with_label(span, "expected a `Result` variant"),
                            );
                            None
                        } else {
                            match vname_str {
                                "Ok" => Some((0u32, vec![ok])),
                                "Err" => Some((1u32, vec![err])),
                                _ => {
                                    self.pkg.diagnostics.push(
                                        Diagnostic::error(format!(
                                            "`Result` has no variant `{vname_str}`"
                                        ))
                                        .with_code("E0244")
                                        .with_label(variant_span, "expected `Ok` or `Err`"),
                                    );
                                    None
                                }
                            }
                        }
                    }
                    TyKind::Enum(eid) => {
                        let def = &self.pkg.enums[eid.index()];
                        if let Some(en) = enum_name
                            && en != def.name
                        {
                            let exp_s = self.pkg.interner.resolve(def.name);
                            let got_s = self.pkg.interner.resolve(en);
                            self.pkg.diagnostics.push(
                                Diagnostic::error(format!(
                                    "mismatched enum in pattern: expected `{exp_s}`, found `{got_s}`"
                                ))
                                .with_code("E0206")
                                .with_label(span, format!("expected variant of `{exp_s}`")),
                            );
                            None
                        } else if let Some((idx, vdef)) = def
                            .variants
                            .iter()
                            .enumerate()
                            .find(|(_, v)| v.name == variant_name)
                        {
                            Some((idx as u32, vdef.fields.clone()))
                        } else {
                            let ename = self.pkg.interner.resolve(def.name);
                            self.pkg.diagnostics.push(
                                Diagnostic::error(format!(
                                    "enum `{ename}` has no variant `{vname_str}`"
                                ))
                                .with_code("E0244")
                                .with_label(variant_span, "unknown variant"),
                            );
                            None
                        }
                    }
                    TyKind::Error => None,
                    _ => {
                        let exp_s = self.pkg.ty_name(expected_ty);
                        self.pkg.diagnostics.push(
                            Diagnostic::error(format!(
                                "cannot match variant `{vname_str}` against type `{exp_s}`"
                            ))
                            .with_code("E0206")
                            .with_label(span, format!("scrutinee has type `{exp_s}`")),
                        );
                        None
                    }
                };

                if let Some((variant_idx, field_tys)) = resolved {
                    if sub_ids.len() != field_tys.len() {
                        self.pkg.diagnostics.push(
                            Diagnostic::error(format!(
                                "variant `{vname_str}` has {} field(s), but pattern has {}",
                                field_tys.len(),
                                sub_ids.len()
                            ))
                            .with_code("E0243")
                            .with_label(span, format!("expected {} binding(s)", field_tys.len())),
                        );
                    }
                    for (i, &sub) in sub_ids.iter().enumerate() {
                        let fty = field_tys.get(i).copied().unwrap_or(TyId::ERROR);
                        self.check_pattern(sub, fty);
                    }
                    self.pkg.pattern_resolutions[pat_id.index()] = Some(ResolvedPattern::Variant {
                        variant_idx,
                        sub_patterns: sub_ids,
                    });
                }
            }
            PatternKind::Error => {}
        }
    }

    fn contains_break(&self, id: StmtId) -> bool {
        match self.pkg.ast.stmt_kind(id) {
            StmtKind::Break => true,
            StmtKind::Block(range) => self
                .pkg
                .ast
                .stmt_slice(range)
                .iter()
                .any(|&s| self.contains_break(s)),
            StmtKind::If {
                then_block,
                else_branch,
                ..
            } => {
                self.contains_break(then_block)
                    || else_branch.is_some_and(|eb| self.contains_break(eb))
            }
            StmtKind::Match { arms, .. } => self
                .pkg
                .ast
                .match_arm_slice(arms)
                .iter()
                .any(|&a| self.contains_break(self.pkg.ast.match_arms.body()[a.index()])),
            StmtKind::For { .. } => false,
            _ => false,
        }
    }

    fn is_addressable(&self, id: ExprId) -> bool {
        match self.pkg.ast.expr_kind(id) {
            ExprKind::Ident(_) | ExprKind::SelfValue => {
                matches!(self.pkg.expr_resolutions[id.index()], Some(Resolution::Local(_)))
            }
            ExprKind::Unary {
                op: UnaryOp::Deref, ..
            } => true,
            ExprKind::Field { base, .. } => {
                self.pkg.expr_fields[id.index()].is_some_and(|f| f.auto_deref_count > 0)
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
        let ty = match self.pkg.ast.expr_kind(id) {
            ExprKind::IntLit(_) => match expected.map(|t| self.resolve_ty(t)) {
                Some(t) if self.pkg.types.is_integer(t) => t,
                _ => self.fresh_int_var(),
            },
            ExprKind::BoolLit(_) => TyId::BOOL,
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
            ExprKind::Ident(sym) => self.check_ident(id, sym, expected),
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
                    elem_tys.push(self.check_expr(eid, exp_i));
                }
                if elem_tys.contains(&TyId::ERROR) {
                    TyId::ERROR
                } else {
                    self.pkg.types.tuple(elem_tys)
                }
            }
            ExprKind::StructLit {
                name,
                name_span,
                fields,
            } => self.check_struct_lit(id, name, name_span, fields),
            ExprKind::Field {
                base,
                field,
                field_span,
            } => self.check_field_access(id, base, field, field_span),
            ExprKind::TupleIndex {
                base,
                index,
                index_span,
            } => self.check_tuple_index(id, base, index, index_span),
            ExprKind::MethodCall {
                receiver,
                method,
                method_span,
                args,
            } => self.check_method_call(id, receiver, method, method_span, args),
            ExprKind::Unary { op, operand } => self.check_unary(op, operand, expected),
            ExprKind::Binary { op, lhs, rhs } => self.check_binary(id, op, lhs, rhs, expected),
            ExprKind::Call { callee, args } => self.check_call(id, callee, args, expected),
            ExprKind::Try(inner) => self.check_try(id, inner),
            ExprKind::Error => TyId::ERROR,
        };

        self.pkg.expr_types[id.index()] = ty;
        self.touched_exprs.push(id);
        ty
    }

    fn check_ident(&mut self, id: ExprId, sym: Symbol, expected: Option<TyId>) -> TyId {
        if let Some(lid) = self.lookup_local(sym) {
            self.pkg.expr_resolutions[id.index()] = Some(Resolution::Local(lid));
            return self.resolve_ty(self.locals[lid.index()].ty);
        }

        // Universe prelude unit constructor `None` -> `Option[T]`
        if self.pkg.interner.resolve(sym) == "None" {
            self.pkg.expr_enum_inits[id.index()] = Some(EnumInitInfo { variant_idx: 0 });
            let span = self.pkg.ast.expr_span(id);
            let inner = match expected.map(|e| self.resolve_ty(e)) {
                Some(exp) => match *self.pkg.types.kind(exp) {
                    TyKind::Option(t) => t,
                    _ => self.fresh_type_var(span),
                },
                None => self.fresh_type_var(span),
            };
            return self.pkg.types.option_ty(inner);
        }

        if let Some(&fid) = self.pkg.func_by_name.get(&sym) {
            self.pkg.expr_resolutions[id.index()] = Some(Resolution::Func(fid));
            return TyId::ERROR;
        }
        if let Some(&ow) = self.pkg.type_by_name.get(&sym) {
            self.pkg.expr_resolutions[id.index()] = Some(match ow {
                OwnerType::Struct(sid) => Resolution::Struct(sid),
                OwnerType::Enum(eid) => Resolution::Enum(eid),
            });
            return TyId::ERROR;
        }

        let name = self.pkg.interner.resolve(sym);
        let span = self.pkg.ast.expr_span(id);
        self.pkg.diagnostics.push(
            Diagnostic::error(format!("cannot find `{name}` in this scope"))
                .with_code("E0205")
                .with_label(span, "not found in this scope"),
        );
        TyId::ERROR
    }

    fn check_try(&mut self, expr_id: ExprId, inner: ExprId) -> TyId {
        let inner_ty = self.check_expr(inner, None);
        let inner_ty = self.resolve_ty(inner_ty);
        let span = self.pkg.ast.expr_span(expr_id);
        let fn_ret = self.func.return_ty;

        if inner_ty == TyId::ERROR {
            return TyId::ERROR;
        }

        match self.pkg.types.kind(inner_ty).clone() {
            TyKind::Option(ok_ty) => {
                if !matches!(self.pkg.types.kind(fn_ret), TyKind::Option(_) | TyKind::Error) {
                    let ret_s = self.pkg.ty_name(fn_ret);
                    self.pkg.diagnostics.push(
                        Diagnostic::error(format!(
                            "cannot use `?` on `Option` in a function returning `{ret_s}`"
                        ))
                        .with_code("E0247")
                        .with_label(span, "`?` requires enclosing function to return `Option[...]`")
                        .with_secondary_label(
                            self.func.return_span,
                            format!("function returns `{ret_s}`"),
                        ),
                    );
                    return TyId::ERROR;
                }
                self.pkg.expr_try[expr_id.index()] = Some(TryInfo { is_option: true });
                ok_ty
            }
            TyKind::Result(ok_ty, err_ty) => match self.pkg.types.kind(fn_ret).clone() {
                TyKind::Result(_, fn_err_ty) => {
                    if let Err((exp, got)) = self.unify(fn_err_ty, err_ty) {
                        let exp_s = self.pkg.ty_name(exp);
                        let got_s = self.pkg.ty_name(got);
                        self.pkg.diagnostics.push(
                            Diagnostic::error(format!(
                                "incompatible error type for `?`: expected `{exp_s}`, found `{got_s}`"
                            ))
                            .with_code("E0247")
                            .with_label(span, format!("error type `{got_s}` does not match `{exp_s}`"))
                            .with_secondary_label(
                                self.func.return_span,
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
                        .with_secondary_label(
                            self.func.return_span,
                            format!("function returns `{ret_s}`"),
                        ),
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
                    .with_label(span, format!("expected `Option[T]` or `Result[T, E]`, found `{got_s}`")),
                );
                TyId::ERROR
            }
        }
    }

    fn check_struct_lit(
        &mut self,
        expr_id: ExprId,
        name: Symbol,
        name_span: Span,
        fields: IdxRange<mink_ast::FieldInitId>,
    ) -> TyId {
        let init_ids: Vec<_> = self.pkg.ast.field_init_slice(fields).to_vec();
        let Some(OwnerType::Struct(sid)) = self.pkg.type_by_name.get(&name).copied() else {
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
                let actual = self.check_expr(val_expr, Some(fdef.ty));
                if let Err((exp, got)) = self.unify(fdef.ty, actual) {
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

        self.pkg.types.struct_ty(sid)
    }

    fn check_field_access(
        &mut self,
        expr_id: ExprId,
        base: ExprId,
        field: Symbol,
        field_span: Span,
    ) -> TyId {
        // Qualified unit enum variant: `EnumName.Variant`
        if let ExprKind::Ident(sym) = self.pkg.ast.expr_kind(base)
            && self.lookup_local(sym).is_none()
            && let Some(OwnerType::Enum(eid)) = self.pkg.type_by_name.get(&sym).copied()
        {
            self.pkg.expr_resolutions[base.index()] = Some(Resolution::Enum(eid));
            let def = self.pkg.enums[eid.index()].clone();
            if let Some((idx, vdef)) = def.variants.iter().enumerate().find(|(_, v)| v.name == field)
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
                return self.pkg.types.enum_ty(eid);
            } else {
                let en = self.pkg.interner.resolve(def.name);
                let vn = self.pkg.interner.resolve(field);
                self.pkg.diagnostics.push(
                    Diagnostic::error(format!("enum `{en}` has no variant `{vn}`"))
                        .with_code("E0244")
                        .with_label(field_span, "unknown variant")
                        .with_secondary_label(def.name_span, "enum defined here"),
                );
                return TyId::ERROR;
            }
        }

        let base_ty = self.check_expr(base, None);
        let mut cur = self.resolve_ty(base_ty);
        if cur == TyId::ERROR {
            return TyId::ERROR;
        }

        let mut derefs = 0u8;
        while let Some(inner) = self.pkg.types.pointee(cur) {
            derefs += 1;
            cur = self.resolve_ty(inner);
        }

        let TyKind::Struct(sid) = *self.pkg.types.kind(cur) else {
            let cur_s = self.pkg.ty_name(base_ty);
            let fs = self.pkg.interner.resolve(field);
            self.pkg.diagnostics.push(
                Diagnostic::error(format!("cannot access field `{fs}` on type `{cur_s}`"))
                    .with_code("E0230")
                    .with_label(field_span, "not a struct or pointer to struct"),
            );
            return TyId::ERROR;
        };

        let def = &self.pkg.structs[sid.index()];
        if let Some((idx, fdef)) = def.fields.iter().enumerate().find(|(_, f)| f.name == field) {
            self.pkg.expr_fields[expr_id.index()] = Some(FieldAccessInfo {
                struct_id: sid,
                field_idx: idx as u32,
                auto_deref_count: derefs,
            });
            fdef.ty
        } else {
            let fs = self.pkg.interner.resolve(field);
            let ss = self.pkg.interner.resolve(def.name);
            let def_span = def.name_span;
            self.pkg.diagnostics.push(
                Diagnostic::error(format!("no field `{fs}` on struct `{ss}`"))
                    .with_code("E0228")
                    .with_label(field_span, "unknown field")
                    .with_secondary_label(def_span, "struct defined here"),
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
        while let Some(inner) = self.pkg.types.pointee(cur) {
            derefs += 1;
            cur = self.resolve_ty(inner);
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
                Diagnostic::error(format!(
                    "tuple index `{index}` out of bounds for `{cur_s}`"
                ))
                .with_code("E0232")
                .with_label(
                    index_span,
                    format!("tuple has only {} element(s)", elems.len()),
                ),
            );
            TyId::ERROR
        }
    }

    fn check_method_call(
        &mut self,
        call_id: ExprId,
        receiver: ExprId,
        method: Symbol,
        method_span: Span,
        args: IdxRange<ExprId>,
    ) -> TyId {
        let arg_ids: Vec<ExprId> = self.pkg.ast.expr_slice(args).to_vec();

        // Check for static associated call `TypeName.Method(...)` OR enum constructor `EnumName.Variant(...)`.
        if let ExprKind::Ident(sym) = self.pkg.ast.expr_kind(receiver)
            && self.lookup_local(sym).is_none()
            && let Some(owner) = self.pkg.type_by_name.get(&sym).copied()
        {
            self.pkg.expr_resolutions[receiver.index()] = Some(match owner {
                OwnerType::Struct(sid) => Resolution::Struct(sid),
                OwnerType::Enum(eid) => Resolution::Enum(eid),
            });

            // Enum payload variant constructor: `Enum.Variant(args...)`
            if let OwnerType::Enum(eid) = owner {
                let def = self.pkg.enums[eid.index()].clone();
                if let Some((vidx, vdef)) =
                    def.variants.iter().enumerate().find(|(_, v)| v.name == method)
                {
                    if arg_ids.len() != vdef.fields.len() {
                        let vn = self.pkg.interner.resolve(method);
                        let call_span = self.pkg.ast.expr_span(call_id);
                        self.pkg.diagnostics.push(
                            Diagnostic::error(format!(
                                "variant `{vn}` expects {} argument(s), found {}",
                                vdef.fields.len(),
                                arg_ids.len()
                            ))
                            .with_code("E0243")
                            .with_label(call_span, format!("expected {} argument(s)", vdef.fields.len()))
                            .with_secondary_label(vdef.name_span, "variant defined here"),
                        );
                    }
                    for (i, arg_id) in arg_ids.into_iter().enumerate() {
                        let expected = vdef.fields.get(i).copied();
                        let actual = self.check_expr(arg_id, expected);
                        if let Some(exp) = expected
                            && let Err((exp, got)) = self.unify(exp, actual)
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
                    return self.pkg.types.enum_ty(eid);
                }
            }

            let Some(&fid) = self.pkg.methods.get(&(owner, method)) else {
                let ts = self.pkg.interner.resolve(sym);
                let ms = self.pkg.interner.resolve(method);
                self.pkg.diagnostics.push(
                    Diagnostic::error(format!("no associated function or variant `{ms}` on `{ts}`"))
                        .with_code("E0233")
                        .with_label(method_span, "not found on this type"),
                );
                for a in arg_ids {
                    self.check_expr(a, None);
                }
                return TyId::ERROR;
            };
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
            self.pkg.expr_method_calls[call_id.index()] = Some(MethodCallInfo {
                func_id: fid,
                receiver_mode: ReceiverMode::Static,
            });
            return self.check_call_args(call_id, &target, arg_ids);
        }

        let recv_ty = self.check_expr(receiver, None);
        let recv_ty = self.resolve_ty(recv_ty);
        if recv_ty == TyId::ERROR {
            for a in arg_ids {
                self.check_expr(a, None);
            }
            return TyId::ERROR;
        }

        let (owner, recv_is_ptr) = match *self.pkg.types.kind(recv_ty) {
            TyKind::Struct(sid) => (OwnerType::Struct(sid), false),
            TyKind::Enum(eid) => (OwnerType::Enum(eid), false),
            TyKind::Ptr(inner) => match *self.pkg.types.kind(inner) {
                TyKind::Struct(sid) => (OwnerType::Struct(sid), true),
                TyKind::Enum(eid) => (OwnerType::Enum(eid), true),
                _ => {
                    let s = self.pkg.ty_name(recv_ty);
                    self.pkg.diagnostics.push(
                        Diagnostic::error(format!("cannot call method on `{s}`"))
                            .with_code("E0233")
                            .with_label(method_span, "receiver is not a struct or enum"),
                    );
                    for a in arg_ids {
                        self.check_expr(a, None);
                    }
                    return TyId::ERROR;
                }
            },
            _ => {
                let s = self.pkg.ty_name(recv_ty);
                self.pkg.diagnostics.push(
                    Diagnostic::error(format!("cannot call method on `{s}`"))
                        .with_code("E0233")
                        .with_label(method_span, "receiver is not a struct or enum"),
                );
                for a in arg_ids {
                    self.check_expr(a, None);
                }
                return TyId::ERROR;
            }
        };

        let Some(&fid) = self.pkg.methods.get(&(owner, method)) else {
            let ts = self.pkg.interner.resolve(self.pkg.owner_name(owner));
            let ms = self.pkg.interner.resolve(method);
            self.pkg.diagnostics.push(
                Diagnostic::error(format!("no method named `{ms}` found for type `{ts}`"))
                    .with_code("E0233")
                    .with_label(method_span, "method not found"),
            );
            for a in arg_ids {
                self.check_expr(a, None);
            }
            return TyId::ERROR;
        };

        let target = self.pkg.functions[fid.index()].clone();
        let receiver_mode = match (target.receiver, recv_is_ptr) {
            (ReceiverKind::None, _) => {
                let ms = self.pkg.interner.resolve(method);
                let ts = self.pkg.interner.resolve(self.pkg.owner_name(owner));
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
        };

        self.pkg.expr_method_calls[call_id.index()] = Some(MethodCallInfo {
            func_id: fid,
            receiver_mode,
        });
        self.check_call_args(call_id, &target, arg_ids)
    }

    fn check_unary(&mut self, op: UnaryOp, operand: ExprId, expected: Option<TyId>) -> TyId {
        match op {
            UnaryOp::Neg => {
                let inner = self.check_expr(operand, expected);
                let inner = self.resolve_ty(inner);
                if inner != TyId::ERROR && !self.pkg.types.is_signed_int(inner) {
                    let span = self.pkg.ast.expr_span(operand);
                    let s = self.pkg.ty_name(inner);
                    self.pkg.diagnostics.push(
                        Diagnostic::error(format!("cannot apply unary `-` to type `{s}`"))
                            .with_code("E0212")
                            .with_label(span, "expected a signed integer"),
                    );
                    TyId::ERROR
                } else {
                    inner
                }
            }
            UnaryOp::Not => {
                let inner = self.check_expr(operand, Some(TyId::BOOL));
                if let Err((exp, got)) = self.unify(TyId::BOOL, inner) {
                    let span = self.pkg.ast.expr_span(operand);
                    let exp_s = self.pkg.ty_name(exp);
                    let got_s = self.pkg.ty_name(got);
                    self.pkg.diagnostics.push(
                        Diagnostic::error(format!("cannot apply unary `!` to type `{got_s}`"))
                            .with_code("E0212")
                            .with_label(span, format!("expected `{exp_s}`, found `{got_s}`")),
                    );
                    TyId::ERROR
                } else {
                    TyId::BOOL
                }
            }
            UnaryOp::AddrOf => {
                let expected_inner = expected.and_then(|e| self.pkg.types.pointee(e));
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
                if let Some(pointee) = self.pkg.types.pointee(inner) {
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
                match self.unify(lt, rt) {
                    Ok(unified) => {
                        let unified = self.resolve_ty(unified);
                        if unified != TyId::ERROR && !self.pkg.types.is_integer(unified) {
                            let s = self.pkg.ty_name(unified);
                            self.pkg.diagnostics.push(
                                Diagnostic::error(format!("cannot apply `{}` to `{s}`", op.as_str()))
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
            BinaryOp::Lt | BinaryOp::LtEq | BinaryOp::Gt | BinaryOp::GtEq => {
                let lt = self.check_expr(lhs, None);
                let l_res = self.resolve_ty(lt);
                let rt = self.check_expr(rhs, Some(l_res));
                match self.unify(lt, rt) {
                    Ok(unified) => {
                        let unified = self.resolve_ty(unified);
                        if unified != TyId::ERROR && !self.pkg.types.is_integer(unified) {
                            let s = self.pkg.ty_name(unified);
                            self.pkg.diagnostics.push(
                                Diagnostic::error(format!(
                                    "cannot compare `{s}` with `{}`",
                                    op.as_str()
                                ))
                                .with_code("E0213")
                                .with_label(span, "expected ordered integer operands"),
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
                if let Err((a, b)) = self.unify(lt, rt) {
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
                TyId::BOOL
            }
            BinaryOp::And | BinaryOp::Or => {
                let lt = self.check_expr(lhs, Some(TyId::BOOL));
                if let Err((exp, got)) = self.unify(TyId::BOOL, lt) {
                    let exp_s = self.pkg.ty_name(exp);
                    let got_s = self.pkg.ty_name(got);
                    self.pkg.diagnostics.push(
                        Diagnostic::error(format!(
                            "logical `{}` requires `bool`, found `{got_s}`",
                            op.as_str()
                        ))
                        .with_code("E0213")
                        .with_label(
                            self.pkg.ast.expr_span(lhs),
                            format!("expected `{exp_s}`, found `{got_s}`"),
                        ),
                    );
                }
                let rt = self.check_expr(rhs, Some(TyId::BOOL));
                if let Err((exp, got)) = self.unify(TyId::BOOL, rt) {
                    let exp_s = self.pkg.ty_name(exp);
                    let got_s = self.pkg.ty_name(got);
                    self.pkg.diagnostics.push(
                        Diagnostic::error(format!(
                            "logical `{}` requires `bool`, found `{got_s}`",
                            op.as_str()
                        ))
                        .with_code("E0213")
                        .with_label(
                            self.pkg.ast.expr_span(rhs),
                            format!("expected `{exp_s}`, found `{got_s}`"),
                        ),
                    );
                }
                TyId::BOOL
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

        // Built-in prelude Option/Result constructors: `Some(x)`, `Ok(x)`, `Err(e)`.
        if let ExprKind::Ident(sym) = self.pkg.ast.expr_kind(callee)
            && self.lookup_local(sym).is_none()
            && !self.pkg.func_by_name.contains_key(&sym)
        {
            let name = self.pkg.interner.resolve(sym);
            let call_span = self.pkg.ast.expr_span(call_id);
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
                    let inner = self.check_expr(arg_ids[0], exp_inner);
                    self.pkg.expr_enum_inits[call_id.index()] = Some(EnumInitInfo { variant_idx: 1 });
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
                    let ok = self.check_expr(arg_ids[0], exp_ok);
                    let err = exp_err.unwrap_or_else(|| self.fresh_type_var(call_span));
                    self.pkg.expr_enum_inits[call_id.index()] = Some(EnumInitInfo { variant_idx: 0 });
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
                    let err = self.check_expr(arg_ids[0], exp_err);
                    let ok = exp_ok.unwrap_or_else(|| self.fresh_type_var(call_span));
                    self.pkg.expr_enum_inits[call_id.index()] = Some(EnumInitInfo { variant_idx: 1 });
                    return self.pkg.types.result_ty(ok, err);
                }
                _ => {}
            }
        }

        let func_id = match self.pkg.ast.expr_kind(callee) {
            ExprKind::Ident(sym) => match self.pkg.func_by_name.get(&sym).copied() {
                Some(fid) => {
                    self.pkg.expr_resolutions[callee.index()] = Some(Resolution::Func(fid));
                    fid
                }
                None => {
                    let name = self.pkg.interner.resolve(sym);
                    self.pkg.diagnostics.push(
                        Diagnostic::error(format!("cannot find function `{name}` in this scope"))
                            .with_code("E0205")
                            .with_label(callee_span, "not found in this scope"),
                    );
                    for arg in arg_ids {
                        self.check_expr(arg, None);
                    }
                    return TyId::ERROR;
                }
            },
            ExprKind::Error => {
                for arg in arg_ids {
                    self.check_expr(arg, None);
                }
                return TyId::ERROR;
            }
            _ => {
                self.check_expr(callee, None);
                self.pkg.diagnostics.push(
                    Diagnostic::error("expression is not callable")
                        .with_code("E0214")
                        .with_label(callee_span, "expected a function name"),
                );
                for arg in arg_ids {
                    self.check_expr(arg, None);
                }
                return TyId::ERROR;
            }
        };

        let target = self.pkg.functions[func_id.index()].clone();
        self.pkg.expr_resolutions[call_id.index()] = Some(Resolution::Func(func_id));
        self.check_call_args(call_id, &target, arg_ids)
    }

    fn check_call_args(&mut self, call_id: ExprId, target: &FuncSig, arg_ids: Vec<ExprId>) -> TyId {
        if arg_ids.len() != target.params.len() {
            let fn_name = self.pkg.interner.resolve(target.name);
            let call_span = self.pkg.ast.expr_span(call_id);
            self.pkg.diagnostics.push(
                Diagnostic::error(format!(
                    "function `{fn_name}` expects {} argument(s), found {}",
                    target.params.len(),
                    arg_ids.len()
                ))
                .with_code("E0215")
                .with_label(
                    call_span,
                    format!("expected {} argument(s)", target.params.len()),
                )
                .with_secondary_label(target.name_span, "function defined here"),
            );
        }

        for (i, arg_id) in arg_ids.into_iter().enumerate() {
            let expected = target.params.get(i).map(|(_, ty, _)| *ty);
            let actual = self.check_expr(arg_id, expected);
            if let Some(exp) = expected
                && let Err((exp, got)) = self.unify(exp, actual)
            {
                let arg_span = self.pkg.ast.expr_span(arg_id);
                let param_span = target.params[i].2;
                let exp_s = self.pkg.ty_name(exp);
                let got_s = self.pkg.ty_name(got);
                self.pkg.diagnostics.push(
                    Diagnostic::error(format!(
                        "mismatched argument type: expected `{exp_s}`, found `{got_s}`"
                    ))
                    .with_code("E0206")
                    .with_label(arg_span, format!("expected `{exp_s}`, found `{got_s}`"))
                    .with_secondary_label(param_span, format!("parameter expects `{exp_s}`")),
                );
            }
        }

        target.return_ty
    }
}
