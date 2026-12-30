pub mod body;
pub mod escape;
pub mod exhaust;
pub mod headers;
pub mod iface;
pub mod patterns;

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, HashSet, VecDeque};

use mink_ast::{
    Ast, AttrKind, DeclId, DeclKind, ExprId, ExprKind, IdxRange, PatternId, ReceiverKind,
    SelectArmKind, StmtId, StmtKind, TypeId, TypeKind, TypeParamId,
};
use mink_diagnostics::{Diagnostic, DiagnosticBag};
use mink_span::{FileId, Interner, PkgId, Span, Symbol, SyntaxContext};

pub use headers::{HeaderConstDep, PackageHeaders, check_package_headers_for_stripping};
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

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TypeAliasId(pub u32);

impl TypeAliasId {
    #[inline]
    pub const fn index(self) -> usize {
        self.0 as usize
    }
}

#[derive(Debug, Clone)]
pub struct TypeAliasDef {
    pub id: TypeAliasId,
    pub pkg: PkgId,
    pub decl: DeclId,
    pub name: Symbol,
    pub name_span: Span,
    pub type_params: Vec<TypeParamDef>,
    pub target: TyId,
    pub target_span: Span,
}

#[derive(Debug, Clone)]
pub struct ConstDef {
    pub id: ConstId,
    pub pkg: PkgId,
    pub decl: DeclId,
    pub name: Symbol,
    pub name_span: Span,
    pub ty: TyId,
    pub value: ConstValue,
}

#[derive(Debug, Clone)]
pub struct GlobalDef {
    pub id: GlobalId,
    pub pkg: PkgId,
    pub decl: DeclId,
    pub link_name: String,
    pub name: Symbol,
    pub name_span: Span,
    pub ty: TyId,
    /// Span of the explicit type annotation if present, otherwise `name_span`.
    pub ty_span: Span,
    pub is_exported: bool,
    /// `None` only when an uninitialized `var Name T` triggered `E0290`.
    pub init: Option<ExprId>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CaptureSource {
    Local(LocalId),
    OuterCapture(u32),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CaptureInfo {
    pub source: CaptureSource,
    /// Value type `T` of the captured variable.
    pub ty: TyId,
    /// Hidden local in the closure's `func_locals`: `*T` when `!by_val`, or `T` directly when `by_val`.
    pub local_in_closure: LocalId,
    /// True when the captured scalar/handle variable is never mutated or address-taken and can be
    /// copied by value straight into the closure env without allocating a GC heap cell.
    pub by_val: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Resolution {
    Local(LocalId),
    Capture {
        cap_ptr_local: LocalId,
        capture_idx: u32,
    },
    Const(ConstId),
    Global(GlobalId),
    Func(FuncId),
    Struct(StructId),
    Enum(EnumId),
    Newtype(NewtypeId),
    TypeAlias(TypeAliasId),
    Interface(InterfaceId),
    Package(PkgId),
}

/// Semantic target resolved for an AST [`TypeId`] node (for LSP hover,
/// go-to-definition, and completions).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TypeResolution {
    /// Primitive, generic builtin (`Option[T]`, `Result[T, E]`), or compound
    /// type (`*T`, `[]T`, `[N]T`, `map[K]V`, `chan T`, `fn(...)`, `(A, B)`).
    Builtin(TyId),
    Struct(StructId),
    Enum(EnumId),
    Newtype(NewtypeId),
    TypeAlias(TypeAliasId),
    Interface(InterfaceId),
    TypeParam {
        index: u32,
        name: Symbol,
        decl_span: Span,
    },
    SelfType(TyId),
    Assoc {
        base: TyId,
        interface: InterfaceId,
        name: Symbol,
    },
    /// Package qualifier `base` in `pkg.Type` or `pkg.Interface` (`TypeKind::Assoc`).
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
    IdentityCast(TyId),
    StrToBytes,
    StrToRunes,
    BytesToStr,
    RunesToStr,
    RuneToStr,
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
        src_interface: InterfaceId,
        interface: InterfaceId,
        super_slot: Option<u32>,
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
        /// Declaring interface owning `methods[method_idx]`.
        interface: InterfaceId,
        /// Index into `interfaces[interface].methods`.
        method_idx: u32,
        /// Static interface type of the receiver when calling an inherited superinterface method
        /// (e.g., `Some(ReadWriter)` when calling `rw.Read()`); `None` for own methods.
        upcast_from: Option<InterfaceId>,
        /// Super-vtable slot index on `upcast_from` pointing to `interface`; `None` for own methods.
        super_slot: Option<u32>,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MethodCallInfo {
    pub dispatch: MethodDispatch,
    pub receiver_mode: ReceiverMode,
}

/// Indexing semantics for a nested [`ValueIndexExpr::Index`] operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ValueIndexOpKind {
    SliceOrArray { elem_ty: TyId },
    String,
    Map { key_ty: TyId, val_ty: TyId },
}

/// Recursive resolved runtime value expression reconstructed from a single bracketed
/// `TypeId` when `ExprKind::GenericInst` (`xs[a[int]]`, `xs[(s.A[int])]`, `m[*string]`)
/// or `ExprKind::MethodCall` (`h.Fs[(a[int])](41)`, `p.Handlers[G.Idx](5)`) disambiguates
/// from a generic type argument to a runtime value index.
#[derive(Debug, Clone, PartialEq)]
pub enum ValueIndexExpr {
    /// Local variable, closure capture, or package global.
    Var { res: Resolution, ty: TyId },
    /// Compile-time constant (local or package-level).
    Const {
        res: Option<Resolution>,
        value: ConstValue,
        ty: TyId,
    },
    /// Struct field access (`base.Field`), paired with `base_ty` and `field_ty` so MIR can
    /// substitute generics and deep-peel newtypes before projecting/dereferencing.
    Field {
        base: Box<ValueIndexExpr>,
        base_ty: TyId,
        field: FieldAccessInfo,
        field_ty: TyId,
    },
    /// Explicit pointer dereference (`*operand`).
    Deref {
        operand: Box<ValueIndexExpr>,
        operand_ty: TyId,
        pointee_ty: TyId,
    },
    /// Nested value indexing (`base[index]`) on a slice, array, string, or map.
    Index {
        base: Box<ValueIndexExpr>,
        base_ty: TyId,
        index: Box<ValueIndexExpr>,
        index_ty: TyId,
        kind: ValueIndexOpKind,
    },
    /// Error placeholder (diagnostic already emitted).
    Error,
}

impl ValueIndexExpr {
    pub fn visit_tys(&self, f: &mut impl FnMut(TyId)) {
        match self {
            Self::Var { ty, .. } | Self::Const { ty, .. } => f(*ty),
            Self::Field {
                base,
                base_ty,
                field_ty,
                ..
            } => {
                base.visit_tys(f);
                f(*base_ty);
                f(*field_ty);
            }
            Self::Deref {
                operand,
                operand_ty,
                pointee_ty,
            } => {
                operand.visit_tys(f);
                f(*operand_ty);
                f(*pointee_ty);
            }
            Self::Index {
                base,
                base_ty,
                index,
                index_ty,
                kind,
            } => {
                base.visit_tys(f);
                f(*base_ty);
                index.visit_tys(f);
                f(*index_ty);
                match *kind {
                    ValueIndexOpKind::SliceOrArray { elem_ty } => f(elem_ty),
                    ValueIndexOpKind::String => {}
                    ValueIndexOpKind::Map { key_ty, val_ty } => {
                        f(key_ty);
                        f(val_ty);
                    }
                }
            }
            Self::Error => {}
        }
    }

    pub fn map_tys(&mut self, f: &mut impl FnMut(TyId) -> TyId) {
        match self {
            Self::Var { ty, .. } | Self::Const { ty, .. } => *ty = f(*ty),
            Self::Field {
                base,
                base_ty,
                field_ty,
                ..
            } => {
                base.map_tys(f);
                *base_ty = f(*base_ty);
                *field_ty = f(*field_ty);
            }
            Self::Deref {
                operand,
                operand_ty,
                pointee_ty,
            } => {
                operand.map_tys(f);
                *operand_ty = f(*operand_ty);
                *pointee_ty = f(*pointee_ty);
            }
            Self::Index {
                base,
                base_ty,
                index,
                index_ty,
                kind,
            } => {
                base.map_tys(f);
                *base_ty = f(*base_ty);
                index.map_tys(f);
                *index_ty = f(*index_ty);
                match kind {
                    ValueIndexOpKind::SliceOrArray { elem_ty } => *elem_ty = f(*elem_ty),
                    ValueIndexOpKind::String => {}
                    ValueIndexOpKind::Map { key_ty, val_ty } => {
                        *key_ty = f(*key_ty);
                        *val_ty = f(*val_ty);
                    }
                }
            }
            Self::Error => {}
        }
    }

    pub fn visit_globals(&self, f: &mut impl FnMut(GlobalId)) {
        match self {
            Self::Var {
                res: Resolution::Global(gid),
                ..
            } => f(*gid),
            Self::Field { base, .. } => base.visit_globals(f),
            Self::Deref { operand, .. } => operand.visit_globals(f),
            Self::Index { base, index, .. } => {
                base.visit_globals(f);
                index.visit_globals(f);
            }
            Self::Var { .. } | Self::Const { .. } | Self::Error => {}
        }
    }
}

/// Recorded on an `ExprKind::MethodCall` (`s.FnSlice[i](x)`, `s.FnSlice[a[int]](x)`)
/// that disambiguated to indexing a callable struct field (`[]fn(...)` or `[N]fn(...)`)
/// by a runtime value index and calling the resulting function value.
#[derive(Debug, Clone, PartialEq)]
pub struct FieldIndexCallInfo {
    pub field: FieldAccessInfo,
    pub field_ty: TyId,
    pub index_expr: ValueIndexExpr,
    pub index_ty: TyId,
    pub elem_ty: TyId,
}

/// Recorded on an `ExprKind::GenericInst` (`Items[UpperGlobal].Field`, `xs[a[int]]`,
/// `m[*string]`) or cross-package `ExprKind::MethodCall` (`p.Handlers[GlobalIdx](6)`)
/// whose single bracketed argument disambiguated from a type argument to a runtime value index.
#[derive(Debug, Clone, PartialEq)]
pub struct IndexInstInfo {
    pub index_expr: ValueIndexExpr,
    pub index_ty: TyId,
}

/// Recorded on any expression whose value is coerced into a dynamic interface fat pointer
/// `(data_ptr, vtable_ptr)`, either by boxing a concrete value / `*T` pointer or by O(1)
/// super-vtable upcasting from a subinterface to a transitive superinterface.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InterfaceCoercion {
    /// Box a concrete value (`!via_ptr`) or wrap a `*T` pointer (`via_ptr`) into `interface`.
    Box {
        interface: InterfaceId,
        concrete_ty: TyId,
        via_ptr: bool,
    },
    /// O(1) fat-pointer upcast from subinterface `from_interface` to transitive superinterface
    /// `to_interface` via super-vtable slot `super_slot`.
    Upcast {
        from_interface: InterfaceId,
        to_interface: InterfaceId,
        super_slot: u32,
    },
}

impl InterfaceCoercion {
    #[inline]
    pub const fn target_interface(self) -> InterfaceId {
        match self {
            Self::Box { interface, .. } => interface,
            Self::Upcast { to_interface, .. } => to_interface,
        }
    }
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
    /// Lossless signed/unsigned integer or rune literal value in `i128`
    /// covering `[i64::MIN, u64::MAX]`.
    IntLit(i128),
    BoolLit(bool),
    /// Interned UTF-8 string literal symbol.
    StrLit(Symbol),
    Variant {
        variant_idx: u32,
        sub_patterns: Vec<PatternId>,
    },
    Tuple(Vec<PatternId>),
    Struct {
        struct_id: StructId,
        /// `(field_idx_in_StructDef, field_pattern_id)` in source order.
        /// For shorthand `Point{X}`, `field_pattern_id` is resolved directly to
        /// `ResolvedPattern::Binding(lid)` (bypassing enum-variant lookup).
        fields: Vec<(u32, PatternId)>,
        has_rest: bool,
    },
    /// OR-pattern `alt_0 | alt_1 | ...` where every alternative binds the exact
    /// same `(Symbol, SyntaxContext)` set to the exact same canonical `LocalId`s.
    Or {
        alts: Vec<PatternId>,
        bindings: Vec<LocalId>,
    },
    /// Validated integer/rune range pattern (`lo..hi` or `lo..=hi`).
    Range {
        lo: i128,
        hi: i128,
        inclusive: bool,
    },
}

/// Metadata attached to a foreign C ABI function declaration (`extern "C" fn ...`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExternInfo {
    /// ABI string (currently always `"C"`).
    pub abi: String,
    /// Exact unmangled C linker symbol name (`#[link_name = "..."]` or the Mink fn name).
    pub c_link_name: String,
    /// Deduplicated native libraries requested via `#[link(name = "...")]` on this declaration
    /// or its enclosing `extern "C" { ... }` block, in declaration order.
    pub link_libs: Vec<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CAbiKind {
    Unit,
    Bool,
    I8,
    I16,
    I32,
    I64,
    U8,
    U16,
    U32,
    U64,
    F32,
    F64,
    Ptr,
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
    pub variadic_elem: Option<TyId>,
    pub return_ty: TyId,
    pub return_span: Span,
    pub body: Option<StmtId>,
    pub extern_info: Option<ExternInfo>,
    pub is_closure: bool,
    pub captures: Vec<CaptureInfo>,
}

impl FuncSig {
    #[inline]
    pub fn is_extern(&self) -> bool {
        self.extern_info.is_some()
    }

    #[inline]
    pub fn c_link_name(&self) -> Option<&str> {
        self.extern_info.as_ref().map(|e| e.c_link_name.as_str())
    }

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
    pub addr_taken: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MultiDeclBinding {
    pub local: LocalId,
    pub is_new: bool,
}

/// Recorded on every call expression (`ExprKind::Call` or `ExprKind::MethodCall`)
/// targeting a variadic function, method, interface method, or variadic `fn(...)` value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VariadicCallInfo {
    /// Number of fixed explicit arguments before the variadic tail (excluding `self`).
    pub fixed_arg_count: u32,
    /// Element type `T` of the variadic `[]T` slice (may reference enclosing generic params;
    /// finalized in `FnChecker::check()`, substituted by `mink-mir` with caller `type_args`).
    pub elem_ty: TyId,
    /// `true` for `Foo(..., xs...)` (direct slice forwarding), `false` for 0+ packed args.
    pub is_spread: bool,
}

/// Dense Data-Oriented side-tables produced by semantic analysis and indexed
/// directly by AST IDs (`DeclId`, `StmtId`, `ExprId`, `PatternId`).
/// How an unquote expression (`$x` or `$(expr)`) inside a `quote*` block is
/// converted into source text or a hygienic AST splice placeholder during MIR lowering.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuoteSpliceConv {
    Ast,
    AstSlice,
    String,
    Bool,
    SignedInt,
    UnsignedInt,
    Float,
}

#[derive(Debug)]
pub struct TypedPackage {
    pub types: TypeArena,
    pub structs: Vec<StructDef>,
    pub enums: Vec<EnumDef>,
    pub newtypes: Vec<NewtypeDef>,
    pub type_aliases: Vec<TypeAliasDef>,
    pub interfaces: Vec<InterfaceDef>,
    pub impls: Vec<InterfaceImpl>,
    pub consts: Vec<ConstDef>,
    pub globals: Vec<GlobalDef>,
    pub decl_to_global: Vec<Option<GlobalId>>,
    /// Global initialization order across the whole compilation unit:
    /// packages in dependency-first topological order (`pkg_dep_order`), and within each
    /// package, globals in intra-package dependency-first topological order (declaration-order
    /// tie-breaking). Empty in compile-time macro mode (`macro_mode == true`).
    pub global_init_order: Vec<GlobalId>,
    /// Packages in dependency-first topological order (imported packages before importers).
    pub pkg_dep_order: Vec<PkgId>,
    pub functions: Vec<FuncSig>,
    pub decl_to_func: Vec<Option<FuncId>>,
    pub func_locals: Vec<Vec<LocalInfo>>,
    pub expr_types: Vec<TyId>,
    pub expr_resolutions: Vec<Option<Resolution>>,
    pub expr_builtins: Vec<Option<BuiltinCall>>,
    pub expr_fields: Vec<Option<FieldAccessInfo>>,
    pub expr_tuple_indices: Vec<Option<TupleIndexInfo>>,
    pub expr_method_calls: Vec<Option<MethodCallInfo>>,
    pub expr_field_index_calls: Vec<Option<FieldIndexCallInfo>>,
    pub expr_index_insts: Vec<Option<IndexInstInfo>>,
    pub expr_call_type_args: Vec<Vec<TyId>>,
    pub expr_interface_coercions: Vec<Option<InterfaceCoercion>>,
    pub expr_enum_inits: Vec<Option<EnumInitInfo>>,
    pub expr_try: Vec<Option<TryInfo>>,
    pub expr_const_values: Vec<Option<ConstValue>>,
    pub expr_closures: Vec<Option<FuncId>>,
    pub expr_fmt_calls: Vec<Option<FmtCallInfo>>,
    pub expr_variadic_calls: Vec<Option<VariadicCallInfo>>,
    pub expr_quote_splices: Vec<Option<Vec<QuoteSpliceConv>>>,
    pub pattern_resolutions: Vec<Option<ResolvedPattern>>,
    pub stmt_locals: Vec<Option<LocalId>>,
    pub stmt_multi_locals: Vec<Option<Vec<Option<MultiDeclBinding>>>>,
    pub stmt_for_range_locals: Vec<Option<(Option<LocalId>, Option<LocalId>)>>,
    pub select_arm_locals: Vec<Option<LocalId>>,
    pub file_imports: HashMap<FileId, HashMap<Symbol, PkgId>>,
    pub pkg_imports: Vec<HashMap<Symbol, PkgId>>,
    pub type_resolutions: Vec<Option<TypeResolution>>,
    pub type_tys: Vec<TyId>,
}

impl TypedPackage {
    /// Returns the per-file import map (`alias -> target PkgId`) for `file`,
    /// preferring synthetic per-file imports on `file` itself before falling
    /// back to its call-site origin.
    pub fn imports_for_file(&self, ast: &Ast, file: FileId) -> Option<&HashMap<Symbol, PkgId>> {
        self.file_imports.get(&file).or_else(|| {
            let origin = ast.resolve_origin_file(file);
            self.file_imports.get(&origin)
        })
    }

    /// Resolves an import alias visible inside `file` to its target [`PkgId`],
    /// checking synthetic imports on `file` first and falling back to its origin file.
    pub fn lookup_import(&self, ast: &Ast, file: FileId, alias: Symbol) -> Option<PkgId> {
        if let Some(pkg) = self
            .file_imports
            .get(&file)
            .and_then(|m| m.get(&alias))
            .copied()
        {
            return Some(pkg);
        }
        let origin = ast.resolve_origin_file(file);
        self.file_imports.get(&origin)?.get(&alias).copied()
    }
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
    check_package_impl(ast, interner, diagnostics, macro_mode, None)
}

/// Runs semantic analysis for compile-time macro JIT compilation, checking ONLY the
/// bodies transitively reachable from `macro_roots` via resolved call/coercion/bound
/// proof edges so unrelated runtime `impl` bodies calling unexpanded `#[derive]`
/// methods never poison macro JIT compilation.
pub fn check_macro_package(
    ast: &Ast,
    macro_roots: &HashSet<DeclId>,
    interner: &mut Interner,
    diagnostics: &mut DiagnosticBag,
) -> TypedPackage {
    check_package_impl(ast, interner, diagnostics, true, Some(macro_roots))
}

fn check_package_impl(
    ast: &Ast,
    interner: &mut Interner,
    diagnostics: &mut DiagnosticBag,
    macro_mode: bool,
    macro_roots: Option<&HashSet<DeclId>>,
) -> TypedPackage {
    let mut checker = PackageChecker::new(
        ast,
        interner,
        diagnostics,
        macro_mode,
        macro_roots,
        false,
        None,
        None,
    );
    checker.collect_types();
    checker.collect_const_shells();
    checker.resolve_nominal_type_params();
    checker.collect_interface_assoc_types();
    checker.resolve_interface_embeddings();
    checker.resolve_type_aliases();
    checker.resolve_interfaces();
    checker.resolve_newtypes();
    checker.resolve_struct_fields();
    checker.resolve_enum_variants();
    checker.collect_functions_and_impls();
    checker.collect_global_shells();
    checker.validate_pending_type_bounds();
    let checked_funcs = if let Some(roots) = macro_roots {
        let mut checked = checker.check_bodies_from_roots(roots);
        checker.demand_concrete_instantiations(roots, &mut checked);
        debug_assert!(checker.pending_demand_scopes.is_empty() && !checker.draining_demand_scopes);
        checker.validate_post_body_concrete_bounds(Some(&checked));
        checker.check_demanded_type_cycles();
        checker.validate_layouts();
        Some(checked)
    } else {
        checker.check_global_inits();
        checker.check_bodies();
        checker.compute_global_init_order();
        checker.validate_post_body_concrete_bounds(None);
        checker.validate_layouts();
        None
    };

    let mut pkg = TypedPackage {
        types: checker.types,
        structs: checker.structs,
        enums: checker.enums,
        newtypes: checker.newtypes,
        type_aliases: checker.type_aliases,
        interfaces: checker.interfaces,
        impls: checker.impls,
        consts: checker.consts,
        globals: checker.globals,
        decl_to_global: checker.decl_to_global,
        global_init_order: checker.global_init_order,
        pkg_dep_order: checker.pkg_dep_order,
        functions: checker.functions,
        decl_to_func: checker.decl_to_func,
        func_locals: checker.func_locals,
        expr_types: checker.expr_types,
        expr_resolutions: checker.expr_resolutions,
        expr_builtins: checker.expr_builtins,
        expr_fields: checker.expr_fields,
        expr_tuple_indices: checker.expr_tuple_indices,
        expr_method_calls: checker.expr_method_calls,
        expr_field_index_calls: checker.expr_field_index_calls,
        expr_index_insts: checker.expr_index_insts,
        expr_call_type_args: checker.expr_call_type_args,
        expr_interface_coercions: checker.expr_interface_coercions,
        expr_enum_inits: checker.expr_enum_inits,
        expr_try: checker.expr_try,
        expr_const_values: checker.expr_const_values,
        expr_closures: checker.expr_closures,
        expr_fmt_calls: checker.expr_fmt_calls,
        expr_variadic_calls: checker.expr_variadic_calls,
        expr_quote_splices: checker.expr_quote_splices,
        pattern_resolutions: checker.pattern_resolutions,
        stmt_locals: checker.stmt_locals,
        stmt_multi_locals: checker.stmt_multi_locals,
        stmt_for_range_locals: checker.stmt_for_range_locals,
        select_arm_locals: checker.select_arm_locals,
        file_imports: checker.file_imports,
        pkg_imports: checker.pkg_imports,
        type_resolutions: checker.type_resolutions,
        type_tys: checker.type_tys,
    };

    if !checker.diagnostics.has_errors() {
        escape::analyze_escapes_filtered(ast, &mut pkg, checked_funcs.as_deref());
    }

    pkg
}

/// Computes a deterministic dependency-first topological order of `PkgId`s
/// (imported packages appear before packages that import them) via post-order
/// DFS. A 3-color visited state (`0 = unvisited`, `1 = visiting`, `2 = done`)
/// guarantees termination even if semantic analysis runs on a graph with cycles.
fn compute_pkg_dep_order(pkg_count: usize, deps: &[Vec<PkgId>]) -> Vec<PkgId> {
    let mut state = vec![0u8; pkg_count];
    let mut order = Vec::with_capacity(pkg_count);

    fn dfs(u: usize, deps: &[Vec<PkgId>], state: &mut [u8], order: &mut Vec<PkgId>) {
        if state[u] != 0 {
            return;
        }
        state[u] = 1;
        for &v in &deps[u] {
            let vi = v.index();
            if vi < deps.len() && state[vi] == 0 {
                dfs(vi, deps, state, order);
            }
        }
        state[u] = 2;
        order.push(PkgId(u as u32));
    }

    for i in 0..pkg_count {
        if state[i] == 0 {
            dfs(i, deps, &mut state, &mut order);
        }
    }
    order
}

#[derive(Debug, Clone)]
pub(crate) enum LocalConstEntry {
    Const(TyId, ConstValue),
    ShadowedByVar,
}

#[derive(Debug, Clone)]
pub(crate) struct TypeScope {
    pub(crate) pkg: PkgId,
    pub(crate) params: Vec<TypeParamDef>,
    pub(crate) self_ty: Option<TyId>,
    pub(crate) impl_interface: Option<InterfaceId>,
    pub(crate) assoc_map: HashMap<Symbol, TyId>,
    pub(crate) local_consts: HashMap<(Symbol, SyntaxContext), LocalConstEntry>,
}

impl TypeScope {
    pub(crate) fn empty(pkg: PkgId) -> Self {
        Self {
            pkg,
            params: Vec::new(),
            self_ty: None,
            impl_interface: None,
            assoc_map: HashMap::new(),
            local_consts: HashMap::new(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum MacroItemKey {
    Struct(StructId),
    Enum(EnumId),
    Newtype(NewtypeId),
    TypeAlias(TypeAliasId),
    Interface(InterfaceId),
    Impl(ImplId),
    Func(FuncId),
    Global(GlobalId),
    /// Inherent `impl` block header or rejected/unregistered declaration.
    Decl(DeclId),
}

#[derive(Debug, Clone)]
pub(crate) enum FuncInstEdge {
    Direct {
        callee: FuncId,
        raw_targs: Vec<TyId>,
    },
    InterfaceBound {
        param_ty: TyId,
        interface: InterfaceId,
        method_idx: usize,
        raw_method_targs: Vec<TyId>,
    },
    InterfaceCoercion {
        concrete_ty: TyId,
        interface: InterfaceId,
    },
}

struct LazyConst {
    pkg: PkgId,
    decl: DeclId,
    name: Symbol,
    name_span: Span,
    ty: Option<TypeId>,
    value: mink_ast::ExprId,
    state: ConstEvalState,
    duplicate_diags: DiagnosticBag,
}

pub(crate) enum ConstLookup {
    Found(ConstId),
    /// A `const` decl exists for `(pkg, name)`, but evaluation failed (diagnostic already emitted).
    Failed,
    /// No `const` decl exists for `(pkg, name)`.
    NotFound,
}

pub(crate) struct PendingTypeBound {
    pub(crate) item_key: Option<MacroItemKey>,
    pub(crate) ty: TyId,
    pub(crate) iface: InterfaceId,
    pub(crate) span: Span,
    pub(crate) active_params: Vec<TypeParamDef>,
    pub(crate) trial_id: u64,
}

#[derive(Clone, Copy)]
pub(crate) struct ConcreteTypeBoundProof {
    pub(crate) item_key: Option<MacroItemKey>,
    pub(crate) ty: TyId,
    pub(crate) iface: InterfaceId,
    pub(crate) span: Span,
    pub(crate) trial_id: u64,
}

#[derive(Clone, Copy)]
pub(crate) struct ArrayTypeCheck {
    pub(crate) item_key: Option<MacroItemKey>,
    pub(crate) ty: TyId,
    pub(crate) span: Span,
    pub(crate) trial_id: u64,
}

#[derive(Clone, Copy)]
pub(crate) struct PendingMapKeyCheck {
    pub(crate) item_key: Option<MacroItemKey>,
    pub(crate) key_ty: TyId,
    pub(crate) span: Span,
    pub(crate) trial_id: u64,
}

#[derive(Clone, Copy)]
pub(crate) struct DeferredIfaceValueRef {
    pub(crate) owner_key: MacroItemKey,
    pub(crate) ty_id: TypeId,
    pub(crate) iface: InterfaceId,
    pub(crate) name: Symbol,
    pub(crate) trial_id: u64,
}

pub(crate) type BoundProofEntry = (TyId, InterfaceId, Span);

pub(crate) struct PackageChecker<'a> {
    pub(crate) ast: &'a Ast,
    pub(crate) interner: &'a Interner,
    pub(crate) diagnostics: &'a mut DiagnosticBag,
    pub(crate) macro_mode: bool,
    pub(crate) demand_driven: bool,
    pub(crate) macro_roots: Option<&'a HashSet<DeclId>>,
    pub(crate) self_sym: Symbol,
    pub(crate) underscore_sym: Symbol,
    pub(crate) pkg_names: Vec<Symbol>,
    pub(crate) pkg_dep_order: Vec<PkgId>,
    pub(crate) file_imports: HashMap<FileId, HashMap<Symbol, PkgId>>,
    pub(crate) import_spans: HashMap<(FileId, Symbol), Span>,
    pub(crate) pkg_imports: Vec<HashMap<Symbol, PkgId>>,
    pub(crate) types: TypeArena,
    pub(crate) structs: Vec<StructDef>,
    pub(crate) enums: Vec<EnumDef>,
    pub(crate) newtypes: Vec<NewtypeDef>,
    pub(crate) type_aliases: Vec<TypeAliasDef>,
    pub(crate) interfaces: Vec<InterfaceDef>,
    pub(crate) impls: Vec<InterfaceImpl>,
    pub(crate) consts: Vec<ConstDef>,
    pub(crate) const_by_name: HashMap<(PkgId, Symbol), ConstId>,
    pub(crate) globals: Vec<GlobalDef>,
    pub(crate) global_by_name: HashMap<(PkgId, Symbol), GlobalId>,
    pub(crate) decl_to_global: Vec<Option<GlobalId>>,
    pub(crate) global_state: Vec<ResolveState>,
    pub(crate) global_has_type_annotation: Vec<bool>,
    pub(crate) global_init_order: Vec<GlobalId>,
    pub(crate) type_by_name: HashMap<(PkgId, Symbol), OwnerType>,
    pub(crate) alias_by_name: HashMap<(PkgId, Symbol), TypeAliasId>,
    pub(crate) interface_by_name: HashMap<(PkgId, Symbol), InterfaceId>,
    pub(crate) inherent_methods: HashMap<(OwnerType, Symbol), Vec<FuncId>>,
    pub(crate) functions: Vec<FuncSig>,
    pub(crate) func_by_name: HashMap<(PkgId, Symbol), FuncId>,
    pub(crate) pkg_value_names: HashSet<(PkgId, Symbol)>,
    pub(crate) decl_to_func: Vec<Option<FuncId>>,
    pub(crate) func_locals: Vec<Vec<LocalInfo>>,
    pub(crate) expr_types: Vec<TyId>,
    pub(crate) expr_resolutions: Vec<Option<Resolution>>,
    pub(crate) expr_builtins: Vec<Option<BuiltinCall>>,
    pub(crate) expr_fields: Vec<Option<FieldAccessInfo>>,
    pub(crate) expr_tuple_indices: Vec<Option<TupleIndexInfo>>,
    pub(crate) expr_method_calls: Vec<Option<MethodCallInfo>>,
    pub(crate) expr_field_index_calls: Vec<Option<FieldIndexCallInfo>>,
    pub(crate) expr_index_insts: Vec<Option<IndexInstInfo>>,
    pub(crate) expr_call_type_args: Vec<Vec<TyId>>,
    pub(crate) expr_interface_coercions: Vec<Option<InterfaceCoercion>>,
    pub(crate) expr_enum_inits: Vec<Option<EnumInitInfo>>,
    pub(crate) expr_try: Vec<Option<TryInfo>>,
    pub(crate) expr_const_values: Vec<Option<ConstValue>>,
    pub(crate) expr_closures: Vec<Option<FuncId>>,
    pub(crate) expr_fmt_calls: Vec<Option<FmtCallInfo>>,
    pub(crate) expr_variadic_calls: Vec<Option<VariadicCallInfo>>,
    pub(crate) expr_quote_splices: Vec<Option<Vec<QuoteSpliceConv>>>,
    pub(crate) pattern_resolutions: Vec<Option<ResolvedPattern>>,
    pub(crate) stmt_locals: Vec<Option<LocalId>>,
    pub(crate) stmt_multi_locals: Vec<Option<Vec<Option<MultiDeclBinding>>>>,
    pub(crate) stmt_for_range_locals: Vec<Option<(Option<LocalId>, Option<LocalId>)>>,
    pub(crate) select_arm_locals: Vec<Option<LocalId>>,
    pub(crate) type_resolutions: Vec<Option<TypeResolution>>,
    pub(crate) type_tys: Vec<TyId>,
    pub(crate) defer_interface_object_safety: bool,
    pub(crate) deferred_iface_value_refs: Vec<DeferredIfaceValueRef>,
    pub(crate) defer_assoc_resolution: bool,
    pub(crate) hit_deferred_assoc: bool,
    pub(crate) defer_const_assoc: bool,
    pub(crate) hit_deferred_const_assoc: bool,
    pub(crate) suppress_macro_dep_recording: bool,
    alias_state: Vec<ResolveState>,
    newtype_state: Vec<ResolveState>,
    pending_type_bounds: Vec<PendingTypeBound>,
    pub(crate) saw_assoc_type_bound: bool,
    pub(crate) checked_bound_assoc_tys: Vec<(TyId, Span)>,
    pub(crate) func_bound_checks: HashMap<FuncId, Vec<(TyId, InterfaceId, Span)>>,
    pub(crate) decl_bound_checks: HashMap<DeclId, Vec<(TyId, InterfaceId, Span)>>,
    pub(crate) impl_assoc_bound_proofs: HashMap<ImplId, Vec<(TyId, InterfaceId, Span)>>,
    owner_bound_proofs: HashMap<OwnerType, Vec<(TyId, InterfaceId, Span)>>,
    pub(crate) alias_bound_proofs: HashMap<TypeAliasId, Vec<(TyId, InterfaceId, Span)>>,
    pub(crate) iface_method_bound_proofs: HashMap<(InterfaceId, Symbol), Vec<BoundProofEntry>>,
    pub(crate) concrete_type_bound_proofs: Vec<ConcreteTypeBoundProof>,
    pub(crate) pending_impl_target_checks: Vec<iface::PendingImplTargetCheck>,
    pub(crate) pending_map_key_checks: Vec<PendingMapKeyCheck>,
    pub(crate) deferred_array_lens: Vec<DeferredArrayLen>,
    pub(crate) array_type_checks: Vec<ArrayTypeCheck>,
    pub(crate) impls_collected: bool,
    pub(crate) in_pre_impl_reresolve: bool,
    pub(crate) deferred_diags: HashMap<MacroItemKey, DiagnosticBag>,
    pub(crate) item_deps: HashMap<MacroItemKey, Vec<MacroItemKey>>,
    pub(crate) item_ty_deps: HashMap<MacroItemKey, Vec<TyId>>,
    pub(crate) item_impl_deps: HashMap<MacroItemKey, Vec<(ImplId, Vec<TyId>)>>,
    pub(crate) func_body_tys: HashMap<FuncId, Vec<TyId>>,
    pub(crate) func_body_impl_deps: HashMap<FuncId, Vec<(ImplId, Vec<TyId>)>>,
    pub(crate) func_inst_edges: HashMap<FuncId, Vec<FuncInstEdge>>,
    pub(crate) global_inst_edges: HashMap<GlobalId, Vec<FuncInstEdge>>,
    pub(crate) active_macro_item: Option<MacroItemKey>,
    pub(crate) active_proof_item: Option<MacroItemKey>,
    pub(crate) active_body_func: Option<FuncId>,
    pub(crate) demanded_items: HashSet<MacroItemKey>,
    pub(crate) demanded_tys: HashSet<TyId>,
    pub(crate) demanded_impl_insts: HashSet<(ImplId, Vec<TyId>)>,
    pub(crate) pending_demand_scopes: VecDeque<MacroItemKey>,
    pub(crate) draining_demand_scopes: bool,
    pub(crate) current_resolving_interface: Option<InterfaceId>,
    pub(crate) iface_topo_order: Vec<InterfaceId>,
    lazy_consts: Vec<LazyConst>,
    lazy_const_map: HashMap<(PkgId, Symbol), usize>,
    pub(crate) header_stripping: bool,
    pub(crate) defer_pre_impl_nominal: bool,
    pub(crate) hit_deferred_pre_impl_alias: bool,
    pub(crate) skip_decls: Option<&'a HashSet<DeclId>>,
    pub(crate) deprioritized_impls: Option<&'a HashSet<DeclId>>,
    pub(crate) ambiguous_winner_impls: HashSet<DeclId>,
    pub(crate) deferred_pre_impl_aliases: HashSet<TypeAliasId>,
    pub(crate) deferred_pre_impl_items: HashSet<MacroItemKey>,
    pub(crate) deferred_pre_impl_impl_decls: Vec<(PkgId, DeclId)>,
    pub(crate) deferred_pre_impl_assoc_binds: HashSet<(ImplId, Symbol)>,
    pub(crate) header_error_decls: HashSet<DeclId>,
    pub(crate) header_visit_stack: Vec<DeclId>,
    pub(crate) duplicate_decls: HashSet<DeclId>,
    pub(crate) header_const_deps: HashMap<MacroItemKey, Vec<HeaderConstDep>>,
    /// Monotonic speculative trial ID (`0` = permanently committed; `>= 1` = active trial).
    pub(crate) active_trial_id: u64,
    pub(crate) next_trial_id: u64,
    /// Diagnostics permanently committed by independent inner items (`ensure_alias_resolved`,
    /// `ensure_newtype_resolved`, committed inner `lookup_or_eval_const`, cyclic alias `E0400`)
    /// while inside an enclosing speculative trial in non-`capture_item_diags()` mode.
    /// Flushed into `self.diagnostics` as soon as `self.active_trial_id` returns to `0`.
    pub(crate) committed_diags: DiagnosticBag,
    /// Immutable per-`TyId` bitflags cache (`TY_FLAG_ASSOC | TY_FLAG_ARRAY | TY_FLAG_IFACE`),
    /// valid across all passes and speculative trials because `TypeArena` is append-only.
    pub(crate) ty_flags_memo: HashMap<TyId, u8>,
}

const TY_FLAG_ASSOC: u8 = 1 << 0;
const TY_FLAG_ARRAY: u8 = 1 << 1;
const TY_FLAG_IFACE: u8 = 1 << 2;
const TY_FLAG_GENERIC_NOMINAL: u8 = 1 << 3;

/// High-bit tag placed on `TyKind::Array(_, len)` during pre-`impl` type resolution when an
/// array length expression touches a constant whose type depends on an unnormalized concrete
/// associated type. Valid Mink array lengths are `<= i32::MAX`, so the high bit is disjoint
/// from all real lengths and every tagged array is rewritten in `resolve_deferred_array_lens()`.
pub(crate) const DEFERRED_ARRAY_LEN_TAG: u64 = 1u64 << 63;

pub(crate) struct DeferredArrayLen {
    pub(crate) pkg: PkgId,
    pub(crate) len_expr: mink_ast::ExprId,
    pub(crate) span: Span,
    pub(crate) item_key: Option<MacroItemKey>,
    pub(crate) type_params: Vec<TypeParamDef>,
    pub(crate) trial_id: u64,
    pub(crate) discarded: bool,
}

/// Transactional monotonic-trial-ID snapshot for speculative header/const/array-len trials.
/// Rollback discards ONLY entries tagged with `self.trial_id` (tombstoning `deferred_array_lens`
/// without ever truncating it so indices are strictly monotonic and never reused), preserving
/// every inner item that permanently committed (`trial_id = 0`).
pub(crate) struct HeaderTrialSnapshot {
    key: Option<MacroItemKey>,
    trial_id: u64,
    prev_trial_id: u64,
    saved_diags: Option<DiagnosticBag>,
    item_deps_len: usize,
    item_ty_deps_len: usize,
    item_impl_deps_len: usize,
    header_const_deps_len: usize,
    decl_bound_checks_len: usize,
    impl_assoc_bound_proofs_len: usize,
    pending_type_bounds_len: usize,
    concrete_type_bound_proofs_len: usize,
    deferred_array_lens_len: usize,
    array_type_checks_len: usize,
    pending_map_key_checks_len: usize,
    deferred_iface_value_refs_len: usize,
}

pub(crate) fn ty_contains_deferred_array(types: &TypeArena, root: TyId) -> bool {
    ty_contains_deferred_array_matching(types, root, |_| true)
}

pub(crate) fn ty_contains_deferred_array_matching(
    types: &TypeArena,
    root: TyId,
    mut pred: impl FnMut(usize) -> bool,
) -> bool {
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
            TyKind::Array(_, len)
                if (*len & DEFERRED_ARRAY_LEN_TAG) != 0
                    && pred((*len & !DEFERRED_ARRAY_LEN_TAG) as usize) =>
            {
                return true;
            }
            TyKind::Ptr(e)
            | TyKind::Slice(e)
            | TyKind::Array(e, _)
            | TyKind::Chan(e)
            | TyKind::Option(e)
            | TyKind::Assoc { base: e, .. } => stack.push(*e),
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

fn rollback_trial_tail<T>(
    vec: &mut Vec<T>,
    start: usize,
    trial_id: u64,
    get_tid: impl Fn(&T) -> u64,
) {
    if start >= vec.len() {
        return;
    }
    let mut write = start;
    for read in start..vec.len() {
        if get_tid(&vec[read]) != trial_id {
            if write != read {
                vec.swap(write, read);
            }
            write += 1;
        }
    }
    vec.truncate(write);
}

fn promote_trial_tail<T>(
    vec: &mut [T],
    start: usize,
    from_trial_id: u64,
    to_trial_id: u64,
    get_tid: impl Fn(&T) -> u64,
    mut set_tid: impl FnMut(&mut T, u64),
) {
    if start >= vec.len() {
        return;
    }
    for item in &mut vec[start..] {
        if get_tid(item) == from_trial_id {
            set_tid(item, to_trial_id);
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ConstEvalState {
    Unvisited,
    Visiting,
    Done,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ResolveState {
    Unvisited,
    Visiting,
    Done,
}

const MAX_DEMAND_BY_VAL_ASSOC_DEPTH: usize = 64;
const MAX_DEMAND_BY_VAL_ASSOC_REENTRIES: usize = 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum DemandOwner {
    Struct(StructId),
    Enum(EnumId),
    Newtype(NewtypeId),
    Impl(ImplId),
}

/// Exact bitset with an inline `u64` fast path (bits `0..64`, zero heap allocation)
/// and automatic spill to `Vec<u64>` for bits `>= 64`.
/// Used both as Phase 2's active-owner-depth `TruncSet` and Phase 1's non-assoc `CreatorSet`.
#[derive(Clone, Default, PartialEq, Eq)]
struct SmallBitSet {
    inline: u64,
    extra: Vec<u64>,
}

impl SmallBitSet {
    #[inline]
    fn is_empty(&self) -> bool {
        self.inline == 0 && self.extra.iter().all(|&w| w == 0)
    }

    #[inline]
    fn contains(&self, bit: usize) -> bool {
        if bit < 64 {
            (self.inline & (1u64 << bit)) != 0
        } else {
            let word = (bit - 64) / 64;
            let shift = (bit - 64) % 64;
            self.extra
                .get(word)
                .is_some_and(|&w| (w & (1u64 << shift)) != 0)
        }
    }

    #[inline]
    fn insert(&mut self, bit: usize) {
        if bit < 64 {
            self.inline |= 1u64 << bit;
        } else {
            let word = (bit - 64) / 64;
            let shift = (bit - 64) % 64;
            if word >= self.extra.len() {
                self.extra.resize(word + 1, 0);
            }
            self.extra[word] |= 1u64 << shift;
        }
    }

    #[inline]
    fn union_with(&mut self, other: &Self) {
        self.inline |= other.inline;
        if !other.extra.is_empty() {
            if self.extra.len() < other.extra.len() {
                self.extra.resize(other.extra.len(), 0);
            }
            for (dst, &src) in self.extra.iter_mut().zip(&other.extra) {
                *dst |= src;
            }
        }
    }

    /// Clears all bits `>= cutoff` (zero shift overflow for all `cutoff: usize`).
    #[inline]
    fn clear_at_or_above(&mut self, cutoff: usize) {
        if cutoff == 0 {
            self.inline = 0;
            self.extra.clear();
        } else if cutoff < 64 {
            self.inline &= (1u64 << cutoff) - 1;
            self.extra.clear();
        } else {
            let rel = cutoff - 64;
            let word = rel / 64;
            let shift = rel % 64;
            if word < self.extra.len() {
                if shift == 0 {
                    self.extra.truncate(word);
                } else {
                    self.extra[word] &= (1u64 << shift) - 1;
                    self.extra.truncate(word + 1);
                }
            }
            while self.extra.last() == Some(&0) {
                self.extra.pop();
            }
        }
    }

    #[inline]
    fn highest_bit(&self) -> Option<usize> {
        for i in (0..self.extra.len()).rev() {
            let w = self.extra[i];
            if w != 0 {
                return Some(64 + i * 64 + (63 - w.leading_zeros() as usize));
            }
        }
        if self.inline != 0 {
            Some(63 - self.inline.leading_zeros() as usize)
        } else {
            None
        }
    }
}

struct ByValDirect {
    /// Direct indirect edges (`Ptr | Slice | Chan | Map | Func | Interface`) from this nominal.
    indirect_edges: Vec<TyId>,
    /// Direct 0-indirection `Struct`/`Enum` children (flattening `Option`/`Result`/`Tuple`/`Assoc`).
    /// Every child is already in `state.by_val_direct` with a strictly earlier insertion time.
    by_val_children: Vec<TyId>,
}

#[derive(Clone)]
struct ByValTerm {
    raw_ty: TyId,
    env_idx: Option<usize>,
    creators: SmallBitSet,
    concrete_ty: TyId,
}

#[derive(Default)]
struct ByValResult {
    cap_trunc: bool,
    phase2_edges: Vec<TyId>,
    phase2_nominals: Vec<TyId>,
}

#[derive(Default)]
struct ByValCtx {
    active_tys: HashSet<TyId>,
    done_tys: HashSet<TyId>,
    assoc_reentries: usize,
    envs: Vec<Vec<ByValTerm>>,
    edge_seen: HashSet<TyId>,
    nominal_seen: HashSet<TyId>,
    out: ByValResult,
}

#[derive(Clone)]
struct DemandDfsRes {
    low: u32,
    had_any_trunc: bool,
    cap_trunc: bool,
    trunc_bits: SmallBitSet,
}

impl DemandDfsRes {
    #[inline]
    fn clean(low: u32) -> Self {
        Self {
            low,
            had_any_trunc: false,
            cap_trunc: false,
            trunc_bits: SmallBitSet::default(),
        }
    }

    #[inline]
    fn truncated(entry_depth: usize) -> Self {
        let mut trunc_bits = SmallBitSet::default();
        trunc_bits.insert(entry_depth);
        Self {
            low: u32::MAX,
            had_any_trunc: true,
            cap_trunc: false,
            trunc_bits,
        }
    }

    #[inline]
    fn merge(&mut self, child: &Self) {
        self.low = self.low.min(child.low);
        self.had_any_trunc |= child.had_any_trunc;
        self.cap_trunc |= child.cap_trunc;
        self.trunc_bits.union_with(&child.trunc_bits);
    }
}

struct SccMemoEntry {
    my_idx: u32,
    res: DemandDfsRes,
}

type ImplInstKey = (ImplId, Vec<TyId>);

struct SccImplMemoEntry {
    tag: u32,
    res: DemandDfsRes,
}

#[derive(Default)]
struct DemandTyState {
    scope_done: HashSet<TyId>,
    scope_done_impls: HashSet<ImplInstKey>,
    by_val_direct: HashMap<TyId, ByValDirect>,
    active_dfs: HashMap<TyId, u32>,
    next_index: u32,
    next_impl_tag: u32,
    stack: Vec<TyId>,
    scc_memo: HashMap<TyId, SccMemoEntry>,
    scc_buckets: Vec<Vec<(TyId, u32)>>,
    scc_impl_memo: HashMap<ImplInstKey, SccImplMemoEntry>,
    scc_impl_stack: Vec<(ImplInstKey, u32)>,
    scc_buckets_impls: Vec<Vec<(ImplInstKey, u32)>>,
    owner_stack_depth: usize,
    active_owners: HashMap<DemandOwner, usize>,
    trunc_memo: HashMap<TyId, SmallBitSet>,
    trunc_buckets: Vec<Vec<TyId>>,
    trunc_memo_impls: HashMap<ImplInstKey, SmallBitSet>,
    trunc_buckets_impls: Vec<Vec<ImplInstKey>>,
}

impl DemandTyState {
    fn cache_trunc_memo(&mut self, ty: TyId, trunc_bits: SmallBitSet, bucket: usize) {
        if bucket >= self.trunc_buckets.len() {
            self.trunc_buckets.resize_with(bucket + 1, Vec::new);
        }
        self.trunc_memo.insert(ty, trunc_bits);
        self.trunc_buckets[bucket].push(ty);
    }

    fn cache_trunc_memo_impl(&mut self, key: ImplInstKey, trunc_bits: SmallBitSet, bucket: usize) {
        if bucket >= self.trunc_buckets_impls.len() {
            self.trunc_buckets_impls.resize_with(bucket + 1, Vec::new);
        }
        self.trunc_memo_impls.insert(key.clone(), trunc_bits);
        self.trunc_buckets_impls[bucket].push(key);
    }

    fn cache_scc_memo(&mut self, ty: TyId, my_idx: u32, res: DemandDfsRes) {
        if let Some(bucket) = res.trunc_bits.highest_bit() {
            if bucket >= self.scc_buckets.len() {
                self.scc_buckets.resize_with(bucket + 1, Vec::new);
            }
            self.scc_buckets[bucket].push((ty, my_idx));
        }
        self.scc_memo.insert(ty, SccMemoEntry { my_idx, res });
    }

    fn cache_scc_impl_memo(&mut self, key: ImplInstKey, res: DemandDfsRes) {
        let tag = self.next_impl_tag;
        self.next_impl_tag += 1;
        if let Some(bucket) = res.trunc_bits.highest_bit() {
            if bucket >= self.scc_buckets_impls.len() {
                self.scc_buckets_impls.resize_with(bucket + 1, Vec::new);
            }
            self.scc_buckets_impls[bucket].push((key.clone(), tag));
        }
        self.scc_impl_stack.push((key.clone(), tag));
        self.scc_impl_memo
            .insert(key, SccImplMemoEntry { tag, res });
    }

    fn drain_scc_impl_stack(&mut self, from_pos: usize) {
        for (key, saved_tag) in self.scc_impl_stack.drain(from_pos..) {
            if self
                .scc_impl_memo
                .get(&key)
                .is_some_and(|e| e.tag == saved_tag)
            {
                self.scc_impl_memo.remove(&key);
            }
        }
    }

    fn evict_at_depth(&mut self, depth: usize) {
        if let Some(bucket) = self.trunc_buckets.get_mut(depth) {
            for ty in bucket.drain(..) {
                if self.trunc_memo.get(&ty).and_then(SmallBitSet::highest_bit) == Some(depth) {
                    self.trunc_memo.remove(&ty);
                }
            }
        }
        if let Some(bucket) = self.scc_buckets.get_mut(depth) {
            for (ty, saved_idx) in bucket.drain(..) {
                if self
                    .scc_memo
                    .get(&ty)
                    .is_some_and(|e| e.my_idx == saved_idx)
                {
                    self.scc_memo.remove(&ty);
                }
            }
        }
        if let Some(bucket) = self.trunc_buckets_impls.get_mut(depth) {
            for key in bucket.drain(..) {
                if self
                    .trunc_memo_impls
                    .get(&key)
                    .and_then(SmallBitSet::highest_bit)
                    == Some(depth)
                {
                    self.trunc_memo_impls.remove(&key);
                }
            }
        }
        if let Some(bucket) = self.scc_buckets_impls.get_mut(depth) {
            for (key, saved_tag) in bucket.drain(..) {
                if self
                    .scc_impl_memo
                    .get(&key)
                    .is_some_and(|e| e.tag == saved_tag)
                {
                    self.scc_impl_memo.remove(&key);
                }
            }
        }
    }

    #[cfg(debug_assertions)]
    fn assert_clean(&self) {
        debug_assert!(
            self.stack.is_empty()
                && self.active_dfs.is_empty()
                && self.scc_memo.is_empty()
                && self.scc_impl_memo.is_empty()
                && self.scc_impl_stack.is_empty()
                && self.active_owners.is_empty()
                && self.owner_stack_depth == 0
                && self.trunc_memo.is_empty()
                && self.trunc_memo_impls.is_empty()
                && self.trunc_buckets.iter().all(Vec::is_empty)
                && self.trunc_buckets_impls.iter().all(Vec::is_empty)
                && self.scc_buckets.iter().all(Vec::is_empty)
                && self.scc_buckets_impls.iter().all(Vec::is_empty)
        );
    }
}

impl<'a> PackageChecker<'a> {
    pub(crate) fn owner_name(&self, owner: OwnerType) -> Symbol {
        match owner {
            OwnerType::Struct(sid) => self.structs[sid.index()].name,
            OwnerType::Enum(eid) => self.enums[eid.index()].name,
            OwnerType::Newtype(nid) => self.newtypes[nid.index()].name,
        }
    }

    pub(crate) fn owner_pkg(&self, owner: OwnerType) -> PkgId {
        match owner {
            OwnerType::Struct(sid) => self.structs[sid.index()].pkg,
            OwnerType::Enum(eid) => self.enums[eid.index()].pkg,
            OwnerType::Newtype(nid) => self.newtypes[nid.index()].pkg,
        }
    }

    #[inline]
    pub(crate) fn has_pkg_type_decl(&self, pkg: PkgId, name: Symbol) -> bool {
        self.type_by_name.contains_key(&(pkg, name))
            || self.alias_by_name.contains_key(&(pkg, name))
            || self.interface_by_name.contains_key(&(pkg, name))
    }

    #[inline]
    pub(crate) fn has_pkg_const(&self, pkg: PkgId, name: Symbol) -> bool {
        self.const_by_name.contains_key(&(pkg, name))
            || self.lazy_const_map.contains_key(&(pkg, name))
    }

    /// Lazily resolves any unvisited newtype along the peeling chain and returns the
    /// underlying non-newtype `TyId` (or `TyId::ERROR` on cycle/overflow).
    pub(crate) fn peel_ty(&mut self, ty: TyId) -> TyId {
        if !matches!(self.types.kind(ty), TyKind::Newtype(_, _)) {
            return ty;
        }
        if self.impls_collected {
            return self
                .types
                .peel_newtypes_checked(ty, &self.newtypes, &self.impls)
                .0;
        }
        let mut cur = ty;
        let mut seen_small = [TyId::ERROR; 8];
        let mut seen_small_len = 0usize;
        let mut seen_set: Option<HashSet<TyId>> = None;
        let mut generic_hits: Option<HashMap<NewtypeId, usize>> = None;
        loop {
            let (nid, is_generic) = match self.types.kind(cur) {
                TyKind::Newtype(nid, args) => (*nid, !args.is_empty()),
                _ => return cur,
            };
            if let Some(set) = seen_set.as_mut() {
                if !set.insert(cur) {
                    return TyId::ERROR;
                }
            } else if seen_small[..seen_small_len].contains(&cur) {
                return TyId::ERROR;
            } else if seen_small_len < seen_small.len() {
                seen_small[seen_small_len] = cur;
                seen_small_len += 1;
            } else {
                let mut set = HashSet::with_capacity(16);
                set.extend(seen_small);
                set.insert(cur);
                seen_set = Some(set);
            }
            self.ensure_newtype_resolved(nid);
            if self.newtype_state[nid.index()] != ResolveState::Done {
                return TyId::ERROR;
            }
            if is_generic {
                let hits = generic_hits
                    .get_or_insert_with(HashMap::new)
                    .entry(nid)
                    .or_insert(0);
                *hits += 1;
                if *hits > 128 {
                    // Only bail out if this generic newtype is actually statically guarded;
                    // acyclic non-assoc generic newtypes (`Wrap^N[int]`) may peel arbitrarily deep.
                    let guards = mink_types::compute_guarded_newtypes(&self.types, &self.newtypes);
                    if guards.is_guarded(nid) {
                        return TyId::ERROR;
                    }
                }
            }
            let Some((next, ov)) =
                self.types
                    .newtype_underlying_once_checked(cur, &self.newtypes, &self.impls)
            else {
                return cur;
            };
            if ov {
                return TyId::ERROR;
            }
            cur = next;
        }
    }

    pub(crate) fn pkg_name_str(&self, pkg: PkgId) -> &str {
        self.interner.resolve(self.pkg_names[pkg.index()])
    }

    pub(crate) fn pkg_import_path(&self, pkg: PkgId) -> &str {
        self.ast
            .packages
            .get(pkg.index())
            .map(|p| p.import_path.as_str())
            .unwrap_or("")
    }

    pub(crate) fn lookup_import(&self, file: FileId, alias: Symbol) -> Option<PkgId> {
        if let Some(pkg) = self
            .file_imports
            .get(&file)
            .and_then(|m| m.get(&alias))
            .copied()
        {
            return Some(pkg);
        }
        let origin = self.ast.resolve_origin_file(file);
        self.file_imports.get(&origin)?.get(&alias).copied()
    }

    #[inline]
    pub(crate) fn record_type_res(&mut self, id: TypeId, res: TypeResolution, ty: TyId) -> TyId {
        self.type_resolutions[id.index()] = Some(res);
        self.type_tys[id.index()] = ty;
        ty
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

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        ast: &'a Ast,
        interner: &'a mut Interner,
        diagnostics: &'a mut DiagnosticBag,
        macro_mode: bool,
        macro_roots: Option<&'a HashSet<DeclId>>,
        header_stripping: bool,
        skip_decls: Option<&'a HashSet<DeclId>>,
        deprioritized_impls: Option<&'a HashSet<DeclId>>,
    ) -> Self {
        let self_sym = interner.intern("Self");
        let underscore_sym = interner.intern("_");
        let pkg_count = ast.packages.len().max(1);
        let mut pkg_names = Vec::with_capacity(pkg_count);
        for p in &ast.packages {
            let sym = p.name.unwrap_or_else(|| {
                interner.intern(p.import_path.rsplit('/').next().unwrap_or("main"))
            });
            pkg_names.push(sym);
        }
        if pkg_names.is_empty() {
            pkg_names.push(ast.package_name.unwrap_or_else(|| interner.intern("main")));
        }

        let mut path_to_pkg: HashMap<&str, PkgId> = HashMap::new();
        for p in &ast.packages {
            if !p.import_path.is_empty() {
                path_to_pkg.insert(p.import_path.as_str(), p.id);
            }
        }
        let mut file_imports: HashMap<FileId, HashMap<Symbol, PkgId>> = HashMap::new();
        let mut import_spans: HashMap<(FileId, Symbol), Span> = HashMap::new();
        let mut pkg_imports: Vec<HashMap<Symbol, PkgId>> = vec![HashMap::new(); pkg_count];
        let mut pkg_deps: Vec<Vec<PkgId>> = vec![Vec::new(); pkg_count];
        for p in &ast.packages {
            for &imp_id in &p.imports {
                let path_sym = ast.imports.path()[imp_id.index()];
                let path_span = ast.imports.path_span()[imp_id.index()];
                let file = ast.imports.span()[imp_id.index()].file;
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
                let file_map = file_imports.entry(file).or_default();
                if let std::collections::hash_map::Entry::Vacant(e) = file_map.entry(alias) {
                    e.insert(target_pkg);
                    import_spans.insert((file, alias), path_span);
                    pkg_imports[p.id.index()].entry(alias).or_insert(target_pkg);
                    if target_pkg != p.id && !pkg_deps[p.id.index()].contains(&target_pkg) {
                        pkg_deps[p.id.index()].push(target_pkg);
                    }
                } else {
                    let alias_s = interner.resolve(alias);
                    let mut diag = Diagnostic::error(format!("duplicate import name `{alias_s}`"))
                        .with_code("E0260")
                        .with_label(
                            path_span,
                            format!("`{alias_s}` already imported in this file"),
                        );
                    if let Some(&prev_span) = import_spans.get(&(file, alias)) {
                        diag = diag.with_secondary_label(prev_span, "first imported here");
                    }
                    diagnostics.push(diag);
                }
            }
        }

        let pkg_dep_order = compute_pkg_dep_order(pkg_count, &pkg_deps);
        let demand_driven = macro_roots.is_some();

        Self {
            ast,
            interner,
            diagnostics,
            macro_mode,
            demand_driven,
            macro_roots,
            self_sym,
            underscore_sym,
            pkg_names,
            pkg_dep_order,
            file_imports,
            import_spans,
            pkg_imports,
            types: TypeArena::new(),
            structs: Vec::new(),
            enums: Vec::new(),
            newtypes: Vec::new(),
            type_aliases: Vec::new(),
            interfaces: Vec::new(),
            impls: Vec::new(),
            consts: Vec::new(),
            const_by_name: HashMap::new(),
            globals: Vec::new(),
            global_by_name: HashMap::new(),
            decl_to_global: vec![None; ast.decls.len()],
            global_state: Vec::new(),
            global_has_type_annotation: Vec::new(),
            global_init_order: Vec::new(),
            type_by_name: HashMap::new(),
            alias_by_name: HashMap::new(),
            interface_by_name: HashMap::new(),
            inherent_methods: HashMap::new(),
            functions: Vec::new(),
            func_by_name: HashMap::new(),
            pkg_value_names: HashSet::new(),
            decl_to_func: vec![None; ast.decls.len()],
            func_locals: Vec::new(),
            expr_types: vec![TyId::ERROR; ast.exprs.len()],
            expr_resolutions: vec![None; ast.exprs.len()],
            expr_builtins: vec![None; ast.exprs.len()],
            expr_fields: vec![None; ast.exprs.len()],
            expr_tuple_indices: vec![None; ast.exprs.len()],
            expr_method_calls: vec![None; ast.exprs.len()],
            expr_field_index_calls: vec![None; ast.exprs.len()],
            expr_index_insts: vec![None; ast.exprs.len()],
            expr_call_type_args: vec![Vec::new(); ast.exprs.len()],
            expr_interface_coercions: vec![None; ast.exprs.len()],
            expr_enum_inits: vec![None; ast.exprs.len()],
            expr_try: vec![None; ast.exprs.len()],
            expr_const_values: vec![None; ast.exprs.len()],
            expr_closures: vec![None; ast.exprs.len()],
            expr_fmt_calls: vec![None; ast.exprs.len()],
            expr_variadic_calls: vec![None; ast.exprs.len()],
            expr_quote_splices: vec![None; ast.exprs.len()],
            pattern_resolutions: vec![None; ast.patterns.len()],
            stmt_locals: vec![None; ast.stmts.len()],
            stmt_multi_locals: vec![None; ast.stmts.len()],
            stmt_for_range_locals: vec![None; ast.stmts.len()],
            select_arm_locals: vec![None; ast.select_arms.len()],
            type_resolutions: vec![None; ast.types.len()],
            type_tys: vec![TyId::ERROR; ast.types.len()],
            defer_interface_object_safety: false,
            deferred_iface_value_refs: Vec::new(),
            defer_assoc_resolution: false,
            hit_deferred_assoc: false,
            defer_const_assoc: false,
            hit_deferred_const_assoc: false,
            suppress_macro_dep_recording: false,
            alias_state: Vec::new(),
            newtype_state: Vec::new(),
            pending_type_bounds: Vec::new(),
            saw_assoc_type_bound: false,
            checked_bound_assoc_tys: Vec::new(),
            func_bound_checks: HashMap::new(),
            decl_bound_checks: HashMap::new(),
            impl_assoc_bound_proofs: HashMap::new(),
            owner_bound_proofs: HashMap::new(),
            alias_bound_proofs: HashMap::new(),
            iface_method_bound_proofs: HashMap::new(),
            concrete_type_bound_proofs: Vec::new(),
            pending_impl_target_checks: Vec::new(),
            pending_map_key_checks: Vec::new(),
            deferred_array_lens: Vec::new(),
            array_type_checks: Vec::new(),
            impls_collected: false,
            in_pre_impl_reresolve: false,
            deferred_diags: HashMap::new(),
            item_deps: HashMap::new(),
            item_ty_deps: HashMap::new(),
            item_impl_deps: HashMap::new(),
            func_body_tys: HashMap::new(),
            func_body_impl_deps: HashMap::new(),
            func_inst_edges: HashMap::new(),
            global_inst_edges: HashMap::new(),
            active_macro_item: None,
            active_proof_item: None,
            active_body_func: None,
            demanded_items: HashSet::new(),
            demanded_tys: HashSet::new(),
            demanded_impl_insts: HashSet::new(),
            pending_demand_scopes: VecDeque::new(),
            draining_demand_scopes: false,
            current_resolving_interface: None,
            iface_topo_order: Vec::new(),
            lazy_consts: Vec::new(),
            lazy_const_map: HashMap::new(),
            header_stripping,
            defer_pre_impl_nominal: false,
            hit_deferred_pre_impl_alias: false,
            skip_decls,
            deprioritized_impls,
            ambiguous_winner_impls: HashSet::new(),
            deferred_pre_impl_aliases: HashSet::new(),
            deferred_pre_impl_items: HashSet::new(),
            deferred_pre_impl_impl_decls: Vec::new(),
            deferred_pre_impl_assoc_binds: HashSet::new(),
            header_error_decls: HashSet::new(),
            header_visit_stack: Vec::new(),
            duplicate_decls: HashSet::new(),
            header_const_deps: HashMap::new(),
            active_trial_id: 0,
            next_trial_id: 1,
            committed_diags: DiagnosticBag::new(),
            ty_flags_memo: HashMap::new(),
        }
    }

    pub(crate) fn ty_flags_cached(&mut self, root: TyId) -> u8 {
        if let Some(&flags) = self.ty_flags_memo.get(&root) {
            return flags;
        }
        // Fast path for leaves and 1-level wrappers over already-cached children (zero Vec alloc).
        match self.types.kind(root) {
            TyKind::Assoc { base, .. } => {
                if let Some(&bf) = self.ty_flags_memo.get(base) {
                    let f = bf | TY_FLAG_ASSOC;
                    self.ty_flags_memo.insert(root, f);
                    return f;
                }
            }
            TyKind::Array(elem, _) => {
                if let Some(&ef) = self.ty_flags_memo.get(elem) {
                    let f = ef | TY_FLAG_ARRAY;
                    self.ty_flags_memo.insert(root, f);
                    return f;
                }
            }
            TyKind::Interface(_) => {
                self.ty_flags_memo.insert(root, TY_FLAG_IFACE);
                return TY_FLAG_IFACE;
            }
            TyKind::Ptr(i) | TyKind::Slice(i) | TyKind::Chan(i) | TyKind::Option(i) => {
                if let Some(&f) = self.ty_flags_memo.get(i) {
                    self.ty_flags_memo.insert(root, f);
                    return f;
                }
            }
            TyKind::Map(k, v) | TyKind::Result(k, v) => {
                if let (Some(&kf), Some(&vf)) =
                    (self.ty_flags_memo.get(k), self.ty_flags_memo.get(v))
                {
                    let f = kf | vf;
                    self.ty_flags_memo.insert(root, f);
                    return f;
                }
            }
            TyKind::Struct(_, args) | TyKind::Enum(_, args) | TyKind::Newtype(_, args) => {
                if args.is_empty() {
                    self.ty_flags_memo.insert(root, 0);
                    return 0;
                }
                let mut acc = TY_FLAG_GENERIC_NOMINAL;
                let mut all_cached = true;
                for a in args {
                    if let Some(&af) = self.ty_flags_memo.get(a) {
                        acc |= af;
                    } else {
                        all_cached = false;
                        break;
                    }
                }
                if all_cached {
                    self.ty_flags_memo.insert(root, acc);
                    return acc;
                }
            }
            TyKind::Tuple(args) => {
                if args.is_empty() {
                    self.ty_flags_memo.insert(root, 0);
                    return 0;
                }
                let mut acc = 0u8;
                let mut all_cached = true;
                for a in args {
                    if let Some(&af) = self.ty_flags_memo.get(a) {
                        acc |= af;
                    } else {
                        all_cached = false;
                        break;
                    }
                }
                if all_cached {
                    self.ty_flags_memo.insert(root, acc);
                    return acc;
                }
            }
            TyKind::Func { params, ret, .. } => {
                if let Some(&rf) = self.ty_flags_memo.get(ret) {
                    let mut acc = rf;
                    let mut all_cached = true;
                    for p in params {
                        if let Some(&pf) = self.ty_flags_memo.get(p) {
                            acc |= pf;
                        } else {
                            all_cached = false;
                            break;
                        }
                    }
                    if all_cached {
                        self.ty_flags_memo.insert(root, acc);
                        return acc;
                    }
                }
            }
            _ => {
                self.ty_flags_memo.insert(root, 0);
                return 0;
            }
        }

        let mut stack: Vec<(TyId, bool)> = vec![(root, false)];
        while let Some((ty, exit)) = stack.pop() {
            if !exit {
                if self.ty_flags_memo.contains_key(&ty) {
                    continue;
                }
                match self.types.kind(ty) {
                    TyKind::Interface(_) => {
                        self.ty_flags_memo.insert(ty, TY_FLAG_IFACE);
                    }
                    TyKind::Assoc { base: i, .. }
                    | TyKind::Array(i, _)
                    | TyKind::Ptr(i)
                    | TyKind::Slice(i)
                    | TyKind::Chan(i)
                    | TyKind::Option(i) => {
                        stack.push((ty, true));
                        if !self.ty_flags_memo.contains_key(i) {
                            stack.push((*i, false));
                        }
                    }
                    TyKind::Map(k, v) | TyKind::Result(k, v) => {
                        stack.push((ty, true));
                        if !self.ty_flags_memo.contains_key(v) {
                            stack.push((*v, false));
                        }
                        if !self.ty_flags_memo.contains_key(k) {
                            stack.push((*k, false));
                        }
                    }
                    TyKind::Struct(_, args)
                    | TyKind::Enum(_, args)
                    | TyKind::Newtype(_, args)
                    | TyKind::Tuple(args) => {
                        if args.is_empty() {
                            self.ty_flags_memo.insert(ty, 0);
                        } else {
                            stack.push((ty, true));
                            for &a in args.iter().rev() {
                                if !self.ty_flags_memo.contains_key(&a) {
                                    stack.push((a, false));
                                }
                            }
                        }
                    }
                    TyKind::Func { params, ret, .. } => {
                        stack.push((ty, true));
                        if !self.ty_flags_memo.contains_key(ret) {
                            stack.push((*ret, false));
                        }
                        for &p in params.iter().rev() {
                            if !self.ty_flags_memo.contains_key(&p) {
                                stack.push((p, false));
                            }
                        }
                    }
                    _ => {
                        self.ty_flags_memo.insert(ty, 0);
                    }
                }
            } else {
                let flags = match self.types.kind(ty) {
                    TyKind::Interface(_) => TY_FLAG_IFACE,
                    TyKind::Assoc { base: i, .. } => {
                        self.ty_flags_memo.get(i).copied().unwrap_or(0) | TY_FLAG_ASSOC
                    }
                    TyKind::Array(i, _) => {
                        self.ty_flags_memo.get(i).copied().unwrap_or(0) | TY_FLAG_ARRAY
                    }
                    TyKind::Ptr(i) | TyKind::Slice(i) | TyKind::Chan(i) | TyKind::Option(i) => {
                        self.ty_flags_memo.get(i).copied().unwrap_or(0)
                    }
                    TyKind::Map(k, v) | TyKind::Result(k, v) => {
                        self.ty_flags_memo.get(k).copied().unwrap_or(0)
                            | self.ty_flags_memo.get(v).copied().unwrap_or(0)
                    }
                    TyKind::Struct(_, args) | TyKind::Enum(_, args) | TyKind::Newtype(_, args) => {
                        let base = if args.is_empty() {
                            0
                        } else {
                            TY_FLAG_GENERIC_NOMINAL
                        };
                        args.iter().fold(base, |acc, a| {
                            acc | self.ty_flags_memo.get(a).copied().unwrap_or(0)
                        })
                    }
                    TyKind::Tuple(args) => args.iter().fold(0u8, |acc, a| {
                        acc | self.ty_flags_memo.get(a).copied().unwrap_or(0)
                    }),
                    TyKind::Func { params, ret, .. } => params.iter().fold(
                        self.ty_flags_memo.get(ret).copied().unwrap_or(0),
                        |acc, p| acc | self.ty_flags_memo.get(p).copied().unwrap_or(0),
                    ),
                    _ => 0,
                };
                self.ty_flags_memo.insert(ty, flags);
            }
        }
        self.ty_flags_memo.get(&root).copied().unwrap_or(0)
    }

    #[inline]
    pub(crate) fn ty_has_any_assoc_cached(&mut self, ty: TyId) -> bool {
        (self.ty_flags_cached(ty) & TY_FLAG_ASSOC) != 0
    }

    #[inline]
    pub(crate) fn ty_has_any_array_cached(&mut self, ty: TyId) -> bool {
        (self.ty_flags_cached(ty) & TY_FLAG_ARRAY) != 0
    }

    #[inline]
    pub(crate) fn ty_has_any_iface_cached(&mut self, ty: TyId) -> bool {
        (self.ty_flags_cached(ty) & TY_FLAG_IFACE) != 0
    }

    #[inline]
    pub(crate) fn ty_has_generic_nominal_cached(&mut self, ty: TyId) -> bool {
        (self.ty_flags_cached(ty) & TY_FLAG_GENERIC_NOMINAL) != 0
    }

    #[inline]
    pub(crate) fn is_macro_root(&self, decl_id: DeclId) -> bool {
        self.macro_roots.is_some_and(|r| r.contains(&decl_id))
    }

    #[inline]
    pub(crate) fn capture_item_diags(&self) -> bool {
        self.demand_driven || self.header_stripping
    }

    pub(crate) fn with_deferred_item<R>(
        &mut self,
        key: MacroItemKey,
        f: impl FnOnce(&mut Self) -> R,
    ) -> R {
        let prev_proof = self.active_proof_item.replace(key);
        if !self.capture_item_diags() {
            let res = f(self);
            self.active_proof_item = prev_proof;
            return res;
        }
        let prev_item = self.active_macro_item.replace(key);
        let saved = std::mem::take(self.diagnostics);
        let res = f(self);
        let captured = std::mem::replace(self.diagnostics, saved);
        self.active_macro_item = prev_item;
        self.active_proof_item = prev_proof;
        if !captured.is_empty() {
            self.deferred_diags.entry(key).or_default().extend(captured);
        }
        res
    }

    pub(crate) fn move_deferred_item(&mut self, from: MacroItemKey, to: MacroItemKey) {
        if from == to {
            return;
        }
        if let MacroItemKey::Decl(decl_id) = from
            && let Some(checks) = self.decl_bound_checks.remove(&decl_id)
        {
            match to {
                MacroItemKey::Func(fid) => {
                    self.func_bound_checks
                        .entry(fid)
                        .or_default()
                        .extend(checks);
                }
                MacroItemKey::Impl(imp_id) => {
                    self.impl_assoc_bound_proofs
                        .entry(imp_id)
                        .or_default()
                        .extend(checks);
                }
                MacroItemKey::Struct(sid) => {
                    self.owner_bound_proofs
                        .entry(OwnerType::Struct(sid))
                        .or_default()
                        .extend(checks);
                }
                MacroItemKey::Enum(eid) => {
                    self.owner_bound_proofs
                        .entry(OwnerType::Enum(eid))
                        .or_default()
                        .extend(checks);
                }
                MacroItemKey::Newtype(nid) => {
                    self.owner_bound_proofs
                        .entry(OwnerType::Newtype(nid))
                        .or_default()
                        .extend(checks);
                }
                MacroItemKey::TypeAlias(aid) => {
                    self.alias_bound_proofs
                        .entry(aid)
                        .or_default()
                        .extend(checks);
                }
                _ => {}
            }
        }
        if !self.capture_item_diags() {
            return;
        }
        for entry in &mut self.concrete_type_bound_proofs {
            if entry.item_key == Some(from) {
                entry.item_key = Some(to);
            }
        }
        if let Some(bag) = self.deferred_diags.remove(&from)
            && !bag.is_empty()
        {
            self.deferred_diags.entry(to).or_default().extend(bag);
        }
        if self.header_stripping
            && let Some(cdeps) = self.header_const_deps.remove(&from)
        {
            self.header_const_deps.entry(to).or_default().extend(cdeps);
        }
        if let Some(deps) = self.item_deps.remove(&from) {
            self.item_deps.entry(to).or_default().extend(deps);
        }
        if let Some(ty_deps) = self.item_ty_deps.remove(&from) {
            self.item_ty_deps.entry(to).or_default().extend(ty_deps);
        }
        if let Some(impl_deps) = self.item_impl_deps.remove(&from) {
            let entry = self.item_impl_deps.entry(to).or_default();
            for pair in impl_deps {
                if !entry.contains(&pair) {
                    entry.push(pair);
                }
            }
        }
        for e in &mut self.deferred_array_lens {
            if !e.discarded && e.item_key == Some(from) {
                e.item_key = Some(to);
            }
        }
        for entry in &mut self.pending_map_key_checks {
            if entry.item_key == Some(from) {
                entry.item_key = Some(to);
            }
        }
        for entry in &mut self.array_type_checks {
            if entry.item_key == Some(from) {
                entry.item_key = Some(to);
            }
        }
        for bound in &mut self.pending_type_bounds {
            if bound.item_key == Some(from) {
                bound.item_key = Some(to);
            }
        }
    }

    #[inline]
    pub(crate) fn record_macro_dep(&mut self, dep: MacroItemKey) {
        if !self.demand_driven {
            return;
        }
        if let Some(cur) = self.active_macro_item {
            if cur != dep {
                self.item_deps.entry(cur).or_default().push(dep);
            }
        } else {
            self.demand_item(dep);
        }
    }

    pub(crate) fn demand_item(&mut self, root: MacroItemKey) {
        if !self.demand_driven {
            return;
        }
        let mut stack = vec![root];
        while let Some(key) = stack.pop() {
            if !self.demanded_items.insert(key) {
                continue;
            }
            if let Some(bag) = self.deferred_diags.remove(&key)
                && !bag.is_empty()
            {
                self.diagnostics.extend(bag);
            }
            if let Some(deps) = self.item_deps.get(&key) {
                stack.extend(deps.iter().copied());
            }
            match key {
                MacroItemKey::Struct(sid) => {
                    for tp in &self.structs[sid.index()].type_params {
                        for &iid in &tp.bounds {
                            stack.push(MacroItemKey::Interface(iid));
                        }
                    }
                }
                MacroItemKey::Enum(eid) => {
                    for tp in &self.enums[eid.index()].type_params {
                        for &iid in &tp.bounds {
                            stack.push(MacroItemKey::Interface(iid));
                        }
                    }
                }
                MacroItemKey::Newtype(nid) => {
                    for tp in &self.newtypes[nid.index()].type_params {
                        for &iid in &tp.bounds {
                            stack.push(MacroItemKey::Interface(iid));
                        }
                    }
                }
                MacroItemKey::TypeAlias(aid) => {
                    for tp in &self.type_aliases[aid.index()].type_params {
                        for &iid in &tp.bounds {
                            stack.push(MacroItemKey::Interface(iid));
                        }
                    }
                }
                MacroItemKey::Interface(iid) => {
                    let iface = &self.interfaces[iid.index()];
                    for &sup in &iface.super_interfaces {
                        stack.push(MacroItemKey::Interface(sup));
                    }
                    for m in &iface.methods {
                        for tp in &m.type_params {
                            for &b in &tp.bounds {
                                stack.push(MacroItemKey::Interface(b));
                            }
                        }
                    }
                }
                MacroItemKey::Global(_) | MacroItemKey::Decl(_) => {}
                MacroItemKey::Impl(imp_id) => {
                    let imp = &self.impls[imp_id.index()];
                    stack.push(MacroItemKey::Interface(imp.interface));
                    for tp in &imp.type_params {
                        for &iid in &tp.bounds {
                            stack.push(MacroItemKey::Interface(iid));
                        }
                    }
                }
                MacroItemKey::Func(fid) => {
                    let sig = &self.functions[fid.index()];
                    if let Some(iid) = sig.impl_id {
                        stack.push(MacroItemKey::Impl(iid));
                    }
                    for tp in &sig.type_params {
                        for &iid in &tp.bounds {
                            stack.push(MacroItemKey::Interface(iid));
                        }
                    }
                }
            }
            self.pending_demand_scopes.push_back(key);
        }
        self.drain_pending_demand_scopes();
    }

    fn drain_pending_demand_scopes(&mut self) {
        if self.draining_demand_scopes {
            return;
        }
        self.draining_demand_scopes = true;
        while let Some(key) = self.pending_demand_scopes.pop_front() {
            let extra_tys: Vec<TyId> = self.item_ty_deps.get(&key).cloned().unwrap_or_default();
            let extra_impls: Vec<(ImplId, Vec<TyId>)> =
                self.item_impl_deps.get(&key).cloned().unwrap_or_default();
            match key {
                MacroItemKey::Struct(sid) => {
                    let tparams = self.structs[sid.index()].type_params.clone();
                    let field_tys: Vec<TyId> = self.structs[sid.index()]
                        .fields
                        .iter()
                        .map(|f| f.ty)
                        .collect();
                    self.demand_scope_batch(&field_tys, &extra_tys, &extra_impls, &tparams);
                }
                MacroItemKey::Enum(eid) => {
                    let tparams = self.enums[eid.index()].type_params.clone();
                    let field_tys: Vec<TyId> = self.enums[eid.index()]
                        .variants
                        .iter()
                        .flat_map(|v| v.fields.iter().copied())
                        .collect();
                    self.demand_scope_batch(&field_tys, &extra_tys, &extra_impls, &tparams);
                }
                MacroItemKey::Newtype(nid) => {
                    let tparams = self.newtypes[nid.index()].type_params.clone();
                    let underlying = self.newtypes[nid.index()].underlying;
                    self.demand_scope_batch(&[underlying], &extra_tys, &extra_impls, &tparams);
                }
                MacroItemKey::TypeAlias(aid) => {
                    let tparams = self.type_aliases[aid.index()].type_params.clone();
                    let target = self.type_aliases[aid.index()].target;
                    self.demand_scope_batch(&[target], &extra_tys, &extra_impls, &tparams);
                }
                MacroItemKey::Interface(iid) => {
                    let span = self.interfaces[iid.index()].name_span;
                    let self_param = TypeParamDef {
                        index: 0,
                        name: self.self_sym,
                        span,
                        bounds: vec![iid],
                    };
                    let methods = self.interfaces[iid.index()].methods.clone();
                    for m in &methods {
                        let mut method_params = Vec::with_capacity(1 + m.type_params.len());
                        method_params.push(self_param.clone());
                        method_params.extend(m.type_params.iter().cloned());
                        let mut method_tys = Vec::with_capacity(m.params.len() + 1);
                        for &(_, pty, _) in &m.params {
                            method_tys.push(pty);
                        }
                        method_tys.push(m.return_ty);
                        self.demand_scope_batch(&method_tys, &[], &[], &method_params);
                    }
                    self.demand_scope_batch(&[], &extra_tys, &extra_impls, &[self_param]);
                }
                MacroItemKey::Impl(imp_id) => {
                    let tparams = self.impls[imp_id.index()].type_params.clone();
                    let target_ty = self.impls[imp_id.index()].target_ty;
                    let mut tys =
                        Vec::with_capacity(1 + self.impls[imp_id.index()].assoc_types.len());
                    tys.push(target_ty);
                    tys.extend(self.impls[imp_id.index()].assoc_types.values().copied());
                    self.demand_scope_batch(&tys, &extra_tys, &extra_impls, &tparams);
                }
                MacroItemKey::Func(fid) => {
                    let sig = &self.functions[fid.index()];
                    let tparams = sig.type_params.clone();
                    let mut tys = Vec::with_capacity(sig.params.len() + 2);
                    if let Some(oty) = sig.owner_ty {
                        tys.push(oty);
                    }
                    tys.extend(sig.params.iter().map(|&(_, t, _)| t));
                    tys.push(sig.return_ty);
                    self.demand_scope_batch(&tys, &extra_tys, &extra_impls, &tparams);
                }
                MacroItemKey::Global(gid) => {
                    let gty = self.globals[gid.index()].ty;
                    if gty != TyId::ERROR {
                        self.demand_scope_batch(&[gty], &extra_tys, &extra_impls, &[]);
                    } else {
                        self.demand_scope_batch(&[], &extra_tys, &extra_impls, &[]);
                    }
                }
                MacroItemKey::Decl(_) => {
                    self.demand_scope_batch(&[], &extra_tys, &extra_impls, &[]);
                }
            }
        }
        debug_assert!(self.pending_demand_scopes.is_empty());
        self.draining_demand_scopes = false;
    }

    fn demand_scope_batch(
        &mut self,
        tys: &[TyId],
        extra_tys: &[TyId],
        extra_impls: &[(ImplId, Vec<TyId>)],
        active_params: &[TypeParamDef],
    ) {
        debug_assert!(self.draining_demand_scopes);
        let mut state = DemandTyState::default();
        for &ty in tys.iter().chain(extra_tys.iter()) {
            let _ = self.demand_dfs(ty, active_params, &mut state);
            #[cfg(debug_assertions)]
            state.assert_clean();
            state.next_index = 0;
            state.next_impl_tag = 0;
        }
        for (dep_imp, dep_args) in extra_impls {
            for &a in dep_args {
                let _ = self.demand_dfs(a, active_params, &mut state);
                #[cfg(debug_assertions)]
                state.assert_clean();
                state.next_index = 0;
                state.next_impl_tag = 0;
            }
            let _ =
                self.demand_impl_ty_deps_in_state(*dep_imp, dep_args, active_params, &mut state);
            #[cfg(debug_assertions)]
            state.assert_clean();
            state.next_index = 0;
            state.next_impl_tag = 0;
        }
    }

    pub(crate) fn demand_ty(&mut self, ty: TyId) {
        self.demand_ty_in_scope(ty, &[]);
    }

    #[inline]
    fn is_demand_leaf(types: &TypeArena, ty: TyId) -> bool {
        matches!(
            types.kind(ty),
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
                | TyKind::Param(_, _)
                | TyKind::IntVar(_)
                | TyKind::FloatVar(_)
                | TyKind::TypeVar(_)
                | TyKind::Error
        )
    }

    fn ty_contains_by_val_assoc(types: &TypeArena, ty: TyId) -> bool {
        fn inner(types: &TypeArena, ty: TyId, visited: &mut HashSet<TyId>) -> bool {
            if !visited.insert(ty) {
                return false;
            }
            match types.kind(ty) {
                TyKind::Assoc { .. } => true,
                TyKind::Option(e) | TyKind::Array(e, _) => inner(types, *e, visited),
                TyKind::Result(ok, err) => {
                    inner(types, *ok, visited) || inner(types, *err, visited)
                }
                TyKind::Tuple(elems) => elems.iter().any(|&e| inner(types, e, visited)),
                TyKind::Struct(_, args) | TyKind::Enum(_, args) | TyKind::Newtype(_, args) => {
                    args.iter().any(|&a| inner(types, a, visited))
                }
                _ => false,
            }
        }
        match types.kind(ty) {
            TyKind::Assoc { .. } => true,
            TyKind::Option(_)
            | TyKind::Array(_, _)
            | TyKind::Result(_, _)
            | TyKind::Tuple(_)
            | TyKind::Struct(_, _)
            | TyKind::Enum(_, _)
            | TyKind::Newtype(_, _) => {
                let mut visited = HashSet::new();
                inner(types, ty, &mut visited)
            }
            _ => false,
        }
    }

    pub(crate) fn collect_interface_impl_proof_with_args(
        &self,
        ty: TyId,
        iid: InterfaceId,
        active_params: &[TypeParamDef],
        out: &mut Vec<(ImplId, Vec<TyId>)>,
    ) -> Option<iface::ImplMatch> {
        self.collect_interface_impl_proof_with_args_bounded(ty, iid, active_params, 32, out)
    }

    fn collect_interface_impl_proof_with_args_bounded(
        &self,
        ty: TyId,
        iid: InterfaceId,
        active_params: &[TypeParamDef],
        max_depth: usize,
        out: &mut Vec<(ImplId, Vec<TyId>)>,
    ) -> Option<iface::ImplMatch> {
        let mut visiting = HashSet::new();
        let mut steps = 0usize;
        self.collect_interface_impl_proof_with_args_inner(
            ty,
            iid,
            active_params,
            0,
            max_depth,
            &mut steps,
            &mut visiting,
            out,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn collect_interface_impl_proof_with_args_inner(
        &self,
        ty: TyId,
        iid: InterfaceId,
        active_params: &[TypeParamDef],
        depth: usize,
        max_depth: usize,
        steps: &mut usize,
        visiting: &mut HashSet<(TyId, InterfaceId)>,
        out: &mut Vec<(ImplId, Vec<TyId>)>,
    ) -> Option<iface::ImplMatch> {
        const MAX_IMPL_SEARCH_STEPS: usize = 4096;
        if depth >= max_depth || *steps >= MAX_IMPL_SEARCH_STEPS {
            return None;
        }
        *steps += 1;
        if ty == TyId::ERROR {
            return Some(iface::ImplMatch::ParamBound);
        }
        if let TyKind::Param(idx, _) = *self.types.kind(ty)
            && active_params
                .iter()
                .find(|p| p.index == idx)
                .is_some_and(|p| p.bounds.iter().any(|&b| self.interface_extends(b, iid)))
        {
            return Some(iface::ImplMatch::ParamBound);
        }
        if !visiting.insert((ty, iid)) {
            return None;
        }
        for imp in &self.impls {
            if imp.interface != iid || imp.target_ty == TyId::ERROR {
                continue;
            }
            if let Some(matched) = mink_types::subst::match_impl_target(
                &self.types,
                imp.target_ty,
                ty,
                imp.type_params.len(),
            ) {
                let saved = out.len();
                let mut bounds_ok = true;
                'bounds: for (i, tp) in imp.type_params.iter().enumerate() {
                    for &req_iid in &tp.bounds {
                        if self
                            .collect_interface_impl_proof_with_args_inner(
                                matched[i],
                                req_iid,
                                active_params,
                                depth + 1,
                                max_depth,
                                steps,
                                visiting,
                                out,
                            )
                            .is_none()
                        {
                            bounds_ok = false;
                            break 'bounds;
                        }
                    }
                }
                if bounds_ok {
                    out.push((imp.id, matched.clone()));
                    visiting.remove(&(ty, iid));
                    return Some(iface::ImplMatch::Impl {
                        impl_id: imp.id,
                        type_args: matched,
                    });
                }
                out.truncate(saved);
            }
        }
        visiting.remove(&(ty, iid));
        None
    }

    pub(crate) fn demand_ty_in_scope(&mut self, ty: TyId, active_params: &[TypeParamDef]) {
        if !self.demand_driven || Self::is_demand_leaf(&self.types, ty) {
            return;
        }
        if self.demanded_tys.contains(&ty)
            && (active_params.is_empty() || !self.types.contains_param(ty))
        {
            return;
        }
        let outer = !self.draining_demand_scopes;
        self.draining_demand_scopes = true;
        {
            let mut state = DemandTyState::default();
            let _ = self.demand_dfs(ty, active_params, &mut state);
            #[cfg(debug_assertions)]
            state.assert_clean();
        }
        if outer {
            self.draining_demand_scopes = false;
            self.drain_pending_demand_scopes();
        }
    }

    fn demand_impl_ty_deps(
        &mut self,
        imp_id: ImplId,
        matched: &[TyId],
        active_params: &[TypeParamDef],
    ) {
        if !self.demand_driven {
            return;
        }
        if active_params.is_empty() && !matched.is_empty() {
            let item_key = MacroItemKey::Impl(imp_id);
            let has_deps = self
                .item_ty_deps
                .get(&item_key)
                .is_some_and(|v| !v.is_empty())
                || self
                    .item_impl_deps
                    .get(&item_key)
                    .is_some_and(|v| !v.is_empty());
            if !has_deps {
                self.demand_item(item_key);
                return;
            }
        }
        let outer = !self.draining_demand_scopes;
        self.draining_demand_scopes = true;
        {
            let mut state = DemandTyState::default();
            let _ = self.demand_impl_ty_deps_in_state(imp_id, matched, active_params, &mut state);
            #[cfg(debug_assertions)]
            state.assert_clean();
        }
        if outer {
            self.draining_demand_scopes = false;
            self.drain_pending_demand_scopes();
        }
    }

    fn demand_impl_ty_deps_in_state(
        &mut self,
        imp_id: ImplId,
        matched: &[TyId],
        active_params: &[TypeParamDef],
        state: &mut DemandTyState,
    ) -> DemandDfsRes {
        let item_key = MacroItemKey::Impl(imp_id);
        self.demand_item(item_key);
        if matched.is_empty() {
            return DemandDfsRes::clean(u32::MAX);
        }
        let has_ty_deps = self
            .item_ty_deps
            .get(&item_key)
            .is_some_and(|v| !v.is_empty());
        let has_impl_deps = self
            .item_impl_deps
            .get(&item_key)
            .is_some_and(|v| !v.is_empty());
        if !has_ty_deps && !has_impl_deps {
            return DemandDfsRes::clean(u32::MAX);
        }

        let key = (imp_id, matched.to_vec());
        if self.demanded_impl_insts.contains(&key)
            && (active_params.is_empty() || key.1.iter().all(|&a| !self.types.contains_param(a)))
        {
            return DemandDfsRes::clean(u32::MAX);
        }
        if !active_params.is_empty() && state.scope_done_impls.contains(&key) {
            return DemandDfsRes::clean(u32::MAX);
        }
        if let Some(cached_trunc) = state.trunc_memo_impls.get(&key) {
            return DemandDfsRes {
                low: u32::MAX,
                had_any_trunc: true,
                cap_trunc: false,
                trunc_bits: cached_trunc.clone(),
            };
        }
        if let Some(entry) = state.scc_impl_memo.get(&key) {
            return entry.res.clone();
        }

        let owner = DemandOwner::Impl(imp_id);
        if let Some(&entry_depth) = state.active_owners.get(&owner) {
            return DemandDfsRes::truncated(entry_depth);
        }

        let depth = state.owner_stack_depth;
        let prev = state.active_owners.insert(owner, depth);
        debug_assert!(prev.is_none());
        state.owner_stack_depth += 1;

        let mut acc = DemandDfsRes::clean(u32::MAX);
        self.demand_item_extra_deps(item_key, matched, active_params, state, &mut acc);

        state.owner_stack_depth -= 1;
        state.active_owners.remove(&owner);
        acc.trunc_bits.clear_at_or_above(depth);
        state.evict_at_depth(depth);

        if acc.low == u32::MAX {
            if acc.trunc_bits.is_empty() {
                if active_params.is_empty() {
                    self.demanded_impl_insts.insert(key);
                } else {
                    state.scope_done_impls.insert(key);
                }
                acc.had_any_trunc = false;
                acc.cap_trunc = false;
            } else {
                let bucket = acc.trunc_bits.highest_bit().expect("non-empty trunc_bits");
                debug_assert!(bucket < state.owner_stack_depth);
                state.cache_trunc_memo_impl(key, acc.trunc_bits.clone(), bucket);
            }
        } else {
            debug_assert!(!state.active_dfs.is_empty());
            acc.trunc_bits.clear_at_or_above(state.owner_stack_depth);
            state.cache_scc_impl_memo(key, acc.clone());
        }
        acc
    }

    fn demand_item_extra_deps(
        &mut self,
        key: MacroItemKey,
        args: &[TyId],
        active_params: &[TypeParamDef],
        state: &mut DemandTyState,
        acc: &mut DemandDfsRes,
    ) {
        if let Some(item_tys) = self.item_ty_deps.get(&key).cloned() {
            for dty in item_tys {
                let (sub_dty, overflowed) = if args.is_empty() {
                    (dty, false)
                } else {
                    let mut used_impls = Vec::new();
                    let res = mink_types::subst::substitute_ty_checked_with_impls(
                        &mut self.types,
                        dty,
                        args,
                        &self.impls,
                        &mut used_impls,
                    );
                    for u in used_impls {
                        self.demand_item(MacroItemKey::Impl(u));
                    }
                    res
                };
                if overflowed {
                    acc.cap_trunc = true;
                } else {
                    let child = self.demand_dfs(sub_dty, active_params, state);
                    acc.merge(&child);
                }
            }
        }
        if let Some(item_impls) = self.item_impl_deps.get(&key).cloned() {
            for (dep_imp, raw_dep_args) in item_impls {
                if args.is_empty() {
                    for &raw_a in &raw_dep_args {
                        let c = self.demand_dfs(raw_a, active_params, state);
                        acc.merge(&c);
                    }
                    let child = self.demand_impl_ty_deps_in_state(
                        dep_imp,
                        &raw_dep_args,
                        active_params,
                        state,
                    );
                    acc.merge(&child);
                } else {
                    let mut sub_args = Vec::with_capacity(raw_dep_args.len());
                    let mut any_ov = false;
                    for a in raw_dep_args {
                        let mut used_impls = Vec::new();
                        let (sub_a, ov) = mink_types::subst::substitute_ty_checked_with_impls(
                            &mut self.types,
                            a,
                            args,
                            &self.impls,
                            &mut used_impls,
                        );
                        for u in used_impls {
                            self.demand_item(MacroItemKey::Impl(u));
                        }
                        if ov {
                            any_ov = true;
                            break;
                        }
                        sub_args.push(sub_a);
                    }
                    if any_ov {
                        acc.cap_trunc = true;
                    } else {
                        for &sub_a in &sub_args {
                            let c = self.demand_dfs(sub_a, active_params, state);
                            acc.merge(&c);
                        }
                        let child = self.demand_impl_ty_deps_in_state(
                            dep_imp,
                            &sub_args,
                            active_params,
                            state,
                        );
                        acc.merge(&child);
                    }
                }
            }
        }
    }

    fn demand_nominal_args_and_bounds(
        &mut self,
        tp_bounds: Vec<Vec<InterfaceId>>,
        args: &[TyId],
        active_params: &[TypeParamDef],
        state: &mut DemandTyState,
        acc: &mut DemandDfsRes,
    ) {
        for (bounds, &arg_ty) in tp_bounds.into_iter().zip(args) {
            let child = self.demand_dfs(arg_ty, active_params, state);
            acc.merge(&child);
            if !matches!(
                self.types.kind(arg_ty),
                TyKind::TypeVar(_) | TyKind::IntVar(_) | TyKind::FloatVar(_) | TyKind::Error
            ) {
                let mut proof_impls = Vec::new();
                for bound_iid in bounds {
                    let _ = self.collect_interface_impl_proof_with_args(
                        arg_ty,
                        bound_iid,
                        active_params,
                        &mut proof_impls,
                    );
                }
                for (imp_id, matched) in proof_impls {
                    let dep_res =
                        self.demand_impl_ty_deps_in_state(imp_id, &matched, active_params, state);
                    acc.merge(&dep_res);
                }
            }
        }
    }

    fn demand_by_val_nominal_obligations(
        &mut self,
        nom_ty: TyId,
        active_params: &[TypeParamDef],
        state: &mut DemandTyState,
        acc: &mut DemandDfsRes,
    ) {
        if self.demanded_tys.contains(&nom_ty)
            && (active_params.is_empty() || !self.types.contains_param(nom_ty))
        {
            return;
        }
        if !active_params.is_empty() && state.scope_done.contains(&nom_ty) {
            return;
        }
        if let Some(trunc_bits) = state.trunc_memo.get(&nom_ty) {
            acc.had_any_trunc = true;
            acc.trunc_bits.union_with(trunc_bits);
            return;
        }
        match self.types.kind(nom_ty).clone() {
            TyKind::Struct(sid, args) => {
                let tp_bounds: Vec<Vec<InterfaceId>> = self.structs[sid.index()]
                    .type_params
                    .iter()
                    .map(|tp| tp.bounds.clone())
                    .collect();
                self.demand_nominal_args_and_bounds(tp_bounds, &args, active_params, state, acc);
                self.demand_item_extra_deps(
                    MacroItemKey::Struct(sid),
                    &args,
                    active_params,
                    state,
                    acc,
                );
            }
            TyKind::Enum(eid, args) => {
                let tp_bounds: Vec<Vec<InterfaceId>> = self.enums[eid.index()]
                    .type_params
                    .iter()
                    .map(|tp| tp.bounds.clone())
                    .collect();
                self.demand_nominal_args_and_bounds(tp_bounds, &args, active_params, state, acc);
                self.demand_item_extra_deps(
                    MacroItemKey::Enum(eid),
                    &args,
                    active_params,
                    state,
                    acc,
                );
            }
            TyKind::Newtype(nid, args) => {
                let tp_bounds: Vec<Vec<InterfaceId>> = self.newtypes[nid.index()]
                    .type_params
                    .iter()
                    .map(|tp| tp.bounds.clone())
                    .collect();
                self.demand_nominal_args_and_bounds(tp_bounds, &args, active_params, state, acc);
                self.demand_item_extra_deps(
                    MacroItemKey::Newtype(nid),
                    &args,
                    active_params,
                    state,
                    acc,
                );
            }
            _ => {}
        }
    }

    fn demand_by_value(&mut self, root_ty: TyId, state: &mut DemandTyState) -> ByValResult {
        let mut ctx = ByValCtx::default();
        let mut scratch_edges = Vec::new();
        let mut scratch_children = Vec::new();
        let root_term = ByValTerm {
            raw_ty: root_ty,
            env_idx: None,
            creators: SmallBitSet::default(),
            concrete_ty: root_ty,
        };
        let _ = self.walk_by_val_term(
            root_term,
            0,
            root_ty,
            state,
            &mut ctx,
            &mut scratch_edges,
            &mut scratch_children,
        );
        debug_assert!(ctx.active_tys.is_empty());
        ctx.out
    }

    fn replay_by_val_direct(
        &self,
        ty: TyId,
        root_ty: TyId,
        state: &DemandTyState,
        ctx: &mut ByValCtx,
    ) {
        if !ctx.done_tys.insert(ty) {
            return;
        }
        let Some(node) = state.by_val_direct.get(&ty) else {
            return;
        };
        for &edge in &node.indirect_edges {
            if ctx.edge_seen.insert(edge) {
                ctx.out.phase2_edges.push(edge);
            }
        }
        for &child in &node.by_val_children {
            self.replay_by_val_direct(child, root_ty, state, ctx);
        }
        if ty != root_ty
            && matches!(
                self.types.kind(ty),
                TyKind::Struct(_, args) | TyKind::Enum(_, args) | TyKind::Newtype(_, args)
                    if !args.is_empty()
            )
            && ctx.nominal_seen.insert(ty)
        {
            ctx.out.phase2_nominals.push(ty);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn walk_by_val_term(
        &mut self,
        term: ByValTerm,
        assoc_depth: usize,
        root_ty: TyId,
        state: &mut DemandTyState,
        ctx: &mut ByValCtx,
        parent_edges: &mut Vec<TyId>,
        parent_children: &mut Vec<TyId>,
    ) -> bool {
        match self.types.kind(term.raw_ty).clone() {
            TyKind::Param(idx, _) => {
                if let Some(eidx) = term.env_idx
                    && let Some(bound) = ctx.envs[eidx].get(idx as usize).cloned()
                {
                    return self.walk_by_val_term(
                        bound,
                        assoc_depth,
                        root_ty,
                        state,
                        ctx,
                        parent_edges,
                        parent_children,
                    );
                }
                false
            }
            TyKind::Ptr(_)
            | TyKind::Slice(_)
            | TyKind::Chan(_)
            | TyKind::Map(_, _)
            | TyKind::Func { .. }
            | TyKind::Interface(_) => {
                parent_edges.push(term.concrete_ty);
                if ctx.edge_seen.insert(term.concrete_ty) {
                    ctx.out.phase2_edges.push(term.concrete_ty);
                }
                false
            }
            TyKind::Option(raw_inner) => {
                let TyKind::Option(conc_inner) = *self.types.kind(term.concrete_ty) else {
                    return false;
                };
                self.walk_by_val_term(
                    ByValTerm {
                        raw_ty: raw_inner,
                        env_idx: term.env_idx,
                        creators: term.creators,
                        concrete_ty: conc_inner,
                    },
                    assoc_depth,
                    root_ty,
                    state,
                    ctx,
                    parent_edges,
                    parent_children,
                )
            }
            TyKind::Array(raw_elem, _) => {
                let TyKind::Array(conc_elem, _) = *self.types.kind(term.concrete_ty) else {
                    return false;
                };
                self.walk_by_val_term(
                    ByValTerm {
                        raw_ty: raw_elem,
                        env_idx: term.env_idx,
                        creators: term.creators,
                        concrete_ty: conc_elem,
                    },
                    assoc_depth,
                    root_ty,
                    state,
                    ctx,
                    parent_edges,
                    parent_children,
                )
            }
            TyKind::Result(raw_ok, raw_err) => {
                let TyKind::Result(conc_ok, conc_err) = *self.types.kind(term.concrete_ty) else {
                    return false;
                };
                let t1 = self.walk_by_val_term(
                    ByValTerm {
                        raw_ty: raw_ok,
                        env_idx: term.env_idx,
                        creators: term.creators.clone(),
                        concrete_ty: conc_ok,
                    },
                    assoc_depth,
                    root_ty,
                    state,
                    ctx,
                    parent_edges,
                    parent_children,
                );
                let t2 = self.walk_by_val_term(
                    ByValTerm {
                        raw_ty: raw_err,
                        env_idx: term.env_idx,
                        creators: term.creators,
                        concrete_ty: conc_err,
                    },
                    assoc_depth,
                    root_ty,
                    state,
                    ctx,
                    parent_edges,
                    parent_children,
                );
                t1 || t2
            }
            TyKind::Tuple(raw_elems) => {
                let TyKind::Tuple(conc_elems) = self.types.kind(term.concrete_ty).clone() else {
                    return false;
                };
                let mut trunc = false;
                for (raw_e, conc_e) in raw_elems.into_iter().zip(conc_elems) {
                    trunc |= self.walk_by_val_term(
                        ByValTerm {
                            raw_ty: raw_e,
                            env_idx: term.env_idx,
                            creators: term.creators.clone(),
                            concrete_ty: conc_e,
                        },
                        assoc_depth,
                        root_ty,
                        state,
                        ctx,
                        parent_edges,
                        parent_children,
                    );
                }
                trunc
            }
            TyKind::Assoc {
                base: raw_base,
                interface,
                ..
            } => {
                self.demand_item(MacroItemKey::Interface(interface));
                let TyKind::Assoc {
                    base: conc_base, ..
                } = *self.types.kind(term.concrete_ty)
                else {
                    return false;
                };
                self.walk_by_val_term(
                    ByValTerm {
                        raw_ty: raw_base,
                        env_idx: term.env_idx,
                        creators: term.creators,
                        concrete_ty: conc_base,
                    },
                    assoc_depth,
                    root_ty,
                    state,
                    ctx,
                    parent_edges,
                    parent_children,
                )
            }
            TyKind::Struct(sid, raw_args) => {
                let TyKind::Struct(conc_sid, conc_args) = self.types.kind(term.concrete_ty).clone()
                else {
                    return false;
                };
                debug_assert_eq!(sid, conc_sid);
                self.walk_by_val_nominal(
                    MacroItemKey::Struct(sid),
                    sid.index(),
                    raw_args,
                    conc_args,
                    term,
                    assoc_depth,
                    root_ty,
                    state,
                    ctx,
                    parent_children,
                )
            }
            TyKind::Enum(eid, raw_args) => {
                let TyKind::Enum(conc_eid, conc_args) = self.types.kind(term.concrete_ty).clone()
                else {
                    return false;
                };
                debug_assert_eq!(eid, conc_eid);
                self.walk_by_val_nominal(
                    MacroItemKey::Enum(eid),
                    self.structs.len() + eid.index(),
                    raw_args,
                    conc_args,
                    term,
                    assoc_depth,
                    root_ty,
                    state,
                    ctx,
                    parent_children,
                )
            }
            TyKind::Newtype(nid, raw_args) => {
                let TyKind::Newtype(conc_nid, conc_args) =
                    self.types.kind(term.concrete_ty).clone()
                else {
                    return false;
                };
                debug_assert_eq!(nid, conc_nid);
                self.walk_by_val_nominal(
                    MacroItemKey::Newtype(nid),
                    self.structs.len() + self.enums.len() + nid.index(),
                    raw_args,
                    conc_args,
                    term,
                    assoc_depth,
                    root_ty,
                    state,
                    ctx,
                    parent_children,
                )
            }
            _ => false,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn walk_by_val_nominal(
        &mut self,
        item_key: MacroItemKey,
        owner_bit: usize,
        raw_args: Vec<TyId>,
        conc_args: Vec<TyId>,
        term: ByValTerm,
        assoc_depth: usize,
        root_ty: TyId,
        state: &mut DemandTyState,
        ctx: &mut ByValCtx,
        parent_children: &mut Vec<TyId>,
    ) -> bool {
        let concrete_ty = term.concrete_ty;
        if concrete_ty != root_ty {
            parent_children.push(concrete_ty);
        }
        if ctx.done_tys.contains(&concrete_ty) {
            return false;
        }
        if state.by_val_direct.contains_key(&concrete_ty) {
            self.replay_by_val_direct(concrete_ty, root_ty, state, ctx);
            return false;
        }

        self.demand_item(item_key);

        if ctx.active_tys.contains(&concrete_ty) || term.creators.contains(owner_bit) {
            if concrete_ty != root_ty
                && !conc_args.is_empty()
                && ctx.nominal_seen.insert(concrete_ty)
            {
                ctx.out.phase2_nominals.push(concrete_ty);
            }
            ctx.out.cap_trunc = true;
            return true;
        }

        ctx.active_tys.insert(concrete_ty);

        let mut body_creators = term.creators.clone();
        body_creators.insert(owner_bit);

        let child_env_idx = if conc_args.is_empty() {
            None
        } else {
            let mut arg_terms = Vec::with_capacity(conc_args.len());
            for (raw_a, conc_a) in raw_args.into_iter().zip(&conc_args) {
                if let TyKind::Param(pidx, _) = *self.types.kind(raw_a)
                    && let Some(peidx) = term.env_idx
                    && let Some(bound) = ctx.envs[peidx].get(pidx as usize).cloned()
                {
                    arg_terms.push(bound);
                } else {
                    arg_terms.push(ByValTerm {
                        raw_ty: raw_a,
                        env_idx: term.env_idx,
                        creators: term.creators.clone(),
                        concrete_ty: *conc_a,
                    });
                }
            }
            let idx = ctx.envs.len();
            ctx.envs.push(arg_terms);
            Some(idx)
        };

        let raw_member_tys: Vec<TyId> = match item_key {
            MacroItemKey::Struct(sid) => self.structs[sid.index()]
                .fields
                .iter()
                .map(|f| f.ty)
                .collect(),
            MacroItemKey::Enum(eid) => self.enums[eid.index()]
                .variants
                .iter()
                .flat_map(|v| v.fields.iter().copied())
                .collect(),
            MacroItemKey::Newtype(nid) => vec![self.newtypes[nid.index()].underlying],
            _ => Vec::new(),
        };

        let mut direct_edges = Vec::new();
        let mut direct_children = Vec::new();
        let mut my_trunc = false;

        for fty in raw_member_tys {
            let (sub_fty, overflowed) = if conc_args.is_empty() {
                (fty, false)
            } else {
                let mut used_impls = Vec::new();
                let res = mink_types::subst::substitute_ty_checked_with_impls(
                    &mut self.types,
                    fty,
                    &conc_args,
                    &self.impls,
                    &mut used_impls,
                );
                for u in used_impls {
                    self.demand_item(MacroItemKey::Impl(u));
                }
                res
            };
            if overflowed {
                ctx.out.cap_trunc = true;
                my_trunc = true;
                continue;
            }
            if Self::is_demand_leaf(&self.types, sub_fty) {
                continue;
            }
            if matches!(
                self.types.kind(sub_fty),
                TyKind::Ptr(_)
                    | TyKind::Slice(_)
                    | TyKind::Chan(_)
                    | TyKind::Map(_, _)
                    | TyKind::Func { .. }
                    | TyKind::Interface(_)
            ) {
                direct_edges.push(sub_fty);
                if ctx.edge_seen.insert(sub_fty) {
                    ctx.out.phase2_edges.push(sub_fty);
                }
                continue;
            }

            let crosses_assoc =
                !conc_args.is_empty() && Self::ty_contains_by_val_assoc(&self.types, fty);
            if crosses_assoc {
                if assoc_depth >= MAX_DEMAND_BY_VAL_ASSOC_DEPTH
                    || ctx.assoc_reentries >= MAX_DEMAND_BY_VAL_ASSOC_REENTRIES
                {
                    ctx.out.cap_trunc = true;
                    my_trunc = true;
                    continue;
                }
                ctx.assoc_reentries += 1;
                let assoc_term = ByValTerm {
                    raw_ty: sub_fty,
                    env_idx: None,
                    creators: SmallBitSet::default(),
                    concrete_ty: sub_fty,
                };
                my_trunc |= self.walk_by_val_term(
                    assoc_term,
                    assoc_depth + 1,
                    root_ty,
                    state,
                    ctx,
                    &mut direct_edges,
                    &mut direct_children,
                );
            } else {
                let field_term = ByValTerm {
                    raw_ty: fty,
                    env_idx: child_env_idx,
                    creators: body_creators.clone(),
                    concrete_ty: sub_fty,
                };
                my_trunc |= self.walk_by_val_term(
                    field_term,
                    assoc_depth,
                    root_ty,
                    state,
                    ctx,
                    &mut direct_edges,
                    &mut direct_children,
                );
            }
        }

        ctx.active_tys.remove(&concrete_ty);

        if concrete_ty != root_ty && !conc_args.is_empty() && ctx.nominal_seen.insert(concrete_ty) {
            ctx.out.phase2_nominals.push(concrete_ty);
        }

        if !my_trunc {
            ctx.done_tys.insert(concrete_ty);
            state.by_val_direct.insert(
                concrete_ty,
                ByValDirect {
                    indirect_edges: direct_edges,
                    by_val_children: direct_children,
                },
            );
        }
        my_trunc
    }

    fn demand_dfs(
        &mut self,
        ty: TyId,
        active_params: &[TypeParamDef],
        state: &mut DemandTyState,
    ) -> DemandDfsRes {
        if !self.demand_driven || Self::is_demand_leaf(&self.types, ty) {
            return DemandDfsRes::clean(u32::MAX);
        }
        if self.demanded_tys.contains(&ty)
            && (active_params.is_empty() || !self.types.contains_param(ty))
        {
            return DemandDfsRes::clean(u32::MAX);
        }
        if !active_params.is_empty() && state.scope_done.contains(&ty) {
            return DemandDfsRes::clean(u32::MAX);
        }
        if let Some(&idx) = state.active_dfs.get(&ty) {
            return DemandDfsRes::clean(idx);
        }
        if let Some(entry) = state.scc_memo.get(&ty) {
            return entry.res.clone();
        }
        if let Some(trunc_bits) = state.trunc_memo.get(&ty) {
            return DemandDfsRes {
                low: u32::MAX,
                had_any_trunc: true,
                cap_trunc: false,
                trunc_bits: trunc_bits.clone(),
            };
        }

        let active_entry = match self.types.kind(ty) {
            TyKind::Struct(sid, args) if !args.is_empty() => {
                state.active_owners.get(&DemandOwner::Struct(*sid)).copied()
            }
            TyKind::Enum(eid, args) if !args.is_empty() => {
                state.active_owners.get(&DemandOwner::Enum(*eid)).copied()
            }
            TyKind::Newtype(nid, args) if !args.is_empty() => state
                .active_owners
                .get(&DemandOwner::Newtype(*nid))
                .copied(),
            _ => None,
        };
        if let Some(entry_depth) = active_entry {
            let mut acc = DemandDfsRes::truncated(entry_depth);
            match self.types.kind(ty).clone() {
                TyKind::Struct(sid, args) => {
                    self.demand_item(MacroItemKey::Struct(sid));
                    let tp_bounds: Vec<Vec<InterfaceId>> = self.structs[sid.index()]
                        .type_params
                        .iter()
                        .map(|tp| tp.bounds.clone())
                        .collect();
                    self.demand_nominal_args_and_bounds(
                        tp_bounds,
                        &args,
                        active_params,
                        state,
                        &mut acc,
                    );
                }
                TyKind::Enum(eid, args) => {
                    self.demand_item(MacroItemKey::Enum(eid));
                    let tp_bounds: Vec<Vec<InterfaceId>> = self.enums[eid.index()]
                        .type_params
                        .iter()
                        .map(|tp| tp.bounds.clone())
                        .collect();
                    self.demand_nominal_args_and_bounds(
                        tp_bounds,
                        &args,
                        active_params,
                        state,
                        &mut acc,
                    );
                }
                TyKind::Newtype(nid, args) => {
                    self.demand_item(MacroItemKey::Newtype(nid));
                    let tp_bounds: Vec<Vec<InterfaceId>> = self.newtypes[nid.index()]
                        .type_params
                        .iter()
                        .map(|tp| tp.bounds.clone())
                        .collect();
                    self.demand_nominal_args_and_bounds(
                        tp_bounds,
                        &args,
                        active_params,
                        state,
                        &mut acc,
                    );
                }
                _ => {}
            }
            return acc;
        }

        let my_idx = state.next_index;
        state.next_index += 1;
        let stack_pos = state.stack.len();
        let impl_stack_pos = state.scc_impl_stack.len();
        state.active_dfs.insert(ty, my_idx);
        state.stack.push(ty);

        let mut acc = DemandDfsRes::clean(my_idx);

        match self.types.kind(ty).clone() {
            TyKind::Ptr(inner)
            | TyKind::Slice(inner)
            | TyKind::Array(inner, _)
            | TyKind::Chan(inner)
            | TyKind::Option(inner) => {
                let child = self.demand_dfs(inner, active_params, state);
                acc.merge(&child);
            }
            TyKind::Map(k, v) | TyKind::Result(k, v) => {
                let ck = self.demand_dfs(k, active_params, state);
                acc.merge(&ck);
                let cv = self.demand_dfs(v, active_params, state);
                acc.merge(&cv);
            }
            TyKind::Tuple(elems) => {
                for e in elems {
                    let child = self.demand_dfs(e, active_params, state);
                    acc.merge(&child);
                }
            }
            TyKind::Func { params, ret, .. } => {
                for p in params {
                    let child = self.demand_dfs(p, active_params, state);
                    acc.merge(&child);
                }
                let child = self.demand_dfs(ret, active_params, state);
                acc.merge(&child);
            }
            TyKind::Interface(iid) => {
                self.demand_item(MacroItemKey::Interface(iid));
            }
            TyKind::Assoc {
                base, interface, ..
            } => {
                let child = self.demand_dfs(base, active_params, state);
                acc.merge(&child);
                self.demand_item(MacroItemKey::Interface(interface));
            }
            TyKind::Struct(sid, args) => {
                self.demand_dfs_nominal(
                    ty,
                    MacroItemKey::Struct(sid),
                    DemandOwner::Struct(sid),
                    &args,
                    active_params,
                    state,
                    &mut acc,
                );
            }
            TyKind::Enum(eid, args) => {
                self.demand_dfs_nominal(
                    ty,
                    MacroItemKey::Enum(eid),
                    DemandOwner::Enum(eid),
                    &args,
                    active_params,
                    state,
                    &mut acc,
                );
            }
            TyKind::Newtype(nid, args) => {
                self.demand_dfs_nominal(
                    ty,
                    MacroItemKey::Newtype(nid),
                    DemandOwner::Newtype(nid),
                    &args,
                    active_params,
                    state,
                    &mut acc,
                );
            }
            _ => {}
        }

        state.active_dfs.remove(&ty);

        if acc.low == my_idx {
            state.drain_scc_impl_stack(impl_stack_pos);
            if !acc.had_any_trunc && !acc.cap_trunc {
                for member in state.stack.drain(stack_pos..) {
                    state.scc_memo.remove(&member);
                    if active_params.is_empty() {
                        self.demanded_tys.insert(member);
                    } else {
                        state.scope_done.insert(member);
                    }
                }
            } else {
                acc.trunc_bits.clear_at_or_above(state.owner_stack_depth);
                for member in state.stack.drain(stack_pos..) {
                    state.scc_memo.remove(&member);
                }
                if let Some(bucket) = acc.trunc_bits.highest_bit() {
                    debug_assert!(bucket < state.owner_stack_depth);
                    state.cache_trunc_memo(ty, acc.trunc_bits.clone(), bucket);
                } else {
                    // All owner truncations were internal (already popped) and/or a Phase-1
                    // cap/cycle occurred inside `ty`'s own fresh `(0, 0)` `demand_by_value`.
                    // Finalize ONLY the SCC root `ty` (never non-root SCC members) so re-entering
                    // `ty` stays O(1) without poisoning any interior or sibling types.
                    if active_params.is_empty() {
                        self.demanded_tys.insert(ty);
                    } else {
                        state.scope_done.insert(ty);
                    }
                    acc.had_any_trunc = false;
                    acc.cap_trunc = false;
                }
            }
            acc.low = u32::MAX;
        } else {
            acc.trunc_bits.clear_at_or_above(state.owner_stack_depth);
            state.cache_scc_memo(ty, my_idx, acc.clone());
        }
        acc
    }

    #[allow(clippy::too_many_arguments)]
    fn demand_dfs_nominal(
        &mut self,
        ty: TyId,
        item_key: MacroItemKey,
        owner: DemandOwner,
        args: &[TyId],
        active_params: &[TypeParamDef],
        state: &mut DemandTyState,
        acc: &mut DemandDfsRes,
    ) {
        self.demand_item(item_key);
        let tp_bounds: Vec<Vec<InterfaceId>> = match item_key {
            MacroItemKey::Struct(sid) => self.structs[sid.index()]
                .type_params
                .iter()
                .map(|tp| tp.bounds.clone())
                .collect(),
            MacroItemKey::Enum(eid) => self.enums[eid.index()]
                .type_params
                .iter()
                .map(|tp| tp.bounds.clone())
                .collect(),
            MacroItemKey::Newtype(nid) => self.newtypes[nid.index()]
                .type_params
                .iter()
                .map(|tp| tp.bounds.clone())
                .collect(),
            _ => Vec::new(),
        };
        self.demand_nominal_args_and_bounds(tp_bounds, args, active_params, state, acc);

        let pushed_depth = if !args.is_empty() {
            let depth = state.owner_stack_depth;
            let prev = state.active_owners.insert(owner, depth);
            debug_assert!(prev.is_none());
            state.owner_stack_depth += 1;
            Some(depth)
        } else {
            None
        };

        let p1 = self.demand_by_value(ty, state);
        acc.cap_trunc |= p1.cap_trunc;

        self.demand_item_extra_deps(item_key, args, active_params, state, acc);

        for nom_ty in p1.phase2_nominals {
            self.demand_by_val_nominal_obligations(nom_ty, active_params, state, acc);
        }

        for edge_ty in p1.phase2_edges {
            let child = self.demand_dfs(edge_ty, active_params, state);
            acc.merge(&child);
        }

        if let Some(depth) = pushed_depth {
            state.owner_stack_depth -= 1;
            state.active_owners.remove(&owner);
            acc.trunc_bits.clear_at_or_above(depth);
            state.evict_at_depth(depth);
        }
    }

    fn type_name_key_and_span(&self, pkg: PkgId, name: Symbol) -> Option<(MacroItemKey, Span)> {
        if let Some(&ow) = self.type_by_name.get(&(pkg, name)) {
            return Some(match ow {
                OwnerType::Struct(sid) => (
                    MacroItemKey::Struct(sid),
                    self.structs[sid.index()].name_span,
                ),
                OwnerType::Enum(eid) => {
                    (MacroItemKey::Enum(eid), self.enums[eid.index()].name_span)
                }
                OwnerType::Newtype(nid) => (
                    MacroItemKey::Newtype(nid),
                    self.newtypes[nid.index()].name_span,
                ),
            });
        }
        if let Some(&aid) = self.alias_by_name.get(&(pkg, name)) {
            return Some((
                MacroItemKey::TypeAlias(aid),
                self.type_aliases[aid.index()].name_span,
            ));
        }
        if let Some(&iid) = self.interface_by_name.get(&(pkg, name)) {
            return Some((
                MacroItemKey::Interface(iid),
                self.interfaces[iid.index()].name_span,
            ));
        }
        None
    }

    fn filter_decls(&self, decls: &[DeclId]) -> Vec<DeclId> {
        if let Some(skip) = self.skip_decls {
            decls
                .iter()
                .copied()
                .filter(|did| !skip.contains(did))
                .collect()
        } else {
            decls.to_vec()
        }
    }

    fn package_decls(&self) -> Vec<(PkgId, Vec<DeclId>)> {
        if self.ast.packages.is_empty() {
            vec![(PkgId::ROOT, self.filter_decls(&self.ast.top_level))]
        } else {
            self.ast
                .packages
                .iter()
                .map(|p| (p.id, self.filter_decls(&p.decls)))
                .collect()
        }
    }

    /// Returns `(PkgId, decls)` in dependency-first topological order (imported
    /// packages before the packages that import them).
    fn package_decls_in_dep_order(&self) -> Vec<(PkgId, Vec<DeclId>)> {
        if self.ast.packages.is_empty() {
            vec![(PkgId::ROOT, self.filter_decls(&self.ast.top_level))]
        } else {
            self.pkg_dep_order
                .iter()
                .map(|&pkg| {
                    (
                        pkg,
                        self.filter_decls(&self.ast.packages[pkg.index()].decls),
                    )
                })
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
                        if let Some((prev_key, prev_span)) = self.type_name_key_and_span(pkg, name)
                        {
                            if self.header_stripping {
                                if let Some(prev_decl) = self.macro_item_to_decl_id(prev_key) {
                                    self.duplicate_decls.insert(prev_decl);
                                }
                                self.duplicate_decls.insert(decl_id);
                            }
                            self.with_deferred_item(prev_key, |this| {
                                let s = this.interner.resolve(name);
                                this.diagnostics.push(
                                    Diagnostic::error(format!("duplicate type `{s}`"))
                                        .with_code("E0221")
                                        .with_label(name_span, format!("`{s}` redefined here"))
                                        .with_secondary_label(
                                            prev_span,
                                            "previous definition here",
                                        ),
                                );
                            });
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
                        if let Some((prev_key, prev_span)) = self.type_name_key_and_span(pkg, name)
                        {
                            if self.header_stripping {
                                if let Some(prev_decl) = self.macro_item_to_decl_id(prev_key) {
                                    self.duplicate_decls.insert(prev_decl);
                                }
                                self.duplicate_decls.insert(decl_id);
                            }
                            self.with_deferred_item(prev_key, |this| {
                                let s = this.interner.resolve(name);
                                this.diagnostics.push(
                                    Diagnostic::error(format!("duplicate type `{s}`"))
                                        .with_code("E0221")
                                        .with_label(name_span, format!("`{s}` redefined here"))
                                        .with_secondary_label(
                                            prev_span,
                                            "previous definition here",
                                        ),
                                );
                            });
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
                        if let Some((prev_key, prev_span)) = self.type_name_key_and_span(pkg, name)
                        {
                            if self.header_stripping {
                                if let Some(prev_decl) = self.macro_item_to_decl_id(prev_key) {
                                    self.duplicate_decls.insert(prev_decl);
                                }
                                self.duplicate_decls.insert(decl_id);
                            }
                            self.with_deferred_item(prev_key, |this| {
                                let s = this.interner.resolve(name);
                                this.diagnostics.push(
                                    Diagnostic::error(format!("duplicate type `{s}`"))
                                        .with_code("E0221")
                                        .with_label(name_span, format!("`{s}` redefined here"))
                                        .with_secondary_label(
                                            prev_span,
                                            "previous definition here",
                                        ),
                                );
                            });
                            continue;
                        }
                        let id = InterfaceId(self.interfaces.len() as u32);
                        self.interfaces.push(InterfaceDef {
                            id,
                            pkg,
                            decl: decl_id,
                            name,
                            name_span,
                            super_interfaces: Vec::new(),
                            all_super_interfaces: Vec::new(),
                            assoc_types: Vec::new(),
                            methods: Vec::new(),
                            object_safe: true,
                            object_safety_reason: None,
                        });
                        self.interface_by_name.insert((pkg, name), id);
                    }
                    DeclKind::Newtype {
                        name,
                        name_span,
                        underlying,
                        ..
                    } => {
                        if let Some((prev_key, prev_span)) = self.type_name_key_and_span(pkg, name)
                        {
                            if self.header_stripping {
                                if let Some(prev_decl) = self.macro_item_to_decl_id(prev_key) {
                                    self.duplicate_decls.insert(prev_decl);
                                }
                                self.duplicate_decls.insert(decl_id);
                            }
                            self.with_deferred_item(prev_key, |this| {
                                let s = this.interner.resolve(name);
                                this.diagnostics.push(
                                    Diagnostic::error(format!("duplicate type `{s}`"))
                                        .with_code("E0221")
                                        .with_label(name_span, format!("`{s}` redefined here"))
                                        .with_secondary_label(
                                            prev_span,
                                            "previous definition here",
                                        ),
                                );
                            });
                            continue;
                        }
                        let id = NewtypeId(self.newtypes.len() as u32);
                        let underlying_span = self.ast.type_span(underlying);
                        self.newtypes.push(NewtypeDef {
                            id,
                            pkg,
                            decl: decl_id,
                            name,
                            name_span,
                            type_params: Vec::new(),
                            underlying: TyId::ERROR,
                            underlying_span,
                        });
                        self.newtype_state.push(ResolveState::Unvisited);
                        self.type_by_name
                            .insert((pkg, name), OwnerType::Newtype(id));
                    }
                    DeclKind::TypeAlias {
                        name,
                        name_span,
                        target,
                        ..
                    } => {
                        if let Some((prev_key, prev_span)) = self.type_name_key_and_span(pkg, name)
                        {
                            if self.header_stripping {
                                if let Some(prev_decl) = self.macro_item_to_decl_id(prev_key) {
                                    self.duplicate_decls.insert(prev_decl);
                                }
                                self.duplicate_decls.insert(decl_id);
                            }
                            self.with_deferred_item(prev_key, |this| {
                                let s = this.interner.resolve(name);
                                this.diagnostics.push(
                                    Diagnostic::error(format!("duplicate type `{s}`"))
                                        .with_code("E0221")
                                        .with_label(name_span, format!("`{s}` redefined here"))
                                        .with_secondary_label(
                                            prev_span,
                                            "previous definition here",
                                        ),
                                );
                            });
                            continue;
                        }
                        let id = TypeAliasId(self.type_aliases.len() as u32);
                        let target_span = self.ast.type_span(target);
                        self.type_aliases.push(TypeAliasDef {
                            id,
                            pkg,
                            decl: decl_id,
                            name,
                            name_span,
                            type_params: Vec::new(),
                            target: TyId::ERROR,
                            target_span,
                        });
                        self.alias_state.push(ResolveState::Unvisited);
                        self.alias_by_name.insert((pkg, name), id);
                    }
                    DeclKind::Func {
                        name,
                        receiver: mink_ast::ReceiverKind::None,
                        ..
                    }
                    | DeclKind::ExternFunc { name, .. }
                    | DeclKind::Var { name, .. } => {
                        self.pkg_value_names.insert((pkg, name));
                    }
                    DeclKind::ExternBlock { items, .. } => {
                        let item_ids: Vec<DeclId> = self.ast.decl_slice(items).to_vec();
                        for item_id in item_ids {
                            if let DeclKind::ExternFunc { name, .. } = self.ast.decl_kind(item_id) {
                                self.pkg_value_names.insert((pkg, name));
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    pub(crate) fn resolve_type_params_checked(
        &mut self,
        pkg: PkgId,
        range: IdxRange<TypeParamId>,
        start_index: u32,
    ) -> (Vec<TypeParamDef>, bool) {
        let ids: Vec<TypeParamId> = self.ast.type_param_slice(range).to_vec();
        let mut seen: HashMap<Symbol, Span> = HashMap::new();
        let mut out = Vec::with_capacity(ids.len());
        let mut had_invalid_bound = false;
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
                    if !bounds.contains(&iid) {
                        bounds.push(iid);
                    }
                } else {
                    had_invalid_bound = true;
                }
            }
            out.push(TypeParamDef {
                index: start_index + offset as u32,
                name,
                span: name_span,
                bounds,
            });
        }
        (out, had_invalid_bound)
    }

    pub(crate) fn resolve_type_params(
        &mut self,
        pkg: PkgId,
        range: IdxRange<TypeParamId>,
        start_index: u32,
    ) -> Vec<TypeParamDef> {
        self.resolve_type_params_checked(pkg, range, start_index).0
    }

    /// Resolves generic type parameters on every struct and enum across all
    /// packages before resolving interface signatures, struct fields, or enum
    /// variants so cross-package and forward generic references always see
    /// accurate type parameter counts and bounds.
    fn resolve_nominal_type_params(&mut self) {
        for idx in 0..self.structs.len() {
            let sid = StructId(idx as u32);
            let pkg = self.structs[idx].pkg;
            let decl_id = self.structs[idx].decl;
            let DeclKind::Struct { type_params, .. } = self.ast.decl_kind(decl_id) else {
                continue;
            };
            self.structs[idx].type_params = self
                .with_deferred_item(MacroItemKey::Struct(sid), |this| {
                    this.resolve_type_params(pkg, type_params, 0)
                });
        }
        for idx in 0..self.enums.len() {
            let eid = EnumId(idx as u32);
            let pkg = self.enums[idx].pkg;
            let decl_id = self.enums[idx].decl;
            let DeclKind::Enum { type_params, .. } = self.ast.decl_kind(decl_id) else {
                continue;
            };
            self.enums[idx].type_params = self
                .with_deferred_item(MacroItemKey::Enum(eid), |this| {
                    this.resolve_type_params(pkg, type_params, 0)
                });
        }
        for idx in 0..self.newtypes.len() {
            let nid = NewtypeId(idx as u32);
            let pkg = self.newtypes[idx].pkg;
            let decl_id = self.newtypes[idx].decl;
            let DeclKind::Newtype { type_params, .. } = self.ast.decl_kind(decl_id) else {
                continue;
            };
            self.newtypes[idx].type_params = self
                .with_deferred_item(MacroItemKey::Newtype(nid), |this| {
                    this.resolve_type_params(pkg, type_params, 0)
                });
        }
        for idx in 0..self.type_aliases.len() {
            let aid = TypeAliasId(idx as u32);
            let pkg = self.type_aliases[idx].pkg;
            let decl_id = self.type_aliases[idx].decl;
            let DeclKind::TypeAlias { type_params, .. } = self.ast.decl_kind(decl_id) else {
                continue;
            };
            self.type_aliases[idx].type_params = self
                .with_deferred_item(MacroItemKey::TypeAlias(aid), |this| {
                    this.resolve_type_params(pkg, type_params, 0)
                });
        }
    }

    pub(crate) fn alias_has_type_params(&self, aid: TypeAliasId) -> bool {
        let decl_id = self.type_aliases[aid.index()].decl;
        matches!(
            self.ast.decl_kind(decl_id),
            DeclKind::TypeAlias { type_params, .. } if !type_params.is_empty()
        )
    }

    fn mark_header_cycle_from(&mut self, target_decl: DeclId) {
        if !self.header_stripping {
            return;
        }
        if let Some(pos) = self
            .header_visit_stack
            .iter()
            .rposition(|&d| d == target_decl)
        {
            self.header_error_decls
                .extend(self.header_visit_stack[pos..].iter().copied());
        } else {
            self.header_error_decls.insert(target_decl);
        }
    }

    /// 3-color DFS resolution for `type Alias = Target`, catching direct, indirect, structural,
    /// generic, and const-alias cycles with `E0400`.
    pub(crate) fn ensure_alias_resolved(&mut self, aid: TypeAliasId) -> TyId {
        let idx = aid.index();
        match self.alias_state[idx] {
            ResolveState::Done => return self.type_aliases[idx].target,
            ResolveState::Visiting => {
                self.mark_header_cycle_from(self.type_aliases[idx].decl);
                let name = self.type_aliases[idx].name;
                let span = self.type_aliases[idx].target_span;
                let s = self.interner.resolve(name);
                let diag = Diagnostic::error(format!("cyclic type alias `{s}`"))
                    .with_code("E0400")
                    .with_label(span, "type alias expands to itself cyclically");
                if self.active_trial_id != 0 {
                    if self.capture_item_diags() {
                        self.deferred_diags
                            .entry(MacroItemKey::TypeAlias(aid))
                            .or_default()
                            .push(diag);
                    } else {
                        self.committed_diags.push(diag);
                    }
                } else {
                    self.diagnostics.push(diag);
                }
                self.type_aliases[idx].target = TyId::ERROR;
                return TyId::ERROR;
            }
            ResolveState::Unvisited => {}
        }
        self.alias_state[idx] = ResolveState::Visiting;
        let pkg = self.type_aliases[idx].pkg;
        let decl_id = self.type_aliases[idx].decl;
        let tparams = self.type_aliases[idx].type_params.clone();
        let target_ty_id = match self.ast.decl_kind(decl_id) {
            DeclKind::TypeAlias { target, .. } => target,
            _ => {
                self.alias_state[idx] = ResolveState::Done;
                return TyId::ERROR;
            }
        };
        let scope = TypeScope {
            pkg,
            params: tparams,
            self_ty: None,
            impl_interface: None,
            assoc_map: HashMap::new(),
            local_consts: HashMap::new(),
        };
        let prev_trial_id = self.active_trial_id;
        let (saved_outer_diags, saved_committed_diags) = if prev_trial_id != 0 {
            self.active_trial_id = 0;
            let committed = std::mem::take(&mut self.committed_diags);
            let outer = if !self.capture_item_diags() {
                Some(std::mem::take(self.diagnostics))
            } else {
                None
            };
            (outer, Some(committed))
        } else {
            (None, None)
        };
        if self.header_stripping {
            self.header_visit_stack.push(decl_id);
        }
        let resolved = self.with_deferred_item(MacroItemKey::TypeAlias(aid), |this| {
            this.resolve_type(target_ty_id, &scope)
        });
        if self.header_stripping {
            self.header_visit_stack.pop();
        }
        if let Some(mut prev_committed) = saved_committed_diags {
            let inner_committed = std::mem::take(&mut self.committed_diags);
            prev_committed.extend(inner_committed);
            if let Some(outer_diags) = saved_outer_diags {
                let emitted = std::mem::replace(self.diagnostics, outer_diags);
                if !emitted.is_empty() {
                    prev_committed.extend(emitted);
                }
            }
            self.committed_diags = prev_committed;
        }
        self.active_trial_id = prev_trial_id;
        self.type_aliases[idx].target = resolved;
        self.alias_state[idx] = ResolveState::Done;
        resolved
    }

    fn resolve_type_aliases(&mut self) {
        let prev_defer = self.defer_interface_object_safety;
        self.defer_interface_object_safety = true;
        for idx in 0..self.type_aliases.len() {
            let aid = TypeAliasId(idx as u32);
            let _ = self.ensure_alias_resolved(aid);
        }
        self.defer_interface_object_safety = prev_defer;
    }

    pub(crate) fn ensure_newtype_resolved(&mut self, nid: NewtypeId) {
        let idx = nid.index();
        if self.newtype_state[idx] != ResolveState::Unvisited {
            return;
        }
        self.newtype_state[idx] = ResolveState::Visiting;
        let pkg = self.newtypes[idx].pkg;
        let decl_id = self.newtypes[idx].decl;
        let tparams = self.newtypes[idx].type_params.clone();
        let underlying_ty_id = match self.ast.decl_kind(decl_id) {
            DeclKind::Newtype { underlying, .. } => underlying,
            _ => {
                self.newtype_state[idx] = ResolveState::Done;
                return;
            }
        };
        let scope = TypeScope {
            pkg,
            params: tparams,
            self_ty: None,
            impl_interface: None,
            assoc_map: HashMap::new(),
            local_consts: HashMap::new(),
        };
        let prev_trial_id = self.active_trial_id;
        let (saved_outer_diags, saved_committed_diags) = if prev_trial_id != 0 {
            self.active_trial_id = 0;
            let committed = std::mem::take(&mut self.committed_diags);
            let outer = if !self.capture_item_diags() {
                Some(std::mem::take(self.diagnostics))
            } else {
                None
            };
            (outer, Some(committed))
        } else {
            (None, None)
        };
        if self.header_stripping {
            self.header_visit_stack.push(decl_id);
        }
        let resolved = self.with_deferred_item(MacroItemKey::Newtype(nid), |this| {
            this.resolve_type(underlying_ty_id, &scope)
        });
        if self.header_stripping {
            self.header_visit_stack.pop();
        }
        if let Some(mut prev_committed) = saved_committed_diags {
            let inner_committed = std::mem::take(&mut self.committed_diags);
            prev_committed.extend(inner_committed);
            if let Some(outer_diags) = saved_outer_diags {
                let emitted = std::mem::replace(self.diagnostics, outer_diags);
                if !emitted.is_empty() {
                    prev_committed.extend(emitted);
                }
            }
            self.committed_diags = prev_committed;
        }
        self.active_trial_id = prev_trial_id;
        self.newtypes[idx].underlying = resolved;
        self.newtype_state[idx] = ResolveState::Done;
    }

    fn resolve_newtypes(&mut self) {
        for idx in 0..self.newtypes.len() {
            let nid = NewtypeId(idx as u32);
            let was_already_done = self.newtype_state[idx] == ResolveState::Done;
            self.ensure_newtype_resolved(nid);
            // If this newtype was eagerly resolved during alias resolution (when interface
            // object-safety was deferred), re-check object safety of its underlying type now.
            if was_already_done {
                let underlying = self.newtypes[idx].underlying;
                if let Some(bad_iid) = iface::find_non_object_safe_iface_in_ty(
                    &self.types,
                    underlying,
                    &self.interfaces,
                ) {
                    let decl_id = self.newtypes[idx].decl;
                    if let DeclKind::Newtype {
                        underlying: u_ty_id,
                        ..
                    } = self.ast.decl_kind(decl_id)
                    {
                        let iface_name = self.interfaces[bad_iid.index()].name;
                        self.with_deferred_item(MacroItemKey::Newtype(nid), |this| {
                            this.emit_non_object_safe_error(u_ty_id, bad_iid, iface_name);
                        });
                        self.newtypes[idx].underlying = TyId::ERROR;
                    }
                }
            }
        }
    }

    fn check_or_defer_type_bounds(
        &mut self,
        tparams: &[TypeParamDef],
        args: &[TyId],
        span: Span,
        active_params: &[TypeParamDef],
    ) {
        for (tp, &arg_ty) in tparams.iter().zip(args) {
            if arg_ty == TyId::ERROR
                || matches!(
                    self.types.kind(arg_ty),
                    TyKind::TypeVar(_) | TyKind::IntVar(_) | TyKind::FloatVar(_)
                )
            {
                continue;
            }
            for &bound_iid in &tp.bounds {
                if self.impls_collected && !self.in_pre_impl_reresolve {
                    if ty_contains_deferred_array(&self.types, arg_ty) {
                        if self.defer_const_assoc {
                            self.hit_deferred_const_assoc = true;
                        } else {
                            self.pending_type_bounds.push(PendingTypeBound {
                                item_key: self.active_macro_item,
                                ty: arg_ty,
                                iface: bound_iid,
                                span,
                                active_params: active_params.to_vec(),
                                trial_id: self.active_trial_id,
                            });
                        }
                        continue;
                    }
                    if iface::ty_contains_any_assoc(&self.types, arg_ty) {
                        self.saw_assoc_type_bound = true;
                        if !iface::ty_contains_param_ge(&self.types, arg_ty, 0) {
                            self.concrete_type_bound_proofs
                                .push(ConcreteTypeBoundProof {
                                    item_key: self.active_macro_item,
                                    ty: arg_ty,
                                    iface: bound_iid,
                                    span,
                                    trial_id: self.active_trial_id,
                                });
                        }
                        continue;
                    }
                    let mut proof_impls = Vec::new();
                    let (found, depth_exceeded) = self.find_interface_impl_with_depth_flag(
                        arg_ty,
                        bound_iid,
                        active_params,
                        self.demand_driven.then_some(&mut proof_impls),
                    );
                    if found.is_none() {
                        let ts = self.ty_name(arg_ty);
                        let is_s = self
                            .interner
                            .resolve(self.interfaces[bound_iid.index()].name);
                        let label = if depth_exceeded {
                            format!("interface bound `{is_s}` proof exceeded recursion limit")
                        } else {
                            format!("required by interface bound `{is_s}`")
                        };
                        self.diagnostics.push(
                            Diagnostic::error(format!("type `{ts}` does not implement `{is_s}`"))
                                .with_code("E0256")
                                .with_label(span, label),
                        );
                    } else {
                        if matches!(found, Some(iface::ImplMatch::Impl { .. }))
                            && !self.types.contains_param(arg_ty)
                        {
                            self.concrete_type_bound_proofs
                                .push(ConcreteTypeBoundProof {
                                    item_key: self.active_macro_item,
                                    ty: arg_ty,
                                    iface: bound_iid,
                                    span,
                                    trial_id: self.active_trial_id,
                                });
                        }
                        if self.demand_driven {
                            for imp_id in proof_impls {
                                self.record_macro_dep(MacroItemKey::Impl(imp_id));
                            }
                        }
                    }
                } else {
                    self.pending_type_bounds.push(PendingTypeBound {
                        item_key: self.active_macro_item,
                        ty: arg_ty,
                        iface: bound_iid,
                        span,
                        active_params: active_params.to_vec(),
                        trial_id: self.active_trial_id,
                    });
                }
            }
        }
    }

    fn validate_pending_type_bounds(&mut self) {
        let pending = std::mem::take(&mut self.pending_type_bounds);
        for PendingTypeBound {
            item_key,
            ty: arg_ty,
            iface: bound_iid,
            span,
            active_params,
            ..
        } in pending
        {
            if arg_ty == TyId::ERROR
                || matches!(
                    self.types.kind(arg_ty),
                    TyKind::TypeVar(_) | TyKind::IntVar(_) | TyKind::FloatVar(_)
                )
            {
                continue;
            }
            if iface::ty_contains_any_assoc(&self.types, arg_ty) {
                self.saw_assoc_type_bound = true;
                if !iface::ty_contains_param_ge(&self.types, arg_ty, 0) {
                    self.concrete_type_bound_proofs
                        .push(ConcreteTypeBoundProof {
                            item_key,
                            ty: arg_ty,
                            iface: bound_iid,
                            span,
                            trial_id: 0,
                        });
                }
                continue;
            }
            let mut proof_impls = Vec::new();
            let (found, depth_exceeded) = self.find_interface_impl_with_depth_flag(
                arg_ty,
                bound_iid,
                &active_params,
                self.demand_driven.then_some(&mut proof_impls),
            );
            if found.is_none() {
                let check_fn = |this: &mut Self| {
                    let ts = this.ty_name(arg_ty);
                    let is_s = this
                        .interner
                        .resolve(this.interfaces[bound_iid.index()].name);
                    let label = if depth_exceeded {
                        format!("interface bound `{is_s}` proof exceeded recursion limit")
                    } else {
                        format!("required by interface bound `{is_s}`")
                    };
                    this.diagnostics.push(
                        Diagnostic::error(format!("type `{ts}` does not implement `{is_s}`"))
                            .with_code("E0256")
                            .with_label(span, label),
                    );
                };
                if let Some(key) = item_key {
                    self.with_deferred_item(key, check_fn);
                } else {
                    check_fn(self);
                }
            } else {
                if matches!(found, Some(iface::ImplMatch::Impl { .. }))
                    && !self.types.contains_param(arg_ty)
                {
                    self.concrete_type_bound_proofs
                        .push(ConcreteTypeBoundProof {
                            item_key,
                            ty: arg_ty,
                            iface: bound_iid,
                            span,
                            trial_id: 0,
                        });
                }
                if self.demand_driven
                    && let Some(key) = item_key
                {
                    let entry = self.item_deps.entry(key).or_default();
                    for imp_id in proof_impls {
                        entry.push(MacroItemKey::Impl(imp_id));
                    }
                }
            }
        }
    }

    /// Re-validates concrete nominal type-parameter bounds after body checking & generic
    /// substitution whenever any nominal type bound was deferred due to a generic associated-type
    /// projection (e.g. `Box[T.Out]`, `SortedSet[T.Out]`, `Holder[T]`, `Alias[T]`).
    ///
    /// Runs right before `validate_layouts()` so concrete instantiations that violate a nominal
    /// type's interface bound emit `E0256` cleanly instead of slipping through to JIT or causing
    /// spurious `E0403` layout recursion failures.
    fn validate_post_body_concrete_bounds(&mut self, checked_funcs: Option<&[bool]>) {
        if !self.saw_assoc_type_bound {
            return;
        }

        // Flush any signature-phase declaration bound proofs that were not already moved.
        let pending_decl_checks = std::mem::take(&mut self.decl_bound_checks);
        for (decl_id, checks) in pending_decl_checks {
            if let Some(fid) = self.decl_to_func.get(decl_id.index()).copied().flatten() {
                self.func_bound_checks
                    .entry(fid)
                    .or_default()
                    .extend(checks);
            }
        }

        // 1. Compute the exact set of generic nominal owners whose fields/variants/underlying
        //    directly or transitively contain an associated-type projection OR depend on an
        //    interface with a generic impl whose associated types contain assoc projections.
        let mut owners_with_assoc: HashSet<OwnerType> = HashSet::new();
        let mut ifaces_with_assoc_impl: HashSet<InterfaceId> = HashSet::new();
        for (idx, s) in self.structs.iter().enumerate() {
            if !s.type_params.is_empty()
                && s.fields
                    .iter()
                    .any(|f| iface::ty_contains_any_assoc(&self.types, f.ty))
            {
                owners_with_assoc.insert(OwnerType::Struct(StructId(idx as u32)));
            }
        }
        for (idx, e) in self.enums.iter().enumerate() {
            if !e.type_params.is_empty()
                && e.variants.iter().any(|v| {
                    v.fields
                        .iter()
                        .any(|&f| iface::ty_contains_any_assoc(&self.types, f))
                })
            {
                owners_with_assoc.insert(OwnerType::Enum(EnumId(idx as u32)));
            }
        }
        for (idx, nt) in self.newtypes.iter().enumerate() {
            if !nt.type_params.is_empty()
                && iface::ty_contains_any_assoc(&self.types, nt.underlying)
            {
                owners_with_assoc.insert(OwnerType::Newtype(NewtypeId(idx as u32)));
            }
        }
        for imp in &self.impls {
            if !imp.type_params.is_empty()
                && imp
                    .assoc_types
                    .values()
                    .any(|&aty| iface::ty_contains_any_assoc(&self.types, aty))
            {
                ifaces_with_assoc_impl.insert(imp.interface);
            }
        }
        let collect_generic_owners = |types: &TypeArena, root: TyId, out: &mut Vec<OwnerType>| {
            let mut stack = vec![root];
            let mut seen = HashSet::new();
            while let Some(ty) = stack.pop() {
                if !seen.insert(ty) {
                    continue;
                }
                match types.kind(ty) {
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
                    TyKind::Struct(sid, args) => {
                        if !args.is_empty() {
                            out.push(OwnerType::Struct(*sid));
                        }
                        stack.extend(args.iter().copied());
                    }
                    TyKind::Enum(eid, args) => {
                        if !args.is_empty() {
                            out.push(OwnerType::Enum(*eid));
                        }
                        stack.extend(args.iter().copied());
                    }
                    TyKind::Newtype(nid, args) => {
                        if !args.is_empty() {
                            out.push(OwnerType::Newtype(*nid));
                        }
                        stack.extend(args.iter().copied());
                    }
                    TyKind::Tuple(args) => stack.extend(args.iter().copied()),
                    TyKind::Func { params, ret, .. } => {
                        stack.extend(params.iter().copied());
                        stack.push(*ret);
                    }
                    _ => {}
                }
            }
        };
        let iface_or_super_in_set =
            |iid: InterfaceId,
             interfaces: &[InterfaceDef],
             ifaces_with_assoc_impl: &HashSet<InterfaceId>| {
                ifaces_with_assoc_impl.contains(&iid)
                    || interfaces[iid.index()]
                        .all_super_interfaces
                        .iter()
                        .any(|sup| ifaces_with_assoc_impl.contains(sup))
            };
        let tparams_use_assoc_iface =
            |tparams: &[TypeParamDef],
             interfaces: &[InterfaceDef],
             ifaces_with_assoc_impl: &HashSet<InterfaceId>| {
                tparams.iter().any(|tp| {
                    tp.bounds
                        .iter()
                        .any(|&b| iface_or_super_in_set(b, interfaces, ifaces_with_assoc_impl))
                })
            };
        let has_bound_proofs = |proofs: Option<&Vec<(TyId, InterfaceId, Span)>>| {
            proofs.is_some_and(|list| !list.is_empty())
        };
        let mut refs = Vec::new();
        loop {
            let mut changed = false;
            for imp in &self.impls {
                if imp.type_params.is_empty() || ifaces_with_assoc_impl.contains(&imp.interface) {
                    continue;
                }
                if tparams_use_assoc_iface(
                    &imp.type_params,
                    &self.interfaces,
                    &ifaces_with_assoc_impl,
                ) || has_bound_proofs(self.impl_assoc_bound_proofs.get(&imp.id))
                {
                    ifaces_with_assoc_impl.insert(imp.interface);
                    changed = true;
                    continue;
                }
                refs.clear();
                for &aty in imp.assoc_types.values() {
                    collect_generic_owners(&self.types, aty, &mut refs);
                }
                if refs.iter().any(|r| owners_with_assoc.contains(r)) {
                    ifaces_with_assoc_impl.insert(imp.interface);
                    changed = true;
                }
            }
            for (idx, iface_def) in self.interfaces.iter().enumerate() {
                let iid = InterfaceId(idx as u32);
                if ifaces_with_assoc_impl.contains(&iid) {
                    continue;
                }
                if iface_def
                    .all_super_interfaces
                    .iter()
                    .any(|sup| ifaces_with_assoc_impl.contains(sup))
                {
                    ifaces_with_assoc_impl.insert(iid);
                    changed = true;
                }
            }
            for (idx, s) in self.structs.iter().enumerate() {
                let owner = OwnerType::Struct(StructId(idx as u32));
                if s.type_params.is_empty() || owners_with_assoc.contains(&owner) {
                    continue;
                }
                if tparams_use_assoc_iface(
                    &s.type_params,
                    &self.interfaces,
                    &ifaces_with_assoc_impl,
                ) || has_bound_proofs(self.owner_bound_proofs.get(&owner))
                {
                    owners_with_assoc.insert(owner);
                    changed = true;
                    continue;
                }
                refs.clear();
                for f in &s.fields {
                    collect_generic_owners(&self.types, f.ty, &mut refs);
                }
                if refs.iter().any(|r| owners_with_assoc.contains(r)) {
                    owners_with_assoc.insert(owner);
                    changed = true;
                }
            }
            for (idx, e) in self.enums.iter().enumerate() {
                let owner = OwnerType::Enum(EnumId(idx as u32));
                if e.type_params.is_empty() || owners_with_assoc.contains(&owner) {
                    continue;
                }
                if tparams_use_assoc_iface(
                    &e.type_params,
                    &self.interfaces,
                    &ifaces_with_assoc_impl,
                ) || has_bound_proofs(self.owner_bound_proofs.get(&owner))
                {
                    owners_with_assoc.insert(owner);
                    changed = true;
                    continue;
                }
                refs.clear();
                for v in &e.variants {
                    for &f in &v.fields {
                        collect_generic_owners(&self.types, f, &mut refs);
                    }
                }
                if refs.iter().any(|r| owners_with_assoc.contains(r)) {
                    owners_with_assoc.insert(owner);
                    changed = true;
                }
            }
            for (idx, nt) in self.newtypes.iter().enumerate() {
                let owner = OwnerType::Newtype(NewtypeId(idx as u32));
                if nt.type_params.is_empty() || owners_with_assoc.contains(&owner) {
                    continue;
                }
                if tparams_use_assoc_iface(
                    &nt.type_params,
                    &self.interfaces,
                    &ifaces_with_assoc_impl,
                ) || has_bound_proofs(self.owner_bound_proofs.get(&owner))
                {
                    owners_with_assoc.insert(owner);
                    changed = true;
                    continue;
                }
                refs.clear();
                collect_generic_owners(&self.types, nt.underlying, &mut refs);
                if refs.iter().any(|r| owners_with_assoc.contains(r)) {
                    owners_with_assoc.insert(owner);
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }

        let mut ctx = NominalBoundsCtx {
            owners_with_assoc,
            ifaces_with_assoc_impl,
            visited_tys: HashSet::new(),
            visited_iface_assocs: HashSet::new(),
            checked_nominal_roots: HashSet::new(),
            checked_iface_roots: HashSet::new(),
            verified_bounds: HashSet::new(),
            reported: HashSet::new(),
            concrete_memo: HashMap::new(),
            depth_memo: HashMap::new(),
        };

        // 2. Collect concrete roots from declarations, locals, expressions, type annotations,
        //    and concrete associated types resolved from generic impl bound checks.
        let mut roots: Vec<(TyId, Span)> = Vec::new();
        for (idx, s) in self.structs.iter().enumerate() {
            if !s.type_params.is_empty() {
                continue;
            }
            if self.demand_driven
                && !self
                    .demanded_items
                    .contains(&MacroItemKey::Struct(StructId(idx as u32)))
            {
                continue;
            }
            for f in &s.fields {
                roots.push((f.ty, f.name_span));
            }
        }
        for (idx, e) in self.enums.iter().enumerate() {
            if !e.type_params.is_empty() {
                continue;
            }
            if self.demand_driven
                && !self
                    .demanded_items
                    .contains(&MacroItemKey::Enum(EnumId(idx as u32)))
            {
                continue;
            }
            for v in &e.variants {
                for &f in &v.fields {
                    roots.push((f, v.name_span));
                }
            }
        }
        for (idx, nt) in self.newtypes.iter().enumerate() {
            if !nt.type_params.is_empty() {
                continue;
            }
            if self.demand_driven
                && !self
                    .demanded_items
                    .contains(&MacroItemKey::Newtype(NewtypeId(idx as u32)))
            {
                continue;
            }
            roots.push((nt.underlying, nt.underlying_span));
        }
        for (idx, al) in self.type_aliases.iter().enumerate() {
            if !al.type_params.is_empty() {
                continue;
            }
            if self.demand_driven
                && !self
                    .demanded_items
                    .contains(&MacroItemKey::TypeAlias(TypeAliasId(idx as u32)))
            {
                continue;
            }
            roots.push((al.target, al.target_span));
        }
        let mut non_generic_impl_ifaces: Vec<(TyId, InterfaceId, Span)> = Vec::new();
        let mut non_generic_impl_proofs: Vec<(TyId, InterfaceId, Span)> = Vec::new();
        for (idx, imp) in self.impls.iter().enumerate() {
            if !imp.type_params.is_empty() {
                continue;
            }
            if self.demand_driven
                && !self
                    .demanded_items
                    .contains(&MacroItemKey::Impl(ImplId(idx as u32)))
            {
                continue;
            }
            let imp_span = self.ast.decl_span(imp.decl);
            roots.push((imp.target_ty, imp_span));
            for &aty in imp.assoc_types.values() {
                roots.push((aty, imp_span));
            }
            if ctx.ifaces_with_assoc_impl.contains(&imp.interface) {
                non_generic_impl_ifaces.push((imp.target_ty, imp.interface, imp_span));
            }
            if let Some(proofs) = self.impl_assoc_bound_proofs.get(&imp.id) {
                non_generic_impl_proofs.extend(proofs.iter().copied());
            }
        }
        if !self.demand_driven {
            for c in &self.consts {
                roots.push((c.ty, c.name_span));
            }
        }
        for (idx, g) in self.globals.iter().enumerate() {
            if self.demand_driven
                && !self
                    .demanded_items
                    .contains(&MacroItemKey::Global(GlobalId(idx as u32)))
            {
                continue;
            }
            if g.ty != TyId::ERROR {
                roots.push((g.ty, g.ty_span));
            }
        }
        for (idx, f) in self.functions.iter().enumerate() {
            if !f.type_params.is_empty() {
                continue;
            }
            if let Some(checked) = checked_funcs
                && !checked.get(idx).copied().unwrap_or(false)
            {
                continue;
            }
            if let Some(oty) = f.owner_ty {
                roots.push((oty, f.name_span));
            }
            for &(_, pty, pspan) in &f.params {
                roots.push((pty, pspan));
            }
            roots.push((f.return_ty, f.name_span));
            if let Some(locals) = self.func_locals.get(idx) {
                for l in locals {
                    roots.push((l.ty, l.span));
                }
            }
        }
        if !self.demand_driven {
            for idx in 0..self.expr_types.len() {
                let ty = self.expr_types[idx];
                if ty != TyId::ERROR {
                    roots.push((ty, self.ast.expr_span(mink_ast::ExprId(idx as u32))));
                }
                if !self.expr_call_type_args[idx].is_empty() {
                    let sp = self.ast.expr_span(mink_ast::ExprId(idx as u32));
                    for &arg in &self.expr_call_type_args[idx] {
                        if arg != TyId::ERROR {
                            roots.push((arg, sp));
                        }
                    }
                }
            }
            for idx in 0..self.type_tys.len() {
                let ty = self.type_tys[idx];
                if ty != TyId::ERROR {
                    roots.push((ty, self.ast.type_span(mink_ast::TypeId(idx as u32))));
                }
            }
        }
        let checked_bound_assocs = std::mem::take(&mut self.checked_bound_assoc_tys);
        for (aty, span) in checked_bound_assocs {
            if let Some(final_aty) = self.normalize_if_assoc(aty, span) {
                roots.push((final_aty, span));
            }
        }
        for (target_ty, iface_id, imp_span) in non_generic_impl_ifaces {
            self.validate_concrete_iface_assocs(target_ty, iface_id, imp_span, &mut ctx);
        }
        for (raw_base, dep_iface, dep_span) in non_generic_impl_proofs {
            if let (Some(ty), _) =
                self.verify_concrete_bound_proof(raw_base, dep_iface, dep_span, false, &mut ctx)
            {
                self.validate_concrete_iface_assocs(ty, dep_iface, dep_span, &mut ctx);
            }
        }
        let concrete_type_proofs = std::mem::take(&mut self.concrete_type_bound_proofs);
        for ConcreteTypeBoundProof {
            item_key,
            ty: arg_ty,
            iface: bound_iid,
            span,
            ..
        } in concrete_type_proofs
        {
            if self.demand_driven
                && let Some(key) = item_key
                && !self.demanded_items.contains(&key)
            {
                continue;
            }
            if let (Some(ty), _) =
                self.verify_concrete_bound_proof(arg_ty, bound_iid, span, false, &mut ctx)
            {
                self.validate_concrete_iface_assocs(ty, bound_iid, span, &mut ctx);
            }
        }

        for (ty, span) in roots {
            self.validate_ty_nominal_bounds(ty, span, &mut ctx);
        }

        // 3. Walk reachable concrete generic function instantiations so assoc-deferred nominal
        //    bounds hidden inside generic function bodies (e.g. `var s Option[SortedSet[T.Out]]`),
        //    generic impl associated types, or transitive generic call chains are validated upon
        //    concrete instantiation. Matches `mink-mono`'s `MAX_INSTS_PER_FUNC = 2048` and
        //    `MAX_MONO_TYPE_DEPTH = 128` so every instantiation accepted by `mink-mono` is
        //    validated before `validate_layouts()` and polymorphic recursion terminates cleanly.
        enum ConcreteBoundItem {
            Global(GlobalId),
            Func(FuncId, Vec<TyId>),
        }
        const MAX_INSTS_PER_FUNC: usize = 2048;
        const MAX_INST_TYPE_DEPTH: usize = 128;
        let mut visited_insts: HashSet<(FuncId, Vec<TyId>)> = HashSet::new();
        let mut inst_counts: HashMap<FuncId, usize> = HashMap::new();
        let mut queue: VecDeque<ConcreteBoundItem> = VecDeque::new();
        let mut depth_memo: HashMap<TyId, usize> = HashMap::new();

        let try_enqueue = |types: &TypeArena,
                           functions: &[FuncSig],
                           checked_funcs: Option<&[bool]>,
                           visited_insts: &mut HashSet<(FuncId, Vec<TyId>)>,
                           inst_counts: &mut HashMap<FuncId, usize>,
                           depth_memo: &mut HashMap<TyId, usize>,
                           queue: &mut VecDeque<ConcreteBoundItem>,
                           fid: FuncId,
                           args: Vec<TyId>| {
            if fid.index() >= functions.len()
                || args.len() != functions[fid.index()].type_params.len()
            {
                return;
            }
            if let Some(checked) = checked_funcs
                && !checked.get(fid.index()).copied().unwrap_or(false)
            {
                return;
            }
            if args.iter().any(|&t| {
                ty_depth_bounded(types, t, MAX_INST_TYPE_DEPTH, depth_memo) > MAX_INST_TYPE_DEPTH
            }) {
                return;
            }
            let key = (fid, args.clone());
            if visited_insts.contains(&key) {
                return;
            }
            let count = inst_counts.entry(fid).or_insert(0);
            if *count >= MAX_INSTS_PER_FUNC {
                return;
            }
            *count += 1;
            visited_insts.insert(key);
            queue.push_back(ConcreteBoundItem::Func(fid, args));
        };

        for idx in 0..self.globals.len() {
            let gid = GlobalId(idx as u32);
            if self.demand_driven && !self.demanded_items.contains(&MacroItemKey::Global(gid)) {
                continue;
            }
            if self.global_inst_edges.contains_key(&gid) {
                queue.push_back(ConcreteBoundItem::Global(gid));
            }
        }

        for idx in 0..self.functions.len() {
            if self.functions[idx].type_params.is_empty() {
                try_enqueue(
                    &self.types,
                    &self.functions,
                    checked_funcs,
                    &mut visited_insts,
                    &mut inst_counts,
                    &mut depth_memo,
                    &mut queue,
                    FuncId(idx as u32),
                    Vec::new(),
                );
            }
        }

        while let Some(item) = queue.pop_front() {
            let (fn_span, concrete_args, edges) = match item {
                ConcreteBoundItem::Global(gid) => (
                    self.globals[gid.index()].name_span,
                    Vec::new(),
                    self.global_inst_edges
                        .get(&gid)
                        .cloned()
                        .unwrap_or_default(),
                ),
                ConcreteBoundItem::Func(fid, concrete_args) => {
                    let fn_span = self.functions[fid.index()].name_span;
                    if !concrete_args.is_empty() {
                        let mut tys_to_check: Vec<(TyId, Span)> = Vec::new();
                        let impl_assoc_check = {
                            let sig = &self.functions[fid.index()];
                            if let Some(oty) = sig.owner_ty {
                                tys_to_check.push((oty, sig.name_span));
                            }
                            for &(_, pty, pspan) in &sig.params {
                                tys_to_check.push((pty, pspan));
                            }
                            tys_to_check.push((sig.return_ty, sig.name_span));
                            if let Some(locals) = self.func_locals.get(fid.index()) {
                                for l in locals {
                                    tys_to_check.push((l.ty, l.span));
                                }
                            }
                            if let Some(body_tys) = self.func_body_tys.get(&fid) {
                                for &ty in body_tys {
                                    tys_to_check.push((ty, sig.name_span));
                                }
                            }
                            sig.impl_id.and_then(|impl_id| {
                                let imp = &self.impls[impl_id.index()];
                                if sig.impl_type_param_count == imp.type_params.len()
                                    && sig.impl_type_param_count <= concrete_args.len()
                                    && ctx.ifaces_with_assoc_impl.contains(&imp.interface)
                                {
                                    Some((
                                        sig.impl_type_param_count,
                                        imp.target_ty,
                                        imp.interface,
                                        self.ast.decl_span(imp.decl),
                                    ))
                                } else {
                                    None
                                }
                            })
                        };
                        for (raw_ty, span) in tys_to_check {
                            if let Some(final_ty) = self.subst_and_normalize_concrete_cached(
                                raw_ty,
                                &concrete_args,
                                span,
                                &mut ctx.concrete_memo,
                            ) {
                                self.validate_ty_nominal_bounds(final_ty, span, &mut ctx);
                            }
                        }
                        if let Some((imp_tp_count, raw_target, imp_iface, imp_span)) =
                            impl_assoc_check
                        {
                            let imp_args = &concrete_args[..imp_tp_count];
                            if let Some(concrete_target) = self.subst_and_normalize_concrete_cached(
                                raw_target,
                                imp_args,
                                imp_span,
                                &mut ctx.concrete_memo,
                            ) {
                                self.validate_concrete_iface_assocs(
                                    concrete_target,
                                    imp_iface,
                                    imp_span,
                                    &mut ctx,
                                );
                            }
                        }
                    }
                    if let Some(bound_checks) = self.func_bound_checks.get(&fid).cloned() {
                        for (raw_ty, interface, span) in bound_checks {
                            let concrete_ty = if concrete_args.is_empty() {
                                Some(raw_ty)
                            } else {
                                self.subst_and_normalize_concrete_cached(
                                    raw_ty,
                                    &concrete_args,
                                    span,
                                    &mut ctx.concrete_memo,
                                )
                            };
                            if let Some(final_ty) = concrete_ty
                                && let (Some(ty), _) = self.verify_concrete_bound_proof(
                                    final_ty, interface, span, false, &mut ctx,
                                )
                            {
                                self.validate_concrete_iface_assocs(ty, interface, span, &mut ctx);
                            }
                        }
                    }

                    let edges = self.func_inst_edges.get(&fid).cloned().unwrap_or_default();
                    (fn_span, concrete_args, edges)
                }
            };
            for edge in edges {
                match edge {
                    FuncInstEdge::Direct { callee, raw_targs } => {
                        let mut sub_targs = Vec::with_capacity(raw_targs.len());
                        let mut ok = true;
                        for t in raw_targs {
                            let (sub_t, overflowed) =
                                if concrete_args.is_empty() && !self.types.contains_param(t) {
                                    (t, false)
                                } else {
                                    mink_types::subst::substitute_ty_checked(
                                        &mut self.types,
                                        t,
                                        &concrete_args,
                                        &self.impls,
                                    )
                                };
                            if overflowed
                                || !ty_is_concrete_cached(
                                    &self.types,
                                    sub_t,
                                    &mut ctx.concrete_memo,
                                )
                            {
                                ok = false;
                                break;
                            }
                            sub_targs.push(sub_t);
                        }
                        if ok {
                            try_enqueue(
                                &self.types,
                                &self.functions,
                                checked_funcs,
                                &mut visited_insts,
                                &mut inst_counts,
                                &mut depth_memo,
                                &mut queue,
                                callee,
                                sub_targs,
                            );
                        }
                    }
                    FuncInstEdge::InterfaceBound {
                        param_ty,
                        interface,
                        method_idx,
                        raw_method_targs,
                    } => {
                        let (sub_recv, overflowed) =
                            if concrete_args.is_empty() && !self.types.contains_param(param_ty) {
                                (param_ty, false)
                            } else {
                                mink_types::subst::substitute_ty_checked(
                                    &mut self.types,
                                    param_ty,
                                    &concrete_args,
                                    &self.impls,
                                )
                            };
                        let mut sub_method_targs = Vec::with_capacity(raw_method_targs.len());
                        let mut method_targs_ok = true;
                        for t in raw_method_targs {
                            let (sub_t, ov) =
                                if concrete_args.is_empty() && !self.types.contains_param(t) {
                                    (t, false)
                                } else {
                                    mink_types::subst::substitute_ty_checked(
                                        &mut self.types,
                                        t,
                                        &concrete_args,
                                        &self.impls,
                                    )
                                };
                            if ov
                                || !ty_is_concrete_cached(
                                    &self.types,
                                    sub_t,
                                    &mut ctx.concrete_memo,
                                )
                            {
                                method_targs_ok = false;
                                break;
                            }
                            sub_method_targs.push(sub_t);
                        }
                        if !overflowed
                            && method_targs_ok
                            && ty_is_concrete_cached(&self.types, sub_recv, &mut ctx.concrete_memo)
                            && let Some(iface::ImplMatch::Impl {
                                impl_id,
                                type_args: matched,
                            }) = self.find_interface_impl(sub_recv, interface, &[])
                        {
                            self.validate_concrete_iface_assocs(
                                sub_recv, interface, fn_span, &mut ctx,
                            );
                            let imp = &self.impls[impl_id.index()];
                            let fid_opt = imp.method_funcs.get(method_idx).copied();
                            let is_default = imp
                                .method_is_default
                                .get(method_idx)
                                .copied()
                                .unwrap_or(false);
                            let expected_name = self.interfaces[interface.index()]
                                .methods
                                .get(method_idx)
                                .map(|m| m.name);
                            if let (Some(callee_fid), Some(expected_name)) =
                                (fid_opt, expected_name)
                                && callee_fid.index() < self.functions.len()
                                && self.functions[callee_fid.index()].name == expected_name
                                && (is_default
                                    || self.functions[callee_fid.index()].impl_id == Some(impl_id))
                            {
                                let mut callee_args =
                                    if is_default { vec![sub_recv] } else { matched };
                                callee_args.extend(sub_method_targs);
                                if callee_args.iter().all(|&t| {
                                    ty_is_concrete_cached(&self.types, t, &mut ctx.concrete_memo)
                                }) {
                                    try_enqueue(
                                        &self.types,
                                        &self.functions,
                                        checked_funcs,
                                        &mut visited_insts,
                                        &mut inst_counts,
                                        &mut depth_memo,
                                        &mut queue,
                                        callee_fid,
                                        callee_args,
                                    );
                                }
                            }
                        }
                    }
                    FuncInstEdge::InterfaceCoercion {
                        concrete_ty,
                        interface,
                    } => {
                        let (sub_ty, overflowed) = if concrete_args.is_empty()
                            && !self.types.contains_param(concrete_ty)
                        {
                            (concrete_ty, false)
                        } else {
                            mink_types::subst::substitute_ty_checked(
                                &mut self.types,
                                concrete_ty,
                                &concrete_args,
                                &self.impls,
                            )
                        };
                        if !overflowed
                            && ty_is_concrete_cached(&self.types, sub_ty, &mut ctx.concrete_memo)
                        {
                            self.validate_concrete_iface_assocs(
                                sub_ty, interface, fn_span, &mut ctx,
                            );
                            let mut all_ifaces = vec![interface];
                            all_ifaces.extend(
                                self.interfaces[interface.index()]
                                    .all_super_interfaces
                                    .iter()
                                    .copied(),
                            );
                            for target_iface in all_ifaces {
                                if let Some(iface::ImplMatch::Impl {
                                    impl_id,
                                    type_args: matched,
                                }) = self.find_interface_impl(sub_ty, target_iface, &[])
                                {
                                    let imp = &self.impls[impl_id.index()];
                                    let method_entries: Vec<(FuncId, bool)> = imp
                                        .method_funcs
                                        .iter()
                                        .enumerate()
                                        .map(|(i, &mfid)| {
                                            (
                                                mfid,
                                                imp.method_is_default
                                                    .get(i)
                                                    .copied()
                                                    .unwrap_or(false),
                                            )
                                        })
                                        .collect();
                                    for (mfid, is_default) in method_entries {
                                        let callee_args = if is_default {
                                            vec![sub_ty]
                                        } else {
                                            matched.clone()
                                        };
                                        if callee_args.iter().all(|&t| {
                                            ty_is_concrete_cached(
                                                &self.types,
                                                t,
                                                &mut ctx.concrete_memo,
                                            )
                                        }) {
                                            try_enqueue(
                                                &self.types,
                                                &self.functions,
                                                checked_funcs,
                                                &mut visited_insts,
                                                &mut inst_counts,
                                                &mut depth_memo,
                                                &mut queue,
                                                mfid,
                                                callee_args,
                                            );
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        if self.demand_driven {
            let demanded: Vec<TyId> = self.demanded_tys.iter().copied().collect();
            for ty in demanded {
                self.validate_ty_nominal_bounds(
                    ty,
                    Span::new(mink_span::FileId(0), 0, 0),
                    &mut ctx,
                );
            }
        }
    }

    fn normalize_if_assoc(&mut self, ty: TyId, span: Span) -> Option<TyId> {
        if ty == TyId::ERROR {
            return None;
        }
        if iface::ty_contains_any_assoc(&self.types, ty) {
            let (norm, norm_ov) = self.normalize_concrete_assoc_ty(ty, span, false, false, false);
            if norm_ov || norm == TyId::ERROR {
                None
            } else {
                Some(norm)
            }
        } else {
            Some(ty)
        }
    }

    fn subst_and_normalize_concrete_cached(
        &mut self,
        raw_ty: TyId,
        args: &[TyId],
        span: Span,
        concrete_memo: &mut HashMap<TyId, bool>,
    ) -> Option<TyId> {
        let (sub_ty, overflowed) =
            mink_types::subst::substitute_ty_checked(&mut self.types, raw_ty, args, &self.impls);
        if overflowed || sub_ty == TyId::ERROR {
            return None;
        }
        if ty_is_concrete_cached(&self.types, sub_ty, concrete_memo) {
            return Some(sub_ty);
        }
        self.normalize_if_assoc(sub_ty, span)
    }

    fn validate_concrete_iface_assocs(
        &mut self,
        base_ty: TyId,
        interface: InterfaceId,
        span: Span,
        ctx: &mut NominalBoundsCtx,
    ) {
        if base_ty == TyId::ERROR
            || !ctx.ifaces_with_assoc_impl.contains(&interface)
            || ctx.visited_iface_assocs.contains(&(base_ty, interface))
            || ctx.checked_iface_roots.contains(&(base_ty, interface))
            || !ty_is_concrete_cached(&self.types, base_ty, &mut ctx.concrete_memo)
        {
            return;
        }
        self.run_bounds_dfs(
            BoundsDfsStep::EnterIface {
                ty: base_ty,
                iface: interface,
                span,
            },
            ctx,
        );
    }

    fn validate_ty_nominal_bounds(
        &mut self,
        root_ty: TyId,
        root_span: Span,
        ctx: &mut NominalBoundsCtx,
    ) {
        if root_ty == TyId::ERROR
            || ctx.visited_tys.contains(&root_ty)
            || ctx.checked_nominal_roots.contains(&root_ty)
            || !ty_is_concrete_cached(&self.types, root_ty, &mut ctx.concrete_memo)
        {
            return;
        }
        self.run_bounds_dfs(
            BoundsDfsStep::EnterTy {
                ty: root_ty,
                span: root_span,
            },
            ctx,
        );
    }

    fn run_bounds_dfs(&mut self, initial: BoundsDfsStep, ctx: &mut NominalBoundsCtx) {
        const MAX_REL_DEPTH_GROWTH: usize = 128;
        const MAX_GROWING_REENTRY: usize = 256;
        const MAX_SUBTREE_GROWING_REENTRY: usize = 512;
        const MAX_NON_GROWING_REENTRY: usize = 2048;
        const MAX_PROOF_SEARCH_DEPTH: usize = 128;

        #[derive(Clone, Copy)]
        enum OuterGrowingCycle {
            Owner(OwnerType, usize),
            Impl(ImplId, usize),
        }

        impl OuterGrowingCycle {
            #[inline]
            fn entry_frame_id(self) -> usize {
                match self {
                    Self::Owner(_, id) | Self::Impl(_, id) => id,
                }
            }
        }

        let find_outermost_growing_cycle =
            |my_entry_frame_id: usize,
             active_owners: &HashMap<OwnerType, OwnerCycleBudget>,
             active_impls: &HashMap<ImplId, ImplCycleBudget>|
             -> Option<OuterGrowingCycle> {
                let mut best: Option<OuterGrowingCycle> = None;
                for (&ow, b) in active_owners {
                    if b.entry_frame_id < my_entry_frame_id
                        && b.current_wave > 0
                        && b.current_is_growing
                        && best.is_none_or(|cur| b.entry_frame_id < cur.entry_frame_id())
                    {
                        best = Some(OuterGrowingCycle::Owner(ow, b.entry_frame_id));
                    }
                }
                for (&imp, b) in active_impls {
                    if b.entry_frame_id < my_entry_frame_id
                        && b.current_wave > 0
                        && b.current_is_growing
                        && best.is_none_or(|cur| b.entry_frame_id < cur.entry_frame_id())
                    {
                        best = Some(OuterGrowingCycle::Impl(imp, b.entry_frame_id));
                    }
                }
                best
            };

        let active_reentry_cap_id = |active_owners: &HashMap<OwnerType, OwnerCycleBudget>,
                                     active_impls: &HashMap<ImplId, ImplCycleBudget>|
         -> Option<usize> {
            let mut min_id: Option<usize> = None;
            for b in active_owners.values() {
                if b.current_wave > 0 {
                    min_id = Some(min_id.map_or(b.entry_frame_id, |m| m.min(b.entry_frame_id)));
                }
            }
            for b in active_impls.values() {
                if b.current_wave > 0 {
                    min_id = Some(min_id.map_or(b.entry_frame_id, |m| m.min(b.entry_frame_id)));
                }
            }
            min_id
        };

        let mut stack: Vec<BoundsDfsStep> = vec![initial];
        let mut frame_state: Vec<BoundsFrameState> = Vec::new();
        let mut next_frame_id: usize = 0;

        let mut active_tys: HashMap<TyId, usize> = HashMap::new();
        let mut active_ifaces: HashMap<(TyId, InterfaceId), usize> = HashMap::new();
        let mut active_owners: HashMap<OwnerType, OwnerCycleBudget> = HashMap::new();
        let mut active_impls: HashMap<ImplId, ImplCycleBudget> = HashMap::new();

        // Cycle-scoped local memoization: maps a node completed with zero outer caps to
        // `(min_outer_cycle_id, max_outer_cycle_id, any_capped)`, valid strictly while
        // `max_outer_cycle_id` remains active on `frame_state`.
        let mut local_done_tys: HashMap<TyId, (usize, usize, bool)> = HashMap::new();
        let mut local_done_ifaces: HashMap<(TyId, InterfaceId), (usize, usize, bool)> =
            HashMap::new();

        let propagate_cycle = |frames: &mut [BoundsFrameState], anc_id: usize| {
            if let Some(parent) = frames.last_mut()
                && anc_id < parent.id
            {
                parent.has_outer_cycle = true;
                parent.min_outer_cycle_id = parent.min_outer_cycle_id.min(anc_id);
                parent.max_outer_cycle_id = parent.max_outer_cycle_id.max(anc_id);
            }
        };

        let propagate_local_done =
            |frames: &mut [BoundsFrameState], min_dep: usize, max_dep: usize, was_capped: bool| {
                let grand_id = (frames.len() >= 2).then(|| frames[frames.len() - 2].id);
                if let Some(parent) = frames.last_mut() {
                    parent.any_capped |= was_capped;
                    if min_dep < parent.id {
                        parent.has_outer_cycle = true;
                        parent.min_outer_cycle_id = parent.min_outer_cycle_id.min(min_dep);
                        if max_dep < parent.id {
                            parent.max_outer_cycle_id = parent.max_outer_cycle_id.max(max_dep);
                        } else if let Some(gid) = grand_id {
                            parent.max_outer_cycle_id = parent.max_outer_cycle_id.max(gid);
                        }
                    }
                }
            };

        let propagate_exit_frame = |frames: &mut [BoundsFrameState], fs: &BoundsFrameState| {
            let grand_id = (frames.len() >= 2).then(|| frames[frames.len() - 2].id);
            if let Some(parent) = frames.last_mut() {
                parent.any_capped |= fs.any_capped;
                parent.hit_outer_cap_id = parent.hit_outer_cap_id.min(fs.hit_outer_cap_id);
                if fs.has_outer_cycle && fs.min_outer_cycle_id < parent.id {
                    parent.has_outer_cycle = true;
                    parent.min_outer_cycle_id =
                        parent.min_outer_cycle_id.min(fs.min_outer_cycle_id);
                    if fs.max_outer_cycle_id < parent.id {
                        parent.max_outer_cycle_id =
                            parent.max_outer_cycle_id.max(fs.max_outer_cycle_id);
                    } else if let Some(gid) = grand_id {
                        parent.max_outer_cycle_id = parent.max_outer_cycle_id.max(gid);
                    }
                }
            }
        };

        while let Some(step) = stack.pop() {
            match step {
                BoundsDfsStep::EnterTy { ty, span } => {
                    if ty == TyId::ERROR
                        || ctx.visited_tys.contains(&ty)
                        || !ty_is_concrete_cached(&self.types, ty, &mut ctx.concrete_memo)
                    {
                        continue;
                    }
                    if ctx.checked_nominal_roots.contains(&ty) {
                        if let Some(parent) = frame_state.last_mut() {
                            parent.any_capped = true;
                        }
                        continue;
                    }
                    if let Some(&anc_id) = active_tys.get(&ty) {
                        propagate_cycle(&mut frame_state, anc_id);
                        continue;
                    }
                    if let Some(&(min_dep, max_dep, was_capped)) = local_done_tys.get(&ty)
                        && frame_state.binary_search_by_key(&max_dep, |f| f.id).is_ok()
                    {
                        propagate_local_done(&mut frame_state, min_dep, max_dep, was_capped);
                        continue;
                    }

                    // Check true active-ancestor re-entry for generic nominal owners.
                    let active_owner_opt = match self.types.kind(ty) {
                        TyKind::Struct(sid, args) if !args.is_empty() => {
                            let ow = OwnerType::Struct(*sid);
                            ctx.owners_with_assoc.contains(&ow).then_some(ow)
                        }
                        TyKind::Enum(eid, args) if !args.is_empty() => {
                            let ow = OwnerType::Enum(*eid);
                            ctx.owners_with_assoc.contains(&ow).then_some(ow)
                        }
                        TyKind::Newtype(nid, args) if !args.is_empty() => {
                            let ow = OwnerType::Newtype(*nid);
                            ctx.owners_with_assoc.contains(&ow).then_some(ow)
                        }
                        _ => None,
                    };
                    if let Some(owner) = active_owner_opt
                        && let Some(budget) = active_owners.get_mut(&owner)
                    {
                        let entry_id = budget.entry_frame_id;
                        let next_wave = budget.current_wave.saturating_add(1);
                        if budget.queued_tys.insert(ty) {
                            budget.deferred_reentries.push_back((ty, span, next_wave));
                        }
                        propagate_cycle(&mut frame_state, entry_id);
                        continue;
                    }

                    let my_id = next_frame_id;
                    next_frame_id += 1;
                    frame_state.push(BoundsFrameState::new(my_id));
                    active_tys.insert(ty, my_id);
                    stack.push(BoundsDfsStep::ExitTy(ty));

                    match self.types.kind(ty).clone() {
                        TyKind::Ptr(a)
                        | TyKind::Slice(a)
                        | TyKind::Array(a, _)
                        | TyKind::Chan(a)
                        | TyKind::Option(a) => {
                            stack.push(BoundsDfsStep::EnterTy { ty: a, span });
                        }
                        TyKind::Map(a, b) | TyKind::Result(a, b) => {
                            stack.push(BoundsDfsStep::EnterTy { ty: b, span });
                            stack.push(BoundsDfsStep::EnterTy { ty: a, span });
                        }
                        TyKind::Tuple(elems) => {
                            for e in elems.into_iter().rev() {
                                stack.push(BoundsDfsStep::EnterTy { ty: e, span });
                            }
                        }
                        TyKind::Func { params, ret, .. } => {
                            stack.push(BoundsDfsStep::EnterTy { ty: ret, span });
                            for p in params.into_iter().rev() {
                                stack.push(BoundsDfsStep::EnterTy { ty: p, span });
                            }
                        }
                        TyKind::Struct(_, ref args)
                        | TyKind::Enum(_, ref args)
                        | TyKind::Newtype(_, ref args) => {
                            let args_owned = args.clone();
                            // Push syntactic type arguments BEFORE `ExitOwnerFrame`/`ExitOwner` so
                            // they run after `ExitOwner` finishes with a fresh `active_owners`
                            // state and with `owner_frame_id` already popped from `frame_state`.
                            for &a in args_owned.iter().rev() {
                                stack.push(BoundsDfsStep::EnterTy { ty: a, span });
                            }
                            let speculative_cap_id =
                                active_reentry_cap_id(&active_owners, &active_impls);
                            if let Some(owner) = active_owner_opt {
                                let owner_frame_id = next_frame_id;
                                next_frame_id += 1;
                                frame_state.push(BoundsFrameState::new(owner_frame_id));
                                let entry_depth =
                                    ty_depth_memo(&self.types, ty, &mut ctx.depth_memo);
                                let mut queued_tys = HashSet::new();
                                queued_tys.insert(ty);
                                active_owners.insert(
                                    owner,
                                    OwnerCycleBudget {
                                        entry_depth,
                                        entry_frame_id: owner_frame_id,
                                        current_wave: 0,
                                        current_is_growing: false,
                                        growing_reentries: 0,
                                        non_growing_reentries: 0,
                                        subtree_growing_reentries: 0,
                                        queued_tys,
                                        deferred_reentries: VecDeque::new(),
                                    },
                                );
                                stack.push(BoundsDfsStep::ExitOwnerFrame);
                                stack.push(BoundsDfsStep::ExitOwner(owner));
                                let hit_spec_cap = self.push_nominal_expansion(
                                    ty,
                                    &args_owned,
                                    span,
                                    true,
                                    speculative_cap_id.is_some(),
                                    ctx,
                                    &mut stack,
                                );
                                if hit_spec_cap
                                    && let Some(cap_id) = speculative_cap_id
                                    && let Some(cur) = frame_state.last_mut()
                                {
                                    cur.any_capped = true;
                                    cur.hit_outer_cap_id = cur.hit_outer_cap_id.min(cap_id);
                                }
                            } else if !args_owned.is_empty() {
                                let hit_spec_cap = self.push_nominal_expansion(
                                    ty,
                                    &args_owned,
                                    span,
                                    false,
                                    speculative_cap_id.is_some(),
                                    ctx,
                                    &mut stack,
                                );
                                if hit_spec_cap
                                    && let Some(cap_id) = speculative_cap_id
                                    && let Some(cur) = frame_state.last_mut()
                                {
                                    cur.any_capped = true;
                                    cur.hit_outer_cap_id = cur.hit_outer_cap_id.min(cap_id);
                                }
                            }
                        }
                        _ => {}
                    }
                }
                BoundsDfsStep::ExitOwner(owner) => {
                    let mut next_to_expand: Option<(TyId, Span)> = None;
                    let mut capped_entry_id: Option<usize> = None;
                    let mut charged_outer_subtree = false;
                    let outer_growing = active_owners.get(&owner).and_then(|b| {
                        find_outermost_growing_cycle(
                            b.entry_frame_id,
                            &active_owners,
                            &active_impls,
                        )
                    });
                    let mut outer_subtree_used = match outer_growing {
                        Some(OuterGrowingCycle::Owner(ow, _)) => {
                            active_owners[&ow].subtree_growing_reentries
                        }
                        Some(OuterGrowingCycle::Impl(imp, _)) => {
                            active_impls[&imp].subtree_growing_reentries
                        }
                        None => 0,
                    };
                    if let Some(budget) = active_owners.get_mut(&owner) {
                        while let Some((next_ty, next_span, next_wave)) =
                            budget.deferred_reentries.pop_front()
                        {
                            if next_ty == TyId::ERROR
                                || ctx.visited_tys.contains(&next_ty)
                                || !ty_is_concrete_cached(
                                    &self.types,
                                    next_ty,
                                    &mut ctx.concrete_memo,
                                )
                            {
                                continue;
                            }
                            if ctx.checked_nominal_roots.contains(&next_ty) {
                                if let Some(cur) = frame_state.last_mut() {
                                    cur.any_capped = true;
                                }
                                continue;
                            }
                            let cur_depth =
                                ty_depth_memo(&self.types, next_ty, &mut ctx.depth_memo);
                            let is_growing = cur_depth > budget.entry_depth;
                            let mut cap_id_for_item: Option<usize> = None;
                            let allowed = if is_growing {
                                if let Some(og) = outer_growing
                                    && outer_subtree_used >= MAX_SUBTREE_GROWING_REENTRY
                                {
                                    cap_id_for_item = Some(og.entry_frame_id());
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
                                    cap_id_for_item = Some(budget.entry_frame_id);
                                    false
                                }
                            } else if budget.non_growing_reentries < MAX_NON_GROWING_REENTRY {
                                budget.non_growing_reentries += 1;
                                budget.current_wave = next_wave;
                                budget.current_is_growing = false;
                                true
                            } else {
                                cap_id_for_item = Some(budget.entry_frame_id);
                                false
                            };
                            if allowed {
                                next_to_expand = Some((next_ty, next_span));
                                break;
                            }
                            if let Some(cid) = cap_id_for_item {
                                capped_entry_id =
                                    Some(capped_entry_id.map_or(cid, |prev| prev.min(cid)));
                            }
                            let growing_exhausted = budget.growing_reentries >= MAX_GROWING_REENTRY
                                || (outer_growing.is_some()
                                    && outer_subtree_used >= MAX_SUBTREE_GROWING_REENTRY);
                            if growing_exhausted
                                && budget.non_growing_reentries >= MAX_NON_GROWING_REENTRY
                            {
                                if !budget.deferred_reentries.is_empty()
                                    && let Some(og) = outer_growing
                                    && outer_subtree_used >= MAX_SUBTREE_GROWING_REENTRY
                                    && budget.growing_reentries < MAX_GROWING_REENTRY
                                {
                                    let cid = og.entry_frame_id();
                                    capped_entry_id =
                                        Some(capped_entry_id.map_or(cid, |prev| prev.min(cid)));
                                }
                                budget.deferred_reentries.clear();
                                break;
                            }
                        }
                    }
                    if charged_outer_subtree {
                        match outer_growing {
                            Some(OuterGrowingCycle::Owner(ow, _)) => {
                                if let Some(ob) = active_owners.get_mut(&ow) {
                                    ob.subtree_growing_reentries += 1;
                                }
                            }
                            Some(OuterGrowingCycle::Impl(imp, _)) => {
                                if let Some(ob) = active_impls.get_mut(&imp) {
                                    ob.subtree_growing_reentries += 1;
                                }
                            }
                            None => {}
                        }
                    }
                    if let Some(entry_id) = capped_entry_id
                        && let Some(cur) = frame_state.last_mut()
                    {
                        cur.any_capped = true;
                        cur.hit_outer_cap_id = cur.hit_outer_cap_id.min(entry_id);
                    }
                    if let Some((next_ty, next_span)) = next_to_expand {
                        let speculative_cap_id =
                            active_reentry_cap_id(&active_owners, &active_impls);
                        stack.push(BoundsDfsStep::ExitOwner(owner));
                        let args_owned = match self.types.kind(next_ty) {
                            TyKind::Struct(_, args)
                            | TyKind::Enum(_, args)
                            | TyKind::Newtype(_, args) => args.clone(),
                            _ => Vec::new(),
                        };
                        for &a in args_owned.iter().rev() {
                            stack.push(BoundsDfsStep::EnterTy {
                                ty: a,
                                span: next_span,
                            });
                        }
                        let hit_spec_cap = self.push_nominal_expansion(
                            next_ty,
                            &args_owned,
                            next_span,
                            true,
                            speculative_cap_id.is_some(),
                            ctx,
                            &mut stack,
                        );
                        if hit_spec_cap
                            && let Some(cap_id) = speculative_cap_id
                            && let Some(cur) = frame_state.last_mut()
                        {
                            cur.any_capped = true;
                            cur.hit_outer_cap_id = cur.hit_outer_cap_id.min(cap_id);
                        }
                    } else {
                        active_owners.remove(&owner);
                    }
                }
                BoundsDfsStep::ExitOwnerFrame => {
                    if let Some(fs) = frame_state.pop() {
                        propagate_exit_frame(&mut frame_state, &fs);
                    }
                }
                BoundsDfsStep::ExitTy(ty) => {
                    active_tys.remove(&ty);
                    let Some(fs) = frame_state.pop() else {
                        continue;
                    };
                    let self_contained_cycles =
                        !fs.has_outer_cycle || fs.min_outer_cycle_id >= fs.id;
                    let no_outer_cap = fs.hit_outer_cap_id >= fs.id;
                    if self_contained_cycles && no_outer_cap {
                        if !fs.any_capped {
                            ctx.visited_tys.insert(ty);
                        } else {
                            ctx.checked_nominal_roots.insert(ty);
                        }
                        local_done_tys.remove(&ty);
                    } else if no_outer_cap && fs.has_outer_cycle {
                        local_done_tys.insert(
                            ty,
                            (fs.min_outer_cycle_id, fs.max_outer_cycle_id, fs.any_capped),
                        );
                    }
                    propagate_exit_frame(&mut frame_state, &fs);
                }
                BoundsDfsStep::EnterIface {
                    ty: cur_ty,
                    iface: target_iface,
                    span,
                } => {
                    if cur_ty == TyId::ERROR
                        || !ctx.ifaces_with_assoc_impl.contains(&target_iface)
                        || ctx.visited_iface_assocs.contains(&(cur_ty, target_iface))
                        || !ty_is_concrete_cached(&self.types, cur_ty, &mut ctx.concrete_memo)
                    {
                        continue;
                    }
                    if ctx.checked_iface_roots.contains(&(cur_ty, target_iface)) {
                        if let Some(parent) = frame_state.last_mut() {
                            parent.any_capped = true;
                        }
                        continue;
                    }
                    if let Some(&anc_id) = active_ifaces.get(&(cur_ty, target_iface)) {
                        propagate_cycle(&mut frame_state, anc_id);
                        continue;
                    }
                    if let Some(&(min_dep, max_dep, was_capped)) =
                        local_done_ifaces.get(&(cur_ty, target_iface))
                        && frame_state.binary_search_by_key(&max_dep, |f| f.id).is_ok()
                    {
                        propagate_local_done(&mut frame_state, min_dep, max_dep, was_capped);
                        continue;
                    }

                    let my_id = next_frame_id;
                    next_frame_id += 1;
                    frame_state.push(BoundsFrameState::new(my_id));
                    active_ifaces.insert((cur_ty, target_iface), my_id);
                    stack.push(BoundsDfsStep::ExitIface(cur_ty, target_iface));

                    let supers: Vec<InterfaceId> = self.interfaces[target_iface.index()]
                        .all_super_interfaces
                        .iter()
                        .copied()
                        .filter(|sup| ctx.ifaces_with_assoc_impl.contains(sup))
                        .collect();
                    for sup in supers.into_iter().rev() {
                        stack.push(BoundsDfsStep::EnterIface {
                            ty: cur_ty,
                            iface: sup,
                            span,
                        });
                    }

                    let mut proof_impls: Vec<(ImplId, Vec<TyId>)> = Vec::new();
                    let _ = self.collect_interface_impl_proof_with_args_bounded(
                        cur_ty,
                        target_iface,
                        &[],
                        MAX_PROOF_SEARCH_DEPTH,
                        &mut proof_impls,
                    );
                    for (imp_id, matched_args) in proof_impls.into_iter().rev() {
                        let imp_iface = self.impls[imp_id.index()].interface;
                        if !ctx.ifaces_with_assoc_impl.contains(&imp_iface) {
                            continue;
                        }
                        let has_assocs = !self.impls[imp_id.index()].assoc_types.is_empty();
                        let has_supers = self.interfaces[imp_iface.index()]
                            .all_super_interfaces
                            .iter()
                            .any(|sup| ctx.ifaces_with_assoc_impl.contains(sup));
                        let has_proofs = self
                            .impl_assoc_bound_proofs
                            .get(&imp_id)
                            .is_some_and(|ps| !ps.is_empty());
                        if has_assocs || has_supers || has_proofs {
                            stack.push(BoundsDfsStep::EnterImpl {
                                imp_id,
                                cur_ty,
                                matched_args,
                                span,
                            });
                        }
                    }
                }
                BoundsDfsStep::ExitIface(cur_ty, target_iface) => {
                    active_ifaces.remove(&(cur_ty, target_iface));
                    let Some(fs) = frame_state.pop() else {
                        continue;
                    };
                    let self_contained_cycles =
                        !fs.has_outer_cycle || fs.min_outer_cycle_id >= fs.id;
                    let no_outer_cap = fs.hit_outer_cap_id >= fs.id;
                    if self_contained_cycles && no_outer_cap {
                        if !fs.any_capped {
                            ctx.visited_iface_assocs.insert((cur_ty, target_iface));
                        } else {
                            ctx.checked_iface_roots.insert((cur_ty, target_iface));
                        }
                        local_done_ifaces.remove(&(cur_ty, target_iface));
                    } else if no_outer_cap && fs.has_outer_cycle {
                        local_done_ifaces.insert(
                            (cur_ty, target_iface),
                            (fs.min_outer_cycle_id, fs.max_outer_cycle_id, fs.any_capped),
                        );
                    }
                    propagate_exit_frame(&mut frame_state, &fs);
                }
                BoundsDfsStep::EnterImpl {
                    imp_id,
                    cur_ty,
                    matched_args,
                    span,
                } => {
                    let raw_target = self.impls[imp_id.index()].target_ty;
                    let concrete_target = if matched_args.is_empty() {
                        raw_target
                    } else {
                        self.subst_and_normalize_concrete_cached(
                            raw_target,
                            &matched_args,
                            span,
                            &mut ctx.concrete_memo,
                        )
                        .unwrap_or(cur_ty)
                    };
                    if let Some(budget) = active_impls.get_mut(&imp_id) {
                        let entry_id = budget.entry_frame_id;
                        let next_wave = budget.current_wave.saturating_add(1);
                        if budget.queued_args.insert(matched_args.clone()) {
                            budget.deferred_reentries.push_back((
                                concrete_target,
                                matched_args,
                                span,
                                next_wave,
                            ));
                        }
                        propagate_cycle(&mut frame_state, entry_id);
                        continue;
                    }

                    let speculative_cap_id = active_reentry_cap_id(&active_owners, &active_impls);
                    let my_id = next_frame_id;
                    next_frame_id += 1;
                    frame_state.push(BoundsFrameState::new(my_id));
                    let entry_depth =
                        ty_depth_memo(&self.types, concrete_target, &mut ctx.depth_memo);
                    let mut queued_args = HashSet::new();
                    queued_args.insert(matched_args.clone());
                    active_impls.insert(
                        imp_id,
                        ImplCycleBudget {
                            entry_depth,
                            entry_frame_id: my_id,
                            current_wave: 0,
                            current_is_growing: false,
                            growing_reentries: 0,
                            non_growing_reentries: 0,
                            subtree_growing_reentries: 0,
                            queued_args,
                            deferred_reentries: VecDeque::new(),
                        },
                    );
                    stack.push(BoundsDfsStep::ExitImplFrame);
                    stack.push(BoundsDfsStep::ExitImpl(imp_id));
                    let hit_spec_cap = self.push_impl_expansion(
                        imp_id,
                        concrete_target,
                        &matched_args,
                        span,
                        speculative_cap_id.is_some(),
                        ctx,
                        &mut stack,
                    );
                    if hit_spec_cap
                        && let Some(cap_id) = speculative_cap_id
                        && let Some(cur) = frame_state.last_mut()
                    {
                        cur.any_capped = true;
                        cur.hit_outer_cap_id = cur.hit_outer_cap_id.min(cap_id);
                    }
                }
                BoundsDfsStep::ExitImpl(imp_id) => {
                    let mut next_to_expand: Option<(TyId, Vec<TyId>, Span)> = None;
                    let mut capped_entry_id: Option<usize> = None;
                    let mut charged_outer_subtree = false;
                    let outer_growing = active_impls.get(&imp_id).and_then(|b| {
                        find_outermost_growing_cycle(
                            b.entry_frame_id,
                            &active_owners,
                            &active_impls,
                        )
                    });
                    let mut outer_subtree_used = match outer_growing {
                        Some(OuterGrowingCycle::Owner(ow, _)) => {
                            active_owners[&ow].subtree_growing_reentries
                        }
                        Some(OuterGrowingCycle::Impl(imp, _)) => {
                            active_impls[&imp].subtree_growing_reentries
                        }
                        None => 0,
                    };
                    if let Some(budget) = active_impls.get_mut(&imp_id) {
                        while let Some((next_target, next_args, next_span, next_wave)) =
                            budget.deferred_reentries.pop_front()
                        {
                            let cur_depth =
                                ty_depth_memo(&self.types, next_target, &mut ctx.depth_memo);
                            let is_growing = cur_depth > budget.entry_depth;
                            let mut cap_id_for_item: Option<usize> = None;
                            let allowed = if is_growing {
                                if let Some(og) = outer_growing
                                    && outer_subtree_used >= MAX_SUBTREE_GROWING_REENTRY
                                {
                                    cap_id_for_item = Some(og.entry_frame_id());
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
                                    cap_id_for_item = Some(budget.entry_frame_id);
                                    false
                                }
                            } else if budget.non_growing_reentries < MAX_NON_GROWING_REENTRY {
                                budget.non_growing_reentries += 1;
                                budget.current_wave = next_wave;
                                budget.current_is_growing = false;
                                true
                            } else {
                                cap_id_for_item = Some(budget.entry_frame_id);
                                false
                            };
                            if allowed {
                                next_to_expand = Some((next_target, next_args, next_span));
                                break;
                            }
                            if let Some(cid) = cap_id_for_item {
                                capped_entry_id =
                                    Some(capped_entry_id.map_or(cid, |prev| prev.min(cid)));
                            }
                            let growing_exhausted = budget.growing_reentries >= MAX_GROWING_REENTRY
                                || (outer_growing.is_some()
                                    && outer_subtree_used >= MAX_SUBTREE_GROWING_REENTRY);
                            if growing_exhausted
                                && budget.non_growing_reentries >= MAX_NON_GROWING_REENTRY
                            {
                                if !budget.deferred_reentries.is_empty()
                                    && let Some(og) = outer_growing
                                    && outer_subtree_used >= MAX_SUBTREE_GROWING_REENTRY
                                    && budget.growing_reentries < MAX_GROWING_REENTRY
                                {
                                    let cid = og.entry_frame_id();
                                    capped_entry_id =
                                        Some(capped_entry_id.map_or(cid, |prev| prev.min(cid)));
                                }
                                budget.deferred_reentries.clear();
                                break;
                            }
                        }
                    }
                    if charged_outer_subtree {
                        match outer_growing {
                            Some(OuterGrowingCycle::Owner(ow, _)) => {
                                if let Some(ob) = active_owners.get_mut(&ow) {
                                    ob.subtree_growing_reentries += 1;
                                }
                            }
                            Some(OuterGrowingCycle::Impl(imp, _)) => {
                                if let Some(ob) = active_impls.get_mut(&imp) {
                                    ob.subtree_growing_reentries += 1;
                                }
                            }
                            None => {}
                        }
                    }
                    if let Some(entry_id) = capped_entry_id
                        && let Some(cur) = frame_state.last_mut()
                    {
                        cur.any_capped = true;
                        cur.hit_outer_cap_id = cur.hit_outer_cap_id.min(entry_id);
                    }
                    if let Some((next_target, next_args, next_span)) = next_to_expand {
                        let speculative_cap_id =
                            active_reentry_cap_id(&active_owners, &active_impls);
                        stack.push(BoundsDfsStep::ExitImpl(imp_id));
                        let hit_spec_cap = self.push_impl_expansion(
                            imp_id,
                            next_target,
                            &next_args,
                            next_span,
                            speculative_cap_id.is_some(),
                            ctx,
                            &mut stack,
                        );
                        if hit_spec_cap
                            && let Some(cap_id) = speculative_cap_id
                            && let Some(cur) = frame_state.last_mut()
                        {
                            cur.any_capped = true;
                            cur.hit_outer_cap_id = cur.hit_outer_cap_id.min(cap_id);
                        }
                    } else {
                        active_impls.remove(&imp_id);
                    }
                }
                BoundsDfsStep::ExitImplFrame => {
                    if let Some(fs) = frame_state.pop() {
                        propagate_exit_frame(&mut frame_state, &fs);
                    }
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn push_nominal_expansion(
        &mut self,
        ty: TyId,
        args: &[TyId],
        span: Span,
        expand_body: bool,
        is_reentry: bool,
        ctx: &mut NominalBoundsCtx,
        stack: &mut Vec<BoundsDfsStep>,
    ) -> bool {
        let (owner, tparams) = match *self.types.kind(ty) {
            TyKind::Struct(sid, _) => (
                OwnerType::Struct(sid),
                self.structs[sid.index()].type_params.clone(),
            ),
            TyKind::Enum(eid, _) => (
                OwnerType::Enum(eid),
                self.enums[eid.index()].type_params.clone(),
            ),
            TyKind::Newtype(nid, _) => (
                OwnerType::Newtype(nid),
                self.newtypes[nid.index()].type_params.clone(),
            ),
            _ => return false,
        };
        let mut bound_ifaces: Vec<(TyId, InterfaceId)> = Vec::new();
        let (bounds_ok, mut hit_speculative_cap) = self.check_concrete_nominal_args_into(
            &tparams,
            args,
            span,
            is_reentry,
            ctx,
            &mut bound_ifaces,
        );
        if bounds_ok && expand_body {
            if let Some(owner_proofs) = self.owner_bound_proofs.get(&owner).cloned() {
                for (raw_base, dep_iface, dep_span) in owner_proofs.into_iter().rev() {
                    if let Some(concrete_base) = self.subst_and_normalize_concrete_cached(
                        raw_base,
                        args,
                        dep_span,
                        &mut ctx.concrete_memo,
                    ) {
                        let (verified, spec_cap) = self.verify_concrete_bound_proof(
                            concrete_base,
                            dep_iface,
                            dep_span,
                            is_reentry,
                            ctx,
                        );
                        hit_speculative_cap |= spec_cap;
                        if let Some(cb) = verified
                            && ctx.ifaces_with_assoc_impl.contains(&dep_iface)
                        {
                            stack.push(BoundsDfsStep::EnterIface {
                                ty: cb,
                                iface: dep_iface,
                                span: dep_span,
                            });
                        }
                    }
                }
            }
            let raw_fields: Vec<TyId> = match owner {
                OwnerType::Struct(sid) => self.structs[sid.index()]
                    .fields
                    .iter()
                    .map(|f| f.ty)
                    .collect(),
                OwnerType::Enum(eid) => self.enums[eid.index()]
                    .variants
                    .iter()
                    .flat_map(|v| v.fields.iter().copied())
                    .collect(),
                OwnerType::Newtype(nid) => vec![self.newtypes[nid.index()].underlying],
            };
            for raw_fty in raw_fields.into_iter().rev() {
                if let Some(final_fty) = self.subst_and_normalize_concrete_cached(
                    raw_fty,
                    args,
                    span,
                    &mut ctx.concrete_memo,
                ) {
                    stack.push(BoundsDfsStep::EnterTy {
                        ty: final_fty,
                        span,
                    });
                }
            }
        }
        for (arg_ty, bound_iid) in bound_ifaces.into_iter().rev() {
            stack.push(BoundsDfsStep::EnterIface {
                ty: arg_ty,
                iface: bound_iid,
                span,
            });
        }
        hit_speculative_cap
    }

    #[allow(clippy::too_many_arguments)]
    fn push_impl_expansion(
        &mut self,
        imp_id: ImplId,
        concrete_target: TyId,
        matched_args: &[TyId],
        span: Span,
        is_reentry: bool,
        ctx: &mut NominalBoundsCtx,
        stack: &mut Vec<BoundsDfsStep>,
    ) -> bool {
        let mut hit_speculative_cap = false;
        let imp_iface = self.impls[imp_id.index()].interface;
        let supers: Vec<InterfaceId> = self.interfaces[imp_iface.index()]
            .all_super_interfaces
            .iter()
            .copied()
            .filter(|sup| ctx.ifaces_with_assoc_impl.contains(sup))
            .collect();
        for sup in supers.into_iter().rev() {
            stack.push(BoundsDfsStep::EnterIface {
                ty: concrete_target,
                iface: sup,
                span,
            });
        }
        if let Some(impl_proofs) = self.impl_assoc_bound_proofs.get(&imp_id).cloned() {
            for (raw_base, dep_iface, dep_span) in impl_proofs.into_iter().rev() {
                let concrete_base = if matched_args.is_empty() {
                    self.normalize_if_assoc(raw_base, dep_span)
                } else {
                    self.subst_and_normalize_concrete_cached(
                        raw_base,
                        matched_args,
                        dep_span,
                        &mut ctx.concrete_memo,
                    )
                };
                if let Some(cb) = concrete_base {
                    let (verified, spec_cap) =
                        self.verify_concrete_bound_proof(cb, dep_iface, dep_span, is_reentry, ctx);
                    hit_speculative_cap |= spec_cap;
                    if let Some(vcb) = verified
                        && ctx.ifaces_with_assoc_impl.contains(&dep_iface)
                    {
                        stack.push(BoundsDfsStep::EnterIface {
                            ty: vcb,
                            iface: dep_iface,
                            span: dep_span,
                        });
                    }
                }
            }
        }
        let raw_assocs: Vec<TyId> = self.impls[imp_id.index()]
            .assoc_types
            .values()
            .copied()
            .collect();
        for raw_aty in raw_assocs.into_iter().rev() {
            let final_aty = if matched_args.is_empty() {
                self.normalize_if_assoc(raw_aty, span)
            } else {
                self.subst_and_normalize_concrete_cached(
                    raw_aty,
                    matched_args,
                    span,
                    &mut ctx.concrete_memo,
                )
            };
            if let Some(aty) = final_aty {
                stack.push(BoundsDfsStep::EnterTy { ty: aty, span });
            }
        }
        hit_speculative_cap
    }

    fn verify_concrete_bound_proof(
        &mut self,
        raw_base: TyId,
        iface: InterfaceId,
        span: Span,
        is_reentry: bool,
        ctx: &mut NominalBoundsCtx,
    ) -> (Option<TyId>, bool) {
        let Some(ty) = self.normalize_if_assoc(raw_base, span) else {
            return (None, false);
        };
        if ty == TyId::ERROR || !ty_is_concrete_cached(&self.types, ty, &mut ctx.concrete_memo) {
            return (None, false);
        }
        if !ctx.verified_bounds.contains(&(ty, iface)) {
            let (found, depth_exceeded) =
                self.find_interface_impl_with_depth_flag(ty, iface, &[], None);
            if found.is_none() {
                if depth_exceeded && is_reentry {
                    return (None, true);
                }
                if ctx.reported.insert((ty, iface)) {
                    let ts = self.ty_name(ty);
                    let is_s = self.interner.resolve(self.interfaces[iface.index()].name);
                    let label = if depth_exceeded {
                        format!("interface bound `{is_s}` proof exceeded recursion limit")
                    } else {
                        format!("required by interface bound `{is_s}`")
                    };
                    self.diagnostics.push(
                        Diagnostic::error(format!("type `{ts}` does not implement `{is_s}`"))
                            .with_code("E0256")
                            .with_label(span, label),
                    );
                }
                return (None, false);
            }
            ctx.verified_bounds.insert((ty, iface));
        }
        (Some(ty), false)
    }

    fn check_concrete_nominal_args_into(
        &mut self,
        tparams: &[TypeParamDef],
        args: &[TyId],
        span: Span,
        is_reentry: bool,
        ctx: &mut NominalBoundsCtx,
        out_ifaces: &mut Vec<(TyId, InterfaceId)>,
    ) -> (bool, bool) {
        let mut all_ok = true;
        let mut hit_speculative_cap = false;
        for (tp, &arg_ty) in tparams.iter().zip(args) {
            if arg_ty == TyId::ERROR
                || !ty_is_concrete_cached(&self.types, arg_ty, &mut ctx.concrete_memo)
            {
                continue;
            }
            for &bound_iid in &tp.bounds {
                if ctx.verified_bounds.contains(&(arg_ty, bound_iid)) {
                    if ctx.ifaces_with_assoc_impl.contains(&bound_iid) {
                        out_ifaces.push((arg_ty, bound_iid));
                    }
                    continue;
                }
                let (found, depth_exceeded) =
                    self.find_interface_impl_with_depth_flag(arg_ty, bound_iid, &[], None);
                if found.is_none() {
                    all_ok = false;
                    if depth_exceeded && is_reentry {
                        hit_speculative_cap = true;
                        continue;
                    }
                    if ctx.reported.insert((arg_ty, bound_iid)) {
                        let ts = self.ty_name(arg_ty);
                        let is_s = self
                            .interner
                            .resolve(self.interfaces[bound_iid.index()].name);
                        let label = if depth_exceeded {
                            format!("interface bound `{is_s}` proof exceeded recursion limit")
                        } else {
                            format!("required by interface bound `{is_s}`")
                        };
                        self.diagnostics.push(
                            Diagnostic::error(format!("type `{ts}` does not implement `{is_s}`"))
                                .with_code("E0256")
                                .with_label(span, label),
                        );
                    }
                } else {
                    ctx.verified_bounds.insert((arg_ty, bound_iid));
                    if ctx.ifaces_with_assoc_impl.contains(&bound_iid) {
                        out_ifaces.push((arg_ty, bound_iid));
                    }
                }
            }
        }
        (all_ok, hit_speculative_cap)
    }

    fn emit_layout_overflow_diag(
        &mut self,
        ty: TyId,
        span: Span,
        size_overflowed: bool,
        gc_bitmap_truncated: bool,
        layout_aborted: bool,
    ) {
        let ts = self.ty_name(ty);
        let is_array = matches!(self.types.kind(ty), TyKind::Array(_, _));
        if size_overflowed {
            let (msg, label) = if is_array {
                (
                    format!(
                        "array type `{ts}` exceeds maximum supported size ({} bytes)",
                        i32::MAX
                    ),
                    "array byte size overflow",
                )
            } else {
                (
                    format!(
                        "type `{ts}` exceeds maximum supported size ({} bytes)",
                        i32::MAX
                    ),
                    "type byte size overflow",
                )
            };
            self.diagnostics.push(
                Diagnostic::error(msg)
                    .with_code("E0403")
                    .with_label(span, label),
            );
        } else if gc_bitmap_truncated {
            let msg = if is_array {
                format!(
                    "pointer-bearing array type `{ts}` exceeds maximum GC-traceable size ({} bytes)",
                    mink_types::MAX_GC_TRACEABLE_BYTES
                )
            } else {
                format!(
                    "pointer-bearing type `{ts}` exceeds maximum GC-traceable size ({} bytes)",
                    mink_types::MAX_GC_TRACEABLE_BYTES
                )
            };
            self.diagnostics.push(
                Diagnostic::error(msg)
                    .with_code("E0403")
                    .with_label(span, "exceeds maximum GC bitmap coverage"),
            );
        } else if layout_aborted {
            self.diagnostics.push(
                Diagnostic::error(format!(
                    "type `{ts}` exceeds maximum layout recursion depth"
                ))
                .with_code("E0403")
                .with_label(span, "layout recursion limit exceeded"),
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn check_single_type_layout(
        &mut self,
        ty: TyId,
        span: Span,
        layout_cache: &mut mink_types::LayoutCache,
        concrete_memo: &mut HashMap<TyId, bool>,
        seen: &mut HashSet<(TyId, Span)>,
        reported_bad_tys: &mut HashSet<TyId>,
    ) -> bool {
        if !ty_is_concrete_cached(&self.types, ty, concrete_memo) || !seen.insert((ty, span)) {
            return false;
        }
        let layout = mink_types::layout_of_cached(
            ty,
            &mut self.types,
            &self.structs,
            &self.enums,
            &self.newtypes,
            &self.impls,
            layout_cache,
        );
        if layout.size_overflowed || layout.gc_bitmap_truncated {
            self.emit_layout_overflow_diag(
                ty,
                span,
                layout.size_overflowed,
                layout.gc_bitmap_truncated,
                false,
            );
            reported_bad_tys.insert(ty);
            true
        } else if layout.layout_aborted {
            if !self.diagnostics.has_errors() {
                if layout.assoc_overflowed {
                    let ts = self.ty_name(ty);
                    self.diagnostics.push(
                        Diagnostic::error(format!(
                            "associated type exceeded substitution limit in type `{ts}`"
                        ))
                        .with_code("E0257")
                        .with_label(span, "cyclic or excessively deep associated type"),
                    );
                } else {
                    self.emit_layout_overflow_diag(ty, span, false, false, true);
                }
            }
            reported_bad_tys.insert(ty);
            true
        } else {
            false
        }
    }

    fn validate_layouts(&mut self) {
        let mut layout_cache = mink_types::LayoutCache::new();
        let mut concrete_memo: HashMap<TyId, bool> = HashMap::new();
        let mut seen: HashSet<(TyId, Span)> = HashSet::new();
        let mut reported_bad_tys: HashSet<TyId> = HashSet::new();
        let mut inner_scan_roots: Vec<(TyId, Span)> = Vec::new();

        // 1. Validate collected array type checks first (preserving exact order & wording).
        let checks = std::mem::take(&mut self.array_type_checks);
        for ArrayTypeCheck {
            item_key,
            ty: arr_ty,
            span,
            ..
        } in checks
        {
            if self.demand_driven
                && let Some(key) = item_key
                && !self.demanded_items.contains(&key)
            {
                continue;
            }
            if !ty_is_concrete_cached(&self.types, arr_ty, &mut concrete_memo) {
                continue;
            }
            let elem_if_zero = match *self.types.kind(arr_ty) {
                TyKind::Array(elem_ty, 0) => Some(elem_ty),
                TyKind::Array(_, _) => None,
                _ => continue,
            };
            let failed = self.check_single_type_layout(
                arr_ty,
                span,
                &mut layout_cache,
                &mut concrete_memo,
                &mut seen,
                &mut reported_bad_tys,
            );
            if !failed && let Some(elem_ty) = elem_if_zero {
                inner_scan_roots.push((elem_ty, span));
            }
        }

        // 2. Validate concrete nominal structs.
        let struct_count = self.structs.len();
        for idx in 0..struct_count {
            let sid = StructId(idx as u32);
            if !self.structs[idx].type_params.is_empty() {
                continue;
            }
            if self.demand_driven && !self.demanded_items.contains(&MacroItemKey::Struct(sid)) {
                continue;
            }
            let name_span = self.structs[idx].name_span;
            let field_info: Vec<(TyId, Span)> = self.structs[idx]
                .fields
                .iter()
                .map(|f| (f.ty, f.name_span))
                .collect();
            let sty = self.types.struct_ty(sid, Vec::new());
            if field_info
                .iter()
                .any(|(fty, _)| reported_bad_tys.contains(fty))
            {
                reported_bad_tys.insert(sty);
                continue;
            }
            let failed = self.check_single_type_layout(
                sty,
                name_span,
                &mut layout_cache,
                &mut concrete_memo,
                &mut seen,
                &mut reported_bad_tys,
            );
            if !failed {
                for (fty, fspan) in field_info {
                    inner_scan_roots.push((fty, fspan));
                }
            }
        }

        // 3. Validate concrete nominal enums.
        let enum_count = self.enums.len();
        for idx in 0..enum_count {
            let eid = EnumId(idx as u32);
            if !self.enums[idx].type_params.is_empty() {
                continue;
            }
            if self.demand_driven && !self.demanded_items.contains(&MacroItemKey::Enum(eid)) {
                continue;
            }
            let name_span = self.enums[idx].name_span;
            let variant_info: Vec<(TyId, Span)> = self.enums[idx]
                .variants
                .iter()
                .flat_map(|v| v.fields.iter().map(move |&fty| (fty, v.name_span)))
                .collect();
            let ety = self.types.enum_ty(eid, Vec::new());
            if variant_info
                .iter()
                .any(|(fty, _)| reported_bad_tys.contains(fty))
            {
                reported_bad_tys.insert(ety);
                continue;
            }
            let failed = self.check_single_type_layout(
                ety,
                name_span,
                &mut layout_cache,
                &mut concrete_memo,
                &mut seen,
                &mut reported_bad_tys,
            );
            if !failed {
                for (fty, vspan) in variant_info {
                    inner_scan_roots.push((fty, vspan));
                }
            }
        }

        // 4. Validate concrete nominal newtypes.
        let newtype_count = self.newtypes.len();
        for idx in 0..newtype_count {
            let nid = NewtypeId(idx as u32);
            if !self.newtypes[idx].type_params.is_empty() {
                continue;
            }
            if self.demand_driven && !self.demanded_items.contains(&MacroItemKey::Newtype(nid)) {
                continue;
            }
            let name_span = self.newtypes[idx].name_span;
            let underlying = self.newtypes[idx].underlying;
            let underlying_span = self.newtypes[idx].underlying_span;
            let nty = self.types.newtype_ty(nid, Vec::new());
            if reported_bad_tys.contains(&underlying) {
                reported_bad_tys.insert(nty);
                continue;
            }
            let failed = self.check_single_type_layout(
                nty,
                name_span,
                &mut layout_cache,
                &mut concrete_memo,
                &mut seen,
                &mut reported_bad_tys,
            );
            if !failed {
                inner_scan_roots.push((underlying, underlying_span));
            }
        }

        // 5. Validate concrete resolved type aliases (catching unused `type Bad = Wrap[int]`,
        //    `type Bad = BigN[string]`, `type Bad = (string, [524320]string)`, etc.).
        let alias_count = self.type_aliases.len();
        for idx in 0..alias_count {
            let aid = TypeAliasId(idx as u32);
            if !self.type_aliases[idx].type_params.is_empty() {
                continue;
            }
            if self.demand_driven && !self.demanded_items.contains(&MacroItemKey::TypeAlias(aid)) {
                continue;
            }
            let target = self.type_aliases[idx].target;
            let target_span = self.type_aliases[idx].target_span;
            if reported_bad_tys.contains(&target) {
                continue;
            }
            let failed = self.check_single_type_layout(
                target,
                target_span,
                &mut layout_cache,
                &mut concrete_memo,
                &mut seen,
                &mut reported_bad_tys,
            );
            if !failed {
                inner_scan_roots.push((target, target_span));
            }
        }

        // 5.5. Validate concrete package global variable layouts.
        let global_count = self.globals.len();
        for idx in 0..global_count {
            let gid = GlobalId(idx as u32);
            if self.demand_driven && !self.demanded_items.contains(&MacroItemKey::Global(gid)) {
                continue;
            }
            let gty = self.globals[idx].ty;
            let gspan = self.globals[idx].ty_span;
            if gty == TyId::ERROR || reported_bad_tys.contains(&gty) {
                continue;
            }
            let failed = self.check_single_type_layout(
                gty,
                gspan,
                &mut layout_cache,
                &mut concrete_memo,
                &mut seen,
                &mut reported_bad_tys,
            );
            if !failed {
                inner_scan_roots.push((gty, gspan));
            }
        }

        // 5b. Include concrete `extern "C"` parameter/return pointee types so invalid inner
        //     layouts (e.g., `*[0]OversizedType`) are validated before lowering.
        for f in &self.functions {
            if self.demand_driven && !self.demanded_items.contains(&MacroItemKey::Func(f.id)) {
                continue;
            }
            if f.is_extern() && f.type_params.is_empty() {
                for &(_, pty, pspan) in &f.params {
                    if pty != TyId::ERROR {
                        inner_scan_roots.push((pty, pspan));
                    }
                }
                if f.return_ty != TyId::ERROR {
                    inner_scan_roots.push((f.return_ty, f.return_span));
                }
            }
        }

        // 6. Validate concrete inner compound sub-types nested behind `*`, `[]`, `[0]`, etc.
        //    (e.g., `type Bad = *Wrap[int]`, `type Holder struct { P *Wrap[string] }`, `[0]TooBig`),
        //    skipping types already reported above.
        let mut visited_inner: HashSet<TyId> = HashSet::new();
        let mut compounds = Vec::new();
        for (root_ty, span) in inner_scan_roots {
            if !ty_is_concrete_cached(&self.types, root_ty, &mut concrete_memo) {
                continue;
            }
            compounds.clear();
            collect_compound_tys(&self.types, root_ty, &mut visited_inner, &mut compounds);
            for sub_ty in compounds.drain(..) {
                if reported_bad_tys.contains(&sub_ty) {
                    continue;
                }
                self.check_single_type_layout(
                    sub_ty,
                    span,
                    &mut layout_cache,
                    &mut concrete_memo,
                    &mut seen,
                    &mut reported_bad_tys,
                );
            }
        }
    }

    pub(crate) fn eval_array_len(
        &mut self,
        pkg: PkgId,
        len_expr: mink_ast::ExprId,
        local_consts: &HashMap<(Symbol, SyntaxContext), LocalConstEntry>,
        type_params: &[TypeParamDef],
    ) -> Option<u64> {
        let span = self.ast.expr_span(len_expr);
        let (_ty, val) = self.eval_const_expr(pkg, len_expr, None, local_consts, type_params)?;
        let n: u64 = match val {
            ConstValue::Int(v) => {
                if v < 0 {
                    self.diagnostics.push(
                        Diagnostic::error(format!("array length cannot be negative: {v}"))
                            .with_code("E0402")
                            .with_label(span, "expected a non-negative integer constant"),
                    );
                    return None;
                }
                v as u64
            }
            ConstValue::Uint(v) => v,
            _ => {
                self.diagnostics.push(
                    Diagnostic::error("array length must be an integer constant")
                        .with_code("E0402")
                        .with_label(span, "expected a non-negative integer constant"),
                );
                return None;
            }
        };
        if n > i32::MAX as u64 {
            self.diagnostics.push(
                Diagnostic::error(format!(
                    "array length {n} exceeds maximum supported length ({})",
                    i32::MAX
                ))
                .with_code("E0403")
                .with_label(span, "array length overflow"),
            );
            return None;
        }
        Some(n)
    }

    pub(crate) fn begin_header_trial(
        &mut self,
        key: Option<MacroItemKey>,
        isolate_diags: bool,
    ) -> HeaderTrialSnapshot {
        let trial_id = self.next_trial_id;
        self.next_trial_id += 1;
        let prev_trial_id = self.active_trial_id;
        self.active_trial_id = trial_id;
        let saved_diags = if isolate_diags {
            Some(std::mem::take(self.diagnostics))
        } else {
            None
        };
        HeaderTrialSnapshot {
            key,
            trial_id,
            prev_trial_id,
            saved_diags,
            item_deps_len: if self.demand_driven {
                key.and_then(|k| self.item_deps.get(&k).map(Vec::len))
                    .unwrap_or(0)
            } else {
                0
            },
            item_ty_deps_len: if self.demand_driven {
                key.and_then(|k| self.item_ty_deps.get(&k).map(Vec::len))
                    .unwrap_or(0)
            } else {
                0
            },
            item_impl_deps_len: if self.demand_driven {
                key.and_then(|k| self.item_impl_deps.get(&k).map(Vec::len))
                    .unwrap_or(0)
            } else {
                0
            },
            header_const_deps_len: if self.header_stripping {
                key.and_then(|k| self.header_const_deps.get(&k).map(Vec::len))
                    .unwrap_or(0)
            } else {
                0
            },
            decl_bound_checks_len: match key {
                Some(MacroItemKey::Decl(decl_id)) => {
                    self.decl_bound_checks.get(&decl_id).map_or(0, Vec::len)
                }
                _ => 0,
            },
            impl_assoc_bound_proofs_len: match key {
                Some(MacroItemKey::Impl(imp_id)) => self
                    .impl_assoc_bound_proofs
                    .get(&imp_id)
                    .map_or(0, Vec::len),
                _ => 0,
            },
            pending_type_bounds_len: self.pending_type_bounds.len(),
            concrete_type_bound_proofs_len: self.concrete_type_bound_proofs.len(),
            deferred_array_lens_len: self.deferred_array_lens.len(),
            array_type_checks_len: self.array_type_checks.len(),
            pending_map_key_checks_len: self.pending_map_key_checks.len(),
            deferred_iface_value_refs_len: self.deferred_iface_value_refs.len(),
        }
    }

    fn promote_trial_entries(&mut self, snap: &HeaderTrialSnapshot, target_trial_id: u64) {
        promote_trial_tail(
            &mut self.deferred_array_lens,
            snap.deferred_array_lens_len,
            snap.trial_id,
            target_trial_id,
            |e| e.trial_id,
            |e, tid| e.trial_id = tid,
        );
        promote_trial_tail(
            &mut self.pending_type_bounds,
            snap.pending_type_bounds_len,
            snap.trial_id,
            target_trial_id,
            |e| e.trial_id,
            |e, tid| e.trial_id = tid,
        );
        promote_trial_tail(
            &mut self.concrete_type_bound_proofs,
            snap.concrete_type_bound_proofs_len,
            snap.trial_id,
            target_trial_id,
            |e| e.trial_id,
            |e, tid| e.trial_id = tid,
        );
        promote_trial_tail(
            &mut self.array_type_checks,
            snap.array_type_checks_len,
            snap.trial_id,
            target_trial_id,
            |e| e.trial_id,
            |e, tid| e.trial_id = tid,
        );
        promote_trial_tail(
            &mut self.pending_map_key_checks,
            snap.pending_map_key_checks_len,
            snap.trial_id,
            target_trial_id,
            |e| e.trial_id,
            |e, tid| e.trial_id = tid,
        );
        promote_trial_tail(
            &mut self.deferred_iface_value_refs,
            snap.deferred_iface_value_refs_len,
            snap.trial_id,
            target_trial_id,
            |e| e.trial_id,
            |e, tid| e.trial_id = tid,
        );
    }

    fn flush_committed_diags_if_top_level(&mut self) {
        if self.active_trial_id == 0 && !self.committed_diags.is_empty() {
            let committed = std::mem::take(&mut self.committed_diags);
            self.diagnostics.extend(committed);
        }
    }

    /// Commits a scoped or top-level trial, promoting its entries to `snap.prev_trial_id`
    /// (`0` when top-level; enclosing trial's ID when nested like `UnaryLayer::Array` inside
    /// Pass 1b), restoring `self.diagnostics` FIRST, flushing any `committed_diags` if
    /// returning to top-level (`0`), and returning the trial's own isolated diagnostics.
    pub(crate) fn commit_header_trial(&mut self, snap: HeaderTrialSnapshot) -> DiagnosticBag {
        self.promote_trial_entries(&snap, snap.prev_trial_id);
        self.active_trial_id = snap.prev_trial_id;
        let emitted = if let Some(orig_diags) = snap.saved_diags {
            std::mem::replace(self.diagnostics, orig_diags)
        } else {
            DiagnosticBag::new()
        };
        self.flush_committed_diags_if_top_level();
        emitted
    }

    /// Permanently commits an independent memoized item (`lookup_or_eval_const` transitioning
    /// to `ConstEvalState::Done`), promoting all its side-table entries to `trial_id = 0` so
    /// enclosing trial rollbacks can never undo them, and routing its diagnostics either to
    /// `self.committed_diags` (when `!capture_into_item_bag && snap.prev_trial_id != 0`) or
    /// to `self.diagnostics` (its own `with_deferred_item` bag or top-level bag).
    pub(crate) fn commit_header_trial_permanent(
        &mut self,
        snap: HeaderTrialSnapshot,
        capture_into_item_bag: bool,
        extra_diags: Option<DiagnosticBag>,
    ) {
        self.promote_trial_entries(&snap, 0);
        self.active_trial_id = snap.prev_trial_id;
        let emitted = if let Some(orig_diags) = snap.saved_diags {
            std::mem::replace(self.diagnostics, orig_diags)
        } else {
            DiagnosticBag::new()
        };
        if !capture_into_item_bag && snap.prev_trial_id != 0 {
            if let Some(bag) = extra_diags
                && !bag.is_empty()
            {
                self.committed_diags.extend(bag);
            }
            if !emitted.is_empty() {
                self.committed_diags.extend(emitted);
            }
        } else {
            if let Some(bag) = extra_diags
                && !bag.is_empty()
            {
                self.diagnostics.extend(bag);
            }
            if !emitted.is_empty() {
                self.diagnostics.extend(emitted);
            }
        }
        self.flush_committed_diags_if_top_level();
    }

    /// Rolls back ONLY entries owned by `snap.trial_id`, preserving all committed (`0`) and
    /// enclosing-trial entries. Never truncates `self.deferred_array_lens` (tombstones only).
    /// Restores `self.diagnostics` FIRST before flushing `committed_diags` on return to `0`.
    pub(crate) fn rollback_header_trial(&mut self, snap: HeaderTrialSnapshot) {
        self.active_trial_id = snap.prev_trial_id;
        if let Some(orig_diags) = snap.saved_diags {
            *self.diagnostics = orig_diags;
        }
        if let Some(key) = snap.key {
            if self.demand_driven {
                if let Some(deps) = self.item_deps.get_mut(&key) {
                    deps.truncate(snap.item_deps_len);
                }
                if let Some(ty_deps) = self.item_ty_deps.get_mut(&key) {
                    ty_deps.truncate(snap.item_ty_deps_len);
                }
                if let Some(impl_deps) = self.item_impl_deps.get_mut(&key) {
                    impl_deps.truncate(snap.item_impl_deps_len);
                }
            }
            if self.header_stripping
                && let Some(cdeps) = self.header_const_deps.get_mut(&key)
            {
                cdeps.truncate(snap.header_const_deps_len);
            }
            match key {
                MacroItemKey::Decl(decl_id) => {
                    if let Some(checks) = self.decl_bound_checks.get_mut(&decl_id) {
                        checks.truncate(snap.decl_bound_checks_len);
                        if checks.is_empty() {
                            self.decl_bound_checks.remove(&decl_id);
                        }
                    }
                }
                MacroItemKey::Impl(imp_id) => {
                    if let Some(proofs) = self.impl_assoc_bound_proofs.get_mut(&imp_id) {
                        proofs.truncate(snap.impl_assoc_bound_proofs_len);
                        if proofs.is_empty() {
                            self.impl_assoc_bound_proofs.remove(&imp_id);
                        }
                    }
                }
                _ => {}
            }
        }
        rollback_trial_tail(
            &mut self.pending_type_bounds,
            snap.pending_type_bounds_len,
            snap.trial_id,
            |e| e.trial_id,
        );
        rollback_trial_tail(
            &mut self.concrete_type_bound_proofs,
            snap.concrete_type_bound_proofs_len,
            snap.trial_id,
            |e| e.trial_id,
        );
        rollback_trial_tail(
            &mut self.array_type_checks,
            snap.array_type_checks_len,
            snap.trial_id,
            |e| e.trial_id,
        );
        rollback_trial_tail(
            &mut self.pending_map_key_checks,
            snap.pending_map_key_checks_len,
            snap.trial_id,
            |e| e.trial_id,
        );
        rollback_trial_tail(
            &mut self.deferred_iface_value_refs,
            snap.deferred_iface_value_refs_len,
            snap.trial_id,
            |e| e.trial_id,
        );

        let mut any_discarded = false;
        if snap.deferred_array_lens_len < self.deferred_array_lens.len() {
            for entry in &mut self.deferred_array_lens[snap.deferred_array_lens_len..] {
                if entry.trial_id == snap.trial_id && !entry.discarded {
                    entry.discarded = true;
                    any_discarded = true;
                }
            }
        }
        if any_discarded {
            let deferred = &self.deferred_array_lens;
            let is_discarded = |idx: usize| deferred.get(idx).is_some_and(|e| e.discarded);
            for ty in &mut self.type_tys {
                if ty_contains_deferred_array_matching(&self.types, *ty, is_discarded) {
                    *ty = TyId::ERROR;
                }
            }
            for res in &mut self.type_resolutions {
                let clear = match res {
                    Some(TypeResolution::Builtin(ty)) | Some(TypeResolution::SelfType(ty)) => {
                        ty_contains_deferred_array_matching(&self.types, *ty, is_discarded)
                    }
                    Some(TypeResolution::Assoc { base, .. }) => {
                        ty_contains_deferred_array_matching(&self.types, *base, is_discarded)
                    }
                    _ => false,
                };
                if clear {
                    *res = None;
                }
            }
        }
        self.flush_committed_diags_if_top_level();
    }

    /// Evaluates every pre-`impl` `[N]T` array length that was deferred because its constant
    /// depended on an unnormalized concrete associated type, then rewrites every tagged
    /// `DEFERRED_ARRAY_LEN_TAG` placeholder across all semantic tables.
    pub(crate) fn resolve_deferred_array_lens(&mut self) {
        if self.deferred_array_lens.is_empty() {
            return;
        }
        let entries = std::mem::take(&mut self.deferred_array_lens);
        if entries.iter().all(|e| e.discarded) {
            return;
        }
        let n_entries = entries.len();
        let mut resolved_lens: Vec<Option<u64>> = vec![None; n_entries];
        let mut done: Vec<bool> = entries.iter().map(|e| e.discarded).collect();

        // Resolve in dependency waves so chained deferred constants (e.g. `type MyTag = Tag[[N]int];
        // const A MyTag = 1; const B Tag[[N]int] = A; type Holder struct { X [B]int }`) observe
        // rewritten aliases/newtypes/consts from earlier waves before evaluating later entries.
        loop {
            let mut progressed = false;
            for (idx, e) in entries.iter().enumerate() {
                if done[idx] {
                    continue;
                }
                let eval_one = |this: &mut Self| -> (Option<u64>, bool) {
                    let prev_defer = this.defer_const_assoc;
                    let prev_hit = this.hit_deferred_const_assoc;
                    let trial_snap = this.begin_header_trial(e.item_key, true);
                    this.defer_const_assoc = true;
                    this.hit_deferred_const_assoc = false;
                    let n = this.eval_array_len(e.pkg, e.len_expr, &HashMap::new(), &e.type_params);
                    let hit = this.hit_deferred_const_assoc;
                    this.defer_const_assoc = prev_defer;
                    this.hit_deferred_const_assoc = prev_hit;
                    if hit {
                        this.rollback_header_trial(trial_snap);
                    } else {
                        let emitted = this.commit_header_trial(trial_snap);
                        if !emitted.is_empty() {
                            this.diagnostics.extend(emitted);
                        }
                    }
                    (n, hit)
                };
                let (n, hit) = if let Some(key) = e.item_key {
                    self.with_deferred_item(key, eval_one)
                } else {
                    eval_one(self)
                };
                if !hit {
                    done[idx] = true;
                    resolved_lens[idx] = n;
                    progressed = true;
                }
            }
            if !progressed {
                break;
            }
            self.rewrite_deferred_array_tables(&entries, &resolved_lens, &done);
            if done.iter().all(|&d| d) {
                return;
            }
            self.normalize_impl_headers_and_assocs(false);
            self.normalize_aliases_and_newtypes_non_collapsing();
        }

        // Evaluate any remaining unresolved entries once with deferral disabled so their actual
        // diagnostics are emitted, then rewrite all remaining placeholders to concrete lengths
        // or `TyId::ERROR`.
        for (idx, e) in entries.iter().enumerate() {
            if done[idx] {
                continue;
            }
            let n = if let Some(key) = e.item_key {
                self.with_deferred_item(key, |this| {
                    this.eval_array_len(e.pkg, e.len_expr, &HashMap::new(), &e.type_params)
                })
            } else {
                self.eval_array_len(e.pkg, e.len_expr, &HashMap::new(), &e.type_params)
            };
            done[idx] = true;
            resolved_lens[idx] = n;
        }
        self.rewrite_deferred_array_tables(&entries, &resolved_lens, &done);
    }

    fn rewrite_deferred_array_tables(
        &mut self,
        entries: &[DeferredArrayLen],
        resolved_lens: &[Option<u64>],
        done: &[bool],
    ) {
        let mut memo: HashMap<TyId, TyId> = HashMap::new();
        let mut new_array_checks: Vec<ArrayTypeCheck> = Vec::new();

        #[allow(clippy::only_used_in_recursion)]
        fn rewrite_ty(
            types: &mut TypeArena,
            ty: TyId,
            resolved_lens: &[Option<u64>],
            done: &[bool],
            entries: &[DeferredArrayLen],
            new_checks: &mut Vec<ArrayTypeCheck>,
            memo: &mut HashMap<TyId, TyId>,
        ) -> TyId {
            if let Some(&cached) = memo.get(&ty) {
                return cached;
            }
            if !ty_contains_deferred_array(types, ty) {
                memo.insert(ty, ty);
                return ty;
            }
            let res = match types.kind(ty).clone() {
                TyKind::Array(elem, len) => {
                    let new_elem =
                        rewrite_ty(types, elem, resolved_lens, done, entries, new_checks, memo);
                    if new_elem == TyId::ERROR {
                        TyId::ERROR
                    } else if (len & DEFERRED_ARRAY_LEN_TAG) != 0 {
                        let idx = (len & !DEFERRED_ARRAY_LEN_TAG) as usize;
                        if !done.get(idx).copied().unwrap_or(true) {
                            if new_elem == elem {
                                ty
                            } else {
                                types.array_ty(new_elem, len)
                            }
                        } else {
                            match resolved_lens.get(idx).copied().flatten() {
                                Some(n) => {
                                    let arr_ty = types.array_ty(new_elem, n);
                                    if let Some(e) = entries.get(idx) {
                                        new_checks.push(ArrayTypeCheck {
                                            item_key: e.item_key,
                                            ty: arr_ty,
                                            span: e.span,
                                            trial_id: 0,
                                        });
                                    }
                                    arr_ty
                                }
                                None => TyId::ERROR,
                            }
                        }
                    } else if new_elem == elem {
                        ty
                    } else {
                        types.array_ty(new_elem, len)
                    }
                }
                TyKind::Ptr(inner) => {
                    let s =
                        rewrite_ty(types, inner, resolved_lens, done, entries, new_checks, memo);
                    if s == TyId::ERROR {
                        TyId::ERROR
                    } else if s == inner {
                        ty
                    } else {
                        types.ptr(s)
                    }
                }
                TyKind::Slice(elem) => {
                    let s = rewrite_ty(types, elem, resolved_lens, done, entries, new_checks, memo);
                    if s == TyId::ERROR {
                        TyId::ERROR
                    } else if s == elem {
                        ty
                    } else {
                        types.slice_ty(s)
                    }
                }
                TyKind::Chan(elem) => {
                    let s = rewrite_ty(types, elem, resolved_lens, done, entries, new_checks, memo);
                    if s == TyId::ERROR {
                        TyId::ERROR
                    } else if s == elem {
                        ty
                    } else {
                        types.chan_ty(s)
                    }
                }
                TyKind::Option(inner) => {
                    let s =
                        rewrite_ty(types, inner, resolved_lens, done, entries, new_checks, memo);
                    if s == TyId::ERROR {
                        TyId::ERROR
                    } else if s == inner {
                        ty
                    } else {
                        types.option_ty(s)
                    }
                }
                TyKind::Map(k, v) => {
                    let sk = rewrite_ty(types, k, resolved_lens, done, entries, new_checks, memo);
                    let sv = rewrite_ty(types, v, resolved_lens, done, entries, new_checks, memo);
                    if sk == TyId::ERROR || sv == TyId::ERROR {
                        TyId::ERROR
                    } else if sk == k && sv == v {
                        ty
                    } else {
                        types.map_ty(sk, sv)
                    }
                }
                TyKind::Result(ok, err) => {
                    let so = rewrite_ty(types, ok, resolved_lens, done, entries, new_checks, memo);
                    let se = rewrite_ty(types, err, resolved_lens, done, entries, new_checks, memo);
                    if so == TyId::ERROR || se == TyId::ERROR {
                        TyId::ERROR
                    } else if so == ok && se == err {
                        ty
                    } else {
                        types.result_ty(so, se)
                    }
                }
                TyKind::Struct(sid, args) => {
                    let new_args: Vec<TyId> = args
                        .iter()
                        .map(|&a| {
                            rewrite_ty(types, a, resolved_lens, done, entries, new_checks, memo)
                        })
                        .collect();
                    if new_args.contains(&TyId::ERROR) {
                        TyId::ERROR
                    } else if new_args == args {
                        ty
                    } else {
                        types.struct_ty(sid, new_args)
                    }
                }
                TyKind::Enum(eid, args) => {
                    let new_args: Vec<TyId> = args
                        .iter()
                        .map(|&a| {
                            rewrite_ty(types, a, resolved_lens, done, entries, new_checks, memo)
                        })
                        .collect();
                    if new_args.contains(&TyId::ERROR) {
                        TyId::ERROR
                    } else if new_args == args {
                        ty
                    } else {
                        types.enum_ty(eid, new_args)
                    }
                }
                TyKind::Newtype(nid, args) => {
                    let new_args: Vec<TyId> = args
                        .iter()
                        .map(|&a| {
                            rewrite_ty(types, a, resolved_lens, done, entries, new_checks, memo)
                        })
                        .collect();
                    if new_args.contains(&TyId::ERROR) {
                        TyId::ERROR
                    } else if new_args == args {
                        ty
                    } else {
                        types.newtype_ty(nid, new_args)
                    }
                }
                TyKind::Tuple(elems) => {
                    let new_elems: Vec<TyId> = elems
                        .iter()
                        .map(|&e| {
                            rewrite_ty(types, e, resolved_lens, done, entries, new_checks, memo)
                        })
                        .collect();
                    if new_elems.contains(&TyId::ERROR) {
                        TyId::ERROR
                    } else if new_elems == elems {
                        ty
                    } else {
                        types.tuple(new_elems)
                    }
                }
                TyKind::Func {
                    params,
                    ret,
                    variadic,
                } => {
                    let new_params: Vec<TyId> = params
                        .iter()
                        .map(|&p| {
                            rewrite_ty(types, p, resolved_lens, done, entries, new_checks, memo)
                        })
                        .collect();
                    let new_ret =
                        rewrite_ty(types, ret, resolved_lens, done, entries, new_checks, memo);
                    if new_params.contains(&TyId::ERROR) || new_ret == TyId::ERROR {
                        TyId::ERROR
                    } else if new_params == params && new_ret == ret {
                        ty
                    } else {
                        types.func_ty_variadic(new_params, new_ret, variadic)
                    }
                }
                TyKind::Assoc {
                    base,
                    interface,
                    name,
                } => {
                    let nb =
                        rewrite_ty(types, base, resolved_lens, done, entries, new_checks, memo);
                    if nb == TyId::ERROR {
                        TyId::ERROR
                    } else if nb == base {
                        ty
                    } else {
                        types.assoc(nb, interface, name)
                    }
                }
                _ => ty,
            };
            memo.insert(ty, res);
            res
        }

        // Rewrite impl targets and assoc types.
        for imp in &mut self.impls {
            imp.target_ty = rewrite_ty(
                &mut self.types,
                imp.target_ty,
                resolved_lens,
                done,
                entries,
                &mut new_array_checks,
                &mut memo,
            );
            for v in imp.assoc_types.values_mut() {
                *v = rewrite_ty(
                    &mut self.types,
                    *v,
                    resolved_lens,
                    done,
                    entries,
                    &mut new_array_checks,
                    &mut memo,
                );
            }
        }
        // Rewrite type aliases.
        for alias in &mut self.type_aliases {
            alias.target = rewrite_ty(
                &mut self.types,
                alias.target,
                resolved_lens,
                done,
                entries,
                &mut new_array_checks,
                &mut memo,
            );
        }
        // Rewrite interface method signatures and default method FuncSigs.
        for iface in &mut self.interfaces {
            for m in &mut iface.methods {
                let mut changed = false;
                for (_, pty, _) in &mut m.params {
                    let next = rewrite_ty(
                        &mut self.types,
                        *pty,
                        resolved_lens,
                        done,
                        entries,
                        &mut new_array_checks,
                        &mut memo,
                    );
                    if next != *pty {
                        *pty = next;
                        changed = true;
                    }
                }
                if let Some(ve) = m.variadic_elem {
                    let next = rewrite_ty(
                        &mut self.types,
                        ve,
                        resolved_lens,
                        done,
                        entries,
                        &mut new_array_checks,
                        &mut memo,
                    );
                    if next != ve {
                        m.variadic_elem = Some(next);
                        changed = true;
                    }
                }
                let next_ret = rewrite_ty(
                    &mut self.types,
                    m.return_ty,
                    resolved_lens,
                    done,
                    entries,
                    &mut new_array_checks,
                    &mut memo,
                );
                if next_ret != m.return_ty {
                    m.return_ty = next_ret;
                    changed = true;
                }
                if changed && let Some(dfid) = m.default_func {
                    let sig = &mut self.functions[dfid.index()];
                    for (i, (_, pty, _)) in sig.params.iter_mut().enumerate() {
                        *pty = m.params[i].1;
                    }
                    sig.variadic_elem = m.variadic_elem;
                    sig.return_ty = m.return_ty;
                }
            }
        }
        // Rewrite any already-registered function signatures (e.g. interface defaults).
        for sig in &mut self.functions {
            if let Some(oty) = sig.owner_ty {
                sig.owner_ty = Some(rewrite_ty(
                    &mut self.types,
                    oty,
                    resolved_lens,
                    done,
                    entries,
                    &mut new_array_checks,
                    &mut memo,
                ));
            }
            for (_, pty, _) in &mut sig.params {
                *pty = rewrite_ty(
                    &mut self.types,
                    *pty,
                    resolved_lens,
                    done,
                    entries,
                    &mut new_array_checks,
                    &mut memo,
                );
            }
            if let Some(ve) = sig.variadic_elem {
                sig.variadic_elem = Some(rewrite_ty(
                    &mut self.types,
                    ve,
                    resolved_lens,
                    done,
                    entries,
                    &mut new_array_checks,
                    &mut memo,
                ));
            }
            sig.return_ty = rewrite_ty(
                &mut self.types,
                sig.return_ty,
                resolved_lens,
                done,
                entries,
                &mut new_array_checks,
                &mut memo,
            );
        }
        // Rewrite newtypes, structs, enums, and constants.
        for nt in &mut self.newtypes {
            nt.underlying = rewrite_ty(
                &mut self.types,
                nt.underlying,
                resolved_lens,
                done,
                entries,
                &mut new_array_checks,
                &mut memo,
            );
        }
        for s in &mut self.structs {
            for f in &mut s.fields {
                f.ty = rewrite_ty(
                    &mut self.types,
                    f.ty,
                    resolved_lens,
                    done,
                    entries,
                    &mut new_array_checks,
                    &mut memo,
                );
            }
        }
        for e in &mut self.enums {
            for v in &mut e.variants {
                for f in &mut v.fields {
                    *f = rewrite_ty(
                        &mut self.types,
                        *f,
                        resolved_lens,
                        done,
                        entries,
                        &mut new_array_checks,
                        &mut memo,
                    );
                }
            }
        }
        for c in &mut self.consts {
            c.ty = rewrite_ty(
                &mut self.types,
                c.ty,
                resolved_lens,
                done,
                entries,
                &mut new_array_checks,
                &mut memo,
            );
        }
        // Rewrite collected checks, bounds, map keys, LSP metadata, and demand-driven deps.
        for check in &mut self.array_type_checks {
            check.ty = rewrite_ty(
                &mut self.types,
                check.ty,
                resolved_lens,
                done,
                entries,
                &mut new_array_checks,
                &mut memo,
            );
        }
        self.array_type_checks.extend(new_array_checks);
        for bound in &mut self.pending_type_bounds {
            bound.ty = rewrite_ty(
                &mut self.types,
                bound.ty,
                resolved_lens,
                done,
                entries,
                &mut Vec::new(),
                &mut memo,
            );
        }
        for proof in &mut self.concrete_type_bound_proofs {
            proof.ty = rewrite_ty(
                &mut self.types,
                proof.ty,
                resolved_lens,
                done,
                entries,
                &mut Vec::new(),
                &mut memo,
            );
        }
        for proofs in self.decl_bound_checks.values_mut() {
            for (ty, _, _) in proofs.iter_mut() {
                *ty = rewrite_ty(
                    &mut self.types,
                    *ty,
                    resolved_lens,
                    done,
                    entries,
                    &mut Vec::new(),
                    &mut memo,
                );
            }
        }
        for proofs in self.impl_assoc_bound_proofs.values_mut() {
            for (ty, _, _) in proofs.iter_mut() {
                *ty = rewrite_ty(
                    &mut self.types,
                    *ty,
                    resolved_lens,
                    done,
                    entries,
                    &mut Vec::new(),
                    &mut memo,
                );
            }
        }
        for proofs in self.owner_bound_proofs.values_mut() {
            for (ty, _, _) in proofs.iter_mut() {
                *ty = rewrite_ty(
                    &mut self.types,
                    *ty,
                    resolved_lens,
                    done,
                    entries,
                    &mut Vec::new(),
                    &mut memo,
                );
            }
        }
        for proofs in self.alias_bound_proofs.values_mut() {
            for (ty, _, _) in proofs.iter_mut() {
                *ty = rewrite_ty(
                    &mut self.types,
                    *ty,
                    resolved_lens,
                    done,
                    entries,
                    &mut Vec::new(),
                    &mut memo,
                );
            }
        }
        for proofs in self.iface_method_bound_proofs.values_mut() {
            for (ty, _, _) in proofs.iter_mut() {
                *ty = rewrite_ty(
                    &mut self.types,
                    *ty,
                    resolved_lens,
                    done,
                    entries,
                    &mut Vec::new(),
                    &mut memo,
                );
            }
        }
        for proofs in self.func_bound_checks.values_mut() {
            for (ty, _, _) in proofs.iter_mut() {
                *ty = rewrite_ty(
                    &mut self.types,
                    *ty,
                    resolved_lens,
                    done,
                    entries,
                    &mut Vec::new(),
                    &mut memo,
                );
            }
        }
        for check in &mut self.pending_map_key_checks {
            check.key_ty = rewrite_ty(
                &mut self.types,
                check.key_ty,
                resolved_lens,
                done,
                entries,
                &mut Vec::new(),
                &mut memo,
            );
        }
        for ty in &mut self.type_tys {
            *ty = rewrite_ty(
                &mut self.types,
                *ty,
                resolved_lens,
                done,
                entries,
                &mut Vec::new(),
                &mut memo,
            );
        }
        for res in &mut self.type_resolutions {
            match res {
                Some(TypeResolution::Builtin(ty)) => {
                    let next = rewrite_ty(
                        &mut self.types,
                        *ty,
                        resolved_lens,
                        done,
                        entries,
                        &mut Vec::new(),
                        &mut memo,
                    );
                    if next == TyId::ERROR {
                        *res = None;
                    } else {
                        *ty = next;
                    }
                }
                Some(TypeResolution::SelfType(ty)) => {
                    *ty = rewrite_ty(
                        &mut self.types,
                        *ty,
                        resolved_lens,
                        done,
                        entries,
                        &mut Vec::new(),
                        &mut memo,
                    );
                }
                Some(TypeResolution::Assoc { base, .. }) => {
                    *base = rewrite_ty(
                        &mut self.types,
                        *base,
                        resolved_lens,
                        done,
                        entries,
                        &mut Vec::new(),
                        &mut memo,
                    );
                }
                _ => {}
            }
        }
        if self.demand_driven {
            for tys in self.item_ty_deps.values_mut() {
                for ty in tys.iter_mut() {
                    *ty = rewrite_ty(
                        &mut self.types,
                        *ty,
                        resolved_lens,
                        done,
                        entries,
                        &mut Vec::new(),
                        &mut memo,
                    );
                }
            }
            for deps in self.item_impl_deps.values_mut() {
                for (_, args) in deps.iter_mut() {
                    for ty in args.iter_mut() {
                        *ty = rewrite_ty(
                            &mut self.types,
                            *ty,
                            resolved_lens,
                            done,
                            entries,
                            &mut Vec::new(),
                            &mut memo,
                        );
                    }
                }
            }
        }
    }

    /// Defense-in-depth invariant check confirming zero `DEFERRED_ARRAY_LEN_TAG` placeholders
    /// survive `normalize_nominal_assoc_types()` in any semantic table.
    #[cfg(debug_assertions)]
    pub(crate) fn assert_no_deferred_arrays(&self) {
        debug_assert_eq!(
            self.active_trial_id, 0,
            "unclosed speculative header trial leaked after normalize_nominal_assoc_types"
        );
        debug_assert!(
            self.committed_diags.is_empty(),
            "unflushed committed_diags remained after normalize_nominal_assoc_types"
        );
        debug_assert!(
            self.deferred_array_lens.is_empty(),
            "unresolved deferred_array_lens entries remained after normalize_nominal_assoc_types"
        );
        let mut clean_tys: HashSet<TyId> = HashSet::new();
        let mut is_clean = |root: TyId| -> bool {
            if clean_tys.contains(&root) {
                return true;
            }
            let mut stack = vec![root];
            let mut visited: Vec<TyId> = Vec::new();
            while let Some(ty) = stack.pop() {
                if !clean_tys.insert(ty) {
                    continue;
                }
                visited.push(ty);
                match self.types.kind(ty) {
                    TyKind::Array(_, len) if (*len & DEFERRED_ARRAY_LEN_TAG) != 0 => {
                        for v in visited {
                            clean_tys.remove(&v);
                        }
                        return false;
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
            true
        };
        for c in &self.consts {
            debug_assert!(
                is_clean(c.ty),
                "DEFERRED_ARRAY_LEN_TAG leaked into const `{}` ty {:?}",
                self.interner.resolve(c.name),
                c.ty
            );
        }
        for s in &self.structs {
            for f in &s.fields {
                debug_assert!(
                    is_clean(f.ty),
                    "DEFERRED_ARRAY_LEN_TAG leaked into struct `{}` field {:?}",
                    self.interner.resolve(s.name),
                    f.ty
                );
            }
        }
        for e in &self.enums {
            for v in &e.variants {
                for &f in &v.fields {
                    debug_assert!(
                        is_clean(f),
                        "DEFERRED_ARRAY_LEN_TAG leaked into enum `{}` variant field {:?}",
                        self.interner.resolve(e.name),
                        f
                    );
                }
            }
        }
        for nt in &self.newtypes {
            debug_assert!(
                is_clean(nt.underlying),
                "DEFERRED_ARRAY_LEN_TAG leaked into newtype `{}` underlying {:?}",
                self.interner.resolve(nt.name),
                nt.underlying
            );
        }
        for alias in &self.type_aliases {
            debug_assert!(
                is_clean(alias.target),
                "DEFERRED_ARRAY_LEN_TAG leaked into type alias `{}` target {:?}",
                self.interner.resolve(alias.name),
                alias.target
            );
        }
        for iface in &self.interfaces {
            for m in &iface.methods {
                for &(_, pty, _) in &m.params {
                    debug_assert!(
                        is_clean(pty),
                        "DEFERRED_ARRAY_LEN_TAG leaked into interface `{}` param {:?}",
                        self.interner.resolve(iface.name),
                        pty
                    );
                }
                if let Some(ve) = m.variadic_elem {
                    debug_assert!(
                        is_clean(ve),
                        "DEFERRED_ARRAY_LEN_TAG leaked into interface `{}` variadic_elem {:?}",
                        self.interner.resolve(iface.name),
                        ve
                    );
                }
                debug_assert!(
                    is_clean(m.return_ty),
                    "DEFERRED_ARRAY_LEN_TAG leaked into interface `{}` return_ty {:?}",
                    self.interner.resolve(iface.name),
                    m.return_ty
                );
            }
        }
        for imp in &self.impls {
            debug_assert!(
                is_clean(imp.target_ty),
                "DEFERRED_ARRAY_LEN_TAG leaked into impl {:?} target_ty {:?}",
                imp.id,
                imp.target_ty
            );
            for &v in imp.assoc_types.values() {
                debug_assert!(
                    is_clean(v),
                    "DEFERRED_ARRAY_LEN_TAG leaked into impl {:?} assoc ty {:?}",
                    imp.id,
                    v
                );
            }
        }
        for f in &self.functions {
            if let Some(oty) = f.owner_ty {
                debug_assert!(
                    is_clean(oty),
                    "DEFERRED_ARRAY_LEN_TAG leaked into func `{}` owner_ty {:?}",
                    self.interner.resolve(f.name),
                    oty
                );
            }
            for &(_, pty, _) in &f.params {
                debug_assert!(
                    is_clean(pty),
                    "DEFERRED_ARRAY_LEN_TAG leaked into func `{}` param {:?}",
                    self.interner.resolve(f.name),
                    pty
                );
            }
            if let Some(ve) = f.variadic_elem {
                debug_assert!(
                    is_clean(ve),
                    "DEFERRED_ARRAY_LEN_TAG leaked into func `{}` variadic_elem {:?}",
                    self.interner.resolve(f.name),
                    ve
                );
            }
            debug_assert!(
                is_clean(f.return_ty),
                "DEFERRED_ARRAY_LEN_TAG leaked into func `{}` return_ty {:?}",
                self.interner.resolve(f.name),
                f.return_ty
            );
        }
        for &ty in &self.type_tys {
            debug_assert!(
                is_clean(ty),
                "DEFERRED_ARRAY_LEN_TAG leaked into type_tys {:?}",
                ty
            );
        }
        for res in &self.type_resolutions {
            match res {
                Some(TypeResolution::Builtin(ty)) | Some(TypeResolution::SelfType(ty)) => {
                    debug_assert!(
                        is_clean(*ty),
                        "DEFERRED_ARRAY_LEN_TAG leaked into type_resolutions {:?}",
                        ty
                    );
                }
                Some(TypeResolution::Assoc { base, .. }) => {
                    debug_assert!(
                        is_clean(*base),
                        "DEFERRED_ARRAY_LEN_TAG leaked into type_resolutions Assoc base {:?}",
                        base
                    );
                }
                _ => {}
            }
        }
        for check in &self.array_type_checks {
            debug_assert!(is_clean(check.ty));
        }
        for bound in &self.pending_type_bounds {
            debug_assert!(is_clean(bound.ty));
        }
        for proof in &self.concrete_type_bound_proofs {
            debug_assert!(
                is_clean(proof.ty),
                "DEFERRED_ARRAY_LEN_TAG leaked into concrete_type_bound_proofs {:?}",
                proof.ty
            );
        }
        for proofs in self.decl_bound_checks.values() {
            for &(ty, _, _) in proofs {
                debug_assert!(
                    is_clean(ty),
                    "DEFERRED_ARRAY_LEN_TAG leaked into decl_bound_checks {:?}",
                    ty
                );
            }
        }
        for proofs in self.impl_assoc_bound_proofs.values() {
            for &(ty, _, _) in proofs {
                debug_assert!(
                    is_clean(ty),
                    "DEFERRED_ARRAY_LEN_TAG leaked into impl_assoc_bound_proofs {:?}",
                    ty
                );
            }
        }
        for proofs in self.owner_bound_proofs.values() {
            for &(ty, _, _) in proofs {
                debug_assert!(
                    is_clean(ty),
                    "DEFERRED_ARRAY_LEN_TAG leaked into owner_bound_proofs {:?}",
                    ty
                );
            }
        }
        for proofs in self.alias_bound_proofs.values() {
            for &(ty, _, _) in proofs {
                debug_assert!(
                    is_clean(ty),
                    "DEFERRED_ARRAY_LEN_TAG leaked into alias_bound_proofs {:?}",
                    ty
                );
            }
        }
        for proofs in self.iface_method_bound_proofs.values() {
            for &(ty, _, _) in proofs {
                debug_assert!(
                    is_clean(ty),
                    "DEFERRED_ARRAY_LEN_TAG leaked into iface_method_bound_proofs {:?}",
                    ty
                );
            }
        }
        for proofs in self.func_bound_checks.values() {
            for &(ty, _, _) in proofs {
                debug_assert!(
                    is_clean(ty),
                    "DEFERRED_ARRAY_LEN_TAG leaked into func_bound_checks {:?}",
                    ty
                );
            }
        }
        for check in &self.pending_map_key_checks {
            debug_assert!(is_clean(check.key_ty));
        }
        for tys in self.item_ty_deps.values() {
            for &ty in tys {
                debug_assert!(is_clean(ty));
            }
        }
        for deps in self.item_impl_deps.values() {
            for (_, args) in deps {
                for &ty in args {
                    debug_assert!(is_clean(ty));
                }
            }
        }
    }

    fn resolve_struct_fields(&mut self) {
        let count = self.structs.len();
        for idx in 0..count {
            let sid = StructId(idx as u32);
            let pkg = self.structs[idx].pkg;
            let decl_id = self.structs[idx].decl;
            let DeclKind::Struct { fields, .. } = self.ast.decl_kind(decl_id) else {
                continue;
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
    }

    fn resolve_enum_variants(&mut self) {
        let count = self.enums.len();
        for idx in 0..count {
            let eid = EnumId(idx as u32);
            let pkg = self.enums[idx].pkg;
            let decl_id = self.enums[idx].decl;
            let DeclKind::Enum { variants, .. } = self.ast.decl_kind(decl_id) else {
                continue;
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
    }

    fn collect_functions_and_impls(&mut self) {
        let pkg_decls = self.package_decls_in_dep_order();

        // Pass 1a: register all `impl Interface for Type` shells in
        // dependency-first package order so both imported impls and forward
        // same-package/sibling-file impls exist before associated type
        // resolution and method registration.
        let mut pending_impls = Vec::new();
        for &(pkg, ref decls) in &pkg_decls {
            for &decl_id in decls {
                if let DeclKind::Impl {
                    type_params,
                    interface: Some(iface_ty),
                    target_type,
                    assoc_bindings,
                    methods,
                } = self.ast.decl_kind(decl_id)
                {
                    if self.header_stripping {
                        self.hit_deferred_pre_impl_alias = false;
                    }
                    let key = MacroItemKey::Decl(decl_id);
                    let trial_snap = self
                        .header_stripping
                        .then(|| self.begin_header_trial(Some(key), false));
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
                        if let Some(snap) = trial_snap {
                            let _ = self.commit_header_trial(snap);
                        }
                        self.move_deferred_item(key, MacroItemKey::Impl(pending.impl_id));
                        if self.demand_driven {
                            self.item_deps
                                .entry(MacroItemKey::Impl(pending.impl_id))
                                .or_default()
                                .push(MacroItemKey::Interface(pending.iface_id));
                        }
                        pending_impls.push(pending);
                    } else if self.header_stripping && self.hit_deferred_pre_impl_alias {
                        self.deferred_diags.remove(&key);
                        if let Some(snap) = trial_snap {
                            self.rollback_header_trial(snap);
                        }
                        self.deferred_pre_impl_impl_decls.push((pkg, decl_id));
                    } else if let Some(snap) = trial_snap {
                        let _ = self.commit_header_trial(snap);
                    }
                }
            }
        }

        if self.header_stripping {
            self.snapshot_deferred_error_decls();
        }

        // Pass 1b: resolve all `impl` associated type bindings to a bounded
        // fixed point so forward intra-package `type Out = T2.Out` references
        // resolve cleanly across sibling files and cycles terminate cleanly.
        self.resolve_pending_impl_assocs(&pending_impls);
        self.impls_collected = true;

        // Normalize concrete `TyKind::Assoc` projections across all aliases,
        // interfaces (recomputing `object_safe`), newtypes, structs, enums, and
        // `impl` associated types before cycle checking, const eval, and method
        // signature validation.
        if self.header_stripping {
            self.reresolve_deferred_pre_impl_aliases_and_impls(&mut pending_impls);
            self.normalize_nominal_assoc_types();
            self.reresolve_deferred_pre_impl_nominals_step_c();
            self.record_value_cycle_decls();
            self.eval_all_remaining_consts();
        } else {
            self.normalize_nominal_assoc_types();
            if !self.demand_driven {
                mink_types::check_type_cycles(
                    &self.types,
                    &self.structs,
                    &self.enums,
                    &self.newtypes,
                    self.interner,
                    self.diagnostics,
                );
                self.eval_all_remaining_consts();
            }
        }

        // Pass 1b.5: validate Rust supertrait impl requirements (`impl Sub for T` requires
        // `impl Super for T` for every direct superinterface of `Sub`).
        self.validate_impl_superinterfaces(&pending_impls);

        // Pass 1c: register and validate all interface `impl` method signatures
        // now that every `impl`'s associated types and interface signatures are finalized.
        for pending in &pending_impls {
            self.finish_interface_impl_methods(pending);
        }

        // Pass 2: register top-level functions, inherent `impl` blocks, and
        // report any unexpanded top-level macro invocations.
        for (pkg, decls) in pkg_decls {
            for decl_id in decls {
                match self.ast.decl_kind(decl_id) {
                    DeclKind::Func { .. } => {
                        let empty_scope = TypeScope::empty(pkg);
                        if self.is_macro_root(decl_id) {
                            let prev_proof =
                                self.active_proof_item.replace(MacroItemKey::Decl(decl_id));
                            let fid =
                                self.register_func(pkg, decl_id, None, None, None, &empty_scope);
                            self.active_proof_item = prev_proof;
                            if let Some(fid) = fid {
                                self.move_deferred_item(
                                    MacroItemKey::Decl(decl_id),
                                    MacroItemKey::Func(fid),
                                );
                            }
                        } else {
                            let fid =
                                self.with_deferred_item(MacroItemKey::Decl(decl_id), |this| {
                                    this.register_func(pkg, decl_id, None, None, None, &empty_scope)
                                });
                            if let Some(fid) = fid {
                                self.move_deferred_item(
                                    MacroItemKey::Decl(decl_id),
                                    MacroItemKey::Func(fid),
                                );
                            }
                        }
                    }
                    DeclKind::Impl {
                        type_params,
                        interface: None,
                        target_type,
                        assoc_bindings,
                        methods,
                    } => {
                        let header = self.with_deferred_item(MacroItemKey::Decl(decl_id), |this| {
                            this.validate_non_extern_attrs(decl_id);
                            if !assoc_bindings.is_empty() {
                                let first = this.ast.assoc_type_bind_slice(assoc_bindings)[0];
                                let span = this.ast.assoc_type_binds.span()[first.index()];
                                this.diagnostics.push(
                                    Diagnostic::error(
                                        "associated type bindings are only allowed in `impl Interface for Type`",
                                    )
                                    .with_code("E0251")
                                    .with_label(
                                        span,
                                        "unexpected associated type in inherent `impl`",
                                    ),
                                );
                            }
                            let impl_tparams = this.resolve_type_params(pkg, type_params, 0);
                            let scope = TypeScope {
                                pkg,
                                params: impl_tparams,
                                self_ty: None,
                                impl_interface: None,
                                assoc_map: HashMap::new(),
                                local_consts: HashMap::new(),
                            };
                            let target_ty = this.resolve_type(target_type, &scope);
                            if target_ty == TyId::ERROR {
                                return None;
                            }
                            let owner = match *this.types.kind(target_ty) {
                                TyKind::Struct(sid, _) => OwnerType::Struct(sid),
                                TyKind::Enum(eid, _) => OwnerType::Enum(eid),
                                TyKind::Newtype(nid, _) => OwnerType::Newtype(nid),
                                _ => {
                                    let target_span = this.ast.type_span(target_type);
                                    let ts = this.ty_name(target_ty);
                                    this.diagnostics.push(
                                        Diagnostic::error(format!(
                                            "cannot define inherent `impl` on non-nominal type `{ts}`"
                                        ))
                                        .with_code("E0223")
                                        .with_label(
                                            target_span,
                                            "expected a struct, enum, or defined newtype",
                                        ),
                                    );
                                    return None;
                                }
                            };
                            if this.owner_pkg(owner) != pkg {
                                let target_span = this.ast.type_span(target_type);
                                let ts = this.ty_name(target_ty);
                                this.diagnostics.push(
                                    Diagnostic::error(format!(
                                        "cannot define inherent `impl` for foreign type `{ts}`"
                                    ))
                                    .with_code("E0254")
                                    .with_label(
                                        target_span,
                                        "inherent methods must be declared in the same package as the type",
                                    ),
                                );
                                return None;
                            }
                            Some((
                                owner,
                                target_ty,
                                TypeScope {
                                    pkg,
                                    params: scope.params,
                                    self_ty: Some(target_ty),
                                    impl_interface: None,
                                    assoc_map: HashMap::new(),
                                    local_consts: HashMap::new(),
                                },
                            ))
                        });
                        let Some((owner, target_ty, method_scope)) = header else {
                            continue;
                        };
                        let owner_key = match owner {
                            OwnerType::Struct(sid) => MacroItemKey::Struct(sid),
                            OwnerType::Enum(eid) => MacroItemKey::Enum(eid),
                            OwnerType::Newtype(nid) => MacroItemKey::Newtype(nid),
                        };
                        let method_ids: Vec<DeclId> = self.ast.decl_slice(methods).to_vec();
                        for mid in method_ids {
                            if self.skip_decls.is_some_and(|s| s.contains(&mid)) {
                                continue;
                            }
                            let fid = self.with_deferred_item(MacroItemKey::Decl(mid), |this| {
                                this.register_func(
                                    pkg,
                                    mid,
                                    Some(owner),
                                    Some(target_ty),
                                    None,
                                    &method_scope,
                                )
                            });
                            if let Some(fid) = fid {
                                self.move_deferred_item(
                                    MacroItemKey::Decl(mid),
                                    MacroItemKey::Func(fid),
                                );
                                if let Some(hdr_checks) =
                                    self.decl_bound_checks.get(&decl_id).cloned()
                                {
                                    self.func_bound_checks
                                        .entry(fid)
                                        .or_default()
                                        .extend(hdr_checks);
                                }
                                if self.demand_driven {
                                    let deps =
                                        self.item_deps.entry(MacroItemKey::Func(fid)).or_default();
                                    deps.push(MacroItemKey::Decl(decl_id));
                                    deps.push(owner_key);
                                    if let Some(hdr_tys) =
                                        self.item_ty_deps.get(&MacroItemKey::Decl(decl_id)).cloned()
                                    {
                                        self.item_ty_deps
                                            .entry(MacroItemKey::Func(fid))
                                            .or_default()
                                            .extend(hdr_tys);
                                    }
                                    if let Some(hdr_impls) = self
                                        .item_impl_deps
                                        .get(&MacroItemKey::Decl(decl_id))
                                        .cloned()
                                    {
                                        let entry = self
                                            .item_impl_deps
                                            .entry(MacroItemKey::Func(fid))
                                            .or_default();
                                        for pair in hdr_impls {
                                            if !entry.contains(&pair) {
                                                entry.push(pair);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    DeclKind::ExternFunc { .. } => {
                        if self.header_stripping {
                            continue;
                        }
                        let fid = self.with_deferred_item(MacroItemKey::Decl(decl_id), |this| {
                            this.register_extern_func(pkg, decl_id, &[])
                        });
                        if let Some(fid) = fid {
                            self.move_deferred_item(
                                MacroItemKey::Decl(decl_id),
                                MacroItemKey::Func(fid),
                            );
                        }
                    }
                    DeclKind::ExternBlock {
                        abi,
                        abi_span,
                        items,
                    } => {
                        if self.header_stripping {
                            continue;
                        }
                        let block_libs = self
                            .with_deferred_item(MacroItemKey::Decl(decl_id), |this| {
                                this.validate_extern_block_attrs(decl_id, abi, abi_span)
                            });
                        let item_ids: Vec<DeclId> = self.ast.decl_slice(items).to_vec();
                        for item_id in item_ids {
                            if matches!(self.ast.decl_kind(item_id), DeclKind::ExternFunc { .. }) {
                                let fid = self
                                    .with_deferred_item(MacroItemKey::Decl(item_id), |this| {
                                        this.register_extern_func(pkg, item_id, &block_libs)
                                    });
                                if let Some(fid) = fid {
                                    self.move_deferred_item(
                                        MacroItemKey::Decl(item_id),
                                        MacroItemKey::Func(fid),
                                    );
                                }
                            }
                        }
                    }
                    DeclKind::Impl {
                        interface: Some(_), ..
                    } => {
                        if self.header_stripping {
                            continue;
                        }
                        self.with_deferred_item(MacroItemKey::Decl(decl_id), |this| {
                            this.validate_non_extern_attrs(decl_id);
                        });
                    }
                    DeclKind::Macro { .. } => {
                        if self.header_stripping {
                            continue;
                        }
                        self.with_deferred_item(MacroItemKey::Decl(decl_id), |this| {
                            this.validate_non_extern_attrs(decl_id);
                        });
                    }
                    DeclKind::MacroCall {
                        name, name_span, ..
                    } => {
                        if self.header_stripping {
                            continue;
                        }
                        self.with_deferred_item(MacroItemKey::Decl(decl_id), |this| {
                            this.validate_non_extern_attrs(decl_id);
                            let mname = this.interner.resolve(name);
                            this.diagnostics.push(
                                Diagnostic::error(format!(
                                    "unexpanded macro invocation `{mname}!`"
                                ))
                                .with_code("E0270")
                                .with_label(name_span, "macro was not expanded"),
                            );
                        });
                    }
                    DeclKind::Struct { .. }
                    | DeclKind::Enum { .. }
                    | DeclKind::TypeAlias { .. }
                    | DeclKind::Newtype { .. }
                    | DeclKind::Interface { .. }
                    | DeclKind::Const { .. }
                    | DeclKind::Var { .. } => {
                        if self.header_stripping {
                            continue;
                        }
                        self.with_deferred_item(MacroItemKey::Decl(decl_id), |this| {
                            this.validate_non_extern_attrs(decl_id);
                        });
                    }
                    DeclKind::Error => {}
                }
            }
        }

        // Cross-declaration C symbol signature conflict check (`E0428`).
        if !self.demand_driven && !self.header_stripping {
            self.check_extern_c_symbol_conflicts();
        }
    }

    fn collect_global_shells(&mut self) {
        let mut blank_counts: HashMap<PkgId, u32> = HashMap::new();
        for (pkg, decls) in self.package_decls_in_dep_order() {
            for decl_id in decls {
                let DeclKind::Var {
                    name,
                    name_span,
                    ty,
                    init,
                } = self.ast.decl_kind(decl_id)
                else {
                    continue;
                };
                let created_gid = self.with_deferred_item(MacroItemKey::Decl(decl_id), |this| {
                    let is_blank = name == this.underscore_sym;
                    if !is_blank {
                        let conflict: Option<(String, Span)> =
                            if let Some(&prev_gid) = this.global_by_name.get(&(pkg, name)) {
                                let s = this.interner.resolve(name);
                                Some((
                                    format!("duplicate global variable `{s}`"),
                                    this.globals[prev_gid.index()].name_span,
                                ))
                            } else if let Some(&cidx) = this.lazy_const_map.get(&(pkg, name)) {
                                let s = this.interner.resolve(name);
                                Some((
                                    format!("global variable `{s}` conflicts with constant `{s}`"),
                                    this.lazy_consts[cidx].name_span,
                                ))
                            } else if let Some(&fid) = this.func_by_name.get(&(pkg, name)) {
                                let s = this.interner.resolve(name);
                                Some((
                                    format!("global variable `{s}` conflicts with function `{s}`"),
                                    this.functions[fid.index()].name_span,
                                ))
                            } else if let Some((_, prev_span)) =
                                this.type_name_key_and_span(pkg, name)
                            {
                                let s = this.interner.resolve(name);
                                Some((
                                    format!("global variable `{s}` conflicts with type `{s}`"),
                                    prev_span,
                                ))
                            } else {
                                let origin_file = this.ast.resolve_origin_file(name_span.file);
                                this.import_spans.get(&(origin_file, name)).map(|&prev_span| {
                                    let s = this.interner.resolve(name);
                                    (
                                        format!(
                                            "global variable `{s}` conflicts with imported package `{s}`"
                                        ),
                                        prev_span,
                                    )
                                })
                            };

                        if let Some((msg, prev_span)) = conflict {
                            let s = this.interner.resolve(name);
                            this.diagnostics.push(
                                Diagnostic::error(msg)
                                    .with_code("E0201")
                                    .with_label(name_span, format!("`{s}` redefined here"))
                                    .with_secondary_label(prev_span, "previous definition here"),
                            );
                            return None;
                        }
                    }

                    let (resolved_ty, ty_span, has_ann) = if let Some(ty_id) = ty {
                        let resolved = this.resolve_type(ty_id, &TypeScope::empty(pkg));
                        (resolved, this.ast.type_span(ty_id), true)
                    } else {
                        (TyId::ERROR, name_span, false)
                    };

                    let gid = GlobalId(this.globals.len() as u32);
                    let name_str = this.interner.resolve(name);
                    let is_exported = !is_blank && mink_types::is_exported(name_str);
                    let link_name = if is_blank {
                        let counter = blank_counts.entry(pkg).or_insert(0);
                        let local_idx = *counter;
                        *counter += 1;
                        if pkg == PkgId::ROOT {
                            format!("__global_root__blank_{local_idx}")
                        } else {
                            format!(
                                "__global_pkg_{}__blank_{local_idx}",
                                mink_types::mangle_import_path(this.pkg_import_path(pkg))
                            )
                        }
                    } else {
                        mink_types::qualify_global_link_name(
                            pkg,
                            this.pkg_import_path(pkg),
                            name_str,
                        )
                    };
                    this.globals.push(GlobalDef {
                        id: gid,
                        pkg,
                        decl: decl_id,
                        link_name,
                        name,
                        name_span,
                        ty: resolved_ty,
                        ty_span,
                        is_exported,
                        init,
                    });
                    this.global_state.push(ResolveState::Unvisited);
                    this.global_has_type_annotation.push(has_ann);
                    this.decl_to_global[decl_id.index()] = Some(gid);
                    if !is_blank {
                        this.global_by_name.insert((pkg, name), gid);
                    }
                    Some(gid)
                });
                if let Some(gid) = created_gid {
                    self.move_deferred_item(MacroItemKey::Decl(decl_id), MacroItemKey::Global(gid));
                }
            }
        }
    }

    fn check_global_inits(&mut self) {
        let count = self.globals.len();
        for idx in 0..count {
            self.ensure_global_checked(GlobalId(idx as u32));
        }
    }

    pub(crate) fn ensure_global_checked(&mut self, gid: GlobalId) {
        if self.global_state[gid.index()] != ResolveState::Unvisited {
            return;
        }
        self.global_state[gid.index()] = ResolveState::Visiting;
        let prev_macro = self.active_macro_item.take();
        let prev_proof = self.active_proof_item.replace(MacroItemKey::Global(gid));
        let (final_ty, _discovered, inst_edges) = body::check_global_init(self, gid);
        self.active_macro_item = prev_macro;
        self.active_proof_item = prev_proof;
        if !inst_edges.is_empty() {
            self.global_inst_edges
                .entry(gid)
                .or_default()
                .extend(inst_edges);
        }
        if !self.global_has_type_annotation[gid.index()] {
            self.globals[gid.index()].ty = final_ty;
        } else if self.globals[gid.index()].ty == TyId::UNIT {
            self.globals[gid.index()].ty = TyId::ERROR;
        }
        self.global_state[gid.index()] = ResolveState::Done;
    }

    pub(crate) fn resolve_global_ty(&mut self, gid: GlobalId) -> TyId {
        if self.global_has_type_annotation[gid.index()] {
            return self.globals[gid.index()].ty;
        }
        match self.global_state[gid.index()] {
            ResolveState::Done => self.globals[gid.index()].ty,
            ResolveState::Visiting => TyId::ERROR,
            ResolveState::Unvisited => {
                self.ensure_global_checked(gid);
                self.globals[gid.index()].ty
            }
        }
    }

    /// Computes cross-package dependency-first and intra-package dependency-first
    /// topological initialization order for all package-level `var` globals,
    /// reporting elementary initialization cycles with `E0418`.
    fn compute_global_init_order(&mut self) {
        if self.globals.is_empty() || self.demand_driven {
            return;
        }
        let mut by_pkg: HashMap<PkgId, Vec<GlobalId>> = HashMap::new();
        for g in &self.globals {
            by_pkg.entry(g.pkg).or_default().push(g.id);
        }
        let pkg_order = self.pkg_dep_order.clone();
        for pkg in pkg_order {
            let Some(pkg_globals) = by_pkg.remove(&pkg) else {
                continue;
            };
            let k = pkg_globals.len();
            let mut local_idx: HashMap<GlobalId, usize> = HashMap::with_capacity(k);
            for (i, &gid) in pkg_globals.iter().enumerate() {
                local_idx.insert(gid, i);
            }

            let mut deps: Vec<Vec<usize>> = Vec::with_capacity(k);
            let mut dependents: Vec<Vec<usize>> = vec![Vec::new(); k];
            let mut in_degree: Vec<usize> = vec![0; k];
            for (u, &gid) in pkg_globals.iter().enumerate() {
                let d = self.collect_global_deps_in_pkg(pkg, gid, &local_idx);
                in_degree[u] = d.len();
                for &v in &d {
                    dependents[v].push(u);
                }
                deps.push(d);
            }

            let mut ready: BinaryHeap<Reverse<usize>> = BinaryHeap::new();
            for (u, &deg) in in_degree.iter().enumerate() {
                if deg == 0 {
                    ready.push(Reverse(u));
                }
            }

            let mut pkg_emitted = 0usize;
            while let Some(Reverse(v)) = ready.pop() {
                self.global_init_order.push(pkg_globals[v]);
                pkg_emitted += 1;
                for &u in &dependents[v] {
                    in_degree[u] -= 1;
                    if in_degree[u] == 0 {
                        ready.push(Reverse(u));
                    }
                }
            }

            if pkg_emitted < k {
                // Deterministic 3-color DFS extracting strictly elementary cycles.
                let mut state = vec![0u8; k];
                let mut stack: Vec<usize> = Vec::new();
                let mut reported_cycles: HashSet<Vec<usize>> = HashSet::new();

                fn dfs_cycles(
                    u: usize,
                    deps: &[Vec<usize>],
                    in_degree: &[usize],
                    state: &mut [u8],
                    stack: &mut Vec<usize>,
                    found: &mut Vec<Vec<usize>>,
                    reported: &mut HashSet<Vec<usize>>,
                ) {
                    state[u] = 1;
                    stack.push(u);
                    for &v in &deps[u] {
                        if in_degree[v] == 0 {
                            continue;
                        }
                        if state[v] == 1 {
                            if let Some(pos) = stack.iter().position(|&x| x == v) {
                                let mut cycle = stack[pos..].to_vec();
                                if let Some((min_pos, _)) =
                                    cycle.iter().enumerate().min_by_key(|&(_, &node)| node)
                                {
                                    cycle.rotate_left(min_pos);
                                }
                                if reported.insert(cycle.clone()) {
                                    found.push(cycle);
                                }
                            }
                        } else if state[v] == 0 {
                            dfs_cycles(v, deps, in_degree, state, stack, found, reported);
                        }
                    }
                    stack.pop();
                    state[u] = 2;
                }

                let mut cycles = Vec::new();
                for u in 0..k {
                    if in_degree[u] > 0 && state[u] == 0 {
                        dfs_cycles(
                            u,
                            &deps,
                            &in_degree,
                            &mut state,
                            &mut stack,
                            &mut cycles,
                            &mut reported_cycles,
                        );
                    }
                }

                for cycle in cycles {
                    let first_g = &self.globals[pkg_globals[cycle[0]].index()];
                    let first_name = self.interner.resolve(first_g.name).to_owned();
                    let first_span = first_g.name_span;
                    let mut chain_names: Vec<String> = cycle
                        .iter()
                        .map(|&idx| {
                            self.interner
                                .resolve(self.globals[pkg_globals[idx].index()].name)
                                .to_owned()
                        })
                        .collect();
                    chain_names.push(first_name.clone());
                    let mut diag = Diagnostic::error(format!(
                        "initialization cycle detected for global `{first_name}`: {}",
                        chain_names.join(" -> ")
                    ))
                    .with_code("E0418")
                    .with_label(first_span, "cyclic initialization starts here");
                    if cycle.len() > 1 {
                        let second_span = self.globals[pkg_globals[cycle[1]].index()].name_span;
                        diag = diag.with_secondary_label(second_span, "depends on this global");
                    }
                    self.diagnostics.push(diag);
                }
            }
        }
    }

    fn collect_global_deps_in_pkg(
        &mut self,
        pkg: PkgId,
        gid: GlobalId,
        local_idx: &HashMap<GlobalId, usize>,
    ) -> Vec<usize> {
        const MAX_VISITED_FUNC_INSTS: usize = 1024;

        let Some(init_expr) = self.globals[gid.index()].init else {
            return Vec::new();
        };

        let mut deps: HashSet<usize> = HashSet::new();
        let mut visited_funcs: HashSet<(FuncId, Vec<TyId>)> = HashSet::new();
        let mut func_queue: VecDeque<(FuncId, Vec<TyId>)> = VecDeque::new();

        self.walk_global_dep_expr(
            init_expr,
            &[],
            local_idx,
            &mut deps,
            &mut visited_funcs,
            &mut func_queue,
            MAX_VISITED_FUNC_INSTS,
        );

        while let Some((fid, targs)) = func_queue.pop_front() {
            if fid.index() >= self.functions.len() {
                continue;
            }
            let f_pkg = self.functions[fid.index()].pkg;
            let f_is_generic = !self.functions[fid.index()].type_params.is_empty();
            // Non-generic functions in imported packages cannot reference globals or types
            // of the importing package (package import graph is acyclic).
            if f_pkg != pkg && !f_is_generic {
                continue;
            }
            let Some(body) = self.functions[fid.index()].body else {
                continue;
            };
            self.walk_global_dep_stmt(
                body,
                &targs,
                local_idx,
                &mut deps,
                &mut visited_funcs,
                &mut func_queue,
                MAX_VISITED_FUNC_INSTS,
            );
        }

        let mut out: Vec<usize> = deps.into_iter().collect();
        out.sort_unstable();
        out
    }

    #[allow(clippy::too_many_arguments)]
    fn enqueue_global_dep_func(
        &self,
        fid: FuncId,
        args: Vec<TyId>,
        visited_funcs: &mut HashSet<(FuncId, Vec<TyId>)>,
        func_queue: &mut VecDeque<(FuncId, Vec<TyId>)>,
        max_visited: usize,
    ) {
        if fid.index() >= self.functions.len()
            || args.len() != self.functions[fid.index()].type_params.len()
            || visited_funcs.len() >= max_visited
        {
            return;
        }
        let key = (fid, args);
        if visited_funcs.insert(key.clone()) {
            func_queue.push_back(key);
        }
    }

    fn subst_dep_ty(&mut self, ty: TyId, targs: &[TyId]) -> Option<TyId> {
        if targs.is_empty() && !self.types.contains_param(ty) {
            return Some(ty);
        }
        let (sub, overflowed) =
            mink_types::subst::substitute_ty_checked(&mut self.types, ty, targs, &self.impls);
        if overflowed || !ty_is_concrete(&self.types, sub) {
            None
        } else {
            Some(sub)
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn walk_global_dep_stmt(
        &mut self,
        stmt_id: StmtId,
        targs: &[TyId],
        local_idx: &HashMap<GlobalId, usize>,
        deps: &mut HashSet<usize>,
        visited_funcs: &mut HashSet<(FuncId, Vec<TyId>)>,
        func_queue: &mut VecDeque<(FuncId, Vec<TyId>)>,
        max_visited: usize,
    ) {
        match self.ast.stmt_kind(stmt_id) {
            StmtKind::ShortVarDecl { init, .. } => {
                self.walk_global_dep_expr(
                    init,
                    targs,
                    local_idx,
                    deps,
                    visited_funcs,
                    func_queue,
                    max_visited,
                );
            }
            StmtKind::MultiShortVarDecl { values, .. } => {
                for &v in self.ast.expr_slice(values) {
                    self.walk_global_dep_expr(
                        v,
                        targs,
                        local_idx,
                        deps,
                        visited_funcs,
                        func_queue,
                        max_visited,
                    );
                }
            }
            StmtKind::VarDecl { init, .. } => {
                if let Some(e) = init {
                    self.walk_global_dep_expr(
                        e,
                        targs,
                        local_idx,
                        deps,
                        visited_funcs,
                        func_queue,
                        max_visited,
                    );
                }
            }
            StmtKind::Const { .. }
            | StmtKind::Break(_)
            | StmtKind::Continue(_)
            | StmtKind::MacroCall { .. }
            | StmtKind::Error => {}
            StmtKind::Assign { target, value } | StmtKind::CompoundAssign { target, value, .. } => {
                self.walk_global_dep_expr(
                    target,
                    targs,
                    local_idx,
                    deps,
                    visited_funcs,
                    func_queue,
                    max_visited,
                );
                self.walk_global_dep_expr(
                    value,
                    targs,
                    local_idx,
                    deps,
                    visited_funcs,
                    func_queue,
                    max_visited,
                );
            }
            StmtKind::MultiAssign { targets, values } => {
                for &t in self.ast.expr_slice(targets) {
                    self.walk_global_dep_expr(
                        t,
                        targs,
                        local_idx,
                        deps,
                        visited_funcs,
                        func_queue,
                        max_visited,
                    );
                }
                for &v in self.ast.expr_slice(values) {
                    self.walk_global_dep_expr(
                        v,
                        targs,
                        local_idx,
                        deps,
                        visited_funcs,
                        func_queue,
                        max_visited,
                    );
                }
            }
            StmtKind::Expr(e) | StmtKind::Go { expr: e } | StmtKind::Defer { expr: e } => {
                self.walk_global_dep_expr(
                    e,
                    targs,
                    local_idx,
                    deps,
                    visited_funcs,
                    func_queue,
                    max_visited,
                );
            }
            StmtKind::Send { chan, value } => {
                self.walk_global_dep_expr(
                    chan,
                    targs,
                    local_idx,
                    deps,
                    visited_funcs,
                    func_queue,
                    max_visited,
                );
                self.walk_global_dep_expr(
                    value,
                    targs,
                    local_idx,
                    deps,
                    visited_funcs,
                    func_queue,
                    max_visited,
                );
            }
            StmtKind::Return(opt) => {
                if let Some(e) = opt {
                    self.walk_global_dep_expr(
                        e,
                        targs,
                        local_idx,
                        deps,
                        visited_funcs,
                        func_queue,
                        max_visited,
                    );
                }
            }
            StmtKind::Block(stmts) => {
                for &s in self.ast.stmt_slice(stmts) {
                    self.walk_global_dep_stmt(
                        s,
                        targs,
                        local_idx,
                        deps,
                        visited_funcs,
                        func_queue,
                        max_visited,
                    );
                }
            }
            StmtKind::If {
                cond,
                then_block,
                else_branch,
            } => {
                self.walk_global_dep_expr(
                    cond,
                    targs,
                    local_idx,
                    deps,
                    visited_funcs,
                    func_queue,
                    max_visited,
                );
                self.walk_global_dep_stmt(
                    then_block,
                    targs,
                    local_idx,
                    deps,
                    visited_funcs,
                    func_queue,
                    max_visited,
                );
                if let Some(eb) = else_branch {
                    self.walk_global_dep_stmt(
                        eb,
                        targs,
                        local_idx,
                        deps,
                        visited_funcs,
                        func_queue,
                        max_visited,
                    );
                }
            }
            StmtKind::Match { scrutinee, arms } => {
                self.walk_global_dep_expr(
                    scrutinee,
                    targs,
                    local_idx,
                    deps,
                    visited_funcs,
                    func_queue,
                    max_visited,
                );
                for &arm_id in self.ast.match_arm_slice(arms) {
                    if let Some(guard) = self.ast.match_arms.guard()[arm_id.index()] {
                        self.walk_global_dep_expr(
                            guard,
                            targs,
                            local_idx,
                            deps,
                            visited_funcs,
                            func_queue,
                            max_visited,
                        );
                    }
                    let arm_body = self.ast.match_arms.body()[arm_id.index()];
                    self.walk_global_dep_stmt(
                        arm_body,
                        targs,
                        local_idx,
                        deps,
                        visited_funcs,
                        func_queue,
                        max_visited,
                    );
                }
            }
            StmtKind::Select { arms } => {
                for &arm_id in self.ast.select_arm_slice(arms) {
                    match self.ast.select_arms.kind()[arm_id.index()] {
                        SelectArmKind::Recv { chan, .. } => {
                            self.walk_global_dep_expr(
                                chan,
                                targs,
                                local_idx,
                                deps,
                                visited_funcs,
                                func_queue,
                                max_visited,
                            );
                        }
                        SelectArmKind::Send { chan, value } => {
                            self.walk_global_dep_expr(
                                chan,
                                targs,
                                local_idx,
                                deps,
                                visited_funcs,
                                func_queue,
                                max_visited,
                            );
                            self.walk_global_dep_expr(
                                value,
                                targs,
                                local_idx,
                                deps,
                                visited_funcs,
                                func_queue,
                                max_visited,
                            );
                        }
                        SelectArmKind::Default => {}
                    }
                    let arm_body = self.ast.select_arms.body()[arm_id.index()];
                    self.walk_global_dep_stmt(
                        arm_body,
                        targs,
                        local_idx,
                        deps,
                        visited_funcs,
                        func_queue,
                        max_visited,
                    );
                }
            }
            StmtKind::For {
                init,
                cond,
                post,
                body,
            } => {
                if let Some(i) = init {
                    self.walk_global_dep_stmt(
                        i,
                        targs,
                        local_idx,
                        deps,
                        visited_funcs,
                        func_queue,
                        max_visited,
                    );
                }
                if let Some(c) = cond {
                    self.walk_global_dep_expr(
                        c,
                        targs,
                        local_idx,
                        deps,
                        visited_funcs,
                        func_queue,
                        max_visited,
                    );
                }
                if let Some(p) = post {
                    self.walk_global_dep_stmt(
                        p,
                        targs,
                        local_idx,
                        deps,
                        visited_funcs,
                        func_queue,
                        max_visited,
                    );
                }
                self.walk_global_dep_stmt(
                    body,
                    targs,
                    local_idx,
                    deps,
                    visited_funcs,
                    func_queue,
                    max_visited,
                );
            }
            StmtKind::ForRange { iter, body, .. } => {
                self.walk_global_dep_expr(
                    iter,
                    targs,
                    local_idx,
                    deps,
                    visited_funcs,
                    func_queue,
                    max_visited,
                );
                self.walk_global_dep_stmt(
                    body,
                    targs,
                    local_idx,
                    deps,
                    visited_funcs,
                    func_queue,
                    max_visited,
                );
            }
            StmtKind::Labeled { body, .. } => {
                self.walk_global_dep_stmt(
                    body,
                    targs,
                    local_idx,
                    deps,
                    visited_funcs,
                    func_queue,
                    max_visited,
                );
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn walk_global_dep_expr(
        &mut self,
        eid: ExprId,
        targs: &[TyId],
        local_idx: &HashMap<GlobalId, usize>,
        deps: &mut HashSet<usize>,
        visited_funcs: &mut HashSet<(FuncId, Vec<TyId>)>,
        func_queue: &mut VecDeque<(FuncId, Vec<TyId>)>,
        max_visited: usize,
    ) {
        // 1. Direct global reference (same-pkg read/write/addr/call or pkg-qualified).
        if let Some(Resolution::Global(h)) = self.expr_resolutions[eid.index()]
            && let Some(&v) = local_idx.get(&h)
        {
            deps.insert(v);
        }

        // 2. Field-index call indexing by one or more globals (`s.FnSlice[G1[G2]](x)`).
        if let Some(fic) = &self.expr_field_index_calls[eid.index()] {
            fic.index_expr.visit_globals(&mut |h| {
                if let Some(&v) = local_idx.get(&h) {
                    deps.insert(v);
                }
            });
        }

        // 2b. Disambiguated 1-arg index instantiation (`Items[G1[G2]].Field`, `Handlers[G](x)`).
        if let Some(idx_inst) = &self.expr_index_insts[eid.index()] {
            idx_inst.index_expr.visit_globals(&mut |h| {
                if let Some(&v) = local_idx.get(&h) {
                    deps.insert(v);
                }
            });
        }

        // 3. Closure literal: enqueue closure body so globals read/called inside are tracked.
        if let Some(cfid) = self.expr_closures[eid.index()] {
            self.enqueue_global_dep_func(
                cfid,
                targs.to_vec(),
                visited_funcs,
                func_queue,
                max_visited,
            );
        }

        // 4. Direct function reference (`Call`, first-class fn value `var F = helper`).
        if let Some(Resolution::Func(fid)) = self.expr_resolutions[eid.index()] {
            let raw_targs = self.expr_call_type_args[eid.index()].clone();
            if raw_targs.len() == self.functions[fid.index()].type_params.len() {
                let mut sub_targs = Vec::with_capacity(raw_targs.len());
                let mut ok = true;
                for t in raw_targs {
                    if let Some(st) = self.subst_dep_ty(t, targs) {
                        sub_targs.push(st);
                    } else {
                        ok = false;
                        break;
                    }
                }
                if ok {
                    self.enqueue_global_dep_func(
                        fid,
                        sub_targs,
                        visited_funcs,
                        func_queue,
                        max_visited,
                    );
                }
            }
        }

        // 5. Method calls (direct & bounded generic interface methods).
        if let Some(mc) = self.expr_method_calls[eid.index()] {
            match mc.dispatch {
                MethodDispatch::Direct(fid) => {
                    let raw_targs = self.expr_call_type_args[eid.index()].clone();
                    if raw_targs.len() == self.functions[fid.index()].type_params.len() {
                        let mut sub_targs = Vec::with_capacity(raw_targs.len());
                        let mut ok = true;
                        for t in raw_targs {
                            if let Some(st) = self.subst_dep_ty(t, targs) {
                                sub_targs.push(st);
                            } else {
                                ok = false;
                                break;
                            }
                        }
                        if ok {
                            self.enqueue_global_dep_func(
                                fid,
                                sub_targs,
                                visited_funcs,
                                func_queue,
                                max_visited,
                            );
                        }
                    }
                }
                MethodDispatch::InterfaceBound {
                    param_ty,
                    interface,
                    method_idx,
                } => {
                    if let Some(concrete_self) = self.subst_dep_ty(param_ty, targs) {
                        let raw_mtargs = self.expr_call_type_args[eid.index()].clone();
                        let mut sub_mtargs = Vec::with_capacity(raw_mtargs.len());
                        let mut ok = true;
                        for t in raw_mtargs {
                            if let Some(st) = self.subst_dep_ty(t, targs) {
                                sub_mtargs.push(st);
                            } else {
                                ok = false;
                                break;
                            }
                        }
                        if ok {
                            let (imatch, _) = self.find_interface_impl_with_depth_flag(
                                concrete_self,
                                interface,
                                &[],
                                None,
                            );
                            if let Some(iface::ImplMatch::Impl {
                                impl_id,
                                type_args: matched,
                            }) = imatch
                            {
                                let imp = &self.impls[impl_id.index()];
                                let m_idx = method_idx as usize;
                                if let Some(&mfid) = imp.method_funcs.get(m_idx) {
                                    let is_default =
                                        imp.method_is_default.get(m_idx).copied().unwrap_or(false);
                                    let mut callee_args = if is_default {
                                        vec![concrete_self]
                                    } else {
                                        matched
                                    };
                                    callee_args.extend(sub_mtargs);
                                    self.enqueue_global_dep_func(
                                        mfid,
                                        callee_args,
                                        visited_funcs,
                                        func_queue,
                                        max_visited,
                                    );
                                }
                            }
                        }
                    }
                }
                MethodDispatch::Dynamic { .. } => {}
            }
        }

        // 6. `std/fmt` `Stringer` conversions.
        if let Some(fmt_info) = self.expr_fmt_calls[eid.index()].clone() {
            for conv in fmt_info.arg_convs {
                match conv {
                    FmtArgConv::StringerDirect {
                        func, type_args, ..
                    } => {
                        let mut sub = Vec::with_capacity(type_args.len());
                        let mut ok = true;
                        for t in type_args {
                            if let Some(st) = self.subst_dep_ty(t, targs) {
                                sub.push(st);
                            } else {
                                ok = false;
                                break;
                            }
                        }
                        if ok {
                            self.enqueue_global_dep_func(
                                func,
                                sub,
                                visited_funcs,
                                func_queue,
                                max_visited,
                            );
                        }
                    }
                    FmtArgConv::StringerBound {
                        param_ty,
                        interface,
                        ..
                    } => {
                        if let Some(concrete_self) = self.subst_dep_ty(param_ty, targs) {
                            let (imatch, _) = self.find_interface_impl_with_depth_flag(
                                concrete_self,
                                interface,
                                &[],
                                None,
                            );
                            if let Some(iface::ImplMatch::Impl {
                                impl_id,
                                type_args: matched,
                            }) = imatch
                            {
                                let imp = &self.impls[impl_id.index()];
                                if let Some(&mfid) = imp.method_funcs.first() {
                                    let is_default =
                                        imp.method_is_default.first().copied().unwrap_or(false);
                                    let callee_args = if is_default {
                                        vec![concrete_self]
                                    } else {
                                        matched
                                    };
                                    self.enqueue_global_dep_func(
                                        mfid,
                                        callee_args,
                                        visited_funcs,
                                        func_queue,
                                        max_visited,
                                    );
                                }
                            }
                        }
                    }
                    FmtArgConv::String
                    | FmtArgConv::Bool
                    | FmtArgConv::SignedInt
                    | FmtArgConv::UnsignedInt
                    | FmtArgConv::Float
                    | FmtArgConv::StringerDynamic { .. } => {}
                }
            }
        }

        // 7. Dynamic interface boxing: any method on the boxed impl (or super-impls)
        //    may be called dynamically during global initialization (e.g. `pkgA.Call(MyG{})`).
        if let Some(InterfaceCoercion::Box {
            interface,
            concrete_ty,
            ..
        }) = self.expr_interface_coercions[eid.index()]
            && let Some(concrete) = self.subst_dep_ty(concrete_ty, targs)
        {
            let mut ifaces = vec![interface];
            ifaces.extend(
                self.interfaces[interface.index()]
                    .all_super_interfaces
                    .iter()
                    .copied(),
            );
            for iid in ifaces {
                let (imatch, _) =
                    self.find_interface_impl_with_depth_flag(concrete, iid, &[], None);
                if let Some(iface::ImplMatch::Impl {
                    impl_id,
                    type_args: matched,
                }) = imatch
                {
                    let methods: Vec<(FuncId, bool)> = {
                        let imp = &self.impls[impl_id.index()];
                        imp.method_funcs
                            .iter()
                            .enumerate()
                            .map(|(i, &f)| {
                                (f, imp.method_is_default.get(i).copied().unwrap_or(false))
                            })
                            .collect()
                    };
                    for (mfid, is_default) in methods {
                        let callee_args = if is_default {
                            vec![concrete]
                        } else {
                            matched.clone()
                        };
                        self.enqueue_global_dep_func(
                            mfid,
                            callee_args,
                            visited_funcs,
                            func_queue,
                            max_visited,
                        );
                    }
                }
            }
        }

        // 8. Recurse into child expressions (exhaustive match over ExprKind).
        match self.ast.expr_kind(eid) {
            ExprKind::IntLit(_)
            | ExprKind::FloatLit(_)
            | ExprKind::BoolLit(_)
            | ExprKind::RuneLit(_)
            | ExprKind::StrLit(_)
            | ExprKind::Ident(_)
            | ExprKind::SelfValue
            | ExprKind::SelfType
            | ExprKind::Closure { .. }
            | ExprKind::MacroCall { .. }
            | ExprKind::Error => {}
            ExprKind::Quote { parts, .. } => {
                for &pid in self.ast.quote_part_slice(parts) {
                    if let mink_ast::QuotePartKind::Unquote(expr) = self.ast.quote_part_kind(pid) {
                        self.walk_global_dep_expr(
                            expr,
                            targs,
                            local_idx,
                            deps,
                            visited_funcs,
                            func_queue,
                            max_visited,
                        );
                    }
                }
            }
            ExprKind::GenericInst { base, .. }
            | ExprKind::Field { base, .. }
            | ExprKind::TupleIndex { base, .. } => {
                self.walk_global_dep_expr(
                    base,
                    targs,
                    local_idx,
                    deps,
                    visited_funcs,
                    func_queue,
                    max_visited,
                );
            }
            ExprKind::Tuple(elems)
            | ExprKind::SliceLit { elems, .. }
            | ExprKind::ArrayLit { elems, .. }
            | ExprKind::TypeConv { args: elems, .. } => {
                for &el in self.ast.expr_slice(elems) {
                    self.walk_global_dep_expr(
                        el,
                        targs,
                        local_idx,
                        deps,
                        visited_funcs,
                        func_queue,
                        max_visited,
                    );
                }
            }
            ExprKind::StructLit { fields, .. } => {
                for &fid in self.ast.field_init_slice(fields) {
                    let val = self.ast.field_inits.value()[fid.index()];
                    self.walk_global_dep_expr(
                        val,
                        targs,
                        local_idx,
                        deps,
                        visited_funcs,
                        func_queue,
                        max_visited,
                    );
                }
            }
            ExprKind::ArrayRepeat { value, .. } => {
                self.walk_global_dep_expr(
                    value,
                    targs,
                    local_idx,
                    deps,
                    visited_funcs,
                    func_queue,
                    max_visited,
                );
            }
            ExprKind::MapLit { entries, .. } => {
                for &meid in self.ast.map_entry_slice(entries) {
                    let k = self.ast.map_entries.key()[meid.index()];
                    let v = self.ast.map_entries.value()[meid.index()];
                    self.walk_global_dep_expr(
                        k,
                        targs,
                        local_idx,
                        deps,
                        visited_funcs,
                        func_queue,
                        max_visited,
                    );
                    self.walk_global_dep_expr(
                        v,
                        targs,
                        local_idx,
                        deps,
                        visited_funcs,
                        func_queue,
                        max_visited,
                    );
                }
            }
            ExprKind::Make { cap, .. } => {
                if let Some(c) = cap {
                    self.walk_global_dep_expr(
                        c,
                        targs,
                        local_idx,
                        deps,
                        visited_funcs,
                        func_queue,
                        max_visited,
                    );
                }
            }
            ExprKind::Index { base, index } => {
                self.walk_global_dep_expr(
                    base,
                    targs,
                    local_idx,
                    deps,
                    visited_funcs,
                    func_queue,
                    max_visited,
                );
                self.walk_global_dep_expr(
                    index,
                    targs,
                    local_idx,
                    deps,
                    visited_funcs,
                    func_queue,
                    max_visited,
                );
            }
            ExprKind::Slice { base, low, high } => {
                self.walk_global_dep_expr(
                    base,
                    targs,
                    local_idx,
                    deps,
                    visited_funcs,
                    func_queue,
                    max_visited,
                );
                if let Some(lo) = low {
                    self.walk_global_dep_expr(
                        lo,
                        targs,
                        local_idx,
                        deps,
                        visited_funcs,
                        func_queue,
                        max_visited,
                    );
                }
                if let Some(hi) = high {
                    self.walk_global_dep_expr(
                        hi,
                        targs,
                        local_idx,
                        deps,
                        visited_funcs,
                        func_queue,
                        max_visited,
                    );
                }
            }
            ExprKind::MethodCall { receiver, args, .. } => {
                self.walk_global_dep_expr(
                    receiver,
                    targs,
                    local_idx,
                    deps,
                    visited_funcs,
                    func_queue,
                    max_visited,
                );
                for &a in self.ast.expr_slice(args) {
                    self.walk_global_dep_expr(
                        a,
                        targs,
                        local_idx,
                        deps,
                        visited_funcs,
                        func_queue,
                        max_visited,
                    );
                }
            }
            ExprKind::Call { callee, args } => {
                self.walk_global_dep_expr(
                    callee,
                    targs,
                    local_idx,
                    deps,
                    visited_funcs,
                    func_queue,
                    max_visited,
                );
                for &a in self.ast.expr_slice(args) {
                    self.walk_global_dep_expr(
                        a,
                        targs,
                        local_idx,
                        deps,
                        visited_funcs,
                        func_queue,
                        max_visited,
                    );
                }
            }
            ExprKind::Unary { operand, .. }
            | ExprKind::Recv(operand)
            | ExprKind::Try(operand)
            | ExprKind::Spread(operand) => {
                self.walk_global_dep_expr(
                    operand,
                    targs,
                    local_idx,
                    deps,
                    visited_funcs,
                    func_queue,
                    max_visited,
                );
            }
            ExprKind::Binary { lhs, rhs, .. } => {
                self.walk_global_dep_expr(
                    lhs,
                    targs,
                    local_idx,
                    deps,
                    visited_funcs,
                    func_queue,
                    max_visited,
                );
                self.walk_global_dep_expr(
                    rhs,
                    targs,
                    local_idx,
                    deps,
                    visited_funcs,
                    func_queue,
                    max_visited,
                );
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

        let is_root = self.is_macro_root(decl_id);
        if let Some(ow) = inherent_owner {
            if let Some(prev_ids) = self.inherent_methods.get(&(ow, name)) {
                let new_impl_tparams = enclosing_scope.params.len();
                let dup_id = prev_ids.iter().copied().find(|&prev_id| {
                    let prev = &self.functions[prev_id.index()];
                    match (prev.owner_ty, owner_ty) {
                        (Some(pt), Some(nt)) => {
                            prev.impl_type_param_count == new_impl_tparams
                                && mink_types::subst::match_impl_target(
                                    &self.types,
                                    pt,
                                    nt,
                                    prev.impl_type_param_count,
                                )
                                .is_some()
                                && mink_types::subst::match_impl_target(
                                    &self.types,
                                    nt,
                                    pt,
                                    new_impl_tparams,
                                )
                                .is_some()
                        }
                        (None, None) => true,
                        _ => false,
                    }
                });
                if let Some(prev_id) = dup_id {
                    let prev_decl = self.functions[prev_id.index()].decl;
                    let prev_span = self.functions[prev_id.index()].name_span;
                    if self.header_stripping {
                        self.duplicate_decls.insert(prev_decl);
                        self.duplicate_decls.insert(decl_id);
                    }
                    self.with_deferred_item(MacroItemKey::Func(prev_id), |this| {
                        let mname = this.interner.resolve(name);
                        let tname = this.interner.resolve(this.owner_name(ow));
                        this.diagnostics.push(
                            Diagnostic::error(format!("duplicate method `{mname}` on `{tname}`"))
                                .with_code("E0200")
                                .with_label(name_span, "redefined here")
                                .with_secondary_label(prev_span, "previous definition here"),
                        );
                    });
                    return None;
                }
            }
        } else if impl_id.is_none()
            && !is_root
            && let Some(&prev_id) = self.func_by_name.get(&(pkg, name))
        {
            let prev_decl = self.functions[prev_id.index()].decl;
            let prev_span = self.functions[prev_id.index()].name_span;
            if self.header_stripping {
                self.duplicate_decls.insert(prev_decl);
                self.duplicate_decls.insert(decl_id);
            }
            self.with_deferred_item(MacroItemKey::Func(prev_id), |this| {
                let fn_name = this.interner.resolve(name);
                this.diagnostics.push(
                    Diagnostic::error(format!("duplicate function `{fn_name}`"))
                        .with_code("E0200")
                        .with_label(name_span, format!("`{fn_name}` redefined here"))
                        .with_secondary_label(prev_span, "previous definition here"),
                );
            });
            return None;
        }

        let impl_type_param_count = enclosing_scope.params.len();
        let fn_tparams = self.resolve_type_params(pkg, type_params, impl_type_param_count as u32);
        for fn_tp in &fn_tparams {
            if fn_tp.name == self.self_sym {
                self.diagnostics.push(
                    Diagnostic::error("type parameter cannot be named `Self`")
                        .with_code("E0259")
                        .with_label(fn_tp.span, "`Self` is a reserved type name"),
                );
            } else if let Some(enc) = enclosing_scope.params.iter().find(|p| p.name == fn_tp.name) {
                let s = self.interner.resolve(fn_tp.name);
                self.diagnostics.push(
                    Diagnostic::error(format!(
                        "type parameter `{s}` shadows type parameter from enclosing `impl`"
                    ))
                    .with_code("E0259")
                    .with_label(fn_tp.span, "shadows enclosing type parameter")
                    .with_secondary_label(enc.span, "enclosing type parameter declared here"),
                );
            }
        }
        let mut all_tparams = enclosing_scope.params.clone();
        all_tparams.extend(fn_tparams);

        let fn_scope = TypeScope {
            pkg,
            params: all_tparams.clone(),
            self_ty: enclosing_scope.self_ty,
            impl_interface: enclosing_scope.impl_interface,
            assoc_map: enclosing_scope.assoc_map.clone(),
            local_consts: HashMap::new(),
        };

        let mut seen_params: HashMap<(Symbol, SyntaxContext), Span> = HashMap::new();
        let mut param_sigs = Vec::new();
        let mut variadic_elem: Option<TyId> = None;
        let param_ids: Vec<_> = self.ast.param_slice(params).to_vec();
        let param_len = param_ids.len();
        for (i, pid) in param_ids.into_iter().enumerate() {
            let pname = self.ast.params.name()[pid.index()];
            let pname_span = self.ast.params.name_span()[pid.index()];
            let pctx = self.ast.params.context()[pid.index()];
            let pty_id = self.ast.params.ty()[pid.index()];
            let is_var = self.ast.params.is_variadic()[pid.index()];
            let raw_ty = self.resolve_type(pty_id, &fn_scope);
            let pty = if is_var {
                if i + 1 != param_len {
                    self.diagnostics.push(
                        Diagnostic::error(
                            "variadic parameter must be the last parameter in a function signature",
                        )
                        .with_code("E0299")
                        .with_label(
                            self.ast.params.span()[pid.index()],
                            "variadic parameter must be last",
                        ),
                    );
                } else {
                    variadic_elem = Some(raw_ty);
                }
                if raw_ty == TyId::ERROR {
                    TyId::ERROR
                } else {
                    self.types.slice_ty(raw_ty)
                }
            } else {
                raw_ty
            };

            if pname != self.underscore_sym {
                if let Some(&prev_span) = seen_params.get(&(pname, pctx)) {
                    let s = self.interner.resolve(pname);
                    self.diagnostics.push(
                        Diagnostic::error(format!("duplicate parameter `{s}`"))
                            .with_code("E0201")
                            .with_label(pname_span, "duplicate parameter name")
                            .with_secondary_label(prev_span, "first declared here"),
                    );
                } else {
                    seen_params.insert((pname, pctx), pname_span);
                }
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

        let link_name = if let Some(ow) = inherent_owner {
            let base_link = format!(
                "{}__{}",
                self.interner.resolve(self.owner_name(ow)),
                self.interner.resolve(name)
            );
            mink_types::qualify_link_name(pkg, self.pkg_import_path(pkg), &base_link)
        } else if let Some(iid) = impl_id {
            let target_mangled = owner_ty
                .map(|t| {
                    self.types.mangle(
                        t,
                        &self.structs,
                        &self.enums,
                        &self.newtypes,
                        &self.interfaces,
                        &self.ast.packages,
                        self.interner,
                    )
                })
                .unwrap_or_else(|| format!("impl{}", iid.0));
            let method_name = self.interner.resolve(name);
            if let Some(iface_id) = enclosing_scope.impl_interface {
                let iface_def = &self.interfaces[iface_id.index()];
                mink_types::qualify_impl_method_link_name(
                    iface_def.pkg,
                    self.pkg_import_path(iface_def.pkg),
                    self.interner.resolve(iface_def.name),
                    &target_mangled,
                    method_name,
                )
            } else {
                mink_types::qualify_impl_method_link_name(
                    pkg,
                    self.pkg_import_path(pkg),
                    &format!("impl{}", iid.0),
                    &target_mangled,
                    method_name,
                )
            }
        } else {
            mink_types::qualify_link_name(
                pkg,
                self.pkg_import_path(pkg),
                self.interner.resolve(name),
            )
        };

        let id = FuncId(self.functions.len() as u32);
        self.validate_non_extern_attrs(decl_id);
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
            variadic_elem,
            return_ty,
            return_span,
            body: Some(body_stmt),
            extern_info: None,
            is_closure: false,
            captures: Vec::new(),
        });
        if let Some(ow) = inherent_owner {
            self.inherent_methods
                .entry((ow, name))
                .or_default()
                .push(id);
        } else if impl_id.is_none() && !is_root {
            self.func_by_name.insert((pkg, name), id);
        }
        self.decl_to_func[decl_id.index()] = Some(id);
        self.func_locals.push(Vec::new());
        Some(id)
    }

    pub(crate) fn resolve_type_in_pkg(
        &mut self,
        ty_id: TypeId,
        from_pkg: PkgId,
        target_pkg: PkgId,
        name: Symbol,
        args: Vec<TyId>,
        active_params: &[TypeParamDef],
    ) -> TyId {
        let span = self.ast.type_span(ty_id);
        if let Some(&iid) = self.interface_by_name.get(&(target_pkg, name)) {
            self.record_macro_dep(MacroItemKey::Interface(iid));
            self.type_resolutions[ty_id.index()] = Some(TypeResolution::Interface(iid));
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
            if self.defer_interface_object_safety {
                if let Some(owner_iid) = self.current_resolving_interface {
                    let owner_key = self
                        .active_macro_item
                        .or(self.active_proof_item)
                        .unwrap_or(MacroItemKey::Interface(owner_iid));
                    self.deferred_iface_value_refs.push(DeferredIfaceValueRef {
                        owner_key,
                        ty_id,
                        iface: iid,
                        name,
                        trial_id: self.active_trial_id,
                    });
                }
            } else if !self.interfaces[iid.index()].object_safe {
                self.emit_non_object_safe_error(ty_id, iid, name);
                return TyId::ERROR;
            }
            let ty = self.types.interface_ty(iid);
            self.type_tys[ty_id.index()] = ty;
            return ty;
        }

        if let Some(&aid) = self.alias_by_name.get(&(target_pkg, name)) {
            self.record_macro_dep(MacroItemKey::TypeAlias(aid));
            self.check_exported(from_pkg, target_pkg, name, span, "type alias");
            let prev_defer = self.defer_interface_object_safety;
            self.defer_interface_object_safety = true;
            let raw_target = self.ensure_alias_resolved(aid);
            self.defer_interface_object_safety = prev_defer;

            let expected_n = self.type_aliases[aid.index()].type_params.len();
            if args.len() != expected_n {
                let other = self.interner.resolve(name);
                self.diagnostics.push(
                    Diagnostic::error(format!(
                        "type alias `{other}` expects {expected_n} type argument(s), found {}",
                        args.len()
                    ))
                    .with_code("E0242")
                    .with_label(span, format!("expected {expected_n} type argument(s)")),
                );
                return TyId::ERROR;
            }
            if self.header_stripping && self.deferred_pre_impl_aliases.contains(&aid) {
                if self.defer_pre_impl_nominal {
                    self.record_deferred_pre_impl_hit();
                }
                if self.defer_const_assoc {
                    self.hit_deferred_const_assoc = true;
                }
                self.hit_deferred_pre_impl_alias = true;
                if headers::ty_contains_error(&self.types, raw_target) {
                    return TyId::ERROR;
                }
            }
            if args.contains(&TyId::ERROR) || raw_target == TyId::ERROR {
                return TyId::ERROR;
            }

            let alias_tparams = self.type_aliases[aid.index()].type_params.clone();
            self.check_or_defer_type_bounds(&alias_tparams, &args, span, active_params);
            for (tp, &arg_ty) in alias_tparams.iter().zip(&args) {
                if arg_ty != TyId::ERROR && self.types.contains_param(arg_ty) {
                    for &bound_iid in &tp.bounds {
                        self.record_bound_proof(arg_ty, bound_iid, span);
                    }
                }
            }
            if let Some(alias_proofs) = self.alias_bound_proofs.get(&aid).cloned() {
                for (raw_base, dep_iface, _) in alias_proofs {
                    let sub_base = if args.is_empty() {
                        raw_base
                    } else {
                        let (sub, ov) = mink_types::subst::substitute_ty_checked(
                            &mut self.types,
                            raw_base,
                            &args,
                            &self.impls,
                        );
                        if ov || sub == TyId::ERROR {
                            continue;
                        }
                        if ty_contains_deferred_array(&self.types, sub) {
                            if self.impls_collected && self.defer_const_assoc {
                                self.hit_deferred_const_assoc = true;
                            }
                            sub
                        } else if self.impls_collected
                            && iface::ty_contains_any_assoc(&self.types, sub)
                        {
                            let (norm, norm_ov) =
                                self.normalize_concrete_assoc_ty(sub, span, false, false, false);
                            if norm_ov || norm == TyId::ERROR {
                                continue;
                            }
                            norm
                        } else {
                            sub
                        }
                    };
                    if self.impls_collected
                        && self.defer_const_assoc
                        && ty_contains_deferred_array(&self.types, sub_base)
                    {
                        self.hit_deferred_const_assoc = true;
                    }
                    self.record_bound_proof(sub_base, dep_iface, span);
                }
            }

            let expanded = if args.is_empty() {
                if self.impls_collected {
                    if iface::ty_contains_any_assoc(&self.types, raw_target)
                        && ty_contains_deferred_array(&self.types, raw_target)
                    {
                        if self.defer_const_assoc {
                            self.hit_deferred_const_assoc = true;
                            return TyId::ERROR;
                        }
                        let other = self.interner.resolve(name);
                        self.diagnostics.push(
                            Diagnostic::error(format!(
                                "type alias `{other}` depends on a cyclic or unresolved array length"
                            ))
                            .with_code("E0257")
                            .with_label(
                                span,
                                "cyclic or unresolved array length in associated type",
                            ),
                        );
                        return TyId::ERROR;
                    }
                    let (norm, overflowed) =
                        self.normalize_concrete_assoc_ty(raw_target, span, true, true, true);
                    if overflowed {
                        return TyId::ERROR;
                    }
                    norm
                } else if self.defer_assoc_resolution {
                    let (norm, overflowed) =
                        self.normalize_concrete_assoc_ty(raw_target, span, false, false, true);
                    if overflowed
                        || iface::ty_contains_unresolved_assoc(&self.types, norm, None, None)
                    {
                        self.record_deferred_pre_impl_hit();
                        return TyId::ERROR;
                    }
                    norm
                } else {
                    raw_target
                }
            } else {
                let raw_has_assoc = self.ty_has_any_assoc_cached(raw_target);
                if self.impls_collected
                    && self.defer_const_assoc
                    && raw_has_assoc
                    && (ty_contains_deferred_array(&self.types, raw_target)
                        || args
                            .iter()
                            .any(|&a| ty_contains_deferred_array(&self.types, a)))
                {
                    self.hit_deferred_const_assoc = true;
                    return TyId::ERROR;
                }
                let is_identity_subst = !raw_has_assoc
                    && args.len() == alias_tparams.len()
                    && args
                        .iter()
                        .zip(&alias_tparams)
                        .enumerate()
                        .all(|(i, (&a, tp))| {
                            matches!(
                                self.types.kind(a),
                                TyKind::Param(idx, sym) if *idx as usize == i && *sym == tp.name
                            )
                        });
                let mut used_impls = Vec::new();
                let (sub, overflowed) = if is_identity_subst {
                    (raw_target, false)
                } else if self.demand_driven && self.impls_collected {
                    mink_types::subst::substitute_ty_checked_with_impls(
                        &mut self.types,
                        raw_target,
                        &args,
                        &self.impls,
                        &mut used_impls,
                    )
                } else {
                    mink_types::subst::substitute_ty_checked(
                        &mut self.types,
                        raw_target,
                        &args,
                        &self.impls,
                    )
                };
                if self.demand_driven && self.impls_collected {
                    for imp_id in used_impls {
                        self.record_macro_dep(MacroItemKey::Impl(imp_id));
                    }
                }
                if overflowed {
                    let other = self.interner.resolve(name);
                    self.diagnostics.push(
                        Diagnostic::error(format!(
                            "type alias `{other}` exceeded associated-type substitution limit"
                        ))
                        .with_code("E0257")
                        .with_label(span, "cyclic or excessively deep type alias expansion"),
                    );
                    return TyId::ERROR;
                }
                let sub_has_assoc = self.ty_has_any_assoc_cached(sub);
                if self.defer_assoc_resolution
                    && sub_has_assoc
                    && iface::ty_contains_unresolved_assoc(&self.types, sub, None, None)
                {
                    self.record_deferred_pre_impl_hit();
                    return TyId::ERROR;
                }
                if self.impls_collected && sub_has_assoc {
                    if ty_contains_deferred_array(&self.types, sub) {
                        if self.defer_const_assoc {
                            self.hit_deferred_const_assoc = true;
                            return TyId::ERROR;
                        }
                        let other = self.interner.resolve(name);
                        self.diagnostics.push(
                            Diagnostic::error(format!(
                                "type alias `{other}` depends on a cyclic or unresolved array length"
                            ))
                            .with_code("E0257")
                            .with_label(
                                span,
                                "cyclic or unresolved array length in associated type",
                            ),
                        );
                        return TyId::ERROR;
                    }
                    let (norm, norm_ov) =
                        self.normalize_concrete_assoc_ty(sub, span, true, true, true);
                    if norm_ov {
                        return TyId::ERROR;
                    }
                    norm
                } else {
                    sub
                }
            };

            if self.ty_has_any_iface_cached(expanded) {
                if self.defer_interface_object_safety {
                    if let Some(owner_iid) = self.current_resolving_interface {
                        let owner_key = self
                            .active_macro_item
                            .or(self.active_proof_item)
                            .unwrap_or(MacroItemKey::Interface(owner_iid));
                        let mut ifaces = Vec::new();
                        iface::collect_ifaces_in_ty(&self.types, expanded, &mut ifaces);
                        for iid in ifaces {
                            let iname = self.interfaces[iid.index()].name;
                            self.deferred_iface_value_refs.push(DeferredIfaceValueRef {
                                owner_key,
                                ty_id,
                                iface: iid,
                                name: iname,
                                trial_id: self.active_trial_id,
                            });
                        }
                    }
                } else if let Some(bad_iid) =
                    iface::find_non_object_safe_iface_in_ty(&self.types, expanded, &self.interfaces)
                {
                    let iname = self.interfaces[bad_iid.index()].name;
                    self.emit_non_object_safe_error(ty_id, bad_iid, iname);
                    return TyId::ERROR;
                }
            }

            if !args.is_empty() && self.ty_has_any_array_cached(expanded) {
                let mut expanded_arrays = Vec::new();
                collect_arrays_in_ty(&self.types, expanded, &mut expanded_arrays);
                for arr_ty in expanded_arrays {
                    self.array_type_checks.push(ArrayTypeCheck {
                        item_key: self.active_macro_item,
                        ty: arr_ty,
                        span,
                        trial_id: self.active_trial_id,
                    });
                }
            }
            if !Self::is_demand_leaf(&self.types, expanded) {
                if self.demand_driven {
                    if let Some(cur) = self.active_macro_item {
                        self.item_ty_deps.entry(cur).or_default().push(expanded);
                    } else {
                        self.demand_ty_in_scope(expanded, active_params);
                    }
                }
                if let Some(fid) = self.active_body_func
                    && self.types.contains_param(expanded)
                {
                    self.func_body_tys.entry(fid).or_default().push(expanded);
                }
            }
            return self.record_type_res(ty_id, TypeResolution::TypeAlias(aid), expanded);
        }

        let other = self.interner.resolve(name);
        match self.type_by_name.get(&(target_pkg, name)).copied() {
            Some(OwnerType::Struct(sid)) => {
                self.record_macro_dep(MacroItemKey::Struct(sid));
                self.type_resolutions[ty_id.index()] = Some(TypeResolution::Struct(sid));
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
                let struct_tparams = self.structs[sid.index()].type_params.clone();
                self.check_or_defer_type_bounds(&struct_tparams, &args, span, active_params);
                let has_args = !args.is_empty();
                let ty = self.types.struct_ty(sid, args);
                if has_args {
                    if self.demand_driven {
                        if let Some(cur) = self.active_macro_item {
                            self.item_ty_deps.entry(cur).or_default().push(ty);
                        } else {
                            self.demand_ty_in_scope(ty, active_params);
                        }
                    }
                    if let Some(fid) = self.active_body_func
                        && self.types.contains_param(ty)
                    {
                        self.func_body_tys.entry(fid).or_default().push(ty);
                    }
                }
                self.type_tys[ty_id.index()] = ty;
                ty
            }
            Some(OwnerType::Enum(eid)) => {
                self.record_macro_dep(MacroItemKey::Enum(eid));
                self.type_resolutions[ty_id.index()] = Some(TypeResolution::Enum(eid));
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
                let enum_tparams = self.enums[eid.index()].type_params.clone();
                self.check_or_defer_type_bounds(&enum_tparams, &args, span, active_params);
                let has_args = !args.is_empty();
                let ty = self.types.enum_ty(eid, args);
                if has_args {
                    if self.demand_driven {
                        if let Some(cur) = self.active_macro_item {
                            self.item_ty_deps.entry(cur).or_default().push(ty);
                        } else {
                            self.demand_ty_in_scope(ty, active_params);
                        }
                    }
                    if let Some(fid) = self.active_body_func
                        && self.types.contains_param(ty)
                    {
                        self.func_body_tys.entry(fid).or_default().push(ty);
                    }
                }
                self.type_tys[ty_id.index()] = ty;
                ty
            }
            Some(OwnerType::Newtype(nid)) => {
                self.record_macro_dep(MacroItemKey::Newtype(nid));
                self.type_resolutions[ty_id.index()] = Some(TypeResolution::Newtype(nid));
                self.check_exported(from_pkg, target_pkg, name, span, "type");
                let expected_n = self.newtypes[nid.index()].type_params.len();
                if args.len() != expected_n {
                    self.diagnostics.push(
                        Diagnostic::error(format!(
                            "type `{other}` expects {expected_n} type argument(s), found {}",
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
                let newtype_tparams = self.newtypes[nid.index()].type_params.clone();
                self.check_or_defer_type_bounds(&newtype_tparams, &args, span, active_params);
                let has_args = !args.is_empty();
                let ty = self.types.newtype_ty(nid, args);
                if has_args {
                    if self.demand_driven {
                        if let Some(cur) = self.active_macro_item {
                            self.item_ty_deps.entry(cur).or_default().push(ty);
                        } else {
                            self.demand_ty_in_scope(ty, active_params);
                        }
                    }
                    if let Some(fid) = self.active_body_func
                        && self.types.contains_param(ty)
                    {
                        self.func_body_tys.entry(fid).or_default().push(ty);
                    }
                }
                if self.header_stripping
                    && self.defer_const_assoc
                    && (self
                        .deferred_pre_impl_items
                        .contains(&MacroItemKey::Newtype(nid))
                        || headers::ty_contains_error(
                            &self.types,
                            self.newtypes[nid.index()].underlying,
                        )
                        || self.peel_ty(ty) == TyId::ERROR)
                {
                    self.hit_deferred_const_assoc = true;
                }
                self.type_tys[ty_id.index()] = ty;
                ty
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

    fn emit_inaccessible_assoc_error(
        &mut self,
        from_pkg: PkgId,
        iface_pkg: PkgId,
        iface_name: Symbol,
        assoc_name: Symbol,
        span: Span,
    ) {
        if !is_exported(self.interner.resolve(assoc_name)) {
            self.check_exported(from_pkg, iface_pkg, assoc_name, span, "associated type");
        } else {
            let is_s = self.interner.resolve(iface_name).to_owned();
            let ps = self.pkg_name_str(iface_pkg).to_owned();
            self.diagnostics.push(
                Diagnostic::error(format!("interface `{is_s}` is private to package `{ps}`"))
                    .with_code("E0261")
                    .with_label(
                        span,
                        format!(
                            "cannot access associated type through unexported interface `{is_s}`"
                        ),
                    ),
            );
        }
    }

    pub(crate) fn resolve_assoc_projection(
        &mut self,
        id: Option<TypeId>,
        base_ty: TyId,
        is_self_base: bool,
        name: Symbol,
        name_span: Span,
        scope: &TypeScope,
    ) -> TyId {
        if base_ty == TyId::ERROR {
            return TyId::ERROR;
        }
        if scope.self_ty == Some(base_ty)
            && let Some(&mapped) = scope.assoc_map.get(&name)
        {
            if let Some(tid) = id {
                let assoc_iface = match *self.types.kind(mapped) {
                    TyKind::Assoc { interface, .. } => Some(interface),
                    _ => scope.impl_interface,
                };
                if let Some(interface) = assoc_iface {
                    self.type_resolutions[tid.index()] = Some(TypeResolution::Assoc {
                        base: base_ty,
                        interface,
                        name,
                    });
                }
                self.type_tys[tid.index()] = mapped;
            }
            return mapped;
        }
        if is_self_base
            && let Some(impl_iface) = scope.impl_interface
            && self.interfaces[impl_iface.index()]
                .assoc_types
                .iter()
                .any(|a| a.name == name)
        {
            if self.defer_assoc_resolution {
                self.hit_deferred_assoc = true;
                return TyId::ERROR;
            }
            let assoc_s = self.interner.resolve(name);
            let base_s = self.ty_name(base_ty);
            self.diagnostics.push(
                Diagnostic::error(format!(
                    "associated type `{assoc_s}` cannot be resolved on `{base_s}`"
                ))
                .with_code("E0257")
                .with_label(name_span, "unresolved or cyclic associated type"),
            );
            return TyId::ERROR;
        }
        let assoc_is_exported = is_exported(self.interner.resolve(name));
        if let TyKind::Param(idx, _) = *self.types.kind(base_ty)
            && let Some(tp) = scope.params.iter().find(|p| p.index == idx)
        {
            let mut accessible_matches: Vec<InterfaceId> = Vec::new();
            let mut inaccessible_matches: Vec<InterfaceId> = Vec::new();
            for iid in self.expand_bounds_transitive(&tp.bounds) {
                if self.interfaces[iid.index()]
                    .assoc_types
                    .iter()
                    .any(|a| a.name == name)
                {
                    if self.interfaces[iid.index()].pkg == scope.pkg || assoc_is_exported {
                        accessible_matches.push(iid);
                    } else {
                        inaccessible_matches.push(iid);
                    }
                }
            }
            if accessible_matches.len() == 1 {
                let matched_iid = accessible_matches[0];
                if scope.self_ty == Some(base_ty) && scope.impl_interface == Some(matched_iid) {
                    if self.defer_assoc_resolution {
                        self.hit_deferred_assoc = true;
                        return TyId::ERROR;
                    }
                    let assoc_s = self.interner.resolve(name);
                    let base_s = self.ty_name(base_ty);
                    self.diagnostics.push(
                        Diagnostic::error(format!(
                            "associated type `{assoc_s}` cannot be resolved on `{base_s}`"
                        ))
                        .with_code("E0257")
                        .with_label(name_span, "unresolved or cyclic associated type"),
                    );
                    return TyId::ERROR;
                }
                let ty = self.types.assoc(base_ty, matched_iid, name);
                if let Some(tid) = id {
                    return self.record_type_res(
                        tid,
                        TypeResolution::Assoc {
                            base: base_ty,
                            interface: matched_iid,
                            name,
                        },
                        ty,
                    );
                }
                return ty;
            }
            if accessible_matches.is_empty()
                && let Some(&inacc_iid) = inaccessible_matches.first()
            {
                let iface_pkg = self.interfaces[inacc_iid.index()].pkg;
                let iface_name = self.interfaces[inacc_iid.index()].name;
                self.emit_inaccessible_assoc_error(
                    scope.pkg, iface_pkg, iface_name, name, name_span,
                );
                return TyId::ERROR;
            }
            let assoc_s = self.interner.resolve(name);
            let base_s = self.ty_name(base_ty);
            if accessible_matches.is_empty() {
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
        if ty_contains_deferred_array(&self.types, base_ty) {
            if self.defer_const_assoc {
                self.hit_deferred_const_assoc = true;
                return TyId::ERROR;
            }
            if self.defer_assoc_resolution {
                self.record_deferred_pre_impl_hit();
                return TyId::ERROR;
            }
            let assoc_s = self.interner.resolve(name);
            self.diagnostics.push(
                Diagnostic::error(format!(
                    "associated type `{assoc_s}` depends on a cyclic or unresolved array length"
                ))
                .with_code("E0257")
                .with_label(
                    name_span,
                    "cyclic or unresolved array length in associated type base",
                ),
            );
            return TyId::ERROR;
        }
        let required_super_iface: Option<InterfaceId> =
            if is_self_base && let Some(impl_iface) = scope.impl_interface {
                self.interfaces[impl_iface.index()]
                    .all_super_interfaces
                    .iter()
                    .copied()
                    .find(|&sup| {
                        self.interfaces[sup.index()]
                            .assoc_types
                            .iter()
                            .any(|a| a.name == name)
                    })
            } else {
                None
            };
        if self.header_stripping {
            if self.defer_assoc_resolution {
                // If another target+bound-matching impl implements an interface declaring `type name`
                // whose `assoc_types` does not yet contain `name`, defer so Pass 1b observes all
                // competing impls before selecting a winner.
                for imp_idx in 0..self.impls.len() {
                    let iface = self.impls[imp_idx].interface;
                    if let Some(req_sup) = required_super_iface
                        && iface != req_sup
                    {
                        continue;
                    }
                    let iface_def = &self.interfaces[iface.index()];
                    let iface_is_exported = is_exported(self.interner.resolve(iface_def.name));
                    if iface_def.pkg != scope.pkg && !(iface_is_exported && assoc_is_exported) {
                        continue;
                    }
                    if self.impls[imp_idx].assoc_types.contains_key(&name) {
                        continue;
                    }
                    if !iface_def.assoc_types.iter().any(|a| a.name == name) {
                        continue;
                    }
                    let target_ty = self.impls[imp_idx].target_ty;
                    let tp_len = self.impls[imp_idx].type_params.len();
                    let Some(matched) = mink_types::subst::match_impl_target(
                        &self.types,
                        target_ty,
                        base_ty,
                        tp_len,
                    ) else {
                        continue;
                    };
                    let mut bounds_ok = true;
                    'bounds_defer: for (i, tp) in self.impls[imp_idx].type_params.iter().enumerate()
                    {
                        for &req_iid in &tp.bounds {
                            if self
                                .find_interface_impl(matched[i], req_iid, &scope.params)
                                .is_none()
                            {
                                bounds_ok = false;
                                break 'bounds_defer;
                            }
                        }
                    }
                    if bounds_ok {
                        self.record_deferred_pre_impl_hit();
                        return TyId::ERROR;
                    }
                }
            }

            let mut candidates: Vec<(usize, InterfaceId, TyId, Vec<TyId>)> = Vec::new();
            let mut first_inaccessible: Option<(PkgId, Symbol)> = None;
            for imp_idx in 0..self.impls.len() {
                let iface = self.impls[imp_idx].interface;
                if let Some(req_sup) = required_super_iface
                    && iface != req_sup
                {
                    continue;
                }
                let target_ty = self.impls[imp_idx].target_ty;
                let tp_len = self.impls[imp_idx].type_params.len();
                let Some(&raw) = self.impls[imp_idx].assoc_types.get(&name) else {
                    continue;
                };
                let Some(matched) =
                    mink_types::subst::match_impl_target(&self.types, target_ty, base_ty, tp_len)
                else {
                    continue;
                };
                let mut bounds_ok = true;
                'bounds_hdr: for (i, tp) in self.impls[imp_idx].type_params.iter().enumerate() {
                    for &req_iid in &tp.bounds {
                        if self
                            .find_interface_impl(matched[i], req_iid, &scope.params)
                            .is_none()
                        {
                            bounds_ok = false;
                            break 'bounds_hdr;
                        }
                    }
                }
                if bounds_ok {
                    let iface_pkg = self.interfaces[iface.index()].pkg;
                    let iface_name = self.interfaces[iface.index()].name;
                    let iface_is_exported = is_exported(self.interner.resolve(iface_name));
                    let is_accessible =
                        iface_pkg == scope.pkg || (iface_is_exported && assoc_is_exported);
                    if is_accessible {
                        candidates.push((imp_idx, iface, raw, matched));
                    } else if first_inaccessible.is_none() {
                        first_inaccessible = Some((iface_pkg, iface_name));
                    }
                }
            }

            if !candidates.is_empty() {
                let is_ambiguous = candidates.len() > 1;
                let winner_pos = if let Some(deprio) = self.deprioritized_impls {
                    candidates
                        .iter()
                        .position(|&(imp_idx, ..)| !deprio.contains(&self.impls[imp_idx].decl))
                        .unwrap_or(0)
                } else {
                    0
                };
                let (winner_idx, iface, raw, matched) = candidates.swap_remove(winner_pos);
                let winner_decl = self.impls[winner_idx].decl;
                if is_ambiguous
                    && !self
                        .deprioritized_impls
                        .is_some_and(|deprio| deprio.contains(&winner_decl))
                {
                    self.ambiguous_winner_impls.insert(winner_decl);
                }
                let (ty, overflowed) = mink_types::subst::substitute_ty_checked(
                    &mut self.types,
                    raw,
                    &matched,
                    &self.impls,
                );
                if overflowed {
                    let assoc_s = self.interner.resolve(name);
                    let base_s = self.ty_name(base_ty);
                    self.diagnostics.push(
                        Diagnostic::error(format!(
                            "associated type `{assoc_s}` exceeded substitution limit on `{base_s}`"
                        ))
                        .with_code("E0257")
                        .with_label(name_span, "cyclic or excessively deep associated type"),
                    );
                    return TyId::ERROR;
                }
                if iface::ty_contains_unresolved_assoc(
                    &self.types,
                    ty,
                    scope.self_ty,
                    scope.impl_interface,
                ) {
                    if self.defer_assoc_resolution {
                        self.record_deferred_pre_impl_hit();
                        return TyId::ERROR;
                    }
                    let assoc_s = self.interner.resolve(name);
                    let base_s = self.ty_name(base_ty);
                    self.diagnostics.push(
                        Diagnostic::error(format!(
                            "associated type `{assoc_s}` cannot be resolved on `{base_s}`"
                        ))
                        .with_code("E0257")
                        .with_label(name_span, "unresolved or cyclic associated type"),
                    );
                    return TyId::ERROR;
                }
                self.record_bound_proof(base_ty, iface, name_span);
                if let Some(tid) = id {
                    return self.record_type_res(
                        tid,
                        TypeResolution::Assoc {
                            base: base_ty,
                            interface: iface,
                            name,
                        },
                        ty,
                    );
                }
                return ty;
            }
            if self.defer_assoc_resolution {
                self.record_deferred_pre_impl_hit();
                return TyId::ERROR;
            }
            if let Some((iface_pkg, iface_name)) = first_inaccessible {
                self.emit_inaccessible_assoc_error(
                    scope.pkg, iface_pkg, iface_name, name, name_span,
                );
                return TyId::ERROR;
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
            return TyId::ERROR;
        }
        let mut first_inaccessible: Option<(PkgId, Symbol)> = None;
        for imp_idx in 0..self.impls.len() {
            let iface = self.impls[imp_idx].interface;
            if let Some(req_sup) = required_super_iface
                && iface != req_sup
            {
                continue;
            }
            let iface_pkg = self.interfaces[iface.index()].pkg;
            let iface_name = self.interfaces[iface.index()].name;
            let iface_is_exported = is_exported(self.interner.resolve(iface_name));
            let is_accessible = iface_pkg == scope.pkg || (iface_is_exported && assoc_is_exported);
            let target_ty = self.impls[imp_idx].target_ty;
            let tp_len = self.impls[imp_idx].type_params.len();
            let Some(&raw) = self.impls[imp_idx].assoc_types.get(&name) else {
                continue;
            };
            let Some(matched) =
                mink_types::subst::match_impl_target(&self.types, target_ty, base_ty, tp_len)
            else {
                continue;
            };
            let mut bound_proofs: Vec<(ImplId, Vec<TyId>)> = Vec::new();
            let mut bounds_ok = true;
            'bounds: for (i, tp) in self.impls[imp_idx].type_params.iter().enumerate() {
                for &req_iid in &tp.bounds {
                    let res = if self.demand_driven && is_accessible {
                        self.collect_interface_impl_proof_with_args(
                            matched[i],
                            req_iid,
                            &scope.params,
                            &mut bound_proofs,
                        )
                    } else {
                        self.find_interface_impl(matched[i], req_iid, &scope.params)
                    };
                    if res.is_none() {
                        bounds_ok = false;
                        break 'bounds;
                    }
                }
            }
            if !bounds_ok {
                continue;
            }
            if !is_accessible {
                if first_inaccessible.is_none() {
                    first_inaccessible = Some((iface_pkg, iface_name));
                }
                continue;
            }
            let imp_id = self.impls[imp_idx].id;
            let mut subst_used_impls = Vec::new();
            let (ty, overflowed) = if self.demand_driven {
                mink_types::subst::substitute_ty_checked_with_impls(
                    &mut self.types,
                    raw,
                    &matched,
                    &self.impls,
                    &mut subst_used_impls,
                )
            } else {
                mink_types::subst::substitute_ty_checked(
                    &mut self.types,
                    raw,
                    &matched,
                    &self.impls,
                )
            };
            if overflowed {
                let assoc_s = self.interner.resolve(name);
                let base_s = self.ty_name(base_ty);
                self.diagnostics.push(
                    Diagnostic::error(format!(
                        "associated type `{assoc_s}` exceeded substitution limit on `{base_s}`"
                    ))
                    .with_code("E0257")
                    .with_label(name_span, "cyclic or excessively deep associated type"),
                );
                return TyId::ERROR;
            }
            if iface::ty_contains_unresolved_assoc(
                &self.types,
                ty,
                scope.self_ty,
                scope.impl_interface,
            ) {
                if self.defer_assoc_resolution {
                    self.hit_deferred_assoc = true;
                    return TyId::ERROR;
                }
                if self.defer_const_assoc && !self.impls_collected {
                    self.hit_deferred_const_assoc = true;
                    return TyId::ERROR;
                }
                let assoc_s = self.interner.resolve(name);
                let base_s = self.ty_name(base_ty);
                self.diagnostics.push(
                    Diagnostic::error(format!(
                        "associated type `{assoc_s}` cannot be resolved on `{base_s}`"
                    ))
                    .with_code("E0257")
                    .with_label(name_span, "unresolved or cyclic associated type"),
                );
                return TyId::ERROR;
            }
            self.record_bound_proof(base_ty, iface, name_span);
            if self.demand_driven {
                self.record_macro_dep(MacroItemKey::Impl(imp_id));
                for &(bp, _) in &bound_proofs {
                    self.record_macro_dep(MacroItemKey::Impl(bp));
                }
                for su in subst_used_impls {
                    self.record_macro_dep(MacroItemKey::Impl(su));
                }
                let mut impl_insts = bound_proofs;
                impl_insts.push((imp_id, matched.clone()));
                if let Some(cur) = self.active_macro_item {
                    if !Self::is_demand_leaf(&self.types, ty) {
                        let entry = self.item_ty_deps.entry(cur).or_default();
                        if !entry.contains(&ty) {
                            entry.push(ty);
                        }
                    }
                    let impl_entry = self.item_impl_deps.entry(cur).or_default();
                    for (iid_dep, imp_args) in impl_insts {
                        if imp_args.is_empty() {
                            continue;
                        }
                        let pair = (iid_dep, imp_args);
                        if !impl_entry.contains(&pair) {
                            impl_entry.push(pair);
                        }
                    }
                } else {
                    if !Self::is_demand_leaf(&self.types, ty) {
                        self.demand_ty_in_scope(ty, &scope.params);
                        if let Some(fid) = self.active_body_func
                            && self.types.contains_param(ty)
                        {
                            let entry = self.func_body_tys.entry(fid).or_default();
                            if !entry.contains(&ty) {
                                entry.push(ty);
                            }
                        }
                    }
                    for (iid_dep, imp_args) in impl_insts {
                        if imp_args.is_empty() {
                            continue;
                        }
                        for &a in &imp_args {
                            self.demand_ty_in_scope(a, &scope.params);
                        }
                        self.demand_impl_ty_deps(iid_dep, &imp_args, &scope.params);
                        if let Some(fid) = self.active_body_func
                            && imp_args.iter().any(|&a| self.types.contains_param(a))
                        {
                            let entry = self.func_body_impl_deps.entry(fid).or_default();
                            let pair = (iid_dep, imp_args);
                            if !entry.contains(&pair) {
                                entry.push(pair);
                            }
                        }
                    }
                }
            }
            if let Some(tid) = id {
                return self.record_type_res(
                    tid,
                    TypeResolution::Assoc {
                        base: base_ty,
                        interface: iface,
                        name,
                    },
                    ty,
                );
            }
            return ty;
        }
        if self.defer_assoc_resolution {
            self.hit_deferred_assoc = true;
            return TyId::ERROR;
        }
        if self.defer_const_assoc && !self.impls_collected {
            self.hit_deferred_const_assoc = true;
            return TyId::ERROR;
        }
        if let Some((iface_pkg, iface_name)) = first_inaccessible {
            self.emit_inaccessible_assoc_error(scope.pkg, iface_pkg, iface_name, name, name_span);
            return TyId::ERROR;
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

    fn record_bound_proof(&mut self, base_ty: TyId, iface: InterfaceId, span: Span) {
        if base_ty == TyId::ERROR {
            return;
        }
        if !iface::ty_contains_param_ge(&self.types, base_ty, 0) {
            self.concrete_type_bound_proofs
                .push(ConcreteTypeBoundProof {
                    item_key: self.active_macro_item,
                    ty: base_ty,
                    iface,
                    span,
                    trial_id: self.active_trial_id,
                });
            return;
        }
        let push_dedup = |vec: &mut Vec<(TyId, InterfaceId, Span)>| {
            if !vec.iter().any(|&(t, i, _)| t == base_ty && i == iface) {
                vec.push((base_ty, iface, span));
            }
        };
        if let Some(fid) = self.active_body_func {
            push_dedup(self.func_bound_checks.entry(fid).or_default());
        } else if let Some(cur) = self.active_proof_item.or(self.active_macro_item) {
            match cur {
                MacroItemKey::Func(fid) => {
                    push_dedup(self.func_bound_checks.entry(fid).or_default());
                }
                MacroItemKey::Decl(decl_id) => {
                    push_dedup(self.decl_bound_checks.entry(decl_id).or_default());
                }
                MacroItemKey::Impl(imp_id) => {
                    push_dedup(self.impl_assoc_bound_proofs.entry(imp_id).or_default());
                }
                MacroItemKey::Struct(sid) => {
                    push_dedup(
                        self.owner_bound_proofs
                            .entry(OwnerType::Struct(sid))
                            .or_default(),
                    );
                }
                MacroItemKey::Enum(eid) => {
                    push_dedup(
                        self.owner_bound_proofs
                            .entry(OwnerType::Enum(eid))
                            .or_default(),
                    );
                }
                MacroItemKey::Newtype(nid) => {
                    push_dedup(
                        self.owner_bound_proofs
                            .entry(OwnerType::Newtype(nid))
                            .or_default(),
                    );
                }
                MacroItemKey::TypeAlias(aid) => {
                    push_dedup(self.alias_bound_proofs.entry(aid).or_default());
                }
                MacroItemKey::Interface(_) | MacroItemKey::Global(_) => {}
            }
        }
    }

    pub(crate) fn resolve_type(&mut self, id: TypeId, scope: &TypeScope) -> TyId {
        let prev_proof = if self.active_proof_item.is_none()
            && self.active_macro_item.is_none()
            && self.active_body_func.is_none()
            && let (Some(self_ty), Some(impl_iface)) = (scope.self_ty, scope.impl_interface)
        {
            self.impls
                .iter()
                .find(|imp| {
                    imp.pkg == scope.pkg
                        && imp.interface == impl_iface
                        && imp.target_ty == self_ty
                        && imp.type_params.len() == scope.params.len()
                        && imp
                            .type_params
                            .iter()
                            .zip(&scope.params)
                            .all(|(a, b)| a.name == b.name && a.span == b.span)
                })
                .map(|imp| self.active_proof_item.replace(MacroItemKey::Impl(imp.id)))
        } else {
            None
        };
        let res = self.resolve_type_inner(id, scope);
        if let Some(prev) = prev_proof {
            self.active_proof_item = prev;
        }
        res
    }

    fn resolve_type_inner(&mut self, id: TypeId, scope: &TypeScope) -> TyId {
        let span = self.ast.type_span(id);
        match self.ast.type_kind(id) {
            TypeKind::SelfType => match scope.self_ty {
                Some(t) => self.record_type_res(id, TypeResolution::SelfType(t), t),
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
                let Some(target_pkg) = (!scope.params.iter().any(|p| p.name == pkg))
                    .then(|| self.lookup_import(pkg_span.file, pkg))
                    .flatten()
                else {
                    let p_s = self.interner.resolve(pkg);
                    self.diagnostics.push(
                        Diagnostic::error(format!("unknown imported package `{p_s}`"))
                            .with_code("E0260")
                            .with_label(pkg_span, "package not imported"),
                    );
                    return TyId::ERROR;
                };
                // Parser emits a `TypeKind::Named(pkg)` at `pkg_span` before discovering
                // `.Name[Args]` and wrapping into `TypeKind::Qualified`; record `Package` on it
                // so LSP span queries on the qualifier identifier resolve cleanly too.
                for prev in (0..id.index()).rev() {
                    let prev_id = TypeId(prev as u32);
                    let prev_span = self.ast.type_span(prev_id);
                    if prev_span.file != pkg_span.file || prev_span.start < pkg_span.start {
                        break;
                    }
                    if prev_span == pkg_span
                        && self.ast.type_kind(prev_id) == TypeKind::Named(pkg)
                        && self.type_resolutions[prev].is_none()
                    {
                        self.type_resolutions[prev] = Some(TypeResolution::Package(target_pkg));
                        break;
                    }
                }
                self.resolve_type_in_pkg(
                    id,
                    scope.pkg,
                    target_pkg,
                    name,
                    resolved_args,
                    &scope.params,
                )
            }
            TypeKind::Assoc {
                base,
                name,
                name_span,
            } => {
                // First check if `base` is an imported package alias (`math.Point`).
                if let TypeKind::Named(pkg_alias) = self.ast.type_kind(base)
                    && !scope.params.iter().any(|p| p.name == pkg_alias)
                    && let Some(target_pkg) =
                        self.lookup_import(self.ast.type_span(base).file, pkg_alias)
                {
                    self.type_resolutions[base.index()] = Some(TypeResolution::Package(target_pkg));
                    return self.resolve_type_in_pkg(
                        id,
                        scope.pkg,
                        target_pkg,
                        name,
                        Vec::new(),
                        &scope.params,
                    );
                }

                let base_ty = self.resolve_type(base, scope);
                if base_ty == TyId::ERROR {
                    return TyId::ERROR;
                }
                let is_self_base = matches!(self.ast.type_kind(base), TypeKind::SelfType);
                self.resolve_assoc_projection(
                    Some(id),
                    base_ty,
                    is_self_base,
                    name,
                    name_span,
                    scope,
                )
            }
            TypeKind::Named(sym) => {
                if let Some(tp) = scope.params.iter().find(|p| p.name == sym) {
                    let ty = self.types.param(tp.index, tp.name);
                    return self.record_type_res(
                        id,
                        TypeResolution::TypeParam {
                            index: tp.index,
                            name: tp.name,
                            decl_span: tp.span,
                        },
                        ty,
                    );
                }
                let builtin = match self.interner.resolve(sym) {
                    "bool" => Some(TyId::BOOL),
                    "int" => Some(TyId::INT),
                    "uint" => Some(TyId::UINT),
                    "i8" => Some(TyId::I8),
                    "i16" => Some(TyId::I16),
                    "i32" | "rune" => Some(TyId::I32),
                    "i64" => Some(TyId::I64),
                    "u8" | "byte" => Some(TyId::U8),
                    "u16" => Some(TyId::U16),
                    "u32" => Some(TyId::U32),
                    "u64" => Some(TyId::U64),
                    "f32" => Some(TyId::F32),
                    "f64" => Some(TyId::F64),
                    "string" => Some(TyId::STRING),
                    "Ast" => Some(TyId::AST),
                    "Option" if !self.has_pkg_type_decl(scope.pkg, sym) => {
                        self.diagnostics.push(
                            Diagnostic::error("`Option` requires 1 type argument")
                                .with_code("E0242")
                                .with_label(span, "expected `Option[T]`"),
                        );
                        return TyId::ERROR;
                    }
                    "Result" if !self.has_pkg_type_decl(scope.pkg, sym) => {
                        self.diagnostics.push(
                            Diagnostic::error("`Result` requires 2 type arguments")
                                .with_code("E0242")
                                .with_label(span, "expected `Result[T, E]`"),
                        );
                        return TyId::ERROR;
                    }
                    _ => None,
                };
                if let Some(ty) = builtin {
                    self.record_type_res(id, TypeResolution::Builtin(ty), ty)
                } else {
                    self.resolve_type_in_pkg(
                        id,
                        scope.pkg,
                        scope.pkg,
                        sym,
                        Vec::new(),
                        &scope.params,
                    )
                }
            }
            TypeKind::Generic { name, args } => {
                let arg_ids: Vec<TypeId> = self.ast.type_slice(args).to_vec();
                let resolved_args: Vec<TyId> = arg_ids
                    .into_iter()
                    .map(|t| self.resolve_type(t, scope))
                    .collect();
                if self.has_pkg_type_decl(scope.pkg, name) {
                    return self.resolve_type_in_pkg(
                        id,
                        scope.pkg,
                        scope.pkg,
                        name,
                        resolved_args,
                        &scope.params,
                    );
                }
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
                            let ty = self.types.option_ty(resolved_args[0]);
                            self.record_type_res(id, TypeResolution::Builtin(ty), ty)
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
                            let ty = self.types.result_ty(resolved_args[0], resolved_args[1]);
                            self.record_type_res(id, TypeResolution::Builtin(ty), ty)
                        }
                    }
                    _ => {
                        if let Some(tp) = scope.params.iter().find(|p| p.name == name) {
                            let s = self.interner.resolve(tp.name);
                            self.diagnostics.push(
                                Diagnostic::error(format!(
                                    "type parameter `{s}` does not take type arguments"
                                ))
                                .with_code("E0242")
                                .with_label(
                                    span,
                                    format!(
                                        "expected 0 type arguments, found {}",
                                        resolved_args.len()
                                    ),
                                ),
                            );
                            return TyId::ERROR;
                        }
                        self.resolve_type_in_pkg(
                            id,
                            scope.pkg,
                            scope.pkg,
                            name,
                            resolved_args,
                            &scope.params,
                        )
                    }
                }
            }
            TypeKind::Slice(_) | TypeKind::Array { .. } | TypeKind::Chan(_) | TypeKind::Ptr(_) => {
                enum UnaryLayer {
                    Slice,
                    Array(mink_ast::ExprId),
                    Chan,
                    Ptr,
                }
                let mut layers: Vec<(TypeId, Span, UnaryLayer)> = Vec::new();
                let mut cur_id = id;
                loop {
                    let cur_span = self.ast.type_span(cur_id);
                    match self.ast.type_kind(cur_id) {
                        TypeKind::Slice(elem) => {
                            layers.push((cur_id, cur_span, UnaryLayer::Slice));
                            cur_id = elem;
                        }
                        TypeKind::Array { len, elem } => {
                            layers.push((cur_id, cur_span, UnaryLayer::Array(len)));
                            cur_id = elem;
                        }
                        TypeKind::Chan(elem) => {
                            layers.push((cur_id, cur_span, UnaryLayer::Chan));
                            cur_id = elem;
                        }
                        TypeKind::Ptr(inner) => {
                            layers.push((cur_id, cur_span, UnaryLayer::Ptr));
                            cur_id = inner;
                        }
                        _ => break,
                    }
                }
                let mut cur_ty = self.resolve_type(cur_id, scope);
                for (layer_id, layer_span, layer) in layers.into_iter().rev() {
                    cur_ty = match layer {
                        UnaryLayer::Slice => {
                            if cur_ty == TyId::ERROR {
                                TyId::ERROR
                            } else {
                                let ty = self.types.slice_ty(cur_ty);
                                self.record_type_res(layer_id, TypeResolution::Builtin(ty), ty)
                            }
                        }
                        UnaryLayer::Array(len) => {
                            let saved = if !self.impls_collected || self.in_pre_impl_reresolve {
                                let prev_defer = self.defer_const_assoc;
                                let prev_hit = self.hit_deferred_const_assoc;
                                self.defer_const_assoc = true;
                                self.hit_deferred_const_assoc = false;
                                let trial_snap = self.begin_header_trial(
                                    self.active_proof_item.or(self.active_macro_item),
                                    true,
                                );
                                Some((prev_defer, prev_hit, trial_snap))
                            } else {
                                None
                            };
                            let len_opt = self.eval_array_len(
                                scope.pkg,
                                len,
                                &scope.local_consts,
                                &scope.params,
                            );
                            let hit_assoc = if let Some((prev_defer, prev_hit, trial_snap)) = saved
                            {
                                let hit = self.hit_deferred_const_assoc;
                                self.defer_const_assoc = prev_defer;
                                self.hit_deferred_const_assoc = prev_hit;
                                if hit {
                                    // Drop premature diagnostics and entries owned by this
                                    // sub-trial; `resolve_deferred_array_lens` will evaluate
                                    // cleanly after impl assoc normalization.
                                    self.rollback_header_trial(trial_snap);
                                } else {
                                    let emitted = self.commit_header_trial(trial_snap);
                                    if !emitted.is_empty() {
                                        self.diagnostics.extend(emitted);
                                    }
                                }
                                hit
                            } else {
                                false
                            };
                            if hit_assoc {
                                if cur_ty == TyId::ERROR {
                                    TyId::ERROR
                                } else {
                                    let idx = self.deferred_array_lens.len() as u64;
                                    self.deferred_array_lens.push(DeferredArrayLen {
                                        pkg: scope.pkg,
                                        len_expr: len,
                                        span: layer_span,
                                        item_key: self.active_macro_item,
                                        type_params: scope.params.clone(),
                                        trial_id: self.active_trial_id,
                                        discarded: false,
                                    });
                                    let ty =
                                        self.types.array_ty(cur_ty, DEFERRED_ARRAY_LEN_TAG | idx);
                                    self.record_type_res(layer_id, TypeResolution::Builtin(ty), ty)
                                }
                            } else {
                                match (len_opt, cur_ty == TyId::ERROR) {
                                    (Some(n), false) => {
                                        let ty = self.types.array_ty(cur_ty, n);
                                        self.array_type_checks.push(ArrayTypeCheck {
                                            item_key: self.active_macro_item,
                                            ty,
                                            span: layer_span,
                                            trial_id: self.active_trial_id,
                                        });
                                        self.record_type_res(
                                            layer_id,
                                            TypeResolution::Builtin(ty),
                                            ty,
                                        )
                                    }
                                    _ => {
                                        self.type_tys[layer_id.index()] = TyId::ERROR;
                                        self.type_resolutions[layer_id.index()] = None;
                                        TyId::ERROR
                                    }
                                }
                            }
                        }
                        UnaryLayer::Chan => {
                            if cur_ty == TyId::ERROR {
                                TyId::ERROR
                            } else {
                                let ty = self.types.chan_ty(cur_ty);
                                self.record_type_res(layer_id, TypeResolution::Builtin(ty), ty)
                            }
                        }
                        UnaryLayer::Ptr => {
                            if cur_ty == TyId::ERROR {
                                TyId::ERROR
                            } else {
                                let ty = self.types.ptr(cur_ty);
                                self.record_type_res(layer_id, TypeResolution::Builtin(ty), ty)
                            }
                        }
                    };
                }
                cur_ty
            }
            TypeKind::Map { key, val } => {
                let key_ty = self.resolve_type(key, scope);
                let val_ty = self.resolve_type(val, scope);
                if key_ty == TyId::ERROR || val_ty == TyId::ERROR {
                    TyId::ERROR
                } else {
                    let key_peeled = self.peel_ty(key_ty);
                    if !self.types.is_map_key(key_peeled) {
                        let kspan = self.ast.type_span(key);
                        let has_deferred_arr = ty_contains_deferred_array(&self.types, key_ty)
                            || ty_contains_deferred_array(&self.types, key_peeled);
                        if has_deferred_arr && self.defer_const_assoc {
                            self.hit_deferred_const_assoc = true;
                        } else if has_deferred_arr
                            || ((!self.impls_collected || self.in_pre_impl_reresolve)
                                && iface::ty_contains_any_assoc(&self.types, key_peeled))
                        {
                            self.pending_map_key_checks.push(PendingMapKeyCheck {
                                item_key: self.active_macro_item,
                                key_ty,
                                span: kspan,
                                trial_id: self.active_trial_id,
                            });
                        } else {
                            let ks = self.ty_name(key_ty);
                            self.diagnostics.push(
                                Diagnostic::error(format!(
                                    "type `{ks}` cannot be used as a map key"
                                ))
                                .with_code("E0262")
                                .with_label(kspan, "map keys must be integer, `bool`, or `string`"),
                            );
                        }
                    }
                    let ty = self.types.map_ty(key_ty, val_ty);
                    self.record_type_res(id, TypeResolution::Builtin(ty), ty)
                }
            }
            TypeKind::Func {
                params,
                return_type,
                is_variadic,
            } => {
                let param_ids: Vec<TypeId> = self.ast.type_slice(params).to_vec();
                let mut resolved_params: Vec<TyId> = param_ids
                    .into_iter()
                    .map(|t| self.resolve_type(t, scope))
                    .collect();
                let variadic = is_variadic && !resolved_params.is_empty();
                if variadic
                    && let Some(last) = resolved_params.last_mut()
                    && *last != TyId::ERROR
                {
                    *last = self.types.slice_ty(*last);
                }
                let ret_ty = match return_type {
                    Some(rt) => self.resolve_type(rt, scope),
                    None => TyId::UNIT,
                };
                if resolved_params.contains(&TyId::ERROR) || ret_ty == TyId::ERROR {
                    TyId::ERROR
                } else {
                    let ty = self
                        .types
                        .func_ty_variadic(resolved_params, ret_ty, variadic);
                    self.record_type_res(id, TypeResolution::Builtin(ty), ty)
                }
            }
            TypeKind::Tuple(range) => {
                let ids: Vec<TypeId> = self.ast.type_slice(range).to_vec();
                let mut stack: Vec<(TypeId, Vec<TypeId>, usize, Vec<TyId>)> =
                    vec![(id, ids, 0, Vec::new())];
                let mut result = TyId::ERROR;
                while let Some((cur_id, cur_ids, next_idx, cur_elems)) = stack.last_mut() {
                    if *next_idx < cur_ids.len() {
                        let child_id = cur_ids[*next_idx];
                        *next_idx += 1;
                        if let TypeKind::Tuple(child_range) = self.ast.type_kind(child_id) {
                            let child_ids = self.ast.type_slice(child_range).to_vec();
                            stack.push((child_id, child_ids, 0, Vec::new()));
                        } else {
                            let child_ty = self.resolve_type(child_id, scope);
                            cur_elems.push(child_ty);
                        }
                    } else {
                        let done_id = *cur_id;
                        let elems = std::mem::take(cur_elems);
                        stack.pop();
                        let built = if elems.contains(&TyId::ERROR) {
                            TyId::ERROR
                        } else {
                            let ty = self.types.tuple(elems);
                            self.record_type_res(done_id, TypeResolution::Builtin(ty), ty)
                        };
                        if let Some((_, _, _, parent_elems)) = stack.last_mut() {
                            parent_elems.push(built);
                        } else {
                            result = built;
                        }
                    }
                }
                result
            }
            TypeKind::Error => TyId::ERROR,
        }
    }

    pub(crate) fn emit_non_object_safe_error(
        &mut self,
        ty_id: TypeId,
        iid: InterfaceId,
        name: Symbol,
    ) {
        let span = self.ast.type_span(ty_id);
        let iface = &self.interfaces[iid.index()];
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
    }

    fn collect_const_shells(&mut self) {
        let pkg_decls = self.package_decls_in_dep_order();
        for (pkg, decls) in pkg_decls {
            let mut seen_names: HashMap<Symbol, (usize, Span)> = HashMap::new();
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
                if let Some(&(first_idx, prev_span)) = seen_names.get(&name) {
                    if self.header_stripping {
                        self.duplicate_decls
                            .insert(self.lazy_consts[first_idx].decl);
                        self.duplicate_decls.insert(decl_id);
                    }
                    let s = self.interner.resolve(name);
                    self.lazy_consts[first_idx].duplicate_diags.push(
                        Diagnostic::error(format!("duplicate constant `{s}`"))
                            .with_code("E0201")
                            .with_label(name_span, "redefined here")
                            .with_label(prev_span, "first defined here"),
                    );
                    continue;
                }
                let idx = self.lazy_consts.len();
                self.lazy_consts.push(LazyConst {
                    pkg,
                    decl: decl_id,
                    name,
                    name_span,
                    ty,
                    value,
                    state: ConstEvalState::Unvisited,
                    duplicate_diags: DiagnosticBag::new(),
                });
                self.lazy_const_map.insert((pkg, name), idx);
                seen_names.insert(name, (idx, name_span));
            }
        }
    }

    fn eval_all_remaining_consts(&mut self) {
        let count = self.lazy_consts.len();
        for idx in 0..count {
            if self.lazy_consts[idx].state == ConstEvalState::Unvisited {
                let pkg = self.lazy_consts[idx].pkg;
                let name = self.lazy_consts[idx].name;
                let _ = self.lookup_or_eval_const(pkg, name, None);
            }
        }
    }

    pub(crate) fn lookup_or_eval_const(
        &mut self,
        pkg: PkgId,
        name: Symbol,
        ref_span: Option<Span>,
    ) -> ConstLookup {
        if let Some(&cid) = self.const_by_name.get(&(pkg, name)) {
            let c_decl = self.consts[cid.index()].decl;
            self.record_macro_dep(MacroItemKey::Decl(c_decl));
            if self.header_stripping
                && let Some(cur) = self.active_macro_item
            {
                let dep = HeaderConstDep::Const(c_decl);
                self.header_const_deps.entry(cur).or_default().push(dep);
            }
            return ConstLookup::Found(cid);
        }
        let Some(&idx) = self.lazy_const_map.get(&(pkg, name)) else {
            return ConstLookup::NotFound;
        };
        let c_decl = self.lazy_consts[idx].decl;
        if self.header_stripping
            && let Some(cur) = self.active_macro_item
        {
            self.header_const_deps
                .entry(cur)
                .or_default()
                .push(HeaderConstDep::Const(c_decl));
        }
        match self.lazy_consts[idx].state {
            ConstEvalState::Done => {
                self.record_macro_dep(MacroItemKey::Decl(c_decl));
                ConstLookup::Failed
            }
            ConstEvalState::Visiting => {
                self.record_macro_dep(MacroItemKey::Decl(c_decl));
                self.mark_header_cycle_from(c_decl);
                let span = ref_span.unwrap_or(self.lazy_consts[idx].name_span);
                let name_s = self.interner.resolve(name);
                self.diagnostics.push(
                    Diagnostic::error(format!("cyclic constant definition involving `{name_s}`"))
                        .with_code("E0291")
                        .with_label(span, "constant references itself cyclically"),
                );
                ConstLookup::Failed
            }
            ConstEvalState::Unvisited => {
                self.lazy_consts[idx].state = ConstEvalState::Visiting;
                let c_pkg = self.lazy_consts[idx].pkg;
                let c_name = self.lazy_consts[idx].name;
                let c_name_span = self.lazy_consts[idx].name_span;
                let c_ty = self.lazy_consts[idx].ty;
                let c_value = self.lazy_consts[idx].value;

                let capture_into_item_bag = self.header_stripping
                    || (self.demand_driven && self.active_macro_item.is_some());
                let eval_body = |this: &mut Self| -> ConstLookup {
                    let c_key = MacroItemKey::Decl(c_decl);
                    let prev_proof = if !capture_into_item_bag {
                        Some(this.active_proof_item.replace(c_key))
                    } else {
                        None
                    };
                    let res = (|this: &mut Self| -> ConstLookup {
                        let need_trial = this.defer_const_assoc || this.active_trial_id != 0;
                        let isolate_diags = this.defer_const_assoc || !capture_into_item_bag;
                        let trial_snap =
                            need_trial.then(|| this.begin_header_trial(Some(c_key), isolate_diags));
                        let mut dup_diags =
                            Some(std::mem::take(&mut this.lazy_consts[idx].duplicate_diags));
                        if !(need_trial && isolate_diags)
                            && let Some(bag) = dup_diags.take()
                            && !bag.is_empty()
                        {
                            this.diagnostics.extend(bag);
                        }

                        let prev_hit_assoc = this.hit_deferred_assoc;
                        if this.defer_const_assoc {
                            this.hit_deferred_assoc = false;
                        }
                        let scope = TypeScope::empty(c_pkg);
                        let annotated_ty = c_ty.map(|t| this.resolve_type(t, &scope));
                        let hit_assoc_in_ty = this.defer_const_assoc && this.hit_deferred_assoc;
                        if this.defer_const_assoc {
                            this.hit_deferred_assoc = prev_hit_assoc;
                        }
                        let defer_from_annotation = if this.defer_const_assoc {
                            if let Some(aty) = annotated_ty {
                                let peeled = this.peel_ty(aty);
                                let deferred_newtype = this.header_stripping
                                    && matches!(
                                        *this.types.kind(aty),
                                        TyKind::Newtype(nid, _)
                                            if this.deferred_pre_impl_items.contains(&MacroItemKey::Newtype(nid))
                                                || this.newtypes[nid.index()].underlying == TyId::ERROR
                                                || (aty != TyId::ERROR && peeled == TyId::ERROR)
                                    );
                                deferred_newtype
                                    || iface::ty_contains_any_assoc(&this.types, aty)
                                    || iface::ty_contains_any_assoc(&this.types, peeled)
                                    || ty_contains_deferred_array(&this.types, aty)
                                    || ty_contains_deferred_array(&this.types, peeled)
                            } else {
                                false
                            }
                        } else {
                            false
                        };
                        if defer_from_annotation
                            || hit_assoc_in_ty
                            || (this.defer_const_assoc && this.hit_deferred_const_assoc)
                        {
                            this.hit_deferred_const_assoc = true;
                            this.lazy_consts[idx].state = ConstEvalState::Unvisited;
                            if let Some(bag) = dup_diags.take()
                                && !bag.is_empty()
                            {
                                this.lazy_consts[idx].duplicate_diags = bag;
                            }
                            if let Some(snap) = trial_snap {
                                this.rollback_header_trial(snap);
                            }
                            return ConstLookup::Failed;
                        }
                        if let Some(aty) = annotated_ty
                            && !this.defer_const_assoc
                        {
                            let peeled_aty = this.peel_ty(aty);
                            if ty_contains_deferred_array(&this.types, aty)
                                || ty_contains_deferred_array(&this.types, peeled_aty)
                            {
                                let name_s = this.interner.resolve(c_name);
                                let err_span = c_ty.map_or(c_name_span, |t| this.ast.type_span(t));
                                this.diagnostics.push(
                                    Diagnostic::error(format!(
                                        "constant `{name_s}` has a cyclic or unresolved array length in its type"
                                    ))
                                    .with_code("E0291")
                                    .with_label(err_span, "cyclic or unresolved array length"),
                                );
                                if let Some(snap) = trial_snap {
                                    this.commit_header_trial_permanent(
                                        snap,
                                        capture_into_item_bag,
                                        dup_diags.take(),
                                    );
                                }
                                this.lazy_consts[idx].state = ConstEvalState::Done;
                                if this.header_stripping {
                                    this.header_error_decls.insert(c_decl);
                                }
                                return ConstLookup::Failed;
                            }
                        }
                        let res = this.eval_const_expr(
                            c_pkg,
                            c_value,
                            annotated_ty,
                            &HashMap::new(),
                            &[],
                        );
                        if this.defer_const_assoc && this.hit_deferred_const_assoc {
                            this.lazy_consts[idx].state = ConstEvalState::Unvisited;
                            if let Some(bag) = dup_diags.take()
                                && !bag.is_empty()
                            {
                                this.lazy_consts[idx].duplicate_diags = bag;
                            }
                            if let Some(snap) = trial_snap {
                                this.rollback_header_trial(snap);
                            }
                            return ConstLookup::Failed;
                        }
                        if let Some(snap) = trial_snap {
                            this.commit_header_trial_permanent(
                                snap,
                                capture_into_item_bag,
                                dup_diags.take(),
                            );
                        }
                        this.lazy_consts[idx].state = ConstEvalState::Done;
                        if let Some((final_ty, val)) = res {
                            let cid = ConstId(this.consts.len() as u32);
                            this.consts.push(ConstDef {
                                id: cid,
                                pkg: c_pkg,
                                decl: c_decl,
                                name: c_name,
                                name_span: c_name_span,
                                ty: final_ty,
                                value: val,
                            });
                            this.const_by_name.insert((c_pkg, c_name), cid);
                            ConstLookup::Found(cid)
                        } else {
                            if this.header_stripping {
                                this.header_error_decls.insert(c_decl);
                            }
                            ConstLookup::Failed
                        }
                    })(this);
                    if let Some(prev) = prev_proof {
                        this.active_proof_item = prev;
                    }
                    res
                };

                if self.header_stripping {
                    self.header_visit_stack.push(c_decl);
                }
                let r = if capture_into_item_bag {
                    self.with_deferred_item(MacroItemKey::Decl(c_decl), eval_body)
                } else {
                    eval_body(self)
                };
                if self.header_stripping {
                    self.header_visit_stack.pop();
                }
                if self.demand_driven && !(self.defer_const_assoc && self.hit_deferred_const_assoc)
                {
                    self.record_macro_dep(MacroItemKey::Decl(c_decl));
                }
                r
            }
        }
    }

    pub(crate) fn eval_const_expr(
        &mut self,
        pkg: PkgId,
        expr_id: mink_ast::ExprId,
        expected: Option<TyId>,
        local_consts: &HashMap<(Symbol, SyntaxContext), LocalConstEntry>,
        type_params: &[TypeParamDef],
    ) -> Option<(TyId, ConstValue)> {
        use mink_ast::{BinaryOp, ExprKind, UnaryOp};
        let span = self.ast.expr_span(expr_id);
        let exp_peeled = expected.map(|t| self.peel_ty(t));
        let raw = match self.ast.expr_kind(expr_id) {
            ExprKind::IntLit(v) => {
                let ty = match (expected, exp_peeled) {
                    (Some(t), Some(p)) if self.types.is_integer(p) => t,
                    _ => TyId::INT,
                };
                let p = self.peel_ty(ty);
                if self.types.is_unsigned_int(p) {
                    (ty, cast_const_uint(&self.types, p, v))
                } else {
                    (ty, cast_const_int(&self.types, p, v as i64))
                }
            }
            ExprKind::RuneLit(cp) => {
                let ty = match (expected, exp_peeled) {
                    (Some(t), Some(p)) if self.types.is_integer(p) => t,
                    _ => TyId::I32,
                };
                let p = self.peel_ty(ty);
                if let Err(max) = check_rune_fits_ty(&self.types, cp, p) {
                    self.emit_rune_overflow(cp, ty, max, span);
                    return None;
                }
                if self.types.is_unsigned_int(p) {
                    (ty, ConstValue::Uint(u64::from(cp)))
                } else {
                    (ty, ConstValue::Int(i64::from(cp)))
                }
            }
            ExprKind::FloatLit(bits) => {
                let ty = match (expected, exp_peeled) {
                    (Some(t), Some(p)) if self.types.is_float(p) => t,
                    _ => TyId::F64,
                };
                (ty, ConstValue::Float(bits))
            }
            ExprKind::BoolLit(b) => {
                let ty = match (expected, exp_peeled) {
                    (Some(t), Some(TyId::BOOL)) => t,
                    _ => TyId::BOOL,
                };
                (ty, ConstValue::Bool(b))
            }
            ExprKind::StrLit(sym) => {
                let ty = match (expected, exp_peeled) {
                    (Some(t), Some(TyId::STRING)) => t,
                    _ => TyId::STRING,
                };
                (ty, ConstValue::Str(self.interner.resolve(sym).to_owned()))
            }
            ExprKind::Ident(sym) => {
                let ctx = self.ast.expr_context(expr_id);
                match local_consts.get(&(sym, ctx)) {
                    Some(LocalConstEntry::Const(ty, val)) => (*ty, val.clone()),
                    Some(LocalConstEntry::ShadowedByVar) => {
                        let name = self.interner.resolve(sym);
                        self.diagnostics.push(
                            Diagnostic::error(format!("`{name}` is not a compile-time constant"))
                                .with_code("E0291")
                                .with_label(span, "expected a constant expression"),
                        );
                        return None;
                    }
                    None if type_params.iter().any(|p| p.name == sym) => {
                        let name = self.interner.resolve(sym);
                        self.diagnostics.push(
                            Diagnostic::error(format!("`{name}` is not a compile-time constant"))
                                .with_code("E0291")
                                .with_label(span, "expected a constant expression"),
                        );
                        return None;
                    }
                    None => match self.lookup_or_eval_const(pkg, sym, Some(span)) {
                        ConstLookup::Found(cid) => {
                            let c = &self.consts[cid.index()];
                            (c.ty, c.value.clone())
                        }
                        ConstLookup::Failed => return None,
                        ConstLookup::NotFound => {
                            let name = self.interner.resolve(sym);
                            self.diagnostics.push(
                                Diagnostic::error(format!(
                                    "`{name}` is not a compile-time constant"
                                ))
                                .with_code("E0291")
                                .with_label(span, "expected a constant expression"),
                            );
                            return None;
                        }
                    },
                }
            }
            ExprKind::Field {
                base,
                field,
                field_span,
            } => {
                if let ExprKind::Ident(pkg_alias) = self.ast.expr_kind(base)
                    && !type_params.iter().any(|p| p.name == pkg_alias)
                    && !local_consts.contains_key(&(pkg_alias, self.ast.expr_context(base)))
                    && let Some(target_pkg) =
                        self.lookup_import(self.ast.expr_span(base).file, pkg_alias)
                {
                    match self.lookup_or_eval_const(target_pkg, field, Some(span)) {
                        ConstLookup::Found(cid) => {
                            self.check_exported(pkg, target_pkg, field, field_span, "constant");
                            let c = &self.consts[cid.index()];
                            (c.ty, c.value.clone())
                        }
                        ConstLookup::Failed => {
                            self.check_exported(pkg, target_pkg, field, field_span, "constant");
                            return None;
                        }
                        ConstLookup::NotFound => {
                            self.diagnostics.push(
                                Diagnostic::error("expected a compile-time constant expression")
                                    .with_code("E0291")
                                    .with_label(span, "not a constant expression"),
                            );
                            return None;
                        }
                    }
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
                let (ty, val) =
                    self.eval_const_expr(pkg, operand, expected, local_consts, type_params)?;
                let ty_p = self.peel_ty(ty);
                match (op, val) {
                    (UnaryOp::Neg, ConstValue::Int(v)) => {
                        (ty, cast_const_int(&self.types, ty_p, v.wrapping_neg()))
                    }
                    (UnaryOp::Neg, ConstValue::Float(bits)) => {
                        (ty, ConstValue::Float((-f64::from_bits(bits)).to_bits()))
                    }
                    (UnaryOp::Not, ConstValue::Bool(b)) => (ty, ConstValue::Bool(!b)),
                    (UnaryOp::BitNot, ConstValue::Int(v)) => {
                        (ty, cast_const_int(&self.types, ty_p, !v))
                    }
                    (UnaryOp::BitNot, ConstValue::Uint(v)) => {
                        (ty, cast_const_uint(&self.types, ty_p, !v))
                    }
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
                if matches!(op, BinaryOp::Shl | BinaryOp::Shr) {
                    let (lty, lval) =
                        self.eval_const_expr(pkg, lhs, expected, local_consts, type_params)?;
                    let (_rty, rval) =
                        self.eval_const_expr(pkg, rhs, None, local_consts, type_params)?;
                    let lty_p = self.peel_ty(lty);
                    let width: u32 = match *self.types.kind(lty_p) {
                        TyKind::I8 | TyKind::U8 => 8,
                        TyKind::I16 | TyKind::U16 => 16,
                        TyKind::I32 | TyKind::U32 => 32,
                        TyKind::I64 | TyKind::U64 | TyKind::Int | TyKind::Uint => 64,
                        _ => {
                            self.diagnostics.push(
                                Diagnostic::error("cannot shift non-integer constant")
                                    .with_code("E0291")
                                    .with_label(
                                        self.ast.expr_span(lhs),
                                        "expected an integer constant",
                                    ),
                            );
                            return None;
                        }
                    };
                    let shift: u32 = match rval {
                        ConstValue::Int(b) => {
                            if b < 0 {
                                self.diagnostics.push(
                                    Diagnostic::error(
                                        "negative shift count in constant expression",
                                    )
                                    .with_code("E0291")
                                    .with_label(
                                        self.ast.expr_span(rhs),
                                        "shift count cannot be negative",
                                    ),
                                );
                                return None;
                            }
                            if (b as u64) >= u64::from(width) {
                                let ty_s = self.ty_name(lty);
                                self.diagnostics.push(
                                    Diagnostic::error(format!(
                                        "shift count {b} overflows type `{ty_s}` (width {width})"
                                    ))
                                    .with_code("E0291")
                                    .with_label(
                                        self.ast.expr_span(rhs),
                                        format!("shift count must be less than {width}"),
                                    ),
                                );
                                return None;
                            }
                            b as u32
                        }
                        ConstValue::Uint(b) => {
                            if b >= u64::from(width) {
                                let ty_s = self.ty_name(lty);
                                self.diagnostics.push(
                                    Diagnostic::error(format!(
                                        "shift count {b} overflows type `{ty_s}` (width {width})"
                                    ))
                                    .with_code("E0291")
                                    .with_label(
                                        self.ast.expr_span(rhs),
                                        format!("shift count must be less than {width}"),
                                    ),
                                );
                                return None;
                            }
                            b as u32
                        }
                        _ => {
                            self.diagnostics.push(
                                Diagnostic::error("shift count must be an integer constant")
                                    .with_code("E0291")
                                    .with_label(
                                        self.ast.expr_span(rhs),
                                        "expected an integer constant",
                                    ),
                            );
                            return None;
                        }
                    };
                    let shifted = match (lval, self.types.kind(lty_p), op) {
                        (ConstValue::Int(a), TyKind::I8, BinaryOp::Shl) => {
                            ConstValue::Int(i64::from((a as i8).wrapping_shl(shift)))
                        }
                        (ConstValue::Int(a), TyKind::I8, BinaryOp::Shr) => {
                            ConstValue::Int(i64::from((a as i8).wrapping_shr(shift)))
                        }
                        (ConstValue::Int(a), TyKind::I16, BinaryOp::Shl) => {
                            ConstValue::Int(i64::from((a as i16).wrapping_shl(shift)))
                        }
                        (ConstValue::Int(a), TyKind::I16, BinaryOp::Shr) => {
                            ConstValue::Int(i64::from((a as i16).wrapping_shr(shift)))
                        }
                        (ConstValue::Int(a), TyKind::I32, BinaryOp::Shl) => {
                            ConstValue::Int(i64::from((a as i32).wrapping_shl(shift)))
                        }
                        (ConstValue::Int(a), TyKind::I32, BinaryOp::Shr) => {
                            ConstValue::Int(i64::from((a as i32).wrapping_shr(shift)))
                        }
                        (ConstValue::Int(a), _, BinaryOp::Shl) => {
                            ConstValue::Int(a.wrapping_shl(shift))
                        }
                        (ConstValue::Int(a), _, BinaryOp::Shr) => {
                            ConstValue::Int(a.wrapping_shr(shift))
                        }
                        (ConstValue::Uint(a), TyKind::U8, BinaryOp::Shl) => {
                            ConstValue::Uint(u64::from((a as u8).wrapping_shl(shift)))
                        }
                        (ConstValue::Uint(a), TyKind::U8, BinaryOp::Shr) => {
                            ConstValue::Uint(u64::from((a as u8).wrapping_shr(shift)))
                        }
                        (ConstValue::Uint(a), TyKind::U16, BinaryOp::Shl) => {
                            ConstValue::Uint(u64::from((a as u16).wrapping_shl(shift)))
                        }
                        (ConstValue::Uint(a), TyKind::U16, BinaryOp::Shr) => {
                            ConstValue::Uint(u64::from((a as u16).wrapping_shr(shift)))
                        }
                        (ConstValue::Uint(a), TyKind::U32, BinaryOp::Shl) => {
                            ConstValue::Uint(u64::from((a as u32).wrapping_shl(shift)))
                        }
                        (ConstValue::Uint(a), TyKind::U32, BinaryOp::Shr) => {
                            ConstValue::Uint(u64::from((a as u32).wrapping_shr(shift)))
                        }
                        (ConstValue::Uint(a), _, BinaryOp::Shl) => {
                            ConstValue::Uint(a.wrapping_shl(shift))
                        }
                        (ConstValue::Uint(a), _, BinaryOp::Shr) => {
                            ConstValue::Uint(a.wrapping_shr(shift))
                        }
                        _ => {
                            self.diagnostics.push(
                                Diagnostic::error("invalid constant shift operation")
                                    .with_code("E0291")
                                    .with_label(span, "cannot evaluate at compile time"),
                            );
                            return None;
                        }
                    };
                    (lty, shifted)
                } else {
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
                    let (lty, lval, rval) = if operand_exp.is_none()
                        && self.const_expr_is_untyped_int(lhs)
                        && !self.const_expr_is_untyped_int(rhs)
                    {
                        let (rty, rval) =
                            self.eval_const_expr(pkg, rhs, None, local_consts, type_params)?;
                        let rty_p = self.peel_ty(rty);
                        let lhs_exp = if self.types.is_integer(rty_p) {
                            Some(rty)
                        } else {
                            None
                        };
                        let (lty, lval) =
                            self.eval_const_expr(pkg, lhs, lhs_exp, local_consts, type_params)?;
                        if rty != lty && rty != TyId::ERROR && lty != TyId::ERROR {
                            let exp_s = self.ty_name(lty);
                            let got_s = self.ty_name(rty);
                            self.diagnostics.push(
                                Diagnostic::error(format!(
                                    "mismatched constant type: expected `{exp_s}`, found `{got_s}`"
                                ))
                                .with_code("E0206")
                                .with_label(self.ast.expr_span(rhs), format!("expected `{exp_s}`")),
                            );
                            return None;
                        }
                        (lty, lval, rval)
                    } else {
                        let (lty, lval) =
                            self.eval_const_expr(pkg, lhs, operand_exp, local_consts, type_params)?;
                        let (_rty, rval) =
                            self.eval_const_expr(pkg, rhs, Some(lty), local_consts, type_params)?;
                        (lty, lval, rval)
                    };
                    let lty_p = self.peel_ty(lty);
                    match (lval, rval) {
                        (ConstValue::Int(a), ConstValue::Int(b)) => match op {
                            BinaryOp::Add => {
                                (lty, cast_const_int(&self.types, lty_p, a.wrapping_add(b)))
                            }
                            BinaryOp::Sub => {
                                (lty, cast_const_int(&self.types, lty_p, a.wrapping_sub(b)))
                            }
                            BinaryOp::Mul => {
                                (lty, cast_const_int(&self.types, lty_p, a.wrapping_mul(b)))
                            }
                            BinaryOp::Div if b != 0 => {
                                (lty, cast_const_int(&self.types, lty_p, a.wrapping_div(b)))
                            }
                            BinaryOp::Mod if b != 0 => {
                                (lty, cast_const_int(&self.types, lty_p, a.wrapping_rem(b)))
                            }
                            BinaryOp::BitAnd => (lty, cast_const_int(&self.types, lty_p, a & b)),
                            BinaryOp::BitOr => (lty, cast_const_int(&self.types, lty_p, a | b)),
                            BinaryOp::BitXor => (lty, cast_const_int(&self.types, lty_p, a ^ b)),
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
                            BinaryOp::Add => {
                                (lty, cast_const_uint(&self.types, lty_p, a.wrapping_add(b)))
                            }
                            BinaryOp::Sub => {
                                (lty, cast_const_uint(&self.types, lty_p, a.wrapping_sub(b)))
                            }
                            BinaryOp::Mul => {
                                (lty, cast_const_uint(&self.types, lty_p, a.wrapping_mul(b)))
                            }
                            BinaryOp::Div if b != 0 => {
                                (lty, cast_const_uint(&self.types, lty_p, a / b))
                            }
                            BinaryOp::Mod if b != 0 => {
                                (lty, cast_const_uint(&self.types, lty_p, a % b))
                            }
                            BinaryOp::BitAnd => (lty, cast_const_uint(&self.types, lty_p, a & b)),
                            BinaryOp::BitOr => (lty, cast_const_uint(&self.types, lty_p, a | b)),
                            BinaryOp::BitXor => (lty, cast_const_uint(&self.types, lty_p, a ^ b)),
                            BinaryOp::Eq => (TyId::BOOL, ConstValue::Bool(a == b)),
                            BinaryOp::NotEq => (TyId::BOOL, ConstValue::Bool(a != b)),
                            BinaryOp::Lt => (TyId::BOOL, ConstValue::Bool(a < b)),
                            BinaryOp::LtEq => (TyId::BOOL, ConstValue::Bool(a <= b)),
                            BinaryOp::Gt => (TyId::BOOL, ConstValue::Bool(a > b)),
                            BinaryOp::GtEq => (TyId::BOOL, ConstValue::Bool(a >= b)),
                            _ => {
                                self.diagnostics.push(
                                    Diagnostic::error(
                                        "invalid constant unsigned integer operation",
                                    )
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
                            BinaryOp::And => (lty, ConstValue::Bool(a && b)),
                            BinaryOp::Or => (lty, ConstValue::Bool(a || b)),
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
                            BinaryOp::Add => (lty, ConstValue::Str(format!("{a}{b}"))),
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
                                Diagnostic::error(
                                    "mismatched operand types in constant expression",
                                )
                                .with_code("E0291")
                                .with_label(span, "incompatible constant operand types"),
                            );
                            return None;
                        }
                    }
                }
            }
            ExprKind::Call { callee, args } => {
                let arg_ids: Vec<_> = self.ast.expr_slice(args).to_vec();
                let target_ty = if let ExprKind::Ident(sym) = self.ast.expr_kind(callee)
                    && !type_params.iter().any(|p| p.name == sym)
                    && !local_consts.contains_key(&(sym, self.ast.expr_context(callee)))
                {
                    self.resolve_const_conv_target(pkg, pkg, sym, self.ast.expr_span(callee))
                } else {
                    None
                };
                if let Some(target_ty) = target_ty
                    && arg_ids.len() == 1
                {
                    self.eval_const_conversion(
                        pkg,
                        target_ty,
                        arg_ids[0],
                        span,
                        local_consts,
                        type_params,
                    )?
                } else {
                    if !(self.defer_const_assoc && self.hit_deferred_const_assoc) {
                        self.diagnostics.push(
                            Diagnostic::error(
                                "function call is not allowed in a constant expression",
                            )
                            .with_code("E0291")
                            .with_label(span, "expected a compile-time constant"),
                        );
                    }
                    return None;
                }
            }
            ExprKind::MethodCall {
                receiver,
                method,
                method_span,
                type_args,
                args,
            } => {
                let arg_ids: Vec<_> = self.ast.expr_slice(args).to_vec();
                let target_ty = if type_args.is_empty()
                    && let ExprKind::Ident(pkg_alias) = self.ast.expr_kind(receiver)
                    && !type_params.iter().any(|p| p.name == pkg_alias)
                    && !local_consts.contains_key(&(pkg_alias, self.ast.expr_context(receiver)))
                    && let Some(target_pkg) =
                        self.lookup_import(self.ast.expr_span(receiver).file, pkg_alias)
                {
                    self.resolve_const_conv_target(pkg, target_pkg, method, method_span)
                } else {
                    None
                };
                if let Some(target_ty) = target_ty
                    && arg_ids.len() == 1
                {
                    self.eval_const_conversion(
                        pkg,
                        target_ty,
                        arg_ids[0],
                        span,
                        local_consts,
                        type_params,
                    )?
                } else {
                    if !(self.defer_const_assoc && self.hit_deferred_const_assoc) {
                        self.diagnostics.push(
                            Diagnostic::error(
                                "method call is not allowed in a constant expression",
                            )
                            .with_code("E0291")
                            .with_label(span, "expected a compile-time constant"),
                        );
                    }
                    return None;
                }
            }
            ExprKind::MacroCall {
                name, name_span, ..
            } => {
                let mname = self.interner.resolve(name);
                self.diagnostics.push(
                    Diagnostic::error(format!("unexpanded macro invocation `{mname}!`"))
                        .with_code("E0270")
                        .with_label(name_span, "macro was not expanded"),
                );
                return None;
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

    fn resolve_const_conv_target(
        &mut self,
        from_pkg: PkgId,
        target_pkg: PkgId,
        sym: Symbol,
        span: Span,
    ) -> Option<TyId> {
        if self.func_by_name.contains_key(&(target_pkg, sym))
            || self.global_by_name.contains_key(&(target_pkg, sym))
            || self.pkg_value_names.contains(&(target_pkg, sym))
            || self.has_pkg_const(target_pkg, sym)
        {
            return None;
        }
        if let Some(&aid) = self.alias_by_name.get(&(target_pkg, sym))
            && !self.alias_has_type_params(aid)
        {
            self.record_macro_dep(MacroItemKey::TypeAlias(aid));
            if self.header_stripping
                && let Some(cur) = self.active_macro_item
            {
                self.header_const_deps
                    .entry(cur)
                    .or_default()
                    .push(HeaderConstDep::TypeAlias(aid));
            }
            self.check_exported(from_pkg, target_pkg, sym, span, "type alias");
            let prev_defer = self.defer_interface_object_safety;
            self.defer_interface_object_safety = true;
            let target = self.ensure_alias_resolved(aid);
            self.defer_interface_object_safety = prev_defer;
            if headers::ty_contains_error(&self.types, target) {
                if self.header_stripping
                    && self.defer_const_assoc
                    && self.deferred_pre_impl_aliases.contains(&aid)
                {
                    self.hit_deferred_const_assoc = true;
                }
                return None;
            }
            return Some(target);
        }
        if let Some(OwnerType::Newtype(nid)) = self.type_by_name.get(&(target_pkg, sym)).copied()
            && self.newtypes[nid.index()].type_params.is_empty()
        {
            self.record_macro_dep(MacroItemKey::Newtype(nid));
            if self.header_stripping
                && let Some(cur) = self.active_macro_item
            {
                self.header_const_deps
                    .entry(cur)
                    .or_default()
                    .push(HeaderConstDep::Newtype(nid));
            }
            self.check_exported(from_pkg, target_pkg, sym, span, "type");
            self.ensure_newtype_resolved(nid);
            let nt_ty = self.types.newtype_ty(nid, Vec::new());
            if self.header_stripping
                && self.defer_const_assoc
                && (self
                    .deferred_pre_impl_items
                    .contains(&MacroItemKey::Newtype(nid))
                    || headers::ty_contains_error(
                        &self.types,
                        self.newtypes[nid.index()].underlying,
                    )
                    || self.peel_ty(nt_ty) == TyId::ERROR)
            {
                self.hit_deferred_const_assoc = true;
                return None;
            }
            return Some(nt_ty);
        }
        if self.has_pkg_type_decl(target_pkg, sym) {
            return None;
        }
        if from_pkg == target_pkg {
            match self.interner.resolve(sym) {
                "string" => return Some(TyId::STRING),
                "bool" => return Some(TyId::BOOL),
                _ => {}
            }
            if let Some(num) = self.primitive_numeric_ty(sym) {
                return Some(num);
            }
        }
        None
    }

    fn eval_const_conversion(
        &mut self,
        pkg: PkgId,
        target_ty: TyId,
        arg_expr: mink_ast::ExprId,
        span: Span,
        local_consts: &HashMap<(Symbol, SyntaxContext), LocalConstEntry>,
        type_params: &[TypeParamDef],
    ) -> Option<(TyId, ConstValue)> {
        let dst_p = self.peel_ty(target_ty);
        let has_deferred_arr = ty_contains_deferred_array(&self.types, target_ty)
            || ty_contains_deferred_array(&self.types, dst_p);
        if self.defer_const_assoc
            && (iface::ty_contains_any_assoc(&self.types, target_ty)
                || iface::ty_contains_any_assoc(&self.types, dst_p)
                || has_deferred_arr)
        {
            self.hit_deferred_const_assoc = true;
            return None;
        }
        if has_deferred_arr {
            self.diagnostics.push(
                Diagnostic::error(
                    "constant conversion target has a cyclic or unresolved array length",
                )
                .with_code("E0291")
                .with_label(span, "cyclic or unresolved array length"),
            );
            return None;
        }
        let (_, val) = self.eval_const_expr(pkg, arg_expr, None, local_consts, type_params)?;
        if dst_p == TyId::STRING {
            let s = match val {
                ConstValue::Int(v) => {
                    let ch = if (0..=0x10_FFFF).contains(&v) {
                        char::from_u32(v as u32).unwrap_or('\u{FFFD}')
                    } else {
                        '\u{FFFD}'
                    };
                    ch.to_string()
                }
                ConstValue::Uint(v) => {
                    let ch = if v <= 0x10_FFFF {
                        char::from_u32(v as u32).unwrap_or('\u{FFFD}')
                    } else {
                        '\u{FFFD}'
                    };
                    ch.to_string()
                }
                ConstValue::Str(s) => s,
                _ => {
                    self.diagnostics.push(
                        Diagnostic::error(
                            "cannot convert non-integer value to `string` in constant",
                        )
                        .with_code("E0291")
                        .with_label(span, "expected an integer, rune, or string constant"),
                    );
                    return None;
                }
            };
            return Some((target_ty, ConstValue::Str(s)));
        }
        if dst_p == TyId::BOOL {
            return match val {
                ConstValue::Bool(b) => Some((target_ty, ConstValue::Bool(b))),
                _ => {
                    self.diagnostics.push(
                        Diagnostic::error("cannot convert non-bool value to `bool` in constant")
                            .with_code("E0291")
                            .with_label(span, "expected a boolean constant"),
                    );
                    None
                }
            };
        }
        if self.types.is_numeric(dst_p) {
            let casted = match val {
                ConstValue::Int(v) => cast_const_int(&self.types, dst_p, v),
                ConstValue::Uint(v) => cast_const_uint(&self.types, dst_p, v),
                ConstValue::Float(bits) => {
                    let f = f64::from_bits(bits);
                    if self.types.is_float(dst_p) {
                        ConstValue::Float(bits)
                    } else if self.types.is_unsigned_int(dst_p) {
                        cast_const_uint(&self.types, dst_p, f as u64)
                    } else {
                        cast_const_int(&self.types, dst_p, f as i64)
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
            return Some((target_ty, casted));
        }
        let ts = self.ty_name(target_ty);
        self.diagnostics.push(
            Diagnostic::error(format!("cannot convert to `{ts}` in a constant expression"))
                .with_code("E0291")
                .with_label(span, "unsupported constant conversion"),
        );
        None
    }

    fn const_expr_is_untyped_int(&self, expr: mink_ast::ExprId) -> bool {
        use mink_ast::{BinaryOp, ExprKind, UnaryOp};
        match self.ast.expr_kind(expr) {
            ExprKind::IntLit(_) => true,
            ExprKind::Unary {
                op: UnaryOp::Neg | UnaryOp::BitNot,
                operand,
            } => self.const_expr_is_untyped_int(operand),
            ExprKind::Binary { op, lhs, rhs } => match op {
                BinaryOp::Shl | BinaryOp::Shr => self.const_expr_is_untyped_int(lhs),
                BinaryOp::Add
                | BinaryOp::Sub
                | BinaryOp::Mul
                | BinaryOp::Div
                | BinaryOp::Mod
                | BinaryOp::BitAnd
                | BinaryOp::BitOr
                | BinaryOp::BitXor => {
                    self.const_expr_is_untyped_int(lhs) && self.const_expr_is_untyped_int(rhs)
                }
                _ => false,
            },
            _ => false,
        }
    }

    pub(crate) fn emit_rune_overflow(&mut self, cp: u32, ty: TyId, max: u32, span: Span) {
        let ty_s = self.ty_name(ty);
        self.diagnostics.push(
            Diagnostic::error(format!(
                "rune literal U+{cp:04X} ({cp}) overflows type `{ty_s}`"
            ))
            .with_code("E0294")
            .with_label(
                span,
                format!("value {cp} exceeds maximum `{max}` for `{ty_s}`"),
            ),
        );
    }

    pub(crate) fn primitive_numeric_ty(&self, sym: Symbol) -> Option<TyId> {
        match self.interner.resolve(sym) {
            "int" => Some(TyId::INT),
            "uint" => Some(TyId::UINT),
            "i8" => Some(TyId::I8),
            "i16" => Some(TyId::I16),
            "i32" | "rune" => Some(TyId::I32),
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

    fn validate_non_extern_attrs(&mut self, decl_id: DeclId) {
        let attr_ids: Vec<_> = self.ast.attr_slice(self.ast.decl_attrs(decl_id)).to_vec();
        for aid in attr_ids {
            if self.ast.attrs.pkg()[aid.index()].is_some() {
                continue;
            }
            let aname = self.interner.resolve(self.ast.attrs.name()[aid.index()]);
            if matches!(aname, "link" | "link_name") {
                let aspan = self.ast.attrs.span()[aid.index()];
                self.diagnostics.push(
                    Diagnostic::error(format!(
                        "`#[{aname}]` attribute is only allowed on `extern \"C\"` declarations"
                    ))
                    .with_code("E0424")
                    .with_label(aspan, "misplaced FFI attribute"),
                );
            }
        }
    }

    fn validate_extern_block_attrs(
        &mut self,
        decl_id: DeclId,
        abi: Symbol,
        abi_span: Span,
    ) -> Vec<String> {
        let abi_str = self.interner.resolve(abi);
        if abi_str != "C" {
            self.diagnostics.push(
                Diagnostic::error(format!("unsupported `extern` ABI `{abi_str}`"))
                    .with_code("E0425")
                    .with_label(abi_span, "unsupported ABI")
                    .with_help("only `extern \"C\"` is supported"),
            );
        }
        let mut libs = Vec::new();
        let mut seen = HashSet::new();
        let attr_ids: Vec<_> = self.ast.attr_slice(self.ast.decl_attrs(decl_id)).to_vec();
        for aid in attr_ids {
            if self.ast.attrs.pkg()[aid.index()].is_some() {
                continue;
            }
            let aname = self.interner.resolve(self.ast.attrs.name()[aid.index()]);
            let aspan = self.ast.attrs.span()[aid.index()];
            match aname {
                "link" => {
                    self.extract_validated_link_attr(aid, aspan, &mut libs, &mut seen);
                }
                "link_name" => {
                    self.diagnostics.push(
                        Diagnostic::error(
                            "`#[link_name]` cannot be applied to an `extern \"C\"` block",
                        )
                        .with_code("E0427")
                        .with_label(aspan, "move `#[link_name]` onto an individual function"),
                    );
                }
                "derive" | "derive_macro" | "attr_macro" => {
                    self.diagnostics.push(
                        Diagnostic::error(format!(
                            "`#[{aname}]` cannot be applied to an `extern \"C\"` block"
                        ))
                        .with_code("E0424")
                        .with_label(aspan, "invalid attribute on `extern \"C\"` block"),
                    );
                }
                _ => {}
            }
        }
        libs
    }

    fn extract_validated_link_attr(
        &mut self,
        aid: mink_ast::AttrId,
        aspan: Span,
        libs: &mut Vec<String>,
        seen: &mut HashSet<String>,
    ) {
        let AttrKind::List(arg_range) = self.ast.attrs.kind()[aid.index()] else {
            self.diagnostics.push(
                Diagnostic::error("`#[link]` attribute requires `#[link(name = \"...\")]`")
                    .with_code("E0426")
                    .with_label(aspan, "invalid `#[link]` attribute"),
            );
            return;
        };
        if arg_range.is_empty() {
            self.diagnostics.push(
                Diagnostic::error("`#[link()]` attribute requires a `name = \"...\"` argument")
                    .with_code("E0426")
                    .with_label(aspan, "missing `name = \"...\"` argument"),
            );
            return;
        }
        let arg_ids: Vec<_> = self.ast.attr_arg_slice(arg_range).to_vec();
        for arg_id in arg_ids {
            let arg_span = self.ast.attr_args.span()[arg_id.index()];
            let key_opt = self.ast.attr_args.key()[arg_id.index()];
            let val_expr = self.ast.attr_args.value()[arg_id.index()];
            let Some((key_sym, _)) = key_opt else {
                self.diagnostics.push(
                    Diagnostic::error("invalid argument in `#[link(...)]` attribute")
                        .with_code("E0426")
                        .with_label(arg_span, "expected `name = \"...\"`"),
                );
                continue;
            };
            if self.interner.resolve(key_sym) != "name" {
                self.diagnostics.push(
                    Diagnostic::error("invalid argument in `#[link(...)]` attribute")
                        .with_code("E0426")
                        .with_label(arg_span, "expected `name = \"...\"`"),
                );
                continue;
            }
            let ExprKind::StrLit(val_sym) = self.ast.expr_kind(val_expr) else {
                self.diagnostics.push(
                    Diagnostic::error("invalid argument in `#[link(...)]` attribute")
                        .with_code("E0426")
                        .with_label(arg_span, "expected `name = \"...\"`"),
                );
                continue;
            };
            let val_span = self.ast.expr_span(val_expr);
            let val_str = self.interner.resolve(val_sym);
            if val_str.is_empty()
                || val_str.contains('\0')
                || val_str.starts_with('-')
                || val_str.bytes().any(|b| b <= 0x20 || b == 0x7f)
            {
                self.diagnostics.push(
                    Diagnostic::error(format!(
                        "invalid library name `{}` in `#[link(name = \"...\")]`",
                        val_str.escape_default()
                    ))
                    .with_code("E0426")
                    .with_label(val_span, "invalid native library name"),
                );
                continue;
            }
            if seen.insert(val_str.to_owned()) {
                libs.push(val_str.to_owned());
            }
        }
    }

    fn register_extern_func(
        &mut self,
        pkg: PkgId,
        decl_id: DeclId,
        block_libs: &[String],
    ) -> Option<FuncId> {
        let DeclKind::ExternFunc {
            abi,
            abi_span,
            name,
            name_span,
            params,
            return_type,
        } = self.ast.decl_kind(decl_id)
        else {
            return None;
        };

        if let Some(&prev_id) = self.func_by_name.get(&(pkg, name)) {
            let prev_span = self.functions[prev_id.index()].name_span;
            self.with_deferred_item(MacroItemKey::Func(prev_id), |this| {
                let fn_name = this.interner.resolve(name);
                this.diagnostics.push(
                    Diagnostic::error(format!("duplicate function `{fn_name}`"))
                        .with_code("E0200")
                        .with_label(name_span, format!("`{fn_name}` redefined here"))
                        .with_secondary_label(prev_span, "previous definition here"),
                );
            });
            return None;
        }

        let abi_str = self.interner.resolve(abi).to_owned();
        if abi_str != "C" {
            self.diagnostics.push(
                Diagnostic::error(format!("unsupported `extern` ABI `{abi_str}`"))
                    .with_code("E0425")
                    .with_label(abi_span, "unsupported ABI")
                    .with_help("only `extern \"C\"` is supported"),
            );
        }

        let mut link_libs: Vec<String> = Vec::new();
        let mut seen_libs: HashSet<String> = HashSet::new();
        for lib in block_libs {
            if seen_libs.insert(lib.clone()) {
                link_libs.push(lib.clone());
            }
        }
        let mut c_link_name: Option<String> = None;
        let mut first_link_name_span: Option<Span> = None;
        let attr_ids: Vec<_> = self.ast.attr_slice(self.ast.decl_attrs(decl_id)).to_vec();
        for aid in attr_ids {
            if self.ast.attrs.pkg()[aid.index()].is_some() {
                continue;
            }
            let aname = self.interner.resolve(self.ast.attrs.name()[aid.index()]);
            let aspan = self.ast.attrs.span()[aid.index()];
            match aname {
                "link" => {
                    self.extract_validated_link_attr(aid, aspan, &mut link_libs, &mut seen_libs);
                }
                "link_name" => {
                    if let Some(prev) = first_link_name_span {
                        self.diagnostics.push(
                            Diagnostic::error(
                                "duplicate `#[link_name]` attribute on `extern \"C\"` function",
                            )
                            .with_code("E0427")
                            .with_label(aspan, "duplicate `#[link_name]` attribute")
                            .with_secondary_label(prev, "previous `#[link_name]` attribute here"),
                        );
                        continue;
                    }
                    first_link_name_span = Some(aspan);
                    match self.ast.attrs.kind()[aid.index()] {
                        AttrKind::NameValue(expr_id) => {
                            if let ExprKind::StrLit(value) = self.ast.expr_kind(expr_id) {
                                let value_span = self.ast.expr_span(expr_id);
                                let val_str = self.interner.resolve(value);
                                if val_str.is_empty()
                                    || val_str.contains('\0')
                                    || val_str.bytes().any(|b| b <= 0x20 || b == 0x7f)
                                {
                                    self.diagnostics.push(
                                        Diagnostic::error(format!(
                                            "invalid C symbol name `{}` in `#[link_name = \"...\"]`",
                                            val_str.escape_default()
                                        ))
                                        .with_code("E0427")
                                        .with_label(value_span, "invalid C symbol name"),
                                    );
                                } else {
                                    c_link_name = Some(val_str.to_owned());
                                }
                            } else {
                                self.diagnostics.push(
                                    Diagnostic::error(
                                        "`#[link_name]` attribute requires `#[link_name = \"...\"]`",
                                    )
                                    .with_code("E0427")
                                    .with_label(aspan, "invalid `#[link_name]` attribute"),
                                );
                            }
                        }
                        _ => {
                            self.diagnostics.push(
                                Diagnostic::error(
                                    "`#[link_name]` attribute requires `#[link_name = \"...\"]`",
                                )
                                .with_code("E0427")
                                .with_label(aspan, "invalid `#[link_name]` attribute"),
                            );
                        }
                    }
                }
                "derive" | "derive_macro" | "attr_macro" => {
                    self.diagnostics.push(
                        Diagnostic::error(format!(
                            "`#[{aname}]` cannot be applied to an `extern \"C\"` function"
                        ))
                        .with_code("E0424")
                        .with_label(aspan, "invalid attribute on `extern \"C\"` function"),
                    );
                }
                _ => {}
            }
        }

        let fn_scope = TypeScope::empty(pkg);
        let fn_name_str = self.interner.resolve(name).to_owned();
        let mut seen_params: HashMap<(Symbol, SyntaxContext), Span> = HashMap::new();
        let mut param_sigs = Vec::new();
        let param_ids: Vec<_> = self.ast.param_slice(params).to_vec();
        for pid in param_ids {
            let pname = self.ast.params.name()[pid.index()];
            let pname_span = self.ast.params.name_span()[pid.index()];
            let pctx = self.ast.params.context()[pid.index()];
            let pty_id = self.ast.params.ty()[pid.index()];
            let pty_span = self.ast.type_span(pty_id);
            let is_var = self.ast.params.is_variadic()[pid.index()];
            if is_var {
                self.diagnostics.push(
                    Diagnostic::error(format!(
                        "extern \"C\" function `{fn_name_str}` cannot have variadic parameter `...`"
                    ))
                    .with_code("E0422")
                    .with_label(
                        self.ast.params.span()[pid.index()],
                        "variadic parameters are not supported in `extern \"C\"`",
                    )
                    .with_help(
                        "Mink variadic parameters pass a `[]T` slice, which is incompatible with C varargs",
                    ),
                );
            }
            let pty = self.resolve_type(pty_id, &fn_scope);
            if !is_var {
                self.check_ffi_safe_type(pty, pty_span, false);
            }
            if pname != self.underscore_sym {
                if let Some(&prev_span) = seen_params.get(&(pname, pctx)) {
                    let s = self.interner.resolve(pname);
                    self.diagnostics.push(
                        Diagnostic::error(format!("duplicate parameter `{s}`"))
                            .with_code("E0201")
                            .with_label(pname_span, "duplicate parameter name")
                            .with_secondary_label(prev_span, "first declared here"),
                    );
                } else {
                    seen_params.insert((pname, pctx), pname_span);
                }
            }
            param_sigs.push((pname, pty, pname_span));
        }

        let (return_ty, return_span) = match return_type {
            Some(ty_id) => {
                let rty = self.resolve_type(ty_id, &fn_scope);
                let rspan = self.ast.type_span(ty_id);
                self.check_ffi_safe_type(rty, rspan, true);
                (rty, rspan)
            }
            None => (TyId::UNIT, name_span),
        };

        let link_name = mink_types::qualify_link_name(pkg, self.pkg_import_path(pkg), &fn_name_str);
        let c_link_name = c_link_name.unwrap_or(fn_name_str);

        let id = FuncId(self.functions.len() as u32);
        self.functions.push(FuncSig {
            id,
            pkg,
            decl: decl_id,
            link_name,
            name,
            name_span,
            type_params: Vec::new(),
            impl_type_param_count: 0,
            owner_ty: None,
            impl_id: None,
            receiver: ReceiverKind::None,
            params: param_sigs,
            variadic_elem: None,
            return_ty,
            return_span,
            body: None,
            extern_info: Some(ExternInfo {
                abi: abi_str,
                c_link_name,
                link_libs,
            }),
            is_closure: false,
            captures: Vec::new(),
        });
        self.func_by_name.insert((pkg, name), id);
        self.decl_to_func[decl_id.index()] = Some(id);
        self.func_locals.push(Vec::new());
        Some(id)
    }

    fn ptr_innermost_is_ast(&mut self, mut ty: TyId) -> bool {
        for _ in 0..64 {
            let p = self.peel_ty(ty);
            match *self.types.kind(p) {
                TyKind::Ptr(inner) => ty = inner,
                TyKind::Ast => return true,
                _ => return false,
            }
        }
        false
    }

    fn check_ffi_safe_type(&mut self, ty: TyId, span: Span, is_return: bool) {
        let peeled = self.peel_ty(ty);
        let kind = self.types.kind(peeled).clone();
        match kind {
            TyKind::Bool
            | TyKind::I8
            | TyKind::I16
            | TyKind::I32
            | TyKind::I64
            | TyKind::U8
            | TyKind::U16
            | TyKind::U32
            | TyKind::U64
            | TyKind::Int
            | TyKind::Uint
            | TyKind::F32
            | TyKind::F64
            | TyKind::Error => {}
            TyKind::Ptr(inner) => {
                if self.ptr_innermost_is_ast(inner) {
                    let ts = self.ty_name(ty);
                    self.diagnostics.push(
                        Diagnostic::error(format!(
                            "compile-time type `{ts}` cannot cross `extern \"C\"` boundary"
                        ))
                        .with_code("E0420")
                        .with_label(span, "`Ast` is a compile-time macro type only"),
                    );
                }
            }
            TyKind::Unit => {
                if !is_return {
                    self.diagnostics.push(
                        Diagnostic::error(
                            "unit type `()` cannot be used as an `extern \"C\"` parameter",
                        )
                        .with_code("E0420")
                        .with_label(span, "not a valid C ABI parameter type"),
                    );
                }
            }
            TyKind::Struct(_, _) => {
                let ts = self.ty_name(ty);
                let action = if is_return {
                    "returned by value"
                } else {
                    "passed by value"
                };
                self.diagnostics.push(
                    Diagnostic::error(format!(
                        "struct type `{ts}` cannot be {action} across `extern \"C\"` boundary"
                    ))
                    .with_code("E0420")
                    .with_label(span, "by-value struct is not FFI-safe")
                    .with_help(format!(
                        "pass struct by pointer `*{ts}` across `extern \"C\"` boundary"
                    )),
                );
            }
            TyKind::String => {
                let ts = self.ty_name(ty);
                self.diagnostics.push(
                    Diagnostic::error(format!(
                        "type `{ts}` is not FFI-safe across `extern \"C\"` boundary"
                    ))
                    .with_code("E0420")
                    .with_label(span, "`string` is a fat `{ptr, len}` value, not NUL-terminated")
                    .with_help(
                        "convert to a NUL-terminated byte slice (`bs := append([]byte(s), 0)`) and pass `&bs[0]` as `*u8`",
                    ),
                );
            }
            TyKind::Slice(_) => {
                let ts = self.ty_name(ty);
                self.diagnostics.push(
                    Diagnostic::error(format!(
                        "slice type `{ts}` is not FFI-safe across `extern \"C\"` boundary"
                    ))
                    .with_code("E0420")
                    .with_label(span, "slices are `{ptr, len, cap}` fat values")
                    .with_help("pass `&slice[0]` as `*T` along with `len(slice)`"),
                );
            }
            TyKind::Array(_, _) => {
                let ts = self.ty_name(ty);
                self.diagnostics.push(
                    Diagnostic::error(format!(
                        "array type `{ts}` cannot be passed by value across `extern \"C\"` boundary"
                    ))
                    .with_code("E0420")
                    .with_label(span, "by-value array is not FFI-safe")
                    .with_help("pass `&arr[0]` as `*T` or a pointer to the array"),
                );
            }
            TyKind::Map(_, _) | TyKind::Chan(_) => {
                let ts = self.ty_name(ty);
                self.diagnostics.push(
                    Diagnostic::error(format!(
                        "GC-managed type `{ts}` is not FFI-safe across `extern \"C\"` boundary"
                    ))
                    .with_code("E0420")
                    .with_label(
                        span,
                        "GC-managed runtime handle cannot cross `extern \"C\"`",
                    ),
                );
            }
            TyKind::Enum(_, _) | TyKind::Option(_) | TyKind::Result(_, _) => {
                let ts = self.ty_name(ty);
                self.diagnostics.push(
                    Diagnostic::error(format!(
                        "tagged enum type `{ts}` is not FFI-safe across `extern \"C\"` boundary"
                    ))
                    .with_code("E0420")
                    .with_label(span, "tagged union layout is not C-ABI-compatible"),
                );
            }
            TyKind::Interface(_) => {
                let ts = self.ty_name(ty);
                self.diagnostics.push(
                    Diagnostic::error(format!(
                        "interface type `{ts}` is not FFI-safe across `extern \"C\"` boundary"
                    ))
                    .with_code("E0420")
                    .with_label(span, "interface fat pointer is not C-ABI-compatible"),
                );
            }
            TyKind::Tuple(_) => {
                let ts = self.ty_name(ty);
                self.diagnostics.push(
                    Diagnostic::error(format!(
                        "tuple type `{ts}` is not FFI-safe across `extern \"C\"` boundary"
                    ))
                    .with_code("E0420")
                    .with_label(span, "tuple aggregate is not C-ABI-compatible")
                    .with_help("use out-parameter pointers `*T` or a pointer to a struct"),
                );
            }
            TyKind::Func { .. } => {
                let ts = self.ty_name(ty);
                self.diagnostics.push(
                    Diagnostic::error(format!(
                        "Mink function type `{ts}` is not FFI-safe across `extern \"C\"` boundary"
                    ))
                    .with_code("E0420")
                    .with_label(span, "Mink `fn` values are `{fn_ptr, env_ptr}` closures, not raw C function pointers"),
                );
            }
            TyKind::Ast => {
                let ts = self.ty_name(ty);
                self.diagnostics.push(
                    Diagnostic::error(format!(
                        "compile-time type `{ts}` cannot cross `extern \"C\"` boundary"
                    ))
                    .with_code("E0420")
                    .with_label(span, "`Ast` is a compile-time macro type only"),
                );
            }
            TyKind::Newtype(_, _) => {
                // `peel_ty` already peeled newtypes; only reachable on a cyclic/unpeelable newtype.
                let ts = self.ty_name(ty);
                self.diagnostics.push(
                    Diagnostic::error(format!(
                        "type `{ts}` is not FFI-safe across `extern \"C\"` boundary"
                    ))
                    .with_code("E0420")
                    .with_label(span, "type cannot cross `extern \"C\"` boundary"),
                );
            }
            TyKind::Param(_, _)
            | TyKind::Assoc { .. }
            | TyKind::IntVar(_)
            | TyKind::FloatVar(_)
            | TyKind::TypeVar(_) => {
                self.diagnostics.push(
                    Diagnostic::error(
                        "`extern \"C\"` functions cannot have generic type parameters",
                    )
                    .with_code("E0421")
                    .with_label(span, "generic type parameter not allowed in `extern \"C\"`"),
                );
            }
        }
    }

    fn c_abi_kind(&mut self, ty: TyId) -> Option<CAbiKind> {
        let peeled = self.peel_ty(ty);
        match *self.types.kind(peeled) {
            TyKind::Unit => Some(CAbiKind::Unit),
            TyKind::Bool => Some(CAbiKind::Bool),
            TyKind::I8 => Some(CAbiKind::I8),
            TyKind::I16 => Some(CAbiKind::I16),
            TyKind::I32 => Some(CAbiKind::I32),
            TyKind::I64 | TyKind::Int => Some(CAbiKind::I64),
            TyKind::U8 => Some(CAbiKind::U8),
            TyKind::U16 => Some(CAbiKind::U16),
            TyKind::U32 => Some(CAbiKind::U32),
            TyKind::U64 | TyKind::Uint => Some(CAbiKind::U64),
            TyKind::F32 => Some(CAbiKind::F32),
            TyKind::F64 => Some(CAbiKind::F64),
            TyKind::Ptr(_) => Some(CAbiKind::Ptr),
            _ => None,
        }
    }

    fn check_extern_c_symbol_conflicts(&mut self) {
        let mut seen: HashMap<String, (Vec<CAbiKind>, CAbiKind, Span)> = HashMap::new();
        let extern_ids: Vec<usize> = self
            .functions
            .iter()
            .enumerate()
            .filter_map(|(i, f)| f.is_extern().then_some(i))
            .collect();
        for idx in extern_ids {
            let Some(c_sym) = self.functions[idx].c_link_name().map(str::to_owned) else {
                continue;
            };
            let name_span = self.functions[idx].name_span;
            let param_tys: Vec<TyId> = self.functions[idx]
                .params
                .iter()
                .map(|&(_, t, _)| t)
                .collect();
            let mut param_abis = Vec::with_capacity(param_tys.len());
            let mut all_valid = true;
            for pty in param_tys {
                if let Some(k) = self.c_abi_kind(pty) {
                    param_abis.push(k);
                } else {
                    all_valid = false;
                    break;
                }
            }
            let Some(ret_abi) = self.c_abi_kind(self.functions[idx].return_ty) else {
                continue;
            };
            if !all_valid {
                continue;
            }
            if let Some((prev_params, prev_ret, prev_span)) = seen.get(&c_sym) {
                if *prev_params != param_abis || *prev_ret != ret_abi {
                    self.diagnostics.push(
                        Diagnostic::error(format!(
                            "conflicting `extern \"C\"` declarations for C symbol `{c_sym}`"
                        ))
                        .with_code("E0428")
                        .with_label(name_span, "incompatible C ABI signature declared here")
                        .with_secondary_label(
                            *prev_span,
                            "previous `extern \"C\"` declaration here",
                        ),
                    );
                }
            } else {
                seen.insert(c_sym, (param_abis, ret_abi, name_span));
            }
        }
    }

    fn check_bodies(&mut self) {
        let count = self.functions.len();
        for idx in 0..count {
            if self.functions[idx].is_closure || self.functions[idx].body.is_none() {
                continue;
            }
            let func = self.functions[idx].clone();
            let _ = body::check_func_body(self, &func);
        }
    }

    fn check_bodies_from_roots(&mut self, roots: &HashSet<DeclId>) -> Vec<bool> {
        let mut checked = vec![false; self.functions.len()];
        let mut queue: VecDeque<FuncId> = VecDeque::new();
        for (idx, f) in self.functions.iter().enumerate() {
            if !f.is_closure && f.body.is_some() && roots.contains(&f.decl) {
                checked[idx] = true;
                queue.push_back(FuncId(idx as u32));
            }
        }
        while let Some(fid) = queue.pop_front() {
            self.demand_item(MacroItemKey::Func(fid));
            if self.functions[fid.index()].body.is_none() {
                continue;
            }
            let func = self.functions[fid.index()].clone();
            let discovered = body::check_func_body(self, &func);
            // Any inline closures created during `check_func_body` were checked inline.
            if checked.len() < self.functions.len() {
                checked.resize(self.functions.len(), true);
            }
            for dep_fid in discovered {
                let idx = dep_fid.index();
                if idx < checked.len() && !checked[idx] {
                    checked[idx] = true;
                    queue.push_back(dep_fid);
                }
            }
        }
        checked
    }

    fn check_func_and_deps(&mut self, root_fid: FuncId, checked: &mut Vec<bool>) {
        if checked.len() < self.functions.len() {
            checked.resize(self.functions.len(), true);
        }
        let idx = root_fid.index();
        if idx >= checked.len() || checked[idx] {
            return;
        }
        let mut queue: VecDeque<FuncId> = VecDeque::new();
        checked[idx] = true;
        queue.push_back(root_fid);
        while let Some(fid) = queue.pop_front() {
            self.demand_item(MacroItemKey::Func(fid));
            if self.functions[fid.index()].body.is_none() {
                continue;
            }
            let func = self.functions[fid.index()].clone();
            let discovered = body::check_func_body(self, &func);
            if checked.len() < self.functions.len() {
                checked.resize(self.functions.len(), true);
            }
            for dep_fid in discovered {
                let didx = dep_fid.index();
                if didx < checked.len() && !checked[didx] {
                    checked[didx] = true;
                    queue.push_back(dep_fid);
                }
            }
        }
    }

    /// Concrete generic function instantiation closure for demand-driven macro checking.
    ///
    /// Starting from `macro_roots` (with empty concrete args), walks every reachable
    /// instantiation edge (`Direct`, `InterfaceBound`, `InterfaceCoercion` — matching
    /// `mink-mono` 1-to-1) and demands substituted signatures, locals, expressions, and
    /// bound proofs so deferred errors or hidden value cycles inside instantiated generic
    /// bodies cannot silently leak into macro MIR/JIT.
    fn demand_concrete_instantiations(&mut self, roots: &HashSet<DeclId>, checked: &mut Vec<bool>) {
        const MAX_INSTS_PER_FUNC: usize = 2048;
        const MAX_INST_TYPE_DEPTH: usize = 128;

        let mut visited: HashSet<(FuncId, Vec<TyId>)> = HashSet::new();
        let mut inst_counts: HashMap<FuncId, usize> = HashMap::new();
        let mut depth_memo: HashMap<TyId, usize> = HashMap::new();
        let mut queue: VecDeque<(FuncId, Vec<TyId>)> = VecDeque::new();

        let try_enqueue = |types: &TypeArena,
                           functions: &[FuncSig],
                           visited: &mut HashSet<(FuncId, Vec<TyId>)>,
                           inst_counts: &mut HashMap<FuncId, usize>,
                           depth_memo: &mut HashMap<TyId, usize>,
                           queue: &mut VecDeque<(FuncId, Vec<TyId>)>,
                           fid: FuncId,
                           args: Vec<TyId>| {
            if fid.index() >= functions.len()
                || args.len() != functions[fid.index()].type_params.len()
            {
                return;
            }
            if args.iter().any(|&t| {
                ty_depth_bounded(types, t, MAX_INST_TYPE_DEPTH, depth_memo) > MAX_INST_TYPE_DEPTH
            }) {
                return;
            }
            let key = (fid, args.clone());
            if visited.contains(&key) {
                return;
            }
            let count = inst_counts.entry(fid).or_insert(0);
            if *count >= MAX_INSTS_PER_FUNC {
                return;
            }
            *count += 1;
            visited.insert(key);
            queue.push_back((fid, args));
        };

        for idx in 0..self.functions.len() {
            let f = &self.functions[idx];
            if !f.is_closure && roots.contains(&f.decl) {
                try_enqueue(
                    &self.types,
                    &self.functions,
                    &mut visited,
                    &mut inst_counts,
                    &mut depth_memo,
                    &mut queue,
                    FuncId(idx as u32),
                    Vec::new(),
                );
            }
        }

        while let Some((fid, concrete_args)) = queue.pop_front() {
            self.demand_item(MacroItemKey::Func(fid));
            self.check_func_and_deps(fid, checked);

            if !concrete_args.is_empty() {
                let tp_bounds: Vec<Vec<InterfaceId>> = self.functions[fid.index()]
                    .type_params
                    .iter()
                    .map(|tp| tp.bounds.clone())
                    .collect();
                for (bounds, &arg_ty) in tp_bounds.into_iter().zip(&concrete_args) {
                    self.demand_ty(arg_ty);
                    let mut proof_impls = Vec::new();
                    for bound_iid in bounds {
                        let _ = self.collect_interface_impl_proof_with_args(
                            arg_ty,
                            bound_iid,
                            &[],
                            &mut proof_impls,
                        );
                    }
                    for (imp_id, matched) in proof_impls {
                        self.demand_impl_ty_deps(imp_id, &matched, &[]);
                    }
                }

                let mut tys_to_subst: Vec<TyId> = Vec::new();
                let impl_id_opt;
                let default_iface_opt;
                {
                    let sig = &self.functions[fid.index()];
                    impl_id_opt = sig.impl_id;
                    default_iface_opt = if sig.impl_id.is_none()
                        && sig.impl_type_param_count == 1
                        && !sig.type_params.is_empty()
                    {
                        sig.type_params[0].bounds.iter().copied().find(|&iid| {
                            self.interfaces[iid.index()]
                                .methods
                                .iter()
                                .any(|m| m.default_func == Some(fid))
                        })
                    } else {
                        None
                    };
                    if let Some(oty) = sig.owner_ty {
                        tys_to_subst.push(oty);
                    }
                    for &(_, pty, _) in &sig.params {
                        tys_to_subst.push(pty);
                    }
                    tys_to_subst.push(sig.return_ty);
                }
                let mut impls_to_subst: Vec<(ImplId, Vec<TyId>)> = Vec::new();
                if let Some(body_tys) = self.func_body_tys.get(&fid) {
                    tys_to_subst.extend(body_tys.iter().copied());
                }
                if let Some(body_impls) = self.func_body_impl_deps.get(&fid) {
                    impls_to_subst.extend(body_impls.iter().cloned());
                }
                if let Some(item_tys) = self.item_ty_deps.get(&MacroItemKey::Func(fid)) {
                    tys_to_subst.extend(item_tys.iter().copied());
                }
                if let Some(item_impls) = self.item_impl_deps.get(&MacroItemKey::Func(fid)) {
                    impls_to_subst.extend(item_impls.iter().cloned());
                }
                if let Some(iface_id) = default_iface_opt {
                    if let Some(iface_tys) =
                        self.item_ty_deps.get(&MacroItemKey::Interface(iface_id))
                    {
                        tys_to_subst.extend(iface_tys.iter().copied());
                    }
                    if let Some(iface_impls) =
                        self.item_impl_deps.get(&MacroItemKey::Interface(iface_id))
                    {
                        impls_to_subst.extend(iface_impls.iter().cloned());
                    }
                }
                if let Some(imp_id) = impl_id_opt {
                    let imp_tp_len = self.impls[imp_id.index()].type_params.len();
                    if imp_tp_len > 0 && concrete_args.len() >= imp_tp_len {
                        self.demand_impl_ty_deps(imp_id, &concrete_args[..imp_tp_len], &[]);
                    }
                }

                for ty in tys_to_subst {
                    let mut used_impls = Vec::new();
                    let (sub_ty, overflowed) = mink_types::subst::substitute_ty_checked_with_impls(
                        &mut self.types,
                        ty,
                        &concrete_args,
                        &self.impls,
                        &mut used_impls,
                    );
                    for u in used_impls {
                        self.demand_item(MacroItemKey::Impl(u));
                    }
                    if !overflowed {
                        self.demand_ty(sub_ty);
                    }
                }
                for (dep_imp, dep_args) in impls_to_subst {
                    let mut sub_args = Vec::with_capacity(dep_args.len());
                    let mut any_overflow = false;
                    for a in dep_args {
                        let mut used_impls = Vec::new();
                        let (sub_a, overflowed) =
                            mink_types::subst::substitute_ty_checked_with_impls(
                                &mut self.types,
                                a,
                                &concrete_args,
                                &self.impls,
                                &mut used_impls,
                            );
                        for u in used_impls {
                            self.demand_item(MacroItemKey::Impl(u));
                        }
                        if overflowed {
                            any_overflow = true;
                            break;
                        }
                        sub_args.push(sub_a);
                    }
                    if !any_overflow {
                        for &sub_a in &sub_args {
                            self.demand_ty(sub_a);
                        }
                        self.demand_impl_ty_deps(dep_imp, &sub_args, &[]);
                    }
                }
            }

            let edges = self.func_inst_edges.get(&fid).cloned().unwrap_or_default();
            for edge in edges {
                match edge {
                    FuncInstEdge::Direct { callee, raw_targs } => {
                        let mut sub_targs = Vec::with_capacity(raw_targs.len());
                        let mut ok = true;
                        for t in raw_targs {
                            let (sub_t, overflowed) =
                                if concrete_args.is_empty() && !self.types.contains_param(t) {
                                    (t, false)
                                } else {
                                    let mut used_impls = Vec::new();
                                    let res = mink_types::subst::substitute_ty_checked_with_impls(
                                        &mut self.types,
                                        t,
                                        &concrete_args,
                                        &self.impls,
                                        &mut used_impls,
                                    );
                                    for u in used_impls {
                                        self.demand_item(MacroItemKey::Impl(u));
                                    }
                                    res
                                };
                            if overflowed || !ty_is_concrete(&self.types, sub_t) {
                                ok = false;
                                break;
                            }
                            sub_targs.push(sub_t);
                        }
                        if ok {
                            try_enqueue(
                                &self.types,
                                &self.functions,
                                &mut visited,
                                &mut inst_counts,
                                &mut depth_memo,
                                &mut queue,
                                callee,
                                sub_targs,
                            );
                        }
                    }
                    FuncInstEdge::InterfaceBound {
                        param_ty,
                        interface,
                        method_idx,
                        raw_method_targs,
                    } => {
                        let (sub_recv, overflowed) =
                            if concrete_args.is_empty() && !self.types.contains_param(param_ty) {
                                (param_ty, false)
                            } else {
                                let mut used_impls = Vec::new();
                                let res = mink_types::subst::substitute_ty_checked_with_impls(
                                    &mut self.types,
                                    param_ty,
                                    &concrete_args,
                                    &self.impls,
                                    &mut used_impls,
                                );
                                for u in used_impls {
                                    self.demand_item(MacroItemKey::Impl(u));
                                }
                                res
                            };
                        let mut sub_method_targs = Vec::with_capacity(raw_method_targs.len());
                        let mut method_targs_ok = true;
                        for t in raw_method_targs {
                            let (sub_t, ov) =
                                if concrete_args.is_empty() && !self.types.contains_param(t) {
                                    (t, false)
                                } else {
                                    let mut used_impls = Vec::new();
                                    let res = mink_types::subst::substitute_ty_checked_with_impls(
                                        &mut self.types,
                                        t,
                                        &concrete_args,
                                        &self.impls,
                                        &mut used_impls,
                                    );
                                    for u in used_impls {
                                        self.demand_item(MacroItemKey::Impl(u));
                                    }
                                    res
                                };
                            if ov || !ty_is_concrete(&self.types, sub_t) {
                                method_targs_ok = false;
                                break;
                            }
                            sub_method_targs.push(sub_t);
                        }
                        if !overflowed && method_targs_ok && ty_is_concrete(&self.types, sub_recv) {
                            self.demand_ty(sub_recv);
                            for &mt in &sub_method_targs {
                                self.demand_ty(mt);
                            }
                            let mut proof_impls = Vec::new();
                            let imatch = self.collect_interface_impl_proof_with_args(
                                sub_recv,
                                interface,
                                &[],
                                &mut proof_impls,
                            );
                            for (imp_id, matched_args) in proof_impls {
                                self.demand_impl_ty_deps(imp_id, &matched_args, &[]);
                            }
                            if let Some(iface::ImplMatch::Impl {
                                impl_id,
                                type_args: matched,
                            }) = imatch
                            {
                                self.demand_item(MacroItemKey::Impl(impl_id));
                                let imp = &self.impls[impl_id.index()];
                                let fid_opt = imp.method_funcs.get(method_idx).copied();
                                let is_default = imp
                                    .method_is_default
                                    .get(method_idx)
                                    .copied()
                                    .unwrap_or(false);
                                let expected_name = self.interfaces[interface.index()]
                                    .methods
                                    .get(method_idx)
                                    .map(|m| m.name);
                                if let (Some(callee_fid), Some(expected_name)) =
                                    (fid_opt, expected_name)
                                    && callee_fid.index() < self.functions.len()
                                    && self.functions[callee_fid.index()].name == expected_name
                                    && (is_default
                                        || self.functions[callee_fid.index()].impl_id
                                            == Some(impl_id))
                                {
                                    let mut callee_args =
                                        if is_default { vec![sub_recv] } else { matched };
                                    callee_args.extend(sub_method_targs);
                                    if callee_args.iter().all(|&t| ty_is_concrete(&self.types, t)) {
                                        try_enqueue(
                                            &self.types,
                                            &self.functions,
                                            &mut visited,
                                            &mut inst_counts,
                                            &mut depth_memo,
                                            &mut queue,
                                            callee_fid,
                                            callee_args,
                                        );
                                    }
                                }
                            }
                        }
                    }
                    FuncInstEdge::InterfaceCoercion {
                        concrete_ty,
                        interface,
                    } => {
                        let (sub_ty, overflowed) = if concrete_args.is_empty()
                            && !self.types.contains_param(concrete_ty)
                        {
                            (concrete_ty, false)
                        } else {
                            let mut used_impls = Vec::new();
                            let res = mink_types::subst::substitute_ty_checked_with_impls(
                                &mut self.types,
                                concrete_ty,
                                &concrete_args,
                                &self.impls,
                                &mut used_impls,
                            );
                            for u in used_impls {
                                self.demand_item(MacroItemKey::Impl(u));
                            }
                            res
                        };
                        if !overflowed && ty_is_concrete(&self.types, sub_ty) {
                            self.demand_ty(sub_ty);
                            let mut all_ifaces = vec![interface];
                            all_ifaces.extend(
                                self.interfaces[interface.index()]
                                    .all_super_interfaces
                                    .iter()
                                    .copied(),
                            );
                            for target_iface in all_ifaces {
                                self.demand_item(MacroItemKey::Interface(target_iface));
                                let mut proof_impls = Vec::new();
                                let imatch = self.collect_interface_impl_proof_with_args(
                                    sub_ty,
                                    target_iface,
                                    &[],
                                    &mut proof_impls,
                                );
                                for (imp_id, matched_args) in proof_impls {
                                    self.demand_impl_ty_deps(imp_id, &matched_args, &[]);
                                }
                                if let Some(iface::ImplMatch::Impl {
                                    impl_id,
                                    type_args: matched,
                                }) = imatch
                                {
                                    self.demand_item(MacroItemKey::Impl(impl_id));
                                    let method_count =
                                        self.impls[impl_id.index()].method_funcs.len();
                                    for m_idx in 0..method_count {
                                        let callee_fid =
                                            self.impls[impl_id.index()].method_funcs[m_idx];
                                        let is_default = self.impls[impl_id.index()]
                                            .method_is_default
                                            .get(m_idx)
                                            .copied()
                                            .unwrap_or(false);
                                        let expected_name = self.interfaces[target_iface.index()]
                                            .methods
                                            .get(m_idx)
                                            .map(|m| m.name);
                                        if callee_fid.index() < self.functions.len()
                                            && expected_name.is_some_and(|n| {
                                                self.functions[callee_fid.index()].name == n
                                            })
                                            && (is_default
                                                || self.functions[callee_fid.index()].impl_id
                                                    == Some(impl_id))
                                        {
                                            let callee_args = if is_default {
                                                vec![sub_ty]
                                            } else {
                                                matched.clone()
                                            };
                                            if callee_args
                                                .iter()
                                                .all(|&t| ty_is_concrete(&self.types, t))
                                            {
                                                try_enqueue(
                                                    &self.types,
                                                    &self.functions,
                                                    &mut visited,
                                                    &mut inst_counts,
                                                    &mut depth_memo,
                                                    &mut queue,
                                                    callee_fid,
                                                    callee_args,
                                                );
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    fn check_demanded_type_cycles(&mut self) {
        let mut demanded_structs = vec![false; self.structs.len()];
        let mut demanded_enums = vec![false; self.enums.len()];
        let mut demanded_newtypes = vec![false; self.newtypes.len()];
        for &item in &self.demanded_items {
            match item {
                MacroItemKey::Struct(sid) => demanded_structs[sid.index()] = true,
                MacroItemKey::Enum(eid) => demanded_enums[eid.index()] = true,
                MacroItemKey::Newtype(nid) => demanded_newtypes[nid.index()] = true,
                _ => {}
            }
        }
        mink_types::check_type_cycles_filtered(
            &self.types,
            &self.structs,
            &self.enums,
            &self.newtypes,
            &demanded_structs,
            &demanded_enums,
            &demanded_newtypes,
            self.interner,
            self.diagnostics,
        );
    }

    pub(crate) fn ty_name(&self, id: TyId) -> String {
        self.types.display(
            id,
            &self.structs,
            &self.enums,
            &self.newtypes,
            &self.interfaces,
            self.interner,
        )
    }
}

fn ty_is_concrete(types: &TypeArena, ty: TyId) -> bool {
    let mut memo = HashMap::new();
    ty_is_concrete_cached(types, ty, &mut memo)
}

pub(crate) fn ty_is_concrete_cached(
    types: &TypeArena,
    root: TyId,
    memo: &mut HashMap<TyId, bool>,
) -> bool {
    if let Some(&res) = memo.get(&root) {
        return res;
    }
    let mut stack: Vec<(TyId, bool)> = vec![(root, false)];
    let mut in_stack: HashSet<TyId> = HashSet::new();
    while let Some((ty, expanded)) = stack.pop() {
        if memo.contains_key(&ty) {
            continue;
        }
        if !expanded {
            if !in_stack.insert(ty) {
                continue;
            }
            match types.kind(ty) {
                TyKind::Param(_, _)
                | TyKind::Assoc { .. }
                | TyKind::TypeVar(_)
                | TyKind::IntVar(_)
                | TyKind::FloatVar(_)
                | TyKind::Error => {
                    in_stack.remove(&ty);
                    memo.insert(ty, false);
                }
                TyKind::Ptr(e)
                | TyKind::Slice(e)
                | TyKind::Array(e, _)
                | TyKind::Chan(e)
                | TyKind::Option(e) => {
                    stack.push((ty, true));
                    if !memo.contains_key(e) && !in_stack.contains(e) {
                        stack.push((*e, false));
                    }
                }
                TyKind::Map(k, v) | TyKind::Result(k, v) => {
                    stack.push((ty, true));
                    if !memo.contains_key(k) && !in_stack.contains(k) {
                        stack.push((*k, false));
                    }
                    if !memo.contains_key(v) && !in_stack.contains(v) {
                        stack.push((*v, false));
                    }
                }
                TyKind::Struct(_, args)
                | TyKind::Enum(_, args)
                | TyKind::Newtype(_, args)
                | TyKind::Tuple(args) => {
                    if args.is_empty() {
                        in_stack.remove(&ty);
                        memo.insert(ty, true);
                    } else {
                        stack.push((ty, true));
                        for &a in args {
                            if !memo.contains_key(&a) && !in_stack.contains(&a) {
                                stack.push((a, false));
                            }
                        }
                    }
                }
                TyKind::Func { params, ret, .. } => {
                    stack.push((ty, true));
                    if !memo.contains_key(ret) && !in_stack.contains(ret) {
                        stack.push((*ret, false));
                    }
                    for &p in params {
                        if !memo.contains_key(&p) && !in_stack.contains(&p) {
                            stack.push((p, false));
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
                    in_stack.remove(&ty);
                    memo.insert(ty, true);
                }
            }
        } else {
            in_stack.remove(&ty);
            let concrete = match types.kind(ty) {
                TyKind::Ptr(e)
                | TyKind::Slice(e)
                | TyKind::Array(e, _)
                | TyKind::Chan(e)
                | TyKind::Option(e) => memo.get(e).copied().unwrap_or(true),
                TyKind::Map(k, v) | TyKind::Result(k, v) => {
                    memo.get(k).copied().unwrap_or(true) && memo.get(v).copied().unwrap_or(true)
                }
                TyKind::Struct(_, args)
                | TyKind::Enum(_, args)
                | TyKind::Newtype(_, args)
                | TyKind::Tuple(args) => args.iter().all(|a| memo.get(a).copied().unwrap_or(true)),
                TyKind::Func { params, ret, .. } => {
                    params.iter().all(|p| memo.get(p).copied().unwrap_or(true))
                        && memo.get(ret).copied().unwrap_or(true)
                }
                _ => true,
            };
            memo.insert(ty, concrete);
        }
    }
    memo.get(&root).copied().unwrap_or(true)
}

pub(crate) fn collect_arrays_in_ty(types: &TypeArena, root: TyId, out: &mut Vec<TyId>) {
    let mut visited = HashSet::new();
    let mut stack = vec![root];
    while let Some(ty) = stack.pop() {
        if !visited.insert(ty) {
            continue;
        }
        match types.kind(ty) {
            TyKind::Array(elem, _) => {
                out.push(ty);
                stack.push(*elem);
            }
            TyKind::Ptr(e) | TyKind::Slice(e) | TyKind::Chan(e) | TyKind::Option(e) => {
                stack.push(*e);
            }
            TyKind::Map(k, v) | TyKind::Result(k, v) => {
                stack.push(*v);
                stack.push(*k);
            }
            TyKind::Struct(_, args)
            | TyKind::Enum(_, args)
            | TyKind::Newtype(_, args)
            | TyKind::Tuple(args) => {
                for &a in args.iter().rev() {
                    stack.push(a);
                }
            }
            TyKind::Func { params, ret, .. } => {
                stack.push(*ret);
                for &p in params.iter().rev() {
                    stack.push(p);
                }
            }
            _ => {}
        }
    }
}

fn collect_compound_tys(
    types: &TypeArena,
    root: TyId,
    visited: &mut HashSet<TyId>,
    out: &mut Vec<TyId>,
) {
    let mut stack = vec![root];
    while let Some(ty) = stack.pop() {
        if !visited.insert(ty) {
            continue;
        }
        match types.kind(ty) {
            TyKind::Array(elem, _) => {
                out.push(ty);
                stack.push(*elem);
            }
            TyKind::Option(inner) => {
                out.push(ty);
                stack.push(*inner);
            }
            TyKind::Result(ok, err) => {
                out.push(ty);
                stack.push(*err);
                stack.push(*ok);
            }
            TyKind::Struct(_, args)
            | TyKind::Enum(_, args)
            | TyKind::Newtype(_, args)
            | TyKind::Tuple(args) => {
                out.push(ty);
                for &a in args.iter().rev() {
                    stack.push(a);
                }
            }
            TyKind::Ptr(e) | TyKind::Slice(e) | TyKind::Chan(e) => {
                stack.push(*e);
            }
            TyKind::Map(k, v) => {
                stack.push(*v);
                stack.push(*k);
            }
            TyKind::Func { params, ret, .. } => {
                stack.push(*ret);
                for &p in params.iter().rev() {
                    stack.push(p);
                }
            }
            _ => {}
        }
    }
}

pub(crate) fn check_rune_fits_ty(types: &TypeArena, cp: u32, ty: TyId) -> Result<(), u32> {
    let max = match *types.kind(ty) {
        TyKind::I8 => i8::MAX as u32,
        TyKind::U8 => u8::MAX as u32,
        TyKind::I16 => i16::MAX as u32,
        TyKind::U16 => u16::MAX as u32,
        _ => return Ok(()),
    };
    if cp <= max { Ok(()) } else { Err(max) }
}

fn cast_const_int(types: &TypeArena, target_ty: TyId, v: i64) -> ConstValue {
    match *types.kind(target_ty) {
        TyKind::F32 | TyKind::F64 => ConstValue::Float((v as f64).to_bits()),
        TyKind::U8 => ConstValue::Uint(u64::from(v as u8)),
        TyKind::U16 => ConstValue::Uint(u64::from(v as u16)),
        TyKind::U32 => ConstValue::Uint(u64::from(v as u32)),
        TyKind::U64 | TyKind::Uint => ConstValue::Uint(v as u64),
        TyKind::I8 => ConstValue::Int(i64::from(v as i8)),
        TyKind::I16 => ConstValue::Int(i64::from(v as i16)),
        TyKind::I32 => ConstValue::Int(i64::from(v as i32)),
        _ => ConstValue::Int(v),
    }
}

fn cast_const_uint(types: &TypeArena, target_ty: TyId, v: u64) -> ConstValue {
    match *types.kind(target_ty) {
        TyKind::F32 | TyKind::F64 => ConstValue::Float((v as f64).to_bits()),
        TyKind::U8 => ConstValue::Uint(u64::from(v as u8)),
        TyKind::U16 => ConstValue::Uint(u64::from(v as u16)),
        TyKind::U32 => ConstValue::Uint(u64::from(v as u32)),
        TyKind::U64 | TyKind::Uint => ConstValue::Uint(v),
        TyKind::I8 => ConstValue::Int(i64::from(v as i8)),
        TyKind::I16 => ConstValue::Int(i64::from(v as i16)),
        TyKind::I32 => ConstValue::Int(i64::from(v as i32)),
        _ => ConstValue::Int(v as i64),
    }
}

struct NominalBoundsCtx {
    owners_with_assoc: HashSet<OwnerType>,
    ifaces_with_assoc_impl: HashSet<InterfaceId>,
    visited_tys: HashSet<TyId>,
    visited_iface_assocs: HashSet<(TyId, InterfaceId)>,
    checked_nominal_roots: HashSet<TyId>,
    checked_iface_roots: HashSet<(TyId, InterfaceId)>,
    verified_bounds: HashSet<(TyId, InterfaceId)>,
    reported: HashSet<(TyId, InterfaceId)>,
    concrete_memo: HashMap<TyId, bool>,
    depth_memo: HashMap<TyId, usize>,
}

enum BoundsDfsStep {
    EnterTy {
        ty: TyId,
        span: Span,
    },
    ExitTy(TyId),
    ExitOwner(OwnerType),
    ExitOwnerFrame,
    EnterIface {
        ty: TyId,
        iface: InterfaceId,
        span: Span,
    },
    ExitIface(TyId, InterfaceId),
    EnterImpl {
        imp_id: ImplId,
        cur_ty: TyId,
        matched_args: Vec<TyId>,
        span: Span,
    },
    ExitImpl(ImplId),
    ExitImplFrame,
}

struct BoundsFrameState {
    id: usize,
    min_outer_cycle_id: usize,
    max_outer_cycle_id: usize,
    has_outer_cycle: bool,
    hit_outer_cap_id: usize,
    any_capped: bool,
}

impl BoundsFrameState {
    fn new(id: usize) -> Self {
        Self {
            id,
            min_outer_cycle_id: usize::MAX,
            max_outer_cycle_id: 0,
            has_outer_cycle: false,
            hit_outer_cap_id: usize::MAX,
            any_capped: false,
        }
    }
}

struct OwnerCycleBudget {
    entry_depth: usize,
    entry_frame_id: usize,
    current_wave: usize,
    current_is_growing: bool,
    growing_reentries: usize,
    non_growing_reentries: usize,
    subtree_growing_reentries: usize,
    queued_tys: HashSet<TyId>,
    deferred_reentries: VecDeque<(TyId, Span, usize)>,
}

struct ImplCycleBudget {
    entry_depth: usize,
    entry_frame_id: usize,
    current_wave: usize,
    current_is_growing: bool,
    growing_reentries: usize,
    non_growing_reentries: usize,
    subtree_growing_reentries: usize,
    queued_args: HashSet<Vec<TyId>>,
    deferred_reentries: VecDeque<(TyId, Vec<TyId>, Span, usize)>,
}

/// Computes exact structural nesting depth of `root` iteratively (zero Rust recursion,
/// zero memo poisoning) because `TypeArena` types form an immutable DAG.
pub(crate) fn ty_depth_memo(
    types: &TypeArena,
    root: TyId,
    memo: &mut HashMap<TyId, usize>,
) -> usize {
    if let Some(&d) = memo.get(&root) {
        return d;
    }
    let mut stack: Vec<(TyId, bool)> = vec![(root, false)];
    while let Some((ty, expanded)) = stack.pop() {
        if memo.contains_key(&ty) {
            continue;
        }
        if expanded {
            let max_child = match types.kind(ty) {
                TyKind::Ptr(a)
                | TyKind::Slice(a)
                | TyKind::Array(a, _)
                | TyKind::Chan(a)
                | TyKind::Option(a)
                | TyKind::Assoc { base: a, .. } => memo.get(a).copied().unwrap_or(0),
                TyKind::Map(a, b) | TyKind::Result(a, b) => memo
                    .get(a)
                    .copied()
                    .unwrap_or(0)
                    .max(memo.get(b).copied().unwrap_or(0)),
                TyKind::Struct(_, args)
                | TyKind::Enum(_, args)
                | TyKind::Newtype(_, args)
                | TyKind::Tuple(args) => args
                    .iter()
                    .map(|a| memo.get(a).copied().unwrap_or(0))
                    .max()
                    .unwrap_or(0),
                TyKind::Func { params, ret, .. } => {
                    let mut m = memo.get(ret).copied().unwrap_or(0);
                    for p in params {
                        m = m.max(memo.get(p).copied().unwrap_or(0));
                    }
                    m
                }
                _ => 0,
            };
            memo.insert(ty, max_child.saturating_add(1));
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
                memo.insert(ty, 0);
            }
            TyKind::Ptr(a)
            | TyKind::Slice(a)
            | TyKind::Array(a, _)
            | TyKind::Chan(a)
            | TyKind::Option(a)
            | TyKind::Assoc { base: a, .. } => {
                stack.push((ty, true));
                if !memo.contains_key(a) {
                    stack.push((*a, false));
                }
            }
            TyKind::Map(a, b) | TyKind::Result(a, b) => {
                stack.push((ty, true));
                if !memo.contains_key(a) {
                    stack.push((*a, false));
                }
                if !memo.contains_key(b) {
                    stack.push((*b, false));
                }
            }
            TyKind::Struct(_, args)
            | TyKind::Enum(_, args)
            | TyKind::Newtype(_, args)
            | TyKind::Tuple(args) => {
                stack.push((ty, true));
                for &a in args {
                    if !memo.contains_key(&a) {
                        stack.push((a, false));
                    }
                }
            }
            TyKind::Func { params, ret, .. } => {
                stack.push((ty, true));
                if !memo.contains_key(ret) {
                    stack.push((*ret, false));
                }
                for &p in params {
                    if !memo.contains_key(&p) {
                        stack.push((p, false));
                    }
                }
            }
        }
    }
    memo.get(&root).copied().unwrap_or(0)
}

/// Computes bounded structural nesting depth up to `max_depth + 1` via iterative
/// memoized DAG traversal (zero Rust recursion, zero memo poisoning).
fn ty_depth_bounded(
    types: &TypeArena,
    ty: TyId,
    max_depth: usize,
    memo: &mut HashMap<TyId, usize>,
) -> usize {
    ty_depth_memo(types, ty, memo).min(max_depth.saturating_add(1))
}
