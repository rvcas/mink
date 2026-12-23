pub mod layout;
pub mod subst;

use std::collections::HashMap;

use mink_ast::{DeclId, ReceiverKind, StmtId};
use mink_span::{Interner, PkgId, Span, Symbol};

pub use layout::{EnumLayout, TypeLayout, check_type_cycles, enum_layout_of, layout_of};
pub use subst::substitute_ty;

/// Go-style casing visibility rule: uppercase initial ASCII letter = exported/public,
/// lowercase or `_` = package-private.
#[inline]
pub fn is_exported(name: &str) -> bool {
    name.starts_with(|c: char| c.is_ascii_uppercase())
}

macro_rules! define_ty_id {
    ($name:ident) => {
        #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
        pub struct $name(pub u32);

        impl $name {
            #[inline]
            pub const fn index(self) -> usize {
                self.0 as usize
            }
        }
    };
}

define_ty_id!(FuncId);
define_ty_id!(ClosureId);
define_ty_id!(StructId);
define_ty_id!(EnumId);
define_ty_id!(InterfaceId);
define_ty_id!(ImplId);
define_ty_id!(LocalId);
define_ty_id!(TyId);

impl TyId {
    pub const UNIT: Self = Self(0);
    pub const BOOL: Self = Self(1);
    pub const INT: Self = Self(2);
    pub const UINT: Self = Self(3);
    pub const I8: Self = Self(4);
    pub const I16: Self = Self(5);
    pub const I32: Self = Self(6);
    pub const I64: Self = Self(7);
    pub const U8: Self = Self(8);
    pub const U16: Self = Self(9);
    pub const U32: Self = Self(10);
    pub const U64: Self = Self(11);
    pub const F32: Self = Self(12);
    pub const F64: Self = Self(13);
    pub const ERROR: Self = Self(14);
    pub const STRING: Self = Self(15);
    pub const AST: Self = Self(16);
}

/// Pure compile-time AST introspection, splicing, and diagnostic intrinsics available
/// exclusively inside `macro` definitions during Cranelift JIT expansion.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MacroIntrinsic {
    AstKind,
    AstName,
    AstText,
    AstFieldCount,
    AstFieldName,
    AstFieldType,
    AstVariantCount,
    AstVariantName,
    AstVariantFieldCount,
    AstVariantFieldType,
    AstSplice,
    AstIdent,
    AstCallIdent,
    AstParseExpr,
    AstParseStmt,
    AstParseDecls,
    AstError,
    IntToString,
}

impl MacroIntrinsic {
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "ast_kind" => Some(Self::AstKind),
            "ast_name" => Some(Self::AstName),
            "ast_text" => Some(Self::AstText),
            "ast_field_count" => Some(Self::AstFieldCount),
            "ast_field_name" => Some(Self::AstFieldName),
            "ast_field_type" => Some(Self::AstFieldType),
            "ast_variant_count" => Some(Self::AstVariantCount),
            "ast_variant_name" => Some(Self::AstVariantName),
            "ast_variant_field_count" => Some(Self::AstVariantFieldCount),
            "ast_variant_field_type" => Some(Self::AstVariantFieldType),
            "ast_splice" => Some(Self::AstSplice),
            "ast_ident" => Some(Self::AstIdent),
            "ast_call_ident" => Some(Self::AstCallIdent),
            "ast_parse_expr" => Some(Self::AstParseExpr),
            "ast_parse_stmt" => Some(Self::AstParseStmt),
            "ast_parse_decls" => Some(Self::AstParseDecls),
            "ast_error" => Some(Self::AstError),
            "int_to_string" => Some(Self::IntToString),
            _ => None,
        }
    }

    pub const fn source_name(self) -> &'static str {
        match self {
            Self::AstKind => "ast_kind",
            Self::AstName => "ast_name",
            Self::AstText => "ast_text",
            Self::AstFieldCount => "ast_field_count",
            Self::AstFieldName => "ast_field_name",
            Self::AstFieldType => "ast_field_type",
            Self::AstVariantCount => "ast_variant_count",
            Self::AstVariantName => "ast_variant_name",
            Self::AstVariantFieldCount => "ast_variant_field_count",
            Self::AstVariantFieldType => "ast_variant_field_type",
            Self::AstSplice => "ast_splice",
            Self::AstIdent => "ast_ident",
            Self::AstCallIdent => "ast_call_ident",
            Self::AstParseExpr => "ast_parse_expr",
            Self::AstParseStmt => "ast_parse_stmt",
            Self::AstParseDecls => "ast_parse_decls",
            Self::AstError => "ast_error",
            Self::IntToString => "int_to_string",
        }
    }

    pub const fn symbol_name(self) -> &'static str {
        match self {
            Self::AstKind => "mink_macro_ast_kind",
            Self::AstName => "mink_macro_ast_name",
            Self::AstText => "mink_macro_ast_text",
            Self::AstFieldCount => "mink_macro_ast_field_count",
            Self::AstFieldName => "mink_macro_ast_field_name",
            Self::AstFieldType => "mink_macro_ast_field_type",
            Self::AstVariantCount => "mink_macro_ast_variant_count",
            Self::AstVariantName => "mink_macro_ast_variant_name",
            Self::AstVariantFieldCount => "mink_macro_ast_variant_field_count",
            Self::AstVariantFieldType => "mink_macro_ast_variant_field_type",
            Self::AstSplice => "mink_macro_ast_splice",
            Self::AstIdent => "mink_macro_ast_ident",
            Self::AstCallIdent => "mink_macro_ast_call_ident",
            Self::AstParseExpr => "mink_macro_ast_parse_expr",
            Self::AstParseStmt => "mink_macro_ast_parse_stmt",
            Self::AstParseDecls => "mink_macro_ast_parse_decls",
            Self::AstError => "mink_macro_ast_error",
            Self::IntToString => "mink_macro_int_to_string",
        }
    }

    pub const fn param_tys(self) -> &'static [TyId] {
        match self {
            Self::AstKind
            | Self::AstName
            | Self::AstText
            | Self::AstFieldCount
            | Self::AstVariantCount
            | Self::AstSplice => &[TyId::AST],
            Self::AstFieldName
            | Self::AstFieldType
            | Self::AstVariantName
            | Self::AstVariantFieldCount => &[TyId::AST, TyId::INT],
            Self::AstVariantFieldType => &[TyId::AST, TyId::INT, TyId::INT],
            Self::AstIdent
            | Self::AstCallIdent
            | Self::AstParseExpr
            | Self::AstParseStmt
            | Self::AstParseDecls
            | Self::AstError => &[TyId::STRING],
            Self::IntToString => &[TyId::INT],
        }
    }

    pub const fn return_ty(self) -> TyId {
        match self {
            Self::AstKind
            | Self::AstName
            | Self::AstText
            | Self::AstFieldName
            | Self::AstFieldType
            | Self::AstVariantName
            | Self::AstVariantFieldType
            | Self::AstSplice
            | Self::IntToString => TyId::STRING,
            Self::AstFieldCount | Self::AstVariantCount | Self::AstVariantFieldCount => TyId::INT,
            Self::AstIdent
            | Self::AstCallIdent
            | Self::AstParseExpr
            | Self::AstParseStmt
            | Self::AstParseDecls => TyId::AST,
            Self::AstError => TyId::UNIT,
        }
    }
}

/// Low-level runtime hooks exposed exclusively to built-in `std/*` packages.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum StdIntrinsic {
    FmtPrint,
    FmtPrintln,
    FmtInt,
    FmtUint,
    FmtFloat,
    FmtSprintf,
    TimeNow,
    TimeAfter,
    OsArgs,
    OsExit,
    OsGetenv,
    OsReadFile,
    OsWriteFile,
    OsRemove,
    StrToUpper,
    StrToLower,
}

impl StdIntrinsic {
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "__mink_fmt_print" => Some(Self::FmtPrint),
            "__mink_fmt_println" => Some(Self::FmtPrintln),
            "__mink_fmt_int" => Some(Self::FmtInt),
            "__mink_fmt_uint" => Some(Self::FmtUint),
            "__mink_fmt_float" => Some(Self::FmtFloat),
            "__mink_fmt_sprintf" => Some(Self::FmtSprintf),
            "__mink_time_now" => Some(Self::TimeNow),
            "__mink_time_after" => Some(Self::TimeAfter),
            "__mink_os_args" => Some(Self::OsArgs),
            "__mink_os_exit" => Some(Self::OsExit),
            "__mink_os_getenv" => Some(Self::OsGetenv),
            "__mink_os_read_file" => Some(Self::OsReadFile),
            "__mink_os_write_file" => Some(Self::OsWriteFile),
            "__mink_os_remove" => Some(Self::OsRemove),
            "__mink_str_to_upper" => Some(Self::StrToUpper),
            "__mink_str_to_lower" => Some(Self::StrToLower),
            _ => None,
        }
    }

    pub const fn source_name(self) -> &'static str {
        match self {
            Self::FmtPrint => "__mink_fmt_print",
            Self::FmtPrintln => "__mink_fmt_println",
            Self::FmtInt => "__mink_fmt_int",
            Self::FmtUint => "__mink_fmt_uint",
            Self::FmtFloat => "__mink_fmt_float",
            Self::FmtSprintf => "__mink_fmt_sprintf",
            Self::TimeNow => "__mink_time_now",
            Self::TimeAfter => "__mink_time_after",
            Self::OsArgs => "__mink_os_args",
            Self::OsExit => "__mink_os_exit",
            Self::OsGetenv => "__mink_os_getenv",
            Self::OsReadFile => "__mink_os_read_file",
            Self::OsWriteFile => "__mink_os_write_file",
            Self::OsRemove => "__mink_os_remove",
            Self::StrToUpper => "__mink_str_to_upper",
            Self::StrToLower => "__mink_str_to_lower",
        }
    }

    pub const fn symbol_name(self) -> &'static str {
        match self {
            Self::FmtPrint => "mink_rt_fmt_print",
            Self::FmtPrintln => "mink_rt_fmt_println",
            Self::FmtInt => "mink_rt_fmt_int",
            Self::FmtUint => "mink_rt_fmt_uint",
            Self::FmtFloat => "mink_rt_fmt_float",
            Self::FmtSprintf => "mink_rt_fmt_sprintf",
            Self::TimeNow => "mink_rt_time_now",
            Self::TimeAfter => "mink_rt_time_after",
            Self::OsArgs => "mink_rt_os_args",
            Self::OsExit => "mink_rt_os_exit",
            Self::OsGetenv => "mink_rt_os_getenv",
            Self::OsReadFile => "mink_rt_os_read_file",
            Self::OsWriteFile => "mink_rt_os_write_file",
            Self::OsRemove => "mink_rt_os_remove",
            Self::StrToUpper => "mink_rt_str_to_upper",
            Self::StrToLower => "mink_rt_str_to_lower",
        }
    }

    pub fn param_tys(self, types: &mut TypeArena) -> Vec<TyId> {
        match self {
            Self::FmtPrint | Self::FmtPrintln | Self::StrToUpper | Self::StrToLower => {
                vec![TyId::STRING]
            }
            Self::FmtInt | Self::TimeAfter | Self::OsExit => vec![TyId::INT],
            Self::FmtUint => vec![TyId::UINT],
            Self::FmtFloat => vec![TyId::F64],
            Self::FmtSprintf => vec![TyId::STRING, types.slice_ty(TyId::STRING)],
            Self::TimeNow | Self::OsArgs => Vec::new(),
            Self::OsGetenv | Self::OsReadFile | Self::OsRemove => {
                vec![TyId::STRING, types.ptr(TyId::STRING)]
            }
            Self::OsWriteFile => vec![TyId::STRING, TyId::STRING, types.ptr(TyId::STRING)],
        }
    }

    pub fn return_ty(self, types: &mut TypeArena) -> TyId {
        match self {
            Self::FmtPrint | Self::FmtPrintln | Self::OsExit => TyId::UNIT,
            Self::FmtInt
            | Self::FmtUint
            | Self::FmtFloat
            | Self::FmtSprintf
            | Self::StrToUpper
            | Self::StrToLower => TyId::STRING,
            Self::TimeNow | Self::OsWriteFile => TyId::INT,
            Self::TimeAfter => types.chan_ty(TyId::INT),
            Self::OsArgs => types.slice_ty(TyId::STRING),
            Self::OsGetenv | Self::OsReadFile | Self::OsRemove => TyId::BOOL,
        }
    }
}

/// Storage class assigned to a local variable by escape analysis.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Storage {
    Register,
    Stack,
    Heap,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum OwnerType {
    Struct(StructId),
    Enum(EnumId),
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum TyKind {
    Unit,
    Bool,
    Int,
    Uint,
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
    /// Immutable UTF-8 string fat value (`{ ptr: *u8, len: int }`).
    String,
    /// Opaque compile-time untyped AST handle used by Mink procedural macros.
    Ast,
    /// Dynamic slice fat header (`{ ptr: *T, len: int, cap: int }`).
    Slice(TyId),
    /// Reference-counted / GC-managed hash map handle (`*MinkMap`).
    Map(TyId, TyId),
    /// GC-managed typed channel handle (`*MinkChan`).
    Chan(TyId),
    Ptr(TyId),
    /// Struct instantiation: `Point` (`args = []`) or `Box[int]` (`args = [INT]`).
    Struct(StructId, Vec<TyId>),
    /// Enum instantiation: `Shape` (`args = []`) or `Either[int, bool]` (`args = [INT, BOOL]`).
    Enum(EnumId, Vec<TyId>),
    /// Interface value type (fat pointer `(data_ptr, vtable_ptr)`, no `dyn` keyword).
    Interface(InterfaceId),
    /// First-class function / closure value (fat pointer `(fn_ptr, env_ptr)`).
    Func {
        params: Vec<TyId>,
        ret: TyId,
    },
    Option(TyId),
    Result(TyId, TyId),
    Tuple(Vec<TyId>),
    /// Generic type parameter in scope (index into the active item's type_params list).
    Param(u32, Symbol),
    /// Associated type projection (`T.Scalar` or `Self.Scalar`).
    Assoc {
        base: TyId,
        interface: InterfaceId,
        name: Symbol,
    },
    /// Local inference variable for untyped integer literals inside a function body.
    IntVar(u32),
    /// Local inference variable for untyped floating-point literals inside a function body.
    FloatVar(u32),
    /// General local inference variable (e.g. `None`, `Ok(v)`, `Err(e)`, inferred generic calls).
    TypeVar(u32),
    Error,
}

#[derive(Debug, Clone)]
pub struct TypeParamDef {
    pub index: u32,
    pub name: Symbol,
    pub span: Span,
    pub bounds: Vec<InterfaceId>,
}

#[derive(Debug, Clone)]
pub struct FieldDef {
    pub name: Symbol,
    pub name_span: Span,
    pub ty: TyId,
}

#[derive(Debug, Clone)]
pub struct StructDef {
    pub id: StructId,
    pub pkg: PkgId,
    pub decl: DeclId,
    pub name: Symbol,
    pub name_span: Span,
    pub type_params: Vec<TypeParamDef>,
    pub fields: Vec<FieldDef>,
}

#[derive(Debug, Clone)]
pub struct VariantDef {
    pub name: Symbol,
    pub name_span: Span,
    pub fields: Vec<TyId>,
}

#[derive(Debug, Clone)]
pub struct EnumDef {
    pub id: EnumId,
    pub pkg: PkgId,
    pub decl: DeclId,
    pub name: Symbol,
    pub name_span: Span,
    pub type_params: Vec<TypeParamDef>,
    pub variants: Vec<VariantDef>,
}

#[derive(Debug, Clone)]
pub struct AssocTypeDef {
    pub name: Symbol,
    pub span: Span,
}

#[derive(Debug, Clone)]
pub struct InterfaceMethodDef {
    pub name: Symbol,
    pub name_span: Span,
    pub decl: DeclId,
    pub receiver: ReceiverKind,
    /// Parameter types (excluding `self`), expressed using `TyKind::Param(0, "Self")` for `Self`.
    pub params: Vec<(Symbol, TyId, Span)>,
    pub return_ty: TyId,
    pub return_span: Span,
    /// Optional default method body.
    pub default_body: Option<StmtId>,
    /// Generic template `FuncId` (with `type_params = [Self: Interface]`) if `default_body` is `Some`.
    pub default_func: Option<FuncId>,
}

#[derive(Debug, Clone)]
pub struct InterfaceDef {
    pub id: InterfaceId,
    pub pkg: PkgId,
    pub decl: DeclId,
    pub name: Symbol,
    pub name_span: Span,
    pub assoc_types: Vec<AssocTypeDef>,
    pub methods: Vec<InterfaceMethodDef>,
    /// True if this interface can be used as a dynamic fat-pointer value type.
    pub object_safe: bool,
    pub object_safety_reason: Option<String>,
}

#[derive(Debug, Clone)]
pub struct InterfaceImpl {
    pub id: ImplId,
    pub pkg: PkgId,
    pub decl: DeclId,
    pub interface: InterfaceId,
    pub type_params: Vec<TypeParamDef>,
    pub target_ty: TyId,
    pub target_span: Span,
    pub assoc_types: HashMap<Symbol, TyId>,
    /// Concrete/generic `FuncId`s for every interface method (in `InterfaceDef.methods` order),
    /// including default method templates.
    pub method_funcs: Vec<FuncId>,
    /// Parallel to `method_funcs`: `true` when that slot uses the interface's default method
    /// template (whose single type parameter is `Self`).
    pub method_is_default: Vec<bool>,
}

/// Interning arena for all semantic types in a compilation unit.
#[derive(Debug, Clone)]
pub struct TypeArena {
    kinds: Vec<TyKind>,
    intern: HashMap<TyKind, TyId>,
}

impl Default for TypeArena {
    fn default() -> Self {
        Self::new()
    }
}

impl TypeArena {
    pub fn new() -> Self {
        let mut arena = Self {
            kinds: Vec::new(),
            intern: HashMap::new(),
        };
        let builtins = [
            (TyId::UNIT, TyKind::Unit),
            (TyId::BOOL, TyKind::Bool),
            (TyId::INT, TyKind::Int),
            (TyId::UINT, TyKind::Uint),
            (TyId::I8, TyKind::I8),
            (TyId::I16, TyKind::I16),
            (TyId::I32, TyKind::I32),
            (TyId::I64, TyKind::I64),
            (TyId::U8, TyKind::U8),
            (TyId::U16, TyKind::U16),
            (TyId::U32, TyKind::U32),
            (TyId::U64, TyKind::U64),
            (TyId::F32, TyKind::F32),
            (TyId::F64, TyKind::F64),
            (TyId::ERROR, TyKind::Error),
            (TyId::STRING, TyKind::String),
            (TyId::AST, TyKind::Ast),
        ];
        for (expected_id, kind) in builtins {
            let id = arena.intern(kind);
            debug_assert_eq!(id, expected_id);
        }
        arena
    }

    pub fn intern(&mut self, kind: TyKind) -> TyId {
        if let Some(&id) = self.intern.get(&kind) {
            return id;
        }
        let id = TyId(self.kinds.len() as u32);
        self.kinds.push(kind.clone());
        self.intern.insert(kind, id);
        id
    }

    #[inline]
    pub fn kind(&self, id: TyId) -> &TyKind {
        &self.kinds[id.index()]
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.kinds.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.kinds.is_empty()
    }

    pub fn ptr(&mut self, inner: TyId) -> TyId {
        self.intern(TyKind::Ptr(inner))
    }

    pub fn slice_ty(&mut self, elem: TyId) -> TyId {
        self.intern(TyKind::Slice(elem))
    }

    pub fn map_ty(&mut self, key: TyId, val: TyId) -> TyId {
        self.intern(TyKind::Map(key, val))
    }

    pub fn chan_ty(&mut self, elem: TyId) -> TyId {
        self.intern(TyKind::Chan(elem))
    }

    pub fn struct_ty(&mut self, sid: StructId, args: Vec<TyId>) -> TyId {
        self.intern(TyKind::Struct(sid, args))
    }

    pub fn enum_ty(&mut self, eid: EnumId, args: Vec<TyId>) -> TyId {
        self.intern(TyKind::Enum(eid, args))
    }

    pub fn interface_ty(&mut self, iid: InterfaceId) -> TyId {
        self.intern(TyKind::Interface(iid))
    }

    pub fn func_ty(&mut self, params: Vec<TyId>, ret: TyId) -> TyId {
        self.intern(TyKind::Func { params, ret })
    }

    pub fn option_ty(&mut self, inner: TyId) -> TyId {
        self.intern(TyKind::Option(inner))
    }

    pub fn result_ty(&mut self, ok: TyId, err: TyId) -> TyId {
        self.intern(TyKind::Result(ok, err))
    }

    pub fn tuple(&mut self, elems: Vec<TyId>) -> TyId {
        if elems.is_empty() {
            return TyId::UNIT;
        }
        self.intern(TyKind::Tuple(elems))
    }

    pub fn param(&mut self, index: u32, name: Symbol) -> TyId {
        self.intern(TyKind::Param(index, name))
    }

    pub fn assoc(&mut self, base: TyId, interface: InterfaceId, name: Symbol) -> TyId {
        self.intern(TyKind::Assoc {
            base,
            interface,
            name,
        })
    }

    pub fn int_var(&mut self, var: u32) -> TyId {
        self.intern(TyKind::IntVar(var))
    }

    pub fn float_var(&mut self, var: u32) -> TyId {
        self.intern(TyKind::FloatVar(var))
    }

    pub fn type_var(&mut self, var: u32) -> TyId {
        self.intern(TyKind::TypeVar(var))
    }

    pub fn is_integer(&self, id: TyId) -> bool {
        matches!(
            self.kind(id),
            TyKind::Int
                | TyKind::Uint
                | TyKind::I8
                | TyKind::I16
                | TyKind::I32
                | TyKind::I64
                | TyKind::U8
                | TyKind::U16
                | TyKind::U32
                | TyKind::U64
                | TyKind::IntVar(_)
        )
    }

    pub fn is_float(&self, id: TyId) -> bool {
        matches!(self.kind(id), TyKind::F32 | TyKind::F64 | TyKind::FloatVar(_))
    }

    pub fn is_numeric(&self, id: TyId) -> bool {
        self.is_integer(id) || self.is_float(id)
    }

    pub fn is_signed_int(&self, id: TyId) -> bool {
        matches!(
            self.kind(id),
            TyKind::Int
                | TyKind::I8
                | TyKind::I16
                | TyKind::I32
                | TyKind::I64
                | TyKind::IntVar(_)
        )
    }

    pub fn is_unsigned_int(&self, id: TyId) -> bool {
        matches!(
            self.kind(id),
            TyKind::Uint | TyKind::U8 | TyKind::U16 | TyKind::U32 | TyKind::U64
        )
    }

    pub fn is_map_key(&self, id: TyId) -> bool {
        self.is_integer(id) || matches!(self.kind(id), TyKind::Bool | TyKind::String | TyKind::Error)
    }

    pub fn is_aggregate(&self, id: TyId) -> bool {
        matches!(
            self.kind(id),
            TyKind::String
                | TyKind::Slice(_)
                | TyKind::Struct(_, _)
                | TyKind::Tuple(_)
                | TyKind::Enum(_, _)
                | TyKind::Interface(_)
                | TyKind::Func { .. }
                | TyKind::Option(_)
                | TyKind::Result(_, _)
        )
    }

    pub fn is_interface(&self, id: TyId) -> bool {
        matches!(self.kind(id), TyKind::Interface(_))
    }

    pub fn is_tagged_union(&self, id: TyId) -> bool {
        matches!(
            self.kind(id),
            TyKind::Enum(_, _) | TyKind::Option(_) | TyKind::Result(_, _)
        )
    }

    pub fn is_ptr(&self, id: TyId) -> bool {
        matches!(self.kind(id), TyKind::Ptr(_))
    }

    pub fn pointee(&self, id: TyId) -> Option<TyId> {
        match *self.kind(id) {
            TyKind::Ptr(inner) => Some(inner),
            _ => None,
        }
    }

    /// Returns whether `id` contains any unresolved generic `Param` or `Assoc` type.
    pub fn contains_param(&self, id: TyId) -> bool {
        match self.kind(id) {
            TyKind::Param(_, _) | TyKind::Assoc { .. } => true,
            TyKind::Ptr(inner)
            | TyKind::Slice(inner)
            | TyKind::Chan(inner)
            | TyKind::Option(inner) => self.contains_param(*inner),
            TyKind::Map(k, v) | TyKind::Result(k, v) => {
                self.contains_param(*k) || self.contains_param(*v)
            }
            TyKind::Struct(_, args) | TyKind::Enum(_, args) | TyKind::Tuple(args) => {
                args.iter().any(|&a| self.contains_param(a))
            }
            TyKind::Func { params, ret } => {
                params.iter().any(|&p| self.contains_param(p)) || self.contains_param(*ret)
            }
            _ => false,
        }
    }

    /// Returns instantiated field types for a concrete or generic struct `TyId`.
    pub fn struct_field_types(&mut self, id: TyId, structs: &[StructDef]) -> Option<Vec<TyId>> {
        let (sid, args) = match self.kind(id).clone() {
            TyKind::Struct(sid, args) => (sid, args),
            _ => return None,
        };
        let fields: Vec<TyId> = structs[sid.index()].fields.iter().map(|f| f.ty).collect();
        if args.is_empty() {
            Some(fields)
        } else {
            Some(
                fields
                    .into_iter()
                    .map(|f| subst::substitute_ty(self, f, &args, &[]))
                    .collect(),
            )
        }
    }

    /// Returns instantiated payload field types for every variant of a tagged union.
    pub fn variant_payloads(&mut self, id: TyId, enums: &[EnumDef]) -> Option<Vec<Vec<TyId>>> {
        match self.kind(id).clone() {
            TyKind::Enum(eid, args) => {
                let raw: Vec<Vec<TyId>> = enums[eid.index()]
                    .variants
                    .iter()
                    .map(|v| v.fields.clone())
                    .collect();
                if args.is_empty() {
                    Some(raw)
                } else {
                    Some(
                        raw.into_iter()
                            .map(|fields| {
                                fields
                                    .into_iter()
                                    .map(|f| subst::substitute_ty(self, f, &args, &[]))
                                    .collect()
                            })
                            .collect(),
                    )
                }
            }
            TyKind::Option(inner) => Some(vec![vec![], vec![inner]]),
            TyKind::Result(ok, err) => Some(vec![vec![ok], vec![err]]),
            _ => None,
        }
    }

    pub fn display(
        &self,
        id: TyId,
        structs: &[StructDef],
        enums: &[EnumDef],
        interfaces: &[InterfaceDef],
        interner: &Interner,
    ) -> String {
        match self.kind(id) {
            TyKind::Unit => "()".to_owned(),
            TyKind::Bool => "bool".to_owned(),
            TyKind::Int => "int".to_owned(),
            TyKind::Uint => "uint".to_owned(),
            TyKind::I8 => "i8".to_owned(),
            TyKind::I16 => "i16".to_owned(),
            TyKind::I32 => "i32".to_owned(),
            TyKind::I64 => "i64".to_owned(),
            TyKind::U8 => "u8".to_owned(),
            TyKind::U16 => "u16".to_owned(),
            TyKind::U32 => "u32".to_owned(),
            TyKind::U64 => "u64".to_owned(),
            TyKind::F32 => "f32".to_owned(),
            TyKind::F64 => "f64".to_owned(),
            TyKind::String => "string".to_owned(),
            TyKind::Ast => "Ast".to_owned(),
            TyKind::Slice(elem) => format!(
                "[]{}",
                self.display(*elem, structs, enums, interfaces, interner)
            ),
            TyKind::Map(k, v) => format!(
                "map[{}]{}",
                self.display(*k, structs, enums, interfaces, interner),
                self.display(*v, structs, enums, interfaces, interner)
            ),
            TyKind::Chan(elem) => format!(
                "chan {}",
                self.display(*elem, structs, enums, interfaces, interner)
            ),
            TyKind::Ptr(inner) => format!(
                "*{}",
                self.display(*inner, structs, enums, interfaces, interner)
            ),
            TyKind::Struct(sid, args) => {
                let name = interner.resolve(structs[sid.index()].name);
                if args.is_empty() {
                    name.to_owned()
                } else {
                    let parts: Vec<String> = args
                        .iter()
                        .map(|&a| self.display(a, structs, enums, interfaces, interner))
                        .collect();
                    format!("{name}[{}]", parts.join(", "))
                }
            }
            TyKind::Enum(eid, args) => {
                let name = interner.resolve(enums[eid.index()].name);
                if args.is_empty() {
                    name.to_owned()
                } else {
                    let parts: Vec<String> = args
                        .iter()
                        .map(|&a| self.display(a, structs, enums, interfaces, interner))
                        .collect();
                    format!("{name}[{}]", parts.join(", "))
                }
            }
            TyKind::Interface(iid) => interner.resolve(interfaces[iid.index()].name).to_owned(),
            TyKind::Func { params, ret } => {
                let parts: Vec<String> = params
                    .iter()
                    .map(|&p| self.display(p, structs, enums, interfaces, interner))
                    .collect();
                if *ret == TyId::UNIT {
                    format!("fn({})", parts.join(", "))
                } else {
                    format!(
                        "fn({}) {}",
                        parts.join(", "),
                        self.display(*ret, structs, enums, interfaces, interner)
                    )
                }
            }
            TyKind::Option(inner) => format!(
                "Option[{}]",
                self.display(*inner, structs, enums, interfaces, interner)
            ),
            TyKind::Result(ok, err) => format!(
                "Result[{}, {}]",
                self.display(*ok, structs, enums, interfaces, interner),
                self.display(*err, structs, enums, interfaces, interner)
            ),
            TyKind::Tuple(elems) => {
                let parts: Vec<String> = elems
                    .iter()
                    .map(|&e| self.display(e, structs, enums, interfaces, interner))
                    .collect();
                format!("({})", parts.join(", "))
            }
            TyKind::Param(_, sym) => interner.resolve(*sym).to_owned(),
            TyKind::Assoc { base, name, .. } => format!(
                "{}.{}",
                self.display(*base, structs, enums, interfaces, interner),
                interner.resolve(*name)
            ),
            TyKind::IntVar(_) => "{integer}".to_owned(),
            TyKind::FloatVar(_) => "{float}".to_owned(),
            TyKind::TypeVar(_) => "_".to_owned(),
            TyKind::Error => "<error>".to_owned(),
        }
    }

    /// Produces a deterministic symbol-safe mangled name for a concrete type.
    pub fn mangle(
        &self,
        id: TyId,
        structs: &[StructDef],
        enums: &[EnumDef],
        interfaces: &[InterfaceDef],
        interner: &Interner,
    ) -> String {
        match self.kind(id) {
            TyKind::Unit => "unit".to_owned(),
            TyKind::Bool => "bool".to_owned(),
            TyKind::Int => "int".to_owned(),
            TyKind::Uint => "uint".to_owned(),
            TyKind::I8 => "i8".to_owned(),
            TyKind::I16 => "i16".to_owned(),
            TyKind::I32 => "i32".to_owned(),
            TyKind::I64 => "i64".to_owned(),
            TyKind::U8 => "u8".to_owned(),
            TyKind::U16 => "u16".to_owned(),
            TyKind::U32 => "u32".to_owned(),
            TyKind::U64 => "u64".to_owned(),
            TyKind::F32 => "f32".to_owned(),
            TyKind::F64 => "f64".to_owned(),
            TyKind::String => "string".to_owned(),
            TyKind::Ast => "Ast".to_owned(),
            TyKind::Slice(elem) => format!(
                "slice_{}",
                self.mangle(*elem, structs, enums, interfaces, interner)
            ),
            TyKind::Map(k, v) => format!(
                "map_{}_{}",
                self.mangle(*k, structs, enums, interfaces, interner),
                self.mangle(*v, structs, enums, interfaces, interner)
            ),
            TyKind::Chan(elem) => format!(
                "chan_{}",
                self.mangle(*elem, structs, enums, interfaces, interner)
            ),
            TyKind::Ptr(inner) => format!(
                "ptr_{}",
                self.mangle(*inner, structs, enums, interfaces, interner)
            ),
            TyKind::Struct(sid, args) => {
                let name = interner.resolve(structs[sid.index()].name);
                if args.is_empty() {
                    name.to_owned()
                } else {
                    let parts: Vec<String> = args
                        .iter()
                        .map(|&a| self.mangle(a, structs, enums, interfaces, interner))
                        .collect();
                    format!("{name}_{}", parts.join("_"))
                }
            }
            TyKind::Enum(eid, args) => {
                let name = interner.resolve(enums[eid.index()].name);
                if args.is_empty() {
                    name.to_owned()
                } else {
                    let parts: Vec<String> = args
                        .iter()
                        .map(|&a| self.mangle(a, structs, enums, interfaces, interner))
                        .collect();
                    format!("{name}_{}", parts.join("_"))
                }
            }
            TyKind::Interface(iid) => {
                format!("iface_{}", interner.resolve(interfaces[iid.index()].name))
            }
            TyKind::Func { params, ret } => {
                let parts: Vec<String> = params
                    .iter()
                    .map(|&p| self.mangle(p, structs, enums, interfaces, interner))
                    .collect();
                format!(
                    "fn_{}_ret_{}",
                    parts.join("_"),
                    self.mangle(*ret, structs, enums, interfaces, interner)
                )
            }
            TyKind::Option(inner) => format!(
                "Option_{}",
                self.mangle(*inner, structs, enums, interfaces, interner)
            ),
            TyKind::Result(ok, err) => format!(
                "Result_{}_{}",
                self.mangle(*ok, structs, enums, interfaces, interner),
                self.mangle(*err, structs, enums, interfaces, interner)
            ),
            TyKind::Tuple(elems) => {
                let parts: Vec<String> = elems
                    .iter()
                    .map(|&e| self.mangle(e, structs, enums, interfaces, interner))
                    .collect();
                format!("tup_{}", parts.join("_"))
            }
            TyKind::Param(idx, _) => format!("P{idx}"),
            TyKind::Assoc { base, name, .. } => format!(
                "{}_{}",
                self.mangle(*base, structs, enums, interfaces, interner),
                interner.resolve(*name)
            ),
            TyKind::IntVar(v) => format!("iv{v}"),
            TyKind::FloatVar(v) => format!("fv{v}"),
            TyKind::TypeVar(v) => format!("tv{v}"),
            TyKind::Error => "err".to_owned(),
        }
    }
}
