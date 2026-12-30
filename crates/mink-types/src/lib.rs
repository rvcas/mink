pub mod layout;
pub mod subst;

use std::collections::{HashMap, HashSet};

use mink_ast::{DeclId, ReceiverKind, StmtId};
use mink_span::{Interner, PkgId, Span, Symbol};

pub use layout::{
    EnumLayout, LayoutCache, MAX_EXT_BITMAP_WORDS, MAX_GC_TRACEABLE_BYTES, NewtypeGuardSet,
    NominalGuardSet, TypeLayout, check_type_cycles, check_type_cycles_filtered,
    compute_guarded_newtypes, compute_guarded_owners, enum_layout_of, enum_layout_of_cached,
    layout_fields, layout_fields_cached, layout_of, layout_of_cached, merge_ptr_bitmap,
    trim_ext_bitmap,
};
pub use subst::{
    resolve_assoc_type_checked, resolve_assoc_type_checked_with_impls, substitute_ty,
    substitute_ty_checked, substitute_ty_checked_with_impls,
};

/// Go-style casing visibility rule: uppercase initial ASCII letter = exported/public,
/// lowercase or `_` = package-private.
#[inline]
pub fn is_exported(name: &str) -> bool {
    name.starts_with(|c: char| c.is_ascii_uppercase())
}

/// Encodes a package `import_path` into a strictly injective, valid ELF/Mach-O/COFF/CLIF
/// identifier component containing only ASCII `[A-Za-z0-9_]`, never containing `__`, and
/// never ending with `_`.
///
/// Prefix-free escape table:
/// - `[A-Za-z0-9]` -> verbatim
/// - `/` -> `_S`
/// - `_` -> `_U`
/// - `-` -> `_D`
/// - `.` -> `_P`
/// - any other byte `b` -> `_X{b:02X}`
pub fn mangle_import_path(import_path: &str) -> String {
    use std::fmt::Write;
    let mut out = String::with_capacity(import_path.len() + 8);
    for b in import_path.bytes() {
        match b {
            b'a'..=b'z' | b'A'..=b'Z' | b'0'..=b'9' => out.push(b as char),
            b'/' => out.push_str("_S"),
            b'_' => out.push_str("_U"),
            b'-' => out.push_str("_D"),
            b'.' => out.push_str("_P"),
            other => {
                let _ = write!(out, "_X{other:02X}");
            }
        }
    }
    out
}

/// Escapes root-package identifiers that begin with a compiler-reserved symbol
/// prefix (`__pkg_`, `__impl_`, `__default_`, `__global_`, `__mink_`, `__r_`) by
/// prepending `__r_`.
///
/// Ordinary identifiers (e.g. `main`, `Box`, `Square`, `Area`, `pkg_util__Box`,
/// `pkg_a_Sapi__Show`) pass through verbatim. This mapping is strictly injective
/// and its image is disjoint from all `__pkg_*`, `__impl_*`, `__default_*`,
/// `__global_*`, and `__mink_*` symbols.
pub fn mangle_root_ident(name: &str) -> String {
    if name.starts_with("__pkg_")
        || name.starts_with("__impl_")
        || name.starts_with("__default_")
        || name.starts_with("__global_")
        || name.starts_with("__mink_")
        || name.starts_with("__r_")
    {
        format!("__r_{name}")
    } else {
        name.to_owned()
    }
}

/// Qualifies a nominal type or interface name (`Struct`, `Enum`, `Interface`)
/// with its package's sanitized `import_path`.
///
/// - Root package (`PkgId::ROOT`): ordinary names remain verbatim (`Box`,
///   `Square`, `pkg_util__Box`), while names starting with a reserved prefix
///   (`__pkg_`, `__impl_`, `__default_`, `__global_`, `__mink_`, `__r_`) are
///   escaped via [`mangle_root_ident`].
/// - Non-root packages (`pkg != PkgId::ROOT`): emitted as
///   `__pkg_<mangled_import_path>__<name>`.
pub fn qualify_nominal_name(pkg: PkgId, import_path: &str, name: &str) -> String {
    if pkg == PkgId::ROOT {
        mangle_root_ident(name)
    } else {
        format!("__pkg_{}__{name}", mangle_import_path(import_path))
    }
}

/// Qualifies a symbol `base_link` with its package's sanitized `import_path`.
///
/// - Root package (`PkgId::ROOT`): ordinary symbols remain unqualified (e.g.
///   `main`, `Point__String`), while symbols colliding with compiler-reserved
///   prefixes (`__pkg_`, `__impl_`, `__default_`, `__global_`, `__mink_`, `__r_`)
///   are escaped via [`mangle_root_ident`].
/// - Non-root packages (`pkg != PkgId::ROOT`): emitted as
///   `__pkg_<mangled_import_path>__<base_link>`.
pub fn qualify_link_name(pkg: PkgId, import_path: &str, base_link: &str) -> String {
    qualify_nominal_name(pkg, import_path, base_link)
}

/// Produces a linker-safe, strictly injective data symbol name for a package global `var`.
/// Always begins with `__global_`, preventing collisions with libc globals (`errno`, `stdout`,
/// `environ`, `optind`, etc.) as well as Mink functions, vtables, and type descriptors.
pub fn qualify_global_link_name(pkg: PkgId, import_path: &str, name: &str) -> String {
    if pkg == PkgId::ROOT {
        format!("__global_root__{name}")
    } else {
        format!("__global_pkg_{}__{name}", mangle_import_path(import_path))
    }
}

/// Escapes every `_` in `s` to `_U` so the output never contains `__` or `_N`
/// and never ends with `_`.
fn escape_underscores(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 4);
    for ch in s.chars() {
        if ch == '_' {
            out.push_str("_U");
        } else {
            out.push(ch);
        }
    }
    out
}

/// Encodes an interface identity `(iface_pkg == PkgId::ROOT, iface_import_path, iface_name)`
/// into a single segment containing no `__` and not ending with `_`.
fn encode_iface_segment(iface_pkg: PkgId, iface_import_path: &str, iface_name: &str) -> String {
    if iface_pkg == PkgId::ROOT {
        escape_underscores(iface_name)
    } else {
        format!(
            "pkg_N{}_N{}",
            mangle_import_path(iface_import_path),
            escape_underscores(iface_name)
        )
    }
}

/// Produces a location-independent `link_name` for an interface `impl` method
/// (`impl <iface> for <target> { fn <method> }`) that is strictly injective in
/// `(iface_pkg == PkgId::ROOT, iface_import_path, iface_name, target_mangled, method_name)`.
///
/// Always begins with `__impl_`, making it provably disjoint from all root
/// top-level/inherent symbols (whose `__impl_*` names are escaped to `__r___impl_*`),
/// from all non-root top-level/inherent symbols (which begin with `__pkg_`),
/// and from default interface methods (which begin with `__default_`).
/// Each component is encoded without `__`, ensuring the `__` separators between
/// interface, `target_mangled`, and method name are uniquely parseable. (Any
/// upstream `TypeArena::mangle` collisions in `target_mangled` are further
/// disambiguated deterministically in `mink-mono`.)
pub fn qualify_impl_method_link_name(
    iface_pkg: PkgId,
    iface_import_path: &str,
    iface_name: &str,
    target_mangled: &str,
    method_name: &str,
) -> String {
    let iface_seg = encode_iface_segment(iface_pkg, iface_import_path, iface_name);
    let target_seg = escape_underscores(target_mangled);
    let method_seg = escape_underscores(method_name);
    format!("__impl_{iface_seg}__{target_seg}__{method_seg}")
}

/// Produces a `link_name` for a default interface method
/// (`type <iface> interface { fn <method>(...) { ... } }`) that is strictly
/// injective in `(iface_pkg == PkgId::ROOT, iface_import_path, iface_name, method_name)`.
///
/// Always begins with `__default_`, making it provably disjoint from all root
/// top-level/inherent symbols (whose `__default_*` names are escaped to
/// `__r___default_*`), from all non-root top-level/inherent symbols (which begin
/// with `__pkg_`), and from overridden interface `impl` methods (which begin
/// with `__impl_`).
pub fn qualify_default_method_link_name(
    iface_pkg: PkgId,
    iface_import_path: &str,
    iface_name: &str,
    method_name: &str,
) -> String {
    let iface_seg = encode_iface_segment(iface_pkg, iface_import_path, iface_name);
    let method_seg = escape_underscores(method_name);
    format!("__default_{iface_seg}__{method_seg}")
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
define_ty_id!(GlobalId);
define_ty_id!(ClosureId);
define_ty_id!(StructId);
define_ty_id!(EnumId);
define_ty_id!(NewtypeId);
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
    AstParamCount,
    AstParamName,
    AstParamIdent,
    AstParamType,
    AstReturnType,
    AstFnBody,
    AstFnReceiver,
    AstTypeParamCount,
    AstTypeParamName,
    AstTypeParamBounds,
    AstFieldAttrCount,
    AstFieldAttrName,
    AstFieldAttrArgCount,
    AstFieldAttrArgKey,
    AstFieldAttrArg,
    AstAttrKey,
    AstAttrValue,
    AstStrValue,
    AstSplice,
    AstIdent,
    AstCallIdent,
    AstParseExpr,
    AstParseStmt,
    AstParseDecls,
    AstError,
    IntToString,
    QuoteParse,
    QuoteSpliceSlice,
    QuoteFmtFloat,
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
            "ast_param_count" => Some(Self::AstParamCount),
            "ast_param_name" => Some(Self::AstParamName),
            "ast_param_ident" => Some(Self::AstParamIdent),
            "ast_param_type" => Some(Self::AstParamType),
            "ast_return_type" => Some(Self::AstReturnType),
            "ast_fn_body" => Some(Self::AstFnBody),
            "ast_fn_receiver" => Some(Self::AstFnReceiver),
            "ast_type_param_count" => Some(Self::AstTypeParamCount),
            "ast_type_param_name" => Some(Self::AstTypeParamName),
            "ast_type_param_bounds" => Some(Self::AstTypeParamBounds),
            "ast_field_attr_count" => Some(Self::AstFieldAttrCount),
            "ast_field_attr_name" => Some(Self::AstFieldAttrName),
            "ast_field_attr_arg_count" => Some(Self::AstFieldAttrArgCount),
            "ast_field_attr_arg_key" => Some(Self::AstFieldAttrArgKey),
            "ast_field_attr_arg" => Some(Self::AstFieldAttrArg),
            "ast_attr_key" => Some(Self::AstAttrKey),
            "ast_attr_value" => Some(Self::AstAttrValue),
            "ast_str_value" => Some(Self::AstStrValue),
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
            Self::AstParamCount => "ast_param_count",
            Self::AstParamName => "ast_param_name",
            Self::AstParamIdent => "ast_param_ident",
            Self::AstParamType => "ast_param_type",
            Self::AstReturnType => "ast_return_type",
            Self::AstFnBody => "ast_fn_body",
            Self::AstFnReceiver => "ast_fn_receiver",
            Self::AstTypeParamCount => "ast_type_param_count",
            Self::AstTypeParamName => "ast_type_param_name",
            Self::AstTypeParamBounds => "ast_type_param_bounds",
            Self::AstFieldAttrCount => "ast_field_attr_count",
            Self::AstFieldAttrName => "ast_field_attr_name",
            Self::AstFieldAttrArgCount => "ast_field_attr_arg_count",
            Self::AstFieldAttrArgKey => "ast_field_attr_arg_key",
            Self::AstFieldAttrArg => "ast_field_attr_arg",
            Self::AstAttrKey => "ast_attr_key",
            Self::AstAttrValue => "ast_attr_value",
            Self::AstStrValue => "ast_str_value",
            Self::AstSplice => "ast_splice",
            Self::AstIdent => "ast_ident",
            Self::AstCallIdent => "ast_call_ident",
            Self::AstParseExpr => "ast_parse_expr",
            Self::AstParseStmt => "ast_parse_stmt",
            Self::AstParseDecls => "ast_parse_decls",
            Self::AstError => "ast_error",
            Self::IntToString => "int_to_string",
            Self::QuoteParse => "quote_parse",
            Self::QuoteSpliceSlice => "quote_splice_slice",
            Self::QuoteFmtFloat => "quote_fmt_float",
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
            Self::AstParamCount => "mink_macro_ast_param_count",
            Self::AstParamName => "mink_macro_ast_param_name",
            Self::AstParamIdent => "mink_macro_ast_param_ident",
            Self::AstParamType => "mink_macro_ast_param_type",
            Self::AstReturnType => "mink_macro_ast_return_type",
            Self::AstFnBody => "mink_macro_ast_fn_body",
            Self::AstFnReceiver => "mink_macro_ast_fn_receiver",
            Self::AstTypeParamCount => "mink_macro_ast_type_param_count",
            Self::AstTypeParamName => "mink_macro_ast_type_param_name",
            Self::AstTypeParamBounds => "mink_macro_ast_type_param_bounds",
            Self::AstFieldAttrCount => "mink_macro_ast_field_attr_count",
            Self::AstFieldAttrName => "mink_macro_ast_field_attr_name",
            Self::AstFieldAttrArgCount => "mink_macro_ast_field_attr_arg_count",
            Self::AstFieldAttrArgKey => "mink_macro_ast_field_attr_arg_key",
            Self::AstFieldAttrArg => "mink_macro_ast_field_attr_arg",
            Self::AstAttrKey => "mink_macro_ast_attr_key",
            Self::AstAttrValue => "mink_macro_ast_attr_value",
            Self::AstStrValue => "mink_macro_ast_str_value",
            Self::AstSplice => "mink_macro_ast_splice",
            Self::AstIdent => "mink_macro_ast_ident",
            Self::AstCallIdent => "mink_macro_ast_call_ident",
            Self::AstParseExpr => "mink_macro_ast_parse_expr",
            Self::AstParseStmt => "mink_macro_ast_parse_stmt",
            Self::AstParseDecls => "mink_macro_ast_parse_decls",
            Self::AstError => "mink_macro_ast_error",
            Self::IntToString => "mink_macro_int_to_string",
            Self::QuoteParse => "mink_macro_quote_parse",
            Self::QuoteSpliceSlice => "mink_macro_quote_splice_slice",
            Self::QuoteFmtFloat => "mink_macro_quote_fmt_float",
        }
    }

    pub fn param_tys(self, types: &mut TypeArena) -> Vec<TyId> {
        match self {
            Self::AstKind
            | Self::AstName
            | Self::AstText
            | Self::AstFieldCount
            | Self::AstVariantCount
            | Self::AstParamCount
            | Self::AstReturnType
            | Self::AstFnBody
            | Self::AstFnReceiver
            | Self::AstTypeParamCount
            | Self::AstAttrKey
            | Self::AstAttrValue
            | Self::AstStrValue
            | Self::AstSplice => vec![TyId::AST],
            Self::AstFieldName
            | Self::AstFieldType
            | Self::AstVariantName
            | Self::AstVariantFieldCount
            | Self::AstParamName
            | Self::AstParamIdent
            | Self::AstParamType
            | Self::AstTypeParamName
            | Self::AstTypeParamBounds
            | Self::AstFieldAttrCount => vec![TyId::AST, TyId::INT],
            Self::AstVariantFieldType | Self::AstFieldAttrName | Self::AstFieldAttrArgCount => {
                vec![TyId::AST, TyId::INT, TyId::INT]
            }
            Self::AstFieldAttrArgKey | Self::AstFieldAttrArg => {
                vec![TyId::AST, TyId::INT, TyId::INT, TyId::INT]
            }
            Self::AstIdent
            | Self::AstCallIdent
            | Self::AstParseExpr
            | Self::AstParseStmt
            | Self::AstParseDecls
            | Self::QuoteParse
            | Self::AstError => vec![TyId::STRING],
            Self::IntToString => vec![TyId::INT],
            Self::QuoteSpliceSlice => vec![types.slice_ty(TyId::AST)],
            Self::QuoteFmtFloat => vec![TyId::F64],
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
            | Self::AstParamName
            | Self::AstParamType
            | Self::AstReturnType
            | Self::AstFnReceiver
            | Self::AstTypeParamName
            | Self::AstTypeParamBounds
            | Self::AstFieldAttrName
            | Self::AstFieldAttrArgKey
            | Self::AstFieldAttrArg
            | Self::AstAttrKey
            | Self::AstStrValue
            | Self::AstSplice
            | Self::IntToString
            | Self::QuoteSpliceSlice
            | Self::QuoteFmtFloat => TyId::STRING,
            Self::AstFieldCount
            | Self::AstVariantCount
            | Self::AstVariantFieldCount
            | Self::AstParamCount
            | Self::AstTypeParamCount
            | Self::AstFieldAttrCount
            | Self::AstFieldAttrArgCount => TyId::INT,
            Self::AstParamIdent
            | Self::AstFnBody
            | Self::AstAttrValue
            | Self::AstIdent
            | Self::AstCallIdent
            | Self::AstParseExpr
            | Self::AstParseStmt
            | Self::AstParseDecls
            | Self::QuoteParse => TyId::AST,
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
    OsGetwd,
    OsMkdir,
    OsMkdirAll,
    OsReadDir,
    OsReadFile,
    OsWriteFile,
    OsRemove,
    OsRemoveAll,
    OsStat,
    OsTempDir,
    OsSetenv,
    OsUnsetenv,
    StrToUpper,
    StrToLower,
    StrconvParseFloat,
    MathSqrt,
    MathCbrt,
    MathPow,
    MathExp,
    MathLog,
    MathLog2,
    MathLog10,
    MathSin,
    MathCos,
    MathTan,
    MathAsin,
    MathAcos,
    MathAtan,
    MathAtan2,
    MathFloor,
    MathCeil,
    MathRound,
    MathTrunc,
    MathHypot,
    MathMod,
    MathFloat64bits,
    MathFloat64frombits,
    AtomicLoadI64,
    AtomicStoreI64,
    AtomicAddI64,
    AtomicSwapI64,
    AtomicCasI64,
    AtomicLoadU64,
    AtomicStoreU64,
    AtomicAddU64,
    AtomicSwapU64,
    AtomicCasU64,
    AtomicLoadI32,
    AtomicStoreI32,
    AtomicAddI32,
    AtomicSwapI32,
    AtomicCasI32,
    AtomicLoadBool,
    AtomicStoreBool,
    AtomicSwapBool,
    AtomicCasBool,
    NetTcpListen,
    NetTcpAccept,
    NetTcpListenerAddr,
    NetTcpListenerSetDeadline,
    NetTcpListenerClose,
    NetTcpDial,
    NetTcpRead,
    NetTcpWrite,
    NetTcpLocalAddr,
    NetTcpPeerAddr,
    NetTcpSetDeadline,
    NetTcpClose,
    NetUdpBind,
    NetUdpRecvFrom,
    NetUdpSendTo,
    NetUdpLocalAddr,
    NetUdpSetDeadline,
    NetUdpClose,
    NetLookupHost,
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
            "__mink_os_getwd" => Some(Self::OsGetwd),
            "__mink_os_mkdir" => Some(Self::OsMkdir),
            "__mink_os_mkdir_all" => Some(Self::OsMkdirAll),
            "__mink_os_read_dir" => Some(Self::OsReadDir),
            "__mink_os_read_file" => Some(Self::OsReadFile),
            "__mink_os_write_file" => Some(Self::OsWriteFile),
            "__mink_os_remove" => Some(Self::OsRemove),
            "__mink_os_remove_all" => Some(Self::OsRemoveAll),
            "__mink_os_stat" => Some(Self::OsStat),
            "__mink_os_temp_dir" => Some(Self::OsTempDir),
            "__mink_os_setenv" => Some(Self::OsSetenv),
            "__mink_os_unsetenv" => Some(Self::OsUnsetenv),
            "__mink_str_to_upper" => Some(Self::StrToUpper),
            "__mink_str_to_lower" => Some(Self::StrToLower),
            "__mink_strconv_parse_float" => Some(Self::StrconvParseFloat),
            "__mink_math_sqrt" => Some(Self::MathSqrt),
            "__mink_math_cbrt" => Some(Self::MathCbrt),
            "__mink_math_pow" => Some(Self::MathPow),
            "__mink_math_exp" => Some(Self::MathExp),
            "__mink_math_log" => Some(Self::MathLog),
            "__mink_math_log2" => Some(Self::MathLog2),
            "__mink_math_log10" => Some(Self::MathLog10),
            "__mink_math_sin" => Some(Self::MathSin),
            "__mink_math_cos" => Some(Self::MathCos),
            "__mink_math_tan" => Some(Self::MathTan),
            "__mink_math_asin" => Some(Self::MathAsin),
            "__mink_math_acos" => Some(Self::MathAcos),
            "__mink_math_atan" => Some(Self::MathAtan),
            "__mink_math_atan2" => Some(Self::MathAtan2),
            "__mink_math_floor" => Some(Self::MathFloor),
            "__mink_math_ceil" => Some(Self::MathCeil),
            "__mink_math_round" => Some(Self::MathRound),
            "__mink_math_trunc" => Some(Self::MathTrunc),
            "__mink_math_hypot" => Some(Self::MathHypot),
            "__mink_math_mod" => Some(Self::MathMod),
            "__mink_math_float64bits" => Some(Self::MathFloat64bits),
            "__mink_math_float64frombits" => Some(Self::MathFloat64frombits),
            "__mink_atomic_load_i64" => Some(Self::AtomicLoadI64),
            "__mink_atomic_store_i64" => Some(Self::AtomicStoreI64),
            "__mink_atomic_add_i64" => Some(Self::AtomicAddI64),
            "__mink_atomic_swap_i64" => Some(Self::AtomicSwapI64),
            "__mink_atomic_cas_i64" => Some(Self::AtomicCasI64),
            "__mink_atomic_load_u64" => Some(Self::AtomicLoadU64),
            "__mink_atomic_store_u64" => Some(Self::AtomicStoreU64),
            "__mink_atomic_add_u64" => Some(Self::AtomicAddU64),
            "__mink_atomic_swap_u64" => Some(Self::AtomicSwapU64),
            "__mink_atomic_cas_u64" => Some(Self::AtomicCasU64),
            "__mink_atomic_load_i32" => Some(Self::AtomicLoadI32),
            "__mink_atomic_store_i32" => Some(Self::AtomicStoreI32),
            "__mink_atomic_add_i32" => Some(Self::AtomicAddI32),
            "__mink_atomic_swap_i32" => Some(Self::AtomicSwapI32),
            "__mink_atomic_cas_i32" => Some(Self::AtomicCasI32),
            "__mink_atomic_load_bool" => Some(Self::AtomicLoadBool),
            "__mink_atomic_store_bool" => Some(Self::AtomicStoreBool),
            "__mink_atomic_swap_bool" => Some(Self::AtomicSwapBool),
            "__mink_atomic_cas_bool" => Some(Self::AtomicCasBool),
            "__mink_net_tcp_listen" => Some(Self::NetTcpListen),
            "__mink_net_tcp_accept" => Some(Self::NetTcpAccept),
            "__mink_net_tcp_listener_addr" => Some(Self::NetTcpListenerAddr),
            "__mink_net_tcp_listener_set_deadline" => Some(Self::NetTcpListenerSetDeadline),
            "__mink_net_tcp_listener_close" => Some(Self::NetTcpListenerClose),
            "__mink_net_tcp_dial" => Some(Self::NetTcpDial),
            "__mink_net_tcp_read" => Some(Self::NetTcpRead),
            "__mink_net_tcp_write" => Some(Self::NetTcpWrite),
            "__mink_net_tcp_local_addr" => Some(Self::NetTcpLocalAddr),
            "__mink_net_tcp_peer_addr" => Some(Self::NetTcpPeerAddr),
            "__mink_net_tcp_set_deadline" => Some(Self::NetTcpSetDeadline),
            "__mink_net_tcp_close" => Some(Self::NetTcpClose),
            "__mink_net_udp_bind" => Some(Self::NetUdpBind),
            "__mink_net_udp_recv_from" => Some(Self::NetUdpRecvFrom),
            "__mink_net_udp_send_to" => Some(Self::NetUdpSendTo),
            "__mink_net_udp_local_addr" => Some(Self::NetUdpLocalAddr),
            "__mink_net_udp_set_deadline" => Some(Self::NetUdpSetDeadline),
            "__mink_net_udp_close" => Some(Self::NetUdpClose),
            "__mink_net_lookup_host" => Some(Self::NetLookupHost),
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
            Self::OsGetwd => "__mink_os_getwd",
            Self::OsMkdir => "__mink_os_mkdir",
            Self::OsMkdirAll => "__mink_os_mkdir_all",
            Self::OsReadDir => "__mink_os_read_dir",
            Self::OsReadFile => "__mink_os_read_file",
            Self::OsWriteFile => "__mink_os_write_file",
            Self::OsRemove => "__mink_os_remove",
            Self::OsRemoveAll => "__mink_os_remove_all",
            Self::OsStat => "__mink_os_stat",
            Self::OsTempDir => "__mink_os_temp_dir",
            Self::OsSetenv => "__mink_os_setenv",
            Self::OsUnsetenv => "__mink_os_unsetenv",
            Self::StrToUpper => "__mink_str_to_upper",
            Self::StrToLower => "__mink_str_to_lower",
            Self::StrconvParseFloat => "__mink_strconv_parse_float",
            Self::MathSqrt => "__mink_math_sqrt",
            Self::MathCbrt => "__mink_math_cbrt",
            Self::MathPow => "__mink_math_pow",
            Self::MathExp => "__mink_math_exp",
            Self::MathLog => "__mink_math_log",
            Self::MathLog2 => "__mink_math_log2",
            Self::MathLog10 => "__mink_math_log10",
            Self::MathSin => "__mink_math_sin",
            Self::MathCos => "__mink_math_cos",
            Self::MathTan => "__mink_math_tan",
            Self::MathAsin => "__mink_math_asin",
            Self::MathAcos => "__mink_math_acos",
            Self::MathAtan => "__mink_math_atan",
            Self::MathAtan2 => "__mink_math_atan2",
            Self::MathFloor => "__mink_math_floor",
            Self::MathCeil => "__mink_math_ceil",
            Self::MathRound => "__mink_math_round",
            Self::MathTrunc => "__mink_math_trunc",
            Self::MathHypot => "__mink_math_hypot",
            Self::MathMod => "__mink_math_mod",
            Self::MathFloat64bits => "__mink_math_float64bits",
            Self::MathFloat64frombits => "__mink_math_float64frombits",
            Self::AtomicLoadI64 => "__mink_atomic_load_i64",
            Self::AtomicStoreI64 => "__mink_atomic_store_i64",
            Self::AtomicAddI64 => "__mink_atomic_add_i64",
            Self::AtomicSwapI64 => "__mink_atomic_swap_i64",
            Self::AtomicCasI64 => "__mink_atomic_cas_i64",
            Self::AtomicLoadU64 => "__mink_atomic_load_u64",
            Self::AtomicStoreU64 => "__mink_atomic_store_u64",
            Self::AtomicAddU64 => "__mink_atomic_add_u64",
            Self::AtomicSwapU64 => "__mink_atomic_swap_u64",
            Self::AtomicCasU64 => "__mink_atomic_cas_u64",
            Self::AtomicLoadI32 => "__mink_atomic_load_i32",
            Self::AtomicStoreI32 => "__mink_atomic_store_i32",
            Self::AtomicAddI32 => "__mink_atomic_add_i32",
            Self::AtomicSwapI32 => "__mink_atomic_swap_i32",
            Self::AtomicCasI32 => "__mink_atomic_cas_i32",
            Self::AtomicLoadBool => "__mink_atomic_load_bool",
            Self::AtomicStoreBool => "__mink_atomic_store_bool",
            Self::AtomicSwapBool => "__mink_atomic_swap_bool",
            Self::AtomicCasBool => "__mink_atomic_cas_bool",
            Self::NetTcpListen => "__mink_net_tcp_listen",
            Self::NetTcpAccept => "__mink_net_tcp_accept",
            Self::NetTcpListenerAddr => "__mink_net_tcp_listener_addr",
            Self::NetTcpListenerSetDeadline => "__mink_net_tcp_listener_set_deadline",
            Self::NetTcpListenerClose => "__mink_net_tcp_listener_close",
            Self::NetTcpDial => "__mink_net_tcp_dial",
            Self::NetTcpRead => "__mink_net_tcp_read",
            Self::NetTcpWrite => "__mink_net_tcp_write",
            Self::NetTcpLocalAddr => "__mink_net_tcp_local_addr",
            Self::NetTcpPeerAddr => "__mink_net_tcp_peer_addr",
            Self::NetTcpSetDeadline => "__mink_net_tcp_set_deadline",
            Self::NetTcpClose => "__mink_net_tcp_close",
            Self::NetUdpBind => "__mink_net_udp_bind",
            Self::NetUdpRecvFrom => "__mink_net_udp_recv_from",
            Self::NetUdpSendTo => "__mink_net_udp_send_to",
            Self::NetUdpLocalAddr => "__mink_net_udp_local_addr",
            Self::NetUdpSetDeadline => "__mink_net_udp_set_deadline",
            Self::NetUdpClose => "__mink_net_udp_close",
            Self::NetLookupHost => "__mink_net_lookup_host",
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
            Self::OsGetwd => "mink_rt_os_getwd",
            Self::OsMkdir => "mink_rt_os_mkdir",
            Self::OsMkdirAll => "mink_rt_os_mkdir_all",
            Self::OsReadDir => "mink_rt_os_read_dir",
            Self::OsReadFile => "mink_rt_os_read_file",
            Self::OsWriteFile => "mink_rt_os_write_file",
            Self::OsRemove => "mink_rt_os_remove",
            Self::OsRemoveAll => "mink_rt_os_remove_all",
            Self::OsStat => "mink_rt_os_stat",
            Self::OsTempDir => "mink_rt_os_temp_dir",
            Self::OsSetenv => "mink_rt_os_setenv",
            Self::OsUnsetenv => "mink_rt_os_unsetenv",
            Self::StrToUpper => "mink_rt_str_to_upper",
            Self::StrToLower => "mink_rt_str_to_lower",
            Self::StrconvParseFloat => "mink_rt_strconv_parse_float",
            Self::MathSqrt => "mink_rt_math_sqrt",
            Self::MathCbrt => "mink_rt_math_cbrt",
            Self::MathPow => "mink_rt_math_pow",
            Self::MathExp => "mink_rt_math_exp",
            Self::MathLog => "mink_rt_math_log",
            Self::MathLog2 => "mink_rt_math_log2",
            Self::MathLog10 => "mink_rt_math_log10",
            Self::MathSin => "mink_rt_math_sin",
            Self::MathCos => "mink_rt_math_cos",
            Self::MathTan => "mink_rt_math_tan",
            Self::MathAsin => "mink_rt_math_asin",
            Self::MathAcos => "mink_rt_math_acos",
            Self::MathAtan => "mink_rt_math_atan",
            Self::MathAtan2 => "mink_rt_math_atan2",
            Self::MathFloor => "mink_rt_math_floor",
            Self::MathCeil => "mink_rt_math_ceil",
            Self::MathRound => "mink_rt_math_round",
            Self::MathTrunc => "mink_rt_math_trunc",
            Self::MathHypot => "mink_rt_math_hypot",
            Self::MathMod => "mink_rt_math_mod",
            Self::MathFloat64bits => "mink_rt_math_float64bits",
            Self::MathFloat64frombits => "mink_rt_math_float64frombits",
            Self::AtomicLoadI64 => "mink_rt_atomic_load_i64",
            Self::AtomicStoreI64 => "mink_rt_atomic_store_i64",
            Self::AtomicAddI64 => "mink_rt_atomic_add_i64",
            Self::AtomicSwapI64 => "mink_rt_atomic_swap_i64",
            Self::AtomicCasI64 => "mink_rt_atomic_cas_i64",
            Self::AtomicLoadU64 => "mink_rt_atomic_load_u64",
            Self::AtomicStoreU64 => "mink_rt_atomic_store_u64",
            Self::AtomicAddU64 => "mink_rt_atomic_add_u64",
            Self::AtomicSwapU64 => "mink_rt_atomic_swap_u64",
            Self::AtomicCasU64 => "mink_rt_atomic_cas_u64",
            Self::AtomicLoadI32 => "mink_rt_atomic_load_i32",
            Self::AtomicStoreI32 => "mink_rt_atomic_store_i32",
            Self::AtomicAddI32 => "mink_rt_atomic_add_i32",
            Self::AtomicSwapI32 => "mink_rt_atomic_swap_i32",
            Self::AtomicCasI32 => "mink_rt_atomic_cas_i32",
            Self::AtomicLoadBool => "mink_rt_atomic_load_bool",
            Self::AtomicStoreBool => "mink_rt_atomic_store_bool",
            Self::AtomicSwapBool => "mink_rt_atomic_swap_bool",
            Self::AtomicCasBool => "mink_rt_atomic_cas_bool",
            Self::NetTcpListen => "mink_rt_net_tcp_listen",
            Self::NetTcpAccept => "mink_rt_net_tcp_accept",
            Self::NetTcpListenerAddr => "mink_rt_net_tcp_listener_addr",
            Self::NetTcpListenerSetDeadline => "mink_rt_net_tcp_listener_set_deadline",
            Self::NetTcpListenerClose => "mink_rt_net_tcp_listener_close",
            Self::NetTcpDial => "mink_rt_net_tcp_dial",
            Self::NetTcpRead => "mink_rt_net_tcp_read",
            Self::NetTcpWrite => "mink_rt_net_tcp_write",
            Self::NetTcpLocalAddr => "mink_rt_net_tcp_local_addr",
            Self::NetTcpPeerAddr => "mink_rt_net_tcp_peer_addr",
            Self::NetTcpSetDeadline => "mink_rt_net_tcp_set_deadline",
            Self::NetTcpClose => "mink_rt_net_tcp_close",
            Self::NetUdpBind => "mink_rt_net_udp_bind",
            Self::NetUdpRecvFrom => "mink_rt_net_udp_recv_from",
            Self::NetUdpSendTo => "mink_rt_net_udp_send_to",
            Self::NetUdpLocalAddr => "mink_rt_net_udp_local_addr",
            Self::NetUdpSetDeadline => "mink_rt_net_udp_set_deadline",
            Self::NetUdpClose => "mink_rt_net_udp_close",
            Self::NetLookupHost => "mink_rt_net_lookup_host",
        }
    }

    pub fn param_tys(self, types: &mut TypeArena) -> Vec<TyId> {
        match self {
            Self::FmtPrint
            | Self::FmtPrintln
            | Self::StrToUpper
            | Self::StrToLower
            | Self::OsUnsetenv => vec![TyId::STRING],
            Self::FmtInt
            | Self::TimeAfter
            | Self::OsExit
            | Self::NetTcpListenerAddr
            | Self::NetTcpLocalAddr
            | Self::NetTcpPeerAddr
            | Self::NetUdpLocalAddr => vec![TyId::INT],
            Self::FmtUint => vec![TyId::UINT],
            Self::FmtFloat
            | Self::MathSqrt
            | Self::MathCbrt
            | Self::MathExp
            | Self::MathLog
            | Self::MathLog2
            | Self::MathLog10
            | Self::MathSin
            | Self::MathCos
            | Self::MathTan
            | Self::MathAsin
            | Self::MathAcos
            | Self::MathAtan
            | Self::MathFloor
            | Self::MathCeil
            | Self::MathRound
            | Self::MathTrunc
            | Self::MathFloat64bits => vec![TyId::F64],
            Self::MathPow | Self::MathAtan2 | Self::MathHypot | Self::MathMod => {
                vec![TyId::F64, TyId::F64]
            }
            Self::MathFloat64frombits => vec![TyId::U64],
            Self::FmtSprintf => vec![TyId::STRING, types.slice_ty(TyId::STRING)],
            Self::TimeNow | Self::OsArgs | Self::OsTempDir => Vec::new(),
            Self::OsGetwd => vec![types.ptr(TyId::STRING)],
            Self::OsGetenv
            | Self::OsMkdir
            | Self::OsMkdirAll
            | Self::OsReadDir
            | Self::OsReadFile
            | Self::OsRemove
            | Self::OsRemoveAll
            | Self::NetTcpListen
            | Self::NetUdpBind
            | Self::NetLookupHost => vec![TyId::STRING, types.ptr(TyId::STRING)],
            Self::OsSetenv => vec![TyId::STRING, TyId::STRING],
            Self::OsWriteFile => vec![TyId::STRING, TyId::STRING, types.ptr(TyId::STRING)],
            Self::OsStat => vec![
                TyId::STRING,
                types.ptr(TyId::INT),
                types.ptr(TyId::BOOL),
                types.ptr(TyId::INT),
                types.ptr(TyId::STRING),
            ],
            Self::StrconvParseFloat => vec![TyId::STRING, types.ptr(TyId::F64)],
            Self::AtomicLoadI64 => vec![types.ptr(TyId::I64)],
            Self::AtomicStoreI64 | Self::AtomicAddI64 | Self::AtomicSwapI64 => {
                vec![types.ptr(TyId::I64), TyId::I64]
            }
            Self::AtomicCasI64 => vec![types.ptr(TyId::I64), TyId::I64, TyId::I64],
            Self::AtomicLoadU64 => vec![types.ptr(TyId::U64)],
            Self::AtomicStoreU64 | Self::AtomicAddU64 | Self::AtomicSwapU64 => {
                vec![types.ptr(TyId::U64), TyId::U64]
            }
            Self::AtomicCasU64 => vec![types.ptr(TyId::U64), TyId::U64, TyId::U64],
            Self::AtomicLoadI32 => vec![types.ptr(TyId::I32)],
            Self::AtomicStoreI32 | Self::AtomicAddI32 | Self::AtomicSwapI32 => {
                vec![types.ptr(TyId::I32), TyId::I32]
            }
            Self::AtomicCasI32 => vec![types.ptr(TyId::I32), TyId::I32, TyId::I32],
            Self::AtomicLoadBool => vec![types.ptr(TyId::BOOL)],
            Self::AtomicStoreBool | Self::AtomicSwapBool => {
                vec![types.ptr(TyId::BOOL), TyId::BOOL]
            }
            Self::AtomicCasBool => vec![types.ptr(TyId::BOOL), TyId::BOOL, TyId::BOOL],
            Self::NetTcpAccept
            | Self::NetTcpListenerClose
            | Self::NetTcpClose
            | Self::NetUdpClose => vec![TyId::INT, types.ptr(TyId::STRING)],
            Self::NetTcpListenerSetDeadline => {
                vec![TyId::INT, TyId::INT, types.ptr(TyId::STRING)]
            }
            Self::NetTcpDial => vec![TyId::STRING, TyId::INT, types.ptr(TyId::STRING)],
            Self::NetTcpRead => vec![
                TyId::INT,
                TyId::INT,
                types.ptr(TyId::STRING),
                types.ptr(TyId::STRING),
            ],
            Self::NetTcpWrite => vec![TyId::INT, TyId::STRING, types.ptr(TyId::STRING)],
            Self::NetTcpSetDeadline | Self::NetUdpSetDeadline => {
                vec![TyId::INT, TyId::INT, TyId::INT, types.ptr(TyId::STRING)]
            }
            Self::NetUdpRecvFrom => vec![
                TyId::INT,
                TyId::INT,
                types.ptr(TyId::STRING),
                types.ptr(TyId::STRING),
                types.ptr(TyId::STRING),
            ],
            Self::NetUdpSendTo => vec![
                TyId::INT,
                TyId::STRING,
                TyId::STRING,
                types.ptr(TyId::STRING),
            ],
        }
    }

    pub fn return_ty(self, types: &mut TypeArena) -> TyId {
        match self {
            Self::FmtPrint
            | Self::FmtPrintln
            | Self::OsExit
            | Self::AtomicStoreI64
            | Self::AtomicStoreU64
            | Self::AtomicStoreI32
            | Self::AtomicStoreBool => TyId::UNIT,
            Self::FmtInt
            | Self::FmtUint
            | Self::FmtFloat
            | Self::FmtSprintf
            | Self::StrToUpper
            | Self::StrToLower
            | Self::OsTempDir
            | Self::NetTcpListenerAddr
            | Self::NetTcpLocalAddr
            | Self::NetTcpPeerAddr
            | Self::NetUdpLocalAddr => TyId::STRING,
            Self::TimeNow
            | Self::OsWriteFile
            | Self::NetTcpListen
            | Self::NetTcpAccept
            | Self::NetTcpDial
            | Self::NetTcpWrite
            | Self::NetUdpBind
            | Self::NetUdpSendTo => TyId::INT,
            Self::TimeAfter => types.chan_ty(TyId::INT),
            Self::OsArgs | Self::OsReadDir | Self::NetLookupHost => types.slice_ty(TyId::STRING),
            Self::OsGetenv
            | Self::OsGetwd
            | Self::OsMkdir
            | Self::OsMkdirAll
            | Self::OsReadFile
            | Self::OsRemove
            | Self::OsRemoveAll
            | Self::OsStat
            | Self::OsSetenv
            | Self::OsUnsetenv
            | Self::StrconvParseFloat
            | Self::AtomicCasI64
            | Self::AtomicCasU64
            | Self::AtomicCasI32
            | Self::AtomicLoadBool
            | Self::AtomicSwapBool
            | Self::AtomicCasBool
            | Self::NetTcpListenerSetDeadline
            | Self::NetTcpListenerClose
            | Self::NetTcpRead
            | Self::NetTcpSetDeadline
            | Self::NetTcpClose
            | Self::NetUdpRecvFrom
            | Self::NetUdpSetDeadline
            | Self::NetUdpClose => TyId::BOOL,
            Self::MathSqrt
            | Self::MathCbrt
            | Self::MathPow
            | Self::MathExp
            | Self::MathLog
            | Self::MathLog2
            | Self::MathLog10
            | Self::MathSin
            | Self::MathCos
            | Self::MathTan
            | Self::MathAsin
            | Self::MathAcos
            | Self::MathAtan
            | Self::MathAtan2
            | Self::MathFloor
            | Self::MathCeil
            | Self::MathRound
            | Self::MathTrunc
            | Self::MathHypot
            | Self::MathMod
            | Self::MathFloat64frombits => TyId::F64,
            Self::MathFloat64bits
            | Self::AtomicLoadU64
            | Self::AtomicAddU64
            | Self::AtomicSwapU64 => TyId::U64,
            Self::AtomicLoadI64 | Self::AtomicAddI64 | Self::AtomicSwapI64 => TyId::I64,
            Self::AtomicLoadI32 | Self::AtomicAddI32 | Self::AtomicSwapI32 => TyId::I32,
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
    Newtype(NewtypeId),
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
    /// Fixed-size stack-allocated array `[N]T`.
    Array(TyId, u64),
    /// Reference-counted / GC-managed hash map handle (`*MinkMap`).
    Map(TyId, TyId),
    /// GC-managed typed channel handle (`*MinkChan`).
    Chan(TyId),
    Ptr(TyId),
    /// Struct instantiation: `Point` (`args = []`) or `Box[int]` (`args = [INT]`).
    Struct(StructId, Vec<TyId>),
    /// Enum instantiation: `Shape` (`args = []`) or `Either[int, bool]` (`args = [INT, BOOL]`).
    Enum(EnumId, Vec<TyId>),
    /// Nominal newtype instantiation: `UserId` (`args = []`) or `Boxed[int]` (`args = [INT]`).
    Newtype(NewtypeId, Vec<TyId>),
    /// Interface value type (fat pointer `(data_ptr, vtable_ptr)`, no `dyn` keyword).
    Interface(InterfaceId),
    /// First-class function / closure value (fat pointer `(fn_ptr, env_ptr)`).
    Func {
        params: Vec<TyId>,
        ret: TyId,
        variadic: bool,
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
pub struct NewtypeDef {
    pub id: NewtypeId,
    pub pkg: PkgId,
    pub decl: DeclId,
    pub name: Symbol,
    pub name_span: Span,
    pub type_params: Vec<TypeParamDef>,
    pub underlying: TyId,
    pub underlying_span: Span,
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
    /// Method-local generic type parameters (`fn Map[U](self, ...)`).
    /// Indexed starting at `1` (`Param(1..=N)`) because `Param(0, "Self")` is reserved for `Self`.
    pub type_params: Vec<TypeParamDef>,
    pub receiver: ReceiverKind,
    /// Parameter types (excluding `self`), expressed using `TyKind::Param(0, "Self")` for `Self`
    /// and `TyKind::Param(1.., _)` for method type parameters.
    pub params: Vec<(Symbol, TyId, Span)>,
    /// Element type `T` if the final parameter is variadic (`...T`), whose entry in `params` is `[]T`.
    pub variadic_elem: Option<TyId>,
    pub return_ty: TyId,
    pub return_span: Span,
    /// Optional default method body.
    pub default_body: Option<StmtId>,
    /// Generic template `FuncId` (with `type_params = [Self: Interface, method_tparams...]`)
    /// if `default_body` is `Some`.
    pub default_func: Option<FuncId>,
}

#[derive(Debug, Clone)]
pub struct InterfaceDef {
    pub id: InterfaceId,
    pub pkg: PkgId,
    pub decl: DeclId,
    pub name: Symbol,
    pub name_span: Span,
    /// Direct embedded superinterfaces (deduplicated, declaration order, cycle back-edges pruned).
    pub super_interfaces: Vec<InterfaceId>,
    /// All strict transitive superinterfaces in deterministic, duplicate-free order
    /// (excluding `self.id`). Index `k` is the exact super-vtable slot `k` in `MirVtable`
    /// for O(1) fat-pointer upcasting `Sub -> Super`.
    pub all_super_interfaces: Vec<InterfaceId>,
    /// Own associated types declared directly in this interface (not duplicated from superinterfaces).
    pub assoc_types: Vec<AssocTypeDef>,
    /// Own methods declared directly in this interface (not duplicated from superinterfaces).
    pub methods: Vec<InterfaceMethodDef>,
    /// True if this interface can be used as a dynamic fat-pointer value type.
    pub object_safe: bool,
    pub object_safety_reason: Option<String>,
}

impl InterfaceDef {
    /// Returns the super-vtable slot index of strict superinterface `target`, or `None` if
    /// `self` does not transitively embed `target`.
    #[inline]
    pub fn super_vtable_slot(&self, target: InterfaceId) -> Option<u32> {
        self.all_super_interfaces
            .iter()
            .position(|&id| id == target)
            .map(|pos| pos as u32)
    }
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

/// Outcome of [`TypeArena::peel_newtypes_detailed_with_guard`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PeelStatus {
    Ok,
    CycleOrDepthAborted,
    AssocOverflowed,
}

/// Sentinel entry in `TypeArena::peeled_newtype_cache` marking a nested `TyKind::Newtype`
/// that was newly interned inside a non-newtype wrapper during `precompute_newtype_peels`
/// and has not yet been peeled on demand.
const PEEL_UNCOMPUTED: TyId = TyId(u32::MAX);

/// Interning arena for all semantic types in a compilation unit.
#[derive(Debug, Clone)]
pub struct TypeArena {
    kinds: Vec<TyKind>,
    intern: HashMap<TyKind, TyId>,
    /// Populated via [`Self::precompute_newtype_peels`] before MIR opt / codegen for O(1) `&self`
    /// newtype unwrapping.
    peeled_newtype_cache: Vec<TyId>,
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
            peeled_newtype_cache: Vec::new(),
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

    pub fn array_ty(&mut self, elem: TyId, len: u64) -> TyId {
        self.intern(TyKind::Array(elem, len))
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

    pub fn newtype_ty(&mut self, nid: NewtypeId, args: Vec<TyId>) -> TyId {
        self.intern(TyKind::Newtype(nid, args))
    }

    pub fn interface_ty(&mut self, iid: InterfaceId) -> TyId {
        self.intern(TyKind::Interface(iid))
    }

    pub fn func_ty(&mut self, params: Vec<TyId>, ret: TyId) -> TyId {
        self.func_ty_variadic(params, ret, false)
    }

    pub fn func_ty_variadic(&mut self, params: Vec<TyId>, ret: TyId, variadic: bool) -> TyId {
        self.intern(TyKind::Func {
            params,
            ret,
            variadic,
        })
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
        matches!(
            self.kind(id),
            TyKind::F32 | TyKind::F64 | TyKind::FloatVar(_)
        )
    }

    pub fn is_numeric(&self, id: TyId) -> bool {
        self.is_integer(id) || self.is_float(id)
    }

    pub fn is_signed_int(&self, id: TyId) -> bool {
        matches!(
            self.kind(id),
            TyKind::Int | TyKind::I8 | TyKind::I16 | TyKind::I32 | TyKind::I64 | TyKind::IntVar(_)
        )
    }

    pub fn is_unsigned_int(&self, id: TyId) -> bool {
        matches!(
            self.kind(id),
            TyKind::Uint | TyKind::U8 | TyKind::U16 | TyKind::U32 | TyKind::U64
        )
    }

    /// Returns the closed `[min, max]` integer domain in `i128` for concrete integer types
    /// (`int`, `uint`, `i8..i64`, `u8..u64`, including built-in aliases `byte = u8`, `rune = i32`).
    /// Returns `None` for non-integer types and unresolved `IntVar`.
    pub fn int_bounds(&self, id: TyId) -> Option<(i128, i128)> {
        match *self.kind(id) {
            TyKind::I8 => Some((i128::from(i8::MIN), i128::from(i8::MAX))),
            TyKind::I16 => Some((i128::from(i16::MIN), i128::from(i16::MAX))),
            TyKind::I32 => Some((i128::from(i32::MIN), i128::from(i32::MAX))),
            TyKind::I64 | TyKind::Int => Some((i128::from(i64::MIN), i128::from(i64::MAX))),
            TyKind::U8 => Some((0, i128::from(u8::MAX))),
            TyKind::U16 => Some((0, i128::from(u16::MAX))),
            TyKind::U32 => Some((0, i128::from(u32::MAX))),
            TyKind::U64 | TyKind::Uint => Some((0, i128::from(u64::MAX))),
            _ => None,
        }
    }

    /// Peels a single outer `TyKind::Newtype` layer (substituting generic args if present).
    /// Returns `None` if `id` is not a `Newtype`.
    pub fn newtype_underlying_once_checked(
        &mut self,
        id: TyId,
        newtypes: &[NewtypeDef],
        impls: &[InterfaceImpl],
    ) -> Option<(TyId, bool)> {
        let (nid, args) = match self.kind(id) {
            TyKind::Newtype(nid, args) => (*nid, args.clone()),
            _ => return None,
        };
        let raw_underlying = newtypes[nid.index()].underlying;
        if args.is_empty() {
            Some((raw_underlying, false))
        } else {
            Some(subst::substitute_ty_checked(
                self,
                raw_underlying,
                &args,
                impls,
            ))
        }
    }

    /// Detailed newtype peeling using a precomputed [`NewtypeGuardSet`].
    ///
    /// - Acyclic non-assoc generic newtypes are never artificially capped.
    /// - Statically cyclic generic newtypes track `(prev_h, non_shrinking)` (updating `prev_h` to `h`
    ///   on every step, threshold `> MAX_OWNER_REENTRY_DEPTH`) and return `PeelStatus::CycleOrDepthAborted`.
    /// - Associated-type substitution overflows or `> MAX_LAYOUT_ASSOC_DEPTH` assoc hops return
    ///   `PeelStatus::AssocOverflowed`.
    /// - When `trace` is `Some`, every visited `TyKind::Newtype` `TyId` along the chain is pushed.
    pub fn peel_newtypes_detailed_with_guard(
        &mut self,
        id: TyId,
        newtypes: &[NewtypeDef],
        impls: &[InterfaceImpl],
        guards: &NewtypeGuardSet,
    ) -> (TyId, PeelStatus, usize) {
        self.peel_newtypes_inner(id, newtypes, impls, Some(guards), None)
    }

    fn peel_newtypes_inner(
        &mut self,
        id: TyId,
        newtypes: &[NewtypeDef],
        impls: &[InterfaceImpl],
        precomputed_guards: Option<&NewtypeGuardSet>,
        mut trace: Option<&mut Vec<TyId>>,
    ) -> (TyId, PeelStatus, usize) {
        if !matches!(self.kind(id), TyKind::Newtype(_, _)) {
            return (id, PeelStatus::Ok, 0);
        }
        let mut cur = id;
        let mut seen_small = [TyId::ERROR; 8];
        let mut seen_small_len = 0usize;
        let mut seen_set: Option<HashSet<TyId>> = None;
        let mut lazy_guards: Option<NewtypeGuardSet> = None;
        let mut generic_seen_once: Option<HashSet<NewtypeId>> = None;
        let mut cycle_state: Option<HashMap<NewtypeId, (usize, usize)>> = None;
        let mut height_memo: HashMap<TyId, usize> = HashMap::new();
        let mut assoc_hops = 0usize;

        loop {
            let (nid, is_generic) = match self.kind(cur) {
                TyKind::Newtype(nid, args) => (*nid, !args.is_empty()),
                _ => return (cur, PeelStatus::Ok, assoc_hops),
            };
            if let Some(set) = seen_set.as_mut() {
                if !set.insert(cur) {
                    return (TyId::ERROR, PeelStatus::CycleOrDepthAborted, assoc_hops);
                }
            } else if seen_small[..seen_small_len].contains(&cur) {
                return (TyId::ERROR, PeelStatus::CycleOrDepthAborted, assoc_hops);
            } else if seen_small_len < seen_small.len() {
                seen_small[seen_small_len] = cur;
                seen_small_len += 1;
            } else {
                let mut set = HashSet::with_capacity(16);
                set.extend(seen_small);
                set.insert(cur);
                seen_set = Some(set);
            }
            if let Some(tr) = trace.as_deref_mut() {
                tr.push(cur);
            }
            if is_generic {
                // Fast path: only inspect/compute NewtypeGuardSet if precomputed or a generic
                // newtype repeats along the same chain.
                let need_guard = precomputed_guards.is_some()
                    || lazy_guards.is_some()
                    || !generic_seen_once
                        .get_or_insert_with(HashSet::new)
                        .insert(nid);
                if need_guard {
                    let g = if let Some(pg) = precomputed_guards {
                        pg
                    } else {
                        lazy_guards.get_or_insert_with(|| compute_guarded_newtypes(self, newtypes))
                    };
                    if g.is_on_static_cycle(nid) {
                        let h = layout::ty_height_iterative(self, cur, &mut height_memo);
                        let map = cycle_state.get_or_insert_with(HashMap::new);
                        if let Some(&(prev_h, prev_ns)) = map.get(&nid) {
                            if h < prev_h {
                                map.insert(nid, (h, prev_ns));
                            } else {
                                let next_ns = prev_ns + 1;
                                if next_ns > layout::MAX_OWNER_REENTRY_DEPTH {
                                    return (
                                        TyId::ERROR,
                                        PeelStatus::CycleOrDepthAborted,
                                        assoc_hops,
                                    );
                                }
                                map.insert(nid, (h, next_ns));
                            }
                        } else {
                            map.insert(nid, (h, 0));
                        }
                    }
                    if g.has_assoc(nid) {
                        assoc_hops += 1;
                        if assoc_hops > layout::MAX_LAYOUT_ASSOC_DEPTH {
                            return (TyId::ERROR, PeelStatus::AssocOverflowed, assoc_hops);
                        }
                    }
                }
            }
            let Some((next, ov)) = self.newtype_underlying_once_checked(cur, newtypes, impls)
            else {
                return (cur, PeelStatus::Ok, assoc_hops);
            };
            if ov {
                return (TyId::ERROR, PeelStatus::AssocOverflowed, assoc_hops);
            }
            cur = next;
        }
    }

    /// Recursively peels all outer `TyKind::Newtype` layers, guarding against exact cycles
    /// and statically-cyclic / assoc-expanding generic newtypes (returning `(TyId::ERROR, true)`
    /// on cycle/overflow).
    pub fn peel_newtypes_checked(
        &mut self,
        id: TyId,
        newtypes: &[NewtypeDef],
        impls: &[InterfaceImpl],
    ) -> (TyId, bool) {
        let (ty, status, _) = self.peel_newtypes_inner(id, newtypes, impls, None, None);
        (ty, status != PeelStatus::Ok)
    }

    /// Convenience wrapper over [`Self::peel_newtypes_checked`].
    pub fn peel_newtypes(
        &mut self,
        id: TyId,
        newtypes: &[NewtypeDef],
        impls: &[InterfaceImpl],
    ) -> TyId {
        self.peel_newtypes_checked(id, newtypes, impls).0
    }

    /// Pads `peeled_newtype_cache` up to `self.kinds.len()`, marking non-newtype entries with
    /// themselves and newly interned `TyKind::Newtype` entries with `PEEL_UNCOMPUTED`.
    fn pad_peel_cache_to_len(&mut self) {
        let old_len = self.peeled_newtype_cache.len();
        let new_len = self.kinds.len();
        if old_len >= new_len {
            return;
        }
        self.peeled_newtype_cache.reserve(new_len - old_len);
        for j in old_len..new_len {
            let ty = TyId(j as u32);
            let entry = if matches!(self.kind(ty), TyKind::Newtype(_, _)) {
                PEEL_UNCOMPUTED
            } else {
                ty
            };
            self.peeled_newtype_cache.push(entry);
        }
    }

    /// Precomputes O(1) peeled targets for every `TyId` currently in the arena, plus any finite
    /// nested `TyKind::Newtype`s newly interned by non-overflowing peels.
    ///
    /// - When a peel overflows (`ov == true`), ONLY the actual outer newtypes on `chain` are
    ///   mapped to `TyId::ERROR`; non-`chain` newly interned argument newtypes are never poisoned
    ///   and never enqueued, preserving strict termination on growing cycles (`Loop[Box[T]]`).
    /// - When a peel succeeds (`ov == false`), newly interned nested `TyKind::Newtype`s are
    ///   peeled via a cycle-safe DFS worklist (halting on non-shrinking `NewtypeId` re-entry so
    ///   valid recursive-behind-indirection newtypes like `type Tree[T] []Tree[Box[T]]` terminate
    ///   immediately while finite nested newtypes like `Outer -> Mid -> Inner` peel completely).
    pub fn precompute_newtype_peels(&mut self, newtypes: &[NewtypeDef], impls: &[InterfaceImpl]) {
        enum PeelWork {
            Enter(TyId),
            Leave(NewtypeId, Option<usize>),
        }

        let start = self.peeled_newtype_cache.len();
        let initial_len = self.kinds.len();
        if start >= initial_len {
            return;
        }
        let has_generic_newtype = newtypes.iter().any(|nt| !nt.type_params.is_empty())
            && (start..initial_len)
                .any(|idx| matches!(self.kind(TyId(idx as u32)), TyKind::Newtype(_, _)));
        let guards = if has_generic_newtype {
            Some(compute_guarded_newtypes(self, newtypes))
        } else {
            None
        };
        let mut resolved_extra: HashMap<TyId, TyId> = HashMap::new();
        let mut chain: Vec<TyId> = Vec::new();
        let mut path_nids: HashMap<NewtypeId, usize> = HashMap::new();
        let mut height_memo: HashMap<TyId, usize> = HashMap::new();
        let mut work: Vec<PeelWork> = Vec::new();

        for i in start..initial_len {
            let ty = TyId(i as u32);
            let peeled = if let Some(&cached) = resolved_extra.get(&ty) {
                cached
            } else if !matches!(self.kind(ty), TyKind::Newtype(_, _)) {
                ty
            } else {
                let before_len = self.kinds.len();
                chain.clear();
                let (res, status, _) = self.peel_newtypes_inner(
                    ty,
                    newtypes,
                    impls,
                    guards.as_ref(),
                    Some(&mut chain),
                );
                let ov = status != PeelStatus::Ok;
                let target = if ov { TyId::ERROR } else { res };
                for &mid in &chain {
                    resolved_extra.insert(mid, target);
                }
                if !ov {
                    work.clear();
                    let mut pushed_root_leaves = false;
                    for j in before_len..self.kinds.len() {
                        let new_ty = TyId(j as u32);
                        if matches!(self.kind(new_ty), TyKind::Newtype(_, _))
                            && !resolved_extra.contains_key(&new_ty)
                        {
                            if !pushed_root_leaves {
                                for &mid in &chain {
                                    if let TyKind::Newtype(mid_nid, _) = *self.kind(mid) {
                                        let mid_h = layout::ty_height_iterative(
                                            self,
                                            mid,
                                            &mut height_memo,
                                        );
                                        let prev = path_nids.insert(mid_nid, mid_h);
                                        work.push(PeelWork::Leave(mid_nid, prev));
                                    }
                                }
                                pushed_root_leaves = true;
                            }
                            work.push(PeelWork::Enter(new_ty));
                        }
                    }
                    while let Some(item) = work.pop() {
                        match item {
                            PeelWork::Leave(nid, prev) => {
                                if let Some(p) = prev {
                                    path_nids.insert(nid, p);
                                } else {
                                    path_nids.remove(&nid);
                                }
                            }
                            PeelWork::Enter(cur_ty) => {
                                if resolved_extra.contains_key(&cur_ty) {
                                    continue;
                                }
                                let TyKind::Newtype(cur_nid, _) = *self.kind(cur_ty) else {
                                    continue;
                                };
                                let cur_h =
                                    layout::ty_height_iterative(self, cur_ty, &mut height_memo);
                                if let Some(&prev_h) = path_nids.get(&cur_nid)
                                    && cur_h >= prev_h
                                {
                                    continue;
                                }
                                let prev = path_nids.insert(cur_nid, cur_h);
                                work.push(PeelWork::Leave(cur_nid, prev));

                                let cur_before = self.kinds.len();
                                chain.clear();
                                let (cur_res, cur_status, _) = self.peel_newtypes_inner(
                                    cur_ty,
                                    newtypes,
                                    impls,
                                    guards.as_ref(),
                                    Some(&mut chain),
                                );
                                let cur_ov = cur_status != PeelStatus::Ok;
                                let cur_target = if cur_ov { TyId::ERROR } else { cur_res };
                                for &mid in &chain {
                                    resolved_extra.insert(mid, cur_target);
                                }
                                if !cur_ov {
                                    for &mid in &chain {
                                        if mid != cur_ty
                                            && let TyKind::Newtype(mid_nid, _) = *self.kind(mid)
                                        {
                                            let mid_h = layout::ty_height_iterative(
                                                self,
                                                mid,
                                                &mut height_memo,
                                            );
                                            let prev_mid = path_nids.insert(mid_nid, mid_h);
                                            work.push(PeelWork::Leave(mid_nid, prev_mid));
                                        }
                                    }
                                    for j in cur_before..self.kinds.len() {
                                        let new_ty = TyId(j as u32);
                                        if matches!(self.kind(new_ty), TyKind::Newtype(_, _))
                                            && !resolved_extra.contains_key(&new_ty)
                                        {
                                            work.push(PeelWork::Enter(new_ty));
                                        }
                                    }
                                }
                            }
                        }
                    }
                    debug_assert!(path_nids.is_empty());
                }
                target
            };
            self.peeled_newtype_cache.push(peeled);
        }

        // Fill entries for any TyIds newly interned during `start..initial_len`.
        for j in initial_len..self.kinds.len() {
            let ty = TyId(j as u32);
            let entry = if let Some(&cached) = resolved_extra.get(&ty) {
                cached
            } else if matches!(self.kind(ty), TyKind::Newtype(_, _)) {
                PEEL_UNCOMPUTED
            } else {
                ty
            };
            self.peeled_newtype_cache.push(entry);
        }
    }

    /// Ensures `ty` has a finalized entry in `peeled_newtype_cache` (peeling on demand if `ty`
    /// was previously left as `PEEL_UNCOMPUTED` or newly interned).
    pub fn ensure_newtype_peel(
        &mut self,
        ty: TyId,
        newtypes: &[NewtypeDef],
        impls: &[InterfaceImpl],
    ) {
        self.pad_peel_cache_to_len();
        let idx = ty.index();
        if self.peeled_newtype_cache[idx] != PEEL_UNCOMPUTED {
            return;
        }
        if !matches!(self.kind(ty), TyKind::Newtype(_, _)) {
            self.peeled_newtype_cache[idx] = ty;
            return;
        }
        let mut chain = Vec::new();
        let (res, status, _) =
            self.peel_newtypes_inner(ty, newtypes, impls, None, Some(&mut chain));
        let target = if status != PeelStatus::Ok {
            TyId::ERROR
        } else {
            res
        };
        self.pad_peel_cache_to_len();
        self.peeled_newtype_cache[idx] = target;
        for mid in chain {
            if self.peeled_newtype_cache[mid.index()] == PEEL_UNCOMPUTED {
                self.peeled_newtype_cache[mid.index()] = target;
            }
        }
    }

    /// Iteratively ensures `root` and every structurally reachable nested `TyKind::Newtype`
    /// (through `Array`, `Slice`, `Ptr`, `Chan`, `Option`, `Result`, `Map`, `Tuple`, `Func`,
    /// `Struct`/`Enum`/`Newtype` type arguments, and peeled underlying types) has a finalized
    /// non-`PEEL_UNCOMPUTED` entry in `peeled_newtype_cache`.
    ///
    /// Halts descent through peeled targets on non-shrinking `NewtypeId` re-entry so valid
    /// recursive-behind-indirection newtypes (`type Tree[T] []Tree[Box[T]]`) terminate cleanly
    /// while still finalizing every directly reached newtype's peel slot.
    pub fn ensure_newtype_peels_deep(
        &mut self,
        root: TyId,
        newtypes: &[NewtypeDef],
        impls: &[InterfaceImpl],
    ) {
        if newtypes.is_empty()
            || matches!(
                self.kind(root),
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
                    | TyKind::Error
            )
        {
            return;
        }

        enum DeepWork {
            Enter(TyId),
            Leave(NewtypeId, Option<usize>),
        }

        let mut visited: HashSet<TyId> = HashSet::new();
        let mut path_nids: HashMap<NewtypeId, usize> = HashMap::new();
        let mut height_memo: HashMap<TyId, usize> = HashMap::new();
        let mut stack: Vec<DeepWork> = vec![DeepWork::Enter(root)];

        while let Some(item) = stack.pop() {
            match item {
                DeepWork::Leave(nid, prev) => {
                    if let Some(p) = prev {
                        path_nids.insert(nid, p);
                    } else {
                        path_nids.remove(&nid);
                    }
                }
                DeepWork::Enter(ty) => {
                    if !visited.insert(ty) {
                        continue;
                    }
                    match self.kind(ty).clone() {
                        TyKind::Newtype(nid, args) => {
                            self.ensure_newtype_peel(ty, newtypes, impls);
                            let peeled = self.peel_newtype(ty);
                            for a in args {
                                stack.push(DeepWork::Enter(a));
                            }
                            if peeled != ty && peeled != TyId::ERROR {
                                let h = layout::ty_height_iterative(self, ty, &mut height_memo);
                                let can_descend = match path_nids.get(&nid) {
                                    Some(&prev_h) => h < prev_h,
                                    None => true,
                                };
                                if can_descend {
                                    let prev = path_nids.insert(nid, h);
                                    stack.push(DeepWork::Leave(nid, prev));
                                    stack.push(DeepWork::Enter(peeled));
                                }
                            }
                        }
                        TyKind::Array(e, _)
                        | TyKind::Slice(e)
                        | TyKind::Ptr(e)
                        | TyKind::Chan(e)
                        | TyKind::Option(e) => {
                            stack.push(DeepWork::Enter(e));
                        }
                        TyKind::Map(k, v) | TyKind::Result(k, v) => {
                            stack.push(DeepWork::Enter(k));
                            stack.push(DeepWork::Enter(v));
                        }
                        TyKind::Tuple(elems) => {
                            for e in elems {
                                stack.push(DeepWork::Enter(e));
                            }
                        }
                        TyKind::Func { params, ret, .. } => {
                            for p in params {
                                stack.push(DeepWork::Enter(p));
                            }
                            stack.push(DeepWork::Enter(ret));
                        }
                        TyKind::Struct(_, args) | TyKind::Enum(_, args) => {
                            for a in args {
                                stack.push(DeepWork::Enter(a));
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
    }

    /// O(1) `&self` newtype peeling using the cache populated by [`Self::precompute_newtype_peels`].
    /// Before finalization, returns `ty` unchanged.
    #[inline]
    pub fn peel_newtype(&self, ty: TyId) -> TyId {
        match self.peeled_newtype_cache.get(ty.index()).copied() {
            Some(p) => {
                debug_assert_ne!(
                    p, PEEL_UNCOMPUTED,
                    "uncomputed newtype peel escaped to peel_newtype({ty:?})"
                );
                if p != PEEL_UNCOMPUTED { p } else { ty }
            }
            None => ty,
        }
    }

    /// Returns the `TyKind` of `ty` after O(1) cached newtype peeling.
    #[inline]
    pub fn underlying_kind(&self, ty: TyId) -> &TyKind {
        self.kind(self.peel_newtype(ty))
    }

    pub fn is_map_key(&self, id: TyId) -> bool {
        self.is_integer(id)
            || matches!(self.kind(id), TyKind::Bool | TyKind::String | TyKind::Error)
    }

    pub fn is_map_key_resolved(
        &mut self,
        id: TyId,
        newtypes: &[NewtypeDef],
        impls: &[InterfaceImpl],
    ) -> bool {
        let peeled = self.peel_newtypes(id, newtypes, impls);
        self.is_map_key(peeled)
    }

    pub fn is_aggregate(&self, id: TyId) -> bool {
        matches!(
            self.underlying_kind(id),
            TyKind::String
                | TyKind::Slice(_)
                | TyKind::Array(_, _)
                | TyKind::Struct(_, _)
                | TyKind::Tuple(_)
                | TyKind::Enum(_, _)
                | TyKind::Interface(_)
                | TyKind::Func { .. }
                | TyKind::Option(_)
                | TyKind::Result(_, _)
        )
    }

    pub fn is_aggregate_resolved(
        &mut self,
        id: TyId,
        newtypes: &[NewtypeDef],
        impls: &[InterfaceImpl],
    ) -> bool {
        let peeled = self.peel_newtypes(id, newtypes, impls);
        matches!(
            self.kind(peeled),
            TyKind::String
                | TyKind::Slice(_)
                | TyKind::Array(_, _)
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
            self.underlying_kind(id),
            TyKind::Enum(_, _) | TyKind::Option(_) | TyKind::Result(_, _)
        )
    }

    /// Deliberately does NOT peel `TyKind::Newtype`: vtable trampolines rely on distinguishing
    /// `*self` (`TyKind::Ptr(MyPtr)`) from value-receiver `self` (`TyKind::Newtype(MyPtr)`).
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
            TyKind::Param(_, _) | TyKind::Assoc { .. } => return true,
            TyKind::Ptr(_)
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
        self.contains_param_inner(id, &mut visited)
    }

    fn contains_param_inner(&self, id: TyId, visited: &mut HashSet<TyId>) -> bool {
        if !visited.insert(id) {
            return false;
        }
        match self.kind(id) {
            TyKind::Param(_, _) | TyKind::Assoc { .. } => true,
            TyKind::Ptr(inner)
            | TyKind::Slice(inner)
            | TyKind::Array(inner, _)
            | TyKind::Chan(inner)
            | TyKind::Option(inner) => self.contains_param_inner(*inner, visited),
            TyKind::Map(k, v) | TyKind::Result(k, v) => {
                self.contains_param_inner(*k, visited) || self.contains_param_inner(*v, visited)
            }
            TyKind::Struct(_, args)
            | TyKind::Enum(_, args)
            | TyKind::Newtype(_, args)
            | TyKind::Tuple(args) => args.iter().any(|&a| self.contains_param_inner(a, visited)),
            TyKind::Func { params, ret, .. } => {
                params
                    .iter()
                    .any(|&p| self.contains_param_inner(p, visited))
                    || self.contains_param_inner(*ret, visited)
            }
            _ => false,
        }
    }

    /// Returns instantiated field types for a concrete or generic struct `TyId`,
    /// along with whether any associated-type substitution exceeded the depth/cycle limit.
    pub fn struct_field_types_checked(
        &mut self,
        id: TyId,
        structs: &[StructDef],
        impls: &[InterfaceImpl],
    ) -> Option<(Vec<TyId>, bool)> {
        let id = self.peel_newtype(id);
        let (sid, args) = match self.kind(id).clone() {
            TyKind::Struct(sid, args) => (sid, args),
            _ => return None,
        };
        let fields: Vec<TyId> = structs[sid.index()].fields.iter().map(|f| f.ty).collect();
        if args.is_empty() {
            Some((fields, false))
        } else {
            let mut any_overflowed = false;
            let resolved = fields
                .into_iter()
                .map(|f| {
                    let (ty, ov) = subst::substitute_ty_checked(self, f, &args, impls);
                    any_overflowed |= ov;
                    ty
                })
                .collect();
            Some((resolved, any_overflowed))
        }
    }

    /// Returns instantiated field types for a concrete or generic struct `TyId`.
    pub fn struct_field_types(
        &mut self,
        id: TyId,
        structs: &[StructDef],
        impls: &[InterfaceImpl],
    ) -> Option<Vec<TyId>> {
        self.struct_field_types_checked(id, structs, impls)
            .map(|(fields, _)| fields)
    }

    /// Returns instantiated payload field types for every variant of a tagged union,
    /// along with whether any associated-type substitution exceeded the depth/cycle limit.
    pub fn variant_payloads_checked(
        &mut self,
        id: TyId,
        enums: &[EnumDef],
        impls: &[InterfaceImpl],
    ) -> Option<(Vec<Vec<TyId>>, bool)> {
        let id = self.peel_newtype(id);
        match self.kind(id).clone() {
            TyKind::Enum(eid, args) => {
                let raw: Vec<Vec<TyId>> = enums[eid.index()]
                    .variants
                    .iter()
                    .map(|v| v.fields.clone())
                    .collect();
                if args.is_empty() {
                    Some((raw, false))
                } else {
                    let mut any_overflowed = false;
                    let resolved = raw
                        .into_iter()
                        .map(|fields| {
                            fields
                                .into_iter()
                                .map(|f| {
                                    let (ty, ov) =
                                        subst::substitute_ty_checked(self, f, &args, impls);
                                    any_overflowed |= ov;
                                    ty
                                })
                                .collect()
                        })
                        .collect();
                    Some((resolved, any_overflowed))
                }
            }
            TyKind::Option(inner) => Some((vec![vec![], vec![inner]], false)),
            TyKind::Result(ok, err) => Some((vec![vec![ok], vec![err]], false)),
            _ => None,
        }
    }

    /// Returns instantiated payload field types for every variant of a tagged union.
    pub fn variant_payloads(
        &mut self,
        id: TyId,
        enums: &[EnumDef],
        impls: &[InterfaceImpl],
    ) -> Option<Vec<Vec<TyId>>> {
        self.variant_payloads_checked(id, enums, impls)
            .map(|(variants, _)| variants)
    }

    pub fn display(
        &self,
        id: TyId,
        structs: &[StructDef],
        enums: &[EnumDef],
        newtypes: &[NewtypeDef],
        interfaces: &[InterfaceDef],
        interner: &Interner,
    ) -> String {
        let mut out = String::new();
        let mut truncated = false;
        self.display_into(
            id,
            structs,
            enums,
            newtypes,
            interfaces,
            interner,
            &mut out,
            &mut truncated,
        );
        out
    }

    #[allow(clippy::too_many_arguments)]
    fn display_into(
        &self,
        id: TyId,
        structs: &[StructDef],
        enums: &[EnumDef],
        newtypes: &[NewtypeDef],
        interfaces: &[InterfaceDef],
        interner: &Interner,
        out: &mut String,
        truncated: &mut bool,
    ) {
        use std::fmt::Write;
        const MAX_DISPLAY_BYTES: usize = 2048;

        if *truncated {
            return;
        }
        if out.len() >= MAX_DISPLAY_BYTES {
            out.push_str("...");
            *truncated = true;
            return;
        }
        match self.kind(id) {
            TyKind::Unit => out.push_str("()"),
            TyKind::Bool => out.push_str("bool"),
            TyKind::Int => out.push_str("int"),
            TyKind::Uint => out.push_str("uint"),
            TyKind::I8 => out.push_str("i8"),
            TyKind::I16 => out.push_str("i16"),
            TyKind::I32 => out.push_str("i32"),
            TyKind::I64 => out.push_str("i64"),
            TyKind::U8 => out.push_str("u8"),
            TyKind::U16 => out.push_str("u16"),
            TyKind::U32 => out.push_str("u32"),
            TyKind::U64 => out.push_str("u64"),
            TyKind::F32 => out.push_str("f32"),
            TyKind::F64 => out.push_str("f64"),
            TyKind::String => out.push_str("string"),
            TyKind::Ast => out.push_str("Ast"),
            TyKind::Slice(elem) => {
                out.push_str("[]");
                self.display_into(
                    *elem, structs, enums, newtypes, interfaces, interner, out, truncated,
                );
            }
            TyKind::Array(elem, len) => {
                let _ = write!(out, "[{len}]");
                self.display_into(
                    *elem, structs, enums, newtypes, interfaces, interner, out, truncated,
                );
            }
            TyKind::Map(k, v) => {
                out.push_str("map[");
                self.display_into(
                    *k, structs, enums, newtypes, interfaces, interner, out, truncated,
                );
                if *truncated {
                    return;
                }
                out.push(']');
                self.display_into(
                    *v, structs, enums, newtypes, interfaces, interner, out, truncated,
                );
            }
            TyKind::Chan(elem) => {
                out.push_str("chan ");
                self.display_into(
                    *elem, structs, enums, newtypes, interfaces, interner, out, truncated,
                );
            }
            TyKind::Ptr(inner) => {
                out.push('*');
                self.display_into(
                    *inner, structs, enums, newtypes, interfaces, interner, out, truncated,
                );
            }
            TyKind::Struct(sid, args) => {
                out.push_str(interner.resolve(structs[sid.index()].name));
                if !args.is_empty() {
                    out.push('[');
                    for (i, &a) in args.iter().enumerate() {
                        if i > 0 {
                            out.push_str(", ");
                        }
                        self.display_into(
                            a, structs, enums, newtypes, interfaces, interner, out, truncated,
                        );
                        if *truncated {
                            return;
                        }
                    }
                    out.push(']');
                }
            }
            TyKind::Enum(eid, args) => {
                out.push_str(interner.resolve(enums[eid.index()].name));
                if !args.is_empty() {
                    out.push('[');
                    for (i, &a) in args.iter().enumerate() {
                        if i > 0 {
                            out.push_str(", ");
                        }
                        self.display_into(
                            a, structs, enums, newtypes, interfaces, interner, out, truncated,
                        );
                        if *truncated {
                            return;
                        }
                    }
                    out.push(']');
                }
            }
            TyKind::Newtype(nid, args) => {
                out.push_str(interner.resolve(newtypes[nid.index()].name));
                if !args.is_empty() {
                    out.push('[');
                    for (i, &a) in args.iter().enumerate() {
                        if i > 0 {
                            out.push_str(", ");
                        }
                        self.display_into(
                            a, structs, enums, newtypes, interfaces, interner, out, truncated,
                        );
                        if *truncated {
                            return;
                        }
                    }
                    out.push(']');
                }
            }
            TyKind::Interface(iid) => out.push_str(interner.resolve(interfaces[iid.index()].name)),
            TyKind::Func {
                params,
                ret,
                variadic,
            } => {
                out.push_str("fn(");
                for (i, &p) in params.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    if *variadic && i + 1 == params.len() {
                        out.push_str("...");
                        if let TyKind::Slice(elem) = self.kind(p) {
                            self.display_into(
                                *elem, structs, enums, newtypes, interfaces, interner, out,
                                truncated,
                            );
                        } else {
                            self.display_into(
                                p, structs, enums, newtypes, interfaces, interner, out, truncated,
                            );
                        }
                    } else {
                        self.display_into(
                            p, structs, enums, newtypes, interfaces, interner, out, truncated,
                        );
                    }
                    if *truncated {
                        return;
                    }
                }
                out.push(')');
                if *ret != TyId::UNIT {
                    out.push(' ');
                    self.display_into(
                        *ret, structs, enums, newtypes, interfaces, interner, out, truncated,
                    );
                }
            }
            TyKind::Option(inner) => {
                out.push_str("Option[");
                self.display_into(
                    *inner, structs, enums, newtypes, interfaces, interner, out, truncated,
                );
                if *truncated {
                    return;
                }
                out.push(']');
            }
            TyKind::Result(ok, err) => {
                out.push_str("Result[");
                self.display_into(
                    *ok, structs, enums, newtypes, interfaces, interner, out, truncated,
                );
                if *truncated {
                    return;
                }
                out.push_str(", ");
                self.display_into(
                    *err, structs, enums, newtypes, interfaces, interner, out, truncated,
                );
                if *truncated {
                    return;
                }
                out.push(']');
            }
            TyKind::Tuple(elems) => {
                out.push('(');
                for (i, &e) in elems.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    self.display_into(
                        e, structs, enums, newtypes, interfaces, interner, out, truncated,
                    );
                    if *truncated {
                        return;
                    }
                }
                out.push(')');
            }
            TyKind::Param(_, sym) => out.push_str(interner.resolve(*sym)),
            TyKind::Assoc { base, name, .. } => {
                self.display_into(
                    *base, structs, enums, newtypes, interfaces, interner, out, truncated,
                );
                if *truncated {
                    return;
                }
                out.push('.');
                out.push_str(interner.resolve(*name));
            }
            TyKind::IntVar(_) => out.push_str("{integer}"),
            TyKind::FloatVar(_) => out.push_str("{float}"),
            TyKind::TypeVar(_) => out.push('_'),
            TyKind::Error => out.push_str("<error>"),
        }
    }

    /// Produces a deterministic symbol-safe mangled name for a concrete type.
    ///
    /// For normal types whose unrolled name fits within `MAX_MANGLE_LEN` bytes, returns
    /// the human-readable structural name. For deep DAG types whose unrolled name would
    /// exceed `MAX_MANGLE_LEN`, short-circuits immediately and returns a deterministic
    /// `O(|DAG|)` 128-bit structural hash (`dag_<16hex>_<16hex>`).
    #[allow(clippy::too_many_arguments)]
    pub fn mangle(
        &self,
        id: TyId,
        structs: &[StructDef],
        enums: &[EnumDef],
        newtypes: &[NewtypeDef],
        interfaces: &[InterfaceDef],
        packages: &[mink_ast::PackageUnit],
        interner: &Interner,
    ) -> String {
        let mut out = String::new();
        if self.mangle_into(
            id, structs, enums, newtypes, interfaces, packages, interner, &mut out,
        ) {
            out
        } else {
            let mut memo: HashMap<TyId, (u64, u64)> = HashMap::new();
            let (h1, h2) = self.hash_ty_dag(
                id, structs, enums, newtypes, interfaces, packages, interner, &mut memo,
            );
            format!("dag_{h1:016x}_{h2:016x}")
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn mangle_into(
        &self,
        id: TyId,
        structs: &[StructDef],
        enums: &[EnumDef],
        newtypes: &[NewtypeDef],
        interfaces: &[InterfaceDef],
        packages: &[mink_ast::PackageUnit],
        interner: &Interner,
        out: &mut String,
    ) -> bool {
        use std::fmt::Write;
        const MAX_MANGLE_LEN: usize = 256;

        if out.len() > MAX_MANGLE_LEN {
            return false;
        }
        let qualify_nominal = |pkg: PkgId, raw: &str| -> String {
            let ip = packages
                .get(pkg.index())
                .map(|p| p.import_path.as_str())
                .unwrap_or("");
            qualify_nominal_name(pkg, ip, raw)
        };
        match self.kind(id) {
            TyKind::Unit => out.push_str("unit"),
            TyKind::Bool => out.push_str("bool"),
            TyKind::Int => out.push_str("int"),
            TyKind::Uint => out.push_str("uint"),
            TyKind::I8 => out.push_str("i8"),
            TyKind::I16 => out.push_str("i16"),
            TyKind::I32 => out.push_str("i32"),
            TyKind::I64 => out.push_str("i64"),
            TyKind::U8 => out.push_str("u8"),
            TyKind::U16 => out.push_str("u16"),
            TyKind::U32 => out.push_str("u32"),
            TyKind::U64 => out.push_str("u64"),
            TyKind::F32 => out.push_str("f32"),
            TyKind::F64 => out.push_str("f64"),
            TyKind::String => out.push_str("string"),
            TyKind::Ast => out.push_str("Ast"),
            TyKind::Slice(elem) => {
                out.push_str("slice_");
                if !self.mangle_into(
                    *elem, structs, enums, newtypes, interfaces, packages, interner, out,
                ) {
                    return false;
                }
            }
            TyKind::Array(elem, len) => {
                let _ = write!(out, "arr_{len}_");
                if !self.mangle_into(
                    *elem, structs, enums, newtypes, interfaces, packages, interner, out,
                ) {
                    return false;
                }
            }
            TyKind::Map(k, v) => {
                out.push_str("map_");
                if !self.mangle_into(
                    *k, structs, enums, newtypes, interfaces, packages, interner, out,
                ) {
                    return false;
                }
                out.push('_');
                if !self.mangle_into(
                    *v, structs, enums, newtypes, interfaces, packages, interner, out,
                ) {
                    return false;
                }
            }
            TyKind::Chan(elem) => {
                out.push_str("chan_");
                if !self.mangle_into(
                    *elem, structs, enums, newtypes, interfaces, packages, interner, out,
                ) {
                    return false;
                }
            }
            TyKind::Ptr(inner) => {
                out.push_str("ptr_");
                if !self.mangle_into(
                    *inner, structs, enums, newtypes, interfaces, packages, interner, out,
                ) {
                    return false;
                }
            }
            TyKind::Struct(sid, args) => {
                let def = &structs[sid.index()];
                out.push_str(&qualify_nominal(def.pkg, interner.resolve(def.name)));
                if !args.is_empty() {
                    out.push('_');
                    for (i, &a) in args.iter().enumerate() {
                        if i > 0 {
                            out.push('_');
                        }
                        if !self.mangle_into(
                            a, structs, enums, newtypes, interfaces, packages, interner, out,
                        ) {
                            return false;
                        }
                    }
                }
            }
            TyKind::Enum(eid, args) => {
                let def = &enums[eid.index()];
                out.push_str(&qualify_nominal(def.pkg, interner.resolve(def.name)));
                if !args.is_empty() {
                    out.push('_');
                    for (i, &a) in args.iter().enumerate() {
                        if i > 0 {
                            out.push('_');
                        }
                        if !self.mangle_into(
                            a, structs, enums, newtypes, interfaces, packages, interner, out,
                        ) {
                            return false;
                        }
                    }
                }
            }
            TyKind::Newtype(nid, args) => {
                let def = &newtypes[nid.index()];
                out.push_str(&qualify_nominal(def.pkg, interner.resolve(def.name)));
                if !args.is_empty() {
                    out.push('_');
                    for (i, &a) in args.iter().enumerate() {
                        if i > 0 {
                            out.push('_');
                        }
                        if !self.mangle_into(
                            a, structs, enums, newtypes, interfaces, packages, interner, out,
                        ) {
                            return false;
                        }
                    }
                }
            }
            TyKind::Interface(iid) => {
                let def = &interfaces[iid.index()];
                out.push_str("iface_");
                out.push_str(&qualify_nominal(def.pkg, interner.resolve(def.name)));
            }
            TyKind::Func {
                params,
                ret,
                variadic,
            } => {
                out.push_str(if *variadic { "fn_var_" } else { "fn_" });
                for (i, &p) in params.iter().enumerate() {
                    if i > 0 {
                        out.push('_');
                    }
                    if !self.mangle_into(
                        p, structs, enums, newtypes, interfaces, packages, interner, out,
                    ) {
                        return false;
                    }
                }
                out.push_str("_ret_");
                if !self.mangle_into(
                    *ret, structs, enums, newtypes, interfaces, packages, interner, out,
                ) {
                    return false;
                }
            }
            TyKind::Option(inner) => {
                out.push_str("Option_");
                if !self.mangle_into(
                    *inner, structs, enums, newtypes, interfaces, packages, interner, out,
                ) {
                    return false;
                }
            }
            TyKind::Result(ok, err) => {
                out.push_str("Result_");
                if !self.mangle_into(
                    *ok, structs, enums, newtypes, interfaces, packages, interner, out,
                ) {
                    return false;
                }
                out.push('_');
                if !self.mangle_into(
                    *err, structs, enums, newtypes, interfaces, packages, interner, out,
                ) {
                    return false;
                }
            }
            TyKind::Tuple(elems) => {
                out.push_str("tup_");
                for (i, &e) in elems.iter().enumerate() {
                    if i > 0 {
                        out.push('_');
                    }
                    if !self.mangle_into(
                        e, structs, enums, newtypes, interfaces, packages, interner, out,
                    ) {
                        return false;
                    }
                }
            }
            TyKind::Param(idx, _) => {
                let _ = write!(out, "P{idx}");
            }
            TyKind::Assoc { base, name, .. } => {
                if !self.mangle_into(
                    *base, structs, enums, newtypes, interfaces, packages, interner, out,
                ) {
                    return false;
                }
                out.push('_');
                out.push_str(interner.resolve(*name));
            }
            TyKind::IntVar(v) => {
                let _ = write!(out, "iv{v}");
            }
            TyKind::FloatVar(v) => {
                let _ = write!(out, "fv{v}");
            }
            TyKind::TypeVar(v) => {
                let _ = write!(out, "tv{v}");
            }
            TyKind::Error => out.push_str("err"),
        }
        out.len() <= MAX_MANGLE_LEN
    }

    #[allow(clippy::too_many_arguments)]
    fn hash_ty_dag(
        &self,
        id: TyId,
        structs: &[StructDef],
        enums: &[EnumDef],
        newtypes: &[NewtypeDef],
        interfaces: &[InterfaceDef],
        packages: &[mink_ast::PackageUnit],
        interner: &Interner,
        memo: &mut HashMap<TyId, (u64, u64)>,
    ) -> (u64, u64) {
        if let Some(&cached) = memo.get(&id) {
            return cached;
        }
        let mut h = DagHasher128::new();
        let write_nominal = |h: &mut DagHasher128, pkg: PkgId, name: Symbol| {
            h.write_u64(u64::from(pkg.0));
            let ip = packages
                .get(pkg.index())
                .map(|p| p.import_path.as_str())
                .unwrap_or("");
            h.write_bytes(ip.as_bytes());
            h.write_bytes(interner.resolve(name).as_bytes());
        };
        match self.kind(id) {
            TyKind::Unit => h.write_byte(1),
            TyKind::Bool => h.write_byte(2),
            TyKind::Int => h.write_byte(3),
            TyKind::Uint => h.write_byte(4),
            TyKind::I8 => h.write_byte(5),
            TyKind::I16 => h.write_byte(6),
            TyKind::I32 => h.write_byte(7),
            TyKind::I64 => h.write_byte(8),
            TyKind::U8 => h.write_byte(9),
            TyKind::U16 => h.write_byte(10),
            TyKind::U32 => h.write_byte(11),
            TyKind::U64 => h.write_byte(12),
            TyKind::F32 => h.write_byte(13),
            TyKind::F64 => h.write_byte(14),
            TyKind::String => h.write_byte(15),
            TyKind::Ast => h.write_byte(16),
            TyKind::Slice(elem) => {
                h.write_byte(17);
                let eh = self.hash_ty_dag(
                    *elem, structs, enums, newtypes, interfaces, packages, interner, memo,
                );
                h.write_pair(eh);
            }
            TyKind::Map(k, v) => {
                h.write_byte(18);
                let kh = self.hash_ty_dag(
                    *k, structs, enums, newtypes, interfaces, packages, interner, memo,
                );
                let vh = self.hash_ty_dag(
                    *v, structs, enums, newtypes, interfaces, packages, interner, memo,
                );
                h.write_pair(kh);
                h.write_pair(vh);
            }
            TyKind::Chan(elem) => {
                h.write_byte(19);
                let eh = self.hash_ty_dag(
                    *elem, structs, enums, newtypes, interfaces, packages, interner, memo,
                );
                h.write_pair(eh);
            }
            TyKind::Ptr(inner) => {
                h.write_byte(20);
                let ih = self.hash_ty_dag(
                    *inner, structs, enums, newtypes, interfaces, packages, interner, memo,
                );
                h.write_pair(ih);
            }
            TyKind::Struct(sid, args) => {
                h.write_byte(21);
                let def = &structs[sid.index()];
                write_nominal(&mut h, def.pkg, def.name);
                h.write_u64(args.len() as u64);
                for &a in args {
                    let ah = self.hash_ty_dag(
                        a, structs, enums, newtypes, interfaces, packages, interner, memo,
                    );
                    h.write_pair(ah);
                }
            }
            TyKind::Enum(eid, args) => {
                h.write_byte(22);
                let def = &enums[eid.index()];
                write_nominal(&mut h, def.pkg, def.name);
                h.write_u64(args.len() as u64);
                for &a in args {
                    let ah = self.hash_ty_dag(
                        a, structs, enums, newtypes, interfaces, packages, interner, memo,
                    );
                    h.write_pair(ah);
                }
            }
            TyKind::Interface(iid) => {
                h.write_byte(23);
                let def = &interfaces[iid.index()];
                write_nominal(&mut h, def.pkg, def.name);
            }
            TyKind::Func {
                params,
                ret,
                variadic,
            } => {
                h.write_byte(24);
                h.write_byte(u8::from(*variadic));
                h.write_u64(params.len() as u64);
                for &p in params {
                    let ph = self.hash_ty_dag(
                        p, structs, enums, newtypes, interfaces, packages, interner, memo,
                    );
                    h.write_pair(ph);
                }
                let rh = self.hash_ty_dag(
                    *ret, structs, enums, newtypes, interfaces, packages, interner, memo,
                );
                h.write_pair(rh);
            }
            TyKind::Option(inner) => {
                h.write_byte(25);
                let ih = self.hash_ty_dag(
                    *inner, structs, enums, newtypes, interfaces, packages, interner, memo,
                );
                h.write_pair(ih);
            }
            TyKind::Result(ok, err) => {
                h.write_byte(26);
                let oh = self.hash_ty_dag(
                    *ok, structs, enums, newtypes, interfaces, packages, interner, memo,
                );
                let eh = self.hash_ty_dag(
                    *err, structs, enums, newtypes, interfaces, packages, interner, memo,
                );
                h.write_pair(oh);
                h.write_pair(eh);
            }
            TyKind::Tuple(elems) => {
                h.write_byte(27);
                h.write_u64(elems.len() as u64);
                for &e in elems {
                    let eh = self.hash_ty_dag(
                        e, structs, enums, newtypes, interfaces, packages, interner, memo,
                    );
                    h.write_pair(eh);
                }
            }
            TyKind::Param(idx, _) => {
                h.write_byte(28);
                h.write_u64(u64::from(*idx));
            }
            TyKind::Assoc {
                base,
                interface,
                name,
            } => {
                h.write_byte(29);
                let bh = self.hash_ty_dag(
                    *base, structs, enums, newtypes, interfaces, packages, interner, memo,
                );
                h.write_pair(bh);
                let idef = &interfaces[interface.index()];
                write_nominal(&mut h, idef.pkg, idef.name);
                h.write_bytes(interner.resolve(*name).as_bytes());
            }
            TyKind::IntVar(v) => {
                h.write_byte(30);
                h.write_u64(u64::from(*v));
            }
            TyKind::FloatVar(v) => {
                h.write_byte(31);
                h.write_u64(u64::from(*v));
            }
            TyKind::TypeVar(v) => {
                h.write_byte(32);
                h.write_u64(u64::from(*v));
            }
            TyKind::Error => h.write_byte(33),
            TyKind::Newtype(nid, args) => {
                h.write_byte(34);
                let def = &newtypes[nid.index()];
                write_nominal(&mut h, def.pkg, def.name);
                h.write_u64(args.len() as u64);
                for &a in args {
                    let ah = self.hash_ty_dag(
                        a, structs, enums, newtypes, interfaces, packages, interner, memo,
                    );
                    h.write_pair(ah);
                }
            }
            TyKind::Array(elem, len) => {
                h.write_byte(35);
                h.write_u64(*len);
                let eh = self.hash_ty_dag(
                    *elem, structs, enums, newtypes, interfaces, packages, interner, memo,
                );
                h.write_pair(eh);
            }
        }
        let res = h.finish();
        memo.insert(id, res);
        res
    }
}

#[derive(Clone, Copy)]
struct DagHasher128 {
    h1: u64,
    h2: u64,
}

impl DagHasher128 {
    const fn new() -> Self {
        Self {
            h1: 0xcbf2_9ce4_8422_2325,
            h2: 0x9e37_79b9_7f4a_7c15,
        }
    }

    #[inline]
    fn write_byte(&mut self, b: u8) {
        self.h1 ^= u64::from(b);
        self.h1 = self.h1.wrapping_mul(0x0000_0100_0000_01b3);
        self.h2 ^= u64::from(b).wrapping_add(0x51);
        self.h2 = self.h2.wrapping_mul(0xbf58_476d_1ce4_e5b9);
        self.h2 ^= self.h2 >> 31;
    }

    #[inline]
    fn write_u64(&mut self, v: u64) {
        for b in v.to_le_bytes() {
            self.write_byte(b);
        }
    }

    #[inline]
    fn write_bytes(&mut self, bytes: &[u8]) {
        self.write_u64(bytes.len() as u64);
        for &b in bytes {
            self.write_byte(b);
        }
    }

    #[inline]
    fn write_pair(&mut self, (a, b): (u64, u64)) {
        self.write_u64(a);
        self.write_u64(b);
    }

    #[inline]
    const fn finish(self) -> (u64, u64) {
        (self.h1, self.h2)
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use super::*;

    #[test]
    fn mangle_import_path_is_injective_and_identifier_safe() {
        let paths = [
            "a/util",
            "b/util",
            "util",
            "std/strings",
            "user/strings",
            "std/net/http",
            "user/http",
            "http",
            "a_b/c",
            "a/b_c",
            "a_b_c",
            "a/b/c",
            "a//b",
            "a_b",
            "a_Sb",
            "my-pkg/v1.0",
            "my_pkg/v1_0",
            "my-pkg/v1_0",
            "pkg with space/ü",
        ];

        let mut seen = HashSet::new();
        for path in paths {
            let encoded = mangle_import_path(path);
            assert!(
                encoded
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b == b'_'),
                "non-identifier char in `{encoded}` from `{path}`"
            );
            assert!(
                !encoded.contains("__"),
                "encoded path `{encoded}` from `{path}` must not contain `__`"
            );
            assert!(
                !encoded.ends_with('_'),
                "encoded path `{encoded}` from `{path}` must not end with `_`"
            );
            assert!(
                seen.insert(encoded.clone()),
                "collision on `{encoded}` for `{path}`"
            );
        }

        assert_eq!(mangle_import_path("std/strings"), "std_Sstrings");
        assert_eq!(mangle_import_path("std/time"), "std_Stime");
        assert_eq!(mangle_import_path("a_b/c"), "a_Ub_Sc");
        assert_eq!(mangle_import_path("a/b_c"), "a_Sb_Uc");
    }

    #[test]
    fn qualify_link_name_preserves_root_and_disambiguates_non_root() {
        assert_eq!(qualify_link_name(PkgId::ROOT, "", "main"), "main");
        assert_eq!(
            qualify_link_name(PkgId::ROOT, "", "Point__String"),
            "Point__String"
        );
        assert_eq!(
            qualify_link_name(PkgId(1), "std/strings", "Split"),
            "__pkg_std_Sstrings__Split"
        );
        assert_eq!(
            qualify_link_name(PkgId(1), "std/time", "Now"),
            "__pkg_std_Stime__Now"
        );

        // Root `util__Foo` cannot collide with non-root package `util` fn `Foo`
        assert_ne!(
            qualify_link_name(PkgId::ROOT, "", "util__Foo"),
            qualify_link_name(PkgId(1), "util", "Foo")
        );
        // `a/b` struct `C` method `D` cannot collide with `a/b/C` fn `D`
        assert_ne!(
            qualify_link_name(PkgId(1), "a/b", "C__D"),
            qualify_link_name(PkgId(2), "a/b/C", "D")
        );
        // `a/util` vs `b/util`
        assert_ne!(
            qualify_link_name(PkgId(1), "a/util", "Val"),
            qualify_link_name(PkgId(2), "b/util", "Val")
        );
    }

    #[test]
    fn qualify_nominal_and_link_name_escape_reserved_root_prefixes_injectively() {
        // Ordinary root names (including `pkg_*`) stay completely verbatim
        assert_eq!(qualify_nominal_name(PkgId::ROOT, "", "Box"), "Box");
        assert_eq!(
            qualify_nominal_name(PkgId::ROOT, "", "pkg_util__Box"),
            "pkg_util__Box"
        );
        assert_eq!(
            qualify_nominal_name(PkgId::ROOT, "", "pkg_a_Sapi__Show"),
            "pkg_a_Sapi__Show"
        );

        // Non-root names use `__pkg_<encoded>__<name>`, never colliding with `pkg_*` root names
        assert_eq!(
            qualify_nominal_name(PkgId(1), "util", "Box"),
            "__pkg_util__Box"
        );
        assert_eq!(
            qualify_nominal_name(PkgId(1), "a/api", "Show"),
            "__pkg_a_Sapi__Show"
        );
        assert_ne!(
            qualify_nominal_name(PkgId::ROOT, "", "pkg_util__Box"),
            qualify_nominal_name(PkgId(1), "util", "Box")
        );
        assert_ne!(
            qualify_nominal_name(PkgId::ROOT, "", "pkg_a_Sapi__Show"),
            qualify_nominal_name(PkgId(1), "a/api", "Show")
        );

        // Root identifiers literally starting with `__pkg_`, `__impl_`, or `__r_` are
        // injectively escaped with `__r_` and never collide with non-root or each other.
        let candidates = [
            (PkgId::ROOT, "", "pkg_util__Box"),
            (PkgId::ROOT, "", "__pkg_util__Box"),
            (PkgId::ROOT, "", "__r___pkg_util__Box"),
            (PkgId::ROOT, "", "__r___r___pkg_util__Box"),
            (PkgId(1), "util", "Box"),
            (PkgId::ROOT, "", "pkg_a_Sapi__Show"),
            (PkgId::ROOT, "", "__pkg_a_Sapi__Show"),
            (PkgId::ROOT, "", "__r___pkg_a_Sapi__Show"),
            (PkgId(2), "a/api", "Show"),
            (PkgId(3), "_foo", "Bar"),
            (PkgId::ROOT, "", "__pkg__Ufoo__Bar"),
            (PkgId::ROOT, "", "__impl_Area__Square__Area"),
            (PkgId::ROOT, "", "__r___impl_Area__Square__Area"),
            (PkgId::ROOT, "", "__default_Show__Render"),
            (PkgId::ROOT, "", "__r___default_Show__Render"),
        ];
        let mut seen = HashSet::new();
        for (pkg, ip, name) in candidates {
            let mangled = qualify_nominal_name(pkg, ip, name);
            assert_eq!(mangled, qualify_link_name(pkg, ip, name));
            assert!(
                seen.insert(mangled.clone()),
                "collision on `{mangled}` for ({pkg:?}, {ip:?}, {name:?})"
            );
        }
        assert_eq!(
            mangle_root_ident("__default_Show__Render"),
            "__r___default_Show__Render"
        );
        assert_eq!(
            mangle_root_ident("__r___default_Show__Render"),
            "__r___r___default_Show__Render"
        );
    }

    #[test]
    fn qualify_impl_method_link_name_is_injective_and_disjoint_from_other_symbols() {
        assert_eq!(
            qualify_impl_method_link_name(PkgId::ROOT, "", "Area", "Square", "Area"),
            "__impl_Area__Square__Area"
        );

        let impl_cases = [
            (PkgId::ROOT, "", "Show1", "Thing", "Render"),
            (PkgId::ROOT, "", "Show2", "Thing", "Render"),
            (PkgId(1), "a/api", "Show", "Thing", "Render"),
            (PkgId(2), "b/api", "Show", "Thing", "Render"),
            (PkgId::ROOT, "", "pkg_a_Sapi__Show", "Thing", "Render"),
            (PkgId::ROOT, "", "__pkg_a_Sapi__Show", "Thing", "Render"),
            (PkgId::ROOT, "", "pkg_Na_Sapi_NShow", "Thing", "Render"),
            (PkgId(3), "_a/api", "_Show", "Thing", "Render"),
            (PkgId::ROOT, "", "_Show", "Thing", "Render"),
            // Separator boundary attacks (`__` inside user names)
            (PkgId::ROOT, "", "A__B", "D", "C"),
            (PkgId::ROOT, "", "A", "B__D", "C"),
            (PkgId::ROOT, "", "A", "D", "B__C"),
            (PkgId::ROOT, "", "A__D", "B", "C"),
        ];

        let mut seen = HashSet::new();
        for (ipkg, ipath, iname, target, method) in impl_cases {
            let sym = qualify_impl_method_link_name(ipkg, ipath, iname, target, method);
            assert!(
                sym.starts_with("__impl_"),
                "impl symbol `{sym}` must start with `__impl_`"
            );
            assert!(
                seen.insert(sym.clone()),
                "collision on impl symbol `{sym}` for ({ipkg:?}, {ipath:?}, {iname:?}, {target:?}, {method:?})"
            );
            // Must never collide with a root top-level function literally named `sym`
            assert_ne!(
                qualify_link_name(PkgId::ROOT, "", &sym),
                sym,
                "root top-level function collided with impl symbol `{sym}`"
            );
            // Must never collide with an inherent method `target__method`
            assert_ne!(
                qualify_link_name(PkgId::ROOT, "", &format!("{target}__{method}")),
                sym
            );
        }
    }

    #[test]
    fn qualify_default_method_link_name_is_injective_and_disjoint_from_other_symbols() {
        assert_eq!(
            qualify_default_method_link_name(PkgId::ROOT, "", "Show", "Render"),
            "__default_Show__Render"
        );
        assert_eq!(
            qualify_default_method_link_name(PkgId(1), "a/api", "Show", "Render"),
            "__default_pkg_Na_Sapi_NShow__Render"
        );

        let default_cases = [
            (PkgId::ROOT, "", "Show", "Render"),
            (PkgId::ROOT, "", "A__B", "C"),
            (PkgId::ROOT, "", "A", "B__C"),
            (PkgId::ROOT, "", "A_", "B"),
            (PkgId::ROOT, "", "A", "_B"),
            (PkgId::ROOT, "", "", "_B"),
            (PkgId::ROOT, "", "_", "B"),
            (PkgId::ROOT, "", "pkg_Na_Sapi_NShow", "Render"),
            (PkgId(1), "a/api", "Show", "Render"),
            (PkgId(2), "b/api", "Show", "Render"),
            (PkgId(1), "a/api", "A__B", "C"),
            (PkgId(1), "a/api", "A", "B__C"),
            (PkgId(3), "_a/api", "_Show", "_Render"),
        ];

        let mut seen = HashSet::new();
        for (ipkg, ipath, iname, method) in default_cases {
            let sym = qualify_default_method_link_name(ipkg, ipath, iname, method);
            assert!(
                sym.starts_with("__default_"),
                "default method symbol `{sym}` must start with `__default_`"
            );
            assert!(
                seen.insert(sym.clone()),
                "collision on default method symbol `{sym}` for ({ipkg:?}, {ipath:?}, {iname:?}, {method:?})"
            );
            // Disjoint from root functions literally named `sym`
            assert_ne!(qualify_link_name(PkgId::ROOT, "", &sym), sym);
            // Disjoint from non-root symbols and overridden interface impl methods
            assert!(!sym.starts_with("__pkg_"));
            assert!(!sym.starts_with("__impl_"));
            assert_ne!(
                qualify_impl_method_link_name(ipkg, ipath, iname, "Thing", method),
                sym
            );
        }
    }

    #[test]
    fn dag_display_mangle_and_layout_are_bounded_and_linear() {
        use std::time::Instant;

        let mut interner = Interner::new();
        let mut types = TypeArena::new();

        let t_sym = interner.intern("T");
        let structs = vec![
            StructDef {
                id: StructId(0),
                pkg: PkgId(1),
                decl: DeclId(0),
                name: t_sym,
                name_span: Span::DUMMY,
                type_params: Vec::new(),
                fields: Vec::new(),
            },
            StructDef {
                id: StructId(1),
                pkg: PkgId(2),
                decl: DeclId(1),
                name: t_sym,
                name_span: Span::DUMMY,
                type_params: Vec::new(),
                fields: Vec::new(),
            },
        ];
        let enums: Vec<EnumDef> = Vec::new();
        let interfaces: Vec<InterfaceDef> = Vec::new();
        let packages = vec![
            mink_ast::PackageUnit {
                id: PkgId::ROOT,
                import_path: String::new(),
                name: None,
                name_span: Span::DUMMY,
                imports: Vec::new(),
                decls: Vec::new(),
            },
            mink_ast::PackageUnit {
                id: PkgId(1),
                import_path: "a/api".to_owned(),
                name: None,
                name_span: Span::DUMMY,
                imports: Vec::new(),
                decls: Vec::new(),
            },
            mink_ast::PackageUnit {
                id: PkgId(2),
                import_path: "b/api".to_owned(),
                name: None,
                name_span: Span::DUMMY,
                imports: Vec::new(),
                decls: Vec::new(),
            },
        ];

        let a_t = types.struct_ty(StructId(0), Vec::new());
        let b_t = types.struct_ty(StructId(1), Vec::new());
        let mut fan_int = TyId::INT;
        let mut fan_bool = TyId::BOOL;
        let mut fan_a = a_t;
        let mut fan_b = b_t;
        for _ in 0..10 {
            fan_int = types.func_ty(vec![fan_int; 10], fan_int);
            fan_bool = types.func_ty(vec![fan_bool; 10], fan_bool);
            fan_a = types.func_ty(vec![fan_a; 10], fan_a);
            fan_b = types.func_ty(vec![fan_b; 10], fan_b);
        }

        let ptr_int = types.ptr(TyId::INT);
        let mut dup25 = TyId::INT;
        let mut dup29_ptr = ptr_int;
        for _ in 0..25 {
            dup25 = types.tuple(vec![dup25, dup25]);
        }
        let mut dup29 = dup25;
        for _ in 0..4 {
            dup29 = types.tuple(vec![dup29, dup29]);
        }
        for _ in 0..29 {
            dup29_ptr = types.tuple(vec![dup29_ptr, dup29_ptr]);
        }

        let start = Instant::now();
        let newtypes: Vec<NewtypeDef> = Vec::new();
        let disp = types.display(fan_int, &structs, &enums, &newtypes, &interfaces, &interner);
        assert!(disp.ends_with("..."), "expected truncated display: {disp}");
        assert!(
            disp.len() <= 2150,
            "display exceeded budget: {} bytes",
            disp.len()
        );

        let m_int = types.mangle(
            fan_int,
            &structs,
            &enums,
            &newtypes,
            &interfaces,
            &packages,
            &interner,
        );
        let m_int_again = types.mangle(
            fan_int,
            &structs,
            &enums,
            &newtypes,
            &interfaces,
            &packages,
            &interner,
        );
        let m_bool = types.mangle(
            fan_bool,
            &structs,
            &enums,
            &newtypes,
            &interfaces,
            &packages,
            &interner,
        );
        let m_a = types.mangle(
            fan_a,
            &structs,
            &enums,
            &newtypes,
            &interfaces,
            &packages,
            &interner,
        );
        let m_b = types.mangle(
            fan_b,
            &structs,
            &enums,
            &newtypes,
            &interfaces,
            &packages,
            &interner,
        );
        assert_eq!(m_int, m_int_again);
        assert!(m_int.starts_with("dag_") && m_int.len() == 37);
        assert!(
            m_int
                .bytes()
                .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_')
        );
        assert_ne!(m_int, m_bool);
        assert_ne!(m_a, m_b);

        let l25 = layout_of(dup25, &mut types, &structs, &enums, &newtypes, &[]);
        assert_eq!(l25.size, 8 * (1 << 25));
        assert_eq!(l25.align, 8);
        assert!(!l25.size_overflowed);
        assert!(!l25.gc_bitmap_truncated);

        let l29 = layout_of(dup29, &mut types, &structs, &enums, &newtypes, &[]);
        assert_eq!(l29.size, !7u32);
        assert_eq!(l29.align, 8);
        assert!(l29.size_overflowed);
        assert!(!l29.gc_bitmap_truncated);

        let l29_ptr = layout_of(dup29_ptr, &mut types, &structs, &enums, &newtypes, &[]);
        assert_eq!(l29_ptr.size, !7u32);
        assert_eq!(l29_ptr.ptr_bitmap, u64::MAX);
        assert_eq!(l29_ptr.ext_ptr_bitmap.len(), MAX_EXT_BITMAP_WORDS);
        assert!(l29_ptr.size_overflowed);
        assert!(l29_ptr.gc_bitmap_truncated);

        let elapsed = start.elapsed();
        assert!(
            elapsed.as_millis() < 250,
            "DAG display/mangle/layout should be instant, took {elapsed:?}"
        );
    }

    #[test]
    fn struct_field_types_checked_and_variant_payloads_checked_propagate_overflow() {
        let mut interner = Interner::new();
        let mut types = TypeArena::new();
        let iface_id = InterfaceId(0);
        let out_sym = interner.intern("Out");
        let t_sym = interner.intern("T");
        let f_sym = interner.intern("F");
        let tag_sym = interner.intern("Tag");
        let val_sym = interner.intern("Val");
        let empty_sym = interner.intern("Empty");
        let leaf_sym = interner.intern("Leaf");
        let w_sym = interner.intern("W");
        let holder_sym = interner.intern("Holder");
        let box_enum_sym = interner.intern("BoxEnum");

        let param_t = types.param(0, t_sym);
        let t_out = types.assoc(param_t, iface_id, out_sym);
        let leaf_ty = types.struct_ty(StructId(0), Vec::new());
        let w_param_ty = types.struct_ty(StructId(1), vec![param_t]);

        let structs = vec![
            StructDef {
                id: StructId(0),
                pkg: PkgId::ROOT,
                decl: DeclId(0),
                name: leaf_sym,
                name_span: Span::DUMMY,
                type_params: Vec::new(),
                fields: Vec::new(),
            },
            StructDef {
                id: StructId(1),
                pkg: PkgId::ROOT,
                decl: DeclId(1),
                name: w_sym,
                name_span: Span::DUMMY,
                type_params: vec![TypeParamDef {
                    index: 0,
                    name: t_sym,
                    span: Span::DUMMY,
                    bounds: vec![iface_id],
                }],
                fields: Vec::new(),
            },
            StructDef {
                id: StructId(2),
                pkg: PkgId::ROOT,
                decl: DeclId(2),
                name: holder_sym,
                name_span: Span::DUMMY,
                type_params: vec![TypeParamDef {
                    index: 0,
                    name: t_sym,
                    span: Span::DUMMY,
                    bounds: vec![iface_id],
                }],
                fields: vec![
                    FieldDef {
                        name: f_sym,
                        name_span: Span::DUMMY,
                        ty: t_out,
                    },
                    FieldDef {
                        name: tag_sym,
                        name_span: Span::DUMMY,
                        ty: TyId::INT,
                    },
                ],
            },
        ];

        let enums = vec![EnumDef {
            id: EnumId(0),
            pkg: PkgId::ROOT,
            decl: DeclId(3),
            name: box_enum_sym,
            name_span: Span::DUMMY,
            type_params: vec![TypeParamDef {
                index: 0,
                name: t_sym,
                span: Span::DUMMY,
                bounds: vec![iface_id],
            }],
            variants: vec![
                VariantDef {
                    name: val_sym,
                    name_span: Span::DUMMY,
                    fields: vec![t_out, TyId::INT],
                },
                VariantDef {
                    name: empty_sym,
                    name_span: Span::DUMMY,
                    fields: Vec::new(),
                },
            ],
        }];

        let impls = vec![
            InterfaceImpl {
                id: ImplId(0),
                pkg: PkgId::ROOT,
                decl: DeclId(4),
                interface: iface_id,
                type_params: Vec::new(),
                target_ty: leaf_ty,
                assoc_types: HashMap::from([(out_sym, TyId::STRING)]),
                method_funcs: Vec::new(),
                method_is_default: Vec::new(),
                target_span: Span::DUMMY,
            },
            InterfaceImpl {
                id: ImplId(1),
                pkg: PkgId::ROOT,
                decl: DeclId(5),
                interface: iface_id,
                type_params: vec![TypeParamDef {
                    index: 0,
                    name: t_sym,
                    span: Span::DUMMY,
                    bounds: vec![iface_id],
                }],
                target_ty: w_param_ty,
                assoc_types: HashMap::from([(out_sym, t_out)]),
                method_funcs: Vec::new(),
                method_is_default: Vec::new(),
                target_span: Span::DUMMY,
            },
        ];

        let mut deep_w = leaf_ty;
        for _ in 0..75 {
            deep_w = types.struct_ty(StructId(1), vec![deep_w]);
        }

        let holder_leaf = types.struct_ty(StructId(2), vec![leaf_ty]);
        let holder_deep = types.struct_ty(StructId(2), vec![deep_w]);
        assert_eq!(
            types.struct_field_types_checked(holder_leaf, &structs, &impls),
            Some((vec![TyId::STRING, TyId::INT], false))
        );
        assert_eq!(
            types.struct_field_types_checked(holder_deep, &structs, &impls),
            Some((vec![TyId::ERROR, TyId::INT], true))
        );

        let enum_leaf = types.enum_ty(EnumId(0), vec![leaf_ty]);
        let enum_deep = types.enum_ty(EnumId(0), vec![deep_w]);
        assert_eq!(
            types.variant_payloads_checked(enum_leaf, &enums, &impls),
            Some((vec![vec![TyId::STRING, TyId::INT], vec![]], false))
        );
        assert_eq!(
            types.variant_payloads_checked(enum_deep, &enums, &impls),
            Some((vec![vec![TyId::ERROR, TyId::INT], vec![]], true))
        );
    }

    #[test]
    fn array_and_extended_gc_bitmap_layouts() {
        let mut interner = Interner::new();
        let mut types = TypeArena::new();

        // [100]string: 100 * 16B = 1600B (200 words).
        // Each string has pointer at word 0 (even words 0, 2, 4, ..., 198):
        // word 0..64:    0x5555_5555_5555_5555
        // word 64..128:  0x5555_5555_5555_5555
        // word 128..192: 0x5555_5555_5555_5555
        // word 192..200: 0x55
        let arr100_str = types.array_ty(TyId::STRING, 100);
        let l_arr100 = layout_of(arr100_str, &mut types, &[], &[], &[], &[]);
        assert_eq!(l_arr100.size, 1600);
        assert_eq!(l_arr100.align, 8);
        assert!(l_arr100.field_offsets.is_empty());
        assert!(l_arr100.has_pointers());
        assert!(l_arr100.has_ext_bitmap());
        assert_eq!(l_arr100.ptr_bitmap, 0x5555_5555_5555_5555);
        assert_eq!(
            l_arr100.ext_ptr_bitmap,
            vec![0x5555_5555_5555_5555, 0x5555_5555_5555_5555, 0x55]
        );

        // struct { Pad [64]int; S string }: ptr_bitmap == 0, ext_ptr_bitmap == [1]
        let pad_arr = types.array_ty(TyId::INT, 64);
        let pad_sym = interner.intern("Pad");
        let s_sym = interner.intern("S");
        let big_sym = interner.intern("BigTail");
        let structs = vec![StructDef {
            id: StructId(0),
            pkg: PkgId::ROOT,
            decl: DeclId(0),
            name: big_sym,
            name_span: Span::DUMMY,
            type_params: Vec::new(),
            fields: vec![
                FieldDef {
                    name: pad_sym,
                    name_span: Span::DUMMY,
                    ty: pad_arr,
                },
                FieldDef {
                    name: s_sym,
                    name_span: Span::DUMMY,
                    ty: TyId::STRING,
                },
            ],
        }];
        let big_ty = types.struct_ty(StructId(0), Vec::new());
        let l_big = layout_of(big_ty, &mut types, &structs, &[], &[], &[]);
        assert_eq!(l_big.size, 528);
        assert_eq!(l_big.align, 8);
        assert_eq!(l_big.field_offsets, vec![0, 512]);
        assert_eq!(l_big.ptr_bitmap, 0);
        assert_eq!(l_big.ext_ptr_bitmap, vec![1]);
        assert!(l_big.has_pointers());
        assert!(l_big.has_ext_bitmap());

        // Option[[100]string]: tag @ 0 (4B), payload @ 8 (word_shift = 1)
        let opt_arr100 = types.option_ty(arr100_str);
        let el = enum_layout_of(opt_arr100, &mut types, &structs, &[], &[], &[]);
        assert_eq!(el.payload_offset, 8);
        assert_eq!(el.size, 1608);
        assert_eq!(el.ptr_bitmap, 0xAAAA_AAAA_AAAA_AAAA);
        assert_eq!(
            el.ext_ptr_bitmap,
            vec![0xAAAA_AAAA_AAAA_AAAA, 0xAAAA_AAAA_AAAA_AAAA, 0xAA]
        );
        let l_opt = layout_of(opt_arr100, &mut types, &structs, &[], &[], &[]);
        assert_eq!(l_opt.ptr_bitmap, el.ptr_bitmap);
        assert_eq!(l_opt.ext_ptr_bitmap, el.ext_ptr_bitmap);

        // Zero-length [0]string and ZST [100]()
        let arr0_str = types.array_ty(TyId::STRING, 0);
        let l0 = layout_of(arr0_str, &mut types, &[], &[], &[], &[]);
        assert_eq!(l0.size, 0);
        assert_eq!(l0.align, 8);
        assert!(!l0.has_pointers());
        assert!(!l0.has_ext_bitmap());

        let arr100_unit = types.array_ty(TyId::UNIT, 100);
        let lu = layout_of(arr100_unit, &mut types, &[], &[], &[], &[]);
        assert_eq!(lu.size, 0);
        assert_eq!(lu.align, 1);
        assert!(!lu.has_pointers());
    }

    #[test]
    fn newtype_layout_mangling_peeling_and_cycles() {
        let mut interner = Interner::new();
        let mut types = TypeArena::new();

        let uid_sym = interner.intern("UserId");
        let myptr_sym = interner.intern("MyPtr");
        let cyc_sym = interner.intern("Cyc");

        let ptr_int = types.ptr(TyId::INT);
        let cyc_ty = types.newtype_ty(NewtypeId(2), Vec::new());
        let cyc_arr = types.array_ty(cyc_ty, 0);
        let newtypes = vec![
            NewtypeDef {
                id: NewtypeId(0),
                pkg: PkgId::ROOT,
                decl: DeclId(0),
                name: uid_sym,
                name_span: Span::DUMMY,
                type_params: Vec::new(),
                underlying: TyId::INT,
                underlying_span: Span::DUMMY,
            },
            NewtypeDef {
                id: NewtypeId(1),
                pkg: PkgId::ROOT,
                decl: DeclId(1),
                name: myptr_sym,
                name_span: Span::DUMMY,
                type_params: Vec::new(),
                underlying: ptr_int,
                underlying_span: Span::DUMMY,
            },
            NewtypeDef {
                id: NewtypeId(2),
                pkg: PkgId::ROOT,
                decl: DeclId(2),
                name: cyc_sym,
                name_span: Span::DUMMY,
                type_params: Vec::new(),
                underlying: cyc_arr,
                underlying_span: Span::DUMMY,
            },
        ];

        let uid_ty = types.newtype_ty(NewtypeId(0), Vec::new());
        let myptr_ty = types.newtype_ty(NewtypeId(1), Vec::new());
        let l_uid = layout_of(uid_ty, &mut types, &[], &[], &newtypes, &[]);
        assert_eq!(l_uid.size, 8);
        assert_eq!(l_uid.align, 8);
        assert!(!l_uid.has_pointers());

        let l_myptr = layout_of(myptr_ty, &mut types, &[], &[], &newtypes, &[]);
        assert_eq!(l_myptr.size, 8);
        assert_eq!(l_myptr.ptr_bitmap, 1);

        // Precompute peels and verify `is_ptr` does NOT peel Newtype!
        types.precompute_newtype_peels(&newtypes, &[]);
        assert_eq!(types.peel_newtype(uid_ty), TyId::INT);
        assert_eq!(types.peel_newtype(myptr_ty), ptr_int);
        assert!(!types.is_ptr(myptr_ty));
        assert!(types.is_ptr(ptr_int));

        let packages = vec![mink_ast::PackageUnit {
            id: PkgId::ROOT,
            import_path: String::new(),
            name: None,
            name_span: Span::DUMMY,
            imports: Vec::new(),
            decls: Vec::new(),
        }];
        let arr3 = types.array_ty(TyId::INT, 3);
        let arr2_3 = types.array_ty(arr3, 2);
        let arr23 = types.array_ty(TyId::INT, 23);
        assert_eq!(
            types.mangle(uid_ty, &[], &[], &newtypes, &[], &packages, &interner),
            "UserId"
        );
        assert_eq!(
            types.mangle(arr2_3, &[], &[], &newtypes, &[], &packages, &interner),
            "arr_2_arr_3_int"
        );
        assert_eq!(
            types.mangle(arr23, &[], &[], &newtypes, &[], &packages, &interner),
            "arr_23_int"
        );

        let mut diags = mink_diagnostics::DiagnosticBag::new();
        check_type_cycles(&types, &[], &[], &newtypes, &interner, &mut diags);
        assert!(diags.has_errors());
        assert_eq!(
            diags.iter().next().and_then(|d| d.code.as_deref()),
            Some("E0401")
        );
    }

    #[test]
    fn composite_layout_gc_truncation_and_size_overflow_flags() {
        let mut interner = Interner::new();
        let mut types = TypeArena::new();

        let pad_8500k = types.array_ty(TyId::U8, 8_500_000);
        let pad_10m = types.array_ty(TyId::U8, 10_000_000);
        let arr_524320_str = types.array_ty(TyId::STRING, 524_320);
        let arr_524321_str = types.array_ty(TyId::STRING, 524_321);
        let ptr_int = types.ptr(TyId::INT);
        let arr_1048640_ptr = types.array_ty(ptr_int, 1_048_640);
        let arr_1048641_ptr = types.array_ty(ptr_int, 1_048_641);
        let arr_268435455_int = types.array_ty(TyId::INT, 268_435_455);
        let arr_200m_int = types.array_ty(TyId::INT, 200_000_000);

        let s_sym = interner.intern("S");
        let pad_sym = interner.intern("Pad");
        let bigpad_sym = interner.intern("BigPad");
        let frontptr_sym = interner.intern("FrontPtr");
        let overlap_sym = interner.intern("Overlap");
        let bigenum_sym = interner.intern("BigEnum");
        let a_sym = interner.intern("A");
        let b_sym = interner.intern("B");
        let c_sym = interner.intern("C");
        let d_sym = interner.intern("D");
        let e_sym = interner.intern("E");

        let structs = vec![
            // BigPad { Pad [8500000]u8; S string } -> collapses has_pointers() to false, MUST set gc_bitmap_truncated!
            StructDef {
                id: StructId(0),
                pkg: PkgId::ROOT,
                decl: DeclId(0),
                name: bigpad_sym,
                name_span: Span::DUMMY,
                type_params: Vec::new(),
                fields: vec![
                    FieldDef {
                        name: pad_sym,
                        name_span: Span::DUMMY,
                        ty: pad_8500k,
                    },
                    FieldDef {
                        name: s_sym,
                        name_span: Span::DUMMY,
                        ty: TyId::STRING,
                    },
                ],
            },
            // FrontPtr { S string; Pad [10000000]u8 } -> pointer at byte 0 < 8 MiB, VALID!
            StructDef {
                id: StructId(1),
                pkg: PkgId::ROOT,
                decl: DeclId(1),
                name: frontptr_sym,
                name_span: Span::DUMMY,
                type_params: Vec::new(),
                fields: vec![
                    FieldDef {
                        name: s_sym,
                        name_span: Span::DUMMY,
                        ty: TyId::STRING,
                    },
                    FieldDef {
                        name: pad_sym,
                        name_span: Span::DUMMY,
                        ty: pad_10m,
                    },
                ],
            },
            // Overlap { A [200000000]int; B [200000000]int; C [200000000]int; D int; E int } -> size_overflowed!
            StructDef {
                id: StructId(2),
                pkg: PkgId::ROOT,
                decl: DeclId(2),
                name: overlap_sym,
                name_span: Span::DUMMY,
                type_params: Vec::new(),
                fields: vec![
                    FieldDef {
                        name: a_sym,
                        name_span: Span::DUMMY,
                        ty: arr_200m_int,
                    },
                    FieldDef {
                        name: b_sym,
                        name_span: Span::DUMMY,
                        ty: arr_200m_int,
                    },
                    FieldDef {
                        name: c_sym,
                        name_span: Span::DUMMY,
                        ty: arr_200m_int,
                    },
                    FieldDef {
                        name: d_sym,
                        name_span: Span::DUMMY,
                        ty: TyId::INT,
                    },
                    FieldDef {
                        name: e_sym,
                        name_span: Span::DUMMY,
                        ty: TyId::INT,
                    },
                ],
            },
        ];

        let enums = vec![EnumDef {
            id: EnumId(0),
            pkg: PkgId::ROOT,
            decl: DeclId(3),
            name: bigenum_sym,
            name_span: Span::DUMMY,
            type_params: Vec::new(),
            variants: vec![
                VariantDef {
                    name: a_sym,
                    name_span: Span::DUMMY,
                    fields: Vec::new(),
                },
                VariantDef {
                    name: b_sym,
                    name_span: Span::DUMMY,
                    fields: vec![pad_8500k, TyId::STRING],
                },
            ],
        }];

        let bigpad_ty = types.struct_ty(StructId(0), Vec::new());
        let frontptr_ty = types.struct_ty(StructId(1), Vec::new());
        let overlap_ty = types.struct_ty(StructId(2), Vec::new());
        let bigenum_ty = types.enum_ty(EnumId(0), Vec::new());
        let arr2_bigpad = types.array_ty(bigpad_ty, 2);
        let arr1_frontptr = types.array_ty(frontptr_ty, 1);
        let arr2_frontptr = types.array_ty(frontptr_ty, 2);
        let opt_524320_str = types.option_ty(arr_524320_str);
        let opt_1048640_ptr = types.option_ty(arr_1048640_ptr);
        let tup_shifted = types.tuple(vec![TyId::STRING, arr_524320_str]);

        let mut cache = LayoutCache::new();

        // Negative cases (must flag gc_bitmap_truncated or size_overflowed)
        let l_bigpad = layout_of_cached(
            bigpad_ty,
            &mut types,
            &structs,
            &enums,
            &[],
            &[],
            &mut cache,
        );
        assert!(!l_bigpad.has_pointers());
        assert!(!l_bigpad.size_overflowed);
        assert!(l_bigpad.gc_bitmap_truncated);

        let l_arr2_bigpad = layout_of_cached(
            arr2_bigpad,
            &mut types,
            &structs,
            &enums,
            &[],
            &[],
            &mut cache,
        );
        assert!(!l_arr2_bigpad.size_overflowed);
        assert!(l_arr2_bigpad.gc_bitmap_truncated);

        let l_arr2_front = layout_of_cached(
            arr2_frontptr,
            &mut types,
            &structs,
            &enums,
            &[],
            &[],
            &mut cache,
        );
        assert!(!l_arr2_front.size_overflowed);
        assert!(l_arr2_front.gc_bitmap_truncated);

        let l_bigenum = layout_of_cached(
            bigenum_ty,
            &mut types,
            &structs,
            &enums,
            &[],
            &[],
            &mut cache,
        );
        assert!(!l_bigenum.size_overflowed);
        assert!(l_bigenum.gc_bitmap_truncated);

        let l_overlap = layout_of_cached(
            overlap_ty,
            &mut types,
            &structs,
            &enums,
            &[],
            &[],
            &mut cache,
        );
        assert!(l_overlap.size_overflowed);
        assert!(!l_overlap.gc_bitmap_truncated);

        let l_tup_shifted = layout_of_cached(
            tup_shifted,
            &mut types,
            &structs,
            &enums,
            &[],
            &[],
            &mut cache,
        );
        assert!(!l_tup_shifted.size_overflowed);
        assert!(l_tup_shifted.gc_bitmap_truncated);

        let l_524321_str = layout_of_cached(
            arr_524321_str,
            &mut types,
            &structs,
            &enums,
            &[],
            &[],
            &mut cache,
        );
        assert!(l_524321_str.gc_bitmap_truncated);

        let l_1048641_ptr = layout_of_cached(
            arr_1048641_ptr,
            &mut types,
            &structs,
            &enums,
            &[],
            &[],
            &mut cache,
        );
        assert!(l_1048641_ptr.gc_bitmap_truncated);

        let l_opt_1048640_ptr = layout_of_cached(
            opt_1048640_ptr,
            &mut types,
            &structs,
            &enums,
            &[],
            &[],
            &mut cache,
        );
        assert!(l_opt_1048640_ptr.gc_bitmap_truncated);

        // Positive boundary controls (MUST remain valid)
        for (label, ty) in [
            ("FrontPtr", frontptr_ty),
            ("[1]FrontPtr", arr1_frontptr),
            ("Option[[524320]string]", opt_524320_str),
            ("[524320]string", arr_524320_str),
            ("[1048640]*int", arr_1048640_ptr),
            ("[10000000]u8", pad_10m),
            ("[268435455]int", arr_268435455_int),
        ] {
            let l = layout_of_cached(ty, &mut types, &structs, &enums, &[], &[], &mut cache);
            assert!(
                !l.size_overflowed && !l.gc_bitmap_truncated,
                "positive control `{label}` must stay valid: size={} overflow={} trunc={}",
                l.size,
                l.size_overflowed,
                l.gc_bitmap_truncated
            );
        }
    }

    #[test]
    fn iterative_deep_layouts_and_deep_newtype_chains() {
        let mut types = TypeArena::new();
        let mut interner = Interner::new();

        // 1. 128-hop non-generic newtype chain over `int` must peel cleanly (no off-by-one at 64).
        let mut newtypes = Vec::new();
        let mut cur_ty = TyId::INT;
        for i in 0..128u32 {
            let nid = NewtypeId(i);
            let name = interner.intern(&format!("N{i}"));
            newtypes.push(NewtypeDef {
                id: nid,
                pkg: PkgId::ROOT,
                decl: mink_ast::DeclId(i),
                name,
                name_span: Span::DUMMY,
                type_params: Vec::new(),
                underlying: cur_ty,
                underlying_span: Span::DUMMY,
            });
            cur_ty = types.newtype_ty(nid, Vec::new());
        }
        let (peeled, ov) = types.peel_newtypes_checked(cur_ty, &newtypes, &[]);
        assert!(!ov, "128-hop finite newtype chain must not overflow");
        assert_eq!(peeled, TyId::INT);
        let l_n127 = layout_of(cur_ty, &mut types, &[], &[], &newtypes, &[]);
        assert_eq!(l_n127.size, 8);
        assert_eq!(l_n127.align, 8);
        assert!(!l_n127.layout_aborted);

        // 2. 300-deep non-cyclic `[1][1]...[1]string` must compute exact 16-byte layout iteratively.
        let mut deep_arr = TyId::STRING;
        for _ in 0..300 {
            deep_arr = types.array_ty(deep_arr, 1);
        }
        let l_arr = layout_of(deep_arr, &mut types, &[], &[], &newtypes, &[]);
        assert_eq!(l_arr.size, 16);
        assert_eq!(l_arr.align, 8);
        assert!(l_arr.has_pointers());
        assert!(!l_arr.layout_aborted && !l_arr.size_overflowed && !l_arr.gc_bitmap_truncated);

        // 3. 300-deep non-cyclic struct chain (`S0 { X int }`, `S1 { A S0 }`, ..., `S299 { A S298 }`).
        let mut structs = Vec::new();
        let f_sym = interner.intern("A");
        let mut prev_s = TyId::INT;
        for i in 0..300u32 {
            let sid = StructId(i);
            let name = interner.intern(&format!("S{i}"));
            structs.push(StructDef {
                id: sid,
                pkg: PkgId::ROOT,
                decl: mink_ast::DeclId(i),
                name,
                name_span: Span::DUMMY,
                type_params: Vec::new(),
                fields: vec![FieldDef {
                    name: f_sym,
                    name_span: Span::DUMMY,
                    ty: prev_s,
                }],
            });
            prev_s = types.struct_ty(sid, Vec::new());
        }
        let l_s299 = layout_of(prev_s, &mut types, &structs, &[], &newtypes, &[]);
        assert_eq!(l_s299.size, 8);
        assert_eq!(l_s299.align, 8);
        assert_eq!(l_s299.field_offsets, vec![0]);
        assert!(!l_s299.layout_aborted);

        // 4. Polymorphic recursion `type PolyBad[T] struct { Next PolyBad[Option[T]] }` must set
        //    `layout_aborted == true` (never silently returning an unflagged 0-byte layout).
        let t_sym = interner.intern("T");
        let t_param = types.param(0, t_sym);
        let opt_t = types.option_ty(t_param);
        let bad_sid = StructId(structs.len() as u32);
        let poly_next = types.struct_ty(bad_sid, vec![opt_t]);
        structs.push(StructDef {
            id: bad_sid,
            pkg: PkgId::ROOT,
            decl: mink_ast::DeclId(999),
            name: interner.intern("PolyBad"),
            name_span: Span::DUMMY,
            type_params: vec![TypeParamDef {
                index: 0,
                name: t_sym,
                span: Span::DUMMY,
                bounds: Vec::new(),
            }],
            fields: vec![FieldDef {
                name: interner.intern("Next"),
                name_span: Span::DUMMY,
                ty: poly_next,
            }],
        });
        let poly_bad_int = types.struct_ty(bad_sid, vec![TyId::INT]);
        let l_bad = layout_of(poly_bad_int, &mut types, &structs, &[], &newtypes, &[]);
        assert!(
            l_bad.layout_aborted,
            "polymorphic recursion must set layout_aborted=true"
        );
        assert!(
            !l_bad.assoc_overflowed,
            "pure polymorphic recursion must not set assoc_overflowed"
        );

        // 5. Concrete `TyKind::Assoc` defense-in-depth: resolves if impl exists, aborts if missing.
        let iface_id = InterfaceId(0);
        let item_sym = interner.intern("Item");
        let assoc_ok = types.assoc(TyId::INT, iface_id, item_sym);
        let assoc_missing = types.assoc(TyId::BOOL, iface_id, item_sym);
        let mut assoc_map = HashMap::new();
        assoc_map.insert(item_sym, TyId::STRING);
        let impls = vec![InterfaceImpl {
            id: ImplId(0),
            pkg: PkgId::ROOT,
            decl: mink_ast::DeclId(1000),
            interface: iface_id,
            type_params: Vec::new(),
            target_ty: TyId::INT,
            target_span: Span::DUMMY,
            assoc_types: assoc_map,
            method_funcs: Vec::new(),
            method_is_default: Vec::new(),
        }];
        let l_assoc_ok = layout_of(assoc_ok, &mut types, &structs, &[], &newtypes, &impls);
        assert_eq!(l_assoc_ok.size, 16);
        assert_eq!(l_assoc_ok.align, 8);
        assert!(l_assoc_ok.has_pointers());
        assert!(!l_assoc_ok.layout_aborted);

        let l_assoc_miss = layout_of(assoc_missing, &mut types, &structs, &[], &newtypes, &impls);
        assert!(
            l_assoc_miss.layout_aborted,
            "unresolved concrete TyKind::Assoc must mark layout_aborted=true"
        );
    }

    #[test]
    fn fix_i_precompute_newtype_peels_cache_determinism_and_generic_newtypes() {
        let mut types = TypeArena::new();
        let mut interner = Interner::new();
        let t_sym = interner.intern("T");
        let t_param = types.param(0, t_sym);
        let v_sym = interner.intern("V");

        // 1. Growing polymorphic-recursive generic newtype `type Loop[T] Loop[Box[T]]`:
        //    `precompute_newtype_peels` MUST terminate strictly in O(initial_len) without OOM.
        let box_sid = StructId(0);
        let structs_loop = vec![StructDef {
            id: box_sid,
            pkg: PkgId::ROOT,
            decl: mink_ast::DeclId(0),
            name: interner.intern("Box"),
            name_span: Span::DUMMY,
            type_params: vec![TypeParamDef {
                index: 0,
                name: t_sym,
                span: Span::DUMMY,
                bounds: Vec::new(),
            }],
            fields: vec![FieldDef {
                name: v_sym,
                name_span: Span::DUMMY,
                ty: t_param,
            }],
        }];
        let box_t = types.struct_ty(box_sid, vec![t_param]);
        let loop_nid = NewtypeId(0);
        let loop_box_t = types.newtype_ty(loop_nid, vec![box_t]);
        let newtypes_loop = vec![NewtypeDef {
            id: loop_nid,
            pkg: PkgId::ROOT,
            decl: mink_ast::DeclId(1),
            name: interner.intern("Loop"),
            name_span: Span::DUMMY,
            type_params: vec![TypeParamDef {
                index: 0,
                name: t_sym,
                span: Span::DUMMY,
                bounds: Vec::new(),
            }],
            underlying: loop_box_t,
            underlying_span: Span::DUMMY,
        }];
        let loop_int = types.newtype_ty(loop_nid, vec![TyId::INT]);
        let before = types.len();
        types.precompute_newtype_peels(&newtypes_loop, &[]);
        assert_eq!(types.peel_newtype(loop_box_t), TyId::ERROR);
        assert_eq!(types.peel_newtype(loop_int), TyId::ERROR);
        assert!(
            types.len() < before + 2048,
            "precompute_newtype_peels must bound arena growth, grew from {before} to {}",
            types.len()
        );
        let l_loop = layout_of(
            loop_int,
            &mut types,
            &structs_loop,
            &[],
            &newtypes_loop,
            &[],
        );
        assert!(l_loop.layout_aborted && !l_loop.assoc_overflowed);

        // 2. Acyclic generic newtype `Wrap^80[int]` and `N0..N65` alternating `NWrap[T]`:
        //    must peel cleanly with zero E0403 abort and exact 8-byte layout.
        let mut types2 = TypeArena::new();
        let t_param2 = types2.param(0, t_sym);
        let wrap_nid = NewtypeId(0);
        let mut newtypes2 = vec![NewtypeDef {
            id: wrap_nid,
            pkg: PkgId::ROOT,
            decl: mink_ast::DeclId(0),
            name: interner.intern("Wrap"),
            name_span: Span::DUMMY,
            type_params: vec![TypeParamDef {
                index: 0,
                name: t_sym,
                span: Span::DUMMY,
                bounds: Vec::new(),
            }],
            underlying: t_param2,
            underlying_span: Span::DUMMY,
        }];
        let mut w80 = TyId::INT;
        for _ in 0..80 {
            w80 = types2.newtype_ty(wrap_nid, vec![w80]);
        }
        let (peeled_w80, ov_w80) = types2.peel_newtypes_checked(w80, &newtypes2, &[]);
        assert!(!ov_w80 && peeled_w80 == TyId::INT);
        let l_w80 = layout_of(w80, &mut types2, &[], &[], &newtypes2, &[]);
        assert_eq!(l_w80.size, 8);
        assert!(!l_w80.layout_aborted);

        let mut prev_n = TyId::INT;
        for i in 0..=65u32 {
            let nid = NewtypeId(1 + i);
            let underlying = if i == 0 {
                prev_n
            } else {
                types2.newtype_ty(wrap_nid, vec![prev_n])
            };
            newtypes2.push(NewtypeDef {
                id: nid,
                pkg: PkgId::ROOT,
                decl: mink_ast::DeclId(1 + i),
                name: interner.intern(&format!("N{i}")),
                name_span: Span::DUMMY,
                type_params: Vec::new(),
                underlying,
                underlying_span: Span::DUMMY,
            });
            prev_n = types2.newtype_ty(nid, Vec::new());
        }
        let (peeled_n65, ov_n65) = types2.peel_newtypes_checked(prev_n, &newtypes2, &[]);
        assert!(!ov_n65 && peeled_n65 == TyId::INT);
        let l_n65 = layout_of(prev_n, &mut types2, &[], &[], &newtypes2, &[]);
        assert_eq!(l_n65.size, 8);
        assert!(!l_n65.layout_aborted);

        // 3. Cold-vs-warm LayoutCache determinism on `O0..O18` (`Outer[T] { X Box^5[T] }`).
        let mut types3 = TypeArena::new();
        let t_param3 = types3.param(0, t_sym);
        let box3_sid = StructId(0);
        let outer3_sid = StructId(1);
        let mut b5 = t_param3;
        for _ in 0..5 {
            b5 = types3.struct_ty(box3_sid, vec![b5]);
        }
        let structs3 = vec![
            StructDef {
                id: box3_sid,
                pkg: PkgId::ROOT,
                decl: mink_ast::DeclId(0),
                name: interner.intern("Box"),
                name_span: Span::DUMMY,
                type_params: vec![TypeParamDef {
                    index: 0,
                    name: t_sym,
                    span: Span::DUMMY,
                    bounds: Vec::new(),
                }],
                fields: vec![FieldDef {
                    name: v_sym,
                    name_span: Span::DUMMY,
                    ty: t_param3,
                }],
            },
            StructDef {
                id: outer3_sid,
                pkg: PkgId::ROOT,
                decl: mink_ast::DeclId(1),
                name: interner.intern("Outer"),
                name_span: Span::DUMMY,
                type_params: vec![TypeParamDef {
                    index: 0,
                    name: t_sym,
                    span: Span::DUMMY,
                    bounds: Vec::new(),
                }],
                fields: vec![FieldDef {
                    name: interner.intern("X"),
                    name_span: Span::DUMMY,
                    ty: b5,
                }],
            },
        ];
        let mut o_tys = vec![TyId::INT];
        for _ in 0..18 {
            let next = types3.struct_ty(outer3_sid, vec![*o_tys.last().unwrap()]);
            o_tys.push(next);
        }
        let mut cold_cache = LayoutCache::new();
        let l_cold = layout_of_cached(
            o_tys[18],
            &mut types3,
            &structs3,
            &[],
            &[],
            &[],
            &mut cold_cache,
        );
        let mut warm_cache = LayoutCache::new();
        let _ = layout_of_cached(
            o_tys[9],
            &mut types3,
            &structs3,
            &[],
            &[],
            &[],
            &mut warm_cache,
        );
        let l_warm = layout_of_cached(
            o_tys[18],
            &mut types3,
            &structs3,
            &[],
            &[],
            &[],
            &mut warm_cache,
        );
        assert_eq!(l_cold, l_warm);
        assert_eq!(l_cold.size, 8);
        assert_eq!(l_cold.align, 8);
        assert_eq!(l_cold.field_offsets, vec![0]);
        assert!(!l_cold.layout_aborted);

        // 4. Generic newtype associated-type substitution overflow sets `assoc_overflowed = true`.
        let mut types4 = TypeArena::new();
        let t_param4 = types4.param(0, t_sym);
        let iface4 = InterfaceId(0);
        let item_sym = interner.intern("Item");
        let assoc_t = types4.assoc(t_param4, iface4, item_sym);
        let nt_assoc_id = NewtypeId(0);
        let nt_assoc_defs = vec![NewtypeDef {
            id: nt_assoc_id,
            pkg: PkgId::ROOT,
            decl: mink_ast::DeclId(0),
            name: interner.intern("AssocNT"),
            name_span: Span::DUMMY,
            type_params: vec![TypeParamDef {
                index: 0,
                name: t_sym,
                span: Span::DUMMY,
                bounds: vec![iface4],
            }],
            underlying: assoc_t,
            underlying_span: Span::DUMMY,
        }];
        let mut cyc_map = HashMap::new();
        let self_assoc = types4.assoc(TyId::INT, iface4, item_sym);
        cyc_map.insert(item_sym, self_assoc);
        let cyc_impls = vec![InterfaceImpl {
            id: ImplId(0),
            pkg: PkgId::ROOT,
            decl: mink_ast::DeclId(1),
            interface: iface4,
            type_params: Vec::new(),
            target_ty: TyId::INT,
            target_span: Span::DUMMY,
            assoc_types: cyc_map,
            method_funcs: Vec::new(),
            method_is_default: Vec::new(),
        }];
        let nt_assoc_int = types4.newtype_ty(nt_assoc_id, vec![TyId::INT]);
        let l_nt_assoc = layout_of(
            nt_assoc_int,
            &mut types4,
            &[],
            &[],
            &nt_assoc_defs,
            &cyc_impls,
        );
        assert!(l_nt_assoc.layout_aborted && l_nt_assoc.assoc_overflowed);
        let el_nt_assoc = enum_layout_of(
            nt_assoc_int,
            &mut types4,
            &[],
            &[],
            &nt_assoc_defs,
            &cyc_impls,
        );
        assert!(el_nt_assoc.layout_aborted && el_nt_assoc.assoc_overflowed);
    }

    #[test]
    fn fix_n_guarded_newtype_structural_wrapper_assoc_termination() {
        let mut interner = Interner::new();
        let t_sym = interner.intern("T");
        let u_sym = interner.intern("U");
        let item_sym = interner.intern("Item");
        let v_sym = interner.intern("V");
        let iface_id = InterfaceId(0);

        enum WrapperKind {
            Array,
            Struct,
            Tuple,
            Option,
            Result,
            Enum,
        }

        for (label, kind) in [
            ("array", WrapperKind::Array),
            ("struct", WrapperKind::Struct),
            ("tuple", WrapperKind::Tuple),
            ("option", WrapperKind::Option),
            ("result", WrapperKind::Result),
            ("enum", WrapperKind::Enum),
        ] {
            let mut types = TypeArena::new();
            let t_param = types.param(0, t_sym);
            let u_param = types.param(0, u_sym);
            let box_sid = StructId(0);
            let wrap_sid = StructId(1);
            let wrap_eid = EnumId(0);
            let nt_id = NewtypeId(0);
            let ptr_nt_id = NewtypeId(1);

            let assoc_t = types.assoc(t_param, iface_id, item_sym);
            let box_t = types.struct_ty(box_sid, vec![t_param]);
            let box_box_t = types.struct_ty(box_sid, vec![box_t]);
            let nt_box_box_t = types.newtype_ty(nt_id, vec![box_box_t]);

            let underlying = match kind {
                WrapperKind::Array => types.array_ty(assoc_t, 1),
                WrapperKind::Struct => types.struct_ty(wrap_sid, vec![assoc_t]),
                WrapperKind::Tuple => types.tuple(vec![assoc_t, TyId::INT]),
                WrapperKind::Option => types.option_ty(assoc_t),
                WrapperKind::Result => types.result_ty(assoc_t, TyId::INT),
                WrapperKind::Enum => types.enum_ty(wrap_eid, vec![assoc_t]),
            };
            let ptr_assoc_t = types.ptr(assoc_t);

            let structs = vec![
                StructDef {
                    id: box_sid,
                    pkg: PkgId::ROOT,
                    decl: mink_ast::DeclId(0),
                    name: interner.intern("Box"),
                    name_span: Span::DUMMY,
                    type_params: vec![TypeParamDef {
                        index: 0,
                        name: t_sym,
                        span: Span::DUMMY,
                        bounds: Vec::new(),
                    }],
                    fields: vec![FieldDef {
                        name: v_sym,
                        name_span: Span::DUMMY,
                        ty: t_param,
                    }],
                },
                StructDef {
                    id: wrap_sid,
                    pkg: PkgId::ROOT,
                    decl: mink_ast::DeclId(1),
                    name: interner.intern("Wrap"),
                    name_span: Span::DUMMY,
                    type_params: vec![TypeParamDef {
                        index: 0,
                        name: u_sym,
                        span: Span::DUMMY,
                        bounds: Vec::new(),
                    }],
                    fields: vec![FieldDef {
                        name: v_sym,
                        name_span: Span::DUMMY,
                        ty: u_param,
                    }],
                },
            ];
            let enums = vec![EnumDef {
                id: wrap_eid,
                pkg: PkgId::ROOT,
                decl: mink_ast::DeclId(2),
                name: interner.intern("E"),
                name_span: Span::DUMMY,
                type_params: vec![TypeParamDef {
                    index: 0,
                    name: u_sym,
                    span: Span::DUMMY,
                    bounds: Vec::new(),
                }],
                variants: vec![VariantDef {
                    name: interner.intern("A"),
                    name_span: Span::DUMMY,
                    fields: vec![u_param],
                }],
            }];
            let newtypes = vec![
                NewtypeDef {
                    id: nt_id,
                    pkg: PkgId::ROOT,
                    decl: mink_ast::DeclId(3),
                    name: interner.intern("N"),
                    name_span: Span::DUMMY,
                    type_params: vec![TypeParamDef {
                        index: 0,
                        name: t_sym,
                        span: Span::DUMMY,
                        bounds: vec![iface_id],
                    }],
                    underlying,
                    underlying_span: Span::DUMMY,
                },
                NewtypeDef {
                    id: ptr_nt_id,
                    pkg: PkgId::ROOT,
                    decl: mink_ast::DeclId(4),
                    name: interner.intern("PtrN"),
                    name_span: Span::DUMMY,
                    type_params: vec![TypeParamDef {
                        index: 0,
                        name: t_sym,
                        span: Span::DUMMY,
                        bounds: vec![iface_id],
                    }],
                    underlying: ptr_assoc_t,
                    underlying_span: Span::DUMMY,
                },
            ];
            let mut assoc_map = HashMap::new();
            assoc_map.insert(item_sym, nt_box_box_t);
            let impls = vec![InterfaceImpl {
                id: ImplId(0),
                pkg: PkgId::ROOT,
                decl: mink_ast::DeclId(5),
                interface: iface_id,
                type_params: vec![TypeParamDef {
                    index: 0,
                    name: t_sym,
                    span: Span::DUMMY,
                    bounds: Vec::new(),
                }],
                target_ty: box_t,
                target_span: Span::DUMMY,
                assoc_types: assoc_map,
                method_funcs: Vec::new(),
                method_is_default: Vec::new(),
            }];

            let nt_guards = compute_guarded_newtypes(&types, &newtypes);
            assert!(
                nt_guards.has_assoc(nt_id),
                "case `{label}` must classify N as has_assoc == true"
            );
            assert!(
                !nt_guards.has_assoc(ptr_nt_id),
                "case `{label}` pointer-indirected PtrN must stay has_assoc == false"
            );

            let box_int = types.struct_ty(box_sid, vec![TyId::INT]);
            let nt_box_int = types.newtype_ty(nt_id, vec![box_int]);
            let mut cache = LayoutCache::new();
            let l = layout_of_cached(
                nt_box_int, &mut types, &structs, &enums, &newtypes, &impls, &mut cache,
            );
            assert!(
                l.layout_aborted && l.assoc_overflowed,
                "case `{label}` layout_of_cached must abort with assoc_overflowed=true"
            );

            if matches!(kind, WrapperKind::Enum) {
                let mut ecache = LayoutCache::new();
                let el = enum_layout_of_cached(
                    nt_box_int,
                    &mut types,
                    &structs,
                    &enums,
                    &newtypes,
                    &impls,
                    &mut ecache,
                );
                assert!(
                    el.layout_aborted && el.assoc_overflowed,
                    "enum_layout_of_cached on `type N[T Iter] E[T.Item]` must abort with assoc_overflowed=true"
                );
            }

            let ptr_nt_box_int = types.newtype_ty(ptr_nt_id, vec![box_int]);
            let lp = layout_of_cached(
                ptr_nt_box_int,
                &mut types,
                &structs,
                &enums,
                &newtypes,
                &impls,
                &mut cache,
            );
            assert_eq!(lp.size, 8);
            assert_eq!(lp.align, 8);
            assert!(!lp.layout_aborted);
        }
    }

    #[test]
    fn fix_o_precompute_newtype_peels_nested_and_no_poisoning() {
        let mut interner = Interner::new();
        let t_sym = interner.intern("T");
        let v_sym = interner.intern("V");

        // 1. 3-layer nested generic newtypes (`Outer[T] -> Box[Mid[T]]`, `Mid[T] -> Box[Inner[T]]`,
        //    `Inner[T] -> string`) plus dead overflowing `Bad[T] -> Bad[Good[T]]` (`Good[T] -> string`):
        //    - Nested newtypes newly interned on non-overflowing peels MUST all resolve (no PEEL_UNCOMPUTED).
        //    - Overflowing `Bad[Box[int]]` MUST NOT poison `Good[Box[int]]` to TyId::ERROR.
        let mut types = TypeArena::new();
        let t_param = types.param(0, t_sym);
        let box_sid = StructId(0);
        let good_nid = NewtypeId(0);
        let bad_nid = NewtypeId(1);
        let inner_nid = NewtypeId(2);
        let mid_nid = NewtypeId(3);
        let outer_nid = NewtypeId(4);
        let tree_nid = NewtypeId(5);

        let box_t = types.struct_ty(box_sid, vec![t_param]);
        let good_t = types.newtype_ty(good_nid, vec![t_param]);
        let bad_good_t = types.newtype_ty(bad_nid, vec![good_t]);
        let inner_t = types.newtype_ty(inner_nid, vec![t_param]);
        let box_inner_t = types.struct_ty(box_sid, vec![inner_t]);
        let mid_t = types.newtype_ty(mid_nid, vec![t_param]);
        let box_mid_t = types.struct_ty(box_sid, vec![mid_t]);
        let tree_box_t = types.newtype_ty(tree_nid, vec![box_t]);
        let slice_tree_box_t = types.slice_ty(tree_box_t);

        let newtypes = vec![
            NewtypeDef {
                id: good_nid,
                pkg: PkgId::ROOT,
                decl: mink_ast::DeclId(1),
                name: interner.intern("Good"),
                name_span: Span::DUMMY,
                type_params: vec![TypeParamDef {
                    index: 0,
                    name: t_sym,
                    span: Span::DUMMY,
                    bounds: Vec::new(),
                }],
                underlying: TyId::STRING,
                underlying_span: Span::DUMMY,
            },
            NewtypeDef {
                id: bad_nid,
                pkg: PkgId::ROOT,
                decl: mink_ast::DeclId(2),
                name: interner.intern("Bad"),
                name_span: Span::DUMMY,
                type_params: vec![TypeParamDef {
                    index: 0,
                    name: t_sym,
                    span: Span::DUMMY,
                    bounds: Vec::new(),
                }],
                underlying: bad_good_t,
                underlying_span: Span::DUMMY,
            },
            NewtypeDef {
                id: inner_nid,
                pkg: PkgId::ROOT,
                decl: mink_ast::DeclId(3),
                name: interner.intern("Inner"),
                name_span: Span::DUMMY,
                type_params: vec![TypeParamDef {
                    index: 0,
                    name: t_sym,
                    span: Span::DUMMY,
                    bounds: Vec::new(),
                }],
                underlying: TyId::STRING,
                underlying_span: Span::DUMMY,
            },
            NewtypeDef {
                id: mid_nid,
                pkg: PkgId::ROOT,
                decl: mink_ast::DeclId(4),
                name: interner.intern("Mid"),
                name_span: Span::DUMMY,
                type_params: vec![TypeParamDef {
                    index: 0,
                    name: t_sym,
                    span: Span::DUMMY,
                    bounds: Vec::new(),
                }],
                underlying: box_inner_t,
                underlying_span: Span::DUMMY,
            },
            NewtypeDef {
                id: outer_nid,
                pkg: PkgId::ROOT,
                decl: mink_ast::DeclId(5),
                name: interner.intern("Outer"),
                name_span: Span::DUMMY,
                type_params: vec![TypeParamDef {
                    index: 0,
                    name: t_sym,
                    span: Span::DUMMY,
                    bounds: Vec::new(),
                }],
                underlying: box_mid_t,
                underlying_span: Span::DUMMY,
            },
            NewtypeDef {
                id: tree_nid,
                pkg: PkgId::ROOT,
                decl: mink_ast::DeclId(6),
                name: interner.intern("Tree"),
                name_span: Span::DUMMY,
                type_params: vec![TypeParamDef {
                    index: 0,
                    name: t_sym,
                    span: Span::DUMMY,
                    bounds: Vec::new(),
                }],
                underlying: slice_tree_box_t,
                underlying_span: Span::DUMMY,
            },
        ];

        let box_int = types.struct_ty(box_sid, vec![TyId::INT]);
        let bad_box_int = types.newtype_ty(bad_nid, vec![box_int]);
        let outer_int = types.newtype_ty(outer_nid, vec![TyId::INT]);
        let tree_int = types.newtype_ty(tree_nid, vec![TyId::INT]);

        let before = types.len();
        types.precompute_newtype_peels(&newtypes, &[]);
        assert!(
            types.len() < before + 2048,
            "precompute_newtype_peels must bound growth even with Bad[Box[int]] and Tree[int]"
        );

        // 3-layer Outer[int] -> Box[Mid[int]] -> Box[Inner[int]] -> string must ALL be peeled.
        let inner_int = types.newtype_ty(inner_nid, vec![TyId::INT]);
        let mid_int = types.newtype_ty(mid_nid, vec![TyId::INT]);
        let box_inner_int = types.struct_ty(box_sid, vec![inner_int]);
        let box_mid_int = types.struct_ty(box_sid, vec![mid_int]);
        assert_eq!(types.peel_newtype(outer_int), box_mid_int);
        assert_eq!(types.peel_newtype(mid_int), box_inner_int);
        assert_eq!(types.peel_newtype(inner_int), TyId::STRING);

        // Overflowing Bad[Box[int]] must map to ERROR while Good[Box[int]] is NOT poisoned!
        assert_eq!(types.peel_newtype(bad_box_int), TyId::ERROR);
        let good_box_int = types.newtype_ty(good_nid, vec![box_int]);
        types.ensure_newtype_peels_deep(good_box_int, &newtypes, &[]);
        assert_eq!(
            types.peel_newtype(good_box_int),
            TyId::STRING,
            "Good[Box[int]] must resolve to string (never poisoned to ERROR by Bad[Box[int]])"
        );

        // Valid recursive-behind-indirection Tree[int] -> []Tree[Box[int]] terminates cleanly.
        let tree_box_int = types.newtype_ty(tree_nid, vec![box_int]);
        let slice_tree_box_int = types.slice_ty(tree_box_int);
        assert_eq!(types.peel_newtype(tree_int), slice_tree_box_int);
        types.ensure_newtype_peels_deep(tree_int, &newtypes, &[]);
        let box_box_int = types.struct_ty(box_sid, vec![box_int]);
        let tree_box_box_int = types.newtype_ty(tree_nid, vec![box_box_int]);
        let slice_tree_box_box_int = types.slice_ty(tree_box_box_int);
        assert_eq!(types.peel_newtype(tree_box_int), slice_tree_box_box_int);

        let _ = v_sym;
    }

    #[test]
    fn fix_p_guarded_owners_pointer_wrapper_param_by_val_and_determinism() {
        let mut types = TypeArena::new();
        let mut interner = Interner::new();
        let t_sym = interner.intern("T");
        let a_sym = interner.intern("A");
        let b_sym = interner.intern("B");
        let t_param = types.param(0, t_sym);
        let a_param = types.param(0, a_sym);
        let b_param = types.param(1, b_sym);

        // Indirection-only wrappers: Handle[T] { P *T }, SliceBox[T] { S []T },
        // MapBox[T] { M map[int]T }, ChanBox[T] { C chan T }, FnBox[T] { F fn(T) }.
        let handle_sid = StructId(0);
        let slice_box_sid = StructId(1);
        let map_box_sid = StructId(2);
        let chan_box_sid = StructId(3);
        let fn_box_sid = StructId(4);
        let wrap_sid = StructId(5);
        let ptr_t = types.ptr(t_param);
        let slice_t = types.slice_ty(t_param);
        let map_t = types.map_ty(TyId::INT, t_param);
        let chan_t = types.chan_ty(t_param);
        let fn_t = types.func_ty(vec![t_param], TyId::UNIT);

        let wrap_t = types.struct_ty(wrap_sid, vec![t_param]);
        let handle_wrap_t = types.struct_ty(handle_sid, vec![wrap_t]);
        let multi_wrap_sid = StructId(6);
        let multi_wrap_t = types.struct_ty(multi_wrap_sid, vec![t_param]);
        let mw_handle = types.struct_ty(handle_sid, vec![multi_wrap_t]);
        let mw_slice = types.struct_ty(slice_box_sid, vec![multi_wrap_t]);
        let mw_map = types.struct_ty(map_box_sid, vec![multi_wrap_t]);
        let mw_chan = types.struct_ty(chan_box_sid, vec![multi_wrap_t]);
        let mw_fn = types.struct_ty(fn_box_sid, vec![multi_wrap_t]);

        let t_tp = vec![TypeParamDef {
            index: 0,
            name: t_sym,
            span: Span::DUMMY,
            bounds: Vec::new(),
        }];
        let mut structs = vec![
            StructDef {
                id: handle_sid,
                pkg: PkgId::ROOT,
                decl: mink_ast::DeclId(0),
                name: interner.intern("Handle"),
                name_span: Span::DUMMY,
                type_params: t_tp.clone(),
                fields: vec![FieldDef {
                    name: interner.intern("P"),
                    name_span: Span::DUMMY,
                    ty: ptr_t,
                }],
            },
            StructDef {
                id: slice_box_sid,
                pkg: PkgId::ROOT,
                decl: mink_ast::DeclId(1),
                name: interner.intern("SliceBox"),
                name_span: Span::DUMMY,
                type_params: t_tp.clone(),
                fields: vec![FieldDef {
                    name: interner.intern("S"),
                    name_span: Span::DUMMY,
                    ty: slice_t,
                }],
            },
            StructDef {
                id: map_box_sid,
                pkg: PkgId::ROOT,
                decl: mink_ast::DeclId(2),
                name: interner.intern("MapBox"),
                name_span: Span::DUMMY,
                type_params: t_tp.clone(),
                fields: vec![FieldDef {
                    name: interner.intern("M"),
                    name_span: Span::DUMMY,
                    ty: map_t,
                }],
            },
            StructDef {
                id: chan_box_sid,
                pkg: PkgId::ROOT,
                decl: mink_ast::DeclId(3),
                name: interner.intern("ChanBox"),
                name_span: Span::DUMMY,
                type_params: t_tp.clone(),
                fields: vec![FieldDef {
                    name: interner.intern("C"),
                    name_span: Span::DUMMY,
                    ty: chan_t,
                }],
            },
            StructDef {
                id: fn_box_sid,
                pkg: PkgId::ROOT,
                decl: mink_ast::DeclId(4),
                name: interner.intern("FnBox"),
                name_span: Span::DUMMY,
                type_params: t_tp.clone(),
                fields: vec![FieldDef {
                    name: interner.intern("F"),
                    name_span: Span::DUMMY,
                    ty: fn_t,
                }],
            },
            StructDef {
                id: wrap_sid,
                pkg: PkgId::ROOT,
                decl: mink_ast::DeclId(5),
                name: interner.intern("Wrap"),
                name_span: Span::DUMMY,
                type_params: t_tp.clone(),
                fields: vec![
                    FieldDef {
                        name: interner.intern("V"),
                        name_span: Span::DUMMY,
                        ty: t_param,
                    },
                    FieldDef {
                        name: interner.intern("H"),
                        name_span: Span::DUMMY,
                        ty: handle_wrap_t,
                    },
                ],
            },
            StructDef {
                id: multi_wrap_sid,
                pkg: PkgId::ROOT,
                decl: mink_ast::DeclId(6),
                name: interner.intern("MultiWrap"),
                name_span: Span::DUMMY,
                type_params: t_tp.clone(),
                fields: vec![
                    FieldDef {
                        name: interner.intern("V"),
                        name_span: Span::DUMMY,
                        ty: t_param,
                    },
                    FieldDef {
                        name: interner.intern("H1"),
                        name_span: Span::DUMMY,
                        ty: mw_handle,
                    },
                    FieldDef {
                        name: interner.intern("H2"),
                        name_span: Span::DUMMY,
                        ty: mw_slice,
                    },
                    FieldDef {
                        name: interner.intern("H3"),
                        name_span: Span::DUMMY,
                        ty: mw_map,
                    },
                    FieldDef {
                        name: interner.intern("H4"),
                        name_span: Span::DUMMY,
                        ty: mw_chan,
                    },
                    FieldDef {
                        name: interner.intern("H5"),
                        name_span: Span::DUMMY,
                        ty: mw_fn,
                    },
                ],
            },
        ];

        // S0..S130: `type S0 struct { X int }; type S{i} struct { A Wrap[S{i-1}] }`.
        let mut s_tys: Vec<TyId> = Vec::with_capacity(131);
        for i in 0..=130u32 {
            let sid = StructId(structs.len() as u32);
            let fty = if i == 0 {
                TyId::INT
            } else {
                types.struct_ty(wrap_sid, vec![s_tys[(i - 1) as usize]])
            };
            structs.push(StructDef {
                id: sid,
                pkg: PkgId::ROOT,
                decl: mink_ast::DeclId(10 + i),
                name: interner.intern(&format!("S{i}")),
                name_span: Span::DUMMY,
                type_params: Vec::new(),
                fields: vec![FieldDef {
                    name: interner.intern("A"),
                    name_span: Span::DUMMY,
                    ty: fty,
                }],
            });
            s_tys.push(types.struct_ty(sid, Vec::new()));
        }

        // Genuine polymorphic-recursive cycles MUST stay `is_on_static_cycle == true`:
        // - `Box[T] { V T }`, `Bad[T] { X Bad[Box[T]] }`
        // - `BadPtrSelf[T] { X BadPtrSelf[*T] }`
        // - `Swap[A, B] { V A; Next Swap[B, A] }`
        let box_sid = StructId(structs.len() as u32);
        structs.push(StructDef {
            id: box_sid,
            pkg: PkgId::ROOT,
            decl: mink_ast::DeclId(300),
            name: interner.intern("Box"),
            name_span: Span::DUMMY,
            type_params: t_tp.clone(),
            fields: vec![FieldDef {
                name: interner.intern("V"),
                name_span: Span::DUMMY,
                ty: t_param,
            }],
        });
        let box_t = types.struct_ty(box_sid, vec![t_param]);
        let bad_sid = StructId(structs.len() as u32);
        let bad_box_t = types.struct_ty(bad_sid, vec![box_t]);
        structs.push(StructDef {
            id: bad_sid,
            pkg: PkgId::ROOT,
            decl: mink_ast::DeclId(301),
            name: interner.intern("Bad"),
            name_span: Span::DUMMY,
            type_params: t_tp.clone(),
            fields: vec![FieldDef {
                name: interner.intern("X"),
                name_span: Span::DUMMY,
                ty: bad_box_t,
            }],
        });
        let bad_ptr_self_sid = StructId(structs.len() as u32);
        let bad_ptr_self_next = types.struct_ty(bad_ptr_self_sid, vec![ptr_t]);
        structs.push(StructDef {
            id: bad_ptr_self_sid,
            pkg: PkgId::ROOT,
            decl: mink_ast::DeclId(302),
            name: interner.intern("BadPtrSelf"),
            name_span: Span::DUMMY,
            type_params: t_tp.clone(),
            fields: vec![FieldDef {
                name: interner.intern("X"),
                name_span: Span::DUMMY,
                ty: bad_ptr_self_next,
            }],
        });
        let swap_sid = StructId(structs.len() as u32);
        let swap_ba = types.struct_ty(swap_sid, vec![b_param, a_param]);
        structs.push(StructDef {
            id: swap_sid,
            pkg: PkgId::ROOT,
            decl: mink_ast::DeclId(303),
            name: interner.intern("Swap"),
            name_span: Span::DUMMY,
            type_params: vec![
                TypeParamDef {
                    index: 0,
                    name: a_sym,
                    span: Span::DUMMY,
                    bounds: Vec::new(),
                },
                TypeParamDef {
                    index: 1,
                    name: b_sym,
                    span: Span::DUMMY,
                    bounds: Vec::new(),
                },
            ],
            fields: vec![
                FieldDef {
                    name: interner.intern("V"),
                    name_span: Span::DUMMY,
                    ty: a_param,
                },
                FieldDef {
                    name: interner.intern("Next"),
                    name_span: Span::DUMMY,
                    ty: swap_ba,
                },
            ],
        });

        let guards = compute_guarded_owners(&types, &structs, &[], &[]);
        assert!(
            !guards.is_on_static_cycle(OwnerType::Struct(handle_sid)),
            "Handle[T] must be statically acyclic"
        );
        assert!(
            !guards.is_on_static_cycle(OwnerType::Struct(wrap_sid)),
            "Wrap[T] {{ V T; H Handle[Wrap[T]] }} must be statically acyclic"
        );
        assert!(
            !guards.is_on_static_cycle(OwnerType::Struct(multi_wrap_sid)),
            "MultiWrap[T] using Handle/SliceBox/MapBox/ChanBox/FnBox must be statically acyclic"
        );
        assert!(
            guards.is_on_static_cycle(OwnerType::Struct(bad_sid)),
            "Bad[Box[T]] must remain statically cyclic"
        );
        assert!(
            guards.is_on_static_cycle(OwnerType::Struct(bad_ptr_self_sid)),
            "BadPtrSelf[*T] must remain statically cyclic"
        );
        assert!(
            guards.is_on_static_cycle(OwnerType::Struct(swap_sid)),
            "Swap[B, A] must remain statically cyclic"
        );

        // Cold vs warm LayoutCache determinism on S130 (`8 + 130 * 8 == 1048` bytes).
        let mut cold_cache = LayoutCache::new();
        let l_cold = layout_of_cached(
            s_tys[130],
            &mut types,
            &structs,
            &[],
            &[],
            &[],
            &mut cold_cache,
        );
        let mut warm_cache = LayoutCache::new();
        let _ = layout_of_cached(
            s_tys[90],
            &mut types,
            &structs,
            &[],
            &[],
            &[],
            &mut warm_cache,
        );
        let l_warm = layout_of_cached(
            s_tys[130],
            &mut types,
            &structs,
            &[],
            &[],
            &[],
            &mut warm_cache,
        );
        assert_eq!(l_cold, l_warm);
        assert_eq!(l_cold.size, 1048);
        assert_eq!(l_cold.align, 8);
        assert_eq!(l_cold.field_offsets, vec![0]);
        assert!(!l_cold.layout_aborted);

        // Genuine cycles still abort cleanly.
        let bad_int = types.struct_ty(bad_sid, vec![TyId::INT]);
        let l_bad = layout_of(bad_int, &mut types, &structs, &[], &[], &[]);
        assert!(l_bad.layout_aborted);
        let swap_int = types.struct_ty(swap_sid, vec![TyId::INT, TyId::BOOL]);
        let l_swap = layout_of(swap_int, &mut types, &structs, &[], &[], &[]);
        assert!(l_swap.layout_aborted);
    }

    #[test]
    fn test_qualify_global_link_name_injectivity_and_root_escapes() {
        // Root vs non-root and distinct package paths never collide.
        let root_c = qualify_global_link_name(PkgId::ROOT, "", "Counter");
        let a_util = qualify_global_link_name(PkgId(1), "a/util", "Counter");
        let b_util = qualify_global_link_name(PkgId(2), "b/util", "Counter");
        let a_s_util = qualify_global_link_name(PkgId(3), "a_Sutil", "Counter");
        assert_eq!(root_c, "__global_root__Counter");
        assert_eq!(a_util, "__global_pkg_a_Sutil__Counter");
        assert_eq!(b_util, "__global_pkg_b_Sutil__Counter");
        assert_eq!(a_s_util, "__global_pkg_a_USutil__Counter");
        let all = [&root_c, &a_util, &b_util, &a_s_util];
        for i in 0..all.len() {
            for j in (i + 1)..all.len() {
                assert_ne!(all[i], all[j]);
            }
        }
        // Libc-colliding names are always safely prefixed with `__global_`.
        assert_eq!(
            qualify_global_link_name(PkgId::ROOT, "", "errno"),
            "__global_root__errno"
        );
        assert_eq!(
            qualify_global_link_name(PkgId::ROOT, "", "stdout"),
            "__global_root__stdout"
        );
        // Root identifiers starting with `__global_` or `__mink_` are escaped injectively.
        assert_eq!(mangle_root_ident("__global_x"), "__r___global_x");
        assert_eq!(mangle_root_ident("__mink_pkg_init"), "__r___mink_pkg_init");
        assert_eq!(mangle_root_ident("Counter"), "Counter");
        assert_ne!(
            mangle_root_ident("__mink_pkg_init"),
            mangle_root_ident("__r___mink_pkg_init")
        );
    }
}
