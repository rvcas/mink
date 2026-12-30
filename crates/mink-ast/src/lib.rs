use std::collections::HashMap;
use std::fmt::Write;
use std::marker::PhantomData;
use std::ops::Range;

use mink_span::{FileId, Interner, PkgId, Span, Symbol, SyntaxContext};
use soa_rs::{Soa, Soars};

mod clone_subtree;

macro_rules! define_id {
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

define_id!(ImportId);
define_id!(AttrId);
define_id!(AttrArgId);
define_id!(DeclId);
define_id!(ParamId);
define_id!(BindingId);
define_id!(TypeParamId);
define_id!(AssocTypeDeclId);
define_id!(AssocTypeBindId);
define_id!(FieldId);
define_id!(FieldInitId);
define_id!(MapEntryId);
define_id!(VariantId);
define_id!(FieldPatId);
define_id!(PatternId);
define_id!(MatchArmId);
define_id!(SelectArmId);
define_id!(TypeId);
define_id!(StmtId);
define_id!(ExprId);
define_id!(QuotePartId);

/// Compact `(start, len)` slice into one of the AST's contiguous child pools.
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct IdxRange<T> {
    pub start: u32,
    pub len: u32,
    _marker: PhantomData<fn() -> T>,
}

impl<T> Clone for IdxRange<T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for IdxRange<T> {}

impl<T> IdxRange<T> {
    pub const EMPTY: Self = Self {
        start: 0,
        len: 0,
        _marker: PhantomData,
    };

    #[inline]
    pub const fn new(start: u32, len: u32) -> Self {
        Self {
            start,
            len,
            _marker: PhantomData,
        }
    }

    #[inline]
    pub const fn len(self) -> usize {
        self.len as usize
    }

    #[inline]
    pub const fn is_empty(self) -> bool {
        self.len == 0
    }

    #[inline]
    pub const fn as_range(self) -> Range<usize> {
        let start = self.start as usize;
        start..(start + self.len as usize)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnaryOp {
    Neg,
    Not,
    BitNot,
    AddrOf,
    Deref,
}

impl UnaryOp {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Neg => "-",
            Self::Not => "!",
            Self::BitNot => "^",
            Self::AddrOf => "&",
            Self::Deref => "*",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinaryOp {
    Add,
    Sub,
    Mul,
    Div,
    Mod,
    BitAnd,
    BitOr,
    BitXor,
    Shl,
    Shr,
    Eq,
    NotEq,
    Lt,
    LtEq,
    Gt,
    GtEq,
    And,
    Or,
}

impl BinaryOp {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Add => "+",
            Self::Sub => "-",
            Self::Mul => "*",
            Self::Div => "/",
            Self::Mod => "%",
            Self::BitAnd => "&",
            Self::BitOr => "|",
            Self::BitXor => "^",
            Self::Shl => "<<",
            Self::Shr => ">>",
            Self::Eq => "==",
            Self::NotEq => "!=",
            Self::Lt => "<",
            Self::LtEq => "<=",
            Self::Gt => ">",
            Self::GtEq => ">=",
            Self::And => "&&",
            Self::Or => "||",
        }
    }
}

/// Method receiver on an `impl` or `interface` function (`self` or `*self`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReceiverKind {
    None,
    Value(Span),
    Ptr(Span),
}

#[derive(Soars, Debug, Clone, Copy, PartialEq, Eq)]
#[soa_derive(Debug, PartialEq, Eq)]
pub struct TypeParamNode {
    pub name: Symbol,
    pub name_span: Span,
    pub bounds: IdxRange<TypeId>,
    pub span: Span,
    pub context: SyntaxContext,
}

#[derive(Soars, Debug, Clone, Copy, PartialEq, Eq)]
#[soa_derive(Debug, PartialEq, Eq)]
pub struct AssocTypeDeclNode {
    pub name: Symbol,
    pub name_span: Span,
    pub span: Span,
    pub context: SyntaxContext,
}

#[derive(Soars, Debug, Clone, Copy, PartialEq, Eq)]
#[soa_derive(Debug, PartialEq, Eq)]
pub struct AssocTypeBindNode {
    pub name: Symbol,
    pub name_span: Span,
    pub ty: TypeId,
    pub span: Span,
    pub context: SyntaxContext,
}

/// Classification of a `macro` declaration determined by its marker attribute.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MacroKind {
    /// Function-like macro invoked via `Name!(...)`.
    FuncLike,
    /// Derive macro marked `#[derive_macro]` and invoked via `#[derive(Name)]`.
    Derive,
    /// Attribute macro marked `#[attr_macro]` and invoked via `#[Name]` / `#[Name(...)]`.
    Attr,
}

/// Syntactic form of an attribute payload on [`AttrNode`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AttrKind {
    /// Bare marker attribute: `#[derive_macro]`, `#[attr_macro]`, `#[MyAttr]`, `#[pkg.MyAttr]`.
    Marker,
    /// Name-value attribute: `#[link_name = "strlen"]`, `#[MyAttr = expr]`, `#[pkg.MyAttr = expr]`.
    NameValue(ExprId),
    /// Parenthesized argument list: `#[derive(Clone, pkg.MyDerive)]`, `#[link(name = "m")]`,
    /// `#[MyAttr("GET", "/users", auth = true)]`, `#[json(rename = "id")]`, `#[json(skip)]`.
    List(IdxRange<AttrArgId>),
}

/// Simple identifier or `pkg.Name` path extracted from a positional attribute argument.
pub type AttrArgPath = (Option<(Symbol, Span)>, Symbol, Span);

#[derive(Soars, Debug, Clone, Copy, PartialEq, Eq)]
#[soa_derive(Debug, PartialEq, Eq)]
pub struct AttrArgNode {
    /// `Some((key, key_span))` for named `key = expr` arguments; `None` for positional arguments.
    pub key: Option<(Symbol, Span)>,
    /// Argument expression: positional expression (including bare `Ident` / qualified `pkg.Ident`
    /// as `ExprKind::Field`) or the RHS expression of `key = expr`.
    pub value: ExprId,
    pub span: Span,
    pub context: SyntaxContext,
}

#[derive(Soars, Debug, Clone, Copy, PartialEq, Eq)]
#[soa_derive(Debug, PartialEq, Eq)]
pub struct AttrNode {
    /// Optional package qualifier for `#[pkg.MyAttr(...)]`.
    pub pkg: Option<(Symbol, Span)>,
    pub name: Symbol,
    pub name_span: Span,
    pub kind: AttrKind,
    pub span: Span,
    pub context: SyntaxContext,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeclKind {
    Func {
        name: Symbol,
        name_span: Span,
        type_params: IdxRange<TypeParamId>,
        receiver: ReceiverKind,
        params: IdxRange<ParamId>,
        return_type: Option<TypeId>,
        /// `None` for required methods inside a `type ... interface { ... }` block.
        body: Option<StmtId>,
    },
    /// Foreign function declaration: standalone `extern "C" fn Name(params...) [RetType]`
    /// or an item inside [`DeclKind::ExternBlock`].
    /// `#[link(name = "...")]` and `#[link_name = "..."]` live in `DeclNode.attrs`
    /// (single source of truth; see [`Ast::decl_link_libs`] / [`Ast::decl_link_name`]).
    ExternFunc {
        abi: Symbol,
        abi_span: Span,
        name: Symbol,
        name_span: Span,
        params: IdxRange<ParamId>,
        return_type: Option<TypeId>,
    },
    /// Foreign block declaration: `extern "C" { fn ...; ... }`.
    /// Block-level `#[link(name = "...")]` attributes live on this node's `DeclNode.attrs`;
    /// each element of `items` is a [`DeclKind::ExternFunc`] (or [`DeclKind::Error`]).
    ExternBlock {
        abi: Symbol,
        abi_span: Span,
        items: IdxRange<DeclId>,
    },
    Macro {
        name: Symbol,
        name_span: Span,
        params: IdxRange<ParamId>,
        return_type: Option<TypeId>,
        body: StmtId,
        kind: MacroKind,
    },
    MacroCall {
        pkg: Option<(Symbol, Span)>,
        name: Symbol,
        name_span: Span,
        args: IdxRange<ExprId>,
    },
    Struct {
        name: Symbol,
        name_span: Span,
        type_params: IdxRange<TypeParamId>,
        fields: IdxRange<FieldId>,
    },
    Enum {
        name: Symbol,
        name_span: Span,
        type_params: IdxRange<TypeParamId>,
        variants: IdxRange<VariantId>,
    },
    TypeAlias {
        name: Symbol,
        name_span: Span,
        type_params: IdxRange<TypeParamId>,
        target: TypeId,
    },
    Newtype {
        name: Symbol,
        name_span: Span,
        type_params: IdxRange<TypeParamId>,
        underlying: TypeId,
    },
    Interface {
        name: Symbol,
        name_span: Span,
        embedded: IdxRange<TypeId>,
        assoc_types: IdxRange<AssocTypeDeclId>,
        methods: IdxRange<DeclId>,
    },
    Impl {
        type_params: IdxRange<TypeParamId>,
        interface: Option<TypeId>,
        target_type: TypeId,
        assoc_bindings: IdxRange<AssocTypeBindId>,
        methods: IdxRange<DeclId>,
    },
    Const {
        name: Symbol,
        name_span: Span,
        ty: Option<TypeId>,
        value: ExprId,
    },
    Var {
        name: Symbol,
        name_span: Span,
        ty: Option<TypeId>,
        init: Option<ExprId>,
    },
    Error,
}

#[derive(Soars, Debug, Clone, Copy, PartialEq, Eq)]
#[soa_derive(Debug, PartialEq, Eq)]
pub struct DeclNode {
    pub kind: DeclKind,
    pub attrs: IdxRange<AttrId>,
    pub span: Span,
    pub context: SyntaxContext,
}

#[derive(Soars, Debug, Clone, Copy, PartialEq, Eq)]
#[soa_derive(Debug, PartialEq, Eq)]
pub struct ParamNode {
    pub name: Symbol,
    pub name_span: Span,
    pub ty: TypeId,
    pub is_variadic: bool,
    pub span: Span,
    pub context: SyntaxContext,
}

#[derive(Soars, Debug, Clone, Copy, PartialEq, Eq)]
#[soa_derive(Debug, PartialEq, Eq)]
pub struct BindingNode {
    pub name: Symbol,
    pub span: Span,
    pub context: SyntaxContext,
}

#[derive(Soars, Debug, Clone, Copy, PartialEq, Eq)]
#[soa_derive(Debug, PartialEq, Eq)]
pub struct FieldNode {
    pub name: Symbol,
    pub name_span: Span,
    pub ty: TypeId,
    pub attrs: IdxRange<AttrId>,
    pub span: Span,
    pub context: SyntaxContext,
}

#[derive(Soars, Debug, Clone, Copy, PartialEq, Eq)]
#[soa_derive(Debug, PartialEq, Eq)]
pub struct FieldInitNode {
    pub name: Symbol,
    pub name_span: Span,
    pub value: ExprId,
    pub span: Span,
    pub context: SyntaxContext,
}

#[derive(Soars, Debug, Clone, Copy, PartialEq, Eq)]
#[soa_derive(Debug, PartialEq, Eq)]
pub struct VariantNode {
    pub name: Symbol,
    pub name_span: Span,
    pub fields: IdxRange<TypeId>,
    pub span: Span,
    pub context: SyntaxContext,
}

#[derive(Soars, Debug, Clone, Copy, PartialEq, Eq)]
#[soa_derive(Debug, PartialEq, Eq)]
pub struct ImportNode {
    pub alias: Option<Symbol>,
    pub alias_span: Span,
    pub path: Symbol,
    pub path_span: Span,
    pub span: Span,
    pub context: SyntaxContext,
}

#[derive(Soars, Debug, Clone, Copy, PartialEq, Eq)]
#[soa_derive(Debug, PartialEq, Eq)]
pub struct MapEntryNode {
    pub key: ExprId,
    pub value: ExprId,
    pub span: Span,
    pub context: SyntaxContext,
}

/// Logical directory-based package unit inside a unified compilation [`Ast`].
#[derive(Debug, Clone)]
pub struct PackageUnit {
    pub id: PkgId,
    pub name: Option<Symbol>,
    pub name_span: Span,
    pub import_path: String,
    pub imports: Vec<ImportId>,
    pub decls: Vec<DeclId>,
}

#[derive(Soars, Debug, Clone, Copy, PartialEq, Eq)]
#[soa_derive(Debug, PartialEq, Eq)]
pub struct FieldPatNode {
    pub name: Symbol,
    pub name_span: Span,
    /// Always populated: for explicit `X: pat`, this is `pat`; for shorthand `X`,
    /// the parser pushes `PatternKind::Ident(X)` with `span = name_span` and
    /// `context = self.default_ctx`.
    pub pat: PatternId,
    /// `true` for shorthand `Point{X}`, `false` for explicit `Point{X: pat}`.
    pub shorthand: bool,
    pub span: Span,
    pub context: SyntaxContext,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PatternKind {
    Wildcard,
    /// Integer literal pattern stored as `(value: u64, neg: bool)` so signed
    /// `i64::MIN`, unsigned `u64::MAX`, and out-of-range literals are preserved
    /// losslessly without `i64` truncation/wrapping.
    IntLit {
        value: u64,
        neg: bool,
    },
    RuneLit(u32),
    BoolLit(bool),
    StrLit(Symbol),
    Ident(Symbol),
    Tuple(IdxRange<PatternId>),
    Struct {
        pkg: Option<(Symbol, Span)>,
        name: Symbol,
        name_span: Span,
        type_args: IdxRange<TypeId>,
        fields: IdxRange<FieldPatId>,
        has_rest: bool,
    },
    Variant {
        pkg_name: Option<Symbol>,
        enum_name: Option<Symbol>,
        variant_name: Symbol,
        variant_span: Span,
        args: IdxRange<PatternId>,
    },
    Or(IdxRange<PatternId>),
    Range {
        lo: PatternId,
        hi: PatternId,
        inclusive: bool,
    },
    Error,
}

impl PatternKind {
    /// Lossless signed value for `PatternKind::IntLit` (`-u64::MAX ..= u64::MAX`).
    #[inline]
    pub const fn int_value(value: u64, neg: bool) -> i128 {
        if neg { -(value as i128) } else { value as i128 }
    }
}

#[derive(Soars, Debug, Clone, Copy, PartialEq, Eq)]
#[soa_derive(Debug, PartialEq, Eq)]
pub struct PatternNode {
    pub kind: PatternKind,
    pub span: Span,
    pub context: SyntaxContext,
}

#[derive(Soars, Debug, Clone, Copy, PartialEq, Eq)]
#[soa_derive(Debug, PartialEq, Eq)]
pub struct MatchArmNode {
    pub pattern: PatternId,
    pub guard: Option<ExprId>,
    pub body: StmtId,
    pub span: Span,
    pub context: SyntaxContext,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SelectArmKind {
    Recv {
        binding: Option<(Symbol, Span)>,
        chan: ExprId,
    },
    Send {
        chan: ExprId,
        value: ExprId,
    },
    Default,
}

#[derive(Soars, Debug, Clone, Copy, PartialEq, Eq)]
#[soa_derive(Debug, PartialEq, Eq)]
pub struct SelectArmNode {
    pub kind: SelectArmKind,
    pub body: StmtId,
    pub span: Span,
    pub context: SyntaxContext,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TypeKind {
    Named(Symbol),
    Qualified {
        pkg: Symbol,
        pkg_span: Span,
        name: Symbol,
        name_span: Span,
        args: IdxRange<TypeId>,
    },
    SelfType,
    Assoc {
        base: TypeId,
        name: Symbol,
        name_span: Span,
    },
    Generic {
        name: Symbol,
        args: IdxRange<TypeId>,
    },
    Slice(TypeId),
    Array {
        len: ExprId,
        elem: TypeId,
    },
    Map {
        key: TypeId,
        val: TypeId,
    },
    Chan(TypeId),
    Ptr(TypeId),
    Func {
        params: IdxRange<TypeId>,
        return_type: Option<TypeId>,
        is_variadic: bool,
    },
    Tuple(IdxRange<TypeId>),
    Error,
}

#[derive(Soars, Debug, Clone, Copy, PartialEq, Eq)]
#[soa_derive(Debug, PartialEq, Eq)]
pub struct TypeNode {
    pub kind: TypeKind,
    pub span: Span,
    pub context: SyntaxContext,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StmtKind {
    ShortVarDecl {
        name: Symbol,
        name_span: Span,
        init: ExprId,
    },
    MultiShortVarDecl {
        names: IdxRange<BindingId>,
        values: IdxRange<ExprId>,
    },
    VarDecl {
        name: Symbol,
        name_span: Span,
        ty: TypeId,
        init: Option<ExprId>,
    },
    Const {
        name: Symbol,
        name_span: Span,
        ty: Option<TypeId>,
        value: ExprId,
    },
    Assign {
        target: ExprId,
        value: ExprId,
    },
    MultiAssign {
        targets: IdxRange<ExprId>,
        values: IdxRange<ExprId>,
    },
    CompoundAssign {
        op: BinaryOp,
        target: ExprId,
        value: ExprId,
    },
    Expr(ExprId),
    Block(IdxRange<StmtId>),
    If {
        cond: ExprId,
        then_block: StmtId,
        else_branch: Option<StmtId>,
    },
    Match {
        scrutinee: ExprId,
        arms: IdxRange<MatchArmId>,
    },
    Select {
        arms: IdxRange<SelectArmId>,
    },
    For {
        init: Option<StmtId>,
        cond: Option<ExprId>,
        post: Option<StmtId>,
        body: StmtId,
    },
    ForRange {
        index_binding: Option<BindingId>,
        value_binding: Option<BindingId>,
        iter: ExprId,
        body: StmtId,
    },
    Go {
        expr: ExprId,
    },
    Send {
        chan: ExprId,
        value: ExprId,
    },
    Defer {
        expr: ExprId,
    },
    MacroCall {
        pkg: Option<(Symbol, Span)>,
        name: Symbol,
        name_span: Span,
        args: IdxRange<ExprId>,
    },
    Labeled {
        label: Symbol,
        label_span: Span,
        body: StmtId,
    },
    Return(Option<ExprId>),
    Break(Option<(Symbol, Span)>),
    Continue(Option<(Symbol, Span)>),
    Error,
}

#[derive(Soars, Debug, Clone, Copy, PartialEq, Eq)]
#[soa_derive(Debug, PartialEq, Eq)]
pub struct StmtNode {
    pub kind: StmtKind,
    pub span: Span,
    pub context: SyntaxContext,
}

/// Target grammar production for a compile-time quasi-quote expression.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuoteKind {
    /// `quote_expr { ... }` -> `MacroIntrinsic::AstParseExpr`
    Expr,
    /// `quote_stmt { ... }` -> `MacroIntrinsic::AstParseStmt`
    Stmt,
    /// `quote_decls { ... }` -> `MacroIntrinsic::AstParseDecls`
    Decls,
    /// `quote { ... }` -> `MacroIntrinsic::QuoteParse` (`HostNode::Multi`)
    Auto,
}

impl QuoteKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Expr => "quote_expr",
            Self::Stmt => "quote_stmt",
            Self::Decls => "quote_decls",
            Self::Auto => "quote",
        }
    }
}

/// A single segment inside a quasi-quote block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuotePartKind {
    /// Verbatim Mink source slice (with `$$` already unescaped to `$`).
    Literal(Symbol),
    /// Typed unquote interpolation: `$ident` (`ExprKind::Ident`) or `$(expr)`.
    Unquote(ExprId),
}

#[derive(Soars, Debug, Clone, Copy, PartialEq, Eq)]
#[soa_derive(Debug, PartialEq, Eq)]
pub struct QuotePartNode {
    pub kind: QuotePartKind,
    pub span: Span,
    pub context: SyntaxContext,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExprKind {
    IntLit(u64),
    FloatLit(u64),
    BoolLit(bool),
    RuneLit(u32),
    StrLit(Symbol),
    Ident(Symbol),
    SelfValue,
    /// Uppercase `Self` in type-receiver expression position (e.g. `Self.Default()`, `Self.From[int](s)`).
    SelfType,
    /// Explicit generic instantiation on an expression: `Id[int]` or `Either[int, bool]`.
    GenericInst {
        base: ExprId,
        args: IdxRange<TypeId>,
    },
    Tuple(IdxRange<ExprId>),
    StructLit {
        pkg: Option<(Symbol, Span)>,
        name: Symbol,
        name_span: Span,
        type_args: IdxRange<TypeId>,
        fields: IdxRange<FieldInitId>,
    },
    SliceLit {
        elem_ty: TypeId,
        elems: IdxRange<ExprId>,
    },
    /// Fixed-size array literal: `[N]T{e1, ...}` (`len: Some(N)`) or `[...]T{e1, ...}` (`len: None`).
    ArrayLit {
        len: Option<ExprId>,
        elem_ty: TypeId,
        elems: IdxRange<ExprId>,
    },
    /// Repeat fixed-size array literal: `[val; N]`.
    ArrayRepeat {
        value: ExprId,
        len: ExprId,
    },
    MapLit {
        key_ty: TypeId,
        val_ty: TypeId,
        entries: IdxRange<MapEntryId>,
    },
    Make {
        ty: TypeId,
        cap: Option<ExprId>,
    },
    Index {
        base: ExprId,
        index: ExprId,
    },
    Slice {
        base: ExprId,
        low: Option<ExprId>,
        high: Option<ExprId>,
    },
    Field {
        base: ExprId,
        field: Symbol,
        field_span: Span,
    },
    TupleIndex {
        base: ExprId,
        index: u32,
        index_span: Span,
    },
    MethodCall {
        receiver: ExprId,
        method: Symbol,
        method_span: Span,
        type_args: IdxRange<TypeId>,
        args: IdxRange<ExprId>,
    },
    Unary {
        op: UnaryOp,
        operand: ExprId,
    },
    Binary {
        op: BinaryOp,
        lhs: ExprId,
        rhs: ExprId,
    },
    Call {
        callee: ExprId,
        args: IdxRange<ExprId>,
    },
    /// Explicit type-syntax conversion, e.g. `[]byte(s)`, `[]rune(s)`, `[]T(xs)`.
    TypeConv {
        ty: TypeId,
        args: IdxRange<ExprId>,
    },
    Closure {
        params: IdxRange<ParamId>,
        return_type: Option<TypeId>,
        body: StmtId,
    },
    MacroCall {
        pkg: Option<(Symbol, Span)>,
        name: Symbol,
        name_span: Span,
        args: IdxRange<ExprId>,
    },
    Quote {
        kind: QuoteKind,
        parts: IdxRange<QuotePartId>,
    },
    Recv(ExprId),
    Try(ExprId),
    Spread(ExprId),
    Error,
}

#[derive(Soars, Debug, Clone, Copy, PartialEq, Eq)]
#[soa_derive(Debug, PartialEq, Eq)]
pub struct ExprNode {
    pub kind: ExprKind,
    pub span: Span,
    pub context: SyntaxContext,
}

/// Data-Oriented Design AST backed by `soa-rs` Struct-of-Arrays tables and
/// contiguous index pools.
#[derive(Debug, Default)]
pub struct Ast {
    pub package_name: Option<Symbol>,
    pub package_span: Span,
    pub imports: Soa<ImportNode>,
    pub packages: Vec<PackageUnit>,
    /// Maps synthetic `FileId`s allocated by macro / derive expansion back to
    /// the call-site `FileId` whose per-file import scope they inherit.
    pub expansion_file_origins: HashMap<FileId, FileId>,

    pub attrs: Soa<AttrNode>,
    pub attr_args: Soa<AttrArgNode>,
    pub decls: Soa<DeclNode>,
    pub params: Soa<ParamNode>,
    pub bindings: Soa<BindingNode>,
    pub type_params: Soa<TypeParamNode>,
    pub assoc_type_decls: Soa<AssocTypeDeclNode>,
    pub assoc_type_binds: Soa<AssocTypeBindNode>,
    pub fields: Soa<FieldNode>,
    pub field_inits: Soa<FieldInitNode>,
    pub map_entries: Soa<MapEntryNode>,
    pub variants: Soa<VariantNode>,
    pub field_pats: Soa<FieldPatNode>,
    pub patterns: Soa<PatternNode>,
    pub match_arms: Soa<MatchArmNode>,
    pub select_arms: Soa<SelectArmNode>,
    pub types: Soa<TypeNode>,
    pub stmts: Soa<StmtNode>,
    pub exprs: Soa<ExprNode>,
    pub quote_parts: Soa<QuotePartNode>,

    pub top_level: Vec<DeclId>,
    pub attr_lists: Vec<AttrId>,
    pub attr_arg_lists: Vec<AttrArgId>,
    pub decl_lists: Vec<DeclId>,
    pub param_lists: Vec<ParamId>,
    pub binding_lists: Vec<BindingId>,
    pub type_param_lists: Vec<TypeParamId>,
    pub assoc_type_decl_lists: Vec<AssocTypeDeclId>,
    pub assoc_type_bind_lists: Vec<AssocTypeBindId>,
    pub field_lists: Vec<FieldId>,
    pub field_init_lists: Vec<FieldInitId>,
    pub map_entry_lists: Vec<MapEntryId>,
    pub variant_lists: Vec<VariantId>,
    pub field_pat_lists: Vec<FieldPatId>,
    pub pattern_lists: Vec<PatternId>,
    pub match_arm_lists: Vec<MatchArmId>,
    pub select_arm_lists: Vec<SelectArmId>,
    pub type_lists: Vec<TypeId>,
    pub stmt_lists: Vec<StmtId>,
    pub expr_lists: Vec<ExprId>,
    pub quote_part_lists: Vec<QuotePartId>,
}

impl Clone for Ast {
    fn clone(&self) -> Self {
        let mut imports = Soa::<ImportNode>::with_capacity(self.imports.len());
        for i in 0..self.imports.len() {
            imports.push(ImportNode {
                alias: self.imports.alias()[i],
                alias_span: self.imports.alias_span()[i],
                path: self.imports.path()[i],
                path_span: self.imports.path_span()[i],
                span: self.imports.span()[i],
                context: self.imports.context()[i],
            });
        }
        let mut attrs = Soa::<AttrNode>::with_capacity(self.attrs.len());
        for i in 0..self.attrs.len() {
            attrs.push(AttrNode {
                pkg: self.attrs.pkg()[i],
                name: self.attrs.name()[i],
                name_span: self.attrs.name_span()[i],
                kind: self.attrs.kind()[i],
                span: self.attrs.span()[i],
                context: self.attrs.context()[i],
            });
        }
        let mut attr_args = Soa::<AttrArgNode>::with_capacity(self.attr_args.len());
        for i in 0..self.attr_args.len() {
            attr_args.push(AttrArgNode {
                key: self.attr_args.key()[i],
                value: self.attr_args.value()[i],
                span: self.attr_args.span()[i],
                context: self.attr_args.context()[i],
            });
        }
        let mut decls = Soa::<DeclNode>::with_capacity(self.decls.len());
        for i in 0..self.decls.len() {
            decls.push(DeclNode {
                kind: self.decls.kind()[i],
                attrs: self.decls.attrs()[i],
                span: self.decls.span()[i],
                context: self.decls.context()[i],
            });
        }
        let mut params = Soa::<ParamNode>::with_capacity(self.params.len());
        for i in 0..self.params.len() {
            params.push(ParamNode {
                name: self.params.name()[i],
                name_span: self.params.name_span()[i],
                ty: self.params.ty()[i],
                is_variadic: self.params.is_variadic()[i],
                span: self.params.span()[i],
                context: self.params.context()[i],
            });
        }
        let mut bindings = Soa::<BindingNode>::with_capacity(self.bindings.len());
        for i in 0..self.bindings.len() {
            bindings.push(BindingNode {
                name: self.bindings.name()[i],
                span: self.bindings.span()[i],
                context: self.bindings.context()[i],
            });
        }
        let mut type_params = Soa::<TypeParamNode>::with_capacity(self.type_params.len());
        for i in 0..self.type_params.len() {
            type_params.push(TypeParamNode {
                name: self.type_params.name()[i],
                name_span: self.type_params.name_span()[i],
                bounds: self.type_params.bounds()[i],
                span: self.type_params.span()[i],
                context: self.type_params.context()[i],
            });
        }
        let mut assoc_type_decls =
            Soa::<AssocTypeDeclNode>::with_capacity(self.assoc_type_decls.len());
        for i in 0..self.assoc_type_decls.len() {
            assoc_type_decls.push(AssocTypeDeclNode {
                name: self.assoc_type_decls.name()[i],
                name_span: self.assoc_type_decls.name_span()[i],
                span: self.assoc_type_decls.span()[i],
                context: self.assoc_type_decls.context()[i],
            });
        }
        let mut assoc_type_binds =
            Soa::<AssocTypeBindNode>::with_capacity(self.assoc_type_binds.len());
        for i in 0..self.assoc_type_binds.len() {
            assoc_type_binds.push(AssocTypeBindNode {
                name: self.assoc_type_binds.name()[i],
                name_span: self.assoc_type_binds.name_span()[i],
                ty: self.assoc_type_binds.ty()[i],
                span: self.assoc_type_binds.span()[i],
                context: self.assoc_type_binds.context()[i],
            });
        }
        let mut fields = Soa::<FieldNode>::with_capacity(self.fields.len());
        for i in 0..self.fields.len() {
            fields.push(FieldNode {
                name: self.fields.name()[i],
                name_span: self.fields.name_span()[i],
                ty: self.fields.ty()[i],
                attrs: self.fields.attrs()[i],
                span: self.fields.span()[i],
                context: self.fields.context()[i],
            });
        }
        let mut field_inits = Soa::<FieldInitNode>::with_capacity(self.field_inits.len());
        for i in 0..self.field_inits.len() {
            field_inits.push(FieldInitNode {
                name: self.field_inits.name()[i],
                name_span: self.field_inits.name_span()[i],
                value: self.field_inits.value()[i],
                span: self.field_inits.span()[i],
                context: self.field_inits.context()[i],
            });
        }
        let mut map_entries = Soa::<MapEntryNode>::with_capacity(self.map_entries.len());
        for i in 0..self.map_entries.len() {
            map_entries.push(MapEntryNode {
                key: self.map_entries.key()[i],
                value: self.map_entries.value()[i],
                span: self.map_entries.span()[i],
                context: self.map_entries.context()[i],
            });
        }
        let mut variants = Soa::<VariantNode>::with_capacity(self.variants.len());
        for i in 0..self.variants.len() {
            variants.push(VariantNode {
                name: self.variants.name()[i],
                name_span: self.variants.name_span()[i],
                fields: self.variants.fields()[i],
                span: self.variants.span()[i],
                context: self.variants.context()[i],
            });
        }
        let mut field_pats = Soa::<FieldPatNode>::with_capacity(self.field_pats.len());
        for i in 0..self.field_pats.len() {
            field_pats.push(FieldPatNode {
                name: self.field_pats.name()[i],
                name_span: self.field_pats.name_span()[i],
                pat: self.field_pats.pat()[i],
                shorthand: self.field_pats.shorthand()[i],
                span: self.field_pats.span()[i],
                context: self.field_pats.context()[i],
            });
        }
        let mut patterns = Soa::<PatternNode>::with_capacity(self.patterns.len());
        for i in 0..self.patterns.len() {
            patterns.push(PatternNode {
                kind: self.patterns.kind()[i],
                span: self.patterns.span()[i],
                context: self.patterns.context()[i],
            });
        }
        let mut match_arms = Soa::<MatchArmNode>::with_capacity(self.match_arms.len());
        for i in 0..self.match_arms.len() {
            match_arms.push(MatchArmNode {
                pattern: self.match_arms.pattern()[i],
                guard: self.match_arms.guard()[i],
                body: self.match_arms.body()[i],
                span: self.match_arms.span()[i],
                context: self.match_arms.context()[i],
            });
        }
        let mut select_arms = Soa::<SelectArmNode>::with_capacity(self.select_arms.len());
        for i in 0..self.select_arms.len() {
            select_arms.push(SelectArmNode {
                kind: self.select_arms.kind()[i],
                body: self.select_arms.body()[i],
                span: self.select_arms.span()[i],
                context: self.select_arms.context()[i],
            });
        }
        let mut types = Soa::<TypeNode>::with_capacity(self.types.len());
        for i in 0..self.types.len() {
            types.push(TypeNode {
                kind: self.types.kind()[i],
                span: self.types.span()[i],
                context: self.types.context()[i],
            });
        }
        let mut stmts = Soa::<StmtNode>::with_capacity(self.stmts.len());
        for i in 0..self.stmts.len() {
            stmts.push(StmtNode {
                kind: self.stmts.kind()[i],
                span: self.stmts.span()[i],
                context: self.stmts.context()[i],
            });
        }
        let mut exprs = Soa::<ExprNode>::with_capacity(self.exprs.len());
        for i in 0..self.exprs.len() {
            exprs.push(ExprNode {
                kind: self.exprs.kind()[i],
                span: self.exprs.span()[i],
                context: self.exprs.context()[i],
            });
        }
        let mut quote_parts = Soa::<QuotePartNode>::with_capacity(self.quote_parts.len());
        for i in 0..self.quote_parts.len() {
            quote_parts.push(QuotePartNode {
                kind: self.quote_parts.kind()[i],
                span: self.quote_parts.span()[i],
                context: self.quote_parts.context()[i],
            });
        }
        Self {
            package_name: self.package_name,
            package_span: self.package_span,
            imports,
            packages: self.packages.clone(),
            expansion_file_origins: self.expansion_file_origins.clone(),
            attrs,
            attr_args,
            decls,
            params,
            bindings,
            type_params,
            assoc_type_decls,
            assoc_type_binds,
            fields,
            field_inits,
            map_entries,
            variants,
            field_pats,
            patterns,
            match_arms,
            select_arms,
            types,
            stmts,
            exprs,
            quote_parts,
            top_level: self.top_level.clone(),
            attr_lists: self.attr_lists.clone(),
            attr_arg_lists: self.attr_arg_lists.clone(),
            decl_lists: self.decl_lists.clone(),
            param_lists: self.param_lists.clone(),
            binding_lists: self.binding_lists.clone(),
            type_param_lists: self.type_param_lists.clone(),
            assoc_type_decl_lists: self.assoc_type_decl_lists.clone(),
            assoc_type_bind_lists: self.assoc_type_bind_lists.clone(),
            field_lists: self.field_lists.clone(),
            field_init_lists: self.field_init_lists.clone(),
            map_entry_lists: self.map_entry_lists.clone(),
            variant_lists: self.variant_lists.clone(),
            field_pat_lists: self.field_pat_lists.clone(),
            pattern_lists: self.pattern_lists.clone(),
            match_arm_lists: self.match_arm_lists.clone(),
            select_arm_lists: self.select_arm_lists.clone(),
            type_lists: self.type_lists.clone(),
            stmt_lists: self.stmt_lists.clone(),
            expr_lists: self.expr_lists.clone(),
            quote_part_lists: self.quote_part_lists.clone(),
        }
    }
}

impl Ast {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push_quote_part(
        &mut self,
        kind: QuotePartKind,
        span: Span,
        context: SyntaxContext,
    ) -> QuotePartId {
        let id = QuotePartId(self.quote_parts.len() as u32);
        self.quote_parts.push(QuotePartNode {
            kind,
            span,
            context,
        });
        id
    }

    pub fn push_quote_part_list(&mut self, items: &[QuotePartId]) -> IdxRange<QuotePartId> {
        let start = self.quote_part_lists.len() as u32;
        self.quote_part_lists.extend_from_slice(items);
        IdxRange::new(start, items.len() as u32)
    }

    #[inline]
    pub fn quote_part_slice(&self, range: IdxRange<QuotePartId>) -> &[QuotePartId] {
        &self.quote_part_lists[range.as_range()]
    }

    #[inline]
    pub fn quote_part_kind(&self, id: QuotePartId) -> QuotePartKind {
        self.quote_parts.kind()[id.index()]
    }

    #[inline]
    pub fn quote_part_span(&self, id: QuotePartId) -> Span {
        self.quote_parts.span()[id.index()]
    }

    #[inline]
    pub fn quote_part_context(&self, id: QuotePartId) -> SyntaxContext {
        self.quote_parts.context()[id.index()]
    }

    /// Records that a synthetic `FileId` created during macro or derive expansion
    /// originated from `call_site`, so per-file import lookups resolve against the
    /// originating source file's imports (including across nested expansions).
    pub fn record_expansion_file(&mut self, synthetic: FileId, call_site: FileId) {
        let root = self.resolve_origin_file(call_site);
        if synthetic != root {
            self.expansion_file_origins.insert(synthetic, root);
        }
    }

    /// Walks [`Self::expansion_file_origins`] to find the original user source [`FileId`]
    /// for `file` (returning `file` unchanged for non-synthetic files).
    pub fn resolve_origin_file(&self, mut file: FileId) -> FileId {
        for _ in 0..64 {
            match self.expansion_file_origins.get(&file).copied() {
                Some(parent) if parent != file => file = parent,
                _ => break,
            }
        }
        file
    }

    pub fn push_attr_arg(
        &mut self,
        key: Option<(Symbol, Span)>,
        value: ExprId,
        span: Span,
        context: SyntaxContext,
    ) -> AttrArgId {
        let id = AttrArgId(self.attr_args.len() as u32);
        self.attr_args.push(AttrArgNode {
            key,
            value,
            span,
            context,
        });
        id
    }

    pub fn push_attr(
        &mut self,
        pkg: Option<(Symbol, Span)>,
        name: Symbol,
        name_span: Span,
        kind: AttrKind,
        span: Span,
        context: SyntaxContext,
    ) -> AttrId {
        let id = AttrId(self.attrs.len() as u32);
        self.attrs.push(AttrNode {
            pkg,
            name,
            name_span,
            kind,
            span,
            context,
        });
        id
    }

    pub fn push_attr_list(&mut self, items: &[AttrId]) -> IdxRange<AttrId> {
        let start = self.attr_lists.len() as u32;
        self.attr_lists.extend_from_slice(items);
        IdxRange::new(start, items.len() as u32)
    }

    pub fn push_attr_arg_list(&mut self, items: &[AttrArgId]) -> IdxRange<AttrArgId> {
        let start = self.attr_arg_lists.len() as u32;
        self.attr_arg_lists.extend_from_slice(items);
        IdxRange::new(start, items.len() as u32)
    }

    #[inline]
    pub fn attr_slice(&self, range: IdxRange<AttrId>) -> &[AttrId] {
        &self.attr_lists[range.as_range()]
    }

    #[inline]
    pub fn attr_arg_slice(&self, range: IdxRange<AttrArgId>) -> &[AttrArgId] {
        &self.attr_arg_lists[range.as_range()]
    }

    /// Returns the argument list range if `id` is [`AttrKind::List`], else [`IdxRange::EMPTY`].
    #[inline]
    pub fn attr_args_range(&self, id: AttrId) -> IdxRange<AttrArgId> {
        match self.attrs.kind()[id.index()] {
            AttrKind::List(r) => r,
            AttrKind::Marker | AttrKind::NameValue(_) => IdxRange::EMPTY,
        }
    }

    /// If `arg_id` is a positional simple identifier (`Name`) or single-level qualified path
    /// (`pkg.Name`), returns `Some((pkg_opt, name, name_span))`.
    pub fn attr_arg_as_path(&self, arg_id: AttrArgId) -> Option<AttrArgPath> {
        if self.attr_args.key()[arg_id.index()].is_some() {
            return None;
        }
        let expr_id = self.attr_args.value()[arg_id.index()];
        match self.expr_kind(expr_id) {
            ExprKind::Ident(name) => Some((None, name, self.expr_span(expr_id))),
            ExprKind::Field {
                base,
                field,
                field_span,
            } => match self.expr_kind(base) {
                ExprKind::Ident(pkg) => {
                    Some((Some((pkg, self.expr_span(base))), field, field_span))
                }
                _ => None,
            },
            _ => None,
        }
    }

    /// Extracts all valid non-empty, NUL-free, whitespace-free, non-flag `#[link(name = "...")]`
    /// library names attached to `id` in declaration order.
    pub fn decl_link_libs(&self, id: DeclId, interner: &Interner) -> Vec<(Symbol, Span)> {
        let mut libs = Vec::new();
        for &aid in self.attr_slice(self.decl_attrs(id)) {
            if self.attrs.pkg()[aid.index()].is_some()
                || interner.resolve(self.attrs.name()[aid.index()]) != "link"
            {
                continue;
            }
            if let AttrKind::List(args) = self.attrs.kind()[aid.index()] {
                for &arg_id in self.attr_arg_slice(args) {
                    if let Some((key_sym, _)) = self.attr_args.key()[arg_id.index()]
                        && interner.resolve(key_sym) == "name"
                    {
                        let val_expr = self.attr_args.value()[arg_id.index()];
                        if let ExprKind::StrLit(val_sym) = self.expr_kind(val_expr) {
                            let val_span = self.expr_span(val_expr);
                            let s = interner.resolve(val_sym);
                            if !s.is_empty()
                                && !s.contains('\0')
                                && !s.starts_with('-')
                                && !s.bytes().any(|b| b <= 0x20 || b == 0x7f)
                            {
                                libs.push((val_sym, val_span));
                            }
                        }
                    }
                }
            }
        }
        libs
    }

    /// Extracts the first valid non-empty, NUL-free, whitespace-free `#[link_name = "..."]`
    /// C symbol override attached to `id`, if present.
    pub fn decl_link_name(&self, id: DeclId, interner: &Interner) -> Option<(Symbol, Span)> {
        for &aid in self.attr_slice(self.decl_attrs(id)) {
            if self.attrs.pkg()[aid.index()].is_some()
                || interner.resolve(self.attrs.name()[aid.index()]) != "link_name"
            {
                continue;
            }
            if let AttrKind::NameValue(expr_id) = self.attrs.kind()[aid.index()]
                && let ExprKind::StrLit(value) = self.expr_kind(expr_id)
            {
                let value_span = self.expr_span(expr_id);
                let s = interner.resolve(value);
                if !s.is_empty() && !s.contains('\0') && !s.bytes().any(|b| b <= 0x20 || b == 0x7f)
                {
                    return Some((value, value_span));
                }
            }
        }
        None
    }

    pub fn push_import(
        &mut self,
        alias: Option<Symbol>,
        alias_span: Span,
        path: Symbol,
        path_span: Span,
        span: Span,
        context: SyntaxContext,
    ) -> ImportId {
        let id = ImportId(self.imports.len() as u32);
        self.imports.push(ImportNode {
            alias,
            alias_span,
            path,
            path_span,
            span,
            context,
        });
        id
    }

    pub fn push_map_entry(
        &mut self,
        key: ExprId,
        value: ExprId,
        span: Span,
        context: SyntaxContext,
    ) -> MapEntryId {
        let id = MapEntryId(self.map_entries.len() as u32);
        self.map_entries.push(MapEntryNode {
            key,
            value,
            span,
            context,
        });
        id
    }

    pub fn push_map_entry_list(&mut self, items: &[MapEntryId]) -> IdxRange<MapEntryId> {
        let start = self.map_entry_lists.len() as u32;
        self.map_entry_lists.extend_from_slice(items);
        IdxRange::new(start, items.len() as u32)
    }

    #[inline]
    pub fn map_entry_slice(&self, range: IdxRange<MapEntryId>) -> &[MapEntryId] {
        &self.map_entry_lists[range.as_range()]
    }

    pub fn push_decl(&mut self, kind: DeclKind, span: Span, context: SyntaxContext) -> DeclId {
        self.push_decl_with_attrs(kind, IdxRange::EMPTY, span, context)
    }

    pub fn push_decl_with_attrs(
        &mut self,
        kind: DeclKind,
        attrs: IdxRange<AttrId>,
        span: Span,
        context: SyntaxContext,
    ) -> DeclId {
        let id = DeclId(self.decls.len() as u32);
        self.decls.push(DeclNode {
            kind,
            attrs,
            span,
            context,
        });
        id
    }

    pub fn push_param(
        &mut self,
        name: Symbol,
        name_span: Span,
        ty: TypeId,
        is_variadic: bool,
        span: Span,
        context: SyntaxContext,
    ) -> ParamId {
        let id = ParamId(self.params.len() as u32);
        self.params.push(ParamNode {
            name,
            name_span,
            ty,
            is_variadic,
            span,
            context,
        });
        id
    }

    pub fn push_binding(&mut self, name: Symbol, span: Span, context: SyntaxContext) -> BindingId {
        let id = BindingId(self.bindings.len() as u32);
        self.bindings.push(BindingNode {
            name,
            span,
            context,
        });
        id
    }

    pub fn push_type_param(
        &mut self,
        name: Symbol,
        name_span: Span,
        bounds: IdxRange<TypeId>,
        span: Span,
        context: SyntaxContext,
    ) -> TypeParamId {
        let id = TypeParamId(self.type_params.len() as u32);
        self.type_params.push(TypeParamNode {
            name,
            name_span,
            bounds,
            span,
            context,
        });
        id
    }

    pub fn push_assoc_type_decl(
        &mut self,
        name: Symbol,
        name_span: Span,
        span: Span,
        context: SyntaxContext,
    ) -> AssocTypeDeclId {
        let id = AssocTypeDeclId(self.assoc_type_decls.len() as u32);
        self.assoc_type_decls.push(AssocTypeDeclNode {
            name,
            name_span,
            span,
            context,
        });
        id
    }

    pub fn push_assoc_type_bind(
        &mut self,
        name: Symbol,
        name_span: Span,
        ty: TypeId,
        span: Span,
        context: SyntaxContext,
    ) -> AssocTypeBindId {
        let id = AssocTypeBindId(self.assoc_type_binds.len() as u32);
        self.assoc_type_binds.push(AssocTypeBindNode {
            name,
            name_span,
            ty,
            span,
            context,
        });
        id
    }

    pub fn push_field(
        &mut self,
        name: Symbol,
        name_span: Span,
        ty: TypeId,
        span: Span,
        context: SyntaxContext,
    ) -> FieldId {
        self.push_field_with_attrs(name, name_span, ty, IdxRange::EMPTY, span, context)
    }

    pub fn push_field_with_attrs(
        &mut self,
        name: Symbol,
        name_span: Span,
        ty: TypeId,
        attrs: IdxRange<AttrId>,
        span: Span,
        context: SyntaxContext,
    ) -> FieldId {
        let id = FieldId(self.fields.len() as u32);
        self.fields.push(FieldNode {
            name,
            name_span,
            ty,
            attrs,
            span,
            context,
        });
        id
    }

    pub fn push_field_init(
        &mut self,
        name: Symbol,
        name_span: Span,
        value: ExprId,
        span: Span,
        context: SyntaxContext,
    ) -> FieldInitId {
        let id = FieldInitId(self.field_inits.len() as u32);
        self.field_inits.push(FieldInitNode {
            name,
            name_span,
            value,
            span,
            context,
        });
        id
    }

    pub fn push_variant(
        &mut self,
        name: Symbol,
        name_span: Span,
        fields: IdxRange<TypeId>,
        span: Span,
        context: SyntaxContext,
    ) -> VariantId {
        let id = VariantId(self.variants.len() as u32);
        self.variants.push(VariantNode {
            name,
            name_span,
            fields,
            span,
            context,
        });
        id
    }

    pub fn push_field_pat(
        &mut self,
        name: Symbol,
        name_span: Span,
        pat: PatternId,
        shorthand: bool,
        span: Span,
        context: SyntaxContext,
    ) -> FieldPatId {
        let id = FieldPatId(self.field_pats.len() as u32);
        self.field_pats.push(FieldPatNode {
            name,
            name_span,
            pat,
            shorthand,
            span,
            context,
        });
        id
    }

    pub fn push_pattern(
        &mut self,
        kind: PatternKind,
        span: Span,
        context: SyntaxContext,
    ) -> PatternId {
        let id = PatternId(self.patterns.len() as u32);
        self.patterns.push(PatternNode {
            kind,
            span,
            context,
        });
        id
    }

    pub fn push_match_arm(
        &mut self,
        pattern: PatternId,
        guard: Option<ExprId>,
        body: StmtId,
        span: Span,
        context: SyntaxContext,
    ) -> MatchArmId {
        let id = MatchArmId(self.match_arms.len() as u32);
        self.match_arms.push(MatchArmNode {
            pattern,
            guard,
            body,
            span,
            context,
        });
        id
    }

    pub fn push_select_arm(
        &mut self,
        kind: SelectArmKind,
        body: StmtId,
        span: Span,
        context: SyntaxContext,
    ) -> SelectArmId {
        let id = SelectArmId(self.select_arms.len() as u32);
        self.select_arms.push(SelectArmNode {
            kind,
            body,
            span,
            context,
        });
        id
    }

    pub fn push_select_arm_list(&mut self, items: &[SelectArmId]) -> IdxRange<SelectArmId> {
        let start = self.select_arm_lists.len() as u32;
        self.select_arm_lists.extend_from_slice(items);
        IdxRange::new(start, items.len() as u32)
    }

    #[inline]
    pub fn select_arm_slice(&self, range: IdxRange<SelectArmId>) -> &[SelectArmId] {
        &self.select_arm_lists[range.as_range()]
    }

    pub fn push_type(&mut self, kind: TypeKind, span: Span, context: SyntaxContext) -> TypeId {
        let id = TypeId(self.types.len() as u32);
        self.types.push(TypeNode {
            kind,
            span,
            context,
        });
        id
    }

    pub fn push_stmt(&mut self, kind: StmtKind, span: Span, context: SyntaxContext) -> StmtId {
        let id = StmtId(self.stmts.len() as u32);
        self.stmts.push(StmtNode {
            kind,
            span,
            context,
        });
        id
    }

    pub fn push_expr(&mut self, kind: ExprKind, span: Span, context: SyntaxContext) -> ExprId {
        let id = ExprId(self.exprs.len() as u32);
        self.exprs.push(ExprNode {
            kind,
            span,
            context,
        });
        id
    }

    pub fn push_decl_list(&mut self, items: &[DeclId]) -> IdxRange<DeclId> {
        let start = self.decl_lists.len() as u32;
        self.decl_lists.extend_from_slice(items);
        IdxRange::new(start, items.len() as u32)
    }

    pub fn push_param_list(&mut self, items: &[ParamId]) -> IdxRange<ParamId> {
        let start = self.param_lists.len() as u32;
        self.param_lists.extend_from_slice(items);
        IdxRange::new(start, items.len() as u32)
    }

    pub fn push_binding_list(&mut self, items: &[BindingId]) -> IdxRange<BindingId> {
        let start = self.binding_lists.len() as u32;
        self.binding_lists.extend_from_slice(items);
        IdxRange::new(start, items.len() as u32)
    }

    pub fn push_type_param_list(&mut self, items: &[TypeParamId]) -> IdxRange<TypeParamId> {
        let start = self.type_param_lists.len() as u32;
        self.type_param_lists.extend_from_slice(items);
        IdxRange::new(start, items.len() as u32)
    }

    pub fn push_assoc_type_decl_list(
        &mut self,
        items: &[AssocTypeDeclId],
    ) -> IdxRange<AssocTypeDeclId> {
        let start = self.assoc_type_decl_lists.len() as u32;
        self.assoc_type_decl_lists.extend_from_slice(items);
        IdxRange::new(start, items.len() as u32)
    }

    pub fn push_assoc_type_bind_list(
        &mut self,
        items: &[AssocTypeBindId],
    ) -> IdxRange<AssocTypeBindId> {
        let start = self.assoc_type_bind_lists.len() as u32;
        self.assoc_type_bind_lists.extend_from_slice(items);
        IdxRange::new(start, items.len() as u32)
    }

    pub fn push_field_list(&mut self, items: &[FieldId]) -> IdxRange<FieldId> {
        let start = self.field_lists.len() as u32;
        self.field_lists.extend_from_slice(items);
        IdxRange::new(start, items.len() as u32)
    }

    pub fn push_field_init_list(&mut self, items: &[FieldInitId]) -> IdxRange<FieldInitId> {
        let start = self.field_init_lists.len() as u32;
        self.field_init_lists.extend_from_slice(items);
        IdxRange::new(start, items.len() as u32)
    }

    pub fn push_variant_list(&mut self, items: &[VariantId]) -> IdxRange<VariantId> {
        let start = self.variant_lists.len() as u32;
        self.variant_lists.extend_from_slice(items);
        IdxRange::new(start, items.len() as u32)
    }

    pub fn push_field_pat_list(&mut self, items: &[FieldPatId]) -> IdxRange<FieldPatId> {
        let start = self.field_pat_lists.len() as u32;
        self.field_pat_lists.extend_from_slice(items);
        IdxRange::new(start, items.len() as u32)
    }

    pub fn push_pattern_list(&mut self, items: &[PatternId]) -> IdxRange<PatternId> {
        let start = self.pattern_lists.len() as u32;
        self.pattern_lists.extend_from_slice(items);
        IdxRange::new(start, items.len() as u32)
    }

    pub fn push_match_arm_list(&mut self, items: &[MatchArmId]) -> IdxRange<MatchArmId> {
        let start = self.match_arm_lists.len() as u32;
        self.match_arm_lists.extend_from_slice(items);
        IdxRange::new(start, items.len() as u32)
    }

    pub fn push_type_list(&mut self, items: &[TypeId]) -> IdxRange<TypeId> {
        let start = self.type_lists.len() as u32;
        self.type_lists.extend_from_slice(items);
        IdxRange::new(start, items.len() as u32)
    }

    pub fn push_stmt_list(&mut self, items: &[StmtId]) -> IdxRange<StmtId> {
        let start = self.stmt_lists.len() as u32;
        self.stmt_lists.extend_from_slice(items);
        IdxRange::new(start, items.len() as u32)
    }

    pub fn push_expr_list(&mut self, items: &[ExprId]) -> IdxRange<ExprId> {
        let start = self.expr_lists.len() as u32;
        self.expr_lists.extend_from_slice(items);
        IdxRange::new(start, items.len() as u32)
    }

    #[inline]
    pub fn decl_kind(&self, id: DeclId) -> DeclKind {
        self.decls.kind()[id.index()]
    }

    #[inline]
    pub fn decl_attrs(&self, id: DeclId) -> IdxRange<AttrId> {
        self.decls.attrs()[id.index()]
    }

    #[inline]
    pub fn field_attrs(&self, id: FieldId) -> IdxRange<AttrId> {
        self.fields.attrs()[id.index()]
    }

    #[inline]
    pub fn decl_span(&self, id: DeclId) -> Span {
        self.decls.span()[id.index()]
    }

    #[inline]
    pub fn decl_context(&self, id: DeclId) -> SyntaxContext {
        self.decls.context()[id.index()]
    }

    #[inline]
    pub fn pattern_kind(&self, id: PatternId) -> PatternKind {
        self.patterns.kind()[id.index()]
    }

    #[inline]
    pub fn pattern_span(&self, id: PatternId) -> Span {
        self.patterns.span()[id.index()]
    }

    #[inline]
    pub fn pattern_context(&self, id: PatternId) -> SyntaxContext {
        self.patterns.context()[id.index()]
    }

    #[inline]
    pub fn type_kind(&self, id: TypeId) -> TypeKind {
        self.types.kind()[id.index()]
    }

    #[inline]
    pub fn type_span(&self, id: TypeId) -> Span {
        self.types.span()[id.index()]
    }

    #[inline]
    pub fn type_context(&self, id: TypeId) -> SyntaxContext {
        self.types.context()[id.index()]
    }

    #[inline]
    pub fn stmt_kind(&self, id: StmtId) -> StmtKind {
        self.stmts.kind()[id.index()]
    }

    #[inline]
    pub fn stmt_span(&self, id: StmtId) -> Span {
        self.stmts.span()[id.index()]
    }

    #[inline]
    pub fn stmt_context(&self, id: StmtId) -> SyntaxContext {
        self.stmts.context()[id.index()]
    }

    #[inline]
    pub fn expr_kind(&self, id: ExprId) -> ExprKind {
        self.exprs.kind()[id.index()]
    }

    #[inline]
    pub fn expr_span(&self, id: ExprId) -> Span {
        self.exprs.span()[id.index()]
    }

    #[inline]
    pub fn expr_context(&self, id: ExprId) -> SyntaxContext {
        self.exprs.context()[id.index()]
    }

    #[inline]
    pub fn decl_slice(&self, range: IdxRange<DeclId>) -> &[DeclId] {
        &self.decl_lists[range.as_range()]
    }

    #[inline]
    pub fn param_slice(&self, range: IdxRange<ParamId>) -> &[ParamId] {
        &self.param_lists[range.as_range()]
    }

    #[inline]
    pub fn binding_slice(&self, range: IdxRange<BindingId>) -> &[BindingId] {
        &self.binding_lists[range.as_range()]
    }

    #[inline]
    pub fn type_param_slice(&self, range: IdxRange<TypeParamId>) -> &[TypeParamId] {
        &self.type_param_lists[range.as_range()]
    }

    #[inline]
    pub fn assoc_type_decl_slice(&self, range: IdxRange<AssocTypeDeclId>) -> &[AssocTypeDeclId] {
        &self.assoc_type_decl_lists[range.as_range()]
    }

    #[inline]
    pub fn assoc_type_bind_slice(&self, range: IdxRange<AssocTypeBindId>) -> &[AssocTypeBindId] {
        &self.assoc_type_bind_lists[range.as_range()]
    }

    #[inline]
    pub fn field_slice(&self, range: IdxRange<FieldId>) -> &[FieldId] {
        &self.field_lists[range.as_range()]
    }

    #[inline]
    pub fn field_init_slice(&self, range: IdxRange<FieldInitId>) -> &[FieldInitId] {
        &self.field_init_lists[range.as_range()]
    }

    #[inline]
    pub fn variant_slice(&self, range: IdxRange<VariantId>) -> &[VariantId] {
        &self.variant_lists[range.as_range()]
    }

    #[inline]
    pub fn field_pat_slice(&self, range: IdxRange<FieldPatId>) -> &[FieldPatId] {
        &self.field_pat_lists[range.as_range()]
    }

    #[inline]
    pub fn pattern_slice(&self, range: IdxRange<PatternId>) -> &[PatternId] {
        &self.pattern_lists[range.as_range()]
    }

    #[inline]
    pub fn match_arm_slice(&self, range: IdxRange<MatchArmId>) -> &[MatchArmId] {
        &self.match_arm_lists[range.as_range()]
    }

    #[inline]
    pub fn type_slice(&self, range: IdxRange<TypeId>) -> &[TypeId] {
        &self.type_lists[range.as_range()]
    }

    #[inline]
    pub fn stmt_slice(&self, range: IdxRange<StmtId>) -> &[StmtId] {
        &self.stmt_lists[range.as_range()]
    }

    #[inline]
    pub fn expr_slice(&self, range: IdxRange<ExprId>) -> &[ExprId] {
        &self.expr_lists[range.as_range()]
    }

    /// Formats the AST deterministically for debugging and snapshot testing.
    pub fn format(&self, interner: &Interner) -> String {
        let mut out = String::new();
        if self.packages.len() > 1 {
            for pkg in &self.packages {
                let name = pkg.name.map(|s| interner.resolve(s)).unwrap_or("<missing>");
                let _ = writeln!(out, "Package {name} ({})", pkg.import_path);
                for &imp in &pkg.imports {
                    self.fmt_import(imp, interner, 1, &mut out);
                }
                for &decl_id in &pkg.decls {
                    self.fmt_decl(decl_id, interner, 1, &mut out);
                }
            }
            return out;
        }
        match self.package_name {
            Some(pkg) => {
                let _ = writeln!(out, "Package {}", interner.resolve(pkg));
            }
            None => {
                let _ = writeln!(out, "Package <missing>");
            }
        }
        if let Some(unit) = self.packages.first() {
            for &imp in &unit.imports {
                self.fmt_import(imp, interner, 1, &mut out);
            }
        }
        for &decl_id in &self.top_level {
            self.fmt_decl(decl_id, interner, 1, &mut out);
        }
        out
    }

    fn fmt_import(&self, id: ImportId, interner: &Interner, indent: usize, out: &mut String) {
        let pad = "  ".repeat(indent);
        let path = interner.resolve(self.imports.path()[id.index()]);
        if let Some(alias) = self.imports.alias()[id.index()] {
            let _ = writeln!(out, "{pad}Import {} \"{path}\"", interner.resolve(alias));
        } else {
            let _ = writeln!(out, "{pad}Import \"{path}\"");
        }
    }

    fn fmt_type_params_inline(&self, range: IdxRange<TypeParamId>, interner: &Interner) -> String {
        if range.is_empty() {
            return String::new();
        }
        let parts: Vec<String> = self
            .type_param_slice(range)
            .iter()
            .map(|&tpid| {
                let name = interner.resolve(self.type_params.name()[tpid.index()]);
                let bounds = self.type_params.bounds()[tpid.index()];
                if bounds.is_empty() {
                    name.to_owned()
                } else {
                    let bs: Vec<String> = self
                        .type_slice(bounds)
                        .iter()
                        .map(|&b| self.fmt_type_inline(b, interner))
                        .collect();
                    format!("{name} {}", bs.join(" + "))
                }
            })
            .collect();
        format!("[{}]", parts.join(", "))
    }

    /// Formats a type node in Mink source syntax (used by macro introspection APIs).
    pub fn format_type(&self, id: TypeId, interner: &Interner) -> String {
        self.fmt_type_inline(id, interner)
    }

    /// Formats an expression node in Mink source syntax (used by `ast_text`).
    pub fn format_expr_source(&self, id: ExprId, interner: &Interner) -> String {
        self.format_expr_source_inner(id, interner, false)
    }

    fn format_expr_source_inner(
        &self,
        id: ExprId,
        interner: &Interner,
        disallow_struct_lit: bool,
    ) -> String {
        match self.expr_kind(id) {
            ExprKind::IntLit(v) => v.to_string(),
            ExprKind::FloatLit(bits) => {
                let v = f64::from_bits(bits);
                if v.fract() == 0.0 && v.is_finite() {
                    format!("{v:.1}")
                } else {
                    format!("{v}")
                }
            }
            ExprKind::BoolLit(v) => v.to_string(),
            ExprKind::RuneLit(cp) => format_rune_lit(cp),
            ExprKind::StrLit(sym) => format!("{:?}", interner.resolve(sym)),
            ExprKind::Ident(sym) => interner.resolve(sym).to_owned(),
            ExprKind::SelfValue => "self".to_owned(),
            ExprKind::SelfType => "Self".to_owned(),
            ExprKind::GenericInst { base, args } => {
                let parts: Vec<String> = self
                    .type_slice(args)
                    .iter()
                    .map(|&t| self.fmt_type_inline(t, interner))
                    .collect();
                format!(
                    "{}[{}]",
                    self.format_expr_source_inner(base, interner, disallow_struct_lit),
                    parts.join(", ")
                )
            }
            ExprKind::Tuple(elems) => {
                let items = self.expr_slice(elems);
                match items.len() {
                    0 => "()".to_owned(),
                    1 => format!(
                        "({},)",
                        self.format_expr_source_inner(items[0], interner, false)
                    ),
                    _ => {
                        let parts: Vec<String> = items
                            .iter()
                            .map(|&e| self.format_expr_source_inner(e, interner, false))
                            .collect();
                        format!("({})", parts.join(", "))
                    }
                }
            }
            ExprKind::StructLit {
                pkg,
                name,
                type_args,
                fields,
                ..
            } => {
                let mut head = match pkg {
                    Some((ps, _)) => format!("{}.{}", interner.resolve(ps), interner.resolve(name)),
                    None => interner.resolve(name).to_owned(),
                };
                if !type_args.is_empty() {
                    let parts: Vec<String> = self
                        .type_slice(type_args)
                        .iter()
                        .map(|&t| self.fmt_type_inline(t, interner))
                        .collect();
                    let _ = write!(head, "[{}]", parts.join(", "));
                }
                let fparts: Vec<String> = self
                    .field_init_slice(fields)
                    .iter()
                    .map(|&fid| {
                        let fnm = interner.resolve(self.field_inits.name()[fid.index()]);
                        let fval = self.format_expr_source_inner(
                            self.field_inits.value()[fid.index()],
                            interner,
                            false,
                        );
                        format!("{fnm}: {fval}")
                    })
                    .collect();
                let lit = format!("{head}{{{}}}", fparts.join(", "));
                if disallow_struct_lit {
                    format!("({lit})")
                } else {
                    lit
                }
            }
            ExprKind::SliceLit { elem_ty, elems } => {
                let parts: Vec<String> = self
                    .expr_slice(elems)
                    .iter()
                    .map(|&e| self.format_expr_source_inner(e, interner, false))
                    .collect();
                format!(
                    "[]{}{{{}}}",
                    self.fmt_type_inline(elem_ty, interner),
                    parts.join(", ")
                )
            }
            ExprKind::ArrayLit {
                len,
                elem_ty,
                elems,
            } => {
                let len_s = match len {
                    Some(n) => self.format_expr_source_inner(n, interner, false),
                    None => "...".to_owned(),
                };
                let parts: Vec<String> = self
                    .expr_slice(elems)
                    .iter()
                    .map(|&e| self.format_expr_source_inner(e, interner, false))
                    .collect();
                format!(
                    "[{len_s}]{}{{{}}}",
                    self.fmt_type_inline(elem_ty, interner),
                    parts.join(", ")
                )
            }
            ExprKind::ArrayRepeat { value, len } => format!(
                "[{}; {}]",
                self.format_expr_source_inner(value, interner, false),
                self.format_expr_source_inner(len, interner, false)
            ),
            ExprKind::MapLit {
                key_ty,
                val_ty,
                entries,
            } => {
                let parts: Vec<String> = self
                    .map_entry_slice(entries)
                    .iter()
                    .map(|&eid| {
                        let k = self.format_expr_source_inner(
                            self.map_entries.key()[eid.index()],
                            interner,
                            false,
                        );
                        let v = self.format_expr_source_inner(
                            self.map_entries.value()[eid.index()],
                            interner,
                            false,
                        );
                        format!("{k}: {v}")
                    })
                    .collect();
                format!(
                    "map[{}]{}{{{}}}",
                    self.fmt_type_inline(key_ty, interner),
                    self.fmt_type_inline(val_ty, interner),
                    parts.join(", ")
                )
            }
            ExprKind::Make { ty, cap } => {
                if let Some(c) = cap {
                    format!(
                        "make({}, {})",
                        self.fmt_type_inline(ty, interner),
                        self.format_expr_source_inner(c, interner, false)
                    )
                } else {
                    format!("make({})", self.fmt_type_inline(ty, interner))
                }
            }
            ExprKind::Index { base, index } => format!(
                "{}[{}]",
                self.format_expr_source_inner(base, interner, disallow_struct_lit),
                self.format_expr_source_inner(index, interner, false)
            ),
            ExprKind::Slice { base, low, high } => {
                let lo = low
                    .map(|e| self.format_expr_source_inner(e, interner, false))
                    .unwrap_or_default();
                let hi = high
                    .map(|e| self.format_expr_source_inner(e, interner, false))
                    .unwrap_or_default();
                format!(
                    "{}[{lo}:{hi}]",
                    self.format_expr_source_inner(base, interner, disallow_struct_lit)
                )
            }
            ExprKind::Field { base, field, .. } => format!(
                "{}.{}",
                self.format_expr_source_inner(base, interner, disallow_struct_lit),
                interner.resolve(field)
            ),
            ExprKind::TupleIndex { base, index, .. } => {
                let base_s = self.format_expr_source_inner(base, interner, disallow_struct_lit);
                if matches!(self.expr_kind(base), ExprKind::TupleIndex { .. }) {
                    format!("({base_s}).{index}")
                } else {
                    format!("{base_s}.{index}")
                }
            }
            ExprKind::MethodCall {
                receiver,
                method,
                type_args,
                args,
                ..
            } => {
                let parts: Vec<String> = self
                    .expr_slice(args)
                    .iter()
                    .map(|&a| self.format_expr_source_inner(a, interner, false))
                    .collect();
                if type_args.is_empty() {
                    format!(
                        "{}.{}({})",
                        self.format_expr_source_inner(receiver, interner, disallow_struct_lit),
                        interner.resolve(method),
                        parts.join(", ")
                    )
                } else {
                    let tparts: Vec<String> = self
                        .type_slice(type_args)
                        .iter()
                        .map(|&t| self.fmt_type_inline(t, interner))
                        .collect();
                    format!(
                        "{}.{}[{}]({})",
                        self.format_expr_source_inner(receiver, interner, disallow_struct_lit),
                        interner.resolve(method),
                        tparts.join(", "),
                        parts.join(", ")
                    )
                }
            }
            ExprKind::Unary { op, operand } => format!(
                "({}{})",
                op.as_str(),
                self.format_expr_source_inner(operand, interner, disallow_struct_lit)
            ),
            ExprKind::Binary { op, lhs, rhs } => format!(
                "({} {} {})",
                self.format_expr_source_inner(lhs, interner, disallow_struct_lit),
                op.as_str(),
                self.format_expr_source_inner(rhs, interner, disallow_struct_lit)
            ),
            ExprKind::Call { callee, args } => {
                let parts: Vec<String> = self
                    .expr_slice(args)
                    .iter()
                    .map(|&a| self.format_expr_source_inner(a, interner, false))
                    .collect();
                format!(
                    "{}({})",
                    self.format_expr_source_inner(callee, interner, disallow_struct_lit),
                    parts.join(", ")
                )
            }
            ExprKind::TypeConv { ty, args } => {
                let parts: Vec<String> = self
                    .expr_slice(args)
                    .iter()
                    .map(|&a| self.format_expr_source_inner(a, interner, false))
                    .collect();
                let ty_s = self.fmt_type_inline(ty, interner);
                if matches!(self.type_kind(ty), TypeKind::Ptr(_) | TypeKind::Func { .. }) {
                    format!("({ty_s})({})", parts.join(", "))
                } else {
                    format!("{ty_s}({})", parts.join(", "))
                }
            }
            ExprKind::Closure {
                params,
                return_type,
                body,
            } => {
                let parts: Vec<String> = self
                    .param_slice(params)
                    .iter()
                    .map(|&pid| {
                        let pname = interner.resolve(self.params.name()[pid.index()]);
                        let pty = self.fmt_type_inline(self.params.ty()[pid.index()], interner);
                        if self.params.is_variadic()[pid.index()] {
                            format!("{pname} ...{pty}")
                        } else {
                            format!("{pname} {pty}")
                        }
                    })
                    .collect();
                let body_src = self.format_stmt_source(body, interner);
                match return_type {
                    Some(rt) => format!(
                        "fn({}) {} {body_src}",
                        parts.join(", "),
                        self.fmt_type_inline(rt, interner)
                    ),
                    None => format!("fn({}) {body_src}", parts.join(", ")),
                }
            }
            ExprKind::MacroCall {
                pkg, name, args, ..
            } => {
                let qname = match pkg {
                    Some((ps, _)) => format!("{}.{}", interner.resolve(ps), interner.resolve(name)),
                    None => interner.resolve(name).to_owned(),
                };
                let parts: Vec<String> = self
                    .expr_slice(args)
                    .iter()
                    .map(|&a| self.format_expr_source_inner(a, interner, false))
                    .collect();
                format!("{qname}!({})", parts.join(", "))
            }
            ExprKind::Quote { kind, parts } => {
                let mut out = format!("{} {{", kind.as_str());
                let pids = self.quote_part_slice(parts);
                for (idx, &pid) in pids.iter().enumerate() {
                    match self.quote_part_kind(pid) {
                        QuotePartKind::Literal(sym) => {
                            escape_quote_literal_dollars(interner.resolve(sym), &mut out);
                        }
                        QuotePartKind::Unquote(expr) => {
                            let next_starts_ident = pids.get(idx + 1).is_some_and(|&next_pid| {
                                matches!(
                                    self.quote_part_kind(next_pid),
                                    QuotePartKind::Literal(nsym)
                                        if interner
                                            .resolve(nsym)
                                            .as_bytes()
                                            .first()
                                            .is_some_and(|&b| b.is_ascii_alphanumeric() || b == b'_')
                                )
                            });
                            if let ExprKind::Ident(sym) = self.expr_kind(expr)
                                && !next_starts_ident
                            {
                                out.push('$');
                                out.push_str(interner.resolve(sym));
                            } else {
                                out.push_str("$(");
                                out.push_str(&self.format_expr_source_inner(expr, interner, false));
                                out.push(')');
                            }
                        }
                    }
                }
                out.push('}');
                if disallow_struct_lit {
                    format!("({out})")
                } else {
                    out
                }
            }
            ExprKind::Recv(inner) => format!(
                "(<-{})",
                self.format_expr_source_inner(inner, interner, disallow_struct_lit)
            ),
            ExprKind::Try(inner) => format!(
                "{}?",
                self.format_expr_source_inner(inner, interner, disallow_struct_lit)
            ),
            ExprKind::Spread(inner) => format!(
                "{}...",
                self.format_expr_source_inner(inner, interner, disallow_struct_lit)
            ),
            ExprKind::Error => "<error>".to_owned(),
        }
    }

    /// Formats a single attribute argument node in Mink source syntax.
    pub fn format_attr_arg_source(&self, id: AttrArgId, interner: &Interner) -> String {
        let val = self.format_expr_source(self.attr_args.value()[id.index()], interner);
        if let Some((key, _)) = self.attr_args.key()[id.index()] {
            format!("{} = {val}", interner.resolve(key))
        } else {
            val
        }
    }

    /// Formats an attribute node in Mink source syntax (e.g. `#[pkg.MyAttr(a, k = "v")]`).
    pub fn format_attr_source(&self, id: AttrId, interner: &Interner) -> String {
        let name = interner.resolve(self.attrs.name()[id.index()]);
        let qname = match self.attrs.pkg()[id.index()] {
            Some((ps, _)) => format!("{}.{name}", interner.resolve(ps)),
            None => name.to_owned(),
        };
        match self.attrs.kind()[id.index()] {
            AttrKind::Marker => format!("#[{qname}]"),
            AttrKind::NameValue(expr_id) => {
                format!(
                    "#[{qname} = {}]",
                    self.format_expr_source(expr_id, interner)
                )
            }
            AttrKind::List(args) => {
                let parts: Vec<String> = self
                    .attr_arg_slice(args)
                    .iter()
                    .map(|&arg_id| self.format_attr_arg_source(arg_id, interner))
                    .collect();
                format!("#[{qname}({})]", parts.join(", "))
            }
        }
    }

    fn format_expr_no_struct_lit(&self, id: ExprId, interner: &Interner) -> String {
        self.format_expr_source_inner(id, interner, true)
    }

    /// Formats a statement node in valid, re-parseable Mink source syntax (used by `ast_text`).
    pub fn format_stmt_source(&self, id: StmtId, interner: &Interner) -> String {
        let mut out = String::new();
        self.fmt_stmt_source_indented(id, interner, 0, &mut out);
        out
    }

    fn fmt_stmt_source_indented(
        &self,
        id: StmtId,
        interner: &Interner,
        indent: usize,
        out: &mut String,
    ) {
        self.fmt_stmt_source_inner(id, interner, indent, false, out);
    }

    fn fmt_stmt_source_inner(
        &self,
        id: StmtId,
        interner: &Interner,
        indent: usize,
        disallow_struct_lit: bool,
        out: &mut String,
    ) {
        let pad = "    ".repeat(indent);
        let inner_pad = "    ".repeat(indent + 1);
        match self.stmt_kind(id) {
            StmtKind::ShortVarDecl { name, init, .. } => {
                let _ = write!(
                    out,
                    "{} := {}",
                    interner.resolve(name),
                    self.format_expr_source_inner(init, interner, disallow_struct_lit)
                );
            }
            StmtKind::MultiShortVarDecl { names, values } => {
                let lhs: Vec<&str> = self
                    .binding_slice(names)
                    .iter()
                    .map(|&bid| interner.resolve(self.bindings.name()[bid.index()]))
                    .collect();
                let rhs: Vec<String> = self
                    .expr_slice(values)
                    .iter()
                    .map(|&e| self.format_expr_source_inner(e, interner, disallow_struct_lit))
                    .collect();
                let _ = write!(out, "{} := {}", lhs.join(", "), rhs.join(", "));
            }
            StmtKind::VarDecl { name, ty, init, .. } => {
                let _ = write!(
                    out,
                    "var {} {}",
                    interner.resolve(name),
                    self.fmt_type_inline(ty, interner)
                );
                if let Some(e) = init {
                    let _ = write!(out, " = {}", self.format_expr_source(e, interner));
                }
            }
            StmtKind::Const {
                name, ty, value, ..
            } => {
                let _ = write!(out, "const {}", interner.resolve(name));
                if let Some(t) = ty {
                    let _ = write!(out, " {}", self.fmt_type_inline(t, interner));
                }
                let _ = write!(out, " = {}", self.format_expr_source(value, interner));
            }
            StmtKind::Assign { target, value } => {
                let _ = write!(
                    out,
                    "{} = {}",
                    self.format_expr_source_inner(target, interner, disallow_struct_lit),
                    self.format_expr_source_inner(value, interner, disallow_struct_lit)
                );
            }
            StmtKind::MultiAssign { targets, values } => {
                let lhs: Vec<String> = self
                    .expr_slice(targets)
                    .iter()
                    .map(|&e| self.format_expr_source_inner(e, interner, disallow_struct_lit))
                    .collect();
                let rhs: Vec<String> = self
                    .expr_slice(values)
                    .iter()
                    .map(|&e| self.format_expr_source_inner(e, interner, disallow_struct_lit))
                    .collect();
                let _ = write!(out, "{} = {}", lhs.join(", "), rhs.join(", "));
            }
            StmtKind::CompoundAssign { op, target, value } => {
                let _ = write!(
                    out,
                    "{} {}= {}",
                    self.format_expr_source_inner(target, interner, disallow_struct_lit),
                    op.as_str(),
                    self.format_expr_source_inner(value, interner, disallow_struct_lit)
                );
            }
            StmtKind::Expr(e) => {
                out.push_str(&self.format_expr_source_inner(e, interner, disallow_struct_lit));
            }
            StmtKind::Block(stmts) => {
                let slice = self.stmt_slice(stmts);
                if slice.is_empty() {
                    out.push_str("{}");
                } else {
                    out.push_str("{\n");
                    for &sid in slice {
                        out.push_str(&inner_pad);
                        self.fmt_stmt_source_indented(sid, interner, indent + 1, out);
                        out.push('\n');
                    }
                    out.push_str(&pad);
                    out.push('}');
                }
            }
            StmtKind::If {
                cond,
                then_block,
                else_branch,
            } => {
                let _ = write!(
                    out,
                    "if {} ",
                    self.format_expr_no_struct_lit(cond, interner)
                );
                self.fmt_stmt_source_indented(then_block, interner, indent, out);
                if let Some(eb) = else_branch {
                    // Go ASI requires `else` on the same line immediately after `}`.
                    out.push_str(" else ");
                    self.fmt_stmt_source_indented(eb, interner, indent, out);
                }
            }
            StmtKind::Match { scrutinee, arms } => {
                let _ = write!(
                    out,
                    "match {} ",
                    self.format_expr_no_struct_lit(scrutinee, interner)
                );
                let arm_slice = self.match_arm_slice(arms);
                if arm_slice.is_empty() {
                    out.push_str("{}");
                } else {
                    out.push_str("{\n");
                    for &aid in arm_slice {
                        let pat = self
                            .fmt_pattern_inline(self.match_arms.pattern()[aid.index()], interner);
                        out.push_str(&inner_pad);
                        out.push_str(&pat);
                        if let Some(g) = self.match_arms.guard()[aid.index()] {
                            let _ = write!(out, " if {}", self.format_expr_source(g, interner));
                        }
                        out.push_str(" => ");
                        self.fmt_stmt_source_indented(
                            self.match_arms.body()[aid.index()],
                            interner,
                            indent + 1,
                            out,
                        );
                        out.push('\n');
                    }
                    out.push_str(&pad);
                    out.push('}');
                }
            }
            StmtKind::Select { arms } => {
                let arm_slice = self.select_arm_slice(arms);
                if arm_slice.is_empty() {
                    out.push_str("select {}");
                } else {
                    out.push_str("select {\n");
                    for &aid in arm_slice {
                        out.push_str(&inner_pad);
                        match self.select_arms.kind()[aid.index()] {
                            SelectArmKind::Recv { binding, chan } => {
                                let ch = self.format_expr_no_struct_lit(chan, interner);
                                if let Some((sym, _)) = binding {
                                    let _ = write!(out, "{} := <-{ch} => ", interner.resolve(sym));
                                } else {
                                    let _ = write!(out, "<-{ch} => ");
                                }
                            }
                            SelectArmKind::Send { chan, value } => {
                                let ch = self.format_expr_no_struct_lit(chan, interner);
                                let val = self.format_expr_no_struct_lit(value, interner);
                                let _ = write!(out, "{ch} <- {val} => ");
                            }
                            SelectArmKind::Default => {
                                out.push_str("default => ");
                            }
                        }
                        self.fmt_stmt_source_indented(
                            self.select_arms.body()[aid.index()],
                            interner,
                            indent + 1,
                            out,
                        );
                        out.push('\n');
                    }
                    out.push_str(&pad);
                    out.push('}');
                }
            }
            StmtKind::For {
                init,
                cond,
                post,
                body,
            } => {
                out.push_str("for ");
                if init.is_none() && post.is_none() {
                    if let Some(c) = cond {
                        out.push_str(&self.format_expr_no_struct_lit(c, interner));
                        out.push(' ');
                    }
                } else {
                    if let Some(i) = init {
                        self.fmt_stmt_source_inner(i, interner, indent, true, out);
                    }
                    out.push_str("; ");
                    if let Some(c) = cond {
                        out.push_str(&self.format_expr_no_struct_lit(c, interner));
                    }
                    out.push_str("; ");
                    if let Some(p) = post {
                        self.fmt_stmt_source_inner(p, interner, indent, true, out);
                    }
                    out.push(' ');
                }
                self.fmt_stmt_source_indented(body, interner, indent, out);
            }
            StmtKind::ForRange {
                index_binding,
                value_binding,
                iter,
                body,
            } => {
                let iter_s = self.format_expr_no_struct_lit(iter, interner);
                match (index_binding, value_binding) {
                    (None, None) => {
                        let _ = write!(out, "for range {iter_s} ");
                    }
                    (Some(i), None) => {
                        let iname = self.bindings.name()[i.index()];
                        let _ = write!(out, "for {} := range {iter_s} ", interner.resolve(iname));
                    }
                    (None, Some(v)) => {
                        let vname = self.bindings.name()[v.index()];
                        let _ =
                            write!(out, "for _, {} := range {iter_s} ", interner.resolve(vname));
                    }
                    (Some(i), Some(v)) => {
                        let iname = self.bindings.name()[i.index()];
                        let vname = self.bindings.name()[v.index()];
                        let _ = write!(
                            out,
                            "for {}, {} := range {iter_s} ",
                            interner.resolve(iname),
                            interner.resolve(vname)
                        );
                    }
                }
                self.fmt_stmt_source_indented(body, interner, indent, out);
            }
            StmtKind::Go { expr } => {
                let _ = write!(out, "go {}", self.format_expr_source(expr, interner));
            }
            StmtKind::Send { chan, value } => {
                let _ = write!(
                    out,
                    "{} <- {}",
                    self.format_expr_source_inner(chan, interner, disallow_struct_lit),
                    self.format_expr_source_inner(value, interner, disallow_struct_lit)
                );
            }
            StmtKind::Defer { expr } => {
                let _ = write!(out, "defer {}", self.format_expr_source(expr, interner));
            }
            StmtKind::MacroCall {
                pkg, name, args, ..
            } => {
                let qname = match pkg {
                    Some((ps, _)) => format!("{}.{}", interner.resolve(ps), interner.resolve(name)),
                    None => interner.resolve(name).to_owned(),
                };
                let parts: Vec<String> = self
                    .expr_slice(args)
                    .iter()
                    .map(|&a| self.format_expr_source(a, interner))
                    .collect();
                let _ = write!(out, "{qname}!({})", parts.join(", "));
            }
            StmtKind::Labeled { label, body, .. } => {
                let _ = write!(out, "{}: ", interner.resolve(label));
                self.fmt_stmt_source_indented(body, interner, indent, out);
            }
            StmtKind::Return(opt) => {
                if let Some(e) = opt {
                    let _ = write!(out, "return {}", self.format_expr_source(e, interner));
                } else {
                    out.push_str("return");
                }
            }
            StmtKind::Break(opt) => {
                if let Some((lbl, _)) = opt {
                    let _ = write!(out, "break {}", interner.resolve(lbl));
                } else {
                    out.push_str("break");
                }
            }
            StmtKind::Continue(opt) => {
                if let Some((lbl, _)) = opt {
                    let _ = write!(out, "continue {}", interner.resolve(lbl));
                } else {
                    out.push_str("continue");
                }
            }
            StmtKind::Error => {
                out.push_str("<error>");
            }
        }
    }

    /// Formats a declaration node (including its leading attributes and field attributes)
    /// in valid, re-parseable Mink source syntax (used by `ast_text`).
    pub fn format_decl_source(&self, id: DeclId, interner: &Interner) -> String {
        let mut out = String::new();
        self.fmt_decl_source_indented(id, interner, 0, false, &mut out);
        out
    }

    fn fmt_decl_source_indented(
        &self,
        id: DeclId,
        interner: &Interner,
        indent: usize,
        in_extern_block: bool,
        out: &mut String,
    ) {
        let pad = "    ".repeat(indent);
        let inner_pad = "    ".repeat(indent + 1);
        for &aid in self.attr_slice(self.decl_attrs(id)) {
            let _ = writeln!(out, "{pad}{}", self.format_attr_source(aid, interner));
        }
        out.push_str(&pad);
        match self.decl_kind(id) {
            DeclKind::Func {
                name,
                type_params,
                receiver,
                params,
                return_type,
                body,
                ..
            } => {
                let tps = self.fmt_type_params_inline(type_params, interner);
                let _ = write!(out, "fn {}{tps}(", interner.resolve(name));
                let mut wrote_any = false;
                match receiver {
                    ReceiverKind::None => {}
                    ReceiverKind::Value(_) => {
                        out.push_str("self");
                        wrote_any = true;
                    }
                    ReceiverKind::Ptr(_) => {
                        out.push_str("*self");
                        wrote_any = true;
                    }
                }
                for &pid in self.param_slice(params) {
                    if wrote_any {
                        out.push_str(", ");
                    }
                    wrote_any = true;
                    let pname = interner.resolve(self.params.name()[pid.index()]);
                    let pty = self.fmt_type_inline(self.params.ty()[pid.index()], interner);
                    if self.params.is_variadic()[pid.index()] {
                        let _ = write!(out, "{pname} ...{pty}");
                    } else {
                        let _ = write!(out, "{pname} {pty}");
                    }
                }
                out.push(')');
                if let Some(rt) = return_type {
                    let _ = write!(out, " {}", self.fmt_type_inline(rt, interner));
                }
                if let Some(b) = body {
                    out.push(' ');
                    self.fmt_stmt_source_indented(b, interner, indent, out);
                }
            }
            DeclKind::ExternFunc {
                abi,
                name,
                params,
                return_type,
                ..
            } => {
                if in_extern_block {
                    let _ = write!(out, "fn {}(", interner.resolve(name));
                } else {
                    let _ = write!(
                        out,
                        "extern {:?} fn {}(",
                        interner.resolve(abi),
                        interner.resolve(name)
                    );
                }
                for (i, &pid) in self.param_slice(params).iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    let pname = interner.resolve(self.params.name()[pid.index()]);
                    let pty = self.fmt_type_inline(self.params.ty()[pid.index()], interner);
                    let _ = write!(out, "{pname} {pty}");
                }
                out.push(')');
                if let Some(rt) = return_type {
                    let _ = write!(out, " {}", self.fmt_type_inline(rt, interner));
                }
            }
            DeclKind::ExternBlock { abi, items, .. } => {
                let slice = self.decl_slice(items);
                if slice.is_empty() {
                    let _ = write!(out, "extern {:?} {{}}", interner.resolve(abi));
                } else {
                    let _ = writeln!(out, "extern {:?} {{", interner.resolve(abi));
                    for &item_id in slice {
                        self.fmt_decl_source_indented(item_id, interner, indent + 1, true, out);
                        out.push('\n');
                    }
                    out.push_str(&pad);
                    out.push('}');
                }
            }
            DeclKind::Macro {
                name,
                params,
                return_type,
                body,
                ..
            } => {
                let _ = write!(out, "macro {}(", interner.resolve(name));
                for (i, &pid) in self.param_slice(params).iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    let pname = interner.resolve(self.params.name()[pid.index()]);
                    let pty = self.fmt_type_inline(self.params.ty()[pid.index()], interner);
                    if self.params.is_variadic()[pid.index()] {
                        let _ = write!(out, "{pname} ...{pty}");
                    } else {
                        let _ = write!(out, "{pname} {pty}");
                    }
                }
                out.push(')');
                if let Some(rt) = return_type {
                    let _ = write!(out, " {}", self.fmt_type_inline(rt, interner));
                }
                out.push(' ');
                self.fmt_stmt_source_indented(body, interner, indent, out);
            }
            DeclKind::MacroCall {
                pkg, name, args, ..
            } => {
                let qname = match pkg {
                    Some((ps, _)) => format!("{}.{}", interner.resolve(ps), interner.resolve(name)),
                    None => interner.resolve(name).to_owned(),
                };
                let parts: Vec<String> = self
                    .expr_slice(args)
                    .iter()
                    .map(|&a| self.format_expr_source(a, interner))
                    .collect();
                let _ = write!(out, "{qname}!({})", parts.join(", "));
            }
            DeclKind::Struct {
                name,
                type_params,
                fields,
                ..
            } => {
                let tps = self.fmt_type_params_inline(type_params, interner);
                let fslice = self.field_slice(fields);
                if fslice.is_empty() {
                    let _ = write!(out, "type {}{tps} struct {{}}", interner.resolve(name));
                } else {
                    let _ = writeln!(out, "type {}{tps} struct {{", interner.resolve(name));
                    for &fid in fslice {
                        for &aid in self.attr_slice(self.field_attrs(fid)) {
                            let _ = writeln!(
                                out,
                                "{inner_pad}{}",
                                self.format_attr_source(aid, interner)
                            );
                        }
                        let fname = interner.resolve(self.fields.name()[fid.index()]);
                        let fty = self.fmt_type_inline(self.fields.ty()[fid.index()], interner);
                        let _ = writeln!(out, "{inner_pad}{fname} {fty}");
                    }
                    out.push_str(&pad);
                    out.push('}');
                }
            }
            DeclKind::Enum {
                name,
                type_params,
                variants,
                ..
            } => {
                let tps = self.fmt_type_params_inline(type_params, interner);
                let vslice = self.variant_slice(variants);
                if vslice.is_empty() {
                    let _ = write!(out, "type {}{tps} enum {{}}", interner.resolve(name));
                } else {
                    let _ = writeln!(out, "type {}{tps} enum {{", interner.resolve(name));
                    for &vid in vslice {
                        let vname = interner.resolve(self.variants.name()[vid.index()]);
                        let vfields = self.variants.fields()[vid.index()];
                        if vfields.is_empty() {
                            let _ = writeln!(out, "{inner_pad}{vname}");
                        } else {
                            let tys: Vec<String> = self
                                .type_slice(vfields)
                                .iter()
                                .map(|&t| self.fmt_type_inline(t, interner))
                                .collect();
                            let _ = writeln!(out, "{inner_pad}{vname}({})", tys.join(", "));
                        }
                    }
                    out.push_str(&pad);
                    out.push('}');
                }
            }
            DeclKind::TypeAlias {
                name,
                type_params,
                target,
                ..
            } => {
                let tps = self.fmt_type_params_inline(type_params, interner);
                let _ = write!(
                    out,
                    "type {}{tps} = {}",
                    interner.resolve(name),
                    self.fmt_type_inline(target, interner)
                );
            }
            DeclKind::Newtype {
                name,
                type_params,
                underlying,
                ..
            } => {
                let tps = self.fmt_type_params_inline(type_params, interner);
                let _ = write!(
                    out,
                    "type {}{tps} {}",
                    interner.resolve(name),
                    self.fmt_type_inline(underlying, interner)
                );
            }
            DeclKind::Interface {
                name,
                embedded,
                assoc_types,
                methods,
                ..
            } => {
                let eslice = self.type_slice(embedded);
                let aslice = self.assoc_type_decl_slice(assoc_types);
                let mslice = self.decl_slice(methods);
                if eslice.is_empty() && aslice.is_empty() && mslice.is_empty() {
                    let _ = write!(out, "type {} interface {{}}", interner.resolve(name));
                } else {
                    let _ = writeln!(out, "type {} interface {{", interner.resolve(name));
                    for &eid in eslice {
                        let _ = writeln!(out, "{inner_pad}{}", self.fmt_type_inline(eid, interner));
                    }
                    for &aid in aslice {
                        let aname = interner.resolve(self.assoc_type_decls.name()[aid.index()]);
                        let _ = writeln!(out, "{inner_pad}type {aname}");
                    }
                    for &mid in mslice {
                        self.fmt_decl_source_indented(mid, interner, indent + 1, false, out);
                        out.push('\n');
                    }
                    out.push_str(&pad);
                    out.push('}');
                }
            }
            DeclKind::Impl {
                type_params,
                interface,
                target_type,
                assoc_bindings,
                methods,
            } => {
                let tps = self.fmt_type_params_inline(type_params, interner);
                let target = self.fmt_type_inline(target_type, interner);
                if let Some(iface) = interface {
                    let _ = write!(
                        out,
                        "impl{tps} {} for {target}",
                        self.fmt_type_inline(iface, interner)
                    );
                } else {
                    let _ = write!(out, "impl{tps} {target}");
                }
                let bslice = self.assoc_type_bind_slice(assoc_bindings);
                let mslice = self.decl_slice(methods);
                if bslice.is_empty() && mslice.is_empty() {
                    out.push_str(" {}");
                } else {
                    out.push_str(" {\n");
                    for &bid in bslice {
                        let bname = interner.resolve(self.assoc_type_binds.name()[bid.index()]);
                        let bty =
                            self.fmt_type_inline(self.assoc_type_binds.ty()[bid.index()], interner);
                        let _ = writeln!(out, "{inner_pad}type {bname} = {bty}");
                    }
                    for &mid in mslice {
                        self.fmt_decl_source_indented(mid, interner, indent + 1, false, out);
                        out.push('\n');
                    }
                    out.push_str(&pad);
                    out.push('}');
                }
            }
            DeclKind::Const {
                name, ty, value, ..
            } => {
                let _ = write!(out, "const {}", interner.resolve(name));
                if let Some(t) = ty {
                    let _ = write!(out, " {}", self.fmt_type_inline(t, interner));
                }
                let _ = write!(out, " = {}", self.format_expr_source(value, interner));
            }
            DeclKind::Var { name, ty, init, .. } => {
                let _ = write!(out, "var {}", interner.resolve(name));
                if let Some(t) = ty {
                    let _ = write!(out, " {}", self.fmt_type_inline(t, interner));
                }
                if let Some(e) = init {
                    let _ = write!(out, " = {}", self.format_expr_source(e, interner));
                }
            }
            DeclKind::Error => {
                out.push_str("<error>");
            }
        }
    }

    fn fmt_attrs(&self, range: IdxRange<AttrId>, interner: &Interner, pad: &str, out: &mut String) {
        for &aid in self.attr_slice(range) {
            let _ = writeln!(out, "{pad}{}", self.format_attr_source(aid, interner));
        }
    }

    fn fmt_decl(&self, id: DeclId, interner: &Interner, indent: usize, out: &mut String) {
        let pad = "  ".repeat(indent);
        let attrs = self.decl_attrs(id);
        if !attrs.is_empty() {
            self.fmt_attrs(attrs, interner, &pad, out);
        }
        match self.decl_kind(id) {
            DeclKind::Func {
                name,
                type_params,
                receiver,
                params,
                return_type,
                body,
                ..
            } => {
                let tps = self.fmt_type_params_inline(type_params, interner);
                let _ = write!(out, "{pad}Func {}{tps}(", interner.resolve(name));
                let mut wrote_any = false;
                match receiver {
                    ReceiverKind::None => {}
                    ReceiverKind::Value(_) => {
                        let _ = write!(out, "self");
                        wrote_any = true;
                    }
                    ReceiverKind::Ptr(_) => {
                        let _ = write!(out, "*self");
                        wrote_any = true;
                    }
                }
                for &pid in self.param_slice(params) {
                    if wrote_any {
                        let _ = write!(out, ", ");
                    }
                    wrote_any = true;
                    let pname = interner.resolve(self.params.name()[pid.index()]);
                    let pty = self.fmt_type_inline(self.params.ty()[pid.index()], interner);
                    if self.params.is_variadic()[pid.index()] {
                        let _ = write!(out, "{pname} ...{pty}");
                    } else {
                        let _ = write!(out, "{pname} {pty}");
                    }
                }
                let _ = write!(out, ")");
                if let Some(ret) = return_type {
                    let _ = write!(out, " -> {}", self.fmt_type_inline(ret, interner));
                }
                let _ = writeln!(out);
                if let Some(body_stmt) = body {
                    self.fmt_stmt(body_stmt, interner, indent + 1, out);
                }
            }
            DeclKind::ExternFunc {
                abi,
                name,
                params,
                return_type,
                ..
            } => {
                let _ = write!(
                    out,
                    "{pad}ExternFunc {:?} {}(",
                    interner.resolve(abi),
                    interner.resolve(name)
                );
                for (i, &pid) in self.param_slice(params).iter().enumerate() {
                    if i > 0 {
                        let _ = write!(out, ", ");
                    }
                    let pname = interner.resolve(self.params.name()[pid.index()]);
                    let pty = self.fmt_type_inline(self.params.ty()[pid.index()], interner);
                    let _ = write!(out, "{pname} {pty}");
                }
                let _ = write!(out, ")");
                if let Some(ret) = return_type {
                    let _ = write!(out, " -> {}", self.fmt_type_inline(ret, interner));
                }
                let _ = writeln!(out);
            }
            DeclKind::ExternBlock { abi, items, .. } => {
                let _ = writeln!(out, "{pad}ExternBlock {:?}", interner.resolve(abi));
                for &item_id in self.decl_slice(items) {
                    self.fmt_decl(item_id, interner, indent + 1, out);
                }
            }
            DeclKind::Macro {
                name,
                params,
                return_type,
                body,
                ..
            } => {
                let _ = write!(out, "{pad}Macro {}(", interner.resolve(name));
                for (i, &pid) in self.param_slice(params).iter().enumerate() {
                    if i > 0 {
                        let _ = write!(out, ", ");
                    }
                    let pname = interner.resolve(self.params.name()[pid.index()]);
                    let pty = self.fmt_type_inline(self.params.ty()[pid.index()], interner);
                    if self.params.is_variadic()[pid.index()] {
                        let _ = write!(out, "{pname} ...{pty}");
                    } else {
                        let _ = write!(out, "{pname} {pty}");
                    }
                }
                let _ = write!(out, ")");
                if let Some(ret) = return_type {
                    let _ = write!(out, " -> {}", self.fmt_type_inline(ret, interner));
                }
                let _ = writeln!(out);
                self.fmt_stmt(body, interner, indent + 1, out);
            }
            DeclKind::MacroCall {
                pkg, name, args, ..
            } => {
                let qname = match pkg {
                    Some((ps, _)) => format!("{}.{}", interner.resolve(ps), interner.resolve(name)),
                    None => interner.resolve(name).to_owned(),
                };
                let _ = writeln!(out, "{pad}MacroCall {qname}!");
                for &arg in self.expr_slice(args) {
                    self.fmt_expr(arg, interner, indent + 1, out);
                }
            }
            DeclKind::Struct {
                name,
                type_params,
                fields,
                ..
            } => {
                let tps = self.fmt_type_params_inline(type_params, interner);
                let _ = writeln!(out, "{pad}Struct {}{tps}", interner.resolve(name));
                let field_pad = "  ".repeat(indent + 1);
                for &fid in self.field_slice(fields) {
                    let fattrs = self.field_attrs(fid);
                    if !fattrs.is_empty() {
                        self.fmt_attrs(fattrs, interner, &field_pad, out);
                    }
                    let fname = interner.resolve(self.fields.name()[fid.index()]);
                    let fty = self.fmt_type_inline(self.fields.ty()[fid.index()], interner);
                    let _ = writeln!(out, "{field_pad}{fname} {fty}");
                }
            }
            DeclKind::Enum {
                name,
                type_params,
                variants,
                ..
            } => {
                let tps = self.fmt_type_params_inline(type_params, interner);
                let _ = writeln!(out, "{pad}Enum {}{tps}", interner.resolve(name));
                let var_pad = "  ".repeat(indent + 1);
                for &vid in self.variant_slice(variants) {
                    let vname = interner.resolve(self.variants.name()[vid.index()]);
                    let fields = self.variants.fields()[vid.index()];
                    if fields.is_empty() {
                        let _ = writeln!(out, "{var_pad}{vname}");
                    } else {
                        let tys: Vec<String> = self
                            .type_slice(fields)
                            .iter()
                            .map(|&t| self.fmt_type_inline(t, interner))
                            .collect();
                        let _ = writeln!(out, "{var_pad}{vname}({})", tys.join(", "));
                    }
                }
            }
            DeclKind::TypeAlias {
                name,
                type_params,
                target,
                ..
            } => {
                let tps = self.fmt_type_params_inline(type_params, interner);
                let _ = writeln!(
                    out,
                    "{pad}TypeAlias {}{tps} = {}",
                    interner.resolve(name),
                    self.fmt_type_inline(target, interner)
                );
            }
            DeclKind::Newtype {
                name,
                type_params,
                underlying,
                ..
            } => {
                let tps = self.fmt_type_params_inline(type_params, interner);
                let _ = writeln!(
                    out,
                    "{pad}Newtype {}{tps} {}",
                    interner.resolve(name),
                    self.fmt_type_inline(underlying, interner)
                );
            }
            DeclKind::Interface {
                name,
                embedded,
                assoc_types,
                methods,
                ..
            } => {
                let _ = writeln!(out, "{pad}Interface {}", interner.resolve(name));
                let member_pad = "  ".repeat(indent + 1);
                for &eid in self.type_slice(embedded) {
                    let _ = writeln!(
                        out,
                        "{member_pad}Embed {}",
                        self.fmt_type_inline(eid, interner)
                    );
                }
                for &aid in self.assoc_type_decl_slice(assoc_types) {
                    let aname = interner.resolve(self.assoc_type_decls.name()[aid.index()]);
                    let _ = writeln!(out, "{member_pad}AssocType {aname}");
                }
                for &mid in self.decl_slice(methods) {
                    self.fmt_decl(mid, interner, indent + 1, out);
                }
            }
            DeclKind::Impl {
                type_params,
                interface,
                target_type,
                assoc_bindings,
                methods,
            } => {
                let tps = self.fmt_type_params_inline(type_params, interner);
                let target = self.fmt_type_inline(target_type, interner);
                if let Some(iface) = interface {
                    let iface_s = self.fmt_type_inline(iface, interner);
                    let _ = writeln!(out, "{pad}Impl{tps} {iface_s} for {target}");
                } else {
                    let _ = writeln!(out, "{pad}Impl{tps} {target}");
                }
                let member_pad = "  ".repeat(indent + 1);
                for &bid in self.assoc_type_bind_slice(assoc_bindings) {
                    let bname = interner.resolve(self.assoc_type_binds.name()[bid.index()]);
                    let bty =
                        self.fmt_type_inline(self.assoc_type_binds.ty()[bid.index()], interner);
                    let _ = writeln!(out, "{member_pad}AssocType {bname} = {bty}");
                }
                for &mid in self.decl_slice(methods) {
                    self.fmt_decl(mid, interner, indent + 1, out);
                }
            }
            DeclKind::Const {
                name, ty, value, ..
            } => {
                if let Some(t) = ty {
                    let _ = writeln!(
                        out,
                        "{pad}Const {} {}",
                        interner.resolve(name),
                        self.fmt_type_inline(t, interner)
                    );
                } else {
                    let _ = writeln!(out, "{pad}Const {}", interner.resolve(name));
                }
                self.fmt_expr(value, interner, indent + 1, out);
            }
            DeclKind::Var { name, ty, init, .. } => {
                if let Some(t) = ty {
                    let _ = writeln!(
                        out,
                        "{pad}Var {} {}",
                        interner.resolve(name),
                        self.fmt_type_inline(t, interner)
                    );
                } else {
                    let _ = writeln!(out, "{pad}Var {}", interner.resolve(name));
                }
                if let Some(init_expr) = init {
                    self.fmt_expr(init_expr, interner, indent + 1, out);
                }
            }
            DeclKind::Error => {
                let _ = writeln!(out, "{pad}DeclError");
            }
        }
    }

    fn fmt_type_inline(&self, id: TypeId, interner: &Interner) -> String {
        match self.type_kind(id) {
            TypeKind::Named(sym) => interner.resolve(sym).to_owned(),
            TypeKind::Qualified {
                pkg, name, args, ..
            } => {
                let base = format!("{}.{}", interner.resolve(pkg), interner.resolve(name));
                if args.is_empty() {
                    base
                } else {
                    let parts: Vec<String> = self
                        .type_slice(args)
                        .iter()
                        .map(|&t| self.fmt_type_inline(t, interner))
                        .collect();
                    format!("{base}[{}]", parts.join(", "))
                }
            }
            TypeKind::SelfType => "Self".to_owned(),
            TypeKind::Assoc { base, name, .. } => {
                format!(
                    "{}.{}",
                    self.fmt_type_inline(base, interner),
                    interner.resolve(name)
                )
            }
            TypeKind::Generic { name, args } => {
                let parts: Vec<String> = self
                    .type_slice(args)
                    .iter()
                    .map(|&t| self.fmt_type_inline(t, interner))
                    .collect();
                format!("{}[{}]", interner.resolve(name), parts.join(", "))
            }
            TypeKind::Slice(elem) => format!("[]{}", self.fmt_type_inline(elem, interner)),
            TypeKind::Array { len, elem } => format!(
                "[{}]{}",
                self.format_expr_source(len, interner),
                self.fmt_type_inline(elem, interner)
            ),
            TypeKind::Map { key, val } => format!(
                "map[{}]{}",
                self.fmt_type_inline(key, interner),
                self.fmt_type_inline(val, interner)
            ),
            TypeKind::Chan(elem) => format!("chan {}", self.fmt_type_inline(elem, interner)),
            TypeKind::Ptr(inner) => format!("*{}", self.fmt_type_inline(inner, interner)),
            TypeKind::Func {
                params,
                return_type,
                is_variadic,
            } => {
                let param_ids = self.type_slice(params);
                let parts: Vec<String> = param_ids
                    .iter()
                    .enumerate()
                    .map(|(i, &t)| {
                        let s = self.fmt_type_inline(t, interner);
                        if is_variadic && i + 1 == param_ids.len() {
                            format!("...{s}")
                        } else {
                            s
                        }
                    })
                    .collect();
                match return_type {
                    Some(rt) => format!(
                        "fn({}) {}",
                        parts.join(", "),
                        self.fmt_type_inline(rt, interner)
                    ),
                    None => format!("fn({})", parts.join(", ")),
                }
            }
            TypeKind::Tuple(elems) => {
                let parts: Vec<String> = self
                    .type_slice(elems)
                    .iter()
                    .map(|&t| self.fmt_type_inline(t, interner))
                    .collect();
                format!("({})", parts.join(", "))
            }
            TypeKind::Error => "<error>".to_owned(),
        }
    }

    fn fmt_pattern_inline(&self, id: PatternId, interner: &Interner) -> String {
        match self.pattern_kind(id) {
            PatternKind::Wildcard => "_".to_owned(),
            PatternKind::IntLit { value, neg } => {
                if neg && value != 0 {
                    format!("-{value}")
                } else {
                    value.to_string()
                }
            }
            PatternKind::RuneLit(cp) => format_rune_lit(cp),
            PatternKind::BoolLit(v) => v.to_string(),
            PatternKind::StrLit(sym) => format!("{:?}", interner.resolve(sym)),
            PatternKind::Ident(sym) => interner.resolve(sym).to_owned(),
            PatternKind::Tuple(elems) => {
                let items = self.pattern_slice(elems);
                match items.len() {
                    0 => "()".to_owned(),
                    1 => format!("({},)", self.fmt_pattern_inline(items[0], interner)),
                    _ => {
                        let parts: Vec<String> = items
                            .iter()
                            .map(|&p| self.fmt_pattern_inline(p, interner))
                            .collect();
                        format!("({})", parts.join(", "))
                    }
                }
            }
            PatternKind::Struct {
                pkg,
                name,
                type_args,
                fields,
                has_rest,
                ..
            } => {
                let mut head = match pkg {
                    Some((pk, _)) => {
                        format!("{}.{}", interner.resolve(pk), interner.resolve(name))
                    }
                    None => interner.resolve(name).to_owned(),
                };
                if !type_args.is_empty() {
                    let targs: Vec<String> = self
                        .type_slice(type_args)
                        .iter()
                        .map(|&t| self.fmt_type_inline(t, interner))
                        .collect();
                    head.push('[');
                    head.push_str(&targs.join(", "));
                    head.push(']');
                }
                let mut parts: Vec<String> = self
                    .field_pat_slice(fields)
                    .iter()
                    .map(|&fid| {
                        let fname = interner.resolve(self.field_pats.name()[fid.index()]);
                        if self.field_pats.shorthand()[fid.index()] {
                            fname.to_owned()
                        } else {
                            let pat = self.field_pats.pat()[fid.index()];
                            format!("{fname}: {}", self.fmt_pattern_inline(pat, interner))
                        }
                    })
                    .collect();
                if has_rest {
                    parts.push("..".to_owned());
                }
                format!("{head}{{{}}}", parts.join(", "))
            }
            PatternKind::Variant {
                pkg_name,
                enum_name,
                variant_name,
                args,
                ..
            } => {
                let head = match (pkg_name, enum_name) {
                    (Some(pk), Some(en)) => format!(
                        "{}.{}.{}",
                        interner.resolve(pk),
                        interner.resolve(en),
                        interner.resolve(variant_name)
                    ),
                    (None, Some(en)) => format!(
                        "{}.{}",
                        interner.resolve(en),
                        interner.resolve(variant_name)
                    ),
                    _ => interner.resolve(variant_name).to_owned(),
                };
                if args.is_empty() {
                    head
                } else {
                    let parts: Vec<String> = self
                        .pattern_slice(args)
                        .iter()
                        .map(|&p| self.fmt_pattern_inline(p, interner))
                        .collect();
                    format!("{head}({})", parts.join(", "))
                }
            }
            PatternKind::Or(alts) => {
                let parts: Vec<String> = self
                    .pattern_slice(alts)
                    .iter()
                    .map(|&p| self.fmt_pattern_inline(p, interner))
                    .collect();
                parts.join(" | ")
            }
            PatternKind::Range { lo, hi, inclusive } => {
                let op = if inclusive { "..=" } else { ".." };
                format!(
                    "{}{op}{}",
                    self.fmt_pattern_inline(lo, interner),
                    self.fmt_pattern_inline(hi, interner)
                )
            }
            PatternKind::Error => "<error>".to_owned(),
        }
    }

    fn fmt_stmt(&self, id: StmtId, interner: &Interner, indent: usize, out: &mut String) {
        let pad = "  ".repeat(indent);
        match self.stmt_kind(id) {
            StmtKind::Block(stmts) => {
                let _ = writeln!(out, "{pad}Block");
                for &sid in self.stmt_slice(stmts) {
                    self.fmt_stmt(sid, interner, indent + 1, out);
                }
            }
            StmtKind::ShortVarDecl { name, init, .. } => {
                let _ = writeln!(out, "{pad}ShortVarDecl {}", interner.resolve(name));
                self.fmt_expr(init, interner, indent + 1, out);
            }
            StmtKind::MultiShortVarDecl { names, values } => {
                let list: Vec<&str> = self
                    .binding_slice(names)
                    .iter()
                    .map(|&bid| interner.resolve(self.bindings.name()[bid.index()]))
                    .collect();
                let _ = writeln!(out, "{pad}MultiShortVarDecl {}", list.join(", "));
                for &v in self.expr_slice(values) {
                    self.fmt_expr(v, interner, indent + 1, out);
                }
            }
            StmtKind::VarDecl { name, ty, init, .. } => {
                let _ = writeln!(
                    out,
                    "{pad}VarDecl {} {}",
                    interner.resolve(name),
                    self.fmt_type_inline(ty, interner)
                );
                if let Some(init) = init {
                    self.fmt_expr(init, interner, indent + 1, out);
                }
            }
            StmtKind::Const {
                name, ty, value, ..
            } => {
                if let Some(t) = ty {
                    let _ = writeln!(
                        out,
                        "{pad}Const {} {}",
                        interner.resolve(name),
                        self.fmt_type_inline(t, interner)
                    );
                } else {
                    let _ = writeln!(out, "{pad}Const {}", interner.resolve(name));
                }
                self.fmt_expr(value, interner, indent + 1, out);
            }
            StmtKind::Assign { target, value } => {
                if let ExprKind::Ident(sym) = self.expr_kind(target) {
                    let _ = writeln!(out, "{pad}Assign {}", interner.resolve(sym));
                    self.fmt_expr(value, interner, indent + 1, out);
                } else {
                    let _ = writeln!(out, "{pad}Assign");
                    self.fmt_expr(target, interner, indent + 1, out);
                    self.fmt_expr(value, interner, indent + 1, out);
                }
            }
            StmtKind::MultiAssign { targets, values } => {
                let _ = writeln!(out, "{pad}MultiAssign");
                let sub_pad = "  ".repeat(indent + 1);
                let _ = writeln!(out, "{sub_pad}Targets");
                for &t in self.expr_slice(targets) {
                    self.fmt_expr(t, interner, indent + 2, out);
                }
                let _ = writeln!(out, "{sub_pad}Values");
                for &v in self.expr_slice(values) {
                    self.fmt_expr(v, interner, indent + 2, out);
                }
            }
            StmtKind::CompoundAssign { op, target, value } => {
                let _ = writeln!(out, "{pad}CompoundAssign({}=)", op.as_str());
                self.fmt_expr(target, interner, indent + 1, out);
                self.fmt_expr(value, interner, indent + 1, out);
            }
            StmtKind::Expr(expr) => {
                let _ = writeln!(out, "{pad}ExprStmt");
                self.fmt_expr(expr, interner, indent + 1, out);
            }
            StmtKind::If {
                cond,
                then_block,
                else_branch,
            } => {
                let _ = writeln!(out, "{pad}If");
                self.fmt_expr(cond, interner, indent + 1, out);
                self.fmt_stmt(then_block, interner, indent + 1, out);
                if let Some(eb) = else_branch {
                    let _ = writeln!(out, "{pad}Else");
                    self.fmt_stmt(eb, interner, indent + 1, out);
                }
            }
            StmtKind::Match { scrutinee, arms } => {
                let _ = writeln!(out, "{pad}Match");
                self.fmt_expr(scrutinee, interner, indent + 1, out);
                let arm_pad = "  ".repeat(indent + 1);
                let guard_pad = "  ".repeat(indent + 2);
                for &aid in self.match_arm_slice(arms) {
                    let pat = self.match_arms.pattern()[aid.index()];
                    let guard = self.match_arms.guard()[aid.index()];
                    let body = self.match_arms.body()[aid.index()];
                    let _ = writeln!(
                        out,
                        "{arm_pad}Arm {}",
                        self.fmt_pattern_inline(pat, interner)
                    );
                    if let Some(g) = guard {
                        let _ = writeln!(out, "{guard_pad}Guard");
                        self.fmt_expr(g, interner, indent + 3, out);
                    }
                    self.fmt_stmt(body, interner, indent + 2, out);
                }
            }
            StmtKind::Select { arms } => {
                let _ = writeln!(out, "{pad}Select");
                let arm_pad = "  ".repeat(indent + 1);
                for &aid in self.select_arm_slice(arms) {
                    let kind = self.select_arms.kind()[aid.index()];
                    let body = self.select_arms.body()[aid.index()];
                    match kind {
                        SelectArmKind::Recv { binding, chan } => {
                            if let Some((sym, _)) = binding {
                                let _ =
                                    writeln!(out, "{arm_pad}Recv {} := <-", interner.resolve(sym));
                            } else {
                                let _ = writeln!(out, "{arm_pad}Recv <-");
                            }
                            self.fmt_expr(chan, interner, indent + 2, out);
                        }
                        SelectArmKind::Send { chan, value } => {
                            let _ = writeln!(out, "{arm_pad}Send");
                            self.fmt_expr(chan, interner, indent + 2, out);
                            self.fmt_expr(value, interner, indent + 2, out);
                        }
                        SelectArmKind::Default => {
                            let _ = writeln!(out, "{arm_pad}Default");
                        }
                    }
                    self.fmt_stmt(body, interner, indent + 2, out);
                }
            }
            StmtKind::For {
                init,
                cond,
                post,
                body,
            } => {
                let _ = writeln!(out, "{pad}For");
                if let Some(i) = init {
                    self.fmt_stmt(i, interner, indent + 1, out);
                }
                if let Some(c) = cond {
                    self.fmt_expr(c, interner, indent + 1, out);
                }
                if let Some(p) = post {
                    self.fmt_stmt(p, interner, indent + 1, out);
                }
                self.fmt_stmt(body, interner, indent + 1, out);
            }
            StmtKind::ForRange {
                index_binding,
                value_binding,
                iter,
                body,
            } => {
                let idx_s = index_binding
                    .map(|b| interner.resolve(self.bindings.name()[b.index()]))
                    .unwrap_or("_");
                if let Some(vb) = value_binding {
                    let vs = self.bindings.name()[vb.index()];
                    let _ = writeln!(out, "{pad}ForRange {idx_s}, {}", interner.resolve(vs));
                } else {
                    let _ = writeln!(out, "{pad}ForRange {idx_s}");
                }
                self.fmt_expr(iter, interner, indent + 1, out);
                self.fmt_stmt(body, interner, indent + 1, out);
            }
            StmtKind::Go { expr } => {
                let _ = writeln!(out, "{pad}Go");
                self.fmt_expr(expr, interner, indent + 1, out);
            }
            StmtKind::Send { chan, value } => {
                let _ = writeln!(out, "{pad}Send");
                self.fmt_expr(chan, interner, indent + 1, out);
                self.fmt_expr(value, interner, indent + 1, out);
            }
            StmtKind::Defer { expr } => {
                let _ = writeln!(out, "{pad}Defer");
                self.fmt_expr(expr, interner, indent + 1, out);
            }
            StmtKind::MacroCall {
                pkg, name, args, ..
            } => {
                let qname = match pkg {
                    Some((ps, _)) => format!("{}.{}", interner.resolve(ps), interner.resolve(name)),
                    None => interner.resolve(name).to_owned(),
                };
                let _ = writeln!(out, "{pad}MacroCall {qname}!");
                for &arg in self.expr_slice(args) {
                    self.fmt_expr(arg, interner, indent + 1, out);
                }
            }
            StmtKind::Labeled { label, body, .. } => {
                let _ = writeln!(out, "{pad}Labeled {}", interner.resolve(label));
                self.fmt_stmt(body, interner, indent + 1, out);
            }
            StmtKind::Return(expr) => {
                let _ = writeln!(out, "{pad}Return");
                if let Some(e) = expr {
                    self.fmt_expr(e, interner, indent + 1, out);
                }
            }
            StmtKind::Break(None) => {
                let _ = writeln!(out, "{pad}Break");
            }
            StmtKind::Break(Some((sym, _))) => {
                let _ = writeln!(out, "{pad}Break {}", interner.resolve(sym));
            }
            StmtKind::Continue(None) => {
                let _ = writeln!(out, "{pad}Continue");
            }
            StmtKind::Continue(Some((sym, _))) => {
                let _ = writeln!(out, "{pad}Continue {}", interner.resolve(sym));
            }
            StmtKind::Error => {
                let _ = writeln!(out, "{pad}StmtError");
            }
        }
    }

    fn fmt_expr(&self, id: ExprId, interner: &Interner, indent: usize, out: &mut String) {
        let pad = "  ".repeat(indent);
        match self.expr_kind(id) {
            ExprKind::IntLit(v) => {
                let _ = writeln!(out, "{pad}Int({v})");
            }
            ExprKind::FloatLit(bits) => {
                let v = f64::from_bits(bits);
                if v.fract() == 0.0 && v.is_finite() {
                    let _ = writeln!(out, "{pad}Float({v:.1})");
                } else {
                    let _ = writeln!(out, "{pad}Float({v})");
                }
            }
            ExprKind::BoolLit(v) => {
                let _ = writeln!(out, "{pad}Bool({v})");
            }
            ExprKind::RuneLit(cp) => {
                let _ = writeln!(out, "{pad}Rune({})", format_rune_lit(cp));
            }
            ExprKind::StrLit(sym) => {
                let _ = writeln!(out, "{pad}Str({:?})", interner.resolve(sym));
            }
            ExprKind::Ident(sym) => {
                let _ = writeln!(out, "{pad}Ident({})", interner.resolve(sym));
            }
            ExprKind::SelfValue => {
                let _ = writeln!(out, "{pad}Self");
            }
            ExprKind::SelfType => {
                let _ = writeln!(out, "{pad}SelfType");
            }
            ExprKind::GenericInst { base, args } => {
                let parts: Vec<String> = self
                    .type_slice(args)
                    .iter()
                    .map(|&t| self.fmt_type_inline(t, interner))
                    .collect();
                let _ = writeln!(out, "{pad}GenericInst[{}]", parts.join(", "));
                self.fmt_expr(base, interner, indent + 1, out);
            }
            ExprKind::Tuple(elems) => {
                let _ = writeln!(out, "{pad}Tuple");
                for &elem in self.expr_slice(elems) {
                    self.fmt_expr(elem, interner, indent + 1, out);
                }
            }
            ExprKind::StructLit {
                pkg,
                name,
                type_args,
                fields,
                ..
            } => {
                let qname = match pkg {
                    Some((ps, _)) => format!("{}.{}", interner.resolve(ps), interner.resolve(name)),
                    None => interner.resolve(name).to_owned(),
                };
                if type_args.is_empty() {
                    let _ = writeln!(out, "{pad}StructLit {qname}");
                } else {
                    let parts: Vec<String> = self
                        .type_slice(type_args)
                        .iter()
                        .map(|&t| self.fmt_type_inline(t, interner))
                        .collect();
                    let _ = writeln!(out, "{pad}StructLit {qname}[{}]", parts.join(", "));
                }
                let field_pad = "  ".repeat(indent + 1);
                for &fid in self.field_init_slice(fields) {
                    let fname = interner.resolve(self.field_inits.name()[fid.index()]);
                    let _ = writeln!(out, "{field_pad}Field {fname}");
                    let val = self.field_inits.value()[fid.index()];
                    self.fmt_expr(val, interner, indent + 2, out);
                }
            }
            ExprKind::SliceLit { elem_ty, elems } => {
                let _ = writeln!(
                    out,
                    "{pad}SliceLit []{}",
                    self.fmt_type_inline(elem_ty, interner)
                );
                for &elem in self.expr_slice(elems) {
                    self.fmt_expr(elem, interner, indent + 1, out);
                }
            }
            ExprKind::ArrayLit {
                len,
                elem_ty,
                elems,
            } => {
                let len_s = match len {
                    Some(n) => self.format_expr_source(n, interner),
                    None => "...".to_owned(),
                };
                let _ = writeln!(
                    out,
                    "{pad}ArrayLit [{len_s}]{}",
                    self.fmt_type_inline(elem_ty, interner)
                );
                for &elem in self.expr_slice(elems) {
                    self.fmt_expr(elem, interner, indent + 1, out);
                }
            }
            ExprKind::ArrayRepeat { value, len } => {
                let _ = writeln!(out, "{pad}ArrayRepeat");
                self.fmt_expr(value, interner, indent + 1, out);
                self.fmt_expr(len, interner, indent + 1, out);
            }
            ExprKind::MapLit {
                key_ty,
                val_ty,
                entries,
            } => {
                let _ = writeln!(
                    out,
                    "{pad}MapLit map[{}]{}",
                    self.fmt_type_inline(key_ty, interner),
                    self.fmt_type_inline(val_ty, interner)
                );
                let entry_pad = "  ".repeat(indent + 1);
                for &eid in self.map_entry_slice(entries) {
                    let _ = writeln!(out, "{entry_pad}Entry");
                    self.fmt_expr(
                        self.map_entries.key()[eid.index()],
                        interner,
                        indent + 2,
                        out,
                    );
                    self.fmt_expr(
                        self.map_entries.value()[eid.index()],
                        interner,
                        indent + 2,
                        out,
                    );
                }
            }
            ExprKind::Make { ty, cap } => {
                let _ = writeln!(out, "{pad}Make {}", self.fmt_type_inline(ty, interner));
                if let Some(c) = cap {
                    self.fmt_expr(c, interner, indent + 1, out);
                }
            }
            ExprKind::Index { base, index } => {
                let _ = writeln!(out, "{pad}Index");
                self.fmt_expr(base, interner, indent + 1, out);
                self.fmt_expr(index, interner, indent + 1, out);
            }
            ExprKind::Slice { base, low, high } => {
                let _ = writeln!(out, "{pad}Slice");
                self.fmt_expr(base, interner, indent + 1, out);
                if let Some(lo) = low {
                    self.fmt_expr(lo, interner, indent + 1, out);
                }
                if let Some(hi) = high {
                    self.fmt_expr(hi, interner, indent + 1, out);
                }
            }
            ExprKind::Field { base, field, .. } => {
                let _ = writeln!(out, "{pad}Field(.{})", interner.resolve(field));
                self.fmt_expr(base, interner, indent + 1, out);
            }
            ExprKind::TupleIndex { base, index, .. } => {
                let _ = writeln!(out, "{pad}TupleIndex(.{index})");
                self.fmt_expr(base, interner, indent + 1, out);
            }
            ExprKind::MethodCall {
                receiver,
                method,
                type_args,
                args,
                ..
            } => {
                if type_args.is_empty() {
                    let _ = writeln!(out, "{pad}MethodCall(.{})", interner.resolve(method));
                } else {
                    let tparts: Vec<String> = self
                        .type_slice(type_args)
                        .iter()
                        .map(|&t| self.fmt_type_inline(t, interner))
                        .collect();
                    let _ = writeln!(
                        out,
                        "{pad}MethodCall(.{}[{}])",
                        interner.resolve(method),
                        tparts.join(", ")
                    );
                }
                self.fmt_expr(receiver, interner, indent + 1, out);
                for &arg in self.expr_slice(args) {
                    self.fmt_expr(arg, interner, indent + 1, out);
                }
            }
            ExprKind::Unary { op, operand } => {
                let _ = writeln!(out, "{pad}Unary({})", op.as_str());
                self.fmt_expr(operand, interner, indent + 1, out);
            }
            ExprKind::Binary { op, lhs, rhs } => {
                let _ = writeln!(out, "{pad}Binary({})", op.as_str());
                self.fmt_expr(lhs, interner, indent + 1, out);
                self.fmt_expr(rhs, interner, indent + 1, out);
            }
            ExprKind::Call { callee, args } => {
                let _ = writeln!(out, "{pad}Call");
                self.fmt_expr(callee, interner, indent + 1, out);
                for &arg in self.expr_slice(args) {
                    self.fmt_expr(arg, interner, indent + 1, out);
                }
            }
            ExprKind::TypeConv { ty, args } => {
                let _ = writeln!(out, "{pad}TypeConv {}", self.fmt_type_inline(ty, interner));
                for &arg in self.expr_slice(args) {
                    self.fmt_expr(arg, interner, indent + 1, out);
                }
            }
            ExprKind::Closure {
                params,
                return_type,
                body,
            } => {
                let parts: Vec<String> = self
                    .param_slice(params)
                    .iter()
                    .map(|&pid| {
                        let pname = interner.resolve(self.params.name()[pid.index()]);
                        let pty = self.fmt_type_inline(self.params.ty()[pid.index()], interner);
                        if self.params.is_variadic()[pid.index()] {
                            format!("{pname} ...{pty}")
                        } else {
                            format!("{pname} {pty}")
                        }
                    })
                    .collect();
                let ret = match return_type {
                    Some(rt) => format!(" -> {}", self.fmt_type_inline(rt, interner)),
                    None => String::new(),
                };
                let _ = writeln!(out, "{pad}Closure({}){ret}", parts.join(", "));
                self.fmt_stmt(body, interner, indent + 1, out);
            }
            ExprKind::MacroCall {
                pkg, name, args, ..
            } => {
                let qname = match pkg {
                    Some((ps, _)) => format!("{}.{}", interner.resolve(ps), interner.resolve(name)),
                    None => interner.resolve(name).to_owned(),
                };
                let _ = writeln!(out, "{pad}MacroCall {qname}!");
                for &arg in self.expr_slice(args) {
                    self.fmt_expr(arg, interner, indent + 1, out);
                }
            }
            ExprKind::Quote { kind, parts } => {
                let _ = writeln!(out, "{pad}Quote({})", kind.as_str());
                let part_pad = "  ".repeat(indent + 1);
                for &pid in self.quote_part_slice(parts) {
                    match self.quote_part_kind(pid) {
                        QuotePartKind::Literal(sym) => {
                            let _ = writeln!(out, "{part_pad}Literal({:?})", interner.resolve(sym));
                        }
                        QuotePartKind::Unquote(expr) => {
                            let _ = writeln!(out, "{part_pad}Unquote");
                            self.fmt_expr(expr, interner, indent + 2, out);
                        }
                    }
                }
            }
            ExprKind::Recv(inner) => {
                let _ = writeln!(out, "{pad}Recv(<-)");
                self.fmt_expr(inner, interner, indent + 1, out);
            }
            ExprKind::Try(inner) => {
                let _ = writeln!(out, "{pad}Try(?)");
                self.fmt_expr(inner, interner, indent + 1, out);
            }
            ExprKind::Spread(inner) => {
                let _ = writeln!(out, "{pad}Spread(...)");
                self.fmt_expr(inner, interner, indent + 1, out);
            }
            ExprKind::Error => {
                let _ = writeln!(out, "{pad}ExprError");
            }
        }
    }
}

fn escape_quote_literal_dollars(s: &str, out: &mut String) {
    let bytes = s.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        match bytes[i] {
            b'"' => {
                out.push('"');
                i += 1;
                while i < bytes.len() {
                    let ch = s[i..].chars().next().unwrap();
                    out.push(ch);
                    i += ch.len_utf8();
                    if ch == '\\' && i < bytes.len() {
                        let esc = s[i..].chars().next().unwrap();
                        out.push(esc);
                        i += esc.len_utf8();
                    } else if ch == '"' {
                        break;
                    }
                }
            }
            b'`' => {
                out.push('`');
                i += 1;
                while i < bytes.len() {
                    let ch = s[i..].chars().next().unwrap();
                    out.push(ch);
                    i += ch.len_utf8();
                    if ch == '`' {
                        break;
                    }
                }
            }
            b'\'' => {
                out.push('\'');
                i += 1;
                while i < bytes.len() {
                    let ch = s[i..].chars().next().unwrap();
                    out.push(ch);
                    i += ch.len_utf8();
                    if ch == '\\' && i < bytes.len() {
                        let esc = s[i..].chars().next().unwrap();
                        out.push(esc);
                        i += esc.len_utf8();
                    } else if ch == '\'' {
                        break;
                    }
                }
            }
            b'/' if i + 1 < bytes.len() && bytes[i + 1] == b'/' => {
                while i < bytes.len() {
                    let ch = s[i..].chars().next().unwrap();
                    out.push(ch);
                    i += ch.len_utf8();
                    if ch == '\n' {
                        break;
                    }
                }
            }
            b'/' if i + 1 < bytes.len() && bytes[i + 1] == b'*' => {
                out.push_str("/*");
                i += 2;
                while i < bytes.len() {
                    if bytes[i] == b'*' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
                        out.push_str("*/");
                        i += 2;
                        break;
                    }
                    let ch = s[i..].chars().next().unwrap();
                    out.push(ch);
                    i += ch.len_utf8();
                }
            }
            b'$' => {
                out.push_str("$$");
                i += 1;
            }
            _ => {
                let ch = s[i..].chars().next().unwrap();
                out.push(ch);
                i += ch.len_utf8();
            }
        }
    }
}

fn format_rune_lit(cp: u32) -> String {
    match char::from_u32(cp) {
        Some(ch) => format!("{ch:?}"),
        None => format!("'\\u{{{cp:x}}}'"),
    }
}

#[cfg(test)]
mod format_source_tests {
    use super::*;

    #[test]
    fn format_source_parenthesizes_chained_tuple_index_ptr_func_typeconv_and_header_struct_lits() {
        let mut ast = Ast::new();
        let mut int = Interner::new();
        let sp = Span::DUMMY;
        let cx = SyntaxContext::ROOT;

        // 1. Chained TupleIndex: (t.0).1
        let t_sym = int.intern("t");
        let t_id = ast.push_expr(ExprKind::Ident(t_sym), sp, cx);
        let t0 = ast.push_expr(
            ExprKind::TupleIndex {
                base: t_id,
                index: 0,
                index_span: sp,
            },
            sp,
            cx,
        );
        let t01 = ast.push_expr(
            ExprKind::TupleIndex {
                base: t0,
                index: 1,
                index_span: sp,
            },
            sp,
            cx,
        );
        assert_eq!(ast.format_expr_source(t01, &int), "(t.0).1");

        // 2. TypeConv with Ptr and Func types: (*int)(p), (fn(int) int)(Inc)
        let int_sym = int.intern("int");
        let int_ty = ast.push_type(TypeKind::Named(int_sym), sp, cx);
        let ptr_int = ast.push_type(TypeKind::Ptr(int_ty), sp, cx);
        let p_sym = int.intern("p");
        let p_expr = ast.push_expr(ExprKind::Ident(p_sym), sp, cx);
        let p_args = ast.push_expr_list(&[p_expr]);
        let ptr_conv = ast.push_expr(
            ExprKind::TypeConv {
                ty: ptr_int,
                args: p_args,
            },
            sp,
            cx,
        );
        assert_eq!(ast.format_expr_source(ptr_conv, &int), "(*int)(p)");

        let fn_params = ast.push_type_list(&[int_ty]);
        let fn_ty = ast.push_type(
            TypeKind::Func {
                params: fn_params,
                return_type: Some(int_ty),
                is_variadic: false,
            },
            sp,
            cx,
        );
        let inc_sym = int.intern("Inc");
        let inc_expr = ast.push_expr(ExprKind::Ident(inc_sym), sp, cx);
        let inc_args = ast.push_expr_list(&[inc_expr]);
        let fn_conv = ast.push_expr(
            ExprKind::TypeConv {
                ty: fn_ty,
                args: inc_args,
            },
            sp,
            cx,
        );
        assert_eq!(ast.format_expr_source(fn_conv, &int), "(fn(int) int)(Inc)");

        // 3. Postfix StructLit chain in `if` header and `for` init/post
        let flag_sym = int.intern("Flag");
        let ok_sym = int.intern("Ok");
        let true_expr = ast.push_expr(ExprKind::BoolLit(true), sp, cx);
        let finit = ast.push_field_init(ok_sym, sp, true_expr, sp, cx);
        let finits = ast.push_field_init_list(&[finit]);
        let struct_lit = ast.push_expr(
            ExprKind::StructLit {
                pkg: None,
                name: flag_sym,
                name_span: sp,
                type_args: IdxRange::EMPTY,
                fields: finits,
            },
            sp,
            cx,
        );
        let cond = ast.push_expr(
            ExprKind::Field {
                base: struct_lit,
                field: ok_sym,
                field_span: sp,
            },
            sp,
            cx,
        );
        let empty_blk = ast.push_stmt(StmtKind::Block(IdxRange::EMPTY), sp, cx);
        let if_stmt = ast.push_stmt(
            StmtKind::If {
                cond,
                then_block: empty_blk,
                else_branch: None,
            },
            sp,
            cx,
        );
        assert_eq!(
            ast.format_stmt_source(if_stmt, &int),
            "if (Flag{Ok: true}).Ok {}"
        );

        let x_sym = int.intern("x");
        let x_ident = ast.push_expr(ExprKind::Ident(x_sym), sp, cx);
        let for_init = ast.push_stmt(
            StmtKind::ShortVarDecl {
                name: x_sym,
                name_span: sp,
                init: struct_lit,
            },
            sp,
            cx,
        );
        let for_post = ast.push_stmt(
            StmtKind::Assign {
                target: x_ident,
                value: struct_lit,
            },
            sp,
            cx,
        );
        let for_stmt = ast.push_stmt(
            StmtKind::For {
                init: Some(for_init),
                cond: Some(cond),
                post: Some(for_post),
                body: empty_blk,
            },
            sp,
            cx,
        );
        assert_eq!(
            ast.format_stmt_source(for_stmt, &int),
            "for x := (Flag{Ok: true}); (Flag{Ok: true}).Ok; x = (Flag{Ok: true}) {}"
        );
    }
}
