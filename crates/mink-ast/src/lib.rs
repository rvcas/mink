use std::fmt::Write;
use std::marker::PhantomData;
use std::ops::Range;

use mink_span::{Interner, PkgId, Span, Symbol, SyntaxContext};
use soa_rs::{Soa, Soars};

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
define_id!(TypeParamId);
define_id!(AssocTypeDeclId);
define_id!(AssocTypeBindId);
define_id!(FieldId);
define_id!(FieldInitId);
define_id!(MapEntryId);
define_id!(VariantId);
define_id!(PatternId);
define_id!(MatchArmId);
define_id!(SelectArmId);
define_id!(TypeId);
define_id!(StmtId);
define_id!(ExprId);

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

#[derive(Soars, Debug, Clone, Copy, PartialEq, Eq)]
#[soa_derive(Debug, PartialEq, Eq)]
pub struct AttrArgNode {
    pub pkg: Option<(Symbol, Span)>,
    pub name: Symbol,
    pub name_span: Span,
    pub span: Span,
    pub context: SyntaxContext,
}

#[derive(Soars, Debug, Clone, Copy, PartialEq, Eq)]
#[soa_derive(Debug, PartialEq, Eq)]
pub struct AttrNode {
    pub name: Symbol,
    pub name_span: Span,
    pub args: IdxRange<AttrArgId>,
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
    Macro {
        name: Symbol,
        name_span: Span,
        params: IdxRange<ParamId>,
        return_type: Option<TypeId>,
        body: StmtId,
        is_derive: bool,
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
    Interface {
        name: Symbol,
        name_span: Span,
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
    pub span: Span,
    pub context: SyntaxContext,
}

#[derive(Soars, Debug, Clone, Copy, PartialEq, Eq)]
#[soa_derive(Debug, PartialEq, Eq)]
pub struct FieldNode {
    pub name: Symbol,
    pub name_span: Span,
    pub ty: TypeId,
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PatternKind {
    Wildcard,
    IntLit(i64),
    BoolLit(bool),
    Ident(Symbol),
    Variant {
        pkg_name: Option<Symbol>,
        enum_name: Option<Symbol>,
        variant_name: Symbol,
        variant_span: Span,
        args: IdxRange<PatternId>,
    },
    Error,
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
    Map {
        key: TypeId,
        val: TypeId,
    },
    Chan(TypeId),
    Ptr(TypeId),
    Func {
        params: IdxRange<TypeId>,
        return_type: Option<TypeId>,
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
        index_name: Option<(Symbol, Span)>,
        value_name: Option<(Symbol, Span)>,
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
    Return(Option<ExprId>),
    Break,
    Continue,
    Error,
}

#[derive(Soars, Debug, Clone, Copy, PartialEq, Eq)]
#[soa_derive(Debug, PartialEq, Eq)]
pub struct StmtNode {
    pub kind: StmtKind,
    pub span: Span,
    pub context: SyntaxContext,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExprKind {
    IntLit(u64),
    FloatLit(u64),
    BoolLit(bool),
    StrLit(Symbol),
    Ident(Symbol),
    SelfValue,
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
    Recv(ExprId),
    Try(ExprId),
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

    pub attrs: Soa<AttrNode>,
    pub attr_args: Soa<AttrArgNode>,
    pub decls: Soa<DeclNode>,
    pub params: Soa<ParamNode>,
    pub type_params: Soa<TypeParamNode>,
    pub assoc_type_decls: Soa<AssocTypeDeclNode>,
    pub assoc_type_binds: Soa<AssocTypeBindNode>,
    pub fields: Soa<FieldNode>,
    pub field_inits: Soa<FieldInitNode>,
    pub map_entries: Soa<MapEntryNode>,
    pub variants: Soa<VariantNode>,
    pub patterns: Soa<PatternNode>,
    pub match_arms: Soa<MatchArmNode>,
    pub select_arms: Soa<SelectArmNode>,
    pub types: Soa<TypeNode>,
    pub stmts: Soa<StmtNode>,
    pub exprs: Soa<ExprNode>,

    pub top_level: Vec<DeclId>,
    pub attr_lists: Vec<AttrId>,
    pub attr_arg_lists: Vec<AttrArgId>,
    pub decl_lists: Vec<DeclId>,
    pub param_lists: Vec<ParamId>,
    pub type_param_lists: Vec<TypeParamId>,
    pub assoc_type_decl_lists: Vec<AssocTypeDeclId>,
    pub assoc_type_bind_lists: Vec<AssocTypeBindId>,
    pub field_lists: Vec<FieldId>,
    pub field_init_lists: Vec<FieldInitId>,
    pub map_entry_lists: Vec<MapEntryId>,
    pub variant_lists: Vec<VariantId>,
    pub pattern_lists: Vec<PatternId>,
    pub match_arm_lists: Vec<MatchArmId>,
    pub select_arm_lists: Vec<SelectArmId>,
    pub type_lists: Vec<TypeId>,
    pub stmt_lists: Vec<StmtId>,
    pub expr_lists: Vec<ExprId>,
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
                name: self.attrs.name()[i],
                name_span: self.attrs.name_span()[i],
                args: self.attrs.args()[i],
                span: self.attrs.span()[i],
                context: self.attrs.context()[i],
            });
        }
        let mut attr_args = Soa::<AttrArgNode>::with_capacity(self.attr_args.len());
        for i in 0..self.attr_args.len() {
            attr_args.push(AttrArgNode {
                pkg: self.attr_args.pkg()[i],
                name: self.attr_args.name()[i],
                name_span: self.attr_args.name_span()[i],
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
                span: self.params.span()[i],
                context: self.params.context()[i],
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
        Self {
            package_name: self.package_name,
            package_span: self.package_span,
            imports,
            packages: self.packages.clone(),
            attrs,
            attr_args,
            decls,
            params,
            type_params,
            assoc_type_decls,
            assoc_type_binds,
            fields,
            field_inits,
            map_entries,
            variants,
            patterns,
            match_arms,
            select_arms,
            types,
            stmts,
            exprs,
            top_level: self.top_level.clone(),
            attr_lists: self.attr_lists.clone(),
            attr_arg_lists: self.attr_arg_lists.clone(),
            decl_lists: self.decl_lists.clone(),
            param_lists: self.param_lists.clone(),
            type_param_lists: self.type_param_lists.clone(),
            assoc_type_decl_lists: self.assoc_type_decl_lists.clone(),
            assoc_type_bind_lists: self.assoc_type_bind_lists.clone(),
            field_lists: self.field_lists.clone(),
            field_init_lists: self.field_init_lists.clone(),
            map_entry_lists: self.map_entry_lists.clone(),
            variant_lists: self.variant_lists.clone(),
            pattern_lists: self.pattern_lists.clone(),
            match_arm_lists: self.match_arm_lists.clone(),
            select_arm_lists: self.select_arm_lists.clone(),
            type_lists: self.type_lists.clone(),
            stmt_lists: self.stmt_lists.clone(),
            expr_lists: self.expr_lists.clone(),
        }
    }
}

impl Ast {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push_attr_arg(
        &mut self,
        pkg: Option<(Symbol, Span)>,
        name: Symbol,
        name_span: Span,
        span: Span,
        context: SyntaxContext,
    ) -> AttrArgId {
        let id = AttrArgId(self.attr_args.len() as u32);
        self.attr_args.push(AttrArgNode {
            pkg,
            name,
            name_span,
            span,
            context,
        });
        id
    }

    pub fn push_attr(
        &mut self,
        name: Symbol,
        name_span: Span,
        args: IdxRange<AttrArgId>,
        span: Span,
        context: SyntaxContext,
    ) -> AttrId {
        let id = AttrId(self.attrs.len() as u32);
        self.attrs.push(AttrNode {
            name,
            name_span,
            args,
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
        span: Span,
        context: SyntaxContext,
    ) -> ParamId {
        let id = ParamId(self.params.len() as u32);
        self.params.push(ParamNode {
            name,
            name_span,
            ty,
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
        let id = FieldId(self.fields.len() as u32);
        self.fields.push(FieldNode {
            name,
            name_span,
            ty,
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
        body: StmtId,
        span: Span,
        context: SyntaxContext,
    ) -> MatchArmId {
        let id = MatchArmId(self.match_arms.len() as u32);
        self.match_arms.push(MatchArmNode {
            pattern,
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
            ExprKind::StrLit(sym) => format!("{:?}", interner.resolve(sym)),
            ExprKind::Ident(sym) => interner.resolve(sym).to_owned(),
            ExprKind::SelfValue => "self".to_owned(),
            ExprKind::GenericInst { base, args } => {
                let parts: Vec<String> = self
                    .type_slice(args)
                    .iter()
                    .map(|&t| self.fmt_type_inline(t, interner))
                    .collect();
                format!(
                    "{}[{}]",
                    self.format_expr_source(base, interner),
                    parts.join(", ")
                )
            }
            ExprKind::Tuple(elems) => {
                let parts: Vec<String> = self
                    .expr_slice(elems)
                    .iter()
                    .map(|&e| self.format_expr_source(e, interner))
                    .collect();
                format!("({})", parts.join(", "))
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
                        let fval = self
                            .format_expr_source(self.field_inits.value()[fid.index()], interner);
                        format!("{fnm}: {fval}")
                    })
                    .collect();
                format!("{head}{{{}}}", fparts.join(", "))
            }
            ExprKind::SliceLit { elem_ty, elems } => {
                let parts: Vec<String> = self
                    .expr_slice(elems)
                    .iter()
                    .map(|&e| self.format_expr_source(e, interner))
                    .collect();
                format!(
                    "[]{}{{{}}}",
                    self.fmt_type_inline(elem_ty, interner),
                    parts.join(", ")
                )
            }
            ExprKind::MapLit {
                key_ty,
                val_ty,
                entries,
            } => {
                let parts: Vec<String> = self
                    .map_entry_slice(entries)
                    .iter()
                    .map(|&eid| {
                        let k =
                            self.format_expr_source(self.map_entries.key()[eid.index()], interner);
                        let v = self
                            .format_expr_source(self.map_entries.value()[eid.index()], interner);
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
                        self.format_expr_source(c, interner)
                    )
                } else {
                    format!("make({})", self.fmt_type_inline(ty, interner))
                }
            }
            ExprKind::Index { base, index } => format!(
                "{}[{}]",
                self.format_expr_source(base, interner),
                self.format_expr_source(index, interner)
            ),
            ExprKind::Slice { base, low, high } => {
                let lo = low
                    .map(|e| self.format_expr_source(e, interner))
                    .unwrap_or_default();
                let hi = high
                    .map(|e| self.format_expr_source(e, interner))
                    .unwrap_or_default();
                format!("{}[{lo}:{hi}]", self.format_expr_source(base, interner))
            }
            ExprKind::Field { base, field, .. } => format!(
                "{}.{}",
                self.format_expr_source(base, interner),
                interner.resolve(field)
            ),
            ExprKind::TupleIndex { base, index, .. } => {
                format!("{}.{index}", self.format_expr_source(base, interner))
            }
            ExprKind::MethodCall {
                receiver,
                method,
                args,
                ..
            } => {
                let parts: Vec<String> = self
                    .expr_slice(args)
                    .iter()
                    .map(|&a| self.format_expr_source(a, interner))
                    .collect();
                format!(
                    "{}.{}({})",
                    self.format_expr_source(receiver, interner),
                    interner.resolve(method),
                    parts.join(", ")
                )
            }
            ExprKind::Unary { op, operand } => format!(
                "({}{})",
                op.as_str(),
                self.format_expr_source(operand, interner)
            ),
            ExprKind::Binary { op, lhs, rhs } => format!(
                "({} {} {})",
                self.format_expr_source(lhs, interner),
                op.as_str(),
                self.format_expr_source(rhs, interner)
            ),
            ExprKind::Call { callee, args } => {
                let parts: Vec<String> = self
                    .expr_slice(args)
                    .iter()
                    .map(|&a| self.format_expr_source(a, interner))
                    .collect();
                format!(
                    "{}({})",
                    self.format_expr_source(callee, interner),
                    parts.join(", ")
                )
            }
            ExprKind::Closure {
                params,
                return_type,
                ..
            } => {
                let parts: Vec<String> = self
                    .param_slice(params)
                    .iter()
                    .map(|&pid| {
                        format!(
                            "{} {}",
                            interner.resolve(self.params.name()[pid.index()]),
                            self.fmt_type_inline(self.params.ty()[pid.index()], interner)
                        )
                    })
                    .collect();
                match return_type {
                    Some(rt) => format!(
                        "fn({}) {} {{ ... }}",
                        parts.join(", "),
                        self.fmt_type_inline(rt, interner)
                    ),
                    None => format!("fn({}) {{ ... }}", parts.join(", ")),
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
                    .map(|&a| self.format_expr_source(a, interner))
                    .collect();
                format!("{qname}!({})", parts.join(", "))
            }
            ExprKind::Recv(inner) => format!("(<-{})", self.format_expr_source(inner, interner)),
            ExprKind::Try(inner) => format!("{}?", self.format_expr_source(inner, interner)),
            ExprKind::Error => "<error>".to_owned(),
        }
    }

    fn fmt_attrs(&self, range: IdxRange<AttrId>, interner: &Interner, pad: &str, out: &mut String) {
        for &aid in self.attr_slice(range) {
            let name = interner.resolve(self.attrs.name()[aid.index()]);
            let args = self.attrs.args()[aid.index()];
            if args.is_empty() {
                let _ = writeln!(out, "{pad}#[{name}]");
            } else {
                let parts: Vec<String> = self
                    .attr_arg_slice(args)
                    .iter()
                    .map(|&arg_id| {
                        let an = interner.resolve(self.attr_args.name()[arg_id.index()]);
                        match self.attr_args.pkg()[arg_id.index()] {
                            Some((ps, _)) => format!("{}.{an}", interner.resolve(ps)),
                            None => an.to_owned(),
                        }
                    })
                    .collect();
                let _ = writeln!(out, "{pad}#[{name}({})]", parts.join(", "));
            }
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
                    let _ = write!(out, "{pname} {pty}");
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
                    let _ = write!(out, "{pname} {pty}");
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
            DeclKind::Interface {
                name,
                assoc_types,
                methods,
                ..
            } => {
                let _ = writeln!(out, "{pad}Interface {}", interner.resolve(name));
                let member_pad = "  ".repeat(indent + 1);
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
            } => {
                let parts: Vec<String> = self
                    .type_slice(params)
                    .iter()
                    .map(|&t| self.fmt_type_inline(t, interner))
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
            PatternKind::IntLit(v) => v.to_string(),
            PatternKind::BoolLit(v) => v.to_string(),
            PatternKind::Ident(sym) => interner.resolve(sym).to_owned(),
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
                for &aid in self.match_arm_slice(arms) {
                    let pat = self.match_arms.pattern()[aid.index()];
                    let body = self.match_arms.body()[aid.index()];
                    let _ = writeln!(
                        out,
                        "{arm_pad}Arm {}",
                        self.fmt_pattern_inline(pat, interner)
                    );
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
                index_name,
                value_name,
                iter,
                body,
            } => {
                let idx_s = index_name.map(|(s, _)| interner.resolve(s)).unwrap_or("_");
                if let Some((vs, _)) = value_name {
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
            StmtKind::Return(expr) => {
                let _ = writeln!(out, "{pad}Return");
                if let Some(e) = expr {
                    self.fmt_expr(e, interner, indent + 1, out);
                }
            }
            StmtKind::Break => {
                let _ = writeln!(out, "{pad}Break");
            }
            StmtKind::Continue => {
                let _ = writeln!(out, "{pad}Continue");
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
            ExprKind::StrLit(sym) => {
                let _ = writeln!(out, "{pad}Str({:?})", interner.resolve(sym));
            }
            ExprKind::Ident(sym) => {
                let _ = writeln!(out, "{pad}Ident({})", interner.resolve(sym));
            }
            ExprKind::SelfValue => {
                let _ = writeln!(out, "{pad}Self");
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
                args,
                ..
            } => {
                let _ = writeln!(out, "{pad}MethodCall(.{})", interner.resolve(method));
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
            ExprKind::Closure {
                params,
                return_type,
                body,
            } => {
                let parts: Vec<String> = self
                    .param_slice(params)
                    .iter()
                    .map(|&pid| {
                        format!(
                            "{} {}",
                            interner.resolve(self.params.name()[pid.index()]),
                            self.fmt_type_inline(self.params.ty()[pid.index()], interner)
                        )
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
            ExprKind::Recv(inner) => {
                let _ = writeln!(out, "{pad}Recv(<-)");
                self.fmt_expr(inner, interner, indent + 1, out);
            }
            ExprKind::Try(inner) => {
                let _ = writeln!(out, "{pad}Try(?)");
                self.fmt_expr(inner, interner, indent + 1, out);
            }
            ExprKind::Error => {
                let _ = writeln!(out, "{pad}ExprError");
            }
        }
    }
}
