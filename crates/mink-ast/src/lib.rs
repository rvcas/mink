use std::fmt::Write;
use std::marker::PhantomData;
use std::ops::Range;

use mink_span::{Interner, Span, Symbol, SyntaxContext};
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

define_id!(DeclId);
define_id!(ParamId);
define_id!(FieldId);
define_id!(FieldInitId);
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
    AddrOf,
    Deref,
}

impl UnaryOp {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Neg => "-",
            Self::Not => "!",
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

/// Method receiver on an `impl` function (`self` or `*self`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReceiverKind {
    None,
    Value(Span),
    Ptr(Span),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeclKind {
    Func {
        name: Symbol,
        name_span: Span,
        receiver: ReceiverKind,
        params: IdxRange<ParamId>,
        return_type: Option<TypeId>,
        body: StmtId,
    },
    Struct {
        name: Symbol,
        name_span: Span,
        fields: IdxRange<FieldId>,
    },
    Impl {
        target_name: Symbol,
        target_span: Span,
        methods: IdxRange<DeclId>,
    },
    Error,
}

#[derive(Soars, Debug, Clone, Copy, PartialEq, Eq)]
#[soa_derive(Debug, PartialEq, Eq)]
pub struct DeclNode {
    pub kind: DeclKind,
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TypeKind {
    Named(Symbol),
    Ptr(TypeId),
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
    Assign {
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
    For {
        cond: Option<ExprId>,
        body: StmtId,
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
    BoolLit(bool),
    Ident(Symbol),
    SelfValue,
    Tuple(IdxRange<ExprId>),
    StructLit {
        name: Symbol,
        name_span: Span,
        fields: IdxRange<FieldInitId>,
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

    pub decls: Soa<DeclNode>,
    pub params: Soa<ParamNode>,
    pub fields: Soa<FieldNode>,
    pub field_inits: Soa<FieldInitNode>,
    pub types: Soa<TypeNode>,
    pub stmts: Soa<StmtNode>,
    pub exprs: Soa<ExprNode>,

    pub top_level: Vec<DeclId>,
    pub decl_lists: Vec<DeclId>,
    pub param_lists: Vec<ParamId>,
    pub field_lists: Vec<FieldId>,
    pub field_init_lists: Vec<FieldInitId>,
    pub type_lists: Vec<TypeId>,
    pub stmt_lists: Vec<StmtId>,
    pub expr_lists: Vec<ExprId>,
}

impl Ast {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push_decl(&mut self, kind: DeclKind, span: Span, context: SyntaxContext) -> DeclId {
        let id = DeclId(self.decls.len() as u32);
        self.decls.push(DeclNode {
            kind,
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
    pub fn decl_span(&self, id: DeclId) -> Span {
        self.decls.span()[id.index()]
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
    pub fn expr_kind(&self, id: ExprId) -> ExprKind {
        self.exprs.kind()[id.index()]
    }

    #[inline]
    pub fn expr_span(&self, id: ExprId) -> Span {
        self.exprs.span()[id.index()]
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
    pub fn field_slice(&self, range: IdxRange<FieldId>) -> &[FieldId] {
        &self.field_lists[range.as_range()]
    }

    #[inline]
    pub fn field_init_slice(&self, range: IdxRange<FieldInitId>) -> &[FieldInitId] {
        &self.field_init_lists[range.as_range()]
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
        match self.package_name {
            Some(pkg) => {
                let _ = writeln!(out, "Package {}", interner.resolve(pkg));
            }
            None => {
                let _ = writeln!(out, "Package <missing>");
            }
        }
        for &decl_id in &self.top_level {
            self.fmt_decl(decl_id, interner, 1, &mut out);
        }
        out
    }

    fn fmt_decl(&self, id: DeclId, interner: &Interner, indent: usize, out: &mut String) {
        let pad = "  ".repeat(indent);
        match self.decl_kind(id) {
            DeclKind::Func {
                name,
                receiver,
                params,
                return_type,
                body,
                ..
            } => {
                let _ = write!(out, "{pad}Func {}(", interner.resolve(name));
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
                self.fmt_stmt(body, interner, indent + 1, out);
            }
            DeclKind::Struct { name, fields, .. } => {
                let _ = writeln!(out, "{pad}Struct {}", interner.resolve(name));
                let field_pad = "  ".repeat(indent + 1);
                for &fid in self.field_slice(fields) {
                    let fname = interner.resolve(self.fields.name()[fid.index()]);
                    let fty = self.fmt_type_inline(self.fields.ty()[fid.index()], interner);
                    let _ = writeln!(out, "{field_pad}{fname} {fty}");
                }
            }
            DeclKind::Impl {
                target_name,
                methods,
                ..
            } => {
                let _ = writeln!(out, "{pad}Impl {}", interner.resolve(target_name));
                for &mid in self.decl_slice(methods) {
                    self.fmt_decl(mid, interner, indent + 1, out);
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
            TypeKind::Ptr(inner) => format!("*{}", self.fmt_type_inline(inner, interner)),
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
            StmtKind::For { cond, body } => {
                let _ = writeln!(out, "{pad}For");
                if let Some(c) = cond {
                    self.fmt_expr(c, interner, indent + 1, out);
                }
                self.fmt_stmt(body, interner, indent + 1, out);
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
            ExprKind::BoolLit(v) => {
                let _ = writeln!(out, "{pad}Bool({v})");
            }
            ExprKind::Ident(sym) => {
                let _ = writeln!(out, "{pad}Ident({})", interner.resolve(sym));
            }
            ExprKind::SelfValue => {
                let _ = writeln!(out, "{pad}Self");
            }
            ExprKind::Tuple(elems) => {
                let _ = writeln!(out, "{pad}Tuple");
                for &elem in self.expr_slice(elems) {
                    self.fmt_expr(elem, interner, indent + 1, out);
                }
            }
            ExprKind::StructLit { name, fields, .. } => {
                let _ = writeln!(out, "{pad}StructLit {}", interner.resolve(name));
                let field_pad = "  ".repeat(indent + 1);
                for &fid in self.field_init_slice(fields) {
                    let fname = interner.resolve(self.field_inits.name()[fid.index()]);
                    let _ = writeln!(out, "{field_pad}Field {fname}");
                    let val = self.field_inits.value()[fid.index()];
                    self.fmt_expr(val, interner, indent + 2, out);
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
            ExprKind::Error => {
                let _ = writeln!(out, "{pad}ExprError");
            }
        }
    }
}
