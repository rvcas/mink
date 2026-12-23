use std::collections::HashMap;
use std::fmt;

use mink_ast::{Ast, BinaryOp, DeclId, DeclKind, ExprId, ExprKind, StmtId, StmtKind, TypeId, TypeKind, UnaryOp};
use mink_diagnostics::{Diagnostic, DiagnosticBag};
use mink_span::{Interner, Span, Symbol};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct FuncId(pub u32);

impl FuncId {
    #[inline]
    pub const fn index(self) -> usize {
        self.0 as usize
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct LocalId(pub u32);

impl LocalId {
    #[inline]
    pub const fn index(self) -> usize {
        self.0 as usize
    }
}

/// Resolved semantic type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Ty {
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
    /// Local inference variable for untyped integer literals inside a function body.
    IntVar(u32),
    Error,
}

impl Ty {
    pub const fn is_integer(self) -> bool {
        matches!(
            self,
            Self::Int
                | Self::Uint
                | Self::I8
                | Self::I16
                | Self::I32
                | Self::I64
                | Self::U8
                | Self::U16
                | Self::U32
                | Self::U64
                | Self::IntVar(_)
        )
    }

    pub const fn is_signed_int(self) -> bool {
        matches!(
            self,
            Self::Int | Self::I8 | Self::I16 | Self::I32 | Self::I64 | Self::IntVar(_)
        )
    }

    pub const fn is_unsigned_int(self) -> bool {
        matches!(self, Self::Uint | Self::U8 | Self::U16 | Self::U32 | Self::U64)
    }

    pub const fn bit_width(self) -> Option<u32> {
        match self {
            Self::Bool | Self::I8 | Self::U8 => Some(8),
            Self::I16 | Self::U16 => Some(16),
            Self::I32 | Self::U32 | Self::F32 => Some(32),
            Self::Int | Self::Uint | Self::I64 | Self::U64 | Self::F64 => Some(64),
            Self::Unit | Self::IntVar(_) | Self::Error => None,
        }
    }
}

impl fmt::Display for Ty {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let s = match self {
            Self::Unit => "()",
            Self::Bool => "bool",
            Self::Int => "int",
            Self::Uint => "uint",
            Self::I8 => "i8",
            Self::I16 => "i16",
            Self::I32 => "i32",
            Self::I64 => "i64",
            Self::U8 => "u8",
            Self::U16 => "u16",
            Self::U32 => "u32",
            Self::U64 => "u64",
            Self::F32 => "f32",
            Self::F64 => "f64",
            Self::IntVar(_) => "{integer}",
            Self::Error => "<error>",
        };
        f.write_str(s)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Resolution {
    Local(LocalId),
    Func(FuncId),
}

#[derive(Debug, Clone)]
pub struct FuncSig {
    pub id: FuncId,
    pub decl: DeclId,
    pub name: Symbol,
    pub name_span: Span,
    pub params: Vec<(Symbol, Ty, Span)>,
    pub return_ty: Ty,
    pub return_span: Span,
    pub body: StmtId,
}

#[derive(Debug, Clone)]
pub struct LocalInfo {
    pub id: LocalId,
    pub name: Symbol,
    pub ty: Ty,
    pub span: Span,
}

/// Dense Data-Oriented side-tables produced by semantic analysis and indexed
/// directly by AST IDs (`DeclId`, `StmtId`, `ExprId`).
#[derive(Debug)]
pub struct TypedPackage {
    pub functions: Vec<FuncSig>,
    pub decl_to_func: Vec<Option<FuncId>>,
    pub func_locals: Vec<Vec<LocalInfo>>,
    pub expr_types: Vec<Ty>,
    pub expr_resolutions: Vec<Option<Resolution>>,
    pub stmt_locals: Vec<Option<LocalId>>,
}

/// Runs name resolution and local Hindley-Milner / bidirectional type checking
/// over a parsed [`Ast`].
pub fn check_package(
    ast: &Ast,
    interner: &Interner,
    diagnostics: &mut DiagnosticBag,
) -> TypedPackage {
    let mut checker = PackageChecker {
        ast,
        interner,
        diagnostics,
        functions: Vec::new(),
        func_by_name: HashMap::new(),
        decl_to_func: vec![None; ast.decls.len()],
        func_locals: Vec::new(),
        expr_types: vec![Ty::Error; ast.exprs.len()],
        expr_resolutions: vec![None; ast.exprs.len()],
        stmt_locals: vec![None; ast.stmts.len()],
    };
    checker.collect_signatures();
    checker.check_bodies();

    TypedPackage {
        functions: checker.functions,
        decl_to_func: checker.decl_to_func,
        func_locals: checker.func_locals,
        expr_types: checker.expr_types,
        expr_resolutions: checker.expr_resolutions,
        stmt_locals: checker.stmt_locals,
    }
}

struct PackageChecker<'a> {
    ast: &'a Ast,
    interner: &'a Interner,
    diagnostics: &'a mut DiagnosticBag,
    functions: Vec<FuncSig>,
    func_by_name: HashMap<Symbol, FuncId>,
    decl_to_func: Vec<Option<FuncId>>,
    func_locals: Vec<Vec<LocalInfo>>,
    expr_types: Vec<Ty>,
    expr_resolutions: Vec<Option<Resolution>>,
    stmt_locals: Vec<Option<LocalId>>,
}

impl<'a> PackageChecker<'a> {
    fn collect_signatures(&mut self) {
        for &decl_id in &self.ast.top_level {
            let DeclKind::Func {
                name,
                name_span,
                params,
                return_type,
                body,
            } = self.ast.decl_kind(decl_id)
            else {
                continue;
            };

            if let Some(&prev_id) = self.func_by_name.get(&name) {
                let prev = &self.functions[prev_id.index()];
                let fn_name = self.interner.resolve(name);
                self.diagnostics.push(
                    Diagnostic::error(format!("duplicate function `{fn_name}`"))
                        .with_code("E0200")
                        .with_label(name_span, format!("`{fn_name}` redefined here"))
                        .with_secondary_label(prev.name_span, "previous definition here"),
                );
                continue;
            }

            let mut seen_params: HashMap<Symbol, Span> = HashMap::new();
            let mut param_sigs = Vec::new();
            for &pid in self.ast.param_slice(params) {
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
                None => (Ty::Unit, name_span),
            };

            let id = FuncId(self.functions.len() as u32);
            self.functions.push(FuncSig {
                id,
                decl: decl_id,
                name,
                name_span,
                params: param_sigs,
                return_ty,
                return_span,
                body,
            });
            self.func_by_name.insert(name, id);
            self.decl_to_func[decl_id.index()] = Some(id);
            self.func_locals.push(Vec::new());
        }
    }

    fn resolve_type(&mut self, id: TypeId) -> Ty {
        match self.ast.type_kind(id) {
            TypeKind::Named(sym) => match self.interner.resolve(sym) {
                "bool" => Ty::Bool,
                "int" => Ty::Int,
                "uint" => Ty::Uint,
                "i8" => Ty::I8,
                "i16" => Ty::I16,
                "i32" => Ty::I32,
                "i64" => Ty::I64,
                "u8" | "byte" => Ty::U8,
                "u16" => Ty::U16,
                "u32" => Ty::U32,
                "u64" => Ty::U64,
                "f32" => Ty::F32,
                "f64" => Ty::F64,
                other => {
                    let span = self.ast.type_span(id);
                    self.diagnostics.push(
                        Diagnostic::error(format!("unknown type `{other}`"))
                            .with_code("E0202")
                            .with_label(span, "not found in this scope"),
                    );
                    Ty::Error
                }
            },
            TypeKind::Error => Ty::Error,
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
                locals: Vec::new(),
                int_vars: Vec::new(),
                loop_depth: 0,
                touched_exprs: Vec::new(),
            };
            body_checker.check();
        }
    }
}

struct FnChecker<'a, 'b> {
    pkg: &'a mut PackageChecker<'b>,
    func: &'a FuncSig,
    scopes: Vec<HashMap<Symbol, LocalId>>,
    locals: Vec<LocalInfo>,
    /// Union-find / substitution table for local integer literal type variables.
    int_vars: Vec<Option<Ty>>,
    loop_depth: u32,
    touched_exprs: Vec<ExprId>,
}

impl<'a, 'b> FnChecker<'a, 'b> {
    fn check(mut self) {
        for &(name, ty, span) in &self.func.params {
            let lid = self.define_local(name, ty, span);
            self.scopes[0].insert(name, lid);
        }

        let returns = self.check_stmt(self.func.body);
        if self.func.return_ty != Ty::Unit && self.func.return_ty != Ty::Error && !returns {
            let fn_name = self.pkg.interner.resolve(self.func.name);
            let body_span = self.pkg.ast.stmt_span(self.func.body);
            self.pkg.diagnostics.push(
                Diagnostic::error(format!(
                    "function `{fn_name}` does not return a value on all paths"
                ))
                .with_code("E0210")
                .with_label(
                    self.func.return_span,
                    format!("expected return type `{}`", self.func.return_ty),
                )
                .with_secondary_label(body_span, "control flow can reach end of function body")
                .with_help("add an explicit `return` statement (Mink has no implicit returns)"),
            );
        }

        // Finalize any unconstrained integer literal vars to `int`.
        for i in 0..self.int_vars.len() {
            if self.int_vars[i].is_none() {
                self.int_vars[i] = Some(Ty::Int);
            }
        }
        for i in 0..self.locals.len() {
            let resolved = self.resolve_ty(self.locals[i].ty);
            self.locals[i].ty = resolved;
        }
        for &eid in &self.touched_exprs {
            let resolved = self.resolve_ty(self.pkg.expr_types[eid.index()]);
            self.pkg.expr_types[eid.index()] = resolved;
        }

        self.pkg.func_locals[self.func.id.index()] = self.locals;
    }

    fn define_local(&mut self, name: Symbol, ty: Ty, span: Span) -> LocalId {
        let id = LocalId(self.locals.len() as u32);
        self.locals.push(LocalInfo { id, name, ty, span });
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

    fn fresh_int_var(&mut self) -> Ty {
        let id = self.int_vars.len() as u32;
        self.int_vars.push(None);
        Ty::IntVar(id)
    }

    fn resolve_ty(&self, mut ty: Ty) -> Ty {
        while let Ty::IntVar(v) = ty {
            match self.int_vars[v as usize] {
                Some(next) if next != ty => ty = next,
                _ => break,
            }
        }
        ty
    }

    fn unify(&mut self, expected: Ty, actual: Ty) -> Result<Ty, (Ty, Ty)> {
        let a = self.resolve_ty(expected);
        let b = self.resolve_ty(actual);
        if a == b {
            return Ok(a);
        }
        if a == Ty::Error || b == Ty::Error {
            return Ok(Ty::Error);
        }
        match (a, b) {
            (Ty::IntVar(v), other) if other.is_integer() => {
                self.int_vars[v as usize] = Some(other);
                Ok(other)
            }
            (other, Ty::IntVar(v)) if other.is_integer() => {
                self.int_vars[v as usize] = Some(other);
                Ok(other)
            }
            _ => Err((a, b)),
        }
    }

    /// Typechecks a statement and returns `true` if execution definitely exits
    /// the enclosing function (e.g. via `return` or an infinite loop without `break`).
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
                if init_ty == Ty::Unit {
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
            StmtKind::Assign {
                target,
                target_span,
                value,
            } => {
                let Some(lid) = self.lookup_local(target) else {
                    let name = self.pkg.interner.resolve(target);
                    self.pkg.diagnostics.push(
                        Diagnostic::error(format!("cannot find variable `{name}` in this scope"))
                            .with_code("E0205")
                            .with_label(target_span, "not declared in this scope")
                            .with_help(format!("use `{name} := ...` to declare a new variable")),
                    );
                    self.check_expr(value, None);
                    return false;
                };
                self.pkg.stmt_locals[id.index()] = Some(lid);
                let expected = self.resolve_ty(self.locals[lid.index()].ty);
                let val_ty = self.check_expr(value, Some(expected));
                if let Err((exp, got)) = self.unify(expected, val_ty) {
                    let val_span = self.pkg.ast.expr_span(value);
                    let decl_span = self.locals[lid.index()].span;
                    self.pkg.diagnostics.push(
                        Diagnostic::error(format!("mismatched types: expected `{exp}`, found `{got}`"))
                            .with_code("E0206")
                            .with_label(val_span, format!("expected `{exp}`, found `{got}`"))
                            .with_secondary_label(decl_span, format!("variable has type `{exp}`")),
                    );
                }
                false
            }
            StmtKind::Expr(expr) => {
                self.check_expr(expr, None);
                false
            }
            StmtKind::If {
                cond,
                then_block,
                else_branch,
            } => {
                let cond_ty = self.check_expr(cond, Some(Ty::Bool));
                if let Err((exp, got)) = self.unify(Ty::Bool, cond_ty) {
                    let span = self.pkg.ast.expr_span(cond);
                    self.pkg.diagnostics.push(
                        Diagnostic::error(format!("`if` condition must be `bool`, found `{got}`"))
                            .with_code("E0207")
                            .with_label(span, format!("expected `{exp}`, found `{got}`")),
                    );
                }
                let then_returns = self.check_stmt(then_block);
                let else_returns = match else_branch {
                    Some(eb) => self.check_stmt(eb),
                    None => false,
                };
                then_returns && else_returns
            }
            StmtKind::For { cond, body } => {
                if let Some(c) = cond {
                    let cond_ty = self.check_expr(c, Some(Ty::Bool));
                    if let Err((exp, got)) = self.unify(Ty::Bool, cond_ty) {
                        let span = self.pkg.ast.expr_span(c);
                        self.pkg.diagnostics.push(
                            Diagnostic::error(format!(
                                "`for` condition must be `bool`, found `{got}`"
                            ))
                            .with_code("E0207")
                            .with_label(span, format!("expected `{exp}`, found `{got}`")),
                        );
                    }
                }
                self.loop_depth += 1;
                self.check_stmt(body);
                self.loop_depth -= 1;
                // Only an infinite loop without any `break` would definitely diverge;
                // keep Slice 1 conservative unless no break exists.
                cond.is_none() && !self.contains_break(body)
            }
            StmtKind::Return(expr) => {
                let expected = self.func.return_ty;
                let stmt_span = self.pkg.ast.stmt_span(id);
                match (expected, expr) {
                    (Ty::Unit, None) => {}
                    (Ty::Unit, Some(e)) => {
                        let actual = self.check_expr(e, None);
                        let e_span = self.pkg.ast.expr_span(e);
                        self.pkg.diagnostics.push(
                            Diagnostic::error(format!(
                                "cannot return value of type `{actual}` from a function with no return type"
                            ))
                            .with_code("E0208")
                            .with_label(e_span, "unexpected return value")
                            .with_secondary_label(
                                self.func.name_span,
                                "function has no declared return type",
                            ),
                        );
                    }
                    (Ty::Error, None) => {}
                    (exp, None) => {
                        self.pkg.diagnostics.push(
                            Diagnostic::error(format!(
                                "missing return value: expected `{exp}`"
                            ))
                            .with_code("E0209")
                            .with_label(stmt_span, format!("expected a value of type `{exp}`"))
                            .with_secondary_label(
                                self.func.return_span,
                                format!("return type `{exp}` declared here"),
                            ),
                        );
                    }
                    (exp, Some(e)) => {
                        let actual = self.check_expr(e, Some(exp));
                        if let Err((exp, got)) = self.unify(exp, actual) {
                            let e_span = self.pkg.ast.expr_span(e);
                            self.pkg.diagnostics.push(
                                Diagnostic::error(format!(
                                    "mismatched return type: expected `{exp}`, found `{got}`"
                                ))
                                .with_code("E0206")
                                .with_label(e_span, format!("expected `{exp}`, found `{got}`"))
                                .with_secondary_label(
                                    self.func.return_span,
                                    format!("return type `{exp}` declared here"),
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
            // Inner loops absorb their own `break`.
            StmtKind::For { .. } => false,
            _ => false,
        }
    }

    fn check_expr(&mut self, id: ExprId, expected: Option<Ty>) -> Ty {
        let ty = match self.pkg.ast.expr_kind(id) {
            ExprKind::IntLit(_) => match expected.map(|t| self.resolve_ty(t)) {
                Some(t) if t.is_integer() => t,
                _ => self.fresh_int_var(),
            },
            ExprKind::BoolLit(_) => Ty::Bool,
            ExprKind::Ident(sym) => {
                if let Some(lid) = self.lookup_local(sym) {
                    self.pkg.expr_resolutions[id.index()] = Some(Resolution::Local(lid));
                    self.resolve_ty(self.locals[lid.index()].ty)
                } else if let Some(&fid) = self.pkg.func_by_name.get(&sym) {
                    self.pkg.expr_resolutions[id.index()] = Some(Resolution::Func(fid));
                    // Function symbol used directly (only valid as a call callee in Slice 1).
                    Ty::Error
                } else {
                    let name = self.pkg.interner.resolve(sym);
                    let span = self.pkg.ast.expr_span(id);
                    self.pkg.diagnostics.push(
                        Diagnostic::error(format!("cannot find `{name}` in this scope"))
                            .with_code("E0205")
                            .with_label(span, "not found in this scope"),
                    );
                    Ty::Error
                }
            }
            ExprKind::Unary { op, operand } => match op {
                UnaryOp::Neg => {
                    let inner = self.check_expr(operand, expected);
                    let inner = self.resolve_ty(inner);
                    if inner != Ty::Error && !inner.is_signed_int() {
                        let span = self.pkg.ast.expr_span(operand);
                        self.pkg.diagnostics.push(
                            Diagnostic::error(format!(
                                "cannot apply unary `-` to type `{inner}`"
                            ))
                            .with_code("E0212")
                            .with_label(span, "expected a signed integer"),
                        );
                        Ty::Error
                    } else {
                        inner
                    }
                }
                UnaryOp::Not => {
                    let inner = self.check_expr(operand, Some(Ty::Bool));
                    if let Err((exp, got)) = self.unify(Ty::Bool, inner) {
                        let span = self.pkg.ast.expr_span(operand);
                        self.pkg.diagnostics.push(
                            Diagnostic::error(format!(
                                "cannot apply unary `!` to type `{got}`"
                            ))
                            .with_code("E0212")
                            .with_label(span, format!("expected `{exp}`, found `{got}`")),
                        );
                        Ty::Error
                    } else {
                        Ty::Bool
                    }
                }
            },
            ExprKind::Binary { op, lhs, rhs } => self.check_binary(id, op, lhs, rhs, expected),
            ExprKind::Call { callee, args } => self.check_call(id, callee, args),
            ExprKind::Error => Ty::Error,
        };

        self.pkg.expr_types[id.index()] = ty;
        self.touched_exprs.push(id);
        ty
    }

    fn check_binary(
        &mut self,
        expr_id: ExprId,
        op: BinaryOp,
        lhs: ExprId,
        rhs: ExprId,
        expected: Option<Ty>,
    ) -> Ty {
        let span = self.pkg.ast.expr_span(expr_id);
        match op {
            BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul | BinaryOp::Div | BinaryOp::Mod => {
                let lt = self.check_expr(lhs, expected);
                let rt = self.check_expr(rhs, Some(self.resolve_ty(lt)));
                match self.unify(lt, rt) {
                    Ok(unified) => {
                        let unified = self.resolve_ty(unified);
                        if unified != Ty::Error && !unified.is_integer() {
                            self.pkg.diagnostics.push(
                                Diagnostic::error(format!(
                                    "cannot apply `{}` to `{unified}`",
                                    op.as_str()
                                ))
                                .with_code("E0213")
                                .with_label(span, "expected integer operands"),
                            );
                            Ty::Error
                        } else {
                            unified
                        }
                    }
                    Err((a, b)) => {
                        self.pkg.diagnostics.push(
                            Diagnostic::error(format!(
                                "cannot apply `{}` to `{a}` and `{b}`",
                                op.as_str()
                            ))
                            .with_code("E0213")
                            .with_label(self.pkg.ast.expr_span(lhs), format!("has type `{a}`"))
                            .with_secondary_label(
                                self.pkg.ast.expr_span(rhs),
                                format!("has type `{b}`"),
                            ),
                        );
                        Ty::Error
                    }
                }
            }
            BinaryOp::Lt | BinaryOp::LtEq | BinaryOp::Gt | BinaryOp::GtEq => {
                let lt = self.check_expr(lhs, None);
                let rt = self.check_expr(rhs, Some(self.resolve_ty(lt)));
                match self.unify(lt, rt) {
                    Ok(unified) => {
                        let unified = self.resolve_ty(unified);
                        if unified != Ty::Error && !unified.is_integer() {
                            self.pkg.diagnostics.push(
                                Diagnostic::error(format!(
                                    "cannot compare `{unified}` with `{}`",
                                    op.as_str()
                                ))
                                .with_code("E0213")
                                .with_label(span, "expected ordered integer operands"),
                            );
                        }
                    }
                    Err((a, b)) => {
                        self.pkg.diagnostics.push(
                            Diagnostic::error(format!(
                                "cannot compare `{a}` and `{b}` with `{}`",
                                op.as_str()
                            ))
                            .with_code("E0213")
                            .with_label(self.pkg.ast.expr_span(lhs), format!("has type `{a}`"))
                            .with_secondary_label(
                                self.pkg.ast.expr_span(rhs),
                                format!("has type `{b}`"),
                            ),
                        );
                    }
                }
                Ty::Bool
            }
            BinaryOp::Eq | BinaryOp::NotEq => {
                let lt = self.check_expr(lhs, None);
                let rt = self.check_expr(rhs, Some(self.resolve_ty(lt)));
                if let Err((a, b)) = self.unify(lt, rt) {
                    self.pkg.diagnostics.push(
                        Diagnostic::error(format!(
                            "cannot compare `{a}` and `{b}` with `{}`",
                            op.as_str()
                        ))
                        .with_code("E0213")
                        .with_label(self.pkg.ast.expr_span(lhs), format!("has type `{a}`"))
                        .with_secondary_label(
                            self.pkg.ast.expr_span(rhs),
                            format!("has type `{b}`"),
                        ),
                    );
                }
                Ty::Bool
            }
            BinaryOp::And | BinaryOp::Or => {
                let lt = self.check_expr(lhs, Some(Ty::Bool));
                if let Err((exp, got)) = self.unify(Ty::Bool, lt) {
                    self.pkg.diagnostics.push(
                        Diagnostic::error(format!(
                            "logical `{}` requires `bool`, found `{got}`",
                            op.as_str()
                        ))
                        .with_code("E0213")
                        .with_label(
                            self.pkg.ast.expr_span(lhs),
                            format!("expected `{exp}`, found `{got}`"),
                        ),
                    );
                }
                let rt = self.check_expr(rhs, Some(Ty::Bool));
                if let Err((exp, got)) = self.unify(Ty::Bool, rt) {
                    self.pkg.diagnostics.push(
                        Diagnostic::error(format!(
                            "logical `{}` requires `bool`, found `{got}`",
                            op.as_str()
                        ))
                        .with_code("E0213")
                        .with_label(
                            self.pkg.ast.expr_span(rhs),
                            format!("expected `{exp}`, found `{got}`"),
                        ),
                    );
                }
                Ty::Bool
            }
        }
    }

    fn check_call(
        &mut self,
        call_id: ExprId,
        callee: ExprId,
        args: mink_ast::IdxRange<ExprId>,
    ) -> Ty {
        let arg_ids: Vec<ExprId> = self.pkg.ast.expr_slice(args).to_vec();
        let callee_span = self.pkg.ast.expr_span(callee);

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
                    return Ty::Error;
                }
            },
            ExprKind::Error => {
                for arg in arg_ids {
                    self.check_expr(arg, None);
                }
                return Ty::Error;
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
                return Ty::Error;
            }
        };

        let target = self.pkg.functions[func_id.index()].clone();
        self.pkg.expr_resolutions[call_id.index()] = Some(Resolution::Func(func_id));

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
                .with_label(call_span, format!("expected {} argument(s)", target.params.len()))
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
                self.pkg.diagnostics.push(
                    Diagnostic::error(format!(
                        "mismatched argument type: expected `{exp}`, found `{got}`"
                    ))
                    .with_code("E0206")
                    .with_label(arg_span, format!("expected `{exp}`, found `{got}`"))
                    .with_secondary_label(param_span, format!("parameter expects `{exp}`")),
                );
            }
        }

        target.return_ty
    }
}
