//! Exhaustive declaration span attribution (`DeclSpanSet`) and cached runtime diagnostic
//! scoring (`RuntimeEval` / `ExtScore` / `WorldMetrics`).

use std::cmp::Ordering;
use std::collections::HashSet;

use mink_ast::{
    Ast, AttrId, AttrKind, DeclId, DeclKind, ExprId, ExprKind, IdxRange, ParamId, PatternId,
    PatternKind, ReceiverKind, SelectArmKind, StmtId, StmtKind, TypeId, TypeKind, TypeParamId,
};
use mink_diagnostics::{Diagnostic, DiagnosticBag, Severity};
use mink_span::{FileId, Interner, Span, Symbol};

use crate::clone_ast::{apply_stripped_decls, idx_slice};

pub(crate) type DiagSig = (Option<String>, u32, u32, u32, String);

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct ExtScore {
    pub(crate) new_errors: usize,
    pub(crate) swallowed: usize,
    pub(crate) external_reappeared: usize,
}
impl ExtScore {
    pub(crate) const ZERO: Self = Self {
        new_errors: 0,
        swallowed: 0,
        external_reappeared: 0,
    };

    pub(crate) const fn from_new(new_errors: usize) -> Self {
        Self {
            new_errors,
            swallowed: 0,
            external_reappeared: 0,
        }
    }

    /// Componentwise dominance check across all three external-error metrics.
    pub(crate) const fn le_all(self, other: Self) -> bool {
        self.new_errors <= other.new_errors
            && self.swallowed <= other.swallowed
            && self.external_reappeared <= other.external_reappeared
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct WorldMetrics {
    pub(crate) ext: ExtScore,
    pub(crate) internal_reappeared: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct RuntimeEval {
    pub(crate) new_errors: usize,
    error_sigs: Vec<DiagSig>,
    orig_error_sigs: Vec<DiagSig>,
    final_stripped: HashSet<DeclId>,
}

pub(crate) struct ScoredWorld {
    pub(crate) kept: Vec<DeclId>,
    pub(crate) eval: RuntimeEval,
    pub(crate) metrics: WorldMetrics,
}
enum SpanNode {
    Decl(DeclId),
    Stmt(StmtId),
    Expr(ExprId),
    Type(TypeId),
    Pat(PatternId),
}
struct DeclSpanSet {
    ranges: Vec<(u32, u32, u32)>,
}
struct SpanCollector<'a> {
    ast: &'a Ast,
    ranges: Vec<(u32, u32, u32)>,
    stack: Vec<SpanNode>,
}

impl SpanCollector<'_> {
    fn sp(&mut self, sp: Span) {
        if sp.is_dummy() || sp.start > sp.end {
            return;
        }
        let f = sp.file.0;
        let cov = |r: &(u32, u32, u32)| r.0 == f && sp.start >= r.1 && sp.end <= r.2;
        if !self.ranges.last().is_some_and(cov) && !self.ranges.first().is_some_and(cov) {
            self.ranges.push((f, sp.start, sp.end));
        }
    }
    fn osp(&mut self, p: Option<(Symbol, Span)>) {
        if let Some((_, s)) = p {
            self.sp(s);
        }
    }
    fn sp_at(&mut self, s: &[Span], i: usize) {
        if let Some(&sp) = s.get(i) {
            self.sp(sp);
        }
    }
    fn osp_at(&mut self, s: &[Option<(Symbol, Span)>], i: usize) {
        if let Some(&p) = s.get(i) {
            self.osp(p);
        }
    }
    fn at<T: Copy>(&mut self, s: &[T], i: usize, f: fn(T) -> SpanNode) {
        if let Some(&x) = s.get(i) {
            self.stack.push(f(x));
        }
    }
    fn list<T: Copy>(&mut self, p: &[T], r: IdxRange<T>, f: fn(T) -> SpanNode) {
        self.stack.extend(idx_slice(p, r).iter().copied().map(f));
    }
    fn opt<T>(&mut self, o: Option<T>, f: fn(T) -> SpanNode) {
        if let Some(x) = o {
            self.stack.push(f(x));
        }
    }

    fn attrs(&mut self, r: IdxRange<AttrId>) {
        let a = self.ast;
        for &id in idx_slice(&a.attr_lists, r) {
            let i = id.index();
            self.sp_at(a.attrs.span(), i);
            self.sp_at(a.attrs.name_span(), i);
            self.osp_at(a.attrs.pkg(), i);
            match a.attrs.kind().get(i).copied() {
                Some(AttrKind::NameValue(e)) => self.stack.push(SpanNode::Expr(e)),
                Some(AttrKind::List(args)) => {
                    for &g in idx_slice(&a.attr_arg_lists, args) {
                        let j = g.index();
                        self.sp_at(a.attr_args.span(), j);
                        self.osp_at(a.attr_args.key(), j);
                        self.at(a.attr_args.value(), j, SpanNode::Expr);
                    }
                }
                Some(AttrKind::Marker) | None => {}
            }
        }
    }
    fn tparams(&mut self, r: IdxRange<TypeParamId>) {
        let a = self.ast;
        for &id in idx_slice(&a.type_param_lists, r) {
            let i = id.index();
            self.sp_at(a.type_params.span(), i);
            self.sp_at(a.type_params.name_span(), i);
            if let Some(&b) = a.type_params.bounds().get(i) {
                self.list(&a.type_lists, b, SpanNode::Type);
            }
        }
    }
    fn params(&mut self, r: IdxRange<ParamId>) {
        let a = self.ast;
        for &id in idx_slice(&a.param_lists, r) {
            let i = id.index();
            self.sp_at(a.params.span(), i);
            self.sp_at(a.params.name_span(), i);
            self.at(a.params.ty(), i, SpanNode::Type);
        }
    }

    fn visit_decl(&mut self, id: DeclId) {
        let a = self.ast;
        self.sp_at(a.decls.span(), id.index());
        if let Some(&at) = a.decls.attrs().get(id.index()) {
            self.attrs(at);
        }
        let Some(&kind) = a.decls.kind().get(id.index()) else {
            return;
        };
        match kind {
            DeclKind::Func {
                name_span,
                type_params,
                receiver,
                params,
                return_type,
                body,
                ..
            } => {
                self.sp(name_span);
                match receiver {
                    ReceiverKind::Value(s) | ReceiverKind::Ptr(s) => self.sp(s),
                    ReceiverKind::None => {}
                }
                self.tparams(type_params);
                self.params(params);
                self.opt(return_type, SpanNode::Type);
                self.opt(body, SpanNode::Stmt);
            }
            DeclKind::Struct {
                name_span,
                type_params,
                fields,
                ..
            } => {
                self.sp(name_span);
                self.tparams(type_params);
                for &fid in idx_slice(&a.field_lists, fields) {
                    let i = fid.index();
                    self.sp_at(a.fields.span(), i);
                    self.sp_at(a.fields.name_span(), i);
                    if let Some(&fa) = a.fields.attrs().get(i) {
                        self.attrs(fa);
                    }
                    self.at(a.fields.ty(), i, SpanNode::Type);
                }
            }
            DeclKind::Enum {
                name_span,
                type_params,
                variants,
                ..
            } => {
                self.sp(name_span);
                self.tparams(type_params);
                for &vid in idx_slice(&a.variant_lists, variants) {
                    let i = vid.index();
                    self.sp_at(a.variants.span(), i);
                    self.sp_at(a.variants.name_span(), i);
                    if let Some(&vf) = a.variants.fields().get(i) {
                        self.list(&a.type_lists, vf, SpanNode::Type);
                    }
                }
            }
            DeclKind::TypeAlias {
                name_span,
                type_params,
                target: ty,
                ..
            }
            | DeclKind::Newtype {
                name_span,
                type_params,
                underlying: ty,
                ..
            } => {
                self.sp(name_span);
                self.tparams(type_params);
                self.stack.push(SpanNode::Type(ty));
            }
            DeclKind::Interface {
                name_span,
                embedded,
                assoc_types,
                methods,
                ..
            } => {
                self.sp(name_span);
                self.list(&a.type_lists, embedded, SpanNode::Type);
                for &aid in idx_slice(&a.assoc_type_decl_lists, assoc_types) {
                    self.sp_at(a.assoc_type_decls.span(), aid.index());
                    self.sp_at(a.assoc_type_decls.name_span(), aid.index());
                }
                self.list(&a.decl_lists, methods, SpanNode::Decl);
            }
            DeclKind::Impl {
                type_params,
                interface,
                target_type,
                assoc_bindings,
                methods,
            } => {
                self.tparams(type_params);
                self.opt(interface, SpanNode::Type);
                self.stack.push(SpanNode::Type(target_type));
                for &bid in idx_slice(&a.assoc_type_bind_lists, assoc_bindings) {
                    let i = bid.index();
                    self.sp_at(a.assoc_type_binds.span(), i);
                    self.sp_at(a.assoc_type_binds.name_span(), i);
                    self.at(a.assoc_type_binds.ty(), i, SpanNode::Type);
                }
                self.list(&a.decl_lists, methods, SpanNode::Decl);
            }
            DeclKind::Const {
                name_span,
                ty,
                value,
                ..
            } => {
                self.sp(name_span);
                self.opt(ty, SpanNode::Type);
                self.stack.push(SpanNode::Expr(value));
            }
            DeclKind::Var {
                name_span,
                ty,
                init,
                ..
            } => {
                self.sp(name_span);
                self.opt(ty, SpanNode::Type);
                self.opt(init, SpanNode::Expr);
            }
            DeclKind::ExternFunc {
                abi_span,
                name_span,
                params,
                return_type,
                ..
            } => {
                self.sp(abi_span);
                self.sp(name_span);
                self.params(params);
                self.opt(return_type, SpanNode::Type);
            }
            DeclKind::ExternBlock {
                abi_span, items, ..
            } => {
                self.sp(abi_span);
                self.list(&a.decl_lists, items, SpanNode::Decl);
            }
            DeclKind::Macro {
                name_span,
                params,
                return_type,
                body,
                ..
            } => {
                self.sp(name_span);
                self.params(params);
                self.opt(return_type, SpanNode::Type);
                self.stack.push(SpanNode::Stmt(body));
            }
            DeclKind::MacroCall {
                pkg,
                name_span,
                args,
                ..
            } => {
                self.osp(pkg);
                self.sp(name_span);
                self.list(&a.expr_lists, args, SpanNode::Expr);
            }
            DeclKind::Error => {}
        }
    }

    fn visit_stmt(&mut self, id: StmtId) {
        let a = self.ast;
        self.sp_at(a.stmts.span(), id.index());
        let Some(&kind) = a.stmts.kind().get(id.index()) else {
            return;
        };
        match kind {
            StmtKind::ShortVarDecl {
                name_span, init, ..
            } => {
                self.sp(name_span);
                self.stack.push(SpanNode::Expr(init));
            }
            StmtKind::MultiShortVarDecl { names, values } => {
                for &b in idx_slice(&a.binding_lists, names) {
                    self.sp_at(a.bindings.span(), b.index());
                }
                self.list(&a.expr_lists, values, SpanNode::Expr);
            }
            StmtKind::VarDecl {
                name_span,
                ty,
                init,
                ..
            } => {
                self.sp(name_span);
                self.stack.push(SpanNode::Type(ty));
                self.opt(init, SpanNode::Expr);
            }
            StmtKind::Const {
                name_span,
                ty,
                value,
                ..
            } => {
                self.sp(name_span);
                self.opt(ty, SpanNode::Type);
                self.stack.push(SpanNode::Expr(value));
            }
            StmtKind::Assign {
                target: x,
                value: y,
            }
            | StmtKind::CompoundAssign {
                target: x,
                value: y,
                ..
            }
            | StmtKind::Send { chan: x, value: y } => {
                self.stack.extend([SpanNode::Expr(x), SpanNode::Expr(y)])
            }
            StmtKind::MultiAssign { targets, values } => {
                self.list(&a.expr_lists, targets, SpanNode::Expr);
                self.list(&a.expr_lists, values, SpanNode::Expr);
            }
            StmtKind::Expr(e) | StmtKind::Go { expr: e } | StmtKind::Defer { expr: e } => {
                self.stack.push(SpanNode::Expr(e))
            }
            StmtKind::Block(s) => self.list(&a.stmt_lists, s, SpanNode::Stmt),
            StmtKind::If {
                cond,
                then_block,
                else_branch,
            } => {
                self.stack
                    .extend([SpanNode::Expr(cond), SpanNode::Stmt(then_block)]);
                self.opt(else_branch, SpanNode::Stmt);
            }
            StmtKind::Match { scrutinee, arms } => {
                self.stack.push(SpanNode::Expr(scrutinee));
                for &aid in idx_slice(&a.match_arm_lists, arms) {
                    let i = aid.index();
                    self.sp_at(a.match_arms.span(), i);
                    self.at(a.match_arms.pattern(), i, SpanNode::Pat);
                    if let Some(&g) = a.match_arms.guard().get(i) {
                        self.opt(g, SpanNode::Expr);
                    }
                    self.at(a.match_arms.body(), i, SpanNode::Stmt);
                }
            }
            StmtKind::Select { arms } => {
                for &aid in idx_slice(&a.select_arm_lists, arms) {
                    let i = aid.index();
                    self.sp_at(a.select_arms.span(), i);
                    match a.select_arms.kind().get(i).copied() {
                        Some(SelectArmKind::Recv { binding, chan }) => {
                            self.osp(binding);
                            self.stack.push(SpanNode::Expr(chan));
                        }
                        Some(SelectArmKind::Send { chan, value }) => self
                            .stack
                            .extend([SpanNode::Expr(chan), SpanNode::Expr(value)]),
                        Some(SelectArmKind::Default) | None => {}
                    }
                    self.at(a.select_arms.body(), i, SpanNode::Stmt);
                }
            }
            StmtKind::For {
                init,
                cond,
                post,
                body,
            } => {
                self.opt(init, SpanNode::Stmt);
                self.opt(cond, SpanNode::Expr);
                self.opt(post, SpanNode::Stmt);
                self.stack.push(SpanNode::Stmt(body));
            }
            StmtKind::ForRange {
                index_binding,
                value_binding,
                iter,
                body,
            } => {
                for b in [index_binding, value_binding].into_iter().flatten() {
                    self.sp_at(a.bindings.span(), b.index());
                }
                self.stack
                    .extend([SpanNode::Expr(iter), SpanNode::Stmt(body)]);
            }
            StmtKind::MacroCall {
                pkg,
                name_span,
                args,
                ..
            } => {
                self.osp(pkg);
                self.sp(name_span);
                self.list(&a.expr_lists, args, SpanNode::Expr);
            }
            StmtKind::Labeled {
                label_span, body, ..
            } => {
                self.sp(label_span);
                self.stack.push(SpanNode::Stmt(body));
            }
            StmtKind::Return(e) => self.opt(e, SpanNode::Expr),
            StmtKind::Break(l) | StmtKind::Continue(l) => self.osp(l),
            StmtKind::Error => {}
        }
    }

    fn visit_expr(&mut self, id: ExprId) {
        let a = self.ast;
        self.sp_at(a.exprs.span(), id.index());
        let Some(&kind) = a.exprs.kind().get(id.index()) else {
            return;
        };
        match kind {
            ExprKind::IntLit(_)
            | ExprKind::FloatLit(_)
            | ExprKind::BoolLit(_)
            | ExprKind::RuneLit(_)
            | ExprKind::StrLit(_)
            | ExprKind::Ident(_)
            | ExprKind::SelfValue
            | ExprKind::SelfType
            | ExprKind::Error => {}
            ExprKind::Unary { operand: e, .. }
            | ExprKind::Recv(e)
            | ExprKind::Try(e)
            | ExprKind::Spread(e) => {
                self.stack.push(SpanNode::Expr(e));
            }
            ExprKind::Binary { lhs: x, rhs: y, .. }
            | ExprKind::Index { base: x, index: y }
            | ExprKind::ArrayRepeat { value: x, len: y } => {
                self.stack.extend([SpanNode::Expr(x), SpanNode::Expr(y)]);
            }
            ExprKind::Field {
                base,
                field_span: s,
                ..
            }
            | ExprKind::TupleIndex {
                base,
                index_span: s,
                ..
            } => {
                self.sp(s);
                self.stack.push(SpanNode::Expr(base));
            }
            ExprKind::GenericInst { base, args } => {
                self.stack.push(SpanNode::Expr(base));
                self.list(&a.type_lists, args, SpanNode::Type);
            }
            ExprKind::Tuple(es) => self.list(&a.expr_lists, es, SpanNode::Expr),
            ExprKind::StructLit {
                pkg,
                name_span,
                type_args,
                fields,
                ..
            } => {
                self.osp(pkg);
                self.sp(name_span);
                self.list(&a.type_lists, type_args, SpanNode::Type);
                for &fid in idx_slice(&a.field_init_lists, fields) {
                    let i = fid.index();
                    self.sp_at(a.field_inits.span(), i);
                    self.sp_at(a.field_inits.name_span(), i);
                    self.at(a.field_inits.value(), i, SpanNode::Expr);
                }
            }
            ExprKind::SliceLit { elem_ty, elems } => {
                self.stack.push(SpanNode::Type(elem_ty));
                self.list(&a.expr_lists, elems, SpanNode::Expr);
            }
            ExprKind::ArrayLit {
                len,
                elem_ty,
                elems,
            } => {
                self.opt(len, SpanNode::Expr);
                self.stack.push(SpanNode::Type(elem_ty));
                self.list(&a.expr_lists, elems, SpanNode::Expr);
            }
            ExprKind::MapLit {
                key_ty,
                val_ty,
                entries,
            } => {
                self.stack
                    .extend([SpanNode::Type(key_ty), SpanNode::Type(val_ty)]);
                for &mid in idx_slice(&a.map_entry_lists, entries) {
                    let i = mid.index();
                    self.sp_at(a.map_entries.span(), i);
                    self.at(a.map_entries.key(), i, SpanNode::Expr);
                    self.at(a.map_entries.value(), i, SpanNode::Expr);
                }
            }
            ExprKind::Make { ty, cap } => {
                self.stack.push(SpanNode::Type(ty));
                self.opt(cap, SpanNode::Expr);
            }
            ExprKind::Slice { base, low, high } => {
                self.stack.push(SpanNode::Expr(base));
                self.opt(low, SpanNode::Expr);
                self.opt(high, SpanNode::Expr);
            }
            ExprKind::MethodCall {
                receiver,
                method_span,
                type_args,
                args,
                ..
            } => {
                self.sp(method_span);
                self.stack.push(SpanNode::Expr(receiver));
                self.list(&a.type_lists, type_args, SpanNode::Type);
                self.list(&a.expr_lists, args, SpanNode::Expr);
            }
            ExprKind::Call { callee, args } => {
                self.stack.push(SpanNode::Expr(callee));
                self.list(&a.expr_lists, args, SpanNode::Expr);
            }
            ExprKind::TypeConv { ty, args } => {
                self.stack.push(SpanNode::Type(ty));
                self.list(&a.expr_lists, args, SpanNode::Expr);
            }
            ExprKind::Closure {
                params,
                return_type,
                body,
            } => {
                self.params(params);
                self.opt(return_type, SpanNode::Type);
                self.stack.push(SpanNode::Stmt(body));
            }
            ExprKind::MacroCall {
                pkg,
                name_span,
                args,
                ..
            } => {
                self.osp(pkg);
                self.sp(name_span);
                self.list(&a.expr_lists, args, SpanNode::Expr);
            }
            ExprKind::Quote { parts, .. } => {
                for &pid in idx_slice(&a.quote_part_lists, parts) {
                    let i = pid.index();
                    self.sp_at(a.quote_parts.span(), i);
                    if let Some(mink_ast::QuotePartKind::Unquote(expr)) =
                        a.quote_parts.kind().get(i).copied()
                    {
                        self.stack.push(SpanNode::Expr(expr));
                    }
                }
            }
        }
    }

    fn visit_type(&mut self, id: TypeId) {
        let a = self.ast;
        self.sp_at(a.types.span(), id.index());
        let Some(&kind) = a.types.kind().get(id.index()) else {
            return;
        };
        match kind {
            TypeKind::Named(_) | TypeKind::SelfType | TypeKind::Error => {}
            TypeKind::Generic { args, .. } | TypeKind::Tuple(args) => {
                self.list(&a.type_lists, args, SpanNode::Type)
            }
            TypeKind::Qualified {
                pkg_span,
                name_span,
                args,
                ..
            } => {
                self.sp(pkg_span);
                self.sp(name_span);
                self.list(&a.type_lists, args, SpanNode::Type);
            }
            TypeKind::Assoc {
                base, name_span, ..
            } => {
                self.sp(name_span);
                self.stack.push(SpanNode::Type(base));
            }
            TypeKind::Slice(t) | TypeKind::Chan(t) | TypeKind::Ptr(t) => {
                self.stack.push(SpanNode::Type(t))
            }
            TypeKind::Array { len, elem } => self
                .stack
                .extend([SpanNode::Expr(len), SpanNode::Type(elem)]),
            TypeKind::Map { key, val } => self
                .stack
                .extend([SpanNode::Type(key), SpanNode::Type(val)]),
            TypeKind::Func {
                params,
                return_type,
                ..
            } => {
                self.list(&a.type_lists, params, SpanNode::Type);
                self.opt(return_type, SpanNode::Type);
            }
        }
    }

    fn visit_pat(&mut self, id: PatternId) {
        let a = self.ast;
        self.sp_at(a.patterns.span(), id.index());
        let Some(&kind) = a.patterns.kind().get(id.index()) else {
            return;
        };
        match kind {
            PatternKind::Wildcard
            | PatternKind::IntLit { .. }
            | PatternKind::RuneLit(_)
            | PatternKind::BoolLit(_)
            | PatternKind::StrLit(_)
            | PatternKind::Ident(_)
            | PatternKind::Error => {}
            PatternKind::Tuple(ps) | PatternKind::Or(ps) => {
                self.list(&a.pattern_lists, ps, SpanNode::Pat)
            }
            PatternKind::Struct {
                pkg,
                name_span,
                type_args,
                fields,
                ..
            } => {
                self.osp(pkg);
                self.sp(name_span);
                self.list(&a.type_lists, type_args, SpanNode::Type);
                for &fpid in idx_slice(&a.field_pat_lists, fields) {
                    let i = fpid.index();
                    self.sp_at(a.field_pats.span(), i);
                    self.sp_at(a.field_pats.name_span(), i);
                    self.at(a.field_pats.pat(), i, SpanNode::Pat);
                }
            }
            PatternKind::Variant {
                variant_span, args, ..
            } => {
                self.sp(variant_span);
                self.list(&a.pattern_lists, args, SpanNode::Pat);
            }
            PatternKind::Range { lo, hi, .. } => {
                self.stack.extend([SpanNode::Pat(lo), SpanNode::Pat(hi)])
            }
        }
    }
}

impl DeclSpanSet {
    fn from_decls(ast: &Ast, decls: impl IntoIterator<Item = DeclId>) -> Self {
        let mut c = SpanCollector {
            ast,
            ranges: Vec::new(),
            stack: decls.into_iter().map(SpanNode::Decl).collect(),
        };
        while let Some(node) = c.stack.pop() {
            match node {
                SpanNode::Decl(id) => c.visit_decl(id),
                SpanNode::Stmt(id) => c.visit_stmt(id),
                SpanNode::Expr(id) => c.visit_expr(id),
                SpanNode::Type(id) => c.visit_type(id),
                SpanNode::Pat(id) => c.visit_pat(id),
            }
        }
        c.ranges.sort_unstable();
        let mut merged: Vec<(u32, u32, u32)> = Vec::with_capacity(c.ranges.len());
        for (f, s, e) in c.ranges {
            if let Some(last) = merged.last_mut()
                && last.0 == f
                && s <= last.2
            {
                last.2 = last.2.max(e);
            } else {
                merged.push((f, s, e));
            }
        }
        Self { ranges: merged }
    }

    fn contains_sig(&self, sig: &DiagSig) -> bool {
        let (file, start, end) = (sig.1, sig.2, sig.3);
        if file == FileId::DUMMY.0 || start > end {
            return false;
        }
        let idx = self
            .ranges
            .partition_point(|&(f, s, _)| (f, s) <= (file, start));
        idx > 0
            && self
                .ranges
                .get(idx - 1)
                .is_some_and(|&(f, _, e)| f == file && end <= e)
    }
}

fn multiset_diff_split(
    a: &[DiagSig],
    b: &[DiagSig],
    is_int: impl Fn(&DiagSig) -> bool,
) -> (usize, usize) {
    let (mut i, mut j, mut int, mut ext) = (0, 0, 0, 0);
    while let Some(x) = a.get(i) {
        match b.get(j) {
            Some(y) => match x.cmp(y) {
                Ordering::Less => {
                    if is_int(x) {
                        int += 1;
                    } else {
                        ext += 1;
                    }
                    i += 1;
                }
                Ordering::Equal => {
                    i += 1;
                    j += 1;
                }
                Ordering::Greater => j += 1,
            },
            None => {
                for rem in a.get(i..).unwrap_or(&[]) {
                    if is_int(rem) {
                        int += 1;
                    } else {
                        ext += 1;
                    }
                }
                break;
            }
        }
    }
    (int, ext)
}
fn multiset_diff_count(a: &[DiagSig], b: &[DiagSig]) -> usize {
    let (i, e) = multiset_diff_split(a, b, |_| false);
    i + e
}

impl RuntimeEval {
    fn split_reappeared(
        &self,
        base: &Self,
        ast: &Ast,
        only: Option<&HashSet<DeclId>>,
    ) -> (usize, usize) {
        if multiset_diff_count(&self.orig_error_sigs, &base.orig_error_sigs) == 0 {
            return (0, 0);
        }
        let spans = DeclSpanSet::from_decls(
            ast,
            base.final_stripped
                .iter()
                .copied()
                .filter(|d| !self.final_stripped.contains(d) && only.is_none_or(|p| p.contains(d))),
        );
        multiset_diff_split(&self.orig_error_sigs, &base.orig_error_sigs, |s| {
            spans.contains_sig(s)
        })
    }

    pub(crate) fn metrics_vs(&self, base: &Self, ast: &Ast) -> WorldMetrics {
        let swallowed = multiset_diff_count(&base.orig_error_sigs, &self.orig_error_sigs);
        let (internal_reappeared, external_reappeared) = self.split_reappeared(base, ast, None);
        WorldMetrics {
            ext: ExtScore {
                new_errors: self.new_errors,
                swallowed,
                external_reappeared,
            },
            internal_reappeared,
        }
    }

    pub(crate) fn reappeared_in_decls(
        &self,
        base: &Self,
        ast: &Ast,
        poisoned: &HashSet<DeclId>,
    ) -> usize {
        self.split_reappeared(base, ast, Some(poisoned)).0
    }
}

fn diag_sig(d: &Diagnostic) -> DiagSig {
    let (f, s, e) = d
        .labels
        .iter()
        .find(|l| l.primary && !l.span.is_dummy())
        .or_else(|| d.labels.iter().find(|l| !l.span.is_dummy()))
        .map_or((FileId::DUMMY.0, 0, 0), |l| {
            (l.span.file.0, l.span.start, l.span.end)
        });
    (d.code.clone(), f, s, e, d.message.clone())
}

pub(crate) fn collect_runtime_eval(
    diags: &DiagnosticBag,
    orig_errs: &HashSet<DiagSig>,
    final_stripped: HashSet<DeclId>,
) -> RuntimeEval {
    let (mut new_errors, mut error_sigs, mut orig_error_sigs) = (0, Vec::new(), Vec::new());
    for d in diags.iter().filter(|d| d.severity == Severity::Error) {
        let sig = diag_sig(d);
        if orig_errs.contains(&sig) {
            orig_error_sigs.push(sig.clone());
        } else {
            new_errors += 1;
        }
        error_sigs.push(sig);
    }
    error_sigs.sort();
    orig_error_sigs.sort();
    RuntimeEval {
        new_errors,
        error_sigs,
        orig_error_sigs,
        final_stripped,
    }
}

pub(crate) fn alters_baseline_new_error(
    eval_all: &RuntimeEval,
    ev: &RuntimeEval,
    orig_errs: &HashSet<DiagSig>,
) -> bool {
    eval_all
        .error_sigs
        .iter()
        .any(|s| !orig_errs.contains(s) && ev.error_sigs.binary_search(s).is_err())
}

pub(crate) fn compute_orig_runtime_errors(
    ast: &Ast,
    macros_only: &HashSet<DeclId>,
    deprio: &HashSet<DeclId>,
    interner: &mut Interner,
) -> HashSet<DiagSig> {
    let mut skip = macros_only.clone();
    skip.extend(deprio.iter().copied());
    let mut base_ast = ast.clone();
    apply_stripped_decls(&mut base_ast, &skip);
    let mut diags = DiagnosticBag::new();
    let _ = mink_sema::check_package_with_mode(&base_ast, interner, &mut diags, true);
    diags
        .iter()
        .filter(|d| d.severity == Severity::Error)
        .map(diag_sig)
        .collect()
}
