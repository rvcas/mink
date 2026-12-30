//! Pure SoA AST subtree deep-cloning for multi-use hygienic macro splicing.
//!
//! Every `clone_*` method allocates fresh node IDs and list ranges in `Ast` while
//! preserving every cloned node's original `Span` and `SyntaxContext`.

use crate::{
    AssocTypeBindId, AssocTypeDeclId, Ast, AttrArgId, AttrId, AttrKind, BindingId, DeclId,
    DeclKind, ExprId, ExprKind, FieldId, FieldInitId, FieldPatId, IdxRange, MapEntryId, MatchArmId,
    ParamId, PatternId, PatternKind, QuotePartId, QuotePartKind, SelectArmId, SelectArmKind,
    StmtId, StmtKind, TypeId, TypeKind, TypeParamId, VariantId,
};

impl Ast {
    /// Deep-clones an expression subtree, allocating fresh IDs while preserving
    /// every node's original `Span` and `SyntaxContext`.
    pub fn clone_expr(&mut self, id: ExprId) -> ExprId {
        let kind = self.expr_kind(id);
        let span = self.expr_span(id);
        let ctx = self.expr_context(id);

        let new_kind = match kind {
            ExprKind::IntLit(v) => ExprKind::IntLit(v),
            ExprKind::FloatLit(v) => ExprKind::FloatLit(v),
            ExprKind::BoolLit(v) => ExprKind::BoolLit(v),
            ExprKind::RuneLit(v) => ExprKind::RuneLit(v),
            ExprKind::StrLit(s) => ExprKind::StrLit(s),
            ExprKind::Ident(s) => ExprKind::Ident(s),
            ExprKind::SelfValue => ExprKind::SelfValue,
            ExprKind::SelfType => ExprKind::SelfType,
            ExprKind::Error => ExprKind::Error,
            ExprKind::GenericInst { base, args } => {
                let new_base = self.clone_expr(base);
                let new_args = self.clone_type_list(args);
                ExprKind::GenericInst {
                    base: new_base,
                    args: new_args,
                }
            }
            ExprKind::Tuple(range) => ExprKind::Tuple(self.clone_expr_list(range)),
            ExprKind::StructLit {
                pkg,
                name,
                name_span,
                type_args,
                fields,
            } => {
                let new_type_args = self.clone_type_list(type_args);
                let new_fields = if fields.is_empty() {
                    IdxRange::EMPTY
                } else {
                    let fids: Vec<FieldInitId> = self.field_init_slice(fields).to_vec();
                    let mut new_fids = Vec::with_capacity(fids.len());
                    for fid in fids {
                        let fnm = self.field_inits.name()[fid.index()];
                        let fnm_span = self.field_inits.name_span()[fid.index()];
                        let fval = self.field_inits.value()[fid.index()];
                        let fspan = self.field_inits.span()[fid.index()];
                        let fctx = self.field_inits.context()[fid.index()];
                        let new_val = self.clone_expr(fval);
                        new_fids.push(self.push_field_init(fnm, fnm_span, new_val, fspan, fctx));
                    }
                    self.push_field_init_list(&new_fids)
                };
                ExprKind::StructLit {
                    pkg,
                    name,
                    name_span,
                    type_args: new_type_args,
                    fields: new_fields,
                }
            }
            ExprKind::SliceLit { elem_ty, elems } => {
                let new_elem_ty = self.clone_type(elem_ty);
                let new_elems = self.clone_expr_list(elems);
                ExprKind::SliceLit {
                    elem_ty: new_elem_ty,
                    elems: new_elems,
                }
            }
            ExprKind::ArrayLit {
                len,
                elem_ty,
                elems,
            } => {
                let new_len = len.map(|e| self.clone_expr(e));
                let new_elem_ty = self.clone_type(elem_ty);
                let new_elems = self.clone_expr_list(elems);
                ExprKind::ArrayLit {
                    len: new_len,
                    elem_ty: new_elem_ty,
                    elems: new_elems,
                }
            }
            ExprKind::ArrayRepeat { value, len } => {
                let new_value = self.clone_expr(value);
                let new_len = self.clone_expr(len);
                ExprKind::ArrayRepeat {
                    value: new_value,
                    len: new_len,
                }
            }
            ExprKind::MapLit {
                key_ty,
                val_ty,
                entries,
            } => {
                let new_key_ty = self.clone_type(key_ty);
                let new_val_ty = self.clone_type(val_ty);
                let new_entries = if entries.is_empty() {
                    IdxRange::EMPTY
                } else {
                    let eids: Vec<MapEntryId> = self.map_entry_slice(entries).to_vec();
                    let mut new_eids = Vec::with_capacity(eids.len());
                    for eid in eids {
                        let k = self.map_entries.key()[eid.index()];
                        let v = self.map_entries.value()[eid.index()];
                        let espan = self.map_entries.span()[eid.index()];
                        let ectx = self.map_entries.context()[eid.index()];
                        let nk = self.clone_expr(k);
                        let nv = self.clone_expr(v);
                        new_eids.push(self.push_map_entry(nk, nv, espan, ectx));
                    }
                    self.push_map_entry_list(&new_eids)
                };
                ExprKind::MapLit {
                    key_ty: new_key_ty,
                    val_ty: new_val_ty,
                    entries: new_entries,
                }
            }
            ExprKind::Make { ty, cap } => {
                let new_ty = self.clone_type(ty);
                let new_cap = cap.map(|c| self.clone_expr(c));
                ExprKind::Make {
                    ty: new_ty,
                    cap: new_cap,
                }
            }
            ExprKind::Index { base, index } => {
                let nb = self.clone_expr(base);
                let ni = self.clone_expr(index);
                ExprKind::Index {
                    base: nb,
                    index: ni,
                }
            }
            ExprKind::Slice { base, low, high } => {
                let nb = self.clone_expr(base);
                let nl = low.map(|e| self.clone_expr(e));
                let nh = high.map(|e| self.clone_expr(e));
                ExprKind::Slice {
                    base: nb,
                    low: nl,
                    high: nh,
                }
            }
            ExprKind::Field {
                base,
                field,
                field_span,
            } => {
                let nb = self.clone_expr(base);
                ExprKind::Field {
                    base: nb,
                    field,
                    field_span,
                }
            }
            ExprKind::TupleIndex {
                base,
                index,
                index_span,
            } => {
                let nb = self.clone_expr(base);
                ExprKind::TupleIndex {
                    base: nb,
                    index,
                    index_span,
                }
            }
            ExprKind::MethodCall {
                receiver,
                method,
                method_span,
                type_args,
                args,
            } => {
                let nr = self.clone_expr(receiver);
                let new_type_args = self.clone_type_list(type_args);
                let new_args = self.clone_expr_list(args);
                ExprKind::MethodCall {
                    receiver: nr,
                    method,
                    method_span,
                    type_args: new_type_args,
                    args: new_args,
                }
            }
            ExprKind::Unary { op, operand } => {
                let no = self.clone_expr(operand);
                ExprKind::Unary { op, operand: no }
            }
            ExprKind::Binary { op, lhs, rhs } => {
                let nl = self.clone_expr(lhs);
                let nr = self.clone_expr(rhs);
                ExprKind::Binary {
                    op,
                    lhs: nl,
                    rhs: nr,
                }
            }
            ExprKind::Call { callee, args } => {
                let nc = self.clone_expr(callee);
                let new_args = self.clone_expr_list(args);
                ExprKind::Call {
                    callee: nc,
                    args: new_args,
                }
            }
            ExprKind::TypeConv { ty, args } => {
                let new_ty = self.clone_type(ty);
                let new_args = self.clone_expr_list(args);
                ExprKind::TypeConv {
                    ty: new_ty,
                    args: new_args,
                }
            }
            ExprKind::MacroCall {
                pkg,
                name,
                name_span,
                args,
            } => {
                let new_args = self.clone_expr_list(args);
                ExprKind::MacroCall {
                    pkg,
                    name,
                    name_span,
                    args: new_args,
                }
            }
            ExprKind::Quote { kind, parts } => {
                let new_parts = if parts.is_empty() {
                    IdxRange::EMPTY
                } else {
                    let pids: Vec<QuotePartId> = self.quote_part_slice(parts).to_vec();
                    let mut new_pids = Vec::with_capacity(pids.len());
                    for pid in pids {
                        let pk = self.quote_part_kind(pid);
                        let pspan = self.quote_part_span(pid);
                        let pctx = self.quote_part_context(pid);
                        let new_pk = match pk {
                            QuotePartKind::Literal(sym) => QuotePartKind::Literal(sym),
                            QuotePartKind::Unquote(expr) => {
                                QuotePartKind::Unquote(self.clone_expr(expr))
                            }
                        };
                        new_pids.push(self.push_quote_part(new_pk, pspan, pctx));
                    }
                    self.push_quote_part_list(&new_pids)
                };
                ExprKind::Quote {
                    kind,
                    parts: new_parts,
                }
            }
            ExprKind::Recv(inner) => ExprKind::Recv(self.clone_expr(inner)),
            ExprKind::Try(inner) => ExprKind::Try(self.clone_expr(inner)),
            ExprKind::Spread(inner) => ExprKind::Spread(self.clone_expr(inner)),
            ExprKind::Closure {
                params,
                return_type,
                body,
            } => {
                let new_params = self.clone_param_list(params);
                let new_return_type = return_type.map(|rt| self.clone_type(rt));
                let new_body = self.clone_stmt(body);
                ExprKind::Closure {
                    params: new_params,
                    return_type: new_return_type,
                    body: new_body,
                }
            }
        };

        self.push_expr(new_kind, span, ctx)
    }

    /// Deep-clones a type subtree, allocating fresh IDs while preserving `Span` and `SyntaxContext`.
    pub fn clone_type(&mut self, id: TypeId) -> TypeId {
        let kind = self.type_kind(id);
        let span = self.type_span(id);
        let ctx = self.type_context(id);
        let new_kind = match kind {
            TypeKind::Named(sym) => TypeKind::Named(sym),
            TypeKind::Qualified {
                pkg,
                pkg_span,
                name,
                name_span,
                args,
            } => TypeKind::Qualified {
                pkg,
                pkg_span,
                name,
                name_span,
                args: self.clone_type_list(args),
            },
            TypeKind::SelfType => TypeKind::SelfType,
            TypeKind::Assoc {
                base,
                name,
                name_span,
            } => TypeKind::Assoc {
                base: self.clone_type(base),
                name,
                name_span,
            },
            TypeKind::Generic { name, args } => TypeKind::Generic {
                name,
                args: self.clone_type_list(args),
            },
            TypeKind::Slice(elem) => TypeKind::Slice(self.clone_type(elem)),
            TypeKind::Array { len, elem } => TypeKind::Array {
                len: self.clone_expr(len),
                elem: self.clone_type(elem),
            },
            TypeKind::Map { key, val } => TypeKind::Map {
                key: self.clone_type(key),
                val: self.clone_type(val),
            },
            TypeKind::Chan(elem) => TypeKind::Chan(self.clone_type(elem)),
            TypeKind::Ptr(inner) => TypeKind::Ptr(self.clone_type(inner)),
            TypeKind::Func {
                params,
                return_type,
                is_variadic,
            } => TypeKind::Func {
                params: self.clone_type_list(params),
                return_type: return_type.map(|rt| self.clone_type(rt)),
                is_variadic,
            },
            TypeKind::Tuple(elems) => TypeKind::Tuple(self.clone_type_list(elems)),
            TypeKind::Error => TypeKind::Error,
        };
        self.push_type(new_kind, span, ctx)
    }

    /// Deep-clones a pattern subtree, allocating fresh IDs while preserving `Span` and `SyntaxContext`.
    pub fn clone_pattern(&mut self, id: PatternId) -> PatternId {
        let kind = self.pattern_kind(id);
        let span = self.pattern_span(id);
        let ctx = self.pattern_context(id);
        let new_kind = match kind {
            PatternKind::Wildcard => PatternKind::Wildcard,
            PatternKind::IntLit { value, neg } => PatternKind::IntLit { value, neg },
            PatternKind::RuneLit(v) => PatternKind::RuneLit(v),
            PatternKind::BoolLit(v) => PatternKind::BoolLit(v),
            PatternKind::StrLit(s) => PatternKind::StrLit(s),
            PatternKind::Ident(s) => PatternKind::Ident(s),
            PatternKind::Error => PatternKind::Error,
            PatternKind::Tuple(range) => PatternKind::Tuple(self.clone_pattern_list(range)),
            PatternKind::Or(range) => PatternKind::Or(self.clone_pattern_list(range)),
            PatternKind::Range { lo, hi, inclusive } => PatternKind::Range {
                lo: self.clone_pattern(lo),
                hi: self.clone_pattern(hi),
                inclusive,
            },
            PatternKind::Variant {
                pkg_name,
                enum_name,
                variant_name,
                variant_span,
                args,
            } => PatternKind::Variant {
                pkg_name,
                enum_name,
                variant_name,
                variant_span,
                args: self.clone_pattern_list(args),
            },
            PatternKind::Struct {
                pkg,
                name,
                name_span,
                type_args,
                fields,
                has_rest,
            } => {
                let new_type_args = self.clone_type_list(type_args);
                let new_fields = if fields.is_empty() {
                    IdxRange::EMPTY
                } else {
                    let fids: Vec<FieldPatId> = self.field_pat_slice(fields).to_vec();
                    let mut cloned = Vec::with_capacity(fids.len());
                    for fid in fids {
                        let fnm = self.field_pats.name()[fid.index()];
                        let fnm_span = self.field_pats.name_span()[fid.index()];
                        let fpat = self.field_pats.pat()[fid.index()];
                        let shorthand = self.field_pats.shorthand()[fid.index()];
                        let fspan = self.field_pats.span()[fid.index()];
                        let fctx = self.field_pats.context()[fid.index()];
                        let new_pat = self.clone_pattern(fpat);
                        cloned.push(
                            self.push_field_pat(fnm, fnm_span, new_pat, shorthand, fspan, fctx),
                        );
                    }
                    self.push_field_pat_list(&cloned)
                };
                PatternKind::Struct {
                    pkg,
                    name,
                    name_span,
                    type_args: new_type_args,
                    fields: new_fields,
                    has_rest,
                }
            }
        };
        self.push_pattern(new_kind, span, ctx)
    }

    /// Deep-clones a statement subtree, allocating fresh IDs while preserving `Span` and `SyntaxContext`.
    pub fn clone_stmt(&mut self, id: StmtId) -> StmtId {
        let kind = self.stmt_kind(id);
        let span = self.stmt_span(id);
        let ctx = self.stmt_context(id);
        let new_kind = match kind {
            StmtKind::ShortVarDecl {
                name,
                name_span,
                init,
            } => StmtKind::ShortVarDecl {
                name,
                name_span,
                init: self.clone_expr(init),
            },
            StmtKind::MultiShortVarDecl { names, values } => StmtKind::MultiShortVarDecl {
                names: self.clone_binding_list(names),
                values: self.clone_expr_list(values),
            },
            StmtKind::VarDecl {
                name,
                name_span,
                ty,
                init,
            } => StmtKind::VarDecl {
                name,
                name_span,
                ty: self.clone_type(ty),
                init: init.map(|e| self.clone_expr(e)),
            },
            StmtKind::Const {
                name,
                name_span,
                ty,
                value,
            } => StmtKind::Const {
                name,
                name_span,
                ty: ty.map(|t| self.clone_type(t)),
                value: self.clone_expr(value),
            },
            StmtKind::Assign { target, value } => StmtKind::Assign {
                target: self.clone_expr(target),
                value: self.clone_expr(value),
            },
            StmtKind::MultiAssign { targets, values } => StmtKind::MultiAssign {
                targets: self.clone_expr_list(targets),
                values: self.clone_expr_list(values),
            },
            StmtKind::CompoundAssign { op, target, value } => StmtKind::CompoundAssign {
                op,
                target: self.clone_expr(target),
                value: self.clone_expr(value),
            },
            StmtKind::Expr(e) => StmtKind::Expr(self.clone_expr(e)),
            StmtKind::Block(range) => StmtKind::Block(self.clone_stmt_list(range)),
            StmtKind::If {
                cond,
                then_block,
                else_branch,
            } => StmtKind::If {
                cond: self.clone_expr(cond),
                then_block: self.clone_stmt(then_block),
                else_branch: else_branch.map(|s| self.clone_stmt(s)),
            },
            StmtKind::Match { scrutinee, arms } => {
                let new_scrut = self.clone_expr(scrutinee);
                let new_arms = if arms.is_empty() {
                    IdxRange::EMPTY
                } else {
                    let aids: Vec<MatchArmId> = self.match_arm_slice(arms).to_vec();
                    let mut cloned = Vec::with_capacity(aids.len());
                    for aid in aids {
                        let pat = self.match_arms.pattern()[aid.index()];
                        let guard = self.match_arms.guard()[aid.index()];
                        let body = self.match_arms.body()[aid.index()];
                        let aspan = self.match_arms.span()[aid.index()];
                        let actx = self.match_arms.context()[aid.index()];
                        let new_pat = self.clone_pattern(pat);
                        let new_guard = guard.map(|g| self.clone_expr(g));
                        let new_body = self.clone_stmt(body);
                        cloned.push(self.push_match_arm(new_pat, new_guard, new_body, aspan, actx));
                    }
                    self.push_match_arm_list(&cloned)
                };
                StmtKind::Match {
                    scrutinee: new_scrut,
                    arms: new_arms,
                }
            }
            StmtKind::Select { arms } => {
                let new_arms = if arms.is_empty() {
                    IdxRange::EMPTY
                } else {
                    let aids: Vec<SelectArmId> = self.select_arm_slice(arms).to_vec();
                    let mut cloned = Vec::with_capacity(aids.len());
                    for aid in aids {
                        let akind = self.select_arms.kind()[aid.index()];
                        let body = self.select_arms.body()[aid.index()];
                        let aspan = self.select_arms.span()[aid.index()];
                        let actx = self.select_arms.context()[aid.index()];
                        let new_akind = match akind {
                            SelectArmKind::Recv { binding, chan } => SelectArmKind::Recv {
                                binding,
                                chan: self.clone_expr(chan),
                            },
                            SelectArmKind::Send { chan, value } => SelectArmKind::Send {
                                chan: self.clone_expr(chan),
                                value: self.clone_expr(value),
                            },
                            SelectArmKind::Default => SelectArmKind::Default,
                        };
                        let new_body = self.clone_stmt(body);
                        cloned.push(self.push_select_arm(new_akind, new_body, aspan, actx));
                    }
                    self.push_select_arm_list(&cloned)
                };
                StmtKind::Select { arms: new_arms }
            }
            StmtKind::For {
                init,
                cond,
                post,
                body,
            } => StmtKind::For {
                init: init.map(|s| self.clone_stmt(s)),
                cond: cond.map(|e| self.clone_expr(e)),
                post: post.map(|s| self.clone_stmt(s)),
                body: self.clone_stmt(body),
            },
            StmtKind::ForRange {
                index_binding,
                value_binding,
                iter,
                body,
            } => StmtKind::ForRange {
                index_binding: index_binding.map(|b| self.clone_binding(b)),
                value_binding: value_binding.map(|b| self.clone_binding(b)),
                iter: self.clone_expr(iter),
                body: self.clone_stmt(body),
            },
            StmtKind::Go { expr } => StmtKind::Go {
                expr: self.clone_expr(expr),
            },
            StmtKind::Send { chan, value } => StmtKind::Send {
                chan: self.clone_expr(chan),
                value: self.clone_expr(value),
            },
            StmtKind::Defer { expr } => StmtKind::Defer {
                expr: self.clone_expr(expr),
            },
            StmtKind::MacroCall {
                pkg,
                name,
                name_span,
                args,
            } => StmtKind::MacroCall {
                pkg,
                name,
                name_span,
                args: self.clone_expr_list(args),
            },
            StmtKind::Labeled {
                label,
                label_span,
                body,
            } => StmtKind::Labeled {
                label,
                label_span,
                body: self.clone_stmt(body),
            },
            StmtKind::Return(opt) => StmtKind::Return(opt.map(|e| self.clone_expr(e))),
            StmtKind::Break(lbl) => StmtKind::Break(lbl),
            StmtKind::Continue(lbl) => StmtKind::Continue(lbl),
            StmtKind::Error => StmtKind::Error,
        };
        self.push_stmt(new_kind, span, ctx)
    }

    /// Deep-clones a declaration subtree (including leading attributes and struct field
    /// helper attributes), allocating fresh IDs while preserving `Span` and `SyntaxContext`.
    pub fn clone_decl(&mut self, id: DeclId) -> DeclId {
        let kind = self.decl_kind(id);
        let attrs = self.decl_attrs(id);
        let span = self.decl_span(id);
        let ctx = self.decl_context(id);
        let new_attrs = self.clone_attr_list(attrs);

        let new_kind = match kind {
            DeclKind::Func {
                name,
                name_span,
                type_params,
                receiver,
                params,
                return_type,
                body,
            } => DeclKind::Func {
                name,
                name_span,
                type_params: self.clone_type_param_list(type_params),
                receiver,
                params: self.clone_param_list(params),
                return_type: return_type.map(|rt| self.clone_type(rt)),
                body: body.map(|b| self.clone_stmt(b)),
            },
            DeclKind::ExternFunc {
                abi,
                abi_span,
                name,
                name_span,
                params,
                return_type,
            } => DeclKind::ExternFunc {
                abi,
                abi_span,
                name,
                name_span,
                params: self.clone_param_list(params),
                return_type: return_type.map(|rt| self.clone_type(rt)),
            },
            DeclKind::ExternBlock {
                abi,
                abi_span,
                items,
            } => DeclKind::ExternBlock {
                abi,
                abi_span,
                items: self.clone_decl_list(items),
            },
            DeclKind::Macro {
                name,
                name_span,
                params,
                return_type,
                body,
                kind,
            } => DeclKind::Macro {
                name,
                name_span,
                params: self.clone_param_list(params),
                return_type: return_type.map(|rt| self.clone_type(rt)),
                body: self.clone_stmt(body),
                kind,
            },
            DeclKind::MacroCall {
                pkg,
                name,
                name_span,
                args,
            } => DeclKind::MacroCall {
                pkg,
                name,
                name_span,
                args: self.clone_expr_list(args),
            },
            DeclKind::Struct {
                name,
                name_span,
                type_params,
                fields,
            } => DeclKind::Struct {
                name,
                name_span,
                type_params: self.clone_type_param_list(type_params),
                fields: self.clone_field_list(fields),
            },
            DeclKind::Enum {
                name,
                name_span,
                type_params,
                variants,
            } => DeclKind::Enum {
                name,
                name_span,
                type_params: self.clone_type_param_list(type_params),
                variants: self.clone_variant_list(variants),
            },
            DeclKind::TypeAlias {
                name,
                name_span,
                type_params,
                target,
            } => DeclKind::TypeAlias {
                name,
                name_span,
                type_params: self.clone_type_param_list(type_params),
                target: self.clone_type(target),
            },
            DeclKind::Newtype {
                name,
                name_span,
                type_params,
                underlying,
            } => DeclKind::Newtype {
                name,
                name_span,
                type_params: self.clone_type_param_list(type_params),
                underlying: self.clone_type(underlying),
            },
            DeclKind::Interface {
                name,
                name_span,
                embedded,
                assoc_types,
                methods,
            } => DeclKind::Interface {
                name,
                name_span,
                embedded: self.clone_type_list(embedded),
                assoc_types: self.clone_assoc_type_decl_list(assoc_types),
                methods: self.clone_decl_list(methods),
            },
            DeclKind::Impl {
                type_params,
                interface,
                target_type,
                assoc_bindings,
                methods,
            } => DeclKind::Impl {
                type_params: self.clone_type_param_list(type_params),
                interface: interface.map(|i| self.clone_type(i)),
                target_type: self.clone_type(target_type),
                assoc_bindings: self.clone_assoc_type_bind_list(assoc_bindings),
                methods: self.clone_decl_list(methods),
            },
            DeclKind::Const {
                name,
                name_span,
                ty,
                value,
            } => DeclKind::Const {
                name,
                name_span,
                ty: ty.map(|t| self.clone_type(t)),
                value: self.clone_expr(value),
            },
            DeclKind::Var {
                name,
                name_span,
                ty,
                init,
            } => DeclKind::Var {
                name,
                name_span,
                ty: ty.map(|t| self.clone_type(t)),
                init: init.map(|e| self.clone_expr(e)),
            },
            DeclKind::Error => DeclKind::Error,
        };

        self.push_decl_with_attrs(new_kind, new_attrs, span, ctx)
    }

    fn clone_expr_list(&mut self, range: IdxRange<ExprId>) -> IdxRange<ExprId> {
        if range.is_empty() {
            return IdxRange::EMPTY;
        }
        let ids: Vec<ExprId> = self.expr_slice(range).to_vec();
        let cloned: Vec<ExprId> = ids.into_iter().map(|e| self.clone_expr(e)).collect();
        self.push_expr_list(&cloned)
    }

    fn clone_type_list(&mut self, range: IdxRange<TypeId>) -> IdxRange<TypeId> {
        if range.is_empty() {
            return IdxRange::EMPTY;
        }
        let ids: Vec<TypeId> = self.type_slice(range).to_vec();
        let cloned: Vec<TypeId> = ids.into_iter().map(|t| self.clone_type(t)).collect();
        self.push_type_list(&cloned)
    }

    fn clone_pattern_list(&mut self, range: IdxRange<PatternId>) -> IdxRange<PatternId> {
        if range.is_empty() {
            return IdxRange::EMPTY;
        }
        let ids: Vec<PatternId> = self.pattern_slice(range).to_vec();
        let cloned: Vec<PatternId> = ids.into_iter().map(|p| self.clone_pattern(p)).collect();
        self.push_pattern_list(&cloned)
    }

    fn clone_stmt_list(&mut self, range: IdxRange<StmtId>) -> IdxRange<StmtId> {
        if range.is_empty() {
            return IdxRange::EMPTY;
        }
        let ids: Vec<StmtId> = self.stmt_slice(range).to_vec();
        let cloned: Vec<StmtId> = ids.into_iter().map(|s| self.clone_stmt(s)).collect();
        self.push_stmt_list(&cloned)
    }

    fn clone_decl_list(&mut self, range: IdxRange<DeclId>) -> IdxRange<DeclId> {
        if range.is_empty() {
            return IdxRange::EMPTY;
        }
        let ids: Vec<DeclId> = self.decl_slice(range).to_vec();
        let cloned: Vec<DeclId> = ids.into_iter().map(|d| self.clone_decl(d)).collect();
        self.push_decl_list(&cloned)
    }

    fn clone_param_list(&mut self, range: IdxRange<ParamId>) -> IdxRange<ParamId> {
        if range.is_empty() {
            return IdxRange::EMPTY;
        }
        let ids: Vec<ParamId> = self.param_slice(range).to_vec();
        let mut cloned = Vec::with_capacity(ids.len());
        for pid in ids {
            let name = self.params.name()[pid.index()];
            let name_span = self.params.name_span()[pid.index()];
            let ty = self.params.ty()[pid.index()];
            let is_variadic = self.params.is_variadic()[pid.index()];
            let span = self.params.span()[pid.index()];
            let ctx = self.params.context()[pid.index()];
            let new_ty = self.clone_type(ty);
            cloned.push(self.push_param(name, name_span, new_ty, is_variadic, span, ctx));
        }
        self.push_param_list(&cloned)
    }

    fn clone_type_param_list(&mut self, range: IdxRange<TypeParamId>) -> IdxRange<TypeParamId> {
        if range.is_empty() {
            return IdxRange::EMPTY;
        }
        let ids: Vec<TypeParamId> = self.type_param_slice(range).to_vec();
        let mut cloned = Vec::with_capacity(ids.len());
        for tpid in ids {
            let name = self.type_params.name()[tpid.index()];
            let name_span = self.type_params.name_span()[tpid.index()];
            let bounds = self.type_params.bounds()[tpid.index()];
            let span = self.type_params.span()[tpid.index()];
            let ctx = self.type_params.context()[tpid.index()];
            let new_bounds = self.clone_type_list(bounds);
            cloned.push(self.push_type_param(name, name_span, new_bounds, span, ctx));
        }
        self.push_type_param_list(&cloned)
    }

    fn clone_binding(&mut self, bid: BindingId) -> BindingId {
        let name = self.bindings.name()[bid.index()];
        let span = self.bindings.span()[bid.index()];
        let ctx = self.bindings.context()[bid.index()];
        self.push_binding(name, span, ctx)
    }

    fn clone_binding_list(&mut self, range: IdxRange<BindingId>) -> IdxRange<BindingId> {
        if range.is_empty() {
            return IdxRange::EMPTY;
        }
        let ids: Vec<BindingId> = self.binding_slice(range).to_vec();
        let mut cloned = Vec::with_capacity(ids.len());
        for bid in ids {
            cloned.push(self.clone_binding(bid));
        }
        self.push_binding_list(&cloned)
    }

    fn clone_attr_list(&mut self, range: IdxRange<AttrId>) -> IdxRange<AttrId> {
        if range.is_empty() {
            return IdxRange::EMPTY;
        }
        let aids: Vec<AttrId> = self.attr_slice(range).to_vec();
        let mut cloned = Vec::with_capacity(aids.len());
        for aid in aids {
            let pkg = self.attrs.pkg()[aid.index()];
            let name = self.attrs.name()[aid.index()];
            let name_span = self.attrs.name_span()[aid.index()];
            let kind = self.attrs.kind()[aid.index()];
            let span = self.attrs.span()[aid.index()];
            let ctx = self.attrs.context()[aid.index()];
            let new_kind = match kind {
                AttrKind::Marker => AttrKind::Marker,
                AttrKind::NameValue(expr_id) => AttrKind::NameValue(self.clone_expr(expr_id)),
                AttrKind::List(arg_range) => {
                    let new_args = if arg_range.is_empty() {
                        IdxRange::EMPTY
                    } else {
                        let arg_ids: Vec<AttrArgId> = self.attr_arg_slice(arg_range).to_vec();
                        let mut new_arg_ids = Vec::with_capacity(arg_ids.len());
                        for arg_id in arg_ids {
                            let key = self.attr_args.key()[arg_id.index()];
                            let val = self.attr_args.value()[arg_id.index()];
                            let aspan = self.attr_args.span()[arg_id.index()];
                            let actx = self.attr_args.context()[arg_id.index()];
                            let new_val = self.clone_expr(val);
                            new_arg_ids.push(self.push_attr_arg(key, new_val, aspan, actx));
                        }
                        self.push_attr_arg_list(&new_arg_ids)
                    };
                    AttrKind::List(new_args)
                }
            };
            cloned.push(self.push_attr(pkg, name, name_span, new_kind, span, ctx));
        }
        self.push_attr_list(&cloned)
    }

    fn clone_field_list(&mut self, range: IdxRange<FieldId>) -> IdxRange<FieldId> {
        if range.is_empty() {
            return IdxRange::EMPTY;
        }
        let fids: Vec<FieldId> = self.field_slice(range).to_vec();
        let mut cloned = Vec::with_capacity(fids.len());
        for fid in fids {
            let name = self.fields.name()[fid.index()];
            let name_span = self.fields.name_span()[fid.index()];
            let ty = self.fields.ty()[fid.index()];
            let attrs = self.fields.attrs()[fid.index()];
            let span = self.fields.span()[fid.index()];
            let ctx = self.fields.context()[fid.index()];
            let new_ty = self.clone_type(ty);
            let new_attrs = self.clone_attr_list(attrs);
            cloned.push(self.push_field_with_attrs(name, name_span, new_ty, new_attrs, span, ctx));
        }
        self.push_field_list(&cloned)
    }

    fn clone_variant_list(&mut self, range: IdxRange<VariantId>) -> IdxRange<VariantId> {
        if range.is_empty() {
            return IdxRange::EMPTY;
        }
        let vids: Vec<VariantId> = self.variant_slice(range).to_vec();
        let mut cloned = Vec::with_capacity(vids.len());
        for vid in vids {
            let name = self.variants.name()[vid.index()];
            let name_span = self.variants.name_span()[vid.index()];
            let fields = self.variants.fields()[vid.index()];
            let span = self.variants.span()[vid.index()];
            let ctx = self.variants.context()[vid.index()];
            let new_fields = self.clone_type_list(fields);
            cloned.push(self.push_variant(name, name_span, new_fields, span, ctx));
        }
        self.push_variant_list(&cloned)
    }

    fn clone_assoc_type_decl_list(
        &mut self,
        range: IdxRange<AssocTypeDeclId>,
    ) -> IdxRange<AssocTypeDeclId> {
        if range.is_empty() {
            return IdxRange::EMPTY;
        }
        let aids: Vec<AssocTypeDeclId> = self.assoc_type_decl_slice(range).to_vec();
        let mut cloned = Vec::with_capacity(aids.len());
        for aid in aids {
            let name = self.assoc_type_decls.name()[aid.index()];
            let name_span = self.assoc_type_decls.name_span()[aid.index()];
            let span = self.assoc_type_decls.span()[aid.index()];
            let ctx = self.assoc_type_decls.context()[aid.index()];
            cloned.push(self.push_assoc_type_decl(name, name_span, span, ctx));
        }
        self.push_assoc_type_decl_list(&cloned)
    }

    fn clone_assoc_type_bind_list(
        &mut self,
        range: IdxRange<AssocTypeBindId>,
    ) -> IdxRange<AssocTypeBindId> {
        if range.is_empty() {
            return IdxRange::EMPTY;
        }
        let bids: Vec<AssocTypeBindId> = self.assoc_type_bind_slice(range).to_vec();
        let mut cloned = Vec::with_capacity(bids.len());
        for bid in bids {
            let name = self.assoc_type_binds.name()[bid.index()];
            let name_span = self.assoc_type_binds.name_span()[bid.index()];
            let ty = self.assoc_type_binds.ty()[bid.index()];
            let span = self.assoc_type_binds.span()[bid.index()];
            let ctx = self.assoc_type_binds.context()[bid.index()];
            let new_ty = self.clone_type(ty);
            cloned.push(self.push_assoc_type_bind(name, name_span, new_ty, span, ctx));
        }
        self.push_assoc_type_bind_list(&cloned)
    }
}

#[cfg(test)]
mod tests {
    use mink_span::{FileId, Interner, Span, SyntaxContext};

    use crate::{Ast, AttrKind, DeclKind, ExprKind, IdxRange, PatternKind, StmtKind, TypeKind};

    #[test]
    fn clone_closure_allocates_distinct_param_type_stmt_and_expr_ids_preserving_hygiene() {
        let mut ast = Ast::new();
        let mut int = Interner::new();
        let sp = Span::new(FileId(2), 10, 20);
        let ctx_outer = SyntaxContext(3);
        let ctx_param = SyntaxContext(7);
        let ctx_body = SyntaxContext(9);

        let x_sym = int.intern("x");
        let int_sym = int.intern("int");
        let ty_int = ast.push_type(TypeKind::Named(int_sym), sp, ctx_outer);
        let ret_ty = ast.push_type(TypeKind::Named(int_sym), sp, ctx_outer);
        let pid = ast.push_param(x_sym, sp, ty_int, false, sp, ctx_param);
        let params = ast.push_param_list(&[pid]);
        let x_expr = ast.push_expr(ExprKind::Ident(x_sym), sp, ctx_body);
        let ret_stmt = ast.push_stmt(StmtKind::Return(Some(x_expr)), sp, ctx_body);
        let body_stmts = ast.push_stmt_list(&[ret_stmt]);
        let body = ast.push_stmt(StmtKind::Block(body_stmts), sp, ctx_body);
        let orig = ast.push_expr(
            ExprKind::Closure {
                params,
                return_type: Some(ret_ty),
                body,
            },
            sp,
            ctx_outer,
        );

        let cloned = ast.clone_expr(orig);
        assert_ne!(cloned, orig);
        assert_eq!(ast.expr_span(cloned), sp);
        assert_eq!(ast.expr_context(cloned), ctx_outer);

        let ExprKind::Closure {
            params: c_params,
            return_type: Some(c_ret),
            body: c_body,
        } = ast.expr_kind(cloned)
        else {
            panic!("expected cloned Closure");
        };
        assert_ne!(c_ret, ret_ty);
        assert_ne!(c_body, body);
        assert_eq!(ast.stmt_context(c_body), ctx_body);
        let c_pid = ast.param_slice(c_params)[0];
        assert_ne!(c_pid, pid);
        assert_eq!(ast.params.context()[c_pid.index()], ctx_param);
        assert_ne!(ast.params.ty()[c_pid.index()], ty_int);

        let StmtKind::Block(c_stmts) = ast.stmt_kind(c_body) else {
            panic!("expected Block");
        };
        let c_ret_stmt = ast.stmt_slice(c_stmts)[0];
        assert_ne!(c_ret_stmt, ret_stmt);
        let StmtKind::Return(Some(c_x_expr)) = ast.stmt_kind(c_ret_stmt) else {
            panic!("expected Return");
        };
        assert_ne!(c_x_expr, x_expr);
        assert_eq!(ast.expr_context(c_x_expr), ctx_body);
    }

    #[test]
    fn clone_decl_deep_clones_attrs_field_attrs_and_match_guards() {
        let mut ast = Ast::new();
        let mut int = Interner::new();
        let sp = Span::new(FileId(1), 0, 12);
        let ctx = SyntaxContext(5);

        let pkg_sym = int.intern("json");
        let attr_sym = int.intern("Tag");
        let key_sym = int.intern("rename");
        let val_sym = int.intern("user_id");
        let val_expr = ast.push_expr(ExprKind::StrLit(val_sym), sp, ctx);
        let arg_id = ast.push_attr_arg(Some((key_sym, sp)), val_expr, sp, ctx);
        let arg_range = ast.push_attr_arg_list(&[arg_id]);
        let field_attr = ast.push_attr(
            Some((pkg_sym, sp)),
            attr_sym,
            sp,
            AttrKind::List(arg_range),
            sp,
            ctx,
        );
        let field_attrs = ast.push_attr_list(&[field_attr]);

        let nv_expr = ast.push_expr(ExprKind::IntLit(42), sp, ctx);
        let decl_attr = ast.push_attr(None, attr_sym, sp, AttrKind::NameValue(nv_expr), sp, ctx);
        let decl_attrs = ast.push_attr_list(&[decl_attr]);

        let int_sym = int.intern("int");
        let f_sym = int.intern("Id");
        let s_sym = int.intern("User");
        let f_ty = ast.push_type(TypeKind::Named(int_sym), sp, ctx);
        let fid = ast.push_field_with_attrs(f_sym, sp, f_ty, field_attrs, sp, ctx);
        let fields = ast.push_field_list(&[fid]);
        let did = ast.push_decl_with_attrs(
            DeclKind::Struct {
                name: s_sym,
                name_span: sp,
                type_params: IdxRange::EMPTY,
                fields,
            },
            decl_attrs,
            sp,
            ctx,
        );

        let cloned_did = ast.clone_decl(did);
        assert_ne!(cloned_did, did);
        let c_decl_attr = ast.attr_slice(ast.decl_attrs(cloned_did))[0];
        assert_ne!(c_decl_attr, decl_attr);
        let AttrKind::NameValue(c_nv_expr) = ast.attrs.kind()[c_decl_attr.index()] else {
            panic!("expected NameValue");
        };
        assert_ne!(c_nv_expr, nv_expr);
        assert_eq!(ast.expr_kind(c_nv_expr), ExprKind::IntLit(42));

        let DeclKind::Struct {
            fields: c_fields, ..
        } = ast.decl_kind(cloned_did)
        else {
            panic!("expected Struct");
        };
        let c_fid = ast.field_slice(c_fields)[0];
        assert_ne!(c_fid, fid);
        let c_fattr = ast.attr_slice(ast.field_attrs(c_fid))[0];
        assert_ne!(c_fattr, field_attr);
        assert_eq!(ast.attrs.pkg()[c_fattr.index()], Some((pkg_sym, sp)));
        let AttrKind::List(c_args) = ast.attrs.kind()[c_fattr.index()] else {
            panic!("expected List");
        };
        let c_arg = ast.attr_arg_slice(c_args)[0];
        assert_ne!(c_arg, arg_id);
        assert_eq!(ast.attr_args.key()[c_arg.index()], Some((key_sym, sp)));
        assert_ne!(ast.attr_args.value()[c_arg.index()], val_expr);

        // Verify Match + guard deep-clone
        let scrut = ast.push_expr(ExprKind::IntLit(1), sp, ctx);
        let pat = ast.push_pattern(PatternKind::Wildcard, sp, ctx);
        let guard = ast.push_expr(ExprKind::BoolLit(true), sp, ctx);
        let arm_body = ast.push_stmt(StmtKind::Block(IdxRange::EMPTY), sp, ctx);
        let arm = ast.push_match_arm(pat, Some(guard), arm_body, sp, ctx);
        let arms = ast.push_match_arm_list(&[arm]);
        let match_stmt = ast.push_stmt(
            StmtKind::Match {
                scrutinee: scrut,
                arms,
            },
            sp,
            ctx,
        );
        let c_match = ast.clone_stmt(match_stmt);
        let StmtKind::Match {
            scrutinee: c_scrut,
            arms: c_arms,
        } = ast.stmt_kind(c_match)
        else {
            panic!("expected Match");
        };
        assert_ne!(c_scrut, scrut);
        let c_arm = ast.match_arm_slice(c_arms)[0];
        assert_ne!(c_arm, arm);
        assert_ne!(ast.match_arms.guard()[c_arm.index()], Some(guard));
        assert_eq!(
            ast.expr_kind(ast.match_arms.guard()[c_arm.index()].unwrap()),
            ExprKind::BoolLit(true)
        );

        // Verify full Ast::clone preserves new SoA columns
        let ast_copy = ast.clone();
        assert_eq!(ast_copy.attrs.pkg().len(), ast.attrs.pkg().len());
        assert_eq!(ast_copy.attr_args.key().len(), ast.attr_args.key().len());
        assert_eq!(ast_copy.fields.attrs().len(), ast.fields.attrs().len());
    }
}
