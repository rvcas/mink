use std::fmt::Write;

use mink_ast::{Ast, BinaryOp, ExprId, ExprKind, ReceiverKind, StmtId, StmtKind, UnaryOp};
use mink_sema::{
    FuncId, LocalId, ReceiverMode, Resolution, Storage, StructDef, TyId, TypeArena, TypeLayout,
    TypedPackage, layout_of,
};
use mink_span::Interner;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct BlockId(pub u32);

impl BlockId {
    #[inline]
    pub const fn index(self) -> usize {
        self.0 as usize
    }
}

#[derive(Debug, Clone)]
pub struct MirPackage {
    pub types: TypeArena,
    pub structs: Vec<StructDef>,
    pub functions: Vec<MirFunction>,
}

impl MirPackage {
    pub fn layout_of(&self, ty: TyId) -> TypeLayout {
        layout_of(ty, &self.types, &self.structs)
    }

    pub fn format_ty(&self, ty: TyId) -> String {
        match self.types.kind(ty) {
            mink_sema::TyKind::Unit => "()".to_owned(),
            mink_sema::TyKind::Bool => "bool".to_owned(),
            mink_sema::TyKind::Int => "int".to_owned(),
            mink_sema::TyKind::Uint => "uint".to_owned(),
            mink_sema::TyKind::I8 => "i8".to_owned(),
            mink_sema::TyKind::I16 => "i16".to_owned(),
            mink_sema::TyKind::I32 => "i32".to_owned(),
            mink_sema::TyKind::I64 => "i64".to_owned(),
            mink_sema::TyKind::U8 => "u8".to_owned(),
            mink_sema::TyKind::U16 => "u16".to_owned(),
            mink_sema::TyKind::U32 => "u32".to_owned(),
            mink_sema::TyKind::U64 => "u64".to_owned(),
            mink_sema::TyKind::F32 => "f32".to_owned(),
            mink_sema::TyKind::F64 => "f64".to_owned(),
            mink_sema::TyKind::Ptr(inner) => format!("*{}", self.format_ty(*inner)),
            mink_sema::TyKind::Struct(sid) => format!("struct#{}", sid.0),
            mink_sema::TyKind::Tuple(elems) => {
                let parts: Vec<String> = elems.iter().map(|&e| self.format_ty(e)).collect();
                format!("({})", parts.join(", "))
            }
            mink_sema::TyKind::IntVar(_) => "{integer}".to_owned(),
            mink_sema::TyKind::Error => "<error>".to_owned(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct MirFunction {
    pub id: FuncId,
    pub name: String,
    pub params: Vec<LocalId>,
    pub locals: Vec<MirLocal>,
    pub return_ty: TyId,
    pub blocks: Vec<BasicBlock>,
}

#[derive(Debug, Clone)]
pub struct MirLocal {
    pub id: LocalId,
    pub name: String,
    pub ty: TyId,
    pub storage: Storage,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Projection {
    Deref,
    Field(u32),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Place {
    pub base: LocalId,
    pub projections: Vec<Projection>,
}

impl Place {
    pub fn local(id: LocalId) -> Self {
        Self {
            base: id,
            projections: Vec::new(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct BasicBlock {
    pub stmts: Vec<MirStmt>,
    pub term: Terminator,
}

#[derive(Debug, Clone)]
pub enum MirStmt {
    HeapAlloc { dst: LocalId, layout: TypeLayout },
    Assign { dst: Place, rvalue: Rvalue },
}

#[derive(Debug, Clone)]
pub enum Rvalue {
    Use(Operand),
    Unary {
        op: UnaryOp,
        operand: Operand,
    },
    Binary {
        op: BinaryOp,
        lhs: Operand,
        rhs: Operand,
    },
    AddrOf(Place),
    Aggregate(Vec<Operand>),
}

#[derive(Debug, Clone)]
pub enum Operand {
    Place(Place),
    ConstInt(i64, TyId),
    ConstBool(bool),
}

#[derive(Debug, Clone)]
pub enum Terminator {
    Goto(BlockId),
    Branch {
        cond: Operand,
        then_bb: BlockId,
        else_bb: BlockId,
    },
    Call {
        callee: FuncId,
        args: Vec<Operand>,
        dst: Option<LocalId>,
        next: BlockId,
    },
    Return(Option<Operand>),
    Unreachable,
}

/// Lowers a typechecked Mink package into a typed CFG mid-level IR.
pub fn lower_package(ast: &Ast, typed: &TypedPackage, interner: &Interner) -> MirPackage {
    let mut functions = Vec::with_capacity(typed.functions.len());
    for sig in &typed.functions {
        let has_recv = !matches!(sig.receiver, ReceiverKind::None);
        let mut locals: Vec<MirLocal> = typed.func_locals[sig.id.index()]
            .iter()
            .enumerate()
            .map(|(idx, l)| {
                let name = if has_recv && idx == 0 {
                    "self".to_owned()
                } else {
                    interner.resolve(l.name).to_owned()
                };
                MirLocal {
                    id: l.id,
                    name,
                    ty: l.ty,
                    storage: l.storage,
                }
            })
            .collect();
        let param_count = sig.total_param_count();
        let params: Vec<LocalId> = (0..param_count).map(|i| LocalId(i as u32)).collect();

        let mut builder = FnBuilder {
            ast,
            typed,
            locals: &mut locals,
            blocks: Vec::new(),
            current: BlockId(0),
            loop_stack: Vec::new(),
        };
        builder.new_block(); // entry bb0
        builder.lower_stmt(sig.body);

        if !builder.is_terminated(builder.current) {
            let term = if sig.return_ty == TyId::UNIT {
                Terminator::Return(None)
            } else {
                Terminator::Unreachable
            };
            builder.terminate(term);
        }

        let blocks = builder.blocks;
        functions.push(MirFunction {
            id: sig.id,
            name: sig.link_name.clone(),
            params,
            locals,
            return_ty: sig.return_ty,
            blocks,
        });
    }

    MirPackage {
        types: typed.types.clone(),
        structs: typed.structs.clone(),
        functions,
    }
}

struct LoopTargets {
    continue_bb: BlockId,
    break_bb: BlockId,
}

struct FnBuilder<'a> {
    ast: &'a Ast,
    typed: &'a TypedPackage,
    locals: &'a mut Vec<MirLocal>,
    blocks: Vec<BasicBlock>,
    current: BlockId,
    loop_stack: Vec<LoopTargets>,
}

impl<'a> FnBuilder<'a> {
    fn new_block(&mut self) -> BlockId {
        let id = BlockId(self.blocks.len() as u32);
        self.blocks.push(BasicBlock {
            stmts: Vec::new(),
            term: Terminator::Unreachable,
        });
        id
    }

    fn new_temp(&mut self, ty: TyId) -> LocalId {
        let storage = if self.typed.types.is_aggregate(ty) {
            Storage::Stack
        } else {
            Storage::Register
        };
        let id = LocalId(self.locals.len() as u32);
        self.locals.push(MirLocal {
            id,
            name: format!("_t{}", id.0),
            ty,
            storage,
        });
        id
    }

    fn is_terminated(&self, bb: BlockId) -> bool {
        !matches!(self.blocks[bb.index()].term, Terminator::Unreachable)
    }

    fn push_stmt(&mut self, stmt: MirStmt) {
        if !self.is_terminated(self.current) {
            self.blocks[self.current.index()].stmts.push(stmt);
        }
    }

    fn terminate(&mut self, term: Terminator) {
        if !self.is_terminated(self.current) {
            self.blocks[self.current.index()].term = term;
        }
    }

    fn lower_stmt(&mut self, id: StmtId) {
        if self.is_terminated(self.current) {
            return;
        }
        match self.ast.stmt_kind(id) {
            StmtKind::Block(range) => {
                for &sid in self.ast.stmt_slice(range) {
                    if self.is_terminated(self.current) {
                        break;
                    }
                    self.lower_stmt(sid);
                }
            }
            StmtKind::ShortVarDecl { init, .. } => {
                if let Some(dst) = self.typed.stmt_locals[id.index()] {
                    if self.locals[dst.index()].storage == Storage::Heap {
                        let ty = self.locals[dst.index()].ty;
                        let layout = layout_of(ty, &self.typed.types, &self.typed.structs);
                        self.push_stmt(MirStmt::HeapAlloc { dst, layout });
                    }
                    self.lower_expr_into(init, Place::local(dst));
                }
            }
            StmtKind::Assign { target, value } => {
                let dst = self.lower_place(target);
                self.lower_expr_into(value, dst);
            }
            StmtKind::Expr(expr) => {
                let _ = self.lower_expr(expr);
            }
            StmtKind::If {
                cond,
                then_block,
                else_branch,
            } => {
                let cond_op = self.lower_expr(cond);
                let then_bb = self.new_block();
                let else_bb = self.new_block();
                let merge_bb = self.new_block();

                self.terminate(Terminator::Branch {
                    cond: cond_op,
                    then_bb,
                    else_bb,
                });

                self.current = then_bb;
                self.lower_stmt(then_block);
                if !self.is_terminated(self.current) {
                    self.terminate(Terminator::Goto(merge_bb));
                }

                self.current = else_bb;
                if let Some(eb) = else_branch {
                    self.lower_stmt(eb);
                }
                if !self.is_terminated(self.current) {
                    self.terminate(Terminator::Goto(merge_bb));
                }

                self.current = merge_bb;
            }
            StmtKind::For { cond, body } => {
                let head_bb = self.new_block();
                let body_bb = self.new_block();
                let exit_bb = self.new_block();

                self.terminate(Terminator::Goto(head_bb));

                self.current = head_bb;
                match cond {
                    Some(c) => {
                        let cond_op = self.lower_expr(c);
                        self.terminate(Terminator::Branch {
                            cond: cond_op,
                            then_bb: body_bb,
                            else_bb: exit_bb,
                        });
                    }
                    None => {
                        self.terminate(Terminator::Goto(body_bb));
                    }
                }

                self.loop_stack.push(LoopTargets {
                    continue_bb: head_bb,
                    break_bb: exit_bb,
                });
                self.current = body_bb;
                self.lower_stmt(body);
                if !self.is_terminated(self.current) {
                    self.terminate(Terminator::Goto(head_bb));
                }
                self.loop_stack.pop();

                self.current = exit_bb;
            }
            StmtKind::Return(expr) => {
                let val = expr.map(|e| self.lower_expr(e));
                self.terminate(Terminator::Return(val));
            }
            StmtKind::Break => {
                if let Some(targets) = self.loop_stack.last() {
                    self.terminate(Terminator::Goto(targets.break_bb));
                }
            }
            StmtKind::Continue => {
                if let Some(targets) = self.loop_stack.last() {
                    self.terminate(Terminator::Goto(targets.continue_bb));
                }
            }
            StmtKind::Error => {}
        }
    }

    /// Lowers `expr` directly into `dst`, avoiding an extra aggregate copy when
    /// constructing struct/tuple literals into a destination place.
    fn lower_expr_into(&mut self, expr: ExprId, dst: Place) {
        match self.ast.expr_kind(expr) {
            ExprKind::StructLit { fields, .. } => {
                let ops = self.lower_struct_lit_operands(expr, fields);
                self.push_stmt(MirStmt::Assign {
                    dst,
                    rvalue: Rvalue::Aggregate(ops),
                });
            }
            ExprKind::Tuple(elems) => {
                let ops: Vec<Operand> = self
                    .ast
                    .expr_slice(elems)
                    .iter()
                    .map(|&e| self.lower_expr(e))
                    .collect();
                self.push_stmt(MirStmt::Assign {
                    dst,
                    rvalue: Rvalue::Aggregate(ops),
                });
            }
            _ => {
                let val = self.lower_expr(expr);
                self.push_stmt(MirStmt::Assign {
                    dst,
                    rvalue: Rvalue::Use(val),
                });
            }
        }
    }

    fn lower_struct_lit_operands(
        &mut self,
        expr_id: ExprId,
        fields: mink_ast::IdxRange<mink_ast::FieldInitId>,
    ) -> Vec<Operand> {
        let Some(Resolution::Struct(sid)) = self.typed.expr_resolutions[expr_id.index()] else {
            return Vec::new();
        };
        let def = &self.typed.structs[sid.index()];
        let mut ordered = vec![Operand::ConstInt(0, TyId::INT); def.fields.len()];
        for &fid in self.ast.field_init_slice(fields) {
            let fname = self.ast.field_inits.name()[fid.index()];
            let val_expr = self.ast.field_inits.value()[fid.index()];
            let op = self.lower_expr(val_expr);
            if let Some(idx) = def.fields.iter().position(|f| f.name == fname) {
                ordered[idx] = op;
            }
        }
        ordered
    }

    /// Lowers an addressable place expression (`x`, `p.X`, `*ptr`, `t.0`) to a [`Place`].
    fn lower_place(&mut self, id: ExprId) -> Place {
        match self.ast.expr_kind(id) {
            ExprKind::Ident(_) | ExprKind::SelfValue => {
                match self.typed.expr_resolutions[id.index()] {
                    Some(Resolution::Local(lid)) => Place::local(lid),
                    _ => Place::local(LocalId(0)),
                }
            }
            ExprKind::Field { base, .. } => {
                let info = self.typed.expr_fields[id.index()].expect("field info missing");
                let mut place = self.lower_place_or_temp(base);
                for _ in 0..info.auto_deref_count {
                    place.projections.push(Projection::Deref);
                }
                place.projections.push(Projection::Field(info.field_idx));
                place
            }
            ExprKind::TupleIndex { base, .. } => {
                let info = self.typed.expr_tuple_indices[id.index()].expect("tuple index missing");
                let mut place = self.lower_place_or_temp(base);
                for _ in 0..info.auto_deref_count {
                    place.projections.push(Projection::Deref);
                }
                place.projections.push(Projection::Field(info.index));
                place
            }
            ExprKind::Unary {
                op: UnaryOp::Deref,
                operand,
            } => {
                let mut place = self.lower_place_or_temp(operand);
                place.projections.push(Projection::Deref);
                place
            }
            _ => {
                let ty = self.typed.expr_types[id.index()];
                let op = self.lower_expr(id);
                let tmp = self.new_temp(ty);
                self.push_stmt(MirStmt::Assign {
                    dst: Place::local(tmp),
                    rvalue: Rvalue::Use(op),
                });
                Place::local(tmp)
            }
        }
    }

    fn lower_place_or_temp(&mut self, id: ExprId) -> Place {
        match self.ast.expr_kind(id) {
            ExprKind::Ident(_)
            | ExprKind::SelfValue
            | ExprKind::Field { .. }
            | ExprKind::TupleIndex { .. }
            | ExprKind::Unary {
                op: UnaryOp::Deref, ..
            } => self.lower_place(id),
            _ => {
                let ty = self.typed.expr_types[id.index()];
                let op = self.lower_expr(id);
                let tmp = self.new_temp(ty);
                self.push_stmt(MirStmt::Assign {
                    dst: Place::local(tmp),
                    rvalue: Rvalue::Use(op),
                });
                Place::local(tmp)
            }
        }
    }

    fn lower_expr(&mut self, id: ExprId) -> Operand {
        let ty = self.typed.expr_types[id.index()];
        match self.ast.expr_kind(id) {
            ExprKind::IntLit(v) => Operand::ConstInt(v as i64, ty),
            ExprKind::BoolLit(v) => Operand::ConstBool(v),
            ExprKind::Ident(_) | ExprKind::SelfValue => {
                match self.typed.expr_resolutions[id.index()] {
                    Some(Resolution::Local(lid)) => Operand::Place(Place::local(lid)),
                    _ => Operand::ConstInt(0, TyId::INT),
                }
            }
            ExprKind::Tuple(elems) => {
                let ops: Vec<Operand> = self
                    .ast
                    .expr_slice(elems)
                    .iter()
                    .map(|&e| self.lower_expr(e))
                    .collect();
                let dst = self.new_temp(ty);
                self.push_stmt(MirStmt::Assign {
                    dst: Place::local(dst),
                    rvalue: Rvalue::Aggregate(ops),
                });
                Operand::Place(Place::local(dst))
            }
            ExprKind::StructLit { fields, .. } => {
                let ops = self.lower_struct_lit_operands(id, fields);
                let dst = self.new_temp(ty);
                self.push_stmt(MirStmt::Assign {
                    dst: Place::local(dst),
                    rvalue: Rvalue::Aggregate(ops),
                });
                Operand::Place(Place::local(dst))
            }
            ExprKind::Field { .. } | ExprKind::TupleIndex { .. } => {
                let place = self.lower_place(id);
                Operand::Place(place)
            }
            ExprKind::Unary {
                op: UnaryOp::AddrOf,
                operand,
            } => {
                let place = self.lower_place(operand);
                let dst = self.new_temp(ty);
                self.push_stmt(MirStmt::Assign {
                    dst: Place::local(dst),
                    rvalue: Rvalue::AddrOf(place),
                });
                Operand::Place(Place::local(dst))
            }
            ExprKind::Unary {
                op: UnaryOp::Deref,
                operand,
            } => {
                let mut place = self.lower_place_or_temp(operand);
                place.projections.push(Projection::Deref);
                Operand::Place(place)
            }
            ExprKind::Unary { op, operand } => {
                let op_val = self.lower_expr(operand);
                let dst = self.new_temp(ty);
                self.push_stmt(MirStmt::Assign {
                    dst: Place::local(dst),
                    rvalue: Rvalue::Unary {
                        op,
                        operand: op_val,
                    },
                });
                Operand::Place(Place::local(dst))
            }
            ExprKind::Binary {
                op: BinaryOp::And,
                lhs,
                rhs,
            } => {
                let dst = self.new_temp(TyId::BOOL);
                let lval = self.lower_expr(lhs);
                let rhs_bb = self.new_block();
                let short_bb = self.new_block();
                let merge_bb = self.new_block();

                self.terminate(Terminator::Branch {
                    cond: lval,
                    then_bb: rhs_bb,
                    else_bb: short_bb,
                });

                self.current = short_bb;
                self.push_stmt(MirStmt::Assign {
                    dst: Place::local(dst),
                    rvalue: Rvalue::Use(Operand::ConstBool(false)),
                });
                self.terminate(Terminator::Goto(merge_bb));

                self.current = rhs_bb;
                let rval = self.lower_expr(rhs);
                self.push_stmt(MirStmt::Assign {
                    dst: Place::local(dst),
                    rvalue: Rvalue::Use(rval),
                });
                self.terminate(Terminator::Goto(merge_bb));

                self.current = merge_bb;
                Operand::Place(Place::local(dst))
            }
            ExprKind::Binary {
                op: BinaryOp::Or,
                lhs,
                rhs,
            } => {
                let dst = self.new_temp(TyId::BOOL);
                let lval = self.lower_expr(lhs);
                let short_bb = self.new_block();
                let rhs_bb = self.new_block();
                let merge_bb = self.new_block();

                self.terminate(Terminator::Branch {
                    cond: lval,
                    then_bb: short_bb,
                    else_bb: rhs_bb,
                });

                self.current = short_bb;
                self.push_stmt(MirStmt::Assign {
                    dst: Place::local(dst),
                    rvalue: Rvalue::Use(Operand::ConstBool(true)),
                });
                self.terminate(Terminator::Goto(merge_bb));

                self.current = rhs_bb;
                let rval = self.lower_expr(rhs);
                self.push_stmt(MirStmt::Assign {
                    dst: Place::local(dst),
                    rvalue: Rvalue::Use(rval),
                });
                self.terminate(Terminator::Goto(merge_bb));

                self.current = merge_bb;
                Operand::Place(Place::local(dst))
            }
            ExprKind::Binary { op, lhs, rhs } => {
                let lval = self.lower_expr(lhs);
                let rval = self.lower_expr(rhs);
                let dst = self.new_temp(ty);
                self.push_stmt(MirStmt::Assign {
                    dst: Place::local(dst),
                    rvalue: Rvalue::Binary {
                        op,
                        lhs: lval,
                        rhs: rval,
                    },
                });
                Operand::Place(Place::local(dst))
            }
            ExprKind::Call { args, .. } => {
                let callee = match self.typed.expr_resolutions[id.index()] {
                    Some(Resolution::Func(fid)) => fid,
                    _ => return Operand::ConstInt(0, TyId::INT),
                };
                let arg_ops: Vec<Operand> = self
                    .ast
                    .expr_slice(args)
                    .iter()
                    .map(|&a| self.lower_expr(a))
                    .collect();
                self.emit_call(callee, arg_ops, ty)
            }
            ExprKind::MethodCall { receiver, args, .. } => {
                let Some(info) = self.typed.expr_method_calls[id.index()] else {
                    return Operand::ConstInt(0, TyId::INT);
                };
                let mut arg_ops = Vec::new();
                match info.receiver_mode {
                    ReceiverMode::Static => {}
                    ReceiverMode::PassDirect => {
                        arg_ops.push(self.lower_expr(receiver));
                    }
                    ReceiverMode::AutoDeref => {
                        let mut place = self.lower_place_or_temp(receiver);
                        place.projections.push(Projection::Deref);
                        arg_ops.push(Operand::Place(place));
                    }
                    ReceiverMode::AutoAddrOf => {
                        let place = self.lower_place(receiver);
                        let ptr_ty = self.typed.functions[info.func_id.index()].id;
                        let _ = ptr_ty;
                        let recv_ty = self.typed.func_locals[info.func_id.index()][0].ty;
                        let tmp = self.new_temp(recv_ty);
                        self.push_stmt(MirStmt::Assign {
                            dst: Place::local(tmp),
                            rvalue: Rvalue::AddrOf(place),
                        });
                        arg_ops.push(Operand::Place(Place::local(tmp)));
                    }
                }
                for &a in self.ast.expr_slice(args) {
                    arg_ops.push(self.lower_expr(a));
                }
                self.emit_call(info.func_id, arg_ops, ty)
            }
            ExprKind::Error => Operand::ConstInt(0, TyId::ERROR),
        }
    }

    fn emit_call(&mut self, callee: FuncId, args: Vec<Operand>, ret_ty: TyId) -> Operand {
        let dst = if ret_ty == TyId::UNIT {
            None
        } else {
            Some(self.new_temp(ret_ty))
        };
        let next = self.new_block();
        self.terminate(Terminator::Call {
            callee,
            args,
            dst,
            next,
        });
        self.current = next;
        match dst {
            Some(lid) => Operand::Place(Place::local(lid)),
            None => Operand::ConstInt(0, TyId::UNIT),
        }
    }
}

/// Formats a [`MirPackage`] deterministically for debugging and snapshot testing.
pub fn format_package(pkg: &MirPackage) -> String {
    let mut out = String::new();
    for (i, func) in pkg.functions.iter().enumerate() {
        if i > 0 {
            out.push('\n');
        }
        let _ = write!(out, "fn {}(", func.name);
        for (p_idx, &pid) in func.params.iter().enumerate() {
            if p_idx > 0 {
                out.push_str(", ");
            }
            let local = &func.locals[pid.index()];
            let _ = write!(
                out,
                "%{} ({}): {}",
                local.id.0,
                local.name,
                pkg.format_ty(local.ty)
            );
        }
        let _ = writeln!(out, ") -> {} {{", pkg.format_ty(func.return_ty));

        for (bb_idx, bb) in func.blocks.iter().enumerate() {
            let _ = writeln!(out, "  bb{bb_idx}:");
            for stmt in &bb.stmts {
                match stmt {
                    MirStmt::HeapAlloc { dst, layout } => {
                        let local = &func.locals[dst.index()];
                        let _ = writeln!(
                            out,
                            "    %{} ({}) = heap_alloc(size={}, align={}, ptr_bits={:#x})",
                            local.id.0, local.name, layout.size, layout.align, layout.ptr_bitmap
                        );
                    }
                    MirStmt::Assign { dst, rvalue } => {
                        out.push_str("    ");
                        fmt_place_dst(dst, func, &mut out);
                        out.push_str(" = ");
                        fmt_rvalue(rvalue, pkg, &mut out);
                        out.push('\n');
                    }
                }
            }
            out.push_str("    ");
            fmt_terminator(&bb.term, pkg, &mut out);
            out.push('\n');
        }
        out.push_str("}\n");
    }
    out
}

fn fmt_place_dst(place: &Place, func: &MirFunction, out: &mut String) {
    let local = &func.locals[place.base.index()];
    if place.projections.is_empty() {
        let _ = write!(out, "%{} ({})", local.id.0, local.name);
    } else {
        fmt_place(place, out);
    }
}

fn fmt_place(place: &Place, out: &mut String) {
    let mut s = format!("%{}", place.base.0);
    for proj in &place.projections {
        match proj {
            Projection::Deref => s = format!("(*{s})"),
            Projection::Field(idx) => s = format!("{s}.{idx}"),
        }
    }
    out.push_str(&s);
}

fn fmt_operand(op: &Operand, pkg: &MirPackage, out: &mut String) {
    match op {
        Operand::Place(place) => fmt_place(place, out),
        Operand::ConstInt(v, ty) => {
            let _ = write!(out, "{v}_{}", pkg.format_ty(*ty));
        }
        Operand::ConstBool(v) => {
            let _ = write!(out, "{v}");
        }
    }
}

fn fmt_rvalue(rv: &Rvalue, pkg: &MirPackage, out: &mut String) {
    match rv {
        Rvalue::Use(op) => fmt_operand(op, pkg, out),
        Rvalue::Unary { op, operand } => {
            let _ = write!(out, "{}(", op.as_str());
            fmt_operand(operand, pkg, out);
            out.push(')');
        }
        Rvalue::Binary { op, lhs, rhs } => {
            fmt_operand(lhs, pkg, out);
            let _ = write!(out, " {} ", op.as_str());
            fmt_operand(rhs, pkg, out);
        }
        Rvalue::AddrOf(place) => {
            out.push('&');
            fmt_place(place, out);
        }
        Rvalue::Aggregate(ops) => {
            out.push('{');
            for (i, op) in ops.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                fmt_operand(op, pkg, out);
            }
            out.push('}');
        }
    }
}

fn fmt_terminator(term: &Terminator, pkg: &MirPackage, out: &mut String) {
    match term {
        Terminator::Goto(bb) => {
            let _ = write!(out, "goto bb{}", bb.0);
        }
        Terminator::Branch {
            cond,
            then_bb,
            else_bb,
        } => {
            out.push_str("branch ");
            fmt_operand(cond, pkg, out);
            let _ = write!(out, " ? bb{} : bb{}", then_bb.0, else_bb.0);
        }
        Terminator::Call {
            callee,
            args,
            dst,
            next,
        } => {
            if let Some(d) = dst {
                let _ = write!(out, "%{} = ", d.0);
            }
            let _ = write!(out, "call {}(", pkg.functions[callee.index()].name);
            for (i, arg) in args.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                fmt_operand(arg, pkg, out);
            }
            let _ = write!(out, ") -> bb{}", next.0);
        }
        Terminator::Return(None) => out.push_str("return"),
        Terminator::Return(Some(op)) => {
            out.push_str("return ");
            fmt_operand(op, pkg, out);
        }
        Terminator::Unreachable => out.push_str("unreachable"),
    }
}
