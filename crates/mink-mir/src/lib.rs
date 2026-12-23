use std::fmt::Write;

use mink_ast::{Ast, BinaryOp, ExprId, ExprKind, StmtId, StmtKind, UnaryOp};
use mink_sema::{FuncId, LocalId, Resolution, Ty, TypedPackage};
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
    pub functions: Vec<MirFunction>,
}

#[derive(Debug, Clone)]
pub struct MirFunction {
    pub id: FuncId,
    pub name: String,
    pub params: Vec<LocalId>,
    pub locals: Vec<MirLocal>,
    pub return_ty: Ty,
    pub blocks: Vec<BasicBlock>,
}

#[derive(Debug, Clone)]
pub struct MirLocal {
    pub id: LocalId,
    pub name: String,
    pub ty: Ty,
}

#[derive(Debug, Clone)]
pub struct BasicBlock {
    pub stmts: Vec<MirStmt>,
    pub term: Terminator,
}

#[derive(Debug, Clone)]
pub enum MirStmt {
    Assign { dst: LocalId, rvalue: Rvalue },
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
}

#[derive(Debug, Clone, Copy)]
pub enum Operand {
    Local(LocalId),
    ConstInt(i64, Ty),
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
        let mut locals: Vec<MirLocal> = typed.func_locals[sig.id.index()]
            .iter()
            .map(|l| MirLocal {
                id: l.id,
                name: interner.resolve(l.name).to_owned(),
                ty: l.ty,
            })
            .collect();
        let params: Vec<LocalId> = (0..sig.params.len()).map(|i| LocalId(i as u32)).collect();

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

        // Ensure the final block has a valid terminator.
        if !builder.is_terminated(builder.current) {
            let term = if sig.return_ty == Ty::Unit {
                Terminator::Return(None)
            } else {
                Terminator::Unreachable
            };
            builder.terminate(term);
        }

        let blocks = builder.blocks;
        functions.push(MirFunction {
            id: sig.id,
            name: interner.resolve(sig.name).to_owned(),
            params,
            locals,
            return_ty: sig.return_ty,
            blocks,
        });
    }

    MirPackage { functions }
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

    fn new_temp(&mut self, ty: Ty) -> LocalId {
        let id = LocalId(self.locals.len() as u32);
        self.locals.push(MirLocal {
            id,
            name: format!("_t{}", id.0),
            ty,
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
                let val = self.lower_expr(init);
                if let Some(dst) = self.typed.stmt_locals[id.index()] {
                    self.push_stmt(MirStmt::Assign {
                        dst,
                        rvalue: Rvalue::Use(val),
                    });
                }
            }
            StmtKind::Assign { value, .. } => {
                let val = self.lower_expr(value);
                if let Some(dst) = self.typed.stmt_locals[id.index()] {
                    self.push_stmt(MirStmt::Assign {
                        dst,
                        rvalue: Rvalue::Use(val),
                    });
                }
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

    fn lower_expr(&mut self, id: ExprId) -> Operand {
        let ty = self.typed.expr_types[id.index()];
        match self.ast.expr_kind(id) {
            ExprKind::IntLit(v) => Operand::ConstInt(v as i64, ty),
            ExprKind::BoolLit(v) => Operand::ConstBool(v),
            ExprKind::Ident(_) => match self.typed.expr_resolutions[id.index()] {
                Some(Resolution::Local(lid)) => Operand::Local(lid),
                _ => Operand::ConstInt(0, Ty::Int),
            },
            ExprKind::Unary { op, operand } => {
                let op_val = self.lower_expr(operand);
                let dst = self.new_temp(ty);
                self.push_stmt(MirStmt::Assign {
                    dst,
                    rvalue: Rvalue::Unary {
                        op,
                        operand: op_val,
                    },
                });
                Operand::Local(dst)
            }
            ExprKind::Binary {
                op: BinaryOp::And,
                lhs,
                rhs,
            } => {
                let dst = self.new_temp(Ty::Bool);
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
                    dst,
                    rvalue: Rvalue::Use(Operand::ConstBool(false)),
                });
                self.terminate(Terminator::Goto(merge_bb));

                self.current = rhs_bb;
                let rval = self.lower_expr(rhs);
                self.push_stmt(MirStmt::Assign {
                    dst,
                    rvalue: Rvalue::Use(rval),
                });
                self.terminate(Terminator::Goto(merge_bb));

                self.current = merge_bb;
                Operand::Local(dst)
            }
            ExprKind::Binary {
                op: BinaryOp::Or,
                lhs,
                rhs,
            } => {
                let dst = self.new_temp(Ty::Bool);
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
                    dst,
                    rvalue: Rvalue::Use(Operand::ConstBool(true)),
                });
                self.terminate(Terminator::Goto(merge_bb));

                self.current = rhs_bb;
                let rval = self.lower_expr(rhs);
                self.push_stmt(MirStmt::Assign {
                    dst,
                    rvalue: Rvalue::Use(rval),
                });
                self.terminate(Terminator::Goto(merge_bb));

                self.current = merge_bb;
                Operand::Local(dst)
            }
            ExprKind::Binary { op, lhs, rhs } => {
                let lval = self.lower_expr(lhs);
                let rval = self.lower_expr(rhs);
                let dst = self.new_temp(ty);
                self.push_stmt(MirStmt::Assign {
                    dst,
                    rvalue: Rvalue::Binary {
                        op,
                        lhs: lval,
                        rhs: rval,
                    },
                });
                Operand::Local(dst)
            }
            ExprKind::Call { args, .. } => {
                let callee = match self.typed.expr_resolutions[id.index()] {
                    Some(Resolution::Func(fid)) => fid,
                    _ => return Operand::ConstInt(0, Ty::Int),
                };
                let arg_ops: Vec<Operand> = self
                    .ast
                    .expr_slice(args)
                    .iter()
                    .map(|&a| self.lower_expr(a))
                    .collect();
                let dst = if ty == Ty::Unit {
                    None
                } else {
                    Some(self.new_temp(ty))
                };
                let next = self.new_block();
                self.terminate(Terminator::Call {
                    callee,
                    args: arg_ops,
                    dst,
                    next,
                });
                self.current = next;
                match dst {
                    Some(lid) => Operand::Local(lid),
                    None => Operand::ConstInt(0, Ty::Unit),
                }
            }
            ExprKind::Error => Operand::ConstInt(0, Ty::Error),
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
            let _ = write!(out, "%{} ({}): {}", local.id.0, local.name, local.ty);
        }
        let _ = writeln!(out, ") -> {} {{", func.return_ty);

        for (bb_idx, bb) in func.blocks.iter().enumerate() {
            let _ = writeln!(out, "  bb{bb_idx}:");
            for stmt in &bb.stmts {
                match stmt {
                    MirStmt::Assign { dst, rvalue } => {
                        let local = &func.locals[dst.index()];
                        let _ = write!(out, "    %{} ({}) = ", local.id.0, local.name);
                        fmt_rvalue(rvalue, &mut out);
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

fn fmt_operand(op: Operand, out: &mut String) {
    match op {
        Operand::Local(id) => {
            let _ = write!(out, "%{}", id.0);
        }
        Operand::ConstInt(v, ty) => {
            let _ = write!(out, "{v}_{ty}");
        }
        Operand::ConstBool(v) => {
            let _ = write!(out, "{v}");
        }
    }
}

fn fmt_rvalue(rv: &Rvalue, out: &mut String) {
    match rv {
        Rvalue::Use(op) => fmt_operand(*op, out),
        Rvalue::Unary { op, operand } => {
            let _ = write!(out, "{}(", op.as_str());
            fmt_operand(*operand, out);
            out.push(')');
        }
        Rvalue::Binary { op, lhs, rhs } => {
            fmt_operand(*lhs, out);
            let _ = write!(out, " {} ", op.as_str());
            fmt_operand(*rhs, out);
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
            fmt_operand(*cond, out);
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
            for (i, &arg) in args.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                fmt_operand(arg, out);
            }
            let _ = write!(out, ") -> bb{}", next.0);
        }
        Terminator::Return(None) => out.push_str("return"),
        Terminator::Return(Some(op)) => {
            out.push_str("return ");
            fmt_operand(*op, out);
        }
        Terminator::Unreachable => out.push_str("unreachable"),
    }
}
