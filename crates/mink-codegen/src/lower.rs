use cranelift_codegen::Context;
use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::{AbiParam, InstBuilder, Signature, Type, Value, types};
use cranelift_codegen::isa::CallConv;
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext, Variable};
use cranelift_module::{FuncId as ClifFuncId, Linkage, Module};
use mink_ast::{BinaryOp, UnaryOp};
use mink_diagnostics::{Diagnostic, DiagnosticBag};
use mink_mir::{MirFunction, MirPackage, MirStmt, Operand, Rvalue, Terminator};
use mink_sema::Ty;

pub fn mangle_fn_name(name: &str) -> String {
    format!("mink_fn_{name}")
}

pub fn clif_type(ty: Ty) -> Option<Type> {
    match ty {
        Ty::Unit | Ty::Error => None,
        Ty::Bool | Ty::I8 | Ty::U8 => Some(types::I8),
        Ty::I16 | Ty::U16 => Some(types::I16),
        Ty::I32 | Ty::U32 => Some(types::I32),
        Ty::Int | Ty::Uint | Ty::I64 | Ty::U64 | Ty::IntVar(_) => Some(types::I64),
        Ty::F32 => Some(types::F32),
        Ty::F64 => Some(types::F64),
    }
}

pub fn build_signature(func: &MirFunction, call_conv: CallConv) -> Signature {
    let mut sig = Signature::new(call_conv);
    for &pid in &func.params {
        if let Some(ty) = clif_type(func.locals[pid.index()].ty) {
            sig.params.push(AbiParam::new(ty));
        }
    }
    if let Some(ret_ty) = clif_type(func.return_ty) {
        sig.returns.push(AbiParam::new(ret_ty));
    }
    sig
}

pub fn declare_all_functions<M: Module>(
    pkg: &MirPackage,
    module: &mut M,
    diagnostics: &mut DiagnosticBag,
) -> Option<Vec<ClifFuncId>> {
    let call_conv = module.isa().default_call_conv();
    let mut ids = Vec::with_capacity(pkg.functions.len());
    for func in &pkg.functions {
        let sig = build_signature(func, call_conv);
        let sym = mangle_fn_name(&func.name);
        match module.declare_function(&sym, Linkage::Export, &sig) {
            Ok(id) => ids.push(id),
            Err(err) => {
                diagnostics.push(
                    Diagnostic::error(format!("failed to declare function `{}`: {err}", func.name))
                        .with_code("E0300"),
                );
                return None;
            }
        }
    }
    Some(ids)
}

/// Lowers a single [`MirFunction`] into Cranelift IR inside `ctx.func`.
/// Shared verbatim by AOT object emission, CLIF snapshots, and in-process JIT.
pub fn lower_function<M: Module>(
    func: &MirFunction,
    pkg: &MirPackage,
    module: &mut M,
    func_ids: &[ClifFuncId],
    ctx: &mut Context,
    fb_ctx: &mut FunctionBuilderContext,
) {
    let call_conv = module.isa().default_call_conv();
    ctx.func.signature = build_signature(func, call_conv);

    let mut builder = FunctionBuilder::new(&mut ctx.func, fb_ctx);

    let clif_blocks: Vec<_> = (0..func.blocks.len())
        .map(|_| builder.create_block())
        .collect();

    // Entry block receives function parameters.
    builder.append_block_params_for_function_params(clif_blocks[0]);
    builder.switch_to_block(clif_blocks[0]);

    // Declare a Cranelift SSA variable for each non-unit MIR local.
    let mut vars: Vec<Option<Variable>> = Vec::with_capacity(func.locals.len());
    for local in &func.locals {
        if let Some(ty) = clif_type(local.ty) {
            let var = builder.declare_var(ty);
            vars.push(Some(var));
        } else {
            vars.push(None);
        }
    }

    // Bind entry block params to their corresponding local variables.
    let entry_params: Vec<Value> = builder.block_params(clif_blocks[0]).to_vec();
    let mut param_slot = 0;
    for &pid in &func.params {
        if let Some(var) = vars[pid.index()] {
            builder.def_var(var, entry_params[param_slot]);
            param_slot += 1;
        }
    }

    for (bb_idx, bb) in func.blocks.iter().enumerate() {
        if bb_idx > 0 {
            builder.switch_to_block(clif_blocks[bb_idx]);
        }

        for stmt in &bb.stmts {
            match stmt {
                MirStmt::Assign { dst, rvalue } => {
                    let val = lower_rvalue(rvalue, func, &vars, &mut builder);
                    if let (Some(var), Some(v)) = (vars[dst.index()], val) {
                        builder.def_var(var, v);
                    }
                }
            }
        }

        match &bb.term {
            Terminator::Goto(target) => {
                builder.ins().jump(clif_blocks[target.index()], &[]);
            }
            Terminator::Branch {
                cond,
                then_bb,
                else_bb,
            } => {
                let cond_val = lower_operand(*cond, &vars, &mut builder)
                    .expect("branch condition must have a value");
                builder.ins().brif(
                    cond_val,
                    clif_blocks[then_bb.index()],
                    &[],
                    clif_blocks[else_bb.index()],
                    &[],
                );
            }
            Terminator::Call {
                callee,
                args,
                dst,
                next,
            } => {
                let callee_ref = module.declare_func_in_func(func_ids[callee.index()], builder.func);
                let arg_vals: Vec<Value> = args
                    .iter()
                    .filter_map(|&op| lower_operand(op, &vars, &mut builder))
                    .collect();
                let call = builder.ins().call(callee_ref, &arg_vals);
                if let Some(dst_local) = dst
                    && let Some(var) = vars[dst_local.index()]
                    && let Some(&res) = builder.inst_results(call).first()
                {
                    builder.def_var(var, res);
                }
                builder.ins().jump(clif_blocks[next.index()], &[]);
            }
            Terminator::Return(val) => match val.and_then(|op| lower_operand(op, &vars, &mut builder)) {
                Some(v) => {
                    builder.ins().return_(&[v]);
                }
                None => {
                    builder.ins().return_(&[]);
                }
            },
            Terminator::Unreachable => {
                builder.ins().trap(cranelift_codegen::ir::TrapCode::unwrap_user(1));
            }
        }
    }

    builder.seal_all_blocks();
    builder.finalize(module.target_config());
    let _ = pkg;
}

fn lower_operand(
    op: Operand,
    vars: &[Option<Variable>],
    builder: &mut FunctionBuilder<'_>,
) -> Option<Value> {
    match op {
        Operand::Local(id) => vars[id.index()].map(|v| builder.use_var(v)),
        Operand::ConstInt(v, ty) => {
            let cty = clif_type(ty)?;
            Some(builder.ins().iconst(cty, v))
        }
        Operand::ConstBool(v) => Some(builder.ins().iconst(types::I8, i64::from(v))),
    }
}

fn operand_ty(op: Operand, func: &MirFunction) -> Ty {
    match op {
        Operand::Local(id) => func.locals[id.index()].ty,
        Operand::ConstInt(_, ty) => ty,
        Operand::ConstBool(_) => Ty::Bool,
    }
}

fn lower_rvalue(
    rvalue: &Rvalue,
    func: &MirFunction,
    vars: &[Option<Variable>],
    builder: &mut FunctionBuilder<'_>,
) -> Option<Value> {
    match rvalue {
        Rvalue::Use(op) => lower_operand(*op, vars, builder),
        Rvalue::Unary { op, operand } => {
            let val = lower_operand(*operand, vars, builder)?;
            match op {
                UnaryOp::Neg => Some(builder.ins().ineg(val)),
                UnaryOp::Not => {
                    let one = builder.ins().iconst(types::I8, 1);
                    Some(builder.ins().bxor(val, one))
                }
            }
        }
        Rvalue::Binary { op, lhs, rhs } => {
            let lv = lower_operand(*lhs, vars, builder)?;
            let rv = lower_operand(*rhs, vars, builder)?;
            let ty = operand_ty(*lhs, func);
            let unsigned = ty.is_unsigned_int();
            let result = match op {
                BinaryOp::Add => builder.ins().iadd(lv, rv),
                BinaryOp::Sub => builder.ins().isub(lv, rv),
                BinaryOp::Mul => builder.ins().imul(lv, rv),
                BinaryOp::Div => {
                    if unsigned {
                        builder.ins().udiv(lv, rv)
                    } else {
                        builder.ins().sdiv(lv, rv)
                    }
                }
                BinaryOp::Mod => {
                    if unsigned {
                        builder.ins().urem(lv, rv)
                    } else {
                        builder.ins().srem(lv, rv)
                    }
                }
                BinaryOp::Eq => builder.ins().icmp(IntCC::Equal, lv, rv),
                BinaryOp::NotEq => builder.ins().icmp(IntCC::NotEqual, lv, rv),
                BinaryOp::Lt => {
                    let cc = if unsigned {
                        IntCC::UnsignedLessThan
                    } else {
                        IntCC::SignedLessThan
                    };
                    builder.ins().icmp(cc, lv, rv)
                }
                BinaryOp::LtEq => {
                    let cc = if unsigned {
                        IntCC::UnsignedLessThanOrEqual
                    } else {
                        IntCC::SignedLessThanOrEqual
                    };
                    builder.ins().icmp(cc, lv, rv)
                }
                BinaryOp::Gt => {
                    let cc = if unsigned {
                        IntCC::UnsignedGreaterThan
                    } else {
                        IntCC::SignedGreaterThan
                    };
                    builder.ins().icmp(cc, lv, rv)
                }
                BinaryOp::GtEq => {
                    let cc = if unsigned {
                        IntCC::UnsignedGreaterThanOrEqual
                    } else {
                        IntCC::SignedGreaterThanOrEqual
                    };
                    builder.ins().icmp(cc, lv, rv)
                }
                BinaryOp::And => builder.ins().band(lv, rv),
                BinaryOp::Or => builder.ins().bor(lv, rv),
            };
            Some(result)
        }
    }
}
