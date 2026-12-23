use cranelift_codegen::Context;
use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::{
    AbiParam, InstBuilder, MemFlagsData, Signature, StackSlot, StackSlotData, StackSlotKind, Type,
    Value, types,
};
use cranelift_codegen::isa::CallConv;
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext, Variable};
use cranelift_module::{DataDescription, FuncId as ClifFuncId, Linkage, Module};
use mink_ast::{BinaryOp, UnaryOp};
use mink_diagnostics::{Diagnostic, DiagnosticBag};
use mink_mir::{MirFunction, MirPackage, MirStmt, Operand, Place, Projection, Rvalue, Terminator};
use mink_sema::{Storage, TyId, TyKind, TypeArena, TypeLayout};

pub fn mangle_fn_name(name: &str) -> String {
    format!("mink_fn_{name}")
}

pub fn clif_scalar_type(ty: TyId, types_arena: &TypeArena) -> Option<Type> {
    match types_arena.kind(ty) {
        TyKind::Unit | TyKind::Error => None,
        TyKind::Bool | TyKind::I8 | TyKind::U8 => Some(types::I8),
        TyKind::I16 | TyKind::U16 => Some(types::I16),
        TyKind::I32 | TyKind::U32 => Some(types::I32),
        TyKind::Int
        | TyKind::Uint
        | TyKind::I64
        | TyKind::U64
        | TyKind::IntVar(_)
        | TyKind::Ptr(_) => Some(types::I64),
        TyKind::F32 => Some(types::F32),
        TyKind::F64 => Some(types::F64),
        // Aggregates are passed/returned by pointer (sret / caller-copied temp).
        TyKind::Struct(_)
        | TyKind::Tuple(_)
        | TyKind::Enum(_)
        | TyKind::Option(_)
        | TyKind::Result(_, _)
        | TyKind::TypeVar(_) => None,
    }
}

pub fn build_signature(func: &MirFunction, pkg: &MirPackage, call_conv: CallConv) -> Signature {
    let mut sig = Signature::new(call_conv);
    if pkg.types.is_aggregate(func.return_ty) {
        // Hidden sret pointer as first parameter.
        sig.params.push(AbiParam::new(types::I64));
    }
    for &pid in &func.params {
        let pty = func.locals[pid.index()].ty;
        if pkg.types.is_aggregate(pty) {
            sig.params.push(AbiParam::new(types::I64));
        } else if let Some(ty) = clif_scalar_type(pty, &pkg.types) {
            sig.params.push(AbiParam::new(ty));
        }
    }
    if !pkg.types.is_aggregate(func.return_ty)
        && let Some(ret_ty) = clif_scalar_type(func.return_ty, &pkg.types)
    {
        sig.returns.push(AbiParam::new(ret_ty));
    }
    sig
}

pub struct RuntimeIds {
    pub alloc: ClifFuncId,
}

pub fn declare_runtime_helpers<M: Module>(
    module: &mut M,
    diagnostics: &mut DiagnosticBag,
) -> Option<RuntimeIds> {
    let call_conv = module.isa().default_call_conv();
    let mut alloc_sig = Signature::new(call_conv);
    alloc_sig.params.push(AbiParam::new(types::I64)); // size
    alloc_sig.params.push(AbiParam::new(types::I64)); // align
    alloc_sig.params.push(AbiParam::new(types::I64)); // type_desc ptr
    alloc_sig.returns.push(AbiParam::new(types::I64)); // *mut u8

    let alloc = match module.declare_function("mink_rt_alloc", Linkage::Import, &alloc_sig) {
        Ok(id) => id,
        Err(err) => {
            diagnostics.push(
                Diagnostic::error(format!("failed to declare `mink_rt_alloc`: {err}"))
                    .with_code("E0300"),
            );
            return None;
        }
    };
    Some(RuntimeIds { alloc })
}

pub fn declare_all_functions<M: Module>(
    pkg: &MirPackage,
    module: &mut M,
    diagnostics: &mut DiagnosticBag,
) -> Option<Vec<ClifFuncId>> {
    let call_conv = module.isa().default_call_conv();
    let mut ids = Vec::with_capacity(pkg.functions.len());
    for func in &pkg.functions {
        let sig = build_signature(func, pkg, call_conv);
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

#[derive(Clone, Copy)]
enum LocalBacking {
    None,
    Reg(Variable),
    Stack(StackSlot),
    /// Holds a pointer (I64) to heap-allocated storage (from `mink_rt_alloc`).
    Heap(Variable),
    /// Holds a pointer (I64) to caller-allocated aggregate parameter memory.
    ParamPtr(Variable),
}

/// Lowers a single [`MirFunction`] into Cranelift IR inside `ctx.func`.
/// Shared verbatim by AOT object emission, CLIF snapshots, and in-process JIT.
pub fn lower_function<M: Module>(
    func: &MirFunction,
    pkg: &MirPackage,
    module: &mut M,
    func_ids: &[ClifFuncId],
    rt: &RuntimeIds,
    ctx: &mut Context,
    fb_ctx: &mut FunctionBuilderContext,
) {
    let call_conv = module.isa().default_call_conv();
    ctx.func.signature = build_signature(func, pkg, call_conv);

    let mut builder = FunctionBuilder::new(&mut ctx.func, fb_ctx);

    let clif_blocks: Vec<_> = (0..func.blocks.len())
        .map(|_| builder.create_block())
        .collect();

    builder.append_block_params_for_function_params(clif_blocks[0]);
    builder.switch_to_block(clif_blocks[0]);

    let entry_params: Vec<Value> = builder.block_params(clif_blocks[0]).to_vec();
    let mut param_cursor = 0usize;

    let sret_var = if pkg.types.is_aggregate(func.return_ty) {
        let v = builder.declare_var(types::I64);
        builder.def_var(v, entry_params[param_cursor]);
        param_cursor += 1;
        Some(v)
    } else {
        None
    };

    let param_count = func.params.len();
    let mut backings: Vec<LocalBacking> = Vec::with_capacity(func.locals.len());

    for (idx, local) in func.locals.iter().enumerate() {
        let is_param = idx < param_count;
        let is_agg = pkg.types.is_aggregate(local.ty);
        let layout = pkg.layout_of(local.ty);

        let backing = match local.storage {
            Storage::Heap => {
                let var = builder.declare_var(types::I64);
                LocalBacking::Heap(var)
            }
            Storage::Stack => {
                if is_param && is_agg {
                    let var = builder.declare_var(types::I64);
                    LocalBacking::ParamPtr(var)
                } else {
                    let slot = create_stack_slot(&mut builder, &layout);
                    LocalBacking::Stack(slot)
                }
            }
            Storage::Register => match clif_scalar_type(local.ty, &pkg.types) {
                Some(ty) => LocalBacking::Reg(builder.declare_var(ty)),
                None => LocalBacking::None,
            },
        };
        backings.push(backing);
    }

    // Bind incoming ABI parameters to their local backings.
    for &pid in &func.params {
        let local = &func.locals[pid.index()];
        let is_agg = pkg.types.is_aggregate(local.ty);
        if !is_agg && clif_scalar_type(local.ty, &pkg.types).is_none() {
            continue;
        }
        let incoming = entry_params[param_cursor];
        param_cursor += 1;

        match backings[pid.index()] {
            LocalBacking::Reg(var) | LocalBacking::ParamPtr(var) => {
                builder.def_var(var, incoming);
            }
            LocalBacking::Stack(slot) => {
                // Address-taken scalar param stored into its stack slot.
                builder.ins().stack_store(types::I64, incoming, slot, 0);
            }
            LocalBacking::Heap(var) => {
                // Parameter whose own address escapes: allocate on Mink heap and copy in.
                let layout = pkg.layout_of(local.ty);
                let heap_ptr = emit_heap_alloc(module, rt, &layout, &mut builder);
                builder.def_var(var, heap_ptr);
                if is_agg {
                    copy_memory(&mut builder, heap_ptr, incoming, layout.size, layout.align);
                } else {
                    let flags = default_mem_flags(&mut builder);
                    builder.ins().store(flags, incoming, heap_ptr, 0);
                }
            }
            LocalBacking::None => {}
        }
    }

    for (bb_idx, bb) in func.blocks.iter().enumerate() {
        if bb_idx > 0 {
            builder.switch_to_block(clif_blocks[bb_idx]);
        }

        for stmt in &bb.stmts {
            match stmt {
                MirStmt::HeapAlloc { dst, layout } => {
                    let heap_ptr = emit_heap_alloc(module, rt, layout, &mut builder);
                    if let LocalBacking::Heap(var) = backings[dst.index()] {
                        builder.def_var(var, heap_ptr);
                    }
                }
                MirStmt::Assign { dst, rvalue } => {
                    lower_assign(dst, rvalue, func, pkg, &backings, &mut builder);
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
                let cond_val = lower_scalar_operand(cond, func, pkg, &backings, &mut builder)
                    .expect("branch condition must have a scalar value");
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
                let callee_fn = &pkg.functions[callee.index()];
                let callee_ref =
                    module.declare_func_in_func(func_ids[callee.index()], builder.func);
                let mut arg_vals = Vec::new();

                // Hidden sret destination if callee returns an aggregate.
                if pkg.types.is_aggregate(callee_fn.return_ty) {
                    let sret_addr = if let Some(dst_local) = dst {
                        lower_local_addr(*dst_local, &backings, &mut builder)
                    } else {
                        let layout = pkg.layout_of(callee_fn.return_ty);
                        let scratch = create_stack_slot(&mut builder, &layout);
                        builder.ins().stack_addr(types::I64, scratch, 0)
                    };
                    arg_vals.push(sret_addr);
                }

                for (i, arg) in args.iter().enumerate() {
                    let param_ty = callee_fn.locals[callee_fn.params[i].index()].ty;
                    if pkg.types.is_aggregate(param_ty) {
                        // Value semantics: copy argument into a fresh temp slot for the callee.
                        let layout = pkg.layout_of(param_ty);
                        let slot = create_stack_slot(&mut builder, &layout);
                        let dst_addr = builder.ins().stack_addr(types::I64, slot, 0);
                        let src_addr =
                            lower_aggregate_operand(arg, func, pkg, &backings, &mut builder);
                        copy_memory(&mut builder, dst_addr, src_addr, layout.size, layout.align);
                        arg_vals.push(dst_addr);
                    } else if let Some(v) =
                        lower_scalar_operand(arg, func, pkg, &backings, &mut builder)
                    {
                        arg_vals.push(v);
                    }
                }

                let call = builder.ins().call(callee_ref, &arg_vals);
                if !pkg.types.is_aggregate(callee_fn.return_ty)
                    && let Some(dst_local) = dst
                    && let Some(&res) = builder.inst_results(call).first()
                {
                    store_scalar_to_local(*dst_local, res, &backings, &mut builder);
                }
                builder.ins().jump(clif_blocks[next.index()], &[]);
            }
            Terminator::Return(val) => {
                if let Some(sret) = sret_var {
                    if let Some(op) = val {
                        let layout = pkg.layout_of(func.return_ty);
                        let dst_addr = builder.use_var(sret);
                        let src_addr =
                            lower_aggregate_operand(op, func, pkg, &backings, &mut builder);
                        copy_memory(&mut builder, dst_addr, src_addr, layout.size, layout.align);
                    }
                    builder.ins().return_(&[]);
                } else {
                    match val
                        .as_ref()
                        .and_then(|op| lower_scalar_operand(op, func, pkg, &backings, &mut builder))
                    {
                        Some(v) => {
                            builder.ins().return_(&[v]);
                        }
                        None => {
                            builder.ins().return_(&[]);
                        }
                    }
                }
            }
            Terminator::Unreachable => {
                builder
                    .ins()
                    .trap(cranelift_codegen::ir::TrapCode::unwrap_user(1));
            }
        }
    }

    builder.seal_all_blocks();
    builder.finalize(module.target_config());
}

fn create_stack_slot(builder: &mut FunctionBuilder<'_>, layout: &TypeLayout) -> StackSlot {
    let size = layout.size.max(1);
    let align_shift = layout.align.max(1).trailing_zeros() as u8;
    builder.create_sized_stack_slot(StackSlotData::new(
        StackSlotKind::ExplicitSlot,
        size,
        align_shift,
    ))
}

fn default_mem_flags(_builder: &mut FunctionBuilder<'_>) -> MemFlagsData {
    MemFlagsData::new()
}

/// Emits a read-only `MinkTypeDesc` data object into the module and calls `mink_rt_alloc`.
fn emit_heap_alloc<M: Module>(
    module: &mut M,
    rt: &RuntimeIds,
    layout: &TypeLayout,
    builder: &mut FunctionBuilder<'_>,
) -> Value {
    let desc_ptr = if let Ok(data_id) = module.declare_anonymous_data(false, false) {
        let mut bytes = Vec::with_capacity(24);
        bytes.extend_from_slice(&(layout.size as u64).to_ne_bytes());
        bytes.extend_from_slice(&(layout.align.max(1) as u64).to_ne_bytes());
        bytes.extend_from_slice(&layout.ptr_bitmap.to_ne_bytes());
        let mut desc = DataDescription::new();
        desc.define(bytes.into_boxed_slice());
        if module.define_data(data_id, &desc).is_ok() {
            let gv = module.declare_data_in_func(data_id, builder.func);
            builder.ins().symbol_value(types::I64, gv)
        } else {
            builder.ins().iconst(types::I64, 0)
        }
    } else {
        builder.ins().iconst(types::I64, 0)
    };

    let alloc_ref = module.declare_func_in_func(rt.alloc, builder.func);
    let size_val = builder.ins().iconst(types::I64, layout.size.max(1) as i64);
    let align_val = builder.ins().iconst(types::I64, layout.align.max(1) as i64);
    let call = builder
        .ins()
        .call(alloc_ref, &[size_val, align_val, desc_ptr]);
    builder.inst_results(call)[0]
}

fn place_ty(place: &Place, func: &MirFunction, pkg: &MirPackage) -> TyId {
    let mut ty = func.locals[place.base.index()].ty;
    for proj in &place.projections {
        match *proj {
            Projection::Deref => {
                ty = pkg.types.pointee(ty).unwrap_or(TyId::ERROR);
            }
            Projection::Field(idx) => {
                ty = match pkg.types.kind(ty) {
                    TyKind::Struct(sid) => pkg.structs[sid.index()].fields[idx as usize].ty,
                    TyKind::Tuple(elems) => elems[idx as usize],
                    _ => TyId::ERROR,
                };
            }
            Projection::VariantField {
                variant_idx,
                field_idx,
            } => {
                ty = pkg
                    .types
                    .variant_payloads(ty, &pkg.enums)
                    .and_then(|v| v.get(variant_idx as usize)?.get(field_idx as usize).copied())
                    .unwrap_or(TyId::ERROR);
            }
        }
    }
    ty
}

fn operand_ty(op: &Operand, func: &MirFunction, pkg: &MirPackage) -> TyId {
    match op {
        Operand::Place(place) => place_ty(place, func, pkg),
        Operand::ConstInt(_, ty) => *ty,
        Operand::ConstBool(_) => TyId::BOOL,
    }
}

fn lower_local_addr(
    id: mink_sema::LocalId,
    backings: &[LocalBacking],
    builder: &mut FunctionBuilder<'_>,
) -> Value {
    match backings[id.index()] {
        LocalBacking::Stack(slot) => builder.ins().stack_addr(types::I64, slot, 0),
        LocalBacking::Heap(var) | LocalBacking::ParamPtr(var) => builder.use_var(var),
        LocalBacking::Reg(_) | LocalBacking::None => {
            panic!("cannot take address of non-memory local %{}", id.0)
        }
    }
}

fn store_scalar_to_local(
    id: mink_sema::LocalId,
    val: Value,
    backings: &[LocalBacking],
    builder: &mut FunctionBuilder<'_>,
) {
    match backings[id.index()] {
        LocalBacking::Reg(var) => builder.def_var(var, val),
        LocalBacking::Stack(slot) => {
            builder.ins().stack_store(types::I64, val, slot, 0);
        }
        LocalBacking::Heap(var) | LocalBacking::ParamPtr(var) => {
            let ptr = builder.use_var(var);
            let flags = default_mem_flags(builder);
            builder.ins().store(flags, val, ptr, 0);
        }
        LocalBacking::None => {}
    }
}

/// Computes the memory address (`I64` pointer) of any addressable [`Place`].
fn lower_place_addr(
    place: &Place,
    func: &MirFunction,
    pkg: &MirPackage,
    backings: &[LocalBacking],
    builder: &mut FunctionBuilder<'_>,
) -> Value {
    let mut ty = func.locals[place.base.index()].ty;
    let mut iter = place.projections.iter().peekable();

    // If the base local is a register holding a pointer and the first projection
    // is `Deref`, the register value itself is the address of the pointee.
    let mut addr = match backings[place.base.index()] {
        LocalBacking::Reg(var) => {
            assert!(
                matches!(iter.next(), Some(Projection::Deref)),
                "cannot take address of register local %{} without deref",
                place.base.0
            );
            ty = pkg.types.pointee(ty).expect("deref on non-pointer");
            builder.use_var(var)
        }
        LocalBacking::Stack(slot) => builder.ins().stack_addr(types::I64, slot, 0),
        LocalBacking::Heap(var) | LocalBacking::ParamPtr(var) => builder.use_var(var),
        LocalBacking::None => panic!("cannot take address of unit local %{}", place.base.0),
    };

    for &proj in iter {
        match proj {
            Projection::Deref => {
                let flags = default_mem_flags(builder);
                addr = builder.ins().load(types::I64, flags, addr, 0);
                ty = pkg.types.pointee(ty).expect("deref on non-pointer");
            }
            Projection::Field(idx) => {
                let layout = pkg.layout_of(ty);
                let offset = layout.field_offsets[idx as usize];
                if offset != 0 {
                    addr = builder.ins().iadd_imm_s(addr, offset as i64);
                }
                ty = match pkg.types.kind(ty) {
                    TyKind::Struct(sid) => pkg.structs[sid.index()].fields[idx as usize].ty,
                    TyKind::Tuple(elems) => elems[idx as usize],
                    _ => TyId::ERROR,
                };
            }
            Projection::VariantField {
                variant_idx,
                field_idx,
            } => {
                let el = pkg.enum_layout_of(ty);
                let offset = el.variant_field_offsets[variant_idx as usize][field_idx as usize];
                if offset != 0 {
                    addr = builder.ins().iadd_imm_s(addr, offset as i64);
                }
                ty = pkg
                    .types
                    .variant_payloads(ty, &pkg.enums)
                    .and_then(|v| v.get(variant_idx as usize)?.get(field_idx as usize).copied())
                    .unwrap_or(TyId::ERROR);
            }
        }
    }

    addr
}

fn lower_scalar_operand(
    op: &Operand,
    func: &MirFunction,
    pkg: &MirPackage,
    backings: &[LocalBacking],
    builder: &mut FunctionBuilder<'_>,
) -> Option<Value> {
    match op {
        Operand::Place(place) => {
            if place.projections.is_empty()
                && let LocalBacking::Reg(var) = backings[place.base.index()]
            {
                return Some(builder.use_var(var));
            }
            let ty = place_ty(place, func, pkg);
            let cty = clif_scalar_type(ty, &pkg.types)?;
            let addr = lower_place_addr(place, func, pkg, backings, builder);
            let flags = default_mem_flags(builder);
            Some(builder.ins().load(cty, flags, addr, 0))
        }
        Operand::ConstInt(v, ty) => {
            let cty = clif_scalar_type(*ty, &pkg.types)?;
            Some(builder.ins().iconst(cty, *v))
        }
        Operand::ConstBool(v) => Some(builder.ins().iconst(types::I8, i64::from(*v))),
    }
}

fn lower_aggregate_operand(
    op: &Operand,
    func: &MirFunction,
    pkg: &MirPackage,
    backings: &[LocalBacking],
    builder: &mut FunctionBuilder<'_>,
) -> Value {
    match op {
        Operand::Place(place) => lower_place_addr(place, func, pkg, backings, builder),
        _ => panic!("expected aggregate place operand"),
    }
}

fn lower_assign(
    dst: &Place,
    rvalue: &Rvalue,
    func: &MirFunction,
    pkg: &MirPackage,
    backings: &[LocalBacking],
    builder: &mut FunctionBuilder<'_>,
) {
    let dst_ty = place_ty(dst, func, pkg);

    if let Rvalue::EnumInit {
        variant_idx,
        fields,
    } = rvalue
    {
        let dst_addr = lower_place_addr(dst, func, pkg, backings, builder);
        let el = pkg.enum_layout_of(dst_ty);
        let tag_val = builder.ins().iconst(types::I32, i64::from(*variant_idx));
        let flags = default_mem_flags(builder);
        builder.ins().store(flags, tag_val, dst_addr, 0);

        let field_tys = pkg
            .types
            .variant_payloads(dst_ty, &pkg.enums)
            .and_then(|mut v| {
                if (*variant_idx as usize) < v.len() {
                    Some(v.swap_remove(*variant_idx as usize))
                } else {
                    None
                }
            })
            .unwrap_or_default();
        let offsets = &el.variant_field_offsets[*variant_idx as usize];
        for (i, op) in fields.iter().enumerate() {
            let off = offsets[i];
            let field_addr = if off == 0 {
                dst_addr
            } else {
                builder.ins().iadd_imm_s(dst_addr, off as i64)
            };
            let fty = field_tys[i];
            if pkg.types.is_aggregate(fty) {
                let fl = pkg.layout_of(fty);
                let src_addr = lower_aggregate_operand(op, func, pkg, backings, builder);
                copy_memory(builder, field_addr, src_addr, fl.size, fl.align);
            } else if let Some(val) = lower_scalar_operand(op, func, pkg, backings, builder) {
                let flags = default_mem_flags(builder);
                builder.ins().store(flags, val, field_addr, 0);
            }
        }
        return;
    }

    if let Rvalue::Aggregate(ops) = rvalue {
        let dst_addr = lower_place_addr(dst, func, pkg, backings, builder);
        let layout = pkg.layout_of(dst_ty);
        let field_tys: Vec<TyId> = match pkg.types.kind(dst_ty) {
            TyKind::Struct(sid) => pkg.structs[sid.index()]
                .fields
                .iter()
                .map(|f| f.ty)
                .collect(),
            TyKind::Tuple(elems) => elems.clone(),
            _ => Vec::new(),
        };
        for (i, op) in ops.iter().enumerate() {
            let off = layout.field_offsets[i];
            let field_addr = if off == 0 {
                dst_addr
            } else {
                builder.ins().iadd_imm_s(dst_addr, off as i64)
            };
            let fty = field_tys[i];
            if pkg.types.is_aggregate(fty) {
                let fl = pkg.layout_of(fty);
                let src_addr = lower_aggregate_operand(op, func, pkg, backings, builder);
                copy_memory(builder, field_addr, src_addr, fl.size, fl.align);
            } else if let Some(val) = lower_scalar_operand(op, func, pkg, backings, builder) {
                let flags = default_mem_flags(builder);
                builder.ins().store(flags, val, field_addr, 0);
            }
        }
        return;
    }

    if pkg.types.is_aggregate(dst_ty) {
        if let Rvalue::Use(op) = rvalue {
            let layout = pkg.layout_of(dst_ty);
            let dst_addr = lower_place_addr(dst, func, pkg, backings, builder);
            let src_addr = lower_aggregate_operand(op, func, pkg, backings, builder);
            copy_memory(builder, dst_addr, src_addr, layout.size, layout.align);
        }
        return;
    }

    let val = lower_scalar_rvalue(rvalue, func, pkg, backings, builder);
    if let Some(v) = val {
        if dst.projections.is_empty() {
            store_scalar_to_local(dst.base, v, backings, builder);
        } else {
            let addr = lower_place_addr(dst, func, pkg, backings, builder);
            let flags = default_mem_flags(builder);
            builder.ins().store(flags, v, addr, 0);
        }
    }
}

fn lower_scalar_rvalue(
    rvalue: &Rvalue,
    func: &MirFunction,
    pkg: &MirPackage,
    backings: &[LocalBacking],
    builder: &mut FunctionBuilder<'_>,
) -> Option<Value> {
    match rvalue {
        Rvalue::Use(op) => lower_scalar_operand(op, func, pkg, backings, builder),
        Rvalue::AddrOf(place) => Some(lower_place_addr(place, func, pkg, backings, builder)),
        Rvalue::EnumTag(op) => {
            let addr = lower_aggregate_operand(op, func, pkg, backings, builder);
            let flags = default_mem_flags(builder);
            Some(builder.ins().load(types::I32, flags, addr, 0))
        }
        Rvalue::Aggregate(_) | Rvalue::EnumInit { .. } => None,
        Rvalue::Unary { op, operand } => {
            let val = lower_scalar_operand(operand, func, pkg, backings, builder)?;
            match op {
                UnaryOp::Neg => Some(builder.ins().ineg(val)),
                UnaryOp::Not => {
                    let one = builder.ins().iconst(types::I8, 1);
                    Some(builder.ins().bxor(val, one))
                }
                UnaryOp::AddrOf | UnaryOp::Deref => None,
            }
        }
        Rvalue::Binary { op, lhs, rhs } => {
            let lv = lower_scalar_operand(lhs, func, pkg, backings, builder)?;
            let rv = lower_scalar_operand(rhs, func, pkg, backings, builder)?;
            let ty = operand_ty(lhs, func, pkg);
            let unsigned = pkg.types.is_unsigned_int(ty);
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

/// Copies `size` bytes from `src` to `dst` using inline word/byte load+store
/// instructions (zero external `memcpy` dependency in JIT or AOT).
fn copy_memory(
    builder: &mut FunctionBuilder<'_>,
    dst: Value,
    src: Value,
    size: u32,
    _align: u32,
) {
    let mut offset = 0i32;
    let total = size as i32;
    let flags = default_mem_flags(builder);
    while offset + 8 <= total {
        let v = builder.ins().load(types::I64, flags, src, offset);
        builder.ins().store(flags, v, dst, offset);
        offset += 8;
    }
    while offset + 4 <= total {
        let v = builder.ins().load(types::I32, flags, src, offset);
        builder.ins().store(flags, v, dst, offset);
        offset += 4;
    }
    while offset < total {
        let v = builder.ins().load(types::I8, flags, src, offset);
        builder.ins().store(flags, v, dst, offset);
        offset += 1;
    }
}
