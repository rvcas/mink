use cranelift_codegen::Context;
use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::{
    AbiParam, InstBuilder, MemFlagsData, Signature, StackSlot, StackSlotData, StackSlotKind, Type,
    Value, types,
};
use cranelift_codegen::isa::CallConv;
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext, Variable};
use cranelift_module::{DataDescription, DataId, FuncId as ClifFuncId, Linkage, Module};
use mink_ast::{BinaryOp, UnaryOp};
use mink_diagnostics::{Diagnostic, DiagnosticBag};
use mink_mir::{
    MirFunction, MirPackage, MirStmt, MirVtable, Operand, Place, Projection, Rvalue, Terminator,
};
use mink_types::{
    EnumDef, InterfaceDef, InterfaceId, LocalId, Storage, StructDef, TyId, TyKind, TypeArena,
    TypeLayout, enum_layout_of, layout_of,
};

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
        // Aggregates (including 16-byte interface fat pointers) are passed/returned by pointer.
        TyKind::Struct(_, _)
        | TyKind::Tuple(_)
        | TyKind::Enum(_, _)
        | TyKind::Interface(_)
        | TyKind::Option(_)
        | TyKind::Result(_, _)
        | TyKind::Param(_, _)
        | TyKind::Assoc { .. }
        | TyKind::TypeVar(_) => None,
    }
}

pub fn build_signature(
    func: &MirFunction,
    types_arena: &TypeArena,
    call_conv: CallConv,
) -> Signature {
    let mut sig = Signature::new(call_conv);
    if types_arena.is_aggregate(func.return_ty) {
        sig.params.push(AbiParam::new(types::I64));
    }
    for &pid in &func.params {
        let pty = func.locals[pid.index()].ty;
        if types_arena.is_aggregate(pty) {
            sig.params.push(AbiParam::new(types::I64));
        } else if let Some(ty) = clif_scalar_type(pty, types_arena) {
            sig.params.push(AbiParam::new(ty));
        }
    }
    if !types_arena.is_aggregate(func.return_ty)
        && let Some(ret_ty) = clif_scalar_type(func.return_ty, types_arena)
    {
        sig.returns.push(AbiParam::new(ret_ty));
    }
    sig
}

/// Builds the uniform dynamic-dispatch signature for an object-safe interface method:
/// `(sret_ptr?, data_ptr: I64, args...) -> scalar_ret?`.
pub fn build_interface_method_signature(
    interfaces: &[InterfaceDef],
    interface: InterfaceId,
    method_idx: u32,
    types_arena: &TypeArena,
    call_conv: CallConv,
) -> Signature {
    let im = &interfaces[interface.index()].methods[method_idx as usize];
    let mut sig = Signature::new(call_conv);
    if types_arena.is_aggregate(im.return_ty) {
        sig.params.push(AbiParam::new(types::I64));
    }
    // Receiver is always passed as `data_ptr: I64`.
    sig.params.push(AbiParam::new(types::I64));
    for &(_, pty, _) in &im.params {
        if types_arena.is_aggregate(pty) {
            sig.params.push(AbiParam::new(types::I64));
        } else if let Some(ty) = clif_scalar_type(pty, types_arena) {
            sig.params.push(AbiParam::new(ty));
        }
    }
    if !types_arena.is_aggregate(im.return_ty)
        && let Some(ret_ty) = clif_scalar_type(im.return_ty, types_arena)
    {
        sig.returns.push(AbiParam::new(ret_ty));
    }
    sig
}

pub struct RuntimeIds {
    pub alloc: ClifFuncId,
}

pub struct VtableIds {
    pub data_ids: Vec<DataId>,
    /// `trampoline_ids[vt_idx][method_idx]` is the declared Cranelift trampoline function.
    pub trampoline_ids: Vec<Vec<ClifFuncId>>,
}

pub fn declare_runtime_helpers<M: Module>(
    module: &mut M,
    diagnostics: &mut DiagnosticBag,
) -> Option<RuntimeIds> {
    let call_conv = module.isa().default_call_conv();
    let mut alloc_sig = Signature::new(call_conv);
    alloc_sig.params.push(AbiParam::new(types::I64));
    alloc_sig.params.push(AbiParam::new(types::I64));
    alloc_sig.params.push(AbiParam::new(types::I64));
    alloc_sig.returns.push(AbiParam::new(types::I64));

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
        let sig = build_signature(func, &pkg.types, call_conv);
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

pub fn declare_all_vtables<M: Module>(
    pkg: &MirPackage,
    module: &mut M,
    diagnostics: &mut DiagnosticBag,
) -> Option<VtableIds> {
    let call_conv = module.isa().default_call_conv();
    let mut data_ids = Vec::with_capacity(pkg.vtables.len());
    let mut trampoline_ids = Vec::with_capacity(pkg.vtables.len());

    for vt in &pkg.vtables {
        let data_id = match module.declare_data(&vt.name, Linkage::Local, false, false) {
            Ok(id) => id,
            Err(err) => {
                diagnostics.push(
                    Diagnostic::error(format!("failed to declare vtable `{}`: {err}", vt.name))
                        .with_code("E0300"),
                );
                return None;
            }
        };
        data_ids.push(data_id);

        let mut tramps = Vec::with_capacity(vt.methods.len());
        for m_idx in 0..vt.methods.len() {
            let sig = build_interface_method_signature(
                &pkg.interfaces,
                vt.interface,
                m_idx as u32,
                &pkg.types,
                call_conv,
            );
            let tramp_name = format!("mink_tramp_{}_{m_idx}", vt.name);
            let tid = match module.declare_function(&tramp_name, Linkage::Local, &sig) {
                Ok(id) => id,
                Err(err) => {
                    diagnostics.push(
                        Diagnostic::error(format!(
                            "failed to declare vtable trampoline `{tramp_name}`: {err}"
                        ))
                        .with_code("E0300"),
                    );
                    return None;
                }
            };
            tramps.push(tid);
        }
        trampoline_ids.push(tramps);
    }

    Some(VtableIds {
        data_ids,
        trampoline_ids,
    })
}

/// Defines every vtable trampoline function and read-only vtable data object in `module`.
pub fn define_all_vtables<M: Module>(
    pkg: &mut MirPackage,
    module: &mut M,
    func_ids: &[ClifFuncId],
    vtable_ids: &VtableIds,
    ctx: &mut Context,
    fb_ctx: &mut FunctionBuilderContext,
    diagnostics: &mut DiagnosticBag,
) -> Option<()> {
    let call_conv = module.isa().default_call_conv();

    for vt_idx in 0..pkg.vtables.len() {
        let vt: MirVtable = pkg.vtables[vt_idx].clone();
        let mut desc = DataDescription::new();
        desc.define_zeroinit((vt.methods.len() * 8).max(8));

        for (m_idx, &target_mono) in vt.methods.iter().enumerate() {
            let tramp_id = vtable_ids.trampoline_ids[vt_idx][m_idx];
            ctx.clear();
            lower_vtable_trampoline(
                &vt,
                m_idx as u32,
                target_mono,
                pkg,
                module,
                func_ids,
                call_conv,
                ctx,
                fb_ctx,
            );
            if let Err(err) = module.define_function(tramp_id, ctx) {
                diagnostics.push(
                    Diagnostic::error(format!(
                        "Cranelift failed defining vtable trampoline `{}`[{m_idx}]: {err}",
                        vt.name
                    ))
                    .with_code("E0302"),
                );
                return None;
            }
            let func_ref = module.declare_func_in_data(tramp_id, &mut desc);
            desc.write_function_addr((m_idx * 8) as u32, func_ref);
        }

        if let Err(err) = module.define_data(vtable_ids.data_ids[vt_idx], &desc) {
            diagnostics.push(
                Diagnostic::error(format!("failed to define vtable `{}`: {err}", vt.name))
                    .with_code("E0302"),
            );
            return None;
        }
    }

    Some(())
}

#[allow(clippy::too_many_arguments)]
fn lower_vtable_trampoline<M: Module>(
    vt: &MirVtable,
    method_idx: u32,
    target_mono: mink_mono::MonoFuncId,
    pkg: &mut MirPackage,
    module: &mut M,
    func_ids: &[ClifFuncId],
    call_conv: CallConv,
    ctx: &mut Context,
    fb_ctx: &mut FunctionBuilderContext,
) {
    let sig = build_interface_method_signature(
        &pkg.interfaces,
        vt.interface,
        method_idx,
        &pkg.types,
        call_conv,
    );
    let ret_ty = pkg.interfaces[vt.interface.index()].methods[method_idx as usize].return_ty;
    let ret_is_agg = pkg.types.is_aggregate(ret_ty);

    let target_fn = &pkg.functions[target_mono.index()];
    let target_recv_ty = target_fn.locals[target_fn.params[0].index()].ty;
    let target_takes_ptr = pkg.types.is_ptr(target_recv_ty);
    let concrete_is_agg = pkg.types.is_aggregate(vt.concrete_ty);
    let concrete_scalar = clif_scalar_type(vt.concrete_ty, &pkg.types);
    let concrete_layout = if !target_takes_ptr && concrete_is_agg {
        Some(layout_of(
            vt.concrete_ty,
            &mut pkg.types,
            &pkg.structs,
            &pkg.enums,
        ))
    } else {
        None
    };

    ctx.func.signature = sig;
    let mut builder = FunctionBuilder::new(&mut ctx.func, fb_ctx);
    let entry = builder.create_block();
    builder.append_block_params_for_function_params(entry);
    builder.switch_to_block(entry);
    builder.seal_block(entry);

    let incoming: Vec<Value> = builder.block_params(entry).to_vec();
    let mut cursor = 0usize;
    let mut call_args = Vec::with_capacity(incoming.len());

    if ret_is_agg {
        call_args.push(incoming[cursor]);
        cursor += 1;
    }

    let data_ptr = incoming[cursor];
    cursor += 1;

    // Adapt `data_ptr` to the concrete method's receiver ABI (`*self` vs aggregate `self` vs scalar `self`).
    if target_takes_ptr {
        call_args.push(data_ptr);
    } else if let Some(layout) = concrete_layout {
        let slot = create_stack_slot(&mut builder, &layout);
        let dst_addr = builder.ins().stack_addr(types::I64, slot, 0);
        copy_memory(&mut builder, dst_addr, data_ptr, layout.size, layout.align);
        call_args.push(dst_addr);
    } else if let Some(scalar_ty) = concrete_scalar {
        let flags = default_mem_flags(&mut builder);
        let val = builder.ins().load(scalar_ty, flags, data_ptr, 0);
        call_args.push(val);
    }

    // Forward all remaining method parameters verbatim.
    call_args.extend_from_slice(&incoming[cursor..]);

    let target_ref = module.declare_func_in_func(func_ids[target_mono.index()], builder.func);
    let call = builder.ins().call(target_ref, &call_args);
    if !ret_is_agg && let Some(&res) = builder.inst_results(call).first() {
        builder.ins().return_(&[res]);
    } else {
        builder.ins().return_(&[]);
    }

    builder.finalize(module.target_config());
}

#[derive(Clone, Copy)]
enum LocalBacking {
    None,
    Reg(Variable),
    Stack(StackSlot),
    Heap(Variable),
    ParamPtr(Variable),
}

struct LowerCtx<'a> {
    types: &'a mut TypeArena,
    structs: &'a [StructDef],
    enums: &'a [EnumDef],
    interfaces: &'a [InterfaceDef],
    functions: &'a [MirFunction],
}

impl<'a> LowerCtx<'a> {
    fn layout_of(&mut self, ty: TyId) -> TypeLayout {
        layout_of(ty, self.types, self.structs, self.enums)
    }

    fn enum_layout_of(&mut self, ty: TyId) -> mink_types::EnumLayout {
        enum_layout_of(ty, self.types, self.structs, self.enums)
    }
}

/// Lowers a single [`MirFunction`] (at `func_idx`) into Cranelift IR inside `ctx.func`.
/// Shared verbatim by AOT object emission, CLIF snapshots, and in-process JIT.
#[allow(clippy::too_many_arguments)]
pub fn lower_function<M: Module>(
    func_idx: usize,
    pkg: &mut MirPackage,
    module: &mut M,
    func_ids: &[ClifFuncId],
    vtable_ids: &VtableIds,
    rt: &RuntimeIds,
    ctx: &mut Context,
    fb_ctx: &mut FunctionBuilderContext,
) {
    let MirPackage {
        types,
        structs,
        enums,
        interfaces,
        functions,
        ..
    } = pkg;
    let func = &functions[func_idx];
    let mut lctx = LowerCtx {
        types,
        structs,
        enums,
        interfaces,
        functions,
    };

    let call_conv = module.isa().default_call_conv();
    ctx.func.signature = build_signature(func, lctx.types, call_conv);

    let mut builder = FunctionBuilder::new(&mut ctx.func, fb_ctx);

    let clif_blocks: Vec<_> = (0..func.blocks.len())
        .map(|_| builder.create_block())
        .collect();

    builder.append_block_params_for_function_params(clif_blocks[0]);
    builder.switch_to_block(clif_blocks[0]);

    let entry_params: Vec<Value> = builder.block_params(clif_blocks[0]).to_vec();
    let mut param_cursor = 0usize;

    let sret_var = if lctx.types.is_aggregate(func.return_ty) {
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
        let is_agg = lctx.types.is_aggregate(local.ty);
        let layout = lctx.layout_of(local.ty);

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
            Storage::Register => match clif_scalar_type(local.ty, lctx.types) {
                Some(ty) => LocalBacking::Reg(builder.declare_var(ty)),
                None => LocalBacking::None,
            },
        };
        backings.push(backing);
    }

    for &pid in &func.params {
        let local = &func.locals[pid.index()];
        let is_agg = lctx.types.is_aggregate(local.ty);
        if !is_agg && clif_scalar_type(local.ty, lctx.types).is_none() {
            continue;
        }
        let incoming = entry_params[param_cursor];
        param_cursor += 1;

        match backings[pid.index()] {
            LocalBacking::Reg(var) | LocalBacking::ParamPtr(var) => {
                builder.def_var(var, incoming);
            }
            LocalBacking::Stack(slot) => {
                builder.ins().stack_store(types::I64, incoming, slot, 0);
            }
            LocalBacking::Heap(var) => {
                let layout = lctx.layout_of(local.ty);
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
                    lower_assign(
                        dst,
                        rvalue,
                        func,
                        &mut lctx,
                        module,
                        vtable_ids,
                        rt,
                        &backings,
                        &mut builder,
                    );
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
                let cond_val =
                    lower_scalar_operand(cond, func, &mut lctx, &backings, &mut builder)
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
                let callee_fn = &lctx.functions[callee.index()];
                let callee_ret_ty = callee_fn.return_ty;
                let callee_param_tys: Vec<TyId> = callee_fn
                    .params
                    .iter()
                    .map(|p| callee_fn.locals[p.index()].ty)
                    .collect();
                let callee_ref =
                    module.declare_func_in_func(func_ids[callee.index()], builder.func);
                let mut arg_vals = Vec::new();

                if lctx.types.is_aggregate(callee_ret_ty) {
                    let sret_addr = if let Some(dst_local) = dst {
                        lower_local_addr(*dst_local, &backings, &mut builder)
                    } else {
                        let layout = lctx.layout_of(callee_ret_ty);
                        let scratch = create_stack_slot(&mut builder, &layout);
                        builder.ins().stack_addr(types::I64, scratch, 0)
                    };
                    arg_vals.push(sret_addr);
                }

                for (i, arg) in args.iter().enumerate() {
                    let param_ty = callee_param_tys[i];
                    if lctx.types.is_aggregate(param_ty) {
                        let layout = lctx.layout_of(param_ty);
                        let slot = create_stack_slot(&mut builder, &layout);
                        let dst_addr = builder.ins().stack_addr(types::I64, slot, 0);
                        let src_addr =
                            lower_aggregate_operand(arg, func, &mut lctx, &backings, &mut builder);
                        copy_memory(&mut builder, dst_addr, src_addr, layout.size, layout.align);
                        arg_vals.push(dst_addr);
                    } else if let Some(v) =
                        lower_scalar_operand(arg, func, &mut lctx, &backings, &mut builder)
                    {
                        arg_vals.push(v);
                    }
                }

                let call = builder.ins().call(callee_ref, &arg_vals);
                if !lctx.types.is_aggregate(callee_ret_ty)
                    && let Some(dst_local) = dst
                    && let Some(&res) = builder.inst_results(call).first()
                {
                    store_scalar_to_local(*dst_local, res, &backings, &mut builder);
                }
                builder.ins().jump(clif_blocks[next.index()], &[]);
            }
            Terminator::VtableCall {
                receiver,
                interface,
                method_idx,
                args,
                dst,
                next,
            } => {
                let im = &lctx.interfaces[interface.index()].methods[*method_idx as usize];
                let ret_ty = im.return_ty;
                let param_tys: Vec<TyId> = im.params.iter().map(|&(_, ty, _)| ty).collect();

                let recv_addr =
                    lower_aggregate_operand(receiver, func, &mut lctx, &backings, &mut builder);
                let flags = default_mem_flags(&mut builder);
                let data_ptr = builder.ins().load(types::I64, flags, recv_addr, 0);
                let vtable_ptr = builder.ins().load(types::I64, flags, recv_addr, 8);
                let fn_ptr = builder
                    .ins()
                    .load(types::I64, flags, vtable_ptr, (*method_idx as i32) * 8);

                let sig = build_interface_method_signature(
                    lctx.interfaces,
                    *interface,
                    *method_idx,
                    lctx.types,
                    call_conv,
                );
                let sig_ref = builder.import_signature(sig);

                let mut arg_vals = Vec::new();
                if lctx.types.is_aggregate(ret_ty) {
                    let sret_addr = if let Some(dst_local) = dst {
                        lower_local_addr(*dst_local, &backings, &mut builder)
                    } else {
                        let layout = lctx.layout_of(ret_ty);
                        let scratch = create_stack_slot(&mut builder, &layout);
                        builder.ins().stack_addr(types::I64, scratch, 0)
                    };
                    arg_vals.push(sret_addr);
                }
                arg_vals.push(data_ptr);

                for (i, arg) in args.iter().enumerate() {
                    let param_ty = param_tys[i];
                    if lctx.types.is_aggregate(param_ty) {
                        let layout = lctx.layout_of(param_ty);
                        let slot = create_stack_slot(&mut builder, &layout);
                        let dst_addr = builder.ins().stack_addr(types::I64, slot, 0);
                        let src_addr =
                            lower_aggregate_operand(arg, func, &mut lctx, &backings, &mut builder);
                        copy_memory(&mut builder, dst_addr, src_addr, layout.size, layout.align);
                        arg_vals.push(dst_addr);
                    } else if let Some(v) =
                        lower_scalar_operand(arg, func, &mut lctx, &backings, &mut builder)
                    {
                        arg_vals.push(v);
                    }
                }

                let call = builder.ins().call_indirect(sig_ref, fn_ptr, &arg_vals);
                if !lctx.types.is_aggregate(ret_ty)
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
                        let layout = lctx.layout_of(func.return_ty);
                        let dst_addr = builder.use_var(sret);
                        let src_addr =
                            lower_aggregate_operand(op, func, &mut lctx, &backings, &mut builder);
                        copy_memory(&mut builder, dst_addr, src_addr, layout.size, layout.align);
                    }
                    builder.ins().return_(&[]);
                } else {
                    match val.as_ref().and_then(|op| {
                        lower_scalar_operand(op, func, &mut lctx, &backings, &mut builder)
                    }) {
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

fn place_ty(place: &Place, func: &MirFunction, lctx: &mut LowerCtx<'_>) -> TyId {
    let mut ty = func.locals[place.base.index()].ty;
    for proj in &place.projections {
        match *proj {
            Projection::Deref => {
                ty = lctx.types.pointee(ty).unwrap_or(TyId::ERROR);
            }
            Projection::Field(idx) => {
                ty = match lctx.types.kind(ty).clone() {
                    TyKind::Struct(_, _) => lctx
                        .types
                        .struct_field_types(ty, lctx.structs)
                        .and_then(|f| f.get(idx as usize).copied())
                        .unwrap_or(TyId::ERROR),
                    TyKind::Tuple(elems) => elems[idx as usize],
                    _ => TyId::ERROR,
                };
            }
            Projection::VariantField {
                variant_idx,
                field_idx,
            } => {
                ty = lctx
                    .types
                    .variant_payloads(ty, lctx.enums)
                    .and_then(|v| v.get(variant_idx as usize)?.get(field_idx as usize).copied())
                    .unwrap_or(TyId::ERROR);
            }
        }
    }
    ty
}

fn operand_ty(op: &Operand, func: &MirFunction, lctx: &mut LowerCtx<'_>) -> TyId {
    match op {
        Operand::Place(place) => place_ty(place, func, lctx),
        Operand::ConstInt(_, ty) => *ty,
        Operand::ConstBool(_) => TyId::BOOL,
    }
}

fn lower_local_addr(
    id: LocalId,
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
    id: LocalId,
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

fn lower_place_addr(
    place: &Place,
    func: &MirFunction,
    lctx: &mut LowerCtx<'_>,
    backings: &[LocalBacking],
    builder: &mut FunctionBuilder<'_>,
) -> Value {
    let mut ty = func.locals[place.base.index()].ty;
    let mut iter = place.projections.iter().peekable();

    let mut addr = match backings[place.base.index()] {
        LocalBacking::Reg(var) => {
            assert!(
                matches!(iter.next(), Some(Projection::Deref)),
                "cannot take address of register local %{} without deref",
                place.base.0
            );
            ty = lctx.types.pointee(ty).expect("deref on non-pointer");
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
                ty = lctx.types.pointee(ty).expect("deref on non-pointer");
            }
            Projection::Field(idx) => {
                let layout = lctx.layout_of(ty);
                let offset = layout.field_offsets[idx as usize];
                if offset != 0 {
                    addr = builder.ins().iadd_imm_s(addr, offset as i64);
                }
                ty = match lctx.types.kind(ty).clone() {
                    TyKind::Struct(_, _) => lctx
                        .types
                        .struct_field_types(ty, lctx.structs)
                        .and_then(|f| f.get(idx as usize).copied())
                        .unwrap_or(TyId::ERROR),
                    TyKind::Tuple(elems) => elems[idx as usize],
                    _ => TyId::ERROR,
                };
            }
            Projection::VariantField {
                variant_idx,
                field_idx,
            } => {
                let el = lctx.enum_layout_of(ty);
                let offset = el.variant_field_offsets[variant_idx as usize][field_idx as usize];
                if offset != 0 {
                    addr = builder.ins().iadd_imm_s(addr, offset as i64);
                }
                ty = lctx
                    .types
                    .variant_payloads(ty, lctx.enums)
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
    lctx: &mut LowerCtx<'_>,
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
            let ty = place_ty(place, func, lctx);
            let cty = clif_scalar_type(ty, lctx.types)?;
            let addr = lower_place_addr(place, func, lctx, backings, builder);
            let flags = default_mem_flags(builder);
            Some(builder.ins().load(cty, flags, addr, 0))
        }
        Operand::ConstInt(v, ty) => {
            let cty = clif_scalar_type(*ty, lctx.types)?;
            Some(builder.ins().iconst(cty, *v))
        }
        Operand::ConstBool(v) => Some(builder.ins().iconst(types::I8, i64::from(*v))),
    }
}

fn lower_aggregate_operand(
    op: &Operand,
    func: &MirFunction,
    lctx: &mut LowerCtx<'_>,
    backings: &[LocalBacking],
    builder: &mut FunctionBuilder<'_>,
) -> Value {
    match op {
        Operand::Place(place) => lower_place_addr(place, func, lctx, backings, builder),
        _ => panic!("expected aggregate place operand"),
    }
}

#[allow(clippy::too_many_arguments)]
fn lower_assign<M: Module>(
    dst: &Place,
    rvalue: &Rvalue,
    func: &MirFunction,
    lctx: &mut LowerCtx<'_>,
    module: &mut M,
    vtable_ids: &VtableIds,
    rt: &RuntimeIds,
    backings: &[LocalBacking],
    builder: &mut FunctionBuilder<'_>,
) {
    let dst_ty = place_ty(dst, func, lctx);

    if let Rvalue::MakeInterface {
        vtable,
        value,
        value_ty,
        via_ptr,
    } = rvalue
    {
        let dst_addr = lower_place_addr(dst, func, lctx, backings, builder);
        let data_ptr = if *via_ptr {
            lower_scalar_operand(value, func, lctx, backings, builder)
                .expect("pointer interface coercion must be a scalar pointer")
        } else {
            let layout = lctx.layout_of(*value_ty);
            let heap_ptr = emit_heap_alloc(module, rt, &layout, builder);
            if lctx.types.is_aggregate(*value_ty) {
                let src_addr = lower_aggregate_operand(value, func, lctx, backings, builder);
                copy_memory(builder, heap_ptr, src_addr, layout.size, layout.align);
            } else if let Some(val) = lower_scalar_operand(value, func, lctx, backings, builder) {
                let flags = default_mem_flags(builder);
                builder.ins().store(flags, val, heap_ptr, 0);
            }
            heap_ptr
        };
        let gv = module.declare_data_in_func(vtable_ids.data_ids[vtable.index()], builder.func);
        let vtable_ptr = builder.ins().symbol_value(types::I64, gv);
        let flags = default_mem_flags(builder);
        builder.ins().store(flags, data_ptr, dst_addr, 0);
        builder.ins().store(flags, vtable_ptr, dst_addr, 8);
        return;
    }

    if let Rvalue::EnumInit {
        variant_idx,
        fields,
    } = rvalue
    {
        let dst_addr = lower_place_addr(dst, func, lctx, backings, builder);
        let el = lctx.enum_layout_of(dst_ty);
        let tag_val = builder.ins().iconst(types::I32, i64::from(*variant_idx));
        let flags = default_mem_flags(builder);
        builder.ins().store(flags, tag_val, dst_addr, 0);

        let field_tys = lctx
            .types
            .variant_payloads(dst_ty, lctx.enums)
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
            if lctx.types.is_aggregate(fty) {
                let fl = lctx.layout_of(fty);
                let src_addr = lower_aggregate_operand(op, func, lctx, backings, builder);
                copy_memory(builder, field_addr, src_addr, fl.size, fl.align);
            } else if let Some(val) = lower_scalar_operand(op, func, lctx, backings, builder) {
                let flags = default_mem_flags(builder);
                builder.ins().store(flags, val, field_addr, 0);
            }
        }
        return;
    }

    if let Rvalue::Aggregate(ops) = rvalue {
        let dst_addr = lower_place_addr(dst, func, lctx, backings, builder);
        let layout = lctx.layout_of(dst_ty);
        let field_tys: Vec<TyId> = match lctx.types.kind(dst_ty).clone() {
            TyKind::Struct(_, _) => lctx
                .types
                .struct_field_types(dst_ty, lctx.structs)
                .unwrap_or_default(),
            TyKind::Tuple(elems) => elems,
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
            if lctx.types.is_aggregate(fty) {
                let fl = lctx.layout_of(fty);
                let src_addr = lower_aggregate_operand(op, func, lctx, backings, builder);
                copy_memory(builder, field_addr, src_addr, fl.size, fl.align);
            } else if let Some(val) = lower_scalar_operand(op, func, lctx, backings, builder) {
                let flags = default_mem_flags(builder);
                builder.ins().store(flags, val, field_addr, 0);
            }
        }
        return;
    }

    if lctx.types.is_aggregate(dst_ty) {
        if let Rvalue::Use(op) = rvalue {
            let layout = lctx.layout_of(dst_ty);
            let dst_addr = lower_place_addr(dst, func, lctx, backings, builder);
            let src_addr = lower_aggregate_operand(op, func, lctx, backings, builder);
            copy_memory(builder, dst_addr, src_addr, layout.size, layout.align);
        }
        return;
    }

    let val = lower_scalar_rvalue(rvalue, func, lctx, backings, builder);
    if let Some(v) = val {
        if dst.projections.is_empty() {
            store_scalar_to_local(dst.base, v, backings, builder);
        } else {
            let addr = lower_place_addr(dst, func, lctx, backings, builder);
            let flags = default_mem_flags(builder);
            builder.ins().store(flags, v, addr, 0);
        }
    }
}

fn lower_scalar_rvalue(
    rvalue: &Rvalue,
    func: &MirFunction,
    lctx: &mut LowerCtx<'_>,
    backings: &[LocalBacking],
    builder: &mut FunctionBuilder<'_>,
) -> Option<Value> {
    match rvalue {
        Rvalue::Use(op) => lower_scalar_operand(op, func, lctx, backings, builder),
        Rvalue::AddrOf(place) => Some(lower_place_addr(place, func, lctx, backings, builder)),
        Rvalue::EnumTag(op) => {
            let addr = lower_aggregate_operand(op, func, lctx, backings, builder);
            let flags = default_mem_flags(builder);
            Some(builder.ins().load(types::I32, flags, addr, 0))
        }
        Rvalue::Aggregate(_) | Rvalue::EnumInit { .. } | Rvalue::MakeInterface { .. } => None,
        Rvalue::Unary { op, operand } => {
            let val = lower_scalar_operand(operand, func, lctx, backings, builder)?;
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
            let lv = lower_scalar_operand(lhs, func, lctx, backings, builder)?;
            let rv = lower_scalar_operand(rhs, func, lctx, backings, builder)?;
            let ty = operand_ty(lhs, func, lctx);
            let unsigned = lctx.types.is_unsigned_int(ty);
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
