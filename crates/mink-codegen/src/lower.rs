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
    EnumDef, InterfaceDef, InterfaceId, LocalId, MacroIntrinsic, Storage, StructDef, TyId, TyKind,
    TypeArena, TypeLayout, enum_layout_of, layout_of,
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
        | TyKind::Ptr(_)
        | TyKind::Map(_, _)
        | TyKind::Ast => Some(types::I64),
        TyKind::F32 => Some(types::F32),
        TyKind::F64 => Some(types::F64),
        // Aggregates (including string, slice, and 16-byte interface fat pointers) are passed/returned by pointer.
        TyKind::String
        | TyKind::Slice(_)
        | TyKind::Struct(_, _)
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
    pub str_eq: ClifFuncId,
    pub str_concat: ClifFuncId,
    pub slice_alloc: ClifFuncId,
    pub slice_append: ClifFuncId,
    pub bounds_check: ClifFuncId,
    pub slice_bounds_check: ClifFuncId,
    pub map_new: ClifFuncId,
    pub map_len: ClifFuncId,
    pub map_set: ClifFuncId,
    pub map_get: ClifFuncId,
    pub map_delete: ClifFuncId,
}

pub struct VtableIds {
    pub data_ids: Vec<DataId>,
    /// `trampoline_ids[vt_idx][method_idx]` is the declared Cranelift trampoline function.
    pub trampoline_ids: Vec<Vec<ClifFuncId>>,
}

fn declare_rt_fn<M: Module>(
    module: &mut M,
    call_conv: CallConv,
    name: &str,
    params: &[Type],
    ret: Option<Type>,
    diagnostics: &mut DiagnosticBag,
) -> Option<ClifFuncId> {
    let mut sig = Signature::new(call_conv);
    for &p in params {
        sig.params.push(AbiParam::new(p));
    }
    if let Some(r) = ret {
        sig.returns.push(AbiParam::new(r));
    }
    match module.declare_function(name, Linkage::Import, &sig) {
        Ok(id) => Some(id),
        Err(err) => {
            diagnostics.push(
                Diagnostic::error(format!("failed to declare `{name}`: {err}")).with_code("E0300"),
            );
            None
        }
    }
}

pub fn declare_runtime_helpers<M: Module>(
    module: &mut M,
    diagnostics: &mut DiagnosticBag,
) -> Option<RuntimeIds> {
    let cc = module.isa().default_call_conv();
    let p = types::I64;
    Some(RuntimeIds {
        alloc: declare_rt_fn(module, cc, "mink_rt_alloc", &[p, p, p], Some(p), diagnostics)?,
        str_eq: declare_rt_fn(
            module,
            cc,
            "mink_rt_str_eq",
            &[p, p],
            Some(types::I8),
            diagnostics,
        )?,
        str_concat: declare_rt_fn(
            module,
            cc,
            "mink_rt_str_concat",
            &[p, p, p],
            None,
            diagnostics,
        )?,
        slice_alloc: declare_rt_fn(
            module,
            cc,
            "mink_rt_slice_alloc",
            &[p, p, p, p],
            None,
            diagnostics,
        )?,
        slice_append: declare_rt_fn(
            module,
            cc,
            "mink_rt_slice_append",
            &[p, p, p, p, p],
            None,
            diagnostics,
        )?,
        bounds_check: declare_rt_fn(
            module,
            cc,
            "mink_rt_bounds_check",
            &[p, p],
            None,
            diagnostics,
        )?,
        slice_bounds_check: declare_rt_fn(
            module,
            cc,
            "mink_rt_slice_bounds_check",
            &[p, p, p],
            None,
            diagnostics,
        )?,
        map_new: declare_rt_fn(
            module,
            cc,
            "mink_rt_map_new",
            &[p, p, p],
            Some(p),
            diagnostics,
        )?,
        map_len: declare_rt_fn(module, cc, "mink_rt_map_len", &[p], Some(p), diagnostics)?,
        map_set: declare_rt_fn(
            module,
            cc,
            "mink_rt_map_set",
            &[p, p, p],
            None,
            diagnostics,
        )?,
        map_get: declare_rt_fn(
            module,
            cc,
            "mink_rt_map_get",
            &[p, p, p],
            Some(types::I8),
            diagnostics,
        )?,
        map_delete: declare_rt_fn(
            module,
            cc,
            "mink_rt_map_delete",
            &[p, p],
            None,
            diagnostics,
        )?,
    })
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
                MirStmt::MapSet {
                    map,
                    key,
                    key_ty,
                    val,
                    val_ty,
                } => {
                    let map_ptr = lower_scalar_operand(
                        map,
                        func,
                        &mut lctx,
                        module,
                        rt,
                        &backings,
                        &mut builder,
                    )
                    .expect("map handle must be scalar");
                    let key_ptr = stage_operand_to_ptr(
                        key,
                        *key_ty,
                        func,
                        &mut lctx,
                        module,
                        rt,
                        &backings,
                        &mut builder,
                    );
                    let val_ptr = stage_operand_to_ptr(
                        val,
                        *val_ty,
                        func,
                        &mut lctx,
                        module,
                        rt,
                        &backings,
                        &mut builder,
                    );
                    let fref = module.declare_func_in_func(rt.map_set, builder.func);
                    builder.ins().call(fref, &[map_ptr, key_ptr, val_ptr]);
                }
                MirStmt::MapDelete { map, key, key_ty } => {
                    let map_ptr = lower_scalar_operand(
                        map,
                        func,
                        &mut lctx,
                        module,
                        rt,
                        &backings,
                        &mut builder,
                    )
                    .expect("map handle must be scalar");
                    let key_ptr = stage_operand_to_ptr(
                        key,
                        *key_ty,
                        func,
                        &mut lctx,
                        module,
                        rt,
                        &backings,
                        &mut builder,
                    );
                    let fref = module.declare_func_in_func(rt.map_delete, builder.func);
                    builder.ins().call(fref, &[map_ptr, key_ptr]);
                }
                MirStmt::MacroIntrinsicVoid { kind, args } => {
                    call_macro_intrinsic(
                        *kind,
                        args,
                        None,
                        func,
                        &mut lctx,
                        module,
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
                let cond_val = lower_scalar_operand(
                    cond,
                    func,
                    &mut lctx,
                    module,
                    rt,
                    &backings,
                    &mut builder,
                )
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
                        let src_addr = lower_aggregate_operand(
                            arg,
                            func,
                            &mut lctx,
                            module,
                            rt,
                            &backings,
                            &mut builder,
                        );
                        copy_memory(&mut builder, dst_addr, src_addr, layout.size, layout.align);
                        arg_vals.push(dst_addr);
                    } else if let Some(v) = lower_scalar_operand(
                        arg,
                        func,
                        &mut lctx,
                        module,
                        rt,
                        &backings,
                        &mut builder,
                    ) {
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

                let recv_addr = lower_aggregate_operand(
                    receiver,
                    func,
                    &mut lctx,
                    module,
                    rt,
                    &backings,
                    &mut builder,
                );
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
                        let src_addr = lower_aggregate_operand(
                            arg,
                            func,
                            &mut lctx,
                            module,
                            rt,
                            &backings,
                            &mut builder,
                        );
                        copy_memory(&mut builder, dst_addr, src_addr, layout.size, layout.align);
                        arg_vals.push(dst_addr);
                    } else if let Some(v) = lower_scalar_operand(
                        arg,
                        func,
                        &mut lctx,
                        module,
                        rt,
                        &backings,
                        &mut builder,
                    ) {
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
                        let src_addr = lower_aggregate_operand(
                            op,
                            func,
                            &mut lctx,
                            module,
                            rt,
                            &backings,
                            &mut builder,
                        );
                        copy_memory(&mut builder, dst_addr, src_addr, layout.size, layout.align);
                    }
                    builder.ins().return_(&[]);
                } else {
                    match val.as_ref().and_then(|op| {
                        lower_scalar_operand(
                            op,
                            func,
                            &mut lctx,
                            module,
                            rt,
                            &backings,
                            &mut builder,
                        )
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
            Projection::Index(_) => {
                ty = match *lctx.types.kind(ty) {
                    TyKind::Slice(elem) => elem,
                    _ => TyId::ERROR,
                };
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

#[allow(clippy::too_many_arguments)]
fn lower_place_addr<M: Module>(
    place: &Place,
    func: &MirFunction,
    lctx: &mut LowerCtx<'_>,
    module: &mut M,
    rt: &RuntimeIds,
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
            Projection::Index(idx_local) => {
                let elem_ty = match *lctx.types.kind(ty) {
                    TyKind::Slice(e) => e,
                    _ => TyId::ERROR,
                };
                let flags = default_mem_flags(builder);
                let data_ptr = builder.ins().load(types::I64, flags, addr, 0);
                let len = builder.ins().load(types::I64, flags, addr, 8);
                let idx_val = lower_scalar_operand(
                    &Operand::Place(Place::local(idx_local)),
                    func,
                    lctx,
                    module,
                    rt,
                    backings,
                    builder,
                )
                .expect("slice index must be scalar int");
                let bc_ref = module.declare_func_in_func(rt.bounds_check, builder.func);
                builder.ins().call(bc_ref, &[idx_val, len]);
                let elem_size = lctx.layout_of(elem_ty).size as i64;
                let byte_off = if elem_size == 1 {
                    idx_val
                } else {
                    builder.ins().imul_imm_s(idx_val, elem_size)
                };
                addr = builder.ins().iadd(data_ptr, byte_off);
                ty = elem_ty;
            }
        }
    }

    addr
}

#[allow(clippy::too_many_arguments)]
fn lower_scalar_operand<M: Module>(
    op: &Operand,
    func: &MirFunction,
    lctx: &mut LowerCtx<'_>,
    module: &mut M,
    rt: &RuntimeIds,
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
            let addr = lower_place_addr(place, func, lctx, module, rt, backings, builder);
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

#[allow(clippy::too_many_arguments)]
fn lower_aggregate_operand<M: Module>(
    op: &Operand,
    func: &MirFunction,
    lctx: &mut LowerCtx<'_>,
    module: &mut M,
    rt: &RuntimeIds,
    backings: &[LocalBacking],
    builder: &mut FunctionBuilder<'_>,
) -> Value {
    match op {
        Operand::Place(place) => lower_place_addr(place, func, lctx, module, rt, backings, builder),
        _ => panic!("expected aggregate place operand"),
    }
}

#[allow(clippy::too_many_arguments)]
fn stage_operand_to_ptr<M: Module>(
    op: &Operand,
    ty: TyId,
    func: &MirFunction,
    lctx: &mut LowerCtx<'_>,
    module: &mut M,
    rt: &RuntimeIds,
    backings: &[LocalBacking],
    builder: &mut FunctionBuilder<'_>,
) -> Value {
    if lctx.types.is_aggregate(ty) {
        return lower_aggregate_operand(op, func, lctx, module, rt, backings, builder);
    }
    let layout = lctx.layout_of(ty);
    let slot = create_stack_slot(builder, &layout);
    let addr = builder.ins().stack_addr(types::I64, slot, 0);
    if let Some(val) = lower_scalar_operand(op, func, lctx, module, rt, backings, builder) {
        let flags = default_mem_flags(builder);
        builder.ins().store(flags, val, addr, 0);
    }
    addr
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
        let dst_addr = lower_place_addr(dst, func, lctx, module, rt, backings, builder);
        let data_ptr = if *via_ptr {
            lower_scalar_operand(value, func, lctx, module, rt, backings, builder)
                .expect("pointer interface coercion must be a scalar pointer")
        } else {
            let layout = lctx.layout_of(*value_ty);
            let heap_ptr = emit_heap_alloc(module, rt, &layout, builder);
            if lctx.types.is_aggregate(*value_ty) {
                let src_addr =
                    lower_aggregate_operand(value, func, lctx, module, rt, backings, builder);
                copy_memory(builder, heap_ptr, src_addr, layout.size, layout.align);
            } else if let Some(val) =
                lower_scalar_operand(value, func, lctx, module, rt, backings, builder)
            {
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

    if let Rvalue::StrLit(text) = rvalue {
        let dst_addr = lower_place_addr(dst, func, lctx, module, rt, backings, builder);
        let bytes = text.as_bytes();
        let ptr_val = if bytes.is_empty() {
            builder.ins().iconst(types::I64, 0)
        } else if let Ok(data_id) = module.declare_anonymous_data(false, false) {
            let mut desc = DataDescription::new();
            desc.define(bytes.to_vec().into_boxed_slice());
            if module.define_data(data_id, &desc).is_ok() {
                let gv = module.declare_data_in_func(data_id, builder.func);
                builder.ins().symbol_value(types::I64, gv)
            } else {
                builder.ins().iconst(types::I64, 0)
            }
        } else {
            builder.ins().iconst(types::I64, 0)
        };
        let len_val = builder.ins().iconst(types::I64, bytes.len() as i64);
        let flags = default_mem_flags(builder);
        builder.ins().store(flags, ptr_val, dst_addr, 0);
        builder.ins().store(flags, len_val, dst_addr, 8);
        return;
    }

    if let Rvalue::StrConcat { lhs, rhs } = rvalue {
        let dst_addr = lower_place_addr(dst, func, lctx, module, rt, backings, builder);
        let lhs_addr = lower_aggregate_operand(lhs, func, lctx, module, rt, backings, builder);
        let rhs_addr = lower_aggregate_operand(rhs, func, lctx, module, rt, backings, builder);
        let fref = module.declare_func_in_func(rt.str_concat, builder.func);
        builder.ins().call(fref, &[lhs_addr, rhs_addr, dst_addr]);
        return;
    }

    if let Rvalue::SliceAlloc { elem_ty, cap } = rvalue {
        let dst_addr = lower_place_addr(dst, func, lctx, module, rt, backings, builder);
        let layout = lctx.layout_of(*elem_ty);
        let esize = builder.ins().iconst(types::I64, layout.size as i64);
        let ealign = builder.ins().iconst(types::I64, layout.align.max(1) as i64);
        let cap_val = lower_scalar_operand(cap, func, lctx, module, rt, backings, builder)
            .expect("slice cap must be scalar");
        let fref = module.declare_func_in_func(rt.slice_alloc, builder.func);
        builder.ins().call(fref, &[esize, ealign, cap_val, dst_addr]);
        return;
    }

    if let Rvalue::SliceAppend {
        slice,
        elem,
        elem_ty,
    } = rvalue
    {
        let dst_addr = lower_place_addr(dst, func, lctx, module, rt, backings, builder);
        let slice_addr = lower_aggregate_operand(slice, func, lctx, module, rt, backings, builder);
        let elem_ptr =
            stage_operand_to_ptr(elem, *elem_ty, func, lctx, module, rt, backings, builder);
        let layout = lctx.layout_of(*elem_ty);
        let esize = builder.ins().iconst(types::I64, layout.size as i64);
        let ealign = builder.ins().iconst(types::I64, layout.align.max(1) as i64);
        let fref = module.declare_func_in_func(rt.slice_append, builder.func);
        builder
            .ins()
            .call(fref, &[slice_addr, elem_ptr, esize, ealign, dst_addr]);
        return;
    }

    if let Rvalue::SliceSub {
        base,
        base_ty,
        low,
        high,
    } = rvalue
    {
        let dst_addr = lower_place_addr(dst, func, lctx, module, rt, backings, builder);
        let base_addr = lower_aggregate_operand(base, func, lctx, module, rt, backings, builder);
        let flags = default_mem_flags(builder);
        let ptr = builder.ins().load(types::I64, flags, base_addr, 0);
        let len = builder.ins().load(types::I64, flags, base_addr, 8);
        let lo = match low {
            Some(o) => lower_scalar_operand(o, func, lctx, module, rt, backings, builder)
                .expect("slice low bound must be scalar"),
            None => builder.ins().iconst(types::I64, 0),
        };
        let hi = match high {
            Some(o) => lower_scalar_operand(o, func, lctx, module, rt, backings, builder)
                .expect("slice high bound must be scalar"),
            None => len,
        };
        match *lctx.types.kind(*base_ty) {
            TyKind::Slice(elem_ty) => {
                let cap = builder.ins().load(types::I64, flags, base_addr, 16);
                let bc_ref = module.declare_func_in_func(rt.slice_bounds_check, builder.func);
                builder.ins().call(bc_ref, &[lo, hi, cap]);
                let esize = lctx.layout_of(elem_ty).size as i64;
                let byte_off = if esize == 1 {
                    lo
                } else {
                    builder.ins().imul_imm_s(lo, esize)
                };
                let new_ptr = builder.ins().iadd(ptr, byte_off);
                let new_len = builder.ins().isub(hi, lo);
                let new_cap = builder.ins().isub(cap, lo);
                builder.ins().store(flags, new_ptr, dst_addr, 0);
                builder.ins().store(flags, new_len, dst_addr, 8);
                builder.ins().store(flags, new_cap, dst_addr, 16);
            }
            TyKind::String => {
                let bc_ref = module.declare_func_in_func(rt.slice_bounds_check, builder.func);
                builder.ins().call(bc_ref, &[lo, hi, len]);
                let new_ptr = builder.ins().iadd(ptr, lo);
                let new_len = builder.ins().isub(hi, lo);
                builder.ins().store(flags, new_ptr, dst_addr, 0);
                builder.ins().store(flags, new_len, dst_addr, 8);
            }
            _ => {}
        }
        return;
    }

    if let Rvalue::MacroIntrinsic { kind, args } = rvalue
        && kind.return_ty() == TyId::STRING
    {
        let dst_addr = lower_place_addr(dst, func, lctx, module, rt, backings, builder);
        call_macro_intrinsic(
            *kind,
            args,
            Some(dst_addr),
            func,
            lctx,
            module,
            rt,
            backings,
            builder,
        );
        return;
    }

    if let Rvalue::MapGet {
        map,
        key,
        key_ty,
        val_ty: _,
    } = rvalue
    {
        let dst_addr = lower_place_addr(dst, func, lctx, module, rt, backings, builder);
        let el = lctx.enum_layout_of(dst_ty);
        let payload_off = el.variant_field_offsets[1][0];
        let payload_addr = if payload_off == 0 {
            dst_addr
        } else {
            builder.ins().iadd_imm_s(dst_addr, payload_off as i64)
        };
        let map_ptr = lower_scalar_operand(map, func, lctx, module, rt, backings, builder)
            .expect("map handle must be scalar");
        let key_ptr =
            stage_operand_to_ptr(key, *key_ty, func, lctx, module, rt, backings, builder);
        let fref = module.declare_func_in_func(rt.map_get, builder.func);
        let call = builder.ins().call(fref, &[map_ptr, key_ptr, payload_addr]);
        let found_i8 = builder.inst_results(call)[0];
        let tag_i32 = builder.ins().uextend(types::I32, found_i8);
        let flags = default_mem_flags(builder);
        builder.ins().store(flags, tag_i32, dst_addr, 0);
        return;
    }

    if let Rvalue::EnumInit {
        variant_idx,
        fields,
    } = rvalue
    {
        let dst_addr = lower_place_addr(dst, func, lctx, module, rt, backings, builder);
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
                let src_addr =
                    lower_aggregate_operand(op, func, lctx, module, rt, backings, builder);
                copy_memory(builder, field_addr, src_addr, fl.size, fl.align);
            } else if let Some(val) =
                lower_scalar_operand(op, func, lctx, module, rt, backings, builder)
            {
                let flags = default_mem_flags(builder);
                builder.ins().store(flags, val, field_addr, 0);
            }
        }
        return;
    }

    if let Rvalue::Aggregate(ops) = rvalue {
        let dst_addr = lower_place_addr(dst, func, lctx, module, rt, backings, builder);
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
                let src_addr =
                    lower_aggregate_operand(op, func, lctx, module, rt, backings, builder);
                copy_memory(builder, field_addr, src_addr, fl.size, fl.align);
            } else if let Some(val) =
                lower_scalar_operand(op, func, lctx, module, rt, backings, builder)
            {
                let flags = default_mem_flags(builder);
                builder.ins().store(flags, val, field_addr, 0);
            }
        }
        return;
    }

    if lctx.types.is_aggregate(dst_ty) {
        if let Rvalue::Use(op) = rvalue {
            let layout = lctx.layout_of(dst_ty);
            let dst_addr = lower_place_addr(dst, func, lctx, module, rt, backings, builder);
            let src_addr = lower_aggregate_operand(op, func, lctx, module, rt, backings, builder);
            copy_memory(builder, dst_addr, src_addr, layout.size, layout.align);
        }
        return;
    }

    let val = lower_scalar_rvalue(rvalue, func, lctx, module, rt, backings, builder);
    if let Some(v) = val {
        if dst.projections.is_empty() {
            store_scalar_to_local(dst.base, v, backings, builder);
        } else {
            let addr = lower_place_addr(dst, func, lctx, module, rt, backings, builder);
            let flags = default_mem_flags(builder);
            builder.ins().store(flags, v, addr, 0);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn lower_scalar_rvalue<M: Module>(
    rvalue: &Rvalue,
    func: &MirFunction,
    lctx: &mut LowerCtx<'_>,
    module: &mut M,
    rt: &RuntimeIds,
    backings: &[LocalBacking],
    builder: &mut FunctionBuilder<'_>,
) -> Option<Value> {
    match rvalue {
        Rvalue::Use(op) => lower_scalar_operand(op, func, lctx, module, rt, backings, builder),
        Rvalue::AddrOf(place) => Some(lower_place_addr(
            place, func, lctx, module, rt, backings, builder,
        )),
        Rvalue::EnumTag(op) => {
            let addr = lower_aggregate_operand(op, func, lctx, module, rt, backings, builder);
            let flags = default_mem_flags(builder);
            Some(builder.ins().load(types::I32, flags, addr, 0))
        }
        Rvalue::StrEq { lhs, rhs, invert } => {
            let lhs_addr = lower_aggregate_operand(lhs, func, lctx, module, rt, backings, builder);
            let rhs_addr = lower_aggregate_operand(rhs, func, lctx, module, rt, backings, builder);
            let fref = module.declare_func_in_func(rt.str_eq, builder.func);
            let call = builder.ins().call(fref, &[lhs_addr, rhs_addr]);
            let eq = builder.inst_results(call)[0];
            if *invert {
                let one = builder.ins().iconst(types::I8, 1);
                Some(builder.ins().bxor(eq, one))
            } else {
                Some(eq)
            }
        }
        Rvalue::StrIndex { base, index } => {
            let base_addr =
                lower_aggregate_operand(base, func, lctx, module, rt, backings, builder);
            let flags = default_mem_flags(builder);
            let ptr = builder.ins().load(types::I64, flags, base_addr, 0);
            let len = builder.ins().load(types::I64, flags, base_addr, 8);
            let idx = lower_scalar_operand(index, func, lctx, module, rt, backings, builder)?;
            let bc_ref = module.declare_func_in_func(rt.bounds_check, builder.func);
            builder.ins().call(bc_ref, &[idx, len]);
            let byte_addr = builder.ins().iadd(ptr, idx);
            Some(builder.ins().load(types::I8, flags, byte_addr, 0))
        }
        Rvalue::Len { target, target_ty } => {
            if matches!(lctx.types.kind(*target_ty), TyKind::Map(_, _)) {
                let map_ptr =
                    lower_scalar_operand(target, func, lctx, module, rt, backings, builder)?;
                let fref = module.declare_func_in_func(rt.map_len, builder.func);
                let call = builder.ins().call(fref, &[map_ptr]);
                Some(builder.inst_results(call)[0])
            } else {
                let addr =
                    lower_aggregate_operand(target, func, lctx, module, rt, backings, builder);
                let flags = default_mem_flags(builder);
                Some(builder.ins().load(types::I64, flags, addr, 8))
            }
        }
        Rvalue::Cap { target } => {
            let addr = lower_aggregate_operand(target, func, lctx, module, rt, backings, builder);
            let flags = default_mem_flags(builder);
            Some(builder.ins().load(types::I64, flags, addr, 16))
        }
        Rvalue::MapNew { key_ty, val_ty } => {
            let kl = lctx.layout_of(*key_ty);
            let vl = lctx.layout_of(*val_ty);
            let key_kind = if *key_ty == TyId::STRING { 1i64 } else { 0i64 };
            let ks = builder.ins().iconst(types::I64, kl.size as i64);
            let vs = builder.ins().iconst(types::I64, vl.size as i64);
            let kk = builder.ins().iconst(types::I64, key_kind);
            let fref = module.declare_func_in_func(rt.map_new, builder.func);
            let call = builder.ins().call(fref, &[ks, vs, kk]);
            Some(builder.inst_results(call)[0])
        }
        Rvalue::MacroIntrinsic { kind, args } => call_macro_intrinsic(
            *kind, args, None, func, lctx, module, rt, backings, builder,
        ),
        Rvalue::Aggregate(_)
        | Rvalue::EnumInit { .. }
        | Rvalue::MakeInterface { .. }
        | Rvalue::StrLit(_)
        | Rvalue::StrConcat { .. }
        | Rvalue::SliceAlloc { .. }
        | Rvalue::SliceAppend { .. }
        | Rvalue::SliceSub { .. }
        | Rvalue::MapGet { .. } => None,
        Rvalue::Unary { op, operand } => {
            let val = lower_scalar_operand(operand, func, lctx, module, rt, backings, builder)?;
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
            let lv = lower_scalar_operand(lhs, func, lctx, module, rt, backings, builder)?;
            let rv = lower_scalar_operand(rhs, func, lctx, module, rt, backings, builder)?;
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

#[allow(clippy::too_many_arguments)]
fn call_macro_intrinsic<M: Module>(
    kind: MacroIntrinsic,
    args: &[Operand],
    sret_dst: Option<Value>,
    func: &MirFunction,
    lctx: &mut LowerCtx<'_>,
    module: &mut M,
    rt: &RuntimeIds,
    backings: &[LocalBacking],
    builder: &mut FunctionBuilder<'_>,
) -> Option<Value> {
    let call_conv = module.isa().default_call_conv();
    let param_tys = kind.param_tys();
    let ret_ty = kind.return_ty();

    let mut sig = Signature::new(call_conv);
    let mut call_args = Vec::with_capacity(args.len() + usize::from(sret_dst.is_some()));

    for (i, arg) in args.iter().enumerate() {
        sig.params.push(AbiParam::new(types::I64));
        if param_tys[i] == TyId::STRING {
            let addr = lower_aggregate_operand(arg, func, lctx, module, rt, backings, builder);
            call_args.push(addr);
        } else {
            let val = lower_scalar_operand(arg, func, lctx, module, rt, backings, builder)
                .expect("macro intrinsic scalar argument missing");
            call_args.push(val);
        }
    }

    if let Some(out_addr) = sret_dst {
        sig.params.push(AbiParam::new(types::I64));
        call_args.push(out_addr);
    } else if ret_ty != TyId::UNIT {
        sig.returns.push(AbiParam::new(types::I64));
    }

    let fid = module
        .declare_function(kind.symbol_name(), Linkage::Import, &sig)
        .expect("failed to declare macro host intrinsic");
    let fref = module.declare_func_in_func(fid, builder.func);
    let call = builder.ins().call(fref, &call_args);
    if sret_dst.is_none() && ret_ty != TyId::UNIT {
        builder.inst_results(call).first().copied()
    } else {
        None
    }
}
