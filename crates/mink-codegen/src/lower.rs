use std::collections::HashMap;

use cranelift_codegen::Context;
use cranelift_codegen::ir::condcodes::{FloatCC, IntCC};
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
    GoTarget, MirFunction, MirPackage, MirSelectCase, MirStmt, MirVtable, Operand, Place,
    Projection, Rvalue, Terminator,
};
use mink_types::{
    EnumDef, InterfaceDef, InterfaceId, LocalId, MacroIntrinsic, StdIntrinsic, Storage, StructDef,
    TyId, TyKind, TypeArena, TypeLayout, enum_layout_of, layout_of,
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
        | TyKind::Chan(_)
        | TyKind::Ast => Some(types::I64),
        TyKind::F32 => Some(types::F32),
        TyKind::F64 | TyKind::FloatVar(_) => Some(types::F64),
        // Aggregates (including string, slice, 16-byte interface fat pointers, and 16-byte fn fat pointers)
        // are passed/returned by pointer.
        TyKind::String
        | TyKind::Slice(_)
        | TyKind::Struct(_, _)
        | TyKind::Tuple(_)
        | TyKind::Enum(_, _)
        | TyKind::Interface(_)
        | TyKind::Option(_)
        | TyKind::Result(_, _)
        | TyKind::Func { .. }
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
    if func.is_closure {
        sig.params.push(AbiParam::new(types::I64));
    }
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

/// Builds the uniform closure/function-value indirect call signature:
/// `(env_ptr: I64, sret_ptr?, params...) -> scalar_ret?`.
pub fn build_closure_signature(
    param_tys: &[TyId],
    ret_ty: TyId,
    types_arena: &TypeArena,
    call_conv: CallConv,
) -> Signature {
    let mut sig = Signature::new(call_conv);
    sig.params.push(AbiParam::new(types::I64)); // env_ptr
    if types_arena.is_aggregate(ret_ty) {
        sig.params.push(AbiParam::new(types::I64));
    }
    for &pty in param_tys {
        if types_arena.is_aggregate(pty) {
            sig.params.push(AbiParam::new(types::I64));
        } else if let Some(ty) = clif_scalar_type(pty, types_arena) {
            sig.params.push(AbiParam::new(ty));
        }
    }
    if !types_arena.is_aggregate(ret_ty)
        && let Some(rt) = clif_scalar_type(ret_ty, types_arena)
    {
        sig.returns.push(AbiParam::new(rt));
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
    pub gc_push_frame: ClifFuncId,
    pub gc_pop_frame: ClifFuncId,
    pub gc_safepoint: ClifFuncId,
    pub gc_collect: ClifFuncId,
    pub write_barrier: ClifFuncId,
    pub write_barrier_range: ClifFuncId,
    pub panic_enter: ClifFuncId,
    pub panic_leave: ClifFuncId,
    pub panic_raise: ClifFuncId,
    pub panic_recover: ClifFuncId,
    pub panic_rethrow: ClifFuncId,
    pub go_spawn: ClifFuncId,
    pub chan_new: ClifFuncId,
    pub chan_len: ClifFuncId,
    pub chan_cap: ClifFuncId,
    pub chan_send: ClifFuncId,
    pub chan_recv: ClifFuncId,
    pub chan_close: ClifFuncId,
    pub select: ClifFuncId,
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

/// Wrapper thunks adapting top-level functions (no `env_ptr`) to the uniform closure ABI
/// `(env_ptr: I64, [sret,] args...) -> ret` when referenced as first-class `fn(...)` values.
pub struct FnWrapperIds {
    pub by_func: HashMap<mink_mono::MonoFuncId, ClifFuncId>,
    pub list: Vec<(mink_mono::MonoFuncId, ClifFuncId)>,
}

#[derive(Clone)]
pub enum GoThunkKind {
    Direct(mink_mono::MonoFuncId),
    Dynamic {
        interface: InterfaceId,
        method_idx: u32,
    },
    Indirect {
        param_tys: Vec<TyId>,
        ret_ty: TyId,
    },
}

#[derive(Clone)]
pub struct GoThunkSpec {
    pub func_id: ClifFuncId,
    pub kind: GoThunkKind,
    pub arg_tys: Vec<TyId>,
    pub pack_layout: TypeLayout,
}

pub struct GoThunkIds {
    /// Keyed by `(func_idx, bb_idx, stmt_idx)` inside `MirPackage`.
    pub by_site: HashMap<(usize, usize, usize), usize>,
    pub specs: Vec<GoThunkSpec>,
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
        alloc: declare_rt_fn(
            module,
            cc,
            "mink_rt_alloc",
            &[p, p, p],
            Some(p),
            diagnostics,
        )?,
        gc_push_frame: declare_rt_fn(module, cc, "mink_rt_gc_push_frame", &[p], None, diagnostics)?,
        gc_pop_frame: declare_rt_fn(module, cc, "mink_rt_gc_pop_frame", &[], None, diagnostics)?,
        gc_safepoint: declare_rt_fn(module, cc, "mink_rt_gc_safepoint", &[], None, diagnostics)?,
        gc_collect: declare_rt_fn(module, cc, "mink_rt_gc_collect", &[], None, diagnostics)?,
        write_barrier: declare_rt_fn(
            module,
            cc,
            "mink_rt_write_barrier",
            &[p, p],
            None,
            diagnostics,
        )?,
        write_barrier_range: declare_rt_fn(
            module,
            cc,
            "mink_rt_write_barrier_range",
            &[p, p, p, p],
            None,
            diagnostics,
        )?,
        panic_enter: declare_rt_fn(
            module,
            cc,
            "mink_rt_panic_enter",
            &[p],
            Some(p),
            diagnostics,
        )?,
        panic_leave: declare_rt_fn(module, cc, "mink_rt_panic_leave", &[], None, diagnostics)?,
        panic_raise: declare_rt_fn(
            module,
            cc,
            "mink_rt_panic_raise",
            &[p, p],
            None,
            diagnostics,
        )?,
        panic_recover: declare_rt_fn(
            module,
            cc,
            "mink_rt_panic_recover",
            &[p],
            Some(types::I8),
            diagnostics,
        )?,
        panic_rethrow: declare_rt_fn(module, cc, "mink_rt_panic_rethrow", &[], None, diagnostics)?,
        go_spawn: declare_rt_fn(module, cc, "mink_rt_go_spawn", &[p, p], None, diagnostics)?,
        chan_new: declare_rt_fn(
            module,
            cc,
            "mink_rt_chan_new",
            &[p, p, p],
            Some(p),
            diagnostics,
        )?,
        chan_len: declare_rt_fn(module, cc, "mink_rt_chan_len", &[p], Some(p), diagnostics)?,
        chan_cap: declare_rt_fn(module, cc, "mink_rt_chan_cap", &[p], Some(p), diagnostics)?,
        chan_send: declare_rt_fn(module, cc, "mink_rt_chan_send", &[p, p], None, diagnostics)?,
        chan_recv: declare_rt_fn(
            module,
            cc,
            "mink_rt_chan_recv",
            &[p, p],
            Some(types::I8),
            diagnostics,
        )?,
        chan_close: declare_rt_fn(module, cc, "mink_rt_chan_close", &[p], None, diagnostics)?,
        select: declare_rt_fn(
            module,
            cc,
            "mink_rt_select",
            &[p, p, types::I8],
            Some(p),
            diagnostics,
        )?,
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
            &[p, p, p, p, p],
            None,
            diagnostics,
        )?,
        slice_append: declare_rt_fn(
            module,
            cc,
            "mink_rt_slice_append",
            &[p, p, p, p, p, p],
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
            &[p, p, p, p],
            Some(p),
            diagnostics,
        )?,
        map_len: declare_rt_fn(module, cc, "mink_rt_map_len", &[p], Some(p), diagnostics)?,
        map_set: declare_rt_fn(module, cc, "mink_rt_map_set", &[p, p, p], None, diagnostics)?,
        map_get: declare_rt_fn(
            module,
            cc,
            "mink_rt_map_get",
            &[p, p, p],
            Some(types::I8),
            diagnostics,
        )?,
        map_delete: declare_rt_fn(module, cc, "mink_rt_map_delete", &[p, p], None, diagnostics)?,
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
        desc.set_align(8);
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

fn compute_pack_layout(
    arg_tys: &[TyId],
    types_arena: &mut TypeArena,
    structs: &[StructDef],
    enums: &[EnumDef],
) -> TypeLayout {
    let mut size = 0u32;
    let mut align = 1u32;
    let mut field_offsets = Vec::with_capacity(arg_tys.len());
    let mut ptr_bitmap = 0u64;
    for &ty in arg_tys {
        let fl = layout_of(ty, types_arena, structs, enums);
        let fa = fl.align.max(1);
        align = align.max(fa);
        let off = (size + fa - 1) & !(fa - 1);
        field_offsets.push(off);
        if fl.ptr_bitmap != 0 {
            let word_shift = off / 8;
            if word_shift < 64 {
                ptr_bitmap |= fl.ptr_bitmap << word_shift;
            }
        }
        size = off + fl.size;
    }
    if align > 1 {
        size = (size + align - 1) & !(align - 1);
    }
    TypeLayout {
        size,
        align,
        field_offsets,
        ptr_bitmap,
    }
}

pub fn declare_all_fn_wrappers<M: Module>(
    pkg: &MirPackage,
    module: &mut M,
    diagnostics: &mut DiagnosticBag,
) -> Option<FnWrapperIds> {
    let call_conv = module.isa().default_call_conv();
    let mut by_func = HashMap::new();
    let mut list = Vec::new();

    for func in &pkg.functions {
        for bb in &func.blocks {
            for stmt in &bb.stmts {
                if let MirStmt::Assign {
                    rvalue: Rvalue::MakeFnValue { func: target },
                    ..
                } = stmt
                    && !by_func.contains_key(target)
                {
                    let target_fn = &pkg.functions[target.index()];
                    let param_tys: Vec<TyId> = target_fn
                        .params
                        .iter()
                        .map(|&p| target_fn.locals[p.index()].ty)
                        .collect();
                    let sig = build_closure_signature(
                        &param_tys,
                        target_fn.return_ty,
                        &pkg.types,
                        call_conv,
                    );
                    let name = format!("mink_fn_wrap_{}", target.0);
                    let fid = match module.declare_function(&name, Linkage::Local, &sig) {
                        Ok(id) => id,
                        Err(err) => {
                            diagnostics.push(
                                Diagnostic::error(format!(
                                    "failed to declare fn value wrapper `{name}`: {err}"
                                ))
                                .with_code("E0300"),
                            );
                            return None;
                        }
                    };
                    by_func.insert(*target, fid);
                    list.push((*target, fid));
                }
            }
        }
    }

    Some(FnWrapperIds { by_func, list })
}

#[allow(clippy::too_many_arguments)]
pub fn define_all_fn_wrappers<M: Module>(
    pkg: &MirPackage,
    module: &mut M,
    func_ids: &[ClifFuncId],
    fn_wrappers: &FnWrapperIds,
    ctx: &mut Context,
    fb_ctx: &mut FunctionBuilderContext,
    diagnostics: &mut DiagnosticBag,
) -> Option<()> {
    let call_conv = module.isa().default_call_conv();
    for &(target, wrap_id) in &fn_wrappers.list {
        let target_fn = &pkg.functions[target.index()];
        let param_tys: Vec<TyId> = target_fn
            .params
            .iter()
            .map(|&p| target_fn.locals[p.index()].ty)
            .collect();
        let ret_is_agg = pkg.types.is_aggregate(target_fn.return_ty);
        let sig = build_closure_signature(&param_tys, target_fn.return_ty, &pkg.types, call_conv);

        ctx.clear();
        ctx.func.signature = sig;
        let mut builder = FunctionBuilder::new(&mut ctx.func, fb_ctx);
        let entry = builder.create_block();
        builder.append_block_params_for_function_params(entry);
        builder.switch_to_block(entry);
        builder.seal_block(entry);

        let incoming: Vec<Value> = builder.block_params(entry).to_vec();
        // Skip incoming[0] (`env_ptr`); forward `sret` (if any) and all user params.
        let target_ref = module.declare_func_in_func(func_ids[target.index()], builder.func);
        let call = builder.ins().call(target_ref, &incoming[1..]);
        if !ret_is_agg && let Some(&res) = builder.inst_results(call).first() {
            builder.ins().return_(&[res]);
        } else {
            builder.ins().return_(&[]);
        }
        builder.finalize(module.target_config());

        if let Err(err) = module.define_function(wrap_id, ctx) {
            diagnostics.push(
                Diagnostic::error(format!(
                    "failed to define fn value wrapper for `{}`: {err}",
                    target_fn.name
                ))
                .with_code("E0305"),
            );
            return None;
        }
    }
    Some(())
}

pub fn declare_all_go_thunks<M: Module>(
    pkg: &mut MirPackage,
    module: &mut M,
    diagnostics: &mut DiagnosticBag,
) -> Option<GoThunkIds> {
    let call_conv = module.isa().default_call_conv();
    let mut by_site = HashMap::new();
    let mut specs = Vec::new();
    let mut thunk_counter = 0usize;

    for func_idx in 0..pkg.functions.len() {
        let bb_count = pkg.functions[func_idx].blocks.len();
        for bb_idx in 0..bb_count {
            let stmt_count = pkg.functions[func_idx].blocks[bb_idx].stmts.len();
            for stmt_idx in 0..stmt_count {
                let go_info = match &pkg.functions[func_idx].blocks[bb_idx].stmts[stmt_idx] {
                    MirStmt::GoSpawn {
                        target, arg_tys, ..
                    } => {
                        let (kind, mut full_tys) = match target {
                            GoTarget::Direct(callee) => (GoThunkKind::Direct(*callee), Vec::new()),
                            GoTarget::Dynamic {
                                interface,
                                method_idx,
                                ..
                            } => {
                                let iface_ty = pkg.types.interface_ty(*interface);
                                (
                                    GoThunkKind::Dynamic {
                                        interface: *interface,
                                        method_idx: *method_idx,
                                    },
                                    vec![iface_ty],
                                )
                            }
                            GoTarget::Indirect { ret_ty, .. } => {
                                let fn_ty = pkg.types.func_ty(arg_tys.clone(), *ret_ty);
                                (
                                    GoThunkKind::Indirect {
                                        param_tys: arg_tys.clone(),
                                        ret_ty: *ret_ty,
                                    },
                                    vec![fn_ty],
                                )
                            }
                        };
                        full_tys.extend_from_slice(arg_tys);
                        Some((kind, full_tys))
                    }
                    _ => None,
                };
                if let Some((kind, full_tys)) = go_info {
                    let pack_layout =
                        compute_pack_layout(&full_tys, &mut pkg.types, &pkg.structs, &pkg.enums);
                    let mut sig = Signature::new(call_conv);
                    sig.params.push(AbiParam::new(types::I64));
                    let name = format!("mink_go_thunk_{thunk_counter}");
                    thunk_counter += 1;
                    let func_id = match module.declare_function(&name, Linkage::Local, &sig) {
                        Ok(id) => id,
                        Err(err) => {
                            diagnostics.push(
                                Diagnostic::error(format!(
                                    "failed to declare goroutine thunk `{name}`: {err}"
                                ))
                                .with_code("E0300"),
                            );
                            return None;
                        }
                    };
                    let spec_idx = specs.len();
                    by_site.insert((func_idx, bb_idx, stmt_idx), spec_idx);
                    specs.push(GoThunkSpec {
                        func_id,
                        kind,
                        arg_tys: full_tys,
                        pack_layout,
                    });
                }
            }
        }
    }

    Some(GoThunkIds { by_site, specs })
}

#[allow(clippy::too_many_arguments)]
pub fn define_all_go_thunks<M: Module>(
    pkg: &mut MirPackage,
    module: &mut M,
    func_ids: &[ClifFuncId],
    go_thunks: &GoThunkIds,
    ctx: &mut Context,
    fb_ctx: &mut FunctionBuilderContext,
    diagnostics: &mut DiagnosticBag,
) -> Option<()> {
    let call_conv = module.isa().default_call_conv();
    for (idx, spec) in go_thunks.specs.iter().enumerate() {
        ctx.clear();
        let mut sig = Signature::new(call_conv);
        sig.params.push(AbiParam::new(types::I64));
        ctx.func.signature = sig;

        let mut builder = FunctionBuilder::new(&mut ctx.func, fb_ctx);
        let entry = builder.create_block();
        builder.append_block_params_for_function_params(entry);
        builder.switch_to_block(entry);
        builder.seal_block(entry);

        let pack_ptr = builder.block_params(entry)[0];
        let flags = default_mem_flags(&mut builder);

        match &spec.kind {
            GoThunkKind::Direct(callee) => {
                let ret_ty = pkg.functions[callee.index()].return_ty;
                let mut call_args = Vec::new();
                if pkg.types.is_aggregate(ret_ty) {
                    let rlayout = layout_of(ret_ty, &mut pkg.types, &pkg.structs, &pkg.enums);
                    let scratch = create_stack_slot(&mut builder, &rlayout);
                    let sret_addr = builder.ins().stack_addr(types::I64, scratch, 0);
                    call_args.push(sret_addr);
                }
                for (i, &aty) in spec.arg_tys.iter().enumerate() {
                    let off = spec.pack_layout.field_offsets[i] as i64;
                    let field_addr = if off == 0 {
                        pack_ptr
                    } else {
                        builder.ins().iadd_imm_s(pack_ptr, off)
                    };
                    if pkg.types.is_aggregate(aty) {
                        let alayout = layout_of(aty, &mut pkg.types, &pkg.structs, &pkg.enums);
                        let slot = create_stack_slot(&mut builder, &alayout);
                        let dst_addr = builder.ins().stack_addr(types::I64, slot, 0);
                        copy_memory(
                            &mut builder,
                            dst_addr,
                            field_addr,
                            alayout.size,
                            alayout.align,
                        );
                        call_args.push(dst_addr);
                    } else if let Some(cty) = clif_scalar_type(aty, &pkg.types) {
                        let val = builder.ins().load(cty, flags, field_addr, 0);
                        call_args.push(val);
                    }
                }
                let target_ref =
                    module.declare_func_in_func(func_ids[callee.index()], builder.func);
                builder.ins().call(target_ref, &call_args);
            }
            GoThunkKind::Dynamic {
                interface,
                method_idx,
            } => {
                let ret_ty =
                    pkg.interfaces[interface.index()].methods[*method_idx as usize].return_ty;
                let data_ptr = builder.ins().load(types::I64, flags, pack_ptr, 0);
                let vtable_ptr = builder.ins().load(types::I64, flags, pack_ptr, 8);
                let fn_ptr =
                    builder
                        .ins()
                        .load(types::I64, flags, vtable_ptr, (*method_idx as i32) * 8);
                let target_sig = build_interface_method_signature(
                    &pkg.interfaces,
                    *interface,
                    *method_idx,
                    &pkg.types,
                    call_conv,
                );
                let sig_ref = builder.import_signature(target_sig);

                let mut call_args = Vec::new();
                if pkg.types.is_aggregate(ret_ty) {
                    let rlayout = layout_of(ret_ty, &mut pkg.types, &pkg.structs, &pkg.enums);
                    let scratch = create_stack_slot(&mut builder, &rlayout);
                    let sret_addr = builder.ins().stack_addr(types::I64, scratch, 0);
                    call_args.push(sret_addr);
                }
                call_args.push(data_ptr);
                for (i, &aty) in spec.arg_tys.iter().enumerate().skip(1) {
                    let off = spec.pack_layout.field_offsets[i] as i64;
                    let field_addr = builder.ins().iadd_imm_s(pack_ptr, off);
                    if pkg.types.is_aggregate(aty) {
                        let alayout = layout_of(aty, &mut pkg.types, &pkg.structs, &pkg.enums);
                        let slot = create_stack_slot(&mut builder, &alayout);
                        let dst_addr = builder.ins().stack_addr(types::I64, slot, 0);
                        copy_memory(
                            &mut builder,
                            dst_addr,
                            field_addr,
                            alayout.size,
                            alayout.align,
                        );
                        call_args.push(dst_addr);
                    } else if let Some(cty) = clif_scalar_type(aty, &pkg.types) {
                        let val = builder.ins().load(cty, flags, field_addr, 0);
                        call_args.push(val);
                    }
                }
                builder.ins().call_indirect(sig_ref, fn_ptr, &call_args);
            }
            GoThunkKind::Indirect { param_tys, ret_ty } => {
                let fn_ptr = builder.ins().load(types::I64, flags, pack_ptr, 0);
                let env_ptr = builder.ins().load(types::I64, flags, pack_ptr, 8);
                let target_sig = build_closure_signature(param_tys, *ret_ty, &pkg.types, call_conv);
                let sig_ref = builder.import_signature(target_sig);

                let mut call_args = Vec::new();
                call_args.push(env_ptr);
                if pkg.types.is_aggregate(*ret_ty) {
                    let rlayout = layout_of(*ret_ty, &mut pkg.types, &pkg.structs, &pkg.enums);
                    let scratch = create_stack_slot(&mut builder, &rlayout);
                    let sret_addr = builder.ins().stack_addr(types::I64, scratch, 0);
                    call_args.push(sret_addr);
                }
                for (i, &aty) in spec.arg_tys.iter().enumerate().skip(1) {
                    let off = spec.pack_layout.field_offsets[i] as i64;
                    let field_addr = builder.ins().iadd_imm_s(pack_ptr, off);
                    if pkg.types.is_aggregate(aty) {
                        let alayout = layout_of(aty, &mut pkg.types, &pkg.structs, &pkg.enums);
                        let slot = create_stack_slot(&mut builder, &alayout);
                        let dst_addr = builder.ins().stack_addr(types::I64, slot, 0);
                        copy_memory(
                            &mut builder,
                            dst_addr,
                            field_addr,
                            alayout.size,
                            alayout.align,
                        );
                        call_args.push(dst_addr);
                    } else if let Some(cty) = clif_scalar_type(aty, &pkg.types) {
                        let val = builder.ins().load(cty, flags, field_addr, 0);
                        call_args.push(val);
                    }
                }
                builder.ins().call_indirect(sig_ref, fn_ptr, &call_args);
            }
        }

        builder.ins().return_(&[]);
        builder.finalize(module.target_config());

        if let Err(err) = module.define_function(spec.func_id, ctx) {
            diagnostics.push(
                Diagnostic::error(format!("failed to define goroutine thunk #{idx}: {err}"))
                    .with_code("E0305"),
            );
            return None;
        }
    }
    Some(())
}

#[derive(Clone, Copy)]
enum LocalBacking {
    None,
    Reg(Variable),
    Stack(StackSlot),
    Heap(Variable),
    /// Escaped heap local whose pointer is stored in a GC-rooted 8-byte stack slot.
    HeapSlot(StackSlot),
    ParamPtr(Variable),
    /// Aggregate parameter pointer stored in a stack slot (for `setjmp`-safe defer functions).
    ParamPtrSlot(StackSlot),
}

#[derive(Clone, Copy)]
enum SretBacking {
    Var(Variable),
    Slot(StackSlot),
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

fn find_loop_headers(func: &MirFunction) -> Vec<bool> {
    let mut is_header = vec![false; func.blocks.len()];
    for (bb_idx, bb) in func.blocks.iter().enumerate() {
        match bb.term {
            Terminator::Goto(t) if t.index() <= bb_idx => {
                is_header[t.index()] = true;
            }
            Terminator::Branch {
                then_bb, else_bb, ..
            } => {
                if then_bb.index() <= bb_idx {
                    is_header[then_bb.index()] = true;
                }
                if else_bb.index() <= bb_idx {
                    is_header[else_bb.index()] = true;
                }
            }
            _ => {}
        }
    }
    is_header
}

fn std_intrinsic_may_safepoint(kind: StdIntrinsic) -> bool {
    !matches!(
        kind,
        StdIntrinsic::TimeNow
            | StdIntrinsic::OsExit
            | StdIntrinsic::FmtPrint
            | StdIntrinsic::FmtPrintln
    )
}

fn stmt_may_safepoint(stmt: &MirStmt) -> bool {
    match stmt {
        MirStmt::HeapAlloc { .. }
        | MirStmt::MapSet { .. }
        | MirStmt::GoSpawn { .. }
        | MirStmt::ChanSend { .. }
        | MirStmt::ChanClose { .. }
        | MirStmt::GcCollect => true,
        MirStmt::StdIntrinsicVoid { kind, .. } => std_intrinsic_may_safepoint(*kind),
        MirStmt::Assign { rvalue, .. } => match rvalue {
            Rvalue::MakeInterface { via_ptr: false, .. }
            | Rvalue::MakeClosure { .. }
            | Rvalue::Recover
            | Rvalue::StrConcat { .. }
            | Rvalue::SliceAlloc { .. }
            | Rvalue::SliceAppend { .. }
            | Rvalue::MapNew { .. }
            | Rvalue::ChanNew { .. }
            | Rvalue::ChanRecv { .. }
            | Rvalue::Select { .. } => true,
            Rvalue::StdIntrinsic { kind, .. } => std_intrinsic_may_safepoint(*kind),
            _ => false,
        },
        _ => false,
    }
}

fn term_may_safepoint(term: &Terminator, func_may_safepoint: &[bool]) -> bool {
    match term {
        Terminator::Call { callee, .. } => func_may_safepoint[callee.index()],
        Terminator::CallIndirect { .. } | Terminator::VtableCall { .. } => true,
        _ => false,
    }
}

/// Computes, via whole-package call-graph fixed point, which functions may reach a GC
/// safepoint or heap allocation (directly or transitively). Leaf and non-allocating call
/// trees return `false` and skip `MinkGcFrame` setup/teardown completely.
pub fn compute_func_may_safepoint(pkg: &MirPackage) -> Vec<bool> {
    let n = pkg.functions.len();
    let mut may_sp = vec![false; n];

    for (i, func) in pkg.functions.iter().enumerate() {
        let loop_headers = find_loop_headers(func);
        let has_heap_param = func
            .params
            .iter()
            .any(|&pid| func.locals[pid.index()].storage == Storage::Heap);
        if has_heap_param || loop_headers.iter().any(|&h| h) {
            may_sp[i] = true;
            continue;
        }
        'blocks: for bb in &func.blocks {
            for stmt in &bb.stmts {
                if stmt_may_safepoint(stmt) {
                    may_sp[i] = true;
                    break 'blocks;
                }
            }
            if matches!(
                bb.term,
                Terminator::CallIndirect { .. } | Terminator::VtableCall { .. }
            ) {
                may_sp[i] = true;
                break 'blocks;
            }
        }
    }

    loop {
        let mut changed = false;
        for (i, func) in pkg.functions.iter().enumerate() {
            if may_sp[i] {
                continue;
            }
            for bb in &func.blocks {
                if let Terminator::Call { callee, .. } = &bb.term
                    && may_sp[callee.index()]
                {
                    may_sp[i] = true;
                    changed = true;
                    break;
                }
            }
        }
        if !changed {
            break;
        }
    }

    may_sp
}

fn mark_operand_locals(op: &Operand, bits: &mut [bool]) {
    if let Operand::Place(p) = op {
        bits[p.base.index()] = true;
        for proj in &p.projections {
            if let Projection::Index(idx) = proj {
                bits[idx.index()] = true;
            }
        }
    }
}

fn mark_rvalue_locals(rv: &Rvalue, bits: &mut [bool]) {
    match rv {
        Rvalue::Use(op) | Rvalue::EnumTag(op) => mark_operand_locals(op, bits),
        Rvalue::ZeroInit
        | Rvalue::MakeFnValue { .. }
        | Rvalue::Recover
        | Rvalue::StrLit(_)
        | Rvalue::MapNew { .. } => {}
        Rvalue::Unary { operand, .. } | Rvalue::Cast { operand, .. } => {
            mark_operand_locals(operand, bits);
        }
        Rvalue::Binary { lhs, rhs, .. }
        | Rvalue::StrConcat { lhs, rhs }
        | Rvalue::StrEq { lhs, rhs, .. } => {
            mark_operand_locals(lhs, bits);
            mark_operand_locals(rhs, bits);
        }
        Rvalue::AddrOf(p) => {
            bits[p.base.index()] = true;
            for proj in &p.projections {
                if let Projection::Index(idx) = proj {
                    bits[idx.index()] = true;
                }
            }
        }
        Rvalue::Aggregate(ops)
        | Rvalue::EnumInit { fields: ops, .. }
        | Rvalue::MakeClosure { captures: ops, .. }
        | Rvalue::MacroIntrinsic { args: ops, .. }
        | Rvalue::StdIntrinsic { args: ops, .. } => {
            for o in ops {
                mark_operand_locals(o, bits);
            }
        }
        Rvalue::MakeInterface { value, .. } => mark_operand_locals(value, bits),
        Rvalue::StrIndex { base, index } => {
            mark_operand_locals(base, bits);
            mark_operand_locals(index, bits);
        }
        Rvalue::SliceAlloc { cap, .. } | Rvalue::ChanNew { cap, .. } => {
            mark_operand_locals(cap, bits);
        }
        Rvalue::SliceAppend { slice, elem, .. } => {
            mark_operand_locals(slice, bits);
            mark_operand_locals(elem, bits);
        }
        Rvalue::SliceSub {
            base, low, high, ..
        } => {
            mark_operand_locals(base, bits);
            if let Some(lo) = low {
                mark_operand_locals(lo, bits);
            }
            if let Some(hi) = high {
                mark_operand_locals(hi, bits);
            }
        }
        Rvalue::Len { target, .. } | Rvalue::Cap { target, .. } => {
            mark_operand_locals(target, bits);
        }
        Rvalue::MapGet { map, key, .. } => {
            mark_operand_locals(map, bits);
            mark_operand_locals(key, bits);
        }
        Rvalue::ChanRecv { chan, .. } => mark_operand_locals(chan, bits),
        Rvalue::Select { cases, .. } => {
            for c in cases {
                match c {
                    MirSelectCase::Recv { chan, .. } => mark_operand_locals(chan, bits),
                    MirSelectCase::Send { chan, value, .. } => {
                        mark_operand_locals(chan, bits);
                        mark_operand_locals(value, bits);
                    }
                }
            }
        }
    }
}

fn mark_stmt_reads(stmt: &MirStmt, bits: &mut [bool]) {
    match stmt {
        MirStmt::HeapAlloc { .. }
        | MirStmt::GcCollect
        | MirStmt::PanicLeave
        | MirStmt::PanicRethrow => {}
        MirStmt::Assign { dst, rvalue } => {
            if !dst.projections.is_empty() {
                bits[dst.base.index()] = true;
            }
            for proj in &dst.projections {
                if let Projection::Index(idx) = proj {
                    bits[idx.index()] = true;
                }
            }
            mark_rvalue_locals(rvalue, bits);
        }
        MirStmt::MapSet { map, key, val, .. } => {
            mark_operand_locals(map, bits);
            mark_operand_locals(key, bits);
            mark_operand_locals(val, bits);
        }
        MirStmt::MapDelete { map, key, .. } => {
            mark_operand_locals(map, bits);
            mark_operand_locals(key, bits);
        }
        MirStmt::GoSpawn { target, args, .. } => {
            match target {
                GoTarget::Direct(_) => {}
                GoTarget::Dynamic { receiver, .. } => mark_operand_locals(receiver, bits),
                GoTarget::Indirect { callee, .. } => mark_operand_locals(callee, bits),
            }
            for a in args {
                mark_operand_locals(a, bits);
            }
        }
        MirStmt::ChanSend { chan, value, .. } => {
            mark_operand_locals(chan, bits);
            mark_operand_locals(value, bits);
        }
        MirStmt::ChanClose { chan } => mark_operand_locals(chan, bits),
        MirStmt::MacroIntrinsicVoid { args, .. } | MirStmt::StdIntrinsicVoid { args, .. } => {
            for a in args {
                mark_operand_locals(a, bits);
            }
        }
    }
}

fn mark_term_reads(term: &Terminator, bits: &mut [bool]) {
    match term {
        Terminator::Branch { cond, .. } => mark_operand_locals(cond, bits),
        Terminator::Call { args, .. } => {
            for a in args {
                mark_operand_locals(a, bits);
            }
        }
        Terminator::CallIndirect { callee, args, .. } => {
            mark_operand_locals(callee, bits);
            for a in args {
                mark_operand_locals(a, bits);
            }
        }
        Terminator::VtableCall { receiver, args, .. } => {
            mark_operand_locals(receiver, bits);
            for a in args {
                mark_operand_locals(a, bits);
            }
        }
        Terminator::PanicRaise { msg } => mark_operand_locals(msg, bits),
        Terminator::Return(Some(op)) => mark_operand_locals(op, bits),
        Terminator::Goto(_) | Terminator::Return(None) | Terminator::Unreachable => {}
    }
}

/// Computes which locals in `func` may hold a live GC pointer across any GC safepoint.
fn compute_locals_live_at_safepoint(
    func: &MirFunction,
    loop_headers: &[bool],
    func_may_safepoint: &[bool],
) -> Vec<bool> {
    let n_locals = func.locals.len();
    let n_blocks = func.blocks.len();
    let mut root_needed = vec![false; n_locals];

    let mut has_heap_param = false;
    for &pid in &func.params {
        if func.locals[pid.index()].storage == Storage::Heap {
            has_heap_param = true;
            root_needed[pid.index()] = true;
        }
    }
    if has_heap_param {
        for &pid in &func.params {
            root_needed[pid.index()] = true;
        }
        for &cid in &func.captures {
            root_needed[cid.index()] = true;
        }
    }
    for (idx, local) in func.locals.iter().enumerate() {
        if local.storage == Storage::Heap {
            root_needed[idx] = true;
        }
    }
    for bb in &func.blocks {
        for stmt in &bb.stmts {
            if let MirStmt::Assign {
                rvalue: Rvalue::AddrOf(p),
                ..
            } = stmt
            {
                root_needed[p.base.index()] = true;
            }
        }
    }

    let mut live_in = vec![vec![false; n_locals]; n_blocks];
    let mut live_out = vec![vec![false; n_locals]; n_blocks];

    loop {
        let mut changed = false;
        for bb_idx in (0..n_blocks).rev() {
            let mut out = vec![false; n_locals];
            let union_succ = |succ: usize, out: &mut [bool]| {
                for l in 0..n_locals {
                    out[l] |= live_in[succ][l];
                }
            };
            match func.blocks[bb_idx].term {
                Terminator::Goto(t) => union_succ(t.index(), &mut out),
                Terminator::Branch {
                    then_bb, else_bb, ..
                } => {
                    union_succ(then_bb.index(), &mut out);
                    union_succ(else_bb.index(), &mut out);
                }
                Terminator::Call { next, .. }
                | Terminator::CallIndirect { next, .. }
                | Terminator::VtableCall { next, .. } => union_succ(next.index(), &mut out),
                Terminator::PanicRaise { .. } | Terminator::Return(_) | Terminator::Unreachable => {
                }
            }
            if let Some(unwind_bb) = func.panic_unwind_bb
                && unwind_bb.index() != bb_idx
            {
                union_succ(unwind_bb.index(), &mut out);
            }

            let mut cur = out.clone();
            match &func.blocks[bb_idx].term {
                Terminator::Call { dst: Some(d), .. }
                | Terminator::CallIndirect { dst: Some(d), .. }
                | Terminator::VtableCall { dst: Some(d), .. } => {
                    cur[d.index()] = false;
                }
                _ => {}
            }
            mark_term_reads(&func.blocks[bb_idx].term, &mut cur);

            for stmt in func.blocks[bb_idx].stmts.iter().rev() {
                match stmt {
                    MirStmt::Assign { dst, rvalue } => {
                        if dst.projections.is_empty() {
                            cur[dst.base.index()] = false;
                        }
                        if let Rvalue::Select { cases, .. } = rvalue {
                            for c in cases {
                                if let MirSelectCase::Recv { dst: Some(lid), .. } = c {
                                    cur[lid.index()] = false;
                                }
                            }
                        }
                    }
                    MirStmt::HeapAlloc { dst, .. } => {
                        cur[dst.index()] = false;
                    }
                    _ => {}
                }
                mark_stmt_reads(stmt, &mut cur);
            }

            if out != live_out[bb_idx] || cur != live_in[bb_idx] {
                live_out[bb_idx] = out;
                live_in[bb_idx] = cur;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    for bb_idx in 0..n_blocks {
        let mut cur = live_out[bb_idx].clone();
        let term = &func.blocks[bb_idx].term;
        match term {
            Terminator::Call { dst: Some(d), .. }
            | Terminator::CallIndirect { dst: Some(d), .. }
            | Terminator::VtableCall { dst: Some(d), .. } => {
                cur[d.index()] = false;
            }
            _ => {}
        }
        if term_may_safepoint(term, func_may_safepoint) {
            for (l, &is_live) in cur.iter().enumerate() {
                if is_live {
                    root_needed[l] = true;
                }
            }
            mark_term_reads(term, &mut root_needed);
        }
        mark_term_reads(term, &mut cur);

        for stmt in func.blocks[bb_idx].stmts.iter().rev() {
            match stmt {
                MirStmt::Assign { dst, rvalue } => {
                    if dst.projections.is_empty() {
                        cur[dst.base.index()] = false;
                    }
                    if let Rvalue::Select { cases, .. } = rvalue {
                        for c in cases {
                            if let MirSelectCase::Recv { dst: Some(lid), .. } = c {
                                cur[lid.index()] = false;
                            }
                        }
                    }
                }
                MirStmt::HeapAlloc { dst, .. } => {
                    cur[dst.index()] = false;
                }
                _ => {}
            }
            if stmt_may_safepoint(stmt) {
                for (l, &is_live) in cur.iter().enumerate() {
                    if is_live {
                        root_needed[l] = true;
                    }
                }
                mark_stmt_reads(stmt, &mut root_needed);
            }
            mark_stmt_reads(stmt, &mut cur);
        }

        if loop_headers[bb_idx] {
            for (l, &is_live) in cur.iter().enumerate() {
                if is_live {
                    root_needed[l] = true;
                }
            }
        }
    }

    root_needed
}

/// Lowers a single [`MirFunction`] (at `func_idx`) into Cranelift IR inside `ctx.func`.
/// Shared verbatim by AOT object emission, CLIF snapshots, and in-process JIT.
#[allow(clippy::too_many_arguments)]
pub fn lower_function<M: Module>(
    func_idx: usize,
    pkg: &mut MirPackage,
    func_may_safepoint: &[bool],
    module: &mut M,
    func_ids: &[ClifFuncId],
    vtable_ids: &VtableIds,
    fn_wrappers: &FnWrapperIds,
    go_thunks: &GoThunkIds,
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

    let has_panic_frame = func.panic_unwind_bb.is_some();
    let prologue_block = if has_panic_frame {
        Some(builder.create_block())
    } else {
        None
    };

    let clif_blocks: Vec<_> = (0..func.blocks.len())
        .map(|_| builder.create_block())
        .collect();

    let entry_block = prologue_block.unwrap_or(clif_blocks[0]);
    builder.append_block_params_for_function_params(entry_block);
    builder.switch_to_block(entry_block);

    let entry_params: Vec<Value> = builder.block_params(entry_block).to_vec();
    let mut param_cursor = 0usize;

    let closure_env_ptr = if func.is_closure {
        let p = entry_params[param_cursor];
        param_cursor += 1;
        Some(p)
    } else {
        None
    };

    let sret_backing = if lctx.types.is_aggregate(func.return_ty) {
        let incoming_sret = entry_params[param_cursor];
        param_cursor += 1;
        if has_panic_frame {
            let slot = builder.create_sized_stack_slot(StackSlotData::new(
                StackSlotKind::ExplicitSlot,
                8,
                3,
            ));
            let addr = builder.ins().stack_addr(types::I64, slot, 0);
            let flags = default_mem_flags(&mut builder);
            builder.ins().store(flags, incoming_sret, addr, 0);
            Some(SretBacking::Slot(slot))
        } else {
            let v = builder.declare_var(types::I64);
            builder.def_var(v, incoming_sret);
            Some(SretBacking::Var(v))
        }
    } else {
        None
    };

    let loop_headers = find_loop_headers(func);
    let has_safepoint = func_may_safepoint[func_idx];

    // Precompute layouts and per-local safepoint liveness so leaf/non-allocating functions
    // and locals not live across any safepoint skip GC shadow-stack rooting completely.
    let param_count = func.params.len();
    let local_layouts: Vec<TypeLayout> = func.locals.iter().map(|l| lctx.layout_of(l.ty)).collect();
    let live_at_safepoint = if has_safepoint {
        compute_locals_live_at_safepoint(func, &loop_headers, func_may_safepoint)
    } else {
        vec![false; func.locals.len()]
    };

    let mut backings: Vec<LocalBacking> = Vec::with_capacity(func.locals.len());
    let mut gc_roots: Vec<(StackSlot, TypeLayout)> = Vec::new();
    let scalar_ptr_layout = TypeLayout {
        size: 8,
        align: 8,
        field_offsets: Vec::new(),
        ptr_bitmap: 1,
    };

    for (idx, local) in func.locals.iter().enumerate() {
        let is_param = idx < param_count;
        let is_agg = lctx.types.is_aggregate(local.ty);
        let layout = &local_layouts[idx];
        let root_this = has_safepoint && live_at_safepoint[idx];

        let backing = match local.storage {
            Storage::Heap => {
                if root_this || has_panic_frame {
                    let slot = create_stack_slot(&mut builder, &scalar_ptr_layout);
                    if root_this {
                        gc_roots.push((slot, scalar_ptr_layout.clone()));
                    }
                    LocalBacking::HeapSlot(slot)
                } else {
                    let var = builder.declare_var(types::I64);
                    LocalBacking::Heap(var)
                }
            }
            Storage::Stack => {
                if is_param && is_agg {
                    if has_panic_frame {
                        let slot = create_stack_slot(&mut builder, &scalar_ptr_layout);
                        LocalBacking::ParamPtrSlot(slot)
                    } else {
                        let var = builder.declare_var(types::I64);
                        LocalBacking::ParamPtr(var)
                    }
                } else {
                    let slot = create_stack_slot(&mut builder, layout);
                    if root_this && layout.ptr_bitmap != 0 {
                        gc_roots.push((slot, layout.clone()));
                    }
                    LocalBacking::Stack(slot)
                }
            }
            Storage::Register => match clif_scalar_type(local.ty, lctx.types) {
                Some(ty) => {
                    if root_this && layout.ptr_bitmap != 0 {
                        let slot = create_stack_slot(&mut builder, &scalar_ptr_layout);
                        gc_roots.push((slot, scalar_ptr_layout.clone()));
                        LocalBacking::Stack(slot)
                    } else if has_panic_frame {
                        // In functions with `defer`, keep all locals in stack slots so `setjmp`/
                        // `longjmp` panic unwinding never clobbers register-allocated values
                        // (such as `defer_active` flags or eagerly evaluated defer arguments).
                        let slot = create_stack_slot(&mut builder, layout);
                        LocalBacking::Stack(slot)
                    } else {
                        LocalBacking::Reg(builder.declare_var(ty))
                    }
                }
                None => LocalBacking::None,
            },
        };
        backings.push(backing);
    }

    // Emit `MinkGcFrame` initialization and push BEFORE any allocations, parameter heap-boxing,
    // or `MinkPanicFrame` registration.
    if !gc_roots.is_empty() {
        // Zero all rooted stack slots so uninitialized garbage is never scanned if GC runs early.
        for (slot, rlayout) in &gc_roots {
            let addr = builder.ins().stack_addr(types::I64, *slot, 0);
            zero_memory(&mut builder, addr, rlayout.size);
        }
        let frame_bytes = (16 + gc_roots.len() * 16) as u32;
        let frame_slot = builder.create_sized_stack_slot(StackSlotData::new(
            StackSlotKind::ExplicitSlot,
            frame_bytes,
            3, // align 8
        ));
        let frame_addr = builder.ins().stack_addr(types::I64, frame_slot, 0);
        let flags = default_mem_flags(&mut builder);
        let zero = builder.ins().iconst(types::I64, 0);
        let count_val = builder.ins().iconst(types::I64, gc_roots.len() as i64);
        builder.ins().store(flags, zero, frame_addr, 0);
        builder.ins().store(flags, count_val, frame_addr, 8);
        for (i, (slot, rlayout)) in gc_roots.iter().enumerate() {
            let slot_addr = builder.ins().stack_addr(types::I64, *slot, 0);
            let desc_addr = emit_type_desc_ptr(module, rlayout, &mut builder);
            let entry_off = 16 + (i as i32) * 16;
            builder.ins().store(flags, slot_addr, frame_addr, entry_off);
            builder
                .ins()
                .store(flags, desc_addr, frame_addr, entry_off + 8);
        }
        let push_ref = module.declare_func_in_func(rt.gc_push_frame, builder.func);
        builder.ins().call(push_ref, &[frame_addr]);
    }
    let has_gc_frame = !gc_roots.is_empty();

    // Unpack closure capture pointers from `env_ptr` into their GC-rooted `cap_ptr_local`s.
    if let Some(env_ptr) = closure_env_ptr
        && !func.captures.is_empty()
    {
        let flags = default_mem_flags(&mut builder);
        for (cap_idx, &cap_local) in func.captures.iter().enumerate() {
            let cap_ptr = builder
                .ins()
                .load(types::I64, flags, env_ptr, (cap_idx as i32) * 8);
            store_scalar_to_local(cap_local, cap_ptr, &backings, &mut builder);
        }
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
            LocalBacking::Stack(slot) | LocalBacking::ParamPtrSlot(slot) => {
                let addr = builder.ins().stack_addr(types::I64, slot, 0);
                let flags = default_mem_flags(&mut builder);
                builder.ins().store(flags, incoming, addr, 0);
            }
            LocalBacking::Heap(var) => {
                let layout = &local_layouts[pid.index()];
                let heap_ptr = emit_heap_alloc(module, rt, layout, &mut builder);
                builder.def_var(var, heap_ptr);
                if is_agg {
                    copy_memory(&mut builder, heap_ptr, incoming, layout.size, layout.align);
                } else {
                    let flags = default_mem_flags(&mut builder);
                    builder.ins().store(flags, incoming, heap_ptr, 0);
                }
            }
            LocalBacking::HeapSlot(slot) => {
                let layout = &local_layouts[pid.index()];
                let heap_ptr = emit_heap_alloc(module, rt, layout, &mut builder);
                let slot_addr = builder.ins().stack_addr(types::I64, slot, 0);
                let flags = default_mem_flags(&mut builder);
                builder.ins().store(flags, heap_ptr, slot_addr, 0);
                if is_agg {
                    emit_write_barrier_range(
                        module,
                        rt,
                        None,
                        incoming,
                        layout.size,
                        layout.ptr_bitmap,
                        &mut builder,
                    );
                    copy_memory(&mut builder, heap_ptr, incoming, layout.size, layout.align);
                } else {
                    if layout.ptr_bitmap != 0 {
                        emit_write_barrier_scalar(module, rt, heap_ptr, incoming, &mut builder);
                    }
                    builder.ins().store(flags, incoming, heap_ptr, 0);
                }
            }
            LocalBacking::None => {}
        }
    }

    // For functions containing `defer`, push a stack-allocated 88-byte `MinkPanicFrame`
    // and branch to `panic_unwind_bb` when `mink_rt_panic_enter` returns non-zero (unwinding).
    if let Some(unwind_bb) = func.panic_unwind_bb {
        let panic_slot = builder.create_sized_stack_slot(StackSlotData::new(
            StackSlotKind::ExplicitSlot,
            88,
            3, // align 8
        ));
        let panic_frame_addr = builder.ins().stack_addr(types::I64, panic_slot, 0);
        let enter_ref = module.declare_func_in_func(rt.panic_enter, builder.func);
        let enter_call = builder.ins().call(enter_ref, &[panic_frame_addr]);
        let is_unwinding = builder.inst_results(enter_call)[0];
        builder.ins().brif(
            is_unwinding,
            clif_blocks[unwind_bb.index()],
            &[],
            clif_blocks[0],
            &[],
        );
    }

    for (bb_idx, bb) in func.blocks.iter().enumerate() {
        if has_panic_frame || bb_idx > 0 {
            builder.switch_to_block(clif_blocks[bb_idx]);
        }

        // Cooperative GC safepoint poll on every loop back-edge header.
        if loop_headers[bb_idx] {
            let sp_ref = module.declare_func_in_func(rt.gc_safepoint, builder.func);
            builder.ins().call(sp_ref, &[]);
        }

        for (stmt_idx, stmt) in bb.stmts.iter().enumerate() {
            match stmt {
                MirStmt::HeapAlloc { dst, layout } => {
                    let heap_ptr = emit_heap_alloc(module, rt, layout, &mut builder);
                    match backings[dst.index()] {
                        LocalBacking::Heap(var) => builder.def_var(var, heap_ptr),
                        LocalBacking::HeapSlot(slot) => {
                            let slot_addr = builder.ins().stack_addr(types::I64, slot, 0);
                            let flags = default_mem_flags(&mut builder);
                            builder.ins().store(flags, heap_ptr, slot_addr, 0);
                        }
                        _ => {}
                    }
                }
                MirStmt::Assign { dst, rvalue } => {
                    lower_assign(
                        dst,
                        rvalue,
                        func,
                        &mut lctx,
                        module,
                        func_ids,
                        vtable_ids,
                        fn_wrappers,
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
                MirStmt::GoSpawn { target, args, .. } => {
                    let spec_idx = go_thunks.by_site[&(func_idx, bb_idx, stmt_idx)];
                    let spec = &go_thunks.specs[spec_idx];
                    let pack_ptr = if spec.arg_tys.is_empty() {
                        builder.ins().iconst(types::I64, 0)
                    } else {
                        let ptr = emit_heap_alloc(module, rt, &spec.pack_layout, &mut builder);
                        let flags = default_mem_flags(&mut builder);
                        let mut arg_offset = 0usize;
                        match target {
                            GoTarget::Direct(_) => {}
                            GoTarget::Dynamic { receiver, .. } => {
                                let src_addr = lower_aggregate_operand(
                                    receiver,
                                    func,
                                    &mut lctx,
                                    module,
                                    rt,
                                    &backings,
                                    &mut builder,
                                );
                                emit_write_barrier_range(
                                    module,
                                    rt,
                                    None,
                                    src_addr,
                                    16,
                                    1,
                                    &mut builder,
                                );
                                copy_memory(&mut builder, ptr, src_addr, 16, 8);
                                arg_offset = 1;
                            }
                            GoTarget::Indirect { callee, .. } => {
                                let src_addr = lower_aggregate_operand(
                                    callee,
                                    func,
                                    &mut lctx,
                                    module,
                                    rt,
                                    &backings,
                                    &mut builder,
                                );
                                emit_write_barrier_range(
                                    module,
                                    rt,
                                    None,
                                    src_addr,
                                    16,
                                    0b10,
                                    &mut builder,
                                );
                                copy_memory(&mut builder, ptr, src_addr, 16, 8);
                                arg_offset = 1;
                            }
                        }
                        for (i, arg) in args.iter().enumerate() {
                            let ty_idx = i + arg_offset;
                            let aty = spec.arg_tys[ty_idx];
                            let off = spec.pack_layout.field_offsets[ty_idx] as i64;
                            let dst_addr = if off == 0 {
                                ptr
                            } else {
                                builder.ins().iadd_imm_s(ptr, off)
                            };
                            let alayout = lctx.layout_of(aty);
                            if lctx.types.is_aggregate(aty) {
                                let src_addr = lower_aggregate_operand(
                                    arg,
                                    func,
                                    &mut lctx,
                                    module,
                                    rt,
                                    &backings,
                                    &mut builder,
                                );
                                if alayout.ptr_bitmap != 0 {
                                    emit_write_barrier_range(
                                        module,
                                        rt,
                                        None,
                                        src_addr,
                                        alayout.size,
                                        alayout.ptr_bitmap,
                                        &mut builder,
                                    );
                                }
                                copy_memory(
                                    &mut builder,
                                    dst_addr,
                                    src_addr,
                                    alayout.size,
                                    alayout.align,
                                );
                            } else if let Some(val) = lower_scalar_operand(
                                arg,
                                func,
                                &mut lctx,
                                module,
                                rt,
                                &backings,
                                &mut builder,
                            ) {
                                if alayout.ptr_bitmap != 0 {
                                    emit_write_barrier_scalar(
                                        module,
                                        rt,
                                        dst_addr,
                                        val,
                                        &mut builder,
                                    );
                                }
                                builder.ins().store(flags, val, dst_addr, 0);
                            }
                        }
                        ptr
                    };
                    let thunk_ref = module.declare_func_in_func(spec.func_id, builder.func);
                    let thunk_addr = builder.ins().func_addr(types::I64, thunk_ref);
                    let spawn_ref = module.declare_func_in_func(rt.go_spawn, builder.func);
                    builder.ins().call(spawn_ref, &[thunk_addr, pack_ptr]);
                }
                MirStmt::ChanSend {
                    chan,
                    value,
                    elem_ty,
                } => {
                    let ch_ptr = lower_scalar_operand(
                        chan,
                        func,
                        &mut lctx,
                        module,
                        rt,
                        &backings,
                        &mut builder,
                    )
                    .expect("chan handle must be scalar");
                    let val_ptr = stage_operand_to_ptr(
                        value,
                        *elem_ty,
                        func,
                        &mut lctx,
                        module,
                        rt,
                        &backings,
                        &mut builder,
                    );
                    let fref = module.declare_func_in_func(rt.chan_send, builder.func);
                    builder.ins().call(fref, &[ch_ptr, val_ptr]);
                }
                MirStmt::ChanClose { chan } => {
                    let ch_ptr = lower_scalar_operand(
                        chan,
                        func,
                        &mut lctx,
                        module,
                        rt,
                        &backings,
                        &mut builder,
                    )
                    .expect("chan handle must be scalar");
                    let fref = module.declare_func_in_func(rt.chan_close, builder.func);
                    builder.ins().call(fref, &[ch_ptr]);
                }
                MirStmt::GcCollect => {
                    let fref = module.declare_func_in_func(rt.gc_collect, builder.func);
                    builder.ins().call(fref, &[]);
                }
                MirStmt::PanicLeave => {
                    let fref = module.declare_func_in_func(rt.panic_leave, builder.func);
                    builder.ins().call(fref, &[]);
                }
                MirStmt::PanicRethrow => {
                    let fref = module.declare_func_in_func(rt.panic_rethrow, builder.func);
                    builder.ins().call(fref, &[]);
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
                MirStmt::StdIntrinsicVoid { kind, args } => {
                    call_std_intrinsic(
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
            Terminator::CallIndirect {
                callee,
                args,
                param_tys,
                ret_ty,
                dst,
                next,
            } => {
                let callee_addr = lower_aggregate_operand(
                    callee,
                    func,
                    &mut lctx,
                    module,
                    rt,
                    &backings,
                    &mut builder,
                );
                let flags = default_mem_flags(&mut builder);
                let fn_ptr = builder.ins().load(types::I64, flags, callee_addr, 0);
                let env_ptr = builder.ins().load(types::I64, flags, callee_addr, 8);

                let sig = build_closure_signature(param_tys, *ret_ty, lctx.types, call_conv);
                let sig_ref = builder.import_signature(sig);

                let mut arg_vals = Vec::new();
                arg_vals.push(env_ptr);
                if lctx.types.is_aggregate(*ret_ty) {
                    let sret_addr = if let Some(dst_local) = dst {
                        lower_local_addr(*dst_local, &backings, &mut builder)
                    } else {
                        let layout = lctx.layout_of(*ret_ty);
                        let scratch = create_stack_slot(&mut builder, &layout);
                        builder.ins().stack_addr(types::I64, scratch, 0)
                    };
                    arg_vals.push(sret_addr);
                }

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
                if !lctx.types.is_aggregate(*ret_ty)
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
                let fn_ptr =
                    builder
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
            Terminator::PanicRaise { msg } => {
                let msg_addr = lower_aggregate_operand(
                    msg,
                    func,
                    &mut lctx,
                    module,
                    rt,
                    &backings,
                    &mut builder,
                );
                let flags = default_mem_flags(&mut builder);
                let ptr = builder.ins().load(types::I64, flags, msg_addr, 0);
                let len = builder.ins().load(types::I64, flags, msg_addr, 8);
                let raise_ref = module.declare_func_in_func(rt.panic_raise, builder.func);
                builder.ins().call(raise_ref, &[ptr, len]);
                builder
                    .ins()
                    .trap(cranelift_codegen::ir::TrapCode::unwrap_user(1));
            }
            Terminator::Return(val) => {
                if let Some(sret) = sret_backing {
                    if let Some(op) = val {
                        let layout = lctx.layout_of(func.return_ty);
                        let dst_addr = match sret {
                            SretBacking::Var(v) => builder.use_var(v),
                            SretBacking::Slot(slot) => {
                                let addr = builder.ins().stack_addr(types::I64, slot, 0);
                                let flags = default_mem_flags(&mut builder);
                                builder.ins().load(types::I64, flags, addr, 0)
                            }
                        };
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
                    if has_gc_frame {
                        let pop_ref = module.declare_func_in_func(rt.gc_pop_frame, builder.func);
                        builder.ins().call(pop_ref, &[]);
                    }
                    builder.ins().return_(&[]);
                } else {
                    let ret_val = val.as_ref().and_then(|op| {
                        lower_scalar_operand(
                            op,
                            func,
                            &mut lctx,
                            module,
                            rt,
                            &backings,
                            &mut builder,
                        )
                    });
                    if has_gc_frame {
                        let pop_ref = module.declare_func_in_func(rt.gc_pop_frame, builder.func);
                        builder.ins().call(pop_ref, &[]);
                    }
                    match ret_val {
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

fn zero_memory(builder: &mut FunctionBuilder<'_>, dst: Value, size: u32) {
    let mut offset = 0i32;
    let total = size as i32;
    let flags = default_mem_flags(builder);
    let zero64 = builder.ins().iconst(types::I64, 0);
    while offset + 8 <= total {
        builder.ins().store(flags, zero64, dst, offset);
        offset += 8;
    }
    if offset + 4 <= total {
        let zero32 = builder.ins().iconst(types::I32, 0);
        builder.ins().store(flags, zero32, dst, offset);
        offset += 4;
    }
    if offset < total {
        let zero8 = builder.ins().iconst(types::I8, 0);
        while offset < total {
            builder.ins().store(flags, zero8, dst, offset);
            offset += 1;
        }
    }
}

fn emit_type_desc_ptr<M: Module>(
    module: &mut M,
    layout: &TypeLayout,
    builder: &mut FunctionBuilder<'_>,
) -> Value {
    if let Ok(data_id) = module.declare_anonymous_data(false, false) {
        let mut bytes = Vec::with_capacity(24);
        bytes.extend_from_slice(&(layout.size as u64).to_ne_bytes());
        bytes.extend_from_slice(&(layout.align.max(1) as u64).to_ne_bytes());
        bytes.extend_from_slice(&layout.ptr_bitmap.to_ne_bytes());
        let mut desc = DataDescription::new();
        desc.set_align(8);
        desc.define(bytes.into_boxed_slice());
        if module.define_data(data_id, &desc).is_ok() {
            let gv = module.declare_data_in_func(data_id, builder.func);
            return builder.ins().symbol_value(types::I64, gv);
        }
    }
    builder.ins().iconst(types::I64, 0)
}

fn emit_write_barrier_scalar<M: Module>(
    module: &mut M,
    rt: &RuntimeIds,
    slot_addr: Value,
    new_val: Value,
    builder: &mut FunctionBuilder<'_>,
) {
    let fref = module.declare_func_in_func(rt.write_barrier, builder.func);
    builder.ins().call(fref, &[slot_addr, new_val]);
}

#[allow(clippy::too_many_arguments)]
fn emit_write_barrier_range<M: Module>(
    module: &mut M,
    rt: &RuntimeIds,
    dst_addr: Option<Value>,
    src_addr: Value,
    size: u32,
    ptr_bitmap: u64,
    builder: &mut FunctionBuilder<'_>,
) {
    if ptr_bitmap == 0 || size == 0 {
        return;
    }
    let dst = dst_addr.unwrap_or_else(|| builder.ins().iconst(types::I64, 0));
    let sz = builder.ins().iconst(types::I64, size as i64);
    let bm = builder.ins().iconst(types::I64, ptr_bitmap as i64);
    let fref = module.declare_func_in_func(rt.write_barrier_range, builder.func);
    builder.ins().call(fref, &[dst, src_addr, sz, bm]);
}

fn place_may_be_heap(place: &Place, backings: &[LocalBacking]) -> bool {
    if place
        .projections
        .iter()
        .any(|p| matches!(p, Projection::Deref | Projection::Index(_)))
    {
        return true;
    }
    matches!(
        backings[place.base.index()],
        LocalBacking::Heap(_)
            | LocalBacking::HeapSlot(_)
            | LocalBacking::ParamPtr(_)
            | LocalBacking::ParamPtrSlot(_)
    )
}

fn emit_heap_alloc<M: Module>(
    module: &mut M,
    rt: &RuntimeIds,
    layout: &TypeLayout,
    builder: &mut FunctionBuilder<'_>,
) -> Value {
    let desc_ptr = emit_type_desc_ptr(module, layout, builder);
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
                    .and_then(|v| {
                        v.get(variant_idx as usize)?
                            .get(field_idx as usize)
                            .copied()
                    })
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
        Operand::ConstInt(_, ty) | Operand::ConstFloat(_, ty) => *ty,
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
        LocalBacking::HeapSlot(slot) | LocalBacking::ParamPtrSlot(slot) => {
            let slot_addr = builder.ins().stack_addr(types::I64, slot, 0);
            let flags = default_mem_flags(builder);
            builder.ins().load(types::I64, flags, slot_addr, 0)
        }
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
            let addr = builder.ins().stack_addr(types::I64, slot, 0);
            let flags = default_mem_flags(builder);
            builder.ins().store(flags, val, addr, 0);
        }
        LocalBacking::Heap(var) | LocalBacking::ParamPtr(var) => {
            let ptr = builder.use_var(var);
            let flags = default_mem_flags(builder);
            builder.ins().store(flags, val, ptr, 0);
        }
        LocalBacking::HeapSlot(slot) | LocalBacking::ParamPtrSlot(slot) => {
            let slot_addr = builder.ins().stack_addr(types::I64, slot, 0);
            let flags = default_mem_flags(builder);
            let ptr = builder.ins().load(types::I64, flags, slot_addr, 0);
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
        LocalBacking::HeapSlot(slot) | LocalBacking::ParamPtrSlot(slot) => {
            let slot_addr = builder.ins().stack_addr(types::I64, slot, 0);
            let flags = default_mem_flags(builder);
            builder.ins().load(types::I64, flags, slot_addr, 0)
        }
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
                    .and_then(|v| {
                        v.get(variant_idx as usize)?
                            .get(field_idx as usize)
                            .copied()
                    })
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
        Operand::ConstFloat(bits, ty) => match lctx.types.kind(*ty) {
            TyKind::F32 => Some(builder.ins().f32const(f64::from_bits(*bits) as f32)),
            TyKind::F64 | TyKind::FloatVar(_) => {
                Some(builder.ins().f64const(f64::from_bits(*bits)))
            }
            _ => None,
        },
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
    func_ids: &[ClifFuncId],
    vtable_ids: &VtableIds,
    fn_wrappers: &FnWrapperIds,
    rt: &RuntimeIds,
    backings: &[LocalBacking],
    builder: &mut FunctionBuilder<'_>,
) {
    let dst_ty = place_ty(dst, func, lctx);
    let dst_is_heap = place_may_be_heap(dst, backings);

    if let Rvalue::MakeClosure {
        func: target_mono,
        captures,
    } = rvalue
    {
        let dst_addr = lower_place_addr(dst, func, lctx, module, rt, backings, builder);
        let target_ref = module.declare_func_in_func(func_ids[target_mono.index()], builder.func);
        let fn_ptr = builder.ins().func_addr(types::I64, target_ref);
        let flags = default_mem_flags(builder);
        let env_ptr = if captures.is_empty() {
            builder.ins().iconst(types::I64, 0)
        } else {
            let n = captures.len();
            let ptr_bitmap = if n >= 64 { u64::MAX } else { (1u64 << n) - 1 };
            let env_layout = TypeLayout {
                size: (n * 8) as u32,
                align: 8,
                field_offsets: Vec::new(),
                ptr_bitmap,
            };
            let ptr = emit_heap_alloc(module, rt, &env_layout, builder);
            for (i, cap_op) in captures.iter().enumerate() {
                let cap_val =
                    lower_scalar_operand(cap_op, func, lctx, module, rt, backings, builder)
                        .expect("closure capture pointer must be scalar");
                let slot_addr = if i == 0 {
                    ptr
                } else {
                    builder.ins().iadd_imm_s(ptr, (i * 8) as i64)
                };
                emit_write_barrier_scalar(module, rt, slot_addr, cap_val, builder);
                builder.ins().store(flags, cap_val, slot_addr, 0);
            }
            ptr
        };
        if dst_is_heap && !captures.is_empty() {
            let env_field_addr = builder.ins().iadd_imm_s(dst_addr, 8);
            emit_write_barrier_scalar(module, rt, env_field_addr, env_ptr, builder);
        }
        builder.ins().store(flags, fn_ptr, dst_addr, 0);
        builder.ins().store(flags, env_ptr, dst_addr, 8);
        return;
    }

    if let Rvalue::MakeFnValue { func: target_mono } = rvalue {
        let dst_addr = lower_place_addr(dst, func, lctx, module, rt, backings, builder);
        let wrap_id = fn_wrappers.by_func[target_mono];
        let wrap_ref = module.declare_func_in_func(wrap_id, builder.func);
        let fn_ptr = builder.ins().func_addr(types::I64, wrap_ref);
        let zero = builder.ins().iconst(types::I64, 0);
        let flags = default_mem_flags(builder);
        builder.ins().store(flags, fn_ptr, dst_addr, 0);
        builder.ins().store(flags, zero, dst_addr, 8);
        return;
    }

    if let Rvalue::Recover = rvalue {
        let dst_addr = lower_place_addr(dst, func, lctx, module, rt, backings, builder);
        let el = lctx.enum_layout_of(dst_ty);
        let payload_off = el.variant_field_offsets[1][0];
        let payload_addr = if payload_off == 0 {
            dst_addr
        } else {
            builder.ins().iadd_imm_s(dst_addr, payload_off as i64)
        };
        let fref = module.declare_func_in_func(rt.panic_recover, builder.func);
        let call = builder.ins().call(fref, &[payload_addr]);
        let ok_i8 = builder.inst_results(call)[0];
        let tag_i32 = builder.ins().uextend(types::I32, ok_i8);
        let flags = default_mem_flags(builder);
        builder.ins().store(flags, tag_i32, dst_addr, 0);
        return;
    }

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
                if layout.ptr_bitmap != 0 {
                    emit_write_barrier_range(
                        module,
                        rt,
                        None,
                        src_addr,
                        layout.size,
                        layout.ptr_bitmap,
                        builder,
                    );
                }
                copy_memory(builder, heap_ptr, src_addr, layout.size, layout.align);
            } else if let Some(val) =
                lower_scalar_operand(value, func, lctx, module, rt, backings, builder)
            {
                if layout.ptr_bitmap != 0 {
                    emit_write_barrier_scalar(module, rt, heap_ptr, val, builder);
                }
                let flags = default_mem_flags(builder);
                builder.ins().store(flags, val, heap_ptr, 0);
            }
            heap_ptr
        };
        if dst_is_heap {
            emit_write_barrier_scalar(module, rt, dst_addr, data_ptr, builder);
        }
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
        let ebm = builder.ins().iconst(types::I64, layout.ptr_bitmap as i64);
        let fref = module.declare_func_in_func(rt.slice_alloc, builder.func);
        builder
            .ins()
            .call(fref, &[esize, ealign, cap_val, ebm, dst_addr]);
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
        let ebm = builder.ins().iconst(types::I64, layout.ptr_bitmap as i64);
        let fref = module.declare_func_in_func(rt.slice_append, builder.func);
        builder
            .ins()
            .call(fref, &[slice_addr, elem_ptr, esize, ealign, ebm, dst_addr]);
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
                if dst_is_heap {
                    emit_write_barrier_scalar(module, rt, dst_addr, new_ptr, builder);
                }
                builder.ins().store(flags, new_ptr, dst_addr, 0);
                builder.ins().store(flags, new_len, dst_addr, 8);
                builder.ins().store(flags, new_cap, dst_addr, 16);
            }
            TyKind::String => {
                let bc_ref = module.declare_func_in_func(rt.slice_bounds_check, builder.func);
                builder.ins().call(bc_ref, &[lo, hi, len]);
                let new_ptr = builder.ins().iadd(ptr, lo);
                let new_len = builder.ins().isub(hi, lo);
                if dst_is_heap {
                    emit_write_barrier_scalar(module, rt, dst_addr, new_ptr, builder);
                }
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

    if let Rvalue::StdIntrinsic { kind, args } = rvalue {
        let ret_ty = kind.return_ty(lctx.types);
        if lctx.types.is_aggregate(ret_ty) {
            let dst_addr = lower_place_addr(dst, func, lctx, module, rt, backings, builder);
            call_std_intrinsic(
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
        let key_ptr = stage_operand_to_ptr(key, *key_ty, func, lctx, module, rt, backings, builder);
        let fref = module.declare_func_in_func(rt.map_get, builder.func);
        let call = builder.ins().call(fref, &[map_ptr, key_ptr, payload_addr]);
        let found_i8 = builder.inst_results(call)[0];
        let tag_i32 = builder.ins().uextend(types::I32, found_i8);
        let flags = default_mem_flags(builder);
        builder.ins().store(flags, tag_i32, dst_addr, 0);
        return;
    }

    if let Rvalue::ChanRecv { chan, elem_ty: _ } = rvalue {
        let dst_addr = lower_place_addr(dst, func, lctx, module, rt, backings, builder);
        let el = lctx.enum_layout_of(dst_ty);
        let payload_off = el.variant_field_offsets[1][0];
        let payload_addr = if payload_off == 0 {
            dst_addr
        } else {
            builder.ins().iadd_imm_s(dst_addr, payload_off as i64)
        };
        let ch_ptr = lower_scalar_operand(chan, func, lctx, module, rt, backings, builder)
            .expect("chan handle must be scalar");
        let fref = module.declare_func_in_func(rt.chan_recv, builder.func);
        let call = builder.ins().call(fref, &[ch_ptr, payload_addr]);
        let ok_i8 = builder.inst_results(call)[0];
        let tag_i32 = builder.ins().uextend(types::I32, ok_i8);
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
            let fl = lctx.layout_of(fty);
            if lctx.types.is_aggregate(fty) {
                let src_addr =
                    lower_aggregate_operand(op, func, lctx, module, rt, backings, builder);
                if dst_is_heap && fl.ptr_bitmap != 0 {
                    emit_write_barrier_range(
                        module,
                        rt,
                        Some(field_addr),
                        src_addr,
                        fl.size,
                        fl.ptr_bitmap,
                        builder,
                    );
                }
                copy_memory(builder, field_addr, src_addr, fl.size, fl.align);
            } else if let Some(val) =
                lower_scalar_operand(op, func, lctx, module, rt, backings, builder)
            {
                if dst_is_heap && fl.ptr_bitmap != 0 {
                    emit_write_barrier_scalar(module, rt, field_addr, val, builder);
                }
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
            let fl = lctx.layout_of(fty);
            if lctx.types.is_aggregate(fty) {
                let src_addr =
                    lower_aggregate_operand(op, func, lctx, module, rt, backings, builder);
                if dst_is_heap && fl.ptr_bitmap != 0 {
                    emit_write_barrier_range(
                        module,
                        rt,
                        Some(field_addr),
                        src_addr,
                        fl.size,
                        fl.ptr_bitmap,
                        builder,
                    );
                }
                copy_memory(builder, field_addr, src_addr, fl.size, fl.align);
            } else if let Some(val) =
                lower_scalar_operand(op, func, lctx, module, rt, backings, builder)
            {
                if dst_is_heap && fl.ptr_bitmap != 0 {
                    emit_write_barrier_scalar(module, rt, field_addr, val, builder);
                }
                let flags = default_mem_flags(builder);
                builder.ins().store(flags, val, field_addr, 0);
            }
        }
        return;
    }

    if lctx.types.is_aggregate(dst_ty) {
        match rvalue {
            Rvalue::Use(op) => {
                let layout = lctx.layout_of(dst_ty);
                let dst_addr = lower_place_addr(dst, func, lctx, module, rt, backings, builder);
                let src_addr =
                    lower_aggregate_operand(op, func, lctx, module, rt, backings, builder);
                if dst_is_heap && layout.ptr_bitmap != 0 {
                    emit_write_barrier_range(
                        module,
                        rt,
                        Some(dst_addr),
                        src_addr,
                        layout.size,
                        layout.ptr_bitmap,
                        builder,
                    );
                }
                copy_memory(builder, dst_addr, src_addr, layout.size, layout.align);
            }
            Rvalue::ZeroInit => {
                let layout = lctx.layout_of(dst_ty);
                let dst_addr = lower_place_addr(dst, func, lctx, module, rt, backings, builder);
                zero_memory(builder, dst_addr, layout.size);
            }
            _ => {}
        }
        return;
    }

    let val = lower_scalar_rvalue(rvalue, dst_ty, func, lctx, module, rt, backings, builder);
    if let Some(v) = val {
        let layout = lctx.layout_of(dst_ty);
        if dst.projections.is_empty() {
            if dst_is_heap && layout.ptr_bitmap != 0 {
                let addr = lower_local_addr(dst.base, backings, builder);
                emit_write_barrier_scalar(module, rt, addr, v, builder);
            }
            store_scalar_to_local(dst.base, v, backings, builder);
        } else {
            let addr = lower_place_addr(dst, func, lctx, module, rt, backings, builder);
            if dst_is_heap && layout.ptr_bitmap != 0 {
                emit_write_barrier_scalar(module, rt, addr, v, builder);
            }
            let flags = default_mem_flags(builder);
            builder.ins().store(flags, v, addr, 0);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn lower_scalar_rvalue<M: Module>(
    rvalue: &Rvalue,
    dst_ty: TyId,
    func: &MirFunction,
    lctx: &mut LowerCtx<'_>,
    module: &mut M,
    rt: &RuntimeIds,
    backings: &[LocalBacking],
    builder: &mut FunctionBuilder<'_>,
) -> Option<Value> {
    match rvalue {
        Rvalue::Use(op) => lower_scalar_operand(op, func, lctx, module, rt, backings, builder),
        Rvalue::ZeroInit => {
            let cty = clif_scalar_type(dst_ty, lctx.types)?;
            if cty == types::F32 {
                Some(builder.ins().f32const(0.0))
            } else if cty == types::F64 {
                Some(builder.ins().f64const(0.0))
            } else {
                Some(builder.ins().iconst(cty, 0))
            }
        }
        Rvalue::Cast {
            operand,
            src_ty,
            dst_ty,
        } => {
            let val = lower_scalar_operand(operand, func, lctx, module, rt, backings, builder)?;
            let src_clif = clif_scalar_type(*src_ty, lctx.types)?;
            let dst_clif = clif_scalar_type(*dst_ty, lctx.types)?;
            let src_is_float = lctx.types.is_float(*src_ty);
            let dst_is_float = lctx.types.is_float(*dst_ty);
            if src_clif == dst_clif && src_is_float == dst_is_float {
                return Some(val);
            }
            match (src_is_float, dst_is_float) {
                (true, true) => {
                    if dst_clif == types::F64 {
                        Some(builder.ins().fpromote(types::F64, val))
                    } else {
                        Some(builder.ins().fdemote(types::F32, val))
                    }
                }
                (false, true) => {
                    let src_unsigned = lctx.types.is_unsigned_int(*src_ty);
                    let wide = if src_clif.bits() < 64 {
                        if src_unsigned {
                            builder.ins().uextend(types::I64, val)
                        } else {
                            builder.ins().sextend(types::I64, val)
                        }
                    } else {
                        val
                    };
                    if src_unsigned {
                        Some(builder.ins().fcvt_from_uint(dst_clif, wide))
                    } else {
                        Some(builder.ins().fcvt_from_sint(dst_clif, wide))
                    }
                }
                (true, false) => {
                    let dst_unsigned = lctx.types.is_unsigned_int(*dst_ty);
                    let wide = if dst_unsigned {
                        builder.ins().fcvt_to_uint_sat(types::I64, val)
                    } else {
                        builder.ins().fcvt_to_sint_sat(types::I64, val)
                    };
                    if dst_clif.bits() < 64 {
                        Some(builder.ins().ireduce(dst_clif, wide))
                    } else {
                        Some(wide)
                    }
                }
                (false, false) => {
                    if dst_clif.bits() > src_clif.bits() {
                        if lctx.types.is_unsigned_int(*src_ty) {
                            Some(builder.ins().uextend(dst_clif, val))
                        } else {
                            Some(builder.ins().sextend(dst_clif, val))
                        }
                    } else {
                        Some(builder.ins().ireduce(dst_clif, val))
                    }
                }
            }
        }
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
        Rvalue::Len { target, target_ty } => match lctx.types.kind(*target_ty) {
            TyKind::Map(_, _) => {
                let map_ptr =
                    lower_scalar_operand(target, func, lctx, module, rt, backings, builder)?;
                let fref = module.declare_func_in_func(rt.map_len, builder.func);
                let call = builder.ins().call(fref, &[map_ptr]);
                Some(builder.inst_results(call)[0])
            }
            TyKind::Chan(_) => {
                let ch_ptr =
                    lower_scalar_operand(target, func, lctx, module, rt, backings, builder)?;
                let fref = module.declare_func_in_func(rt.chan_len, builder.func);
                let call = builder.ins().call(fref, &[ch_ptr]);
                Some(builder.inst_results(call)[0])
            }
            _ => {
                let addr =
                    lower_aggregate_operand(target, func, lctx, module, rt, backings, builder);
                let flags = default_mem_flags(builder);
                Some(builder.ins().load(types::I64, flags, addr, 8))
            }
        },
        Rvalue::Cap { target, target_ty } => {
            if matches!(lctx.types.kind(*target_ty), TyKind::Chan(_)) {
                let ch_ptr =
                    lower_scalar_operand(target, func, lctx, module, rt, backings, builder)?;
                let fref = module.declare_func_in_func(rt.chan_cap, builder.func);
                let call = builder.ins().call(fref, &[ch_ptr]);
                Some(builder.inst_results(call)[0])
            } else {
                let addr =
                    lower_aggregate_operand(target, func, lctx, module, rt, backings, builder);
                let flags = default_mem_flags(builder);
                Some(builder.ins().load(types::I64, flags, addr, 16))
            }
        }
        Rvalue::MapNew { key_ty, val_ty } => {
            let kl = lctx.layout_of(*key_ty);
            let vl = lctx.layout_of(*val_ty);
            let key_kind = if *key_ty == TyId::STRING { 1i64 } else { 0i64 };
            let ks = builder.ins().iconst(types::I64, kl.size as i64);
            let vs = builder.ins().iconst(types::I64, vl.size as i64);
            let kk = builder.ins().iconst(types::I64, key_kind);
            let vbm = builder.ins().iconst(types::I64, vl.ptr_bitmap as i64);
            let fref = module.declare_func_in_func(rt.map_new, builder.func);
            let call = builder.ins().call(fref, &[ks, vs, kk, vbm]);
            Some(builder.inst_results(call)[0])
        }
        Rvalue::ChanNew { elem_ty, cap } => {
            let el = lctx.layout_of(*elem_ty);
            let esize = builder.ins().iconst(types::I64, el.size as i64);
            let cap_val = lower_scalar_operand(cap, func, lctx, module, rt, backings, builder)
                .expect("chan cap must be scalar");
            let ebm = builder.ins().iconst(types::I64, el.ptr_bitmap as i64);
            let fref = module.declare_func_in_func(rt.chan_new, builder.func);
            let call = builder.ins().call(fref, &[esize, cap_val, ebm]);
            Some(builder.inst_results(call)[0])
        }
        Rvalue::Select { cases, has_default } => {
            // Each `MinkSelectCase` is 32 bytes:
            //   offset 0:  kind: u8 (0 = recv, 1 = send)
            //   offset 8:  ch: *mut u8
            //   offset 16: val_ptr: *mut u8
            //   offset 24: ok_out: *mut u8
            let n = cases.len();
            let cases_addr = if n == 0 {
                builder.ins().iconst(types::I64, 0)
            } else {
                let bytes = (n * 32) as u32;
                let slot = builder.create_sized_stack_slot(StackSlotData::new(
                    StackSlotKind::ExplicitSlot,
                    bytes,
                    3, // align 8
                ));
                let base = builder.ins().stack_addr(types::I64, slot, 0);
                let flags = default_mem_flags(builder);
                let zero64 = builder.ins().iconst(types::I64, 0);

                for (i, case) in cases.iter().enumerate() {
                    let off = (i * 32) as i32;
                    match case {
                        MirSelectCase::Recv { chan, dst, .. } => {
                            let ch_ptr = lower_scalar_operand(
                                chan, func, lctx, module, rt, backings, builder,
                            )
                            .expect("select chan must be scalar");
                            let (val_ptr, ok_out) = if let Some(lid) = dst {
                                let opt_ty = func.locals[lid.index()].ty;
                                let el = lctx.enum_layout_of(opt_ty);
                                let payload_off = el.variant_field_offsets[1][0];
                                let dst_addr = lower_local_addr(*lid, backings, builder);
                                // Zero 4-byte tag word so writing `u8` at byte 0 yields exact little-endian `u32` tag 0/1.
                                let z32 = builder.ins().iconst(types::I32, 0);
                                builder.ins().store(flags, z32, dst_addr, 0);
                                let p_addr = if payload_off == 0 {
                                    dst_addr
                                } else {
                                    builder.ins().iadd_imm_s(dst_addr, payload_off as i64)
                                };
                                (p_addr, dst_addr)
                            } else {
                                (zero64, zero64)
                            };
                            builder.ins().store(flags, zero64, base, off);
                            builder.ins().store(flags, ch_ptr, base, off + 8);
                            builder.ins().store(flags, val_ptr, base, off + 16);
                            builder.ins().store(flags, ok_out, base, off + 24);
                        }
                        MirSelectCase::Send {
                            chan,
                            value,
                            elem_ty,
                        } => {
                            let ch_ptr = lower_scalar_operand(
                                chan, func, lctx, module, rt, backings, builder,
                            )
                            .expect("select chan must be scalar");
                            let val_ptr = stage_operand_to_ptr(
                                value, *elem_ty, func, lctx, module, rt, backings, builder,
                            );
                            let kind_send = builder.ins().iconst(types::I64, 1);
                            builder.ins().store(flags, kind_send, base, off);
                            builder.ins().store(flags, ch_ptr, base, off + 8);
                            builder.ins().store(flags, val_ptr, base, off + 16);
                            builder.ins().store(flags, zero64, base, off + 24);
                        }
                    }
                }
                base
            };
            let num_val = builder.ins().iconst(types::I64, n as i64);
            let def_val = builder.ins().iconst(types::I8, i64::from(*has_default));
            let fref = module.declare_func_in_func(rt.select, builder.func);
            let call = builder.ins().call(fref, &[cases_addr, num_val, def_val]);
            Some(builder.inst_results(call)[0])
        }
        Rvalue::MacroIntrinsic { kind, args } => {
            call_macro_intrinsic(*kind, args, None, func, lctx, module, rt, backings, builder)
        }
        Rvalue::StdIntrinsic { kind, args } => {
            call_std_intrinsic(*kind, args, None, func, lctx, module, rt, backings, builder)
        }
        Rvalue::Aggregate(_)
        | Rvalue::EnumInit { .. }
        | Rvalue::MakeInterface { .. }
        | Rvalue::MakeClosure { .. }
        | Rvalue::MakeFnValue { .. }
        | Rvalue::Recover
        | Rvalue::StrLit(_)
        | Rvalue::StrConcat { .. }
        | Rvalue::SliceAlloc { .. }
        | Rvalue::SliceAppend { .. }
        | Rvalue::SliceSub { .. }
        | Rvalue::MapGet { .. }
        | Rvalue::ChanRecv { .. } => None,
        Rvalue::Unary { op, operand } => {
            let val = lower_scalar_operand(operand, func, lctx, module, rt, backings, builder)?;
            let op_ty = operand_ty(operand, func, lctx);
            match op {
                UnaryOp::Neg => {
                    if lctx.types.is_float(op_ty) {
                        Some(builder.ins().fneg(val))
                    } else {
                        Some(builder.ins().ineg(val))
                    }
                }
                UnaryOp::Not => {
                    let one = builder.ins().iconst(types::I8, 1);
                    Some(builder.ins().bxor(val, one))
                }
                UnaryOp::BitNot => Some(builder.ins().bnot(val)),
                UnaryOp::AddrOf | UnaryOp::Deref => None,
            }
        }
        Rvalue::Binary { op, lhs, rhs } => {
            let lv = lower_scalar_operand(lhs, func, lctx, module, rt, backings, builder)?;
            let rv = lower_scalar_operand(rhs, func, lctx, module, rt, backings, builder)?;
            let ty = operand_ty(lhs, func, lctx);
            if lctx.types.is_float(ty) {
                let result = match op {
                    BinaryOp::Add => builder.ins().fadd(lv, rv),
                    BinaryOp::Sub => builder.ins().fsub(lv, rv),
                    BinaryOp::Mul => builder.ins().fmul(lv, rv),
                    BinaryOp::Div => builder.ins().fdiv(lv, rv),
                    BinaryOp::Eq => builder.ins().fcmp(FloatCC::Equal, lv, rv),
                    BinaryOp::NotEq => builder.ins().fcmp(FloatCC::NotEqual, lv, rv),
                    BinaryOp::Lt => builder.ins().fcmp(FloatCC::LessThan, lv, rv),
                    BinaryOp::LtEq => builder.ins().fcmp(FloatCC::LessThanOrEqual, lv, rv),
                    BinaryOp::Gt => builder.ins().fcmp(FloatCC::GreaterThan, lv, rv),
                    BinaryOp::GtEq => builder.ins().fcmp(FloatCC::GreaterThanOrEqual, lv, rv),
                    _ => builder.ins().fadd(lv, rv),
                };
                return Some(result);
            }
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
                BinaryOp::BitAnd | BinaryOp::And => builder.ins().band(lv, rv),
                BinaryOp::BitOr | BinaryOp::Or => builder.ins().bor(lv, rv),
                BinaryOp::BitXor => builder.ins().bxor(lv, rv),
                BinaryOp::Shl => builder.ins().ishl(lv, rv),
                BinaryOp::Shr => {
                    if unsigned {
                        builder.ins().ushr(lv, rv)
                    } else {
                        builder.ins().sshr(lv, rv)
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
            };
            Some(result)
        }
    }
}

fn copy_memory(builder: &mut FunctionBuilder<'_>, dst: Value, src: Value, size: u32, _align: u32) {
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

#[allow(clippy::too_many_arguments)]
fn call_std_intrinsic<M: Module>(
    kind: StdIntrinsic,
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
    let param_tys = kind.param_tys(lctx.types);
    let ret_ty = kind.return_ty(lctx.types);

    let mut sig = Signature::new(call_conv);
    let mut call_args = Vec::with_capacity(args.len() + usize::from(sret_dst.is_some()));

    for (i, arg) in args.iter().enumerate() {
        let pty = param_tys[i];
        if lctx.types.is_aggregate(pty) {
            sig.params.push(AbiParam::new(types::I64));
            let addr = lower_aggregate_operand(arg, func, lctx, module, rt, backings, builder);
            call_args.push(addr);
        } else {
            let clif_ty =
                clif_scalar_type(pty, lctx.types).expect("std intrinsic scalar param type");
            sig.params.push(AbiParam::new(clif_ty));
            let val = lower_scalar_operand(arg, func, lctx, module, rt, backings, builder)
                .expect("std intrinsic scalar argument missing");
            call_args.push(val);
        }
    }

    if let Some(out_addr) = sret_dst {
        sig.params.push(AbiParam::new(types::I64));
        call_args.push(out_addr);
    } else if ret_ty != TyId::UNIT {
        let clif_ret =
            clif_scalar_type(ret_ty, lctx.types).expect("std intrinsic scalar return type");
        sig.returns.push(AbiParam::new(clif_ret));
    }

    let fid = module
        .declare_function(kind.symbol_name(), Linkage::Import, &sig)
        .expect("failed to declare std runtime intrinsic");
    let fref = module.declare_func_in_func(fid, builder.func);
    let call = builder.ins().call(fref, &call_args);
    if sret_dst.is_none() && ret_ty != TyId::UNIT {
        builder.inst_results(call).first().copied()
    } else {
        None
    }
}
