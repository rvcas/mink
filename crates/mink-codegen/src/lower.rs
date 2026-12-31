use std::collections::HashMap;

use cranelift_codegen::Context;
use cranelift_codegen::ir::condcodes::{FloatCC, IntCC};
use cranelift_codegen::ir::{
    AbiParam, AtomicRmwOp, Endianness, InstBuilder, MemFlagsData, Signature, SourceLoc, StackSlot,
    StackSlotData, StackSlotKind, TrapCode, Type, Value, types,
};
use cranelift_codegen::isa::{CallConv, TargetFrontendConfig};
use cranelift_codegen::settings::{self, Configurable};
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext, Variable};
use cranelift_module::{DataDescription, DataId, FuncId as ClifFuncId, Linkage, Module};
use mink_ast::{BinaryOp, UnaryOp};
use mink_diagnostics::{Diagnostic, DiagnosticBag};
use mink_mir::{
    GoTarget, MirExternFunc, MirFunction, MirGlobal, MirPackage, MirSelectCase, MirStmt, MirVtable,
    Operand, Place, PlaceBase, Projection, Rvalue, Terminator,
};
use mink_span::{SourceMap, Span};
use mink_types::{
    EnumDef, InterfaceDef, InterfaceId, InterfaceImpl, LocalId, MacroIntrinsic, NewtypeDef,
    StdIntrinsic, Storage, StructDef, TyId, TyKind, TypeArena, TypeLayout, enum_layout_of_cached,
    layout_fields_cached, layout_of_cached,
};
use target_lexicon::{Architecture, OperatingSystem, Triple};

use crate::dwarf::SourceLocTable;

pub use mink_types::LayoutCache;

/// Returns `(size_bytes, align_shift)` for the target's `mink_rt::MinkPanicFrame`
/// (`align = 1 << align_shift`).
///
/// Must stay in exact lockstep with `crates/mink-rt/src/panic.rs`.
pub fn panic_frame_layout(triple: &Triple) -> (u32, u8) {
    match (&triple.architecture, &triple.operating_system) {
        (Architecture::X86_64 | Architecture::X86_64h, OperatingSystem::Windows) => (272, 4),
        (Architecture::X86_64 | Architecture::X86_64h, _) => (88, 3),
        (Architecture::Aarch64(_), _) => (192, 4),
        // Conservative fallback for any other 64-bit target.
        _ => (272, 4),
    }
}

/// Enables Cranelift inline stack probing (4 KiB stride) so large stack frames cannot skip
/// over a goroutine stack's guard page on either `x86_64` or `aarch64`.
pub(crate) fn configure_probestack(flag_builder: &mut settings::Builder) {
    flag_builder
        .set("enable_probestack", "true")
        .expect("valid enable_probestack setting");
    flag_builder
        .set("probestack_strategy", "inline")
        .expect("valid probestack_strategy setting");
    flag_builder
        .set("probestack_size_log2", "12")
        .expect("valid probestack_size_log2 setting");
}

/// Preserves frame pointers (`rbp` on `x86_64`, `x29` on `aarch64`) in every compiled function
/// prologue/epilogue so `mink-rt` can deterministically walk Mink call stacks across OS threads,
/// goroutines, vtable trampolines, and closures.
pub(crate) fn configure_frame_pointers(flag_builder: &mut settings::Builder) {
    flag_builder
        .set("preserve_frame_pointers", "true")
        .expect("valid preserve_frame_pointers setting");
}

pub fn mangle_fn_name(name: &str) -> String {
    format!("mink_fn_{name}")
}

pub fn mangle_global_name(link_name: &str) -> String {
    format!("mink_glob_{link_name}")
}

pub fn clif_scalar_type(ty: TyId, types_arena: &TypeArena) -> Option<Type> {
    match types_arena.underlying_kind(ty) {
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
        // Aggregates (including string, slice, fixed arrays, 16-byte interface fat pointers,
        // and 16-byte fn fat pointers) are passed/returned by pointer.
        TyKind::String
        | TyKind::Slice(_)
        | TyKind::Array(_, _)
        | TyKind::Struct(_, _)
        | TyKind::Tuple(_)
        | TyKind::Enum(_, _)
        | TyKind::Newtype(_, _)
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

fn extern_abi_param(ty: TyId, types_arena: &TypeArena) -> Option<AbiParam> {
    match types_arena.underlying_kind(ty) {
        TyKind::Unit | TyKind::Error => None,
        TyKind::Bool | TyKind::U8 => Some(AbiParam::new(types::I8).uext()),
        TyKind::I8 => Some(AbiParam::new(types::I8).sext()),
        TyKind::U16 => Some(AbiParam::new(types::I16).uext()),
        TyKind::I16 => Some(AbiParam::new(types::I16).sext()),
        TyKind::I32 | TyKind::U32 => Some(AbiParam::new(types::I32)),
        TyKind::Int
        | TyKind::Uint
        | TyKind::I64
        | TyKind::U64
        | TyKind::IntVar(_)
        | TyKind::Ptr(_) => Some(AbiParam::new(types::I64)),
        TyKind::F32 => Some(AbiParam::new(types::F32)),
        TyKind::F64 | TyKind::FloatVar(_) => Some(AbiParam::new(types::F64)),
        other => unreachable!(
            "mink-sema must reject non-C-ABI type {other:?} in extern \"C\" declaration"
        ),
    }
}

/// Builds the platform-native C ABI Cranelift signature for an `extern "C"` function.
pub fn build_extern_signature(
    ef: &MirExternFunc,
    types_arena: &TypeArena,
    call_conv: CallConv,
) -> Signature {
    let mut sig = Signature::new(call_conv);
    for &pty in &ef.params {
        if let Some(param) = extern_abi_param(pty, types_arena) {
            sig.params.push(param);
        }
    }
    if let Some(ret) = extern_abi_param(ef.ret, types_arena) {
        sig.returns.push(ret);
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
    pub gc_stop_world: DataId,
    pub gc_mark_active: DataId,
    pub gc_collect: ClifFuncId,
    pub write_barrier: ClifFuncId,
    pub write_barrier_range: ClifFuncId,
    pub panic_enter: ClifFuncId,
    pub panic_leave: ClifFuncId,
    pub panic_raise: ClifFuncId,
    pub panic_recover: ClifFuncId,
    pub panic_rethrow: ClifFuncId,
    pub go_spawn: ClifFuncId,
    pub go_spawn_inline: ClifFuncId,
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
    pub data_ids: Vec<Option<DataId>>,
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

fn declare_rt_data<M: Module>(
    module: &mut M,
    name: &str,
    diagnostics: &mut DiagnosticBag,
) -> Option<DataId> {
    match module.declare_data(name, Linkage::Import, true, false) {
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
        gc_stop_world: declare_rt_data(module, "mink_rt_gc_stop_world", diagnostics)?,
        gc_mark_active: declare_rt_data(module, "mink_rt_gc_mark_active", diagnostics)?,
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
        go_spawn_inline: declare_rt_fn(
            module,
            cc,
            "mink_rt_go_spawn_inline",
            &[p, p, p, types::I64],
            None,
            diagnostics,
        )?,
    })
}

pub fn declare_all_functions<M: Module>(
    pkg: &MirPackage,
    module: &mut M,
    diagnostics: &mut DiagnosticBag,
) -> Option<Vec<Option<ClifFuncId>>> {
    let call_conv = module.isa().default_call_conv();
    let mut ids = Vec::with_capacity(pkg.functions.len());
    for func in &pkg.functions {
        let sig = build_signature(func, &pkg.types, call_conv);
        let (sym, linkage) = if pkg.pkg_init == Some(func.id) {
            ("mink_pkg_init".to_owned(), Linkage::Local)
        } else {
            (mangle_fn_name(&func.name), Linkage::Export)
        };
        match module.declare_function(&sym, linkage, &sig) {
            Ok(id) => ids.push(Some(id)),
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

pub(crate) fn declare_cgu_functions<M: Module>(
    pkg: &MirPackage,
    canonical_names: &[String],
    owned_funcs: &[usize],
    imported_funcs: &[usize],
    module: &mut M,
    diagnostics: &mut DiagnosticBag,
) -> Option<Vec<Option<ClifFuncId>>> {
    let call_conv = module.isa().default_call_conv();
    let mut ids = vec![None; pkg.functions.len()];
    for &idx in owned_funcs {
        let func = &pkg.functions[idx];
        let cname = &canonical_names[idx];
        let sig = build_signature(func, &pkg.types, call_conv);
        let (sym, linkage) = if pkg.pkg_init == Some(func.id) {
            ("mink_pkg_init".to_owned(), Linkage::Local)
        } else {
            (mangle_fn_name(cname), Linkage::Export)
        };
        match module.declare_function(&sym, linkage, &sig) {
            Ok(id) => ids[idx] = Some(id),
            Err(err) => {
                diagnostics.push(
                    Diagnostic::error(format!("failed to declare function `{cname}`: {err}"))
                        .with_code("E0300"),
                );
                return None;
            }
        }
    }
    for &idx in imported_funcs {
        let func = &pkg.functions[idx];
        let cname = &canonical_names[idx];
        let sig = build_signature(func, &pkg.types, call_conv);
        let sym = mangle_fn_name(cname);
        match module.declare_function(&sym, Linkage::Import, &sig) {
            Ok(id) => ids[idx] = Some(id),
            Err(err) => {
                diagnostics.push(
                    Diagnostic::error(format!(
                        "failed to import function `{cname}` across CGU boundary: {err}"
                    ))
                    .with_code("E0300"),
                );
                return None;
            }
        }
    }
    Some(ids)
}

fn is_reserved_mink_symbol(name: &str, has_mink_main: bool) -> bool {
    name.starts_with("mink_rt_")
        || name.starts_with("mink_macro_")
        || name.starts_with("mink_fn_")
        || name.starts_with("mink_glob_")
        || name.starts_with("mink_tramp_")
        || name.starts_with("mink_go_thunk_")
        || name.starts_with("mink_extern_wrap_")
        || name.starts_with("__mink_")
        || name.starts_with("__vtable_")
        || name == "mink_pkg_init"
        || (has_mink_main && name == "main")
}

/// Validates all `MirPackage.extern_funcs` names, reserved-symbol collisions, and cross-package
/// signature compatibility before module/JIT symbol resolution.
///
/// Emits:
/// - `E0316`: empty or interior-NUL C symbol name.
/// - `E0313`: reserved Mink runtime/compiler symbol name, OR conflicting Cranelift signatures
///   for two `extern "C"` declarations binding the same C symbol name.
pub(crate) fn validate_extern_funcs(
    pkg: &MirPackage,
    call_conv: CallConv,
    diagnostics: &mut DiagnosticBag,
) -> bool {
    if pkg.extern_funcs.is_empty() {
        return true;
    }
    let has_mink_main = pkg
        .functions
        .iter()
        .any(|f| f.name == "main" && Some(f.id) != pkg.pkg_init);
    let mut seen: HashMap<&str, (Signature, Span)> = HashMap::with_capacity(pkg.extern_funcs.len());
    let mut ok = true;

    for ef in &pkg.extern_funcs {
        if ef.c_link_name.is_empty() || ef.c_link_name.contains('\0') {
            diagnostics.push(
                Diagnostic::error(format!(
                    "invalid extern \"C\" symbol name `{}`",
                    ef.c_link_name.escape_default()
                ))
                .with_code("E0316")
                .with_label(
                    ef.span,
                    "C symbol name must be non-empty and contain no NUL bytes",
                ),
            );
            ok = false;
            continue;
        }
        if is_reserved_mink_symbol(&ef.c_link_name, has_mink_main) {
            diagnostics.push(
                Diagnostic::error(format!(
                    "extern \"C\" symbol `{}` is reserved by the Mink runtime or compiler",
                    ef.c_link_name
                ))
                .with_code("E0313")
                .with_label(ef.span, "cannot bind reserved Mink internal symbol name"),
            );
            ok = false;
            continue;
        }
        let sig = build_extern_signature(ef, &pkg.types, call_conv);
        if let Some((prev_sig, prev_span)) = seen.get(ef.c_link_name.as_str()) {
            if *prev_sig != sig {
                let mut diag = Diagnostic::error(format!(
                    "conflicting extern \"C\" declarations for C symbol `{}`",
                    ef.c_link_name
                ))
                .with_code("E0313")
                .with_label(
                    ef.span,
                    format!("declared here with C ABI signature `{sig}`"),
                );
                if !prev_span.is_dummy() {
                    diag = diag.with_secondary_label(
                        *prev_span,
                        format!("previously declared here with C ABI signature `{prev_sig}`"),
                    );
                }
                diagnostics.push(diag);
                ok = false;
            }
        } else {
            seen.insert(ef.c_link_name.as_str(), (sig, ef.span));
        }
    }
    ok
}

/// Declares all `extern "C"` functions with `Linkage::Import`, unmangled `c_link_name`, and
/// `module.isa().default_call_conv()`. MUST be called strictly AFTER `declare_runtime_helpers`.
///
/// Deduplicates `ClifFuncId`s when multiple packages declare the same C symbol with matching
/// Cranelift signatures (including pointer equivalence like `*u8` vs `*MyStruct`, both `I64`).
pub fn declare_all_extern_funcs<M: Module>(
    pkg: &MirPackage,
    module: &mut M,
    diagnostics: &mut DiagnosticBag,
) -> Option<Vec<Option<ClifFuncId>>> {
    if pkg.extern_funcs.is_empty() {
        return Some(Vec::new());
    }
    let call_conv = module.isa().default_call_conv();
    if !validate_extern_funcs(pkg, call_conv, diagnostics) {
        return None;
    }

    let mut ids = Vec::with_capacity(pkg.extern_funcs.len());
    let mut by_name: HashMap<&str, ClifFuncId> = HashMap::with_capacity(pkg.extern_funcs.len());
    for ef in &pkg.extern_funcs {
        if let Some(&existing) = by_name.get(ef.c_link_name.as_str()) {
            ids.push(Some(existing));
            continue;
        }
        let sig = build_extern_signature(ef, &pkg.types, call_conv);
        match module.declare_function(&ef.c_link_name, Linkage::Import, &sig) {
            Ok(id) => {
                by_name.insert(ef.c_link_name.as_str(), id);
                ids.push(Some(id));
            }
            Err(err) => {
                diagnostics.push(
                    Diagnostic::error(format!(
                        "failed to declare extern \"C\" symbol `{}`: {err}",
                        ef.c_link_name
                    ))
                    .with_code("E0313")
                    .with_label(ef.span, "incompatible C symbol declaration"),
                );
                return None;
            }
        }
    }
    Some(ids)
}

pub(crate) fn declare_cgu_extern_funcs<M: Module>(
    pkg: &MirPackage,
    imported_externs: &[usize],
    module: &mut M,
    diagnostics: &mut DiagnosticBag,
) -> Option<Vec<Option<ClifFuncId>>> {
    if pkg.extern_funcs.is_empty() {
        return Some(Vec::new());
    }
    let call_conv = module.isa().default_call_conv();
    let mut ids = vec![None; pkg.extern_funcs.len()];
    let mut by_name: HashMap<&str, ClifFuncId> = HashMap::with_capacity(imported_externs.len());
    for &idx in imported_externs {
        let ef = &pkg.extern_funcs[idx];
        if let Some(&existing) = by_name.get(ef.c_link_name.as_str()) {
            ids[idx] = Some(existing);
            continue;
        }
        let sig = build_extern_signature(ef, &pkg.types, call_conv);
        match module.declare_function(&ef.c_link_name, Linkage::Import, &sig) {
            Ok(id) => {
                by_name.insert(ef.c_link_name.as_str(), id);
                ids[idx] = Some(id);
            }
            Err(err) => {
                diagnostics.push(
                    Diagnostic::error(format!(
                        "failed to declare extern \"C\" symbol `{}`: {err}",
                        ef.c_link_name
                    ))
                    .with_code("E0313")
                    .with_label(ef.span, "incompatible C symbol declaration"),
                );
                return None;
            }
        }
    }
    Some(ids)
}

pub fn declare_all_globals<M: Module>(
    pkg: &MirPackage,
    module: &mut M,
    diagnostics: &mut DiagnosticBag,
) -> Option<Vec<Option<DataId>>> {
    let mut ids = Vec::with_capacity(pkg.globals.len());
    for g in &pkg.globals {
        let sym = mangle_global_name(&g.link_name);
        // writable = true (mutable .bss/data), tls = false (process-global)
        match module.declare_data(&sym, Linkage::Local, true, false) {
            Ok(id) => ids.push(Some(id)),
            Err(err) => {
                diagnostics.push(
                    Diagnostic::error(format!("failed to declare global `{}`: {err}", g.link_name))
                        .with_code("E0300"),
                );
                return None;
            }
        }
    }
    Some(ids)
}

pub(crate) fn declare_cgu_globals<M: Module>(
    pkg: &MirPackage,
    owned_globals: &[usize],
    imported_globals: &[usize],
    module: &mut M,
    diagnostics: &mut DiagnosticBag,
) -> Option<Vec<Option<DataId>>> {
    let mut ids = vec![None; pkg.globals.len()];
    for &idx in owned_globals {
        let g = &pkg.globals[idx];
        let sym = mangle_global_name(&g.link_name);
        match module.declare_data(&sym, Linkage::Export, true, false) {
            Ok(id) => ids[idx] = Some(id),
            Err(err) => {
                diagnostics.push(
                    Diagnostic::error(format!("failed to declare global `{}`: {err}", g.link_name))
                        .with_code("E0300"),
                );
                return None;
            }
        }
    }
    for &idx in imported_globals {
        let g = &pkg.globals[idx];
        let sym = mangle_global_name(&g.link_name);
        match module.declare_data(&sym, Linkage::Import, true, false) {
            Ok(id) => ids[idx] = Some(id),
            Err(err) => {
                diagnostics.push(
                    Diagnostic::error(format!(
                        "failed to import global `{}` across CGU boundary: {err}",
                        g.link_name
                    ))
                    .with_code("E0300"),
                );
                return None;
            }
        }
    }
    Some(ids)
}

pub fn define_all_globals<M: Module>(
    pkg: &MirPackage,
    module: &mut M,
    global_ids: &[Option<DataId>],
    diagnostics: &mut DiagnosticBag,
) -> Option<()> {
    let all_indices: Vec<usize> = (0..pkg.globals.len()).collect();
    define_cgu_globals(pkg, &all_indices, module, global_ids, diagnostics)
}

pub(crate) fn define_cgu_globals<M: Module>(
    pkg: &MirPackage,
    owned_globals: &[usize],
    module: &mut M,
    global_ids: &[Option<DataId>],
    diagnostics: &mut DiagnosticBag,
) -> Option<()> {
    for &idx in owned_globals {
        let g = &pkg.globals[idx];
        let data_id = global_ids[idx].expect("owned global must be declared");
        let mut desc = DataDescription::new();
        desc.set_align(u64::from(g.layout.align.max(1)));
        desc.define_zeroinit((g.layout.size as usize).max(1));
        if let Err(err) = module.define_data(data_id, &desc) {
            diagnostics.push(
                Diagnostic::error(format!("failed to define global `{}`: {err}", g.link_name))
                    .with_code("E0302"),
            );
            return None;
        }
    }
    Some(())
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
        data_ids.push(Some(data_id));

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

pub(crate) fn declare_cgu_vtables<M: Module>(
    pkg: &MirPackage,
    owns_vtables: bool,
    sorted_vtable_indices: &[usize],
    module: &mut M,
    diagnostics: &mut DiagnosticBag,
) -> Option<VtableIds> {
    let call_conv = module.isa().default_call_conv();
    let mut data_ids = vec![None; pkg.vtables.len()];
    let mut trampoline_ids = if owns_vtables {
        vec![Vec::new(); pkg.vtables.len()]
    } else {
        Vec::new()
    };

    if owns_vtables {
        for &vt_idx in sorted_vtable_indices {
            let vt = &pkg.vtables[vt_idx];
            let data_id = match module.declare_data(&vt.name, Linkage::Export, false, false) {
                Ok(id) => id,
                Err(err) => {
                    diagnostics.push(
                        Diagnostic::error(format!("failed to declare vtable `{}`: {err}", vt.name))
                            .with_code("E0300"),
                    );
                    return None;
                }
            };
            data_ids[vt_idx] = Some(data_id);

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
            trampoline_ids[vt_idx] = tramps;
        }
    } else {
        for &vt_idx in sorted_vtable_indices {
            let vt = &pkg.vtables[vt_idx];
            let data_id = match module.declare_data(&vt.name, Linkage::Import, false, false) {
                Ok(id) => id,
                Err(err) => {
                    diagnostics.push(
                        Diagnostic::error(format!(
                            "failed to import vtable `{}` across CGU boundary: {err}",
                            vt.name
                        ))
                        .with_code("E0300"),
                    );
                    return None;
                }
            };
            data_ids[vt_idx] = Some(data_id);
        }
    }

    Some(VtableIds {
        data_ids,
        trampoline_ids,
    })
}

/// Defines every vtable trampoline function and read-only vtable data object in `module`.
#[allow(clippy::too_many_arguments)]
pub fn define_all_vtables<M: Module>(
    pkg: &mut MirPackage,
    func_may_safepoint: &[bool],
    module: &mut M,
    func_ids: &[Option<ClifFuncId>],
    vtable_ids: &VtableIds,
    rt: &RuntimeIds,
    layout_cache: &mut LayoutCache,
    ctx: &mut Context,
    fb_ctx: &mut FunctionBuilderContext,
    diagnostics: &mut DiagnosticBag,
) -> Option<()> {
    let all_indices: Vec<usize> = (0..pkg.vtables.len()).collect();
    define_cgu_vtables(
        pkg,
        &all_indices,
        func_may_safepoint,
        module,
        func_ids,
        vtable_ids,
        rt,
        layout_cache,
        ctx,
        fb_ctx,
        diagnostics,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn define_cgu_vtables<M: Module>(
    pkg: &mut MirPackage,
    sorted_vtable_indices: &[usize],
    func_may_safepoint: &[bool],
    module: &mut M,
    func_ids: &[Option<ClifFuncId>],
    vtable_ids: &VtableIds,
    rt: &RuntimeIds,
    layout_cache: &mut LayoutCache,
    ctx: &mut Context,
    fb_ctx: &mut FunctionBuilderContext,
    diagnostics: &mut DiagnosticBag,
) -> Option<()> {
    if vtable_ids.trampoline_ids.is_empty() {
        return Some(());
    }
    let call_conv = module.isa().default_call_conv();

    for &vt_idx in sorted_vtable_indices {
        let vt: MirVtable = pkg.vtables[vt_idx].clone();
        let mut desc = DataDescription::new();
        desc.set_align(8);
        let total_slots = vt.methods.len() + vt.super_vtables.len();
        desc.define_zeroinit((total_slots * 8).max(8));

        // 1. Own method trampolines at byte offsets 0 .. M*8 (backwards-compatible layout).
        for (m_idx, &target_mono) in vt.methods.iter().enumerate() {
            let tramp_id = vtable_ids.trampoline_ids[vt_idx][m_idx];
            ctx.clear();
            lower_vtable_trampoline(
                &vt,
                m_idx as u32,
                target_mono,
                func_may_safepoint[target_mono.index()],
                pkg,
                module,
                func_ids,
                rt,
                layout_cache,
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

        // 2. Transitive super-vtable data relocations at byte offsets M*8 .. (M+S)*8.
        for (s_idx, &super_vt_id) in vt.super_vtables.iter().enumerate() {
            let super_data_id =
                vtable_ids.data_ids[super_vt_id.index()].expect("super-vtable must be declared");
            let super_gv = module.declare_data_in_data(super_data_id, &mut desc);
            let byte_off = ((vt.methods.len() + s_idx) * 8) as u32;
            desc.write_data_addr(byte_off, super_gv, 0);
        }

        let vt_data_id = vtable_ids.data_ids[vt_idx].expect("vtable data must be declared");
        if let Err(err) = module.define_data(vt_data_id, &desc) {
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
    target_may_safepoint: bool,
    pkg: &mut MirPackage,
    module: &mut M,
    func_ids: &[Option<ClifFuncId>],
    rt: &RuntimeIds,
    layout_cache: &mut LayoutCache,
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
        Some(layout_of_cached(
            vt.concrete_ty,
            &mut pkg.types,
            &pkg.structs,
            &pkg.enums,
            &pkg.newtypes,
            &pkg.impls,
            layout_cache,
        ))
    } else {
        None
    };

    let target_config = module.target_config();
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

    let mut has_tramp_gc_frame = false;
    // Adapt `data_ptr` to the concrete method's receiver ABI (`*self` vs aggregate `self` vs scalar `self`).
    if target_takes_ptr {
        call_args.push(data_ptr);
    } else if let Some(layout) = concrete_layout {
        let slot = create_stack_slot(&mut builder, &layout);
        let dst_addr = builder.ins().stack_addr(types::I64, slot, 0);
        copy_memory(
            &mut builder,
            target_config,
            dst_addr,
            data_ptr,
            layout.size,
            layout.align,
        );
        if target_may_safepoint && layout.has_pointers() {
            emit_gc_frame_push_slots(module, rt, &[(slot, layout)], &mut builder);
            has_tramp_gc_frame = true;
        }
        call_args.push(dst_addr);
    } else if let Some(scalar_ty) = concrete_scalar {
        let flags = default_mem_flags(&mut builder);
        let val = builder.ins().load(scalar_ty, flags, data_ptr, 0);
        call_args.push(val);
    }

    // Forward all remaining method parameters verbatim.
    call_args.extend_from_slice(&incoming[cursor..]);

    let target_fid = func_ids[target_mono.index()].expect("vtable target fn must be declared");
    let target_ref = module.declare_func_in_func(target_fid, builder.func);
    let call = builder.ins().call(target_ref, &call_args);
    let ret_val = if !ret_is_agg {
        builder.inst_results(call).first().copied()
    } else {
        None
    };
    if has_tramp_gc_frame {
        let pop_ref = module.declare_func_in_func(rt.gc_pop_frame, builder.func);
        builder.ins().call(pop_ref, &[]);
    }
    if let Some(res) = ret_val {
        builder.ins().return_(&[res]);
    } else {
        builder.ins().return_(&[]);
    }

    builder.finalize(target_config);
}

/// Emits a `MinkGcFrame` registering already-initialized stack slots and pushes it via
/// `mink_rt_gc_push_frame` (used by vtable trampolines and goroutine thunks for aggregate copy slots).
fn emit_gc_frame_push_slots<M: Module>(
    module: &mut M,
    rt: &RuntimeIds,
    roots: &[(StackSlot, TypeLayout)],
    builder: &mut FunctionBuilder<'_>,
) {
    let frame_bytes = (16 + roots.len() * 16) as u32;
    let frame_slot = builder.create_sized_stack_slot(StackSlotData::new(
        StackSlotKind::ExplicitSlot,
        frame_bytes,
        3, // align 8
    ));
    let frame_addr = builder.ins().stack_addr(types::I64, frame_slot, 0);
    let flags = default_mem_flags(builder);
    let zero = builder.ins().iconst(types::I64, 0);
    let count_val = builder.ins().iconst(types::I64, roots.len() as i64);
    builder.ins().store(flags, zero, frame_addr, 0);
    builder.ins().store(flags, count_val, frame_addr, 8);
    for (i, (slot, rlayout)) in roots.iter().enumerate() {
        let slot_addr = builder.ins().stack_addr(types::I64, *slot, 0);
        let desc_addr = emit_type_desc_ptr(module, rlayout, builder);
        let entry_off = 16 + (i as i32) * 16;
        builder.ins().store(flags, slot_addr, frame_addr, entry_off);
        builder
            .ins()
            .store(flags, desc_addr, frame_addr, entry_off + 8);
    }
    let push_ref = module.declare_func_in_func(rt.gc_push_frame, builder.func);
    builder.ins().call(push_ref, &[frame_addr]);
}

pub(crate) fn compute_pack_layout(
    arg_tys: &[TyId],
    types_arena: &mut TypeArena,
    structs: &[StructDef],
    enums: &[EnumDef],
    newtypes: &[NewtypeDef],
    impls: &[InterfaceImpl],
    layout_cache: &mut LayoutCache,
) -> TypeLayout {
    layout_fields_cached(
        arg_tys,
        types_arena,
        structs,
        enums,
        newtypes,
        impls,
        layout_cache,
    )
}

pub fn declare_all_fn_wrappers<M: Module>(
    pkg: &MirPackage,
    module: &mut M,
    diagnostics: &mut DiagnosticBag,
) -> Option<FnWrapperIds> {
    let all_funcs: Vec<usize> = (0..pkg.functions.len()).collect();
    declare_fn_wrappers_for_funcs(pkg, &all_funcs, None, None, module, diagnostics)
}

pub(crate) fn declare_cgu_fn_wrappers<M: Module>(
    pkg: &MirPackage,
    canonical_names: &[String],
    owned_funcs: &[usize],
    cgu_id: &str,
    module: &mut M,
    diagnostics: &mut DiagnosticBag,
) -> Option<FnWrapperIds> {
    declare_fn_wrappers_for_funcs(
        pkg,
        owned_funcs,
        Some(cgu_id),
        Some(canonical_names),
        module,
        diagnostics,
    )
}

fn declare_fn_wrappers_for_funcs<M: Module>(
    pkg: &MirPackage,
    func_indices: &[usize],
    cgu_id: Option<&str>,
    canonical_names: Option<&[String]>,
    module: &mut M,
    diagnostics: &mut DiagnosticBag,
) -> Option<FnWrapperIds> {
    let call_conv = module.isa().default_call_conv();
    let mut by_func = HashMap::new();
    let mut list = Vec::new();

    for &func_idx in func_indices {
        let func = &pkg.functions[func_idx];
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
                    let name = match cgu_id {
                        Some(cid) => {
                            let target_name = canonical_names
                                .map(|names| names[target.index()].as_str())
                                .unwrap_or(target_fn.name.as_str());
                            format!("mink_fn_wrap_{cid}_{target_name}")
                        }
                        None => format!("mink_fn_wrap_{}", target.0),
                    };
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
    func_ids: &[Option<ClifFuncId>],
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
        let target_fid = func_ids[target.index()].expect("fn wrapper target must be declared");
        let target_ref = module.declare_func_in_func(target_fid, builder.func);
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
    layout_cache: &mut LayoutCache,
    diagnostics: &mut DiagnosticBag,
) -> Option<GoThunkIds> {
    let all_funcs: Vec<usize> = (0..pkg.functions.len()).collect();
    declare_go_thunks_for_funcs(pkg, &all_funcs, None, module, layout_cache, diagnostics)
}

pub(crate) fn declare_cgu_go_thunks<M: Module>(
    pkg: &mut MirPackage,
    owned_funcs: &[usize],
    cgu_id: &str,
    module: &mut M,
    layout_cache: &mut LayoutCache,
    diagnostics: &mut DiagnosticBag,
) -> Option<GoThunkIds> {
    declare_go_thunks_for_funcs(
        pkg,
        owned_funcs,
        Some(cgu_id),
        module,
        layout_cache,
        diagnostics,
    )
}

fn declare_go_thunks_for_funcs<M: Module>(
    pkg: &mut MirPackage,
    func_indices: &[usize],
    cgu_id: Option<&str>,
    module: &mut M,
    layout_cache: &mut LayoutCache,
    diagnostics: &mut DiagnosticBag,
) -> Option<GoThunkIds> {
    let call_conv = module.isa().default_call_conv();
    let mut by_site = HashMap::new();
    let mut specs = Vec::new();
    let mut thunk_counter = 0usize;

    for &func_idx in func_indices {
        let bb_count = pkg.functions[func_idx].blocks.len();
        for bb_idx in 0..bb_count {
            let stmt_count = pkg.functions[func_idx].blocks[bb_idx].stmts.len();
            for stmt_idx in 0..stmt_count {
                let go_info = match &pkg.functions[func_idx].blocks[bb_idx].stmts[stmt_idx] {
                    MirStmt::GoSpawn {
                        target: GoTarget::Indirect { ret_ty, .. },
                        arg_tys,
                        ..
                    } if arg_tys.is_empty() && *ret_ty == TyId::UNIT => None,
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
                    let pack_layout = compute_pack_layout(
                        &full_tys,
                        &mut pkg.types,
                        &pkg.structs,
                        &pkg.enums,
                        &pkg.newtypes,
                        &pkg.impls,
                        layout_cache,
                    );
                    if pack_layout.size_overflowed
                        || pack_layout.gc_bitmap_truncated
                        || pack_layout.layout_aborted
                    {
                        let msg = if pack_layout.size_overflowed {
                            format!(
                                "goroutine argument pack exceeds maximum supported size ({} bytes)",
                                i32::MAX
                            )
                        } else if pack_layout.gc_bitmap_truncated {
                            format!(
                                "pointer-bearing goroutine argument pack exceeds maximum GC-traceable size ({} bytes)",
                                mink_types::MAX_GC_TRACEABLE_BYTES
                            )
                        } else {
                            "goroutine argument pack exceeds maximum layout recursion depth"
                                .to_owned()
                        };
                        diagnostics.push(Diagnostic::error(msg).with_code("E0403"));
                        return None;
                    }
                    let mut sig = Signature::new(call_conv);
                    sig.params.push(AbiParam::new(types::I64));
                    let name = match cgu_id {
                        Some(cid) => format!("mink_go_thunk_{cid}_{thunk_counter}"),
                        None => format!("mink_go_thunk_{thunk_counter}"),
                    };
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
    func_may_safepoint: &[bool],
    module: &mut M,
    func_ids: &[Option<ClifFuncId>],
    go_thunks: &GoThunkIds,
    rt: &RuntimeIds,
    layout_cache: &mut LayoutCache,
    ctx: &mut Context,
    fb_ctx: &mut FunctionBuilderContext,
    diagnostics: &mut DiagnosticBag,
) -> Option<()> {
    let call_conv = module.isa().default_call_conv();
    let target_config = module.target_config();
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
        let mut thunk_gc_roots: Vec<(StackSlot, TypeLayout)> = Vec::new();

        match &spec.kind {
            GoThunkKind::Direct(callee) => {
                let callee_may_safepoint = func_may_safepoint[callee.index()];
                let ret_ty = pkg.functions[callee.index()].return_ty;
                let mut call_args = Vec::new();
                if pkg.types.is_aggregate(ret_ty) {
                    let rlayout = layout_of_cached(
                        ret_ty,
                        &mut pkg.types,
                        &pkg.structs,
                        &pkg.enums,
                        &pkg.newtypes,
                        &pkg.impls,
                        layout_cache,
                    );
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
                        let alayout = layout_of_cached(
                            aty,
                            &mut pkg.types,
                            &pkg.structs,
                            &pkg.enums,
                            &pkg.newtypes,
                            &pkg.impls,
                            layout_cache,
                        );
                        let slot = create_stack_slot(&mut builder, &alayout);
                        let dst_addr = builder.ins().stack_addr(types::I64, slot, 0);
                        copy_memory(
                            &mut builder,
                            target_config,
                            dst_addr,
                            field_addr,
                            alayout.size,
                            alayout.align,
                        );
                        if callee_may_safepoint && alayout.has_pointers() {
                            thunk_gc_roots.push((slot, alayout));
                        }
                        call_args.push(dst_addr);
                    } else if let Some(cty) = clif_scalar_type(aty, &pkg.types) {
                        let val = builder.ins().load(cty, flags, field_addr, 0);
                        call_args.push(val);
                    }
                }
                if !thunk_gc_roots.is_empty() {
                    emit_gc_frame_push_slots(module, rt, &thunk_gc_roots, &mut builder);
                }
                let callee_fid =
                    func_ids[callee.index()].expect("go direct callee must be declared");
                let target_ref = module.declare_func_in_func(callee_fid, builder.func);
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
                    let rlayout = layout_of_cached(
                        ret_ty,
                        &mut pkg.types,
                        &pkg.structs,
                        &pkg.enums,
                        &pkg.newtypes,
                        &pkg.impls,
                        layout_cache,
                    );
                    let scratch = create_stack_slot(&mut builder, &rlayout);
                    let sret_addr = builder.ins().stack_addr(types::I64, scratch, 0);
                    call_args.push(sret_addr);
                }
                call_args.push(data_ptr);
                for (i, &aty) in spec.arg_tys.iter().enumerate().skip(1) {
                    let off = spec.pack_layout.field_offsets[i] as i64;
                    let field_addr = builder.ins().iadd_imm_s(pack_ptr, off);
                    if pkg.types.is_aggregate(aty) {
                        let alayout = layout_of_cached(
                            aty,
                            &mut pkg.types,
                            &pkg.structs,
                            &pkg.enums,
                            &pkg.newtypes,
                            &pkg.impls,
                            layout_cache,
                        );
                        let slot = create_stack_slot(&mut builder, &alayout);
                        let dst_addr = builder.ins().stack_addr(types::I64, slot, 0);
                        copy_memory(
                            &mut builder,
                            target_config,
                            dst_addr,
                            field_addr,
                            alayout.size,
                            alayout.align,
                        );
                        if alayout.has_pointers() {
                            thunk_gc_roots.push((slot, alayout));
                        }
                        call_args.push(dst_addr);
                    } else if let Some(cty) = clif_scalar_type(aty, &pkg.types) {
                        let val = builder.ins().load(cty, flags, field_addr, 0);
                        call_args.push(val);
                    }
                }
                if !thunk_gc_roots.is_empty() {
                    emit_gc_frame_push_slots(module, rt, &thunk_gc_roots, &mut builder);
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
                    let rlayout = layout_of_cached(
                        *ret_ty,
                        &mut pkg.types,
                        &pkg.structs,
                        &pkg.enums,
                        &pkg.newtypes,
                        &pkg.impls,
                        layout_cache,
                    );
                    let scratch = create_stack_slot(&mut builder, &rlayout);
                    let sret_addr = builder.ins().stack_addr(types::I64, scratch, 0);
                    call_args.push(sret_addr);
                }
                for (i, &aty) in spec.arg_tys.iter().enumerate().skip(1) {
                    let off = spec.pack_layout.field_offsets[i] as i64;
                    let field_addr = builder.ins().iadd_imm_s(pack_ptr, off);
                    if pkg.types.is_aggregate(aty) {
                        let alayout = layout_of_cached(
                            aty,
                            &mut pkg.types,
                            &pkg.structs,
                            &pkg.enums,
                            &pkg.newtypes,
                            &pkg.impls,
                            layout_cache,
                        );
                        let slot = create_stack_slot(&mut builder, &alayout);
                        let dst_addr = builder.ins().stack_addr(types::I64, slot, 0);
                        copy_memory(
                            &mut builder,
                            target_config,
                            dst_addr,
                            field_addr,
                            alayout.size,
                            alayout.align,
                        );
                        if alayout.has_pointers() {
                            thunk_gc_roots.push((slot, alayout));
                        }
                        call_args.push(dst_addr);
                    } else if let Some(cty) = clif_scalar_type(aty, &pkg.types) {
                        let val = builder.ins().load(cty, flags, field_addr, 0);
                        call_args.push(val);
                    }
                }
                if !thunk_gc_roots.is_empty() {
                    emit_gc_frame_push_slots(module, rt, &thunk_gc_roots, &mut builder);
                }
                builder.ins().call_indirect(sig_ref, fn_ptr, &call_args);
            }
        }

        if !thunk_gc_roots.is_empty() {
            let pop_ref = module.declare_func_in_func(rt.gc_pop_frame, builder.func);
            builder.ins().call(pop_ref, &[]);
        }
        builder.ins().return_(&[]);
        builder.finalize(target_config);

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
    /// GC-rooted scalar pointer local cached in an SSA register and mirrored to `StackSlot`.
    RootedReg(Variable, StackSlot),
    Stack(StackSlot),
    /// Non-address-taken slice local whose `(ptr, len, cap)` are cached in SSA registers and
    /// mirrored to `slot` (which is registered as a GC root when live across safepoints).
    RootedSlice {
        slot: StackSlot,
        ptr: Variable,
        len: Variable,
        cap: Variable,
    },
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
    newtypes: &'a [NewtypeDef],
    interfaces: &'a [InterfaceDef],
    impls: &'a [InterfaceImpl],
    globals: &'a [MirGlobal],
    global_data_ids: &'a [Option<DataId>],
    extern_funcs: &'a [MirExternFunc],
    functions: &'a [MirFunction],
    layout_cache: &'a mut LayoutCache,
}

impl<'a> LowerCtx<'a> {
    fn layout_of(&mut self, ty: TyId) -> TypeLayout {
        let layout = layout_of_cached(
            ty,
            self.types,
            self.structs,
            self.enums,
            self.newtypes,
            self.impls,
            self.layout_cache,
        );
        debug_assert!(
            !layout.layout_aborted,
            "mink-codegen encountered aborted layout for {ty:?}"
        );
        layout
    }

    fn enum_layout_of(&mut self, ty: TyId) -> mink_types::EnumLayout {
        let layout = enum_layout_of_cached(
            ty,
            self.types,
            self.structs,
            self.enums,
            self.newtypes,
            self.impls,
            self.layout_cache,
        );
        debug_assert!(
            !layout.layout_aborted,
            "mink-codegen encountered aborted enum layout for {ty:?}"
        );
        layout
    }
}

/// Identifies true CFG cycle-closing loop headers via iterative 3-color DFS from block 0.
///
/// Only edges `u -> v` where `v` is currently on the active DFS stack (a genuine back-edge)
/// mark `v` as a loop header, avoiding spurious safepoints on forward `if`-merge blocks whose
/// block index happens to be lower than a predecessor.
fn find_loop_headers(func: &MirFunction) -> Vec<bool> {
    let n = func.blocks.len();
    let mut is_header = vec![false; n];
    if n == 0 {
        return is_header;
    }
    // 0 = unvisited, 1 = on stack (gray), 2 = finished (black).
    let mut color = vec![0u8; n];
    let mut stack: Vec<(usize, u8)> = Vec::with_capacity(n.min(64));

    let push_succs = |bb_idx: usize, out: &mut [Option<usize>; 2]| -> usize {
        match func.blocks[bb_idx].term {
            Terminator::Goto(t)
            | Terminator::Call { next: t, .. }
            | Terminator::CallIndirect { next: t, .. }
            | Terminator::VtableCall { next: t, .. }
            | Terminator::CallExtern { next: t, .. } => {
                out[0] = Some(t.index());
                1
            }
            Terminator::Branch {
                then_bb, else_bb, ..
            } => {
                out[0] = Some(then_bb.index());
                out[1] = Some(else_bb.index());
                2
            }
            Terminator::Return(_) | Terminator::PanicRaise { .. } | Terminator::Unreachable => 0,
        }
    };

    for root in 0..n {
        if color[root] != 0 {
            continue;
        }
        color[root] = 1;
        stack.push((root, 0));
        while let Some((u, next_edge)) = stack.pop() {
            let mut succs = [None, None];
            let count = push_succs(u, &mut succs);
            if (next_edge as usize) < count {
                stack.push((u, next_edge + 1));
                let v = succs[next_edge as usize].unwrap();
                match color[v] {
                    0 => {
                        color[v] = 1;
                        stack.push((v, 0));
                    }
                    1 => {
                        is_header[v] = true;
                    }
                    _ => {}
                }
            } else {
                color[u] = 2;
            }
        }
    }
    is_header
}

/// Returns a per-local mask of locals whose own header address is taken directly
/// (e.g. `&s` via `Rvalue::AddrOf(Place { base: Local(lid), projections: [] })` or
/// `MirSelectCase::Recv` writing directly to a local slot). Taking `&s[i]` only takes the
/// address of an element inside the backing buffer and does NOT mark `s` header-aliased.
fn compute_slice_header_addr_taken(func: &MirFunction) -> Vec<bool> {
    let mut taken = vec![false; func.locals.len()];
    for bb in &func.blocks {
        for stmt in &bb.stmts {
            if let MirStmt::Assign { rvalue, .. } = stmt {
                match rvalue {
                    Rvalue::AddrOf(place) => {
                        if let PlaceBase::Local(lid) = place.base
                            && place.projections.is_empty()
                        {
                            taken[lid.index()] = true;
                        }
                    }
                    Rvalue::Select { cases, .. } => {
                        for c in cases {
                            if let MirSelectCase::Recv { dst: Some(lid), .. } = c {
                                taken[lid.index()] = true;
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    taken
}

fn std_intrinsic_may_safepoint(kind: StdIntrinsic) -> bool {
    !matches!(
        kind,
        StdIntrinsic::TimeNow
            | StdIntrinsic::OsExit
            | StdIntrinsic::StrconvParseFloat
            | StdIntrinsic::MathSqrt
            | StdIntrinsic::MathCbrt
            | StdIntrinsic::MathPow
            | StdIntrinsic::MathExp
            | StdIntrinsic::MathLog
            | StdIntrinsic::MathLog2
            | StdIntrinsic::MathLog10
            | StdIntrinsic::MathSin
            | StdIntrinsic::MathCos
            | StdIntrinsic::MathTan
            | StdIntrinsic::MathAsin
            | StdIntrinsic::MathAcos
            | StdIntrinsic::MathAtan
            | StdIntrinsic::MathAtan2
            | StdIntrinsic::MathFloor
            | StdIntrinsic::MathCeil
            | StdIntrinsic::MathRound
            | StdIntrinsic::MathTrunc
            | StdIntrinsic::MathHypot
            | StdIntrinsic::MathMod
            | StdIntrinsic::MathFloat64bits
            | StdIntrinsic::MathFloat64frombits
            | StdIntrinsic::AtomicLoadI64
            | StdIntrinsic::AtomicStoreI64
            | StdIntrinsic::AtomicAddI64
            | StdIntrinsic::AtomicSwapI64
            | StdIntrinsic::AtomicCasI64
            | StdIntrinsic::AtomicLoadU64
            | StdIntrinsic::AtomicStoreU64
            | StdIntrinsic::AtomicAddU64
            | StdIntrinsic::AtomicSwapU64
            | StdIntrinsic::AtomicCasU64
            | StdIntrinsic::AtomicLoadI32
            | StdIntrinsic::AtomicStoreI32
            | StdIntrinsic::AtomicAddI32
            | StdIntrinsic::AtomicSwapI32
            | StdIntrinsic::AtomicCasI32
            | StdIntrinsic::AtomicLoadBool
            | StdIntrinsic::AtomicStoreBool
            | StdIntrinsic::AtomicSwapBool
            | StdIntrinsic::AtomicCasBool
    )
}

fn stmt_may_safepoint(stmt: &MirStmt) -> bool {
    match stmt {
        MirStmt::HeapAlloc { .. }
        | MirStmt::MapSet { .. }
        | MirStmt::MapDelete { .. }
        | MirStmt::MapSnapshot { .. }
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
            | Rvalue::StrFromRune { .. }
            | Rvalue::StrToBytes(_)
            | Rvalue::BytesToStr(_)
            | Rvalue::StrToRunes(_)
            | Rvalue::RunesToStr(_)
            | Rvalue::SliceAlloc { .. }
            | Rvalue::SliceAppend { .. }
            | Rvalue::MapNew { .. }
            | Rvalue::ChanNew { .. }
            | Rvalue::ChanRecv { .. }
            | Rvalue::Select { .. } => true,
            Rvalue::StdIntrinsic { kind, .. } => std_intrinsic_may_safepoint(*kind),
            Rvalue::MacroIntrinsic { kind, .. } => kind.return_ty() == TyId::STRING,
            _ => false,
        },
        _ => false,
    }
}

fn term_may_safepoint(term: &Terminator, func_may_safepoint: &[bool]) -> bool {
    match term {
        Terminator::Call { callee, .. } => func_may_safepoint[callee.index()],
        Terminator::CallIndirect { .. }
        | Terminator::VtableCall { .. }
        | Terminator::CallExtern { .. } => true,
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
                Terminator::CallIndirect { .. }
                    | Terminator::VtableCall { .. }
                    | Terminator::CallExtern { .. }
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

/// Computes per-function GC safepoint reachability for a single CGU: every function NOT owned
/// by this CGU (`!owned_mask[i]`) is conservatively treated as `may_safepoint = true` so
/// cross-CGU calls always preserve GC soundness and editing a callee body never cascades
/// cache invalidation into caller CGUs.
pub(crate) fn compute_cgu_func_may_safepoint(pkg: &MirPackage, owned_mask: &[bool]) -> Vec<bool> {
    let n = pkg.functions.len();
    debug_assert_eq!(owned_mask.len(), n);
    let mut may_sp = vec![true; n];

    for (i, func) in pkg.functions.iter().enumerate() {
        if !owned_mask[i] {
            continue;
        }
        may_sp[i] = false;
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
                Terminator::CallIndirect { .. }
                    | Terminator::VtableCall { .. }
                    | Terminator::CallExtern { .. }
            ) {
                may_sp[i] = true;
                break 'blocks;
            }
        }
    }

    loop {
        let mut changed = false;
        for (i, func) in pkg.functions.iter().enumerate() {
            if !owned_mask[i] || may_sp[i] {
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
        if let PlaceBase::Local(lid) = p.base {
            bits[lid.index()] = true;
        }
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
            if let PlaceBase::Local(lid) = p.base {
                bits[lid.index()] = true;
            }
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
        Rvalue::ArrayRepeat { elem, .. } => mark_operand_locals(elem, bits),
        Rvalue::MakeInterface { value, .. } => mark_operand_locals(value, bits),
        Rvalue::UpcastInterface { src, .. } => mark_operand_locals(src, bits),
        Rvalue::StrIndex { base, index } => {
            mark_operand_locals(base, bits);
            mark_operand_locals(index, bits);
        }
        Rvalue::StrDecodeRune { base, offset } => {
            mark_operand_locals(base, bits);
            mark_operand_locals(offset, bits);
        }
        Rvalue::StrFromRune { rune, .. } => mark_operand_locals(rune, bits),
        Rvalue::StrToBytes(op)
        | Rvalue::BytesToStr(op)
        | Rvalue::StrToRunes(op)
        | Rvalue::RunesToStr(op) => mark_operand_locals(op, bits),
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
        MirStmt::RegisterGlobal { owner_tag, .. } => {
            mark_operand_locals(owner_tag, bits);
        }
        MirStmt::Assign { dst, rvalue } => {
            if !dst.projections.is_empty()
                && let PlaceBase::Local(lid) = dst.base
            {
                bits[lid.index()] = true;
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
        MirStmt::MapSnapshot { map, .. } => {
            mark_operand_locals(map, bits);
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
        Terminator::Call { args, .. } | Terminator::CallExtern { args, .. } => {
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

fn compute_local_read_counts(func: &MirFunction) -> Vec<u32> {
    let n = func.locals.len();
    let mut counts = vec![0u32; n];
    let mut tmp = vec![false; n];
    for bb in &func.blocks {
        for stmt in &bb.stmts {
            tmp.fill(false);
            mark_stmt_reads(stmt, &mut tmp);
            for (i, &b) in tmp.iter().enumerate() {
                if b {
                    counts[i] = counts[i].saturating_add(1);
                }
            }
        }
        tmp.fill(false);
        mark_term_reads(&bb.term, &mut tmp);
        for (i, &b) in tmp.iter().enumerate() {
            if b {
                counts[i] = counts[i].saturating_add(1);
            }
        }
    }
    counts
}

fn operand_mentions_local(op: &Operand, lid: LocalId) -> bool {
    let Operand::Place(p) = op else {
        return false;
    };
    if matches!(p.base, PlaceBase::Local(b) if b == lid) {
        return true;
    }
    p.projections
        .iter()
        .any(|proj| matches!(proj, Projection::Index(idx) if *idx == lid))
}

/// Computes which locals in `func` may hold a live GC pointer across any GC safepoint.
fn compute_locals_live_at_safepoint(
    func: &MirFunction,
    functions: &[MirFunction],
    types: &TypeArena,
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
            match stmt {
                MirStmt::Assign {
                    rvalue: Rvalue::AddrOf(p),
                    ..
                } if !matches!(p.projections.first(), Some(Projection::Deref)) => {
                    if let PlaceBase::Local(lid) = p.base {
                        root_needed[lid.index()] = true;
                    }
                }
                MirStmt::Assign {
                    rvalue:
                        Rvalue::SliceSub {
                            base: Operand::Place(p),
                            base_ty,
                            ..
                        },
                    ..
                } if matches!(types.underlying_kind(*base_ty), TyKind::Array(_, _)) => {
                    if let PlaceBase::Local(lid) = p.base {
                        root_needed[lid.index()] = true;
                    }
                }
                _ => {}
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
                | Terminator::VtableCall { next, .. }
                | Terminator::CallExtern { next, .. } => union_succ(next.index(), &mut out),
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
                | Terminator::VtableCall { dst: Some(d), .. }
                | Terminator::CallExtern { dst: Some(d), .. } => {
                    cur[d.index()] = false;
                }
                _ => {}
            }
            mark_term_reads(&func.blocks[bb_idx].term, &mut cur);

            for stmt in func.blocks[bb_idx].stmts.iter().rev() {
                match stmt {
                    MirStmt::Assign { dst, rvalue } => {
                        if dst.projections.is_empty()
                            && let PlaceBase::Local(lid) = dst.base
                        {
                            cur[lid.index()] = false;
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
                    MirStmt::MapSnapshot {
                        keys_dst, vals_dst, ..
                    } => {
                        cur[keys_dst.index()] = false;
                        if let Some(vd) = vals_dst {
                            cur[vd.index()] = false;
                        }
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
            | Terminator::VtableCall { dst: Some(d), .. }
            | Terminator::CallExtern { dst: Some(d), .. } => {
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
            if let Terminator::Call { callee, args, .. } = term
                && !functions[callee.index()]
                    .params
                    .iter()
                    .any(|p| functions[callee.index()].locals[p.index()].storage == Storage::Heap)
            {
                for arg in args {
                    let is_bare_scalar = match arg {
                        Operand::Place(p) if p.projections.is_empty() => match p.base {
                            PlaceBase::Local(lid) => {
                                !types.is_aggregate(func.locals[lid.index()].ty)
                            }
                            PlaceBase::Global(_) => true,
                        },
                        _ => false,
                    };
                    if !is_bare_scalar {
                        mark_operand_locals(arg, &mut root_needed);
                    }
                }
            } else {
                mark_term_reads(term, &mut root_needed);
            }
        }
        mark_term_reads(term, &mut cur);

        for stmt in func.blocks[bb_idx].stmts.iter().rev() {
            match stmt {
                MirStmt::Assign { dst, rvalue } => {
                    if dst.projections.is_empty()
                        && let PlaceBase::Local(lid) = dst.base
                    {
                        cur[lid.index()] = false;
                        // A parked `ChanRecv` receiver has its destination slot populated by the
                        // sender BEFORE the receiver re-enters GC mutator state (a STW safepoint),
                        // so the destination slot must be rooted even if dead after the next stmt.
                        if matches!(rvalue, Rvalue::ChanRecv { .. }) {
                            root_needed[lid.index()] = true;
                        }
                    }
                    if let Rvalue::Select { cases, .. } = rvalue {
                        for c in cases {
                            if let MirSelectCase::Recv { dst: Some(lid), .. } = c {
                                cur[lid.index()] = false;
                                root_needed[lid.index()] = true;
                            }
                        }
                    }
                }
                MirStmt::HeapAlloc { dst, .. } => {
                    cur[dst.index()] = false;
                }
                MirStmt::MapSnapshot {
                    keys_dst, vals_dst, ..
                } => {
                    cur[keys_dst.index()] = false;
                    root_needed[keys_dst.index()] = true;
                    if let Some(vd) = vals_dst {
                        cur[vd.index()] = false;
                        root_needed[vd.index()] = true;
                    }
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

fn set_span_srcloc(
    builder: &mut FunctionBuilder<'_>,
    span: Span,
    fallback: SourceLoc,
    srclocs: &mut Option<(&SourceMap, &mut SourceLocTable)>,
) {
    if let Some((sources, table)) = srclocs.as_mut() {
        let loc = table.intern_span(sources, span);
        builder.set_srcloc(if loc.is_default() { fallback } else { loc });
    }
}

/// Lowers a single [`MirFunction`] (at `func_idx`) into Cranelift IR inside `ctx.func`.
/// Shared verbatim by AOT object emission, CLIF snapshots, and in-process JIT.
#[allow(clippy::too_many_arguments)]
pub(crate) fn lower_function<M: Module>(
    func_idx: usize,
    pkg: &mut MirPackage,
    func_may_safepoint: &[bool],
    module: &mut M,
    func_ids: &[Option<ClifFuncId>],
    global_data_ids: &[Option<DataId>],
    vtable_ids: &VtableIds,
    fn_wrappers: &FnWrapperIds,
    go_thunks: &GoThunkIds,
    rt: &RuntimeIds,
    extern_ids: &[Option<ClifFuncId>],
    layout_cache: &mut LayoutCache,
    ctx: &mut Context,
    fb_ctx: &mut FunctionBuilderContext,
    mut srclocs: Option<(&SourceMap, &mut SourceLocTable)>,
) {
    let MirPackage {
        types,
        structs,
        enums,
        newtypes,
        interfaces,
        impls,
        globals,
        extern_funcs,
        functions,
        ..
    } = pkg;
    let func = &functions[func_idx];
    let mut lctx = LowerCtx {
        types,
        structs,
        enums,
        newtypes,
        interfaces,
        impls,
        globals,
        global_data_ids,
        extern_funcs,
        functions,
        layout_cache,
    };

    let call_conv = module.isa().default_call_conv();
    let target_config = module.target_config();
    ctx.func.signature = build_signature(func, lctx.types, call_conv);

    let mut builder = FunctionBuilder::new(&mut ctx.func, fb_ctx);
    let fn_decl_srcloc = match srclocs.as_mut() {
        Some((sources, table)) => table.intern_span(sources, func.span),
        None => SourceLoc::default(),
    };
    if srclocs.is_some() {
        builder.set_srcloc(fn_decl_srcloc);
    }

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
        compute_locals_live_at_safepoint(
            func,
            lctx.functions,
            lctx.types,
            &loop_headers,
            func_may_safepoint,
        )
    } else {
        vec![false; func.locals.len()]
    };
    let slice_addr_taken = compute_slice_header_addr_taken(func);

    let mut backings: Vec<LocalBacking> = Vec::with_capacity(func.locals.len());
    let mut gc_roots: Vec<(StackSlot, TypeLayout)> = Vec::new();
    let scalar_ptr_layout = TypeLayout {
        size: 8,
        align: 8,
        field_offsets: Vec::new(),
        ptr_bitmap: 1,
        ext_ptr_bitmap: Vec::new(),
        size_overflowed: false,
        gc_bitmap_truncated: false,
        layout_aborted: false,
        assoc_overflowed: false,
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
                    if root_this && layout.has_pointers() {
                        gc_roots.push((slot, layout.clone()));
                    }
                    if !has_panic_frame
                        && !slice_addr_taken[idx]
                        && matches!(lctx.types.underlying_kind(local.ty), TyKind::Slice(_))
                    {
                        let ptr = builder.declare_var(types::I64);
                        let len = builder.declare_var(types::I64);
                        let cap = builder.declare_var(types::I64);
                        LocalBacking::RootedSlice {
                            slot,
                            ptr,
                            len,
                            cap,
                        }
                    } else {
                        LocalBacking::Stack(slot)
                    }
                }
            }
            Storage::Register => match clif_scalar_type(local.ty, lctx.types) {
                Some(ty) => {
                    if root_this && layout.has_pointers() {
                        let slot = create_stack_slot(&mut builder, &scalar_ptr_layout);
                        gc_roots.push((slot, scalar_ptr_layout.clone()));
                        if has_panic_frame {
                            LocalBacking::Stack(slot)
                        } else {
                            LocalBacking::RootedReg(builder.declare_var(ty), slot)
                        }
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

    // Pre-allocate GC-rooted stack copy slots for pointer-bearing aggregate arguments passed
    // by value to callees that may trigger GC (so callee mutations or caller-side overwrites
    // of the original source never leave a live aggregate parameter unrooted during a safepoint).
    let mut call_arg_slots: HashMap<(usize, usize), (StackSlot, u32)> = HashMap::new();
    for (bb_idx, bb) in func.blocks.iter().enumerate() {
        match &bb.term {
            Terminator::Call { callee, args, .. } if func_may_safepoint[callee.index()] => {
                let callee_fn = &lctx.functions[callee.index()];
                let callee_param_tys: Vec<TyId> = callee_fn
                    .params
                    .iter()
                    .map(|p| callee_fn.locals[p.index()].ty)
                    .collect();
                for (i, _) in args.iter().enumerate() {
                    let param_ty = callee_param_tys[i];
                    if lctx.types.is_aggregate(param_ty) {
                        let layout = lctx.layout_of(param_ty);
                        if layout.has_pointers() {
                            let slot = create_stack_slot(&mut builder, &layout);
                            let size = layout.size;
                            gc_roots.push((slot, layout));
                            call_arg_slots.insert((bb_idx, i), (slot, size));
                        }
                    }
                }
            }
            Terminator::CallIndirect {
                param_tys, args, ..
            } => {
                for (i, _) in args.iter().enumerate() {
                    let param_ty = param_tys[i];
                    if lctx.types.is_aggregate(param_ty) {
                        let layout = lctx.layout_of(param_ty);
                        if layout.has_pointers() {
                            let slot = create_stack_slot(&mut builder, &layout);
                            let size = layout.size;
                            gc_roots.push((slot, layout));
                            call_arg_slots.insert((bb_idx, i), (slot, size));
                        }
                    }
                }
            }
            Terminator::VtableCall {
                interface,
                method_idx,
                args,
                ..
            } => {
                let param_tys: Vec<TyId> = lctx.interfaces[interface.index()].methods
                    [*method_idx as usize]
                    .params
                    .iter()
                    .map(|&(_, ty, _)| ty)
                    .collect();
                for (i, _) in args.iter().enumerate() {
                    let param_ty = param_tys[i];
                    if lctx.types.is_aggregate(param_ty) {
                        let layout = lctx.layout_of(param_ty);
                        if layout.has_pointers() {
                            let slot = create_stack_slot(&mut builder, &layout);
                            let size = layout.size;
                            gc_roots.push((slot, layout));
                            call_arg_slots.insert((bb_idx, i), (slot, size));
                        }
                    }
                }
            }
            _ => {}
        }
    }

    // Emit `MinkGcFrame` initialization and push BEFORE any allocations, parameter heap-boxing,
    // or `MinkPanicFrame` registration.
    if !gc_roots.is_empty() {
        // Zero all rooted stack slots so uninitialized garbage is never scanned if GC runs early.
        for (slot, rlayout) in &gc_roots {
            let addr = builder.ins().stack_addr(types::I64, *slot, 0);
            zero_memory(&mut builder, target_config, addr, rlayout.size);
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

    // Initialize SSA mirror variables for `RootedReg` and `RootedSlice` locals so Cranelift's
    // SSA construction always sees a dominating definition even on conditional branches.
    let mut cached_zero_i64: Option<Value> = None;
    for &b in &backings {
        match b {
            LocalBacking::RootedReg(var, _) => {
                let z = *cached_zero_i64.get_or_insert_with(|| builder.ins().iconst(types::I64, 0));
                builder.def_var(var, z);
            }
            LocalBacking::RootedSlice { ptr, len, cap, .. } => {
                let z = *cached_zero_i64.get_or_insert_with(|| builder.ins().iconst(types::I64, 0));
                builder.def_var(ptr, z);
                builder.def_var(len, z);
                builder.def_var(cap, z);
            }
            _ => {}
        }
    }

    // Unpack closure captures (heap cell pointers or by-value scalars/handles) from `env_ptr`.
    if let Some(env_ptr) = closure_env_ptr
        && !func.captures.is_empty()
    {
        let flags = default_mem_flags(&mut builder);
        for (cap_idx, &cap_local) in func.captures.iter().enumerate() {
            let cap_ty = func.locals[cap_local.index()].ty;
            let clif_ty = clif_scalar_type(cap_ty, lctx.types).unwrap_or(types::I64);
            let cap_val = builder
                .ins()
                .load(clif_ty, flags, env_ptr, (cap_idx as i32) * 8);
            store_scalar_to_local(cap_local, cap_val, &backings, &mut builder);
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
            LocalBacking::RootedReg(var, slot) => {
                builder.def_var(var, incoming);
                let addr = builder.ins().stack_addr(types::I64, slot, 0);
                let flags = default_mem_flags(&mut builder);
                builder.ins().store(flags, incoming, addr, 0);
            }
            LocalBacking::Stack(slot)
            | LocalBacking::ParamPtrSlot(slot)
            | LocalBacking::RootedSlice { slot, .. } => {
                let addr = builder.ins().stack_addr(types::I64, slot, 0);
                let flags = default_mem_flags(&mut builder);
                builder.ins().store(flags, incoming, addr, 0);
            }
            LocalBacking::Heap(var) => {
                let layout = &local_layouts[pid.index()];
                let heap_ptr = emit_heap_alloc(module, rt, layout, &mut builder);
                builder.def_var(var, heap_ptr);
                if is_agg {
                    copy_memory(
                        &mut builder,
                        target_config,
                        heap_ptr,
                        incoming,
                        layout.size,
                        layout.align,
                    );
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
                    emit_write_barrier_layout(module, rt, None, incoming, layout, &mut builder);
                    copy_memory(
                        &mut builder,
                        target_config,
                        heap_ptr,
                        incoming,
                        layout.size,
                        layout.align,
                    );
                } else {
                    if layout.has_pointers() {
                        emit_write_barrier_scalar(module, rt, heap_ptr, incoming, &mut builder);
                    }
                    builder.ins().store(flags, incoming, heap_ptr, 0);
                }
            }
            LocalBacking::None => {}
        }
    }

    // For functions containing `defer`, push a stack-allocated target-sized `MinkPanicFrame`
    // and branch to `panic_unwind_bb` when `mink_rt_panic_enter` returns non-zero (unwinding).
    if let Some(unwind_bb) = func.panic_unwind_bb {
        let (panic_size, panic_align_shift) = panic_frame_layout(module.isa().triple());
        let panic_slot = builder.create_sized_stack_slot(StackSlotData::new(
            StackSlotKind::ExplicitSlot,
            panic_size,
            panic_align_shift,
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

    let local_read_counts = compute_local_read_counts(func);

    for (bb_idx, bb) in func.blocks.iter().enumerate() {
        if has_panic_frame || bb_idx > 0 {
            builder.switch_to_block(clif_blocks[bb_idx]);
        }

        // Cooperative GC safepoint poll on every loop back-edge header (inline atomic load + cold call).
        if loop_headers[bb_idx] {
            let hdr_span = bb.stmt_spans.first().copied().unwrap_or(bb.term_span);
            set_span_srcloc(&mut builder, hdr_span, fn_decl_srcloc, &mut srclocs);
            emit_inline_safepoint(module, rt, &mut builder);
        }

        let mut stmt_idx = 0usize;
        while stmt_idx < bb.stmts.len() {
            let stmt = &bb.stmts[stmt_idx];
            let stmt_span = bb.stmt_spans.get(stmt_idx).copied().unwrap_or(Span::DUMMY);
            set_span_srcloc(&mut builder, stmt_span, fn_decl_srcloc, &mut srclocs);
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
                    // Fuse single-use `tmp = MakeClosure(fn, caps); go tmp()` (unit return, 0 args,
                    // <= 8 captures) into stack-allocated captures + `mink_rt_go_spawn_inline`,
                    // eliminating GC heap allocation and write barriers on every `go fn() { ... }()`.
                    if let Rvalue::MakeClosure {
                        func: target_mono,
                        captures,
                    } = rvalue
                        && captures.len() <= 8
                        && dst.projections.is_empty()
                        && let PlaceBase::Local(tmp_lid) = dst.base
                        && local_read_counts[tmp_lid.index()] == 1
                        && func.locals[tmp_lid.index()].storage != Storage::Heap
                        && !func.params.contains(&tmp_lid)
                        && !func.captures.contains(&tmp_lid)
                        && let Some(MirStmt::GoSpawn {
                            target:
                                GoTarget::Indirect {
                                    callee: Operand::Place(cp),
                                    ret_ty,
                                },
                            args,
                            ..
                        }) = bb.stmts.get(stmt_idx + 1)
                        && args.is_empty()
                        && *ret_ty == TyId::UNIT
                        && cp.projections.is_empty()
                        && cp.base == PlaceBase::Local(tmp_lid)
                    {
                        let target_fid = func_ids[target_mono.index()]
                            .expect("closure target fn must be declared");
                        let target_ref = module.declare_func_in_func(target_fid, builder.func);
                        let fn_ptr = builder.ins().func_addr(types::I64, target_ref);
                        if captures.is_empty() {
                            let zero = builder.ins().iconst(types::I64, 0);
                            let spawn_ref = module.declare_func_in_func(rt.go_spawn, builder.func);
                            builder.ins().call(spawn_ref, &[fn_ptr, zero]);
                        } else {
                            let env_bytes = (captures.len() * 8) as u32;
                            let slot = builder.create_sized_stack_slot(StackSlotData::new(
                                StackSlotKind::ExplicitSlot,
                                env_bytes,
                                3,
                            ));
                            let slot_addr = builder.ins().stack_addr(types::I64, slot, 0);
                            let flags = default_mem_flags(&mut builder);
                            let mut ptr_bitmap = 0u64;
                            for (i, cap_op) in captures.iter().enumerate() {
                                let cap_ty = operand_ty(cap_op, func, &mut lctx);
                                if lctx.layout_of(cap_ty).has_pointers() {
                                    ptr_bitmap |= 1u64 << i;
                                }
                                let cap_val = lower_scalar_operand(
                                    cap_op,
                                    func,
                                    &mut lctx,
                                    module,
                                    rt,
                                    &backings,
                                    &mut builder,
                                )
                                .expect("closure capture must be scalar");
                                builder
                                    .ins()
                                    .store(flags, cap_val, slot_addr, (i * 8) as i32);
                            }
                            let size_val = builder.ins().iconst(types::I64, env_bytes as i64);
                            let bm_val = builder.ins().iconst(types::I64, ptr_bitmap as i64);
                            let spawn_ref =
                                module.declare_func_in_func(rt.go_spawn_inline, builder.func);
                            builder
                                .ins()
                                .call(spawn_ref, &[fn_ptr, slot_addr, size_val, bm_val]);
                        }
                        stmt_idx += 2;
                        continue;
                    }

                    // Forward single-use `tmp = SliceAppend/MapGet(...); dst = tmp` directly into
                    // `dst` so in-place `s = append(s, x)` updates `RootedSlice` registers with
                    // zero temporary stack copy and `match m[k]` skips 16B Option stack copies.
                    let mut effective_dst = dst;
                    let mut fused_next = false;
                    if dst.projections.is_empty()
                        && let PlaceBase::Local(tmp_lid) = dst.base
                        && local_read_counts[tmp_lid.index()] == 1
                        && func.locals[tmp_lid.index()].storage != Storage::Heap
                        && !func.params.contains(&tmp_lid)
                        && !func.captures.contains(&tmp_lid)
                        && let Some(MirStmt::Assign {
                            dst: next_dst,
                            rvalue: Rvalue::Use(Operand::Place(src_p)),
                        }) = bb.stmts.get(stmt_idx + 1)
                        && src_p.projections.is_empty()
                        && src_p.base == PlaceBase::Local(tmp_lid)
                        && next_dst.projections.is_empty()
                        && let PlaceBase::Local(dlid) = next_dst.base
                        && dlid != tmp_lid
                        && func.locals[dlid.index()].storage != Storage::Heap
                    {
                        let can_fuse = match rvalue {
                            Rvalue::SliceAppend { elem, .. } => !operand_mentions_local(elem, dlid),
                            Rvalue::MapGet { map, key, .. } => {
                                !operand_mentions_local(map, dlid)
                                    && !operand_mentions_local(key, dlid)
                            }
                            _ => false,
                        };
                        if can_fuse {
                            effective_dst = next_dst;
                            fused_next = true;
                        }
                    }
                    lower_assign(
                        effective_dst,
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
                    if !matches!(rvalue, Rvalue::SliceAppend { .. }) {
                        sync_rooted_slice_place_from_slot(effective_dst, &backings, &mut builder);
                    }
                    if fused_next {
                        stmt_idx += 1;
                    }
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
                    let kl = lctx.layout_of(*key_ty);
                    let vl = lctx.layout_of(*val_ty);
                    if clif_scalar_type(*key_ty, lctx.types) == Some(types::I64)
                        && clif_scalar_type(*val_ty, lctx.types) == Some(types::I64)
                        && !kl.has_pointers()
                        && !vl.has_pointers()
                    {
                        let k_val = lower_scalar_operand(
                            key,
                            func,
                            &mut lctx,
                            module,
                            rt,
                            &backings,
                            &mut builder,
                        )
                        .expect("i64 map key must be scalar");
                        let v_val = lower_scalar_operand(
                            val,
                            func,
                            &mut lctx,
                            module,
                            rt,
                            &backings,
                            &mut builder,
                        )
                        .expect("i64 map val must be scalar");
                        let rt_fid = declare_lazy_rt_fn(
                            module,
                            "mink_rt_map_set_i64",
                            &[types::I64, types::I64, types::I64],
                            None,
                        );
                        let fref = module.declare_func_in_func(rt_fid, builder.func);
                        builder.ins().call(fref, &[map_ptr, k_val, v_val]);
                    } else {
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
                    let kl = lctx.layout_of(*key_ty);
                    if clif_scalar_type(*key_ty, lctx.types) == Some(types::I64)
                        && !kl.has_pointers()
                    {
                        let k_val = lower_scalar_operand(
                            key,
                            func,
                            &mut lctx,
                            module,
                            rt,
                            &backings,
                            &mut builder,
                        )
                        .expect("i64 map delete key must be scalar");
                        let rt_fid = declare_lazy_rt_fn(
                            module,
                            "mink_rt_map_delete_i64",
                            &[types::I64, types::I64],
                            None,
                        );
                        let fref = module.declare_func_in_func(rt_fid, builder.func);
                        builder.ins().call(fref, &[map_ptr, k_val]);
                    } else {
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
                }
                MirStmt::MapSnapshot {
                    map,
                    keys_dst,
                    vals_dst,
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
                    let keys_addr = lower_place_addr(
                        &Place::local(*keys_dst),
                        func,
                        &mut lctx,
                        module,
                        rt,
                        &backings,
                        &mut builder,
                    );
                    let vals_addr = match vals_dst {
                        Some(vd) => lower_place_addr(
                            &Place::local(*vd),
                            func,
                            &mut lctx,
                            module,
                            rt,
                            &backings,
                            &mut builder,
                        ),
                        None => builder.ins().iconst(types::I64, 0),
                    };
                    let rt_fid = declare_lazy_rt_fn(
                        module,
                        "mink_rt_map_entries",
                        &[types::I64, types::I64, types::I64],
                        None,
                    );
                    let fref = module.declare_func_in_func(rt_fid, builder.func);
                    builder.ins().call(fref, &[map_ptr, keys_addr, vals_addr]);
                    sync_rooted_slice_local_from_slot(*keys_dst, &backings, &mut builder);
                    if let Some(vd) = vals_dst {
                        sync_rooted_slice_local_from_slot(*vd, &backings, &mut builder);
                    }
                }
                MirStmt::GoSpawn { target, args, .. } => {
                    if let GoTarget::Indirect { callee, ret_ty } = target
                        && args.is_empty()
                        && *ret_ty == TyId::UNIT
                    {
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
                        let spawn_ref = module.declare_func_in_func(rt.go_spawn, builder.func);
                        builder.ins().call(spawn_ref, &[fn_ptr, env_ptr]);
                        stmt_idx += 1;
                        continue;
                    }
                    let spec_idx = go_thunks.by_site[&(func_idx, bb_idx, stmt_idx)];
                    let spec = &go_thunks.specs[spec_idx];
                    let use_inline_pack = !spec.arg_tys.is_empty()
                        && spec.pack_layout.size > 0
                        && spec.pack_layout.size <= 64
                        && spec.pack_layout.ext_ptr_bitmap.is_empty()
                        && !spec.pack_layout.gc_bitmap_truncated;
                    let pack_ptr = if spec.arg_tys.is_empty() {
                        builder.ins().iconst(types::I64, 0)
                    } else {
                        let ptr = if use_inline_pack {
                            let align_shift = spec.pack_layout.align.max(8).trailing_zeros() as u8;
                            let slot = builder.create_sized_stack_slot(StackSlotData::new(
                                StackSlotKind::ExplicitSlot,
                                spec.pack_layout.size,
                                align_shift,
                            ));
                            builder.ins().stack_addr(types::I64, slot, 0)
                        } else {
                            emit_heap_alloc(module, rt, &spec.pack_layout, &mut builder)
                        };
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
                                if !use_inline_pack {
                                    emit_write_barrier_range(
                                        module,
                                        rt,
                                        None,
                                        src_addr,
                                        16,
                                        1,
                                        &mut builder,
                                    );
                                }
                                copy_memory(&mut builder, target_config, ptr, src_addr, 16, 8);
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
                                if !use_inline_pack {
                                    emit_write_barrier_range(
                                        module,
                                        rt,
                                        None,
                                        src_addr,
                                        16,
                                        0b10,
                                        &mut builder,
                                    );
                                }
                                copy_memory(&mut builder, target_config, ptr, src_addr, 16, 8);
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
                                if !use_inline_pack {
                                    emit_write_barrier_layout(
                                        module,
                                        rt,
                                        None,
                                        src_addr,
                                        &alayout,
                                        &mut builder,
                                    );
                                }
                                copy_memory(
                                    &mut builder,
                                    target_config,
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
                                if !use_inline_pack && alayout.has_pointers() {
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
                    if use_inline_pack {
                        let size_val = builder
                            .ins()
                            .iconst(types::I64, spec.pack_layout.size as i64);
                        let bm_val = builder
                            .ins()
                            .iconst(types::I64, spec.pack_layout.ptr_bitmap as i64);
                        let spawn_ref =
                            module.declare_func_in_func(rt.go_spawn_inline, builder.func);
                        builder
                            .ins()
                            .call(spawn_ref, &[thunk_addr, pack_ptr, size_val, bm_val]);
                    } else {
                        let spawn_ref = module.declare_func_in_func(rt.go_spawn, builder.func);
                        builder.ins().call(spawn_ref, &[thunk_addr, pack_ptr]);
                    }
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
                MirStmt::RegisterGlobal { global, owner_tag } => {
                    let g = &lctx.globals[global.index()];
                    if g.layout.has_pointers() {
                        let g_data_id = lctx.global_data_ids[global.index()]
                            .expect("referenced global must be declared");
                        let gv = module.declare_data_in_func(g_data_id, builder.func);
                        let g_addr = builder.ins().symbol_value(types::I64, gv);
                        let desc_ptr = emit_type_desc_ptr(module, &g.layout, &mut builder);
                        let tag_val = lower_scalar_operand(
                            owner_tag,
                            func,
                            &mut lctx,
                            module,
                            rt,
                            &backings,
                            &mut builder,
                        )
                        .expect("global owner_tag must be u64 scalar");
                        let rt_fid = declare_lazy_rt_fn(
                            module,
                            "mink_rt_gc_register_global",
                            &[types::I64, types::I64, types::I64],
                            None,
                        );
                        let fref = module.declare_func_in_func(rt_fid, builder.func);
                        builder.ins().call(fref, &[g_addr, desc_ptr, tag_val]);
                    }
                }
            }
            stmt_idx += 1;
        }

        set_span_srcloc(&mut builder, bb.term_span, fn_decl_srcloc, &mut srclocs);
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
                let callee_fid = func_ids[callee.index()].expect("called fn must be declared");
                let callee_ref = module.declare_func_in_func(callee_fid, builder.func);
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

                let mut rooted_arg_slots: Vec<(StackSlot, u32)> = Vec::new();
                for (i, arg) in args.iter().enumerate() {
                    let param_ty = callee_param_tys[i];
                    if lctx.types.is_aggregate(param_ty) {
                        let layout = lctx.layout_of(param_ty);
                        let slot = if let Some(&(rooted, size)) = call_arg_slots.get(&(bb_idx, i)) {
                            rooted_arg_slots.push((rooted, size));
                            rooted
                        } else {
                            create_stack_slot(&mut builder, &layout)
                        };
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
                        copy_memory(
                            &mut builder,
                            target_config,
                            dst_addr,
                            src_addr,
                            layout.size,
                            layout.align,
                        );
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
                if lctx.types.is_aggregate(callee_ret_ty) {
                    if let Some(dst_local) = dst {
                        sync_rooted_slice_local_from_slot(*dst_local, &backings, &mut builder);
                    }
                } else if let Some(dst_local) = dst
                    && let Some(&res) = builder.inst_results(call).first()
                {
                    store_scalar_to_local(*dst_local, res, &backings, &mut builder);
                }
                for (slot, size) in rooted_arg_slots {
                    let addr = builder.ins().stack_addr(types::I64, slot, 0);
                    zero_memory(&mut builder, target_config, addr, size);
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

                let mut rooted_arg_slots: Vec<(StackSlot, u32)> = Vec::new();
                for (i, arg) in args.iter().enumerate() {
                    let param_ty = param_tys[i];
                    if lctx.types.is_aggregate(param_ty) {
                        let layout = lctx.layout_of(param_ty);
                        let slot = if let Some(&(rooted, size)) = call_arg_slots.get(&(bb_idx, i)) {
                            rooted_arg_slots.push((rooted, size));
                            rooted
                        } else {
                            create_stack_slot(&mut builder, &layout)
                        };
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
                        copy_memory(
                            &mut builder,
                            target_config,
                            dst_addr,
                            src_addr,
                            layout.size,
                            layout.align,
                        );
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
                if lctx.types.is_aggregate(*ret_ty) {
                    if let Some(dst_local) = dst {
                        sync_rooted_slice_local_from_slot(*dst_local, &backings, &mut builder);
                    }
                } else if let Some(dst_local) = dst
                    && let Some(&res) = builder.inst_results(call).first()
                {
                    store_scalar_to_local(*dst_local, res, &backings, &mut builder);
                }
                for (slot, size) in rooted_arg_slots {
                    let addr = builder.ins().stack_addr(types::I64, slot, 0);
                    zero_memory(&mut builder, target_config, addr, size);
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

                let mut rooted_arg_slots: Vec<(StackSlot, u32)> = Vec::new();
                for (i, arg) in args.iter().enumerate() {
                    let param_ty = param_tys[i];
                    if lctx.types.is_aggregate(param_ty) {
                        let layout = lctx.layout_of(param_ty);
                        let slot = if let Some(&(rooted, size)) = call_arg_slots.get(&(bb_idx, i)) {
                            rooted_arg_slots.push((rooted, size));
                            rooted
                        } else {
                            create_stack_slot(&mut builder, &layout)
                        };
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
                        copy_memory(
                            &mut builder,
                            target_config,
                            dst_addr,
                            src_addr,
                            layout.size,
                            layout.align,
                        );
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
                if lctx.types.is_aggregate(ret_ty) {
                    if let Some(dst_local) = dst {
                        sync_rooted_slice_local_from_slot(*dst_local, &backings, &mut builder);
                    }
                } else if let Some(dst_local) = dst
                    && let Some(&res) = builder.inst_results(call).first()
                {
                    store_scalar_to_local(*dst_local, res, &backings, &mut builder);
                }
                for (slot, size) in rooted_arg_slots {
                    let addr = builder.ins().stack_addr(types::I64, slot, 0);
                    zero_memory(&mut builder, target_config, addr, size);
                }
                builder.ins().jump(clif_blocks[next.index()], &[]);
            }
            Terminator::CallExtern {
                callee,
                args,
                dst,
                next,
            } => {
                let ef_ret = lctx.extern_funcs[callee.index()].ret;
                let mut arg_vals = Vec::with_capacity(args.len());
                for arg in args {
                    if let Some(v) = lower_scalar_operand(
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

                // Lazily declare syscall guard helpers ONLY when `CallExtern` is lowered so
                // `declare_runtime_helpers` and existing `slice9`/`slice10` CLIF snapshots remain untouched.
                let enter_fid = declare_lazy_rt_fn(module, "mink_rt_gc_enter_syscall", &[], None);
                let enter_ref = module.declare_func_in_func(enter_fid, builder.func);
                builder.ins().call(enter_ref, &[]);

                let extern_fid =
                    extern_ids[callee.index()].expect("called extern fn must be declared");
                let callee_ref = module.declare_func_in_func(extern_fid, builder.func);
                let call = builder.ins().call(callee_ref, &arg_vals);
                let ret_val = builder.inst_results(call).first().copied();

                let leave_fid = declare_lazy_rt_fn(module, "mink_rt_gc_leave_syscall", &[], None);
                let leave_ref = module.declare_func_in_func(leave_fid, builder.func);
                builder.ins().call(leave_ref, &[]);

                if let (Some(dst_local), Some(res)) = (dst, ret_val) {
                    if matches!(
                        backings[dst_local.index()],
                        LocalBacking::Heap(_) | LocalBacking::HeapSlot(_)
                    ) && lctx.layout_of(ef_ret).has_pointers()
                    {
                        let addr = lower_local_addr(*dst_local, &backings, &mut builder);
                        emit_write_barrier_scalar(module, rt, addr, res, &mut builder);
                    }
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
                        copy_memory(
                            &mut builder,
                            target_config,
                            dst_addr,
                            src_addr,
                            layout.size,
                            layout.align,
                        );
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

fn zero_memory(
    builder: &mut FunctionBuilder<'_>,
    target_config: TargetFrontendConfig,
    dst: Value,
    size: u32,
) {
    if size == 0 {
        return;
    }
    if size > 64 {
        let zero8 = builder.ins().iconst(types::I8, 0);
        let len = builder
            .ins()
            .iconst(target_config.pointer_type(), i64::from(size));
        builder.call_memset(target_config, dst, zero8, len);
        return;
    }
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

fn u64_to_target_bytes(val: u64, endian: Endianness) -> [u8; 8] {
    match endian {
        Endianness::Little => val.to_le_bytes(),
        Endianness::Big => val.to_be_bytes(),
    }
}

fn emit_type_desc_ptr<M: Module>(
    module: &mut M,
    layout: &TypeLayout,
    builder: &mut FunctionBuilder<'_>,
) -> Value {
    let endian = module.isa().endianness();
    // Emit ext_ptr_bitmap data ONLY when non-empty so <=512B layouts allocate strictly one
    // anonymous DataId (preserving exact `userextnameN` IDs in CLIF snapshots).
    let ext_id = if !layout.ext_ptr_bitmap.is_empty() {
        match module.declare_anonymous_data(false, false) {
            Ok(eid) => {
                let mut ext_bytes = Vec::with_capacity(layout.ext_ptr_bitmap.len() * 8);
                for &w in &layout.ext_ptr_bitmap {
                    ext_bytes.extend_from_slice(&u64_to_target_bytes(w, endian));
                }
                let mut ext_desc = DataDescription::new();
                ext_desc.set_align(8);
                ext_desc.define(ext_bytes.into_boxed_slice());
                if module.define_data(eid, &ext_desc).is_ok() {
                    Some(eid)
                } else {
                    None
                }
            }
            Err(_) => None,
        }
    } else {
        None
    };

    if let Ok(data_id) = module.declare_anonymous_data(false, false) {
        let mut bytes = Vec::with_capacity(40);
        bytes.extend_from_slice(&u64_to_target_bytes(layout.size as u64, endian));
        bytes.extend_from_slice(&u64_to_target_bytes(layout.align.max(1) as u64, endian));
        bytes.extend_from_slice(&u64_to_target_bytes(layout.ptr_bitmap, endian));
        bytes.extend_from_slice(&u64_to_target_bytes(0u64, endian)); // ext_bitmap_ptr (relocated below if Some)
        let ext_words = if ext_id.is_some() {
            layout.ext_ptr_bitmap.len() as u64
        } else {
            0u64
        };
        bytes.extend_from_slice(&u64_to_target_bytes(ext_words, endian));
        let mut desc = DataDescription::new();
        desc.set_align(8);
        desc.define(bytes.into_boxed_slice());
        if let Some(eid) = ext_id {
            let ext_gv = module.declare_data_in_data(eid, &mut desc);
            desc.write_data_addr(24, ext_gv, 0);
        }
        if module.define_data(data_id, &desc).is_ok() {
            let gv = module.declare_data_in_func(data_id, builder.func);
            return builder.ins().symbol_value(types::I64, gv);
        }
    }
    builder.ins().iconst(types::I64, 0)
}

fn emit_inline_safepoint<M: Module>(
    module: &mut M,
    rt: &RuntimeIds,
    builder: &mut FunctionBuilder<'_>,
) {
    let gv = module.declare_data_in_func(rt.gc_stop_world, builder.func);
    let addr = builder.ins().symbol_value(types::I64, gv);
    let flag = builder
        .ins()
        .atomic_load(types::I8, MemFlagsData::trusted(), addr);
    let cold_bb = builder.create_block();
    let cont_bb = builder.create_block();
    builder.set_cold_block(cold_bb);
    builder.ins().brif(flag, cold_bb, &[], cont_bb, &[]);
    builder.seal_block(cold_bb);
    builder.switch_to_block(cold_bb);
    let sp_ref = module.declare_func_in_func(rt.gc_safepoint, builder.func);
    builder.ins().call(sp_ref, &[]);
    builder.ins().jump(cont_bb, &[]);
    builder.seal_block(cont_bb);
    builder.switch_to_block(cont_bb);
}

fn emit_inline_mark_guard<M: Module>(
    module: &mut M,
    rt: &RuntimeIds,
    builder: &mut FunctionBuilder<'_>,
    emit_slow: impl FnOnce(&mut M, &RuntimeIds, &mut FunctionBuilder<'_>),
) {
    let gv = module.declare_data_in_func(rt.gc_mark_active, builder.func);
    let addr = builder.ins().symbol_value(types::I64, gv);
    let flag = builder
        .ins()
        .atomic_load(types::I8, MemFlagsData::trusted(), addr);
    let cold_bb = builder.create_block();
    let cont_bb = builder.create_block();
    builder.set_cold_block(cold_bb);
    builder.ins().brif(flag, cold_bb, &[], cont_bb, &[]);
    builder.seal_block(cold_bb);
    builder.switch_to_block(cold_bb);
    emit_slow(module, rt, builder);
    builder.ins().jump(cont_bb, &[]);
    builder.seal_block(cont_bb);
    builder.switch_to_block(cont_bb);
}

fn emit_inline_bounds_check<M: Module>(
    module: &mut M,
    rt: &RuntimeIds,
    idx: Value,
    len: Value,
    builder: &mut FunctionBuilder<'_>,
) {
    // `len >= 0` for all slices, arrays, and strings; unsigned `idx >= len`
    // simultaneously catches `idx < 0` (MSB set -> >= 2^63) and `idx >= len`.
    let oob = builder
        .ins()
        .icmp(IntCC::UnsignedGreaterThanOrEqual, idx, len);
    let cold_bb = builder.create_block();
    let cont_bb = builder.create_block();
    builder.set_cold_block(cold_bb);
    builder.ins().brif(oob, cold_bb, &[], cont_bb, &[]);
    builder.seal_block(cold_bb);
    builder.switch_to_block(cold_bb);
    let bc_ref = module.declare_func_in_func(rt.bounds_check, builder.func);
    builder.ins().call(bc_ref, &[idx, len]);
    builder.ins().trap(TrapCode::unwrap_user(1));
    builder.seal_block(cont_bb);
    builder.switch_to_block(cont_bb);
}

fn emit_inline_slice_bounds_check<M: Module>(
    module: &mut M,
    rt: &RuntimeIds,
    lo: Value,
    hi: Value,
    cap: Value,
    builder: &mut FunctionBuilder<'_>,
) {
    // With `cap >= 0`, `(lo as u64) > (hi as u64) || (hi as u64) > (cap as u64)`
    // catches `lo < 0`, `hi < 0`, `lo > hi`, and `hi > cap` in two compares.
    let bad_lo = builder.ins().icmp(IntCC::UnsignedGreaterThan, lo, hi);
    let bad_hi = builder.ins().icmp(IntCC::UnsignedGreaterThan, hi, cap);
    let oob = builder.ins().bor(bad_lo, bad_hi);
    let cold_bb = builder.create_block();
    let cont_bb = builder.create_block();
    builder.set_cold_block(cold_bb);
    builder.ins().brif(oob, cold_bb, &[], cont_bb, &[]);
    builder.seal_block(cold_bb);
    builder.switch_to_block(cold_bb);
    let bc_ref = module.declare_func_in_func(rt.slice_bounds_check, builder.func);
    builder.ins().call(bc_ref, &[lo, hi, cap]);
    builder.ins().trap(TrapCode::unwrap_user(1));
    builder.seal_block(cont_bb);
    builder.switch_to_block(cont_bb);
}

fn emit_write_barrier_scalar<M: Module>(
    module: &mut M,
    rt: &RuntimeIds,
    slot_addr: Value,
    new_val: Value,
    builder: &mut FunctionBuilder<'_>,
) {
    emit_inline_mark_guard(module, rt, builder, |module, rt, builder| {
        let fref = module.declare_func_in_func(rt.write_barrier, builder.func);
        builder.ins().call(fref, &[slot_addr, new_val]);
    });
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
    emit_inline_mark_guard(module, rt, builder, |module, rt, builder| {
        let dst = dst_addr.unwrap_or_else(|| builder.ins().iconst(types::I64, 0));
        let sz = builder.ins().iconst(types::I64, size as i64);
        let bm = builder.ins().iconst(types::I64, ptr_bitmap as i64);
        let fref = module.declare_func_in_func(rt.write_barrier_range, builder.func);
        builder.ins().call(fref, &[dst, src_addr, sz, bm]);
    });
}

fn emit_write_barrier_layout<M: Module>(
    module: &mut M,
    rt: &RuntimeIds,
    dst_addr: Option<Value>,
    src_addr: Value,
    layout: &TypeLayout,
    builder: &mut FunctionBuilder<'_>,
) {
    if !layout.has_pointers() || layout.size == 0 {
        return;
    }
    if !layout.has_ext_bitmap() {
        emit_write_barrier_range(
            module,
            rt,
            dst_addr,
            src_addr,
            layout.size,
            layout.ptr_bitmap,
            builder,
        );
        return;
    }
    emit_inline_mark_guard(module, rt, builder, |module, _rt, builder| {
        let dst = dst_addr.unwrap_or_else(|| builder.ins().iconst(types::I64, 0));
        let desc_ptr = emit_type_desc_ptr(module, layout, builder);
        let rt_fid = declare_lazy_rt_fn(
            module,
            "mink_rt_write_barrier_desc",
            &[types::I64, types::I64, types::I64],
            None,
        );
        let fref = module.declare_func_in_func(rt_fid, builder.func);
        builder.ins().call(fref, &[dst, src_addr, desc_ptr]);
    });
}

fn place_may_be_heap(place: &Place, backings: &[LocalBacking]) -> bool {
    if matches!(place.base, PlaceBase::Global(_)) {
        return true;
    }
    if place
        .projections
        .iter()
        .any(|p| matches!(p, Projection::Deref | Projection::Index(_)))
    {
        return true;
    }
    match place.base {
        PlaceBase::Local(lid) => matches!(
            backings[lid.index()],
            LocalBacking::Heap(_)
                | LocalBacking::HeapSlot(_)
                | LocalBacking::ParamPtr(_)
                | LocalBacking::ParamPtrSlot(_)
        ),
        PlaceBase::Global(_) => true,
    }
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
    let mut ty = match place.base {
        PlaceBase::Local(lid) => func.locals[lid.index()].ty,
        PlaceBase::Global(gid) => lctx.globals[gid.index()].ty,
    };
    for proj in &place.projections {
        match *proj {
            Projection::Deref => {
                let peeled = lctx.types.peel_newtype(ty);
                ty = lctx.types.pointee(peeled).unwrap_or(TyId::ERROR);
            }
            Projection::Field(idx) => {
                ty = match lctx.types.underlying_kind(ty).clone() {
                    TyKind::Struct(_, _) => lctx
                        .types
                        .struct_field_types(ty, lctx.structs, lctx.impls)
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
                    .variant_payloads(ty, lctx.enums, lctx.impls)
                    .and_then(|v| {
                        v.get(variant_idx as usize)?
                            .get(field_idx as usize)
                            .copied()
                    })
                    .unwrap_or(TyId::ERROR);
            }
            Projection::Index(_) => {
                ty = match *lctx.types.underlying_kind(ty) {
                    TyKind::Slice(elem) | TyKind::Array(elem, _) => elem,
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

fn sync_rooted_slice_local_from_slot(
    id: LocalId,
    backings: &[LocalBacking],
    builder: &mut FunctionBuilder<'_>,
) {
    if let LocalBacking::RootedSlice {
        slot,
        ptr,
        len,
        cap,
    } = backings[id.index()]
    {
        let addr = builder.ins().stack_addr(types::I64, slot, 0);
        let flags = default_mem_flags(builder);
        let p = builder.ins().load(types::I64, flags, addr, 0);
        let l = builder.ins().load(types::I64, flags, addr, 8);
        let c = builder.ins().load(types::I64, flags, addr, 16);
        builder.def_var(ptr, p);
        builder.def_var(len, l);
        builder.def_var(cap, c);
    }
}

fn sync_rooted_slice_place_from_slot(
    place: &Place,
    backings: &[LocalBacking],
    builder: &mut FunctionBuilder<'_>,
) {
    if place.projections.is_empty()
        && let PlaceBase::Local(lid) = place.base
    {
        sync_rooted_slice_local_from_slot(lid, backings, builder);
    }
}

fn lower_local_addr(
    id: LocalId,
    backings: &[LocalBacking],
    builder: &mut FunctionBuilder<'_>,
) -> Value {
    match backings[id.index()] {
        LocalBacking::Stack(slot)
        | LocalBacking::RootedReg(_, slot)
        | LocalBacking::RootedSlice { slot, .. } => builder.ins().stack_addr(types::I64, slot, 0),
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
        LocalBacking::RootedReg(var, slot) => {
            builder.def_var(var, val);
            let addr = builder.ins().stack_addr(types::I64, slot, 0);
            let flags = default_mem_flags(builder);
            builder.ins().store(flags, val, addr, 0);
        }
        LocalBacking::Stack(slot) | LocalBacking::RootedSlice { slot, .. } => {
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
    let mut iter = place.projections.iter().peekable();
    let (mut ty, mut addr) = match place.base {
        PlaceBase::Global(gid) => {
            let g_data_id =
                lctx.global_data_ids[gid.index()].expect("referenced global must be declared");
            let gv = module.declare_data_in_func(g_data_id, builder.func);
            let addr = builder.ins().symbol_value(types::I64, gv);
            (lctx.globals[gid.index()].ty, addr)
        }
        PlaceBase::Local(lid) => {
            let mut ty = func.locals[lid.index()].ty;
            let addr = match backings[lid.index()] {
                LocalBacking::Reg(var) | LocalBacking::RootedReg(var, _) => {
                    if matches!(iter.peek(), Some(Projection::Deref)) {
                        iter.next();
                        let peeled = lctx.types.peel_newtype(ty);
                        ty = lctx.types.pointee(peeled).expect("deref on non-pointer");
                        builder.use_var(var)
                    } else if let LocalBacking::RootedReg(_, slot) = backings[lid.index()] {
                        builder.ins().stack_addr(types::I64, slot, 0)
                    } else {
                        panic!(
                            "cannot take address of register local %{} without deref",
                            lid.0
                        );
                    }
                }
                LocalBacking::RootedSlice { slot, ptr, len, .. } => {
                    if let Some(&&Projection::Index(idx_local)) = iter.peek() {
                        iter.next();
                        let elem_ty = match *lctx.types.underlying_kind(ty) {
                            TyKind::Slice(e) => e,
                            _ => TyId::ERROR,
                        };
                        let data_ptr = builder.use_var(ptr);
                        let slice_len = builder.use_var(len);
                        let idx_val = lower_scalar_operand(
                            &Operand::Place(Place::local(idx_local)),
                            func,
                            lctx,
                            module,
                            rt,
                            backings,
                            builder,
                        )
                        .expect("index must be scalar int");
                        emit_inline_bounds_check(module, rt, idx_val, slice_len, builder);
                        let elem_size = lctx.layout_of(elem_ty).size as i64;
                        let elem_addr = if elem_size == 0 {
                            data_ptr
                        } else {
                            let byte_off = if elem_size == 1 {
                                idx_val
                            } else if (elem_size as u64).is_power_of_two() {
                                builder
                                    .ins()
                                    .ishl_imm_u(idx_val, (elem_size as u64).trailing_zeros() as i64)
                            } else {
                                builder.ins().imul_imm_s(idx_val, elem_size)
                            };
                            builder.ins().iadd(data_ptr, byte_off)
                        };
                        ty = elem_ty;
                        elem_addr
                    } else {
                        builder.ins().stack_addr(types::I64, slot, 0)
                    }
                }
                LocalBacking::Stack(slot) => builder.ins().stack_addr(types::I64, slot, 0),
                LocalBacking::Heap(var) | LocalBacking::ParamPtr(var) => builder.use_var(var),
                LocalBacking::HeapSlot(slot) | LocalBacking::ParamPtrSlot(slot) => {
                    let slot_addr = builder.ins().stack_addr(types::I64, slot, 0);
                    let flags = default_mem_flags(builder);
                    builder.ins().load(types::I64, flags, slot_addr, 0)
                }
                LocalBacking::None => panic!("cannot take address of unit local %{}", lid.0),
            };
            (ty, addr)
        }
    };

    for &proj in iter {
        match proj {
            Projection::Deref => {
                let flags = default_mem_flags(builder);
                addr = builder.ins().load(types::I64, flags, addr, 0);
                let peeled = lctx.types.peel_newtype(ty);
                ty = lctx.types.pointee(peeled).expect("deref on non-pointer");
            }
            Projection::Field(idx) => {
                let layout = lctx.layout_of(ty);
                let offset = layout.field_offsets[idx as usize];
                if offset != 0 {
                    addr = builder.ins().iadd_imm_s(addr, offset as i64);
                }
                ty = match lctx.types.underlying_kind(ty).clone() {
                    TyKind::Struct(_, _) => lctx
                        .types
                        .struct_field_types(ty, lctx.structs, lctx.impls)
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
                    .variant_payloads(ty, lctx.enums, lctx.impls)
                    .and_then(|v| {
                        v.get(variant_idx as usize)?
                            .get(field_idx as usize)
                            .copied()
                    })
                    .unwrap_or(TyId::ERROR);
            }
            Projection::Index(idx_local) => {
                let (elem_ty, data_ptr, len) = match *lctx.types.underlying_kind(ty) {
                    TyKind::Slice(e) => {
                        let flags = default_mem_flags(builder);
                        let dp = builder.ins().load(types::I64, flags, addr, 0);
                        let ln = builder.ins().load(types::I64, flags, addr, 8);
                        (e, dp, ln)
                    }
                    TyKind::Array(e, n) => {
                        let ln = builder.ins().iconst(types::I64, n as i64);
                        (e, addr, ln)
                    }
                    _ => (TyId::ERROR, addr, builder.ins().iconst(types::I64, 0)),
                };
                let idx_val = lower_scalar_operand(
                    &Operand::Place(Place::local(idx_local)),
                    func,
                    lctx,
                    module,
                    rt,
                    backings,
                    builder,
                )
                .expect("index must be scalar int");
                emit_inline_bounds_check(module, rt, idx_val, len, builder);
                let elem_size = lctx.layout_of(elem_ty).size as i64;
                addr = if elem_size == 0 {
                    data_ptr
                } else {
                    let byte_off = if elem_size == 1 {
                        idx_val
                    } else if (elem_size as u64).is_power_of_two() {
                        builder
                            .ins()
                            .ishl_imm_u(idx_val, (elem_size as u64).trailing_zeros() as i64)
                    } else {
                        builder.ins().imul_imm_s(idx_val, elem_size)
                    };
                    builder.ins().iadd(data_ptr, byte_off)
                };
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
                && let PlaceBase::Local(lid) = place.base
                && let LocalBacking::Reg(var) | LocalBacking::RootedReg(var, _) =
                    backings[lid.index()]
            {
                return Some(builder.use_var(var));
            }
            let ty = place_ty(place, func, lctx);
            let Some(cty) = clif_scalar_type(ty, lctx.types) else {
                if !place.projections.is_empty() {
                    let _ = lower_place_addr(place, func, lctx, module, rt, backings, builder);
                }
                return None;
            };
            let addr = lower_place_addr(place, func, lctx, module, rt, backings, builder);
            let flags = default_mem_flags(builder);
            Some(builder.ins().load(cty, flags, addr, 0))
        }
        Operand::ConstInt(v, ty) => {
            let cty = clif_scalar_type(*ty, lctx.types)?;
            Some(builder.ins().iconst(cty, *v))
        }
        Operand::ConstFloat(bits, ty) => match lctx.types.underlying_kind(*ty) {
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
    func_ids: &[Option<ClifFuncId>],
    vtable_ids: &VtableIds,
    fn_wrappers: &FnWrapperIds,
    rt: &RuntimeIds,
    backings: &[LocalBacking],
    builder: &mut FunctionBuilder<'_>,
) {
    let dst_ty = place_ty(dst, func, lctx);
    let dst_is_heap = place_may_be_heap(dst, backings);
    let target_config = module.target_config();

    if let Rvalue::MakeClosure {
        func: target_mono,
        captures,
    } = rvalue
    {
        let dst_addr = lower_place_addr(dst, func, lctx, module, rt, backings, builder);
        let target_fid = func_ids[target_mono.index()].expect("closure target fn must be declared");
        let target_ref = module.declare_func_in_func(target_fid, builder.func);
        let fn_ptr = builder.ins().func_addr(types::I64, target_ref);
        let flags = default_mem_flags(builder);
        let env_ptr = if captures.is_empty() {
            builder.ins().iconst(types::I64, 0)
        } else {
            let n = captures.len();
            let mut ptr_bitmap = 0u64;
            let ext_words = n.saturating_sub(64).div_ceil(64);
            let mut ext_ptr_bitmap = vec![0u64; ext_words];
            let mut cap_has_ptr = Vec::with_capacity(n);
            for (i, cap_op) in captures.iter().enumerate() {
                let cap_ty = operand_ty(cap_op, func, lctx);
                let has_ptr = lctx.layout_of(cap_ty).has_pointers();
                cap_has_ptr.push(has_ptr);
                if has_ptr {
                    if i < 64 {
                        ptr_bitmap |= 1u64 << i;
                    } else {
                        let ext_idx = (i - 64) / 64;
                        let bit = (i - 64) % 64;
                        ext_ptr_bitmap[ext_idx] |= 1u64 << bit;
                    }
                }
            }
            let env_layout = TypeLayout {
                size: (n * 8) as u32,
                align: 8,
                field_offsets: Vec::new(),
                ptr_bitmap,
                ext_ptr_bitmap,
                size_overflowed: false,
                gc_bitmap_truncated: false,
                layout_aborted: false,
                assoc_overflowed: false,
            };
            let ptr = emit_heap_alloc(module, rt, &env_layout, builder);
            for (i, cap_op) in captures.iter().enumerate() {
                let cap_val =
                    lower_scalar_operand(cap_op, func, lctx, module, rt, backings, builder)
                        .expect("closure capture must be scalar");
                let slot_addr = if i == 0 {
                    ptr
                } else {
                    builder.ins().iadd_imm_s(ptr, (i * 8) as i64)
                };
                if cap_has_ptr[i] {
                    emit_write_barrier_scalar(module, rt, slot_addr, cap_val, builder);
                }
                builder.ins().store(flags, cap_val, slot_addr, 0);
            }
            ptr
        };
        if dst_is_heap {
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
        if dst_is_heap {
            let env_field_addr = builder.ins().iadd_imm_s(dst_addr, 8);
            emit_write_barrier_scalar(module, rt, env_field_addr, zero, builder);
        }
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
        if dst_is_heap {
            let zero = builder.ins().iconst(types::I64, 0);
            emit_write_barrier_scalar(module, rt, payload_addr, zero, builder);
        }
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
                emit_write_barrier_layout(module, rt, None, src_addr, &layout, builder);
                copy_memory(
                    builder,
                    target_config,
                    heap_ptr,
                    src_addr,
                    layout.size,
                    layout.align,
                );
            } else if let Some(val) =
                lower_scalar_operand(value, func, lctx, module, rt, backings, builder)
            {
                if layout.has_pointers() {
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
        let vt_data_id =
            vtable_ids.data_ids[vtable.index()].expect("referenced vtable must be declared");
        let gv = module.declare_data_in_func(vt_data_id, builder.func);
        let vtable_ptr = builder.ins().symbol_value(types::I64, gv);
        let flags = default_mem_flags(builder);
        builder.ins().store(flags, data_ptr, dst_addr, 0);
        builder.ins().store(flags, vtable_ptr, dst_addr, 8);
        return;
    }

    if let Rvalue::UpcastInterface {
        src,
        src_interface,
        super_slot,
        ..
    } = rvalue
    {
        let dst_addr = lower_place_addr(dst, func, lctx, module, rt, backings, builder);
        let src_addr = lower_aggregate_operand(src, func, lctx, module, rt, backings, builder);
        let flags = default_mem_flags(builder);
        let data_ptr = builder.ins().load(types::I64, flags, src_addr, 0);
        let old_vtable = builder.ins().load(types::I64, flags, src_addr, 8);
        let own_methods = lctx.interfaces[src_interface.index()].methods.len();
        let vtable_off = ((own_methods + (*super_slot as usize)) * 8) as i32;
        let new_vtable = builder
            .ins()
            .load(types::I64, flags, old_vtable, vtable_off);
        if dst_is_heap {
            emit_write_barrier_scalar(module, rt, dst_addr, data_ptr, builder);
        }
        builder.ins().store(flags, data_ptr, dst_addr, 0);
        builder.ins().store(flags, new_vtable, dst_addr, 8);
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
        if dst_is_heap {
            emit_write_barrier_scalar(module, rt, dst_addr, ptr_val, builder);
        }
        let flags = default_mem_flags(builder);
        builder.ins().store(flags, ptr_val, dst_addr, 0);
        builder.ins().store(flags, len_val, dst_addr, 8);
        return;
    }

    if let Rvalue::StrConcat { lhs, rhs } = rvalue {
        let dst_addr = lower_place_addr(dst, func, lctx, module, rt, backings, builder);
        let lhs_addr = lower_aggregate_operand(lhs, func, lctx, module, rt, backings, builder);
        let rhs_addr = lower_aggregate_operand(rhs, func, lctx, module, rt, backings, builder);
        if dst_is_heap {
            let zero = builder.ins().iconst(types::I64, 0);
            emit_write_barrier_scalar(module, rt, dst_addr, zero, builder);
        }
        let fref = module.declare_func_in_func(rt.str_concat, builder.func);
        builder.ins().call(fref, &[lhs_addr, rhs_addr, dst_addr]);
        return;
    }

    if let Rvalue::StrDecodeRune { base, offset } = rvalue {
        let dst_addr = lower_place_addr(dst, func, lctx, module, rt, backings, builder);
        let base_addr = lower_aggregate_operand(base, func, lctx, module, rt, backings, builder);
        let off_val = lower_scalar_operand(offset, func, lctx, module, rt, backings, builder)
            .expect("str_decode_rune offset must be scalar");
        let rt_fid = declare_lazy_rt_fn(
            module,
            "mink_rt_str_decode_rune",
            &[types::I64, types::I64],
            Some(types::I64),
        );
        let fref = module.declare_func_in_func(rt_fid, builder.func);
        let call = builder.ins().call(fref, &[base_addr, off_val]);
        let packed = builder.inst_results(call)[0];
        let rune_i32 = builder.ins().ireduce(types::I32, packed);
        let shift32 = builder.ins().iconst(types::I64, 32);
        let width_i64 = builder.ins().ushr(packed, shift32);
        let layout = lctx.layout_of(dst_ty);
        let flags = default_mem_flags(builder);
        builder
            .ins()
            .store(flags, rune_i32, dst_addr, layout.field_offsets[0] as i32);
        builder
            .ins()
            .store(flags, width_i64, dst_addr, layout.field_offsets[1] as i32);
        return;
    }

    if let Rvalue::StrFromRune { rune, src_ty } = rvalue {
        let dst_addr = lower_place_addr(dst, func, lctx, module, rt, backings, builder);
        let raw_val = lower_scalar_operand(rune, func, lctx, module, rt, backings, builder)
            .expect("str_from_rune operand must be scalar");
        let rune_i32 = coerce_int_to_rune_i32(raw_val, *src_ty, lctx.types, builder);
        if dst_is_heap {
            let zero = builder.ins().iconst(types::I64, 0);
            emit_write_barrier_scalar(module, rt, dst_addr, zero, builder);
        }
        let rt_fid = declare_lazy_rt_fn(
            module,
            "mink_rt_str_from_rune",
            &[types::I32, types::I64],
            None,
        );
        let fref = module.declare_func_in_func(rt_fid, builder.func);
        builder.ins().call(fref, &[rune_i32, dst_addr]);
        return;
    }

    if let Some((src_op, rt_name)) = match rvalue {
        Rvalue::StrToBytes(op) => Some((op, "mink_rt_str_to_bytes")),
        Rvalue::BytesToStr(op) => Some((op, "mink_rt_bytes_to_str")),
        Rvalue::StrToRunes(op) => Some((op, "mink_rt_str_to_runes")),
        Rvalue::RunesToStr(op) => Some((op, "mink_rt_runes_to_str")),
        _ => None,
    } {
        let dst_addr = lower_place_addr(dst, func, lctx, module, rt, backings, builder);
        let src_addr = lower_aggregate_operand(src_op, func, lctx, module, rt, backings, builder);
        if dst_is_heap {
            let zero = builder.ins().iconst(types::I64, 0);
            emit_write_barrier_scalar(module, rt, dst_addr, zero, builder);
        }
        let rt_fid = declare_lazy_rt_fn(module, rt_name, &[types::I64, types::I64], None);
        let fref = module.declare_func_in_func(rt_fid, builder.func);
        builder.ins().call(fref, &[src_addr, dst_addr]);
        return;
    }

    if let Rvalue::SliceAlloc { elem_ty, cap } = rvalue {
        let dst_addr = lower_place_addr(dst, func, lctx, module, rt, backings, builder);
        let layout = lctx.layout_of(*elem_ty);
        if dst_is_heap {
            let zero = builder.ins().iconst(types::I64, 0);
            emit_write_barrier_scalar(module, rt, dst_addr, zero, builder);
        }
        if layout.has_ext_bitmap() {
            let cap_val = lower_scalar_operand(cap, func, lctx, module, rt, backings, builder)
                .expect("slice cap must be scalar");
            let desc_ptr = emit_type_desc_ptr(module, &layout, builder);
            let rt_fid = declare_lazy_rt_fn(
                module,
                "mink_rt_slice_alloc_desc",
                &[types::I64, types::I64, types::I64],
                None,
            );
            let fref = module.declare_func_in_func(rt_fid, builder.func);
            builder.ins().call(fref, &[cap_val, desc_ptr, dst_addr]);
        } else {
            let esize = builder.ins().iconst(types::I64, layout.size as i64);
            let ealign = builder.ins().iconst(types::I64, layout.align.max(1) as i64);
            let cap_val = lower_scalar_operand(cap, func, lctx, module, rt, backings, builder)
                .expect("slice cap must be scalar");
            let ebm = builder.ins().iconst(types::I64, layout.ptr_bitmap as i64);
            let fref = module.declare_func_in_func(rt.slice_alloc, builder.func);
            builder
                .ins()
                .call(fref, &[esize, ealign, cap_val, ebm, dst_addr]);
        }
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
        let flags = default_mem_flags(builder);
        let (s_ptr, s_len, s_cap) = if let Operand::Place(sp) = slice
            && sp.projections.is_empty()
            && let PlaceBase::Local(slid) = sp.base
            && let LocalBacking::RootedSlice { ptr, len, cap, .. } = backings[slid.index()]
        {
            (
                builder.use_var(ptr),
                builder.use_var(len),
                builder.use_var(cap),
            )
        } else {
            (
                builder.ins().load(types::I64, flags, slice_addr, 0),
                builder.ins().load(types::I64, flags, slice_addr, 8),
                builder.ins().load(types::I64, flags, slice_addr, 16),
            )
        };
        let layout = lctx.layout_of(*elem_ty);
        let elem_is_agg = lctx.types.is_aggregate(*elem_ty);
        let (elem_agg_addr, elem_scalar_val) = if elem_is_agg {
            (
                Some(lower_aggregate_operand(
                    elem, func, lctx, module, rt, backings, builder,
                )),
                None,
            )
        } else {
            (
                None,
                lower_scalar_operand(elem, func, lctx, module, rt, backings, builder),
            )
        };
        if dst_is_heap {
            emit_write_barrier_scalar(module, rt, dst_addr, s_ptr, builder);
        }

        if layout.size == 0 {
            let elem_ptr = builder.ins().iconst(types::I64, 0);
            let esize = builder.ins().iconst(types::I64, 0);
            let ealign = builder.ins().iconst(types::I64, layout.align.max(1) as i64);
            let ebm = builder.ins().iconst(types::I64, 0);
            let fref = module.declare_func_in_func(rt.slice_append, builder.func);
            builder
                .ins()
                .call(fref, &[slice_addr, elem_ptr, esize, ealign, ebm, dst_addr]);
            sync_rooted_slice_place_from_slot(dst, backings, builder);
            return;
        }

        let fast_bb = builder.create_block();
        let slow_bb = builder.create_block();
        let merge_bb = builder.create_block();
        builder.set_cold_block(slow_bb);
        let can_fast = builder.ins().icmp(IntCC::UnsignedLessThan, s_len, s_cap);
        builder.ins().brif(can_fast, fast_bb, &[], slow_bb, &[]);

        builder.switch_to_block(fast_bb);
        let esize_i64 = layout.size as i64;
        let byte_off = if esize_i64 == 1 {
            s_len
        } else if (esize_i64 as u64).is_power_of_two() {
            builder
                .ins()
                .ishl_imm_u(s_len, (esize_i64 as u64).trailing_zeros() as i64)
        } else {
            builder.ins().imul_imm_s(s_len, esize_i64)
        };
        let elem_dst = builder.ins().iadd(s_ptr, byte_off);
        if let Some(src_addr) = elem_agg_addr {
            if layout.has_pointers() {
                emit_write_barrier_layout(module, rt, Some(elem_dst), src_addr, &layout, builder);
            }
            copy_memory(
                builder,
                target_config,
                elem_dst,
                src_addr,
                layout.size,
                layout.align,
            );
        } else if let Some(val) = elem_scalar_val {
            if layout.has_pointers() {
                emit_write_barrier_scalar(module, rt, elem_dst, val, builder);
            }
            builder.ins().store(flags, val, elem_dst, 0);
        }
        let new_len = builder.ins().iadd_imm_s(s_len, 1);
        let same_rooted_slice = dst.projections.is_empty()
            && matches!(
                (dst.base, slice),
                (PlaceBase::Local(dlid), Operand::Place(sp))
                    if sp.projections.is_empty()
                        && sp.base == PlaceBase::Local(dlid)
                        && matches!(backings[dlid.index()], LocalBacking::RootedSlice { .. })
            );
        if same_rooted_slice {
            builder.ins().store(flags, new_len, dst_addr, 8);
        } else {
            builder.ins().store(flags, s_ptr, dst_addr, 0);
            builder.ins().store(flags, new_len, dst_addr, 8);
            builder.ins().store(flags, s_cap, dst_addr, 16);
        }
        if dst.projections.is_empty()
            && let PlaceBase::Local(dlid) = dst.base
            && let LocalBacking::RootedSlice { ptr, len, cap, .. } = backings[dlid.index()]
        {
            if !same_rooted_slice {
                builder.def_var(ptr, s_ptr);
                builder.def_var(cap, s_cap);
            }
            builder.def_var(len, new_len);
        }
        builder.ins().jump(merge_bb, &[]);

        builder.switch_to_block(slow_bb);
        let elem_ptr = if let Some(src_addr) = elem_agg_addr {
            src_addr
        } else if let Some(val) = elem_scalar_val {
            let slot = create_stack_slot(builder, &layout);
            let addr = builder.ins().stack_addr(types::I64, slot, 0);
            builder.ins().store(flags, val, addr, 0);
            addr
        } else {
            builder.ins().iconst(types::I64, 0)
        };
        if layout.has_ext_bitmap() {
            let desc_ptr = emit_type_desc_ptr(module, &layout, builder);
            let rt_fid = declare_lazy_rt_fn(
                module,
                "mink_rt_slice_append_desc",
                &[types::I64, types::I64, types::I64, types::I64],
                None,
            );
            let fref = module.declare_func_in_func(rt_fid, builder.func);
            builder
                .ins()
                .call(fref, &[slice_addr, elem_ptr, desc_ptr, dst_addr]);
        } else {
            let esize = builder.ins().iconst(types::I64, layout.size as i64);
            let ealign = builder.ins().iconst(types::I64, layout.align.max(1) as i64);
            let ebm = builder.ins().iconst(types::I64, layout.ptr_bitmap as i64);
            let fref = module.declare_func_in_func(rt.slice_append, builder.func);
            builder
                .ins()
                .call(fref, &[slice_addr, elem_ptr, esize, ealign, ebm, dst_addr]);
        }
        sync_rooted_slice_place_from_slot(dst, backings, builder);
        builder.ins().jump(merge_bb, &[]);

        builder.switch_to_block(merge_bb);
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
        match *lctx.types.underlying_kind(*base_ty) {
            TyKind::Slice(elem_ty) => {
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
                let cap = builder.ins().load(types::I64, flags, base_addr, 16);
                emit_inline_slice_bounds_check(module, rt, lo, hi, cap, builder);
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
            TyKind::Array(elem_ty, arr_len) => {
                let len = builder.ins().iconst(types::I64, arr_len as i64);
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
                emit_inline_slice_bounds_check(module, rt, lo, hi, len, builder);
                let esize = lctx.layout_of(elem_ty).size as i64;
                let raw_ptr = if esize == 0 {
                    base_addr
                } else {
                    let byte_off = if esize == 1 {
                        lo
                    } else {
                        builder.ins().imul_imm_s(lo, esize)
                    };
                    builder.ins().iadd(base_addr, byte_off)
                };
                let new_len = builder.ins().isub(hi, lo);
                let new_cap = builder.ins().isub(len, lo);
                let zero = builder.ins().iconst(types::I64, 0);
                let cap_is_zero = builder.ins().icmp(IntCC::Equal, new_cap, zero);
                let new_ptr = builder.ins().select(cap_is_zero, zero, raw_ptr);
                if dst_is_heap {
                    emit_write_barrier_scalar(module, rt, dst_addr, new_ptr, builder);
                }
                builder.ins().store(flags, new_ptr, dst_addr, 0);
                builder.ins().store(flags, new_len, dst_addr, 8);
                builder.ins().store(flags, new_cap, dst_addr, 16);
            }
            TyKind::String => {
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
                emit_inline_slice_bounds_check(module, rt, lo, hi, len, builder);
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
        if dst_is_heap {
            let str_layout = lctx.layout_of(TyId::STRING);
            if str_layout.has_pointers() {
                let zero = builder.ins().iconst(types::I64, 0);
                emit_write_barrier_layout(module, rt, Some(dst_addr), zero, &str_layout, builder);
            }
        }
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
            if dst_is_heap {
                let ret_layout = lctx.layout_of(ret_ty);
                if ret_layout.has_pointers() {
                    let zero = builder.ins().iconst(types::I64, 0);
                    emit_write_barrier_layout(
                        module,
                        rt,
                        Some(dst_addr),
                        zero,
                        &ret_layout,
                        builder,
                    );
                }
            }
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
        val_ty,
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
        let kl = lctx.layout_of(*key_ty);
        let vl = lctx.layout_of(*val_ty);
        let flags = default_mem_flags(builder);
        let found_i8 = if clif_scalar_type(*key_ty, lctx.types) == Some(types::I64)
            && clif_scalar_type(*val_ty, lctx.types) == Some(types::I64)
            && !kl.has_pointers()
            && !vl.has_pointers()
        {
            let k_val = lower_scalar_operand(key, func, lctx, module, rt, backings, builder)
                .expect("i64 map key must be scalar");
            let rt_fid = declare_lazy_rt_fn(
                module,
                "mink_rt_map_get_i64",
                &[types::I64, types::I64, types::I64],
                Some(types::I8),
            );
            let fref = module.declare_func_in_func(rt_fid, builder.func);
            let call = builder.ins().call(fref, &[map_ptr, k_val, payload_addr]);
            builder.inst_results(call)[0]
        } else {
            let key_ptr =
                stage_operand_to_ptr(key, *key_ty, func, lctx, module, rt, backings, builder);
            if dst_is_heap && vl.has_pointers() {
                let zero = builder.ins().iconst(types::I64, 0);
                emit_write_barrier_layout(module, rt, Some(payload_addr), zero, &vl, builder);
                zero_memory(builder, target_config, payload_addr, vl.size);
            } else if el.is_null_ptr_niche {
                let zero = builder.ins().iconst(types::I64, 0);
                builder.ins().store(flags, zero, dst_addr, 0);
            }
            let fref = module.declare_func_in_func(rt.map_get, builder.func);
            let call = builder.ins().call(fref, &[map_ptr, key_ptr, payload_addr]);
            if dst_is_heap && vl.has_pointers() {
                emit_write_barrier_layout(module, rt, None, payload_addr, &vl, builder);
            }
            builder.inst_results(call)[0]
        };
        if !el.is_null_ptr_niche {
            let tag_i32 = builder.ins().uextend(types::I32, found_i8);
            builder.ins().store(flags, tag_i32, dst_addr, 0);
        } else {
            let zero = builder.ins().iconst(types::I64, 0);
            let cur = builder.ins().load(types::I64, flags, dst_addr, 0);
            let masked = builder.ins().select(found_i8, cur, zero);
            builder.ins().store(flags, masked, dst_addr, 0);
        }
        return;
    }

    if let Rvalue::ChanRecv { chan, elem_ty } = rvalue {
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
        let elem_layout = lctx.layout_of(*elem_ty);
        let flags = default_mem_flags(builder);
        if dst_is_heap && elem_layout.has_pointers() {
            let zero = builder.ins().iconst(types::I64, 0);
            emit_write_barrier_layout(module, rt, Some(payload_addr), zero, &elem_layout, builder);
            zero_memory(builder, target_config, payload_addr, elem_layout.size);
        } else if el.is_null_ptr_niche {
            let zero = builder.ins().iconst(types::I64, 0);
            builder.ins().store(flags, zero, dst_addr, 0);
        }
        let fref = module.declare_func_in_func(rt.chan_recv, builder.func);
        let call = builder.ins().call(fref, &[ch_ptr, payload_addr]);
        if dst_is_heap && elem_layout.has_pointers() {
            emit_write_barrier_layout(module, rt, None, payload_addr, &elem_layout, builder);
        }
        let ok_i8 = builder.inst_results(call)[0];
        if !el.is_null_ptr_niche {
            let tag_i32 = builder.ins().uextend(types::I32, ok_i8);
            builder.ins().store(flags, tag_i32, dst_addr, 0);
        } else {
            let zero = builder.ins().iconst(types::I64, 0);
            let cur = builder.ins().load(types::I64, flags, dst_addr, 0);
            let masked = builder.ins().select(ok_i8, cur, zero);
            builder.ins().store(flags, masked, dst_addr, 0);
        }
        return;
    }

    if let Rvalue::EnumInit {
        variant_idx,
        fields,
    } = rvalue
    {
        let dst_addr = lower_place_addr(dst, func, lctx, module, rt, backings, builder);
        let el = lctx.enum_layout_of(dst_ty);
        if el.is_null_ptr_niche {
            let val = if *variant_idx == 0 {
                builder.ins().iconst(types::I64, 0)
            } else {
                lower_scalar_operand(&fields[0], func, lctx, module, rt, backings, builder)
                    .expect("niche Option[*T] Some payload must be scalar pointer")
            };
            if dst_is_heap {
                emit_write_barrier_scalar(module, rt, dst_addr, val, builder);
            }
            let flags = default_mem_flags(builder);
            builder.ins().store(flags, val, dst_addr, 0);
            return;
        }
        let field_tys = lctx
            .types
            .variant_payloads(dst_ty, lctx.enums, lctx.impls)
            .and_then(|mut v| {
                if (*variant_idx as usize) < v.len() {
                    Some(v.swap_remove(*variant_idx as usize))
                } else {
                    None
                }
            })
            .unwrap_or_default();
        let offsets = &el.variant_field_offsets[*variant_idx as usize];
        let dst_layout = lctx.layout_of(dst_ty);
        if dst_layout.has_pointers() {
            // Evaluate all payload operands before Yuasa WB (when heap/global) and zeroing
            // `dst_addr`, so stale payload slots (e.g. `Some(ptr) -> None`) never survive on
            // either heap/global destinations or reused stack temps subsequently copied to globals.
            let mut evaled: Vec<(bool, Option<Value>, TypeLayout, u32)> =
                Vec::with_capacity(fields.len());
            for (i, op) in fields.iter().enumerate() {
                let fty = field_tys[i];
                let fl = lctx.layout_of(fty);
                let is_agg = lctx.types.is_aggregate(fty);
                let v = if is_agg {
                    Some(lower_aggregate_operand(
                        op, func, lctx, module, rt, backings, builder,
                    ))
                } else {
                    lower_scalar_operand(op, func, lctx, module, rt, backings, builder)
                };
                evaled.push((is_agg, v, fl, offsets[i]));
            }
            if dst_is_heap {
                let zero = builder.ins().iconst(types::I64, 0);
                emit_write_barrier_layout(module, rt, Some(dst_addr), zero, &dst_layout, builder);
            }
            zero_memory(builder, target_config, dst_addr, dst_layout.size);

            let tag_val = builder.ins().iconst(types::I32, i64::from(*variant_idx));
            let flags = default_mem_flags(builder);
            builder.ins().store(flags, tag_val, dst_addr, 0);

            for (is_agg, v, fl, off) in evaled {
                let field_addr = if off == 0 {
                    dst_addr
                } else {
                    builder.ins().iadd_imm_s(dst_addr, off as i64)
                };
                if is_agg {
                    let src_addr = v.expect("aggregate enum field addr");
                    if dst_is_heap {
                        emit_write_barrier_layout(module, rt, None, src_addr, &fl, builder);
                    }
                    copy_memory(
                        builder,
                        target_config,
                        field_addr,
                        src_addr,
                        fl.size,
                        fl.align,
                    );
                } else if let Some(val) = v {
                    if dst_is_heap && fl.has_pointers() {
                        emit_write_barrier_scalar(module, rt, field_addr, val, builder);
                    }
                    let flags = default_mem_flags(builder);
                    builder.ins().store(flags, val, field_addr, 0);
                }
            }
            return;
        }

        let tag_val = builder.ins().iconst(types::I32, i64::from(*variant_idx));
        let flags = default_mem_flags(builder);
        builder.ins().store(flags, tag_val, dst_addr, 0);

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
                if dst_is_heap {
                    emit_write_barrier_layout(module, rt, Some(field_addr), src_addr, &fl, builder);
                }
                copy_memory(
                    builder,
                    target_config,
                    field_addr,
                    src_addr,
                    fl.size,
                    fl.align,
                );
            } else if let Some(val) =
                lower_scalar_operand(op, func, lctx, module, rt, backings, builder)
            {
                if dst_is_heap && fl.has_pointers() {
                    emit_write_barrier_scalar(module, rt, field_addr, val, builder);
                }
                let flags = default_mem_flags(builder);
                builder.ins().store(flags, val, field_addr, 0);
            }
        }
        return;
    }

    if let Rvalue::ArrayRepeat { elem, elem_ty, len } = rvalue {
        let dst_addr = lower_place_addr(dst, func, lctx, module, rt, backings, builder);
        let el = lctx.layout_of(*elem_ty);
        let elem_is_agg = lctx.types.is_aggregate(*elem_ty);
        if !el.has_pointers()
            && el.size > 0
            && *len > 0
            && matches!(
                elem,
                Operand::ConstInt(0, _) | Operand::ConstBool(false) | Operand::ConstFloat(0, _)
            )
            && let Some(total_bytes) = (el.size as u64)
                .checked_mul(*len)
                .and_then(|b| u32::try_from(b).ok())
        {
            zero_memory(builder, target_config, dst_addr, total_bytes);
            return;
        }
        let src_val_or_addr = if elem_is_agg {
            Some(lower_aggregate_operand(
                elem, func, lctx, module, rt, backings, builder,
            ))
        } else {
            lower_scalar_operand(elem, func, lctx, module, rt, backings, builder)
        };
        if *len == 0 || el.size == 0 {
            return;
        }
        let Some(src_val) = src_val_or_addr else {
            return;
        };
        let idx_var = builder.declare_var(types::I64);
        let zero64 = builder.ins().iconst(types::I64, 0);
        let len_val = builder.ins().iconst(types::I64, *len as i64);
        builder.def_var(idx_var, zero64);

        let loop_head = builder.create_block();
        let loop_body = builder.create_block();
        let loop_exit = builder.create_block();
        builder.ins().jump(loop_head, &[]);

        builder.switch_to_block(loop_head);
        let cur_idx = builder.use_var(idx_var);
        let cmp = builder
            .ins()
            .icmp(IntCC::UnsignedLessThan, cur_idx, len_val);
        builder.ins().brif(cmp, loop_body, &[], loop_exit, &[]);

        builder.switch_to_block(loop_body);
        let byte_off = if el.size == 1 {
            cur_idx
        } else {
            builder.ins().imul_imm_s(cur_idx, i64::from(el.size))
        };
        let elem_dst = builder.ins().iadd(dst_addr, byte_off);
        if elem_is_agg {
            if dst_is_heap {
                emit_write_barrier_layout(module, rt, Some(elem_dst), src_val, &el, builder);
            }
            copy_memory(builder, target_config, elem_dst, src_val, el.size, el.align);
        } else {
            if dst_is_heap && el.has_pointers() {
                emit_write_barrier_scalar(module, rt, elem_dst, src_val, builder);
            }
            let flags = default_mem_flags(builder);
            builder.ins().store(flags, src_val, elem_dst, 0);
        }
        let next_idx = builder.ins().iadd_imm_s(cur_idx, 1);
        builder.def_var(idx_var, next_idx);
        builder.ins().jump(loop_head, &[]);

        builder.switch_to_block(loop_exit);
        return;
    }

    if let Rvalue::Aggregate(ops) = rvalue {
        if dst.projections.is_empty()
            && let PlaceBase::Local(lid) = dst.base
            && matches!(backings[lid.index()], LocalBacking::None)
        {
            debug_assert!(ops.is_empty(), "unit local cannot have aggregate fields");
            return;
        }
        let dst_addr = lower_place_addr(dst, func, lctx, module, rt, backings, builder);
        if let TyKind::Array(elem_ty, _) = *lctx.types.underlying_kind(dst_ty) {
            let el = lctx.layout_of(elem_ty);
            let elem_is_agg = lctx.types.is_aggregate(elem_ty);
            for (i, op) in ops.iter().enumerate() {
                let off = (i as u32).saturating_mul(el.size);
                let field_addr = if off == 0 {
                    dst_addr
                } else {
                    builder.ins().iadd_imm_s(dst_addr, i64::from(off))
                };
                if elem_is_agg {
                    let src_addr =
                        lower_aggregate_operand(op, func, lctx, module, rt, backings, builder);
                    if dst_is_heap {
                        emit_write_barrier_layout(
                            module,
                            rt,
                            Some(field_addr),
                            src_addr,
                            &el,
                            builder,
                        );
                    }
                    copy_memory(
                        builder,
                        target_config,
                        field_addr,
                        src_addr,
                        el.size,
                        el.align,
                    );
                } else if let Some(val) =
                    lower_scalar_operand(op, func, lctx, module, rt, backings, builder)
                {
                    if dst_is_heap && el.has_pointers() {
                        emit_write_barrier_scalar(module, rt, field_addr, val, builder);
                    }
                    let flags = default_mem_flags(builder);
                    builder.ins().store(flags, val, field_addr, 0);
                }
            }
            return;
        }
        let layout = lctx.layout_of(dst_ty);
        let field_tys: Vec<TyId> = match lctx.types.underlying_kind(dst_ty).clone() {
            TyKind::Struct(_, _) => lctx
                .types
                .struct_field_types(dst_ty, lctx.structs, lctx.impls)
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
                if dst_is_heap {
                    emit_write_barrier_layout(module, rt, Some(field_addr), src_addr, &fl, builder);
                }
                copy_memory(
                    builder,
                    target_config,
                    field_addr,
                    src_addr,
                    fl.size,
                    fl.align,
                );
            } else if let Some(val) =
                lower_scalar_operand(op, func, lctx, module, rt, backings, builder)
            {
                if dst_is_heap && fl.has_pointers() {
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
            Rvalue::Use(op) | Rvalue::Cast { operand: op, .. } => {
                let layout = lctx.layout_of(dst_ty);
                let dst_addr = lower_place_addr(dst, func, lctx, module, rt, backings, builder);
                let src_addr =
                    lower_aggregate_operand(op, func, lctx, module, rt, backings, builder);
                if dst_is_heap {
                    emit_write_barrier_layout(
                        module,
                        rt,
                        Some(dst_addr),
                        src_addr,
                        &layout,
                        builder,
                    );
                }
                copy_memory(
                    builder,
                    target_config,
                    dst_addr,
                    src_addr,
                    layout.size,
                    layout.align,
                );
            }
            Rvalue::ZeroInit => {
                let layout = lctx.layout_of(dst_ty);
                let dst_addr = lower_place_addr(dst, func, lctx, module, rt, backings, builder);
                if dst_is_heap && layout.has_pointers() {
                    let zero = builder.ins().iconst(types::I64, 0);
                    emit_write_barrier_layout(module, rt, Some(dst_addr), zero, &layout, builder);
                }
                zero_memory(builder, target_config, dst_addr, layout.size);
            }
            _ => {}
        }
        return;
    }

    let val = lower_scalar_rvalue(rvalue, dst_ty, func, lctx, module, rt, backings, builder);
    if let Some(v) = val {
        let layout = lctx.layout_of(dst_ty);
        if dst.projections.is_empty()
            && let PlaceBase::Local(lid) = dst.base
        {
            if dst_is_heap && layout.has_pointers() {
                let addr = lower_local_addr(lid, backings, builder);
                emit_write_barrier_scalar(module, rt, addr, v, builder);
            }
            store_scalar_to_local(lid, v, backings, builder);
        } else {
            let addr = lower_place_addr(dst, func, lctx, module, rt, backings, builder);
            if dst_is_heap && layout.has_pointers() {
                emit_write_barrier_scalar(module, rt, addr, v, builder);
            }
            let flags = default_mem_flags(builder);
            builder.ins().store(flags, v, addr, 0);
        }
    } else if !dst.projections.is_empty() {
        let _ = lower_place_addr(dst, func, lctx, module, rt, backings, builder);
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
            let src_p = lctx.types.peel_newtype(*src_ty);
            let dst_p = lctx.types.peel_newtype(*dst_ty);
            let src_is_float = lctx.types.is_float(src_p);
            let dst_is_float = lctx.types.is_float(dst_p);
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
                    let src_unsigned = lctx.types.is_unsigned_int(src_p);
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
                    let dst_unsigned = lctx.types.is_unsigned_int(dst_p);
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
                        if lctx.types.is_unsigned_int(src_p) {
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
            let op_ty = operand_ty(op, func, lctx);
            let el = lctx.enum_layout_of(op_ty);
            let addr = lower_aggregate_operand(op, func, lctx, module, rt, backings, builder);
            let flags = default_mem_flags(builder);
            if el.is_null_ptr_niche {
                let ptr_val = builder.ins().load(types::I64, flags, addr, 0);
                let is_some = builder.ins().icmp_imm_s(IntCC::NotEqual, ptr_val, 0);
                Some(builder.ins().uextend(types::I32, is_some))
            } else {
                Some(builder.ins().load(types::I32, flags, addr, 0))
            }
        }
        Rvalue::StrEq { lhs, rhs, invert } => {
            let lhs_addr = lower_aggregate_operand(lhs, func, lctx, module, rt, backings, builder);
            let rhs_addr = lower_aggregate_operand(rhs, func, lctx, module, rt, backings, builder);
            let flags = default_mem_flags(builder);
            let l_len = builder.ins().load(types::I64, flags, lhs_addr, 8);
            let r_len = builder.ins().load(types::I64, flags, rhs_addr, 8);
            let same_len = builder.ins().icmp(IntCC::Equal, l_len, r_len);
            let cmp_bb = builder.create_block();
            let call_bb = builder.create_block();
            let merge_bb = builder.create_block();
            builder.append_block_param(merge_bb, types::I8);
            let zero8 = builder.ins().iconst(types::I8, 0);
            let one8 = builder.ins().iconst(types::I8, 1);
            builder
                .ins()
                .brif(same_len, cmp_bb, &[], merge_bb, &[zero8.into()]);

            builder.switch_to_block(cmp_bb);
            let l_ptr = builder.ins().load(types::I64, flags, lhs_addr, 0);
            let r_ptr = builder.ins().load(types::I64, flags, rhs_addr, 0);
            let same_ptr = builder.ins().icmp(IntCC::Equal, l_ptr, r_ptr);
            let zero64 = builder.ins().iconst(types::I64, 0);
            let is_empty = builder.ins().icmp(IntCC::Equal, l_len, zero64);
            let triv_eq = builder.ins().bor(same_ptr, is_empty);
            builder
                .ins()
                .brif(triv_eq, merge_bb, &[one8.into()], call_bb, &[]);

            builder.switch_to_block(call_bb);
            let fref = module.declare_func_in_func(rt.str_eq, builder.func);
            let call = builder.ins().call(fref, &[lhs_addr, rhs_addr]);
            let eq_call = builder.inst_results(call)[0];
            builder.ins().jump(merge_bb, &[eq_call.into()]);

            builder.switch_to_block(merge_bb);
            let eq = builder.block_params(merge_bb)[0];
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
            emit_inline_bounds_check(module, rt, idx, len, builder);
            let byte_addr = builder.ins().iadd(ptr, idx);
            Some(builder.ins().load(types::I8, flags, byte_addr, 0))
        }
        Rvalue::Len { target, target_ty } => match *lctx.types.underlying_kind(*target_ty) {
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
            TyKind::Array(_, n) => {
                let _ = lower_aggregate_operand(target, func, lctx, module, rt, backings, builder);
                Some(builder.ins().iconst(types::I64, n as i64))
            }
            _ => {
                if let Operand::Place(tp) = target
                    && tp.projections.is_empty()
                    && let PlaceBase::Local(lid) = tp.base
                    && let LocalBacking::RootedSlice { len, .. } = backings[lid.index()]
                {
                    return Some(builder.use_var(len));
                }
                let addr =
                    lower_aggregate_operand(target, func, lctx, module, rt, backings, builder);
                let flags = default_mem_flags(builder);
                Some(builder.ins().load(types::I64, flags, addr, 8))
            }
        },
        Rvalue::Cap { target, target_ty } => match *lctx.types.underlying_kind(*target_ty) {
            TyKind::Chan(_) => {
                let ch_ptr =
                    lower_scalar_operand(target, func, lctx, module, rt, backings, builder)?;
                let fref = module.declare_func_in_func(rt.chan_cap, builder.func);
                let call = builder.ins().call(fref, &[ch_ptr]);
                Some(builder.inst_results(call)[0])
            }
            TyKind::Array(_, n) => {
                let _ = lower_aggregate_operand(target, func, lctx, module, rt, backings, builder);
                Some(builder.ins().iconst(types::I64, n as i64))
            }
            _ => {
                if let Operand::Place(tp) = target
                    && tp.projections.is_empty()
                    && let PlaceBase::Local(lid) = tp.base
                    && let LocalBacking::RootedSlice { cap, .. } = backings[lid.index()]
                {
                    return Some(builder.use_var(cap));
                }
                let addr =
                    lower_aggregate_operand(target, func, lctx, module, rt, backings, builder);
                let flags = default_mem_flags(builder);
                Some(builder.ins().load(types::I64, flags, addr, 16))
            }
        },
        Rvalue::MapNew { key_ty, val_ty } => {
            let kl = lctx.layout_of(*key_ty);
            let vl = lctx.layout_of(*val_ty);
            let key_kind = if lctx.types.peel_newtype(*key_ty) == TyId::STRING {
                1i64
            } else {
                0i64
            };
            if vl.has_ext_bitmap() {
                let ks = builder.ins().iconst(types::I64, kl.size as i64);
                let kk = builder.ins().iconst(types::I64, key_kind);
                let val_desc = emit_type_desc_ptr(module, &vl, builder);
                let rt_fid = declare_lazy_rt_fn(
                    module,
                    "mink_rt_map_new_desc",
                    &[types::I64, types::I64, types::I64],
                    Some(types::I64),
                );
                let fref = module.declare_func_in_func(rt_fid, builder.func);
                let call = builder.ins().call(fref, &[ks, kk, val_desc]);
                Some(builder.inst_results(call)[0])
            } else {
                let ks = builder.ins().iconst(types::I64, kl.size as i64);
                let vs = builder.ins().iconst(types::I64, vl.size as i64);
                let kk = builder.ins().iconst(types::I64, key_kind);
                let vbm = builder.ins().iconst(types::I64, vl.ptr_bitmap as i64);
                let fref = module.declare_func_in_func(rt.map_new, builder.func);
                let call = builder.ins().call(fref, &[ks, vs, kk, vbm]);
                Some(builder.inst_results(call)[0])
            }
        }
        Rvalue::ChanNew { elem_ty, cap } => {
            let el = lctx.layout_of(*elem_ty);
            if el.has_ext_bitmap() {
                let cap_val = lower_scalar_operand(cap, func, lctx, module, rt, backings, builder)
                    .expect("chan cap must be scalar");
                let elem_desc = emit_type_desc_ptr(module, &el, builder);
                let rt_fid = declare_lazy_rt_fn(
                    module,
                    "mink_rt_chan_new_desc",
                    &[types::I64, types::I64],
                    Some(types::I64),
                );
                let fref = module.declare_func_in_func(rt_fid, builder.func);
                let call = builder.ins().call(fref, &[cap_val, elem_desc]);
                Some(builder.inst_results(call)[0])
            } else {
                let esize = builder.ins().iconst(types::I64, el.size as i64);
                let cap_val = lower_scalar_operand(cap, func, lctx, module, rt, backings, builder)
                    .expect("chan cap must be scalar");
                let ebm = builder.ins().iconst(types::I64, el.ptr_bitmap as i64);
                let fref = module.declare_func_in_func(rt.chan_new, builder.func);
                let call = builder.ins().call(fref, &[esize, cap_val, ebm]);
                Some(builder.inst_results(call)[0])
            }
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
                                if el.is_null_ptr_niche {
                                    // Zero the 8-byte niche Option[*T] slot (`None`) and pass a
                                    // separate 1-byte scratch `ok_out` so writing `ok` doesn't
                                    // clobber the received pointer at offset 0.
                                    builder.ins().store(flags, zero64, dst_addr, 0);
                                    let ok_slot = builder.create_sized_stack_slot(
                                        StackSlotData::new(StackSlotKind::ExplicitSlot, 1, 0),
                                    );
                                    let ok_addr = builder.ins().stack_addr(types::I64, ok_slot, 0);
                                    (dst_addr, ok_addr)
                                } else {
                                    // Zero 4-byte tag word so writing `u8` at byte 0 yields exact little-endian `u32` tag 0/1.
                                    let z32 = builder.ins().iconst(types::I32, 0);
                                    builder.ins().store(flags, z32, dst_addr, 0);
                                    let p_addr = if payload_off == 0 {
                                        dst_addr
                                    } else {
                                        builder.ins().iadd_imm_s(dst_addr, payload_off as i64)
                                    };
                                    (p_addr, dst_addr)
                                }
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
        | Rvalue::ArrayRepeat { .. }
        | Rvalue::EnumInit { .. }
        | Rvalue::MakeInterface { .. }
        | Rvalue::UpcastInterface { .. }
        | Rvalue::MakeClosure { .. }
        | Rvalue::MakeFnValue { .. }
        | Rvalue::Recover
        | Rvalue::StrLit(_)
        | Rvalue::StrConcat { .. }
        | Rvalue::StrDecodeRune { .. }
        | Rvalue::StrFromRune { .. }
        | Rvalue::StrToBytes(_)
        | Rvalue::BytesToStr(_)
        | Rvalue::StrToRunes(_)
        | Rvalue::RunesToStr(_)
        | Rvalue::SliceAlloc { .. }
        | Rvalue::SliceAppend { .. }
        | Rvalue::SliceSub { .. }
        | Rvalue::MapGet { .. }
        | Rvalue::ChanRecv { .. } => None,
        Rvalue::Unary { op, operand } => {
            let val = lower_scalar_operand(operand, func, lctx, module, rt, backings, builder)?;
            let op_ty = operand_ty(operand, func, lctx);
            let op_p = lctx.types.peel_newtype(op_ty);
            match op {
                UnaryOp::Neg => {
                    if lctx.types.is_float(op_p) {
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
            let ty_p = lctx.types.peel_newtype(ty);
            if lctx.types.is_float(ty_p) {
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
            let unsigned = lctx.types.is_unsigned_int(ty_p);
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

fn copy_memory(
    builder: &mut FunctionBuilder<'_>,
    target_config: TargetFrontendConfig,
    dst: Value,
    src: Value,
    size: u32,
    _align: u32,
) {
    if size == 0 {
        return;
    }
    if size > 64 {
        let len = builder
            .ins()
            .iconst(target_config.pointer_type(), i64::from(size));
        builder.call_memmove(target_config, dst, src, len);
        return;
    }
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
    let param_tys = kind.param_tys(lctx.types);
    let ret_ty = kind.return_ty();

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
                clif_scalar_type(pty, lctx.types).expect("macro intrinsic scalar param type");
            sig.params.push(AbiParam::new(clif_ty));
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
    // Inline hardware atomic operations directly to Cranelift atomic instructions (SeqCst)
    // so `std/sync` (`WaitGroup`, `Mutex`) and `std/sync/atomic` execute with zero call overhead.
    let atomic_flags = MemFlagsData::trusted();
    match kind {
        StdIntrinsic::AtomicLoadI64
        | StdIntrinsic::AtomicLoadU64
        | StdIntrinsic::AtomicLoadI32
        | StdIntrinsic::AtomicLoadBool => {
            let ty = match kind {
                StdIntrinsic::AtomicLoadI64 | StdIntrinsic::AtomicLoadU64 => types::I64,
                StdIntrinsic::AtomicLoadI32 => types::I32,
                StdIntrinsic::AtomicLoadBool => types::I8,
                _ => unreachable!(),
            };
            let ptr = lower_scalar_operand(&args[0], func, lctx, module, rt, backings, builder)
                .expect("atomic ptr");
            return Some(builder.ins().atomic_load(ty, atomic_flags, ptr));
        }
        StdIntrinsic::AtomicStoreI64
        | StdIntrinsic::AtomicStoreU64
        | StdIntrinsic::AtomicStoreI32
        | StdIntrinsic::AtomicStoreBool => {
            let ptr = lower_scalar_operand(&args[0], func, lctx, module, rt, backings, builder)
                .expect("atomic ptr");
            let val = lower_scalar_operand(&args[1], func, lctx, module, rt, backings, builder)
                .expect("atomic val");
            builder.ins().atomic_store(atomic_flags, val, ptr);
            return None;
        }
        StdIntrinsic::AtomicAddI64 | StdIntrinsic::AtomicAddU64 | StdIntrinsic::AtomicAddI32 => {
            let ty = match kind {
                StdIntrinsic::AtomicAddI64 | StdIntrinsic::AtomicAddU64 => types::I64,
                StdIntrinsic::AtomicAddI32 => types::I32,
                _ => unreachable!(),
            };
            let ptr = lower_scalar_operand(&args[0], func, lctx, module, rt, backings, builder)
                .expect("atomic ptr");
            let delta = lower_scalar_operand(&args[1], func, lctx, module, rt, backings, builder)
                .expect("atomic delta");
            let old = builder
                .ins()
                .atomic_rmw(ty, atomic_flags, AtomicRmwOp::Add, ptr, delta);
            // Match Go `atomic.*.Add` semantics: return the NEW value (`old.wrapping_add(delta)`).
            return Some(builder.ins().iadd(old, delta));
        }
        StdIntrinsic::AtomicSwapI64
        | StdIntrinsic::AtomicSwapU64
        | StdIntrinsic::AtomicSwapI32
        | StdIntrinsic::AtomicSwapBool => {
            let ty = match kind {
                StdIntrinsic::AtomicSwapI64 | StdIntrinsic::AtomicSwapU64 => types::I64,
                StdIntrinsic::AtomicSwapI32 => types::I32,
                StdIntrinsic::AtomicSwapBool => types::I8,
                _ => unreachable!(),
            };
            let ptr = lower_scalar_operand(&args[0], func, lctx, module, rt, backings, builder)
                .expect("atomic ptr");
            let new_val = lower_scalar_operand(&args[1], func, lctx, module, rt, backings, builder)
                .expect("atomic new val");
            return Some(builder.ins().atomic_rmw(
                ty,
                atomic_flags,
                AtomicRmwOp::Xchg,
                ptr,
                new_val,
            ));
        }
        StdIntrinsic::AtomicCasI64
        | StdIntrinsic::AtomicCasU64
        | StdIntrinsic::AtomicCasI32
        | StdIntrinsic::AtomicCasBool => {
            let ptr = lower_scalar_operand(&args[0], func, lctx, module, rt, backings, builder)
                .expect("atomic ptr");
            let old_val = lower_scalar_operand(&args[1], func, lctx, module, rt, backings, builder)
                .expect("atomic old val");
            let new_val = lower_scalar_operand(&args[2], func, lctx, module, rt, backings, builder)
                .expect("atomic new val");
            let prev = builder
                .ins()
                .atomic_cas(atomic_flags, ptr, old_val, new_val);
            return Some(builder.ins().icmp(IntCC::Equal, prev, old_val));
        }
        _ => {}
    }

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

fn declare_lazy_rt_fn<M: Module>(
    module: &mut M,
    name: &str,
    params: &[types::Type],
    ret: Option<types::Type>,
) -> ClifFuncId {
    let mut sig = Signature::new(module.isa().default_call_conv());
    for &p in params {
        sig.params.push(AbiParam::new(p));
    }
    if let Some(r) = ret {
        sig.returns.push(AbiParam::new(r));
    }
    module
        .declare_function(name, Linkage::Import, &sig)
        .expect("failed to declare runtime helper")
}

fn coerce_int_to_rune_i32(
    val: Value,
    src_ty: TyId,
    types_arena: &TypeArena,
    builder: &mut FunctionBuilder<'_>,
) -> Value {
    match types_arena.underlying_kind(src_ty) {
        // I32 passes directly; U32 bit-reinterpretation maps >= 0x8000_0000 to negative i32
        // and 0x11_0000..=0x7FFF_FFFF to > 0x10_FFFF — both become U+FFFD in mink_rt_str_from_rune.
        TyKind::I32 | TyKind::U32 => val,
        TyKind::I8 | TyKind::I16 => builder.ins().sextend(types::I32, val),
        TyKind::U8 | TyKind::U16 => builder.ins().uextend(types::I32, val),
        // For signed/unsigned 64-bit ints: a single unsigned comparison `val <= 0x10_FFFF`
        // rejects BOTH negative signed values (bit 63 set) AND values > 0x10_FFFF.
        TyKind::Int | TyKind::Uint | TyKind::I64 | TyKind::U64 | TyKind::IntVar(_) => {
            let max_cp = builder.ins().iconst(types::I64, 0x10_FFFF);
            let in_range = builder
                .ins()
                .icmp(IntCC::UnsignedLessThanOrEqual, val, max_cp);
            let narrowed = builder.ins().ireduce(types::I32, val);
            let replacement = builder.ins().iconst(types::I32, 0xFFFD);
            builder.ins().select(in_range, narrowed, replacement)
        }
        _ => builder.ins().iconst(types::I32, 0xFFFD),
    }
}

#[cfg(test)]
mod tests {
    use std::str::FromStr;

    use super::*;

    #[test]
    fn panic_frame_layout_matches_host_runtime() {
        let host = Triple::host();
        let expected_size = std::mem::size_of::<mink_rt::MinkPanicFrame>() as u32;
        let expected_align_shift =
            std::mem::align_of::<mink_rt::MinkPanicFrame>().trailing_zeros() as u8;
        assert_eq!(
            panic_frame_layout(&host),
            (expected_size, expected_align_shift),
            "panic_frame_layout(&Triple::host()) must match mink_rt::MinkPanicFrame"
        );
    }

    #[test]
    fn panic_frame_layout_all_supported_triples() {
        let cases = [
            ("x86_64-unknown-linux-gnu", (88, 3)),
            ("x86_64-apple-darwin", (88, 3)),
            ("x86_64-unknown-freebsd", (88, 3)),
            ("x86_64-pc-windows-msvc", (272, 4)),
            ("x86_64-pc-windows-gnu", (272, 4)),
            ("aarch64-unknown-linux-gnu", (192, 4)),
            ("aarch64-apple-darwin", (192, 4)),
        ];
        for (triple_str, expected) in cases {
            let triple = Triple::from_str(triple_str).expect("valid target triple");
            assert_eq!(
                panic_frame_layout(&triple),
                expected,
                "layout mismatch for {triple_str}"
            );
        }
    }

    #[test]
    fn extern_signature_subword_extensions_and_types() {
        use cranelift_codegen::ir::ArgumentExtension;
        use mink_mono::ExternFuncId;

        let mut arena = TypeArena::new();
        let ptr_u8 = arena.ptr(TyId::U8);

        let all_params = vec![
            TyId::BOOL,
            TyId::I8,
            TyId::U8,
            TyId::I16,
            TyId::U16,
            TyId::I32,
            TyId::U32,
            TyId::I64,
            TyId::U64,
            TyId::INT,
            TyId::UINT,
            TyId::F32,
            TyId::F64,
            ptr_u8,
        ];
        let ef_void = MirExternFunc {
            id: ExternFuncId(0),
            name: "f".to_owned(),
            c_link_name: "f".to_owned(),
            link_libs: Vec::new(),
            params: all_params,
            ret: TyId::UNIT,
            span: Span::DUMMY,
        };
        let sig = build_extern_signature(&ef_void, &arena, CallConv::SystemV);
        assert!(sig.returns.is_empty());
        let expected_params = [
            (types::I8, ArgumentExtension::Uext),  // bool
            (types::I8, ArgumentExtension::Sext),  // i8
            (types::I8, ArgumentExtension::Uext),  // u8
            (types::I16, ArgumentExtension::Sext), // i16
            (types::I16, ArgumentExtension::Uext), // u16
            (types::I32, ArgumentExtension::None), // i32
            (types::I32, ArgumentExtension::None), // u32
            (types::I64, ArgumentExtension::None), // i64
            (types::I64, ArgumentExtension::None), // u64
            (types::I64, ArgumentExtension::None), // int
            (types::I64, ArgumentExtension::None), // uint
            (types::F32, ArgumentExtension::None), // f32
            (types::F64, ArgumentExtension::None), // f64
            (types::I64, ArgumentExtension::None), // *u8
        ];
        assert_eq!(sig.params.len(), expected_params.len());
        for (got, (exp_ty, exp_ext)) in sig.params.iter().zip(expected_params) {
            assert_eq!(got.value_type, exp_ty);
            assert_eq!(got.extension, exp_ext);
        }

        for (ret_ty, exp_ty, exp_ext) in [
            (TyId::BOOL, types::I8, ArgumentExtension::Uext),
            (TyId::I8, types::I8, ArgumentExtension::Sext),
            (TyId::U8, types::I8, ArgumentExtension::Uext),
            (TyId::I16, types::I16, ArgumentExtension::Sext),
            (TyId::U16, types::I16, ArgumentExtension::Uext),
            (TyId::F64, types::F64, ArgumentExtension::None),
            (ptr_u8, types::I64, ArgumentExtension::None),
        ] {
            let ef = MirExternFunc {
                id: ExternFuncId(1),
                name: "r".to_owned(),
                c_link_name: "r".to_owned(),
                link_libs: Vec::new(),
                params: Vec::new(),
                ret: ret_ty,
                span: Span::DUMMY,
            };
            let s = build_extern_signature(&ef, &arena, CallConv::SystemV);
            assert_eq!(s.returns.len(), 1);
            assert_eq!(s.returns[0].value_type, exp_ty);
            assert_eq!(s.returns[0].extension, exp_ext);
        }
    }
}
