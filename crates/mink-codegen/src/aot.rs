use std::collections::HashSet;
use std::ffi::OsString;
use std::fmt::Write;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use cranelift_codegen::control::ControlPlane;
use cranelift_codegen::ir::{
    AbiParam, InstBuilder, MemFlagsData, Signature, StackSlotData, StackSlotKind, types,
};
use cranelift_codegen::settings::{self, Configurable};
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext};
use cranelift_module::{DataId, Linkage, Module};
use cranelift_object::{ObjectBuilder, ObjectModule};
use mink_diagnostics::{Diagnostic, DiagnosticBag};
use mink_mir::MirPackage;
use mink_sema::{TyId, TyKind, TypeArena};
use mink_span::SourceMap;
use target_lexicon::{
    Architecture, BinaryFormat as TripleBinaryFormat, Environment, OperatingSystem, Triple,
};

use crate::dwarf::{
    CompiledFuncDebug, SourceLocTable, collect_source_files, emit_aot_debug_table, emit_dwarf,
    extract_compiled_func_debug,
};
use crate::lower::{
    LayoutCache, compute_func_may_safepoint, configure_frame_pointers, configure_probestack,
    declare_all_extern_funcs, declare_all_fn_wrappers, declare_all_functions, declare_all_globals,
    declare_all_go_thunks, declare_all_vtables, declare_runtime_helpers, define_all_fn_wrappers,
    define_all_globals, define_all_go_thunks, define_all_vtables, lower_function,
};
use crate::options::{CodegenOptions, OptLevel, configure_opt_level, validate_target_triple};

pub(crate) fn make_object_module_with_options(
    triple: &Triple,
    opt_level: OptLevel,
    emit_unwind: bool,
    diagnostics: &mut DiagnosticBag,
) -> Option<ObjectModule> {
    validate_target_triple(triple, diagnostics)?;

    let mut flag_builder = settings::builder();
    flag_builder
        .set("use_colocated_libcalls", "false")
        .expect("valid use_colocated_libcalls setting");
    flag_builder
        .set("is_pic", "true")
        .expect("valid is_pic setting");
    flag_builder
        .set("log2_min_function_alignment", "4")
        .expect("valid log2_min_function_alignment setting");
    configure_opt_level(&mut flag_builder, opt_level);
    configure_probestack(&mut flag_builder);
    configure_frame_pointers(&mut flag_builder);

    let isa_builder = if *triple == Triple::host() {
        match cranelift_native::builder() {
            Ok(b) => b,
            Err(msg) => {
                diagnostics.push(
                    Diagnostic::error(format!(
                        "host architecture is not supported by Cranelift: {msg}"
                    ))
                    .with_code("E0301"),
                );
                return None;
            }
        }
    } else {
        match cranelift_codegen::isa::lookup(triple.clone()) {
            Ok(b) => b,
            Err(err) => {
                diagnostics.push(
                    Diagnostic::error(format!(
                        "unsupported target triple `{triple}`: Cranelift ISA unavailable: {err}"
                    ))
                    .with_code("E0318"),
                );
                return None;
            }
        }
    };
    let isa = match isa_builder.finish(settings::Flags::new(flag_builder)) {
        Ok(isa) => isa,
        Err(err) => {
            diagnostics.push(
                Diagnostic::error(format!("failed to build Cranelift ISA: {err}"))
                    .with_code("E0301"),
            );
            return None;
        }
    };

    let mut obj_builder = match ObjectBuilder::new(
        isa,
        "mink_module",
        cranelift_module::default_libcall_names(),
    ) {
        Ok(b) => b,
        Err(err) => {
            diagnostics.push(
                Diagnostic::error(format!("failed to initialize object builder: {err}"))
                    .with_code("E0301"),
            );
            return None;
        }
    };
    // `cranelift-object` panics/errors if `unwind_info(true)` is enabled on Mach-O targets.
    if emit_unwind && triple.binary_format != TripleBinaryFormat::Macho {
        obj_builder.unwind_info(true);
    }
    Some(ObjectModule::new(obj_builder))
}

/// Marks statically linked `mink_rt_*`, `mink_fn_*`, and `__mink_*` imports as colocated on ELF
/// and Mach-O AOT objects so Cranelift emits direct 5-byte `call rel32` instructions instead of
/// `lea sym@GOTPCREL(%rip), %rax; call *%rax` indirect register calls.
pub(crate) fn mark_aot_colocated_calls(
    module: &ObjectModule,
    func: &mut cranelift_codegen::ir::Function,
) {
    let binfmt = module.isa().triple().binary_format;
    if !matches!(binfmt, TripleBinaryFormat::Elf | TripleBinaryFormat::Macho) {
        return;
    }
    let decls = module.declarations();
    let to_mark: Vec<_> = func
        .dfg
        .ext_funcs
        .iter()
        .filter_map(|(fref, ext)| {
            if ext.colocated {
                return None;
            }
            if let cranelift_codegen::ir::ExternalName::User(name_ref) = ext.name {
                let user = &func.params.user_named_funcs()[name_ref];
                if user.namespace == 0 {
                    let fid = cranelift_module::FuncId::from_u32(user.index);
                    if let Some(name) = decls.get_function_decl(fid).name.as_deref()
                        && (name.starts_with("mink_rt_")
                            || name.starts_with("mink_fn_")
                            || name.starts_with("__mink_"))
                    {
                        return Some(fref);
                    }
                }
            }
            None
        })
        .collect();
    for fref in to_mark {
        func.dfg.ext_funcs[fref].colocated = true;
    }
}

#[cfg(test)]
fn make_object_module_for_target(
    triple: &Triple,
    emit_unwind: bool,
    diagnostics: &mut DiagnosticBag,
) -> Option<ObjectModule> {
    make_object_module_with_options(triple, OptLevel::O0, emit_unwind, diagnostics)
}

/// Lowers `pkg` into deterministic Cranelift CLIF IR text for inspection and snapshot testing.
pub fn emit_clif_text(pkg: &mut MirPackage, diagnostics: &mut DiagnosticBag) -> Option<String> {
    emit_clif_text_with_options(pkg, &CodegenOptions::default(), diagnostics)
}

/// Lowers `pkg` into Cranelift CLIF IR text using `opts` (`target`, `opt_level`), invoking
/// Cranelift's middle-end optimizer (`ctx.optimize`) whenever `opts.opt_level != OptLevel::O0`.
pub fn emit_clif_text_with_options(
    pkg: &mut MirPackage,
    opts: &CodegenOptions,
    diagnostics: &mut DiagnosticBag,
) -> Option<String> {
    let triple = opts.effective_triple();
    let mut module = make_object_module_with_options(&triple, opts.opt_level, false, diagnostics)?;
    let mut layout_cache = LayoutCache::new();
    let func_ids = declare_all_functions(pkg, &mut module, diagnostics)?;
    let global_ids = declare_all_globals(pkg, &mut module, diagnostics)?;
    let vtable_ids = declare_all_vtables(pkg, &mut module, diagnostics)?;
    let fn_wrappers = declare_all_fn_wrappers(pkg, &mut module, diagnostics)?;
    let go_thunks = declare_all_go_thunks(pkg, &mut module, &mut layout_cache, diagnostics)?;
    let rt = declare_runtime_helpers(&mut module, diagnostics)?;
    let extern_ids = declare_all_extern_funcs(pkg, &mut module, diagnostics)?;
    let func_may_safepoint = compute_func_may_safepoint(pkg);

    let mut ctx = module.make_context();
    let mut fb_ctx = FunctionBuilderContext::new();
    let mut out = String::new();

    for i in 0..pkg.functions.len() {
        if i > 0 {
            out.push('\n');
        }
        ctx.clear();
        lower_function(
            i,
            pkg,
            &func_may_safepoint,
            &mut module,
            &func_ids,
            &global_ids,
            &vtable_ids,
            &fn_wrappers,
            &go_thunks,
            &rt,
            &extern_ids,
            &mut layout_cache,
            &mut ctx,
            &mut fb_ctx,
            None,
        );
        if opts.opt_level != OptLevel::O0
            && let Err(err) = ctx.optimize(module.isa(), &mut ControlPlane::default())
        {
            diagnostics.push(
                Diagnostic::error(format!(
                    "Cranelift optimization failed on `{}`: {err}",
                    pkg.functions[i].name
                ))
                .with_code("E0302"),
            );
            return None;
        }
        let _ = writeln!(out, "; fn {}", pkg.functions[i].name);
        let _ = write!(out, "{}", ctx.func.display());
    }

    Some(out)
}

/// Compiles `pkg` into a native relocatable object file (`.o` bytes) via `cranelift-object`
/// with DWARF debug info and `.eh_frame` (on non-Mach-O targets) enabled by default.
pub fn compile_to_object(pkg: &mut MirPackage, diagnostics: &mut DiagnosticBag) -> Option<Vec<u8>> {
    compile_to_object_with_sources(pkg, None, diagnostics)
}

/// Compiles `pkg` for the host target into a native relocatable object file with full DWARF v4
/// debug info, `.eh_frame` (on non-Mach-O targets), and static `MinkDebugTable` registration.
pub fn compile_to_object_with_sources(
    pkg: &mut MirPackage,
    sources: Option<&SourceMap>,
    diagnostics: &mut DiagnosticBag,
) -> Option<Vec<u8>> {
    compile_to_object_with_options(pkg, sources, &CodegenOptions::default(), diagnostics)
}

/// Compiles `pkg` for an explicit target `triple` into a relocatable object file (`.o` bytes),
/// optionally emitting DWARF v4 sections, `.eh_frame` (on non-Mach-O), and AOT `MinkDebugTable`.
pub fn compile_to_object_for_target(
    pkg: &mut MirPackage,
    sources: Option<&SourceMap>,
    triple: &Triple,
    debug_info: bool,
    diagnostics: &mut DiagnosticBag,
) -> Option<Vec<u8>> {
    let opts = CodegenOptions {
        target: Some(triple.clone()),
        debug_info,
        ..CodegenOptions::default()
    };
    compile_to_object_with_options(pkg, sources, &opts, diagnostics)
}

/// Compiles `pkg` into a single relocatable object file using full [`CodegenOptions`]
/// (`opt_level`, `target`, `debug_info`).
pub fn compile_to_object_with_options(
    pkg: &mut MirPackage,
    sources: Option<&SourceMap>,
    opts: &CodegenOptions,
    diagnostics: &mut DiagnosticBag,
) -> Option<Vec<u8>> {
    let triple = opts.effective_triple();
    let debug_info = opts.debug_info;
    let mut module =
        make_object_module_with_options(&triple, opts.opt_level, debug_info, diagnostics)?;
    let mut layout_cache = LayoutCache::new();
    let func_ids = declare_all_functions(pkg, &mut module, diagnostics)?;
    let global_ids = declare_all_globals(pkg, &mut module, diagnostics)?;
    let vtable_ids = declare_all_vtables(pkg, &mut module, diagnostics)?;
    let fn_wrappers = declare_all_fn_wrappers(pkg, &mut module, diagnostics)?;
    let go_thunks = declare_all_go_thunks(pkg, &mut module, &mut layout_cache, diagnostics)?;
    let rt = declare_runtime_helpers(&mut module, diagnostics)?;
    let extern_ids = declare_all_extern_funcs(pkg, &mut module, diagnostics)?;
    let func_may_safepoint = compute_func_may_safepoint(pkg);

    let mut ctx = module.make_context();
    let mut fb_ctx = FunctionBuilderContext::new();
    let mut srcloc_table = SourceLocTable::new();
    let mut compiled_funcs: Vec<CompiledFuncDebug> = Vec::with_capacity(pkg.functions.len());

    for i in 0..pkg.functions.len() {
        ctx.clear();
        let srclocs = if debug_info {
            sources.map(|sm| (sm, &mut srcloc_table))
        } else {
            None
        };
        lower_function(
            i,
            pkg,
            &func_may_safepoint,
            &mut module,
            &func_ids,
            &global_ids,
            &vtable_ids,
            &fn_wrappers,
            &go_thunks,
            &rt,
            &extern_ids,
            &mut layout_cache,
            &mut ctx,
            &mut fb_ctx,
            srclocs,
        );
        let clif_id = func_ids[i].expect("function must be declared");
        mark_aot_colocated_calls(&module, &mut ctx.func);
        if let Err(err) = module.define_function(clif_id, &mut ctx) {
            diagnostics.push(
                Diagnostic::error(format!(
                    "Cranelift AOT failed on `{}`: {err}",
                    pkg.functions[i].name
                ))
                .with_code("E0302"),
            );
            return None;
        }
        if debug_info {
            let is_pkg_init = pkg.pkg_init == Some(pkg.functions[i].id);
            compiled_funcs.push(extract_compiled_func_debug(
                clif_id,
                &pkg.functions[i],
                is_pkg_init,
                sources,
                &mut srcloc_table,
                &ctx,
            ));
        }
    }

    define_all_globals(pkg, &mut module, &global_ids, diagnostics)?;
    define_all_vtables(
        pkg,
        &func_may_safepoint,
        &mut module,
        &func_ids,
        &vtable_ids,
        &rt,
        &mut layout_cache,
        &mut ctx,
        &mut fb_ctx,
        diagnostics,
    )?;
    define_all_fn_wrappers(
        pkg,
        &mut module,
        &func_ids,
        &fn_wrappers,
        &mut ctx,
        &mut fb_ctx,
        diagnostics,
    )?;
    define_all_go_thunks(
        pkg,
        &func_may_safepoint,
        &mut module,
        &func_ids,
        &go_thunks,
        &rt,
        &mut layout_cache,
        &mut ctx,
        &mut fb_ctx,
        diagnostics,
    )?;

    let source_files = collect_source_files(sources);
    let pkg_init_id = pkg.pkg_init.and_then(|id| func_ids[id.index()]);
    if let Some((idx, main_fn)) = pkg
        .functions
        .iter()
        .enumerate()
        .find(|(_, f)| f.name == "main" && Some(f.id) != pkg.pkg_init)
        && main_fn.params.is_empty()
        && !pkg.types.is_aggregate(main_fn.return_ty)
    {
        let debug_table_id = if debug_info {
            Some(emit_aot_debug_table(
                &mut module,
                &source_files,
                &compiled_funcs,
                diagnostics,
            )?)
        } else {
            None
        };
        let user_main_id = func_ids[idx].expect("user main must be declared");
        emit_c_main_wrapper(
            &mut module,
            debug_table_id.as_slice(),
            pkg_init_id,
            user_main_id,
            main_fn.return_ty,
            &pkg.types,
            &mut ctx,
            &mut fb_ctx,
            diagnostics,
        )?;
    }

    let mut product = module.finish();
    if debug_info
        && let Err(err) = emit_dwarf(&mut product, &compiled_funcs, &source_files, &triple)
    {
        diagnostics.push(
            Diagnostic::error(format!("failed to emit DWARF debug info: {err}")).with_code("E0303"),
        );
        return None;
    }

    match product.emit() {
        Ok(bytes) => Some(bytes),
        Err(err) => {
            diagnostics.push(
                Diagnostic::error(format!("failed to emit native object file: {err}"))
                    .with_code("E0303"),
            );
            None
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_c_main_wrapper(
    module: &mut ObjectModule,
    debug_table_ids: &[DataId],
    pkg_init_id: Option<cranelift_module::FuncId>,
    user_main_id: cranelift_module::FuncId,
    user_ret_ty: TyId,
    types_arena: &TypeArena,
    ctx: &mut cranelift_codegen::Context,
    fb_ctx: &mut FunctionBuilderContext,
    diagnostics: &mut DiagnosticBag,
) -> Option<()> {
    let call_conv = module.isa().default_call_conv();

    let mut rt_init_sig = Signature::new(call_conv);
    rt_init_sig.params.push(AbiParam::new(types::I32));
    rt_init_sig.params.push(AbiParam::new(types::I64));
    let rt_init_id =
        match module.declare_function("mink_rt_init_args", Linkage::Import, &rt_init_sig) {
            Ok(id) => id,
            Err(err) => {
                diagnostics.push(
                    Diagnostic::error(format!("failed to import `mink_rt_init_args`: {err}"))
                        .with_code("E0304"),
                );
                return None;
            }
        };

    let rt_reg_debug_id = if !debug_table_ids.is_empty() {
        let mut rt_reg_debug_sig = Signature::new(call_conv);
        rt_reg_debug_sig.params.push(AbiParam::new(types::I64));
        match module.declare_function(
            "mink_rt_register_debug_table",
            Linkage::Import,
            &rt_reg_debug_sig,
        ) {
            Ok(id) => Some(id),
            Err(err) => {
                diagnostics.push(
                    Diagnostic::error(format!(
                        "failed to import `mink_rt_register_debug_table`: {err}"
                    ))
                    .with_code("E0304"),
                );
                return None;
            }
        }
    } else {
        None
    };

    let rt_void_sig = Signature::new(call_conv);
    let mut rt_run_main_sig = Signature::new(call_conv);
    rt_run_main_sig.params.push(AbiParam::new(types::I64)); // entry fn(*mut u8)
    rt_run_main_sig.params.push(AbiParam::new(types::I64)); // arg_ptr *mut u8
    let rt_run_main_id =
        match module.declare_function("mink_rt_run_main", Linkage::Import, &rt_run_main_sig) {
            Ok(id) => id,
            Err(err) => {
                diagnostics.push(
                    Diagnostic::error(format!("failed to import `mink_rt_run_main`: {err}"))
                        .with_code("E0304"),
                );
                return None;
            }
        };

    let rt_flush_id =
        match module.declare_function("mink_rt_flush_stdio", Linkage::Import, &rt_void_sig) {
            Ok(id) => id,
            Err(err) => {
                diagnostics.push(
                    Diagnostic::error(format!("failed to import `mink_rt_flush_stdio`: {err}"))
                        .with_code("E0304"),
                );
                return None;
            }
        };

    // Emit local thunk `__mink_main_thunk(out_exit_ptr: *mut i32)` executed inside Mink's
    // M:N scheduler as the initial main goroutine (matching Go's `runtime.main`).
    let mut thunk_sig = Signature::new(call_conv);
    thunk_sig.params.push(AbiParam::new(types::I64));
    let thunk_id = match module.declare_function("__mink_main_thunk", Linkage::Local, &thunk_sig) {
        Ok(id) => id,
        Err(err) => {
            diagnostics.push(
                Diagnostic::error(format!("failed to declare `__mink_main_thunk`: {err}"))
                    .with_code("E0304"),
            );
            return None;
        }
    };

    ctx.clear();
    ctx.func.signature = thunk_sig;
    {
        let mut builder = FunctionBuilder::new(&mut ctx.func, fb_ctx);
        let entry = builder.create_block();
        builder.append_block_params_for_function_params(entry);
        builder.switch_to_block(entry);
        builder.seal_block(entry);

        let out_ptr = builder.block_params(entry)[0];

        if let Some(init_id) = pkg_init_id {
            let init_ref = module.declare_func_in_func(init_id, builder.func);
            let aot_owner_tag = builder.ins().iconst(types::I64, 0);
            builder.ins().call(init_ref, &[aot_owner_tag]);
        }

        let user_main_ref = module.declare_func_in_func(user_main_id, builder.func);
        let call = builder.ins().call(user_main_ref, &[]);

        let exit_code = match types_arena.underlying_kind(user_ret_ty) {
            TyKind::Unit => builder.ins().iconst(types::I32, 0),
            TyKind::I32 | TyKind::U32 => builder.inst_results(call)[0],
            TyKind::Int | TyKind::Uint | TyKind::I64 | TyKind::U64 => {
                let v = builder.inst_results(call)[0];
                builder.ins().ireduce(types::I32, v)
            }
            _ => builder.ins().iconst(types::I32, 0),
        };

        builder
            .ins()
            .store(MemFlagsData::trusted(), exit_code, out_ptr, 0);
        builder.ins().return_(&[]);
        builder.finalize(module.target_config());
    }
    if let Err(err) = module.define_function(thunk_id, ctx) {
        diagnostics.push(
            Diagnostic::error(format!("failed to define `__mink_main_thunk`: {err}"))
                .with_code("E0304"),
        );
        return None;
    }

    let mut main_sig = Signature::new(call_conv);
    main_sig.params.push(AbiParam::new(types::I32)); // argc
    main_sig.params.push(AbiParam::new(types::I64)); // argv
    main_sig.returns.push(AbiParam::new(types::I32));
    let c_main_id = match module.declare_function("main", Linkage::Export, &main_sig) {
        Ok(id) => id,
        Err(err) => {
            diagnostics.push(
                Diagnostic::error(format!("failed to declare C entry `main`: {err}"))
                    .with_code("E0304"),
            );
            return None;
        }
    };

    ctx.clear();
    ctx.func.signature = main_sig;
    let mut builder = FunctionBuilder::new(&mut ctx.func, fb_ctx);
    let entry = builder.create_block();
    builder.append_block_params_for_function_params(entry);
    builder.switch_to_block(entry);
    builder.seal_block(entry);

    let argc = builder.block_params(entry)[0];
    let argv = builder.block_params(entry)[1];

    let rt_init_ref = module.declare_func_in_func(rt_init_id, builder.func);
    builder.ins().call(rt_init_ref, &[argc, argv]);

    if let Some(reg_id) = rt_reg_debug_id {
        let reg_ref = module.declare_func_in_func(reg_id, builder.func);
        for &table_id in debug_table_ids {
            let table_gv = module.declare_data_in_func(table_id, builder.func);
            let table_ptr = builder.ins().symbol_value(types::I64, table_gv);
            builder.ins().call(reg_ref, &[table_ptr]);
        }
    }

    let exit_slot =
        builder.create_sized_stack_slot(StackSlotData::new(StackSlotKind::ExplicitSlot, 4, 2));
    let exit_ptr = builder.ins().stack_addr(types::I64, exit_slot, 0);
    let zero_i32 = builder.ins().iconst(types::I32, 0);
    builder
        .ins()
        .store(MemFlagsData::trusted(), zero_i32, exit_ptr, 0);

    let thunk_ref = module.declare_func_in_func(thunk_id, builder.func);
    let thunk_addr = builder.ins().func_addr(types::I64, thunk_ref);
    let run_main_ref = module.declare_func_in_func(rt_run_main_id, builder.func);
    builder.ins().call(run_main_ref, &[thunk_addr, exit_ptr]);

    let rt_flush_ref = module.declare_func_in_func(rt_flush_id, builder.func);
    builder.ins().call(rt_flush_ref, &[]);

    let exit_code = builder
        .ins()
        .load(types::I32, MemFlagsData::trusted(), exit_ptr, 0);
    builder.ins().return_(&[exit_code]);
    builder.finalize(module.target_config());

    if let Err(err) = module.define_function(c_main_id, ctx) {
        diagnostics.push(
            Diagnostic::error(format!("failed to define C entry `main`: {err}")).with_code("E0304"),
        );
        return None;
    }
    Some(())
}

fn runtime_staticlib_filenames(triple: &Triple) -> &'static [&'static str] {
    if matches!(
        (triple.operating_system, triple.environment),
        (OperatingSystem::Windows, Environment::Msvc)
    ) {
        &["mink_rt.lib", "libmink_rt.a"]
    } else {
        &["libmink_rt.a"]
    }
}

pub(crate) fn runtime_staticlib_candidates(
    target: Option<&Triple>,
    host: &Triple,
    exe_dir: Option<&Path>,
) -> Vec<PathBuf> {
    let effective = target.unwrap_or(host);
    let is_host = effective == host;
    let names = runtime_staticlib_filenames(effective);
    let triple_str = effective.to_string();
    let mut out = Vec::new();

    // 1. Target-triple-scoped Cargo build directories first.
    if let Some(dir) = exe_dir
        && let Some(target_root) = dir
            .ancestors()
            .find(|p| p.file_name().is_some_and(|n| n == "target"))
    {
        for name in names {
            out.push(target_root.join(&triple_str).join("release").join(name));
            out.push(target_root.join(&triple_str).join("debug").join(name));
        }
    }
    for name in names {
        for base in [
            PathBuf::from("target").join(&triple_str),
            PathBuf::from("../../target").join(&triple_str),
        ] {
            out.push(base.join("release").join(name));
            out.push(base.join("debug").join(name));
        }
    }

    // 2. Host fallback paths ONLY when linking for the host target — NEVER return a host
    //    `libmink_rt.a` when cross-compiling for a foreign target!
    if is_host {
        if let Some(dir) = exe_dir {
            for name in names {
                out.push(dir.join(name));
                out.push(dir.join("..").join(name));
            }
        }
        for name in names {
            for rel in [
                PathBuf::from("target/debug").join(name),
                PathBuf::from("target/release").join(name),
                PathBuf::from("../../target/debug").join(name),
                PathBuf::from("../../target/release").join(name),
            ] {
                out.push(rel);
            }
        }
    }

    out
}

/// Locates `libmink_rt.a` for host AOT linking, checking `MINK_RT_LIB`, directories adjacent to
/// the running executable, and workspace `target/{debug,release}/libmink_rt.a` paths.
pub fn find_runtime_staticlib() -> Option<PathBuf> {
    find_runtime_staticlib_for_target(None)
}

/// Locates the `mink-rt` staticlib for `target` (`None` defaults to host).
///
/// Always checks `MINK_RT_LIB` first, then target-scoped `target/<triple>/{release,debug}/...`.
/// Never falls back to host `target/{debug,release}/libmink_rt.a` for a foreign cross target.
pub fn find_runtime_staticlib_for_target(target: Option<&Triple>) -> Option<PathBuf> {
    if let Ok(explicit) = std::env::var("MINK_RT_LIB") {
        let p = PathBuf::from(explicit);
        if p.exists() {
            return Some(p);
        }
    }
    let host = Triple::host();
    let exe_dir = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(Path::to_path_buf));
    runtime_staticlib_candidates(target, &host, exe_dir.as_deref())
        .into_iter()
        .find(|candidate| candidate.exists())
}

/// Additional linker libraries and search directories for AOT executable linking.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LinkOptions {
    /// Native library names forwarded as `-l<name>` (e.g., `"m"`, `"z"`).
    pub libs: Vec<String>,
    /// Native library search directories forwarded as `-L <dir>`.
    pub search_dirs: Vec<PathBuf>,
}

/// Returns target-OS system libraries appended at the tail of the linker invocation.
pub(crate) fn tail_system_libs(triple: &Triple) -> &'static [&'static str] {
    match triple.operating_system {
        OperatingSystem::Linux
        | OperatingSystem::Freebsd
        | OperatingSystem::Netbsd
        | OperatingSystem::Openbsd
        | OperatingSystem::Dragonfly => &["pthread", "dl", "m"],
        os if os.is_like_darwin() => &["System"],
        OperatingSystem::Windows => &["ws2_32", "kernel32", "userenv", "bcrypt"],
        _ => &[],
    }
}

fn find_in_path(tool: &str) -> bool {
    let Some(path_var) = std::env::var_os("PATH") else {
        return false;
    };
    for dir in std::env::split_paths(&path_var) {
        if dir.join(tool).is_file() {
            return true;
        }
    }
    false
}

/// Resolves the C compiler / linker executable and any target prefix flags (`--target=<triple>`).
pub(crate) fn resolve_linker_program(
    triple: &Triple,
    host: &Triple,
    mink_cc: Option<&str>,
    has_tool: impl Fn(&str) -> bool,
) -> Result<(String, Vec<OsString>), String> {
    if let Some(raw) = mink_cc {
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            if trimmed.contains('\0') {
                return Err("`MINK_CC` cannot contain NUL bytes".to_owned());
            }
            return Ok((trimmed.to_owned(), Vec::new()));
        }
    }

    if triple == host {
        return Ok(("cc".to_owned(), Vec::new()));
    }

    match (
        &triple.architecture,
        triple.operating_system,
        triple.environment,
    ) {
        (Architecture::Aarch64(_), OperatingSystem::Linux, Environment::Musl)
            if has_tool("aarch64-linux-musl-gcc") =>
        {
            Ok(("aarch64-linux-musl-gcc".to_owned(), Vec::new()))
        }
        (Architecture::X86_64, OperatingSystem::Linux, Environment::Musl)
            if has_tool("x86_64-linux-musl-gcc") =>
        {
            Ok(("x86_64-linux-musl-gcc".to_owned(), Vec::new()))
        }
        (Architecture::Aarch64(_), OperatingSystem::Linux, Environment::Gnu)
            if has_tool("aarch64-linux-gnu-gcc") =>
        {
            Ok(("aarch64-linux-gnu-gcc".to_owned(), Vec::new()))
        }
        (Architecture::X86_64, OperatingSystem::Linux, Environment::Gnu)
            if has_tool("x86_64-linux-gnu-gcc") =>
        {
            Ok(("x86_64-linux-gnu-gcc".to_owned(), Vec::new()))
        }
        (Architecture::X86_64, OperatingSystem::Windows, Environment::Gnu)
            if has_tool("x86_64-w64-mingw32-gcc") =>
        {
            Ok(("x86_64-w64-mingw32-gcc".to_owned(), Vec::new()))
        }
        _ => Ok((
            "clang".to_owned(),
            vec![OsString::from(format!("--target={triple}"))],
        )),
    }
}

/// Links emitted object bytes against `libmink_rt.a` into a native executable.
pub fn link_executable(
    object_bytes: &[u8],
    output_path: &Path,
    rt_staticlib: &Path,
) -> Result<(), String> {
    link_executable_with_options(
        object_bytes,
        output_path,
        rt_staticlib,
        &LinkOptions::default(),
    )
}

#[cfg(test)]
pub(crate) fn build_linker_args(
    obj_path: &Path,
    rt_staticlib: &Path,
    output_path: &Path,
    opts: &LinkOptions,
) -> Result<Vec<OsString>, String> {
    build_linker_args_for_objects(
        &[obj_path.to_path_buf()],
        rt_staticlib,
        output_path,
        opts,
        None,
    )
}

/// Builds linker arguments placing ALL object files strictly BEFORE `rt_staticlib` so single-pass
/// archive linkers (`ld`) resolve runtime symbols referenced by any package CGU `.o`.
pub(crate) fn build_linker_args_for_objects(
    object_paths: &[PathBuf],
    rt_staticlib: &Path,
    output_path: &Path,
    opts: &LinkOptions,
    target: Option<&Triple>,
) -> Result<Vec<OsString>, String> {
    if object_paths.is_empty() {
        return Err("cannot link executable: no object files provided".to_owned());
    }

    let mut args: Vec<OsString> = Vec::with_capacity(object_paths.len() + 8);
    let mut seen_objs: HashSet<&Path> = HashSet::with_capacity(object_paths.len());
    for obj in object_paths {
        if seen_objs.insert(obj.as_path()) {
            args.push(obj.as_os_str().to_os_string());
        }
    }
    args.push(rt_staticlib.as_os_str().to_os_string());
    args.push("-o".into());
    args.push(output_path.as_os_str().to_os_string());

    // Deduplicated `-L <dir>` search paths (preserving order).
    let mut seen_dirs: HashSet<&Path> = HashSet::new();
    for dir in &opts.search_dirs {
        if seen_dirs.insert(dir.as_path()) {
            args.push("-L".into());
            args.push(dir.as_os_str().to_os_string());
        }
    }

    let host = Triple::host();
    let effective_target = target.unwrap_or(&host);
    let tail_libs = tail_system_libs(effective_target);

    let mut seen_libs: HashSet<&str> = HashSet::new();
    for lib in &opts.libs {
        if lib.is_empty()
            || lib.starts_with('-')
            || lib.contains('\0')
            || lib.bytes().any(|b| b <= 0x20 || b == 0x7f)
        {
            return Err(format!(
                "invalid linker library name `{}`",
                lib.escape_default()
            ));
        }
        if tail_libs.contains(&lib.as_str()) {
            continue;
        }
        if seen_libs.insert(lib.as_str()) {
            args.push(format!("-l{lib}").into());
        }
    }
    for &sys_lib in tail_libs {
        args.push(format!("-l{sys_lib}").into());
    }
    Ok(args)
}

/// Links one or more `.o` object files (e.g. incremental CGU artifacts) against `rt_staticlib`
/// into a host native executable without deleting the input `.o` files.
pub fn link_objects_with_options(
    object_paths: &[PathBuf],
    output_path: &Path,
    rt_staticlib: &Path,
    opts: &LinkOptions,
) -> Result<(), String> {
    link_objects_for_target(object_paths, output_path, rt_staticlib, opts, None)
}

/// Links one or more `.o` object files against `rt_staticlib` for `target` (`None` = host),
/// honoring `MINK_CC` and cross-linker selection, without deleting the input `.o` files.
pub fn link_objects_for_target(
    object_paths: &[PathBuf],
    output_path: &Path,
    rt_staticlib: &Path,
    opts: &LinkOptions,
    target: Option<&Triple>,
) -> Result<(), String> {
    let host = Triple::host();
    let effective_target = target.unwrap_or(&host);
    let mink_cc = std::env::var("MINK_CC").ok();
    let (linker_bin, prefix_args) =
        resolve_linker_program(effective_target, &host, mink_cc.as_deref(), find_in_path)?;
    let args =
        build_linker_args_for_objects(object_paths, rt_staticlib, output_path, opts, target)?;

    let output = Command::new(&linker_bin)
        .args(&prefix_args)
        .args(&args)
        .output()
        .map_err(|e| format!("failed to invoke linker `{linker_bin}`: {e}"))?;

    if output.status.success() {
        Ok(())
    } else {
        let stderr = String::from_utf8_lossy(&output.stderr).trim().to_owned();
        if stderr.is_empty() {
            Err(format!(
                "linker `{linker_bin}` exited with status {}",
                output.status
            ))
        } else {
            Err(format!(
                "linker `{linker_bin}` exited with status {}: {stderr}",
                output.status
            ))
        }
    }
}

/// Links emitted object bytes against `libmink_rt.a` and extra FFI [`LinkOptions`] into a host
/// native executable.
pub fn link_executable_with_options(
    object_bytes: &[u8],
    output_path: &Path,
    rt_staticlib: &Path,
    opts: &LinkOptions,
) -> Result<(), String> {
    link_executable_for_target(object_bytes, output_path, rt_staticlib, opts, None)
}

/// Links emitted object bytes against `rt_staticlib` for `target` (`None` = host) using a
/// temporary `.o` file cleaned up on both success and failure.
pub fn link_executable_for_target(
    object_bytes: &[u8],
    output_path: &Path,
    rt_staticlib: &Path,
    opts: &LinkOptions,
    target: Option<&Triple>,
) -> Result<(), String> {
    static LINK_TMP_SEQ: AtomicU64 = AtomicU64::new(0);
    let host = Triple::host();
    let obj_ext = crate::options::default_obj_extension(target.unwrap_or(&host));
    let seq = LINK_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let mut obj_os = output_path.as_os_str().to_os_string();
    obj_os.push(format!(
        ".mink_link_tmp_{}_{seq}{obj_ext}",
        std::process::id()
    ));
    let obj_path = PathBuf::from(obj_os);

    // Validate args eagerly before touching disk.
    let _ = build_linker_args_for_objects(
        std::slice::from_ref(&obj_path),
        rt_staticlib,
        output_path,
        opts,
        target,
    )?;
    if let Err(e) = std::fs::write(&obj_path, object_bytes) {
        let _ = std::fs::remove_file(&obj_path);
        return Err(format!(
            "failed to write object file `{}`: {e}",
            obj_path.display()
        ));
    }

    let res = link_objects_for_target(
        std::slice::from_ref(&obj_path),
        output_path,
        rt_staticlib,
        opts,
        target,
    );
    let _ = std::fs::remove_file(&obj_path);
    res
}

#[cfg(test)]
mod tests {
    use std::str::FromStr;

    use cranelift_codegen::settings::{OptLevel as ClifOptLevel, ProbestackStrategy};

    use super::*;
    use crate::options::parse_target_triple;

    #[test]
    fn aot_module_enables_inline_probestack() {
        let mut diagnostics = DiagnosticBag::new();
        let module = make_object_module_for_target(&Triple::host(), true, &mut diagnostics)
            .expect("build AOT object module");
        assert!(diagnostics.is_empty());
        let flags = module.isa().flags();
        assert!(flags.enable_probestack());
        assert_eq!(flags.probestack_strategy(), ProbestackStrategy::Inline);
        assert_eq!(flags.probestack_size_log2(), 12);
        assert!(flags.preserve_frame_pointers());
    }

    #[test]
    fn codegen_options_default_contract() {
        let opts = CodegenOptions::default();
        assert_eq!(opts.opt_level, OptLevel::O0);
        assert!(opts.target.is_none());
        assert!(opts.debug_info);
        assert!(opts.link_libs.is_empty());
        assert!(opts.link_search_dirs.is_empty());
        assert!(opts.cache_dir.is_none());
    }

    #[test]
    fn aot_module_opt_level_flags_and_probestack() {
        let cases = [
            (OptLevel::O0, ClifOptLevel::None, None),
            (OptLevel::O1, ClifOptLevel::Speed, Some((false, false))),
            (OptLevel::O2, ClifOptLevel::Speed, Some((true, true))),
            (OptLevel::Os, ClifOptLevel::SpeedAndSize, Some((true, true))),
        ];
        for (level, expected_clif, expected_licm_alias) in cases {
            let mut diags = DiagnosticBag::new();
            let module = make_object_module_with_options(&Triple::host(), level, true, &mut diags)
                .expect("build module for opt level");
            assert!(diags.is_empty());
            let flags = module.isa().flags();
            assert_eq!(flags.opt_level(), expected_clif, "level {level}");
            if let Some((licm, alias)) = expected_licm_alias {
                assert_eq!(flags.enable_licm(), licm, "level {level}");
                assert_eq!(flags.enable_alias_analysis(), alias, "level {level}");
            }
            assert!(flags.enable_probestack());
            assert_eq!(flags.probestack_strategy(), ProbestackStrategy::Inline);
            assert_eq!(flags.probestack_size_log2(), 12);
            assert!(flags.preserve_frame_pointers());
        }
    }

    #[test]
    fn parse_target_triple_valid_invalid_and_panic_guarded_targets() {
        for valid in [
            "x86_64-unknown-linux-gnu",
            "aarch64-unknown-linux-gnu",
            "aarch64-apple-darwin",
            "x86_64-pc-windows-msvc",
            "x86_64-apple-darwin",
        ] {
            let mut diags = DiagnosticBag::new();
            let triple = parse_target_triple(valid, &mut diags);
            assert!(
                triple.is_some() && diags.is_empty(),
                "expected `{valid}` to succeed, got: {diags:?}"
            );
        }

        for syntax_err in ["", "   ", "not-a-valid-triple"] {
            let mut diags = DiagnosticBag::new();
            assert!(parse_target_triple(syntax_err, &mut diags).is_none());
            assert_eq!(
                diags.iter().next().and_then(|d| d.code.as_deref()),
                Some("E0317")
            );
        }

        // Unsupported & Cranelift-panic-hazard targets MUST emit E0318 without panicking.
        for unsupported in [
            "i686-unknown-linux-gnu",
            "wasm32-unknown-unknown",
            "aarch64_be-unknown-linux-gnu",
            "arm64_32-apple-watchos",
            "aarch64-pc-windows-msvc",
            "s390x-unknown-linux-gnu",
            "s390x-ibm-zos",
            "riscv64gc-apple-darwin",
        ] {
            let mut diags = DiagnosticBag::new();
            assert!(
                parse_target_triple(unsupported, &mut diags).is_none(),
                "expected `{unsupported}` to be rejected"
            );
            assert_eq!(
                diags.iter().next().and_then(|d| d.code.as_deref()),
                Some("E0318"),
                "expected E0318 for `{unsupported}`"
            );
        }
    }

    #[test]
    fn runtime_staticlib_candidates_cross_target_never_falls_back_to_host() {
        let host = Triple::from_str("x86_64-unknown-linux-gnu").unwrap();
        let cross_arm = Triple::from_str("aarch64-unknown-linux-gnu").unwrap();
        let cross_win = Triple::from_str("x86_64-pc-windows-msvc").unwrap();
        let exe_dir = Path::new("/ws/target/debug/deps");

        let arm_cands = runtime_staticlib_candidates(Some(&cross_arm), &host, Some(exe_dir));
        assert!(
            arm_cands
                .iter()
                .all(|p| p.to_string_lossy().contains("aarch64-unknown-linux-gnu"))
        );
        assert!(
            arm_cands.iter().any(
                |p| p == Path::new("/ws/target/aarch64-unknown-linux-gnu/release/libmink_rt.a")
            )
        );
        assert!(
            !arm_cands
                .iter()
                .any(|p| p == Path::new("target/debug/libmink_rt.a"))
        );

        let win_cands = runtime_staticlib_candidates(Some(&cross_win), &host, Some(exe_dir));
        assert!(win_cands.iter().any(|p| p.ends_with("mink_rt.lib")));
        assert!(
            !win_cands
                .iter()
                .any(|p| p == Path::new("target/debug/libmink_rt.a"))
        );

        let host_cands = runtime_staticlib_candidates(None, &host, Some(exe_dir));
        assert!(
            host_cands
                .iter()
                .any(|p| p == Path::new("target/debug/libmink_rt.a"))
        );
    }

    #[test]
    fn resolve_linker_program_host_cross_and_mink_cc() {
        let host = Triple::from_str("x86_64-unknown-linux-gnu").unwrap();
        let arm_linux = Triple::from_str("aarch64-unknown-linux-gnu").unwrap();
        let arm_musl = Triple::from_str("aarch64-unknown-linux-musl").unwrap();
        let x64_musl = Triple::from_str("x86_64-unknown-linux-musl").unwrap();
        let arm_mac = Triple::from_str("aarch64-apple-darwin").unwrap();
        let win_msvc = Triple::from_str("x86_64-pc-windows-msvc").unwrap();

        assert_eq!(
            resolve_linker_program(&host, &host, None, |_| false).unwrap(),
            ("cc".to_owned(), Vec::new())
        );
        assert_eq!(
            resolve_linker_program(&arm_linux, &host, Some("my-cc"), |_| false).unwrap(),
            ("my-cc".to_owned(), Vec::new())
        );
        assert_eq!(
            resolve_linker_program(&arm_linux, &host, None, |t| t == "aarch64-linux-gnu-gcc")
                .unwrap(),
            ("aarch64-linux-gnu-gcc".to_owned(), Vec::new())
        );
        assert_eq!(
            resolve_linker_program(&arm_musl, &host, None, |t| t == "aarch64-linux-musl-gcc")
                .unwrap(),
            ("aarch64-linux-musl-gcc".to_owned(), Vec::new())
        );
        // Musl target must NOT accidentally pick a gnu cross-gcc; it falls back to clang --target.
        assert_eq!(
            resolve_linker_program(&arm_musl, &host, None, |t| t == "aarch64-linux-gnu-gcc")
                .unwrap(),
            (
                "clang".to_owned(),
                vec![OsString::from("--target=aarch64-unknown-linux-musl")]
            )
        );
        assert_eq!(
            resolve_linker_program(&x64_musl, &host, None, |t| t == "x86_64-linux-musl-gcc")
                .unwrap(),
            ("x86_64-linux-musl-gcc".to_owned(), Vec::new())
        );
        assert_eq!(
            resolve_linker_program(&x64_musl, &host, None, |t| t == "x86_64-linux-gnu-gcc")
                .unwrap(),
            (
                "clang".to_owned(),
                vec![OsString::from("--target=x86_64-unknown-linux-musl")]
            )
        );
        assert_eq!(
            resolve_linker_program(&arm_linux, &host, None, |_| false).unwrap(),
            (
                "clang".to_owned(),
                vec![OsString::from("--target=aarch64-unknown-linux-gnu")]
            )
        );
        assert_eq!(
            resolve_linker_program(&arm_mac, &host, None, |_| false).unwrap(),
            (
                "clang".to_owned(),
                vec![OsString::from("--target=aarch64-apple-darwin")]
            )
        );
        assert_eq!(
            resolve_linker_program(&win_msvc, &host, None, |_| false).unwrap(),
            (
                "clang".to_owned(),
                vec![OsString::from("--target=x86_64-pc-windows-msvc")]
            )
        );
        assert!(resolve_linker_program(&host, &host, Some("bad\0cc"), |_| false).is_err());
    }

    #[test]
    fn build_linker_args_dedup_order_and_validation() {
        let opts = LinkOptions {
            libs: vec![
                "z".to_owned(),
                "m".to_owned(),
                "z".to_owned(),
                "sqlite3".to_owned(),
            ],
            search_dirs: vec![
                PathBuf::from("/opt/lib1"),
                PathBuf::from("/opt/lib2"),
                PathBuf::from("/opt/lib1"),
            ],
        };
        let args: Vec<String> = build_linker_args(
            Path::new("prog.o"),
            Path::new("libmink_rt.a"),
            Path::new("prog"),
            &opts,
        )
        .expect("valid linker args")
        .into_iter()
        .map(|s| s.to_string_lossy().into_owned())
        .collect();

        assert_eq!(&args[..4], &["prog.o", "libmink_rt.a", "-o", "prog"]);
        // Search dirs deduplicated in order.
        let l_upper: Vec<&str> = args
            .windows(2)
            .filter(|w| w[0] == "-L")
            .map(|w| w[1].as_str())
            .collect();
        assert_eq!(l_upper, vec!["/opt/lib1", "/opt/lib2"]);

        // User libs placed strictly after obj/rt and deduplicated.
        let z_pos = args.iter().position(|a| a == "-lz").expect("-lz present");
        let sq_pos = args
            .iter()
            .position(|a| a == "-lsqlite3")
            .expect("-lsqlite3 present");
        assert!(z_pos > 3 && sq_pos > z_pos);
        assert_eq!(args.iter().filter(|a| a.as_str() == "-lz").count(), 1);

        // On Linux/Unix non-macOS, tail system libs appear once strictly after user libs.
        #[cfg(all(unix, not(target_os = "macos")))]
        {
            let m_pos = args.iter().position(|a| a == "-lm").expect("-lm present");
            assert!(m_pos > sq_pos);
            assert_eq!(args.iter().filter(|a| a.as_str() == "-lm").count(), 1);
            assert_eq!(&args[args.len() - 3..], &["-lpthread", "-ldl", "-lm"]);
        }

        // Reject invalid / flag-injection library names.
        for bad in ["", "-evil", "a\0b", "foo bar", "bad\nlib"] {
            let bad_opts = LinkOptions {
                libs: vec![bad.to_owned()],
                search_dirs: Vec::new(),
            };
            assert!(
                build_linker_args(
                    Path::new("prog.o"),
                    Path::new("libmink_rt.a"),
                    Path::new("prog"),
                    &bad_opts,
                )
                .is_err(),
                "expected invalid lib `{bad:?}` to be rejected"
            );
        }
    }

    #[test]
    fn build_linker_args_multi_object_and_target_system_libs() {
        let objs = vec![
            PathBuf::from("pkg_a.o"),
            PathBuf::from("pkg_b.o"),
            PathBuf::from("root.o"),
            PathBuf::from("entry.o"),
            PathBuf::from("pkg_a.o"), // duplicate should be dropped
        ];
        let opts = LinkOptions {
            libs: vec!["z".to_owned()],
            search_dirs: vec![PathBuf::from("/custom/lib")],
        };

        let linux = Triple::from_str("aarch64-unknown-linux-gnu").unwrap();
        let linux_args: Vec<String> = build_linker_args_for_objects(
            &objs,
            Path::new("libmink_rt.a"),
            Path::new("app"),
            &opts,
            Some(&linux),
        )
        .unwrap()
        .into_iter()
        .map(|s| s.to_string_lossy().into_owned())
        .collect();
        assert_eq!(
            &linux_args[..7],
            &[
                "pkg_a.o",
                "pkg_b.o",
                "root.o",
                "entry.o",
                "libmink_rt.a",
                "-o",
                "app"
            ]
        );
        assert_eq!(
            &linux_args[linux_args.len() - 3..],
            &["-lpthread", "-ldl", "-lm"]
        );

        let darwin = Triple::from_str("aarch64-apple-darwin").unwrap();
        let darwin_args: Vec<String> = build_linker_args_for_objects(
            &objs[..2],
            Path::new("libmink_rt.a"),
            Path::new("app"),
            &opts,
            Some(&darwin),
        )
        .unwrap()
        .into_iter()
        .map(|s| s.to_string_lossy().into_owned())
        .collect();
        assert_eq!(darwin_args.last().map(String::as_str), Some("-lSystem"));

        let windows = Triple::from_str("x86_64-pc-windows-msvc").unwrap();
        let win_args: Vec<String> = build_linker_args_for_objects(
            &objs[..2],
            Path::new("mink_rt.lib"),
            Path::new("app.exe"),
            &opts,
            Some(&windows),
        )
        .unwrap()
        .into_iter()
        .map(|s| s.to_string_lossy().into_owned())
        .collect();
        assert_eq!(
            &win_args[win_args.len() - 4..],
            &["-lws2_32", "-lkernel32", "-luserenv", "-lbcrypt"]
        );

        assert!(
            build_linker_args_for_objects(
                &[],
                Path::new("libmink_rt.a"),
                Path::new("app"),
                &opts,
                None
            )
            .is_err()
        );
    }
}
