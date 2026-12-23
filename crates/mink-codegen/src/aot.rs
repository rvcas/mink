use std::fmt::Write;
use std::path::Path;
use std::process::Command;

use cranelift_codegen::ir::{AbiParam, InstBuilder, Signature, types};
use cranelift_codegen::settings::{self, Configurable};
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext};
use cranelift_module::{Linkage, Module};
use cranelift_object::{ObjectBuilder, ObjectModule};
use mink_diagnostics::{Diagnostic, DiagnosticBag};
use mink_mir::MirPackage;
use mink_sema::{TyId, TyKind, TypeArena};

use crate::lower::{
    compute_func_may_safepoint, declare_all_fn_wrappers, declare_all_functions,
    declare_all_go_thunks, declare_all_vtables, declare_runtime_helpers, define_all_fn_wrappers,
    define_all_go_thunks, define_all_vtables, lower_function,
};

fn make_object_module(diagnostics: &mut DiagnosticBag) -> Option<ObjectModule> {
    let mut flag_builder = settings::builder();
    let _ = flag_builder.set("use_colocated_libcalls", "false");
    let _ = flag_builder.set("is_pic", "true");
    let isa_builder = match cranelift_native::builder() {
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

    let obj_builder = match ObjectBuilder::new(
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
    Some(ObjectModule::new(obj_builder))
}

/// Lowers `pkg` into deterministic Cranelift CLIF IR text for inspection and snapshot testing.
pub fn emit_clif_text(pkg: &mut MirPackage, diagnostics: &mut DiagnosticBag) -> Option<String> {
    let mut module = make_object_module(diagnostics)?;
    let func_ids = declare_all_functions(pkg, &mut module, diagnostics)?;
    let vtable_ids = declare_all_vtables(pkg, &mut module, diagnostics)?;
    let fn_wrappers = declare_all_fn_wrappers(pkg, &mut module, diagnostics)?;
    let go_thunks = declare_all_go_thunks(pkg, &mut module, diagnostics)?;
    let rt = declare_runtime_helpers(&mut module, diagnostics)?;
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
            &vtable_ids,
            &fn_wrappers,
            &go_thunks,
            &rt,
            &mut ctx,
            &mut fb_ctx,
        );
        let _ = writeln!(out, "; fn {}", pkg.functions[i].name);
        let _ = write!(out, "{}", ctx.func.display());
    }

    Some(out)
}

/// Compiles `pkg` into a native relocatable object file (`.o` bytes) via `cranelift-object`.
pub fn compile_to_object(pkg: &mut MirPackage, diagnostics: &mut DiagnosticBag) -> Option<Vec<u8>> {
    let mut module = make_object_module(diagnostics)?;
    let func_ids = declare_all_functions(pkg, &mut module, diagnostics)?;
    let vtable_ids = declare_all_vtables(pkg, &mut module, diagnostics)?;
    let fn_wrappers = declare_all_fn_wrappers(pkg, &mut module, diagnostics)?;
    let go_thunks = declare_all_go_thunks(pkg, &mut module, diagnostics)?;
    let rt = declare_runtime_helpers(&mut module, diagnostics)?;
    let func_may_safepoint = compute_func_may_safepoint(pkg);

    let mut ctx = module.make_context();
    let mut fb_ctx = FunctionBuilderContext::new();

    for i in 0..pkg.functions.len() {
        ctx.clear();
        lower_function(
            i,
            pkg,
            &func_may_safepoint,
            &mut module,
            &func_ids,
            &vtable_ids,
            &fn_wrappers,
            &go_thunks,
            &rt,
            &mut ctx,
            &mut fb_ctx,
        );
        if let Err(err) = module.define_function(func_ids[i], &mut ctx) {
            diagnostics.push(
                Diagnostic::error(format!(
                    "Cranelift AOT failed on `{}`: {err}",
                    pkg.functions[i].name
                ))
                .with_code("E0302"),
            );
            return None;
        }
    }

    define_all_vtables(
        pkg,
        &mut module,
        &func_ids,
        &vtable_ids,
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
        &mut module,
        &func_ids,
        &go_thunks,
        &mut ctx,
        &mut fb_ctx,
        diagnostics,
    )?;

    if let Some((idx, main_fn)) = pkg
        .functions
        .iter()
        .enumerate()
        .find(|(_, f)| f.name == "main")
        && main_fn.params.is_empty()
        && !pkg.types.is_aggregate(main_fn.return_ty)
    {
        emit_c_main_wrapper(
            &mut module,
            func_ids[idx],
            main_fn.return_ty,
            &pkg.types,
            &mut ctx,
            &mut fb_ctx,
            diagnostics,
        )?;
    }

    let product = module.finish();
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

fn emit_c_main_wrapper(
    module: &mut ObjectModule,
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

    let rt_flush_sig = Signature::new(call_conv);
    let rt_flush_id =
        match module.declare_function("mink_rt_flush_stdio", Linkage::Import, &rt_flush_sig) {
            Ok(id) => id,
            Err(err) => {
                diagnostics.push(
                    Diagnostic::error(format!("failed to import `mink_rt_flush_stdio`: {err}"))
                        .with_code("E0304"),
                );
                return None;
            }
        };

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

    let user_main_ref = module.declare_func_in_func(user_main_id, builder.func);
    let call = builder.ins().call(user_main_ref, &[]);

    let exit_code = match types_arena.kind(user_ret_ty) {
        TyKind::Unit => builder.ins().iconst(types::I32, 0),
        TyKind::I32 | TyKind::U32 => builder.inst_results(call)[0],
        TyKind::Int | TyKind::Uint | TyKind::I64 | TyKind::U64 => {
            let v = builder.inst_results(call)[0];
            builder.ins().ireduce(types::I32, v)
        }
        _ => builder.ins().iconst(types::I32, 0),
    };

    let rt_flush_ref = module.declare_func_in_func(rt_flush_id, builder.func);
    builder.ins().call(rt_flush_ref, &[]);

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

/// Locates `libmink_rt.a` for AOT linking, checking `MINK_RT_LIB`, directories adjacent to the
/// running executable (including `../libmink_rt.a` for Cargo test harnesses), and workspace
/// `target/{debug,release}/libmink_rt.a` paths.
pub fn find_runtime_staticlib() -> Option<std::path::PathBuf> {
    if let Ok(explicit) = std::env::var("MINK_RT_LIB") {
        let p = std::path::PathBuf::from(explicit);
        if p.exists() {
            return Some(p);
        }
    }
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        for candidate in [dir.join("libmink_rt.a"), dir.join("../libmink_rt.a")] {
            if candidate.exists() {
                return Some(candidate);
            }
        }
    }
    for rel in [
        "target/debug/libmink_rt.a",
        "target/release/libmink_rt.a",
        "../../target/debug/libmink_rt.a",
        "../../target/release/libmink_rt.a",
    ] {
        let p = std::path::PathBuf::from(rel);
        if p.exists() {
            return Some(p);
        }
    }
    None
}

/// Links emitted object bytes against `libmink_rt.a` into a native executable.
pub fn link_executable(
    object_bytes: &[u8],
    output_path: &Path,
    rt_staticlib: &Path,
) -> Result<(), String> {
    let obj_path = output_path.with_extension("o");
    std::fs::write(&obj_path, object_bytes)
        .map_err(|e| format!("failed to write object file `{}`: {e}", obj_path.display()))?;

    let status = Command::new("cc")
        .arg(&obj_path)
        .arg(rt_staticlib)
        .arg("-o")
        .arg(output_path)
        .arg("-lpthread")
        .arg("-ldl")
        .arg("-lm")
        .status()
        .map_err(|e| format!("failed to invoke system linker `cc`: {e}"))?;

    let _ = std::fs::remove_file(&obj_path);

    if status.success() {
        Ok(())
    } else {
        Err(format!("linker exited with status {status}"))
    }
}
