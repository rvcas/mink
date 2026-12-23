use std::collections::HashMap;

use cranelift_codegen::settings::{self, Configurable};
use cranelift_frontend::FunctionBuilderContext;
use cranelift_jit::{JITBuilder, JITModule};
use cranelift_module::{FuncId as ClifFuncId, Module};
use mink_diagnostics::{Diagnostic, DiagnosticBag};
use mink_mir::MirPackage;

use crate::lower::{
    declare_all_functions, declare_all_vtables, declare_runtime_helpers, define_all_vtables,
    lower_function,
};

/// In-process Cranelift JIT compiled program sharing the exact same CLIF
/// lowering as the AOT backend. Used for in-process end-to-end execution tests
/// and future compile-time JIT macro execution.
pub struct JitProgram {
    module: JITModule,
    functions: HashMap<String, ClifFuncId>,
}

impl JitProgram {
    pub fn compile(pkg: &mut MirPackage, diagnostics: &mut DiagnosticBag) -> Option<Self> {
        mink_rt::mink_rt_init();

        let mut flag_builder = settings::builder();
        let _ = flag_builder.set("use_colocated_libcalls", "false");
        let _ = flag_builder.set("is_pic", "false");

        let isa_builder = match cranelift_native::builder() {
            Ok(b) => b,
            Err(msg) => {
                diagnostics.push(
                    Diagnostic::error(format!("host ISA unsupported for JIT: {msg}"))
                        .with_code("E0310"),
                );
                return None;
            }
        };
        let isa = match isa_builder.finish(settings::Flags::new(flag_builder)) {
            Ok(isa) => isa,
            Err(err) => {
                diagnostics.push(
                    Diagnostic::error(format!("failed to build JIT ISA: {err}"))
                        .with_code("E0310"),
                );
                return None;
            }
        };

        let mut jit_builder =
            JITBuilder::with_isa(isa, cranelift_module::default_libcall_names());
        for (name, ptr) in mink_rt::jit_symbols() {
            jit_builder.symbol(name, ptr);
        }

        let mut module = JITModule::new(jit_builder);
        let func_ids = declare_all_functions(pkg, &mut module, diagnostics)?;
        let vtable_ids = declare_all_vtables(pkg, &mut module, diagnostics)?;
        let rt = declare_runtime_helpers(&mut module, diagnostics)?;

        let mut ctx = module.make_context();
        let mut fb_ctx = FunctionBuilderContext::new();
        let mut functions = HashMap::with_capacity(pkg.functions.len());

        for i in 0..pkg.functions.len() {
            ctx.clear();
            lower_function(
                i,
                pkg,
                &mut module,
                &func_ids,
                &vtable_ids,
                &rt,
                &mut ctx,
                &mut fb_ctx,
            );
            if let Err(err) = module.define_function(func_ids[i], &mut ctx) {
                diagnostics.push(
                    Diagnostic::error(format!(
                        "Cranelift JIT failed on `{}`: {err}",
                        pkg.functions[i].name
                    ))
                    .with_code("E0311"),
                );
                return None;
            }
            functions.insert(pkg.functions[i].name.clone(), func_ids[i]);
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

        if let Err(err) = module.finalize_definitions() {
            diagnostics.push(
                Diagnostic::error(format!("failed to finalize JIT definitions: {err}"))
                    .with_code("E0312"),
            );
            return None;
        }

        Some(Self { module, functions })
    }

    fn fn_ptr(&self, name: &str) -> *const u8 {
        let id = self
            .functions
            .get(name)
            .unwrap_or_else(|| panic!("JIT function `{name}` not found"));
        self.module.get_finalized_function(*id)
    }

    pub fn call_i64(&self, name: &str) -> i64 {
        let ptr = self.fn_ptr(name);
        // SAFETY: Caller invokes a compiled 0-arg `() -> i64` Mink function.
        let func: extern "C" fn() -> i64 = unsafe { std::mem::transmute(ptr) };
        func()
    }

    pub fn call_i64_1(&self, name: &str, a: i64) -> i64 {
        let ptr = self.fn_ptr(name);
        // SAFETY: Caller invokes a compiled 1-arg `(i64) -> i64` Mink function.
        let func: extern "C" fn(i64) -> i64 = unsafe { std::mem::transmute(ptr) };
        func(a)
    }

    pub fn call_i64_2(&self, name: &str, a: i64, b: i64) -> i64 {
        let ptr = self.fn_ptr(name);
        // SAFETY: Caller invokes a compiled 2-arg `(i64, i64) -> i64` Mink function.
        let func: extern "C" fn(i64, i64) -> i64 = unsafe { std::mem::transmute(ptr) };
        func(a, b)
    }

    pub fn call_i32_1(&self, name: &str, a: i32) -> i32 {
        let ptr = self.fn_ptr(name);
        // SAFETY: Caller invokes a compiled 1-arg `(i32) -> i32` Mink function.
        let func: extern "C" fn(i32) -> i32 = unsafe { std::mem::transmute(ptr) };
        func(a)
    }

    pub fn call_bool(&self, name: &str) -> bool {
        let ptr = self.fn_ptr(name);
        // SAFETY: Caller invokes a compiled 0-arg `() -> bool` (i8) Mink function.
        let func: extern "C" fn() -> u8 = unsafe { std::mem::transmute(ptr) };
        func() != 0
    }

    pub fn call_bool_1(&self, name: &str, a: i64) -> bool {
        let ptr = self.fn_ptr(name);
        // SAFETY: Caller invokes a compiled 1-arg `(i64) -> bool` (i8) Mink function.
        let func: extern "C" fn(i64) -> u8 = unsafe { std::mem::transmute(ptr) };
        func(a) != 0
    }
}
