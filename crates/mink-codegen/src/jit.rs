use std::collections::{HashMap, HashSet};
use std::ffi::{CString, c_void};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, Once};

use cranelift_codegen::settings::{self, Configurable};
use cranelift_frontend::FunctionBuilderContext;
use cranelift_jit::{JITBuilder, JITModule};
use cranelift_module::{FuncId as ClifFuncId, Module};
use mink_diagnostics::{Diagnostic, DiagnosticBag};
use mink_mir::MirPackage;
use mink_span::{SourceMap, Span};
use target_lexicon::Triple;

use crate::dwarf::{
    CompiledFuncDebug, OwnedJitDebugTable, SourceLocTable, collect_source_files,
    extract_compiled_func_debug,
};
use crate::lower::{
    LayoutCache, compute_func_may_safepoint, configure_frame_pointers, configure_probestack,
    declare_all_extern_funcs, declare_all_fn_wrappers, declare_all_functions, declare_all_globals,
    declare_all_go_thunks, declare_all_vtables, declare_runtime_helpers, define_all_fn_wrappers,
    define_all_globals, define_all_go_thunks, define_all_vtables, lower_function,
    validate_extern_funcs,
};
use crate::options::{CodegenOptions, OptLevel, configure_opt_level};

static DL_LOCK: Mutex<()> = Mutex::new(());

pub(crate) struct LoadedDynLib {
    pub(crate) name: String,
    handle: *mut c_void,
}

// SAFETY: OS dynamic library handles (`dlopen` / `LoadLibraryA`) are process-wide
// reference-counted opaque handles safe to transfer across threads and query via `dlsym`.
unsafe impl Send for LoadedDynLib {}
unsafe impl Sync for LoadedDynLib {}

impl Drop for LoadedDynLib {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            let _guard = DL_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            // SAFETY: Handle came from `dlopen` / `LoadLibraryA` and is closed strictly after
            // `JitProgram.module` drops (guaranteed by field declaration order in `JitProgram`).
            unsafe { close_lib_handle(self.handle) };
            self.handle = std::ptr::null_mut();
        }
    }
}

impl LoadedDynLib {
    fn open_with_search_dirs(name: &str, search_dirs: &[PathBuf]) -> Result<Self, ()> {
        let base_candidates = dynlib_candidates(name);
        let mut candidates: Vec<String> = Vec::new();
        if !name.contains('/') && !name.contains('\\') {
            for dir in search_dirs {
                for cand in &base_candidates {
                    let full = dir.join(cand).to_string_lossy().into_owned();
                    if !candidates.contains(&full) {
                        candidates.push(full);
                    }
                }
            }
        }
        for cand in base_candidates {
            if !candidates.contains(&cand) {
                candidates.push(cand);
            }
        }
        let _guard = DL_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        for cand in candidates {
            let Ok(c_cand) = CString::new(cand) else {
                continue;
            };
            // SAFETY: `c_cand` is a valid NUL-terminated string; serialized under `DL_LOCK`.
            let handle = unsafe { open_lib_handle(&c_cand) };
            if !handle.is_null() {
                return Ok(Self {
                    name: name.to_owned(),
                    handle,
                });
            }
        }
        Err(())
    }

    fn lookup(&self, symbol: &str) -> Option<*const u8> {
        let c_sym = CString::new(symbol).ok()?;
        let _guard = DL_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: `self.handle` is an open dynamic library handle and `c_sym` is NUL-terminated.
        let ptr = unsafe { lookup_in_handle(self.handle, &c_sym) };
        if ptr.is_null() {
            None
        } else {
            Some(ptr.cast::<u8>())
        }
    }
}

fn is_ambient_system_lib(name: &str) -> bool {
    matches!(name, "c" | "m" | "pthread" | "dl" | "rt" | "System")
}

#[cfg(all(unix, not(target_vendor = "apple")))]
fn dynlib_candidates(name: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut push_unique = |cand: String| {
        if !out.contains(&cand) {
            out.push(cand);
        }
    };
    if name.contains('/') || name.contains(".so") {
        push_unique(name.to_owned());
    }
    // Known glibc/POSIX SONAME fast-paths (avoids GNU ld ASCII linker scripts like `libm.so`).
    match name {
        "c" => {
            push_unique("libc.so.6".to_owned());
            push_unique("libc.so".to_owned());
        }
        "m" => {
            push_unique("libm.so.6".to_owned());
            push_unique("libm.so".to_owned());
        }
        "pthread" => {
            push_unique("libpthread.so.0".to_owned());
            push_unique("libc.so.6".to_owned());
            push_unique("libpthread.so".to_owned());
        }
        "dl" => {
            push_unique("libdl.so.2".to_owned());
            push_unique("libc.so.6".to_owned());
            push_unique("libdl.so".to_owned());
        }
        "rt" => {
            push_unique("librt.so.1".to_owned());
            push_unique("libc.so.6".to_owned());
            push_unique("librt.so".to_owned());
        }
        "z" => {
            push_unique("libz.so.1".to_owned());
            push_unique("libz.so".to_owned());
        }
        _ => {}
    }
    push_unique(format!("lib{name}.so"));
    for ver in [6u8, 0, 1, 2, 3, 4, 5, 7, 8] {
        push_unique(format!("lib{name}.so.{ver}"));
    }
    push_unique(name.to_owned());
    out
}

#[cfg(all(unix, target_vendor = "apple"))]
fn dynlib_candidates(name: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut push_unique = |cand: String| {
        if !out.contains(&cand) {
            out.push(cand);
        }
    };
    if name.contains('/') || name.contains(".dylib") {
        push_unique(name.to_owned());
    }
    if matches!(name, "c" | "m" | "pthread" | "dl" | "System") {
        push_unique("libSystem.B.dylib".to_owned());
    }
    push_unique(format!("lib{name}.dylib"));
    push_unique(format!("{name}.dylib"));
    push_unique(name.to_owned());
    out
}

#[cfg(windows)]
fn dynlib_candidates(name: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut push_unique = |cand: String| {
        if !out.contains(&cand) {
            out.push(cand);
        }
    };
    if matches!(name, "c" | "m") {
        push_unique("ucrtbase.dll".to_owned());
        push_unique("msvcrt.dll".to_owned());
    }
    push_unique(format!("{name}.dll"));
    push_unique(format!("lib{name}.dll"));
    push_unique(name.to_owned());
    out
}

#[cfg(unix)]
unsafe fn open_lib_handle(c_name: &CString) -> *mut c_void {
    // SAFETY: Caller holds `DL_LOCK` and passes a valid NUL-terminated library path/SONAME.
    unsafe { libc::dlopen(c_name.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) }
}

#[cfg(unix)]
unsafe fn lookup_in_handle(handle: *mut c_void, c_sym: &CString) -> *mut c_void {
    // SAFETY: Caller holds `DL_LOCK` and passes a valid open `dlopen` handle and symbol name.
    unsafe { libc::dlsym(handle, c_sym.as_ptr()) }
}

#[cfg(unix)]
unsafe fn close_lib_handle(handle: *mut c_void) {
    // SAFETY: Caller holds `DL_LOCK` and passes a valid open `dlopen` handle.
    let _ = unsafe { libc::dlclose(handle) };
}

#[cfg(unix)]
fn lookup_default(symbol: &str) -> Option<*const u8> {
    let c_sym = CString::new(symbol).ok()?;
    let _guard = DL_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    // SAFETY: `RTLD_DEFAULT` searches the host process and loaded global libraries.
    let ptr = unsafe { libc::dlsym(libc::RTLD_DEFAULT, c_sym.as_ptr()) };
    if ptr.is_null() {
        None
    } else {
        Some(ptr.cast::<u8>())
    }
}

#[cfg(windows)]
#[link(name = "kernel32")]
unsafe extern "system" {
    fn LoadLibraryA(lp_lib_file_name: *const i8) -> *mut c_void;
    fn GetProcAddress(h_module: *mut c_void, lp_proc_name: *const i8) -> *mut c_void;
    fn FreeLibrary(h_lib_module: *mut c_void) -> i32;
    fn GetModuleHandleA(lp_module_name: *const i8) -> *mut c_void;
}

#[cfg(windows)]
unsafe fn open_lib_handle(c_name: &CString) -> *mut c_void {
    unsafe { LoadLibraryA(c_name.as_ptr()) }
}

#[cfg(windows)]
unsafe fn lookup_in_handle(handle: *mut c_void, c_sym: &CString) -> *mut c_void {
    unsafe { GetProcAddress(handle, c_sym.as_ptr()) }
}

#[cfg(windows)]
unsafe fn close_lib_handle(handle: *mut c_void) {
    let _ = unsafe { FreeLibrary(handle) };
}

#[cfg(windows)]
fn lookup_default(symbol: &str) -> Option<*const u8> {
    let c_sym = CString::new(symbol).ok()?;
    let _guard = DL_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let main_mod = unsafe { GetModuleHandleA(std::ptr::null()) };
    if !main_mod.is_null() {
        let ptr = unsafe { GetProcAddress(main_mod, c_sym.as_ptr()) };
        if !ptr.is_null() {
            return Some(ptr.cast::<u8>());
        }
    }
    for crt in [c"ucrtbase.dll", c"msvcrt.dll"] {
        let h = unsafe { GetModuleHandleA(crt.as_ptr()) };
        if !h.is_null() {
            let ptr = unsafe { GetProcAddress(h, c_sym.as_ptr()) };
            if !ptr.is_null() {
                return Some(ptr.cast::<u8>());
            }
        }
    }
    None
}

#[cfg(test)]
fn make_jit_flags() -> settings::Flags {
    make_jit_flags_for_opt(OptLevel::O0)
}

fn make_jit_flags_for_opt(opt_level: OptLevel) -> settings::Flags {
    let mut flag_builder = settings::builder();
    flag_builder
        .set("use_colocated_libcalls", "false")
        .expect("valid use_colocated_libcalls setting");
    let is_pic = if cfg!(target_arch = "x86_64") {
        "true"
    } else {
        "false"
    };
    flag_builder
        .set("is_pic", is_pic)
        .expect("valid is_pic setting");
    flag_builder
        .set("log2_min_function_alignment", "4")
        .expect("valid log2_min_function_alignment setting");
    configure_opt_level(&mut flag_builder, opt_level);
    configure_probestack(&mut flag_builder);
    configure_frame_pointers(&mut flag_builder);
    settings::Flags::new(flag_builder)
}

static NEXT_JIT_OWNER_TAG: AtomicU64 = AtomicU64::new(1);
static NEXT_DEBUG_OWNER_TAG: AtomicU64 = AtomicU64::new(1);

/// In-process Cranelift JIT compiled program sharing the exact same CLIF
/// lowering as the AOT backend. Used for in-process end-to-end execution tests
/// and compile-time JIT macro execution.
pub struct JitProgram {
    module: JITModule,
    functions: HashMap<String, ClifFuncId>,
    init_fn: Option<ClifFuncId>,
    init_once: Once,
    gc_owner_tag: u64,
    debug_owner_tag: u64,
    _debug_table: Option<OwnedJitDebugTable>,
    // MUST be declared AFTER `module` so `dlclose` runs strictly after `JITModule` drops.
    _loaded_libs: Vec<LoadedDynLib>,
}

impl Drop for JitProgram {
    fn drop(&mut self) {
        // CRITICAL: Unregister debug table and GC global roots strictly BEFORE Rust drops
        // `_debug_table` backing slices and `self.module` executable JIT pages.
        if self.debug_owner_tag != 0 {
            mink_rt::unregister_debug_table(self.debug_owner_tag);
        }
        if self.gc_owner_tag != 0 {
            mink_rt::mink_rt_gc_unregister_globals(self.gc_owner_tag);
        }
    }
}

impl JitProgram {
    pub fn compile(pkg: &mut MirPackage, diagnostics: &mut DiagnosticBag) -> Option<Self> {
        Self::compile_with_symbols_and_sources(pkg, &[], None, diagnostics)
    }

    /// Compiles `pkg` with Cranelift JIT and attaches source locations from `sources`
    /// so Mink panics report exact `file:line:col` call stacks.
    pub fn compile_with_sources(
        pkg: &mut MirPackage,
        sources: &SourceMap,
        diagnostics: &mut DiagnosticBag,
    ) -> Option<Self> {
        Self::compile_with_symbols_and_sources(pkg, &[], Some(sources), diagnostics)
    }

    /// Compiles `pkg` with Cranelift JIT, registering Mink's runtime symbols plus
    /// `extra_symbols` (used by `mink-macro` to expose pure compile-time AST host functions).
    pub fn compile_with_symbols(
        pkg: &mut MirPackage,
        extra_symbols: &[(&str, *const u8)],
        diagnostics: &mut DiagnosticBag,
    ) -> Option<Self> {
        Self::compile_with_symbols_and_sources(pkg, extra_symbols, None, diagnostics)
    }

    /// Compiles `pkg` with Cranelift JIT, custom `extra_symbols`, and optional [`SourceMap`]
    /// debug line metadata registered into `mink-rt` for the lifetime of the returned [`JitProgram`].
    pub fn compile_with_symbols_and_sources(
        pkg: &mut MirPackage,
        extra_symbols: &[(&str, *const u8)],
        sources: Option<&SourceMap>,
        diagnostics: &mut DiagnosticBag,
    ) -> Option<Self> {
        Self::compile_with_options(
            pkg,
            extra_symbols,
            sources,
            &CodegenOptions::default(),
            diagnostics,
        )
    }

    /// Compiles `pkg` with Cranelift JIT honoring [`CodegenOptions`] (`opt_level`, `debug_info`,
    /// extra `link_libs`/`link_search_dirs`, and rejecting foreign cross-compilation `target`s
    /// with `E0319`).
    pub fn compile_with_options(
        pkg: &mut MirPackage,
        extra_symbols: &[(&str, *const u8)],
        sources: Option<&SourceMap>,
        opts: &CodegenOptions,
        diagnostics: &mut DiagnosticBag,
    ) -> Option<Self> {
        let host = Triple::host();
        if let Some(ref target) = opts.target
            && *target != host
        {
            diagnostics.push(
                Diagnostic::error(format!(
                    "cannot JIT-execute cross-compilation target `{target}` on host `{host}`"
                ))
                .with_code("E0319")
                .with_help(
                    "use AOT compilation (`mink build --target <triple>`) for cross-compilation targets, or omit `--target` for JIT execution",
                ),
            );
            return None;
        }

        mink_rt::mink_rt_init();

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
        let isa = match isa_builder.finish(make_jit_flags_for_opt(opts.opt_level)) {
            Ok(isa) => isa,
            Err(err) => {
                diagnostics.push(
                    Diagnostic::error(format!("failed to build JIT ISA: {err}")).with_code("E0310"),
                );
                return None;
            }
        };

        if !validate_extern_funcs(pkg, isa.default_call_conv(), diagnostics) {
            return None;
        }

        let mut explicit_symbols: HashMap<&str, *const u8> = HashMap::new();
        for (name, ptr) in mink_rt::jit_symbols() {
            explicit_symbols.insert(name, ptr);
        }
        for &(name, ptr) in extra_symbols {
            explicit_symbols.insert(name, ptr);
        }

        let mut loaded_libs: Vec<LoadedDynLib> = Vec::new();
        let mut resolved_externs: Vec<(String, *const u8)> = Vec::new();
        if !pkg.extern_funcs.is_empty() || !opts.link_libs.is_empty() {
            let mut ordered_libs: Vec<(&str, Span)> = Vec::new();
            let mut seen_lib_names: HashSet<&str> = HashSet::new();
            for lib in &pkg.link_libs {
                if seen_lib_names.insert(lib.as_str()) {
                    let span = pkg
                        .extern_funcs
                        .iter()
                        .find(|ef| ef.link_libs.iter().any(|l| l == lib))
                        .map(|ef| ef.span)
                        .unwrap_or(Span::DUMMY);
                    ordered_libs.push((lib.as_str(), span));
                }
            }
            for ef in &pkg.extern_funcs {
                for lib in &ef.link_libs {
                    if seen_lib_names.insert(lib.as_str()) {
                        ordered_libs.push((lib.as_str(), ef.span));
                    }
                }
            }
            for lib in &opts.link_libs {
                if seen_lib_names.insert(lib.as_str()) {
                    ordered_libs.push((lib.as_str(), Span::DUMMY));
                }
            }

            let mut failed_libs: HashSet<&str> = HashSet::new();
            let mut ok = true;
            for (lib_name, lib_span) in ordered_libs {
                if lib_name.is_empty() || lib_name.contains('\0') {
                    diagnostics.push(
                        Diagnostic::error(format!(
                            "failed to load dynamic library `{}` for JIT execution",
                            lib_name.escape_default()
                        ))
                        .with_code("E0315")
                        .with_label(lib_span, "invalid dynamic library name"),
                    );
                    failed_libs.insert(lib_name);
                    ok = false;
                    continue;
                }
                match LoadedDynLib::open_with_search_dirs(lib_name, &opts.link_search_dirs) {
                    Ok(lib) => loaded_libs.push(lib),
                    Err(()) => {
                        if !is_ambient_system_lib(lib_name) {
                            diagnostics.push(
                                Diagnostic::error(format!(
                                    "failed to load dynamic library `{lib_name}` for JIT execution"
                                ))
                                .with_code("E0315")
                                .with_label(lib_span, "library could not be loaded")
                                .with_help(
                                    "verify the shared library is installed and available on the system library search path",
                                ),
                            );
                            failed_libs.insert(lib_name);
                            ok = false;
                        }
                    }
                }
            }

            let mut registered_syms: HashSet<&str> = HashSet::new();
            for ef in &pkg.extern_funcs {
                let sym_name = ef.c_link_name.as_str();
                if registered_syms.contains(sym_name) {
                    continue;
                }
                let ptr = explicit_symbols
                    .get(sym_name)
                    .copied()
                    .or_else(|| {
                        ef.link_libs.iter().find_map(|req| {
                            loaded_libs
                                .iter()
                                .find(|l| l.name == *req)
                                .and_then(|l| l.lookup(sym_name))
                        })
                    })
                    .or_else(|| loaded_libs.iter().find_map(|l| l.lookup(sym_name)))
                    .or_else(|| lookup_default(sym_name));

                if let Some(p) = ptr {
                    registered_syms.insert(sym_name);
                    resolved_externs.push((ef.c_link_name.clone(), p));
                } else {
                    if !ef
                        .link_libs
                        .iter()
                        .any(|l| failed_libs.contains(l.as_str()))
                    {
                        diagnostics.push(
                            Diagnostic::error(format!(
                                "unresolved extern \"C\" symbol `{sym_name}` in JIT mode"
                            ))
                            .with_code("E0314")
                            .with_label(
                                ef.span,
                                "symbol not found in linked libraries or host process",
                            )
                            .with_help(
                                "add `#[link(name = \"...\")]` or verify the C symbol name / `#[link_name = \"...\"]`",
                            ),
                        );
                    }
                    ok = false;
                }
            }

            if !ok {
                return None;
            }
        }

        let mut jit_builder = JITBuilder::with_isa(isa, cranelift_module::default_libcall_names());
        for (name, ptr) in mink_rt::jit_symbols() {
            jit_builder.symbol(name, ptr);
        }
        for &(name, ptr) in extra_symbols {
            jit_builder.symbol(name, ptr);
        }
        for (name, ptr) in &resolved_externs {
            jit_builder.symbol(name, *ptr);
        }

        let mut module = JITModule::new(jit_builder);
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
        let mut functions = HashMap::with_capacity(pkg.functions.len());
        let mut srcloc_table = SourceLocTable::new();
        let mut compiled_funcs: Vec<CompiledFuncDebug> = Vec::with_capacity(pkg.functions.len());

        for i in 0..pkg.functions.len() {
            ctx.clear();
            let srclocs = if opts.debug_info {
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
            if let Err(err) = module.define_function(clif_id, &mut ctx) {
                diagnostics.push(
                    Diagnostic::error(format!(
                        "Cranelift JIT failed on `{}`: {err}",
                        pkg.functions[i].name
                    ))
                    .with_code("E0311"),
                );
                return None;
            }
            let is_pkg_init = pkg.pkg_init == Some(pkg.functions[i].id);
            if opts.debug_info {
                compiled_funcs.push(extract_compiled_func_debug(
                    clif_id,
                    &pkg.functions[i],
                    is_pkg_init,
                    sources,
                    &mut srcloc_table,
                    &ctx,
                ));
            }
            if !is_pkg_init {
                functions.insert(pkg.functions[i].name.clone(), clif_id);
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

        if let Err(err) = module.finalize_definitions() {
            diagnostics.push(
                Diagnostic::error(format!("failed to finalize JIT definitions: {err}"))
                    .with_code("E0312"),
            );
            return None;
        }

        // Register debug table strictly after `finalize_definitions()` succeeds so no early
        // error return can ever leak a registered table.
        let (debug_owner_tag, debug_table) = if opts.debug_info && !compiled_funcs.is_empty() {
            let source_files = collect_source_files(sources);
            let owned = OwnedJitDebugTable::build(&source_files, &compiled_funcs, |id| {
                module.get_finalized_function(id)
            });
            let tag = NEXT_DEBUG_OWNER_TAG.fetch_add(1, Ordering::Relaxed);
            // SAFETY: `owned` stays heap-pinned inside `Self` and `Drop` calls
            // `unregister_debug_table(tag)` before `_debug_table` or `module` drops.
            unsafe {
                mink_rt::register_debug_table_owned(tag, owned.as_ptr());
            }
            (tag, Some(owned))
        } else {
            (0, None)
        };

        let init_fn = pkg.pkg_init.and_then(|id| func_ids[id.index()]);
        let gc_owner_tag = if init_fn.is_some() {
            NEXT_JIT_OWNER_TAG.fetch_add(1, Ordering::Relaxed)
        } else {
            0
        };

        Some(Self {
            module,
            functions,
            init_fn,
            init_once: Once::new(),
            gc_owner_tag,
            debug_owner_tag,
            _debug_table: debug_table,
            _loaded_libs: loaded_libs,
        })
    }

    /// Returns the GC global-root owner tag assigned to this `JitProgram`
    /// (`0` if the program has no package-level mutable globals).
    pub fn gc_owner_tag(&self) -> u64 {
        self.gc_owner_tag
    }

    /// Returns the debug-table owner tag assigned to this `JitProgram`
    /// (`0` if the program defines no compiled functions).
    pub fn debug_owner_tag(&self) -> u64 {
        self.debug_owner_tag
    }

    /// Ensures package-level mutable `var` globals are registered with the GC and
    /// initialized in topological order (executed strictly once per `JitProgram`).
    pub fn ensure_initialized(&self) {
        if let Some(init_id) = self.init_fn {
            self.init_once.call_once(|| {
                let _mutator = mink_rt::MutatorGuard::enter();
                let ptr = self.module.get_finalized_function(init_id);
                // SAFETY: Synthetic `__mink_pkg_init` has signature `extern "C" fn(u64)`.
                let init: extern "C" fn(u64) = unsafe { std::mem::transmute(ptr) };
                init(self.gc_owner_tag);
            });
        }
    }

    fn fn_ptr(&self, name: &str) -> *const u8 {
        let id = self
            .functions
            .get(name)
            .unwrap_or_else(|| panic!("JIT function `{name}` not found"));
        self.ensure_initialized();
        self.module.get_finalized_function(*id)
    }

    pub fn has_function(&self, name: &str) -> bool {
        self.functions.contains_key(name)
    }

    pub fn call_void(&self, name: &str) {
        let ptr = self.fn_ptr(name);
        let _mutator = mink_rt::MutatorGuard::enter();
        // SAFETY: Caller invokes a compiled 0-arg `()` Mink function.
        let func: extern "C" fn() = unsafe { std::mem::transmute(ptr) };
        func();
    }

    pub fn call_i32(&self, name: &str) -> i32 {
        let ptr = self.fn_ptr(name);
        let _mutator = mink_rt::MutatorGuard::enter();
        // SAFETY: Caller invokes a compiled 0-arg `() -> i32` Mink function.
        let func: extern "C" fn() -> i32 = unsafe { std::mem::transmute(ptr) };
        func()
    }

    pub fn call_i64(&self, name: &str) -> i64 {
        let ptr = self.fn_ptr(name);
        let _mutator = mink_rt::MutatorGuard::enter();
        // SAFETY: Caller invokes a compiled 0-arg `() -> i64` Mink function.
        let func: extern "C" fn() -> i64 = unsafe { std::mem::transmute(ptr) };
        func()
    }

    pub fn call_i64_1(&self, name: &str, a: i64) -> i64 {
        let ptr = self.fn_ptr(name);
        let _mutator = mink_rt::MutatorGuard::enter();
        // SAFETY: Caller invokes a compiled 1-arg `(i64) -> i64` Mink function.
        let func: extern "C" fn(i64) -> i64 = unsafe { std::mem::transmute(ptr) };
        func(a)
    }

    pub fn call_i64_2(&self, name: &str, a: i64, b: i64) -> i64 {
        let ptr = self.fn_ptr(name);
        let _mutator = mink_rt::MutatorGuard::enter();
        // SAFETY: Caller invokes a compiled 2-arg `(i64, i64) -> i64` Mink function.
        let func: extern "C" fn(i64, i64) -> i64 = unsafe { std::mem::transmute(ptr) };
        func(a, b)
    }

    pub fn call_i32_1(&self, name: &str, a: i32) -> i32 {
        let ptr = self.fn_ptr(name);
        let _mutator = mink_rt::MutatorGuard::enter();
        // SAFETY: Caller invokes a compiled 1-arg `(i32) -> i32` Mink function.
        let func: extern "C" fn(i32) -> i32 = unsafe { std::mem::transmute(ptr) };
        func(a)
    }

    pub fn call_f64(&self, name: &str) -> f64 {
        let ptr = self.fn_ptr(name);
        let _mutator = mink_rt::MutatorGuard::enter();
        // SAFETY: Caller invokes a compiled 0-arg `() -> f64` Mink function.
        let func: extern "C" fn() -> f64 = unsafe { std::mem::transmute(ptr) };
        func()
    }

    pub fn call_f32(&self, name: &str) -> f32 {
        let ptr = self.fn_ptr(name);
        let _mutator = mink_rt::MutatorGuard::enter();
        // SAFETY: Caller invokes a compiled 0-arg `() -> f32` Mink function.
        let func: extern "C" fn() -> f32 = unsafe { std::mem::transmute(ptr) };
        func()
    }

    pub fn call_bool(&self, name: &str) -> bool {
        let ptr = self.fn_ptr(name);
        let _mutator = mink_rt::MutatorGuard::enter();
        // SAFETY: Caller invokes a compiled 0-arg `() -> bool` (i8) Mink function.
        let func: extern "C" fn() -> u8 = unsafe { std::mem::transmute(ptr) };
        func() != 0
    }

    pub fn call_bool_1(&self, name: &str, a: i64) -> bool {
        let ptr = self.fn_ptr(name);
        let _mutator = mink_rt::MutatorGuard::enter();
        // SAFETY: Caller invokes a compiled 1-arg `(i64) -> bool` (i8) Mink function.
        let func: extern "C" fn(i64) -> u8 = unsafe { std::mem::transmute(ptr) };
        func(a) != 0
    }

    /// Invokes a JIT-compiled Mink function accepting `0..=8` scalar `i64` (`Ast`/`int`) args
    /// and returning `i64` (`Ast`/`int`).
    pub fn call_i64_args(&self, name: &str, args: &[i64]) -> i64 {
        let ptr = self.fn_ptr(name);
        let _mutator = mink_rt::MutatorGuard::enter();
        // SAFETY: Caller verified parameter count and scalar i64 ABI against the compiled Mink signature.
        unsafe {
            match args {
                [] => std::mem::transmute::<*const u8, extern "C" fn() -> i64>(ptr)(),
                [a] => std::mem::transmute::<*const u8, extern "C" fn(i64) -> i64>(ptr)(*a),
                [a, b] => {
                    std::mem::transmute::<*const u8, extern "C" fn(i64, i64) -> i64>(ptr)(*a, *b)
                }
                [a, b, c] => std::mem::transmute::<*const u8, extern "C" fn(i64, i64, i64) -> i64>(
                    ptr,
                )(*a, *b, *c),
                [a, b, c, d] => std::mem::transmute::<
                    *const u8,
                    extern "C" fn(i64, i64, i64, i64) -> i64,
                >(ptr)(*a, *b, *c, *d),
                [a, b, c, d, e] => std::mem::transmute::<
                    *const u8,
                    extern "C" fn(i64, i64, i64, i64, i64) -> i64,
                >(ptr)(*a, *b, *c, *d, *e),
                [a, b, c, d, e, f] => std::mem::transmute::<
                    *const u8,
                    extern "C" fn(i64, i64, i64, i64, i64, i64) -> i64,
                >(ptr)(*a, *b, *c, *d, *e, *f),
                [a, b, c, d, e, f, g] => std::mem::transmute::<
                    *const u8,
                    extern "C" fn(i64, i64, i64, i64, i64, i64, i64) -> i64,
                >(ptr)(*a, *b, *c, *d, *e, *f, *g),
                [a, b, c, d, e, f, g, h] => std::mem::transmute::<
                    *const u8,
                    extern "C" fn(i64, i64, i64, i64, i64, i64, i64, i64) -> i64,
                >(ptr)(*a, *b, *c, *d, *e, *f, *g, *h),
                _ => panic!("JIT call_i64_args supports at most 8 arguments"),
            }
        }
    }

    /// Invokes a JIT-compiled Mink function accepting a single `[]Ast` slice by pointer
    /// and returning `i64` (`Ast`). Copies `*slice` into a caller-rooted writable stack slot
    /// so mutating the slice parameter inside the callee is aliasing-safe and GC-safe.
    pub fn call_i64_slice_1(&self, name: &str, slice: &mink_rt::MinkSlice) -> i64 {
        let ptr = self.fn_ptr(name);
        let _mutator = mink_rt::MutatorGuard::enter();
        let mut slice_slot = *slice;
        let mut frame = SingleRootFrame {
            header: mink_rt::MinkGcFrame {
                prev: std::ptr::null_mut(),
                count: 1,
            },
            slot: mink_rt::MinkGcRootSlot {
                addr: (&raw mut slice_slot).cast::<u8>(),
                desc: &MINK_SLICE_TYPE_DESC,
            },
        };
        // SAFETY: `frame` and `slice_slot` stay live on this stack frame until after `_pop` drops.
        unsafe {
            mink_rt::mink_rt_gc_push_frame(&raw mut frame.header);
        }
        let _pop = GcFrameGuard;
        // SAFETY: Aggregates (`[]T`) are passed by writable pointer in Mink's Cranelift ABI.
        let func: extern "C" fn(*mut mink_rt::MinkSlice) -> i64 =
            unsafe { std::mem::transmute(ptr) };
        func(&raw mut slice_slot)
    }

    /// Invokes a JIT-compiled Mink function accepting `(args []Ast) -> Ast`, allocating a
    /// GC-managed `[]i64` slice rooted in a caller `MinkGcFrame`.
    pub fn call_i64_slice_elems(&self, name: &str, args: &[i64]) -> i64 {
        let ptr = self.fn_ptr(name);
        let _mutator = mink_rt::MutatorGuard::enter();
        with_rooted_i64_slice(args, |slice_ptr| {
            // SAFETY: Aggregates (`[]T`) are passed by writable pointer in Mink's Cranelift ABI.
            let func: extern "C" fn(*mut mink_rt::MinkSlice) -> i64 =
                unsafe { std::mem::transmute(ptr) };
            func(slice_ptr)
        })
    }

    /// Invokes a JIT-compiled Mink function accepting `(args []Ast, item Ast) -> Ast`,
    /// allocating a GC-managed `[]i64` slice rooted in a caller `MinkGcFrame`.
    pub fn call_i64_slice_i64(&self, name: &str, args: &[i64], item: i64) -> i64 {
        let ptr = self.fn_ptr(name);
        let _mutator = mink_rt::MutatorGuard::enter();
        with_rooted_i64_slice(args, |slice_ptr| {
            // SAFETY: Aggregates (`[]T`) are passed by writable pointer followed by scalar `i64`.
            let func: extern "C" fn(*mut mink_rt::MinkSlice, i64) -> i64 =
                unsafe { std::mem::transmute(ptr) };
            func(slice_ptr, item)
        })
    }
}

#[repr(C)]
struct SingleRootFrame {
    header: mink_rt::MinkGcFrame,
    slot: mink_rt::MinkGcRootSlot,
}

static MINK_SLICE_TYPE_DESC: mink_rt::MinkTypeDesc = mink_rt::MinkTypeDesc {
    size: std::mem::size_of::<mink_rt::MinkSlice>(),
    align: std::mem::align_of::<mink_rt::MinkSlice>(),
    ptr_bitmap: 1, // word 0 is `ptr: *mut u8`
    ext_bitmap_ptr: std::ptr::null(),
    ext_bitmap_words: 0,
};

struct GcFrameGuard;

impl Drop for GcFrameGuard {
    fn drop(&mut self) {
        mink_rt::mink_rt_gc_pop_frame();
    }
}

/// Allocates a GC-managed `[]i64` slice populated with `elems` inside a caller-rooted
/// `MinkGcFrame` and invokes `f` with a writable `*mut MinkSlice` pointer.
/// Caller MUST already hold an active `mink_rt::MutatorGuard`.
fn with_rooted_i64_slice<R>(elems: &[i64], f: impl FnOnce(*mut mink_rt::MinkSlice) -> R) -> R {
    let mut slice_slot = mink_rt::MinkSlice {
        ptr: std::ptr::null_mut(),
        len: 0,
        cap: 0,
    };
    let mut frame = SingleRootFrame {
        header: mink_rt::MinkGcFrame {
            prev: std::ptr::null_mut(),
            count: 1,
        },
        slot: mink_rt::MinkGcRootSlot {
            addr: (&raw mut slice_slot).cast::<u8>(),
            desc: &MINK_SLICE_TYPE_DESC,
        },
    };
    // SAFETY: `frame` and `slice_slot` remain on this stack frame until after `_pop` drops.
    unsafe {
        mink_rt::mink_rt_gc_push_frame(&raw mut frame.header);
    }
    let _pop = GcFrameGuard;
    if !elems.is_empty() {
        let count = elems.len() as i64;
        // SAFETY: `slice_slot` is writable & GC-rooted in `frame`; `i64`/`Ast` elements have
        // `elem_ptr_bitmap = 0`, and `count > 0` so `mink_rt_slice_alloc` never panics.
        unsafe {
            mink_rt::mink_rt_slice_alloc(8, 8, count, 0, &raw mut slice_slot);
            std::ptr::copy_nonoverlapping(
                elems.as_ptr().cast::<u8>(),
                slice_slot.ptr,
                std::mem::size_of_val(elems),
            );
            slice_slot.len = count;
        }
    }
    f(&raw mut slice_slot)
}

#[cfg(test)]
mod tests {
    use cranelift_codegen::settings::{OptLevel as ClifOptLevel, ProbestackStrategy};

    use super::*;

    #[test]
    fn single_root_frame_layout_matches_runtime_abi() {
        assert_eq!(
            std::mem::offset_of!(SingleRootFrame, slot),
            std::mem::size_of::<mink_rt::MinkGcFrame>()
        );
        assert_eq!(std::mem::offset_of!(mink_rt::MinkSlice, ptr), 0);
        assert_eq!(
            MINK_SLICE_TYPE_DESC.size,
            std::mem::size_of::<mink_rt::MinkSlice>()
        );
        assert_eq!(MINK_SLICE_TYPE_DESC.ptr_bitmap, 1);
    }

    #[test]
    fn jit_flags_enable_inline_probestack() {
        let flags = make_jit_flags();
        assert!(flags.enable_probestack());
        assert_eq!(flags.probestack_strategy(), ProbestackStrategy::Inline);
        assert_eq!(flags.probestack_size_log2(), 12);
        assert!(flags.preserve_frame_pointers());
        assert_eq!(flags.is_pic(), cfg!(target_arch = "x86_64"));
    }

    #[test]
    fn jit_flags_match_opt_level() {
        let cases = [
            (OptLevel::O0, ClifOptLevel::None, None),
            (OptLevel::O1, ClifOptLevel::Speed, Some((false, false))),
            (OptLevel::O2, ClifOptLevel::Speed, Some((true, true))),
            (OptLevel::Os, ClifOptLevel::SpeedAndSize, Some((true, true))),
        ];
        for (level, expected_clif, expected_licm_alias) in cases {
            let flags = make_jit_flags_for_opt(level);
            assert_eq!(flags.opt_level(), expected_clif, "level {level}");
            if let Some((licm, alias)) = expected_licm_alias {
                assert_eq!(flags.enable_licm(), licm, "level {level}");
                assert_eq!(flags.enable_alias_analysis(), alias, "level {level}");
            }
            assert!(flags.enable_probestack());
            assert_eq!(flags.probestack_strategy(), ProbestackStrategy::Inline);
            assert_eq!(flags.probestack_size_log2(), 12);
            assert!(flags.preserve_frame_pointers());
            assert_eq!(flags.is_pic(), cfg!(target_arch = "x86_64"));
        }
    }
}
