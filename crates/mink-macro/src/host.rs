//! Pure compile-time host API exposed exclusively to JIT-compiled Mink macros.
//!
//! No filesystem, network, clock, or ambient host I/O is exposed — macros may only
//! inspect untyped AST handles, splice caller syntax hygienically, parse Mink
//! fragments, and emit compile-time diagnostics.

use std::cell::RefCell;
use std::collections::HashMap;
use std::ptr;

use mink_ast::{Ast, DeclId, DeclKind, ExprId, ExprKind, StmtId};
use mink_diagnostics::{Diagnostic, DiagnosticBag};
use mink_rt::{MinkString, mink_rt_alloc};
use mink_span::{Interner, SourceMap, Span, Symbol, SyntaxContext};

use crate::clone_ast::clone_expr;

#[derive(Debug, Clone)]
pub(crate) enum HostNode {
    Expr(ExprId),
    Stmt(StmtId),
    Decl(DeclId),
    Decls(Vec<DeclId>),
}

pub(crate) struct MacroHostState {
    pub(crate) ast: *mut Ast,
    pub(crate) interner: *mut Interner,
    pub(crate) sources: *mut SourceMap,
    pub(crate) diagnostics: *mut DiagnosticBag,
    pub(crate) call_site_span: Span,
    pub(crate) call_site_ctx: SyntaxContext,
    pub(crate) expansion_ctx: SyntaxContext,
    pub(crate) nodes: Vec<HostNode>,
    pub(crate) splices: HashMap<Symbol, ExprId>,
    pub(crate) errors: Vec<String>,
}

impl MacroHostState {
    pub(crate) fn alloc_node(&mut self, node: HostNode) -> i64 {
        self.nodes.push(node);
        self.nodes.len() as i64 // 1-based handle; 0 = invalid
    }

    pub(crate) fn get_node(&self, handle: i64) -> Option<&HostNode> {
        if handle <= 0 {
            return None;
        }
        self.nodes.get((handle - 1) as usize)
    }

    fn ast(&self) -> &Ast {
        // SAFETY: `MacroHostState` only lives inside `with_host_state` for the duration of the mutable borrow.
        unsafe { &*self.ast }
    }

    fn ast_mut(&mut self) -> &mut Ast {
        // SAFETY: Unique access during synchronous single-threaded JIT host callback.
        unsafe { &mut *self.ast }
    }

    fn interner(&self) -> &Interner {
        unsafe { &*self.interner }
    }

    fn interner_mut(&mut self) -> &mut Interner {
        unsafe { &mut *self.interner }
    }

    fn ast_and_interner_mut(&mut self) -> (&mut Ast, &mut Interner) {
        // SAFETY: `ast` and `interner` point to distinct compiler structures with unique access.
        unsafe { (&mut *self.ast, &mut *self.interner) }
    }

    fn sources_mut(&mut self) -> &mut SourceMap {
        unsafe { &mut *self.sources }
    }

    fn diagnostics_mut(&mut self) -> &mut DiagnosticBag {
        unsafe { &mut *self.diagnostics }
    }
}

thread_local! {
    static HOST_STATE: RefCell<Option<MacroHostState>> = const { RefCell::new(None) };
}

struct HostGuard;

impl Drop for HostGuard {
    fn drop(&mut self) {
        HOST_STATE.with(|cell| {
            *cell.borrow_mut() = None;
        });
    }
}

/// Runs `f` with a live, pure compile-time `MacroHostState` bound to the current thread,
/// returning `(result, final_state)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn with_host_state<R>(
    ast: &mut Ast,
    interner: &mut Interner,
    sources: &mut SourceMap,
    diagnostics: &mut DiagnosticBag,
    call_site_span: Span,
    call_site_ctx: SyntaxContext,
    expansion_ctx: SyntaxContext,
    initial_nodes: Vec<HostNode>,
    f: impl FnOnce() -> R,
) -> (R, Vec<HostNode>, Vec<String>) {
    let state = MacroHostState {
        ast: ast as *mut Ast,
        interner: interner as *mut Interner,
        sources: sources as *mut SourceMap,
        diagnostics: diagnostics as *mut DiagnosticBag,
        call_site_span,
        call_site_ctx,
        expansion_ctx,
        nodes: initial_nodes,
        splices: HashMap::new(),
        errors: Vec::new(),
    };
    HOST_STATE.with(|cell| {
        *cell.borrow_mut() = Some(state);
    });
    let _guard = HostGuard;
    let res = f();
    let (nodes, errors) = HOST_STATE.with(|cell| {
        let mut opt = cell.borrow_mut();
        if let Some(st) = opt.take() {
            (st.nodes, st.errors)
        } else {
            (Vec::new(), Vec::new())
        }
    });
    (res, nodes, errors)
}

fn with_state<R>(f: impl FnOnce(&mut MacroHostState) -> R) -> R {
    HOST_STATE.with(|cell| {
        let mut borrow = cell.borrow_mut();
        let st = borrow
            .as_mut()
            .expect("macro host intrinsic invoked outside active macro expansion");
        f(st)
    })
}

unsafe fn write_mink_string(text: &str, out: *mut MinkString) {
    let bytes = text.as_bytes();
    if bytes.is_empty() {
        unsafe {
            *out = MinkString {
                ptr: ptr::null(),
                len: 0,
            };
        }
        return;
    }
    let buf = mink_rt_alloc(bytes.len(), 1, ptr::null());
    unsafe {
        ptr::copy_nonoverlapping(bytes.as_ptr(), buf, bytes.len());
        *out = MinkString {
            ptr: buf,
            len: bytes.len() as i64,
        };
    }
}

unsafe fn read_mink_string(s: *const MinkString) -> String {
    let bytes = unsafe { (*s).as_bytes() };
    String::from_utf8_lossy(bytes).into_owned()
}

#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mink_macro_ast_kind(handle: i64, out: *mut MinkString) {
    let kind_str = with_state(|st| {
        let Some(node) = st.get_node(handle) else {
            return "invalid".to_owned();
        };
        let ast = st.ast();
        match node {
            HostNode::Expr(eid) => match ast.expr_kind(*eid) {
                ExprKind::IntLit(_) => "int",
                ExprKind::FloatLit(_) => "float",
                ExprKind::BoolLit(_) => "bool",
                ExprKind::StrLit(_) => "string",
                ExprKind::Ident(_) => "ident",
                ExprKind::SelfValue => "self",
                ExprKind::Tuple(_) => "tuple",
                ExprKind::StructLit { .. } => "struct_lit",
                ExprKind::SliceLit { .. } => "slice_lit",
                ExprKind::MapLit { .. } => "map_lit",
                ExprKind::Make { .. } => "make",
                ExprKind::Index { .. } => "index",
                ExprKind::Slice { .. } => "slice",
                ExprKind::Field { .. } => "field",
                ExprKind::TupleIndex { .. } => "tuple_index",
                ExprKind::MethodCall { .. } => "method_call",
                ExprKind::Unary { .. } => "unary",
                ExprKind::Binary { .. } => "binary",
                ExprKind::Call { .. } => "call",
                ExprKind::Closure { .. } => "closure",
                ExprKind::GenericInst { .. } => "generic_inst",
                ExprKind::MacroCall { .. } => "macro_call",
                ExprKind::Recv(_) => "recv",
                ExprKind::Try(_) => "try",
                ExprKind::Error => "error",
            }
            .to_owned(),
            HostNode::Stmt(_) => "stmt".to_owned(),
            HostNode::Decl(did) => match ast.decl_kind(*did) {
                DeclKind::Struct { .. } => "struct",
                DeclKind::Enum { .. } => "enum",
                DeclKind::Interface { .. } => "interface",
                DeclKind::Func { .. } => "fn",
                DeclKind::Impl { .. } => "impl",
                DeclKind::Const { .. } => "const",
                DeclKind::Macro { .. } => "macro",
                DeclKind::MacroCall { .. } => "macro_call",
                DeclKind::Error => "error",
            }
            .to_owned(),
            HostNode::Decls(_) => "decls".to_owned(),
        }
    });
    unsafe { write_mink_string(&kind_str, out) };
}

#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mink_macro_ast_name(handle: i64, out: *mut MinkString) {
    let name_str = with_state(|st| {
        let Some(node) = st.get_node(handle) else {
            return String::new();
        };
        let ast = st.ast();
        let interner = st.interner();
        match node {
            HostNode::Expr(eid) => match ast.expr_kind(*eid) {
                ExprKind::Ident(s) => interner.resolve(s).to_owned(),
                ExprKind::StructLit { name, .. } => interner.resolve(name).to_owned(),
                ExprKind::Field { field, .. } => interner.resolve(field).to_owned(),
                ExprKind::MethodCall { method, .. } => interner.resolve(method).to_owned(),
                _ => String::new(),
            },
            HostNode::Decl(did) => match ast.decl_kind(*did) {
                DeclKind::Struct { name, .. }
                | DeclKind::Enum { name, .. }
                | DeclKind::Interface { name, .. }
                | DeclKind::Func { name, .. }
                | DeclKind::Macro { name, .. } => interner.resolve(name).to_owned(),
                _ => String::new(),
            },
            _ => String::new(),
        }
    });
    unsafe { write_mink_string(&name_str, out) };
}

#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mink_macro_ast_text(handle: i64, out: *mut MinkString) {
    let text = with_state(|st| {
        let Some(node) = st.get_node(handle) else {
            return String::new();
        };
        let ast = st.ast();
        let interner = st.interner();
        match node {
            HostNode::Expr(eid) => ast.format_expr_source(*eid, interner),
            HostNode::Decl(did) => match ast.decl_kind(*did) {
                DeclKind::Struct { name, .. }
                | DeclKind::Enum { name, .. }
                | DeclKind::Interface { name, .. }
                | DeclKind::Func { name, .. } => interner.resolve(name).to_owned(),
                _ => String::new(),
            },
            _ => String::new(),
        }
    });
    unsafe { write_mink_string(&text, out) };
}

#[unsafe(no_mangle)]
pub extern "C" fn mink_macro_ast_field_count(handle: i64) -> i64 {
    with_state(|st| {
        let Some(HostNode::Decl(did)) = st.get_node(handle) else {
            return 0;
        };
        match st.ast().decl_kind(*did) {
            DeclKind::Struct { fields, .. } => fields.len() as i64,
            _ => 0,
        }
    })
}

#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mink_macro_ast_field_name(
    handle: i64,
    idx: i64,
    out: *mut MinkString,
) {
    let name = with_state(|st| {
        if idx < 0 {
            return String::new();
        }
        let Some(HostNode::Decl(did)) = st.get_node(handle) else {
            return String::new();
        };
        let ast = st.ast();
        if let DeclKind::Struct { fields, .. } = ast.decl_kind(*did)
            && let Some(&fid) = ast.field_slice(fields).get(idx as usize)
        {
            return st
                .interner()
                .resolve(ast.fields.name()[fid.index()])
                .to_owned();
        }
        String::new()
    });
    unsafe { write_mink_string(&name, out) };
}

#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mink_macro_ast_field_type(
    handle: i64,
    idx: i64,
    out: *mut MinkString,
) {
    let ty_s = with_state(|st| {
        if idx < 0 {
            return String::new();
        }
        let Some(HostNode::Decl(did)) = st.get_node(handle) else {
            return String::new();
        };
        let ast = st.ast();
        if let DeclKind::Struct { fields, .. } = ast.decl_kind(*did)
            && let Some(&fid) = ast.field_slice(fields).get(idx as usize)
        {
            return ast.format_type(ast.fields.ty()[fid.index()], st.interner());
        }
        String::new()
    });
    unsafe { write_mink_string(&ty_s, out) };
}

#[unsafe(no_mangle)]
pub extern "C" fn mink_macro_ast_variant_count(handle: i64) -> i64 {
    with_state(|st| {
        let Some(HostNode::Decl(did)) = st.get_node(handle) else {
            return 0;
        };
        match st.ast().decl_kind(*did) {
            DeclKind::Enum { variants, .. } => variants.len() as i64,
            _ => 0,
        }
    })
}

#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mink_macro_ast_variant_name(
    handle: i64,
    idx: i64,
    out: *mut MinkString,
) {
    let name = with_state(|st| {
        if idx < 0 {
            return String::new();
        }
        let Some(HostNode::Decl(did)) = st.get_node(handle) else {
            return String::new();
        };
        let ast = st.ast();
        if let DeclKind::Enum { variants, .. } = ast.decl_kind(*did)
            && let Some(&vid) = ast.variant_slice(variants).get(idx as usize)
        {
            return st
                .interner()
                .resolve(ast.variants.name()[vid.index()])
                .to_owned();
        }
        String::new()
    });
    unsafe { write_mink_string(&name, out) };
}

#[unsafe(no_mangle)]
pub extern "C" fn mink_macro_ast_variant_field_count(handle: i64, idx: i64) -> i64 {
    with_state(|st| {
        if idx < 0 {
            return 0;
        }
        let Some(HostNode::Decl(did)) = st.get_node(handle) else {
            return 0;
        };
        let ast = st.ast();
        if let DeclKind::Enum { variants, .. } = ast.decl_kind(*did)
            && let Some(&vid) = ast.variant_slice(variants).get(idx as usize)
        {
            return ast.variants.fields()[vid.index()].len() as i64;
        }
        0
    })
}

#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mink_macro_ast_variant_field_type(
    handle: i64,
    v_idx: i64,
    f_idx: i64,
    out: *mut MinkString,
) {
    let ty_s = with_state(|st| {
        if v_idx < 0 || f_idx < 0 {
            return String::new();
        }
        let Some(HostNode::Decl(did)) = st.get_node(handle) else {
            return String::new();
        };
        let ast = st.ast();
        if let DeclKind::Enum { variants, .. } = ast.decl_kind(*did)
            && let Some(&vid) = ast.variant_slice(variants).get(v_idx as usize)
            && let Some(&tid) = ast
                .type_slice(ast.variants.fields()[vid.index()])
                .get(f_idx as usize)
        {
            return ast.format_type(tid, st.interner());
        }
        String::new()
    });
    unsafe { write_mink_string(&ty_s, out) };
}

#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mink_macro_ast_splice(handle: i64, out: *mut MinkString) {
    let marker = with_state(|st| {
        let Some(HostNode::Expr(eid)) = st.get_node(handle).cloned() else {
            return String::new();
        };
        // Deep-clone so splicing the same caller argument multiple times allocates distinct ExprIds
        // while preserving every node's original `Span` and `SyntaxContext`.
        let cloned = clone_expr(st.ast_mut(), eid);
        let idx = st.splices.len();
        let placeholder = format!("__mink_ast_splice_{idx}__");
        let sym = st.interner_mut().intern(&placeholder);
        st.splices.insert(sym, cloned);
        placeholder
    });
    unsafe { write_mink_string(&marker, out) };
}

#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mink_macro_ast_ident(name: *const MinkString) -> i64 {
    let text = unsafe { read_mink_string(name) };
    with_state(|st| {
        let sym = st.interner_mut().intern(&text);
        let span = st.call_site_span;
        let ctx = st.expansion_ctx;
        let eid = st.ast_mut().push_expr(ExprKind::Ident(sym), span, ctx);
        st.alloc_node(HostNode::Expr(eid))
    })
}

#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mink_macro_ast_call_ident(name: *const MinkString) -> i64 {
    let text = unsafe { read_mink_string(name) };
    with_state(|st| {
        let sym = st.interner_mut().intern(&text);
        let span = st.call_site_span;
        let ctx = st.call_site_ctx;
        let eid = st.ast_mut().push_expr(ExprKind::Ident(sym), span, ctx);
        st.alloc_node(HostNode::Expr(eid))
    })
}

#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mink_macro_ast_parse_expr(src: *const MinkString) -> i64 {
    let text = unsafe { read_mink_string(src) };
    with_state(|st| {
        let file_id = st.sources_mut().add_file("<macro expansion>", &text);
        let ctx = st.expansion_ctx;
        let call_span = st.call_site_span;
        let splices = st.splices.clone();
        let mut local_diags = DiagnosticBag::new();
        let (ast, interner) = st.ast_and_interner_mut();
        let eid = mink_parser::parse_expr_fragment(
            file_id,
            &text,
            ctx,
            &splices,
            ast,
            interner,
            &mut local_diags,
        );
        for d in local_diags.iter() {
            let diag = d
                .clone()
                .with_secondary_label(call_span, "in this macro expansion");
            st.diagnostics_mut().push(diag);
        }
        st.alloc_node(HostNode::Expr(eid))
    })
}

#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mink_macro_ast_parse_stmt(src: *const MinkString) -> i64 {
    let text = unsafe { read_mink_string(src) };
    with_state(|st| {
        let file_id = st.sources_mut().add_file("<macro expansion>", &text);
        let ctx = st.expansion_ctx;
        let call_span = st.call_site_span;
        let splices = st.splices.clone();
        let mut local_diags = DiagnosticBag::new();
        let (ast, interner) = st.ast_and_interner_mut();
        let sid = mink_parser::parse_stmts_fragment(
            file_id,
            &text,
            ctx,
            &splices,
            ast,
            interner,
            &mut local_diags,
        );
        for d in local_diags.iter() {
            let diag = d
                .clone()
                .with_secondary_label(call_span, "in this macro expansion");
            st.diagnostics_mut().push(diag);
        }
        st.alloc_node(HostNode::Stmt(sid))
    })
}

#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mink_macro_ast_parse_decls(src: *const MinkString) -> i64 {
    let text = unsafe { read_mink_string(src) };
    with_state(|st| {
        let file_id = st.sources_mut().add_file("<macro expansion>", &text);
        let ctx = st.expansion_ctx;
        let call_span = st.call_site_span;
        let splices = st.splices.clone();
        let mut local_diags = DiagnosticBag::new();
        let (ast, interner) = st.ast_and_interner_mut();
        let decls = mink_parser::parse_decls_fragment(
            file_id,
            &text,
            ctx,
            &splices,
            ast,
            interner,
            &mut local_diags,
        );
        for d in local_diags.iter() {
            let diag = d
                .clone()
                .with_secondary_label(call_span, "in this macro expansion");
            st.diagnostics_mut().push(diag);
        }
        st.alloc_node(HostNode::Decls(decls))
    })
}

#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mink_macro_ast_error(msg: *const MinkString) {
    let text = unsafe { read_mink_string(msg) };
    with_state(|st| {
        st.errors.push(text);
    });
}

#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mink_macro_int_to_string(n: i64, out: *mut MinkString) {
    let text = n.to_string();
    unsafe { write_mink_string(&text, out) };
}

/// Pure compile-time host symbol table registered exclusively in the macro JIT sandbox.
pub fn host_jit_symbols() -> Vec<(&'static str, *const u8)> {
    vec![
        ("mink_macro_ast_kind", mink_macro_ast_kind as *const u8),
        ("mink_macro_ast_name", mink_macro_ast_name as *const u8),
        ("mink_macro_ast_text", mink_macro_ast_text as *const u8),
        (
            "mink_macro_ast_field_count",
            mink_macro_ast_field_count as *const u8,
        ),
        (
            "mink_macro_ast_field_name",
            mink_macro_ast_field_name as *const u8,
        ),
        (
            "mink_macro_ast_field_type",
            mink_macro_ast_field_type as *const u8,
        ),
        (
            "mink_macro_ast_variant_count",
            mink_macro_ast_variant_count as *const u8,
        ),
        (
            "mink_macro_ast_variant_name",
            mink_macro_ast_variant_name as *const u8,
        ),
        (
            "mink_macro_ast_variant_field_count",
            mink_macro_ast_variant_field_count as *const u8,
        ),
        (
            "mink_macro_ast_variant_field_type",
            mink_macro_ast_variant_field_type as *const u8,
        ),
        ("mink_macro_ast_splice", mink_macro_ast_splice as *const u8),
        ("mink_macro_ast_ident", mink_macro_ast_ident as *const u8),
        (
            "mink_macro_ast_call_ident",
            mink_macro_ast_call_ident as *const u8,
        ),
        (
            "mink_macro_ast_parse_expr",
            mink_macro_ast_parse_expr as *const u8,
        ),
        (
            "mink_macro_ast_parse_stmt",
            mink_macro_ast_parse_stmt as *const u8,
        ),
        (
            "mink_macro_ast_parse_decls",
            mink_macro_ast_parse_decls as *const u8,
        ),
        ("mink_macro_ast_error", mink_macro_ast_error as *const u8),
        (
            "mink_macro_int_to_string",
            mink_macro_int_to_string as *const u8,
        ),
    ]
}

pub(crate) fn report_macro_errors(
    errors: Vec<String>,
    call_span: Span,
    diagnostics: &mut DiagnosticBag,
) {
    for msg in errors {
        diagnostics.push(
            Diagnostic::error(msg)
                .with_code("E0274")
                .with_label(call_span, "error emitted by macro expansion"),
        );
    }
}
