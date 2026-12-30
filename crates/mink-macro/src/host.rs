//! Pure compile-time host API exposed exclusively to JIT-compiled Mink macros.
//!
//! No filesystem, network, clock, or ambient host I/O is exposed — macros may only
//! inspect untyped AST handles, splice caller syntax hygienically, parse Mink
//! fragments, and emit compile-time diagnostics.

use std::cell::RefCell;
use std::collections::HashMap;
use std::ptr;

use mink_ast::{
    Ast, AttrId, AttrKind, DeclId, DeclKind, ExprId, ExprKind, IdxRange, ParamId, ReceiverKind,
    StmtId, StmtKind, TypeParamId,
};
use mink_diagnostics::{Diagnostic, DiagnosticBag};
use mink_lexer::TokenKind;
use mink_parser::SpliceNode;
use mink_rt::{MinkSlice, MinkString, mink_rt_alloc};
use mink_span::{Interner, SourceMap, Span, Symbol, SyntaxContext};

use crate::clone_ast::{clone_decl, clone_expr, clone_stmt};

#[derive(Debug, Clone)]
pub(crate) enum HostNode {
    Expr(ExprId),
    Stmt(StmtId),
    Decl(DeclId),
    Decls(Vec<DeclId>),
    /// Context-agnostic fragment parsed by `quote { ... }` that may validly
    /// expand into multiple syntactic categories depending on use site.
    Multi {
        expr: Option<ExprId>,
        stmt: Option<StmtId>,
        decls: Option<Vec<DeclId>>,
    },
    /// Named key-value argument from a 2-arg `#[attr_macro]` invocation, e.g. `method = "GET"`.
    AttrKv {
        key: Symbol,
        value: ExprId,
    },
}

pub(crate) struct MacroHostState {
    pub(crate) ast: *mut Ast,
    pub(crate) interner: *mut Interner,
    pub(crate) sources: *mut SourceMap,
    pub(crate) diagnostics: *mut DiagnosticBag,
    pub(crate) call_site_span: Span,
    pub(crate) call_site_ctx: SyntaxContext,
    pub(crate) expansion_ctx: SyntaxContext,
    pub(crate) current_attr_item: Option<DeclId>,
    pub(crate) nodes: Vec<HostNode>,
    pub(crate) splices: HashMap<Symbol, SpliceNode>,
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
/// returning `(result, final_nodes, errors)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn with_host_state<R>(
    ast: &mut Ast,
    interner: &mut Interner,
    sources: &mut SourceMap,
    diagnostics: &mut DiagnosticBag,
    call_site_span: Span,
    call_site_ctx: SyntaxContext,
    expansion_ctx: SyntaxContext,
    current_attr_item: Option<DeclId>,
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
        current_attr_item,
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

fn node_params(ast: &Ast, node: &HostNode) -> Option<IdxRange<ParamId>> {
    match node {
        HostNode::Decl(did) => match ast.decl_kind(*did) {
            DeclKind::Func { params, .. }
            | DeclKind::ExternFunc { params, .. }
            | DeclKind::Macro { params, .. } => Some(params),
            _ => None,
        },
        HostNode::Expr(eid) => match ast.expr_kind(*eid) {
            ExprKind::Closure { params, .. } => Some(params),
            _ => None,
        },
        _ => None,
    }
}

fn node_type_params(ast: &Ast, node: &HostNode) -> Option<IdxRange<TypeParamId>> {
    let HostNode::Decl(did) = node else {
        return None;
    };
    match ast.decl_kind(*did) {
        DeclKind::Struct { type_params, .. }
        | DeclKind::Enum { type_params, .. }
        | DeclKind::Func { type_params, .. }
        | DeclKind::TypeAlias { type_params, .. }
        | DeclKind::Newtype { type_params, .. }
        | DeclKind::Impl { type_params, .. } => Some(type_params),
        _ => None,
    }
}

fn lookup_field_attr(ast: &Ast, node: &HostNode, f_idx: i64, a_idx: i64) -> Option<AttrId> {
    if f_idx < 0 || a_idx < 0 {
        return None;
    }
    let HostNode::Decl(did) = node else {
        return None;
    };
    let DeclKind::Struct { fields, .. } = ast.decl_kind(*did) else {
        return None;
    };
    let &fid = ast.field_slice(fields).get(f_idx as usize)?;
    ast.attr_slice(ast.field_attrs(fid))
        .get(a_idx as usize)
        .copied()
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
                ExprKind::RuneLit(_) => "rune",
                ExprKind::StrLit(_) => "string",
                ExprKind::Ident(_) => "ident",
                ExprKind::SelfValue => "self",
                ExprKind::SelfType => "self_type",
                ExprKind::Tuple(_) => "tuple",
                ExprKind::StructLit { .. } => "struct_lit",
                ExprKind::SliceLit { .. } => "slice_lit",
                ExprKind::ArrayLit { .. } => "array_lit",
                ExprKind::ArrayRepeat { .. } => "array_repeat",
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
                ExprKind::TypeConv { .. } => "type_conv",
                ExprKind::Closure { .. } => "closure",
                ExprKind::GenericInst { .. } => "generic_inst",
                ExprKind::MacroCall { .. } => "macro_call",
                ExprKind::Quote { .. } => "quote",
                ExprKind::Recv(_) => "recv",
                ExprKind::Try(_) => "try",
                ExprKind::Spread(_) => "spread",
                ExprKind::Error => "error",
            }
            .to_owned(),
            HostNode::Stmt(_) => "stmt".to_owned(),
            HostNode::Decl(did) => match ast.decl_kind(*did) {
                DeclKind::Struct { .. } => "struct",
                DeclKind::Enum { .. } => "enum",
                DeclKind::TypeAlias { .. } => "type_alias",
                DeclKind::Newtype { .. } => "newtype",
                DeclKind::Interface { .. } => "interface",
                DeclKind::Func { .. } => "fn",
                DeclKind::ExternFunc { .. } => "extern_fn",
                DeclKind::ExternBlock { .. } => "extern_block",
                DeclKind::Impl { .. } => "impl",
                DeclKind::Const { .. } => "const",
                DeclKind::Var { .. } => "var",
                DeclKind::Macro { .. } => "macro",
                DeclKind::MacroCall { .. } => "macro_call",
                DeclKind::Error => "error",
            }
            .to_owned(),
            HostNode::Decls(_) => "decls".to_owned(),
            HostNode::Multi { expr, stmt, decls } => {
                if decls.is_some() {
                    "decls".to_owned()
                } else if stmt.is_some() {
                    "stmt".to_owned()
                } else if expr.is_some() {
                    "expr".to_owned()
                } else {
                    "invalid".to_owned()
                }
            }
            HostNode::AttrKv { .. } => "attr_kv".to_owned(),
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
                | DeclKind::TypeAlias { name, .. }
                | DeclKind::Newtype { name, .. }
                | DeclKind::Interface { name, .. }
                | DeclKind::Func { name, .. }
                | DeclKind::ExternFunc { name, .. }
                | DeclKind::Const { name, .. }
                | DeclKind::Var { name, .. }
                | DeclKind::Macro { name, .. } => interner.resolve(name).to_owned(),
                _ => String::new(),
            },
            HostNode::Multi { expr, decls, .. } => {
                if let Some(eid) = expr {
                    match ast.expr_kind(*eid) {
                        ExprKind::Ident(s) => interner.resolve(s).to_owned(),
                        ExprKind::StructLit { name, .. } => interner.resolve(name).to_owned(),
                        ExprKind::Field { field, .. } => interner.resolve(field).to_owned(),
                        ExprKind::MethodCall { method, .. } => interner.resolve(method).to_owned(),
                        _ => String::new(),
                    }
                } else if let Some(dids) = decls
                    && dids.len() == 1
                {
                    match ast.decl_kind(dids[0]) {
                        DeclKind::Struct { name, .. }
                        | DeclKind::Enum { name, .. }
                        | DeclKind::TypeAlias { name, .. }
                        | DeclKind::Newtype { name, .. }
                        | DeclKind::Interface { name, .. }
                        | DeclKind::Func { name, .. }
                        | DeclKind::ExternFunc { name, .. }
                        | DeclKind::Const { name, .. }
                        | DeclKind::Var { name, .. }
                        | DeclKind::Macro { name, .. } => interner.resolve(name).to_owned(),
                        _ => String::new(),
                    }
                } else {
                    String::new()
                }
            }
            HostNode::AttrKv { key, .. } => interner.resolve(*key).to_owned(),
            HostNode::Stmt(_) | HostNode::Decls(_) => String::new(),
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
            HostNode::Stmt(sid) => ast.format_stmt_source(*sid, interner),
            HostNode::Decl(did) => ast.format_decl_source(*did, interner),
            HostNode::Decls(dids) => dids
                .iter()
                .map(|&d| ast.format_decl_source(d, interner))
                .collect::<Vec<_>>()
                .join("\n"),
            HostNode::Multi { expr, stmt, decls } => {
                if let Some(eid) = expr {
                    ast.format_expr_source(*eid, interner)
                } else if let Some(sid) = stmt {
                    ast.format_stmt_source(*sid, interner)
                } else if let Some(dids) = decls {
                    dids.iter()
                        .map(|&d| ast.format_decl_source(d, interner))
                        .collect::<Vec<_>>()
                        .join("\n")
                } else {
                    String::new()
                }
            }
            HostNode::AttrKv { value, .. } => ast.format_expr_source(*value, interner),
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
pub extern "C" fn mink_macro_ast_param_count(handle: i64) -> i64 {
    with_state(|st| {
        let Some(node) = st.get_node(handle) else {
            return 0;
        };
        node_params(st.ast(), node).map_or(0, |r| r.len() as i64)
    })
}

#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mink_macro_ast_param_name(
    handle: i64,
    idx: i64,
    out: *mut MinkString,
) {
    let name = with_state(|st| {
        if idx < 0 {
            return String::new();
        }
        let Some(node) = st.get_node(handle) else {
            return String::new();
        };
        let ast = st.ast();
        if let Some(params) = node_params(ast, node)
            && let Some(&pid) = ast.param_slice(params).get(idx as usize)
        {
            return st
                .interner()
                .resolve(ast.params.name()[pid.index()])
                .to_owned();
        }
        String::new()
    });
    unsafe { write_mink_string(&name, out) };
}

#[unsafe(no_mangle)]
pub extern "C" fn mink_macro_ast_param_ident(handle: i64, idx: i64) -> i64 {
    with_state(|st| {
        if idx < 0 {
            return 0;
        }
        let Some(node) = st.get_node(handle).cloned() else {
            return 0;
        };
        let param_info = {
            let ast = st.ast();
            node_params(ast, &node)
                .and_then(|params| ast.param_slice(params).get(idx as usize).copied())
                .map(|pid| {
                    (
                        ast.params.name()[pid.index()],
                        ast.params.name_span()[pid.index()],
                        ast.params.context()[pid.index()],
                    )
                })
        };
        let Some((name, span, ctx)) = param_info else {
            return 0;
        };
        let eid = st.ast_mut().push_expr(ExprKind::Ident(name), span, ctx);
        st.alloc_node(HostNode::Expr(eid))
    })
}

#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mink_macro_ast_param_type(
    handle: i64,
    idx: i64,
    out: *mut MinkString,
) {
    let ty_s = with_state(|st| {
        if idx < 0 {
            return String::new();
        }
        let Some(node) = st.get_node(handle) else {
            return String::new();
        };
        let ast = st.ast();
        if let Some(params) = node_params(ast, node)
            && let Some(&pid) = ast.param_slice(params).get(idx as usize)
        {
            let base = ast.format_type(ast.params.ty()[pid.index()], st.interner());
            if ast.params.is_variadic()[pid.index()] {
                return format!("...{base}");
            }
            return base;
        }
        String::new()
    });
    unsafe { write_mink_string(&ty_s, out) };
}

#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mink_macro_ast_return_type(handle: i64, out: *mut MinkString) {
    let ty_s = with_state(|st| {
        let Some(node) = st.get_node(handle) else {
            return String::new();
        };
        let ast = st.ast();
        let ret_opt = match node {
            HostNode::Decl(did) => match ast.decl_kind(*did) {
                DeclKind::Func { return_type, .. }
                | DeclKind::ExternFunc { return_type, .. }
                | DeclKind::Macro { return_type, .. } => return_type,
                _ => None,
            },
            HostNode::Expr(eid) => match ast.expr_kind(*eid) {
                ExprKind::Closure { return_type, .. } => return_type,
                _ => None,
            },
            _ => None,
        };
        ret_opt
            .map(|rt| ast.format_type(rt, st.interner()))
            .unwrap_or_default()
    });
    unsafe { write_mink_string(&ty_s, out) };
}

#[unsafe(no_mangle)]
pub extern "C" fn mink_macro_ast_fn_body(handle: i64) -> i64 {
    with_state(|st| {
        let Some(node) = st.get_node(handle).cloned() else {
            return 0;
        };
        let body = match node {
            HostNode::Decl(did) => match st.ast().decl_kind(did) {
                DeclKind::Func { body, .. } => body,
                DeclKind::Macro { body, .. } => Some(body),
                _ => None,
            },
            HostNode::Expr(eid) => match st.ast().expr_kind(eid) {
                ExprKind::Closure { body, .. } => Some(body),
                _ => None,
            },
            _ => None,
        };
        body.map_or(0, |b| st.alloc_node(HostNode::Stmt(b)))
    })
}

#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mink_macro_ast_fn_receiver(handle: i64, out: *mut MinkString) {
    let recv = with_state(|st| {
        let Some(HostNode::Decl(did)) = st.get_node(handle) else {
            return String::new();
        };
        match st.ast().decl_kind(*did) {
            DeclKind::Func { receiver, .. } => match receiver {
                ReceiverKind::None => String::new(),
                ReceiverKind::Value(_) => "self".to_owned(),
                ReceiverKind::Ptr(_) => "*self".to_owned(),
            },
            _ => String::new(),
        }
    });
    unsafe { write_mink_string(&recv, out) };
}

#[unsafe(no_mangle)]
pub extern "C" fn mink_macro_ast_type_param_count(handle: i64) -> i64 {
    with_state(|st| {
        let Some(node) = st.get_node(handle) else {
            return 0;
        };
        node_type_params(st.ast(), node).map_or(0, |r| r.len() as i64)
    })
}

#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mink_macro_ast_type_param_name(
    handle: i64,
    idx: i64,
    out: *mut MinkString,
) {
    let name = with_state(|st| {
        if idx < 0 {
            return String::new();
        }
        let Some(node) = st.get_node(handle) else {
            return String::new();
        };
        let ast = st.ast();
        if let Some(tps) = node_type_params(ast, node)
            && let Some(&tpid) = ast.type_param_slice(tps).get(idx as usize)
        {
            return st
                .interner()
                .resolve(ast.type_params.name()[tpid.index()])
                .to_owned();
        }
        String::new()
    });
    unsafe { write_mink_string(&name, out) };
}

#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mink_macro_ast_type_param_bounds(
    handle: i64,
    idx: i64,
    out: *mut MinkString,
) {
    let bounds_s = with_state(|st| {
        if idx < 0 {
            return String::new();
        }
        let Some(node) = st.get_node(handle) else {
            return String::new();
        };
        let ast = st.ast();
        if let Some(tps) = node_type_params(ast, node)
            && let Some(&tpid) = ast.type_param_slice(tps).get(idx as usize)
        {
            let bounds = ast.type_params.bounds()[tpid.index()];
            let parts: Vec<String> = ast
                .type_slice(bounds)
                .iter()
                .map(|&b| ast.format_type(b, st.interner()))
                .collect();
            return parts.join(" + ");
        }
        String::new()
    });
    unsafe { write_mink_string(&bounds_s, out) };
}

#[unsafe(no_mangle)]
pub extern "C" fn mink_macro_ast_field_attr_count(handle: i64, f_idx: i64) -> i64 {
    with_state(|st| {
        if f_idx < 0 {
            return 0;
        }
        let Some(HostNode::Decl(did)) = st.get_node(handle) else {
            return 0;
        };
        let ast = st.ast();
        if let DeclKind::Struct { fields, .. } = ast.decl_kind(*did)
            && let Some(&fid) = ast.field_slice(fields).get(f_idx as usize)
        {
            return ast.field_attrs(fid).len() as i64;
        }
        0
    })
}

#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mink_macro_ast_field_attr_name(
    handle: i64,
    f_idx: i64,
    a_idx: i64,
    out: *mut MinkString,
) {
    let name = with_state(|st| {
        let Some(node) = st.get_node(handle) else {
            return String::new();
        };
        let ast = st.ast();
        let Some(aid) = lookup_field_attr(ast, node, f_idx, a_idx) else {
            return String::new();
        };
        let interner = st.interner();
        let aname = interner.resolve(ast.attrs.name()[aid.index()]);
        match ast.attrs.pkg()[aid.index()] {
            Some((ps, _)) => format!("{}.{aname}", interner.resolve(ps)),
            None => aname.to_owned(),
        }
    });
    unsafe { write_mink_string(&name, out) };
}

#[unsafe(no_mangle)]
pub extern "C" fn mink_macro_ast_field_attr_arg_count(handle: i64, f_idx: i64, a_idx: i64) -> i64 {
    with_state(|st| {
        let Some(node) = st.get_node(handle) else {
            return 0;
        };
        let ast = st.ast();
        let Some(aid) = lookup_field_attr(ast, node, f_idx, a_idx) else {
            return 0;
        };
        match ast.attrs.kind()[aid.index()] {
            AttrKind::Marker => 0,
            AttrKind::NameValue(_) => 1,
            AttrKind::List(r) => r.len() as i64,
        }
    })
}

#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mink_macro_ast_field_attr_arg_key(
    handle: i64,
    f_idx: i64,
    a_idx: i64,
    arg_idx: i64,
    out: *mut MinkString,
) {
    let key_s = with_state(|st| {
        if arg_idx < 0 {
            return String::new();
        }
        let Some(node) = st.get_node(handle) else {
            return String::new();
        };
        let ast = st.ast();
        let Some(aid) = lookup_field_attr(ast, node, f_idx, a_idx) else {
            return String::new();
        };
        if let AttrKind::List(r) = ast.attrs.kind()[aid.index()]
            && let Some(&arg_id) = ast.attr_arg_slice(r).get(arg_idx as usize)
            && let Some((k, _)) = ast.attr_args.key()[arg_id.index()]
        {
            return st.interner().resolve(k).to_owned();
        }
        String::new()
    });
    unsafe { write_mink_string(&key_s, out) };
}

#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mink_macro_ast_field_attr_arg(
    handle: i64,
    f_idx: i64,
    a_idx: i64,
    arg_idx: i64,
    out: *mut MinkString,
) {
    let val_s = with_state(|st| {
        if arg_idx < 0 {
            return String::new();
        }
        let Some(node) = st.get_node(handle) else {
            return String::new();
        };
        let ast = st.ast();
        let interner = st.interner();
        let Some(aid) = lookup_field_attr(ast, node, f_idx, a_idx) else {
            return String::new();
        };
        let expr_id = match ast.attrs.kind()[aid.index()] {
            AttrKind::Marker => return String::new(),
            AttrKind::NameValue(eid) => {
                if arg_idx == 0 {
                    eid
                } else {
                    return String::new();
                }
            }
            AttrKind::List(r) => {
                let Some(&arg_id) = ast.attr_arg_slice(r).get(arg_idx as usize) else {
                    return String::new();
                };
                ast.attr_args.value()[arg_id.index()]
            }
        };
        match ast.expr_kind(expr_id) {
            ExprKind::StrLit(s) => interner.resolve(s).to_owned(),
            _ => ast.format_expr_source(expr_id, interner),
        }
    });
    unsafe { write_mink_string(&val_s, out) };
}

#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mink_macro_ast_attr_key(handle: i64, out: *mut MinkString) {
    let key_s = with_state(|st| {
        let Some(HostNode::AttrKv { key, .. }) = st.get_node(handle) else {
            return String::new();
        };
        st.interner().resolve(*key).to_owned()
    });
    unsafe { write_mink_string(&key_s, out) };
}

#[unsafe(no_mangle)]
pub extern "C" fn mink_macro_ast_attr_value(handle: i64) -> i64 {
    with_state(|st| match st.get_node(handle).cloned() {
        Some(HostNode::AttrKv { value, .. }) | Some(HostNode::Expr(value)) => {
            st.alloc_node(HostNode::Expr(value))
        }
        _ => 0,
    })
}

#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mink_macro_ast_str_value(handle: i64, out: *mut MinkString) {
    let val_s = with_state(|st| {
        let expr_id = match st.get_node(handle) {
            Some(HostNode::Expr(eid)) | Some(HostNode::AttrKv { value: eid, .. }) => *eid,
            _ => return String::new(),
        };
        match st.ast().expr_kind(expr_id) {
            ExprKind::StrLit(s) => st.interner().resolve(s).to_owned(),
            _ => String::new(),
        }
    });
    unsafe { write_mink_string(&val_s, out) };
}

fn splice_handle_to_marker(st: &mut MacroHostState, handle: i64) -> String {
    let splice_node = match st.get_node(handle).cloned() {
        Some(HostNode::Expr(eid)) => SpliceNode::Expr(clone_expr(st.ast_mut(), eid)),
        Some(HostNode::Stmt(sid)) => SpliceNode::Stmt(clone_stmt(st.ast_mut(), sid)),
        Some(HostNode::Decl(did)) => SpliceNode::Decl(clone_decl(st.ast_mut(), did)),
        Some(HostNode::Decls(dids)) => {
            let cloned = dids
                .into_iter()
                .map(|d| clone_decl(st.ast_mut(), d))
                .collect();
            SpliceNode::Decls(cloned)
        }
        Some(HostNode::Multi { expr, stmt, decls }) => SpliceNode::Multi {
            expr: expr.map(|e| clone_expr(st.ast_mut(), e)),
            stmt: stmt.map(|s| clone_stmt(st.ast_mut(), s)),
            decls: decls.map(|ds| {
                ds.into_iter()
                    .map(|d| clone_decl(st.ast_mut(), d))
                    .collect()
            }),
        },
        Some(HostNode::AttrKv { .. }) | None => return String::new(),
    };
    let idx = st.splices.len();
    let placeholder = format!("__mink_ast_splice_{idx}__");
    let sym = st.interner_mut().intern(&placeholder);
    st.splices.insert(sym, splice_node);
    placeholder
}

#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mink_macro_ast_splice(handle: i64, out: *mut MinkString) {
    let marker = with_state(|st| splice_handle_to_marker(st, handle));
    unsafe { write_mink_string(&marker, out) };
}

#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mink_macro_quote_splice_slice(
    slice_ptr: *const MinkSlice,
    out: *mut MinkString,
) {
    // Copy handles out of GC-managed slice memory BEFORE allocating the output MinkString.
    let handles: Vec<i64> = if slice_ptr.is_null() {
        Vec::new()
    } else {
        let s = unsafe { *slice_ptr };
        if s.ptr.is_null() || s.len <= 0 {
            Vec::new()
        } else {
            let len = s.len as usize;
            let raw = unsafe { std::slice::from_raw_parts(s.ptr as *const i64, len) };
            raw.to_vec()
        }
    };
    let joined = with_state(|st| {
        let mut markers = Vec::with_capacity(handles.len());
        for h in handles {
            let m = splice_handle_to_marker(st, h);
            if !m.is_empty() {
                markers.push(m);
            }
        }
        markers.join("\n")
    });
    unsafe { write_mink_string(&joined, out) };
}

#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mink_macro_quote_fmt_float(val: f64, out: *mut MinkString) {
    if !val.is_finite() {
        with_state(|st| {
            st.errors.push(
                "cannot unquote non-finite float value (NaN or Inf) inside `quote` block"
                    .to_owned(),
            );
        });
        unsafe { write_mink_string("0.0", out) };
        return;
    }
    let mut s = val.to_string();
    if !s.contains('.') && !s.contains('e') && !s.contains('E') {
        s.push_str(".0");
    }
    unsafe { write_mink_string(&s, out) };
}

fn unwrap_single_stmt(ast: &Ast, sid: StmtId) -> StmtId {
    if let StmtKind::Block(range) = ast.stmt_kind(sid)
        && range.len == 1
    {
        ast.stmt_slice(range)[0]
    } else {
        sid
    }
}

fn splice_to_host_node(ast: &mut Ast, splice: SpliceNode) -> HostNode {
    match splice {
        SpliceNode::Expr(eid) => HostNode::Expr(clone_expr(ast, eid)),
        SpliceNode::Stmt(sid) => HostNode::Stmt(clone_stmt(ast, sid)),
        SpliceNode::Decl(did) => HostNode::Decl(clone_decl(ast, did)),
        SpliceNode::Decls(dids) => {
            HostNode::Decls(dids.into_iter().map(|d| clone_decl(ast, d)).collect())
        }
        SpliceNode::Multi { expr, stmt, decls } => HostNode::Multi {
            expr: expr.map(|e| clone_expr(ast, e)),
            stmt: stmt.map(|s| clone_stmt(ast, s)),
            decls: decls.map(|ds| ds.into_iter().map(|d| clone_decl(ast, d)).collect()),
        },
    }
}

#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mink_macro_quote_parse(src: *const MinkString) -> i64 {
    let text = unsafe { read_mink_string(src) };
    with_state(|st| {
        let file_id = st.sources_mut().add_file("<macro expansion>", &text);
        let ctx = st.expansion_ctx;
        let call_span = st.call_site_span;
        let splices = st.splices.clone();
        let (ast, interner) = st.ast_and_interner_mut();
        ast.record_expansion_file(file_id, call_span.file);

        let mut lex_diags = DiagnosticBag::new();
        let tokens = mink_lexer::lex(file_id, &text, interner, &mut lex_diags);
        let raw_kinds = tokens.kind();
        let mut start = 0usize;
        let mut end = raw_kinds.len();
        while end > start && matches!(raw_kinds[end - 1], TokenKind::Eof | TokenKind::Semi) {
            end -= 1;
        }
        while start < end && raw_kinds[start] == TokenKind::Semi {
            start += 1;
        }
        let toks = &raw_kinds[start..end];

        // 1. Empty `quote {}`: valid as both empty declarations and empty statement block.
        if toks.is_empty() {
            let empty_stmt = ast.push_stmt(
                StmtKind::Block(IdxRange::EMPTY),
                Span::new(file_id, 0, 0),
                ctx,
            );
            return st.alloc_node(HostNode::Multi {
                expr: None,
                stmt: Some(empty_stmt),
                decls: Some(Vec::new()),
            });
        }

        // 2. Single-splice passthrough (`quote { $x }`): preserve exact underlying AST node.
        if toks.len() == 1
            && let TokenKind::Ident(sym) = toks[0]
            && let Some(splice) = splices.get(&sym).cloned()
        {
            let host_node = splice_to_host_node(ast, splice);
            return st.alloc_node(host_node);
        }

        let first = toks[0];
        let second = toks.get(1).copied();

        let is_unambiguous_decl = matches!(
            first,
            TokenKind::Hash
                | TokenKind::Type
                | TokenKind::Impl
                | TokenKind::Extern
                | TokenKind::Macro
        ) || (first == TokenKind::Fn
            && matches!(second, Some(TokenKind::Ident(_))))
            || matches!(
                first,
                TokenKind::Ident(sym)
                    if matches!(
                        splices.get(&sym),
                        Some(SpliceNode::Decl(_) | SpliceNode::Decls(_))
                    )
            );

        if is_unambiguous_decl {
            let mut local_diags = DiagnosticBag::new();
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
                st.diagnostics_mut().push(
                    d.clone()
                        .with_secondary_label(call_span, "in this macro expansion"),
                );
            }
            return st.alloc_node(HostNode::Decls(decls));
        }

        let is_macro_call_start = (matches!(first, TokenKind::Ident(_))
            && second == Some(TokenKind::Bang)
            && toks.get(2) == Some(&TokenKind::LParen))
            || (matches!(first, TokenKind::Ident(_))
                && second == Some(TokenKind::Dot)
                && matches!(toks.get(2), Some(TokenKind::Ident(_)))
                && toks.get(3) == Some(&TokenKind::Bang)
                && toks.get(4) == Some(&TokenKind::LParen));

        let is_dual_starter = matches!(first, TokenKind::Const | TokenKind::Var)
            || is_macro_call_start
            || matches!(
                first,
                TokenKind::Ident(sym)
                    if matches!(
                        splices.get(&sym),
                        Some(SpliceNode::Multi { decls: Some(_), .. })
                    )
            );

        if is_dual_starter {
            let mut decl_diags = DiagnosticBag::new();
            let parsed_decls = mink_parser::parse_decls_fragment(
                file_id,
                &text,
                ctx,
                &splices,
                ast,
                interner,
                &mut decl_diags,
            );
            let decls_ok = if !decl_diags.has_errors() {
                Some(parsed_decls)
            } else {
                None
            };

            let mut stmt_diags = DiagnosticBag::new();
            let parsed_stmt = mink_parser::parse_stmts_fragment(
                file_id,
                &text,
                ctx,
                &splices,
                ast,
                interner,
                &mut stmt_diags,
            );
            let stmt_ok = if !stmt_diags.has_errors() {
                Some(unwrap_single_stmt(ast, parsed_stmt))
            } else {
                None
            };

            let expr_ok = if is_macro_call_start
                || matches!(
                    first,
                    TokenKind::Ident(sym)
                        if matches!(
                            splices.get(&sym),
                            Some(SpliceNode::Multi { expr: Some(_), .. })
                        )
                ) {
                let mut expr_diags = DiagnosticBag::new();
                let parsed_expr = mink_parser::parse_expr_fragment(
                    file_id,
                    &text,
                    ctx,
                    &splices,
                    ast,
                    interner,
                    &mut expr_diags,
                );
                if !expr_diags.has_errors() {
                    Some(parsed_expr)
                } else {
                    None
                }
            } else {
                None
            };

            let count = usize::from(decls_ok.is_some())
                + usize::from(stmt_ok.is_some())
                + usize::from(expr_ok.is_some());
            if count > 1 {
                return st.alloc_node(HostNode::Multi {
                    expr: expr_ok,
                    stmt: stmt_ok,
                    decls: decls_ok,
                });
            }
            if let Some(d) = decls_ok {
                return st.alloc_node(HostNode::Decls(d));
            }
            if let Some(s) = stmt_ok {
                return st.alloc_node(HostNode::Stmt(s));
            }
            if let Some(e) = expr_ok {
                return st.alloc_node(HostNode::Expr(e));
            }

            let chosen = if matches!(first, TokenKind::Const | TokenKind::Var) {
                &decl_diags
            } else {
                &stmt_diags
            };
            for d in chosen.iter() {
                st.diagnostics_mut().push(
                    d.clone()
                        .with_secondary_label(call_span, "in this macro expansion"),
                );
            }
            return st.alloc_node(HostNode::Decls(Vec::new()));
        }

        let is_unambiguous_stmt = matches!(
            first,
            TokenKind::Return
                | TokenKind::If
                | TokenKind::For
                | TokenKind::Match
                | TokenKind::Select
                | TokenKind::Go
                | TokenKind::Defer
                | TokenKind::Break
                | TokenKind::Continue
                | TokenKind::LBrace
        ) || matches!(
            first,
            TokenKind::Ident(sym) if matches!(splices.get(&sym), Some(SpliceNode::Stmt(_)))
        );

        if is_unambiguous_stmt {
            let mut local_diags = DiagnosticBag::new();
            let sid = mink_parser::parse_stmts_fragment(
                file_id,
                &text,
                ctx,
                &splices,
                ast,
                interner,
                &mut local_diags,
            );
            let node_sid = unwrap_single_stmt(ast, sid);
            for d in local_diags.iter() {
                st.diagnostics_mut().push(
                    d.clone()
                        .with_secondary_label(call_span, "in this macro expansion"),
                );
            }
            return st.alloc_node(HostNode::Stmt(node_sid));
        }

        // Default: try expression first, then fall back to statements.
        let mut expr_diags = DiagnosticBag::new();
        let eid = mink_parser::parse_expr_fragment(
            file_id,
            &text,
            ctx,
            &splices,
            ast,
            interner,
            &mut expr_diags,
        );
        if !expr_diags.has_errors() {
            return st.alloc_node(HostNode::Expr(eid));
        }

        let mut stmt_diags = DiagnosticBag::new();
        let sid = mink_parser::parse_stmts_fragment(
            file_id,
            &text,
            ctx,
            &splices,
            ast,
            interner,
            &mut stmt_diags,
        );
        if !stmt_diags.has_errors() {
            let node_sid = unwrap_single_stmt(ast, sid);
            return st.alloc_node(HostNode::Stmt(node_sid));
        }

        for d in expr_diags.iter() {
            st.diagnostics_mut().push(
                d.clone()
                    .with_secondary_label(call_span, "in this macro expansion"),
            );
        }
        st.alloc_node(HostNode::Expr(eid))
    })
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
        let mut ctx = st.call_site_ctx;
        if let Some(did) = st.current_attr_item
            && let DeclKind::Func { params, .. } = st.ast().decl_kind(did)
        {
            let ast = st.ast();
            for &pid in ast.param_slice(params) {
                if ast.params.name()[pid.index()] == sym {
                    ctx = ast.params.context()[pid.index()];
                    break;
                }
            }
        }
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
        ast.record_expansion_file(file_id, call_span.file);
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
        ast.record_expansion_file(file_id, call_span.file);
        let sid = mink_parser::parse_stmts_fragment(
            file_id,
            &text,
            ctx,
            &splices,
            ast,
            interner,
            &mut local_diags,
        );
        let node_sid = if let mink_ast::StmtKind::Block(range) = ast.stmt_kind(sid)
            && range.len == 1
        {
            ast.stmt_slice(range)[0]
        } else {
            sid
        };
        for d in local_diags.iter() {
            let diag = d
                .clone()
                .with_secondary_label(call_span, "in this macro expansion");
            st.diagnostics_mut().push(diag);
        }
        st.alloc_node(HostNode::Stmt(node_sid))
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
        ast.record_expansion_file(file_id, call_span.file);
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
        (
            "mink_macro_ast_param_count",
            mink_macro_ast_param_count as *const u8,
        ),
        (
            "mink_macro_ast_param_name",
            mink_macro_ast_param_name as *const u8,
        ),
        (
            "mink_macro_ast_param_ident",
            mink_macro_ast_param_ident as *const u8,
        ),
        (
            "mink_macro_ast_param_type",
            mink_macro_ast_param_type as *const u8,
        ),
        (
            "mink_macro_ast_return_type",
            mink_macro_ast_return_type as *const u8,
        ),
        (
            "mink_macro_ast_fn_body",
            mink_macro_ast_fn_body as *const u8,
        ),
        (
            "mink_macro_ast_fn_receiver",
            mink_macro_ast_fn_receiver as *const u8,
        ),
        (
            "mink_macro_ast_type_param_count",
            mink_macro_ast_type_param_count as *const u8,
        ),
        (
            "mink_macro_ast_type_param_name",
            mink_macro_ast_type_param_name as *const u8,
        ),
        (
            "mink_macro_ast_type_param_bounds",
            mink_macro_ast_type_param_bounds as *const u8,
        ),
        (
            "mink_macro_ast_field_attr_count",
            mink_macro_ast_field_attr_count as *const u8,
        ),
        (
            "mink_macro_ast_field_attr_name",
            mink_macro_ast_field_attr_name as *const u8,
        ),
        (
            "mink_macro_ast_field_attr_arg_count",
            mink_macro_ast_field_attr_arg_count as *const u8,
        ),
        (
            "mink_macro_ast_field_attr_arg_key",
            mink_macro_ast_field_attr_arg_key as *const u8,
        ),
        (
            "mink_macro_ast_field_attr_arg",
            mink_macro_ast_field_attr_arg as *const u8,
        ),
        (
            "mink_macro_ast_attr_key",
            mink_macro_ast_attr_key as *const u8,
        ),
        (
            "mink_macro_ast_attr_value",
            mink_macro_ast_attr_value as *const u8,
        ),
        (
            "mink_macro_ast_str_value",
            mink_macro_ast_str_value as *const u8,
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
        (
            "mink_macro_quote_parse",
            mink_macro_quote_parse as *const u8,
        ),
        (
            "mink_macro_quote_splice_slice",
            mink_macro_quote_splice_slice as *const u8,
        ),
        (
            "mink_macro_quote_fmt_float",
            mink_macro_quote_fmt_float as *const u8,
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ast_fn_receiver_reports_none_value_and_ptr_receivers() {
        let src = r#"
package main
type S struct {}
fn Free() {}
impl S {
    fn ByVal(self) {}
    fn ByPtr(*self) {}
}
"#;
        let mut interner = Interner::new();
        let mut sources = SourceMap::new();
        let fid = sources.add_file("test.mink", src);
        let mut diags = DiagnosticBag::new();
        let mut ast = mink_parser::parse_file(fid, src, &mut interner, &mut diags);
        assert!(!diags.has_errors());

        let free_fn = ast.top_level[1];
        let DeclKind::Impl { methods, .. } = ast.decl_kind(ast.top_level[2]) else {
            panic!("expected Impl");
        };
        let m_slice = ast.decl_slice(methods).to_vec();
        let by_val = m_slice[0];
        let by_ptr = m_slice[1];

        let _mutator = mink_rt::MutatorGuard::enter();
        let (results, _, _) = with_host_state(
            &mut ast,
            &mut interner,
            &mut sources,
            &mut diags,
            Span::DUMMY,
            SyntaxContext::ROOT,
            SyntaxContext(1),
            None,
            vec![
                HostNode::Decl(free_fn),
                HostNode::Decl(by_val),
                HostNode::Decl(by_ptr),
            ],
            || {
                let mut out = Vec::new();
                for handle in 1..=3 {
                    let mut s = MinkString {
                        ptr: ptr::null(),
                        len: 0,
                    };
                    unsafe {
                        mink_macro_ast_fn_receiver(handle, &raw mut s);
                        out.push(read_mink_string(&raw const s));
                    }
                }
                out
            },
        );
        assert_eq!(results, vec!["", "self", "*self"]);
    }

    #[test]
    fn ast_param_ident_preserves_context_and_handles_oob() {
        let src = r#"
package main
type S struct {}
fn Demo(x int, y string) {}
"#;
        let mut interner = Interner::new();
        let mut sources = SourceMap::new();
        let fid = sources.add_file("test.mink", src);
        let mut diags = DiagnosticBag::new();
        let mut ast = mink_parser::parse_file(fid, src, &mut interner, &mut diags);
        assert!(!diags.has_errors());

        let struct_decl = ast.top_level[0];
        let fn_decl = ast.top_level[1];
        let DeclKind::Func { params, .. } = ast.decl_kind(fn_decl) else {
            panic!("expected Func");
        };
        let p_slice = ast.param_slice(params).to_vec();
        // Stamp distinct SyntaxContexts onto each parameter to prove exact per-param preservation.
        ast.params.context_mut()[p_slice[0].index()] = SyntaxContext(7);
        ast.params.context_mut()[p_slice[1].index()] = SyntaxContext(19);
        let p0_span = ast.params.name_span()[p_slice[0].index()];
        let p1_span = ast.params.name_span()[p_slice[1].index()];

        let ((h0, h1, h_neg, h_oob, h_struct, h_zero), nodes, _) = with_host_state(
            &mut ast,
            &mut interner,
            &mut sources,
            &mut diags,
            Span::DUMMY,
            SyntaxContext(99),
            SyntaxContext(100),
            None,
            vec![HostNode::Decl(fn_decl), HostNode::Decl(struct_decl)],
            || {
                (
                    mink_macro_ast_param_ident(1, 0),
                    mink_macro_ast_param_ident(1, 1),
                    mink_macro_ast_param_ident(1, -1),
                    mink_macro_ast_param_ident(1, 2),
                    mink_macro_ast_param_ident(2, 0),
                    mink_macro_ast_param_ident(0, 0),
                )
            },
        );
        assert_eq!(h_neg, 0);
        assert_eq!(h_oob, 0);
        assert_eq!(h_struct, 0);
        assert_eq!(h_zero, 0);
        assert!(h0 > 0 && h1 > 0);
        let HostNode::Expr(e0) = nodes[(h0 - 1) as usize] else {
            panic!("expected Expr for param 0");
        };
        let HostNode::Expr(e1) = nodes[(h1 - 1) as usize] else {
            panic!("expected Expr for param 1");
        };
        assert_eq!(ast.expr_context(e0), SyntaxContext(7));
        assert_eq!(ast.expr_span(e0), p0_span);
        assert_eq!(ast.expr_context(e1), SyntaxContext(19));
        assert_eq!(ast.expr_span(e1), p1_span);
        assert!(matches!(ast.expr_kind(e0), ExprKind::Ident(s) if interner.resolve(s) == "x"));
        assert!(matches!(ast.expr_kind(e1), ExprKind::Ident(s) if interner.resolve(s) == "y"));
    }
}
