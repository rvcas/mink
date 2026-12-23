//! Function body type checking: local HM/bidirectional inference, generic instantiation,
//! bound checking, interface coercions, cross-package visibility, strings, slices, and maps.

use std::collections::{HashMap, HashSet};

use mink_ast::{
    BinaryOp, ExprId, ExprKind, IdxRange, PatternId, PatternKind, ReceiverKind, StmtId, StmtKind,
    TypeId, UnaryOp,
};
use mink_diagnostics::Diagnostic;
use mink_span::{PkgId, Span, Symbol, SyntaxContext};
use mink_types::{
    InterfaceId, LocalId, MacroIntrinsic, OwnerType, StdIntrinsic, Storage, TyId, TyKind,
    TypeParamDef,
    subst::{match_impl_target, resolve_assoc_type, substitute_self_and_assoc, substitute_ty},
};

use crate::iface::ImplMatch;
use crate::{
    BuiltinCall, CaptureInfo, CaptureSource, ConstValue, EnumInitInfo, FieldAccessInfo, FmtArgConv,
    FmtCallInfo, FmtCallKind, FuncId, FuncSig, InterfaceCoercion, LocalInfo, MethodCallInfo,
    MethodDispatch, PackageChecker, ReceiverMode, Resolution, ResolvedPattern, TryInfo,
    TupleIndexInfo, TypeScope, exhaust,
};

struct PendingBoundCheck {
    ty: TyId,
    interface: InterfaceId,
    span: Span,
}

struct SavedFrame {
    scopes: Vec<HashMap<(Symbol, SyntaxContext), LocalId>>,
    local_consts: Vec<HashMap<Symbol, (TyId, ConstValue)>>,
    self_local: Option<LocalId>,
    locals: Vec<LocalInfo>,
    captures: Vec<CaptureInfo>,
    capture_map: HashMap<(Symbol, SyntaxContext), (u32, LocalId, TyId)>,
    loop_depth: u32,
    return_ty: TyId,
    return_span: Span,
}

enum FoundVar {
    Local(LocalId, TyId),
    Capture {
        cap_ptr_local: LocalId,
        capture_idx: u32,
        ty: TyId,
    },
}

pub(crate) fn check_func_body(pkg: &mut PackageChecker<'_>, func: &FuncSig) {
    let checker = FnChecker {
        pkg,
        func,
        scopes: vec![HashMap::new()],
        local_consts: vec![HashMap::new()],
        self_local: None,
        locals: Vec::new(),
        captures: Vec::new(),
        capture_map: HashMap::new(),
        outer_frames: Vec::new(),
        closure_func_ids: Vec::new(),
        cur_return_ty: func.return_ty,
        cur_return_span: func.return_span,
        int_vars: Vec::new(),
        float_vars: Vec::new(),
        type_vars: Vec::new(),
        type_var_spans: Vec::new(),
        loop_depth: 0,
        touched_exprs: Vec::new(),
        pending_bounds: Vec::new(),
    };
    checker.check();
}

struct FnChecker<'a, 'b> {
    pkg: &'a mut PackageChecker<'b>,
    func: &'a FuncSig,
    scopes: Vec<HashMap<(Symbol, SyntaxContext), LocalId>>,
    local_consts: Vec<HashMap<Symbol, (TyId, ConstValue)>>,
    self_local: Option<LocalId>,
    locals: Vec<LocalInfo>,
    captures: Vec<CaptureInfo>,
    capture_map: HashMap<(Symbol, SyntaxContext), (u32, LocalId, TyId)>,
    outer_frames: Vec<SavedFrame>,
    closure_func_ids: Vec<FuncId>,
    cur_return_ty: TyId,
    cur_return_span: Span,
    int_vars: Vec<Option<TyId>>,
    float_vars: Vec<Option<TyId>>,
    type_vars: Vec<Option<TyId>>,
    type_var_spans: Vec<Span>,
    loop_depth: u32,
    touched_exprs: Vec<ExprId>,
    pending_bounds: Vec<PendingBoundCheck>,
}

impl<'a, 'b> FnChecker<'a, 'b> {
    #[inline]
    fn cur_pkg(&self) -> PkgId {
        self.func.pkg
    }

    fn fn_type_scope(&self) -> TypeScope {
        let assoc_map = self
            .func
            .impl_id
            .map(|iid| self.pkg.impls[iid.index()].assoc_types.clone())
            .unwrap_or_default();
        TypeScope {
            pkg: self.cur_pkg(),
            params: self.func.type_params.clone(),
            self_ty: self.func.owner_ty,
            assoc_map,
        }
    }

    fn check(mut self) {
        if let Some(recv_ty) = self.func.receiver_ty(&mut self.pkg.types) {
            let recv_span = match self.func.receiver {
                ReceiverKind::Value(s) | ReceiverKind::Ptr(s) => s,
                ReceiverKind::None => self.func.name_span,
            };
            let lid = self.define_local(self.func.name, recv_ty, recv_span);
            self.self_local = Some(lid);
        }

        let decl_ctx = self.pkg.ast.decl_context(self.func.decl);
        for &(name, ty, span) in &self.func.params {
            let lid = self.define_local(name, ty, span);
            self.scopes[0].insert((name, decl_ctx), lid);
        }

        let returns = self.check_stmt(self.func.body);
        if self.func.return_ty != TyId::UNIT && self.func.return_ty != TyId::ERROR && !returns {
            let fn_name = self.pkg.interner.resolve(self.func.name);
            let ret_name = self.pkg.ty_name(self.func.return_ty);
            let body_span = self.pkg.ast.stmt_span(self.func.body);
            self.pkg.diagnostics.push(
                Diagnostic::error(format!(
                    "function `{fn_name}` does not return a value on all paths"
                ))
                .with_code("E0210")
                .with_label(
                    self.func.return_span,
                    format!("expected return type `{ret_name}`"),
                )
                .with_secondary_label(body_span, "control flow can reach end of function body")
                .with_help("add an explicit `return` statement (Mink has no implicit returns)"),
            );
        }

        for i in 0..self.int_vars.len() {
            if self.int_vars[i].is_none() {
                self.int_vars[i] = Some(TyId::INT);
            }
        }
        for i in 0..self.float_vars.len() {
            if self.float_vars[i].is_none() {
                self.float_vars[i] = Some(TyId::F64);
            }
        }
        for i in 0..self.type_vars.len() {
            if self.type_vars[i].is_none() {
                let span = self.type_var_spans[i];
                self.pkg.diagnostics.push(
                    Diagnostic::error("cannot infer type")
                        .with_code("E0245")
                        .with_label(span, "type cannot be determined without more context")
                        .with_help(
                            "use this value in a typed return, parameter, or annotated context",
                        ),
                );
                self.type_vars[i] = Some(TyId::ERROR);
            }
        }

        for i in 0..self.locals.len() {
            let resolved = self.resolve_ty(self.locals[i].ty);
            self.locals[i].ty = resolved;
        }
        let closures = self.closure_func_ids.clone();
        for cfid in closures {
            let clocals_len = self.pkg.func_locals[cfid.index()].len();
            for j in 0..clocals_len {
                let raw = self.pkg.func_locals[cfid.index()][j].ty;
                let resolved = self.resolve_ty(raw);
                self.pkg.func_locals[cfid.index()][j].ty = resolved;
            }
            let cap_len = self.pkg.functions[cfid.index()].captures.len();
            for j in 0..cap_len {
                let raw = self.pkg.functions[cfid.index()].captures[j].ty;
                let resolved = self.resolve_ty(raw);
                self.pkg.functions[cfid.index()].captures[j].ty = resolved;
            }
        }
        for i in 0..self.touched_exprs.len() {
            let eid = self.touched_exprs[i];
            let resolved = self.resolve_ty(self.pkg.expr_types[eid.index()]);
            self.pkg.expr_types[eid.index()] = resolved;

            if !self.pkg.expr_call_type_args[eid.index()].is_empty() {
                let raw_args = self.pkg.expr_call_type_args[eid.index()].clone();
                let resolved_args: Vec<TyId> =
                    raw_args.into_iter().map(|t| self.resolve_ty(t)).collect();
                self.pkg.expr_call_type_args[eid.index()] = resolved_args;
            }
            if let Some(mut coercion) = self.pkg.expr_interface_coercions[eid.index()] {
                coercion.concrete_ty = self.resolve_ty(coercion.concrete_ty);
                self.pkg.expr_interface_coercions[eid.index()] = Some(coercion);
            }
        }

        let pending = std::mem::take(&mut self.pending_bounds);
        for check in pending {
            let resolved = self.resolve_ty(check.ty);
            if resolved == TyId::ERROR {
                continue;
            }
            if self
                .pkg
                .find_interface_impl(resolved, check.interface, &self.func.type_params)
                .is_none()
            {
                let ty_s = self.pkg.ty_name(resolved);
                let iface_s = self
                    .pkg
                    .interner
                    .resolve(self.pkg.interfaces[check.interface.index()].name);
                self.pkg.diagnostics.push(
                    Diagnostic::error(format!(
                        "type `{ty_s}` does not implement interface `{iface_s}`"
                    ))
                    .with_code("E0256")
                    .with_label(
                        check.span,
                        format!("required by interface bound `{iface_s}`"),
                    )
                    .with_help(format!(
                        "implement `{iface_s}` with `impl {iface_s} for {ty_s} {{ ... }}`"
                    )),
                );
            }
        }

        self.pkg.func_locals[self.func.id.index()] = self.locals;
    }

    fn define_local(&mut self, name: Symbol, ty: TyId, span: Span) -> LocalId {
        let id = LocalId(self.locals.len() as u32);
        self.locals.push(LocalInfo {
            id,
            name,
            ty,
            span,
            storage: Storage::Register,
        });
        id
    }

    fn lookup_local(&self, name: Symbol, ctx: SyntaxContext) -> Option<LocalId> {
        for scope in self.scopes.iter().rev() {
            if let Some(&id) = scope.get(&(name, ctx)) {
                return Some(id);
            }
        }
        None
    }

    fn lookup_local_const(&self, name: Symbol) -> Option<(TyId, ConstValue)> {
        for map in self.local_consts.iter().rev() {
            if let Some(found) = map.get(&name) {
                return Some(found.clone());
            }
        }
        for frame in self.outer_frames.iter().rev() {
            for map in frame.local_consts.iter().rev() {
                if let Some(found) = map.get(&name) {
                    return Some(found.clone());
                }
            }
        }
        None
    }

    fn visible_local_consts_map(&self) -> HashMap<Symbol, (TyId, ConstValue)> {
        let mut out = HashMap::new();
        for frame in &self.outer_frames {
            for map in &frame.local_consts {
                for (&k, v) in map {
                    out.insert(k, v.clone());
                }
            }
        }
        for map in &self.local_consts {
            for (&k, v) in map {
                out.insert(k, v.clone());
            }
        }
        out
    }

    fn lookup_local_or_capture(
        &mut self,
        name: Symbol,
        ctx: SyntaxContext,
        span: Span,
    ) -> Option<FoundVar> {
        if let Some(lid) = self.lookup_local(name, ctx) {
            let ty = self.resolve_ty(self.locals[lid.index()].ty);
            return Some(FoundVar::Local(lid, ty));
        }
        if let Some(&(cap_idx, cap_ptr_local, ty)) = self.capture_map.get(&(name, ctx)) {
            let rty = self.resolve_ty(ty);
            return Some(FoundVar::Capture {
                cap_ptr_local,
                capture_idx: cap_idx,
                ty: rty,
            });
        }
        // Search enclosing function/closure frames for lexical capture.
        let mut found_owner: Option<(usize, CaptureSource, TyId)> = None;
        for f_idx in (0..self.outer_frames.len()).rev() {
            let frame = &self.outer_frames[f_idx];
            if let Some(lid) = frame
                .scopes
                .iter()
                .rev()
                .find_map(|sc| sc.get(&(name, ctx)).copied())
            {
                let ty = frame.locals[lid.index()].ty;
                found_owner = Some((f_idx, CaptureSource::Local(lid), ty));
                break;
            }
            if let Some(&(cidx, _, ty)) = frame.capture_map.get(&(name, ctx)) {
                found_owner = Some((f_idx, CaptureSource::OuterCapture(cidx), ty));
                break;
            }
        }
        let (owner_idx, mut cur_source, raw_ty) = found_owner?;
        let ty = self.resolve_ty(raw_ty);
        let ptr_ty = self.pkg.types.ptr(ty);

        // Thread capture through any intermediate enclosing closures between `owner_idx` and `self`.
        for mid_idx in (owner_idx + 1)..self.outer_frames.len() {
            let frame = &mut self.outer_frames[mid_idx];
            let next_idx = if let Some(&(existing_idx, _, _)) = frame.capture_map.get(&(name, ctx)) {
                existing_idx
            } else {
                let cap_local = LocalId(frame.locals.len() as u32);
                frame.locals.push(LocalInfo {
                    id: cap_local,
                    name,
                    ty: ptr_ty,
                    span,
                    storage: Storage::Register,
                });
                let cidx = frame.captures.len() as u32;
                frame.captures.push(CaptureInfo {
                    source: cur_source,
                    ty,
                    local_in_closure: cap_local,
                });
                frame.capture_map.insert((name, ctx), (cidx, cap_local, ty));
                cidx
            };
            cur_source = CaptureSource::OuterCapture(next_idx);
        }

        // Finally capture into the current (innermost) closure frame.
        let cap_ptr_local = self.define_local(name, ptr_ty, span);
        let capture_idx = self.captures.len() as u32;
        self.captures.push(CaptureInfo {
            source: cur_source,
            ty,
            local_in_closure: cap_ptr_local,
        });
        self.capture_map
            .insert((name, ctx), (capture_idx, cap_ptr_local, ty));
        Some(FoundVar::Capture {
            cap_ptr_local,
            capture_idx,
            ty,
        })
    }

    fn fresh_int_var(&mut self) -> TyId {
        let id = self.int_vars.len() as u32;
        self.int_vars.push(None);
        self.pkg.types.int_var(id)
    }

    fn fresh_float_var(&mut self) -> TyId {
        let id = self.float_vars.len() as u32;
        self.float_vars.push(None);
        self.pkg.types.float_var(id)
    }

    fn fresh_type_var(&mut self, span: Span) -> TyId {
        let id = self.type_vars.len() as u32;
        self.type_vars.push(None);
        self.type_var_spans.push(span);
        self.pkg.types.type_var(id)
    }

    fn resolve_ty(&mut self, ty: TyId) -> TyId {
        match self.pkg.types.kind(ty).clone() {
            TyKind::IntVar(v) => match self.int_vars[v as usize] {
                Some(next) if next != ty => self.resolve_ty(next),
                _ => ty,
            },
            TyKind::FloatVar(v) => match self.float_vars[v as usize] {
                Some(next) if next != ty => self.resolve_ty(next),
                _ => ty,
            },
            TyKind::TypeVar(v) => match self.type_vars[v as usize] {
                Some(next) if next != ty => self.resolve_ty(next),
                _ => ty,
            },
            TyKind::Ptr(inner) => {
                let r = self.resolve_ty(inner);
                if r == inner {
                    ty
                } else {
                    self.pkg.types.ptr(r)
                }
            }
            TyKind::Slice(elem) => {
                let r = self.resolve_ty(elem);
                if r == elem {
                    ty
                } else {
                    self.pkg.types.slice_ty(r)
                }
            }
            TyKind::Map(k, v) => {
                let rk = self.resolve_ty(k);
                let rv = self.resolve_ty(v);
                if rk == k && rv == v {
                    ty
                } else {
                    self.pkg.types.map_ty(rk, rv)
                }
            }
            TyKind::Chan(elem) => {
                let r = self.resolve_ty(elem);
                if r == elem {
                    ty
                } else {
                    self.pkg.types.chan_ty(r)
                }
            }
            TyKind::Option(inner) => {
                let r = self.resolve_ty(inner);
                if r == inner {
                    ty
                } else {
                    self.pkg.types.option_ty(r)
                }
            }
            TyKind::Result(ok, err) => {
                let ro = self.resolve_ty(ok);
                let re = self.resolve_ty(err);
                if ro == ok && re == err {
                    ty
                } else {
                    self.pkg.types.result_ty(ro, re)
                }
            }
            TyKind::Struct(sid, args) => {
                let mut changed = false;
                let mut out = Vec::with_capacity(args.len());
                for a in args {
                    let r = self.resolve_ty(a);
                    if r != a {
                        changed = true;
                    }
                    out.push(r);
                }
                if changed {
                    self.pkg.types.struct_ty(sid, out)
                } else {
                    ty
                }
            }
            TyKind::Enum(eid, args) => {
                let mut changed = false;
                let mut out = Vec::with_capacity(args.len());
                for a in args {
                    let r = self.resolve_ty(a);
                    if r != a {
                        changed = true;
                    }
                    out.push(r);
                }
                if changed {
                    self.pkg.types.enum_ty(eid, out)
                } else {
                    ty
                }
            }
            TyKind::Tuple(elems) => {
                let mut changed = false;
                let mut out = Vec::with_capacity(elems.len());
                for e in elems {
                    let r = self.resolve_ty(e);
                    if r != e {
                        changed = true;
                    }
                    out.push(r);
                }
                if changed {
                    self.pkg.types.tuple(out)
                } else {
                    ty
                }
            }
            TyKind::Func { params, ret } => {
                let mut changed = false;
                let mut out = Vec::with_capacity(params.len());
                for p in params {
                    let r = self.resolve_ty(p);
                    if r != p {
                        changed = true;
                    }
                    out.push(r);
                }
                let rr = self.resolve_ty(ret);
                if rr != ret {
                    changed = true;
                }
                if changed {
                    self.pkg.types.func_ty(out, rr)
                } else {
                    ty
                }
            }
            TyKind::Assoc {
                base,
                interface,
                name,
            } => {
                let rbase = self.resolve_ty(base);
                if let Some(resolved) =
                    resolve_assoc_type(&mut self.pkg.types, rbase, interface, name, &self.pkg.impls)
                {
                    return self.resolve_ty(resolved);
                }
                if rbase == base {
                    ty
                } else {
                    self.pkg.types.assoc(rbase, interface, name)
                }
            }
            _ => ty,
        }
    }

    fn unify(&mut self, expected: TyId, actual: TyId) -> Result<TyId, (TyId, TyId)> {
        let a = self.resolve_ty(expected);
        let b = self.resolve_ty(actual);
        if a == b {
            return Ok(a);
        }
        if a == TyId::ERROR || b == TyId::ERROR {
            return Ok(TyId::ERROR);
        }
        match (self.pkg.types.kind(a).clone(), self.pkg.types.kind(b).clone()) {
            (TyKind::TypeVar(v), _) => {
                self.type_vars[v as usize] = Some(b);
                Ok(b)
            }
            (_, TyKind::TypeVar(v)) => {
                self.type_vars[v as usize] = Some(a);
                Ok(a)
            }
            (TyKind::IntVar(v), _) if self.pkg.types.is_integer(b) => {
                self.int_vars[v as usize] = Some(b);
                Ok(b)
            }
            (_, TyKind::IntVar(v)) if self.pkg.types.is_integer(a) => {
                self.int_vars[v as usize] = Some(a);
                Ok(a)
            }
            (TyKind::FloatVar(v), _) if self.pkg.types.is_float(b) => {
                self.float_vars[v as usize] = Some(b);
                Ok(b)
            }
            (_, TyKind::FloatVar(v)) if self.pkg.types.is_float(a) => {
                self.float_vars[v as usize] = Some(a);
                Ok(a)
            }
            (TyKind::Ptr(pa), TyKind::Ptr(pb)) => {
                let inner = self.unify(pa, pb).map_err(|_| (a, b))?;
                Ok(self.pkg.types.ptr(inner))
            }
            (TyKind::Slice(ea), TyKind::Slice(eb)) => {
                let inner = self.unify(ea, eb).map_err(|_| (a, b))?;
                Ok(self.pkg.types.slice_ty(inner))
            }
            (TyKind::Map(ka, va), TyKind::Map(kb, vb)) => {
                let k = self.unify(ka, kb).map_err(|_| (a, b))?;
                let v = self.unify(va, vb).map_err(|_| (a, b))?;
                Ok(self.pkg.types.map_ty(k, v))
            }
            (TyKind::Chan(ea), TyKind::Chan(eb)) => {
                let inner = self.unify(ea, eb).map_err(|_| (a, b))?;
                Ok(self.pkg.types.chan_ty(inner))
            }
            (TyKind::Option(oa), TyKind::Option(ob)) => {
                let inner = self.unify(oa, ob).map_err(|_| (a, b))?;
                Ok(self.pkg.types.option_ty(inner))
            }
            (TyKind::Result(oa, ea), TyKind::Result(ob, eb)) => {
                let ok = self.unify(oa, ob).map_err(|_| (a, b))?;
                let err = self.unify(ea, eb).map_err(|_| (a, b))?;
                Ok(self.pkg.types.result_ty(ok, err))
            }
            (TyKind::Struct(sa, aa), TyKind::Struct(sb, ab))
                if sa == sb && aa.len() == ab.len() =>
            {
                let mut args = Vec::with_capacity(aa.len());
                for (xa, xb) in aa.into_iter().zip(ab) {
                    args.push(self.unify(xa, xb).map_err(|_| (a, b))?);
                }
                Ok(self.pkg.types.struct_ty(sa, args))
            }
            (TyKind::Enum(ea, aa), TyKind::Enum(eb, ab)) if ea == eb && aa.len() == ab.len() => {
                let mut args = Vec::with_capacity(aa.len());
                for (xa, xb) in aa.into_iter().zip(ab) {
                    args.push(self.unify(xa, xb).map_err(|_| (a, b))?);
                }
                Ok(self.pkg.types.enum_ty(ea, args))
            }
            (TyKind::Tuple(ea), TyKind::Tuple(eb)) if ea.len() == eb.len() => {
                let mut elems = Vec::with_capacity(ea.len());
                for (xa, xb) in ea.into_iter().zip(eb) {
                    elems.push(self.unify(xa, xb).map_err(|_| (a, b))?);
                }
                Ok(self.pkg.types.tuple(elems))
            }
            (
                TyKind::Func {
                    params: pa,
                    ret: ra,
                },
                TyKind::Func {
                    params: pb,
                    ret: rb,
                },
            ) if pa.len() == pb.len() => {
                let mut params = Vec::with_capacity(pa.len());
                for (xa, xb) in pa.into_iter().zip(pb) {
                    params.push(self.unify(xa, xb).map_err(|_| (a, b))?);
                }
                let ret = self.unify(ra, rb).map_err(|_| (a, b))?;
                Ok(self.pkg.types.func_ty(params, ret))
            }
            _ => Err((a, b)),
        }
    }

    fn check_assignable(
        &mut self,
        expr_id: ExprId,
        expected: TyId,
        actual: TyId,
    ) -> Result<TyId, (TyId, TyId)> {
        let exp = self.resolve_ty(expected);
        let mut act = self.resolve_ty(actual);
        if exp == act || exp == TyId::ERROR || act == TyId::ERROR {
            return Ok(exp);
        }

        if let TyKind::Interface(iid) = *self.pkg.types.kind(exp) {
            if matches!(self.pkg.types.kind(act), TyKind::IntVar(_))
                && self
                    .pkg
                    .find_interface_impl(TyId::INT, iid, &self.func.type_params)
                    .is_some()
            {
                let _ = self.unify(act, TyId::INT);
                act = TyId::INT;
            }
            if let Some(inner) = self.pkg.types.pointee(act)
                && !self.pkg.types.is_interface(inner)
                && self
                    .pkg
                    .find_interface_impl(inner, iid, &self.func.type_params)
                    .is_some()
            {
                self.pkg.expr_interface_coercions[expr_id.index()] = Some(InterfaceCoercion {
                    interface: iid,
                    concrete_ty: inner,
                    via_ptr: true,
                });
                return Ok(exp);
            }
            if !self.pkg.types.is_interface(act)
                && self
                    .pkg
                    .find_interface_impl(act, iid, &self.func.type_params)
                    .is_some()
            {
                self.pkg.expr_interface_coercions[expr_id.index()] = Some(InterfaceCoercion {
                    interface: iid,
                    concrete_ty: act,
                    via_ptr: false,
                });
                return Ok(exp);
            }
            return Err((exp, act));
        }

        self.unify(exp, act)
    }

    fn check_stmt(&mut self, id: StmtId) -> bool {
        match self.pkg.ast.stmt_kind(id) {
            StmtKind::Block(range) => {
                self.scopes.push(HashMap::new());
                self.local_consts.push(HashMap::new());
                let stmts: Vec<StmtId> = self.pkg.ast.stmt_slice(range).to_vec();
                let mut definitely_returns = false;
                for sid in stmts {
                    if self.check_stmt(sid) {
                        definitely_returns = true;
                    }
                }
                self.local_consts.pop();
                self.scopes.pop();
                definitely_returns
            }
            StmtKind::ShortVarDecl {
                name,
                name_span,
                init,
            } => {
                let init_ty = self.check_expr(init, None);
                if init_ty == TyId::UNIT {
                    let init_span = self.pkg.ast.expr_span(init);
                    self.pkg.diagnostics.push(
                        Diagnostic::error("cannot bind a void expression to a variable")
                            .with_code("E0203")
                            .with_label(init_span, "expression has no value"),
                    );
                }

                let stmt_ctx = self.pkg.ast.stmt_context(id);
                if let Some(&prev_id) = self.scopes.last().and_then(|s| s.get(&(name, stmt_ctx))) {
                    let prev_span = self.locals[prev_id.index()].span;
                    let s = self.pkg.interner.resolve(name);
                    self.pkg.diagnostics.push(
                        Diagnostic::error(format!("`{s}` is already declared in this block"))
                            .with_code("E0204")
                            .with_label(name_span, "redeclared here")
                            .with_secondary_label(prev_span, "first declared here")
                            .with_help(format!("use `{s} = ...` to assign to the existing variable")),
                    );
                }

                let lid = self.define_local(name, init_ty, name_span);
                if let Some(scope) = self.scopes.last_mut() {
                    scope.insert((name, stmt_ctx), lid);
                }
                self.pkg.stmt_locals[id.index()] = Some(lid);
                false
            }
            StmtKind::VarDecl {
                name,
                name_span,
                ty,
                init,
            } => {
                let scope = self.fn_type_scope();
                let decl_ty = self.pkg.resolve_type(ty, &scope);
                let stmt_ctx = self.pkg.ast.stmt_context(id);
                if let Some(&prev_id) = self.scopes.last().and_then(|s| s.get(&(name, stmt_ctx))) {
                    let prev_span = self.locals[prev_id.index()].span;
                    let s = self.pkg.interner.resolve(name);
                    self.pkg.diagnostics.push(
                        Diagnostic::error(format!("`{s}` is already declared in this block"))
                            .with_code("E0204")
                            .with_label(name_span, "redeclared here")
                            .with_secondary_label(prev_span, "first declared here"),
                    );
                }
                match init {
                    Some(init_expr) => {
                        let actual = self.check_expr(init_expr, Some(decl_ty));
                        if let Err((exp, got)) = self.check_assignable(init_expr, decl_ty, actual) {
                            let ispan = self.pkg.ast.expr_span(init_expr);
                            let exp_s = self.pkg.ty_name(exp);
                            let got_s = self.pkg.ty_name(got);
                            self.pkg.diagnostics.push(
                                Diagnostic::error(format!(
                                    "mismatched types: expected `{exp_s}`, found `{got_s}`"
                                ))
                                .with_code("E0206")
                                .with_label(ispan, format!("expected `{exp_s}`, found `{got_s}`")),
                            );
                        }
                    }
                    None => {
                        let s = self.pkg.interner.resolve(name);
                        let stmt_span = self.pkg.ast.stmt_span(id);
                        self.pkg.diagnostics.push(
                            Diagnostic::error(format!(
                                "variable `{s}` must be initialized at declaration"
                            ))
                            .with_code("E0290")
                            .with_label(stmt_span, "missing `= <expr>` initializer")
                            .with_help("Mink has no zero initialization; use `Option[T]` with `None` if empty"),
                        );
                    }
                }
                let lid = self.define_local(name, decl_ty, name_span);
                if let Some(scope) = self.scopes.last_mut() {
                    scope.insert((name, stmt_ctx), lid);
                }
                self.pkg.stmt_locals[id.index()] = Some(lid);
                false
            }
            StmtKind::Const {
                name,
                name_span,
                ty,
                value,
            } => {
                let scope = self.fn_type_scope();
                let annotated_ty = ty.map(|t| self.pkg.resolve_type(t, &scope));
                let visible = self.visible_local_consts_map();
                if let Some((cty, cval)) =
                    self.pkg
                        .eval_const_expr(self.cur_pkg(), value, annotated_ty, &visible)
                    && let Some(map) = self.local_consts.last_mut()
                {
                    if let std::collections::hash_map::Entry::Vacant(e) = map.entry(name) {
                        e.insert((cty, cval));
                    } else {
                        let s = self.pkg.interner.resolve(name);
                        self.pkg.diagnostics.push(
                            Diagnostic::error(format!(
                                "constant `{s}` is already declared in this block"
                            ))
                            .with_code("E0204")
                            .with_label(name_span, "redeclared here"),
                        );
                    }
                }
                false
            }
            StmtKind::Assign { target, value } => {
                // Special case: map insertion `m[k] = v` (target is `Index` on a `map[K]V`).
                if let ExprKind::Index { base, index } = self.pkg.ast.expr_kind(target) {
                    let base_ty = self.check_expr(base, None);
                    let base_ty = self.resolve_ty(base_ty);
                    if let TyKind::Map(k_ty, v_ty) = *self.pkg.types.kind(base_ty) {
                        let actual_k = self.check_expr(index, Some(k_ty));
                        if let Err((exp, got)) = self.unify(k_ty, actual_k) {
                            let idx_span = self.pkg.ast.expr_span(index);
                            let exp_s = self.pkg.ty_name(exp);
                            let got_s = self.pkg.ty_name(got);
                            self.pkg.diagnostics.push(
                                Diagnostic::error(format!(
                                    "mismatched map key type: expected `{exp_s}`, found `{got_s}`"
                                ))
                                .with_code("E0206")
                                .with_label(idx_span, format!("expected `{exp_s}`, found `{got_s}`")),
                            );
                        }
                        self.pkg.expr_types[target.index()] = v_ty;
                        self.touched_exprs.push(target);
                        let val_ty = self.check_expr(value, Some(v_ty));
                        if let Err((exp, got)) = self.check_assignable(value, v_ty, val_ty) {
                            let val_span = self.pkg.ast.expr_span(value);
                            let exp_s = self.pkg.ty_name(exp);
                            let got_s = self.pkg.ty_name(got);
                            self.pkg.diagnostics.push(
                                Diagnostic::error(format!(
                                    "mismatched map value type: expected `{exp_s}`, found `{got_s}`"
                                ))
                                .with_code("E0206")
                                .with_label(val_span, format!("expected `{exp_s}`, found `{got_s}`")),
                            );
                        }
                        return false;
                    }
                }

                let target_ty = self.check_expr(target, None);
                if target_ty != TyId::ERROR && !self.is_addressable(target) {
                    let span = self.pkg.ast.expr_span(target);
                    self.pkg.diagnostics.push(
                        Diagnostic::error("invalid assignment target")
                            .with_code("E0224")
                            .with_label(span, "cannot assign to this expression"),
                    );
                    self.check_expr(value, None);
                    return false;
                }
                if let Some(Resolution::Local(lid)) = self.pkg.expr_resolutions[target.index()] {
                    self.pkg.stmt_locals[id.index()] = Some(lid);
                }
                let expected = self.resolve_ty(target_ty);
                let val_ty = self.check_expr(value, Some(expected));
                if let Err((exp, got)) = self.check_assignable(value, expected, val_ty) {
                    let val_span = self.pkg.ast.expr_span(value);
                    let target_span = self.pkg.ast.expr_span(target);
                    let exp_s = self.pkg.ty_name(exp);
                    let got_s = self.pkg.ty_name(got);
                    self.pkg.diagnostics.push(
                        Diagnostic::error(format!(
                            "mismatched types: expected `{exp_s}`, found `{got_s}`"
                        ))
                        .with_code("E0206")
                        .with_label(val_span, format!("expected `{exp_s}`, found `{got_s}`"))
                        .with_secondary_label(
                            target_span,
                            format!("assignment target has type `{exp_s}`"),
                        ),
                    );
                }
                false
            }
            StmtKind::CompoundAssign { op, target, value } => {
                let target_ty = self.check_expr(target, None);
                let target_ty = self.resolve_ty(target_ty);
                if target_ty != TyId::ERROR && !self.is_addressable(target) {
                    let span = self.pkg.ast.expr_span(target);
                    self.pkg.diagnostics.push(
                        Diagnostic::error("invalid assignment target")
                            .with_code("E0224")
                            .with_label(span, "cannot assign to this expression"),
                    );
                    self.check_expr(value, None);
                    return false;
                }
                let stmt_span = self.pkg.ast.stmt_span(id);
                if matches!(op, BinaryOp::Shl | BinaryOp::Shr) {
                    let val_ty = self.check_expr(value, None);
                    let val_ty = self.resolve_ty(val_ty);
                    if target_ty != TyId::ERROR && !self.pkg.types.is_integer(target_ty) {
                        let s = self.pkg.ty_name(target_ty);
                        self.pkg.diagnostics.push(
                            Diagnostic::error(format!(
                                "cannot apply `{}=` to `{s}`",
                                op.as_str()
                            ))
                            .with_code("E0213")
                            .with_label(stmt_span, "expected integer target"),
                        );
                    }
                    if val_ty != TyId::ERROR && !self.pkg.types.is_integer(val_ty) {
                        let s = self.pkg.ty_name(val_ty);
                        self.pkg.diagnostics.push(
                            Diagnostic::error(format!(
                                "shift amount must be an integer, found `{s}`"
                            ))
                            .with_code("E0213")
                            .with_label(self.pkg.ast.expr_span(value), "expected integer shift count"),
                        );
                    }
                } else {
                    let val_ty = self.check_expr(value, Some(target_ty));
                    match self.unify(target_ty, val_ty) {
                        Ok(unified) => {
                            let unified = self.resolve_ty(unified);
                            let ok = match op {
                                BinaryOp::Add => {
                                    unified == TyId::STRING
                                        || self.pkg.types.is_numeric(unified)
                                }
                                BinaryOp::Sub | BinaryOp::Mul | BinaryOp::Div => {
                                    self.pkg.types.is_numeric(unified)
                                }
                                BinaryOp::Mod
                                | BinaryOp::BitAnd
                                | BinaryOp::BitOr
                                | BinaryOp::BitXor => self.pkg.types.is_integer(unified),
                                _ => false,
                            };
                            if unified != TyId::ERROR && !ok {
                                let s = self.pkg.ty_name(unified);
                                self.pkg.diagnostics.push(
                                    Diagnostic::error(format!(
                                        "cannot apply `{}=` to `{s}`",
                                        op.as_str()
                                    ))
                                    .with_code("E0213")
                                    .with_label(stmt_span, "invalid operand type for compound assignment"),
                                );
                            }
                        }
                        Err((exp, got)) => {
                            let exp_s = self.pkg.ty_name(exp);
                            let got_s = self.pkg.ty_name(got);
                            self.pkg.diagnostics.push(
                                Diagnostic::error(format!(
                                    "mismatched types: expected `{exp_s}`, found `{got_s}`"
                                ))
                                .with_code("E0206")
                                .with_label(
                                    self.pkg.ast.expr_span(value),
                                    format!("expected `{exp_s}`, found `{got_s}`"),
                                ),
                            );
                        }
                    }
                }
                false
            }
            StmtKind::Expr(expr) => {
                self.check_expr(expr, None);
                self.pkg.expr_builtins[expr.index()] == Some(BuiltinCall::Panic)
            }
            StmtKind::Go { expr } => {
                let is_call = matches!(
                    self.pkg.ast.expr_kind(expr),
                    ExprKind::Call { .. } | ExprKind::MethodCall { .. }
                );
                self.check_expr(expr, None);
                if !is_call
                    || self.pkg.expr_enum_inits[expr.index()].is_some()
                    || self.pkg.expr_builtins[expr.index()].is_some()
                {
                    let span = self.pkg.ast.expr_span(expr);
                    self.pkg.diagnostics.push(
                        Diagnostic::error("`go` requires a function or method call")
                            .with_code("E0280")
                            .with_label(span, "expected a function or method call"),
                    );
                }
                false
            }
            StmtKind::Send { chan, value } => {
                let chan_ty = self.check_expr(chan, None);
                let chan_ty = self.resolve_ty(chan_ty);
                match *self.pkg.types.kind(chan_ty) {
                    TyKind::Chan(elem_ty) => {
                        let actual = self.check_expr(value, Some(elem_ty));
                        if let Err((exp, got)) = self.check_assignable(value, elem_ty, actual) {
                            let vspan = self.pkg.ast.expr_span(value);
                            let exp_s = self.pkg.ty_name(exp);
                            let got_s = self.pkg.ty_name(got);
                            self.pkg.diagnostics.push(
                                Diagnostic::error(format!(
                                    "cannot send `{got_s}` on channel of type `chan {exp_s}`"
                                ))
                                .with_code("E0206")
                                .with_label(vspan, format!("expected `{exp_s}`, found `{got_s}`")),
                            );
                        }
                    }
                    TyKind::Error => {
                        let _ = self.check_expr(value, None);
                    }
                    _ => {
                        let _ = self.check_expr(value, None);
                        let cspan = self.pkg.ast.expr_span(chan);
                        let ts = self.pkg.ty_name(chan_ty);
                        self.pkg.diagnostics.push(
                            Diagnostic::error(format!("cannot send to non-channel type `{ts}`"))
                                .with_code("E0281")
                                .with_label(cspan, "expected a channel `chan T`"),
                        );
                    }
                }
                false
            }
            StmtKind::Select { arms } => {
                let arm_ids: Vec<_> = self.pkg.ast.select_arm_slice(arms).to_vec();
                let mut all_arms_return = !arm_ids.is_empty();
                let mut default_span: Option<Span> = None;

                for aid in arm_ids {
                    let kind = self.pkg.ast.select_arms.kind()[aid.index()];
                    let body = self.pkg.ast.select_arms.body()[aid.index()];
                    let arm_span = self.pkg.ast.select_arms.span()[aid.index()];
                    let arm_ctx = self.pkg.ast.select_arms.context()[aid.index()];
                    self.scopes.push(HashMap::new());
                    match kind {
                        mink_ast::SelectArmKind::Recv { binding, chan } => {
                            let chan_ty = self.check_expr(chan, None);
                            let chan_ty = self.resolve_ty(chan_ty);
                            let recv_ty = match *self.pkg.types.kind(chan_ty) {
                                TyKind::Chan(elem_ty) => self.pkg.types.option_ty(elem_ty),
                                TyKind::Error => TyId::ERROR,
                                _ => {
                                    let cspan = self.pkg.ast.expr_span(chan);
                                    let ts = self.pkg.ty_name(chan_ty);
                                    self.pkg.diagnostics.push(
                                        Diagnostic::error(format!(
                                            "cannot receive from non-channel type `{ts}`"
                                        ))
                                        .with_code("E0281")
                                        .with_label(cspan, "expected a channel `chan T`"),
                                    );
                                    TyId::ERROR
                                }
                            };
                            if let Some((sym, bspan)) = binding {
                                let lid = self.define_local(sym, recv_ty, bspan);
                                if let Some(scope) = self.scopes.last_mut() {
                                    scope.insert((sym, arm_ctx), lid);
                                }
                                self.pkg.select_arm_locals[aid.index()] = Some(lid);
                            }
                        }
                        mink_ast::SelectArmKind::Send { chan, value } => {
                            let chan_ty = self.check_expr(chan, None);
                            let chan_ty = self.resolve_ty(chan_ty);
                            match *self.pkg.types.kind(chan_ty) {
                                TyKind::Chan(elem_ty) => {
                                    let actual = self.check_expr(value, Some(elem_ty));
                                    if let Err((exp, got)) =
                                        self.check_assignable(value, elem_ty, actual)
                                    {
                                        let vspan = self.pkg.ast.expr_span(value);
                                        let exp_s = self.pkg.ty_name(exp);
                                        let got_s = self.pkg.ty_name(got);
                                        self.pkg.diagnostics.push(
                                            Diagnostic::error(format!(
                                                "cannot send `{got_s}` on channel of type `chan {exp_s}`"
                                            ))
                                            .with_code("E0206")
                                            .with_label(
                                                vspan,
                                                format!("expected `{exp_s}`, found `{got_s}`"),
                                            ),
                                        );
                                    }
                                }
                                TyKind::Error => {
                                    let _ = self.check_expr(value, None);
                                }
                                _ => {
                                    let _ = self.check_expr(value, None);
                                    let cspan = self.pkg.ast.expr_span(chan);
                                    let ts = self.pkg.ty_name(chan_ty);
                                    self.pkg.diagnostics.push(
                                        Diagnostic::error(format!(
                                            "cannot send to non-channel type `{ts}`"
                                        ))
                                        .with_code("E0281")
                                        .with_label(cspan, "expected a channel `chan T`"),
                                    );
                                }
                            }
                        }
                        mink_ast::SelectArmKind::Default => {
                            if let Some(prev) = default_span {
                                self.pkg.diagnostics.push(
                                    Diagnostic::error("duplicate `default` arm in `select`")
                                        .with_code("E0283")
                                        .with_label(arm_span, "duplicate `default` arm")
                                        .with_secondary_label(prev, "first `default` arm here"),
                                );
                            } else {
                                default_span = Some(arm_span);
                            }
                        }
                    }
                    let arm_returns = self.check_stmt(body);
                    if !arm_returns {
                        all_arms_return = false;
                    }
                    self.scopes.pop();
                }

                all_arms_return
            }
            StmtKind::Defer { expr } => {
                let is_call = matches!(
                    self.pkg.ast.expr_kind(expr),
                    ExprKind::Call { .. } | ExprKind::MethodCall { .. }
                );
                self.check_expr(expr, None);
                if !is_call
                    || self.pkg.expr_enum_inits[expr.index()].is_some()
                    || self.pkg.expr_builtins[expr.index()].is_some()
                {
                    let span = self.pkg.ast.expr_span(expr);
                    self.pkg.diagnostics.push(
                        Diagnostic::error("`defer` requires a function or method call")
                            .with_code("E0249")
                            .with_label(span, "expected a function or method call"),
                    );
                }
                false
            }
            StmtKind::If {
                cond,
                then_block,
                else_branch,
            } => {
                let cond_ty = self.check_expr(cond, Some(TyId::BOOL));
                if let Err((exp, got)) = self.unify(TyId::BOOL, cond_ty) {
                    let span = self.pkg.ast.expr_span(cond);
                    let exp_s = self.pkg.ty_name(exp);
                    let got_s = self.pkg.ty_name(got);
                    self.pkg.diagnostics.push(
                        Diagnostic::error(format!(
                            "`if` condition must be `bool`, found `{got_s}`"
                        ))
                        .with_code("E0207")
                        .with_label(span, format!("expected `{exp_s}`, found `{got_s}`")),
                    );
                }
                let then_returns = self.check_stmt(then_block);
                let else_returns = match else_branch {
                    Some(eb) => self.check_stmt(eb),
                    None => false,
                };
                then_returns && else_returns
            }
            StmtKind::Match { scrutinee, arms } => {
                let scrutinee_ty = self.check_expr(scrutinee, None);
                let scrutinee_ty = self.resolve_ty(scrutinee_ty);
                let arm_ids: Vec<_> = self.pkg.ast.match_arm_slice(arms).to_vec();
                let mut all_arms_return = !arm_ids.is_empty();

                for aid in arm_ids {
                    let pat = self.pkg.ast.match_arms.pattern()[aid.index()];
                    let body = self.pkg.ast.match_arms.body()[aid.index()];
                    self.scopes.push(HashMap::new());
                    self.check_pattern(pat, scrutinee_ty);
                    let arm_returns = self.check_stmt(body);
                    if !arm_returns {
                        all_arms_return = false;
                    }
                    self.scopes.pop();
                }

                let match_span = self.pkg.ast.stmt_span(id);
                let exhaustive = exhaust::check_exhaustiveness(
                    self.pkg.ast,
                    scrutinee_ty,
                    match_span,
                    arms,
                    &self.pkg.pattern_resolutions,
                    &self.pkg.types,
                    &self.pkg.enums,
                    self.pkg.interner,
                    self.pkg.diagnostics,
                );
                exhaustive && all_arms_return
            }
            StmtKind::For {
                init,
                cond,
                post,
                body,
            } => {
                self.scopes.push(HashMap::new());
                self.local_consts.push(HashMap::new());
                if let Some(init_stmt) = init {
                    self.check_stmt(init_stmt);
                }
                if let Some(c) = cond {
                    let cond_ty = self.check_expr(c, Some(TyId::BOOL));
                    if let Err((exp, got)) = self.unify(TyId::BOOL, cond_ty) {
                        let span = self.pkg.ast.expr_span(c);
                        let exp_s = self.pkg.ty_name(exp);
                        let got_s = self.pkg.ty_name(got);
                        self.pkg.diagnostics.push(
                            Diagnostic::error(format!(
                                "`for` condition must be `bool`, found `{got_s}`"
                            ))
                            .with_code("E0207")
                            .with_label(span, format!("expected `{exp_s}`, found `{got_s}`")),
                        );
                    }
                }
                self.loop_depth += 1;
                self.check_stmt(body);
                if let Some(post_stmt) = post {
                    self.check_stmt(post_stmt);
                }
                self.loop_depth -= 1;
                self.local_consts.pop();
                self.scopes.pop();
                cond.is_none() && !self.contains_break(body)
            }
            StmtKind::ForRange {
                index_name,
                value_name,
                iter,
                body,
            } => {
                let iter_ty = self.check_expr(iter, None);
                let iter_ty = self.resolve_ty(iter_ty);
                let stmt_ctx = self.pkg.ast.stmt_context(id);
                self.scopes.push(HashMap::new());
                let (idx_lid, val_lid) = match *self.pkg.types.kind(iter_ty) {
                    TyKind::Chan(elem_ty) => {
                        if let Some((_, vspan)) = value_name {
                            self.pkg.diagnostics.push(
                                Diagnostic::error(
                                    "`for ... range` over a channel takes at most one variable",
                                )
                                .with_code("E0284")
                                .with_label(vspan, "unexpected second iteration variable"),
                            );
                        }
                        let v_lid = index_name.map(|(sym, sp)| {
                            let lid = self.define_local(sym, elem_ty, sp);
                            if let Some(scope) = self.scopes.last_mut() {
                                scope.insert((sym, stmt_ctx), lid);
                            }
                            lid
                        });
                        (v_lid, None)
                    }
                    TyKind::Slice(elem) => {
                        let i_lid = index_name.map(|(sym, sp)| {
                            let lid = self.define_local(sym, TyId::INT, sp);
                            if let Some(scope) = self.scopes.last_mut() {
                                scope.insert((sym, stmt_ctx), lid);
                            }
                            lid
                        });
                        let v_lid = value_name.map(|(sym, sp)| {
                            let lid = self.define_local(sym, elem, sp);
                            if let Some(scope) = self.scopes.last_mut() {
                                scope.insert((sym, stmt_ctx), lid);
                            }
                            lid
                        });
                        (i_lid, v_lid)
                    }
                    TyKind::String => {
                        let i_lid = index_name.map(|(sym, sp)| {
                            let lid = self.define_local(sym, TyId::INT, sp);
                            if let Some(scope) = self.scopes.last_mut() {
                                scope.insert((sym, stmt_ctx), lid);
                            }
                            lid
                        });
                        let v_lid = value_name.map(|(sym, sp)| {
                            let lid = self.define_local(sym, TyId::U8, sp);
                            if let Some(scope) = self.scopes.last_mut() {
                                scope.insert((sym, stmt_ctx), lid);
                            }
                            lid
                        });
                        (i_lid, v_lid)
                    }
                    TyKind::Error => {
                        let i_lid = index_name.map(|(sym, sp)| {
                            let lid = self.define_local(sym, TyId::ERROR, sp);
                            if let Some(scope) = self.scopes.last_mut() {
                                scope.insert((sym, stmt_ctx), lid);
                            }
                            lid
                        });
                        let v_lid = value_name.map(|(sym, sp)| {
                            let lid = self.define_local(sym, TyId::ERROR, sp);
                            if let Some(scope) = self.scopes.last_mut() {
                                scope.insert((sym, stmt_ctx), lid);
                            }
                            lid
                        });
                        (i_lid, v_lid)
                    }
                    _ => {
                        let span = self.pkg.ast.expr_span(iter);
                        let ts = self.pkg.ty_name(iter_ty);
                        self.pkg.diagnostics.push(
                            Diagnostic::error(format!("cannot `range` over type `{ts}`"))
                                .with_code("E0264")
                                .with_label(span, "expected a slice `[]T`, `string`, or `chan T`"),
                        );
                        (None, None)
                    }
                };
                self.pkg.stmt_for_range_locals[id.index()] = Some((idx_lid, val_lid));
                self.loop_depth += 1;
                self.check_stmt(body);
                self.loop_depth -= 1;
                self.scopes.pop();
                false
            }
            StmtKind::MacroCall { name, name_span, .. } => {
                let mname = self.pkg.interner.resolve(name);
                self.pkg.diagnostics.push(
                    Diagnostic::error(format!("unexpanded macro invocation `{mname}!`"))
                        .with_code("E0270")
                        .with_label(name_span, "macro was not expanded"),
                );
                false
            }
            StmtKind::Return(expr) => {
                let expected = self.cur_return_ty;
                let ret_span = self.cur_return_span;
                let stmt_span = self.pkg.ast.stmt_span(id);
                match (expected, expr) {
                    (TyId::UNIT, None) => {}
                    (TyId::UNIT, Some(e)) => {
                        let actual = self.check_expr(e, None);
                        let e_span = self.pkg.ast.expr_span(e);
                        let got_s = self.pkg.ty_name(actual);
                        self.pkg.diagnostics.push(
                            Diagnostic::error(format!(
                                "cannot return value of type `{got_s}` from a function with no return type"
                            ))
                            .with_code("E0208")
                            .with_label(e_span, "unexpected return value")
                            .with_secondary_label(
                                ret_span,
                                "function has no declared return type",
                            ),
                        );
                    }
                    (TyId::ERROR, None) => {}
                    (exp, None) => {
                        let exp_s = self.pkg.ty_name(exp);
                        self.pkg.diagnostics.push(
                            Diagnostic::error(format!("missing return value: expected `{exp_s}`"))
                                .with_code("E0209")
                                .with_label(
                                    stmt_span,
                                    format!("expected a value of type `{exp_s}`"),
                                )
                                .with_secondary_label(
                                    ret_span,
                                    format!("return type `{exp_s}` declared here"),
                                ),
                        );
                    }
                    (exp, Some(e)) => {
                        let actual = self.check_expr(e, Some(exp));
                        if let Err((exp, got)) = self.check_assignable(e, exp, actual) {
                            let e_span = self.pkg.ast.expr_span(e);
                            let exp_s = self.pkg.ty_name(exp);
                            let got_s = self.pkg.ty_name(got);
                            self.pkg.diagnostics.push(
                                Diagnostic::error(format!(
                                    "mismatched return type: expected `{exp_s}`, found `{got_s}`"
                                ))
                                .with_code("E0206")
                                .with_label(
                                    e_span,
                                    format!("expected `{exp_s}`, found `{got_s}`"),
                                )
                                .with_secondary_label(
                                    ret_span,
                                    format!("return type `{exp_s}` declared here"),
                                ),
                            );
                        }
                    }
                }
                true
            }
            StmtKind::Break => {
                if self.loop_depth == 0 {
                    let span = self.pkg.ast.stmt_span(id);
                    self.pkg.diagnostics.push(
                        Diagnostic::error("`break` used outside of a `for` loop")
                            .with_code("E0211")
                            .with_label(span, "not inside a loop"),
                    );
                }
                false
            }
            StmtKind::Continue => {
                if self.loop_depth == 0 {
                    let span = self.pkg.ast.stmt_span(id);
                    self.pkg.diagnostics.push(
                        Diagnostic::error("`continue` used outside of a `for` loop")
                            .with_code("E0211")
                            .with_label(span, "not inside a loop"),
                    );
                }
                false
            }
            StmtKind::Error => false,
        }
    }

    fn check_pattern(&mut self, pat_id: PatternId, expected_ty: TyId) {
        let expected_ty = self.resolve_ty(expected_ty);
        let span = self.pkg.ast.pattern_span(pat_id);
        match self.pkg.ast.pattern_kind(pat_id) {
            PatternKind::Wildcard => {
                self.pkg.pattern_resolutions[pat_id.index()] = Some(ResolvedPattern::Wildcard);
            }
            PatternKind::BoolLit(v) => {
                if let Err((exp, got)) = self.unify(expected_ty, TyId::BOOL) {
                    let exp_s = self.pkg.ty_name(exp);
                    let got_s = self.pkg.ty_name(got);
                    self.pkg.diagnostics.push(
                        Diagnostic::error(format!(
                            "mismatched pattern type: expected `{exp_s}`, found `{got_s}`"
                        ))
                        .with_code("E0206")
                        .with_label(span, format!("expected `{exp_s}`")),
                    );
                }
                self.pkg.pattern_resolutions[pat_id.index()] = Some(ResolvedPattern::BoolLit(v));
            }
            PatternKind::IntLit(v) => {
                let lit_ty = self.fresh_int_var();
                if let Err((exp, got)) = self.unify(expected_ty, lit_ty) {
                    let exp_s = self.pkg.ty_name(exp);
                    let got_s = self.pkg.ty_name(got);
                    self.pkg.diagnostics.push(
                        Diagnostic::error(format!(
                            "mismatched pattern type: expected `{exp_s}`, found `{got_s}`"
                        ))
                        .with_code("E0206")
                        .with_label(span, format!("expected `{exp_s}`")),
                    );
                }
                self.pkg.pattern_resolutions[pat_id.index()] = Some(ResolvedPattern::IntLit(v));
            }
            PatternKind::Ident(sym) => {
                let name = self.pkg.interner.resolve(sym);
                if name == "None" && matches!(self.pkg.types.kind(expected_ty), TyKind::Option(_)) {
                    self.pkg.pattern_resolutions[pat_id.index()] = Some(ResolvedPattern::Variant {
                        variant_idx: 0,
                        sub_patterns: Vec::new(),
                    });
                    return;
                }
                if let TyKind::Enum(eid, _) = *self.pkg.types.kind(expected_ty)
                    && let Some((vidx, vdef)) = self.pkg.enums[eid.index()]
                        .variants
                        .iter()
                        .enumerate()
                        .find(|(_, v)| v.name == sym)
                {
                    let epkg = self.pkg.enums[eid.index()].pkg;
                    let vfields = vdef.fields.len();
                    self.pkg
                        .check_exported(self.cur_pkg(), epkg, sym, span, "enum variant");
                    if vfields > 0 {
                        self.pkg.diagnostics.push(
                            Diagnostic::error(format!(
                                "variant `{name}` expects {vfields} payload binding(s)"
                            ))
                            .with_code("E0243")
                            .with_label(span, format!("expected `{name}(...)`")),
                        );
                    }
                    self.pkg.pattern_resolutions[pat_id.index()] = Some(ResolvedPattern::Variant {
                        variant_idx: vidx as u32,
                        sub_patterns: Vec::new(),
                    });
                    return;
                }

                let pat_ctx = self.pkg.ast.pattern_context(pat_id);
                let lid = self.define_local(sym, expected_ty, span);
                if let Some(scope) = self.scopes.last_mut() {
                    scope.insert((sym, pat_ctx), lid);
                }
                self.pkg.pattern_resolutions[pat_id.index()] = Some(ResolvedPattern::Binding(lid));
            }
            PatternKind::Variant {
                pkg_name,
                enum_name,
                variant_name,
                variant_span,
                args,
            } => {
                let sub_ids: Vec<PatternId> = self.pkg.ast.pattern_slice(args).to_vec();
                let vname_str = self.pkg.interner.resolve(variant_name).to_owned();

                let resolved = match self.pkg.types.kind(expected_ty).clone() {
                    TyKind::Option(inner) => {
                        if let Some(en) = enum_name
                            && self.pkg.interner.resolve(en) != "Option"
                        {
                            self.pkg.diagnostics.push(
                                Diagnostic::error(format!(
                                    "mismatched pattern: expected `Option`, found `{}`",
                                    self.pkg.interner.resolve(en)
                                ))
                                .with_code("E0206")
                                .with_label(span, "expected an `Option` variant"),
                            );
                            None
                        } else {
                            match vname_str.as_str() {
                                "None" => Some((0u32, vec![])),
                                "Some" => Some((1u32, vec![inner])),
                                _ => {
                                    self.pkg.diagnostics.push(
                                        Diagnostic::error(format!(
                                            "`Option` has no variant `{vname_str}`"
                                        ))
                                        .with_code("E0244")
                                        .with_label(variant_span, "expected `Some` or `None`"),
                                    );
                                    None
                                }
                            }
                        }
                    }
                    TyKind::Result(ok, err) => {
                        if let Some(en) = enum_name
                            && self.pkg.interner.resolve(en) != "Result"
                        {
                            self.pkg.diagnostics.push(
                                Diagnostic::error(format!(
                                    "mismatched pattern: expected `Result`, found `{}`",
                                    self.pkg.interner.resolve(en)
                                ))
                                .with_code("E0206")
                                .with_label(span, "expected a `Result` variant"),
                            );
                            None
                        } else {
                            match vname_str.as_str() {
                                "Ok" => Some((0u32, vec![ok])),
                                "Err" => Some((1u32, vec![err])),
                                _ => {
                                    self.pkg.diagnostics.push(
                                        Diagnostic::error(format!(
                                            "`Result` has no variant `{vname_str}`"
                                        ))
                                        .with_code("E0244")
                                        .with_label(variant_span, "expected `Ok` or `Err`"),
                                    );
                                    None
                                }
                            }
                        }
                    }
                    TyKind::Enum(eid, eargs) => {
                        let def = self.pkg.enums[eid.index()].clone();
                        let pkg_mismatch = if let Some(pn) = pkg_name {
                            self.pkg.pkg_imports[self.cur_pkg().index()]
                                .get(&pn)
                                .copied()
                                != Some(def.pkg)
                        } else {
                            false
                        };
                        if pkg_mismatch {
                            self.pkg.diagnostics.push(
                                Diagnostic::error("mismatched package qualifier in enum pattern")
                                    .with_code("E0206")
                                    .with_label(span, "enum belongs to a different package"),
                            );
                            None
                        } else if let Some(en) = enum_name
                            && en != def.name
                        {
                            let exp_s = self.pkg.interner.resolve(def.name);
                            let got_s = self.pkg.interner.resolve(en);
                            self.pkg.diagnostics.push(
                                Diagnostic::error(format!(
                                    "mismatched enum in pattern: expected `{exp_s}`, found `{got_s}`"
                                ))
                                .with_code("E0206")
                                .with_label(span, format!("expected variant of `{exp_s}`")),
                            );
                            None
                        } else if let Some((idx, vdef)) = def
                            .variants
                            .iter()
                            .enumerate()
                            .find(|(_, v)| v.name == variant_name)
                        {
                            self.pkg.check_exported(
                                self.cur_pkg(),
                                def.pkg,
                                variant_name,
                                variant_span,
                                "enum variant",
                            );
                            let fields: Vec<TyId> = vdef
                                .fields
                                .iter()
                                .map(|&f| {
                                    if eargs.is_empty() {
                                        f
                                    } else {
                                        substitute_ty(
                                            &mut self.pkg.types,
                                            f,
                                            &eargs,
                                            &self.pkg.impls,
                                        )
                                    }
                                })
                                .collect();
                            Some((idx as u32, fields))
                        } else {
                            let ename = self.pkg.interner.resolve(def.name);
                            self.pkg.diagnostics.push(
                                Diagnostic::error(format!(
                                    "enum `{ename}` has no variant `{vname_str}`"
                                ))
                                .with_code("E0244")
                                .with_label(variant_span, "unknown variant"),
                            );
                            None
                        }
                    }
                    TyKind::Error => None,
                    _ => {
                        let exp_s = self.pkg.ty_name(expected_ty);
                        self.pkg.diagnostics.push(
                            Diagnostic::error(format!(
                                "cannot match variant `{vname_str}` against type `{exp_s}`"
                            ))
                            .with_code("E0206")
                            .with_label(span, format!("scrutinee has type `{exp_s}`")),
                        );
                        None
                    }
                };

                if let Some((variant_idx, field_tys)) = resolved {
                    if sub_ids.len() != field_tys.len() {
                        self.pkg.diagnostics.push(
                            Diagnostic::error(format!(
                                "variant `{vname_str}` has {} field(s), but pattern has {}",
                                field_tys.len(),
                                sub_ids.len()
                            ))
                            .with_code("E0243")
                            .with_label(span, format!("expected {} binding(s)", field_tys.len())),
                        );
                    }
                    for (i, &sub) in sub_ids.iter().enumerate() {
                        let fty = field_tys.get(i).copied().unwrap_or(TyId::ERROR);
                        self.check_pattern(sub, fty);
                    }
                    self.pkg.pattern_resolutions[pat_id.index()] = Some(ResolvedPattern::Variant {
                        variant_idx,
                        sub_patterns: sub_ids,
                    });
                }
            }
            PatternKind::Error => {}
        }
    }

    fn contains_break(&self, id: StmtId) -> bool {
        match self.pkg.ast.stmt_kind(id) {
            StmtKind::Break => true,
            StmtKind::Block(range) => self
                .pkg
                .ast
                .stmt_slice(range)
                .iter()
                .any(|&s| self.contains_break(s)),
            StmtKind::If {
                then_block,
                else_branch,
                ..
            } => {
                self.contains_break(then_block)
                    || else_branch.is_some_and(|eb| self.contains_break(eb))
            }
            StmtKind::Match { arms, .. } => self
                .pkg
                .ast
                .match_arm_slice(arms)
                .iter()
                .any(|&a| self.contains_break(self.pkg.ast.match_arms.body()[a.index()])),
            StmtKind::Select { arms } => self
                .pkg
                .ast
                .select_arm_slice(arms)
                .iter()
                .any(|&a| self.contains_break(self.pkg.ast.select_arms.body()[a.index()])),
            StmtKind::For { .. } | StmtKind::ForRange { .. } => false,
            _ => false,
        }
    }

    fn is_addressable(&self, id: ExprId) -> bool {
        match self.pkg.ast.expr_kind(id) {
            ExprKind::Ident(_) | ExprKind::SelfValue => {
                matches!(
                    self.pkg.expr_resolutions[id.index()],
                    Some(Resolution::Local(_) | Resolution::Capture { .. })
                )
            }
            ExprKind::Unary {
                op: UnaryOp::Deref, ..
            } => true,
            ExprKind::Index { base, .. } => {
                let bty = self.pkg.expr_types[base.index()];
                matches!(self.pkg.types.kind(bty), TyKind::Slice(_))
            }
            ExprKind::Field { base, .. } => {
                self.pkg.expr_fields[id.index()].is_some_and(|f| f.auto_deref_count > 0)
                    || self.is_addressable(base)
            }
            ExprKind::TupleIndex { base, .. } => {
                self.pkg.expr_tuple_indices[id.index()].is_some_and(|t| t.auto_deref_count > 0)
                    || self.is_addressable(base)
            }
            _ => false,
        }
    }

    fn check_expr(&mut self, id: ExprId, expected: Option<TyId>) -> TyId {
        let ty = match self.pkg.ast.expr_kind(id) {
            ExprKind::IntLit(_) => match expected.map(|t| self.resolve_ty(t)) {
                Some(t) if self.pkg.types.is_integer(t) => t,
                _ => self.fresh_int_var(),
            },
            ExprKind::FloatLit(_) => match expected.map(|t| self.resolve_ty(t)) {
                Some(t) if self.pkg.types.is_float(t) => t,
                _ => self.fresh_float_var(),
            },
            ExprKind::BoolLit(_) => TyId::BOOL,
            ExprKind::StrLit(_) => TyId::STRING,
            ExprKind::SelfValue => match self.self_local {
                Some(lid) => {
                    self.pkg.expr_resolutions[id.index()] = Some(Resolution::Local(lid));
                    self.resolve_ty(self.locals[lid.index()].ty)
                }
                None => {
                    let span = self.pkg.ast.expr_span(id);
                    self.pkg.diagnostics.push(
                        Diagnostic::error("`self` is not available in this function")
                            .with_code("E0225")
                            .with_label(span, "function has no `self` receiver"),
                    );
                    TyId::ERROR
                }
            },
            ExprKind::Ident(sym) => self.check_ident(id, sym, expected),
            ExprKind::GenericInst { base, args } => {
                let span = self.pkg.ast.expr_span(id);
                // Allow explicitly instantiated generic function as a first-class function value: `f := Id[int]`.
                let fn_res = match self.pkg.ast.expr_kind(base) {
                    ExprKind::Ident(sym) => self.pkg.func_by_name.get(&(self.cur_pkg(), sym)).copied(),
                    ExprKind::Field {
                        base: pkg_base,
                        field,
                        field_span,
                    } => {
                        if let ExprKind::Ident(pkg_alias) = self.pkg.ast.expr_kind(pkg_base)
                            && let Some(&target_pkg) =
                                self.pkg.pkg_imports[self.cur_pkg().index()].get(&pkg_alias)
                            && let Some(&fid) = self.pkg.func_by_name.get(&(target_pkg, field))
                        {
                            self.pkg.check_exported(
                                self.cur_pkg(),
                                target_pkg,
                                field,
                                field_span,
                                "function",
                            );
                            Some(fid)
                        } else {
                            None
                        }
                    }
                    _ => None,
                };
                if let Some(fid) = fn_res {
                    let target = self.pkg.functions[fid.index()].clone();
                    let fn_name = self.pkg.interner.resolve(target.name).to_owned();
                    let targs = self.resolve_explicit_or_inferred_type_args(
                        &target.type_params,
                        Some(args),
                        span,
                        &format!("function `{fn_name}`"),
                    );
                    self.pkg.expr_resolutions[id.index()] = Some(Resolution::Func(fid));
                    self.pkg.expr_call_type_args[id.index()] = targs.clone();
                    let param_tys: Vec<TyId> = target
                        .params
                        .iter()
                        .map(|&(_, pty, _)| {
                            substitute_ty(&mut self.pkg.types, pty, &targs, &self.pkg.impls)
                        })
                        .collect();
                    let ret_ty =
                        substitute_ty(&mut self.pkg.types, target.return_ty, &targs, &self.pkg.impls);
                    self.pkg.types.func_ty(param_tys, ret_ty)
                } else {
                    let _ = self.check_expr(base, None);
                    self.pkg.diagnostics.push(
                        Diagnostic::error("generic instantiation cannot be used as a value by itself")
                            .with_code("E0214")
                            .with_label(span, "call this function or construct a variant/struct"),
                    );
                    TyId::ERROR
                }
            }
            ExprKind::Tuple(range) => {
                let elem_exprs: Vec<ExprId> = self.pkg.ast.expr_slice(range).to_vec();
                let expected_elems = expected.and_then(|e| {
                    let r = self.resolve_ty(e);
                    match self.pkg.types.kind(r) {
                        TyKind::Tuple(es) if es.len() == elem_exprs.len() => Some(es.clone()),
                        _ => None,
                    }
                });
                let mut elem_tys = Vec::with_capacity(elem_exprs.len());
                for (i, eid) in elem_exprs.into_iter().enumerate() {
                    let exp_i = expected_elems.as_ref().map(|v| v[i]);
                    let actual_i = self.check_expr(eid, exp_i);
                    let final_i = if let Some(exp) = exp_i {
                        match self.check_assignable(eid, exp, actual_i) {
                            Ok(t) => t,
                            Err(_) => actual_i,
                        }
                    } else {
                        actual_i
                    };
                    elem_tys.push(final_i);
                }
                if elem_tys.contains(&TyId::ERROR) {
                    TyId::ERROR
                } else {
                    self.pkg.types.tuple(elem_tys)
                }
            }
            ExprKind::StructLit {
                pkg,
                name,
                name_span,
                type_args,
                fields,
            } => self.check_struct_lit(id, pkg, name, name_span, type_args, fields, expected),
            ExprKind::SliceLit { elem_ty, elems } => self.check_slice_lit(elem_ty, elems),
            ExprKind::MapLit {
                key_ty,
                val_ty,
                entries,
            } => self.check_map_lit(key_ty, val_ty, entries),
            ExprKind::Make { ty, cap } => self.check_make(id, ty, cap),
            ExprKind::Index { base, index } => self.check_index(id, base, index),
            ExprKind::Slice { base, low, high } => self.check_slice_expr(id, base, low, high),
            ExprKind::Field {
                base,
                field,
                field_span,
            } => self.check_field_access(id, base, field, field_span, expected),
            ExprKind::TupleIndex {
                base,
                index,
                index_span,
            } => self.check_tuple_index(id, base, index, index_span),
            ExprKind::MethodCall {
                receiver,
                method,
                method_span,
                args,
            } => self.check_method_call(id, receiver, method, method_span, args, expected),
            ExprKind::Unary { op, operand } => self.check_unary(op, operand, expected),
            ExprKind::Binary { op, lhs, rhs } => self.check_binary(id, op, lhs, rhs, expected),
            ExprKind::Call { callee, args } => self.check_call(id, callee, args, expected),
            ExprKind::Closure {
                params,
                return_type,
                body,
            } => self.check_closure(id, params, return_type, body),
            ExprKind::MacroCall {
                name, name_span, ..
            } => {
                let mname = self.pkg.interner.resolve(name);
                self.pkg.diagnostics.push(
                    Diagnostic::error(format!("unexpanded macro invocation `{mname}!`"))
                        .with_code("E0270")
                        .with_label(name_span, "macro was not expanded"),
                );
                TyId::ERROR
            }
            ExprKind::Recv(inner) => {
                let ch_ty = self.check_expr(inner, None);
                let ch_ty = self.resolve_ty(ch_ty);
                match *self.pkg.types.kind(ch_ty) {
                    TyKind::Chan(elem_ty) => self.pkg.types.option_ty(elem_ty),
                    TyKind::Error => TyId::ERROR,
                    _ => {
                        let span = self.pkg.ast.expr_span(inner);
                        let ts = self.pkg.ty_name(ch_ty);
                        self.pkg.diagnostics.push(
                            Diagnostic::error(format!(
                                "cannot receive from non-channel type `{ts}`"
                            ))
                            .with_code("E0281")
                            .with_label(span, "expected a channel `chan T`"),
                        );
                        TyId::ERROR
                    }
                }
            }
            ExprKind::Try(inner) => self.check_try(id, inner),
            ExprKind::Error => TyId::ERROR,
        };

        self.pkg.expr_types[id.index()] = ty;
        self.touched_exprs.push(id);
        ty
    }

    fn check_slice_lit(&mut self, elem_ty_id: TypeId, elems: IdxRange<ExprId>) -> TyId {
        let scope = self.fn_type_scope();
        let elem_ty = self.pkg.resolve_type(elem_ty_id, &scope);
        let elem_ids: Vec<ExprId> = self.pkg.ast.expr_slice(elems).to_vec();
        for eid in elem_ids {
            let actual = self.check_expr(eid, Some(elem_ty));
            if let Err((exp, got)) = self.check_assignable(eid, elem_ty, actual) {
                let span = self.pkg.ast.expr_span(eid);
                let exp_s = self.pkg.ty_name(exp);
                let got_s = self.pkg.ty_name(got);
                self.pkg.diagnostics.push(
                    Diagnostic::error(format!(
                        "mismatched slice element type: expected `{exp_s}`, found `{got_s}`"
                    ))
                    .with_code("E0206")
                    .with_label(span, format!("expected `{exp_s}`, found `{got_s}`")),
                );
            }
        }
        if elem_ty == TyId::ERROR {
            TyId::ERROR
        } else {
            self.pkg.types.slice_ty(elem_ty)
        }
    }

    fn check_map_lit(
        &mut self,
        key_ty_id: TypeId,
        val_ty_id: TypeId,
        entries: IdxRange<mink_ast::MapEntryId>,
    ) -> TyId {
        let scope = self.fn_type_scope();
        let key_ty = self.pkg.resolve_type(key_ty_id, &scope);
        let val_ty = self.pkg.resolve_type(val_ty_id, &scope);
        if key_ty != TyId::ERROR && !self.pkg.types.is_map_key(key_ty) {
            let ks = self.pkg.ty_name(key_ty);
            let kspan = self.pkg.ast.type_span(key_ty_id);
            self.pkg.diagnostics.push(
                Diagnostic::error(format!("type `{ks}` cannot be used as a map key"))
                    .with_code("E0262")
                    .with_label(kspan, "map keys must be integer, `bool`, or `string`"),
            );
        }
        let entry_ids: Vec<_> = self.pkg.ast.map_entry_slice(entries).to_vec();
        for eid in entry_ids {
            let k_expr = self.pkg.ast.map_entries.key()[eid.index()];
            let v_expr = self.pkg.ast.map_entries.value()[eid.index()];
            let ak = self.check_expr(k_expr, Some(key_ty));
            if let Err((exp, got)) = self.unify(key_ty, ak) {
                let span = self.pkg.ast.expr_span(k_expr);
                let exp_s = self.pkg.ty_name(exp);
                let got_s = self.pkg.ty_name(got);
                self.pkg.diagnostics.push(
                    Diagnostic::error(format!(
                        "mismatched map key type: expected `{exp_s}`, found `{got_s}`"
                    ))
                    .with_code("E0206")
                    .with_label(span, format!("expected `{exp_s}`, found `{got_s}`")),
                );
            }
            let av = self.check_expr(v_expr, Some(val_ty));
            if let Err((exp, got)) = self.check_assignable(v_expr, val_ty, av) {
                let span = self.pkg.ast.expr_span(v_expr);
                let exp_s = self.pkg.ty_name(exp);
                let got_s = self.pkg.ty_name(got);
                self.pkg.diagnostics.push(
                    Diagnostic::error(format!(
                        "mismatched map value type: expected `{exp_s}`, found `{got_s}`"
                    ))
                    .with_code("E0206")
                    .with_label(span, format!("expected `{exp_s}`, found `{got_s}`")),
                );
            }
        }
        if key_ty == TyId::ERROR || val_ty == TyId::ERROR {
            TyId::ERROR
        } else {
            self.pkg.types.map_ty(key_ty, val_ty)
        }
    }

    fn check_make(&mut self, expr_id: ExprId, ty_id: TypeId, cap: Option<ExprId>) -> TyId {
        let scope = self.fn_type_scope();
        let ty = self.pkg.resolve_type(ty_id, &scope);
        let span = self.pkg.ast.expr_span(expr_id);
        match self.pkg.types.kind(ty).clone() {
            TyKind::Slice(_) => {
                if let Some(cap_expr) = cap {
                    let cap_ty = self.check_expr(cap_expr, Some(TyId::INT));
                    if let Err((exp, got)) = self.unify(TyId::INT, cap_ty) {
                        let cspan = self.pkg.ast.expr_span(cap_expr);
                        let exp_s = self.pkg.ty_name(exp);
                        let got_s = self.pkg.ty_name(got);
                        self.pkg.diagnostics.push(
                            Diagnostic::error(format!(
                                "`make` slice capacity must be `int`, found `{got_s}`"
                            ))
                            .with_code("E0206")
                            .with_label(cspan, format!("expected `{exp_s}`, found `{got_s}`")),
                        );
                    }
                } else {
                    self.pkg.diagnostics.push(
                        Diagnostic::error("`make` for a slice requires a capacity argument")
                            .with_code("E0263")
                            .with_label(span, "expected `make([]T, cap)`")
                            .with_help(
                                "Mink does not zero-initialize elements; `make([]T, cap)` creates a slice with length 0 and capacity `cap`",
                            ),
                    );
                }
                ty
            }
            TyKind::Map(_, _) => {
                if let Some(cap_expr) = cap {
                    let cspan = self.pkg.ast.expr_span(cap_expr);
                    let _ = self.check_expr(cap_expr, None);
                    self.pkg.diagnostics.push(
                        Diagnostic::error("`make(map[K]V)` takes no extra arguments")
                            .with_code("E0263")
                            .with_label(cspan, "unexpected argument"),
                    );
                }
                ty
            }
            TyKind::Chan(_) => {
                if let Some(cap_expr) = cap {
                    let cap_ty = self.check_expr(cap_expr, Some(TyId::INT));
                    if let Err((exp, got)) = self.unify(TyId::INT, cap_ty) {
                        let cspan = self.pkg.ast.expr_span(cap_expr);
                        let exp_s = self.pkg.ty_name(exp);
                        let got_s = self.pkg.ty_name(got);
                        self.pkg.diagnostics.push(
                            Diagnostic::error(format!(
                                "`make` channel buffer size must be `int`, found `{got_s}`"
                            ))
                            .with_code("E0206")
                            .with_label(cspan, format!("expected `{exp_s}`, found `{got_s}`")),
                        );
                    }
                }
                ty
            }
            TyKind::Error => TyId::ERROR,
            _ => {
                let ts = self.pkg.ty_name(ty);
                self.pkg.diagnostics.push(
                    Diagnostic::error(format!("cannot `make` type `{ts}`"))
                        .with_code("E0263")
                        .with_label(
                            self.pkg.ast.type_span(ty_id),
                            "expected a slice `[]T`, map `map[K]V`, or channel `chan T`",
                        ),
                );
                if let Some(c) = cap {
                    let _ = self.check_expr(c, None);
                }
                TyId::ERROR
            }
        }
    }

    fn check_index(&mut self, expr_id: ExprId, base: ExprId, index: ExprId) -> TyId {
        let base_ty = self.check_expr(base, None);
        let base_ty = self.resolve_ty(base_ty);
        if base_ty == TyId::ERROR {
            let _ = self.check_expr(index, None);
            return TyId::ERROR;
        }
        match self.pkg.types.kind(base_ty).clone() {
            TyKind::Slice(elem_ty) => {
                let idx_ty = self.check_expr(index, Some(TyId::INT));
                if let Err((exp, got)) = self.unify(TyId::INT, idx_ty) {
                    let span = self.pkg.ast.expr_span(index);
                    let exp_s = self.pkg.ty_name(exp);
                    let got_s = self.pkg.ty_name(got);
                    self.pkg.diagnostics.push(
                        Diagnostic::error(format!(
                            "slice index must be `int`, found `{got_s}`"
                        ))
                        .with_code("E0206")
                        .with_label(span, format!("expected `{exp_s}`, found `{got_s}`")),
                    );
                }
                elem_ty
            }
            TyKind::String => {
                let idx_ty = self.check_expr(index, Some(TyId::INT));
                if let Err((exp, got)) = self.unify(TyId::INT, idx_ty) {
                    let span = self.pkg.ast.expr_span(index);
                    let exp_s = self.pkg.ty_name(exp);
                    let got_s = self.pkg.ty_name(got);
                    self.pkg.diagnostics.push(
                        Diagnostic::error(format!(
                            "string index must be `int`, found `{got_s}`"
                        ))
                        .with_code("E0206")
                        .with_label(span, format!("expected `{exp_s}`, found `{got_s}`")),
                    );
                }
                TyId::U8
            }
            TyKind::Map(k_ty, v_ty) => {
                let idx_ty = self.check_expr(index, Some(k_ty));
                if let Err((exp, got)) = self.unify(k_ty, idx_ty) {
                    let span = self.pkg.ast.expr_span(index);
                    let exp_s = self.pkg.ty_name(exp);
                    let got_s = self.pkg.ty_name(got);
                    self.pkg.diagnostics.push(
                        Diagnostic::error(format!(
                            "mismatched map key type: expected `{exp_s}`, found `{got_s}`"
                        ))
                        .with_code("E0206")
                        .with_label(span, format!("expected `{exp_s}`, found `{got_s}`")),
                    );
                }
                // Map lookup in Mink returns `Option[V]` (no zero values, no `nil`).
                self.pkg.types.option_ty(v_ty)
            }
            _ => {
                let _ = self.check_expr(index, None);
                let ts = self.pkg.ty_name(base_ty);
                let span = self.pkg.ast.expr_span(expr_id);
                self.pkg.diagnostics.push(
                    Diagnostic::error(format!("cannot index into type `{ts}`"))
                        .with_code("E0264")
                        .with_label(span, "expected a slice `[]T`, `string`, or `map[K]V`"),
                );
                TyId::ERROR
            }
        }
    }

    fn check_slice_expr(
        &mut self,
        expr_id: ExprId,
        base: ExprId,
        low: Option<ExprId>,
        high: Option<ExprId>,
    ) -> TyId {
        let base_ty = self.check_expr(base, None);
        let base_ty = self.resolve_ty(base_ty);
        if let Some(lo) = low {
            let lt = self.check_expr(lo, Some(TyId::INT));
            if let Err((exp, got)) = self.unify(TyId::INT, lt) {
                let span = self.pkg.ast.expr_span(lo);
                let exp_s = self.pkg.ty_name(exp);
                let got_s = self.pkg.ty_name(got);
                self.pkg.diagnostics.push(
                    Diagnostic::error(format!("slice lower bound must be `int`, found `{got_s}`"))
                        .with_code("E0206")
                        .with_label(span, format!("expected `{exp_s}`, found `{got_s}`")),
                );
            }
        }
        if let Some(hi) = high {
            let ht = self.check_expr(hi, Some(TyId::INT));
            if let Err((exp, got)) = self.unify(TyId::INT, ht) {
                let span = self.pkg.ast.expr_span(hi);
                let exp_s = self.pkg.ty_name(exp);
                let got_s = self.pkg.ty_name(got);
                self.pkg.diagnostics.push(
                    Diagnostic::error(format!("slice upper bound must be `int`, found `{got_s}`"))
                        .with_code("E0206")
                        .with_label(span, format!("expected `{exp_s}`, found `{got_s}`")),
                );
            }
        }
        if base_ty == TyId::ERROR {
            return TyId::ERROR;
        }
        match self.pkg.types.kind(base_ty) {
            TyKind::Slice(_) | TyKind::String => base_ty,
            _ => {
                let ts = self.pkg.ty_name(base_ty);
                let span = self.pkg.ast.expr_span(expr_id);
                self.pkg.diagnostics.push(
                    Diagnostic::error(format!("cannot slice type `{ts}`"))
                        .with_code("E0264")
                        .with_label(span, "expected a slice `[]T` or `string`"),
                );
                TyId::ERROR
            }
        }
    }

    fn check_closure(
        &mut self,
        expr_id: ExprId,
        params: IdxRange<mink_ast::ParamId>,
        return_type: Option<TypeId>,
        body: StmtId,
    ) -> TyId {
        let span = self.pkg.ast.expr_span(expr_id);
        let scope = self.fn_type_scope();
        let param_ids: Vec<_> = self.pkg.ast.param_slice(params).to_vec();
        let mut param_sigs = Vec::with_capacity(param_ids.len());
        let mut param_tys = Vec::with_capacity(param_ids.len());
        for pid in param_ids {
            let pname = self.pkg.ast.params.name()[pid.index()];
            let pspan = self.pkg.ast.params.name_span()[pid.index()];
            let pty_id = self.pkg.ast.params.ty()[pid.index()];
            let pty = self.pkg.resolve_type(pty_id, &scope);
            param_sigs.push((pname, pty, pspan));
            param_tys.push(pty);
        }
        let (ret_ty, ret_span) = match return_type {
            Some(rt) => (self.pkg.resolve_type(rt, &scope), self.pkg.ast.type_span(rt)),
            None => (TyId::UNIT, span),
        };

        let closure_fid = FuncId(self.pkg.functions.len() as u32);
        let link_name = format!("{}__closure_{}", self.func.link_name, closure_fid.0);
        self.pkg.functions.push(FuncSig {
            id: closure_fid,
            pkg: self.cur_pkg(),
            decl: self.func.decl,
            link_name,
            name: self.func.name,
            name_span: span,
            type_params: self.func.type_params.clone(),
            impl_type_param_count: self.func.impl_type_param_count,
            owner_ty: self.func.owner_ty,
            impl_id: self.func.impl_id,
            receiver: ReceiverKind::None,
            params: param_sigs.clone(),
            return_ty: ret_ty,
            return_span: ret_span,
            body,
            is_closure: true,
            captures: Vec::new(),
        });
        self.pkg.func_locals.push(Vec::new());
        self.pkg.expr_closures[expr_id.index()] = Some(closure_fid);
        self.closure_func_ids.push(closure_fid);

        // Push enclosing frame onto `outer_frames` and switch to closure's frame.
        let saved = SavedFrame {
            scopes: std::mem::replace(&mut self.scopes, vec![HashMap::new()]),
            local_consts: std::mem::replace(&mut self.local_consts, vec![HashMap::new()]),
            self_local: self.self_local.take(),
            locals: std::mem::take(&mut self.locals),
            captures: std::mem::take(&mut self.captures),
            capture_map: std::mem::take(&mut self.capture_map),
            loop_depth: std::mem::replace(&mut self.loop_depth, 0),
            return_ty: std::mem::replace(&mut self.cur_return_ty, ret_ty),
            return_span: std::mem::replace(&mut self.cur_return_span, ret_span),
        };
        self.outer_frames.push(saved);

        let expr_ctx = self.pkg.ast.expr_context(expr_id);
        for &(pname, pty, pspan) in &param_sigs {
            let lid = self.define_local(pname, pty, pspan);
            self.scopes[0].insert((pname, expr_ctx), lid);
        }

        let returns = self.check_stmt(body);
        if ret_ty != TyId::UNIT && ret_ty != TyId::ERROR && !returns {
            let ret_name = self.pkg.ty_name(ret_ty);
            let body_span = self.pkg.ast.stmt_span(body);
            self.pkg.diagnostics.push(
                Diagnostic::error("closure does not return a value on all paths")
                    .with_code("E0210")
                    .with_label(ret_span, format!("expected return type `{ret_name}`"))
                    .with_secondary_label(body_span, "control flow can reach end of closure body")
                    .with_help("add an explicit `return` statement (Mink has no implicit returns)"),
            );
        }

        let closure_locals = std::mem::take(&mut self.locals);
        let closure_captures = std::mem::take(&mut self.captures);
        self.pkg.func_locals[closure_fid.index()] = closure_locals;
        self.pkg.functions[closure_fid.index()].captures = closure_captures;

        // Restore enclosing frame.
        let restored = self.outer_frames.pop().expect("balanced closure frame stack");
        self.scopes = restored.scopes;
        self.local_consts = restored.local_consts;
        self.self_local = restored.self_local;
        self.locals = restored.locals;
        self.captures = restored.captures;
        self.capture_map = restored.capture_map;
        self.loop_depth = restored.loop_depth;
        self.cur_return_ty = restored.return_ty;
        self.cur_return_span = restored.return_span;

        if param_tys.contains(&TyId::ERROR) || ret_ty == TyId::ERROR {
            TyId::ERROR
        } else {
            self.pkg.types.func_ty(param_tys, ret_ty)
        }
    }

    fn check_ident(&mut self, id: ExprId, sym: Symbol, expected: Option<TyId>) -> TyId {
        let ctx = self.pkg.ast.expr_context(id);
        let span = self.pkg.ast.expr_span(id);
        if let Some(found) = self.lookup_local_or_capture(sym, ctx, span) {
            return match found {
                FoundVar::Local(lid, ty) => {
                    self.pkg.expr_resolutions[id.index()] = Some(Resolution::Local(lid));
                    ty
                }
                FoundVar::Capture {
                    cap_ptr_local,
                    capture_idx,
                    ty,
                } => {
                    self.pkg.expr_resolutions[id.index()] = Some(Resolution::Capture {
                        cap_ptr_local,
                        capture_idx,
                    });
                    ty
                }
            };
        }

        if let Some((cty, cval)) = self.lookup_local_const(sym) {
            self.pkg.expr_const_values[id.index()] = Some(cval);
            return cty;
        }

        if self.pkg.interner.resolve(sym) == "None" {
            self.pkg.expr_enum_inits[id.index()] = Some(EnumInitInfo { variant_idx: 0 });
            let inner = match expected.map(|e| self.resolve_ty(e)) {
                Some(exp) => match *self.pkg.types.kind(exp) {
                    TyKind::Option(t) => t,
                    _ => self.fresh_type_var(span),
                },
                None => self.fresh_type_var(span),
            };
            return self.pkg.types.option_ty(inner);
        }

        let pkg = self.cur_pkg();
        if let Some(&cid) = self.pkg.const_by_name.get(&(pkg, sym)) {
            let cdef = self.pkg.consts[cid.index()].clone();
            self.pkg.expr_resolutions[id.index()] = Some(Resolution::Const(cid));
            self.pkg.expr_const_values[id.index()] = Some(cdef.value);
            return cdef.ty;
        }
        if let Some(&target_pkg) = self.pkg.pkg_imports[pkg.index()].get(&sym) {
            self.pkg.expr_resolutions[id.index()] = Some(Resolution::Package(target_pkg));
            return TyId::ERROR;
        }
        if let Some(&fid) = self.pkg.func_by_name.get(&(pkg, sym)) {
            self.pkg.expr_resolutions[id.index()] = Some(Resolution::Func(fid));
            let sig = self.pkg.functions[fid.index()].clone();
            if sig.type_params.is_empty() {
                let param_tys: Vec<TyId> = sig.params.iter().map(|&(_, t, _)| t).collect();
                return self.pkg.types.func_ty(param_tys, sig.return_ty);
            }
            return TyId::ERROR;
        }
        if let Some(&ow) = self.pkg.type_by_name.get(&(pkg, sym)) {
            self.pkg.expr_resolutions[id.index()] = Some(match ow {
                OwnerType::Struct(sid) => Resolution::Struct(sid),
                OwnerType::Enum(eid) => Resolution::Enum(eid),
            });
            return TyId::ERROR;
        }

        let name = self.pkg.interner.resolve(sym);
        self.pkg.diagnostics.push(
            Diagnostic::error(format!("cannot find `{name}` in this scope"))
                .with_code("E0205")
                .with_label(span, "not found in this scope"),
        );
        TyId::ERROR
    }

    fn resolve_explicit_or_inferred_type_args(
        &mut self,
        params: &[TypeParamDef],
        explicit: Option<IdxRange<TypeId>>,
        span: Span,
        item_desc: &str,
    ) -> Vec<TyId> {
        let expected_n = params.len();
        let scope = self.fn_type_scope();
        let resolved: Vec<TyId> = match explicit {
            Some(range) if !range.is_empty() => {
                let ids: Vec<TypeId> = self.pkg.ast.type_slice(range).to_vec();
                if ids.len() != expected_n {
                    self.pkg.diagnostics.push(
                        Diagnostic::error(format!(
                            "{item_desc} expects {expected_n} type argument(s), found {}",
                            ids.len()
                        ))
                        .with_code("E0242")
                        .with_label(span, format!("expected {expected_n} type argument(s)")),
                    );
                    (0..expected_n).map(|_| TyId::ERROR).collect()
                } else {
                    ids.into_iter()
                        .map(|t| self.pkg.resolve_type(t, &scope))
                        .collect()
                }
            }
            _ => (0..expected_n).map(|_| self.fresh_type_var(span)).collect(),
        };

        for (tp, &ty_arg) in params.iter().zip(&resolved) {
            for &bound_iid in &tp.bounds {
                self.pending_bounds.push(PendingBoundCheck {
                    ty: ty_arg,
                    interface: bound_iid,
                    span,
                });
            }
        }
        resolved
    }

    fn check_try(&mut self, expr_id: ExprId, inner: ExprId) -> TyId {
        let inner_ty = self.check_expr(inner, None);
        let inner_ty = self.resolve_ty(inner_ty);
        let span = self.pkg.ast.expr_span(expr_id);
        let fn_ret = self.cur_return_ty;
        let ret_span = self.cur_return_span;

        if inner_ty == TyId::ERROR {
            return TyId::ERROR;
        }

        match self.pkg.types.kind(inner_ty).clone() {
            TyKind::Option(ok_ty) => {
                if !matches!(self.pkg.types.kind(fn_ret), TyKind::Option(_) | TyKind::Error) {
                    let ret_s = self.pkg.ty_name(fn_ret);
                    self.pkg.diagnostics.push(
                        Diagnostic::error(format!(
                            "cannot use `?` on `Option` in a function returning `{ret_s}`"
                        ))
                        .with_code("E0247")
                        .with_label(
                            span,
                            "`?` requires enclosing function to return `Option[...]`",
                        )
                        .with_secondary_label(
                            ret_span,
                            format!("function returns `{ret_s}`"),
                        ),
                    );
                    return TyId::ERROR;
                }
                self.pkg.expr_try[expr_id.index()] = Some(TryInfo { is_option: true });
                ok_ty
            }
            TyKind::Result(ok_ty, err_ty) => match self.pkg.types.kind(fn_ret).clone() {
                TyKind::Result(_, fn_err_ty) => {
                    if let Err((exp, got)) = self.unify(fn_err_ty, err_ty) {
                        let exp_s = self.pkg.ty_name(exp);
                        let got_s = self.pkg.ty_name(got);
                        self.pkg.diagnostics.push(
                            Diagnostic::error(format!(
                                "incompatible error type for `?`: expected `{exp_s}`, found `{got_s}`"
                            ))
                            .with_code("E0247")
                            .with_label(
                                span,
                                format!("error type `{got_s}` does not match `{exp_s}`"),
                            )
                            .with_secondary_label(
                                ret_span,
                                format!("enclosing function expects error type `{exp_s}`"),
                            ),
                        );
                        return TyId::ERROR;
                    }
                    self.pkg.expr_try[expr_id.index()] = Some(TryInfo { is_option: false });
                    ok_ty
                }
                TyKind::Error => ok_ty,
                _ => {
                    let ret_s = self.pkg.ty_name(fn_ret);
                    self.pkg.diagnostics.push(
                        Diagnostic::error(format!(
                            "cannot use `?` on `Result` in a function returning `{ret_s}`"
                        ))
                        .with_code("E0247")
                        .with_label(
                            span,
                            "`?` requires enclosing function to return `Result[..., E]`",
                        )
                        .with_secondary_label(
                            ret_span,
                            format!("function returns `{ret_s}`"),
                        ),
                    );
                    TyId::ERROR
                }
            },
            _ => {
                let got_s = self.pkg.ty_name(inner_ty);
                self.pkg.diagnostics.push(
                    Diagnostic::error(format!(
                        "`?` can only be applied to `Option` or `Result`, found `{got_s}`"
                    ))
                    .with_code("E0246")
                    .with_label(
                        span,
                        format!("expected `Option[T]` or `Result[T, E]`, found `{got_s}`"),
                    ),
                );
                TyId::ERROR
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn check_struct_lit(
        &mut self,
        expr_id: ExprId,
        pkg_qual: Option<(Symbol, Span)>,
        name: Symbol,
        name_span: Span,
        type_args: IdxRange<TypeId>,
        fields: IdxRange<mink_ast::FieldInitId>,
        expected: Option<TyId>,
    ) -> TyId {
        let init_ids: Vec<_> = self.pkg.ast.field_init_slice(fields).to_vec();
        let target_pkg = match pkg_qual {
            Some((pkg_alias, pkg_span)) => {
                let Some(&tp) = self.pkg.pkg_imports[self.cur_pkg().index()].get(&pkg_alias) else {
                    let ps = self.pkg.interner.resolve(pkg_alias);
                    self.pkg.diagnostics.push(
                        Diagnostic::error(format!("unknown imported package `{ps}`"))
                            .with_code("E0260")
                            .with_label(pkg_span, "package not imported"),
                    );
                    for fid in init_ids {
                        let val = self.pkg.ast.field_inits.value()[fid.index()];
                        self.check_expr(val, None);
                    }
                    return TyId::ERROR;
                };
                tp
            }
            None => self.cur_pkg(),
        };

        let Some(OwnerType::Struct(sid)) = self.pkg.type_by_name.get(&(target_pkg, name)).copied()
        else {
            let s = self.pkg.interner.resolve(name);
            self.pkg.diagnostics.push(
                Diagnostic::error(format!("unknown struct `{s}`"))
                    .with_code("E0226")
                    .with_label(name_span, "struct not found in this scope"),
            );
            for fid in init_ids {
                let val = self.pkg.ast.field_inits.value()[fid.index()];
                self.check_expr(val, None);
            }
            return TyId::ERROR;
        };

        self.pkg
            .check_exported(self.cur_pkg(), target_pkg, name, name_span, "struct");

        self.pkg.expr_resolutions[expr_id.index()] = Some(Resolution::Struct(sid));
        let struct_def = self.pkg.structs[sid.index()].clone();
        let struct_name = self.pkg.interner.resolve(struct_def.name).to_owned();
        let resolved_type_args = self.resolve_explicit_or_inferred_type_args(
            &struct_def.type_params,
            if type_args.is_empty() {
                None
            } else {
                Some(type_args)
            },
            name_span,
            &format!("struct `{struct_name}`"),
        );

        let struct_ty = self.pkg.types.struct_ty(sid, resolved_type_args.clone());
        if let Some(exp) = expected {
            let exp_r = self.resolve_ty(exp);
            if matches!(self.pkg.types.kind(exp_r), TyKind::Struct(esid, _) if *esid == sid) {
                let _ = self.unify(exp_r, struct_ty);
            }
        }

        let mut provided: HashSet<Symbol> = HashSet::new();

        for fid in init_ids {
            let fname = self.pkg.ast.field_inits.name()[fid.index()];
            let fname_span = self.pkg.ast.field_inits.name_span()[fid.index()];
            let val_expr = self.pkg.ast.field_inits.value()[fid.index()];

            if !provided.insert(fname) {
                let fs = self.pkg.interner.resolve(fname);
                self.pkg.diagnostics.push(
                    Diagnostic::error(format!("duplicate field `{fs}` in struct literal"))
                        .with_code("E0227")
                        .with_label(fname_span, "field specified more than once"),
                );
                self.check_expr(val_expr, None);
                continue;
            }

            if let Some(fdef) = struct_def.fields.iter().find(|f| f.name == fname) {
                self.pkg.check_exported(
                    self.cur_pkg(),
                    struct_def.pkg,
                    fname,
                    fname_span,
                    "field",
                );
                let expected_fty = if resolved_type_args.is_empty() {
                    fdef.ty
                } else {
                    substitute_ty(
                        &mut self.pkg.types,
                        fdef.ty,
                        &resolved_type_args,
                        &self.pkg.impls,
                    )
                };
                let expected_fty = self.resolve_ty(expected_fty);
                let actual = self.check_expr(val_expr, Some(expected_fty));
                if let Err((exp, got)) = self.check_assignable(val_expr, expected_fty, actual) {
                    let val_span = self.pkg.ast.expr_span(val_expr);
                    let exp_s = self.pkg.ty_name(exp);
                    let got_s = self.pkg.ty_name(got);
                    self.pkg.diagnostics.push(
                        Diagnostic::error(format!(
                            "mismatched field type: expected `{exp_s}`, found `{got_s}`"
                        ))
                        .with_code("E0206")
                        .with_label(val_span, format!("expected `{exp_s}`, found `{got_s}`"))
                        .with_secondary_label(
                            fdef.name_span,
                            format!("field declared with type `{exp_s}`"),
                        ),
                    );
                }
            } else {
                let fs = self.pkg.interner.resolve(fname);
                let ss = self.pkg.interner.resolve(struct_def.name);
                self.pkg.diagnostics.push(
                    Diagnostic::error(format!("struct `{ss}` has no field named `{fs}`"))
                        .with_code("E0228")
                        .with_label(fname_span, "unknown field")
                        .with_secondary_label(struct_def.name_span, "struct defined here"),
                );
                self.check_expr(val_expr, None);
            }
        }

        let missing: Vec<&str> = struct_def
            .fields
            .iter()
            .filter(|f| !provided.contains(&f.name))
            .map(|f| self.pkg.interner.resolve(f.name))
            .collect();
        if !missing.is_empty() {
            let ss = self.pkg.interner.resolve(struct_def.name);
            let span = self.pkg.ast.expr_span(expr_id);
            self.pkg.diagnostics.push(
                Diagnostic::error(format!(
                    "missing field(s) in `{ss}` literal: {}",
                    missing.join(", ")
                ))
                .with_code("E0229")
                .with_label(span, format!("missing: {}", missing.join(", ")))
                .with_help("Mink does not zero-initialize structs; every field must be set"),
            );
        }

        self.resolve_ty(struct_ty)
    }

    fn extract_type_receiver(
        &self,
        expr: ExprId,
    ) -> Option<(OwnerType, Option<IdxRange<TypeId>>, Span)> {
        let pkg = self.cur_pkg();
        match self.pkg.ast.expr_kind(expr) {
            ExprKind::Ident(sym) => {
                if self
                    .lookup_local(sym, self.pkg.ast.expr_context(expr))
                    .is_none()
                {
                    self.pkg
                        .type_by_name
                        .get(&(pkg, sym))
                        .copied()
                        .map(|ow| (ow, None, self.pkg.ast.expr_span(expr)))
                } else {
                    None
                }
            }
            ExprKind::Field {
                base,
                field,
                field_span,
            } => {
                if let ExprKind::Ident(pkg_alias) = self.pkg.ast.expr_kind(base)
                    && self
                        .lookup_local(pkg_alias, self.pkg.ast.expr_context(base))
                        .is_none()
                    && let Some(&target_pkg) = self.pkg.pkg_imports[pkg.index()].get(&pkg_alias)
                {
                    self.pkg
                        .type_by_name
                        .get(&(target_pkg, field))
                        .copied()
                        .map(|ow| (ow, None, field_span))
                } else {
                    None
                }
            }
            ExprKind::GenericInst { base, args } => {
                self.extract_type_receiver(base)
                    .map(|(ow, _, sp)| (ow, Some(args), sp))
            }
            _ => None,
        }
    }

    fn check_field_access(
        &mut self,
        expr_id: ExprId,
        base: ExprId,
        field: Symbol,
        field_span: Span,
        expected: Option<TyId>,
    ) -> TyId {
        // Check imported package constants and first-class functions (`pkg.Const`, `pkg.Func`).
        if let ExprKind::Ident(pkg_alias) = self.pkg.ast.expr_kind(base)
            && self
                .lookup_local(pkg_alias, self.pkg.ast.expr_context(base))
                .is_none()
            && !self
                .capture_map
                .contains_key(&(pkg_alias, self.pkg.ast.expr_context(base)))
            && let Some(&target_pkg) = self.pkg.pkg_imports[self.cur_pkg().index()].get(&pkg_alias)
        {
            self.pkg.expr_resolutions[base.index()] = Some(Resolution::Package(target_pkg));
            if let Some(&cid) = self.pkg.const_by_name.get(&(target_pkg, field)) {
                self.pkg.check_exported(
                    self.cur_pkg(),
                    target_pkg,
                    field,
                    field_span,
                    "constant",
                );
                let cdef = self.pkg.consts[cid.index()].clone();
                self.pkg.expr_resolutions[expr_id.index()] = Some(Resolution::Const(cid));
                self.pkg.expr_const_values[expr_id.index()] = Some(cdef.value);
                return cdef.ty;
            }
            if let Some(&fid) = self.pkg.func_by_name.get(&(target_pkg, field)) {
                self.pkg.check_exported(
                    self.cur_pkg(),
                    target_pkg,
                    field,
                    field_span,
                    "function",
                );
                self.pkg.expr_resolutions[expr_id.index()] = Some(Resolution::Func(fid));
                let sig = self.pkg.functions[fid.index()].clone();
                if sig.type_params.is_empty() {
                    let param_tys: Vec<TyId> = sig.params.iter().map(|&(_, t, _)| t).collect();
                    return self.pkg.types.func_ty(param_tys, sig.return_ty);
                }
                return TyId::ERROR;
            }
            let ps = self.pkg.pkg_name_str(target_pkg).to_owned();
            let fs = self.pkg.interner.resolve(field);
            self.pkg.diagnostics.push(
                Diagnostic::error(format!("item `{fs}` not found in package `{ps}`"))
                    .with_code("E0205")
                    .with_label(field_span, format!("not found in package `{ps}`")),
            );
            return TyId::ERROR;
        }

        if let Some((OwnerType::Enum(eid), explicit_args, type_span)) =
            self.extract_type_receiver(base)
        {
            let def = self.pkg.enums[eid.index()].clone();
            self.pkg
                .check_exported(self.cur_pkg(), def.pkg, def.name, type_span, "enum");
            self.pkg.expr_resolutions[base.index()] = Some(Resolution::Enum(eid));
            let ename = self.pkg.interner.resolve(def.name).to_owned();
            let base_span = self.pkg.ast.expr_span(base);
            let resolved_args = self.resolve_explicit_or_inferred_type_args(
                &def.type_params,
                explicit_args,
                base_span,
                &format!("enum `{ename}`"),
            );
            let enum_ty = self.pkg.types.enum_ty(eid, resolved_args);
            if let Some(exp) = expected {
                let exp_r = self.resolve_ty(exp);
                if matches!(self.pkg.types.kind(exp_r), TyKind::Enum(eeid, _) if *eeid == eid) {
                    let _ = self.unify(exp_r, enum_ty);
                }
            }
            if let Some((idx, vdef)) = def.variants.iter().enumerate().find(|(_, v)| v.name == field)
            {
                self.pkg.check_exported(
                    self.cur_pkg(),
                    def.pkg,
                    field,
                    field_span,
                    "enum variant",
                );
                if !vdef.fields.is_empty() {
                    let vn = self.pkg.interner.resolve(field);
                    self.pkg.diagnostics.push(
                        Diagnostic::error(format!(
                            "variant `{vn}` expects {} argument(s)",
                            vdef.fields.len()
                        ))
                        .with_code("E0243")
                        .with_label(field_span, format!("expected `{vn}(...)`")),
                    );
                }
                self.pkg.expr_enum_inits[expr_id.index()] = Some(EnumInitInfo {
                    variant_idx: idx as u32,
                });
                return self.resolve_ty(enum_ty);
            } else {
                let vn = self.pkg.interner.resolve(field);
                self.pkg.diagnostics.push(
                    Diagnostic::error(format!("enum `{ename}` has no variant `{vn}`"))
                        .with_code("E0244")
                        .with_label(field_span, "unknown variant")
                        .with_secondary_label(def.name_span, "enum defined here"),
                );
                return TyId::ERROR;
            }
        }

        let base_ty = self.check_expr(base, None);
        let mut cur = self.resolve_ty(base_ty);
        if cur == TyId::ERROR {
            return TyId::ERROR;
        }

        let mut derefs = 0u8;
        while let Some(inner) = self.pkg.types.pointee(cur) {
            derefs += 1;
            cur = self.resolve_ty(inner);
        }

        let TyKind::Struct(sid, sargs) = self.pkg.types.kind(cur).clone() else {
            let cur_s = self.pkg.ty_name(base_ty);
            let fs = self.pkg.interner.resolve(field);
            self.pkg.diagnostics.push(
                Diagnostic::error(format!("cannot access field `{fs}` on type `{cur_s}`"))
                    .with_code("E0230")
                    .with_label(field_span, "not a struct or pointer to struct"),
            );
            return TyId::ERROR;
        };

        let def = self.pkg.structs[sid.index()].clone();
        if let Some((idx, fdef)) = def.fields.iter().enumerate().find(|(_, f)| f.name == field) {
            self.pkg
                .check_exported(self.cur_pkg(), def.pkg, field, field_span, "field");
            self.pkg.expr_fields[expr_id.index()] = Some(FieldAccessInfo {
                struct_id: sid,
                field_idx: idx as u32,
                auto_deref_count: derefs,
            });
            if sargs.is_empty() {
                fdef.ty
            } else {
                substitute_ty(&mut self.pkg.types, fdef.ty, &sargs, &self.pkg.impls)
            }
        } else {
            let fs = self.pkg.interner.resolve(field);
            let ss = self.pkg.interner.resolve(def.name);
            self.pkg.diagnostics.push(
                Diagnostic::error(format!("no field `{fs}` on struct `{ss}`"))
                    .with_code("E0228")
                    .with_label(field_span, "unknown field")
                    .with_secondary_label(def.name_span, "struct defined here"),
            );
            TyId::ERROR
        }
    }

    fn check_tuple_index(
        &mut self,
        expr_id: ExprId,
        base: ExprId,
        index: u32,
        index_span: Span,
    ) -> TyId {
        let base_ty = self.check_expr(base, None);
        let mut cur = self.resolve_ty(base_ty);
        if cur == TyId::ERROR {
            return TyId::ERROR;
        }

        let mut derefs = 0u8;
        while let Some(inner) = self.pkg.types.pointee(cur) {
            derefs += 1;
            cur = self.resolve_ty(inner);
        }

        let TyKind::Tuple(elems) = self.pkg.types.kind(cur).clone() else {
            let cur_s = self.pkg.ty_name(base_ty);
            self.pkg.diagnostics.push(
                Diagnostic::error(format!(
                    "cannot tuple-index `.{index}` on non-tuple type `{cur_s}`"
                ))
                .with_code("E0231")
                .with_label(index_span, "expected a tuple"),
            );
            return TyId::ERROR;
        };

        if let Some(&elem_ty) = elems.get(index as usize) {
            self.pkg.expr_tuple_indices[expr_id.index()] = Some(TupleIndexInfo {
                index,
                auto_deref_count: derefs,
            });
            elem_ty
        } else {
            let cur_s = self.pkg.ty_name(cur);
            self.pkg.diagnostics.push(
                Diagnostic::error(format!(
                    "tuple index `{index}` out of bounds for `{cur_s}`"
                ))
                .with_code("E0232")
                .with_label(
                    index_span,
                    format!("tuple has only {} element(s)", elems.len()),
                ),
            );
            TyId::ERROR
        }
    }

    fn check_method_call(
        &mut self,
        call_id: ExprId,
        receiver: ExprId,
        method: Symbol,
        method_span: Span,
        args: IdxRange<ExprId>,
        expected: Option<TyId>,
    ) -> TyId {
        let arg_ids: Vec<ExprId> = self.pkg.ast.expr_slice(args).to_vec();
        let call_span = self.pkg.ast.expr_span(call_id);

        // 0. Package-qualified function call: `math.Add(1, 2)`.
        if let ExprKind::Ident(pkg_alias) = self.pkg.ast.expr_kind(receiver)
            && self
                .lookup_local(pkg_alias, self.pkg.ast.expr_context(receiver))
                .is_none()
            && let Some(&target_pkg) = self.pkg.pkg_imports[self.cur_pkg().index()].get(&pkg_alias)
        {
            self.pkg.expr_resolutions[receiver.index()] = Some(Resolution::Package(target_pkg));
            if self.pkg.ast.packages[target_pkg.index()].import_path == "std/fmt" {
                let mname = self.pkg.interner.resolve(method);
                let fmt_kind = match mname {
                    "Print" => Some(FmtCallKind::Print),
                    "Println" => Some(FmtCallKind::Println),
                    "Sprintf" => Some(FmtCallKind::Sprintf),
                    _ => None,
                };
                if let Some(kind) = fmt_kind
                    && let Some(ret_ty) = self.try_check_std_fmt_call(
                        call_id,
                        target_pkg,
                        kind,
                        &arg_ids,
                        call_span,
                    )
                {
                    return ret_ty;
                }
            }
            let Some(&fid) = self.pkg.func_by_name.get(&(target_pkg, method)) else {
                let ps = self.pkg.pkg_name_str(target_pkg).to_owned();
                let ms = self.pkg.interner.resolve(method);
                self.pkg.diagnostics.push(
                    Diagnostic::error(format!("function `{ms}` not found in package `{ps}`"))
                        .with_code("E0205")
                        .with_label(method_span, format!("not found in package `{ps}`")),
                );
                for a in arg_ids {
                    self.check_expr(a, None);
                }
                return TyId::ERROR;
            };
            self.pkg
                .check_exported(self.cur_pkg(), target_pkg, method, method_span, "function");
            let target = self.pkg.functions[fid.index()].clone();
            let fn_name = self.pkg.interner.resolve(target.name).to_owned();
            let call_type_args = self.resolve_explicit_or_inferred_type_args(
                &target.type_params,
                None,
                call_span,
                &format!("function `{fn_name}`"),
            );
            self.pkg.expr_method_calls[call_id.index()] = Some(MethodCallInfo {
                dispatch: MethodDispatch::Direct(fid),
                receiver_mode: ReceiverMode::Static,
            });
            self.pkg.expr_call_type_args[call_id.index()] = call_type_args.clone();
            return self.check_call_args_instantiated(
                call_id,
                &target,
                &call_type_args,
                arg_ids,
                expected,
            );
        }

        // 1. Static associated call or enum payload constructor (`TypeName.Method(...)`, `pkg.Type.Method(...)`).
        if let Some((owner, explicit_args, type_span)) = self.extract_type_receiver(receiver) {
            let owner_pkg = self.pkg.owner_pkg(owner);
            let owner_name = self.pkg.owner_name(owner);
            self.pkg
                .check_exported(self.cur_pkg(), owner_pkg, owner_name, type_span, "type");
            self.pkg.expr_resolutions[receiver.index()] = Some(match owner {
                OwnerType::Struct(sid) => Resolution::Struct(sid),
                OwnerType::Enum(eid) => Resolution::Enum(eid),
            });

            if let OwnerType::Enum(eid) = owner {
                let def = self.pkg.enums[eid.index()].clone();
                if let Some((vidx, vdef)) =
                    def.variants.iter().enumerate().find(|(_, v)| v.name == method)
                {
                    self.pkg.check_exported(
                        self.cur_pkg(),
                        def.pkg,
                        method,
                        method_span,
                        "enum variant",
                    );
                    let ename = self.pkg.interner.resolve(def.name).to_owned();
                    let recv_span = self.pkg.ast.expr_span(receiver);
                    let resolved_args = self.resolve_explicit_or_inferred_type_args(
                        &def.type_params,
                        explicit_args,
                        recv_span,
                        &format!("enum `{ename}`"),
                    );
                    let enum_ty = self.pkg.types.enum_ty(eid, resolved_args.clone());
                    if let Some(exp) = expected {
                        let exp_r = self.resolve_ty(exp);
                        if matches!(self.pkg.types.kind(exp_r), TyKind::Enum(eeid, _) if *eeid == eid)
                        {
                            let _ = self.unify(exp_r, enum_ty);
                        }
                    }

                    if arg_ids.len() != vdef.fields.len() {
                        let vn = self.pkg.interner.resolve(method);
                        self.pkg.diagnostics.push(
                            Diagnostic::error(format!(
                                "variant `{vn}` expects {} argument(s), found {}",
                                vdef.fields.len(),
                                arg_ids.len()
                            ))
                            .with_code("E0243")
                            .with_label(
                                call_span,
                                format!("expected {} argument(s)", vdef.fields.len()),
                            )
                            .with_secondary_label(vdef.name_span, "variant defined here"),
                        );
                    }
                    for (i, arg_id) in arg_ids.into_iter().enumerate() {
                        let expected_arg = vdef.fields.get(i).map(|&f| {
                            let sub = if resolved_args.is_empty() {
                                f
                            } else {
                                substitute_ty(
                                    &mut self.pkg.types,
                                    f,
                                    &resolved_args,
                                    &self.pkg.impls,
                                )
                            };
                            self.resolve_ty(sub)
                        });
                        let actual = self.check_expr(arg_id, expected_arg);
                        if let Some(exp) = expected_arg
                            && let Err((exp, got)) = self.check_assignable(arg_id, exp, actual)
                        {
                            let arg_span = self.pkg.ast.expr_span(arg_id);
                            let exp_s = self.pkg.ty_name(exp);
                            let got_s = self.pkg.ty_name(got);
                            self.pkg.diagnostics.push(
                                Diagnostic::error(format!(
                                    "mismatched variant argument type: expected `{exp_s}`, found `{got_s}`"
                                ))
                                .with_code("E0206")
                                .with_label(arg_span, format!("expected `{exp_s}`, found `{got_s}`")),
                            );
                        }
                    }
                    self.pkg.expr_enum_inits[call_id.index()] = Some(EnumInitInfo {
                        variant_idx: vidx as u32,
                    });
                    return self.resolve_ty(enum_ty);
                }
            }

            let Some(&fid) = self.pkg.inherent_methods.get(&(owner, method)) else {
                let ts = self.pkg.interner.resolve(self.pkg.owner_name(owner));
                let ms = self.pkg.interner.resolve(method);
                self.pkg.diagnostics.push(
                    Diagnostic::error(format!(
                        "no associated function or variant `{ms}` on `{ts}`"
                    ))
                    .with_code("E0233")
                    .with_label(method_span, "not found on this type"),
                );
                for a in arg_ids {
                    self.check_expr(a, None);
                }
                return TyId::ERROR;
            };
            self.pkg
                .check_exported(self.cur_pkg(), owner_pkg, method, method_span, "method");
            let target = self.pkg.functions[fid.index()].clone();
            if !matches!(target.receiver, ReceiverKind::None) {
                let ms = self.pkg.interner.resolve(method);
                self.pkg.diagnostics.push(
                    Diagnostic::error(format!(
                        "method `{ms}` requires a receiver and cannot be called statically"
                    ))
                    .with_code("E0234")
                    .with_label(method_span, "requires a value or pointer receiver"),
                );
            }
            let impl_tparams = &target.type_params[..target.impl_type_param_count];
            let ts = self
                .pkg
                .interner
                .resolve(self.pkg.owner_name(owner))
                .to_owned();
            let mut call_type_args = self.resolve_explicit_or_inferred_type_args(
                impl_tparams,
                explicit_args,
                call_span,
                &format!("type `{ts}`"),
            );
            for tp in &target.type_params[target.impl_type_param_count..] {
                let tv = self.fresh_type_var(call_span);
                for &b in &tp.bounds {
                    self.pending_bounds.push(PendingBoundCheck {
                        ty: tv,
                        interface: b,
                        span: call_span,
                    });
                }
                call_type_args.push(tv);
            }
            self.pkg.expr_method_calls[call_id.index()] = Some(MethodCallInfo {
                dispatch: MethodDispatch::Direct(fid),
                receiver_mode: ReceiverMode::Static,
            });
            self.pkg.expr_call_type_args[call_id.index()] = call_type_args.clone();
            return self.check_call_args_instantiated(
                call_id,
                &target,
                &call_type_args,
                arg_ids,
                expected,
            );
        }

        // 2. Instance method call.
        let recv_ty = self.check_expr(receiver, None);
        let recv_ty = self.resolve_ty(recv_ty);
        if recv_ty == TyId::ERROR {
            for a in arg_ids {
                self.check_expr(a, None);
            }
            return TyId::ERROR;
        }

        let (base_ty, recv_is_ptr) = match *self.pkg.types.kind(recv_ty) {
            TyKind::Ptr(inner) => (self.resolve_ty(inner), true),
            _ => (recv_ty, false),
        };

        // 2a. Dynamic dispatch on an interface value (`s Shape`).
        if let TyKind::Interface(iid) = *self.pkg.types.kind(base_ty) {
            let iface = self.pkg.interfaces[iid.index()].clone();
            let Some((m_idx, im)) = iface
                .methods
                .iter()
                .enumerate()
                .find(|(_, m)| m.name == method)
            else {
                let is_s = self.pkg.interner.resolve(iface.name);
                let ms = self.pkg.interner.resolve(method);
                self.pkg.diagnostics.push(
                    Diagnostic::error(format!("interface `{is_s}` has no method `{ms}`"))
                        .with_code("E0233")
                        .with_label(method_span, "method not found on interface"),
                );
                for a in arg_ids {
                    self.check_expr(a, None);
                }
                return TyId::ERROR;
            };
            self.pkg
                .check_exported(self.cur_pkg(), iface.pkg, method, method_span, "method");
            let receiver_mode = if recv_is_ptr {
                ReceiverMode::AutoDeref
            } else {
                ReceiverMode::PassDirect
            };
            self.pkg.expr_method_calls[call_id.index()] = Some(MethodCallInfo {
                dispatch: MethodDispatch::Dynamic {
                    interface: iid,
                    method_idx: m_idx as u32,
                },
                receiver_mode,
            });
            return self.check_raw_call_args(
                call_id,
                im.name,
                im.name_span,
                &im.params,
                im.return_ty,
                arg_ids,
            );
        }

        // 2b. Static interface-bound dispatch on a generic type parameter (`[T Ord]`).
        if let TyKind::Param(pidx, _) = *self.pkg.types.kind(base_ty)
            && let Some(tp) = self.func.type_params.iter().find(|p| p.index == pidx)
        {
            let mut found: Vec<(InterfaceId, usize)> = Vec::new();
            for &iid in &tp.bounds {
                if let Some((m_idx, _)) = self.pkg.interfaces[iid.index()]
                    .methods
                    .iter()
                    .enumerate()
                    .find(|(_, m)| m.name == method)
                {
                    found.push((iid, m_idx));
                }
            }
            if found.len() == 1 {
                let (iid, m_idx) = found[0];
                let iface_pkg = self.pkg.interfaces[iid.index()].pkg;
                self.pkg
                    .check_exported(self.cur_pkg(), iface_pkg, method, method_span, "method");
                let im = self.pkg.interfaces[iid.index()].methods[m_idx].clone();
                let receiver_mode = self.compute_receiver_mode(
                    receiver,
                    method,
                    method_span,
                    im.receiver,
                    recv_is_ptr,
                    base_ty,
                );
                let empty_assoc = HashMap::new();
                let sub_params: Vec<(Symbol, TyId, Span)> = im
                    .params
                    .iter()
                    .map(|&(pn, pty, ps)| {
                        let sub = substitute_self_and_assoc(
                            &mut self.pkg.types,
                            pty,
                            base_ty,
                            iid,
                            &empty_assoc,
                        );
                        (pn, sub, ps)
                    })
                    .collect();
                let sub_ret = substitute_self_and_assoc(
                    &mut self.pkg.types,
                    im.return_ty,
                    base_ty,
                    iid,
                    &empty_assoc,
                );
                self.pkg.expr_method_calls[call_id.index()] = Some(MethodCallInfo {
                    dispatch: MethodDispatch::InterfaceBound {
                        param_ty: base_ty,
                        interface: iid,
                        method_idx: m_idx as u32,
                    },
                    receiver_mode,
                });
                return self.check_raw_call_args(
                    call_id,
                    im.name,
                    im.name_span,
                    &sub_params,
                    sub_ret,
                    arg_ids,
                );
            }
            let ts = self.pkg.ty_name(base_ty);
            let ms = self.pkg.interner.resolve(method);
            if found.is_empty() {
                self.pkg.diagnostics.push(
                    Diagnostic::error(format!(
                        "no method named `{ms}` found for type parameter `{ts}`"
                    ))
                    .with_code("E0233")
                    .with_label(
                        method_span,
                        format!("add an interface bound to `{ts}` providing `{ms}`"),
                    ),
                );
            } else {
                self.pkg.diagnostics.push(
                    Diagnostic::error(format!("ambiguous method `{ms}` on type parameter `{ts}`"))
                        .with_code("E0258")
                        .with_label(method_span, "multiple interface bounds define this method"),
                );
            }
            for a in arg_ids {
                self.check_expr(a, None);
            }
            return TyId::ERROR;
        }

        // 2c. Inherent method on a struct or enum.
        let owner_opt = match *self.pkg.types.kind(base_ty) {
            TyKind::Struct(sid, _) => Some(OwnerType::Struct(sid)),
            TyKind::Enum(eid, _) => Some(OwnerType::Enum(eid)),
            _ => None,
        };
        if let Some(owner) = owner_opt
            && let Some(&fid) = self.pkg.inherent_methods.get(&(owner, method))
        {
            let owner_pkg = self.pkg.owner_pkg(owner);
            self.pkg
                .check_exported(self.cur_pkg(), owner_pkg, method, method_span, "method");
            let target = self.pkg.functions[fid.index()].clone();
            let receiver_mode = self.compute_receiver_mode(
                receiver,
                method,
                method_span,
                target.receiver,
                recv_is_ptr,
                base_ty,
            );
            let mut call_type_args = if let Some(owner_ty) = target.owner_ty
                && target.impl_type_param_count > 0
            {
                match_impl_target(
                    &self.pkg.types,
                    owner_ty,
                    base_ty,
                    target.impl_type_param_count,
                )
                .unwrap_or_else(|| vec![TyId::ERROR; target.impl_type_param_count])
            } else {
                Vec::new()
            };
            for tp in &target.type_params[target.impl_type_param_count..] {
                let tv = self.fresh_type_var(call_span);
                for &b in &tp.bounds {
                    self.pending_bounds.push(PendingBoundCheck {
                        ty: tv,
                        interface: b,
                        span: call_span,
                    });
                }
                call_type_args.push(tv);
            }
            for (tp, &arg_ty) in target
                .type_params
                .iter()
                .take(target.impl_type_param_count)
                .zip(&call_type_args)
            {
                for &b in &tp.bounds {
                    self.pending_bounds.push(PendingBoundCheck {
                        ty: arg_ty,
                        interface: b,
                        span: call_span,
                    });
                }
            }
            self.pkg.expr_method_calls[call_id.index()] = Some(MethodCallInfo {
                dispatch: MethodDispatch::Direct(fid),
                receiver_mode,
            });
            self.pkg.expr_call_type_args[call_id.index()] = call_type_args.clone();
            return self.check_call_args_instantiated(
                call_id,
                &target,
                &call_type_args,
                arg_ids,
                expected,
            );
        }

        // 2d. Interface impl method on any concrete/generic type.
        let mut iface_candidates: Vec<(mink_types::ImplId, usize, Vec<TyId>)> = Vec::new();
        for imp in &self.pkg.impls {
            let iface = &self.pkg.interfaces[imp.interface.index()];
            let Some((m_idx, _)) = iface
                .methods
                .iter()
                .enumerate()
                .find(|(_, m)| m.name == method)
            else {
                continue;
            };
            if let Some(ImplMatch::Impl { impl_id, type_args }) =
                self.pkg
                    .find_interface_impl(base_ty, imp.interface, &self.func.type_params)
                && impl_id == imp.id
            {
                iface_candidates.push((impl_id, m_idx, type_args));
            }
        }

        if iface_candidates.len() == 1 {
            let (imp_id, m_idx, matched_impl_args) = iface_candidates.pop().unwrap();
            let imp = self.pkg.impls[imp_id.index()].clone();
            let iface_pkg = self.pkg.interfaces[imp.interface.index()].pkg;
            self.pkg
                .check_exported(self.cur_pkg(), iface_pkg, method, method_span, "method");
            let fid = imp.method_funcs[m_idx];
            let is_default = imp.method_is_default[m_idx];
            let target = self.pkg.functions[fid.index()].clone();
            let receiver_mode = self.compute_receiver_mode(
                receiver,
                method,
                method_span,
                target.receiver,
                recv_is_ptr,
                base_ty,
            );
            let call_type_args = if is_default {
                vec![base_ty]
            } else {
                matched_impl_args
            };
            self.pkg.expr_method_calls[call_id.index()] = Some(MethodCallInfo {
                dispatch: MethodDispatch::Direct(fid),
                receiver_mode,
            });
            self.pkg.expr_call_type_args[call_id.index()] = call_type_args.clone();
            return self.check_call_args_instantiated(
                call_id,
                &target,
                &call_type_args,
                arg_ids,
                expected,
            );
        }

        let ts = self.pkg.ty_name(base_ty);
        let ms = self.pkg.interner.resolve(method);
        if iface_candidates.len() > 1 {
            self.pkg.diagnostics.push(
                Diagnostic::error(format!("ambiguous method `{ms}` on type `{ts}`"))
                    .with_code("E0258")
                    .with_label(method_span, "defined by multiple implemented interfaces"),
            );
        } else {
            self.pkg.diagnostics.push(
                Diagnostic::error(format!("no method named `{ms}` found for type `{ts}`"))
                    .with_code("E0233")
                    .with_label(method_span, "method not found"),
            );
        }
        for a in arg_ids {
            self.check_expr(a, None);
        }
        TyId::ERROR
    }

    fn compute_receiver_mode(
        &mut self,
        receiver: ExprId,
        method: Symbol,
        method_span: Span,
        target_receiver: ReceiverKind,
        recv_is_ptr: bool,
        base_ty: TyId,
    ) -> ReceiverMode {
        match (target_receiver, recv_is_ptr) {
            (ReceiverKind::None, _) => {
                let ms = self.pkg.interner.resolve(method);
                let ts = self.pkg.ty_name(base_ty);
                self.pkg.diagnostics.push(
                    Diagnostic::error(format!(
                        "`{ts}.{ms}` is an associated function, not a method"
                    ))
                    .with_code("E0234")
                    .with_label(method_span, "has no `self` receiver")
                    .with_help(format!("call it as `{ts}.{ms}(...)`")),
                );
                ReceiverMode::Static
            }
            (ReceiverKind::Value(_), false) | (ReceiverKind::Ptr(_), true) => {
                ReceiverMode::PassDirect
            }
            (ReceiverKind::Value(_), true) => ReceiverMode::AutoDeref,
            (ReceiverKind::Ptr(_), false) => {
                if !self.is_addressable(receiver) {
                    let span = self.pkg.ast.expr_span(receiver);
                    let ms = self.pkg.interner.resolve(method);
                    self.pkg.diagnostics.push(
                        Diagnostic::error(format!(
                            "cannot call pointer-receiver method `{ms}` on non-addressable value"
                        ))
                        .with_code("E0235")
                        .with_label(span, "value is not addressable")
                        .with_help("bind the value to a local variable first"),
                    );
                }
                ReceiverMode::AutoAddrOf
            }
        }
    }

    fn check_unary(&mut self, op: UnaryOp, operand: ExprId, expected: Option<TyId>) -> TyId {
        match op {
            UnaryOp::Neg => {
                let inner = self.check_expr(operand, expected);
                let inner = self.resolve_ty(inner);
                if inner != TyId::ERROR
                    && !self.pkg.types.is_signed_int(inner)
                    && !self.pkg.types.is_float(inner)
                {
                    let span = self.pkg.ast.expr_span(operand);
                    let s = self.pkg.ty_name(inner);
                    self.pkg.diagnostics.push(
                        Diagnostic::error(format!("cannot apply unary `-` to type `{s}`"))
                            .with_code("E0212")
                            .with_label(span, "expected a signed integer or floating-point number"),
                    );
                    TyId::ERROR
                } else {
                    inner
                }
            }
            UnaryOp::Not => {
                let inner = self.check_expr(operand, Some(TyId::BOOL));
                if let Err((exp, got)) = self.unify(TyId::BOOL, inner) {
                    let span = self.pkg.ast.expr_span(operand);
                    let exp_s = self.pkg.ty_name(exp);
                    let got_s = self.pkg.ty_name(got);
                    self.pkg.diagnostics.push(
                        Diagnostic::error(format!("cannot apply unary `!` to type `{got_s}`"))
                            .with_code("E0212")
                            .with_label(span, format!("expected `{exp_s}`, found `{got_s}`")),
                    );
                    TyId::ERROR
                } else {
                    TyId::BOOL
                }
            }
            UnaryOp::BitNot => {
                let inner = self.check_expr(operand, expected);
                let inner = self.resolve_ty(inner);
                if inner != TyId::ERROR && !self.pkg.types.is_integer(inner) {
                    let span = self.pkg.ast.expr_span(operand);
                    let s = self.pkg.ty_name(inner);
                    self.pkg.diagnostics.push(
                        Diagnostic::error(format!("cannot apply unary `^` to type `{s}`"))
                            .with_code("E0212")
                            .with_label(span, "expected an integer operand"),
                    );
                    TyId::ERROR
                } else {
                    inner
                }
            }
            UnaryOp::AddrOf => {
                let expected_inner = expected.and_then(|e| self.pkg.types.pointee(e));
                let inner = self.check_expr(operand, expected_inner);
                if inner == TyId::ERROR {
                    return TyId::ERROR;
                }
                if !self.is_addressable(operand) {
                    let span = self.pkg.ast.expr_span(operand);
                    self.pkg.diagnostics.push(
                        Diagnostic::error("cannot take address of non-addressable expression")
                            .with_code("E0236")
                            .with_label(span, "expected a variable, field, or dereference"),
                    );
                    return TyId::ERROR;
                }
                self.pkg.types.ptr(inner)
            }
            UnaryOp::Deref => {
                let inner = self.check_expr(operand, None);
                let inner = self.resolve_ty(inner);
                if inner == TyId::ERROR {
                    return TyId::ERROR;
                }
                if let Some(pointee) = self.pkg.types.pointee(inner) {
                    pointee
                } else {
                    let span = self.pkg.ast.expr_span(operand);
                    let s = self.pkg.ty_name(inner);
                    self.pkg.diagnostics.push(
                        Diagnostic::error(format!("cannot dereference non-pointer type `{s}`"))
                            .with_code("E0237")
                            .with_label(span, "expected a pointer `*T`"),
                    );
                    TyId::ERROR
                }
            }
        }
    }

    fn check_binary(
        &mut self,
        expr_id: ExprId,
        op: BinaryOp,
        lhs: ExprId,
        rhs: ExprId,
        expected: Option<TyId>,
    ) -> TyId {
        let span = self.pkg.ast.expr_span(expr_id);
        match op {
            BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul | BinaryOp::Div | BinaryOp::Mod => {
                let lt = self.check_expr(lhs, expected);
                let l_res = self.resolve_ty(lt);
                let rt = self.check_expr(rhs, Some(l_res));
                match self.unify(lt, rt) {
                    Ok(unified) => {
                        let unified = self.resolve_ty(unified);
                        if op == BinaryOp::Add && unified == TyId::STRING {
                            return TyId::STRING;
                        }
                        let valid = if op == BinaryOp::Mod {
                            self.pkg.types.is_integer(unified)
                        } else {
                            self.pkg.types.is_numeric(unified)
                        };
                        if unified != TyId::ERROR && !valid {
                            let s = self.pkg.ty_name(unified);
                            let hint = if op == BinaryOp::Mod {
                                "expected integer operands"
                            } else {
                                "expected numeric operands"
                            };
                            self.pkg.diagnostics.push(
                                Diagnostic::error(format!(
                                    "cannot apply `{}` to `{s}`",
                                    op.as_str()
                                ))
                                .with_code("E0213")
                                .with_label(span, hint),
                            );
                            TyId::ERROR
                        } else {
                            unified
                        }
                    }
                    Err((a, b)) => {
                        let as_s = self.pkg.ty_name(a);
                        let bs_s = self.pkg.ty_name(b);
                        self.pkg.diagnostics.push(
                            Diagnostic::error(format!(
                                "cannot apply `{}` to `{as_s}` and `{bs_s}`",
                                op.as_str()
                            ))
                            .with_code("E0213")
                            .with_label(self.pkg.ast.expr_span(lhs), format!("has type `{as_s}`"))
                            .with_secondary_label(
                                self.pkg.ast.expr_span(rhs),
                                format!("has type `{bs_s}`"),
                            ),
                        );
                        TyId::ERROR
                    }
                }
            }
            BinaryOp::BitAnd | BinaryOp::BitOr | BinaryOp::BitXor => {
                let lt = self.check_expr(lhs, expected);
                let l_res = self.resolve_ty(lt);
                let rt = self.check_expr(rhs, Some(l_res));
                match self.unify(lt, rt) {
                    Ok(unified) => {
                        let unified = self.resolve_ty(unified);
                        if unified != TyId::ERROR && !self.pkg.types.is_integer(unified) {
                            let s = self.pkg.ty_name(unified);
                            self.pkg.diagnostics.push(
                                Diagnostic::error(format!(
                                    "cannot apply bitwise `{}` to `{s}`",
                                    op.as_str()
                                ))
                                .with_code("E0213")
                                .with_label(span, "expected integer operands"),
                            );
                            TyId::ERROR
                        } else {
                            unified
                        }
                    }
                    Err((a, b)) => {
                        let as_s = self.pkg.ty_name(a);
                        let bs_s = self.pkg.ty_name(b);
                        self.pkg.diagnostics.push(
                            Diagnostic::error(format!(
                                "cannot apply `{}` to `{as_s}` and `{bs_s}`",
                                op.as_str()
                            ))
                            .with_code("E0213")
                            .with_label(self.pkg.ast.expr_span(lhs), format!("has type `{as_s}`"))
                            .with_secondary_label(
                                self.pkg.ast.expr_span(rhs),
                                format!("has type `{bs_s}`"),
                            ),
                        );
                        TyId::ERROR
                    }
                }
            }
            BinaryOp::Shl | BinaryOp::Shr => {
                let lt = self.check_expr(lhs, expected);
                let l_res = self.resolve_ty(lt);
                let rt = self.check_expr(rhs, None);
                let r_res = self.resolve_ty(rt);
                if l_res != TyId::ERROR && !self.pkg.types.is_integer(l_res) {
                    let s = self.pkg.ty_name(l_res);
                    self.pkg.diagnostics.push(
                        Diagnostic::error(format!("cannot shift non-integer type `{s}`"))
                            .with_code("E0213")
                            .with_label(self.pkg.ast.expr_span(lhs), "expected an integer"),
                    );
                    return TyId::ERROR;
                }
                if r_res != TyId::ERROR && !self.pkg.types.is_integer(r_res) {
                    let s = self.pkg.ty_name(r_res);
                    self.pkg.diagnostics.push(
                        Diagnostic::error(format!("shift count must be an integer, found `{s}`"))
                            .with_code("E0213")
                            .with_label(self.pkg.ast.expr_span(rhs), "expected an integer"),
                    );
                    return TyId::ERROR;
                }
                l_res
            }
            BinaryOp::Lt | BinaryOp::LtEq | BinaryOp::Gt | BinaryOp::GtEq => {
                let lt = self.check_expr(lhs, None);
                let l_res = self.resolve_ty(lt);
                let rt = self.check_expr(rhs, Some(l_res));
                match self.unify(lt, rt) {
                    Ok(unified) => {
                        let unified = self.resolve_ty(unified);
                        if unified != TyId::ERROR && !self.pkg.types.is_numeric(unified) {
                            let s = self.pkg.ty_name(unified);
                            self.pkg.diagnostics.push(
                                Diagnostic::error(format!(
                                    "cannot compare `{s}` with `{}`",
                                    op.as_str()
                                ))
                                .with_code("E0213")
                                .with_label(span, "expected ordered numeric operands"),
                            );
                        }
                    }
                    Err((a, b)) => {
                        let as_s = self.pkg.ty_name(a);
                        let bs_s = self.pkg.ty_name(b);
                        self.pkg.diagnostics.push(
                            Diagnostic::error(format!(
                                "cannot compare `{as_s}` and `{bs_s}` with `{}`",
                                op.as_str()
                            ))
                            .with_code("E0213")
                            .with_label(self.pkg.ast.expr_span(lhs), format!("has type `{as_s}`"))
                            .with_secondary_label(
                                self.pkg.ast.expr_span(rhs),
                                format!("has type `{bs_s}`"),
                            ),
                        );
                    }
                }
                TyId::BOOL
            }
            BinaryOp::Eq | BinaryOp::NotEq => {
                let lt = self.check_expr(lhs, None);
                let l_res = self.resolve_ty(lt);
                let rt = self.check_expr(rhs, Some(l_res));
                if let Err((a, b)) = self.unify(lt, rt) {
                    let as_s = self.pkg.ty_name(a);
                    let bs_s = self.pkg.ty_name(b);
                    self.pkg.diagnostics.push(
                        Diagnostic::error(format!(
                            "cannot compare `{as_s}` and `{bs_s}` with `{}`",
                            op.as_str()
                        ))
                        .with_code("E0213")
                        .with_label(self.pkg.ast.expr_span(lhs), format!("has type `{as_s}`"))
                        .with_secondary_label(
                            self.pkg.ast.expr_span(rhs),
                            format!("has type `{bs_s}`"),
                        ),
                    );
                }
                TyId::BOOL
            }
            BinaryOp::And | BinaryOp::Or => {
                let lt = self.check_expr(lhs, Some(TyId::BOOL));
                if let Err((exp, got)) = self.unify(TyId::BOOL, lt) {
                    let exp_s = self.pkg.ty_name(exp);
                    let got_s = self.pkg.ty_name(got);
                    self.pkg.diagnostics.push(
                        Diagnostic::error(format!(
                            "logical `{}` requires `bool`, found `{got_s}`",
                            op.as_str()
                        ))
                        .with_code("E0213")
                        .with_label(
                            self.pkg.ast.expr_span(lhs),
                            format!("expected `{exp_s}`, found `{got_s}`"),
                        ),
                    );
                }
                let rt = self.check_expr(rhs, Some(TyId::BOOL));
                if let Err((exp, got)) = self.unify(TyId::BOOL, rt) {
                    let exp_s = self.pkg.ty_name(exp);
                    let got_s = self.pkg.ty_name(got);
                    self.pkg.diagnostics.push(
                        Diagnostic::error(format!(
                            "logical `{}` requires `bool`, found `{got_s}`",
                            op.as_str()
                        ))
                        .with_code("E0213")
                        .with_label(
                            self.pkg.ast.expr_span(rhs),
                            format!("expected `{exp_s}`, found `{got_s}`"),
                        ),
                    );
                }
                TyId::BOOL
            }
        }
    }

    fn check_call(
        &mut self,
        call_id: ExprId,
        callee: ExprId,
        args: IdxRange<ExprId>,
        expected: Option<TyId>,
    ) -> TyId {
        let arg_ids: Vec<ExprId> = self.pkg.ast.expr_slice(args).to_vec();
        let callee_span = self.pkg.ast.expr_span(callee);
        let call_span = self.pkg.ast.expr_span(call_id);
        let pkg = self.cur_pkg();

        // Universe prelude constructors & builtins (`Some`, `Ok`, `Err`, `len`, `cap`, `append`, `delete`).
        if let ExprKind::Ident(sym) = self.pkg.ast.expr_kind(callee)
            && self
                .lookup_local(sym, self.pkg.ast.expr_context(callee))
                .is_none()
            && !self.pkg.func_by_name.contains_key(&(pkg, sym))
        {
            let name = self.pkg.interner.resolve(sym);
            match name {
                "Some" => {
                    if arg_ids.len() != 1 {
                        self.pkg.diagnostics.push(
                            Diagnostic::error(format!(
                                "`Some` expects 1 argument, found {}",
                                arg_ids.len()
                            ))
                            .with_code("E0243")
                            .with_label(call_span, "expected 1 argument"),
                        );
                        for a in arg_ids {
                            self.check_expr(a, None);
                        }
                        return TyId::ERROR;
                    }
                    let exp_inner = expected.and_then(|e| {
                        let resolved = self.resolve_ty(e);
                        match *self.pkg.types.kind(resolved) {
                            TyKind::Option(t) => Some(t),
                            _ => None,
                        }
                    });
                    let actual_inner = self.check_expr(arg_ids[0], exp_inner);
                    let inner = if let Some(exp) = exp_inner {
                        self.check_assignable(arg_ids[0], exp, actual_inner)
                            .unwrap_or(actual_inner)
                    } else {
                        actual_inner
                    };
                    self.pkg.expr_enum_inits[call_id.index()] =
                        Some(EnumInitInfo { variant_idx: 1 });
                    return self.pkg.types.option_ty(inner);
                }
                "Ok" => {
                    if arg_ids.len() != 1 {
                        self.pkg.diagnostics.push(
                            Diagnostic::error(format!(
                                "`Ok` expects 1 argument, found {}",
                                arg_ids.len()
                            ))
                            .with_code("E0243")
                            .with_label(call_span, "expected 1 argument"),
                        );
                        for a in arg_ids {
                            self.check_expr(a, None);
                        }
                        return TyId::ERROR;
                    }
                    let (exp_ok, exp_err) = match expected.map(|e| self.resolve_ty(e)) {
                        Some(exp) => match *self.pkg.types.kind(exp) {
                            TyKind::Result(o, e) => (Some(o), Some(e)),
                            _ => (None, None),
                        },
                        None => (None, None),
                    };
                    let actual_ok = self.check_expr(arg_ids[0], exp_ok);
                    let ok = if let Some(exp) = exp_ok {
                        self.check_assignable(arg_ids[0], exp, actual_ok)
                            .unwrap_or(actual_ok)
                    } else {
                        actual_ok
                    };
                    let err = exp_err.unwrap_or_else(|| self.fresh_type_var(call_span));
                    self.pkg.expr_enum_inits[call_id.index()] =
                        Some(EnumInitInfo { variant_idx: 0 });
                    return self.pkg.types.result_ty(ok, err);
                }
                "Err" => {
                    if arg_ids.len() != 1 {
                        self.pkg.diagnostics.push(
                            Diagnostic::error(format!(
                                "`Err` expects 1 argument, found {}",
                                arg_ids.len()
                            ))
                            .with_code("E0243")
                            .with_label(call_span, "expected 1 argument"),
                        );
                        for a in arg_ids {
                            self.check_expr(a, None);
                        }
                        return TyId::ERROR;
                    }
                    let (exp_ok, exp_err) = match expected.map(|e| self.resolve_ty(e)) {
                        Some(exp) => match *self.pkg.types.kind(exp) {
                            TyKind::Result(o, e) => (Some(o), Some(e)),
                            _ => (None, None),
                        },
                        None => (None, None),
                    };
                    let actual_err = self.check_expr(arg_ids[0], exp_err);
                    let err = if let Some(exp) = exp_err {
                        self.check_assignable(arg_ids[0], exp, actual_err)
                            .unwrap_or(actual_err)
                    } else {
                        actual_err
                    };
                    let ok = exp_ok.unwrap_or_else(|| self.fresh_type_var(call_span));
                    self.pkg.expr_enum_inits[call_id.index()] =
                        Some(EnumInitInfo { variant_idx: 1 });
                    return self.pkg.types.result_ty(ok, err);
                }
                "len" => {
                    if arg_ids.len() != 1 {
                        self.pkg.diagnostics.push(
                            Diagnostic::error(format!(
                                "`len` expects 1 argument, found {}",
                                arg_ids.len()
                            ))
                            .with_code("E0215")
                            .with_label(call_span, "expected 1 argument"),
                        );
                        for a in arg_ids {
                            self.check_expr(a, None);
                        }
                        return TyId::ERROR;
                    }
                    let arg_ty = self.check_expr(arg_ids[0], None);
                    let arg_ty = self.resolve_ty(arg_ty);
                    if arg_ty != TyId::ERROR
                        && !matches!(
                            self.pkg.types.kind(arg_ty),
                            TyKind::Slice(_) | TyKind::String | TyKind::Map(_, _) | TyKind::Chan(_)
                        )
                    {
                        let s = self.pkg.ty_name(arg_ty);
                        self.pkg.diagnostics.push(
                            Diagnostic::error(format!("invalid argument type `{s}` for `len`"))
                                .with_code("E0263")
                                .with_label(
                                    self.pkg.ast.expr_span(arg_ids[0]),
                                    "expected a slice, `string`, map, or channel",
                                ),
                        );
                    }
                    self.pkg.expr_builtins[call_id.index()] = Some(BuiltinCall::Len);
                    return TyId::INT;
                }
                "cap" => {
                    if arg_ids.len() != 1 {
                        self.pkg.diagnostics.push(
                            Diagnostic::error(format!(
                                "`cap` expects 1 argument, found {}",
                                arg_ids.len()
                            ))
                            .with_code("E0215")
                            .with_label(call_span, "expected 1 argument"),
                        );
                        for a in arg_ids {
                            self.check_expr(a, None);
                        }
                        return TyId::ERROR;
                    }
                    let arg_ty = self.check_expr(arg_ids[0], None);
                    let arg_ty = self.resolve_ty(arg_ty);
                    if arg_ty != TyId::ERROR
                        && !matches!(self.pkg.types.kind(arg_ty), TyKind::Slice(_) | TyKind::Chan(_))
                    {
                        let s = self.pkg.ty_name(arg_ty);
                        self.pkg.diagnostics.push(
                            Diagnostic::error(format!("invalid argument type `{s}` for `cap`"))
                                .with_code("E0263")
                                .with_label(
                                    self.pkg.ast.expr_span(arg_ids[0]),
                                    "expected a slice `[]T` or channel `chan T`",
                                ),
                        );
                    }
                    self.pkg.expr_builtins[call_id.index()] = Some(BuiltinCall::Cap);
                    return TyId::INT;
                }
                "close" => {
                    if arg_ids.len() != 1 {
                        self.pkg.diagnostics.push(
                            Diagnostic::error(format!(
                                "`close` expects 1 argument, found {}",
                                arg_ids.len()
                            ))
                            .with_code("E0215")
                            .with_label(call_span, "expected `close(ch)`"),
                        );
                        for a in arg_ids {
                            self.check_expr(a, None);
                        }
                        return TyId::ERROR;
                    }
                    let arg_ty = self.check_expr(arg_ids[0], None);
                    let arg_ty = self.resolve_ty(arg_ty);
                    if arg_ty != TyId::ERROR
                        && !matches!(self.pkg.types.kind(arg_ty), TyKind::Chan(_))
                    {
                        let s = self.pkg.ty_name(arg_ty);
                        self.pkg.diagnostics.push(
                            Diagnostic::error(format!(
                                "cannot `close` non-channel type `{s}`"
                            ))
                            .with_code("E0282")
                            .with_label(
                                self.pkg.ast.expr_span(arg_ids[0]),
                                "expected a channel `chan T`",
                            ),
                        );
                    }
                    self.pkg.expr_builtins[call_id.index()] = Some(BuiltinCall::Close);
                    return TyId::UNIT;
                }
                "gc" => {
                    if !arg_ids.is_empty() {
                        self.pkg.diagnostics.push(
                            Diagnostic::error(format!(
                                "`gc` expects 0 arguments, found {}",
                                arg_ids.len()
                            ))
                            .with_code("E0285")
                            .with_label(call_span, "expected `gc()`"),
                        );
                        for a in arg_ids {
                            self.check_expr(a, None);
                        }
                        return TyId::ERROR;
                    }
                    self.pkg.expr_builtins[call_id.index()] = Some(BuiltinCall::Gc);
                    return TyId::UNIT;
                }
                "panic" => {
                    if arg_ids.len() != 1 {
                        self.pkg.diagnostics.push(
                            Diagnostic::error(format!(
                                "`panic` expects 1 argument, found {}",
                                arg_ids.len()
                            ))
                            .with_code("E0286")
                            .with_label(call_span, "expected `panic(msg)`"),
                        );
                        for a in arg_ids {
                            self.check_expr(a, None);
                        }
                        return TyId::ERROR;
                    }
                    let msg_ty = self.check_expr(arg_ids[0], Some(TyId::STRING));
                    if let Err((exp, got)) = self.unify(TyId::STRING, msg_ty) {
                        let exp_s = self.pkg.ty_name(exp);
                        let got_s = self.pkg.ty_name(got);
                        self.pkg.diagnostics.push(
                            Diagnostic::error(format!(
                                "`panic` message must be `{exp_s}`, found `{got_s}`"
                            ))
                            .with_code("E0286")
                            .with_label(
                                self.pkg.ast.expr_span(arg_ids[0]),
                                format!("expected `{exp_s}`, found `{got_s}`"),
                            ),
                        );
                    }
                    self.pkg.expr_builtins[call_id.index()] = Some(BuiltinCall::Panic);
                    return TyId::UNIT;
                }
                "recover" => {
                    if !arg_ids.is_empty() {
                        self.pkg.diagnostics.push(
                            Diagnostic::error(format!(
                                "`recover` expects 0 arguments, found {}",
                                arg_ids.len()
                            ))
                            .with_code("E0287")
                            .with_label(call_span, "expected `recover()`"),
                        );
                        for a in arg_ids {
                            self.check_expr(a, None);
                        }
                        return TyId::ERROR;
                    }
                    self.pkg.expr_builtins[call_id.index()] = Some(BuiltinCall::Recover);
                    return self.pkg.types.option_ty(TyId::STRING);
                }
                "append" => {
                    if arg_ids.len() < 2 {
                        self.pkg.diagnostics.push(
                            Diagnostic::error(format!(
                                "`append` expects at least 2 arguments, found {}",
                                arg_ids.len()
                            ))
                            .with_code("E0215")
                            .with_label(call_span, "expected `append(slice, elem, ...)`"),
                        );
                        for a in arg_ids {
                            self.check_expr(a, None);
                        }
                        return TyId::ERROR;
                    }
                    let slice_ty = self.check_expr(arg_ids[0], expected);
                    let slice_ty = self.resolve_ty(slice_ty);
                    let elem_ty = match *self.pkg.types.kind(slice_ty) {
                        TyKind::Slice(e) => e,
                        TyKind::Error => TyId::ERROR,
                        _ => {
                            let s = self.pkg.ty_name(slice_ty);
                            self.pkg.diagnostics.push(
                                Diagnostic::error(format!(
                                    "first argument to `append` must be a slice, found `{s}`"
                                ))
                                .with_code("E0263")
                                .with_label(
                                    self.pkg.ast.expr_span(arg_ids[0]),
                                    "expected a slice `[]T`",
                                ),
                            );
                            TyId::ERROR
                        }
                    };
                    for &elem_expr in &arg_ids[1..] {
                        let actual = self.check_expr(elem_expr, Some(elem_ty));
                        if let Err((exp, got)) = self.check_assignable(elem_expr, elem_ty, actual) {
                            let espan = self.pkg.ast.expr_span(elem_expr);
                            let exp_s = self.pkg.ty_name(exp);
                            let got_s = self.pkg.ty_name(got);
                            self.pkg.diagnostics.push(
                                Diagnostic::error(format!(
                                    "mismatched element type for `append`: expected `{exp_s}`, found `{got_s}`"
                                ))
                                .with_code("E0206")
                                .with_label(espan, format!("expected `{exp_s}`, found `{got_s}`")),
                            );
                        }
                    }
                    self.pkg.expr_builtins[call_id.index()] = Some(BuiltinCall::Append);
                    return slice_ty;
                }
                "delete" => {
                    if arg_ids.len() != 2 {
                        self.pkg.diagnostics.push(
                            Diagnostic::error(format!(
                                "`delete` expects 2 arguments, found {}",
                                arg_ids.len()
                            ))
                            .with_code("E0215")
                            .with_label(call_span, "expected `delete(map, key)`"),
                        );
                        for a in arg_ids {
                            self.check_expr(a, None);
                        }
                        return TyId::ERROR;
                    }
                    let map_ty = self.check_expr(arg_ids[0], None);
                    let map_ty = self.resolve_ty(map_ty);
                    let key_ty = match *self.pkg.types.kind(map_ty) {
                        TyKind::Map(k, _) => k,
                        TyKind::Error => TyId::ERROR,
                        _ => {
                            let s = self.pkg.ty_name(map_ty);
                            self.pkg.diagnostics.push(
                                Diagnostic::error(format!(
                                    "first argument to `delete` must be a map, found `{s}`"
                                ))
                                .with_code("E0263")
                                .with_label(
                                    self.pkg.ast.expr_span(arg_ids[0]),
                                    "expected a map `map[K]V`",
                                ),
                            );
                            TyId::ERROR
                        }
                    };
                    let ak = self.check_expr(arg_ids[1], Some(key_ty));
                    if let Err((exp, got)) = self.unify(key_ty, ak) {
                        let kspan = self.pkg.ast.expr_span(arg_ids[1]);
                        let exp_s = self.pkg.ty_name(exp);
                        let got_s = self.pkg.ty_name(got);
                        self.pkg.diagnostics.push(
                            Diagnostic::error(format!(
                                "mismatched key type for `delete`: expected `{exp_s}`, found `{got_s}`"
                            ))
                            .with_code("E0206")
                            .with_label(kspan, format!("expected `{exp_s}`, found `{got_s}`")),
                        );
                    }
                    self.pkg.expr_builtins[call_id.index()] = Some(BuiltinCall::Delete);
                    return TyId::UNIT;
                }
                _ => {
                    if let Some(target_ty) = self.pkg.primitive_numeric_ty(sym) {
                        if arg_ids.len() != 1 {
                            self.pkg.diagnostics.push(
                                Diagnostic::error(format!(
                                    "conversion `{name}(...)` expects 1 argument, found {}",
                                    arg_ids.len()
                                ))
                                .with_code("E0288")
                                .with_label(call_span, format!("expected `{name}(x)`")),
                            );
                            for a in arg_ids {
                                self.check_expr(a, None);
                            }
                            return TyId::ERROR;
                        }
                        let src_ty = self.check_expr(arg_ids[0], None);
                        let src_ty = self.resolve_ty(src_ty);
                        if src_ty != TyId::ERROR && !self.pkg.types.is_numeric(src_ty) {
                            let got_s = self.pkg.ty_name(src_ty);
                            self.pkg.diagnostics.push(
                                Diagnostic::error(format!(
                                    "cannot convert `{got_s}` to `{name}`"
                                ))
                                .with_code("E0288")
                                .with_label(
                                    self.pkg.ast.expr_span(arg_ids[0]),
                                    "expected a numeric expression",
                                ),
                            );
                            return TyId::ERROR;
                        }
                        self.pkg.expr_builtins[call_id.index()] =
                            Some(BuiltinCall::Cast(target_ty));
                        return target_ty;
                    }
                    if let Some(intrinsic) = MacroIntrinsic::from_name(name) {
                        if !self.pkg.macro_mode {
                            self.pkg.diagnostics.push(
                                Diagnostic::error(format!(
                                    "compile-time macro intrinsic `{name}` can only be called inside a `macro`"
                                ))
                                .with_code("E0276")
                                .with_label(callee_span, "not available at runtime"),
                            );
                            for a in arg_ids {
                                self.check_expr(a, None);
                            }
                            return TyId::ERROR;
                        }
                        let param_tys = intrinsic.param_tys();
                        if arg_ids.len() != param_tys.len() {
                            self.pkg.diagnostics.push(
                                Diagnostic::error(format!(
                                    "`{name}` expects {} argument(s), found {}",
                                    param_tys.len(),
                                    arg_ids.len()
                                ))
                                .with_code("E0207")
                                .with_label(call_span, "wrong number of arguments"),
                            );
                            for a in arg_ids {
                                self.check_expr(a, None);
                            }
                            return TyId::ERROR;
                        }
                        for (i, &arg_id) in arg_ids.iter().enumerate() {
                            let expected_ty = param_tys[i];
                            let actual = self.check_expr(arg_id, Some(expected_ty));
                            if let Err((exp, got)) = self.unify(expected_ty, actual) {
                                let aspan = self.pkg.ast.expr_span(arg_id);
                                let exp_s = self.pkg.ty_name(exp);
                                let got_s = self.pkg.ty_name(got);
                                self.pkg.diagnostics.push(
                                    Diagnostic::error(format!(
                                        "mismatched argument type for `{name}`: expected `{exp_s}`, found `{got_s}`"
                                    ))
                                    .with_code("E0206")
                                    .with_label(aspan, format!("expected `{exp_s}`, found `{got_s}`")),
                                );
                            }
                        }
                        self.pkg.expr_builtins[call_id.index()] =
                            Some(BuiltinCall::MacroIntrinsic(intrinsic));
                        return intrinsic.return_ty();
                    }
                    if let Some(intrinsic) = StdIntrinsic::from_name(name) {
                        if !self.pkg.ast.packages[pkg.index()]
                            .import_path
                            .starts_with("std/")
                        {
                            self.pkg.diagnostics.push(
                                Diagnostic::error(format!(
                                    "standard library runtime intrinsic `{name}` is internal to `std/*` packages"
                                ))
                                .with_code("E0292")
                                .with_label(callee_span, "not accessible outside `std/*`"),
                            );
                            for a in arg_ids {
                                self.check_expr(a, None);
                            }
                            return TyId::ERROR;
                        }
                        let param_tys = intrinsic.param_tys(&mut self.pkg.types);
                        if arg_ids.len() != param_tys.len() {
                            self.pkg.diagnostics.push(
                                Diagnostic::error(format!(
                                    "`{name}` expects {} argument(s), found {}",
                                    param_tys.len(),
                                    arg_ids.len()
                                ))
                                .with_code("E0207")
                                .with_label(call_span, "wrong number of arguments"),
                            );
                            for a in arg_ids {
                                self.check_expr(a, None);
                            }
                            return TyId::ERROR;
                        }
                        for (i, &arg_id) in arg_ids.iter().enumerate() {
                            let expected_ty = param_tys[i];
                            let actual = self.check_expr(arg_id, Some(expected_ty));
                            if let Err((exp, got)) = self.unify(expected_ty, actual) {
                                let aspan = self.pkg.ast.expr_span(arg_id);
                                let exp_s = self.pkg.ty_name(exp);
                                let got_s = self.pkg.ty_name(got);
                                self.pkg.diagnostics.push(
                                    Diagnostic::error(format!(
                                        "mismatched argument type for `{name}`: expected `{exp_s}`, found `{got_s}`"
                                    ))
                                    .with_code("E0206")
                                    .with_label(aspan, format!("expected `{exp_s}`, found `{got_s}`")),
                                );
                            }
                        }
                        self.pkg.expr_builtins[call_id.index()] =
                            Some(BuiltinCall::StdIntrinsic(intrinsic));
                        return intrinsic.return_ty(&mut self.pkg.types);
                    }
                }
            }
        }

        // Unwrap optional explicit generic arguments: `Id[int](42)` or `util.Id[int](42)`.
        let (base_callee, explicit_type_args) = match self.pkg.ast.expr_kind(callee) {
            ExprKind::GenericInst { base, args } => (base, Some(args)),
            _ => (callee, None),
        };

        // Direct call to a local/captured `fn(...)` variable takes precedence over top-level functions.
        if explicit_type_args.is_none()
            && let ExprKind::Ident(sym) = self.pkg.ast.expr_kind(callee)
            && self
                .lookup_local_or_capture(sym, self.pkg.ast.expr_context(callee), callee_span)
                .is_some()
        {
            return self.check_indirect_call(callee, callee_span, call_span, arg_ids);
        }

        let func_id = match self.pkg.ast.expr_kind(base_callee) {
            ExprKind::Ident(sym) => match self.pkg.func_by_name.get(&(pkg, sym)).copied() {
                Some(fid) => {
                    self.pkg.expr_resolutions[base_callee.index()] = Some(Resolution::Func(fid));
                    fid
                }
                None => {
                    let name = self.pkg.interner.resolve(sym);
                    self.pkg.diagnostics.push(
                        Diagnostic::error(format!("cannot find function `{name}` in this scope"))
                            .with_code("E0205")
                            .with_label(callee_span, "not found in this scope"),
                    );
                    for arg in arg_ids {
                        self.check_expr(arg, None);
                    }
                    return TyId::ERROR;
                }
            },
            ExprKind::Field {
                base,
                field,
                field_span,
            } => {
                if let ExprKind::Ident(pkg_alias) = self.pkg.ast.expr_kind(base)
                    && self
                        .lookup_local(pkg_alias, self.pkg.ast.expr_context(base))
                        .is_none()
                    && let Some(&target_pkg) = self.pkg.pkg_imports[pkg.index()].get(&pkg_alias)
                {
                    self.pkg.expr_resolutions[base.index()] = Some(Resolution::Package(target_pkg));
                    match self.pkg.func_by_name.get(&(target_pkg, field)).copied() {
                        Some(fid) => {
                            self.pkg.check_exported(
                                pkg,
                                target_pkg,
                                field,
                                field_span,
                                "function",
                            );
                            self.pkg.expr_resolutions[base_callee.index()] =
                                Some(Resolution::Func(fid));
                            fid
                        }
                        None => {
                            let ps = self.pkg.pkg_name_str(target_pkg).to_owned();
                            let name = self.pkg.interner.resolve(field);
                            self.pkg.diagnostics.push(
                                Diagnostic::error(format!(
                                    "function `{name}` not found in package `{ps}`"
                                ))
                                .with_code("E0205")
                                .with_label(field_span, format!("not found in package `{ps}`")),
                            );
                            for arg in arg_ids {
                                self.check_expr(arg, None);
                            }
                            return TyId::ERROR;
                        }
                    }
                } else {
                    return self.check_indirect_call(callee, callee_span, call_span, arg_ids);
                }
            }
            ExprKind::Error => {
                for arg in arg_ids {
                    self.check_expr(arg, None);
                }
                return TyId::ERROR;
            }
            _ => {
                return self.check_indirect_call(callee, callee_span, call_span, arg_ids);
            }
        };

        let target = self.pkg.functions[func_id.index()].clone();
        let fn_name = self.pkg.interner.resolve(target.name).to_owned();
        let call_type_args = self.resolve_explicit_or_inferred_type_args(
            &target.type_params,
            explicit_type_args,
            call_span,
            &format!("function `{fn_name}`"),
        );

        self.pkg.expr_resolutions[call_id.index()] = Some(Resolution::Func(func_id));
        self.pkg.expr_call_type_args[call_id.index()] = call_type_args.clone();
        self.check_call_args_instantiated(call_id, &target, &call_type_args, arg_ids, expected)
    }

    fn check_indirect_call(
        &mut self,
        callee: ExprId,
        callee_span: Span,
        call_span: Span,
        arg_ids: Vec<ExprId>,
    ) -> TyId {
        let callee_ty = self.check_expr(callee, None);
        let callee_ty = self.resolve_ty(callee_ty);
        if callee_ty == TyId::ERROR {
            for arg in arg_ids {
                self.check_expr(arg, None);
            }
            return TyId::ERROR;
        }
        let TyKind::Func { params, ret } = self.pkg.types.kind(callee_ty).clone() else {
            let s = self.pkg.ty_name(callee_ty);
            self.pkg.diagnostics.push(
                Diagnostic::error(format!("expression of type `{s}` is not callable"))
                    .with_code("E0214")
                    .with_label(callee_span, "expected a function value `fn(...)`"),
            );
            for arg in arg_ids {
                self.check_expr(arg, None);
            }
            return TyId::ERROR;
        };
        if arg_ids.len() != params.len() {
            self.pkg.diagnostics.push(
                Diagnostic::error(format!(
                    "function expects {} argument(s), found {}",
                    params.len(),
                    arg_ids.len()
                ))
                .with_code("E0215")
                .with_label(call_span, format!("expected {} argument(s)", params.len())),
            );
        }
        for (i, arg) in arg_ids.into_iter().enumerate() {
            let exp_ty = params.get(i).copied();
            let actual = self.check_expr(arg, exp_ty);
            if let Some(exp_ty) = exp_ty
                && let Err((exp, got)) = self.check_assignable(arg, exp_ty, actual)
            {
                let exp_s = self.pkg.ty_name(exp);
                let got_s = self.pkg.ty_name(got);
                self.pkg.diagnostics.push(
                    Diagnostic::error(format!(
                        "mismatched argument type: expected `{exp_s}`, found `{got_s}`"
                    ))
                    .with_code("E0206")
                    .with_label(
                        self.pkg.ast.expr_span(arg),
                        format!("expected `{exp_s}`, found `{got_s}`"),
                    ),
                );
            }
        }
        ret
    }

    fn check_call_args_instantiated(
        &mut self,
        call_id: ExprId,
        target: &FuncSig,
        type_args: &[TyId],
        arg_ids: Vec<ExprId>,
        expected_ret: Option<TyId>,
    ) -> TyId {
        let sub_params: Vec<(Symbol, TyId, Span)> = target
            .params
            .iter()
            .map(|&(pn, pty, ps)| {
                let sub = if type_args.is_empty() {
                    pty
                } else {
                    substitute_ty(&mut self.pkg.types, pty, type_args, &self.pkg.impls)
                };
                (pn, sub, ps)
            })
            .collect();
        let sub_ret = if type_args.is_empty() {
            target.return_ty
        } else {
            substitute_ty(
                &mut self.pkg.types,
                target.return_ty,
                type_args,
                &self.pkg.impls,
            )
        };

        let ret = self.check_raw_call_args(
            call_id,
            target.name,
            target.name_span,
            &sub_params,
            sub_ret,
            arg_ids,
        );
        let ret = self.resolve_ty(ret);
        if let Some(exp) = expected_ret {
            let exp_r = self.resolve_ty(exp);
            if !self.pkg.types.is_interface(exp_r) {
                let _ = self.unify(exp_r, ret);
            }
        }
        self.resolve_ty(ret)
    }

    fn check_raw_call_args(
        &mut self,
        call_id: ExprId,
        fn_sym: Symbol,
        fn_span: Span,
        params: &[(Symbol, TyId, Span)],
        return_ty: TyId,
        arg_ids: Vec<ExprId>,
    ) -> TyId {
        if arg_ids.len() != params.len() {
            let fn_name = self.pkg.interner.resolve(fn_sym);
            let call_span = self.pkg.ast.expr_span(call_id);
            self.pkg.diagnostics.push(
                Diagnostic::error(format!(
                    "function `{fn_name}` expects {} argument(s), found {}",
                    params.len(),
                    arg_ids.len()
                ))
                .with_code("E0215")
                .with_label(
                    call_span,
                    format!("expected {} argument(s)", params.len()),
                )
                .with_secondary_label(fn_span, "function defined here"),
            );
        }

        for (i, arg_id) in arg_ids.into_iter().enumerate() {
            let expected = params.get(i).map(|(_, ty, _)| self.resolve_ty(*ty));
            let actual = self.check_expr(arg_id, expected);
            if let Some(exp) = expected
                && let Err((exp, got)) = self.check_assignable(arg_id, exp, actual)
            {
                let arg_span = self.pkg.ast.expr_span(arg_id);
                let param_span = params[i].2;
                let exp_s = self.pkg.ty_name(exp);
                let got_s = self.pkg.ty_name(got);
                self.pkg.diagnostics.push(
                    Diagnostic::error(format!(
                        "mismatched argument type: expected `{exp_s}`, found `{got_s}`"
                    ))
                    .with_code("E0206")
                    .with_label(arg_span, format!("expected `{exp_s}`, found `{got_s}`"))
                    .with_secondary_label(param_span, format!("parameter expects `{exp_s}`")),
                );
            }
        }

        self.resolve_ty(return_ty)
    }

    fn try_check_std_fmt_call(
        &mut self,
        call_id: ExprId,
        fmt_pkg: PkgId,
        kind: FmtCallKind,
        arg_ids: &[ExprId],
        call_span: Span,
    ) -> Option<TyId> {
        let stringer_iface = self
            .pkg
            .interfaces
            .iter()
            .find(|iface| {
                iface.pkg == fmt_pkg && self.pkg.interner.resolve(iface.name) == "Stringer"
            })
            .map(|iface| iface.id);

        let value_args: &[ExprId] = match kind {
            FmtCallKind::Print | FmtCallKind::Println => arg_ids,
            FmtCallKind::Sprintf => {
                if arg_ids.is_empty() {
                    self.pkg.diagnostics.push(
                        Diagnostic::error("`fmt.Sprintf` requires a format string argument")
                            .with_code("E0215")
                            .with_label(call_span, "expected at least 1 argument"),
                    );
                    return Some(TyId::ERROR);
                }
                let fmt_ty = self.check_expr(arg_ids[0], Some(TyId::STRING));
                if let Err((exp, got)) = self.unify(TyId::STRING, fmt_ty) {
                    let aspan = self.pkg.ast.expr_span(arg_ids[0]);
                    let exp_s = self.pkg.ty_name(exp);
                    let got_s = self.pkg.ty_name(got);
                    self.pkg.diagnostics.push(
                        Diagnostic::error(format!(
                            "`fmt.Sprintf` format must be `{exp_s}`, found `{got_s}`"
                        ))
                        .with_code("E0206")
                        .with_label(aspan, format!("expected `{exp_s}`, found `{got_s}`")),
                    );
                }
                &arg_ids[1..]
            }
        };

        let mut checked_tys = Vec::with_capacity(value_args.len());
        for &aid in value_args {
            let mut ty = self.check_expr(aid, None);
            ty = self.resolve_ty(ty);
            if matches!(self.pkg.types.kind(ty), TyKind::IntVar(_)) {
                let _ = self.unify(ty, TyId::INT);
                ty = TyId::INT;
            } else if matches!(self.pkg.types.kind(ty), TyKind::FloatVar(_)) {
                let _ = self.unify(ty, TyId::F64);
                ty = TyId::F64;
            }
            checked_tys.push(ty);
        }

        // Fast-path: single `string` to `fmt.Print`/`fmt.Println` or `(string, []string)` to
        // `fmt.Sprintf` maps directly to the normal `std/fmt` function (also enabling `defer`/`go`).
        let direct_fn_name = match kind {
            FmtCallKind::Print if checked_tys.len() == 1 && checked_tys[0] == TyId::STRING => {
                Some("Print")
            }
            FmtCallKind::Println if checked_tys.len() == 1 && checked_tys[0] == TyId::STRING => {
                Some("Println")
            }
            FmtCallKind::Sprintf
                if checked_tys.len() == 1
                    && matches!(
                        self.pkg.types.kind(checked_tys[0]),
                        TyKind::Slice(elem) if *elem == TyId::STRING
                    ) =>
            {
                Some("Sprintf")
            }
            _ => None,
        };
        if let Some(fname) = direct_fn_name
            && let Some(fid) = self
                .pkg
                .functions
                .iter()
                .find(|f| f.pkg == fmt_pkg && self.pkg.interner.resolve(f.name) == fname)
                .map(|f| f.id)
        {
            self.pkg.expr_method_calls[call_id.index()] = Some(MethodCallInfo {
                dispatch: MethodDispatch::Direct(fid),
                receiver_mode: ReceiverMode::Static,
            });
            return Some(if kind == FmtCallKind::Sprintf {
                TyId::STRING
            } else {
                TyId::UNIT
            });
        }

        let mut arg_convs = Vec::with_capacity(value_args.len());
        for (&aid, &ty) in value_args.iter().zip(checked_tys.iter()) {
            let conv = if ty == TyId::ERROR || ty == TyId::STRING {
                FmtArgConv::String
            } else if ty == TyId::BOOL {
                FmtArgConv::Bool
            } else if self.pkg.types.is_signed_int(ty) {
                FmtArgConv::SignedInt
            } else if self.pkg.types.is_unsigned_int(ty) {
                FmtArgConv::UnsignedInt
            } else if self.pkg.types.is_float(ty) {
                FmtArgConv::Float
            } else if let Some(siid) = stringer_iface {
                let (base_ty, was_ptr) = match self.pkg.types.pointee(ty) {
                    Some(inner) => (inner, true),
                    None => (ty, false),
                };
                if matches!(self.pkg.types.kind(base_ty), TyKind::Interface(iid) if *iid == siid) {
                    FmtArgConv::StringerDynamic {
                        interface: siid,
                        receiver_mode: if was_ptr {
                            ReceiverMode::AutoDeref
                        } else {
                            ReceiverMode::PassDirect
                        },
                    }
                } else if let Some(imatch) =
                    self.pkg
                        .find_interface_impl(base_ty, siid, &self.func.type_params)
                {
                    match imatch {
                        ImplMatch::Impl { impl_id, type_args } => {
                            let fid = self.pkg.impls[impl_id.index()].method_funcs[0];
                            let recv_kind = self.pkg.functions[fid.index()].receiver;
                            let receiver_mode = match (was_ptr, recv_kind) {
                                (true, ReceiverKind::Value(_)) => ReceiverMode::AutoDeref,
                                (false, ReceiverKind::Ptr(_)) => ReceiverMode::AutoAddrOf,
                                _ => ReceiverMode::PassDirect,
                            };
                            FmtArgConv::StringerDirect {
                                func: fid,
                                type_args,
                                receiver_mode,
                            }
                        }
                        ImplMatch::ParamBound => FmtArgConv::StringerBound {
                            param_ty: base_ty,
                            interface: siid,
                            receiver_mode: if was_ptr {
                                ReceiverMode::AutoDeref
                            } else {
                                ReceiverMode::PassDirect
                            },
                        },
                    }
                } else {
                    let ts = self.pkg.ty_name(ty);
                    let aspan = self.pkg.ast.expr_span(aid);
                    self.pkg.diagnostics.push(
                        Diagnostic::error(format!(
                            "cannot format value of type `{ts}`: does not implement `fmt.Stringer`"
                        ))
                        .with_code("E0293")
                        .with_label(aspan, "expected a primitive, `string`, or `fmt.Stringer`")
                        .with_help(
                            "implement `impl fmt.Stringer for ...` with `fn String(self) string`",
                        ),
                    );
                    FmtArgConv::String
                }
            } else {
                FmtArgConv::String
            };
            arg_convs.push(conv);
        }

        self.pkg.expr_fmt_calls[call_id.index()] = Some(FmtCallInfo { kind, arg_convs });
        Some(if kind == FmtCallKind::Sprintf {
            TyId::STRING
        } else {
            TyId::UNIT
        })
    }
}
